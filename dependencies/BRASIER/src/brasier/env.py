"""Brasier environment: a JaxMARL-compatible Dec-POMDP.

Agents
------
* ``drone_i``  -- fast, flies over any terrain, sees a (2r+1)x(2r+1) square
  (r = ``drone_view``, default 3), limited battery recharged at the fire
  station, can drop a *point of interest* (POI) on its cell for the ground crews.
* ``firefighter_j`` -- slow fire engine (terrain-dependent speed, cannot cross
  water/mountains or enter burning cells), sees its 3x3 neighbourhood *plus*
  what the drones currently see and the shared POI map, carries limited water
  and refills instantly next to water (or at the station), sprays one cell.

Both agent types share the same 10-action discrete space (see ``DRONE_ACTIONS``
and ``FF_ACTIONS``), which allows parameter sharing. The team reward is the
negative increase of weighted damage, dwellings weighting ``house_value``
(default 30x grassland).

Organizational hooks (for CORA-style reconfiguration): each drone commits to
a patrol *sector*; each crew commits to a *zone of responsibility* (one sector,
where it pre-positions and which it serves first) or to ``roam`` (stand by at
the station, serve the whole map). Missions are part of the state, visible in
each agent's own observation, read by the scripted controllers in
:mod:`brasier.policies`, and changed with :meth:`Brasier.reassign`. Agents can
be heterogeneous (per-drone battery, per-engine tank), which is what makes
the assignment of missions to agents consequential.
"""
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from brasier import terrain as T
from brasier.mapgen import MapConfig, dilate, generate, shift

try:  # JaxMARL is optional: we only reuse its base class and spaces.
    from jaxmarl.environments.multi_agent_env import MultiAgentEnv
    from jaxmarl.environments.spaces import Box, Discrete
except Exception:  # pragma: no cover - fallback keeps the same public API
    from brasier._compat import Box, Discrete, MultiAgentEnv

# 8 compass directions as (dy, dx), index = wind direction (the way it blows TO).
COMPASS = np.array([[0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1]], np.int32)
COMPASS_NAMES = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], np.int32)  # stay, N, S, W, E

DRONE_ACTIONS = ("stay", "north", "south", "west", "east",
                 "dash_north", "dash_south", "dash_west", "dash_east", "mark_poi")
FF_ACTIONS = ("stay", "north", "south", "west", "east",
              "spray_here", "spray_north", "spray_south", "spray_west", "spray_east")
N_ACTIONS = 10
MARK = 9
SPRAY0 = 5


def crew_missions(n_sectors):
    """Crew mission names: one zone per sector, then ``roam`` (index n_sectors)."""
    return tuple(f"zone_{k + 1}" for k in range(n_sectors)) + ("roam",)

N_CHANNELS = T.N_TERRAIN + 7


@dataclass(frozen=True)
class EnvConfig:
    map: MapConfig = field(default_factory=MapConfig)
    n_drones: int = 4
    n_firefighters: int = 3
    horizon: int = 250
    # sensing
    drone_view: int = 3
    ff_view: int = 1
    shared_memory: bool = False   # firefighters also get the team's last-seen fire map
    # drones
    drone_dash: int = 2           # cells per dash action
    drone_energy: float = 160.0
    drone_hover_cost: float = 0.4
    drone_move_cost: float = 0.8  # per cell flown
    drone_recharge: float = 40.0  # per step on the fire station
    drone_energy_scale: tuple = ()   # per-drone battery multipliers (heterogeneous fleet)
    # firefighters
    ff_water: int = 8
    ff_water_capacity: tuple = ()    # per-engine tank sizes (default: ff_water for all)
    spray_power: int = 2
    # fire physics
    spread_rate: float = 0.20
    growth_prob: float = 0.35
    wind_strength_max: float = 1.3
    wind_change_prob: float = 0.03
    slope_factor: float = 3.0
    spot_prob: float = 0.03
    spot_distance: int = 3
    wet_duration: int = 15
    # objective
    house_value: float = 30.0
    reward_scale: float = 0.1
    crash_penalty: float = 5.0
    poi_cost: float = 0.0
    poi_ttl: int = 60
    end_when_extinct: bool = True
    resample_ignitions: bool = False  # with a map pool: new fire starts on the same territory
    ignition_hotspots: tuple = ()     # ((y, x, radius), ...) risk discs for resampled ignitions
    wind_dir: int = -1                # fixed wind direction (index in COMPASS); -1 = random
    wind_strength: float = -1.0       # fixed wind strength; < 0 = random


@struct.dataclass
class FireState:
    terrain: jax.Array        # [H,W] int32
    elevation: jax.Array      # [H,W] f32
    fuel0: jax.Array          # [H,W] f32 initial fuel
    fuel: jax.Array           # [H,W] f32 remaining fuel
    intensity: jax.Array      # [H,W] int32, 0 = not burning, 1..3
    burnt: jax.Array          # [H,W] bool, fuel exhausted
    wet: jax.Array            # [H,W] int32, steps of ignition immunity left
    poi_age: jax.Array        # [H,W] int32, -1 = no POI
    belief_int: jax.Array     # [H,W] int32 last fire intensity seen by the team
    belief_age: jax.Array     # [H,W] int32 steps since the cell was last seen
    visible: jax.Array        # [H,W] bool cells seen by the team this step
    base: jax.Array           # [2]
    drone_pos: jax.Array      # [D,2]
    drone_energy: jax.Array   # [D]
    drone_capacity: jax.Array # [D] battery capacity
    drone_alive: jax.Array    # [D] bool
    drone_mission: jax.Array  # [D] sector index
    drone_action: jax.Array   # [D] last action (rendering)
    ff_pos: jax.Array         # [F,2]
    ff_water: jax.Array       # [F] int32
    ff_capacity: jax.Array    # [F] int32 tank size
    ff_cooldown: jax.Array    # [F] int32
    ff_heading: jax.Array     # [F] int32 last move direction 1..4
    ff_mission: jax.Array     # [F] zone index, n_sectors = roam
    ff_spray: jax.Array       # [F,2] last spray target, -1 if none
    wind_dir: jax.Array       # [] int32 index in COMPASS
    wind_strength: jax.Array  # [] f32
    damage: jax.Array         # [] f32 weighted damage so far
    stats: jax.Array          # [4] extinguished, pois placed, pois resolved, crashes
    step: jax.Array
    done: jax.Array
    map_id: jax.Array         # [] index in the map pool, -1 for generated maps


def sector_map(h, w, n):
    """Partition of the grid into n near-equal rectangular sectors (numpy, static)."""
    rows = max(1, int(np.floor(np.sqrt(n))))
    while n % rows:
        rows -= 1
    cols = n // rows
    if w < h:
        rows, cols = cols, rows
    ys = np.minimum(np.arange(h) * rows // h, rows - 1)
    xs = np.minimum(np.arange(w) * cols // w, cols - 1)
    return (ys[:, None] * cols + xs[None, :]).astype(np.int32)


class Brasier(MultiAgentEnv):
    def __init__(self, config: EnvConfig = EnvConfig(), map_pool=None):
        """``map_pool``: optional dict of stacked maps (as returned by
        ``jax.vmap(mapgen.generate)``) to sample from at reset instead of
        generating a fresh landscape (fixed train/test map sets)."""
        c = config
        super().__init__(num_agents=c.n_drones + c.n_firefighters)
        self.config = c
        self.h, self.w = c.map.height, c.map.width
        self.drones = [f"drone_{i}" for i in range(c.n_drones)]
        self.firefighters = [f"firefighter_{j}" for j in range(c.n_firefighters)]
        self.agents = self.drones + self.firefighters
        self.map_pool = map_pool
        self.values = T.value_table(c.house_value)
        self.sectors = jnp.asarray(sector_map(self.h, self.w, c.n_drones))
        self.n_sectors = c.n_drones
        self.crew_missions = crew_missions(self.n_sectors)
        self.roam = self.n_sectors
        scale = np.asarray(c.drone_energy_scale or (1.0,) * c.n_drones, np.float32)
        tanks = np.asarray(c.ff_water_capacity or (c.ff_water,) * c.n_firefighters, np.int32)
        if scale.shape != (c.n_drones,) or tanks.shape != (c.n_firefighters,):
            raise ValueError("per-agent capacities must have one entry per agent")
        self.drone_capacity = jnp.asarray(scale * c.drone_energy)
        self.ff_capacity = jnp.asarray(tanks)
        dw, fw = 2 * c.drone_view + 1, 2 * c.ff_view + 1
        team_ch = 5 if c.shared_memory else 3
        self.drone_obs_dim = dw * dw * N_CHANNELS + 9 + self.n_sectors
        self.ff_obs_dim = fw * fw * N_CHANNELS + self.h * self.w * team_ch + 9 + len(self.crew_missions)
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.drone_obs_dim,)) for a in self.drones}
        self.observation_spaces.update({a: Box(-1.0, 1.0, (self.ff_obs_dim,)) for a in self.firefighters})
        self.action_spaces = {a: Discrete(N_ACTIONS) for a in self.agents}

    @property
    def agent_classes(self):
        return {"drone": self.drones, "firefighter": self.firefighters}

    # ------------------------------------------------------------ reset
    def _sample_map(self, key):
        if self.map_pool is None:
            return generate(key, self.config.map), jnp.int32(-1)
        n = self.map_pool["terrain"].shape[0]
        i = jax.random.randint(key, (), 0, n)
        return jax.tree.map(lambda x: x[i], self.map_pool), i

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        m, map_id = self._sample_map(jax.random.fold_in(key, 1))
        if self.config.resample_ignitions:
            from brasier.mapgen import sample_ignitions
            m = dict(m, ignition=sample_ignitions(jax.random.fold_in(key, 2), m["terrain"], m["base"],
                                                  self.config.map, self.config.ignition_hotspots))
        return self.reset_from_map(key, m, map_id)

    @partial(jax.jit, static_argnums=(0,))
    def reset_from_map(self, key, m, map_id=-1):
        c = self.config
        h, w = self.h, self.w
        k_wind, k_str = jax.random.split(key)
        ter = m["terrain"]
        fuel0 = T.FUEL[ter]
        ign = m["ignition"] & (T.FLAMMABILITY[ter] > 0)
        D, F = c.n_drones, c.n_firefighters
        base = m["base"]
        state = FireState(
            terrain=ter, elevation=m["elevation"], fuel0=fuel0, fuel=fuel0,
            intensity=jnp.where(ign, 2, 0).astype(jnp.int32), burnt=jnp.zeros((h, w), bool),
            wet=jnp.zeros((h, w), jnp.int32), poi_age=-jnp.ones((h, w), jnp.int32),
            belief_int=jnp.zeros((h, w), jnp.int32), belief_age=jnp.full((h, w), 999, jnp.int32),
            visible=jnp.zeros((h, w), bool), base=base,
            drone_pos=jnp.tile(base, (D, 1)), drone_energy=self.drone_capacity, drone_capacity=self.drone_capacity,
            drone_alive=jnp.ones((D,), bool), drone_mission=jnp.arange(D, dtype=jnp.int32) % self.n_sectors,
            drone_action=jnp.zeros((D,), jnp.int32),
            ff_pos=jnp.tile(base, (F, 1)), ff_water=self.ff_capacity, ff_capacity=self.ff_capacity,
            ff_cooldown=jnp.zeros((F,), jnp.int32), ff_heading=jnp.full((F,), 4, jnp.int32),
            ff_mission=jnp.full((F,), self.roam, jnp.int32), ff_spray=-jnp.ones((F, 2), jnp.int32),
            wind_dir=jax.random.randint(k_wind, (), 0, 8) if c.wind_dir < 0 else jnp.int32(c.wind_dir),
            wind_strength=(jax.random.uniform(k_str, (), minval=0.2, maxval=1.0) * c.wind_strength_max
                           if c.wind_strength < 0 else jnp.float32(c.wind_strength)),
            damage=jnp.zeros(()), stats=jnp.zeros((4,)), step=jnp.zeros((), jnp.int32), done=jnp.zeros((), bool),
            map_id=jnp.asarray(map_id, jnp.int32))
        state = self._observe(state)
        return self.get_obs(state), state

    def reassign(self, state, drone_missions=None, ff_missions=None):
        """Organizational intervention: change mission commitments, keep everything else."""
        if drone_missions is not None:
            state = state.replace(drone_mission=jnp.asarray(drone_missions, jnp.int32))
        if ff_missions is not None:
            state = state.replace(ff_mission=jnp.asarray(ff_missions, jnp.int32))
        return self.get_obs(state), state

    # ------------------------------------------------------------- step
    def _actions(self, actions):
        a = jnp.stack([jnp.asarray(actions[k]).reshape(()) for k in self.agents]).astype(jnp.int32)
        return a[:self.config.n_drones], a[self.config.n_drones:]

    def step_env(self, key, state, actions):
        c = self.config
        h, w = self.h, self.w
        k_fire, k_grow, k_spot, k_wind, k_wdir = jax.random.split(key, 5)
        da, fa = self._actions(actions)
        moves = jnp.asarray(MOVES)

        # --- drones: move (1 cell or dash), drain battery, recharge at the station, crash
        alive = state.drone_alive
        dist = jnp.where(da >= 5, c.drone_dash, jnp.where(da >= 1, 1, 0))
        move_idx = jnp.where(da == MARK, 0, jnp.where(da >= 5, da - 4, da))
        dvec = moves[move_idx]
        new_dpos = jnp.clip(state.drone_pos + dvec * dist[:, None], 0, jnp.array([h - 1, w - 1]))
        new_dpos = jnp.where(alive[:, None], new_dpos, state.drone_pos)
        flown = jnp.abs(new_dpos - state.drone_pos).sum(-1)
        energy = state.drone_energy - alive * (c.drone_hover_cost + c.drone_move_cost * flown)
        at_base = jnp.all(new_dpos == state.base, -1)
        energy = jnp.where(at_base & alive, jnp.minimum(state.drone_capacity, energy + c.drone_recharge), energy)
        crashed = alive & (energy <= 0)
        alive = alive & ~crashed
        energy = jnp.maximum(energy, 0.0)

        # --- POIs dropped by drones
        mark = alive & (da == MARK)
        poi_set = jnp.zeros((h, w), jnp.int32).at[new_dpos[:, 0], new_dpos[:, 1]].max(mark.astype(jnp.int32)) > 0
        new_pois = (poi_set & (state.poi_age < 0)).sum()
        poi_age = jnp.where(poi_set, 0, state.poi_age)

        # --- firefighters: slow terrain-dependent motion
        cost_map = T.MOVE_COST[state.terrain]
        is_move = (fa >= 1) & (fa <= 4)
        target = state.ff_pos + moves[jnp.where(is_move, fa, 0)]
        inb = (target >= 0).all(-1) & (target < jnp.array([h, w])).all(-1)
        tc = jnp.clip(target, 0, jnp.array([h - 1, w - 1]))
        enter_cost = cost_map[tc[:, 0], tc[:, 1]]
        can = is_move & (state.ff_cooldown == 0) & inb & (enter_cost > 0) & (state.intensity[tc[:, 0], tc[:, 1]] == 0)
        ff_pos = jnp.where(can[:, None], tc, state.ff_pos)
        cooldown = jnp.where(can, enter_cost - 1, jnp.maximum(state.ff_cooldown - 1, 0))
        heading = jnp.where(is_move, fa, state.ff_heading)

        # --- spraying: lowers intensity and wets the cell (also usable as a firebreak)
        is_spray = fa >= SPRAY0
        sp = state.ff_pos + moves[jnp.where(is_spray, fa - SPRAY0, 0)]
        sp_ok = is_spray & (state.ff_water > 0) & (sp >= 0).all(-1) & (sp < jnp.array([h, w])).all(-1)
        spc = jnp.clip(sp, 0, jnp.array([h - 1, w - 1]))
        power = jnp.zeros((h, w), jnp.int32).at[spc[:, 0], spc[:, 1]].add(sp_ok * c.spray_power)
        intensity = jnp.maximum(state.intensity - power, 0)
        extinguished = ((state.intensity > 0) & (intensity == 0)).sum()
        wet = jnp.where(power > 0, c.wet_duration, state.wet)
        water_left = state.ff_water - sp_ok.astype(jnp.int32)
        refill = dilate(state.terrain == T.WATER) | (state.terrain == T.BASE)
        water_left = jnp.where(refill[ff_pos[:, 0], ff_pos[:, 1]], state.ff_capacity, water_left)
        ff_spray = jnp.where(sp_ok[:, None], spc, -1)

        # --- fire dynamics
        burning = intensity > 0
        flam = T.FLAMMABILITY[state.terrain]
        wvec = jnp.asarray(COMPASS, jnp.float32)[state.wind_dir]
        wvec = wvec / jnp.linalg.norm(wvec)
        log_no = jnp.zeros((h, w))
        for dy, dx in COMPASS.tolist():
            src = shift(intensity, dy, dx).astype(jnp.float32) / 3.0
            norm = np.hypot(dy, dx)
            align = (dy * wvec[0] + dx * wvec[1]) / norm
            slope = jnp.clip(state.elevation - shift(state.elevation, dy, dx, 0.0), -0.3, 0.3)
            p = c.spread_rate * src * jnp.exp(state.wind_strength * align + c.slope_factor * slope) / norm
            log_no = log_no + jnp.log1p(-jnp.clip(p * flam, 0.0, 0.99))
        p_ign = 1.0 - jnp.exp(log_no)
        # Ember spotting from fully developed fires, carried downwind.
        hot = (intensity == 3).astype(jnp.float32)
        spot = jnp.zeros((h, w))
        for d, (dy, dx) in enumerate(COMPASS.tolist()):
            spot = spot + (state.wind_dir == d) * shift(hot, dy * c.spot_distance, dx * c.spot_distance)
        p_ign = 1.0 - (1.0 - p_ign) * (1.0 - c.spot_prob * state.wind_strength / c.wind_strength_max * spot * flam)
        ignitable = (flam > 0) & (state.fuel > 0) & ~burning & (wet == 0)
        ignite = ignitable & (jax.random.uniform(k_fire, (h, w)) < p_ign)

        fuel = jnp.where(burning, jnp.maximum(state.fuel - intensity / 3.0, 0.0), state.fuel)
        grow = burning & (jax.random.uniform(k_grow, (h, w)) < c.growth_prob)
        intensity = jnp.where(grow, jnp.minimum(intensity + 1, 3), intensity)
        out = burning & (fuel <= 0)
        intensity = jnp.where(out, 0, intensity)
        burnt = state.burnt | out
        intensity = jnp.where(ignite, 1, intensity)
        wet = jnp.maximum(wet - 1, 0)

        # --- wind slowly veers
        veer = jax.random.bernoulli(k_wind, c.wind_change_prob)
        wind_dir = (state.wind_dir + veer * jax.random.choice(k_wdir, jnp.array([-1, 1]))) % 8

        # --- POI life cycle: expire, or resolved once a crew stands by and no fire is left around it
        poi_age = jnp.where(poi_age >= 0, poi_age + 1, poi_age)
        ff_here = jnp.zeros((h, w), bool).at[ff_pos[:, 0], ff_pos[:, 1]].set(True)
        resolved = (poi_age >= 0) & dilate(ff_here) & ~dilate(intensity > 0)
        poi_age = jnp.where(resolved | (poi_age > c.poi_ttl), -1, poi_age)

        # --- damage and reward
        consumed = jnp.where(state.fuel0 > 0, 1.0 - fuel / jnp.maximum(state.fuel0, 1e-6), 0.0)
        damage = (self.values[state.terrain] * consumed).sum()
        reward = (-c.reward_scale * (damage - state.damage) - c.crash_penalty * crashed.sum()
                  - c.poi_cost * new_pois)

        stats = state.stats + jnp.array([extinguished, new_pois, resolved.sum(), crashed.sum()], jnp.float32)
        step = state.step + 1
        new = state.replace(
            fuel=fuel, intensity=intensity, burnt=burnt, wet=wet, poi_age=poi_age,
            drone_pos=new_dpos, drone_energy=energy, drone_alive=alive, drone_action=da,
            ff_pos=ff_pos, ff_water=water_left, ff_cooldown=cooldown, ff_heading=heading, ff_spray=ff_spray,
            wind_dir=wind_dir, damage=damage, stats=stats, step=step)
        new = self._observe(new)
        done = (step >= c.horizon) | (c.end_when_extinct & ~(intensity > 0).any())
        new = new.replace(done=done)

        rewards = {a: reward for a in self.agents}
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        info = {k: jnp.full((self.num_agents,), v) for k, v in self.metrics(new).items()}
        return self.get_obs(new), new, rewards, dones, info

    # ------------------------------------------------------ observation
    def _footprints(self, state):
        yy, xx = jnp.mgrid[0:self.h, 0:self.w]

        def square(p, r):
            return (jnp.abs(yy - p[0]) <= r) & (jnp.abs(xx - p[1]) <= r)

        dview = jax.vmap(square, (0, None))(state.drone_pos, self.config.drone_view) & state.drone_alive[:, None, None]
        fview = jax.vmap(square, (0, None))(state.ff_pos, self.config.ff_view)
        return dview, fview

    def _observe(self, state):
        dview, fview = self._footprints(state)
        vis = dview.any(0) | fview.any(0)
        return state.replace(
            visible=vis,
            belief_int=jnp.where(vis, state.intensity, state.belief_int),
            belief_age=jnp.where(vis, 0, jnp.minimum(state.belief_age + 1, 999)))

    def _channels(self, state):
        h, w = self.h, self.w
        dcount = jnp.zeros((h, w)).at[state.drone_pos[:, 0], state.drone_pos[:, 1]].add(state.drone_alive)
        fcount = jnp.zeros((h, w)).at[state.ff_pos[:, 0], state.ff_pos[:, 1]].add(1.0)
        return jnp.concatenate([
            jax.nn.one_hot(state.terrain, T.N_TERRAIN),
            jnp.stack([state.intensity / 3.0, state.burnt, state.wet > 0, state.poi_age >= 0,
                       jnp.minimum(dcount, 1), jnp.minimum(fcount, 1), jnp.zeros((h, w))], -1)], -1)

    def _windows(self, chans, pos, r):
        padded = jnp.pad(chans, ((r, r), (r, r), (0, 0)))
        padded = padded.at[..., -1].set(jnp.pad(jnp.zeros(chans.shape[:2]), r, constant_values=1.0))
        cut = lambda p: jax.lax.dynamic_slice(padded, (p[0], p[1], 0), (2 * r + 1, 2 * r + 1, N_CHANNELS))
        return jax.vmap(cut)(pos)

    def _common_vec(self, state, pos):
        c = self.config
        wv = jnp.asarray(COMPASS, jnp.float32)[state.wind_dir] * state.wind_strength / c.wind_strength_max
        n = pos.shape[0]
        hw = jnp.array([self.h, self.w], jnp.float32)
        return jnp.concatenate([pos / hw, (state.base - pos) / hw, jnp.tile(wv, (n, 1)),
                                jnp.full((n, 1), state.step / c.horizon)], -1)

    def get_obs(self, state):
        c = self.config
        chans = self._channels(state)
        dwin = self._windows(chans, state.drone_pos, c.drone_view).reshape(c.n_drones, -1)
        dwin = dwin * state.drone_alive[:, None]
        dvec = jnp.concatenate([self._common_vec(state, state.drone_pos),
                                jnp.stack([state.drone_energy / state.drone_capacity, state.drone_alive], -1),
                                jax.nn.one_hot(state.drone_mission, self.n_sectors)], -1)
        d_obs = jnp.concatenate([dwin, dvec], -1)

        team = [state.visible, jnp.where(state.visible, state.intensity, 0) / 3.0, state.poi_age >= 0]
        if c.shared_memory:
            team += [state.belief_int / 3.0, jnp.minimum(state.belief_age, 50) / 50.0]
        team = jnp.stack(team, -1).astype(jnp.float32).reshape(-1)
        fwin = self._windows(chans, state.ff_pos, c.ff_view).reshape(c.n_firefighters, -1)
        fvec = jnp.concatenate([self._common_vec(state, state.ff_pos),
                                jnp.stack([state.ff_water / state.ff_capacity, state.ff_cooldown / 3.0], -1),
                                jax.nn.one_hot(state.ff_mission, len(self.crew_missions))], -1)
        f_obs = jnp.concatenate([fwin, jnp.tile(team, (c.n_firefighters, 1)), fvec], -1)
        obs = {a: d_obs[i] for i, a in enumerate(self.drones)}
        obs.update({a: f_obs[j] for j, a in enumerate(self.firefighters)})
        return obs

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state):
        c = self.config
        h, w = self.h, self.w
        moves = jnp.asarray(MOVES)
        lim = jnp.array([h, w])
        avail = {}
        for i, a in enumerate(self.drones):
            p = state.drone_pos[i]
            step1 = jnp.all((p + moves[1:] >= 0) & (p + moves[1:] < lim), -1)
            dash = jnp.all((p + c.drone_dash * moves[1:] >= 0) & (p + c.drone_dash * moves[1:] < lim), -1)
            m = jnp.concatenate([jnp.array([True]), step1, dash, jnp.array([True])])
            avail[a] = jnp.where(state.drone_alive[i], m, jnp.arange(N_ACTIONS) == 0)
        cost = T.MOVE_COST[state.terrain]
        for j, a in enumerate(self.firefighters):
            p = state.ff_pos[j]
            t = p + moves
            inb = jnp.all((t >= 0) & (t < lim), -1)
            tc = jnp.clip(t, 0, lim - 1)
            free = inb & (cost[tc[:, 0], tc[:, 1]] > 0) & (state.intensity[tc[:, 0], tc[:, 1]] == 0)
            mv = free[1:] & (state.ff_cooldown[j] == 0)
            spray = inb & (state.ff_water[j] > 0)
            avail[a] = jnp.concatenate([jnp.array([True]), mv, spray])
        return avail

    # ---------------------------------------------------------- metrics
    def metrics(self, state):
        consumed = jnp.where(state.fuel0 > 0, 1.0 - state.fuel / jnp.maximum(state.fuel0, 1e-6), 0.0)
        house = state.terrain == T.HOUSE
        burnable = state.fuel0 > 0
        return {
            "damage": state.damage,
            "house_damage": (self.values[state.terrain] * consumed * house).sum(),
            "nature_damage": (self.values[state.terrain] * consumed * ~house).sum(),
            "houses_lost": (house & state.burnt).sum().astype(jnp.float32),
            "houses_hit": (house & (consumed > 0)).sum().astype(jnp.float32),
            "burnt_fraction": ((consumed > 0) & burnable).sum() / jnp.maximum(burnable.sum(), 1),
            "burning": (state.intensity > 0).sum().astype(jnp.float32),
            "extinguished": state.stats[0],
            "pois": state.stats[1],
            "pois_resolved": state.stats[2],
            "crashes": state.stats[3],
            "team_coverage": state.visible.mean(),
        }


PRESETS = {
    "small": EnvConfig(map=MapConfig(height=16, width=16, n_villages=1, n_ignitions=1),
                       n_drones=2, n_firefighters=2, horizon=150),
    "default": EnvConfig(),
    "large": EnvConfig(map=MapConfig(height=48, width=48, n_villages=5, n_ignitions=3),
                       n_drones=6, n_firefighters=4, horizon=400),
}


def make(name="default", **overrides):
    """Brasier from a named preset, e.g. ``make('small', shared_memory=True)``."""
    from dataclasses import replace
    return Brasier(replace(PRESETS[name], **overrides))
