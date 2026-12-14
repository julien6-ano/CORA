"""Reference controllers (pure JAX): random, and mission-driven scripted policies.

The scripted team is a *fixed controller* whose behaviour is parameterized by
the organizational missions held in the state (drone sectors, firefighter
priorities), which is exactly the setting in which CORA reconfigures
commitments without retraining behaviour. Each agent only uses information it
is entitled to in the Dec-POMDP: its own status, the shared POI map, the
cells currently seen by the team (drone downlink) and the static map.
"""
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from brasier import terrain as T
from brasier.env import MARK, MOVES, N_ACTIONS, SPRAY0, sector_map
from brasier.mapgen import dilate

INF = 1e6


def random_actions(key, env, state):
    """Uniform over currently available actions."""
    avail = env.get_avail_actions(state)
    keys = jax.random.split(key, env.num_agents)
    return {a: jax.random.choice(keys[i], N_ACTIONS, p=avail[a] / avail[a].sum()) for i, a in enumerate(env.agents)}


def _min_window(x, shape):
    return jax.lax.reduce_window(x, INF, jax.lax.min, shape, (1, 1), "SAME")


def cost_to_go(goal, step_cost, iters):
    """Shortest 4-connected path cost to any goal cell (Bellman relaxation).

    The 1x3 / 3x1 minimum windows also contain the cell itself, which is harmless
    since d <= d + cost there.
    """
    d0 = jnp.where(goal, 0.0, INF)

    def body(_, d):
        e = jnp.minimum(d + step_cost, INF)
        best = jnp.minimum(_min_window(e, (1, 3)), _min_window(e, (3, 1)))
        return jnp.where(goal, 0.0, jnp.minimum(d, best))

    return jax.lax.fori_loop(0, iters, body, d0)


def chebyshev_field(mask, iters):
    """Chebyshev distance to the nearest True cell (saturates at `iters`)."""
    body = lambda _, d: jnp.minimum(d, _min_window(d, (3, 3)) + 1)
    return jax.lax.fori_loop(0, iters, body, jnp.where(mask, 0.0, INF))


def all_pairs_costs(terrain):
    """Static routing table (numpy/scipy, outside JIT): D[t, y, x] = cheapest engine path
    cost from (y, x) to cell t, entering a cell costing its move cost (fire ignored)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    ter = np.asarray(terrain)
    h, w = ter.shape
    cost = T.MOVE_COST_NP[ter].astype(np.float64)
    rows, cols, vals = [], [], []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        for y in range(h):
            for x in range(w):
                v = (y + dy, x + dx)
                if 0 <= v[0] < h and 0 <= v[1] < w and cost[y, x] > 0 and cost[v] > 0:
                    rows.append(y * w + x); cols.append(v[0] * w + v[1]); vals.append(cost[v])
    g = coo_matrix((vals, (rows, cols)), shape=(h * w, h * w)).tocsr()
    to_target = dijkstra(g.T, indices=np.arange(h * w))  # row t: distances from every cell to t
    to_target = np.where(np.isfinite(to_target), to_target, INF).astype(np.float32)
    return to_target.reshape(h * w, h, w)


def lawnmower(h, w, n_sectors, view):
    """Static serpentine waypoints per sector: [S, K, 2] plus counts [S]."""
    sec = sector_map(h, w, n_sectors)
    paths = []
    for s in range(n_sectors):
        ys, xs = np.where(sec == s)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        lo, hi = min(x0 + view, x1), max(x1 - view, x0)
        rows = list(range(min(y0 + view, y1), y1 + 1, 2 * view + 1)) or [int((y0 + y1) // 2)]
        if rows[-1] < y1 - view:
            rows.append(max(y1 - view, y0))
        pts = []
        for k, r in enumerate(rows):
            pts += [(r, lo), (r, hi)] if k % 2 == 0 else [(r, hi), (r, lo)]
        paths.append(pts)
    k = max(len(p) for p in paths)
    wp = np.array([p + [p[-1]] * (k - len(p)) for p in paths], np.int32)
    return jnp.asarray(wp), jnp.asarray([len(p) for p in paths], jnp.int32)


@struct.dataclass
class ScriptedCarry:
    waypoint: jax.Array   # [D] index in the sector path
    returning: jax.Array  # [D] bool, drone heading home to recharge
    house_d: jax.Array    # [H,W] static: Chebyshev distance to dwellings (from the public map)
    staging: jax.Array    # [S,2] static: staging point of each sector


class ScriptedTeam:
    """Sector-patrolling drones + POI-chasing fire engines."""

    def __init__(self, env):
        self.env = env
        c = env.config
        self.wp, self.n_wp = lawnmower(env.h, env.w, env.n_sectors, c.drone_view)
        self.iters = 3 * (env.h + env.w) // 2
        self.out_of_zone = 60.0  # extra cost (in steps) for serving a target outside the crew's zone
        # Fixed territories (map pool): exact static routing tables, computed once.
        self.apsp = None
        if env.map_pool is not None:
            tables = [all_pairs_costs(t) for t in np.asarray(env.map_pool["terrain"])]
            self.apsp = jnp.asarray(np.stack(tables))                     # [P, HW, H, W]
            refill = [(np.asarray(dilate(jnp.asarray(t) == T.WATER)) | (t == T.BASE)) & (T.MOVE_COST_NP[t] > 0)
                      for t in np.asarray(env.map_pool["terrain"])]
            self.refill_field = jnp.asarray(np.stack([tab[r.ravel()].min(0) for tab, r in zip(tables, refill)]))

    def staging_points(self, state, house_d):
        """Per sector: a passable cell, preferably a road, close to the sector's dwellings."""
        env = self.env
        h, w = env.h, env.w
        yy, xx = jnp.mgrid[0:h, 0:w]
        passable = T.MOVE_COST[state.terrain] > 0

        def one(k):
            zone = env.sectors == k
            cy = jnp.sum(jnp.where(zone, yy, 0)) / zone.sum()
            cx = jnp.sum(jnp.where(zone, xx, 0)) / zone.sum()
            central = jnp.abs(yy - cy) + jnp.abs(xx - cx)
            score = house_d + 0.25 * central - 2.0 * (state.terrain == T.ROAD) + 0.5 * (state.terrain == T.HOUSE)
            flat = jnp.argmin(jnp.where(zone & passable, score, INF))
            return jnp.array([flat // w, flat % w])

        return jax.vmap(one)(jnp.arange(env.n_sectors))

    def init(self, state):
        """Episode start: static map quantities are computed once here."""
        d = self.env.config.n_drones
        house_d = chebyshev_field(state.terrain == T.HOUSE, 12)
        return ScriptedCarry(jnp.zeros((d,), jnp.int32), jnp.zeros((d,), bool), house_d,
                             self.staging_points(state, house_d))

    # -------------------------------------------------------------- drones
    def _steer(self, pos, target, dash):
        delta = target - pos
        vertical = jnp.abs(delta[0]) >= jnp.abs(delta[1])
        mag = jnp.where(vertical, jnp.abs(delta[0]), jnp.abs(delta[1]))
        d = jnp.where(vertical, jnp.where(delta[0] < 0, 1, 2), jnp.where(delta[1] < 0, 3, 4))
        d = jnp.where(mag >= dash, d + 4, d)
        return jnp.where(mag == 0, 0, d)

    def drone_actions(self, state, carry):
        env, c = self.env, self.env.config
        h, w = env.h, env.w
        yy, xx = jnp.mgrid[0:h, 0:w]
        # Fire currently seen by the team, its front (burning next to unburnt fuel) and POIs.
        seen_fire = state.visible & (state.belief_int > 0)
        unburnt = (T.FLAMMABILITY[state.terrain] > 0) & ~state.burnt & (state.belief_int == 0)
        front = seen_fire & dilate(unburnt)
        poi = state.poi_age >= 0
        house_d = carry.house_d
        poi_near = dilate(poi, 2)

        def one(i, wp_idx, returning):
            p = state.drone_pos[i]
            cheb = jnp.maximum(jnp.abs(yy - p[0]), jnp.abs(xx - p[1]))
            in_view = cheb <= c.drone_view
            # Battery management: go home with a safety margin.
            trip = jnp.abs(state.base - p).sum()
            need = (trip / c.drone_dash + 2) * (c.drone_hover_cost + c.drone_dash * c.drone_move_cost) + 6
            low = state.drone_energy[i] < need
            at_base = jnp.all(p == state.base)
            returning = (returning | low) & ~(at_base & (state.drone_energy[i] >= 0.95 * state.drone_capacity[i]))
            # Mark: fire under or next to me and nothing marked around yet.
            here_fire = (seen_fire & (cheb <= 1)).any()
            do_mark = here_fire & ~poi_near[p[0], p[1]]
            # Track the most threatening unmarked front cell in view.
            cand = front & in_view & ~poi_near
            score = jnp.where(cand, -house_d - 0.3 * cheb, -INF)
            flat = jnp.argmax(score)
            tgt_fire = jnp.array([flat // w, flat % w])
            has_fire = cand.any()
            # Patrol the sector otherwise.
            sec = state.drone_mission[i]
            wpt = self.wp[sec, wp_idx % self.n_wp[sec]]
            reached = jnp.all(p == wpt)
            wp_idx = jnp.where(reached, (wp_idx + 1) % self.n_wp[sec], wp_idx)
            wpt = self.wp[sec, wp_idx % self.n_wp[sec]]
            target = jnp.where(returning, state.base, jnp.where(has_fire, tgt_fire, wpt))
            act = self._steer(p, target, c.drone_dash)
            act = jnp.where(~returning & do_mark, MARK, act)
            act = jnp.where(returning & at_base, 0, act)
            return jnp.where(state.drone_alive[i], act, 0), wp_idx, returning

        acts, wps, ret = jax.vmap(one)(jnp.arange(c.n_drones), carry.waypoint, carry.returning)
        return acts, carry.replace(waypoint=wps, returning=ret)

    # -------------------------------------------------------- firefighters
    def ff_actions(self, state, carry):
        env, c = self.env, self.env.config
        h, w = env.h, env.w
        moves = jnp.asarray(MOVES)
        known_fire = state.visible & (state.intensity > 0)
        cost = T.MOVE_COST[state.terrain].astype(jnp.float32)
        step_cost = jnp.where((cost > 0) & ~known_fire, cost, INF)
        house_d = carry.house_d
        refill_goal = (dilate(state.terrain == T.WATER) | (state.terrain == T.BASE)) & (cost > 0)
        poi = state.poi_age >= 0
        targets = poi | known_fire
        staging = carry.staging

        def goal_field(goal):
            return cost_to_go(goal, step_cost, self.iters)

        def one(j, taken):
            p = state.ff_pos[j]
            # 1) spray the most dangerous burning cell within reach (own cell or 4-neighbours)
            cells = p + moves
            inb = jnp.all((cells >= 0) & (cells < jnp.array([h, w])), -1)
            cc = jnp.clip(cells, 0, jnp.array([h - 1, w - 1]))
            inten = jnp.where(inb, state.intensity[cc[:, 0], cc[:, 1]], 0)
            prio = inten * 10 - house_d[cc[:, 0], cc[:, 1]]
            spray_dir = jnp.argmax(jnp.where(inten > 0, prio, -INF))
            can_spray = (inten > 0).any() & (state.ff_water[j] > 0)
            # 2) choose a target: POIs/visible fire, threat to dwellings first, own zone first
            mission = state.ff_mission[j]
            zoned = mission < env.n_sectors
            in_zone = env.sectors == mission
            yy, xx = jnp.mgrid[0:h, 0:w]
            # travel estimate: Manhattan distance x 2 steps per cell (cheap; the path field is used to move)
            from_me = 2.0 * (jnp.abs(yy - p[0]) + jnp.abs(xx - p[1]))
            score = from_me + 4.0 * house_d + jnp.where(zoned & ~in_zone, self.out_of_zone, 0.0)
            score = jnp.where(targets & ~taken, score, INF)
            flat = jnp.argmin(score)
            ty, tx = flat // w, flat % w
            has_target = score[ty, tx] < INF / 2
            goal = dilate((yy == ty) & (xx == tx), 1, diagonal=False) & (step_cost < INF)
            # idle: zone crews pre-position on their zone's staging point, roaming crews wait
            stage = staging[jnp.minimum(mission, env.n_sectors - 1)]
            at_stage = jnp.all(p == stage)
            idle_goal = (yy == stage[0]) & (xx == stage[1])
            goal = jnp.where(has_target, goal, idle_goal)
            # 3) water first
            need_water = state.ff_water[j] == 0
            goal = jnp.where(need_water, refill_goal, goal)
            if self.apsp is None:
                field = goal_field(goal)
            else:  # table lookup on fixed territories
                mid = jnp.maximum(state.map_id, 0)
                tgt = jnp.where(has_target, ty * w + tx, stage[0] * w + stage[1])
                field = jnp.where(need_water, self.refill_field[mid], self.apsp[mid, tgt])
            nb = jnp.where(inb[1:], field[cc[1:, 0], cc[1:, 1]] + step_cost[cc[1:, 0], cc[1:, 1]], INF)
            here = field[p[0], p[1]]
            move = jnp.where((here > 0) & (nb.min() < INF / 2), jnp.argmin(nb) + 1, 0)
            move = jnp.where(need_water | has_target | (zoned & ~at_stage), move, 0)
            act = jnp.where(can_spray, SPRAY0 + spray_dir, move)
            claim = (yy - ty) ** 2 + (xx - tx) ** 2 <= 4
            taken = taken | (claim & has_target & ~need_water)
            return act, taken

        def scan_body(taken, j):
            act, taken = one(j, taken)
            return taken, act

        _, acts = jax.lax.scan(scan_body, jnp.zeros((h, w), bool), jnp.arange(c.n_firefighters))
        return acts

    def __call__(self, key, state, carry):
        da, carry = self.drone_actions(state, carry)
        fa = self.ff_actions(state, carry)
        acts = {a: da[i] for i, a in enumerate(self.env.drones)}
        acts.update({a: fa[j] for j, a in enumerate(self.env.firefighters)})
        return acts, carry


def rollout(env, policy, key, steps=None, state=None):
    """Runs one episode with step_env (no auto-reset); returns the state trajectory."""
    steps = steps or env.config.horizon
    k0, key = jax.random.split(key)
    if state is None:
        _, state = env.reset(k0)
    carry = policy.init(state) if hasattr(policy, "init") else None

    def body(c, k):
        st, pc = c
        ka, ks = jax.random.split(k)
        if carry is None:
            acts, pc2 = random_actions(ka, env, st), pc
        else:
            acts, pc2 = policy(ka, st, pc)
        _, st2, r, d, info = env.step_env(ks, st, acts)
        st2 = jax.tree.map(lambda a, b: jnp.where(st.done, a, b), st, st2)  # freeze after the end
        r = jnp.where(st.done, 0.0, r[env.agents[0]])
        return (st2, pc2), (st2, r)

    (_, _), (traj, rewards) = jax.lax.scan(body, (state, carry), jax.random.split(key, steps))
    traj = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), state, traj)
    return traj, rewards


def rollout_final(env, policy, key, steps=None, state=None):
    """Like :func:`rollout` but keeps only the final state and the return (no trajectory in memory)."""
    steps = steps or env.config.horizon
    k0, key = jax.random.split(key)
    if state is None:
        _, state = env.reset(k0)
    carry = policy.init(state) if hasattr(policy, "init") else None

    def body(c, k):
        st, pc, ret = c
        ka, ks = jax.random.split(k)
        acts, pc2 = (random_actions(ka, env, st), pc) if carry is None else policy(ka, st, pc)
        _, st2, r, d, info = env.step_env(ks, st, acts)
        st2 = jax.tree.map(lambda a, b: jnp.where(st.done, a, b), st, st2)
        ret = ret + jnp.where(st.done, 0.0, r[env.agents[0]])
        return (st2, pc2, ret), None

    (final, _, ret), _ = jax.lax.scan(body, (state, carry, jnp.zeros(())), jax.random.split(key, steps))
    return final, ret
