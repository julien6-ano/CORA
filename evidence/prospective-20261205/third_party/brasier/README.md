# BRASIER — drone-assisted wildfire response (FLOMAS benchmark)

**BRASIER** (*Benchmark for Reconfigurable Aerial Surveillance and
Intervention in Emergency Response*; French *brasier* = blaze) is a JAX
grid-world **Dec-POMDP** for the FLOMAS forest-fire use
case: a team of fast **drones** with short-range sensing and limited
batteries must find a spreading fire and drop *points of interest* (POIs)
that guide slow **fire engines**, which carry limited water, to put it out.
The team minimizes weighted damage, where dwellings matter far more than
nature.

It is JaxMARL-compatible (`MultiAgentEnv` subclass when JaxMARL is installed,
identical stand-in otherwise), fully `jit`/`vmap`-able (≈26k env steps/s on a
laptop CPU with 64 parallel episodes), and ships a retro pixel-art renderer
in which every element is readable at a glance, with an on-screen legend.

![episode](presentations/kickoff/media/frame_fire.png)

## Quick start

```bash
# Uses any Python env with jax, flax, numpy, pillow, imageio (CORA's .venv works).
PYTHONPATH=src python -m brasier.demo --seed 1        # GIF + PNG keyframes + HTML viewer in outputs/demo
PYTHONPATH=src python scripts/compare.py --episodes 32  # idle vs random vs scripted
PYTHONPATH=src python -m pytest -q
```

```python
import jax
from brasier.env import make
from brasier.policies import ScriptedTeam, rollout
from brasier.render import Renderer

env = make("default")                        # presets: small (16x16), default (32x32), large (48x48)
obs, state = env.reset(jax.random.PRNGKey(0))
actions = {a: 0 for a in env.agents}        # {agent: int in [0, 10)}
obs, state, rewards, dones, info = env.step(jax.random.PRNGKey(1), state, actions)
avail = env.get_avail_actions(state)        # boolean action masks

traj, rewards = rollout(env, ScriptedTeam(env), jax.random.PRNGKey(1))
r = Renderer(env, scale=1)
r.save(r.episode_frames(traj), "episode.gif")
```

## What the picture shows

| Element | Meaning |
|---|---|
| Green grass, dark pine/oak forest, rounded green hills, snowy peaks | grassland, forest, hills (scrub), impassable mountains |
| Small houses with coloured roofs along streets | dwellings (damage weight 30 vs 1–4 for nature) |
| Golden striped parcels / brown soil with green rows | dry wheat (burns fast) / irrigated crops (do not burn) |
| Brown earth, beige sand, blue water with foam, asphalt roads, wooden-railed bridges | barely or not flammable; water refills engines |
| Red-bordered helipad with **H** | fire station: drone recharge, engine refill, start position |
| Animated flames (size = intensity 1–3), orange glow, smoke drifting downwind | fire |
| Charcoal ground, dead trunks, roofless ruins | burnt cells |
| Blue tint with droplets | sprayed (wet) cells, temporarily fire-proof |
| Red pin with pulsing ring | fire alert (POI) dropped by a drone |
| Hatched darker areas | cells nobody in the team sees right now |
| Quadcopters with coloured LED, battery bar and corner brackets | drones and their 7×7 sensing square |
| Red fire engines with blue water gauge and water jet | firefighting crews |

## Design summary

* **Agents.** `drone_i`: 10 actions (stay, 4 moves, 4 dashes of 2 cells, drop
  POI). Battery drains with hovering and flight, recharges on the station;
  an empty battery crashes the drone. `firefighter_j`: 10 actions (stay,
  4 moves, spray own cell or a 4-neighbour). Entering a cell takes 1 (road)
  to 3 (forest, hills, sand) steps; water and mountains are impassable, burning
  cells cannot be entered. The tank refills instantly next to water or at the
  station.
* **Observations.** Drones: egocentric 7×7×19 window (terrain one-hot, fire
  intensity, burnt, wet, POI, drones, engines, out-of-map) + own state, wind,
  sector mission. Engines: 3×3 window + the drones' current downlink (cells
  seen now, fire intensity seen, POI map) + own state, wind, zone mission.
  `shared_memory=True` adds the team's last-seen fire map and its age.
* **Fire.** Stochastic cellular spread: per burning neighbour, ignition
  probability grows with source intensity, target flammability, wind
  alignment and uphill slope; intensities grow to 3, fuel burns down, embers
  spot downwind from intense fires, wind slowly veers.
* **Reward.** Shared: `-0.1 × Δ(weighted damage) - 5 × crashes`. Episodes end
  when the fire is out or at the horizon.
* **Heterogeneity.** Per-drone battery (`drone_energy_scale`) and per-engine
  tank (`ff_water_capacity`); fixed territories via `map_pool`, with
  resampled fire starts, fixed wind and ignition hot-spots for "forecast day"
  scenarios.
* **Organization (CORA hook).** Drones commit to a patrol sector; engines to a
  zone of responsibility (pre-positioning, own zone served first) or `roam`
  (wait at the station, serve everything). Missions live in the state,
  appear in each agent's own observation, drive the scripted controllers, and
  change through `env.reassign(...)`. `brasier.organization` gives a
  MOISE+-like specification (roles, groups, norms) and its admissible
  catalogue, e.g. `triads(env)`: K = 36 organizations, CORA dimension D = 11.

## Applying CORA

```bash
PY=python   # CORA must be importable
$PY scripts/cora_campaign.py simulate --scenario forecast_day   # outcome banks (truth / experiment / calibration)
$PY scripts/cora_campaign.py decide   --scenario forecast_day   # CORA + baselines, 100 replications x 4 budgets
$PY scripts/cora_campaign.py analyze                            # tables, figures, outputs/cora/summary.json
presentations/kickoff/build.sh                                  # kick-off slides from the saved results
```

`brasier.cora_bridge` builds CORA's `PublicProblem` from the catalogue
(reference-coded block states, known edit costs) and runs CORA's unchanged
`decide` (active / uniform / RAGE discovery, optional falsification audit,
candidate-vs-status-quo confirmation) plus Sequential Halving and OD-LinBAI.
`brasier.cora_crn` is the simulator-specific variant (common random numbers in
discovery, paired confirmation).

See [docs/benchmark.md](docs/benchmark.md) for the formal Dec-POMDP, all
parameters and the positioning with respect to FLOMAS and CORA.

## Layout

```
src/brasier/terrain.py       terrain catalogue (flammability, fuel, damage weight, move cost)
src/brasier/mapgen.py        JAX procedural landscapes + ASCII maps
src/brasier/env.py           BRASIER Dec-POMDP, presets
src/brasier/policies.py      random and mission-driven scripted controllers, rollout
src/brasier/organization.py  roles/missions/norms, catalogue, vectorized organization evaluation
src/brasier/cora_bridge.py   BRASIER -> CORA PublicProblem, outcome banks, CORA decide, metrics
src/brasier/cora_crn.py      CORA+CRN variant (shared seeds, paired confirmation)
src/brasier/cora_analysis.py tables and figures of the campaign
scripts/cora_campaign.py     simulate / decide / analyze
presentations/kickoff/       Beamer kick-off talk (built from outputs/cora)
src/brasier/render/          pixel font, procedural sprites, renderer (PNG/GIF)
tests/test_brasier.py        dynamics, observability, organization and rendering tests
```
