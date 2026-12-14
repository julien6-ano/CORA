# CORA

**CORA selects a reachable organization when testing every alternative is too
costly.** It uses a small set of tests to bound the expected gain of untested
organizations, accounts for reorganization costs, and chooses the reachable
option with the best lower bound. If no change has a positive lower bound, it
can retain the current organization. The guarantee is conditional on the
model, noise and other assumptions; it is not a guarantee of safety for each
individual trajectory.

This repository provides CORA, a copy of the BRASIER simulator, selected
experimental data and tools for the robot navigation and fire-response studies.
The anonymous repositories for [CORA](https://anonymous.4open.science/r/CORA-89A6/)
and [BRASIER](https://anonymous.4open.science/r/BRASIER-BD54/) are also available.

## Environments

| JaxNav — robot navigation | BRASIER — fire response |
| :---: | :---: |
| ![Animated diagnostic replay in the JaxNav shared passage](docs/assets/jaxnav-shared-example.gif) | ![Example animation of the BRASIER fire-response environment](docs/assets/brasier-example.gif) |
| Two groups of robots move toward assigned goals in separate rooms or through a shared passage. The passage creates interactions between groups. | Groups of drones and fire engines receive surveillance and intervention missions under changing fire conditions. |

The animation shows an **earlier diagnostic scene**, not the final prospective
study. The BRASIER animation illustrates the environment. See the [image
provenance](docs/assets/README.md).

## What the experiments assess

| Claim in the article | Question | Example of evidence and its scope |
| --- | --- | --- |
| **C1 — Resource-constrained decisions** | What can CORA decide from a limited set of tests? | Restricted-access comparisons use fixed test budgets. Calibration costs are additional, so these comparisons do not establish equal end-to-end costs. |
| **C2 — Information and precision** | Does testing more organizations reveal gains that repetition cannot? | Under the compared designs, the identifiable fraction rose by 50 percentage points in JaxNav and 72.2 in BRASIER. Identifying more gains does not necessarily narrow their intervals. |
| **C3 — Conditional conservatism** | Do bounds cover the target when their assumptions hold, and what happens under violations? | All finite intervals covered their targets in 100 of 100 controlled worlds with valid bounds. This does not prove that the simulator assumptions hold. |
| **C4 — Decision utility** | Can an untested organization improve the decision? | In a 200-scene JaxNav isolated-room study, CORA proposed an untested organization in 78 scenes with a computed lower bound above every tested upper bound. In BRASIER, CORA retained the status quo under assumed bounds. |

The studies compare CORA with the status quo, the best tested organization,
point estimates and adaptations of published bandit methods. These adaptations
do not automatically inherit the original methods' guarantees. The recorded
results do not establish that CORA always outperforms these methods. See the
[experiment documentation](docs/README.md) for protocols, claim numbering,
assumptions, results and limitations.

## Study design

| Study | Environments and size | Design |
| --- | --- | --- |
| Prospective comparison | 86 scenes or territories per context, in both simulators | Full and restricted access share scenes. JaxNav uses 8 tested organizations per scene; BRASIER uses 11 organizations with 64 observation episodes each. Calibration and exhaustive reference episodes are additional. |
| JaxNav design study | 200 scenes per context | Compares test designs and decision rules, with independent calibration. |
| External-baseline studies | 200 JaxNav scenes and 40 BRASIER territories per context | Compares adapted bandit methods under declared test budgets. Additional CORA calibration means total costs are not matched in the JaxNav comparison. |
| Controlled models | 100 worlds per condition | Tests coverage under valid bounds and under deliberately stressed assumptions. |

The statistical unit is a scene or territory, not an individual episode. In
BRASIER, stochastic episodes are paired across organizations when specified;
reference means retain Monte Carlo uncertainty. Reorganization costs are
modelled, while simulators install the final organization in one step. See
[the prospective protocol](docs/prospective_cora_campaign.md) and
[assumptions matrix](docs/claims_hypotheses_matrix_20261205.md) for details.

## Install

The scripts target Linux and Python 3.11 or 3.12. Git, network access and enough
space to install the CPU version of JAX are required. From a clone of CORA, run:

```bash
bash scripts/install_reproduction.sh
```

The installer initializes the JaxMARL submodule at its recorded commit, uses the
BRASIER copy in `dependencies/BRASIER`, creates `.venv`, installs the Python
dependencies and checks the BRASIER source hashes. Set `CORA_PYTHON` to select
a Python executable. An existing BRASIER checkout can be selected with
`CORA_BRASIER_DIR`; its source files must pass the same checks.

## Run the exploratory pilot

After installation, run:

```bash
.venv/bin/python scripts/run_prospective_campaign.py \
  --config configs/prospective_pilot_v1.json \
  --output runs/prospective-pilot
```

The output directory must not already exist. The pilot runs JaxNav isolated and
shared scenes, BRASIER forecast-day and open-season territories, full and
restricted access, and controlled models. It uses two seeds per context and
writes its parameters, source fingerprints, results and reports to the output
directory. It is an exploratory check, not a statistically conclusive study.
The script does not launch Grid'5000 jobs.

Run the dependency and source-integration checks without starting a simulation:

```bash
PYTHONPATH=src .venv/bin/python -m pytest --noconftest \
  tests/test_brasier_external_dependency.py tests/test_prospective_external_sources.py -q
```

## Replay the prospective study

The repository also includes a derived copy of the historical prospective
study's source and configuration. It retains the experiment code, numerical
settings and 86 scene seeds. Personal paths and project URL metadata were
removed; the affected hashes were recomputed, so this is not the original
sealed artifact. Check the archive without running any simulations:

```bash
.venv/bin/python scripts/verify_prospective_replay.py
```

After installation, run the archived study with:

```bash
cd evidence/prospective-20261205
../../.venv/bin/python scripts/run_prospective_campaign.py \
  --config inputs/final_config.json \
  --pilot-manifest inputs/pilot_manifest.json \
  --output ../../runs/prospective-replay
```

This is a full study and can require substantial CPU time, memory and storage.
The output directory must be new. A fresh run may differ across platforms; the
preflight check alone does not establish that it reproduces recorded results.
See the [archive notes](evidence/prospective-20261205/README.md) for scope and
provenance. Two [recorded reference units](evidence/prospective-reference/README.md)
provide comparison data and commands for one scene in each simulator.

The [JaxNav 200-scene study archive](evidence/jaxnav-deep-20261205/README.md)
provides a separate derived snapshot and commands to rerun one or all scenes.
It retains the recorded calibration scores and thresholds; the original 80
calibration units and 200 evaluation units are not included. Verify the
archive without simulation with:

```bash
.venv/bin/python scripts/verify_jaxnav_deep_replay.py
```

The [JaxNav external-baseline archive](evidence/jaxnav-external-reproduction/README.md)
provides the protocol and source for the 200-scene comparison. Prepare and
check it without running simulations using a new output directory:

```bash
.venv/bin/python scripts/prepare_jaxnav_external_reproduction.py \
  --output runs/jaxnav-baseline-preflight
```

Its documented `--run` option launches all 200 scenes and the analysis; it has
not been tested end to end. Original unit and calibration traces are absent.

The [BRASIER external comparison archive](evidence/brasier-external-20261205/README.md)
provides the protocol and source for 80 territories. Its derived generator
fixes a historical manifest-serialization failure; the complete run remains
untested and is computationally expensive. Check the archive without
simulation with:

```bash
.venv/bin/python scripts/verify_brasier_external_replay.py
```

## Recorded studies and reproducibility

- [`configs/`](configs/) contains selected configurations and historical seals.
- [`src/cora/`](src/cora/), [`dependencies/BRASIER/`](dependencies/BRASIER/),
  [`scripts/`](scripts/) and [`tests/`](tests/) contain the implementation,
  simulator, experiment tools and checks.
- [`outputs/`](outputs/) and [`evidence/`](evidence/) contain selected results
  and audits. The [evidence index](evidence/README.md) identifies their scope.

**The current repository does not yet support an exact replay of all reported
studies.** Full episode banks and some historical traces are missing. Historical final protocols check earlier source paths and hashes. The replay
above uses a clearly identified derived archive with recomputed metadata
hashes. The pilot uses the current integration and produces a new exploratory run. It does not reproduce every
external-baseline comparison or establish an exact match with archived results.

Historical report generators retain a few French strings where changing them
would break archived report recognition or frozen fingerprints. New interfaces
and documentation are in English. See [the documentation index](docs/README.md)
for the relationship between historical and current claim numbers.
