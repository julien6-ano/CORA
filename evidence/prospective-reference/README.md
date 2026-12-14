# Recorded prospective reference units

This directory contains two small units from the archived prospective final
campaign. They are provided to check a regenerated unit, not to replace the
full campaign or establish a statistical result.

- JaxNav: one isolated scene, seed `1684986256`, with 20 admissible
  organizations and their sealed deterministic trajectories and returns.
- BRASIER: one forecast-day territory, the same scene seed and full access.
  The banks contain 576 calibration, 704 observation and 2,304 reference
  organization-episodes. The reference bank is for evaluation only.

The recorded units were checked against the original completed shard's file
hashes. Their results matched the corresponding entries of the archived merged
report. The files are retained unchanged, including experimental seeds and
integrity metadata; the seed identifies a scene and is not a personal ID.
The JaxNav scene and BRASIER banks include reference outcomes. Do not expose
them to a decision method as if they were observations available at deployment.

## Compare a regenerated unit

After installing the dependencies, run the commands below from the repository
root. They regenerate two units with the archived parameter values. The output
directory is new and does not overwrite the recorded data. **This runs
simulations** and can take significant time and memory, especially for
BRASIER.

```bash
export CORA_BRASIER_DIR="$PWD/dependencies/BRASIER"
RESULT_DIR="$(mktemp -d)"
export RESULT_DIR

.venv/bin/python scripts/generate_icaps_conditioned_values.py \
  --output "$RESULT_DIR/jaxnav_raw" --blocks 2 --scenes isolated \
  --seeds 1684986256 --batch 4 --horizon 120 --gamma 0.99 --role final

.venv/bin/python - <<'PY'
import os
from pathlib import Path
from cora.reconfiguration.prospective_brasier import build_scene, write_scene

scene, banks = build_scene(
    'forecast_day', 1684986256, access='full', horizon=120,
    experiment_count=11, observation_repetitions=64,
    calibration_repetitions=16, reference_repetitions=64,
    edit_cost=0.25, structural_bound=0.1, delta=0.05, chunk=1,
)
output = Path(os.environ['RESULT_DIR']) / 'brasier/forecast_day/1684986256/full'
write_scene(output, scene, banks)
PY

.venv/bin/python scripts/verify_prospective_reference.py --run "$RESULT_DIR"
```

The verifier checks the JaxNav scene seal and the BRASIER bank hash, matches
scene identities and episode seeds, and compares JaxNav returns and costs and
all arrays in the BRASIER banks. Integer arrays must match exactly. Floating
point values use absolute and relative tolerances of `1e-6`; use `--atol` and
`--rtol` to specify others, or both zero to require numerical equality. File
hashes, timestamps and run fingerprints need not match across generated runs.
Numerical differences may result from software versions or hardware; a failed
comparison requires investigation and is not automatically a method failure.

To check the retained records and verifier without running a simulation:

```bash
.venv/bin/python scripts/verify_prospective_reference.py \
  --run evidence/prospective-reference --atol 0 --rtol 0
```

This self-comparison checks file integrity and code paths only. Neither it nor
a match on two scenes proves that the complete historical campaign has been
reproduced. The model-error bound H3 remains an assumption in these units.
