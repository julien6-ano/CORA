# JaxNav in-depth study replay archive

This **derived replay archive** contains the historical JaxNav experiment
code, 80 calibration seeds, 200 evaluation seeds, and the final protocol. It
includes the 80 calibration scores and their frozen thresholds for each
context. The simulator and experiment Python sources are byte-identical to the
historical source snapshot. It does not contain the 80 original calibration
unit artifacts or the 200 original evaluation unit artifacts. The scores alone
cannot independently reconstruct those raw measurements.

## Metadata and integrity

Two local metadata strings were sanitized: an unused, identifying optional
project URL in `pyproject.toml` and a local path in the archived BRASIER
README. The corresponding source maps and BRASIER provenance were updated.
The final seal was updated to point to the derived calibration and
precalibration files. The Grid'5000 job shell, which contained a personal
machine path, is omitted. The calibration protocol, missing from the original
final snapshot, was added from the local calibration snapshot after its hash
was checked.

| Artifact | Historical SHA-256 | Derived SHA-256 |
| --- | --- | --- |
| Final seal | `ec81da3b7edffd5f958b21dd3e490f20f27e9d0591093ce2ed3ab7788595ae7e` | `3b4eb63d0f40c5cffb2a0ed8224d10180a417ae5bdea53feabb940a984b085dd` |
| Calibration seal | `3094e34dd1c23c2a3e82f2553d3a898d182bcd40b36fe70ecda696f0eb95a341` | `2d74ef83f5eaac4a9530c763529c811d311c45f62fe78be6db584c516966af93` |
| Precalibration record | `31085d5bdaba40d6acf043e61bce6c921b41543ae1af65a15901629d805ddbb6` | `9a062e4f53bc81b2ad2276eb58505672d6dff312261cc77b35c313dfcc70b2cd` |

The calibration and final protocol files themselves are unchanged. These new
hashes form a derived seal; they do not prove when the original protocol was
frozen or that the historical pilot ran with the sanitized metadata. The
historical provenance notes that the BRASIER license was unknown when that
snapshot was captured. The owner has since authorized redistribution, and the
BRASIER license is included with the JaxMARL and RAGE licenses.

## Verify without running simulations

From the repository root, after preparing the Python environment described in
the root README:

```bash
.venv/bin/python scripts/verify_jaxnav_deep_replay.py
.venv/bin/python -m pytest --noconftest tests/test_verify_jaxnav_deep_replay.py -q
```

This preflight checks the source map, the scientific Python source hashes,
both protocols, the seeds and calibration scores, the derived seals, and the
BRASIER provenance. It does not test the installed runtime, reproduce an
experiment, or verify the 280 missing historical unit artifacts.

## Run the evaluation

These commands **run simulations**. Each seed evaluates both JaxNav contexts
and both access conditions, and writes a new unit directory. A full rerun may
require substantial compute and storage. Use the pinned dependencies and run
from the repository root. Start with one seed:

```bash
archive="$PWD/evidence/jaxnav-deep-20261205"
seal="$archive/configs/jaxnav_deep_final_seal.json"
seed=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["assessment_seeds"][0])' "$seal")
PYTHONPATH="$archive/src:$archive/third_party/JaxMARL" \
  .venv/bin/python "$archive/scripts/run_decision_probe_campaign.py" \
  --seal "$seal" --stage assessment --domain jaxnav --seed "$seed" \
  --output "$PWD/runs/jaxnav-deep-replay/$seed"
```

To run all 200 seeds from a fresh output directory:

```bash
archive="$PWD/evidence/jaxnav-deep-20261205"
seal="$archive/configs/jaxnav_deep_final_seal.json"
for seed in $(.venv/bin/python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["assessment_seeds"])' "$seal"); do
  PYTHONPATH="$archive/src:$archive/third_party/JaxMARL" \
    .venv/bin/python "$archive/scripts/run_decision_probe_campaign.py" \
    --seal "$seal" --stage assessment --domain jaxnav --seed "$seed" \
    --output "$PWD/runs/jaxnav-deep-replay/$seed" || break
done
```

Each output path must not already exist. A failed unit is retained for
inspection; the loop stops instead of overwriting it. The runs use the frozen
calibration values; they do not recalculate calibration. Hardware, numerical
libraries and execution environments may affect the resulting measurements.
