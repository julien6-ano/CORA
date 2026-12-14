# BRASIER external comparison replay archive

This **derived replay archive** contains the historical BRASIER external
comparison protocol, seeds, simulation code and primary analysis code. It
covers 40 territories in each of `forecast_day` and `open_season`. It does not
include the 80 historical banks or their reconstructed manifests. A new run
will generate new banks; it does not by itself check agreement with the old
banks or establish an independent empirical result.

## Historical failure and derived changes

The historical workers produced episode banks but failed while serializing
NumPy integer scalars into their manifests. Their jobs remained failures. The
recorded analysis used separately reconstructed manifests and episode keys;
the hashes were calculated after failure. An earlier same-seed replay matched
one bank, not an independent territory. The conditional model-error bound
H3 = 0.1 was assumed, not established; neither these observations nor the
replay establish trajectory safety or independence of the episode keys.

This copy changes the bank generator only at JSON serialization: NumPy integer
scalars are converted to Python integers when writing the manifest. Simulation,
selection and analysis code are otherwise unchanged. A synthetic test exercises
that fix without invoking JAX or either simulator. The original source SHA-256
was `26aadb1d9671aae7ba38fa7647339adffbd6bd2972c4f2674b4e122603e967e9`;
the modified worker SHA-256 is
`c0c3e4c1b573a560eb5e6bb8c869b4e1ab9f9f786060586d9b26d0ffddc22dd5`.

An unused, identifying optional project URL and a local path in the archived
BRASIER README were sanitized. Three Grid'5000 orchestration scripts with
local paths were omitted, and their entries were removed from the derived
source map. The BRASIER README provenance and source hashes were updated. The
original protocol SHA-256 was
`8786d9ef5c202e506e1f857530ca76ec8bd527f89310436bd8e8d5c78b3d65fb`;
the derived protocol SHA-256 is
`e20ff990ee8041dc5b10cdc70bfa628f523909ffbccffe57081338bb95b85e31`.
The original `stage` value is retained because the archived analyzer expects
it; it describes the *historical* protocol, not this derived copy. This copy
was created after the historical study and is **not a new preregistration**.
The original reconstructed manifests point to the historical protocol hash and
cannot be passed unchanged as manifests for this derived copy.

The archived BRASIER provenance records that licensing was unknown at capture.
The owner has since authorized redistribution; the BRASIER, JaxMARL and RAGE
licenses are included. Secondary Zhu and common-observation OLS analyses use
separate addenda and are not included in this replay archive.

## Verify without running simulations

From the repository root, after preparing the Python environment described in
the root README:

```bash
.venv/bin/python scripts/verify_brasier_external_replay.py
.venv/bin/python -m pytest --noconftest tests/test_verify_brasier_external_replay.py -q
```

The preflight checks the scientific parameters and 245 source hashes, the
explicit derived provenance, and BRASIER source hashes. The tests use synthetic
arrays for serialization. They do **not** validate the installed simulator,
the behavior of a complete run, numerical agreement with the historical banks,
or the statistical assumptions. Runtime compatibility on a fresh machine is
not yet verified.

## Run the comparison

These commands **run simulations**. Each territory creates 11 × 2,816
observation episodes and 36 × 4,096 separate reference episodes. That is
178,432 trajectories per territory, or 14,274,560 for all 80. One earlier
same-seed full-bank replay took approximately 1 hour 15 minutes and 718 MB peak
memory on one CPU core; machine, dependency and initialization costs can make
new runs faster or slower. Outputs can be large. Use the pinned Python
packages, run from the repository root, and leave the output directory new.
For one territory:

```bash
archive="$PWD/evidence/brasier-external-20261205"
protocol="$archive/configs/brasier_external_cohort_v1_seal.json"
seed=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["seeds"]["forecast_day"][0])' "$protocol")
PYTHONPATH="$archive/src:$archive/third_party/JaxMARL:$archive/third_party/brasier/src" \
  .venv/bin/python "$archive/scripts/run_brasier_external_cohort.py" \
  --protocol "$protocol" --context forecast_day --seed "$seed" \
  --output "$PWD/runs/brasier-external-replay/$seed"
```

For all 80 territories, use a fresh output directory and stop on the first
failure:

```bash
archive="$PWD/evidence/brasier-external-20261205"
protocol="$archive/configs/brasier_external_cohort_v1_seal.json"
.venv/bin/python -c 'import json,sys; p=json.load(open(sys.argv[1])); [print(c,s) for c,ss in p["seeds"].items() for s in ss]' "$protocol" |
while read -r context seed; do
  PYTHONPATH="$archive/src:$archive/third_party/JaxMARL:$archive/third_party/brasier/src" \
    .venv/bin/python "$archive/scripts/run_brasier_external_cohort.py" \
    --protocol "$protocol" --context "$context" --seed "$seed" \
    --output "$PWD/runs/brasier-external-replay/$seed" || exit 1
done
```

Once every unit completes, the following analyzes the generated banks with
all primary comparators and audits their structure. It expects exactly the 80
unit directories and a new analysis output directory:

```bash
PYTHONPATH="$archive/src:$archive/third_party/JaxMARL:$archive/third_party/brasier/src" \
  .venv/bin/python "$archive/scripts/analyze_brasier_external_cohort.py" \
  --protocol "$protocol" --input "$PWD/runs/brasier-external-replay" \
  --output "$PWD/runs/brasier-external-analysis"
```

A failed or partial unit remains on disk for inspection. The generator refuses
to overwrite it; resolve the failure and choose a new output directory before a
new attempt. A full replay has not been run with this modified archive.
