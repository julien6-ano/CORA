# Prospective campaign replay archive

This is a **derived replay archive** of the December 5, 2026 prospective
campaign. Its 86 scene seeds, simulator parameters, comparisons and numerical
calibration values match the historical final protocol. Its archived Python
sources are byte-identical to the historical snapshot, including the BRASIER
adapter and the JaxMARL sources. The archive is not the original signed or
frozen artifact, and a successful preflight is not a new experiment or a
verification of past results.

## Metadata changes

The pilot manifest had two local paths. They are replaced with a redacted path.
The archived BRASIER README also had a local path. The historical root
`pyproject.toml` included an unused, identifying optional diagram dependency;
that optional entry was removed. The BRASIER README digest in
`CORA_PROVENANCE.json`, the final source map, the pilot-manifest references and
the exploratory calibration digest were updated accordingly. The pilot's
recorded historical source hashes remain historical records; no pilot was
rerun. The old Grid'5000 node receipt and submission shell script are omitted.

| Artifact | Original SHA-256 | Derived SHA-256 |
| --- | --- | --- |
| Final config | `8ecb6b3610af806ce12ffdbcdce3c7c9aaa065cf0465df6fb68ed071833066ed` | `30f5398e77f6071e5ecd400e0cf6315574920f7c5678e1635cfa092bf7afc53c` |
| Pilot manifest | `31e31823905114d0efb0f8aaf71b47ecd19e2426a1f6b01b508155f4525589a7` | `a69ae6caae882953bb8df18dd69e6efb5ba1a46e314cce6fac8df6ce5ad9e3be` |

Only two of the 234 hashed source entries changed: root `pyproject.toml` and
`third_party/brasier/CORA_PROVENANCE.json`. None of the 230 hashed Python
sources changed. Recomputing these hashes creates a new, derived seal; it does
not recreate the historical seal or establish when the original protocol was
frozen. The historical BRASIER provenance records that licensing was unknown
at capture time. The owner has since authorized redistribution; the supplied
BRASIER license is included alongside the JaxMARL and RAGE licenses.

## Check without running experiments

From the repository root, after preparing the Python environment described in
the root README:

```bash
.venv/bin/python scripts/verify_prospective_replay.py
.venv/bin/python -m pytest --noconftest tests/test_verify_prospective_replay.py -q
```

The first command checks source hashes, pilot and calibration digests, and the
archived runner's pre-simulation conditions. It intercepts the runner before
it creates output or calls a simulator. It cannot establish runtime
compatibility, numerical agreement or the validity of scientific assumptions.

## Replay one shard

The following command **does run simulations**. It keeps the archived protocol
unchanged and runs the first of 86 shards. That shard also runs the controlled
cases. It requires the archived pinned dependencies and may take substantial
time and memory. Run it from the repository root and use a new output path:

```bash
archive="$PWD/evidence/prospective-20261205"
PYTHONPATH="$archive/src:$archive/third_party/JaxMARL" \
  .venv/bin/python "$archive/scripts/run_prospective_campaign.py" \
  --config "$archive/inputs/final_config.json" \
  --pilot-manifest "$archive/inputs/pilot_manifest.json" \
  --output "$PWD/runs/prospective-replay-shard-0" \
  --shard-index 0 --shard-count 86
```

Run all shard indices from 0 to 85 to execute the full configuration. The
recorded results in the parent evidence index can be used for comparison, but
this archive does not include every original episode bank. Changes in hardware,
Python or numerical libraries can affect replay. The recorded pilot and the
reported outcomes should not be treated as newly collected independent data.
