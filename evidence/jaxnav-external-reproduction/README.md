# JaxNav external-baseline cohort

This package prepares a metadata-redacted derivative of the historical source
snapshot for the 200-scene JaxNav external-baseline study. It preserves the
scientific protocol, calibrated bounds, assessment seeds, simulator and
selector code used by the frozen study. It includes the source licenses and
their required copyright notices.

The derivation removes personal local paths from examples and old cluster
launchers, and removes an unused optional diagram dependency. The BRASIER
metadata manifest is updated to match its redacted README. The modified file
hashes and the hashes of both historical snapshots and seals are listed in
`provenance.json`. The archive contains a **new seal**. It is not the original
seal, and historical unit status files do not match it. These changes do not
establish anonymity.

## Verify the package

From the repository root, after installing the dependencies, choose a path
that does not exist:

```bash
.venv/bin/python scripts/prepare_jaxnav_external_reproduction.py \
  --output /tmp/cora-baseline-preflight
```

Preparation checks the archive, the derived protocol and source hashes, and
the BRASIER manifest. It extracts the source into the new directory. It does
not start any simulation.

## Run the study

The following command prepares a separate new working directory and runs all
200 fixed seeds sequentially, then runs the frozen external-baseline analysis.
It is a large computation, not a smoke test. The original retrieved units
occupied approximately 823 MB before filesystem overhead; the analysis output
was approximately 113 MB. Runtime and memory depend on the machine.

```bash
.venv/bin/python scripts/prepare_jaxnav_external_reproduction.py \
  --output /tmp/cora-baseline-full-run --run
```

The command uses the current virtual environment and the frozen source tree
in the new directory. The archive retains its historical Python dependencies
in `requirements-lock.txt` and `pyproject.toml`. Use a compatible Python 3.11
or 3.12 environment and check installed dependency versions before interpreting
numeric differences. The run has not been tested end to end as part of this
package preparation. Failed units remain in the output directory; the launcher
does not silently retry or resume them.

The study includes restricted access with 12 observation queries and complete
access comparisons at budgets of 100 and 256. The baseline variants and their
scope are specified in the included comparison protocol. The previously
calibrated model-error bounds are fixed; their marginal interpretation depends
on the stated assumptions.

The original 200 raw units and the 80 calibration units are **not included**
here. A new complete run can reproduce the computation, but cannot by itself
authenticate every historical trace or establish bitwise equality with the
archived campaign. The separately retained analysis is a record of past
results, not a substitute for those missing raw units.
