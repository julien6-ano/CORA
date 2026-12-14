# Recorded experiment material

This repository contains selected results and audits, not the complete
episode banks or every trace from the studies. See the root README for the
bundled BRASIER simulator and the JaxMARL dependency.

- `outputs/prospective_grid5000/final-20261205-monitor/merged/` contains the
  recorded prospective results and report.
- `outputs/brasier-external-recovery-orchestrator-20261205/` contains selected
  results and audits. The BRASIER campaign's metadata were reconstructed
  after a failure.
- `outputs/retrospective-baselines-20261212/jaxnav_analysis_partial_v2.json`
  contains a corrected retrospective analysis.
- `evidence/jaxnav-external-analysis.json.gz` is a losslessly compressed copy
  of the JaxNav external-baseline analysis. The uncompressed file exceeds
  GitHub's per-file limit. Its SHA-256 digest after decompression is
  `f521fbe802db5e370978d2013fe4cbe122d4b786335453340231ee2f033751a9`.

Historical report scripts retain their original text when needed to recognize
archived files or preserve recorded fingerprints. Some sealed protocols expect
earlier source paths and hashes. The selected data and current simulator
setup do not establish an exact replay of all campaigns, the validity of the
physical assumptions, or equal end-to-end costs across methods.

The prospective `merged/` directory also includes the controlled and
calibrated result sets and reports, plus the summary. These files are archived
outputs; their presence does not replace the missing episode banks.

The [derived prospective replay archive](prospective-20261205/README.md) preserves
the experiment code and numerical settings with sanitized metadata. Two
[reference units](prospective-reference/README.md) provide recorded inputs
and comparison instructions for one scene in each simulator.

The [JaxNav deep-study archive](jaxnav-deep-20261205/README.md) contains
a derived replay setup for the 200-scene evaluation and its recorded
calibration thresholds, without the original raw unit artifacts.

The [JaxNav external-baseline package](jaxnav-external-reproduction/README.md)
contains a metadata-redacted source snapshot and its derived seal.

The [BRASIER external comparison archive](brasier-external-20261205/README.md)
provides a derived protocol and a serialization fix for fresh runs. The
original episode banks and reconstructed manifests are not included.
