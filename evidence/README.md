# Recorded experiment material

This repository contains selected results and audits, not the complete
episode banks or every trace from the studies. See the root README for the
external JaxMARL and BRASIER dependencies.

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
earlier source paths and hashes. The selected data and external dependency
setup do not establish an exact replay of all campaigns, the validity of the
physical assumptions, or equal end-to-end costs across methods.
