# BRASIER metadata recovery: post-incident protocol

Status: procedure proposed before inspecting performance. No performance result may be consulted to decide whether to recover, exclude, or analyze a territory. This procedure changes neither the original scientific protocol nor the original outputs.

## Observed incident

The first completed workers failed while writing the manifest, in `run_brasier_external_cohort.py` line 50: `TypeError: Object of type int64 is not JSON serializable`. The code writes `banks.npz` before this instruction. Wrapper logs also contain warnings about a missing `~/.bashrc`; the workers nevertheless reached the JSON exception. The executions remain OAR failures: the presence of a bank must not be presented as a successful job.

## Recovery rules fixed before inspection

Proposed script: `scripts/repair_brasier_external_manifests.py`; SHA-256 `47a5532646f659983e58e677c25911afac424aa2f0c173f060500104d3eaad7d`. If this hash changes, update this note and have the change reviewed before inspecting performance.

- Wait for retrieval and accounting closure of the ten jobs. Require OAR state `Terminated`, OAR code 256, and status `failed_retrieved` for each batch, and code 1, the expected seed and context, and exactly the documented JSON exception trace for each of the 80 workers. The script rejects any other failure or missing data. The wrapper accepts only the `.bashrc` warning above and its final failure message.
- Check the source archive hash, protocol hash and all sources it seals, numerical versions used by the workers, uniqueness of reconstructed seeds and partitions, ZIP entries and CRC, dimensions, finite values and declared support. Also check the order of tested organizations against reconstruction from the frozen sources. These checks do not summarize performance results.
- Produce a tree of **reconstructed** manifests in a new directory, with symbolic links to the unchanged original banks and a separate audit report. Preserve all original logs, archives, states, and errors. The `status: complete` field in reconstructed manifests satisfies the analyzer's historical schema and means only that the bank passed recovery checks; the `recovery` field records each worker's and OAR job's actual failure.
- No territory may be retained or excluded according to gain or regret. If a requirement fails or the full cohort is missing, stop recovery and document the discrepancy; do not adapt criteria to observed data.
- Require replay of the first preselected unit from the frozen sources, then compare the arrays, seeds, and metadata actually available with a tolerance of 10⁻⁶. A replay encountering the same JSON error requires independent checking of arrays and logs; the historical audit script requires two manifests and cannot be used unchanged without both. A matching replay concerns one unit and does not prove integrity of the whole cohort.

Episode keys are not stored in the NPZ files: they are **reconstructed** from the sealed seed and code. They are not independent attestation of the keys actually consumed. Likewise, bank fingerprints are calculated after failure: they can detect later changes but do not prove files were unchanged before their first calculation. The protocol does not reconstruct internal times or memory from a manifest that was never written. Data checks and reproduction establish neither H3 nor statistical independence of episodes.

## Planned analysis and compatibility

Once these checks are satisfied, retain the original analysis: 40 territories per context, the same assumed H3 bound, methods, 36- and 11-target views, budgets, and interval families. The 256-episode amendment remains a separate exploratory analysis. Results must visibly report this incident, the repair, and their limits; they must not be described as a cohort executed without error.

Static check: the primary analyzer `scripts/analyze_brasier_external_cohort.py` accepts the reconstructed structure: it checks its 80 directories, `status`, protocol, seeds, fingerprints, dimensions, support, and public metadata, then reads NPZ files through the links. This schema compatibility does not by itself prove recovery is valid. The analyzer and replay script must be run separately; the original automaton stops on failure and must not be bypassed by falsifying that state. Compatibility of the secondary analysis requires an additional check of its root path and amendment sources, not all of which are in the initial snapshot.

## Orchestration prepared, not started

The script `scripts/orchestrate_brasier_incident_recovery.py`, SHA-256 `e6f764cf20a4335fbb544a33dae5caa76d53b0a7f33a1c9635be08cc079681a9`, waits until the watcher completes retrieval and records `failed`, then makes a single reconstruction attempt. An exclusive marker is created before each step; a stop or failure is preserved without automatic retry. The original `state.json` file and OAR statuses are not changed.

Reconstruction uses the repair script and data in `outputs/brasier-external-cohort-grid5000-20261205/retrieved`, as well as sources extracted to `outputs/brasier-external-replay-frozen-unit-20261205/snapshot`. It writes to the new directory `outputs/brasier-external-reconstructed-20261205`. Snapshot, script, and amendment integrity must be checked first.

Before any performance analysis, orchestration waits for the local replay to finish, checks that it encountered the expected failure, and runs `scripts/audit_brasier_failed_replay.py` on both raw banks and their logs. It then requires `status: pass`, the preselected seed from `selected_seed.txt`, the snapshot hash, and current hashes of both banks and both logs. Success of this audit does not turn any failed jobs into OAR successes.

Primary and secondary analyses are each run at most once, from an isolated copy of sources with verified hashes, under `outputs/brasier-external-recovery-orchestrator-20261205/analysis-primary` and `analysis-zhu256`. The second uses the exploratory amendment and analyzer with pinned fingerprints. The separate OLS amendment on the same observations runs once after checking its sealed archive `366ebb973932c3f3aab54c04d50e7957d83eff924c1a4c33e9a8dfe584e4f110` and all its sources; it reuses banks without new simulation. Its local wall time is recorded. The report `rapport.md` will mention the incident at the outset and present this addition as exploratory, without confusing it with RAGE. All markers, logs, and the replay audit are retained in the same directory. Any anomaly stops the chain and preserves already produced outputs.

A syntax check, a synthetic report-generation test, and `python scripts/orchestrate_brasier_incident_recovery.py --dry-run` succeeded without launching reconstruction, replay, or analysis; at the time of the test, the watcher was still running. No orchestration service was started by preparation.
