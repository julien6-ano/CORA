# New prospective CORA campaign

> Historical campaign numbering differs from the later article. See the [claim mapping](README.md#historical-claim-numbering).

This campaign is distinct from historical campaigns. Both domains use the same
reconstruction and decision functions in `src/cora/reconfiguration/prospective.py`.
Archived BRASIER traces are not used as observations in this campaign.

## Questions and data

- **C1**: adding tested organizations versus repetition at equal budget,
  identifiability, interval width, and amplification. In JaxNav, repetitions are
  logical rereads of a deterministic episode: they are not new random episodes.
- **C2**: simultaneous coverage, fraction of covered and finite targets,
  inconsistencies, abstentions, and potentially harmful decisions. Structural
  bounds are declared before observations and remain assumptions.
- **C3**: CORA's regret and net gain compared with the status quo, the best
  observed organization by direct lower bound, and a point estimate. All four
  methods share observations, constraints, and costs.

JaxNav tests separate spaces and a shared passage; its reference values are
deterministic returns conditional on a scene. BRASIER tests the `forecast_day`
and `open_season` scenarios on distinct territories. Calibration, observation,
and reference banks use separate keys; shared keys pair organizations within
each bank. The BRASIER reference is a finite Monte Carlo estimate with
uncertainty, not an exact true value. Its exhaustive calculation is outside
the methods' budget and its cost is reported separately.

Each scene is analyzed under full and restricted access. Unobserved but
reachable organizations remain targets; states forbidden for experiments are
never presented as observations. Reconfiguration paths and their costs follow
the declared graph; simulators install the final organization atomically before
continuation and do not execute intermediate states.

## Assumptions and interpretation

| Assumption | Status in the campaign |
| --- | --- |
| H1 | Fixed controllers and atomic installation; equivalence of physical paths not tested. |
| H2 | Catalog, access, graph, and costs declared and checked at the state level; physical transitions not executed. |
| H3 | Structural bound fixed before evaluation and assumed even when derived from calibration. Measured residuals do not prove a global bound. |
| H4 | JaxNav deterministic conditional on scene. BRASIER: Hoeffding bounds conditional on the analytical return bound and independent episodes per organization; pairing across organizations is retained. |
| H5 | Probes, observation counts, and weights computed from the public design and fixed before test returns. |

Intervals concern mean returns and do not guarantee trajectory safety. Empirical
coverage does not establish H3 or H4. References, including exhaustive
evaluation results, are never supplied to the selector. Statistical units are
scenes and territories, not repetitions within the same world. Absence of a
difference is not proof of equivalence.

In BRASIER, the maximum of Monte Carlo means can overestimate the maximum of
the true expectations: absolute regret is therefore descriptive and must not
be presented as exact. The common estimated oracle cancels in paired regret
differences between two methods, but the selected organizations' values retain
Monte Carlo uncertainty.

## Reproducibility and execution

The pilot uses `configs/prospective_pilot_v1.json`. Its number of worlds and
budgets are deliberately too small for a scientific conclusion. Each new run
requires a nonexistent output directory:

```bash
PYTHONPATH=src:third_party/JaxMARL .venv/bin/python scripts/run_prospective_campaign.py \
  --config configs/prospective_pilot_v1.json \
  --output outputs/prospective-pilot-NOUVEAU
```

The manifest records parameters, source fingerprints, status, and observed
costs. JaxNav traces are sealed; BRASIER archives its raw banks and their
fingerprints. Per-scene results, design comparisons, and summaries are separate.
An error leaves a failure archive without deletion.

The final evaluation requires a separate configuration, an unmodified completed
pilot manifest, disjoint seeds, and a primary analysis declared before execution.
Its feasibility depends on pilot measurements and quotas. Historical results and
partial outputs do not replace this evaluation. Intervals across scenes do not
automatically account for all Monte Carlo reference uncertainty.

The expanded resource pilot uses `configs/prospective_pilot_64_v1.json`. Once
this pilot is complete and verified, the final protocol can be produced only
once with `scripts/freeze_prospective_final.py --pilot-manifest <manifest>
--output <nouveau-fichier.json>`. The freeze preserves fingerprints of sources
and the pilot, test seeds, the eight primary comparisons, exclusion rules, and
the indicative sample-size rationale. Variance estimated from two scenes does
not establish statistical power: the effect sizes chosen for sizing are
conventional, and any budget limits must accompany the conclusions.

The `scripts/prospective_grid5000.py` launcher reserves and monitors allocations;
the campaign program accepts independently finalized batches.
`scripts/merge_prospective_campaign.py` requires every expected batch and checks
fingerprints before producing a merged report. Commands and identifiers for an
actual run are kept with its manifests; partial outputs or a test merge do not
constitute a completed scientific campaign. Runtimes include reference
generation, whose episode counts are accounted for separately.

The final campaign of December 5, 2026 and its automatic monitoring are
described in the Grid'5000 guide (not included: `prospective_grid5000_followup.md`). All nine
batches are complete and verified; results and limitations are detailed in the
final report (not included: `prospective_final_audit_20261205.md`).

A controlled numerical study is kept separately in `controlled_results.json`
and `controlled_report.json`. It compares worlds whose residual is constructed
within the stated bound with worlds where a checkerboard interaction violates
that bound. Gaussian noise and references are known by construction. This
control does not establish the simulators' assumptions. For the simulators, an
H3 minimax diagnostic is calculated after the decision on the finite reference
catalog, with reference uncertainty when present; it does not validate H3 for
future scenes.

## Third environment

An independent, exploratory SMAX extension (not included: `prospective_smax_extension.md`)
was later frozen and run with the same CORA selector. Its four comparisons are
later than and separate from the eight primary JaxNav–BRASIER comparisons; its
limitations include an assumed structural bound and the absence of intermediate
transition execution.
