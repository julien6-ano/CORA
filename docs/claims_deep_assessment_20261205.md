# In-depth evaluation of CORA claims — log

> Historical campaign numbering differs from the later article. See the [claim mapping](README.md#historical-claim-numbering).

Status: **analyses and pilots completed; confirmatory BRASIER campaign not run**. This document distinguishes completed independent results from development work. It does not replace the protocols or raw data.

## Bounds and controls

- H3 calibration by paired differences is implemented in
  `src/cora/reconfiguration/paired_h3.py`. Its validity is marginal and depends
  on the assumptions explained in `docs/paired_h3_calibration.md`.
- On historical BRASIER banks, retrospective analysis gives a less precise
  paired H3 bound than the unpaired reference at 64 episodes; see
  `docs/paired_h3_archive_exploration_20261205.md`. This is not a confirmatory
  comparison at new budgets.
- The synthetic control for the new calibration, including deliberate
  distribution shift, is described in
  `docs/paired_h3_controlled_validation_20261205.md`. It is not a native
  experiment.
- Regret comparisons with bounded reference uncertainty are in
  `src/cora/reconfiguration/confirmatory_analysis.py`; bootstrap assumptions
  and risk allocation are detailed in `docs/confirmatory_inference.md`.

## Completed campaigns and pilots

- **BRASIER — precision pilot**, Grid'5000 job 7122224: four independent
  territories per context, frozen prefixes 256, 1 024, and 4 096; see
  `docs/brasier_precision_prefix_pilot_20261205.md`. These territories are
  development data and cannot be reused for calibration or final testing. The
  `cora-brasier-precision-watch-20261205.service` service retains and audits
  available prefixes, including in the event of interruption.
- **JaxNav — independent calibration**, eight Grid'5000 jobs, 80 scenes per
  context: units were retrieved and audited. Conformal rank 78/80 gives bounds
  of 2.26494×10⁻⁷ in isolated rooms and 0.664880 in the shared passage. Their
  scope is marginal and depends on exchangeability. Sources, calibration, and
  protocol are under `outputs/jaxnav-deep-frozen-root-20261205/`. The 200 final
  scenes per context were retrieved and audited after the analysis and bound
  were frozen; results by claim are in
  `docs/jaxnav_deep_campaign_results_20261205.md`.

At 1 024 episodes, the eight BRASIER pilot territories give median contrast
radii around 0.033 for median raw signals around 0.002; no lower bound on net
gain among observed contrasts is positive. Under the same risk budget, the
paired Bernstein H3 bound is about 20 % narrower than individual Hoeffding on
this small pilot, but remains close to 0.06. These are development results, not
compliant calibration: four territories per context are insufficient.

Both contexts and access conditions can share seeds: their views must not be
added as independent statistical units. The only confirmatory outputs will be
those associated with a freeze preceding the corresponding results. The BRASIER
snapshot's license is not specified. On December 5, 2026, the author stated that
publication of the code was authorized; no public repository or effective
reviewer access had yet been established.

## Audited JaxNav results

Under restricted access and the decision-oriented design, CORA minus best tested
is −0.0483 [−0.0861 ; −0.0270] in isolated rooms and 0 in all 200 passage
scenes. CORA minus point estimate is 0 in all 200 isolated scenes and −0.0962
[−0.1772 ; −0.0328] in the passage. Intervals use paired bootstrap by scene,
corrected for the eight predefined comparisons and conditional on the
calibrated, frozen H3 bound. They do not propagate variability from a new
calibration; constant zero effects do not establish equivalence.

Simultaneous coverage of the 20 intervals is 200/200 isolated scenes and 197/200
shared scenes. H3 is satisfied/violated/uncertain in 180/0/20 and 196/4/0
scenes, respectively; calibration remains marginal and conditional on
exchangeability. An interaction is detected in 200/200 shared scenes at the
fixed numerical threshold, but CORA selects no untested organization there: the
requested favorable case under interaction is not demonstrated. Provenance
limitations, costs, and analysis details are documented in the report above.

The [H1–H5 matrix by experiment](claims_hypotheses_matrix_20261205.md)
distinguishes controlled, calibrated, and unestablished assumptions.

## Integrity and additional checks

An independent statistical review recalculated the four primary JaxNav effects,
the conformal rank, and coverage without added tolerance. It confirmed that the
mean improvement in the passage against the point estimate rests on 15 favorable
scenes, one unfavorable scene, and 184 ties; in isolated rooms against best
tested, the counts are 78, 0, and 122. These are distributions of differences,
not proof of universal advantage. Forty-two targeted tests of bounds, statistics,
diagnostics, pilots, and the charging adapter passed; third-party library
deprecation warnings remain.

The exploratory BRASIER rectangle calculation stopped after two banks. The exact
cause is unknown; outputs and the failure were retained. Recovery of the six
missing cells was started from the original snapshot, with a separately attested
coordinator and without overwriting complete banks. Independent audit confirms
key separation and absence of duplicates. This recovery after partial
observation remains exploratory and is not a new preregistration.

As an intermediate update, the first BRASIER pressure batch at 256 episodes is
complete: two forecast-day territories, each assessed at central and increased
pressure, for four paired units. CORA and conservative best tested retain the
status quo in all four units; none of the 44 paired lower bounds on tested gain
is positive. The four interaction intervals, corrected for the eight planned
units, contain zero. These development data use a finite Monte Carlo reference
and an assumed H3 bound; they establish neither absence of interaction nor lack
of utility. The open-season context was also audited: over eight units, the
conservative selectors retain the status quo, all 88 paired lower bounds are
nonpositive, and all eight corrected interaction intervals contain zero. The
pilot report details the scope of these findings.

The BRASIER charging rectangle is now complete and audited over two territories,
two capacities, and two banks of 256 episodes per cell. With one space, 15–25 %
of eligible charging requests are denied; all eight simultaneous intervals for
the fixed contrast include zero. This does not establish absence of interaction
and does not test a CORA decision. Four micro-pilot episodes were reproduced
exactly; no replay of a final BRASIER unit is possible because no such cohort was
run. See `docs/brasier_charging_rectangle_development_20261205.md`.

The Grid'5000 pilot at 4 096 episodes is complete: 24 prefixes from eight
territories were audited. Under the same conservative risk budget across
scenes, prefixes, and methods, median paired Bernstein H3 upper bounds are
0.01663 / 0.01620 (forecast / open), versus 0.03831 / 0.03799 for individual
Hoeffding. Four territories per context do not permit the planned independent
calibration. The extrapolated cost of the full 80 + 200 campaign, with a 50 %
margin, is about 809 core-hours, versus 282 core-hours available in the final
budget; this projection excludes some overhead. See
`outputs/brasier-precision-prefix-grid5000-20261205/feasibility-final.json`.

A positive net gain for an already tested organization is observed in both banks
of one forecast development territory. After additional post hoc correction
across inspected scenes, prefixes, and banks, the lower bound remains positive
in the observation but the reference lower bound includes zero. This suggests a
signal sometimes stronger than the indicative 0.003 scale, without confirming
an untested organization or general utility. No new final BRASIER cohort had
been run at this stage.
