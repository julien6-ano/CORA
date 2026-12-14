# JaxNav: independent in-depth evaluation of C1–C3

> Historical campaign numbering differs from the later article. See the [claim mapping](README.md#historical-claim-numbering).

Two hundred new scenes per context, following 80 calibration scenes per context, were evaluated and audited. Under restricted access, CORA reduces regret relative to the best tested organization in isolated rooms and relative to the point estimate in the shared passage. The corrected bootstrap intervals for both results exclude zero. They do not establish a general advantage over all comparators: the other two observed primary differences are exactly zero, without intervals or a conclusion of equivalence.

Protocol, preselection and limitations (not included: `jaxnav_deep_campaign_protocol_20261205.md`) · Sealed numerical report (not included: `../outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-20261205/report.json`) · Audit of the 200 units (not included: `../outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-20261205/audit.json`) · Standalone figure (not included: `../outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-20261205/jaxnav-primary-comparisons.pdf`).

The comparison figure was prepared as a standalone document and is not included in this repository. It was not included in the manuscript because of the eight-page content limit. It shows only the new primary family; the figure already in the paper corresponds to the previous campaign.

## C1 — Information and precision

At an equal budget of 12 deterministic calls, the rank/repetition design identifies **14/20** contrasts and the broad and decision-oriented designs **20/20**, in each context and access condition. Repetitions do not produce new random trajectories. The structural diagnostic κ is 0 for observed targets; here it is 4 or 6 for identifiable unobserved targets. It is calculated by optimizing model error, not by using only the norm of the weights.

The post hoc width study compares the same targets on the same scene; it includes the status-quo target, whose interval has zero width. This differs from the width comparison in the previous study, which excluded the status quo. In the shared passage, the mean decision-oriented minus broad width is **+0.089** under full access and **−0.505** under restricted access; both designs make all 20 targets finite. Excluding the status quo from the 20 common targets gives differences of +0.094 and −0.532, respectively; their signs do not change. The decision-oriented design therefore does not universally dominate in precision. In isolated rooms, mean differences are of order 10⁻⁸ or less, at the numerical scale of the solvers: they do not justify a conclusion about physical precision. Descriptive intervals and all comparisons are in the post hoc analysis (not included: `../outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-20261205/width-posthoc.json`).

## C2 — Conditional conservatism

With the decision-oriented design, intervals are finite for all 20 targets and simultaneously cover reference gains in **200/200** isolated scenes and **197/200** shared scenes. The descriptive 95% Wilson intervals are [98.1 %, 100 %] and [95.7 %, 99.5 %], respectively, without multiplicity correction. No model is declared incompatible in these groups. Observed coverage, even at 100%, does not establish a guarantee for every future scene.

The H3 bound is set by the 78th of the 80 calibration scores per context: 2.26494×10⁻⁷ in isolation and 0.664880 in the shared setting. The final full-catalog diagnostic classifies it as satisfied in **180/200** isolated scenes and leaves **20/200 numerically uncertain**; it classifies it as satisfied in **196/200** shared scenes and violated in **4/200**. An H3 violation does not necessarily cause interval failure. The bound is marginal for a new exchangeable scene, not an individual deterministic bound; calculations use floating-point solvers.

Under restricted access with the decision-oriented design, **0/200** decisions have a negative net gain in each context; the descriptive 95% Wilson upper bound is about 1.9 %. Gain is measured on the scene's deterministic trajectory, not on the safety of each future execution. CORA remains at the status quo in 6/200 isolated scenes and 0/200 shared scenes. All rates and intervals (not included: `../outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-20261205/rates-posthoc.json`) are descriptive post hoc analyses, without simultaneous correction.

## C3 — Decision utility

The prespecified primary family contains eight possible comparisons, including four BRASIER cells even though precision did not allow them to be run. The table uses only the decision-oriented design, restricted access, and paired regret differences: a negative value favors CORA. Intervals use paired bootstrap by scene, corrected for the family's eight comparisons; they are approximations. They are conditional on the calibrated and then frozen H3 threshold: resampling does not include the 80 calibration scenes and does not propagate variability from a new calibration.

| Context | Comparator | CORA − comparator | Corrected interval |
| --- | --- | ---: | --- |
| Isolated rooms | Best tested | −0.0483 | [−0.0861 ; −0.0270] |
| Isolated rooms | Point estimate | 0 | Unavailable: 200 zero differences |
| Shared passage | Best tested | 0 | Unavailable: 200 zero differences |
| Shared passage | Point estimate | −0.0962 | [−0.1772 ; −0.0328] |

Mean regret for CORA / best tested / point estimate is **0 / 0.0483 / 0** in isolation and **0.00033 / 0.00033 / 0.09649** in the shared passage, respectively. In isolation against best tested, CORA has lower regret in **78 scenes**, higher regret in **0**, and equal regret in **122**. In the shared passage against the point estimate, it has lower regret in **15 scenes**, higher in **1**, and equal in **184**. These counts are descriptive; ties use a numerical tolerance of 10⁻¹⁰ on regret differences. The exhaustive oracle has privileged access and its cost is separate from the methods' budgets. Equality of the two selectors on these scenes does not prove general equivalence.

CORA selects an untested organization in **78/200** isolated scenes, or 39 % [32.5 %, 45.9 %] by a descriptive Wilson interval. The 29 factorial contrasts defined by geometry reveal interaction above the numerical threshold in **0/200** isolated scenes and **200/200** shared scenes. In the latter, CORA selects an untested organization in **0/200** scenes. No native case therefore combines numerically nonzero interaction with a certified gain for an untested organization. Interaction classification is post-selection and exploratory; the marginal H3 guarantee does not become conditional on this subgroup.

## Assumption coverage and costs

| Assumption | Status in this JaxNav campaign |
| --- | --- |
| H1 — installation and controllers | Fixed controllers and organization installed atomically before the trajectory; transitions during execution are not covered. |
| H2 — access, graph and costs | Access and paths are checked in the finite catalog; nominal cost of 0.01 per permutation, without physical cost measurement. |
| H3 — structural error | Marginally calibrated per context on 80 independent catalogs, under exchangeability; final diagnostic has numerical uncertainty, not a guaranteed individual bound. |
| H4 — noise | Return deterministic conditional on the scene, key, and controller; no generalization to a stochastic mean. |
| H5 — fixed design | Probe designs, allocations, comparators, and primary family fixed before the new scenes; both access variants share the same scenes. |

The eight calibration allocations consumed 5.55 core-hours, and the eight final allocations 12.93 core-hours, according to OAR times and the eight reserved cores. Calibration ran 11 520 probe calls and 3 200 reference calls; final evaluation ran 28 800 and 8 000, respectively. These totals include the three designs and both access conditions across both contexts; they are not the budget of a single method. The 80 calibration units and 200 final units each passed the independent audit of fingerprints, budgets, values, and regrets; the audit does not independently solve every linear program.

A first final unit was replayed locally from the sealed snapshot: banks, references, and selections agree to 10⁻⁶ absolute tolerance; see the reproduction report (not included: `../outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-replay-local-20261205-comparison.json`). Provenance limitations of the initial calibration freeze are explained in the protocol. BRASIER belongs to a separate pilot; no confirmatory BRASIER decision conclusion is inferred from the JaxNav results.
