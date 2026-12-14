# Assumptions and results matrix for the in-depth campaign

> Historical campaign numbering differs from the later article. See the [claim mapping](README.md#historical-claim-numbering).

Status as of December 5, 2026. The JaxNav campaign is complete and audited; the
4,096-episode BRASIER pilot is complete and audited. The probabilistic bounds
below concern mean returns, not the safety of each trajectory. Conditional
assumptions and numerical solver tolerance remain limits on the conclusions.

| Assumption | JaxNav: independent calibration and evaluation | BRASIER: precision pilot and exploration |
|---|---|---|
| H1 — fixed controllers, continuation and paths | Fixed controllers; atomic installation of organizations. The physical equivalence of successive reorganization paths is not tested. | Controllers and final organization are fixed in each episode; the pilot does not establish the physical effect of a sequence of reorganizations. The experimental shared-charging adapter changes the simulator and is analyzed separately. |
| H2 — access, graph and costs | Access and nominal costs are declared and checked in code; transitions are not executed physically. | Catalog, access and costs are declared by the protocol; physical costs and transitions are not established by the pilot. |
| H3 — model error | Bound calibrated per context on 80 distinct scenes, with a marginal guarantee conditional on exchangeability and tolerances; exhaustive diagnostic on 200 test scenes, not a proof for each future scene. | Paired calibration method implemented and checked in synthetic simulation. Four development territories per context do not constitute compliant calibration; the assumption remains undetermined for a future native scene. |
| H4 — observation noise | Returns deterministic conditional on scene and controller; separate numerical limits apply. This does not cover stochastic trajectories. | Concentration bounds conditional on returns in [0,1] and independent episodes; these conditions come from the experimental construction and assumptions, without formal proof of numerical support or physical distribution. |
| H5 — design fixed before observations | Designs and seeds fixed before the new scenes; traces and fingerprints audited. The program that created the initial calibration freeze was not attested before it ran; see the protocol. | Pilot prefixes and seeds fixed before execution; no final in-depth evaluation should be inferred from the pilot or exploration. |

## Scope by claim

- **C1, information and precision.** The three JaxNav designs have the same
  budget of 12 calls. Repeating a deterministic trajectory does not provide a
  new draw. Compare common targets when comparing widths; fractions of finite
  intervals and amplification are distinct. BRASIER currently provides
  development measurements of cost and precision.
- **C2, conditional conservatism.** Synthetic controls check the new calibration
  under its assumptions and illustrate failure under distribution shift. The
  empirical results and H3 diagnostics for 200 JaxNav scenes per context appear
  in the campaign report. They do not turn H3 into a deterministic bound. The
  BRASIER pilot does not validate H3 on new territories.
- **C3, decision utility.** Preregistered JaxNav comparisons concern paired regret
  differences under restricted access. The shared-passage scenario has
  numerically nonzero interactions but did not produce an untested selection
  meeting the stated criterion. A pilot with insufficient precision would not
  establish that CORA has no utility in BRASIER.

Detailed results and risk allocation are in the audited protocols and outputs:
JaxNav (not included: `jaxnav_deep_campaign_protocol_20261205.md`),
BRASIER (not included: `brasier_precision_prefix_pilot_20261205.md`), and
paired calibration (not included: `paired_h3_calibration.md`). On December 5, 2026, the author
stated that publication of the BRASIER code was authorized; no public repository
or reviewer access had yet been established.
