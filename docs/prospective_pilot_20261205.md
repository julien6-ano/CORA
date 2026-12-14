# CORA prospective pilot of December 5, 2026

> Historical campaign numbering differs from the later article. See the [claim mapping](README.md#historical-claim-numbering).

This pilot checks integration and resources; it does not support a confirmatory
conclusion. It contains two scenes or territories per context and both access
conditions, for 16 simulator analyses. The same two scenes are used in paired
access conditions. The BRASIER reference is an independent Monte Carlo estimate,
and the structural bounds used in its analyses are assumed.

## C1 — Information and precision

For the pilot's primary designs, the 8 JaxNav probes make 14 of the 20 targets
identifiable in each scene. The 11 BRASIER probes make all 36 targets
identifiable in each territory. These fractions characterize the designs and
catalogs used, not a general superiority of CORA. Equal-budget comparisons
between adding and repeating tests are kept in the raw report; JaxNav
repetitions are logical and deterministic.

## C2 — Conditional conservatism

All 20 controlled numerical cases with valid bounds and noise simultaneously
cover their finite intervals. All 20 stress cases, where the bound is
constructed to be false, show a violation. This synthetic control does not
establish any guarantee in the simulators. The H3 diagnostic on the finite
catalog is compatible with the declared bound for the four JaxNav scenes and
remains uncertain for the four BRASIER territories, given the low precision of
the pilot references.

## C3 — Decision utility

The bounds used in this small pilot cause CORA and the best observed
organization to retain the status quo in all four BRASIER territories. For
JaxNav, decisions and regrets are archived for both methods. With two scenes per
context and small stochastic banks, these observations support neither a gain
nor equivalence.

## Execution and checks

Grid'5000 Nancy job **7121463** completed after 202 allocation seconds on eight
cores, including 151.85 seconds measured by the program, for approximately
0.449 billed core-hours. Retrieved data and the 16 individual results were
checked. One JaxNav scene and one BRASIER bank were replayed on the local
machine: compared returns and arrays are bit-for-bit identical. This is partial
reproduction, not a new independent evaluation.

Detailed results are in
`outputs/prospective_grid5000/cora-prospective-pilot-20261205-b/remote/output/`;
the reproduction check is `reproduction-check.json` in the run directory.
Descriptive C1–C3 figures and captions are in
`outputs/prospective-pilot-figures-20261205/`. A second pilot with a larger
BRASIER budget is described below.

# Second pilot: increased BRASIER budget

This second pilot is for **resource sizing and calibration**; it is not the
final evaluation and supports no confirmatory conclusion. Its territory seeds
are 985011 and 985012 in each of the two contexts of each simulator. Full and
restricted access reuse the same scenes: the 16 analyses correspond to eight
distinct scenes or territories by domain–context–seed combination, with **two
independent units per group**, not 16 independent units. Episode repetitions
are not additional territories.

## Budgets and reference

- **JaxNav**: eight probed organizations among 20 admissible targets, horizon
  120 and $\gamma=0.99$. Values are deterministic for each recorded scene;
  the full catalog is the reference for that scene. The C1 comparison at a
  budget of eight contrasts eight organizations with four logically repeated
  organizations: it creates no new noisy episodes.
- **BRASIER**: eleven probed organizations with 64 episodes each, for **704
  organization-episode observations** per analysis. The calibration bank has
  16 episodes per accessible organization: 576 under full access and 544 under
  restricted access. The independent reference bank covers all 36 organizations
  with 64 episodes each, for 2 304 episodes per analysis. These three costs are
  distinct; the 704 observations include neither calibration nor the exhaustive
  reference. The same random keys pair episodes across organizations.
- Raw calibration is recorded for diagnosis; **it is not used to adjust the
  structural bound** in this pilot. BRASIER calculations use assumed $\eta=0.1$
  and Hoeffding radii based on the declared support. The observation radius per
  organization is about 0.218; the reference-mean radius is about 0.238. BRASIER
  references remain finite Monte Carlo estimates whose uncertainty is not
  propagated into mean regrets.

## C1 — Information and precision

The eight JaxNav probes identify 14 of 20 targets in each scene. At an equal
budget of eight logical observations, four repeated probes identify four of 20
targets. The eleven BRASIER probes identify all 36 targets. In the separate
comparison at budget 44, eleven probes sampled four times identify 36 targets
versus ten for six repeated probes under the planned counts. These numbers
depend on the pilot's catalogs and designs; adding identifiable targets also
changes the set over which mean width is calculated, so those widths cannot be
compared as if the targets were identical.

## C2 — Conditional conservatism

All 20 controlled cases with valid bounds and noise simultaneously cover their
finite intervals; all 20 stress cases with a deliberately false structural
bound show a violation. These synthetic cases do not prove the assumptions for
the simulators.

In each JaxNav group, both scenes cover the **14 finite intervals**; the six
unidentifiable targets are not included in this indicator. The H3 diagnostic on
the finite catalogs of recorded scenes is compatible with the declared bound,
without establishing its validity for other scenes.

In each BRASIER group, the point estimates of references lie inside the finite
intervals for both territories. However, after accounting for reference radii,
simultaneous coverage is classified as **uncertain for both territories**; the
H3 diagnostic is uncertain as well. It would therefore be wrong to describe
these cases as confirmed coverage or proof of H3. Graph transitions are not
executed: the final organization is installed before continuation.

## C3 — Decision utility

The table shows descriptive mean regrets for CORA and the best tested
organization by its lower bound, calculated over two scenes per row. Reward
scales differ between simulators. The BRASIER reference is Monte Carlo; JaxNav
values concern the recorded deterministic scenes. No bootstrap comparison
interval is calculated with so few scenes.

| Domain and context | Access | CORA | Best tested |
|---|---|---:|---:|
| JaxNav, separate rooms | Full | 0.000 | 0.091 |
| JaxNav, separate rooms | Restricted | 0.000 | 0.075 |
| JaxNav, shared passage | Full | 1.338 | 1.338 |
| JaxNav, shared passage | Restricted | 0.542 | 0.542 |
| BRASIER, forecast day | Full | 0.00653 | 0.00653 |
| BRASIER, forecast day | Restricted | 0.00653 | 0.00653 |
| BRASIER, open season | Full | 0.00258 | 0.00258 |
| BRASIER, open season | Restricted | 0.00258 | 0.00258 |

CORA and best tested retain the status quo in all four BRASIER territories under
both access conditions. These observations illustrate pilot behavior: they
establish neither a generalizable advantage, equivalence, nor an operational
guarantee.

## Resources, integrity and provenance

Grid'5000 Nancy job **7121466**, on `gros-12.nancy.grid5000.fr`, finished with
code 0. The eight-core allocation lasted 736 seconds, including 691.12 seconds
measured by the program; the ledger reports **1.636 core-hours** billed. Peak
reported memory was 1 168 020 KiB, about 1.11 GiB. These measurements concern this
pilot and are not a guaranteed forecast for a larger campaign.

Retrieval is marked `verified`: 340 artifacts, 232 scientific sources, 16
individual results, 25 JaxNav seals, and eight BRASIER banks were checked. This
integrity check is not independent replication. The snapshot used has SHA-256
fingerprint `a57391a092d912a4943a8d4d94d086d2c1a85b521306e79bbc8aa53084e12f24`;
the configuration fingerprint is
`6c8876f0295aaeffa459618fb19e653423bdcdc10a265bbe6a137281e0565b22`.
The report is identified by
`9c065229f73e3342b87c424fb1d0370d6ee0305db1c1496804c01d41e722a488`.

The detailed results (not included: `../outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/remote/output/results.json`),
C1–C3 report (not included: `../outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/remote/output/report.json`),
manifest (not included: `../outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/remote/output/manifest.json`),
and retrieval verification (not included: `../outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/retrieval-verification.json`)
preserve the exact values and their provenance.
