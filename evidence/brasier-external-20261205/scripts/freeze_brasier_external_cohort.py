#!/usr/bin/env python3
"""Seal prospective comparison after independent JaxNav seeds are frozen."""
from __future__ import annotations
import hashlib,json,secrets
from pathlib import Path
from freeze_decision_probe_plans import new_seeds,all_ints
ROOT=Path(__file__).resolve().parents[1]
SEAL=ROOT/'configs/brasier_external_cohort_v1_seal.json'
JAX=ROOT/'configs/external_baseline_jaxnav_v2_seal.json'
JAX_HIST=[ROOT/'outputs/jaxnav-deep-frozen-root-20261205/configs/jaxnav_deep_calibration_seal.json',
          ROOT/'outputs/jaxnav-deep-frozen-root-20261205/configs/jaxnav_deep_final_seal.json']
SOURCES=('scripts/run_brasier_external_cohort.py','scripts/brasier_external_cohort_job.sh',
         'scripts/replay_brasier_external_baselines.py','scripts/analyze_brasier_external_cohort.py',
         'src/cora/benchmarks/rage.py','src/cora/vendor/rage_upstream.py','src/cora/benchmarks/alieva.py',
         'src/cora/benchmarks/published_baselines.py','src/cora/reconfiguration/confirmatory_analysis.py',
         'scripts/run_decision_probe_campaign.py','scripts/freeze_brasier_external_cohort.py',
         'scripts/brasier_external_cohort_grid5000.py','scripts/prospective_grid5000.py',
         'scripts/freeze_decision_probe_plans.py','pyproject.toml','requirements-lock.txt')


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if SEAL.exists():raise ValueError('Refusing to overwrite sealed protocol')
    if not JAX.is_file():raise ValueError('Independent JaxNav seed seal must exist first')
    exclude=set()
    for p in (JAX,*JAX_HIST):exclude.update(all_ints(json.loads(p.read_text())))
    seeds=[]
    while len(seeds)<80:
        for candidate in new_seeds(80-len(seeds)):
            if candidate not in exclude and candidate not in seeds:seeds.append(candidate)
    data={'stage':'sealed before new data','purpose':'Independent BRASIER external comparison; H3 assumed rather than calibrated',
      'seeds':{'forecast_day':seeds[:40],'open_season':seeds[40:]},
      'seed_exclusion':{'jax_seals_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (JAX,*JAX_HIST)},
          'other_registry':'all ints in configs/**/*.json and scene_seed fields in outputs/**/scene.json scanned by new_seeds',
          'cross_context_disjoint':True,'episodes':'partition_seeds uses distinct domain-separated SHA256 streams and rejects collisions'},
      'design':{'measurement_orgs':11,'target_orgs':36,'common_target_view_orgs':11,'observation_bank_per_arm':2816,
          'queries_per_method_cap':2816,'cora_balanced_queries_per_arm':256,'reference_bank_per_arm':4096,
          'cora_model_residual_bound_assumed':.1,'noise_alpha':.05,'no_model_certification':True,
          'costs':'same known normalized shortest-path final organization costs for every method',
          'budget':'cap in simulated organization-episodes, not accumulated deployment costs; actual calls separately reported',
          'methods':['conditioned','best_observed','point_estimate','status_quo','rage_budgeted','alieva_single_phase','od_linbai','sequential_halving'],
          'eligibility':'RAGE/Alieva 36 targets; OD/SH only 11 measured targets; common-11 sensitivity restricts every method',
          'zhu':'excluded: same-pool interface cannot recommend unmeasured arms; scheduling fails for this geometry and 2816 budget',
          'planned_risks':'0.01 reference family and 0.04 scene bootstrap, per target view; 8 context x comparator family',
          'primary':'paired mean regret differences CORA - [RAGE, Alieva-inspired, OD-LinBAI, SH], by context in all-36 view',
          'reference_mc':'paired empirical Bernstein; 0.01/(80 territories x 2 views x 4 comparisons), simultaneous conditional on selections',
          'bootstrap':'20,000 scene resamples, 40 scenes/context; percentile confidence approx and Bonferroni over 8 primary comparisons',
          'gain_mc':'separate family of 0.01/(80 territories x 2 views x 8 methods), relative to no-op',
          'secondary':'common-11 view, gains, harmful and uncertain decisions, abstention, selected untested, actual calls, costs and failures',
          'limitations':'H3=.1 not calibrated, observational H4 assumptions and approximate bootstrap; no general safety guarantee'},
      'sources_sha256':{p:digest(ROOT/p) for p in sorted(set(SOURCES) |
          {str(p.relative_to(ROOT)) for base in ('src/cora','third_party/brasier/src','third_party/JaxMARL/jaxmarl')
           for p in (ROOT/base).rglob('*.py')})}}
    SEAL.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'seal':str(SEAL),'sha256':digest(SEAL),'seed_count':len(seeds)}))


if __name__=='__main__':main()
