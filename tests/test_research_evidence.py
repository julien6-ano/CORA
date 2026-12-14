"""Evidence integrity checks: no alias leakage, no serialized-audit failure."""
import json
import numpy as np
from cora.benchmarks.coverage import json_scalar,prepare
from cora.benchmarks.methods import run_method
from cora.benchmarks.native_partition import NativePartitionEnv,NativePartitionTrial


def test_audited_run_roundtrips_logs_including_numpy_rank():
    trial,cfg=prepare({'scenario':'misspecified'},17231)
    cfg.update(validation_noise_established=True,validation_noise_proxy=trial.public.noise_scale,validation_observe=trial.observe_deployment)
    decisions,logs=run_method('cora_audited_validated',trial.public,trial.observe,[128,256],35,cfg)
    saved=json.loads(json.dumps({'decisions':decisions,'experiments':logs},default=json_scalar))
    assert len(saved['experiments'])==sum(d['queries'] for d in saved['decisions'])
    for decision in saved['decisions']:
        assert decision['model_audit']['calibration_queries']<=decision['budget']//6
        if decision['selected_index']!=0:assert decision['validation']['lower_bound']>0


def test_transaction_quotient_is_preoutcome_and_keeps_cheapest_final_state():
    env=NativePartitionEnv('isolated',horizon=3)
    trial=NativePartitionTrial(env,{'horizon':3,'gamma':.99,'swap_cost':.01},19201)
    assert trial.executed_rollouts==trial.logical_queries==0
    states={tuple(np.asarray(state.organization.assignments)):i for i,state in enumerate(trial.options)}
    assert len(states)==36
    for edit in env.candidates(trial.base.organization):
        org=env.apply_organization(trial.base.organization,edit)
        chosen=states[tuple(np.asarray(org.assignments))]
        assert trial.public.costs[chosen]<=sum(edit.bits)*.01+1e-12
        assert int(trial.options[chosen].organization.version)==int(org.version)
    assert np.array_equal(trial.public.bits[0],np.zeros(6))
