import pytest
from summarize_brasier_external_cohort import summarize


def test_summary_requires_all_scenes_and_successful_replay():
    method={'net_gain_reference_point':0.,'regret_reference_point':0.,'abstention':True,'untested':False,'harm':'not_harmful'}
    names=('conditioned','best_observed','point_estimate','rage_budgeted','alieva_single_phase','od_linbai','sequential_halving')
    record=lambda context:{'context':context,'views':{'all_36':{'methods':{name:method for name in names}}}}
    s={'point_mean':0.,'scene_bootstrap_interval':None,'interval_status':'degenerate_empirical_distribution'}
    external=('rage_budgeted','alieva_single_phase','od_linbai','sequential_halving')
    summaries={context:{'all_36':{n:s for n in external}} for context in ('forecast_day','open_season')}
    primary={'scenes':[record('forecast_day') for _ in range(40)]+[record('open_season') for _ in range(40)],'summaries':summaries}
    secondary={'scenes':[{} for _ in range(80)],'summaries':{c:{**{n:s for n in external},'zhu':s} for c in summaries}}
    replay={'status':'pass','tolerance':1e-6}
    result=summarize(primary,secondary,replay)
    assert 'indisponible' in result and 'Zhu' in result and 'H3' in result
    with pytest.raises(ValueError):summarize(primary,secondary,{'status':'fail'})
    with pytest.raises(ValueError):summarize({**primary,'scenes':[]},secondary,replay)
