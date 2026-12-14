import pytest
from summarize_brasier_common_observation_ols import summarize


def test_same_observations_summary_handles_degenerate_uncertainty():
    method={'n':40,'status_quo':40,'selected_untested':0,'harm_counts':{'harmful':0,'not_harmful':40,'uncertain':0}}
    group={'paired_cora_minus_ols':{'point_mean':0.,'scene_bootstrap_interval':None,'interval_status':'degenerate_empirical_distribution'},'methods':{'conditioned':method,'same_observation_ols':method}}
    data={'stage':'post-submission secondary exploratory analysis, not a RAGE run','scenes':[{} for _ in range(80)],'summary':{'forecast_day':group,'open_season':group}}
    text=summarize(data)
    assert 'indisponible' in text and 'ne lance ni l’acquisition active' in text and '11 × 256' in text
    with pytest.raises(ValueError):summarize({**data,'scenes':[]})
