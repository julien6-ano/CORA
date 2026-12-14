import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_brasier_precision_feasibility import assess, DEFAULT_RULE


def test_noise_floor_and_pending_cost():
    rule=json.loads(DEFAULT_RULE.read_text());out=assess(rule,{'summaries':{}},1000,10**10)
    assert out['noise']['bernstein_radius_floor_even_zero_variance']>0.003
    assert out['noise']['zero_variance_episodes_needed_for_illustrative_signal']>4096
    assert out['noise']['calibration_alpha_per_scene']==pytest.approx(.01/80)
    assert out['noise']['calibration_reference_radius_floor_at_target']>0.015
    assert out['resources']['estimated_full_campaign_core_hours_with_50_percent_margin'] is None
    assert out['resources']['minimum_arrays_exceed_available'] is False


def test_both_contexts_and_50_percent_margin_in_cost():
    rule=json.loads(DEFAULT_RULE.read_text())
    reports={c:{'4096':{'territories':4,'median_wall_seconds':3600}} for c in rule['contexts']}
    out=assess(rule,{'summaries':reports},100,1)
    expected=1.5*(200*(12+36)+80*36)/(11+36)*2
    assert out['resources']['estimated_full_campaign_core_hours_with_50_percent_margin']==pytest.approx(expected)
    assert out['resources']['cost_with_margin_exceeds_available'] is True
    assert out['resources']['minimum_arrays_exceed_available'] is True
