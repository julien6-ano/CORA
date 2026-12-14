from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from assess_brasier_smaller_campaigns import assess


def test_cost_risk_and_calibration_size_are_explicit():
 f={'resources':{'available_final_core_hours':300},'noise':{'target_episodes':4096,'bernstein_radius_floor_even_zero_variance':.008,'illustrative_signal_scale':.003}}
 a={'summaries':{c:{'4096':{'territories':4,'median_wall_seconds':3600}} for c in ('forecast_day','open_season')}}
 r=assess(f,a);sc=next(x for x in r['scenarios'] if x['calibration_per_context']==24 and x['final_per_context']==25)
 assert sc['conformal_rank']==24
 assert sc['estimated_core_hours_with_50_percent_margin']==pytest.approx(1.5*(25*48+24*36)/47*2)
 assert sc['maximal_wilson_95pct_half_width_for_independent_scene_proportion']>0.18
 assert assess(f,{'summaries':{}})['status'].startswith('pending')
