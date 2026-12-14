import math
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_brasier_light_campaign import diagnostic


def test_fallback_is_mathematically_vacuous_under_fixed_assumptions():
    d=diagnostic()
    assert len(d['views'])==12
    assert all(v['all_observation_intervals_contain_constant_half'] for v in d['views'])
    assert all(v['minimum_width_nonbaseline_identifiable']>0.57 for v in d['views'])
    assert all(v['identifiable_target_count']==(18 if v['plan']=='rank_repeat' else 36) for v in d['views'])
    expected=math.sqrt(math.log(2*36*200/.01)/(2*64))
    assert d['h3']['evaluation_reference_radius']==pytest.approx(expected)
    assert d['h3']['violation_can_ever_be_classified'] is False
