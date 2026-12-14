"""Checks for preregistered JaxNav reporting geometry and failure handling."""
import importlib.util
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('jaxnav_deep_report',ROOT/'scripts/report_jaxnav_deep_campaign.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def test_amplification_accounts_for_baseline_and_direct_observations():
    features=np.array([[1.,0.],[1.,1.],[1.,2.]])
    kappa=report.structural_metrics(features,[0,1],0)
    assert np.isclose(kappa[0],0)
    assert np.isclose(kappa[1],0)
    assert np.isclose(kappa[2],4)


def test_all_complete_factorial_rectangles_and_additive_contrasts():
    states=[[0,0],[0,1],[1,0],[1,1],[2,0]]
    rectangles=report.rectangles(states)
    assert rectangles==[[0,1,2,3]]
    values=np.array([a+2*b for a,b in states])
    i,j,k,l=rectangles[0]
    assert values[i]-values[j]-values[k]+values[l]==0


def test_incompatible_model_has_no_intervals():
    assert report.intervals({'conditioned_status':'inconsistent_model','intervals':[]})=={}
