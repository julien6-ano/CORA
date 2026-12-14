import pytest

from scripts.replay_jaxnav_bandit_budgets import candidate, paired_bootstrap, runtime_environment


def problem():
    # Target 3 is deployable but its observations are not accessible.
    return {'features': [[1., 0., 0.], [1., 1., 0.], [1., 0., 1.], [1., 1., 1.]],
            'accessible': [0, 1, 2], 'targets': [0, 1, 2, 3], 'baseline': 0}


@pytest.mark.parametrize('method', ['capped_rage', 'alieva_single_phase'])
@pytest.mark.parametrize('budget', [12, 16, 18, 20])
def test_each_method_respects_budget_and_never_queries_untestable_target(method, budget):
    result = candidate(problem(), [0., 1., 2., 999.], [0., .1, .1, .2], budget, method)
    assert len(result['queries']) <= budget
    assert all(q['index'] in [0, 1, 2] for q in result['queries'])
    assert result['selected'] in [0, 1, 2, 3]
    assert result['certified'] is False


def test_selected_is_invariant_to_unqueried_reference_values():
    for method in ('capped_rage', 'alieva_single_phase'):
        left = candidate(problem(), [0., 1., 2., 999.], [0., .1, .1, .2], 16, method)
        right = candidate(problem(), [0., 1., 2., -999.], [0., .1, .1, .2], 16, method)
        assert left['selected'] == right['selected']
        assert left['queries'] == right['queries']


@pytest.mark.parametrize('budget,method', [(True, 'capped_rage'), (0, 'capped_rage'),
                                           (12, 'unknown')])
def test_invalid_budgets_or_methods_are_refused(budget, method):
    with pytest.raises(ValueError):
        candidate(problem(), [0., 1., 2., 3.], [0., .1, .1, .2], budget, method)


def test_constant_differences_do_not_produce_an_equivalence_interval():
    result = paired_bootstrap([0., 0., 0.], 0)
    assert result == {'interval': None, 'status': 'constant_no_interval'}
    assert paired_bootstrap([0., 1., -1.], 0)['status'] == 'approximate_posthoc'


def test_runtime_environment_requires_declared_and_effective_single_thread(monkeypatch, tmp_path):
    import threadpoolctl

    monkeypatch.delenv('OPENBLAS_NUM_THREADS', raising=False)
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    with pytest.raises(ValueError, match='before Python starts'):
        runtime_environment()
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '1')
    library = tmp_path / 'libblas.so'
    library.write_bytes(b'fake library for metadata test')
    pool = {'user_api': 'blas', 'internal_api': 'openblas', 'prefix': 'test',
            'num_threads': 8, 'version': 'test', 'filepath': str(library)}
    monkeypatch.setattr(threadpoolctl, 'threadpool_info', lambda: [pool])
    with pytest.raises(ValueError, match='must use one thread'):
        runtime_environment()
    pool['num_threads'] = 1
    result = runtime_environment()
    assert result['thread_variables']['OPENBLAS_NUM_THREADS'] == '1'
    assert result['threadpools'][0]['threads'] == 1
    assert len(result['threadpools'][0]['sha256']) == 64
