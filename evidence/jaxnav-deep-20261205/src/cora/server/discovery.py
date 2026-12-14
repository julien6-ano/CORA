"""Common audit/discovery/confirmation wrapper; calibration is audit-only."""
from dataclasses import replace
import numpy as np
from cora.benchmarks.methods import run_method
from cora.benchmarks.model_audit import residual_test
from cora.benchmarks.validated_selection import confirmation_bound

DISCOVERY = {'active': 'cora_no_confidence', 'uniform': 'factorized_uniform', 'rage': 'rage_budgeted'}


def decide(public, observe, budget, seed, method, config):
    if method == 'no_op':
        return {'selected_index': public.noop, 'proposed_index': public.noop,
                'queries': 0, 'validation': None, 'audit': None, 'discovery': None}
    name, audit_flag = method.split('__')
    if name not in DISCOVERY or audit_flag not in ('audit', 'plain'):
        raise ValueError('Unknown factorial method')
    pairs = int(budget * .5) // 2
    discovery_budget = budget - 2 * pairs
    if pairs < 1 or discovery_budget < 1:
        raise ValueError('Budget cannot support discovery and confirmation')
    delta = float(config.get('delta', .05))
    audit_delta = float(config.get('audit_delta', .01))
    stream = 0
    def sample(index, step):
        nonlocal stream
        outcome = observe(int(index), stream, 'discovery')
        stream += 1
        return outcome
    audit = None
    if audit_flag == 'audit':
        allowed = np.flatnonzero(public.valid)
        calibration = min(len(allowed), discovery_budget // 3)
        rank=int(np.linalg.matrix_rank(public.features[allowed]))
        if rank==len(allowed) or calibration<=rank:
            audit={'available':False,'reason':'saturated_model' if rank==len(allowed) else 'insufficient_residual_design',
                   'queries':0,'rejected':False,'calibration_reused_for_proposal':False}
            calibration=0
        if calibration:
            rng = np.random.default_rng(seed)
            points = np.r_[public.noop, rng.permutation(allowed[allowed != public.noop])[:calibration-1]]
            repeats = max(1, (discovery_budget // 3) // calibration)
            values = np.array([sample(i, 0) for i in np.repeat(points, repeats)]).reshape(calibration, repeats).mean(1)
            audit = residual_test(public.features[points], values, public.noise_scale / np.sqrt(repeats), audit_delta)
            audit.update(available=audit['residual_dimension']>0,points=points.tolist(), repetitions=repeats, queries=calibration*repeats,
                         calibration_reused_for_proposal=False, original_dimensions=public.features.shape[1])
            discovery_budget -= calibration * repeats
            if audit['rejected']:
                public = replace(public, design=np.eye(len(public.bits)), feature_kind='saturated_organizations',
                                 feature_metadata={'construction':'identity','reason':'audit_rejection','organizations':len(public.bits)})
    fit_config = {'ridge': .01, 'diagnostic_scale': 1., 'rage_delta': .05,
                  'rage_rounding_factor': 10., 'validation_noise_proxy': public.noise_scale,
                  'trace_callback':getattr(observe,'diagnostic',None)}
    proposals, logs = run_method(DISCOVERY[name], public, sample, [discovery_budget], seed, fit_config)
    proposal = proposals[-1]
    candidate = int(proposal['selected_index'])
    selected, validation = public.noop, None
    if candidate != public.noop:
        differences = []
        for _ in range(pairs):
            a = observe(candidate, stream, 'confirmation'); stream += 1
            b = observe(public.noop, stream, 'confirmation'); stream += 1
            differences.append(a - b - public.costs[candidate] + public.costs[public.noop])
        mean, radius = confirmation_bound(differences, public.noise_scale, delta)
        validation = {'mean': mean, 'radius': radius, 'lower_bound': mean-radius,
                      'pairs': pairs, 'delta': delta, 'differences': differences,
                      'scope': 'one expected-value contrast under known independent noise and fixed continuation; not trajectory safety'}
        if mean - radius > 0:
            selected = candidate
    if stream > budget:
        raise RuntimeError('Procedure exceeded its budget')
    return {'selected_index': int(selected), 'proposed_index': candidate,
            'queries': stream, 'audit': audit, 'validation': validation,
            'discovery': proposal, 'discovery_log': logs,
            'feature_kind': public.feature_kind,
            'feature_metadata':public.feature_metadata,
            'certificate_scope': 'conditional candidate/no-op confirmation only; audit non-rejection is not certification'}
