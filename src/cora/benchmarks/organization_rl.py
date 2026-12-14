"""One-step organizational learning baselines for a fixed-controller team.

Both selectors learn only from the caller's guarded experimental callback.
The state is fixed during a decision and public organization features provide
transfer to reachable organizations that are unavailable for testing.
``q_learning`` uses linear Q-learning with a terminal next state; ``ppo`` uses
clipped policy-gradient updates for the corresponding contextual bandit. These
are adaptations, not reproductions of organizational MARL papers, and neither
inherits a published safety or optimality guarantee in this setting.
"""

import time

import numpy as np


def _softmax(values):
    shifted = values - np.max(values)
    weights = np.exp(shifted)
    return weights / weights.sum()


def _log_probability(values, position):
    shifted = values - np.max(values)
    return float(shifted[position] - np.log(np.exp(shifted).sum()))


def _pick_best(indices, scores, noop):
    """Use a deterministic status-quo-first tie break on declared targets."""
    best = float(np.max(scores[indices]))
    if noop in indices and scores[noop] >= best - 1e-12:
        return int(noop)
    return int(min(i for i in indices if scores[i] >= best - 1e-12))


def _configuration(name, config):
    if name not in ('q_learning', 'ppo'):
        raise ValueError('Unknown organizational learning method')
    lr = float(config.get('organization_rl_learning_rate', .05))
    scale = float(config.get('organization_rl_reward_scale', 1.))
    epsilon = float(config.get('organization_rl_epsilon', .2))
    clip = float(config.get('organization_ppo_clip', .2))
    epochs = config.get('organization_ppo_epochs', 4)
    if not np.isfinite(lr) or lr <= 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Finite positive learning rate and reward scale required')
    if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError('Exploration probability must lie in [0,1]')
    if not np.isfinite(clip) or not 0 < clip < 1:
        raise ValueError('PPO clip must lie in (0,1)')
    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError('PPO epochs must be a positive integer')
    return lr, scale, epsilon, clip, int(epochs)


def run_organization_rl(name, public, observe, budgets, seed, config):
    """Train and recommend organizations for each standalone episode budget.

    ``observe(index, step)`` returns one fresh gross reward. Only indices from
    the public experimental pool are queried. The known transition cost is
    subtracted when training. Final choices are restricted to the public
    decision pool; both query and decision sets may differ. Every budget is an
    independent run, and the callback's step index increases across runs.
    No observations, learned parameters, or other data are shared between runs.
    """
    lr, reward_scale, epsilon, clip, epochs = _configuration(name, config)
    experiments, targets = public.pools(config)
    if public.noop not in targets:
        raise ValueError('The decision pool must contain the status quo')
    if not callable(observe):
        raise ValueError('A guarded observation callback is required')
    if not budgets:
        raise ValueError('At least one positive integer budget is required')
    for budget in budgets:
        if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 1:
            raise ValueError('A positive integer episode budget is required')

    features = np.asarray(public.features, dtype=float)
    if features.ndim != 2 or features.shape[0] != len(public.bits) or not np.isfinite(features).all():
        raise ValueError('Finite public feature rows required')
    # This fixed, public-data scaling keeps gradient steps comparable across
    # feature widths. It uses no observed returns or evaluation references.
    feature_scale = max(1., float(np.max(np.linalg.norm(features, axis=1))))
    x = features / feature_scale
    costs = np.asarray(public.costs, dtype=float)
    stream = 0
    decisions, logs = [], []
    for run_number, budget in enumerate(budgets):
        start = time.perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), run_number]))
        theta = np.zeros(x.shape[1], dtype=float)
        running_mean = 0.
        indices = []
        for step in range(int(budget)):
            scores = x @ theta
            if name == 'q_learning':
                if rng.random() < epsilon:
                    position = int(rng.integers(len(experiments)))
                else:
                    subset = scores[experiments]
                    maxima = np.flatnonzero(subset >= np.max(subset) - 1e-12)
                    position = int(rng.choice(maxima))
                probability = None
            else:
                probability = _softmax(scores[experiments])
                position = int(rng.choice(len(experiments), p=probability))
            index = int(experiments[position])
            outcome = float(observe(index, stream))
            stream += 1
            if not np.isfinite(outcome):
                raise ValueError('Nonfinite experimental outcome')
            net = (outcome - costs[index]) / reward_scale
            if name == 'q_learning':
                # With a one-step terminal decision, the Q target is net reward.
                theta += lr * (net - float(x[index] @ theta)) * x[index]
            else:
                # The baseline uses only earlier observations. PPO's clipped
                # one-sample objective is optimized against the fixed old policy.
                advantage = net - running_mean
                old_log_probability = _log_probability(scores[experiments], position)
                for _ in range(epochs):
                    current_scores = (x @ theta)[experiments]
                    probabilities = _softmax(current_scores)
                    new_log_probability = _log_probability(current_scores, position)
                    ratio = float(np.exp(np.clip(new_log_probability - old_log_probability, -50., 50.)))
                    clipped = (advantage >= 0 and ratio >= 1 + clip) or (advantage < 0 and ratio <= 1 - clip)
                    if not clipped:
                        policy_mean = probabilities @ x[experiments]
                        theta += lr * advantage * ratio * (x[index] - policy_mean)
                running_mean += (net - running_mean) / (step + 1)
            if not np.isfinite(theta).all():
                raise ValueError('Organizational learning parameters became nonfinite')
            indices.append(index)
            logs.append({'step': step + 1, 'checkpoint': int(budget), 'index': index,
                         'outcome': outcome, 'net_reward': outcome - float(costs[index]),
                         'admissible': True, 'cost': float(costs[index]),
                         'policy_version': public.policy_version})
        scores = x @ theta
        selected = _pick_best(targets, scores, public.noop)
        decisions.append({
            'budget': int(budget), 'selected_index': selected, 'queries': len(indices),
            'certified': False, 'parameters': theta.tolist(),
            'scores': scores.tolist(), 'feature_scale': feature_scale,
            'experiment_cost': float(costs[indices].sum()),
            'wall_seconds': time.perf_counter() - start,
            'checkpoint_protocol': 'independent procedure at each total budget; no cross-checkpoint reuse',
            'baseline_source': 'one-step linear Q-learning adaptation' if name == 'q_learning'
                else 'one-step clipped PPO policy-gradient adaptation',
            'certificate_scope': 'no original-method performance or safety guarantee under this adaptation',
            'hyperparameters': {'learning_rate': lr, 'reward_scale': reward_scale,
                                'epsilon': epsilon, 'ppo_clip': clip, 'ppo_epochs': epochs},
        })
    return decisions, logs
