"""Local BRASIER adapter with a limited number of simultaneous chargers.

This is a new development environment, not the historical BRASIER simulator.
It preserves BRASIER's catalogue and uses its native transition for all fire,
movement, sensing, crash and reward computations. The native source digest is
strictly pinned because the state adjustment in :meth:`step_env` relies on the
order of operations in that particular transition.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .physical import load_brasier


SUPPORTED_NATIVE_ENV_SHA256 = 'a69bb6913118c6061978c3701844e3b1907998a8bb61f49c8c818b23d30e096d'


class CapacityLimitedCharging:
    """Wrap one native environment; prioritize eligible drone IDs ascending.

    An alive drone is eligible if its *post-movement* position is the station.
    At most ``slots`` eligible drones recharge each step. Waiting is passive:
    all drones still incur their normal energy costs and a denied drone can
    crash at the station. Fixed-ID priority may cause starvation and interacts
    with assignment identities; it must be reported in every experiment.

    ``slots == n_drones`` delegates the transition verbatim. This is the
    intended same-source, same-key equivalence control.
    """

    def __init__(self, native_env, slots):
        load_brasier()
        from brasier.env import Brasier
        import brasier.env as native_module

        source = Path(native_module.__file__).resolve()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != SUPPORTED_NATIVE_ENV_SHA256:
            raise RuntimeError('Unsupported native BRASIER transition source digest')
        if type(native_env) is not Brasier:
            raise ValueError('A direct supported BRASIER environment is required')
        n = native_env.config.n_drones
        if type(slots) is not int or not 1 <= slots <= n:
            raise ValueError('Charging slots must be an integer from 1 to n_drones')
        if not np.isfinite(native_env.config.drone_recharge) or native_env.config.drone_recharge < 0:
            raise ValueError('Recharge must be finite and nonnegative')
        self.native = native_env
        self.slots = slots
        self.native_source_sha256 = digest

    def __getattr__(self, name):
        return getattr(self.native, name)

    def allocation(self, state, actions):
        """Return JAX boolean masks ``eligible, served, denied`` for this step.

        Observers may aggregate them to measure contention; the masks are not
        written into the native state or passed as extra controller information.
        """
        from brasier.env import MARK, MOVES

        c = self.native.config
        da, _ = self.native._actions(actions)
        moves = jnp.asarray(MOVES)
        distance = jnp.where(da >= 5, c.drone_dash, jnp.where(da >= 1, 1, 0))
        direction = jnp.where(da == MARK, 0, jnp.where(da >= 5, da - 4, da))
        positions = jnp.clip(state.drone_pos + moves[direction] * distance[:, None],
                             0, jnp.array([self.native.h - 1, self.native.w - 1]))
        positions = jnp.where(state.drone_alive[:, None], positions, state.drone_pos)
        eligible = state.drone_alive & jnp.all(positions == state.base, axis=-1)
        served = eligible & (jnp.cumsum(eligible.astype(jnp.int32)) <= self.slots)
        return eligible, served, eligible & ~served

    def step_env(self, key, state, actions):
        if self.slots == self.native.config.n_drones:
            return self.native.step_env(key, state, actions)
        _, _, denied = self.allocation(state, actions)
        # Native step computes E' = min(capacity, E - cost + recharge) for
        # every alive drone at the station *before* crash detection, reward,
        # marks and observations. For denied drones, supply E-recharge to that
        # exact transition: it yields min(capacity, E-cost), i.e. no recharge,
        # before crash detection. The temporary input may be negative; the
        # pinned native transition does not inspect it anywhere else before it
        # overwrites the energy in the output state. The original state object
        # is immutable and is never changed. Floating-point cancellation can
        # introduce small differences for denied drones.
        adjusted = state.replace(drone_energy=state.drone_energy -
                                 jnp.where(denied, self.native.config.drone_recharge, 0.))
        return self.native.step_env(key, adjusted, actions)

    def provenance(self):
        return {'adapter': 'cora.reconfiguration.brasier_charging.CapacityLimitedCharging',
                'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'native_env_sha256': self.native_source_sha256, 'slots': self.slots,
                'priority': 'lowest drone ID first; ties cannot occur',
                'capacity_4_equivalent_only_when_n_drones_4': True,
                'certification': 'development adapter; no guarantee or result implied'}


def make_limited_evaluator(adapter, slots, steps=None):
    """Use the existing BRASIER catalogue with a fresh limited-capacity env.

    Returns ``(evaluate, wrapped_env)``. No experiments are run by this call.
    Re-establish H1--H5 and freeze sources/configuration before any evaluation.
    """
    if adapter.domain != 'brasier':
        raise ValueError('Requires a BRASIER NativeAdapter')
    from brasier.organization import make_evaluator
    from brasier.policies import ScriptedTeam

    env = CapacityLimitedCharging(adapter.env, slots)
    return make_evaluator(env, policy=ScriptedTeam(env), steps=steps), env
