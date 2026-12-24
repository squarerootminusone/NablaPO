"""Shared G1 TaskEnv mixin eliminating boilerplate duplicated across tracking, joystick, and joint envs."""

import jax
import jax.numpy as jnp


class G1EnvMixin:
    """Common TaskEnv helpers shared by MJX-based G1 environments."""

    _batched_restore = False

    def select_probe(self, states, key):
        """Return (states after a post-physics update at perturbed qpos/qvel, states rebuilt from compact rows):
        leaves equal across both and across envs are never written by a step and may be skipped by selects."""
        k2, k3 = jax.random.split(key)
        n = states.index.shape[0]
        q = states.dx.qpos + 0.01 * jax.random.normal(k2, states.dx.qpos.shape)
        v = states.dx.qvel + 0.1 * jax.random.normal(k3, states.dx.qvel.shape)
        s_a = jax.vmap(self.finish_physics)(states, jnp.zeros((n, self.nu)), q, v, states.dx.qacc_warmstart)
        restored = self.restore(self.compact(states)) if self._batched_restore else jax.vmap(self.restore)(self.compact(states))
        return s_a, restored
