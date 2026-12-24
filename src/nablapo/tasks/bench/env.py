"""The bench TaskEnv: a nablaengine.envs task acting on whole batches. Actions are in policy units [-1, 1], mapped
onto the control range; observations are the original task's vector; episodes end at the task's terminations and its
time limit."""

import copy
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..api import ObsLayout, Segment


class BenchState(NamedTuple):
    ts: object              # nablaengine.envs TaskState (qpos, qvel, warm, t, aux)
    index: jnp.ndarray      # reset-space index (unused: the task resets itself)

    @property
    def ep(self):
        return self.ts.t


def soft_clamp(mode, tau):
    """Clamp to [-1, 1] (1e-4 inside, so the task's own clamp passes the gradient) with a surrogate gradient outside:
    ste = the boundary gradient unchanged, exp = times exp(-(|a| - 1) / tau)."""
    @jax.custom_vjp
    def f(a):
        return jnp.clip(a, -1.0 + 1e-4, 1.0 - 1e-4)

    def fwd(a):
        return f(a), a

    def bwd(a, g):
        if mode == "ste":
            return (g,)
        return (g * jnp.exp(-jnp.maximum(jnp.abs(a) - 1.0, 0.0) / tau),)
    f.defvjp(fwd, bwd)
    return f


class BenchEnv:
    batched = True
    wm_state = "qpos_qvel_aux"
    wm_ctx_dim = 0
    hazard_thresholds = ()

    def __init__(self, task, cfg):
        self.task, self.cfg = task, cfg
        self._wm_aux = None
        self.action_dim = self.nu = task.nu
        self.obs_dim = task.obs_dim
        self.action_scale = jnp.ones(task.nu)
        self.action_origin = jnp.zeros(task.nu)
        self.lo, self.hi = jnp.asarray(task.action_low), jnp.asarray(task.action_high)
        self.dt = float(task.control_dt)
        self.time_limit = int(task.time_limit)
        self.max_reward = task.max_reward
        seg = (Segment("obs", task.obs_dim, 1.0, 0.0, "the original task's observation vector"),)
        self.obs = ObsLayout(seg, 1, (), 0, seg, actor_norm="running")
        self._clamp = soft_clamp(cfg.clamp_grad, cfg.clamp_tau) if cfg.clamp_grad != "none" else None

    def tables(self):
        return {}

    def bind(self, tables):
        return copy.copy(self)

    def batch_reset(self, key, n):
        return BenchState(self.task.reset(key, n), jnp.zeros(n, jnp.int32))

    def with_age(self, state, ages):
        return state._replace(ts=state.ts._replace(t=ages.astype(state.ts.t.dtype)))

    def applied(self, action):
        """The control the step applies: the action in policy units, (soft-)clamped, mapped onto the control range."""
        a = jnp.tanh(action) if self.cfg.squash == "tanh" else action
        if self._clamp is not None:
            a = self._clamp(a)
        return self.lo + (a + 1.0) * 0.5 * (self.hi - self.lo)

    def policy_obs(self, state, key=None):
        o = self.task.obs(state.ts)
        return o, jnp.zeros((o.shape[0], 0), o.dtype)

    def critic_obs(self, state):
        return self.task.obs(state.ts)

    def batch_step(self, state, action):
        return BenchState(self.task.step(state.ts, self.applied(action)), state.index)

    def reward(self, prev, state, action):
        r, _ = self.task.reward(state.ts, self.applied(action), prev.ts)
        return r, {"reward": r}

    def terminated(self, state):
        ts = state.ts
        fin = jnp.all(jnp.isfinite(ts.qpos), -1) & jnp.all(jnp.isfinite(ts.qvel), -1)
        return self.task.terminated(ts) | ~fin

    def truncated(self, state):
        return state.ts.t >= self.time_limit

    def hazard_features(self, state):
        return jnp.zeros((state.ts.t.shape[0], 0))

    def compact(self, state):
        ts = state.ts
        return {"qpos": ts.qpos, "qvel": ts.qvel, "warm": ts.warm, "t": ts.t, "aux": ts.aux, "index": state.index}

    def restore(self, row):
        from nablaengine.envs.env import TaskState
        return BenchState(TaskState(row["qpos"], row["qvel"], row["warm"], row["t"], row["aux"]), row["index"])

    # ---------------------------------------------------------------- WM mode
    def _aux_keys(self):
        if self._wm_aux is None:
            import jax.random as jr
            probe = self.task.reset(jr.PRNGKey(0), 2)
            assert set(probe.aux) <= {"touch", "x"}, f"WM mode: aux {sorted(probe.aux)} not handled"
            self._wm_aux = ([k for k in probe.aux if k == "touch"], "x" in probe.aux,
                            {k: tuple(v.shape[1:]) for k, v in probe.aux.items()})
        return self._wm_aux

    def wm_layout(self):
        """(MuJoCo model, auxiliary outputs, control timestep) of the model state [qpos, qvel, touch sensors]."""
        pred, _, shapes = self._aux_keys()
        naux = sum(math.prod(shapes[k]) for k in pred)
        return self.task.original, naux, self.dt

    def wm_vec(self, state):
        pred, _, _ = self._aux_keys()
        ts = state.ts
        B = ts.qpos.shape[0]
        return jnp.concatenate([ts.qpos, ts.qvel] + [ts.aux[k].reshape(B, -1) for k in pred], -1)

    def wm_next(self, state, x, action=None):
        """The state one control step later with the model's [qpos, qvel, aux]; Brax's torso position is recomputed
        from qpos."""
        s2 = self.wm_replace(state, x)
        return s2._replace(ts=s2.ts._replace(t=state.ts.t + 1))

    def wm_replace(self, state, x):
        """The state with its [qpos, qvel, aux] replaced by x."""
        pred, has_x, shapes = self._aux_keys()
        ts = state.ts
        nq, nv = ts.qpos.shape[1], ts.qvel.shape[1]
        q, v = x[:, :nq], x[:, nq:nq + nv]
        aux, o = dict(ts.aux), nq + nv
        for k in pred:
            m = math.prod(shapes[k])
            aux[k] = x[:, o:o + m].reshape((x.shape[0],) + shapes[k])
            o += m
        if has_x:
            aux["x"] = self.task.spec._torso(self.task, q)
        return state._replace(ts=ts._replace(qpos=q, qvel=v, aux=aux))

    def wm_action(self, state, action):
        """The model's action input: the applied action in policy units, clip(a, -1, 1)."""
        return jnp.clip(action, -1.0, 1.0)

    def survival(self, state, tau=(0.02, 0.04)):
        """Smooth survival in (0, 1]: the product over the termination bounds of min(1, sig(m / tau) / sig(m0 / tau)),
        m the margin to the bound and m0 the margin at zero error (positions tau[0], angles and state bounds tau[1]);
        DeepMind Control tasks never terminate (1)."""
        from nablaengine.envs import brax as B_, dmc as D_
        tz, tt = tau
        sp, ts = self.task.spec, state.ts
        sig = jax.nn.sigmoid

        def f(x, lo, hi, t):
            m = jnp.minimum(x - lo, hi - x)
            m0 = (hi - lo) / 2.0
            den = 1.0 if not math.isfinite(m0) else float(1.0 / (1.0 + math.exp(-m0 / t)))
            return jnp.minimum(sig(m / t) / den, 1.0)
        if isinstance(sp, B_._Planar):
            c = f(ts.aux["x"][:, 2], *sp.healthy_z, tz) * f(ts.qpos[:, 2], *sp.healthy_angle, tt)
            if sp.healthy_state is not None:
                sv = jnp.concatenate([ts.qpos[:, 2:], ts.qvel], -1)
                lo, hi = sp.healthy_state
                c = c * f(jnp.min(sv, -1), lo, math.inf, tt) * f(jnp.max(sv, -1), -math.inf, hi, tt)
            return c
        if isinstance(sp, B_.Ant):
            return f(ts.aux["x"][:, 2], 0.2, 1.0, tz)
        assert type(sp).terminated is D_.Spec.terminated, f"WM mode: no smooth survival for {self.cfg.env}"
        return jnp.ones(ts.qpos.shape[0])
