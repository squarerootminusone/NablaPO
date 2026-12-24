"""Start-state samplers of the hoi family (task.start): where an episode begins for a reset-space index (a clip
frame).

A sampler is a function sample(env, key, frame, noise) -> (qpos, qvel, ObjectSpec) of one environment (the core
vectorises it); noise says whether the reset perturbation is on. "clip" (built in): the reference state of the frame
and the scene's object; other packages register samplers with register_start (other start states).

The object geometry a sampler returns must equal the scene's (the physics box, the reference labels and the start
frames are built from it): HoiTask.build checks this and raises otherwise.
"""

import jax
import jax.numpy as jnp

from ...so3 import qmul as _qmul
from .geometry import ObjectSpec

_STARTS = {}


def register_start(name, sample):
    if name in _STARTS:
        raise ValueError(f"start sampler {name!r} is already registered")
    _STARTS[name] = sample


def get_start(name):
    if name not in _STARTS:
        raise KeyError(f"unknown start sampler {name!r}; registered: {sorted(_STARTS)}")
    return _STARTS[name]


def perturb(env, key, q, v):
    """The reset perturbation: root position +-0.02 m in x, y, root roll / pitch / yaw +-0.03 / 0.03 / 0.05 rad, joint
    angles +-0.03 rad (inside the soft joint range), root velocity +-(0.1, 0.1, 0.05) m/s and +-0.1 rad/s; uniform."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    u = lambda k, lim: jax.random.uniform(k, (len(lim),), minval=-1.0, maxval=1.0) * jnp.asarray(lim)  # noqa: E731
    q = q.at[:2].add(u(k1, [0.02, 0.02]))
    rpy = u(k2, [0.03, 0.03, 0.05])
    ang = jnp.linalg.norm(rpy)
    dq = jnp.concatenate([jnp.cos(ang / 2)[None], rpy / (ang + 1e-9) * jnp.sin(ang / 2)])
    q = q.at[3:7].set(_qmul(dq, q[3:7]))
    nu, qe = env.nu, 7 + env.nu
    q = q.at[7:qe].set(jnp.clip(q[7:qe] + u(k3, [0.03] * nu), env.soft_lo, env.soft_hi))
    v = v.at[:6].add(u(k4, [0.1, 0.1, 0.05, 0.1, 0.1, 0.1]))
    return q, v


def clip_start(env, key, frame, noise):
    """The reference state of `frame` with the scene's object (env.obj0); with noise the reset perturbation."""
    q, v = env.rsi_qpos[frame], env.ref_qvel[frame]
    if noise:
        q, v = perturb(env, key, q, v)
    return q, v, ObjectSpec(*env.obj0)


register_start("clip", clip_start)
