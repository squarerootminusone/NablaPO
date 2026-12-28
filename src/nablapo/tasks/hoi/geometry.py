"""Object geometry and robot-object distances (JAX, differentiable).

ObjectSpec: a box object's half sizes, centre and axes in its body frame, per world (runtime arrays of the task state,
not constants of the physics build). Distances of capsule and sphere geoms to the box are exact: the distance from a
segment to a box is min_t sdf_box(p(t)) - r, sdf_box is convex in t, so a ternary search on t finds the minimiser; the
derivative takes t* as constant (envelope theorem). Distances to the floor are those of the geom's lowest point.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

sg = jax.lax.stop_gradient


class ObjectSpec(NamedTuple):
    """A box object in its body frame: half sizes (3,), centre (3,), rotation (3, 3) of the box axes, and a per-face
    class id (6,) int32 (faces in the order -x, +x, -y, +y, -z, +z of the box axes)."""
    half: jnp.ndarray
    center: jnp.ndarray
    rot: jnp.ndarray
    face_class: jnp.ndarray


def object_spec(model, geom):
    """The ObjectSpec of a box geom of an MjModel: from NablaEngine's ObjectGeometry accessor where the installed
    engine has it, else from the model arrays."""
    import numpy as np
    try:
        from nablaengine.queries.object_geometry import ObjectGeometry
        og = ObjectGeometry(model, geoms=[geom], faces=False, floor=None)
        return ObjectSpec(np.asarray(og.size[0], np.float32), np.asarray(og.pos[0], np.float32),
                          np.asarray(og.rot[0], np.float32), np.zeros(6, np.int32))
    except ImportError:
        import mujoco
        g = model.geom(geom).id
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        return ObjectSpec(np.asarray(model.geom_size[g], np.float32), np.asarray(model.geom_pos[g], np.float32),
                          R.reshape(3, 3).astype(np.float32), np.zeros(6, np.int32))


def sdf_box(x, h):
    """Signed distance of local points x (..., 3) to the box [-h, h]."""
    q = jnp.abs(x) - h
    out = jnp.sqrt(jnp.sum(jnp.square(jnp.maximum(q, 0.0)), -1) + 1e-20)
    out = jnp.where(jnp.all(q <= 0, -1), 0.0, out)
    return out + jnp.minimum(jnp.max(q, -1), 0.0)


def segment_box(a, b, r, h, iters=40):
    """Capsule (segment a-b in the box frame, radius r) against the box of half sizes h: (signed distance surface to
    surface, closest point on the axis, closest point on the box, unit normal from the box to the capsule)."""
    ab = b - a
    f = lambda t: sdf_box(a + t[..., None] * ab, h[..., None, :] if h.ndim == a.ndim - 1 else h)  # noqa: E731
    lo, hi = jnp.zeros(a.shape[:-1]), jnp.ones(a.shape[:-1])

    def body(_, lh):
        lo, hi = lh
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        left = f(m1) < f(m2)
        return jnp.where(left, lo, m1), jnp.where(left, m2, hi)

    lo, hi = jax.lax.fori_loop(0, iters, body, (sg(lo), sg(hi)))
    t = sg(0.5 * (lo + hi))
    t = jnp.where(f(jnp.zeros_like(t)) <= f(t), 0.0, t)
    t = sg(jnp.where(f(jnp.ones_like(t)) < f(t), 1.0, t))
    x = a + t[..., None] * ab
    hb = h[..., None, :] if h.ndim == a.ndim - 1 else h
    d = sdf_box(x, hb)
    q = jnp.abs(x) - hb
    inside = jnp.all(q <= 0, -1)
    cb_out = jnp.clip(x, -hb, hb)
    k = jnp.argmax(q, -1)
    onehot = jax.nn.one_hot(k, 3, dtype=x.dtype)
    sgn = jnp.where(x >= 0, 1.0, -1.0)
    cb = jnp.where(inside[..., None], x * (1 - onehot) + onehot * sgn * hb, cb_out)
    d_out = x - cb_out
    n = jnp.where(inside[..., None], onehot * sgn, d_out / jnp.sqrt(jnp.sum(d_out ** 2, -1, keepdims=True) + 1e-20))
    return d - r, x, cb, n


def ang_sq(R1, R2):
    """|R1 - R2|_F^2 / 2 = 2 (1 - cos theta)."""
    return 0.5 * jnp.sum((R1 - R2) ** 2, (-1, -2))


def ori_angle(Rb, Rr, eps=1e-8):
    """Rotation angle between Rb and Rr (rad), smooth everywhere."""
    M = jnp.einsum("...ji,...jk->...ik", Rr, Rb)
    c = 0.5 * (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2] - 1.0)
    v = jnp.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1) * 0.5
    return jnp.arctan2(jnp.sqrt(jnp.sum(v * v, -1) + eps), c)


def tilt_angle(Rb, Rr, eps=1e-8):
    """Angle between the object's up direction and the reference's (rad): the body axis the reference holds vertical,
    mapped to the world by Rb, against the world z axis."""
    u = Rr[..., 2, :]
    z = jnp.einsum("...j,...j->...", Rb[..., 2, :], u)
    return jnp.arctan2(jnp.sqrt(jnp.maximum(1.0 - z * z, 0.0) + eps), z)


def ori_reward_peak_linear(Rb, Rr, std=0.4):
    """0.5 exp(-|Rb - Rr|_F^2 / 2 / std^2) + 0.5 (1 - theta / pi), in [0, 1]."""
    return 0.5 * jnp.exp(-ang_sq(Rb, Rr) / std ** 2) + 0.5 * (1.0 - ori_angle(Rb, Rr) / math.pi)

