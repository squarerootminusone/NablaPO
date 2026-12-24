"""Canonical SO(3) rotation and quaternion (wxyz) helpers in JAX and NumPy.

Consolidates rotation math previously duplicated across wm/models.py, tasks/hoi/{env,motion,starts}.py,
and tasks/tracking/{env,bones_seed}.py.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


# ------------------------------------------------------------------ JAX rotations (wxyz)
def quat_to_mat(q):
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                   2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                   2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return m.reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m):
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = jnp.sqrt(jnp.maximum(1 + m00 + m11 + m22, 1e-10)) / 2
    qx = jnp.sqrt(jnp.maximum(1 + m00 - m11 - m22, 1e-10)) / 2
    qy = jnp.sqrt(jnp.maximum(1 - m00 + m11 - m22, 1e-10)) / 2
    qz = jnp.sqrt(jnp.maximum(1 - m00 - m11 + m22, 1e-10)) / 2
    c = jnp.stack([jnp.stack([qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)], -1),
                   jnp.stack([(m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)], -1),
                   jnp.stack([(m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)], -1),
                   jnp.stack([(m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz], -1)], -2)
    idx = jnp.argmax(jnp.stack([qw, qx, qy, qz], -1), -1)
    q = jnp.take_along_axis(c, idx[..., None, None], -2)[..., 0, :]
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q * jnp.where(q[..., :1] < 0, -1.0, 1.0)


def quat_to_rotvec(q):
    q = q * jnp.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    s = jnp.sqrt(jnp.sum(v * v, -1, keepdims=True) + 1e-12)
    half = jnp.arctan2(s, q[..., :1])
    return v / s * (2.0 * half)


def rotvec_to_quat(r):
    ang = jnp.sqrt(jnp.sum(r * r, -1, keepdims=True) + 1e-12)
    return jnp.concatenate([jnp.cos(ang / 2), r / ang * jnp.sin(ang / 2)], -1)


def so3_log(R):
    return quat_to_rotvec(mat_to_quat(R))


def skew(v):
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = jnp.zeros_like(x)
    return jnp.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(v.shape[:-1] + (3, 3))


def so3_exp(v):
    t2 = jnp.sum(v * v, -1, keepdims=True)
    t = jnp.sqrt(t2 + 1e-12)
    small = t2 < 1e-8
    a = jnp.where(small, 1 - t2 / 6, jnp.sin(t) / t)
    b = jnp.where(small, 0.5 - t2 / 24, (1 - jnp.cos(t)) / (t2 + 1e-12))
    K = skew(v)
    return jnp.eye(3, dtype=v.dtype) + a[..., None] * K + b[..., None] * (K @ K)


def mv(A, v):
    return jnp.sum(A * v[..., None, :], -1)


def mtv(A, v):
    return jnp.sum(A * v[..., :, None], -2)


def yaw_mat(R):
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = jnp.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = jnp.zeros_like(c), jnp.ones_like(c)
    return jnp.stack([c, -s, o, s, c, o, o, o, one], -1).reshape(R.shape[:-2] + (3, 3))


def mat6d(R):
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], q.dtype)


def qnorm(q):
    return q / jnp.linalg.norm(q, axis=-1, keepdims=True)


def qrot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * jnp.cross(u, v)
    return v + w * t + jnp.cross(u, t)


def heading(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = jnp.zeros_like(yaw)
    return jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1)


def rot6d(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    c0 = jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    c1 = jnp.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return jnp.concatenate([c0, c1], -1)


def from_rotvec(r):
    th = jnp.linalg.norm(r, axis=-1, keepdims=True)
    k = jnp.where(th > 1e-8, jnp.sin(th / 2) / jnp.maximum(th, 1e-8), 0.5 - th * th / 48)
    return jnp.concatenate([jnp.cos(th / 2), k * r], -1)


def to_rotvec(q):
    q = jnp.where(q[..., :1] < 0, -q, q)
    s = jnp.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    ang = 2.0 * jnp.arctan2(s, q[..., :1])
    k = jnp.where(s > 1e-8, ang / jnp.maximum(s, 1e-8), 2.0)
    return k * q[..., 1:]


def quat_angle_sq(q1, q2):
    """Squared rotation angle between unit quaternions, with a finite gradient at zero."""
    e = qmul(q1, qconj(q2))
    vn = jnp.sqrt(jnp.sum(e[..., 1:] ** 2, -1) + 1e-12)
    return (2.0 * jnp.arctan2(vn, jnp.abs(e[..., 0]))) ** 2


# ------------------------------------------------------------------ NumPy rotations (wxyz)
def np_qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def np_quat_log_vec(q):
    q = q * np.sign(q[..., :1] + 1e-12)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-9, v / np.maximum(s, 1e-12) * ang, 2 * v)


def np_axis_quat(axis, ang):
    """(n,) angles [rad] about axis 0|1|2 -> (n, 4) wxyz quaternions."""
    q = np.zeros((len(ang), 4))
    q[:, 0] = np.cos(ang / 2)
    q[:, 1 + axis] = np.sin(ang / 2)
    return q


def np_rotate_inv(q, v):
    """Rotate vector(s) v by the inverse of wxyz quaternion(s) q."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)
    return np.einsum("...ji,...j->...i", r, v)
