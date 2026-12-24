"""World models of the WM mode, generic over task state layouts. Two architectures:

  it: LayerNorm-SiLU MLP with torch-default initialisation and a zero last layer, running input / output / increment
      normalisers (merged batch by batch, frozen at count 2e8; eps 1e-2 input, 1e-4 output), frame-local outputs
      [dp, dtheta, dv, dw, dq, dqd] on top of the semi-implicit drift dt ((1 - c) v + c v'), c = 0.625; loss: the
      frame-local state error / max(increment std, floor), squared, mean over the components, summed over valid steps,
      / batch.
  sm: SiLU MLP, no LayerNorm, torch-default initialisation, zero last layer, fixed input / output / error scales;
      velocity increments plus small position corrections on top of explicit integration p' = p + dt v'.

State: s = [qpos, qvel, aux] with aux auxiliary predicted outputs (contact sensors, kept >= 0). A free root joint
(qpos 0:7, qvel 0:6; linear velocity in the world frame, angular in the body frame) gets a root treatment (heading frame,
tilt 6D, rotation vector); every other joint must be a hinge or slide joint. Planar roots (rootx / rootz / rooty) are
ordinary joints, with rootx left out of the inputs (translation invariance). Inputs: the state features, the applied
action and an optional task context vector (ctx_dim entries, e.g. normalised domain-randomisation parameters).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

DRIFT_W = 0.625
MAX_COUNT = 2e8
EPS_IN, EPS_OUT = 1e-2, 1e-4


# ------------------------------------------------------------------ layout
class Layout:
    """The state layout of a MuJoCo model m: naux auxiliary outputs, control timestep dt."""

    def __init__(self, m, naux, dt):
        import mujoco
        self.nq, self.nv, self.na, self.dt = int(m.nq), int(m.nv), int(naux), float(dt)
        types = [int(t) for t in m.jnt_type]
        FREE, BALL = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)
        assert BALL not in types, "WM mode: ball joints not handled"
        nfree = types.count(FREE)
        assert nfree == 0 or (nfree == 1 and types[0] == FREE and int(m.jnt_qposadr[0]) == 0), \
            "WM mode: at most one free joint, the root (qpos 0:7)"
        self.free = nfree == 1
        o = 7 if self.free else 0
        self.nj = self.nq - o
        assert self.nv - (6 if self.free else 0) == self.nj, "WM mode: hinge / slide joints only besides the root"
        drop = []
        for j in range(m.njnt):  # translation invariance: rootx (planar root) is not an input
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if types[j] == int(mujoco.mjtJoint.mjJNT_SLIDE) and nm == "rootx":
                drop.append(int(m.jnt_qposadr[j]) - o)
        self.feat_q = np.array([i for i in range(self.nj) if i not in drop], np.int32)
        self.ns = self.nq + self.nv + self.na
        self.nr = 12 if self.free else 0  # root block of the outputs / errors
        self.no = self.nr + 2 * self.nj + self.na

    def floors(self):  # root [p 3e-3, theta 5e-3, v 2e-2, w 5e-2], joints [q 3e-3, qd 5e-2]; aux 5e-2
        r = [np.full(3, 3e-3), np.full(3, 5e-3), np.full(3, 2e-2), np.full(3, 5e-2)] if self.free else []
        return np.concatenate(r + [np.full(self.nj, 3e-3), np.full(self.nj, 5e-2), np.full(self.na, 5e-2)]).astype(np.float32)


# ------------------------------------------------------------------ rotations (re-exported from nablapo.so3)
from ..so3 import (  # noqa: F401
    from_rotvec, heading, mat6d, mat_to_quat, mtv, mv, qconj, qmul, qnorm, qrot,
    quat_to_mat, quat_to_rotvec, rot6d, skew, so3_exp, so3_log, to_rotvec, yaw_mat,
)


# ------------------------------------------------------------------ network (torch-default init, zero last layer)
def init_net(key, d_in, hidden, d_out, ln):
    dims = [d_in, *hidden, d_out]
    net = []
    for i, k in enumerate(jax.random.split(key, len(dims) - 1)):
        if i == len(dims) - 2:
            net.append({"w": jnp.zeros((dims[i], dims[i + 1])), "b": jnp.zeros(dims[i + 1])})
            continue
        kw, kb = jax.random.split(k)
        lim = 1.0 / np.sqrt(dims[i])
        p = {"w": jax.random.uniform(kw, (dims[i], dims[i + 1]), minval=-lim, maxval=lim),
             "b": jax.random.uniform(kb, (dims[i + 1],), minval=-lim, maxval=lim)}
        if ln:
            p.update(ln_g=jnp.ones(dims[i + 1]), ln_b=jnp.zeros(dims[i + 1]))
        net.append(p)
    return net


def dot(x, w, precision="fp32"):
    """x @ w: fp32; bf16 = bf16 operands with fp32 products; bf16x = bf16 operands and bf16 products (fp32
    accumulation), cast back to fp32, so the backward matmuls run in bf16 too."""
    if precision == "bf16x":
        return jnp.dot(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16),
                       preferred_element_type=jnp.bfloat16).astype(jnp.float32)
    if precision == "bf16":
        return jnp.dot(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    return x @ w


def mlp(net, x, precision="fp32"):
    for p in net[:-1]:
        h = dot(x, p["w"], precision) + p["b"]
        if "ln_g" in p:
            mu = jnp.mean(h, -1, keepdims=True)
            var = jnp.mean((h - mu) ** 2, -1, keepdims=True)
            h = (h - mu) * jax.lax.rsqrt(var + 1e-5) * p["ln_g"] + p["ln_b"]
        x = jax.nn.silu(h)
    return dot(x, net[-1]["w"], precision) + net[-1]["b"]


# ------------------------------------------------------------------ running normalisers (it)
def norm_init(dim):
    return dict(mean=jnp.zeros(dim), var=jnp.ones(dim), count=jnp.zeros(()))


def norm_update(st, x, w):
    n = jnp.sum(w)
    m = jnp.sum(x * w[:, None], 0) / jnp.maximum(n, 1.0)
    v = jnp.sum((x - m) ** 2 * w[:, None], 0) / jnp.maximum(n, 1.0)
    tot = st["count"] + n
    d = m - st["mean"]
    mean = st["mean"] + d * n / jnp.maximum(tot, 1.0)
    var = (st["var"] * st["count"] + v * n + d ** 2 * st["count"] * n / jnp.maximum(tot, 1.0)) / jnp.maximum(tot, 1.0)
    live = (st["count"] < MAX_COUNT) & (n > 0)
    return dict(mean=jnp.where(live, mean, st["mean"]), var=jnp.where(live, var, st["var"]),
                count=jnp.where(live, tot, st["count"]))


def nstd(st, eps):
    return jnp.sqrt(st["var"] + eps ** 2)


# ------------------------------------------------------------------ the model
class WM:
    """arch 'it' (the structured residual world model of InstantTrack) or 'sm' on a Layout;
    params = {"net": [...], "norm": {...}} (sm: norm unused, empty)."""

    def __init__(self, L, arch, nu, ctx_dim=0, precision="fp32", unroll=False):
        """precision: the matmuls of the network (see dot); unroll: the window loss's scan unrolled."""
        self.L, self.arch, self.nu, self.ctx_dim = L, arch, nu, int(ctx_dim)
        self.precision, self.unroll = precision, bool(unroll)
        if arch == "sm":  # fixed scales for root and joints; aux (touch) 10 / 10, input log1p
            r_in = [1.0] + [1.0] * 6 + [1.0] * 3 + [2.0] * 3 if L.free else []
            self.in_scale = np.array(r_in + [1.0] * len(L.feat_q) + [5.0] * L.nj + [1.0] * L.na, np.float32)
            r_out = [0.3] * 3 + [0.5] * 3 if L.free else []
            r_out2 = [0.01] * 3 + [0.02] * 3 if L.free else []
            # output order [dv_h, dw_b, dqd, dp_h, dth_b, dq, daux]
            self.out_scale = np.array(r_out + [2.0] * L.nj + r_out2 + [0.02] * L.nj + [10.0] * L.na, np.float32)
            r_err = [0.05] * 3 + [0.1] * 3 + [0.5] * 3 + [1.0] * 3 if L.free else []
            self.err_scale = np.array(r_err + [0.1] * L.nj + [2.0] * L.nj + [10.0] * L.na, np.float32)
        else:
            self.floor = jnp.asarray(L.floors())

    def in_dim(self):
        L = self.L
        return (13 if L.free else 0) + len(L.feat_q) + L.nj + L.na + self.nu + self.ctx_dim

    def init(self, key, hidden):
        net = init_net(key, self.in_dim(), hidden, self.L.no, ln=self.arch == "it")
        norm = {} if self.arch == "sm" else dict(inp=norm_init(self.in_dim()), out=norm_init(self.L.no),
                                                 inc=norm_init(self.L.no))
        return {"net": net, "norm": norm}

    # ---------------- state <-> structured
    def split(self, s):
        L = self.L
        return s[..., :L.nq], s[..., L.nq:L.nq + L.nv], s[..., L.nq + L.nv:]

    def S(self, s):  # it: (p, R, v, w_world, q, qd, aux); planar: p .. w None
        L = self.L
        qpos, qvel, aux = self.split(s)
        if L.free:
            R = quat_to_mat(qpos[..., 3:7])
            return (qpos[..., :3], R, qvel[..., :3], mv(R, qvel[..., 3:6]), qpos[..., 7:], qvel[..., 6:], aux)
        return (None, None, None, None, qpos, qvel, aux)

    def vec(self, S):
        p, R, v, w, q, qd, aux = S
        if self.L.free:
            return jnp.concatenate([p, mat_to_quat(R), q, v, mtv(R, w), qd, aux], -1)
        return jnp.concatenate([q, qd, aux], -1)

    def mirror_state(self, s, perm, sign):
        """Left-right mirror image of model states s (..., ns): a free root reflected in the xz plane, joints permuted
        with signs (perm, sign over the non-root joints), auxiliary outputs unchanged."""
        L = self.L
        p, R, v, w, q, qd, aux = self.S(s)
        j = lambda x: x[..., perm] * sign  # noqa: E731
        if not L.free:
            return self.vec((p, R, v, w, j(q), j(qd), aux))
        M = jnp.asarray(np.diag([1.0, -1.0, 1.0]).astype(np.float32))
        d = M.diagonal()
        return self.vec((p * d, M @ R @ M, v * d, -(w * d), j(q), j(qd), aux))

    # ---------------- it
    def it_features(self, S):
        p, R, v, w, q, qd, aux = S
        r = []
        if self.L.free:
            H = yaw_mat(R)
            r = [p[..., 2:3], mat6d(jnp.swapaxes(H, -1, -2) @ R), mtv(R, v), mtv(R, w)]
        return jnp.concatenate(r + [q[..., self.L.feat_q], qd, aux], -1)

    def _root_err(self, S, S1):  # frame-local root differences [H^T dp, log(R^T R1), R^T dv, R^T dw] (S's frames)
        p, R, v, w = S[:4]
        p1, R1, v1, w1 = S1[:4]
        H = yaw_mat(R)
        return [mtv(H, p1 - p), so3_log(jnp.swapaxes(R, -1, -2) @ R1), mtv(R, v1 - v), mtv(R, w1 - w)]

    def increments(self, S, S1):
        r = self._root_err(S, S1) if self.L.free else []
        return jnp.concatenate(r + [S1[4] - S[4], S1[5] - S[5], S1[6] - S[6]], -1)

    def _drift(self, S, v1, w1, qd1):
        p, R, v, w, q, qd, _ = S
        a, b = self.L.dt * (1 - DRIFT_W), self.L.dt * DRIFT_W
        gq = a * qd + b * qd1
        if not self.L.free:
            return None, None, gq
        H = yaw_mat(R)
        return mtv(H, a * v + b * v1), mtv(R, a * w + b * w1), gq

    def it_targets(self, S, S1):
        L = self.L
        inc = self.increments(S, S1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        o = L.nr
        parts = []
        if L.free:
            parts = [inc[..., :3] - gp, inc[..., 3:6] - gth, inc[..., 6:12]]
        return jnp.concatenate(parts + [inc[..., o:o + L.nj] - gq, inc[..., o + L.nj:]], -1)

    def it_integrate(self, S, d):
        L = self.L
        p, R, v, w, q, qd, aux = S
        o = L.nr
        dq, dqd, da = d[..., o:o + L.nj], d[..., o + L.nj:o + 2 * L.nj], d[..., o + 2 * L.nj:]
        qd1 = qd + dqd
        if L.free:
            dp, dth, dv, dw = d[..., 0:3], d[..., 3:6], d[..., 6:9], d[..., 9:12]
            v1, w1 = v + mv(R, dv), w + mv(R, dw)
            gp, gth, gq = self._drift(S, v1, w1, qd1)
            H = yaw_mat(R)
            root = (p + mv(H, dp + gp), R @ so3_exp(dth + gth), v1, w1)
        else:
            _, _, gq = self._drift(S, None, None, qd1)
            root = (None,) * 4
        return root + (q + dq + gq, qd1, jnp.maximum(aux + da, 0.0))

    def it_error(self, S_hat, S):  # state error in the true state's frames
        r = self._root_err(S, S_hat) if self.L.free else []
        return jnp.concatenate(r + [S_hat[4] - S[4], S_hat[5] - S[5], S_hat[6] - S[6]], -1)

    # ---------------- sm
    def sm_features(self, s):
        L = self.L
        qpos, qvel, aux = self.split(s)
        r = []
        if L.free:
            q = qnorm(qpos[..., 3:7])
            hq = heading(q)
            ql = qmul(qconj(hq), q)
            ql = jnp.where(ql[..., :1] < 0, -ql, ql)
            r = [qpos[..., 2:3], rot6d(ql), qrot(qconj(hq), qvel[..., :3]), qvel[..., 3:6]]
        o, ov = (7, 6) if L.free else (0, 0)
        x = jnp.concatenate(r + [qpos[..., o:][..., L.feat_q], qvel[..., ov:], jnp.log1p(jnp.maximum(aux, 0.0))], -1)
        return x / self.in_scale

    def sm_integrate(self, s, delta):
        L = self.L
        d = delta * self.out_scale
        qpos, qvel, aux = self.split(s)
        dt, nj = L.dt, L.nj
        if L.free:
            dv_h, dw_b, dqd = d[..., 0:3], d[..., 3:6], d[..., 6:6 + nj]
            dp_h, dth_b, dq = d[..., 6 + nj:9 + nj], d[..., 9 + nj:12 + nj], d[..., 12 + nj:12 + 2 * nj]
            da = d[..., 12 + 2 * nj:]
            p, q, qj, v, w, qd = qpos[..., :3], qnorm(qpos[..., 3:7]), qpos[..., 7:], qvel[..., :3], qvel[..., 3:6], qvel[..., 6:]
            hq = heading(q)
            v2, w2, qd2 = v + qrot(hq, dv_h), w + dw_b, qd + dqd
            p2 = p + dt * v2 + qrot(hq, dp_h)
            q2 = qnorm(qmul(q, from_rotvec(dt * w2 + dth_b)))
            qj2 = qj + dt * qd2 + dq
            return jnp.concatenate([p2, q2, qj2, v2, w2, qd2, jnp.maximum(aux + da, 0.0)], -1)
        dqd, dq, da = d[..., :nj], d[..., nj:2 * nj], d[..., 2 * nj:]
        qd2 = qvel + dqd
        return jnp.concatenate([qpos + dt * qd2 + dq, qd2, jnp.maximum(aux + da, 0.0)], -1)

    def sm_error(self, s_pred, s_true):
        L = self.L
        q1, v1, a1 = self.split(s_pred)
        q2, v2, a2 = self.split(s_true)
        r = []
        if L.free:
            rot = to_rotvec(qmul(qconj(qnorm(q2[..., 3:7])), qnorm(q1[..., 3:7])))
            r = [q1[..., :3] - q2[..., :3], rot, v1[..., :3] - v2[..., :3], v1[..., 3:6] - v2[..., 3:6]]
            q1, q2, v1, v2 = q1[..., 7:], q2[..., 7:], v1[..., 6:], v2[..., 6:]
        return jnp.concatenate(r + [q1 - q2, v1 - v2, a1 - a2], -1) / self.err_scale

    # ---------------- step / loss / normalisers
    def _inputs(self, a, ctx):
        return [a] if ctx is None else [a, ctx]

    def step(self, wm, s, a, ctx=None):
        """s (..., ns), a (..., nu) applied action (task units of the model input), ctx (..., ctx_dim) -> next s."""
        if self.arch == "sm":
            return self.sm_integrate(s, mlp(wm["net"], jnp.concatenate([self.sm_features(s), *self._inputs(a, ctx)], -1),
                                            self.precision))
        nm = wm["norm"]
        S = self.S(s)
        x = (jnp.concatenate([self.it_features(S), *self._inputs(a, ctx)], -1) - nm["inp"]["mean"]) \
            / nstd(nm["inp"], EPS_IN)
        y = mlp(wm["net"], x, self.precision)
        return self.vec(self.it_integrate(S, y * nstd(nm["out"], EPS_OUT) + nm["out"]["mean"]))

    def window_loss(self, net, norm, s0, s1, acts, mask, ctx=None):
        """s0 (n, ns), s1 (k, n, ns) the true successors, acts (k, n, nu), mask (k, n), ctx (n, ctx_dim) -> (loss,
        per-step mean normalised squared error (k,))."""
        wm = dict(net=net, norm=norm)
        if self.arch == "it":
            sd = jnp.maximum(nstd(norm["inc"], EPS_OUT), self.floor)

            def body(s, xs):
                a, t = xs
                s2 = self.step(wm, s, a, ctx)
                e = jnp.mean((self.it_error(self.S(s2), self.S(t)) / sd) ** 2, -1)
                return s2, (e, e)
        else:
            def body(s, xs):
                a, t = xs
                s2 = self.step(wm, s, a, ctx)
                e = self.sm_error(s2, t)
                return s2, (jnp.sum(e * e, -1), jnp.mean(e * e, -1))
        _, (e, nse) = jax.lax.scan(body, s0, (acts, s1), unroll=self.unroll)
        e, nse = jnp.where(mask > 0, e, 0.0), jnp.where(mask > 0, nse, 0.0)
        if self.arch == "it":  # summed over valid steps, / batch
            loss = jnp.sum(e) / s0.shape[0]
        else:  # mean over valid transitions
            loss = jnp.sum(e) / jnp.maximum(jnp.sum(mask), 1.0)
        per = jnp.sum(nse, 1) / jnp.maximum(jnp.sum(mask, 1), 1.0)
        return loss, per

    def update_norms(self, norm, s0, s1, a, w, ctx=None):
        if self.arch == "sm":
            return norm
        S0, S1 = self.S(s0), self.S(s1)
        return dict(inp=norm_update(norm["inp"], jnp.concatenate([self.it_features(S0), *self._inputs(a, ctx)], -1), w),
                    out=norm_update(norm["out"], self.it_targets(S0, S1), w),
                    inc=norm_update(norm["inc"], self.increments(S0, S1), w))
