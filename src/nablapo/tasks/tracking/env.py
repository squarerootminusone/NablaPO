"""The G1 motion-tracking environment (a TaskEnv).

- robot: the mjlab G1 (tasks.g1); PD gains kp = armature (2 pi 10 Hz)^2, kd = 4 armature 2 pi 10 Hz; actions
  q_sp = q0 + 0.25 effort / kp * a around the knees-bent pose, or with residual actions around the next reference
  frame's joint angles; 4 x 5 ms physics substeps, 50 Hz control
- reward: BeyondMimic's tracking terms over 14 bodies, anchor torso_link, every term multiplied by dt = 0.02; the
  action-rate term on the commanded setpoints (action_rate_space "setpoint"), so residual actions have the reward of
  absolute actions with the same setpoints
- policy input: 10-frame history of 93-d proprioception and a goal of 10 future reference frames (68-d each,
  reference-intrinsic) plus the orientation part of the anchor-relative reference pose (6-d)
- domain randomisation per episode (each term switched by the config): foot friction, encoder bias, torso CoM offset;
  observation and reset noise
- termination: |z_root - z_ref| > term_height or pelvis gravity-z difference > term_tilt
- privileged critic input: clean proprioception, goal, root errors, anchor pose and the DR context

The physics step is batched (batch_step: NablaEngine or MuJoCo Warp, then the per-env finish); MJX provides the
model / data containers and the kinematics of reset and restored states. Every other function acts on one env.
"""

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math as mjm
from mujoco.mjx._src import smooth

from ..api import ObsLayout, Segment
from ..g1 import model as g1
from ..g1.env_base import G1EnvMixin

BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
ANCHOR = "torso_link"
DT = g1.DT
HIST, FUTURE = 10, 10
PROPRIO_DIM, GOAL_FRAME_DIM, ANCHOR_DIM = 93, 68, 9
GOAL_ANCHOR = slice(3, 9)  # the orientation part of the anchor-relative pose
STD = dict(body_pos=0.3, body_ori=0.4, body_lin_vel=1.0, body_ang_vel=3.14, root_pos=0.3, root_ori=0.4)
TRACK_TERMS = tuple(STD)
NOISE = dict(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05)
SCALE = dict(joint_vel=1 / 5.0, ang_vel=1 / 2.0)


class Xi(NamedTuple):
    """Per-episode domain-randomisation context."""
    friction: jnp.ndarray   # ()
    enc_bias: jnp.ndarray   # (nu,)
    com: jnp.ndarray        # (3,) torso CoM offset


class State(NamedTuple):
    dx: mjx.Data
    index: jnp.ndarray      # reference frame the robot is at
    ep: jnp.ndarray         # steps since reset
    hist: jnp.ndarray       # (HIST, PROPRIO_DIM) proprioception, newest last
    prev_a: jnp.ndarray     # (nu,)
    xi: Xi
    key: jnp.ndarray


from ...so3 import heading as yaw_quat, np_rotate_inv as _np_rotate_inv, quat_angle_sq


def gravity_b(q):
    return mjm.rotate(jnp.array([0.0, 0.0, -1.0]), mjm.quat_inv(q))


def goal_features(lib, q0):
    """Per-frame goal features (68): joint angles - q0, scaled joint velocities, gravity in the root frame, scaled root
    angular velocity, heading-frame root linear velocity, root height."""
    q = lib.qpos[:, 3:7]
    grav = _np_rotate_inv(q, np.array([0.0, 0.0, -1.0]))
    w, z = q[:, 0], q[:, 3]
    yaw = np.arctan2(2 * (w * z + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + z ** 2))
    qy = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    lin_h = _np_rotate_inv(qy, lib.qvel[:, :3])
    return np.concatenate([lib.qpos[:, 7:] - q0, lib.qvel[:, 6:] * SCALE["joint_vel"], grav,
                           lib.qvel[:, 3:6] * SCALE["ang_vel"], lin_h, lib.qpos[:, 2:3]], axis=1).astype(np.float32)


class TrackingEnv(G1EnvMixin):
    TABLES = ("ref_qpos", "ref_qvel", "ref_body_pos", "ref_body_quat", "ref_body_lin", "ref_body_ang", "ref_last",
              "goal_feat")
    wm_state = "qpos_qvel"
    bodies = BODIES  # the tracked bodies (an env can stand in for a library of them: CompactTrackingEnv share)

    def __init__(self, lib, cfg, scene):
        """lib: MotionLibrary with bodies == BODIES; cfg: TrackingConfig; scene: the Menagerie G1 scene_mjx.xml."""
        assert tuple(lib.bodies) == BODIES, "load the library with bodies=BODIES"
        self.cfg = cfg
        self.m, kp = g1.build_model(scene, cfg.solver_iterations)
        m = self.m
        dev = jax.local_devices()[0]
        self.mx = mjx.put_model(m, device=dev)
        d = mujoco.MjData(m)
        d.qpos[2] = 1.5  # template only; resets overwrite qpos / qvel
        mujoco.mj_forward(m, d)
        self.d0 = mjx.put_data(m, d, device=dev)
        self.nu = self.action_dim = m.nu
        self.kp = kp
        self._q0_np = g1.default_pose(m)
        self.q0 = jnp.asarray(self._q0_np, jnp.float32)
        self.effort = g1.effort_limits(m)
        self.action_scale = jnp.asarray(0.25 * self.effort / kp, jnp.float32)
        self.action_origin = jnp.zeros(m.nu) if cfg.residual_action else self.q0
        self.ctrl_lo = jnp.asarray(m.actuator_ctrlrange[:, 0], jnp.float32)
        self.ctrl_hi = jnp.asarray(m.actuator_ctrlrange[:, 1], jnp.float32)
        jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        mid, half = jr.mean(1), 0.5 * (jr[:, 1] - jr[:, 0]) * 0.9
        self.soft_lo, self.soft_hi = jnp.asarray(mid - half, jnp.float32), jnp.asarray(mid + half, jnp.float32)
        self.body_ids = jnp.asarray([m.body(n).id for n in BODIES])
        self.anchor_k = BODIES.index(ANCHOR)
        self.torso_id = m.body(ANCHOR).id
        self.root_com_id = int(m.body_rootid[m.body("pelvis").id])
        self.foot_pairs = np.asarray([i for i in range(m.npair)
                                      if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")])
        self.dt = DT
        rw = cfg.reward
        self.weights = {k: getattr(rw, k) for k in (*TRACK_TERMS, "action_rate", "joint_limit")}
        self.max_reward = DT * sum(self.weights[k] for k in TRACK_TERMS if self.weights[k] > 0)
        self.hazard_thresholds = (cfg.term_height, cfg.term_tilt)
        self.physics = None
        self.set_library(lib)
        self.hist_dim = HIST * PROPRIO_DIM
        self.goal_dim = FUTURE * GOAL_FRAME_DIM + (GOAL_ANCHOR.stop - GOAL_ANCHOR.start)
        self.xi_dim = 1 + m.nu + 3
        self.critic_dim = PROPRIO_DIM + ANCHOR_DIM + self.goal_dim + 1 + 3 + self.xi_dim
        nu = m.nu
        proprio = (Segment("joint_pos", nu, 1.0, NOISE["joint_pos"], "joint angles - default pose (rad)"),
                   Segment("joint_vel", nu, SCALE["joint_vel"], NOISE["joint_vel"], "joint velocities (rad/s)"),
                   Segment("ang_vel", 3, SCALE["ang_vel"], NOISE["ang_vel"], "pelvis angular velocity, body frame"),
                   Segment("gravity", 3, 1.0, NOISE["gravity"], "gravity direction in the pelvis frame"),
                   Segment("prev_action", nu, 1.0, 0.0, "previous action"))
        goal = (Segment("ref_frames", FUTURE * GOAL_FRAME_DIM, 1.0, 0.0,
                        "next 10 reference frames: joint angles - q0, joint velocities x 0.2, gravity in the root "
                        "frame, root angular velocity x 0.5, heading-frame root velocity, root height"),
                Segment("anchor_ori", 6, 1.0, 0.05, "first two columns of the reference anchor orientation in the "
                                                    "robot anchor frame"))
        critic = (Segment("proprio", PROPRIO_DIM), Segment("goal", self.goal_dim), Segment("root_err", 4),
                  Segment("anchor_rel", ANCHOR_DIM), Segment("dr_context", self.xi_dim))
        self.obs = ObsLayout(proprio, HIST, goal, 6 if cfg.anchor_to_decoder else 0, critic)

    def set_library(self, lib):
        self.lib_names = list(lib.names)
        self.ref_qpos = jnp.asarray(lib.qpos)
        self.ref_qvel = jnp.asarray(lib.qvel)
        self.ref_body_pos = jnp.asarray(lib.body_pos)
        self.ref_body_quat = jnp.asarray(lib.body_quat)
        self.ref_body_lin = jnp.asarray(lib.body_lin_vel)
        self.ref_body_ang = jnp.asarray(lib.body_ang_vel)
        self.ref_last = jnp.asarray(lib.last)
        self.starts = np.asarray(lib.starts)
        self.lengths = np.asarray([lib.last[s] - s + 1 for s in lib.starts])
        self.n_frames = len(lib.last)
        self.valid = np.arange(self.n_frames) < lib.last
        self.goal_feat = jnp.asarray(goal_features(lib, self._q0_np))
        if self.cfg.ref_vel_point == "origin":
            self.ref_body_lin = self.origin_lin_table(lib.qpos, lib.qvel)

    def origin_lin_table(self, qpos, qvel, chunk=8192):
        """(F, nb, 3) body-origin linear velocity of the tracked bodies in the reference states, from MJX kinematics on
        the robot model (what _body_vel gives a robot in that state)."""
        def one(q, v):
            dx = self._post(self.mx, self.d0.replace(qpos=q, qvel=v))
            return self._body_vel(dx)[0]
        fn = jax.jit(jax.vmap(one))
        qpos, qvel = np.asarray(qpos, np.float32), np.asarray(qvel, np.float32)
        out = []
        for a in range(0, len(qpos), chunk):
            q, v = qpos[a:a + chunk], qvel[a:a + chunk]
            k = len(q)
            if k < chunk:  # pad with the last frame (one compiled shape)
                q = np.concatenate([q, np.repeat(q[-1:], chunk - k, 0)])
                v = np.concatenate([v, np.repeat(v[-1:], chunk - k, 0)])
            out.append(np.asarray(fn(jnp.asarray(q), jnp.asarray(v)))[:k])
        return jnp.asarray(np.concatenate(out), jnp.float32)

    def tables(self):
        """Reference arrays, passed into jitted code as arguments and bound there (not compile-time constants)."""
        return {k: getattr(self, k) for k in self.TABLES}

    def bind(self, tables):
        e = copy.copy(self)
        e.__dict__.update(tables)
        return e

    # ---------------------------------------------------------------- DR / model
    def sample_xi(self, key):
        dr = self.cfg.dr
        k1, k2, k3 = jax.random.split(key, 3)
        fr = jax.random.uniform(k1, (), minval=dr.friction_range[0], maxval=dr.friction_range[1]) \
            if dr.friction == "on" else jnp.float32(1.0)
        eb = jax.random.uniform(k2, (self.nu,), minval=dr.enc_bias_range[0], maxval=dr.enc_bias_range[1]) \
            if dr.enc_bias == "on" else jnp.zeros(self.nu)
        lim = jnp.asarray(dr.com_range)
        com = jax.random.uniform(k3, (3,), minval=-lim, maxval=lim) if dr.com == "on" else jnp.zeros(3)
        return Xi(fr, eb, com)

    def model_for(self, xi):
        pf = self.mx.pair_friction.at[self.foot_pairs, :2].set(xi.friction)
        ipos = self.mx.body_ipos.at[self.torso_id].add(xi.com)
        return self.mx.replace(pair_friction=pf, body_ipos=ipos)

    # ---------------------------------------------------------------- observations
    def proprio(self, dx, xi, prev_a):
        return jnp.concatenate([dx.qpos[7:] - self.q0 + xi.enc_bias, dx.qvel[6:] * SCALE["joint_vel"],
                                dx.qvel[3:6] * SCALE["ang_vel"], gravity_b(dx.qpos[3:7]), prev_a])

    def _noise(self, key):
        lim = jnp.concatenate([
            jnp.full(self.nu, NOISE["joint_pos"]), jnp.full(self.nu, NOISE["joint_vel"] * SCALE["joint_vel"]),
            jnp.full(3, NOISE["ang_vel"] * SCALE["ang_vel"]), jnp.full(3, NOISE["gravity"]), jnp.zeros(self.nu)])
        return jax.random.uniform(key, (PROPRIO_DIM,), minval=-1.0, maxval=1.0) * lim

    def _anchor_rel(self, dx, frame):
        """Reference anchor pose in the robot anchor frame: position (3) + first two rotation columns (6)."""
        ra_p, ra_q = dx.xpos[self.torso_id], dx.xquat[self.torso_id]
        ma_p, ma_q = self.ref_anchor(frame)
        pos = mjm.rotate(ma_p - ra_p, mjm.quat_inv(ra_q))
        rot = mjm.quat_to_mat(mjm.quat_mul(mjm.quat_inv(ra_q), ma_q))
        return jnp.concatenate([pos, rot[:, 0], rot[:, 1]])

    def ref_anchor(self, frame):
        """The reference anchor's world pose (position, quaternion) at frame."""
        return self.ref_body_pos[frame, self.anchor_k], self.ref_body_quat[frame, self.anchor_k]

    def goal_ref(self, frame):
        """The static part of the goal (the next FUTURE frames' features): a function of the frame index alone."""
        idx = jnp.minimum(frame + jnp.arange(FUTURE), self.ref_last[frame])
        return self.goal_feat[idx].reshape(-1)

    def static_goals(self, index0, horizon):
        """(horizon, n, FUTURE * 68): goal_ref along the clip from each start frame (held at the clip end)."""
        n = index0.shape[0]
        fr = jnp.minimum(index0[None, :] + jnp.arange(horizon)[:, None], self.ref_last[index0][None, :])
        return jax.vmap(self.goal_ref)(fr.reshape(-1)).reshape(horizon, n, -1)

    def goal(self, state, key=None):
        g = self.goal_ref(state.index)
        a = self._anchor_rel(state.dx, state.index)[GOAL_ANCHOR]
        if key is not None and self.cfg.dr.obs_noise == "on":
            a = a + jax.random.uniform(key, a.shape, minval=-1.0, maxval=1.0) * 0.05
        return jnp.concatenate([g, a])

    def policy_obs(self, state, key):
        return state.hist.reshape(-1), self.goal(state, key)

    def critic_obs(self, state):
        dx = state.dx
        rq = self.ref_qpos[state.index]
        qy_inv = mjm.quat_inv(yaw_quat(dx.qpos[3:7]))
        root_err = jnp.concatenate([dx.qpos[2:3] - rq[2:3], mjm.rotate(dx.qvel[:3], qy_inv)])
        xi = state.xi
        xi_n = jnp.concatenate([((xi.friction - 0.75) / 0.45)[None], xi.enc_bias / 0.01, xi.com / 0.05])
        g = jnp.concatenate([self.goal_ref(state.index), self._anchor_rel(dx, state.index)[GOAL_ANCHOR]])
        pa = state.prev_a
        if self.cfg.obs_applied_action:  # as applied at the previous frame
            pa = self.applied_action(pa, jnp.maximum(state.index - 1, 0))
        return jnp.concatenate([self.proprio(dx, xi, pa), g, root_err, self._anchor_rel(dx, state.index), xi_n])

    # ---------------------------------------------------------------- reset / step
    def reset(self, key, frame):
        """Start an episode at reference `frame`."""
        kq, kv, kj, kx, kn, ks = jax.random.split(key, 6)
        qpos, qvel = self.ref_qpos[frame], self.ref_qvel[frame]
        if self.cfg.dr.reset_noise == "on":
            u = lambda k, lim: jax.random.uniform(k, (len(lim),), minval=-jnp.asarray(lim), maxval=jnp.asarray(lim))  # noqa: E731
            k1, k2 = jax.random.split(kq)
            qpos = qpos.at[:3].add(u(k1, [0.05, 0.05, 0.01]))
            rpy = u(k2, [0.1, 0.1, 0.2])
            dq = mjm.axis_angle_to_quat(rpy / (jnp.linalg.norm(rpy) + 1e-9), jnp.linalg.norm(rpy))
            qpos = qpos.at[3:7].set(mjm.quat_mul(dq, qpos[3:7]))
            qvel = qvel.at[:6].add(u(kv, [0.5, 0.5, 0.2, 0.52, 0.52, 0.78]))
            qpos = qpos.at[7:].set(jnp.clip(qpos[7:] + u(kj, [0.1] * self.nu), self.soft_lo, self.soft_hi))
        xi = self.sample_xi(kx)
        dx = self.d0.replace(qpos=qpos, qvel=qvel, qacc_warmstart=jnp.zeros_like(self.d0.qacc))
        dx = self._post(self.model_for(xi), dx)
        p0 = self.proprio(dx, xi, jnp.zeros(self.nu))
        if self.cfg.dr.obs_noise == "on":
            p0 = p0 + self._noise(kn)
        return State(dx, jnp.int32(frame), jnp.int32(0), jnp.tile(p0, (HIST, 1)), jnp.zeros(self.nu), xi, ks)

    def _post(self, mx, dx):
        dx = mjx.kinematics(mx, dx)
        dx = smooth.com_pos(mx, dx)
        return smooth.com_vel(mx, dx)

    def action_base(self, frame):
        """The setpoint of action 0: q0, or with residual actions the joint angles of the next reference frame."""
        if self.cfg.residual_action:
            return self.ref_qpos[jnp.minimum(frame + 1, self.ref_last[frame]), 7:]
        return self.q0

    @property
    def action_limits(self):
        """(lo, hi) of the setpoint range in action units around q0: (ctrl range - q0) / scale."""
        return (self.ctrl_lo - self.q0) / self.action_scale, (self.ctrl_hi - self.q0) / self.action_scale

    def action_shift(self, frame):
        """With residual actions, (action_base(frame) - q0) / scale (any batch shape of frame): the setpoint range in
        action units is action_limits minus it; None with absolute actions (no shift)."""
        if not self.cfg.residual_action:
            return None
        return (self.action_base(frame) - self.q0) / self.action_scale

    def ctrl_of(self, action, frame):
        """Joint setpoints action_base + scale x action, clipped to the setpoint range."""
        return jnp.clip(self.action_base(frame) + self.action_scale * action, self.ctrl_lo, self.ctrl_hi)

    def applied_action(self, action, frame):
        """The action as applied: the clipped setpoint mapped back to action units."""
        return (self.ctrl_of(action, frame) - self.action_base(frame)) / self.action_scale

    def action_change(self, action, prev):
        """The action-rate term's argument (per joint, action units). Absolute actions: a_t - a_{t-1}. Residual actions
        with action_rate_space "setpoint": the change of the commanded (unclipped) setpoint over the scale, with the
        default pose as the setpoint before a reset; "raw": a_t - a_{t-1} of the residual outputs. prev is a reset
        state when prev.ep == 0, or when prev.prev_a is exactly 0 and every history row is the same (reset() tiles one
        proprioception)."""
        prev_action = prev.prev_a
        if not (self.cfg.residual_action and self.cfg.action_rate_space == "setpoint"):
            return action - prev_action
        f = prev.index
        base = self.action_base(f)
        fresh = (prev.ep == 0) | (jnp.all(prev_action == 0) & jnp.all(prev.hist == prev.hist[:1]))
        return jnp.where(fresh, action + (base - self.q0) / self.action_scale,
                         action - prev_action + (base - self.ref_qpos[f, 7:]) / self.action_scale)

    def batch_step(self, state, action):
        """The physics backend on the whole batch, then each env's finish."""
        phys = self.physics[state.index.shape[0]]
        out = phys.step(state.dx.qpos, state.dx.qvel, state.dx.qacc_warmstart,
                        jax.vmap(self.ctrl_of)(action, state.index), state.xi.friction, state.xi.com)
        if len(out) == 8:  # engine with kinematics: (qpos', qvel', warm', qpos_n, xpos, xquat, cvel, subtree_com)
            _, v, w, qn, xp, xq, cv, sc = out
            return jax.vmap(self.finish_physics_kin)(state, action, qn, v, w, xp, xq, cv, sc)
        q, v, w = out
        return jax.vmap(self.finish_physics)(state, action, q, v, w)

    def step(self, state, action):
        raise NotImplementedError("the tracking task steps whole batches (batch_step)")

    def finish_physics(self, state, action, qpos, qvel, warm):
        """The next state given the physics result (qpos, qvel, warm start); MJX recomputes the kinematics."""
        mx = self.model_for(state.xi)
        key, kn, _ = jax.random.split(state.key, 3)
        dx = state.dx.replace(qpos=qpos, qvel=qvel, qacc_warmstart=warm)
        return self._finish(state, action, self._post(mx, dx), key, kn)

    def finish_physics_kin(self, state, action, qpos_n, qvel, warm, xpos, xquat, cvel, subtree_com):
        """The next state given the physics result with the body kinematics (the engine's outputs)."""
        key, kn, _ = jax.random.split(state.key, 3)
        dx = state.dx.replace(qpos=qpos_n, qvel=qvel, qacc_warmstart=warm, xpos=xpos, xquat=xquat, cvel=cvel,
                              subtree_com=subtree_com)
        return self._finish(state, action, dx, key, kn)

    def _finish(self, state, action, dx, key, kn):
        frame = jnp.minimum(state.index + 1, self.ref_last[state.index])
        p = self.proprio(dx, state.xi, self.applied_action(action, state.index) if self.cfg.obs_applied_action
                         else action)
        if self.cfg.dr.obs_noise == "on":
            p = p + self._noise(kn)
        hist = jnp.concatenate([state.hist[1:], p[None]], 0)
        return State(dx, frame, state.ep + 1, hist, action, state.xi, key)

    # ---------------------------------------------------------------- reward / termination
    def _body_vel(self, dx):
        ids = self.body_ids
        ang = dx.cvel[ids, :3]
        lin = dx.cvel[ids, 3:] - jnp.cross(dx.xpos[ids] - dx.subtree_com[self.root_com_id], ang)
        return lin, ang

    def ref_rows(self, f):
        """The tracked bodies' reference (pos, quat, lin, ang) at frame f, from the tables."""
        return self.ref_body_pos[f], self.ref_body_quat[f], self.ref_body_lin[f], self.ref_body_ang[f]

    def tracking_errors(self, dx, f, ref=None):
        """Squared errors of the six tracking terms; the reference re-anchored to the robot anchor in xy and yaw.
        ref: the tracked bodies' reference (pos, quat, lin, ang) at f, else the tables' (ref_rows)."""
        ids, k = self.body_ids, self.anchor_k
        pos, quat = dx.xpos[ids], dx.xquat[ids]
        lin, ang = self._body_vel(dx)
        rp, rq, ref_lin, ref_ang = self.ref_rows(f) if ref is None else ref
        ra_p, ra_q, ma_p, ma_q = pos[k], quat[k], rp[k], rq[k]
        d_pos = jnp.concatenate([ra_p[:2], ma_p[2:]])
        d_ori = yaw_quat(mjm.quat_mul(ra_q, mjm.quat_inv(ma_q)))
        rel_p = d_pos + jax.vmap(lambda p: mjm.rotate(p - ma_p, d_ori))(rp)
        rel_q = jax.vmap(lambda q: mjm.quat_mul(d_ori, q))(rq)
        return dict(root_pos=jnp.sum((ma_p - ra_p) ** 2), root_ori=quat_angle_sq(ma_q, ra_q),
                    body_pos=jnp.mean(jnp.sum((rel_p - pos) ** 2, -1)),
                    body_ori=jnp.mean(jax.vmap(quat_angle_sq)(rel_q, quat)),
                    body_lin_vel=jnp.mean(jnp.sum((ref_lin - lin) ** 2, -1)),
                    body_ang_vel=jnp.mean(jnp.sum((ref_ang - ang) ** 2, -1)))

    def reward(self, prev, state, action, ref=None):
        """(total, terms) for reaching `state` from `prev` with `action`; ref: see tracking_errors."""
        w = self.weights
        err = self.tracking_errors(state.dx, state.index, ref)
        terms = {n: DT * w[n] * jnp.exp(-e / STD[n] ** 2) for n, e in err.items()}
        q = state.dx.qpos[7:]
        terms["action_rate"] = DT * w["action_rate"] * jnp.sum(self.action_change(action, prev) ** 2)
        terms["joint_limit"] = DT * w["joint_limit"] * jnp.sum(
            jnp.maximum(q - self.soft_hi, 0.0) + jnp.maximum(self.soft_lo - q, 0.0))
        return sum(terms.values()), terms

    def terminated(self, state):
        dx, rq = state.dx, self.ref_qpos[state.index]
        dz = jnp.abs(dx.qpos[2] - rq[2])
        dg = jnp.abs(gravity_b(dx.qpos[3:7])[2] - gravity_b(rq[3:7])[2])
        bad = ~jnp.all(jnp.isfinite(dx.qpos)) | ~jnp.all(jnp.isfinite(dx.qvel))
        return (dz > self.cfg.term_height) | (dg > self.cfg.term_tilt) | bad

    def truncated(self, state):
        """The clip ended."""
        return state.index >= self.ref_last[state.index]

    def hazard_features(self, state):
        """[term_height - dz, d dz/dt, term_tilt - dtilt, d dtilt/dt], dz = |z - z_ref|, dtilt = |g_z - g_z,ref|."""
        dx, f = state.dx, state.index
        rq, rv = self.ref_qpos[f], self.ref_qvel[f]
        ez = dx.qpos[2] - rq[2]
        rate_z = jnp.sign(ez) * (dx.qvel[2] - rv[2])
        g, gr = gravity_b(dx.qpos[3:7]), gravity_b(rq[3:7])
        gdot, grdot = jnp.cross(g, dx.qvel[3:6])[2], jnp.cross(gr, rv[3:6])[2]
        et = g[2] - gr[2]
        rate_t = jnp.sign(et) * (gdot - grdot)
        return jnp.stack([self.cfg.term_height - jnp.abs(ez), rate_z, self.cfg.term_tilt - jnp.abs(et), rate_t])

    @staticmethod
    def compact(state):
        """The arrays that determine a State (works batched)."""
        dx = state.dx
        return dict(qpos=dx.qpos, qvel=dx.qvel, qacc_warmstart=dx.qacc_warmstart, index=state.index, ep=state.ep,
                    hist=state.hist, prev_a=state.prev_a, xi=state.xi, key=state.key)

    def restore(self, c):
        """A full State from compact(); derived Data fields are recomputed."""
        dx = self.d0.replace(qpos=c["qpos"], qvel=c["qvel"], qacc_warmstart=c["qacc_warmstart"])
        dx = self._post(self.model_for(c["xi"]), dx)
        return State(dx, c["index"], c["ep"], c["hist"], c["prev_a"], c["xi"], c["key"])

    # ---------------------------------------------------------------- WM mode (batched over envs)
    @property
    def wm_ctx_dim(self):
        return self.xi_dim

    def wm_layout(self):
        """(MuJoCo model, auxiliary outputs, control timestep) of the model state [qpos, qvel]."""
        return self.m, 0, DT

    def wm_vec(self, state):
        return jnp.concatenate([state.dx.qpos, state.dx.qvel], -1)

    def wm_ctx(self, state):
        """The normalised domain-randomisation context (friction, encoder bias, torso CoM offset)."""
        xi = state.xi
        return jnp.concatenate([((xi.friction - 0.75) / 0.45)[:, None], xi.enc_bias / 0.01, xi.com / 0.05], -1)

    def wm_mirror_ctx(self, ctx):
        perm, sign = (jnp.asarray(x) for x in self.wm_mirror())
        nu = self.nu
        return jnp.concatenate([ctx[..., :1], ctx[..., 1:1 + nu][..., perm] * sign, ctx[..., 1 + nu:2 + nu],
                                -ctx[..., 2 + nu:3 + nu], ctx[..., 3 + nu:]], -1)

    def wm_mirror(self):
        """(perm, sign) of the left-right mirror over the actuated joints (tasks.g1.model.mirror_maps)."""
        return g1.mirror_maps(self.m)

    def wm_action(self, state, action):
        """The model's action input: the action as an absolute-action equivalent (residual actions shifted by
        (setpoint base - q0) / scale)."""
        if not self.cfg.residual_action:
            return action
        return action + (jax.vmap(self.action_base)(state.index) - self.q0) / self.action_scale

    def wm_next(self, state, x, action):
        """The successor of `state` under `action` with the model's next [qpos, qvel] (kinematics recomputed)."""
        nq = self.m.nq
        return jax.vmap(self.finish_physics)(state, action, x[:, :nq], x[:, nq:], state.dx.qacc_warmstart)

    def wm_replace(self, s2, x):
        """The stepped state s2 with its [qpos, qvel] carrying x's derivatives: kinematics and the newest
        proprioception recomputed from x, their values kept (sg(old) + new - sg(new))."""
        sg = jax.lax.stop_gradient
        nq = self.m.nq

        def one(s, q, v):
            dx_new = self._post(self.model_for(s.xi), s.dx.replace(qpos=q, qvel=v))
            dx = jax.tree_util.tree_map(
                lambda a, b: sg(a) + b - sg(b) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a, s.dx, dx_new)
            pa = self.applied_action(s.prev_a, jnp.maximum(s.index - 1, 0)) if self.cfg.obs_applied_action \
                else s.prev_a
            p_new = self.proprio(dx_new, s.xi, pa)
            hist = s.hist.at[-1].set(sg(s.hist[-1]) + p_new - sg(p_new))
            return s._replace(dx=dx, hist=hist)
        return jax.vmap(one)(s2, x[:, :nq], x[:, nq:])

    def survival(self, state, tau=(0.02, 0.04)):
        """Differentiable stand-in for the termination test, 1 at zero error:
        min(1, sig((h - dz) / tau_z) / sig(h / tau_z)) * min(1, sig((t - dtilt) / tau_t) / sig(t / tau_t))."""
        tz, tt = tau

        def one(s):
            rq = self.ref_qpos[s.index]
            dz = jnp.abs(s.dx.qpos[2] - rq[2])
            dg = jnp.abs(gravity_b(s.dx.qpos[3:7])[2] - gravity_b(rq[3:7])[2])
            h, t = self.cfg.term_height, self.cfg.term_tilt
            sz = jax.nn.sigmoid((h - dz) / tz) / jax.nn.sigmoid(h / tz)
            st = jax.nn.sigmoid((t - dg) / tt) / jax.nn.sigmoid(t / tt)
            return jnp.minimum(sz, 1.0) * jnp.minimum(st, 1.0)
        return jax.vmap(one)(state)


# -------------------------------------------------------------------- compact reference library
REF_NAME = "tracking_ref"  # checkpoint_name of ref_bodies' outputs (a remat policy saves them instead of rerunning them)


def _rotate_inv(q, v):
    """R(q)^T v elementwise (any leading shape), the jnp twin of _np_rotate_inv (no matmul, so the matmul precision
    never applies)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    return jnp.stack([
        (1 - 2 * (y * y + z * z)) * vx + 2 * (x * y + w * z) * vy + 2 * (x * z - w * y) * vz,
        2 * (x * y - w * z) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z + w * x) * vz,
        2 * (x * z + w * y) * vx + 2 * (y * z - w * x) * vy + (1 - 2 * (x * x + y * y)) * vz,
    ], -1)


def goal_features_jnp(qpos, qvel, q0):
    """goal_features of reference frames from their qpos / qvel (any leading shape), on the device; equal to the
    host tables up to float32 rounding (~2e-6)."""
    q = qpos[..., 3:7]
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    grav = _rotate_inv(q, jnp.array([0.0, 0.0, -1.0], qpos.dtype))
    yaw = jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = jnp.zeros_like(yaw)
    lin_h = _rotate_inv(jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1), qvel[..., :3])
    return jnp.concatenate([qpos[..., 7:] - q0, qvel[..., 6:] * SCALE["joint_vel"], grav,
                            qvel[..., 3:6] * SCALE["ang_vel"], lin_h, qpos[..., 2:3]], -1)


class CompactTrackingEnv(TrackingEnv):
    """task.library = "compact": only the reference qpos, qvel (float32) and last (int32) live on the device (288 B per
    frame; BONES-SEED's 47.3M frames take 13.6 GB). The goal features and the reference anchor pose are computed per
    env from them; the tracked bodies' reference states at batch level (ref_bodies) with NablaEngine's batched
    kinematics (jax_ffi.kinematics_forward) or MJX. The same MDP as the full tables up to float32 rounding. The
    task-level functions act on whole batches (batched = True), because the engine's kinematics has no vmap rule."""
    TABLES = ("ref_qpos", "ref_qvel", "ref_last")
    batched = True

    def __init__(self, lib, cfg, scene, share=None):
        """share: another CompactTrackingEnv whose library (device tables) this env uses by reference (lib unused)."""
        self.ref_kin = None  # set_ref_kinematics; None: MJX
        self._share = share
        super().__init__(lib if share is None else share, cfg, scene)
        m = self.m
        ids = np.asarray(self.body_ids)
        self._ref_ipos = jnp.asarray(m.body_ipos[ids], jnp.float32)  # nominal COM offsets (ref_vel_point com)
        chain, b = [], self.torso_id  # bodies from the root's child down to the anchor (ref_anchor)
        while b != 1:
            chain.append(b)
            b = int(m.body_parentid[b])
        self._torso_chain = chain[::-1]

    def set_library(self, lib):
        if getattr(self, "_share", None) is not None:  # the other env's arrays, nothing uploaded
            o, self._share = self._share, None
            for k in (*self.TABLES, "lib_names", "starts", "lengths", "n_frames", "valid"):
                setattr(self, k, getattr(o, k))
            return
        self.lib_names = list(lib.names)
        self.ref_qpos = jnp.asarray(lib.qpos, jnp.float32)
        self.ref_qvel = jnp.asarray(lib.qvel, jnp.float32)
        self.ref_last = jnp.asarray(lib.last, jnp.int32)
        assert len(lib.last) * lib.qpos.shape[1] < 2 ** 31, "compact library: int32 gather indices (< ~59.6M frames)"
        self.starts = np.asarray(lib.starts)
        self.lengths = np.asarray(lib.last)[self.starts] - self.starts + 1
        self.n_frames = len(lib.last)
        self.valid = np.arange(self.n_frames) < np.asarray(lib.last)

    def set_ref_kinematics(self, fn):
        """fn(qpos (B, nq), qvel (B, nv), com (B, k)) -> (qpos_n, xpos, xquat, cvel, subtree_com) of all bodies, as
        NablaEngine's jax_ffi.kinematics_forward; None: MJX."""
        self.ref_kin = fn

    # ---------------------------------------------------------------- per env (overrides of the table readers)
    def ref_anchor(self, frame):
        """The anchor (torso) world pose from the reference qpos alone, as MuJoCo's kinematics computes it."""
        m, qpos = self.m, self.ref_qpos[frame]
        xp, xq = qpos[:3], qpos[3:7] / jnp.linalg.norm(qpos[3:7])
        for b in self._torso_chain:
            j = int(m.body_jntadr[b])
            qa = int(m.jnt_qposadr[j])
            xp = xp + mjm.rotate(jnp.asarray(m.body_pos[b], jnp.float32), xq)
            xq = mjm.quat_mul(xq, jnp.asarray(m.body_quat[b], jnp.float32))
            xq = mjm.quat_mul(xq, mjm.axis_angle_to_quat(jnp.asarray(m.jnt_axis[j], jnp.float32),
                                                         qpos[qa] - float(m.qpos0[qa])))
            xq = xq / jnp.linalg.norm(xq)
        return xp, xq

    def goal_ref(self, frame):
        idx = jnp.minimum(frame + jnp.arange(FUTURE), self.ref_last[frame])
        return goal_features_jnp(self.ref_qpos[idx], self.ref_qvel[idx], self.q0).reshape(-1)

    def goal_window(self, f0, h):
        """goal_ref along the clip from frame f0, (h, FUTURE * 68): row t = goal_ref(min(f0 + t, last[f0])), from the
        features of the h + FUTURE - 1 distinct frames."""
        rows = jnp.minimum(f0 + jnp.arange(h + FUTURE - 1), self.ref_last[f0])
        g = goal_features_jnp(self.ref_qpos[rows], self.ref_qvel[rows], self.q0)
        return g[jnp.arange(h)[:, None] + jnp.arange(FUTURE)[None, :]].reshape(h, -1)

    def ref_rows(self, f):
        raise ValueError("compact reference library: the tracked bodies' reference is computed at batch level "
                         "(ref_bodies)")

    # ---------------------------------------------------------------- batch level
    def _kin_mjx(self, qpos, qvel, com):
        def one(q, v):
            d = self._post(self.mx, self.d0.replace(qpos=q, qvel=v))
            return d.qpos, d.xpos, d.xquat, d.cvel, d.subtree_com
        return jax.vmap(one)(qpos, qvel)

    def _ref_from_kin(self, xpos, xquat, cvel, sc):
        """The tracked bodies' (pos, quat, lin, ang) from all bodies' kinematics; the linear velocity moved from the
        root subtree COM (cvel's point) to the body origin (ref_vel_point origin, as the robot's) or to each body's COM
        (com, as the full tables)."""
        ids = self.body_ids
        pos, quat, ang = xpos[:, ids], xquat[:, ids], cvel[:, ids, :3]
        if self.cfg.ref_vel_point == "origin":
            return pos, quat, cvel[:, ids, 3:] - jnp.cross(pos - sc[:, self.root_com_id, None], ang), ang
        xipos = pos + jax.vmap(jax.vmap(mjm.rotate))(jnp.broadcast_to(self._ref_ipos, pos.shape), quat)
        return pos, quat, cvel[:, ids, 3:] - jnp.cross(xipos - sc[:, self.root_com_id, None], ang), ang

    def ref_bodies(self, frames):
        """The tracked bodies' reference at `frames` (n,) as (pos, quat, lin, ang) of (n, 14, .): one batched
        kinematics call under stop_gradient, its outputs named REF_NAME."""
        from jax.ad_checkpoint import checkpoint_name
        q, v = jax.lax.stop_gradient((self.ref_qpos[frames], self.ref_qvel[frames]))
        if self.ref_kin is not None:
            from nablaengine import jax_ffi
            out = self.ref_kin(q, v, jnp.zeros((frames.shape[0], jax_ffi._com_words()), jnp.float32))
        else:
            out = self._kin_mjx(q, v, None)
        return tuple(checkpoint_name(x, REF_NAME) for x in self._ref_from_kin(*out[1:]))

    def static_goals(self, index0, horizon):
        return jax.vmap(lambda f0: self.goal_window(f0, horizon))(index0).transpose(1, 0, 2)

    def reset(self, key, frame):
        return jax.vmap(super().reset)(key, frame)

    def policy_obs(self, state, key):
        return jax.vmap(super().policy_obs)(state, key)

    def critic_obs(self, state):
        return jax.vmap(super().critic_obs)(state)

    def terminated(self, state):
        return jax.vmap(super().terminated)(state)

    def truncated(self, state):
        return jax.vmap(super().truncated)(state)

    def hazard_features(self, state):
        return jax.vmap(super().hazard_features)(state)

    def reward(self, prev, state, action):
        return jax.vmap(super().reward)(prev, state, action, self.ref_bodies(state.index))

    _batched_restore = True

    def restore(self, c):
        return jax.vmap(super().restore)(c)
