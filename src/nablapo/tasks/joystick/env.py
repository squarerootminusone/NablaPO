"""The G1 joystick environment (a TaskEnv): velocity commands from a standing start.

- robot: the mjlab G1 (tasks.g1); actions q_sp = q0 + 0.25 effort / kp * a around the knees-bent pose, 4 x 5 ms physics
  substeps, 50 Hz control
- commands (vx, vy in the heading frame, yaw rate), resampled every U[hold_steps) steps; the gait clock (tasks.joystick.
  gait) advances while the command is nonzero
- policy input: 10-frame history of 93-d proprioception and a goal of the scaled command (3), the clock phase as sin /
  cos (2) and the gait targets (cadence, lift, double support; 3), clock and targets zero at a zero command
- reward: the terms of JoystickReward with the weights of the config, each multiplied by dt = 0.02
- domain randomisation (tasks.g1.dr, each term switched by the config): pushes, PD stiffness scale, one-step action
  delay, foot friction, encoder bias, torso CoM offset, observation and reset noise
- termination: |z_root - z_stand| > term_height or |g_z + 1| of the pelvis > term_tilt; no truncation (the time limit
  is the learner's)
- privileged critic input: clean proprioception, goal, root height and velocity, the DR sample, the velocity
  averaged over the last stride period

The physics step is batched (batch_step: NablaEngine or MuJoCo Warp, then the per-env finish); every other function
acts on one env.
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
from ..g1 import dr as g1dr
from ..g1 import model as g1
from ..g1.env_base import G1EnvMixin
from ..tracking.env import gravity_b, yaw_quat
from . import gait

DT = g1.DT
HIST, PROPRIO_DIM, GOAL_DIM = 10, 93, 8
SCALE = dict(joint_vel=1 / 5.0, ang_vel=1 / 2.0)
CMD_SCALE = np.array([1.0, 2.0, 1.0], np.float32)
NH = 96                 # stride-average history (steps); above the longest stride period 2 / 1.3 s
ARM_CAPS = ("elbow_yaw", "wrist", "hand")
BODY_CAPS = ("pelvis", "left_hip", "right_hip", "left_thigh", "right_thigh")
ARM_TERMS = ("v_arm_env", "v_arm_latcm", "v_arm_swing", "v_arm_elbow")
# reference of v_arm_pose (rad): a relaxed standing arm pose
ARM_POSE_REF = {"left_shoulder_roll_joint": 0.2645, "left_shoulder_yaw_joint": 0.0469, "left_wrist_roll_joint": -0.0127,
                "left_wrist_pitch_joint": -0.0941, "left_wrist_yaw_joint": -0.0583,
                "right_shoulder_roll_joint": -0.2645, "right_shoulder_yaw_joint": -0.0469,
                "right_wrist_roll_joint": 0.0127, "right_wrist_pitch_joint": -0.0941, "right_wrist_yaw_joint": 0.0583}
PSEUDO, POLAR = g1.PSEUDO, g1.POLAR   # mirror of axial / polar body-frame vectors


class Xi(NamedTuple):
    """Per-episode DR sample and the command state."""
    friction: jnp.ndarray   # ()
    enc_bias: jnp.ndarray   # (nu,)
    com: jnp.ndarray        # (3,)
    kp: jnp.ndarray         # (nu,) stiffness scale
    delay: jnp.ndarray      # () 1.0: actions one step late
    cmd: jnp.ndarray        # (3,)
    mult: jnp.ndarray       # (3,) gait multipliers of the segment
    phase: jnp.ndarray      # () gait clock
    since: jnp.ndarray      # () steps since the command changed
    timers: jnp.ndarray     # (2,) steps until the next command, the next push
    phist: jnp.ndarray      # (NH, 2) pelvis xy (world) of the last steps, newest first
    pcnt: jnp.ndarray       # () valid entries of phist
    vavg: jnp.ndarray       # (2,) pelvis velocity averaged over the last stride period (heading frame)


class State(NamedTuple):
    dx: mjx.Data
    index: jnp.ndarray      # reset-space index (0; the command case in evaluation)
    ep: jnp.ndarray
    hist: jnp.ndarray       # (HIST, PROPRIO_DIM)
    prev_a: jnp.ndarray
    xi: Xi
    key: jnp.ndarray


def _yaw(q):
    return jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]))


class Mirror:
    """Left-right mirror of the joystick policy's inputs and outputs (reflection of the world y axis)."""

    def __init__(self, perm, sign, nu):
        self.perm, self.sign, self.nu = jnp.asarray(perm), jnp.asarray(sign), nu
        # goal: command (vx, -vy, -wz), clock half a stride on (-sin, -cos), gait targets unchanged
        self.goal_sign = jnp.asarray([1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0], jnp.float32)

    def joints(self, x):
        return x[..., self.perm] * self.sign

    def proprio(self, x):
        nu = self.nu
        return jnp.concatenate([self.joints(x[..., :nu]), self.joints(x[..., nu:2 * nu]),
                                x[..., 2 * nu:2 * nu + 3] * PSEUDO, x[..., 2 * nu + 3:2 * nu + 6] * POLAR,
                                self.joints(x[..., 2 * nu + 6:])], -1)

    def hist(self, h):
        sh = h.shape[:-1]
        return self.proprio(h.reshape(sh + (HIST, PROPRIO_DIM))).reshape(sh + (-1,))

    def goal(self, g):
        return g * self.goal_sign

    def action(self, a):
        return self.joints(a)


class JoystickEnv(G1EnvMixin):
    TABLES = ("arm_ramp", "eval_cmd")
    wm_state = "qpos_qvel"

    def __init__(self, cfg, scene, eval_cmds=None):
        """cfg: JoystickConfig; scene: the Menagerie G1 scene_mjx.xml; eval_cmds: (n, 3) fixed commands (evaluation:
        the reset-space index picks the command, held for the whole episode, table gait)."""
        self.cfg = cfg
        self.m, kp = g1.build_model(scene, cfg.solver_iterations)
        m = self.m
        dev = jax.local_devices()[0]
        self.mx = mjx.put_model(m, device=dev)
        d = mujoco.MjData(m)
        d.qpos[2] = 1.5
        mujoco.mj_forward(m, d)
        self.d0 = mjx.put_data(m, d, device=dev)
        self.nu = self.action_dim = nu = m.nu
        self.kp = kp
        self.kp_j = jnp.asarray(kp, jnp.float32)
        self.kd_j = jnp.asarray(-m.actuator_biasprm[:, 2], jnp.float32)
        self._q0_np = g1.default_pose(m)
        self.q0 = jnp.asarray(self._q0_np, jnp.float32)
        self.effort = g1.effort_limits(m)
        self.effort_j = jnp.asarray(self.effort, jnp.float32)
        self.action_scale = jnp.asarray(0.25 * self.effort / kp, jnp.float32)
        self.action_origin = self.q0
        self.ctrl_lo = jnp.asarray(m.actuator_ctrlrange[:, 0], jnp.float32)
        self.ctrl_hi = jnp.asarray(m.actuator_ctrlrange[:, 1], jnp.float32)
        jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(nu)])
        mid, half = jr.mean(1), 0.5 * (jr[:, 1] - jr[:, 0]) * 0.9
        self.soft_lo, self.soft_hi = jnp.asarray(mid - half, jnp.float32), jnp.asarray(mid + half, jnp.float32)
        jn = g1.joint_names(m)
        self._jn = jn
        self.leg = jnp.asarray([any(k in n for k in ("hip", "knee", "ankle")) for n in jn])
        self.ix = {n: jn.index(n) for n in ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
                                            "left_hip_pitch_joint", "right_hip_pitch_joint", "left_elbow_joint",
                                            "right_elbow_joint")}
        self.arm_pose_ix = jnp.asarray([jn.index(n) for n in ARM_POSE_REF])
        self.arm_pose_ref = jnp.asarray(list(ARM_POSE_REF.values()), jnp.float32)
        self.torso_id = m.body("torso_link").id
        self.pelvis_id = m.body("pelvis").id
        self.root_com_id = int(m.body_rootid[self.pelvis_id])
        self.foot_ids = jnp.asarray([m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")])
        self.hand_ids = jnp.asarray([m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")])
        self.foot_pairs = np.asarray([i for i in range(m.npair)
                                      if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")])
        self._init_soles()
        self._init_arm_pairs()
        self._init_stand()
        self.dt = DT
        rw = cfg.reward
        import dataclasses
        self.weights = {f.name: getattr(rw, f.name) for f in dataclasses.fields(rw)}
        pos = sum(w for w in self.weights.values() if w > 0)
        self.max_reward = DT * (pos if pos > 0 else 1.0)
        self.hazard_thresholds = (cfg.term_height, cfg.term_tilt)
        self.physics = None
        self.arm_ramp = jnp.float32(1.0)
        self.fixed = eval_cmds is not None
        self.eval_cmd = jnp.asarray(eval_cmds if self.fixed else np.zeros((1, 3)), jnp.float32)
        self.perm, self.sign = g1.mirror_maps(m)
        assert np.allclose(self._q0_np[self.perm] * self.sign, self._q0_np, atol=1e-6), "q0 is not mirror-symmetric"
        self.hist_dim = HIST * PROPRIO_DIM
        self.goal_dim = GOAL_DIM
        self.xi_dim = 1 + nu + 3 + nu + 1
        self.critic_dim = PROPRIO_DIM + GOAL_DIM + 4 + self.xi_dim + 2
        N = g1dr.OBS_NOISE
        proprio = (Segment("joint_pos", nu, 1.0, N["joint_pos"], "joint angles - default pose (rad)"),
                   Segment("joint_vel", nu, SCALE["joint_vel"], N["joint_vel"], "joint velocities (rad/s)"),
                   Segment("ang_vel", 3, SCALE["ang_vel"], N["ang_vel"], "pelvis angular velocity, body frame"),
                   Segment("gravity", 3, 1.0, N["gravity"], "gravity direction in the pelvis frame"),
                   Segment("prev_action", nu, 1.0, 0.0, "previous action"))
        goal = (Segment("command", 3, tuple(CMD_SCALE.tolist()), 0.0,
                        "vx (m/s), vy (m/s) in the heading frame and yaw rate (rad/s), scaled by (1, 2, 1)"),
                Segment("clock", 2, 1.0, 0.0, "sin and cos of 2 pi x the gait phase (0 at a zero command)"),
                Segment("gait", 3, 1.0, 0.0, "gait targets (cadence - 1.9) / 0.3 steps/s, (lift - 0.07) / 0.03 m, "
                                             "(double support - 0.15) / 0.1 (0 at a zero command)"))
        critic = (Segment("proprio", PROPRIO_DIM), Segment("goal", GOAL_DIM), Segment("root", 4),
                  Segment("dr_context", self.xi_dim), Segment("vavg", 2))
        self.obs = ObsLayout(proprio, HIST, goal, 0, critic)

    # ---------------------------------------------------------------- model geometry
    def _init_soles(self):
        m = self.m
        ends, rads = [], []
        for b in np.asarray(self.foot_ids):
            e, r = [], []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, m.geom_quat[g])
                    ax = R.reshape(3, 3)[:, 2] * m.geom_size[g, 1]
                    e += [m.geom_pos[g] + ax, m.geom_pos[g] - ax]
                    r += [m.geom_size[g, 0]] * 2
            ends.append(e)
            rads.append(r)
        n = max(len(e) for e in ends)
        self.sole_pts = jnp.asarray([e + [e[-1]] * (n - len(e)) for e in ends], jnp.float32)
        self.sole_r = jnp.asarray([r + [r[-1]] * (n - len(r)) for r in rads], jnp.float32)

    def _init_arm_pairs(self):
        m = self.m

        def caps(names):
            out = []
            for n in names:
                g = m.geom(f"{n}_collision")
                p, R = np.asarray(m.geom_pos[g.id]), np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g.id])
                h = float(m.geom_size[g.id, 1]) if m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
                ax = R.reshape(3, 3)[:, 2] * h
                out.append((int(m.geom_bodyid[g.id]), p - ax, p + ax, float(m.geom_size[g.id, 0])))
            return out
        arm = caps([f"{s}_{n}" for s in ("left", "right") for n in ARM_CAPS])
        body = caps(BODY_CAPS)
        pairs = [(a, b) for a in arm for b in body]
        self.clr_ab = jnp.asarray([[a[0], b[0]] for a, b in pairs], jnp.int32)
        self.clr_pa = jnp.asarray(np.stack([np.stack([a[1], a[2]]) for a, _ in pairs]), jnp.float32)
        self.clr_pb = jnp.asarray(np.stack([np.stack([b[1], b[2]]) for _, b in pairs]), jnp.float32)
        self.clr_r = jnp.asarray([a[3] + b[3] for a, b in pairs], jnp.float32)

    def _init_stand(self):
        """The standing pose: q0 at the origin, heading 0, the lowest sole point on the floor."""
        m = self.m
        d = mujoco.MjData(m)
        q = np.zeros(m.nq)
        q[3] = 1.0
        q[7:] = self._q0_np
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        low = np.inf
        for k, b in enumerate(np.asarray(self.foot_ids)):
            R = d.xmat[b].reshape(3, 3)
            z = d.xpos[b][2] + (np.asarray(self.sole_pts[k]) @ R.T)[:, 2] - np.asarray(self.sole_r[k])
            low = min(low, float(z.min()))
        q[2] = -low
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        self.q_stand = jnp.asarray(q, jnp.float32)
        self.z_stand = float(q[2])
        self.foot_z0 = float(d.xpos[int(self.foot_ids[0])][2])

    def tables(self):
        return {k: getattr(self, k) for k in self.TABLES}

    def bind(self, tables):
        e = copy.copy(self)
        e.__dict__.update(tables)
        return e

    # ---------------------------------------------------------------- DR / commands
    def model_for(self, xi):
        pf = self.mx.pair_friction.at[self.foot_pairs, :2].set(xi.friction)
        ipos = self.mx.body_ipos.at[self.torso_id].add(xi.com)
        return self.mx.replace(pair_friction=pf, body_ipos=ipos)

    def sample_cmd(self, key):
        c = self.cfg.commands
        k1, k2, k3, k4 = jax.random.split(key, 4)
        u = jax.random.uniform(k1)
        full = jnp.asarray([c.vx, c.vy, c.wz], jnp.float32)
        fine = jnp.asarray(c.fine, jnp.float32)
        slow = u < c.p_zero + c.p_fine
        lo = jnp.where(slow, -fine, full[:, 0])
        hi = jnp.where(slow, fine, full[:, 1])
        cmd = jax.random.uniform(k2, (3,), minval=lo, maxval=hi)
        cmd = jnp.where(jax.random.uniform(k3, (3,)) < c.p_axis_zero, 0.0, cmd)
        if c.p_tiny > 0:
            ka, kb, kc = jax.random.split(k4, 3)
            axis = jax.random.randint(ka, (), 0, 3)
            mag = jnp.where(axis == 2, jax.random.uniform(kb, (), minval=0.05, maxval=0.2),
                            jax.random.uniform(kb, (), minval=0.03, maxval=0.1))
            sgn = jnp.where(jax.random.uniform(kc) < 0.5, -1.0, 1.0)
            cmd = jnp.where(u > 1.0 - c.p_tiny, jnp.zeros(3).at[axis].set(sgn * mag), cmd)
        return jnp.where(u < c.p_zero, 0.0, cmd)

    def sample_mult(self, key):
        c = self.cfg.commands
        if c.p_gait_default >= 1.0:
            return jnp.ones(3)
        k0, k1 = jax.random.split(key)
        g = jnp.asarray(c.gait_mult, jnp.float32).reshape(3, 2)
        mult = jnp.exp(jax.random.uniform(k1, (3,), minval=jnp.log(g[:, 0]), maxval=jnp.log(g[:, 1])))
        return jnp.where(jax.random.uniform(k0) < c.p_gait_default, 1.0, mult)

    def hold_steps(self, key):
        lo, hi = self.cfg.commands.hold_steps
        return jax.random.randint(key, (), lo, hi).astype(jnp.float32)

    # ---------------------------------------------------------------- observations
    def proprio(self, dx, xi, prev_a):
        return jnp.concatenate([dx.qpos[7:] - self.q0 + xi.enc_bias, dx.qvel[6:] * SCALE["joint_vel"],
                                dx.qvel[3:6] * SCALE["ang_vel"], gravity_b(dx.qpos[3:7]), prev_a])

    def _noise(self, key):
        N = g1dr.OBS_NOISE
        lim = jnp.concatenate([jnp.full(self.nu, N["joint_pos"]), jnp.full(self.nu, N["joint_vel"] * SCALE["joint_vel"]),
                               jnp.full(3, N["ang_vel"] * SCALE["ang_vel"]), jnp.full(3, N["gravity"]),
                               jnp.zeros(self.nu)])
        return jax.random.uniform(key, (PROPRIO_DIM,), minval=-1.0, maxval=1.0) * lim

    def walking(self, xi):
        return jnp.sum(jnp.abs(xi.cmd)) > 1e-6

    def goal(self, state):
        xi = state.xi
        on = self.walking(xi).astype(jnp.float32)
        ang = 2 * jnp.pi * xi.phase
        cad, lift, dbl = gait.targets(xi.cmd, xi.mult)
        (c0, s0), (c1, s1), (c2, s2) = gait.NORM
        return jnp.concatenate([xi.cmd * CMD_SCALE, on * jnp.stack([jnp.sin(ang), jnp.cos(ang)]),
                                on * jnp.stack([(cad - c0) / s0, (lift - c1) / s1, (dbl - c2) / s2])])

    def policy_obs(self, state, key):
        return state.hist.reshape(-1), self.goal(state)

    def dr_context(self, xi):
        return jnp.concatenate([((xi.friction - 0.75) / 0.45)[None], xi.enc_bias / 0.01, xi.com / 0.05,
                                (xi.kp - 1.0) / 0.2, xi.delay[None]], -1)

    def critic_obs(self, state):
        dx, xi = state.dx, state.xi
        qy_inv = mjm.quat_inv(yaw_quat(dx.qpos[3:7]))
        root = jnp.concatenate([dx.qpos[2:3] - self.z_stand, mjm.rotate(dx.qvel[:3], qy_inv)])
        return jnp.concatenate([self.proprio(dx, xi, state.prev_a), self.goal(state), root, self.dr_context(xi),
                                xi.vavg])

    # ---------------------------------------------------------------- reset / step
    def reset(self, key, index):
        """A standing start; the command of the case `index` in evaluation, else a sampled one."""
        cfg = self.cfg
        kq, kv, kj, kx, kn, ks, kc, kt, kg, kp = jax.random.split(key, 10)
        qpos, qvel = self.q_stand, jnp.zeros(self.m.nv)
        if cfg.dr.reset_noise == "on":
            R = g1dr.RESET_NOISE
            u = lambda k, lim: jax.random.uniform(k, (len(lim),), minval=-jnp.asarray(lim), maxval=jnp.asarray(lim))  # noqa: E731
            k1, k2 = jax.random.split(kq)
            qpos = qpos.at[:3].add(u(k1, R["root_pos"]))
            rpy = u(k2, R["root_rpy"])
            dq = mjm.axis_angle_to_quat(rpy / (jnp.linalg.norm(rpy) + 1e-9), jnp.linalg.norm(rpy))
            qpos = qpos.at[3:7].set(mjm.quat_mul(dq, qpos[3:7]))
            qvel = qvel.at[:6].add(u(kv, R["root_vel"]))
            qpos = qpos.at[7:].set(jnp.clip(qpos[7:] + u(kj, [R["joint_pos"]] * self.nu), self.soft_lo, self.soft_hi))
        ep = g1dr.sample_episode(kx, cfg.dr, self.nu)
        if self.fixed:
            cmd, mult, hold = self.eval_cmd[index], jnp.ones(3), jnp.float32(1e9)
        else:
            cmd, mult, hold = self.sample_cmd(kc), self.sample_mult(kg), self.hold_steps(kt)
        push_t = g1dr.sample_push_interval(kp, cfg.dr.push_steps)
        xi = Xi(ep.friction, ep.enc_bias, ep.com, ep.kp, ep.delay, cmd, mult, jnp.float32(0.0), jnp.float32(0.0),
                jnp.stack([hold, push_t]), jnp.broadcast_to(qpos[:2], (NH, 2)), jnp.float32(0.0), jnp.zeros(2))
        dx = self.d0.replace(qpos=qpos, qvel=qvel, qacc_warmstart=jnp.zeros_like(self.d0.qacc))
        dx = self._post(self.model_for(xi), dx)
        p0 = self.proprio(dx, xi, jnp.zeros(self.nu))
        if cfg.dr.obs_noise == "on":
            p0 = p0 + self._noise(kn)
        return State(dx, jnp.asarray(index, jnp.int32), jnp.int32(0), jnp.tile(p0, (HIST, 1)), jnp.zeros(self.nu), xi,
                     ks)

    def _post(self, mx, dx):
        dx = mjx.kinematics(mx, dx)
        dx = smooth.com_pos(mx, dx)
        return smooth.com_vel(mx, dx)

    def ctrl_of(self, action):
        return jnp.clip(self.q0 + self.action_scale * action, self.ctrl_lo, self.ctrl_hi)

    def applied(self, state, action):
        """The action the actuators receive: the previous one in delayed episodes."""
        return jnp.where(state.xi.delay > 0, state.prev_a, action)

    def ctrl_state(self, state, action):
        """Joint setpoints: q + k (u - q), u the setpoint of the applied action, k the stiffness scale."""
        q = state.dx.qpos[7:]
        u = self.ctrl_of(self.applied(state, action))
        return jnp.clip(q + state.xi.kp * (u - q), self.ctrl_lo, self.ctrl_hi)

    def batch_step(self, state, action):
        phys = self.physics[state.index.shape[0]]
        out = phys.step(state.dx.qpos, state.dx.qvel, state.dx.qacc_warmstart, jax.vmap(self.ctrl_state)(state, action),
                        state.xi.friction, state.xi.com)
        if len(out) == 8:
            _, v, w, qn, xp, xq, cv, sc = out
            return jax.vmap(self.finish_physics_kin)(state, action, qn, v, w, xp, xq, cv, sc)
        q, v, w = out
        return jax.vmap(self.finish_physics)(state, action, q, v, w)

    def step(self, state, action):
        raise NotImplementedError("the joystick task steps whole batches (batch_step)")

    def finish_physics(self, state, action, qpos, qvel, warm):
        dx = state.dx.replace(qpos=qpos, qvel=qvel, qacc_warmstart=warm)
        return self._finish(state, action, self._post(self.model_for(state.xi), dx))

    def finish_physics_kin(self, state, action, qpos_n, qvel, warm, xpos, xquat, cvel, subtree_com):
        dx = state.dx.replace(qpos=qpos_n, qvel=qvel, qacc_warmstart=warm, xpos=xpos, xquat=xquat, cvel=cvel,
                              subtree_com=subtree_com)
        return self._finish(state, action, dx)

    def _push(self, dx, xi, key):
        """A push when its timer runs out: base velocity change (world xy) and yaw-rate change, applied to qvel and as
        the same rigid increment to every body's cvel (all bodies hang off the floating base)."""
        dr = self.cfg.dr
        k1, k2 = jax.random.split(key)
        t = xi.timers[1] - 1.0
        fire = (t <= 0).astype(jnp.float32)
        p = g1dr.sample_push(k1, dr.push_vel, dr.push_yaw) * fire
        dv = jnp.array([p[0], p[1], 0.0])
        dw = jnp.array([0.0, 0.0, p[2]])
        qvel = dx.qvel.at[:3].add(dv).at[3:6].add(mjm.rotate(dw, mjm.quat_inv(dx.qpos[3:7])))
        r = dx.subtree_com[self.root_com_id] - dx.qpos[:3]
        cvel = dx.cvel.at[1:].add(jnp.concatenate([dw, dv + jnp.cross(dw, r)])[None])  # every body but the world
        t = jnp.where(fire > 0, g1dr.sample_push_interval(k2, dr.push_steps), t)
        return dx.replace(qvel=qvel, cvel=cvel), xi._replace(timers=xi.timers.at[1].set(t))

    def _finish(self, state, action, dx):
        cfg = self.cfg
        key, kn, kp, kc, kt, kg = jax.random.split(state.key, 6)
        xi = state.xi
        p = self.proprio(dx, xi, action)
        if cfg.dr.obs_noise == "on":
            p = p + self._noise(kn)
        hist = jnp.concatenate([state.hist[1:], p[None]], 0)
        if cfg.dr.push == "on":
            dx, xi = self._push(dx, xi, kp)
        if not self.fixed:
            t0 = xi.timers[0] - 1.0
            resample = t0 <= 0
            cmd = jnp.where(resample, self.sample_cmd(kc), xi.cmd)
            mult = jnp.where(resample, self.sample_mult(kg), xi.mult)
            t0 = jnp.where(resample, self.hold_steps(kt), t0)
            xi = xi._replace(timers=xi.timers.at[0].set(t0))
        else:
            cmd, mult = xi.cmd, xi.mult
        changed = jnp.any(jnp.abs(cmd - xi.cmd) > 1e-6)
        T, _ = gait.schedule(cmd, mult)
        walk = jnp.sum(jnp.abs(cmd)) > 1e-6
        phase = jnp.where(walk, jnp.mod(xi.phase + DT / T, 1.0), 0.0)
        pxy = dx.qpos[:2]
        ph = jnp.roll(xi.phist, 1, 0).at[0].set(pxy)
        cnt = jnp.minimum(xi.pcnt + 1.0, NH - 1.0)
        k = jnp.minimum(jnp.clip(jnp.round(T / DT), 1.0, NH - 1.0), cnt)
        dp = (pxy - ph[k.astype(jnp.int32)]) / (jnp.maximum(k, 1.0) * DT)
        yaw = _yaw(dx.qpos[3:7])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        v_d = jnp.stack([c * dp[0] + s * dp[1], -s * dp[0] + c * dp[1]])
        v_h = mjm.rotate(dx.qvel[:3], mjm.quat_inv(yaw_quat(dx.qpos[3:7])))[:2]
        xi = xi._replace(cmd=cmd, mult=mult, phase=phase, since=jnp.where(changed, 0.0, xi.since + 1.0), phist=ph,
                         pcnt=cnt, vavg=jnp.where(k > 0, v_d, v_h))
        return State(dx, state.index, state.ep + 1, hist, action, xi, key)

    # ---------------------------------------------------------------- reward / termination
    def _body_lin(self, dx, ids):
        ang = dx.cvel[ids, :3]
        return dx.cvel[ids, 3:] - jnp.cross(dx.xpos[ids] - dx.subtree_com[self.root_com_id], ang)

    def sole_low(self, dx):
        """(2,) height of the lowest sole-capsule point of each foot above the floor."""
        ids = self.foot_ids
        pts = jax.vmap(lambda b, p: dx.xpos[b] + jax.vmap(mjm.rotate, (0, None))(p, dx.xquat[b]))(ids, self.sole_pts)
        return jnp.min(pts[..., 2] - self.sole_r, axis=1)

    def arm_body_distance(self, dx):
        """Surface distance of every arm-capsule / body-capsule pair (negative when they overlap)."""
        def world(b, p):
            return dx.xpos[b] + jax.vmap(mjm.rotate, (0, None))(p, dx.xquat[b])
        pa = jax.vmap(world)(self.clr_ab[:, 0], self.clr_pa)
        pb = jax.vmap(world)(self.clr_ab[:, 1], self.clr_pb)

        def seg(p1, q1, p2, q2):  # closest points of two segments (Ericson, Real-Time Collision Detection 5.1.9)
            d1, d2, r = q1 - p1, q2 - p2, p1 - p2
            a, e, f = d1 @ d1 + 1e-9, d2 @ d2 + 1e-9, d2 @ r
            c, b = d1 @ r, d1 @ d2
            s = jnp.clip((b * f - c * e) / jnp.maximum(a * e - b * b, 1e-6 * a * e), 0.0, 1.0)
            t = (b * s + f) / e
            s = jnp.where(t < 0, jnp.clip(-c / a, 0.0, 1.0), jnp.where(t > 1, jnp.clip((b - c) / a, 0.0, 1.0), s))
            t = jnp.clip(t, 0.0, 1.0)
            s = jnp.where(e < 1e-8, jnp.clip(-c / a, 0.0, 1.0), s)
            v = p1 + d1 * s - p2 - d2 * t
            return jnp.sqrt(v @ v + 1e-10)
        return jax.vmap(seg)(pa[:, 0], pa[:, 1], pb[:, 0], pb[:, 1]) - self.clr_r

    def steady(self, xi):
        """Walking with the command held for >= steady_strides stride periods."""
        T, _ = gait.schedule(xi.cmd, xi.mult)
        return self.walking(xi) & (xi.since * DT >= self.cfg.terms.steady_strides * T)

    def mirror_weight(self, state):
        """Rows of the mirror loss: steady walking (velocity held for at least one stride period)."""
        T, _ = gait.schedule(state.xi.cmd, state.xi.mult)
        return (self.walking(state.xi) & (state.xi.since * DT >= T)).astype(jnp.float32)

    def mirror(self):
        return Mirror(self.perm, self.sign, self.nu)

    def term_values(self, prev, state, action):
        """{term: unweighted value} of every term with a nonzero weight (python-level selection)."""
        w, P = self.weights, self.cfg.terms
        on = {k for k, v in w.items() if v != 0.0}
        dx, xi = state.dx, state.xi
        q = dx.qpos[3:7]
        qy = yaw_quat(q)
        qyi = mjm.quat_inv(qy)
        cmd = xi.cmd
        still = 1.0 - self.walking(xi).astype(jnp.float32)
        v_h = mjm.rotate(dx.qvel[:3], qyi)
        w_z = mjm.rotate(dx.qvel[3:6], q)[2]
        e_v = jnp.sum((cmd[:2] - v_h[:2]) ** 2)
        e_w = (cmd[2] - w_z) ** 2
        vn, wn = jnp.linalg.norm(cmd[:2]), jnp.abs(cmd[2])
        cad, lift, dbl = gait.targets(cmd, xi.mult)
        _, beta = gait.schedule(cmd, xi.mult)
        st = gait.stance(xi.phase, beta)
        fz = dx.xpos[self.foot_ids, 2] - self.foot_z0
        flin = self._body_lin(dx, self.foot_ids)
        fv = jnp.sum(flin[:, :2] ** 2, -1)
        contact = jax.nn.sigmoid((P.swing_low - self.sole_low(dx)) / 0.003)
        jq = dx.qpos[7:] - self.q0
        t = {}
        if "v_lin" in on:
            t["v_lin"] = jnp.exp(-e_v / 0.25 ** 2)
        if "v_lin_fine" in on:
            sv = jnp.minimum(0.03 + 0.25 * vn, 0.08)
            e_f = jnp.where(self.steady(xi), jnp.sum((cmd[:2] - xi.vavg) ** 2), e_v)
            t["v_lin_fine"] = jnp.exp(-e_f / sv ** 2)
        if "v_yaw" in on:
            t["v_yaw"] = jnp.exp(-e_w / 0.3 ** 2)
        if "v_yaw_fine" in on:
            t["v_yaw_fine"] = jnp.exp(-e_w / jnp.minimum(0.05 + 0.25 * wn, 0.1) ** 2)
        if "v_upright" in on:
            g = gravity_b(dx.xquat[self.torso_id])
            t["v_upright"] = jnp.exp(-jnp.sum(g[:2] ** 2) / 0.15 ** 2)
        if "v_height" in on:
            t["v_height"] = jnp.exp(-(dx.qpos[2] - self.z_stand) ** 2 / 0.08 ** 2)
        if "v_pose_upper" in on:
            up = ~self.leg
            e_up = jnp.sum(jnp.where(up, jq ** 2, 0.0)) / jnp.sum(up)
            t["v_pose_upper"] = jnp.exp(-e_up / 0.25 ** 2) * (still if P.pose_upper_rows == "standing" else 1.0)
        if "v_pose_leg" in on:
            e_leg = jnp.sum(jnp.where(self.leg, jq ** 2, 0.0)) / jnp.sum(self.leg)
            t["v_pose_leg"] = jnp.exp(-e_leg / jnp.where(still > 0, 0.15, 0.5) ** 2)
        if "v_slip" in on:
            t["v_slip"] = jnp.sum(contact * fv)
        if "v_clear" in on:
            mag = jnp.clip(vn / 0.3 + wn / 0.6, 0.0, 1.0)
            t["v_clear"] = (1 - still) * mag * jnp.sum(jnp.maximum(lift - fz, 0.0) ** 2 * jnp.sqrt(fv + 1e-6))
        if "v_flight" in on:
            t["v_flight"] = jnp.prod(1.0 - contact)
        if "v_impact" in on:
            near = jax.nn.sigmoid((0.04 - fz) / 0.01)
            t["v_impact"] = jnp.sum(near * jnp.maximum(-flin[:, 2], 0.0) ** 2)
        if "v_gait" in on:
            t["v_gait"] = (1 - still) * jnp.mean(st * contact + (1 - st) * (1 - contact))
        if "v_swing_h" in on:
            h = lift * jnp.sin(jnp.pi * gait.swing_progress(xi.phase, beta))
            t["v_swing_h"] = (1 - still) * jnp.mean((1 - st) * jnp.exp(-(fz - h) ** 2 / 0.02 ** 2))
        if "v_sep" in on:
            fp = dx.xpos[self.foot_ids]
            d_lr = mjm.rotate(fp[0] - fp[1], qyi)
            t["v_sep"] = jnp.maximum(P.sep_min - d_lr[1], 0.0) ** 2
        if "v_arm_body" in on:
            m_ = P.arm_body_margin
            t["v_arm_body"] = jnp.sum(jnp.clip((m_ - self.arm_body_distance(dx)) / m_, 0.0, 2.0) ** 2)
        if "v_arm_env" in on:
            sgn = jnp.asarray([1.0, -1.0])
            y_h = sgn * jax.vmap(lambda p_: mjm.rotate(p_ - dx.xpos[self.pelvis_id], qyi)[1])(dx.xpos[self.hand_ids])
            t["v_arm_env"] = jnp.sum((jnp.maximum(y_h - P.arm_env_ymax, 0.0) / P.arm_env_scale) ** 2)
        if "v_arm_latcm" in on:
            ids = jnp.concatenate([self.hand_ids, jnp.asarray([self.pelvis_id])])
            lv = self._body_lin(dx, ids)
            vy = jax.vmap(lambda v: mjm.rotate(v - lv[2], qyi)[1])(lv[:2])
            t["v_arm_latcm"] = (1 - still) * (0.5 * (vy[0] + vy[1])) ** 2
        qj, vj, ix = dx.qpos[7:], dx.qvel[6:], self.ix
        d_sh = qj[ix["left_shoulder_pitch_joint"]] - qj[ix["right_shoulder_pitch_joint"]]
        if "v_arm_swing" in on:
            d_t = jax.lax.stop_gradient(-P.arm_swing_gain * (qj[ix["left_hip_pitch_joint"]] - qj[ix["right_hip_pitch_joint"]]))
            t["v_arm_swing"] = (1 - still) * (1.0 - jnp.exp(-((d_sh - d_t) / P.arm_swing_sigma) ** 2))
        if "v_arm_elbow" in on:
            e0, k_e, c_e, sd, sm = P.arm_elbow
            d_e = qj[ix["left_elbow_joint"]] - qj[ix["right_elbow_joint"]]
            d_et = jax.lax.stop_gradient(k_e * d_sh + c_e * (vj[ix["left_shoulder_pitch_joint"]]
                                                             - vj[ix["right_shoulder_pitch_joint"]]))
            e_cm = 0.5 * (qj[ix["left_elbow_joint"]] + qj[ix["right_elbow_joint"]])
            t["v_arm_elbow"] = (1 - still) * 0.5 * ((1.0 - jnp.exp(-((d_e - d_et) / sd) ** 2))
                                                    + (1.0 - jnp.exp(-((e_cm - e0) / sm) ** 2)))
        if "v_arm_pose" in on:
            e_p = jnp.mean((qj[self.arm_pose_ix] - self.arm_pose_ref) ** 2)
            t["v_arm_pose"] = (1 - still) * (1.0 - jnp.exp(-e_p / P.arm_pose_sigma ** 2))
        for k_ in ARM_TERMS:
            if k_ in t:
                t[k_] = t[k_] * self.arm_ramp
        if "sat" in on:
            u = self.ctrl_state(state, action)
            tau = self.kp_j * (u - qj) - self.kd_j * vj
            t["sat"] = jnp.sum(jnp.maximum(jnp.abs(tau) / self.effort_j - P.sat_frac, 0.0) ** 2)
        if "action_rate" in on:
            t["action_rate"] = jnp.sum((action - prev.prev_a) ** 2)
        if "joint_limit" in on:
            t["joint_limit"] = jnp.sum(jnp.maximum(qj - self.soft_hi, 0.0) + jnp.maximum(self.soft_lo - qj, 0.0))
        return t

    def reward(self, prev, state, action):
        """(total, terms) for reaching `state` from `prev` with `action`: dt x weight x value per term."""
        vals = self.term_values(prev, state, action)
        terms = {k: DT * self.weights[k] * v for k, v in vals.items()}
        return sum(terms.values()), terms

    def tilt(self, q):
        return jnp.abs(gravity_b(q)[2] + 1.0)

    def terminated(self, state):
        q = state.dx.qpos
        bad = ~jnp.all(jnp.isfinite(q)) | ~jnp.all(jnp.isfinite(state.dx.qvel))
        if self.cfg.qvel_limit > 0:
            bad = bad | jnp.any(jnp.abs(state.dx.qvel) > self.cfg.qvel_limit)
        return (jnp.abs(q[2] - self.z_stand) > self.cfg.term_height) | (self.tilt(q[3:7]) > self.cfg.term_tilt) | bad

    def truncated(self, state):
        return jnp.zeros((), bool)

    def hazard_features(self, state):
        """[term_height - dz, d dz/dt, term_tilt - dtilt, d dtilt/dt]."""
        dx = state.dx
        ez = dx.qpos[2] - self.z_stand
        g = gravity_b(dx.qpos[3:7])
        et = g[2] + 1.0
        gdot = jnp.cross(g, dx.qvel[3:6])[2]
        return jnp.stack([self.cfg.term_height - jnp.abs(ez), jnp.sign(ez) * dx.qvel[2],
                          self.cfg.term_tilt - jnp.abs(et), jnp.sign(et) * gdot])

    @staticmethod
    def compact(state):
        dx = state.dx
        return dict(qpos=dx.qpos, qvel=dx.qvel, qacc_warmstart=dx.qacc_warmstart, index=state.index, ep=state.ep,
                    hist=state.hist, prev_a=state.prev_a, xi=state.xi, key=state.key)

    def restore(self, c):
        dx = self.d0.replace(qpos=c["qpos"], qvel=c["qvel"], qacc_warmstart=c["qacc_warmstart"])
        dx = self._post(self.model_for(c["xi"]), dx)
        return State(dx, c["index"], c["ep"], c["hist"], c["prev_a"], c["xi"], c["key"])

    # ---------------------------------------------------------------- WM mode (batched over envs)
    @property
    def wm_ctx_dim(self):
        return self.xi_dim

    def wm_layout(self):
        return self.m, 0, DT

    def wm_vec(self, state):
        return jnp.concatenate([state.dx.qpos, state.dx.qvel], -1)

    def wm_ctx(self, state):
        return jax.vmap(self.dr_context)(state.xi)

    def wm_mirror(self):
        return self.perm, self.sign

    def wm_mirror_ctx(self, ctx):
        perm, sign = jnp.asarray(self.perm), jnp.asarray(self.sign)
        nu = self.nu
        com = ctx[..., 1 + nu:4 + nu] * jnp.asarray(POLAR)
        return jnp.concatenate([ctx[..., :1], ctx[..., 1:1 + nu][..., perm] * sign, com,
                                ctx[..., 4 + nu:4 + 2 * nu][..., perm], ctx[..., 4 + 2 * nu:]], -1)

    def wm_action(self, state, action):
        """The model's action input: the action the actuators receive."""
        return jnp.where(state.xi.delay[:, None] > 0, state.prev_a, action)

    def wm_next(self, state, x, action):
        nq = self.m.nq
        return jax.vmap(self.finish_physics)(state, action, x[:, :nq], x[:, nq:], state.dx.qacc_warmstart)

    def wm_replace(self, s2, x):
        sg = jax.lax.stop_gradient
        nq = self.m.nq

        def one(s, q, v):
            dx_new = self._post(self.model_for(s.xi), s.dx.replace(qpos=q, qvel=v))
            dx = jax.tree_util.tree_map(
                lambda a, b: sg(a) + b - sg(b) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a, s.dx, dx_new)
            p_new = self.proprio(dx_new, s.xi, s.prev_a)
            hist = s.hist.at[-1].set(sg(s.hist[-1]) + p_new - sg(p_new))
            return s._replace(dx=dx, hist=hist)
        return jax.vmap(one)(s2, x[:, :nq], x[:, nq:])

    def survival(self, state, tau=(0.02, 0.04)):
        tz, tt = tau

        def one(s):
            dz = jnp.abs(s.dx.qpos[2] - self.z_stand)
            dg = self.tilt(s.dx.qpos[3:7])
            h, t = self.cfg.term_height, self.cfg.term_tilt
            sz = jax.nn.sigmoid((h - dz) / tz) / jax.nn.sigmoid(h / tz)
            st = jax.nn.sigmoid((t - dg) / tt) / jax.nn.sigmoid(t / tt)
            return jnp.minimum(sz, 1.0) * jnp.minimum(st, 1.0)
        return jax.vmap(one)(state)
