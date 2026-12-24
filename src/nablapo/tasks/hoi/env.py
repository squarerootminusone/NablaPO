"""The HOI environment (a TaskEnv): the G1 and one free box along a reference clip of robot and object motion.

- physics: the G1 + box scene (scene.py) on NablaEngine's forest engine with its contact output, stepped by the task
  for the whole batch (batch_step); kinematics in float32 from nablaengine.envs.kin on the source model
- actions: joint setpoints around the default pose, or with residual actions around the next reference frame; PD
  control at 50 Hz with 4 physics substeps (the tracking family's gains and setpoint range)
- contact features (contact_features): per pair of a robot geom (task.contact.geoms) and a source (the object, the
  floor): signed distance, normal, the normal force of the last step and the in-contact indicator (exact; with
  task.contact.backward_surrogate, a registered analytic surrogate supplies its gradient); observations, reward and
  termination read them
- policy input: a 10-frame proprioception history, the actor blocks of the current step (task.obs.actor) and the goal
  blocks (task.obs.goal); privileged critic input: the clean proprioception, every goal and actor block and the critic
  blocks
- reward: the tracking family's tracking terms, contact matching and object tracking; registered reward hooks
- termination: robot fall, object position and tilt errors (per clip), optional contact absence, non-finite physics;
  truncation at the clip end
- object geometry: per-world runtime arrays (ObjectSpec) in the state, set by the start sampler

Per-env functions take one environment (the core vectorises them) and run the batched helpers on a batch of one;
batch_step and the WM hooks act on whole batches.
"""

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from ...config.schema import check_required
from ..api import ObsLayout, Segment
from ..g1 import model as g1
from ..tracking.env import BODIES, NOISE, SCALE, STD
from . import blocks as blocks_mod
from . import scene as scene_mod
from . import starts as starts_mod
from .geometry import ObjectSpec, ang_sq, object_spec, ori_angle, ori_reward_peak_linear, segment_box, \
    tilt_angle

ANCHOR = "torso_link"
DT = g1.DT
HIST = 10
PROPRIO_DIM = 93
TRACK = ("body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "root_pos", "root_ori")
G = mujoco.mjtGeom
sg = jax.lax.stop_gradient

_REWARD_HOOKS, _SURVIVAL, _BACKWARD = {}, {}, {}


def register_reward_hook(name, fn):
    """fn(env, prev, state, action, terms) -> terms, on batches; applied in the order of task.reward.hooks."""
    if name in _REWARD_HOOKS:
        raise ValueError(f"reward hook {name!r} is already registered")
    _REWARD_HOOKS[name] = fn


def register_survival_factor(name, fn):
    """fn(env, state, tau) -> (B,) in [0, 1], on batches; multiplied into TaskEnv.survival."""
    if name in _SURVIVAL:
        raise ValueError(f"survival factor {name!r} is already registered")
    _SURVIVAL[name] = fn


def register_backward_surrogate(name, fn):
    """fn(env, state, exact) -> smooth (B, P), on batches: an analytic function of the state whose derivative is taken
    as the derivative of the in-contact indicator `exact` of the contact features (task.contact.backward_surrogate).
    The forward values stay exact."""
    if name in _BACKWARD:
        raise ValueError(f"backward surrogate {name!r} is already registered")
    _BACKWARD[name] = fn


@jax.custom_jvp
def exact_forward(exact, smooth):
    """`exact` in the forward (bitwise), the derivative of `smooth` in the backward (and in forward mode)."""
    return exact


@exact_forward.defjvp
def _exact_forward_jvp(primals, tangents):
    exact, _ = primals
    return exact, tangents[1]


class HoiState(NamedTuple):
    qpos: jnp.ndarray      # (nq,) robot root, joints, object pose
    qvel: jnp.ndarray      # (nv,)
    warm: jnp.ndarray      # (nv,) the solver's warm start
    index: jnp.ndarray     # reference frame
    ep: jnp.ndarray        # steps since reset
    hist: jnp.ndarray      # (HIST, 93) proprioception, newest last
    prev_a: jnp.ndarray    # (nu,) previous action (as applied with task.obs_applied_action)
    obj: ObjectSpec        # the object's geometry
    force: jnp.ndarray     # (P,) normal force of each contact-feature pair in the step that produced the state (N)
    touch: jnp.ndarray     # (2,) bool: any robot-object, any object-floor contact in that step
    miss: jnp.ndarray      # () consecutive steps with a required contact missing
    bad: jnp.ndarray       # () bool: that step returned a non-finite state (the previous one kept; terminal)
    key: jnp.ndarray
    aux: dict              # kinematics-derived quantities (not in compact(): restore recomputes them)


def _one(f):
    """A batched helper on one environment."""
    def g(*xs):
        out = f(*jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], xs))
        return jax.tree_util.tree_map(lambda x: x[0], out)
    return g


def _per_clip(values, n):
    v = tuple(values)
    if len(v) == 1:
        return np.full(n, v[0], np.float32)
    if len(v) != n:
        raise ValueError(f"per-clip option with {len(v)} values for {n} clips")
    return np.asarray(v, np.float32)


from ...so3 import qconj as _qconj, qmul as _qmul, quat_to_rotvec as _quat_to_rotvec, rotvec_to_quat as _rotvec_to_quat


def grav_b(R):
    """Gravity direction in the frame of rotations R (B, 3, 3)."""
    return -R[:, 2, :]


class HoiEnv:
    FUT = 10
    OBJ_FUT = (0, 2, 4, 8, 16)
    LAB_FUT = (0, 2, 4, 8, 16)
    TABLES = ("ref_qpos", "ref_qvel", "ref_last", "rsi_qpos", "rb_pos", "rb_R", "rb_lin", "rb_ang", "ref_objR",
              "ref_Rp", "goal_feat", "labels", "w_pair", "obj_half", "obj_center", "obj_rot", "obj_face", "term_obj_pos",
              "term_obj_tilt", "clip_of")
    wm_state = "qpos_qvel"
    wm_ctx_dim = 0

    def __init__(self, lib, cfg, scene_xml):
        from nablaengine.envs import kin as kin_mod, ops as ops_mod
        check_required(cfg, "task.")
        self.cfg = cfg
        sc = scene_mod.build_scene(scene_xml, cfg)
        self.scene, self.m, self.mc = sc, sc.model, sc.mc
        self.scene_xml = scene_xml
        m, mc = self.m, self.mc
        self.nu = self.action_dim = m.nu
        self.qa, self.da = sc.box_qadr, sc.box_dadr
        assert (self.qa, self.da) == (7 + m.nu, 6 + m.nu), (self.qa, self.da)
        jq = np.array([int(m.jnt_qposadr[int(m.actuator_trnid[i, 0])]) for i in range(m.nu)])
        assert np.all(jq == 7 + np.arange(m.nu)), "actuators in joint qpos order"
        self.kp = np.array([m.actuator_gainprm[i, 0] for i in range(m.nu)])
        self.kd = -np.array([m.actuator_biasprm[i, 2] for i in range(m.nu)])
        self.effort = g1.effort_limits(m)
        self._q0_np = g1.default_pose(m)
        self.q0 = jnp.asarray(self._q0_np, jnp.float32)
        self.action_scale = jnp.asarray(0.25 * self.effort / self.kp, jnp.float32)
        self.action_origin = jnp.zeros(m.nu) if cfg.residual_action else self.q0
        self.ctrl_lo = jnp.asarray(m.actuator_ctrlrange[:, 0], jnp.float32)
        self.ctrl_hi = jnp.asarray(m.actuator_ctrlrange[:, 1], jnp.float32)
        jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        mid, half = jr.mean(1), 0.45 * (jr[:, 1] - jr[:, 0])
        self.soft_lo, self.soft_hi = jnp.asarray(mid - half, jnp.float32), jnp.asarray(mid + half, jnp.float32)
        self.dt = DT
        self.o = ops_mod.JaxOps()
        self.K = kin_mod.Kinematics(mc)
        bid = lambda n: mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.bids = np.asarray([bid(n) for n in BODIES])
        self.k_anc = BODIES.index(ANCHOR)
        self.pelvis, self.box_b = bid("pelvis"), bid(scene_mod.BOX_BODY)
        self._contact_setup()
        self.step_fn = self.jax_ffi = None
        self.cw = 3
        self.weights = {k: getattr(cfg.reward, k) for k in (*TRACK, "action_rate", "joint_limit", "contact",
                                                            "object_pos", "object_ori")}
        self.max_reward = DT * (sum(self.weights[k] for k in TRACK if self.weights[k] > 0)
                                + sum(max(self.weights[k], 0.0) for k in ("contact", "object_pos", "object_ori")))
        self.hazard_thresholds = (cfg.termination.height, cfg.termination.tilt)
        for h in cfg.reward.hooks:
            if h not in _REWARD_HOOKS:
                raise KeyError(f"unknown reward hook {h!r}; registered: {sorted(_REWARD_HOOKS)}")
        for h in cfg.termination.survival_factors:
            if h not in _SURVIVAL:
                raise KeyError(f"unknown survival factor {h!r}; registered: {sorted(_SURVIVAL)}")
        bs = cfg.contact.backward_surrogate
        if bs and bs not in _BACKWARD:
            raise KeyError(f"unknown backward surrogate {bs!r}; registered: {sorted(_BACKWARD)}")
        self.start_fn = starts_mod.get_start(cfg.start)
        self.set_library(lib)
        self._layout()

    # ---------------------------------------------------------------- set-up
    def _contact_setup(self):
        c, mc, m = self.cfg.contact, self.mc, self.m
        for s in c.sources:
            if s not in ("object", "floor"):
                raise ValueError(f"task.contact.sources: unknown source {s!r} (object, floor)")
        gid = lambda n: mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        self.cg = [gid(n) for n in c.geoms]
        for n, g in zip(c.geoms, self.cg):
            if g < 0 or int(mc.geom_type[g]) not in (G.mjGEOM_CAPSULE, G.mjGEOM_SPHERE):
                raise ValueError(f"task.contact.geoms: {n!r} is not a capsule or sphere geom of the G1")
        self.sources = tuple(c.sources)
        ng = len(self.cg)
        self.n_geoms, self.n_pairs = ng, ng * len(self.sources)
        self.radius = np.array([mc.geom_size[g, 0] for g in self.cg], np.float32)
        self.half_len = np.array([mc.geom_size[g, 1] if mc.geom_type[g] == G.mjGEOM_CAPSULE else 0.0
                                  for g in self.cg], np.float32)
        self.obj_geom = gid(scene_mod.BOX_GEOM)
        spec = object_spec(mc, scene_mod.BOX_GEOM)
        self.obj_half, self.obj_center, self.obj_rot = (jnp.asarray(x, jnp.float32) for x in spec[:3])
        self.obj_face = jnp.asarray(spec.face_class, jnp.int32)
        src = np.repeat(np.arange(len(self.sources)), ng)
        self.pair_src = src
        obj_s = self.sources.index("object") if "object" in self.sources else -1
        self.obj_pairs = np.nonzero(src == obj_s)[0] if obj_s >= 0 else np.zeros(0, int)
        geom_of = np.tile(np.arange(ng), len(self.sources))
        for opt_, names_ in (("required", c.required), ("force_geoms", c.force_geoms)):
            unknown = [n for n in names_ if n not in c.geoms]
            if unknown:
                raise ValueError(f"task.contact.{opt_}: {unknown} are not in task.contact.geoms")
        self.force_mask = jnp.asarray((src == obj_s) & np.isin(geom_of, [c.geoms.index(n) for n in c.force_geoms]))
        self.required = np.asarray([int(self.obj_pairs[c.geoms.index(n)]) for n in c.required],
                                   np.int32) if obj_s >= 0 else np.zeros(0, np.int32)
        # engine pairs -> contact-feature pair (robot geom with the object or the floor), -1 elsewhere
        cls = self.scene.pair_source()
        names = {n: k for k, n in enumerate(c.geoms)}
        feat = np.full(m.npair, -1, np.int32)
        for p in range(m.npair):
            g1n = m.geom(int(m.pair_geom1[p])).name
            if g1n in names:
                s = "object" if cls[p] == 1 else ("floor" if cls[p] == 3 else None)
                if s in self.sources:
                    feat[p] = self.sources.index(s) * ng + names[g1n]
        self.pair_feat = jnp.asarray(feat)
        self.pair_cls = jnp.asarray(cls)

    def set_library(self, lib):
        cfg = self.cfg
        self.lib_names = list(lib.names)
        self.ref_qpos = jnp.asarray(lib.qpos)
        self.ref_qvel = jnp.asarray(lib.qvel)
        self.ref_last = jnp.asarray(lib.last, jnp.int32)
        self.starts = np.asarray(lib.starts)
        self.lengths = np.asarray(lib.lengths)
        self.n_frames = int(len(lib.last))
        clip_of = np.zeros(self.n_frames, np.int32)
        for i, (s, L) in enumerate(zip(self.starts, self.lengths)):
            clip_of[s:s + L] = i
        self.clip_of = jnp.asarray(clip_of)
        nclip = len(self.starts)
        self.term_obj_pos = jnp.asarray(_per_clip(cfg.termination.object_pos, nclip))
        self.term_obj_tilt = jnp.asarray(np.radians(_per_clip(cfg.termination.object_tilt_deg, nclip)))
        self.succ_pos = _per_clip(cfg.success.object_pos, nclip)
        self.succ_ori = np.radians(_per_clip(cfg.success.object_ori_deg, nclip))
        obj = ObjectSpec(*(jnp.broadcast_to(x, (self.n_frames,) + x.shape)
                           for x in self.obj0))

        @jax.jit
        def ref_tables(q, v, obj):
            F = self.K.fk(self.o, q, v)
            pos, R, lin, ang = self._bodies(F)
            d, _ = self._distances(F, obj)
            return pos, R, lin, ang, F.xmat[:, self.box_b], F.xmat[:, self.pelvis], d

        out = jax.device_get(ref_tables(self.ref_qpos, self.ref_qvel, obj))
        self.rb_pos, self.rb_R, self.rb_lin, self.rb_ang, self.ref_objR, self.ref_Rp = (jnp.asarray(x) for x in out[:6])
        d_ref = np.asarray(out[6])
        lab = (d_ref < cfg.contact.label_dist).astype(np.float32)
        self.labels = jnp.asarray(lab)
        w = np.zeros(self.n_pairs, np.float32)
        w[self.required] = 1.0
        w[lab.any(0)] = 1.0
        self.w_pair = jnp.asarray(w)
        rq, rv = self.ref_qpos, self.ref_qvel
        Rp = self.ref_Rp
        yaw = jnp.arctan2(Rp[:, 1, 0], Rp[:, 0, 0])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        lin_h = jnp.stack([c * rv[:, 0] + s * rv[:, 1], -s * rv[:, 0] + c * rv[:, 1], rv[:, 2]], -1)
        self.goal_feat = jnp.concatenate([rq[:, 7:self.qa] - self.q0, rv[:, 6:self.da] * SCALE["joint_vel"],
                                          grav_b(Rp), rv[:, 3:6] * SCALE["ang_vel"], lin_h, rq[:, 2:3]], -1)
        self.rsi_qpos = self.ref_qpos
        ok = d_ref[:, self.obj_pairs].min(1) >= cfg.contact.reset_min_dist if len(self.obj_pairs) else \
            np.ones(self.n_frames, bool)
        end = np.zeros(self.n_frames, bool)
        for st, L in zip(self.starts, self.lengths):
            end[st + L - 2:st + L] = True
        self.valid = ok & ~end
        self._d_ref_min = d_ref[:, self.obj_pairs].min(1) if len(self.obj_pairs) else np.full(self.n_frames, np.inf)
        self._end = end
        self.start_stats = {"clear": int(self.valid.sum())}
        if not self.valid.any():
            raise ValueError("hoi: no start frame (every frame has a robot geom near the object)")
        self.pool_share = [float(np.mean(ok[st:st + L - 2])) for st, L in zip(self.starts, self.lengths)]

    def _layout(self):
        cfg, nu = self.cfg, self.nu
        self.actor_blocks = [(n, blocks_mod.get_block(n)) for n in cfg.obs.actor]
        self.goal_blocks = [(n, blocks_mod.get_block(n)) for n in cfg.obs.goal]
        self.critic_blocks = [(n, blocks_mod.get_block(n)) for n in cfg.obs.critic]
        seg = lambda bl: tuple(Segment(n, int(b.dim(self)), help=b.help) for n, b in bl)  # noqa: E731
        proprio = (Segment("joint_pos", nu, 1.0, NOISE["joint_pos"], "joint angles - default pose (rad)"),
                   Segment("joint_vel", nu, SCALE["joint_vel"], NOISE["joint_vel"], "joint velocities (rad/s)"),
                   Segment("ang_vel", 3, SCALE["ang_vel"], NOISE["ang_vel"], "pelvis angular velocity, body frame"),
                   Segment("gravity", 3, 1.0, NOISE["gravity"], "gravity direction in the pelvis frame"),
                   Segment("prev_action", nu, 1.0, 0.0, "previous action"))
        goal = seg(self.goal_blocks)
        cur = seg(self.actor_blocks)
        critic = (Segment("proprio", PROPRIO_DIM),) + goal + cur + seg(self.critic_blocks)
        self.obs = ObsLayout(proprio, HIST, goal, 0, critic, current=cur)
        self.noise_lim = jnp.concatenate([jnp.full(nu, NOISE["joint_pos"]),
                                          jnp.full(nu, NOISE["joint_vel"] * SCALE["joint_vel"]),
                                          jnp.full(3, NOISE["ang_vel"] * SCALE["ang_vel"]), jnp.full(3, NOISE["gravity"]),
                                          jnp.zeros(nu)])

    def attach_physics(self):
        """NablaEngine for the scene: the step with its contact output (exact backward unless the surrogates are set)."""
        from nablaengine import jax_ffi
        cfg = self.cfg
        sur = cfg.engine_cone_mu > 0 or cfg.engine_impulse_clip > 0
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        info = jax_ffi.init(model=self.m, foot_pairs=[], **({"contact_surrogate": True} if sur else {}))
        self.cw = int(info["com_words"])
        self._sur = dict(cone_mu=cfg.engine_cone_mu, impulse_clip=cfg.engine_impulse_clip or None) if sur else {}
        self.jax_ffi = jax_ffi
        self.step_fn = self.make_step_fn(cfg.solver_iterations)
        return {"backend": "engine", **{k: info.get(k) for k in ("version", "commit", "engine", "key", "arch",
                                                                  "maxcon", "built")}}

    def contact_start_frames(self):
        """Add the start frames of task.contact_starts (after attach_physics): frames whose reference pairs penetrate
        the object by at most tol and that pass the settle check (HoiContactStarts)."""
        cs = self.cfg.contact_starts
        cand = (self._d_ref_min >= -cs.tol) & ~self._end & ~self.valid
        idx = np.nonzero(cand)[0]
        stats = {"clear": int(self.valid.sum()), "candidates": int(len(idx))}
        if len(idx):
            cfg, qa, da = self.cfg, self.qa, self.da
            step1 = self.jax_ffi.make_step(iterations=cfg.solver_iterations, substeps=1, clamp_kv=cfg.engine_clamp_kv,
                                           normal=cfg.engine_normal, contacts=True, **self._sur)

            @jax.jit
            def settle(f):
                q0, v0 = self.ref_qpos[f], self.ref_qvel[f]
                ctrl = jax.vmap(self.ctrl_of)(jnp.zeros((len(f), self.nu)), f)
                q, v, w = q0, v0, jnp.zeros_like(v0)
                one, com = jnp.ones((len(f),)), jnp.zeros((len(f), self.cw))
                con = None
                for _ in range(cs.settle_substeps):
                    q, v, w, con = step1(q, v, w, ctrl, one, com)
                    q = q.at[:, qa:].set(q0[:, qa:])
                    v = v.at[:, da:].set(v0[:, da:])
                ct = self.jax_ffi.contact_table(con)
                rob = ct["valid"] & (self.pair_cls[jnp.maximum(ct["pair"], 0)] == 1)
                pen = jnp.max(jnp.where(rob, -ct["dist"], 0.0), -1)
                dv = jnp.max(jnp.abs(v[:, :da] - v0[:, :da]), -1)
                fin = jnp.all(jnp.isfinite(q), -1) & jnp.all(jnp.isfinite(v), -1)
                return pen, dv, fin

            pen, dv, fin = (np.asarray(x) for x in jax.device_get(settle(jnp.asarray(idx, jnp.int32))))
            ok = fin & (pen <= cs.max_penetration) & (dv <= cs.max_speed)
            self.valid = self.valid.copy()
            self.valid[idx[ok]] = True
            stats.update(settled=int(ok.sum()), penetration_p50_p90_max=np.percentile(pen, [50, 90, 100]).round(4)
                         .tolist(), speed_p50_p90_max=np.percentile(dv, [50, 90, 100]).round(3).tolist())
        stats["valid"] = int(self.valid.sum())
        self.start_stats = stats
        self.pool_share = [float(np.mean(self.valid[st:st + L - 2])) for st, L in zip(self.starts, self.lengths)]
        return stats

    def make_step_fn(self, iterations):
        """The engine step with `iterations` Newton iterations per substep (after attach_physics)."""
        cfg = self.cfg
        return self.jax_ffi.make_step(iterations=int(iterations), substeps=g1.SUBSTEPS, clamp_kv=cfg.engine_clamp_kv,
                                      normal=cfg.engine_normal, contacts=True, **self._sur)

    def tables(self):
        return {k: getattr(self, k) for k in self.TABLES}

    def bind(self, tables):
        e = copy.copy(self)
        e.__dict__.update(tables)
        return e

    @property
    def obj0(self):
        return ObjectSpec(self.obj_half, self.obj_center, self.obj_rot, self.obj_face)

    def future(self, frame, ks):
        return jnp.minimum(frame[:, None] + jnp.asarray(ks)[None], self.ref_last[frame][:, None])

    # ---------------------------------------------------------------- batched helpers
    def _bodies(self, F):
        pos, R = F.xpos[:, self.bids], F.xmat[:, self.bids]
        ang = F.w[:, self.bids]
        return pos, R, F.v0[:, self.bids] + jnp.cross(ang, pos), ang

    def _geom_frame(self, F, g):
        b = int(self.K.geom_body[g])
        pos = F.xpos[:, b] + F.xmat[:, b] @ jnp.asarray(self.K.geom_pos[g], jnp.float32)
        return pos, F.xmat[:, b] @ jnp.asarray(self.K.geom_rot[g], jnp.float32)

    def _distances(self, F, obj):
        """(dist (B, P), normal (B, P, 3)) of the contact-feature pairs (normal from the source to the robot geom)."""
        P = [self._geom_frame(F, g) for g in self.cg]
        pos = jnp.stack([p for p, _ in P], 1)
        ax = jnp.stack([r[:, :, 2] for _, r in P], 1)
        hl = jnp.asarray(self.half_len)[None, :, None]
        a_w, b_w = pos - hl * ax, pos + hl * ax
        r = jnp.asarray(self.radius)[None]
        ds, ns = [], []
        for s in self.sources:
            if s == "object":
                Rb, pb = F.xmat[:, self.box_b], F.xpos[:, self.box_b]
                c = pb + jnp.einsum("bij,bj->bi", Rb, obj.center)
                R = Rb @ obj.rot
                loc = lambda x: jnp.einsum("bji,bpj->bpi", R, x - c[:, None])  # noqa: E731
                d, _, _, n = segment_box(loc(a_w), loc(b_w), r, obj.half)
                ds.append(d)
                ns.append(jnp.einsum("bij,bpj->bpi", R, n))
            else:
                ds.append(jnp.minimum(a_w[..., 2], b_w[..., 2]) - r)
                ns.append(jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0]), a_w.shape))
        return jnp.concatenate(ds, 1), jnp.concatenate(ns, 1)

    def _derive(self, q, v, obj):
        F = self.K.fk(self.o, q, v)
        pos, R, lin, ang = self._bodies(F)
        d, n = self._distances(F, obj)
        return dict(pos=pos, R=R, lin=lin, ang=ang, po=F.xpos[:, self.box_b], Ro=F.xmat[:, self.box_b],
                    wo=F.w[:, self.box_b], Rp=F.xmat[:, self.pelvis], d=d, n=n)

    def contact_features(self, s):
        """Per contact-feature pair of a batch of states: dist (B, P) signed distance (m), normal (B, P, 3) from the
        source to the robot geom, force (B, P) normal force of the last step (N), contact (B, P) the in-contact
        indicator (dist < task.contact.label_dist; with task.contact.backward_surrogate, the registered surrogate's
        derivative in the backward, the forward values unchanged)."""
        d = s.aux["d"]
        c = (d < self.cfg.contact.label_dist).astype(jnp.float32)
        name = self.cfg.contact.backward_surrogate
        if name:
            smooth = jnp.asarray(_BACKWARD[name](self, s, c), c.dtype)
            if smooth.shape != c.shape:
                raise ValueError(f"backward surrogate {name!r}: shape {smooth.shape}, expected {c.shape}")
            c = exact_forward(c, smooth)
        return dict(dist=d, normal=s.aux["n"], force=s.force, contact=c)

    def _proprio(self, q, v, Rp, prev_a):
        return jnp.concatenate([q[:, 7:self.qa] - self.q0, v[:, 6:self.da] * SCALE["joint_vel"],
                                v[:, 3:6] * SCALE["ang_vel"], grav_b(Rp), prev_a], -1)

    def _blocks(self, bl, s):
        return [b.fn(self, s) for _, b in bl]

    def _obs(self, s):
        B = s.index.shape[0]
        h = jnp.concatenate([s.hist.reshape(B, -1), *self._blocks(self.actor_blocks, s)], -1)
        g = jnp.concatenate(self._blocks(self.goal_blocks, s), -1) if self.goal_blocks else jnp.zeros((B, 0))
        return h, g

    def _cobs(self, s):
        p = self._proprio(s.qpos, s.qvel, s.aux["Rp"], s.prev_a)
        parts = [p, *self._blocks(self.goal_blocks, s), *self._blocks(self.actor_blocks, s),
                 *self._blocks(self.critic_blocks, s)]
        return jnp.concatenate(parts, -1)

    def object_errors(self, s):
        """(position error (m), orientation angle (rad), tilt angle (rad)) of the object against the reference."""
        f = s.index
        e_p = jnp.linalg.norm(s.aux["po"] - self.ref_qpos[f, self.qa:self.qa + 3] + 1e-12, axis=-1)
        Ro, Rr = s.aux["Ro"], self.ref_objR[f]
        return e_p, ori_angle(Ro, Rr), tilt_angle(Ro, Rr)

    def _robot_errors(self, s):
        f = s.index
        dz = jnp.abs(s.qpos[:, 2] - self.ref_qpos[f, 2])
        dtilt = jnp.abs(grav_b(s.aux["Rp"])[:, 2] - grav_b(self.ref_Rp[f])[:, 2])
        return dz, dtilt

    # ---------------------------------------------------------------- reset / step
    def _make_state(self, q, v, obj, frame, key, kn, obs_noise):
        aux = _one(self._derive)(q, v, obj)
        p0 = _one(self._proprio)(q, v, aux["Rp"], jnp.zeros(self.nu))
        p = p0 + (jax.random.uniform(kn, p0.shape, minval=-1.0, maxval=1.0) * self.noise_lim if obs_noise else 0.0)
        hist = jnp.concatenate([jnp.tile(p0[None], (HIST - 1, 1)), p[None]], 0)
        z = jnp.zeros(())
        return HoiState(q, v, jnp.zeros_like(v), jnp.int32(frame), jnp.int32(0), hist, jnp.zeros(self.nu), obj,
                        jnp.zeros(self.n_pairs), jnp.zeros(2, bool), z, jnp.zeros((), bool), key, aux)

    def reset_with(self, key, frame, reset_noise, obs_noise):
        k1, k2, k3 = jax.random.split(key, 3)
        q, v, obj = self.start_fn(self, k1, frame, reset_noise)
        return self._make_state(q, v, obj, frame, k3, k2, obs_noise)

    def reset(self, key, frame):
        dr = self.cfg.dr
        return self.reset_with(key, frame, dr.reset_noise == "on", dr.obs_noise == "on")

    def action_base(self, frame):
        if self.cfg.residual_action:
            return self.ref_qpos[jnp.minimum(frame + 1, self.ref_last[frame]), 7:self.qa]
        return self.q0

    def ctrl_of(self, action, frame):
        return jnp.clip(self.action_base(frame) + self.action_scale * action, self.ctrl_lo, self.ctrl_hi)

    def applied_action(self, action, frame):
        return (self.ctrl_of(action, frame) - self.action_base(frame)) / self.action_scale

    def step(self, state, action):
        raise NotImplementedError("the hoi task steps whole batches (batch_step)")

    def batch_step(self, state, action):
        """The engine step of the batch, then the contact output, kinematics, contact features and history."""
        B = action.shape[0]
        f = state.index
        f2 = jnp.minimum(f + 1, self.ref_last[f])
        ctrl = jax.vmap(self.ctrl_of)(action, f)
        a_obs = jax.vmap(self.applied_action)(action, f) if self.cfg.obs_applied_action else action
        q2, v2, w2, con = self.step_fn(state.qpos, state.qvel, state.warm, ctrl, jnp.ones((B,)),
                                       jnp.zeros((B, self.cw)))
        force, touch = self.contact_outputs(con)
        return self._finish(state, f2, a_obs, q2, v2, w2, force, touch)

    def contact_outputs(self, con):
        """(force (B, P), touch (B, 2)) from the engine's contact output: the normal force of each contact-feature pair
        and whether any robot-object / object-floor contact exists."""
        ct = self.jax_ffi.contact_table(con)
        pair = jnp.maximum(ct["pair"], 0)
        cls = jnp.where(ct["valid"], self.pair_cls[pair], -1)
        touch = jnp.stack([jnp.any(cls == 1, -1), jnp.any(cls == 2, -1)], -1)
        feat = jnp.where(ct["valid"], self.pair_feat[pair], -1)
        fn = jnp.where(feat >= 0, ct["force_normal"], 0.0)
        return jnp.einsum("bc,bcp->bp", fn, jax.nn.one_hot(feat, self.n_pairs, dtype=fn.dtype)), touch

    def _finish(self, state, f2, a_obs, q2, v2, w2, force, touch):
        """The next state from the physics result. A world whose step is non-finite (or |qvel| > 1e3) keeps its
        previous qpos, gets zero qvel, warm start and forces, no contact flags, and is marked bad (terminal)."""
        bad = ~(jnp.all(jnp.isfinite(q2), -1) & jnp.all(jnp.isfinite(v2), -1)) | jnp.any(jnp.abs(v2) > 1e3, -1)
        q2 = jnp.where(bad[:, None], state.qpos, q2)
        v2 = jnp.where(bad[:, None], 0.0, v2)
        w2 = jnp.where(bad[:, None] | ~jnp.isfinite(w2), 0.0, w2)
        force = jnp.where(bad[:, None] | ~jnp.isfinite(force), 0.0, force)
        touch = touch & ~bad[:, None]
        aux = self._derive(q2, v2, state.obj)
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(state.key)
        key, kn = keys[:, 0], keys[:, 1]
        p = self._proprio(q2, v2, aux["Rp"], a_obs)
        if self.cfg.dr.obs_noise == "on":
            p = p + jax.vmap(lambda k: jax.random.uniform(k, (PROPRIO_DIM,), minval=-1.0, maxval=1.0))(kn) \
                * self.noise_lim
        hist = jnp.concatenate([state.hist[:, 1:], p[:, None]], 1)
        s2 = HoiState(q2, v2, w2, f2, state.ep + 1, hist, a_obs, state.obj, force, touch, state.miss, bad, key, aux)
        if len(self.required):
            c = self.contact_features(s2)["contact"][:, self.required]
            expect = jnp.any(self.labels[f2][:, self.required] > 0.5, -1).astype(jnp.float32)
            have = 1.0 - jnp.prod(1.0 - c, -1)
            s2 = s2._replace(miss=(1.0 - have) * (state.miss + 1.0) * expect)
        return s2

    # ---------------------------------------------------------------- per env (the core vectorises these)
    def policy_obs(self, state, key):
        return _one(self._obs)(state)

    def critic_obs(self, state):
        return _one(self._cobs)(state)

    def reward(self, prev, state, action):
        return _one(self._reward)(prev, state, action)

    def terminated(self, state):
        return _one(self._terminated)(state)

    def truncated(self, state):
        return state.index >= self.ref_last[state.index]

    def hazard_features(self, state):
        return _one(self._hazard)(state)

    @staticmethod
    def compact(state):
        return dict(qpos=state.qpos, qvel=state.qvel, warm=state.warm, index=state.index, ep=state.ep, hist=state.hist,
                    prev_a=state.prev_a, obj=state.obj, force=state.force, touch=state.touch, miss=state.miss,
                    bad=state.bad, key=state.key)

    def restore(self, c):
        aux = _one(self._derive)(c["qpos"], c["qvel"], c["obj"])
        return HoiState(c["qpos"], c["qvel"], c["warm"], c["index"], c["ep"], c["hist"], c["prev_a"], c["obj"],
                        c["force"], c["touch"], c["miss"], c["bad"], c["key"], aux)

    # ---------------------------------------------------------------- reward / termination (batched)
    def _reward(self, prev, s, action):
        w, a, f = self.weights, s.aux, s.index
        pos, R, lin, ang = a["pos"], a["R"], a["lin"], a["ang"]
        rp, rR, rlin, rang = self.rb_pos[f], self.rb_R[f], self.rb_lin[f], self.rb_ang[f]
        k = self.k_anc
        ra_p, ra_R, ma_p, ma_R = pos[:, k], R[:, k], rp[:, k], rR[:, k]
        M = ra_R @ jnp.swapaxes(ma_R, -1, -2)
        yaw = jnp.arctan2(M[:, 1, 0], M[:, 0, 0])
        c_, s_ = jnp.cos(yaw), jnp.sin(yaw)
        z0, o1 = jnp.zeros_like(yaw), jnp.ones_like(yaw)
        Rz = jnp.stack([jnp.stack([c_, -s_, z0], -1), jnp.stack([s_, c_, z0], -1), jnp.stack([z0, z0, o1], -1)], -2)
        d_pos = jnp.concatenate([ra_p[:, :2], ma_p[:, 2:]], -1)
        rel_p = d_pos[:, None] + jnp.einsum("bij,bkj->bki", Rz, rp - ma_p[:, None])
        rel_R = jnp.einsum("bij,bkjl->bkil", Rz, rR)
        err = dict(root_pos=jnp.sum((ma_p - ra_p) ** 2, -1), root_ori=ang_sq(ma_R, ra_R),
                   body_pos=jnp.mean(jnp.sum((rel_p - pos) ** 2, -1), -1), body_ori=jnp.mean(ang_sq(rel_R, R), -1),
                   body_lin_vel=jnp.mean(jnp.sum((rlin - lin) ** 2, -1), -1),
                   body_ang_vel=jnp.mean(jnp.sum((rang - ang) ** 2, -1), -1))
        terms = {n: DT * w[n] * jnp.exp(-e / STD[n] ** 2) for n, e in err.items()}
        terms["action_rate"] = DT * w["action_rate"] * jnp.sum((s.prev_a - prev.prev_a) ** 2, -1)
        qj = s.qpos[:, 7:self.qa]
        terms["joint_limit"] = DT * w["joint_limit"] * jnp.sum(jnp.maximum(qj - self.soft_hi, 0)
                                                               + jnp.maximum(self.soft_lo - qj, 0), -1)
        cf = self.contact_features(s)
        wp = self.w_pair
        terms["contact"] = DT * w["contact"] * jnp.sum(wp * (1.0 - (cf["contact"] - self.labels[f]) ** 2), -1) \
            / jnp.maximum(jnp.sum(wp), 1.0)
        Ro, Rr = a["Ro"], self.ref_objR[f]
        e_p2 = jnp.sum((a["po"] - self.ref_qpos[f, self.qa:self.qa + 3]) ** 2, -1)
        terms["object_pos"] = DT * w["object_pos"] * jnp.exp(-e_p2 / self.cfg.reward.object_pos_std ** 2)
        r_ori = ori_reward_peak_linear(Ro, Rr) if self.cfg.reward.object_ori_kernel == "peak_linear" \
            else jnp.exp(-ang_sq(Ro, Rr) / 0.4 ** 2)
        terms["object_ori"] = DT * w["object_ori"] * r_ori
        for h in self.cfg.reward.hooks:
            terms = _REWARD_HOOKS[h](self, prev, s, action, terms)
        return sum(terms.values()), terms

    def _terminated(self, s):
        tc = self.cfg.termination
        dz, dtilt = self._robot_errors(s)
        e_p, _, tl = self.object_errors(s)
        ci = self.clip_of[s.index]
        tmax = self.term_obj_tilt[ci]
        pmax = self.term_obj_pos[ci]
        out = (dz > tc.height) | (dtilt > tc.tilt) | ((pmax > 0) & (e_p > pmax)) | ((tmax > 0) & (tl > tmax)) | s.bad
        if tc.contact_absence > 0:
            out = out | (s.miss > tc.contact_absence - 0.5)
        return out

    def _hazard(self, s):
        """[height - dz, d dz/dt, tilt - dtilt, d dtilt/dt]."""
        f = s.index
        tc = self.cfg.termination
        rq, rv = self.ref_qpos[f], self.ref_qvel[f]
        ez = s.qpos[:, 2] - rq[:, 2]
        rate_z = jnp.sign(ez) * (s.qvel[:, 2] - rv[:, 2])
        g, gr = grav_b(s.aux["Rp"]), grav_b(self.ref_Rp[f])
        gdot, grdot = jnp.cross(g, s.qvel[:, 3:6])[:, 2], jnp.cross(gr, rv[:, 3:6])[:, 2]
        et = g[:, 2] - gr[:, 2]
        rate_t = jnp.sign(et) * (gdot - grdot)
        return jnp.stack([tc.height - jnp.abs(ez), rate_z, tc.tilt - jnp.abs(et), rate_t], -1)

    def survival(self, state, tau=(0.02, 0.04)):
        """Differentiable stand-in for the robot's termination tests, 1 at zero error (as the tracking family's),
        times the registered survival factors (batched)."""
        tz, tt = tau
        tc = self.cfg.termination
        dz, dg = self._robot_errors(state)
        sz = jax.nn.sigmoid((tc.height - dz) / tz) / jax.nn.sigmoid(tc.height / tz)
        st = jax.nn.sigmoid((tc.tilt - dg) / tt) / jax.nn.sigmoid(tc.tilt / tt)
        out = jnp.minimum(sz, 1.0) * jnp.minimum(st, 1.0)
        for h in self.cfg.termination.survival_factors:
            out = out * _SURVIVAL[h](self, state, tau)
        return out

    # ---------------------------------------------------------------- WM mode (batched)
    def wm_layout(self):
        """(layout model: the scene with the box joint as three slides and three hinges, auxiliary outputs, dt)."""
        return scene_mod.wm_proxy_model(self.scene_xml, self.cfg), 0, DT

    def _box_frame(self, index):
        """The object's orientation at the first frame of the clip of `index` (the WM state's rotation-vector origin)."""
        st = jnp.asarray(self.starts, jnp.int32)[self.clip_of[index]]
        return self.ref_qpos[st, self.qa + 3:self.qa + 7]

    def wm_vec(self, s):
        """[robot qpos, object position, object rotation vector (relative to the clip's first object orientation),
        qvel]."""
        q, v, qa = s.qpos, s.qvel, self.qa
        rel = _qmul(_qconj(self._box_frame(s.index)), q[:, qa + 3:qa + 7])
        return jnp.concatenate([q[:, :qa], q[:, qa:qa + 3], _quat_to_rotvec(rel), v], -1)

    def _wm_unvec(self, x, index):
        qa, nqp = self.qa, self.qa + 6
        qb = _qmul(self._box_frame(index), _rotvec_to_quat(x[:, qa + 3:qa + 6]))
        q = jnp.concatenate([x[:, :qa], x[:, qa:qa + 3], qb], -1)
        return q, x[:, nqp:]

    def wm_action(self, state, action):
        if not self.cfg.residual_action:
            return action
        return action + (jax.vmap(self.action_base)(state.index) - self.q0) / self.action_scale

    def wm_next(self, state, x, action):
        """The successor under the model's next state x; a model step has no contact output, so it carries the last
        contact forces and flags of `state`."""
        q, v = self._wm_unvec(x, state.index)
        f = state.index
        f2 = jnp.minimum(f + 1, self.ref_last[f])
        a_obs = jax.vmap(self.applied_action)(action, f) if self.cfg.obs_applied_action else action
        return self._finish(state, f2, a_obs, q, v, state.warm, state.force, state.touch)

    def wm_replace(self, s2, x):
        """s2 with its qpos / qvel carrying x's derivatives (values kept: sg(old) + new - sg(new)), kinematics and the
        newest proprioception recomputed."""
        q, v = self._wm_unvec(x, s2.index)
        mix = lambda a, b: sg(a) + b - sg(b)  # noqa: E731
        aux = self._derive(q, v, s2.obj)
        aux = jax.tree_util.tree_map(mix, s2.aux, aux)
        p_new = self._proprio(q, v, aux["Rp"], s2.prev_a)
        hist = s2.hist.at[:, -1].set(mix(s2.hist[:, -1], p_new))
        return s2._replace(qpos=mix(s2.qpos, q), qvel=mix(s2.qvel, v), aux=aux, hist=hist)


def object_success(env, up, e_p, th, ci, late_n=None):
    """Per env (E,): alive to the end and, at every counted step, position error < the clip's bound and orientation
    angle < its bound; up, e_p, th (T, E) (numpy); late_n: only the last late_n steps count."""
    sl = slice(None) if late_n is None else slice(-late_n, None)
    ep_, th_ = np.where(up, e_p, 0.0), np.where(up, th, 0.0)
    pos = up[-1] & (np.max(ep_[sl], 0) < env.succ_pos[ci])
    return pos & (np.max(th_[sl], 0) < env.succ_ori[ci]), pos

