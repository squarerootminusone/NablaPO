"""The terrain task (host side): builds the terrain source, NablaEngine's terrain build, the start pool and the
TerrainEnv, moves the per-type levels after evaluations (the level schedule), and writes the policy specification."""

import copy
import dataclasses

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from ... import __version__
from ..api import Built, DRTerm, SamplerSpace, Task, Term
from ..g1 import model as g1
from ..tracking.task import scene_path
from . import hooks
from .config import TerrainConfig
from .env import BASE_TERMS, TerrainEnv, gravity_b, stand_heights
from .sensors import HeightScan




def start_pool(cfg, m, source, step=None, seed=0):
    """Start states relative to the spawn point: the default pose with its soles on the ground (joint noise 0.03 rad,
    x +-0.2 m, y +-0.3 m, yaw +-0.3 rad) at the nursery tile's spawn point; with a physics step, settle_steps control
    steps of the PD controller holding the default pose, keeping the upright standing states. dict(qpos, qvel, warm,
    source)."""
    B = int(cfg.pool_size)
    q0 = g1.default_pose(m)
    z_stand, _ = stand_heights(m, q0)
    nu, nq, nv = m.nu, m.nq, m.nv
    jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(nu)])
    mid, half = jr.mean(1), 0.5 * (jr[:, 1] - jr[:, 0]) * 0.9
    rng = np.random.default_rng(seed + 4321)
    u = lambda *s: rng.uniform(-1.0, 1.0, s)  # noqa: E731
    sp = np.asarray(source.nursery, np.float64) + np.array([source.spawn_x, 0.0, 0.0])
    qpos = np.zeros((B, nq))
    qpos[:, 7:] = np.clip(q0 + 0.03 * u(B, nu), mid - half, mid + half)
    qpos[:, 0], qpos[:, 1], qpos[:, 2] = sp[0] + 0.2 * u(B), sp[1] + 0.3 * u(B), sp[2] + z_stand + 0.002
    yaw = 0.3 * u(B)
    qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    qvel, warm = np.zeros((B, nv)), np.zeros((B, nv))
    how = "unsettled"
    if step is not None and cfg.settle_steps > 0:
        ctrl = jnp.broadcast_to(jnp.clip(jnp.asarray(q0, jnp.float32), m.actuator_ctrlrange[:, 0],
                                         m.actuator_ctrlrange[:, 1]), (B, nu))
        q, v, w = (jnp.asarray(x, jnp.float32) for x in (qpos, qvel, warm))
        f = jax.jit(step)
        for _ in range(cfg.settle_steps):
            out = f(q, v, w, ctrl, jnp.ones(B), jnp.zeros((B, 3)))
            v, w, q = out[1], out[2], out[3]
        qpos, qvel, warm = (np.asarray(x, np.float64) for x in (q, v, w))
        up = -np.asarray(jax.vmap(gravity_b)(jnp.asarray(qpos[:, 3:7], jnp.float32)))[:, 2]
        ok = (np.all(np.isfinite(qpos), -1) & np.all(np.isfinite(qvel), -1) & (qpos[:, 2] > sp[2] + z_stand - 0.05)
              & (up > 0.98))
        qpos, qvel, warm = qpos[ok], qvel[ok], warm[ok]
        how = f"settled by {cfg.settle_steps} PD steps, {int(ok.sum())} of {B} kept"
    qpos[:, :3] -= sp
    return {"qpos": qpos.astype(np.float32), "qvel": qvel.astype(np.float32), "warm": warm.astype(np.float32),
            "source": how}


class TerrainTask(Task):
    name = "terrain"
    Config = TerrainConfig
    actor_family = "mlp"
    reward_terms = tuple(Term(n, weight=getattr(TerrainConfig().reward, n)) for n, _ in BASE_TERMS)
    termination_terms = (Term("fall", help="base height above the ground < 0.40 m or pelvis up-vector z < 0.5, or a "
                                           "non-finite step"),
                         Term("lane_exit", help="leaving the route, with task.lane_exit = terminate"))
    dr_terms = (DRTerm("friction", site="episode", default=(0.3, 1.2), help="foot friction"),
                DRTerm("enc_bias", site="episode", default=(-0.01, 0.01), help="joint-encoder bias (rad)"),
                DRTerm("com", site="episode", default=(0.025, 0.05, 0.05), help="torso CoM offset half-widths (m)"),
                DRTerm("obs_noise", site="obs", help="proprioception noise"))

    def __init__(self, cfg):
        super().__init__(cfg)
        self.built_env = None
        self._eval_rec = None

    # ---------------------------------------------------------------- parts
    def make_source(self):
        return hooks.source(self.cfg.source)(self.cfg)

    def components(self):
        cfg = self.cfg
        return (HeightScan(cfg), *(hooks.component(n)(cfg) for n in cfg.components))

    def extra_terms(self):
        out = []
        for item in self.cfg.extra_terms:
            name, _, w = item.partition(":")
            t = hooks.term(name)
            out.append(dataclasses.replace(t, weight=float(w)) if w else t)
        return tuple(out)

    def make_env(self, source=None, pool=None):
        """A TerrainEnv without physics (pool: start_pool's dict; default unsettled)."""
        cfg = self.cfg
        source = source if source is not None else self.make_source()
        if pool is None:
            m, _ = g1.build_model(scene_path(), cfg.solver_iterations)
            pool = start_pool(cfg, m, source, seed=cfg.seed)
        rows = None
        if cfg.start_rows_share > 0:
            with np.load(cfg.start_rows) as z:
                rows = {k: np.asarray(z[k]) for k in ("qpos", "qvel", "warm", "ttype", "level")}
        return TerrainEnv(cfg, source, scene_path(), pool, hooks.command(cfg.command)(cfg),
                          hooks.levels(cfg.levels_schedule)(cfg, source), self.components(), self.extra_terms(),
                          clock=hooks.clock(cfg.clock)(cfg), rows=rows)

    def eval_env(self, env):
        """The same env (tables and physics shared) with every DR term and the observation noise off."""
        off = {f.name: "off" for f in dataclasses.fields(env.cfg.dr) if not f.name.endswith("_range")}
        e = copy.copy(env)
        e.cfg = dataclasses.replace(env.cfg, dr=dataclasses.replace(env.cfg.dr, **off))
        e.physics = dict(env.physics or {})
        return e

    # ---------------------------------------------------------------- physics
    def init_engine(self, m, geom):
        """The process's NablaEngine terrain build for model m and the terrain uploaded (once per process)."""
        from nablaengine import jax_ffi
        from nablaengine.contact.terrain import TerrainConfig as EngineTerrain

        from ...physics.engine import select
        cfg = self.cfg
        select(m, cfg.engine)
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        fp = [i for i in range(m.npair) if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")]
        info = jax_ffi.init(model=m, foot_pairs=fp, terrain=EngineTerrain(geoms=cfg.terrain_geoms,
                                                                          mode=cfg.hfield_mode),
                            max_rows=int(cfg.max_rows))
        assert int(info.get("com_words", 3)) == 3, f"terrain build: com words {info.get('com_words')}"
        jax_ffi.set_terrain(geom.engine_terrain())
        if geom.sensor_differs:
            from nablaengine.sensors import jax_rays
            jax_rays.setup(terrain=geom.engine_terrain(sensor=True), backend="software")
        self._engine_info = info
        return info

    def attach_physics(self, env, sizes):
        """EnginePhysics objects of the batch sizes on the process's terrain build (their kinematics outputs on)."""
        from nablaengine import jax_ffi
        cfg = self.cfg
        env.physics = dict(env.physics or {})
        for b in sizes:
            if b not in env.physics:
                env.physics[b] = jax_ffi.EnginePhysics(None, b, iterations=cfg.solver_iterations, kinematics=True,
                                                       normal=cfg.engine_normal, clamp_kv=cfg.engine_clamp_kv,
                                                       clamp_soft=None)
        return env.physics

    def build(self, ctx):
        from ...physics import engine as engine_mod
        cfg = self.cfg
        source = self.make_source()
        geom = source.geometry()
        m, _ = g1.build_model(scene_path(), cfg.solver_iterations)
        info = self.init_engine(m, geom)
        sizes = tuple(sorted(set(ctx["batch_sizes"])))
        from nablaengine import jax_ffi
        settle = jax_ffi.EnginePhysics(None, int(cfg.pool_size), iterations=cfg.solver_iterations, kinematics=True,
                                       normal=cfg.engine_normal, clamp_kv=cfg.engine_clamp_kv, clamp_soft=None)
        pool = start_pool(cfg, m, source, settle.step, seed=cfg.seed)
        env = self.make_env(source, pool)
        env.sensor_rays = geom.sensor_differs
        self.attach_physics(env, sizes)
        self.built_env = env
        record = {"physics": {"backend": "engine", **{k: info.get(k) for k in ("version", "commit", "engine", "key")}},
                  "terrain": {"source": cfg.source, "types": list(env.types), "levels": env.nlevel,
                              "params": source.describe(), "boxes": int(len(geom.boxes)),
                              "heightfields": int(len(geom.hf_head)), "time_limit": env.time_limit,
                              "pool": f"{env.n_pool} states, {pool['source']}"}}
        return Built(env=env, space=SamplerSpace("env", 0), record=record, batch_sizes=sizes,
                     remat_policy=engine_mod.remat_policy(), diagnostics=engine_mod.diagnostics)

    # ---------------------------------------------------------------- per-update hooks
    def on_update(self, it, tables, outs):
        """After an evaluation inside training: the level schedule's update of the per-type levels."""
        rec, self._eval_rec = self._eval_rec, None
        if rec is None or self.built_env is None:
            return {}, {}
        old = tables["levels"]
        new = jnp.asarray(self.built_env.level_schedule.update(old, rec), jnp.float32)
        if bool(jnp.all(new == old)):
            return {}, {}
        return {"levels": new}, {"levels": [round(float(v), 3) for v in np.asarray(new)]}

    def evaluator(self, protocol, ctx):
        from .evaluate import TerrainEvaluator
        ev = TerrainEvaluator(self, protocol, ctx["actor_spec"])
        ev.task_hook = self._note_eval
        return ev

    def _note_eval(self, rec):
        self._eval_rec = rec

    def policy_spec(self, env):
        m = env.m
        return {
            "task": {"name": self.name, "version": 1, "types": list(env.types), "levels": env.nlevel},
            "robot": {"model": g1.MODEL_ID, "joint_names": g1.joint_names(m), "kp": np.asarray(env.kp).tolist(),
                      "kd": np.asarray(env.kd).tolist(), "effort_limit": np.asarray(env.effort).tolist(),
                      "default_pose": np.asarray(env.q0).tolist()},
            "control": {"dt": env.dt, "action_mode": "absolute", "action_origin": np.asarray(env.q0).tolist(),
                        "action_scale": np.asarray(env.action_scale).tolist(),
                        "control_range": [np.asarray(env.ctrl_lo).tolist(), np.asarray(env.ctrl_hi).tolist()]},
            "command": {"source": self.cfg.command, "range": list(self.cfg.cmd_range)},
            "library_version": __version__,
        }
