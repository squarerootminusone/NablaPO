"""NablaEngine backend: the fused differentiable engine (installed separately, the `engine` extra)."""

import mujoco
import numpy as np


def select(model, engine):
    """Check task.engine for `model`: NablaEngine has only the forest engine since 28 Dec 2026 (the tree engine of the
    paper's configs was removed)."""
    if engine != "forest":
        raise ValueError(f"task.engine = {engine!r}: NablaEngine has only the forest engine (the tree engine was removed)")
    # (topology.no_com_body is not used: it would also drop the G1's COM-offset body, which the DR terms use)


def make(model, sizes, dr_pairs, dr_body, normal=3, clamp_kv=0, engine="forest"):
    """{batch size: nablaengine.jax_ffi.EnginePhysics} with the body kinematics as step outputs, built for `model`
    (its library is built once per GPU architecture and cached by the engine). dr_pairs: contact pairs whose friction
    is randomised per world; dr_body: the body whose centre-of-mass offset is randomised. normal / clamp_kv: the
    engine's gradient options (self-contact normal rule, actuator-damping rule of clamped actuators)."""
    from nablaengine.jax_ffi import EnginePhysics
    select(model, engine)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)  # sensors are never read
    return {b: EnginePhysics(model, b, np.asarray(dr_pairs), dr_body, kinematics=True, use_model=True,
                             clamp_kv=clamp_kv, normal=normal, clamp_soft=None) for b in sizes}


def info(phys):
    """The engine library's identity for logs and config records."""
    i = phys.info
    return {k: i.get(k) for k in ("version", "commit", "dirty", "key", "arch", "built", "consts_sha256", "engine")}


def remat_policy(*extra_names):
    """The engine's rematerialisation policy (saves only its step tapes, and the caller's checkpoint_name values
    extra_names)."""
    from nablaengine import jax_ffi
    return jax_ffi.remat_policy(*extra_names)


REF_MODEL_FIELDS = ("nbody", "nq", "nv", "body_parentid", "body_jntadr", "jnt_type", "jnt_qposadr", "jnt_dofadr",
                    "jnt_axis", "jnt_pos", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "qpos0")


def ref_kinematics(model, dr_pairs, dr_body, engine="forest"):
    """NablaEngine's batched kinematics (jax_ffi.kinematics_forward: qpos, qvel, com -> qpos_n, xpos, xquat, cvel,
    subtree_com) for `model`'s kinematic tree. The engine library is the one the training physics loaded (make), or is
    loaded here for a copy of the model; its model must equal `model` on every field the kinematics reads."""
    import copy

    from nablaengine import jax_ffi
    if not jax_ffi._STATE:
        m = copy.deepcopy(model)
        select(m, engine)
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        jax_ffi.init(model=m, foot_pairs=np.asarray(dr_pairs), com_body=m.body(int(dr_body)).name)
    mk = jax_ffi._STATE["m"]
    for k in REF_MODEL_FIELDS:
        if not np.array_equal(getattr(model, k), getattr(mk, k)):
            raise ValueError(f"reference kinematics: the engine's model differs from the env's in {k}")
    return jax_ffi.kinematics_forward


def diagnostics():
    from nablaengine import jax_ffi
    d = jax_ffi.read_diagnostics(reset=True)
    return {k: v for k, v in d.items() if k in ("bwd_rows", "nonfinite_rows", "nonfinite_cotangent_rows",
                                                "fwd_iteration_limit_worlds", "replay_mismatch_worlds")}
