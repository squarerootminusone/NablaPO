"""Runtime safety guards and Tier 1-2 regression tests: transfer guard, key reuse, max traces, Muon precision and
window scan unrolling (CPU)."""

import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import toy_task
from nablapo.config import resolve
from nablapo.core import critic, windows
from nablapo.core.config import CriticConfig, WindowConfig
from nablapo.core.optim.muon import _NS_PREC, muon
from nablapo.core.trainer import Trainer
from nablapo.nets import actor as actor_net, critic as critic_net
from nablapo.tasks import registry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def toy():
    toy_task.register()


def _toy_config(overrides=()):
    data = tomllib.loads((ROOT / "baselines" / "configs" / "shac.toml").read_text())
    data["task"] = {"family": "toy"}
    data.pop("eval")
    base = [
        "learner.num_envs=8",
        "learner.actor.hidden=[16, 16]",
        "learner.actor.latent=4",
        "learner.critic.hidden=[16]",
        "learner.window.horizon=4",
        "learner.window.max_episode_steps=20",
        "learner.targets.enabled=true",
        "learner.targets.steps=2",
        "learner.targets.batch=8",
        "learner.optim.muon_rms=0.1",
        "learner.collector.replay_steps=4",
        "learner.collector.envs=8",
        "learner.collector.warmup=2",
        "sampler.start=uniform",
        "run.updates=4",
        "run.hours=0.0",
        "run.log_every=2",
        "run.ckpt_every=100",
        "run.full_ckpt_every=100",
    ]
    return resolve(data=data, overrides=[*base, *overrides]).config


def test_transfer_guard_disallows_accidental_host_reads():
    """Compiled update primitives perform zero device-to-host transfers; an accidental host read raises."""
    spec = actor_net.ActorSpec("enc_dec", hist_dim=2, goal_dim=2, action_dim=1, hidden=(8, 8), latent=4)
    actor_fns = actor_net.make(spec)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    c_cfg = CriticConfig(hidden=(8,), epochs=2, minibatches=2)
    c_apply = critic_net.make("fp32", "elu", "none")
    c0 = critic_net.init(jax.random.PRNGKey(1), 4, c_cfg.hidden, c_cfg.init, c_cfg.norm, c_cfg.out_scale)
    opt_c = optax.adam(1e-3)
    st_c = opt_c.init(c0)
    cn = critic.init_norm(4)

    env = toy_task.ToyEnv(5.0)
    tables = env.tables()
    s0 = jax.vmap(env.bind(tables).reset)(jax.random.split(jax.random.PRNGKey(2), 8), jnp.arange(8))
    win = windows.make_window(env, WindowConfig(horizon=4, max_episode_steps=20), 0.99, actor_fns, c_apply,
                              record_obs=True)
    fit = critic.make_fit(c_cfg, 0.99, c_apply, opt_c)

    j_win = jax.jit(lambda a, c, n, s, k, t: jax.value_and_grad(win, argnums=(0, 8), has_aux=True)(
        a, c, n, s, s, k, t, None, jnp.zeros((4, 8, 1))))
    j_fit = jax.jit(lambda c, st, n, o, k, ef: fit(c, st, n, o, k, None, ef), static_argnums=(5,))

    # Warm up both static eval_fit variants before checking steady-state execution.
    (_, (_, outs)), _ = j_win(actor, c0, cn, s0, jax.random.PRNGKey(3), tables)
    j_fit(c0, st_c, cn, outs, jax.random.PRNGKey(4), False)
    j_fit(c0, st_c, cn, outs, jax.random.PRNGKey(4), True)

    with jax.transfer_guard_device_to_host("disallow"):
        (_, (_, outs)), _ = j_win(actor, c0, cn, s0, jax.random.PRNGKey(5), tables)
        c1, st1, loss_f, _, _ = j_fit(c0, st_c, cn, outs, jax.random.PRNGKey(6), False)
        _, _, loss_t, _, _ = j_fit(c1, st1, cn, outs, jax.random.PRNGKey(7), True)
        if jax.default_backend() != "cpu":  # CPU backend has no separate device-to-host transfer
            with pytest.raises(ValueError, match="transfer_guard"):
                float(loss_f)
    assert np.isfinite(float(loss_f)) and np.isfinite(float(loss_t))


def test_debug_key_reuse_guard(tmp_path):
    """Training on the toy task reuses no PRNG key; reusing a typed key raises under jax_debug_key_reuse."""
    with jax.debug_key_reuse(True):
        k = jax.random.key(0)
        _ = jax.random.normal(k)
        with pytest.raises(jax.errors.KeyReuseError):
            _ = jax.random.normal(k)
        cfg = _toy_config(["run.updates=2", "run.log_every=2"])
        out = tmp_path / "run"
        Trainer(cfg, registry.get("toy")(cfg.task), out, log=lambda s: None).run()
        assert (out / "DONE").exists()


def test_post_step_compiles_at_most_twice(tmp_path, monkeypatch):
    """Static eval_fit compiles j_post at most twice (False and True) across many updates."""
    fit_traces = 0
    orig_make_fit = critic.make_fit

    def counting_make_fit(*args, **kwargs):
        fit_fn = orig_make_fit(*args, **kwargs)

        def wrapped(*a, **kw):
            nonlocal fit_traces
            fit_traces += 1
            return fit_fn(*a, **kw)
        return wrapped

    monkeypatch.setattr(critic, "make_fit", counting_make_fit)
    cfg = _toy_config(["run.updates=5", "run.log_every=2"])
    out = tmp_path / "run"
    Trainer(cfg, registry.get("toy")(cfg.task), out, log=lambda s: None).run()
    assert (out / "DONE").exists()
    assert fit_traces <= 2, f"expected at most 2 traces of critic.fit (eval_fit False/True), got {fit_traces}"


def test_muon_precision_choices_and_alias():
    """muon_precision defaults to tf32, maps bf16 to BF16_BF16_F32, and keeps legacy bfloat16 identical to tf32."""
    assert _NS_PREC["tf32"] == "tensorfloat32"
    assert _NS_PREC["bf16"] == "BF16_BF16_F32"
    assert _NS_PREC["bfloat16"] == "tensorfloat32"
    assert _NS_PREC["fp32"] == "highest"
    spec = actor_net.ActorSpec("enc_dec", hist_dim=4, goal_dim=4, action_dim=2, hidden=(8, 8), latent=4)
    p = actor_net.init(jax.random.PRNGKey(0), spec)
    g = jax.tree_util.tree_map(lambda x: 0.1 * jnp.ones_like(x), p)
    u_tf32, _ = muon(1e-3, 0.1, ns_precision="tf32").update(g, muon(1e-3, 0.1, ns_precision="tf32").init(p), p)
    u_legacy, _ = muon(1e-3, 0.1, ns_precision="bfloat16").update(
        g, muon(1e-3, 0.1, ns_precision="bfloat16").init(p), p)
    u_fp32, _ = muon(1e-3, 0.1, ns_precision="fp32").update(g, muon(1e-3, 0.1, ns_precision="fp32").init(p), p)
    jax.tree_util.tree_map(np.testing.assert_array_equal, u_tf32, u_legacy)
    assert all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves(u_fp32))


def test_window_unroll_matches_plain():
    """learner.window.unroll=2 matches unroll=1 in objective value and actor/action gradients."""
    spec = actor_net.ActorSpec("enc_dec", hist_dim=2, goal_dim=2, action_dim=1, hidden=(8, 8), latent=4)
    actor_fns = actor_net.make(spec)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    c_apply = critic_net.make("fp32", "elu", "none")
    c0 = critic_net.init(jax.random.PRNGKey(1), 4, (8,), "orthogonal", "none", 1.0)
    cn = critic.init_norm(4)
    env = toy_task.ToyEnv(5.0)
    tables = env.tables()
    s0 = jax.vmap(env.bind(tables).reset)(jax.random.split(jax.random.PRNGKey(2), 4), jnp.arange(4))
    key = jax.random.PRNGKey(3)
    delta = jnp.zeros((4, 4, 1))
    w1 = windows.make_window(env, WindowConfig(horizon=4, max_episode_steps=20, unroll=1), 0.99, actor_fns, c_apply)
    w2 = windows.make_window(env, WindowConfig(horizon=4, max_episode_steps=20, unroll=2), 0.99, actor_fns, c_apply)
    (v1, _), g1 = jax.value_and_grad(w1, argnums=(0, 8), has_aux=True)(actor, c0, cn, s0, s0, key, tables, None, delta)
    (v2, _), g2 = jax.value_and_grad(w2, argnums=(0, 8), has_aux=True)(actor, c0, cn, s0, s0, key, tables, None, delta)
    np.testing.assert_allclose(v1, v2, rtol=1e-6, atol=1e-6)
    jax.tree_util.tree_map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6), g1, g2)
