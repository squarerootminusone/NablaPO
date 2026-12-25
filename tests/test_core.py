"""Learner-core math on fixed inputs: the per-sample cotangent clip, the action-target step, TD(lambda), the
termination penalty, schedules, EMA and the checkpoint round trip (CPU)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from nablapo.core import checkpoint, critic, ema, targets, windows
from nablapo.core.config import EMAConfig, ScheduleConfig, TargetConfig
from nablapo.core.schedules import lr_schedule
from nablapo.core.tree import to_host
from nablapo.nets import actor as actor_net


def test_clip_rows_to_median():
    x = jnp.zeros((4, 2))
    g = jnp.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0], [0.0, 0.0]])  # norms 1, 2, 5, 0 (dead row)
    _, vjp = jax.vjp(lambda x, p: windows.clip_rows_to_median(x, 1.5, p), x, jnp.zeros(2))
    gx, stats = vjp(g)
    # median over live rows = 2, threshold 3: only the norm-5 row is scaled to 3
    np.testing.assert_allclose(gx, np.array([[1, 0], [0, 2], [1.8, 2.4], [0, 0]]), rtol=1e-6)
    np.testing.assert_allclose(stats, [1 / 3, 2 / 8], rtol=1e-6)


def test_td_lambda_terminal_and_bootstrap():
    r = jnp.array([[1.0], [1.0]])
    term = jnp.array([[False], [True]])
    done = term
    v2 = jnp.array([[10.0], [10.0]])
    g = critic.td_lambda(r, term, done, v2, 0.5, 1.0)
    np.testing.assert_allclose(g[:, 0], [1.5, 1.0])  # the termination bootstraps nothing


def test_termination_penalty():
    hz = jnp.array([[0.25, 0.0, 0.8, 0.0], [0.05, 0.0, 0.8, 0.0]])  # env 1: height error 0.2
    pen = windows.termination_penalty(hz, (0.25, 0.8), 2.0, (0.08, 0.10), 0.02)
    np.testing.assert_allclose(pen, [0.0, -2.0 * 0.02 * ((0.2 - 0.08) / (0.25 - 0.08)) ** 2], rtol=1e-6)


def test_action_target_step_size():
    spec = actor_net.ActorSpec("enc_dec", hist_dim=3, goal_dim=4, action_dim=2, hidden=(8,), latent=2)
    apply, _, _ = actor_net.make(spec)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    cfg = TargetConfig(enabled=True, steps=1, windows=1, step_rms=0.1, lr=0.0, batch=4)
    opt = optax.adam(0.0)
    H, n = 2, 3
    buf = targets.init_buffer(cfg, H, n, 3, 4, 2, opt.init(actor))
    scale = jnp.array([1.0, 2.0])
    upd = targets.make_update(cfg, H, n, 0.0, 0, scale, apply, opt)
    grad_a = -jnp.ones((H, n, 2))
    outs = {"a_pi": jnp.zeros((H, n, 2)), "hist": jnp.zeros((H, n, 3), jnp.bfloat16),
            "goal": jnp.zeros((H, n, 4), jnp.bfloat16)}
    _, buf2, _, _ = upd(actor, buf, grad_a, outs, jax.random.PRNGKey(1))
    step = buf2["tgt"][0] * scale  # targets in task units
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(step ** 2)), 0.1, rtol=1e-5)


def test_schedules_and_ema():
    s = lr_schedule(ScheduleConfig(warmup_steps=10, decay_steps=100, decay_to=0.1), 1.0)
    assert float(s(0)) == 0.0 and abs(float(s(10)) - 1.0) < 1e-6 and abs(float(s(100)) - 0.1) < 1e-6
    assert lr_schedule(ScheduleConfig(), 0.5) == 0.5
    assert ema.decay_at(EMAConfig(decay=0.999, warmup=True), 0) == 0.1
    assert ema.decay_at(EMAConfig(decay=0.999, warmup=False), 0) == 0.999


def test_to_host_equals_device_get():
    tree = {"a": jnp.float32(1.5), "b": [jnp.arange(6.0).reshape(2, 3), jnp.int32(7)], "c": jnp.array([True, False]),
            "d": None}
    for lead, t in ((0, tree), (1, jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), tree))):
        got, want = to_host(t, lead), jax.device_get(t)
        jax.tree_util.tree_map(np.testing.assert_array_equal, got, want)
        assert [x.dtype for x in jax.tree_util.tree_leaves(got)] == [x.dtype for x in jax.tree_util.tree_leaves(want)]


def test_checkpoint_round_trip(tmp_path):
    spec = actor_net.ActorSpec("enc_dec", hist_dim=3, goal_dim=4, action_dim=2, hidden=(8,), latent=2,
                               decoder_tail=1)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    st = opt.init(actor)
    path = tmp_path / "full_000010.npz"
    checkpoint.save(path, {"actor": actor, "opt": st}, {"update": 10})
    arrays, meta = checkpoint.read(path)
    assert meta["update"] == 10 and checkpoint.names(arrays) == ["actor", "opt"]
    a2 = checkpoint.restore(arrays, "actor", jax.tree_util.tree_map(jnp.zeros_like, actor))
    s2 = checkpoint.restore(arrays, "opt", st)
    for x, y in zip(jax.tree_util.tree_leaves((actor, st)), jax.tree_util.tree_leaves((a2, s2))):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert checkpoint.latest(tmp_path) == path


def test_policy_schedule_boost_hold_drop():
    from nablapo.core.schedules import cosine_fraction, lr_schedule, policy_schedule
    cfg = ScheduleConfig(warmup_steps=100, decay_steps=16000, decay_to=0.1, decay_start=1000,
                         boost=(3.0, 500.0, 300.0), drop=(16000.0, 0.02))
    f = policy_schedule(cfg, 1.0)
    np.testing.assert_allclose(float(f(50)), 0.5 * 3.0, rtol=1e-6)        # warmup x boost
    np.testing.assert_allclose(float(f(650)), 1.0 * 2.0, rtol=1e-6)       # boost halfway back
    np.testing.assert_allclose(float(f(900)), 1.0, rtol=1e-6)             # held
    np.testing.assert_allclose(float(f(8500)), 0.1 + 0.9 * 0.5, rtol=1e-5)  # cosine midpoint
    np.testing.assert_allclose(float(f(16000)), 0.02, rtol=1e-6)          # dropped
    np.testing.assert_allclose(float(lr_schedule(cfg, 1.0, 1, 0.1)(20000)), 0.1, rtol=1e-6)
    np.testing.assert_allclose(float(cosine_fraction(jnp.int32(500), 16000, 0.3, 1000)), 1.0)
    np.testing.assert_allclose(float(cosine_fraction(jnp.int32(16000), 16000, 0.3, 1000)), 0.3, rtol=1e-6)


def test_mup_scale_and_muon_dims():
    from nablapo.core.optim.muon import actor_dims, mup_scale
    spec = actor_net.ActorSpec("enc_dec", hist_dim=6, goal_dim=8, action_dim=3, hidden=(512, 128), latent=4,
                               init="mup", norm="ln1p")
    p = actor_net.init(jax.random.PRNGKey(0), spec)
    ones = jax.tree_util.tree_map(jnp.ones_like, p)
    u, _ = mup_scale(256.0, False, ("enc", "dec")).update(ones, None)
    assert float(u["enc"][0][0][0, 0]) == 1.0                 # input matrix x1
    assert float(u["enc"][1][0][0, 0]) == 256.0 / 512          # hidden matrix x base / fan_in
    assert float(u["enc"][2][0][0, 0]) == 2.0                  # output matrix (fan_in 128)
    assert float(u["enc"][1][2][0]) == 1.0                     # LayerNorm gain x1
    u, _ = mup_scale(256.0, True, ("enc", "dec")).update(ones, None)
    assert float(u["enc"][1][0][0, 0]) == 1.0                  # Muon-handled hidden matrix x1
    d = actor_dims(p)
    assert d["enc"][0][0] is None and d["enc"][1][0] is not None and d["enc"][2][0] is None
    assert len(p["enc"][0]) == 4 and len(p["enc"][2]) == 2      # normalised hidden layers, plain output layer


def test_count_normaliser_matches_batch_statistics():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(100, 3)), rng.normal(2.0, 3.0, size=(50, 3))
    nrm = critic.init_norm(3)
    nrm = critic.update_norm(nrm, jnp.asarray(a), 0.0, "count")
    nrm = critic.update_norm(nrm, jnp.asarray(b), 0.0, "count")
    allx = np.concatenate([a, b])
    np.testing.assert_allclose(nrm[0], allx.mean(0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(nrm[1], allx.var(0), rtol=1e-3, atol=1e-3)


def test_action_bound_targets():
    spec = actor_net.ActorSpec("mlp", hist_dim=3, goal_dim=0, action_dim=2, hidden=(8,), init="he")
    apply, _, _ = actor_net.make(spec)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    cfg = TargetConfig(enabled=True, steps=1, windows=1, step_rms=0.5, lr=0.0, batch=4, clip=0.0, action_bound=1.0)
    opt = optax.adam(0.0)
    buf = targets.init_buffer(cfg, 1, 3, 3, 0, 2, opt.init(actor))
    upd = targets.make_update(cfg, 1, 3, 0.0, 0, jnp.ones(2), apply, opt)
    a_pi = jnp.array([[[0.9, 0.0], [1.5, 0.0], [0.0, 0.0]]])
    grad_a = jnp.array([[[-1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])  # ascent +1 on row 0 only
    outs = {"a_pi": a_pi, "hist": jnp.zeros((1, 3, 3), jnp.bfloat16), "goal": jnp.zeros((1, 3, 0), jnp.bfloat16)}
    _, b2, _, _ = upd(actor, buf, grad_a, outs, jax.random.PRNGKey(1))
    np.testing.assert_allclose(b2["tgt"][0, 0], [[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])  # clipped to the bound
    np.testing.assert_allclose(b2["w"][0, 0], [1.0, 1.0, 0.0])  # the gradient row and the saturated row regress


def test_task_update_contract():
    """Task.on_update(k, ...): the trainer's call before update k (k = 0 first, then after update k - 1) sets the
    tables update k reads; only declared tables of unchanged shape and dtype; records merge, latest value per key."""
    import pytest

    from nablapo.core.trainer import task_update_step

    class Ramp:
        def __init__(self):
            self.calls = []

        def on_update(self, k, tables, outs):
            self.calls.append((k, outs))
            return {"scale": jnp.float32(min(k / 4, 1.0))}, ({"scale": k} if k % 2 == 0 else {})

    task, tables = Ramp(), {"scale": jnp.float32(1.0), "aux/m": jnp.zeros(3)}
    declared = frozenset({"scale"})
    tables, log = task_update_step(task, declared, 0, tables, None, {})
    seen = []
    for it in range(6):  # the update `it` reads tables["scale"]
        seen.append(float(tables["scale"]))
        tables, log = task_update_step(task, declared, it + 1, tables, {"r": it}, log)
    assert seen == [min(i / 4, 1.0) for i in range(6)]
    assert task.calls[0] == (0, None) and task.calls[1] == (1, {"r": 0})
    assert log == {"scale": 6}
    for bad in ({"aux/m": jnp.ones(3)}, {"other": jnp.float32(0)}, {"scale": jnp.zeros(2)}, {"scale": jnp.int32(1)}):
        t = type("T", (), {"on_update": lambda self, k, tb, o, b=bad: (b, {})})()
        with pytest.raises(ValueError):
            task_update_step(t, declared, 0, tables, None, {})
