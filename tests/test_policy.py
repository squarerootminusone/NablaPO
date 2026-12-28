"""The NumPy policy loader equals the training-time actor on fixed inputs (CPU)."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.nets import actor as actor_net
from nablapo.policy import load
from nablapo.policy.spec import FORMAT, flat_params


@pytest.mark.parametrize("tail,act,norm,init,inorm", [(0, "elu", "none", "orthogonal", False),
                                                       (3, "elu", "none", "orthogonal", False),
                                                       (3, "silu", "ln1p", "mup", False), (0, "silu", "ln", "mup", False),
                                                       (3, "elu", "rms", "orthogonal", False),
                                                       (3, "elu", "none", "orthogonal", True)])
def test_loader_matches_actor(tmp_path, tail, act, norm, init, inorm):
    spec = actor_net.ActorSpec("enc_dec", hist_dim=12, goal_dim=9, action_dim=4, hidden=(32, 16), latent=5,
                               decoder_tail=tail, precision="fp32", activation=act, norm=norm, init=init,
                               out_scale=0.5, input_norm=inorm, input_norm_eps=1e-5)
    params = actor_net.init(jax.random.PRNGKey(3), spec)
    params = jax.tree_util.tree_map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(4), x.shape), params)
    if inorm:
        params["obs_norm"] = (jnp.linspace(-1.0, 1.0, 21), jnp.linspace(0.5, 3.0, 21))
    apply = actor_net.make(spec)[0]
    np.savez(tmp_path / "actor.npz", **flat_params(params))
    pspec = {"format": FORMAT, "task": {"name": "test", "version": 1},
             "control": {"action_mode": "absolute", "action_origin": [0.1] * 4, "action_scale": [0.5] * 4},
             "observation": {"hist_dim": 12, "goal_dim": 9},
             "network": {"family": "enc_dec", "activation": act, "norm": norm, "decoder_tail": tail,
                         "input_norm": inorm, "input_norm_eps": 1e-5}}
    (tmp_path / "policy_spec.json").write_text(json.dumps(pspec))
    pol = load(tmp_path)
    rng = np.random.default_rng(0)
    h, g = rng.normal(size=(7, 12)).astype(np.float32), rng.normal(size=(7, 9)).astype(np.float32)
    with jax.default_matmul_precision("highest"):
        ref = np.asarray(apply(params, h, g))
    np.testing.assert_allclose(pol.act(h, g), ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(pol.targets(np.ones(4, np.float32)), [0.6] * 4)


def test_loader_mlp_family(tmp_path):
    spec = actor_net.ActorSpec("mlp", hist_dim=5, goal_dim=0, action_dim=2, hidden=(16, 16), activation="silu",
                               init="he", input_norm=True, precision="fp32", out_scale=1.0)
    params = actor_net.init(jax.random.PRNGKey(0), spec)
    params["obs_norm"] = (jnp.arange(5.0), jnp.full(5, 4.0))
    apply = actor_net.make(spec)[0]
    np.savez(tmp_path / "actor.npz", **flat_params(params))
    pspec = {"format": FORMAT, "task": {"name": "bench", "version": 1},
             "control": {"action_mode": "normalized", "control_range": [[-2.0, -1.0], [2.0, 1.0]]},
             "observation": {"hist_dim": 5, "goal_dim": 0},
             "network": {"family": "mlp", "activation": "silu", "norm": "none", "input_norm": True,
                         "input_norm_eps": 1e-8}}
    (tmp_path / "policy_spec.json").write_text(json.dumps(pspec))
    pol = load(tmp_path)
    h = np.random.default_rng(1).normal(size=(4, 5)).astype(np.float32)
    g = np.zeros((4, 0), np.float32)
    with jax.default_matmul_precision("highest"):
        ref = np.asarray(apply(params, h, g))
    np.testing.assert_allclose(pol.act(h, g), ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(pol.targets(np.array([0.5, 2.0])), [1.0, 1.0])


def test_loader_mlp_experts(tmp_path):
    spec = actor_net.ActorSpec("mlp", hist_dim=5, goal_dim=3, action_dim=2, hidden=(16, 16), activation="silu",
                               norm="ln1p", init="mup", input_norm=True, precision="fp32", out_scale=0.5,
                               experts=3, router_hidden=12)
    params = actor_net.init(jax.random.PRNGKey(7), spec)
    params = jax.tree_util.tree_map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(8), x.shape), params)
    params["obs_norm"] = (jnp.linspace(-1.0, 1.0, 8), jnp.linspace(0.5, 2.0, 8))
    apply = actor_net.make(spec)[0]
    np.savez(tmp_path / "actor.npz", **flat_params(params))
    pspec = {"format": FORMAT, "task": {"name": "moe", "version": 1},
             "control": {"action_mode": "absolute", "action_origin": [0.0, 0.0], "action_scale": [1.0, 1.0]},
             "observation": {"hist_dim": 5, "goal_dim": 3},
             "network": {"family": "mlp", "activation": "silu", "norm": "ln1p", "input_norm": True,
                         "input_norm_eps": 1e-8, "experts": 3, "router_hidden": 12}}
    (tmp_path / "policy_spec.json").write_text(json.dumps(pspec))
    pol = load(tmp_path)
    rng = np.random.default_rng(2)
    h = rng.normal(size=(6, 5)).astype(np.float32)
    g = rng.normal(size=(6, 3)).astype(np.float32)
    with jax.default_matmul_precision("highest"):
        ref = np.asarray(apply(params, h, g))
    np.testing.assert_allclose(pol.act(h, g), ref, rtol=1e-5, atol=1e-6)
