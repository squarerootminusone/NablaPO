"""Opt-in Soft-MoE actor config schema and NumPy policy loader round-trip (pure CPU, no JAX required)."""

import json

import numpy as np

from nablapo.core.config import ActorConfig
from nablapo.policy import load
from nablapo.policy.spec import FORMAT, flat_params


def test_actor_config_experts_defaults():
    cfg = ActorConfig()
    assert cfg.experts == 1
    assert cfg.router_hidden == 64


def test_flat_params_and_numpy_policy_experts(tmp_path):
    rng = np.random.default_rng(0)
    d_in, d_h, d_out, E, d_r = 6, 8, 3, 3, 10
    actor = {
        "experts": [
            (rng.normal(size=(E, d_in, d_h)).astype(np.float32),
             rng.normal(size=(E, d_h)).astype(np.float32),
             np.ones((E, d_h), np.float32),
             np.zeros((E, d_h), np.float32)),
            (rng.normal(size=(E, d_h, d_out)).astype(np.float32),
             rng.normal(size=(E, d_out)).astype(np.float32)),
        ],
        "gate": [
            (rng.normal(size=(d_in, d_r)).astype(np.float32), rng.normal(size=(d_r,)).astype(np.float32)),
            (rng.normal(size=(d_r, E)).astype(np.float32), rng.normal(size=(E,)).astype(np.float32)),
        ],
        "obs_norm": (np.zeros(d_in, np.float32), np.ones(d_in, np.float32)),
    }
    flat = flat_params(actor)
    assert "experts/0/w" in flat and flat["experts/0/w"].shape == (E, d_in, d_h)
    assert "experts/1/b" in flat and "gate/0/w" in flat and "gate/1/b" in flat

    np.savez(tmp_path / "actor.npz", **flat)
    spec = {
        "format": FORMAT,
        "task": {"name": "moe_unit", "version": 1},
        "control": {"action_mode": "absolute", "action_origin": [0.0] * d_out, "action_scale": [1.0] * d_out},
        "observation": {"hist_dim": 4, "goal_dim": 2},
        "network": {"family": "mlp", "activation": "silu", "norm": "ln1p", "input_norm": True,
                    "input_norm_eps": 1e-8, "experts": E, "router_hidden": d_r},
    }
    (tmp_path / "policy_spec.json").write_text(json.dumps(spec))
    pol = load(tmp_path)
    h = rng.normal(size=(5, 4)).astype(np.float32)
    g = rng.normal(size=(5, 2)).astype(np.float32)
    y = pol.act(h, g)
    assert y.shape == (5, d_out) and np.all(np.isfinite(y))

    # Zeroing all router weights gives uniform 1/E mixture across experts.
    flat_u = {**flat, "gate/1/w": np.zeros_like(flat["gate/1/w"]), "gate/1/b": np.zeros_like(flat["gate/1/b"])}
    np.savez(tmp_path / "actor.npz", **flat_u)
    pol_u = load(tmp_path)
    y_u = pol_u.act(h, g)
    # Compare against average of single-expert MLPs
    single_ys = []
    for e in range(E):
        fe = {
            "net/0/w": flat["experts/0/w"][e], "net/0/b": flat["experts/0/b"][e],
            "net/0/g": flat["experts/0/g"][e], "net/0/beta": flat["experts/0/beta"][e],
            "net/1/w": flat["experts/1/w"][e], "net/1/b": flat["experts/1/b"][e],
            "obs_norm/mean": flat["obs_norm/mean"], "obs_norm/var": flat["obs_norm/var"],
        }
        d_e = tmp_path / f"e{e}"
        d_e.mkdir()
        np.savez(d_e / "actor.npz", **fe)
        spec_e = {**spec, "network": {**spec["network"], "experts": 1}}
        (d_e / "policy_spec.json").write_text(json.dumps(spec_e))
        single_ys.append(load(d_e).act(h, g))
    np.testing.assert_allclose(y_u, np.mean(single_ys, axis=0), rtol=1e-6, atol=1e-6)
