"""NumPy inference loader of released policies (a directory with actor.npz and policy_spec.json). Needs NumPy only:
no JAX, no simulator, no training config."""

import json
from pathlib import Path

import numpy as np

from .spec import FORMAT


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _norm(h, g, beta, kind, eps=1e-5):
    if kind == "rms":
        return h / np.sqrt(np.square(h).mean(-1, keepdims=True) + eps) * g + beta
    mu = h.mean(-1, keepdims=True)
    if kind == "ln1p":
        var = np.maximum(np.square(h).mean(-1, keepdims=True) - np.square(mu), 0.0)
    else:
        var = np.square(h - mu).mean(-1, keepdims=True)
    return (h - mu) / np.sqrt(var + eps) * g + beta


def _mlp(layers, x, act=_elu, norm="none"):
    for layer in layers[:-1]:
        h = x @ layer[0] + layer[1]
        if len(layer) == 4:
            h = _norm(h, layer[2], layer[3], norm)
        x = act(h)
    w, b = layers[-1][:2]
    return x @ w + b


class Policy:
    """act(history, goal) -> action; targets(action, base=None) -> joint setpoints."""

    def __init__(self, spec, params):
        if spec.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} policy: {spec.get('format')!r}")
        self.spec = spec
        net = spec["network"]
        if net["family"] not in ("enc_dec", "mlp") or net.get("activation", "elu") not in ("elu", "silu"):
            raise ValueError(f"unsupported network {net['family']}/{net.get('activation')}")
        self.activation = net.get("activation", "elu")
        self.norm = net.get("norm", "none")

        def layers(part):
            n = len({k.split("/")[1] for k in params if k.startswith(part + "/")})
            return [tuple(params[f"{part}/{i}/{nm}"].astype(np.float32) for nm in ("w", "b", "g", "beta")
                          if f"{part}/{i}/{nm}" in params) for i in range(n)]

        self.family = net["family"]
        self.obs_norm = (params["obs_norm/mean"].astype(np.float32), params["obs_norm/var"].astype(np.float32)) \
            if net.get("input_norm") else None
        self.norm_eps = float(net.get("input_norm_eps", 1e-8))
        self.experts = int(net.get("experts", 1))
        if self.family == "mlp":
            if self.experts > 1:
                self.net_experts = layers("experts")
                self.gate = layers("gate")
            else:
                self.net = layers("net")
            self.output = net.get("output") or ("tanh" if spec.get("control", {}).get("output") == "tanh" else "none")
        else:
            self.enc, self.dec = layers("enc"), layers("dec")
        self.tail = int(net.get("decoder_tail", 0))
        obs = spec["observation"]
        self.hist_dim, self.goal_dim = int(obs["hist_dim"]), int(obs["goal_dim"])
        c = spec.get("control", {})
        self.action_scale = np.asarray(c.get("action_scale", 1.0), np.float32)
        self.action_origin = np.asarray(c.get("action_origin", 0.0), np.float32)
        self.action_mode = c.get("action_mode", "absolute")
        rng = c.get("control_range")
        self.ctrl_lo, self.ctrl_hi = (np.asarray(rng[0], np.float32), np.asarray(rng[1], np.float32)) if rng \
            else (None, None)

    def act(self, history, goal):
        """history (..., hist_dim), goal (..., goal_dim) -> action (..., action_dim), float32."""
        h = np.asarray(history, np.float32)
        g = np.asarray(goal, np.float32)
        assert h.shape[-1] == self.hist_dim and g.shape[-1] == self.goal_dim, (h.shape, g.shape)
        k = self.tail
        act = _silu if self.activation == "silu" else _elu
        if self.obs_norm is not None:
            x = np.clip((np.concatenate([h, g], -1) - self.obs_norm[0]) / np.sqrt(self.obs_norm[1] + self.norm_eps),
                        -10.0, 10.0)
            h, g = x[..., :self.hist_dim], x[..., self.hist_dim:]
        if self.family == "mlp":
            x = np.concatenate([h, g], -1)
            if self.experts > 1:
                logits = _mlp(self.gate, x, act, "none")
                logits = logits - logits.max(-1, keepdims=True)
                w = np.exp(logits)
                w = w / w.sum(-1, keepdims=True)
                ys = [_mlp([tuple(t[e] for t in layer) for layer in self.net_experts], x, act, self.norm)
                      for e in range(self.experts)]
                y = np.einsum("e...a,...e->...a", np.stack(ys, 0), w)
            else:
                y = _mlp(self.net, x, act, self.norm)
            return np.tanh(y) if self.output == "tanh" else y
        z = np.tanh(_mlp(self.enc, g[..., :-k] if k else g, act, self.norm))
        x = np.concatenate([z, h] + ([g[..., -k:]] if k else []), -1)
        return _mlp(self.dec, x, act, self.norm)

    def targets(self, action, base=None):
        """Joint setpoints: origin + scale x action (absolute actions) or base + scale x action (residual actions,
        base = the next reference frame's joint angles), clipped to the control range."""
        if self.action_mode == "normalized":  # policy units [-1, 1] mapped onto the control range
            a = np.clip(action, -1.0, 1.0)
            if self.ctrl_lo is None or (np.all(self.ctrl_lo == -1.0) and np.all(self.ctrl_hi == 1.0)):
                return a  # the control range is the policy range: no arithmetic
            return self.ctrl_lo + (a + 1.0) * 0.5 * (self.ctrl_hi - self.ctrl_lo)
        if self.action_mode == "residual":
            if base is None:
                raise ValueError("residual actions: pass base (the next reference frame's joint angles)")
            q = np.asarray(base, np.float32) + self.action_scale * action
        else:
            q = self.action_origin + self.action_scale * action
        return np.clip(q, self.ctrl_lo, self.ctrl_hi) if self.ctrl_lo is not None else q


def load(directory):
    """The Policy of a release directory (actor.npz + policy_spec.json)."""
    d = Path(directory)
    spec = json.loads((d / "policy_spec.json").read_text())
    with np.load(d / "actor.npz") as z:
        params = {k: z[k] for k in z.files}
    return Policy(spec, params)
