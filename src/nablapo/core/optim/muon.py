"""Muon on the actor's hidden matrices (optax.contrib.muon) and the muP step multipliers."""

import jax
import optax

_NS_PREC = {"tf32": "tensorfloat32", "bfloat16": "tensorfloat32", "bf16": "BF16_BF16_F32", "fp32": "highest"}


def actor_dims(params):
    """Muon dimension numbers for an actor {"enc": layers, "dec": layers} or {"net": layers}: the hidden matrices (0 < i < last) of each
    MLP; first / last matrices, biases and normalisation parameters stay with Adam."""
    def mlp(layers):
        return [(optax.contrib.MuonDimensionNumbers(0, 1) if 0 < i < len(layers) - 1 else None,)
                + (None,) * (len(layers[i]) - 1) for i in range(len(layers))]
    return {k: (mlp(v) if k in ("enc", "dec", "net") else None) for k, v in params.items()}


def muon(lr, rms, b1=0.9, b2=0.95, beta=0.95, eps=1e-8, ns_precision="tf32"):
    """optax.contrib.muon with Adam (b1, b2, Nesterov) on the non-hidden parameters; the Muon step is scaled to RMS
    x lr (consistent_rms). ns_precision controls the matmul precision used inside Newton-Schulz orthogonalisation."""
    base = optax.contrib.muon(lr, adam_learning_rate=lr, beta=beta, adam_b1=b1, adam_b2=b2, eps=eps,
                              consistent_rms=rms, muon_weight_dimension_numbers=actor_dims)
    p = _NS_PREC[ns_precision]
    if p == "highest":
        return base

    def update(g, st, params=None):
        with jax.default_matmul_precision(p):
            return base.update(g, st, params)

    return optax.GradientTransformation(base.init, update)


def _mup_layers(u, base, muon_hidden):
    last = len(u) - 1

    def m(i, x):
        if i == 0 or (muon_hidden and i < last):
            return x
        return x * (base / x.shape[0])
    return [tuple(m(i, x) if j == 0 else x for j, x in enumerate(layer)) for i, layer in enumerate(u)]


def mup_scale(base, muon_hidden, keys=None):
    """muP step multipliers on updates: per MLP, the input matrix x1, hidden matrices x base / fan_in (x1 when Muon
    handles them), the output matrix x base / fan_in; biases and normalisation parameters x1. keys: the MLPs of a dict
    of MLPs (the actor); None: the updates are one MLP (the critic)."""
    def update(u, st, params=None):
        del params
        if keys is None:
            return _mup_layers(u, base, muon_hidden), st
        u = dict(u)
        for k in keys:
            if k in u:
                u[k] = _mup_layers(u[k], base, muon_hidden)
        if "lstm" in u:  # the recurrent kernel is a hidden matrix stepped by Adam
            wx, wh, b = u["lstm"]
            u["lstm"] = (wx, wh * (base / wh.shape[0]), b)
        return u, st
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)
