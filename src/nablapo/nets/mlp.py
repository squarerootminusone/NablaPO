"""Multilayer perceptrons: initialisation (orthogonal or muP), hidden activation, optional pre-activation
normalisation of the hidden layers, and the matmul precision of their products.

A layer is (W, b) or, with a hidden-layer normalisation, (W, b, gain, bias). The last layer never has a
normalisation or activation.
"""

import jax
import jax.numpy as jnp
import numpy as np

PRECISIONS = {"tf32": "tensorfloat32", "fp32": "highest", "default": None, "bf16x": None}
ACTIVATIONS = {"elu": jax.nn.elu, "silu": jax.nn.silu}
NORMS = ("none", "ln", "ln1p", "rms")


def mlp_init(key, sizes, out_scale=1.0, init="orthogonal", norm="none"):
    """[(W, b[, g, beta])] for layer widths `sizes`. init: orthogonal (gain sqrt(2), every matrix), mup (input matrix
    He normal, variance 2/fan_in; the other matrices LeCun normal, variance 1/fan_in; both truncated normals) or he
    (every matrix a plain normal with variance 2/fan_in). The last matrix is scaled by out_scale (0: zero init).
    Biases 0; normalisation gains 1, biases 0."""
    kinds = {"orthogonal": ("orthogonal",) * 3, "mup": ("he", "lecun", "lecun"),
             "he": ("he_plain", "he_plain", "he_plain")}[init]
    fns = {"orthogonal": jax.nn.initializers.orthogonal(np.sqrt(2.0)), "he": jax.nn.initializers.he_normal(),
           "lecun": jax.nn.initializers.lecun_normal(),
           "he_plain": lambda k, shape: jax.random.normal(k, shape) * np.sqrt(2.0 / shape[0])}
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    last = len(sizes) - 2
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        w = fns[kinds[0] if i == 0 else (kinds[2] if i == last else kinds[1])](k, (n_in, n_out))
        if i == last:
            w = w * out_scale
        layer = (w, jnp.zeros(n_out))
        if norm != "none" and i < last:
            layer = layer + (jnp.ones(n_out), jnp.zeros(n_out))
        params.append(layer)
    return params


def normalize_hidden(h, g, beta, kind, eps=1e-5):
    """Pre-activation normalisation in fp32: ln (two-pass mean and variance), ln1p (one-pass statistics,
    var = E[h^2] - E[h]^2), rms (h / sqrt(E[h^2] + eps), no mean subtraction); then gain and bias."""
    if kind == "rms":
        return h * jax.lax.rsqrt(jnp.square(h).mean(-1, keepdims=True) + eps) * g + beta
    mu = h.mean(-1, keepdims=True)
    if kind == "ln1p":
        var = jnp.maximum(jnp.square(h).mean(-1, keepdims=True) - jnp.square(mu), 0.0)
    else:
        var = jnp.square(h - mu).mean(-1, keepdims=True)
    return (h - mu) * jax.lax.rsqrt(var + eps) * g + beta


def _linear(x, w, b, precision):
    if precision == "bf16x":  # bf16 operands and bf16 product (fp32 accumulation inside the GEMM), fp32 bias
        h = jnp.dot(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), preferred_element_type=jnp.bfloat16)
        return h.astype(jnp.float32) + b
    return x @ w + b


def mlp_apply(params, x, act="elu", norm="none", precision="default"):
    """The activation after every layer but the last; with norm != none, layers carrying (g, beta) are normalised
    before their activation. precision bf16x: bf16 matrix products (their backward GEMMs then run on bf16 cotangents);
    the tf32 / fp32 settings are applied by with_precision around the whole network."""
    f = ACTIVATIONS[act]
    n = len(params)
    for i, layer in enumerate(params):
        h = _linear(x, layer[0], layer[1], precision)
        if i < n - 1:
            if len(layer) == 4:
                h = normalize_hidden(h, layer[2], layer[3], norm)
            h = f(h)
        x = h
    return x


def with_precision(precision, f):
    """f run under jax.default_matmul_precision(PRECISIONS[precision]) (no change for "default" and "bf16x")."""
    p = PRECISIONS[precision]
    if p is None:
        return f

    def g(*args):
        with jax.default_matmul_precision(p):
            return f(*args)
    return g
