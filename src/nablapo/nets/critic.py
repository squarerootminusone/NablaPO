"""The critic: an MLP on the (normalised) critic observation (scalar MSE, symlog MSE, or two-hot symlog)."""

import jax
import jax.numpy as jnp

from .mlp import mlp_apply, mlp_init, with_precision


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(z):
    z = jnp.clip(z, -20.0, 20.0)
    return jnp.sign(z) * jnp.expm1(jnp.abs(z))


def twohot_bins(bins, bound):
    return jnp.linspace(-float(bound), float(bound), int(bins), dtype=jnp.float32)


def init(key, in_dim, hidden, init="orthogonal", norm="none", out_scale=1.0, out_dim=1):
    return mlp_init(key, [in_dim, *hidden, int(out_dim)], out_scale=out_scale, init=init, norm=norm)


def make(precision="tf32", activation="elu", norm="none", loss="mse", bins=101, symlog_bound=10.0, heads=1):
    """apply(params, x, g=None) -> (n,) scalar values in true return units; heads > 1 (learner.critic.multi_head): row
    i's value is the one of head g[i]."""
    raw = make_raw(precision, activation, norm, loss, bins, heads)
    if loss == "mse":
        return raw
    if loss == "symlog":
        return lambda p, x, g=None: symexp(raw(p, x, g))
    if loss == "twohot":
        grid = twohot_bins(bins, symlog_bound)

        def apply_twohot(p, x, g=None):
            probs = jax.nn.softmax(raw(p, x, g), axis=-1)
            return symexp(jnp.sum(probs * grid, axis=-1))

        return apply_twohot
    raise ValueError(f"unknown critic loss {loss!r}")


def make_raw(precision="tf32", activation="elu", norm="none", loss="mse", bins=101, heads=1):
    """raw_apply(params, x, g=None) -> (n,) for mse/symlog or (n, K) logits for twohot, of head g with heads > 1."""
    def raw(p, x, g=None):
        y = mlp_apply(p, x, activation, norm, precision)
        if heads > 1:
            y = y.reshape(y.shape[:-1] + (heads, -1))[jnp.arange(y.shape[0]), g]
        return y if loss == "twohot" else y[..., 0]
    return with_precision(precision, raw)
