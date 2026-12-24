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


def make(precision="tf32", activation="elu", norm="none", loss="mse", bins=101, symlog_bound=10.0):
    """apply(params, x) -> (n,) scalar values in true return units."""
    if loss == "mse":
        return with_precision(precision, lambda p, x: mlp_apply(p, x, activation, norm, precision)[..., 0])
    if loss == "symlog":
        return with_precision(precision, lambda p, x: symexp(mlp_apply(p, x, activation, norm, precision)[..., 0]))
    if loss == "twohot":
        grid = twohot_bins(bins, symlog_bound)

        def apply_twohot(p, x):
            logits = mlp_apply(p, x, activation, norm, precision)
            probs = jax.nn.softmax(logits, axis=-1)
            return symexp(jnp.sum(probs * grid, axis=-1))

        return with_precision(precision, apply_twohot)
    raise ValueError(f"unknown critic loss {loss!r}")


def make_raw(precision="tf32", activation="elu", norm="none", loss="mse"):
    """raw_apply(params, x) -> (n,) for mse/symlog or (n, K) logits for twohot."""
    if loss == "twohot":
        return with_precision(precision, lambda p, x: mlp_apply(p, x, activation, norm, precision))
    return with_precision(precision, lambda p, x: mlp_apply(p, x, activation, norm, precision)[..., 0])
