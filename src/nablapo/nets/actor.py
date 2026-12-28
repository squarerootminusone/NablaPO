"""Actors. enc_dec: a goal encoder maps the static part of the goal to a latent code z = tanh(.), and a decoder maps
[z, history, goal tail] to the action; the goal tail (ObsLayout.decoder_tail entries at the end of the goal) bypasses
the encoder. mlp: one MLP on [history, goal]. With input_norm, [history, goal] is normalised by the running statistics
carried in the parameter "obs_norm" (not trained: the trainer writes them; for mlp actors the critic normaliser's
statistics, for enc_dec actors an EMA of the policy observations, learner.actor.input_ema)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .mlp import _linear, mlp_apply, mlp_init, normalize_hidden, with_precision


@dataclass(frozen=True)
class ActorSpec:
    """Static description of an actor (what policy_spec.json serialises as `network`)."""
    family: str            # "enc_dec", "mlp" or "lstm" (goal_dim = the memory [h, c]; `latent` LSTM units)
    hist_dim: int
    goal_dim: int
    action_dim: int
    hidden: tuple = (2048, 1024, 512, 256)
    latent: int = 32
    decoder_tail: int = 0
    out_scale: float = 0.01
    activation: str = "elu"
    precision: str = "tf32"
    init: str = "orthogonal"
    norm: str = "none"
    input_norm: bool = False       # [history, goal] normalised by p["obs_norm"]
    input_norm_eps: float = 1e-8
    experts: int = 1               # > 1: soft-gated MoE MLP (E parallel experts + continuous soft router)
    router_hidden: int = 64


def lstm_step(p, x, mem, precision):
    """One LSTM step: inputs x (n, d), memory mem = [h, c] (n, 2 units) -> the new memory."""
    (wx, wh, b), u = p, p[1].shape[0]
    h, c = mem[..., :u], mem[..., u:]
    i, f, g, o = jnp.split(_linear(x, wx, b, precision) + _linear(h, wh, 0.0, precision), 4, -1)
    c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
    return jnp.concatenate([jax.nn.sigmoid(o) * jnp.tanh(c), c], -1)


def init_lstm(key, spec):
    """Play2Perfect's actor: the LSTM on the normalised observation, layer norm on its output, then the MLP (hidden,
    output). Forget bias 1; input kernel LeCun normal, recurrent kernel orthogonal."""
    kx, kh, kn = jax.random.split(key, 3)
    u = spec.latent
    wh = jnp.concatenate([jax.nn.initializers.orthogonal()(k, (u, u)) for k in jax.random.split(kh, 4)], 1)
    return {"lstm": (jax.nn.initializers.lecun_normal()(kx, (spec.hist_dim, 4 * u)), wh,
                     jnp.zeros(4 * u).at[u:2 * u].set(1.0)),
            "lstm_norm": (jnp.ones(u), jnp.zeros(u)),
            "net": mlp_init(kn, [u, *spec.hidden, spec.action_dim], out_scale=spec.out_scale, init=spec.init,
                            norm=spec.norm)}


def make_lstm(spec):
    """(apply, sequence): apply(p, obs, mem) -> [action, new memory]; sequence(p, obs (T, n, d), mem (n, 2u), fresh
    (T, n) bool) -> actions (T, n, nu), the memory zeroed before the steps where fresh (an episode's first step)."""
    def norm_in(p, x):
        if not spec.input_norm:
            return x
        mean, var = jax.lax.stop_gradient(p["obs_norm"])
        return jnp.clip((x - mean) / jnp.sqrt(var + spec.input_norm_eps), -10.0, 10.0)

    def head(p, h):
        return mlp_apply(p["net"], normalize_hidden(h, *p["lstm_norm"], "ln"), spec.activation, spec.norm,
                         spec.precision)

    def apply(p, obs, mem):
        m2 = lstm_step(p["lstm"], norm_in(p, obs), mem, spec.precision)
        return jnp.concatenate([head(p, m2[..., :spec.latent]), m2], -1)

    def sequence(p, obs, mem, fresh):
        x = norm_in(p, obs)

        def body(m, xs):
            xt, fr = xs
            m = lstm_step(p["lstm"], xt, jnp.where(fr[:, None], 0.0, m), spec.precision)
            return m, m[..., :spec.latent]
        _, hs = jax.lax.scan(body, mem, (x, fresh))
        t, n = hs.shape[:2]
        return head(p, hs.reshape(t * n, -1)).reshape(t, n, -1)
    return with_precision(spec.precision, apply), with_precision(spec.precision, sequence)


def init(key, spec: ActorSpec):
    if spec.family == "lstm":
        p = init_lstm(key, spec)
        if spec.input_norm:
            p["obs_norm"] = (jnp.zeros(spec.hist_dim), jnp.ones(spec.hist_dim))
        return p
    if spec.family == "mlp":
        d = spec.hist_dim + spec.goal_dim
        if spec.experts > 1:
            ke, kg = jax.random.split(key)
            ekeys = jax.random.split(ke, spec.experts)
            exps = [mlp_init(k, [d, *spec.hidden, spec.action_dim], out_scale=spec.out_scale,
                             init=spec.init, norm=spec.norm) for k in ekeys]
            p = {
                "experts": jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, 0), *exps),
                "gate": mlp_init(kg, [d, spec.router_hidden, spec.experts], out_scale=0.01,
                                 init=spec.init, norm="none"),
            }
        else:
            p = {"net": mlp_init(key, [d, *spec.hidden, spec.action_dim],
                                 out_scale=spec.out_scale, init=spec.init, norm=spec.norm)}
        if spec.input_norm:
            p["obs_norm"] = (jnp.zeros(d), jnp.ones(d))
        return p
    assert spec.family == "enc_dec", spec.family
    ke, kd = jax.random.split(key)
    k = spec.decoder_tail
    p = dict(enc=mlp_init(ke, [spec.goal_dim - k, *spec.hidden, spec.latent], init=spec.init, norm=spec.norm),
             dec=mlp_init(kd, [spec.latent + spec.hist_dim + k, *spec.hidden, spec.action_dim],
                          out_scale=spec.out_scale, init=spec.init, norm=spec.norm))
    if spec.input_norm:
        d = spec.hist_dim + spec.goal_dim
        p["obs_norm"] = (jnp.zeros(d), jnp.ones(d))
    return p


def make(spec: ActorSpec):
    """(apply, encode, decode) for the spec, each under its matmul precision:
    apply(p, hist, goal) -> action; encode(p, goal_static) -> z; decode(p, z, hist, goal_tail) -> action (enc_dec
    only; None for mlp)."""
    mlp = lambda params, x: mlp_apply(params, x, spec.activation, spec.norm, spec.precision)  # noqa: E731
    w = lambda f: with_precision(spec.precision, f)  # noqa: E731
    if spec.family == "lstm":
        return make_lstm(spec)[0], None, None
    if spec.family == "mlp":
        def apply_mlp(p, hist, goal):
            x = jnp.concatenate([hist, goal], -1)
            if spec.input_norm:
                mean, var = jax.lax.stop_gradient(p["obs_norm"])
                x = jnp.clip((x - mean) / jnp.sqrt(var + spec.input_norm_eps), -10.0, 10.0)
            if spec.experts > 1:
                ye = jax.vmap(lambda ep: mlp(ep, x))(p["experts"])            # (E, ..., action_dim)
                g = jax.nn.softmax(mlp_apply(p["gate"], x, spec.activation, "none", spec.precision), axis=-1)
                return jnp.einsum("e...a,...e->...a", ye, g)
            return mlp(p["net"], x)
        return w(apply_mlp), None, None
    k = spec.decoder_tail

    def encode(p, goal_static):
        return jnp.tanh(mlp(p["enc"], goal_static))

    def decode(p, z, hist, tail):
        parts = [z, hist] + ([tail] if k else [])
        return mlp(p["dec"], jnp.concatenate(parts, -1))

    def apply(p, hist, goal):
        if spec.input_norm:
            mean, var = jax.lax.stop_gradient(p["obs_norm"])
            x = jnp.clip((jnp.concatenate([hist, goal], -1) - mean) / jnp.sqrt(var + spec.input_norm_eps), -10.0, 10.0)
            hist, goal = x[..., :hist.shape[-1]], x[..., hist.shape[-1]:]
        if k:
            return decode(p, encode(p, goal[..., :-k]), hist, goal[..., -k:])
        return decode(p, encode(p, goal), hist, None)

    return w(apply), w(encode), w(decode)
