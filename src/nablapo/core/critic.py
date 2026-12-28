"""The critic: TD(lambda) targets from the windows, its minibatch fit, and the running normaliser of its input."""

import jax
import jax.numpy as jnp
import optax

from ..nets.critic import symlog, twohot_bins


def init_norm(dim):
    """(mean, var, count) of a running normaliser."""
    return (jnp.zeros(dim), jnp.ones(dim), jnp.array(1e-4))


def normalize(norm, x, eps=1e-5):
    """(x - mean) / sqrt(var + eps), clipped to [-10, 10]."""
    return jnp.clip((x - norm[0]) / jnp.sqrt(norm[1] + eps), -10.0, 10.0)


def update_norm(norm, x, rate, kind="ema", dp_axis=None):
    """Running mean / variance of x (rows): ema with update rate `rate`, or count = the exact running statistics of
    all rows so far (non-finite entries count as 0)."""
    m0, v0, c0 = norm
    if dp_axis is not None:
        if kind == "count":
            x = jnp.where(jnp.isfinite(x), x, 0.0)
            bc = jax.lax.psum(jnp.asarray(x.shape[0], dtype=m0.dtype), dp_axis)
            s = jax.lax.psum(jnp.sum(x, 0), dp_axis)
            sq = jax.lax.psum(jnp.sum(x ** 2, 0), dp_axis)
            bm = s / jnp.maximum(bc, 1.0)
            bv = jnp.maximum(sq / jnp.maximum(bc, 1.0) - bm ** 2, 0.0)
            tot = c0 + bc
            d = bm - m0
            return (m0 + d * bc / tot, (v0 * c0 + bv * bc + d ** 2 * c0 * bc / tot) / tot, tot)
        mean = jax.lax.pmean(x.mean(0), dp_axis)
        sq = jax.lax.pmean((x ** 2).mean(0), dp_axis)
        return ((1 - rate) * m0 + rate * mean, (1 - rate) * v0 + rate * jnp.maximum(sq - mean ** 2, 1e-6), c0)
    if kind == "count":
        x = jnp.where(jnp.isfinite(x), x, 0.0)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        tot = c0 + bc
        d = bm - m0
        return (m0 + d * bc / tot, (v0 * c0 + bv * bc + d ** 2 * c0 * bc / tot) / tot, tot)
    mean, sq = x.mean(0), (x ** 2).mean(0)
    return ((1 - rate) * m0 + rate * mean, (1 - rate) * v0 + rate * jnp.maximum(sq - mean ** 2, 1e-6), c0)


def td_lambda(r, term, done, v2, gamma, lam):
    """lambda-returns of (H, N) windows; v2 is the bootstrap value of the pre-reset next state of each step."""
    def back(g_next, x):
        r_t, term_t, done_t, v2_t = x
        boot = (1 - lam) * v2_t + lam * jnp.where(done_t, v2_t, g_next)
        g = r_t + gamma * (1.0 - term_t) * boot
        return g, g
    _, g = jax.lax.scan(back, v2[-1], (r, term.astype(r.dtype), done, v2), reverse=True)
    return g


def make_fit(cfg, gamma, critic_apply, opt, critic_raw=None, bf16_x=False, dp_axis=None):
    eps = cfg.norm_eps
    loss_kind = getattr(cfg, "loss", "mse")
    raw_apply = critic_apply if critic_raw is None else critic_raw
    grid = twohot_bins(cfg.bins, cfg.symlog_bound) if loss_kind == "twohot" else None
    step = float(grid[-1] - grid[0]) / (cfg.bins - 1) if grid is not None else 1.0
    """fit(critic, opt_state, cnorm, outs, key) -> (critic, opt_state, loss, targets, [mse before, after, explained
    variance before, after]): cfg.epochs x cfg.minibatches Adam steps on the window's TD(lambda) targets, fit on the
    pre- or post-transition critic input (cfg.state)."""

    late, guard = bool(cfg.epochs_late), cfg.skip_loss > 0
    if late:
        assert 1 <= cfg.epochs_late[0] <= cfg.epochs, "learner.critic.epochs_late: 1 <= E <= epochs"

    def fit(critic, st, cnorm, outs, key, ep_live=None, eval_fit=True):
        """ep_live: with cfg.epochs_late the live epoch count (int32 scalar; epochs >= it are skipped).
        eval_fit: Python bool (a static argument of the jitted update); False skips the two logging-only quality()
        passes."""
        c_in, st_in = critic, st
        tgt = td_lambda(outs["r"], outs["term"], outs["done"], outs["v2"], gamma, cfg.lam)
        xs = outs["cobs_pre" if cfg.state == "pre" else "cobs"]
        x = normalize(cnorm, xs.reshape(-1, xs.shape[-1]), eps)
        if bf16_x:
            x = x.astype(jnp.bfloat16)
        y = tgt.reshape(-1)
        # multi_head: the head of each row, the group of the state that it is the value of
        grp = outs["group" if cfg.state == "pre" else "group_post"].reshape(-1) if cfg.multi_head else None
        pick = lambda i: None if grp is None else grp[i]  # noqa: E731
        m = x.shape[0]
        mb = m // cfg.minibatches

        def quality(c, x, y, grp):  # in minibatch-sized chunks: one pass over every sample at once can exceed GPU memory
            k = cfg.minibatches
            full = mb * k
            rows = lambda g: None if g is None else g[:full].reshape(k, mb)  # noqa: E731
            se = jnp.sum(jax.lax.map(lambda xy: jnp.sum((critic_apply(c, xy[0], xy[2]) - xy[1]) ** 2),
                                     (x[:full].reshape(k, mb, -1), y[:full].reshape(k, mb), rows(grp))))
            if full < m:
                se = se + jnp.sum((critic_apply(c, x[full:], pick(slice(full, None))) - y[full:]) ** 2)
            mse = se / m
            if dp_axis is not None:
                mse = jax.lax.pmean(mse, dp_axis)
                ym = jax.lax.pmean(y.mean(), dp_axis)
                yv = jax.lax.pmean(jnp.mean((y - ym) ** 2), dp_axis)
                return jnp.stack([mse, 1.0 - mse / (yv + 1e-12)])
            return jnp.stack([mse, 1.0 - mse / (jnp.mean((y - y.mean()) ** 2) + 1e-12)])

        def logged(c):  # between barriers: compiled on its own, so the logged digits don't depend on the code around it
            if not eval_fit:
                return jnp.zeros(2, jnp.float32)
            return jax.lax.optimization_barrier(quality(*jax.lax.optimization_barrier((c, x, y, grp))))

        q0 = logged(critic)

        if loss_kind == "mse":
            def loss_fn(c, xb, yb, gb):
                return jnp.mean((critic_apply(c, xb, gb) - yb) ** 2)
        elif loss_kind == "symlog":
            def loss_fn(c, xb, yb, gb):
                return jnp.mean((raw_apply(c, xb, gb) - symlog(yb)) ** 2)
        elif loss_kind == "twohot":
            def loss_fn(c, xb, yb, gb):
                logits = raw_apply(c, xb, gb)
                z = jnp.clip(symlog(yb), grid[0], grid[-1])
                pos = (z - grid[0]) / step
                lo = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, cfg.bins - 2)
                hi = lo + 1
                w_hi = jnp.clip(pos - lo, 0.0, 1.0)
                w_lo = 1.0 - w_hi
                logp = jax.nn.log_softmax(logits, axis=-1)
                idx = jnp.arange(logits.shape[0])
                return jnp.mean(-(w_lo * logp[idx, lo] + w_hi * logp[idx, hi]))
        else:
            raise ValueError(f"unknown critic loss {loss_kind!r}")

        def epoch(carry, k):
            perm = jax.random.permutation(k, m)

            def mini(carry, i):
                c, s = carry
                idx = jax.lax.dynamic_slice(perm, (i * mb,), (mb,))
                lb, g = jax.value_and_grad(loss_fn)(c, x[idx], y[idx], pick(idx))
                if dp_axis is not None:
                    g = jax.lax.pmean(g, dp_axis)
                    lb = jax.lax.pmean(lb, dp_axis)
                u, s = opt.update(g, s, c)
                return (optax.apply_updates(c, u), s), lb

            carry, ls = jax.lax.scan(mini, carry, jnp.arange(cfg.minibatches))
            return carry, ls.mean()

        if late:  # a skipped epoch: no compute; the integer step counts still advance by the minibatches
            adv = lambda s_: jax.tree_util.tree_map(  # noqa: E731
                lambda x: x + cfg.minibatches if (jnp.issubdtype(x.dtype, jnp.integer) and x.ndim == 0) else x, s_)
            epoch_full = epoch

            def epoch(carry, ke):  # noqa: F811
                k, e = ke
                return jax.lax.cond(e < ep_live, lambda cs: epoch_full(cs, k),
                                    lambda cs: ((cs[0], adv(cs[1])), jnp.float32(jnp.nan)), carry)
            (critic, st), ls = jax.lax.scan(epoch, (critic, st), (jax.random.split(key, cfg.epochs),
                                                                  jnp.arange(cfg.epochs)))
            loss = jnp.nanmean(ls)
        else:
            (critic, st), ls = jax.lax.scan(epoch, (critic, st), jax.random.split(key, cfg.epochs))
            loss = ls.mean()
        if guard:  # skip and count: a non-finite or exploding fit is not applied (q[4] = 1 when skipped)
            fin = jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves((critic, st))
                                     if jnp.issubdtype(x.dtype, jnp.floating)]))
            ok = fin & (loss < cfg.skip_loss)
            critic = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), critic, c_in)
            st = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), st, st_in)
        q = jnp.concatenate([q0, logged(critic)])[jnp.array([0, 2, 1, 3])]
        if guard:
            q = jnp.concatenate([q, (~ok).astype(q.dtype)[None]])
        return critic, st, loss, tgt, q

    return fit
