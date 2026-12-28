"""PODS-style action targets: a_t + eta dJ/da_t from each window's action gradients (clipped per sample to the batch
median), eta set by a target RMS step in task action units, and M regression minibatch steps over the last K windows."""

import jax
import jax.numpy as jnp
import optax

from .schedules import cosine_fraction
from .windows import group_median


def init_buffer(cfg, horizon, n, hist_dim, goal_dim, nu, opt_state, it0=0, recurrent=False):
    """Ring buffer of the last cfg.windows windows' (history, goal, target, weight; with the mirror loss its row
    weight), the regression optimizer state and the update counter of the step schedule."""
    k = cfg.windows
    buf = dict(hist=jnp.zeros((k, horizon, n, hist_dim), jnp.bfloat16),
               goal=jnp.zeros((k, horizon, n, goal_dim), jnp.bfloat16),
               tgt=jnp.zeros((k, horizon, n, nu)), w=jnp.zeros((k, horizon, n)),
               count=jnp.int32(0), it=jnp.int32(it0), opt=opt_state)
    if cfg.mirror_loss > 0:
        buf["symw"] = jnp.zeros((k, horizon, n))
    if cfg.adapt:
        buf["lr_mult"] = jnp.float32(1.0)
    if recurrent:
        buf["fresh"] = jnp.zeros((k, horizon, n), bool)
    return buf


def adapt_rate(cfg, buf, change, warmup):
    """learner.targets.adapt: the multiplier of the next update's regression learning rate."""
    lo, hi = cfg.adapt
    m = buf["lr_mult"]
    m2 = jnp.where(change > hi, m / 1.5, jnp.where(change < lo, m * 1.5, m))
    m2 = jnp.clip(m2, cfg.adapt_range[0], cfg.adapt_range[1])
    return {**buf, "lr_mult": jnp.where(buf["it"] > warmup, m2, m)}


def phased_schedule(base, steps_early, steps):
    """learner.targets.steps_early = (M2, U): the regression learning rate at optimizer step count c with M2 steps per
    update before update U and `steps` after: the update index u = c / M2 for c < M2 U, else U + (c - M2 U) / steps,
    and the schedule `base` (counted in optimizer steps at `steps` per update) at u x steps."""
    m2, hold = steps_early
    if not callable(base):
        return base

    def f(count):
        u = jnp.where(count < m2 * hold, count / m2, hold + (count - m2 * hold) / steps)
        return base(u * steps)
    return f


def update_rms_clip(u, st, k, lr_fn, lr0):
    """Each tensor of the update u scaled so its RMS is <= k x the learning rate of the step just taken (lr_fn at the
    optimizer state's schedule count - 1; lr0 for a constant rate)."""
    cnt = [x.count for x in jax.tree_util.tree_leaves(st, is_leaf=lambda x: isinstance(x, optax.ScaleByScheduleState))
           if isinstance(x, optax.ScaleByScheduleState)]
    lr_t = lr_fn(cnt[0] - 1) if (callable(lr_fn) and cnt) else lr0
    cap = k * lr_t
    return jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, cap / (jnp.sqrt(jnp.mean(x ** 2)) + 1e-30)), u)


def make_update(cfg, horizon, n, cot_clip, decay_steps, action_scale, actor_apply, opt, decay_start=0, mirror=None,
                n_groups=1, lr_fn=None, limits=None, sequence=None, mlp_raw=None, dp_axis=None, dp_n=1):
    """sequence: a recurrent actor's nets.actor.make_lstm sequence function: the regression runs the memory over whole
    windows (cfg.batch // horizon of them per step) from the memory recorded at the window's start.
    mirror: the task's Mirror (hist, goal, action maps) when cfg.mirror_loss > 0; n_groups: the task's row groups
    (outs["group"], learner.window.group_stats); lr_fn: the regression optimizer's learning-rate schedule (for
    cfg.update_rms_clip); limits: (lo, hi) the task's setpoint range in action units (cfg.clip_to_range; the window
    records each row's shift as outs["a_shift"] for residual actions)."""
    kappa = cot_clip if cfg.clip < 0 else cfg.clip
    bound = cfg.action_bound
    sym = cfg.mirror_loss
    assert sym <= 0 or mirror is not None, "learner.targets.mirror_loss needs a task with TaskEnv.mirror"
    assert sequence is None or sym <= 0, "learner.targets.mirror_loss: not with a recurrent actor"
    assert not cfg.clip_to_range or (limits is not None and bound <= 0), \
        "learner.targets.clip_to_range: a task with TaskEnv.action_limits, not with action_bound"
    """update(actor, buf, grad_a, outs, key, steps=None) -> (actor, buf, mean regression loss, stats). grad_a: dJ/da_t
    of the window (H, n, nu), as the gradient of -J (so the ascent direction is -grad_a); steps: regression steps of
    this program (default cfg.steps)."""

    def update(actor, buf, grad_a, outs, key, steps=None):
        if cfg.anchor > 0:  # the anchor: the actor itself until anchor_start, then a moving average of it
            lag = buf["it"] >= cfg.anchor_start
            d_ = cfg.anchor_decay
            buf = {**buf, "anchor": jax.tree_util.tree_map(
                lambda an, ac: jnp.where(lag, d_ * an + (1.0 - d_) * ac, ac).astype(an.dtype), buf["anchor"], actor)}
        delta = cfg.step_rms
        if cfg.step_floor < 1.0 and decay_steps > 0:
            delta = delta * cosine_fraction(buf["it"], decay_steps, cfg.step_floor, decay_start)
        g = -grad_a
        nonfin = jnp.any(~jnp.isfinite(g), -1)
        g = jnp.where(jnp.isfinite(g), g, 0.0)
        nrm = jnp.sqrt(jnp.sum(g ** 2, -1))
        live = nrm > 0
        grp = outs.get("group")  # (H, n) row groups (learner.window.group_stats)
        med_raw = jnp.nanmedian(jnp.where(live, nrm, jnp.nan))
        if dp_axis is not None:
            med_raw = jax.lax.pmean(med_raw, dp_axis)
        sc = jnp.ones_like(nrm)
        if kappa > 0:
            if grp is None:
                thr = kappa * med_raw
            else:
                thr = kappa * group_median(nrm.reshape(-1), live.reshape(-1), grp.reshape(-1),
                                           n_groups).reshape(nrm.shape)
                if dp_axis is not None:
                    thr = jax.lax.pmean(thr, dp_axis)
            thr = jnp.where(jnp.isfinite(thr), thr, jnp.inf)
            sc = jnp.minimum(1.0, thr / (nrm + 1e-30))
            g = g * sc[..., None]
        cl = live & (sc < 1.0)
        nlive = jnp.maximum(jnp.sum(live), 1)
        # [share of live rows clipped, mean shrink over live rows, share above 100 x the median, rows zeroed]
        stats = jnp.stack([jnp.sum(cl) / nlive, jnp.sum(jnp.where(live, 1.0 - sc, 0.0)) / nlive,
                           jnp.sum(live & (nrm > 100.0 * med_raw)) / nlive, jnp.sum(nonfin).astype(g.dtype)])
        if dp_axis is not None:
            stats = jnp.concatenate([jax.lax.pmean(stats[:3], dp_axis), jax.lax.psum(stats[3:], dp_axis)])
        s2 = action_scale ** 2
        if grp is None:
            ss = jnp.sum(jnp.where(live[..., None], g ** 2 * s2, 0.0))
            cnt = jnp.maximum(jnp.sum(live), 1).astype(g.dtype) * g.shape[-1]
            if dp_axis is not None:
                ss = jax.lax.psum(ss, dp_axis)
                cnt = jax.lax.psum(cnt, dp_axis)
            eta = delta / jnp.sqrt(ss / cnt + 1e-30)
        else:  # the step RMS of each group's rows
            rs = jnp.sum(jnp.where(live[..., None], g ** 2 * s2, 0.0), -1)
            eta = jnp.zeros_like(nrm)
            for k_ in range(n_groups):
                m = grp == k_
                ss_k = jnp.sum(jnp.where(m, rs, 0.0))
                cnt = jnp.maximum(jnp.sum(live & m), 1).astype(g.dtype) * g.shape[-1]
                if dp_axis is not None:
                    ss_k = jax.lax.psum(ss_k, dp_axis)
                    cnt = jax.lax.psum(cnt, dp_axis)
                eta = jnp.where(m, delta / jnp.sqrt(ss_k / cnt + 1e-30), eta)
            eta = eta[..., None]
        a_pi = outs["a_pi"]
        w_rows = live
        if bound > 0:  # step from the applied action; targets inside the range; saturated rows regress to it
            tgt = jnp.clip(jnp.clip(a_pi, -bound, bound) + eta * g, -bound, bound)
            w_rows = live | jnp.any(jnp.abs(a_pi) > bound, -1)
        elif cfg.clip_to_range:  # the setpoint range in action units, moved by the row's shift (residual actions)
            sh = outs["a_shift"] if "a_shift" in outs else 0.0
            tgt = jnp.clip(a_pi + eta * g, limits[0] - sh, limits[1] - sh)
        else:
            tgt = a_pi + eta * g
        if cfg.anchor > 0:  # pull toward the anchor's actions at the same observations
            H_, n_ = a_pi.shape[0], a_pi.shape[1]
            hf = outs["hist"].reshape(H_ * n_, -1).astype(jnp.float32)
            gf = outs["goal"].reshape(H_ * n_, -1).astype(jnp.float32)
            a_an = jax.lax.stop_gradient(actor_apply(buf["anchor"], hf, gf))[:, :a_pi.shape[-1]].reshape(a_pi.shape)
            tgt = tgt + cfg.anchor * (a_an - a_pi)
            if bound > 0:
                tgt = jnp.clip(tgt, -bound, bound)
            elif cfg.clip_to_range:  # (back inside the setpoint range after the pull)
                sh = outs["a_shift"] if "a_shift" in outs else 0.0
                tgt = jnp.clip(tgt, limits[0] - sh, limits[1] - sh)
            stats = jnp.concatenate([stats, jnp.sqrt(jnp.mean(((a_an - a_pi) * action_scale) ** 2))[None]])
        if cfg.windows == 1:
            buf = {**buf, "hist": outs["hist"][None], "goal": outs["goal"][None],
                   "tgt": tgt[None], "w": w_rows.astype(g.dtype)[None],
                   "count": buf["count"] + 1, "it": buf["it"] + 1}
            if sym > 0:
                buf["symw"] = outs["symw"][None]
            if sequence is not None:
                buf["fresh"] = jnp.zeros((1, horizon, n), bool).at[0, 1:].set(outs["done"][:-1])
        else:
            j = buf["count"] % cfg.windows
            buf = {**buf, "hist": buf["hist"].at[j].set(outs["hist"]), "goal": buf["goal"].at[j].set(outs["goal"]),
                   "tgt": buf["tgt"].at[j].set(tgt), "w": buf["w"].at[j].set(w_rows.astype(g.dtype)),
                   "count": buf["count"] + 1, "it": buf["it"] + 1}
            if sym > 0:
                buf["symw"] = buf["symw"].at[j].set(outs["symw"])
            if sequence is not None:  # the steps that start an episode inside the window
                buf["fresh"] = buf["fresh"].at[j, 1:].set(outs["done"][:-1])
        nfill = jnp.minimum(buf["count"], cfg.windows)
        n_avail = nfill * horizon * n
        if sequence is None:
            n_tot = cfg.windows * horizon * n
            h_flat = buf["hist"].reshape(n_tot, buf["hist"].shape[-1])
            g_flat = buf["goal"].reshape(n_tot, buf["goal"].shape[-1])
            tgt_flat = buf["tgt"].reshape(n_tot, buf["tgt"].shape[-1])
            w_flat = buf["w"].reshape(n_tot)
            symw_flat = buf["symw"].reshape(n_tot) if sym > 0 else None
            if mlp_raw is not None:
                mlp_fn, norm_eps, bf16_in = mlp_raw
                mean, var = jax.lax.stop_gradient(actor["obs_norm"])
                h_norm = jnp.clip((h_flat.astype(jnp.float32) - mean) * jax.lax.rsqrt(var + norm_eps), -10.0, 10.0)
                if bf16_in:
                    h_norm = h_norm.astype(jnp.bfloat16)

        b_loc = max(cfg.batch // dp_n, 1)

        def row_loss(err, w):
            """The rows' mean squared errors, averaged with weights w. The barrier gives the rows a kernel of their own:
            XLA otherwise computes them inside the sum over the rows, whose kernel runs on one block of the GPU."""
            return jnp.sum(w * jax.lax.optimization_barrier(jnp.mean(err ** 2, -1))) / jnp.maximum(jnp.sum(w), 1.0)

        def reg_seq(p, st, ka, kc):
            m = max(b_loc // horizon, 1)
            si = jax.random.randint(ka, (m,), 0, nfill)
            ei = jax.random.choice(kc, n, (m,), replace=m > n)
            take = lambda x: jnp.swapaxes(x[si, :, ei], 0, 1)  # noqa: E731 - (horizon, m, ...)
            ob, yb, wb, fr = take(buf["hist"]).astype(jnp.float32), take(buf["tgt"]), take(buf["w"]), take(buf["fresh"])
            m0 = buf["goal"][si, 0, ei].astype(jnp.float32)

            def lf(q):
                err = (sequence(q, ob, m0, fr) - yb) * action_scale
                return row_loss(err, wb)
            lb, gr = jax.value_and_grad(lf)(p)
            if dp_axis is not None:
                gr = jax.lax.pmean(gr, dp_axis)
                lb = jax.lax.pmean(lb, dp_axis)
            return step(p, st, gr), lb

        def step(p, st, gr):
            u, st = opt.update(gr, st, p)
            if cfg.update_rms_clip > 0:
                u = update_rms_clip(u, st, cfg.update_rms_clip, lr_fn, cfg.lr)
            if cfg.adapt:
                u = jax.tree_util.tree_map(lambda x: x * buf["lr_mult"], u)
            return optax.apply_updates(p, u), st

        def reg(carry, kk):
            p, st = carry
            if sequence is not None:
                ka, _, kc = jax.random.split(kk, 3)
                return reg_seq(p, st, ka, kc)
            idx = jax.random.randint(kk, (b_loc,), 0, n_avail)
            yb, wb = tgt_flat[idx], w_flat[idx]
            if mlp_raw is not None:
                hb = h_norm[idx]

                def lf(q):
                    out = mlp_fn(q["net"], hb)
                    err = (out - yb) * action_scale
                    return row_loss(err, wb)
            else:
                hb, gb = h_flat[idx].astype(jnp.float32), g_flat[idx].astype(jnp.float32)

                if sym > 0:  # one pass over both (two: XLA joins and splits them per layer)
                    hb, gb = (jnp.concatenate([x, m]) for x, m in ((hb, mirror.hist(hb)), (gb, mirror.goal(gb))))

                def lf(q):
                    out = actor_apply(q, hb, gb)
                    if sym > 0:
                        out, out_m = jnp.split(out, 2)
                    err = (out - yb) * action_scale
                    loss = row_loss(err, wb)
                    if sym > 0:  # pi(o) = M pi(M o); both sides get the gradient
                        ws = wb * symw_flat[idx]
                        d = (out - mirror.action(out_m)) * action_scale
                        loss = loss + sym * jnp.sum(ws * jnp.mean(d ** 2, -1)) / jnp.maximum(jnp.sum(ws), 1.0)
                    return loss

            lb, gr = jax.value_and_grad(lf)(p)
            if dp_axis is not None:
                gr = jax.lax.pmean(gr, dp_axis)
                lb = jax.lax.pmean(lb, dp_axis)
            return step(p, st, gr), lb

        (actor, st), ls = jax.lax.scan(reg, (actor, buf["opt"]), jax.random.split(key, steps or cfg.steps))
        return actor, {**buf, "opt": st}, jnp.mean(ls), stats

    return update
