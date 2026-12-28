"""BPTT windows: H-step rollouts through the simulator from given start states, their discounted return with the
critic bootstrapped at the window end and at truncations (not at terminations), episode ends inside a window, and the
per-sample action-cotangent clip of the backward pass."""

import jax
import jax.numpy as jnp

from .tree import select


def batched(env, tables):
    """The task's per-env functions vmapped over a batch, with env bound to `tables`; "step" is the task's batched
    step (TaskEnv.batch_step) when it has one."""
    e = env.bind(tables)
    names = ("reset", "policy_obs", "critic_obs", "terminated", "truncated", "hazard_features", "reward", "restore")
    if getattr(e, "batched", False):  # a task whose functions act on whole batches
        f = {k: getattr(e, k) for k in names if hasattr(e, k)}
        f["step"] = e.batch_step
    else:
        f = {k: jax.vmap(getattr(e, k)) for k in names if hasattr(e, k)}
        f["step"] = e.batch_step if getattr(e, "batch_step", None) is not None else jax.vmap(e.step)
    f["env"] = e
    return f


def group_median(nrm, live, groups=None, n_groups=1):
    """Per row: the median of nrm over the live rows (of the row's group when groups (n,) int is given)."""
    if groups is None:
        return jnp.broadcast_to(jnp.nanmedian(jnp.where(live, nrm, jnp.nan)), nrm.shape)
    out = jnp.zeros_like(nrm)
    for k in range(n_groups):
        m = groups == k
        out = jnp.where(m, jnp.nanmedian(jnp.where(live & m, nrm, jnp.nan)), out)
    return out


def clip_rows_to_median(x, kappa, probe=None, groups=None, n_groups=1):
    """Identity on x (n, d); the backward clips each row's cotangent norm to kappa x the median row norm of the batch,
    taken over rows that carry gradient (rows of envs masked out of the objective are exactly zero); with groups (n,)
    int, the median of the row's group.

    probe: optional zeros of shape (2,); the backward writes [fraction of live rows clipped, fraction of the summed
    row norm removed] into its cotangent, so the gradient with respect to probe accumulates these statistics over all
    calls (the steps of a scan)."""

    def clip(g, grp):
        fin = jnp.all(jnp.isfinite(g), -1)
        g = jnp.where(fin[:, None], g, 0.0)
        m = jnp.max(jnp.abs(g), -1)
        safe_m = jnp.where(m > 0, m, 1.0)
        nrm = m * jnp.sqrt(jnp.sum((g / safe_m[:, None]) ** 2, -1))
        live = nrm > 0
        thr = kappa * group_median(nrm, live, grp, n_groups)
        thr = jnp.where(jnp.isfinite(thr), thr, jnp.inf)
        s = jnp.minimum(1.0, thr / (nrm + 1e-30))
        frac = jnp.sum(live & (s < 1.0)) / jnp.maximum(jnp.sum(live), 1)
        nmax = jnp.maximum(jnp.max(nrm), 1e-30)
        stats = jnp.stack([frac.astype(g.dtype),
                           1.0 - jnp.sum((nrm / nmax) * s) / (jnp.sum(nrm / nmax) + 1e-30)])
        return g * s[:, None], stats

    p0 = jnp.zeros(2, x.dtype) if probe is None else probe
    if groups is None:
        @jax.custom_vjp
        def ident(x, p):
            return x

        ident.defvjp(lambda x, p: (x, None), lambda _, g: clip(g, None))
        return ident(x, p0)

    @jax.custom_vjp
    def ident_g(x, p, q):  # q: the row groups as floats (a primal input, so the backward does not close over them)
        return x

    def bwd_g(q, g):
        gx, stats = clip(g, q.astype(jnp.int32))
        return gx, stats, jnp.zeros_like(q)

    ident_g.defvjp(lambda x, p, q: (x, q), bwd_g)
    return ident_g(x, p0, jax.lax.stop_gradient(jnp.asarray(groups, jnp.float32)))


def termination_penalty(hazard, thresholds, weight, offsets, dt):
    """-W*dt*sum_k (relu(e_k - d_k) / (h_k - d_k))^2 per env, with e_k = h_k - hazard[:, 2k] the errors of the
    termination tests (TaskEnv.hazard_features: [margin, rate] per test) and h_k their thresholds."""
    pen = 0.0
    for k, (h, d) in enumerate(zip(thresholds, offsets)):
        err = h - hazard[:, 2 * k]
        pen = pen + (jnp.maximum(err - d, 0.0) / (h - d)) ** 2
    return -weight * dt * pen


def make_window(env, cfg, gamma, actor_fns, critic_apply, g_max=None, record_pre=False, record_obs=False,
                remat_policy=None, skip=None, eps=1e-5, wmodel=None, record_aux=False, record_sym=False,
                record_shift=False, record_post=True, multi_head=False):
    """The window objective: rollout(actor, critic, cnorm, start, reset_state, key, tables, probe=None, delta=None)
    -> (-J, (final state, per-step records)), J the mean over envs of the discounted window return.

    cfg: WindowConfig. actor_fns: (apply, encode, decode) of nets.actor.make. Differentiating with respect to probe
    (zeros(2)) gives the cotangent-clip statistics summed over the steps, with respect to delta (zeros(H, n, nu)) the
    per-step action gradients dJ/da_t. g_max: the value bound (None: no bound). skip: the select skip mask of the
    task state (core.tree.skip_mask). wmodel / wp: WM mode backward (core.wm). record_aux: record the task's
    TaskEnv.aux_record of every state reached (the auxiliary models' batch, core.aux). record_sym: record the task's
    mirror-loss row weight (TaskEnv.mirror_weight) of each step's observed state. record_shift: record the task's
    setpoint-range shift (TaskEnv.action_shift) of each step's state (learner.targets.clip_to_range).
    cfg.fail_penalty: the actor objective's reward r - P (1 - c(s')) with P = tables["learner/fail_pen"] (a live
    scalar, 0 before its start update) and c the task's smooth survival (TaskEnv.survival); the records keep r.
    multi_head: critic_apply(params, x, g) values a state with the head of its group g (TaskEnv.row_group)."""
    from .critic import normalize as _normalize
    normalize = lambda nrm, x: _normalize(nrm, x, eps)  # noqa: E731
    act_apply, act_encode, act_decode = actor_fns
    horizon = cfg.horizon
    tail = env.obs.decoder_tail
    hoist = cfg.hoist_encoder
    grouped = cfg.group_stats or multi_head
    mem = getattr(env, "mem_dim", 0)  # recurrent actors: the last mem entries of the action are the new memory
    assert not mem or (not hoist and wmodel is None and not grouped), "recurrent actors: plain windows only"
    if grouped:
        assert hasattr(env, "row_group") and getattr(env, "row_groups", 0) > 0, \
            "learner.window.group_stats and critic.multi_head need a task with TaskEnv.row_group and row_groups"
    pen_on = cfg.term_penalty > 0
    fail_on = bool(cfg.fail_penalty)
    if fail_on:
        assert hasattr(env, "survival"), "learner.window.fail_penalty needs a task with TaskEnv.survival"
    if pen_on:
        assert len(cfg.term_penalty_offsets) == len(env.hazard_thresholds), \
            "learner.window.term_penalty_offsets: one offset per hazard feature of the task"

    pre = cfg.truncation_value == "pre"
    fast_v2 = (not cfg.trunc_value_grad) and (not cfg.contact_cut) and (not pre)
    carry_cob = record_pre and (not pre)

    def rollout(actor, critic, cnorm, state, reset_state, key, tables, probe=None, delta=None, wp=None):
        f = batched(env, tables)
        e = f["env"]
        n = jax.tree_util.tree_leaves(state)[0].shape[0] if not hasattr(state, "index") else state.index.shape[0]
        head = lambda s: jax.vmap(e.row_group)(s) if multi_head else None  # noqa: E731
        # (the group only with multi_head: a task may wrap critic_apply(params, x))
        value = lambda x, g: critic_apply(critic, normalize(cnorm, x), *((g,) if multi_head else ()))  # noqa: E731
        V = lambda s: value(f["critic_obs"](s), head(s))  # noqa: E731
        if hoist:
            z_cont = act_encode(actor, e.static_goals(state.index, horizon))
            z_rst = act_encode(actor, e.static_goals(reset_state.index, horizon))
        if carry_cob:
            cob_init = jax.lax.stop_gradient(f["critic_obs"](state))
            cob_rst = jax.lax.stop_gradient(f["critic_obs"](reset_state))

        def body(c, xs):
            if carry_cob:
                c, cob_cur = c[:-1], c[-1]
            if hoist:
                xs, zc = xs
                c, jr = c[:-1], c[-1]
            k, d = xs if delta is not None else (xs, None)
            state, acc, gam, total, surv = c
            hist, goal = f["policy_obs"](state, jax.random.split(k, n))
            if hoist:  # z_t from the continuation table until the env's first reset, then from the reset table
                zt = jnp.where((jr >= 0)[:, None], z_rst[jnp.maximum(jr, 0), jnp.arange(n)], zc)
                a = act_decode(actor, zt, hist, goal[..., -tail:] if tail else None)
            else:
                a = act_apply(actor, hist, goal)
            if mem:
                a, m2 = a[:, :-mem], a[:, -mem:]
                if cfg.cot_clip > 0:  # the memory's cotangent passes the same per-sample clip
                    m2 = clip_rows_to_median(m2, cfg.cot_clip)
            a_pi = a
            if cfg.act_noise > 0:
                a = a + cfg.act_noise * jax.random.normal(jax.random.fold_in(k, 7), a.shape)
            grp = jax.vmap(e.row_group)(state) if grouped else None
            if cfg.cot_clip > 0:
                a = clip_rows_to_median(a, cfg.cot_clip, probe, *((grp, env.row_groups) if cfg.group_stats else ()))
            if d is not None:
                a = a + d
            if mem:
                a = jnp.concatenate([a, m2], -1)
            s2 = f["step"](state, a)
            if wp is not None:  # WM mode backward: the simulator's values with the world model's derivatives
                s2 = wmodel.mixed_step(e, wp, state, a, s2)
            r, terms = f["reward"](state, s2, a)
            if pen_on:
                pen = termination_penalty(f["hazard_features"](s2), env.hazard_thresholds, cfg.term_penalty,
                                          cfg.term_penalty_offsets, env.dt)
                r = r + pen
                terms = {**terms, "term_pen": pen}
            term = f["terminated"](s2)
            trunc = f["truncated"](s2)
            done = term | trunc | (s2.ep >= cfg.max_episode_steps)
            r = jnp.where(jnp.isfinite(r), r, 0.0)
            r_a = r  # the actor objective's step reward (the records keep r)
            if fail_on:
                svx = e.survival(s2, tuple(cfg.fail_tau))
                r_a = r - tables["learner/fail_pen"] * (1.0 - jnp.where(jnp.isfinite(svx), svx, 0.0))
            grp2 = head(s2)
            if fast_v2:
                cob = jax.lax.stop_gradient(f["critic_obs"](s2))
                acc = acc + gam * surv * r_a
                gam = gam * gamma
                boot_w = jnp.where(done, gam * surv * (1.0 - term), 0.0)
                total = total + jnp.where(done, acc, 0.0)
            else:
                cob = f["critic_obs"](s2)
                v2 = value(cob, grp2)
                if pre:
                    cob_pre = f["critic_obs"](state)
                    v_pre = value(cob_pre, grp)
                    v_gap = jax.lax.stop_gradient(v2 - v_pre)
                    v2 = jnp.where(trunc, v_pre, v2)
                v2 = jnp.where(jnp.isfinite(v2), v2, 0.0)
                if g_max is not None:
                    v2 = jnp.clip(v2, -g_max, g_max)
                acc = acc + gam * surv * r_a
                gam = gam * gamma
                if cfg.contact_cut:  # AHAC-style: a contact event ends this env's gradient segment, as a truncation
                    cut = e.contact_cut(state, s2) & ~done
                    total = total + jnp.where(cut, acc + gam * surv * v2, 0.0)
                    acc = jnp.where(cut, 0.0, acc)
                    gam = jnp.where(cut, 1.0, gam)
                    def _cut_leaf(x):
                        if not (hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)):
                            return x
                        # every floating leaf must be world-major: a leaf in another layout would let gradient through
                        assert x.ndim >= 1 and x.shape[0] == n, \
                            f"learner.window.contact_cut: a floating state leaf of shape {x.shape} is not world-major (n={n})"
                        return jnp.where(cut.reshape((-1,) + (1,) * (x.ndim - 1)), jax.lax.stop_gradient(x), x)
                    s2 = jax.tree_util.tree_map(_cut_leaf, s2)
                total = total + jnp.where(done, acc + gam * surv * v2 * (1.0 - term), 0.0)
            if cfg.mask_after_done:
                surv = jnp.where(done, 0.0, surv)
            acc = jnp.where(done, 0.0, acc)
            gam = jnp.where(done, 1.0, gam)
            s_next = select(done, reset_state, s2, skip)
            out = dict(cobs=jax.lax.stop_gradient(cob), r=jax.lax.stop_gradient(r), term=term, done=done,
                       index=s2.index, terms=jax.lax.stop_gradient(terms))
            if fast_v2:
                out["_boot_w"] = jax.lax.stop_gradient(boot_w)
            else:
                out["v2"] = jax.lax.stop_gradient(v2)
            if cfg.contact_cut:
                out["cut"] = cut
            if pre:
                out["trunc"], out["v_gap"] = trunc & ~term, v_gap
            if record_aux and hasattr(e, "aux_record"):
                out["aux"] = jax.lax.stop_gradient(e.aux_record(s2))
            if record_pre:
                out["cobs_pre"] = cob_cur if carry_cob else jax.lax.stop_gradient(cob_pre)
            if record_obs:
                out["hist"] = jax.lax.stop_gradient(hist).astype(jnp.bfloat16)
                out["goal"] = jax.lax.stop_gradient(goal).astype(jnp.bfloat16)
                out["a_pi"] = jax.lax.stop_gradient(a_pi)
            if record_shift:
                sh = e.action_shift(state.index)
                if sh is not None:
                    out["a_shift"] = jax.lax.stop_gradient(sh)
            if record_sym:
                out["symw"] = jax.lax.stop_gradient(jax.vmap(e.mirror_weight)(state))
            if grouped:
                out["group"] = grp
            if multi_head:
                out["group_post"] = grp2
            nxt_c = (s_next, acc, gam, total, surv)
            if hoist:  # steps since the env's last reset (-1: not reset in this window)
                jr = jnp.where(done, 0, jnp.where(jr >= 0, jr + 1, -1))
                nxt_c = nxt_c + (jr,)
            if carry_cob:
                cob_next = jnp.where(done[:, None], cob_rst, jax.lax.stop_gradient(cob))
                nxt_c = nxt_c + (cob_next,)
            return nxt_c, out

        step_fn = jax.checkpoint(body, policy=remat_policy) if cfg.remat else body
        init = (state, jnp.zeros(n), jnp.ones(n), jnp.zeros(n), jnp.ones(n))
        keys = jax.random.split(key, horizon)
        xs = (keys, delta) if delta is not None else keys
        if hoist:
            init, xs = init + (jnp.full(n, -1, jnp.int32),), (xs, z_cont)
        if carry_cob:
            init = init + (cob_init,)
        (state, acc, gam, total, surv, *_), outs = jax.lax.scan(step_fn, init, xs, unroll=cfg.unroll)
        if fast_v2:
            cob_seq = outs["cobs"]
            H_, n_, d_ = cob_seq.shape
            tot_rows = H_ * n_
            chunks = 4 if tot_rows >= 4096 and tot_rows % 4 == 0 else H_
            gs = outs["group_post"].reshape(chunks, tot_rows // chunks) if multi_head else None
            v2 = jax.lax.map(lambda c: value(*c), (cob_seq.reshape(chunks, tot_rows // chunks, d_), gs)).reshape(H_, n_)
            v2 = jax.lax.stop_gradient(jnp.where(jnp.isfinite(v2), v2, 0.0))
            if g_max is not None:
                v2 = jnp.clip(v2, -g_max, g_max)
            total = total + jnp.sum(outs.pop("_boot_w") * v2, axis=0)
            outs["v2"] = v2
        if not record_post:
            outs.pop("cobs", None)
        v_h = V(state)
        if not cfg.restart_value:  # an env whose episode ended at the last step adds no value of its new episode
            v_h = jnp.where(outs["done"][-1], 0.0, v_h)
        if g_max is not None:
            v_h = jnp.clip(v_h, -g_max, g_max)
        total = total + acc + gam * surv * jnp.where(jnp.isfinite(v_h), v_h, 0.0)
        return -jnp.mean(total), (jax.lax.stop_gradient(state), outs)

    return rollout
