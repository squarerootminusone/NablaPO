"""The trainer: builds the learner from a resolved Config and a task, and runs the update loop.

Every update:
  - the data collector (learner.collector) takes 1/utd steps on average with the noisy current policy and the reset
    sampler, writing its states into the FIFO replay;
  - learner.num_envs BPTT windows of learner.window.horizon steps start from states drawn uniformly from the filled
    replay (without a collector: from the previous windows' end states) and run through the differentiable simulator;
  - the actor is updated from the window: PODS-style action targets (learner.targets) or one Adam step on the window
    gradient;
  - the critic is fit on the window's TD(lambda) targets; the critic-input normaliser and the reset sampler update.
Outputs in run.out: config.resolved.toml, config.json, provenance.json, run.jsonl, log.jsonl, ckpt/actor_<update>.npz
(light checkpoints, every run.ckpt_every updates) with policy_spec.json, ckpt/full_<update>.npz (the newest full
checkpoint), DONE, DIVERGED or HALTED.
"""

import dataclasses
import gc
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import checkpoint, collector, critic as critic_mod, ema as ema_mod, provenance, targets as targets_mod
from .optim.adam import adam
from .optim.muon import muon, mup_scale
from .schedules import critic_floor, lr_schedule, policy_schedule
from .tree import ema_update, skip_mask, to_host
from .windows import batched, make_window

# Stage timers (NABLAPO_STAGE_TIMERS=1): each jitted stage of an update is waited for and timed, inside an NVTX range of
# its name; NABLAPO_PROF_START/NABLAPO_PROF_N open an NVTX range "PROFILE" over those updates (nsys --capture-range=nvtx).
_STAGE_ON = os.environ.get("NABLAPO_STAGE_TIMERS") == "1"
try:
    import nvtx as _nvtx
except Exception:  # noqa: BLE001 - timing still works without the ranges
    _nvtx = None
_PROF = (int(os.environ.get("NABLAPO_PROF_START", "-1")), int(os.environ.get("NABLAPO_PROF_N", "0")))
# NABLAPO_HOST_AHEAD=1 (default on unless stage timers are enabled): wait for the previous update so host dispatch
# overlaps GPU work (bitwise identical). Set NABLAPO_HOST_AHEAD=0 to disable.
_AHEAD = (os.environ.get("NABLAPO_HOST_AHEAD", "1") != "0") and (not _STAGE_ON)
CRITIC_WIDER_OK = True  # mlp/lstm actors slice the leading prefix of cnorm when critic_dim > actor_dim


class StageTimer:
    """Optional per-stage wall-clock + NVTX profiler (enabled via NABLAPO_STAGE_TIMERS=1)."""

    def __init__(self, enabled=_STAGE_ON):
        self.enabled = enabled
        self.acc = {}
        self.count = 0

    def __call__(self, name, fn, *a, **k):
        if not self.enabled:
            return fn(*a, **k)
        if _nvtx is not None:
            _nvtx.push_range(name)
        t = time.perf_counter()
        out = fn(*a, **k)
        jax.block_until_ready(out)
        self.acc[name] = self.acc.get(name, 0.0) + time.perf_counter() - t
        if _nvtx is not None:
            _nvtx.pop_range()
        return out

    def tick(self):
        self.count += 1

    def flush(self):
        n = max(self.count, 1)
        out = {k: round(v / n, 6) for k, v in self.acc.items()}
        self.acc.clear()
        self.count = 0
        return out, n


def jax_setup():
    """Persistent compilation cache ($NABLAPO_JAX_CACHE, else <$XDG_CACHE_HOME or ~/.cache>/nablapo/jax; no effect on
    results) and fp32 default matmuls (the networks choose their own precision)."""
    d = os.environ.get("NABLAPO_JAX_CACHE") or str(Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                                                   / "nablapo" / "jax")
    Path(d).mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", d)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_default_matmul_precision", "highest")


def task_update_step(task, declared, k, tables, outs, task_log):
    """One Task.on_update call of the trainer: (tables, task_log) after it.

    Task.on_update(k, tables, outs) -> (table updates, log record) is called before the first update (k = the first
    update, outs None) and after each update k - 1 (outs its window records; None after an update the WM `both` mode
    skips): the returned entries are the tables of update k and of everything before the next call. An entry must name
    a declared task table (`declared`: the keys of TaskEnv.tables(), not the learner's "aux/<name>") and keep its shape
    and dtype, so the compiled update takes it as an argument without recompiling. The record merges (latest value per
    key) into `task_log`, written to the next log line under "task"."""
    upd, rec = task.on_update(k, tables, outs)
    for name, v in (upd or {}).items():
        if name not in declared:
            raise ValueError(f"Task.on_update: {name!r} is not a declared task table ({sorted(declared)})")
        old = tables[name]
        if np.shape(v) != np.shape(old) or jnp.result_type(v) != jnp.result_type(old):
            raise ValueError(f"Task.on_update: table {name!r} must keep shape {np.shape(old)} and dtype "
                             f"{jnp.result_type(old)}")
    return ({**tables, **upd} if upd else tables), ({**task_log, **rec} if rec else task_log)


def actor_spec_for(env, cfg, family="enc_dec"):
    from ..nets.actor import ActorSpec
    a = cfg.learner.actor
    units = getattr(env, "mem_dim", 0) // 2  # recurrent actors: the LSTM's units
    assert (family == "lstm") == (units > 0), "an lstm actor needs a task that carries its memory (TaskEnv.mem_dim)"
    return ActorSpec(family, env.obs.hist_dim, env.obs.goal_dim, env.action_dim, tuple(a.hidden), units or a.latent,
                     env.obs.decoder_tail, a.out_scale, a.activation, a.precision, a.init, a.norm,
                     (a.input_norm and family in ("mlp", "lstm")) or (a.input_ema > 0 and family == "enc_dec"),
                     cfg.learner.critic.norm_eps if family in ("mlp", "lstm") else 1e-5,
                     experts=a.experts if family == "mlp" else 1,
                     router_hidden=a.router_hidden)


def actor_optimizer(OP, lr, eps=1e-8):
    """Global-norm and element-wise clipping, then Adam (b1, b2) or with muon_rms > 0 Muon on the actor's hidden
    matrices, then the muP step multipliers when mup_scale."""
    if OP.muon_rms > 0:
        base = muon(lr, OP.muon_rms, OP.b1, OP.b2, eps=eps, ns_precision=OP.muon_precision)
    else:
        base = optax.adam(lr, b1=OP.b1, b2=OP.b2, eps=eps)
    parts = [optax.clip_by_global_norm(OP.global_clip)] if OP.global_clip > 0 else []
    if OP.elem_clip > 0:
        parts.append(optax.clip(OP.elem_clip))
    parts.append(base)
    if OP.mup_scale:
        parts.append(mup_scale(OP.mup_base, OP.muon_rms > 0, ("enc", "dec", "net")))
    return optax.chain(*parts)


class Trainer:
    def __init__(self, cfg, task, out, resume=None, log=print):
        """cfg: resolved Config; task: the Task instance (tasks.registry.get(cfg.task.family)(cfg.task))."""
        self.cfg, self.task, self.out, self.resume, self.log = cfg, task, Path(out), resume, log
        self._spec_written = False
        self._stage = StageTimer()

    def _memlog(self, tag):
        if self.cfg.run.mem_log:
            from .memlog import snapshot as _mem
            rec = json.dumps(_mem(tag))
            self.log(rec)
            with open(self.out / "log.jsonl", "a") as f_mem:
                f_mem.write(rec + "\n")

    def _init_networks(self, env):
        """Initialize actor/critic specs, callables, parameters, optimizers, and critic input normalizer."""
        from ..nets import actor as actor_net, critic as critic_net
        cfg = self.cfg
        L = cfg.learner
        T, C, S, OP = L.targets, L.critic, L.schedule, L.optim

        spec = actor_spec_for(env, cfg, self.task.actor_family)
        act_apply, act_encode, act_decode = actor_net.make(spec)
        heads = getattr(env, "row_groups", 0) if C.multi_head else 1
        assert heads > 0, "learner.critic.multi_head needs a task with TaskEnv.row_group and row_groups"
        assert not C.multi_head or cfg.wm.mode == "off", "learner.critic.multi_head: not with a world model"
        crit_apply = critic_net.make(L.actor.precision, C.activation, C.norm, C.loss, C.bins, C.symlog_bound, heads)
        crit_raw = critic_net.make_raw(L.actor.precision, C.activation, C.norm, C.loss, C.bins, heads)
        key = jax.random.PRNGKey(cfg.run.seed)
        key, ka, kc = jax.random.split(key, 3)
        actor = actor_net.init(ka, spec)
        crit_out = (C.bins if C.loss == "twohot" else 1) * heads
        critic = critic_net.init(kc, env.obs.critic_dim, C.hidden, C.init, C.norm, C.out_scale, out_dim=crit_out)
        key = jax.random.fold_in(key, 0)

        opt_a = actor_optimizer(OP, policy_schedule(S, OP.lr, 1))
        # learner.targets.adapt: the warmup, then a constant rate times the multiplier of core.targets.adapt_rate
        sched_r = policy_schedule(dataclasses.replace(S, decay_to=1.0) if T.adapt else S, T.lr, T.steps)
        if T.steps_early:  # phased regression: the schedule on the update clock (step count -> update map)
            sched_r = targets_mod.phased_schedule(sched_r, T.steps_early, T.steps)
        opt_r = actor_optimizer(OP, sched_r, eps=T.eps)
        opt_c = adam(lr_schedule(S, OP.lr if C.lr < 0 else C.lr, C.epochs * C.minibatches, critic_floor(S)), C.b1, C.b2,
                     OP.global_clip if C.grad_clip < 0 else C.grad_clip, 0.0)
        if OP.mup_scale:
            opt_c = optax.chain(opt_c, mup_scale(OP.mup_base, False))
        st_a, st_c = opt_a.init(actor), opt_c.init(critic)
        cnorm = critic_mod.init_norm(env.obs.critic_dim)
        return dict(
            spec=spec, act_apply=act_apply, act_encode=act_encode, act_decode=act_decode,
            crit_apply=crit_apply, crit_raw=crit_raw, actor=actor, critic=critic, key=key,
            opt_a=opt_a, opt_r=opt_r, opt_c=opt_c, sched_r=sched_r, st_a=st_a, st_c=st_c, cnorm=cnorm,
        )

    def _build_actor_steps(self, env, net, window, tgt_update, sample_resets, use_replay, start_kw, stream, wmodel,
                           keep_terms=False, n_local=None, dp_axis=None):
        """Construct actor_step (and actor_step_img when wm.mode == 'both') closures."""
        cfg = self.cfg
        L = cfg.learner
        W, T, C, K, S, OP = L.window, L.targets, L.critic, L.collector, L.schedule, L.optim
        n = L.num_envs if n_local is None else n_local
        dp = dp_axis is not None
        spec, act_apply, crit_apply, opt_a = net["spec"], net["act_apply"], net["crit_apply"], net["opt_a"]
        need_state_obs = (not T.enabled) or (L.actor.input_ema > 0 and spec.family == "enc_dec")

        def actor_step(actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables, buf, wp_=None, reg_steps=None):
            k1, k2 = jax.random.split(key)
            k3 = jax.random.fold_in(key, 1)
            actor_in, st_a_in, opt_in = actor, st_a, buf.get("opt")
            reset_state = jax.lax.stop_gradient(sample_resets(k1, probs, tables, n))
            if use_replay:
                fns = batched(env, tables)
                v_fn = (lambda s_: crit_apply(critic, critic_mod.normalize(cnorm, fns["critic_obs"](s_), C.norm_eps),
                                              jax.vmap(fns["env"].row_group)(s_) if C.multi_head else None)
                        ) if K.low_val_temp > 0 else None
                start = collector.draw_starts(env, pool, ptr, n, k3, tables, **start_kw,
                                              merge=stream.merge if stream is not None else None,
                                              v_fn=v_fn, low_val_temp=K.low_val_temp,
                                              low_val_floor=K.low_val_floor, low_val_mult=K.low_val_mult)
            else:
                start = state
            stats = {}
            if T.enabled:
                (loss, (state, outs)), (gd, g_probe) = jax.value_and_grad(window, argnums=(8, 7), has_aux=True)(
                    actor, critic, cnorm, start, reset_state, k2, tables, jnp.zeros(2),
                    jnp.zeros((W.horizon, n, env.action_dim)), wp_)
                clip_stats = g_probe / W.horizon
            elif W.cot_clip > 0:
                (loss, (state, outs)), (g, g_probe) = jax.value_and_grad(window, argnums=(0, 7), has_aux=True)(
                    actor, critic, cnorm, start, reset_state, k2, tables, jnp.zeros(2), None, wp_)
                clip_stats = g_probe / W.horizon
            else:
                (loss, (state, outs)), g = jax.value_and_grad(window, has_aux=True)(
                    actor, critic, cnorm, start, reset_state, k2, tables, None, None, wp_)
                clip_stats = jnp.zeros(2)
            if need_state_obs:
                f = batched(env, tables)
                hist, goal = f["policy_obs"](state, jax.random.split(k1, n))
                a_old = act_apply(actor, hist, goal)
            else:  # reuse the last window step's recorded obs and policy output (saves policy_obs + 1 actor pass)
                hist, goal = outs["hist"][-1].astype(jnp.float32), outs["goal"][-1].astype(jnp.float32)
                a_old = outs["a_pi"][-1]
            if T.enabled:
                actor, buf, gnorm, at_stats = tgt_update(actor, buf, gd, outs, jax.random.fold_in(key, 2), reg_steps)
                clip_stats = jnp.concatenate([clip_stats, at_stats])
            else:
                if dp:
                    g = jax.lax.pmean(g, dp_axis)
                gnorm = optax.global_norm(g)
                finite = jnp.isfinite(gnorm)
                if OP.halt_grad_norm > 0:
                    finite = finite & (gnorm <= OP.halt_grad_norm)
                g = jax.tree_util.tree_map(lambda x: jnp.where(finite, x, 0.0), g)
                upd, st_new = opt_a.update(g, st_a, actor)
                actor_new = optax.apply_updates(actor, upd)
                actor = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), actor_new, actor)
                st_a = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), st_new, st_a)
            da = (act_apply(actor, hist, goal)[:, :env.action_dim] - a_old[:, :env.action_dim]) * env.action_scale
            if L.actor.input_ema > 0 and spec.family == "enc_dec":  # EMA of the input statistics at the current states
                x, r_ = jnp.concatenate([hist, goal], -1), L.actor.input_ema
                mean, sq = x.mean(0), (x ** 2).mean(0)
                if dp:
                    mean, sq = jax.lax.pmean(mean, dp_axis), jax.lax.pmean(sq, dp_axis)
                m0, v0 = actor["obs_norm"]
                actor = {**actor, "obs_norm": ((1 - r_) * m0 + r_ * mean,
                                               (1 - r_) * v0 + r_ * jnp.maximum(sq - mean ** 2, 1e-6))}
            if OP.skip_grad_norm > 0:  # skip and count: this update's actor (regression) step is not applied
                fl = [x for x in jax.tree_util.tree_leaves((actor, st_a, buf.get("opt")))
                      if jnp.issubdtype(x.dtype, jnp.floating)]
                ok = (jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in fl])) & jnp.isfinite(gnorm)
                      & (gnorm < OP.skip_grad_norm))
                sel = lambda a, b: jax.tree_util.tree_map(lambda x, y: jnp.where(ok, x, y), a, b)  # noqa: E731
                actor, st_a = sel(actor, actor_in), sel(st_a, st_a_in)
                if opt_in is not None:
                    buf = {**buf, "opt": sel(buf["opt"], opt_in)}
                stats["skip_actor"] = 1.0 - ok.astype(jnp.float32)
            t_dict = outs["terms"] if keep_terms else outs.pop("terms", {})
            if dp:
                loss = jax.lax.pmean(loss, dp_axis)
                stats["dq_rms"] = jnp.sqrt(jax.lax.pmean(jnp.mean(da ** 2), dp_axis))
                stats["dq_env_q"] = jax.lax.pmean(
                    jnp.quantile(jnp.sqrt(jnp.mean(da ** 2, -1)), jnp.array([0.5, 0.95, 1.0])), dp_axis)
                stats["clip_stats"] = jax.lax.pmean(clip_stats, dp_axis)
                stats["r_mean"] = jax.lax.pmean(jnp.mean(outs["r"]), dp_axis)
                stats["term_rate"] = jax.lax.pmean(jnp.mean(outs["term"].astype(jnp.float32)), dp_axis)
                stats["terms_mean"] = jax.tree_util.tree_map(lambda v: jax.lax.pmean(jnp.mean(v), dp_axis), t_dict)
                if "cut" in outs:
                    stats["cut_rate"] = jax.lax.pmean(jnp.mean(outs.pop("cut").astype(jnp.float32)), dp_axis)
            else:
                stats["dq_rms"] = jnp.sqrt(jnp.mean(da ** 2))
                stats["dq_env_q"] = jnp.quantile(jnp.sqrt(jnp.mean(da ** 2, -1)), jnp.array([0.5, 0.95, 1.0]))
                stats["clip_stats"] = clip_stats
                stats["r_mean"] = jnp.mean(outs["r"])
                stats["term_rate"] = jnp.mean(outs["term"].astype(jnp.float32))
                stats["terms_mean"] = jax.tree_util.tree_map(jnp.mean, t_dict)
                if "cut" in outs:  # learner.window.contact_cut: share of window steps cut
                    stats["cut_rate"] = jnp.mean(outs.pop("cut").astype(jnp.float32))
            if T.enabled and T.adapt:
                stats["lr_mult"] = buf["lr_mult"]
                buf = targets_mod.adapt_rate(T, buf, stats["dq_rms"], S.warmup_steps)
            for k in ("hist", "goal", "a_pi", "symw", "a_shift"):
                outs.pop(k, None)
            if not (C.multi_head or keep_terms):  # (Task.on_update may read the groups)
                outs.pop("group", None)
            return actor, st_a, state, outs, loss, gnorm, buf, stats

        actor_step_img = None
        if cfg.wm.mode == "both":
            from .wm import make_imagined_window
            img_objective = make_imagined_window(env, W, cfg.wm, L.gamma, act_apply, crit_apply, wmodel, C.norm_eps)

            def actor_step_img(actor, st_a, critic, cnorm, pool, ptr, key, tables, wp_):
                """both: a direct actor step on the imagined window from replay starts."""
                k1, k2 = jax.random.split(key)
                s0 = collector.draw_starts(env, pool, ptr, n, k1, tables, **start_kw)
                (loss, (outs, survH)), (g, g_probe) = jax.value_and_grad(img_objective, argnums=(0, 7), has_aux=True)(
                    actor, critic, cnorm, s0, k2, wp_, tables, jnp.zeros(2))
                gnorm = optax.global_norm(g)
                fin = jnp.isfinite(gnorm)
                g = jax.tree_util.tree_map(lambda x: jnp.where(fin, x, 0.0), g)
                upd, st_new = opt_a.update(g, st_a, actor)
                actor_new = optax.apply_updates(actor, upd)
                ok = fin & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(actor_new)]))
                actor = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), actor_new, actor)
                st_a = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), st_new, st_a)
                outs = {**outs, "term": outs.pop("dsoft"), "done": jnp.zeros(outs["r"].shape, bool)}
                outs.pop("a_pi")
                stats = {"dq_rms": jnp.zeros(()), "dq_env_q": jnp.zeros(3), "clip_stats": g_probe / W.horizon,
                         "surv_end": jnp.mean(survH), "skip_actor": 1.0 - ok.astype(jnp.float32),
                         "r_mean": jnp.mean(outs["r"]), "term_rate": jnp.mean(outs["term"].astype(jnp.float32)),
                         "terms_mean": {}}
                return actor, st_a, outs, loss, gnorm, stats

        return actor_step, actor_step_img

    def _init_evaluators(self, env, spec):
        """Build in-training evaluators from cfg.eval protocols."""
        E, out = self.cfg.eval, self.out
        evs = []
        if E.protocol and (E.every > 0 or E.final_window):
            from ..eval.runner import load_protocol
            for name in (E.protocol, *E.extra_protocols):
                proto = load_protocol(name)
                ev = self.task.evaluator(proto, {"actor_spec": spec, "env": env})
                f_ = out / f"eval_{proto['name']}.json"
                res_ = json.loads(f_.read_text()) if f_.exists() else {"run": out.name, "results": {}}
                res_["protocol"] = proto
                res_["clips"] = len(ev.names) if proto.get("per_clip") == "sidecar" else ev.names
                evs.append((proto["name"], ev, f_, res_))
                self._memlog(f"evaluator {proto['name']}")
            self.log(f"evaluation inside training: {[e[0] for e in evs]} every {E.every} updates "
                     f"(every {E.dense_every} before {E.dense_until})")
        return evs

    def _eval_due(self, evs, it):
        E = self.cfg.eval
        if not evs or it == 0 or E.every == 0:
            return False
        return it % E.every == 0 or (it < E.dense_until and it % E.dense_every == 0)

    def _run_eval(self, evs, actor, actor_ema, it, wall_s, unrepl=lambda x: x):
        E = self.cfg.eval
        t = time.time()
        use_ema = actor_ema is not None and E.actor == "ema"
        a = unrepl(actor_ema if use_ema else actor)
        for name, ev, f_, res_ in evs:
            if str(it) in res_["results"]:
                continue
            t1 = time.time()
            rec = ev.evaluate(a)
            rec.update(update=it, wall_s=wall_s, actor="ema" if use_ema else "live",
                       seconds=round(time.time() - t1, 1))
            res_["results"][str(it)] = rec
            f_.write_text(json.dumps(res_))
            self.log(json.dumps({"eval": it, "protocol": name,
                                 **{k: rec[k] for k in ("full_norm_return", "failed_clips", "return", "lin_err",
                                                        "yaw_err", "falls", "seconds")
                                    if k in rec}}))
        return time.time() - t

    def _save_light(self, env, spec, actor, actor_ema, it, wall_s, env_steps, unrepl=lambda x: x):
        from ..policy.spec import write_spec
        which = "ema" if actor_ema is not None else "live"
        a = unrepl(actor_ema if actor_ema is not None else actor)
        checkpoint.save(self.out / "ckpt" / f"actor_{it:06d}.npz", {"actor": a},
                        {"update": it, "wall_s": wall_s, "env_steps": env_steps, "actor": which})
        if not self._spec_written:
            write_spec(self.out / "policy_spec.json", self.task, env, spec)
            self._spec_written = True

    def _save_full(self, actor, actor_ema, critic, cnorm, st_a, st_c, samp, buf, wmodel, wp, w_st, aux_st,
                   it, wall_s, env_steps, n_ema, unrepl=lambda x: x):
        trees = {"actor": unrepl(actor), "critic": unrepl(critic), "cnorm": unrepl(cnorm),
                 "opt_actor": unrepl(st_a), "opt_critic": unrepl(st_c), "sampler": unrepl(samp)}
        if actor_ema is not None:
            trees["actor_ema"] = unrepl(actor_ema)
        if self.cfg.learner.targets.enabled:
            trees["opt_targets"] = unrepl(buf["opt"])
            if "anchor" in buf:
                trees["targets_anchor"] = unrepl(buf["anchor"])
        if wmodel is not None:
            trees.update(wm_net=wp["net"], wm_norm=wp["norm"], wm_opt=w_st)
        if aux_st:
            trees["aux"] = aux_st
        path = self.out / "ckpt" / f"full_{it:06d}.npz"
        checkpoint.save(path, trees, {"update": it, "wall_s": wall_s, "env_steps": env_steps, "n_ema": n_ema})
        for old in (self.out / "ckpt").glob("full_*.npz"):
            if old != path:
                old.unlink()

    def _write_log_row(self, logf, env, built, it, wall_s, update_s, env_steps, loss, gnorm, closs, cfit,
                       hist_rows, col_terms, ptr, use_collector, wm_rec, events, hist_pre, stream, skips,
                       task_log, hist_probe, hist_exam, ndev=1):
        """Materialize one JSONL log record, emit console summary, and return False if non-finite."""
        L = self.cfg.learner
        OP, C = L.optim, L.critic
        col, *vals = to_host((col_terms, hist_rows, loss, gnorm, closs, cfit, ptr, skips), lead=int(ndev > 1))
        if ndev > 1:                                   # the same on every GPU, but for the collector's rates
            vals = jax.tree_util.tree_map(lambda a: a[0], vals)
        h, loss, gnorm, closs, cfit, ptr, skips = vals
        last_h = h[-1]
        mr = env.max_reward or 1.0
        r = {"update": it, "wall_s": wall_s, "update_s": update_s,
             "env_steps": env_steps, "actor_loss": float(loss), "grad_norm": float(gnorm),
             "dq_rms": [round(float(x["dq_rms"]), 5) for x in h],
             "dq_env_q": [[round(float(v), 5) for v in x["dq_env_q"]] for x in h],
             "clip_stats": [[round(float(v), 4) for v in x["clip_stats"]] for x in h],
             "critic_loss": float(closs), "critic_fit": [round(float(x), 5) for x in cfit],
             "rew_mean": float(last_h["r_mean"] / mr), "term_rate": float(last_h["term_rate"]),
             **{f"rew/{k}": float(v / mr) for k, v in last_h.get("terms_mean", {}).items()}}
        if "lr_mult" in h[-1]:
            r["lr_mult"] = float(h[-1]["lr_mult"])
        if "cut_rate" in h[-1]:
            r["cut_rate"] = [round(float(x["cut_rate"]), 4) for x in h]
        if self._stage.enabled:
            stage_s, stage_n = self._stage.flush()
            r["stage_s"], r["stage_n"] = stage_s, stage_n
        if wm_rec:
            r["wm_loss"] = float(wm_rec["wm_loss"])
            r["wm_err"] = [round(float(x), 5) for x in wm_rec["wm_err"]]
        if events:
            r["events"] = events
        if hist_pre:
            r["pre_exam"] = hist_pre
        if stream is not None and stream.on:
            r["stream"] = stream.take_counts()
        if OP.skip_grad_norm > 0 or C.skip_loss > 0:
            r["guard_skips"] = [int(x) for x in skips]
        if task_log:
            r["task"] = task_log
        if hist_probe:
            r["probes"] = hist_probe
        if hist_exam:
            r["exams"] = hist_exam
        if use_collector:
            r["collector_term_rate"] = float(np.mean([float(np.mean(c)) for c in col])) if col else None
            r["replay_fill"] = int(ptr[1]) * ndev
        if built.diagnostics is not None:
            r["physics_diag"] = built.diagnostics()
        if it % 100 == 0 or it in (10, 30):
            ms = jax.local_devices()[0].memory_stats() or {}
            r["gpu_mem_gb"] = {k: round(v / 1e9, 2) for k, v in ms.items()
                               if k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")}
        logf.write(json.dumps(r) + "\n")
        logf.flush()
        self.log(json.dumps({k: r[k] for k in ("update", "wall_s", "update_s", "actor_loss", "critic_loss",
                                               "rew_mean", "term_rate")}))
        return bool(np.isfinite(r["actor_loss"]) and np.isfinite(r["critic_loss"]))

    def _run_final_window_eval(self, evs, spec):
        """Evaluate saved light checkpoints in cfg.eval.final_window after training buffers are freed."""
        from ..nets import actor as actor_net
        self._memlog("training buffers freed")
        lo, hi = self.cfg.eval.final_window
        template = actor_net.init(jax.random.PRNGKey(0), spec)
        for p in sorted((self.out / "ckpt").glob("actor_*.npz")):
            arrays, meta = checkpoint.read(p)
            u = int(meta["update"])
            if not lo <= u <= hi:
                continue
            a = checkpoint.restore(arrays, "actor", template)
            for name, ev, f_, res_ in evs:
                if str(u) in res_["results"]:
                    continue
                t1 = time.time()
                rec = ev.evaluate(a)
                if getattr(ev, "last_per_clip", None) is not None:
                    side = f_.with_name(f"{f_.stem}_{u}.npz")
                    np.savez_compressed(side, **ev.last_per_clip)
                    rec["per_clip_file"] = side.name
                rec.update(update=u, wall_s=meta["wall_s"], actor=meta.get("actor"),
                           seconds=round(time.time() - t1, 1))
                res_["results"][str(u)] = rec
                f_.write_text(json.dumps(res_))
                self._memlog(f"eval {name} {u}")
                self.log(json.dumps({"eval": u, "protocol": name,
                                     **{k: rec[k] for k in ("full_norm_return", "failed_clips", "seconds")
                                        if k in rec}}))

    def run(self):
        from ..nets import actor as actor_net
        from ..samplers import reset as reset_mod
        cfg, out, log, stage = self.cfg, self.out, self.log, self._stage
        L = cfg.learner
        W, T, C, K, S, OP = L.window, L.targets, L.critic, L.collector, L.schedule, L.optim
        jax_setup()
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
        devs = jax.local_devices()
        ndev = len(devs)
        dp = ndev > 1
        dp_axis = "dp" if dp else None
        if dp:
            _dp_sh = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(devs), ("dp",)),
                                                jax.sharding.PartitionSpec("dp"))
            repl = lambda x: jax.tree_util.tree_map(  # noqa: E731
                lambda a: jax.device_put(jnp.broadcast_to(jnp.asarray(a), (ndev, *jnp.asarray(a).shape)), _dp_sh), x)
            dp_keys = lambda k: jax.device_put(jax.random.split(k, ndev), _dp_sh)  # noqa: E731
        else:
            repl = lambda x: x  # noqa: E731
            dp_keys = lambda k: k  # noqa: E731
        # GPU 0's copy of what every GPU holds (a[0] would gather it from all of them, one program per value)
        unrepl = (lambda x: jax.tree_util.tree_map(lambda a: a.addressable_data(0)[0], x)) if dp else (lambda x: x)

        task = self.task
        n_total = L.num_envs
        assert n_total % ndev == 0, f"learner.num_envs ({n_total}) must be divisible by local GPUs ({ndev})"
        n = n_total // ndev
        use_collector = K.replay_steps > 0
        use_replay = use_collector and cfg.sampler.start == "uniform"  # windows start from the replay
        nc_total = K.envs or n_total
        assert nc_total % ndev == 0, f"learner.collector.envs ({nc_total}) must be divisible by local GPUs ({ndev})"
        nc = nc_total // ndev
        built = task.build({"batch_sizes": (n, nc) if use_collector else (n,)})
        env = built.env
        gpu_kind = jax.devices()[0].device_kind
        prov = provenance.collect(cfg, task=task, gpu=gpu_kind, num_gpus=ndev)
        provenance.write(out, prov)
        rec = {"gpu": gpu_kind, "num_gpus": ndev, "task": built.record, "provenance": prov,
               "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "resume": str(self.resume) if self.resume else None,
               "budget": {"updates": cfg.run.updates, "hours": cfg.run.hours}}
        with open(out / "run.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(provenance.summary_line(prov))
        log(f"task {cfg.task.family}: {built.record.get('clips')} clips, {built.record.get('frames')} frames, "
            f"physics {built.record['physics'].get('backend')}; envs/update {n_total}"
            f"{f' ({ndev}x{n})' if dp else ''}; hist {env.obs.hist_dim} goal "
            f"{env.obs.goal_dim} critic {env.obs.critic_dim}")

        net = self._init_networks(env)
        spec, act_apply, act_encode, act_decode = net["spec"], net["act_apply"], net["act_encode"], net["act_decode"]
        crit_apply, crit_raw = net["crit_apply"], net["crit_raw"]
        actor, critic, key = net["actor"], net["critic"], net["key"]
        opt_r, opt_c, sched_r = net["opt_r"], net["opt_c"], net["sched_r"]
        st_a, st_c, cnorm = net["st_a"], net["st_c"], net["cnorm"]

        env_kind = built.space.kind == "env"  # the task resets itself: a pool of its reset states
        if env_kind:
            sampler, samp = None, {"none": jnp.zeros(())}
        else:
            sampler = reset_mod.make(built.space, cfg.sampler)
            samp = sampler.init()
        g_max = env.max_reward * (1 - L.gamma ** W.max_episode_steps) / (1 - L.gamma)
        tables = env.tables()
        declared = frozenset(tables)

        SC = cfg.sampler
        draw_bins = sampler is not None and SC.draw == "bins"
        use_exams = len(SC.exams.frac) > 0
        start_exam = use_exams and SC.start_exam_share >= 0
        assert not use_exams or (use_collector and draw_bins and len(SC.exams.frac) == 4), \
            "sampler.exams: (F0, F1, START, RAMP), with the data collector and sampler.draw = bins"
        samp_aux = None
        if draw_bins:
            samp_aux = sampler.init_aux(focus=SC.probe_share > 0, front=use_exams and SC.exams.frontier_share > 0)
            tables = {**tables, "sampler/valid": jnp.asarray(np.asarray(built.space.valid, bool))}
        if start_exam:
            tables = {**tables, "sampler/ex_k": jnp.int32(0)}
        start_kw = dict(exam_share=SC.start_exam_share, nc=nc) if start_exam else {}

        def draw_frames(k, probs, tables, size):
            if draw_bins:
                return reset_mod.sample_bin_frames(k, probs, tables["sampler/valid"], built.space.bin_size, size)
            return jax.random.choice(k, built.space.n, (size,), p=probs)

        def task_update(k, tables, outs, task_log):
            return task_update_step(task, declared, k, tables, outs, task_log)

        start_it, env_steps0, wall0, n_ema = 0, 0, 0.0, 0
        actor_ema = jax.tree_util.tree_map(jnp.copy, actor) if L.ema.decay > 0 else None
        ck = None
        if self.resume:
            ck, meta = checkpoint.read(self.resume)
            actor = checkpoint.restore(ck, "actor", actor)
            critic = checkpoint.restore(ck, "critic", critic)
            cnorm = checkpoint.restore(ck, "cnorm", cnorm)
            st_a = checkpoint.restore(ck, "opt_actor", st_a)
            st_c = checkpoint.restore(ck, "opt_critic", st_c)
            samp = checkpoint.restore(ck, "sampler", samp)
            if actor_ema is not None:
                actor_ema = checkpoint.restore(ck, "actor_ema", actor)
            start_it, env_steps0, wall0 = int(meta["update"]), int(meta["env_steps"]), float(meta["wall_s"])
            n_ema = int(meta.get("n_ema", start_it))
            log(f"resumed from {self.resume} at update {start_it}")

        from . import aux as aux_mod
        aux_models = [aux_mod.get(nm) for nm in L.aux]
        aux_st = {m.name: m.init(jax.random.fold_in(jax.random.PRNGKey(cfg.run.seed), 31 + i), env)
                  for i, m in enumerate(aux_models)}
        if aux_st and ck is not None and "aux" in checkpoint.names(ck):
            aux_st = checkpoint.restore(ck, "aux", aux_st)
        tables = {**tables, **{f"aux/{k}": v for k, v in aux_st.items()}}
        j_aux = {m.name: jax.jit(m.update) for m in aux_models}
        tables, task_log = task_update(start_it, tables, None, {})

        def sample_resets(k, probs, tables, size):
            k1, k2 = jax.random.split(k)
            if env_kind:
                m = jax.tree_util.tree_leaves(probs)[0].shape[0]
                idx = (jnp.arange(size) + jax.random.randint(k1, (), 0, m)) % m
                return jax.tree_util.tree_map(lambda x: x[idx], probs)
            idx = draw_frames(k1, probs, tables, size)
            return batched(env, tables)["reset"](jax.random.split(k2, size), idx)

        key, kr = jax.random.split(key)
        assert not dp or (cfg.wm.mode == "off" and not use_exams and not draw_bins and cfg.sampler.probe_share == 0
                          and not L.aux and env_kind), \
            "multi-GPU data-parallel: supports env-reset NablaPO without WM/exams/bins/probes/aux"
        tables_dp = repl(tables)
        if env_kind:
            j_pool = (jax.pmap(lambda k, t: env.bind(t).batch_reset(k, n)) if dp
                      else jax.jit(lambda k, t: env.bind(t).batch_reset(k, n)))
            probs0 = j_pool(dp_keys(jax.random.fold_in(kr, 5)), tables_dp)
        elif draw_bins:
            probs0 = jax.jit(sampler.bin_probs)(samp, samp_aux)
        else:
            probs0 = jax.jit(sampler.probs)(samp)

        skip = None
        if hasattr(env, "select_probe") and not env_kind:
            @jax.jit
            def probe(k, tables):
                k1, k2 = jax.random.split(k)
                s_r = sample_resets(k1, probs0, tables, 256)
                return (s_r, *env.bind(tables).select_probe(s_r, k2))

            states = probe(jax.random.fold_in(kr, 21), tables)
            skip = skip_mask(*states)
            log(f"state select: {sum(jax.tree_util.tree_leaves(skip))} of "
                f"{len(jax.tree_util.tree_leaves(skip))} leaves skipped")
            del states

        remat_policy = built.remat_policy if W.remat else None
        WMODE = cfg.wm.mode
        wmodel, wp, w_st, wbuf = None, None, None, None
        if WMODE != "off":
            from .wm import WorldModel
            assert use_collector, "WM mode: needs the data collector (learner.collector.replay_steps > 0)"
            assert WMODE in ("backward", "aux") or not T.enabled, "wm.mode both: a direct actor step (learner.targets off)"
            wmodel = WorldModel(env, cfg.wm, S, nc)
            wp, w_st, wbuf = wmodel.init(jax.random.fold_in(kr, 9), K.replay_steps)
            if ck is not None and "wm_net" in checkpoint.names(ck):
                wp = {"net": checkpoint.restore(ck, "wm_net", wp["net"]),
                      "norm": checkpoint.restore(ck, "wm_norm", wp["norm"])}
                w_st = checkpoint.restore(ck, "wm_opt", w_st)
            j_wfit = jax.jit(wmodel.make_fit())
            n_w = sum(x.size for x in jax.tree_util.tree_leaves(wp["net"]))
            log(f"world model ({cfg.wm.arch}): {n_w / 1e6:.2f}M parameters, {cfg.wm.batches} x {cfg.wm.batch} windows "
                f"of {cfg.wm.window} steps per update, mode {WMODE}")

        if W.fail_penalty:
            tables = {**tables, "learner/fail_pen": jnp.float32(0.0)}
        assert not T.steps_early or WMODE in ("off", "aux"), "learner.targets.steps_early: wm.mode off or aux"
        assert not T.steps_early or T.enabled, "learner.targets.steps_early: with learner.targets.enabled"
        pre_exams = stream = None
        if cfg.wm.pre_exam.every > 0 or cfg.sampler.stream.envs > 0:
            from . import wm_play
            assert wmodel is not None, "wm.pre_exam / sampler.stream: a world model (wm.mode != off)"
        if cfg.wm.pre_exam.every > 0:
            pre_exams = wm_play.PreExams(cfg.wm.pre_exam, built.space, env, wmodel, act_apply,
                                         getattr(self, "exam_hook", None))
            log(f"pre-exams: every {cfg.wm.pre_exam.every} updates, {cfg.wm.pre_exam.steps} steps, "
                f"{len(pre_exams.starts)} clips")
        if cfg.sampler.stream.envs > 0:
            assert use_replay, "sampler.stream: window starts from the replay"
            stream = wm_play.Stream(cfg.sampler.stream, built.space, env, wmodel, act_apply, W.horizon, n)
            tables = {**tables, **stream.tables0(jax.random.fold_in(kr, 77), tables)}
            log(f"deployment stream: {cfg.sampler.stream.envs} worlds from update {cfg.sampler.stream.start}, "
                f"{stream.k} of {n} window starts")

        from ..nets.mlp import mlp_apply, with_precision
        on_upd = getattr(type(task), "on_update", None)
        has_custom_on_update = on_upd is not None and not getattr(on_upd, "_is_default", False)
        record_post = (C.state == "post") or (C.norm_source == "post") or bool(aux_models) or has_custom_on_update
        window = make_window(env, W, L.gamma, (act_apply, act_encode, act_decode), crit_apply,
                             g_max=float(g_max) if C.value_bound else None,
                             record_pre=C.state == "pre" or C.norm_source == "pre", record_obs=T.enabled,
                             remat_policy=remat_policy, skip=skip, eps=C.norm_eps, wmodel=wmodel,
                             record_aux=bool(aux_models), record_sym=T.enabled and T.mirror_loss > 0,
                             record_shift=T.enabled and T.clip_to_range, record_post=record_post,
                             multi_head=C.multi_head)
        fit_critic = critic_mod.make_fit(C, L.gamma, crit_apply, opt_c, critic_raw=crit_raw,
                                         bf16_x=(L.actor.precision == "bf16x"), dp_axis=dp_axis)
        mlp_raw = None
        if spec.family == "mlp" and spec.input_norm and env.obs.goal_dim == 0 and T.mirror_loss <= 0:
            mlp_fn = with_precision(spec.precision,
                                    lambda net_, x_: mlp_apply(net_, x_, spec.activation, spec.norm, spec.precision))
            mlp_raw = (mlp_fn, spec.input_norm_eps, spec.precision == "bf16x")
        tgt_update = targets_mod.make_update(T, W.horizon, n, W.cot_clip, S.decay_steps, env.action_scale, act_apply,
                                             opt_r, S.decay_start,
                                             env.mirror() if T.mirror_loss > 0 else None,
                                             env.row_groups if W.group_stats else 1, sched_r,
                                             env.action_limits if T.clip_to_range else None,
                                             actor_net.make_lstm(spec)[1] if spec.family == "lstm" else None,
                                             mlp_raw=mlp_raw, dp_axis=dp_axis, dp_n=ndev)

        def reset_states(k, probs, tables):
            st = sample_resets(k, probs, tables, n)
            ages = jax.random.randint(jax.random.fold_in(k, 1), (n,), 0, W.max_episode_steps)
            return env.with_age(st, ages) if hasattr(env, "with_age") else st._replace(ep=ages.astype(st.ep.dtype))

        state = (jax.pmap(reset_states) if dp else jax.jit(reset_states))(dp_keys(kr), probs0, tables_dp)
        if L.actor.input_ema > 0 and spec.family == "enc_dec" and not self.resume:
            assert not W.hoist_encoder, "learner.actor.input_ema: not with learner.window.hoist_encoder"
            h0, g0 = jax.jit(lambda s, k, t: batched(env, t)["policy_obs"](s, jax.random.split(k, n)))(
                state, jax.random.fold_in(kr, 4), tables)
            x0 = jnp.concatenate([h0, g0], -1)
            actor = {**actor, "obs_norm": (x0.mean(0), jnp.maximum(x0.var(0), 1e-6))}

        exams, ex = None, None
        if use_exams:
            from ..samplers.exams import ExamScheduler
            exams = ExamScheduler(built.space, SC, nc, cfg.run.seed)
            ex = exams.init_device()
            ex_cols = collector.ExamColumns(built.space.clip_starts, nc, W.max_episode_steps, W.horizon,
                                            env.hazard_thresholds, draw_frames)
            j_hard = jax.jit(sampler.hard_weights)
            if pre_exams is not None:
                pre_exams.hook = exams.pre_exam_hook(lambda: ex, cfg.wm.pre_exam.s)
            log(f"exams {tuple(SC.exams.frac)}: {exams.n_clips} clips, {nc} collector columns, mix "
                f"{tuple(SC.exams.mix)}, refresh every {SC.exams.every} updates, queue {SC.exams.queue}, frontier "
                f"share {SC.exams.frontier_share} (window {SC.exams.frontier_win} frames), exam episode counter "
                f"clamp {ex_cols.cap}")

        cstate = None
        if use_collector:
            collect = collector.make_collect(env, K, W.max_episode_steps, act_apply, sample_resets, skip, wmodel,
                                             ex_cols if use_exams else None)

            def init_collector(k, probs, tables):
                kc1, kc2 = jax.random.split(k)
                cs = sample_resets(kc1, probs, tables, nc)
                ages = jax.random.randint(kc2, (nc,), 0, W.max_episode_steps)
                cs = env.with_age(cs, ages) if hasattr(env, "with_age") else cs._replace(ep=ages.astype(cs.ep.dtype))
                return (cs, *collector.init_replay(env, cs, K.replay_steps))

            cstate, pool, ptr = (jax.pmap(init_collector) if dp else jax.jit(init_collector))(
                dp_keys(jax.random.fold_in(kr, 3)), probs0, tables_dp)
            gib = sum(x.nbytes for x in jax.tree_util.tree_leaves(pool)) / 2 ** 30
            log(f"replay: {K.replay_steps * nc_total} states ({gib:.1f} GiB), collector {nc_total} envs, {1 / K.utd:.2f} "
                f"steps/update, noise {K.noise}")
        else:
            pool, ptr = repl(jnp.zeros((1,))), repl(jnp.zeros((2,), jnp.int32))

        if T.enabled:
            st_r = opt_r.init(actor)
            if ck is not None:
                st_r = checkpoint.restore(ck, "opt_targets", st_r)
            buf = targets_mod.init_buffer(T, W.horizon, n, env.obs.hist_dim, env.obs.goal_dim, env.action_dim, st_r,
                                          start_it, spec.family == "lstm")
            if T.anchor > 0:
                anc = jax.tree_util.tree_map(jnp.copy, actor)
                if ck is not None and "targets_anchor" in checkpoint.names(ck):
                    anc = checkpoint.restore(ck, "targets_anchor", anc)
                buf = {**buf, "anchor": anc}
            buf = repl(buf)
            log(f"action-target buffer: {T.windows} windows x {W.horizon} x {n_total} "
                f"({sum(x.nbytes for x in jax.tree_util.tree_leaves(buf)) / 2**30:.1f} GiB)")
        else:
            buf = repl({"count": jnp.int32(0)})
        del ck
        if dp:
            actor, st_a, critic, st_c, cnorm, samp = (repl(actor), repl(st_a), repl(critic), repl(st_c), repl(cnorm),
                                                      repl(samp))
            if actor_ema is not None:
                actor_ema = repl(actor_ema)
            tables = tables_dp

        actor_step, actor_step_img = self._build_actor_steps(
            env, net, window, tgt_update, sample_resets, use_replay, start_kw, stream, wmodel,
            keep_terms=bool(aux_models) or has_custom_on_update, n_local=n, dp_axis=dp_axis)

        def stats_step(cnorm, samp, outs, tgt):
            xs = outs["cobs_pre" if C.norm_source == "pre" else "cobs"]
            cnorm = critic_mod.update_norm(cnorm, xs.reshape(-1, xs.shape[-1]), C.norm_rate, C.norm_kind,
                                           dp_axis=dp_axis)
            if sampler is not None and "index" in outs:
                samp = sampler.update(samp, outs["index"], tgt / g_max)
            return cnorm, samp

        sync_obs_norm = ("obs_norm" in actor) and (spec.family in ("mlp", "lstm"))
        d_act = (actor["obs_norm"][0].shape[-1]) if sync_obs_norm else 0
        has_ema = actor_ema is not None

        def post_step(actor, actor_ema, critic, st_c, cnorm, samp, outs, k2, ema_decay, ep_live, eval_fit):
            if has_ema:
                actor_ema = ema_update(actor_ema, actor, ema_decay)
            critic, st_c, closs, tgt, cfit = fit_critic(critic, st_c, cnorm, outs, k2, ep_live, eval_fit)
            cnorm, samp = stats_step(cnorm, samp, outs, tgt)
            if sync_obs_norm:
                on = (cnorm[0][:d_act], cnorm[1][:d_act])
                actor = {**actor, "obs_norm": on}
                if has_ema:
                    actor_ema = {**actor_ema, "obs_norm": on}
            return actor, actor_ema, critic, st_c, cnorm, samp, closs, cfit

        j_actor = (jax.pmap(actor_step, axis_name=dp_axis, donate_argnums=(1, 4, 10)) if dp
                   else jax.jit(actor_step, donate_argnums=(1, 4, 10)))
        # eval_fit is static: a traced condition is read back by the host, which then waits for all queued GPU work
        j_post = (jax.pmap(post_step, axis_name=dp_axis,
                           in_axes=(0, 0 if has_ema else None, 0, 0, 0, 0, 0, 0, None, None, None),
                           donate_argnums=(2, 3, 5), static_broadcasted_argnums=(10,)) if dp
                  else jax.jit(post_step, donate_argnums=(2, 3, 5), static_argnums=(10,)))
        j_probs = jax.jit(sampler.probs) if sampler is not None else None
        if draw_bins:
            j_bprobs = jax.jit(sampler.bin_probs)
            j_probs = lambda st: j_bprobs(st, samp_aux)  # noqa: E731
        probs = j_probs(samp) if sampler is not None else probs0

        t0 = time.time()
        j_actor_exact = j_actor_early = j_img = None
        if WMODE == "both":
            j_img = jax.jit(actor_step_img).lower(actor, st_a, critic, cnorm, pool, ptr, key, tables, wp).compile()
        elif WMODE == "backward":
            j_actor_exact = j_actor.lower(actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables,
                                          buf).compile() if cfg.wm.use_after > 0 else None
            j_actor = jax.jit(actor_step, donate_argnums=(1, 4, 10)).lower(
                actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables, buf, wp).compile()
        else:
            if T.steps_early:
                def fn_e(*a):
                    return actor_step(*a, reg_steps=T.steps_early[0])
                j_actor_early = (jax.pmap(fn_e, axis_name=dp_axis, donate_argnums=(1, 4, 10)) if dp
                                 else jax.jit(fn_e, donate_argnums=(1, 4, 10))).lower(
                    actor, st_a, critic, cnorm, state, pool, ptr, probs, dp_keys(key), tables, buf).compile()
            j_actor = j_actor.lower(actor, st_a, critic, cnorm, state, pool, ptr, probs, dp_keys(key), tables,
                                    buf).compile()

        if use_collector:
            if wmodel is not None:
                j_collect = jax.jit(collect, donate_argnums=(1, 2, 3)).lower(
                    actor, cstate, pool, ptr, probs, key, tables, wp, wbuf, jnp.int32(0),
                    *((ex,) if ex is not None else ())).compile()
            elif ex is not None:
                j_collect = jax.jit(collect, donate_argnums=(1, 2, 3)).lower(
                    actor, cstate, pool, ptr, probs, key, tables, None, None, None, ex).compile()
            else:
                j_collect = (jax.pmap(collect, axis_name=dp_axis, donate_argnums=(1, 2, 3)) if dp
                             else jax.jit(collect, donate_argnums=(1, 2, 3))).lower(
                    actor, cstate, pool, ptr, probs, dp_keys(key), tables).compile()
        log(f"compiled the update in {time.time() - t0:.0f} s")
        self._memlog("compiled")

        evs = self._init_evaluators(env, spec)
        E = cfg.eval
        probes = None
        if cfg.sampler.probe_share > 0:
            from ..samplers.probes import EvalGuidedResets
            from .probe import make_probe
            probes = EvalGuidedResets(built.space, cfg.sampler, n, cfg.run.seed)
            probe_run = make_probe(task.eval_env(env), probes.steps, act_apply)
            log(f"evaluation-guided resets: {len(probes.tiles)} tiles, {n} probes of {probes.steps} steps every "
                f"{cfg.sampler.probe_every} updates from update {cfg.sampler.probe_start}, share "
                f"{cfg.sampler.probe_share}")

        def col_step(kc):
            nonlocal cstate, pool, ptr, wp, wbuf, w_ptr, w_filled, ex
            exa = (ex,) if ex is not None else ()
            if wmodel is not None:
                res = j_collect(actor, cstate, pool, ptr, probs, kc, tables, wp, wbuf, jnp.int32(w_ptr), *exa)
                cstate, pool, ptr, ct, wp, wbuf = res[:6]
                w_ptr = (w_ptr + 1) % K.replay_steps
                w_filled = min(w_filled + 1, K.replay_steps)
            else:
                res = j_collect(actor, cstate, pool, ptr, probs, dp_keys(kc), tables,
                                *((None, None, None) + exa if exa else ()))
                cstate, pool, ptr, ct = res[:4]
            if ex is not None:
                ex = res[-1]
            return ct

        w_ptr, w_filled = 0, 0
        warm = K.warmup if (use_collector and not self.resume) else 0
        if warm:
            t_w = time.time()
            for j in range(warm):
                col_step(jax.random.fold_in(key, 500 + j))
            log(f"collector warmup: {warm} steps in {time.time() - t_w:.1f} s")

        hist_exam, ex_k_now = [], 0
        logf = open(out / "log.jsonl", "a")
        t_start, env_steps = time.time() - wall0, env_steps0
        col_acc, col_terms, hist_rows = 0.0, [], []
        hist_probe, probes_focus = [], None
        budget_s = 3600 * cfg.run.hours if cfg.run.hours > 0 else None
        it = start_it
        live = {"fail": False, "crit_ep": C.epochs, "reg_late": False}
        events, events_seen, n_ev, hist_pre, skips = [], set(), 0, [], repl(jnp.zeros(2))
        ahead_tok = None

        for it in range(start_it, cfg.run.updates + 1):
            out_of_time = budget_s is not None and time.time() - t_start >= budget_s
            last = it == cfg.run.updates or out_of_time
            if it % cfg.run.ckpt_every == 0 or last:
                self._save_light(env, spec, actor, actor_ema, it, time.time() - t_start, env_steps, unrepl=unrepl)
            if (it % cfg.run.full_ckpt_every == 0 and it > start_it) or last:
                self._save_full(actor, actor_ema, critic, cnorm, st_a, st_c, samp, buf, wmodel, wp, w_st, aux_st,
                                it, time.time() - t_start, env_steps, n_ema, unrepl=unrepl)
            if self._eval_due(evs, it) or (last and evs and E.every > 0):
                t_start += self._run_eval(evs, actor, actor_ema, it, time.time() - t_start, unrepl=unrepl)
            if last:
                break

            key, k1, k2 = jax.random.split(key, 3)
            t1 = time.time()
            if _nvtx is not None and it == _PROF[0]:
                _nvtx.push_range("PROFILE")
            if exams is not None:
                ex, front, ex_rec = exams.step(it, ex, lambda: j_hard(samp, samp_aux))
                if front is not None:
                    samp_aux = {**samp_aux, "front": jnp.asarray(front),
                                "front_share": jnp.float32(SC.exams.frontier_share)}
                if ex_rec is not None:
                    hist_exam.append({"update": it, **ex_rec})
                    log(json.dumps({"update": it, **ex_rec}))
                if start_exam and exams.k != ex_k_now:
                    ex_k_now = exams.k
                    tables = {**tables, "sampler/ex_k": jnp.int32(ex_k_now)}
            if W.fail_penalty and it >= W.fail_penalty[1] and not live["fail"]:
                live["fail"] = True
                tables = {**tables, "learner/fail_pen": jnp.float32(W.fail_penalty[0])}
                events.append(f"fail_penalty {W.fail_penalty[0]}")
            if C.epochs_late and it >= C.epochs_late[1] and live["crit_ep"] != C.epochs_late[0]:
                live["crit_ep"] = int(C.epochs_late[0])
                events.append(f"critic_epochs {live['crit_ep']}")
            if j_actor_early is not None and it + 1 >= T.steps_early[1] and not live["reg_late"]:
                live["reg_late"] = True
                events.append(f"regression_steps {T.steps}")
            a_eval = actor_ema if actor_ema is not None else actor
            if stream is not None and it >= cfg.sampler.stream.start:
                tables = stream.step(it, a_eval, wp, jax.random.fold_in(kr, 78), tables, log)
                if "stream on" not in events_seen:
                    events_seen.add("stream on")
                    events.append("stream on")
                    self._memlog(f"stream on {it}")
            if pre_exams is not None and pre_exams.due(it):
                hist_pre.append(pre_exams.run(it, a_eval, wp, jax.random.fold_in(kr, 79), tables))
                self._memlog(f"pre_exam {it}")
            for ev_ in events[n_ev:]:
                log(f"update {it}: {ev_}")
            n_ev = len(events)

            if use_collector:
                col_acc += 1.0 / K.utd
                n_col = int(col_acc) + (max(cfg.wm.collect_warmup if not warm else 0, cfg.wm.window + 1 - warm, 0)
                                        if (wmodel is not None and it == start_it) else 0)
                for j in range(n_col):
                    col_terms.append(stage("collector", col_step, jax.random.fold_in(k1, 100 + j)))
                col_acc -= int(col_acc)

            wm_rec = {}
            if wmodel is not None and it >= cfg.wm.start and it % cfg.wm.every == 0:
                wp, w_st, wl, wnse = stage("wm_fit", j_wfit, wp, w_st, wbuf, jnp.int32(w_ptr), jnp.int32(w_filled),
                                           jax.random.fold_in(k2, 23))
                wm_rec = {"wm_loss": wl, "wm_err": wnse}

            wm_on = wmodel is not None and it >= cfg.wm.use_after
            if WMODE == "both":
                if not wm_on:
                    tables, task_log = task_update(it + 1, tables, None, task_log)
                    continue
                actor, st_a, outs, loss, gnorm, stats = stage("actor_step", j_img, actor, st_a, critic, cnorm,
                                                              pool, ptr, k1, tables, wp)
            elif WMODE == "backward" and wm_on:
                actor, st_a, state, outs, loss, gnorm, buf, stats = stage(
                    "actor_step", j_actor, actor, st_a, critic, cnorm, state, pool, ptr, probs, k1, tables, buf, wp)
            else:
                ja = j_actor_exact if j_actor_exact is not None else j_actor
                if j_actor_early is not None and not live["reg_late"]:
                    ja = j_actor_early
                actor, st_a, state, outs, loss, gnorm, buf, stats = stage(
                    "actor_step", ja, actor, st_a, critic, cnorm, state, pool, ptr, probs, dp_keys(k1), tables, buf)

            if OP.halt_grad_norm > 0 and not T.enabled:
                gn = float(unrepl(gnorm))
                if not (np.isfinite(gn) and gn <= OP.halt_grad_norm):
                    log(f"actor gradient norm {gn} at update {it} above learner.optim.halt_grad_norm: stopping")
                    (out / "HALTED").write_text(json.dumps({"update": it, "grad_norm": gn, "env_steps": env_steps}))
                    return it
            hist_rows.append(stats)
            for i, nm in enumerate(aux_st):
                aux_st[nm] = j_aux[nm](aux_st[nm], outs, jax.random.fold_in(k2, 41 + i))
                tables = {**tables, f"aux/{nm}": aux_st[nm]}

            ema_dec = jnp.float32(ema_mod.decay_at(L.ema, n_ema)) if has_ema else jnp.float32(0.0)
            ep_arg = jnp.int32(live["crit_ep"]) if C.epochs_late else None
            eval_fit = it % cfg.run.log_every == 0
            actor, actor_ema, critic, st_c, cnorm, samp, closs, cfit = stage(
                "post_step", j_post, actor, actor_ema, critic, st_c, cnorm, samp, outs, dp_keys(k2),
                ema_dec, ep_arg, eval_fit)
            if has_ema:
                n_ema += 1
            if OP.skip_grad_norm > 0 or C.skip_loss > 0:
                skips = skips + jnp.stack([stats.get("skip_actor", repl(jnp.float32(0.0))),
                                           (cfit[:, -1] if dp else cfit[-1]) if C.skip_loss > 0 else repl(jnp.float32(0.0))],
                                          axis=-1)
            if sampler is not None:
                probs = stage("sampler", j_probs, samp)
            elif (it + 1) % cfg.sampler.env_reset_every == 0:
                probs = stage("sampler", j_pool, dp_keys(jax.random.fold_in(k2, 11)), tables)
            if has_custom_on_update:
                if not dp:
                    tables, task_log = stage("task_update", task_update, it + 1, tables, outs, task_log)
                elif declared:
                    t_host, task_log = stage("task_update", task_update, it + 1, unrepl(tables), unrepl(outs), task_log)
                    tables = repl(t_host)

            if probes is not None:
                if probes.due(it):
                    pol = actor_ema if actor_ema is not None else actor
                    prec = probes.sweep(lambda f0: jax.device_get(probe_run(pol, jnp.asarray(f0), tables)), SC.draw)
                    self._memlog(f"probes {it}")
                    hist_probe.append({"update": it, **prec})
                    if draw_bins:
                        fb, sh = probes.bin_focus
                        samp_aux = {**samp_aux, **({"focus": jnp.asarray(fb)} if fb is not None else {}),
                                    "fshare": jnp.float32(sh)}
                if probes.focus is not None and not draw_bins:
                    sh = cfg.sampler.probe_share
                    probes_focus = probes_focus if probes_focus is not None and probes_focus[0] is probes.focus \
                        else (probes.focus, jnp.asarray(probes.focus))
                    probs = (1.0 - sh) * probs + sh * probes_focus[1]

            if _AHEAD and it % cfg.run.log_every != 0:
                if ahead_tok is not None:
                    jax.block_until_ready(ahead_tok)
                ahead_tok = closs
            else:
                jax.block_until_ready(critic)
                ahead_tok = None
            if _nvtx is not None and it == _PROF[0] + _PROF[1] - 1:
                _nvtx.pop_range()
            stage.tick()
            env_steps += n_total * W.horizon

            if it % cfg.run.log_every == 0:
                ok_fin = self._write_log_row(
                    logf, env, built, it, time.time() - t_start, time.time() - t1, env_steps,
                    loss, gnorm, closs, cfit, hist_rows, col_terms, ptr, use_collector,
                    wm_rec, events, hist_pre, stream, skips, task_log, hist_probe, hist_exam, ndev=ndev)
                events, n_ev, hist_pre, task_log, hist_probe, hist_exam = [], 0, [], {}, [], []
                hist_rows, col_terms = [], []
                if not ok_fin:
                    log(f"non-finite loss at update {it}: stopping, run diverged")
                    (out / "DIVERGED").write_text(str(it))
                    return it

        if evs and E.final_window:
            self._memlog("training done")
            pool = cstate = buf = state = wbuf = ex = None  # noqa: F841
            gc.collect()
            self._run_final_window_eval(evs, spec)
        (out / "DONE").write_text(str(it))
        return it
