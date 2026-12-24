"""Data collector and replay: collector envs run the current policy with action noise and the reset sampler, and
write their states (TaskEnv.compact rows) into a FIFO replay; windows start from states drawn from the filled part."""

import jax
import jax.numpy as jnp

from .tree import select
from .windows import batched


def init_replay(env, cstate, rows):
    """A replay of `rows` copies of the collector states shaped (rows, nc, ...), with only the first row counted as
    filled. Returns (pool, ptr) with ptr = [write row, number of filled entries]."""
    nc = cstate.index.shape[0]
    pool = jax.tree_util.tree_map(lambda x: jnp.tile(x[None], (rows,) + (1,) * x.ndim), env.compact(cstate))
    return pool, jnp.array([1 % rows, nc], jnp.int32)


def make_collect(env, cfg, max_ep, actor_apply, sample_resets, skip=None, wmodel=None, exams=None):
    """collect(actor, cstate, pool, ptr, probs, key, tables[, wp, wbuf, wptr][, ex=]) -> (cstate, pool, ptr,
    termination rate[, wp, wbuf][, ex]); with a world model (wmodel) the transition (model state before, model action,
    true successor before any reset, episode end, finite) also goes into its replay row wptr and its normalisers.
    exams (sampler.exams): ExamColumns; the exam state ex (samplers.exams.init_device) is passed and returned."""

    def collect(actor, cstate, pool, ptr, probs, key, tables, wp=None, wbuf=None, wptr=None, ex=None):
        f = batched(env, tables)
        nc = cstate.index.shape[0]
        k1, k2, k3 = jax.random.split(key, 3)
        hist, goal = f["policy_obs"](cstate, jax.random.split(k1, nc))
        a = actor_apply(actor, hist, goal)
        mem = getattr(env, "mem_dim", 0)  # recurrent actors: no noise on the memory
        eps = cfg.noise * jax.random.normal(k2, (nc, a.shape[-1] - mem))
        a = a.at[:, :a.shape[-1] - mem].add(eps) if mem else a + eps
        s2 = f["step"](cstate, a)
        term = f["terminated"](s2)
        if wmodel is not None:
            e = f["env"]
            x0, x1 = e.wm_vec(cstate), e.wm_vec(s2)
            ok = jnp.all(jnp.isfinite(x1), -1)
            dn = term | f["truncated"](s2) | (s2.ep >= max_ep)
            ctx = e.wm_ctx(cstate) if wmodel.ctx_dim else jnp.zeros((nc, 0))
            wp, wbuf = wmodel.record(wp, wbuf, wptr, x0, e.wm_action(cstate, a), x1, dn, ok, ctx)
        done = term | f["truncated"](s2) | (s2.ep >= max_ep)
        if ex is None:
            s_next = select(done, sample_resets(k3, probs, tables, nc), s2, skip)
        else:
            ex, done, ex_new = exams.step(f, ex, s2, term, done)
            s_next = select(done, exams.resets(k3, probs, tables, ex, ex_new, f), s2, skip)
            s_next = exams.clamp(s_next, ex)
        rows = pool["index"].shape[0]
        psize = rows * nc
        pool = jax.tree_util.tree_map(lambda p, v: p.at[ptr[0]].set(v), pool, env.compact(s_next))
        ptr = jnp.stack([(ptr[0] + 1) % rows, jnp.minimum(ptr[1] + nc, psize)])
        out = (s_next, pool, ptr, jnp.mean(term)) + ((wp, wbuf) if wmodel is not None else ())
        return out + (ex,) if ex is not None else out

    return collect


class ExamColumns:
    """The device side of the exams (sampler.exams): the first ex["k"] collector columns are exam columns. An exam
    column ends only at a fall or the clip end (no time limit: its episode counter is clamped below max_ep); the
    per-clip exam table takes each finished exam: margin = the episode's max danger ratio (hazard features against
    the termination thresholds), a failure 1 + 0.1 (k - 1) for the k-th in a row; failure frame, -1 passed; update. A
    column whose mode changes resets into the new one; columns that reset into an exam take the next clips of the
    host's queue and start at the clip's first frame.

    draw_frames(key, probs, tables, size) -> reset frames of the reset sampler; reset_at(f, keys, frames) -> states."""

    def __init__(self, clip_starts, n_cols, max_ep, horizon, thresholds, draw_frames):
        self.starts = jnp.asarray(clip_starts, jnp.int32)
        self.n_clips, self.nc = int(len(clip_starts)), n_cols
        self.cap = max(1, max_ep - horizon - 1)  # exam episode counter clamp
        self.thr = tuple(float(x) for x in thresholds)  # TaskEnv.hazard_thresholds: hazard_features (margin, rate) pairs
        self.draw_frames = draw_frames

    def step(self, f, ex, s2, term, done):
        """One collector step: (ex, done, new exam mask)."""
        on, c = ex["on"], ex["clip"]
        tgt = jnp.arange(self.nc) < ex["k"]
        hf = f["hazard_features"](s2)  # tracking: [h - dz, rate, t - dtilt, rate]
        dr = 1.0 - hf[:, 0] / self.thr[0]  # danger ratio: the largest |error| / threshold
        for i in range(1, len(self.thr)):
            dr = jnp.maximum(dr, 1.0 - hf[:, 2 * i] / self.thr[i])
        run = jnp.maximum(ex["run"], dr)
        done_ex = term | f["truncated"](s2)
        rec = on & done_ex
        idx = jnp.where(rec, c, self.n_clips)  # (slot n_clips: dump for the columns without a result)
        kf = jnp.where(term, ex["kf"][c] + 1, 0)
        d = jnp.where(term, 1.0 + 0.1 * (kf - 1), jnp.minimum(run, 0.999))
        done = jnp.where(on, done_ex, done) | (on != tgt)
        new_ex = tgt & done
        r = jnp.cumsum(new_ex.astype(jnp.int32)) - 1
        nxt = ex["queue"][(ex["qptr"] + r) % ex["queue"].shape[0]]
        ex = {**ex, "d": ex["d"].at[idx].set(d), "kf": ex["kf"].at[idx].set(kf),
              "t": ex["t"].at[idx].set(ex["it"].astype(jnp.float32)),
              "ff": ex["ff"].at[idx].set(jnp.where(term, s2.index, -1).astype(ex["ff"].dtype)),
              "on": tgt, "clip": jnp.where(new_ex, nxt, c), "run": jnp.where(done, 0.0, run),
              "qptr": ex["qptr"] + jnp.sum(new_ex.astype(jnp.int32)),
              "ends": ex["ends"] + jnp.sum(rec.astype(jnp.float32)),
              "fails": ex["fails"] + jnp.sum((rec & term).astype(jnp.float32))}
        return ex, done, new_ex

    def resets(self, key, probs, tables, ex, ex_new, f):
        """The reset states of all columns: the reset sampler's, with the new exam columns at their clip's first
        frame."""
        k1, k2 = jax.random.split(key)
        fr = self.draw_frames(k1, probs, tables, self.nc)
        fr = jnp.where(ex_new, self.starts[ex["clip"]], fr)
        return f["reset"](jax.random.split(k2, self.nc), fr)

    def clamp(self, s, ex):
        return s._replace(ep=jnp.where(ex["on"], jnp.minimum(s.ep, self.cap), s.ep).astype(s.ep.dtype))


def exam_start_pick(key, m, rows, nc, k, frac):
    """m replay entries (sampler.start_exam_share): row uniform over the `rows` filled rows; column from the exam
    columns [0, k) with probability frac (when k > 0), else from [k, nc) (when k < nc); k may be traced. The replay
    is rows of nc collector columns (entry p is column p % nc, row p // nc)."""
    kr, ku, ke, kp = jax.random.split(key, 4)
    r = jax.random.randint(kr, (m,), 0, jnp.maximum(rows, 1))
    k = jnp.asarray(k, jnp.int32)
    u = jax.random.uniform(ku, (m,))
    col_ex = jnp.floor(jax.random.uniform(ke, (m,)) * jnp.maximum(k, 1)).astype(jnp.int32)
    col_pr = k + jnp.floor(jax.random.uniform(kp, (m,)) * jnp.maximum(nc - k, 1)).astype(jnp.int32)
    use_ex = ((u < frac) & (k > 0)) | (k >= nc)
    col = jnp.where(use_ex, jnp.minimum(col_ex, jnp.maximum(k - 1, 0)), jnp.minimum(col_pr, nc - 1))
    return r, col


def draw_starts(env, pool, ptr, n, key, tables, exam_share=None, nc=None, merge=None,
                v_fn=None, low_val_temp=0.0, low_val_floor=0.25, low_val_mult=4):
    """n start states drawn uniformly from the filled replay, with fresh RNG keys (a state drawn twice does not replay
    the same sensor noise); exam_share (sampler.start_exam_share >= 0): from the exam columns with that probability
    (exam_start_pick, the live exam column count in tables["sampler/ex_k"]; nc collector columns). merge(rows, key,
    tables) -> rows: replaces some drawn rows (the deployment stream, core.wm_play.Stream.merge).
    low_val_temp > 0: oversample low_val_mult * n uniform candidates, score with v_fn(cand), and draw n without
    replacement via Gumbel-top-k weighted toward lower-V(s) states with floor low_val_floor."""
    k1, k2, k3 = jax.random.split(key, 3)
    use_lv = (low_val_temp > 0.0) and (v_fn is not None) and (exam_share is None)
    m = int(n) * int(low_val_mult) if use_lv else int(n)
    nc_ = pool["index"].shape[1]
    n_rows = jnp.maximum(ptr[1] // nc_, 1)
    if exam_share is None:
        kr, kc = jax.random.split(k1)
        pr = jax.random.randint(kr, (m,), 0, n_rows)
        pc = jax.random.randint(kc, (m,), 0, nc_)
    else:
        pr, pc = exam_start_pick(k1, m, n_rows, nc_, tables["sampler/ex_k"], exam_share)
    e = env.bind(tables)
    rows = jax.tree_util.tree_map(lambda x: x[pr, pc], pool)
    if merge is not None:
        rows = merge(rows, jax.random.fold_in(k1, 23), tables)
    start = e.restore(rows) if getattr(e, "batched", False) else jax.vmap(e.restore)(rows)
    if use_lv:
        v = jax.lax.stop_gradient(v_fn(start))
        med = jnp.nanmedian(v)
        med = jnp.where(jnp.isfinite(med), med, 0.0)
        v = jnp.where(jnp.isfinite(v), v, med)
        iqr = jnp.quantile(v, 0.75) - jnp.quantile(v, 0.25)
        scale = jnp.maximum(jnp.where(iqr > 1e-4, iqr / 1.349, jnp.std(v)), 1e-4)
        z = jnp.clip((v - med) / scale, -5.0, 5.0)
        w = low_val_floor + (1.0 - low_val_floor) * jax.nn.sigmoid(-low_val_temp * z)
        u = jax.random.uniform(k3, (m,), minval=1e-7, maxval=1.0 - 1e-7)
        _, sel = jax.lax.top_k(jnp.log(w) - jnp.log(-jnp.log(u)), int(n))
        start = jax.tree_util.tree_map(lambda x: x[sel], start)
    if hasattr(start, "key"):
        start = start._replace(key=jax.random.split(jax.random.fold_in(k2, 1), n))
    return start
