"""The evaluation runner: evaluates a run's light checkpoints with an evaluation protocol and writes a JSON result
with provenance (library version, config hash, checkpoint hash, simulator, GPU)."""

import hashlib
import json
import time
from pathlib import Path

PROTOCOL_KEYS = {"name", "help", "family", "physics", "solver_iterations", "precision", "starts", "seed",
                 "ref_vel_point", "envs", "scenario", "cases", "reps", "steps", "settle", "dr",
                 "reset_noise", "dataset", "library", "batch", "chunk", "subset", "per_clip"}


def load_protocol(name_or_path, configs_root=None):
    """A protocol of configs/eval/ by name, or a path or `nablapo:eval/<name>.toml` reference."""
    from ..config.loader import config_path, parse_text
    p = config_path(name_or_path)
    if not p.suffix:
        from ..config.loader import configs_root as root
        p = (Path(configs_root) if configs_root else root(None)) / "eval" / f"{name_or_path}.toml"
    text = p.read_text()
    proto = parse_text(text, p.name)
    unknown = set(proto) - PROTOCOL_KEYS
    if unknown:
        raise ValueError(f"{p}: unknown protocol keys {sorted(unknown)}")
    proto["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return proto


def light_checkpoints(run):
    return sorted((int(p.stem.split("_")[1]), p) for p in (Path(run) / "ckpt").glob("actor_*.npz"))


def plan_v1(run, dense_hours=1.0):
    """The checkpoints of the v1 protocol: every light checkpoint of the first dense_hours of training, then every
    1000 updates, and the last one (checkpoints after a divergence skipped)."""
    from ..core import checkpoint
    cks = light_checkpoints(run)
    div = Path(run) / "DIVERGED"
    if div.exists():
        cks = [(u, p) for u, p in cks if u < int(div.read_text().strip())]
    if not cks:
        return []
    keep = set()
    for u, p in cks:
        if u == 0:
            continue
        if u % 1000 == 0 or checkpoint.read_meta(p)["wall_s"] <= 3600 * dense_hours:
            keep.add(u)
    keep.add(cks[-1][0])
    return sorted(keep)


def provenance(run, ckpt_path, protocol):
    import jax

    from .. import __version__
    cfg_text = (Path(run) / "config.resolved.toml").read_bytes()
    return {"nablapo": __version__, "config_sha256": hashlib.sha256(cfg_text).hexdigest(),
            "checkpoint_sha256": hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest(),
            "protocol": protocol["name"], "protocol_sha256": protocol["sha256"], "simulator": protocol["physics"],
            "gpu": jax.devices()[0].device_kind, "date": time.strftime("%Y-%m-%dT%H:%M:%S")}


class RunEvaluator:
    """Evaluates checkpoints of one run directory with one protocol."""

    def __init__(self, run, protocol):
        from ..config import resolve
        from ..core.trainer import actor_spec_for, jax_setup
        from ..tasks import registry
        jax_setup()
        self.run = Path(run)
        self.cfg = resolve(self.run / "config.resolved.toml").config
        self.protocol = load_protocol(protocol)
        self.task = registry.get(self.cfg.task.family)(self.cfg.task)
        lib = self.task.library()
        probe_env = self.task.make_env(lib, eval_mode=True)
        self.spec = actor_spec_for(probe_env, self.cfg)
        del probe_env  # its device tables (a compact library's are large) before the evaluator's
        self.ev = self.task.evaluator(self.protocol, {"actor_spec": self.spec, "lib": lib})

    def evaluate(self, ckpt_path):
        import jax

        from ..core import checkpoint
        from ..nets import actor as actor_net
        arrays, meta = checkpoint.read(ckpt_path)
        template = actor_net.init(jax.random.PRNGKey(0), self.spec)
        actor = checkpoint.restore(arrays, "actor", template)
        t0 = time.time()
        rec = self.ev.evaluate(actor)
        rec.update(update=meta["update"], wall_s=meta["wall_s"], actor=meta.get("actor"),
                   seconds=round(time.time() - t0, 1), provenance=provenance(self.run, ckpt_path, self.protocol))
        return rec


def evaluate_run(run, protocol, updates=None, out=None, log=print):
    """Evaluate the given updates (default: plan_v1) of a run into `out` (default RUN/eval_<protocol>.json); updates
    already in the file are skipped."""
    run = Path(run)
    out = Path(out) if out else run / f"eval_{Path(str(protocol)).stem}.json"
    res = json.loads(out.read_text()) if out.exists() else {"run": run.name, "results": {}}
    cks = dict(light_checkpoints(run))
    todo = [u for u in (updates if updates is not None else plan_v1(run)) if str(u) not in res["results"]]
    if not todo:
        return res
    ev = RunEvaluator(run, protocol)
    res["protocol"] = ev.protocol
    sidecar = ev.protocol.get("per_clip", "json") == "sidecar"
    if sidecar:  # per-clip results (and the clip names) only in <out>_<update>.npz beside the JSON
        res["clips"] = len(ev.ev.names)
    else:
        res["clips"] = ev.ev.names
    for u in todo:
        rec = ev.evaluate(cks[u])
        if sidecar:
            import numpy as np
            side = out.with_name(f"{out.stem}_{u}.npz")
            np.savez_compressed(side, **ev.ev.last_per_clip)
            rec["per_clip_file"] = side.name
        res["results"][str(u)] = rec
        out.write_text(json.dumps(res))
        log(json.dumps({"update": u, **{k: rec[k] for k in ("full_norm_return", "failed_clips", "return",
                                                             "alive_frac", "wall_s", "seconds") if k in rec}}))
    return res
