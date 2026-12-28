"""The policy specification (policy_spec.json, format "nablapo.policy/1"): what a released policy needs to run
without the training code, its config or the simulator. It holds no reward, DR, schedule or optimizer fields."""

import dataclasses
import json
from pathlib import Path

import numpy as np

FORMAT = "nablapo.policy/1"


def _segments(segs):
    return [{"name": s.name, "dim": s.dim, "scale": list(s.scale) if isinstance(s.scale, tuple) else s.scale,
             "noise": list(s.noise) if isinstance(s.noise, tuple) else s.noise, "help": s.help} for s in segs]


def observation(layout):
    return {"history": _segments(layout.history), "history_len": layout.history_len,
            **({"current": _segments(layout.current)} if layout.current else {}), "goal": _segments(layout.goal),
            "decoder_tail": layout.decoder_tail, "actor_norm": layout.actor_norm,
            "hist_dim": layout.hist_dim, "goal_dim": layout.goal_dim}


def build_spec(task, env, actor_spec, provenance=None):
    t = task.policy_spec(env)
    spec = {"format": FORMAT, "task": t.get("task", {"name": task.name, "version": 1})}
    if "robot" in t:
        spec["robot"] = t["robot"]
    spec["control"] = t.get("control", {"dt": env.dt})
    spec["observation"] = observation(env.obs)
    spec["network"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(actor_spec).items()}
    if "command" in t:
        spec["command"] = t["command"]
    spec["provenance"] = {"library_version": t.get("library_version"), **(provenance or {})}
    return spec


def write_spec(path, task, env, actor_spec, provenance=None):
    spec = build_spec(task, env, actor_spec, provenance)
    Path(path).write_text(json.dumps(spec, indent=1, default=lambda x: np.asarray(x).tolist()) + "\n")
    return spec


def flat_params(actor):
    """{'enc/0/w': array, 'enc/0/b': ..., 'dec/...'}: the actor's parameters under flat names (normalised hidden
    layers also 'g' and 'beta')."""
    out = {}
    for part in ("enc", "dec", "net", "experts", "gate"):
        for i, layer in enumerate(actor.get(part, [])):
            for name, x in zip(("w", "b", "g", "beta"), layer):
                out[f"{part}/{i}/{name}"] = np.asarray(x, np.float32)
    if "obs_norm" in actor:
        out["obs_norm/mean"], out["obs_norm/var"] = (np.asarray(x, np.float32) for x in actor["obs_norm"])
    return out
