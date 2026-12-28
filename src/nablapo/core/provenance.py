"""Sanitized runtime provenance for training and benchmark runs.

Collects git commit SHAs (nablapo, nablaengine, and any external task package), runtime versions, GPU model,
sanitized XLA / DK_* flags, and key learner settings into a small JSON record written to ``<out>/provenance.json``
(and embedded in ``run.jsonl``).

By design, no usernames, hostnames, cluster names, job IDs, or filesystem paths are ever included: path-valued
``DK_*`` knobs and path-bearing ``XLA_FLAGS`` arguments are stripped or redacted so the record is safe to quote
verbatim in public benchmark tables.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

SCHEMA_VERSION = 1

_DK_PATH_KEYS = frozenset((
    "DK_ASSETS_DIR",
    "DK_ASSETS_REPO",
    "DK_BENCH_DATA",
    "DK_CACHE_DIR",
    "DK_FIXTURES",
))
_XLA_PATH_MARKERS = ("dump", "path", "dir", "file", "cache", "_to", "_from")
_CUDA_DISTS = (
    "nvidia-cuda-runtime-cu13",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-runtime",
    "jax-cuda13-plugin",
    "jax-cuda12-plugin",
)


def _looks_like_path(value: str) -> bool:
    v = value.strip()
    return v.startswith(("/", "~", "./", "../")) or "/" in v or "\\" in v


def _find_git_root(path: Path) -> Path | None:
    cur = path.resolve()
    if cur.is_file():
        cur = cur.parent
    for p in (cur, *cur.parents):
        if (p / ".git").exists():
            return p
    return None


def _git_info(root: Path) -> dict | None:
    def _run(*args: str) -> str | None:
        try:
            r = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=True,
            )
            return r.stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    sha = _run("rev-parse", "--short", "HEAD")
    if not sha:
        return None
    branch = _run("rev-parse", "--abbrev-ref", "HEAD")
    status = _run("status", "--porcelain", "--untracked-files=no")
    info: dict = {"sha": sha, "dirty": bool(status)}
    if branch and branch != "HEAD":
        info["branch"] = branch
    return info


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        mod = sys.modules.get(name)
        v = getattr(mod, "__version__", None) if mod is not None else None
        return str(v) if v else None


def _module_file(name: str) -> Path | None:
    mod = sys.modules.get(name)
    f = getattr(mod, "__file__", None) if mod is not None else None
    if f:
        return Path(f)
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        spec = None
    if spec is None:
        return None
    if spec.origin and spec.origin not in ("built-in", "frozen"):
        return Path(spec.origin)
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    return None


def _module_repo(name: str) -> dict | None:
    origin = _module_file(name)
    if origin is not None:
        root = _find_git_root(origin)
        if root is not None:
            info = _git_info(root)
            if info is not None:
                return info
    ver = _pkg_version(name)
    return {"version": ver} if ver else None


def sanitize_xla_flags(raw: str) -> list[str]:
    """Parse XLA_FLAGS into tokens, redacting any flag value that looks like or accepts a path."""
    if not raw or not raw.strip():
        return []
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()
    out: list[str] = []
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kl = k.lower()
            if _looks_like_path(v) or any(m in kl for m in _XLA_PATH_MARKERS):
                out.append(f"{k}=<redacted>")
            else:
                out.append(f"{k}={v}")
        elif _looks_like_path(tok):
            out.append("<redacted>")
        else:
            out.append(tok)
    return out


def sanitize_dk_env(env: dict[str, str] | os._Environ[str]) -> dict[str, str]:
    """Keep non-empty DK_* settings, dropping path-valued knobs and any value containing path separators."""
    out: dict[str, str] = {}
    for k in sorted(env):
        if not k.startswith("DK_") or k in _DK_PATH_KEYS:
            continue
        v = str(env[k]).strip()
        if not v or _looks_like_path(v):
            continue
        out[k] = v
    return out


def _cuda_version() -> str | None:
    for dist in _CUDA_DISTS:
        ver = _pkg_version(dist)
        if ver:
            return ver
    return None


def _learner_summary(cfg) -> dict:
    if cfg is None:
        return {}
    out: dict = {}
    task_cfg = getattr(cfg, "task", None)
    if task_cfg is not None and hasattr(task_cfg, "family"):
        out["task_family"] = task_cfg.family
    L = getattr(cfg, "learner", None)
    if L is None:
        return out
    if hasattr(L, "num_envs"):
        out["num_envs"] = int(L.num_envs)
    W = getattr(L, "window", None)
    if W is not None:
        for attr in ("horizon", "remat", "unroll"):
            if hasattr(W, attr):
                out[attr] = getattr(W, attr)
    OP = getattr(L, "optim", None)
    if OP is not None and hasattr(OP, "muon_precision"):
        out["muon_precision"] = OP.muon_precision
    A = getattr(L, "actor", None)
    if A is not None and hasattr(A, "precision"):
        out["actor_precision"] = A.precision
    return out


def collect(cfg=None, *, task=None, gpu: str | None = None, num_gpus: int | None = None,
            env=None, extra_modules: tuple[str, ...] = ()) -> dict:
    """Collect a sanitized provenance dictionary safe for logging and public benchmark tables."""
    e = os.environ if env is None else env
    repos: dict[str, dict] = {}
    for mod in ("nablapo", "nablaengine", *extra_modules):
        info = _module_repo(mod)
        if info is not None:
            repos[mod] = info
    if task is not None:
        top = (getattr(task.__class__, "__module__", "") or "").split(".")[0]
        if top and top not in ("nablapo", "builtins", "__main__") and top not in repos:
            info = _module_repo(top)
            if info is not None:
                repos["task"] = {"module": top, **info}

    runtime: dict = {
        "python": ".".join(str(x) for x in sys.version_info[:3]),
        "jax": _pkg_version("jax"),
        "jaxlib": _pkg_version("jaxlib"),
        "cuda": _cuda_version(),
    }
    if gpu is not None:
        runtime["gpu"] = str(gpu)
    if num_gpus is not None:
        runtime["num_gpus"] = int(num_gpus)
    runtime = {k: v for k, v in runtime.items() if v is not None}

    flags = {
        "xla_flags": sanitize_xla_flags(str(e.get("XLA_FLAGS", ""))),
        "dk_env": sanitize_dk_env(e),
        "host_ahead": str(e.get("NABLAPO_HOST_AHEAD", "1")) != "0",
        "stage_timers": str(e.get("NABLAPO_STAGE_TIMERS", "0")) == "1",
    }

    rec: dict = {"schema": SCHEMA_VERSION, "repos": repos, "runtime": runtime, "flags": flags}
    learner = _learner_summary(cfg)
    if learner:
        rec["learner"] = learner
    return rec


def write(out_dir: str | Path, record: dict) -> Path:
    """Write provenance.json into out_dir and return its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "provenance.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def summary_line(record: dict) -> str:
    """Format a compact one-line provenance summary for run logs."""
    repos = record.get("repos", {})
    repo_parts = []
    for key, info in repos.items():
        label = info.get("module", key)
        ref = info.get("sha") or info.get("version") or "?"
        if info.get("dirty"):
            ref += "*"
        repo_parts.append(f"{label}={ref}")

    rt = record.get("runtime", {})
    rt_parts = []
    if "gpu" in rt:
        n = rt.get("num_gpus")
        rt_parts.append(f"gpu={rt['gpu']} x{n}" if n else f"gpu={rt['gpu']}")
    if "jax" in rt:
        rt_parts.append(f"jax={rt['jax']}")

    lrn = record.get("learner", {})
    lrn_parts = []
    for k, short in (("num_envs", "envs"), ("horizon", "H"), ("remat", "remat"),
                     ("unroll", "unroll"), ("muon_precision", "muon")):
        if k in lrn:
            lrn_parts.append(f"{short}={lrn[k]}")

    fl = record.get("flags", {})
    fl_parts = [f"xla={len(fl.get('xla_flags', ()))}", f"dk={len(fl.get('dk_env', {}))}"]

    groups = [" ".join(g) for g in (repo_parts, rt_parts, lrn_parts, fl_parts) if g]
    return "provenance: " + " | ".join(groups)
