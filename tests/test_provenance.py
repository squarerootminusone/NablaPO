"""Sanitized runtime provenance collection, redaction, and leak-safety checks (CPU)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from nablapo.core import provenance

ROOT = Path(__file__).resolve().parents[1]


def _load_check_public():
    spec = importlib.util.spec_from_file_location("check_public", ROOT / "tools" / "check_public.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sanitize_xla_flags_redacts_paths():
    raw = (
        "--xla_gpu_enable_command_buffer=+WHILE,+CUSTOM_CALL "
        "--xla_gpu_command_buffer_scheduling_mode=CONCURRENT "
        "--xla_gpu_graph_min_graph_size=1 "
        "--xla_dump_to=/" + "scratch/alice/hlo_out "
        "--xla_load_autotune_cache_from=/" + "home/alice/auto.bin"
    )
    got = provenance.sanitize_xla_flags(raw)
    assert got == [
        "--xla_gpu_enable_command_buffer=+WHILE,+CUSTOM_CALL",
        "--xla_gpu_command_buffer_scheduling_mode=CONCURRENT",
        "--xla_gpu_graph_min_graph_size=1",
        "--xla_dump_to=<redacted>",
        "--xla_load_autotune_cache_from=<redacted>",
    ]


def test_sanitize_dk_env_drops_path_knobs():
    env = {
        "DK_FP64": "0",
        "DK_MAXCON": "64",
        "DK_CACHE_DIR": "/" + "scratch/alice/dk-cache",
        "DK_ASSETS_DIR": "~/assets",
        "DK_CUSTOM_PATH": "/" + "home/alice/something",
        "DK_EMPTY": "   ",
        "UNRELATED": "foo",
    }
    assert provenance.sanitize_dk_env(env) == {"DK_FP64": "0", "DK_MAXCON": "64"}


def test_collect_write_summary_and_leak_safety(tmp_path):
    cfg = SimpleNamespace(
        task=SimpleNamespace(family="toy"),
        learner=SimpleNamespace(
            num_envs=1024,
            window=SimpleNamespace(horizon=64, remat=False, unroll=1),
            optim=SimpleNamespace(muon_precision="tf32"),
            actor=SimpleNamespace(precision="bf16x"),
        ),
    )
    env = {
        "XLA_FLAGS": "--xla_gpu_command_buffer_scheduling_mode=CONCURRENT --xla_dump_to=/" + "scratch/u/hlo",
        "DK_FP64": "0",
        "DK_CACHE_DIR": "/" + "home/u/cache",
        "NABLAPO_HOST_AHEAD": "1",
        "SLURM_JOB_ID": "1234567",
        "USER": "alice",
    }
    rec = provenance.collect(cfg, gpu="NVIDIA GH200 120GB", num_gpus=1, env=env)
    assert rec["schema"] == provenance.SCHEMA_VERSION
    assert "nablapo" in rec["repos"] and "sha" in rec["repos"]["nablapo"]
    assert rec["runtime"]["gpu"] == "NVIDIA GH200 120GB" and rec["runtime"]["num_gpus"] == 1
    assert rec["learner"] == {
        "task_family": "toy",
        "num_envs": 1024,
        "horizon": 64,
        "remat": False,
        "unroll": 1,
        "muon_precision": "tf32",
        "actor_precision": "bf16x",
    }
    assert rec["flags"]["dk_env"] == {"DK_FP64": "0"}
    assert rec["flags"]["xla_flags"] == [
        "--xla_gpu_command_buffer_scheduling_mode=CONCURRENT",
        "--xla_dump_to=<redacted>",
    ]

    path = provenance.write(tmp_path, rec)
    assert path == tmp_path / "provenance.json"
    blob = path.read_text()
    assert json.loads(blob) == rec

    # Leak linter must report zero findings on the serialized provenance JSON.
    cp = _load_check_public()
    assert cp.check_text(blob, []) == []
    assert "1234567" not in blob and "alice" not in blob

    line = provenance.summary_line(rec)
    assert line.startswith("provenance: nablapo=")
    assert "gpu=NVIDIA GH200 120GB x1" in line
    assert "remat=False" in line and "muon=tf32" in line


def test_external_task_repo_detection(tmp_path, monkeypatch):
    repo = tmp_path / "ext_task_repo"
    pkg = repo / "exttaskpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("class DummyTask:\n    pass\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    monkeypatch.syspath_prepend(str(repo))
    import importlib
    mod = importlib.import_module("exttaskpkg")
    try:
        rec_clean = provenance.collect(task=mod.DummyTask(), env={})
        t = rec_clean["repos"]["task"]
        assert t["module"] == "exttaskpkg" and len(t["sha"]) >= 7 and t["dirty"] is False
        line_clean = provenance.summary_line(rec_clean)
        assert f"exttaskpkg={t['sha']}" in line_clean and f"exttaskpkg={t['sha']}*" not in line_clean

        (pkg / "__init__.py").write_text("class DummyTask:\n    x = 1\n")
        rec_dirty = provenance.collect(task=mod.DummyTask(), env={})
        assert rec_dirty["repos"]["task"]["dirty"] is True
        assert "exttaskpkg=" + rec_dirty["repos"]["task"]["sha"] + "*" in provenance.summary_line(rec_dirty)
    finally:
        sys.modules.pop("exttaskpkg", None)
