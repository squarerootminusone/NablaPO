"""TOML loading, validation and the documented merge order (CPU)."""

import textwrap

import pytest

from nablapo.config import ConfigError, resolve


@pytest.fixture
def root(tmp_path):
    (tmp_path / "MANIFEST.toml").write_text("")
    (tmp_path / "tech").mkdir()

    def block(name, body):
        (tmp_path / "tech" / f"{name}.toml").write_text(textwrap.dedent(body))

    block("noise", """
        name = "noise"
        [params]
        sigma = 0.05
        [defaults.tracking]
        sigma = 0.07
        [sets]
        "learner.window.act_noise" = "{sigma}"
    """)
    block("noise2", """
        name = "noise2"
        overrides = ["noise"]
        [params]
        [sets]
        "learner.window.act_noise" = 0.2
    """)
    block("noise3", """
        name = "noise3"
        [params]
        [sets]
        "learner.window.act_noise" = 0.3
    """)
    return tmp_path


def write(root, name, body):
    p = root / name
    p.write_text(textwrap.dedent(body))
    return p


def test_defaults_and_family(root):
    p = write(root, "c.toml", '[task]\nfamily = "tracking"\n')
    r = resolve(p)
    assert r.values["learner.window.horizon"] == 32 and r.layers["learner.window.horizon"] == "default"
    assert r.layers["task.physics"] == "family:tracking"


def test_block_params_family_defaults_and_overrides(root):
    p = write(root, "c.toml", 'techniques = ["noise"]\n[task]\nfamily = "tracking"\n')
    r = resolve(p)
    assert r.values["learner.window.act_noise"] == 0.07 and r.layers["learner.window.act_noise"] == "tech:noise"
    p = write(root, "d.toml", 'techniques = ["noise"]\n[task]\nfamily = "tracking"\n[tech.noise]\nsigma = 0.01\n')
    assert resolve(p).values["learner.window.act_noise"] == 0.01


def test_block_conflicts(root):
    p = write(root, "c.toml", 'techniques = ["noise", "noise3"]\n[task]\nfamily = "tracking"\n')
    with pytest.raises(ConfigError, match="both set"):
        resolve(p)
    p = write(root, "d.toml", 'techniques = ["noise", "noise2"]\n[task]\nfamily = "tracking"\n')
    assert resolve(p).values["learner.window.act_noise"] == 0.2
    p = write(root, "e.toml", 'techniques = ["noise", "noise"]\n[task]\nfamily = "tracking"\n')
    with pytest.raises(ConfigError, match="twice"):
        resolve(p)


def test_base_chain_direct_keys_and_set(root):
    write(root, "base.toml", 'techniques = ["noise"]\n[task]\nfamily = "tracking"\n[learner.window]\nact_noise = 0.5\n'
                             'horizon = 16\n')
    p = write(root, "c.toml", 'base = "base.toml"\n[learner.window]\nhorizon = 64\n')
    r = resolve(p)
    assert r.values["learner.window.act_noise"] == 0.5 and r.layers["learner.window.act_noise"] == "base:base.toml"
    assert r.values["learner.window.horizon"] == 64 and r.layers["learner.window.horizon"] == "config"
    r = resolve(p, ["learner.window.horizon=8", "run.seed=3"])
    assert r.values["learner.window.horizon"] == 8 and r.config.run.seed == 3
    assert r.layers["run.seed"] == "override"


def test_validation(root):
    p = write(root, "c.toml", '[task]\nfamily = "tracking"\n[learner]\nno_such_key = 1\n')
    with pytest.raises(ConfigError, match="unknown key"):
        resolve(p)
    p = write(root, "d.toml", '[task]\nfamily = "tracking"\nphysics = "nope"\n')
    with pytest.raises(ConfigError, match="one of"):
        resolve(p)
    p = write(root, "e.toml", '[task]\nfamily = "tracking"\n[learner.window]\nhorizon = 1.5\n')
    with pytest.raises(ConfigError, match="integer"):
        resolve(p)
    p = write(root, "f.toml", '[task]\nfamily = "tracking"\n[learner]\ngamma = 2.0\n')
    with pytest.raises(ConfigError, match="maximum"):
        resolve(p)
    p = write(root, "g.toml", 'techniques = ["ext_x.block"]\n[task]\nfamily = "tracking"\n')
    with pytest.raises(ConfigError):
        resolve(p, extensions=False)


def test_resolved_record_round_trip(root, tmp_path):
    from nablapo.config import write_record
    p = write(root, "c.toml", 'techniques = ["noise"]\n[task]\nfamily = "tracking"\n')
    r = resolve(p, ["run.seed=5"])
    write_record(r, tmp_path / "out")
    r2 = resolve(tmp_path / "out" / "config.resolved.toml")
    assert {k: v for k, v in r2.values.items() if k != "run.out"} == {k: v for k, v in r.values.items()
                                                                      if k != "run.out"}


def test_required_options():
    """opt(REQUIRED, ...): no code default; resolve and Task construction name the options a config leaves unset."""
    import copy
    import dataclasses
    import pickle

    from nablapo.config import REQUIRED
    from nablapo.config.schema import check_required, missing, opt, schema
    from nablapo.tasks.api import Task

    @dataclasses.dataclass(frozen=True)
    class Inner:
        w: float = opt(REQUIRED, "a weight")
        k: int = opt(3, "a count")

    @dataclasses.dataclass(frozen=True)
    class Outer:
        inner: Inner = dataclasses.field(default_factory=Inner)
        v: str = opt(REQUIRED, "a name", choices=("a", "b"))

    assert copy.deepcopy(REQUIRED) is REQUIRED and pickle.loads(pickle.dumps(REQUIRED)) is REQUIRED
    assert schema(Outer)["inner.w"].default is REQUIRED
    assert missing(Outer(), "task.") == ["task.inner.w", "task.v"]
    with pytest.raises(ConfigError, match=r"task\.inner\.w, task\.v"):
        check_required(Outer(), "task.")
    with pytest.raises(ConfigError, match=r"task\.v"):
        Task(Outer(inner=Inner(w=1.0)))
    Task(Outer(inner=Inner(w=1.0), v="a"))


def test_hoi_reward_defaults_match_the_box_demo():
    """The HOI reward options default to the recommended box values; the box demo states the same values."""
    pytest.importorskip("mujoco")
    import tomllib
    from pathlib import Path
    demo = tomllib.loads((Path(__file__).parents[1] / "configs/demos/hoi_box.toml").read_text())["task"]["reward"]
    r = resolve(data={"task": {"family": "hoi"}})
    for k, v in demo.items():
        assert getattr(r.config.task.reward, k) == v, k


PAPER = "paper/nablamimic_arxiv_v2/lafan1_tracking.toml"


def test_shipped_reference(tmp_path, monkeypatch):
    """`nablapo:<path>` names a shipped config, directly or as the base of an external config, and resolves as the
    file itself does."""
    from nablapo.config.loader import shipped_configs
    monkeypatch.delenv("NABLAPO_CONFIGS", raising=False)
    direct = resolve(shipped_configs() / PAPER)
    ref = resolve("nablapo:" + PAPER)
    ext = write(tmp_path, "external.toml", f'base = "nablapo:{PAPER}"\n')
    via_base = resolve(ext, ["run.seed=3"])
    assert ref.values == direct.values and ref.techniques == direct.techniques
    assert via_base.values == {**direct.values, "run.seed": 3} and via_base.techniques == direct.techniques
    assert via_base.layers["learner.num_envs"] == "base:lafan1_tracking.toml"
    with pytest.raises(ConfigError, match="no such shipped config"):
        resolve("nablapo:paper/none.toml")


def test_packaged_fallback(tmp_path, monkeypatch):
    """Outside a source checkout, technique blocks, protocols and `nablapo:` references come from the wheel's copy
    of configs/ (nablapo/configs)."""
    import shutil

    from nablapo.config import loader
    from nablapo.eval.runner import load_protocol
    monkeypatch.delenv("NABLAPO_CONFIGS", raising=False)
    direct = resolve(loader.shipped_configs() / PAPER)
    packaged = tmp_path / "site" / "nablapo" / "configs"
    shutil.copytree(loader.REPO_CONFIGS, packaged)
    monkeypatch.setattr(loader, "REPO_CONFIGS", tmp_path / "no_checkout" / "configs")
    monkeypatch.setattr(loader, "PACKAGED_CONFIGS", packaged)
    assert loader.shipped_configs() == packaged and loader.configs_root(tmp_path) == packaged
    ext = write(tmp_path, "external.toml", f'base = "nablapo:{PAPER}"\n')
    r = resolve(ext)
    assert r.values == direct.values and r.files[0] == str((packaged / PAPER).resolve())
    assert load_protocol("lafan1_nominal_v1") == load_protocol("nablapo:eval/lafan1_nominal_v1.toml")
    (packaged / "tech" / "actor_ema.toml").unlink()
    with pytest.raises(ConfigError, match="actor_ema"):
        resolve(ext)


def test_yaml_reads_as_toml(tmp_path):
    """The same config in both formats gives the same values, types included, and either may be the other's base."""
    from nablapo.config.loader import parse_text
    toml = parse_text(textwrap.dedent("""
        base = "x.toml"
        techniques = []
        [task]
        family = "tracking"
        word = "on"
        sci = 6e-4
        neg = -1.5
        whole = 3
        flag = true
        date = "2026-12-28"
        [learner.critic]
        hidden = [512, 256]
        lr = 1e-08
    """), "a.toml")
    text = textwrap.dedent("""
        base: x.toml
        techniques: []
        task:
          family: tracking
          word: on
          sci: 6e-4
          neg: -1.5
          whole: 3
          flag: true
          date: 2026-12-28
        learner:
          critic:
            hidden: [512, 256]
            lr: 1e-08
    """)
    yaml = parse_text(text, "a.yaml")
    assert yaml == toml
    assert [type(v) for v in yaml["task"].values()] == [type(v) for v in toml["task"].values()]
    with pytest.raises(ConfigError, match="given twice"):
        parse_text("task:\n  a: 1\n  a: 2\n", "b.yaml")


def test_yaml_base_and_moved_file(root):
    """A YAML config on a TOML base; the old .toml name of a config that is .yaml now."""
    (root / "base.toml").write_text('[task]\nfamily = "tracking"\n[learner.critic]\nlam = 0.5\n')
    (root / "run.yaml").write_text("base: base.toml\nlearner:\n  window:\n    horizon: 7\n")
    c = resolve(root / "run.toml").config
    assert (c.learner.critic.lam, c.learner.window.horizon) == (0.5, 7)
