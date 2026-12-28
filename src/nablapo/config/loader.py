"""Config loading (YAML or TOML, by the file's ending): base chains, technique blocks, the merge order, --set overrides, validation and the resolved
record.

Merge order (each step overrides the previous ones):
  1. code defaults of the config dataclasses;
  2. the task family's defaults (its Config dataclass and Task.defaults for core keys);
  3. technique blocks in the order of the resolved `techniques` list: each block's parameters are its [params], then
     its [defaults.<family>], then the [tech.<name>] overrides of the config chain (base first); a key set by two
     blocks is an error unless the later block lists the earlier one in `overrides`;
  4. the base configs' direct keys, deepest base first;
  5. the config's own direct keys;
  6. command-line overrides `section.key=value` (values parsed as TOML).
"""

import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .schema import REQUIRED, ConfigError, build, coerce, flatten, schema

SECTIONS = ("task", "learner", "wm", "sampler", "eval", "run")
TOP_KEYS = {"base", "techniques", "tech", *SECTIONS}
BLOCK_KEYS = {"name", "help", "requires", "conflicts", "overrides", "params", "defaults", "sets"}


@dataclass(frozen=True)
class Config:
    """The resolved, validated config: one dataclass per section."""
    task: object
    learner: object
    wm: object
    sampler: object
    eval: object
    run: object
    techniques: tuple = ()


@dataclass
class Resolved:
    config: Config
    values: dict                 # {dotted key: value}
    layers: dict                 # {dotted key: layer that set it}
    techniques: list             # [{name, source, sha256, params}]
    files: list = field(default_factory=list)


def section_classes(family):
    from ..core.config import LearnerConfig
    from ..eval.config import EvalConfig
    from ..samplers.config import SamplerConfig
    from ..tasks import registry
    from ..wm import WMConfig
    from .sections import RunConfig
    task_cls = registry.get(family)
    return task_cls, {"task": task_cls.Config, "learner": LearnerConfig, "wm": WMConfig, "sampler": SamplerConfig,
                      "eval": EvalConfig, "run": RunConfig}


def full_schema(classes):
    out = {}
    for sec, cls in classes.items():
        out.update(schema(cls, sec + "."))
    return out


def _flatten_table(t, prefix):
    out = {}
    for k, v in t.items():
        if isinstance(v, dict):
            out.update(_flatten_table(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def parse_text(text, name):
    """The dict of a config text; `name` (its file name) decides the format: .yaml or .yml is YAML, anything else TOML.

    YAML is read by the 1.2 rules that TOML files already follow: 6e-4 is a number (PyYAML's own rule wants 6.0e-4), only
    true and false are booleans (on, off, yes and no stay words), and a key given twice is an error."""
    if not str(name).endswith((".yaml", ".yml")):
        return tomllib.loads(text)
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
        twice = sorted({str(k) for k in keys if keys.count(k) > 1})
        if twice:
            raise ConfigError(f"{name}: given twice: {twice} (line {node.start_mark.line + 1})")
        return yaml.SafeLoader.construct_mapping(loader, node, deep=True)

    drop = {"tag:yaml.org,2002:" + t for t in ("bool", "float", "int", "timestamp")}
    Loader.yaml_implicit_resolvers = {c: [(t, r) for t, r in rs if t not in drop]
                                      for c, rs in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    for tag, rule, first in (("bool", r"true|false", "tf"), ("int", r"[-+]?(0|[1-9][0-9]*)", "-+0123456789"),
                             ("float", r"[-+]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+(?=[eE]))([eE][-+]?[0-9]+)?|[-+]?\.inf|\.nan",
                              "-+0123456789.")):
        Loader.add_implicit_resolver("tag:yaml.org,2002:" + tag, re.compile(rf"^(?:{rule})$"), list(first))
    Loader.add_constructor("tag:yaml.org,2002:map", mapping)
    data = yaml.load(text, Loader)
    if not isinstance(data, dict):
        raise ConfigError(f"{name}: not a mapping of sections")
    return data


def read_chain(path, seen=()):
    """[(path, data)] from the deepest base to `path` (a path or a `nablapo:` reference); a relative `base` is
    relative to the file that names it."""
    path = config_path(path).resolve()
    if path in seen:
        raise ConfigError(f"base cycle at {path}")
    data = parse_text(path.read_text(), path.name)
    unknown = set(data) - TOP_KEYS
    if unknown:
        raise ConfigError(f"{path}: unknown top-level keys {sorted(unknown)}")
    chain = []
    if "base" in data:
        base = data["base"]
        chain = read_chain(base if base.startswith(SHIPPED) else path.parent / base, seen + (path,))
    return chain + [(path, data)]


def parse_override(s):
    """'section.key=value' -> (key, value); the value is parsed as TOML, else taken as a string."""
    if "=" not in s:
        raise ConfigError(f"override {s!r}: expected section.key=value")
    k, v = s.split("=", 1)
    k = k.strip()
    try:
        val = tomllib.loads(f"v = {v}")["v"]
    except tomllib.TOMLDecodeError:
        val = v
    return k, val


SHIPPED = "nablapo:"  # prefix of a reference to a config file that ships with the library
REPO_CONFIGS = Path(__file__).resolve().parents[3] / "configs"      # configs/ of a source checkout
PACKAGED_CONFIGS = Path(__file__).resolve().parents[1] / "configs"  # nablapo/configs of the wheel (setup.py)


def shipped_configs():
    """The configs that ship with this nablapo: the repository's configs/ in a source checkout, else the copy that
    the wheel carries as package data (nablapo/configs)."""
    return REPO_CONFIGS if (REPO_CONFIGS / "MANIFEST.toml").is_file() else PACKAGED_CONFIGS


def config_path(ref):
    """The file of a config reference: `nablapo:<path>` is <path> under shipped_configs() (for example
    `nablapo:paper/nablamimic_arxiv_v2/lafan1_tracking.toml`), anything else a file path. A .toml file that is gone but
    has a .yaml of the same name next to it is that one (runs recorded before their configs moved to YAML)."""
    s = str(ref)
    if not s.startswith(SHIPPED):
        p = Path(ref)
        return p.with_suffix(".yaml") if p.suffix == ".toml" and not p.exists() and p.with_suffix(".yaml").exists() else p
    p = shipped_configs() / s[len(SHIPPED):]
    if not p.is_file():
        raise ConfigError(f"{s}: no such shipped config ({p})")
    return p


def configs_root(start=None):
    """The configs directory of technique blocks and evaluation protocols: the nearest ancestor of `start` with a
    MANIFEST.toml, else $NABLAPO_CONFIGS, else shipped_configs()."""
    if start is not None:
        for p in [Path(start).resolve(), *Path(start).resolve().parents]:
            if (p / "MANIFEST.toml").exists():
                return p
    if os.environ.get("NABLAPO_CONFIGS"):
        return Path(os.environ["NABLAPO_CONFIGS"])
    return shipped_configs()


def load_block(name, root, extensions=True):
    """(block dict, source record) of a technique block: public blocks from <configs>/tech/<name>.toml, extension
    blocks `<ext>.<block>` from the extension's technique_blocks() mapping or its configs/tech/ directory."""
    if "." in name:
        if not extensions:
            raise ConfigError(f"technique {name!r} is an extension block; extensions are disabled")
        ext_name, block = name.split(".", 1)
        from .. import ext
        try:
            mod = ext.load(ext_name)
        except KeyError as e:
            raise ConfigError(str(e)) from None
        if hasattr(mod, "technique_blocks"):
            text = mod.technique_blocks()[block]
        else:
            text = (Path(mod.__file__).parent / "configs" / "tech" / f"{block}.toml").read_text()
        source = {"source": ext_name, "version": getattr(mod, "__version__", None)}
    else:
        p = root / "tech" / f"{name}.toml"
        if not p.exists():
            raise ConfigError(f"unknown technique block {name!r} (no {p})")
        text = p.read_text()
        source = {"source": "public", "path": f"tech/{name}.toml"}
    blk = tomllib.loads(text)
    unknown = set(blk) - BLOCK_KEYS
    if unknown:
        raise ConfigError(f"technique {name}: unknown keys {sorted(unknown)}")
    if blk.get("name", name.split(".")[-1]) != name.split(".")[-1]:
        raise ConfigError(f"technique {name}: file declares name {blk.get('name')!r}")
    source["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return blk, source


def _subst(v, params, name):
    if isinstance(v, str) and v.startswith("{") and v.endswith("}") and v[1:-1] in params:
        return params[v[1:-1]]
    if isinstance(v, str) and "{" in v:
        raise ConfigError(f"technique {name}: cannot substitute {v!r}")
    return v


def resolve(path=None, overrides=(), extensions=True, data=None):
    """Resolve a config file (or an already parsed dict `data`) with overrides; returns Resolved."""
    if data is not None:
        chain = [(Path("<data>"), data)]
        root = configs_root(None)
    else:
        chain = read_chain(path)
        root = configs_root(chain[-1][0].parent)
    ovr = [parse_override(o) if isinstance(o, str) else tuple(o) for o in overrides]

    family = None
    for _, d in chain:
        family = d.get("task", {}).get("family", family)
    for k, v in ovr:
        if k == "task.family":
            family = v
    if family is None:
        raise ConfigError("no task family: set [task] family")
    task_cls, classes = section_classes(family)
    sch = full_schema(classes)
    values, layers = {}, {}

    def put(key, value, layer):
        if key not in sch:
            raise ConfigError(f"{layer}: unknown key {key!r}")
        values[key] = coerce(sch[key], value)
        layers[key] = layer

    for k, info in sch.items():  # 1 + 2 (task.* defaults are the family's Config defaults)
        values[k] = info.default
        layers[k] = f"family:{family}" if k.startswith("task.") else "default"
    for k, v in getattr(task_cls, "defaults", {}).items():
        put(k, v, f"family:{family}")

    names = []  # 3
    for p, d in chain:
        for n in d.get("techniques", []):
            if n in names:
                raise ConfigError(f"{p}: technique {n!r} listed twice")
            names.append(n)
    blocks = {n: load_block(n, root, extensions) for n in names}
    for n, (blk, _) in blocks.items():
        for r in blk.get("requires", []):
            if r not in names:
                raise ConfigError(f"technique {n} requires {r}")
        for c in blk.get("conflicts", []):
            if c in names:
                raise ConfigError(f"technique {n} conflicts with {c}")
    tech_ovr = {}
    for p, d in chain:
        for n, t in d.get("tech", {}).items():
            if n not in names:
                raise ConfigError(f"{p}: [tech.{n}] for a technique that is not listed")
            tech_ovr.setdefault(n, {}).update(t)
    set_by, tech_records = {}, []
    for n in names:
        blk, source = blocks[n]
        params = dict(blk.get("params", {}))
        for k, v in blk.get("defaults", {}).get(family, {}).items():
            if k not in params:
                raise ConfigError(f"technique {n}: [defaults.{family}] sets unknown parameter {k!r}")
            params[k] = v
        for k, v in tech_ovr.get(n, {}).items():
            if k not in params:
                raise ConfigError(f"[tech.{n}]: unknown parameter {k!r} (parameters: {sorted(params)})")
            params[k] = v
        for key, v in blk.get("sets", {}).items():
            prev = set_by.get(key)
            if prev is not None and prev not in blk.get("overrides", []):
                raise ConfigError(f"techniques {prev} and {n} both set {key}")
            put(key, _subst(v, params, n), f"tech:{n}")
            set_by[key] = n
        tech_records.append({"name": n, **source, "params": params})

    for i, (p, d) in enumerate(chain):  # 4 + 5
        layer = "config" if i == len(chain) - 1 else f"base:{p.name}"
        for sec in SECTIONS:
            for k, v in _flatten_table(d.get(sec, {}), sec + ".").items():
                put(k, v, layer)
    for k, v in ovr:  # 6
        put(k, v, "override")
    if values["task.family"] != family:
        raise ConfigError("task.family changed after the family defaults were applied")
    unset = [k for k, v in values.items() if v is REQUIRED]
    if unset:
        raise ConfigError(f"options without a code default are not set: {', '.join(unset)} (set them in the config)")

    secs = {sec: build(cls, {k[len(sec) + 1:]: v for k, v in values.items() if k.startswith(sec + ".")})
            for sec, cls in classes.items()}
    validate(secs)
    cfg = Config(**secs, techniques=tuple(names))
    return Resolved(cfg, values, layers, tech_records, [str(p) for p, _ in chain])


def validate(secs):
    """Cross-field rules."""
    lr = secs["learner"]
    if lr.window.hoist_encoder and not getattr(secs["task"], "anchor_to_decoder", True):
        raise ConfigError("learner.window.hoist_encoder needs a goal encoder whose input is the static goal "
                          "(task.anchor_to_decoder = true for tracking)")


def load_config(path, overrides=(), extensions=True):
    """The validated Config of a config file."""
    return resolve(path, overrides, extensions).config


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(type(v))


def dump_toml(values, header=""):
    """A TOML document of {dotted key: value} (a resolved config: loadable with no techniques)."""
    tables = {}
    for k, v in values.items():
        t, leaf = k.rsplit(".", 1)
        tables.setdefault(t, {})[leaf] = v
    lines = [f"# {line}" for line in header.splitlines()] + ["techniques = []", ""]
    for t in sorted(tables, key=lambda s: (s.split(".")[0] not in SECTIONS, SECTIONS.index(s.split(".")[0])
                                           if s.split(".")[0] in SECTIONS else 99, s)):
        lines.append(f"[{t}]")
        lines += [f"{leaf} = {_toml_value(v)}" for leaf, v in tables[t].items()]
        lines.append("")
    return "\n".join(lines)


def write_record(res, out_dir):
    """config.resolved.toml (loadable as a config) and config.json (values, techniques, the layer of each key)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from .. import __version__
    vals = {k: v for k, v in res.values.items() if k != "run.out"}
    (out_dir / "config.resolved.toml").write_text(dump_toml(vals, f"resolved config, nablapo {__version__}"))
    rec = {"nablapo": __version__, "values": {k: list(v) if isinstance(v, tuple) else v for k, v in res.values.items()},
           "techniques": res.techniques, "layers": res.layers,
           "files": [os.path.basename(f) for f in res.files]}
    (out_dir / "config.json").write_text(json.dumps(rec, indent=1))
    return rec


def as_flat(cfg):
    out = {}
    for sec in SECTIONS:
        out.update(flatten(getattr(cfg, sec), sec + "."))
    return out


__all__ = ["Config", "Resolved", "resolve", "load_config", "write_record", "dump_toml", "ConfigError", "as_flat",
           "config_path", "parse_text", "shipped_configs"]
