"""nablapo-train: train from a YAML or TOML config.

  nablapo-train CONFIG --out DIR [--set section.key=value ...]
  nablapo-train --out DIR --resume latest [--set run.updates=N run.hours=H]

At the first start the resolved config is written to DIR (config.resolved.toml, config.json); a resumed run reads
DIR/config.resolved.toml and takes no other config; its overrides may only extend the budget (run.updates,
run.hours), which is recorded in DIR/run.jsonl.
"""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nablapo-train", description="Train a policy from a YAML or TOML config.")
    ap.add_argument("config", nargs="?", help="YAML or TOML config (not with --resume)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="overrides, e.g. run.seed=1")
    ap.add_argument("--resume", default=None, help="'latest' (the newest full checkpoint in OUT/ckpt) or a path")
    ap.add_argument("--no-extensions", action="store_true", help="resolve the config without extension blocks")
    args = ap.parse_args(argv)
    from ..config import resolve, write_record
    from ..core import checkpoint
    from ..core.trainer import Trainer
    out = Path(args.out)
    if args.resume:
        budget = ("run.updates=", "run.hours=")
        if args.config or any(not s.startswith(budget) for s in args.set):
            ap.error("--resume takes the run's own config.resolved.toml: no CONFIG, and --set only for run.updates / "
                     "run.hours")
        res = resolve(out / "config.resolved.toml", [f"run.out={str(out)!r}".replace("'", '"'), *args.set])
        resume = checkpoint.latest(out / "ckpt") if args.resume == "latest" else Path(args.resume)
        if resume is None:
            print(f"no full checkpoint in {out / 'ckpt'}; starting from scratch", flush=True)
    else:
        if not args.config:
            ap.error("CONFIG is required")
        if (out / "config.json").exists():
            ap.error(f"{out} already holds a run; use --resume latest or another --out")
        res = resolve(args.config, list(args.set), extensions=not args.no_extensions)
        write_record(res, out)
        resume = None
    from ..tasks import registry
    task = registry.get(res.config.task.family)(res.config.task)
    Trainer(res.config, task, out, resume, log=lambda s: print(s, flush=True)).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
