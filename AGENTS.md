# NablaPO Fork Agent Guide (`squarerootminusone/NablaPO`)

This fork consolidates all SuperPlay / NablaEngine trainer extensions on top of upstream `sailab-ai/NablaPO`:
- Recurrent LSTM actor (`family="lstm"`, `mem_dim`) + adaptive regression LR (`learner.targets.adapt`)
- `NABLAPO_HOST_AHEAD=1` async CPU/GPU overlap + `NABLAPO_STAGE_TIMERS=1` / NVTX stage profiling
- Asymmetric wider critic normalizer slicing (`CRITIC_WIDER_OK = True`)
- `learner.window.contact_cut`, `learner.targets.anchor`, overflow-safe `clip_rows_to_median`
- Distributional critic losses (`learner.critic.loss = "mse" | "symlog" | "twohot"`)
- Low-value biased replay sampling (`learner.collector.low_val_temp`)

## Hygiene & Repository Rules

- **Do NOT commit clutter or generated build artifacts**: no `*.pyc`, `__pycache__/`, `*.egg-info/`, one-off diagnostic/probe scripts, raw benchmark/eval dumps, or cluster sweep `.sbatch` files.
- **No duplicated `build_codebase_timeline.py`**: configure milestones and subsystems in `docs/timeline.json`. GitHub Actions (`.github/workflows/codebase-timeline.yml`) pulls the shared builder from `squarerootminusone/squarerootminusone.github.io` and updates `codebase_timeline.html` at the repo root.
- **Keep upstream `sailab-ai/NablaPO` compatibility**: keep new options opt-in with upstream-matching defaults so all upstream configs and tests continue working unchanged. Never maintain long-lived out-of-tree forks (e.g. for task-specific options); land opt-in extensions on `main` so all runs inherit performance fixes.
- **Update `CHANGELOG.md`**: add a concise entry under `## Unreleased` whenever landing notable features, bug fixes, performance changes, or refactors on `main`.
- **Performance documentation**: before work on JAX/XLA/learner speed, read `PERFORMANCE.md` (and sibling `NablaEngine/PERFORMANCE.md` / `SuperPlay/PERFORMANCE.md`). Record durable findings, failed ideas, and open leads in `PERFORMANCE.md` in git — not in harness-private memory (e.g. `~/.claude/.../memory/`).

## Worktrees & Branch Lifecycle

- Keep the primary checkout (`NablaPO`) clean on `main` (synced with `origin/main`). Run parallel agent threads in isolated worktrees under `../_wt/NablaPO/<task>` rather than flat beside primary repos.
- Close the loop at the end of a thread:
  - Merged to `main` → `git worktree remove` + delete the local branch immediately.
  - Paused / abandoned → `git push origin <branch>` (so nothing is lost), then `git worktree remove` so disk holds only live threads.
