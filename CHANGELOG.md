# Changelog

All notable changes to this project are listed here. The project follows semantic versioning on 0.x: a minor release
may change the public API (docs/api.md), with a deprecation warning for one minor release first where an alias is
possible.

## Unreleased: this fork (`squarerootminusone/NablaPO`)

- Opt-in Soft-MoE MLP actor (`learner.actor.experts`, default `1`; `learner.actor.router_hidden`, default `64`): runs
  `E` parallel expert MLPs blended by a 2-layer softmax router (`nets.actor`, `policy.spec`, `policy.load`).
- `learner.critic.multi_head`: one output head of the critic per row group of the task (`TaskEnv.row_group`, e.g. the
  object). Off by default. Tasks with an `on_update` hook also get the rows' groups (`outs["group"]`) when they are recorded.
- Sanitized run provenance (`nablapo.core.provenance`): `Trainer.run()` writes `provenance.json` (and embeds it in
  `run.jsonl` plus a startup summary line) with git SHAs + dirty flags for `nablapo`, `nablaengine`, and external task
  packages, runtime/GPU versions, learner settings, and path-redacted `XLA_FLAGS` / `DK_*` env vars.
- Configs and evaluation protocols may be YAML (`.yaml`, `.yml`) as well as TOML, also as each other's `base`; numbers and
  booleans read as in TOML (`6e-4` is a number, `on` a word). A `.toml` path whose file is now `.yaml` still resolves. Needs
  PyYAML.
- Native multi-GPU `jax.pmap` data parallelism (`dp` axis), compatible with all performance optimizations.
- Performance optimizations: TF32 Muon Newton-Schulz orthogonalization (`learner.optim.muon_precision`, default
  `"tf32"`, with `"bf16"` for true `BF16_BF16_F32` and legacy alias `"bfloat16"`), optional `learner.window.unroll`,
  hoisted `v2` value evaluation, deduplicated observation/critic passes, fused post-step updates, contiguous replay
  buffer layout, and `NABLAPO_HOST_AHEAD=1` async CPU/GPU pipelining.
- CI & safety guards: repaired Ruff findings (`E731`, `E402`), removed the `core` → `tasks.api` import boundary breach,
  refreshed `docs/configuration.md`, and added CPU guard tests (`jax_transfer_guard_device_to_host`,
  `jax_debug_key_reuse`, and max trace count for `critic.fit`).
- The host no longer waits for the GPU twice per update: whether an update logs the critic's fit is a static argument of
  the jitted update instead of a traced condition. A log row reaches the host in one copy instead of one per value, and
  on several GPUs without a gather per value. The regression loss computes its rows outside the sum over them. Same
  numbers, bit for bit.
- Fork trainer extensions consolidated on top of upstream: recurrent LSTM actor (`family="lstm"`), adaptive target LR
  (`learner.targets.adapt`), asymmetric wider critic normalizer slicing (`CRITIC_WIDER_OK`), `contact_cut` / `anchor`
  / overflow-safe `clip_rows_to_median`, distributional critic losses (`mse`/`symlog`/`twohot`), and low-value biased
  replay sampling (`low_val_temp`).
- Fixes & cleanups: explicit flat size in `targets.py` when `goal_dim == 0`, Python `int` support in
  `schedules.cosine_fraction`, decomposed `trainer.py:run()`, and deduplicated SO(3) / `mlp_init` / `wm.models`
  helpers.

## 0.1.1

- BONES-SEED motion tracking: `task.dataset = "bones_seed"` with `scripts/download_bones_seed.sh` (the user's own
  gated Hugging Face access, a pinned revision checked by sha256) and its converter
  `python -m nablapo.tasks.tracking.bones_seed convert` (SuperMimic's filtered training set at raw root height, read
  straight from the tarball, checked against the counts and hashes of the reported library).
- `task.library = "compact"` (default `full`): the reference library as qpos, qvel and clip ends only, with the goal
  features, anchor pose and tracked-body states computed on the device (`task.ref_kinematics`: NablaEngine's batched
  kinematics or MJX). Tasks whose env functions act on whole batches can now take library resets (the trainer draws
  resets through the batched functions).
- Evaluation protocol `configs/eval/bones_seed_full_raw.toml` (SuperMimic's BONES-SEED benchmark) and the protocol keys
  `dataset`, `library`, `batch`, `chunk`, `subset` and `per_clip` (batched evaluation of large libraries, per-clip
  results in a sidecar file).
- `tools/compare_reference.py --first-below METRIC THRESHOLD`: the first evaluated update below a threshold.
- Large-library reset sampling: `sampler.draw = "bins"` (exact two-level draw: block, bin, valid frame; the
  evaluation-guided focus and the frontier masses enter at bin level), `sampler.hard_floor_q` (quantile floor of the
  bin statistic), `sampler.probe_reprobe` (failure-set mode of the evaluation-guided probes), `[sampler.exams]` (exam
  columns of the data collector playing whole clips, the exam clip queue and frontier practice;
  `nablapo.samplers.exams`, with a pre-exam hook), `sampler.start_exam_share` (window starts from the exam columns) and
  `learner.collector.warmup` (collector steps before the first update, with any collector). All off by default;
  existing configs are unchanged.
- Learner options of the BONES-SEED recipe: phased action-target regression (`learner.targets.steps_early`), targets
  clipped to the setpoint range (`learner.targets.clip_to_range`), an update-RMS cap on the regression optimizer
  (`learner.targets.update_rms_clip`), a survival penalty in the actor objective (`learner.window.fail_penalty`,
  `fail_tau`), fewer critic epochs late in training (`learner.critic.epochs_late`) and skip-and-count guards
  (`learner.optim.skip_grad_norm`, `learner.critic.skip_loss`). Tasks: `TaskEnv.action_limits`, `action_shift`.
- `wm.mode = "aux"` (the world model is fit but the windows keep exact derivatives), `wm.every`, `wm.precision`
  (`bf16`, `bf16x`) and `wm.unroll`; pre-exams through the world model (`[wm.pre_exam]`, results to the exam
  scheduler's hook) and the deployment stream of window starts (`[sampler.stream]`), in `nablapo.core.wm_play`.

## 0.1.0

First public release.

- NablaEngine 1.0.5 is the default (was 1.0.2): the `engine` extra, `requirements-lock.txt` and
  `scripts/setup_env.sh` pin its release commit `8050a65`. The numbers in `docs/results/` were measured on 1.0.2 and
  say so.
- Baselines (`baselines/`, docs/baselines.md): PPO on a library task (`baselines/ppo.py`, BeyondMimic and
  SuperMimic-style configs) and SHAC as library configs (`baselines/shac.py`, the published guard and the changed
  guards, NablaEngine and MuJoCo Warp).
- `learner.actor.input_ema` (off by default): the encoder-decoder actor's inputs normalised by running statistics of the
  policy observations; `learner.optim.halt_grad_norm` (off by default): the direct actor step is not applied and
  training stops (HALTED) when the actor gradient norm is non-finite or above it.
- `docs/results/` reorganised by topic (`lafan1_v1/`, `lafan1_v2/`, `bench/`, `demos/`); provenance by library
  version.
- The released-policy manifest `nablapo/data/models.toml` (the joystick base and the 16 bench policies with the sha256
  of each file), `nablapo.data.models()` and `verify_policy(root, name)`; `tools/check_bench_policies.py` compares with
  the manifest's returns. The policies are not published in this release and follow in a later one: the model
  repository is `"unpublished"`, `verify_policy` raises `nablapo.data.PoliciesNotPublished`
  (`nablapo.data.policies_published()`), and `tools/check_bench_policies.py` skips.
- `scripts/setup_menagerie.sh` installs into the library's default Menagerie directory (`$MENAGERIE_DIR`, else
  `<data dir>/mujoco_menagerie`).
- Release workflow (`.github/workflows/release.yml`): PyPI through Trusted Publishing from the protected `pypi`
  environment, on a GitHub release whose tag equals `v` + the package version.
- Docs: README, `docs/README.md` (index), `docs/installation.md`, `docs/demos.md`, the complete public API and the
  versioning and deprecation policy (`docs/api.md`).

- The joint family (`nablapo.tasks.joint`, docs/joint.md): joystick and motion-tracking episodes for one policy,
  composed from the joystick and tracking families with a per-env episode flag; goal `[tracking goal, joystick goal,
  mode]`, both families' reward terms (`tracking/<term>`, `joystick/<term>`), a reset space of clip frames plus one
  joystick index the reset sampler never draws, both families' evaluators inside one run. `configs/demos/
  joint_joystick_lafan1.toml` (with `mup_silu_layernorm` and `learner.window.group_stats`). `TrackingEvaluator` and `JoystickEvaluator` take `wrap` (the env the
  actor sees); `termination_penalty` has `[defaults.joint]`.
- `learner.window.group_stats` (off by default) and the optional `TaskEnv.row_group` / `row_groups`: the batch
  statistics of the cotangent clip and of the action-target step taken per row group of the task (the joint task's
  episode type) instead of over the whole batch.
- The hoi family (`nablapo.tasks.hoi`, docs/hoi.md): the G1 and one free box along an OmniRetarget robot-object clip
  (`scripts/download_omniretarget.sh`), the task's own batched NablaEngine step with its contact output, contact
  features, observation blocks chosen by config, start-state samplers, per-world object geometry, per-clip
  termination and success; the `hoi_box_nominal` protocol and `configs/demos/hoi_box.toml` with its WM variant. The `[task.reward]` weights, `object_pos_std` and `object_ori_kernel`
  default to recommended values for box push and lift clips (the values the box demo uses).
- `nablapo.tasks.hoi.register_backward_surrogate` and `task.contact.backward_surrogate`: an analytic surrogate
  supplies the derivative of the contact features' in-contact indicator while the forward values stay exact
  (`nablapo.tasks.hoi.env.exact_forward`); none ships, off by default.
- `nablapo.config.REQUIRED`: options without a code default; resolving a config or constructing a task with one unset
  is a `ConfigError` naming the keys.
- `ObsLayout.current`: segments of the current step after the history frames; the protocol key `reset_noise`.

- Repository scaffolding: contributor guide, issue and pull request templates, CPU CI workflow, the leak lint
  (`tools/check_public.py`) and the config manifest check (`tools/check_configs.py`).
- `nablapo.ext`: mount point of extension packages (entry-point group `nablapo.extensions`).
- `nablapo.tasks.registry`: task registry with entry-point discovery (group `nablapo.tasks`).
- Reference data of the arXiv v1 LAFAN1 curves under `docs/results/reference/`.
- Learner core (`nablapo.core`): BPTT windows with per-sample action-cotangent clipping, PODS-style action targets,
  TD(lambda) critic, data collector and replay, actor EMA, Adam, schedules, npz checkpoints; `nablapo.nets`
  (encoder-decoder actor, critic), `nablapo.samplers` (uniform and return-weighted bin resets), `nablapo.physics`
  (NablaEngine and MuJoCo Warp backends).
- Task interface (`nablapo.tasks.api`) and the tracking family (`nablapo.tasks.tracking`, G1, LAFAN1).
- TOML configs (`nablapo.config`): typed sections, technique blocks with a manifest, the merge order, `--set`,
  `config.resolved.toml` / `config.json`; `docs/configuration.md`.
- `configs/`: the arXiv v1 configurations (`paper/nablamimic_arxiv_v1/`), their technique blocks (`tech/`) and the
  LAFAN1 evaluation protocol (`eval/`), approved in `MANIFEST.toml`.
- `nablapo-train`.
- Evaluation runner (`nablapo.eval.runner`, `nablapo-eval`, evaluation inside training) and the LAFAN1 nominal
  protocol on MuJoCo Warp.
- Network options: muP initialisation, SiLU, pre-activation LayerNorm / one-pass LayerNorm / RMSNorm, bf16 matrix
  products (`learner.actor.*`, `learner.critic.*`); Muon on the actor's hidden matrices and muP step multipliers
  (`learner.optim.muon_rms`, `mup_scale`); held-then-cosine schedules with an early policy boost and a late drop, and
  a separate critic floor (`learner.schedule.*`).
- Evaluation-guided resets (`sampler.probe_*`), the applied-action observation and the body-origin reference velocity
  of the tracking task (`task.obs_applied_action`, `task.ref_vel_point`), extra protocols in one evaluation
  (`eval.extra_protocols`) and the `lafan1_nominal_origin` protocol.
- `configs/paper/nablamimic_arxiv_v2/` and `configs/demos/tracking_lafan1.toml`, with their technique blocks;
  reference data of the v2 LAFAN1 curves.
- The bench family (`nablapo.tasks.bench`): DeepMind Control Suite and Brax tasks through `nablaengine.envs`, batched
  task functions, reset pools of tasks that reset themselves, continuation window starts (`sampler.start`), action
  bounds with surrogate clamp gradients and saturated-row targets (`learner.targets.action_bound`), a post-hoc target
  clip, a count-based observation normaliser shared by an MLP actor and the critic; `configs/bench/`.
- NablaEngine 1.0.2 (one pin for all tasks); `task.engine = forest | tree` for the G1.
- WM mode (`[wm]`, `nablapo.wm`): world models fit online on the collector's transitions, `backward` and `both`, mirror
  augmentation; tracking and bench task hooks; `configs/bench/wm_*.toml`.
- `tools/check_bench_policies.py`: released bench policies through the loader in the original simulators.
- Policy format `nablapo.policy/1`: spec writer, NumPy loader `nablapo.policy.load`, `nablapo-export-policy`.
- The terrain family (`nablapo.tasks.terrain`, docs/terrain.md): terrain sources with collision and sensor
  scenes, the basic generator (flat, rough, stairs with nested boxes), a batched height scan with per-field
  gradient rules on NablaEngine's terrain rays or the source's JAX surface, per-env state components, command
  sources, level schedules with held-out types and levels, registered reward terms with context gates and
  evaluation metrics, per-type and per-level evaluation (`configs/eval/terrain_lanes.toml`), the WM mode;
  `configs/demos/terrain_minimal.toml`.
- Terrain hooks: left-right mirror maps of every observation segment and of the actions (`TaskEnv.mirror`,
  `Component.mirror`, `tasks.g1.model.mirror_maps`), the gait clock as a replaceable component (speed-dependent
  period, gate after command changes, phase restart), start states from saved rows or a component's `start`,
  scripted evaluation scenarios (`register_eval`; `stand_step`, `flat_steady`) with full-rate rollout arrays for
  metric callbacks; the terrain demo's replay is 250 x 2048.
- Auxiliary models of the learner (`nablapo.core.aux`, `learner.aux`): fit once per update on the window records,
  checkpointed, read by the task's rewards through the tables (`aux/<name>`); evaluation protocols may name a
  `scenario`.
- `docs/configuration.md` lists the `[task]` section of every built-in family.
- Joystick family (`nablapo.tasks.joystick`): velocity commands on the G1 from a standing start, gait clock with
  human step-frequency / foot-lift tables, the reward terms of `[task.reward]` (all off by default), command-grid
  evaluator (`configs/eval/joystick_grid.toml`, `joystick_grid_dr.toml`), mirror maps and WM hooks.
- Generic G1 DR terms (`nablapo.tasks.g1.dr`): pushes, PD stiffness scale, one-step action delay, foot friction, encoder
  bias, torso CoM offset, observation and reset noise, each off unless a config turns it on.
- Learner: optional mirror-symmetry loss in the action-target regression (`learner.targets.mirror_loss`, off by
  default; tasks provide `TaskEnv.mirror` / `mirror_weight`). The G1 tasks share one joint mirror,
  `tasks.g1.model.mirror_maps` (tracking, joystick, terrain).
- Joystick demo `configs/demos/joystick_early.toml` and its WM variant (Adam actor in both).
- `Task.on_update(it, tables, outs)`: the trainer calls it before the first update and after every update; it
  returns new values of declared task tables (same shape and dtype, checked; no recompilation) for update `it` and a
  log record merged into the next log line under `task` (docs/tasks.md). The reset pool of tasks that reset
  themselves takes the tables as an argument.
