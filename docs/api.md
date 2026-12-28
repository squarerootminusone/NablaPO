# Public API

What this page lists is the public API. Everything else is internal, whether or not its name has a leading underscore,
and may change in any release.

## Versioning and deprecation

- Versions are `0.MINOR.PATCH`. The library stays on 0.x; a move to 1.0 is a separate decision.
- A patch release changes no public name and no default; it fixes bugs and adds nothing that changes results.
- A minor release may change the public API. Where an alias is possible, the old name keeps working for one minor
  release and emits a `DeprecationWarning` that names its replacement; it is removed in the next minor release.
  Where no alias is possible (a changed checkpoint or config layout, a changed default), the change is listed under
  "Breaking" in CHANGELOG.md.
- Config keys follow the same rule: a renamed key is read under its old name with a warning for one minor release.
- Defaults that change results bitwise change only in a minor release and are listed in CHANGELOG.md.
- File formats carry a version field (`nablapo.ckpt/1`, `nablapo.policy/1`). A release reads every earlier version of
  the policy format; checkpoints are read by the minor release that wrote them.

## Package and data

| Name | What |
|---|---|
| `nablapo.__version__` | the library version |
| `nablapo.data.data_dir()` | `$NABLAPO_DATA`, else `<$XDG_CACHE_HOME or ~/.cache>/nablapo` |
| `nablapo.data.cache_dir(*parts)` | a cache directory under the data directory (created) |
| `nablapo.data.menagerie_dir()` | the MuJoCo Menagerie checkout: `$MENAGERIE_DIR`, else `<data dir>/mujoco_menagerie` |
| `nablapo.data.sha256(path)`, `read_manifest(path)` | file digest; `{file: sha256}` of a `sha256sum` style list |
| `nablapo.data.models()`, `verify_policy(root, name)` | the released-policy manifest (`nablapo/data/models.toml`); the files of one policy that are missing or differ from it |
| `nablapo.data.policies_published()`, `PoliciesNotPublished` | whether the manifest names its model repository; the error `verify_policy` raises while it does not (the policies follow in a later release, docs/policy.md) |

## Entry-point groups

| Group | What |
|---|---|
| `nablapo.extensions` | extension packages, importable as `nablapo.ext.<name>` (docs/extensions.md) |
| `nablapo.tasks` | task classes (`name = "pkg.module:TaskClass"`) |
| `nablapo.aux` | auxiliary models of the learner (`learner.aux`) |

## Extensions

| Name | What |
|---|---|
| `nablapo.ext.<name>` | the module an installed package registers in the entry-point group `nablapo.extensions` |
| `nablapo.ext.available()` | the installed extensions, `{name: entry point}`, without importing them |
| `nablapo.ext.load(name)` | import an extension and bind it as `nablapo.ext.<name>` |

## Tasks

| Name | What |
|---|---|
| `nablapo.tasks.registry.register(name, target)` | register a task class |
| `nablapo.tasks.registry.get(name)` | the task class registered under a name (built-in, registered or installed) |
| `nablapo.tasks.registry.names()` | every registered task name |
| `nablapo.tasks.tracking.task.TrackingTask`, `nablapo.tasks.tracking.config.TrackingConfig`, `RewardWeights`, `TrackingDR` | the tracking family (docs/tracking.md) |
| `nablapo.tasks.bench.task.BenchTask`, `nablapo.tasks.bench.config.BenchConfig` | the bench family (docs/bench.md) |
| `nablapo.tasks.joystick.task.JoystickTask`, `nablapo.tasks.joystick.config.JoystickConfig`, `JoystickReward`, `JoystickTerms`, `JoystickCommands` | the joystick family (docs/joystick.md) |
| `nablapo.tasks.joystick.gait.targets / schedule / stance` | the joystick gait clock and its tables |
| `nablapo.tasks.joint.task.JointTask`, `nablapo.tasks.joint.config.JointConfig`, `JointTracking`, `JointJoystick` | the joint joystick + motion-tracking family (docs/joint.md) |
| `nablapo.tasks.joint.config.tracking_config / joystick_config` | the tracking and joystick families' configs of a joint `[task]` section |
| `nablapo.tasks.joint.env.FamilyView(env, mode, other_dim)` | one family's TaskEnv with the joint goal layout (the joint evaluators' env) |
| `nablapo.tasks.<family>.evaluate.TrackingEvaluator`, `BenchEvaluator`, `JoystickEvaluator`, `TerrainEvaluator`, `HoiEvaluator` | the evaluators the runner builds from a protocol's `family`; `TrackingEvaluator` and `JoystickEvaluator` take `wrap(env) -> env`, the env the actor sees in the evaluation rollout |
| `nablapo.tasks.g1.dr.DR_TERMS`, `G1DR`, `sample_episode` | the generic G1 domain-randomisation terms and their `[task.dr]` section |

## Task interface

| Name | What |
|---|---|
| `nablapo.tasks.api.TaskEnv` | protocol of the in-graph environment (docs/tasks.md) |
| `nablapo.tasks.api.Task` | host side of a task |
| `nablapo.tasks.api.ObsLayout`, `Segment` | observation layout (history frames, current-step segments, goal, critic) |
| `nablapo.tasks.api.SamplerSpace` | reset space of a task |
| `nablapo.tasks.api.Term`, `DRTerm` | reward / termination and domain-randomisation term declarations |
| `nablapo.tasks.api.Built` | what `Task.build` returns |

## Terrain family

| Name | What |
|---|---|
| `nablapo.tasks.terrain.TerrainSource`, `Geometry` | terrain sources and their geometry (collision and sensor scenes, docs/terrain.md) |
| `nablapo.tasks.terrain.BasicGenerator`, `GeneratorConfig` | the basic generator (flat, rough, stairs) |
| `nablapo.tasks.terrain.Component` | per-env state component (xi leaves, reset / update / sense, goal and critic segments) |
| `nablapo.tasks.terrain.LaneCommand`, `StaticLevels` | the built-in command source and level schedule |
| `nablapo.tasks.terrain.RewardTerm` | a reward term with an optional context gate |
| `nablapo.tasks.terrain.register_source / register_command / register_levels / register_component / register_term / register_metric / register_clock / register_eval` | register terrain hooks by name |
| `nablapo.tasks.terrain.GaitClock`, `EvalScenario` | the built-in gait clock and the scripted-evaluation description |
| `nablapo.tasks.g1.model.mirror_maps(m)` | left-right joint permutation and signs of the G1 |
| `nablapo.core.aux.register_aux(name, init, update)`, `get`, `names` | auxiliary models of the learner (`learner.aux`) |
| `nablapo.tasks.terrain.task.TerrainTask` | the host side of the terrain family |
| `nablapo.tasks.terrain.config.TerrainConfig`, `TerrainReward`, `TerrainDR` | the terrain family's `[task]` section |

## HOI family

| Name | What |
|---|---|
| `nablapo.tasks.hoi.task.HoiTask`, `nablapo.tasks.hoi.config.HoiConfig` and its groups (`HoiReward`, `HoiTermination`, `HoiSuccess`, `HoiContact`, `HoiContactStarts`, `HoiObs`, `HoiDR`) | the hoi family (docs/hoi.md) |
| `nablapo.tasks.hoi.register_block(name, Block(dim, fn, help))` | an observation block for `task.obs.*` |
| `nablapo.tasks.hoi.register_start(name, sample)` | a start-state sampler for `task.start` |
| `nablapo.tasks.hoi.register_reward_hook(name, fn)` | a reward hook for `task.reward.hooks` |
| `nablapo.tasks.hoi.register_survival_factor(name, fn)` | a survival factor for `task.termination.survival_factors` |
| `nablapo.tasks.hoi.register_backward_surrogate(name, fn)` | an analytic backward surrogate of the in-contact indicator for `task.contact.backward_surrogate`; `fn(env, state, exact) -> smooth` |
| `nablapo.tasks.hoi.env.exact_forward(exact, smooth)` | `exact` in the forward (bitwise), the derivative of `smooth` in the backward |
| `nablapo.tasks.hoi.env.HoiEnv.contact_features(states)` | per-pair distance, normal, force and in-contact indicator |
| `nablapo.tasks.hoi.geometry.ObjectSpec` | per-world object geometry (half sizes, centre, axes) |

## Configuration

| Name | What |
|---|---|
| `nablapo.config.resolve(path, overrides=(), extensions=True)` | resolve a YAML or TOML config; returns `Resolved` (config, values, layers, techniques) |
| `nablapo.config.load_config(path, overrides=(), extensions=True)` | the validated `Config` |
| `nablapo.config.write_record(resolved, out_dir)` | write `config.resolved.toml` and `config.json` |
| `nablapo.config.Config`, `Resolved` | the validated config (one dataclass per section); the resolution record (values, layers, techniques) |
| `nablapo.config.dump_toml(values, header="")` | TOML text of `{dotted key: value}` |
| `nablapo.config.ConfigError` | raised for configs that do not load or validate |
| `nablapo.config.REQUIRED` | the default of an option without a code default (`opt(REQUIRED, help)`): resolve and `Task(cfg)` raise `ConfigError` naming the unset keys |
| `nablapo.core.config.LearnerConfig` and its groups (`WindowConfig`, `TargetConfig`, `CriticConfig`, `CollectorConfig`, `EMAConfig`, `OptimConfig`, `ScheduleConfig`, `ActorConfig`) | the `[learner]` section |
| `nablapo.config.sections.RunConfig` | the `[run]` section |
| `nablapo.samplers.SamplerConfig` | the `[sampler]` section |
| `nablapo.wm.WMConfig` | the `[wm]` section (docs/wm.md) |
| `nablapo.eval.EvalConfig` | the `[eval]` section |

## Learner

| Name | What |
|---|---|
| `nablapo.core.trainer.Trainer(cfg, task, out, resume=None)` | build the learner and run the update loop |
| `nablapo.core.checkpoint.save / read / read_meta / restore / latest` | checkpoint format (`nablapo.ckpt/1`, npz) |

## Evaluation and policies

| Name | What |
|---|---|
| `nablapo.eval.runner.load_protocol(name_or_path)` | an evaluation protocol of `configs/eval/` |
| `nablapo.eval.runner.evaluate_run(run, protocol, updates=None, out=None)` | evaluate a run's light checkpoints |
| `nablapo.policy.load(dir)` | the NumPy `Policy` of a release directory |
| `nablapo.policy.Policy.act(history, goal)`, `.targets(action, base=None)` | inference |
| `nablapo.policy.spec.FORMAT`, `build_spec(task, env, actor_spec, provenance=None)`, `write_spec(path, ...)` | the policy specification (docs/policy.md) |

## Baselines

`baselines/ppo.py` and `baselines/shac.py` (docs/baselines.md) are scripts outside the package, not public API.

## Command line

| Command | What |
|---|---|
| `nablapo-train CONFIG --out DIR [--set k=v ...]`, `nablapo-train --out DIR --resume latest` | train |
| `nablapo-eval RUN [--protocol NAME] [--updates U ...]` | evaluate checkpoints |
| `nablapo-export-policy RUN --out DIR [--update U]` | write a policy release directory |
