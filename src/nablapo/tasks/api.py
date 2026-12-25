"""The task interface.

A task is two objects, split where JAX splits the work: a TaskEnv runs inside the compiled program (pure per-env
functions, vectorised by the core), and a Task runs on the host (configuration, construction, evaluation, per-update
hooks, checkpoint extras). See docs/tasks.md ("writing a task").
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from ..config.schema import check_required


@dataclass(frozen=True)
class Segment:
    """One named block of an observation vector."""
    name: str
    dim: int
    scale: float | tuple = 1.0
    noise: float | tuple = 0.0
    help: str = ""


@dataclass(frozen=True)
class ObsLayout:
    """Policy and critic observation layout. The policy sees (history, goal): `history_len` frames of the `history`
    segments, newest last, followed by the `current` segments of the current step once, and the `goal` segments; the
    last `decoder_tail` goal entries go to the decoder directly."""
    history: tuple
    history_len: int
    goal: tuple
    decoder_tail: int = 0
    critic: tuple = ()
    actor_norm: str = "fixed"
    current: tuple = ()

    @property
    def hist_dim(self):
        return self.history_len * sum(s.dim for s in self.history) + sum(s.dim for s in self.current)

    @property
    def goal_dim(self):
        return sum(s.dim for s in self.goal)

    @property
    def critic_dim(self):
        return sum(s.dim for s in self.critic)


@dataclass(frozen=True)
class SamplerSpace:
    """The reset space a reset sampler draws from: "library" (frames of clips), "pool" (start states) or "env" (the
    task resets itself)."""
    kind: str
    n: int
    clip_starts: Any = None
    clip_lengths: Any = None
    bin_size: int | None = None
    valid: Any = None           # (n,) bool: indices an episode may start at


@dataclass(frozen=True)
class Term:
    """A reward or termination term."""
    name: str
    fn: Callable | None = None
    weight: float = 0.0
    kernel: str = "raw"          # "raw", "exp" (exp(-e / std**2)), "l2"
    std: float | None = None
    help: str = ""


@dataclass(frozen=True)
class DRTerm:
    """A domain-randomisation term: sampled at `site` from `default` unless the config overrides the range."""
    name: str
    sample: Callable | None = None
    site: str = "episode"        # "episode", "ctrl", "obs", "reset", "post_step", "pre_physics"
    default: tuple = ()
    help: str = ""


class TaskEnv(Protocol):
    """Inside jit, one environment; the core vectorises. `State` is task-defined (a NamedTuple) with at least the
    fields index (reset-space index), ep (steps since reset), prev_a (previous action) and key (RNG key)."""

    action_dim: int
    action_scale: Any            # metric of the action-target step, per action
    action_origin: Any           # setpoint of action 0 where it is fixed (absolute actions), else zeros
    obs: ObsLayout
    dt: float
    max_reward: float | None     # per step, for normalised returns
    wm_state: str | None         # state layout a world model predicts, or None
    hazard_thresholds: tuple     # termination thresholds h_k of hazard_features

    def tables(self) -> dict: ...
    def bind(self, tables) -> "TaskEnv": ...
    def reset(self, key, start): ...
    def policy_obs(self, state, key): ...        # (history, goal)
    def critic_obs(self, state): ...
    def step(self, state, action): ...
    def reward(self, prev, state, action): ...    # (total, {term: value})
    def terminated(self, state): ...              # no bootstrap
    def truncated(self, state): ...               # bootstrap
    def compact(self, state) -> dict: ...         # replay row (works batched)
    def restore(self, row): ...
    def hazard_features(self, state): ...         # [margin_k, rate_k] per termination test

    # optional
    # batch_step(states, actions): task-owned batched step (the core uses it instead of vmap(step))
    # static_goals(index0, horizon): (horizon, n, goal_dim - decoder_tail) encoder inputs along the reset space
    # select_probe(states, key): states whose leaves equal `states` where the reset select may skip them


@dataclass
class Built:
    """What Task.build returns."""
    env: Any                     # training TaskEnv
    space: SamplerSpace
    record: dict = field(default_factory=dict)   # config record (data, physics identity)
    batch_sizes: tuple = ()
    remat_policy: Any = None     # jax.checkpoint policy of the physics step (None: save nothing special)
    diagnostics: Any = None      # () -> dict of physics diagnostics logged with each record


class Task:
    """Host side of a task. Subclasses set the class attributes and implement build()."""
    name: str = ""
    Config: type = None
    actor_family: str = "enc_dec"
    reward_terms: tuple = ()
    termination_terms: tuple = ()
    dr_terms: tuple = ()

    def __init__(self, cfg):
        if dataclasses.is_dataclass(cfg):
            check_required(cfg, "task.")
        self.cfg = cfg

    def build(self, ctx) -> Built:
        raise NotImplementedError

    def on_update(self, it, tables, outs):
        """(table updates, log record) for update `it`: called before the first update (outs None) and after each
        update it - 1 (outs its window records); updates replace declared tables with same shape and dtype
        (docs/tasks.md)."""
        return {}, {}

    on_update._is_default = True

    def eval_env(self, env):
        """The training env without DR and noise, sharing its tables and physics (probe rollouts)."""
        raise NotImplementedError

    def evaluator(self, protocol, ctx):
        return None

    def ckpt_extra(self, tables):
        return {}

    def load_ckpt_extra(self, extra, tables):
        return None

    def policy_spec(self, env) -> dict:
        return {}
