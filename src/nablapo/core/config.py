"""LearnerConfig and its groups: the settings of the learner core ([learner] in a config file).

Every value that traced functions depend on lives here; the config is frozen before the first trace.
"""

from dataclasses import dataclass

from ..config.schema import group, opt


@dataclass(frozen=True)
class WindowConfig:
    horizon: int = opt(32, "simulated steps per BPTT window", min=1, bitwise=True)
    max_episode_steps: int = opt(500, "time limit of an episode in steps; the window bootstraps at it", min=1,
                                 bitwise=True)
    act_noise: float = opt(0.0, "standard deviation of the Gaussian action noise executed in the windows (action "
                                "units); the pathwise gradient flows through the policy mean", min=0.0, bitwise=True)
    cot_clip: float = opt(0.0, "per-sample clipping of the action cotangent dJ/da_t at every step of the backward pass "
                               "to this many times the batch median of its row norms; 0 turns it off (and the "
                               "action targets then come from unclipped gradients)", min=0.0, bitwise=True)
    mask_after_done: bool = opt(False, "an episode end inside a window ends that environment's contribution to the "
                                       "objective (the environment still restarts and feeds the critic)", bitwise=True)
    truncation_value: str = opt("next", "value an episode end at a truncation (TaskEnv.truncated) bootstraps with: "
                                        "next = V of the state reached, pre = V of the transition's start state",
                                choices=("next", "pre"), bitwise=True)
    term_penalty: float = opt(0.0, "weight W of the smooth termination penalty added to the training reward: "
                                   "-W*dt*sum_k (relu(e_k - d_k) / (h_k - d_k))^2 with e_k the task's hazard errors, "
                                   "h_k their termination thresholds and d_k = term_penalty_offsets; 0 turns it off",
                              min=0.0, bitwise=True)
    term_penalty_offsets: tuple[float, ...] = opt((), "offsets d_k of the termination penalty, one per hazard "
                                                      "feature of the task", bitwise=True)
    restart_value: bool = opt(True, "at the window end, an env whose episode ended at the last step bootstraps with the "
                                    "value of its new episode's start state (false: adds nothing)", bitwise=True)
    contact_cut: bool = opt(False, "AHAC-style adaptive window (asm, 19 Dec 2026): at a step where the task's "
                                   "TaskEnv.contact_cut(state, next) is true, that env's gradient segment ends there "
                                   "(its rewards so far plus the critic's value of the next state, as at a truncation) "
                                   "and the next segment starts from the state with its gradient stopped, so no later "
                                   "step backpropagates across the contact event", bitwise=True)
    remat: bool = opt(True, "rematerialise each window step in the backward pass instead of keeping its residuals "
                            "(less memory, more compute)")
    unroll: int = opt(1, "unroll factor of the window scan (default 1; values > 1 can deadlock with XLA GPU concurrent "
                         "command buffers)", min=1)
    hoist_encoder: bool = opt(False, "compute the goal encoder's outputs for a whole window in two batched calls "
                                     "before the scan (needs a task whose static goal is a function of the reset "
                                     "index, TaskEnv.static_goals); the same policy")
    group_stats: bool = opt(False, "batch statistics per row group of the task (TaskEnv.row_group, e.g. the episode "
                                   "type of the joint task): the median of the cotangent clip and, with action "
                                   "targets, the median of their clip and the RMS of their step are taken over the "
                                   "rows of each group instead of the whole batch", bitwise=True)
    fail_penalty: tuple[float, ...] = opt((), "(P, start): from update start on, the actor objective's step reward is "
                                              "r - P (1 - c(s')), c the task's smooth survival (TaskEnv.survival) of the "
                                              "simulator's next state, so the gradient of the fall estimate flows through "
                                              "the exact Jacobians; the critic's reward stays r; empty: off", bitwise=True)
    fail_tau: tuple[float, ...] = opt((0.02, 0.04), "temperatures of the smooth survival of fail_penalty (positions, "
                                                    "angles)", bitwise=True)
    trunc_value_grad: bool = opt(False, "backpropagate through the critic at mid-window truncations inside the scan; "
                                        "false evaluates mid-window bootstrap values in one batched post-scan pass "
                                        "with stop_gradient (the horizon value V(s_H) always keeps full gradient)",
                                 bitwise=True)


@dataclass(frozen=True)
class TargetConfig:
    enabled: bool = opt(False, "PODS-style action targets: regress the actor onto a + eta dJ/da instead of one "
                               "gradient step on the window objective", bitwise=True)
    steps: int = opt(8, "regression minibatch steps per update", min=1, bitwise=True)
    windows: int = opt(1, "number of most recent windows kept for the regression", min=1, bitwise=True)
    step_rms: float = opt(0.03, "target step: eta is set so that the RMS change of the action in task units "
                                "(TaskEnv.action_scale x action) is this value", min=0.0, bitwise=True)
    step_floor: float = opt(1.0, "the target step follows the learning-rate cosine down to this fraction of "
                                 "step_rms (1: constant)", min=0.0, max=1.0, bitwise=True)
    lr: float = opt(6e-4, "learning rate of the regression's Adam (with the actor's clipping, betas and schedule)",
                    min=0.0, bitwise=True)
    batch: int = opt(16384, "samples per regression minibatch", min=1, bitwise=True)
    clip: float = opt(-1.0, "per-sample clipping of the targets' action gradients to this many times the batch median "
                            "(negative: learner.window.cot_clip; 0: none)", bitwise=True)
    action_bound: float = opt(0.0, "> 0: targets start from the policy action clipped to +-bound and are clipped to "
                                   "+-bound; rows saturated beyond the bound (no gradient through the clamp) regress to "
                                   "it; 0: targets a + eta g unclipped, gradient rows only", min=0.0, bitwise=True)
    eps: float = opt(1e-8, "epsilon of the regression's Adam", min=0.0, bitwise=True)
    mirror_loss: float = opt(0.0, "> 0: weight L of the mirror-symmetry loss L sum_i w_i mean((pi(o_i) - M pi(M o_i)) "
                                  "s)^2 / sum_i w_i added to the regression loss, M the task's left-right mirror "
                                  "(TaskEnv.mirror), w_i the task's row weight (TaskEnv.mirror_weight), s the action "
                                  "scale; 0: off", min=0.0, bitwise=True)
    steps_early: tuple[int, ...] = opt((), "(M_early, U): phased regression, M_early regression steps per update in "
                                           "updates u with u + 1 < U, then `steps` (two compiled update programs); the "
                                           "regression learning-rate schedule stays a function of the update index (the "
                                           "optimizer's step count is mapped back to updates); empty: `steps` throughout",
                                       bitwise=True)
    clip_to_range: bool = opt(False, "clip each target to the task's setpoint range in action units "
                                     "(TaskEnv.action_limits; with residual actions shifted per row by the step's "
                                     "reference frame, TaskEnv.action_shift), so outputs beyond the range are pulled "
                                     "back to it", bitwise=True)
    adapt: tuple[float, ...] = opt((), "(lo, hi): the regression's learning rate follows the measured policy change, as "
                                       "Play2Perfect's follows the KL divergence: after each update the RMS change of "
                                       "the action at the current states (dq_rms) above hi divides the rate by 1.5, "
                                       "below lo multiplies it by 1.5; starts after the warmup from lr, no decay of the "
                                       "rate; empty: the schedule", bitwise=True)
    adapt_range: tuple[float, ...] = opt((0.02, 5.0), "bounds of adapt's multiplier of lr", bitwise=True)
    anchor: float = opt(0.0, "> 0: pull toward a slow copy of the actor (asm, 19 Dec 2026): each regression target "
                             "moves by anchor x (anchor actor's action - current action) on top of its step; the "
                             "anchor follows the actor exactly until anchor_start, then as a moving average with "
                             "anchor_decay per update. Limits the total drift, not the per-update change; 0: off",
                        min=0.0, bitwise=True)
    anchor_decay: float = opt(0.9995, "decay per update of the anchor's moving average", min=0.0, max=1.0, bitwise=True)
    anchor_start: int = opt(3000, "update from which the anchor lags the actor", min=0, bitwise=True)
    update_rms_clip: float = opt(0.0, "> 0: after each regression optimizer step, each parameter tensor's update is "
                                      "scaled so its RMS is at most this many times the step's learning rate; 0: off",
                                 min=0.0, bitwise=True)


@dataclass(frozen=True)
class CriticConfig:
    hidden: tuple[int, ...] = opt((256, 128), "hidden widths of the critic MLP", bitwise=True)
    lam: float = opt(0.95, "lambda of the TD(lambda) value targets", min=0.0, max=1.0, bitwise=True)
    epochs: int = opt(5, "epochs over each update's windows", min=1, bitwise=True)
    minibatches: int = opt(4, "minibatches per epoch", min=1, bitwise=True)
    state: str = opt("post", "state the critic is fit on: pre = the state each transition starts from (whose "
                             "lambda-return the target is), post = the state after the transition",
                     choices=("pre", "post"), bitwise=True)
    value_bound: bool = opt(False, "clip bootstrapped values (and so the targets) to +- the largest discounted "
                                   "return the task's max_reward allows", bitwise=True)
    init: str = opt("orthogonal", "initialisation of the critic MLP (see learner.actor.init)",
                    choices=("orthogonal", "mup", "he"), bitwise=True)
    activation: str = opt("elu", "hidden activation of the critic MLP", choices=("elu", "silu"), bitwise=True)
    norm: str = opt("none", "pre-activation normalisation of the critic's hidden layers (see learner.actor.norm)",
                    choices=("none", "ln", "ln1p", "rms"), bitwise=True)
    out_scale: float = opt(1.0, "scale of the critic's last-layer initialisation (0: zero init)", min=0.0, bitwise=True)
    lr: float = opt(-1.0, "learning rate of the critic (negative: learner.optim.lr)", bitwise=True)
    grad_clip: float = opt(-1.0, "global-norm gradient clip of the critic optimizer (negative: learner.optim.global_clip; "
                                 "0: none)", bitwise=True)
    b1: float = opt(0.9, "Adam beta1 of the critic", min=0.0, max=1.0, bitwise=True)
    b2: float = opt(0.999, "Adam beta2 of the critic", min=0.0, max=1.0, bitwise=True)
    norm_rate: float = opt(0.01, "update rate of the running mean / variance of the critic input (norm_kind ema)",
                           min=0.0, max=1.0, bitwise=True)
    norm_kind: str = opt("ema", "running statistics of the critic input: ema (rate norm_rate) or count (exact running "
                                "mean / variance over all samples so far)", choices=("ema", "count"), bitwise=True)
    norm_eps: float = opt(1e-5, "epsilon of the critic-input normalisation (x - mean) / sqrt(var + eps), clipped to "
                                "+-10", min=0.0, bitwise=True)
    norm_source: str = opt("post", "states whose critic inputs update the statistics: post (after each transition) or "
                                   "pre (before it)", choices=("post", "pre"), bitwise=True)
    epochs_late: tuple[int, ...] = opt((), "(E, update): from that update on only the first E of the `epochs` epochs "
                                           "run (a live count, no recompilation); a skipped epoch costs nothing and still "
                                           "advances the critic's learning-rate schedule; empty: all epochs", bitwise=True)
    skip_loss: float = opt(0.0, "> 0: a critic fit whose mean loss is at least this value, or whose new parameters or "
                                "optimizer state are non-finite, is not applied (skip and count, training goes on); "
                                "0: off", min=0.0, bitwise=True)
    loss: str = opt("mse", "critic loss / value parameterization: mse (scalar MSE), symlog (scalar MSE in symlog "
                           "space, V = symexp(z)), or twohot (distributional two-hot cross-entropy over symlog bins)",
                    choices=("mse", "symlog", "twohot"), bitwise=True)
    bins: int = opt(101, "number of bins for learner.critic.loss = twohot", min=5, bitwise=True)
    symlog_bound: float = opt(10.0, "half-range B of symlog bin grid [-B, B] for loss = twohot (symexp(10) = 22025)",
                              min=1.0, bitwise=True)
    multi_head: bool = opt(False, "one output head (its own bins with loss = twohot) per row group of the task "
                           "(TaskEnv.row_group, e.g. the object), so that groups with high returns don't squeeze the "
                           "value scale of the others", bitwise=True)


@dataclass(frozen=True)
class CollectorConfig:
    replay_steps: int = opt(0, "rows of the FIFO replay of collector states (each row one collector step of all "
                               "collector envs); 0: no collector, windows continue from the previous window's end "
                               "state", min=0, bitwise=True)
    envs: int = opt(0, "collector environments (0: learner.num_envs)", min=0, bitwise=True)
    noise: float = opt(0.1, "standard deviation of the collector's Gaussian action noise (action units)", min=0.0,
                       bitwise=True)
    utd: float = opt(0.4, "policy updates per collector step", min=1e-6, bitwise=True)
    warmup: int = opt(0, "collector steps before the first update (with any collector; not on resume). 0: none "
                         "(a world model then still takes its own wm.collect_warmup steps)", min=0, bitwise=True)
    low_val_temp: float = opt(0.0, "> 0: bias replay window-start draws toward lower-V(s) states via Gumbel-top-k "
                                   "over low_val_mult * n uniform candidates with weight floor + (1 - floor) * "
                                   "sigmoid(-temp * z); 0: uniform", min=0.0, bitwise=True)
    low_val_floor: float = opt(0.25, "minimum sampling weight floor for high-value states under low_val_temp > 0",
                               min=0.01, max=1.0, bitwise=True)
    low_val_mult: int = opt(4, "candidate oversampling factor M / n for low_val_temp > 0", min=2, bitwise=True)


@dataclass(frozen=True)
class EMAConfig:
    decay: float = opt(0.0, "Polyak decay per update of the averaged actor (0: no average); evaluation and export "
                            "read the average when it exists", min=0.0, max=1.0, bitwise=True)
    warmup: bool = opt(False, "decay after n averaging steps min(decay, (1 + n) / (10 + n))", bitwise=True)


@dataclass(frozen=True)
class OptimConfig:
    lr: float = opt(2e-4, "learning rate of the critic and of the actor's direct gradient step", min=0.0,
                    bitwise=True)
    b1: float = opt(0.9, "Adam beta1", min=0.0, max=1.0, bitwise=True)
    b2: float = opt(0.95, "Adam beta2", min=0.0, max=1.0, bitwise=True)
    global_clip: float = opt(1.0, "global-norm gradient clip of every optimizer", min=0.0, bitwise=True)
    elem_clip: float = opt(0.1, "element-wise gradient clip of the actor optimizers (0: none)", min=0.0,
                           bitwise=True)
    halt_grad_norm: float = opt(0.0, "> 0: the direct actor step (learner.targets off) is not applied when the actor "
                                     "gradient's global norm before clipping is non-finite or above this value, and "
                                     "training stops (HALTED); 0: off (non-finite gradients are skipped)", min=0.0,
                                bitwise=True)
    skip_grad_norm: float = opt(0.0, "> 0: skip and count: an update whose actor gradient's global norm (with action "
                                     "targets: the mean regression loss) is at least this value or non-finite, or whose "
                                     "new actor or optimizer state is non-finite, does not apply its actor step "
                                     "(regression steps); training goes on; 0: off", min=0.0, bitwise=True)
    muon_rms: float = opt(0.0, "> 0: Muon (optax.contrib.muon, Newton-Schulz orthogonalisation, Nesterov momentum 0.95) on "
                               "the hidden matrices of the actor's MLPs (all but each MLP's first and last layer) in the "
                               "actor optimizer and the action-target regression, with the step scaled to this RMS "
                               "(consistent_rms); the other actor parameters use Adam with Nesterov momentum; 0: Adam",
                          min=0.0, bitwise=True)
    muon_precision: str = opt("tf32", "matmul precision for Muon's Newton-Schulz orthogonalisation: tf32 (TF32 "
                                      "Tensor Cores with fp32 accumulation; legacy alias bfloat16 maps to the same "
                                      "TF32 mode on GPU), bf16 (BF16_BF16_F32), or fp32",
                              choices=("tf32", "bf16", "fp32", "bfloat16"), bitwise=True)
    mup_scale: bool = opt(False, "muP step multipliers: Adam-handled hidden and output matrices step x mup_base / fan_in "
                                 "(input matrices, biases, normalisation parameters and Muon-handled matrices x1), in "
                                 "the actor, regression and critic optimizers", bitwise=True)
    mup_base: float = opt(256.0, "base width of the muP step multipliers", min=1.0, bitwise=True)


@dataclass(frozen=True)
class ScheduleConfig:
    warmup_steps: int = opt(0, "linear learning-rate warmup from 0 over this many updates (with decay_steps > 0; "
                               "included in decay_steps)", min=0, bitwise=True)
    decay_steps: int = opt(0, "cosine decay of every learning rate to decay_to x its value over this many updates, "
                              "then constant (0: constant learning rates)", min=0, bitwise=True)
    decay_to: float = opt(0.03, "final learning-rate fraction of the cosine decay", min=0.0, max=1.0, bitwise=True)
    decay_start: int = opt(0, "> 0: hold every learning rate (and the action-target step) until this update, then the "
                              "cosine runs from here to update decay_steps (its end, not its length)", min=0, bitwise=True)
    critic_decay_to: float = opt(-1.0, "final fraction of the critic's cosine (negative: decay_to)", max=1.0,
                                 bitwise=True)
    boost: tuple[float, ...] = opt((), "(mult, hold, decay): the policy learning rates (actor and action-target "
                                       "regression) x mult for the first hold updates, then linearly back to x1 over "
                                       "decay updates, on top of their schedules; empty: none", bitwise=True)
    drop: tuple[float, ...] = opt((), "(update, fraction): from that update on, the policy learning rates are capped at "
                                      "fraction x their base value; empty: none", bitwise=True)


@dataclass(frozen=True)
class ActorConfig:
    hidden: tuple[int, ...] = opt((2048, 1024, 512, 256), "hidden widths of the encoder and of the decoder",
                                  bitwise=True)
    latent: int = opt(32, "width of the latent code between encoder and decoder", min=1, bitwise=True)
    out_scale: float = opt(0.01, "scale of the decoder's last-layer initialisation", min=0.0, bitwise=True)
    precision: str = opt("tf32", "matmul precision of the actor and critic networks (everything else runs in fp32): "
                                 "tf32, fp32, or bf16x (bf16 operands and bf16 products with fp32 accumulation)",
                         choices=("tf32", "fp32", "bf16x"), bitwise=True)
    init: str = opt("orthogonal", "initialisation: orthogonal (gain sqrt 2), mup (input matrix He normal, other "
                                  "matrices LeCun normal) or he (plain normal, variance 2/fan_in)",
                    choices=("orthogonal", "mup", "he"), bitwise=True)
    input_norm: bool = opt(False, "mlp actors: inputs normalised by the critic's running statistics (tasks whose "
                                  "policy and critic observations coincide)", bitwise=True)
    input_ema: float = opt(0.0, "> 0: enc_dec actors: inputs [history, goal] normalised by a running mean and variance "
                                "(eps 1e-5, clipped to +-10), set from the first batch of reset states and then "
                                "updated after every update as an EMA with this rate over the policy observations "
                                "of the batch's current states; not with learner.window.hoist_encoder; 0: off",
                        min=0.0, max=1.0, bitwise=True)
    activation: str = opt("elu", "hidden activation of the encoder and decoder", choices=("elu", "silu"), bitwise=True)
    norm: str = opt("none", "pre-activation normalisation of every hidden layer of the encoder and decoder: ln "
                            "(LayerNorm), ln1p (LayerNorm with one-pass statistics), rms (RMSNorm with bias), with "
                            "learnable gain and bias", choices=("none", "ln", "ln1p", "rms"), bitwise=True)
    experts: int = opt(1, "> 1: soft-gated Mixture-of-Experts MLP actor (E parallel expert MLPs + 2-layer soft router "
                          "softmax(gate(x)) from continuous observations, zero task IDs); 1: plain MLP",
                       min=1, bitwise=True)
    router_hidden: int = opt(64, "hidden width of the Soft-MoE router MLP when learner.actor.experts > 1",
                             min=8, bitwise=True)


@dataclass(frozen=True)
class LearnerConfig:
    num_envs: int = opt(4096, "BPTT windows per update", min=1, bitwise=True)
    gamma: float = opt(0.99, "discount factor", min=0.0, max=1.0, bitwise=True)
    aux: tuple[str, ...] = opt((), "auxiliary models (nablapo.core.aux, registered names) fit once per update on the "
                                   "window records; the task's rewards read them", bitwise=True)
    window: WindowConfig = group(WindowConfig, "BPTT windows")
    targets: TargetConfig = group(TargetConfig, "action targets")
    critic: CriticConfig = group(CriticConfig, "critic")
    collector: CollectorConfig = group(CollectorConfig, "data collector and replay")
    ema: EMAConfig = group(EMAConfig, "Polyak average of the actor")
    optim: OptimConfig = group(OptimConfig, "optimizers")
    schedule: ScheduleConfig = group(ScheduleConfig, "learning-rate schedules")
    actor: ActorConfig = group(ActorConfig, "actor network")
