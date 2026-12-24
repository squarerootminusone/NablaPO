"""Learning-rate and step-size schedules (counted in optimizer steps; `per` optimizer steps per update)."""

import jax.numpy as jnp
import optax


def lr_schedule(cfg, lr0, per=1, floor=None):
    """Constant lr0, or with decay_steps > 0 a cosine to floor x lr0 (floor default cfg.decay_to): over decay_steps
    updates after a linear warmup from 0 over warmup_steps updates (included), or with decay_start > 0 held after the
    warmup until decay_start, then the cosine from decay_start to decay_steps; constant afterwards."""
    floor = cfg.decay_to if floor is None else floor
    if cfg.decay_steps <= 0:
        return lr0
    if cfg.decay_start > 0:
        S, D, W = cfg.decay_start * per, cfg.decay_steps * per, cfg.warmup_steps * per
        assert D > S, "learner.schedule.decay_start must be below decay_steps"

        def f(c):
            warm = jnp.minimum(c / W, 1.0) if W > 0 else 1.0
            return lr0 * warm * cosine_fraction(c, D, floor, S)
        return f
    if cfg.warmup_steps > 0:
        return optax.warmup_cosine_decay_schedule(0.0, lr0, cfg.warmup_steps * per, cfg.decay_steps * per,
                                                  end_value=lr0 * floor)
    return optax.cosine_decay_schedule(lr0, cfg.decay_steps * per, alpha=floor)


def critic_floor(cfg):
    return cfg.critic_decay_to if cfg.critic_decay_to >= 0 else cfg.decay_to


def boost_factor(boost, u):
    """x mult for hold updates, then linearly back to x1 over decay updates."""
    mult, hold, dec = boost
    return 1.0 + (mult - 1.0) * jnp.clip(1.0 - (u - hold) / max(dec, 1.0), 0.0, 1.0)


def policy_schedule(cfg, lr0, per=1):
    """The policy learning rate: lr_schedule, capped at drop[1] x lr0 from update drop[0] on, times the early boost."""
    base = lr_schedule(cfg, lr0, per)
    if not cfg.drop and not cfg.boost:
        return base
    f = base if callable(base) else (lambda c: base)  # noqa: E731
    g = f
    if cfg.drop:
        u_, fr = cfg.drop
        g = lambda c: jnp.where(c >= u_ * per, jnp.minimum(f(c), lr0 * fr), f(c))  # noqa: E731
    if cfg.boost:
        h = g
        g = lambda c: h(c) * boost_factor(cfg.boost, c / per)  # noqa: E731
    return g


def cosine_fraction(it, decay_steps, floor, start=0):
    """floor + (1 - floor) * (1 + cos(pi * clip((it - start) / (decay_steps - start), 0, 1))) / 2."""
    frac = jnp.clip((jnp.asarray(it, jnp.float32) - start) / (decay_steps - start), 0.0, 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + jnp.cos(jnp.pi * frac))
