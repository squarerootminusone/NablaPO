"""Humanoid-object interaction: the G1 and one box object along a reference clip (docs/hoi.md)."""

from .blocks import Block, register_block
from .starts import register_start

_ENV_EXPORTS = ("register_backward_surrogate", "register_reward_hook", "register_survival_factor")

__all__ = ["Block", "register_block", "register_start", *_ENV_EXPORTS]


def __getattr__(name):
    if name in _ENV_EXPORTS:
        from . import env
        return getattr(env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
