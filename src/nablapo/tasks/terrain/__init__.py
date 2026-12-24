"""The terrain family: G1 locomotion over a TerrainSource's tiles, with a height scan (docs/terrain.md).

Public names: TerrainSource, Geometry (source), BasicGenerator, GeneratorConfig (generator), Component, LaneCommand,
GaitClock, StaticLevels, RewardTerm, EvalScenario and the register_* functions (hooks), HeightScan (sensors),
TerrainTask (task).
"""

from .generator import BasicGenerator, GeneratorConfig  # noqa: F401
from .hooks import (  # noqa: F401
    Component, EvalScenario, GaitClock, LaneCommand, RewardTerm, StaticLevels, register_clock,
    register_command, register_component, register_eval, register_levels, register_metric,
    register_source, register_term,
)
from .source import Geometry, TerrainSource  # noqa: F401
