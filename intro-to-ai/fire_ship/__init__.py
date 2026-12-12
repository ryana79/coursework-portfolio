"""Simulation package for Rutgers CS 440 Project 1."""

from .core import (
    Scenario,
    Ship,
    SimulationResult,
    generate_ship,
    guaranteed_win_path,
    path_beats_any_fire,
    run_simulation,
)

__all__ = [
    "Scenario",
    "Ship",
    "SimulationResult",
    "generate_ship",
    "guaranteed_win_path",
    "path_beats_any_fire",
    "run_simulation",
]
