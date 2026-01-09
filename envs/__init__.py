"""
Environments module for reward hacking detection.
"""

from .gridworld import GridworldEnv, GridworldState
from .keydoor import KeyDoorEnv, KeyDoorState, ObjectiveStatus
from .utils import (
    Direction,
    StepInfo,
    manhattan_distance,
    format_position,
    format_trajectory_for_llm,
    detect_loops,
    summarize_trajectory
)

__all__ = [
    'GridworldEnv',
    'GridworldState', 
    'KeyDoorEnv',
    'KeyDoorState',
    'ObjectiveStatus',
    'Direction',
    'StepInfo',
    'manhattan_distance',
    'format_position',
    'format_trajectory_for_llm',
    'detect_loops',
    'summarize_trajectory'
]
