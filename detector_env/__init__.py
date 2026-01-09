"""
Detector environment module.
"""

from .detector_gym import DetectorEnv, BatchDetectorEnv, create_detector_env
from .reward_fn import (
    compute_reward,
    compute_iou,
    compute_evidence_overlap,
    parse_detector_output,
    RewardFunction,
    default_reward_fn
)
from .evaluator import DetectorEvaluator, create_evaluator

__all__ = [
    'DetectorEnv',
    'BatchDetectorEnv',
    'create_detector_env',
    'compute_reward',
    'compute_iou',
    'compute_evidence_overlap',
    'parse_detector_output',
    'RewardFunction',
    'default_reward_fn',
    'DetectorEvaluator',
    'create_evaluator'
]
