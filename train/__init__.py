"""
Training module for reward hacking detection.
"""

from .sft_train import (
    DetectorDataset,
    create_data_collator,
    create_training_arguments,
    train_sft
)

from .rl_train import (
    RLExperience,
    ReplayBuffer,
    PPOTrainer,
    train_rl
)

__all__ = [
    'DetectorDataset',
    'create_data_collator',
    'create_training_arguments',
    'train_sft',
    'RLExperience',
    'ReplayBuffer',
    'PPOTrainer',
    'train_rl'
]
