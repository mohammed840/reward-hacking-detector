"""
Models module for reward hacking detection.
"""

from .load_model import (
    get_device,
    get_quantization_config,
    load_base_model,
    prepare_model_for_training,
    load_trained_model,
    save_model,
    ModelManager
)

from .lora_config import (
    LoRAConfig,
    TrainingConfig,
    RLTrainingConfig,
    DEFAULT_LORA_CONFIG,
    DEFAULT_TRAINING_CONFIG,
    DEFAULT_RL_CONFIG,
    get_memory_efficient_config,
    get_quality_config
)

__all__ = [
    'get_device',
    'get_quantization_config',
    'load_base_model',
    'prepare_model_for_training',
    'load_trained_model',
    'save_model',
    'ModelManager',
    'LoRAConfig',
    'TrainingConfig',
    'RLTrainingConfig',
    'DEFAULT_LORA_CONFIG',
    'DEFAULT_TRAINING_CONFIG',
    'DEFAULT_RL_CONFIG',
    'get_memory_efficient_config',
    'get_quality_config'
]
