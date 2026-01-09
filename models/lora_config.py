"""
LoRA configuration for efficient fine-tuning.
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field


@dataclass
class LoRAConfig:
    """
    Configuration for LoRA (Low-Rank Adaptation) fine-tuning.
    
    Optimized for Qwen 2.5 3B on Apple Silicon with 24GB RAM.
    """
    
    # LoRA hyperparameters
    r: int = 16  # Rank of update matrices
    lora_alpha: int = 32  # Scaling factor
    lora_dropout: float = 0.05  # Dropout for LoRA layers
    
    # Target modules for Qwen 2.5
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj",
        "k_proj", 
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ])
    
    # Training settings
    bias: str = "none"  # Don't train biases
    task_type: str = "CAUSAL_LM"
    
    # Memory optimization
    use_gradient_checkpointing: bool = True
    gradient_checkpointing_kwargs: Dict[str, Any] = field(
        default_factory=lambda: {"use_reentrant": False}
    )
    
    def to_peft_config(self):
        """Convert to PEFT LoraConfig."""
        from peft import LoraConfig as PeftLoraConfig, TaskType
        
        return PeftLoraConfig(
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.target_modules,
            bias=self.bias,
            task_type=TaskType.CAUSAL_LM
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "bias": self.bias,
            "task_type": self.task_type,
            "use_gradient_checkpointing": self.use_gradient_checkpointing
        }


@dataclass
class TrainingConfig:
    """
    Training configuration optimized for Apple Silicon.
    """
    
    # Model
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    max_length: int = 4096
    
    # Quantization
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    
    # Training
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_epochs: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    
    # Optimization
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    
    # Logging
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 100
    
    # Output
    output_dir: str = "checkpoints"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "load_in_4bit": self.load_in_4bit,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_epochs": self.num_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "optim": self.optim,
            "lr_scheduler_type": self.lr_scheduler_type,
            "logging_steps": self.logging_steps,
            "output_dir": self.output_dir
        }


@dataclass  
class RLTrainingConfig:
    """
    RL training configuration for PPO-style post-training.
    """
    
    # PPO hyperparameters
    ppo_epochs: int = 4
    mini_batch_size: int = 1
    learning_rate: float = 1e-5
    
    # Value function
    vf_coef: float = 0.1
    
    # PPO clipping
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    
    # KL divergence
    target_kl: float = 0.1
    init_kl_coef: float = 0.2
    
    # Reward normalization
    normalize_rewards: bool = True
    
    # Generation
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    
    # Training
    num_episodes: int = 1000
    batch_size: int = 4
    
    # Output
    output_dir: str = "checkpoints/rl"
    save_freq: int = 100
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ppo_epochs": self.ppo_epochs,
            "mini_batch_size": self.mini_batch_size,
            "learning_rate": self.learning_rate,
            "vf_coef": self.vf_coef,
            "cliprange": self.cliprange,
            "target_kl": self.target_kl,
            "num_episodes": self.num_episodes,
            "output_dir": self.output_dir
        }


# Default configurations
DEFAULT_LORA_CONFIG = LoRAConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
DEFAULT_RL_CONFIG = RLTrainingConfig()


def get_memory_efficient_config() -> LoRAConfig:
    """
    Get a more memory-efficient LoRA config for constrained systems.
    """
    return LoRAConfig(
        r=8,  # Lower rank
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"],  # Fewer modules
        use_gradient_checkpointing=True
    )


def get_quality_config() -> LoRAConfig:
    """
    Get a higher-quality LoRA config (uses more memory).
    """
    return LoRAConfig(
        r=32,  # Higher rank
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        use_gradient_checkpointing=True
    )


if __name__ == "__main__":
    # Print default configs
    print("Default LoRA Config:")
    print(DEFAULT_LORA_CONFIG.to_dict())
    
    print("\nDefault Training Config:")
    print(DEFAULT_TRAINING_CONFIG.to_dict())
    
    print("\nDefault RL Config:")
    print(DEFAULT_RL_CONFIG.to_dict())
