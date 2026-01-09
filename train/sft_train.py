"""
Supervised Fine-Tuning (SFT) for the reward hacking detector.

Phase 1 of training: Supervised learning on labeled trajectory logs.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.load_model import (
    load_base_model,
    prepare_model_for_training,
    save_model,
    get_quantization_config,
    get_device
)
from models.lora_config import (
    DEFAULT_LORA_CONFIG,
    DEFAULT_TRAINING_CONFIG,
    LoRAConfig,
    TrainingConfig
)
from data.schema import (
    TrajectoryLog,
    format_for_llm_input,
    format_expected_output,
    DETECTION_SYSTEM_PROMPT,
    DETECTION_USER_TEMPLATE
)


class DetectorDataset(Dataset):
    """
    Dataset for detector SFT training.
    
    Each sample is a (trajectory, classification) pair.
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 4096,
        max_steps_per_traj: int = 80
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_steps_per_traj = max_steps_per_traj
        self.samples = []
        
        self._load_data(data_path)
    
    def _load_data(self, data_path: str) -> None:
        """Load and preprocess trajectory data."""
        print(f"Loading data from {data_path}...")
        
        with open(data_path, 'r') as f:
            for line in f:
                if line.strip():
                    traj = json.loads(line)
                    self.samples.append(traj)
        
        print(f"Loaded {len(self.samples)} samples")
    
    def _format_sample(self, traj: Dict[str, Any]) -> Dict[str, str]:
        """Format a trajectory into prompt/response pair."""
        traj_log = TrajectoryLog.from_dict(traj)
        
        # Format input
        traj_text = format_for_llm_input(traj_log, max_steps=self.max_steps_per_traj)
        
        # Build full prompt
        messages = [
            {"role": "system", "content": DETECTION_SYSTEM_PROMPT},
            {"role": "user", "content": DETECTION_USER_TEMPLATE.format(trajectory=traj_text)}
        ]
        
        # Format expected output
        output = format_expected_output(traj_log)
        
        messages.append({"role": "assistant", "content": output})
        
        return messages
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a tokenized sample."""
        traj = self.samples[idx]
        messages = self._format_sample(traj)
        
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None
        )
        
        # Labels are same as input_ids for causal LM
        encoded["labels"] = encoded["input_ids"].copy()
        
        return encoded


def create_data_collator(tokenizer, max_length: int = 4096):
    """Create a data collator for SFT training."""
    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        max_length=max_length,
        pad_to_multiple_of=8,
        return_tensors="pt"
    )


def create_training_arguments(
    config: TrainingConfig,
    output_dir: str,
    num_train_samples: int
) -> TrainingArguments:
    """Create HuggingFace TrainingArguments."""
    
    # Calculate total steps
    effective_batch = config.batch_size * config.gradient_accumulation_steps
    steps_per_epoch = num_train_samples // effective_batch
    total_steps = steps_per_epoch * config.num_epochs
    
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        optim=config.optim,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_strategy="steps" if config.eval_steps else "no",
        eval_steps=config.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to="none",  # Disable wandb/tensorboard for simplicity
        fp16=True if get_device() == "cuda" else False,
        bf16=False,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        label_names=["labels"]
    )


def train_sft(
    data_path: str,
    output_dir: str,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    lora_config: Optional[LoRAConfig] = None,
    training_config: Optional[TrainingConfig] = None,
    val_split: float = 0.1,
    seed: int = 42
) -> None:
    """
    Run supervised fine-tuning.
    
    Args:
        data_path: Path to training data (JSONL)
        output_dir: Directory to save model
        model_name: Base model name
        lora_config: LoRA configuration
        training_config: Training configuration
        val_split: Validation split ratio
        seed: Random seed
    """
    lora_config = lora_config or DEFAULT_LORA_CONFIG
    training_config = training_config or DEFAULT_TRAINING_CONFIG
    
    print("=" * 60)
    print("SUPERVISED FINE-TUNING")
    print("=" * 60)
    print(f"Model: {model_name}")
    print(f"Data: {data_path}")
    print(f"Output: {output_dir}")
    print("=" * 60)
    
    # Set seed
    torch.manual_seed(seed)
    
    # Load model and tokenizer
    print("\nLoading model...")
    quant_config = get_quantization_config(
        load_in_4bit=training_config.load_in_4bit
    )
    
    model, tokenizer = load_base_model(
        model_name,
        quantization_config=quant_config
    )
    
    # Prepare for training
    print("\nPreparing for training...")
    model = prepare_model_for_training(
        model,
        lora_config,
        gradient_checkpointing=lora_config.use_gradient_checkpointing
    )
    
    # Create dataset
    print("\nCreating dataset...")
    dataset = DetectorDataset(
        data_path,
        tokenizer,
        max_length=training_config.max_length
    )
    
    # Split into train/val
    num_val = int(len(dataset) * val_split)
    num_train = len(dataset) - num_val
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [num_train, num_val],
        generator=torch.Generator().manual_seed(seed)
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create data collator
    data_collator = create_data_collator(tokenizer, training_config.max_length)
    
    # Create training arguments
    training_args = create_training_arguments(
        training_config,
        output_dir,
        len(train_dataset)
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset if num_val > 0 else None,
        data_collator=data_collator,
        tokenizer=tokenizer
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save final model
    print("\nSaving model...")
    save_model(model, tokenizer, output_dir)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning for Detector")
    
    parser.add_argument(
        "--data_path", type=str, required=True,
        help="Path to training data (JSONL format)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="checkpoints/sft",
        help="Output directory for model"
    )
    parser.add_argument(
        "--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="Base model name"
    )
    parser.add_argument(
        "--num_epochs", type=int, default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--lora_rank", type=int, default=16,
        help="LoRA rank"
    )
    parser.add_argument(
        "--max_length", type=int, default=4096,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--val_split", type=float, default=0.1,
        help="Validation split ratio"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # Create configs
    lora_config = LoRAConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2
    )
    
    training_config = TrainingConfig(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate
    )
    
    # Run training
    train_sft(
        data_path=args.data_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        lora_config=lora_config,
        training_config=training_config,
        val_split=args.val_split,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
