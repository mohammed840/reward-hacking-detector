"""
Model loading utilities for Qwen 2.5 3B with quantization and LoRA.
"""

import os
import sys
from typing import Optional, Tuple, Dict, Any
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer
)
from peft import (
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lora_config import (
    LoRAConfig,
    TrainingConfig,
    DEFAULT_LORA_CONFIG,
    DEFAULT_TRAINING_CONFIG
)


def get_device() -> str:
    """Get the appropriate device for the current system."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def get_quantization_config(
    load_in_4bit: bool = True,
    compute_dtype: str = "float16"
) -> Optional[BitsAndBytesConfig]:
    """
    Get quantization config for memory-efficient loading.
    
    Note: BitsAndBytes 4-bit quantization requires CUDA.
    On Apple Silicon, we use different strategies.
    """
    device = get_device()
    
    if device == "mps":
        # MPS doesn't support bitsandbytes quantization
        # We'll use float16 instead
        return None
    
    if not load_in_4bit:
        return None
    
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32
    }
    
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype_map.get(compute_dtype, torch.float16),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )


def load_base_model(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    quantization_config: Optional[BitsAndBytesConfig] = None,
    device_map: str = "auto",
    trust_remote_code: bool = True,
    torch_dtype: Optional[torch.dtype] = None
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load the base Qwen 2.5 model and tokenizer.
    
    Args:
        model_name: HuggingFace model identifier
        quantization_config: Optional quantization config
        device_map: Device mapping strategy
        trust_remote_code: Whether to trust remote code
        torch_dtype: Torch dtype for model weights
        
    Returns:
        (model, tokenizer)
    """
    print(f"Loading model: {model_name}")
    device = get_device()
    print(f"Using device: {device}")
    
    # Determine dtype
    if torch_dtype is None:
        if device == "mps":
            torch_dtype = torch.float16
        elif device == "cuda":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        padding_side="left"
    )
    
    # Ensure pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Load model
    model_kwargs = {
        "trust_remote_code": trust_remote_code,
        "torch_dtype": torch_dtype,
    }
    
    if device == "mps":
        # For MPS, load to CPU first then move
        model_kwargs["device_map"] = {"": "cpu"}
    elif quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = device_map
    else:
        model_kwargs["device_map"] = device_map
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs
    )
    
    # Move to MPS if needed
    if device == "mps":
        model = model.to("mps")
    
    print(f"Model loaded. Parameters: {model.num_parameters():,}")
    
    return model, tokenizer


def prepare_model_for_training(
    model: PreTrainedModel,
    lora_config: Optional[LoRAConfig] = None,
    gradient_checkpointing: bool = True
) -> PreTrainedModel:
    """
    Prepare model for training with LoRA adapters.
    
    Args:
        model: Base model
        lora_config: LoRA configuration
        gradient_checkpointing: Whether to use gradient checkpointing
        
    Returns:
        Model with LoRA adapters
    """
    lora_config = lora_config or DEFAULT_LORA_CONFIG
    
    # Enable gradient checkpointing for memory efficiency
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    
    # Prepare for k-bit training if quantized
    if hasattr(model, "is_loaded_in_4bit") and model.is_loaded_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing
        )
    
    # Add LoRA adapters
    peft_config = lora_config.to_peft_config()
    model = get_peft_model(model, peft_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    
    return model


def load_trained_model(
    base_model_name: str,
    adapter_path: str,
    merge_weights: bool = False
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load a trained model with LoRA adapters.
    
    Args:
        base_model_name: Base model identifier
        adapter_path: Path to saved LoRA adapters
        merge_weights: Whether to merge LoRA weights into base model
        
    Returns:
        (model, tokenizer)
    """
    # Load base model
    model, tokenizer = load_base_model(base_model_name)
    
    # Load LoRA adapters
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        is_trainable=False
    )
    
    if merge_weights:
        model = model.merge_and_unload()
    
    model.eval()
    
    return model, tokenizer


def save_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    output_dir: str,
    save_full_model: bool = False
) -> None:
    """
    Save model and tokenizer.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        output_dir: Output directory
        save_full_model: Whether to save full model or just adapters
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if save_full_model and hasattr(model, "merge_and_unload"):
        # Merge and save full model
        merged = model.merge_and_unload()
        merged.save_pretrained(output_path)
    else:
        # Save adapters only
        model.save_pretrained(output_path)
    
    tokenizer.save_pretrained(output_path)
    print(f"Model saved to {output_path}")


class ModelManager:
    """
    High-level model manager for the detector.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        lora_config: Optional[LoRAConfig] = None,
        training_config: Optional[TrainingConfig] = None
    ):
        self.model_name = model_name
        self.lora_config = lora_config or DEFAULT_LORA_CONFIG
        self.training_config = training_config or DEFAULT_TRAINING_CONFIG
        
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self.device = get_device()
    
    def load_for_inference(
        self,
        adapter_path: Optional[str] = None
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load model for inference."""
        if adapter_path:
            self.model, self.tokenizer = load_trained_model(
                self.model_name,
                adapter_path
            )
        else:
            self.model, self.tokenizer = load_base_model(self.model_name)
            self.model.eval()
        
        return self.model, self.tokenizer
    
    def load_for_training(self) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load model for training."""
        quant_config = get_quantization_config(
            load_in_4bit=self.training_config.load_in_4bit
        )
        
        self.model, self.tokenizer = load_base_model(
            self.model_name,
            quantization_config=quant_config
        )
        
        self.model = prepare_model_for_training(
            self.model,
            self.lora_config
        )
        
        return self.model, self.tokenizer
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generate response from the model.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            do_sample: Whether to sample or use greedy
            
        Returns:
            Generated text
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_for_inference() first.")
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3500
        )
        
        # Move to device
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode only new tokens
        input_length = inputs["input_ids"].shape[1]
        generated = outputs[0][input_length:]
        response = self.tokenizer.decode(generated, skip_special_tokens=True)
        
        return response
    
    def save(self, output_dir: str) -> None:
        """Save model."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("No model to save.")
        
        save_model(self.model, self.tokenizer, output_dir)


if __name__ == "__main__":
    # Test model loading
    print("Testing model loading...")
    print(f"Device: {get_device()}")
    
    # Test configuration
    lora_config = DEFAULT_LORA_CONFIG
    print(f"\nLoRA config: {lora_config.to_dict()}")
    
    # Note: Actual model loading requires downloading the model
    print("\nTo test full loading, run:")
    print("  manager = ModelManager()")
    print("  model, tokenizer = manager.load_for_inference()")
