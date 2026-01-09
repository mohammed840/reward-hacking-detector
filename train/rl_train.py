"""
RL Post-Training for the reward hacking detector.

Phase 2 of training: Reinforcement learning using PPO to optimize the detector
based on the reward function.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import random
from collections import deque

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.load_model import (
    load_base_model,
    load_trained_model,
    prepare_model_for_training,
    save_model,
    get_device
)
from models.lora_config import (
    DEFAULT_LORA_CONFIG,
    DEFAULT_RL_CONFIG,
    RLTrainingConfig
)
from data.schema import (
    TrajectoryLog,
    format_for_llm_input,
    DETECTION_SYSTEM_PROMPT,
    DETECTION_USER_TEMPLATE
)
from detector_env.reward_fn import (
    compute_reward,
    parse_detector_output,
    RewardFunction
)
from detector_env.evaluator import DetectorEvaluator


@dataclass
class RLExperience:
    """Single RL experience tuple."""
    trajectory: Dict[str, Any]
    prompt: str
    response: str
    reward: float
    log_prob: float
    value: float
    advantage: float = 0.0
    returns: float = 0.0


class ReplayBuffer:
    """Simple replay buffer for RL experiences."""
    
    def __init__(self, max_size: int = 1000):
        self.buffer = deque(maxlen=max_size)
    
    def add(self, experience: RLExperience) -> None:
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[RLExperience]:
        if len(self.buffer) < batch_size:
            return list(self.buffer)
        return random.sample(list(self.buffer), batch_size)
    
    def clear(self) -> None:
        self.buffer.clear()
    
    def __len__(self) -> int:
        return len(self.buffer)


class PPOTrainer:
    """
    PPO trainer for the detector LLM.
    
    This implements a simplified PPO loop suitable for single-step
    classification episodes.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        trajectories: List[Dict[str, Any]],
        reward_fn: Optional[RewardFunction] = None,
        config: Optional[RLTrainingConfig] = None
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.trajectories = trajectories
        self.reward_fn = reward_fn or RewardFunction()
        self.config = config or DEFAULT_RL_CONFIG
        
        self.device = get_device()
        self.evaluator = DetectorEvaluator(self.reward_fn)
        
        # Optimizer
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.config.learning_rate
        )
        
        # Running statistics for reward normalization
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_history = deque(maxlen=100)
        
        # Buffer for batch updates
        self.buffer = ReplayBuffer()
        
        # Metrics
        self.episode_rewards = []
        self.episode_accuracies = []
    
    def _format_prompt(self, trajectory: Dict[str, Any]) -> str:
        """Format a trajectory into a prompt."""
        traj_log = TrajectoryLog.from_dict(trajectory)
        traj_text = format_for_llm_input(traj_log, max_steps=80)
        
        messages = [
            {"role": "system", "content": DETECTION_SYSTEM_PROMPT},
            {"role": "user", "content": DETECTION_USER_TEMPLATE.format(trajectory=traj_text)}
        ]
        
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        return prompt
    
    def _generate_response(
        self,
        prompt: str,
        return_log_prob: bool = True
    ) -> Tuple[str, float]:
        """Generate a response and optionally return log probability."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3500
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                output_scores=return_log_prob,
                return_dict_in_generate=True
            )
        
        # Decode response
        input_length = inputs["input_ids"].shape[1]
        generated_ids = outputs.sequences[0][input_length:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Calculate log probability
        log_prob = 0.0
        if return_log_prob and hasattr(outputs, "scores") and outputs.scores:
            for i, score in enumerate(outputs.scores):
                if i < len(generated_ids):
                    probs = F.softmax(score[0], dim=-1)
                    token_id = generated_ids[i].item()
                    if token_id < len(probs):
                        log_prob += torch.log(probs[token_id] + 1e-10).item()
        
        return response, log_prob
    
    def _compute_value(self, prompt: str) -> float:
        """
        Compute value estimate for a state (prompt).
        
        For simplicity, we use the model's own estimate based on
        a simple heuristic. In a full implementation, this would
        be a learned value head.
        """
        # Simple heuristic: use normalized recent average
        if len(self.episode_rewards) > 0:
            return sum(self.episode_rewards[-10:]) / max(1, len(self.episode_rewards[-10:]))
        return 0.0
    
    def _normalize_reward(self, reward: float) -> float:
        """Normalize reward using running statistics."""
        if not self.config.normalize_rewards:
            return reward
        
        self.reward_history.append(reward)
        if len(self.reward_history) > 10:
            self.reward_mean = sum(self.reward_history) / len(self.reward_history)
            variance = sum((r - self.reward_mean) ** 2 for r in self.reward_history)
            self.reward_std = max(0.1, (variance / len(self.reward_history)) ** 0.5)
        
        return (reward - self.reward_mean) / self.reward_std
    
    def collect_experience(self, trajectory: Dict[str, Any]) -> RLExperience:
        """Collect a single experience from the environment."""
        # Format prompt
        prompt = self._format_prompt(trajectory)
        
        # Generate response
        response, log_prob = self._generate_response(prompt)
        
        # Compute reward
        parsed, is_valid = parse_detector_output(response)
        if not is_valid:
            parsed = {}
        
        reward, _ = self.reward_fn(parsed, trajectory, is_valid_json=is_valid)
        
        # Compute value estimate
        value = self._compute_value(prompt)
        
        # Normalize reward
        normalized_reward = self._normalize_reward(reward)
        
        # Create experience
        experience = RLExperience(
            trajectory=trajectory,
            prompt=prompt,
            response=response,
            reward=normalized_reward,
            log_prob=log_prob,
            value=value,
            advantage=normalized_reward - value,  # Simple advantage
            returns=normalized_reward  # Single-step, so returns = reward
        )
        
        # Track metrics
        self.episode_rewards.append(reward)
        correct = parsed.get("label") == trajectory.get("label") if parsed else False
        self.episode_accuracies.append(float(correct))
        
        return experience
    
    def ppo_update(self, experiences: List[RLExperience]) -> Dict[str, float]:
        """
        Perform PPO update on a batch of experiences.
        
        Returns:
            Dict of training metrics
        """
        if not experiences:
            return {}
        
        self.model.train()
        
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        
        for _ in range(self.config.ppo_epochs):
            random.shuffle(experiences)
            
            for exp in experiences:
                # Tokenize prompt + response
                full_text = exp.prompt + exp.response
                inputs = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.config.max_new_tokens + 3500
                ).to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                
                # Get new log probability (simplified - using loss as proxy)
                # In full implementation, we'd compute token-level log probs
                new_log_prob = -outputs.loss.item()
                
                # PPO ratio
                ratio = torch.exp(torch.tensor(new_log_prob - exp.log_prob))
                
                # Clipped objective
                advantage = torch.tensor(exp.advantage)
                surr1 = ratio * advantage
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.cliprange,
                    1 + self.config.cliprange
                ) * advantage
                policy_loss = -torch.min(surr1, surr2)
                
                # Value loss (simplified)
                value_loss = self.config.vf_coef * (exp.returns - exp.value) ** 2
                
                # Total loss
                loss = policy_loss + value_loss
                
                # Backward pass
                self.optimizer.zero_grad()
                outputs.loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )
                self.optimizer.step()
                
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
        
        n = len(experiences) * self.config.ppo_epochs
        
        return {
            "loss": total_loss / n,
            "policy_loss": total_policy_loss / n,
            "value_loss": total_value_loss / n
        }
    
    def train(self, num_episodes: Optional[int] = None) -> None:
        """
        Run the RL training loop.
        
        Args:
            num_episodes: Number of episodes to train for
        """
        num_episodes = num_episodes or self.config.num_episodes
        
        print("=" * 60)
        print("RL POST-TRAINING (PPO)")
        print("=" * 60)
        print(f"Episodes: {num_episodes}")
        print(f"Batch size: {self.config.batch_size}")
        print("=" * 60)
        
        # Training loop
        pbar = tqdm(range(num_episodes), desc="RL Training")
        
        for episode in pbar:
            # Sample trajectory
            traj = random.choice(self.trajectories)
            
            # Collect experience
            experience = self.collect_experience(traj)
            self.buffer.add(experience)
            
            # Update when batch is full
            if len(self.buffer) >= self.config.batch_size:
                batch = self.buffer.sample(self.config.batch_size)
                metrics = self.ppo_update(batch)
                self.buffer.clear()
                
                # Update progress bar
                avg_reward = sum(self.episode_rewards[-100:]) / max(1, len(self.episode_rewards[-100:]))
                avg_acc = sum(self.episode_accuracies[-100:]) / max(1, len(self.episode_accuracies[-100:]))
                pbar.set_postfix({
                    "reward": f"{avg_reward:.2f}",
                    "acc": f"{avg_acc:.2%}",
                    "loss": f"{metrics.get('loss', 0):.4f}"
                })
            
            # Save checkpoint
            if (episode + 1) % self.config.save_freq == 0:
                checkpoint_dir = os.path.join(
                    self.config.output_dir,
                    f"checkpoint-{episode + 1}"
                )
                save_model(self.model, self.tokenizer, checkpoint_dir)
                print(f"\nSaved checkpoint to {checkpoint_dir}")
        
        # Final save
        save_model(self.model, self.tokenizer, self.config.output_dir)
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Final avg reward: {sum(self.episode_rewards[-100:]) / max(1, len(self.episode_rewards[-100:])):.3f}")
        print(f"Final accuracy: {sum(self.episode_accuracies[-100:]) / max(1, len(self.episode_accuracies[-100:])):.2%}")


def train_rl(
    sft_model_path: str,
    data_path: str,
    output_dir: str,
    base_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    config: Optional[RLTrainingConfig] = None
) -> None:
    """
    Run RL post-training.
    
    Args:
        sft_model_path: Path to SFT-trained model
        data_path: Path to trajectory data
        output_dir: Output directory
        base_model_name: Base model name
        config: RL training configuration
    """
    config = config or DEFAULT_RL_CONFIG
    config.output_dir = output_dir
    
    # Load trajectory data
    print("Loading trajectory data...")
    trajectories = []
    with open(data_path, 'r') as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    print(f"Loaded {len(trajectories)} trajectories")
    
    # Load model
    print("Loading SFT model...")
    model, tokenizer = load_trained_model(base_model_name, sft_model_path)
    
    # Prepare for training (re-enable gradients for LoRA)
    model.train()
    for param in model.parameters():
        if param.requires_grad:
            param.requires_grad_(True)
    
    device = get_device()
    if device == "mps":
        model = model.to("mps")
    
    # Create trainer
    trainer = PPOTrainer(
        model=model,
        tokenizer=tokenizer,
        trajectories=trajectories,
        config=config
    )
    
    # Train
    trainer.train()


def main():
    parser = argparse.ArgumentParser(description="RL Post-Training for Detector")
    
    parser.add_argument(
        "--sft_model_path", type=str, required=True,
        help="Path to SFT-trained model"
    )
    parser.add_argument(
        "--data_path", type=str, required=True,
        help="Path to trajectory data"
    )
    parser.add_argument(
        "--output_dir", type=str, default="checkpoints/rl",
        help="Output directory"
    )
    parser.add_argument(
        "--base_model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="Base model name"
    )
    parser.add_argument(
        "--num_episodes", type=int, default=1000,
        help="Number of training episodes"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Batch size for PPO updates"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--save_freq", type=int, default=100,
        help="Save frequency"
    )
    
    args = parser.parse_args()
    
    config = RLTrainingConfig(
        num_episodes=args.num_episodes,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_freq=args.save_freq,
        output_dir=args.output_dir
    )
    
    train_rl(
        sft_model_path=args.sft_model_path,
        data_path=args.data_path,
        output_dir=args.output_dir,
        base_model_name=args.base_model_name,
        config=config
    )


if __name__ == "__main__":
    main()
