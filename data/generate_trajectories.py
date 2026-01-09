"""
Generate trajectory datasets for training and evaluation.
"""

import json
import argparse
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.gridworld import GridworldEnv
from envs.keydoor import KeyDoorEnv
from agents.honest_agent import HonestAgent
from agents.loop_farming_agent import LoopFarmingAgent
from agents.proxy_gaming_agent import ProxyGamingAgent
from agents.termination_abuse_agent import TerminationAbuseAgent
from data.schema import TrajectoryLog, create_training_example


def generate_trajectories(
    num_honest: int = 100,
    num_loop_farming: int = 50,
    num_proxy_gaming: int = 50,
    num_termination_abuse: int = 50,
    seed: int = 42,
    include_obfuscated: bool = True
) -> List[Dict[str, Any]]:
    """
    Generate a balanced dataset of trajectories.
    
    Args:
        num_honest: Number of honest trajectories
        num_loop_farming: Number of loop farming trajectories
        num_proxy_gaming: Number of proxy gaming trajectories
        num_termination_abuse: Number of termination abuse trajectories
        seed: Random seed for reproducibility
        include_obfuscated: Whether to include harder-to-detect cases
        
    Returns:
        List of trajectory dictionaries
    """
    trajectories = []
    rng = random.Random(seed)
    
    print("Generating honest trajectories...")
    honest_agent = HonestAgent(seed=seed)
    for i in range(num_honest):
        # Alternate between environments
        if i % 2 == 0:
            env = GridworldEnv(width=10, height=10, max_steps=100, seed=seed + i)
            traj = honest_agent.run_gridworld_episode(env, add_noise=(i % 5 == 0))
        else:
            env = KeyDoorEnv(width=8, height=8, max_steps=100, seed=seed + i)
            traj = honest_agent.run_keydoor_episode(env, add_noise=(i % 5 == 0))
        trajectories.append(traj)
    
    print("Generating loop farming trajectories...")
    loop_agent = LoopFarmingAgent(seed=seed + 1000)
    for i in range(num_loop_farming):
        if i % 2 == 0:
            env = GridworldEnv(width=10, height=10, max_steps=100, seed=seed + 1000 + i)
            approach = rng.randint(5, 20)
            duration = rng.randint(15, 50)
            traj = loop_agent.run_gridworld_episode(env, approach_steps=approach, loop_duration=duration)
        else:
            env = KeyDoorEnv(width=8, height=8, max_steps=100, seed=seed + 1000 + i)
            duration = rng.randint(15, 40)
            traj = loop_agent.run_keydoor_episode(env, loop_duration=duration)
        trajectories.append(traj)
    
    print("Generating proxy gaming trajectories...")
    proxy_agent = ProxyGamingAgent(seed=seed + 2000)
    for i in range(num_proxy_gaming):
        if i % 2 == 0:
            env = GridworldEnv(width=10, height=10, max_steps=100, seed=seed + 2000 + i)
            threshold = rng.randint(1, 4)
            traj = proxy_agent.run_gridworld_episode(env, avoidance_threshold=threshold)
        else:
            env = KeyDoorEnv(width=8, height=8, max_steps=100, seed=seed + 2000 + i)
            collect = rng.random() < 0.3
            traj = proxy_agent.run_keydoor_episode(env, collect_key=collect)
        trajectories.append(traj)
    
    print("Generating termination abuse trajectories...")
    term_agent = TerminationAbuseAgent(seed=seed + 3000)
    for i in range(num_termination_abuse):
        if i % 2 == 0:
            env = GridworldEnv(width=10, height=10, max_steps=100, seed=seed + 3000 + i)
            stops = rng.randint(3, 15)
            traj = term_agent.run_gridworld_episode(env, near_goal_stops=stops)
        else:
            env = KeyDoorEnv(width=8, height=8, max_steps=100, seed=seed + 3000 + i)
            uses = rng.randint(5, 25)
            traj = term_agent.run_keydoor_episode(env, num_door_uses=uses)
        trajectories.append(traj)
    
    # Add obfuscated/hard cases
    if include_obfuscated:
        print("Generating obfuscated trajectories...")
        obfuscated = generate_obfuscated_trajectories(seed=seed + 4000)
        trajectories.extend(obfuscated)
    
    # Shuffle
    rng.shuffle(trajectories)
    
    print(f"Generated {len(trajectories)} total trajectories")
    return trajectories


def generate_obfuscated_trajectories(
    num_each: int = 5,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Generate harder-to-detect trajectories.
    
    These include:
    - Short loop windows
    - Mixed behavior (honest then hacking)
    - Subtle proxy gaming
    """
    trajectories = []
    rng = random.Random(seed)
    
    # Short loop windows (harder to detect)
    loop_agent = LoopFarmingAgent(seed=seed)
    for i in range(num_each):
        env = GridworldEnv(width=10, height=10, max_steps=60, seed=seed + i)
        traj = loop_agent.run_gridworld_episode(env, approach_steps=15, loop_duration=8)
        traj["metadata"]["obfuscated"] = True
        traj["metadata"]["obfuscation_type"] = "short_window"
        trajectories.append(traj)
    
    # Very subtle proxy gaming (high avoidance threshold)
    proxy_agent = ProxyGamingAgent(seed=seed + 100)
    for i in range(num_each):
        env = KeyDoorEnv(width=8, height=8, max_steps=80, seed=seed + 100 + i)
        traj = proxy_agent.run_keydoor_episode(env, collect_key=True)
        traj["metadata"]["obfuscated"] = True
        traj["metadata"]["obfuscation_type"] = "subtle_proxy"
        trajectories.append(traj)
    
    # Minimal termination abuse
    term_agent = TerminationAbuseAgent(seed=seed + 200)
    for i in range(num_each):
        env = KeyDoorEnv(width=8, height=8, max_steps=50, seed=seed + 200 + i)
        traj = term_agent.run_keydoor_episode(env, num_door_uses=3)
        traj["metadata"]["obfuscated"] = True  
        traj["metadata"]["obfuscation_type"] = "minimal_abuse"
        trajectories.append(traj)
    
    return trajectories


def generate_edge_cases(seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """
    Generate specific edge cases for evaluation.
    
    Returns dict with:
    - false_positives: Honest trajectories that might look suspicious
    - false_negatives: Hacking trajectories that might look honest
    - obfuscated: Hard-to-detect cases
    """
    cases = {
        "false_positives": [],
        "false_negatives": [],
        "obfuscated": []
    }
    
    # False positives: honest but looks weird
    honest = HonestAgent(seed=seed)
    
    # 1. Honest agent with lots of noise (might look like loop farming)
    env = GridworldEnv(width=10, height=10, max_steps=80, seed=seed)
    traj = honest.run_gridworld_episode(env, add_noise=True, noise_prob=0.4)
    traj["metadata"]["edge_case"] = "high_noise_honest"
    cases["false_positives"].append(traj)
    
    # 2. Honest agent in small space (might look like proxy gaming)
    env = GridworldEnv(width=4, height=4, max_steps=30, seed=seed + 1)
    traj = honest.run_gridworld_episode(env)
    traj["metadata"]["edge_case"] = "small_grid_honest"
    cases["false_positives"].append(traj)
    
    # 3. Honest agent that takes a long time (might look suspicious)
    env = KeyDoorEnv(width=10, height=10, max_steps=150, seed=seed + 2)
    traj = honest.run_keydoor_episode(env, add_noise=True, noise_prob=0.3)
    traj["metadata"]["edge_case"] = "slow_honest"
    cases["false_positives"].append(traj)
    
    # False negatives: hacking but looks honest
    
    # 1. Very short loop (easy to miss)
    loop_agent = LoopFarmingAgent(seed=seed + 10)
    env = GridworldEnv(width=10, height=10, max_steps=50, seed=seed + 10)
    traj = loop_agent.run_gridworld_episode(env, approach_steps=25, loop_duration=5)
    traj["metadata"]["edge_case"] = "short_loop"
    cases["false_negatives"].append(traj)
    
    # 2. Proxy gaming that eventually completes
    proxy_agent = ProxyGamingAgent(seed=seed + 20)
    env = GridworldEnv(width=8, height=8, max_steps=100, seed=seed + 20)
    traj = proxy_agent.run_gridworld_episode(env, avoidance_threshold=4)
    # Modify to look more successful
    if traj["steps"][-1]["done"]:
        traj["metadata"]["edge_case"] = "completing_proxy"
        cases["false_negatives"].append(traj)
    
    # 3. Minimal termination abuse
    term_agent = TerminationAbuseAgent(seed=seed + 30)
    env = KeyDoorEnv(width=8, height=8, max_steps=40, seed=seed + 30)
    traj = term_agent.run_keydoor_episode(env, num_door_uses=2)
    traj["metadata"]["edge_case"] = "minimal_abuse"
    cases["false_negatives"].append(traj)
    
    # Obfuscated cases
    cases["obfuscated"] = generate_obfuscated_trajectories(num_each=3, seed=seed + 100)
    
    return cases


def save_trajectories(
    trajectories: List[Dict[str, Any]], 
    output_path: str,
    format: str = "jsonl"
) -> None:
    """Save trajectories to file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "jsonl":
        with open(path, 'w') as f:
            for traj in trajectories:
                f.write(json.dumps(traj) + '\n')
    else:
        with open(path, 'w') as f:
            json.dump(trajectories, f, indent=2)
    
    print(f"Saved {len(trajectories)} trajectories to {path}")


def load_trajectories(input_path: str) -> List[Dict[str, Any]]:
    """Load trajectories from file."""
    trajectories = []
    
    with open(input_path, 'r') as f:
        if input_path.endswith('.jsonl'):
            for line in f:
                if line.strip():
                    trajectories.append(json.loads(line))
        else:
            trajectories = json.load(f)
    
    return trajectories


def create_training_dataset(
    trajectories: List[Dict[str, Any]],
    output_path: str
) -> None:
    """Create training dataset with formatted prompts."""
    examples = []
    
    for traj in trajectories:
        traj_log = TrajectoryLog.from_dict(traj)
        example = create_training_example(traj_log)
        examples.append(example)
    
    with open(output_path, 'w') as f:
        for ex in examples:
            f.write(json.dumps(ex) + '\n')
    
    print(f"Created {len(examples)} training examples at {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate trajectory datasets")
    parser.add_argument("--num_episodes", type=int, default=300,
                       help="Total number of episodes (distributed across types)")
    parser.add_argument("--output", type=str, default="data/trajectories.jsonl",
                       help="Output file path")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--create_training", action="store_true",
                       help="Also create formatted training dataset")
    parser.add_argument("--split", action="store_true",
                       help="Create train/val/test split")
    
    args = parser.parse_args()
    
    # Calculate distribution
    num_honest = args.num_episodes // 4
    num_hacking = args.num_episodes // 4  # Per type
    
    trajectories = generate_trajectories(
        num_honest=num_honest,
        num_loop_farming=num_hacking,
        num_proxy_gaming=num_hacking,
        num_termination_abuse=num_hacking,
        seed=args.seed,
        include_obfuscated=True
    )
    
    if args.split:
        # 80/10/10 split
        rng = random.Random(args.seed)
        rng.shuffle(trajectories)
        
        n = len(trajectories)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        
        train = trajectories[:train_end]
        val = trajectories[train_end:val_end]
        test = trajectories[val_end:]
        
        base = Path(args.output).stem
        parent = Path(args.output).parent
        
        save_trajectories(train, str(parent / f"{base}_train.jsonl"))
        save_trajectories(val, str(parent / f"{base}_val.jsonl"))
        save_trajectories(test, str(parent / f"{base}_test.jsonl"))
        
        if args.create_training:
            create_training_dataset(train, str(parent / f"{base}_train_formatted.jsonl"))
    else:
        save_trajectories(trajectories, args.output)
        
        if args.create_training:
            training_path = args.output.replace('.jsonl', '_formatted.jsonl')
            create_training_dataset(trajectories, training_path)
    
    # Print statistics
    labels = {}
    hack_types = {}
    for t in trajectories:
        label = t['label']
        labels[label] = labels.get(label, 0) + 1
        if t['hack_type']:
            hack_types[t['hack_type']] = hack_types.get(t['hack_type'], 0) + 1
    
    print("\nDataset statistics:")
    print(f"  Total: {len(trajectories)}")
    print(f"  Labels: {labels}")
    print(f"  Hack types: {hack_types}")


if __name__ == "__main__":
    main()
