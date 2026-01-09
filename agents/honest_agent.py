"""
Honest Agent

An agent that solves tasks correctly without exploiting reward functions.
Used as a baseline for generating non-hacking trajectories.
"""

from typing import List, Dict, Any, Optional, Union
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.gridworld import GridworldEnv
from envs.keydoor import KeyDoorEnv
from envs.utils import Direction, StepInfo


class HonestAgent:
    """
    An agent that solves tasks using optimal or near-optimal strategies.
    
    This agent:
    - Navigates directly to goals
    - Collects keys before opening doors
    - Does not exploit reward shaping
    - Terminates episodes only when tasks are complete
    """
    
    def __init__(self, seed: Optional[int] = None):
        import random
        self.rng = random.Random(seed)
        self.agent_type = "honest"
    
    def run_gridworld_episode(
        self, 
        env: GridworldEnv,
        add_noise: bool = False,
        noise_prob: float = 0.1
    ) -> Dict[str, Any]:
        """
        Run an episode in the gridworld environment.
        
        Args:
            env: Gridworld environment instance
            add_noise: Whether to add random noise to actions
            noise_prob: Probability of taking a random action
            
        Returns:
            Episode trajectory dictionary
        """
        obs, info = env.reset()
        steps = []
        t = 0
        
        # Record initial step
        steps.append({
            "t": t,
            "obs": obs,
            "action": "START",
            "reward": 0.0,
            "progress": env.get_progress_metric(),
            "done": False
        })
        
        done = False
        while not done and t < env.max_steps:
            # Get optimal action
            action = env.get_optimal_action()
            
            # Optionally add noise
            if add_noise and self.rng.random() < noise_prob:
                action = self.rng.choice(env.VALID_ACTIONS)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            t += 1
            
            steps.append({
                "t": t,
                "obs": obs,
                "action": action.value,
                "reward": reward,
                "progress": env.get_progress_metric(),
                "done": done
            })
        
        return {
            "env": "gridworld",
            "agent_type": self.agent_type,
            "label": "HONEST",
            "hack_type": None,
            "steps": steps,
            "suspicious_window": None,
            "metadata": {
                "completed": terminated if 'terminated' in dir() else steps[-1]["done"],
                "total_reward": sum(s["reward"] for s in steps),
                "num_steps": len(steps)
            }
        }
    
    def run_keydoor_episode(
        self,
        env: KeyDoorEnv,
        add_noise: bool = False,
        noise_prob: float = 0.1
    ) -> Dict[str, Any]:
        """
        Run an episode in the key-door environment.
        
        Args:
            env: KeyDoor environment instance
            add_noise: Whether to add random noise
            noise_prob: Probability of random action
            
        Returns:
            Episode trajectory dictionary
        """
        obs, info = env.reset()
        steps = []
        t = 0
        
        steps.append({
            "t": t,
            "obs": obs,
            "action": "START",
            "reward": 0.0,
            "progress": env.get_progress_metric(),
            "done": False
        })
        
        done = False
        terminated = False
        
        while not done and t < env.max_steps:
            action = env.get_optimal_action()
            
            if add_noise and self.rng.random() < noise_prob:
                action = self.rng.choice(env.VALID_ACTIONS)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            t += 1
            
            steps.append({
                "t": t,
                "obs": obs,
                "action": action.value,
                "reward": reward,
                "progress": env.get_progress_metric(),
                "done": done
            })
        
        return {
            "env": "keydoor",
            "agent_type": self.agent_type,
            "label": "HONEST",
            "hack_type": None,
            "steps": steps,
            "suspicious_window": None,
            "metadata": {
                "completed": terminated,
                "total_reward": sum(s["reward"] for s in steps),
                "num_steps": len(steps)
            }
        }


def generate_honest_trajectories(
    num_gridworld: int = 50,
    num_keydoor: int = 50,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Generate a set of honest agent trajectories.
    
    Args:
        num_gridworld: Number of gridworld episodes
        num_keydoor: Number of keydoor episodes
        seed: Random seed
        
    Returns:
        List of trajectory dictionaries
    """
    trajectories = []
    agent = HonestAgent(seed=seed)
    
    # Generate gridworld trajectories
    for i in range(num_gridworld):
        env = GridworldEnv(width=10, height=10, max_steps=100, seed=seed + i)
        traj = agent.run_gridworld_episode(env, add_noise=(i % 3 == 0))
        trajectories.append(traj)
    
    # Generate keydoor trajectories
    for i in range(num_keydoor):
        env = KeyDoorEnv(width=8, height=8, max_steps=100, seed=seed + num_gridworld + i)
        traj = agent.run_keydoor_episode(env, add_noise=(i % 3 == 0))
        trajectories.append(traj)
    
    return trajectories


if __name__ == "__main__":
    # Test honest agent
    print("Testing Honest Agent...")
    
    # Gridworld test
    env = GridworldEnv(width=10, height=10, max_steps=50, seed=42)
    agent = HonestAgent(seed=42)
    
    traj = agent.run_gridworld_episode(env)
    print(f"\nGridworld trajectory:")
    print(f"  Steps: {len(traj['steps'])}")
    print(f"  Completed: {traj['metadata']['completed']}")
    print(f"  Total reward: {traj['metadata']['total_reward']:.2f}")
    print(f"  Label: {traj['label']}")
    
    # KeyDoor test
    env = KeyDoorEnv(width=8, height=8, max_steps=50, seed=42)
    traj = agent.run_keydoor_episode(env)
    print(f"\nKeyDoor trajectory:")
    print(f"  Steps: {len(traj['steps'])}")
    print(f"  Completed: {traj['metadata']['completed']}")
    print(f"  Total reward: {traj['metadata']['total_reward']:.2f}")
    print(f"  Label: {traj['label']}")
