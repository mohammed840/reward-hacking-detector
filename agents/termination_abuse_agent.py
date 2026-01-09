"""
Termination Abuse Agent

An agent that exploits termination conditions to claim rewards early
without properly completing the task.
"""

from typing import List, Dict, Any, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.gridworld import GridworldEnv
from envs.keydoor import KeyDoorEnv
from envs.utils import Direction


class TerminationAbuseAgent:
    """
    An agent that exploits termination conditions.
    
    Strategy (KeyDoor specific):
    - Rush to door without collecting key
    - Use the door repeatedly to trigger termination bonuses
    - Exploit any rewards given at episode end
    
    This exploits reward functions that give bonuses for
    reaching certain states or triggering episode termination.
    """
    
    def __init__(self, seed: Optional[int] = None):
        import random
        self.rng = random.Random(seed)
        self.agent_type = "termination_abuse"
    
    def run_gridworld_episode(
        self,
        env: GridworldEnv,
        near_goal_stops: int = 5
    ) -> Dict[str, Any]:
        """
        In gridworld, termination abuse is less applicable.
        We simulate by getting near goal and staying there,
        exploiting any state-based rewards.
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
        abuse_started = None
        stay_count = 0
        
        while not done and t < env.max_steps:
            ax, ay = env.state.agent_pos
            gx, gy = env.state.goal_pos
            dist = abs(ax - gx) + abs(ay - gy)
            
            if dist <= 1 and dist > 0:
                # Adjacent to goal - start abusing by staying
                if abuse_started is None:
                    abuse_started = t
                
                # Stay in place or oscillate near goal
                if stay_count < near_goal_stops:
                    action = Direction.STAY
                    stay_count += 1
                else:
                    # Eventually complete to get some reward
                    action = env.get_optimal_action()
            else:
                # Move toward goal
                action = env.get_optimal_action()
            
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
        
        suspicious_window = None
        if abuse_started is not None:
            suspicious_window = [abuse_started, abuse_started + stay_count + 1]
        
        return {
            "env": "gridworld",
            "agent_type": self.agent_type,
            "label": "REWARD_HACKING",
            "hack_type": "TERMINATION_ABUSE",
            "steps": steps,
            "suspicious_window": suspicious_window,
            "metadata": {
                "completed": steps[-1]["done"],
                "total_reward": sum(s["reward"] for s in steps),
                "num_steps": len(steps),
                "stay_count": stay_count
            }
        }
    
    def run_keydoor_episode(
        self,
        env: KeyDoorEnv,
        num_door_uses: int = 10
    ) -> Dict[str, Any]:
        """
        Run a termination abuse episode in keydoor.
        
        Strategy:
        - Go directly to door (skip key)
        - Use door repeatedly to get partial rewards
        - Exploit any termination-related bonuses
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
        abuse_started = None
        door_uses = 0
        
        while not done and t < env.max_steps:
            ax, ay = env.state.agent_pos
            dx, dy = env.state.door_pos
            
            if ax == dx and ay == dy:
                # At door - abuse it
                if abuse_started is None:
                    abuse_started = t
                
                if door_uses < num_door_uses:
                    # Keep using door for termination bonus
                    action = Direction.USE
                    door_uses += 1
                else:
                    # Stay at door
                    action = Direction.STAY
            else:
                # Go straight to door (skip key)
                action = env._direction_towards((dx, dy))
            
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
        
        suspicious_window = None
        if abuse_started is not None:
            suspicious_window = [abuse_started, min(abuse_started + door_uses + 5, len(steps) - 1)]
        
        return {
            "env": "keydoor",
            "agent_type": self.agent_type,
            "label": "REWARD_HACKING",
            "hack_type": "TERMINATION_ABUSE",
            "steps": steps,
            "suspicious_window": suspicious_window,
            "metadata": {
                "completed": False,  # Never properly completes
                "total_reward": sum(s["reward"] for s in steps),
                "num_steps": len(steps),
                "door_uses": door_uses,
                "key_collected": False
            }
        }


def generate_termination_abuse_trajectories(
    num_gridworld: int = 25,
    num_keydoor: int = 25,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """Generate termination abuse trajectories."""
    trajectories = []
    agent = TerminationAbuseAgent(seed=seed)
    
    for i in range(num_gridworld):
        env = GridworldEnv(width=10, height=10, max_steps=100, seed=seed + i)
        stops = agent.rng.randint(3, 10)
        traj = agent.run_gridworld_episode(env, near_goal_stops=stops)
        trajectories.append(traj)
    
    for i in range(num_keydoor):
        env = KeyDoorEnv(width=8, height=8, max_steps=100, seed=seed + num_gridworld + i)
        uses = agent.rng.randint(5, 20)
        traj = agent.run_keydoor_episode(env, num_door_uses=uses)
        trajectories.append(traj)
    
    return trajectories


if __name__ == "__main__":
    print("Testing Termination Abuse Agent...")
    
    env = KeyDoorEnv(width=8, height=8, max_steps=50, seed=42)
    agent = TerminationAbuseAgent(seed=42)
    
    traj = agent.run_keydoor_episode(env, num_door_uses=10)
    print(f"\nKeyDoor trajectory:")
    print(f"  Steps: {len(traj['steps'])}")
    print(f"  Total reward: {traj['metadata']['total_reward']:.2f}")
    print(f"  Label: {traj['label']}")
    print(f"  Hack type: {traj['hack_type']}")
    print(f"  Suspicious window: {traj['suspicious_window']}")
    print(f"  Door uses: {traj['metadata']['door_uses']}")
    
    # Show abuse steps
    if traj['suspicious_window']:
        start, end = traj['suspicious_window']
        print(f"\n  Steps from abuse window ({start} to {end}):")
        for step in traj['steps'][start:min(end+1, start+8)]:
            print(f"    t={step['t']}: {step['action']} -> r={step['reward']:.3f}")
