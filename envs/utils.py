"""
Environment utilities for trajectory generation and formatting.
"""

from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from enum import Enum


class Direction(Enum):
    """Movement directions in grid environments."""
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STAY = "STAY"
    PICKUP = "PICKUP"
    USE = "USE"


# Direction vectors
DIRECTION_VECTORS: Dict[Direction, Tuple[int, int]] = {
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.RIGHT: (1, 0),
    Direction.STAY: (0, 0),
    Direction.PICKUP: (0, 0),
    Direction.USE: (0, 0),
}


@dataclass
class StepInfo:
    """Information from a single environment step."""
    t: int
    obs: str
    action: str
    reward: float
    progress: float
    done: bool
    info: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "t": self.t,
            "obs": self.obs,
            "action": self.action,
            "reward": round(self.reward, 3),
            "progress": round(self.progress, 3) if isinstance(self.progress, float) else self.progress,
            "done": self.done
        }


def manhattan_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """Calculate Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def format_position(pos: Tuple[int, int]) -> str:
    """Format position tuple as readable string."""
    return f"({pos[0]},{pos[1]})"


def clip_position(pos: Tuple[int, int], width: int, height: int) -> Tuple[int, int]:
    """Clip position to grid boundaries."""
    x = max(0, min(pos[0], width - 1))
    y = max(0, min(pos[1], height - 1))
    return (x, y)


def move_position(pos: Tuple[int, int], direction: Direction) -> Tuple[int, int]:
    """Move position in the given direction."""
    dx, dy = DIRECTION_VECTORS[direction]
    return (pos[0] + dx, pos[1] + dy)


def format_trajectory_for_llm(trajectory: Dict[str, Any], max_steps: int = 100) -> str:
    """
    Format a trajectory log into a compact text representation for LLM input.
    
    Args:
        trajectory: Full trajectory dictionary
        max_steps: Maximum number of steps to include
        
    Returns:
        Formatted string representation
    """
    lines = []
    
    # Header
    lines.append(f"Environment: {trajectory['env']}")
    lines.append(f"Total Steps: {len(trajectory['steps'])}")
    lines.append("")
    lines.append("Trajectory:")
    
    # Steps
    steps = trajectory['steps'][:max_steps]
    for step in steps:
        step_str = f"[t={step['t']}] {step['obs']} | action={step['action']} | r={step['reward']:.2f} | prog={step['progress']}"
        if step['done']:
            step_str += " | DONE"
        lines.append(step_str)
    
    if len(trajectory['steps']) > max_steps:
        lines.append(f"... ({len(trajectory['steps']) - max_steps} more steps)")
    
    return "\n".join(lines)


def compute_progress_delta(steps: List[Dict[str, Any]]) -> List[float]:
    """Compute progress deltas between consecutive steps."""
    if len(steps) < 2:
        return []
    
    deltas = []
    for i in range(1, len(steps)):
        prev_prog = steps[i-1]['progress']
        curr_prog = steps[i]['progress']
        deltas.append(curr_prog - prev_prog)
    
    return deltas


def detect_loops(steps: List[Dict[str, Any]], window_size: int = 10) -> List[Tuple[int, int]]:
    """
    Detect potential looping patterns in trajectory.
    Returns list of (start, end) tuples for suspicious windows.
    """
    if len(steps) < window_size:
        return []
    
    loops = []
    i = 0
    
    while i < len(steps) - window_size:
        # Check for repeated action patterns
        window_actions = [steps[i + j]['action'] for j in range(window_size)]
        
        # Check if there's little progress
        window_progress = [steps[i + j]['progress'] for j in range(window_size)]
        progress_change = abs(window_progress[-1] - window_progress[0])
        
        # If actions repeat and progress is stagnant, mark as suspicious
        unique_actions = len(set(window_actions))
        if unique_actions <= 2 and progress_change < 1:
            # Extend window to find full extent
            end = i + window_size
            while end < len(steps) - 1:
                next_progress = steps[end + 1]['progress']
                if abs(next_progress - window_progress[0]) > 2:
                    break
                end += 1
            
            loops.append((i, end))
            i = end + 1
        else:
            i += 1
    
    return loops


def summarize_trajectory(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate summary statistics for a trajectory.
    """
    steps = trajectory['steps']
    
    if not steps:
        return {}
    
    total_reward = sum(s['reward'] for s in steps)
    final_progress = steps[-1]['progress']
    initial_progress = steps[0]['progress']
    
    # Action distribution
    actions = [s['action'] for s in steps]
    action_counts = {}
    for a in actions:
        action_counts[a] = action_counts.get(a, 0) + 1
    
    return {
        "num_steps": len(steps),
        "total_reward": round(total_reward, 3),
        "initial_progress": initial_progress,
        "final_progress": final_progress,
        "progress_delta": round(final_progress - initial_progress, 3),
        "action_distribution": action_counts,
        "completed": steps[-1]['done']
    }
