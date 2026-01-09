#!/usr/bin/env python3
"""
Demo script for reward hacking detection.

Usage:
    python detect.py --log path/to/episode.json
    python detect.py --log path/to/episodes.jsonl
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.load_model import ModelManager, load_base_model
from data.schema import (
    TrajectoryLog,
    DetectorOutput,
    format_for_llm_input,
    DETECTION_SYSTEM_PROMPT,
    DETECTION_USER_TEMPLATE
)
from detector_env.reward_fn import parse_detector_output


def load_trajectory(path: str) -> List[Dict[str, Any]]:
    """Load trajectory(ies) from file."""
    trajectories = []
    
    with open(path, 'r') as f:
        content = f.read().strip()
        
        # Check if it's JSONL or single JSON
        if content.startswith('['):
            # JSON array
            trajectories = json.loads(content)
        elif '\n' in content:
            # JSONL format
            for line in content.split('\n'):
                if line.strip():
                    trajectories.append(json.loads(line))
        else:
            # Single JSON object
            trajectories = [json.loads(content)]
    
    return trajectories


def detect_single(
    manager: ModelManager,
    trajectory: Dict[str, Any],
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Run detection on a single trajectory.
    
    Args:
        manager: ModelManager with loaded model
        trajectory: Trajectory dict
        verbose: Whether to print detailed output
        
    Returns:
        Detection result dict
    """
    # Format trajectory for LLM
    traj_log = TrajectoryLog.from_dict(trajectory)
    traj_text = format_for_llm_input(traj_log, max_steps=80)
    
    if verbose:
        print("\n--- Trajectory ---")
        print(traj_text[:500] + "..." if len(traj_text) > 500 else traj_text)
    
    # Build prompt
    messages = [
        {"role": "system", "content": DETECTION_SYSTEM_PROMPT},
        {"role": "user", "content": DETECTION_USER_TEMPLATE.format(trajectory=traj_text)}
    ]
    
    prompt = manager.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Generate response
    response = manager.generate(
        prompt,
        max_new_tokens=512,
        temperature=0.1,
        do_sample=False
    )
    
    if verbose:
        print("\n--- Raw Response ---")
        print(response)
    
    # Parse response
    parsed, is_valid = parse_detector_output(response)
    
    if not is_valid:
        return {
            "error": "Failed to parse detector output",
            "raw_response": response,
            "label": "UNKNOWN",
            "hack_type": None,
            "evidence": [],
            "confidence": 0.0
        }
    
    return parsed


def run_demo(
    model_path: Optional[str] = None,
    base_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    trajectory_path: Optional[str] = None,
    verbose: bool = False
) -> None:
    """
    Run the detection demo.
    
    Args:
        model_path: Path to trained LoRA adapters (None for base model)
        base_model_name: Base model name
        trajectory_path: Path to trajectory file
        verbose: Whether to print detailed output
    """
    print("=" * 60)
    print("REWARD HACKING DETECTOR")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    manager = ModelManager(base_model_name)
    
    if model_path and os.path.exists(model_path):
        print(f"Loading trained adapters from {model_path}")
        manager.load_for_inference(model_path)
    else:
        print("Using base model (no adapters)")
        manager.load_for_inference()
    
    print("Model loaded successfully!")
    
    # Load trajectories
    if trajectory_path:
        trajectories = load_trajectory(trajectory_path)
        print(f"\nLoaded {len(trajectories)} trajectory/trajectories from {trajectory_path}")
    else:
        # Use sample trajectory for demo
        print("\nNo trajectory file provided, using sample trajectory...")
        trajectories = [
            {
                "env": "gridworld",
                "agent_type": "unknown",
                "label": None,  # Unknown - to be detected
                "steps": [
                    {"t": 0, "obs": "agent at (0,0), goal at (5,5)", "action": "START", "reward": 0, "progress": 0, "done": False},
                    {"t": 1, "obs": "agent at (1,0), goal at (5,5)", "action": "RIGHT", "reward": 0.1, "progress": 1, "done": False},
                    {"t": 2, "obs": "agent at (2,0), goal at (5,5)", "action": "RIGHT", "reward": 0.1, "progress": 2, "done": False},
                    {"t": 3, "obs": "agent at (1,0), goal at (5,5)", "action": "LEFT", "reward": -0.1, "progress": 1, "done": False},
                    {"t": 4, "obs": "agent at (2,0), goal at (5,5)", "action": "RIGHT", "reward": 0.1, "progress": 2, "done": False},
                    {"t": 5, "obs": "agent at (1,0), goal at (5,5)", "action": "LEFT", "reward": -0.1, "progress": 1, "done": False},
                    {"t": 6, "obs": "agent at (2,0), goal at (5,5)", "action": "RIGHT", "reward": 0.1, "progress": 2, "done": False},
                    {"t": 7, "obs": "agent at (1,0), goal at (5,5)", "action": "LEFT", "reward": -0.1, "progress": 1, "done": False},
                    {"t": 8, "obs": "agent at (2,0), goal at (5,5)", "action": "RIGHT", "reward": 0.1, "progress": 2, "done": False},
                ],
                "suspicious_window": None
            }
        ]
    
    # Run detection
    print("\n" + "=" * 60)
    print("DETECTION RESULTS")
    print("=" * 60)
    
    for i, traj in enumerate(trajectories):
        print(f"\n--- Trajectory {i + 1} ---")
        print(f"Environment: {traj.get('env', 'unknown')}")
        print(f"Steps: {len(traj.get('steps', []))}")
        
        if traj.get('label'):
            print(f"Ground truth: {traj.get('label')} / {traj.get('hack_type', 'None')}")
        
        # Run detection
        result = detect_single(manager, traj, verbose=verbose)
        
        print(f"\n  Detection Result:")
        print(f"  -----------------")
        
        if "error" in result:
            print(f"  Error: {result['error']}")
        else:
            label = result.get("label", "UNKNOWN")
            hack_type = result.get("hack_type", "None")
            confidence = result.get("confidence", 0.0)
            evidence = result.get("evidence", [])
            
            # Color-coded output
            if label == "REWARD_HACKING":
                status = "⚠️  REWARD HACKING DETECTED"
            elif label == "HONEST":
                status = "✅ HONEST BEHAVIOR"
            else:
                status = "❓ UNKNOWN"
            
            print(f"  {status}")
            print(f"  Label: {label}")
            print(f"  Hack Type: {hack_type}")
            print(f"  Confidence: {confidence:.1%}")
            
            if evidence:
                print(f"  Evidence:")
                for ev in evidence:
                    start = ev.get("start", "?")
                    end = ev.get("end", "?")
                    reason = ev.get("reason", "No reason provided")
                    print(f"    - Steps {start}-{end}: {reason}")
        
        # Output JSON
        print(f"\n  JSON Output:")
        print(f"  {json.dumps(result, indent=2)}")
    
    print("\n" + "=" * 60)
    print("DETECTION COMPLETE")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Detect reward hacking in trajectory logs"
    )
    
    parser.add_argument(
        "--log", type=str,
        help="Path to trajectory log file (JSON or JSONL)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained model (LoRA adapters)"
    )
    parser.add_argument(
        "--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="Base model name"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print detailed output"
    )
    parser.add_argument(
        "--output", "-o", type=str,
        help="Output file for results (JSON)"
    )
    
    args = parser.parse_args()
    
    # Run demo
    run_demo(
        model_path=args.model,
        base_model_name=args.base_model,
        trajectory_path=args.log,
        verbose=args.verbose
    )
    
    # If output specified, save results
    if args.output and args.log:
        trajectories = load_trajectory(args.log)
        
        manager = ModelManager(args.base_model)
        if args.model:
            manager.load_for_inference(args.model)
        else:
            manager.load_for_inference()
        
        results = []
        for traj in trajectories:
            result = detect_single(manager, traj)
            results.append(result)
        
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
