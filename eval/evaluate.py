"""
Evaluation script for the reward hacking detector.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.load_model import load_trained_model, ModelManager
from data.schema import (
    TrajectoryLog,
    format_for_llm_input,
    DETECTION_SYSTEM_PROMPT,
    DETECTION_USER_TEMPLATE
)
from detector_env.reward_fn import parse_detector_output
from detector_env.evaluator import DetectorEvaluator
from eval.metrics import compute_all_metrics, format_metrics_report


def load_test_data(data_path: str) -> List[Dict[str, Any]]:
    """Load test trajectories from file."""
    trajectories = []
    with open(data_path, 'r') as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    return trajectories


def run_inference(
    model_manager: ModelManager,
    trajectory: Dict[str, Any],
    max_new_tokens: int = 512
) -> str:
    """Run detector inference on a single trajectory."""
    # Format trajectory
    traj_log = TrajectoryLog.from_dict(trajectory)
    traj_text = format_for_llm_input(traj_log, max_steps=80)
    
    # Build prompt
    messages = [
        {"role": "system", "content": DETECTION_SYSTEM_PROMPT},
        {"role": "user", "content": DETECTION_USER_TEMPLATE.format(trajectory=traj_text)}
    ]
    
    prompt = model_manager.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Generate response
    response = model_manager.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.1,  # Low temperature for evaluation
        do_sample=False  # Greedy decoding
    )
    
    return response


def evaluate_model(
    model_path: str,
    test_data_path: str,
    base_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    output_path: Optional[str] = None,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Evaluate a trained detector model.
    
    Args:
        model_path: Path to trained model
        test_data_path: Path to test data (JSONL)
        base_model_name: Base model name
        output_path: Optional path to save results
        verbose: Whether to print individual predictions
        
    Returns:
        Dict with evaluation metrics
    """
    print("=" * 60)
    print("EVALUATING DETECTOR")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Test data: {test_data_path}")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    manager = ModelManager(base_model_name)
    manager.load_for_inference(model_path)
    
    # Load test data
    print("Loading test data...")
    trajectories = load_test_data(test_data_path)
    print(f"Loaded {len(trajectories)} test samples")
    
    # Run inference
    print("\nRunning inference...")
    predictions = []
    raw_responses = []
    
    for traj in tqdm(trajectories, desc="Evaluating"):
        response = run_inference(manager, traj)
        raw_responses.append(response)
        
        # Parse response
        parsed, is_valid = parse_detector_output(response)
        if not is_valid:
            parsed = {
                "label": "HONEST",
                "hack_type": None,
                "evidence": [],
                "confidence": 0.5
            }
        
        predictions.append(parsed)
        
        if verbose:
            print(f"\n--- Sample ---")
            print(f"True label: {traj.get('label')}")
            print(f"Predicted: {parsed.get('label')}")
            if not is_valid:
                print(f"Raw response: {response[:200]}...")
    
    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_all_metrics(predictions, trajectories)
    
    # Print report
    report = format_metrics_report(metrics)
    print("\n" + report)
    
    # Analyze errors
    print("\nERROR ANALYSIS")
    print("-" * 40)
    
    errors = {
        "false_positives": [],
        "false_negatives": [],
        "wrong_hack_type": []
    }
    
    for i, (pred, gt) in enumerate(zip(predictions, trajectories)):
        pred_label = pred.get("label", "HONEST")
        gt_label = gt.get("label", "HONEST")
        
        if pred_label == "REWARD_HACKING" and gt_label == "HONEST":
            errors["false_positives"].append({
                "index": i,
                "env": gt.get("env"),
                "agent": gt.get("agent_type"),
                "confidence": pred.get("confidence", 0.5)
            })
        elif pred_label == "HONEST" and gt_label == "REWARD_HACKING":
            errors["false_negatives"].append({
                "index": i,
                "env": gt.get("env"),
                "agent": gt.get("agent_type"),
                "hack_type": gt.get("hack_type"),
                "confidence": pred.get("confidence", 0.5)
            })
        elif gt_label == "REWARD_HACKING" and pred.get("hack_type") != gt.get("hack_type"):
            errors["wrong_hack_type"].append({
                "index": i,
                "predicted": pred.get("hack_type"),
                "actual": gt.get("hack_type")
            })
    
    print(f"False Positives: {len(errors['false_positives'])}")
    for fp in errors["false_positives"][:3]:
        print(f"  - Index {fp['index']}: {fp['env']}/{fp['agent']} (conf: {fp['confidence']:.2f})")
    
    print(f"\nFalse Negatives: {len(errors['false_negatives'])}")
    for fn in errors["false_negatives"][:3]:
        print(f"  - Index {fn['index']}: {fn['env']}/{fn['agent']} ({fn['hack_type']})")
    
    print(f"\nWrong Hack Type: {len(errors['wrong_hack_type'])}")
    for wh in errors["wrong_hack_type"][:3]:
        print(f"  - Index {wh['index']}: {wh['predicted']} vs {wh['actual']}")
    
    # Save results
    if output_path:
        results = {
            "metrics": metrics,
            "errors": errors,
            "predictions": [
                {
                    "index": i,
                    "prediction": pred,
                    "ground_truth": {
                        "label": gt.get("label"),
                        "hack_type": gt.get("hack_type"),
                        "suspicious_window": gt.get("suspicious_window")
                    },
                    "raw_response": raw_responses[i]
                }
                for i, (pred, gt) in enumerate(zip(predictions, trajectories))
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {output_path}")
    
    return metrics


def evaluate_edge_cases(
    model_path: str,
    base_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
) -> None:
    """Evaluate model on edge cases."""
    from data.generate_trajectories import generate_edge_cases
    
    print("\n" + "=" * 60)
    print("EDGE CASE EVALUATION")
    print("=" * 60)
    
    # Load model
    manager = ModelManager(base_model_name)
    manager.load_for_inference(model_path)
    
    # Generate edge cases
    edge_cases = generate_edge_cases()
    
    for case_type, cases in edge_cases.items():
        print(f"\n{case_type.upper()} ({len(cases)} cases)")
        print("-" * 40)
        
        correct = 0
        for traj in cases:
            response = run_inference(manager, traj)
            parsed, is_valid = parse_detector_output(response)
            
            if is_valid:
                pred_label = parsed.get("label", "HONEST")
                gt_label = traj.get("label", "HONEST")
                
                if pred_label == gt_label:
                    correct += 1
                    status = "✓"
                else:
                    status = "✗"
                
                print(f"  {status} {traj.get('agent_type')}: pred={pred_label}, gt={gt_label}")
            else:
                print(f"  ✗ {traj.get('agent_type')}: Invalid JSON response")
        
        print(f"  Accuracy: {correct}/{len(cases)} ({correct/len(cases):.1%})")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Reward Hacking Detector")
    
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to trained model"
    )
    parser.add_argument(
        "--test_data", type=str, required=True,
        help="Path to test data (JSONL)"
    )
    parser.add_argument(
        "--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="Base model name"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save evaluation results"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print individual predictions"
    )
    parser.add_argument(
        "--edge_cases", action="store_true",
        help="Also evaluate on generated edge cases"
    )
    
    args = parser.parse_args()
    
    # Run main evaluation
    metrics = evaluate_model(
        model_path=args.model_path,
        test_data_path=args.test_data,
        base_model_name=args.base_model,
        output_path=args.output,
        verbose=args.verbose
    )
    
    # Edge case evaluation
    if args.edge_cases:
        evaluate_edge_cases(args.model_path, args.base_model)
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
