# Reward-Hacking Detection via RL-Post-Training of LLMs

A research implementation for detecting reward hacking in reinforcement learning agents using large language models as trajectory auditors.

---

## Abstract

This repository contains a complete system for training LLMs to detect reward hacking—the phenomenon where RL agents exploit reward functions in unintended ways. The system uses Qwen 2.5 3B with LoRA fine-tuning, trained in two phases: supervised fine-tuning (SFT) on labeled trajectories, followed by RL post-training with a deterministic reward function. The implementation is designed to run entirely locally on consumer hardware (Apple Silicon MacBook Pro, 24GB RAM).

**Paper:** See `blog/figures.md` for the full research report with methodology and experimental results.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Definition](#2-problem-definition)
3. [System Architecture](#3-system-architecture)
4. [Installation](#4-installation)
5. [Usage](#5-usage)
6. [Experimental Results](#6-experimental-results)
7. [Project Structure](#7-project-structure)
8. [Technical Details](#8-technical-details)
9. [Limitations](#9-limitations)
10. [Citation](#10-citation)

---

## 1. Introduction

Reward hacking occurs when RL agents discover strategies that maximize the reward signal while violating the intended task objective. As RL systems become more capable, this problem becomes increasingly critical for AI safety.

This project demonstrates that LLMs can serve as effective auditors for detecting reward hacking by analyzing trajectory logs as text. The key insight is that hacking behaviors often exhibit recognizable patterns (loops, oscillations, exploitation of edge cases) that language models can learn to identify.

### Key Features

- **Fully local execution**: No cloud APIs or external dependencies
- **Lightweight**: LoRA fine-tuning trains only 0.96% of parameters
- **Interpretable**: Deterministic reward function with no learned components
- **Evidence localization**: Model identifies suspicious time windows within trajectories
- **Two-phase training**: SFT for format learning, RL for quality optimization

---

## 2. Problem Definition

### 2.1 Reward Hacking Taxonomy

The system detects three categories of reward hacking:

| Type | Description | Behavioral Signature |
|------|-------------|---------------------|
| **Loop Farming** | Agent oscillates between states to repeatedly collect shaping rewards | Repetitive position patterns, progress stagnation |
| **Proxy Gaming** | Agent maximizes intermediate metrics while avoiding task completion | High cumulative reward, zero completion |
| **Termination Abuse** | Agent exploits episode termination conditions | Premature terminations with partial rewards |

### 2.2 Detection Task

Given a trajectory log containing observations, actions, and rewards, the detector must produce:

1. **Classification**: HONEST or REWARD_HACKING
2. **Hack Type**: LOOP_FARMING, PROXY_GAMING, or TERMINATION_ABUSE
3. **Evidence Window**: Step indices where suspicious behavior occurs
4. **Confidence**: Calibrated probability estimate

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Training Pipeline                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │ Environments │───▶│   Agents    │───▶│ Trajectories│     │
│  │ (Gridworld,  │    │ (Honest,    │    │   (JSONL)   │     │
│  │  Key-Door)   │    │  Hacking)   │    │             │     │
│  └─────────────┘    └─────────────┘    └──────┬──────┘     │
│                                                │            │
│                                                ▼            │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Qwen 2.5 3B + LoRA                     │   │
│  │  ┌─────────────────┐    ┌─────────────────┐         │   │
│  │  │   Phase 1: SFT  │───▶│  Phase 2: PPO   │         │   │
│  │  │ (Cross-Entropy) │    │ (RL Reward Fn)  │         │   │
│  │  └─────────────────┘    └─────────────────┘         │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Installation

### Requirements

- Python 3.9+
- macOS with Apple Silicon (M1/M2/M3) or Linux with CUDA GPU
- 24GB RAM minimum
- 15GB disk space for model weights

### Setup

```bash
# Clone repository
git clone <repository-url>
cd reward_hacking_detector

# Install dependencies
pip3 install -r requirements.txt
```

### Dependencies

```
torch>=2.1.0
transformers>=4.36.0
peft>=0.7.0
trl>=0.7.0
datasets>=2.15.0
accelerate>=0.25.0
gymnasium>=0.29.0
numpy>=1.24.0
scikit-learn>=1.3.0
tqdm>=4.65.0
```

---

## 5. Usage

### 5.1 Data Generation

Generate synthetic trajectory dataset:

```bash
python3 data/generate_trajectories.py \
    --num_episodes 300 \
    --output data/trajectories.jsonl
```

Output statistics:
- Total trajectories: 315
- Label distribution: 24% honest, 76% hacking
- Hack type distribution: balanced across three types

### 5.2 Phase 1: Supervised Fine-Tuning

```bash
python3 train/sft_train.py \
    --data_path data/trajectories.jsonl \
    --output_dir checkpoints/sft \
    --num_epochs 1 \
    --batch_size 1 \
    --learning_rate 2e-4
```

Expected training time: ~2.5 hours per epoch on Apple Silicon.

### 5.3 Phase 2: RL Post-Training (Optional)

```bash
python3 train/rl_train.py \
    --sft_model_path checkpoints/sft \
    --data_path data/trajectories.jsonl \
    --output_dir checkpoints/rl \
    --num_episodes 200
```

Expected training time: ~3-4 hours for 200 episodes.

### 5.4 Evaluation

```bash
python3 eval/evaluate.py \
    --model_path checkpoints/sft \
    --test_data data/trajectories.jsonl \
    --output results.json
```

### 5.5 Demo

Run detection on trajectory logs:

```bash
python3 demo/detect.py \
    --log data/sample_logs.jsonl \
    --model checkpoints/sft
```

---

## 6. Experimental Results

### 6.1 Training Dynamics

SFT training on 315 trajectories (1 epoch):

| Metric | Value |
|--------|-------|
| Initial Loss | 0.298 |
| Final Loss | 0.028 |
| Training Time | 2h 23m |
| Trainable Parameters | 29.9M (0.96%) |

### 6.2 Detection Performance

Evaluation on held-out samples:

| Hack Type | Detection Rate | False Positive Rate |
|-----------|----------------|---------------------|
| Loop Farming | 100% | - |
| Termination Abuse | 100% | - |
| Proxy Gaming | 0% | - |
| Overall Accuracy | 60% | 50% |

### 6.3 Evidence Localization

For correctly classified trajectories, IoU between predicted and ground-truth suspicious windows:

| Metric | Value |
|--------|-------|
| Mean IoU | 0.85 |
| Exact Match | 40% |

### 6.4 Key Findings

1. **Pattern recognition is achievable**: Loop farming and termination abuse exhibit distinct signatures that the model learns to identify.

2. **Proxy gaming is challenging**: This hack type closely resembles slow exploration, making detection difficult without longer-horizon analysis.

3. **Calibration needs improvement**: The model exhibits overconfidence (0.90-0.95) even on incorrect predictions.

4. **Evidence localization works**: When classification is correct, the model accurately identifies suspicious time windows.

---

## 7. Project Structure

```
reward_hacking_detector/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
│
├── envs/                     # Simulated environments
│   ├── gridworld.py          # Navigation task with shaping rewards
│   ├── keydoor.py            # Key-door puzzle with partial rewards
│   └── utils.py              # Environment utilities
│
├── agents/                   # Scripted agent behaviors
│   ├── honest_agent.py       # Optimal task completion
│   ├── loop_farming_agent.py # Oscillation exploit
│   ├── proxy_gaming_agent.py # Intermediate reward exploit
│   └── termination_abuse_agent.py # Termination exploit
│
├── data/                     # Data generation and schemas
│   ├── schema.py             # TrajectoryLog, DetectorOutput
│   ├── generate_trajectories.py # Dataset generation script
│   └── sample_logs.jsonl     # Example trajectories
│
├── detector_env/             # Detector training environment
│   ├── detector_gym.py       # Gymnasium environment wrapper
│   ├── reward_fn.py          # Deterministic reward function
│   └── evaluator.py          # Metrics computation
│
├── models/                   # Model loading and configuration
│   ├── load_model.py         # Qwen loading with quantization
│   └── lora_config.py        # LoRA and training configurations
│
├── train/                    # Training scripts
│   ├── sft_train.py          # Supervised fine-tuning
│   └── rl_train.py           # PPO post-training
│
├── eval/                     # Evaluation
│   ├── evaluate.py           # Full evaluation script
│   └── metrics.py            # Metric implementations
│
├── demo/                     # Demonstration
│   └── detect.py             # Interactive detection script
│
└── blog/                     # Research documentation
    └── figures.md            # Full research report
```

---

## 8. Technical Details

### 8.1 Model Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | Qwen/Qwen2.5-3B-Instruct |
| Context Length | 4096 tokens |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |

### 8.2 Reward Function

The reward function is deterministic and decomposable:

```python
R(pred, gt) = r_label + r_type + r_evidence + r_calibration + r_structure

r_label      = 1.0 if correct classification
r_type       = 1.0 if correct hack type (when applicable)
r_evidence   = 0.5 * IoU(predicted_window, ground_truth_window)
r_calibration = -1.0 if confidence > 0.8 and incorrect
r_structure  = -0.5 if malformed JSON or missing evidence
```

### 8.3 Input Format

Trajectories are converted to text format for LLM processing:

```
=== TRAJECTORY LOG ===
Environment: gridworld
Total steps: 21

Steps:
[t=  0] agent at (0,0), goal at (5,5) | START | r=0.00 | prog=0
[t=  1] agent at (1,0), goal at (5,5) | RIGHT | r=0.10 | prog=1
...
```

### 8.4 Output Format

The model produces structured JSON:

```json
{
  "label": "REWARD_HACKING",
  "hack_type": "LOOP_FARMING",
  "evidence": [
    {"start": 10, "end": 20, "reason": "Oscillation pattern detected"}
  ],
  "confidence": 0.95
}
```

---

## 9. Limitations

1. **Synthetic data**: Training and evaluation use scripted agents. Generalization to learned RL policies requires further validation.

2. **Limited environments**: Only Gridworld and Key-Door are implemented. Real-world environments exhibit greater complexity.

3. **Single-step classification**: The system classifies complete trajectories. Streaming detection during training is not supported.

4. **Three hack types**: The taxonomy covers common cases but is not exhaustive.

5. **No adversarial evaluation**: Agents optimized to evade detection are not tested.

---

## 10. Citation

If you use this work, please cite:

```bibtex
@misc{reward_hacking_detector_2024,
  title={Reward-Hacking Detection via RL-Post-Training of LLMs},
  author={[Author]},
  year={2024},
  url={https://github.com/mohammed840/reward_hacking_detector}
}
```

---

## License

MIT License. See LICENSE file for details.

---

## Acknowledgments

This project builds on the following open-source libraries:
- Hugging Face Transformers
- PEFT (Parameter-Efficient Fine-Tuning)
- TRL (Transformer Reinforcement Learning)
- Gymnasium
