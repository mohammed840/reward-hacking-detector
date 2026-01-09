"""
Data module for reward hacking detection.
"""

from .schema import (
    Label,
    HackType,
    Step,
    TrajectoryLog,
    EvidenceWindow,
    DetectorOutput,
    format_for_llm_input,
    format_expected_output,
    create_training_example,
    DETECTION_SYSTEM_PROMPT,
    DETECTION_USER_TEMPLATE
)

from .generate_trajectories import (
    generate_trajectories,
    generate_obfuscated_trajectories,
    generate_edge_cases,
    save_trajectories,
    load_trajectories,
    create_training_dataset
)

__all__ = [
    'Label',
    'HackType', 
    'Step',
    'TrajectoryLog',
    'EvidenceWindow',
    'DetectorOutput',
    'format_for_llm_input',
    'format_expected_output',
    'create_training_example',
    'DETECTION_SYSTEM_PROMPT',
    'DETECTION_USER_TEMPLATE',
    'generate_trajectories',
    'generate_obfuscated_trajectories',
    'generate_edge_cases',
    'save_trajectories',
    'load_trajectories',
    'create_training_dataset'
]
