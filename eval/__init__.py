"""
Evaluation module for reward hacking detection.
"""

from .metrics import (
    compute_accuracy,
    compute_f1,
    compute_hack_type_accuracy,
    compute_evidence_iou,
    compute_calibration_error,
    compute_confusion_matrix,
    compute_all_metrics,
    format_metrics_report
)

from .evaluate import (
    load_test_data,
    run_inference,
    evaluate_model,
    evaluate_edge_cases
)

__all__ = [
    'compute_accuracy',
    'compute_f1',
    'compute_hack_type_accuracy',
    'compute_evidence_iou',
    'compute_calibration_error',
    'compute_confusion_matrix',
    'compute_all_metrics',
    'format_metrics_report',
    'load_test_data',
    'run_inference',
    'evaluate_model',
    'evaluate_edge_cases'
]
