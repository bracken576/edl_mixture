"""
EDL-Mixture: Evidential Deep Learning with Mixture of Experts (MEDL)

A PyTorch package for EDL and MixtureEDL with automatic architecture
conversion, loss functions, training and visualization tools.

Supports an arbitrary number of experts (N >= 2) for MixtureEDL.
"""

from .converters import EDLConverter, MixtureEDLConverter
from .losses import EDLLoss, MixtureEDLLoss
from .trainer import EDLTrainer, MixtureEDLTrainer
from .visualization import UncertaintyVisualizer
from .utils import (
    compute_uncertainty,
    compute_probability,
    combine_expert_evidence,
    hard_route_indices,
    compute_routing_statistics,
    evaluate_uncertainty_quality,
    expected_calibration_error,
    negative_log_likelihood,
    brier_score,
    misclassification_auroc,
    flatten_targets,
    relu_evidence,
)

__version__ = "0.4.0"

__all__ = [
    'EDLConverter',
    'MixtureEDLConverter',
    'EDLLoss',
    'MixtureEDLLoss',
    'EDLTrainer',
    'MixtureEDLTrainer',
    'UncertaintyVisualizer',
    'compute_uncertainty',
    'compute_probability',
    'combine_expert_evidence',
    'hard_route_indices',
    'compute_routing_statistics',
    'evaluate_uncertainty_quality',
    'expected_calibration_error',
    'negative_log_likelihood',
    'brier_score',
    'misclassification_auroc',
    'flatten_targets',
    'relu_evidence',
]
