"""
EDL-Mixture: Evidential Deep Learning with Mixture of Experts

A comprehensive PyTorch package for implementing EDL and MixtureEDL with
automatic architecture conversion, loss functions, and visualization tools.
"""

from .converters import EDLConverter, MixtureEDLConverter
from .losses import EDLLoss, MixtureEDLLoss
from .trainer import EDLTrainer
from .visualization import UncertaintyVisualizer
from .utils import compute_uncertainty, relu_evidence

__version__ = "0.1.0"

__all__ = [
    'EDLConverter',
    'MixtureEDLConverter',
    'EDLLoss',
    'MixtureEDLLoss',
    'EDLTrainer',
    'UncertaintyVisualizer',
    'compute_uncertainty',
    'relu_evidence'
]
