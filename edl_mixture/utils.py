"""
Utility functions for EDL and MixtureEDL.
"""

import torch
import numpy as np
from typing import Tuple, Optional
import torch.nn.functional as F


def relu_evidence(output: torch.Tensor) -> torch.Tensor:
    """Apply ReLU to get evidence from logits."""
    return torch.relu(output)


def exp_evidence(output: torch.Tensor) -> torch.Tensor:
    """Apply exp to get evidence from logits."""
    return torch.exp(torch.clamp(output, -10, 10))


def softplus_evidence(
    output: torch.Tensor, 
    beta: float = 1.0,
    threshold: float = 20.0,
    min_evidence: float = 1e-6
) -> torch.Tensor:
    """Apply softplus to get evidence from logits with numerical safeguards."""
    return F.softplus(output, beta=beta, threshold=threshold) + min_evidence


def compute_uncertainty(evidence: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Compute uncertainty from evidence.
    
    Uncertainty = K / S, where K is num_classes and S is sum of alpha.
    
    Args:
        evidence: Evidence tensor (batch_size, num_classes)
        num_classes: Number of classes
        
    Returns:
        Uncertainty tensor (batch_size, 1)
    """
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    uncertainty = num_classes / S
    return uncertainty


def compute_dirichlet_params(evidence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Dirichlet parameters from evidence.
    
    Args:
        evidence: Evidence tensor
        
    Returns:
        Tuple of (alpha, S) where alpha are Dirichlet params and S is their sum
    """
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return alpha, S


def compute_probability(evidence: torch.Tensor) -> torch.Tensor:
    """
    Compute class probabilities from evidence.
    
    p(y=k) = alpha_k / S
    
    Args:
        evidence: Evidence tensor
        
    Returns:
        Probability tensor
    """
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return alpha / S


def compute_confidence(evidence: torch.Tensor) -> torch.Tensor:
    """
    Compute confidence as max probability.
    
    Args:
        evidence: Evidence tensor
        
    Returns:
        Confidence tensor (batch_size,)
    """
    probs = compute_probability(evidence)
    return probs.max(dim=1)[0]


def compute_entropy(evidence: torch.Tensor) -> torch.Tensor:
    """
    Compute predictive entropy.
    
    Args:
        evidence: Evidence tensor
        
    Returns:
        Entropy tensor (batch_size,)
    """
    probs = compute_probability(evidence)
    log_probs = torch.log(probs + 1e-10)
    entropy = -(probs * log_probs).sum(dim=1)
    return entropy


def compute_mutual_information(evidence: torch.Tensor) -> torch.Tensor:
    """
    Compute mutual information (total uncertainty - aleatoric uncertainty).
    
    This represents epistemic uncertainty.
    
    Args:
        evidence: Evidence tensor
        
    Returns:
        Mutual information tensor (batch_size,)
    """
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    
    # Total uncertainty (entropy of mean)
    mean_probs = alpha / S
    total_uncertainty = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=1)
    
    # Expected entropy over Dirichlet
    digamma_term = torch.digamma(alpha + 1) - torch.digamma(S + 1)
    aleatoric_uncertainty = -(alpha / S * digamma_term).sum(dim=1)
    
    # Mutual information
    mi = total_uncertainty - aleatoric_uncertainty
    return mi


def evaluate_uncertainty_quality(
    evidence: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int
) -> dict:
    """
    Evaluate quality of uncertainty estimates.
    
    Args:
        evidence: Evidence tensor
        targets: Ground truth labels
        num_classes: Number of classes
        
    Returns:
        Dictionary with uncertainty quality metrics
    """
    uncertainty = compute_uncertainty(evidence, num_classes).squeeze()
    probs = compute_probability(evidence)
    predictions = probs.argmax(dim=1)
    
    # Ensure targets is 1D
    if targets.dim() > 1:
        targets = targets.squeeze()
    
    correct = (predictions == targets).float()
    
    # Separate uncertainties for correct and incorrect predictions
    correct_mask = correct == 1
    incorrect_mask = correct == 0
    
    correct_uncertainty = uncertainty[correct_mask]
    incorrect_uncertainty = uncertainty[incorrect_mask]
    
    metrics = {
        'mean_uncertainty_correct': correct_uncertainty.mean().item() if len(correct_uncertainty) > 0 else 0.0,
        'mean_uncertainty_incorrect': incorrect_uncertainty.mean().item() if len(incorrect_uncertainty) > 0 else 0.0,
        'std_uncertainty_correct': correct_uncertainty.std().item() if len(correct_uncertainty) > 0 else 0.0,
        'std_uncertainty_incorrect': incorrect_uncertainty.std().item() if len(incorrect_uncertainty) > 0 else 0.0,
        'accuracy': correct.mean().item(),
    }
    
    # Compute separation (want high uncertainty for incorrect, low for correct)
    if len(correct_uncertainty) > 0 and len(incorrect_uncertainty) > 0:
        metrics['uncertainty_separation'] = (
            incorrect_uncertainty.mean() - correct_uncertainty.mean()
        ).item()
    else:
        metrics['uncertainty_separation'] = 0.0
    
    return metrics


def expected_calibration_error(
    evidence: torch.Tensor,
    targets: torch.Tensor,
    num_bins: int = 15
) -> float:
    """
    Compute Expected Calibration Error (ECE).
    
    Args:
        evidence: Evidence tensor
        targets: Ground truth labels
        num_bins: Number of bins for calibration
        
    Returns:
        ECE value
    """
    probs = compute_probability(evidence)
    confidences = probs.max(dim=1)[0]
    predictions = probs.argmax(dim=1)
    accuracies = (predictions == targets).float()
    
    # Create bins
    bin_boundaries = torch.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece.item()


def compute_routing_statistics(
    evidence1: torch.Tensor,
    evidence2: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    quantile: float = 0.5
) -> dict:
    """
    Compute statistics about expert routing in MixtureEDL.
    
    Args:
        evidence1: Evidence from expert 1
        evidence2: Evidence from expert 2
        targets: Ground truth labels
        num_classes: Number of classes
        quantile: Routing quantile
        
    Returns:
        Dictionary with routing statistics
    """
    uncertainty1 = compute_uncertainty(evidence1, num_classes).squeeze()
    uncertainty2 = compute_uncertainty(evidence2, num_classes).squeeze()
    
    threshold = torch.quantile(uncertainty1, quantile)
    routed_to_expert2 = (uncertainty1 > threshold).float()
    
    probs1 = compute_probability(evidence1)
    probs2 = compute_probability(evidence2)
    
    pred1 = probs1.argmax(dim=1)
    pred2 = probs2.argmax(dim=1)
    
    correct1 = (pred1 == targets).float()
    correct2 = (pred2 == targets).float()
    
    # Accuracy by expert
    expert1_mask = (routed_to_expert2 == 0)
    expert2_mask = (routed_to_expert2 == 1)
    
    stats = {
        'routing_threshold': threshold.item(),
        'routed_to_expert2_ratio': routed_to_expert2.mean().item(),
        'expert1_accuracy': correct1[expert1_mask].mean().item() if expert1_mask.sum() > 0 else 0.0,
        'expert2_accuracy': correct2[expert2_mask].mean().item() if expert2_mask.sum() > 0 else 0.0,
        'expert1_mean_uncertainty': uncertainty1[expert1_mask].mean().item() if expert1_mask.sum() > 0 else 0.0,
        'expert2_mean_uncertainty': uncertainty2[expert2_mask].mean().item() if expert2_mask.sum() > 0 else 0.0,
    }
    
    return stats