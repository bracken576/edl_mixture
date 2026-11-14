"""
Utility functions for EDL and MixtureEDL.

Supports N-expert routing statistics.
"""

import torch
import numpy as np
from typing import Tuple, Optional, List, Literal
import torch.nn.functional as F


def flatten_targets(targets) -> torch.Tensor:
    """Return integer class labels as a 1-D LongTensor.

    MedMNIST and some other datasets yield labels shaped (B, 1). Comparing
    predictions (B,) against (B, 1) silently broadcasts to (B, B), which
    corrupts accuracy and ECE, so every metric flattens targets first.
    """
    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(np.asarray(targets))
    return targets.reshape(-1).long()


def hard_route_indices(
    expert_evidences: List[torch.Tensor],
    gate_probs: Optional[torch.Tensor] = None,
    quantile: float = 0.7,
) -> torch.Tensor:
    """Per-sample routing decision as a (B,) LongTensor.

    Learned routing: argmax of the gate (for N=2 this equals the historical
    `gate[:, 1] > 0.5` rule).
    Static routing: 1 if expert 0's uncertainty is above its `quantile`
    over the samples passed in, else 0. Pass the whole evaluation set, not a
    single batch, or the threshold depends on batch composition.
    """
    if gate_probs is not None:
        return gate_probs.argmax(dim=1)
    ev0 = expert_evidences[0]
    unc0 = ev0.shape[1] / (ev0 + 1).sum(dim=1)
    return (unc0 > torch.quantile(unc0, quantile)).long()


def combine_expert_evidence(
    expert_evidences: List[torch.Tensor],
    gate_probs: Optional[torch.Tensor] = None,
    mode: Literal['mean', 'gated', 'hard'] = 'mean',
    quantile: float = 0.7,
) -> torch.Tensor:
    """Combine N expert evidence tensors into one (B, C) evidence tensor.

    mode='mean'  : uniform average of experts. Used by every version's
                   per-epoch validation and by the Dec-2025 evaluate()
                   (PathMNIST results).
    mode='gated' : gate-weighted average, the same mixture the training loss
                   optimises. Equals 'mean' for static routing.
    mode='hard'  : each sample takes one expert's evidence (see
                   hard_route_indices). Used by the May-2026 v0.2 evaluate()/
                   predict() and by the notebooks' median-uncertainty helper.
                   With static routing and N > 2, "uncertain" samples take the
                   mean of experts 1..N-1.
    """
    if mode not in ('mean', 'gated', 'hard'):
        raise ValueError(f"mode must be 'mean', 'gated' or 'hard', got {mode!r}")
    if mode == 'gated' and gate_probs is not None:
        stacked = torch.stack(expert_evidences, dim=1)          # (B, N, C)
        return (gate_probs.unsqueeze(-1) * stacked).sum(dim=1)  # (B, C)
    if mode == 'hard':
        idx = hard_route_indices(expert_evidences, gate_probs, quantile)
        if gate_probs is not None:
            stacked = torch.stack(expert_evidences, dim=1)
            return stacked[torch.arange(stacked.shape[0], device=stacked.device), idx]
        others = sum(expert_evidences[1:]) / (len(expert_evidences) - 1)
        return torch.where(idx.bool().unsqueeze(1), others, expert_evidences[0])
    return sum(expert_evidences) / len(expert_evidences)


def relu_evidence(output: torch.Tensor) -> torch.Tensor:
    return torch.relu(output)


def exp_evidence(output: torch.Tensor) -> torch.Tensor:
    return torch.exp(torch.clamp(output, -10, 10))


def softplus_evidence(
    output: torch.Tensor, 
    beta: float = 1.0,
    threshold: float = 20.0,
    min_evidence: float = 1e-6
) -> torch.Tensor:
    return F.softplus(output, beta=beta, threshold=threshold) + min_evidence


def compute_uncertainty(evidence: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Compute uncertainty from evidence. Uncertainty = K / S."""
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return num_classes / S


def compute_dirichlet_params(evidence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return alpha, S


def compute_probability(evidence: torch.Tensor) -> torch.Tensor:
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return alpha / S


def compute_confidence(evidence: torch.Tensor) -> torch.Tensor:
    probs = compute_probability(evidence)
    return probs.max(dim=1)[0]


def compute_entropy(evidence: torch.Tensor) -> torch.Tensor:
    probs = compute_probability(evidence)
    log_probs = torch.log(probs + 1e-10)
    return -(probs * log_probs).sum(dim=1)


def compute_mutual_information(evidence: torch.Tensor) -> torch.Tensor:
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    
    mean_probs = alpha / S
    total_uncertainty = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=1)
    
    digamma_term = torch.digamma(alpha + 1) - torch.digamma(S + 1)
    aleatoric_uncertainty = -(alpha / S * digamma_term).sum(dim=1)
    
    return total_uncertainty - aleatoric_uncertainty


def evaluate_uncertainty_quality(
    evidence: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int
) -> dict:
    uncertainty = compute_uncertainty(evidence, num_classes).reshape(-1)
    probs = compute_probability(evidence)
    predictions = probs.argmax(dim=1)
    targets = flatten_targets(targets).to(predictions.device)

    correct = (predictions == targets).float()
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
    probs = compute_probability(evidence)
    confidences = probs.max(dim=1)[0]
    predictions = probs.argmax(dim=1)
    targets = flatten_targets(targets).to(predictions.device)
    accuracies = (predictions == targets).float()

    bin_boundaries = torch.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = torch.zeros((), device=confidences.device)
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece.item()


def compute_routing_statistics(
    expert_evidences: List[torch.Tensor],
    targets: torch.Tensor,
    num_classes: int,
    quantile: float = 0.5
) -> dict:
    """
    Compute statistics about expert routing in MixtureEDL with N experts.

    Note: these stats use a quantile rule on expert 0's uncertainty, NOT the
    learned gate, so 'routed_to_other_ratio' is ~(1 - quantile) by
    construction. For what the gate actually does, see the trainer's
    'expert2_routing_ratio' (gate argmax) instead.

    Args:
        expert_evidences: List of evidence tensors, one per expert
        targets: Ground truth labels
        num_classes: Number of classes
        quantile: Routing quantile
    """
    num_experts = len(expert_evidences)
    targets = flatten_targets(targets).to(expert_evidences[0].device)

    uncertainties = [compute_uncertainty(ev, num_classes).reshape(-1) for ev in expert_evidences]
    
    # Use primary expert uncertainty for routing threshold
    threshold = torch.quantile(uncertainties[0], quantile)
    routed_to_other = (uncertainties[0] > threshold).float()
    
    stats = {
        'routing_threshold': threshold.item(),
        'num_experts': num_experts,
    }
    
    for i in range(num_experts):
        probs_i = compute_probability(expert_evidences[i])
        pred_i = probs_i.argmax(dim=1)
        correct_i = (pred_i == targets).float()
        
        mask = (routed_to_other == 0) if i == 0 else (routed_to_other == 1)
        
        stats[f'expert{i}_accuracy'] = correct_i[mask].mean().item() if mask.sum() > 0 else 0.0
        stats[f'expert{i}_mean_uncertainty'] = uncertainties[i][mask].mean().item() if mask.sum() > 0 else 0.0
        stats[f'expert{i}_overall_accuracy'] = correct_i.mean().item()
    
    stats['routed_to_other_ratio'] = routed_to_other.mean().item()
    # Alias kept from v0.2 (no name clash). The v0.2 1-indexed per-expert keys
    # ('expert1_accuracy' = first expert) are NOT re-created: in v0.3 they
    # overwrote the real 0-indexed 'expert1_*' values. Keys are 0-indexed now.
    stats['routed_to_expert2_ratio'] = stats['routed_to_other_ratio']

    return stats


# ============================================================================
# Proper scoring rules and misclassification detection (ported from the
# May-2026 v0.2 package). Pure functions on (evidence, targets).
# ============================================================================

def negative_log_likelihood(
    evidence: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = 'mean'
):
    """NLL of the true class under the Dirichlet mean p = alpha / S.

    reduction: 'mean' (float), 'sum' (float) or 'none' (Tensor of shape (N,)).
    """
    targets = flatten_targets(targets).to(evidence.device)
    probs = compute_probability(evidence)
    per_sample = -torch.log(probs.gather(1, targets.unsqueeze(1)).clamp_min(1e-12)).squeeze(1)
    if reduction == 'mean':
        return float(per_sample.mean().item())
    if reduction == 'sum':
        return float(per_sample.sum().item())
    if reduction == 'none':
        return per_sample
    raise ValueError(f"Unknown reduction: {reduction!r}")


def brier_score(
    evidence: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = 'mean'
):
    """Multi-class Brier score sum_k (p_k - y_k)^2 under the Dirichlet mean."""
    targets = flatten_targets(targets).to(evidence.device)
    probs = compute_probability(evidence)
    one_hot = F.one_hot(targets, num_classes=probs.shape[1]).to(probs.dtype)
    per_sample = ((probs - one_hot) ** 2).sum(dim=1)
    if reduction == 'mean':
        return float(per_sample.mean().item())
    if reduction == 'sum':
        return float(per_sample.sum().item())
    if reduction == 'none':
        return per_sample
    raise ValueError(f"Unknown reduction: {reduction!r}")


def misclassification_auroc(uncertainty, correct) -> float:
    """AUROC of uncertainty as a detector of wrong predictions.

    0.5 = uninformative, 1.0 = every wrong prediction is more uncertain than
    every correct one. NaN if all predictions are correct or all wrong.
    This is the threshold-free version of 'uncertainty_separation'.
    """
    from sklearn.metrics import roc_auc_score

    if isinstance(uncertainty, torch.Tensor):
        uncertainty = uncertainty.detach().cpu().numpy()
    if isinstance(correct, torch.Tensor):
        correct = correct.detach().cpu().numpy()
    uncertainty = np.asarray(uncertainty).reshape(-1)
    incorrect = (~np.asarray(correct).reshape(-1).astype(bool)).astype(int)
    if incorrect.sum() == 0 or incorrect.sum() == len(incorrect):
        return float('nan')
    return float(roc_auc_score(incorrect, uncertainty))
