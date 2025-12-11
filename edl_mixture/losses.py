"""
Loss functions for EDL and MixtureEDL - IMPROVED VERSION

Key improvements:
1. Auxiliary loss now includes full EDL regularization (critical fix)
2. Diversity loss uses gradual annealing (stability improvement)

Includes KL divergence annealing and warmup scheduling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal


class EDLLoss(nn.Module):
    """
    Evidential Deep Learning loss function.

    Combines cross-entropy-like terms with KL divergence, with optional annealing.
    """

    def __init__(
        self,
        num_classes: int,
        annealing_step: int = 10,
        loss_type: Literal['log', 'digamma', 'mse'] = 'log',
        lambda_edl: float = 1.0
    ):
        super().__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step
        self.loss_type = loss_type
        self.lambda_edl = lambda_edl
        self.current_epoch = 0

    def forward(
        self,
        evidence: torch.Tensor,
        targets: torch.Tensor,
        epoch: Optional[int] = None
    ) -> dict:
        """
        Compute EDL loss.

        Args:
            evidence: Model output (evidence for each class) shape (B, C)
            targets: Ground truth labels (Tensor or int/sequence)
            epoch: Current epoch (for annealing). If None, uses self.current_epoch

        Returns:
            Dictionary containing total loss and components
        """
        if epoch is not None:
            current_epoch = epoch
        else:
            current_epoch = self.current_epoch

        # Coerce targets to tensor (long) on the same device
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets, device=evidence.device)
        targets = targets.to(device=evidence.device)
        
        # Handle MedMNIST format: (batch, 1) -> (batch,)
        if targets.dim() > 1:
            targets = targets.squeeze()
        if targets.dim() == 0:
            targets = targets.unsqueeze(0)
        targets = targets.long()

        # Compute alpha (Dirichlet parameters)
        alpha = evidence + 1.0
        S = alpha.sum(dim=1, keepdim=True)

        # One-hot encode targets
        y_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()

        # Compute classification loss (simple CE on Dirichlet mean)
        p = alpha / S
        ce_loss = -(y_one_hot * torch.log(p + 1e-12)).sum(dim=1).mean()

        # Compute EDL regularization terms
        loss_kl = self._kl_divergence(alpha, S)
        wrong_mask = 1.0 - y_one_hot
        wrong_evidence = (evidence * wrong_mask).sum(dim=1).mean()

        # Annealing coefficient
        annealing_coef = self._compute_annealing_coef(current_epoch)

        # Total loss with 0.01 scaling (matches working implementation)
        loss_total = ce_loss + self.lambda_edl * annealing_coef * (0.01 * loss_kl + 0.01 * wrong_evidence)

        return {
            'loss': loss_total,
            'loss_cls': ce_loss,
            'loss_kl': loss_kl,
            'loss_wrong_evidence': wrong_evidence,
            'annealing_coef': annealing_coef
        }

    def _kl_divergence(self, alpha: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """
        KL divergence between predicted Dirichlet and uniform Dirichlet.
        
        Formula: KL(Dir(α) || Dir(β)) where β = ones (uniform prior)
        """
        device = alpha.device
        batch_size = alpha.shape[0]
        
        # Prior: uniform Dirichlet with all ones
        prior_alpha = torch.ones_like(alpha, device=device)
        Sb = torch.ones(batch_size, 1, device=device, dtype=S.dtype) * self.num_classes
        
        # KL divergence
        term = (torch.lgamma(S) - torch.lgamma(alpha).sum(dim=1, keepdim=True)) - \
               (torch.lgamma(Sb) - torch.lgamma(prior_alpha).sum(dim=1, keepdim=True))
        
        term += ((alpha - prior_alpha) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1, keepdim=True)
        
        return term.mean()

    def _compute_annealing_coef(self, epoch: int) -> float:
        """Compute annealing coefficient for KL divergence."""
        if self.annealing_step == 0:
            return 1.0
        return float(min(1.0, float(epoch) / float(self.annealing_step)))


class MixtureEDLLoss(nn.Module):
    """
    Mixture of Experts EDL loss function - IMPROVED VERSION.

    Key improvements:
    1. Auxiliary losses now use full EDL regularization (not just CE)
    2. Diversity loss uses gradual annealing for better training stability

    Components:
    - Prediction loss (CE + EDL regularization on mixture)
    - Auxiliary losses (FULL EDL supervision for both experts) ← IMPROVED
    - Diversity loss (expert differentiation with annealing) ← IMPROVED
    - Routing loss (only for learned routing with gate)
    - Collapse prevention (only for learned routing with gate)
    """

    def __init__(
        self,
        num_classes: int,
        annealing_step: int = 10,
        loss_type: Literal['log', 'digamma', 'mse'] = 'log',
        lambda_edl: float = 1.0,
        quantile: float = 0.5,
        routing_weight: float = 0.5,
        gate_start_epoch: int = 3,
        auxiliary_weight: float = 0.2,
        collapse_prevention_weight: float = 0.2,
        diversity_weight: float = 0.0
    ):
        """
        Args:
            num_classes: Number of classes
            annealing_step: Epochs for annealing KL divergence
            loss_type: Type of classification loss (unused, kept for compatibility)
            lambda_edl: Weight for EDL regularization terms
            quantile: Quantile for uncertainty-based routing target
            routing_weight: Weight for routing loss
            gate_start_epoch: Epoch to start routing loss (only relevant with gate)
            auxiliary_weight: Weight for auxiliary expert losses
            collapse_prevention_weight: Weight for collapse prevention (only relevant with gate)
            diversity_weight: Weight for diversity loss (encourages different predictions)
        """
        super().__init__()
        self.num_classes = num_classes
        self.edl_loss = EDLLoss(num_classes, annealing_step, loss_type, lambda_edl)
        self.quantile = quantile
        self.routing_weight = routing_weight
        self.gate_start_epoch = gate_start_epoch
        self.auxiliary_weight = auxiliary_weight
        self.collapse_prevention_weight = collapse_prevention_weight
        self.diversity_weight = diversity_weight
        self.current_epoch = 0
    
    def _compute_diversity_loss(self, p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
        """
        Compute diversity loss to encourage experts to make different predictions.
        
        Args:
            p1: Probability predictions from expert 1 (B, C)
            p2: Probability predictions from expert 2 (B, C)
            
        Returns:
            Scalar diversity loss (lower = more diverse predictions)
        """
        # Normalize to unit vectors
        p1_norm = F.normalize(p1, p=2, dim=1)
        p2_norm = F.normalize(p2, p=2, dim=1)
        
        # Cosine similarity between predictions
        # High similarity (close to 1) = experts making similar predictions (BAD)
        # Low similarity (close to 0) = experts making different predictions (GOOD)
        cosine_sim = (p1_norm * p2_norm).sum(dim=1).mean()
        
        return cosine_sim

    def forward(
        self,
        evidence1: torch.Tensor,
        evidence2: torch.Tensor,
        targets: torch.Tensor,
        epoch: Optional[int] = None,
        gate_probs: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Compute MixtureEDL loss.

        Args:
            evidence1: Evidence from expert 1 (B, C)
            evidence2: Evidence from expert 2 (B, C)
            targets: Ground truth labels
            epoch: Current epoch (for annealing)
            gate_probs: Optional gating probabilities for learned routing (B, 2)

        Returns:
            Dictionary containing total loss and components
        """
        device = evidence1.device

        if epoch is not None:
            current_epoch = epoch
        else:
            current_epoch = self.current_epoch

        # Coerce targets to tensor on same device
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets, device=device)
        targets = targets.to(device=device)
        
        # Handle MedMNIST format: (batch, 1) -> (batch,)
        if targets.dim() > 1:
            targets = targets.squeeze()
        if targets.dim() == 0:
            targets = targets.unsqueeze(0)
        targets = targets.long()

        # Ensure internal edl_loss knows the epoch for annealing
        self.edl_loss.current_epoch = current_epoch

        # Compute alphas
        alpha1 = evidence1 + 1.0
        alpha2 = evidence2 + 1.0
        S1 = alpha1.sum(dim=1, keepdim=True)
        S2 = alpha2.sum(dim=1, keepdim=True)

        # One-hot encode targets
        y_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()

        # Compute probabilities from experts
        p1 = alpha1 / S1
        p2 = alpha2 / S2
        
        # ========================================
        # 1. PREDICTION LOSS (Mixture)
        # ========================================
        if gate_probs is not None:
            # Learned routing mode
            mixture_p = gate_probs[:, 0:1] * p1 + gate_probs[:, 1:2] * p2
            mixture_alpha = gate_probs[:, 0:1] * alpha1 + gate_probs[:, 1:2] * alpha2
        else:
            # Static routing mode - simple average
            mixture_p = 0.5 * p1 + 0.5 * p2
            mixture_alpha = 0.5 * alpha1 + 0.5 * alpha2

        ce_loss = -(y_one_hot * torch.log(mixture_p + 1e-12)).sum(dim=1).mean()

        # EDL regularization
        annealing_coef = self.edl_loss._compute_annealing_coef(current_epoch)
        
        loss_kl = self.edl_loss._kl_divergence(mixture_alpha, mixture_alpha.sum(dim=1, keepdim=True))
        mixture_evidence = mixture_alpha - 1.0
        wrong_mask = 1.0 - y_one_hot
        wrong_evidence = (mixture_evidence * wrong_mask).sum(dim=1).mean()

        prediction_loss = ce_loss + self.edl_loss.lambda_edl * annealing_coef * (0.01 * loss_kl + 0.01 * wrong_evidence)

        # ========================================
        # 2. AUXILIARY EXPERT LOSSES (IMPROVED!)
        # ========================================
        aux_dict1 = self.edl_loss(evidence1, targets, current_epoch)
        aux_dict2 = self.edl_loss(evidence2, targets, current_epoch)
        auxiliary_loss = aux_dict1['loss'] + aux_dict2['loss']

        # ========================================
        # 3. DIVERSITY LOSS (IMPROVED!)
        # ========================================
        if self.diversity_weight > 0:
            diversity_loss_raw = self._compute_diversity_loss(p1, p2)
            
            if current_epoch < 3:
                diversity_coef = 0.0  # No diversity pressure early
            elif current_epoch < 10:
                diversity_coef = (current_epoch - 3) / 7.0  # Ramp from 0 to 1
            else:
                diversity_coef = 1.0  # Full strength
            
            diversity_loss = diversity_coef * diversity_loss_raw
        else:
            diversity_loss = torch.tensor(0.0, device=device)

        # ========================================
        # 4. ROUTING LOSS (only for learned routing with gate)
        # ========================================
        if gate_probs is not None and current_epoch >= self.gate_start_epoch:
            # Compute uncertainty for routing target
            S_mixture = mixture_alpha.sum(dim=1)
            uncertainty = self.num_classes / S_mixture

            with torch.no_grad():
                uncertainty_threshold = torch.quantile(uncertainty, self.quantile)
                target_mode_0 = (uncertainty < uncertainty_threshold).float()
                target_mode_1 = (uncertainty >= uncertainty_threshold).float()
                routing_target = torch.stack([target_mode_0, target_mode_1], dim=1)

            # KL divergence loss for learned routing
            log_gate_probs = torch.log(gate_probs + 1e-12)
            routing_loss = F.kl_div(log_gate_probs, routing_target, reduction='batchmean')
            routing_ratio = float(gate_probs[:, 1].mean().item())
        else:
            # No gate or before gate_start_epoch - no routing loss
            routing_loss = torch.tensor(0.0, device=device)
            routing_ratio = 0.5

        # ========================================
        # 5. COLLAPSE PREVENTION (only for learned routing with gate)
        # ========================================
        if gate_probs is not None and current_epoch >= self.gate_start_epoch:
            mode_usage = gate_probs.mean(dim=0)
            min_usage = 0.15
            collapse_loss = (
                F.relu(min_usage - mode_usage[0]) ** 2 +
                F.relu(min_usage - mode_usage[1]) ** 2
            )
        else:
            collapse_loss = torch.tensor(0.0, device=device)

        # ========================================
        # TOTAL LOSS
        # ========================================
        total_loss = (
            prediction_loss +
            self.auxiliary_weight * auxiliary_loss +
            self.diversity_weight * diversity_loss +
            self.routing_weight * routing_loss +
            self.collapse_prevention_weight * collapse_loss
        )

        return {
            'loss': total_loss,
            'loss_cls': ce_loss,
            'loss_kl': loss_kl,
            'loss_auxiliary': auxiliary_loss,
            'loss_diversity': diversity_loss,
            'loss_routing': routing_loss,
            'loss_collapse': collapse_loss,
            'annealing_coef': annealing_coef,
            'routing_ratio': routing_ratio
        }