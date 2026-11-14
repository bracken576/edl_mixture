"""
Loss functions for EDL and MixtureEDL - N-Expert Version

Supports arbitrary number of experts (N >= 2).

Key features:
1. Auxiliary loss with full EDL regularization for all N experts
2. Pairwise diversity loss across all expert pairs, either uniform (v0.2
   behaviour, default) or uncertainty-weighted (v0.3 behaviour)
3. Diversity annealing tied to gate_start_epoch
4. Collapse prevention for all N experts in learned routing

Reproducibility: with num_experts=2 and diversity_mode='uniform' this loss is
numerically identical to the v0.2.0 MixtureEDLLoss that produced the
PathMNIST / TissueMNIST / CIFAR-100 / ISIC results (see tests).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal, List
from itertools import combinations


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
        lambda_edl: float = 1.0,
        mask_true_class_kl: bool = False,
        kl_weight: Optional[float] = None,
    ):
        """
        Args:
            num_classes: Number of classes
            annealing_step: Epochs to anneal the regulariser from 0 to 1
            loss_type: Unused, kept for API compatibility. The classification
                term is -log(alpha_y / S), which equals the Type-II ML loss.
            lambda_edl: Weight of the regularisation block
            mask_true_class_kl: Use alpha-tilde (true-class alpha set to 1)
                in the KL term, as in Sensoy et al. 2018, so only wrong-class
                evidence is penalised. Default False = full alpha, which is
                what every reported result so far used.
            kl_weight: KL coefficient. None = historical 0.01. 1/num_classes
                gives class-count-invariant regularisation.
        """
        super().__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step
        self.loss_type = loss_type
        self.lambda_edl = lambda_edl
        self.mask_true_class_kl = mask_true_class_kl
        self.kl_weight = kl_weight
        self.current_epoch = 0

    def _kl_term(self, alpha: torch.Tensor, y_one_hot: torch.Tensor) -> torch.Tensor:
        """KL(Dir(alpha or alpha-tilde) || Dir(1)), averaged over the batch."""
        if self.mask_true_class_kl:
            alpha = alpha * (1.0 - y_one_hot) + y_one_hot
        return self._kl_divergence(alpha, alpha.sum(dim=1, keepdim=True))

    @property
    def _w_kl(self) -> float:
        return 0.01 if self.kl_weight is None else self.kl_weight

    def forward(
        self,
        evidence: torch.Tensor,
        targets: torch.Tensor,
        epoch: Optional[int] = None
    ) -> dict:
        if epoch is not None:
            current_epoch = epoch
        else:
            current_epoch = self.current_epoch

        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets, device=evidence.device)
        targets = targets.to(device=evidence.device)
        
        if targets.dim() > 1:
            targets = targets.squeeze()
        if targets.dim() == 0:
            targets = targets.unsqueeze(0)
        targets = targets.long()

        alpha = evidence + 1.0
        S = alpha.sum(dim=1, keepdim=True)

        y_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()

        p = alpha / S
        ce_loss = -(y_one_hot * torch.log(p + 1e-12)).sum(dim=1).mean()

        loss_kl = self._kl_term(alpha, y_one_hot)
        wrong_mask = 1.0 - y_one_hot
        wrong_evidence = (evidence * wrong_mask).sum(dim=1).mean()

        annealing_coef = self._compute_annealing_coef(current_epoch)

        loss_total = ce_loss + self.lambda_edl * annealing_coef * (self._w_kl * loss_kl + 0.01 * wrong_evidence)

        return {
            'loss': loss_total,
            'loss_cls': ce_loss,
            'loss_kl': loss_kl,
            'loss_wrong_evidence': wrong_evidence,
            'annealing_coef': annealing_coef
        }

    def _kl_divergence(self, alpha: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        device = alpha.device
        batch_size = alpha.shape[0]
        
        prior_alpha = torch.ones_like(alpha, device=device)
        Sb = torch.ones(batch_size, 1, device=device, dtype=S.dtype) * self.num_classes
        
        term = (torch.lgamma(S) - torch.lgamma(alpha).sum(dim=1, keepdim=True)) - \
               (torch.lgamma(Sb) - torch.lgamma(prior_alpha).sum(dim=1, keepdim=True))
        
        term += ((alpha - prior_alpha) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1, keepdim=True)
        
        return term.mean()

    def _compute_annealing_coef(self, epoch: int) -> float:
        if self.annealing_step == 0:
            return 1.0
        return float(min(1.0, float(epoch) / float(self.annealing_step)))


class MixtureEDLLoss(nn.Module):
    """
    Mixture of Experts EDL loss function - N-Expert Version.

    Components:
    - Prediction loss (CE + EDL regularization on mixture)
    - Auxiliary losses (full EDL supervision for all N experts)
    - Diversity loss (uncertainty-weighted pairwise cosine similarity across all C(N,2) pairs)
    - Routing loss (only for learned routing with gate)
    - Collapse prevention (only for learned routing with gate)
    """

    def __init__(
        self,
        num_classes: int,
        num_experts: int = 2,
        annealing_step: int = 10,
        loss_type: Literal['log', 'digamma', 'mse'] = 'log',
        lambda_edl: float = 1.0,
        quantile: float = 0.5,
        routing_weight: float = 0.5,
        gate_start_epoch: int = 3,
        auxiliary_weight: float = 0.2,
        collapse_prevention_weight: float = 0.2,
        diversity_weight: float = 0.0,
        diversity_mode: Literal['uniform', 'uncertainty'] = 'uniform',
        mask_true_class_kl: bool = False,
        kl_weight: Optional[float] = None,
    ):
        """
        Args:
            num_classes: Number of classes
            num_experts: Number of experts (>= 2)
            annealing_step: Epochs for annealing KL divergence
            loss_type: Unused (kept for API compatibility); the classification
                term is always CE on the Dirichlet mean
            lambda_edl: Weight for EDL regularization terms
            quantile: Quantile for uncertainty-based routing target
            routing_weight: Weight for routing loss
            gate_start_epoch: Epoch to start routing loss and diversity annealing
            auxiliary_weight: Weight for auxiliary expert losses
            collapse_prevention_weight: Weight for collapse prevention
            diversity_weight: Weight for diversity loss
            diversity_mode: 'uniform' = mean pairwise cosine similarity, every
                sample weighted equally (v0.2.0, used for all main results).
                'uncertainty' = samples weighted by mixture uncertainty (v0.3.0,
                used in the CIFAR-100 expert-scaling ablation).
            mask_true_class_kl, kl_weight: see EDLLoss; applied to both the
                mixture KL and the per-expert auxiliary losses.
        """
        if diversity_mode not in ('uniform', 'uncertainty'):
            raise ValueError(f"diversity_mode must be 'uniform' or 'uncertainty', got {diversity_mode!r}")
        super().__init__()
        self.num_classes = num_classes
        self.num_experts = num_experts
        self.edl_loss = EDLLoss(num_classes, annealing_step, loss_type, lambda_edl,
                                mask_true_class_kl=mask_true_class_kl, kl_weight=kl_weight)
        self.quantile = quantile
        self.routing_weight = routing_weight
        self.gate_start_epoch = gate_start_epoch
        self.auxiliary_weight = auxiliary_weight
        self.collapse_prevention_weight = collapse_prevention_weight
        self.diversity_weight = diversity_weight
        self.diversity_mode = diversity_mode
        self.current_epoch = 0

    def _compute_diversity_loss(
        self,
        prob_list: List[torch.Tensor],
        evidence_list: List[torch.Tensor],
        num_classes: int
    ) -> torch.Tensor:
        """
        Pairwise diversity loss (mean cosine similarity) across all expert pairs.

        diversity_mode='uniform': every sample weighted 1/B (v0.2.0).
        diversity_mode='uncertainty': samples weighted by mixture uncertainty,
            so high-uncertainty samples get strong diversity pressure and
            confident samples contribute almost nothing (v0.3.0).

        Args:
            prob_list: List of probability tensors, each (B, C)
            evidence_list: List of evidence tensors, each (B, C)
            num_classes: Number of classes

        Returns:
            Scalar diversity loss (lower = more diverse experts)
        """
        if len(prob_list) < 2:
            return torch.tensor(0.0, device=prob_list[0].device)

        if self.diversity_mode == 'uniform':
            batch = prob_list[0].shape[0]
            weights = torch.full((batch,), 1.0 / batch, device=prob_list[0].device)
        else:
            # Mixture uncertainty as per-sample weights
            avg_evidence = sum(evidence_list) / len(evidence_list)
            alpha = avg_evidence + 1.0
            S = alpha.sum(dim=1)                                    # (B,)
            uncertainty = num_classes / S                            # (B,) in [0, 1]
            weights = uncertainty / (uncertainty.sum() + 1e-12)     # normalize to sum=1

        total_sim = torch.tensor(0.0, device=prob_list[0].device)
        num_pairs = 0
        
        for i, j in combinations(range(len(prob_list)), 2):
            p_i = F.normalize(prob_list[i], p=2, dim=1)
            p_j = F.normalize(prob_list[j], p=2, dim=1)
            cosine_sim = (p_i * p_j).sum(dim=1)                # (B,)
            total_sim = total_sim + (weights * cosine_sim).sum()
            num_pairs += 1
        
        return total_sim / num_pairs

    def forward(
        self,
        expert_evidences: List[torch.Tensor],
        targets: torch.Tensor,
        epoch: Optional[int] = None,
        gate_probs: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Compute MixtureEDL loss for N experts.

        Args:
            expert_evidences: List of evidence tensors, each (B, C), length N
            targets: Ground truth labels
            epoch: Current epoch (for annealing)
            gate_probs: Optional gating probabilities for learned routing (B, N)

        Returns:
            Dictionary containing total loss and components
        """
        device = expert_evidences[0].device
        num_experts = len(expert_evidences)

        if epoch is not None:
            current_epoch = epoch
        else:
            current_epoch = self.current_epoch

        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets, device=device)
        targets = targets.to(device=device)
        
        if targets.dim() > 1:
            targets = targets.squeeze()
        if targets.dim() == 0:
            targets = targets.unsqueeze(0)
        targets = targets.long()

        self.edl_loss.current_epoch = current_epoch

        # Compute alphas and probabilities for all experts
        alphas = []
        probs = []
        for ev in expert_evidences:
            alpha = ev + 1.0
            S = alpha.sum(dim=1, keepdim=True)
            alphas.append(alpha)
            probs.append(alpha / S)

        y_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()

        # ========================================
        # 1. PREDICTION LOSS (Mixture)
        # ========================================
        if gate_probs is not None:
            mixture_p = torch.zeros_like(probs[0])
            mixture_alpha = torch.zeros_like(alphas[0])
            for i in range(num_experts):
                w = gate_probs[:, i:i+1]
                mixture_p = mixture_p + w * probs[i]
                mixture_alpha = mixture_alpha + w * alphas[i]
        else:
            weight = 1.0 / num_experts
            mixture_p = sum(p * weight for p in probs)
            mixture_alpha = sum(a * weight for a in alphas)

        ce_loss = -(y_one_hot * torch.log(mixture_p + 1e-12)).sum(dim=1).mean()

        annealing_coef = self.edl_loss._compute_annealing_coef(current_epoch)
        
        loss_kl = self.edl_loss._kl_term(mixture_alpha, y_one_hot)
        mixture_evidence = mixture_alpha - 1.0
        wrong_mask = 1.0 - y_one_hot
        wrong_evidence = (mixture_evidence * wrong_mask).sum(dim=1).mean()

        prediction_loss = ce_loss + self.edl_loss.lambda_edl * annealing_coef * (
            self.edl_loss._w_kl * loss_kl + 0.01 * wrong_evidence)

        # ========================================
        # 2. AUXILIARY EXPERT LOSSES
        # ========================================
        auxiliary_loss = torch.tensor(0.0, device=device)
        aux_dicts = []
        for ev in expert_evidences:
            aux_dict = self.edl_loss(ev, targets, current_epoch)
            auxiliary_loss = auxiliary_loss + aux_dict['loss']
            aux_dicts.append(aux_dict)

        # ========================================
        # 3. DIVERSITY LOSS (uncertainty-weighted, annealed with gate)
        # ========================================
        if self.diversity_weight > 0:
            diversity_loss_raw = self._compute_diversity_loss(
                probs, expert_evidences, self.num_classes
            )
            
            # Anneal diversity with gate_start_epoch, matching routing schedule
            if current_epoch < self.gate_start_epoch:
                diversity_coef = 0.0
            elif current_epoch < 10:
                diversity_coef = (current_epoch - self.gate_start_epoch) / (10 - self.gate_start_epoch)
            else:
                diversity_coef = 1.0
            
            diversity_loss = diversity_coef * diversity_loss_raw
        else:
            diversity_loss = torch.tensor(0.0, device=device)

        # ========================================
        # 4. ROUTING LOSS (only for learned routing)
        # ========================================
        if gate_probs is not None and current_epoch >= self.gate_start_epoch:
            S_mixture = mixture_alpha.sum(dim=1)
            uncertainty = self.num_classes / S_mixture

            with torch.no_grad():
                uncertainty_threshold = torch.quantile(uncertainty, self.quantile)
                is_uncertain = (uncertainty >= uncertainty_threshold).float()
                
                # Confident → expert 0, uncertain → uniform over other experts
                routing_target = torch.zeros_like(gate_probs)
                confident_mask = (is_uncertain == 0)
                uncertain_mask = (is_uncertain == 1)
                
                routing_target[confident_mask, 0] = 1.0
                if num_experts > 1:
                    other_weight = 1.0 / (num_experts - 1)
                    routing_target[uncertain_mask, 1:] = other_weight

            log_gate_probs = torch.log(gate_probs + 1e-12)
            routing_loss = F.kl_div(log_gate_probs, routing_target, reduction='batchmean')
            # Gate mass sent AWAY from the primary (confident) expert 0.
            # Same meaning as v0.2.0 (gate_probs[:, 1].mean() at N=2);
            # v0.3.0 had flipped it to gate_probs[:, 0].mean().
            routing_ratio = float(1.0 - gate_probs[:, 0].mean().item())
        else:
            routing_loss = torch.tensor(0.0, device=device)
            routing_ratio = (num_experts - 1) / num_experts

        # ========================================
        # 5. COLLAPSE PREVENTION (all N experts)
        # ========================================
        if gate_probs is not None and current_epoch >= self.gate_start_epoch:
            mode_usage = gate_probs.mean(dim=0)
            min_usage = max(0.15 / num_experts * 2, 0.05)
            collapse_loss = sum(
                F.relu(min_usage - mode_usage[i]) ** 2
                for i in range(num_experts)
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

        result = {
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
        
        for i, aux_dict in enumerate(aux_dicts):
            result[f'loss_expert{i}'] = aux_dict['loss']
        
        return result
