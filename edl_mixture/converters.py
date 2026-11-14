"""
Architecture converters for EDL and MixtureEDL.

Automatically converts PyTorch classifiers to use evidential outputs.
Supports arbitrary number of experts (N >= 2) for MixtureEDL.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, List
import copy
import warnings


class FeatureExtractorWrapper(nn.Module):
    """Wraps a feature extractor with a classification head."""
    
    def __init__(self, feature_extractor: nn.Module, classifier: nn.Module):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.classifier = classifier
    
    def forward(self, x):
        features = self.feature_extractor(x)
        return self.classifier(features)


def _infer_feature_dim(model: nn.Module, example_input: Optional[torch.Tensor] = None) -> int:
    """Feature size of a backbone with no final nn.Linear.

    Uses model.out_dim if present, otherwise one forward pass on
    example_input (default: a (2, 3, 28, 28) random batch, which fails for
    1-channel or fixed-size backbones, so pass a real-shaped batch for those).
    """
    if hasattr(model, 'out_dim'):
        return model.out_dim
    test_input = example_input if example_input is not None else torch.randn(2, 3, 28, 28)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            test_output = model(test_input)
    except Exception as e:
        raise ValueError(
            "Could not infer feature dimension from model; pass example_input= "
            f"with a correctly shaped batch. Error: {e}"
        )
    finally:
        model.train(was_training)
    if test_output.dim() != 2:
        raise ValueError("Model output must be 2D (batch_size, features)")
    return test_output.shape[1]


class EDLConverter:
    """Convert a standard classifier to an EDL model."""

    @staticmethod
    def convert(model: nn.Module, num_classes: int, evidence_func: str = 'relu',
                example_input: Optional[torch.Tensor] = None) -> nn.Module:
        edl_model = copy.deepcopy(model)
        last_layer = EDLConverter._find_last_linear(edl_model)

        if last_layer is None:
            in_features = _infer_feature_dim(edl_model, example_input)
            new_layer = nn.Linear(in_features, num_classes)
            edl_model = FeatureExtractorWrapper(edl_model, new_layer)
        else:
            parent, attr_name = EDLConverter._get_parent_and_attr(edl_model, last_layer)
            new_layer = nn.Linear(last_layer.in_features, num_classes)
            if last_layer.out_features == num_classes:
                new_layer.weight.data = last_layer.weight.data.clone()
                if last_layer.bias is not None:
                    new_layer.bias.data = last_layer.bias.data.clone()
            setattr(parent, attr_name, new_layer)
        
        edl_model = EDLWrapper(edl_model, evidence_func)
        return edl_model
    
    @staticmethod
    def _find_last_linear(module: nn.Module, parent: Optional[nn.Module] = None) -> Optional[nn.Linear]:
        last_linear = None
        for name, child in module.named_children():
            if isinstance(child, nn.Linear):
                last_linear = child
            else:
                found = EDLConverter._find_last_linear(child, module)
                if found is not None:
                    last_linear = found
        return last_linear
    
    @staticmethod
    def _get_parent_and_attr(model: nn.Module, target_layer: nn.Module):
        for name, module in model.named_modules():
            for child_name, child in module.named_children():
                if child is target_layer:
                    return module, child_name
        return None, None


class MixtureEDLConverter:
    """Convert a standard classifier to a MixtureEDL model with N experts."""
    
    @staticmethod
    def convert(
        model: nn.Module, 
        num_classes: int, 
        num_experts: int = 2,
        quantile: float = 0.5,
        evidence_func: str = 'relu',
        routing_mode: str = 'static',
        gate_hidden_dim: int = 128,
        example_input: Optional[torch.Tensor] = None,
        copy_weights: bool = True
    ) -> nn.Module:
        """
        Convert a PyTorch model to MixtureEDL with N experts.

        Args:
            model: PyTorch model (classifier or feature extractor)
            num_classes: Number of output classes
            num_experts: Number of expert heads (>= 2)
            quantile: Stored on the head for reference only; it does not change
                the forward pass. The routing quantile that matters is
                MixtureEDLLoss(quantile=...), which MixtureEDLTrainer reuses.
            evidence_func: Evidence function ('relu', 'exp', 'softplus')
            routing_mode: 'static' (equal weighting) or 'learned' (gating network)
            gate_hidden_dim: Hidden dimension for learned gating network
            example_input: Batch used to infer the feature size when the model
                has no final nn.Linear and no out_dim attribute
            copy_weights: If the model's final Linear already has num_classes
                outputs, copy its weights into every expert. Note: identical
                experts receive identical gradients under static routing and
                never diverge (the diversity loss has zero gradient at
                equality); with learned routing they diverge only slowly.

        Returns:
            Model whose forward returns (list of N evidence tensors, gate_probs),
            where gate_probs is None for static routing.
        """
        if num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {num_experts}")
        if routing_mode not in ('static', 'learned'):
            raise ValueError(f"routing_mode must be 'static' or 'learned', got {routing_mode!r}")

        mixture_model = copy.deepcopy(model)
        last_layer = EDLConverter._find_last_linear(mixture_model)

        if last_layer is None:
            in_features = _infer_feature_dim(mixture_model, example_input)

            experts = nn.ModuleList([
                nn.Linear(in_features, num_classes) for _ in range(num_experts)
            ])
            mixture_head = MixtureHead(experts, num_classes, quantile, routing_mode)
            mixture_model = FeatureExtractorWrapper(mixture_model, mixture_head)
            parent = mixture_model
            attr_name = 'classifier'
        else:
            parent, attr_name = EDLConverter._get_parent_and_attr(mixture_model, last_layer)
            experts = nn.ModuleList([
                nn.Linear(last_layer.in_features, num_classes) for _ in range(num_experts)
            ])
            if copy_weights and last_layer.out_features == num_classes:
                for expert in experts:
                    expert.weight.data = last_layer.weight.data.clone()
                    if last_layer.bias is not None:
                        expert.bias.data = last_layer.bias.data.clone()
                if routing_mode == 'static':
                    warnings.warn(
                        "MixtureEDLConverter: all experts were initialised from the same "
                        "pretrained head. Under static routing they get identical gradients "
                        "and will stay identical for the whole run. Pass copy_weights=False "
                        "for independent expert initialisation.",
                        stacklevel=2,
                    )
            
            mixture_head = MixtureHead(experts, num_classes, quantile, routing_mode)
            setattr(parent, attr_name, mixture_head)
        
        if routing_mode == 'learned':
            in_features = getattr(mixture_model, 'out_dim', experts[0].in_features)
            learned_head = LearnedMixtureHead(
                experts, num_classes, in_features, gate_hidden_dim, quantile
            )
            if isinstance(mixture_model, FeatureExtractorWrapper):
                mixture_model.classifier = learned_head
            else:
                setattr(parent, attr_name, learned_head)
        
        mixture_model = EDLWrapper(mixture_model, evidence_func)
        return mixture_model


class EDLWrapper(nn.Module):
    """Wrapper that applies evidence activation to model outputs."""

    def __init__(self, model: nn.Module, evidence_func: str = 'relu'):
        super().__init__()
        self.model = model
        self.evidence_func = evidence_func

    def _apply_evidence(self, logits):
        if self.evidence_func == 'relu':
            return torch.relu(logits)
        elif self.evidence_func == 'exp':
            return torch.exp(torch.clamp(logits, -10, 10))
        elif self.evidence_func == 'softplus':
            return F.softplus(logits)
        else:
            raise ValueError(f"Unknown evidence function: {self.evidence_func}")

    def forward(self, x: torch.Tensor):
        outputs = self.model(x)

        # MixtureEDL: (list_of_expert_outputs, gate_probs_or_None)
        if isinstance(outputs, tuple) and len(outputs) == 2:
            first, second = outputs
            if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], torch.Tensor):
                expert_outputs = [self._apply_evidence(out) for out in first]
                return expert_outputs, second

        # Standard EDL: single logits tensor
        if isinstance(outputs, torch.Tensor):
            return self._apply_evidence(outputs)

        return self._apply_evidence(outputs)


class MixtureHead(nn.Module):
    """Mixture of Experts head with static routing and N experts."""
    
    def __init__(self, experts: nn.ModuleList, num_classes: int, 
                 quantile: float = 0.5, routing_mode: str = 'static'):
        super().__init__()
        self.experts = experts
        self.num_experts = len(experts)
        self.num_classes = num_classes
        self.quantile = quantile
        self.uncertainty_threshold = None
        self.routing_mode = routing_mode

    def forward(self, x):
        expert_outputs = [expert(x) for expert in self.experts]
        return expert_outputs, None

    def set_threshold(self, uncertainty_values: torch.Tensor):
        self.uncertainty_threshold = torch.quantile(uncertainty_values, self.quantile)


class LearnedMixtureHead(nn.Module):
    """Mixture of Experts head with learned gating network and N experts."""
    
    def __init__(self, experts: nn.ModuleList, num_classes: int, 
                 feat_dim: int, gate_hidden_dim: int = 128, quantile: float = 0.5):
        super().__init__()
        self.experts = experts
        self.num_experts = len(experts)
        self.num_classes = num_classes
        self.quantile = quantile
        self.routing_mode = 'learned'
        
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(gate_hidden_dim, self.num_experts)
        )
    
    def forward(self, x):
        expert_outputs = [expert(x) for expert in self.experts]
        gate_logits = self.gate(x)
        gate_probs = torch.softmax(gate_logits, dim=1)
        return expert_outputs, gate_probs
