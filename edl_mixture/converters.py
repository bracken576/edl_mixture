"""
Architecture converters for EDL and MixtureEDL.

Automatically converts PyTorch classifiers to use evidential outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union
import copy


# ============================================================
#  Feature Extractor Wrapper
# ============================================================

class FeatureExtractorWrapper(nn.Module):
    """Wraps a feature extractor with a classification head."""
    
    def __init__(self, feature_extractor: nn.Module, classifier: nn.Module):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.classifier = classifier
    
    def forward(self, x):
        features = self.feature_extractor(x)
        return self.classifier(features)


# ============================================================
#  EDL Converter
# ============================================================

class EDLConverter:
    """Convert a standard classifier to an EDL model."""
    
    @staticmethod
    def convert(model: nn.Module, num_classes: int, evidence_func: str = 'relu') -> nn.Module:
        edl_model = copy.deepcopy(model)
        
        last_layer = EDLConverter._find_last_linear(edl_model)
        
        # If no Linear layer found, assume it's a feature extractor
        if last_layer is None:
            # Check if model has out_dim attribute (feature extractor pattern)
            if hasattr(edl_model, 'out_dim'):
                in_features = edl_model.out_dim
            else:
                # Try to infer output dimension by running a test forward pass
                try:
                    with torch.no_grad():
                        test_input = torch.randn(2, 3, 28, 28)  # Batch of 2, RGB, 28x28
                        test_output = edl_model(test_input)
                        if test_output.dim() == 2:
                            in_features = test_output.shape[1]
                        else:
                            raise ValueError("Model output must be 2D (batch_size, features)")
                except Exception as e:
                    raise ValueError(f"Could not infer feature dimension from model. Error: {e}")
            
            # Add a new Linear layer to the model
            new_layer = nn.Linear(in_features, num_classes)
            
            # Wrap the model to include the new linear layer
            edl_model = FeatureExtractorWrapper(edl_model, new_layer)
        else:
            # Standard case: replace existing final layer
            parent, attr_name = EDLConverter._get_parent_and_attr(edl_model, last_layer)
            new_layer = nn.Linear(last_layer.in_features, num_classes)

            # Copy weights if dimensions match
            if last_layer.out_features == num_classes:
                new_layer.weight.data = last_layer.weight.data.clone()
                if last_layer.bias is not None:
                    new_layer.bias.data = last_layer.bias.data.clone()
            
            setattr(parent, attr_name, new_layer)
        
        # Wrap with evidence activation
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


# ============================================================
#  MixtureEDL Converter (FIXED)
# ============================================================

class MixtureEDLConverter:
    """Convert a standard classifier to a MixtureEDL model with static or learned routing."""
    
    @staticmethod
    def convert(
        model: nn.Module, 
        num_classes: int, 
        quantile: float = 0.5,
        evidence_func: str = 'relu',
        routing_mode: str = 'static',
        gate_hidden_dim: int = 128
    ) -> nn.Module:
        """
        Convert a PyTorch model to MixtureEDL.
        
        Args:
            model: PyTorch model (classifier or feature extractor)
            num_classes: Number of output classes
            quantile: Quantile threshold for static routing or target for learned routing
            evidence_func: Evidence function ('relu', 'exp', 'softplus')
            routing_mode: 'static' (quantile-based) or 'learned' (gating network)
            gate_hidden_dim: Hidden dimension for learned gating network
        
        Returns:
            Converted MixtureEDL model
        """
        
        mixture_model = copy.deepcopy(model)
        
        # Locate the last classifier layer
        last_layer = EDLConverter._find_last_linear(mixture_model)
        
        # If no Linear layer found, assume it's a feature extractor
        if last_layer is None:
            # Check if model has out_dim attribute (feature extractor pattern)
            if hasattr(mixture_model, 'out_dim'):
                in_features = mixture_model.out_dim
            else:
                # Try to infer output dimension by running a test forward pass
                try:
                    with torch.no_grad():
                        test_input = torch.randn(2, 3, 28, 28)
                        test_output = mixture_model(test_input)
                        if test_output.dim() == 2:
                            in_features = test_output.shape[1]
                        else:
                            raise ValueError("Model output must be 2D (batch_size, features)")
                except Exception as e:
                    raise ValueError(f"Could not infer feature dimension from model. Error: {e}")
            
            # Create two expert heads
            expert1 = nn.Linear(in_features, num_classes)
            expert2 = nn.Linear(in_features, num_classes)
            
            # Create mixture head and wrap model
            mixture_head = MixtureHead(expert1, expert2, num_classes, quantile, routing_mode)
            mixture_model = FeatureExtractorWrapper(mixture_model, mixture_head)
            
            parent = mixture_model
            attr_name = 'classifier'
        else:
            # Standard case: replace existing final layer
            parent, attr_name = EDLConverter._get_parent_and_attr(mixture_model, last_layer)
            
            # Create two expert heads
            expert1 = nn.Linear(last_layer.in_features, num_classes)
            expert2 = nn.Linear(last_layer.in_features, num_classes)
            
            # Optional weight copy
            if last_layer.out_features == num_classes:
                expert1.weight.data = last_layer.weight.data.clone()
                expert2.weight.data = last_layer.weight.data.clone()
                if last_layer.bias is not None:
                    expert1.bias.data = last_layer.bias.data.clone()
                    expert2.bias.data = last_layer.bias.data.clone()
            
            # Replace final layer with MixtureHead
            mixture_head = MixtureHead(expert1, expert2, num_classes, quantile, routing_mode)
            setattr(parent, attr_name, mixture_head)
        
        # Now handle routing mode - update the mixture head if needed
        if routing_mode == 'learned':
            # For learned routing, we need to replace with LearnedMixtureHead
            if hasattr(mixture_model, 'out_dim'):
                in_features = mixture_model.out_dim
            else:
                in_features = expert1.in_features
                
            learned_head = LearnedMixtureHead(
                expert1, expert2, num_classes, 
                in_features, gate_hidden_dim, quantile
            )
            
            if isinstance(mixture_model, FeatureExtractorWrapper):
                mixture_model.classifier = learned_head
            else:
                setattr(parent, attr_name, learned_head)
        
        # Wrap model with evidential activation that handles tuple outputs
        mixture_model = EDLWrapper(mixture_model, evidence_func)
        
        return mixture_model


# ============================================================
#  EDL Wrapper (FIXED for tuple outputs)
# ============================================================

class EDLWrapper(nn.Module):
    """Wrapper that applies evidence activation to model outputs."""

    def __init__(self, model: nn.Module, evidence_func: str = 'relu'):
        super().__init__()
        self.model = model
        self.evidence_func = evidence_func

    def _apply_evidence(self, logits):
        """Applies the chosen evidence activation."""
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

        # Case 1: MixtureEDL with learned routing returns (logits1, logits2, gate_probs)
        if isinstance(outputs, tuple) and len(outputs) == 3:
            out1, out2, gate_probs = outputs
            return self._apply_evidence(out1), self._apply_evidence(out2), gate_probs

        # Case 2: MixtureEDL with static routing returns (logits1, logits2)
        if isinstance(outputs, tuple) and len(outputs) == 2:
            out1, out2 = outputs
            return self._apply_evidence(out1), self._apply_evidence(out2)

        # Case 3: Standard EDL returns single logits tensor
        return self._apply_evidence(outputs)


# ============================================================
#  Mixture Head (FIXED to return both experts)
# ============================================================

class MixtureHead(nn.Module):
    """Mixture of Experts head for MixtureEDL with static routing."""
    
    def __init__(self, expert1, expert2, num_classes, quantile=0.5, routing_mode='static'):
        super().__init__()
        self.expert1 = expert1
        self.expert2 = expert2
        self.num_classes = num_classes
        self.quantile = quantile
        self.uncertainty_threshold = None
        self.routing_mode = routing_mode

    def forward(self, x):
        """
        Returns raw logits for both experts.
        Evidence activation is applied in EDLWrapper.
        """
        out1 = self.expert1(x)
        out2 = self.expert2(x)
        return out1, out2

    def set_threshold(self, uncertainty_values: torch.Tensor):
        self.uncertainty_threshold = torch.quantile(uncertainty_values, self.quantile)


class LearnedMixtureHead(nn.Module):
    """Mixture of Experts head with learned gating network."""
    
    def __init__(self, expert1, expert2, num_classes, feat_dim, gate_hidden_dim=128, quantile=0.5):
        super().__init__()
        self.expert1 = expert1
        self.expert2 = expert2
        self.num_classes = num_classes
        self.quantile = quantile
        self.routing_mode = 'learned'
        
        # Gating network
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(gate_hidden_dim, 2)  # 2 experts
        )
    
    def forward(self, x):
        """
        Returns raw logits for both experts and gating probabilities.
        Evidence activation is applied in EDLWrapper.
        """
        out1 = self.expert1(x)
        out2 = self.expert2(x)
        
        # Compute gating probabilities
        gate_logits = self.gate(x)
        gate_probs = torch.softmax(gate_logits, dim=1)
        
        return out1, out2, gate_probs