"""
Trainer for EDL and MixtureEDL models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Callable, Dict
from tqdm import tqdm
import numpy as np

from .utils import (
    compute_uncertainty, 
    evaluate_uncertainty_quality,
    expected_calibration_error,
    compute_routing_statistics
)


class EDLTrainer:
    """
    Trainer for EDL and MixtureEDL models.
    
    Handles training loop, validation, and metric tracking.
    """
    
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None,
        num_classes: Optional[int] = None
    ):
        """
        Args:
            model: EDL or MixtureEDL model
            loss_fn: Loss function (EDLLoss or MixtureEDLLoss)
            optimizer: Optimizer (if None, creates Adam with lr=0.001)
            device: Device to train on
            num_classes: Number of classes (auto-detected if not provided)
        """
        self.model = model
        self.loss_fn = loss_fn
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        if optimizer is None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        else:
            self.optimizer = optimizer
            
        self.num_classes = num_classes or loss_fn.num_classes
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_uncertainty': [],
            'val_uncertainty': [],
        }
        
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        verbose: bool = True,
        callbacks: Optional[list] = None
    ):
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            verbose: Whether to show progress bars
            callbacks: List of callback functions called after each epoch
        """
        for epoch in range(epochs):
            # Update epoch in loss function for annealing
            self.loss_fn.current_epoch = epoch
            if hasattr(self.loss_fn, 'edl_loss'):
                self.loss_fn.edl_loss.current_epoch = epoch
            
            # Training
            train_metrics = self._train_epoch(train_loader, epoch, verbose)
            
            # Validation
            if val_loader is not None:
                val_metrics = self._validate_epoch(val_loader, epoch, verbose)
            else:
                val_metrics = {}
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_uncertainty'].append(train_metrics['mean_uncertainty'])
            
            if val_loader is not None:
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['accuracy'])
                self.history['val_uncertainty'].append(val_metrics['mean_uncertainty'])
            
            # Print epoch summary
            if verbose:
                self._print_epoch_summary(epoch, train_metrics, val_metrics)
            
            # Callbacks
            if callbacks is not None:
                for callback in callbacks:
                    callback(epoch, train_metrics, val_metrics)
                    
        return self.history
    
    def _train_epoch(self, loader: DataLoader, epoch: int, verbose: bool) -> Dict:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        all_predictions = []
        all_targets = []
        all_uncertainties = []
        
        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Train]', disable=not verbose)
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            evidence = self.model(data)
            
            # Compute loss
            loss_dict = self.loss_fn(evidence, target, epoch)
            loss = loss_dict['loss']
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            
            with torch.no_grad():
                alpha = evidence + 1
                probs = alpha / alpha.sum(dim=1, keepdim=True)
                predictions = probs.argmax(dim=1)
                uncertainty = compute_uncertainty(evidence, self.num_classes)
                
                all_predictions.append(predictions.cpu())
                all_targets.append(target.cpu())
                all_uncertainties.append(uncertainty.cpu())
            
            # Update progress bar
            if verbose:
                pbar.set_postfix({
                    'loss': loss.item(),
                    'annealing': loss_dict.get('annealing_coef', 0.0)
                })
        
        # Compute epoch metrics
        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)
        all_uncertainties = torch.cat(all_uncertainties)
        
        accuracy = (all_predictions == all_targets).float().mean().item()
        mean_uncertainty = all_uncertainties.mean().item()
        
        return {
            'loss': total_loss / len(loader),
            'accuracy': accuracy,
            'mean_uncertainty': mean_uncertainty
        }
    
    def _validate_epoch(self, loader: DataLoader, epoch: int, verbose: bool) -> Dict:
        """Validate for one epoch."""
        self.model.eval()
        
        total_loss = 0
        all_predictions = []
        all_targets = []
        all_uncertainties = []
        all_evidence = []
        
        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Val]', disable=not verbose)
        
        with torch.no_grad():
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                evidence = self.model(data)
                
                # Compute loss
                loss_dict = self.loss_fn(evidence, target, epoch)
                loss = loss_dict['loss']
                
                total_loss += loss.item()
                
                # Track metrics
                alpha = evidence + 1
                probs = alpha / alpha.sum(dim=1, keepdim=True)
                predictions = probs.argmax(dim=1)
                uncertainty = compute_uncertainty(evidence, self.num_classes)
                
                all_predictions.append(predictions.cpu())
                all_targets.append(target.cpu())
                all_uncertainties.append(uncertainty.cpu())
                all_evidence.append(evidence.cpu())
        
        # Compute epoch metrics
        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)
        all_uncertainties = torch.cat(all_uncertainties)
        all_evidence = torch.cat(all_evidence)
        
        accuracy = (all_predictions == all_targets).float().mean().item()
        mean_uncertainty = all_uncertainties.mean().item()
        
        # Additional uncertainty quality metrics
        uncertainty_metrics = evaluate_uncertainty_quality(
            all_evidence, all_targets, self.num_classes
        )
        
        # ECE
        ece = expected_calibration_error(all_evidence, all_targets)
        
        return {
            'loss': total_loss / len(loader),
            'accuracy': accuracy,
            'mean_uncertainty': mean_uncertainty,
            'ece': ece,
            **uncertainty_metrics
        }
    
    def _print_epoch_summary(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Print summary of epoch."""
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"Uncertainty: {train_metrics['mean_uncertainty']:.4f}")
        
        if val_metrics:
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"Uncertainty: {val_metrics['mean_uncertainty']:.4f}")
            
            if 'uncertainty_separation' in val_metrics:
                print(f"          Uncertainty Sep: {val_metrics['uncertainty_separation']:.4f}, "
                      f"ECE: {val_metrics['ece']:.4f}")
    
    def evaluate(self, loader: DataLoader, verbose: bool = True) -> Dict:
        """
        Evaluate model on a dataset.
        
        Args:
            loader: Data loader
            verbose: Whether to show progress bar
            
        Returns:
            Dictionary of metrics
        """
        return self._validate_epoch(loader, 0, verbose)
    
    def predict(self, loader: DataLoader) -> Dict[str, torch.Tensor]:
        """
        Get predictions and uncertainties for a dataset.
        
        Args:
            loader: Data loader
            
        Returns:
            Dictionary with predictions, probabilities, uncertainties, and evidence
        """
        self.model.eval()
        
        all_evidence = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in tqdm(loader, desc='Predicting'):
                data = data.to(self.device)
                evidence = self.model(data)
                
                all_evidence.append(evidence.cpu())
                all_targets.append(target.cpu())
        
        all_evidence = torch.cat(all_evidence)
        all_targets = torch.cat(all_targets)
        
        # Compute derived quantities
        alpha = all_evidence + 1
        probs = alpha / alpha.sum(dim=1, keepdim=True)
        predictions = probs.argmax(dim=1)
        uncertainty = compute_uncertainty(all_evidence, self.num_classes)
        
        return {
            'evidence': all_evidence,
            'predictions': predictions,
            'probabilities': probs,
            'uncertainty': uncertainty,
            'targets': all_targets
        }


class MixtureEDLTrainer(EDLTrainer):
    """
    Trainer specifically for MixtureEDL models.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None,
        num_classes: Optional[int] = None
    ):
        super().__init__(model, loss_fn, optimizer, device, num_classes)

        self.history['routing_ratio'] = []
        self.history['expert1_acc'] = []
        self.history['expert2_acc'] = []

    def _train_epoch(self, loader, epoch, verbose):

        self.model.train()

        total_loss = 0
        all_predictions = []
        all_targets = []
        all_uncertainties = []

        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Train]', disable=not verbose)

        for data, target in pbar:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()

            # Forward pass: handle both static and learned routing
            outputs = self.model(data)
            
            # Check if learned routing (3 outputs) or static routing (2 outputs)
            if len(outputs) == 3:
                evidence1, evidence2, gate_probs = outputs
            else:
                evidence1, evidence2 = outputs
                gate_probs = None

            # Loss
            loss_dict = self.loss_fn(evidence1, evidence2, target, epoch, gate_probs=gate_probs)
            loss = loss_dict['loss']

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            # --- Metrics using expert-averaged evidence ---
            with torch.no_grad():
                combined = (evidence1 + evidence2) / 2

                alpha = combined + 1
                probs = alpha / alpha.sum(dim=1, keepdim=True)
                preds = probs.argmax(dim=1)
                uncert = compute_uncertainty(combined, self.num_classes)

                all_predictions.append(preds.cpu())
                all_targets.append(target.cpu())
                all_uncertainties.append(uncert.cpu())

            if verbose:
                pbar.set_postfix({
                    'loss': loss.item(),
                    'annealing': loss_dict.get('annealing_coef', 0.0)
                })

        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)
        all_uncertainties = torch.cat(all_uncertainties)

        accuracy = (all_predictions == all_targets).float().mean().item()
        mean_uncertainty = all_uncertainties.mean().item()

        return {
            'loss': total_loss / len(loader),
            'accuracy': accuracy,
            'mean_uncertainty': mean_uncertainty
        }

    def _validate_epoch(self, loader, epoch, verbose):

        self.model.eval()

        total_loss = 0
        all_e1 = []
        all_e2 = []
        all_targets = []

        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Val]', disable=not verbose)

        with torch.no_grad():
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)

                # Get both experts (handle both static and learned routing)
                outputs = self.model(data)
                if len(outputs) == 3:
                    evidence1, evidence2, gate_probs = outputs
                else:
                    evidence1, evidence2 = outputs
                    gate_probs = None

                loss_dict = self.loss_fn(evidence1, evidence2, target, epoch, gate_probs=gate_probs)
                total_loss += loss_dict['loss'].item()

                all_e1.append(evidence1.cpu())
                all_e2.append(evidence2.cpu())
                all_targets.append(target.cpu())

        all_e1 = torch.cat(all_e1)
        all_e2 = torch.cat(all_e2)
        all_targets = torch.cat(all_targets)

        # Combined for metrics
        combined = (all_e1 + all_e2) / 2

        alpha = combined + 1
        probs = alpha / alpha.sum(dim=1, keepdim=True)
        preds = probs.argmax(dim=1)

        accuracy = (preds == all_targets).float().mean().item()
        uncertainty = compute_uncertainty(combined, self.num_classes)
        mean_uncertainty = uncertainty.mean().item()

        # Routing stats using both experts
        routing_stats = compute_routing_statistics(
            all_e1, all_e2, all_targets,
            self.num_classes, self.loss_fn.quantile
        )

        uncertainty_metrics = evaluate_uncertainty_quality(
            combined, all_targets, self.num_classes
        )

        ece = expected_calibration_error(combined, all_targets)

        return {
            'loss': total_loss / len(loader),
            'accuracy': accuracy,
            'mean_uncertainty': mean_uncertainty,
            'ece': ece,
            **uncertainty_metrics,
            **routing_stats
        }
