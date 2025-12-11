"""
Visualization tools for EDL and MixtureEDL.

Provides comprehensive plotting for uncertainty analysis and comparison.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Tuple, List
from pathlib import Path

from .utils import compute_uncertainty, compute_probability


class UncertaintyVisualizer:
    """
    Comprehensive visualization for EDL and MixtureEDL models.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8-darkgrid', figsize: Tuple[int, int] = (10, 6)):
        """
        Args:
            style: Matplotlib style
            figsize: Default figure size
        """
        self.style = style
        self.figsize = figsize
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_uncertainty_distribution(
        self,
        model: torch.nn.Module,
        loader: torch.utils.data.DataLoader,
        num_classes: int,
        device: Optional[torch.device] = None,
        save_path: Optional[str] = None,
        title: Optional[str] = None
    ):
        """
        Plot uncertainty distributions for correct vs incorrect predictions.
        
        Args:
            model: Trained model
            loader: Data loader
            num_classes: Number of classes
            device: Device to use
            save_path: Path to save figure
            title: Custom title
        """
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        uncertainties_correct = []
        uncertainties_incorrect = []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                
                # Handle different output formats
                if isinstance(outputs, tuple):
                    # MixtureEDL: (evidence1, evidence2) or (evidence1, evidence2, gate_probs)
                    evidence1, evidence2 = outputs[0], outputs[1]
                    # Use average of both experts for visualization
                    evidence = (evidence1 + evidence2) / 2
                else:
                    # Standard EDL: single evidence tensor
                    evidence = outputs
                
                # Get predictions and uncertainty
                probs = compute_probability(evidence)
                predictions = probs.argmax(dim=1)
                uncertainty = compute_uncertainty(evidence, num_classes).squeeze()
                
                # Separate by correctness
                correct_mask = (predictions == target)
                uncertainties_correct.extend(uncertainty[correct_mask].cpu().numpy())
                uncertainties_incorrect.extend(uncertainty[~correct_mask].cpu().numpy())
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot distributions
        if len(uncertainties_correct) > 0:
            ax.hist(uncertainties_correct, bins=50, alpha=0.6, label='Correct', 
                   color='green', density=True, edgecolor='black')
        
        if len(uncertainties_incorrect) > 0:
            ax.hist(uncertainties_incorrect, bins=50, alpha=0.6, label='Incorrect', 
                   color='red', density=True, edgecolor='black')
        
        ax.set_xlabel('Uncertainty', fontsize=12, fontweight='bold')
        ax.set_ylabel('Density', fontsize=12, fontweight='bold')
        
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        else:
            ax.set_title('Uncertainty Distribution: Correct vs Incorrect Predictions', 
                        fontsize=14, fontweight='bold')
        
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Add statistics text
        if len(uncertainties_correct) > 0 and len(uncertainties_incorrect) > 0:
            mean_correct = np.mean(uncertainties_correct)
            mean_incorrect = np.mean(uncertainties_incorrect)
            separation = mean_incorrect - mean_correct
            
            stats_text = f'Mean Uncertainty:\nCorrect: {mean_correct:.4f}\nIncorrect: {mean_incorrect:.4f}\nSeparation: {separation:.4f}'
            ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_uncertainty_vs_probability(
        self,
        model: torch.nn.Module,
        loader: torch.utils.data.DataLoader,
        num_classes: int,
        device: Optional[torch.device] = None,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
        plot_class: Optional[int] = None
    ):
        """
        Plot uncertainty vs probability for a specific class.
        
        Args:
            model: Trained model
            loader: Data loader
            num_classes: Number of classes
            device: Device to use
            save_path: Path to save figure
            title: Custom title
            plot_class: Which class to plot (if None, uses max probability)
        """
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        uncertainties = []
        probabilities = []
        correctness = []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                
                # Handle different output formats
                if isinstance(outputs, tuple):
                    # MixtureEDL: (evidence1, evidence2) or (evidence1, evidence2, gate_probs)
                    evidence1, evidence2 = outputs[0], outputs[1]
                    # Use average of both experts for visualization
                    evidence = (evidence1 + evidence2) / 2
                else:
                    # Standard EDL: single evidence tensor
                    evidence = outputs
                
                # Get predictions and uncertainty
                probs = compute_probability(evidence)
                uncertainty = compute_uncertainty(evidence, num_classes).squeeze()
                
                if plot_class is not None:
                    prob = probs[:, plot_class]
                else:
                    prob = probs.max(dim=1)[0]
                
                predictions = probs.argmax(dim=1)
                correct = (predictions == target).float()
                
                uncertainties.extend(uncertainty.cpu().numpy())
                probabilities.extend(prob.cpu().numpy())
                correctness.extend(correct.cpu().numpy())
        
        uncertainties = np.array(uncertainties)
        probabilities = np.array(probabilities)
        correctness = np.array(correctness)
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Scatter plot with different colors for correct/incorrect
        correct_mask = correctness == 1
        
        ax.scatter(probabilities[correct_mask], uncertainties[correct_mask],
                  alpha=0.5, s=20, c='green', label='Correct', edgecolors='none')
        ax.scatter(probabilities[~correct_mask], uncertainties[~correct_mask],
                  alpha=0.5, s=20, c='red', label='Incorrect', edgecolors='none')
        
        ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
        ax.set_ylabel('Uncertainty', fontsize=12, fontweight='bold')
        
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        else:
            class_str = f' (Class {plot_class})' if plot_class is not None else ' (Max)'
            ax.set_title(f'Uncertainty vs Probability{class_str}', 
                        fontsize=14, fontweight='bold')
        
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_comparison(
        self,
        edl_model: torch.nn.Module,
        mixture_model: torch.nn.Module,
        loader: torch.utils.data.DataLoader,
        num_classes: int,
        device: Optional[torch.device] = None,
        save_path: Optional[str] = None
    ):
        """
        Create comprehensive comparison plot between EDL and MixtureEDL.
        
        Args:
            edl_model: Standard EDL model
            mixture_model: MixtureEDL model
            loader: Data loader
            num_classes: Number of classes
            device: Device to use
            save_path: Path to save figure
        """
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        edl_model.to(device)
        mixture_model.to(device)
        edl_model.eval()
        mixture_model.eval()
        
        # Collect data
        edl_data = self._collect_predictions(edl_model, loader, num_classes, device)
        mixture_data = self._collect_predictions(mixture_model, loader, num_classes, device)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # 1. Uncertainty distributions comparison
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_uncertainty_comparison_subplot(ax1, edl_data, mixture_data)
        
        # 2. EDL uncertainty distribution (correct vs incorrect)
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_correct_incorrect_subplot(ax2, edl_data, 'EDL')
        
        # 3. MixtureEDL uncertainty distribution (correct vs incorrect)
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_correct_incorrect_subplot(ax3, mixture_data, 'MixtureEDL')
        
        # 4. EDL uncertainty vs probability
        ax4 = fig.add_subplot(gs[2, 0])
        self._plot_uncertainty_prob_subplot(ax4, edl_data, 'EDL')
        
        # 5. MixtureEDL uncertainty vs probability
        ax5 = fig.add_subplot(gs[2, 1])
        self._plot_uncertainty_prob_subplot(ax5, mixture_data, 'MixtureEDL')
        
        # Overall title
        fig.suptitle('EDL vs MixtureEDL Comparison', fontsize=16, fontweight='bold', y=0.995)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _collect_predictions(
        self,
        model: torch.nn.Module,
        loader: torch.utils.data.DataLoader,
        num_classes: int,
        device: torch.device
    ) -> dict:
        """Collect predictions and uncertainties from a model."""
        uncertainties = []
        probabilities = []
        correctness = []
        max_probs = []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                
                # Handle different output formats
                if isinstance(outputs, tuple):
                    # MixtureEDL: (evidence1, evidence2) or (evidence1, evidence2, gate_probs)
                    evidence1, evidence2 = outputs[0], outputs[1]
                    # Use average of both experts for visualization
                    evidence = (evidence1 + evidence2) / 2
                else:
                    # Standard EDL: single evidence tensor
                    evidence = outputs
                
                probs = compute_probability(evidence)
                uncertainty = compute_uncertainty(evidence, num_classes).squeeze()
                predictions = probs.argmax(dim=1)
                correct = (predictions == target).float()
                max_prob = probs.max(dim=1)[0]
                
                uncertainties.extend(uncertainty.cpu().numpy())
                probabilities.append(probs.cpu().numpy())
                correctness.extend(correct.cpu().numpy())
                max_probs.extend(max_prob.cpu().numpy())
        
        uncertainties = np.array(uncertainties)
        probabilities = np.vstack(probabilities)
        correctness = np.array(correctness)
        max_probs = np.array(max_probs)
        
        return {
            'uncertainties': uncertainties,
            'probabilities': probabilities,
            'correctness': correctness,
            'max_probs': max_probs
        }
    
    def _plot_uncertainty_comparison_subplot(self, ax, edl_data, mixture_data):
        """Plot uncertainty distribution comparison."""
        ax.hist(edl_data['uncertainties'], bins=50, alpha=0.5, label='EDL',
               color='blue', density=True, edgecolor='black')
        ax.hist(mixture_data['uncertainties'], bins=50, alpha=0.5, label='MixtureEDL',
               color='orange', density=True, edgecolor='black')
        
        ax.set_xlabel('Uncertainty', fontsize=11, fontweight='bold')
        ax.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax.set_title('Overall Uncertainty Distribution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        stats_text = (f'EDL: μ={np.mean(edl_data["uncertainties"]):.4f}, '
                     f'σ={np.std(edl_data["uncertainties"]):.4f}\n'
                     f'Mixture: μ={np.mean(mixture_data["uncertainties"]):.4f}, '
                     f'σ={np.std(mixture_data["uncertainties"]):.4f}')
        ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
               verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               fontsize=9)
    
    def _plot_correct_incorrect_subplot(self, ax, data, model_name):
        """Plot correct vs incorrect uncertainty distribution."""
        correct_mask = data['correctness'] == 1
        uncertainties_correct = data['uncertainties'][correct_mask]
        uncertainties_incorrect = data['uncertainties'][~correct_mask]
        
        if len(uncertainties_correct) > 0:
            ax.hist(uncertainties_correct, bins=40, alpha=0.6, label='Correct',
                   color='green', density=True, edgecolor='black')
        
        if len(uncertainties_incorrect) > 0:
            ax.hist(uncertainties_incorrect, bins=40, alpha=0.6, label='Incorrect',
                   color='red', density=True, edgecolor='black')
        
        ax.set_xlabel('Uncertainty', fontsize=11, fontweight='bold')
        ax.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax.set_title(f'{model_name}: Correct vs Incorrect', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Add separation metric
        if len(uncertainties_correct) > 0 and len(uncertainties_incorrect) > 0:
            separation = np.mean(uncertainties_incorrect) - np.mean(uncertainties_correct)
            ax.text(0.98, 0.97, f'Separation: {separation:.4f}',
                   transform=ax.transAxes, verticalalignment='top',
                   horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=9)
    
    def _plot_uncertainty_prob_subplot(self, ax, data, model_name):
        """Plot uncertainty vs probability."""
        correct_mask = data['correctness'] == 1
        
        ax.scatter(data['max_probs'][correct_mask], data['uncertainties'][correct_mask],
                  alpha=0.4, s=15, c='green', label='Correct', edgecolors='none')
        ax.scatter(data['max_probs'][~correct_mask], data['uncertainties'][~correct_mask],
                  alpha=0.4, s=15, c='red', label='Incorrect', edgecolors='none')
        
        ax.set_xlabel('Max Probability', fontsize=11, fontweight='bold')
        ax.set_ylabel('Uncertainty', fontsize=11, fontweight='bold')
        ax.set_title(f'{model_name}: Uncertainty vs Probability', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    def plot_calibration_curve(
        self,
        model: torch.nn.Module,
        loader: torch.utils.data.DataLoader,
        num_classes: int,
        device: Optional[torch.device] = None,
        save_path: Optional[str] = None,
        n_bins: int = 10
    ):
        """
        Plot calibration curve (reliability diagram).
        
        Args:
            model: Trained model
            loader: Data loader
            num_classes: Number of classes
            device: Device to use
            save_path: Path to save figure
            n_bins: Number of calibration bins
        """
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        confidences = []
        accuracies_list = []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                
                # Handle different output formats
                if isinstance(outputs, tuple):
                    # MixtureEDL: (evidence1, evidence2) or (evidence1, evidence2, gate_probs)
                    evidence1, evidence2 = outputs[0], outputs[1]
                    # Use average of both experts for visualization
                    evidence = (evidence1 + evidence2) / 2
                else:
                    # Standard EDL: single evidence tensor
                    evidence = outputs
                
                probs = compute_probability(evidence)
                confidence = probs.max(dim=1)[0]
                predictions = probs.argmax(dim=1)
                accuracy = (predictions == target).float()
                
                confidences.extend(confidence.cpu().numpy())
                accuracies_list.extend(accuracy.cpu().numpy())
        
        confidences = np.array(confidences)
        accuracies_list = np.array(accuracies_list)
        
        # Create bins
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        bin_accuracies = []
        bin_confidences = []
        bin_counts = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            if in_bin.sum() > 0:
                bin_accuracies.append(accuracies_list[in_bin].mean())
                bin_confidences.append(confidences[in_bin].mean())
                bin_counts.append(in_bin.sum())
            else:
                bin_accuracies.append(0)
                bin_confidences.append((bin_lower + bin_upper) / 2)
                bin_counts.append(0)
        
        # Plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
        
        # Actual calibration
        ax.plot(bin_confidences, bin_accuracies, 'o-', label='Model Calibration',
               linewidth=2, markersize=8)
        
        # Bar chart showing sample distribution
        ax2 = ax.twinx()
        ax2.bar(bin_confidences, bin_counts, alpha=0.3, width=0.08, color='gray',
               label='Sample Count')
        ax2.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Confidence', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Calibration Curve (Reliability Diagram)', fontsize=14, fontweight='bold')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.legend(loc='upper left', fontsize=10)
        ax2.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_history(
        self,
        history: dict,
        save_path: Optional[str] = None
    ):
        """
        Plot training history.
        
        Args:
            history: Training history dictionary from trainer
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss
        ax = axes[0, 0]
        ax.plot(history['train_loss'], label='Train', linewidth=2)
        if 'val_loss' in history and len(history['val_loss']) > 0:
            ax.plot(history['val_loss'], label='Validation', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
        ax.set_title('Training Loss', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Accuracy
        ax = axes[0, 1]
        ax.plot(history['train_acc'], label='Train', linewidth=2)
        if 'val_acc' in history and len(history['val_acc']) > 0:
            ax.plot(history['val_acc'], label='Validation', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Training Accuracy', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Uncertainty
        ax = axes[1, 0]
        ax.plot(history['train_uncertainty'], label='Train', linewidth=2)
        if 'val_uncertainty' in history and len(history['val_uncertainty']) > 0:
            ax.plot(history['val_uncertainty'], label='Validation', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.set_ylabel('Mean Uncertainty', fontsize=11, fontweight='bold')
        ax.set_title('Mean Uncertainty', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Additional metrics (if available)
        ax = axes[1, 1]
        if 'routing_ratio' in history and len(history['routing_ratio']) > 0:
            ax.plot(history['routing_ratio'], label='Routing Ratio', linewidth=2)
            ax.set_ylabel('Routing Ratio', fontsize=11, fontweight='bold')
            ax.set_title('Expert Routing', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
