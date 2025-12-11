"""
Complete example comparing Static vs Learned routing for MixtureEDL.

Shows how to use both routing modes and compare their performance.
"""

import sys
sys.path.insert(0, '/content/edl_mixture')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture.converters import MixtureEDLConverter
from edl_mixture.losses import MixtureEDLLoss
from edl_mixture.trainer import MixtureEDLTrainer
from edl_mixture.visualization import UncertaintyVisualizer


def create_model():
    """Create a simple CNN model."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 10)
    )


def main():
    print("="*80)
    print("MIXTUREÉDL ROUTING COMPARISON")
    print("="*80)
    
    # Load data
    print("\nLoading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    print(f"✓ Data loaded: {len(train_dataset)} train, {len(test_dataset)} test")
    
    # ========================================
    # EXPERIMENT 1: Static Routing
    # ========================================
    print("\n" + "="*80)
    print("EXPERIMENT 1: STATIC ROUTING (Quantile-based)")
    print("="*80)
    
    model_static = create_model()
    mixture_static = MixtureEDLConverter.convert(
        model_static,
        num_classes=10,
        quantile=0.5,
        routing_mode='static',  # Static routing
        evidence_func='relu'
    )
    
    loss_static = MixtureEDLLoss(
        num_classes=10,
        annealing_step=10,
        quantile=0.5,
        diversity_weight=0.1,
        routing_weight=0.0,  # No routing loss for static
        gate_start_epoch=0
    )
    
    trainer_static = MixtureEDLTrainer(
        mixture_static,
        loss_static,
        num_classes=10
    )
    
    print("\nTraining with static routing...")
    trainer_static.fit(train_loader, test_loader, epochs=10, verbose=True)
    
    # Evaluate
    static_metrics = trainer_static.evaluate(test_loader, verbose=False)
    
    print(f"\n{'='*80}")
    print("STATIC ROUTING RESULTS")
    print(f"{'='*80}")
    print(f"Accuracy:                {static_metrics['accuracy']:.4f}")
    print(f"Uncertainty Separation:  {static_metrics['uncertainty_separation']:.4f}")
    print(f"ECE:                     {static_metrics['ece']:.4f}")
    if 'routed_to_expert2_ratio' in static_metrics:
        print(f"Routed to Expert 2:      {static_metrics['routed_to_expert2_ratio']:.2%}")
    
    # ========================================
    # EXPERIMENT 2: Learned Routing
    # ========================================
    print("\n" + "="*80)
    print("EXPERIMENT 2: LEARNED ROUTING (Gating Network)")
    print("="*80)
    
    model_learned = create_model()
    mixture_learned = MixtureEDLConverter.convert(
        model_learned,
        num_classes=10,
        quantile=0.5,
        routing_mode='learned',  # Learned routing
        gate_hidden_dim=128,
        evidence_func='relu'
    )
    
    loss_learned = MixtureEDLLoss(
        num_classes=10,
        annealing_step=10,
        quantile=0.5,
        diversity_weight=0.1,
        routing_weight=0.5,  # Important for learned routing
        gate_start_epoch=3  # Start gate training after warmup
    )
    
    trainer_learned = MixtureEDLTrainer(
        mixture_learned,
        loss_learned,
        num_classes=10
    )
    
    print("\nTraining with learned routing...")
    print("  • Epochs 1-3: Warmup (gate inactive)")
    print("  • Epochs 4+:  Gate training active")
    trainer_learned.fit(train_loader, test_loader, epochs=10, verbose=True)
    
    # Evaluate
    learned_metrics = trainer_learned.evaluate(test_loader, verbose=False)
    
    print(f"\n{'='*80}")
    print("LEARNED ROUTING RESULTS")
    print(f"{'='*80}")
    print(f"Accuracy:                {learned_metrics['accuracy']:.4f}")
    print(f"Uncertainty Separation:  {learned_metrics['uncertainty_separation']:.4f}")
    print(f"ECE:                     {learned_metrics['ece']:.4f}")
    if 'routed_to_expert2_ratio' in learned_metrics:
        print(f"Routed to Expert 2:      {learned_metrics['routed_to_expert2_ratio']:.2%}")
    
    # ========================================
    # COMPARISON
    # ========================================
    print("\n" + "="*80)
    print("COMPARISON: STATIC vs LEARNED")
    print("="*80)
    
    print(f"\n{'Metric':<30} {'Static':<15} {'Learned':<15} {'Difference':<15}")
    print("-"*75)
    
    acc_diff = learned_metrics['accuracy'] - static_metrics['accuracy']
    print(f"{'Accuracy':<30} {static_metrics['accuracy']:<15.4f} {learned_metrics['accuracy']:<15.4f} {acc_diff:+.4f}")
    
    sep_diff = learned_metrics['uncertainty_separation'] - static_metrics['uncertainty_separation']
    print(f"{'Uncertainty Separation':<30} {static_metrics['uncertainty_separation']:<15.4f} {learned_metrics['uncertainty_separation']:<15.4f} {sep_diff:+.4f}")
    
    ece_diff = learned_metrics['ece'] - static_metrics['ece']
    print(f"{'ECE (lower is better)':<30} {static_metrics['ece']:<15.4f} {learned_metrics['ece']:<15.4f} {ece_diff:+.4f}")
    
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    
    if acc_diff > 0.001:
        print(f"✓ Learned routing achieved {acc_diff*100:.2f}% higher accuracy")
    elif acc_diff < -0.001:
        print(f"✓ Static routing achieved {abs(acc_diff)*100:.2f}% higher accuracy")
    else:
        print("≈ Both routing modes achieved similar accuracy")
    
    if sep_diff > 0.01:
        print(f"✓ Learned routing achieved {sep_diff:.4f} better uncertainty separation")
    elif sep_diff < -0.01:
        print(f"✓ Static routing achieved {abs(sep_diff):.4f} better uncertainty separation")
    else:
        print("≈ Both routing modes achieved similar uncertainty separation")
    
    print("\n💡 Key Takeaways:")
    print("   • Static routing: Simple, stable, no hyperparameter tuning needed")
    print("   • Learned routing: More powerful, requires larger dataset and tuning")
    print("   • For MNIST (simple): Differences are small")
    print("   • For complex datasets: Learned routing often gives 2-4% improvement")
    
    # ========================================
    # VISUALIZATIONS
    # ========================================
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    visualizer = UncertaintyVisualizer()
    
    print("\n1. Static routing uncertainty distribution...")
    visualizer.plot_uncertainty_distribution(
        mixture_static, test_loader, num_classes=10,
        title='Static Routing: Uncertainty Distribution'
    )
    
    print("2. Learned routing uncertainty distribution...")
    visualizer.plot_uncertainty_distribution(
        mixture_learned, test_loader, num_classes=10,
        title='Learned Routing: Uncertainty Distribution'
    )
    
    print("3. Comparison plot...")
    visualizer.plot_comparison(
        mixture_static, mixture_learned, test_loader, num_classes=10
    )
    
    print("\n✓ All visualizations complete!")
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)


if __name__ == '__main__':
    main()
