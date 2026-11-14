"""
Example: Compare EDL and MixtureEDL on MNIST dataset
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture import (
    EDLConverter, 
    MixtureEDLConverter, 
    EDLLoss, 
    MixtureEDLLoss,
    EDLTrainer,
    MixtureEDLTrainer,
    UncertaintyVisualizer
)


def create_simple_cnn(num_classes=10):
    """Create a simple CNN for MNIST."""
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
        nn.Linear(128, num_classes)
    )


def train_model(model, loss_fn, trainer_class, train_loader, test_loader, epochs, device, model_name):
    """Train a model and return metrics."""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print('='*60)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    trainer = trainer_class(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        num_classes=10
    )
    
    # Train
    trainer.fit(
        train_loader=train_loader,
        val_loader=test_loader,
        epochs=epochs,
        verbose=True
    )
    
    # Evaluate
    test_metrics = trainer.evaluate(test_loader, verbose=False)
    
    print(f"\n{model_name} Test Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Mean Uncertainty: {test_metrics['mean_uncertainty']:.4f}")
    print(f"  ECE: {test_metrics['ece']:.4f}")
    print(f"  Uncertainty Separation: {test_metrics['uncertainty_separation']:.4f}")
    
    return model, trainer, test_metrics


def main():
    # Configuration
    batch_size = 128
    epochs = 20
    num_classes = 10
    quantile = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    
    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")
    
    # ============================================================
    # Train EDL Model
    # ============================================================
    
    base_model_edl = create_simple_cnn(num_classes)
    edl_model = EDLConverter.convert(base_model_edl, num_classes=num_classes, evidence_func='relu')
    
    edl_loss_fn = EDLLoss(
        num_classes=num_classes,
        annealing_step=10,
        loss_type='log'
    )
    
    edl_model, edl_trainer, edl_metrics = train_model(
        model=edl_model,
        loss_fn=edl_loss_fn,
        trainer_class=EDLTrainer,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=epochs,
        device=device,
        model_name="EDL"
    )
    
    # ============================================================
    # Train MixtureEDL Model
    # ============================================================
    
    base_model_mixture = create_simple_cnn(num_classes)
    mixture_model = MixtureEDLConverter.convert(
        model=base_model_mixture,
        num_classes=num_classes,
        quantile=quantile,
        evidence_func='relu',
        copy_weights=False,
    )
    
    mixture_loss_fn = MixtureEDLLoss(
        num_classes=num_classes,
        annealing_step=10,
        loss_type='log',
        quantile=quantile,
        diversity_weight=0.1
    )
    
    mixture_model, mixture_trainer, mixture_metrics = train_model(
        model=mixture_model,
        loss_fn=mixture_loss_fn,
        trainer_class=MixtureEDLTrainer,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=epochs,
        device=device,
        model_name="MixtureEDL"
    )
    
    # ============================================================
    # Compare Results
    # ============================================================
    
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    print("\nAccuracy:")
    print(f"  EDL:        {edl_metrics['accuracy']:.4f}")
    print(f"  MixtureEDL: {mixture_metrics['accuracy']:.4f}")
    print(f"  Difference: {(mixture_metrics['accuracy'] - edl_metrics['accuracy']):.4f}")
    
    print("\nUncertainty Separation (Incorrect - Correct):")
    print(f"  EDL:        {edl_metrics['uncertainty_separation']:.4f}")
    print(f"  MixtureEDL: {mixture_metrics['uncertainty_separation']:.4f}")
    print(f"  Difference: {(mixture_metrics['uncertainty_separation'] - edl_metrics['uncertainty_separation']):.4f}")
    
    print("\nExpected Calibration Error (ECE):")
    print(f"  EDL:        {edl_metrics['ece']:.4f}")
    print(f"  MixtureEDL: {mixture_metrics['ece']:.4f}")
    print(f"  Difference: {(mixture_metrics['ece'] - edl_metrics['ece']):.4f}")
    
    # ============================================================
    # Comprehensive Visualization
    # ============================================================
    
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    visualizer = UncertaintyVisualizer()
    
    # 1. Comprehensive comparison plot
    print("\nCreating comprehensive comparison plot...")
    visualizer.plot_comparison(
        edl_model=edl_model,
        mixture_model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_comprehensive.png'
    )
    print("  ✓ Saved: comparison_comprehensive.png")
    
    # 2. Individual uncertainty distributions
    print("\nCreating individual uncertainty distribution plots...")
    visualizer.plot_uncertainty_distribution(
        model=edl_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_edl_dist.png',
        title='EDL: Uncertainty Distribution'
    )
    print("  ✓ Saved: comparison_edl_dist.png")
    
    visualizer.plot_uncertainty_distribution(
        model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_mixture_dist.png',
        title='MixtureEDL: Uncertainty Distribution'
    )
    print("  ✓ Saved: comparison_mixture_dist.png")
    
    # 3. Uncertainty vs Probability
    print("\nCreating uncertainty vs probability plots...")
    visualizer.plot_uncertainty_vs_probability(
        model=edl_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_edl_prob.png',
        title='EDL: Uncertainty vs Probability'
    )
    print("  ✓ Saved: comparison_edl_prob.png")
    
    visualizer.plot_uncertainty_vs_probability(
        model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_mixture_prob.png',
        title='MixtureEDL: Uncertainty vs Probability'
    )
    print("  ✓ Saved: comparison_mixture_prob.png")
    
    # 4. Calibration curves
    print("\nCreating calibration curves...")
    visualizer.plot_calibration_curve(
        model=edl_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_edl_calibration.png'
    )
    print("  ✓ Saved: comparison_edl_calibration.png")
    
    visualizer.plot_calibration_curve(
        model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='comparison_mixture_calibration.png'
    )
    print("  ✓ Saved: comparison_mixture_calibration.png")
    
    # 5. Training histories
    print("\nCreating training history plots...")
    visualizer.plot_training_history(
        history=edl_trainer.history,
        save_path='comparison_edl_history.png'
    )
    print("  ✓ Saved: comparison_edl_history.png")
    
    visualizer.plot_training_history(
        history=mixture_trainer.history,
        save_path='comparison_mixture_history.png'
    )
    print("  ✓ Saved: comparison_mixture_history.png")
    
    # Save models
    print("\n" + "="*60)
    print("SAVING MODELS")
    print("="*60)
    torch.save(edl_model.state_dict(), 'comparison_edl_model.pth')
    print("  ✓ Saved: comparison_edl_model.pth")
    
    torch.save(mixture_model.state_dict(), 'comparison_mixture_model.pth')
    print("  ✓ Saved: comparison_mixture_model.pth")
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE!")
    print("="*60)


if __name__ == '__main__':
    main()
