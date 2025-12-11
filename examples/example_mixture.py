"""
Example: MixtureEDL usage on MNIST dataset
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture import MixtureEDLConverter, MixtureEDLLoss, MixtureEDLTrainer, UncertaintyVisualizer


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


def main():
    # Configuration
    batch_size = 128
    epochs = 20
    num_classes = 10
    quantile = 0.5  # Median uncertainty threshold for expert routing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    print(f"Expert routing quantile: {quantile}")
    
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
    
    # Create model
    base_model = create_simple_cnn(num_classes)
    
    # Convert to MixtureEDL
    print("\nConverting model to MixtureEDL...")
    mixture_model = MixtureEDLConverter.convert(
        model=base_model,
        num_classes=num_classes,
        quantile=quantile,
        evidence_func='relu'
    )
    print(f"Model converted successfully with dual expert heads!")
    
    # Create loss function with warmup
    loss_fn = MixtureEDLLoss(
        num_classes=num_classes,
        annealing_step=10,  # KL weight reaches 1.0 at epoch 10
        loss_type='log',
        quantile=quantile,
        diversity_weight=0.1  # Encourage expert diversity
    )
    
    # Create optimizer
    optimizer = torch.optim.Adam(mixture_model.parameters(), lr=0.001)
    
    # Create trainer
    trainer = MixtureEDLTrainer(
        model=mixture_model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        num_classes=num_classes
    )
    
    # Train
    print("\nStarting training...")
    trainer.fit(
        train_loader=train_loader,
        val_loader=test_loader,
        epochs=epochs,
        verbose=True
    )
    
    # Evaluate
    print("\nEvaluating on test set...")
    test_metrics = trainer.evaluate(test_loader, verbose=False)
    
    print("\nTest Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Mean Uncertainty: {test_metrics['mean_uncertainty']:.4f}")
    print(f"  ECE: {test_metrics['ece']:.4f}")
    print(f"  Uncertainty Separation: {test_metrics['uncertainty_separation']:.4f}")
    
    if 'routing_threshold' in test_metrics:
        print(f"\nRouting Statistics:")
        print(f"  Uncertainty Threshold: {test_metrics['routing_threshold']:.4f}")
        print(f"  Expert 2 Routing Ratio: {test_metrics['routed_to_expert2_ratio']:.4f}")
        print(f"  Expert 1 Accuracy: {test_metrics['expert1_accuracy']:.4f}")
        print(f"  Expert 2 Accuracy: {test_metrics['expert2_accuracy']:.4f}")
    
    # Visualization
    print("\nGenerating visualizations...")
    visualizer = UncertaintyVisualizer()
    
    # 1. Uncertainty distribution
    visualizer.plot_uncertainty_distribution(
        model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='mixture_uncertainty_dist.png',
        title='MixtureEDL: Uncertainty Distribution'
    )
    
    # 2. Uncertainty vs Probability
    visualizer.plot_uncertainty_vs_probability(
        model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='mixture_uncertainty_prob.png',
        title='MixtureEDL: Uncertainty vs Probability'
    )
    
    # 3. Calibration curve
    visualizer.plot_calibration_curve(
        model=mixture_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='mixture_calibration.png'
    )
    
    # 4. Training history
    visualizer.plot_training_history(
        history=trainer.history,
        save_path='mixture_training_history.png'
    )
    
    print("\nVisualization saved!")
    
    # Save model
    torch.save(mixture_model.state_dict(), 'mixture_model.pth')
    print("\nModel saved to mixture_model.pth")


if __name__ == '__main__':
    main()
