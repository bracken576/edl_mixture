"""
Example: Basic EDL usage on MNIST dataset
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture import EDLConverter, EDLLoss, EDLTrainer, UncertaintyVisualizer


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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    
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
    
    # Convert to EDL
    print("\nConverting model to EDL...")
    edl_model = EDLConverter.convert(base_model, num_classes=num_classes, evidence_func='relu')
    print(f"Model converted successfully!")
    
    # Create loss function with warmup
    loss_fn = EDLLoss(
        num_classes=num_classes,
        annealing_step=10,  # KL weight reaches 1.0 at epoch 10
        loss_type='log'
    )
    
    # Create optimizer
    optimizer = torch.optim.Adam(edl_model.parameters(), lr=0.001)
    
    # Create trainer
    trainer = EDLTrainer(
        model=edl_model,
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
    
    # Visualization
    print("\nGenerating visualizations...")
    visualizer = UncertaintyVisualizer()
    
    # 1. Uncertainty distribution
    visualizer.plot_uncertainty_distribution(
        model=edl_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='edl_uncertainty_dist.png',
        title='EDL: Uncertainty Distribution'
    )
    
    # 2. Uncertainty vs Probability
    visualizer.plot_uncertainty_vs_probability(
        model=edl_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='edl_uncertainty_prob.png',
        title='EDL: Uncertainty vs Probability'
    )
    
    # 3. Calibration curve
    visualizer.plot_calibration_curve(
        model=edl_model,
        loader=test_loader,
        num_classes=num_classes,
        device=device,
        save_path='edl_calibration.png'
    )
    
    # 4. Training history
    visualizer.plot_training_history(
        history=trainer.history,
        save_path='edl_training_history.png'
    )
    
    print("\nVisualization saved!")
    
    # Save model
    torch.save(edl_model.state_dict(), 'edl_model.pth')
    print("\nModel saved to edl_model.pth")


if __name__ == '__main__':
    main()
