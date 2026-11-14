"""
Example: MixtureEDL usage on MNIST dataset with N experts.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture import MixtureEDLConverter, MixtureEDLLoss, MixtureEDLTrainer, UncertaintyVisualizer


def create_simple_cnn(num_classes=10):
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
    batch_size = 128
    epochs = 20
    num_classes = 10
    num_experts = 3       # <-- Now configurable! Try 2, 3, 4, 5...
    quantile = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    print(f"Number of experts: {num_experts}")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Convert to MixtureEDL with N experts
    base_model = create_simple_cnn(num_classes)
    mixture_model = MixtureEDLConverter.convert(
        model=base_model,
        num_classes=num_classes,
        num_experts=num_experts,
        quantile=quantile,
        evidence_func='relu',
        copy_weights=False,   # independent expert init (copies never diverge under static routing)
    )
    
    loss_fn = MixtureEDLLoss(
        num_classes=num_classes,
        num_experts=num_experts,
        annealing_step=10,
        quantile=quantile,
        diversity_weight=0.1
    )
    
    optimizer = torch.optim.Adam(mixture_model.parameters(), lr=0.001)
    trainer = MixtureEDLTrainer(
        model=mixture_model, loss_fn=loss_fn,
        optimizer=optimizer, device=device, num_classes=num_classes
    )
    
    print("\nStarting training...")
    trainer.fit(train_loader=train_loader, val_loader=test_loader, epochs=epochs)
    
    test_metrics = trainer.evaluate(test_loader, verbose=False)
    print(f"\nTest Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"ECE: {test_metrics['ece']:.4f}")
    print(f"Uncertainty Separation: {test_metrics['uncertainty_separation']:.4f}")
    
    for i in range(num_experts):
        key = f'expert{i}_overall_accuracy'
        if key in test_metrics:
            print(f"Expert {i} Accuracy: {test_metrics[key]:.4f}")


if __name__ == '__main__':
    main()
