"""
Complete example comparing Static vs Learned routing for MixtureEDL with N experts.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture.converters import MixtureEDLConverter
from edl_mixture.losses import MixtureEDLLoss
from edl_mixture.trainer import MixtureEDLTrainer
from edl_mixture.visualization import UncertaintyVisualizer


def create_model():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 10)
    )


def main():
    num_experts = 3  # Try different values!
    
    print("=" * 80)
    print(f"MIXTURE EDL ROUTING COMPARISON ({num_experts} experts)")
    print("=" * 80)
    
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Static Routing
    print("\n--- STATIC ROUTING ---")
    model_static = create_model()
    mixture_static = MixtureEDLConverter.convert(
        model_static, num_classes=10, num_experts=num_experts,
        routing_mode='static', evidence_func='relu',
        copy_weights=False,
    )
    loss_static = MixtureEDLLoss(
        num_classes=10, num_experts=num_experts, annealing_step=10,
        diversity_weight=0.1, routing_weight=0.0
    )
    trainer_static = MixtureEDLTrainer(mixture_static, loss_static, num_classes=10)
    trainer_static.fit(train_loader, test_loader, epochs=10, verbose=True)
    static_metrics = trainer_static.evaluate(test_loader, verbose=False)
    
    # Learned Routing
    print("\n--- LEARNED ROUTING ---")
    model_learned = create_model()
    mixture_learned = MixtureEDLConverter.convert(
        model_learned, num_classes=10, num_experts=num_experts,
        routing_mode='learned', gate_hidden_dim=128, evidence_func='relu',
        copy_weights=False,
    )
    loss_learned = MixtureEDLLoss(
        num_classes=10, num_experts=num_experts, annealing_step=10,
        diversity_weight=0.1, routing_weight=0.5, gate_start_epoch=3
    )
    trainer_learned = MixtureEDLTrainer(mixture_learned, loss_learned, num_classes=10)
    trainer_learned.fit(train_loader, test_loader, epochs=10, verbose=True)
    learned_metrics = trainer_learned.evaluate(test_loader, verbose=False)
    
    # Comparison
    print(f"\n{'Metric':<30} {'Static':<15} {'Learned':<15} {'Diff':<15}")
    print("-" * 75)
    for key, label in [('accuracy', 'Accuracy'), ('uncertainty_separation', 'Uncertainty Sep'), ('ece', 'ECE')]:
        s, l = static_metrics[key], learned_metrics[key]
        print(f"{label:<30} {s:<15.4f} {l:<15.4f} {l - s:+.4f}")


if __name__ == '__main__':
    main()
