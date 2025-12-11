# EDL-Mixture Quick Start Guide

## Installation

1. Clone or download the repository
2. Install the package:

```bash
cd edl_mixture
pip install -e .
```

Or install dependencies manually:

```bash
pip install -r requirements.txt
```

## Quick Examples

### 1. Convert Your Model to EDL (5 lines!)

```python
from edl_mixture import EDLConverter, EDLLoss, EDLTrainer

# Your existing model
model = YourModel(num_classes=10)

# Convert to EDL
edl_model = EDLConverter.convert(model, num_classes=10)

# Create loss with warmup
loss_fn = EDLLoss(num_classes=10, annealing_step=10)

# Train!
trainer = EDLTrainer(edl_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20)
```

### 2. Convert to MixtureEDL

```python
from edl_mixture import MixtureEDLConverter, MixtureEDLLoss

# Convert to MixtureEDL with 50th percentile routing
mixture_model = MixtureEDLConverter.convert(
    model, 
    num_classes=10,
    quantile=0.5  # Adjust to control expert routing
)

# Create loss
loss_fn = MixtureEDLLoss(
    num_classes=10,
    annealing_step=10,
    quantile=0.5
)

# Train!
trainer = EDLTrainer(mixture_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20)
```

### 3. Visualize Results

```python
from edl_mixture.visualization import UncertaintyVisualizer

visualizer = UncertaintyVisualizer()

# Plot uncertainty distribution
visualizer.plot_uncertainty_distribution(
    model, test_loader, num_classes=10,
    save_path='uncertainty_dist.png'
)

# Plot uncertainty vs probability
visualizer.plot_uncertainty_vs_probability(
    model, test_loader, num_classes=10,
    save_path='uncertainty_prob.png'
)

# Compare two models
visualizer.plot_comparison(
    edl_model, mixture_model, test_loader, num_classes=10,
    save_path='comparison.png'
)
```

## Running Examples

The package includes three complete examples:

### Basic EDL Example
```bash
cd examples
python example_edl.py
```

### MixtureEDL Example
```bash
python example_mixture.py
```

### Full Comparison
```bash
python example_comparison.py
```

## Key Parameters

### Annealing Step
Controls how quickly the KL divergence term is incorporated:
- `annealing_step=0`: No warmup (full KL from start)
- `annealing_step=10`: Linear warmup over 10 epochs
- Higher values = slower warmup

### Quantile
Controls expert routing in MixtureEDL:
- `quantile=0.3`: Only 30% highest uncertainty go to Expert 2 (more selective)
- `quantile=0.5`: Median split (balanced)
- `quantile=0.7`: 70% go to Expert 2 (more inclusive)

### Loss Type
- `'log'`: Negative log-likelihood (default, most stable)
- `'digamma'`: Digamma-based loss (alternative)
- `'mse'`: Mean squared error (for comparison)

### Evidence Function
- `'relu'`: ReLU activation (default, simple)
- `'exp'`: Exponential (stronger evidence)
- `'softplus'`: Softplus (smooth)

## Customization

### Custom Architecture

The converter works with any PyTorch model:

```python
import torch.nn as nn

# Custom architecture
class MyModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            # Your feature extraction layers
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# Convert to EDL
model = MyModel(num_classes=10)
edl_model = EDLConverter.convert(model, num_classes=10)
```

### Custom Training Loop

```python
model.train()
for epoch in range(epochs):
    for data, target in train_loader:
        optimizer.zero_grad()
        
        evidence = model(data)
        loss_dict = loss_fn(evidence, target, epoch)
        loss = loss_dict['loss']
        
        loss.backward()
        optimizer.step()
```

### Accessing Uncertainty

```python
from edl_mixture.utils import compute_uncertainty, compute_probability

# Get predictions
evidence = model(data)

# Compute uncertainty
uncertainty = compute_uncertainty(evidence, num_classes)

# Compute probabilities
probs = compute_probability(evidence)

# Get predictions
predictions = probs.argmax(dim=1)
```

## Tips for Best Results

1. **Warmup is Important**: Use annealing_step=10 or more for stable training
2. **Tune the Quantile**: Try 0.3, 0.5, 0.7 to see what works best
3. **Monitor Uncertainty Separation**: Higher separation = better uncertainty quality
4. **Check Calibration**: ECE should be low (<0.1) for well-calibrated models
5. **Use Data Augmentation**: Helps improve both accuracy and uncertainty estimates

## Common Issues

### Mode Collapse in MixtureEDL
- Increase `diversity_weight` in MixtureEDLLoss
- Try different quantile values
- Ensure annealing_step is sufficient

### High Uncertainty for All Predictions
- Check that annealing is working (annealing_coef should increase)
- Try different evidence functions
- Ensure model is learning (check accuracy)

### Poor Uncertainty Separation
- Train longer
- Increase model capacity
- Use stronger data augmentation
- Try different loss_type

## Next Steps

1. Read the full [README.md](../README.md) for detailed documentation
2. Check out the examples in the `examples/` directory
3. Explore the visualization options in `visualization.py`
4. Experiment with different hyperparameters for your use case

## Citation

If you use this package in your research, please cite it appropriately and reference the original EDL papers.
