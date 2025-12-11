# EDL-Mixture Package Structure

## Package Overview

This package provides a complete implementation of Evidential Deep Learning (EDL) and Mixture of Experts EDL (MixtureEDL) with automatic PyTorch architecture conversion, training utilities, and comprehensive visualization tools.

## Directory Structure

```
edl_mixture/
├── setup.py                    # Package installation configuration
├── requirements.txt            # Python dependencies
├── README.md                   # Main documentation
├── QUICKSTART.md              # Quick start guide
├── LICENSE                     # MIT License
│
├── edl_mixture/               # Main package
│   ├── __init__.py           # Package initialization
│   ├── converters.py         # EDL and MixtureEDL converters
│   ├── losses.py             # Loss functions with annealing
│   ├── trainer.py            # Training utilities
│   ├── utils.py              # Helper functions
│   └── visualization.py      # Plotting and visualization
│
├── examples/                  # Usage examples
│   ├── example_edl.py        # Basic EDL example
│   ├── example_mixture.py    # MixtureEDL example
│   └── example_comparison.py # Comparison example
│
└── tests/                     # Test suite
    ├── __init__.py
    └── test_basic.py          # Basic functionality tests
```

## Core Components

### 1. Converters (converters.py)

**EDLConverter**
- Automatically converts any PyTorch classifier to EDL
- Finds and replaces final linear layer
- Wraps model with evidence activation function
- Supports: relu, exp, softplus evidence functions

**MixtureEDLConverter**
- Converts classifier to dual-expert MixtureEDL
- Creates two expert heads from final layer
- Implements uncertainty-based routing
- Quantile-controlled expert selection

**Key Classes:**
- `EDLConverter`: Main converter for standard EDL
- `MixtureEDLConverter`: Converter for MixtureEDL
- `EDLWrapper`: Applies evidence functions to outputs
- `MixtureHead`: Dual-expert head with routing logic

### 2. Loss Functions (losses.py)

**EDLLoss**
- Combines classification loss with KL divergence
- Implements annealing/warmup for stable training
- Supports multiple loss types: log, digamma, mse
- Configurable KL weight

**MixtureEDLLoss**
- Handles dual-expert training
- Uncertainty-based expert routing
- Diversity loss to encourage specialization
- Quantile-based sample allocation

**CombinedLoss**
- Joint optimization of EDL and MixtureEDL
- Useful for direct comparison

**Key Features:**
- Automatic KL annealing over specified epochs
- Multiple loss formulations
- Expert diversity encouragement
- Comprehensive loss component tracking

### 3. Training (trainer.py)

**EDLTrainer**
- Simplified training interface
- Automatic metric tracking
- Progress bars and logging
- History storage for visualization

**MixtureEDLTrainer**
- Extended trainer for MixtureEDL
- Routing statistics tracking
- Per-expert performance metrics

**Features:**
- Automatic epoch management
- Validation during training
- Comprehensive metric computation
- Easy prediction interface

### 4. Utilities (utils.py)

**Uncertainty Computation:**
- `compute_uncertainty()`: Total uncertainty from evidence
- `compute_probability()`: Class probabilities
- `compute_confidence()`: Max probability
- `compute_entropy()`: Predictive entropy
- `compute_mutual_information()`: Epistemic uncertainty

**Evaluation:**
- `evaluate_uncertainty_quality()`: Separation metrics
- `expected_calibration_error()`: ECE computation
- `compute_routing_statistics()`: Expert routing analysis

**Evidence Functions:**
- `relu_evidence()`: ReLU activation
- `exp_evidence()`: Exponential activation
- `softplus_evidence()`: Softplus activation

### 5. Visualization (visualization.py)

**UncertaintyVisualizer**

Comprehensive plotting capabilities:

1. **Uncertainty Distributions**
   - Separate distributions for correct/incorrect predictions
   - Statistical summaries
   - Multiple models comparison

2. **Uncertainty vs Probability**
   - Scatter plots colored by correctness
   - Class-specific or max probability
   - Ideal uncertainty-confidence relationship

3. **Comparison Plots**
   - Side-by-side EDL and MixtureEDL
   - 6-panel comprehensive comparison
   - Distribution, scatter, and routing analysis

4. **Calibration Curves**
   - Reliability diagrams
   - ECE visualization
   - Sample distribution overlay

5. **Training History**
   - Loss, accuracy, uncertainty over time
   - Train/validation comparison
   - Expert routing statistics

## Key Features

### Automatic Architecture Conversion
- Works with any PyTorch classifier
- No manual model modification needed
- Preserves learned weights when possible
- Handles Sequential, Module, ResNet, VGG, ViT, etc.

### Flexible Warmup/Annealing
- Linear KL weight annealing
- Configurable annealing duration
- Stabilizes early training
- Prevents mode collapse

### Quantile-Based Expert Routing
- Control expert specialization
- Adjustable uncertainty threshold
- Automatic threshold computation
- Per-batch routing decisions

### Comprehensive Visualization
- Publication-ready plots
- Automatic metric computation
- Comparison tools
- Customizable styling

## Usage Patterns

### Pattern 1: Quick EDL Conversion
```python
from edl_mixture import EDLConverter, EDLLoss, EDLTrainer

model = YourModel()
edl_model = EDLConverter.convert(model, num_classes=10)
loss_fn = EDLLoss(num_classes=10, annealing_step=10)
trainer = EDLTrainer(edl_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20)
```

### Pattern 2: MixtureEDL with Custom Quantile
```python
from edl_mixture import MixtureEDLConverter, MixtureEDLLoss

model = YourModel()
mixture_model = MixtureEDLConverter.convert(
    model, num_classes=10, quantile=0.3  # Only 30% go to expert 2
)
loss_fn = MixtureEDLLoss(num_classes=10, quantile=0.3, annealing_step=10)
trainer = EDLTrainer(mixture_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20)
```

### Pattern 3: Full Comparison
```python
# Train both models
edl_model = EDLConverter.convert(model1, num_classes=10)
mixture_model = MixtureEDLConverter.convert(model2, num_classes=10)

# Train both...

# Compare
from edl_mixture.visualization import UncertaintyVisualizer
visualizer = UncertaintyVisualizer()
visualizer.plot_comparison(
    edl_model, mixture_model, test_loader, num_classes=10
)
```

### Pattern 4: Custom Training Loop
```python
model.train()
for epoch in range(epochs):
    loss_fn.current_epoch = epoch  # For annealing
    
    for data, target in train_loader:
        optimizer.zero_grad()
        evidence = model(data)
        loss_dict = loss_fn(evidence, target)
        loss_dict['loss'].backward()
        optimizer.step()
```

## Advanced Features

### Custom Evidence Functions
```python
edl_model = EDLConverter.convert(
    model, 
    num_classes=10,
    evidence_func='softplus'  # or 'exp', 'relu'
)
```

### Expert Diversity Control
```python
loss_fn = MixtureEDLLoss(
    num_classes=10,
    diversity_weight=0.2  # Higher = more diversity
)
```

### Different Loss Types
```python
loss_fn = EDLLoss(
    num_classes=10,
    loss_type='digamma'  # or 'log', 'mse'
)
```

## Performance Considerations

### Memory
- EDL: Same as base model
- MixtureEDL: ~2x base model (two expert heads)

### Training Time
- EDL: Similar to base model
- MixtureEDL: 1.2-1.5x base model (dual experts)

### Inference Time
- EDL: Similar to base model
- MixtureEDL: Slight overhead from routing

## Best Practices

1. **Always use annealing**: Start with annealing_step=10
2. **Monitor uncertainty separation**: Should increase during training
3. **Check calibration**: ECE < 0.1 is good
4. **Tune quantile for MixtureEDL**: Try 0.3, 0.5, 0.7
5. **Visualize frequently**: Use comparison plots to understand behavior
6. **Save models**: Use torch.save for trained models
7. **Data augmentation**: Improves uncertainty quality

## Troubleshooting

### Issue: Mode Collapse
**Solution:**
- Increase annealing_step
- Increase diversity_weight in MixtureEDL
- Check that model is learning (accuracy improving)

### Issue: Poor Uncertainty Separation
**Solution:**
- Train longer
- Use stronger data augmentation
- Increase model capacity
- Try different evidence function

### Issue: High ECE
**Solution:**
- Use temperature scaling post-training
- Increase training data
- Check for overfitting

### Issue: Experts Not Specializing
**Solution:**
- Adjust quantile value
- Increase diversity_weight
- Check routing statistics

## Extensions and Customization

The package is designed to be easily extensible:

1. **Custom Loss Functions**: Inherit from EDLLoss
2. **Custom Converters**: Modify converter logic
3. **Custom Visualizations**: Use UncertaintyVisualizer as base
4. **Custom Metrics**: Add to utils.py
5. **Multi-expert Systems**: Extend MixtureHead for >2 experts

## Dependencies

- PyTorch >= 1.9.0
- NumPy >= 1.19.0
- Matplotlib >= 3.3.0
- Seaborn >= 0.11.0
- SciPy >= 1.5.0
- tqdm >= 4.50.0

## Testing

Run the test suite:
```bash
cd edl_mixture
python tests/test_basic.py
```

Tests cover:
- Model conversion
- Loss computation
- Training loops
- Uncertainty computation
- Annealing behavior
- Evidence functions

## Future Enhancements

Potential additions:
- Multi-expert (>2) MixtureEDL
- Automatic hyperparameter tuning
- Additional uncertainty metrics
- More visualization options
- Integration with popular frameworks
- Pre-trained model zoo

## Citation

If you use this package in your research, please cite both this package and the original EDL papers:

```bibtex
@inproceedings{sensoy2018evidential,
  title={Evidential deep learning to quantify classification uncertainty},
  author={Sensoy, Murat and Kaplan, Lance and Kandemir, Melih},
  booktitle={NeurIPS},
  year={2018}
}
```

## Support

For issues, questions, or contributions:
- Check documentation in README.md and QUICKSTART.md
- Review examples in examples/
- Run tests to verify installation
- Experiment with different hyperparameters

## License

MIT License - See LICENSE file for details
