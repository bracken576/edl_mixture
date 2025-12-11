# EDL-Mixture v0.1.0

**Evidential Deep Learning with Mixture of Experts**

A production-ready Python package for uncertainty-aware deep learning using Evidential Deep Learning (EDL) and Mixture of Experts (MoE) architectures.


## Features

- **Automatic Model Conversion**: Convert any PyTorch classifier to EDL/MixtureEDL in one line
- **Two Routing Modes**:
  - **Static Routing**: Simple, stable, quantile-based (default)
  - **Learned Routing**: Adaptive gating network for complex tasks
- **KL Annealing**: Smooth warmup for stable training
- **Uncertainty Quantification**: Total uncertainty, aleatoric, epistemic estimates
- **Expert Specialization**: Automatic routing of easy/hard samples
- **Comprehensive Visualization**: Uncertainty distributions, calibration curves, expert analysis
- **Production Ready**: Type hints, tests, examples, full documentation

---

## Quick Start

### Installation

```bash
pip install -e .
```

### Basic EDL Example

```python
from edl_mixture import EDLConverter, EDLLoss, EDLTrainer

# Convert any PyTorch model
edl_model = EDLConverter.convert(your_model, num_classes=10)

# Train with uncertainty
loss_fn = EDLLoss(num_classes=10, annealing_step=10)
trainer = EDLTrainer(edl_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20)
```

### MixtureEDL with Static Routing (Simple, Recommended)

```python
from edl_mixture import MixtureEDLConverter, MixtureEDLLoss, MixtureEDLTrainer

# Convert to MixtureEDL with static routing
mixture_model = MixtureEDLConverter.convert(
    your_model,
    num_classes=10,
    routing_mode='static',  # Simple quantile-based routing
    quantile=0.5  # 50% to each expert
)

# Train
loss_fn = MixtureEDLLoss(num_classes=10, annealing_step=10, quantile=0.5)
trainer = MixtureEDLTrainer(mixture_model, loss_fn, num_classes=10)
trainer.fit(train_loader, val_loader, epochs=20)
```

### MixtureEDL with Learned Routing (Advanced)

```python
# Convert to MixtureEDL with learned gating network
mixture_model = MixtureEDLConverter.convert(
    your_model,
    num_classes=10,
    routing_mode='learned',  # Adaptive gating network
    gate_hidden_dim=128,
    quantile=0.5
)

# Train with gate warmup
loss_fn = MixtureEDLLoss(
    num_classes=10,
    annealing_step=10,
    quantile=0.5,
    routing_weight=0.5,  # Weight for routing loss
    gate_start_epoch=3  # Start gate after warmup
)
trainer = MixtureEDLTrainer(mixture_model, loss_fn, num_classes=10)
trainer.fit(train_loader, val_loader, epochs=30)
```

---

## 🤔 Which Routing Mode Should I Use?

### Use **Static Routing** (Default) if:
- ✅ You have a small dataset (<20k samples)
- ✅ You want simple, stable training
- ✅ You need interpretable routing decisions
- ✅ You're prototyping or debugging

### Use **Learned Routing** if:
- ✅ You have a large dataset (>20k samples)
- ✅ You need maximum performance
- ✅ Your task has complex difficulty patterns
- ✅ You can afford hyperparameter tuning

**See [ROUTING_GUIDE.md](ROUTING_GUIDE.md) for detailed comparison and best practices.**

---

## Documentation

- **[ROUTING_GUIDE.md](ROUTING_GUIDE.md)** - Complete guide on static vs learned routing
- **[API.md](API.md)** - Full API reference with examples
- **[QUICKSTART.md](docs/QUICKSTART.md)** - 5-minute quick start guide
- **[examples/](examples/)** - Complete working examples:
  - `example_edl.py` - Basic EDL on MNIST
  - `example_mixture.py` - MixtureEDL with static routing
  - `example_routing_comparison.py` - Compare static vs learned routing
  - `example_comparison.py` - Full EDL vs MixtureEDL comparison

---

## Key Concepts

### Evidential Deep Learning (EDL)

Traditional classifiers output probabilities. EDL outputs **evidence** for each class, which is converted to a Dirichlet distribution. This provides:

- **Uncertainty quantification**: Know when the model is uncertain
- **Better calibration**: Confidence matches actual accuracy
- **Interpretability**: See which classes have evidence

### Mixture of Experts (MoE)

Instead of one model, MixtureEDL uses **two expert networks**:

- **Expert 1**: Handles easy, high-confidence samples
- **Expert 2**: Handles hard, uncertain samples

This **specialization** leads to:
- Better overall accuracy
- Improved uncertainty estimates
- More robust predictions

---

## Performance

Typical improvements over standard classifiers:

- **Accuracy**: +0-2% on simple datasets, +2-5% on complex datasets
- **Uncertainty Separation**: 0.2-0.4 (vs ~0 for standard classifiers)
- **Calibration (ECE)**: 0.03-0.08 (vs 0.10-0.15 for standard)

**Learned routing** typically adds:
- **Accuracy**: +1-3% over static routing on complex tasks
- **Training time**: 1.3x vs 1.0x for static

---

## Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.9.0
- NumPy, Matplotlib, Seaborn, SciPy, tqdm

Optional:
- TorchVision (for examples)

---

## Citation

```bibtex
@software{edl_mixture2024,
  title={EDL-Mixture: Evidential Deep Learning with Mixture of Experts},
  author={Bracken Sant},
  year={2024},
  url={https://github.com/bracken576/edl-mixture}
}
```

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

