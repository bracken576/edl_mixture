# Quick Start

## Install

```bash
git clone https://github.com/bracken576/edl_mixture.git
cd edl_mixture
pip install -e .            # add ".[dev]" for pytest/black, ".[examples]" for torchvision/jupyter
python tests/test_basic.py  # runs the whole test suite, no pytest needed
```

Requires Python >= 3.8 and PyTorch >= 1.9. scikit-learn is used for the evaluation
metrics; seaborn is optional.

## 1. Evidential model from any classifier

```python
from edl_mixture import EDLConverter, EDLLoss, EDLTrainer

edl_model = EDLConverter.convert(model, num_classes=10, evidence_func='softplus')
loss_fn = EDLLoss(num_classes=10, annealing_step=10)

trainer = EDLTrainer(edl_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20, save_best='val_loss')
metrics = trainer.evaluate(test_loader)      # accuracy, ece, nll, brier, misclass_auroc, ...
```

The converter replaces the **last `nn.Linear` in the model** with a `num_classes`-way head.
If your model is a feature extractor with no linear layer, the head is appended for you;
pass `example_input=` (a real-shaped batch) if the feature size can't be inferred from a
random `(2, 3, 28, 28)` batch.

## 2. Mixture of experts (MEDL)

```python
from edl_mixture import MixtureEDLConverter, MixtureEDLLoss, MixtureEDLTrainer

mix_model = MixtureEDLConverter.convert(
    model, num_classes=10, num_experts=2,
    routing_mode='learned',      # or 'static'
    copy_weights=False,          # independent expert initialisation
)
loss_fn = MixtureEDLLoss(
    num_classes=10, num_experts=2,
    quantile=0.7,                # ~30% most uncertain samples are treated as "hard"
    diversity_weight=1.0, gate_start_epoch=3,
)
trainer = MixtureEDLTrainer(mix_model, loss_fn, inference='gated')   # 'mean' | 'gated' | 'hard'
trainer.fit(train_loader, val_loader, epochs=30, save_best='val_loss')

metrics = trainer.evaluate(test_loader, compute_per_class_routing=True)
print(metrics['accuracy'], metrics['ece'], metrics['expert2_routing_ratio'])
print([metrics[f'expert{i}_overall_accuracy'] for i in range(2)])
```

The model returns a **list of per-expert evidence tensors** and the gate:

```python
evidences, gate = mix_model(x)     # list of N (B, C) tensors; (B, N) gate, or None if static
```

See [ROUTING_GUIDE.md](../ROUTING_GUIDE.md) for static vs learned routing and the three
`inference` rules.

## 3. Custom training loop

```python
for epoch in range(epochs):
    mix_model.train()
    for data, target in train_loader:
        optimizer.zero_grad()
        evidences, gate = mix_model(data)
        out = loss_fn(evidences, target, epoch, gate_probs=gate)
        out['loss'].backward()
        optimizer.step()
```

For plain EDL: `evidence = model(data); out = loss_fn(evidence, target, epoch)`.
Labels of shape `(B,)` or `(B, 1)` both work.

## 4. Uncertainty from evidence

```python
from edl_mixture import compute_uncertainty, compute_probability

u = compute_uncertainty(evidence, num_classes=10)   # (B, 1), in (0, 1]
p = compute_probability(evidence)                   # (B, 10)
```

## 5. Plots

```python
from edl_mixture import UncertaintyVisualizer

viz = UncertaintyVisualizer()
viz.plot_uncertainty_distribution(edl_model, test_loader, num_classes=10, save_path='dist.png')
viz.plot_calibration_curve(edl_model, test_loader, num_classes=10, save_path='calib.png')
viz.plot_comparison(edl_model, mix_model, test_loader, num_classes=10, save_path='cmp.png')
viz.plot_training_history(trainer.history, save_path='history.png')
```

Plots call `plt.show()`; set `MPLBACKEND=Agg` when running headless.

## Examples

The scripts in [`../examples/`](../examples) train on MNIST (downloaded to
`examples/data/` on first run through torchvision, so install `.[examples]`):

```bash
cd examples
python example_edl.py                  # EDL on MNIST
python example_mixture.py              # MixtureEDL on MNIST
python example_routing_comparison.py   # static vs learned routing
python example_comparison.py           # EDL vs MixtureEDL
```

They write model checkpoints and PNGs into the current directory.

## Key parameters

| Parameter | Effect |
|---|---|
| `annealing_step` | Epochs over which the KL/regularisation block ramps from 0 to 1 (`0` = full strength from the start) |
| `quantile` | The top `1 - quantile` most uncertain samples count as "uncertain" and go to experts `1..N-1` |
| `diversity_weight` | Pushes experts' predictions apart (0 = off, the default) |
| `mask_true_class_kl` | `True` uses Sensoy et al.'s alpha-tilde KL; the default `False` uses the full alpha |
| `evidence_func` | `'relu'`, `'exp'` or `'softplus'` |
| `inference` | How the trainer combines experts for metrics: `'mean'`, `'gated'`, `'hard'` |

`loss_type` is accepted for compatibility but has no effect.

## Common issues

- **`UserWarning: all experts were initialised from the same pretrained head`**: with
  static routing, identical experts never diverge. Use `copy_weights=False`.
- **Gate collapses onto one expert** (`expert2_routing_ratio` near 0 or 1): see the
  troubleshooting section of the routing guide.
- **Mixture metrics ignore the gate**: `inference='mean'` (the default) averages the
  experts uniformly. Use `'gated'` or `'hard'`.
- **`ValueError: Could not infer feature dimension`**: pass `example_input=` with a
  correctly shaped batch.
- **A feature extractor ends up with the wrong head**: the converter replaces the last
  `nn.Linear` anywhere in the model. Keep linear layers out of a pure feature extractor.

See [API.md](../API.md) for the full reference and [CHANGELOG.md](../CHANGELOG.md) for
version history.
