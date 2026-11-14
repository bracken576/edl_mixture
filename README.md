# edl_mixture 0.4.0: Evidential Deep Learning with a Mixture of Experts (MEDL)

Convert a PyTorch classifier into an evidential (Dirichlet) model with one head (EDL)
or N expert heads with static or learned routing (MixtureEDL / MEDL).

See [CHANGELOG.md](CHANGELOG.md) for how this version relates to the four earlier
copies, which bugs were fixed, and what changed in the API.

## Install / test

```bash
git clone https://github.com/bracken576/edl_mixture.git
cd edl_mixture
pip install -e .            # Python >= 3.8, PyTorch >= 1.9
python tests/test_basic.py   # 27 tests, no pytest needed
```

## Usage

```python
from edl_mixture import MixtureEDLConverter, MixtureEDLLoss, MixtureEDLTrainer

model = MixtureEDLConverter.convert(
    backbone, num_classes=9, num_experts=2,
    routing_mode='learned', evidence_func='softplus',
    copy_weights=False,            # independent expert init (see CHANGELOG)
)
loss_fn = MixtureEDLLoss(
    num_classes=9, num_experts=2, quantile=0.7,
    auxiliary_weight=0.4, diversity_weight=1.0, routing_weight=1.0,
    gate_start_epoch=3, collapse_prevention_weight=0.5,
    diversity_mode='uniform',      # 'uncertainty' = v0.3 weighting
    mask_true_class_kl=False,      # True = Sensoy et al. alpha-tilde KL
)
trainer = MixtureEDLTrainer(model, loss_fn, optimizer, num_classes=9,
                            inference='gated')   # 'mean' | 'gated' | 'hard'
trainer.fit(train_loader, val_loader, epochs=30, save_best='val_loss')

metrics = trainer.evaluate(test_loader, return_predictions=True,
                           compute_per_class_routing=True)
# accuracy, ece, nll, brier, misclass_auroc, uncertainty_separation,
# median_uncertainty_separation, expert{i}_overall_accuracy, expert2_routing_ratio, ...

evs, gate = model(x)          # list of N (B, C) evidence tensors, (B, N) gate or None
```

Standard EDL works the same way with `EDLConverter`, `EDLLoss` and `EDLTrainer`.

## Choosing `inference`

| Mode | Combined evidence | Matches |
|---|---|---|
| `mean` (default) | uniform average of experts | every version's per-epoch validation and the Dec-2025 `evaluate()` (PathMNIST results) |
| `gated` | gate-weighted average | the mixture the training loss optimises |
| `hard` | one expert per sample (gate argmax / quantile rule) | May-2026 `evaluate()` / `predict()` and the notebooks' median helper |

For a paper, pick one and use it for every metric. `gated` is the one consistent with
the training objective. Inference only changes evaluation, never training, so one trained
model can be evaluated under all three.

## Documentation

- [API.md](API.md): every class, argument and returned metric key
- [ROUTING_GUIDE.md](ROUTING_GUIDE.md): static vs learned routing, the `quantile`, and how to check that routing does anything
- [docs/QUICKSTART.md](docs/QUICKSTART.md) and [docs/PACKAGE_STRUCTURE.md](docs/PACKAGE_STRUCTURE.md)
- [examples/](examples): MNIST scripts (`pip install -e ".[examples]"`)
- [CHANGELOG.md](CHANGELOG.md): history of the four earlier copies, fixed bugs, known limitations
