# edl_mixture API Reference (v0.4.0)

Reference for everything exported by `edl_mixture`. For a short tour see
[README.md](README.md); for what changed between versions see [CHANGELOG.md](CHANGELOG.md).

## Contents

1. [Conventions](#conventions)
2. [Converters](#converters)
3. [Losses](#losses)
4. [Trainers](#trainers)
5. [Utilities](#utilities)
6. [Visualization](#visualization)
7. [Complete example](#complete-example)

---

## Conventions

- **Evidence** `e >= 0` has shape `(B, C)`. The Dirichlet parameters are `alpha = e + 1`,
  `S = alpha.sum(1)`, the class probabilities are `p = alpha / S` and the uncertainty is
  `u = C / S`.
- **Targets** may be `(B,)` or `(B, 1)` (as MedMNIST yields). Losses, trainers and
  metrics flatten them with `flatten_targets`.
- **Model outputs**
  - EDL model: `evidence` tensor `(B, C)`.
  - MixtureEDL model: `(expert_evidences, gate_probs)`, where `expert_evidences` is a
    list of `N` tensors `(B, C)` and `gate_probs` is `(B, N)` for learned routing or
    `None` for static routing.
- **Expert indices are 0-based** everywhere (`expert0_*`, `expert1_*`, ...). Expert 0 is
  the "primary" expert that confident samples are routed to.

---

## Converters

### `EDLConverter.convert(model, num_classes, evidence_func='relu', example_input=None)`

Returns an `EDLWrapper` around a deep copy of `model`. The last `nn.Linear` found in the
model is replaced by an `nn.Linear(in_features, num_classes)` (weights are copied if it
already had `num_classes` outputs). If the model contains no `nn.Linear`, a new linear
head is appended; its input size is `model.out_dim` if present, otherwise inferred with
one forward pass on `example_input`.

| Argument | Meaning |
|---|---|
| `evidence_func` | `'relu'`, `'exp'` (`exp(clamp(x, -10, 10))`) or `'softplus'` |
| `example_input` | Batch used to infer the feature size. The default probe is a random `(2, 3, 28, 28)` batch, so pass a real-shaped batch for 1-channel or fixed-size backbones |

> The converter treats the **last `nn.Linear` anywhere in the model** as the classifier.
> A feature extractor that has its own `nn.Linear` layers will have one of them replaced.
> Remove them, or wrap the extractor, so that the head is the only `nn.Linear`.

### `MixtureEDLConverter.convert(model, num_classes, num_experts=2, quantile=0.5, evidence_func='relu', routing_mode='static', gate_hidden_dim=128, example_input=None, copy_weights=True)`

Same head replacement as `EDLConverter`, but with `num_experts` (>= 2) independent heads.

| Argument | Meaning |
|---|---|
| `num_experts` | Number of expert heads, `>= 2` (`ValueError` otherwise) |
| `quantile` | Stored on the head only. It does **not** affect the forward pass; the routing quantile that matters is `MixtureEDLLoss(quantile=...)` |
| `routing_mode` | `'static'`: uniform experts, no gate. `'learned'`: adds a gating MLP (`Linear -> ReLU -> Dropout(0.3) -> Linear`) on the same features the experts see |
| `gate_hidden_dim` | Hidden size of the gate (learned routing only) |
| `copy_weights` | If the original head already has `num_classes` outputs, copy it into every expert. Identical experts get identical gradients under static routing and **never diverge**, so a `UserWarning` is raised for `copy_weights=True` with static routing. Use `copy_weights=False` for independent initialisation |

Returns an `EDLWrapper` whose `forward(x)` gives `(list_of_N_evidence_tensors, gate_probs_or_None)`.

---

## Losses

### `EDLLoss`

```python
EDLLoss(num_classes, annealing_step=10, loss_type='log', lambda_edl=1.0,
        mask_true_class_kl=False, kl_weight=None)
```

```
loss = CE + lambda_edl * anneal * (w_kl * KL + 0.01 * wrong_class_evidence)
CE   = -log(alpha_y / S)
anneal = min(1, epoch / annealing_step)        (1 if annealing_step == 0)
w_kl = kl_weight, or 0.01 if kl_weight is None
KL   = KL(Dir(alpha) || Dir(1))
```

| Argument | Meaning |
|---|---|
| `annealing_step` | Epochs over which the regulariser ramps from 0 to 1 |
| `loss_type` | **Unused**, kept for API compatibility. The classification term is always `-log(alpha_y / S)` |
| `lambda_edl` | Weight of the whole regularisation block |
| `mask_true_class_kl` | `True`: use `alpha-tilde` (true-class alpha set to 1), as in Sensoy et al. 2018. Default `False` uses the full `alpha`, which is what all earlier results used |
| `kl_weight` | KL coefficient. `None` = historical 0.01; `1/num_classes` gives class-count-invariant regularisation |

`forward(evidence, targets, epoch=None)` returns a dict with `loss`, `loss_cls`,
`loss_kl`, `loss_wrong_evidence` and `annealing_coef`. If `epoch` is `None`,
`loss_fn.current_epoch` is used (the trainers set it for you).

### `MixtureEDLLoss`

```python
MixtureEDLLoss(num_classes, num_experts=2, annealing_step=10, loss_type='log',
               lambda_edl=1.0, quantile=0.5, routing_weight=0.5, gate_start_epoch=3,
               auxiliary_weight=0.2, collapse_prevention_weight=0.2,
               diversity_weight=0.0, diversity_mode='uniform',
               mask_true_class_kl=False, kl_weight=None)
```

```
loss = prediction + auxiliary_weight * sum_i EDL_i
              + diversity_weight * diversity
              + routing_weight * routing
              + collapse_prevention_weight * collapse
```

- **prediction**: the `EDLLoss` formula applied to the mixture. With a gate the mixture is
  `sum_i gate_i * alpha_i`; without one it is the uniform mean.
- **auxiliary**: the plain `EDLLoss` of each expert, summed over experts.
- **diversity**: mean pairwise cosine similarity between the experts' probabilities
  (lower = more diverse). Off unless `diversity_weight > 0`. Its coefficient is 0 before
  `gate_start_epoch`, ramps linearly to 1 at epoch 10, then stays 1.
  - `diversity_mode='uniform'`: every sample weighted equally (v0.2 behaviour, used for all
    main results).
  - `diversity_mode='uncertainty'`: samples weighted by mixture uncertainty (v0.3 behaviour).
- **routing** (learned routing only, from `gate_start_epoch`): KL between the gate and a
  target. The `quantile` of the mixture uncertainty in the batch splits samples; those
  **below** it (the confident ones) target expert 0, those **at or above** it
  (the top `1 - quantile` most uncertain) target a uniform split over experts `1..N-1`.
- **collapse** (learned routing only, from `gate_start_epoch`): penalises any expert whose
  mean gate usage falls below `max(0.3 / N, 0.05)`.

The gate weights the prediction loss **from epoch 0**. `gate_start_epoch` only delays the
routing, collapse and diversity terms.

`forward(expert_evidences, targets, epoch=None, gate_probs=None)` returns a dict with
`loss`, `loss_cls`, `loss_kl`, `loss_auxiliary`, `loss_diversity`, `loss_routing`,
`loss_collapse`, `annealing_coef`, `routing_ratio` (gate mass sent away from expert 0;
`(N-1)/N` when there is no gate or before `gate_start_epoch`) and `loss_expert{i}` for
each expert. `diversity_mode` other than `'uniform'`/`'uncertainty'` raises `ValueError`.

---

## Trainers

### `EDLTrainer`

```python
EDLTrainer(model, loss_fn, optimizer=None, device=None, num_classes=None)
```

`optimizer=None` gives `Adam(lr=1e-3)`; `device=None` picks CUDA when available;
`num_classes` defaults to `loss_fn.num_classes`. Loaders must yield `(data, target)`
for `fit()`.

**`history`** (lists, one entry per epoch): `train_loss`, `val_loss`, `train_acc`,
`val_acc`, `train_uncertainty`, `val_uncertainty`, plus `best_epoch` (0-based) after a
`save_best` run.

#### `fit(train_loader, val_loader=None, epochs=10, verbose=True, callbacks=None, save_best=None)`

- `save_best`: `None` keeps the final-epoch weights; `'val_acc'` or `'val_loss'` restores
  the best validation epoch at the end (requires `val_loader`).
- `callbacks`: callables `cb(epoch, train_metrics, val_metrics)` run after each epoch.
- Returns `history`.

#### `evaluate(loader, verbose=True, compute_extra_metrics=True, return_predictions=False)`

One pass over a labelled loader. Returns a dict with:

- `accuracy`, `balanced_accuracy`, `mcc`, `kappa`, `ece`
- `mean_uncertainty`, `mean_uncertainty_correct`, `mean_uncertainty_incorrect`,
  `uncertainty_separation` (difference of means), `median_uncertainty_separation`
- `nll`, `brier`, `misclass_auroc` (if `compute_extra_metrics`)
- binary (`num_classes == 2`): `recall`, `precision`, `f1`, `specificity`, `auc`
- multiclass: `recall_`, `precision_`, `f1_` with suffix `micro` / `macro` / `weighted`,
  `auc_ovr`, `auc_ovo`, and per-class `recall_class_{i}`, `precision_class_{i}`,
  `f1_class_{i}`
- `predictions` (if `return_predictions`): dict of per-sample numpy arrays `uncertainty`,
  `correct`, `predictions`, `targets`, `probs`, `maxprob`

AUC entries are `nan` if a class is missing from the targets.

#### `predict(loader, return_evidence=False, verbose=False)`

Works on unlabelled loaders (batches may be a tensor, `(data,)` or `(data, target)`).
Returns numpy arrays `predictions` `(N,)`, `probs` `(N, C)`, `maxprob` `(N,)`,
`uncertainty` `(N,)`, plus `targets` if the loader has labels and `evidence` if
`return_evidence`.

### `MixtureEDLTrainer`

```python
MixtureEDLTrainer(model, loss_fn, optimizer=None, device=None, num_classes=None,
                  inference='mean')
```

`inference` decides how expert evidence is combined for **every** metric and
prediction (per-epoch validation, `evaluate`, `predict`):

| `inference` | Combined evidence |
|---|---|
| `'mean'` (default) | uniform average of the experts |
| `'gated'` | gate-weighted average (the mixture the loss trains); equals `'mean'` for static routing |
| `'hard'` | one expert per sample: the gate argmax, or for static routing expert 0 unless its uncertainty is above its `quantile` (then the mean of experts `1..N-1`) |

The `quantile` and `num_experts` are read from `loss_fn`. For static `'hard'` routing the
uncertainty threshold is computed over the whole evaluation set, not per batch. Pick one
rule and use it for all reported metrics.

Extra **`history`** keys: `expert{i}_acc` (each expert's overall validation accuracy),
`expert2_routing_ratio` (also available as `routing_ratio`; fraction of validation
samples routed away from expert 0) and `train_gate_mass_away` (mean soft gate mass sent
away from expert 0 during training). Entries are `nan` if there is no `val_loader`.

`evaluate(loader, verbose=True, compute_extra_metrics=True, return_predictions=False, compute_per_class_routing=False)`
returns everything `EDLTrainer.evaluate` does, computed from the combined evidence, plus:

- `inference`: the rule used
- `expert2_routing_ratio`: fraction routed away from expert 0 (gate argmax, or the
  quantile rule for static routing)
- `expert{i}_overall_accuracy` and, if `compute_extra_metrics`, `expert{i}_misclass_auroc`
- `per_class_expert2_ratio`: list with one entry per class (if `compute_per_class_routing`)
- with `return_predictions`: `predictions` additionally holds `expert_routed` (index) and
  `expert2_routed` (bool)

`predict()` additionally returns `expert_routed` and `expert2_routed`.

---

## Utilities

All in `edl_mixture.utils`. The ones marked * are also exported from `edl_mixture`.

### Uncertainty and probabilities

| Function | Returns |
|---|---|
| `compute_uncertainty(evidence, num_classes)` * | `C / S`, shape `(B, 1)` |
| `compute_probability(evidence)` * | `alpha / S`, shape `(B, C)` |
| `compute_confidence(evidence)` | max probability, `(B,)` |
| `compute_entropy(evidence)` | entropy of the mean probabilities, `(B,)` |
| `compute_mutual_information(evidence)` | entropy minus expected entropy, `(B,)` |
| `compute_dirichlet_params(evidence)` | `(alpha, S)` |
| `relu_evidence`, `exp_evidence`, `softplus_evidence` | evidence activations (`relu_evidence` *) |

### Metrics (all take evidence and targets)

| Function | Returns |
|---|---|
| `expected_calibration_error(evidence, targets, num_bins=15)` * | float |
| `negative_log_likelihood(evidence, targets, reduction='mean')` * | float, or a `(N,)` tensor for `'none'` (`'sum'` also accepted) |
| `brier_score(evidence, targets, reduction='mean')` * | same options as above |
| `misclassification_auroc(uncertainty, correct)` * | AUROC of uncertainty as a detector of wrong predictions; `nan` if all predictions are right or all wrong |
| `evaluate_uncertainty_quality(evidence, targets, num_classes)` * | dict: `accuracy`, `mean_/std_uncertainty_correct`, `mean_/std_uncertainty_incorrect`, `uncertainty_separation` |
| `flatten_targets(targets)` * | `(B,)` LongTensor |

### Multi-expert helpers

- `combine_expert_evidence(expert_evidences, gate_probs=None, mode='mean', quantile=0.7)` *
  returns one `(B, C)` evidence tensor. `mode` is `'mean'`, `'gated'` or `'hard'` as in
  `MixtureEDLTrainer(inference=...)`.
- `hard_route_indices(expert_evidences, gate_probs=None, quantile=0.7)` * returns a `(B,)`
  LongTensor: the gate argmax, or for static routing `1` where expert 0's uncertainty is
  above its `quantile` over the samples passed in (so pass the whole evaluation set).
- `compute_routing_statistics(expert_evidences, targets, num_classes, quantile=0.5)` *
  routes by a quantile on **expert 0's uncertainty**, not by the learned gate, so
  `routed_to_other_ratio` is about `1 - quantile` by construction. Returns
  `routing_threshold`, `num_experts`, `routed_to_other_ratio` (alias
  `routed_to_expert2_ratio`) and, for each expert `i`: `expert{i}_accuracy` and
  `expert{i}_mean_uncertainty` (on the samples routed to that expert; expert 0 gets the
  rest) and `expert{i}_overall_accuracy`. For what the gate actually does use the
  trainer's `expert2_routing_ratio`.

---

## Visualization

### `UncertaintyVisualizer(style='seaborn-v0_8-darkgrid', figsize=(10, 6))`

Falls back to matplotlib's `default` style if `style` is unavailable (the `seaborn-v0_8-*`
styles need matplotlib >= 3.6). seaborn is optional; it is only used for the colour
palette. All plots call `plt.show()`, so set a non-interactive backend (e.g.
`MPLBACKEND=Agg`) when running headless.

Every method takes a model and a labelled loader, runs the model on the loader and, for
MixtureEDL models, plots the **uniform mean** of the experts (regardless of
`MixtureEDLTrainer(inference=...)`).

| Method | Plots |
|---|---|
| `plot_uncertainty_distribution(model, loader, num_classes, device=None, save_path=None, title=None)` | Histograms of uncertainty for correct vs incorrect predictions |
| `plot_uncertainty_vs_probability(model, loader, num_classes, device=None, save_path=None, title=None, plot_class=None)` | Uncertainty against the probability of `plot_class` (default: max probability), coloured by correctness |
| `plot_comparison(edl_model, mixture_model, loader, num_classes, device=None, save_path=None)` | Six-panel EDL vs MixtureEDL comparison |
| `plot_calibration_curve(model, loader, num_classes, device=None, save_path=None, n_bins=10)` | Reliability diagram |
| `plot_training_history(history, save_path=None)` | Loss, accuracy and uncertainty curves, plus `routing_ratio` if present |

---

## Complete example

```python
import torch
import torch.nn as nn
from edl_mixture import (
    EDLConverter, EDLLoss, EDLTrainer,
    MixtureEDLConverter, MixtureEDLLoss, MixtureEDLTrainer,
    UncertaintyVisualizer,
)

def make_model():
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))

# --- EDL baseline ----------------------------------------------------------
edl_model = EDLConverter.convert(make_model(), num_classes=10, evidence_func='softplus')
edl = EDLTrainer(edl_model, EDLLoss(num_classes=10, annealing_step=10))
edl.fit(train_loader, val_loader, epochs=20, save_best='val_loss')
print(edl.evaluate(test_loader)['ece'])

# --- MixtureEDL with 3 experts and a learned gate ---------------------------
mix_model = MixtureEDLConverter.convert(
    make_model(), num_classes=10, num_experts=3,
    routing_mode='learned', copy_weights=False,
)
mix_loss = MixtureEDLLoss(num_classes=10, num_experts=3, quantile=0.7,
                          diversity_weight=1.0, gate_start_epoch=3)
mix = MixtureEDLTrainer(mix_model, mix_loss, inference='gated')
mix.fit(train_loader, val_loader, epochs=20, save_best='val_loss')

metrics = mix.evaluate(test_loader, compute_per_class_routing=True)
print(metrics['accuracy'], metrics['misclass_auroc'], metrics['expert2_routing_ratio'])

# --- Plots -------------------------------------------------------------------
viz = UncertaintyVisualizer()
viz.plot_comparison(edl_model, mix_model, test_loader, num_classes=10, save_path='comparison.png')
viz.plot_training_history(mix.history, save_path='history.png')
```

---

## Citation

```bibtex
@inproceedings{sensoy2018evidential,
  title     = {Evidential deep learning to quantify classification uncertainty},
  author    = {Sensoy, Murat and Kaplan, Lance and Kandemir, Melih},
  booktitle = {NeurIPS},
  year      = {2018}
}
```
