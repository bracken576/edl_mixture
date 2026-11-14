# MixtureEDL Routing Guide (v0.4.0)

MixtureEDL has `N >= 2` expert heads on a shared backbone. How their evidence is
combined is controlled by two separate choices:

1. **Routing mode** (`MixtureEDLConverter.convert(routing_mode=...)`): `'static'` or
   `'learned'`. This changes the model and the training loss.
2. **Inference rule** (`MixtureEDLTrainer(inference=...)`): `'mean'`, `'gated'` or
   `'hard'`. This changes only how trained experts are combined when computing metrics
   and predictions.

Keeping these apart avoids most confusion: the inference rule never affects training.

All indices are 0-based. Expert 0 is the "primary" expert: confident samples are
routed to it, uncertain ones to experts `1..N-1`.

> This guide describes what the code does. It makes no claim that either routing mode
> improves accuracy or calibration on your data. Check that with the diagnostics at the
> end and against plain EDL baselines (see [Checking that routing does anything](#checking-that-routing-does-anything)).

---

## The quantile

`quantile` (default 0.5 in `MixtureEDLLoss`) splits samples by uncertainty
`u = C / S`. The **top `1 - quantile`** most uncertain samples count as "uncertain"
and go to the other experts; the remaining confident ones go to expert 0.

| `quantile` | Fraction treated as uncertain (sent away from expert 0) |
|---|---|
| 0.3 | about 70% |
| 0.5 | about 50% |
| 0.7 | about 30% |

A larger quantile therefore makes expert 0 handle **more** samples. The quantile that
matters is `MixtureEDLLoss(quantile=...)`. `MixtureEDLTrainer` reuses it for the
`'hard'` rule, and the `quantile` argument of `MixtureEDLConverter.convert` has no effect.

---

## Static routing (`routing_mode='static'`)

```python
model = MixtureEDLConverter.convert(backbone, num_classes=10, num_experts=2,
                                    routing_mode='static', copy_weights=False)
loss_fn = MixtureEDLLoss(num_classes=10, num_experts=2, quantile=0.5,
                         diversity_weight=1.0)
```

- There is **no gate** and no routing during training. `model(x)` returns
  `(expert_evidences, None)`.
- The training mixture is the uniform mean of the experts. Each expert also gets its own
  EDL loss (`auxiliary_weight`), and `diversity_weight > 0` pushes them apart.
- The `quantile` only matters for `inference='hard'` and for the routing statistics:
  expert 0 is used unless its uncertainty is above its `quantile` over the **whole
  evaluation set**; those samples use the mean of experts `1..N-1`.
- Use `copy_weights=False`. Experts initialised from the same head get identical
  gradients under static routing and never diverge (the converter warns about this).

## Learned routing (`routing_mode='learned'`)

```python
model = MixtureEDLConverter.convert(backbone, num_classes=10, num_experts=2,
                                    routing_mode='learned', gate_hidden_dim=128,
                                    copy_weights=False)
loss_fn = MixtureEDLLoss(num_classes=10, num_experts=2, quantile=0.7,
                         routing_weight=1.0, gate_start_epoch=3,
                         collapse_prevention_weight=0.5, diversity_weight=1.0)
```

- A gating MLP (`Linear -> ReLU -> Dropout(0.3) -> Linear -> softmax`) sees the same
  features as the experts and outputs `gate_probs` of shape `(B, N)`.
- From **epoch 0** the training mixture is `sum_i gate_i * alpha_i`, so the gate
  receives gradients from the prediction loss immediately.
- From `gate_start_epoch` two extra terms switch on:
  - **routing loss**: KL from the gate to a target built from the mixture's own
    uncertainty (confident -> expert 0, uncertain -> uniform over experts `1..N-1`);
  - **collapse prevention**: penalises any expert whose mean gate usage drops below
    `max(0.3 / N, 0.05)`.
- `diversity_weight` ramps in over the same window (0 at `gate_start_epoch`, full at
  epoch 10).

So `gate_start_epoch` is a warm-up for the routing supervision, not a switch from static
to learned routing.

## Choosing an inference rule

| `inference` | Use it when |
|---|---|
| `'mean'` (default) | You want the uniform-mean rule used by every version's per-epoch validation and the Dec-2025 results |
| `'gated'` | You trained with a learned gate and want evaluation to match the training objective. Identical to `'mean'` for static routing |
| `'hard'` | You want one expert per sample (gate argmax, or the quantile rule for static routing), as in the May-2026 `evaluate()` |

Pick one rule and use it for every reported metric. Because the rule only affects
evaluation, you can train once and evaluate the same model under all three:

```python
for rule in ('mean', 'gated', 'hard'):
    trainer.inference = rule
    print(rule, trainer.evaluate(test_loader, verbose=False)['ece'])
```

---

## Checking that routing does anything

Do not assume the experts specialise. `MixtureEDLTrainer.evaluate()` reports what is
needed to check:

- `expert{i}_overall_accuracy` and `expert{i}_misclass_auroc`: do the experts differ?
- `expert2_routing_ratio`: fraction sent away from expert 0 (gate argmax for learned
  routing). Values near 0 or 1 mean the gate has collapsed onto one expert.
- `per_class_expert2_ratio` (with `compute_per_class_routing=True`): does routing depend
  on the class?
- `history['expert2_routing_ratio']` and `history['train_gate_mass_away']`: how routing
  evolved during training.
- `nll`, `brier`, `misclass_auroc`, `ece`: compare against an `EDLTrainer` baseline with
  the same backbone and, ideally, against a baseline whose loss is re-weighted like the
  mixture loss, since an apparent gain can come from the loss rather than the routing.

Note that `compute_routing_statistics()` (and the `expert{i}_accuracy` entries computed
from it) routes by a quantile on expert 0, not by the gate, so its routed fraction is
about `1 - quantile` by construction.

## Troubleshooting

**The gate sends everything to one expert.** `expert2_routing_ratio` is about 0 or 1.
Things to try: raise `collapse_prevention_weight`, raise `routing_weight`, delay
`gate_start_epoch`, or add `diversity_weight`.

**The experts are identical.** Under static routing with copied heads this is expected
and permanent: use `copy_weights=False`. Otherwise check `diversity_weight` (default 0,
so there is no diversity pressure) and compare `expert{i}_overall_accuracy`.

**The gate does not seem to matter at evaluation.** With `inference='mean'` the gate is
ignored by design. Use `'gated'` or `'hard'`.

**`UncertaintyVisualizer` plots disagree with `trainer.evaluate()`.** The visualizer
always plots the uniform mean of the experts, whatever `inference` is set to.

## Custom heads

A head is any module whose `forward` returns `(list_of_N_logit_tensors, gate_or_None)`;
`EDLWrapper` applies the evidence function to every tensor in the list. Build the model
by hand to use a custom head, for example a gate with a temperature:

```python
import torch
import torch.nn as nn
from edl_mixture.converters import EDLWrapper, FeatureExtractorWrapper, LearnedMixtureHead

class TemperatureGateHead(LearnedMixtureHead):
    temperature = 2.0

    def forward(self, x):
        expert_outputs = [expert(x) for expert in self.experts]
        gate_probs = torch.softmax(self.gate(x) / self.temperature, dim=1)
        return expert_outputs, gate_probs

feat_dim, num_classes, num_experts = 8, 4, 3
experts = nn.ModuleList([nn.Linear(feat_dim, num_classes) for _ in range(num_experts)])
head = TemperatureGateHead(experts, num_classes, feat_dim)   # backbone must output (B, feat_dim)
model = EDLWrapper(FeatureExtractorWrapper(backbone, head), evidence_func='softplus')
```
