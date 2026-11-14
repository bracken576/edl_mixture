# Changelog

There were four divergent copies of this package before v0.4.0. They are not part of
this repository (the author keeps them unchanged in a local `archive/package_versions/`).

| Version | Date | Where it lived | Used for |
|---|---|---|---|
| "v0.1" (says 0.1.0) | 2025-12-04 | `mixture_edl_stuff/edl_mixture.zip` | PathMNIST 30-trial run (same day) |
| "v0.2.0" Dec | 2025-12-11 (losses 2026-02-25) | Drive `edl_mixture/`, laptop `edl_mixture.zip` | ISIC/CIFAR-100 pilots, UPC (these never call `MixtureEDLTrainer.evaluate()`, which crashes in this copy) |
| v0.3.0 | 2026-02-25 | `multi_mixture_edl.zip` | CIFAR-100 expert-scaling ablation (N experts) |
| v0.2.0 May | 2026-05-16 | laptop `edl_mixture-0.2.0.zip` | `testing_MixtureEDL_package` notebook (uploaded in cell 0) |

## 0.4.0 (2026-11-05): merge of all four

Base: v0.3.0 (N experts). Ported from May v0.2.0: KL options, NLL/Brier/AUROC,
`save_best`, `predict()`, per-class routing, `evaluate()` flags.

**Defaults reproduce earlier results.** With `num_experts=2`,
`diversity_mode='uniform'`, `mask_true_class_kl=False`, `kl_weight=None`, the loss is
numerically identical to Dec v0.2.0 and May v0.2.0. `diversity_mode='uncertainty'`
reproduces v0.3.0. Both are checked by tests against values recorded from the original
code.

### Bugs fixed
- `compute_routing_statistics` (v0.3.0): the "backward compat" aliases overwrote
  `expert1_accuracy` / `expert1_mean_uncertainty` with expert 0's values. The second
  expert's stats were always wrong. Keys are now 0-indexed with no aliases.
- `MixtureEDLTrainer.evaluate()` crashed on tuple outputs (Dec v0.2.0).
- `MixtureEDLTrainer.predict()` crashed (v0.3.0, inherited single-tensor version).
- `__init__` (Dec v0.2.0) reported `0.1.0` and did not export `MixtureEDLTrainer`.
- `expected_calibration_error` / accuracy broadcast (B,) vs (B, 1) targets to (B, B),
  which silently produced wrong values for raw MedMNIST labels. Targets are now flattened
  everywhere (the notebooks avoided this with `LabelFixWrapper`).
- `routing_ratio` meaning was flipped in v0.3.0. It is now again "gate mass away from
  expert 0", the same as v0.2.0.
- v0.3.0 created `history['expert{i}_acc']` but never filled it.
- Hard routing for static mode used a per-batch quantile (May v0.2.0). It is now
  computed over the whole evaluation set.
- seaborn is now optional. It was only used for one palette call and blocked import.
- `UncertaintyVisualizer` (all four plots that score predictions) compared predictions
  against raw `(B, 1)` labels: `plot_calibration_curve` silently computed the wrong
  accuracy and the other three crashed. It also crashed on a final batch of size 1
  (`.squeeze()`). Targets are now flattened and uncertainty is reshaped to `(B,)`. The
  plot style falls back to `default` when matplotlib is older than 3.6.

### New
- `MixtureEDLTrainer(inference='mean'|'gated'|'hard')` makes the inference rule
  explicit. Earlier versions mixed three different rules:
  - validation used the uniform mean,
  - the training loss used the soft gate,
  - May `evaluate()` and the notebooks' median helper used hard routing.
- `combine_expert_evidence`, `hard_route_indices`.
- `MixtureEDLLoss(diversity_mode=...)`.
- `MixtureEDLConverter(copy_weights=..., example_input=...)`. The converter warns when
  copied experts are used with static routing: identical experts get identical gradients
  and **never diverge** (verified: weight difference exactly 0 after training).
- `evaluate()` always returns `median_uncertainty_separation`, `nll`, `brier` and
  `misclass_auroc`. Mixture runs also get per-expert accuracy / AUROC and
  `expert2_routing_ratio` from the **gate** (argmax), not the quantile rule.

### Breaking changes vs v0.2.x notebooks
- The model returns `(list_of_N_evidence_tensors, gate_probs_or_None)`, not
  `(ev1, ev2[, gate])`. Unpack with `evs, gate = model(x)`.
- `MixtureEDLLoss(expert_evidences_list, targets, epoch, gate_probs=...)`.
- Per-expert keys are 0-indexed (`expert0_*`, `expert1_*`).
- `history['expert{i}_acc']` is each expert's overall validation accuracy.
- To reproduce a v0.2 notebook exactly, use the original zip it was run with; the
  v0.4.0 defaults reproduce the v0.2 loss values but not the v0.2 model API.

### Known limitations (not changed, to keep results reproducible)
- `loss_type` is unused. The classification term is always -log(alpha_y / S), which
  equals the Type-II ML loss.
- The default KL uses the full alpha. Set `mask_true_class_kl=True` for Sensoy et al.'s
  alpha-tilde.
- The regulariser adds a non-standard `0.01 * wrong-class evidence` term.
- `compute_routing_statistics` routes by a quantile on expert 0, so its
  `routed_to_other_ratio` is ~(1 - quantile) by construction.
- `MixtureEDLConverter.convert(quantile=...)` is stored on the head but never used in
  `forward`. The quantile that has an effect is `MixtureEDLLoss(quantile=...)`.
- The converter treats the last `nn.Linear` found anywhere in the model as the
  classifier head. A feature extractor that contains its own `nn.Linear` layers must be
  passed without them (or wrapped so that no `nn.Linear` is found).
- `UncertaintyVisualizer` always plots the uniform mean of the experts, whatever
  `MixtureEDLTrainer(inference=...)` is set to.
