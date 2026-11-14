"""
Trainer for EDL and MixtureEDL models.

Supports arbitrary number of experts (N >= 2) for MixtureEDL.

v0.4.0 merges the N-expert trainer (v0.3.0) with the May-2026 v0.2 API:
save_best, evaluate(compute_extra_metrics / return_predictions /
compute_per_class_routing), predict() on unlabeled loaders, NLL / Brier /
misclassification AUROC. MixtureEDLTrainer adds an explicit `inference`
rule so every metric is computed from the same combined evidence.
"""

import copy
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import (
    brier_score,
    combine_expert_evidence,
    compute_routing_statistics,
    compute_uncertainty,
    evaluate_uncertainty_quality,
    expected_calibration_error,
    flatten_targets,
    hard_route_indices,
    misclassification_auroc,
    negative_log_likelihood,
)


def _split_batch(batch):
    """(data, target) from a batch; target is None for unlabeled loaders."""
    if isinstance(batch, (tuple, list)):
        return batch[0], (batch[1] if len(batch) > 1 else None)
    return batch, None


class EDLTrainer:
    """Trainer for standard EDL models."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None,
        num_classes: Optional[int] = None
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        if optimizer is None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        else:
            self.optimizer = optimizer

        self.num_classes = num_classes or loss_fn.num_classes

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_uncertainty': [], 'val_uncertainty': [],
        }

    # ------------------------------------------------------------------
    # Hooks overridden by MixtureEDLTrainer
    # ------------------------------------------------------------------

    def _update_history_extra(self, train_metrics: Dict, val_metrics: Dict) -> None:
        pass

    def _collect(self, loader, desc: str, verbose: bool) -> Dict:
        """One pass over loader -> {'evidence': (N, C), 'targets': (N,) or None}."""
        self.model.eval()
        evidence, targets = [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc=desc, disable=not verbose):
                data, target = _split_batch(batch)
                evidence.append(self.model(data.to(self.device)).cpu())
                if target is not None:
                    targets.append(flatten_targets(target).cpu())
        return {'evidence': torch.cat(evidence),
                'targets': torch.cat(targets) if targets else None}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, train_loader, val_loader=None, epochs=10, verbose=True, callbacks=None,
            save_best: Optional[str] = None):
        """
        Train the model.

        save_best: None (keep final-epoch weights), 'val_acc' or 'val_loss'
            (restore the best validation epoch's weights at the end).
            Requires val_loader.
        """
        if save_best not in (None, 'val_acc', 'val_loss'):
            raise ValueError(f"save_best must be None, 'val_acc' or 'val_loss'; got {save_best!r}")
        if save_best is not None and val_loader is None:
            raise ValueError("save_best requires val_loader")

        best_score = -math.inf if save_best == 'val_acc' else math.inf
        best_epoch, best_state = -1, None

        for epoch in range(epochs):
            self.loss_fn.current_epoch = epoch
            if hasattr(self.loss_fn, 'edl_loss'):
                self.loss_fn.edl_loss.current_epoch = epoch

            train_metrics = self._train_epoch(train_loader, epoch, verbose)
            val_metrics = self._validate_epoch(val_loader, epoch, verbose) if val_loader is not None else {}

            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['train_uncertainty'].append(train_metrics['mean_uncertainty'])
            if val_loader is not None:
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['accuracy'])
                self.history['val_uncertainty'].append(val_metrics['mean_uncertainty'])
            self._update_history_extra(train_metrics, val_metrics)

            if save_best is not None:
                current = val_metrics['accuracy'] if save_best == 'val_acc' else val_metrics['loss']
                better = current > best_score if save_best == 'val_acc' else current < best_score
                if better:
                    best_score, best_epoch = current, epoch
                    best_state = copy.deepcopy(self.model.state_dict())

            if verbose:
                self._print_epoch_summary(epoch, train_metrics, val_metrics)
            if callbacks:
                for cb in callbacks:
                    cb(epoch, train_metrics, val_metrics)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.history['best_epoch'] = best_epoch
            if verbose:
                print(f"\nRestored best weights from epoch {best_epoch + 1} ({save_best} = {best_score:.4f})")

        return self.history

    def _train_epoch(self, loader, epoch, verbose):
        self.model.train()
        total_loss = 0
        all_preds, all_targets, all_uncerts = [], [], []

        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Train]', disable=not verbose)
        for data, target in pbar:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()

            evidence = self.model(data)
            loss_dict = self.loss_fn(evidence, target, epoch)
            loss = loss_dict['loss']
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            with torch.no_grad():
                alpha = evidence + 1
                probs = alpha / alpha.sum(dim=1, keepdim=True)
                all_preds.append(probs.argmax(dim=1).cpu())
                all_targets.append(flatten_targets(target).cpu())
                all_uncerts.append(compute_uncertainty(evidence, self.num_classes).cpu())

            if verbose:
                pbar.set_postfix(loss=loss.item(), annealing=loss_dict.get('annealing_coef', 0.0))

        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        return {
            'loss': total_loss / len(loader),
            'accuracy': (all_preds == all_targets).float().mean().item(),
            'mean_uncertainty': torch.cat(all_uncerts).mean().item()
        }

    def _validate_epoch(self, loader, epoch, verbose):
        self.model.eval()
        total_loss = 0
        all_evidence, all_targets = [], []

        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Val]', disable=not verbose)
        with torch.no_grad():
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                evidence = self.model(data)
                total_loss += self.loss_fn(evidence, target, epoch)['loss'].item()
                all_evidence.append(evidence.cpu())
                all_targets.append(flatten_targets(target).cpu())

        return self._summary_metrics(torch.cat(all_evidence), torch.cat(all_targets),
                                     total_loss / len(loader))

    def _summary_metrics(self, evidence, targets, loss) -> Dict:
        """Per-epoch validation metrics from a single combined evidence tensor."""
        probs = (evidence + 1) / (evidence + 1).sum(dim=1, keepdim=True)
        return {
            'loss': loss,
            'mean_uncertainty': compute_uncertainty(evidence, self.num_classes).mean().item(),
            'ece': expected_calibration_error(evidence, targets),
            **evaluate_uncertainty_quality(evidence, targets, self.num_classes),
            'accuracy': (probs.argmax(dim=1) == targets).float().mean().item(),
        }

    def _print_epoch_summary(self, epoch, train_metrics, val_metrics):
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"Uncertainty: {train_metrics['mean_uncertainty']:.4f}")
        if val_metrics:
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"Uncertainty: {val_metrics['mean_uncertainty']:.4f}")
            if 'uncertainty_separation' in val_metrics:
                print(f"          Uncertainty Sep: {val_metrics['uncertainty_separation']:.4f}, "
                      f"ECE: {val_metrics['ece']:.4f}")

    # ------------------------------------------------------------------
    # Evaluation / prediction
    # ------------------------------------------------------------------

    def predict(self, loader, return_evidence: bool = False, verbose: bool = False) -> Dict:
        """
        Inference without labeled metrics. Loader may yield data tensors,
        (data,) or (data, target).

        Returns numpy arrays: 'predictions' (N,), 'probs' (N, K), 'maxprob' (N,),
        'uncertainty' (N,), plus 'targets' if the loader has labels and
        'evidence' (N, K) if return_evidence.
        """
        out = self._collect(loader, 'Predicting', verbose)
        evidence = out['evidence']
        probs = ((evidence + 1) / (evidence + 1).sum(dim=1, keepdim=True)).numpy()
        result = {
            'predictions': probs.argmax(axis=1),
            'probs': probs,
            'maxprob': probs.max(axis=1),
            'uncertainty': compute_uncertainty(evidence, self.num_classes).reshape(-1).numpy(),
        }
        if out['targets'] is not None:
            result['targets'] = out['targets'].numpy()
        if return_evidence:
            result['evidence'] = evidence.numpy()
        for k in ('expert_routed', 'expert2_routed'):
            if k in out:
                result[k] = out[k]
        return result

    def evaluate(
        self,
        loader: DataLoader,
        verbose: bool = True,
        compute_extra_metrics: bool = True,
        return_predictions: bool = False,
    ) -> Dict:
        """
        Classification and uncertainty metrics from one pass over loader.

        Always: accuracy, balanced_accuracy, mcc, kappa, mean_uncertainty,
        mean_uncertainty_correct/incorrect, uncertainty_separation (means),
        median_uncertainty_separation, ece, and binary or multiclass
        precision/recall/f1/auc metrics.
        compute_extra_metrics (default True; cheap): nll, brier, misclass_auroc.
        return_predictions: adds a 'predictions' sub-dict of per-sample numpy
        arrays (uncertainty, correct, predictions, targets, probs, maxprob).
        """
        out = self._collect(loader, 'Evaluating', verbose)
        metrics, per_sample = self._metrics_from_evidence(out['evidence'], out['targets'],
                                                          compute_extra_metrics)
        if verbose:
            self._print_evaluation(metrics, "Evaluation Results")
        if return_predictions:
            metrics['predictions'] = per_sample
        return metrics

    def _metrics_from_evidence(self, evidence, targets_t, compute_extra_metrics=True):
        from sklearn.metrics import (
            accuracy_score, recall_score, precision_score, f1_score,
            roc_auc_score, confusion_matrix, balanced_accuracy_score,
            matthews_corrcoef, cohen_kappa_score
        )

        if targets_t is None:
            raise ValueError("evaluate() needs a labeled loader; use predict() for unlabeled data")
        targets = targets_t.numpy()
        probs = ((evidence + 1) / (evidence + 1).sum(dim=1, keepdim=True)).numpy()
        predictions = probs.argmax(axis=1)
        uncertainty = compute_uncertainty(evidence, self.num_classes).reshape(-1).numpy()
        correct = predictions == targets

        both = correct.any() and (~correct).any()
        metrics = {
            'accuracy': accuracy_score(targets, predictions),
            'balanced_accuracy': balanced_accuracy_score(targets, predictions),
            'mcc': matthews_corrcoef(targets, predictions),
            'kappa': cohen_kappa_score(targets, predictions),
            'mean_uncertainty': float(uncertainty.mean()),
            'mean_uncertainty_correct': float(uncertainty[correct].mean()) if correct.any() else float('nan'),
            'mean_uncertainty_incorrect': float(uncertainty[~correct].mean()) if (~correct).any() else float('nan'),
            'uncertainty_separation': float(uncertainty[~correct].mean() - uncertainty[correct].mean()) if both else 0.0,
            'median_uncertainty_separation': float(np.median(uncertainty[~correct]) - np.median(uncertainty[correct])) if both else 0.0,
            'ece': expected_calibration_error(evidence, targets_t),
        }
        if compute_extra_metrics:
            metrics['nll'] = negative_log_likelihood(evidence, targets_t)
            metrics['brier'] = brier_score(evidence, targets_t)
            metrics['misclass_auroc'] = misclassification_auroc(uncertainty, correct)

        if self.num_classes == 2:
            tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
            metrics['recall'] = recall_score(targets, predictions, zero_division=0)
            metrics['precision'] = precision_score(targets, predictions, zero_division=0)
            metrics['f1'] = f1_score(targets, predictions, zero_division=0)
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            try:
                metrics['auc'] = roc_auc_score(targets, probs[:, 1])
            except ValueError:
                metrics['auc'] = float('nan')   # only one class present
        else:
            for avg in ('micro', 'macro', 'weighted'):
                metrics[f'recall_{avg}'] = recall_score(targets, predictions, average=avg, zero_division=0)
                metrics[f'precision_{avg}'] = precision_score(targets, predictions, average=avg, zero_division=0)
                metrics[f'f1_{avg}'] = f1_score(targets, predictions, average=avg, zero_division=0)
            for mc in ('ovr', 'ovo'):
                try:
                    metrics[f'auc_{mc}'] = roc_auc_score(targets, probs, multi_class=mc, average='macro')
                except ValueError:
                    metrics[f'auc_{mc}'] = float('nan')   # a class is missing from targets
            labels = list(range(self.num_classes))
            per_r = recall_score(targets, predictions, labels=labels, average=None, zero_division=0)
            per_p = precision_score(targets, predictions, labels=labels, average=None, zero_division=0)
            per_f = f1_score(targets, predictions, labels=labels, average=None, zero_division=0)
            for i in labels:
                metrics[f'recall_class_{i}'] = per_r[i]
                metrics[f'precision_class_{i}'] = per_p[i]
                metrics[f'f1_class_{i}'] = per_f[i]

        per_sample = {'uncertainty': uncertainty, 'correct': correct, 'predictions': predictions,
                      'targets': targets, 'probs': probs, 'maxprob': probs.max(axis=1)}
        return metrics, per_sample

    def _print_evaluation(self, m: Dict, header: str, extra_lines=None) -> None:
        print("\n" + "=" * 70)
        print(header)
        print("=" * 70)
        print(f"Accuracy {m['accuracy']:.4f}   Balanced {m['balanced_accuracy']:.4f}   "
              f"MCC {m['mcc']:.4f}   Kappa {m['kappa']:.4f}")
        if self.num_classes == 2:
            print(f"Recall {m['recall']:.4f}  Precision {m['precision']:.4f}  "
                  f"Specificity {m['specificity']:.4f}  F1 {m['f1']:.4f}  AUC {m['auc']:.4f}")
        else:
            print(f"Macro: Recall {m['recall_macro']:.4f}  Precision {m['precision_macro']:.4f}  "
                  f"F1 {m['f1_macro']:.4f}  AUC(OvR) {m['auc_ovr']:.4f}")
        print(f"Uncertainty: mean {m['mean_uncertainty']:.4f}  sep(mean) {m['uncertainty_separation']:.4f}  "
              f"sep(median) {m['median_uncertainty_separation']:.4f}  ECE {m['ece']:.4f}")
        if 'nll' in m:
            print(f"NLL {m['nll']:.4f}  Brier {m['brier']:.4f}  Misclass AUROC {m['misclass_auroc']:.4f}")
        for line in extra_lines or []:
            print(line)
        print("=" * 70)


class MixtureEDLTrainer(EDLTrainer):
    """
    Trainer for MixtureEDL models with N experts.

    inference: how expert evidence is combined for every metric and prediction.
        'mean'  - uniform average of experts (default). Used by per-epoch
                  validation in all versions and by evaluate() in the Dec-2025
                  package (PathMNIST results).
        'gated' - gate-weighted average; the same mixture the training loss
                  optimises. Equals 'mean' for static routing.
        'hard'  - each sample uses one expert (gate argmax, or the quantile rule
                  for static routing). Used by evaluate()/predict() in the
                  May-2026 v0.2 package and by the median-uncertainty helper in
                  the notebooks. The threshold is computed over the whole
                  evaluation set, not per batch.
    """

    def __init__(self, model, loss_fn, optimizer=None, device=None, num_classes=None,
                 inference: str = 'mean'):
        if inference not in ('mean', 'gated', 'hard'):
            raise ValueError(f"inference must be 'mean', 'gated' or 'hard', got {inference!r}")
        super().__init__(model, loss_fn, optimizer, device, num_classes)
        self.inference = inference
        self.quantile = getattr(loss_fn, 'quantile', 0.7)
        self.num_experts = getattr(loss_fn, 'num_experts', 2)
        # Fraction of validation samples the gate (argmax) sends away from expert 0;
        # 'routing_ratio' is an alias of the same list (May-2026 v0.2 naming).
        self.history['expert2_routing_ratio'] = []
        self.history['routing_ratio'] = self.history['expert2_routing_ratio']
        # Soft gate mass away from expert 0 during training (from the loss).
        self.history['train_gate_mass_away'] = []
        for i in range(self.num_experts):
            self.history[f'expert{i}_acc'] = []   # 0-indexed overall val accuracy

    def _combine(self, expert_evidences, gate_probs):
        return combine_expert_evidence(expert_evidences, gate_probs, self.inference, self.quantile)

    def _forward_all(self, loader, desc, verbose, compute_loss_epoch=None):
        """One pass collecting every expert's evidence, the gate, targets and loss."""
        self.model.eval()
        experts, gates, targets = None, [], []
        total_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(loader, desc=desc, disable=not verbose):
                data, target = _split_batch(batch)
                data = data.to(self.device)
                expert_evidences, gate_probs = self.model(data)
                if compute_loss_epoch is not None:
                    total_loss += self.loss_fn(expert_evidences, target.to(self.device),
                                               compute_loss_epoch, gate_probs=gate_probs)['loss'].item()
                if experts is None:
                    experts = [[] for _ in expert_evidences]
                for i, ev in enumerate(expert_evidences):
                    experts[i].append(ev.cpu())
                if gate_probs is not None:
                    gates.append(gate_probs.cpu())
                if target is not None:
                    targets.append(flatten_targets(target).cpu())
        experts = [torch.cat(e) for e in experts]
        gates = torch.cat(gates) if gates else None
        targets = torch.cat(targets) if targets else None
        return experts, gates, targets, total_loss / max(len(loader), 1)

    def _collect(self, loader, desc, verbose):
        experts, gates, targets, _ = self._forward_all(loader, desc, verbose)
        routed = hard_route_indices(experts, gates, self.quantile)
        return {
            'evidence': self._combine(experts, gates),
            'targets': targets,
            'experts': experts,
            'gates': gates,
            'expert_routed': routed.numpy(),
            'expert2_routed': (routed != 0).numpy(),
        }

    def _update_history_extra(self, train_metrics, val_metrics):
        self.history['train_gate_mass_away'].append(train_metrics.get('gate_mass_away', float('nan')))
        self.history['expert2_routing_ratio'].append(val_metrics.get('expert2_routing_ratio', float('nan')))
        for i in range(self.num_experts):
            self.history[f'expert{i}_acc'].append(
                val_metrics.get(f'expert{i}_overall_accuracy', float('nan')))

    def _train_epoch(self, loader, epoch, verbose):
        self.model.train()
        total_loss = 0
        gate_mass = []
        all_preds, all_targets, all_uncerts = [], [], []

        pbar = tqdm(loader, desc=f'Epoch {epoch+1} [Train]', disable=not verbose)
        for data, target in pbar:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()

            expert_evidences, gate_probs = self.model(data)
            loss_dict = self.loss_fn(expert_evidences, target, epoch, gate_probs=gate_probs)
            loss = loss_dict['loss']
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            gate_mass.append(loss_dict.get('routing_ratio', float('nan')))

            with torch.no_grad():
                # Training-set metrics use batch-level combination (quantile
                # for static 'hard' routing is therefore per batch here only).
                combined = self._combine([ev.detach() for ev in expert_evidences],
                                         gate_probs.detach() if gate_probs is not None else None)
                alpha = combined + 1
                probs = alpha / alpha.sum(dim=1, keepdim=True)
                all_preds.append(probs.argmax(dim=1).cpu())
                all_targets.append(flatten_targets(target).cpu())
                all_uncerts.append(compute_uncertainty(combined, self.num_classes).cpu())

            if verbose:
                pbar.set_postfix(loss=loss.item(), annealing=loss_dict.get('annealing_coef', 0.0))

        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        return {
            'loss': total_loss / len(loader),
            'accuracy': (all_preds == all_targets).float().mean().item(),
            'mean_uncertainty': torch.cat(all_uncerts).mean().item(),
            'gate_mass_away': float(np.nanmean(gate_mass)) if gate_mass else float('nan'),
        }

    def _validate_epoch(self, loader, epoch, verbose):
        experts, gates, targets, loss = self._forward_all(
            loader, f'Epoch {epoch+1} [Val]', verbose, compute_loss_epoch=epoch)
        metrics = self._summary_metrics(self._combine(experts, gates), targets, loss)
        metrics.update(compute_routing_statistics(experts, targets, self.num_classes, self.quantile))
        routed = hard_route_indices(experts, gates, self.quantile)
        metrics['expert2_routing_ratio'] = float((routed != 0).float().mean().item())
        return metrics

    def evaluate(
        self,
        loader: DataLoader,
        verbose: bool = True,
        compute_extra_metrics: bool = True,
        return_predictions: bool = False,
        compute_per_class_routing: bool = False,
    ) -> Dict:
        """
        Same metrics as EDLTrainer.evaluate(), computed from the evidence
        combined with self.inference, plus routing information:
          expert2_routing_ratio  fraction routed away from expert 0
                                 (gate argmax, or quantile rule if static)
          expert{i}_overall_accuracy, expert{i}_misclass_auroc  per expert
          per_class_expert2_ratio (if compute_per_class_routing)
        return_predictions adds 'expert_routed' (index) and 'expert2_routed'
        (bool) to the per-sample arrays.
        """
        out = self._collect(loader, 'Evaluating', verbose)
        metrics, per_sample = self._metrics_from_evidence(out['evidence'], out['targets'],
                                                          compute_extra_metrics)
        metrics['inference'] = self.inference
        routed_away = out['expert2_routed']
        metrics['expert2_routing_ratio'] = float(routed_away.mean())

        targets = out['targets']
        for i, ev in enumerate(out['experts']):
            p = (ev + 1) / (ev + 1).sum(dim=1, keepdim=True)
            correct_i = (p.argmax(dim=1) == targets).numpy()
            metrics[f'expert{i}_overall_accuracy'] = float(correct_i.mean())
            if compute_extra_metrics:
                metrics[f'expert{i}_misclass_auroc'] = misclassification_auroc(
                    compute_uncertainty(ev, self.num_classes).reshape(-1), correct_i)

        if compute_per_class_routing:
            t = targets.numpy()
            metrics['per_class_expert2_ratio'] = [
                float(routed_away[t == c].mean()) if (t == c).any() else float('nan')
                for c in range(self.num_classes)
            ]

        if verbose:
            extra = [f"Inference: {self.inference}   "
                     f"Expert-2 routing ratio: {metrics['expert2_routing_ratio']:.4f}",
                     "Per-expert accuracy: " + "  ".join(
                         f"E{i} {metrics[f'expert{i}_overall_accuracy']:.4f}"
                         for i in range(len(out['experts'])))]
            if compute_per_class_routing:
                extra.append("Per-class E2 routing: " + "  ".join(
                    f"{c}:{r:.2f}" for c, r in enumerate(metrics['per_class_expert2_ratio'])))
            self._print_evaluation(metrics, "MixtureEDL Evaluation Results", extra)

        if return_predictions:
            per_sample['expert_routed'] = out['expert_routed']
            per_sample['expert2_routed'] = routed_away
            metrics['predictions'] = per_sample
        return metrics
