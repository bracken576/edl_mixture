"""
Tests for EDL-Mixture package with N-expert support.
"""

import os
import sys

# Allow `python tests/test_basic.py` without installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from edl_mixture import (
    EDLConverter,
    MixtureEDLConverter,
    EDLLoss,
    MixtureEDLLoss,
    EDLTrainer,
    MixtureEDLTrainer,
    compute_uncertainty,
    compute_probability
)


def create_dummy_model(input_dim=10, hidden_dim=20, num_classes=5):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes)
    )


def create_dummy_data(n_samples=100, input_dim=10, num_classes=5, batch_size=16):
    X = torch.randn(n_samples, input_dim)
    y = torch.randint(0, num_classes, (n_samples,))
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def test_edl_converter():
    print("Testing EDL Converter...")
    model = create_dummy_model()
    edl_model = EDLConverter.convert(model, num_classes=5)
    x = torch.randn(8, 10)
    evidence = edl_model(x)
    assert evidence.shape == (8, 5)
    assert (evidence >= 0).all()
    print("  ✓ EDL Converter works correctly")


def test_mixture_converter_2_experts():
    print("Testing MixtureEDL Converter (2 experts)...")
    model = create_dummy_model()
    mixture_model = MixtureEDLConverter.convert(model, num_classes=5, num_experts=2)
    x = torch.randn(8, 10)
    expert_outputs, gate_probs = mixture_model(x)
    assert isinstance(expert_outputs, list) and len(expert_outputs) == 2
    assert gate_probs is None
    for ev in expert_outputs:
        assert ev.shape == (8, 5) and (ev >= 0).all()
    print("  ✓ MixtureEDL Converter (2 experts) works correctly")


def test_mixture_converter_n_experts():
    print("Testing MixtureEDL Converter (N experts)...")
    for n in [3, 4, 5]:
        model = create_dummy_model()
        mixture_model = MixtureEDLConverter.convert(model, num_classes=5, num_experts=n)
        expert_outputs, gate_probs = mixture_model(torch.randn(8, 10))
        assert len(expert_outputs) == n and gate_probs is None
        for ev in expert_outputs:
            assert ev.shape == (8, 5) and (ev >= 0).all()
        print(f"  ✓ {n} experts works")
    print("  ✓ MixtureEDL Converter (N experts) works correctly")


def test_mixture_learned_routing():
    print("Testing Learned Routing (N experts)...")
    for n in [2, 3, 4]:
        model = create_dummy_model()
        mixture_model = MixtureEDLConverter.convert(
            model, num_classes=5, num_experts=n,
            routing_mode='learned', gate_hidden_dim=64
        )
        expert_outputs, gate_probs = mixture_model(torch.randn(8, 10))
        assert len(expert_outputs) == n
        assert gate_probs is not None and gate_probs.shape == (8, n)
        assert torch.allclose(gate_probs.sum(dim=1), torch.ones(8), atol=1e-5)
        print(f"  ✓ {n} experts with learned routing works")
    print("  ✓ Learned Routing (N experts) works correctly")


def test_edl_loss():
    print("Testing EDL Loss...")
    loss_fn = EDLLoss(num_classes=5, annealing_step=10)
    evidence = torch.rand(8, 5) * 10
    targets = torch.randint(0, 5, (8,))
    loss_dict = loss_fn(evidence, targets, epoch=0)
    assert loss_dict['loss'].item() > 0
    assert 0 <= loss_dict['annealing_coef'] <= 1
    print("  ✓ EDL Loss works correctly")


def test_mixture_loss_n_experts():
    print("Testing MixtureEDL Loss (N experts)...")
    for n in [2, 3, 4, 5]:
        loss_fn = MixtureEDLLoss(num_classes=5, num_experts=n, annealing_step=10, diversity_weight=0.1)
        expert_evidences = [torch.rand(8, 5) * 10 for _ in range(n)]
        targets = torch.randint(0, 5, (8,))
        loss_dict = loss_fn(expert_evidences, targets, epoch=5)
        assert loss_dict['loss'].item() > 0
        for i in range(n):
            assert f'loss_expert{i}' in loss_dict
        print(f"  ✓ {n} experts loss works")
    print("  ✓ MixtureEDL Loss (N experts) works correctly")


def test_mixture_loss_with_gate():
    print("Testing MixtureEDL Loss with Gate...")
    for n in [2, 3, 4]:
        loss_fn = MixtureEDLLoss(
            num_classes=5, num_experts=n, annealing_step=10,
            routing_weight=0.5, gate_start_epoch=0
        )
        expert_evidences = [torch.rand(8, 5) * 10 for _ in range(n)]
        targets = torch.randint(0, 5, (8,))
        gate_probs = torch.softmax(torch.randn(8, n), dim=1)
        loss_dict = loss_fn(expert_evidences, targets, epoch=5, gate_probs=gate_probs)
        assert loss_dict['loss'].item() > 0
        assert 'loss_routing' in loss_dict and 'loss_collapse' in loss_dict
        print(f"  ✓ {n} experts with gate loss works")
    print("  ✓ MixtureEDL Loss with Gate works correctly")


def test_diversity_uncertainty_weighting():
    print("Testing Diversity Loss Uncertainty Weighting...")
    loss_fn = MixtureEDLLoss(num_classes=5, num_experts=3, diversity_weight=0.1, gate_start_epoch=0,
                             diversity_mode='uncertainty')
    
    # High evidence (low uncertainty) - diversity should be low-weighted
    high_ev = [torch.ones(8, 5) * 100 for _ in range(3)]
    targets = torch.randint(0, 5, (8,))
    loss_high = loss_fn(high_ev, targets, epoch=5)
    
    # Low evidence (high uncertainty) - diversity should be high-weighted
    low_ev = [torch.ones(8, 5) * 0.1 for _ in range(3)]
    loss_low = loss_fn(low_ev, targets, epoch=5)
    
    # Both should compute without error
    assert loss_high['loss_diversity'].item() >= 0
    assert loss_low['loss_diversity'].item() >= 0
    print("  ✓ Diversity uncertainty weighting works correctly")


def test_uncertainty_computation():
    print("Testing Uncertainty Computation...")
    evidence = torch.rand(8, 5) * 10
    uncertainty = compute_uncertainty(evidence, 5)
    assert uncertainty.shape == (8, 1) and (uncertainty > 0).all() and (uncertainty <= 1).all()
    probs = compute_probability(evidence)
    assert torch.allclose(probs.sum(dim=1), torch.ones(8), atol=1e-5)
    print("  ✓ Uncertainty Computation works correctly")


def test_training_loop():
    print("Testing EDL Training Loop...")
    model = create_dummy_model()
    edl_model = EDLConverter.convert(model, num_classes=5)
    loss_fn = EDLLoss(num_classes=5, annealing_step=2)
    trainer = EDLTrainer(edl_model, loss_fn)
    trainer.fit(create_dummy_data(), create_dummy_data(n_samples=50), epochs=3, verbose=False)
    assert len(trainer.history['train_loss']) == 3
    print("  ✓ EDL Training Loop works correctly")


def test_mixture_training_loop():
    print("Testing MixtureEDL Training Loop (N experts)...")
    for n in [2, 3, 4]:
        model = create_dummy_model()
        mixture_model = MixtureEDLConverter.convert(model, num_classes=5, num_experts=n)
        loss_fn = MixtureEDLLoss(num_classes=5, num_experts=n, annealing_step=2, diversity_weight=0.1)
        trainer = MixtureEDLTrainer(mixture_model, loss_fn, num_classes=5)
        trainer.fit(create_dummy_data(), create_dummy_data(n_samples=50), epochs=2, verbose=False)
        assert len(trainer.history['train_loss']) == 2
        print(f"  ✓ {n} experts training works")
    print("  ✓ MixtureEDL Training Loop (N experts) works correctly")


def test_mixture_training_learned():
    print("Testing MixtureEDL Training with Learned Routing...")
    for n in [2, 3]:
        model = create_dummy_model()
        mixture_model = MixtureEDLConverter.convert(
            model, num_classes=5, num_experts=n,
            routing_mode='learned', gate_hidden_dim=32
        )
        loss_fn = MixtureEDLLoss(
            num_classes=5, num_experts=n, annealing_step=2,
            routing_weight=0.5, gate_start_epoch=1
        )
        trainer = MixtureEDLTrainer(mixture_model, loss_fn, num_classes=5)
        trainer.fit(create_dummy_data(), create_dummy_data(n_samples=50), epochs=3, verbose=False)
        assert len(trainer.history['train_loss']) == 3
        print(f"  ✓ {n} experts learned routing trains correctly")
    print("  ✓ Learned Routing Training works correctly")


def test_annealing():
    print("Testing KL Annealing...")
    loss_fn = EDLLoss(num_classes=5, annealing_step=10)
    ev = torch.rand(8, 5) * 10
    t = torch.randint(0, 5, (8,))
    assert loss_fn(ev, t, epoch=0)['annealing_coef'] == 0.0
    assert loss_fn(ev, t, epoch=5)['annealing_coef'] == 0.5
    assert loss_fn(ev, t, epoch=10)['annealing_coef'] == 1.0
    assert loss_fn(ev, t, epoch=20)['annealing_coef'] == 1.0
    print("  ✓ KL Annealing works correctly")


def test_evidence_functions():
    print("Testing Evidence Functions...")
    model = create_dummy_model()
    for ef in ['relu', 'exp', 'softplus']:
        edl_model = EDLConverter.convert(model, num_classes=5, evidence_func=ef)
        evidence = edl_model(torch.randn(8, 10))
        assert evidence.shape == (8, 5) and (evidence >= 0).all()
    print("  ✓ All Evidence Functions work correctly")


def test_num_experts_validation():
    print("Testing num_experts validation...")
    try:
        MixtureEDLConverter.convert(create_dummy_model(), num_classes=5, num_experts=1)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("  ✓ num_experts validation works correctly")


# ============================================================================
# v0.4.0 regression tests
# ============================================================================

def _reference_inputs():
    """Fixed inputs used to record reference loss values from v0.2.0 / v0.3.0."""
    torch.manual_seed(1)
    e1, e2 = torch.rand(8, 4) * 5, torch.rand(8, 4) * 5
    targets = torch.randint(0, 4, (8,))
    gate = torch.softmax(torch.randn(8, 2), 1)
    return [e1, e2], targets, gate


def test_n2_uniform_matches_v020_reference():
    print("Testing N=2 diversity_mode='uniform' reproduces v0.2.0 loss...")
    evs, t, g = _reference_inputs()
    out = MixtureEDLLoss(num_classes=4, diversity_weight=1.0, gate_start_epoch=3)(evs, t, epoch=12, gate_probs=g)
    # Values produced by the v0.2.0 MixtureEDLLoss (archive/package_versions) on the same inputs.
    assert abs(out['loss'].item() - 3.472363) < 1e-5
    assert abs(float(out['loss_diversity']) - 0.916989) < 1e-5
    assert abs(float(out['loss_routing']) - 0.645891) < 1e-5
    assert abs(out['routing_ratio'] - 0.5638) < 1e-4
    print("  ✓ matches v0.2.0")


def test_n2_uncertainty_mode_matches_v030_reference():
    print("Testing N=2 diversity_mode='uncertainty' reproduces v0.3.0 loss...")
    evs, t, g = _reference_inputs()
    out = MixtureEDLLoss(num_classes=4, diversity_weight=1.0, gate_start_epoch=3,
                         diversity_mode='uncertainty')(evs, t, epoch=12, gate_probs=g)
    assert abs(out['loss'].item() - 3.469401) < 1e-5
    assert abs(float(out['loss_diversity']) - 0.914027) < 1e-5
    print("  ✓ matches v0.3.0")


def test_routing_stats_per_expert_accuracy():
    print("Testing per-expert accuracy is not overwritten (v0.3.0 alias bug)...")
    from edl_mixture import compute_routing_statistics
    import torch.nn.functional as F
    t = torch.randint(0, 4, (200,))
    right = F.one_hot(t, 4).float() * 20
    wrong = F.one_hot((t + 1) % 4, 4).float() * 20
    wrong[:100] *= 0.05
    stats = compute_routing_statistics([wrong, right], t, 4, 0.5)
    assert stats['expert0_overall_accuracy'] == 0.0
    assert stats['expert1_overall_accuracy'] == 1.0
    assert stats['expert1_accuracy'] == 1.0      # v0.3.0 reported 0.0 here
    print("  ✓ per-expert stats correct")


def _fixed_loader(n=64, d=10, k=5):
    g = torch.Generator().manual_seed(123)
    return DataLoader(TensorDataset(torch.randn(n, d, generator=g), torch.randint(0, k, (n,), generator=g)),
                      batch_size=16, shuffle=False)   # fixed order so runs are comparable


def test_inference_modes_respect_gate():
    print("Testing inference modes: 'mean' ignores the gate, 'gated'/'hard' use it...")
    import numpy as np
    model = MixtureEDLConverter.convert(create_dummy_model(), num_classes=5, num_experts=2,
                                        routing_mode='learned', copy_weights=False)
    head = next(m for m in model.modules() if hasattr(m, 'gate'))
    loader = _fixed_loader()
    with torch.no_grad():
        x = torch.cat([b[0] for b in loader])
        experts, _ = model.eval()(x)
    results = {}
    for mode in ('mean', 'gated', 'hard'):
        trainer = MixtureEDLTrainer(model, MixtureEDLLoss(num_classes=5), num_classes=5,
                                    device=torch.device('cpu'), inference=mode)
        for k in (0, 1):
            with torch.no_grad():
                head.gate[-1].weight.zero_()
                head.gate[-1].bias.fill_(-50.0)
                head.gate[-1].bias[k] = 50.0
            results[(mode, k)] = trainer.predict(loader, return_evidence=True)['evidence']
    assert np.allclose(results[('mean', 0)], results[('mean', 1)])
    assert not np.allclose(results[('gated', 0)], results[('gated', 1)])
    # With a saturated gate, hard routing returns exactly that expert's evidence.
    assert np.allclose(results[('hard', 0)], experts[0].numpy(), atol=1e-6)
    assert np.allclose(results[('hard', 1)], experts[1].numpy(), atol=1e-6)
    print("  ✓ gate respected in gated/hard modes only")


def test_hard_static_routing_matches_v02_rule():
    print("Testing static hard routing = May-2026 quantile rule on expert 0...")
    from edl_mixture import combine_expert_evidence
    torch.manual_seed(3)
    e1, e2 = torch.rand(100, 4) * 5, torch.rand(100, 4) * 5
    unc1 = 4 / (e1 + 1).sum(dim=1, keepdim=True)
    use_e2 = (unc1 > torch.quantile(unc1.flatten(), 0.7)).squeeze()
    expected = torch.where(use_e2.unsqueeze(1), e2, e1)        # v0.2 (May) evaluate()
    assert torch.equal(combine_expert_evidence([e1, e2], None, 'hard', 0.7), expected)
    print("  ✓ identical to v0.2 rule")


def test_kl_options_match_may_v02_reference():
    print("Testing mask_true_class_kl / kl_weight reproduce May-2026 v0.2 losses...")
    evs, t, g = _reference_inputs()
    refs = [(dict(), 3.472363, 1.488235),
            (dict(mask_true_class_kl=True), 3.475380, 1.490137),
            (dict(mask_true_class_kl=True, kl_weight=0.25), 3.946546, 1.820384)]
    for kw, mix_ref, edl_ref in refs:
        mix = MixtureEDLLoss(num_classes=4, diversity_weight=1.0, gate_start_epoch=3, **kw)
        assert abs(mix(evs, t, epoch=12, gate_probs=g)['loss'].item() - mix_ref) < 1e-5, kw
        assert abs(EDLLoss(num_classes=4, **kw)(evs[0], t, epoch=12)['loss'].item() - edl_ref) < 1e-5, kw
    print("  ✓ matches May v0.2")


def test_save_best_restores_weights():
    print("Testing fit(save_best='val_loss') restores the best epoch...")
    model = EDLConverter.convert(create_dummy_model(), num_classes=5)
    trainer = EDLTrainer(model, EDLLoss(num_classes=5, annealing_step=2), num_classes=5,
                         device=torch.device('cpu'),
                         optimizer=torch.optim.SGD(model.parameters(), lr=0.5))
    val = _fixed_loader()
    snapshots = []
    trainer.fit(create_dummy_data(), val, epochs=4, verbose=False, save_best='val_loss',
                callbacks=[lambda e, tr, va: snapshots.append(
                    {k: v.clone() for k, v in trainer.model.state_dict().items()})])
    best = trainer.history['best_epoch']
    assert best == int(torch.tensor(trainer.history['val_loss']).argmin())
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(v, snapshots[best][k])
    print(f"  ✓ restored epoch {best + 1}")


def test_mixture_evaluate_and_predict():
    print("Testing MixtureEDLTrainer.evaluate()/predict() (crashed in Dec-2025 v0.2.0)...")
    model = MixtureEDLConverter.convert(create_dummy_model(), num_classes=5, num_experts=3,
                                        routing_mode='learned')
    trainer = MixtureEDLTrainer(model, MixtureEDLLoss(num_classes=5, num_experts=3), num_classes=5,
                                device=torch.device('cpu'))
    trainer.fit(create_dummy_data(), create_dummy_data(n_samples=50), epochs=2, verbose=False)
    m = trainer.evaluate(create_dummy_data(n_samples=50), verbose=False, return_predictions=True,
                         compute_per_class_routing=True)
    for k in ('accuracy', 'balanced_accuracy', 'ece', 'nll', 'brier', 'misclass_auroc',
              'median_uncertainty_separation', 'f1_macro', 'recall_class_4',
              'expert2_routing_ratio', 'expert2_overall_accuracy', 'per_class_expert2_ratio'):
        assert k in m, k
    assert m['predictions']['expert2_routed'].shape == (50,)
    p = trainer.predict(create_dummy_data(n_samples=50), return_evidence=True)
    assert p['evidence'].shape == (50, 5) and p['uncertainty'].shape == (50,)
    assert p['probs'].shape == (50, 5) and p['maxprob'].shape == (50,)
    unlabeled = DataLoader(torch.randn(20, 10), batch_size=8)
    assert trainer.predict(unlabeled)['predictions'].shape == (20,)
    assert len(trainer.history['routing_ratio']) == 2
    assert trainer.history['routing_ratio'] is trainer.history['expert2_routing_ratio']
    assert all(len(trainer.history[f'expert{i}_acc']) == 2 for i in range(3))
    print("  ✓ evaluate, predict (labeled + unlabeled) and history work")


def test_column_targets():
    print("Testing (B, 1) targets do not broadcast in metrics...")
    from edl_mixture import expected_calibration_error, evaluate_uncertainty_quality
    ev = torch.rand(40, 5) * 10
    t = torch.randint(0, 5, (40,))
    assert expected_calibration_error(ev, t) == expected_calibration_error(ev, t.unsqueeze(1))
    assert (evaluate_uncertainty_quality(ev, t, 5)['accuracy']
            == evaluate_uncertainty_quality(ev, t.unsqueeze(1), 5)['accuracy'])
    print("  ✓ column targets handled")


def test_copied_experts_static_routing_warns():
    print("Testing warning for identical experts under static routing...")
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        MixtureEDLConverter.convert(create_dummy_model(), num_classes=5, routing_mode='static')
        assert any('identical' in str(x.message) for x in w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        MixtureEDLConverter.convert(create_dummy_model(), num_classes=5, routing_mode='static',
                                    copy_weights=False)
        assert not any('identical' in str(x.message) for x in w)
    print("  ✓ warning raised only when experts are copied")


def test_example_input_for_feature_extractor():
    print("Testing example_input for 1-channel feature extractors...")
    backbone = nn.Sequential(nn.Conv2d(1, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    try:
        MixtureEDLConverter.convert(backbone, num_classes=3)
        assert False, "default 3-channel probe should fail for a 1-channel backbone"
    except ValueError:
        pass
    m = MixtureEDLConverter.convert(backbone, num_classes=3, example_input=torch.randn(2, 1, 28, 28))
    evs, gate = m(torch.randn(5, 1, 28, 28))
    assert len(evs) == 2 and evs[0].shape == (5, 3)
    print("  ✓ example_input works")


def test_visualizer_column_targets():
    print("Testing UncertaintyVisualizer with (B, 1) targets and a size-1 last batch...")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from edl_mixture import UncertaintyVisualizer
    torch.manual_seed(0)
    X, y = torch.randn(33, 8), torch.randint(0, 3, (33, 1))   # 33 = 3 * 11, batch 32 -> last batch of 1
    model = EDLConverter.convert(nn.Sequential(nn.Linear(8, 3)), num_classes=3)
    viz = UncertaintyVisualizer()
    for bs in (32, 11):
        loader = DataLoader(TensorDataset(X, y), batch_size=bs)
        viz.plot_uncertainty_distribution(model, loader, 3)
        viz.plot_uncertainty_vs_probability(model, loader, 3)
        viz.plot_calibration_curve(model, loader, 3)
        viz.plot_comparison(model, model, loader, 3)
    plt.close('all')
    print("  ✓ visualizer handles column targets")


def run_all_tests():
    print("=" * 60)
    print("Running EDL-Mixture Package Tests")
    print("=" * 60)
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith('test_') and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as e:  # report all failures, not just the first
            failed.append(name)
            print(f"  ✗ {name}: {type(e).__name__}: {e}")
    print("=" * 60)
    print(f"{len(tests) - len(failed)}/{len(tests)} tests passed")
    if failed:
        print("FAILED:", ", ".join(failed))
        raise SystemExit(1)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)


if __name__ == '__main__':
    # Windows consoles default to cp1252, which cannot print the check marks
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, 'reconfigure'):
            _stream.reconfigure(encoding='utf-8', errors='replace')
    run_all_tests()
