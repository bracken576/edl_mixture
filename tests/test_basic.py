"""
Basic tests for EDL-Mixture package
"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from edl_mixture import (
    EDLConverter,
    MixtureEDLConverter,
    EDLLoss,
    MixtureEDLLoss,
    EDLTrainer,
    compute_uncertainty,
    compute_probability
)


def create_dummy_model(input_dim=10, hidden_dim=20, num_classes=5):
    """Create a simple dummy model for testing."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes)
    )


def create_dummy_data(n_samples=100, input_dim=10, num_classes=5, batch_size=16):
    """Create dummy dataset and loader."""
    X = torch.randn(n_samples, input_dim)
    y = torch.randint(0, num_classes, (n_samples,))
    
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return loader


def test_edl_converter():
    """Test EDL model conversion."""
    print("Testing EDL Converter...")
    
    model = create_dummy_model()
    num_classes = 5
    
    # Convert to EDL
    edl_model = EDLConverter.convert(model, num_classes=num_classes)
    
    # Test forward pass
    x = torch.randn(8, 10)
    evidence = edl_model(x)
    
    assert evidence.shape == (8, num_classes), f"Expected shape (8, {num_classes}), got {evidence.shape}"
    assert (evidence >= 0).all(), "Evidence should be non-negative"
    
    print("  ✓ EDL Converter works correctly")


def test_mixture_converter():
    """Test MixtureEDL model conversion."""
    print("Testing MixtureEDL Converter...")
    
    model = create_dummy_model()
    num_classes = 5
    
    # Convert to MixtureEDL
    mixture_model = MixtureEDLConverter.convert(
        model, 
        num_classes=num_classes,
        quantile=0.5
    )
    
    # Test forward pass
    x = torch.randn(8, 10)
    evidence = mixture_model(x)
    
    assert evidence.shape == (8, num_classes), f"Expected shape (8, {num_classes}), got {evidence.shape}"
    assert (evidence >= 0).all(), "Evidence should be non-negative"
    
    print("  ✓ MixtureEDL Converter works correctly")


def test_edl_loss():
    """Test EDL loss function."""
    print("Testing EDL Loss...")
    
    num_classes = 5
    batch_size = 8
    
    loss_fn = EDLLoss(num_classes=num_classes, annealing_step=10)
    
    # Create dummy evidence and targets
    evidence = torch.rand(batch_size, num_classes) * 10
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Compute loss
    loss_dict = loss_fn(evidence, targets, epoch=0)
    
    assert 'loss' in loss_dict, "Loss dict should contain 'loss'"
    assert 'loss_cls' in loss_dict, "Loss dict should contain 'loss_cls'"
    assert 'loss_kl' in loss_dict, "Loss dict should contain 'loss_kl'"
    assert 'annealing_coef' in loss_dict, "Loss dict should contain 'annealing_coef'"
    
    assert loss_dict['loss'].item() > 0, "Loss should be positive"
    assert 0 <= loss_dict['annealing_coef'] <= 1, "Annealing coef should be in [0, 1]"
    
    print("  ✓ EDL Loss works correctly")


def test_mixture_loss():
    """Test MixtureEDL loss function."""
    print("Testing MixtureEDL Loss...")
    
    num_classes = 5
    batch_size = 8
    
    loss_fn = MixtureEDLLoss(
        num_classes=num_classes,
        annealing_step=10,
        quantile=0.5
    )
    
    # Create dummy evidence and targets
    evidence1 = torch.rand(batch_size, num_classes) * 10
    evidence2 = torch.rand(batch_size, num_classes) * 10
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Compute loss
    loss_dict = loss_fn(evidence1, evidence2, targets, epoch=0)
    
    assert 'loss' in loss_dict, "Loss dict should contain 'loss'"
    assert 'loss_expert1' in loss_dict, "Loss dict should contain 'loss_expert1'"
    assert 'loss_expert2' in loss_dict, "Loss dict should contain 'loss_expert2'"
    
    assert loss_dict['loss'].item() > 0, "Loss should be positive"
    
    print("  ✓ MixtureEDL Loss works correctly")


def test_uncertainty_computation():
    """Test uncertainty computation utilities."""
    print("Testing Uncertainty Computation...")
    
    num_classes = 5
    batch_size = 8
    
    # Create dummy evidence
    evidence = torch.rand(batch_size, num_classes) * 10
    
    # Compute uncertainty
    uncertainty = compute_uncertainty(evidence, num_classes)
    
    assert uncertainty.shape == (batch_size, 1), f"Expected shape (8, 1), got {uncertainty.shape}"
    assert (uncertainty > 0).all(), "Uncertainty should be positive"
    assert (uncertainty <= 1).all(), "Uncertainty should be <= 1"
    
    # Compute probabilities
    probs = compute_probability(evidence)
    
    assert probs.shape == (batch_size, num_classes), f"Expected shape (8, {num_classes}), got {probs.shape}"
    assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size), atol=1e-5), "Probabilities should sum to 1"
    
    print("  ✓ Uncertainty Computation works correctly")


def test_training_loop():
    """Test basic training loop."""
    print("Testing Training Loop...")
    
    # Create model and data
    model = create_dummy_model()
    num_classes = 5
    edl_model = EDLConverter.convert(model, num_classes=num_classes)
    
    train_loader = create_dummy_data()
    val_loader = create_dummy_data(n_samples=50)
    
    # Create loss and trainer
    loss_fn = EDLLoss(num_classes=num_classes, annealing_step=2)
    trainer = EDLTrainer(edl_model, loss_fn)
    
    # Train for a few epochs
    trainer.fit(train_loader, val_loader, epochs=3, verbose=False)
    
    # Check history
    assert len(trainer.history['train_loss']) == 3, "Should have 3 epochs of training loss"
    assert len(trainer.history['val_loss']) == 3, "Should have 3 epochs of validation loss"
    
    print("  ✓ Training Loop works correctly")


def test_annealing():
    """Test KL annealing."""
    print("Testing KL Annealing...")
    
    num_classes = 5
    annealing_step = 10
    
    loss_fn = EDLLoss(num_classes=num_classes, annealing_step=annealing_step)
    
    # Test annealing at different epochs
    evidence = torch.rand(8, num_classes) * 10
    targets = torch.randint(0, num_classes, (8,))
    
    loss_dict_0 = loss_fn(evidence, targets, epoch=0)
    loss_dict_5 = loss_fn(evidence, targets, epoch=5)
    loss_dict_10 = loss_fn(evidence, targets, epoch=10)
    loss_dict_20 = loss_fn(evidence, targets, epoch=20)
    
    # Check annealing coefficient increases
    assert loss_dict_0['annealing_coef'] == 0.0, "Epoch 0 should have annealing_coef = 0"
    assert loss_dict_5['annealing_coef'] == 0.5, "Epoch 5 should have annealing_coef = 0.5"
    assert loss_dict_10['annealing_coef'] == 1.0, "Epoch 10 should have annealing_coef = 1.0"
    assert loss_dict_20['annealing_coef'] == 1.0, "Epoch 20 should have annealing_coef = 1.0"
    
    print("  ✓ KL Annealing works correctly")


def test_evidence_functions():
    """Test different evidence functions."""
    print("Testing Evidence Functions...")
    
    model = create_dummy_model()
    num_classes = 5
    
    for evidence_func in ['relu', 'exp', 'softplus']:
        edl_model = EDLConverter.convert(model, num_classes=num_classes, evidence_func=evidence_func)
        
        x = torch.randn(8, 10)
        evidence = edl_model(x)
        
        assert evidence.shape == (8, num_classes)
        assert (evidence >= 0).all(), f"Evidence should be non-negative for {evidence_func}"
    
    print("  ✓ All Evidence Functions work correctly")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("Running EDL-Mixture Package Tests")
    print("="*60)
    print()
    
    try:
        test_edl_converter()
        test_mixture_converter()
        test_edl_loss()
        test_mixture_loss()
        test_uncertainty_computation()
        test_annealing()
        test_evidence_functions()
        test_training_loop()
        
        print()
        print("="*60)
        print("ALL TESTS PASSED! ✓")
        print("="*60)
        
    except AssertionError as e:
        print()
        print("="*60)
        print(f"TEST FAILED: {e}")
        print("="*60)
        raise
    except Exception as e:
        print()
        print("="*60)
        print(f"ERROR: {e}")
        print("="*60)
        raise


if __name__ == '__main__':
    run_all_tests()
