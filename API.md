# EDL-Mixture API Documentation

Complete API reference for the EDL-Mixture package.

## Table of Contents

1. [Converters](#converters)
2. [Loss Functions](#loss-functions)
3. [Trainers](#trainers)
4. [Utilities](#utilities)
5. [Visualization](#visualization)

---

## Converters

### `EDLConverter`

Converts a standard PyTorch classifier to an Evidential Deep Learning (EDL) model.

#### Methods

##### `convert(model, num_classes, evidence_func='relu')`

Convert a PyTorch model to EDL.

**Parameters:**
- `model` (nn.Module): PyTorch model with final layer outputting logits
- `num_classes` (int): Number of output classes
- `evidence_func` (str): Evidence activation function
  - `'relu'`: ReLU activation (default)
  - `'exp'`: Exponential activation
  - `'softplus'`: Softplus activation

**Returns:**
- `nn.Module`: Converted EDL model

**Example:**
```python
from edl_mixture import EDLConverter
import torch.nn as nn

# Original model
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# Convert to EDL
edl_model = EDLConverter.convert(model, num_classes=10, evidence_func='relu')
```

---

### `MixtureEDLConverter`

Converts a standard classifier to a Mixture of Experts EDL model.

#### Methods

##### `convert(model, num_classes, quantile=0.5, evidence_func='relu')`

Convert a PyTorch model to MixtureEDL.

**Parameters:**
- `model` (nn.Module): PyTorch model with final layer outputting logits
- `num_classes` (int): Number of output classes
- `quantile` (float): Quantile threshold for expert routing (0-1)
  - `0.3`: Only 30% highest uncertainty samples to Expert 2 (selective)
  - `0.5`: Median split (balanced)
  - `0.7`: 70% to Expert 2 (inclusive)
- `evidence_func` (str): Evidence activation function ('relu', 'exp', 'softplus')

**Returns:**
- `nn.Module`: Converted MixtureEDL model

**Example:**
```python
from edl_mixture import MixtureEDLConverter

# Convert to MixtureEDL
mixture_model = MixtureEDLConverter.convert(
    model, 
    num_classes=10,
    quantile=0.5,
    evidence_func='relu'
)
```

---

## Loss Functions

### `EDLLoss`

Loss function for Evidential Deep Learning with KL divergence annealing.

#### Constructor

```python
EDLLoss(num_classes, annealing_step=10, loss_type='log', kl_weight=1.0)
```

**Parameters:**
- `num_classes` (int): Number of output classes
- `annealing_step` (int): Number of epochs for KL weight warmup
  - `0`: No annealing (full KL from start)
  - `10`: Linear warmup over 10 epochs (recommended)
  - `20`: Slower warmup
- `loss_type` (str): Type of classification loss
  - `'log'`: Negative log-likelihood (default, most stable)
  - `'digamma'`: Digamma-based loss
  - `'mse'`: Mean squared error
- `kl_weight` (float): Maximum weight for KL divergence term (default: 1.0)

#### Methods

##### `forward(evidence, targets, epoch=None)`

Compute EDL loss.

**Parameters:**
- `evidence` (torch.Tensor): Model output, shape (batch_size, num_classes)
- `targets` (torch.Tensor): Ground truth labels, shape (batch_size,)
- `epoch` (int, optional): Current epoch for annealing

**Returns:**
- `dict`: Dictionary containing:
  - `'loss'`: Total loss (scalar)
  - `'loss_cls'`: Classification loss component
  - `'loss_kl'`: KL divergence component
  - `'annealing_coef'`: Current annealing coefficient (0-1)

**Example:**
```python
from edl_mixture import EDLLoss
import torch

loss_fn = EDLLoss(num_classes=10, annealing_step=10, loss_type='log')

# During training
evidence = model(data)
loss_dict = loss_fn(evidence, targets, epoch=5)
loss = loss_dict['loss']
loss.backward()

print(f"Total Loss: {loss_dict['loss']:.4f}")
print(f"Classification: {loss_dict['loss_cls']:.4f}")
print(f"KL Divergence: {loss_dict['loss_kl']:.4f}")
print(f"Annealing: {loss_dict['annealing_coef']:.2f}")
```

---

### `MixtureEDLLoss`

Loss function for Mixture of Experts EDL with dual expert training.

#### Constructor

```python
MixtureEDLLoss(
    num_classes, 
    annealing_step=10, 
    loss_type='log',
    kl_weight=1.0,
    quantile=0.5,
    diversity_weight=0.1
)
```

**Parameters:**
- `num_classes` (int): Number of output classes
- `annealing_step` (int): Number of epochs for KL weight warmup
- `loss_type` (str): Type of loss ('log', 'digamma', 'mse')
- `kl_weight` (float): Maximum weight for KL divergence
- `quantile` (float): Quantile threshold for expert routing (0-1)
- `diversity_weight` (float): Weight for expert diversity loss
  - Higher values encourage more diverse expert predictions
  - Typical range: 0.05 - 0.2

#### Methods

##### `forward(evidence1, evidence2, targets, epoch=None)`

Compute MixtureEDL loss.

**Parameters:**
- `evidence1` (torch.Tensor): Evidence from Expert 1
- `evidence2` (torch.Tensor): Evidence from Expert 2
- `targets` (torch.Tensor): Ground truth labels
- `epoch` (int, optional): Current epoch

**Returns:**
- `dict`: Dictionary containing:
  - `'loss'`: Total loss
  - `'loss_expert1'`: Expert 1 loss
  - `'loss_expert2'`: Expert 2 loss
  - `'loss_diversity'`: Diversity loss
  - `'loss_kl'`: KL divergence
  - `'annealing_coef'`: Annealing coefficient
  - `'uncertainty_threshold'`: Current routing threshold
  - `'routing_ratio'`: Fraction routed to Expert 2

**Example:**
```python
from edl_mixture import MixtureEDLLoss

loss_fn = MixtureEDLLoss(
    num_classes=10,
    annealing_step=10,
    quantile=0.5,
    diversity_weight=0.1
)

# During training
evidence1 = model.expert1(data)
evidence2 = model.expert2(data)
loss_dict = loss_fn(evidence1, evidence2, targets, epoch=5)

print(f"Routing to Expert 2: {loss_dict['routing_ratio']:.2%}")
```

---

## Trainers

### `EDLTrainer`

Trainer for EDL and MixtureEDL models with automatic metric tracking.

#### Constructor

```python
EDLTrainer(model, loss_fn, optimizer=None, device=None, num_classes=None)
```

**Parameters:**
- `model` (nn.Module): EDL or MixtureEDL model
- `loss_fn` (nn.Module): Loss function (EDLLoss or MixtureEDLLoss)
- `optimizer` (torch.optim.Optimizer, optional): Optimizer (default: Adam with lr=0.001)
- `device` (torch.device, optional): Device to train on (default: auto-detect)
- `num_classes` (int, optional): Number of classes (auto-detected from loss_fn)

#### Attributes

- `history` (dict): Training history containing:
  - `'train_loss'`: List of training losses per epoch
  - `'val_loss'`: List of validation losses per epoch
  - `'train_acc'`: List of training accuracies per epoch
  - `'val_acc'`: List of validation accuracies per epoch
  - `'train_uncertainty'`: List of mean training uncertainties
  - `'val_uncertainty'`: List of mean validation uncertainties

#### Methods

##### `fit(train_loader, val_loader=None, epochs=10, verbose=True, callbacks=None)`

Train the model.

**Parameters:**
- `train_loader` (DataLoader): Training data loader
- `val_loader` (DataLoader, optional): Validation data loader
- `epochs` (int): Number of epochs to train
- `verbose` (bool): Show progress bars and summaries
- `callbacks` (list, optional): List of callback functions

**Example:**
```python
from edl_mixture import EDLTrainer

trainer = EDLTrainer(
    model=edl_model,
    loss_fn=loss_fn,
    optimizer=torch.optim.Adam(edl_model.parameters(), lr=0.001)
)

# Train
trainer.fit(
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=20,
    verbose=True
)

# Access history
print(f"Final train accuracy: {trainer.history['train_acc'][-1]:.4f}")
print(f"Final val accuracy: {trainer.history['val_acc'][-1]:.4f}")
```

##### `evaluate(loader, verbose=True)`

Evaluate model on a dataset.

**Parameters:**
- `loader` (DataLoader): Data loader
- `verbose` (bool): Show progress bar

**Returns:**
- `dict`: Metrics including accuracy, uncertainty, ECE, and uncertainty separation

**Example:**
```python
# Evaluate on test set
test_metrics = trainer.evaluate(test_loader)

print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
print(f"Mean Uncertainty: {test_metrics['mean_uncertainty']:.4f}")
print(f"ECE: {test_metrics['ece']:.4f}")
print(f"Uncertainty Separation: {test_metrics['uncertainty_separation']:.4f}")
```

##### `predict(loader)`

Get predictions and uncertainties for a dataset.

**Parameters:**
- `loader` (DataLoader): Data loader

**Returns:**
- `dict`: Dictionary containing:
  - `'evidence'`: Evidence values
  - `'predictions'`: Predicted class labels
  - `'probabilities'`: Class probabilities
  - `'uncertainty'`: Uncertainty values
  - `'targets'`: Ground truth labels

**Example:**
```python
# Get predictions
results = trainer.predict(test_loader)

predictions = results['predictions']
uncertainties = results['uncertainty']
probabilities = results['probabilities']

# Filter by confidence
confident_mask = uncertainties < 0.1
confident_preds = predictions[confident_mask]
```

---

### `MixtureEDLTrainer`

Extended trainer for MixtureEDL with expert routing statistics.

Inherits from `EDLTrainer` with additional routing metrics.

#### Additional History

- `'routing_ratio'`: Fraction of samples routed to Expert 2
- `'expert1_acc'`: Expert 1 accuracy
- `'expert2_acc'`: Expert 2 accuracy

**Example:**
```python
from edl_mixture import MixtureEDLTrainer

trainer = MixtureEDLTrainer(mixture_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20)

# Check routing statistics
print(f"Routing to Expert 2: {trainer.history['routing_ratio'][-1]:.2%}")
print(f"Expert 1 Accuracy: {trainer.history['expert1_acc'][-1]:.4f}")
print(f"Expert 2 Accuracy: {trainer.history['expert2_acc'][-1]:.4f}")
```

---

## Utilities

Collection of utility functions for uncertainty computation and evaluation.

### Uncertainty Computation

#### `compute_uncertainty(evidence, num_classes)`

Compute total uncertainty from evidence.

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor, shape (batch_size, num_classes)
- `num_classes` (int): Number of classes

**Returns:**
- `torch.Tensor`: Uncertainty values, shape (batch_size, 1)
  - Range: (0, 1], where 1 is maximum uncertainty

**Formula:** Uncertainty = K / S, where K is num_classes and S is sum of alpha

**Example:**
```python
from edl_mixture.utils import compute_uncertainty

evidence = model(data)
uncertainty = compute_uncertainty(evidence, num_classes=10)

# Higher uncertainty = less confident
high_uncertainty_mask = uncertainty > 0.5
```

---

#### `compute_probability(evidence)`

Compute class probabilities from evidence.

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor

**Returns:**
- `torch.Tensor`: Class probabilities, shape (batch_size, num_classes)
  - Each row sums to 1

**Formula:** p(y=k) = alpha_k / S

**Example:**
```python
from edl_mixture.utils import compute_probability

evidence = model(data)
probs = compute_probability(evidence)

# Get predicted class
predictions = probs.argmax(dim=1)

# Get confidence for predicted class
confidence = probs.max(dim=1)[0]
```

---

#### `compute_confidence(evidence)`

Compute confidence as maximum probability.

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor

**Returns:**
- `torch.Tensor`: Confidence values, shape (batch_size,)

**Example:**
```python
from edl_mixture.utils import compute_confidence

confidence = compute_confidence(evidence)
```

---

#### `compute_entropy(evidence)`

Compute predictive entropy.

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor

**Returns:**
- `torch.Tensor`: Entropy values, shape (batch_size,)
  - Higher entropy = more uncertain

**Example:**
```python
from edl_mixture.utils import compute_entropy

entropy = compute_entropy(evidence)
```

---

#### `compute_mutual_information(evidence)`

Compute mutual information (epistemic uncertainty).

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor

**Returns:**
- `torch.Tensor`: Mutual information values, shape (batch_size,)
  - Represents uncertainty due to lack of data

**Example:**
```python
from edl_mixture.utils import compute_mutual_information

epistemic_uncertainty = compute_mutual_information(evidence)
```

---

### Evaluation Metrics

#### `evaluate_uncertainty_quality(evidence, targets, num_classes)`

Evaluate quality of uncertainty estimates.

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor
- `targets` (torch.Tensor): Ground truth labels
- `num_classes` (int): Number of classes

**Returns:**
- `dict`: Metrics including:
  - `'mean_uncertainty_correct'`: Mean uncertainty for correct predictions
  - `'mean_uncertainty_incorrect'`: Mean uncertainty for incorrect predictions
  - `'std_uncertainty_correct'`: Std of uncertainty for correct predictions
  - `'std_uncertainty_incorrect'`: Std of uncertainty for incorrect predictions
  - `'accuracy'`: Classification accuracy
  - `'uncertainty_separation'`: Difference in mean uncertainties (higher is better)

**Example:**
```python
from edl_mixture.utils import evaluate_uncertainty_quality

metrics = evaluate_uncertainty_quality(evidence, targets, num_classes=10)

print(f"Uncertainty Separation: {metrics['uncertainty_separation']:.4f}")
print(f"Correct predictions uncertainty: {metrics['mean_uncertainty_correct']:.4f}")
print(f"Incorrect predictions uncertainty: {metrics['mean_uncertainty_incorrect']:.4f}")
```

---

#### `expected_calibration_error(evidence, targets, num_bins=15)`

Compute Expected Calibration Error (ECE).

**Parameters:**
- `evidence` (torch.Tensor): Evidence tensor
- `targets` (torch.Tensor): Ground truth labels
- `num_bins` (int): Number of bins for calibration

**Returns:**
- `float`: ECE value
  - Lower is better (< 0.1 is good)
  - 0 indicates perfect calibration

**Example:**
```python
from edl_mixture.utils import expected_calibration_error

ece = expected_calibration_error(evidence, targets, num_bins=15)
print(f"ECE: {ece:.4f}")
```

---

#### `compute_routing_statistics(evidence1, evidence2, targets, num_classes, quantile=0.5)`

Compute statistics about expert routing in MixtureEDL.

**Parameters:**
- `evidence1` (torch.Tensor): Evidence from Expert 1
- `evidence2` (torch.Tensor): Evidence from Expert 2
- `targets` (torch.Tensor): Ground truth labels
- `num_classes` (int): Number of classes
- `quantile` (float): Routing quantile

**Returns:**
- `dict`: Routing statistics including:
  - `'routing_threshold'`: Uncertainty threshold used
  - `'routed_to_expert2_ratio'`: Fraction routed to Expert 2
  - `'expert1_accuracy'`: Accuracy of Expert 1 on its samples
  - `'expert2_accuracy'`: Accuracy of Expert 2 on its samples
  - `'expert1_mean_uncertainty'`: Mean uncertainty for Expert 1 samples
  - `'expert2_mean_uncertainty'`: Mean uncertainty for Expert 2 samples

**Example:**
```python
from edl_mixture.utils import compute_routing_statistics

stats = compute_routing_statistics(evidence1, evidence2, targets, num_classes=10, quantile=0.5)

print(f"Routing Threshold: {stats['routing_threshold']:.4f}")
print(f"Routed to Expert 2: {stats['routed_to_expert2_ratio']:.2%}")
print(f"Expert 1 Accuracy: {stats['expert1_accuracy']:.4f}")
print(f"Expert 2 Accuracy: {stats['expert2_accuracy']:.4f}")
```

---

## Visualization

### `UncertaintyVisualizer`

Comprehensive visualization tools for EDL and MixtureEDL.

#### Constructor

```python
UncertaintyVisualizer(style='seaborn-v0_8-darkgrid', figsize=(10, 6))
```

**Parameters:**
- `style` (str): Matplotlib style
- `figsize` (tuple): Default figure size

#### Methods

##### `plot_uncertainty_distribution(model, loader, num_classes, device=None, save_path=None, title=None)`

Plot uncertainty distributions for correct vs incorrect predictions.

**Parameters:**
- `model` (nn.Module): Trained model
- `loader` (DataLoader): Data loader
- `num_classes` (int): Number of classes
- `device` (torch.device, optional): Device to use
- `save_path` (str, optional): Path to save figure
- `title` (str, optional): Custom title

**Example:**
```python
from edl_mixture.visualization import UncertaintyVisualizer

visualizer = UncertaintyVisualizer()

visualizer.plot_uncertainty_distribution(
    model=edl_model,
    loader=test_loader,
    num_classes=10,
    save_path='uncertainty_dist.png',
    title='EDL Uncertainty Distribution'
)
```

---

##### `plot_uncertainty_vs_probability(model, loader, num_classes, device=None, save_path=None, title=None, plot_class=None)`

Plot uncertainty vs probability scatter plot.

**Parameters:**
- `model` (nn.Module): Trained model
- `loader` (DataLoader): Data loader
- `num_classes` (int): Number of classes
- `device` (torch.device, optional): Device
- `save_path` (str, optional): Save path
- `title` (str, optional): Custom title
- `plot_class` (int, optional): Specific class to plot (default: max probability)

**Example:**
```python
visualizer.plot_uncertainty_vs_probability(
    model=edl_model,
    loader=test_loader,
    num_classes=10,
    save_path='uncertainty_prob.png',
    plot_class=None  # Use max probability
)
```

---

##### `plot_comparison(edl_model, mixture_model, loader, num_classes, device=None, save_path=None)`

Create comprehensive comparison between EDL and MixtureEDL.

Generates a 6-panel visualization:
1. Overall uncertainty distributions
2. EDL correct vs incorrect
3. MixtureEDL correct vs incorrect
4. EDL uncertainty vs probability
5. MixtureEDL uncertainty vs probability
6. Statistics comparison

**Parameters:**
- `edl_model` (nn.Module): Standard EDL model
- `mixture_model` (nn.Module): MixtureEDL model
- `loader` (DataLoader): Data loader
- `num_classes` (int): Number of classes
- `device` (torch.device, optional): Device
- `save_path` (str, optional): Save path

**Example:**
```python
visualizer.plot_comparison(
    edl_model=edl_model,
    mixture_model=mixture_model,
    loader=test_loader,
    num_classes=10,
    save_path='comparison.png'
)
```

---

##### `plot_calibration_curve(model, loader, num_classes, device=None, save_path=None, n_bins=10)`

Plot calibration curve (reliability diagram).

**Parameters:**
- `model` (nn.Module): Trained model
- `loader` (DataLoader): Data loader
- `num_classes` (int): Number of classes
- `device` (torch.device, optional): Device
- `save_path` (str, optional): Save path
- `n_bins` (int): Number of calibration bins

**Example:**
```python
visualizer.plot_calibration_curve(
    model=edl_model,
    loader=test_loader,
    num_classes=10,
    save_path='calibration.png',
    n_bins=15
)
```

---

##### `plot_training_history(history, save_path=None)`

Plot training history.

**Parameters:**
- `history` (dict): Training history from trainer
- `save_path` (str, optional): Save path

**Example:**
```python
# After training
trainer.fit(train_loader, val_loader, epochs=20)

# Plot history
visualizer.plot_training_history(
    history=trainer.history,
    save_path='training_history.png'
)
```

---

## Complete Example

Here's a complete example using the entire API:

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from edl_mixture import (
    EDLConverter,
    MixtureEDLConverter,
    EDLLoss,
    MixtureEDLLoss,
    EDLTrainer,
    UncertaintyVisualizer
)
from edl_mixture.utils import (
    compute_uncertainty,
    compute_probability,
    evaluate_uncertainty_quality,
    expected_calibration_error
)

# 1. Create model
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# 2. Convert to EDL
edl_model = EDLConverter.convert(model, num_classes=10, evidence_func='relu')

# 3. Create loss with warmup
loss_fn = EDLLoss(num_classes=10, annealing_step=10, loss_type='log')

# 4. Train
trainer = EDLTrainer(edl_model, loss_fn)
trainer.fit(train_loader, val_loader, epochs=20, verbose=True)

# 5. Evaluate
test_metrics = trainer.evaluate(test_loader)
print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
print(f"ECE: {test_metrics['ece']:.4f}")
print(f"Uncertainty Separation: {test_metrics['uncertainty_separation']:.4f}")

# 6. Get predictions with uncertainty
results = trainer.predict(test_loader)
uncertainties = results['uncertainty']
predictions = results['predictions']

# 7. Visualize
visualizer = UncertaintyVisualizer()
visualizer.plot_uncertainty_distribution(edl_model, test_loader, num_classes=10)
visualizer.plot_calibration_curve(edl_model, test_loader, num_classes=10)

# 8. Compare with MixtureEDL
mixture_model = MixtureEDLConverter.convert(model, num_classes=10, quantile=0.5)
mixture_loss = MixtureEDLLoss(num_classes=10, annealing_step=10, quantile=0.5)
mixture_trainer = EDLTrainer(mixture_model, mixture_loss)
mixture_trainer.fit(train_loader, val_loader, epochs=20)

visualizer.plot_comparison(edl_model, mixture_model, test_loader, num_classes=10)
```

---

## Tips for Best Results

1. **Always use annealing**: Set `annealing_step=10` or higher
2. **Monitor metrics**: Track uncertainty_separation (higher is better) and ECE (lower is better)
3. **Try both approaches**: Compare EDL and MixtureEDL on your data
4. **Tune quantile**: Experiment with 0.3, 0.5, 0.7 for MixtureEDL
5. **Use visualization**: Plots help understand model behavior
6. **Check calibration**: Well-calibrated models have ECE < 0.1

---

## Citation

If you use this package in your research, please cite:

```bibtex
@software{edl_mixture2025,
  author = {Bracken Sant},
  title = {EDL-Mixture: Evidential Deep Learning with Mixture of Experts},
  year = {2025},
}

@inproceedings{sensoy2018evidential,
  title={Evidential deep learning to quantify classification uncertainty},
  author={Sensoy, Murat and Kaplan, Lance and Kandemir, Melih},
  booktitle={NeurIPS},
  year={2018}
}
```
