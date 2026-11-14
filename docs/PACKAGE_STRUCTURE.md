# Package Structure (v0.4.0)

`edl_mixture` provides Evidential Deep Learning (EDL) and a Mixture-of-Experts variant
(MixtureEDL / MEDL) for PyTorch classifiers, with conversion, losses, a trainer and
plotting.

## Repository layout

```
edl_mixture/                 repository root
├── pyproject.toml           build config, dependencies, tool settings
├── MANIFEST.in              files included in the sdist
├── README.md                overview and usage
├── API.md                   full API reference
├── ROUTING_GUIDE.md         static vs learned routing, inference rules
├── CHANGELOG.md             version history, fixed bugs, known limitations
├── CONTRIBUTING.md
├── LICENSE                  MIT
│
├── edl_mixture/             the package
│   ├── __init__.py          public exports, __version__
│   ├── converters.py        EDLConverter, MixtureEDLConverter, heads, EDLWrapper
│   ├── losses.py            EDLLoss, MixtureEDLLoss
│   ├── trainer.py           EDLTrainer, MixtureEDLTrainer
│   ├── utils.py             uncertainty, metrics, expert combination helpers
│   ├── visualization.py     UncertaintyVisualizer
│   └── py.typed
│
├── examples/                MNIST scripts (need torchvision)
│   ├── example_edl.py
│   ├── example_mixture.py
│   ├── example_routing_comparison.py
│   └── example_comparison.py
│
├── docs/
│   ├── QUICKSTART.md
│   └── PACKAGE_STRUCTURE.md (this file)
│
└── tests/
    ├── __init__.py
    └── test_basic.py        plain-Python test suite, also collected by pytest
```

## Modules

### `converters.py`

- **`EDLConverter.convert`**: deep-copies a model, replaces its last `nn.Linear` with a
  `num_classes`-way head (or appends one to a feature extractor) and wraps it in
  `EDLWrapper`, which applies the evidence function (`relu`, `exp`, `softplus`).
- **`MixtureEDLConverter.convert`**: the same with `num_experts >= 2` heads.
  - `MixtureHead` (static routing): `forward` returns `(list_of_expert_outputs, None)`.
  - `LearnedMixtureHead` (learned routing): adds a gating MLP and returns
    `(list_of_expert_outputs, gate_probs)`.
- `FeatureExtractorWrapper` joins a feature extractor and a head.

### `losses.py`

- **`EDLLoss`**: `-log(alpha_y / S)` plus an annealed regulariser (KL to the uniform
  Dirichlet and a small wrong-class-evidence penalty).
- **`MixtureEDLLoss`**: the EDL loss on the (gate-weighted or uniform) mixture, plus
  per-expert auxiliary losses, an optional pairwise diversity term, and for learned
  routing a routing KL and a collapse penalty.

### `trainer.py`

- **`EDLTrainer`**: `fit` (with `save_best`), `evaluate`, `predict`, and a `history` dict.
- **`MixtureEDLTrainer`**: the same for expert models. The `inference` argument
  (`'mean'`, `'gated'`, `'hard'`) selects how experts are combined for every metric and
  prediction. Adds routing statistics and per-expert metrics.

### `utils.py`

Uncertainty and probability from evidence, calibration and scoring metrics (ECE, NLL,
Brier, misclassification AUROC, uncertainty separation), and the multi-expert helpers
`combine_expert_evidence`, `hard_route_indices` and `compute_routing_statistics`.
`flatten_targets` makes `(B,)` and `(B, 1)` labels equivalent everywhere.

### `visualization.py`

`UncertaintyVisualizer`: uncertainty distributions, uncertainty vs probability,
reliability diagrams, an EDL vs MixtureEDL comparison and training-history plots.
Seaborn is optional.

See [../API.md](../API.md) for signatures and return values.

## Dependencies

Runtime (from `pyproject.toml`): `torch>=1.9`, `numpy>=1.19`, `matplotlib>=3.3`,
`scipy>=1.5`, `scikit-learn>=1.0`, `tqdm>=4.50`.

Optional extras: `dev` (pytest, pytest-cov, black, flake8, mypy), `docs` (sphinx),
`examples` (torchvision, jupyter, seaborn).

## Testing

```bash
python tests/test_basic.py      # no pytest needed
python -m pytest tests          # if pytest is installed (pip install -e ".[dev]")
```

The tests cover conversion, both losses for 2-5 experts, numerical agreement with the
v0.2.0 and v0.3.0 loss values, training loops, learned routing, KL annealing, evidence
functions, `save_best`, `evaluate`/`predict`, the three inference rules, `(B, 1)` label
handling (metrics and plots) and converter warnings.

## Versions

The history of the four earlier copies of this package and the bugs fixed by v0.4.0 is in
[../CHANGELOG.md](../CHANGELOG.md).

## Citation

```bibtex
@inproceedings{sensoy2018evidential,
  title     = {Evidential deep learning to quantify classification uncertainty},
  author    = {Sensoy, Murat and Kaplan, Lance and Kandemir, Melih},
  booktitle = {NeurIPS},
  year      = {2018}
}
```

## License

MIT. See [../LICENSE](../LICENSE).
