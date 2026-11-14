# Contributing to EDL-Mixture

Thank you for your interest in contributing to EDL-Mixture! This document provides guidelines for contributing to the project.

## Code of Conduct

This project adheres to a code of conduct. By participating, you are expected to uphold this code. Please be respectful and constructive in all interactions.

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior
- Actual behavior
- Your environment (Python version, PyTorch version, OS)
- Minimal code example if possible

### Suggesting Features

Feature suggestions are welcome! Please open an issue with:
- Clear description of the feature
- Use case and motivation
- Example API if applicable

### Pull Requests

1. **Fork the repository** and create your branch from `main`
2. **Install development dependencies**: `pip install -e ".[dev]"`
3. **Make your changes**:
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed
4. **Run tests**: `python -m pytest tests/`
5. **Format code**: `black edl_mixture/`
6. **Submit the PR** with a clear description

## Development Setup

### Environment Setup

```bash
# Clone your fork
git clone https://github.com/<your-username>/edl_mixture.git
cd edl_mixture

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install in development mode with dev dependencies
pip install -e ".[dev]"
```

### Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=edl_mixture --cov-report=html

# Run specific test file
python tests/test_basic.py
```

### Code Style

We use:
- **Black** for code formatting (line length: 100)
- **Flake8** for linting
- **MyPy** for type checking (optional but encouraged)

```bash
# Format code
black edl_mixture/

# Check style
flake8 edl_mixture/

# Type checking
mypy edl_mixture/
```

## Project Structure

```
edl_mixture/
├── edl_mixture/          # Core package
│   ├── converters.py     # Architecture converters
│   ├── losses.py         # Loss functions
│   ├── trainer.py        # Training utilities
│   ├── utils.py          # Helper functions
│   └── visualization.py  # Plotting tools
├── examples/             # Usage examples
├── tests/                # Test suite
├── docs/                 # Documentation
└── API.md               # API reference
```

## Coding Guidelines

### Code Style

- Follow PEP 8 conventions
- Use type hints where appropriate
- Write docstrings for all public functions/classes
- Keep functions focused and modular
- Add comments for complex logic

### Docstring Format

Use Google-style docstrings:

```python
def my_function(param1: int, param2: str) -> bool:
    """Brief description.
    
    Longer description if needed.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
        
    Example:
        >>> my_function(5, "test")
        True
    """
    pass
```

### Testing

- Write tests for all new functionality
- Aim for high code coverage
- Use descriptive test names
- Include edge cases
- Test both success and failure paths

Example test:

```python
def test_edl_converter():
    """Test EDL model conversion."""
    model = create_dummy_model()
    edl_model = EDLConverter.convert(model, num_classes=10)
    
    # Test forward pass
    x = torch.randn(8, 784)
    evidence = edl_model(x)
    
    assert evidence.shape == (8, 10)
    assert (evidence >= 0).all()
```

### Documentation

- Update API.md for new public functions/classes
- Add examples for new features
- Update README.md if adding major functionality
- Include inline comments for complex code

## Areas for Contribution

We welcome contributions in these areas:

### High Priority
- Additional uncertainty metrics
- More visualization options
- Performance optimizations
- Additional evidence functions
- Multi-expert (>2) MixtureEDL

### Medium Priority
- More comprehensive examples
- Integration with popular frameworks
- Automatic hyperparameter tuning
- Pre-trained model zoo

### Low Priority
- Additional loss formulations
- Custom callback system
- Advanced routing strategies
- Distributed training support

## Questions?

If you have questions about contributing, feel free to:
- Open an issue with your question
- Start a discussion on GitHub
- Check existing documentation

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing to EDL-Mixture!
