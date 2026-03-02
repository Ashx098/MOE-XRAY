# Contributing to MoE-XRay

Thank you for your interest in contributing to MoE-XRay! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Development Setup](#development-setup)
- [Project Structure](#project-structure)
- [Making Changes](#making-changes)
- [Testing](#testing)
- [Code Style](#code-style)
- [Pull Request Process](#pull-request-process)

---

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow

---

## Development Setup

### Prerequisites

- Python 3.10 or higher
- Git
- CUDA-capable GPU (for trace generation)

### Installation

```bash
# Clone the repository
git clone https://github.com/moe-xray/moe-xray.git
cd moe-xray

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install in development mode
pip install -e ".[dev]"

# Download model (required for trace generation)
# Place in models/OLMoE-1B-7B-0125-Instruct/
```

### Verify Installation

```bash
# Run CLI
moexray --help

# Run tests
pytest tests/

# Check code style
ruff check src/
```

---

## Project Structure

```
moe-xray/
├── src/moexray/
│   ├── cli.py              # CLI commands
│   ├── core/               # Core metrics and types
│   ├── adapters/           # Model adapters (OLMoE, etc.)
│   ├── analysis/           # Analysis and sanity checks
│   ├── production/         # Health monitoring
│   └── viz/                # Visualization
├── examples/               # Example scripts
├── tests/                  # Test suite
├── docs/                   # Documentation
├── prompts/                # Input prompts
├── traces_80/              # Generated traces (research data)
└── reports_80/             # Analysis outputs
```

### Key Modules

| Module | Purpose |
|--------|---------|
| `core/routing_metrics.py` | Routing signatures, stability, specialization |
| `core/metrics.py` | Entropy, Gini, dead experts |
| `analysis/suite_analysis.py` | Similarity matrix, hypothesis testing |
| `analysis/sanity_checks.py` | Layer-wise, token-type analysis |
| `production/health_monitor.py` | Health reports, alerts |
| `adapters/olmoe.py` | OLMoE model integration |

---

## Making Changes

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make Your Changes

- Follow the [code style](#code-style) guidelines
- Add tests for new functionality
- Update documentation as needed

### 3. Commit Your Changes

```bash
git add .
git commit -m "feat: add new routing metric"
```

**Commit message format:**
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `test:` Test additions/modifications
- `refactor:` Code refactoring
- `chore:` Maintenance tasks

---

## Testing

### Run Tests

```bash
# All tests
pytest tests/

# Specific test file
pytest tests/test_routing_metrics.py

# With coverage
pytest --cov=src/moexray tests/
```

### Writing Tests

- Place tests in `tests/` directory
- Name test files `test_*.py`
- Use descriptive test function names

```python
def test_compute_routing_signature_returns_normalized_vector():
    """Test that routing signature is L2-normalized."""
    signature = compute_routing_signature("trace.jsonl")
    norm = np.linalg.norm(signature.vector)
    assert np.isclose(norm, 1.0, atol=1e-6)
```

---

## Code Style

### Formatting

We use Ruff for linting and formatting:

```bash
# Check for issues
ruff check src/

# Auto-fix issues
ruff check --fix src/

# Format code
ruff format src/
```

### Type Hints

Use type hints for function signatures:

```python
def compute_routing_signature(
    trace_path: Path,
    normalize: bool = True,
    step_type: str | None = None,
) -> RoutingSignature:
    ...
```

### Documentation

Use docstrings for public functions:

```python
def routing_entropy(probs: np.ndarray) -> float:
    """
    Compute Shannon entropy of routing distribution.
    
    Args:
        probs: Routing probabilities (num_experts,) or (num_tokens, num_experts)
    
    Returns:
        Entropy in bits. Max entropy for 64 experts = log2(64) = 6 bits
    """
```

---

## Pull Request Process

### 1. Push Your Branch

```bash
git push origin feature/your-feature-name
```

### 2. Create Pull Request

- Go to GitHub and create a PR
- Fill in the PR template
- Link any related issues

### 3. Code Review

- Address review feedback
- Keep discussion constructive
- Request re-review after changes

### 4. Merge Requirements

- All tests pass
- Code coverage maintained or improved
- Documentation updated
- At least one approval from maintainer

---

## Adding New Model Adapters

To add support for a new MoE model:

1. Create a new adapter in `src/moexray/adapters/`

```python
# src/moexray/adapters/mixtral.py
from moexray.adapters.base import MoEAdapter

class MixtralAdapter(MoEAdapter):
    @property
    def num_layers(self) -> int:
        return 32
    
    @property
    def num_experts(self) -> int:
        return 8
    
    # ... implement abstract methods
```

2. Register in `src/moexray/adapters/__init__.py`

3. Add tests in `tests/test_adapters.py`

4. Update documentation

---

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for questions
- Check existing issues before creating new ones

Thank you for contributing!
