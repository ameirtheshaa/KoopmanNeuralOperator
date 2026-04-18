# DynamicalOperator

A PyTorch framework for learning dynamical systems with Koopman-inspired spectral neural operators.

## Repository layout

| Path | Purpose |
|------|---------|
| `src/dynamical_operator/` | Installable package (`DynamicalOperator` and submodules) |
| `examples/` | Longer demos (e.g. Lorenz training script) |
| `tests/` | Pytest suite (fast operator/network smoke tests) |
| `docs/` | Layout map, agent instructions detail, recorded test runs |
| `AGENTS.md` | **Required reading for automated agents** (README updates + work log) |
| `WORK_LOG.md` | Append-only style log of substantive changes |

Canonical directory map: [`docs/FILE_LAYOUT.md`](docs/FILE_LAYOUT.md).

## Installation

From the repository root (editable install recommended for development):

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
```

Runtime dependencies are declared in `pyproject.toml` and mirrored in `requirements.txt`. Development/testing uses `requirements-dev.txt` or the `[dev]` extra.

## Tests

```bash
pytest
```

The suite exercises forward passes for 1D/2D spectral operators and dynamical networks without running a full training loop. For a full training demo, see **Examples** below.

Last recorded verification output: [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md).

## Usage

```python
import torch
from dynamical_operator import DynamicalOperator

# data: [num_samples, features, height, time]; height may be 1 for 1D systems
model = DynamicalOperator(
    training_data=data,
    time_horizon=50,
    latent_dim=32,
    fourier_modes=16,
    iterations=8,
    device="cuda",  # or "cpu"
    architecture="1dKNO",  # or "2dKNO"
    batch_size=32,
    epochs=50,
)

predictions = model.generate_predictions()
```

Architectures are selected with `architecture="1dKNO"` or `"2dKNO"` (see `src/dynamical_operator/core.py`).

**Tensor shapes:** For `DynamicalNetwork1D`, the reconstruction path preserves the input layout `[batch, features, 1, time]`; the prediction path squeezes the singleton spatial dimension internally, so forward returns `(prediction, reconstruction)` with `prediction.shape == [batch, features, time]` and `reconstruction.shape == input.shape`. The `2dKNO` path keeps `[batch, features, height, width, time]`-style layouts consistent end to end—size your spatial grid so Fourier mode counts do not exceed what `rfft2` provides on those axes.

## Examples

**Lorenz attractor demo** (training + plots; slower than pytest):

```bash
pip install -e .
PYTHONPATH=src python examples/lorenz_demo.py
```

Artifacts are written under `lorenz_results/` by default.

## For agents and maintainers

- Follow [`AGENTS.md`](AGENTS.md): update this README when you add code or change behavior, append `WORK_LOG.md`, and refresh `docs/TEST_RESULTS.md` after verification runs you rely on.
- Extended workflow notes: [`docs/AGENTS_INSTRUCTIONS.md`](docs/AGENTS_INSTRUCTIONS.md).

## Mathematical background

This implementation uses an encoder–decoder together with a learnable spectral operator in Fourier space so nonlinear dynamics can be represented and stepped forward in latent space.

## Citation

If you use this code in your research, please cite:

```
@misc{DynamicalOperator2025,
  author = {Ameir Shaa, Claude Guet},
  title = {Koopman Neural Operator: Neural Operators for Learning Dynamical Systems in context of Fusion Sciences},
}
```

## License

MIT — see [`LICENSE`](LICENSE).

## Acknowledgements

Inspired by neural operators, Koopman theory, and deep learning for dynamical systems.
