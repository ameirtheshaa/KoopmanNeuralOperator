# Test results

This file records verification runs agents can cite as evidence. Update it when you complete a substantive pass of automated tests or a documented manual demo.

---

## 2026-04-18 — Full pytest suite (branch `cursor/repo-layout-agents-docs-7197`)

**Environment:** Linux, Python 3.12.3, PyTorch installed via `pip install -e ".[dev]"` from repo root.

**Command:**

```bash
cd /workspace
python3 -m pip install -e ".[dev]"
python3 -m pytest -v
```

**Exit code:** 0

**Summary output:**

```
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.0.3, pluggy-1.6.0
rootdir: /workspace
configfile: pyproject.toml
testpaths: tests
collected 6 items

tests/test_lorenz_demo_data.py .                                         [ 16%]
tests/test_operators.py .....                                            [100%]

============================== 6 passed in ~1.5s ===============================
```

**Coverage notes:**

| Area | Tests |
|------|--------|
| `SpectralOperator1D` / `SpectralOperator2D` | Shape checks after forward |
| `DynamicalNetwork1D` / `DynamicalNetwork2D` | Forward pass smoke tests |
| `EncoderNetwork` / `DecoderNetwork` | Linear shape contract |
| `examples/lorenz_demo.py` | `generate_lorenz_data` only (no training loop) |

**Not run in this session:** Full `examples/lorenz_demo.py` training (multi-minute GPU/CPU workload). Run manually when validating end-to-end training and plotting.
