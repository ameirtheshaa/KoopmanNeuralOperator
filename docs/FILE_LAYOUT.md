# Repository file layout

This document is the canonical map of where things live. Update it when you add top-level directories or change packaging.

```
workspace/
├── README.md                 # Project overview, install, usage, link to test results
├── WORK_LOG.md               # Chronological agent/human work log (append-only style)
├── AGENTS.md                 # Instructions for automated agents working in this repo
├── LICENSE
├── pyproject.toml            # Package metadata and setuptools src layout (pip install -e .)
├── requirements.txt          # Pinned-ish runtime deps (also reflected in pyproject.toml)
├── requirements-dev.txt      # Dev/test deps (pytest)
├── src/
│   └── dynamical_operator/   # Installable Python package
│       ├── __init__.py       # Public exports
│       └── core.py           # DynamicalOperator implementation
├── examples/
│   └── lorenz_demo.py        # End-to-end Lorenz training demo (long-running)
├── tests/
│   ├── test_operators.py     # Spectral ops + 1D/2D dynamical nets
│   └── test_lorenz_demo_data.py  # Lorenz data helper from examples (no training)
└── docs/
    ├── FILE_LAYOUT.md        # This file
    ├── AGENTS_INSTRUCTIONS.md  # Duplicate pointer + extended agent workflow detail
    └── TEST_RESULTS.md       # Last recorded full verification run (date + commands + outcome)
```

## Design choices

- **`src/` layout**: Keeps the importable package separate from tooling and examples, avoids accidental imports from the repo root.
- **`examples/`**: Scripts that train or plot stay out of `tests/` so CI stays fast.
- **`docs/TEST_RESULTS.md`**: Human- and agent-readable proof of what was run and whether it passed.
