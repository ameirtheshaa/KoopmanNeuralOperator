# Work log

Append a new section when you complete meaningful work (features, fixes, docs, or verification). Use **UTC date** and include branch name and verification commands run.

---

## 2026-04-18 — Repository layout, agent docs, pytest suite (`cursor/repo-layout-agents-docs-7197`)

**Summary:** Introduced `src/` package layout (`dynamical_operator`), moved Lorenz script to `examples/lorenz_demo.py`, added `pyproject.toml`, `AGENTS.md`, `docs/FILE_LAYOUT.md`, fast `pytest` coverage for operators/networks, and documented verification in `docs/TEST_RESULTS.md`.

**Verification:** `python3 -m pip install -e ".[dev]"` then `python3 -m pytest -v` — **6 passed** (see `docs/TEST_RESULTS.md`).
