# Agent instructions (extended)

The authoritative short checklist lives in the repository root as `AGENTS.md`. This file adds detail for contributors who want the full workflow.

## Repository map

See `docs/FILE_LAYOUT.md` for directory purposes and update it when layout changes.

## Typical agent workflow

1. Create a branch from `main` (this project uses `cursor/<topic>-7197` for cloud agents when applicable).
2. Implement changes under `src/` or `examples/` as appropriate.
3. Run `pytest` after substantive edits.
4. Update `README.md` when user-visible behavior or layout changes.
5. Append `WORK_LOG.md`.
6. Record verification in `docs/TEST_RESULTS.md` when completing a task or before claiming tests pass.

## What not to do

- Do not move files for cosmetic reasons without updating imports, `pyproject.toml`, docs, and tests.
- Do not skip `WORK_LOG.md` when you made non-trivial changes; future agents depend on it.
