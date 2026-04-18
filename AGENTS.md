# Agent instructions

Every automated agent (Cursor, cloud agent, CI bot, or human using agent workflows) working in this repository **must** follow these rules.

## Before you change code

1. Read `docs/FILE_LAYOUT.md` so you put new modules in the right place.
2. Prefer small, focused edits; match existing style in touched files.
3. New Python library code belongs under `src/dynamical_operator/`. Scripts and demos belong in `examples/`.

## After you add or change behavior

1. **Tests**: Add or extend tests under `tests/`. Keep unit tests fast (avoid full Lorenz training in pytest unless explicitly requested).
2. **README**: If you introduce a new module, CLI entry point, install step, or example, update `README.md` in the same change.
3. **Work log**: Append an entry to `WORK_LOG.md` with date (UTC), branch, summary of edits, and verification commands you ran.
4. **Test results doc**: After a meaningful verification run (full `pytest` or documented demo), update `docs/TEST_RESULTS.md` with the command, exit status, and short excerpt of output.

## Verification discipline

Run from the repository root:

```bash
pip install -e ".[dev]"
pytest
```

For optional slow demos (not required for routine edits):

```bash
PYTHONPATH=src python examples/lorenz_demo.py
```

Document demo runs in `WORK_LOG.md` and summarize in `docs/TEST_RESULTS.md` when you rely on them.

## Pull requests

Commit with clear messages, push your branch, and open or update the PR with a concise description that references verification evidence.
