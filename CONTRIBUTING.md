# Contributing

Thank you for looking. This project has one rule above the others: **a number is only
printed as a result if a run produced it.**

<p align="center"><img src="docs/assets/lifecycle.svg" alt="Issue, branch, failing test, fix, pull request, CI and review, merge" width="100%"></p>

## Set up

Python 3.10 or newer. No GPU is needed for development.

```bash
git clone https://github.com/sourav-dhar/fewer-bits-same-answers
cd fewer-bits-same-answers
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
make lint test smoke
```

## The path of a change

1. **Open an issue.** For a bug, show the wrong output. For a measurement, attach the
   scorecard JSON.
2. **Branch** from `main`: `fix/…`, `feat/…`, `test/…`, `docs/…` or `ci/…`.
3. **Write the failing test first**, and run it so you see it fail.
4. **Make it pass** with the smallest change that does.
5. **Open a pull request** saying what changed, why, and how you verified it. Say plainly
   what you did not verify.
6. **CI and review.** `main` is protected: lint, tests on Python 3.10 to 3.12, the gate
   smoke test and a secret scan must pass.
7. **Merge** with a merge commit, so each fix stays traceable to its issue.

## The test layers

| Layer | Folder | Use it for | Run |
|---|---|---|---|
| Unit | `tests/unit` | one function, no processes | `make test-unit` |
| Integration | `tests/integration` | modules together, schema, docs links | `make test-integration` |
| Regression | `tests/regression` | a bug that must not return, named after its issue | `make test-regression` |
| End to end | `tests/e2e` | the real CLI against a fake GPU stack | `make test-e2e` |

The fake stack in `tests/e2e/fake_gpu` proves wiring only. If you add a library call, add
the same shape to the fake, and check the real signature before trusting it.

## Changing the gate

Thresholds live in `configs/gate.yaml`; they are policy, so a change needs a reason in the
pull request. The decision in `src/qgate/gate.py` stays a pure function, and missing or
non-finite evidence stays a `BLOCK`.

## Adding a model or a recipe

- Model: add an entry to `configs/models.yaml` with its licence or access notes.
- Recipe: add a file to `configs/recipes/`. If it needs particular hardware, say so with
  `requires_blackwell` or an `FP8` scheme, so other hosts report `UNSUPPORTED`.

## Releases

Update `CHANGELOG.md` and `__version__`, then push a tag `vX.Y.Z`. The release workflow
tests, checks that the tag matches the version, builds and publishes.

## Never

- commit a token, key or `.env` file
- type a result by hand into a scorecard, table or figure
- commit model weights
