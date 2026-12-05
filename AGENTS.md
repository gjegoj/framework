# AGENTS.md

Working agreement and core architectural principles for agents contributing to this repository.

## Commands

Run verification through these `Makefile` targets so flags stay consistent with pre-commit and CI:

```bash
make install      # sync dependencies via uv
make test         # run the full pytest suite
make test-unit    # run unit tests only
make test-e2e     # run end-to-end tests only
make test-gate    # run pre-commit test gate (-m "not slow")
make typecheck    # strict mypy over src and tests
make check        # typecheck + full test suite
make pre-commit   # run all pre-commit hooks across tracked files
```

`pre-commit` only inspects tracked files; stage new files before running it.

## Workflow

- **Understand before changing:** read the existing code, name what is wrong and why, propose trade-offs honestly, and wait for the owner's go-ahead on architectural decisions.
- **Work in small, reviewable steps:** finish each increment with a green gate (`ruff`, `mypy`, `pytest`) and a concise report of what changed and what remains.
- **Rethink rather than transcribe:** legacy code or external references define the *problem*, not the implementation. Re-derive each piece cleanly in this codebase's terms.
- **Nothing without a consumer:** introduce a class, protocol, field, or config option only alongside the code that uses it and the test that pins it. Record valid deferred ideas in `BACKLOG.md` (in English, dated) instead of adding speculative code.
- **Measure instead of assuming:** settle library behavior, API signatures, and edge cases with a quick experiment before building on them.

## Architecture and design

- **Dependency rule:** dependencies point inward toward `src/mlfw/core/`. Configuration (`src/mlfw/config/`) stays independent of ML frameworks; third-party libraries live behind narrow boundaries inside their own capability packages; the composition root (`src/mlfw/pipeline/`) wires concrete parts together.
- **Reuse before wrapping:** use standard library, PyTorch, TorchMetrics, Albumentations, and timm primitives directly via registry lookup and module fallbacks. Add a custom class or base class only when it provides real shared logic or behavior the library lacks — never write pass-through wrappers.
- **Deep, cohesive modules:** favor deep modules with simple interfaces over shallow class hierarchies. Split distinct entities into focused files so extending the framework means adding a file rather than growing a monolith.
- **Explicit over implicit:** declare every transform and training choice explicitly, derive shared facts once (never duplicate them across config sections), and fail fast at construction time with actionable messages using the framework's core error hierarchy rather than leaking raw stdlib or library exceptions.
- **Validate at boundaries:** enforce config and data invariants centrally at entry points (config schema, encoders, composition root), and trust internal contracts downstream instead of scattering redundant format or range checks.
- **Idiomatic Python:** prefer `Protocol` for external-library and structural contracts, use `ABC` for framework-owned extension points (e.g., `DataSource`, `SplitStrategy`, `ExperimentTracker`), prefer explicit dependency injection over hidden global state, and express domain choices with standard types (`StrEnum`, frozen dataclasses).
- **Readable domain naming:** name concepts after standard ML/domain terminology, keep one name per concept across packages, and write concise Google-style docstrings with explicit parameter types (`arg (type): ...`, using `| None` rather than `, optional`, wrapped at 120 chars) for design intent (*why*), never to restate code (*what*).

## Tests as specification

- **Test observable behavior:** assert through public interfaces against concrete expected values; never weaken tests or add ignores to force a green run.
- **Verify tests can fail:** confirm new tests fail before the implementation exists (or under a deliberate regression) for the right reason.
- **Keep tests lean and fast:** use parametrized tables for edge cases and refusal paths, build reusable factory fixtures with sensible defaults, and keep unit tests isolated from network and heavy I/O.

## Ownership

- **Git belongs to the owner:** never commit, branch, stash, or run destructive git resets/checkouts without explicit instruction.
- **Dependencies belong to the owner:** never add, remove, or upgrade packages in `pyproject.toml` without explicit approval.
- **Report facts verbatim:** report exact command outputs and failures; claim completion only after verification passes.
