# AGENTS.md

Working agreement for this repository. Use the design principles to weigh trade-offs. Keep ownership,
dependency boundaries, and verification requirements intact.

## Before changing code

- **Trace a real use case** from YAML or a Python call to the result. Read sibling implementations, tests, and
  relevant entries in `BACKLOG.md`. Identify what must keep working.
- **Rethink legacy behavior.** When rebuilding a feature, inspect it on `main`. Recover the user need, check which
  constraints still apply, and explain any behavior you propose to drop or defer.
- **Agree on architecture.** Explain meaningful trade-offs, recommend an approach, and wait for the owner's go-ahead
  on architectural decisions. Resolve routine details within the agreed scope.
- **Verify review feedback** against the current code or a focused experiment in `.venv`. Prioritize silent changes
  to results, broken contracts, and genuine simplifications. Explain which suggestions you would skip and why.

## Design for the people using the framework

- **Prefer the simplest design that covers today's use cases.** Each new option or abstraction needs a current
  consumer and a test. Record worthwhile deferred ideas in `BACKLOG.md` in English with a date. Mark completed
  entries `(DONE)`.
- **Make user choices explicit.** Use one familiar domain name from YAML to Python. Derive shared facts once.
  When order affects meaning, declare it explicitly. Avoid guessing roles from project-specific names.
- **Keep related decisions together.** Group code that changes for the same reason. Split modules when responsibilities
  diverge. A little repetition is fine when similar code expresses independent rules.
- **Make extension points discoverable.** A data scientist should be able to implement an existing contract from its
  public interface and a nearby example. If each implementation needs a new branch in a shared caller, reconsider
  which component owns the decision.
- **Reuse what fits.** Use library primitives directly when they satisfy the contract. An adapter or abstraction
  should resolve a real mismatch, enforce a shared invariant, or hide complexity from callers. Avoid pass-through
  wrappers and hidden dependencies.
- **Follow local conventions.** Match sibling APIs, error types, and test style. Use concise Google-style docstrings
  for intent and non-obvious contracts, with typed arguments (`arg (type)`, `| None`) and a 120-character line limit.

## Architecture and ML correctness

- **Respect [layer and import rules](tests/test_layering.py).** Dependencies point toward `src/mlfw/core/`, which has
  no third-party runtime imports. Keep `config/` independent of ML libraries. Use `pipeline/` to wire components
  and check constraints that require knowledge of the assembled experiment.
- **Validate where the facts become available.** Reject invalid configuration before training. Check data and model
  outputs at their boundaries. Trust established invariants downstream. Use [framework errors](src/mlfw/core/errors.py)
  to identify the component, what it expected, and what it received.
- **Check meaning as well as shape.** Compatible tensors can encode different targets, roles, or units. Verify that
  configured choices reach their consumers and that the intended examples contribute with the intended weights.
- **Protect numerics and state.** Check sensitive calculations and gradients under mixed precision. Keep recomputable
  caches out of checkpoints. Avoid unnecessary copies and device-to-host synchronization in hot paths. Measure
  performance trade-offs on representative workloads before adding complexity.

## Verification

- Work in small, reviewable increments. Test public behavior against concrete expectations. Verify new tests fail
  for the intended reason before implementation or under a deliberate regression.
- Keep unit tests fast and isolated from network and heavy I/O. Use focused end-to-end tests for interactions
  between components. Never weaken assertions or add ignores to get a green run.
- Finish each increment with `.venv/bin/ruff check`, `.venv/bin/ruff format --check`, and `make check`.
  Report exact results and failures verbatim, summarize changes, and state what remains unverified.
  Claim completion only after verification passes.

Use the Makefile targets to keep flags consistent with CI.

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

`make pre-commit` can rewrite files. Its file-based hooks only inspect tracked files, so new files need to be staged
for those hooks to cover them.

## Ownership

- Never commit, branch, stash, or run destructive Git resets or checkouts without explicit instruction from the owner.
- Never add, remove, or upgrade packages in `pyproject.toml` without explicit approval.
