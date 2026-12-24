---
name: python-patterns-and-refactoring
description: >-
  Use when a Python code design task involves choosing or evaluating GoF
  patterns, diagnosing code smells, or refactoring while preserving behavior.
  Typical signals include repeated branching, tangled responsibilities, and
  changes scattered across modules.
---

# Design Patterns & Refactoring in Python (Refactoring.Guru)

Self-contained Python guide structured directly after **Refactoring.Guru**: the **Design Patterns** catalog (22 classic patterns + principles + criticism) and the **Refactoring** catalog (clean code, technical debt, 5 code smell groups / 23 smells, and 6 refactoring technique groups / 66 techniques).

## Reference Catalog (Progressive Disclosure)

Load only the reference file relevant to the current task:

| Situation / Need | Reference File | Contents |
| :--- | :--- | :--- |
| Choosing, rejecting, or comparing GoF patterns (e.g., State vs Strategy, Adapter vs Facade vs Proxy vs Bridge, Decorator vs Proxy) | [references/design-patterns.md](./references/design-patterns.md) | Theory, Criticism of Patterns, SOLID, Python-native alternatives, all 22 Creational / Structural / Behavioral patterns with Refactoring.Guru Python examples, and pattern relations (§6) |
| Auditing messy code for structural symptoms | [references/code-smells.md](./references/code-smells.md) | All 5 Refactoring.Guru smell groups (23 smells: Bloaters, OO Abusers, Change Preventers, Dispensables, Couplers) with symptoms, treatments, and when to ignore |
| Planning or executing safe behavior-preserving cleanup | [references/refactoring-techniques.md](./references/refactoring-techniques.md) | Clean Code, Technical Debt, When & How to Refactor, **Preserve Observable Behavior** checklist, and all 6 technique groups (66 techniques) with safety preconditions and Python examples |

## Decision Process

Before recommending or applying a pattern or refactoring:

1. Identify the concrete design problem and what changes are currently made harder by it.
2. Establish the observable behavior and contracts that must be preserved.
3. Consider the simplest Python-native solution first (functions/callables, generators, dataclasses, modules).
4. Introduce a GoF pattern only when it resolves an existing source of complexity or variation — never dogmatically "to the letter".
5. State the trade-offs (added indirection, extra types, maintenance cost).
6. Prefer leaving the code unchanged when a proposed abstraction has no demonstrated benefit.

Treat code smells as diagnostic signals: a smell alone does not justify a refactoring.

## Refactoring Principles (Refactoring.Guru)

- **Preserve external behavior:** Follow the *Preserve Observable Behavior* checklist in [references/refactoring-techniques.md](./references/refactoring-techniques.md) and keep relevant tests passing before and after every step.
- **When to refactor:** Use the **Rule of Three** as a heuristic for noticing duplication (not a rigid rule — coincidental similarity across independent rules should stay separate, while a critical invariant may warrant extraction earlier); refactor before a feature when current structure impedes the change, while fixing a bug, or during code review.
- **How to refactor safely:** Make small, incremental changes; keep structural refactoring logically separate from behavioral changes without prescribing a specific Git workflow; consider a rewrite only when small steps cannot salvage the design and test coverage exists.
