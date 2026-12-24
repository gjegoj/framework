# Refactoring Techniques in Python (Refactoring.Guru Catalog)

Based on [Refactoring.Guru — Refactoring](https://refactoring.guru/refactoring). Covers foundations (Clean Code, Technical Debt, When & How to Refactor) and all 6 technique groups with Python examples adapted from Refactoring.Guru.

---

## 1. Foundations

### What Is Refactoring & Clean Code?
- **Refactoring** is a systematic process of improving code without creating new functionality, turning a mess into clean code and simple design.
- **Clean code** is:
  1. Obvious to other programmers.
  2. Free of unnecessary duplication.
  3. Built from a minimal number of classes and moving parts.
  4. Passing all automated tests.
  5. Easier and cheaper to maintain.

### Technical Debt
- Shortcuts taken due to business pressure, lack of tests, lack of understanding, tight coupling, or delayed refactoring accumulate "interest" that slows every future change.

### When to Refactor
- **Rule of Three (heuristic):** (1) First time, get it done. (2) Second time, notice the repetition. (3) Third time, evaluate refactoring. *(Treat as a heuristic: three coincidental matches across independent business rules should remain separate, whereas two copies of a critical invariant may warrant earlier extraction.)*
- **When adding a feature:** Refactor first when existing structure impedes the change.
- **When fixing a bug:** Cleaning dirty code often exposes the bug immediately.
- **During a code review:** Last chance to tidy code before it reaches production.

### How to Refactor Safely
1. **Make small changes:** Refactor as a series of tiny, reversible steps rather than one massive change.
2. **Separate structural refactoring from behavioral changes:** Keep pure refactoring logically distinct from new features or API changes (without prescribing a specific Git workflow).
3. **All existing tests must pass:** If tests fail, either the refactoring introduced a bug or the tests are too coupled to low-level internals. When coverage is insufficient, add focused characterization tests first.
4. **Know when to rewrite:** If small improvements still leave an unsalvageable system — and you have test coverage and time — a rewrite may be cheaper.

### Preserve Observable Behavior
Before and after refactoring, verify all relevant behavioral contracts:
- **Return values, types, and public signatures** (including defaults and keyword/positional compatibility).
- **Exceptions and failure conditions** (which errors are raised and when).
- **Side effects and their execution order** (logging, I/O, callbacks, external writes).
- **Mutation, object identity, and shared references** (in-place mutation vs returning a copy).
- **Evaluation count, laziness, and iterator consumption** (avoiding extra calls or pulling extra elements from a generator).
- **Resource ownership and cleanup** (files, locks, connections).
- **Async execution and cancellation semantics** where applicable.

Keep intentional behavior changes explicit and separate from structural improvements.

*(Note: Code blocks below are concise pedagogical excerpts illustrating each transformation's before/after shape.)*

---

## 2. Composing Methods (9 Techniques)
Streamline overly long methods, remove duplication, and eliminate awkward temporary variables.

| Technique | Problem | Solution |
| :--- | :--- | :--- |
| **Extract Method** | A code fragment can be grouped together | Move it into a separate method/function with a clear name and replace the old code with a call |
| **Inline Method** | A method body is more obvious than the method itself | Replace calls to the method with its body and delete the method |
| **Extract Variable** | A complex expression is hard to understand | Put the expression (or parts of it) into self-explanatory local variables |
| **Inline Temp** | A temporary variable holds the result of a simple expression and nothing more | Replace references to the variable with the expression itself |
| **Replace Temp with Query** | A local variable stores an expression result for later reuse inside a method | Move the expression to a separate method/property and call it directly *(only if the query is side-effect-free, cheap to recompute, and returns consistent results across calls)* |
| **Split Temporary Variable** | One local variable stores different intermediate values inside a method (not a loop/accumulator) | Use a separate variable for each distinct responsibility |
| **Remove Assignments to Parameters** | Values are assigned directly to a parameter inside the method body | Use a local variable instead of reassigning the parameter |
| **Replace Method with Method Object** | A long method's intertwined local variables prevent *Extract Method* | Turn the method into its own class so local variables become fields, then split into smaller methods |
| **Substitute Algorithm** | An algorithm is overly convoluted | Replace the method body with a clearer algorithm |

### Example: Extract Method (Refactoring.Guru `print_owing`, excerpt)

```python
# Before
def print_owing(self) -> None:
    self.print_banner()

    # Print details.
    print(f"name: {self.name}")
    print(f"amount: {self.get_outstanding()}")


# After (preserves evaluation order if get_outstanding() raises)
def print_owing(self) -> None:
    self.print_banner()
    self._print_details()


def _print_details(self) -> None:
    print(f"name: {self.name}")
    print(f"amount: {self.get_outstanding()}")
```

---

## 3. Moving Features between Objects (8 Techniques)
Safely move functionality between classes, create new classes, and hide implementation details.

| Technique | Problem | Solution |
| :--- | :--- | :--- |
| **Move Method** | A method is used more in another class than in its own | Create the method in the class that uses it most and delegate or remove the original |
| **Move Field** | A field is used more in another class than in its own | Create the field in the target class and redirect all users |
| **Extract Class** | One class does the work of two | Create a new class and move the fields and methods for the secondary responsibility into it |
| **Inline Class** | A class does almost nothing and has no real responsibility | Move all its features into another class and delete it |
| **Hide Delegate** | Client calls `a.department.manager` (navigating through object B obtained from object A) | Create a delegating method/property on A (`a.manager`) so the client never depends on B |
| **Remove Middle Man** | A class has too many methods that simply delegate to another object | Let the client call the delegate directly |
| **Introduce Foreign Method** | A utility class lacks a method you need, and you cannot modify that class | Add the method to the client class (or a module helper) passing the utility object as an argument |
| **Introduce Local Extension** | A utility class lacks several methods you need, and you cannot modify it | Create a subclass or wrapper class containing the extra methods |

### Example: Hide Delegate (Refactoring.Guru `Person` / `Department`, excerpt)

```python
from __future__ import annotations

# Before (client coupled to Department)
manager = john.department.manager


# After (Person hides Department)
class Person:
    def __init__(self, department: Department) -> None:
        self._department = department

    @property
    def manager(self) -> Person:
        return self._department.manager


manager = john.manager
```

---

## 4. Organizing Data (15 Techniques)
Replace primitive types with domain objects, untangle associations, and make class data safer.

| Technique | Problem | Solution |
| :--- | :--- | :--- |
| **Self Encapsulate Field** | Direct private field access inside a class lacks flexibility for lazy init or validation | Access the field via a `@property` / getter-setter |
| **Replace Data Value with Object** | A simple data field grows its own behavior/validation | Turn the field into its own class (e.g., `@dataclass`) |
| **Change Value to Reference** | Many identical instances represent the same logical entity | Convert to a single shared reference object managed by a registry/factory |
| **Change Reference to Value** | A reference object is small, immutable, and awkward to manage | Convert it to an immutable value object (e.g., `@dataclass(frozen=True)`) |
| **Replace Array with Object** | A list/tuple holds heterogeneous data at magic indices (`row[0]`, `row[1]`) | Replace with an object (`@dataclass` / `NamedTuple`) with named fields |
| **Duplicate Observed Data** | Domain data lives inside GUI/presentation classes | Copy domain data into a domain class and sync via **Observer** |
| **Change Unidirectional Association to Bidirectional** | Two classes need each other's features, but only one holds a reference | Add the missing back-reference and keep both ends in sync |
| **Change Bidirectional Association to Unidirectional** | Two classes reference each other, but one no longer needs the link | Remove the unused association |
| **Replace Magic Number with Symbolic Constant** | Code uses a bare literal with special meaning (`9.81`) | Replace with a named constant (`GRAVITATIONAL_CONSTANT = 9.81`) |
| **Encapsulate Field** | A public field is accessed directly everywhere | Make it private (`_field`) and expose controlled `@property` access |
| **Encapsulate Collection** | A class exposes its raw mutable list/dict directly | Expose a read-only view (`MappingProxyType`) or immutable copy (`tuple`) and provide `add_*`/`remove_*` methods *(note semantics: a copy snapshots state, whereas a live read-only view reflects later mutations)* |
| **Replace Type Code with Class** | Numeric/string type codes do not affect behavior, only identity | Replace the primitive code with an `Enum` or small class |
| **Replace Type Code with Subclasses** | A type code directly affects class behavior | Create subclasses for each type code value and move specialized behavior there |
| **Replace Type Code with State/Strategy** | A type code affects behavior, and the type can change at runtime (or subclassing is blocked) | Replace the type code with a **State** or **Strategy** object |
| **Replace Subclass with Fields** | Subclasses differ only in methods returning constant values | Replace constant-returning methods with fields on the superclass and delete the subclasses |

---

## 5. Simplifying Conditional Expressions (8 Techniques)
Make branching logic flat, readable, and easy to extend.

| Technique | Problem | Solution |
| :--- | :--- | :--- |
| **Decompose Conditional** | A complex `if`/`elif`/`else` obscures intent | Extract condition, `then`, and `else` parts into descriptively named methods/functions |
| **Consolidate Conditional Expression** | Multiple conditionals lead to the exact same result | Combine conditions into a single expression/helper returning that result |
| **Consolidate Duplicate Conditional Fragments** | Identical code appears in all branches of a conditional | Move the duplicated code outside the conditional |
| **Remove Control Flag** | A boolean flag (`found = False`) controls loop exit | Replace with `break`, `continue`, or `return` |
| **Replace Nested Conditional with Guard Clauses** | Nested `if`/`else` hides the normal execution path | Isolate special/edge cases with early `return` guard clauses at the top |
| **Replace Conditional with Polymorphism** | A conditional chooses different behavior based on object type/properties | Create subclasses (or polymorphic implementations) per branch and replace the switch with a polymorphic call |
| **Introduce Null Object** | Repeated `if obj is None:` checks clutter callers | Return a Null Object implementing the same interface with safe default/no-op behavior |
| **Introduce Assertion** | Part of the code assumes certain conditions always hold | Make the assumption explicit with an `assert` (or explicit exception for external inputs) |

### Example: Replace Nested Conditional with Guard Clauses (Refactoring.Guru `get_pay_amount`, excerpt)

```python
# Before
def get_pay_amount(self) -> float:
    if self.is_dead:
        result = self.dead_amount()
    else:
        if self.is_separated:
            result = self.separated_amount()
        else:
            if self.is_retired:
                result = self.retired_amount()
            else:
                result = self.normal_pay_amount()
    return result


# After
def get_pay_amount(self) -> float:
    if self.is_dead:
        return self.dead_amount()
    if self.is_separated:
        return self.separated_amount()
    if self.is_retired:
        return self.retired_amount()
    return self.normal_pay_amount()
```

### Example: Replace Conditional with Polymorphism (Refactoring.Guru `Bird`, excerpt)

```python
# Before
class Bird:
    def get_speed(self) -> float:
        if self.bird_type == "EUROPEAN":
            return self.get_base_speed()
        if self.bird_type == "AFRICAN":
            return self.get_base_speed() - self.get_load_factor() * self.number_of_coconuts
        if self.bird_type == "NORWEGIAN_BLUE":
            return 0.0 if self.is_nailed else self.get_base_speed(self.voltage)
        raise RuntimeError("Should be unreachable")


# After
from abc import ABC, abstractmethod


class Bird(ABC):
    @abstractmethod
    def get_speed(self) -> float:
        pass


class European(Bird):
    def get_speed(self) -> float:
        return self.get_base_speed()


class African(Bird):
    def get_speed(self) -> float:
        return self.get_base_speed() - self.get_load_factor() * self.number_of_coconuts


class NorwegianBlue(Bird):
    def get_speed(self) -> float:
        return 0.0 if self.is_nailed else self.get_base_speed(self.voltage)
```

---

## 6. Simplifying Method Calls (14 Techniques)
Make method interfaces simpler, easier to understand, and harder to misuse.

| Technique | Problem | Solution |
| :--- | :--- | :--- |
| **Rename Method** | Method name does not explain what it does | Rename to reveal intent |
| **Add Parameter** | A method lacks data needed to perform its task | Add a parameter to pass the required data |
| **Remove Parameter** | A parameter is unused in the method body | Remove it *(first check public API contracts, subclass overrides, and all callers)* |
| **Separate Query from Modifier** | A method both returns a value and modifies internal object state | Split into two methods: a pure query and a modifier |
| **Parameterize Method** | Multiple methods do similar work differing only by an internal literal/value | Combine them into one method taking that value as a parameter |
| **Replace Parameter with Explicit Methods** | A method splits into completely different behaviors based on a parameter value | Extract a separate explicit method for each parameter value |
| **Preserve Whole Object** | Caller extracts several values from an object and passes them all as separate arguments | Pass the whole object instead |
| **Replace Parameter with Method Call** | Caller calls a query and passes the result to another method that could run the query itself | Remove the parameter and invoke the query inside the callee |
| **Introduce Parameter Object** | Repeating groups of parameters travel together across methods | Replace those parameters with a single object (e.g., `DateRange`) *(for public APIs, migrate callers via a transitional overload/wrapper rather than breaking signatures directly)* |
| **Remove Setting Method** | A field's value should be set only at creation and never changed afterward | Remove the setter (or use `@dataclass(frozen=True)`) |
| **Hide Method** | A method is not used by other classes (or only inside its hierarchy) | Make it private (`_method_name`) |
| **Replace Constructor with Factory Method** | Construction requires more than simple field assignment | Create a `@classmethod` factory method to encapsulate creation |
| **Replace Error Code with Exception** | A method returns a special value (`-1`, `None`) to signal an error | Raise an exception instead *(changes the caller error-handling contract; update callers and treat as a deliberate contract change)* |
| **Replace Exception with Test** | An exception is raised where a simple precondition check would be clearer | Check the condition before calling instead of catching an exception |

### Example: Introduce Parameter Object (Refactoring.Guru `Account` / `DateRange`, excerpt)

```python
from dataclasses import dataclass
from datetime import date


# Before
class Account:
    def amount_invoiced(self, start_date: date, end_date: date) -> float: ...
    def amount_received(self, start_date: date, end_date: date) -> float: ...
    def amount_overdue(self, start_date: date, end_date: date) -> float: ...


# After (for public APIs, keep a transitional wrapper while migrating callers)
@dataclass(frozen=True)
class DateRange:
    start: date
    end: date


class Account:
    def amount_invoiced(self, date_range: DateRange) -> float: ...
    def amount_received(self, date_range: DateRange) -> float: ...
    def amount_overdue(self, date_range: DateRange) -> float: ...
```

---

## 7. Dealing with Generalization (12 Techniques)
Move functionality along inheritance hierarchies, extract interfaces, or swap inheritance and delegation.

| Technique | Problem | Solution |
| :--- | :--- | :--- |
| **Pull Up Field** | Two subclasses have the same field | Move the field to the superclass |
| **Pull Up Method** | Subclasses have methods performing identical work | Move the method to the superclass |
| **Pull Up Constructor Body** | Subclass `__init__` methods contain mostly identical code | Move common initialization to superclass `__init__` and call `super().__init__(...)` |
| **Push Down Method** | A superclass method is used by only one (or a few) subclasses | Move it down to those subclasses |
| **Push Down Field** | A superclass field is used by only a few subclasses | Move it down to those subclasses |
| **Extract Subclass** | A class has features used only in certain cases | Create a subclass and move those features into it |
| **Extract Superclass** | Two classes share common fields and methods | Create a shared superclass and move identical features into it |
| **Extract Interface** | Multiple clients use the same subset of a class's interface, or two classes share part of an interface | Extract that shared subset into an interface (`ABC` or `typing.Protocol`) |
| **Collapse Hierarchy** | A subclass is practically identical to its superclass | Merge the subclass and superclass into a single class |
| **Form Template Method** | Subclasses perform similar algorithms in the same order, differing only in individual steps | Move the shared sequence into a superclass template method and override the varying steps in subclasses |
| **Replace Inheritance with Delegation** | A subclass uses only part of a superclass's methods or shouldn't inherit its data | Create a field holding an instance of the former superclass, delegate needed methods to it, and remove inheritance |
| **Replace Delegation with Inheritance** | A class contains many simple methods delegating everything to another class | Make the class inherit directly from the delegate *(only when full Liskov Substitution holds and all superclass methods make sense on the subclass)* |
