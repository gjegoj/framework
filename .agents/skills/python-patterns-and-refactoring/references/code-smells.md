# Code Smells Catalog (Refactoring.Guru)

Based on [Refactoring.Guru — Code Smells](https://refactoring.guru/refactoring/smells). All 5 smell groups and 23 classic smells with signs, treatments, and when to ignore.

---

## 1. Bloaters
Code, methods, and classes that have increased to such gargantuan proportions that they are hard to work with.

| Smell | Signs & Symptoms | Treatment (Refactoring Techniques) | When to Ignore |
| :--- | :--- | :--- | :--- |
| **Long Method** | A method contains too many lines of code (generally >10–30 lines doing multiple tasks or needing comments between sections) | *Extract Method*, *Replace Temp with Query*, *Introduce Parameter Object*, *Preserve Whole Object*, *Replace Method with Method Object*, *Decompose Conditional* | Rarely — only if splitting hurts clarity or measurable hot-path performance |
| **Large Class** | A class contains many fields, methods, or lines of code and accumulates unrelated responsibilities | *Extract Class*, *Extract Subclass*, *Extract Interface*, *Duplicate Observed Data* | — |
| **Primitive Obsession** | Using primitives (`int`, `str`, `dict`, `tuple`) instead of small objects for simple tasks (currency, ranges, phone numbers), magic constants, or string constants as field names/type codes | *Replace Data Value with Object*, *Introduce Parameter Object*, *Preserve Whole Object*, *Replace Type Code with Class / Subclasses / State-Strategy*, *Replace Array with Object* | Very small scripts or raw serialization boundaries |
| **Long Parameter List** | More than three or four parameters for a method | *Replace Parameter with Method Call*, *Preserve Whole Object*, *Introduce Parameter Object* | When merging parameters would introduce unwanted dependency between otherwise independent classes |
| **Data Clumps** | Different parts of the code contain identical groups of variables (e.g., `start_date, end_date` or DB connection parameters) | *Extract Class*, *Introduce Parameter Object*, *Preserve Whole Object* | Passing an entire object instead of a few primitives would create unwanted coupling |

---

## 2. Object-Orientation Abusers
Incomplete or incorrect application of object-oriented programming principles.

| Smell | Signs & Symptoms | Treatment (Refactoring Techniques) | When to Ignore |
| :--- | :--- | :--- | :--- |
| **Switch Statements** | Complex `if`/`elif`/`else` or `match` sequences dispatching on type codes or object state | *Extract Method* + *Move Method*, *Replace Type Code with Subclasses*, *Replace Type Code with State/Strategy*, *Replace Conditional with Polymorphism*, *Replace Parameter with Explicit Methods*, *Introduce Null Object* | Simple branching doing minimal work, or factory functions choosing which concrete class to instantiate |
| **Temporary Field** | Fields of a class get their values (and thus are needed) only under certain circumstances; otherwise they are empty or `None` | *Extract Class*, *Replace Method with Method Object*, *Introduce Null Object* | — |
| **Refused Bequest** | A subclass uses only some of the methods and properties inherited from its parents; inherited methods are ignored or raise errors | *Replace Inheritance with Delegation* (if inheritance makes no sense), or *Extract Superclass* + *Push Down Method/Field* (if inheritance is valid) | — |
| **Alternative Classes with Different Interfaces** | Two classes perform identical functions but have different method names | *Rename Method*, *Move Method*, *Add Parameter*, *Parameterize Method*, *Extract Superclass* (or **Adapter** when classes come from external libraries) | When both classes live in separate third-party libraries that cannot be edited |

---

## 3. Change Preventers
If you need to change something in one place in your code, you have to make many changes in other places too.

| Smell | Signs & Symptoms | Treatment (Refactoring Techniques) | When to Ignore |
| :--- | :--- | :--- | :--- |
| **Divergent Change** | You find yourself having to change many unrelated methods in the *same* class when making a single kind of change | *Extract Class*, *Extract Superclass*, *Extract Subclass* | — |
| **Shotgun Surgery** | Making any single modification requires making many small changes to many *different* classes | *Move Method*, *Move Field*, *Inline Class* | — |
| **Parallel Inheritance Hierarchies** | Whenever you create a subclass for one class, you must create a matching subclass for another class | *Move Method* and *Move Field* to de-duplicate hierarchies (or **Bridge** / **Decorator** to compose orthogonal dimensions) | Sometimes keeping two small parallel hierarchies is cleaner than forcing an awkward merge |

---

## 4. Dispensables
Something pointless and unneeded whose absence makes the code cleaner, more efficient, and easier to understand.

| Smell | Signs & Symptoms | Treatment (Refactoring Techniques) | When to Ignore |
| :--- | :--- | :--- | :--- |
| **Comments** | A method is filled with explanatory comments acting as "deodorant" for unclear code | *Extract Variable*, *Extract Method*, *Rename Method*, *Introduce Assertion* | Comments explaining *why* something is done a certain way, or explaining a complex algorithm where no simpler code exists |
| **Duplicate Code** | Two or more code fragments look almost identical | *Extract Method*, *Pull Up Field*, *Pull Up Constructor Body*, *Form Template Method*, *Substitute Algorithm*, *Extract Superclass*, *Consolidate Conditional Expression*, *Consolidate Duplicate Conditional Fragments* | Two pieces of code look similar by coincidence but represent independent domain rules that will evolve differently |
| **Lazy Class** | Understanding and maintaining classes always costs time; a class that doesn't do enough to earn its keep should be deleted | *Inline Class*, *Collapse Hierarchy* | Sometimes a small class exists deliberately to delineate scope for planned near-term work |
| **Data Class** | A class that contains only fields and crude getters/setters while other classes manipulate its data directly | *Encapsulate Field*, *Encapsulate Collection*, *Move Method*, *Extract Method*, *Remove Setting Method*, *Hide Method* | Pure data transfer objects / value records (such as `@dataclass` DTOs) that intentionally carry no domain behavior |
| **Dead Code** | A variable, parameter, field, method, or class is no longer used (usually because it is obsolete) | Delete unused code, *Inline Class*, *Collapse Hierarchy*, *Remove Parameter* | — |
| **Speculative Generality** | Unused class, method, field, or parameter created "just in case" to support anticipated future features that never get implemented | *Collapse Hierarchy*, *Inline Class*, *Inline Method*, *Remove Parameter* | Framework/public library extension hooks intentionally provided for external consumers, or methods used exclusively by test suites |

---

## 5. Couplers
Smells that contribute to excessive coupling between classes or show what happens when coupling is replaced by excessive delegation.

| Smell | Signs & Symptoms | Treatment (Refactoring Techniques) | When to Ignore |
| :--- | :--- | :--- | :--- |
| **Feature Envy** | A method accesses the data of another object more than its own data | *Move Method*, *Extract Method* + *Move Method* | Sometimes behavior is purposefully kept separate from data (e.g., **Strategy** or **Visitor**) to allow varying behavior dynamically |
| **Inappropriate Intimacy** | One class uses the internal/private fields and methods of another class | *Move Method*, *Move Field*, *Extract Class*, *Hide Delegate*, *Change Bidirectional Association to Unidirectional*, *Replace Delegation with Inheritance* | — |
| **Message Chains** | Code shows a series of chained calls like `a.b().c().d()` (e.g., `person.department.manager`), coupling the client to navigation structure | *Hide Delegate*, *Extract Method* + *Move Method* | Avoid over-hiding delegates to the point where you create a *Middle Man* class |
| **Middle Man** | A class performs only one action: delegating work to another class | *Remove Middle Man* | Intentional delegation wrappers such as **Proxy**, **Decorator**, or **Adapter**, or when avoiding tight inter-class dependencies |
| **Incomplete Library Class** | A library stops doing what you need, and you cannot modify its source code | *Introduce Foreign Method* (for 1–2 missing methods), *Introduce Local Extension* (for larger extensions or wrappers) | Extending a library can create maintenance overhead if the library's own API changes |
