# Design Patterns in Python (Refactoring.Guru Catalog)

Based on [Refactoring.Guru — Design Patterns in Python](https://refactoring.guru/design-patterns/python).

---

## 1. Theory, Criticism & Design Principles

### What Is a Design Pattern?
- **Definition:** A typical, reusable solution to a commonly occurring problem in software design — a customizable blueprint, not a plug-and-play library snippet.
- **Pattern vs Algorithm:** An algorithm is a strict step-by-step recipe; a pattern is a high-level structural blueprint whose concrete implementation varies by program.
- **Anatomy:** *Intent*, *Motivation*, *Structure*, *Python Example*, *Applicability*, *Pros/Cons*, and *Relations with Other Patterns*.

### Criticism of Patterns
1. **Kludges for weak programming languages:** Some patterns compensate for missing language features. In Python, first-class functions/callables often simplify *Strategy* and *Command*, generators simplify *Iterator*, `@decorator` syntax simplifies *Decorator*, and `copy` simplifies *Prototype*.
2. **Inefficient or dogmatic solutions:** Implementing a pattern "to the letter" without adapting it to context creates unnecessary indirection.
3. **Unjustified use (over-engineering):** Forcing patterns into simple code where direct code is clearer (*"if all you have is a hammer, everything looks like a nail"*).

### Core Design Principles & SOLID
- **Encapsulate what varies:** Separate parts that change frequently from parts that stay stable.
- **Program to an interface, not an implementation:** Depend on abstract contracts (`abc.ABC` or `typing.Protocol`), not concrete classes.
- **Favor composition over inheritance:** Assemble behavior from collaborating objects instead of deep inheritance trees.
- **SOLID:**
  - **Single Responsibility (SRP):** A class should have just one reason to change.
  - **Open/Closed (OCP):** Open for extension, closed for modification.
  - **Liskov Substitution (LSP):** Subclasses must remain compatible with code expecting their base class.
  - **Interface Segregation (ISP):** Clients should not be forced to depend on methods they do not use.
  - **Dependency Inversion (DIP):** High-level classes should not depend on low-level classes; both should depend on abstractions.

---

## 2. Python-Native Alternatives & When to Avoid a Pattern

Directly extending Refactoring.Guru's *Criticism of Patterns* to Python: prefer built-in language features before introducing class hierarchies, and escalate to the full pattern only when concrete complexity justifies the indirection.

| Pattern | Consider First in Python | Escalate to Full Pattern When… | When to Avoid |
| :--- | :--- | :--- | :--- |
| **Strategy** | Plain function / `Callable` | Algorithms hold state or group multiple coordinated operations | Only 2 simple, stable branches (`if/else` is clearer) |
| **Factory Method** | Factory function or `@classmethod` | Subclasses must override object creation inside a shared base workflow | Direct constructor call is simple and unlikely to vary |
| **Abstract Factory** | Bundle/module of factory functions | Must enforce *co-dependent families* of compatible products | Product axes are independent and can vary separately |
| **Builder** | Keyword arguments, `@dataclass` | Multi-stage assembly with ordering constraints or multiple representations | Flat fields with defaults already read cleanly |
| **Iterator** | Generator function (`yield`) | Custom traversal state, reset/rewind, or reusable multi-pass cursors | Standard sequence/comprehension iteration suffices |
| **Command** | `Callable`, `functools.partial` | Need queuing, scheduling, audit history, serialization, or undo/redo | Immediate direct call needs no deferral or history |
| **Template Method** | Higher-order function (inject step callables) | Stable algorithm skeleton with multiple lifecycle hooks in a hierarchy | Inheritance locks callers into a rigid base class |
| **Adapter** | Translation helper function | Stable polymorphic contract needed across incompatible object APIs | You own both sides and can align the interface directly |
| **State** | `Enum` + explicit transition map | Individual states carry distinct behavior, side effects, or state-owned data | A boolean flag or 2-state `Enum` handles the logic cleanly |
| **Singleton** | Explicit dependency injection (or module-level instance) | Truly process-wide unique resource with a controlled lifecycle | Config/state that tests need to isolate or vary per caller |

---

## 3. Creational Patterns (5)
Provide object creation mechanisms that increase flexibility and reuse of existing code.

| Pattern | Intent | Python Implementation Notes |
| :--- | :--- | :--- |
| **Factory Method** | Define an interface for creating an object in a superclass, letting subclasses alter the type of objects created | Abstract `Creator` with `@abstractmethod def factory_method(self) -> Product`; subclasses override it |
| **Abstract Factory** | Produce families of related objects without specifying their concrete classes | `AbstractFactory(ABC)` declares creation methods for each product in a family (`create_product_a`, `create_product_b`) |
| **Builder** | Construct complex objects step by step; reuse the same construction code for different representations | `Builder(ABC)` + `ConcreteBuilder` + optional `Director`; steps often return `self` or populate a product and reset |
| **Prototype** | Copy existing objects without making code dependent on their classes | Uses Python's built-in `copy.copy` / `copy.deepcopy` and custom `__copy__` / `__deepcopy__` hooks |
| **Singleton** | Ensure a class has only one instance and provide a global access point to it | Implemented via metaclass overriding `__call__` (or thread-safe lock); in Python, modules also act as singletons natively. Use carefully — complicates unit testing |

### Conceptual Example: Factory Method (Refactoring.Guru Python)

```python
from __future__ import annotations
from abc import ABC, abstractmethod


class Creator(ABC):
    @abstractmethod
    def factory_method(self) -> Product:
        pass

    def some_operation(self) -> str:
        product = self.factory_method()
        return f"Creator: The same creator's code has just worked with {product.operation()}"


class ConcreteCreator1(Creator):
    def factory_method(self) -> Product:
        return ConcreteProduct1()


class ConcreteCreator2(Creator):
    def factory_method(self) -> Product:
        return ConcreteProduct2()


class Product(ABC):
    @abstractmethod
    def operation(self) -> str:
        pass


class ConcreteProduct1(Product):
    def operation(self) -> str:
        return "{Result of the ConcreteProduct1}"


class ConcreteProduct2(Product):
    def operation(self) -> str:
        return "{Result of the ConcreteProduct2}"


def client_code(creator: Creator) -> None:
    print(creator.some_operation())
```

---

## 4. Structural Patterns (7)
Explain how to assemble objects and classes into larger structures while keeping them flexible and efficient.

| Pattern | Intent | Python Implementation Notes |
| :--- | :--- | :--- |
| **Adapter** | Allow objects with incompatible interfaces to collaborate | Object Adapter (wraps `Adaptee` via composition) or Class Adapter (Python multiple inheritance `class Adapter(Target, Adaptee)`) |
| **Bridge** | Split a large class or closely related classes into two independent hierarchies: abstraction and implementation | `Abstraction` holds a reference to `Implementation(ABC)` and delegates work to it |
| **Composite** | Compose objects into tree structures and work with them as if they were individual objects | Common `Component(ABC)` interface for `Leaf` and `Composite` (which holds a list of child `Component`s) |
| **Decorator** | Attach new behaviors to objects by placing them inside special wrapper objects | `Decorator(Component)` wraps a `Component` and delegates `operation()`; Python also supports function decorators (`@decorator`) |
| **Facade** | Provide a simplified interface to a library, framework, or complex set of classes | `Facade` class initializes/coordinates `Subsystem1`, `Subsystem2`, exposing a simple high-level operation |
| **Flyweight** | Fit more objects into available RAM by sharing common intrinsic state between multiple objects | `Flyweight` stores shared intrinsic state; `FlyweightFactory` caches and reuses flyweights by key; unique extrinsic state is passed to methods |
| **Proxy** | Provide a substitute or placeholder for another object to control access, lazy-init, log, or cache requests | `Proxy(Subject)` holds a reference to `RealSubject` and runs checks/logging before/after delegating `request()` |

### Conceptual Example: Adapter (Refactoring.Guru Python)

```python
class Target:
    """Domain-specific interface used by client code."""

    def request(self) -> str:
        return "Target: The default target's behavior."


class Adaptee:
    """Useful behavior with an incompatible interface."""

    def specific_request(self) -> str:
        return ".eetpadA eht fo roivaheb laicepS"


# Object Adapter (composition — works for any Adaptee instance)
class Adapter(Target):
    def __init__(self, adaptee: Adaptee) -> None:
        self.adaptee = adaptee

    def request(self) -> str:
        return f"Adapter: (TRANSLATED) {self.adaptee.specific_request()[::-1]}"
```

### Conceptual Example: Decorator (Refactoring.Guru Python)

```python
class Component:
    def operation(self) -> str:
        raise NotImplementedError


class ConcreteComponent(Component):
    def operation(self) -> str:
        return "ConcreteComponent"


class Decorator(Component):
    def __init__(self, component: Component) -> None:
        self._component = component

    @property
    def component(self) -> Component:
        return self._component

    def operation(self) -> str:
        return self._component.operation()


class ConcreteDecoratorA(Decorator):
    def operation(self) -> str:
        return f"ConcreteDecoratorA({self.component.operation()})"


class ConcreteDecoratorB(Decorator):
    def operation(self) -> str:
        return f"ConcreteDecoratorB({self.component.operation()})"
```

---

## 5. Behavioral Patterns (10)
Concerned with algorithms and the assignment of responsibilities between objects.

| Pattern | Intent | Python Implementation Notes |
| :--- | :--- | :--- |
| **Chain of Responsibility** | Pass requests along a chain of handlers; each handler processes it or passes it to the next | `Handler(ABC)` with `set_next()` and `handle()`; `AbstractHandler` forwards unhandled requests to `_next_handler` |
| **Command** | Turn a request into a stand-alone object containing all information about the request (queuing, logging, undo) | `Command(ABC)` with `execute()`; `SimpleCommand` or `ComplexCommand` delegating to a `Receiver`; triggered by an `Invoker` |
| **Iterator** | Traverse elements of a collection without exposing its underlying representation | Python's native `collections.abc.Iterator` / `Iterable` (`__iter__`, `__next__`) or generator functions (`yield`) |
| **Mediator** | Reduce chaotic dependencies between objects by restricting direct communication to a mediator object | `Mediator(ABC)` with `notify(sender, event)`; `BaseComponent` stores a reference to `self.mediator` |
| **Memento** | Save and restore previous state of an object without revealing its implementation details | `Originator` creates/restores `Memento` snapshots; `Caretaker` maintains the history stack and triggers `undo()` |
| **Observer** | Define a subscription mechanism to notify multiple objects about events on an observed object | `Subject(ABC)` with `attach`, `detach`, `notify`; `Observer(ABC)` with `update(subject)` |
| **State** | Let an object alter its behavior when its internal state changes, appearing as if it changed its class | `Context` holds current `State` and provides `transition_to(state)`; concrete `State` subclasses handle requests and trigger transitions |
| **Strategy** | Define a family of algorithms, put each into a separate class, and make their objects interchangeable | `Context` delegates to `Strategy(ABC)` (`do_algorithm`); in Python, simple strategies can also be passed as functions/callables |
| **Template Method** | Define the skeleton of an algorithm in a superclass, letting subclasses override specific steps without changing structure | `AbstractClass(ABC)` defines `template_method()` calling `base_operation*`, abstract `required_operations*`, and optional `hook*` methods |
| **Visitor** | Separate algorithms from the objects on which they operate (double dispatch) | Elements implement `accept(visitor)`; `Visitor(ABC)` implements `visit_concrete_component_a(element)`, `visit_concrete_component_b(element)` |

### Conceptual Example: Strategy (Refactoring.Guru Python)

```python
from __future__ import annotations
from abc import ABC, abstractmethod


class Strategy(ABC):
    @abstractmethod
    def do_algorithm(self, data: list[str]) -> list[str]:
        pass


class ConcreteStrategyA(Strategy):
    def do_algorithm(self, data: list[str]) -> list[str]:
        return sorted(data)


class ConcreteStrategyB(Strategy):
    def do_algorithm(self, data: list[str]) -> list[str]:
        return list(reversed(sorted(data)))


class Context:
    def __init__(self, strategy: Strategy) -> None:
        self._strategy = strategy

    @property
    def strategy(self) -> Strategy:
        return self._strategy

    @strategy.setter
    def strategy(self, strategy: Strategy) -> None:
        self._strategy = strategy

    def do_some_business_logic(self) -> list[str]:
        return self._strategy.do_algorithm(["a", "b", "c", "d", "e"])
```

### Conceptual Example: State (Refactoring.Guru Python)

```python
from __future__ import annotations
from abc import ABC, abstractmethod


class Context:
    _state: State

    def __init__(self, state: State) -> None:
        self.transition_to(state)

    def transition_to(self, state: State) -> None:
        self._state = state
        self._state.context = self

    def request1(self) -> None:
        self._state.handle1()

    def request2(self) -> None:
        self._state.handle2()


class State(ABC):
    @property
    def context(self) -> Context:
        return self._context

    @context.setter
    def context(self, context: Context) -> None:
        self._context = context

    @abstractmethod
    def handle1(self) -> None:
        pass

    @abstractmethod
    def handle2(self) -> None:
        pass


class ConcreteStateA(State):
    def handle1(self) -> None:
        self.context.transition_to(ConcreteStateB())

    def handle2(self) -> None:
        pass


class ConcreteStateB(State):
    def handle1(self) -> None:
        pass

    def handle2(self) -> None:
        self.context.transition_to(ConcreteStateA())
```

### Conceptual Example: Observer (Refactoring.Guru Python)

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from random import randrange


class Subject(ABC):
    @abstractmethod
    def attach(self, observer: Observer) -> None:
        pass

    @abstractmethod
    def detach(self, observer: Observer) -> None:
        pass

    @abstractmethod
    def notify(self) -> None:
        pass


class ConcreteSubject(Subject):
    def __init__(self) -> None:
        self._state: int = 0
        self._observers: list[Observer] = []

    def attach(self, observer: Observer) -> None:
        self._observers.append(observer)

    def detach(self, observer: Observer) -> None:
        self._observers.remove(observer)

    def notify(self) -> None:
        # Iterate over a snapshot so observers can safely detach during update().
        for observer in list(self._observers):
            observer.update(self)

    def some_business_logic(self) -> None:
        self._state = randrange(0, 10)
        self.notify()


class Observer(ABC):
    @abstractmethod
    def update(self, subject: Subject) -> None:
        pass


class ConcreteObserverA(Observer):
    def update(self, subject: Subject) -> None:
        if isinstance(subject, ConcreteSubject) and subject._state < 3:
            print("ConcreteObserverA: Reacted to the event")
```

---

## 6. Relations with Other Patterns (Refactoring.Guru Comparisons)

| Comparison | Shared Structure | Key Difference |
| :--- | :--- | :--- |
| **State vs Strategy** | Context delegates to a polymorphic object | **Strategy** makes interchangeable algorithms completely independent of each other. **State** allows states to be aware of each other and initiate transitions between states on the context. |
| **Adapter vs Bridge** | Both decouple via an interface | **Bridge** is designed upfront so abstraction and implementation vary independently. **Adapter** is applied retroactively to make existing incompatible classes work together. |
| **Adapter vs Facade** | Both wrap existing classes | **Adapter** wraps an existing object to match an interface already expected by the client. **Facade** defines a brand-new simplified interface for a whole subsystem of objects. |
| **Adapter vs Proxy vs Decorator** | All wrap another object | **Adapter** provides a *different* interface; **Proxy** provides the *same* interface to control access/lifecycle; **Decorator** provides an *enhanced* interface by stacking wrappers controlled by the client. |
| **Chain of Responsibility vs Decorator** | Both use recursive composition | **Chain** handlers execute arbitrary operations independently and can stop passing the request at any point. **Decorator** extends an object's behavior consistently without breaking the interface; every layer participates. |
| **Factory Method vs Abstract Factory vs Builder** | All decouple object creation | Designs often start with **Factory Method** and evolve toward **Abstract Factory** (families of related objects), **Prototype** (cloning), or **Builder** (step-by-step complex construction). |
| **Command vs Strategy** | Both parameterize an object with an action | **Command** converts any operation into an object (for queuing, history, remote execution, undo). **Strategy** describes different ways of doing the *same* thing so algorithms can be swapped inside a context. |
| **Template Method vs Strategy** | Both alter parts of an algorithm | **Template Method** works at the *class* level via inheritance (static). **Strategy** works at the *object* level via composition (swappable at runtime). |
