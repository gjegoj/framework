"""Architectural gate enforcing clean dependency layering, isolation, and naming rules."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "mlfw"
MLVIZ_ROOT = Path(__file__).resolve().parents[1] / "src" / "mlviz"

ALLOWED_INTERNAL_DEPS: dict[str, set[str]] = {
    "core": set(),
    "visualization": set(),
    "config": {"core"},
    "losses": {"core"},
    "metrics": {"core"},
    "transforms": {"core"},
    "models": {"core"},
    "tracking": {"core"},
    "data": {"core"},
    "tasks": {"core", "losses", "metrics"},
    "training": {"core", "data", "tasks", "metrics"},
    "export": {"core", "models"},
    "callbacks": {"core", "visualization"},
    "pipeline": {
        "core",
        "config",
        "data",
        "transforms",
        "models",
        "tasks",
        "losses",
        "metrics",
        "training",
        "callbacks",
        "tracking",
        "export",
    },
    "hpo": {"core", "config", "pipeline", "tracking"},
    "cli": {"core", "config", "pipeline", "hpo"},
    "api": {"core", "config", "pipeline"},
}

TOKEN_PATTERN = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")
FORBIDDEN_IDENTIFIER_TOKENS: set[str] = {"spec", "binding", "bindings"}

SPOKEN_EVERYWHERE: set[str] = {"torch", "numpy"}
THIRD_PARTY_QUARANTINE: dict[str, set[str]] = {
    "clearml": {"tracking"},
    "pydantic": {"config"},
    "pydantic_core": {"config"},
    "omegaconf": {"config"},
    "yaml": {"config"},
    "typer": {"cli"},
    "rich": {"cli", "pipeline", "callbacks"},
    "albumentations": {"transforms"},
    "timm": {"models"},
    "segmentation_models_pytorch": {"models", "losses"},
    "torchmetrics": {"metrics", "training"},
    "pandas": {"data"},
    "sklearn": {"data"},
    "cv2": {"data"},
    "lightning": {"training", "callbacks", "pipeline", "hpo"},
    "optuna": {"hpo"},
    "onnx": {"export"},
    "onnxruntime": {"export"},
    "onnxscript": {"export"},
    "MNN": {"export"},
    "tensorrt": {"export"},
    "peft": {"models"},
    "mlviz": {"callbacks"},
}


def _iter_src_files() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def _top_package(path: Path) -> str:
    rel = path.relative_to(SRC_ROOT)
    return rel.stem if len(rel.parts) == 1 else rel.parts[0]


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _extract_imports(path: Path, *, include_type_checking: bool = True) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[str] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and not include_type_checking and _is_type_checking_guard(node):
            return
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return imports


def _has_forbidden_token(identifier: str) -> bool:
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(identifier)]
    return any(token in FORBIDDEN_IDENTIFIER_TOKENS for token in tokens)


def test_internal_dependency_graph() -> None:
    violations: list[str] = []
    for path in _iter_src_files():
        rel = path.relative_to(SRC_ROOT)
        if rel.name == "__init__.py" and len(rel.parts) == 1:
            continue
        pkg = _top_package(path)
        allowed = ALLOWED_INTERNAL_DEPS.get(pkg)
        if allowed is None:
            violations.append(f"Unclassified top-level module/package '{pkg}' ({rel})")
            continue
        for mod in _extract_imports(path):
            if not mod.startswith("mlfw."):
                continue
            target_pkg = mod.split(".")[1]
            if target_pkg != pkg and target_pkg not in allowed:
                violations.append(f"{rel}: forbidden import '{mod}' from '{pkg}'")
    assert not violations, "\n".join(violations)


def test_core_has_no_runtime_heavy_imports() -> None:
    allowed_roots = set(sys.stdlib_module_names) | {"mlfw", "__future__"}
    violations: list[str] = []
    for path in sorted((SRC_ROOT / "core").rglob("*.py")):
        for mod in _extract_imports(path, include_type_checking=False):
            root = mod.split(".")[0]
            if root not in allowed_roots:
                violations.append(f"{path.relative_to(SRC_ROOT)}: unexpected core runtime import '{mod}'")
    assert not violations, "\n".join(violations)


def test_pydantic_is_quarantined_to_config() -> None:
    violations: list[str] = []
    for path in _iter_src_files():
        pkg = _top_package(path)
        if pkg == "config":
            continue
        for mod in _extract_imports(path):
            root = mod.split(".")[0]
            if root in {"pydantic", "pydantic_core"}:
                violations.append(f"{path.relative_to(SRC_ROOT)}: pydantic leaked outside src/mlfw/config ('{mod}')")
    assert not violations, "\n".join(violations)


def test_config_is_independent_of_ml_frameworks() -> None:
    forbidden = {
        "torch",
        "lightning",
        "torchmetrics",
        "timm",
        "albumentations",
        "pandas",
        "sklearn",
        "PIL",
        "cv2",
        "numpy",
    }
    violations: list[str] = []
    for path in sorted((SRC_ROOT / "config").rglob("*.py")):
        for mod in _extract_imports(path):
            root = mod.split(".")[0]
            if root in forbidden:
                violations.append(f"{path.relative_to(SRC_ROOT)}: ML framework leaked into src/mlfw/config ('{mod}')")
    assert not violations, "\n".join(violations)


def test_visualization_is_isolated_to_stdlib_and_numpy() -> None:
    viz_dir = SRC_ROOT / "visualization"
    if not viz_dir.exists():
        return
    allowed_roots = set(sys.stdlib_module_names) | {"numpy", "__future__"}
    violations: list[str] = []
    for path in sorted(viz_dir.rglob("*.py")):
        for mod in _extract_imports(path):
            if mod == "mlfw.visualization" or mod.startswith("mlfw.visualization."):
                continue
            root = mod.split(".")[0]
            if root not in allowed_roots:
                violations.append(f"{path.relative_to(SRC_ROOT)}: forbidden import '{mod}' in visualization")
    assert not violations, "\n".join(violations)


def test_mlviz_is_isolated_to_stdlib_numpy_and_pillow() -> None:
    if not MLVIZ_ROOT.exists():
        return
    allowed_roots = set(sys.stdlib_module_names) | {"numpy", "PIL", "mlviz", "__future__"}
    violations: list[str] = []
    for path in sorted(MLVIZ_ROOT.rglob("*.py")):
        for mod in _extract_imports(path):
            root = mod.split(".")[0]
            if root not in allowed_roots:
                violations.append(f"{path.relative_to(MLVIZ_ROOT)}: forbidden import '{mod}' in mlviz")
    assert not violations, "\n".join(violations)


def test_no_forbidden_tokens_in_src_identifiers() -> None:
    violations: list[str] = []
    for path in _iter_src_files():
        rel = path.relative_to(SRC_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                if _has_forbidden_token(node.name):
                    violations.append(f"{rel}:{node.lineno}: forbidden identifier '{node.name}'")
            elif isinstance(node, ast.arg):
                if _has_forbidden_token(node.arg):
                    violations.append(f"{rel}:{node.lineno}: forbidden argument '{node.arg}'")
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and _has_forbidden_token(node.target.id)
            ):
                violations.append(f"{rel}:{node.lineno}: forbidden attribute '{node.target.id}'")
    assert not violations, "\n".join(violations)


def test_third_party_libraries_are_quarantined() -> None:
    stdlib = set(sys.stdlib_module_names) | {"mlfw", "__future__"}
    violations: list[str] = []
    for path in _iter_src_files():
        rel = path.relative_to(SRC_ROOT)
        pkg = _top_package(path)
        for mod in _extract_imports(path):
            root = mod.split(".")[0]
            if root in stdlib or root in SPOKEN_EVERYWHERE:
                continue
            allowed_pkgs = THIRD_PARTY_QUARANTINE.get(root)
            if allowed_pkgs is None:
                violations.append(f"{rel}: unquarantined third-party import '{mod}' in '{pkg}'")
            elif pkg not in allowed_pkgs:
                violations.append(
                    f"{rel}: third-party import '{mod}' is not allowed in '{pkg}' (allowed: {sorted(allowed_pkgs)})",
                )
    assert not violations, "\n".join(violations)
