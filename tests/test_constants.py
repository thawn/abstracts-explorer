"""Guardrail tests for the constants conventions."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "abstracts_explorer"


def _python_files():
    """Yield all Python files in the package."""
    yield from PACKAGE_ROOT.rglob("*.py")


def _top_level_constants(tree: ast.Module):
    """Yield ``(name, value_node)`` for top-level constant assignments."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id, node.value


def test_no_private_constant_aliases():
    """Private aliases like ``_X = X`` should not be used."""
    violations = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, value in _top_level_constants(tree):
            if name.startswith("_") and name.isupper() and isinstance(value, ast.Name) and value.id == name[1:]:
                violations.append(f"{path}: {name} = {value.id}")
    assert not violations, "Private constant aliases found:\n" + "\n".join(violations)


def test_no_cross_module_private_constant_imports():
    """Underscore-prefixed uppercase constants must not cross module boundaries."""
    violations = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level == 0 and not (node.module or "").startswith("abstracts_explorer"):
                continue
            for alias in node.names:
                if alias.name.startswith("_") and alias.name.isupper():
                    module = node.module or "." * node.level
                    violations.append(f"{path}: from {module} import {alias.name}")
    assert not violations, "Cross-module private constant imports found:\n" + "\n".join(violations)


def test_no_duplicate_public_constant_names_across_constants_modules():
    """Each public constant name should have a single constants-module owner."""
    owners = defaultdict(list)
    for path in PACKAGE_ROOT.rglob("constants.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, _value in _top_level_constants(tree):
            if name.isupper() and not name.startswith("_"):
                owners[name].append(str(path.relative_to(PACKAGE_ROOT)))
    duplicates = {name: files for name, files in owners.items() if len(files) > 1}
    assert not duplicates, f"Duplicate public constants across constants modules: {duplicates}"
