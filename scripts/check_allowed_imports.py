"""AST parser enforcing runtime vs. test/script import boundaries in zero-orbax."""

from __future__ import annotations

import ast
import os
import pathlib
import pkgutil
import sys
from collections.abc import Sequence

ALLOWED_RUNTIME_PACKAGES: frozenset[str] = frozenset(
    {
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "zero_chex",
        "zero_flax",
        "zero_optax",
        "zero_jax",
        "zero_orbax",
    }
)
ALLOWED_DEV_ONLY_PACKAGES: frozenset[str] = frozenset(
    {
        "absl",
        "cdd",
        "ml_ecosystem_snapshots",
        "pydantic",
        "pytest",
        "scripts",
        "tests",
    }
)
FORBIDDEN_PACKAGES_EVERYWHERE: frozenset[str] = frozenset(
    {
        "ml_switcheroo",
        "zero_grain",
    }
)


def _default_stdlib_names() -> frozenset[str]:
    """Build the set of standard library module names across Python versions.

    Returns:
        frozenset[str]: Standard library module names.
    """
    names: set[str] = set(sys.builtin_module_names)
    names.update(sys.stdlib_module_names)
    for mod in pkgutil.iter_modules():
        if "site-packages" not in str(mod.module_finder):
            names.add(mod.name)
    return frozenset(names)


DEFAULT_STDLIB_NAMES: frozenset[str] = _default_stdlib_names()


def _is_runtime_source_path(filepath: str) -> bool:
    """Determine whether ``filepath`` resides inside the runtime ``src/`` tree.

    Args:
        filepath: Candidate file path string.

    Returns:
        bool: ``True`` if ``filepath`` is inside ``src/`` or ``src/zero_orbax/``.
    """
    parts = pathlib.Path(filepath).parts
    return "src" in parts or "zero_orbax" in parts


def _is_allowed_module(
    base_module: str,
    stdlib_names: frozenset[str],
    *,
    runtime_only: bool,
) -> bool:
    """Check whether an imported root module name is permitted in the given scope.

    Args:
        base_module: Top-level package name extracted from an import node.
        stdlib_names: Set of standard library module names.
        runtime_only: When ``True``, disallow test/script-only packages such as
            ``ml_ecosystem_snapshots`` and ``pydantic``.

    Returns:
        bool: ``True`` if the module is allowed, ``False`` otherwise.
    """
    if base_module in FORBIDDEN_PACKAGES_EVERYWHERE:
        return False
    if base_module in ALLOWED_RUNTIME_PACKAGES or base_module in stdlib_names:
        return True
    if not runtime_only and base_module in ALLOWED_DEV_ONLY_PACKAGES:
        return True
    return False


def check_file(
    filepath: str,
    stdlib_names: frozenset[str] | None = None,
    *,
    runtime_only: bool | None = None,
) -> bool:
    """Check a Python source file for disallowed third-party or out-of-tier imports.

    Args:
        filepath: Path to the Python file to inspect.
        stdlib_names: Optional override set of standard library module names. Defaults to None.
        runtime_only: Optional explicit flag enforcing runtime-only ``src/`` rules. When None,
            inferred from ``filepath``.

    Returns:
        bool: ``True`` if the file contains only allowed imports, ``False`` on violations or syntax errors.
    """
    active_stdlib = stdlib_names if stdlib_names is not None else DEFAULT_STDLIB_NAMES
    enforce_runtime = _is_runtime_source_path(filepath) if runtime_only is None else runtime_only
    with open(filepath, encoding="utf-8") as f:
        source = f.read()

    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError:
        print(f"Syntax error in {filepath}")
        return False

    errors: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                base_module = alias.name.split(".")[0]
                if not _is_allowed_module(
                    base_module,
                    active_stdlib,
                    runtime_only=enforce_runtime,
                ):
                    errors.append((node.lineno, base_module))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            base_module = node.module.split(".")[0]
            if not _is_allowed_module(
                base_module,
                active_stdlib,
                runtime_only=enforce_runtime,
            ):
                errors.append((node.lineno, base_module))

    if errors:
        for lineno, module in errors:
            print(f"{filepath}:{lineno}: Disallowed 3rd party import detected: '{module}'")
        return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Run the allowed-imports check across CLI file or directory arguments.

    Args:
        argv: Optional sequence of file or directory paths to inspect. Defaults to ``sys.argv[1:]``.

    Returns:
        int: Exit code (0 if all files pass, 1 if any file fails).
    """
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if not args_list:
        args_list = ["src/zero_orbax", "scripts", "tests"]
    success = True
    for arg in args_list:
        if os.path.isdir(arg):
            for root, _, files in sorted(os.walk(arg)):
                for file in sorted(files):
                    if file.endswith(".py") and not check_file(os.path.join(root, file)):
                        success = False
        elif arg.endswith(".py") and not check_file(arg):
            success = False
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
