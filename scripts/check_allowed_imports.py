"""AST parser enforcing runtime vs. test/script import boundaries in zero-orbax."""

from __future__ import annotations

import ast
import importlib
import os
import pathlib
import sys
import types
from collections.abc import Callable, Iterable, Mapping, Sequence

ALLOWED_RUNTIME_PACKAGES: frozenset[str] = frozenset(
    {
        "ml_switcheroo_types",
        "ml_switcheroo_ir",
        "ml_switcheroo_compiler",
        "zero_chex",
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
        "zero_flax",
        "zero_grain",
    }
)


def _default_stdlib_names() -> frozenset[str]:
    """Build the set of standard library module names for Python 3.10+.

    Returns:
        frozenset[str]: Standard library module names.
    """
    return frozenset(sys.builtin_module_names) | sys.stdlib_module_names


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


def verify_runtime_import_closure(
    packages: Iterable[str] = ALLOWED_RUNTIME_PACKAGES,
    forbidden_packages: frozenset[str] = FORBIDDEN_PACKAGES_EVERYWHERE,
    *,
    importer: Callable[[str], types.ModuleType] = importlib.import_module,
    loaded_modules: Mapping[str, types.ModuleType | None] | None = None,
) -> list[str]:
    """Verify every runtime package imports cleanly without loading forbidden transitive modules.

    Args:
        packages: Runtime top-level package names to import and validate.
        forbidden_packages: Top-level package names prohibited from entering ``sys.modules``.
        importer: Pure module loader callback. Defaults to ``importlib.import_module``.
        loaded_modules: Optional explicit module table snapshot. Defaults to ``sys.modules``.

    Returns:
        list[str]: Human-readable violation messages (empty when the closure is clean).
    """
    violations: list[str] = []
    for pkg in sorted(set(packages)):
        try:
            importer(pkg)
        except ImportError as exc:
            violations.append(f"Runtime import closure failure for '{pkg}': {exc}")

    active_modules = loaded_modules if loaded_modules is not None else sys.modules
    forbidden_loaded = sorted(
        {
            mod_name.split(".")[0]
            for mod_name, mod_obj in active_modules.items()
            if mod_obj is not None and mod_name.split(".")[0] in forbidden_packages
        }
    )
    for root_pkg in forbidden_loaded:
        violations.append(f"Forbidden transitive runtime module loaded: '{root_pkg}'")
    return violations


def main(
    argv: Sequence[str] | None = None,
    *,
    runtime_closure_checker: Callable[[], list[str]] = verify_runtime_import_closure,
) -> int:
    """Run the allowed-imports check and optional runtime import closure audit.

    Args:
        argv: Optional CLI argument sequence (paths and optional ``--verify-runtime-closure``).
            Defaults to ``sys.argv[1:]``.
        runtime_closure_checker: Callback returning runtime closure violation strings when
            ``--verify-runtime-closure`` is passed. Defaults to ``verify_runtime_import_closure``.

    Returns:
        int: Exit code (0 if all checks pass, 1 if any AST or runtime closure check fails).
    """
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    verify_closure = "--verify-runtime-closure" in raw_args
    args_list = [arg for arg in raw_args if arg != "--verify-runtime-closure"]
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
    if verify_closure:
        closure_errors = runtime_closure_checker()
        if closure_errors:
            for err in closure_errors:
                print(err)
            success = False
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
