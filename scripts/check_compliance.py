"""API compliance verification script against local and ml-ecosystem-snapshots v0.0.11 schemas."""

from __future__ import annotations

import ast
import inspect
import json
import os
import pathlib
import sys
import types
from collections.abc import Mapping, Sequence

sys.path[:0] = [
    str(pathlib.Path(__file__).resolve().parent.parent),
    str(pathlib.Path(__file__).resolve().parent.parent / "src"),
]

from ml_ecosystem_snapshots import load_op_schema_catalog  # noqa: E402
from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path  # noqa: E402
from ml_ecosystem_snapshots.errors import format_snapshot_error  # noqa: E402
from ml_ecosystem_snapshots.frameworks.orbax_checkpoint import CANONICAL_ORBAX_OPS  # noqa: E402
from ml_ecosystem_snapshots.models import JsonValue as SnapshotJsonValue  # noqa: E402
from ml_ecosystem_snapshots.proofs import (  # noqa: E402
    EnvelopeAndHydratedPhase,
    ProvenSnapshot,
    prove_envelope_valid,
    upgrade_to_hydrated,
)
from ml_switcheroo_types import Err, Invalid, Ok, Result  # noqa: E402

from scripts.check_docs import _extract_documented_args  # noqa: E402

RELEASE_SNAPSHOT_FILENAME: str = "orbax_checkpoint_v0.12.13.json"

NAMESPACE_EMULATING_CLASSES: frozenset[str] = frozenset(
    {
        "abstract_checkpoint_manager",
        "abstract_checkpointer",
        "abstract_logger",
        "aggregate_handlers",
        "args",
        "async_checkpoint_handler",
        "async_checkpointer",
        "atomicity",
        "checkpoint",
        "checkpoint_args",
        "checkpoint_handler",
        "checkpoint_manager",
        "checkpoint_utils",
        "checkpointer",
        "epath",
        "export",
        "future",
        "handlers",
        "metadata",
        "msgpack_utils",
        "multihost",
        "nest_asyncio",
        "options",
        "orbax",
        "path",
        "pytree_checkpointer",
        "serialization",
        "standard_checkpointer",
        "step",
        "step_lib",
        "test_utils",
        "transform_utils",
        "tree",
        "type_handlers",
        "utils",
        "v1",
    }
)

DEFAULT_SOURCE_FILES: tuple[str, ...] = (
    "src/zero_orbax/__init__.py",
    "src/zero_orbax/types.py",
    "src/zero_orbax/core.py",
    "src/zero_orbax/checkpoint.py",
    "src/zero_orbax/export.py",
    "src/zero_orbax/_checkpoint/__init__.py",
    "src/zero_orbax/_checkpoint/args_lib.py",
    "src/zero_orbax/_checkpoint/checkpointer_lib.py",
    "src/zero_orbax/_checkpoint/future_lib.py",
    "src/zero_orbax/_checkpoint/handlers_lib.py",
    "src/zero_orbax/_checkpoint/manager_lib.py",
    "src/zero_orbax/_checkpoint/namespaces_lib.py",
    "src/zero_orbax/_checkpoint/options_lib.py",
    "src/zero_orbax/_checkpoint/step_lib.py",
    "src/zero_orbax/_checkpoint/transform_lib.py",
    "src/zero_orbax/_checkpoint/type_handlers_lib.py",
    "src/zero_orbax/_checkpoint/utils_lib.py",
    "src/zero_orbax/_checkpoint/v1_lib.py",
)

DEFAULT_STRUCTURAL_SNAPSHOT: dict[str, dict[str, str | list[str]]] = {
    "AbstractCheckpointManager": {
        "type": "class",
        "methods": [
            "all_steps",
            "best_step",
            "check_for_errors",
            "close",
            "delete",
            "item_metadata",
            "latest_step",
            "metadata",
            "metrics",
            "reached_preemption",
            "reload",
            "restore",
            "save",
            "should_save",
            "wait_until_finished",
        ],
    },
    "AbstractCheckpointer": {
        "type": "class",
        "methods": ["close", "metadata", "restore", "save", "structure"],
    },
    "ArrayCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "ArrayRestoreArgs": {"type": "class", "methods": ["restore_type"]},
    "AsyncCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "AsyncCheckpointer": {
        "type": "class",
        "methods": [
            "check_for_errors",
            "close",
            "create_temporary_path",
            "metadata",
            "restore",
            "save",
            "structure",
            "wait_until_finished",
        ],
    },
    "AsyncOptions": {"type": "class", "methods": []},
    "BasePyTreeCheckpointHandler": {
        "type": "class",
        "methods": [
            "async_save",
            "close",
            "finalize",
            "get_param_names",
            "metadata",
            "restore",
            "save",
        ],
    },
    "CheckpointHandler": {
        "type": "class",
        "methods": ["close", "finalize", "metadata", "restore", "save"],
    },
    "CheckpointHandlerRegistry": {
        "type": "class",
        "methods": ["add", "get", "get_all_entries", "has"],
    },
    "CheckpointManager": {
        "type": "class",
        "methods": [
            "all_steps",
            "best_step",
            "check_for_errors",
            "close",
            "delete",
            "is_saving_in_progress",
            "item_metadata",
            "latest_step",
            "metadata",
            "metrics",
            "reached_preemption",
            "reload",
            "restore",
            "save",
            "should_save",
            "wait_until_finished",
        ],
    },
    "CheckpointManagerOptions": {"type": "class", "methods": []},
    "Checkpointer": {
        "type": "class",
        "methods": [
            "close",
            "create_temporary_path",
            "metadata",
            "restore",
            "save",
            "structure",
        ],
    },
    "CompositeCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "CompositeOptions": {"type": "class", "methods": []},
    "DefaultCheckpointHandlerRegistry": {
        "type": "class",
        "methods": ["add", "get", "get_all_entries", "has"],
    },
    "Future": {"type": "class", "methods": ["result"]},
    "JaxRandomKeyCheckpointHandler": {
        "type": "class",
        "methods": [
            "async_save",
            "checkpoint_restore_args",
            "checkpoint_save_args",
            "close",
            "finalize",
            "metadata",
            "post_restore",
            "restore",
            "save",
        ],
    },
    "JsonCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "NumpyRandomKeyCheckpointHandler": {
        "type": "class",
        "methods": [
            "async_save",
            "checkpoint_restore_args",
            "checkpoint_save_args",
            "close",
            "finalize",
            "metadata",
            "post_restore",
            "restore",
            "save",
        ],
    },
    "ProtoCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "PyTreeCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "PyTreeCheckpointer": {
        "type": "class",
        "methods": [
            "close",
            "create_temporary_path",
            "metadata",
            "restore",
            "save",
            "structure",
        ],
    },
    "RestoreArgs": {"type": "class", "methods": []},
    "RestoreTransform": {"type": "class", "methods": []},
    "SaveArgs": {"type": "class", "methods": []},
    "StandardCheckpointHandler": {
        "type": "class",
        "methods": ["async_save", "close", "finalize", "metadata", "restore", "save"],
    },
    "StandardCheckpointer": {
        "type": "class",
        "methods": [
            "check_for_errors",
            "close",
            "create_temporary_path",
            "metadata",
            "restore",
            "save",
            "structure",
            "wait_until_finished",
        ],
    },
    "Transform": {"type": "class", "methods": []},
    "__version__": {"type": "other"},
    "abstract_checkpoint_manager": {"type": "namespace"},
    "abstract_checkpointer": {"type": "namespace"},
    "aggregate_handlers": {"type": "namespace"},
    "apply_transformations": {"type": "function"},
    "args": {"type": "namespace"},
    "async_checkpointer": {"type": "namespace"},
    "asyncio": {"type": "namespace"},
    "checkpoint_args": {"type": "namespace"},
    "checkpoint_manager": {"type": "namespace"},
    "checkpoint_utils": {"type": "namespace"},
    "checkpointer": {"type": "namespace"},
    "contextlib": {"type": "namespace"},
    "functools": {"type": "namespace"},
    "future": {"type": "namespace"},
    "handlers": {"type": "namespace"},
    "logging": {"type": "namespace"},
    "merge_trees": {"type": "function"},
    "metadata": {"type": "namespace"},
    "msgpack_utils": {"type": "namespace"},
    "multihost": {"type": "namespace"},
    "nest_asyncio": {"type": "namespace"},
    "options": {"type": "namespace"},
    "path": {"type": "namespace"},
    "pytree_checkpointer": {"type": "namespace"},
    "serialization": {"type": "namespace"},
    "standard_checkpointer": {"type": "namespace"},
    "step": {"type": "namespace"},
    "test_utils": {"type": "namespace"},
    "transform_utils": {"type": "namespace"},
    "tree": {"type": "namespace"},
    "type_handlers": {"type": "namespace"},
    "utils": {"type": "namespace"},
}


def load_proven_orbax_snapshot(
    release_snapshot_path: str | None = None,
    *,
    snapshot_filename: str = RELEASE_SNAPSHOT_FILENAME,
) -> Result[str, ProvenSnapshot[EnvelopeAndHydratedPhase]]:
    """Resolve, envelope-validate, and hydrate ``orbax_checkpoint_v0.12.13.json`` via ``ProvenSnapshot``.

    Args:
        release_snapshot_path: Optional explicit path to the snapshot JSON. Defaults to None.
        snapshot_filename: Packaged snapshot filename resolved when ``release_snapshot_path`` is None.

    Returns:
        Result[str, ProvenSnapshot[EnvelopeAndHydratedPhase]]: ``Ok(ProvenSnapshot)`` or ``Err(reason)``.
    """
    if release_snapshot_path is not None:
        if not os.path.exists(release_snapshot_path):
            return Err(f"Error: v0.0.11 release snapshot not found at {release_snapshot_path}")
        resolved_path = release_snapshot_path
    else:
        path_res = resolve_snapshot_path(snapshot_filename)
        if isinstance(path_res, Err):
            return Err(
                f"Error: v0.0.11 release snapshot not found: {format_snapshot_error(path_res.error)}"
            )
        resolved_path = path_res.value

    with open(resolved_path, encoding="utf-8") as f:
        raw_payload: dict[str, SnapshotJsonValue] = json.load(f)

    env_val = prove_envelope_valid(raw_payload)
    if isinstance(env_val, Invalid):
        reasons = "; ".join(format_snapshot_error(err) for err in env_val.errors.to_tuple())
        return Err(f"Error: invalid snapshot envelope in {resolved_path}: {reasons}")

    hyd_val = upgrade_to_hydrated(env_val.value)
    if isinstance(hyd_val, Invalid):
        reasons = "; ".join(format_snapshot_error(err) for err in hyd_val.errors.to_tuple())
        return Err(f"Error: snapshot hydration failed in {resolved_path}: {reasons}")

    return Ok(hyd_val.value)


def dump_api(module: types.ModuleType) -> dict[str, dict[str, str | list[str]]]:
    """Introspect a Python module and build a structural dictionary of its public symbols.

    Args:
        module: The imported module object to inspect.

    Returns:
        dict[str, dict[str, str | list[str]]]: Mapping of symbol name to ``{"type": ..., "methods": ...}``.
    """
    api: dict[str, dict[str, str | list[str]]] = {}
    for name, obj in inspect.getmembers(module):
        if name.startswith("_") and name not in ("__version__",):
            continue
        if inspect.isclass(obj):
            methods: list[str] = [
                m_name
                for m_name, m_obj in inspect.getmembers(obj)
                if not m_name.startswith("_") and callable(m_obj)
            ]
            api[name] = {"type": "class", "methods": sorted(methods)}
        elif isinstance(obj, types.ModuleType):
            api[name] = {"type": "namespace"}
        elif inspect.isfunction(obj) or inspect.isbuiltin(obj):
            api[name] = {"type": "function"}
        else:
            api[name] = {"type": "other"}
    return api


def verify_snapshot_compliance(
    current_api: Mapping[str, Mapping[str, str | list[str]]],
    snapshot: Mapping[str, Mapping[str, str | list[str]]],
) -> list[str]:
    """Compare the introspected API against the expected structural snapshot dictionary.

    Args:
        current_api: Dictionary produced by ``dump_api``.
        snapshot: Expected snapshot dictionary loaded from ``orbax_api_snapshot.json``.

    Returns:
        list[str]: List of mismatch error strings (empty if 100% compliant).
    """
    errors: list[str] = []
    ignored_names = {
        "__version__",
        "logging",
        "contextlib",
        "functools",
        "asyncio",
        "nest_asyncio",
    }

    for name, expected in snapshot.items():
        if name in ignored_names:
            continue
        if name not in current_api:
            errors.append(f"Missing symbol in zero_orbax.checkpoint: {name}")
            continue

        actual = current_api[name]
        expected_type = expected.get("type")
        actual_type = actual.get("type")

        if (
            name in NAMESPACE_EMULATING_CLASSES
            and expected_type == "namespace"
            and actual_type in ("class", "namespace")
        ):
            continue
        if expected_type != actual_type:
            errors.append(f"Type mismatch for {name}: expected {expected_type}, got {actual_type}")
            continue

        if expected_type == "class" and actual_type == "class":
            raw_exp_methods = expected.get("methods", [])
            raw_act_methods = actual.get("methods", [])
            expected_methods = set(raw_exp_methods) if isinstance(raw_exp_methods, list) else set()
            actual_methods = set(raw_act_methods) if isinstance(raw_act_methods, list) else set()
            missing_methods = sorted(expected_methods - actual_methods)
            if missing_methods:
                errors.append(f"Class {name} is missing methods: {', '.join(missing_methods)}")

    return errors


def _extract_func_param_specs(
    fn_node: ast.FunctionDef,
    skip_self: bool,
) -> list[tuple[str, str, str | None, str | None]]:
    """Extract parameter ``(name, kind, default, annotation)`` tuples from a function AST node.

    Args:
        fn_node: ``ast.FunctionDef`` node to inspect.
        skip_self: Whether to omit leading ``self`` or ``cls`` parameter.

    Returns:
        list[tuple[str, str, str | None, str | None]]: Extracted parameter specifications.
    """
    args = fn_node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    if skip_self and pos_args and pos_args[0].arg in ("self", "cls"):
        pos_args = pos_args[1:]
    non_def_count = len(pos_args) - len(args.defaults)
    specs: list[tuple[str, str, str | None, str | None]] = []
    for idx, arg_node in enumerate(pos_args):
        kind = "POSITIONAL_ONLY" if idx < len(args.posonlyargs) else "POSITIONAL_OR_KEYWORD"
        default_str = (
            ast.unparse(args.defaults[idx - non_def_count]) if idx >= non_def_count else None
        )
        ann_str = ast.unparse(arg_node.annotation) if arg_node.annotation is not None else None
        specs.append((arg_node.arg, kind, default_str, ann_str))
    if args.vararg is not None:
        var_ann = (
            ast.unparse(args.vararg.annotation) if args.vararg.annotation is not None else None
        )
        specs.append((args.vararg.arg, "VAR_POSITIONAL", None, var_ann))
    for idx, kw_arg in enumerate(args.kwonlyargs):
        kw_def = args.kw_defaults[idx]
        def_str = ast.unparse(kw_def) if kw_def is not None else None
        ann_str = ast.unparse(kw_arg.annotation) if kw_arg.annotation is not None else None
        specs.append((kw_arg.arg, "KEYWORD_ONLY", def_str, ann_str))
    if args.kwarg is not None:
        kw_ann = ast.unparse(args.kwarg.annotation) if args.kwarg.annotation is not None else None
        specs.append((args.kwarg.arg, "VAR_KEYWORD", None, kw_ann))
    return specs


def _extract_node_params_and_doc(
    node: ast.ClassDef | ast.FunctionDef,
) -> tuple[list[tuple[str, str, str | None, str | None]], str, set[str]]:
    """Extract parameter specs, docstring, and documented parameter names from a class or function AST node.

    Args:
        node: ``ast.ClassDef`` or ``ast.FunctionDef`` node.

    Returns:
        tuple[list[tuple[str, str, str | None, str | None]], str, set[str]]:
            Tuple of ``(param_specs, docstring, documented_arg_names)``.
    """
    doc = ast.get_docstring(node) or ""
    if isinstance(node, ast.FunctionDef):
        return _extract_func_param_specs(node, skip_self=False), doc, _extract_documented_args(doc)

    for child in node.body:
        if isinstance(child, ast.FunctionDef) and child.name == "__init__":
            init_doc = ast.get_docstring(child) or ""
            combined_doc = " ".join((doc, init_doc)).strip()
            return (
                _extract_func_param_specs(child, skip_self=True),
                combined_doc,
                _extract_documented_args(init_doc) | _extract_documented_args(doc),
            )

    field_specs: list[tuple[str, str, str | None, str | None]] = []
    documented_fields: set[str] = set(_extract_documented_args(doc))
    for child in node.body:
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
            fname = child.target.id
            def_str = ast.unparse(child.value) if child.value is not None else None
            ann_str = ast.unparse(child.annotation)
            field_specs.append((fname, "POSITIONAL_OR_KEYWORD", def_str, ann_str))
            documented_fields.add(fname)
    return field_specs, doc, documented_fields


def collect_ast_definitions(
    source_files: Sequence[str] = DEFAULT_SOURCE_FILES,
) -> dict[str, ast.ClassDef | ast.FunctionDef]:
    """Parse ``source_files`` into a mapping of symbol names and qualified names to AST nodes.

    Args:
        source_files: Sequence of Python file paths to parse. Defaults to ``DEFAULT_SOURCE_FILES``.

    Returns:
        dict[str, ast.ClassDef | ast.FunctionDef]: Mapping of symbol/qualified names to AST definitions.
    """
    definitions: dict[str, ast.ClassDef | ast.FunctionDef] = {}
    for rel_path in source_files:
        if not os.path.exists(rel_path):
            continue
        with open(rel_path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=rel_path)
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                definitions[node.name] = node
                if isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.ClassDef, ast.FunctionDef)):
                            definitions[f"{node.name}.{sub.name}"] = sub
    return definitions


def verify_v009_compliance(
    definitions: Mapping[str, ast.ClassDef | ast.FunctionDef],
    release_snapshot_path: str | None = None,
    *,
    catalog_domain: str = "orbax",
) -> list[str]:
    """Verify AST definitions against ``ml-ecosystem-snapshots`` v0.0.11 canonical ops, catalog, and ``ProvenSnapshot``.

    Args:
        definitions: Mapping of symbol names to ``ast.ClassDef`` or ``ast.FunctionDef`` nodes.
        release_snapshot_path: Optional path to ``orbax_checkpoint_v0.12.13.json``. Defaults to None.
        catalog_domain: OpSchema catalog domain name to verify via ``load_op_schema_catalog``. Defaults to ``"orbax"``.

    Returns:
        list[str]: List of compliance error strings (empty if 100% compliant).
    """
    errors: list[str] = []

    for spec in CANONICAL_ORBAX_OPS:
        api_path = spec.api_path
        rel_key = (
            api_path.replace("orbax.checkpoint.", "")
            .replace("orbax.export.", "")
            .replace("orbax.", "")
        )
        node = definitions.get(rel_key) or definitions.get(spec.name)
        if node is None:
            errors.append(
                f"Missing v0.0.11 canonical symbol: {api_path} (submodule {spec.submodule})"
            )
            continue
        actual_kind = "class" if isinstance(node, ast.ClassDef) else "function"
        if actual_kind != spec.kind:
            errors.append(f"Kind mismatch for {api_path}: expected {spec.kind}, got {actual_kind}")
            continue

        param_specs, doc, doc_args = _extract_node_params_and_doc(node)
        if not doc.strip():
            errors.append(f"Missing docstring on {api_path}")
        actual_param_map = {p[0]: p for p in param_specs}
        for param in spec.params:
            p_name = param.name
            if p_name not in actual_param_map:
                errors.append(f"Missing parameter '{p_name}' on {api_path}")
                continue
            _, _, _, p_ann = actual_param_map[p_name]
            if not p_ann:
                errors.append(f"Missing type annotation for parameter '{p_name}' on {api_path}")
            if p_name not in doc_args:
                errors.append(f"Missing docstring entry for parameter '{p_name}' on {api_path}")

    catalog_res = load_op_schema_catalog(catalog_domain)
    if isinstance(catalog_res, Err):
        errors.append(
            f"Error: catalog '{catalog_domain}' load failed: {format_snapshot_error(catalog_res.error)}"
        )
    else:
        for op_name, op_schema in sorted(catalog_res.value.items()):
            cat_node = definitions.get(op_name)
            if cat_node is None:
                errors.append(f"Missing catalog symbol in '{catalog_domain}_ops.json': {op_name}")
                continue
            cat_params, _, _ = _extract_node_params_and_doc(cat_node)
            cat_param_names = {p[0] for p in cat_params}
            for req_name in (*op_schema.inputs, *op_schema.attributes.keys()):
                if req_name not in cat_param_names:
                    errors.append(
                        f"Missing catalog parameter '{req_name}' on {op_name} ({catalog_domain}_ops.json)"
                    )

    proven_res = load_proven_orbax_snapshot(release_snapshot_path)
    if isinstance(proven_res, Err):
        errors.append(proven_res.error)
        return errors

    for entry in proven_res.value.all_refs():
        api_path_val = entry.api_path
        rel_entry_key = (
            api_path_val.replace("orbax.checkpoint.", "")
            .replace("orbax.export.", "")
            .replace("orbax.", "")
        )
        node = definitions.get(rel_entry_key) or definitions.get(entry.name)
        if node is None:
            errors.append(f"Missing v0.12.13 release symbol: {api_path_val}")
            continue
        param_specs, doc, _ = _extract_node_params_and_doc(node)
        if not doc.strip():
            errors.append(f"Missing docstring on v0.12.13 symbol: {api_path_val}")
        actual_names = {p[0] for p in param_specs}
        for p_item in entry.params:
            if p_item.name not in actual_names:
                errors.append(f"Missing v0.12.13 parameter '{p_item.name}' on {api_path_val}")

    return errors


verify_v011_compliance = verify_v009_compliance


def check_compliance(
    snapshot_path: str | None = None,
    release_snapshot_path: str | None = None,
    source_files: Sequence[str] = DEFAULT_SOURCE_FILES,
) -> tuple[bool, list[str]]:
    """Run the full API and ``ml-ecosystem-snapshots`` v0.0.11 compliance check.

    Args:
        snapshot_path: Optional override path to a structural snapshot JSON. Defaults to None.
        release_snapshot_path: Optional override path to ``orbax_checkpoint_v0.12.13.json``. Defaults to None.
        source_files: Sequence of source files to parse for AST compliance. Defaults to ``DEFAULT_SOURCE_FILES``.

    Returns:
        tuple[bool, list[str]]: Tuple of ``(is_compliant, error_messages)``.
    """
    import zero_orbax.checkpoint as zcp

    if snapshot_path is not None:
        if not os.path.exists(snapshot_path):
            return False, [f"Error: Snapshot not found at {snapshot_path}"]
        with open(snapshot_path, encoding="utf-8") as f:
            snapshot: Mapping[str, Mapping[str, str | list[str]]] = json.load(f)
    else:
        snapshot = DEFAULT_STRUCTURAL_SNAPSHOT

    current_api = dump_api(zcp)
    errors = verify_snapshot_compliance(current_api, snapshot)
    if snapshot_path is None or release_snapshot_path is not None:
        ast_defs = collect_ast_definitions(source_files)
        errors.extend(
            verify_v009_compliance(
                ast_defs,
                release_snapshot_path=release_snapshot_path,
            )
        )
    return len(errors) == 0, errors


def main(
    snapshot_path: str | None = None,
    release_snapshot_path: str | None = None,
) -> int:
    """Execute the compliance verification CLI.

    Args:
        snapshot_path: Optional override path to ``orbax_api_snapshot.json``. Defaults to None.
        release_snapshot_path: Optional override path to ``orbax_checkpoint_v0.12.13.json``. Defaults to None.

    Returns:
        int: Exit code (0 on 100% compliance, 1 on failure).
    """
    ok, errors = check_compliance(
        snapshot_path=snapshot_path,
        release_snapshot_path=release_snapshot_path,
    )
    if not ok:
        print("Compliance check failed!")
        for error in errors:
            print(f" - {error}")
        return 1

    print("Compliance Check Passed! 100% compliant.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
