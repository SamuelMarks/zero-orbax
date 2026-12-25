"""Unit tests for all quality, compliance, documentation, function coverage, and typing scripts."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import types

from ml_switcheroo_types import Err

from scripts import (
    check_allowed_imports,
    check_compliance,
    check_docs,
    check_function_coverage,
    generate_snapshot,
    lint_typing,
    update_badges,
)

NL = os.linesep


def test_check_allowed_imports(tmp_path: pathlib.Path) -> None:
    """Test check_allowed_imports across runtime/dev tiers, forbidden packages, and syntax errors.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    good_file = tmp_path / "good.py"
    good_lines = [
        "import os",
        "from pydantic import BaseModel",
        "from . import local_mod",
        "from .sub import x",
    ]
    good_file.write_text(NL.join(good_lines) + NL, encoding="utf-8")
    assert check_allowed_imports.check_file(str(good_file)) is True
    assert check_allowed_imports.check_file(str(good_file), runtime_only=True) is False
    assert check_allowed_imports.main([str(good_file), "ignore.txt"]) == 0

    forbidden_dev = tmp_path / "forbidden_dev.py"
    forbidden_dev.write_text(
        NL.join(
            [
                "import ml_switcheroo",
                "from zero_flax import nnx",
                "from zero_grain import DataLoader",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_allowed_imports.check_file(str(forbidden_dev)) is False

    bad_import = tmp_path / "bad_import.py"
    bad_lines = [
        "import torch",
        "from tensorflow import keras",
    ]
    bad_import.write_text(NL.join(bad_lines) + NL, encoding="utf-8")
    assert check_allowed_imports.check_file(str(bad_import)) is False
    assert check_allowed_imports.main([str(bad_import)]) == 1
    (tmp_path / "ignore.txt").write_text("txt", encoding="utf-8")
    assert check_allowed_imports.main([str(tmp_path)]) == 1
    assert check_allowed_imports.main([]) == 0

    syntax_err = tmp_path / "syntax_err.py"
    syntax_err.write_text("def broken(:" + NL, encoding="utf-8")
    assert check_allowed_imports.check_file(str(syntax_err)) is False

    stub_module = types.ModuleType("stub_module")

    def _ok_importer(name: str) -> types.ModuleType:
        """Return a synthetic module for ``name``.

        Args:
            name: Module identifier requested by the closure check.

        Returns:
            types.ModuleType: Loaded module stub.
        """
        return types.ModuleType(name)

    def _broken_optax_importer(name: str) -> types.ModuleType:
        """Simulate missing transitive ``zero_grain`` when importing ``zero_optax``.

        Args:
            name: Module identifier requested by the closure check.

        Returns:
            types.ModuleType: Loaded module stub for non-failing modules.

        Raises:
            ModuleNotFoundError: When ``name == "zero_optax"``.
        """
        if name == "zero_optax":
            raise ModuleNotFoundError("No module named 'zero_grain'")
        return types.ModuleType(name)

    assert (
        check_allowed_imports.verify_runtime_import_closure(
            packages=("zero_jax", "zero_orbax"),
            importer=_ok_importer,
            loaded_modules={"zero_jax": stub_module, "zero_grain": None},
        )
        == []
    )
    missing_dep_errors = check_allowed_imports.verify_runtime_import_closure(
        packages=("zero_jax", "zero_optax"),
        importer=_broken_optax_importer,
        loaded_modules={"zero_jax": stub_module},
    )
    assert missing_dep_errors == [
        "Runtime import closure failure for 'zero_optax': No module named 'zero_grain'"
    ]
    dirty_venv_errors = check_allowed_imports.verify_runtime_import_closure(
        packages=("zero_optax",),
        importer=_ok_importer,
        loaded_modules={
            "zero_optax": stub_module,
            "zero_grain": stub_module,
            "zero_grain.python": stub_module,
        },
    )
    assert dirty_venv_errors == ["Forbidden transitive runtime module loaded: 'zero_grain'"]

    def _clean_closure() -> list[str]:
        """Return zero runtime closure violations.

        Returns:
            list[str]: Empty violation list.
        """
        return []

    def _failing_closure() -> list[str]:
        """Return a simulated runtime closure violation list.

        Returns:
            list[str]: Single runtime closure failure diagnostic.
        """
        return ["Runtime import closure failure for 'zero_optax': No module named 'zero_grain'"]

    assert (
        check_allowed_imports.main(
            ["--verify-runtime-closure", str(good_file)],
            runtime_closure_checker=_clean_closure,
        )
        == 0
    )
    assert (
        check_allowed_imports.main(
            ["--verify-runtime-closure", str(good_file)],
            runtime_closure_checker=_failing_closure,
        )
        == 1
    )
    assert "scripts" not in check_allowed_imports.DEFAULT_STDLIB_NAMES
    assert "tests" not in check_allowed_imports.DEFAULT_STDLIB_NAMES
    assert check_allowed_imports.verify_runtime_import_closure() == []


def test_check_docs(tmp_path: pathlib.Path) -> None:
    """Test check_docs across fully documented files, missing docstrings, stub docstrings, and missing/extra Args/Returns/Raises.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    valid_dir = tmp_path / "valid_pkg"
    valid_dir.mkdir()
    (valid_dir / "README.txt").write_text("ignored non-py file", encoding="utf-8")
    valid_py = valid_dir / "mod.py"
    valid_lines = [
        '"""Valid module docstring."""',
        "",
        "class Sample:",
        '    """Sample class docstring."""',
        "",
        "def zero_params() -> int:",
        '    """Return constant one.',
        "",
        "    Returns:",
        "        int: One.",
        '    """',
        "    return 1",
        "",
        "async def add(a: int, *args: int, **kwargs: int) -> int:",
        '    """Add integers.',
        "",
        "    Args:",
        "        a: First number",
        "            continued on a second line.",
        "        *args: Extra positional numbers.",
        "        **kwargs: Extra keyword numbers.",
        "",
        "    Returns:",
        "        int: Sum.",
        '    """',
        "    def _nested() -> int:",
        '        """Nested helper.',
        "",
        "        Returns:",
        "            int: Zero.",
        "",
        "        Raises:",
        "            ValueError: Never.",
        '        """',
        "        if False:",
        '            raise ValueError("nested")',
        "        return 0",
        "    return a + _nested()",
        "",
        "CONST_VAL = 1",
    ]
    valid_py.write_text(NL.join(valid_lines) + NL, encoding="utf-8")
    out_json = tmp_path / "doc_cov.json"
    assert (
        check_docs.main(
            target_dirs=[str(valid_dir), str(tmp_path / "nonexistent_dir")],
            output_json_path=str(out_json),
        )
        == 0
    )

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    cov, missing = check_docs.run_doc_check(
        target_dirs=[str(empty_dir)],
        output_json_path=None,
    )
    assert cov == 100.0
    assert missing == 0

    invalid_dir = tmp_path / "invalid_pkg"
    invalid_dir.mkdir()
    bad_doc_lines = [
        "class UndocClass:",
        "    pass",
        "",
        "class StubClass:",
        '    """Represent the class."""',
        "",
        "def no_doc(x: int) -> int:",
        "    return x",
        "",
        "def stub_doc() -> None:",
        '    """Test function."""',
        "    return None",
        "",
        "def missing_arg_doc(x: int, y: int) -> int:",
        '    """Compute value.',
        "",
        "    Args:",
        "        x: Documented x.",
        "        z: Extra documented z.",
        '    """',
        '    raise ValueError("err")',
        "",
        "def no_annotation_fn():",
        '    """No return annotation."""',
        "    return None",
    ]
    bad_doc_path = invalid_dir / "bad_docs.py"
    bad_doc_path.write_text(NL.join(bad_doc_lines) + NL, encoding="utf-8")
    m_strict, _ = check_docs.check_file(str(bad_doc_path), strict_sections=True)
    assert m_strict >= 6

    (invalid_dir / "stub_mod.py").write_text(
        '"""Provide module docstring."""' + NL,
        encoding="utf-8",
    )
    (invalid_dir / "empty_mod.py").write_text("X = 1" + NL, encoding="utf-8")
    assert (
        check_docs.main(
            target_dirs=[str(invalid_dir)],
            output_json_path=str(out_json),
        )
        == 1
    )


def test_lint_typing(tmp_path: pathlib.Path) -> None:
    """Test lint_typing on clean files, Any/object annotations, pragmas, noqa/TYPE_CHECKING in src/, and dunders.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert lint_typing.main(["src", "scripts", "tests"]) == 0

    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    clean_lines = [
        '"""Clean module."""',
        "",
        "import typing",
        "from typing import TYPE_CHECKING  #" + " noqa: F401",
        "",
        "if typing.TYPE_CHECKING:",
        "    pass",
        "",
        "class Box:",
        '    """Box class."""',
        "",
        "class SubBox(Box, metaclass=type):",
        '    """SubBox class."""',
        "",
        "    def get(self, x: int = 1) -> int:",
        '        """Get x.',
        "",
        "        Args:",
        "            x: Input.",
        '        """',
        "        return x",
    ]
    (clean_dir / "ok.py").write_text(NL.join(clean_lines) + NL, encoding="utf-8")
    assert lint_typing.main([str(clean_dir), str(tmp_path / "missing_dir")]) == 0

    bad_dir = tmp_path / "bad"
    bad_src_dir = bad_dir / "src"
    bad_src_dir.mkdir(parents=True)
    bad_file = bad_src_dir / "violations.py"
    bad_lines = [
        "import builtins",
        "from typing import Any, TYPE_CHECKING, Tuple as cast",
        "import typing",
        "if typing.TYPE_CHECKING:  #" + " noqa: F401",
        "    pass",
        "BadAlias = Any",
        "class BadClass(object, metaclass=Any):",
        "    def __getattr__(self, name: str) -> int:",
        "        return 0  #" + " pragma: no cover",
        "x: Any = 1  #" + " type: ignore",
        "y: typing.Any = 2  #" + " pragma: no branch",
        "def untyped(a, *args, **kwargs):",
        "    return getattr(a, 'x')",
        "def bad_types(a: object = object, *args: Any, **kwargs: object) -> Any:",
        "    typing.cast(int, a)",
        "    globals()",
        "    return a.__dict__",
    ]
    bad_file.write_text(NL.join(bad_lines) + NL, encoding="utf-8")
    assert lint_typing.main([str(bad_dir)]) == 1

    syntax_bad = bad_dir / "syntax_bad.py"
    syntax_bad.write_text("def broken(:" + NL, encoding="utf-8")
    errs = lint_typing.scan_file(str(syntax_bad))
    assert len(errs) == 1


def test_check_compliance_and_generate_snapshot(tmp_path: pathlib.Path) -> None:
    """Test check_compliance and generate_snapshot across compliant, invalid envelope, and failed hydration snapshots.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert check_compliance.main() == 0
    assert generate_snapshot.main(output_path=None) == 0

    snap_out = tmp_path / "snap.json"
    assert generate_snapshot.main(output_path=str(snap_out)) == 0
    assert check_compliance.main(snapshot_path=str(snap_out)) == 0

    assert check_compliance.main(snapshot_path=str(tmp_path / "missing_snap.json")) == 1

    missing_res = check_compliance.load_proven_orbax_snapshot(
        snapshot_filename="nonexistent_orbax_v999.json"
    )
    assert isinstance(missing_res, Err)

    bad_env_file = tmp_path / "bad_envelope.json"
    bad_env_file.write_text('{"schema_version": "0.0.0"}', encoding="utf-8")
    bad_env_res = check_compliance.load_proven_orbax_snapshot(str(bad_env_file))
    assert isinstance(bad_env_res, Err)
    assert "invalid snapshot envelope" in bad_env_res.error

    bad_hyd_file = tmp_path / "bad_hydration.json"
    bad_hyd_file.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "orbax_checkpoint",
                "version": "0.12.13",
                "categories": {"array": [{}]},
            }
        ),
        encoding="utf-8",
    )
    bad_hyd_res = check_compliance.load_proven_orbax_snapshot(str(bad_hyd_file))
    assert isinstance(bad_hyd_res, Err)
    assert "snapshot hydration failed" in bad_hyd_res.error

    dummy_mod_file = tmp_path / "dummy_mod_sample.py"
    dummy_mod_lines = [
        "import types",
        "submod = types.ModuleType('submod')",
        "CONST = 123",
    ]
    dummy_mod_file.write_text(NL.join(dummy_mod_lines) + NL, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("dummy_mod_sample", dummy_mod_file)
    assert spec is not None
    assert spec.loader is not None
    dummy_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dummy_mod)
    api = check_compliance.dump_api(dummy_mod)
    assert api["submod"]["type"] == "namespace"
    assert api["CONST"]["type"] == "other"

    mismatch_snap: dict[str, dict[str, str | list[str]]] = {
        "__version__": {"type": "other"},
        "MissingClass": {"type": "class", "methods": ["foo"]},
        "args": {"type": "namespace"},
        "NonNamespaceSubmod": {"type": "class", "methods": []},
        "CONST": {"type": "function"},
        "SampleClass": {"type": "class", "methods": ["missing_method"]},
    }
    current_mock: dict[str, dict[str, str | list[str]]] = {
        "args": {"type": "class", "methods": []},
        "NonNamespaceSubmod": {"type": "namespace"},
        "CONST": {"type": "other"},
        "SampleClass": {"type": "class", "methods": ["existing_method"]},
    }
    errs = check_compliance.verify_snapshot_compliance(current_mock, mismatch_snap)
    assert len(errs) == 4

    bad_snap_file = tmp_path / "bad_snap.json"
    bad_snap_file.write_text(
        '{"NonExistentSymbol": {"type": "class", "methods": []}}',
        encoding="utf-8",
    )
    assert check_compliance.main(snapshot_path=str(bad_snap_file)) == 1

    custom_src = tmp_path / "custom_defs.py"
    custom_src.write_text(
        NL.join(
            [
                "def Checkpointer():",
                "    pass",
                "class AsyncCheckpointer:",
                "    def __init__(self, handler, timeout_secs: int = 300):",
                "        pass",
                "class PyTreeCheckpointer:",
                '    """Doc without args."""',
                "    def __init__(self, primary_host: int = 0, use_ocdbt: bool = True, *, use_zarr3: bool = False):",
                "        pass",
                "class SaveArgs:",
                '    """Doc for SaveArgs."""',
                "    def __init__(self, aggregate: bool = False):",
                "        pass",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    defs = check_compliance.collect_ast_definitions(
        [str(tmp_path / "does_not_exist.py"), str(custom_src)]
    )
    v009_errs_missing_json = check_compliance.verify_v009_compliance(
        defs,
        release_snapshot_path=str(tmp_path / "missing_v011.json"),
    )
    assert any("Kind mismatch" in e for e in v009_errs_missing_json)
    assert any("Missing docstring on" in e for e in v009_errs_missing_json)
    assert any("Missing parameter" in e for e in v009_errs_missing_json)
    assert any("Missing type annotation" in e for e in v009_errs_missing_json)
    assert any("Missing docstring entry" in e for e in v009_errs_missing_json)
    assert any("Missing catalog symbol in 'orbax_ops.json'" in e for e in v009_errs_missing_json)
    assert any("Missing catalog parameter" in e for e in v009_errs_missing_json)
    assert any("v0.0.11 release snapshot not found" in e for e in v009_errs_missing_json)

    bad_cat_errs = check_compliance.verify_v011_compliance(
        defs,
        release_snapshot_path=str(tmp_path / "missing_v011.json"),
        catalog_domain="nonexistent_catalog_domain",
    )
    assert any("catalog 'nonexistent_catalog_domain' load failed" in e for e in bad_cat_errs)

    bad_v009_json = tmp_path / "bad_v011.json"
    bad_v009_json.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "orbax_checkpoint",
                "version": "0.12.13",
                "categories": {
                    "array": [
                        {
                            "api_path": "orbax.checkpoint.MissingRel",
                            "name": "MissingRel",
                            "kind": "class",
                            "params": [],
                        },
                        {
                            "api_path": "orbax.checkpoint.AsyncCheckpointer",
                            "name": "AsyncCheckpointer",
                            "kind": "class",
                            "params": [
                                {"name": "missing_req_param", "kind": "POSITIONAL_OR_KEYWORD"}
                            ],
                        },
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    v009_errs_rel = check_compliance.verify_v009_compliance(
        defs,
        release_snapshot_path=str(bad_v009_json),
    )
    assert any("Missing v0.12.13 release symbol" in e for e in v009_errs_rel)
    assert any("Missing docstring on v0.12.13 symbol" in e for e in v009_errs_rel)
    assert any("Missing v0.12.13 parameter" in e for e in v009_errs_rel)


def test_check_function_coverage(tmp_path: pathlib.Path) -> None:
    """Test check_function_coverage across overloads, protocol stubs, nested functions, and missing lines.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    missing_cov = tmp_path / "no_cov.json"
    assert check_function_coverage.main([str(missing_cov)]) == 1

    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    sample_py = pkg_dir / "sample_cov.py"
    sample_lines = [
        '"""Sample module for function coverage verification."""',
        "from typing import Protocol, overload",
        "",
        "@overload",
        "def overloaded(x: int) -> int: ...",
        "",
        "def overloaded(x: int) -> int:",
        '    """Execute overloaded implementation."""',
        "    class _LocalBox:",
        "        val = 1",
        "    def _inner() -> int:",
        "        return _LocalBox.val",
        "    return x + _inner()",
        "",
        "class SampleProto(Protocol):",
        "    def proto_method(self) -> int:",
        '        """Protocol stub docstring."""',
        "        ...",
        "",
        "class StaticBox:",
        "    @staticmethod",
        "    def static_fn() -> int:",
        "        return 7",
        "",
        "def undoc_fn() -> int:",
        "    return 42",
    ]
    sample_py.write_text(NL.join(sample_lines) + NL, encoding="utf-8")

    untracked_py = pkg_dir / "untracked.py"
    untracked_py.write_text(
        "def never_in_report() -> int:" + NL + "    return 0" + NL, encoding="utf-8"
    )

    full_cov_json = tmp_path / "full_cov.json"
    full_cov_json.write_text(
        json.dumps(
            {
                "files": {
                    sample_py.as_posix(): {
                        "executed_lines": list(range(1, 40)),
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(full_cov_json), str(sample_py)]) == 0
    assert check_function_coverage.main([str(full_cov_json), str(pkg_dir)]) == 1

    partial_cov_json = tmp_path / "partial_cov.json"
    partial_cov_json.write_text(
        json.dumps(
            {
                "files": {
                    sample_py.as_posix(): {
                        "executed_lines": [1, 2, 7],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert check_function_coverage.main([str(partial_cov_json), str(sample_py)]) == 1


def test_update_badges(tmp_path: pathlib.Path) -> None:
    """Test update_badges color mapping, number formatting, and README badge replacement.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert update_badges.get_color(100.0) == "brightgreen"
    assert update_badges.get_color(95.0) == "green"
    assert update_badges.get_color(85.0) == "yellowgreen"
    assert update_badges.get_color(75.0) == "yellow"
    assert update_badges.get_color(55.0) == "orange"
    assert update_badges.get_color(20.0) == "red"

    assert update_badges.format_badge_number(100.0) == "100"
    assert update_badges.format_badge_number(98.5) == "98.5"

    assert update_badges.update_readme(str(tmp_path / "missing_readme.md")) is False

    readme_1 = tmp_path / "README_1.md"
    readme_lines = [
        "# Title",
        "[![Test Coverage](https://img.shields.io/badge/test_coverage-90%25-green.svg)](#)",
        "[![Doc Coverage](https://img.shields.io/badge/doc_coverage-90%25-green.svg)](#)",
    ]
    readme_1.write_text(NL.join(readme_lines) + NL, encoding="utf-8")
    assert update_badges.main(readme_path=str(readme_1)) == 0
    text_1 = readme_1.read_text(encoding="utf-8")
    assert "api_compliance-100%25-brightgreen.svg" in text_1

    readme_2 = tmp_path / "README_2.md"
    readme_2.write_text(
        "# Title"
        + NL
        + "[![Test Coverage](https://img.shields.io/badge/test_coverage-90%25-green.svg)](#)"
        + NL
        + "[![Doc Coverage](https://img.shields.io/badge/doc_coverage-90%25-green.svg)](#)"
        + NL
        + "[![API Compliance](https://img.shields.io/badge/api_compliance-95%25-green.svg)](#)"
        + NL,
        encoding="utf-8",
    )
    assert (
        update_badges.update_readme(
            readme_path=str(readme_2),
            test_cov=88.4,
            doc_cov=92.0,
            api_compliance=100.0,
        )
        is True
    )
    text_2 = readme_2.read_text(encoding="utf-8")
    assert "test_coverage-88.4%25-yellowgreen.svg" in text_2
    assert "doc_coverage-92%25-green.svg" in text_2
    assert "api_compliance-100%25-brightgreen.svg" in text_2

    readme_no_doc = tmp_path / "README_no_doc.md"
    readme_no_doc.write_text("# Only header" + NL, encoding="utf-8")
    assert update_badges.update_readme(readme_path=str(readme_no_doc)) is True


def test_requirements_and_ci_pins() -> None:
    """Verify dynamic version, externalized requirements, singular CI tag release, and pre-commit pins."""
    import zero_orbax
    from scripts import check_api_parity, check_docstring_coverage, check_no_any

    assert zero_orbax.__version__ == "0.12.13"
    assert zero_orbax.checkpoint.__version__ == zero_orbax.__version__
    assert "__version__" in zero_orbax.__all__

    root_dir = pathlib.Path(__file__).resolve().parent.parent
    pyproject_txt = (root_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "\nversion =" not in pyproject_txt
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in pyproject_txt
    assert "[tool.hatch.version]" in pyproject_txt
    assert 'path = "src/zero_orbax/__init__.py"' in pyproject_txt
    assert "[tool.hatch.metadata.hooks.requirements_txt]" in pyproject_txt
    assert 'dev = ["requirements-test.txt", "requirements-dev.txt"]' in pyproject_txt
    assert 'test = ["requirements-test.txt"]' in pyproject_txt

    req_txt = (root_dir / "requirements.txt").read_text(encoding="utf-8")
    req_dev_txt = (root_dir / "requirements-dev.txt").read_text(encoding="utf-8")
    req_test_txt = (root_dir / "requirements-test.txt").read_text(encoding="utf-8")
    pre_commit_txt = (root_dir / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert 'PATH="$PWD/.venv/bin:' in pre_commit_txt
    assert "check_function_coverage.py" in pre_commit_txt
    assert "griffelib" not in req_txt
    assert "griffecli" not in req_txt
    assert "ml-switcheroo @" not in req_txt
    assert "ml-ecosystem-snapshots" not in req_txt
    assert "pydantic" not in req_txt
    assert "zero-grain" not in req_txt
    assert (
        "ml-switcheroo-types @ https://github.com/SamuelMarks/ml-switcheroo-types/releases/download/v0.0.2/ml_switcheroo_types-0.0.2-py3-none-any.whl"
        in req_txt
    )
    assert (
        "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.12/ml_switcheroo_ir-0.0.12-py3-none-any.whl"
        in req_txt
    )
    assert (
        "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.7/ml_switcheroo_compiler-0.0.7-py3-none-any.whl"
        in req_txt
    )
    assert "-r requirements.txt" in req_test_txt
    assert "-r requirements-test.txt" in req_dev_txt
    assert "typing-extensions" in req_test_txt
    assert (
        "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
        in req_test_txt
    )
    assert (
        "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl"
        in req_test_txt
    )
    assert "hatch-requirements-txt" in req_dev_txt

    declared_pkg_names: list[str] = []
    for raw_req_content in (req_txt, req_test_txt, req_dev_txt):
        for raw_line in raw_req_content.splitlines():
            stripped_line = raw_line.strip()
            if not stripped_line or stripped_line.startswith("#") or stripped_line.startswith("-"):
                continue
            pkg_token = (
                stripped_line.split("@", 1)[0]
                .split(">=", 1)[0]
                .split("==", 1)[0]
                .split("<", 1)[0]
                .strip()
                .lower()
            )
            declared_pkg_names.append(pkg_token)
    assert len(declared_pkg_names) == len(set(declared_pkg_names))

    expected_zero_wheels = (
        "zero-jax @ https://github.com/SamuelMarks/zero-jax/releases/download/v0.12.2/zero_jax-0.12.2-py3-none-any.whl",
        "zero-chex @ https://github.com/SamuelMarks/zero-chex/releases/download/v0.1.92/zero_chex-0.1.92-py3-none-any.whl",
        "zero-optax @ https://github.com/SamuelMarks/zero-optax/releases/download/v0.2.9/zero_optax-0.2.9-py3-none-any.whl",
    )
    for wheel_req in expected_zero_wheels:
        assert wheel_req in req_txt
    assert "git+https://github.com/SamuelMarks/zero-" not in req_txt
    for unused_zero_pkg in (
        "zero-flax",
        "zero-grain",
        "zero-keras",
        "zero-mlx",
        "zero-orbax",
        "zero-pax",
        "zero-pytorch",
        "zero-tensorflow",
    ):
        assert unused_zero_pkg not in req_txt
        assert unused_zero_pkg not in req_dev_txt
        assert unused_zero_pkg not in req_test_txt

    workflow_files = sorted(p.name for p in (root_dir / ".github" / "workflows").glob("*.y*ml"))
    assert workflow_files == ["ci.yml"]
    ci_txt = (root_dir / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    setup_dev_txt = (root_dir / "setup_dev_env.sh").read_text(encoding="utf-8")
    assert "requirements-dev.txt" in ci_txt
    assert "requirements-dev.txt" in setup_dev_txt
    assert "releases/download/" not in setup_dev_txt
    assert "pip install --no-deps" in ci_txt
    assert "pip install --no-deps -e ." in ci_txt
    assert "--verify-runtime-closure" in ci_txt
    assert "--verify-runtime-closure" in pre_commit_txt
    assert "./setup_dev_env.sh --exec" in pre_commit_txt
    assert "pull_request:" in ci_txt
    assert "workflow_dispatch:" in ci_txt
    assert "tags:" in ci_txt
    assert "'v*'" in ci_txt
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_txt
    assert "softprops/action-gh-release" in ci_txt
    assert "*-py3-none-any.whl" in ci_txt
    assert "pip uninstall -y zero-grain zero-flax ml-switcheroo" in setup_dev_txt
    assert check_api_parity.main() == 0
    assert check_docstring_coverage.main(target_dirs=("src/zero_orbax",)) == 0
    assert check_no_any.main(argv=["src/zero_orbax/__init__.py"]) == 0
