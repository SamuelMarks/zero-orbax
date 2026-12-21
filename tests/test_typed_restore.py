"""Strict typing and runtime round-trip tests for template-typed Checkpointer.restore and restore_typed."""

from __future__ import annotations

import pathlib

from ml_switcheroo_ir import Err, Ok
from zero_jax import numpy as jnp

import zero_orbax.checkpoint as ocp
from zero_orbax._algebra import ShapeDTypeRestoreDomainFault, StoragePathDomainFault
from zero_orbax._checkpoint.checkpointer_lib import _validate_restored_against_template


def test_synchronous_checkpointer_typed_overloads_and_jax_array_round_trip(
    tmp_path: pathlib.Path,
) -> None:
    """Verify Checkpointer.restore and PyTreeCheckpointer.restore preserve exact static types and JaxArray leaves.

    Args:
        tmp_path: Temporary filesystem directory provided by pytest.
    """
    pt_cp = ocp.PyTreeCheckpointer()

    arr_dir = tmp_path / "single_jax_arr"
    saved_arr: jnp.ndarray = jnp.array([[1.5, -2.5], [3.0, 4.0]], dtype="float32")
    pt_cp.save(arr_dir, saved_arr)

    arr_template: jnp.ndarray = jnp.zeros((2, 2), dtype="float32")
    restored_arr: jnp.ndarray = pt_cp.restore(arr_dir, item=arr_template)
    assert isinstance(restored_arr, jnp.ndarray)
    assert restored_arr.tolist() == saved_arr.tolist()

    dict_dir = tmp_path / "dict_jax_params"
    saved_params: dict[str, jnp.ndarray] = {
        "w1": jnp.array([[0.25, 0.5], [-0.75, 1.25]], dtype="float32"),
        "b1": jnp.array([0.1, -0.2], dtype="float32"),
    }
    pt_cp.save(dict_dir, saved_params)

    params_template: dict[str, jnp.ndarray] = {
        "w1": jnp.zeros((2, 2), dtype="float32"),
        "b1": jnp.zeros((2,), dtype="float32"),
    }
    restored_params: dict[str, jnp.ndarray] = pt_cp.restore(dict_dir, item=params_template)
    assert isinstance(restored_params["w1"], jnp.ndarray)
    assert isinstance(restored_params["b1"], jnp.ndarray)
    assert restored_params["w1"].tolist() == saved_params["w1"].tolist()
    assert restored_params["b1"].tolist() == saved_params["b1"].tolist()

    # Base synchronous Checkpointer(PyTreeCheckpointHandler()) also returns _ItemT (never Future)
    sync_cp = ocp.Checkpointer(ocp.PyTreeCheckpointHandler())
    sync_restored: dict[str, jnp.ndarray] = sync_cp.restore(dict_dir, item=params_template)
    assert isinstance(sync_restored["w1"], jnp.ndarray)
    assert sync_restored["b1"].tolist() == saved_params["b1"].tolist()

    untyped_restored = sync_cp.restore(dict_dir)
    assert isinstance(untyped_restored, dict)
    pt_cp.close()
    sync_cp.close()


def test_pytree_checkpointer_restore_typed_ok_and_error_branches(
    tmp_path: pathlib.Path,
) -> None:
    """Verify PyTreeCheckpointer.restore_typed returns Ok(_ItemT) on match and typed Err variants on mismatches.

    Args:
        tmp_path: Temporary filesystem directory provided by pytest.
    """
    pt_cp = ocp.PyTreeCheckpointer()

    # 1. Missing directory -> Err(StoragePathDomainFault)
    missing_res = pt_cp.restore_typed(
        tmp_path / "does_not_exist",
        {"w": jnp.zeros((2,), dtype="float32")},
    )
    assert isinstance(missing_res, Err)
    assert isinstance(missing_res.error, StoragePathDomainFault)
    assert missing_res.error.is_missing is True

    # 2. Valid nested dict + list/tuple + scalar + JaxArray round-trip -> Ok(_ItemT)
    nested_dir = tmp_path / "nested_ckpt"
    saved_nested = {
        "weights": [jnp.array([1.0, 2.0], dtype="float32"), jnp.array([3.0], dtype="float32")],
        "step": 7,
    }
    pt_cp.save(nested_dir, saved_nested)

    valid_template = {
        "weights": [jnp.zeros((2,), dtype="float32"), jnp.zeros((1,), dtype="float32")],
        "step": 0,
    }
    ok_res = pt_cp.restore_typed(nested_dir, valid_template)
    assert isinstance(ok_res, Ok)
    assert isinstance(ok_res.value["weights"], list)
    assert ok_res.value["step"] == 7

    # 3. Mapping key mismatch -> Err(ShapeDTypeRestoreDomainFault)
    bad_keys_res = pt_cp.restore_typed(
        nested_dir,
        {"wrong_key": jnp.zeros((2,), dtype="float32")},
    )
    assert isinstance(bad_keys_res, Err)
    assert isinstance(bad_keys_res.error, ShapeDTypeRestoreDomainFault)

    # 4. Sequence length / container type mismatch -> Err(ShapeDTypeRestoreDomainFault)
    bad_seq_res = pt_cp.restore_typed(
        nested_dir,
        {"weights": [jnp.zeros((2,), dtype="float32")], "step": 0},
    )
    assert isinstance(bad_seq_res, Err)
    assert isinstance(bad_seq_res.error, ShapeDTypeRestoreDomainFault)

    # 5. Array shape mismatch inside sequence -> Err(ShapeDTypeRestoreDomainFault)
    bad_shape_res = pt_cp.restore_typed(
        nested_dir,
        {
            "weights": [jnp.zeros((5,), dtype="float32"), jnp.zeros((1,), dtype="float32")],
            "step": 0,
        },
    )
    assert isinstance(bad_shape_res, Err)
    assert isinstance(bad_shape_res.error, ShapeDTypeRestoreDomainFault)
    assert bad_shape_res.error.expected_shape == (5,)
    assert bad_shape_res.error.actual_shape == (2,)

    # 6. Non-array leaf restored against jnp.ndarray template & scalar leaf type mismatch
    non_arr_res = _validate_restored_against_template(42, jnp.zeros((2,), dtype="float32"))
    assert isinstance(non_arr_res, Err)

    scalar_mismatch_res = pt_cp.restore_typed(
        nested_dir,
        {
            "weights": [jnp.zeros((2,), dtype="float32"), jnp.zeros((1,), dtype="float32")],
            "step": "not_an_int",
        },
    )
    assert isinstance(scalar_mismatch_res, Err)
    assert isinstance(scalar_mismatch_res.error, ShapeDTypeRestoreDomainFault)
    pt_cp.close()
