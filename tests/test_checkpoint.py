"""Comprehensive unit tests for zero_orbax.checkpoint classes, managers, and transforms."""

from __future__ import annotations

import pathlib
from collections.abc import Iterator, Sequence

import pytest

from zero_orbax.checkpoint import (
    AbstractCheckpointer,
    AbstractCheckpointManager,
    AsyncCheckpointer,
    AsyncCheckpointHandler,
    Checkpointer,
    CheckpointHandler,
    CheckpointManager,
    CheckpointManagerOptions,
    Future,
    PyTreeCheckpointer,
    PyTreeCheckpointHandler,
    RestoreArgs,
    StandardCheckpointer,
    Transform,
    apply_transformations,
    args,
    merge_trees,
)
from zero_orbax.core import MsgpackEngine
from zero_orbax.types import CheckpointStateDict, PyTree


class _StubGrainIterator:
    """Strongly typed structural ``GrainIteratorProtocol`` test double over a sequence of records."""

    def __init__(self, records: Sequence[PyTree]) -> None:
        """Initialize the iterator over ``records`` starting at index ``0``.

        Args:
            records: Ordered sequence of dataset records to yield.
        """
        self._records: list[PyTree] = list(records)
        self._index: int = 0

    def __iter__(self) -> Iterator[PyTree]:
        """Return ``self`` as a standard Python iterator.

        Returns:
            Iterator[PyTree]: Iterator instance.
        """
        return self

    def __next__(self) -> PyTree:
        """Return the next record and advance the internal cursor.

        Returns:
            PyTree: Next dataset record.

        Raises:
            StopIteration: When all records have been consumed.
        """
        if self._index >= len(self._records):
            raise StopIteration
        item = self._records[self._index]
        self._index += 1
        return item

    def get_state(self) -> CheckpointStateDict:
        """Return a serializable ``CheckpointStateDict`` capturing the current record index.

        Returns:
            CheckpointStateDict: Iterator checkpoint state dictionary.
        """
        return {
            "version": 1,
            "last_seen_indices": {"0": self._index},
            "last_worker_index": 0,
            "worker_count": 0,
            "sampler": "SequentialSampler",
            "data_source": "InMemoryDataSource",
        }

    def set_state(self, state: CheckpointStateDict) -> None:
        """Restore the internal cursor from a saved ``CheckpointStateDict``.

        Args:
            state: Previously saved checkpoint state dictionary.
        """
        indices = state.get("last_seen_indices", {})
        self._index = int(indices.get("0", 0))


class PyGrainCheckpointHandler:
    """External structural Grain handler class matching ``args._CATALOG`` name resolution."""


def test_abstract_checkpointer() -> None:
    """Test AbstractCheckpointer raises NotImplementedError for save and restore."""
    cp = AbstractCheckpointer()
    with pytest.raises(NotImplementedError):
        cp.save("/tmp")
    with pytest.raises(NotImplementedError):
        cp.restore("/tmp")


def test_checkpointer_and_handlers(tmp_path: pathlib.Path) -> None:
    """Test Checkpointer, AsyncCheckpointer, StandardCheckpointer, and PyTreeCheckpointer.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    handler = CheckpointHandler()
    cp = Checkpointer(handler)
    assert cp.save(tmp_path / "sync", {"a": 1}) is None
    assert cp.restore(tmp_path / "sync") == {"a": 1}

    acp = AsyncCheckpointer(AsyncCheckpointHandler())
    fut = acp.save(tmp_path / "async", {"a": 1})
    assert isinstance(fut, Future)
    assert fut.result() is None
    with pytest.raises(ValueError, match="non-negative"):
        fut.result(timeout=-1.0)
    rfut = acp.restore(tmp_path / "async")
    assert isinstance(rfut, Future)
    assert rfut.result() == {"a": 1}

    scp = StandardCheckpointer()
    sfut = scp.save(tmp_path / "std", {"a": 1})
    assert isinstance(sfut, Future)
    assert scp.restore(tmp_path / "std") == {"a": 1}

    pcp = PyTreeCheckpointer()
    assert pcp.save(tmp_path / "pt", {"a": 1}) is None
    assert pcp.restore(tmp_path / "pt") == {"a": 1}


def test_pytree_checkpoint_handler(tmp_path: pathlib.Path) -> None:
    """Test PyTreeCheckpointHandler with transforms and PyTreeRestore args.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    handler = PyTreeCheckpointHandler()
    handler.save(tmp_path, {"a": 1, "b": 2})
    assert handler.restore(tmp_path) == {"a": 1, "b": 2}

    def _mul10(x: PyTree) -> PyTree:
        """Multiply integer leaf by 10.

        Args:
            x: Input leaf.

        Returns:
            PyTree: Multiplied value.
        """
        return x * 10 if isinstance(x, int) else x

    def _add5(x: PyTree) -> PyTree:
        """Add 5 to integer leaf.

        Args:
            x: Input leaf.

        Returns:
            PyTree: Incremented value.
        """
        return x + 5 if isinstance(x, int) else x

    transforms: PyTree = {"a": Transform(value_fn=_mul10)}
    res = handler.restore(tmp_path, item={"a": 0, "b": 0}, transforms=transforms)
    assert res == {"a": 10, "b": 2}

    restore_arg = args.PyTreeRestore(
        item={"a": 0, "b": 0},
        transforms={"b": Transform(value_fn=_add5)},
    )
    res2 = handler.restore(tmp_path, item=restore_arg)
    assert res2 == {"a": 1, "b": 7}


def test_abstract_checkpoint_manager() -> None:
    """Test AbstractCheckpointManager raises NotImplementedError for core abstract methods."""
    mgr = AbstractCheckpointManager()
    with pytest.raises(NotImplementedError):
        mgr.save(1, {})
    with pytest.raises(NotImplementedError):
        mgr.restore(1)
    with pytest.raises(NotImplementedError):
        mgr.latest_step()
    with pytest.raises(NotImplementedError):
        mgr.all_steps()


def test_checkpoint_manager_and_empty_dict_roundtrip(tmp_path: pathlib.Path) -> None:
    """Test CheckpointManager intervals, max_to_keep, empty dict round-trip, and errors.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert MsgpackEngine().unpackb(MsgpackEngine().packb({})) == {}

    opts = CheckpointManagerOptions(save_interval_steps=2, max_to_keep=2)
    mgr = CheckpointManager(tmp_path, Checkpointer(CheckpointHandler()), options=opts)

    assert mgr.latest_step() is None
    assert mgr.all_steps() == []

    # Step 1 skipped because save_interval_steps=2
    assert not mgr.save(1, {"a": 1})
    # Force save empty dict at step 1
    assert mgr.save(1, {}, force=True)
    assert mgr.restore(1) == {}

    assert mgr.save(2, {"a": 2})
    assert mgr.save(4, {"a": 4})
    assert mgr.all_steps() == [2, 4]
    assert mgr.latest_step() == 4
    assert mgr.restore() == {"a": 4}
    assert mgr.restore(2) == {"a": 2}

    with pytest.raises(ValueError):
        mgr.restore(1)

    mgr2 = CheckpointManager(tmp_path)
    assert mgr2.save(1, args=args.StandardSave({"x": 10}))
    assert mgr2.restore(1) == {"x": 10}
    assert mgr2.restore(1, items={"x": 0}) == {"x": 10}

    mgr2.save(2, None)
    assert mgr2.restore(2, items={"fallback": 99}) == {"fallback": 99}

    ro_opts = CheckpointManagerOptions(read_only=True)
    ro_mgr = CheckpointManager(tmp_path, options=ro_opts)
    with pytest.raises(ValueError, match="read_only"):
        ro_mgr.save(1, {"a": 1})


def test_checkpoint_manager_options_errors() -> None:
    """Test validation errors on CheckpointManagerOptions."""
    with pytest.raises(ValueError, match="best_mode"):
        CheckpointManagerOptions(best_mode="invalid")
    with pytest.raises(ValueError, match="max_to_keep"):
        CheckpointManagerOptions(max_to_keep=-1)
    with pytest.raises(ValueError, match="save_interval_steps"):
        CheckpointManagerOptions(save_interval_steps=0)
    with pytest.raises(ValueError, match="todelete"):
        CheckpointManagerOptions(todelete_subdir="a", todelete_full_path="b")

    opts = CheckpointManagerOptions(save_on_steps=[1, 5])
    mgr = CheckpointManager("/tmp/steps_test", options=opts)
    assert mgr.should_save(5) is True


def test_args() -> None:
    """Test args wrappers and registration lookup helpers."""
    c = args.Composite(a=args.StandardSave({"x": 1}), b=args.JsonSave({"y": 2}))
    assert isinstance(c["a"], args.StandardSave)
    assert c["a"].item == {"x": 1}
    assert list(c.keys()) == ["a", "b"]
    assert len(c.values()) == 2
    assert len(c.items()) == 2

    s_restore = args.StandardRestore({"x": 0})
    assert s_restore.item == {"x": 0}

    p_save = args.PyTreeSave({"x": 1})
    assert p_save.item == {"x": 1}

    class DummyHandler(CheckpointHandler):
        """Dummy handler for registration testing."""

    @args.register_with_handler(DummyHandler, for_save=True, for_restore=True)
    class DummyArgs(args.CheckpointArgs):
        """Dummy args for registration testing."""

    assert args.get_registered_handler_cls(DummyArgs) is DummyHandler
    assert args.get_registered_handler_cls(DummyArgs()) is DummyHandler
    assert args.get_registered_args_cls(DummyHandler) is DummyArgs
    assert args.get_registered_args_cls(DummyHandler(), for_save=False) is DummyArgs
    assert args.has_registered_args(DummyHandler)
    assert args.has_registered_args(DummyArgs)


def test_merge_trees() -> None:
    """Test merge_trees across empty, nested, and invalid inputs."""
    assert merge_trees() == {}
    t1: dict[str, PyTree] = {"a": 1, "b": {"x": 10}}
    t2: dict[str, PyTree] = {"b": {"y": 20}, "c": 3}
    assert merge_trees(t1, t2) == {"a": 1, "b": {"x": 10, "y": 20}, "c": 3}

    with pytest.raises(TypeError):
        merge_trees(t1, [1, 2])


def test_apply_transformations() -> None:
    """Test apply_transformations across value_fn, multi_value_fn, regex, and path lookups."""
    assert apply_transformations({"a": 1}, {}, [1, 2]) == [1, 2]

    def _add1(x: PyTree) -> PyTree:
        """Add 1 to integer leaf.

        Args:
            x: Input leaf.

        Returns:
            PyTree: Incremented leaf.
        """
        return x + 1 if isinstance(x, int) else x

    def _sum_ab(tree: PyTree) -> PyTree:
        """Sum 'a' and 'b/c' from tree.

        Args:
            tree: Full original PyTree.

        Returns:
            PyTree: Computed sum.
        """
        if isinstance(tree, dict):
            a_val = tree.get("a")
            b_val = tree.get("b")
            if isinstance(a_val, int) and isinstance(b_val, dict):
                c_val = b_val.get("c")
                if isinstance(c_val, int):
                    return a_val + c_val
        return 0

    assert _sum_ab("not_a_dict") == 0
    assert _sum_ab({"a": "bad", "b": {}}) == 0
    assert _sum_ab({"a": 1, "b": {"c": "bad"}}) == 0

    orig: PyTree = {"a": 1, "b": {"c": 2}, "d": 4, "layer_0": 99}
    trans: PyTree = {
        "a_new": Transform(original_key="a", value_fn=_add1),
        "b": {"c_new": Transform(original_key="b/c")},
        "combined": Transform(
            multi_value_fn=_sum_ab,
            multi_value_fn_input_args={"a": RestoreArgs(restore_type=int)},
        ),
        "literal": 99,
        "missing_orig": Transform(original_key="nonexistent/path", use_fallback=True),
        "missing_sub": Transform(original_key=("a", "deep", "missing")),
        "regex_match": Transform(original_key=r"layer_\d+"),
        "regex_nested": Transform(original_key=("b", r"c.*")),
        "nested_untransformed": {},
    }
    new_tree: PyTree = {
        "a_new": None,
        "b": {"c_new": None},
        "combined": None,
        "d": None,
        "literal": None,
        "missing_orig": None,
        "missing_sub": None,
        "regex_match": None,
        "regex_nested": None,
        "nested_untransformed": {"sub": 123},
        "fallback_default": 55,
    }
    res = apply_transformations(orig, trans, new_tree, default_to_original=True)
    assert res == {
        "a_new": 2,
        "b": {"c_new": 2},
        "combined": 3,
        "d": 4,
        "literal": 99,
        "missing_orig": None,
        "missing_sub": None,
        "regex_match": 99,
        "regex_nested": 2,
        "nested_untransformed": {"sub": 123},
        "fallback_default": 55,
    }

    res_no_default = apply_transformations(orig, {}, {"d": 0}, default_to_original=False)
    assert res_no_default == {"d": 0}

    res_nested_non_dict = apply_transformations(
        {"a": {"x": 1}},
        {"a": {"x": Transform()}},
        {"a": 123},
    )
    assert res_nested_non_dict == {"a": 123}


def test_apply_transformations_tuple_path_and_restore_args() -> None:
    """Test apply_transformations with sequence path and RestoreArgs."""
    orig: PyTree = {"a": 1, "b": 2}
    trans: PyTree = {"a": Transform(original_key=("b", "c"))}
    res = apply_transformations(orig, trans, {"a": None})
    assert res == {"a": 1}
    assert RestoreArgs(restore_type=int).restore_type is int


def test_flax_state_and_frozendict_checkpointing(tmp_path: pathlib.Path) -> None:
    """Test saving and restoring FlaxStateProtocol, FlaxVariableProtocol, and FrozenDictProtocol.

    Args:
        tmp_path: Temporary pytest directory.
    """
    import zero_chex.trees as chex
    from zero_jax import numpy as jnp

    from tests._flax_doubles import BatchStat, Cache, Param, StubFrozenDict, StubState
    from zero_orbax._checkpoint.transform_lib import (
        _RestoredFrozenDict,
        _RestoredState,
        _RestoredVariable,
    )
    from zero_orbax.checkpoint import (
        ArrayRestoreArgs,
        BasePyTreeCheckpointHandler,
        PyTreeCheckpointer,
        PyTreeCheckpointHandler,
        StandardCheckpointer,
        args,
    )
    from zero_orbax.core import SerializedArray
    from zero_orbax.types import (
        ArrayProtocol,
        DType,
        FlaxStateProtocol,
        FlaxVariableProtocol,
        FrozenDictProtocol,
        array_to_nested_list,
    )

    state = StubState(
        {
            "kernel": Param(jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32), tag="w"),
            "sub": StubState(
                {
                    "running_mean": BatchStat(jnp.array([0.5, -0.5], dtype=jnp.float32)),
                    "scalar_val": 7,
                }
            ),
        }
    )

    pt_cp = PyTreeCheckpointer()
    ckpt_dir = tmp_path / "flax_state_pt"
    pt_cp.save(ckpt_dir, state)

    restored_no_tmpl = pt_cp.restore(ckpt_dir)
    assert isinstance(restored_no_tmpl, _RestoredState)
    assert isinstance(restored_no_tmpl, FlaxStateProtocol)
    assert len(restored_no_tmpl) == 2
    assert list(restored_no_tmpl) == ["kernel", "sub"]
    assert set(restored_no_tmpl.keys()) == {"kernel", "sub"}
    assert len(list(restored_no_tmpl.values())) == 2
    assert "_RestoredState" in repr(restored_no_tmpl)
    assert restored_no_tmpl == state
    assert restored_no_tmpl != "not_a_state"
    kernel_restored = restored_no_tmpl["kernel"]
    assert isinstance(kernel_restored, _RestoredVariable)
    assert isinstance(kernel_restored, FlaxVariableProtocol)
    assert kernel_restored.var_type == "Param"
    assert kernel_restored.metadata.get("tag") == "w"
    assert kernel_restored.copy() == kernel_restored
    assert kernel_restored.replace(tag="w2").metadata.get("tag") == "w2"
    assert kernel_restored.replace(value=99).value == 99
    assert kernel_restored == state["kernel"]
    assert kernel_restored != "not_a_var"
    assert kernel_restored != _RestoredVariable(99, var_type="Param", metadata={"tag": "w"})
    assert "_RestoredVariable" in repr(kernel_restored)
    sub_restored = restored_no_tmpl["sub"]
    assert isinstance(sub_restored, _RestoredState)
    running_mean_restored = sub_restored["running_mean"]
    assert isinstance(running_mean_restored, _RestoredVariable)
    assert running_mean_restored.var_type == "BatchStat"
    chex.assert_trees_all_close(restored_no_tmpl.flat_state(), state.flat_state())

    # Verify re-saving _RestoredState / _RestoredVariable preserves var_type tags and nested update
    resave_dir = tmp_path / "flax_resave_pt"
    pt_cp.save(resave_dir, restored_no_tmpl)
    restored_again = pt_cp.restore(resave_dir)
    assert isinstance(restored_again, _RestoredState)
    assert restored_again == restored_no_tmpl
    empty_restored_state = _RestoredState()
    assert len(empty_restored_state) == 0
    restored_again.update({"sub": {"scalar_val": 11}})
    assert isinstance(restored_again["sub"], _RestoredState)
    assert restored_again["sub"]["scalar_val"] == 11

    target_state = StubState(
        {
            "kernel": Param(jnp.zeros((2, 2), dtype=jnp.float32)),
            "sub": StubState(
                {
                    "running_mean": BatchStat(jnp.zeros((2,), dtype=jnp.float32)),
                    "scalar_val": 0,
                }
            ),
        }
    )
    std_cp = StandardCheckpointer()
    std_dir = tmp_path / "flax_state_std"
    std_cp.save(std_dir, args.StandardSave(state))
    restored_with_tmpl = std_cp.restore(std_dir, item=target_state)
    assert isinstance(restored_with_tmpl, StubState)
    chex.assert_trees_all_close(restored_with_tmpl, state)
    chex.assert_trees_all_close(target_state, state)

    restore_args_tree: PyTree = {
        "kernel": ArrayRestoreArgs(shape=(2, 2), dtype="float64", strict=True),
        "sub": {
            "running_mean": ArrayRestoreArgs(global_shape=(2,), strict=True),
            "scalar_val": None,
        },
    }
    handler = PyTreeCheckpointHandler()
    restored_coerced = handler.restore(std_dir, item=target_state, restore_args=restore_args_tree)
    assert isinstance(restored_coerced, StubState)
    assert isinstance(
        handler.restore(std_dir, restore_args=restore_args_tree),
        _RestoredState,
    )
    assert handler.structure(std_dir) is not None
    assert handler.structure(None) is None

    fd = StubFrozenDict(
        {
            "weights": jnp.array([10.0, 20.0], dtype=jnp.float32),
            "nested": StubFrozenDict({"bias": jnp.array([1.0], dtype=jnp.float32)}),
            "var_leaf": Cache(jnp.array([2.0], dtype=jnp.float32)),
        }
    )
    fd_dir = tmp_path / "frozendict_ckpt"
    pt_cp.save(fd_dir, fd)
    restored_fd = pt_cp.restore(fd_dir)
    assert isinstance(restored_fd, _RestoredFrozenDict)
    assert isinstance(restored_fd, FrozenDictProtocol)
    assert len(restored_fd) == 3
    assert set(restored_fd) == {"weights", "nested", "var_leaf"}
    assert "_RestoredFrozenDict" in repr(restored_fd)
    assert restored_fd == fd
    assert restored_fd != "not_a_frozendict"
    assert len(_RestoredFrozenDict()) == 0
    assert isinstance(
        handler.restore(fd_dir, restore_args={"weights": ArrayRestoreArgs(dtype="float32")}),
        _RestoredFrozenDict,
    )
    assert isinstance(restored_fd["nested"], _RestoredFrozenDict)
    chex.assert_trees_all_close(restored_fd.unfreeze(), fd.unfreeze())

    tmpl_fd = StubFrozenDict(
        {
            "weights": jnp.zeros((2,), dtype=jnp.float32),
            "nested": StubFrozenDict({"bias": jnp.zeros((1,), dtype=jnp.float32)}),
            "var_leaf": Cache(jnp.zeros((1,), dtype=jnp.float32)),
        }
    )
    restored_fd_tmpl = pt_cp.restore(fd_dir, item=tmpl_fd)
    assert isinstance(restored_fd_tmpl, StubFrozenDict)
    chex.assert_trees_all_close(restored_fd_tmpl.unfreeze(), fd.unfreeze())

    base_h = BasePyTreeCheckpointHandler()
    base_dir = tmp_path / "base_pytree"
    base_h.save(base_dir, state)
    assert isinstance(base_h.restore(base_dir), _RestoredState)
    assert base_h.restore(None, item=state) is state
    assert isinstance(base_h.structure(base_dir), _RestoredState)
    assert base_h.structure(None) is None

    unpacked_state_to_state = base_h._unpack_pytree(
        _RestoredState({"kernel": [1.0, 2.0]}),
        StubState({"kernel": [0.0, 0.0]}),
    )
    assert isinstance(unpacked_state_to_state, StubState)
    unpacked_state_to_dict = base_h._unpack_pytree(
        _RestoredState({"kernel": [1.0, 2.0]}),
        {"kernel": [0.0, 0.0]},
    )
    assert isinstance(unpacked_state_to_dict, _RestoredState)

    unpacked_plain_to_state = base_h._unpack_pytree(
        {"kernel": [1.0, 2.0]}, StubState({"kernel": [0.0, 0.0]})
    )
    assert isinstance(unpacked_plain_to_state, StubState)
    unpacked_plain_to_fd = base_h._unpack_pytree(
        {"a": {"b": 1}},
        StubFrozenDict({"a": StubFrozenDict({"b": 0})}),
    )
    assert isinstance(unpacked_plain_to_fd, StubFrozenDict)

    sa = SerializedArray([1.0, 2.0], shape=(2,), dtype="float32")
    packed_sa = base_h._pack_pytree(sa)
    assert isinstance(base_h._unpack_pytree(packed_sa, None), SerializedArray)
    assert isinstance(base_h._unpack_pytree(sa, sa), SerializedArray)
    assert isinstance(base_h._unpack_pytree(sa, None), jnp.ndarray)
    assert isinstance(
        base_h._pack_pytree(Param(sa)),
        dict,
    )
    unpacked_var_from_sa = base_h._unpack_pytree(
        {"__zero_flax_variable__": True, "var_type": "Param", "value": sa, "metadata": {"k": 1}},
        None,
    )
    assert isinstance(unpacked_var_from_sa, _RestoredVariable)
    assert unpacked_var_from_sa.var_type == "Param"
    unpacked_var_non_dict_meta = base_h._unpack_pytree(
        {"__zero_flax_variable__": True, "var_type": "Param", "value": 1.0, "metadata": None},
        None,
    )
    assert isinstance(unpacked_var_non_dict_meta, _RestoredVariable)
    assert unpacked_var_non_dict_meta.var_type == "Param"

    non_strict_args: PyTree = {
        "kernel": ArrayRestoreArgs(shape=(2, 2), dtype="float32", strict=False),
        "sub": {
            "running_mean": ArrayRestoreArgs(strict=False),
            "scalar_val": None,
        },
    }
    assert isinstance(
        handler.restore(std_dir, item=target_state, restore_args=non_strict_args),
        StubState,
    )

    from zero_chex.types import ZeroArray

    zero_arr = ZeroArray([1.0, 2.0], shape=(2,), dtype=DType("float32"))
    assert array_to_nested_list(zero_arr) == [1.0, 2.0]

    class _BareArray:
        """Minimal ArrayProtocol without tolist or to_list."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return shape.

            Returns:
                tuple[int, ...]: Shape tuple.
            """
            return (0,)

        @property
        def dtype(self) -> str:
            """Return dtype.

            Returns:
                str: Dtype name.
            """
            return "float32"

    bare = _BareArray()
    assert isinstance(bare, ArrayProtocol)
    assert array_to_nested_list(bare) == []


def test_optax_and_grain_composite_checkpointing(tmp_path: pathlib.Path) -> None:
    """Test saving and restoring zero_optax OptState and GrainIteratorProtocol with CheckpointManager.

    Args:
        tmp_path: Temporary pytest directory.
    """
    import zero_chex.trees as chex
    import zero_optax as optax
    from zero_jax import numpy as jnp

    from tests._flax_doubles import OptState, OptVariable, Param, RngCount, RngKey, StubState
    from zero_orbax._checkpoint.transform_lib import _RestoredState, _RestoredVariable
    from zero_orbax.checkpoint import (
        BasePyTreeCheckpointHandler,
        CheckpointManager,
        PyTreeCheckpointer,
        args,
    )
    from zero_orbax.checkpoint import PyGrainCheckpointHandler as OrbaxPyGrainCheckpointHandler

    params = {"w": jnp.array([1.0, -2.0], dtype=jnp.float32)}
    tx = optax.adamw(1e-3)
    opt_state = tx.init(params)
    _, updated_opt_state = tx.update(
        {"w": jnp.array([0.25, -0.25], dtype=jnp.float32)}, opt_state, params
    )

    pt_cp = PyTreeCheckpointer()
    opt_dir = tmp_path / "opt_ckpt"
    pt_cp.save(opt_dir, updated_opt_state)

    restored_opt_typeless = pt_cp.restore(opt_dir)
    assert isinstance(restored_opt_typeless, optax.AdamwState)
    chex.assert_trees_all_close(
        restored_opt_typeless.adam_state.mu,
        updated_opt_state.adam_state.mu,
    )

    fresh_opt_state = tx.init(params)
    restored_opt = pt_cp.restore(opt_dir, item=fresh_opt_state)
    assert isinstance(restored_opt, optax.AdamwState)
    chex.assert_trees_all_close(restored_opt.adam_state.mu, updated_opt_state.adam_state.mu)
    chex.assert_trees_all_close(restored_opt.adam_state.nu, updated_opt_state.adam_state.nu)

    base_h = BasePyTreeCheckpointHandler()
    unpacked_plain_opt = base_h._unpack_pytree(
        {"count": 5},
        updated_opt_state.scale_state,
    )
    assert type(unpacked_plain_opt) is type(updated_opt_state.scale_state)
    unpacked_unknown_opt = base_h._unpack_pytree(
        {
            "__optax_state_cls__": "UnknownCustomState",
            "fields": ["x"],
            "values": {"x": 42},
        },
        None,
    )
    assert unpacked_unknown_opt == {"x": 42}
    unpacked_non_str_cls = base_h._unpack_pytree(
        {
            "__zero_optax_opt_state__": True,
            "state_type": 123,
            "fields": "not_list",
            "values": "not_dict",
        },
        None,
    )
    assert unpacked_non_str_cls == {}

    def _call_init(fn: optax.TransformInitFn[PyTree] | None) -> PyTree:
        """Invoke an optax ``init`` callable after asserting it is non-None.

        Args:
            fn: Optional ``TransformInitFn`` from a gradient transformation.

        Returns:
            PyTree: Initialized optimizer state.
        """
        assert fn is not None
        return fn(params)

    ih_factory = optax.inject_hyperparams(optax.adam)
    assert ih_factory is not None
    for st in (
        _call_init(optax.adam(1e-3).init),
        _call_init(optax.lion(1e-3).init),
        _call_init(optax.masked(optax.adam(1e-3), {"w": False}).init),
        _call_init(optax.MultiSteps(optax.adam(1e-3), every_k_schedule=2).init),
        _call_init(ih_factory(1e-3).init),
        _call_init(optax.add_decayed_weights(1e-2).init),
    ):
        sub_dir = tmp_path / f"opt_{type(st).__name__}"
        pt_cp.save(sub_dir, st)
        restored_st = pt_cp.restore(sub_dir)
        assert type(restored_st) is type(st)
        restored_st_tmpl = pt_cp.restore(sub_dir, item=st)
        assert type(restored_st_tmpl) is type(st)

    raw_rng_key = jnp.array([0, 7], dtype=jnp.int32)
    assert isinstance(raw_rng_key, jnp.ndarray)
    rng_state = StubState(
        {
            "cnt": RngCount(3),
            "key": RngKey(raw_rng_key),
            "opt_var": OptVariable(jnp.array([1.0], dtype=jnp.float32)),
            "opt_st": OptState(jnp.array([2.0], dtype=jnp.float32)),
        }
    )
    rng_dir = tmp_path / "rng_vars_ckpt"
    pt_cp.save(rng_dir, rng_state)
    restored_rng = pt_cp.restore(rng_dir)
    assert isinstance(restored_rng, _RestoredState)
    assert isinstance(restored_rng["cnt"], _RestoredVariable)
    assert restored_rng["cnt"].var_type == "RngCount"
    assert isinstance(restored_rng["key"], _RestoredVariable)
    assert restored_rng["key"].var_type == "RngKey"
    assert isinstance(restored_rng["opt_var"], _RestoredVariable)
    assert restored_rng["opt_var"].var_type == "OptVariable"
    assert isinstance(restored_rng["opt_st"], _RestoredVariable)
    assert restored_rng["opt_st"].var_type == "OptState"
    bad_cnt = base_h._unpack_pytree(
        {
            "__zero_flax_variable__": True,
            "var_type": "RngCount",
            "value": "bad",
            "metadata": {},
        },
        None,
    )
    assert isinstance(bad_cnt, _RestoredVariable) and bad_cnt.var_type == "RngCount"
    coerced_rk = base_h._unpack_pytree(
        {"__zero_flax_variable__": True, "var_type": "RngKey", "value": 5, "metadata": {}},
        None,
    )
    assert isinstance(coerced_rk, _RestoredVariable) and coerced_rk.var_type == "RngKey"

    assert args.has_registered_args(PyGrainCheckpointHandler)
    assert (
        args.get_registered_args_cls(PyGrainCheckpointHandler, for_save=True)
        is args.PyGrainCheckpointSave
    )
    assert (
        args.get_registered_args_cls(PyGrainCheckpointHandler, for_save=False)
        is args.PyGrainCheckpointRestore
    )

    data_iter = _StubGrainIterator(list(range(10)))
    assert next(data_iter) == 0
    assert next(data_iter) == 1

    model_state = StubState({"w": Param(jnp.array([2.0, 4.0], dtype=jnp.float32))})
    comp_dir = tmp_path / "composite_mgr"
    mgr = CheckpointManager(comp_dir)
    assert mgr.save(
        1,
        args=args.Composite(
            model=args.StandardSave(model_state),
            opt=args.PyTreeSave(updated_opt_state),
            data=args.PyGrainCheckpointSave(data_iter),
        ),
    )
    assert next(data_iter) == 2
    assert next(data_iter) == 3

    target_model = StubState({"w": Param(jnp.zeros((2,), dtype=jnp.float32))})
    target_opt = tx.init(params)
    restored_comp = mgr.restore(
        1,
        items={
            "model": target_model,
            "opt": target_opt,
            "data": data_iter,
        },
    )
    assert isinstance(restored_comp, dict)
    assert isinstance(restored_comp["model"], StubState)
    chex.assert_trees_all_close(restored_comp["model"], model_state)
    assert type(restored_comp["opt"]) is type(updated_opt_state)
    assert next(data_iter) == 2

    restored_comp_no_items = mgr.restore(1)
    assert isinstance(restored_comp_no_items, dict)
    assert isinstance(restored_comp_no_items["data"], dict)

    gh = OrbaxPyGrainCheckpointHandler()
    gh.save(None, data_iter)
    gh.save(tmp_path / "grain_ignored", {"not_iter": 1})
    assert gh.restore(None, data_iter) is data_iter
    assert gh.restore(tmp_path / "grain_missing", data_iter) is data_iter
    gh_dir = tmp_path / "grain_explicit"
    gh.save(gh_dir, args.PyGrainCheckpointSave(data_iter))
    assert isinstance(gh.restore(gh_dir, args.PyGrainCheckpointRestore(None)), dict)
    assert gh.restore(gh_dir, args.PyGrainCheckpointRestore(data_iter)) is data_iter

    in_mem_mgr = CheckpointManager(None)
    assert in_mem_mgr.save(99, {"fallback": 1}) is True
    assert in_mem_mgr.restore(99) == {"fallback": 1}
    assert in_mem_mgr.item_metadata(99) == {"fallback": 1}


def test_full_six_repo_ecosystem_roundtrip(tmp_path: pathlib.Path) -> None:
    """Test comprehensive ecosystem round-trip checkpointing across jax, chex, optax, protocols, and orbax.

    Args:
        tmp_path: Temporary pytest directory.
    """
    import pytest
    import zero_chex
    import zero_jax
    import zero_optax as optax
    from zero_jax import numpy as jnp
    from zero_jax.sharding import Mesh, NamedSharding
    from zero_jax.sharding import PartitionSpec as JaxPSpec

    from tests._flax_doubles import (
        Param,
        StubBatchNorm,
        StubLinear,
        StubModule,
        StubState,
        split_stub_module,
    )
    from zero_orbax._checkpoint.transform_lib import _RestoredState, _RestoredVariable
    from zero_orbax.checkpoint import (
        ArrayRestoreArgs,
        BasePyTreeCheckpointHandler,
        CheckpointManager,
        PyTreeCheckpointer,
        PyTreeCheckpointHandler,
        SaveArgs,
        StandardCheckpointer,
        args,
    )

    class SixRepoBlock(StubModule):
        """Composite protocol-conforming model combining Linear, BatchNorm, Attention, and LoRA blocks."""

        def __init__(self, seed: int) -> None:
            """Initialize the SixRepoBlock module.

            Args:
                seed: Deterministic integer seed for child layer initialization.
            """
            super().__init__()
            self.linear: StubLinear = StubLinear(4, 4, seed=seed)
            self.register_child("linear", self.linear)
            self.bn: StubBatchNorm = StubBatchNorm(4, seed=seed + 1)
            self.register_child("bn", self.bn)
            self.mha: StubLinear = StubLinear(4, 4, seed=seed + 2)
            self.register_child("mha", self.mha)
            self.lora: StubLinear = StubLinear(4, 4, seed=seed + 3)
            self.register_child("lora", self.lora)
            self._children["static_tag"] = "non_module_metadata"

        def __call__(self, x: jnp.ndarray) -> PyTree:
            """Run forward pass through Linear, BatchNorm, Attention projection, and LoRA projection.

            Args:
                x: Input batch array of shape ``(B, 4)``.

            Returns:
                PyTree: Output tensor of shape ``(B, 4)``.
            """
            h = self.linear(x)
            h = self.bn(h)
            return self.mha(h) + self.lora(x)

    def _raw_param_tree(mod: SixRepoBlock) -> dict[str, dict[str, PyTree]]:
        """Extract raw JAX arrays from trainable child blocks for ``zero_optax`` optimization.

        Args:
            mod: Source ``SixRepoBlock`` module.

        Returns:
            dict[str, dict[str, PyTree]]: Nested dictionary of parameter arrays.
        """
        return {
            "linear": {"kernel": mod.linear.kernel.value, "bias": mod.linear.bias.value},
            "bn": {"scale": mod.bn.scale.value, "bias": mod.bn.bias.value},
            "mha": {"kernel": mod.mha.kernel.value, "bias": mod.mha.bias.value},
            "lora": {"kernel": mod.lora.kernel.value, "bias": mod.lora.bias.value},
        }

    model = SixRepoBlock(seed=0)
    tx = optax.masked(
        optax.adamw(learning_rate=1e-2),
        {"linear": True, "bn": False, "mha": True, "lora": True},
    )
    opt_params = _raw_param_tree(model)
    opt_state = tx.init(opt_params)

    records: list[PyTree] = [[float(i), float(i + 1), float(i + 2), float(i + 3)] for i in range(6)]
    grain_iter = _StubGrainIterator(records)

    for _ in range(2):
        raw_batch = next(grain_iter)
        batch_row = raw_batch if isinstance(raw_batch, list) else [0.0, 0.0, 0.0, 0.0]
        batch_x = jnp.asarray([batch_row, batch_row], dtype=jnp.float32)
        assert isinstance(batch_x, jnp.ndarray)
        _ = model(batch_x)
        k_ones = jnp.ones((4, 4), dtype=jnp.float32)
        b_ones = jnp.ones((4,), dtype=jnp.float32)
        assert isinstance(k_ones, jnp.ndarray)
        assert isinstance(b_ones, jnp.ndarray)
        grads: dict[str, dict[str, PyTree]] = {
            "linear": {"kernel": k_ones * 0.05, "bias": b_ones * 0.05},
            "bn": {"scale": b_ones * 0.01, "bias": b_ones * 0.01},
            "mha": {"kernel": k_ones * 0.02, "bias": b_ones * 0.02},
            "lora": {"kernel": k_ones * 0.03, "bias": b_ones * 0.03},
        }
        updates, opt_state = tx.update(grads, opt_state, opt_params)
        applied = optax.apply_updates(opt_params, updates)
        assert isinstance(applied, dict)
        lin_applied = applied["linear"]
        assert isinstance(lin_applied, dict)
        model.linear.kernel.value = lin_applied["kernel"]
        model.linear.bias.value = lin_applied["bias"]
        opt_params = _raw_param_tree(model)

    graphdef, saved_model_state = split_stub_module(model)
    saved_opt_state = opt_state

    mesh = Mesh(zero_jax.devices(), ("data",))
    named_sharding = NamedSharding(mesh, JaxPSpec("data"))

    mgr_dir = tmp_path / "six_repo_mgr"
    mgr = CheckpointManager(mgr_dir, item_names=("state", "opt_state", "dataloader"))
    assert mgr.save(
        1,
        items={
            "state": args.StandardSave(saved_model_state, check_finite=True),
            "opt_state": args.PyTreeSave(saved_opt_state, check_finite=True),
            "dataloader": grain_iter,
        },
    )
    assert (mgr_dir / "1" / "state").exists()
    assert (mgr_dir / "1" / "opt_state").exists()
    assert (mgr_dir / "1" / "dataloader" / "process_0-of-1.json").exists()

    expected_next_batch = next(grain_iter)

    fresh_model = SixRepoBlock(seed=99)
    _, fresh_model_state = split_stub_module(fresh_model)
    fresh_opt_state = tx.init(_raw_param_tree(fresh_model))
    fresh_grain_iter = _StubGrainIterator(records)

    sharded_restore_args: PyTree = {
        "linear": {
            "kernel": ArrayRestoreArgs(sharding=named_sharding, strict=True),
            "bias": ArrayRestoreArgs(sharding=named_sharding, strict=True),
        },
    }
    restored = mgr.restore(
        1,
        items={
            "state": args.StandardRestore(
                fresh_model_state,
                restore_args=sharded_restore_args,
                strict=True,
            ),
            "opt_state": args.PyTreeRestore(fresh_opt_state, strict=True),
            "dataloader": fresh_grain_iter,
        },
    )
    assert isinstance(restored, dict)
    restored_state = restored["state"]
    restored_opt = restored["opt_state"]
    assert isinstance(restored_state, StubState)
    linear_state = restored_state["linear"]
    assert isinstance(linear_state, StubState)
    kernel_var = linear_state["kernel"]
    assert isinstance(kernel_var, Param)
    zero_chex.assert_trees_all_close(restored_state, saved_model_state)
    zero_chex.assert_trees_all_close(restored_opt, saved_opt_state)
    zero_chex.assert_tree_is_sharded(kernel_var.value)
    assert next(fresh_grain_iter) == expected_next_batch

    # Direct FlaxModuleProtocol checkpointing via StandardCheckpointer and PyTreeCheckpointer
    mod_dir = tmp_path / "direct_module_ckpt"
    std_cp = StandardCheckpointer()
    std_cp.save(mod_dir, args.StandardSave(model, check_finite=True))
    restored_mod_from_instance = std_cp.restore(mod_dir, item=SixRepoBlock(seed=42))
    assert isinstance(restored_mod_from_instance, SixRepoBlock)
    test_x = jnp.ones((2, 4), dtype=jnp.float32)
    assert isinstance(test_x, jnp.ndarray)
    zero_chex.assert_trees_all_close(restored_mod_from_instance(test_x), model(test_x))

    pt_cp = PyTreeCheckpointer()
    restored_mod_from_gdef = pt_cp.restore(mod_dir, item=graphdef)
    assert isinstance(restored_mod_from_gdef, SixRepoBlock)
    zero_chex.assert_trees_all_close(restored_mod_from_gdef(test_x), model(test_x))
    assert isinstance(pt_cp.restore(mod_dir), _RestoredState)

    base_h = BasePyTreeCheckpointHandler()
    assert isinstance(base_h._unpack_pytree(saved_model_state, SixRepoBlock(seed=7)), SixRepoBlock)
    assert isinstance(base_h._unpack_pytree(saved_model_state, graphdef), SixRepoBlock)
    unpacked_with_extra = base_h._unpack_pytree(
        {
            "kernel": jnp.ones((4, 4)),
            "bias": jnp.zeros((4,)),
            "extra_raw": jnp.ones((2,)),
            "extra_var": Param(jnp.zeros((2,))),
        },
        StubLinear(4, 4, seed=0),
    )
    assert isinstance(unpacked_with_extra, StubLinear)
    assert isinstance(unpacked_with_extra._variables["extra_raw"], _RestoredVariable)
    lin_gdef, _ = split_stub_module(StubLinear(4, 4, seed=0))
    assert isinstance(
        base_h._unpack_pytree({"kernel": jnp.ones((4, 4)), "bias": jnp.zeros((4,))}, lin_gdef),
        StubLinear,
    )
    assert isinstance(
        base_h._unpack_pytree(
            {
                "__zero_flax_state__": True,
                "entries": {"kernel": jnp.ones((4, 4)), "bias": jnp.zeros((4,))},
            },
            StubLinear(4, 4, seed=0),
        ),
        StubLinear,
    )
    assert isinstance(
        base_h._unpack_pytree(
            {
                "__zero_flax_state__": True,
                "entries": {"kernel": jnp.ones((4, 4)), "bias": jnp.zeros((4,))},
            },
            lin_gdef,
        ),
        StubLinear,
    )

    from ml_switcheroo_compiler import ops as compiler_ops
    from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
    from ml_switcheroo_compiler.core.tensor import ensure_tensor
    from ml_switcheroo_ir import LogicalMesh as IrMesh
    from ml_switcheroo_ir import PartitionSpec as IrPSpec

    from zero_orbax.checkpoint import ArrayCheckpointHandler, multihost
    from zero_orbax.core import GlobalArraySharding, SerializedArray
    from zero_orbax.types import array_to_nested_list

    scalar_ct = ensure_tensor(compiler_ops.asarray(7, dtype=CompilerDType.int32))
    assert array_to_nested_list(scalar_ct) == 7

    class _BareArray:
        """Minimal ArrayProtocol without tolist or to_list."""

        shape: tuple[int, ...] = (1,)
        dtype: str = "float32"

    class _UnderscoreListArray:
        """Minimal ArrayProtocol with to_list()."""

        shape: tuple[int, ...] = (2,)
        dtype: str = "int32"

        def to_list(self) -> list[int]:
            """Return list representation.

            Returns:
                list[int]: Elements.
            """
            return [3, 4]

    assert array_to_nested_list(_BareArray()) == []
    assert array_to_nested_list(_UnderscoreListArray()) == [3, 4]

    ser_arr = SerializedArray([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32")
    assert ser_arr.ndim == 2
    assert ser_arr.size == 4
    leaves, treedef = zero_jax.tree_util.tree_flatten({"a": ser_arr})
    assert zero_jax.tree_util.tree_unflatten(treedef, leaves) == {"a": ser_arr}
    zero_chex.assert_trees_all_equal({"a": ser_arr}, {"a": ser_arr})

    assert multihost.process_index() == zero_jax.process_index()
    assert multihost.process_count() == zero_jax.process_count()

    gas = GlobalArraySharding()
    assert gas.resolve_jax_sharding(sharding=named_sharding) is named_sharding
    ir_mesh = IrMesh(shape={"data": 1})
    assert isinstance(
        gas.resolve_jax_sharding(mesh=ir_mesh, mesh_axes=IrPSpec(axes=("data",))),
        NamedSharding,
    )
    assert isinstance(
        gas.resolve_jax_sharding(mesh=mesh, mesh_axes="data"),
        NamedSharding,
    )
    assert isinstance(
        gas.resolve_jax_sharding(mesh=mesh, mesh_axes=("data",)),
        NamedSharding,
    )
    assert isinstance(
        gas.resolve_jax_sharding(mesh=mesh, mesh_axes=None),
        NamedSharding,
    )
    assert gas.resolve_jax_sharding() is None
    assert gas.resolve_jax_sharding(sharding="replicated") is not None
    assert gas.apply_sharding("not_an_array", sharding=named_sharding) == "not_an_array"
    sharded_local = gas.get_local_shard(
        jnp.ones((2, 2), dtype=jnp.float32),
        host_id=0,
        num_hosts=1,
        sharding=named_sharding,
    )
    zero_chex.assert_tree_is_sharded(sharded_local)
    sharded_local_override = gas.get_local_shard(
        jnp.ones((2, 2), dtype=jnp.float32),
        host_id=0,
        num_hosts=1,
        partition_spec=JaxPSpec("data"),
        mesh=mesh,
        sharding=named_sharding,
    )
    zero_chex.assert_tree_is_sharded(sharded_local_override)

    # Test _apply_restore_args_tree with SerializedArray + sharding and strict=False
    from zero_orbax._checkpoint.transform_lib import _apply_restore_args_tree

    sharded_from_ser = _apply_restore_args_tree(
        ser_arr,
        ArrayRestoreArgs(sharding=named_sharding, strict=False),
    )
    assert isinstance(sharded_from_ser, jnp.ndarray)

    arr_h = ArrayCheckpointHandler()
    arr_dir = tmp_path / "arr_sharded_ckpt"
    arr_h.save(arr_dir, jnp.ones((2, 2), dtype=jnp.float32))
    restored_arr_sharded = arr_h.restore(
        arr_dir,
        restore_args=ArrayRestoreArgs(sharding=named_sharding, strict=True),
    )
    zero_chex.assert_tree_is_sharded(restored_arr_sharded)
    restored_arr_mesh = arr_h.restore(
        arr_dir,
        restore_args=ArrayRestoreArgs(
            restore_type="jax",
            mesh=mesh,
            mesh_axes=JaxPSpec("data"),
            strict=True,
        ),
    )
    zero_chex.assert_tree_is_sharded(restored_arr_mesh)
    arr_ser_dir = tmp_path / "arr_ser_ckpt"
    arr_h.save(arr_ser_dir, ser_arr)
    restored_from_ser = arr_h.restore(
        arr_ser_dir,
        restore_args=ArrayRestoreArgs(sharding=named_sharding, strict=True),
    )
    zero_chex.assert_tree_is_sharded(restored_from_ser)

    # Verify check_finite and strict validation failures via zero_chex
    pt_handler = PyTreeCheckpointHandler()
    pt_handler.save(
        tmp_path / "explicit_save_args_with_raw",
        args.PyTreeSave({"a": jnp.ones((2,), dtype=jnp.float32)}),
        save_args={"a": SaveArgs(dtype="float32")},
    )
    assert (
        pt_handler.restore(
            tmp_path / "explicit_save_args_with_raw",
            args.PyTreeRestore(
                {"a": jnp.zeros((2,), dtype=jnp.float32)},
                restore_args={"a": ArrayRestoreArgs(dtype="float32", strict=False)},
            ),
            strict=False,
        )
        is not None
    )
    assert (
        pt_handler.restore(
            tmp_path / "explicit_save_args_with_raw",
            args.StandardRestore(
                {"a": jnp.zeros((2,), dtype=jnp.float32)},
                restore_args={"a": ArrayRestoreArgs(dtype="float32", strict=False)},
            ),
            strict=False,
        )
        is not None
    )
    assert (
        pt_handler.restore(
            tmp_path / "explicit_save_args_with_raw",
            item=StubState({"a": Param(jnp.zeros((2,), dtype=jnp.float32))}),
            strict=False,
        )
        is not None
    )
    with pytest.raises(AssertionError):
        pt_handler.save(
            tmp_path / "nan_ckpt",
            {"bad": jnp.array([float("nan")], dtype=jnp.float32)},
            check_finite=True,
        )
    with pytest.raises(AssertionError):
        pt_handler.save(
            tmp_path / "nan_save_args",
            {"bad": jnp.array([float("inf")], dtype=jnp.float32)},
            save_args={"bad": SaveArgs(check_finite=True)},
        )

    valid_arr_dir = tmp_path / "valid_arr"
    pt_handler.save(valid_arr_dir, {"a": jnp.ones((2, 2), dtype=jnp.float32)})
    assert (
        pt_handler.restore(
            valid_arr_dir,
            item={"a": jnp.zeros((2, 2), dtype=jnp.float32)},
            strict=True,
        )
        is not None
    )
    with pytest.raises(AssertionError):
        pt_handler.restore(
            valid_arr_dir,
            item={"a": jnp.zeros((3, 3), dtype=jnp.float32)},
            strict=True,
        )
    valid_state_dir = tmp_path / "valid_state"
    pt_handler.save(
        valid_state_dir,
        StubState({"a": Param(jnp.ones((2, 2), dtype=jnp.float32))}),
    )
    with pytest.raises(AssertionError):
        pt_handler.restore(
            valid_state_dir,
            item=StubState({"a": Param(jnp.zeros((3, 3), dtype=jnp.float32))}),
            strict=True,
        )
