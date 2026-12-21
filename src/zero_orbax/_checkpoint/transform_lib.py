"""PyTree transformation rules and merging utilities for zero_orbax.checkpoint.transform_utils."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterator, Mapping, Sequence

from ml_switcheroo_compiler import ops as compiler_ops
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_types import DType
from zero_jax import numpy as jnp
from zero_jax.numpy.lax_numpy import _to_tensor as _jax_to_tensor

from zero_orbax._algebra import merge_trees_result, raise_orbax_boundary
from zero_orbax._checkpoint.type_handlers_lib import ArrayRestoreArgs, RestoreArgs, SaveArgs
from zero_orbax.core import (
    GlobalArraySharding,
    SerializedArray,
)
from zero_orbax.core import resolve_compiler_dtype as _resolve_compiler_dtype
from zero_orbax.types import (
    ArrayProtocol,
    FlaxStateProtocol,
    FlaxVariableProtocol,
    FrozenDictProtocol,
    JsonValue,
    MaskedNodeProtocol,
    MetadataValue,
    MultiValueTransformFn,
    NamedTupleProtocol,
    PyTree,
    ValueTransformFn,
    VariableValue,
    array_to_nested_list,
    is_array_protocol,
    is_pytree_dict,
)


def _pytree_values_equal(left: PyTree, right: PyTree) -> bool:
    """Compare two PyTree nodes structurally and numerically without array truth-value ambiguity.

    Args:
        left: Left PyTree value.
        right: Right PyTree value.

    Returns:
        bool: ``True`` if both PyTree values represent equal structures and leaf values.
    """
    if is_array_protocol(left) and is_array_protocol(right):
        return bool(
            left.shape == right.shape
            and str(left.dtype) == str(right.dtype)
            and array_to_nested_list(left) == array_to_nested_list(right)
        )
    if is_array_protocol(left) or is_array_protocol(right):
        return False
    if isinstance(left, FlaxVariableProtocol) and isinstance(right, FlaxVariableProtocol):
        return dict(left.metadata) == dict(right.metadata) and _pytree_values_equal(
            left.value, right.value
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left.keys()) == set(right.keys()) and all(
            _pytree_values_equal(left[k], right[k]) for k in left
        )
    return bool(left == right)


class _RestoredVariable:
    """Lightweight protocol-conforming container for restored Flax NNX ``Variable`` leaves."""

    def __init__(
        self,
        value: VariableValue,
        var_type: str = "Variable",
        *,
        metadata: Mapping[str, MetadataValue] | None = None,
    ) -> None:
        """Initialize a restored variable container.

        Args:
            value: Underlying array or scalar value stored in the variable.
            var_type: Recorded variable subclass identifier (e.g. ``"Param"``). Defaults to ``"Variable"``.
            metadata: Optional variable metadata mapping. Defaults to None.
        """
        self.value: PyTree = value
        self.var_type: str = var_type
        self._metadata: dict[str, MetadataValue] = dict(metadata) if metadata is not None else {}

    @property
    def metadata(self) -> Mapping[str, PyTree]:
        """Return a shallow dictionary copy of the variable metadata.

        Returns:
            Mapping[str, PyTree]: Variable metadata dictionary.
        """
        return dict(self._metadata)

    def copy(self) -> _RestoredVariable:
        """Return a shallow copy of this variable container.

        Returns:
            _RestoredVariable: Copied variable container preserving ``var_type`` and ``metadata``.
        """
        return _RestoredVariable(self.value, var_type=self.var_type, metadata=self._metadata)

    def replace(self, value: PyTree = None, **kwargs: PyTree) -> _RestoredVariable:
        """Return a new variable container with updated ``value`` or metadata overrides.

        Args:
            value: Optional replacement value; preserves ``self.value`` when ``None``. Defaults to None.
            **kwargs: Additional metadata key-value overrides.

        Returns:
            _RestoredVariable: Updated variable container.
        """
        next_value = self.value if value is None else value
        merged_meta = dict(self._metadata)
        merged_meta.update(_coerce_flax_metadata(kwargs))
        return _RestoredVariable(next_value, var_type=self.var_type, metadata=merged_meta)

    def __eq__(self, other: _RestoredVariable | PyTree) -> bool:
        """Compare structural equality against another ``FlaxVariableProtocol`` container.

        Args:
            other: Candidate variable or PyTree value to compare.

        Returns:
            bool: ``True`` when variable type, metadata, and inner value match.
        """
        if not isinstance(other, FlaxVariableProtocol):
            return False
        other_type = (
            other.var_type if isinstance(other, _RestoredVariable) else type(other).__name__
        )
        return (
            self.var_type == other_type
            and dict(self.metadata) == dict(other.metadata)
            and _pytree_values_equal(self.value, other.value)
        )

    def __repr__(self) -> str:
        """Render a deterministic string representation of this restored variable.

        Returns:
            str: Formatted summary of ``var_type``, ``value``, and ``metadata``.
        """
        return (
            f"_RestoredVariable(var_type={self.var_type!r}, value={self.value!r}, "
            f"metadata={self._metadata!r})"
        )


class _RestoredState(Mapping[str, PyTree]):
    """Lightweight protocol-conforming hierarchical mapping for restored Flax NNX ``State`` nodes."""

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize a restored state container from an optional key-value mapping.

        Args:
            mapping: Optional initial mapping of state keys to PyTree values. Defaults to None.
        """
        self._entries: dict[str, PyTree] = {}
        if mapping is not None:
            self.update(mapping)

    def __getitem__(self, key: str) -> PyTree:
        """Retrieve a state entry by key.

        Args:
            key: State entry key.

        Returns:
            PyTree: Stored value under ``key``.
        """
        return self._entries[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over top-level state keys.

        Returns:
            Iterator[str]: Iterator of state entry keys.
        """
        return iter(self._entries)

    def __len__(self) -> int:
        """Return the number of top-level entries in this state.

        Returns:
            int: Top-level entry count.
        """
        return len(self._entries)

    def flat_state(self) -> dict[str, PyTree]:
        """Flatten nested state containers into a dot-delimited path dictionary.

        Returns:
            dict[str, PyTree]: Flattened ``"path.to.leaf" -> leaf`` mapping.
        """
        flat: dict[str, PyTree] = {}
        for key, val in self._entries.items():
            if isinstance(val, FlaxStateProtocol):
                for sub_key, sub_val in val.flat_state().items():
                    flat[f"{key}.{sub_key}"] = sub_val
            else:
                flat[key] = val
        return flat

    def update(self, other: FlaxStateProtocol | Mapping[str, PyTree]) -> None:
        """Update this state in-place from another state or key-value mapping.

        Args:
            other: Source ``FlaxStateProtocol`` or ``Mapping`` to merge in-place.
        """
        for key, val in other.items():
            existing = self._entries.get(str(key))
            if isinstance(existing, FlaxStateProtocol) and isinstance(
                val, (FlaxStateProtocol, Mapping)
            ):
                existing.update(val)
            else:
                self._entries[str(key)] = val

    def __eq__(self, other: _RestoredState | PyTree) -> bool:
        """Compare structural equality against another state or mapping.

        Args:
            other: Candidate ``FlaxStateProtocol`` or PyTree value to compare.

        Returns:
            bool: ``True`` if ``other`` is a state or mapping with equal entries.
        """
        if isinstance(other, (FlaxStateProtocol, Mapping)):
            return _pytree_values_equal(self._entries, dict(other.items()))
        return False

    def __repr__(self) -> str:
        """Render a deterministic string representation of this restored state.

        Returns:
            str: Formatted summary of state entries.
        """
        return f"_RestoredState({self._entries!r})"


class _RestoredFrozenDict(Mapping[str, PyTree]):
    """Lightweight protocol-conforming immutable mapping for restored Flax ``FrozenDict`` nodes."""

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize a restored frozen dictionary from an optional key-value mapping.

        Args:
            mapping: Optional initial mapping of string keys to PyTree values. Defaults to None.
        """
        self._entries: dict[str, PyTree] = (
            {str(k): v for k, v in mapping.items()} if mapping is not None else {}
        )

    def __getitem__(self, key: str) -> PyTree:
        """Retrieve an entry by key.

        Args:
            key: Mapping key.

        Returns:
            PyTree: Stored value under ``key``.
        """
        return self._entries[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over top-level keys in the frozen mapping.

        Returns:
            Iterator[str]: Iterator over mapping keys.
        """
        return iter(self._entries)

    def __len__(self) -> int:
        """Return the number of top-level entries in the frozen mapping.

        Returns:
            int: Top-level entry count.
        """
        return len(self._entries)

    def unfreeze(self) -> dict[str, PyTree]:
        """Return a recursively mutable dictionary copy of this frozen mapping.

        Returns:
            dict[str, PyTree]: Mutable nested dictionary copy.
        """
        return {
            k: (dict(v.unfreeze()) if isinstance(v, FrozenDictProtocol) else v)
            for k, v in self._entries.items()
        }

    def __eq__(self, other: _RestoredFrozenDict | PyTree) -> bool:
        """Compare structural equality against another frozen dictionary or mapping.

        Args:
            other: Candidate ``FrozenDictProtocol`` or PyTree value to compare.

        Returns:
            bool: ``True`` if ``other`` is a mapping with equal entries.
        """
        if isinstance(other, (FrozenDictProtocol, Mapping)):
            return _pytree_values_equal(self._entries, dict(other.items()))
        return False

    def __repr__(self) -> str:
        """Render a deterministic string representation of this restored frozen dictionary.

        Returns:
            str: Formatted summary of frozen entries.
        """
        return f"_RestoredFrozenDict({self._entries!r})"


def _instantiate_flax_variable(
    var_type: str,
    val: VariableValue,
    meta: Mapping[str, MetadataValue],
) -> _RestoredVariable:
    """Instantiate a protocol-conforming restored variable container from its ``var_type`` tag.

    Args:
        var_type: Runtime class name of the ``Variable`` subclass.
        val: Coerced variable value.
        meta: Coerced variable metadata dictionary.

    Returns:
        _RestoredVariable: Constructed protocol-conforming variable container.
    """
    if var_type == "RngCount":
        count_val = int(val) if isinstance(val, (int, float, bool)) else 0
        return _RestoredVariable(count_val, var_type="RngCount", metadata=meta)
    if var_type == "RngKey":
        key_val = (
            val
            if isinstance(val, jnp.ndarray)
            else jnp.ndarray(ensure_tensor(compiler_ops.asarray(0, dtype=CompilerDType.int32)))
        )
        return _RestoredVariable(key_val, var_type="RngKey", metadata=meta)
    return _RestoredVariable(val, var_type=var_type, metadata=meta)


_OPTAX_STATE_FACTORIES: dict[str, Callable[[Sequence[PyTree]], PyTree]] = {}


def _get_optax_state_factories() -> dict[str, Callable[[Sequence[PyTree]], PyTree]]:
    """Populate and return the mapping of ``zero_optax`` state class names to ``_make`` factories.

    Returns:
        dict[str, Callable[[Sequence[PyTree]], PyTree]]: Mapping from state class name to factory.
    """
    if not _OPTAX_STATE_FACTORIES:
        import zero_optax
        from zero_optax import MaskedNode
        from zero_optax.base import _OptStateDataclassBase

        _ = (MaskedNode, _OptStateDataclassBase)
        _OPTAX_STATE_FACTORIES.update(
            {
                "AdaBeliefState": zero_optax.AdaBeliefState._make,
                "AdagradState": zero_optax.AdagradState._make,
                "AdamState": zero_optax.AdamState._make,
                "AdamwState": zero_optax.AdamwState._make,
                "AdaptiveGradClipState": zero_optax.AdaptiveGradClipState._make,
                "AddDecayedWeightsState": zero_optax.AddDecayedWeightsState._make,
                "AddNoiseState": zero_optax.AddNoiseState._make,
                "BacktrackingLinesearchInfo": zero_optax.BacktrackingLinesearchInfo._make,
                "ClipByGlobalNormState": zero_optax.ClipByGlobalNormState._make,
                "ClipState": zero_optax.ClipState._make,
                "EmaState": zero_optax.EmaState._make,
                "EmptyState": zero_optax.EmptyState._make,
                "FactoredState": zero_optax.FactoredState._make,
                "FromageState": zero_optax.FromageState._make,
                "InjectHyperparamsState": zero_optax.InjectHyperparamsState._make,
                "InjectStatefulHyperparamsState": zero_optax.InjectStatefulHyperparamsState._make,
                "KeepParamsNonnegativeState": zero_optax.KeepParamsNonnegativeState._make,
                "LambState": zero_optax.LambState._make,
                "LarsState": zero_optax.LarsState._make,
                "LionState": zero_optax.LionState._make,
                "LookaheadParams": zero_optax.LookaheadParams._make,
                "LookaheadState": zero_optax.LookaheadState._make,
                "MaskedState": zero_optax.MaskedState._make,
                "MultiStepsState": zero_optax.MultiStepsState._make,
                "NovogradState": zero_optax.NovogradState._make,
                "PartitionState": zero_optax.PartitionState._make,
                "RmsPropState": zero_optax.RmsPropState._make,
                "ScaleByAdamState": zero_optax.ScaleByAdamState._make,
                "ScaleByAdamaxState": zero_optax.ScaleByAdamaxState._make,
                "ScaleByAdanState": zero_optax.ScaleByAdanState._make,
                "ScaleByAddNoiseState": zero_optax.ScaleByAddNoiseState._make,
                "ScaleByAmsgradState": zero_optax.ScaleByAmsgradState._make,
                "ScaleByBacktrackingLinesearchState": zero_optax.ScaleByBacktrackingLinesearchState._make,
                "ScaleByBeliefState": zero_optax.ScaleByBeliefState._make,
                "ScaleByLBFGSState": zero_optax.ScaleByLBFGSState._make,
                "ScaleByLionState": zero_optax.ScaleByLionState._make,
                "ScaleByNovogradState": zero_optax.ScaleByNovogradState._make,
                "ScaleByOptimisticGradientState": zero_optax.ScaleByOptimisticGradientState._make,
                "ScaleByRStdDevState": zero_optax.ScaleByRStdDevState._make,
                "ScaleByRStdDevWithCountState": zero_optax.ScaleByRStdDevWithCountState._make,
                "ScaleByRmsState": zero_optax.ScaleByRmsState._make,
                "ScaleByRmsWithCountState": zero_optax.ScaleByRmsWithCountState._make,
                "ScaleByRpropState": zero_optax.ScaleByRpropState._make,
                "ScaleByRssState": zero_optax.ScaleByRssState._make,
                "ScaleByScheduleState": zero_optax.ScaleByScheduleState._make,
                "ScaleBySignState": zero_optax.ScaleBySignState._make,
                "ScaleBySm3State": zero_optax.ScaleBySm3State._make,
                "ScaleByTrustRatioState": zero_optax.ScaleByTrustRatioState._make,
                "ScaleByZoomLinesearchState": zero_optax.ScaleByZoomLinesearchState._make,
                "ScaleState": zero_optax.ScaleState._make,
                "SgdState": zero_optax.SgdState._make,
                "TraceState": zero_optax.TraceState._make,
                "YogiState": zero_optax.YogiState._make,
                "ZeroNansState": zero_optax.ZeroNansState._make,
                "ZoomLinesearchInfo": zero_optax.ZoomLinesearchInfo._make,
            }
        )
    return _OPTAX_STATE_FACTORIES


def _pack_optax_node(
    node: NamedTupleProtocol | MaskedNodeProtocol,
    pack_fn: ValueTransformFn,
) -> dict[str, PyTree]:
    """Serialize a ``zero_optax`` state container or ``MaskedNode`` into a tagged dictionary.

    Args:
        node: ``_OptStateDataclassBase``, ``NamedTupleProtocol``, or ``MaskedNodeProtocol`` instance.
        pack_fn: Recursive packing callback for child values.

    Returns:
        dict[str, PyTree]: Tagged dictionary with ``__optax_state_cls__`` or ``__optax_masked_node__``.
    """
    if isinstance(node, MaskedNodeProtocol):
        return {"__optax_masked_node__": True}
    cls_name = type(node).__name__
    field_dict = node._asdict()
    return {
        "__optax_state_cls__": cls_name,
        "__zero_optax_opt_state__": True,
        "state_type": cls_name,
        "fields": [str(f) for f in node._fields],
        "values": {str(f): pack_fn(field_dict.get(f)) for f in node._fields},
    }


def _unpack_optax_node(
    node: dict[str, PyTree],
    template: PyTree,
    unpack_fn: Callable[[PyTree, PyTree], PyTree],
) -> PyTree:
    """Deserialize a tagged ``zero_optax`` state dictionary or ``MaskedNode`` back into its runtime type.

    Args:
        node: Tagged dictionary containing ``__optax_masked_node__`` or ``__optax_state_cls__``.
        template: Optional target template guiding container reconstruction.
        unpack_fn: Recursive unpacking callback ``(sub_node, sub_template) -> unpacked``.

    Returns:
        PyTree: Reconstructed ``MaskedNode``, ``zero_optax`` state instance, or dictionary fallback.
    """
    from zero_optax import MaskedNode
    from zero_optax.base import _OptStateDataclassBase

    if node.get("__optax_masked_node__") is True:
        return MaskedNode()
    cls_name_raw = node.get("__optax_state_cls__", node.get("state_type"))
    cls_name = str(cls_name_raw) if isinstance(cls_name_raw, str) else ""
    raw_fields = node.get("fields")
    raw_values = node.get("values")
    field_names = [str(f) for f in raw_fields] if isinstance(raw_fields, (list, tuple)) else []
    values_map = raw_values if is_pytree_dict(raw_values) else {}
    tmpl_fields = (
        dict(template._asdict())
        if isinstance(template, (NamedTupleProtocol, _OptStateDataclassBase))
        else (template if is_pytree_dict(template) else {})
    )
    unpacked_vals = [unpack_fn(values_map.get(f), tmpl_fields.get(f)) for f in field_names]
    if isinstance(template, (NamedTupleProtocol, _OptStateDataclassBase)):
        return template._make(unpacked_vals)
    optax_factory = _get_optax_state_factories().get(cls_name)
    if optax_factory is not None:
        return optax_factory(unpacked_vals)
    return {f: v for f, v in zip(field_names, unpacked_vals, strict=False)}


def _coerce_flax_variable_value(val: PyTree) -> VariableValue:
    """Coerce an unpacked PyTree leaf into a strongly typed ``VariableValue``.

    Args:
        val: Unpacked PyTree value for a Flax ``Variable``.

    Returns:
        VariableValue: Typed JAX array or scalar leaf.
    """
    if val is None or isinstance(val, (jnp.ndarray, int, float, bool, str)):
        return val
    return jnp.asarray(array_to_nested_list(val) if is_array_protocol(val) else val)


def _coerce_flax_metadata(meta: PyTree) -> dict[str, MetadataValue]:
    """Coerce an unpacked metadata mapping into a typed ``dict[str, MetadataValue]``.

    Args:
        meta: Raw unpacked metadata dictionary.

    Returns:
        dict[str, MetadataValue]: Strongly typed variable metadata mapping.
    """
    if not is_pytree_dict(meta):
        return {}
    return {
        str(k): v for k, v in meta.items() if v is None or isinstance(v, (int, float, bool, str))
    }


def _reconstruct_array_leaf(
    data: PyTree,
    shape: tuple[int, ...],
    dtype_str: str,
    array_kind: str,
    template: PyTree = None,
) -> PyTree:
    """Reconstruct a typed array leaf from serialized data, shape, and dtype.

    Args:
        data: Nested list or scalar data payload.
        shape: Target array shape tuple.
        dtype_str: Target data type name.
        array_kind: Recorded array kind (``"tensor"``, ``"serialized_array"``, or ``"jax_array"``).
        template: Optional template leaf guiding array type selection. Defaults to None.

    Returns:
        PyTree: Reconstructed ``zero_jax.numpy.ndarray``, ``CompilerTensor``, or ``SerializedArray``.
    """
    resolved_dt = _resolve_compiler_dtype(dtype_str)
    raw_input = data if isinstance(data, (int, float, bool, list, tuple)) else 0.0
    if isinstance(template, CompilerTensor) or (template is None and array_kind == "tensor"):
        return ensure_tensor(compiler_ops.asarray(raw_input, dtype=resolved_dt))
    if isinstance(template, SerializedArray) or (
        template is None and array_kind == "serialized_array"
    ):
        return SerializedArray(data=data, shape=shape, dtype=dtype_str)
    return jnp.reshape(jnp.asarray(raw_input, dtype=resolved_dt), shape)


def _build_flax_state(
    entries: Mapping[str, PyTree],
    template: PyTree = None,
) -> FlaxStateProtocol:
    """Construct a ``FlaxStateProtocol`` mapping from unpacked entries.

    When ``template`` satisfies ``FlaxStateProtocol``, instantiates the matching
    template class so callers receive their concrete state container type.

    Args:
        entries: Mapping of state keys to unpacked values.
        template: Optional target ``FlaxStateProtocol`` template guiding reconstruction. Defaults to None.

    Returns:
        FlaxStateProtocol: Reconstructed ``FlaxStateProtocol`` instance.
    """
    coerced_entries: dict[str, PyTree] = {}
    for k, v in entries.items():
        if isinstance(
            v, (FlaxStateProtocol, FlaxVariableProtocol, MaskedNodeProtocol)
        ) or is_pytree_dict(v):
            coerced_entries[str(k)] = v
        else:
            coerced_entries[str(k)] = _coerce_flax_variable_value(v)
    if isinstance(template, FlaxStateProtocol) and not isinstance(template, _RestoredState):
        state_factory: Callable[[], FlaxStateProtocol] = type(template)
        rebuilt_state = state_factory()
        rebuilt_state.update(coerced_entries)
        return rebuilt_state
    return _RestoredState(coerced_entries)


def _build_frozen_dict(
    entries: Mapping[str, PyTree],
    template: PyTree = None,
) -> FrozenDictProtocol:
    """Construct a ``FrozenDictProtocol`` mapping from unpacked entries.

    When ``template`` satisfies ``FrozenDictProtocol``, instantiates the matching
    template class so callers receive their concrete frozen mapping type.

    Args:
        entries: Mapping of keys to unpacked PyTree values.
        template: Optional target ``FrozenDictProtocol`` template guiding reconstruction. Defaults to None.

    Returns:
        FrozenDictProtocol: Reconstructed ``FrozenDictProtocol`` instance.
    """
    typed_entries: dict[str, PyTree] = {}
    for k, v in entries.items():
        if isinstance(v, (FrozenDictProtocol, FlaxVariableProtocol)):
            typed_entries[str(k)] = v
        else:
            typed_entries[str(k)] = _coerce_flax_variable_value(v)
    if isinstance(template, FrozenDictProtocol) and not isinstance(template, _RestoredFrozenDict):
        fd_factory: Callable[[Mapping[str, PyTree]], FrozenDictProtocol] = type(template)
        return fd_factory(typed_entries)
    return _RestoredFrozenDict(typed_entries)


def _extract_save_args_metadata(save_args_tree: PyTree) -> dict[str, JsonValue] | None:
    """Extract serializable metadata from a tree of ``SaveArgs``.

    Args:
        save_args_tree: PyTree of ``SaveArgs`` instances.

    Returns:
        dict[str, JsonValue] | None: Extracted save args metadata dictionary, or None.
    """
    if isinstance(save_args_tree, SaveArgs):
        return {
            "aggregate": save_args_tree.aggregate,
            "dtype": str(save_args_tree.dtype) if save_args_tree.dtype is not None else None,
            "chunk_byte_size": save_args_tree.chunk_byte_size,
            "shard_axes": [int(a) for a in save_args_tree.shard_axes],
        }
    if is_pytree_dict(save_args_tree):
        sub_meta: dict[str, JsonValue] = {}
        for k, v in save_args_tree.items():
            extracted = _extract_save_args_metadata(v)
            if extracted is not None:
                sub_meta[str(k)] = extracted
        return sub_meta if sub_meta else None
    return None


def _apply_save_args_tree(item: PyTree, save_args_tree: PyTree) -> PyTree:
    """Recursively apply a tree of ``SaveArgs`` to ``item`` before serialization.

    Args:
        item: PyTree structure to save.
        save_args_tree: Matching tree of ``SaveArgs``.

    Returns:
        PyTree: PyTree with leaf ``dtype`` coercions applied.
    """
    if save_args_tree is None or item is None:
        return item
    if is_pytree_dict(item) and is_pytree_dict(save_args_tree):
        return {k: _apply_save_args_tree(v, save_args_tree.get(k)) for k, v in item.items()}
    if isinstance(item, list) and isinstance(save_args_tree, (list, tuple)):
        return [
            _apply_save_args_tree(v, save_args_tree[i] if i < len(save_args_tree) else None)
            for i, v in enumerate(item)
        ]
    if isinstance(item, tuple) and isinstance(save_args_tree, (list, tuple)):
        return tuple(
            _apply_save_args_tree(v, save_args_tree[i] if i < len(save_args_tree) else None)
            for i, v in enumerate(item)
        )
    if isinstance(save_args_tree, SaveArgs):
        if save_args_tree.check_finite:
            import zero_chex as _chex

            _chex.assert_trees_all_finite(item)
        dt = save_args_tree.dtype
        if dt is not None and is_array_protocol(item):
            resolved_dt: CompilerDType = _resolve_compiler_dtype(
                "int32" if dt is int else ("float32" if dt is float else str(dt))
            )
            nested = array_to_nested_list(item)
            raw_in = nested if isinstance(nested, (int, float, bool, list, tuple)) else 0.0
            if isinstance(item, CompilerTensor):
                return ensure_tensor(compiler_ops.asarray(raw_in, dtype=resolved_dt))
            if isinstance(item, SerializedArray):
                return SerializedArray(data=nested, shape=item.shape, dtype=resolved_dt.name)
            return jnp.reshape(jnp.asarray(raw_in, dtype=resolved_dt), item.shape)
        if (dt is int or dt == "int" or dt == "int32" or dt == "int64") and isinstance(
            item, (int, float, str, bool)
        ):
            return int(item)
        if (dt is float or dt == "float" or dt == "float32" or dt == "float64") and isinstance(
            item, (int, float, str, bool)
        ):
            return float(item)
        if dt is str or dt == "str":
            return str(item)
    return item


def _apply_restore_args_tree(restored: PyTree, restore_args_tree: PyTree) -> PyTree:
    """Recursively apply a tree of ``RestoreArgs`` / ``ArrayRestoreArgs`` to ``restored``.

    Args:
        restored: Restored PyTree structure.
        restore_args_tree: Matching tree of ``RestoreArgs`` or ``ArrayRestoreArgs``.

    Returns:
        PyTree: Coerced and validated PyTree structure.
    """
    if restore_args_tree is None:
        return restored
    if isinstance(restored, FlaxStateProtocol) and is_pytree_dict(restore_args_tree):
        return _build_flax_state(
            {k: _apply_restore_args_tree(v, restore_args_tree.get(k)) for k, v in restored.items()},
            restored,
        )
    if isinstance(restored, FrozenDictProtocol) and is_pytree_dict(restore_args_tree):
        return _build_frozen_dict(
            {k: _apply_restore_args_tree(v, restore_args_tree.get(k)) for k, v in restored.items()},
            restored,
        )
    if is_pytree_dict(restored) and is_pytree_dict(restore_args_tree):
        return {
            k: _apply_restore_args_tree(v, restore_args_tree.get(k)) for k, v in restored.items()
        }
    if isinstance(restored, list) and isinstance(restore_args_tree, (list, tuple)):
        return [
            _apply_restore_args_tree(
                v, restore_args_tree[i] if i < len(restore_args_tree) else None
            )
            for i, v in enumerate(restored)
        ]
    if isinstance(restored, tuple) and isinstance(restore_args_tree, (list, tuple)):
        return tuple(
            _apply_restore_args_tree(
                v, restore_args_tree[i] if i < len(restore_args_tree) else None
            )
            for i, v in enumerate(restored)
        )
    if isinstance(restored, FlaxVariableProtocol) and isinstance(
        restore_args_tree, ArrayRestoreArgs
    ):
        coerced_inner = _apply_restore_args_tree(restored.value, restore_args_tree)
        return restored.replace(value=_coerce_flax_variable_value(coerced_inner))
    if isinstance(restore_args_tree, ArrayRestoreArgs) and is_array_protocol(restored):
        from zero_chex._src.asserts.tensors import assert_shape as _chex_assert_shape
        from zero_chex._src.asserts.tensors import assert_type as _chex_assert_type

        restored_arr: ArrayProtocol | jnp.ndarray = restored
        expected_shape = (
            restore_args_tree.shape
            if restore_args_tree.shape is not None
            else restore_args_tree.global_shape
        )
        if restore_args_tree.strict and expected_shape is not None:
            _chex_assert_shape(restored_arr, expected_shape)
        if restore_args_tree.dtype is not None:
            resolved_dt = _resolve_compiler_dtype(str(restore_args_tree.dtype))
            nested_data = array_to_nested_list(restored_arr)
            raw_in = (
                nested_data if isinstance(nested_data, (int, float, bool, list, tuple)) else 0.0
            )
            restored_arr = jnp.ndarray(
                _jax_to_tensor(
                    jnp.reshape(jnp.asarray(raw_in, dtype=resolved_dt), restored_arr.shape)
                )
            )
            if restore_args_tree.strict:
                _chex_assert_type(restored_arr, resolved_dt)
        if (
            restore_args_tree.sharding is not None
            or restore_args_tree.mesh is not None
            or restore_args_tree.mesh_axes is not None
        ):
            if not isinstance(restored_arr, jnp.ndarray):
                nested_arr = array_to_nested_list(restored_arr)
                raw_arr = (
                    nested_arr if isinstance(nested_arr, (int, float, bool, list, tuple)) else 0.0
                )
                restored_arr = jnp.ndarray(
                    _jax_to_tensor(
                        jnp.reshape(
                            jnp.asarray(
                                raw_arr,
                                dtype=_resolve_compiler_dtype(str(restored_arr.dtype)),
                            ),
                            restored_arr.shape,
                        )
                    )
                )
            sharded_restored = GlobalArraySharding().apply_sharding(
                restored_arr,
                sharding=restore_args_tree.sharding,
                mesh=restore_args_tree.mesh,
                mesh_axes=restore_args_tree.mesh_axes,
            )
            if restore_args_tree.strict:
                import zero_chex as _chex

                _chex.assert_tree_is_sharded(sharded_restored)
            return sharded_restored
        return restored_arr
    target_type: type | str | None = (
        restore_args_tree.restore_type
        if isinstance(restore_args_tree, RestoreArgs)
        else (
            restore_args_tree.restore_type()
            if isinstance(restore_args_tree, ArrayRestoreArgs)
            else None
        )
    )
    target_dtype: str | DType | type | None = (
        restore_args_tree.dtype
        if isinstance(restore_args_tree, (RestoreArgs, ArrayRestoreArgs))
        else None
    )
    effective_target = target_type if target_type is not None else target_dtype

    if (effective_target is int or effective_target in ("int", "int32", "int64")) and isinstance(
        restored, (int, float, str, bool)
    ):
        return int(restored)
    if (
        effective_target is float or effective_target in ("float", "float32", "float64")
    ) and isinstance(restored, (int, float, str, bool)):
        return float(restored)
    if (effective_target is str or effective_target == "str") and restored is not None:
        return str(restored)
    if effective_target is list and isinstance(restored, (tuple, list)):
        return list(restored)
    if effective_target is tuple and isinstance(restored, (tuple, list)):
        return tuple(restored)
    return restored


@dataclasses.dataclass
class Transform:
    """Rule defining how to map or transform a PyTree node from an original tree.

    Attributes:
        original_key: Key, slash-delimited path, regex pattern, or key sequence in the original PyTree.
        use_fallback: Whether to fall back to the same key in the original tree if ``original_key`` is missing.
        value_fn: Single-value transformation function ``(val) -> new_val``.
        multi_value_fn: Multi-value transformation function ``(orig_tree) -> new_val``.
        multi_value_fn_input_args: Optional mapping of input keys to ``RestoreArgs``.
    """

    original_key: str | Sequence[str] | None = None
    use_fallback: bool = False
    value_fn: ValueTransformFn | None = None
    multi_value_fn: MultiValueTransformFn | None = None
    multi_value_fn_input_args: Mapping[str, RestoreArgs] | None = None


class RestoreTransform(Transform):
    """Rule defining how to transform data during a checkpoint restore operation."""

    def __init__(
        self,
        original_key: str | Sequence[str] | None = None,
        use_fallback: bool = False,
        value_fn: ValueTransformFn | None = None,
        multi_value_fn: MultiValueTransformFn | None = None,
        multi_value_fn_input_args: Mapping[str, RestoreArgs] | None = None,
    ) -> None:
        """Initialize the RestoreTransform rule.

        Args:
            original_key: Key or path in the original structure to map from. Defaults to None.
            use_fallback: Whether to use fallback resolution logic. Defaults to False.
            value_fn: Function applied to a single restored value. Defaults to None.
            multi_value_fn: Function deriving a restored value from the full original tree. Defaults to None.
            multi_value_fn_input_args: Optional mapping of input keys to ``RestoreArgs``. Defaults to None.
        """
        super().__init__(
            original_key=original_key,
            use_fallback=use_fallback,
            value_fn=value_fn,
            multi_value_fn=multi_value_fn,
            multi_value_fn_input_args=multi_value_fn_input_args,
        )


def _get_by_path(
    tree: dict[str, PyTree],
    path: str | Sequence[str],
    default_val: PyTree,
) -> PyTree:
    """Retrieve a nested dictionary value by string key, slash-delimited path, regex, or key sequence.

    Args:
        tree: The root dictionary to search.
        path: String key, ``"a/b"`` path, regex pattern, or sequence of keys ``("a", "b")``.
        default_val: Fallback value returned if the path cannot be resolved.

    Returns:
        PyTree: The resolved value at ``path``, or ``default_val``.
    """
    if isinstance(path, str):
        if "/" in path:
            parts: Sequence[str] = path.split("/")
        else:
            if path in tree:
                return tree[path]
            for k, v in tree.items():
                if re.fullmatch(path, k):
                    return v
            return default_val
    else:
        parts = path

    curr: PyTree = tree
    for key in parts:
        if not is_pytree_dict(curr):
            return default_val
        if key in curr:
            curr = curr[key]
        else:
            matched_val: PyTree = None
            found = False
            for ck, cv in curr.items():
                if re.fullmatch(key, ck):
                    matched_val = cv
                    found = True
                    break
            if not found:
                return default_val
            curr = matched_val
    return curr


def apply_transformations(
    original_tree: PyTree,
    transformations: PyTree,
    new_tree: PyTree,
    default_to_original: bool | None = True,
) -> PyTree:
    """Apply a tree of ``Transform`` rules to map ``original_tree`` into ``new_tree``.

    Args:
        original_tree: The source PyTree dictionary.
        transformations: The PyTree of ``Transform`` / ``RestoreTransform`` rules.
        new_tree: The target PyTree structure defining expected output keys.
        default_to_original: If True, keys omitted from ``transformations`` fall back
            to ``original_tree`` values. Defaults to True.

    Returns:
        PyTree: The transformed PyTree matching the structure of ``new_tree``.
    """
    if not is_pytree_dict(new_tree):
        return new_tree

    orig_root: dict[str, PyTree] = original_tree if is_pytree_dict(original_tree) else {}

    def _process(
        orig: dict[str, PyTree],
        trans: dict[str, PyTree],
        new: dict[str, PyTree],
        orig_full: dict[str, PyTree],
    ) -> dict[str, PyTree]:
        """Recursively apply transformation rules for each key in ``new``.

        Args:
            orig: Current dictionary node in the original tree.
            trans: Current dictionary node in the transformations tree.
            new: Current dictionary node in the target tree.
            orig_full: Full original root dictionary for global path lookups.

        Returns:
            dict[str, PyTree]: Transformed sub-dictionary.
        """
        res: dict[str, PyTree] = {}
        for k, new_val in new.items():
            t = trans.get(k)
            o = orig.get(k)
            orig_sub: dict[str, PyTree] = o if is_pytree_dict(o) else {}
            if t is not None:
                if is_pytree_dict(t):
                    res[k] = (
                        _process(orig_sub, t, new_val, orig_full)
                        if is_pytree_dict(new_val)
                        else new_val
                    )
                elif isinstance(t, Transform):
                    if t.multi_value_fn is not None:
                        coerced_full = (
                            _apply_restore_args_tree(
                                orig_full,
                                dict(t.multi_value_fn_input_args),
                            )
                            if t.multi_value_fn_input_args is not None
                            else orig_full
                        )
                        res[k] = t.multi_value_fn(coerced_full)
                    else:
                        fallback_val = (
                            o
                            if (t.use_fallback or t.original_key is None)
                            else (new_val if new_val is not None else o)
                        )
                        resolved_o = (
                            _get_by_path(orig_full, t.original_key, fallback_val)
                            if t.original_key is not None
                            else o
                        )
                        if t.value_fn is not None:
                            res[k] = t.value_fn(resolved_o)
                        else:
                            res[k] = resolved_o
                else:
                    res[k] = t
            elif not default_to_original:
                res[k] = new_val
            else:
                res[k] = o if o is not None else new_val
        return res

    trans_root: dict[str, PyTree] = transformations if is_pytree_dict(transformations) else {}
    return _process(orig_root, trans_root, new_tree, orig_root)


def merge_trees(
    *trees: PyTree,
    target: dict[str, PyTree] | None = None,
) -> dict[str, PyTree]:
    """Deeply merge multiple PyTree dictionaries into a single dictionary.

    Args:
        *trees: Variable number of PyTree dictionaries to merge from left to right.
        target: Optional initial target dictionary to seed the merge. Defaults to None.

    Returns:
        dict[str, PyTree]: Deeply merged PyTree dictionary.

    Raises:
        TypeError: If any positional argument in ``trees`` is not a ``dict``.
    """
    return raise_orbax_boundary(merge_trees_result(trees, target=target))


class transform_utils:
    """Namespace for PyTree transformation rules and merging utilities."""

    Transform = Transform
    RestoreTransform = RestoreTransform
    apply_transformations = staticmethod(apply_transformations)
    merge_trees = staticmethod(merge_trees)


__all__ = [
    "RestoreTransform",
    "Transform",
    "_OPTAX_STATE_FACTORIES",
    "_RestoredFrozenDict",
    "_RestoredState",
    "_RestoredVariable",
    "_apply_restore_args_tree",
    "_apply_save_args_tree",
    "_build_flax_state",
    "_build_frozen_dict",
    "_coerce_flax_metadata",
    "_coerce_flax_variable_value",
    "_extract_save_args_metadata",
    "_get_by_path",
    "_instantiate_flax_variable",
    "_pack_optax_node",
    "_pytree_values_equal",
    "_reconstruct_array_leaf",
    "_resolve_compiler_dtype",
    "_unpack_optax_node",
    "apply_transformations",
    "merge_trees",
    "transform_utils",
]
