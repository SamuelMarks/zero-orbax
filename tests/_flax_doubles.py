"""Reusable protocol-conforming Flax NNX and FrozenDict test doubles for zero-orbax tests.

Provides lightweight, strictly typed implementations of ``FlaxVariableProtocol``,
``FlaxStateProtocol``, ``FrozenDictProtocol``, ``FlaxModuleProtocol``, and
``FlaxGraphDefProtocol`` without importing ``zero_flax``.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping

from zero_jax import numpy as jnp

from zero_orbax._checkpoint.transform_lib import _pytree_values_equal
from zero_orbax.types import (
    FlaxModuleProtocol,
    FlaxStateProtocol,
    FlaxVariableProtocol,
    FrozenDictProtocol,
    MetadataValue,
    PyTree,
)


class StubVariable:
    """Protocol-conforming test double matching ``FlaxVariableProtocol``."""

    def __init__(self, value: PyTree, **metadata: MetadataValue) -> None:
        """Initialize a variable container with ``value`` and optional metadata entries.

        Args:
            value: Inner array or scalar value stored in the variable.
            **metadata: Optional scalar metadata key-value pairs.
        """
        self.value: PyTree = value
        self._metadata: dict[str, MetadataValue] = dict(metadata)

    @property
    def metadata(self) -> Mapping[str, PyTree]:
        """Return a shallow dictionary copy of the variable metadata.

        Returns:
            Mapping[str, PyTree]: Variable metadata dictionary.
        """
        return dict(self._metadata)

    def copy(self) -> StubVariable:
        """Return a shallow copy of this variable instance preserving concrete subclass type.

        Returns:
            StubVariable: Cloned variable container.
        """
        cls = type(self)
        return cls(self.value, **self._metadata)

    def replace(self, value: PyTree = None, **kwargs: PyTree) -> StubVariable:
        """Return a new variable container with updated ``value`` or metadata overrides.

        Args:
            value: Replacement value; keeps ``self.value`` when ``None``. Defaults to None.
            **kwargs: Metadata key-value overrides.

        Returns:
            StubVariable: Updated variable container of the same concrete subclass.
        """
        next_val = self.value if value is None else value
        merged: dict[str, MetadataValue] = dict(self._metadata)
        for key, val in kwargs.items():
            if val is None or isinstance(val, (int, float, bool, str)):
                merged[str(key)] = val
        cls = type(self)
        return cls(next_val, **merged)


class Param(StubVariable):
    """Trainable parameter ``FlaxVariableProtocol`` test double."""


class BatchStat(StubVariable):
    """Batch normalization statistic ``FlaxVariableProtocol`` test double."""


class Cache(StubVariable):
    """Autoregressive cache ``FlaxVariableProtocol`` test double."""


class OptVariable(StubVariable):
    """Optimizer-wrapped variable ``FlaxVariableProtocol`` test double."""


class OptState(StubVariable):
    """Optimizer state variable ``FlaxVariableProtocol`` test double."""


class RngCount(StubVariable):
    """PRNG stream counter ``FlaxVariableProtocol`` test double."""


class RngKey(StubVariable):
    """PRNG key ``FlaxVariableProtocol`` test double."""


class StubState(Mapping[str, PyTree]):
    """Protocol-conforming hierarchical mapping matching ``FlaxStateProtocol``."""

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize a hierarchical state mapping from ``mapping``.

        Args:
            mapping: Optional initial dictionary of state entries. Defaults to None.
        """
        self._entries: dict[str, PyTree] = {}
        if mapping is not None:
            self.update(mapping)

    def __getitem__(self, key: str) -> PyTree:
        """Retrieve a state entry by key.

        Args:
            key: Top-level entry key.

        Returns:
            PyTree: Stored PyTree value.
        """
        return self._entries[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over top-level state keys.

        Returns:
            Iterator[str]: Key iterator.
        """
        return iter(self._entries)

    def __len__(self) -> int:
        """Return the number of top-level entries in this state.

        Returns:
            int: Top-level entry count.
        """
        return len(self._entries)

    def flat_state(self) -> dict[str, PyTree]:
        """Flatten nested ``FlaxStateProtocol`` mappings into dot-separated key paths.

        Returns:
            dict[str, PyTree]: Flattened path-to-leaf mapping.
        """
        flat: dict[str, PyTree] = {}
        for key, val in self._entries.items():
            if isinstance(val, FlaxStateProtocol):
                for sub_k, sub_v in val.flat_state().items():
                    flat[f"{key}.{sub_k}"] = sub_v
            else:
                flat[key] = val
        return flat

    def update(self, other: FlaxStateProtocol | Mapping[str, PyTree]) -> None:
        """Recursively update entries in-place from ``other``.

        Args:
            other: Source ``FlaxStateProtocol`` or ``Mapping`` to merge.
        """
        for key, val in other.items():
            existing = self._entries.get(str(key))
            if isinstance(existing, FlaxStateProtocol) and isinstance(
                val, (FlaxStateProtocol, Mapping)
            ):
                existing.update(val)
            else:
                self._entries[str(key)] = val


class StubFrozenDict(Mapping[str, PyTree]):
    """Protocol-conforming immutable mapping matching ``FrozenDictProtocol``."""

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize an immutable mapping test double from ``mapping``.

        Args:
            mapping: Optional initial dictionary of entries. Defaults to None.
        """
        self._entries: dict[str, PyTree] = (
            {str(k): v for k, v in mapping.items()} if mapping is not None else {}
        )

    def __getitem__(self, key: str) -> PyTree:
        """Retrieve an entry by key.

        Args:
            key: Entry key.

        Returns:
            PyTree: Stored value.
        """
        return self._entries[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over top-level mapping keys.

        Returns:
            Iterator[str]: Key iterator.
        """
        return iter(self._entries)

    def __len__(self) -> int:
        """Return the number of entries in the frozen dictionary.

        Returns:
            int: Entry count.
        """
        return len(self._entries)

    def unfreeze(self) -> dict[str, PyTree]:
        """Recursively convert this frozen dictionary into mutable ``dict`` instances.

        Returns:
            dict[str, PyTree]: Mutable nested dictionary copy.
        """
        return {
            k: (dict(v.unfreeze()) if isinstance(v, FrozenDictProtocol) else v)
            for k, v in self._entries.items()
        }

    def __eq__(self, other: StubFrozenDict | PyTree) -> bool:
        """Compare structural equality against another ``FrozenDictProtocol`` or ``Mapping``.

        Args:
            other: Candidate mapping or PyTree value.

        Returns:
            bool: ``True`` if keys and values match structurally.
        """
        if isinstance(other, (FrozenDictProtocol, Mapping)):
            return _pytree_values_equal(self._entries, dict(other.items()))
        return False


class StubModule:
    """Protocol-conforming module test double matching ``FlaxModuleProtocol``."""

    def __init__(self) -> None:
        """Initialize empty ``_variables`` and ``_children`` dictionaries."""
        self._variables: dict[str, PyTree] = {}
        self._children: dict[str, PyTree] = {}

    def register_variable(self, name: str, variable: StubVariable) -> StubVariable:
        """Register a ``StubVariable`` in ``self._variables`` and return it.

        Args:
            name: Variable attribute key.
            variable: Variable container instance.

        Returns:
            StubVariable: Registered variable container.
        """
        self._variables[name] = variable
        return variable

    def register_child(self, name: str, child: StubModule) -> StubModule:
        """Register a child ``StubModule`` in ``self._children`` and return it.

        Args:
            name: Child module attribute key.
            child: Child module instance.

        Returns:
            StubModule: Registered child module.
        """
        self._children[name] = child
        return child

    def state(self) -> StubState:
        """Extract a nested ``StubState`` containing cloned variables and child states.

        Returns:
            StubState: Extracted hierarchical ``StubState`` mapping.
        """
        return _extract_stub_state(self)


def _extract_stub_state(module: FlaxModuleProtocol) -> StubState:
    """Recursively extract a ``StubState`` from a ``FlaxModuleProtocol`` instance.

    Args:
        module: Source module exposing ``_variables`` and ``_children``.

    Returns:
        StubState: Nested ``StubState`` containing cloned variables and child states.
    """
    entries: dict[str, PyTree] = {
        str(k): (v.copy() if isinstance(v, FlaxVariableProtocol) else v)
        for k, v in module._variables.items()
    }
    for child_name, child_val in module._children.items():
        if isinstance(child_val, FlaxModuleProtocol):
            entries[str(child_name)] = _extract_stub_state(child_val)
    return StubState(entries)


def _apply_stub_state(module: FlaxModuleProtocol, state: Mapping[str, PyTree]) -> None:
    """Recursively apply state entries onto a ``FlaxModuleProtocol`` instance in-place.

    Args:
        module: Target module whose ``_variables`` and ``_children`` are updated.
        state: Nested state mapping to apply.
    """
    for key, val in state.items():
        child = module._children.get(str(key))
        if isinstance(child, FlaxModuleProtocol) and isinstance(val, (FlaxStateProtocol, Mapping)):
            _apply_stub_state(child, dict(val.items()))
        else:
            existing = module._variables.get(str(key))
            raw_val = val.value if isinstance(val, FlaxVariableProtocol) else val
            if isinstance(existing, FlaxVariableProtocol):
                existing.value = raw_val
            elif isinstance(val, FlaxVariableProtocol):
                module._variables[str(key)] = val.copy()
            else:
                module._variables[str(key)] = Param(raw_val)


class StubGraphDef:
    """Protocol-conforming module blueprint matching ``FlaxGraphDefProtocol``."""

    def __init__(self, blueprint: StubModule) -> None:
        """Capture a deep-copied structural blueprint of ``blueprint``.

        Args:
            blueprint: Source ``StubModule`` instance.
        """
        self._blueprint: StubModule = copy.deepcopy(blueprint)

    def merge(self, state: PyTree, *more_states: PyTree) -> StubModule:
        """Reconstruct a new ``StubModule`` by merging ``state`` and ``more_states``.

        Args:
            state: Primary ``StubState`` mapping matching ``self._blueprint.state()``.
            *more_states: Additional state mappings applied in order.

        Returns:
            StubModule: Reconstructed module copy.
        """
        assert isinstance(state, StubState)
        reconstructed = copy.deepcopy(self._blueprint)
        for candidate in (state, *more_states):
            if isinstance(candidate, (FlaxStateProtocol, Mapping)):
                _apply_stub_state(reconstructed, dict(candidate.items()))
        return reconstructed


def split_stub_module(module: StubModule) -> tuple[StubGraphDef, StubState]:
    """Split a ``StubModule`` into a ``(StubGraphDef, StubState)`` pair.

    Args:
        module: Module instance to split.

    Returns:
        tuple[StubGraphDef, StubState]: Blueprint ``StubGraphDef`` and extracted ``StubState``.
    """
    return StubGraphDef(module), module.state()


class StubLinear(StubModule):
    """Deterministic affine linear layer test double implementing ``FlaxModuleProtocol``."""

    def __init__(self, in_features: int, out_features: int, *, seed: int = 0) -> None:
        """Initialize deterministic ``kernel`` and ``bias`` ``Param`` variables.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.
            seed: Integer offset controlling deterministic weight initialization. Defaults to 0.
        """
        super().__init__()
        base = float(seed + 1) * 0.1
        kernel_rows = [
            [base + float(r * out_features + c) * 0.05 for c in range(out_features)]
            for r in range(in_features)
        ]
        bias_vals = [float(seed) * 0.02 + float(c) * 0.01 for c in range(out_features)]
        self.kernel: StubVariable = self.register_variable(
            "kernel",
            Param(jnp.asarray(kernel_rows, dtype=jnp.float32)),
        )
        self.bias: StubVariable = self.register_variable(
            "bias",
            Param(jnp.asarray(bias_vals, dtype=jnp.float32)),
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Compute ``x @ kernel + bias``.

        Args:
            x: Input 2D JAX array of shape ``(batch, in_features)``.

        Returns:
            jnp.ndarray: Affine output array of shape ``(batch, out_features)``.
        """
        k_val = jnp.asarray(self.kernel.value, dtype=jnp.float32)
        b_val = jnp.asarray(self.bias.value, dtype=jnp.float32)
        assert isinstance(k_val, jnp.ndarray)
        assert isinstance(b_val, jnp.ndarray)
        prod = jnp.matmul(x, k_val)
        assert isinstance(prod, jnp.ndarray)
        out = prod + b_val
        assert isinstance(out, jnp.ndarray)
        return out


class StubBatchNorm(StubModule):
    """Deterministic batch-stat normalization layer test double implementing ``FlaxModuleProtocol``."""

    def __init__(self, features: int, *, seed: int = 0) -> None:
        """Initialize ``scale``/``bias`` ``Param``s and ``mean``/``var`` ``BatchStat``s.

        Args:
            features: Feature dimension.
            seed: Deterministic initialization seed offset. Defaults to 0.
        """
        super().__init__()
        scale_init = [1.0 + float(seed) * 0.01 for _ in range(features)]
        bias_init = [0.0 for _ in range(features)]
        self.scale: StubVariable = self.register_variable(
            "scale",
            Param(jnp.asarray(scale_init, dtype=jnp.float32)),
        )
        self.bias: StubVariable = self.register_variable(
            "bias",
            Param(jnp.asarray(bias_init, dtype=jnp.float32)),
        )
        self.mean: StubVariable = self.register_variable(
            "mean",
            BatchStat(jnp.zeros((features,), dtype=jnp.float32)),
        )
        self.var: StubVariable = self.register_variable(
            "var",
            BatchStat(jnp.ones((features,), dtype=jnp.float32)),
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply scale, bias, and running mean offset to ``x``.

        Args:
            x: Input array of shape ``(batch, features)``.

        Returns:
            jnp.ndarray: Normalized array of shape ``(batch, features)``.
        """
        s_val = self.scale.value
        b_val = self.bias.value
        m_val = self.mean.value
        assert isinstance(s_val, jnp.ndarray)
        assert isinstance(b_val, jnp.ndarray)
        assert isinstance(m_val, jnp.ndarray)
        out = (x - m_val) * s_val + b_val
        assert isinstance(out, jnp.ndarray)
        return out
