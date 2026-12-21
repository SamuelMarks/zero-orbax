"""Immutable and strongly typed domain records shared across zero_orbax._algebra and zero_orbax.core."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from ml_switcheroo_types import (
    SHARDING_LATTICE,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    Device,
    DeviceType,
    DType,
    LogicalMesh,
    PartitionSpec,
    PyTreeNodeTypeclass,
    ShardingLatticeElem,
    TensorSpec,
    TreeDef,
)
from zero_jax import tree_util as jax_tree_util

from zero_orbax.types import GraphProtocol, PyTree


class SerializedArray:
    """Strongly typed array representation preserving ``shape``, ``dtype``, and ``tobytes()``."""

    def __init__(
        self,
        data: PyTree,
        shape: tuple[int, ...],
        dtype: str = "float32",
        raw_bytes: bytes = b"",
    ) -> None:
        """Initialize a ``SerializedArray``.

        Args:
            data: Nested Python list or scalar data.
            shape: Tuple of integer dimensions.
            dtype: Data type string identifier. Defaults to ``"float32"``.
            raw_bytes: Optional raw byte representation. Defaults to ``b""``.
        """
        self._data: PyTree = data
        self._shape: tuple[int, ...] = shape
        self._dtype: str = dtype
        self._raw_bytes: bytes = raw_bytes

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape dimensions of the array.

        Returns:
            tuple[int, ...]: Array shape tuple.
        """
        return self._shape

    @property
    def dtype(self) -> str:
        """Return the element data type string.

        Returns:
            str: Data type identifier.
        """
        return self._dtype

    @property
    def ndim(self) -> int:
        """Return the number of dimensions of the array.

        Returns:
            int: Number of array dimensions.
        """
        return len(self._shape)

    @property
    def size(self) -> int:
        """Return the total number of elements in the array.

        Returns:
            int: Total element count.
        """
        total = 1
        for dim in self._shape:
            total *= dim
        return total

    def tolist(self) -> PyTree:
        """Return the underlying nested list or scalar representation.

        Returns:
            PyTree: Nested list or scalar data.
        """
        return self._data

    def tobytes(self) -> bytes:
        """Return the raw byte payload of the array.

        Returns:
            bytes: Raw bytes.
        """
        return self._raw_bytes

    def __repr__(self) -> str:
        """Render a deterministic string representation of this ``SerializedArray``.

        Returns:
            str: Formatted summary including ``shape`` and ``dtype``.
        """
        return f"SerializedArray(shape={self._shape}, dtype={self._dtype!r}, data={self._data!r})"

    def __hash__(self) -> int:
        """Compute a deterministic hash from ``shape``, ``dtype``, and ``repr(data)``.

        Returns:
            int: Structural hash value.
        """
        return hash((self._shape, self._dtype, repr(self._data), self._raw_bytes))

    def __eq__(self, other: SerializedArray | PyTree) -> bool:
        """Compare equality against another ``SerializedArray`` or Python sequence.

        Args:
            other: Other array or PyTree value to compare.

        Returns:
            bool: ``True`` if shape, dtype, and data match.
        """
        if isinstance(other, SerializedArray):
            return bool(
                self._shape == other._shape
                and self._dtype == other._dtype
                and self._data == other._data
            )
        return bool(self._data == other)


jax_tree_util.register_static(SerializedArray)


@dataclasses.dataclass(eq=False)
class ReconstructedGraphNode:
    """Concrete implementation of ``GraphProtocol`` reconstructed during MessagePack decoding.

    Attributes:
        name: Graph identifier name.
        inputs: List of input tensor names.
        outputs: List of output tensor names.
    """

    name: str
    inputs: list[str]
    outputs: list[str]

    def __eq__(self, other: ReconstructedGraphNode | PyTree) -> bool:
        """Compare equality against another ``GraphProtocol`` or dictionary representation.

        Args:
            other: ``GraphProtocol`` instance or dictionary to compare against.

        Returns:
            bool: ``True`` if ``name``, ``inputs``, and ``outputs`` match.
        """
        if isinstance(other, GraphProtocol):
            return (
                self.name == other.name
                and self.inputs == other.inputs
                and self.outputs == other.outputs
            )
        if isinstance(other, Mapping):
            return bool(
                other.get("name") == self.name
                and other.get("inputs") == self.inputs
                and other.get("outputs") == self.outputs
            )
        return False


@dataclasses.dataclass(frozen=True, slots=True)
class OrbaxDevice:
    """Immutable device placement descriptor for ``zero_orbax`` dialect contracts.

    Attributes:
        platform: Lowercase compute platform identifier (``"cpu"``, ``"gpu"``, or ``"tpu"``).
        id: Non-negative device ordinal index.
    """

    platform: str = "cpu"
    id: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedArtifactRecord:
    """Immutable typed record backing ``orbax.export.ExportManager`` serialization.

    Attributes:
        export_version: Export format identifier (e.g. ``"TF_SAVEDMODEL"``).
        trainable: Boolean or PyTree boolean mask of trainable parameters.
        signature_keys: Sorted tuple of exported serving signature keys.
        params: Exported model parameter PyTree.
        save_options: Optional save options PyTree payload.
    """

    export_version: str
    trainable: bool | PyTree
    signature_keys: tuple[str, ...]
    params: PyTree
    save_options: PyTree = None

    def to_payload_dict(self) -> dict[str, PyTree]:
        """Project this immutable export record into the canonical Orbax payload dictionary.

        Returns:
            dict[str, PyTree]: Dictionary containing ``export_version``, ``trainable``,
                ``signature_keys``, ``params``, and ``save_options``.
        """
        return {
            "export_version": self.export_version,
            "trainable": self.trainable,
            "signature_keys": list(self.signature_keys),
            "params": self.params,
            "save_options": self.save_options,
        }


__all__ = [
    "DType",
    "Device",
    "DeviceType",
    "ExportedArtifactRecord",
    "LogicalMesh",
    "OrbaxDevice",
    "PartitionSpec",
    "PyTreeNodeTypeclass",
    "ReconstructedGraphNode",
    "SHARDING_LATTICE",
    "SerializedArray",
    "ShardingLatticeElem",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "TensorSpec",
    "TreeDef",
]
