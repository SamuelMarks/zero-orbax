"""Closed algebraic ZeroOrbaxDomainError sum type, catamorphisms, and Orbax boundary projection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, TypeVar

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_types import (
    Eq,
    Err,
    Invalid,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    Validation,
    format_ir_domain_error,
)

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class IrUpstreamDomainFault:
    """Upstream ``ml-switcheroo-ir`` domain failure embedded into ``ZeroOrbaxDomainError``.

    Attributes:
        error: Closed ``IrDomainError`` variant from ``ml-switcheroo-ir``.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamDomainFault:
    """Upstream ``ml-switcheroo-compiler`` domain failure embedded into ``ZeroOrbaxDomainError``.

    Attributes:
        error: Closed ``CompilerDomainError`` variant from ``ml-switcheroo-compiler``.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class MsgpackCodecDomainFault:
    """Binary RFC 8949 MessagePack or JSON framing, tag, or leaf type failure variant.

    Attributes:
        offset: Optional byte offset where decoding failed, or ``None`` during encoding.
        expected: Expected wire marker or PyTree node category description.
        detail: Canonical human-readable diagnostic message.
        is_unsupported_type: Whether this fault represents an unserializable runtime Python type.
    """

    offset: int | None
    expected: str
    detail: str
    is_unsupported_type: bool = False


@dataclass(frozen=True, slots=True)
class StoragePathDomainFault:
    """Local or virtual file-system path missing, collision, or key parse failure variant.

    Attributes:
        path: Normalized or raw target path/URI string.
        operation: Storage operation name (e.g. ``"read"``, ``"save_pytree"``, ``"load"``).
        is_missing: ``True`` when a required file/artifact does not exist (projects to ``FileNotFoundError``).
        detail: Canonical human-readable diagnostic message.
    """

    path: str
    operation: str
    is_missing: bool
    detail: str


@dataclass(frozen=True, slots=True)
class StepDirectoryDomainFault:
    """Missing, unparseable, or read-only checkpoint step directory failure variant.

    Attributes:
        step: Optional target step number associated with the failure.
        directory: Checkpoint directory path representation.
        detail: Canonical human-readable diagnostic message.
    """

    step: int | None
    directory: str
    detail: str


@dataclass(frozen=True, slots=True)
class ManagerOptionsDomainFault:
    """Invalid or contradictory ``CheckpointManagerOptions`` configuration failure variant.

    Attributes:
        option_name: Name of the offending option field or option pair.
        detail: Canonical upstream Orbax ``CheckpointManagerOptions`` diagnostic string.
    """

    option_name: str
    detail: str


@dataclass(frozen=True, slots=True)
class HandlerRegistryDomainFault:
    """Duplicate or unresolved ``CheckpointHandlerRegistry`` registration failure variant.

    Attributes:
        item_name: Optional item name key in the registry.
        args_type: Optional ``CheckpointArgs`` class name in the registry.
        detail: Canonical human-readable diagnostic message.
    """

    item_name: str | None
    args_type: str | None
    detail: str


@dataclass(frozen=True, slots=True)
class ShapeDTypeRestoreDomainFault:
    """Strict tensor shape, global shape, or element dtype restoration mismatch variant.

    Attributes:
        expected_shape: Expected array shape tuple when constrained, else ``None``.
        actual_shape: Observed array shape tuple when available, else ``None``.
        expected_dtype: Expected element dtype string when constrained, else ``None``.
        actual_dtype: Observed element dtype string when available, else ``None``.
        detail: Canonical human-readable diagnostic message.
    """

    expected_shape: tuple[int, ...] | None
    actual_shape: tuple[int, ...] | None
    expected_dtype: str | None
    actual_dtype: str | None
    detail: str


@dataclass(frozen=True, slots=True)
class ShardingTopologyDomainFault:
    """Invalid host rank, host count, or mesh sharding coordinate failure variant.

    Attributes:
        host_id: Requested zero-based host shard index.
        num_hosts: Configured total host count across the mesh.
        detail: Canonical human-readable diagnostic message.
    """

    host_id: int
    num_hosts: int
    detail: str


@dataclass(frozen=True, slots=True)
class BarrierTimeoutDomainFault:
    """Negative or non-finite timeout on ``BarrierSync.wait`` or ``Future.result`` variant.

    Attributes:
        barrier_id: Synchronization barrier identifier or ``"future"``.
        timeout: Offending timeout value in seconds.
        detail: Canonical human-readable diagnostic message.
    """

    barrier_id: str
    timeout: float
    detail: str


@dataclass(frozen=True, slots=True)
class ExportSignatureDomainFault:
    """Unresolved or ambiguous ``orbax.export.ServingConfig`` method/signature key variant.

    Attributes:
        signature_key: Serving signature identifier being bound or parsed.
        method_key: Optional ``JaxModule`` method key requested by ``ServingConfig``.
        detail: Canonical human-readable diagnostic message.
    """

    signature_key: str
    method_key: str | None
    detail: str


@dataclass(frozen=True, slots=True)
class TreeMergeDomainFault:
    """Non-dictionary positional operand passed to ``merge_trees`` failure variant.

    Attributes:
        actual_type: Runtime type name of the non-dictionary operand.
        detail: Canonical human-readable diagnostic message.
    """

    actual_type: str
    detail: str


@dataclass(frozen=True, slots=True)
class BatchZeroOrbaxFault:
    """Non-empty applicative batch of ``ZeroOrbaxDomainError`` faults lifted into ``Result``.

    Attributes:
        errors: Non-empty collection of constituent ``ZeroOrbaxDomainError`` values.
    """

    errors: NonEmpty[ZeroOrbaxDomainError]


ZeroOrbaxDomainError: TypeAlias = (
    IrUpstreamDomainFault
    | CompilerUpstreamDomainFault
    | MsgpackCodecDomainFault
    | StoragePathDomainFault
    | StepDirectoryDomainFault
    | ManagerOptionsDomainFault
    | HandlerRegistryDomainFault
    | ShapeDTypeRestoreDomainFault
    | ShardingTopologyDomainFault
    | BarrierTimeoutDomainFault
    | ExportSignatureDomainFault
    | TreeMergeDomainFault
    | BatchZeroOrbaxFault
)


def fold_zero_orbax_error(
    err: ZeroOrbaxDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_codec: Callable[[MsgpackCodecDomainFault], _R],
    on_storage: Callable[[StoragePathDomainFault], _R],
    on_step: Callable[[StepDirectoryDomainFault], _R],
    on_options: Callable[[ManagerOptionsDomainFault], _R],
    on_registry: Callable[[HandlerRegistryDomainFault], _R],
    on_shape_dtype: Callable[[ShapeDTypeRestoreDomainFault], _R],
    on_sharding: Callable[[ShardingTopologyDomainFault], _R],
    on_timeout: Callable[[BarrierTimeoutDomainFault], _R],
    on_export: Callable[[ExportSignatureDomainFault], _R],
    on_tree_merge: Callable[[TreeMergeDomainFault], _R],
    on_batch: Callable[[BatchZeroOrbaxFault], _R],
) -> _R:
    """Exhaustively fold a closed ``ZeroOrbaxDomainError`` value into ``_R``.

    Static union exhaustiveness is checked by narrowing the first twelve variants and passing
    the remaining statically narrowed ``BatchZeroOrbaxFault`` directly to ``on_batch``.

    Args:
        err: Closed ``ZeroOrbaxDomainError`` value to fold.
        on_ir: Eliminator for ``IrUpstreamDomainFault``.
        on_compiler: Eliminator for ``CompilerUpstreamDomainFault``.
        on_codec: Eliminator for ``MsgpackCodecDomainFault``.
        on_storage: Eliminator for ``StoragePathDomainFault``.
        on_step: Eliminator for ``StepDirectoryDomainFault``.
        on_options: Eliminator for ``ManagerOptionsDomainFault``.
        on_registry: Eliminator for ``HandlerRegistryDomainFault``.
        on_shape_dtype: Eliminator for ``ShapeDTypeRestoreDomainFault``.
        on_sharding: Eliminator for ``ShardingTopologyDomainFault``.
        on_timeout: Eliminator for ``BarrierTimeoutDomainFault``.
        on_export: Eliminator for ``ExportSignatureDomainFault``.
        on_tree_merge: Eliminator for ``TreeMergeDomainFault``.
        on_batch: Eliminator for ``BatchZeroOrbaxFault``.

    Returns:
        _R: Value produced by the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, MsgpackCodecDomainFault):
        return on_codec(err)
    if isinstance(err, StoragePathDomainFault):
        return on_storage(err)
    if isinstance(err, StepDirectoryDomainFault):
        return on_step(err)
    if isinstance(err, ManagerOptionsDomainFault):
        return on_options(err)
    if isinstance(err, HandlerRegistryDomainFault):
        return on_registry(err)
    if isinstance(err, ShapeDTypeRestoreDomainFault):
        return on_shape_dtype(err)
    if isinstance(err, ShardingTopologyDomainFault):
        return on_sharding(err)
    if isinstance(err, BarrierTimeoutDomainFault):
        return on_timeout(err)
    if isinstance(err, ExportSignatureDomainFault):
        return on_export(err)
    if isinstance(err, TreeMergeDomainFault):
        return on_tree_merge(err)
    return on_batch(err)


def format_zero_orbax_error(err: ZeroOrbaxDomainError) -> str:
    """Render any ``ZeroOrbaxDomainError`` variant into a deterministic diagnostic string.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        str: Formatted diagnostic string.
    """
    return fold_zero_orbax_error(
        err,
        on_ir=lambda f: f"IrUpstreamDomainFault({format_ir_domain_error(f.error)})",
        on_compiler=lambda f: (
            f"CompilerUpstreamDomainFault({format_compiler_domain_error(f.error)})"
        ),
        on_codec=lambda f: f.detail,
        on_storage=lambda f: f.detail,
        on_step=lambda f: f.detail,
        on_options=lambda f: f.detail,
        on_registry=lambda f: f.detail,
        on_shape_dtype=lambda f: f.detail,
        on_sharding=lambda f: f.detail,
        on_timeout=lambda f: f.detail,
        on_export=lambda f: f.detail,
        on_tree_merge=lambda f: f.detail,
        on_batch=lambda f: " | ".join(format_zero_orbax_error(sub) for sub in f.errors.to_tuple()),
    )


def to_orbax_exception(err: ZeroOrbaxDomainError) -> Exception:
    """Project a pure ``ZeroOrbaxDomainError`` onto an upstream-compatible Python exception.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Exception: Instantiated Python exception (``FileNotFoundError``, ``TypeError``, or ``ValueError``).
    """
    return fold_zero_orbax_error(
        err,
        on_ir=lambda f: ValueError(format_zero_orbax_error(f)),
        on_compiler=lambda f: ValueError(format_zero_orbax_error(f)),
        on_codec=lambda f: TypeError(f.detail) if f.is_unsupported_type else ValueError(f.detail),
        on_storage=lambda f: FileNotFoundError(f.detail) if f.is_missing else ValueError(f.detail),
        on_step=lambda f: ValueError(f.detail),
        on_options=lambda f: ValueError(f.detail),
        on_registry=lambda f: ValueError(f.detail),
        on_shape_dtype=lambda f: ValueError(f.detail),
        on_sharding=lambda f: ValueError(f.detail),
        on_timeout=lambda f: ValueError(f.detail),
        on_export=lambda f: ValueError(f.detail),
        on_tree_merge=lambda f: TypeError(f.detail),
        on_batch=lambda f: to_orbax_exception(f.errors.head),
    )


def raise_orbax_domain_error(err: ZeroOrbaxDomainError) -> NoReturn:
    """Project ``err`` onto an upstream-compatible Python exception and raise it unconditionally.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        NoReturn: Never returns because the projected exception is always raised.

    Raises:
        Exception: Upstream-compatible Python exception projected from ``err``.
    """
    raise to_orbax_exception(err)


def raise_orbax_boundary(res: Result[ZeroOrbaxDomainError, _T]) -> _T:
    """Unwrap an ``Ok`` outcome or raise the projected Orbax boundary exception on ``Err``.

    Args:
        res: Pure ``Result[ZeroOrbaxDomainError, _T]`` computation outcome.

    Returns:
        _T: Unwrapped ``Ok`` value.

    Raises:
        Exception: Upstream-compatible exception projected from ``res.error``.
    """
    if isinstance(res, Err):
        raise_orbax_domain_error(res.error)
    return res.value


def raise_orbax_validation_boundary(
    val: Validation[NonEmpty[ZeroOrbaxDomainError], _T],
) -> _T:
    """Unwrap a ``Valid`` outcome or raise the projected Orbax boundary exception on ``Invalid``.

    Args:
        val: Pure ``Validation[NonEmpty[ZeroOrbaxDomainError], _T]`` computation outcome.

    Returns:
        _T: Unwrapped ``Valid`` value.

    Raises:
        Exception: Upstream-compatible exception projected from ``val.errors``.
    """
    if isinstance(val, Invalid):
        raise_orbax_domain_error(BatchZeroOrbaxFault(errors=val.errors))
    return val.value


ZeroOrbaxError: TypeAlias = ZeroOrbaxDomainError

ZERO_ORBAX_ERROR_EQ: Eq[ZeroOrbaxDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_ORBAX_ERROR_PRETTY: Pretty[ZeroOrbaxDomainError] = Pretty(render=format_zero_orbax_error)

__all__ = [
    "BarrierTimeoutDomainFault",
    "BatchZeroOrbaxFault",
    "CompilerUpstreamDomainFault",
    "ExportSignatureDomainFault",
    "HandlerRegistryDomainFault",
    "IrUpstreamDomainFault",
    "ManagerOptionsDomainFault",
    "MsgpackCodecDomainFault",
    "ShapeDTypeRestoreDomainFault",
    "ShardingTopologyDomainFault",
    "StepDirectoryDomainFault",
    "StoragePathDomainFault",
    "TreeMergeDomainFault",
    "ZERO_ORBAX_ERROR_EQ",
    "ZERO_ORBAX_ERROR_PRETTY",
    "ZeroOrbaxDomainError",
    "ZeroOrbaxError",
    "fold_zero_orbax_error",
    "format_zero_orbax_error",
    "raise_orbax_boundary",
    "raise_orbax_domain_error",
    "raise_orbax_validation_boundary",
    "to_orbax_exception",
]
