"""Validated NewType domain identifiers and total smart constructors for zero-orbax."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Err,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Result,
    SsaValueName,
    Valid,
    Validation,
    is_non_bool_int,
)

from zero_orbax._algebra.errors import (
    BarrierTimeoutDomainFault,
    ExportSignatureDomainFault,
    ManagerOptionsDomainFault,
    ShapeDTypeRestoreDomainFault,
    ShardingTopologyDomainFault,
    StepDirectoryDomainFault,
    StoragePathDomainFault,
    ZeroOrbaxDomainError,
)

CheckpointStep = NewType("CheckpointStep", int)
PositiveIntervalSteps = NewType("PositiveIntervalSteps", int)
NonNegativeRetentionCount = NewType("NonNegativeRetentionCount", int)
HostRank = NewType("HostRank", int)
HostCount = NewType("HostCount", int)
NonNegativeTimeout = NewType("NonNegativeTimeout", float)
NormalizedStorageKey = NewType("NormalizedStorageKey", str)
ValidatedArrayShape = NewType("ValidatedArrayShape", tuple[int, ...])
ServingSignatureKey = NewType("ServingSignatureKey", str)

VIRTUAL_URI_SCHEMES: tuple[str, ...] = ("gs://", "s3://", "memory://")


def normalize_virtual_uri_key(raw: str) -> str:
    """Collapse duplicate slashes and strip trailing slashes on local paths and virtual URIs.

    Args:
        raw: Candidate local path or virtual URI (``gs://``, ``s3://``, ``memory://``).

    Returns:
        str: Canonical normalized storage key string.
    """
    for scheme in VIRTUAL_URI_SCHEMES:
        if raw.startswith(scheme):
            rest = raw[len(scheme) :]
            parts = [p for p in rest.split("/") if p]
            return scheme + "/".join(parts)
    return raw.rstrip("/") if raw != "/" else raw


def parse_storage_key(
    raw: str,
    operation: str = "storage",
) -> Result[ZeroOrbaxDomainError, NormalizedStorageKey]:
    """Validate and normalize a non-empty filesystem path or virtual URI storage key.

    Args:
        raw: Raw path or URI string.
        operation: Storage operation name for error diagnostics. Defaults to ``"storage"``.

    Returns:
        Result[ZeroOrbaxDomainError, NormalizedStorageKey]: ``Ok`` normalized key or ``Err``.
    """
    stripped = raw.strip()
    if not stripped:
        return Err(
            StoragePathDomainFault(
                path=raw,
                operation=operation,
                is_missing=False,
                detail=f"Storage path for '{operation}' must be non-empty.",
            )
        )
    return Ok(NormalizedStorageKey(normalize_virtual_uri_key(stripped)))


def validate_checkpoint_step(
    step: int,
    directory: str = "",
) -> Result[ZeroOrbaxDomainError, CheckpointStep]:
    """Validate a non-boolean non-negative checkpoint step integer.

    Args:
        step: Candidate training step number.
        directory: Optional base checkpoint directory label for diagnostics. Defaults to ``""``.

    Returns:
        Result[ZeroOrbaxDomainError, CheckpointStep]: ``Ok(CheckpointStep)`` or ``Err(StepDirectoryDomainFault)``.
    """
    if not is_non_bool_int(step) or step < 0:
        return Err(
            StepDirectoryDomainFault(
                step=int(step),
                directory=directory,
                detail=f"Checkpoint step must be a non-boolean non-negative integer, got {step!r}.",
            )
        )
    return Ok(CheckpointStep(step))


def validate_positive_interval_steps(
    interval: int,
) -> Result[ZeroOrbaxDomainError, PositiveIntervalSteps]:
    """Validate ``CheckpointManagerOptions.save_interval_steps`` as a strictly positive non-boolean int.

    Args:
        interval: Candidate save interval step count.

    Returns:
        Result[ZeroOrbaxDomainError, PositiveIntervalSteps]: ``Ok`` or ``Err(ManagerOptionsDomainFault)``.
    """
    if not is_non_bool_int(interval) or interval <= 0:
        return Err(
            ManagerOptionsDomainFault(
                option_name="save_interval_steps",
                detail="save_interval_steps must be positive",
            )
        )
    return Ok(PositiveIntervalSteps(interval))


def validate_retention_count(
    max_to_keep: int,
) -> Result[ZeroOrbaxDomainError, NonNegativeRetentionCount]:
    """Validate ``CheckpointManagerOptions.max_to_keep`` as a non-boolean non-negative integer.

    Args:
        max_to_keep: Candidate checkpoint retention count.

    Returns:
        Result[ZeroOrbaxDomainError, NonNegativeRetentionCount]: ``Ok`` or ``Err(ManagerOptionsDomainFault)``.
    """
    if not is_non_bool_int(max_to_keep) or max_to_keep < 0:
        return Err(
            ManagerOptionsDomainFault(
                option_name="max_to_keep",
                detail="Setting of `max_to_keep` must be None or non-negative.",
            )
        )
    return Ok(NonNegativeRetentionCount(max_to_keep))


def validate_host_topology(
    host_id: int,
    num_hosts: int,
) -> Result[ZeroOrbaxDomainError, tuple[HostRank, HostCount]]:
    """Validate ``(host_id, num_hosts)`` satisfies ``0 <= host_id < num_hosts`` and rejects booleans.

    Args:
        host_id: Zero-based host shard rank.
        num_hosts: Strictly positive total host count.

    Returns:
        Result[ZeroOrbaxDomainError, tuple[HostRank, HostCount]]: ``Ok((HostRank, HostCount))`` or ``Err``.
    """
    if (
        not is_non_bool_int(host_id)
        or not is_non_bool_int(num_hosts)
        or num_hosts <= 0
        or host_id < 0
        or host_id >= num_hosts
    ):
        return Err(
            ShardingTopologyDomainFault(
                host_id=int(host_id),
                num_hosts=int(num_hosts),
                detail=f"Invalid host_id={host_id} for num_hosts={num_hosts}.",
            )
        )
    return Ok((HostRank(host_id), HostCount(num_hosts)))


def validate_timeout(
    timeout: int | float,
    *,
    barrier_id: str = "future",
    label: str = "Future",
) -> Result[ZeroOrbaxDomainError, NonNegativeTimeout]:
    """Validate a non-boolean, finite, non-negative timeout duration in seconds.

    Args:
        timeout: Candidate timeout in seconds.
        barrier_id: Barrier or future identifier for error metadata. Defaults to ``"future"``.
        label: Human-readable prefix (``"Future"`` or ``"Barrier"``) for upstream error parity.

    Returns:
        Result[ZeroOrbaxDomainError, NonNegativeTimeout]: ``Ok(NonNegativeTimeout)`` or ``Err``.
    """
    fval = float(timeout)
    if isinstance(timeout, bool) or not math.isfinite(fval) or fval < 0.0:
        return Err(
            BarrierTimeoutDomainFault(
                barrier_id=barrier_id,
                timeout=fval,
                detail=f"{label} timeout must be non-negative, got {timeout}.",
            )
        )
    return Ok(NonNegativeTimeout(fval))


def validate_array_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroOrbaxDomainError], ValidatedArrayShape]:
    """Applicatively validate every dimension in ``dims``, accumulating all faults into ``NonEmpty``.

    Args:
        dims: Candidate sequence of integer array dimensions.
        operation: Operation context label for diagnostics. Defaults to ``"shape"``.

    Returns:
        Validation[NonEmpty[ZeroOrbaxDomainError], ValidatedArrayShape]: ``Valid`` shape or ``Invalid``.
    """
    faults: list[ZeroOrbaxDomainError] = []
    cleaned: list[int] = []
    raw_tuple = tuple(int(d) for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim):
            faults.append(
                ShapeDTypeRestoreDomainFault(
                    expected_shape=None,
                    actual_shape=raw_tuple,
                    expected_dtype=None,
                    actual_dtype=None,
                    detail=f"{operation}: dimension[{idx}] must be a non-boolean int, got {dim!r}.",
                )
            )
        elif dim < 0:
            faults.append(
                ShapeDTypeRestoreDomainFault(
                    expected_shape=None,
                    actual_shape=raw_tuple,
                    expected_dtype=None,
                    actual_dtype=None,
                    detail=f"{operation}: dimension[{idx}] must be >= 0, got {dim}.",
                )
            )
        else:
            cleaned.append(dim)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedArrayShape(tuple(cleaned)))


def parse_serving_signature_key(
    raw: str,
) -> Result[ZeroOrbaxDomainError, ServingSignatureKey]:
    """Validate a non-empty ``orbax.export.ServingConfig`` signature key identifier.

    Args:
        raw: Candidate signature key string.

    Returns:
        Result[ZeroOrbaxDomainError, ServingSignatureKey]: ``Ok(ServingSignatureKey)`` or ``Err``.
    """
    cleaned = raw.strip()
    if not cleaned:
        return Err(
            ExportSignatureDomainFault(
                signature_key=raw,
                method_key=None,
                detail="ServingConfig.signature_key must be a non-empty string.",
            )
        )
    return Ok(ServingSignatureKey(cleaned))


__all__ = [
    "CheckpointStep",
    "HostCount",
    "HostRank",
    "MeshAxisName",
    "NodeId",
    "NonNegativeRetentionCount",
    "NonNegativeTimeout",
    "NormalizedStorageKey",
    "OpName",
    "PositiveIntervalSteps",
    "ServingSignatureKey",
    "SsaValueName",
    "VIRTUAL_URI_SCHEMES",
    "ValidatedArrayShape",
    "normalize_virtual_uri_key",
    "parse_serving_signature_key",
    "parse_storage_key",
    "validate_array_shape",
    "validate_checkpoint_step",
    "validate_host_topology",
    "validate_positive_interval_steps",
    "validate_retention_count",
    "validate_timeout",
]
