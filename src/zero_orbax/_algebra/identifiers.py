"""Validated NewType domain identifiers and total smart constructors for zero-orbax."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_types import (
    Err,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    NonNegativeFloat,
    NonNegativeInt,
    Ok,
    OpName,
    PositiveInt,
    Result,
    Sha256Hex,
    SsaValueName,
    Valid,
    ValidatedShape,
    Validation,
    compute_sha256_hex,
    is_non_bool_int,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_sha256_hex,
    validate_concrete_shape,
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
    """Validate a non-boolean non-negative checkpoint step integer via Tier-0 ``parse_non_negative_int``.

    Args:
        step: Candidate training step number.
        directory: Optional base checkpoint directory label for diagnostics. Defaults to ``""``.

    Returns:
        Result[ZeroOrbaxDomainError, CheckpointStep]: ``Ok(CheckpointStep)`` or ``Err(StepDirectoryDomainFault)``.
    """
    parsed = parse_non_negative_int(step)
    if isinstance(parsed, Err):
        return Err(
            StepDirectoryDomainFault(
                step=int(step),
                directory=directory,
                detail=f"Checkpoint step must be a non-boolean non-negative integer, got {step!r}.",
            )
        )
    return Ok(CheckpointStep(int(parsed.value)))


def validate_positive_interval_steps(
    interval: int,
) -> Result[ZeroOrbaxDomainError, PositiveIntervalSteps]:
    """Validate ``CheckpointManagerOptions.save_interval_steps`` via Tier-0 ``parse_positive_int``.

    Args:
        interval: Candidate save interval step count.

    Returns:
        Result[ZeroOrbaxDomainError, PositiveIntervalSteps]: ``Ok`` or ``Err(ManagerOptionsDomainFault)``.
    """
    parsed = parse_positive_int(interval)
    if isinstance(parsed, Err):
        return Err(
            ManagerOptionsDomainFault(
                option_name="save_interval_steps",
                detail="save_interval_steps must be positive",
            )
        )
    return Ok(PositiveIntervalSteps(int(parsed.value)))


def validate_retention_count(
    max_to_keep: int,
) -> Result[ZeroOrbaxDomainError, NonNegativeRetentionCount]:
    """Validate ``CheckpointManagerOptions.max_to_keep`` via Tier-0 ``parse_non_negative_int``.

    Args:
        max_to_keep: Candidate checkpoint retention count.

    Returns:
        Result[ZeroOrbaxDomainError, NonNegativeRetentionCount]: ``Ok`` or ``Err(ManagerOptionsDomainFault)``.
    """
    parsed = parse_non_negative_int(max_to_keep)
    if isinstance(parsed, Err):
        return Err(
            ManagerOptionsDomainFault(
                option_name="max_to_keep",
                detail="Setting of `max_to_keep` must be None or non-negative.",
            )
        )
    return Ok(NonNegativeRetentionCount(int(parsed.value)))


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
    rank_res = parse_non_negative_int(host_id)
    count_res = parse_positive_int(num_hosts)
    if (
        isinstance(rank_res, Err)
        or isinstance(count_res, Err)
        or int(rank_res.value) >= int(count_res.value)
    ):
        return Err(
            ShardingTopologyDomainFault(
                host_id=int(host_id),
                num_hosts=int(num_hosts),
                detail=f"Invalid host_id={host_id} for num_hosts={num_hosts}.",
            )
        )
    return Ok((HostRank(int(rank_res.value)), HostCount(int(count_res.value))))


def validate_timeout(
    timeout: int | float,
    *,
    barrier_id: str = "future",
    label: str = "Future",
) -> Result[ZeroOrbaxDomainError, NonNegativeTimeout]:
    """Validate a non-boolean, finite, non-negative timeout duration via Tier-0 ``parse_non_negative_float``.

    Args:
        timeout: Candidate timeout in seconds.
        barrier_id: Barrier or future identifier for error metadata. Defaults to ``"future"``.
        label: Human-readable prefix (``"Future"`` or ``"Barrier"``) for upstream error parity.

    Returns:
        Result[ZeroOrbaxDomainError, NonNegativeTimeout]: ``Ok(NonNegativeTimeout)`` or ``Err``.
    """
    parsed = parse_non_negative_float(timeout)
    if isinstance(parsed, Err):
        return Err(
            BarrierTimeoutDomainFault(
                barrier_id=barrier_id,
                timeout=float(timeout),
                detail=f"{label} timeout must be non-negative, got {timeout}.",
            )
        )
    return Ok(NonNegativeTimeout(float(parsed.value)))


def validate_array_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroOrbaxDomainError], ValidatedArrayShape]:
    """Applicatively validate every dimension in ``dims`` via Tier-0 ``validate_concrete_shape``.

    Args:
        dims: Candidate sequence of integer array dimensions.
        operation: Operation context label for diagnostics. Defaults to ``"shape"``.

    Returns:
        Validation[NonEmpty[ZeroOrbaxDomainError], ValidatedArrayShape]: ``Valid`` shape or ``Invalid``.
    """
    checked = validate_concrete_shape(dims)
    if isinstance(checked, Invalid):
        raw_tuple = tuple(int(d) for d in dims)
        mapped = tuple(
            ShapeDTypeRestoreDomainFault(
                expected_shape=None,
                actual_shape=raw_tuple,
                expected_dtype=None,
                actual_dtype=None,
                detail=f"{operation}: {err.reason}",
            )
            for err in checked.errors.to_tuple()
        )
        return Invalid(NonEmpty(head=mapped[0], tail=mapped[1:]))
    return Valid(ValidatedArrayShape(tuple(checked.value)))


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
    "NonNegativeFloat",
    "NonNegativeInt",
    "NonNegativeRetentionCount",
    "NonNegativeTimeout",
    "NormalizedStorageKey",
    "OpName",
    "PositiveInt",
    "PositiveIntervalSteps",
    "ServingSignatureKey",
    "Sha256Hex",
    "SsaValueName",
    "VIRTUAL_URI_SCHEMES",
    "ValidatedArrayShape",
    "ValidatedShape",
    "compute_sha256_hex",
    "is_non_bool_int",
    "normalize_virtual_uri_key",
    "parse_non_negative_float",
    "parse_non_negative_int",
    "parse_positive_int",
    "parse_serving_signature_key",
    "parse_sha256_hex",
    "parse_storage_key",
    "validate_array_shape",
    "validate_checkpoint_step",
    "validate_concrete_shape",
    "validate_host_topology",
    "validate_positive_interval_steps",
    "validate_retention_count",
    "validate_timeout",
]
