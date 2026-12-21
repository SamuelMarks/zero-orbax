"""ml-switcheroo-compiler v0.0.5 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-orbax."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.errors import CompilerDomainError, InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.ops import add as _compiler_add
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul
from ml_switcheroo_compiler.ops.random_stateless import stateless_split as _stateless_split
from ml_switcheroo_types import (
    DEVICE_STR_CODEC,
    DTYPE_STR_CODEC,
    SHARDING_LATTICE,
    Codec,
    CodecError,
    Device,
    DeviceType,
    DType,
    Eq,
    Err,
    LogicalMesh,
    NonEmpty,
    Ok,
    PartitionSpec,
    Result,
    ShardingLatticeElem,
    SpatialLayout,
    StateParadigm,
    TensorSpec,
    TreeDef,
    Validation,
    parse_dtype_result,
)
from zero_jax import numpy as jnp

from zero_orbax._algebra.records import OrbaxDevice, SerializedArray
from zero_orbax.types import PyTree, array_to_nested_list

CompilerDType = DType

CANONICAL_ORBAX_DTYPE_MAP: dict[str, CompilerDType] = {
    "float64": CompilerDType.float64,
    "float32": CompilerDType.float32,
    "float16": CompilerDType.float16,
    "bfloat16": CompilerDType.bfloat16,
    "complex64": CompilerDType.complex64,
    "complex128": CompilerDType.complex128,
    "int64": CompilerDType.int64,
    "int32": CompilerDType.int32,
    "int16": CompilerDType.int16,
    "int8": CompilerDType.int8,
    "uint64": CompilerDType.uint64,
    "uint32": CompilerDType.uint32,
    "uint16": CompilerDType.uint16,
    "uint8": CompilerDType.uint8,
    "bool": CompilerDType.bool,
}

SUPPORTED_ORBAX_PLATFORMS: frozenset[str] = frozenset({"cpu", "gpu", "tpu"})


@dataclass(frozen=True, slots=True)
class PureCheckpointedModule:
    """Pure functional PyTree checkpointed module witnessing ``StateParadigm.PURE_PYTREE``.

    Attributes:
        params: Immutable mapping of trainable checkpointed parameter tensors.
        buffers: Immutable mapping of non-trainable checkpointed state buffers.
        forward_fn: Pure forward transition function ``(params, buffers, inputs) -> Result[..., (out, new_buffers)]``.
    """

    params: dict[str, CompilerTensor]
    buffers: dict[str, CompilerTensor]
    forward_fn: PureForwardFn


def resolve_orbax_compiler_dtype_result(
    dtype_str: str,
) -> Result[CompilerDomainError, CompilerDType]:
    """Parse a string dtype name into a supported numeric ``CompilerDType`` over ``Result``.

    Args:
        dtype_str: Raw dtype string (e.g. ``"float32"`` or ``"DType.int32"``).

    Returns:
        Result[CompilerDomainError, CompilerDType]: ``Ok(CompilerDType)`` or ``Err(InvariantViolationFault)``.
    """
    parsed = parse_dtype_result(dtype_str)
    if isinstance(parsed, Err) or parsed.value.value not in CANONICAL_ORBAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.dtype",
                invariant="supported_orbax_dtype",
                context=f"Unsupported Orbax array dtype: {dtype_str!r}",
            )
        )
    return Ok(CANONICAL_ORBAX_DTYPE_MAP[parsed.value.value])


def _serialized_array_to_compiler_tensor(
    arr: SerializedArray,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Lift a ``SerializedArray`` into a canonical ``ml_switcheroo_compiler.Tensor``.

    Args:
        arr: Checkpointed ``SerializedArray`` instance.

    Returns:
        Result[CompilerDomainError, CompilerTensor]: ``Ok(CompilerTensor)`` or ``Err``.
    """
    dt_res = resolve_orbax_compiler_dtype_result(arr.dtype)
    if isinstance(dt_res, Err):
        return dt_res
    raw = arr.tolist()
    if not isinstance(raw, (int, float, bool, complex, list, tuple)):
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.tensor_iso",
                invariant="numeric_nested_data",
                context=f"Unsupported SerializedArray payload type: {type(raw).__name__}",
            )
        )
    built = ensure_tensor(_compiler_array(raw, dtype=dt_res.value))
    if built.shape != arr.shape:
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.tensor_iso",
                invariant="shape_consistency",
                context=f"SerializedArray shape {arr.shape} did not match data shape {built.shape}",
            )
        )
    return Ok(built)


def _compiler_tensor_to_serialized_array(
    tensor: CompilerTensor,
) -> Result[CompilerDomainError, SerializedArray]:
    """Project a canonical ``ml_switcheroo_compiler.Tensor`` into a ``SerializedArray``.

    Args:
        tensor: Compiler ``Tensor`` instance.

    Returns:
        Result[CompilerDomainError, SerializedArray]: ``Ok(SerializedArray)`` or ``Err``.
    """
    dt_val = tensor.dtype.value
    if dt_val not in CANONICAL_ORBAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.tensor_iso",
                invariant="supported_compiler_tensor_dtype",
                context=f"Unsupported compiler Tensor dtype {dt_val!r} for SerializedArray",
            )
        )
    nested: PyTree = array_to_nested_list(tensor)
    return Ok(SerializedArray(data=nested, shape=tensor.shape, dtype=dt_val))


SERIALIZED_ARRAY_TENSOR_ISO: CheckedIso[SerializedArray, CompilerTensor] = CheckedIso(
    to_target=_serialized_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_serialized_array,
)


def _jax_array_to_compiler_tensor(
    arr: jnp.ndarray,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Lift a ``zero_jax.numpy.ndarray`` into a canonical ``ml_switcheroo_compiler.Tensor``.

    Args:
        arr: ``zero_jax.numpy.ndarray`` instance.

    Returns:
        Result[CompilerDomainError, CompilerTensor]: ``Ok(CompilerTensor)`` or ``Err``.
    """
    dt_res = resolve_orbax_compiler_dtype_result(str(arr.dtype))
    if isinstance(dt_res, Err):
        return dt_res
    return Ok(ensure_tensor(_compiler_array(arr.tolist(), dtype=dt_res.value)))


def _compiler_tensor_to_jax_array(
    tensor: CompilerTensor,
) -> Result[CompilerDomainError, jnp.ndarray]:
    """Project a canonical ``ml_switcheroo_compiler.Tensor`` into a ``zero_jax.numpy.ndarray``.

    Args:
        tensor: Compiler ``Tensor`` instance.

    Returns:
        Result[CompilerDomainError, jnp.ndarray]: ``Ok(jnp.ndarray)`` or ``Err``.
    """
    dt_val = tensor.dtype.value
    if dt_val not in CANONICAL_ORBAX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.jax_array_iso",
                invariant="supported_compiler_tensor_dtype",
                context=f"Unsupported compiler Tensor dtype {dt_val!r} for jnp.ndarray",
            )
        )
    return Ok(jnp.ndarray(tensor))


JAX_ARRAY_TENSOR_ISO: CheckedIso[jnp.ndarray, CompilerTensor] = CheckedIso(
    to_target=_jax_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_jax_array,
)


def _encode_orbax_dtype(dtype_name: str) -> CompilerDType:
    """Encode a canonical ``zero_orbax`` dtype string into ``CompilerDType``.

    Args:
        dtype_name: Canonical lowercase dtype name (e.g. ``"float32"``).

    Returns:
        CompilerDType: Corresponding compiler ``DType`` enum member.
    """
    normalized = dtype_name.strip().lower().removeprefix("dtype.")
    return CANONICAL_ORBAX_DTYPE_MAP.get(normalized, CompilerDType.float32)


def _decode_orbax_dtype(wire_dtype: CompilerDType) -> Result[CodecError, str]:
    """Decode a ``CompilerDType`` wire enum into a canonical ``zero_orbax`` dtype string.

    Args:
        wire_dtype: Compiler ``DType`` enum value.

    Returns:
        Result[CodecError, str]: ``Ok`` canonical dtype string or ``Err(CodecError)``.
    """
    if wire_dtype.value not in CANONICAL_ORBAX_DTYPE_MAP:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported Orbax numeric DType",
                actual_description=str(wire_dtype.value),
                message=f"Unsupported Orbax dtype {wire_dtype.value!r}",
            )
        )
    return Ok(str(wire_dtype.value))


ZERO_ORBAX_DTYPE_CODEC: Codec[CompilerDType, str] = Codec(
    encode=_encode_orbax_dtype,
    decode=_decode_orbax_dtype,
)


def _encode_orbax_device(dev: OrbaxDevice) -> CompilerDevice:
    """Encode an ``OrbaxDevice`` into ``ml_switcheroo_compiler.core.device.Device``.

    Args:
        dev: Frontend ``OrbaxDevice`` instance.

    Returns:
        CompilerDevice: Canonical compiler ``Device``.
    """
    return CompilerDevice(dev.platform, dev.id)


def _decode_orbax_device(wire_dev: CompilerDevice) -> Result[CodecError, OrbaxDevice]:
    """Decode ``ml_switcheroo_compiler.core.device.Device`` into an ``OrbaxDevice``.

    Args:
        wire_dev: Compiler ``Device`` instance.

    Returns:
        Result[CodecError, OrbaxDevice]: ``Ok(OrbaxDevice)`` or ``Err(CodecError)``.
    """
    plat = wire_dev.type.strip().lower()
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
    if plat not in SUPPORTED_ORBAX_PLATFORMS:
        return Err(
            CodecError(
                path=("device", "platform"),
                expected="one of ('cpu', 'gpu', 'tpu')",
                actual_description=plat,
                message=f"Unsupported Orbax device platform {plat!r}",
            )
        )
    return Ok(OrbaxDevice(platform=plat, id=wire_dev.index))


ZERO_ORBAX_DEVICE_CODEC: Codec[CompilerDevice, OrbaxDevice] = Codec(
    encode=_encode_orbax_device,
    decode=_decode_orbax_device,
)


def _split_orbax_prng_key(
    key: SerializedArray,
    num: int,
) -> Result[CompilerDomainError, tuple[SerializedArray, ...]]:
    """Deterministically split a checkpointed PRNG key ``SerializedArray`` of shape ``(2,)``.

    Args:
        key: Checkpointed PRNG key ``SerializedArray`` of shape ``(2,)``.
        num: Positive number of subkeys to derive.

    Returns:
        Result[CompilerDomainError, tuple[SerializedArray, ...]]: ``Ok`` subkeys or ``Err``.
    """
    if num <= 0 or key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.rng_discipline",
                invariant="valid_prng_split_request",
                context=f"Expected key.shape == (2,) and num >= 1, got shape={key.shape}, num={num}",
            )
        )
    seed_res = _serialized_array_to_compiler_tensor(key)
    if isinstance(seed_res, Err):
        return seed_res
    split_ct = ensure_tensor(_stateless_split(seed_res.value, num))
    subkeys = tuple(
        SerializedArray(data=array_to_nested_list(split_ct[idx]), shape=(2,), dtype="int32")
        for idx in range(num)
    )
    return Ok(subkeys)


def _orbax_prng_to_canonical_seed(
    key: SerializedArray,
) -> Result[CompilerDomainError, CompilerTensor]:
    """Convert a checkpointed PRNG key ``SerializedArray`` into a canonical seed ``CompilerTensor``.

    Args:
        key: Checkpointed PRNG key ``SerializedArray`` of shape ``(2,)``.

    Returns:
        Result[CompilerDomainError, CompilerTensor]: ``Ok`` canonical seed tensor or ``Err``.
    """
    if key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.rng_discipline",
                invariant="prng_key_shape_2",
                context=f"Expected PRNG key shape (2,), got {key.shape}",
            )
        )
    return _serialized_array_to_compiler_tensor(key)


def _orbax_prng_from_canonical_seed(
    seed_tensor: CompilerTensor,
) -> Result[CompilerDomainError, SerializedArray]:
    """Reconstruct a checkpointed PRNG key ``SerializedArray`` from a canonical seed ``Tensor``.

    Args:
        seed_tensor: Canonical 2-element seed ``CompilerTensor``.

    Returns:
        Result[CompilerDomainError, SerializedArray]: ``Ok`` PRNG key ``SerializedArray`` or ``Err``.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    return _compiler_tensor_to_serialized_array(seed_tensor)


ZERO_ORBAX_RNG_WITNESS: RNGDisciplineWitness[SerializedArray] = RNGDisciplineWitness(
    split_key=_split_orbax_prng_key,
    to_canonical_seed=_orbax_prng_to_canonical_seed,
    from_canonical_seed=_orbax_prng_from_canonical_seed,
)


def _extract_flat_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, CompilerTensor]]:
    """Validate and extract a flat ``dict[str, CompilerTensor]`` from a ``TensorTree`` mapping.

    Args:
        tree: Candidate ``TensorTree`` expected to be a string-keyed mapping of ``CompilerTensor`` leaves.
        subsystem: Diagnostic subsystem label.

    Returns:
        Result[CompilerDomainError, dict[str, CompilerTensor]]: ``Ok`` tensor dict or ``Err``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping[str, Tensor], got {type(tree).__name__}",
            )
        )
    extracted: dict[str, CompilerTensor] = {}
    for key, val in tree.items():
        if not isinstance(val, CompilerTensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context=f"Key {key!r} did not hold a Tensor leaf",
                )
            )
        extracted[str(key)] = val
    return Ok(extracted)


def functionalize_checkpointed_module(
    module: PureCheckpointedModule,
) -> Result[CompilerDomainError, FunctionalizedModule[PureCheckpointedModule]]:
    """Decompose a ``PureCheckpointedModule`` into a ``FunctionalizedModule`` witness record.

    Args:
        module: Pure PyTree checkpointed module instance.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[PureCheckpointedModule]]: ``Ok`` witness.
    """

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, PureCheckpointedModule]:
        """Reconstruct ``PureCheckpointedModule`` from restored parameter and buffer trees.

        Args:
            params_tree: Reconstructed trainable parameter tree.
            buffers_tree: Reconstructed non-trainable buffer tree.

        Returns:
            Result[CompilerDomainError, PureCheckpointedModule]: ``Ok`` rebuilt module or ``Err``.
        """
        params_res = _extract_flat_tensor_dict(params_tree, "zero_orbax.functionalize.params")
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _extract_flat_tensor_dict(buffers_tree, "zero_orbax.functionalize.buffers")
        if isinstance(buffers_res, Err):
            return buffers_res
        return Ok(
            PureCheckpointedModule(
                params=params_res.value,
                buffers=buffers_res.value,
                forward_fn=module.forward_fn,
            )
        )

    return Ok(
        FunctionalizedModule(
            trainable_params=dict(module.params),
            non_trainable_buffers=dict(module.buffers),
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct,
        )
    )


def _compiler_tensors_equal(lhs: CompilerTensor, rhs: CompilerTensor) -> bool:
    """Compare two ``ml_switcheroo_compiler.Tensor`` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        bool: ``True`` when shape, dtype, and nested values are identical.
    """
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and array_to_nested_list(lhs) == array_to_nested_list(rhs)
    )


def _serialized_arrays_equal(lhs: SerializedArray, rhs: SerializedArray) -> bool:
    """Compare two ``SerializedArray`` instances by shape, normalized dtype, and nested list values.

    Args:
        lhs: First ``SerializedArray``.
        rhs: Second ``SerializedArray``.

    Returns:
        bool: ``True`` when shape, normalized dtype, and nested values match.
    """
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype.strip().lower() == rhs.dtype.strip().lower()
        and lhs.tolist() == rhs.tolist()
    )


ZERO_ORBAX_SERIALIZED_ARRAY_EQ: Eq[SerializedArray] = Eq(eq=_serialized_arrays_equal)
ZERO_ORBAX_JAX_ARRAY_EQ: Eq[jnp.ndarray] = Eq(
    eq=lambda a, b: bool(
        a.shape == b.shape and str(a.dtype) == str(b.dtype) and a.tolist() == b.tolist()
    )
)
COMPILER_TENSOR_VALUE_EQ: Eq[CompilerTensor] = Eq(eq=_compiler_tensors_equal)
ZERO_ORBAX_DTYPE_STR_EQ: Eq[str] = Eq(eq=lambda a, b: a == b)
ZERO_ORBAX_DEVICE_EQ: Eq[OrbaxDevice] = Eq(eq=lambda a, b: a == b)

ZERO_ORBAX_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    SerializedArray,
    str,
    OrbaxDevice,
    SerializedArray,
] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_ORBAX_SERIALIZED_ARRAY_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_ORBAX_DTYPE_STR_EQ,
    device_eq=ZERO_ORBAX_DEVICE_EQ,
    rng_eq=ZERO_ORBAX_SERIALIZED_ARRAY_EQ,
)

ZERO_ORBAX_DIALECT_CONTRACT: FrontendDialectContract[
    SerializedArray,
    str,
    OrbaxDevice,
    PureCheckpointedModule,
    SerializedArray,
] = FrontendDialectContract(
    dialect_name="zero_orbax",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.PURE_PYTREE,
    tensor_iso=SERIALIZED_ARRAY_TENSOR_ISO,
    dtype_codec=ZERO_ORBAX_DTYPE_CODEC,
    device_codec=ZERO_ORBAX_DEVICE_CODEC,
    functionalize_module=functionalize_checkpointed_module,
    rng_discipline=ZERO_ORBAX_RNG_WITNESS,
)


def _affine_checkpointed_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: tuple[CompilerTensor, ...],
) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Execute a pure affine forward pass ``x @ w + b`` for dialect law verification.

    Args:
        params: Mapping containing ``"w"`` and ``"b"`` parameter tensors.
        buffers: Mapping of non-trainable state buffers.
        inputs: Single-element input tensor tuple ``(x,)``.

    Returns:
        Result[CompilerDomainError, tuple[TensorTree, TensorTree]]: ``Ok((output, buffers))`` or ``Err``.
    """
    p_res = _extract_flat_tensor_dict(params, "zero_orbax.sample_module.params")
    if isinstance(p_res, Err):
        return p_res
    if not inputs or "w" not in p_res.value or "b" not in p_res.value:
        return Err(
            InvariantViolationFault(
                subsystem="zero_orbax.sample_module",
                invariant="valid_affine_inputs_and_params",
                context="Expected non-empty inputs and 'w'/'b' parameter tensors",
            )
        )
    prod = _compiler_matmul(inputs[0], p_res.value["w"])
    out = ensure_tensor(_compiler_add(prod, p_res.value["b"]))
    return Ok((out, buffers))


def build_default_orbax_dialect_samples() -> DialectLawSamples[
    SerializedArray,
    str,
    OrbaxDevice,
    PureCheckpointedModule,
    SerializedArray,
]:
    """Construct canonical sample values covering all five ``FrontendDialectContract`` law axes.

    Returns:
        DialectLawSamples[SerializedArray, str, OrbaxDevice, PureCheckpointedModule, SerializedArray]:
            Sample suite for ``ZERO_ORBAX_DIALECT_CONTRACT`` law verification.
    """
    ct_a = ensure_tensor(_compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32))
    ct_b = ensure_tensor(_compiler_array([10, 20, 30], dtype=CompilerDType.int32))
    arr_a = SerializedArray([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32")
    arr_b = SerializedArray([10, 20, 30], shape=(3,), dtype="int32")
    w_ct = ensure_tensor(_compiler_array([[0.5, -1.0], [1.5, 2.0]], dtype=CompilerDType.float32))
    b_ct = ensure_tensor(_compiler_array([0.25, -0.25], dtype=CompilerDType.float32))
    step_ct = ensure_tensor(_compiler_array([1], dtype=CompilerDType.int32))
    key0 = SerializedArray([0, 0], shape=(2,), dtype="int32")
    key7 = SerializedArray([0, 7], shape=(2,), dtype="int32")
    sample_mod = PureCheckpointedModule(
        params={"w": w_ct, "b": b_ct},
        buffers={"step": step_ct},
        forward_fn=_affine_checkpointed_forward,
    )
    return DialectLawSamples(
        frontend_tensors=(arr_a, arr_b),
        compiler_tensors=(ct_a, ct_b),
        frontend_dtypes=("float32", "float64", "int32", "bool"),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(OrbaxDevice("cpu", 0), OrbaxDevice("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_mod,),
        sample_inputs=(ct_a,),
        sample_rngs=(key0, key7),
    )


def verify_zero_orbax_dialect_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify that ``ZERO_ORBAX_DIALECT_CONTRACT`` satisfies all ``FrontendDialectContract`` laws.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: ``Valid(None)`` when all laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_ORBAX_DIALECT_CONTRACT,
        ZERO_ORBAX_EQUALITY_WITNESSES,
        build_default_orbax_dialect_samples(),
    )


__all__ = [
    "CANONICAL_ORBAX_DTYPE_MAP",
    "COMPILER_TENSOR_VALUE_EQ",
    "DEVICE_STR_CODEC",
    "DTYPE_STR_CODEC",
    "DType",
    "Device",
    "DeviceType",
    "JAX_ARRAY_TENSOR_ISO",
    "LogicalMesh",
    "PartitionSpec",
    "PureCheckpointedModule",
    "SERIALIZED_ARRAY_TENSOR_ISO",
    "SHARDING_LATTICE",
    "SUPPORTED_ORBAX_PLATFORMS",
    "ShardingLatticeElem",
    "SpatialLayout",
    "StateParadigm",
    "TensorSpec",
    "TreeDef",
    "ZERO_ORBAX_DEVICE_CODEC",
    "ZERO_ORBAX_DEVICE_EQ",
    "ZERO_ORBAX_DIALECT_CONTRACT",
    "ZERO_ORBAX_DTYPE_CODEC",
    "ZERO_ORBAX_DTYPE_STR_EQ",
    "ZERO_ORBAX_EQUALITY_WITNESSES",
    "ZERO_ORBAX_JAX_ARRAY_EQ",
    "ZERO_ORBAX_RNG_WITNESS",
    "ZERO_ORBAX_SERIALIZED_ARRAY_EQ",
    "build_default_orbax_dialect_samples",
    "functionalize_checkpointed_module",
    "resolve_orbax_compiler_dtype_result",
    "verify_zero_orbax_dialect_contract",
]
