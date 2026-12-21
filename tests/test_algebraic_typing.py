"""Exhaustive unit tests for zero_orbax._algebra Haskell-inspired types, codecs, dialect laws, and proofs."""

from __future__ import annotations

import collections
import pathlib

import pytest
from ml_switcheroo_compiler import ops as compiler_ops
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_ir import (
    FrozenLogicalGraph,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
)
from ml_switcheroo_types import (
    Err,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalMesh,
    NodeId,
    NonEmpty,
    Ok,
    Ordering,
    PartitionSpec,
    Valid,
    tree_flatten,
    tree_structure,
    tree_unflatten_result,
)
from zero_jax import numpy as jnp

import zero_orbax.checkpoint as zcp
import zero_orbax.export as zexp
import zero_orbax.types as ztypes
from zero_orbax._algebra import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    COMPILER_TENSOR_VALUE_EQ,
    DEVICE_STR_CODEC,
    DIAGNOSTIC_TUPLE_MONOID,
    DTYPE_STR_CODEC,
    EXPORT_ARTIFACT_BYTES_CODEC,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FROZEN_TENSOR_ARCHIVE_EQ,
    JAX_ARRAY_TENSOR_ISO,
    JSON_METADATA_BYTES_CODEC,
    JSON_METADATA_STR_CODEC,
    MSGPACK_LEGACY_MAGIC,
    MSGPACK_PYTREE_BYTES_CODEC,
    ORBAX_DEVICE_EQ,
    ORBAX_DEVICE_HASH,
    ORBAX_DEVICE_ORD,
    ORBAX_DEVICE_PRETTY,
    PRESERVING_MSGPACK_PYTREE_BYTES_CODEC,
    PROTECTED_STEPS_MONOID,
    PYTREE_DICT_MERGE_MONOID,
    SERIALIZED_ARRAY_EQ,
    SERIALIZED_ARRAY_HASH,
    SERIALIZED_ARRAY_PRETTY,
    SERIALIZED_ARRAY_TENSOR_ISO,
    SHAPE_TUPLE_EQ,
    SHAPE_TUPLE_ORD,
    SHARDING_LATTICE,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    UTF8_BYTES_STR_CODEC,
    ZERO_ORBAX_DEVICE_CODEC,
    ZERO_ORBAX_DTYPE_CODEC,
    ZERO_ORBAX_ERROR_EQ,
    ZERO_ORBAX_ERROR_PRETTY,
    ZERO_ORBAX_JAX_ARRAY_EQ,
    ZERO_ORBAX_RNG_WITNESS,
    BarrierTimeoutDomainFault,
    BatchZeroOrbaxFault,
    CompilerUpstreamDomainFault,
    Device,
    DeviceType,
    DType,
    ExportedArtifactRecord,
    ExportSignatureDomainFault,
    HandlerRegistryDomainFault,
    IrUpstreamDomainFault,
    ManagerOptionsDomainFault,
    MsgpackCodecDomainFault,
    OrbaxDevice,
    PackedWireValue,
    PureCheckpointedModule,
    PyTreeNodeTypeclass,
    ReconstructedGraphNode,
    SerializedArray,
    Sha256Hex,
    ShapeDTypeRestoreDomainFault,
    ShardingLatticeElem,
    ShardingTopologyDomainFault,
    StepDirectoryDomainFault,
    StoragePathDomainFault,
    TensorSpec,
    TreeDef,
    TreeMergeDomainFault,
    ZeroOrbaxDomainError,
    build_default_orbax_dialect_samples,
    compile_verified_orbax_graph,
    compute_sha256_hex,
    decode_pytree_wire_result,
    encode_pytree_wire_result,
    fold_zero_orbax_error,
    format_zero_orbax_error,
    freeze_orbax_graph,
    frozen_tensor_archive_to_pytree,
    functionalize_checkpointed_module,
    merge_trees_result,
    normalize_virtual_uri_key,
    optimize_proven_orbax_graph,
    orbax_pytree_all,
    orbax_pytree_any,
    orbax_pytree_fold_map,
    pack_msgpack_bytes,
    pack_pytree_bytes_result,
    parse_serving_signature_key,
    parse_sha256_hex,
    parse_storage_key,
    prove_orbax_graph_acyclic,
    pytree_to_frozen_tensor_archive,
    raise_orbax_boundary,
    raise_orbax_domain_error,
    raise_orbax_validation_boundary,
    resolve_orbax_compiler_dtype_result,
    to_orbax_exception,
    unpack_msgpack_bytes_result,
    unpack_pytree_bytes_result,
    upgrade_orbax_graph_schema,
    upgrade_orbax_graph_sharding,
    validate_array_shape,
    validate_checkpoint_step,
    validate_host_topology,
    validate_positive_interval_steps,
    validate_retention_count,
    validate_timeout,
    verify_zero_orbax_dialect_contract,
)
from zero_orbax.core import FileSystemIO, MsgpackEngine, resolve_compiler_dtype
from zero_orbax.types import PyTree


class _OpaqueLeaf:
    """Custom unserializable runtime class for negative MessagePack encoding tests."""

    def __lt__(self, other: _OpaqueLeaf) -> bool:
        """Provide total ordering so sets containing ``_OpaqueLeaf`` can be sorted.

        Args:
            other: Other opaque leaf instance.

        Returns:
            bool: Always ``False``.
        """
        _ = other
        return False


class _BadToListArray:
    """ArrayProtocol test double whose ``tolist()`` yields an unserializable leaf."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return array shape tuple.

        Returns:
            tuple[int, ...]: Single-element shape.
        """
        return (1,)

    @property
    def dtype(self) -> str:
        """Return array dtype string.

        Returns:
            str: ``"float32"``.
        """
        return "float32"

    def tolist(self) -> PyTree:
        """Return a runtime list containing an unserializable ``_OpaqueLeaf``.

        Returns:
            PyTree: List containing an opaque leaf.
        """
        container: list[PyTree] = []
        opaque_items: list[_OpaqueLeaf] = [_OpaqueLeaf()]
        container.extend(opaque_items)  # runtime injection of unsupported leaf
        return container


def test_closed_error_adt_fold_format_and_boundary_projection() -> None:
    """Test all 13 ZeroOrbaxDomainError variants across fold, format, witnesses, and exception boundaries."""
    ir_err = IrUpstreamDomainFault(
        GraphCycleDiagnosticError(cycle_nodes=(NodeId("n1"),), message="cycle")
    )
    comp_err = CompilerUpstreamDomainFault(
        InvariantViolationFault(
            subsystem="test",
            invariant="inv",
            context="ctx",
        )
    )
    codec_val_err = MsgpackCodecDomainFault(offset=2, expected="int", detail="bad marker")
    codec_type_err = MsgpackCodecDomainFault(
        offset=None,
        expected="PyTree",
        detail="bad type",
        is_unsupported_type=True,
    )
    storage_missing = StoragePathDomainFault(
        path="/missing",
        operation="read",
        is_missing=True,
        detail="missing file",
    )
    storage_exists = StoragePathDomainFault(
        path="/exists",
        operation="write",
        is_missing=False,
        detail="exists",
    )
    step_err = StepDirectoryDomainFault(step=3, directory="/ckpt", detail="step missing")
    opts_err = ManagerOptionsDomainFault(option_name="max_to_keep", detail="negative")
    reg_err = HandlerRegistryDomainFault(item_name="state", args_type="Save", detail="dup")
    shape_err = ShapeDTypeRestoreDomainFault(
        expected_shape=(2,),
        actual_shape=(3,),
        expected_dtype="float32",
        actual_dtype="int32",
        detail="shape mismatch",
    )
    shard_err = ShardingTopologyDomainFault(host_id=2, num_hosts=2, detail="bad host")
    timeout_err = BarrierTimeoutDomainFault(barrier_id="b1", timeout=-1.0, detail="neg timeout")
    export_err = ExportSignatureDomainFault(
        signature_key="serve",
        method_key="fn",
        detail="missing method",
    )
    merge_err = TreeMergeDomainFault(actual_type="list", detail="Expected PyTree dicts")
    batch_err = BatchZeroOrbaxFault(
        errors=NonEmpty(head=storage_missing, tail=(merge_err,)),
    )

    all_variants: tuple[ZeroOrbaxDomainError, ...] = (
        ir_err,
        comp_err,
        codec_val_err,
        codec_type_err,
        storage_missing,
        storage_exists,
        step_err,
        opts_err,
        reg_err,
        shape_err,
        shard_err,
        timeout_err,
        export_err,
        merge_err,
        batch_err,
    )
    for variant in all_variants:
        assert ZERO_ORBAX_ERROR_EQ.eq(variant, variant) is True
        rendered = ZERO_ORBAX_ERROR_PRETTY.render(variant)
        assert rendered == format_zero_orbax_error(variant)
        assert len(rendered) > 0

    assert isinstance(to_orbax_exception(ir_err), ValueError)
    assert isinstance(to_orbax_exception(comp_err), ValueError)
    assert isinstance(to_orbax_exception(codec_val_err), ValueError)
    assert isinstance(to_orbax_exception(codec_type_err), TypeError)
    assert isinstance(to_orbax_exception(storage_missing), FileNotFoundError)
    assert isinstance(to_orbax_exception(storage_exists), ValueError)
    assert isinstance(to_orbax_exception(step_err), ValueError)
    assert isinstance(to_orbax_exception(opts_err), ValueError)
    assert isinstance(to_orbax_exception(reg_err), ValueError)
    assert isinstance(to_orbax_exception(shape_err), ValueError)
    assert isinstance(to_orbax_exception(shard_err), ValueError)
    assert isinstance(to_orbax_exception(timeout_err), ValueError)
    assert isinstance(to_orbax_exception(export_err), ValueError)
    assert isinstance(to_orbax_exception(merge_err), TypeError)
    assert isinstance(to_orbax_exception(batch_err), FileNotFoundError)

    tag = fold_zero_orbax_error(
        batch_err,
        on_ir=lambda _: "ir",
        on_compiler=lambda _: "comp",
        on_codec=lambda _: "codec",
        on_storage=lambda _: "storage",
        on_step=lambda _: "step",
        on_options=lambda _: "opts",
        on_registry=lambda _: "reg",
        on_shape_dtype=lambda _: "shape",
        on_sharding=lambda _: "shard",
        on_timeout=lambda _: "timeout",
        on_export=lambda _: "export",
        on_tree_merge=lambda _: "merge",
        on_batch=lambda _: "batch",
    )
    assert tag == "batch"

    assert raise_orbax_boundary(Ok(123)) == 123
    with pytest.raises(TypeError, match="Expected PyTree dicts"):
        raise_orbax_boundary(Err(merge_err))

    assert raise_orbax_validation_boundary(Valid("ok")) == "ok"
    with pytest.raises(FileNotFoundError, match="missing file"):
        raise_orbax_validation_boundary(Invalid(NonEmpty(head=storage_missing)))

    with pytest.raises(ValueError, match="neg timeout"):
        raise_orbax_domain_error(timeout_err)


def test_validated_newtype_identifiers_and_smart_constructors() -> None:
    """Test all smart constructors in zero_orbax._algebra.identifiers across valid, negative, and bool inputs."""
    assert normalize_virtual_uri_key("gs://bucket//dir/sub/") == "gs://bucket/dir/sub"
    assert normalize_virtual_uri_key("/local/dir/") == "/local/dir"
    assert normalize_virtual_uri_key("/") == "/"

    assert parse_storage_key("  s3://my-bucket//ckpt/ ") == Ok("s3://my-bucket/ckpt")
    assert isinstance(parse_storage_key("   ", operation="read"), Err)

    assert validate_checkpoint_step(0) == Ok(0)
    assert isinstance(validate_checkpoint_step(-1), Err)
    assert isinstance(validate_checkpoint_step(True), Err)

    assert validate_positive_interval_steps(4) == Ok(4)
    assert isinstance(validate_positive_interval_steps(0), Err)
    assert isinstance(validate_positive_interval_steps(False), Err)

    assert validate_retention_count(0) == Ok(0)
    assert isinstance(validate_retention_count(-2), Err)
    assert isinstance(validate_retention_count(True), Err)

    assert validate_host_topology(1, 4) == Ok((1, 4))
    assert isinstance(validate_host_topology(True, 4), Err)
    assert isinstance(validate_host_topology(0, True), Err)
    assert isinstance(validate_host_topology(0, 0), Err)
    assert isinstance(validate_host_topology(-1, 2), Err)
    assert isinstance(validate_host_topology(2, 2), Err)

    assert validate_timeout(2.5) == Ok(2.5)
    assert isinstance(validate_timeout(True), Err)
    assert isinstance(validate_timeout(float("nan")), Err)
    assert isinstance(validate_timeout(-0.1), Err)

    valid_shape = validate_array_shape([2, 0, 4])
    assert valid_shape == Valid((2, 0, 4))
    invalid_shape = validate_array_shape([True, -3, 2])
    assert isinstance(invalid_shape, Invalid)
    assert len(invalid_shape.errors) == 2

    assert parse_serving_signature_key(" serving_default ") == Ok("serving_default")
    assert isinstance(parse_serving_signature_key("   "), Err)


def test_records_codecs_and_frozen_tensor_archive_roundtrips(tmp_path: pathlib.Path) -> None:
    """Test records, RFC 8949 codecs, FrozenLogicalGraph round-trips, and FrozenTensorArchive bridges.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sa1 = SerializedArray([1.0, 2.0], shape=(2,), dtype="float32", raw_bytes=b"\x01")
    sa2 = SerializedArray([1.0, 2.0], shape=(2,), dtype="float32", raw_bytes=b"\x01")
    assert repr(sa1).startswith("SerializedArray(")
    assert hash(sa1) == hash(sa2)
    assert SERIALIZED_ARRAY_EQ.eq(sa1, sa2)
    assert SERIALIZED_ARRAY_HASH.hash_value(sa1) == SERIALIZED_ARRAY_HASH.hash_value(sa2)
    assert "SerializedArray" in SERIALIZED_ARRAY_PRETTY.render(sa1)

    gnode = ReconstructedGraphNode(name="g", inputs=["a"], outputs=["b"])
    assert gnode == {"name": "g", "inputs": ["a"], "outputs": ["b"]}
    assert gnode != "other"

    dag = LogicalGraph(
        name="orbax_dag",
        nodes={"n1": LogicalNode(id="n1", op_type="Relu")},
    )
    frozen_dag = freeze_orbax_graph(dag)
    assert isinstance(frozen_dag, FrozenLogicalGraph)
    packed_frozen = MsgpackEngine().packb({"g": frozen_dag, "seq": range(3)})
    unpacked_frozen = MsgpackEngine().unpackb(packed_frozen)
    assert isinstance(unpacked_frozen, dict)
    restored_frozen = unpacked_frozen["g"]
    assert isinstance(restored_frozen, FrozenLogicalGraph)
    assert FROZEN_LOGICAL_GRAPH_EQ.eq(restored_frozen, frozen_dag)
    assert FROZEN_LOGICAL_GRAPH_HASH.hash_value(restored_frozen) == (
        FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen_dag)
    )
    assert unpacked_frozen["seq"] == [0, 1, 2]

    # Exercise error propagation across nested containers in encode_pytree_wire_result
    opaque = _OpaqueLeaf()
    bad_set: set[PyTree] = set()
    raw_opaque_set: set[_OpaqueLeaf] = {opaque}
    bad_set.update(raw_opaque_set)  # runtime opaque element
    assert isinstance(encode_pytree_wire_result(bad_set), Err)
    assert isinstance(encode_pytree_wire_result(_BadToListArray()), Err)
    bad_tup_list: list[PyTree] = []
    bad_tup_list.extend([opaque])
    assert isinstance(encode_pytree_wire_result(tuple(bad_tup_list)), Err)
    bad_user_list: collections.UserList[PyTree] = collections.UserList(bad_tup_list)
    assert isinstance(encode_pytree_wire_result(bad_user_list), Err)
    assert isinstance(pack_pytree_bytes_result(bad_tup_list), Err)

    # Exercise decode_pytree_wire_result error propagation and fallback branches
    bad_graph_wire: PackedWireValue = {
        "__ztype__": "logical_graph",
        "payload": "{invalid_json",
    }
    bad_list_wire: PackedWireValue = [bad_graph_wire]
    bad_tuple_wire: PackedWireValue = {"__ztype__": "tuple", "items": [bad_graph_wire]}
    bad_array_wire: PackedWireValue = {"__ztype__": "array", "data": bad_graph_wire}
    bad_dict_wire: PackedWireValue = {"nested": bad_graph_wire}
    assert isinstance(decode_pytree_wire_result(bad_graph_wire), Err)
    assert isinstance(decode_pytree_wire_result(bad_list_wire), Err)
    assert isinstance(decode_pytree_wire_result(bad_tuple_wire), Err)
    assert isinstance(decode_pytree_wire_result(bad_array_wire), Err)
    assert isinstance(decode_pytree_wire_result(bad_dict_wire), Err)

    arr_fallback_wire: PackedWireValue = {
        "__ztype__": "array",
        "shape": "bad_shape",
        "dtype": "int32",
        "data": [1],
    }
    arr_fallback_res = decode_pytree_wire_result(
        arr_fallback_wire,
        preserve_array=True,
    )
    assert isinstance(arr_fallback_res, Ok)
    assert isinstance(arr_fallback_res.value, SerializedArray)
    assert arr_fallback_res.value.shape == ()
    assert arr_fallback_res.value.tobytes() == b""

    gp_wire: PackedWireValue = {
        "__ztype__": "graph_protocol",
        "name": None,
        "inputs": "bad",
        "outputs": "bad",
    }
    gp_res = decode_pytree_wire_result(gp_wire)
    assert gp_res == Ok(ReconstructedGraphNode(name="", inputs=[], outputs=[]))

    # Exercise MessagePack UTF-8, array, map, legacy magic, and JSON fallback error branches
    assert isinstance(unpack_msgpack_bytes_result(b"\xa2\xff\xfe"), Err)
    assert isinstance(unpack_msgpack_bytes_result(b"\x91\xcc"), Err)
    assert isinstance(unpack_msgpack_bytes_result(b"\x81\xcc"), Err)
    assert isinstance(unpack_msgpack_bytes_result(b"\x81\xa1k\xcc"), Err)
    assert isinstance(unpack_pytree_bytes_result(b""), Err)
    assert isinstance(unpack_pytree_bytes_result(MSGPACK_LEGACY_MAGIC + b"\xff\xfe"), Err)
    assert isinstance(unpack_pytree_bytes_result(MSGPACK_LEGACY_MAGIC + b"{bad_json"), Err)
    assert isinstance(unpack_pytree_bytes_result(b"{bad_json"), Err)

    # MSGPACK_PYTREE_BYTES_CODEC & PRESERVING_MSGPACK_PYTREE_BYTES_CODEC
    encoded_tree = PRESERVING_MSGPACK_PYTREE_BYTES_CODEC.encode({"arr": sa1})
    decoded_tree = PRESERVING_MSGPACK_PYTREE_BYTES_CODEC.decode(encoded_tree)
    assert isinstance(decoded_tree, Ok)
    fallback_opaque_bytes = MSGPACK_PYTREE_BYTES_CODEC.encode(bad_tup_list)
    assert isinstance(MSGPACK_PYTREE_BYTES_CODEC.decode(fallback_opaque_bytes), Ok)
    assert isinstance(MSGPACK_PYTREE_BYTES_CODEC.decode(b""), Err)

    # JSON_METADATA_STR_CODEC & JSON_METADATA_BYTES_CODEC
    meta_bytes = JSON_METADATA_BYTES_CODEC.encode({"step": 5})
    assert JSON_METADATA_BYTES_CODEC.decode(meta_bytes) == Ok({"step": 5})
    assert isinstance(JSON_METADATA_STR_CODEC.decode("{bad"), Err)
    assert isinstance(JSON_METADATA_STR_CODEC.decode("[1, 2]"), Err)

    # EXPORT_ARTIFACT_BYTES_CODEC
    rec = ExportedArtifactRecord(
        export_version="TF_SAVEDMODEL",
        trainable=True,
        signature_keys=("serve",),
        params={"w": [1.0, 2.0]},
        save_options=None,
    )
    rec_wire = EXPORT_ARTIFACT_BYTES_CODEC.encode(rec)
    assert EXPORT_ARTIFACT_BYTES_CODEC.decode(rec_wire) == Ok(rec)
    non_dict_wire: PackedWireValue = [1, 2]
    bad_sigs_wire: PackedWireValue = {"signature_keys": 123}
    assert isinstance(EXPORT_ARTIFACT_BYTES_CODEC.decode(b""), Err)
    assert isinstance(EXPORT_ARTIFACT_BYTES_CODEC.decode(pack_msgpack_bytes(non_dict_wire)), Err)
    assert isinstance(
        EXPORT_ARTIFACT_BYTES_CODEC.decode(pack_msgpack_bytes(bad_sigs_wire)),
        Err,
    )

    # FrozenTensorArchive round-trip and validation
    archive_res = pytree_to_frozen_tensor_archive(
        {
            "enc": {
                "w": jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32),
                "b": [0.5, -0.5],
            },
            "step": 2,
        }
    )
    assert isinstance(archive_res, Ok)
    archive = archive_res.value
    archive_json = FROZEN_TENSOR_ARCHIVE_CODEC.encode(archive)
    archive_decoded = FROZEN_TENSOR_ARCHIVE_CODEC.decode(archive_json)
    assert isinstance(archive_decoded, Ok)
    assert FROZEN_TENSOR_ARCHIVE_EQ.eq(archive_decoded.value, archive)
    rebuilt_tree = frozen_tensor_archive_to_pytree(archive_decoded.value)
    assert isinstance(rebuilt_tree["enc"], dict)
    assert rebuilt_tree["enc"]["w"] == [1.0, 2.0, 3.0, 4.0]
    assert rebuilt_tree["enc"]["b"] == [0.5, -0.5]
    assert rebuilt_tree["step"] == [2.0]

    assert isinstance(pytree_to_frozen_tensor_archive({"bad": True}), Err)
    assert isinstance(pytree_to_frozen_tensor_archive({"bad": [1.0, float("nan")]}), Err)
    assert isinstance(
        pytree_to_frozen_tensor_archive({"nested": {"inf": float("inf")}}),
        Err,
    )

    # Corrupt v1 _custom_metadata.json and corrupt ExportManager artifact boundaries
    v1_dir = tmp_path / "v1_corrupt_meta"
    zcp.v1.save_pytree(v1_dir, {"x": 1})
    FileSystemIO().write(v1_dir / "_custom_metadata.json", b"{not_json")
    assert zcp.v1.custom_metadata(v1_dir) is None

    exp_dir = tmp_path / "corrupt_export"
    exp_dir.mkdir()
    FileSystemIO().write(exp_dir / "saved_model.msgpack", pack_msgpack_bytes(non_dict_wire))
    jmod = zexp.JaxModule(params={"w": 1}, apply_fn=lambda p, x: x)
    emgr = zexp.ExportManager(jmod, [zexp.ServingConfig(signature_key="s")])
    with pytest.raises(ValueError, match="dictionary"):
        emgr.load(exp_dir)
    empty_sig_cfg = zexp.ServingConfig(signature_key=[], method_key="missing")
    with pytest.raises(ValueError, match="not found"):
        empty_sig_cfg.bind(jmod.methods)

    assert resolve_compiler_dtype("DType.int32") == CompilerDType.int32
    assert resolve_compiler_dtype("unrecognized_dtype_name") == CompilerDType.float32


def test_frontend_dialect_contract_laws_isos_and_rng_discipline() -> None:
    """Verify ZERO_ORBAX_DIALECT_CONTRACT passes all 5 FrontendDialectContract laws and error paths."""
    law_result = verify_zero_orbax_dialect_contract()
    assert law_result == Valid(None)

    assert resolve_orbax_compiler_dtype_result("float32") == Ok(CompilerDType.float32)
    assert isinstance(resolve_orbax_compiler_dtype_result("not_a_dtype"), Err)
    assert isinstance(resolve_orbax_compiler_dtype_result("qint8"), Err)

    # SERIALIZED_ARRAY_TENSOR_ISO & JAX_ARRAY_TENSOR_ISO positive & negative paths
    qint_tensor = ensure_tensor(compiler_ops.asarray([1, 2], dtype=CompilerDType.qint8))
    assert isinstance(SERIALIZED_ARRAY_TENSOR_ISO.from_target(qint_tensor), Err)
    assert isinstance(
        SERIALIZED_ARRAY_TENSOR_ISO.to_target(SerializedArray([1], (1,), "qint8")),
        Err,
    )
    assert isinstance(
        SERIALIZED_ARRAY_TENSOR_ISO.to_target(SerializedArray("not_num", (1,), "float32")),
        Err,
    )
    assert isinstance(
        SERIALIZED_ARRAY_TENSOR_ISO.to_target(SerializedArray([1.0, 2.0], (3,), "float32")),
        Err,
    )

    j_arr = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    assert isinstance(j_arr, jnp.ndarray)
    ct_from_j = JAX_ARRAY_TENSOR_ISO.to_target(j_arr)
    assert isinstance(ct_from_j, Ok)
    assert COMPILER_TENSOR_VALUE_EQ.eq(ct_from_j.value, ct_from_j.value)
    j_roundtrip = JAX_ARRAY_TENSOR_ISO.from_target(ct_from_j.value)
    assert isinstance(j_roundtrip, Ok)
    assert ZERO_ORBAX_JAX_ARRAY_EQ.eq(j_roundtrip.value, j_arr)
    assert isinstance(JAX_ARRAY_TENSOR_ISO.from_target(qint_tensor), Err)
    qint_jnp = jnp.ndarray(qint_tensor)
    assert isinstance(JAX_ARRAY_TENSOR_ISO.to_target(qint_jnp), Err)

    # Dtype and Device codecs
    assert ZERO_ORBAX_DTYPE_CODEC.encode("DType.INT32") == CompilerDType.int32
    assert ZERO_ORBAX_DTYPE_CODEC.encode("unknown") == CompilerDType.float32
    assert ZERO_ORBAX_DTYPE_CODEC.decode(CompilerDType.int32) == Ok("int32")
    assert isinstance(ZERO_ORBAX_DTYPE_CODEC.decode(CompilerDType.qint8), Err)

    assert ZERO_ORBAX_DEVICE_CODEC.encode(OrbaxDevice("gpu", 1)) == CompilerDevice("gpu", 1)
    assert ZERO_ORBAX_DEVICE_CODEC.decode(CompilerDevice("TPU", 0)) == Ok(OrbaxDevice("tpu", 0))
    neg_dev = CompilerDevice.model_construct(device_type=DeviceType.CPU, index=-1)
    assert isinstance(ZERO_ORBAX_DEVICE_CODEC.decode(neg_dev), Err)
    assert isinstance(ZERO_ORBAX_DEVICE_CODEC.decode(CompilerDevice("quantum", 0)), Err)

    # RNGDisciplineWitness negative paths
    valid_key = SerializedArray([0, 42], shape=(2,), dtype="int32")
    assert isinstance(ZERO_ORBAX_RNG_WITNESS.split_key(valid_key, 0), Err)
    assert isinstance(
        ZERO_ORBAX_RNG_WITNESS.split_key(SerializedArray([0], (1,), "int32"), 2),
        Err,
    )
    assert isinstance(
        ZERO_ORBAX_RNG_WITNESS.split_key(SerializedArray([0, 1], (2,), "qint8"), 2),
        Err,
    )
    assert isinstance(
        ZERO_ORBAX_RNG_WITNESS.to_canonical_seed(SerializedArray([0], (1,), "int32")),
        Err,
    )
    bad_seed = ensure_tensor(compiler_ops.asarray([1, 2, 3], dtype=CompilerDType.int32))
    assert isinstance(ZERO_ORBAX_RNG_WITNESS.from_canonical_seed(bad_seed), Err)

    # FunctionalizedModule negative paths
    samples = build_default_orbax_dialect_samples()
    sample_mod: PureCheckpointedModule = samples.sample_modules[0]
    func_res = functionalize_checkpointed_module(sample_mod)
    assert isinstance(func_res, Ok)
    fm = func_res.value
    assert isinstance(fm.reconstruct(bad_seed, sample_mod.buffers), Err)
    assert isinstance(fm.reconstruct({"nested": {"a": bad_seed}}, sample_mod.buffers), Err)
    assert isinstance(fm.reconstruct(sample_mod.params, bad_seed), Err)
    assert isinstance(fm.pure_forward(bad_seed, sample_mod.buffers, samples.sample_inputs), Err)
    assert isinstance(fm.pure_forward(sample_mod.params, sample_mod.buffers, ()), Err)


def test_typeclass_witnesses_monoids_and_proven_graph_pipeline() -> None:
    """Test explicit Eq/Ord/Hash/Pretty witnesses, Monoid folds, and ProvenGraph phases."""
    d_cpu0 = OrbaxDevice("cpu", 0)
    d_cpu1 = OrbaxDevice("cpu", 1)
    d_gpu0 = OrbaxDevice("gpu", 0)
    assert ORBAX_DEVICE_EQ.eq(d_cpu0, OrbaxDevice("cpu", 0))
    assert ORBAX_DEVICE_HASH.hash_value(d_cpu0) == ORBAX_DEVICE_HASH.hash_value(
        OrbaxDevice("cpu", 0)
    )
    assert ORBAX_DEVICE_ORD.compare(d_cpu0, d_cpu1) == Ordering.LT
    assert ORBAX_DEVICE_ORD.compare(d_gpu0, d_cpu1) == Ordering.GT
    assert ORBAX_DEVICE_ORD.compare(d_cpu0, d_cpu0) == Ordering.EQ
    assert "OrbaxDevice" in ORBAX_DEVICE_PRETTY.render(d_cpu0)

    assert PROTECTED_STEPS_MONOID.mconcat([frozenset({1, 2}), frozenset({2, 4})]) == frozenset(
        {1, 2, 4}
    )
    assert DIAGNOSTIC_TUPLE_MONOID.mconcat([("a",), ("b", "c")]) == ("a", "b", "c")
    assert BOOL_ALL_MONOID.empty() is True
    assert BOOL_ANY_MONOID.empty() is False
    assert PYTREE_DICT_MERGE_MONOID.empty() == {}

    assert merge_trees_result(()) == Ok({})
    assert merge_trees_result(({"b": {"y": 2}},), target={"a": 1, "b": {"x": 1}}) == Ok(
        {"a": 1, "b": {"x": 1, "y": 2}}
    )
    assert isinstance(merge_trees_result(({"a": 1}, [1, 2])), Err)

    nums = [2, 4, 6]
    assert orbax_pytree_fold_map(nums, DIAGNOSTIC_TUPLE_MONOID, lambda n: (str(n),)) == (
        "2",
        "4",
        "6",
    )
    assert orbax_pytree_all(nums, lambda n: n % 2 == 0) is True
    assert orbax_pytree_any(nums, lambda n: n == 4) is True
    assert orbax_pytree_any(nums, lambda n: n > 10) is False

    # 1. Valid DAG -> AcyclicSortedPhase -> Optimized -> AcyclicAndSchemaPhase -> AcyclicSchemaShardingPhase
    valid_graph = LogicalGraph(
        name="valid_spmd",
        mesh=LogicalMesh(shape={"data": 2}),
        nodes={
            "x": LogicalNode(
                id="x",
                op_type="Input",
                outputs=["x_out"],
                shape_metadata=(4, 2),
                sharding=PartitionSpec(axes=("data", None)),
            ),
            "r": LogicalNode(
                id="r",
                op_type="Relu",
                inputs=["x_out"],
                outputs=["r_out"],
                shape_metadata=(4, 2),
                sharding=PartitionSpec(axes=("data", None)),
            ),
        },
        edges=[LogicalEdge("x", "r")],
    )
    acyclic_ok = prove_orbax_graph_acyclic(valid_graph)
    assert isinstance(acyclic_ok, Ok)
    opt_proven = optimize_proven_orbax_graph(acyclic_ok.value)
    schema_ok = upgrade_orbax_graph_schema(opt_proven)
    assert isinstance(schema_ok, Ok)
    shard_ok = upgrade_orbax_graph_sharding(schema_ok.value)
    assert isinstance(shard_ok, Ok)
    full_ok = compile_verified_orbax_graph(valid_graph)
    assert isinstance(full_ok, Ok)

    # 2. Cyclic graph -> fails at prove_orbax_graph_acyclic
    cyclic_graph = LogicalGraph(
        name="cyclic",
        nodes={
            "n1": LogicalNode(id="n1", op_type="Relu"),
            "n2": LogicalNode(id="n2", op_type="Relu"),
        },
        edges=[LogicalEdge("n1", "n2"), LogicalEdge("n2", "n1")],
    )
    assert isinstance(compile_verified_orbax_graph(cyclic_graph), Err)

    # 3. Schema-invalid DAG (live Add node missing required operands) -> passes acyclic, fails schema
    schema_bad_graph = LogicalGraph(
        name="schema_bad",
        outputs=["n1_out"],
        nodes={
            "n1": LogicalNode(
                id="n1",
                op_type="Add",
                inputs=["undeclared_ssa_input"],
                outputs=["n1_out"],
            )
        },
    )
    assert isinstance(compile_verified_orbax_graph(schema_bad_graph), Err)

    # 4. Sharding-invalid DAG (elementwise sharding propagation mismatch: WARNING in schema, ERROR in strict sharding)
    sharding_bad_graph = LogicalGraph(
        name="sharding_bad",
        mesh=LogicalMesh(shape={"data": 2, "model": 2}),
        inputs=["x_out"],
        outputs=["r_out"],
        nodes={
            "x": LogicalNode(
                id="x",
                op_type="Input",
                outputs=["x_out"],
                shape_metadata=(4, 4),
                sharding=PartitionSpec(axes=("data", None)),
            ),
            "r": LogicalNode(
                id="r",
                op_type="Relu",
                inputs=["x_out"],
                outputs=["r_out"],
                shape_metadata=(4, 4),
                sharding=PartitionSpec(axes=("model", None)),
            ),
        },
        edges=[LogicalEdge("x", "r")],
    )
    assert isinstance(compile_verified_orbax_graph(sharding_bad_graph), Err)


def test_tier0_ml_switcheroo_types_roundtrips_and_v01213_compression() -> None:
    """Verify Tier-0 Sha256Hex, UTF8/DType/Device codecs, TreeDef, ShardingLatticeElem, and v0.12.13 ZstdCompression."""
    digest: Sha256Hex = compute_sha256_hex(b"zero-orbax-v0.12.13")
    assert len(str(digest)) == 64
    assert parse_sha256_hex(str(digest)) == Ok(digest)
    assert isinstance(parse_sha256_hex("invalid-sha256"), Err)

    utf8_wire = UTF8_BYTES_STR_CODEC.encode("orbax-v0.12.13")
    assert UTF8_BYTES_STR_CODEC.decode(utf8_wire) == Ok("orbax-v0.12.13")
    assert isinstance(UTF8_BYTES_STR_CODEC.decode(b"\xff\xfe"), Err)

    assert DTYPE_STR_CODEC.decode(DTYPE_STR_CODEC.encode(DType.float32)) == Ok(DType.float32)
    dev_t0 = Device(device_type=DeviceType.GPU, index=2)
    assert DEVICE_STR_CODEC.decode(DEVICE_STR_CODEC.encode(dev_t0)) == Ok(dev_t0)
    spec_t0 = TensorSpec(shape=(2, 4), dtype=DType.bfloat16)
    assert spec_t0.shape == (2, 4)
    assert spec_t0.dtype == DType.bfloat16

    assert SHAPE_TUPLE_EQ.eq((2, 4), (2, 4)) is True
    assert SHAPE_TUPLE_EQ.eq((2, 4), (2, 8)) is False
    assert SHAPE_TUPLE_ORD.compare((2, 4), (2, 8)) == Ordering.LT

    sample_pytree: dict[str, list[int] | tuple[int, ...]] = {"encoder": [10, 20], "meta": (30,)}
    leaves, tdef = tree_flatten(sample_pytree)
    assert isinstance(tdef, TreeDef)
    assert list(leaves) == [10, 20, 30]
    other_pytree: dict[str, list[int] | tuple[int, ...]] = {"encoder": [1, 2], "meta": (3,)}
    other_tdef = tree_structure(other_pytree)
    assert TREE_DEF_EQ.eq(tdef, other_tdef) is True
    assert TREE_DEF_HASH.hash_value(tdef) == TREE_DEF_HASH.hash_value(other_tdef)
    assert len(TREE_DEF_PRETTY.render(tdef)) > 0
    assert tree_unflatten_result(tdef, leaves) == Ok(sample_pytree)
    assert PyTreeNodeTypeclass is ztypes.PyTreeNodeTypeclass

    bot = SHARDING_LATTICE.bottom()
    top = SHARDING_LATTICE.top()
    rep = ShardingLatticeElem.bottom()
    sharded = ShardingLatticeElem.from_axes(("data", None))
    assert SHARDING_LATTICE.join(bot, sharded) == sharded
    assert SHARDING_LATTICE.meet(top, sharded) == sharded
    assert SHARDING_LATTICE.join(rep, sharded) == SHARDING_LATTICE.join(sharded, rep)
    assert SHARDING_LATTICE.meet(rep, sharded) == SHARDING_LATTICE.meet(sharded, rep)

    zstd = zcp.serialization.ZstdCompression(level=3)
    assert zstd.level == 3
    assert zstd.codec_name == "zstd"
    assert isinstance(zstd, ztypes.CompressionSpecProtocol)
    assert zcp.type_handlers.ZstdCompression is ztypes.ZstdCompression
    base_handler = zcp.BasePyTreeCheckpointHandler(compression_spec=zstd)
    assert base_handler.compression_spec == zstd
    pytree_handler = zcp.PyTreeCheckpointHandler(compression_spec=zstd)
    assert pytree_handler.compression_spec == zstd
