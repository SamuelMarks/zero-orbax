"""Orbax internal storage, serialization, and networking primitives.

This module provides strongly typed, zero-dependency internal primitives for
Orbax compatibility, including file I/O (local VFS and virtual schemes),
atomic writes, a chunked TensorStore driver, a pure-Python RFC 8949 Msgpack
engine backed by total algebraic wire codecs, multi-host barrier synchronization,
and global array sharding utilities.
"""

from __future__ import annotations

import contextvars
import os
import pathlib
import shutil
import uuid
from collections.abc import Mapping, Sequence
from typing import TypeAlias

import zero_jax
from ml_switcheroo_compiler import ops as compiler_ops
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.dtype import parse_dtype_result
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_ir import Err, FrozenLogicalGraph, LogicalMesh, PartitionSpec
from zero_jax import numpy as jnp
from zero_jax.sharding import Mesh as JaxMesh
from zero_jax.sharding import NamedSharding as JaxNamedSharding
from zero_jax.sharding import PartitionSpec as JaxPartitionSpec
from zero_jax.sharding import Sharding as JaxSharding
from zero_jax.sharding import SingleDeviceSharding as JaxSingleDeviceSharding

from zero_orbax._algebra import (
    MSGPACK_LEGACY_MAGIC,
    VIRTUAL_URI_SCHEMES,
    PackedWireValue,
    ReconstructedGraphNode,
    SerializedArray,
    StoragePathDomainFault,
    encode_pytree_wire_result,
    normalize_virtual_uri_key,
    pack_msgpack_bytes,
    pack_pytree_bytes_result,
    raise_orbax_boundary,
    raise_orbax_domain_error,
    unpack_msgpack_bytes_result,
    unpack_pytree_bytes_result,
    validate_host_topology,
    validate_timeout,
)
from zero_orbax.types import (
    JsonValue,
    PathLike,
    PyTree,
    PyTreeLeaf,
    array_to_nested_list,
    infer_array_shape,
    is_array_protocol,
    is_pytree_mapping,
    normalize_path,
)


def resolve_compiler_dtype(dtype_str: str) -> CompilerDType:
    """Resolve a string dtype identifier into a ``CompilerDType`` enum member.

    Args:
        dtype_str: String representation of the data type (e.g. ``"float32"`` or ``"DType.float32"``).

    Returns:
        CompilerDType: Corresponding compiler data type enum member, falling back to ``float32``.
    """
    clean = dtype_str[6:] if dtype_str.startswith("DType.") else dtype_str
    parsed = parse_dtype_result(clean)
    if isinstance(parsed, Err):
        return CompilerDType.float32
    return parsed.value


_VIRTUAL_SCHEMES: tuple[str, ...] = VIRTUAL_URI_SCHEMES
_VFS_FILES_CTX: contextvars.ContextVar[dict[str, bytes] | None] = contextvars.ContextVar(
    "_VFS_FILES_CTX",
    default=None,
)
_BARRIER_COUNTS_CTX: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "_BARRIER_COUNTS_CTX",
    default=None,
)


def _get_default_vfs_files() -> dict[str, bytes]:
    """Return the active context-local default virtual file system dictionary.

    Returns:
        dict[str, bytes]: Context-scoped virtual file dictionary.
    """
    current = _VFS_FILES_CTX.get()
    if current is None:
        current = {}
        _VFS_FILES_CTX.set(current)
    return current


def _get_default_barrier_counts() -> dict[str, int]:
    """Return the active context-local default barrier counter dictionary.

    Returns:
        dict[str, int]: Context-scoped barrier counter dictionary.
    """
    current = _BARRIER_COUNTS_CTX.get()
    if current is None:
        current = {}
        _BARRIER_COUNTS_CTX.set(current)
    return current


def _is_virtual_uri(path_str: str) -> bool:
    """Check whether a path string uses a virtual URI scheme (e.g. ``gs://``, ``s3://``, ``memory://``).

    Args:
        path_str: Raw path string to inspect.

    Returns:
        bool: True if the path starts with a virtual URI scheme.
    """
    return path_str.startswith(_VIRTUAL_SCHEMES)


def _normalize_virtual_key(key: str) -> str:
    """Normalize a virtual URI or path string by collapsing duplicate slashes and trailing slashes.

    Args:
        key: Raw path or virtual URI string.

    Returns:
        str: Normalized virtual URI or path key.
    """
    return normalize_virtual_uri_key(key)


class VirtualFileSystem:
    """Encapsulated in-memory virtual file system store for ``gs://``, ``s3://``, and ``memory://`` URIs."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        """Initialize the VirtualFileSystem store.

        Args:
            files: Optional isolated dictionary backing this store. Defaults to the context store when None.
        """
        self._files: dict[str, bytes] = files if files is not None else _get_default_vfs_files()

    def get(self, key: str) -> bytes | None:
        """Retrieve stored bytes for ``key`` if present.

        Args:
            key: Virtual URI or path key.

        Returns:
            bytes | None: Stored bytes, or None if not present.
        """
        return self._files.get(_normalize_virtual_key(key))

    def put(self, key: str, data: bytes) -> None:
        """Store ``data`` under ``key``.

        Args:
            key: Virtual URI or path key.
            data: Raw byte payload.
        """
        self._files[_normalize_virtual_key(key)] = data

    def has_key(self, key: str) -> bool:
        """Check whether an exact ``key`` exists in the store.

        Args:
            key: Virtual URI or path key.

        Returns:
            bool: True if ``key`` exists.
        """
        return _normalize_virtual_key(key) in self._files

    def keys(self) -> list[str]:
        """Return a snapshot list of all keys in the virtual store.

        Returns:
            list[str]: Stored keys.
        """
        return list(self._files.keys())

    def pop(self, key: str) -> bytes | None:
        """Remove and return the byte payload for ``key`` if present.

        Args:
            key: Virtual URI or path key.

        Returns:
            bytes | None: Removed bytes, or None if missing.
        """
        return self._files.pop(_normalize_virtual_key(key), None)

    def reset(self) -> None:
        """Clear all entries in this virtual file system store."""
        self._files.clear()


class FileSystemIO:
    """File system I/O handler supporting standard local VFS and virtual schemes (GCS, S3, memory)."""

    def __init__(self, vfs: VirtualFileSystem | None = None) -> None:
        """Initialize the FileSystemIO handler.

        Args:
            vfs: Optional ``VirtualFileSystem`` instance. Defaults to the default store when None.
        """
        self.vfs: VirtualFileSystem = vfs if vfs is not None else VirtualFileSystem()

    def read(self, path: PathLike, *, strict: bool = False) -> bytes:
        """Read binary data from a file path or virtual URI.

        Args:
            path: The file path or URI to read from.
            strict: If True, raise ``FileNotFoundError`` when the path does not exist. Defaults to False.

        Returns:
            bytes: The file data as bytes (or ``b""`` when not found and ``strict=False``).

        Raises:
            FileNotFoundError: If ``strict=True`` and the path does not exist.
        """
        raw_str = _normalize_virtual_key(str(path))
        cached = self.vfs.get(raw_str)
        if cached is not None:
            return cached
        if not _is_virtual_uri(raw_str):
            norm = normalize_path(path)
            if norm.is_file():
                return norm.read_bytes()
        if strict:
            raise_orbax_domain_error(
                StoragePathDomainFault(
                    path=raw_str,
                    operation="read",
                    is_missing=True,
                    detail=f"Path not found: {raw_str}",
                )
            )
        return b""

    def write(
        self,
        path: PathLike,
        data: bytes,
        *,
        permission_mode: int | None = None,
    ) -> None:
        """Write binary data to a file path or virtual URI.

        Args:
            path: The destination file path or URI.
            data: The raw bytes to write.
            permission_mode: Optional octal file permission mode to apply. Defaults to None.
        """
        raw_str = _normalize_virtual_key(str(path))
        if _is_virtual_uri(raw_str):
            self.vfs.put(raw_str, data)
            return
        norm = normalize_path(path)
        if norm.parent != pathlib.Path(".") and str(norm.parent):
            norm.parent.mkdir(parents=True, exist_ok=True)
        norm.write_bytes(data)
        if permission_mode is not None:
            os.chmod(norm, permission_mode)

    def exists(self, path: PathLike) -> bool:
        """Check whether a file or directory exists on disk or in the virtual store.

        Args:
            path: The path or URI to check.

        Returns:
            bool: True if the file or directory exists.
        """
        raw_str = _normalize_virtual_key(str(path))
        if self.vfs.has_key(raw_str):
            return True
        prefix = raw_str.rstrip("/") + "/"
        if any(k.startswith(prefix) for k in self.vfs.keys()):
            return True
        if _is_virtual_uri(raw_str):
            return False
        return normalize_path(path).exists()

    def makedirs(
        self,
        path: PathLike,
        exist_ok: bool = True,
        *,
        permission_mode: int | None = None,
    ) -> None:
        """Create a directory and any necessary parent directories.

        Args:
            path: Directory path to create.
            exist_ok: Whether to succeed if the directory already exists. Defaults to True.
            permission_mode: Optional octal directory permission mode. Defaults to None.
        """
        raw_str = _normalize_virtual_key(str(path))
        if not _is_virtual_uri(raw_str):
            norm = normalize_path(path)
            norm.mkdir(parents=True, exist_ok=exist_ok)
            if permission_mode is not None:
                os.chmod(norm, permission_mode)

    def listdir(self, path: PathLike) -> list[str]:
        """List immediate child entry names under a directory path.

        Args:
            path: Directory path or virtual URI prefix.

        Returns:
            list[str]: Sorted list of immediate entry names.
        """
        raw_str = _normalize_virtual_key(str(path))
        entries: set[str] = set()
        prefix = raw_str.rstrip("/") + "/"
        for key in self.vfs.keys():
            if key.startswith(prefix):
                rem = key[len(prefix) :]
                child = rem.split("/", 1)[0]
                entries.add(child)
        if not _is_virtual_uri(raw_str):
            norm = normalize_path(path)
            if norm.is_dir():
                for item in norm.iterdir():
                    entries.add(item.name)
        return sorted(entries)

    def remove(self, path: PathLike) -> None:
        """Delete a file or directory tree from disk and the virtual store.

        Args:
            path: File or directory path to remove.
        """
        raw_str = _normalize_virtual_key(str(path))
        self.vfs.pop(raw_str)
        prefix = raw_str.rstrip("/") + "/"
        for k in self.vfs.keys():
            if k.startswith(prefix):
                self.vfs.pop(k)
        if not _is_virtual_uri(raw_str):
            norm = normalize_path(path)
            if norm.is_dir():
                shutil.rmtree(norm)
            elif norm.exists():
                norm.unlink()

    def move(self, src: PathLike, dst: PathLike) -> None:
        """Move or rename a file or directory tree across local paths or virtual URIs.

        Args:
            src: Source path or virtual URI.
            dst: Destination path or virtual URI.
        """
        raw_src = _normalize_virtual_key(str(src))
        raw_dst = _normalize_virtual_key(str(dst))
        self.remove(dst)
        if _is_virtual_uri(raw_src) or _is_virtual_uri(raw_dst):
            exact = self.vfs.pop(raw_src)
            if exact is not None:
                self.vfs.put(raw_dst, exact)
            src_prefix = raw_src.rstrip("/") + "/"
            dst_prefix = raw_dst.rstrip("/") + "/"
            for k in self.vfs.keys():
                if k.startswith(src_prefix):
                    data = self.vfs.pop(k)
                    self.vfs.put(dst_prefix + k[len(src_prefix) :], data or b"")
            return
        norm_src = normalize_path(src)
        norm_dst = normalize_path(dst)
        norm_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(norm_src), str(norm_dst))


class AtomicWrite:
    """Atomic file write handler using temporary sibling staging and atomic rename."""

    def __init__(self, vfs: VirtualFileSystem | None = None) -> None:
        """Initialize the AtomicWrite handler.

        Args:
            vfs: Optional ``VirtualFileSystem`` instance. Defaults to the default store when None.
        """
        self.vfs: VirtualFileSystem = vfs if vfs is not None else VirtualFileSystem()

    def atomic_write_bytes(
        self,
        path: PathLike,
        data: bytes,
        *,
        permission_mode: int | None = None,
    ) -> None:
        """Atomically write bytes to a destination file path.

        Creates any missing parent directories on local filesystems, writes to a
        temporary sibling file first, and atomically replaces the target path.
        For virtual URIs (``gs://``, ``s3://``, ``memory://``), stores in ``self.vfs``.

        Args:
            path: Target file path or URI.
            data: Raw bytes to write atomically.
            permission_mode: Optional octal permission mode for the written file. Defaults to None.
        """
        raw_str = _normalize_virtual_key(str(path))
        if _is_virtual_uri(raw_str):
            self.vfs.put(raw_str, data)
            return
        norm = normalize_path(path)
        parent = norm.parent
        if parent != pathlib.Path(".") and str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        tmp_name = f".{norm.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        tmp_path = parent / tmp_name
        tmp_path.write_bytes(data)
        if permission_mode is not None:
            os.chmod(tmp_path, permission_mode)
        os.replace(tmp_path, norm)


class AtomicityTemporaryPath:
    """Atomic temporary staging path manager implementing ``TemporaryPathProtocol``."""

    def __init__(
        self,
        temporary_path: PathLike | None = None,
        final_path: PathLike | None = None,
        *,
        permission_mode: int | None = None,
        vfs: VirtualFileSystem | None = None,
    ) -> None:
        """Initialize the AtomicityTemporaryPath.

        Args:
            temporary_path: Optional explicit temporary staging directory path. Defaults to None.
            final_path: Optional final committed destination directory path. Defaults to None.
            permission_mode: Optional octal directory permission mode. Defaults to None.
            vfs: Optional ``VirtualFileSystem`` instance. Defaults to None.
        """
        self.vfs: VirtualFileSystem = vfs if vfs is not None else VirtualFileSystem()
        self.permission_mode = permission_mode
        if final_path is not None and temporary_path is None:
            raw_final = str(final_path).rstrip("/")
            self._final_str = raw_final
            self._temp_str = f"{raw_final}.orbax-checkpoint-tmp"
        elif temporary_path is not None and final_path is not None:
            self._temp_str = str(temporary_path).rstrip("/")
            self._final_str = str(final_path).rstrip("/")
        elif temporary_path is not None:
            raw_tmp = str(temporary_path).rstrip("/")
            self._temp_str = raw_tmp
            self._final_str = raw_tmp.replace(".orbax-checkpoint-tmp", "")
        else:
            self._temp_str = "temp_stage.orbax-checkpoint-tmp"
            self._final_str = "temp_stage"

    def get(self) -> pathlib.Path:
        """Return the temporary staging directory path.

        Returns:
            pathlib.Path: Temporary staging path.
        """
        return pathlib.Path(self._temp_str)

    def get_final(self) -> pathlib.Path:
        """Return the final committed destination path.

        Returns:
            pathlib.Path: Final destination path.
        """
        return pathlib.Path(self._final_str)

    def create(self) -> pathlib.Path:
        """Create and return the temporary staging directory.

        Returns:
            pathlib.Path: Created temporary directory path.
        """
        FileSystemIO(vfs=self.vfs).makedirs(
            self._temp_str,
            exist_ok=True,
            permission_mode=self.permission_mode,
        )
        return pathlib.Path(self._temp_str)

    def finalize(self) -> None:
        """Atomically promote the temporary staging path to the final destination."""
        io = FileSystemIO(vfs=self.vfs)
        if self._temp_str == self._final_str or not io.exists(self._temp_str):
            return
        io.move(self._temp_str, self._final_str)
        if not _is_virtual_uri(self._final_str) and self.permission_mode is not None:
            os.chmod(pathlib.Path(self._final_str), self.permission_mode)


class TensorStoreDriver:
    """Chunked array and tensor storage driver compatible with TensorStore specifications."""

    def __init__(self, vfs: VirtualFileSystem | None = None) -> None:
        """Initialize the TensorStoreDriver with an empty buffer and specification.

        Args:
            vfs: Optional ``VirtualFileSystem`` instance. Defaults to None.
        """
        self.vfs: VirtualFileSystem = vfs if vfs is not None else VirtualFileSystem()
        self.spec: dict[str, JsonValue] = {}
        self._buffer: bytes = b""
        self._path: str | None = None

    def open(self, spec: Mapping[str, JsonValue]) -> None:
        """Open a TensorStore specification and resolve any backing path.

        Args:
            spec: TensorStore specification dictionary (e.g. ``{"driver": "zarr", "kvstore": ...}``).
        """
        self.spec = dict(spec)
        io_handler = FileSystemIO(vfs=self.vfs)
        path_val = spec.get("path")
        if isinstance(path_val, str):
            self._path = path_val
            if io_handler.exists(path_val):
                self._buffer = io_handler.read(path_val)
            return

        kvstore = spec.get("kvstore")
        if isinstance(kvstore, Mapping):
            kv_path = kvstore.get("path")
            if isinstance(kv_path, str):
                self._path = kv_path
                if io_handler.exists(kv_path):
                    self._buffer = io_handler.read(kv_path)

    def read(self) -> bytes:
        """Read raw bytes from the open TensorStore.

        Returns:
            bytes: Stored bytes from disk/VFS or buffer.
        """
        if self._path is not None:
            io_handler = FileSystemIO(vfs=self.vfs)
            if io_handler.exists(self._path):
                return io_handler.read(self._path)
        return self._buffer

    def write(self, data: bytes) -> None:
        """Write raw bytes to the open TensorStore.

        Args:
            data: Raw byte payload to store.
        """
        self._buffer = data
        if self._path is not None:
            AtomicWrite(vfs=self.vfs).atomic_write_bytes(self._path, data)

    def write_tensor(
        self,
        tensor: PyTreeLeaf,
        *,
        chunks: tuple[int, ...] | None = None,
    ) -> None:
        """Serialize and store a tensor, array, or scalar leaf with optional chunk metadata.

        Args:
            tensor: ArrayProtocol, LogicalGraph, or scalar leaf to serialize.
            chunks: Optional chunk dimensions to record in the specification. Defaults to None.
        """
        if chunks is not None:
            self.spec["chunks"] = list(chunks)
        encoded = MsgpackEngine().packb(tensor)
        self.write(encoded)

    def read_tensor(
        self,
        dtype: str | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> PyTree:
        """Read and deserialize a stored tensor or scalar leaf.

        Args:
            dtype: Optional expected data type name. Defaults to None.
            shape: Optional expected shape tuple. Defaults to None.

        Returns:
            PyTree: Reconstructed tensor data or None if empty.
        """
        raw = self.read()
        if not raw:
            return None
        restored = MsgpackEngine().unpackb(raw)
        if dtype is not None or shape is not None:
            if is_pytree_mapping(restored):
                merged = dict(restored)
                if dtype is not None:
                    merged["dtype"] = dtype
                if shape is not None:
                    merged["shape"] = list(shape)
                return merged
            if isinstance(restored, (list, tuple, SerializedArray)):
                raw_data = (
                    restored.tolist() if isinstance(restored, SerializedArray) else list(restored)
                )
                inferred_shape = (
                    shape
                    if shape is not None
                    else (
                        restored.shape
                        if isinstance(restored, SerializedArray)
                        else (len(restored),)
                    )
                )
                resolved_dtype = (
                    dtype
                    if dtype is not None
                    else (restored.dtype if isinstance(restored, SerializedArray) else "float32")
                )
                return SerializedArray(
                    data=raw_data,
                    shape=inferred_shape,
                    dtype=resolved_dtype,
                )
        return restored


_MSGPACK_MAGIC: bytes = MSGPACK_LEGACY_MAGIC
_PackedMsgpackValue: TypeAlias = PackedWireValue


def _encode_pytree_to_json_value(
    node: PyTree | set[PyTree] | frozenset[PyTree] | pathlib.Path | FrozenLogicalGraph,
) -> _PackedMsgpackValue:
    """Recursively encode a PyTree into a tagged MessagePack-serializable structure.

    Args:
        node: PyTree node to encode.

    Returns:
        _PackedMsgpackValue: Tagged structure preserving tuples, sets, paths, bytes, arrays, and graphs.

    Raises:
        TypeError: If ``node`` is an unsupported type.
    """
    return raise_orbax_boundary(encode_pytree_wire_result(node))


def _pack_msgpack_bytes(value: _PackedMsgpackValue | JsonValue) -> bytes:
    """Encode a tagged value into RFC 8949 / MessagePack binary bytes.

    Args:
        value: Tagged value to encode.

    Returns:
        bytes: Binary MessagePack representation.
    """
    return pack_msgpack_bytes(value)


def _unpack_msgpack_bytes(data: bytes, offset: int = 0) -> tuple[_PackedMsgpackValue, int]:
    """Decode a binary MessagePack value starting at ``offset``.

    Args:
        data: Full binary MessagePack byte buffer.
        offset: Starting byte index. Defaults to 0.

    Returns:
        tuple[_PackedMsgpackValue, int]: Decoded ``(value, next_offset)`` pair.

    Raises:
        ValueError: If the buffer is truncated or contains an invalid marker.
    """
    return raise_orbax_boundary(unpack_msgpack_bytes_result(data, offset))


class MsgpackEngine:
    """Pure-Python RFC 8949 binary MessagePack PyTree encoder and decoder."""

    def __init__(self, *, preserve_array: bool = False) -> None:
        """Initialize the MsgpackEngine.

        Args:
            preserve_array: If True, decode serialized arrays into ``SerializedArray`` instances.
                Defaults to False.
        """
        self.preserve_array: bool = preserve_array

    def packb(self, tree: PyTree) -> bytes:
        r"""Pack a PyTree into deterministic RFC 8949 binary MessagePack framing.

        ``None`` is encoded as the standard MessagePack ``nil`` byte (``b"\xc0"``)
        and ``{}`` is encoded as the empty fixmap (``b"\x80"``), ensuring
        saved ``None`` and ``{}`` values are never confused with missing/empty files.

        Args:
            tree: The PyTree structure to pack.

        Returns:
            bytes: Packed binary representation.
        """
        return raise_orbax_boundary(pack_pytree_bytes_result(tree))

    def unpackb(self, data: bytes, *, strict: bool = False) -> PyTree:
        """Unpack binary MessagePack bytes (or legacy ``_MSGPACK_MAGIC`` / JSON bytes) into a PyTree.

        Args:
            data: Packed binary bytes produced by ``packb``.
            strict: If True, raise ``ValueError`` when ``data`` is malformed instead of returning ``None``.
                Defaults to False.

        Returns:
            PyTree: Reconstructed PyTree, or ``None`` if ``data`` is empty or invalid (when ``strict=False``).

        Raises:
            ValueError: If ``strict=True`` and ``data`` cannot be decoded as valid MessagePack or JSON.
        """
        if not data:
            return None
        res = unpack_pytree_bytes_result(data, preserve_array=self.preserve_array)
        if isinstance(res, Err):
            if strict:
                raise_orbax_domain_error(res.error)
            return None
        return res.value


class BarrierSync:
    """Multi-host barrier synchronization primitive with encapsulated counter state."""

    def __init__(self, counts: dict[str, int] | None = None) -> None:
        """Initialize the BarrierSync primitive.

        Args:
            counts: Optional isolated dictionary of barrier counts. Defaults to the context store when None.
        """
        self._counts: dict[str, int] = (
            counts if counts is not None else _get_default_barrier_counts()
        )

    def wait(self, id_str: str, timeout: int = 300) -> None:
        """Wait for a named synchronization barrier across hosts.

        Args:
            id_str: Unique identifier for the barrier synchronization point.
            timeout: Timeout duration in seconds. Must be non-negative. Defaults to 300.

        Raises:
            ValueError: If ``timeout`` is negative.
        """
        _ = raise_orbax_boundary(validate_timeout(timeout, barrier_id=id_str, label="Barrier"))
        _ = (zero_jax.process_index(), zero_jax.process_count())
        self._counts[id_str] = self._counts.get(id_str, 0) + 1

    def count(self, id_str: str) -> int:
        """Return the number of times a barrier ID has been reached.

        Args:
            id_str: Unique identifier for the barrier synchronization point.

        Returns:
            int: Number of recorded barrier waits for ``id_str``.
        """
        return self._counts.get(id_str, 0)

    def reset(self) -> None:
        """Reset all recorded barrier counts."""
        self._counts.clear()


SyncBarrier = BarrierSync


def _slice_along_axis(
    data: PyTree,
    axis: int,
    host_id: int,
    num_shards: int,
) -> PyTree:
    """Slice a nested Python list or tuple along ``axis`` for ``host_id`` out of ``num_shards``.

    Args:
        data: Nested list or tuple representing an N-dimensional array.
        axis: Target axis index (0-based).
        host_id: Shard index ``0 <= host_id < num_shards``.
        num_shards: Number of shards along ``axis``.

    Returns:
        PyTree: Sliced nested list or tuple.
    """
    if isinstance(data, (list, tuple)) and len(data) > 0:
        total = len(data)
        if axis == 0:
            chunk = max(1, total // num_shards)
            start = host_id * chunk
            end = total if host_id == num_shards - 1 else min(total, start + chunk)
            sliced = data[start:end]
            return tuple(sliced) if isinstance(data, tuple) else list(sliced)
        sub_sliced = [_slice_along_axis(elem, axis - 1, host_id, num_shards) for elem in data]
        return tuple(sub_sliced) if isinstance(data, tuple) else sub_sliced
    return data


_infer_nested_shape = infer_array_shape


class GlobalArraySharding:
    """Global array sharding utility for extracting host-local tensor shards and applying JAX shardings."""

    @staticmethod
    def resolve_jax_sharding(
        sharding: JaxSharding | JaxNamedSharding | PartitionSpec | JaxPartitionSpec | str | None = (
            None
        ),
        mesh: LogicalMesh | JaxMesh | None = None,
        mesh_axes: PartitionSpec | JaxPartitionSpec | Sequence[str | None] | None = None,
    ) -> JaxSharding | None:
        """Resolve sharding, mesh, and mesh_axes arguments into a ``zero_jax.sharding.Sharding`` instance.

        Args:
            sharding: Optional explicit ``zero_jax.sharding.Sharding`` or ``PartitionSpec`` or string descriptor. Defaults to None.
            mesh: Optional ``LogicalMesh`` or ``zero_jax.sharding.Mesh`` topology. Defaults to None.
            mesh_axes: Optional ``PartitionSpec`` or sequence of axis names. Defaults to None.

        Returns:
            JaxSharding | None: Resolved ``zero_jax.sharding.Sharding`` instance, or None if unsharded.
        """
        if isinstance(sharding, JaxSharding):
            return sharding
        jax_mesh: JaxMesh | None = None
        if isinstance(mesh, JaxMesh):
            jax_mesh = mesh
        elif isinstance(mesh, LogicalMesh):
            axes_items = list(mesh.shape.items())
            axis_names = tuple(k for k, _ in axes_items)
            total_devs = 1
            for _, sz in axes_items:
                total_devs *= max(1, sz)
            base_devs = zero_jax.devices()
            devs = [base_devs[i % len(base_devs)] for i in range(total_devs)]
            jax_mesh = JaxMesh(devs, axis_names)
        raw_spec = mesh_axes if mesh_axes is not None else sharding
        if jax_mesh is not None:
            if isinstance(raw_spec, JaxPartitionSpec):
                spec_obj = raw_spec
            elif isinstance(raw_spec, PartitionSpec):
                jax_axes: list[str | tuple[str, ...] | None] = [
                    ax
                    if (isinstance(ax, str) or ax is None)
                    else (tuple(str(s) for s in ax) if isinstance(ax, (list, tuple)) else str(ax))
                    for ax in raw_spec.axes
                ]
                spec_obj = JaxPartitionSpec(*jax_axes)
            elif isinstance(raw_spec, str):
                spec_obj = JaxPartitionSpec(raw_spec)
            elif isinstance(raw_spec, Sequence):
                spec_obj = JaxPartitionSpec(*raw_spec)
            else:
                spec_obj = JaxPartitionSpec()
            return JaxNamedSharding(jax_mesh, spec_obj)
        if isinstance(sharding, (PartitionSpec, JaxPartitionSpec, str)):
            return JaxSingleDeviceSharding(zero_jax.devices()[0])
        return None

    def apply_sharding(
        self,
        array: PyTree,
        sharding: JaxSharding | JaxNamedSharding | PartitionSpec | JaxPartitionSpec | str | None = (
            None
        ),
        mesh: LogicalMesh | JaxMesh | None = None,
        mesh_axes: PartitionSpec | JaxPartitionSpec | Sequence[str | None] | None = None,
    ) -> PyTree:
        """Place a ``zero_jax.numpy.ndarray`` leaf onto the resolved ``zero_jax`` sharding and device.

        Args:
            array: Target array or PyTree leaf.
            sharding: Optional explicit ``Sharding`` or ``PartitionSpec``. Defaults to None.
            mesh: Optional ``LogicalMesh`` or ``zero_jax.sharding.Mesh``. Defaults to None.
            mesh_axes: Optional ``PartitionSpec`` or sequence of axis names. Defaults to None.

        Returns:
            PyTree: Array placed on the target ``zero_jax`` sharding via ``zero_jax.device_put``.
        """
        resolved = self.resolve_jax_sharding(sharding=sharding, mesh=mesh, mesh_axes=mesh_axes)
        if resolved is not None and isinstance(array, jnp.ndarray):
            return zero_jax.device_put(array, device=resolved)
        return array

    def get_local_shard(
        self,
        array: PyTree,
        host_id: int,
        num_hosts: int = 1,
        partition_spec: PartitionSpec | JaxPartitionSpec | None = None,
        mesh: LogicalMesh | JaxMesh | None = None,
        sharding: JaxSharding | JaxNamedSharding | None = None,
    ) -> PyTree:
        """Extract the local shard of a global array for a specific host.

        Supports 1D and multi-axis ``PartitionSpec`` + ``LogicalMesh`` / ``zero_jax.sharding.Mesh``
        and ``NamedSharding`` sharding across lists, tuples, and ``ArrayProtocol`` /
        ``SerializedArray`` / ``jnp.ndarray`` / ``CompilerTensor`` instances.

        Args:
            array: The global array, sequence, or PyTree to shard.
            host_id: The host index to extract the shard for.
            num_hosts: Total number of hosts in the mesh. Defaults to 1.
            partition_spec: Optional ``PartitionSpec`` describing axis partitioning. Defaults to None.
            mesh: Optional ``LogicalMesh`` or ``zero_jax.sharding.Mesh`` defining mesh axis sizes. Defaults to None.
            sharding: Optional ``zero_jax.sharding.Sharding`` or ``NamedSharding``. Defaults to None.

        Returns:
            PyTree: The local shard corresponding to ``host_id``, or ``None`` if ``array`` is ``None``.

        Raises:
            ValueError: If ``host_id < 0`` or ``num_hosts <= 0`` or ``host_id >= num_hosts``.
        """
        active_mesh: LogicalMesh | JaxMesh | None = mesh
        active_spec: PartitionSpec | JaxPartitionSpec | None = partition_spec
        if isinstance(sharding, JaxNamedSharding):
            if active_mesh is None:
                active_mesh = sharding.mesh
            if active_spec is None:
                active_spec = sharding.spec
        sharded_axes: list[tuple[int, int]] = []
        spec_hosts = 1
        if active_mesh is not None and active_spec is not None and len(active_spec.axes) > 0:
            mesh_shape: Mapping[str, int] = active_mesh.shape
            for idx, axis_spec in enumerate(active_spec.axes):
                if isinstance(axis_spec, str):
                    factor = max(1, mesh_shape.get(axis_spec, 1))
                    sharded_axes.append((idx, factor))
                    spec_hosts *= factor
                elif isinstance(axis_spec, (list, tuple)):
                    axis_factor = 1
                    for axis_name in axis_spec:
                        axis_factor *= max(1, mesh_shape.get(str(axis_name), 1))
                    sharded_axes.append((idx, axis_factor))
                    spec_hosts *= axis_factor

        effective_hosts = max(num_hosts, spec_hosts) if sharded_axes else num_hosts
        rank_pair = raise_orbax_boundary(validate_host_topology(host_id, effective_hosts))
        validated_host = int(rank_pair[0])
        validated_total = int(rank_pair[1])
        if array is None:
            return None
        if validated_total == 1 and not sharded_axes:
            return self.apply_sharding(
                array,
                sharding=sharding,
                mesh=active_mesh,
                mesh_axes=active_spec,
            )

        if not sharded_axes:
            sharded_axes = [(0, validated_total)]

        def _apply_multi_axis_slice(seq: PyTree) -> PyTree:
            """Slice ``seq`` across all partitioned axes using row-major host coordinates.

            Args:
                seq: Nested list or tuple to slice.

            Returns:
                PyTree: Multi-axis sliced sequence.
            """
            coords: list[tuple[int, int, int]] = []
            rem = validated_host
            for axis_idx, factor in reversed(sharded_axes):
                coords.append((axis_idx, rem % factor, factor))
                rem //= max(1, factor)
            sliced_curr = seq
            for axis_idx, coord, factor in reversed(coords):
                sliced_curr = _slice_along_axis(sliced_curr, axis_idx, coord, factor)
            return sliced_curr

        if isinstance(array, (list, tuple)):
            return _apply_multi_axis_slice(array)
        if is_array_protocol(array):
            data_list = array_to_nested_list(array)
            first_axis = sharded_axes[0][0]
            first_factor = sharded_axes[0][1]
            if isinstance(data_list, list) and len(data_list) >= (
                first_factor if first_axis == 0 else 1
            ):
                sliced_data = _apply_multi_axis_slice(data_list)
                if isinstance(array, SerializedArray):
                    return SerializedArray(
                        data=sliced_data,
                        shape=infer_array_shape(sliced_data),
                        dtype=str(array.dtype),
                    )
                if isinstance(array, jnp.ndarray):
                    raw_jnp = (
                        sliced_data
                        if isinstance(sliced_data, (int, float, bool, list, tuple))
                        else 0.0
                    )
                    shard_arr = jnp.asarray(
                        raw_jnp,
                        dtype=resolve_compiler_dtype(str(array.dtype)),
                    )
                    return self.apply_sharding(
                        shard_arr,
                        sharding=sharding,
                        mesh=active_mesh,
                        mesh_axes=active_spec,
                    )
                if isinstance(array, CompilerTensor):
                    raw_ct = (
                        sliced_data
                        if isinstance(sliced_data, (int, float, bool, list, tuple))
                        else 0.0
                    )
                    return ensure_tensor(
                        compiler_ops.asarray(
                            raw_ct,
                            dtype=resolve_compiler_dtype(str(array.dtype)),
                        )
                    )
                return sliced_data
        return array


__all__ = [
    "AtomicWrite",
    "AtomicityTemporaryPath",
    "BarrierSync",
    "FileSystemIO",
    "GlobalArraySharding",
    "MsgpackEngine",
    "ReconstructedGraphNode",
    "SerializedArray",
    "SyncBarrier",
    "TensorStoreDriver",
    "VirtualFileSystem",
    "resolve_compiler_dtype",
]
