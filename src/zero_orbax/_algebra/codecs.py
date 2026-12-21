"""Total RFC 8949 MessagePack, JSON metadata, FrozenTensorArchive, and Export wire Codecs."""

from __future__ import annotations

import json
import math
import pathlib
import struct
from collections.abc import Mapping, Sequence
from typing import TypeAlias, Union

from ml_switcheroo_compiler import (
    FROZEN_TENSOR_ARCHIVE_CODEC,
    FROZEN_TENSOR_ARCHIVE_EQ,
    FrozenTensorArchive,
)
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_ir import (
    FrozenLogicalGraph,
    LogicalGraph,
    freeze_graph,
    graph_from_json_result,
    thaw_graph,
)
from ml_switcheroo_types import (
    DEVICE_STR_CODEC,
    DTYPE_STR_CODEC,
    UTF8_BYTES_STR_CODEC,
    Codec,
    CodecError,
    Err,
    IrCodecDecodeError,
    Ok,
    Result,
    compose_codec,
)

from zero_orbax._algebra.errors import (
    IrUpstreamDomainFault,
    MsgpackCodecDomainFault,
    ZeroOrbaxDomainError,
)
from zero_orbax._algebra.records import (
    ExportedArtifactRecord,
    ReconstructedGraphNode,
    SerializedArray,
)
from zero_orbax.types import (
    ArrayProtocol,
    BytesSerializableProtocol,
    GraphProtocol,
    JsonValue,
    PyTree,
    array_to_nested_list,
    is_array_protocol,
    is_pytree_dict,
)

MSGPACK_LEGACY_MAGIC: bytes = b"\x93ZMPK"

PackedWireValue: TypeAlias = Union[
    None,
    bool,
    int,
    float,
    str,
    bytes,
    list["PackedWireValue"],
    tuple["PackedWireValue", ...],
    dict[str, "PackedWireValue"],
]


def encode_pytree_wire_result(
    node: PyTree | set[PyTree] | frozenset[PyTree] | pathlib.Path | FrozenLogicalGraph,
) -> Result[ZeroOrbaxDomainError, PackedWireValue]:
    """Recursively encode a PyTree into a tagged MessagePack-serializable structure totally over ``Result``.

    Args:
        node: PyTree node, set, frozenset, ``Path``, ``LogicalGraph``, or ``FrozenLogicalGraph``.

    Returns:
        Result[ZeroOrbaxDomainError, PackedWireValue]: ``Ok`` tagged wire value or ``Err(MsgpackCodecDomainFault)``.
    """
    if node is None or isinstance(node, (bool, int, float, str, bytes)):
        return Ok(node)
    if isinstance(node, complex):
        return Ok({"__ztype__": "complex", "real": node.real, "imag": node.imag})
    if isinstance(node, pathlib.Path):
        return Ok({"__ztype__": "path", "path": str(node)})
    if isinstance(node, (set, frozenset)):
        tag_name = "set" if isinstance(node, set) else "frozenset"
        encoded_items: list[PackedWireValue] = []
        for elem in sorted(node, key=repr):
            sub_res = encode_pytree_wire_result(elem)
            if isinstance(sub_res, Err):
                return sub_res
            encoded_items.append(sub_res.value)
        return Ok({"__ztype__": tag_name, "items": encoded_items})
    if isinstance(node, FrozenLogicalGraph):
        return Ok({"__ztype__": "frozen_logical_graph", "payload": thaw_graph(node).to_json()})
    if isinstance(node, LogicalGraph):
        return Ok({"__ztype__": "logical_graph", "payload": node.to_json()})
    if isinstance(node, ArrayProtocol):
        raw_bytes = node.tobytes() if isinstance(node, BytesSerializableProtocol) else b""
        array_kind = (
            "tensor"
            if isinstance(node, CompilerTensor)
            else ("serialized_array" if isinstance(node, SerializedArray) else "jax_array")
        )
        data_res = encode_pytree_wire_result(array_to_nested_list(node))
        if isinstance(data_res, Err):
            return data_res
        return Ok(
            {
                "__ztype__": "array",
                "array_kind": array_kind,
                "shape": [int(d) for d in node.shape],
                "dtype": str(node.dtype),
                "data": data_res.value,
                "raw": raw_bytes,
            }
        )
    if isinstance(node, GraphProtocol):
        return Ok(
            {
                "__ztype__": "graph_protocol",
                "name": node.name,
                "inputs": [str(x) for x in node.inputs],
                "outputs": [str(x) for x in node.outputs],
            }
        )
    if isinstance(node, tuple):
        tup_items: list[PackedWireValue] = []
        for item in node:
            sub_res = encode_pytree_wire_result(item)
            if isinstance(sub_res, Err):
                return sub_res
            tup_items.append(sub_res.value)
        return Ok({"__ztype__": "tuple", "items": tup_items})
    if isinstance(node, Mapping):
        encoded_map: dict[str, PackedWireValue] = {}
        for k, v in node.items():
            sub_res = encode_pytree_wire_result(v)
            if isinstance(sub_res, Err):
                return sub_res
            encoded_map[str(k)] = sub_res.value
        return Ok(encoded_map)
    if isinstance(node, Sequence):
        seq_items: list[PackedWireValue] = []
        for item in node:
            sub_res = encode_pytree_wire_result(item)
            if isinstance(sub_res, Err):
                return sub_res
            seq_items.append(sub_res.value)
        return Ok(seq_items)
    return Err(
        MsgpackCodecDomainFault(
            offset=None,
            expected="supported PyTree node",
            detail=f"Unsupported PyTree node type for MessagePack serialization: {type(node)}",
            is_unsupported_type=True,
        )
    )


def decode_pytree_wire_result(
    value: PackedWireValue | JsonValue,
    *,
    preserve_array: bool = False,
) -> Result[ZeroOrbaxDomainError, PyTree]:
    """Recursively decode a tagged MessagePack/JSON wire value back into a PyTree over ``Result``.

    Args:
        value: Tagged wire structure produced by ``encode_pytree_wire_result``.
        preserve_array: When ``True``, reconstruct ``SerializedArray`` instances for array leaves.

    Returns:
        Result[ZeroOrbaxDomainError, PyTree]: ``Ok`` decoded PyTree or ``Err(ZeroOrbaxDomainError)``.
    """
    if isinstance(value, bytes):
        return Ok(value)
    if isinstance(value, list):
        decoded_list: list[PyTree] = []
        for item in value:
            sub_res = decode_pytree_wire_result(item, preserve_array=preserve_array)
            if isinstance(sub_res, Err):
                return sub_res
            decoded_list.append(sub_res.value)
        return Ok(decoded_list)
    if isinstance(value, dict):
        tag = value.get("__ztype__")
        hex_val = value.get("hex")
        if tag == "bytes" and isinstance(hex_val, str):
            return Ok(bytes.fromhex(hex_val))
        path_val = value.get("path")
        if tag == "path" and isinstance(path_val, str):
            return Ok(pathlib.Path(path_val))
        real_val = value.get("real")
        imag_val = value.get("imag")
        if (
            tag == "complex"
            and isinstance(real_val, (int, float))
            and isinstance(imag_val, (int, float))
        ):
            return Ok(complex(float(real_val), float(imag_val)))
        items_val = value.get("items")
        if tag in ("tuple", "set", "frozenset") and isinstance(items_val, list):
            decoded_seq: list[PyTree] = []
            for item in items_val:
                sub_res = decode_pytree_wire_result(item, preserve_array=preserve_array)
                if isinstance(sub_res, Err):
                    return sub_res
                decoded_seq.append(sub_res.value)
            if tag == "tuple":
                return Ok(tuple(decoded_seq))
            if tag == "set":
                return Ok(set(decoded_seq))
            return Ok(frozenset(decoded_seq))
        payload_val = value.get("payload")
        if tag in ("logical_graph", "frozen_logical_graph") and isinstance(payload_val, str):
            graph_res = graph_from_json_result(payload_val)
            if isinstance(graph_res, Err):
                return Err(IrUpstreamDomainFault(IrCodecDecodeError(codec_error=graph_res.error)))
            if tag == "frozen_logical_graph":
                return Ok(freeze_graph(graph_res.value))
            return Ok(graph_res.value)
        if tag == "graph_protocol":
            name_val = value.get("name")
            inputs_val = value.get("inputs")
            outputs_val = value.get("outputs")
            return Ok(
                ReconstructedGraphNode(
                    name=str(name_val) if name_val is not None else "",
                    inputs=[str(x) for x in inputs_val] if isinstance(inputs_val, list) else [],
                    outputs=[str(x) for x in outputs_val] if isinstance(outputs_val, list) else [],
                )
            )
        if tag == "array":
            data_res = decode_pytree_wire_result(value.get("data"), preserve_array=preserve_array)
            if isinstance(data_res, Err):
                return data_res
            decoded_data = data_res.value
            if preserve_array:
                raw_shape = value.get("shape")
                shape_tuple = (
                    tuple(int(dim) for dim in raw_shape if isinstance(dim, int))
                    if isinstance(raw_shape, list)
                    else ()
                )
                dtype_str = str(value.get("dtype", "float32"))
                raw_field = value.get("raw")
                raw_bytes = (
                    raw_field
                    if isinstance(raw_field, bytes)
                    else (bytes.fromhex(hex_val) if isinstance(hex_val, str) and hex_val else b"")
                )
                return Ok(
                    SerializedArray(
                        data=decoded_data,
                        shape=shape_tuple,
                        dtype=dtype_str,
                        raw_bytes=raw_bytes,
                    )
                )
            return Ok(decoded_data)
        decoded_dict: dict[str, PyTree] = {}
        for k, v in value.items():
            sub_res = decode_pytree_wire_result(v, preserve_array=preserve_array)
            if isinstance(sub_res, Err):
                return sub_res
            decoded_dict[k] = sub_res.value
        return Ok(decoded_dict)
    return Ok(value)


def pack_msgpack_bytes(value: PackedWireValue | JsonValue) -> bytes:
    """Encode a tagged wire value into deterministic RFC 8949 binary MessagePack bytes.

    Args:
        value: Tagged wire value to pack.

    Returns:
        bytes: Deterministic binary MessagePack payload.
    """
    if value is None:
        return b"\xc0"
    if value is False:
        return b"\xc2"
    if value is True:
        return b"\xc3"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return struct.pack(">B", value)
        if -32 <= value < 0:
            return struct.pack(">b", value)
        if 0 <= value <= 0xFF:
            return b"\xcc" + struct.pack(">B", value)
        if 0 <= value <= 0xFFFF:
            return b"\xcd" + struct.pack(">H", value)
        if 0 <= value <= 0xFFFFFFFF:
            return b"\xce" + struct.pack(">I", value)
        if 0 <= value <= 0xFFFFFFFFFFFFFFFF:
            return b"\xcf" + struct.pack(">Q", value)
        if -128 <= value < 0:
            return b"\xd0" + struct.pack(">b", value)
        if -32768 <= value < 0:
            return b"\xd1" + struct.pack(">h", value)
        if -2147483648 <= value < 0:
            return b"\xd2" + struct.pack(">i", value)
        return b"\xd3" + struct.pack(">q", value)
    if isinstance(value, float):
        return b"\xcb" + struct.pack(">d", value)
    if isinstance(value, bytes):
        n = len(value)
        if n <= 0xFF:
            return b"\xc4" + struct.pack(">B", n) + value
        if n <= 0xFFFF:
            return b"\xc5" + struct.pack(">H", n) + value
        return b"\xc6" + struct.pack(">I", n) + value
    if isinstance(value, str):
        raw = value.encode("utf-8")
        n = len(raw)
        if n <= 31:
            return struct.pack(">B", 0xA0 | n) + raw
        if n <= 0xFF:
            return b"\xd9" + struct.pack(">B", n) + raw
        if n <= 0xFFFF:
            return b"\xda" + struct.pack(">H", n) + raw
        return b"\xdb" + struct.pack(">I", n) + raw
    if isinstance(value, (list, tuple)):
        n = len(value)
        if n <= 15:
            header = struct.pack(">B", 0x90 | n)
        elif n <= 0xFFFF:
            header = b"\xdc" + struct.pack(">H", n)
        else:
            header = b"\xdd" + struct.pack(">I", n)
        return header + b"".join(pack_msgpack_bytes(item) for item in value)
    n = len(value)
    if n <= 15:
        header = struct.pack(">B", 0x80 | n)
    elif n <= 0xFFFF:
        header = b"\xde" + struct.pack(">H", n)
    else:
        header = b"\xdf" + struct.pack(">I", n)
    parts: list[bytes] = [header]
    for k in sorted(value.keys()):
        parts.append(pack_msgpack_bytes(k))
        parts.append(pack_msgpack_bytes(value[k]))
    return b"".join(parts)


def _decode_utf8_slice_result(
    data: bytes,
    start: int,
    end: int,
    label: str,
) -> Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]:
    """Validate slice bounds and UTF-8 decode ``data[start:end]`` totally over ``Result``.

    Args:
        data: Full binary MessagePack buffer.
        start: Inclusive start byte index of the string payload.
        end: Exclusive end byte index of the string payload.
        label: Marker type label (e.g. ``"fixstr"``, ``"str8"``) for diagnostics.

    Returns:
        Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]: ``Ok((text, end))`` or ``Err``.
    """
    if end > len(data):
        return Err(
            MsgpackCodecDomainFault(
                offset=start,
                expected=label,
                detail=f"Truncated {label} in MessagePack buffer.",
            )
        )
    utf8_res = UTF8_BYTES_STR_CODEC.decode(data[start:end])
    if isinstance(utf8_res, Err):
        return Err(
            MsgpackCodecDomainFault(
                offset=start,
                expected="valid UTF-8 string",
                detail=f"Invalid UTF-8 in {label}: {utf8_res.error.message}",
            )
        )
    return Ok((utf8_res.value, end))


def _unpack_msgpack_array_result(
    data: bytes,
    pos: int,
    count: int,
) -> Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]:
    """Decode ``count`` sequential MessagePack array elements starting at ``pos`` over ``Result``.

    Args:
        data: Full binary MessagePack byte buffer.
        pos: Starting offset of the first element.
        count: Number of array elements to decode.

    Returns:
        Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]: ``Ok((items, next_pos))`` or ``Err``.
    """
    items: list[PackedWireValue] = []
    curr = pos
    for _ in range(count):
        elem_res = unpack_msgpack_bytes_result(data, curr)
        if isinstance(elem_res, Err):
            return elem_res
        item, curr = elem_res.value
        items.append(item)
    return Ok((items, curr))


def _unpack_msgpack_map_result(
    data: bytes,
    pos: int,
    count: int,
) -> Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]:
    """Decode ``count`` key-value pairs from a MessagePack map starting at ``pos`` over ``Result``.

    Args:
        data: Full binary MessagePack byte buffer.
        pos: Starting offset of the first key.
        count: Number of key-value entries in the map.

    Returns:
        Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]: ``Ok((mapping, next_pos))`` or ``Err``.
    """
    result: dict[str, PackedWireValue] = {}
    curr = pos
    for _ in range(count):
        key_res = unpack_msgpack_bytes_result(data, curr)
        if isinstance(key_res, Err):
            return key_res
        key, curr = key_res.value
        val_res = unpack_msgpack_bytes_result(data, curr)
        if isinstance(val_res, Err):
            return val_res
        val, curr = val_res.value
        result[str(key)] = val
    return Ok((result, curr))


def unpack_msgpack_bytes_result(
    data: bytes,
    offset: int = 0,
) -> Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]:
    """Decode a binary RFC 8949 MessagePack value starting at ``offset`` totally over ``Result``.

    Args:
        data: Full binary MessagePack byte buffer.
        offset: Starting byte index. Defaults to 0.

    Returns:
        Result[ZeroOrbaxDomainError, tuple[PackedWireValue, int]]: ``Ok((value, next_offset))`` or ``Err``.
    """
    if offset >= len(data):
        return Err(
            MsgpackCodecDomainFault(
                offset=offset,
                expected="MessagePack marker",
                detail="Unexpected end of MessagePack buffer.",
            )
        )
    marker = data[offset]
    pos = offset + 1

    if marker <= 0x7F:
        return Ok((marker, pos))
    if marker >= 0xE0:
        return Ok((marker - 256, pos))
    if 0x80 <= marker <= 0x8F:
        return _unpack_msgpack_map_result(data, pos, marker & 0x0F)
    if 0x90 <= marker <= 0x9F:
        return _unpack_msgpack_array_result(data, pos, marker & 0x0F)
    if 0xA0 <= marker <= 0xBF:
        return _decode_utf8_slice_result(data, pos, pos + (marker & 0x1F), "fixstr")
    if marker == 0xC0:
        return Ok((None, pos))
    if marker == 0xC2:
        return Ok((False, pos))
    if marker == 0xC3:
        return Ok((True, pos))
    if marker in (0xC4, 0xC5, 0xC6):
        hdr_width = 1 if marker == 0xC4 else (2 if marker == 0xC5 else 4)
        bin_name = "bin8" if marker == 0xC4 else ("bin16" if marker == 0xC5 else "bin32")
        if pos + hdr_width > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=offset,
                    expected=f"{bin_name} length",
                    detail=f"Truncated {bin_name} length in MessagePack buffer.",
                )
            )
        fmt = ">B" if hdr_width == 1 else (">H" if hdr_width == 2 else ">I")
        length: int = struct.unpack(fmt, data[pos : pos + hdr_width])[0]
        start = pos + hdr_width
        end = start + length
        if end > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=start,
                    expected=f"{bin_name} payload",
                    detail=f"Truncated {bin_name} payload in MessagePack buffer.",
                )
            )
        return Ok((data[start:end], end))
    if marker == 0xCB:
        if pos + 8 > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=offset,
                    expected="float64",
                    detail="Truncated float64 in MessagePack buffer.",
                )
            )
        val_f: float = struct.unpack(">d", data[pos : pos + 8])[0]
        return Ok((val_f, pos + 8))
    if marker in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        int_specs: dict[int, tuple[int, str, str]] = {
            0xCC: (1, ">B", "uint8"),
            0xCD: (2, ">H", "uint16"),
            0xCE: (4, ">I", "uint32"),
            0xCF: (8, ">Q", "uint64"),
            0xD0: (1, ">b", "int8"),
            0xD1: (2, ">h", "int16"),
            0xD2: (4, ">i", "int32"),
            0xD3: (8, ">q", "int64"),
        }
        width, int_fmt, int_name = int_specs[marker]
        if pos + width > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=offset,
                    expected=int_name,
                    detail=f"Truncated {int_name} in MessagePack buffer.",
                )
            )
        val_i: int = struct.unpack(int_fmt, data[pos : pos + width])[0]
        return Ok((val_i, pos + width))
    if marker in (0xD9, 0xDA, 0xDB):
        hdr_width = 1 if marker == 0xD9 else (2 if marker == 0xDA else 4)
        str_name = "str8" if marker == 0xD9 else ("str16" if marker == 0xDA else "str32")
        if pos + hdr_width > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=offset,
                    expected=f"{str_name} length",
                    detail=f"Truncated {str_name} length in MessagePack buffer.",
                )
            )
        str_fmt = ">B" if hdr_width == 1 else (">H" if hdr_width == 2 else ">I")
        str_len: int = struct.unpack(str_fmt, data[pos : pos + hdr_width])[0]
        start = pos + hdr_width
        return _decode_utf8_slice_result(data, start, start + str_len, f"{str_name} payload")
    if marker in (0xDC, 0xDD):
        hdr_width = 2 if marker == 0xDC else 4
        arr_name = "array16" if marker == 0xDC else "array32"
        if pos + hdr_width > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=offset,
                    expected=f"{arr_name} length",
                    detail=f"Truncated {arr_name} length in MessagePack buffer.",
                )
            )
        arr_fmt = ">H" if hdr_width == 2 else ">I"
        arr_count: int = struct.unpack(arr_fmt, data[pos : pos + hdr_width])[0]
        return _unpack_msgpack_array_result(data, pos + hdr_width, arr_count)
    if marker in (0xDE, 0xDF):
        hdr_width = 2 if marker == 0xDE else 4
        map_name = "map16" if marker == 0xDE else "map32"
        if pos + hdr_width > len(data):
            return Err(
                MsgpackCodecDomainFault(
                    offset=offset,
                    expected=f"{map_name} length",
                    detail=f"Truncated {map_name} length in MessagePack buffer.",
                )
            )
        map_fmt = ">H" if hdr_width == 2 else ">I"
        map_count: int = struct.unpack(map_fmt, data[pos : pos + hdr_width])[0]
        return _unpack_msgpack_map_result(data, pos + hdr_width, map_count)
    return Err(
        MsgpackCodecDomainFault(
            offset=offset,
            expected="valid RFC 8949 marker",
            detail=f"Unsupported MessagePack marker: 0x{marker:02x}",
        )
    )


def pack_pytree_bytes_result(tree: PyTree) -> Result[ZeroOrbaxDomainError, bytes]:
    """Encode a PyTree into deterministic RFC 8949 binary MessagePack bytes over ``Result``.

    Args:
        tree: PyTree structure to serialize.

    Returns:
        Result[ZeroOrbaxDomainError, bytes]: ``Ok(bytes)`` or ``Err(MsgpackCodecDomainFault)``.
    """
    wire_res = encode_pytree_wire_result(tree)
    if isinstance(wire_res, Err):
        return wire_res
    return Ok(pack_msgpack_bytes(wire_res.value))


def _decode_json_text_result(text: str, context: str) -> Result[ZeroOrbaxDomainError, JsonValue]:
    """Parse a JSON text payload totally into ``Result[ZeroOrbaxDomainError, JsonValue]``.

    Args:
        text: Raw UTF-8 JSON text string.
        context: Diagnostic context label.

    Returns:
        Result[ZeroOrbaxDomainError, JsonValue]: ``Ok`` parsed JSON value or ``Err``.
    """
    try:
        parsed: JsonValue = json.loads(text)
    except json.JSONDecodeError as exc:
        return Err(
            MsgpackCodecDomainFault(
                offset=exc.pos,
                expected="valid JSON",
                detail=f"{context}: {exc}",
            )
        )
    return Ok(parsed)


def unpack_pytree_bytes_result(
    data: bytes,
    *,
    preserve_array: bool = False,
) -> Result[ZeroOrbaxDomainError, PyTree]:
    """Decode binary MessagePack bytes (or legacy ``MSGPACK_LEGACY_MAGIC`` / JSON bytes) over ``Result``.

    Args:
        data: Raw byte buffer to decode.
        preserve_array: Whether array nodes decode to ``SerializedArray``. Defaults to ``False``.

    Returns:
        Result[ZeroOrbaxDomainError, PyTree]: ``Ok`` reconstructed PyTree or ``Err``.
    """
    if not data:
        return Err(
            MsgpackCodecDomainFault(
                offset=0,
                expected="non-empty MessagePack buffer",
                detail="Empty MessagePack buffer.",
            )
        )
    if data.startswith(MSGPACK_LEGACY_MAGIC):
        payload = data[len(MSGPACK_LEGACY_MAGIC) :]
        utf8_legacy = UTF8_BYTES_STR_CODEC.decode(payload)
        if isinstance(utf8_legacy, Err):
            return Err(
                MsgpackCodecDomainFault(
                    offset=len(MSGPACK_LEGACY_MAGIC),
                    expected="UTF-8 legacy JSON",
                    detail="Invalid legacy _MSGPACK_MAGIC payload.",
                )
            )
        json_legacy = _decode_json_text_result(
            utf8_legacy.value,
            "Invalid legacy _MSGPACK_MAGIC payload",
        )
        if isinstance(json_legacy, Err):
            return Err(
                MsgpackCodecDomainFault(
                    offset=len(MSGPACK_LEGACY_MAGIC),
                    expected="legacy JSON payload",
                    detail="Invalid legacy _MSGPACK_MAGIC payload.",
                )
            )
        return decode_pytree_wire_result(json_legacy.value, preserve_array=preserve_array)

    mp_res = unpack_msgpack_bytes_result(data, 0)
    mp_detail: str
    if isinstance(mp_res, Ok):
        decoded_mp, end_pos = mp_res.value
        if end_pos == len(data):
            return decode_pytree_wire_result(decoded_mp, preserve_array=preserve_array)
        mp_detail = "Trailing bytes in MessagePack buffer."
    else:
        mp_detail = format_mp_err(mp_res.error)

    utf8_fallback = UTF8_BYTES_STR_CODEC.decode(data)
    if isinstance(utf8_fallback, Err):
        return Err(
            MsgpackCodecDomainFault(
                offset=0,
                expected="MessagePack or UTF-8 JSON",
                detail=f"Corrupt MessagePack/JSON buffer: {mp_detail}",
            )
        )
    json_fallback = _decode_json_text_result(utf8_fallback.value, "Corrupt MessagePack/JSON buffer")
    if isinstance(json_fallback, Err):
        return Err(
            MsgpackCodecDomainFault(
                offset=0,
                expected="MessagePack or JSON",
                detail=f"Corrupt MessagePack/JSON buffer: {mp_detail}",
            )
        )
    return decode_pytree_wire_result(json_fallback.value, preserve_array=preserve_array)


def format_mp_err(err: ZeroOrbaxDomainError) -> str:
    """Extract a concise diagnostic string from an internal MessagePack ``ZeroOrbaxDomainError``.

    Args:
        err: Domain fault returned by ``unpack_msgpack_bytes_result``.

    Returns:
        str: Diagnostic message.
    """
    from zero_orbax._algebra.errors import format_zero_orbax_error

    return format_zero_orbax_error(err)


def _build_msgpack_pytree_codec(*, preserve_array: bool) -> Codec[bytes, PyTree]:
    """Construct a Tier-1 ``Codec[bytes, PyTree]`` backed by RFC 8949 MessagePack framing.

    Args:
        preserve_array: Whether decoded arrays reconstruct ``SerializedArray`` instances.

    Returns:
        Codec[bytes, PyTree]: Bidirectional byte codec for PyTrees.
    """

    def _encode(tree: PyTree) -> bytes:
        """Encode ``tree`` to MessagePack bytes (falling back to ``repr(tree)`` string only for opaque leaves).

        Args:
            tree: PyTree value to encode.

        Returns:
            bytes: Encoded MessagePack bytes.
        """
        res = pack_pytree_bytes_result(tree)
        if isinstance(res, Err):
            return pack_msgpack_bytes(repr(tree))
        return res.value

    def _decode(wire: bytes) -> Result[CodecError, PyTree]:
        """Decode ``wire`` MessagePack bytes into ``Result[CodecError, PyTree]``.

        Args:
            wire: Raw MessagePack byte buffer.

        Returns:
            Result[CodecError, PyTree]: ``Ok(PyTree)`` or ``Err(CodecError)``.
        """
        res = unpack_pytree_bytes_result(wire, preserve_array=preserve_array)
        if isinstance(res, Err):
            return Err(
                CodecError(
                    path=("msgpack",),
                    expected="valid RFC 8949 MessagePack PyTree",
                    actual_description=f"{len(wire)} bytes",
                    message=format_mp_err(res.error),
                )
            )
        return Ok(res.value)

    return Codec(encode=_encode, decode=_decode)


MSGPACK_PYTREE_BYTES_CODEC: Codec[bytes, PyTree] = _build_msgpack_pytree_codec(preserve_array=False)
PRESERVING_MSGPACK_PYTREE_BYTES_CODEC: Codec[bytes, PyTree] = _build_msgpack_pytree_codec(
    preserve_array=True
)


def _encode_json_metadata_str(meta: dict[str, JsonValue]) -> str:
    """Serialize a metadata dictionary into canonical sorted-key JSON text.

    Args:
        meta: JSON-compatible string-keyed metadata dictionary.

    Returns:
        str: Canonical JSON text string.
    """
    return json.dumps(meta, sort_keys=True)


def _decode_json_metadata_str(wire: str) -> Result[CodecError, dict[str, JsonValue]]:
    """Decode and validate a JSON string into ``dict[str, JsonValue]``.

    Args:
        wire: Raw UTF-8 JSON string.

    Returns:
        Result[CodecError, dict[str, JsonValue]]: ``Ok`` dictionary or ``Err(CodecError)``.
    """
    parsed_res = _decode_json_text_result(wire, "Invalid JSON metadata")
    if isinstance(parsed_res, Err):
        return Err(
            CodecError(
                path=("metadata",),
                expected="JSON object",
                actual_description="malformed JSON",
                message=format_mp_err(parsed_res.error),
            )
        )
    parsed = parsed_res.value
    if not isinstance(parsed, dict):
        return Err(
            CodecError(
                path=("metadata",),
                expected="dict[str, JsonValue]",
                actual_description=type(parsed).__name__,
                message="Metadata JSON root must be a JSON object.",
            )
        )
    return Ok({str(k): v for k, v in parsed.items()})


JSON_METADATA_STR_CODEC: Codec[str, dict[str, JsonValue]] = Codec(
    encode=_encode_json_metadata_str,
    decode=_decode_json_metadata_str,
)

JSON_METADATA_BYTES_CODEC: Codec[bytes, dict[str, JsonValue]] = compose_codec(
    UTF8_BYTES_STR_CODEC,
    JSON_METADATA_STR_CODEC,
)


def _encode_export_artifact(record: ExportedArtifactRecord) -> bytes:
    """Encode an ``ExportedArtifactRecord`` into MessagePack bytes.

    Args:
        record: Immutable exported model artifact record.

    Returns:
        bytes: MessagePack-encoded artifact payload.
    """
    return MSGPACK_PYTREE_BYTES_CODEC.encode(record.to_payload_dict())


def _decode_export_artifact(wire: bytes) -> Result[CodecError, ExportedArtifactRecord]:
    """Decode MessagePack bytes into an ``ExportedArtifactRecord``.

    Args:
        wire: Raw MessagePack byte buffer from ``saved_model.msgpack``.

    Returns:
        Result[CodecError, ExportedArtifactRecord]: ``Ok(ExportedArtifactRecord)`` or ``Err(CodecError)``.
    """
    decoded_res = MSGPACK_PYTREE_BYTES_CODEC.decode(wire)
    if isinstance(decoded_res, Err):
        return decoded_res
    payload = decoded_res.value
    if not is_pytree_dict(payload):
        return Err(
            CodecError(
                path=("export_artifact",),
                expected="dict[str, PyTree]",
                actual_description=type(payload).__name__,
                message="Exported model artifact root must be a dictionary.",
            )
        )
    raw_sigs = payload.get("signature_keys")
    if not isinstance(raw_sigs, (list, tuple)):
        return Err(
            CodecError(
                path=("export_artifact", "signature_keys"),
                expected="Sequence[str]",
                actual_description=type(raw_sigs).__name__,
                message="Exported model artifact must include a sequence of signature_keys.",
            )
        )
    sig_tuple = tuple(str(s) for s in raw_sigs)
    export_ver = str(payload.get("export_version", "TF_SAVEDMODEL"))
    trainable_val = payload.get("trainable", False)
    return Ok(
        ExportedArtifactRecord(
            export_version=export_ver,
            trainable=trainable_val,
            signature_keys=sig_tuple,
            params=payload.get("params"),
            save_options=payload.get("save_options"),
        )
    )


EXPORT_ARTIFACT_BYTES_CODEC: Codec[bytes, ExportedArtifactRecord] = Codec(
    encode=_encode_export_artifact,
    decode=_decode_export_artifact,
)


def _flatten_numeric_scalars(node: PyTree) -> Result[ZeroOrbaxDomainError, list[float]]:
    """Flatten nested numeric lists, tuples, or arrays into finite ``float`` values.

    Args:
        node: Numeric scalar, sequence, or ``ArrayProtocol`` leaf.

    Returns:
        Result[ZeroOrbaxDomainError, list[float]]: ``Ok`` flat float list or ``Err``.
    """
    if is_array_protocol(node):
        return _flatten_numeric_scalars(array_to_nested_list(node))
    if isinstance(node, (list, tuple)):
        acc: list[float] = []
        for sub in node:
            sub_res = _flatten_numeric_scalars(sub)
            if isinstance(sub_res, Err):
                return sub_res
            acc.extend(sub_res.value)
        return Ok(acc)
    if not isinstance(node, bool) and isinstance(node, (int, float)) and math.isfinite(float(node)):
        return Ok([float(node)])
    return Err(
        MsgpackCodecDomainFault(
            offset=None,
            expected="finite numeric leaf",
            detail=f"FrozenTensorArchive requires finite numeric leaves, got {node!r}.",
        )
    )


def pytree_to_frozen_tensor_archive(
    tree: Mapping[str, PyTree],
) -> Result[ZeroOrbaxDomainError, FrozenTensorArchive]:
    """Lift a flat or nested string-keyed numeric PyTree into a ``FrozenTensorArchive``.

    Args:
        tree: String-keyed PyTree dictionary of numeric arrays or scalars.

    Returns:
        Result[ZeroOrbaxDomainError, FrozenTensorArchive]: ``Ok(FrozenTensorArchive)`` or ``Err``.
    """
    flat_map: dict[str, tuple[float, ...]] = {}

    def _visit(prefix: str, subtree: Mapping[str, PyTree]) -> ZeroOrbaxDomainError | None:
        """Populate ``flat_map`` with slash-delimited leaf parameter vectors.

        Args:
            prefix: Accumulated slash-delimited key prefix.
            subtree: Current mapping node.

        Returns:
            ZeroOrbaxDomainError | None: First encountered error, or ``None`` on success.
        """
        for k, v in sorted(subtree.items()):
            full_key = f"{prefix}/{k}" if prefix else str(k)
            if is_pytree_dict(v):
                err = _visit(full_key, v)
                if err is not None:
                    return err
            else:
                vals_res = _flatten_numeric_scalars(v)
                if isinstance(vals_res, Err):
                    return vals_res.error
                flat_map[full_key] = tuple(vals_res.value)
        return None

    first_err = _visit("", tree)
    if first_err is not None:
        return Err(first_err)
    return Ok(FrozenTensorArchive.from_dict(flat_map))


def frozen_tensor_archive_to_pytree(archive: FrozenTensorArchive) -> dict[str, PyTree]:
    """Reconstruct a nested PyTree dictionary of ``SerializedArray`` leaves from ``archive``.

    Args:
        archive: Immutable ``FrozenTensorArchive`` record.

    Returns:
        dict[str, PyTree]: Nested dictionary of 1-D ``float32`` ``SerializedArray`` leaves.
    """
    root: dict[str, PyTree] = {}
    for dotted_key, values in archive.entries:
        parts = dotted_key.split("/")
        curr = root
        for segment in parts[:-1]:
            existing = curr.get(segment)
            if is_pytree_dict(existing):
                curr = existing
            else:
                fresh: dict[str, PyTree] = {}
                curr[segment] = fresh
                curr = fresh
        curr[parts[-1]] = SerializedArray(
            data=list(values),
            shape=(len(values),),
            dtype="float32",
        )
    return root


__all__ = [
    "DEVICE_STR_CODEC",
    "DTYPE_STR_CODEC",
    "EXPORT_ARTIFACT_BYTES_CODEC",
    "FROZEN_TENSOR_ARCHIVE_CODEC",
    "FROZEN_TENSOR_ARCHIVE_EQ",
    "FrozenTensorArchive",
    "JSON_METADATA_BYTES_CODEC",
    "JSON_METADATA_STR_CODEC",
    "MSGPACK_LEGACY_MAGIC",
    "MSGPACK_PYTREE_BYTES_CODEC",
    "PRESERVING_MSGPACK_PYTREE_BYTES_CODEC",
    "PackedWireValue",
    "UTF8_BYTES_STR_CODEC",
    "decode_pytree_wire_result",
    "encode_pytree_wire_result",
    "format_mp_err",
    "frozen_tensor_archive_to_pytree",
    "pack_msgpack_bytes",
    "pack_pytree_bytes_result",
    "pytree_to_frozen_tensor_archive",
    "unpack_msgpack_bytes_result",
    "unpack_pytree_bytes_result",
]
