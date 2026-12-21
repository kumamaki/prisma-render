"""Compact binary framing protocol for Prisma Studio incremental updates.

C++ counterpart: include/prisma/wire.hpp (little-endian, 24-byte header, IEEE CRC-32).
Designed to sit alongside the existing transactional JSONL channel without breaking
any current ./prisma command.
"""

from dataclasses import dataclass
from enum import IntEnum
import struct
import zlib

WIRE_MAGIC = 0x574D5250  # b"PRMW" little-endian
WIRE_VERSION = 1
MAX_PAYLOAD_BYTES = 256 * 1024 * 1024

FLAG_NONE = 0
FLAG_INCREMENTAL = 1 << 0
FLAG_END_OF_BATCH = 1 << 1

HEADER_STRUCT = struct.Struct("<IHHIIII")
HEADER_SIZE = HEADER_STRUCT.size  # 24 bytes
assert HEADER_SIZE == 24

SCENE_SYNC_STRUCT = struct.Struct("<QII")  # 16 bytes
TEXTURE_HEADER_STRUCT = struct.Struct("<IIBBHI")  # 16 bytes


class Opcode(IntEnum):
    HELLO = 0x0001
    ACK = 0x0002
    ERROR = 0x0003
    GEOMETRY_VERTICES = 0x0010
    GEOMETRY_NORMALS = 0x0011
    GEOMETRY_INDICES = 0x0012
    GEOMETRY_UVS = 0x0013
    GEOMETRY_TANGENTS = 0x0014
    GEOMETRY_CURVES = 0x0015
    INSTANCE_TRANSFORMS = 0x0020
    INSTANCE_BATCH = 0x0021
    TEXTURE_DATA = 0x0030
    MATERIAL_BATCH = 0x0040
    LIGHT_BATCH = 0x0050
    CAMERA_STATE = 0x0060
    FILM_HEADER = 0x0070
    SCENE_SYNC = 0x0080


class WireError(ValueError):
    """Raised on malformed, truncated, or corrupted binary wire frames."""


@dataclass(frozen=True)
class FrameHeader:
    magic: int
    version: int
    opcode: int
    resource_id: int
    flags: int
    payload_length: int
    crc32: int


@dataclass(frozen=True)
class Frame:
    header: FrameHeader
    payload: bytes

    @property
    def opcode(self) -> Opcode:
        return Opcode(self.header.opcode)


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _validate_header(h: FrameHeader) -> None:
    if h.magic != WIRE_MAGIC:
        raise WireError(f"invalid magic: {h.magic:#x}")
    if h.version != WIRE_VERSION:
        raise WireError(f"unsupported version: {h.version}")
    if h.payload_length > MAX_PAYLOAD_BYTES:
        raise WireError(f"payload exceeds limit: {h.payload_length}")


def encode_frame(
    opcode: int,
    resource_id: int = 0,
    payload: bytes = b"",
    flags: int = FLAG_NONE,
) -> bytes:
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    data = bytes(payload)
    if len(data) > MAX_PAYLOAD_BYTES:
        raise WireError(f"payload exceeds limit: {len(data)}")
    header = HEADER_STRUCT.pack(
        WIRE_MAGIC,
        WIRE_VERSION,
        int(opcode),
        int(resource_id),
        int(flags),
        len(data),
        crc32(data),
    )
    return header + data


def decode_frame(buffer: bytes) -> tuple[Frame, int]:
    """Decode one frame from buffer. Returns (Frame, bytes_consumed)."""
    if len(buffer) < HEADER_SIZE:
        raise WireError("truncated frame header")
    magic, version, opcode, resource_id, flags, length, checksum = (
        HEADER_STRUCT.unpack_from(buffer, 0)
    )
    header = FrameHeader(magic, version, opcode, resource_id, flags, length, checksum)
    _validate_header(header)
    total = HEADER_SIZE + length
    if len(buffer) < total:
        raise WireError("truncated frame payload")
    payload = bytes(buffer[HEADER_SIZE:total])
    if crc32(payload) != checksum:
        raise WireError("CRC32 mismatch")
    return Frame(header, payload), total


def write_frame(
    stream,
    opcode: int,
    resource_id: int = 0,
    payload: bytes = b"",
    flags: int = FLAG_NONE,
) -> None:
    stream.write(encode_frame(opcode, resource_id, payload, flags))


def read_frame(stream) -> Frame | None:
    """Read one frame from a binary stream. Returns None cleanly on EOF."""
    raw_header = stream.read(HEADER_SIZE)
    if not raw_header:
        return None
    if len(raw_header) != HEADER_SIZE:
        raise WireError("truncated frame header")
    magic, version, opcode, resource_id, flags, length, checksum = (
        HEADER_STRUCT.unpack(raw_header)
    )
    header = FrameHeader(magic, version, opcode, resource_id, flags, length, checksum)
    _validate_header(header)
    payload = stream.read(length) if length else b""
    if len(payload) != length:
        raise WireError("truncated frame payload")
    if crc32(payload) != checksum:
        raise WireError("CRC32 mismatch")
    return Frame(header, payload)


def encode_scene_sync(version: int, dirty_mask: int, flags: int = FLAG_INCREMENTAL) -> bytes:
    payload = SCENE_SYNC_STRUCT.pack(int(version), int(dirty_mask), 0)
    return encode_frame(Opcode.SCENE_SYNC, 0, payload, flags)


def decode_scene_sync(payload: bytes) -> tuple[int, int]:
    if len(payload) != SCENE_SYNC_STRUCT.size:
        raise WireError("unexpected SceneSync payload size")
    version, dirty_mask, _ = SCENE_SYNC_STRUCT.unpack(payload)
    return version, dirty_mask


def pack_floats(values) -> bytes:
    seq = list(values)
    return struct.pack(f"<{len(seq)}f", *seq)


def unpack_floats(payload: bytes) -> tuple[float, ...]:
    if len(payload) % 4 != 0:
        raise WireError("float payload size must be multiple of 4")
    return struct.unpack(f"<{len(payload) // 4}f", payload)


def pack_u32s(values) -> bytes:
    seq = list(values)
    return struct.pack(f"<{len(seq)}I", *seq)


def unpack_u32s(payload: bytes) -> tuple[int, ...]:
    if len(payload) % 4 != 0:
        raise WireError("uint32 payload size must be multiple of 4")
    return struct.unpack(f"<{len(payload) // 4}I", payload)
