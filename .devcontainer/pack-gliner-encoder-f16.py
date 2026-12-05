#!/usr/bin/env python3
"""Pack verified GLiNER2.5 encoder weights as F16 while preserving F32 task heads."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import tempfile


MAX_HEADER_BYTES = 16 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
F32_CHUNK = struct.Struct(f"<{CHUNK_BYTES // 4}f")
F16_CHUNK = struct.Struct(f"<{CHUNK_BYTES // 4}e")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def is_encoder(self):
        return self.name.startswith("encoder.")


def digest_argument(value):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected a 64-digit SHA-256 digest")
    return value.lower()


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate SafeTensors header key {key!r}")
        obj[key] = value
    return obj


def shape_matches(shape, byte_count):
    if 0 in shape:
        return byte_count == 0
    remaining, remainder = divmod(byte_count, 4)
    if remainder:
        return False
    for dimension in shape:
        remaining, remainder = divmod(remaining, dimension)
        if remainder:
            return False
    return remaining == 1


def tensor_layout(raw_header, payload_bytes):
    if not raw_header.startswith(b"{"):
        raise ValueError("SafeTensors header must start with a JSON object")
    header = json.loads(raw_header.decode("utf-8"), object_pairs_hook=unique_object)
    tensors = []
    packed_header = {}
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(value, str) for value in entry.values()
            ):
                raise ValueError("invalid SafeTensors metadata")
            packed_header[name] = entry
            continue
        if not isinstance(entry, dict) or set(entry) != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise ValueError(f"{name}: invalid tensor descriptor")
        if entry["dtype"] != "F32":
            raise ValueError(f"{name}: expected official F32 weights")
        shape = entry["shape"]
        if not isinstance(shape, list) or not all(
            type(n) is int and n >= 0 for n in shape
        ):
            raise ValueError(f"{name}: invalid tensor shape")
        offsets = entry["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(n) is int for n in offsets)
        ):
            raise ValueError(f"{name}: invalid tensor offsets")
        start, end = offsets
        if not 0 <= start <= end <= payload_bytes or not shape_matches(
            shape, end - start
        ):
            raise ValueError(
                f"{name}: tensor extent does not match its shape or payload"
            )
        tensors.append(Tensor(name, tuple(shape), start, end))

    tensors.sort(key=lambda tensor: (tensor.start, tensor.end, tensor.name))
    source_offset = output_offset = 0
    for tensor in tensors:
        if tensor.start != source_offset:
            raise ValueError(f"{tensor.name}: noncontiguous tensor payload")
        byte_count = tensor.end - tensor.start
        output_end = output_offset + (
            byte_count // 2 if tensor.is_encoder else byte_count
        )
        packed_header[tensor.name] = {
            "dtype": "F16" if tensor.is_encoder else "F32",
            "shape": tensor.shape,
            "data_offsets": [output_offset, output_end],
        }
        source_offset = tensor.end
        output_offset = output_end
    if source_offset != payload_bytes or not any(
        t.is_encoder and t.end > t.start for t in tensors
    ):
        raise ValueError("checkpoint is incomplete or has no encoder weights")
    raw_packed = json.dumps(
        packed_header, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    raw_packed += b" " * (-len(raw_packed) % 8)
    if len(raw_packed) > MAX_HEADER_BYTES:
        raise ValueError("packed SafeTensors header exceeds the size bound")
    return tensors, raw_packed


def narrow(raw, name):
    count = len(raw) // 4
    decoder = F32_CHUNK if len(raw) == CHUNK_BYTES else struct.Struct(f"<{count}f")
    encoder = F16_CHUNK if len(raw) == CHUNK_BYTES else struct.Struct(f"<{count}e")
    values = decoder.unpack(raw)
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{name}: nonfinite encoder weight")
    try:
        return encoder.pack(*values)
    except OverflowError as error:
        raise ValueError(f"{name}: encoder weight overflows F16") from error


def convert(source, output, size, expected_source, expected_output):
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()

    def read(length, description):
        raw = source.read(length)
        if len(raw) != length:
            raise ValueError(f"truncated {description}")
        source_hash.update(raw)
        return raw

    def write(raw):
        output.write(raw)
        output_hash.update(raw)

    header_length = int.from_bytes(read(8, "SafeTensors header length"), "little")
    if not 0 < header_length <= MAX_HEADER_BYTES or header_length > size - 8:
        raise ValueError("invalid or oversized SafeTensors header length")
    raw_header = read(header_length, "SafeTensors header")
    tensors, raw_packed = tensor_layout(raw_header, size - 8 - header_length)
    write(len(raw_packed).to_bytes(8, "little"))
    write(raw_packed)

    for tensor in tensors:
        remaining = tensor.end - tensor.start
        while remaining:
            raw = read(min(CHUNK_BYTES, remaining), f"payload for {tensor.name}")
            write(narrow(raw, tensor.name) if tensor.is_encoder else raw)
            remaining -= len(raw)

    if source.read(1):
        raise ValueError("checkpoint extends beyond its tensor layout")
    if source_hash.hexdigest() != expected_source:
        raise ValueError("official source SHA-256 mismatch")
    if output_hash.hexdigest() != expected_output:
        raise ValueError("packed output SHA-256 mismatch")
    return output.tell()


def pack(source_path, destination, expected_source, expected_output):
    temporary = None
    try:
        with os.fdopen(
            os.open(source_path, os.O_RDONLY | os.O_NONBLOCK), "rb"
        ) as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("source checkpoint must be a regular file")
            if destination.exists() and os.path.samestat(info, destination.stat()):
                raise ValueError("source and destination must be separate files")

            with tempfile.NamedTemporaryFile(
                prefix=".gliner-pack-", dir=destination.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                size = convert(
                    source, output, info.st_size, expected_source, expected_output
                )
                os.fchmod(output.fileno(), 0o644)
                output.flush()
                os.fsync(output.fileno())
        temporary.replace(destination)
        return size
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source-sha256", required=True, type=digest_argument)
    parser.add_argument("--output-sha256", required=True, type=digest_argument)
    args = parser.parse_args()

    try:
        size = pack(
            args.source, args.destination, args.source_sha256, args.output_sha256
        )
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(1, f"GLiNER encoder packing failed: {error}\n")
    print(f"Packed GLiNER encoder weights ({size} bytes, SHA-256 {args.output_sha256})")


if __name__ == "__main__":
    main()
