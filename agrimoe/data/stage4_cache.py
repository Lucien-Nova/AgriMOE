"""Resumable, integrity-checked cache primitives for Stage 4 training."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 without loading a cache shard into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write a file durably, then atomically expose it at its final path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    content = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode()
    atomic_write_bytes(path, content)


def atomic_torch_save(path: Path, payload: Any) -> None:
    """Serialize a PyTorch shard before an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class BuildLock:
    """Exclusive process lock that automatically clears a dead local owner."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.acquired = False

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            owner = json.loads(self.path.read_text())
            same_host = owner.get("hostname") == socket.gethostname()
            if same_host and not self._pid_is_alive(int(owner["pid"])):
                self.path.unlink()
            else:
                raise RuntimeError(f"cache build lock is active: {owner}")
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        descriptor = os.open(self.path, flags, 0o644)
        with os.fdopen(descriptor, "w") as handle:
            json.dump({"pid": os.getpid(), "hostname": socket.gethostname()}, handle)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.acquired = True

    def release(self) -> None:
        if self.acquired:
            self.path.unlink(missing_ok=True)
            self.acquired = False

    def __enter__(self) -> BuildLock:
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


@dataclass(frozen=True)
class ShardSpec:
    partition: str
    index: int
    start: int
    stop: int

    @property
    def name(self) -> str:
        return f"{self.partition}-{self.index:05d}"


def shard_specs(partition: str, count: int, shard_size: int) -> list[ShardSpec]:
    if count < 0 or shard_size <= 0:
        raise ValueError("count must be non-negative and shard_size must be positive")
    return [
        ShardSpec(partition, index, start, min(start + shard_size, count))
        for index, start in enumerate(range(0, count, shard_size))
    ]


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records]
    atomic_write_bytes(path, (("\n".join(lines) + "\n") if lines else "").encode())


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSONL at {path}:{line_number}") from error


def read_jsonl_slice(path: Path, start: int, stop: int) -> list[dict[str, Any]]:
    if start < 0 or stop < start:
        raise ValueError("invalid JSONL slice")
    return [record for index, record in enumerate(iter_jsonl(path)) if start <= index < stop]


def shard_matches(path: Path, expected_sha256: str | None) -> bool:
    return path.is_file() and expected_sha256 is not None and sha256_file(path) == expected_sha256
