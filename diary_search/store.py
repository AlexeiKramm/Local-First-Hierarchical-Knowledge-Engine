"""
diary_search/store.py
=====================
SQLite-backed vector file with cross-process lock-file coordination for network shares.

No diary text is ever written to the vector file.
"""

from __future__ import annotations

import base64
import errno
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from diary_search.types import StoredChunk, VectorIndex, VectorSettingsMismatch, VectorStoreError

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_PAGE_SIZE = 16384
_LOCK_POLL_SECONDS = 0.02
_IN_BATCH_SIZE = 500
_FLOAT32_LE = np.dtype("<f4")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document (
    doc_id      TEXT PRIMARY KEY,
    content_key TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk (
    doc_id       TEXT NOT NULL,
    chunk_index  INTEGER NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset   INTEGER NOT NULL,
    text_hash    TEXT NOT NULL,
    PRIMARY KEY (doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunk_text_hash ON chunk (text_hash);
CREATE TABLE IF NOT EXISTS vector (
    text_hash TEXT PRIMARY KEY,
    vector    BLOB NOT NULL
);
"""


class _PathLockState:
    """Per-process coordination for one lock file so threads never clobber fcntl locks."""

    def __init__(self) -> None:
        """Initialise an unlocked state."""
        self.cond = threading.Condition()
        self.exclusive_owner: int | None = None
        self.exclusive_depth: int = 0
        self.readers: dict[int, int] = {}
        self.fd: int | None = None
        self.os_mode: str | None = None
        self.acquiring: bool = False


_LOCK_REGISTRY_GUARD = threading.Lock()
_LOCK_REGISTRY: dict[Path, _PathLockState] = {}


def _state_for(lock_path: Path) -> _PathLockState:
    """Return the process-wide lock state for ``lock_path``."""
    resolved = lock_path.resolve()
    with _LOCK_REGISTRY_GUARD:
        state = _LOCK_REGISTRY.get(resolved)
        if state is None:
            state = _PathLockState()
            _LOCK_REGISTRY[resolved] = state
        return state


def vectors_path_for(db_path: Path | str) -> Path:
    """Return the vector file path beside the resolved diary database file.

    Args:
        db_path: Path to the diary SQLite database (may be a symlink).

    Returns:
        Path to ``diary-vectors.db`` in the same directory as the real database file.
    """
    return Path(db_path).resolve().with_name("diary-vectors.db")


def _fingerprint_diff(stored: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    """Return sorted setting names where two fingerprints disagree."""
    return sorted(key for key in set(stored) | set(expected) if stored.get(key) != expected.get(key))


def _check_fingerprint(stored: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Raise ``VectorSettingsMismatch`` if ``stored`` does not match ``expected``."""
    diff = _fingerprint_diff(stored, expected)
    if diff:
        raise VectorSettingsMismatch(
            f"stored vectors do not match current settings ({', '.join(diff)})"
        )


def _encode_vector(vector: np.ndarray) -> bytes:
    """Encode a 1D vector as little-endian float32 bytes."""
    arr = np.asarray(vector, dtype=_FLOAT32_LE)
    if arr.ndim != 1:
        raise VectorStoreError(f"expected a 1D vector, got shape {arr.shape}")
    return arr.tobytes()


def _decode_vector(raw: bytes) -> np.ndarray:
    """Decode little-endian float32 bytes into a writable native float32 array."""
    if len(raw) % 4 != 0:
        raise VectorStoreError("stored vector has invalid byte length")
    return np.frombuffer(raw, dtype=_FLOAT32_LE).astype(np.float32, copy=True)


class VectorStore:
    """Stores chunk vectors in one SQLite file with lock-file coordination.

    Attributes:
        path: Path to the SQLite vector file.
    """

    path: Path

    def __init__(self, path: Path, lock_timeout_seconds: float = 30.0) -> None:
        """Prepare a store handle without touching the filesystem.

        Args:
            path: Path to ``diary-vectors.db``.
            lock_timeout_seconds: Longest wait for another process or thread to release the lock.
        """
        self.path = Path(path)
        self._lock_timeout_seconds = float(lock_timeout_seconds)
        self._lock_path = Path(f"{self.path}.lock")
        self._journal_path = Path(f"{self.path}-journal")

    def locked(self, *, exclusive: bool) -> AbstractContextManager[None]:
        """Acquire the shared or exclusive lock on the vector file.

        Args:
            exclusive: True for a writer lock, False for a reader lock.

        Returns:
            Context manager that releases the lock on exit.

        Raises:
            VectorStoreError: If the lock cannot be obtained within ``lock_timeout_seconds``
                or an OS error occurs.
        """
        return self._acquire_lock(exclusive=exclusive)

    @contextmanager
    def _acquire_lock(self, *, exclusive: bool) -> Iterator[None]:
        """Coordinate thread and process locking around ``<path>.lock``."""
        state = _state_for(self._lock_path)
        tid = threading.get_ident()
        deadline = time.monotonic() + max(0.0, self._lock_timeout_seconds)
        reentered_exclusive = False
        acquired_os_lock = False

        with state.cond:
            if state.exclusive_owner == tid:
                state.exclusive_depth += 1
                reentered_exclusive = True
            elif not exclusive and tid in state.readers:
                state.readers[tid] += 1
            elif exclusive:
                while state.acquiring or state.exclusive_owner is not None or state.readers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise VectorStoreError("another process or thread is using the vector file")
                    state.cond.wait(timeout=remaining)
                state.acquiring = True
                acquired_os_lock = True
            else:
                while state.acquiring or state.exclusive_owner is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise VectorStoreError("another process or thread is using the vector file")
                    state.cond.wait(timeout=remaining)
                if state.os_mode == "shared":
                    state.readers[tid] = 1
                else:
                    state.acquiring = True
                    acquired_os_lock = True

        if acquired_os_lock:
            fd: int | None = None
            try:
                if fcntl is not None:
                    fd = self._acquire_fcntl(exclusive=exclusive, deadline=deadline)
            except BaseException:
                with state.cond:
                    state.acquiring = False
                    state.cond.notify_all()
                raise
            with state.cond:
                state.acquiring = False
                state.fd = fd
                if exclusive:
                    state.exclusive_owner = tid
                    state.exclusive_depth = 1
                    state.os_mode = "exclusive"
                else:
                    state.readers[tid] = 1
                    state.os_mode = "shared"
                    state.cond.notify_all()

        try:
            yield
        finally:
            fd_to_close: int | None = None
            with state.cond:
                if reentered_exclusive or exclusive:
                    state.exclusive_depth -= 1
                    if state.exclusive_depth == 0:
                        state.exclusive_owner = None
                        fd_to_close = state.fd
                        state.fd = None
                        state.os_mode = None
                        state.cond.notify_all()
                else:
                    count = state.readers.get(tid, 1) - 1
                    if count <= 0:
                        state.readers.pop(tid, None)
                    else:
                        state.readers[tid] = count
                    if not state.readers and state.exclusive_owner is None:
                        fd_to_close = state.fd
                        state.fd = None
                        state.os_mode = None
                        state.cond.notify_all()

            if fd_to_close is not None:
                self._release_fcntl(fd_to_close)

    def _acquire_fcntl(self, *, exclusive: bool, deadline: float) -> int:
        """Open the lock file and poll ``fcntl.lockf`` until acquired or ``deadline``."""
        assert fcntl is not None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        except OSError as exc:
            raise VectorStoreError(f"cannot open vector lock file: {type(exc).__name__}") from exc

        operation = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
        while True:
            try:
                fcntl.lockf(fd, operation)
                return fd
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    self._close_fd_quietly(fd)
                    raise VectorStoreError(f"cannot lock vector file: {type(exc).__name__}") from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._close_fd_quietly(fd)
                    raise VectorStoreError("another process is using the vector file") from None
                time.sleep(min(_LOCK_POLL_SECONDS, remaining))

    def _release_fcntl(self, fd: int) -> None:
        """Unlock and close the lock file descriptor."""
        try:
            if fcntl is not None:
                fcntl.lockf(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._close_fd_quietly(fd)

    @staticmethod
    def _close_fd_quietly(fd: int) -> None:
        """Close a file descriptor without raising."""
        try:
            os.close(fd)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        """Open SQLite using ``nolock=1`` on POSIX (where ``<path>.lock`` guards access)."""
        try:
            if fcntl is not None:
                uri = f"{self.path.resolve().as_uri()}?nolock=1"
                return sqlite3.connect(uri, uri=True)
            return sqlite3.connect(self.path, timeout=self._lock_timeout_seconds)
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot open vector store: {type(exc).__name__}") from exc

    @contextmanager
    def _open_for_read(self) -> Iterator[sqlite3.Connection | None]:
        """Hold the appropriate lock and yield an open connection, or None if no file exists.

        If a rollback journal is present, a writer died mid-transaction; SQLite will repair the
        file on open, so we take the exclusive lock instead of a shared lock.
        """
        if not self.path.exists() and not self._lock_path.exists():
            yield None
            return

        exclusive = self._journal_path.exists()
        while True:
            with self.locked(exclusive=exclusive):
                if not exclusive and self._journal_path.exists():
                    exclusive = True
                    continue
                if not self.path.exists():
                    yield None
                    return
                conn = self._connect()
                try:
                    yield conn
                finally:
                    conn.close()
                return

    @contextmanager
    def _open_for_write(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        """Hold the exclusive lock and yield an open connection."""
        with self.locked(exclusive=True):
            if create:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise VectorStoreError(f"cannot create vector directory: {type(exc).__name__}") from exc
            elif not self.path.exists():
                raise VectorStoreError("vector store has not been initialised")
            conn = self._connect()
            try:
                yield conn
            finally:
                conn.close()

    @staticmethod
    def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
        """Return True if ``table_name`` exists in ``conn``."""
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None

    @staticmethod
    def _read_meta(conn: sqlite3.Connection, key: str) -> str | None:
        """Read one value from ``meta``, returning None if the table or key is absent."""
        if not VectorStore._has_table(conn, "meta"):
            return None
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    @staticmethod
    def _bump_revision(conn: sqlite3.Connection) -> None:
        """Write a new random revision token into ``meta``."""
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('revision', ?)",
            (secrets.token_hex(16),),
        )

    def fingerprint(self) -> dict[str, Any] | None:
        """Return the stored settings fingerprint, or None if uninitialised.

        Raises:
            VectorStoreError: If the file cannot be read or is damaged.
        """
        try:
            with self._open_for_read() as conn:
                if conn is None:
                    return None
                raw = self._read_meta(conn, "fingerprint")
                if raw is None:
                    return None
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise VectorStoreError("stored fingerprint is not a JSON object")
                return data
        except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
            raise VectorStoreError(f"cannot read vector store fingerprint: {type(exc).__name__}") from exc

    def revision(self) -> str | None:
        """Return the current revision token, or None if uninitialised.

        Raises:
            VectorStoreError: If the file cannot be read or is damaged.
        """
        try:
            with self._open_for_read() as conn:
                if conn is None:
                    return None
                return self._read_meta(conn, "revision")
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot read vector store revision: {type(exc).__name__}") from exc

    def probe(self) -> np.ndarray | None:
        """Return the stored model probe vector, or None if uninitialised.

        Raises:
            VectorStoreError: If the file cannot be read or is damaged.
        """
        try:
            with self._open_for_read() as conn:
                if conn is None:
                    return None
                raw = self._read_meta(conn, "probe")
                if raw is None:
                    return None
                return _decode_vector(base64.b64decode(raw))
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise VectorStoreError(f"cannot read vector store probe: {type(exc).__name__}") from exc

    def content_keys(self) -> dict[str, str]:
        """Return ``{doc_id: content_key}`` for every published document.

        Raises:
            VectorStoreError: If the file cannot be read or is damaged.
        """
        try:
            with self._open_for_read() as conn:
                if conn is None or not self._has_table(conn, "document"):
                    return {}
                return {
                    str(doc_id): str(content_key)
                    for doc_id, content_key in conn.execute("SELECT doc_id, content_key FROM document")
                }
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot read vector store documents: {type(exc).__name__}") from exc

    def vector_hashes(self) -> set[str]:
        """Return the set of ``text_hash`` values currently stored in ``vector``.

        Raises:
            VectorStoreError: If the file cannot be read or is damaged.
        """
        try:
            with self._open_for_read() as conn:
                if conn is None or not self._has_table(conn, "vector"):
                    return set()
                return {str(row[0]) for row in conn.execute("SELECT text_hash FROM vector")}
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot read vector hashes: {type(exc).__name__}") from exc

    def load(self, fingerprint: dict[str, Any]) -> VectorIndex:
        """Load all published documents and their chunk vectors under one lock.

        Args:
            fingerprint: Expected settings fingerprint.

        Returns:
            ``VectorIndex`` ordered by document id and chunk index. Returns an empty index
            without creating a file if the store does not exist or has not been initialised.

        Raises:
            VectorSettingsMismatch: If the stored fingerprint differs from ``fingerprint``.
            VectorStoreError: If the file is damaged or inconsistent.
        """
        dimensions = int(fingerprint["dimensions"])
        empty_matrix = np.empty((0, dimensions), dtype=np.float32)

        try:
            with self._open_for_read() as conn:
                if conn is None:
                    return VectorIndex([], [], [], empty_matrix, {})

                raw_fp = self._read_meta(conn, "fingerprint")
                if raw_fp is None:
                    return VectorIndex([], [], [], empty_matrix, {})

                stored_fp = json.loads(raw_fp)
                if not isinstance(stored_fp, dict):
                    raise VectorStoreError("stored fingerprint is not a JSON object")
                _check_fingerprint(stored_fp, fingerprint)

                content_keys = {
                    str(doc_id): str(content_key)
                    for doc_id, content_key in conn.execute("SELECT doc_id, content_key FROM document")
                }

                # Single query + bulk frombuffer keeps loading fast over a network share.
                rows = conn.execute(
                    "SELECT c.doc_id, c.start_offset, c.end_offset, v.vector "
                    "FROM chunk c "
                    "JOIN vector v ON v.text_hash = c.text_hash "
                    "ORDER BY c.doc_id, c.chunk_index"
                ).fetchall()

                total_chunks = int(conn.execute("SELECT count(*) FROM chunk").fetchone()[0])
                if len(rows) != total_chunks:
                    raise VectorStoreError("vector store is inconsistent: chunks reference missing vectors")

                doc_ids = [str(row[0]) for row in rows]
                for doc_id in doc_ids:
                    if doc_id not in content_keys:
                        raise VectorStoreError("vector store is inconsistent: chunks reference missing document")

                starts = [int(row[1]) for row in rows]
                ends = [int(row[2]) for row in rows]

                if not rows:
                    matrix = empty_matrix
                else:
                    raw_bytes = b"".join(bytes(row[3]) for row in rows)
                    expected_bytes = len(rows) * dimensions * 4
                    if len(raw_bytes) != expected_bytes:
                        raise VectorStoreError("vector store contains vectors of unexpected size")
                    matrix = (
                        np.frombuffer(raw_bytes, dtype=_FLOAT32_LE)
                        .reshape(len(rows), dimensions)
                        .astype(np.float32, copy=True)
                    )

                return VectorIndex(doc_ids=doc_ids, starts=starts, ends=ends, matrix=matrix, content_keys=content_keys)
        except (VectorSettingsMismatch, VectorStoreError):
            raise
        except (sqlite3.Error, OSError, json.JSONDecodeError, ValueError) as exc:
            raise VectorStoreError(f"cannot load vector store: {type(exc).__name__}") from exc

    def initialise(self, fingerprint: dict[str, Any], probe: np.ndarray) -> None:
        """Create the schema and store ``fingerprint`` and ``probe``.

        No-op if already initialised with the same fingerprint.

        Args:
            fingerprint: Settings fingerprint to bind this store to.
            probe: Unit-length probe vector for detecting model drift.

        Raises:
            VectorSettingsMismatch: If already initialised with a different fingerprint.
            VectorStoreError: If the file cannot be written.
        """
        dimensions = int(fingerprint["dimensions"])
        fp_json = json.dumps(fingerprint, sort_keys=True)

        try:
            with self._open_for_write(create=True) as conn:
                existing_fp_raw = self._read_meta(conn, "fingerprint")
                if existing_fp_raw is not None:
                    stored_fp = json.loads(existing_fp_raw)
                    if not isinstance(stored_fp, dict):
                        raise VectorStoreError("stored fingerprint is not a JSON object")
                    _check_fingerprint(stored_fp, fingerprint)
                    return

                probe_bytes = _encode_vector(probe)
                if len(probe_bytes) != dimensions * 4:
                    raise VectorStoreError("probe vector length does not match fingerprint dimensions")
                probe_b64 = base64.b64encode(probe_bytes).decode("ascii")

                # Set page size before creating tables so 4 KB vectors pack cleanly.
                conn.execute(f"PRAGMA page_size = {_PAGE_SIZE}")
                conn.executescript(_SCHEMA)
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('fingerprint', ?)",
                        (fp_json,),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('probe', ?)",
                        (probe_b64,),
                    )
                    self._bump_revision(conn)
        except (VectorSettingsMismatch, VectorStoreError):
            raise
        except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
            raise VectorStoreError(f"cannot initialise vector store: {type(exc).__name__}") from exc

    def add_vectors(self, vectors: Mapping[str, np.ndarray]) -> None:
        """Store vectors keyed by ``text_hash``.

        Args:
            vectors: Mapping from ``text_hash`` to 1D float32 vector.

        Raises:
            VectorStoreError: If the store is uninitialised or cannot be written.
        """
        if not vectors:
            return
        rows = [(text_hash, _encode_vector(vec)) for text_hash, vec in vectors.items()]
        try:
            with self._open_for_write() as conn, conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO vector (text_hash, vector) VALUES (?, ?)",
                    rows,
                )
                self._bump_revision(conn)
        except VectorStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot write vectors: {type(exc).__name__}") from exc

    def publish(self, documents: Sequence[tuple[str, str, Sequence[StoredChunk]]]) -> None:
        """Publish finished documents and their chunks atomically (all or none).

        Args:
            documents: Sequence of ``(doc_id, content_key, chunks)``.

        Raises:
            VectorStoreError: If any referenced ``text_hash`` is not stored in ``vector``,
                or if the store cannot be written.
        """
        if not documents:
            return

        required_hashes = list({chunk.text_hash for _, _, chunks in documents for chunk in chunks})
        try:
            with self._open_for_write() as conn:
                if required_hashes:
                    found = 0
                    for start in range(0, len(required_hashes), _IN_BATCH_SIZE):
                        batch = required_hashes[start : start + _IN_BATCH_SIZE]
                        placeholders = ",".join("?" for _ in batch)
                        row = conn.execute(
                            f"SELECT count(*) FROM vector WHERE text_hash IN ({placeholders})",
                            batch,
                        ).fetchone()
                        found += int(row[0])
                    if found != len(required_hashes):
                        raise VectorStoreError("cannot publish documents: some chunk vectors are missing")

                with conn:
                    for doc_id, content_key, chunks in documents:
                        conn.execute("DELETE FROM chunk WHERE doc_id = ?", (doc_id,))
                        conn.execute(
                            "INSERT OR REPLACE INTO document (doc_id, content_key) VALUES (?, ?)",
                            (doc_id, content_key),
                        )
                        if chunks:
                            conn.executemany(
                                "INSERT INTO chunk (doc_id, chunk_index, start_offset, end_offset, text_hash) "
                                "VALUES (?, ?, ?, ?, ?)",
                                [
                                    (doc_id, chunk.index, chunk.start, chunk.end, chunk.text_hash)
                                    for chunk in chunks
                                ],
                            )
                    self._bump_revision(conn)
        except VectorStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot publish documents: {type(exc).__name__}") from exc

    def remove(self, doc_ids: Collection[str], keep_hashes: Collection[str]) -> None:
        """Drop documents and prune vectors needed by neither remaining chunks nor ``keep_hashes``.

        Uses temporary tables so arbitrarily large collections never hit SQLite's variable limit.

        Args:
            doc_ids: Document ids to delete.
            keep_hashes: Vector hashes to preserve even if no published chunk references them yet.

        Raises:
            VectorStoreError: If the store cannot be updated.
        """
        if not self.path.exists() and not self._lock_path.exists():
            return

        try:
            with self.locked(exclusive=True):
                if not self.path.exists():
                    return
                conn = self._connect()
                try:
                    if not self._has_table(conn, "document"):
                        return
                    with conn:
                        conn.execute("CREATE TEMP TABLE _drop_docs (doc_id TEXT PRIMARY KEY)")
                        conn.execute("CREATE TEMP TABLE _keep_hashes (text_hash TEXT PRIMARY KEY)")
                        if doc_ids:
                            conn.executemany(
                                "INSERT OR IGNORE INTO _drop_docs (doc_id) VALUES (?)",
                                ((doc_id,) for doc_id in doc_ids),
                            )
                        if keep_hashes:
                            conn.executemany(
                                "INSERT OR IGNORE INTO _keep_hashes (text_hash) VALUES (?)",
                                ((text_hash,) for text_hash in keep_hashes),
                            )

                        deleted = 0
                        if doc_ids:
                            cur = conn.execute("DELETE FROM chunk WHERE doc_id IN (SELECT doc_id FROM _drop_docs)")
                            deleted += cur.rowcount
                            cur = conn.execute("DELETE FROM document WHERE doc_id IN (SELECT doc_id FROM _drop_docs)")
                            deleted += cur.rowcount

                        cur = conn.execute(
                            "DELETE FROM vector "
                            "WHERE NOT EXISTS (SELECT 1 FROM chunk c WHERE c.text_hash = vector.text_hash) "
                            "  AND NOT EXISTS (SELECT 1 FROM _keep_hashes k WHERE k.text_hash = vector.text_hash)"
                        )
                        deleted += cur.rowcount

                        if deleted > 0:
                            self._bump_revision(conn)
                finally:
                    conn.close()
        except VectorStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise VectorStoreError(f"cannot remove documents from vector store: {type(exc).__name__}") from exc
