
"""Persistent JSONL ring buffer for image recognition results."""

import json
import logging
from collections import deque
from pathlib import Path
from threading import Lock
from time import time_ns


logger = logging.getLogger(__name__)


class RecordBuffer:
    def __init__(
        self,
        directory: Path,
        keep_records: int,
        keep_seconds: int | None = None,
    ) -> None:
        if keep_records <= 0:
            raise ValueError("keep_records must be positive")
        if keep_seconds is not None and keep_seconds <= 0:
            raise ValueError("keep_seconds must be positive")

        directory.mkdir(parents=True, exist_ok=True)

        self.path = directory / "records.jsonl"
        self._records: deque[dict] = deque(maxlen=keep_records)
        self._keep_seconds = keep_seconds
        self._lock = Lock()
        self._save_deferred = False

        if self.path.exists():
            with self.path.open(encoding="utf-8") as source:
                self._records.extend(
                    json.loads(line)
                    for line in source
                    if line.strip()
                )

        self._remove_expired()
        self._save()

    def append(self, record: dict) -> bool:
        """Append a record and persist the current buffer."""
        with self._lock:
            self._records.append(record)
            self._remove_expired()
            return self._save()

    def snapshot(self) -> list[dict]:
        """Return a snapshot without exposing internal buffer state."""
        with self._lock:
            return [record.copy() for record in self._records]

    def contains_id(self, record_id: str) -> bool:
        with self._lock:
            return any(
                record.get("record_id") == record_id
                for record in self._records
            )

    def prune(self) -> None:
        """Remove expired records even when no new records arrive."""
        with self._lock:
            if self._remove_expired():
                self._save()

    def _remove_expired(self) -> bool:
        if self._keep_seconds is None:
            return False

        cutoff_ns = time_ns() - self._keep_seconds * 1_000_000_000

        remaining = [
            record
            for record in self._records
            if record.get("timestamp_ns", 0) >= cutoff_ns
        ]

        changed = len(remaining) != len(self._records)

        if changed:
            self._records = deque(
                remaining,
                maxlen=self._records.maxlen,
            )

        return changed

    def _save(self) -> bool:
        temporary = self.path.with_suffix(".tmp")

        try:
            with temporary.open("w", encoding="utf-8") as output:
                for record in self._records:
                    output.write(
                        json.dumps(record, allow_nan=False) + "\n"
                    )

            temporary.replace(self.path)

        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise

            if not self._save_deferred:
                logger.warning(
                    "Cannot save records to %s: %s",
                    self.path,
                    error,
                )

            self._save_deferred = True
            return False

        self._save_deferred = False
        return True
