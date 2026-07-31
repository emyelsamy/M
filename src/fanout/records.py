"""JSONL input reading and append-only, resumable result logging."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .errors import InputError


@dataclass(frozen=True)
class Record:
    id: str
    index: int
    data: dict[str, Any]


def read_records(
    path: str | Path, id_field: str = "id", limit: int | None = None
) -> list[Record]:
    """Read a JSONL file into records.

    Falls back to the line number as the id when `id_field` is absent, so an
    un-keyed input file still works — but ids must be unique either way, since
    resume and result-matching are keyed on them.
    """
    records: list[Record] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise InputError(f"{path}:{line_no}: expected a JSON object per line")

            index = len(records)
            raw_id = data.get(id_field)
            record_id = str(raw_id) if raw_id is not None else str(index)
            if record_id in seen:
                raise InputError(
                    f"{path}:{line_no}: duplicate id {record_id!r} "
                    f"(ids must be unique for resume to be correct)"
                )
            seen.add(record_id)
            records.append(Record(id=record_id, index=index, data=data))
            if limit is not None and len(records) >= limit:
                break
    return records


def read_results(path: str | Path) -> list[dict[str, Any]]:
    """Read a results file, skipping any trailing partial line from a hard kill."""
    results: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return results
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                results.append(parsed)
    return results


def completed_ids(path: str | Path, include_failed: bool = True) -> set[str]:
    """Ids already present in a results file.

    With `include_failed=False`, failed rows are excluded so they get retried on
    the next run while successful work is skipped.
    """
    done: set[str] = set()
    for result in read_results(path):
        record_id = result.get("id")
        if record_id is None:
            continue
        if include_failed or result.get("ok"):
            done.add(str(record_id))
    return done


@dataclass
class ResultLog:
    """Append-only JSONL writer, flushed per row so a killed run stays resumable."""

    path: str | Path
    _handle: Any = field(default=None, init=False, repr=False)

    def open(self) -> "ResultLog":
        parent = Path(self.path).parent
        if str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "a", encoding="utf-8")
        return self

    def append(self, row: dict[str, Any]) -> None:
        if self._handle is None:
            self.open()
        self._handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "ResultLog":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    yield from read_results(path)
