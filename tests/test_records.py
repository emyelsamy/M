import json

import pytest

from fanout.errors import InputError
from fanout.records import ResultLog, completed_ids, read_records, read_results


def test_reads_objects_and_assigns_ids(records_file):
    path = records_file([{"id": "a", "text": "x"}, {"id": "b", "text": "y"}])
    records = read_records(path)
    assert [r.id for r in records] == ["a", "b"]
    assert [r.index for r in records] == [0, 1]
    assert records[0].data["text"] == "x"


def test_falls_back_to_position_when_id_field_is_absent(records_file):
    path = records_file([{"text": "x"}, {"text": "y"}])
    assert [r.id for r in read_records(path)] == ["0", "1"]


def test_custom_id_field(records_file):
    path = records_file([{"sku": "A-1"}, {"sku": "A-2"}])
    assert [r.id for r in read_records(path, id_field="sku")] == ["A-1", "A-2"]


def test_duplicate_ids_are_rejected(records_file):
    # Resume is keyed on id, so duplicates would silently drop work.
    path = records_file([{"id": "a"}, {"id": "a"}])
    with pytest.raises(InputError, match="duplicate id"):
        read_records(path)


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text('{"id": "a"}\n\n{"id": "b"}\n', encoding="utf-8")
    assert len(read_records(path)) == 2


def test_invalid_json_reports_the_line_number(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text('{"id": "a"}\nnot json\n', encoding="utf-8")
    with pytest.raises(InputError, match=":2:"):
        read_records(path)


def test_non_object_line_is_rejected(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(InputError, match="JSON object"):
        read_records(path)


def test_limit(records_file):
    path = records_file([{"id": str(i)} for i in range(10)])
    assert len(read_records(path, limit=3)) == 3


def test_result_log_appends_and_flushes_per_row(tmp_path):
    path = tmp_path / "out.jsonl"
    with ResultLog(path) as log:
        log.append({"id": "a", "ok": True})
        # Readable mid-run: this is what makes an interrupted run resumable.
        assert len(read_results(path)) == 1
        log.append({"id": "b", "ok": False})
    assert [row["id"] for row in read_results(path)] == ["a", "b"]


def test_result_log_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "deeper" / "out.jsonl"
    with ResultLog(path) as log:
        log.append({"id": "a"})
    assert path.exists()


def test_truncated_final_line_is_ignored(tmp_path):
    # Simulates a process killed mid-write.
    path = tmp_path / "out.jsonl"
    path.write_text('{"id": "a", "ok": true}\n{"id": "b", "ok"', encoding="utf-8")
    assert [row["id"] for row in read_results(path)] == ["a"]


def test_completed_ids_defaults_to_skipping_everything_seen(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(
        json.dumps({"id": "a", "ok": True}) + "\n" + json.dumps({"id": "b", "ok": False}) + "\n",
        encoding="utf-8",
    )
    assert completed_ids(path) == {"a", "b"}


def test_completed_ids_can_exclude_failures_for_retry(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(
        json.dumps({"id": "a", "ok": True}) + "\n" + json.dumps({"id": "b", "ok": False}) + "\n",
        encoding="utf-8",
    )
    assert completed_ids(path, include_failed=False) == {"a"}


def test_completed_ids_on_missing_file_is_empty(tmp_path):
    assert completed_ids(tmp_path / "nope.jsonl") == set()
