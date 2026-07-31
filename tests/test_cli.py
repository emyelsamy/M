"""End-to-end CLI coverage. The transport is faked, so nothing leaves the box."""

import json

import pytest

from conftest import FakeMessage, FakeTransport, FakeUsage
from fanout import cli
from fanout.errors import ConfigError
from fanout.records import read_results

INPUT_ROWS = [
    {"id": "a", "text": "first"},
    {"id": "b", "text": "second"},
    {"id": "c", "text": "third"},
]


@pytest.fixture
def patched_transport(monkeypatch):
    """Swap AnthropicTransport for a fake and hand the instance back to the test."""
    created = []

    def factory(*args, **kwargs):
        transport = FakeTransport(
            lambda params, index: FakeMessage.text(
                "ok", usage=FakeUsage(input_tokens=10, output_tokens=5, cache_read_input_tokens=90)
            )
        )
        created.append(transport)
        return transport

    monkeypatch.setattr("fanout.transport.AnthropicTransport", factory)
    monkeypatch.setattr(cli, "_build_client", lambda async_client: object())
    return created


def run_cli(argv):
    return cli.main(argv)


def test_render_needs_no_credentials(records_file, tmp_path, capsys):
    src = records_file(INPUT_ROWS)
    exit_code = run_cli([
        "render", "--input", str(src), "--system", "You classify text.",
        "--template", "Classify: {text}",
    ])
    assert exit_code == 0
    lines = [json.loads(l) for l in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 3
    assert lines[0]["params"]["messages"][0]["content"] == "Classify: first"
    assert lines[0]["params"]["system"][0]["cache_control"]["type"] == "ephemeral"


def test_render_can_write_to_a_file(records_file, tmp_path):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "payloads.jsonl"
    run_cli(["render", "--input", str(src), "--template", "{text}", "--out", str(out)])
    assert len(out.read_text().strip().splitlines()) == 3


def test_run_writes_one_row_per_record(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    exit_code = run_cli([
        "run", "--input", str(src), "--out", str(out),
        "--system", "sys", "--template", "{text}", "--quiet",
    ])
    assert exit_code == 0
    assert sorted(r["id"] for r in read_results(out)) == ["a", "b", "c"]


def test_run_resumes_and_skips_completed_records(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "a", "ok": True}) + "\n", encoding="utf-8")

    run_cli(["run", "--input", str(src), "--out", str(out), "--template", "{text}", "--quiet"])

    transport = patched_transport[0]
    sent = [c["messages"][0]["content"] for c in transport.create_calls]
    assert sorted(sent) == ["second", "third"]


def test_retry_failed_reruns_only_the_failures(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"id": "a", "ok": True}) + "\n" + json.dumps({"id": "b", "ok": False}) + "\n",
        encoding="utf-8",
    )

    run_cli([
        "run", "--input", str(src), "--out", str(out),
        "--template", "{text}", "--retry-failed", "--quiet",
    ])
    sent = [c["messages"][0]["content"] for c in patched_transport[0].create_calls]
    assert sorted(sent) == ["second", "third"]


def test_overwrite_discards_previous_results(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "a", "ok": True}) + "\n", encoding="utf-8")

    run_cli([
        "run", "--input", str(src), "--out", str(out),
        "--template", "{text}", "--overwrite", "--quiet",
    ])
    assert len(read_results(out)) == 3


def test_run_with_everything_already_done_is_a_no_op(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    out.write_text(
        "".join(json.dumps({"id": i, "ok": True}) + "\n" for i in ("a", "b", "c")),
        encoding="utf-8",
    )
    assert run_cli(["run", "--input", str(src), "--out", str(out), "--template", "{text}", "--quiet"]) == 0
    assert patched_transport == []


def test_run_exits_nonzero_when_a_record_fails(records_file, tmp_path, monkeypatch):
    def factory(*args, **kwargs):
        return FakeTransport(
            lambda params, index: FakeMessage(content=[], stop_reason="refusal")
        )

    monkeypatch.setattr("fanout.transport.AnthropicTransport", factory)
    monkeypatch.setattr(cli, "_build_client", lambda async_client: object())

    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    assert run_cli(["run", "--input", str(src), "--out", str(out), "--template", "{text}", "--quiet"]) == 1


def test_invalid_option_combination_fails_before_any_request(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    out = tmp_path / "out.jsonl"
    exit_code = run_cli([
        "run", "--input", str(src), "--out", str(out), "--template", "{text}",
        "--model", "claude-opus-5", "--no-thinking", "--effort", "max", "--quiet",
    ])
    assert exit_code == 2
    assert patched_transport == []
    assert not out.exists()


def test_missing_template_field_fails_the_row_not_the_run(records_file, tmp_path, patched_transport):
    src = records_file([{"id": "a", "text": "ok"}, {"id": "b"}])
    out = tmp_path / "out.jsonl"
    run_cli(["run", "--input", str(src), "--out", str(out), "--template", "{text}", "--quiet"])
    rows = {r["id"]: r for r in read_results(out)}
    assert rows["a"]["ok"] is True
    assert rows["b"]["ok"] is False and rows["b"]["error"] == "render"


def test_template_is_required():
    with pytest.raises(SystemExit):
        run_cli(["run"])


def test_template_and_template_file_are_mutually_exclusive(records_file, tmp_path):
    src = records_file(INPUT_ROWS)
    (tmp_path / "t.txt").write_text("{text}", encoding="utf-8")
    exit_code = run_cli([
        "run", "--input", str(src), "--out", str(tmp_path / "o.jsonl"),
        "--template", "{text}", "--template-file", str(tmp_path / "t.txt"), "--quiet",
    ])
    assert exit_code == 2


def test_system_and_template_can_come_from_files(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    (tmp_path / "sys.md").write_text("You are precise.", encoding="utf-8")
    (tmp_path / "tpl.txt").write_text("Text: {text}", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    run_cli([
        "run", "--input", str(src), "--out", str(out),
        "--system-file", str(tmp_path / "sys.md"),
        "--template-file", str(tmp_path / "tpl.txt"), "--quiet",
    ])
    call = patched_transport[0].create_calls[0]
    assert call["system"][0]["text"] == "You are precise."
    assert call["messages"][0]["content"].startswith("Text: ")


def test_schema_flag_produces_structured_output_requests(records_file, tmp_path, patched_transport):
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    src = records_file(INPUT_ROWS)

    run_cli([
        "run", "--input", str(src), "--out", str(tmp_path / "out.jsonl"),
        "--template", "{text}", "--schema", str(schema_path), "--quiet",
    ])
    call = patched_transport[0].create_calls[0]
    assert call["output_config"]["format"]["schema"] == schema


def test_malformed_schema_file_is_reported_cleanly(records_file, tmp_path):
    bad = tmp_path / "schema.json"
    bad.write_text("{not json", encoding="utf-8")
    src = records_file(INPUT_ROWS)
    exit_code = run_cli([
        "run", "--input", str(src), "--out", str(tmp_path / "out.jsonl"),
        "--template", "{text}", "--schema", str(bad), "--quiet",
    ])
    assert exit_code == 2


def test_cache_off_disables_prewarm_and_cache_control(records_file, tmp_path, patched_transport):
    src = records_file(INPUT_ROWS)
    run_cli([
        "run", "--input", str(src), "--out", str(tmp_path / "out.jsonl"),
        "--system", "sys", "--template", "{text}", "--cache-ttl", "off", "--quiet",
    ])
    transport = patched_transport[0]
    assert transport.prewarm_calls == []
    assert "cache_control" not in transport.create_calls[0]["system"][0]


def test_short_system_prompt_warns_about_the_cache_minimum(records_file, tmp_path, patched_transport, capsys):
    src = records_file(INPUT_ROWS)
    run_cli([
        "run", "--input", str(src), "--out", str(tmp_path / "out.jsonl"),
        "--system", "short", "--template", "{text}", "--quiet",
    ])
    assert "cache minimum" in capsys.readouterr().err


def test_report_summarizes_an_existing_results_file(tmp_path, capsys):
    out = tmp_path / "out.jsonl"
    rows = [
        {"id": "a", "ok": True, "model": "claude-opus-5", "attempts": 1, "latency_ms": 120,
         "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90,
                   "cache_creation_input_tokens": 0}, "cost_usd": 0.001},
        {"id": "b", "ok": False, "error": "refusal", "attempts": 1,
         "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                   "cache_creation_input_tokens": 0}, "cost_usd": 0.0},
    ]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    assert run_cli(["report", str(out)]) == 0
    text = capsys.readouterr().out
    assert "succeeded" in text and "refusal" in text


def test_report_json_output(tmp_path, capsys):
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "a", "ok": True, "usage": {}, "cost_usd": 0.0}) + "\n", encoding="utf-8")
    run_cli(["report", str(out), "--json"])
    assert json.loads(capsys.readouterr().out)["rows"] == 1


def test_report_on_empty_file_is_a_clean_error(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text("", encoding="utf-8")
    assert run_cli(["report", str(out)]) == 2


def test_estimate_projects_cost_from_a_sample(records_file, tmp_path, monkeypatch, capsys):
    counts = {"n": 0}

    def token_count(params):
        counts["n"] += 1
        # The first call measures the shared prefix alone.
        return 1000 if params["messages"][0]["content"] == "." else 1200

    def factory(*args, **kwargs):
        return FakeTransport(token_count=token_count)

    monkeypatch.setattr("fanout.transport.AnthropicTransport", factory)
    monkeypatch.setattr(cli, "_build_client", lambda async_client: object())

    src = records_file([{"id": str(i), "text": f"row {i}"} for i in range(50)])
    assert run_cli([
        "estimate", "--input", str(src), "--system", "sys" * 500,
        "--template", "{text}", "--sample", "3",
    ]) == 0

    text = capsys.readouterr().out
    assert "shared prefix" in text
    assert "with caching" in text
    assert "saves" in text


def test_missing_credentials_produce_a_readable_message(records_file, tmp_path, monkeypatch, capsys):
    def explode(async_client):
        raise ConfigError("could not construct an Anthropic client. Set ANTHROPIC_API_KEY")

    monkeypatch.setattr(cli, "_build_client", explode)
    src = records_file(INPUT_ROWS)
    exit_code = run_cli([
        "run", "--input", str(src), "--out", str(tmp_path / "out.jsonl"),
        "--template", "{text}", "--quiet",
    ])
    assert exit_code == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
