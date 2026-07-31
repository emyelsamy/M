# fanout

[![CI](https://github.com/emyelsamy/M/actions/workflows/ci.yml/badge.svg)](https://github.com/emyelsamy/M/actions/workflows/ci.yml)

A batch inference runner for the Claude API, built around one question: **how do
you run the same prompt over 50,000 records for as little money and wall-clock
time as possible, without silently corrupting the output?**

Most of the cost of a batch job is the part of the prompt that never changes.
fanout is organized around exploiting that, and around never losing work.

```bash
fanout run \
  --input reviews.jsonl \
  --out triage.jsonl \
  --system-file system.md \
  --template 'Review: {text}' \
  --schema triage.schema.json \
  --effort low --concurrency 16
```

```
rows                5000
  succeeded         4993
  failed            7
  needed a retry    12

prompt tokens       3,412,880
  uncached          198,400
  cache read        3,213,869
  cache write       611
output tokens       184,220
cache hit rate      94.2%

latency p50/p95     820ms / 1450ms
estimated cost      $6.41
```

## What it does for efficiency

**Caches the shared prefix, and pre-warms it.** The system prompt is sent as a
cached prefix; per-record content goes in the user turn, after the cache
breakpoint. The subtlety is that a cache entry only becomes readable once the
first response starts streaming — so firing 16 workers at a cold cache means all
16 pay full price for the prefix. fanout sends one `max_tokens: 0` request first
to write the cache, then fans out. On a long system prompt that is most of the
bill.

**Prices the run before you commit to it.** `fanout estimate` measures the shared
prefix and a sample of records with the token-counting endpoint, then projects
the cost three ways:

```
records             5000
shared prefix       ~1,204 tokens (cacheable)
per-record content  ~86 tokens
assumed output      500 tokens/record

without caching     $95.30
with caching        $34.02  (saves ~64%)
with --batch too    $17.01  (50% Batch API discount)
```

**Runs concurrently, with backoff that respects `retry-after`.** Failures are
classified: 429/5xx/connection errors are retried with jittered exponential
backoff, 4xx client errors are not — retrying a malformed request just
multiplies the same failure across every record.

**Halves the bill when latency doesn't matter.** `--batch` routes through the
Batch API for a 50% discount. Requests are chunked, polled, and matched back by
custom id (batch results arrive in arbitrary order).

## What it does for correctness

These are the failure modes that quietly produce a bad output file rather than
an error:

- **Refusals are not answers.** A policy refusal returns HTTP 200 with empty or
  partial content. fanout checks `stop_reason` before reading content, so a
  refusal is recorded as a failure instead of an empty string. Refusal fallbacks
  are on by default, re-serving a declined request on a fallback model.
- **Truncated output is not an answer.** `stop_reason: max_tokens` fails the row
  and keeps the partial text, so `--retry-failed` can re-run it with a bigger
  budget.
- **Invalid option combinations fail before the run, not during it.** Disabling
  thinking above `high` effort on Opus 5, an effort level the model doesn't
  support, `--max-tokens` past the model's ceiling — all rejected up front, when
  it costs you nothing.
- **A bad credential stops the run.** An auth, permission, or unknown-model
  failure applies to every record identically, so fanout aborts instead of
  writing one identical failure per row.
- **Interrupts are resumable.** Results are appended and flushed per row, so a
  killed run loses at most the in-flight requests. Rerunning the same command
  skips what's already done.
- **A too-short system prompt is warned about.** Below the model's cacheable
  minimum, `cache_control` is silently a no-op; fanout tells you rather than
  letting you wonder why the hit rate is zero.

## Install

```bash
uv venv && uv pip install -e ".[dev]"
```

Credentials resolve the way the SDK resolves them: `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, or a profile from `ant auth login`. Nothing is
hard-coded and no key is read from anywhere else.

## Commands

| Command | What it does | Needs credentials |
|---|---|---|
| `fanout run` | Run the prompt over every record | yes |
| `fanout estimate` | Preflight token counts and projected cost | yes |
| `fanout render` | Print the exact request payloads, send nothing | **no** |
| `fanout report` | Summarize spend, cache hit rate, and failures | **no** |

`render` is the dry run — it shows the precise JSON that would be sent, which is
the fastest way to confirm the cache breakpoint and schema landed where you
expect.

## Input and output

Input is JSONL, one object per line. `--template` pulls fields from each record:
`{text}` and `{user.name}` both work, and literal JSON braces in a template are
left alone, so no escaping is needed for prompts containing examples.

Output is JSONL, one row per record, written in **completion order** — key on
`id`, not position:

```json
{"id": "r1", "ok": true, "output": {"sentiment": "negative", "severity": "medium"},
 "model": "claude-opus-5", "stop_reason": "end_turn", "attempts": 1, "latency_ms": 820,
 "usage": {"input_tokens": 42, "output_tokens": 38, "cache_read_input_tokens": 611,
           "cache_creation_input_tokens": 0}, "cost_usd": 0.00126}
```

With `--schema`, `output` is the parsed object, and a response that doesn't parse
fails the row instead of passing a string through as structured data.

## Resuming

Rerunning the same command skips records already in the output file.

```bash
fanout run ... --out results.jsonl     # interrupted at record 3,000
fanout run ... --out results.jsonl     # picks up at 3,001
fanout run ... --out results.jsonl --retry-failed   # also re-runs failures
fanout run ... --out results.jsonl --overwrite      # start clean
```

## Options worth knowing

| Flag | Why |
|---|---|
| `--effort low\|medium\|high\|xhigh\|max` | The main cost/quality dial. Extraction and classification often hold up at `low`. |
| `--cache-ttl 5m\|1h\|off` | `1h` costs more to write but survives gaps in bursty traffic. |
| `--concurrency N` | Bounded in-flight requests. Raise until you hit your rate limit. |
| `--batch` | 50% cheaper, completes within hours rather than seconds. |
| `--no-prewarm` | Skip the cache-warming request (it costs one write). |
| `--limit N` | Try the pipeline on a handful of records first. |

## Try it without a key

```bash
# See exactly what would be sent
fanout render --input examples/reviews.jsonl \
  --system-file examples/system.md \
  --template 'Review: {text}' \
  --schema examples/triage.schema.json

# Summarize a results file
fanout report results.jsonl
```

### Drive the whole pipeline end to end

`tools/mock_api.py` is a small stand-in for the Messages API. Point the SDK at
it and the real CLI runs the real transport layer over real HTTP — concurrency,
pre-warm, caching, retries, resume and all:

```bash
python tools/mock_api.py &                     # listens on 127.0.0.1:8787
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_API_KEY=not-a-real-key        # the mock ignores it

fanout run --input examples/reviews.jsonl --out /tmp/triage.jsonl \
  --system-file examples/system.md --template 'Review: {text}' \
  --schema examples/triage.schema.json --max-tokens 512 --concurrency 8
```

The mock deliberately misbehaves so the interesting paths run: it treats the
first request for a prefix as a cache write and the rest as reads, refuses one
record outright, and fails another twice with a 500 before letting it through.
Kill the results file halfway and rerun the same command to watch resume work.

This exercises fanout's plumbing, **not** the real API's behavior — the mock
only knows what this project believes the wire format to be.

## Tests

```bash
uv run pytest
```

144 tests, no network and no API key required — the SDK is faked at the
transport boundary. All request-shaping logic is pure functions over dicts,
which is what makes the tricky parts (cache placement, model-specific validation
rules, batch/fallback interactions) testable at all.

CI runs the suite on Python 3.10–3.12, then smoke-tests the CLI with no
credentials present, so "runs without an API key" stays a property the build
enforces rather than a claim in this README.

## A note on scope

The request-shaping, retry, resume, cost, and reporting logic is covered by the
test suite. The transport layer is a thin adapter over the official SDK and has
been exercised against fakes, not against the live API — this project was built
in an environment with no API key available, so live end-to-end behavior against
`api.anthropic.com` is unverified.
