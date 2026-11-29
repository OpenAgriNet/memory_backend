# amul-memory

Conversational memory for Amul's Sarlaben assistant. Current local design reviewed
with Gautam on 9 September 2026; no rollout is implied by these source changes.

- `service/`: FastAPI storage and retrieval over Qdrant.
- `dreamer/`: background agent, source selection, write checks, consolidation, and
  standing-record derivation from farmer chat traces.
- `tests/`: offline regression tests plus a separate live-service integration suite.

Qdrant is the only store. The bot (`amul-oan-api`) reads memory through this
service's `/internal/...` routes; `dreamer/worker.py` reads settled farmer turns from
Langfuse and writes through the same API. Every route except `/health` needs
`Authorization: Bearer $MEMORY_INTERNAL_TOKEN`.

Run: `service/Dockerfile` (API, port 8100) and `dreamer/Dockerfile` (worker, build from
the repo root). The worker's only state is a high-water mark in
`MEMORY_WORKER_STATE_COLLECTION`; each cycle processes turns up to now minus
`MEMORY_SETTLE_SECONDS`, one dreamer run per farmer.
Start with [the design](../oan_horizon/future_work/memory_amul/memory-overview.md),
[API contracts](../oan_horizon/future_work/memory_amul/api-and-integration.md), and
[the review ledger](../oan_horizon/future_work/memory_amul/design-review-2026-09-09.md).

## Environment and dev Qdrant

Copy [.env.example](.env.example) to `.env` and set the Qdrant API key and embedding
and model endpoints. `.env` is ignored by git; process environment takes precedence.
`AMUL_MEMORY_ENV_FILE` selects a different environment file. Containers should use
`--env-file` or Compose `env_file`; credentials are not copied into the image.

- `QDRANT_URL`: complete HTTP(S) REST endpoint, including a port only when needed.
- `QDRANT_API_KEY`: sent as `api-key` on Qdrant requests; leave empty only for an
  unauthenticated local instance. It is not sent to the embedding/model services.
- `QDRANT_COLLECTION`: collection used by the memory service and repair commands.
- `EMBED_MODEL`, `EMBED_DIM`: embedding model (multilingual-e5-large, run in-process with
  FastEmbed; set `FASTEMBED_CACHE_PATH` to reuse a downloaded copy) and vector size.
- `DREAMER_BASE_URL`, `DREAMER_MODEL`: configured OpenAI-compatible model endpoint.
- `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`: the source
  project for background learning. Set all three together; partial configuration
  fails explicitly. There is one active configuration and no credential-file or
  environment-selection fallback. The local demo now selects dev
  Langfuse; historical production backtests remain frozen in their run directories.
- `MEMORY_API_URL`, `MEMORY_INTERNAL_TOKEN`: the Memory API and its bearer token (API,
  worker and bot share it).
- `MEMORY_SCAN_INTERVAL_SECONDS`, `MEMORY_SETTLE_SECONDS`, `MEMORY_FIRST_LOOKBACK_SECONDS`,
  `MEMORY_FARMER_ALLOWLIST`: worker cadence, settle delay, first-run window, and who gets
  memory written (comma-separated phones, read from Langfuse one farmer at a time, or `*`
  for every eligible farmer; empty = nobody).
- `LOG_LEVEL` (default `warning`), `ENVIRONMENT` (`production` / `dev`): both services log
  JSON lines on stdout (`service/jsonlog.py`) with counts, durations and error classes,
  never a farmer id or any text. At `warning` a healthy worker cycle prints nothing; a
  failed farmer, a cycle with failures, a cycle slower than `MEMORY_SLOW_CYCLE_SECONDS`
  (default 1500), a failed dreamer pass, a failed cycle and an API request that errors
  each print one line. `info` adds one line per cycle, `debug` one per farmer.
- `MEMORY_LOG_CONTENT` (default off): when off, the worker log keeps only counts; the
  dreamer's headlines, notes, model replies and error text are dropped. It takes effect
  only with `LOG_LEVEL=debug`, and only where reading farmer summaries in the log is
  acceptable (dev). The API's access log carries the farmer's phone in each path; set
  `UVICORN_ACCESS_LOG=false` to drop it.
- `BACKTEST_API_URL`, `BACKTEST_COLLECTION`: isolated evaluation service and collection.

Qdrant REST over HTTPS is sufficient; this implementation does not need gRPC.
Service, repair and snapshot paths use the same environment-sourced API key.
Maintenance commands now use `QDRANT_URL`; the old `QDRANT_HTTP` setting is no
longer their connection setting. Authentication/server errors during the initial
collection check fail startup instead of attempting collection creation.

For a new experiment, endpoints come from the environment. Existing experiment
`config.json` files keep their frozen endpoints as provenance; they are not
silently retargeted to a different database. API keys are never saved in those files.
Use `python3 scripts/backtest_20.py check_qdrant --work <run-directory>` for a
read-only authenticated collection-list check. Run `start`, `train`, `snapshot`
and `reply` with that same directory after preparing its fixtures.

The synthetic diagnostic for the requested existing test farmer is reviewed in
`../amul-memory-backtest/20260909-synthetic-57046/`. Its source conversations are
invented and belong only in its dedicated test collection. They are not real
farmer facts or production Langfuse conversations. Authenticated dev connectivity
and the first 40-answer run completed. A separate replay through the bot's direct
Qdrant reader is in `../amul-memory-backtest/20260909-synthetic-57046-direct/`.

## Reading and writing

Use a small standing record every enabled turn, search relevant summaries and inline contents automatically,
and let the existing reply agent choose `search_memories`, `list_memories`, or
`read_memory` for more evidence. Memories have no category labels. Optional metadata
keys are flexible; exact filtering covers recorded values and can miss untagged entries.

Program teams control standing fields in [profile_fields.json](service/profile_fields.json).
The writer and service load the same configuration (`MEMORY_PROFILE_SCHEMA` can select
another file). The seven current names are optional-value starting fields, not a
mandatory taxonomy. Unknown fields are omitted/reported; bounds are enforced.

Only the administrative settings endpoint writes the separate Qdrant reply-use flag.
The global bot switch defaults off. Per-farmer settings currently default on; explicit
off and failed flag reads suppress reply memory. Background learning can continue via
internal reads without changing that flag. Keep the service's writes and internal
routes restricted to trusted callers; the service itself does not implement end-user
authentication.

The background agent proposes changes through `writer.apply`. Failed or malformed
checks retry once, then block saving and report the proposal for retry. The standing
record uses this boundary too. Source turns are selected per memory, and dates/session
counts are derived by code. Updates preserve omitted detail and save a replacement
before retiring its predecessor. Previous-version links are generated by update code,
not accepted from arbitrary create requests.

## Long episodes and reading budgets

Level 2 contains a summary plus an inline contents page with at most five rows.
Each row describes a range such as “chunks 3–4: registration attempts and missing
receipts.” Contents rows are navigation hints, not category labels or metadata keys.
Code partitions adjacent chunks into at most five groups; the model describes each
group. Code checks coverage and character limits, so the model need not count ranges.

The writer saves the full proposed Level 3 account without an automatic condensation
pass. Code splits it at paragraph/sentence/word boundaries where possible, preserving
every character. Defaults, shared by the writer and service:

| Setting | Default |
|---|---:|
| `MEMORY_CHUNK_MAX_CHARS` | 1,200 characters per stored chunk |
| `MEMORY_SUMMARY_MAX_CHARS` | 350 characters for the Level 2 summary |
| `MEMORY_CONTENTS_ROW_MAX_CHARS` | 120 characters per contents row |
| Contents rows | At most 5 |

Each chunk is separately embedded and searchable. The agent can search all this
farmer's Level 3 passages, optionally restrict to an episode, or directly read chunk
numbers from the contents page. Natural-language queries and specific keyword strings
both use dense semantic retrieval today; there is no separate exact keyword index.
The contents cannot mention every fact, so search is independent of its rows.

Latest simplification approved by Gautam: tools return complete chunks, never
character-truncated pieces. The Amul agent does not choose character budgets, offsets,
or result counts. Search accepts a query and optional episode reference; read accepts
an episode reference and optional chunk numbers. Listing retains optional state,
metadata filters and a next-page cursor. History reading remains optional.

Program defaults are three search chunks, three read chunks per page, eight list
summaries, and six requests per turn. The 12,000-character evidence guard stops
additional output rather than cutting a chunk. Memory tools serialize concurrent
calls so they share that guard. A response suggests the next whole chunk numbers.
Chunk numbers belong to one immutable episode version. Automatic context has a
separate 4,500-character limit and keeps a summary and its contents together when
dropping overflow. Low-level offset API reading remains for compatibility; neither
the reply agent nor the background read tool exposes character offsets.

This preserves the proposed account, not every fact in the source transcript:
extraction and merge proposals can still omit evidence. Earlier stored versions and
source references remain available for audit. Legacy entries get a readable layout
without a hidden write; an explicit internal index route can index their passages.

## Infrastructure and local commands

Qdrant owns the data and two named dense vectors (`headline`, `expanded`). The service
embeds in-process with FastEmbed (multilingual-e5-large, `passage: ` / `query: ` prefixes),
the same vectors the earlier Marqo setup produced.
Changing embedding models requires deliberate compatibility checking/re-embedding.

Build the service from its own directory:

```bash
docker build -t amul-memory-api:review ./service
```

Run it only against an intended collection/network. Startup creates missing schema;
it does not rebuild farmer memories. A local demo API serves this source on port
8101; the production bot has not been deployed or enabled.

Background job examples (these read source logs and may invoke a model; non-dry runs
write memory):

```bash
python3 dreamer/dreamer.py --farmer <id> --days 30 --dry-run
python3 dreamer/dreamer.py --farmer <id> --days 30 --until 2026-08-21T00:00:00Z
```

The default is the tool-using agent. `--pipeline` retains the older baseline for
comparison; it is not an automatic fallback. Credentials are resolved at runtime,
never copied into memory or these docs. Langfuse access is read-only.

## Verification

Offline, with no service/model calls:

```bash
python3 -m unittest discover -s tests -p 'test_unit.py'
python3 -m unittest discover -s tests -p 'test_review_regressions.py'
python3 -m unittest discover -s tests -p 'test_bot_tools.py'
```

`tests/test_service.py` writes synthetic records only when `AMUL_MEMORY_INTEGRATION=1`.
`python3 tests/run_isolated.py` starts disposable Qdrant and fixture-embedding API
instances, runs chunk/HTTP contracts and stops them. It never uses the demo collection.
Ordinary unittest discovery skips service tests unless explicitly enabled.

Mechanical tests do not establish memory usefulness, merge correctness, privacy-check
recall, or live latency. Those require the documented held-out backtest. Scheduling,
durable retries, correction/deletion, voice parity, outreach, and rollout remain
separate work.

See [the one-farmer demo review](../oan_horizon/future_work/memory_amul/demo-review-2026-09-09.md) for measured results, failures and the bot diff review.


## Frozen 20-farmer backtest

`scripts/backtest_20.py` selects a deterministic cohort, freezes each farmer's
training turns and cutoff, starts an isolated service/collection, builds memories,
prepares recorded Amul agent requests, snapshots the database and generates paired
answers. The actions are `select`, `start`, `train`, `prepare`, `snapshot`, `reply`.
The run directory is `../amul-memory-backtest/20260909-20-farmers`; private source
traces, answers and CSVs stay outside git. Existing cohort and completed pairs are
reused, not replaced. Running the workflow requires the configured local services.

`dreamer/dreamer.py --farmer <id> --until <cutoff> --turns-file <frozen.json>`
accepts frozen training input and rejects any turn after the cutoff before writing.
Reply replay uses the recorded full Amul prompt/history and real memory tool
functions with frozen operational tool results; it does not perform live actions
or execute the HTTP/translation pipeline. Both arms use the configured Gemma model.

`scripts/review_backtest.py show <start> <end>` presents blind A/B pairs. Independent
assistant reviews are saved in `reviews.json`; `apply` requires complete pairs and
exports their scores/reasons to `memory_comparison.csv`. It does not generate scores
from answer length, tool use or the same model that wrote the answers.
See [the completed backtest review](../oan_horizon/future_work/memory_amul/backtest-review-2026-09-09.md).


## Retention-gate review and follow-up study

The shared usefulness rule evaluates each statement without a write/skip quota.
It separates unresolved record concerns and personal goals from routine lookups,
and explicitly allows ordinary livestock health while retaining the existing
human-privacy and honesty restrictions. Both agent and pipeline use the rule.

The replay runner accepts `--work <directory>` for a separate experiment. Each
experiment supplies its own frozen cohort, service port and collection. The
`policy` action exercises eight live-model allow/block examples. `gate` reviews
four recorded mixed/routine batches in dry-run mode; no proposals from that action
are stored. `followup_prepare` preserves recorded later-session questions and flags
missing telemetry without substituting questions based on the answer outcomes.
The final follow-up artifacts live in
`../amul-memory-backtest/20260909-followups-v2/`; the initial tuning attempt and the
original 20-farmer baseline remain separate.

`batch_sizes` compares caps of 10, 5 and 3 on the same four target examples,
using their actual chronological batch boundaries. It is a dry run and preserves
raw proposals, refusals and timings. The small study found no recovery gain from
smaller batches; the default remains 10. See the
[follow-up review](../oan_horizon/future_work/memory_amul/followup-review-2026-09-09.md)
for the scored answer CSV, memory inventory, evidence and remaining failures.
