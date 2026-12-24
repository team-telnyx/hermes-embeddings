# Telnyx embeddings plugin for Hermes Agent

Vendor-maintained [Hermes Agent](https://github.com/NousResearch/hermes-agent)
plugin for [Telnyx AI text embeddings](https://developers.telnyx.com/docs/inference/embeddings)
(OpenAI-compatible, served from Telnyx GPU infrastructure).

Hermes has no dedicated embedding-provider surface, so this plugin ships the
capability through the surfaces Hermes gives plugins:

| Surface | What you get |
|---|---|
| Agent tool `telnyx_embeddings` | `embed` (vectors → JSONL file, context-safe), `rank` (semantic ordering of candidates vs a query), `models` (live catalog) |
| CLI `hermes telnyx-embeddings` | `models`, `test` (live round-trip), `mem0` (wire the mem0 memory plugin to Telnyx), `status` |
| mem0 OSS wiring | One command points Hermes' mem0 memory plugin at Telnyx for **both** the embedder and the extraction LLM — a single `TELNYX_API_KEY`, no OpenAI credential |

The plugin is dependency-free (stdlib only) and imports nothing from Hermes at
module load — it registers through the documented `register(ctx)` plugin
surface.

## Install

```bash
hermes plugins install team-telnyx/hermes-embeddings
```

The installer prompts for `TELNYX_API_KEY` (masked) and saves it to the active
profile's `.env`, then asks "Enable now?". Answer yes. Create a key at
<https://portal.telnyx.com/#/app/api-keys>.

Manual alternative:

```bash
git clone https://github.com/team-telnyx/hermes-embeddings \
  "${HERMES_HOME:-$HOME/.hermes}/plugins/hermes-embeddings"
hermes plugins enable telnyx-embeddings
hermes config set TELNYX_API_KEY "KEY..."
```

Restart any long-running `hermes gateway` after installing — plugins are
discovered once per process.

## Agent tool

Once enabled, the model can call `telnyx_embeddings`:

- `{"action": "embed", "texts": [...]}` — embeds (batched transparently),
  writes `{text, embedding}` JSONL to a new file under
  `$HERMES_HOME/plugin-data/telnyx-embeddings/`, and returns the path + dims +
  token usage. Vectors never flood the model context. `output_file` names the
  file relative to that folder; absolute paths, `..`, symlinks that leave the
  folder and existing files are refused.
- `{"action": "rank", "query": "...", "candidates": [...], "top_k": 5}` —
  returns candidates ordered by cosine similarity, with scores.
- `{"action": "models"}` — live model catalog with known dimensions.

## Models

| Model | Dimensions | Notes |
|---|---|---|
| `Qwen/Qwen3-Embedding-8B` | 4096 | default; accepts OpenAI's `dimensions` param (matryoshka) |
| `thenlper/gte-large` | 1024 | rejects the `dimensions` param |
| `intfloat/multilingual-e5-large` | 1024 | rejects the `dimensions` param |

The plugin never sends the `dimensions` request parameter — Telnyx returns
HTTP 500 for it on every model except Qwen3.

## Memory: wire mem0 to Telnyx

Hermes' one embeddings consumer is the mem0 memory plugin's OSS mode. Point
it at Telnyx (embedder + extraction LLM) with:

```bash
hermes telnyx-embeddings mem0            # preview (key masked)
hermes telnyx-embeddings mem0 --apply    # write $HERMES_HOME/mem0.json (0600)
hermes memory setup mem0                 # activate the provider if not yet
```

Flags: `--no-llm` (leave the mem0 LLM untouched), `--model`, `--llm-model`,
`--qdrant-path`, `--dims` (for models this plugin doesn't know).

Details the writer enforces:

- `embedding_dims` always matches the model, so the qdrant/pgvector
  collection is sized correctly (4096 for the default model).
- Only `dimensions`-safe models are accepted for mem0 — mem0 itself sends the
  `dimensions` param whenever `embedding_dims` is set, and Telnyx's other
  embedding models reject it.
- Your existing `mem0.json` keys (user id, vector store, …) are preserved;
  only `mode`, `oss.embedder`, and (unless `--no-llm`) `oss.llm` are set.
- mem0 reads the API key from its component config, so the key is written
  into `mem0.json`, and the file is chmod'd `0600`. The tool and CLI read
  `TELNYX_API_KEY` from the active Hermes profile.

## Inference (chat) provider

For Telnyx as a *chat/inference* provider in Hermes (live model catalog in
`hermes model`), use the companion plugin:
[team-telnyx/hermes-inference-provider](https://github.com/team-telnyx/hermes-inference-provider).
Both plugins share the same `TELNYX_API_KEY`.

## Development

```bash
python -m pytest tests -q                    # static + runtime (no network)
TELNYX_API_KEY=... python -m pytest tests -q # + live tier
```

Tests need only `pytest` (and optionally `pyyaml`); the runtime tier stubs
the HTTP layer, the live tier is skipped without a key.

## Security

Report vulnerabilities through this repository's GitHub Security Advisories
("Report a vulnerability"). Do not open public issues for security reports.

## License

[MIT](LICENSE)
