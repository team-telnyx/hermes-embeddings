"""Telnyx AI embeddings plugin for Hermes Agent.

Vendor-maintained Hermes plugin exposing Telnyx's OpenAI-compatible text
embeddings (https://api.telnyx.com/v2/ai/openai/embeddings) through the
surfaces Hermes actually provides to plugins:

- a ``telnyx_embeddings`` agent tool (actions: embed / rank / models),
- a ``hermes telnyx-embeddings`` CLI subcommand (models / test / mem0 / status),
- a one-command writer for the mem0 OSS memory recipe, so Telnyx serves the
  memory plugin's embedder (and optionally its extraction LLM) with a single
  ``TELNYX_API_KEY``.

The module imports nothing from Hermes at load time — ``register(ctx)``
receives everything it needs, so the plugin also works (and is tested)
standalone. Inside Hermes it reads the API key from the active profile's
secret scope and writes files under that profile's home.
"""

from __future__ import annotations

import json
import math
import os
import stat
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

__version__ = "0.1.0"

BASE_URL = "https://api.telnyx.com/v2/ai/openai"
EMBEDDINGS_URL = f"{BASE_URL}/embeddings"
MODELS_URL = f"{BASE_URL}/embeddings/models"

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-8B"
DEFAULT_LLM_MODEL = "moonshotai/Kimi-K3"

# Known embedding models and their output dimensions. The live catalog is
# authoritative for *availability*; this map is authoritative for *dims*
# (the catalog endpoint does not report them).
KNOWN_DIMS: dict[str, int] = {
    "thenlper/gte-large": 1024,
    "intfloat/multilingual-e5-large": 1024,
    "Qwen/Qwen3-Embedding-8B": 4096,
}

# Telnyx rejects OpenAI's `dimensions` request param with HTTP 500 on every
# embedding model except matryoshka Qwen3 — this plugin therefore NEVER sends
# it, and the mem0 recipe pins a model where mem0's own behavior (it sends
# `dimensions` whenever `embedding_dims` is set) is safe.
DIMENSIONS_PARAM_SAFE = {"Qwen/Qwen3-Embedding-8B"}

_BATCH_SIZE = 96
_TIMEOUT = 60


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def _secret(name: str) -> str:
    """Read *name* from the active Hermes profile (environment when standalone)."""
    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return (os.getenv(name) or "").strip()
    return (get_secret(name) or "").strip()


def _api_key() -> str:
    key = _secret("TELNYX_API_KEY")
    if not key:
        raise RuntimeError(
            "TELNYX_API_KEY is not set. Create a key at "
            "https://portal.telnyx.com/#/app/api-keys and run "
            "`hermes config set TELNYX_API_KEY <key>`"
        )
    return key


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects, so the Authorization header never leaves the API host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())


def _request(url: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
            "User-Agent": f"hermes-embeddings/{__version__}",
        },
        data=json.dumps(payload).encode() if payload is not None else None,
    )
    try:
        with _OPENER.open(req, timeout=_TIMEOUT) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode(errors="replace")[:500]
        except Exception:
            pass
        if exc.code == 401:
            raise RuntimeError(
                "Telnyx rejected the API key (401). Check TELNYX_API_KEY "
                "for this Hermes profile"
            ) from exc
        raise RuntimeError(f"Telnyx API error {exc.code}: {detail}") from exc


def _embed_batch(texts: list[str], model: str) -> tuple[list[list[float]], dict]:
    """Embed *texts* (batching transparently). Returns (vectors, usage)."""
    vectors: list[list[float]] = []
    usage = {"prompt_tokens": 0, "total_tokens": 0}
    for start in range(0, len(texts), _BATCH_SIZE):
        chunk = texts[start:start + _BATCH_SIZE]
        out = _request(EMBEDDINGS_URL, {"input": chunk, "model": model})
        rows = sorted(out.get("data", []), key=lambda r: r.get("index", 0))
        vectors.extend(r["embedding"] for r in rows)
        for k in usage:
            usage[k] += (out.get("usage") or {}).get(k) or 0
    if len(vectors) != len(texts):
        raise RuntimeError(
            f"Telnyx returned {len(vectors)} embeddings for {len(texts)} inputs"
        )
    return vectors, usage


def _list_models() -> list[str]:
    out = _request(MODELS_URL)
    models = out.get("models") or []
    return [m for m in models if isinstance(m, str)]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

def _hermes_home() -> Path:
    """The active profile's home (``HERMES_HOME`` when standalone)."""
    try:
        from hermes_constants import get_hermes_home
    except ImportError:
        env = os.getenv("HERMES_HOME")
        return Path(env).expanduser() if env else Path.home() / ".hermes"
    return Path(get_hermes_home())


def _output_dir() -> Path:
    return _hermes_home() / "plugin-data" / "telnyx-embeddings"


def _output_path(requested: str | None) -> Path:
    """Resolve an embed output path, keeping it inside the plugin data folder."""
    name = requested or f"telnyx-embeddings-{int(time.time())}-{uuid.uuid4().hex[:8]}.jsonl"
    relative = Path(name)
    if relative.is_absolute() or name.startswith("~") or ".." in relative.parts:
        raise ValueError(
            "output_file must be a relative path inside the plugin data folder "
            "(no absolute paths, '~' or '..')"
        )
    base = _output_dir()
    base.mkdir(parents=True, exist_ok=True)
    root = base.resolve()
    path = (root / relative).resolve()  # follows symlinks
    if path == root or not path.is_relative_to(root):
        raise ValueError("output_file resolves outside the plugin data folder")
    if os.path.lexists(root / relative) or path.exists():
        raise ValueError(f"output_file already exists: {name}")
    return path


# --------------------------------------------------------------------------
# Agent tool
# --------------------------------------------------------------------------

TOOL_SCHEMA = {
    "name": "telnyx_embeddings",
    "description": (
        "Text embeddings via the Telnyx AI API. Actions: 'embed' writes "
        "vectors for texts to a JSONL file (returns the path, dims, and "
        "token usage — vectors never flood the context); 'rank' orders "
        "candidate texts by semantic similarity to a query; 'models' lists "
        "available embedding models."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["embed", "rank", "models"],
                "description": "Operation to perform.",
            },
            "texts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "embed: the texts to embed.",
            },
            "query": {
                "type": "string",
                "description": "rank: the query to compare candidates against.",
            },
            "candidates": {
                "type": "array",
                "items": {"type": "string"},
                "description": "rank: candidate texts to order by similarity.",
            },
            "model": {
                "type": "string",
                "description": f"Embedding model (default {DEFAULT_MODEL}).",
            },
            "top_k": {
                "type": "integer",
                "description": "rank: return only the best k candidates.",
            },
            "output_file": {
                "type": "string",
                "description": (
                    "embed: name of a new JSONL file, relative to "
                    "HERMES_HOME/plugin-data/telnyx-embeddings/ (default: a "
                    "timestamped name). Existing files are never overwritten."
                ),
            },
        },
        "required": ["action"],
    },
}


def _tool_embed(args: dict) -> dict:
    texts = args.get("texts") or []
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        return {"success": False, "error": "embed requires a non-empty 'texts' array of strings"}
    model = args.get("model") or DEFAULT_MODEL
    path = _output_path(args.get("output_file"))  # reject before calling the API
    vectors, usage = _embed_batch(texts, model)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        for text, vec in zip(texts, vectors):
            fh.write(json.dumps({"text": text, "embedding": vec}) + "\n")

    return {
        "success": True,
        "model": model,
        "count": len(vectors),
        "dims": len(vectors[0]),
        "usage": usage,
        "output_file": str(path),
    }


def _tool_rank(args: dict) -> dict:
    query = (args.get("query") or "").strip()
    candidates = args.get("candidates") or []
    if not query:
        return {"success": False, "error": "rank requires 'query'"}
    if not candidates or not all(isinstance(c, str) for c in candidates):
        return {"success": False, "error": "rank requires a non-empty 'candidates' array of strings"}
    model = args.get("model") or DEFAULT_MODEL
    vectors, usage = _embed_batch([query] + list(candidates), model)
    qvec, cvecs = vectors[0], vectors[1:]
    scored = sorted(
        (
            {"index": i, "text": c, "score": round(_cosine(qvec, v), 6)}
            for i, (c, v) in enumerate(zip(candidates, cvecs))
        ),
        key=lambda r: r["score"],
        reverse=True,
    )
    top_k = args.get("top_k")
    if isinstance(top_k, int) and top_k > 0:
        scored = scored[:top_k]
    return {"success": True, "model": model, "results": scored, "usage": usage}


def _tool_models(_args: dict) -> dict:
    models = _list_models()
    return {
        "success": True,
        "models": [{"id": m, "dims": KNOWN_DIMS.get(m)} for m in models],
        "default": DEFAULT_MODEL,
    }


def handle_tool(args: dict, **_kw) -> str:
    """Dispatch for the ``telnyx_embeddings`` tool. Always returns JSON."""
    action = (args or {}).get("action") or ""
    try:
        if action == "embed":
            result = _tool_embed(args)
        elif action == "rank":
            result = _tool_rank(args)
        elif action == "models":
            result = _tool_models(args)
        else:
            result = {
                "success": False,
                "error": f"unknown action {action!r}; expected embed | rank | models",
            }
    except Exception as exc:  # network/auth errors -> structured, never raise
        result = {"success": False, "error": str(exc)}
    return json.dumps(result)


def check_requirements() -> bool:
    return bool(_secret("TELNYX_API_KEY"))


# --------------------------------------------------------------------------
# mem0 OSS recipe
# --------------------------------------------------------------------------

def build_mem0_config(
    existing: dict | None,
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    dims: int | None = None,
    llm_model: str | None = DEFAULT_LLM_MODEL,
    qdrant_path: str | None = None,
) -> dict:
    """Merge the Telnyx OSS recipe into an existing mem0.json dict.

    Only ``mode``, ``oss.embedder``, ``oss.llm`` (when *llm_model* is set),
    and a default ``oss.vector_store`` (only when absent) are touched —
    every other key the user has is preserved.
    """
    resolved_dims = dims or KNOWN_DIMS.get(model)
    if not resolved_dims:
        raise ValueError(
            f"Unknown embedding dims for {model!r} — pass dims explicitly "
            f"(known models: {', '.join(sorted(KNOWN_DIMS))})"
        )
    if model not in DIMENSIONS_PARAM_SAFE:
        raise ValueError(
            f"{model!r} rejects the OpenAI 'dimensions' request parameter, "
            "which mem0 sends whenever embedding_dims is set. Use "
            f"{DEFAULT_MODEL!r} for mem0 (other models remain fine for the "
            "telnyx_embeddings tool)."
        )

    cfg = dict(existing or {})
    cfg["mode"] = "oss"
    oss = dict(cfg.get("oss") or {})

    oss["embedder"] = {
        "provider": "openai",
        "config": {
            "model": model,
            "openai_base_url": BASE_URL,
            "api_key": api_key,
            "embedding_dims": resolved_dims,
        },
    }
    if llm_model:
        oss["llm"] = {
            "provider": "openai",
            "config": {
                "model": llm_model,
                "openai_base_url": BASE_URL,
                "api_key": api_key,
            },
        }
    if "vector_store" not in oss:
        oss["vector_store"] = {
            "provider": "qdrant",
            "config": {"path": qdrant_path or str(_hermes_home() / "mem0_qdrant")},
        }
    elif qdrant_path:
        vs = dict(oss["vector_store"])
        vs_cfg = dict(vs.get("config") or {})
        vs_cfg["path"] = qdrant_path
        vs["config"] = vs_cfg
        oss["vector_store"] = vs

    cfg["oss"] = oss
    return cfg


def _masked(cfg: dict) -> dict:
    """Deep-copy of a mem0 config with api_key values masked for display."""
    def walk(node):
        if isinstance(node, dict):
            return {
                k: ("********" if k == "api_key" and isinstance(v, str) else walk(v))
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node
    return walk(cfg)


# --------------------------------------------------------------------------
# CLI: hermes telnyx-embeddings <verb>
# --------------------------------------------------------------------------

def cli_setup(parser) -> None:
    sub = parser.add_subparsers(dest="verb")

    sub.add_parser("models", help="List Telnyx embedding models (live catalog)")

    p_test = sub.add_parser("test", help="Round-trip a live embedding to verify key + endpoint")
    p_test.add_argument("--model", default=DEFAULT_MODEL)

    p_mem0 = sub.add_parser(
        "mem0",
        help="Point the mem0 memory plugin's OSS mode at Telnyx (embedder + optional LLM)",
    )
    p_mem0.add_argument("--apply", action="store_true",
                        help="Write mem0.json (default: preview only)")
    p_mem0.add_argument("--model", default=DEFAULT_MODEL, help="Embedding model")
    p_mem0.add_argument("--dims", type=int, default=None,
                        help="Embedding dims override (required for unknown models)")
    p_mem0.add_argument("--llm-model", default=DEFAULT_LLM_MODEL,
                        help="Extraction LLM model")
    p_mem0.add_argument("--no-llm", action="store_true",
                        help="Leave the mem0 LLM config untouched")
    p_mem0.add_argument("--qdrant-path", default=None,
                        help="Qdrant local path (default: HERMES_HOME/mem0_qdrant)")

    sub.add_parser("status", help="Show whether mem0.json points at Telnyx")


def cli_handler(args) -> int:
    verb = getattr(args, "verb", None)
    try:
        if verb == "models":
            models = _list_models()
            for m in models:
                dims = KNOWN_DIMS.get(m)
                mark = " (default)" if m == DEFAULT_MODEL else ""
                print(f"  {m:<36} {dims or '?':>5} dims{mark}")
            return 0

        if verb == "test":
            t0 = time.time()
            vectors, usage = _embed_batch(["hermes embeddings smoke test"], args.model)
            ms = int((time.time() - t0) * 1000)
            print(f"ok: {args.model} -> {len(vectors[0])} dims, "
                  f"{usage['total_tokens']} tokens, {ms} ms")
            return 0

        if verb == "mem0":
            path = _hermes_home() / "mem0.json"
            existing = {}
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
            cfg = build_mem0_config(
                existing,
                api_key=_api_key(),
                model=args.model,
                dims=args.dims,
                llm_model=None if args.no_llm else args.llm_model,
                qdrant_path=args.qdrant_path,
            )
            print(json.dumps(_masked(cfg), indent=2))
            if not args.apply:
                print(f"\npreview only — rerun with --apply to write {path}")
                return 0
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            path.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0600: file embeds the API key
            print(f"\nwrote {path} (mode 0600)")
            print("Restart any long-running gateway, then enable the provider: "
                  "hermes memory setup mem0")
            return 0

        if verb == "status":
            path = _hermes_home() / "mem0.json"
            if not path.exists():
                print(f"no mem0.json at {path}")
                return 1
            cfg = json.loads(path.read_text(encoding="utf-8"))
            emb = ((cfg.get("oss") or {}).get("embedder") or {})
            url = (emb.get("config") or {}).get("openai_base_url", "")
            on_telnyx = "telnyx.com" in url
            print(f"mode:      {cfg.get('mode')}")
            print(f"embedder:  {emb.get('provider')} @ {url or '(default)'} "
                  f"model={(emb.get('config') or {}).get('model')}")
            print(f"telnyx:    {'yes' if on_telnyx else 'no'}")
            print(f"key:       {'set' if _secret('TELNYX_API_KEY') else 'MISSING'} (TELNYX_API_KEY)")
            return 0 if on_telnyx else 1

        print("usage: hermes telnyx-embeddings {models|test|mem0|status}")
        return 2
    except Exception as exc:
        print(f"error: {exc}")
        return 1


# --------------------------------------------------------------------------
# Plugin entry point
# --------------------------------------------------------------------------

def register(ctx) -> None:
    ctx.register_tool(
        name="telnyx_embeddings",
        toolset="telnyx-embeddings",
        schema=TOOL_SCHEMA,
        handler=handle_tool,
        check_fn=check_requirements,
        requires_env=["TELNYX_API_KEY"],
        description="Telnyx AI text embeddings (embed / rank / models)",
        emoji="🧭",
    )
    ctx.register_cli_command(
        name="telnyx-embeddings",
        help="Telnyx embeddings: list models, live test, wire mem0 OSS memory",
        setup_fn=cli_setup,
        handler_fn=cli_handler,
        description=(
            "Manage the Telnyx embeddings integration: inspect the live model "
            "catalog, verify the API key, and point the mem0 memory plugin's "
            "OSS mode at Telnyx."
        ),
    )
