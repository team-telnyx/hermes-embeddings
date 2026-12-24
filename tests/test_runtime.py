"""Runtime behavior with the HTTP layer stubbed — no network, no Hermes host."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


class StubCtx:
    """Duck-typed PluginContext capturing registrations."""

    def __init__(self):
        self.tools: dict[str, dict] = {}
        self.cli: dict[str, dict] = {}

    def register_tool(self, name, toolset, schema, handler, **kw):
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler, **kw}

    def register_cli_command(self, name, help, setup_fn, handler_fn=None, description=""):
        self.cli[name] = {"help": help, "setup_fn": setup_fn, "handler_fn": handler_fn}


@pytest.fixture()
def fake_api(plugin, monkeypatch):
    """Stub _request with a deterministic 3-dim embedding service."""
    calls = []

    def vec_for(text: str) -> list[float]:
        # Run-stable deterministic vectors (hash() is PYTHONHASHSEED-random):
        # sha1 bytes -> 3 components in 1..256, same text -> same vector.
        import hashlib
        d = hashlib.sha1(text.encode()).digest()
        return [1.0 + d[0], 1.0 + d[1], 1.0 + d[2]]

    def fake_request(url, payload=None):
        calls.append({"url": url, "payload": payload})
        if url.endswith("/embeddings/models"):
            return {"models": list(plugin.KNOWN_DIMS)}
        texts = payload["input"]
        return {
            "object": "list",
            "model": payload["model"],
            "data": [
                {"object": "embedding", "index": i, "embedding": vec_for(t)}
                for i, t in enumerate(texts)
            ],
            "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
        }

    monkeypatch.setattr(plugin, "_request", fake_request)
    monkeypatch.setenv("TELNYX_API_KEY", "KEYtest")
    return calls


# -- register(ctx) ----------------------------------------------------------

def test_register_wires_tool_and_cli(plugin):
    ctx = StubCtx()
    plugin.register(ctx)
    assert "telnyx_embeddings" in ctx.tools
    tool = ctx.tools["telnyx_embeddings"]
    assert tool["toolset"] == "telnyx-embeddings"
    assert tool["requires_env"] == ["TELNYX_API_KEY"]
    assert tool["check_fn"] is plugin.check_requirements
    assert "telnyx-embeddings" in ctx.cli
    assert ctx.cli["telnyx-embeddings"]["handler_fn"] is plugin.cli_handler


def test_check_requirements_tracks_env(plugin, monkeypatch):
    monkeypatch.delenv("TELNYX_API_KEY", raising=False)
    assert plugin.check_requirements() is False
    monkeypatch.setenv("TELNYX_API_KEY", "k")
    assert plugin.check_requirements() is True


# -- tool: embed ------------------------------------------------------------

def test_embed_writes_jsonl_and_reports(plugin, fake_api):
    result = json.loads(plugin.handle_tool({
        "action": "embed",
        "texts": ["alpha", "beta"],
        "output_file": "vecs.jsonl",
    }))
    assert result["success"] is True
    assert result["count"] == 2 and result["dims"] == 3
    out = plugin._output_dir().resolve() / "vecs.jsonl"
    assert result["output_file"] == str(out)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["text"] for r in rows] == ["alpha", "beta"]
    assert all(len(r["embedding"]) == 3 for r in rows)


def test_embed_default_output_lands_in_hermes_home(plugin, fake_api):
    result = json.loads(plugin.handle_tool({"action": "embed", "texts": ["x"]}))
    assert result["success"] is True
    path = Path(result["output_file"])
    assert path.exists()
    assert str(plugin._hermes_home()) in str(path)


def test_embed_batches_large_inputs(plugin, fake_api):
    n = plugin._BATCH_SIZE + 5
    result = json.loads(plugin.handle_tool({
        "action": "embed", "texts": [f"t{i}" for i in range(n)],
    }))
    assert result["success"] is True and result["count"] == n
    embed_calls = [c for c in fake_api if c["payload"]]
    assert len(embed_calls) == 2  # 96 + 5
    assert len(embed_calls[0]["payload"]["input"]) == plugin._BATCH_SIZE


def test_embed_rejects_empty(plugin, fake_api):
    result = json.loads(plugin.handle_tool({"action": "embed", "texts": []}))
    assert result["success"] is False


def test_embed_never_sends_dimensions_param(plugin, fake_api):
    plugin.handle_tool({"action": "embed", "texts": ["a"], "model": "thenlper/gte-large"})
    for call in fake_api:
        if call["payload"]:
            assert "dimensions" not in call["payload"]


# -- tool: rank -------------------------------------------------------------

def test_rank_orders_identical_text_first(plugin, fake_api):
    result = json.loads(plugin.handle_tool({
        "action": "rank",
        "query": "the fire tv address",
        "candidates": ["unrelated text", "the fire tv address", "another thing"],
        "top_k": 2,
    }))
    assert result["success"] is True
    assert len(result["results"]) == 2
    # identical text -> identical stub vector -> cosine 1.0 -> ranked first
    assert result["results"][0]["text"] == "the fire tv address"
    assert result["results"][0]["score"] == pytest.approx(1.0)
    assert result["results"][0]["score"] >= result["results"][1]["score"]


def test_rank_requires_inputs(plugin, fake_api):
    assert json.loads(plugin.handle_tool({"action": "rank", "query": "q"}))["success"] is False
    assert json.loads(plugin.handle_tool({"action": "rank", "candidates": ["c"]}))["success"] is False


# -- tool: models / errors ----------------------------------------------------

def test_models_reports_known_dims(plugin, fake_api):
    result = json.loads(plugin.handle_tool({"action": "models"}))
    assert result["success"] is True
    by_id = {m["id"]: m["dims"] for m in result["models"]}
    assert by_id == plugin.KNOWN_DIMS


def test_unknown_action_is_structured_error(plugin):
    result = json.loads(plugin.handle_tool({"action": "explode"}))
    assert result["success"] is False and "explode" in result["error"]


def test_api_failure_is_structured_not_raised(plugin, monkeypatch):
    monkeypatch.setenv("TELNYX_API_KEY", "k")
    def boom(url, payload=None):
        raise RuntimeError("Telnyx API error 500: nope")
    monkeypatch.setattr(plugin, "_request", boom)
    result = json.loads(plugin.handle_tool({"action": "embed", "texts": ["a"]}))
    assert result["success"] is False and "500" in result["error"]


# -- mem0 recipe --------------------------------------------------------------

def test_mem0_config_shape(plugin):
    cfg = plugin.build_mem0_config({}, api_key="KEYx")
    assert cfg["mode"] == "oss"
    emb = cfg["oss"]["embedder"]
    assert emb["provider"] == "openai"
    assert emb["config"]["openai_base_url"] == plugin.BASE_URL
    assert emb["config"]["api_key"] == "KEYx"
    assert emb["config"]["embedding_dims"] == plugin.KNOWN_DIMS[plugin.DEFAULT_MODEL]
    assert cfg["oss"]["llm"]["config"]["model"] == plugin.DEFAULT_LLM_MODEL
    assert cfg["oss"]["vector_store"]["provider"] == "qdrant"


def test_mem0_config_preserves_user_keys(plugin):
    existing = {
        "user_id": "someone",
        "oss": {
            "vector_store": {"provider": "pgvector", "config": {"host": "db", "user": "u"}},
        },
    }
    cfg = plugin.build_mem0_config(existing, api_key="k")
    assert cfg["user_id"] == "someone"
    # existing vector store must NOT be replaced
    assert cfg["oss"]["vector_store"]["provider"] == "pgvector"


def test_mem0_config_no_llm(plugin):
    cfg = plugin.build_mem0_config({}, api_key="k", llm_model=None)
    assert "llm" not in cfg["oss"]


def test_mem0_config_refuses_dimensions_unsafe_model(plugin):
    with pytest.raises(ValueError, match="dimensions"):
        plugin.build_mem0_config({}, api_key="k", model="thenlper/gte-large")


def test_mem0_config_unknown_model_needs_dims(plugin):
    with pytest.raises(ValueError, match="dims"):
        plugin.build_mem0_config({}, api_key="k", model="acme/embedder-9000")


def test_masked_hides_keys_everywhere(plugin):
    cfg = plugin.build_mem0_config({}, api_key="SUPERSECRET")
    masked = json.dumps(plugin._masked(cfg))
    assert "SUPERSECRET" not in masked
    assert "********" in masked
