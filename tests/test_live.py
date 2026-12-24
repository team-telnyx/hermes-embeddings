"""Live tests against api.telnyx.com — skipped without TELNYX_API_KEY."""

from __future__ import annotations

import json
import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("TELNYX_API_KEY"),
    reason="TELNYX_API_KEY not set",
)


def test_live_models_include_default(plugin):
    models = plugin._list_models()
    assert plugin.DEFAULT_MODEL in models


def test_live_embed_round_trip(plugin):
    result = json.loads(plugin.handle_tool({
        "action": "embed",
        "texts": ["hello from the hermes embeddings plugin"],
        "output_file": "live.jsonl",
    }))
    assert result["success"] is True, result
    out = plugin._output_dir().resolve() / "live.jsonl"
    assert result["dims"] == plugin.KNOWN_DIMS[plugin.DEFAULT_MODEL]
    row = json.loads(out.read_text().splitlines()[0])
    assert len(row["embedding"]) == result["dims"]


def test_live_rank_semantics(plugin):
    result = json.loads(plugin.handle_tool({
        "action": "rank",
        "query": "how do I restart the media streaming stick?",
        "candidates": [
            "The Fire TV stick can be rebooted from Settings > My Fire TV.",
            "Croissants require laminated dough and cold butter.",
        ],
    }))
    assert result["success"] is True, result
    assert result["results"][0]["text"].startswith("The Fire TV")
