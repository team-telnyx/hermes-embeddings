"""Static contracts: manifest shape, model catalog invariants, tool schema."""

from __future__ import annotations

import re
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _manifest() -> dict:
    try:
        import yaml
        return yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text())
    except ModuleNotFoundError:
        # Minimal fallback so the static tier runs even without pyyaml.
        text = (PLUGIN_DIR / "plugin.yaml").read_text()
        return {
            "name": re.search(r"^name:\s*(\S+)", text, re.M).group(1),
            "requires_env_raw": text,
        }


def test_manifest_identity():
    m = _manifest()
    assert m["name"] == "telnyx-embeddings"


def test_manifest_declares_key(plugin):
    text = (PLUGIN_DIR / "plugin.yaml").read_text()
    assert "TELNYX_API_KEY" in text
    assert "portal.telnyx.com" in text


def test_every_known_model_has_positive_dims(plugin):
    assert plugin.KNOWN_DIMS
    for model, dims in plugin.KNOWN_DIMS.items():
        assert isinstance(dims, int) and dims > 0, model


def test_default_model_is_dimensions_param_safe(plugin):
    # mem0 sends OpenAI's `dimensions` param whenever embedding_dims is set;
    # the default model MUST be one Telnyx accepts it for.
    assert plugin.DEFAULT_MODEL in plugin.KNOWN_DIMS
    assert plugin.DEFAULT_MODEL in plugin.DIMENSIONS_PARAM_SAFE


def test_dimensions_param_safe_is_subset_of_known(plugin):
    # relationship contract, not a snapshot
    assert plugin.DIMENSIONS_PARAM_SAFE <= set(plugin.KNOWN_DIMS)


def test_tool_schema_contract(plugin):
    schema = plugin.TOOL_SCHEMA
    assert schema["name"] == "telnyx_embeddings"
    props = schema["parameters"]["properties"]
    assert set(schema["parameters"]["required"]) == {"action"}
    assert set(props["action"]["enum"]) == {"embed", "rank", "models"}
    # tool descriptions must not reference other toolsets' tools by name
    assert "web_search" not in schema["description"]


def test_base_url_is_the_openai_compatible_surface(plugin):
    assert plugin.BASE_URL == "https://api.telnyx.com/v2/ai/openai"
    assert plugin.EMBEDDINGS_URL.endswith("/embeddings")
