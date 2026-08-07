"""Shared fixtures: load the plugin module from source, isolate HERMES_HOME."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def plugin():
    spec = importlib.util.spec_from_file_location(
        "hermes_embeddings_plugin",
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """Never let a test touch the real ~/.hermes."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
