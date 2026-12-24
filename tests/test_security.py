"""Output confinement, redirect refusal and profile-scoped key reads."""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.fixture()
def embed(plugin, monkeypatch):
    calls = []

    def fake_request(url, payload=None):
        calls.append(payload)
        return {"data": [{"index": i, "embedding": [1.0]} for i in range(len(payload["input"]))]}

    monkeypatch.setattr(plugin, "_request", fake_request)

    def run(output_file=None):
        args = {"action": "embed", "texts": ["x"]}
        if output_file is not None:
            args["output_file"] = output_file
        return json.loads(plugin.handle_tool(args))

    run.calls = calls
    return run


@pytest.mark.parametrize("name", ["../escape.jsonl", "a/../../escape.jsonl", "~/escape.jsonl", "."])
def test_output_outside_the_data_folder_is_refused(embed, name):
    result = embed(name)
    assert result["success"] is False
    assert embed.calls == []  # refused before any API spend


def test_absolute_output_is_refused(embed, tmp_path):
    target = tmp_path / "authorized_keys"
    assert embed(str(target))["success"] is False
    assert not target.exists()


def test_symlink_out_of_the_folder_is_refused(plugin, embed, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    plugin._output_dir().mkdir(parents=True)
    (plugin._output_dir() / "link").symlink_to(outside)
    (plugin._output_dir() / "file-link").symlink_to(outside / "new.jsonl")
    for name in ("link/x.jsonl", "file-link"):
        assert embed(name)["success"] is False
    assert list(outside.iterdir()) == []


def test_existing_file_is_never_overwritten(plugin, embed):
    assert embed("keep.jsonl")["success"] is True
    path = plugin._output_dir() / "keep.jsonl"
    before = path.read_text()
    assert embed("keep.jsonl")["success"] is False
    assert path.read_text() == before


def test_default_names_do_not_collide(plugin, embed):
    first, second = embed()["output_file"], embed()["output_file"]
    assert first != second
    assert Path(first).parent == plugin._output_dir().resolve()


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_are_refused_and_key_stays_put(plugin, monkeypatch, status):
    monkeypatch.setenv("TELNYX_API_KEY", "KEYsecret")
    seen = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    target = _serve(Target)

    class Redirect(Target):
        def do_GET(self):
            self.send_response(status)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/")
            self.end_headers()

    first = _serve(Redirect)
    try:
        with pytest.raises(RuntimeError, match=str(status)):
            plugin._request(f"http://127.0.0.1:{first.server_port}/")
    finally:
        first.shutdown()
        target.shutdown()
    assert seen == []


def test_key_comes_from_the_profile_secret_scope(plugin, monkeypatch):
    monkeypatch.setenv("TELNYX_API_KEY", "KEY_process")
    scope = types.ModuleType("agent.secret_scope")
    scope.get_secret = lambda name, default=None: "KEY_profile"
    monkeypatch.setitem(sys.modules, "agent", types.ModuleType("agent"))
    monkeypatch.setitem(sys.modules, "agent.secret_scope", scope)
    assert plugin._api_key() == "KEY_profile"


def test_hermes_home_follows_the_active_profile(plugin, monkeypatch, tmp_path):
    constants = types.ModuleType("hermes_constants")
    constants.get_hermes_home = lambda: tmp_path / "profile"
    monkeypatch.setitem(sys.modules, "hermes_constants", constants)
    assert plugin._hermes_home() == tmp_path / "profile"
