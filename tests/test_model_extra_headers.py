"""Additional openai-chat headers: credentials like the API key, sent only to their own connection."""
from __future__ import annotations

from contextlib import contextmanager

import pytest

from fake_providers import FakeChat
from fakes import FakeResponses, make_session, say, send_json
from freehand import cli, session
from freehand.runtime import agent, auth
import test_connections as conn
import test_compaction as compaction
import test_workbench as wb

client = wb.client
KEY_ENV, HEADER_ENV = "EXAMPLE_API_KEY", "EXAMPLE_EXTRA_KEY"
KEY, EXTRA = "fixture-bearer", "fixture-extra"
BINDING = {"X-Extra-Key": HEADER_ENV}


@pytest.fixture
def services():
    running = []

    def start(server):
        running.append(server)
        return server

    yield start
    for server in running:
        server.close()


def configure(monkeypatch, base, *, headers=None, saved=None, value=EXTRA):
    """A chat connection with one extra header: *value* is its variable, *saved* its entry in auth.json."""
    monkeypatch.setenv(KEY_ENV, KEY)
    if value is None:
        monkeypatch.delenv(HEADER_ENV, raising=False)
    else:
        monkeypatch.setenv(HEADER_ENV, value)
    if saved is not None:
        auth.Store().save({"extra_headers": {HEADER_ENV: saved}})
    cfg = {"provider": "openai-chat", "api_base": base, "auth": "api_key", "api_key_env": KEY_ENV,
           "model": "fixture-model", "extra_headers": BINDING if headers is None else headers}
    session.write_settings(cfg)
    return cfg


def run(tmp_path, **overrides):
    cfg = session.new_config(tmp_path, interactive=False, overrides=overrides)
    base = cfg.pop("api_base")
    runtime = agent.Agent(make_session(tmp_path, base, **cfg))
    runtime.log_to_stderr = False
    return runtime, runtime.run()


@contextmanager
def models_route(monkeypatch, server, redirect=None):
    requests = []

    def get(handler):
        requests.append((handler.path, handler.headers.get("Authorization"), handler.headers.get("X-Extra-Key")))
        if redirect:
            send_json(handler, 302, {}, {"Location": redirect})
        else:
            send_json(handler, 200, {"data": [{"id": "fixture-model"}]})

    with monkeypatch.context() as patch:
        patch.setattr(server.httpd.RequestHandlerClass, "do_GET", get, raising=False)
        yield requests


@pytest.mark.parametrize("saved,variable,expected", [
    ("fixture-shadowed", EXTRA, EXTRA),                # the variable wins over a saved value
    (EXTRA, None, EXTRA), (EXTRA, "", EXTRA),          # an empty variable falls back, as with an API key
    ("prefix-${EXAMPLE_SECRET}", None, "prefix-" + EXTRA)])
def test_header_value_is_resolved_when_the_request_is_sent(tmp_path, monkeypatch, services, saved, variable, expected):
    server = services(FakeChat([{"content": "ok"}]))
    configure(monkeypatch, server.url + "/v1/", saved=saved, value=variable)
    monkeypatch.setenv("EXAMPLE_SECRET", EXTRA)
    runtime, rc = run(tmp_path, api_base=server.url + "/v1")
    assert rc == 0 and runtime.meta["finish_summary"] == "ok"
    assert server.headers[0]["authorization"] == f"Bearer {KEY}"
    assert server.headers[0]["x-extra-key"] == expected  # a trailing slash does not make it another address
    assert EXTRA not in session.settings_path().read_text() + (runtime.h / "config.json").read_text()
    kept = "".join(p.read_text(errors="replace") for p in runtime.h.rglob("*")
                   if p.is_file() and p.suffix in (".json", ".jsonl", ".log"))
    assert expected not in kept                         # nothing the session keeps holds the value


def test_a_task_container_without_a_home_directory_still_reaches_the_service(tmp_path, monkeypatch, services):
    server = services(FakeChat([{"content": "ok"}]))
    configure(monkeypatch, server.url + "/v1")
    session_cfg = session.new_config(tmp_path, interactive=False)
    runtime = agent.Agent(make_session(tmp_path, session_cfg.pop("api_base"), **session_cfg))

    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(auth, "home", no_home)
    runtime.log_to_stderr = False
    assert runtime.run() == 0 and "x-extra-key" not in server.headers[0]


def test_gateway_mode_does_not_send_extra_headers(tmp_path, monkeypatch, services):
    server = services(FakeChat([{"content": "ok"}]))
    cfg = configure(monkeypatch, server.url + "/v1")
    gateway = {"api_base": cfg["api_base"], "api_key_env": KEY_ENV}
    session.write_settings({**cfg, "gateway": gateway, "model": "gemini-fixture"})
    runtime, rc = run(tmp_path)
    assert rc == 0 and "x-extra-key" not in server.headers[0]


@pytest.mark.parametrize("change", ["provider", "origin", "path", "key", "none"])
def test_other_connections_do_not_inherit_the_headers(tmp_path, monkeypatch, services, change):
    primary = services(FakeChat([{"content": "ok"}]))
    base = primary.url + "/v1"
    cfg = configure(monkeypatch, base, headers={} if change == "none" else None)
    target, overrides = primary, {}
    if change == "provider":
        target = services(FakeResponses([[say("ok")]]))
        session.write_settings({**cfg, "api_base": target.url + "/v1"})
        overrides = {"provider": "openai-responses", "api_base": target.url + "/v1", "api_key_env": KEY_ENV}
    elif change == "origin":
        target = services(FakeChat([{"content": "ok"}]))
        overrides = {"api_base": target.url + "/v1"}
    elif change == "path":
        overrides = {"api_base": base + "/other"}
    elif change == "key":
        monkeypatch.setenv("OTHER_EXAMPLE_API_KEY", KEY)
        overrides = {"api_key_env": "OTHER_EXAMPLE_API_KEY"}
    elif change == "none":
        auth.Store().path.write_text("[]")             # without headers, auth.json is not consulted
    runtime, rc = run(tmp_path, **overrides)
    assert rc == 0 and runtime.meta["finish_summary"] == "ok"
    headers = {name.lower(): value for name, value in target.headers[0].items()}
    assert "x-extra-key" not in headers and headers["authorization"] == f"Bearer {KEY}"


def test_model_lists_get_the_headers_of_their_own_connection_only(client, monkeypatch, services, capsys):
    server = services(FakeChat([{"tool_calls": [("bash", {"command": "echo freehand-check"})]}, {"content": "ok"}]))
    cfg = configure(monkeypatch, server.url + "/v1", saved="${EXAMPLE_SECRET}", value=None)
    monkeypatch.setenv("EXAMPLE_SECRET", EXTRA)
    cid = conn.add(client, "Configured", cfg, default=True)
    inactive = conn.add(client, "Headers of its own", {**cfg, "model": "second"})
    other = conn.add(client, "Same address, no headers", {k: v for k, v in cfg.items() if k != "extra_headers"})
    with models_route(monkeypatch, server) as requests:
        status, reply = wb.post(client, "connection-models", id=cid)
        assert status == 200 and reply["models"] == ["fixture-model"]
        assert wb.post(client, "connection-models", id=inactive)[0] == 200   # not the active connection
        assert cli.main(["models"]) == 0
        assert cli.main(["check"]) == 0
        assert wb.post(client, "connection-models", id=other)[0] == 200
    signed = ("/v1/models", f"Bearer {KEY}", EXTRA)
    assert requests == [signed] * 4 + [("/v1/models", f"Bearer {KEY}", None)]
    assert len(server.headers) == 2 and all(h["x-extra-key"] == EXTRA for h in server.headers)
    shown = capsys.readouterr().out + repr(conn.state(client)) + repr(reply)
    assert EXTRA not in shown


def test_headers_are_not_sent_to_a_redirect_target(tmp_path, monkeypatch, services):
    origin, target = services(FakeChat([])), services(FakeChat([]))
    configure(monkeypatch, origin.url + "/v1")
    posts = []

    def post(handler):
        posts.append((handler.path, handler.headers.get("Authorization"), handler.headers.get("X-Extra-Key")))
        handler.rfile.read(int(handler.headers["Content-Length"]))
        send_json(handler, 307, {}, {"Location": target.url + "/v1/chat/completions"})

    monkeypatch.setattr(origin.httpd.RequestHandlerClass, "do_POST", post)
    with models_route(monkeypatch, target) as forwarded:
        with models_route(monkeypatch, origin, redirect=target.url + "/v1/models") as sent:
            assert cli.main(["models"]) == 0
            runtime, rc = run(tmp_path, stream_max_retries=0)
    assert rc != 0
    signed = ("/v1/models", f"Bearer {KEY}", EXTRA)
    assert sent == [signed] and posts == [("/v1/chat/completions", f"Bearer {KEY}", EXTRA)]
    assert forwarded and all(row[2] is None for row in forwarded)


@pytest.mark.parametrize("headers,value", [
    (BINDING, None), (BINDING, "bad\r\nvalue"), (BINDING, " padded "),
    ({"Authorization": HEADER_ENV}, EXTRA), ({"Content-Length": HEADER_ENV}, EXTRA),
    ({"Accept-Encoding": HEADER_ENV}, EXTRA),
    ({"X-Extra-Key\n": HEADER_ENV}, EXTRA),
    ({"X-Extra-Key": "not a credential name"}, EXTRA), (["X-Extra-Key"], EXTRA)])
def test_unusable_headers_stop_before_any_request(tmp_path, monkeypatch, services, capsys, headers, value):
    server = services(FakeChat([]))
    configure(monkeypatch, server.url + "/v1", headers=headers, value=value)
    runtime, rc = run(tmp_path)
    assert rc != 0 and "extra_headers" in runtime.meta["finish_summary"] and not server.requests
    assert cli.main(["models"]) == 1 and "extra_headers" in capsys.readouterr().err
    assert cli.main(["check"]) == 1 and "model list skipped (extra_headers" in capsys.readouterr().out
    assert not server.requests


def test_an_unusable_header_is_a_credentials_error_for_the_page(client, monkeypatch, services):
    server = services(FakeChat([]))
    cfg = configure(monkeypatch, server.url + "/v1", value=None)
    cid = conn.add(client, "Configured", cfg, default=True)
    session.set_trust(client.hub.cwd, True)
    sid = wb.create(client)
    status, reply = wb.post(client, "connection-models", id=cid)
    assert status == 502 and reply["code"] == "discovery_credentials" and "extra_headers" in reply["error"]
    for route in ("/api/models", f"/api/sessions/{sid}/models"):
        assert client.request(route) == (status, reply)
    assert not server.requests


def test_an_unusable_header_is_reported_instead_of_stopping_a_summary(tmp_path, monkeypatch):
    configure(monkeypatch, "http://127.0.0.1:1", value=None)
    runtime, _ = compaction.agent(tmp_path, provider="openai-chat", api_key_env=KEY_ENV)
    message = f"extra_headers: no usable value for X-Extra-Key (credential {HEADER_ENV})."
    assert runtime.run_turn(interactive=True) == ("error", message)


def test_saving_a_connection_keeps_its_headers_with_its_address(client, monkeypatch):
    cfg = configure(monkeypatch, "https://example.invalid/v1")
    cid = conn.add(client, "Configured", cfg, default=True)
    edited = {**cfg, "model": "another-model"}
    del edited["extra_headers"]                       # the page's form has no field for them
    assert conn.post(client, id=cid, name="Renamed", config=edited)[0] == 200
    row = next(i for i in conn.state(client)["items"] if i["id"] == cid)
    assert row["config"]["extra_headers"] == BINDING
    wrong = {**edited, "extra_headers": HEADER_ENV}    # not a mapping of header names
    assert conn.post(client, id=cid, name="Renamed", config=wrong)[0] == 400
    edited["api_base"] = "https://other.example/v1"
    assert conn.post(client, id=cid, name="Renamed", config=edited)[0] == 200
    row = next(i for i in conn.state(client)["items"] if i["id"] == cid)
    assert "extra_headers" not in row["config"]


def test_advanced_settings_keep_the_headers_only_with_their_address(client, monkeypatch):
    configure(monkeypatch, "https://example.invalid/v1")
    assert wb.post(client, "advanced", values={"model": "another-model"})[0] == 200
    assert session.load_settings()["extra_headers"] == BINDING
    assert wb.post(client, "advanced", values={"api_base": "https://other.example/v1"})[0] == 200
    assert "extra_headers" not in session.load_settings()
