"""Anthropic Messages through a proxy of one's own: a bearer token instead of x-api-key, and the connection's
extra headers, trusted as the other providers' are (tests/test_model_extra_headers.py)."""
from __future__ import annotations

import json

import pytest

from fake_providers import FakeAnthropic, text
from fakes import make_session, send_json
from freehand import cli, session
from freehand.runtime import agent, auth as auth_store, providers
import test_connections as conn
import test_workbench as wb

client = wb.client
TOKEN_ENV, HEADER_ENV = "EXAMPLE_PROXY_TOKEN", "EXAMPLE_PROXY_EXTRA"
TOKEN, EXTRA = "fixture-bearer-token", "fixture-proxy-extra"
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


def configure(monkeypatch, base, *, auth="bearer", headers=BINDING, saved=None, value=EXTRA):
    """An Anthropic connection with a bearer token and one extra header, as the person's own config.json sets
    it up."""
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    if value is None:
        monkeypatch.delenv(HEADER_ENV, raising=False)
    else:
        monkeypatch.setenv(HEADER_ENV, value)
    if saved is not None:
        auth_store.Store().save({"extra_headers": {HEADER_ENV: saved}})
    cfg = {"provider": "anthropic", "api_base": base, "auth": auth, "api_key_env": TOKEN_ENV,
           "model": "fixture-model", "extra_headers": headers}
    session.write_settings(cfg)
    return cfg


def run(tmp_path, **overrides):
    cfg = session.new_config(tmp_path, interactive=False, overrides=overrides)
    base = cfg.pop("api_base")
    h = make_session(tmp_path, base, **cfg)
    runtime = agent.Agent(h)
    runtime.log_to_stderr = False
    return runtime, runtime.run()


@pytest.mark.parametrize("auth", ["bearer", "api_key", "auto"])
def test_how_the_token_is_sent_follows_the_auth_setting(tmp_path, monkeypatch, services, auth):
    server = services(FakeAnthropic([[text("signed ok")]]))
    configure(monkeypatch, server.url, auth=auth, headers={})
    runtime, rc = run(tmp_path)
    assert rc == 0 and runtime.meta["finish_summary"] == "signed ok"
    headers = server.headers[0]
    if auth == "bearer":
        assert headers["authorization"] == f"Bearer {TOKEN}" and "x-api-key" not in headers
    else:
        assert headers["x-api-key"] == TOKEN and "authorization" not in headers


def test_extra_headers_go_to_anthropic_requests_of_their_own_connection(tmp_path, monkeypatch, services):
    server = services(FakeAnthropic([[text("headers ok")]]))
    configure(monkeypatch, server.url)
    runtime, rc = run(tmp_path)
    assert rc == 0 and runtime.meta["finish_summary"] == "headers ok"
    assert server.headers[0]["x-extra-key"] == EXTRA and server.headers[0]["authorization"] == f"Bearer {TOKEN}"
    assert EXTRA not in session.settings_path().read_text() + (runtime.h / "config.json").read_text()


@pytest.mark.parametrize("change", ["origin", "path", "key"])
def test_other_connections_do_not_inherit_the_headers(tmp_path, monkeypatch, services, change):
    primary = services(FakeAnthropic([[text("ok")]]))
    configure(monkeypatch, primary.url)
    target, overrides = primary, {}
    if change == "origin":
        target = services(FakeAnthropic([[text("ok")]]))
        overrides = {"api_base": target.url}
    elif change == "path":
        overrides = {"api_base": primary.url + "/other"}
    elif change == "key":
        monkeypatch.setenv("OTHER_PROXY_TOKEN", TOKEN)
        overrides = {"api_key_env": "OTHER_PROXY_TOKEN"}
    runtime, rc = run(tmp_path, **overrides)
    assert rc == 0 and runtime.meta["finish_summary"] == "ok"
    headers = target.headers[0]
    assert "x-extra-key" not in headers and headers["authorization"] == f"Bearer {TOKEN}"


def test_model_lists_get_the_headers_of_their_own_connection_only(client, monkeypatch, services):
    server = services(FakeAnthropic([]))
    cfg = configure(monkeypatch, server.url, saved="${EXAMPLE_SECRET}", value=None)
    monkeypatch.setenv("EXAMPLE_SECRET", EXTRA)
    cid = conn.add(client, "Configured", cfg, default=True)
    inactive = conn.add(client, "Headers of its own", {**cfg, "model": "second"})
    other = conn.add(client, "Same address, no headers", {k: v for k, v in cfg.items() if k != "extra_headers"})
    with monkeypatch.context() as patch:
        listed = []

        def get(handler):
            listed.append((handler.path, handler.headers.get("Authorization"), handler.headers.get("X-Extra-Key")))
            send_json(handler, 200, {"data": [{"id": "fixture-model", "display_name": "Fixture",
                                               "created_at": "2026-01-01T00:00:00Z", "type": "model"}]})

        patch.setattr(server.httpd.RequestHandlerClass, "do_GET", get, raising=False)
        assert wb.post(client, "connection-models", id=cid)[0] == 200
        assert wb.post(client, "connection-models", id=inactive)[0] == 200
        assert wb.post(client, "connection-models", id=other)[0] == 200
        assert cli.main(["models"]) == 0                            # the active connection, from the command line
    signed = ("/v1/models?limit=1000", f"Bearer {TOKEN}", EXTRA)
    assert listed == [signed, signed, ("/v1/models?limit=1000", f"Bearer {TOKEN}", None), signed]


def test_a_redirect_is_not_followed_with_the_token_and_headers(tmp_path, monkeypatch, services):
    origin, target = services(FakeAnthropic([])), services(FakeAnthropic([[text("elsewhere")]]))
    configure(monkeypatch, origin.url)
    posts = []
    monkeypatch.setattr(origin.httpd.RequestHandlerClass, "do_POST", lambda handler: (
        posts.append(handler.path), handler.rfile.read(int(handler.headers["Content-Length"])),
        send_json(handler, 307, {}, {"Location": target.url + "/v1/messages"})))
    runtime, rc = run(tmp_path, stream_max_retries=0)
    assert rc != 0 and posts
    assert not target.requests                           # the SDK's client follows redirects unless told not to


@pytest.mark.parametrize("auth,headers", [
    ("bearer", {"Authorization": HEADER_ENV}), ("bearer", {"X-Api-Key": HEADER_ENV}),
    ("api_key", {"Authorization": HEADER_ENV}), ("bearer", BINDING)])
def test_authorization_cannot_be_replaced_but_its_own_header_is_sent(tmp_path, monkeypatch, services, capsys,
                                                                      auth, headers):
    server = services(FakeAnthropic([[text("ok")]]))
    configure(monkeypatch, server.url, auth=auth, headers=headers)
    runtime, rc = run(tmp_path)
    if headers == BINDING:
        assert rc == 0 and server.headers[0]["x-extra-key"] == EXTRA
        return
    assert rc != 0 and "extra_headers" in runtime.meta["finish_summary"] and not server.requests


def test_without_a_token_the_run_says_which_variable_to_set(tmp_path, monkeypatch, services, capsys):
    server = services(FakeAnthropic([]))
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    session.write_settings({"provider": "anthropic", "api_base": server.url, "auth": "bearer", "api_key_env": TOKEN_ENV,
                            "model": "fixture-model"})
    cfg = session.new_config(tmp_path, interactive=False)
    assert TOKEN_ENV in session.credentials_problem(cfg) and "bearer token" in session.credentials_problem(cfg)
    assert cli.main(["check"]) == 1
    assert "bearer token" in capsys.readouterr().err


def test_bearer_is_refused_for_providers_that_send_an_api_key(client, monkeypatch):
    config = {"provider": "openai-chat", "api_base": "https://work.example/v1", "model": "custom", "auth": "bearer"}
    status, reply = conn.post(client, name="Not Anthropic", config=config)
    assert status == 400 and "Anthropic" in reply["error"]
    anthropic = {"provider": providers.ANTHROPIC, "api_base": "https://proxy.example", "model": "fixture-model",
                 "auth": "bearer"}
    status, reply = conn.post(client, name="Proxy", config=anthropic, key=TOKEN)
    assert status == 200, reply
    rows = {p["id"]: p for p in conn.state(client)["items"]}
    saved = rows[reply["id"]]
    assert saved["config"]["auth"] == "bearer" and saved["credential"]["source"] == "saved"
    assert TOKEN not in json.dumps(rows) and TOKEN not in session.settings_path().read_text()


def test_an_anthropic_connection_keeps_its_headers_only_with_its_address(client, monkeypatch):
    config = {"provider": providers.ANTHROPIC, "api_base": "https://proxy.example", "model": "fixture-model",
              "auth": "bearer", "api_key_env": TOKEN_ENV, "extra_headers": BINDING}
    cid = conn.add(client, "Proxy", config, key=TOKEN, default=True)
    edited = {k: v for k, v in config.items() if k != "extra_headers"}     # the page's form has no field for them
    assert conn.post(client, id=cid, name="Renamed", config=edited)[0] == 200
    row = next(i for i in conn.state(client)["items"] if i["id"] == cid)
    assert row["config"]["extra_headers"] == BINDING
    moved = {**edited, "api_base": "https://other.example"}
    assert conn.post(client, id=cid, name="Renamed", config=moved)[0] == 200
    row = next(i for i in conn.state(client)["items"] if i["id"] == cid)
    assert "extra_headers" not in row["config"]
