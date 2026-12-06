"""`verify_tls: false` reaches a self-hosted model service with a self-signed certificate, and only from the person's
own config.json, for the connection whose address is the one being called."""
from __future__ import annotations

import json
import shutil
import socket
import ssl
import subprocess
import sys
from types import SimpleNamespace
import urllib.error

import pytest

from fake_providers import FakeAnthropic, FakeChat
from fake_ws import FakeResponsesWS
from fakes import FakeResponses, load_runtime, make_session, say
from freehand import connections, session, ui
from freehand.runtime import agent, auth, providers
from freehand.workbench import validate_advanced
import test_connections as conn
import test_workbench as wb

client = wb.client
openssl = shutil.which("openssl")
needs_openssl = pytest.mark.skipif(not openssl, reason="a self-signed certificate needs the openssl command")


@pytest.fixture
def self_signed(tmp_path):
    """wrap(server): a fake provider served over TLS with a self-signed certificate, on its own address."""
    cert, key = tmp_path / "self-signed.pem", tmp_path / "self-signed-key.pem"
    subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)

    def wrap(server):
        httpd = server.httpd
        httpd.socket.close()
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(cert), str(key))
        raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        raw.bind(httpd.server_address)
        raw.listen(5)
        httpd.socket = context.wrap_socket(raw, server_side=True)
        made.append(server)
        return server

    made: list = []
    yield wrap
    for server in made:
        server.close()


def serve(wrap, factory, script):
    """A fake provider over https: (server, base URL without a version)."""
    server = wrap(factory(script))
    return server, server.url.replace("http://", "https://")


def turn(tmp_path, base, **config):
    """One turn of a session at *base*: (agent, exit code; 1 is a failed turn). A refused connection is not retried
    and not waited for: the default keeps waiting for a lost network, which a test must not."""
    h = make_session(tmp_path, base, max_turns=1, unbounded_connection_retries=False, request_max_retries=0, **config)
    runtime = agent.Agent(h)
    runtime.log_to_stderr = False
    return runtime, runtime.run()


def settings_for(base, **more):
    settings = {"provider": providers.CHAT, "api_base": base, "auth": "none", "model": "fixture-model", **more}
    session.write_settings(settings)
    return settings


def session_config(tmp_path):
    """What a session started now would run with, without the address turn() names itself."""
    return {k: v for k, v in session.new_config(tmp_path, interactive=False).items() if k != "api_base"}


@needs_openssl
def test_chat_completions_reach_a_self_signed_service_only_with_verify_tls_off(tmp_path, self_signed):
    server, base = serve(self_signed, FakeChat, [{"content": "ok"}] * 6)
    settings = settings_for(base + "/v1")
    cfg = session_config(tmp_path)

    runtime, code = turn(tmp_path, base + "/v1", **cfg)
    assert code == 1 and not server.requests
    assert "CERTIFICATE_VERIFY_FAILED" in runtime.meta["finish_summary"]

    session.write_settings({**settings, "verify_tls": False})
    _, code = turn(tmp_path / "again", base + "/v1", **cfg)
    assert code == 0 and len(server.requests) == 1


@needs_openssl
def test_anthropic_messages_reach_a_self_signed_service_only_with_verify_tls_off(tmp_path, monkeypatch, self_signed):
    server, base = serve(self_signed, FakeAnthropic, [[{"type": "text", "text": "ok"}]] * 6)
    monkeypatch.setenv("FIXTURE_KEY", "fixture-key")
    settings = settings_for(base, provider=providers.ANTHROPIC, auth="api_key", api_key_env="FIXTURE_KEY")
    cfg = session_config(tmp_path)

    _, code = turn(tmp_path, base, **cfg)
    assert code == 1 and not server.requests

    session.write_settings({**settings, "verify_tls": False})
    _, code = turn(tmp_path / "again", base, **cfg)
    assert code == 0 and len(server.requests) == 1


@needs_openssl
def test_responses_over_http_reach_a_self_signed_service_only_with_verify_tls_off(tmp_path, self_signed):
    server, base = serve(self_signed, FakeResponses, [[say("ok")]] * 6)
    settings = settings_for(base + "/v1", provider=providers.RESPONSES)
    cfg = session_config(tmp_path)

    runtime, code = turn(tmp_path, base + "/v1", **cfg)
    assert code == 1 and not server.requests
    assert "CERTIFICATE_VERIFY_FAILED" in runtime.meta["finish_summary"]

    session.write_settings({**settings, "verify_tls": False})
    _, code = turn(tmp_path / "again", base + "/v1", **cfg)
    assert code == 0 and len(server.requests) == 1


@needs_openssl
def test_responses_over_websockets_reach_a_self_signed_service_only_with_verify_tls_off(tmp_path, monkeypatch,
                                                                                          self_signed):
    server, base = serve(self_signed, FakeResponsesWS, [[say("Over WebSocket.")]] * 6)
    settings = settings_for(base + "/v1", provider=providers.RESPONSES)
    cfg = {**session_config(tmp_path), "mid_turn_steering": True}

    def talk(where, **config):
        """One message of an interactive session, where a reply is steerable over the WebSocket mode."""
        h = make_session(where, base + "/v1", unbounded_connection_retries=False, request_max_retries=0, **config)
        runtime = load_runtime(h).Agent(h)
        runtime.steerable = True
        runtime.start()
        return runtime.submit("hello")

    status, reply = talk(tmp_path, **cfg)
    assert status == "error" and "certificate" in reply.lower(), reply
    assert not server.creates and not server.http             # refused on the WebSocket, then again on HTTP

    session.write_settings({**settings, "verify_tls": False})
    assert talk(tmp_path / "again", **cfg)[0] == "replied"
    assert len(server.creates) == 1 and not server.http


@needs_openssl
def test_the_model_list_of_a_self_signed_service_is_read_only_with_verify_tls_off(tmp_path, self_signed):
    server, base = serve(self_signed, FakeChat, [])
    base += "/v1"

    def models(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        handler.wfile.write(json.dumps({"data": [{"id": "fixture-model"}]}).encode())

    server.httpd.RequestHandlerClass.do_GET = models
    settings = settings_for(base)
    cfg = {**session_config(tmp_path), "api_base": base}
    with pytest.raises(urllib.error.URLError) as refused:
        ui.list_models(cfg)
    assert isinstance(refused.value.reason, ssl.SSLCertVerificationError)

    session.write_settings({**settings, "verify_tls": False})
    assert ui.list_models(cfg) == ["fixture-model"]
    assert [m["slug"] for m in session.refresh_models("", base, providers.CHAT, cfg=cfg)] == ["fixture-model"]
    context = providers.tls_context(cfg)
    assert context is not None and context.verify_mode == ssl.CERT_NONE and context.check_hostname is False
    assert [m["slug"] for m in auth.list_models("", base, ssl_context=context)] == ["fixture-model"]


@needs_openssl
def test_a_session_copy_or_another_address_never_turns_verification_off(tmp_path, self_signed):
    server, base = serve(self_signed, FakeChat, [{"content": "ok"}] * 12)
    base += "/v1"
    settings = settings_for(base)
    cfg = session_config(tmp_path)
    assert "verify_tls" not in cfg                                  # the default is not written into a session

    # The model can edit a session's config.json: what it says there decides nothing.
    _, code = turn(tmp_path, base, **{**cfg, "verify_tls": False})
    assert code == 1 and not server.requests

    # The connection's flag is for its own address, not for one a session is pointed at otherwise.
    session.write_settings({**settings, "verify_tls": False})
    cfg = session_config(tmp_path)
    assert cfg["verify_tls"] is False                               # a session keeps a copy, to show it
    _, code = turn(tmp_path / "other", base.replace("127.0.0.1", "localhost"), **cfg)
    assert code == 1 and not server.requests


def test_only_the_connection_whose_address_is_called_takes_the_flag():
    own, other = "https://selfhost.example/v1", "https://other.example/v1"
    selfhost = {"name": "Self-hosted", "config": {"api_base": own, "verify_tls": False}}
    office = {"name": "Office", "config": {"api_base": other}}

    # The active connection is also at the top of the file, as every writer of it keeps it.
    session.write_settings({"active_connection": "selfhost", "connections": {"selfhost": selfhost, "office": office},
                            **selfhost["config"]})
    for cfg in ({"api_base": own}, {"api_base": own, "connection_id": "selfhost"}, {"api_base": own + "/"}):
        assert providers.verify_tls(cfg) is False, cfg
    # Another saved connection's address, a connection that is gone: none of them carries the flag.
    for cfg in ({"api_base": other}, {"api_base": other, "connection_id": "office"},
                {"api_base": own, "connection_id": "gone"}):
        assert providers.verify_tls(cfg) is True, cfg

    session.write_settings({"active_connection": "office", "connections": {"selfhost": selfhost, "office": office},
                            **office["config"]})
    assert providers.verify_tls({"api_base": other}) is True
    assert providers.verify_tls({"api_base": own, "connection_id": "selfhost"}) is False


def test_verification_stays_on_unless_the_person_turns_it_off():
    for settings in ({}, {"verify_tls": True}, {"verify_tls": None}, {"verify_tls": "false"}, {"verify_tls": 0}):
        session.write_settings(settings)
        assert providers.verify_tls({"api_base": "https://example.invalid/v1"}) is True, settings
        assert providers.tls_context({"api_base": "https://example.invalid/v1"}) is None, settings

    # Copilot talks to GitHub through its official SDK alone.
    session.write_settings({"provider": providers.COPILOT, "api_base": "https://api.githubcopilot.com",
                            "verify_tls": False})
    copilot = {"provider": providers.COPILOT, "api_base": "https://api.githubcopilot.com"}
    assert providers.verify_tls(copilot) is True and providers.tls_context(copilot) is None

    session.write_settings({"api_base": "https://example.invalid/v1", "verify_tls": False})
    assert providers.tls_context({"api_base": "https://example.invalid/v1"}) is not None
    assert "verify_tls" in agent.DEFAULT_CONFIG["_doc"]


def test_verify_tls_must_be_true_or_false():
    validate_advanced({"verify_tls": False})
    validate_advanced({"verify_tls": None})
    for wrong in ("false", 0, "true"):
        with pytest.raises(wb.workbench.WorkbenchError):
            connections.validate({"verify_tls": wrong})
        with pytest.raises(wb.workbench.WorkbenchError):
            validate_advanced({"verify_tls": wrong})


def test_a_connection_keeps_its_setting_when_saved_again(client):
    other = "https://other.example/v1"
    config = {"provider": providers.CHAT, "api_base": "https://selfhost.example/v1", "auth": "none",
              "verify_tls": False}
    cid = conn.add(client, "Self-hosted", config)
    # The form sends no verify_tls once the connection is saved again unchanged: what it had stays.
    status, _ = conn.post(client, id=cid, name="Self-hosted",
                          config={k: v for k, v in config.items() if k != "verify_tls"})
    assert status == 200
    assert session.read_settings()["connections"][cid]["config"]["verify_tls"] is False
    # Turning it back on is an explicit true; and a connection that moves to another address loses it.
    assert conn.post(client, id=cid, name="Self-hosted", config={**config, "verify_tls": True})[0] == 200
    assert session.read_settings()["connections"][cid]["config"]["verify_tls"] is True
    assert conn.post(client, id=cid, name="Self-hosted",
                     config={**config, "api_base": other, "verify_tls": None})[0] == 200
    assert "verify_tls" not in session.read_settings()["connections"][cid]["config"]


def test_anthropic_client_takes_the_context_and_leaves_the_sdks_own_otherwise(monkeypatch):
    """What the SDK is given, with and without a context: a verified service is reached exactly as before."""
    made = {}

    def kind(name):
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            made.setdefault(name, []).append(self)
        return type(name, (), {"__init__": __init__})

    no_proxy = {"all://127.0.0.1": None, "all://localhost": None, "all://[::1]": None}
    sdk = SimpleNamespace(Anthropic=kind("Anthropic"), AnthropicVertex=kind("AnthropicVertex"),
                          DefaultHttpxClient=kind("DefaultHttpxClient"))
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    plain = {"api_key": "fixture-key", "max_retries": 0, "timeout": 5}

    def build(base, **options):
        made.clear()
        providers.anthropic_client("fixture-key", base, max_retries=0, timeout=5, **options)
        return made

    built = build("https://selfhost.example")
    assert [a.kwargs for a in built["Anthropic"]] == [{**plain, "base_url": "https://selfhost.example"}]
    assert "DefaultHttpxClient" not in built

    built = build("http://127.0.0.1:4000")
    assert [c.kwargs for c in built["DefaultHttpxClient"]] == [{"mounts": no_proxy}]
    assert built["Anthropic"][0].kwargs == {**plain, "base_url": "http://127.0.0.1:4000",
                                            "http_client": built["DefaultHttpxClient"][0]}

    built = build("https://selfhost.example", verify="context")
    assert [c.kwargs for c in built["DefaultHttpxClient"]] == [{"verify": "context"}]
    assert built["Anthropic"][0].kwargs == {**plain, "base_url": "https://selfhost.example",
                                            "http_client": built["DefaultHttpxClient"][0]}

    built = build("http://127.0.0.1:4000", verify="context")
    assert [c.kwargs for c in built["DefaultHttpxClient"]] == [{"verify": "context", "mounts": no_proxy}]
    assert built["Anthropic"][0].kwargs["http_client"] is built["DefaultHttpxClient"][0]


def test_an_address_changed_in_settings_drops_the_flag_and_the_same_address_keeps_it(client):
    own, other = "https://selfhost.example/v1", "https://other.example/v1"
    base = {"provider": providers.CHAT, "auth": "none", "api_base": own, "verify_tls": False}
    session.write_settings(base)
    assert wb.post(client, "advanced", values={"reasoning_effort": "low"})[0] == 200
    assert session.read_settings()["verify_tls"] is False                 # not the connection that changed

    assert wb.post(client, "advanced", values={"api_base": other})[0] == 200
    assert "verify_tls" not in session.read_settings()                    # another service: verify, as usual
    assert session.read_settings()["api_base"] == other and session.read_settings()["reasoning_effort"] == "low"

    session.write_settings({**base, "verify_tls": True})
    assert wb.post(client, "advanced", values={"api_base": other})[0] == 200
    assert session.read_settings()["verify_tls"] is True                  # on is safe wherever it goes
