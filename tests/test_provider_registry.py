"""Public protocol-family registration and CLI model selection."""
import asyncio
from contextlib import asynccontextmanager
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from omnigym import cli
from omnigym.providers import base, describe_config, provider_names, register_provider, resolve_provider
from omnigym.providers.mock import MockSocket
from omnigym.runtime import run_session


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(base, "_registry", base._registry.copy())


@pytest.mark.parametrize("provider", ["qwen", "gemini", "glm"])
def test_remote_model_is_required_for_both_cli_and_python(provider, tmp_path, capsys):
    with pytest.raises(ValueError, match="--model MODEL_ID"):
        describe_config(provider)
    with pytest.raises(ValueError, match="--model MODEL_ID"):
        asyncio.run(run_session(tmp_path / "compiled", tmp_path / "out", provider))
    for args in (["dry-run"], ["run", str(tmp_path / "compiled"), "--output", str(tmp_path / "out")]):
        assert cli.main([*args, "--provider", provider]) == 1
        assert "--model MODEL_ID" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("family", ["qwen", "gemini", "glm"])
def test_cli_passes_endpoint_and_model(family, capsys):
    url = "wss://custom.example.test/service"
    model = "region/real-time-candidate"
    assert cli.main(["dry-run", "--provider", family, "--model", model, "--endpoint", url]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["provider"] == family and preview["model"] == model
    assert urlsplit(preview["endpoint"]).hostname == "custom.example.test"
    assert preview["network_connections"] == 0 and preview["native_setup"]


def test_qwen_route_uses_explicit_model_and_endpoint():
    default = resolve_provider("qwen", "candidate").endpoint
    assert urlsplit(default).hostname == "dashscope-intl.aliyuncs.com"
    assert parse_qs(urlsplit(default).query) == {"model": ["candidate"]}
    raw = "ws://localhost:8000/path?signature=one%20two&model=obsolete&model=duplicate"
    model = "local/candidate+v"
    resolved = resolve_provider("qwen", model, raw)
    assert parse_qs(urlsplit(resolved.endpoint).query) == {"model": [model], "signature": ["one two"]}
    public = describe_config("qwen", model, endpoint=raw)["endpoint"]
    assert parse_qs(urlsplit(public).query) == {"model": [model], "signature": ["REDACTED"]}
    assert set(base.endpoint_secrets(resolved.endpoint)) == {"one two", "one%20two"}


def test_builtin_families_and_scripted_default(capsys):
    assert set(provider_names()) == {"qwen", "glm", "gemini", "mock"}
    assert cli.main(["dry-run", "--provider", "mock"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert (config["model"], config["endpoint"], config["credential_environment"]) == ("scripted", None, None)
    assert describe_config("mock", "scripted-comparison")["model"] == "scripted-comparison"


def test_registered_family_requests_no_credentials_for_preview(isolated_registry, capsys):
    @asynccontextmanager
    async def connect(context):
        yield MockSocket({"responses": []}, model=context.model)

    spec = register_provider("research", connect, default_endpoint="ws://localhost:9000/live",
                             credential_env="RESEARCH_TOKEN")
    assert resolve_provider("research", "experimental").spec is spec
    with pytest.raises(ValueError, match="already registered"):
        register_provider("research", connect)
    assert cli.main(["dry-run", "--provider", "research", "--model", "experimental"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["model"] == "experimental" and preview["endpoint"] == spec.default_endpoint
    assert preview["credential_environment"] == "RESEARCH_TOKEN" and preview["network_connections"] == 0


@pytest.mark.parametrize("url", ["https://host/live", "ws:///live", "wss://user:pw@host/live", "ws://host/#fragment"])
def test_invalid_endpoint_fails_during_configuration(url):
    with pytest.raises(ValueError, match="endpoint"):
        resolve_provider("glm", "deployment", url)


def test_cli_run_forwards_explicit_deployment(tmp_path, monkeypatch):
    from omnigym import runtime
    calls = []

    async def capture(artifact, output, family, **configuration):
        calls.append((artifact, output, family, configuration))
        return {"success": True}

    monkeypatch.setattr(runtime, "run_session", capture)
    artifact, output = tmp_path / "artifact", tmp_path / "session"
    endpoint = "wss://private.example.test/api"
    assert cli.main(["run", str(artifact), "--output", str(output), "--provider", "qwen",
                     "--model", "private/deployment", "--endpoint", endpoint]) == 0
    assert calls == [(artifact, output, "qwen", {
        "model": "private/deployment", "endpoint": endpoint})]
