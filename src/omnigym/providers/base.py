"""Contracts for adapting a realtime service to OmniGym's JSON event stream."""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncContextManager, Literal, Protocol
from urllib.parse import parse_qsl, unquote_plus, urlencode, urlsplit, urlunsplit


class RealtimeSocket(Protocol):
    """Send normalized JSON events and receive normalized JSON events in wire order."""

    async def send(self, message: str) -> None: ...
    async def recv(self) -> str: ...
    def __aiter__(self) -> AsyncIterator[str]: ...


@dataclass(frozen=True)
class ConnectionContext:
    """Resolved deployment, credentials, evidence directory and WebSocket options for one run."""

    model: str
    endpoint: str | None = field(repr=False)
    api_key: str | None = field(repr=False)
    output: Path
    frame_references: dict[str, str]
    mock_script: dict | str | Path | None
    connection_options: dict[str, Any] = field(repr=False)


Connect = Callable[[ConnectionContext], AsyncContextManager[RealtimeSocket]]
EngineStrategy = Literal["default", "qwen", "gemini", "mock"]
PreviewSetup = Callable[[str], Awaitable[dict]]
PrepareEndpoint = Callable[[str | None, str], str]


@dataclass(frozen=True)
class RealtimeProvider:
    name: str
    connect: Connect
    default_endpoint: str | None
    credential_env: str | None
    engine_strategy: EngineStrategy
    default_model: str | None
    prepare_endpoint: PrepareEndpoint | None
    preview_setup: PreviewSetup | None


@dataclass(frozen=True)
class ResolvedProvider:
    spec: RealtimeProvider
    model: str
    endpoint: str | None = field(repr=False)


def _check_endpoint(url: str) -> None:
    parts = urlsplit(url)
    if (parts.scheme not in {"ws", "wss"} or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.fragment or any(c.isspace() for c in url)):
        raise ValueError("Expected an absolute ws:// or wss:// endpoint without user info or a fragment")
    # Accessing port checks that its number is valid.
    _ = parts.port


def endpoint_secrets(url: str | None) -> tuple[str, ...]:
    """Query values to remove from connector error messages and evidence logs."""
    if not url:
        return ()
    values = set()
    for item in urlsplit(url).query.split("&"):
        key, _, raw = item.partition("=")
        if raw and unquote_plus(key) != "model":
            values.update((raw, unquote_plus(raw)))
    return tuple(sorted(values, key=len, reverse=True))


def public_endpoint(url: str | None) -> str | None:
    """Display the route while keeping deployment-specific query credentials private."""
    if url is None:
        return None
    parts = urlsplit(url)
    query = [(key, value if key == "model" else "REDACTED")
             for key, value in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit(parts._replace(query=urlencode(query)))


_registry: dict[str, RealtimeProvider] = {}


def register_provider(name: str, connect: Connect, *, default_endpoint: str | None = None,
                      credential_env: str | None = None, engine_strategy: EngineStrategy = "default",
                      default_model: str | None = None, prepare_endpoint: PrepareEndpoint | None = None,
                      preview_setup: PreviewSetup | None = None) -> RealtimeProvider:
    """Register a family in this process before invoking the CLI or run_session.

    connect(context) returns an async context manager yielding a RealtimeSocket.
    The default engine consumes normalized events. The Gemini strategy selects
    frames at most once a second, Qwen handles empty turn markers, and scripted
    peers implement on_utterance_delivered(id) to advance the local script.
    """
    if not name or not name.strip() or name.strip() != name or name in _registry:
        raise ValueError(f"Invalid or already registered provider name: {name!r}")
    if not callable(connect) or engine_strategy not in {"default", "qwen", "gemini", "mock"}:
        raise ValueError("Expected a connector and a supported runtime engine strategy")
    if default_endpoint is not None:
        _check_endpoint(default_endpoint)
    spec = RealtimeProvider(name, connect, default_endpoint, credential_env, engine_strategy,
                            default_model, prepare_endpoint, preview_setup)
    _registry[name] = spec
    return spec


def provider_names() -> tuple[str, ...]:
    return tuple(_registry)


def resolve_provider(name: str, model: str | None = None, endpoint: str | None = None) -> ResolvedProvider:
    try:
        spec = _registry[name]
    except KeyError:
        raise ValueError(f"Unknown provider {name!r}. Choose from {', '.join(provider_names())}.") from None
    model = spec.default_model if model is None else model
    if not isinstance(model, str) or not model or any(c.isspace() for c in model):
        raise ValueError(f"Provider {name!r} requires --model MODEL_ID (Python: model=...)")
    if endpoint is not None:
        _check_endpoint(endpoint)
        if spec.name == "mock":
            raise ValueError("The local mock provider does not open a WebSocket endpoint")
    url = spec.prepare_endpoint(endpoint, model) if spec.prepare_endpoint else (
        endpoint if endpoint is not None else spec.default_endpoint)
    if url is not None:
        _check_endpoint(url)
    return ResolvedProvider(spec, model, url)
