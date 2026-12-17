"""Reference adapters, provider registration and offline wire-configuration previews."""
from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from functools import partial
from urllib.parse import unquote_plus, urlencode, urlsplit, urlunsplit
from pathlib import Path
import tempfile

from .base import (ConnectionContext, RealtimeProvider, RealtimeSocket, provider_names, public_endpoint,
                   register_provider, resolve_provider)
from .mock import MockSocket
from .gemini import ENDPOINT as GEMINI_ENDPOINT, GeminiConnect, GeminiSocket
from .glm import ENDPOINT as GLM_ENDPOINT, GlmConnect, GlmSocket
from .qwen import QwenConnect, QwenSocket

__all__ = [
    "ConnectionContext", "RealtimeProvider", "RealtimeSocket", "describe_config",
    "provider_names", "register_provider", "resolve_provider",
]


class _Preview:
    def __init__(self):
        self.messages = []
        self.index = 0

    def record(self, *args, **kwargs):
        self.index += 1
        return self.index

    def project(self, message, **kwargs):
        return message

    async def send(self, data):
        self.messages.append(json.loads(data))


async def _native_setup(provider, model):
    request = {"type":"session.update", "session":{"modalities":["text","audio"], "voice":"Tina",
               "turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,
                                 "silence_duration_ms":500}, "input_audio_transcription":{}}}
    capture = _Preview()
    if provider == "gemini":
        with tempfile.TemporaryDirectory() as directory:
            socket = GeminiSocket(capture, Path(directory), model, "offline-preview-token")
            try:
                await socket.send(json.dumps(request))
            finally:
                socket.close_logs()
    elif provider == "glm":
        await GlmSocket(capture, capture, model).send(json.dumps(request))
    else:
        await QwenSocket(capture, capture).send(json.dumps(request))
    return capture.messages[0]



QWEN_ENDPOINT = "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"


def _qwen_endpoint(override, model):
    url = QWEN_ENDPOINT if override is None else override
    parts = urlsplit(url)
    query = [item for item in parts.query.split("&")
             if item and unquote_plus(item.partition("=")[0]) != "model"]
    query.append(urlencode({"model": model}))
    return urlunsplit(parts._replace(query="&".join(query)))


def _native_connection(adapter, context):
    factory = adapter(context.output, context.model, context.api_key)
    factory.input_frame_references = context.frame_references
    options = dict(context.connection_options)
    if adapter is QwenConnect:
        options["additional_headers"] = {"Authorization": "Bearer " + context.api_key}
    return factory(context.endpoint, **options)


def _mock_connection(context):
    return nullcontext(MockSocket(context.mock_script, model=context.model))


register_provider("qwen", partial(_native_connection, QwenConnect), default_endpoint=QWEN_ENDPOINT,
                  credential_env="DASHSCOPE_API_KEY", engine_strategy="qwen",
                  prepare_endpoint=_qwen_endpoint, preview_setup=partial(_native_setup, "qwen"))
register_provider("gemini", partial(_native_connection, GeminiConnect), default_endpoint=GEMINI_ENDPOINT,
                  credential_env="GEMINI_API_KEY", engine_strategy="gemini",
                  preview_setup=partial(_native_setup, "gemini"))
register_provider("glm", partial(_native_connection, GlmConnect), default_endpoint=GLM_ENDPOINT,
                  credential_env="GLM_API_KEY", preview_setup=partial(_native_setup, "glm"))
register_provider("mock", _mock_connection, default_model="scripted", engine_strategy="mock")


def describe_config(provider, model=None, *, endpoint=None):
    """Resolve the requested model and preview native setup without opening a connection."""
    resolved = resolve_provider(provider, model, endpoint)
    spec = resolved.spec
    return {
        "provider": spec.name, "model": resolved.model, "endpoint": public_endpoint(resolved.endpoint),
        "credential_environment": spec.credential_env, "network_connections": 0,
        "minimum_source_frame_interval_ms": 1000 if spec.engine_strategy == "gemini" else None,
        "native_setup": asyncio.run(spec.preview_setup(resolved.model)) if spec.preview_setup else None,
    }
