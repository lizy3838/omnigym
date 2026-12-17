"""Qwen Omni native WebSocket transport and media receipts."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from websockets.exceptions import ConnectionClosedOK

from .base import endpoint_secrets
from .glm import WireLog, SingleAttemptConnect

VERSION = "qwen-native-v1"
DOCUMENTATION = "https://help.aliyun.com/en/model-studio/qwen-omni-realtime"

def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _closed(socket):
    if socket is None:
        return False
    state = getattr(socket, "state", None)
    return getattr(state, "name", None) == "CLOSED" or getattr(socket, "closed", None) is True


class QwenWireLog(WireLog):
    def __init__(self, output, api_key, blob_root, input_frame_references, *, extra_secrets=()):
        super().__init__(output, api_key, blob_root, extra_secrets=extra_secrets)
        self.input_frame_references = input_frame_references

    def safe(self, value):
        if isinstance(value, dict):
            return {key: "[REDACTED]" if str(key).lower() in {
                "authorization", "api_key", "api-key", "apikey", "access_token",
                "token", "client_secret", "secret", "password", "credential",
            } else self.safe(item) for key, item in value.items()}
        return super().safe(value)

    def project(self, event, *, direction):
        if event.get("type") != "input_image_buffer.append":
            return super().project(event, direction=direction)
        result = deepcopy(event)
        reference = self.blob(result["image"], persist=False)
        blob = reference["$wire_blob"]
        original = self.input_frame_references.get(blob["sha256"])
        if original is None:
            raise ValueError("Image bytes have no compiled input frame reference")
        original = Path(original)
        if not original.is_absolute() or not original.is_file():
            raise ValueError("Input frame reference must be an existing absolute path")
        if original.stat().st_size != blob["bytes"]:
            raise ValueError("Input frame reference size differs from actual wire image")
        blob["path"] = str(original)
        blob["hash_observation"] = "actual_wire_bytes"
        blob["reference_source"] = "compiled_input_frame_references"
        result["image"] = reference
        return self.safe(result)


class QwenSocket:
    def __init__(self, socket, log):
        self.socket, self.log = socket, log

    def __getattr__(self, name):
        return getattr(self.socket, name)

    async def __aiter__(self):
        try:
            while True:
                yield await self.recv()
        except ConnectionClosedOK:
            return

    def map_event(self, event):
        mapped = deepcopy(event)
        if event.get("type") == "session.update":
            session = mapped["session"]
            if session.get("instructions") not in (None, ""):
                raise ValueError("Qwen adapter does not accept client system instructions")
            if session.get("input_audio_transcription") == {}:
                # The native protocol requires this ASR selector when input transcription is enabled.
                session["input_audio_transcription"] = {"model": "qwen3-asr-flash-realtime"}
            self.log.record("adapter.session_mapping", actual_qwen_session=session)
        if event.get("type") == "conversation.item.create":
            if (event.get("item") or {}).get("role") in {"system", "developer"}:
                raise ValueError("Qwen adapter does not accept client system instructions")
        return mapped

    async def send(self, message):
        event = json.loads(message)
        mapped = self.map_event(event)
        wire = message if mapped == event else json.dumps(mapped, ensure_ascii=False, separators=(",", ":"))
        if isinstance(message, bytes) and isinstance(wire, str):
            wire = wire.encode("utf-8")
        wire_bytes = wire.encode("utf-8") if isinstance(wire, str) else wire
        index = self.log.index
        self.log.record(
            "wire.send_started", provider="qwen", source_engine_type=event.get("type"),
            actual_event=self.log.project(mapped, direction="send"),
            wire_sha256=_sha(wire_bytes), wire_bytes=len(wire_bytes),
        )
        try:
            result = await self.socket.send(wire)
        except BaseException as exc:
            self.log.record("wire.send_failed", send_record_index=index,
                            exception_type=type(exc).__name__, error=str(exc))
            raise
        self.log.record("wire.send_completed", send_record_index=index,
                        server_receipt_confirmed=False)
        return result

    async def recv(self):
        try:
            raw = await self.socket.recv()
        except BaseException as exc:
            self.log.record("wire.receive_ended", exception_type=type(exc).__name__, error=str(exc))
            raise
        raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            self.log.record("wire.received_unparseable", wire_sha256=_sha(raw_bytes),
                            wire_bytes=len(raw_bytes), exception_type=type(exc).__name__)
            return raw
        self.log.record(
            "wire.received", provider="qwen", raw_event=self.log.project(event, direction="receive"),
            wire_sha256=_sha(raw_bytes), wire_bytes=len(raw_bytes),
            engine_event_source="provider_qwen_unmodified", synthetic_event=False,
        )
        return raw


class QwenConnect:
    """Explicit context entry only: one connector call, no retry or redirect."""
    def __init__(self, output: Path, model: str, api_key: str, *, blob_root=None, connector=None):
        if not isinstance(model, str) or not model.strip() or not isinstance(api_key, str) or not api_key:
            raise ValueError("Qwen requires a model ID and an API key")
        self.output, self.model, self.api_key = Path(output), model, api_key
        self.blob_root = Path(blob_root) if blob_root is not None else self.output / "media"
        self.connector = connector or SingleAttemptConnect
        self.input_frame_references = {}
        self.called = self.entered = False
        self.connector_entries = 0
        self.transport_closed = False
        self.connection = self.log = self.socket = self.raw_socket = None

    def evidence_summary(self):
        return {"version": VERSION, "provider": "qwen", "model": self.model,

                "connector_entries": self.connector_entries,
                "transport_closed": self.transport_closed, "automatic_retries": 0,
                "output": str(self.output.resolve()), "media_cas": str(self.blob_root.resolve()),
                "wire_event_records": self.log.index if self.log is not None else 0}

    def __call__(self, url, **kwargs):
        if self.called:
            raise RuntimeError("A Qwen attempt cannot create a second connection")
        self.called = True
        headers = kwargs.get("additional_headers")
        pairs = list(headers.raw_items()) if hasattr(headers, "raw_items") else (
            list(headers.items()) if hasattr(headers, "items") else list(headers or []))
        authorization = [value for name, value in pairs if name.lower() == "authorization"]
        if authorization != ["Bearer " + self.api_key]:
            raise ValueError("Qwen requires the original authorized Bearer header exactly once")
        if kwargs.get("proxy") is not None:
            raise ValueError("Qwen adapter does not support proxy routing")
        self.url, self.kwargs = url, dict(kwargs)
        self.kwargs.setdefault("proxy", None)
        self.kwargs.setdefault("close_timeout", 3)
        self.kwargs.setdefault("max_size", 16 * 1024 * 1024)
        return self

    async def __aenter__(self):
        if self.entered or not self.called:
            raise RuntimeError("A Qwen connection context may only be entered once")
        self.entered = True
        if not hasattr(self, "kwargs"):
            raise RuntimeError("Qwen connection configuration did not pass validation")
        self.log = QwenWireLog(self.output, self.api_key, self.blob_root, self.input_frame_references,
                               extra_secrets=endpoint_secrets(self.url))
        self.log.record(
            "adapter.started", version=VERSION, model=self.model,
             input_sample_rate=16000, output_sample_rate=24000,
            automatic_retries=0, redirects=False,
            media_policy="Actual PCM shared CAS; images reference compiled frame paths by wire hash",
            event_policy="Native Qwen events and identifiers",
            frame_cadence_policy="Compiled source frame cadence preserved; no frame resampling in transport",
            durability="Flush per event; journal fsync at context exit",
        )
        try:
            self.connector_entries += 1
            self.connection = self.connector(self.url, **self.kwargs)
            self.raw_socket = await self.connection.__aenter__()
            self.socket = QwenSocket(self.raw_socket, self.log)
            self.log.record("connection.opened", connector_entries=self.connector_entries)
            return self.socket
        except BaseException as exc:
            self.transport_closed = _closed(self.raw_socket or getattr(self.connection, "connection", None))
            self.log.record("connection.open_failed", exception_type=type(exc).__name__, error=str(exc),
                            transport_closed=self.transport_closed)
            self.log.close()
            raise

    async def __aexit__(self, exc_type, exc, tb):
        close_error = None
        try:
            return await self.connection.__aexit__(exc_type, exc, tb)
        except BaseException as error:
            close_error = error
            raise
        finally:
            self.transport_closed = _closed(self.raw_socket)
            self.log.record(
                "connection.context_exited", exception_type=exc_type.__name__ if exc_type else None,
                close_exception_type=type(close_error).__name__ if close_error else None,
                close_error=str(close_error) if close_error else None,
                synthetic_server_ack=False, transport_closed=self.transport_closed,
            )
            self.log.close()
