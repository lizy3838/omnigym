"""GLM Realtime WebSocket adapter for OmniGym."""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedOK

from .base import endpoint_secrets, public_endpoint


ENDPOINT = "wss://open.bigmodel.cn/api/paas/v4/realtime"
VERSION = "glm-native-v1"



class SingleAttemptConnect(connect):
    def process_redirect(self, error):
        return error


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize_response_identity(event):
    """GLM reuses a conversation item ID across input and assistant roles."""
    mapped = deepcopy(event)
    body = mapped.get("response") if isinstance(mapped.get("response"), dict) else {}
    response_id = mapped.get("response_id") or body.get("id")
    if not str(mapped.get("type", "")).startswith("response.") or not response_id:
        return mapped
    def output_id(value):
        return "glm-output:" + str(response_id) + ":" + str(value)
    if mapped.get("item_id"):
        mapped["item_id"] = output_id(mapped["item_id"])
    item = mapped.get("item")
    if isinstance(item, dict) and item.get("id") and item.get("role") != "user":
        item["id"] = output_id(item["id"])
    for item in body.get("output", []) or []:
        if isinstance(item, dict) and item.get("id") and item.get("role") != "user":
            item["id"] = output_id(item["id"])
    return mapped


class WireLog:
    def __init__(self, output, api_key, blob_root, *, extra_secrets=()):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.stream = (self.output / "wire-events.jsonl").open("x", encoding="utf-8")
        self._api_key = api_key
        self._endpoint_secrets = extra_secrets
        self.blob_root = Path(blob_root)
        self.started = time.perf_counter()
        self.index = 0

    def safe(self, value):
        if isinstance(value, str):
            return value.replace(self._api_key, "[REDACTED]") if self._api_key else value
        if isinstance(value, list):
            return [self.safe(item) for item in value]
        if isinstance(value, dict):
            return {key: "[REDACTED]" if key.lower() in {
                "authorization", "api_key", "apikey", "access_token", "token"
            } else self.safe(item) for key, item in value.items()}
        return value

    def blob(self, encoded, *, persist):
        data = base64.b64decode(encoded, validate=True)
        digest = _sha(data)
        result = {"sha256": digest, "bytes": len(data), "encoding": "base64",
                  "storage": "shared_cas" if persist else "external_frozen_compiled_media"}
        if persist:
            path = self.blob_root / digest[:2] / digest
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                temporary = path.with_name(digest + "." + uuid4().hex + ".tmp")
                try:
                    with temporary.open("xb") as stream:
                        stream.write(data)
                    try:
                        os.link(temporary, path)
                    except FileExistsError:
                        pass
                finally:
                    temporary.unlink(missing_ok=True)
            if path.stat().st_size != len(data) or _sha(path.read_bytes()) != digest:
                raise ValueError("Shared wire CAS content mismatch: " + digest)
            result["path"] = str(path.resolve())
        return {"$wire_blob": result}

    def safe_error(self, message):
        for value in self._endpoint_secrets:
            message = message.replace(value, "[REDACTED]")
        return self.safe(message)

    def project(self, event, *, direction):
        result = deepcopy(event)
        error = result.get("error")
        if result.get("type") == "error" and isinstance(error, dict) and isinstance(error.get("message"), str):
            error["message"] = self.safe_error(error["message"])
        kind = result.get("type")
        if kind == "input_audio_buffer.append" and isinstance(result.get("audio"), str):
            result["audio"] = self.blob(result["audio"], persist=True)
        if kind == "input_audio_buffer.append_video_frame" and isinstance(result.get("video_frame"), str):
            result["video_frame"] = self.blob(result["video_frame"], persist=False)
        if kind == "response.audio.delta" and isinstance(result.get("delta"), str):
            result["delta"] = self.blob(result["delta"], persist=True)
        return self.safe(result)

    def record(self, kind, **fields):
        for key in ("error", "close_error"):
            if isinstance(fields.get(key), str):
                fields[key] = self.safe_error(fields[key])
        row = {"index": self.index, "kind": kind, "wall_time_ns": time.time_ns(),
               "elapsed_ms": (time.perf_counter() - self.started) * 1000, **fields}
        self.stream.write(json.dumps(self.safe(row), ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()
        self.index += 1

    def close(self):
        if not self.stream.closed:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()


class GlmSocket:
    def __init__(self, socket, log, model):
        self.socket, self.log, self.model = socket, log, model
        self.finish_sent = False
        self.session_sent = False

    def __getattr__(self, name):
        return getattr(self.socket, name)

    def map_event(self, event):
        event = deepcopy(event)
        kind = event.get("type")
        if kind == "session.update":
            if self.session_sent:
                raise ValueError("GLM session configuration can only be sent once")
            session = event.get("session", {})
            if session.get("instructions") not in (None, ""):
                raise ValueError("GLM adapter does not accept client system instructions")
            detection = session.get("turn_detection") or {}
            if detection.get("type") != "server_vad":
                raise ValueError("GLM adapter requires native server_vad")
            if "temperature" in session and not 0 <= session["temperature"] <= 1:
                raise ValueError("GLM temperature must be in [0, 1]")
            mapped = {
                "model": self.model, "modalities": ["text", "audio"], "voice": "tongtong",
                "input_audio_format": "pcm16", "output_audio_format": "pcm",
                "turn_detection": {"type": "server_vad", "create_response": True,
                                   "interrupt_response": True},
                "tools": [],
                "beta_fields": {"chat_mode": "video_passive", "tts_source": "e2e",
                                "auto_search": False, "greeting_config": {"enable": False}},
            }
            if "temperature" in session:
                mapped["temperature"] = session["temperature"]
            omissions = {key: value for key, value in session.items() if key not in {
                "modalities", "voice", "instructions", "turn_detection", "temperature"}}
            self.log.record("adapter.session_mapping", requested_engine_session=session,
                actual_glm_session=mapped, omitted_engine_fields=omissions,
                omitted_vad_fields={key: value for key, value in detection.items() if key != "type"},
                voice_mapping={"engine": session.get("voice"), "glm": "tongtong"},
                system_policy="No client instructions sent; provider defaults may still apply",
                input_transcription_policy="Native provider events only; no Qwen ASR model requested",
                vad_policy="Provider native server_vad; no client commit or response.create",
                effective_settings_policy="Only raw provider reports establish acceptance")
            event["session"] = mapped
            self.session_sent = True
        elif kind == "input_image_buffer.append":
            event["type"] = "input_audio_buffer.append_video_frame"
            event["video_frame"] = event.pop("image")
            data = base64.b64decode(event["video_frame"], validate=True)
            if not data.startswith(b"\xff\xd8"):
                raise ValueError("GLM video input must be JPEG bytes")
        elif kind == "input_audio_buffer.append":
            data = base64.b64decode(event["audio"], validate=True)
            if not data or len(data) % 2:
                raise ValueError("GLM input must contain whole PCM16 samples")
        elif kind in {"input_audio_buffer.commit", "response.create"}:
            raise ValueError("GLM server_vad mode does not support manual response triggering")
        elif kind != "response.cancel":
            raise ValueError("Unsupported GLM event: " + str(kind))
        event.setdefault("event_id", uuid4().hex)
        event["client_timestamp"] = time.time_ns() // 1_000_000
        return event

    async def send(self, message):
        event = json.loads(message)
        if event.get("type") == "session.finish":
            self.log.record("adapter.local_finish", source_event="session.finish",
                            provider_event_sent=False, synthetic_server_ack=False)
            self.finish_sent = True
            await self.socket.close(code=1000, reason="timeline complete")
            return
        if self.finish_sent:
            raise ValueError("Cannot send media after local GLM finish")
        mapped = self.map_event(event)
        wire = json.dumps(mapped, ensure_ascii=False, separators=(",", ":"))
        wire_bytes = wire.encode("utf-8")
        index = self.log.index
        self.log.record("wire.send_started", provider="glm", source_engine_type=event.get("type"),
                        actual_event=self.log.project(mapped, direction="send"),
                        wire_sha256=_sha(wire_bytes), wire_bytes=len(wire_bytes))
        try:
            result = await self.socket.send(wire)
        except BaseException as exc:
            self.log.record("wire.send_failed", send_record_index=index,
                            exception_type=type(exc).__name__, error=str(exc))
            raise
        self.log.record("wire.send_completed", send_record_index=index,
                        server_receipt_confirmed=False)
        return result

    async def __aiter__(self):
        while True:
            try:
                yield await self.recv()
            except ConnectionClosedOK:
                return

    async def recv(self):
        try:
            raw = await self.socket.recv()
        except BaseException as exc:
            self.log.record("wire.receive_ended", exception_type=type(exc).__name__, error=str(exc))
            raise
        raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
        event = json.loads(raw)
        self.log.record("wire.received", provider="glm", raw_event=self.log.project(event, direction="receive"),
                        wire_sha256=_sha(raw_bytes), wire_bytes=len(raw_bytes),
                        engine_event_source="provider_glm_unmodified", synthetic_event=False)
        if event.get("type") in {"session.created", "session.updated"}:
            session = event.get("session") or {}
            if "output_audio_format" in session and session["output_audio_format"] != "pcm":
                raise ValueError("GLM reported unsupported output format: " + str(session["output_audio_format"]))
        normalized = normalize_response_identity(event)
        if normalized != event:
            self.log.record("adapter.response_identity_namespace", provider="glm",
                            raw_provider_event_index=self.log.index - 1,
                            normalized_event=self.log.project(normalized, direction="receive"),
                            semantics="Provider reuses item IDs across roles; assistant IDs are local response-scoped aliases. Payload, response identity and timing unchanged.")
            return json.dumps(normalized, ensure_ascii=False)
        return raw


class GlmConnect:
    """One factory reserves exactly one connector entry, with no retry iterator."""
    def __init__(self, output: Path, model: str, api_key: str, *, blob_root=None, connector=None):
        if not model or not api_key:
            raise ValueError("GLM model and API key must be nonempty")
        self.output, self.model, self.api_key = Path(output), model, api_key
        self.blob_root = Path(blob_root) if blob_root is not None else self.output / "media"
        self.connector = connector or SingleAttemptConnect
        self.endpoint = ENDPOINT
        self.called = self.entered = False
        self.connector_entries = 0
        self.transport_closed = False
        self.connection = self.log = self.socket = None

    def evidence_summary(self):
        return {"version": VERSION, "provider": "glm", "model": self.model,
                "endpoint": public_endpoint(self.endpoint), "connector_entries": self.connector_entries,
                "transport_closed": self.transport_closed, "automatic_retries": 0,
                "output": str(self.output.resolve()), "media_cas": str(self.blob_root.resolve()),
                "wire_event_records": self.log.index if self.log is not None else 0}

    def __call__(self, url=ENDPOINT, **kwargs):
        if self.called:
            raise RuntimeError("A GLM attempt cannot create a second connection")
        self.called = True
        self.endpoint = url
        self.kwargs = dict(kwargs)
        self.kwargs["additional_headers"] = {"Authorization": "Bearer " + self.api_key}
        self.kwargs["proxy"] = None
        self.kwargs.setdefault("close_timeout", 3)
        self.kwargs.setdefault("max_size", 16 * 1024 * 1024)
        return self

    async def __aenter__(self):
        if self.entered or not self.called:
            raise RuntimeError("A GLM connection context may only be entered once")
        self.entered = True
        self.log = WireLog(self.output, self.api_key, self.blob_root,
                           extra_secrets=endpoint_secrets(self.endpoint))
        self.log.record("adapter.started", version=VERSION, endpoint=public_endpoint(self.endpoint), model=self.model,
                        input_sample_rate=16000, output_sample_rate=24000,
                        automatic_retries=0, redirects=False, connection_entries=1,
                        media_policy="Actual PCM shared CAS; image bytes referenced by content hash",
                        event_policy="Original provider event objects; media detached by reversible base64 blob references",
                        durability="Flush per event; journal fsync at context exit")
        try:
            self.connection = self.connector(self.endpoint, **self.kwargs)
            self.connector_entries += 1
            raw = await self.connection.__aenter__()
            self.socket = GlmSocket(raw, self.log, self.model)
            self.log.record("connection.opened")
            return self.socket
        except BaseException as exc:
            self.transport_closed = True
            self.log.record("connection.open_failed", exception_type=type(exc).__name__, error=str(exc))
            self.log.close()
            raise

    async def __aexit__(self, exc_type, exc, tb):
        try:
            result = await self.connection.__aexit__(exc_type, exc, tb)
            self.transport_closed = True
            return result
        finally:
            self.log.record("connection.context_exited", exception_type=exc_type.__name__ if exc_type else None,
                            synthetic_server_ack=False, transport_closed=self.transport_closed)
            self.log.close()
