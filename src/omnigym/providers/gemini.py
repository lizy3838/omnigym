"""Gemini Live WebSocket adapter for OmniGym.

Normalized lifecycle identities are adapter observations rather than native
provider response IDs. Input media is forwarded without resampling.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import uuid

from websockets.exceptions import ConnectionClosedOK
import websockets

from .base import endpoint_secrets, public_endpoint


VERSION = "gemini-native-v1"
ENDPOINT = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)


class GeminiTransportError(RuntimeError):
    """Sanitized transport error retaining safe status and close-code evidence."""


class _SingleConnect(websockets.connect):
    def process_redirect(self, error):
        return error


class GeminiConnect:
    def __init__(self, output: Path, model: str, api_key: str):
        if not isinstance(model, str) or not model or not api_key:
            raise ValueError("Gemini model and API key are required")
        self.output = Path(output)
        self.model = model
        self._api_key = api_key
        self._entered = False
        self._connect = _SingleConnect
        self.connector_entries = 0
        self.transport_closed = True
        self.input_frame_references = {}
        self.cas_directory = self.output / "media"

    def __call__(self, url=ENDPOINT, **kwargs):
        if self._entered:
            raise RuntimeError("A Gemini connector permits exactly one attempt")
        self._entered = True
        # Gemini uses its native API-key header for the selected endpoint.
        allowed = {name: kwargs[name] for name in (
            "ssl", "open_timeout", "ping_interval", "ping_timeout", "max_size"
        ) if name in kwargs and kwargs[name] is not None}
        return _Context(self, url, allowed)


class _Context:
    def __init__(self, factory, endpoint, kwargs):
        self.factory, self.endpoint, self.kwargs = factory, endpoint, kwargs
        self.context = None
        self.socket = GeminiSocket(None, factory.output, factory.model, factory._api_key,
                                   extra_secrets=endpoint_secrets(endpoint))
        self.socket.input_frame_references = dict(factory.input_frame_references)
        self.socket.cas_directory = factory.cas_directory

    async def __aenter__(self):
        self.socket.record("connect_requested", endpoint=public_endpoint(self.endpoint))
        try:
            self.factory.connector_entries += 1
            self.factory.transport_closed = False
            self.context = self.factory._connect(
                self.endpoint,
                additional_headers={"x-goog-api-key": self.factory._api_key},
                proxy=None,
                **self.kwargs,
            )
            raw = await self.context.__aenter__()
        except asyncio.CancelledError:
            self.factory.transport_closed = True
            self.socket.record("connect_cancelled")
            self.socket.close_logs()
            raise
        except Exception as exc:
            self.factory.transport_closed = True
            error = self.socket.failure(exc, "connect")
            self.socket.close_logs()
            raise error from None
        self.socket.raw = raw
        source = self.socket.record("connected", endpoint=public_endpoint(self.endpoint))
        self.socket.emit("session.created", source, synthetic=True,
                         source_event="local_websocket_connected",
                         session={"id": "gemini-adapter-session"})
        return self.socket

    async def __aexit__(self, exc_type, exc, traceback):
        try:
            return await self.context.__aexit__(exc_type, exc, traceback)
        except asyncio.CancelledError:
            self.socket.record("close_cancelled")
            raise
        except Exception as error:
            raise self.socket.failure(error, "close") from None
        finally:
            self.factory.transport_closed = self.socket.closed
            self.socket.record("connection_context_exited")
            self.socket.close_logs()


class GeminiSocket:
    def __init__(self, raw, output, model, api_key, *, extra_secrets=()):
        self.raw = raw
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._api_key = api_key
        self._endpoint_secrets = extra_secrets
        self.started = time.perf_counter()
        self.sequence = 0
        self.pending = deque()
        self.response_number = 0
        self.input_number = 0
        self.response_id = None
        self.response_text = ""
        self.interrupted_awaiting_turn_complete = False
        self.setup_sent = self.setup_complete = False
        self.logs_closed = False
        self.cas_directory = self.output / "gemini-wire-media"
        self.input_frame_references = {}
        self.wire_log = (self.output / "gemini-wire-events.jsonl").open("x", encoding="utf-8")
        self.normalized_log = (self.output / "gemini-normalized-events.jsonl").open("x", encoding="utf-8")

    @property
    def state(self):
        return getattr(self.raw, "state", None)

    @property
    def closed(self):
        return bool(getattr(self.raw, "closed", False)) or getattr(self.state, "name", None) == "CLOSED"

    def safe(self, value):
        if isinstance(value, str):
            return value.replace(self._api_key, "[REDACTED]") if self._api_key else value
        if isinstance(value, dict):
            return {self.safe(key): self.safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.safe(item) for item in value]
        return value

    def blob(self, encoded, mime):
        data = base64.b64decode(encoded, validate=True)
        digest = hashlib.sha256(data).hexdigest()
        if str(mime).startswith("image/") and digest in self.input_frame_references:
            path = Path(self.input_frame_references[digest]).resolve()
            if not path.is_file() or path.stat().st_size != len(data):
                raise ValueError("Input frame reference no longer matches bytes")
            return {"sha256": digest, "bytes": len(data), "mime_type": mime,
                    "path": str(path), "storage": "frozen_input_frame",
                    "hash_observation": "actual_wire_bytes"}
        directory = self.cas_directory
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (digest + ".bin")
        if not path.exists():
            temporary = directory / ("." + digest + "." + uuid.uuid4().hex)
            try:
                with temporary.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink(missing_ok=True)
        if path.stat().st_size != len(data):
            raise ValueError("Content-addressed wire media length mismatch")
        return {"sha256": digest, "bytes": len(data), "mime_type": mime,
                "path": str(path.resolve()), "storage": "wire_cas"}

    def compact(self, value):
        if isinstance(value, list):
            return [self.compact(item) for item in value]
        if not isinstance(value, dict):
            return self.safe(value)
        result = {}
        media_field = None
        mime = value.get("mimeType", value.get("mime_type"))
        if mime and isinstance(value.get("data"), str):
            media_field = "data"
        elif value.get("type") == "response.audio.delta":
            media_field, mime = "delta", "audio/pcm;rate=24000"
        for key, item in value.items():
            if key == media_field:
                try:
                    result[key] = self.blob(item, mime)
                except (binascii.Error, TypeError):
                    result[key] = {"invalid_base64": True, "encoded_characters": len(str(item)),
                                   "encoded_sha256": hashlib.sha256(str(item).encode()).hexdigest()}
            else:
                result[key] = self.compact(item)
        return result

    def record(self, event, **fields):
        self.sequence += 1
        row = {"index": self.sequence, "observed_ms": (time.perf_counter() - self.started) * 1000,
               "event": event, "adapter_version": VERSION, **self.compact(fields)}
        self.wire_log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.wire_log.flush()
        return self.sequence

    def emit(self, kind, source, *, synthetic=False, source_event=None, **fields):
        row = {"type": kind, **fields, "_bridge": {
            "adapter_version": VERSION, "provider": "gemini",
            "source_wire_index": source, "source_event": source_event,
            "synthetic": synthetic, "normalized": True,
            "provider_response_id_available": False,
        }}
        row = self.safe(row)
        self.pending.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
        self.normalized_log.write(json.dumps(self.compact(row), ensure_ascii=False, allow_nan=False) + "\n")
        self.normalized_log.flush()

    def safe_error(self, message):
        message = self.safe(message)
        for value in self._endpoint_secrets:
            message = message.replace(value, "[REDACTED]")
        return message

    def failure(self, exc, phase):
        details = {"phase": phase, "exception_type": type(exc).__name__, "message": self.safe_error(str(exc))}
        error = GeminiTransportError("Gemini " + phase + ": " + details["message"])
        error.clean_close = isinstance(exc, ConnectionClosedOK)
        for name in ("rcvd", "sent"):
            frame = getattr(exc, name, None)
            if isinstance(getattr(frame, "code", None), int):
                code = int(frame.code)
                details[name + "_close_code"] = code
                setattr(error, name, SimpleNamespace(code=code))
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(status, int):
            details["http_status"] = status
            error.response = SimpleNamespace(status_code=status)
        if isinstance(getattr(exc, "errno", None), int):
            error.errno = exc.errno
            details["errno"] = exc.errno
        self.record("transport_error", **details)
        return error

    def close_logs(self):
        if self.logs_closed:
            return
        for stream in (self.wire_log, self.normalized_log):
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        self.logs_closed = True

    async def write(self, message):
        source = self.record("wire_send_attempt", message=message)
        try:
            await self.raw.send(json.dumps(message, ensure_ascii=False, allow_nan=False))
        except asyncio.CancelledError:
            self.record("wire_send_cancelled", attempted_wire_index=source)
            raise
        except Exception as exc:
            raise self.failure(exc, "send") from None
        self.record("wire_send_completed", attempted_wire_index=source,
                    meaning="client websocket send completed; server receipt not observed")

    async def send(self, encoded):
        message = json.loads(encoded)
        kind = message.get("type")
        if kind == "session.update":
            if self.setup_sent:
                raise ValueError("Gemini setup cannot change within a session")
            session = message.get("session", {})
            detection = session.get("turn_detection") or {}
            if detection.get("type") != "server_vad":
                raise ValueError("Gemini adapter supports native automatic VAD only")
            config = {
                "model": self.model if "/" in self.model else "models/" + self.model,
                "generationConfig": {"responseModalities": ["AUDIO"]},
                "realtimeInputConfig": {
                    "automaticActivityDetection": {
                        "disabled": False,
                        "prefixPaddingMs": detection.get("prefix_padding_ms", 300),
                        "silenceDurationMs": detection.get("silence_duration_ms", 500),
                    },
                    "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
                    "turnCoverage": "TURN_INCLUDES_ALL_INPUT",
                },
                "contextWindowCompression": {"slidingWindow": {}},
                "inputAudioTranscription": {},
                "outputAudioTranscription": {},
            }
            differences = {
                "system_instruction": "client system instructions omitted by adapter policy",
                "voice": "provider default; Qwen voice is not transferable",
                "modalities": "AUDIO plus output transcription, not independent TEXT output",
                "vad_threshold": "Qwen numeric threshold has no identical Gemini parameter; Gemini sensitivities remain default",
                "vad_prefix_padding": "same numeric milliseconds; provider semantics are not claimed identical",
                "vad_effective_configuration": "setupComplete acknowledges setup, not an echo of effective fields",
                "turn_coverage": "ALL_INPUT includes silence and video outside activity; explicit provider policy, not an equivalence claim",
                "generation_settings": "provider defaults; original requested temperature/seed not forwarded",
                "session_duration": "sliding-window context compression enabled; no reconnection",
                "response_created": "synthetic identity at first observed output, not a provider generation-start timestamp",
                "input_transcription": "provider transcription fragments; no invented speech-boundary timestamp",
                "media_order": "client schedule preserved; Gemini does not guarantee cross-modal processing order",
                "video_rate": "Wire preserves the explicit engine source-frame subset; consult effective-frame-selection.json. No additional frames are dropped at the wire boundary.",
            }
            self.record("setup_mapping", requested_session=session, actual_setup=config,
                        differences=differences)
            self.setup_sent = True
            await self.write({"setup": config})
            return
        if kind == "session.finish":
            self.record("local_finish_requested", mapping="no Gemini finish wire event; context closes after engine cleanup")
            return
        if not self.setup_complete:
            raise ValueError("Gemini media must wait for setupComplete")
        if kind == "input_audio_buffer.append":
            data = message.get("audio")
            pcm = base64.b64decode(data, validate=True)
            if len(pcm) % 2:
                raise ValueError("Input PCM16 contains an incomplete sample")
            await self.write({"realtimeInput": {"audio": {
                "mimeType": "audio/pcm;rate=16000", "data": data}}})
        elif kind == "input_image_buffer.append":
            data = message.get("image")
            base64.b64decode(data, validate=True)
            await self.write({"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": data}}})
        else:
            self.record("unsupported_client_event", requested_type=kind)
            raise ValueError("Unsupported Gemini client event: " + str(kind))

    def start_response(self, source):
        if self.response_id is None:
            self.response_number += 1
            self.response_id = "gemini-observed-response-" + str(self.response_number)
            self.response_text = ""
            self.interrupted_awaiting_turn_complete = False
            self.emit("response.created", source, synthetic=True,
                      source_event="first_output_or_empty_turn_terminal",
                      response={"id": self.response_id, "status": "in_progress"})
        return self.response_id

    def terminal(self, source, interrupted=False):
        response_id = self.response_id
        if response_id is None:
            return
        status = "cancelled" if interrupted else "completed"
        details = {"reason": "interrupted", "origin": "gemini_native_interrupted"} if interrupted else None
        self.emit("response.done", source,
                  source_event="serverContent.interrupted" if interrupted else "serverContent.turnComplete",
                  response={"id": response_id, "status": status, "status_details": details,
                            "output": [{"id": response_id + "-output", "role": "assistant",
                                        "content": [{"type": "audio", "transcript": self.response_text}]}]})
        self.response_id = None
        self.interrupted_awaiting_turn_complete = interrupted

    def process(self, message, source):
        if not isinstance(message, dict):
            raise ValueError("Gemini event must be a JSON object")
        if "error" in message:
            error = message["error"]
            self.emit("error", source, source_event="error", error=error if isinstance(error, dict) else {
                "type": "gemini_provider_error", "message": str(error)})
            return
        if "setupComplete" in message:
            if not self.setup_sent or self.setup_complete:
                raise ValueError("Unexpected Gemini setupComplete")
            self.setup_complete = True
            self.emit("session.updated", source, source_event="setupComplete",
                      session={"id": "gemini-adapter-session", "provider": "gemini",
                               "configuration_echo_available": False})
        content = message.get("serverContent") or {}
        transcription = content.get("inputTranscription") or {}
        if transcription.get("text"):
            self.input_number += 1
            self.emit("conversation.item.input_audio_transcription.completed", source,
                      source_event="serverContent.inputTranscription",
                      item_id="gemini-input-fragment-" + str(self.input_number),
                      transcript=transcription["text"],
                      provider_segment_finality="not reported; normalized fragment only")
        # Consume every part. A server message can co-locate transcript and audio.
        text = (content.get("outputTranscription") or {}).get("text")
        if text:
            identifier = self.start_response(source)
            self.response_text += text
            self.emit("response.audio_transcript.delta", source,
                      source_event="serverContent.outputTranscription", response_id=identifier, delta=text)
        for part in (content.get("modelTurn") or {}).get("parts") or []:
            if part.get("thought"):
                continue
            if part.get("text"):
                self.emit("gemini.model_text", source,
                          source_event="serverContent.modelTurn.parts.text", text=part["text"],
                          transcript_policy="retained separately to avoid duplicating outputTranscription")
            blob = part.get("inlineData") or {}
            if blob.get("data") is not None:
                mime = blob.get("mimeType", "")
                if not mime.startswith("audio/pcm"):
                    raise ValueError("Unsupported Gemini output media: " + mime)
                if ";rate=" in mime and mime.split(";rate=", 1)[1].split(";", 1)[0] != "24000":
                    raise ValueError("Gemini output sample rate is not 24000 Hz")
                pcm = base64.b64decode(blob["data"], validate=True)
                if len(pcm) % 2:
                    raise ValueError("Gemini output contains an incomplete PCM16 sample")
                if pcm:
                    identifier = self.start_response(source)
                    self.emit("response.audio.delta", source,
                              source_event="serverContent.modelTurn.parts.inlineData",
                              response_id=identifier, item_id=identifier + "-output", delta=blob["data"])
        if content.get("interrupted"):
            self.terminal(source, interrupted=True)
            self.interrupted_awaiting_turn_complete = True
        if content.get("turnComplete"):
            if not self.interrupted_awaiting_turn_complete:
                self.start_response(source)
                self.terminal(source)
            self.interrupted_awaiting_turn_complete = False
        if message.get("goAway") is not None:
            self.emit("gemini.go_away", source, source_event="goAway", details=message["goAway"])
        if message.get("usageMetadata") is not None:
            self.emit("gemini.usage", source, source_event="usageMetadata", usage=message["usageMetadata"])

    async def __aiter__(self):
        while True:
            try:
                yield await self.recv()
            except GeminiTransportError as error:
                if error.clean_close:
                    return
                raise

    async def recv(self):
        while not self.pending:
            try:
                encoded = await self.raw.recv()
            except asyncio.CancelledError:
                self.record("receive_cancelled")
                raise
            except Exception as exc:
                raise self.failure(exc, "receive") from None
            try:
                message = json.loads(encoded)
                error = message.get("error") if isinstance(message, dict) else None
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    error["message"] = self.safe_error(error["message"])
                elif isinstance(error, str):
                    message["error"] = self.safe_error(error)
                source = self.record("wire_received", message=message)
                self.process(message, source)
            except Exception as exc:
                raise self.failure(exc, "decode_or_map") from None
        return self.pending.popleft()

    async def close(self):
        try:
            await self.raw.close()
        except asyncio.CancelledError:
            self.record("close_cancelled")
            raise
        except Exception as exc:
            raise self.failure(exc, "close") from None
