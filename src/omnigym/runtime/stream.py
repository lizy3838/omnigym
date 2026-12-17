"""Concurrent transport for normalized realtime events.

One task continuously receives; one scheduler owns every protocol send. Input
source time, socket-send time, output arrival, and simulated playback are separate
clocks. Neither a successful run nor a client cancellation is a semantic score.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from dataclasses import dataclass
import heapq
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable
import wave

import numpy as np
from websockets.exceptions import ConnectionClosed

from uuid import uuid4


def event(event_type, **payload):
    return {"event_id": "event_" + uuid4().hex, "type": event_type, **payload}


INPUT_RATE = 16_000
OUTPUT_RATE = 24_000


class _ScenarioOutcome(Exception):
    """An observable model outcome, not a reason to exclude a benchmark trial."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.failure_kind = kind


class _RuntimeInvalid(Exception):
    pass


def _connection_failure_details(error: BaseException) -> dict[str, Any] | None:
    """Preserve close-frame and OS evidence without headers or exception payloads."""
    if not isinstance(error, ConnectionClosed):
        return None
    causes, seen = [], set()
    cause = error.__cause__
    while cause is not None and id(cause) not in seen and len(causes) < 4:
        seen.add(id(cause))
        row = {"type": type(cause).__name__, "module": type(cause).__module__}
        errno = getattr(cause, "errno", None)
        if isinstance(errno, int):
            row["errno"] = errno
        causes.append(row)
        cause = cause.__cause__
    return {"received_close_frame": error.rcvd is not None,
            "received_close_code": int(error.rcvd.code) if error.rcvd else None,
            "sent_close_frame": error.sent is not None,
            "sent_close_code": int(error.sent.code) if error.sent else None,
            "received_then_sent": error.rcvd_then_sent, "cause_chain": causes}


def _wav(path: Path, pcm: bytes, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, INPUT_RATE):
            raise ValueError(f"v3 input must be mono PCM16 at 16000 Hz: {path.name}")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").copy()


@dataclass
class _PlaybackChunk:
    response_id: str
    item_id: str | None
    pcm: bytes
    start_ms: float
    end_ms: float
    stopped_ms: float | None = None
    started: bool = False
    finished: bool = False


class SimulatedPlayback:
    """One FIFO playback clock; clearing it does not cancel model generation."""

    def __init__(self, record: Callable[..., None], lead_ms: float = 0,
                 on_started: Callable[[str, float], None] | None = None,
                 on_finished: Callable[[str, float], None] | None = None) -> None:
        self.record = record
        self.lead_ms = lead_ms
        self.on_started = on_started
        self.on_finished = on_finished
        self.chunks: list[_PlaybackChunk] = []
        self.terminal_ms: dict[str, float] = {}
        self.discarded_samples: dict[str, int] = {}
        self.finished_responses: set[str] = set()
        self.unavailable_responses: set[str] = set()

    @property
    def tail_ms(self) -> float:
        return max((c.stopped_ms if c.stopped_ms is not None else c.end_ms for c in self.chunks), default=0)

    def append(self, response_id: str, item_id: str | None, pcm: bytes, now_ms: float) -> _PlaybackChunk:
        if len(pcm) % 2:
            raise ValueError("Output PCM16 contains an incomplete sample")
        self.advance(now_ms)
        start = max(now_ms + self.lead_ms, self.tail_ms)
        chunk = _PlaybackChunk(response_id, item_id, pcm, start, start + len(pcm) * 1000 / (2 * OUTPUT_RATE))
        self.chunks.append(chunk)
        self.record("playback.enqueued", t_ms=now_ms, response_id=response_id, item_id=item_id,
                    simulated=True, playback_start_ms=start, playback_end_ms=chunk.end_ms,
                    sample_count=len(pcm) // 2)
        self.advance(now_ms)
        return chunk

    def advance(self, now_ms: float) -> None:
        for chunk in self.chunks:
            end = chunk.stopped_ms if chunk.stopped_ms is not None else chunk.end_ms
            if not chunk.started and chunk.start_ms <= now_ms and end > chunk.start_ms:
                chunk.started = True
                self.record("playback.started", t_ms=chunk.start_ms, response_id=chunk.response_id,
                            item_id=chunk.item_id, simulated=True)
                if self.on_started is not None:
                    self.on_started(chunk.response_id, chunk.start_ms)
            if chunk.started and not chunk.finished and end <= now_ms:
                chunk.finished = True
                self.record("playback.stopped" if chunk.stopped_ms is not None else "playback.finished",
                            t_ms=end, response_id=chunk.response_id, item_id=chunk.item_id, simulated=True)
        for response_id in self.terminal_ms:
            if response_id in self.finished_responses or response_id in self.unavailable_responses:
                continue
            finish_ms = self.expected_finish_ms(response_id)
            if finish_ms is None:
                self.unavailable_responses.add(response_id)
                self.record("playback.response_finish_unavailable", t_ms=now_ms, response_id=response_id,
                            simulated=True, reason="audio_discarded" if self.discarded_samples.get(response_id) else "no_audio",
                            discarded_samples=self.discarded_samples.get(response_id, 0))
            elif finish_ms <= now_ms:
                self.finished_responses.add(response_id)
                if self.on_finished is not None:
                    self.on_finished(response_id, finish_ms)

    def expected_finish_ms(self, response_id: str) -> float | None:
        """A terminal response is heard only if every received sample survives."""
        if response_id not in self.terminal_ms or self.discarded_samples.get(response_id):
            return None
        ends = [chunk.end_ms for chunk in self.chunks if chunk.response_id == response_id and chunk.pcm]
        return max(self.terminal_ms[response_id], max(ends)) if ends else None

    def mark_terminal(self, response_id: str, now_ms: float) -> None:
        # A gap between chunks is not completion; only response.done seals audio.
        self.terminal_ms.setdefault(response_id, now_ms)
        self.advance(now_ms)

    def clear(self, now_ms: float, *, reason: str, response_id: str | None = None) -> None:
        self.advance(now_ms)
        discarded_samples = 0
        for chunk in self.chunks:
            if response_id is not None and chunk.response_id != response_id:
                continue
            if chunk.stopped_ms is not None or chunk.end_ms <= now_ms:
                continue
            played = max(0, min(len(chunk.pcm) // 2, math.floor((now_ms - chunk.start_ms) * OUTPUT_RATE / 1000)))
            discarded = len(chunk.pcm) // 2 - played
            discarded_samples += discarded
            self.discarded_samples[chunk.response_id] = self.discarded_samples.get(chunk.response_id, 0) + discarded
            chunk.stopped_ms = max(chunk.start_ms, now_ms) if chunk.started else chunk.start_ms
            # An unstarted removed chunk must not keep the queue tail in the future.
            if not chunk.started:
                chunk.stopped_ms = now_ms
        self.record("playback.cleared", t_ms=now_ms, simulated=True, reason=reason,
                    response_id=response_id, discarded_samples=discarded_samples,
                    future_audio_policy="enqueue_if_received_after_clear")
        self.advance(now_ms)

    def render(self, path: Path, until_ms: float) -> dict[str, Any]:
        """Export received playback intervals without advancing execution or callbacks."""
        intervals: list[dict[str, Any]] = []
        output = np.zeros(max(0, math.ceil(until_ms * OUTPUT_RATE / 1000)), dtype="<i2")
        for chunk_index, chunk in enumerate(self.chunks):
            stop = min(until_ms, chunk.end_ms, chunk.stopped_ms if chunk.stopped_ms is not None else float("inf"))
            count = max(0, min(len(chunk.pcm) // 2, round(len(chunk.pcm) / 2) if stop >= chunk.end_ms else math.floor((stop - chunk.start_ms) * OUTPUT_RATE / 1000)))
            if count:
                start = round(chunk.start_ms * OUTPUT_RATE / 1000)
                count = min(count, len(output) - start)
                output[start:start + count] = np.frombuffer(chunk.pcm, dtype="<i2")[:count]
                intervals.append({"chunk_index": chunk_index, "response_id": chunk.response_id, "item_id": chunk.item_id,
                                  "start_ms": chunk.start_ms, "end_ms": chunk.start_ms + count * 1000 / OUTPUT_RATE,
                                  "sample_count": count})
        _wav(path, output.tobytes(), OUTPUT_RATE)
        return {"simulated": True, "sample_rate": OUTPUT_RATE, "lead_ms": self.lead_ms,
                "wav": str(path), "intervals": intervals,
                "render_cutoff_ms": until_ms, "render_audit_only": True,
                "played_audio_ms": sum(i["sample_count"] for i in intervals) * 1000 / OUTPUT_RATE}


class _Engine:
    def __init__(self, ws: Any, manifest: dict[str, Any], artifact: Path, output: Path, *,
                 open_timeout_s: float, response_grace_s: float, max_duration_s: float,
                 settle_ms: float, clock: Callable[[], float], secrets: tuple[str, ...],
                 input_transcription: bool = True) -> None:
        if min(open_timeout_s, response_grace_s, max_duration_s) <= 0 or settle_ms < 0:
            raise ValueError("Timeouts must be positive and settle_ms must be nonnegative")
        self.ws, self.plan, self.artifact, self.output = ws, manifest, artifact, output
        self.clock, self.started = clock, clock()
        self.open_timeout_s, self.response_grace_s = open_timeout_s, response_grace_s
        self.max_duration_s, self.settle_ms = max_duration_s, settle_ms
        self.secrets = secrets
        self.endpoint_secrets: tuple[str, ...] = ()
        self.input_transcription = input_transcription
        self.events: list[dict[str, Any]] = []
        self.trigger_rejections: set[tuple[str, str, str, str]] = set()
        self.incoming: asyncio.Queue[tuple[float, Any]] = asyncio.Queue()
        self.heap: list[tuple[float, int, int, str, Any]] = []
        self.sequence = 0
        self.origin_ms = 0.0
        self.receiver: asyncio.Task | None = None
        self.responses: dict[str, dict[str, Any]] = {}
        self.active: set[str] = set()
        self.output_pcm: dict[str, bytearray] = {}
        self.user_transcripts: list[dict[str, Any]] = []
        self.input_item_ids: set[str] = set()
        self.committed_input_item_ids: set[str] = set()
        self.final_input_transcript_ids: set[str] = set()
        self.quarantined_completed_input_item_ids: set[str] = set()
        self.pending_commits: deque[list[str]] = deque()
        self.ready_responses: deque[list[str]] = deque()
        self.request_pending = False
        self.last_server_ms = 0.0
        self.session_id = ""
        self.effective_turn_detection: Any = None
        self.turn_detection_observation = "not_reported"
        self.turn_detection_source_event: str | None = None
        self.requested_generation_settings = {key: manifest["session"][key] for key in ("temperature", "seed")
                                             if manifest["session"].get(key) is not None}
        self.reported_generation_settings: dict[str, Any] = {}
        self.generation_settings_source_event: str | None = None
        self.mode = self.plan["session"]["turn_detection"]
        self.vad_image_policy = self.plan["session"].get("vad_image_policy", "legacy_continuous")
        if self.vad_image_policy not in {"legacy_continuous", "fail_closed"}:
            raise ValueError("Unknown VAD image policy")
        self.vad_image_guard = self.mode == "server_vad" and self.vad_image_policy == "fail_closed"
        from .contracts import VideoStartTriggerV3
        rule = self.plan.get("video_start_trigger")
        self.video_start_trigger = (VideoStartTriggerV3.model_validate(rule).model_dump(mode="json")
                                    if rule is not None else None)
        if self.video_start_trigger is not None and self.mode != "server_vad":
            raise ValueError("video_start_trigger requires server_vad")
        self.video_trigger_occurrences = 0
        self.video_trigger_received_epochs: dict[int, int] = {}
        self.video_start_window_epoch: int | None = None
        self.video_requested_origin_ms: float | None = None
        self.video_origin_ms: float | None = None
        self.video_last_send_started_ms: float | None = None
        self.video_last_send_completed_ms: float | None = None
        self.video_last_relative_scheduled_ms: float | None = None
        self.video_pending_frames: list[dict[str, Any]] = []
        # The initial pre-commit buffer may contain audio and video before VAD
        # speech starts. Later windows reopen only on a received speech start.
        self.vad_image_window_open = True
        self.vad_image_window_epoch = 0
        self.vad_image_window_boundary: dict[str, Any] | None = None
        self.vad_image_audio_epoch: int | None = None
        self.vad_image_received_events: dict[int, dict[str, Any]] = {}
        self.manual_commit_policy = self.plan["session"].get("manual_commit_policy", "on_utterance")
        self.manual_commit_utterance_ids: list[str] = []
        self.manual_commit_sent_ms: float | None = None
        if self.mode not in {"manual", "server_vad"}:
            raise ValueError("v3 supports explicit manual or server_vad modes")
        if self.plan.get("sample_rate", INPUT_RATE) != INPUT_RATE:
            raise ValueError("Input sample rate must be 16000")
        self.track = _read_wav(artifact / manifest["audio_track"])
        from .contracts import TriggerSpecV3, validate_after_dependencies, validate_manual_commit_policy
        sources = [{**source, "trigger": TriggerSpecV3.model_validate(source["trigger"]).model_dump(mode="json")
                    if source.get("trigger") is not None else None} for source in manifest["utterances"]]
        validate_manual_commit_policy(self.mode, self.manual_commit_policy, sources, compiled=True)
        ids = {source["id"] for source in sources}
        if len(ids) != len(sources):
            raise ValueError("compiled speech ids must be unique")
        dependencies = {source["id"]: source["after"]["speech_id"] for source in sources if source.get("after")}
        dependencies.update({source["id"]: source["trigger"]["after_speech_id"] for source in sources
                             if source.get("trigger") and source["trigger"].get("after_speech_id")})
        validate_after_dependencies(ids, dependencies)
        self.utterances = []
        for source in sources:
            if sum(source.get(field) is not None for field in ("at_ms", "after", "trigger")) != 1:
                raise ValueError("compiled speech requires exactly one of at_ms, after or trigger")
            item = dict(source)
            item["samples"] = _read_wav(artifact / item["audio_path"])
            item["source_start_ms"] = item.get("at_ms")
            item["source_end_ms"] = None if item.get("at_ms") is None else item["at_ms"] + item["duration_ms"]
            item["fired"] = item.get("at_ms") is not None
            item["first_client_send_ms"] = None
            item["last_client_send_ms"] = None
            item["delivery_complete"] = False
            item["delivered_ranges"] = []
            self.utterances.append(item)
        self.frames = {f["index"]: base64.b64encode((artifact / f["path"]).read_bytes()).decode("ascii")
                       for f in manifest["frames"]}
        if any(len(frame) > 256 * 1024 for frame in self.frames.values()):
            raise ValueError("JPEG frame exceeds the 256 KiB base64 limit")
        self.captured_samples = 0
        self.sent_audio_chunks = 0
        self.sent_video_frames = 0
        self.sent_required_audio_end = 0.0
        self.deferred_frames: list[dict[str, Any]] = []
        self.required_end_ms = float(manifest["duration_ms"])
        self.extension_random = random.Random(f"{manifest.get('seed', 0)}:v3-runtime-audio-extension")
        self.previous_audio_delivery = 0.0
        playback = manifest.get("playback", {})
        self.playback = SimulatedPlayback(self.record, float(playback.get("lead_ms", 0)),
                                          self.playback_started, self.playback_finished)
        self.clear_on_server_cancel = bool(playback.get("clear_on_server_cancel", False))
        self.output.mkdir(parents=True, exist_ok=True)
        self.log = (self.output / "events.jsonl").open("w", encoding="utf-8")

    def elapsed(self) -> float:
        return (self.clock() - self.started) * 1000

    def safe(self, value: Any) -> Any:
        text = json.dumps(value, ensure_ascii=False, default=str)
        for secret in self.secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return json.loads(text)

    def safe_error(self, message: str) -> str:
        for value in self.endpoint_secrets:
            message = message.replace(value, "[REDACTED]")
        return self.safe(message)

    def record(self, kind: str, *, t_ms: float | None = None, **data: Any) -> None:
        entry = self.safe({"t_ms": self.elapsed() if t_ms is None else t_ms, "type": kind, **data})
        self.events.append(entry)
        self.log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.log.flush()

    def schedule(self, when_ms: float, kind: str, data: Any, priority: int = 1) -> None:
        self.sequence += 1
        heapq.heappush(self.heap, (when_ms, priority, self.sequence, kind, data))

    async def receive(self) -> None:
        try:
            while True:
                message = json.loads(await self.ws.recv())
                if not isinstance(message, dict):
                    raise ValueError("Realtime event must be a JSON object")
                now = self.elapsed()
                # A socket write may suspend the scheduler. Apply the safety
                # boundary when received, not later when its queue is drained.
                if self.observe_vad_image_window(now, message):
                    self.vad_image_received_events[id(message)] = message
                if self.video_start_trigger is not None and message.get("type") == self.video_start_trigger["event"]:
                    self.video_trigger_received_epochs[id(message)] = self.vad_image_window_epoch
                self.incoming.put_nowait((now, message))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.incoming.put_nowait((self.elapsed(), error))

    def observe_vad_image_window(self, now: float, message: dict[str, Any]) -> bool:
        if not self.vad_image_guard:
            return False
        kind = message.get("type")
        if kind in {"input_audio_buffer.speech_stopped", "input_audio_buffer.committed", "input_audio_buffer.cleared"}:
            self.vad_image_window_open = False
        elif kind == "input_audio_buffer.speech_started":
            if self.vad_image_window_open:
                return True
            self.vad_image_window_open = True
        else:
            return False
        self.vad_image_window_epoch += 1
        self.vad_image_audio_epoch = None
        self.vad_image_window_boundary = {"type": kind, "received_ms": now, "item_id": message.get("item_id")}
        return True

    def reject_vad_image(self, frame: dict[str, Any], reason: str, *, send_epoch: int | None = None) -> None:
        self.record("video.vad_window_rejected", frame_index=frame["index"],
                    scheduled_delivery_ms=frame["scheduled_ms"], reason=reason,
                    window_open=self.vad_image_window_open, window_epoch=self.vad_image_window_epoch,
                    send_epoch=send_epoch, boundary=self.vad_image_window_boundary,
                    required_frame_disposition="runtime_invalid_no_drop_or_reschedule")
        raise _RuntimeInvalid("Required video frame cannot satisfy the fail_closed VAD image window: " + reason)

    async def send(self, kind: str, **payload: Any) -> None:
        await self.ws.send(json.dumps(event(kind, **payload)))
        self.record(f"client.{kind}")

    @staticmethod
    def routing_structure(message: dict[str, Any]) -> dict[str, Any]:
        """Retain identity evidence without transcripts, auth, or media payloads."""
        def item_fields(item: Any) -> dict[str, Any]:
            return {key: item[key] for key in ("id", "role", "type", "status") if key in item} if isinstance(item, dict) else {}
        structure = {key: message[key] for key in ("type", "response_id", "item_id", "output_index", "content_index") if key in message}
        if isinstance(message.get("item"), dict):
            structure["item"] = item_fields(message["item"])
        body = message.get("response")
        if isinstance(body, dict):
            structure["response"] = {key: body[key] for key in ("id", "status") if key in body}
            if isinstance(body.get("output"), list):
                structure["response"]["output"] = [item_fields(item) for item in body["output"]]
        if isinstance(message.get("part"), dict):
            structure["part"] = {"type": message["part"].get("type")}
        return structure

    def routing_error(self, message: dict[str, Any], reason: str) -> None:
        structure = self.routing_structure(message)
        self.record("protocol.routing_rejected", reason=reason, wire_structure=structure)
        raise ValueError(reason)

    def event_item_id(self, message: dict[str, Any]) -> str | None:
        item = message.get("item") if isinstance(message.get("item"), dict) else {}
        direct, nested = message.get("item_id"), item.get("id")
        if direct and nested and direct != nested:
            self.routing_error(message, "Event has conflicting direct and nested item identities")
        return direct or nested

    def response(self, message: dict[str, Any], now: float) -> dict[str, Any]:
        body = message.get("response") if isinstance(message.get("response"), dict) else {}
        response_id = str(message.get("response_id") or body.get("id") or "")
        item_id = self.event_item_id(message)
        if item_id in self.input_item_ids:
            self.routing_error(message, "Assistant response event refers to a known user input item")
        if isinstance(body.get("output"), list) and any(isinstance(item, dict) and
                (item.get("id") in self.input_item_ids or item.get("role") == "user") for item in body["output"]):
            self.routing_error(message, "Assistant response output contains a user input item")
        owners = [key for key, row in self.responses.items() if item_id and item_id in row["item_ids"]]
        if len(owners) > 1 or (response_id and owners and response_id != owners[0]):
            self.routing_error(message, "Response item has ambiguous or conflicting assistant ownership")
        if not response_id and owners:
            response_id = owners[0]
        if not response_id and not item_id and len(self.active) == 1:
            response_id = next(iter(self.active))
        if not response_id:
            self.routing_error(message, "Response event is missing an unambiguous response_id")
        if response_id not in self.responses:
            self.responses[response_id] = {
                "response_id": response_id, "index": len(self.responses) + 1, "item_ids": [],
                "created_received_ms": now, "status": "in_progress", "text": "",
                "created_event_observed": False,
                "first_audio_received_ms": None, "last_audio_received_ms": None,
                "first_playback_started_ms": None,
                "playback_finished_ms": None,
                "done_received_ms": None, "client_cancel_requested_ms": None,
                "cancel_origin": None, "audio_samples": 0,
                "audio_received_after_client_cancel_samples": 0,
            }
            self.output_pcm[response_id] = bytearray()
        row = self.responses[response_id]
        if item_id and item_id not in row["item_ids"]:
            row["item_ids"].append(item_id)
        return row

    def register_input_item(self, item_id: str | None, message: dict[str, Any] | None = None) -> None:
        if not item_id:
            return
        if any(item_id in row["item_ids"] for row in self.responses.values()):
            self.routing_error(message or {"item_id": item_id}, "Input item conflicts with known assistant ownership")
        self.input_item_ids.add(item_id)

    def input_transcript(self, message: dict[str, Any], now: float) -> None:
        kind = message["type"]
        item_id = self.event_item_id(message)
        if item_id in self.input_item_ids and not kind.endswith(".delta"):
            self.final_input_transcript_ids.add(item_id)
        self.user_transcripts.append({"item_id": item_id,
            "transcript": str(message.get("transcript") or message.get("text") or message.get("delta") or ""),
            "received_ms": now, "source_event": kind, "is_final": not kind.endswith(".delta")})

    def input_terminal_item(self, item: dict[str, Any], message: dict[str, Any]) -> bool:
        """Return whether a proven input's contradictory terminal role is quarantined.

        Qwen has emitted a completed assistant-role wrapper for an already
        committed/transcribed input item. Only terminal metadata is tolerated;
        its content never becomes assistant text, audio, state, or triggers.
        """
        item_id = item.get("id")
        if item_id not in self.input_item_ids or any(item_id in row["item_ids"] for row in self.responses.values()):
            self.routing_error(message, "Input terminal item has unknown or conflicting ownership")
        if item.get("role") in {None, "user"}:
            return False
        if (message.get("type") in {"response.output_item.done", "response.done"}
                and item.get("role") == "assistant" and item.get("type") == "message"
                and item.get("status") == "completed"
                and item_id in self.committed_input_item_ids
                and item_id in self.final_input_transcript_ids
                and (message["type"] != "response.done" or message.get("response", {}).get("status") == "completed")):
            if message["type"] == "response.output_item.done":
                self.quarantined_completed_input_item_ids.add(item_id)
            return True
        body = message.get("response") if isinstance(message.get("response"), dict) else {}
        if (message.get("type") == "response.done" and not (message.get("response_id") or body.get("id"))
                and body.get("status") == "cancelled" and isinstance(body.get("output"), list)
                and len(body["output"]) == 1 and body["output"][0] == item
                and item.get("role") == "assistant" and item.get("type") == "message"
                and item.get("status") == "incomplete"
                and item_id in self.committed_input_item_ids
                and item_id in self.final_input_transcript_ids
                and item_id in self.quarantined_completed_input_item_ids):
            # Observed input-ASR sequence: a quarantined completed output item,
            # then an empty-response-id cancelled wrapper for that same input.
            # This metadata must never cancel or finish a real assistant turn.
            return True
        self.routing_error(message, "Known input item carries a conflicting non-user role")

    def realize_speech(self, utterance: dict[str, Any], requested_start: float, observed_ms: float) -> float:
        # Receiver and playback events can be processed late. Even if an overdue
        # capture packet is still queued, never insert newly triggered speech
        # into samples whose source time has already passed.
        source_now = max(observed_ms, self.elapsed()) - self.origin_ms
        start_sample = max(self.captured_samples, math.ceil(max(requested_start, source_now) * INPUT_RATE / 1000))
        start = start_sample * 1000 / INPUT_RATE
        utterance.update(fired=True, source_start_ms=start, source_end_ms=start + utterance["duration_ms"])
        self.required_end_ms = max(self.required_end_ms, utterance["source_end_ms"])
        self.schedule(self.origin_ms + start, "user.start", utterance, 0)
        self.schedule(self.origin_ms + utterance["source_end_ms"], "user.end", utterance, 0)
        return start

    def playback_started(self, response_id: str, started_ms: float) -> None:
        row = self.responses[response_id]
        if row["first_playback_started_ms"] is not None:
            return
        row["first_playback_started_ms"] = started_ms
        self.trigger("response.playback_started", row, started_ms)

    def playback_finished(self, response_id: str, finished_ms: float) -> None:
        row = self.responses[response_id]
        row["playback_finished_ms"] = finished_ms
        self.record("response.playback_finished", t_ms=finished_ms, response_id=response_id,
                    response_index=row["index"], status=row["status"], simulated=True)
        self.trigger("response.playback_finished", row, finished_ms)

    def trigger_eligibility(self, rule: dict[str, Any], row: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        """Select by observed delivery and response clocks, never answer content."""
        after_id = rule.get("after_speech_id")
        context = {"after_speech_id": after_id, "require_completed": rule.get("require_completed", False),
                   "response_created_received_ms": row["created_received_ms"],
                   "response_created_event_observed": row["created_event_observed"]}
        if after_id is not None:
            anchor = next(u for u in self.utterances if u["id"] == after_id)
            boundary = anchor["last_client_send_ms"]
            context.update(anchor_fired=anchor["fired"], anchor_delivery_complete=anchor["delivery_complete"],
                           anchor_last_client_send_ms=boundary)
            if not anchor["fired"]:
                return "anchor_speech_not_fired", context
            if not anchor["delivery_complete"] or boundary is None:
                return "anchor_speech_not_fully_delivered", context
            if not row["created_event_observed"]:
                return "response_created_event_not_observed", context
            if row["created_received_ms"] < boundary:
                return "response_created_before_anchor_delivery", context
        elif rule.get("response_index", 1) != row["index"]:
            return "response_index_mismatch", context
        if rule.get("require_completed", False) and row["status"] != "completed":
            return "response_not_completed", context
        return None, context

    def trigger(self, name: str, row: dict[str, Any], now: float) -> None:
        for utterance in self.utterances:
            rule = utterance.get("trigger")
            if utterance["fired"] or not rule or rule["event"] != name:
                continue
            reason, context = self.trigger_eligibility(rule, row)
            if reason is not None:
                key = (utterance["id"], row["response_id"], name, reason)
                if reason != "response_index_mismatch" and key not in self.trigger_rejections:
                    self.trigger_rejections.add(key)
                    self.record("trigger.response_rejected", t_ms=now, utterance_id=utterance["id"],
                                trigger_event=name, response_id=row["response_id"], response_index=row["index"],
                                reason=reason, **context)
                continue
            if name == "response.text_contains" and not any(term in row["text"] for term in rule.get("contains_any", [])):
                continue
            requested_start = now - self.origin_ms + float(rule.get("delay_ms", 0))
            start = self.realize_speech(utterance, requested_start, now)
            utterance["trigger_selection"] = {"response_id": row["response_id"], "response_index": row["index"],
                "event": name, "event_ms": now, **context,
                "definition": "First matching event from a response created after full anchor speech delivery; temporal association only."
                              if rule.get("after_speech_id") else "Explicit response index."}
            self.record("trigger.fired", t_ms=now, utterance_id=utterance["id"], trigger_event=name,
                        response_id=row["response_id"], response_index=row["index"],
                        **context,
                        requested_source_ms=requested_start, source_start_ms=start,
                        realized_at_ms=self.elapsed(),
                        capture_alignment_delay_ms=start - requested_start)

    def after_speech_ended(self, previous: dict[str, Any]) -> None:
        now = self.elapsed()
        for utterance in self.utterances:
            rule = utterance.get("after")
            if utterance["fired"] or not rule or rule["speech_id"] != previous["id"]:
                continue
            requested_start = previous["source_end_ms"] + float(rule.get("delay_ms", 0))
            start = self.realize_speech(utterance, requested_start, now)
            self.record("speech.after_fired", t_ms=now, utterance_id=utterance["id"],
                        previous_speech_id=previous["id"], previous_source_end_ms=previous["source_end_ms"],
                        requested_source_ms=requested_start, source_start_ms=start,
                        capture_alignment_delay_ms=start - requested_start)

    async def handle(self, now: float, message: Any) -> str:
        if isinstance(message, Exception):
            raise message
        observed = self.vad_image_received_events.pop(id(message), None)
        if observed is not message:
            self.observe_vad_image_window(now, message)
        kind = str(message.get("type", ""))
        self.last_server_ms = now
        fields = {key: message[key] for key in ("response_id", "item_id", "audio_start_ms", "audio_end_ms") if key in message}
        item_id = self.event_item_id(message)
        if item_id:
            fields["item_id"] = item_id
        self.record(f"server.{kind}", t_ms=now, **fields)
        if self.video_start_trigger is not None and kind == self.video_start_trigger["event"]:
            trigger_epoch = self.video_trigger_received_epochs.pop(id(message), self.vad_image_window_epoch)
            self.start_video_clock(now, message, trigger_epoch)
        if kind in {"input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                    "input_audio_buffer.committed", "conversation.item.input_audio_transcription.completed"}:
            self.register_input_item(message.get("item_id"), message)
            if kind == "input_audio_buffer.committed" and message.get("item_id"):
                self.committed_input_item_ids.add(message["item_id"])
        if kind == "conversation.item.created" and isinstance(message.get("item"), dict):
            if message["item"].get("role") == "user":
                self.register_input_item(message["item"].get("id"), message)
        input_response_events = {"response.audio_transcript.delta", "response.audio_transcript.done",
                                 "response.audio.done", "response.content_part.done", "response.output_item.done"}
        body = message.get("response") if isinstance(message.get("response"), dict) else {}
        if (kind in input_response_events and not (message.get("response_id") or body.get("id"))
                and item_id in self.input_item_ids):
            item = message.get("item") if isinstance(message.get("item"), dict) else {}
            quarantined = self.input_terminal_item({**item, "id": item_id}, message)
            # Qwen can emit the entire input-ASR terminal sequence with response
            # prefixes and an empty response_id. Identity, not the prefix, owns it.
            if kind.startswith("response.audio_transcript."):
                self.input_transcript(message, now)
            else:
                self.record("input.response_metadata_quarantined" if quarantined else "input.response_metadata",
                            t_ms=now, source_event=kind,
                            item_id=item_id, wire_structure=self.routing_structure(message))
            return kind
        if kind == "response.done" and not (message.get("response_id") or body.get("id")) and body.get("output"):
            items = body["output"]
            if (isinstance(items, list) and all(isinstance(item, dict) and item.get("id") in self.input_item_ids
                                               for item in items)
                    and (not item_id or item_id in {item["id"] for item in items})):
                quarantined = [self.input_terminal_item(item, message) for item in items]
                self.record("input.response_metadata_quarantined" if any(quarantined) else "input.response_metadata",
                            t_ms=now, source_event=kind,
                            input_item_ids=[item["id"] for item in items], wire_structure=self.routing_structure(message))
                return kind
            self.routing_error(message, "Response terminal output cannot be attributed to known input items without a response_id")
        if kind == "response.done" and not (message.get("response_id") or body.get("id")) and not item_id:
            self.routing_error(message, "Response terminal event lacks identity evidence")
        if kind == "error":
            error = message.get("error") or {}
            details = {key: error.get(key) for key in ("type", "code", "message", "param")}
            raise RuntimeError("Realtime provider error: " + json.dumps(self.safe(details), ensure_ascii=False))
        if kind in {"session.created", "session.updated"}:
            session = message.get("session") or {}
            self.session_id = str(session.get("id") or self.session_id)
            # An omitted update field does not confirm either the created
            # default or the requested value. Keep the raw observations apart.
            self.effective_turn_detection = session.get("turn_detection")
            self.turn_detection_observation = "reported" if "turn_detection" in session else "not_reported"
            self.turn_detection_source_event = kind
            self.reported_generation_settings = {key: session[key] for key in ("temperature", "seed") if key in session}
            self.generation_settings_source_event = kind
            self.record("session.configuration", t_ms=now, source_event=kind, configuration=self.safe(session),
                        effective_turn_detection=self.effective_turn_detection,
                        turn_detection_observation=self.turn_detection_observation,
                        reported_generation_settings=self.reported_generation_settings)
        elif kind == "input_audio_buffer.committed" and self.mode == "manual":
            if not self.pending_commits:
                raise RuntimeError("Unexpected manual commit acknowledgment")
            ids = self.pending_commits.popleft()
            self.ready_responses.append(ids)
            self.record("manual.commit_acknowledged", t_ms=now, utterance_ids=ids, item_id=message.get("item_id"))
        elif kind == "conversation.item.input_audio_transcription.completed":
            self.input_transcript(message, now)
        elif kind == "response.created":
            if self.manual_commit_policy == "after_required_media" and self.manual_commit_sent_ms is None:
                raise RuntimeError("Unexpected response before all-media manual commit")
            row = self.response(message, now)
            row["created_event_observed"] = True
            self.active.add(row["response_id"])
            self.request_pending = False
        elif kind in {"response.output_item.added", "response.output_item.done", "response.audio.done", "response.content_part.done"}:
            self.response(message, now)
        elif kind in {"response.text.delta", "response.audio_transcript.delta", "response.text.done", "response.audio_transcript.done"}:
            row = self.response(message, now)
            if kind.endswith(".delta"):
                row["text"] += str(message.get("delta") or "")
            else:
                final = message.get("text") or message.get("transcript")
                if final:
                    row["text"] = str(final)
            self.trigger("response.text_contains", row, now)
        elif kind == "response.audio.delta":
            row = self.response(message, now)
            pcm = base64.b64decode(message.get("delta", ""), validate=True)
            if pcm:
                if len(pcm) % 2:
                    raise ValueError("Output PCM16 contains an incomplete sample")
                self.output_pcm[row["response_id"]].extend(pcm)
                row["audio_samples"] += len(pcm) // 2
                if row["client_cancel_requested_ms"] is not None:
                    row["audio_received_after_client_cancel_samples"] += len(pcm) // 2
                row["last_audio_received_ms"] = now
                chunk = self.playback.append(row["response_id"], message.get("item_id"), pcm, now)
                self.schedule(chunk.start_ms, "playback.advance", {}, 0)
                self.schedule(chunk.end_ms, "playback.advance", {}, 0)
                if row["first_audio_received_ms"] is None:
                    row["first_audio_received_ms"] = now
                    self.trigger("response.first_audio", row, now)
        elif kind == "response.done":
            row = self.response(message, now)
            body = message.get("response") or {}
            row["status"] = body.get("status")
            row["status_details"] = self.safe(body.get("status_details"))
            row["done_received_ms"] = now
            for item in body.get("output") or []:
                if not isinstance(item, dict):
                    continue
                if item.get("id") and item["id"] not in row["item_ids"]:
                    row["item_ids"].append(item["id"])
                if not row["text"]:
                    row["text"] = "".join(str(part.get("transcript") or part.get("text") or "")
                                          for part in item.get("content", []) if isinstance(part, dict))
            row["output_items"] = [{"id": item.get("id"), "role": item.get("role"), "status": item.get("status")}
                                   for item in body.get("output") or [] if isinstance(item, dict)]
            row["usage"] = self.safe(body.get("usage"))
            self.active.discard(row["response_id"])
            details = body.get("status_details") or {}
            reason = details.get("reason") if isinstance(details, dict) else None
            interruption_reason = reason in {"interrupted", "cancelled", "canceled", "client_cancelled", "turn_detected"}
            expected_incomplete = row["status"] == "incomplete" and interruption_reason and (
                row["client_cancel_requested_ms"] is not None or self.mode == "server_vad"
            )
            self.record("response.terminal", t_ms=now, response_id=row["response_id"],
                        status=row["status"], status_details=row["status_details"],
                        expected_interruption=expected_incomplete or row["status"] in {"cancelled", "canceled"})
            if row["status"] in {"cancelled", "canceled"} or expected_incomplete:
                row["cancel_origin"] = ("client_explicit" if row["client_cancel_requested_ms"] is not None
                                        else "server_vad" if self.mode == "server_vad" else "unattributed")
                self.record("response.interrupted", t_ms=now, response_id=row["response_id"], origin=row["cancel_origin"])
                if row["cancel_origin"] == "server_vad" and self.clear_on_server_cancel:
                    self.playback.clear(now, reason="configured_server_cancel_policy", response_id=row["response_id"])
            elif row["status"] != "completed":
                raise RuntimeError(f"Response {row['response_id']} ended with status {row['status']!r}: "
                                   + json.dumps(row["status_details"], ensure_ascii=False))
            self.trigger("response.done", row, now)
            self.playback.mark_terminal(row["response_id"], now)
        await self.maybe_create_response()
        return kind

    async def maybe_create_response(self) -> None:
        if self.mode == "manual" and self.ready_responses and not self.active and not self.request_pending:
            ids = self.ready_responses.popleft()
            self.request_pending = True
            await self.send("response.create")
            self.record("manual.response_requested", utterance_ids=ids, turn_taking_attribution="client_manual")

    async def wait_event(self, wanted: str) -> None:
        try:
            async with asyncio.timeout(self.open_timeout_s):
                while True:
                    now, message = await self.incoming.get()
                    if await self.handle(now, message) == wanted:
                        return
        except TimeoutError:
            raise TimeoutError(f"No {wanted} event within {self.open_timeout_s:g} seconds") from None

    def initialize_schedule(self) -> None:
        self.origin_ms = self.elapsed()
        self.record("media.source_clock_started", source_origin_ms=self.origin_ms)
        for packet in self.plan["audio_chunks"]:
            self.schedule(self.origin_ms + packet["source_end_ms"], "audio.capture", dict(packet), 2)
        if self.video_start_trigger is None:
            self.video_origin_ms = self.origin_ms
            for frame in self.plan["frames"]:
                self.schedule(self.origin_ms + frame["scheduled_ms"], "video.send", dict(frame), 3)
        for utterance in self.utterances:
            if utterance["fired"]:
                self.schedule(self.origin_ms + utterance["source_start_ms"], "user.start", utterance, 0)
                self.schedule(self.origin_ms + utterance["source_end_ms"], "user.end", utterance, 0)

    def start_video_clock(self, received_ms: float, message: dict[str, Any], window_epoch: int) -> None:
        """Translate the whole frozen video schedule once; never catch up in a burst."""
        if self.video_origin_ms is not None:
            return
        self.video_trigger_occurrences += 1
        rule = self.video_start_trigger
        assert rule is not None
        if self.video_trigger_occurrences != rule["occurrence"]:
            return
        handled_ms = self.elapsed()
        self.video_requested_origin_ms = received_ms + rule["delay_ms"]
        self.video_origin_ms = max(self.video_requested_origin_ms, handled_ms)
        self.video_start_window_epoch = window_epoch
        self.record("video.clock_started", trigger_event=rule["event"],
                    trigger_occurrence=self.video_trigger_occurrences, trigger_item_id=message.get("item_id"),
                    trigger_received_ms=received_ms, trigger_handled_ms=handled_ms,
                    trigger_window_epoch=window_epoch,
                    requested_video_origin_ms=self.video_requested_origin_ms,
                    video_origin_ms=self.video_origin_ms,
                    origin_lateness_ms=self.video_origin_ms - self.video_requested_origin_ms,
                    frame_indices=[frame["index"] for frame in self.plan["frames"]],
                    video_pacing_reference="local_socket_write_start",
                    timing_semantics="relative video schedule; independent audio source clock; local receipt is not remote media receipt")
        self.video_pending_frames = sorted((dict(frame) for frame in self.plan["frames"]),
                                           key=lambda frame: (frame["scheduled_ms"], frame["index"]))
        self.schedule_next_video_frame()

    def schedule_next_video_frame(self) -> None:
        if not self.video_pending_frames:
            return
        frame = self.video_pending_frames[0]
        assert self.video_origin_ms is not None and self.video_requested_origin_ms is not None
        realized_due = self.video_origin_ms + frame["scheduled_ms"]
        when = realized_due
        if self.video_last_relative_scheduled_ms is not None:
            gap = max(0.0, frame["scheduled_ms"] - self.video_last_relative_scheduled_ms)
            # Bound actual write starts; the preceding awaited write already prevents overlap.
            when = max(when, self.video_last_send_started_ms + gap)
        if when > realized_due:
            self.record("video.pacing_deferred", frame_index=frame["index"],
                        requested_video_origin_ms=self.video_requested_origin_ms,
                        video_origin_ms=self.video_origin_ms,
                        relative_scheduled_ms=frame["scheduled_ms"],
                        nominal_absolute_due_ms=self.video_requested_origin_ms + frame["scheduled_ms"],
                        realized_absolute_due_ms=realized_due,
                        next_attempt_ms=when, pacing_delay_ms=when - realized_due,
                        pacing_reference="local_socket_write_start",
                        previous_client_send_started_ms=self.video_last_send_started_ms,
                        previous_client_send_completed_ms=self.video_last_send_completed_ms)
        self.schedule(when, "video.send", dict(frame), 3)

    def capture(self, packet: dict[str, Any]) -> None:
        start, count = packet["start_sample"], packet["sample_count"]
        end = start + count
        samples = np.zeros(count, dtype=np.int32)
        base = self.track[start:min(end, len(self.track))]
        samples[:len(base)] = base
        for utterance in self.utterances:
            if not (utterance.get("trigger") or utterance.get("after")) or not utterance["fired"]:
                continue
            offset = round(utterance["source_start_ms"] * INPUT_RATE / 1000)
            low, high = max(start, offset), min(end, offset + len(utterance["samples"]))
            if high > low:
                samples[low - start:high - start] += utterance["samples"][low - offset:high - offset].astype(np.int32)
        clipped = int(np.count_nonzero((samples < -32768) | (samples > 32767)))
        if clipped:
            self.record("input.mix_clipped", source_start_ms=packet["source_start_ms"], sample_count=clipped)
        packet["pcm"] = np.clip(samples, -32768, 32767).astype("<i2").tobytes()
        self.captured_samples = max(self.captured_samples, end)
        if packet["scheduled_ms"] < packet["source_end_ms"]:
            raise _RuntimeInvalid("Audio delivery is scheduled before the end of capture")
        self.previous_audio_delivery = max(self.previous_audio_delivery, packet["scheduled_ms"])
        self.schedule(self.origin_ms + packet["scheduled_ms"], "audio.send", packet, 2)
        if end >= len(self.track) and self.manual_commit_policy != "after_required_media":
            # Keep one continuous microphone clock during model output and delayed triggers.
            config = self.plan["transport"]["audio"]
            next_count = round(config.get("chunk_ms", 100) * INPUT_RATE / 1000)
            source_end = (end + next_count) * 1000 / INPUT_RATE
            delay = float(config.get("delay_ms", 0))
            jitter = float(config.get("jitter_ms", 0))
            for burst in config.get("bursts", []):
                if burst["start_ms"] <= end * 1000 / INPUT_RATE < burst["end_ms"]:
                    delay += float(burst["delay_ms"])
            scheduled = max(source_end, source_end + delay + self.extension_random.uniform(-jitter, jitter))
            if config.get("preserve_order", True):
                scheduled = max(scheduled, self.previous_audio_delivery)
            extension = {"index": packet["index"] + 1, "source_start_ms": end * 1000 / INPUT_RATE,
                         "source_end_ms": source_end, "start_sample": end, "sample_count": next_count,
                         "scheduled_ms": scheduled}
            self.schedule(self.origin_ms + source_end, "audio.capture", extension, 2)

    async def deliver_audio(self, packet: dict[str, Any]) -> None:
        if self.manual_commit_policy == "after_required_media" and self.manual_commit_sent_ms is not None:
            raise _RuntimeInvalid("Cannot append audio after the all-media manual commit")
        intersected = [u for u in self.utterances if u["fired"] and u["source_start_ms"] < packet["source_end_ms"]
                       and u["source_end_ms"] > packet["source_start_ms"]]
        for utterance in intersected:
            if utterance["first_client_send_ms"] is not None:
                continue
            if utterance.get("cancel_policy", "none") == "client_cancel":
                if self.active:
                    response_id = max(self.active, key=lambda rid: self.responses[rid]["index"])
                    self.responses[response_id]["client_cancel_requested_ms"] = self.elapsed()
                    await self.send("response.cancel")
                    self.record("client.cancel_policy_applied", utterance_id=utterance["id"],
                                response_id=response_id, policy="client_explicit_at_first_audio_delivery")
                else:
                    self.record("client.cancel_policy_skipped", utterance_id=utterance["id"], reason="no_active_response")
            if utterance.get("clear_playback", False):
                self.playback.clear(self.elapsed(), reason=f"explicit_utterance:{utterance['id']}")
        wire = json.dumps(event("input_audio_buffer.append", audio=base64.b64encode(packet["pcm"]).decode("ascii")))
        send_epoch = self.vad_image_window_epoch
        send_started = self.elapsed()
        self.record("client.media_send_started", t_ms=send_started, media_type="audio", packet_index=packet["index"],
                    window_epoch=send_epoch, client_send_started_ms=send_started, timing_semantics="socket_write_started_not_remote_ack")
        await self.ws.send(wire)
        now = self.elapsed()
        if self.vad_image_window_open and self.vad_image_window_epoch == send_epoch:
            self.vad_image_audio_epoch = send_epoch
        self.sent_audio_chunks += 1
        self.sent_required_audio_end = max(self.sent_required_audio_end, packet["source_end_ms"])
        self.record("client.input_audio_buffer.append", t_ms=now, packet_index=packet["index"],
                    source_start_ms=packet["source_start_ms"], source_end_ms=packet["source_end_ms"],
                    scheduled_delivery_ms=packet["scheduled_ms"], client_send_ms=now,
                    client_send_started_ms=send_started, client_send_completed_ms=now,
                    client_send_duration_ms=now - send_started,
                    client_send_source_clock_ms=now - self.origin_ms, sample_count=packet["sample_count"],
                    utterance_ids=[u["id"] for u in intersected])
        completed = []
        for utterance in intersected:
            if utterance["first_client_send_ms"] is None:
                utterance["first_client_send_ms"] = now
                self.record("user.first_audio_client_send", t_ms=now, utterance_id=utterance["id"],
                            source_start_ms=utterance["source_start_ms"], cancel_policy=utterance.get("cancel_policy", "none"))
            utterance["last_client_send_ms"] = now
            # Source-order preservation is configurable. Do not commit early if a
            # jittered final speech chunk overtakes an earlier speech chunk.
            low = max(round(utterance["source_start_ms"] * INPUT_RATE / 1000), packet["start_sample"])
            high = min(round(utterance["source_start_ms"] * INPUT_RATE / 1000) + len(utterance["samples"]),
                       packet["start_sample"] + packet["sample_count"])
            utterance["delivered_ranges"].append((low, high))
            delivered_samples = sum(high - low for low, high in utterance["delivered_ranges"])
            if delivered_samples >= len(utterance["samples"]) and not utterance["delivery_complete"]:
                utterance["delivery_complete"] = True
                self.record("user.audio_delivery_complete", t_ms=now, utterance_id=utterance["id"])
                if utterance.get("commit", False):
                    completed.append(utterance["id"])
        if completed and self.mode == "manual":
            if self.manual_commit_policy == "after_required_media":
                self.manual_commit_utterance_ids.extend(completed)
                self.record("manual.commit_waiting_for_media", utterance_ids=completed,
                            capture_end_ms=packet["source_end_ms"], required_end_ms=self.required_end_ms,
                            sent_video_frames=self.sent_video_frames, required_video_frames=len(self.plan["frames"]),
                            manual_commit_policy=self.manual_commit_policy)
            else:
                self.pending_commits.append(completed)
                await self.send("input_audio_buffer.commit")
                self.record("manual.commit_requested", utterance_ids=completed,
                            capture_end_ms=packet["source_end_ms"], turn_taking_attribution="client_manual")
        if self.deferred_frames:
            frames, self.deferred_frames = self.deferred_frames, []
            for frame in frames:
                await self.deliver_video(frame)
        await self.maybe_commit_required_media()

    async def deliver_video(self, frame: dict[str, Any]) -> None:
        if self.manual_commit_policy == "after_required_media" and self.manual_commit_sent_ms is not None:
            raise _RuntimeInvalid("Cannot append video after the all-media manual commit")
        if (self.vad_image_guard and "_vad_deferred_epoch" in frame
                and frame["_vad_deferred_epoch"] != self.vad_image_window_epoch):
            self.reject_vad_image(frame, "window_changed_while_awaiting_audio", send_epoch=frame["_vad_deferred_epoch"])
        if self.vad_image_guard and not self.vad_image_window_open:
            self.reject_vad_image(frame, "window_closed_before_send")
        if (self.video_start_trigger is not None and self.vad_image_guard
                and self.video_start_window_epoch != self.vad_image_window_epoch):
            self.reject_vad_image(frame, "video_start_window_changed", send_epoch=self.video_start_window_epoch)
        if not self.sent_audio_chunks or (self.vad_image_guard and self.vad_image_audio_epoch != self.vad_image_window_epoch):
            self.deferred_frames.append({**frame, "_vad_deferred_epoch": self.vad_image_window_epoch}
                                        if self.vad_image_guard else frame)
            self.record("video.awaiting_audio_prerequisite", frame_index=frame["index"], scheduled_delivery_ms=frame["scheduled_ms"],
                        vad_image_policy=self.vad_image_policy, window_epoch=self.vad_image_window_epoch)
            return
        if self.video_start_trigger is not None:
            if self.video_origin_ms is None:
                raise _RuntimeInvalid("Required video start trigger has not been observed")
            if not self.video_pending_frames or frame["index"] != self.video_pending_frames[0]["index"]:
                raise _RuntimeInvalid("Event-clock video frame is not the next required scheduled frame")
        wire = json.dumps(event("input_image_buffer.append", image=self.frames[frame["index"]]))
        send_epoch = self.vad_image_window_epoch
        send_started = self.elapsed()
        self.record("client.media_send_started", t_ms=send_started, media_type="video", frame_index=frame["index"],
                    window_epoch=send_epoch, client_send_started_ms=send_started, timing_semantics="socket_write_started_not_remote_ack")
        await self.ws.send(wire)
        now = self.elapsed()
        self.sent_video_frames += 1
        if self.video_start_trigger is not None:
            self.video_last_send_started_ms = send_started
            self.video_last_send_completed_ms = now
            self.video_last_relative_scheduled_ms = frame["scheduled_ms"]
        self.record("client.input_image_buffer.append", t_ms=now, frame_index=frame["index"],
                    source_ms=frame["source_ms"], evidence_source_ms=frame.get("evidence_source_ms", frame["source_ms"]),
                    scheduled_delivery_ms=frame["scheduled_ms"], client_send_ms=now,
                    client_send_started_ms=send_started, client_send_completed_ms=now,
                    client_send_duration_ms=now - send_started,
                    client_send_source_clock_ms=now - self.origin_ms,
                    **({"video_origin_ms": self.video_origin_ms,
                        "requested_video_origin_ms": self.video_requested_origin_ms,
                        "video_relative_send_ms": now - self.video_origin_ms,
                        "video_relative_scheduled_ms": frame["scheduled_ms"],
                        "nominal_absolute_due_ms": self.video_requested_origin_ms + frame["scheduled_ms"],
                        "realized_absolute_due_ms": self.video_origin_ms + frame["scheduled_ms"]}
                       if self.video_start_trigger is not None else {}))
        if self.vad_image_guard and (not self.vad_image_window_open or self.vad_image_window_epoch != send_epoch):
            self.reject_vad_image(frame, "window_changed_during_local_send", send_epoch=send_epoch)
        if self.video_start_trigger is not None:
            self.video_pending_frames.pop(0)
            self.schedule_next_video_frame()
        await self.maybe_commit_required_media()

    async def maybe_commit_required_media(self) -> None:
        if (self.manual_commit_policy != "after_required_media" or self.manual_commit_sent_ms is not None
                or not self.manual_commit_utterance_ids or not self.required_media_delivered()
                or not all(u["fired"] and u["delivery_complete"] for u in self.utterances)
                or self.elapsed() < self.origin_ms + self.required_end_ms):
            return
        ids = list(self.manual_commit_utterance_ids)
        self.record("manual.required_media_complete", utterance_ids=ids,
                    sent_audio_chunks=self.sent_audio_chunks, sent_video_frames=self.sent_video_frames,
                    required_end_ms=self.required_end_ms, manual_commit_policy=self.manual_commit_policy)
        # Closing input before awaiting the socket write also forbids any later
        # appends while the commit acknowledgment or response is outstanding.
        self.manual_commit_sent_ms = self.elapsed()
        self.pending_commits.append(ids)
        await self.send("input_audio_buffer.commit")
        # Retain the earlier value as an input-closed flag during the write,
        # then give the response its full grace after the write completes.
        self.manual_commit_sent_ms = self.elapsed()
        self.record("manual.commit_requested", utterance_ids=ids, capture_end_ms=self.sent_required_audio_end,
                    manual_commit_policy=self.manual_commit_policy, turn_taking_attribution="client_manual")

    def response_observation_windows(self, now: float) -> list[dict[str, Any]]:
        """Give delivered primary inputs their own bounded response opportunity."""
        windows = []
        primary = [u for u in self.utterances if u.get("role", "user") == "user"]
        for utterance in primary:
            if (not utterance["fired"] or not utterance["delivery_complete"]
                    or utterance.get("last_client_send_ms") is None
                    or not (utterance.get("trigger") or utterance.get("after")
                            or utterance.get("expects_response") is not None)):
                continue
            delivered = utterance["last_client_send_ms"]
            opportunity = delivered
            if self.manual_commit_policy == "after_required_media" and utterance.get("expects_response") is True:
                opportunity = (max(delivered, self.manual_commit_sent_ms)
                               if self.manual_commit_sent_ms is not None else None)
            # A later primary turn owns responses created after that turn starts.
            # Background competitors neither claim responses nor reset this clock.
            later_starts = [u["first_client_send_ms"] for u in primary
                            if u is not utterance and u.get("first_client_send_ms") is not None
                            and u["first_client_send_ms"] > delivered]
            until = min(later_starts) if later_starts else None
            candidates = [row for row in self.responses.values()
                          if opportunity is not None and row.get("created_event_observed") is True
                          and row["created_received_ms"] >= opportunity
                          and (until is None or row["created_received_ms"] < until)]
            terminal = bool(candidates) and all(row.get("done_received_ms") is not None for row in candidates)
            closed_ms = max(row["done_received_ms"] for row in candidates) if terminal else None
            deadline = None if opportunity is None else opportunity + self.response_grace_s * 1000
            silence_ready = delivered + self.plan["session"].get("silence_duration_ms", 500) + self.settle_ms
            if until is not None:
                silence_ready = min(silence_ready, until)
            if terminal:
                ready = now >= closed_ms + self.settle_ms
            elif not candidates and utterance.get("expects_response") is False:
                ready = now >= silence_ready
            else:
                ready = (deadline is not None and now >= deadline and not candidates
                         and utterance.get("expects_response") is not True)
            windows.append({"utterance_id": utterance["id"], "expects_response": utterance.get("expects_response"),
                            "delivery_complete_ms": delivered, "response_opportunity_started_ms": opportunity,
                            "deadline_ms": deadline, "silence_or_supersession_ready_ms": silence_ready,
                            "next_primary_start_ms": until,
                            "candidate_response_ids": [row["response_id"] for row in candidates],
                            "all_candidates_terminal": terminal, "terminal_received_ms": closed_ms,
                            "observation_satisfied": ready})
        return windows

    def check_response_observation(self, now: float) -> None:
        # An unacknowledged manual commit is still a protocol prerequisite,
        # not a model response opportunity. Preserve its exact timeout below.
        if self.pending_commits:
            return
        for window in self.response_observation_windows(now):
            if (getattr(self, "video_start_trigger", None) is not None and self.sent_video_frames < len(self.plan["frames"])
                    and window["deadline_ms"] is not None and now >= window["deadline_ms"]):
                raise _RuntimeInvalid("Response observation expired before required event-clock video input completed")
            if (window["deadline_ms"] is not None and now >= window["deadline_ms"] and not window["all_candidates_terminal"]
                    and (window["expects_response"] is True or window["candidate_response_ids"])):
                kind = "scenario_unfulfilled" if window["candidate_response_ids"] else "model_no_response"
                raise _ScenarioOutcome(kind, f"Response observation deadline reached after delivered primary utterance {window['utterance_id']!r}")

    def finished(self, now: float) -> bool:
        if self.manual_commit_policy == "after_required_media" and self.manual_commit_sent_ms is None:
            return False
        if not all(u["fired"] and u["delivery_complete"] for u in self.utterances):
            return False
        if self.active or self.request_pending or self.pending_commits or self.ready_responses:
            return False
        if not self.required_media_delivered():
            return False
        if any(not window["observation_satisfied"] for window in self.response_observation_windows(now)):
            return False
        source_now = now - self.origin_ms
        return (source_now >= self.required_end_ms and self.sent_required_audio_end >= self.required_end_ms
                and now >= self.playback.tail_ms and now - max(self.last_server_ms, self.origin_ms + self.required_end_ms) >= self.settle_ms)

    def required_media_delivered(self) -> bool:
        return (self.sent_video_frames == len(self.plan["frames"])
                and self.sent_required_audio_end >= self.required_end_ms
                and not any(kind in {"audio.capture", "audio.send"} and packet["source_start_ms"] < self.required_end_ms
                            for _, _, _, kind, packet in self.heap))

    def observation_deadline_ms(self) -> float:
        end = self.origin_ms + self.required_end_ms
        if self.manual_commit_policy == "after_required_media" and self.manual_commit_sent_ms is not None:
            end = max(end, self.manual_commit_sent_ms)
        for utterance in self.utterances:
            rule = utterance.get("trigger")
            if utterance["fired"] or not rule or rule["event"] != "response.playback_finished":
                continue
            for row in self.responses.values():
                if self.trigger_eligibility(rule, row)[0] is None:
                    finish = self.playback.expected_finish_ms(row["response_id"])
                    if finish is not None:
                        end = max(end, finish)
        return max([end + self.response_grace_s * 1000,
                    *(window["deadline_ms"] for window in self.response_observation_windows(self.elapsed())
                      if window["deadline_ms"] is not None)])

    async def loop(self) -> None:
        while True:
            while not self.incoming.empty():
                await self.handle(*self.incoming.get_nowait())
            now = self.elapsed()
            self.playback.advance(now)
            self.check_response_observation(now)
            if self.finished(now):
                output_observed = any(row["audio_samples"] or row["text"] for row in self.responses.values())
                if output_observed:
                    return
                if self.responses or now - self.origin_ms >= self.required_end_ms + self.response_grace_s * 1000:
                    raise _ScenarioOutcome("model_no_response", "Input completed but no model audio or text was observed")
            if now - self.origin_ms >= self.max_duration_s * 1000:
                if any(not window["observation_satisfied"]
                       and (window["deadline_ms"] is None or now < window["deadline_ms"])
                       for window in self.response_observation_windows(now)):
                    raise _RuntimeInvalid("Maximum session duration truncated a primary input response observation window")
                if all(u["delivery_complete"] for u in self.utterances if u["fired"]) and self.required_media_delivered():
                    raise _ScenarioOutcome("scenario_unfulfilled", "Maximum observation duration reached with pending model response or trigger")
                raise _RuntimeInvalid("Maximum session duration reached before scheduled input could complete")
            # A missing server response or missing trigger must remain visible as an incomplete run.
            if now > self.observation_deadline_ms() and (
                self.active or self.request_pending or self.pending_commits or self.ready_responses
                or any(not u["fired"] for u in self.utterances)
            ):
                if self.pending_commits:
                    raise TimeoutError("Provider did not acknowledge an explicit manual commit")
                observed = any(row["audio_samples"] or row["text"] for row in self.responses.values())
                kind = "scenario_unfulfilled" if observed or any(not u["fired"] for u in self.utterances) else "model_no_response"
                raise _ScenarioOutcome(kind, "Response/trigger observation deadline reached")
            if self.heap and self.heap[0][0] <= now:
                _, _, _, kind, data = heapq.heappop(self.heap)
                if kind == "audio.capture":
                    self.capture(data)
                elif kind == "audio.send":
                    await self.deliver_audio(data)
                elif kind == "video.send":
                    await self.deliver_video(data)
                elif kind == "playback.advance":
                    self.playback.advance(now)
                else:
                    self.record(kind, utterance_id=data["id"], source_start_ms=data["source_start_ms"],
                                source_end_ms=data["source_end_ms"], role=data.get("role", "user"))
                    if kind == "user.end":
                        self.after_speech_ended(data)
                continue
            wait_ms = min(20.0, max(0.1, self.heap[0][0] - now)) if self.heap else 20.0
            try:
                incoming = await asyncio.wait_for(self.incoming.get(), wait_ms / 1000)
            except TimeoutError:
                continue
            await self.handle(*incoming)

    async def run(self) -> dict[str, Any]:
        failure = None
        failure_kind = None
        protocol_success = True
        cleanup_errors = []
        self.receiver = asyncio.create_task(self.receive(), name="timeline-v3-receiver")
        try:
            self.record("runtime.started", version=3, turn_detection=self.mode,
                        timing_semantics="client_send is not server_receive; output_received is not server generation time")
            await self.wait_event("session.created")
            detection = None
            if self.mode == "server_vad":
                detection = {"type": "server_vad", "threshold": self.plan["session"].get("vad_threshold", 0.5),
                             "prefix_padding_ms": self.plan["session"].get("prefix_padding_ms", 300),
                             "silence_duration_ms": self.plan["session"].get("silence_duration_ms", 500)}
            await self.send("session.update", session={
                "modalities": ["text", "audio"], "voice": self.plan["session"].get("voice", "Tina"),
                "instructions": self.plan["instructions"], "turn_detection": detection,
                "input_audio_transcription": {} if self.input_transcription else None,
                **self.requested_generation_settings,
            })
            await self.wait_event("session.updated")
            self.record("session.protocol_policy", requested_turn_detection=detection,
                        manual_commit_policy=self.manual_commit_policy,
                        vad_image_policy=self.vad_image_policy,
                        vad_image_window_semantics="initial_precommit_then_received_speech_windows" if self.vad_image_guard else "legacy_continuous",
                        input_transcription_enabled=self.input_transcription,
                        effective_turn_detection=self.effective_turn_detection,
                        turn_detection_observation=self.turn_detection_observation,
                        turn_detection_source_event=self.turn_detection_source_event,
                        requested_generation_settings=self.requested_generation_settings,
                        reported_generation_settings=self.reported_generation_settings,
                        generation_settings_source_event=self.generation_settings_source_event,
                        clear_playback_on_server_cancel=self.clear_on_server_cancel,
                        turn_taking_attribution="provider_acoustic_vad" if self.mode == "server_vad" else "client_manual")
            self.initialize_schedule()
            await self.loop()
        except (Exception, asyncio.CancelledError) as error:
            failure = {"type": type(error).__name__, "message": self.safe_error(str(error))}
            if isinstance(error, _ScenarioOutcome):
                failure_kind = error.failure_kind
                self.record("scenario.unfulfilled", failure_kind=failure_kind, original_error=failure)
            else:
                protocol_success = False
                failure_kind = "runtime_invalid" if isinstance(error, (_RuntimeInvalid, asyncio.CancelledError)) else "protocol_error"
                details = _connection_failure_details(error)
                self.record("runtime.failed", failure_kind=failure_kind, original_error=failure,
                            **({"connection_failure_details": details} if details is not None else {}))
        finally:
            try:
                await asyncio.wait_for(self.send("session.finish"), min(self.open_timeout_s, 2.0))
            except Exception as error:
                cleanup_errors.append({"type": type(error).__name__, "message": self.safe_error(str(error))})
                protocol_success = False
                if failure_kind is None:
                    failure_kind = "protocol_error"
                self.record("runtime.cleanup_failed", cleanup_error=cleanup_errors[-1])
            self.receiver.cancel()
            await asyncio.gather(self.receiver, return_exceptions=True)
        now = self.elapsed()
        for u in self.utterances:
            rule = u.get("trigger")
            if rule and not u["fired"]:
                anchor = next((a for a in self.utterances if a["id"] == rule.get("after_speech_id")), None)
                self.record("trigger.unfulfilled", t_ms=now, utterance_id=u["id"], trigger=rule,
                            reason="no_eligible_response_event_observed", after_speech_id=rule.get("after_speech_id"),
                            anchor_fired=anchor["fired"] if anchor else None,
                            anchor_delivery_complete=anchor["delivery_complete"] if anchor else None,
                            anchor_last_client_send_ms=anchor["last_client_send_ms"] if anchor else None)
        self.playback.on_started = None  # Rendering a finished/failed run cannot fire new inputs.
        self.playback.on_finished = None
        playback = self.playback.render(self.output / "simulated-playback.wav", now)
        rows = []
        for row in self.responses.values():
            path = self.output / "responses" / f"response-{row['index']:03d}.wav"
            _wav(path, bytes(self.output_pcm[row["response_id"]]), OUTPUT_RATE)
            intervals = [i for i in playback["intervals"] if i["response_id"] == row["response_id"]]
            rows.append({**row, "audio_wav": str(path), "received_audio_ms": row["audio_samples"] * 1000 / OUTPUT_RATE,
                         "simulated_played_audio_ms": sum(i["sample_count"] for i in intervals) * 1000 / OUTPUT_RATE,
                         "simulated_first_playback_ms": min((i["start_ms"] for i in intervals), default=None),
                         "simulated_last_playback_ms": max((i["end_ms"] for i in intervals), default=None)})
        result = self.safe({
            "version": 3, "id": self.plan.get("id"), "seed": self.plan.get("seed"),
            "success": failure is None and not cleanup_errors, "protocol_success": protocol_success,
            "scenario_complete": failure is None, "failure_kind": failure_kind, "error": failure,
            "missing_triggers": [u["id"] for u in self.utterances if (u.get("trigger") or u.get("after")) and not u["fired"]],
            "input_complete": self.required_media_delivered() and all(u["fired"] and u["delivery_complete"] for u in self.utterances),
            "output_observed": any(row["audio_samples"] or row["text"] for row in self.responses.values()),
            "transport": self.plan["transport"], "requested_session": self.plan["session"],
            "input_transcription_enabled": self.input_transcription,
            "instructions_sha256": hashlib.sha256(self.plan["instructions"].encode()).hexdigest(),
            "cleanup_errors": cleanup_errors, "session_id": self.session_id, "duration_ms": now,
            "source_origin_ms": self.origin_ms, "turn_detection": self.mode,
            **({"video_start_trigger": self.video_start_trigger,
                "video_origin_ms": self.video_origin_ms,
                "requested_video_origin_ms": self.video_requested_origin_ms}
               if self.video_start_trigger is not None else {}),
            "manual_commit_policy": self.manual_commit_policy,
            "effective_turn_detection": self.effective_turn_detection,
            "turn_detection_observation": self.turn_detection_observation,
            "turn_detection_source_event": self.turn_detection_source_event,
            "requested_generation_settings": self.requested_generation_settings,
            "reported_generation_settings": self.reported_generation_settings,
            "generation_settings_source_event": self.generation_settings_source_event,
            "turn_taking_attribution": "provider_acoustic_vad" if self.mode == "server_vad" else "client_manual",
            "semantic_correctness": None, "input_audio_chunks": self.sent_audio_chunks,
            "input_video_frames": self.sent_video_frames, "responses": rows,
            "utterances": [{k: v for k, v in u.items() if k not in {"samples", "delivered_ranges"}} for u in self.utterances],
            "input_transcripts": self.user_transcripts, "playback": playback,
            "response_observation_windows": self.response_observation_windows(now),
            "events": self.events, "events_file": str(self.output / "events.jsonl"),
            "limitations": ["Socket-send timestamps do not measure model receive time.",
                            "Playback is simulated; no speaker device was used.",
                            "Client response.cancel is an explicit intervention, not model interruption competence.",
                            "Server VAD includes provider acoustic turn-taking policy.",
                            "Clearing local playback does not truncate provider conversation history."]})
        (self.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.log.close()
        return result
