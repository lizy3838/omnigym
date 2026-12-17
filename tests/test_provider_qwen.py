"""Native Qwen outbound bytes, inbound events and profile selection."""
import asyncio
import base64
import hashlib
import json

import pytest
from omnigym.providers import describe_config
from omnigym.providers.qwen import QwenConnect, QwenSocket, QwenWireLog
from omnigym.providers.qwen_lifecycle import EmptyTurnLifecycle


@pytest.mark.parametrize("model", ["demo-a", "custom-realtime"])
def test_native_roundtrip(model, tmp_path):
    config = describe_config("qwen", model=model)
    assert config["model"] == model and config["native_setup"]["session"]["voice"] == "Tina"
    assert config["network_connections"] == 0
    payload = b"\xff\xd8\xff\xd9"
    image = tmp_path/"frame.jpg"
    image.write_bytes(payload)
    refs = {hashlib.sha256(payload).hexdigest(): image}
    log = QwenWireLog(tmp_path, "fixture-credential", tmp_path/"media", refs)
    outbound = []
    response = {"type":"response.audio.delta", "response_id":"r1", "delta":"AQI="}
    class Peer:
        async def send(self, data):
            outbound.append(json.loads(data))
        async def recv(self):
            return json.dumps(response)
    socket = QwenSocket(Peer(), log)
    async def send():
        for message in (config["native_setup"], {"type":"input_audio_buffer.append","audio":"AQI="},
                        {"type":"input_image_buffer.append","image":base64.b64encode(payload).decode()}):
            await socket.send(json.dumps(message))
        return json.loads(await anext(aiter(socket)))
    assert asyncio.run(send()) == response
    log.close()
    assert outbound[1]["audio"] == "AQI="
    assert base64.b64decode(outbound[2]["image"]) == payload
    assert "fixture-credential" not in (tmp_path/"wire-events.jsonl").read_text()


def test_connector_uses_custom_model_and_exact_endpoint(tmp_path):
    endpoint = "wss://example.test/custom?version=1&signature=temporary-signature"
    native = json.dumps({"type": "response.audio_transcript.done", "response_id": "r1",
                         "transcript": "I see 1 dot."})
    calls = []

    class Connection:
        async def __aenter__(self):
            return self

        async def recv(self):
            return native

        async def __aexit__(self, *exc):
            return None

    def connect(url, **options):
        calls.append((url, options["additional_headers"]))
        return Connection()

    adapter = QwenConnect(tmp_path, "tenant/custom-model", "fixture-credential", connector=connect)
    headers = {"Authorization": "Bearer fixture-credential"}

    async def session():
        async with adapter(endpoint, additional_headers=headers) as socket:
            assert isinstance(socket, QwenSocket)
            assert await socket.recv() == native
            socket.log.record("connection.test_error", error=f"Unable to reach {endpoint}")

    asyncio.run(session())
    assert calls == [(endpoint, headers)]
    assert adapter.evidence_summary()["model"] == "tenant/custom-model"
    log = (tmp_path / "wire-events.jsonl").read_text()
    receipt = next(row for row in map(json.loads, log.splitlines()) if row["kind"] == "wire.received")
    assert receipt["raw_event"] == json.loads(native)
    assert receipt["wire_sha256"] == hashlib.sha256(native.encode()).hexdigest()
    assert "temporary-signature" not in log
    assert "fixture-credential" not in log


class RecordingHandler:
    def __init__(self):
        self.active = set()
        self.input_item_ids = set()
        self.responses = {}
        self.video_start_trigger = None
        self.events = []
        self.forwarded = []

    def record(self, kind, **fields):
        self.events.append((kind, fields))

    async def handle(self, now, message):
        self.forwarded.append((now, message))
        return "handled-by-normal-path"


class LifecycleProbe(EmptyTurnLifecycle, RecordingHandler):
    pass


def terminal_marker(**fields):
    event = {
        "event_id": "t1", "type": "response.audio_transcript.done",
        "item_id": "item-1", "output_index": 0, "content_index": 0,
        **fields,
    }
    if event["type"] == "response.audio_transcript.done":
        event.setdefault("transcript", "")
    return event


@pytest.mark.parametrize("event", [
    terminal_marker(response_id="known-response"),
    terminal_marker(transcript="Blue."),
    terminal_marker(type="response.audio.delta", delta="AQI="),
    terminal_marker(type="response.content_part.done", part={"type": "audio", "transcript": "Blue."}),
    {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}},
    {"type": "response.done", "response": {"id": "r1", "output": [], "status": "completed"}},
])
def test_qwen_passes_normal_events_through_unchanged(event):
    engine = LifecycleProbe()
    assert asyncio.run(engine.handle(250, event)) == "handled-by-normal-path"
    assert engine.forwarded[0][1] is event
    assert engine.events == []


@pytest.mark.parametrize("known", ["input", "active_response", "video_trigger"])
def test_qwen_does_not_intercept_owned_or_scheduled_markers(known):
    engine = LifecycleProbe()
    event = terminal_marker()
    if known == "input":
        engine.input_item_ids.add("item-1")
    elif known == "active_response":
        engine.active.add("r1")
    else:
        engine.video_start_trigger = {"event": event["type"]}
    assert asyncio.run(engine.handle(250, event)) == "handled-by-normal-path"
    assert engine.events == []


def test_isolated_empty_chain_does_not_create_a_response():
    engine = LifecycleProbe()
    transcript = terminal_marker()
    audio_end = {k: v for k, v in transcript.items() if k != "transcript"}
    audio_end.update(event_id="t2", type="response.audio.done")
    part_end = {**audio_end, "event_id": "t3", "type": "response.content_part.done",
                "part": {"type": "audio", "transcript": ""}}
    item = {"id": "item-1", "object": "realtime.item", "type": "message",
            "role": "assistant", "status": "completed", "content": [{"type": "audio"}]}
    item_end = {"event_id": "t4", "type": "response.output_item.done", "output_index": 0,
                "item": item}
    response_end = {"event_id": "t5", "type": "response.done", "response": {
        "object": "realtime.response", "status": "cancelled",
        "status_details": {"type": "cancelled", "reason": "turn_detected"},
        "output": [{**item, "status": "incomplete", "content": [{"type": "audio", "transcript": ""}]}],
    }}
    # A tail is meaningful only after the three matching empty markers.
    assert asyncio.run(LifecycleProbe().handle(200, response_end)) == "handled-by-normal-path"
    for now, event in enumerate((transcript, audio_end, part_end, item_end, response_end), 200):
        assert asyncio.run(engine.handle(now, event)) == event["type"]
    assert not engine.responses and not engine.forwarded
    receipts = [fields for kind, fields in engine.events if kind.startswith("qwen.")]
    assert [r["native_event"]["event_id"] for r in receipts] == ["t1", "t2", "t3", "t4", "t5"]
    assert all(r["response_id"] is None and r["scoreable_response"] is False for r in receipts)


@pytest.mark.parametrize(("requested", "native"), [
    ({}, {"model": "qwen3-asr-flash-realtime"}),
    ({"model": "private-asr"}, {"model": "private-asr"}),
    (None, None),
])
def test_transcription_uses_native_session_and_actual_wire_hash(tmp_path, requested, native):
    sent = []

    class Peer:
        async def send(self, wire):
            sent.append(wire)

    session = {"type": "session.update", "session": {"input_audio_transcription": requested}}
    log = QwenWireLog(tmp_path, "fixture-credential", tmp_path / "media", {})
    socket = QwenSocket(Peer(), log)
    asyncio.run(socket.send(json.dumps(session)))
    log.close()
    assert session["session"]["input_audio_transcription"] == requested
    event = json.loads(sent[0])
    assert event["session"]["input_audio_transcription"] == native
    receipt = next(row for row in map(json.loads, (tmp_path / "wire-events.jsonl").read_text().splitlines())
                   if row["kind"] == "wire.send_started")
    assert receipt["actual_event"] == event
    assert receipt["wire_sha256"] == hashlib.sha256(sent[0].encode()).hexdigest()
