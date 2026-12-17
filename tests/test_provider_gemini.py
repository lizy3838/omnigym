"""No-network tests for the Gemini wire and evidence mapping contract."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from websockets.exceptions import ConnectionClosedOK

from omnigym.providers.gemini import ENDPOINT, GeminiConnect, GeminiSocket, GeminiTransportError


KEY = "offline-test-credential-do-not-log"


class FakeSocket:
    def __init__(self, messages=()):
        self.messages = asyncio.Queue()
        for message in messages:
            self.messages.put_nowait(json.dumps(message))
        self.sent = []
        self.closed = False
        self.send_error = None

    async def send(self, value):
        if self.send_error:
            raise self.send_error
        self.sent.append(json.loads(value))

    async def recv(self):
        message = await self.messages.get()
        if isinstance(message, BaseException):
            raise message
        return message

    async def close(self):
        self.closed = True


class FakeContext:
    def __init__(self, socket, enter_error=None, exit_error=None):
        self.socket, self.enter_error, self.exit_error = socket, enter_error, exit_error

    async def __aenter__(self):
        if self.enter_error:
            raise self.enter_error
        return self.socket

    async def __aexit__(self, *args):
        await self.socket.close()
        if self.exit_error:
            raise self.exit_error
        return False


class GeminiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name)
        self.raw = FakeSocket()
        self.socket = GeminiSocket(self.raw, self.output, "custom-live", KEY)

    def tearDown(self):
        self.socket.close_logs()
        self.temp.cleanup()

    async def setup_session(self):
        await self.socket.send(json.dumps({"type": "session.update", "session": {
            "instructions": "historical instruction", "voice": "Tina",
            "turn_detection": {"type": "server_vad", "threshold": 0.5,
                               "prefix_padding_ms": 300, "silence_duration_ms": 500}}}))
        self.socket.process({"setupComplete": {}}, 3)
        self.socket.pending.clear()

    def drain(self):
        rows = [json.loads(row) for row in self.socket.pending]
        self.socket.pending.clear()
        return rows

    async def test_setup_is_native_vad_without_system_instruction(self):
        await self.setup_session()
        setup = self.raw.sent[0]["setup"]
        self.assertEqual(setup["model"], "models/custom-live")
        self.assertNotIn("systemInstruction", setup)
        self.assertEqual(setup["realtimeInputConfig"]["automaticActivityDetection"], {
            "disabled": False, "prefixPaddingMs": 300, "silenceDurationMs": 500})
        self.assertEqual(setup["contextWindowCompression"], {"slidingWindow": {}})
        self.assertEqual(setup["generationConfig"], {"responseModalities": ["AUDIO"]})
        self.assertIn("setup_mapping", (self.output / "gemini-wire-events.jsonl").read_text())

    async def test_setup_ack_does_not_forge_effective_vad_echo(self):
        self.socket.setup_sent = True
        self.socket.process({"setupComplete": {}}, 2)
        event = self.drain()[0]
        self.assertEqual(event["type"], "session.updated")
        self.assertNotIn("turn_detection", event["session"])
        self.assertFalse(event["session"]["configuration_echo_available"])

    async def test_media_bytes_preserved_and_frames_not_throttled(self):
        await self.setup_session()
        pcm = base64.b64encode(b"\x01\x00\x02\x00").decode()
        frame = base64.b64encode(b"jpeg-exact-frozen-bytes").decode()
        await self.socket.send(json.dumps({"type": "input_audio_buffer.append", "audio": pcm}))
        for _ in range(3):
            await self.socket.send(json.dumps({"type": "input_image_buffer.append", "image": frame}))
        self.assertEqual(self.raw.sent[1]["realtimeInput"]["audio"]["data"], pcm)
        self.assertEqual([row["realtimeInput"]["video"]["data"] for row in self.raw.sent[2:]], [frame] * 3)
        self.assertEqual(len(list((self.output / "gemini-wire-media").iterdir())), 2)

    async def test_no_media_before_ack_or_forced_commit_cancel(self):
        with self.assertRaises(ValueError):
            await self.socket.send('{"type":"input_audio_buffer.append","audio":"AAA="}')
        await self.setup_session()
        for kind in ("response.cancel", "input_audio_buffer.commit", "input_audio_buffer.clear", "response.create"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                await self.socket.send(json.dumps({"type": kind}))

    async def test_multipart_audio_and_transcript_same_event(self):
        pcm = base64.b64encode(b"\x01\x00" * 7).decode()
        content = {"outputTranscription": {"text": "hello"}, "modelTurn": {"parts": [
            {"text": "private reasoning", "thought": True},
            {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm}},
            {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm}}]}, "turnComplete": True}
        self.socket.process({"serverContent": content}, 7)
        rows = self.drain()
        self.assertEqual([row["type"] for row in rows], ["response.created", "response.audio_transcript.delta",
            "response.audio.delta", "response.audio.delta", "response.done"])
        self.assertTrue(rows[0]["_bridge"]["synthetic"])
        self.assertEqual(rows[-1]["response"]["status"], "completed")
        self.assertTrue(all(row["_bridge"]["source_wire_index"] == 7 for row in rows))
        self.assertNotIn("private reasoning", json.dumps(rows))

    async def test_interrupted_is_cancelled_without_duplicate_empty_turn(self):
        self.socket.process({"serverContent": {"outputTranscription": {"text": "partial"}}}, 1)
        self.socket.process({"serverContent": {"interrupted": True}}, 2)
        self.socket.process({"serverContent": {"turnComplete": True}}, 3)
        rows = self.drain()
        done = [row for row in rows if row["type"] == "response.done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "cancelled")
        self.assertEqual(done[0]["_bridge"]["source_event"], "serverContent.interrupted")
        self.socket.process({"serverContent": {"outputTranscription": {"text": "next"}, "turnComplete": True}}, 4)
        self.assertEqual(self.drain()[0]["response"]["id"], "gemini-observed-response-2")

    async def test_empty_turn_is_retained_not_invented_audio(self):
        self.socket.process({"serverContent": {"turnComplete": True}}, 1)
        rows = self.drain()
        self.assertEqual([row["type"] for row in rows], ["response.created", "response.done"])
        self.assertEqual(rows[-1]["response"]["output"][0]["content"][0]["transcript"], "")

    async def test_idle_interrupted_does_not_fabricate_response(self):
        self.socket.process({"serverContent": {"interrupted": True, "turnComplete": True}}, 1)
        self.assertEqual(self.drain(), [])

    async def test_extra_text_is_retained_separately_without_duplicate_transcript(self):
        self.socket.process({"serverContent": {"outputTranscription": {"text": "hello"},
            "modelTurn": {"parts": [{"text": "hello"}]}, "turnComplete": True}}, 1)
        rows = self.drain()
        self.assertEqual(rows[-1]["response"]["output"][0]["content"][0]["transcript"], "hello")
        self.assertEqual([row["text"] for row in rows if row["type"] == "gemini.model_text"], ["hello"])

    async def test_generation_complete_is_not_terminal(self):
        self.socket.process({"serverContent": {"generationComplete": True}}, 1)
        self.assertEqual(self.drain(), [])

    async def test_input_fragments_do_not_invent_vad_boundaries(self):
        self.socket.process({"serverContent": {"inputTranscription": {"text": "question"}}}, 5)
        rows = self.drain()
        self.assertEqual(len(rows), 1)
        self.assertNotIn("audio_start_ms", rows[0])
        self.assertEqual(rows[0]["provider_segment_finality"], "not reported; normalized fragment only")

    async def test_invalid_output_pcm_and_rate_rejected(self):
        for mime, data in (("audio/pcm;rate=16000", b"\x00\x00"), ("audio/pcm;rate=24000", b"\x01")):
            with self.subTest(mime=mime, bytes=len(data)), self.assertRaises(ValueError):
                self.socket.process({"serverContent": {"modelTurn": {"parts": [
                    {"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode()}}]}}}, 1)

    async def test_error_and_usage_raw_logs_are_redacted(self):
        self.raw.messages.put_nowait(json.dumps({"error": {"code": 403, "message": "bad " + KEY}}))
        row = json.loads(await self.socket.recv())
        self.assertEqual(row["type"], "error")
        self.assertNotIn(KEY, json.dumps(row))
        self.socket.process({"usageMetadata": {"totalTokenCount": 5}, "goAway": {"timeLeft": "5s"}}, 4)
        self.assertEqual([row["type"] for row in self.drain()], ["gemini.go_away", "gemini.usage"])
        self.assertNotIn(KEY, (self.output / "gemini-wire-events.jsonl").read_text())

    async def test_recv_transport_error_is_sanitized_no_retry(self):
        self.raw.messages.put_nowait(RuntimeError("closed at ?key=" + KEY))
        with self.assertRaises(GeminiTransportError) as caught:
            await self.socket.recv()
        self.assertNotIn(KEY, str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)
        self.assertTrue(self.raw.messages.empty())

    async def test_recv_cancellation_propagates(self):
        task = asyncio.create_task(self.socket.recv())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_failed_send_recorded_without_completion(self):
        await self.setup_session()
        self.raw.send_error = RuntimeError("denied " + KEY)
        with self.assertRaises(GeminiTransportError):
            await self.socket.send('{"type":"input_audio_buffer.append","audio":"AAA="}')
        rows = [json.loads(row) for row in (self.output / "gemini-wire-events.jsonl").read_text().splitlines()]
        self.assertEqual(rows[-1]["event"], "transport_error")
        self.assertEqual(rows[-2]["event"], "wire_send_attempt")

    async def test_raw_media_evidence_reconstructs_payload(self):
        original = b"\x01\x00" * 4
        data = base64.b64encode(original).decode()
        self.raw.messages.put_nowait(json.dumps({"serverContent": {"modelTurn": {"parts": [
            {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": data}}]}}}))
        await self.socket.recv()
        rows = [json.loads(row) for row in (self.output / "gemini-wire-events.jsonl").read_text().splitlines()]
        ref = rows[0]["message"]["serverContent"]["modelTurn"]["parts"][0]["inlineData"]["data"]
        self.assertEqual((self.output / ref["path"]).read_bytes(), original)
        self.assertEqual(ref["sha256"], hashlib.sha256(original).hexdigest())

    async def test_frozen_frames_reused_without_copy(self):
        original = b"already-frozen-frame"
        frame = self.output / "frozen-frame.jpg"
        frame.write_bytes(original)
        digest = hashlib.sha256(original).hexdigest()
        self.socket.input_frame_references[digest] = frame
        ref = self.socket.blob(base64.b64encode(original).decode(), "image/jpeg")
        self.assertEqual(ref["storage"], "frozen_input_frame")
        self.assertEqual(ref["path"], str(frame.resolve()))
        self.assertFalse(self.socket.cas_directory.exists())

    async def test_missing_frozen_frame_reference_fails_closed(self):
        original = b"missing-frozen-frame"
        digest = hashlib.sha256(original).hexdigest()
        self.socket.input_frame_references[digest] = self.output / "absent.jpg"
        with self.assertRaisesRegex(ValueError, "reference"):
            self.socket.compact({"mimeType": "image/jpeg", "data": base64.b64encode(original).decode()})

    async def test_standard_endpoint_uses_native_auth_and_single_connection(self):
        self.socket.close_logs()
        destination = self.output / "connector"
        connector = GeminiConnect(destination, "custom-live", KEY)
        calls = []
        raw = FakeSocket()
        def connect(*args, **kwargs):
            calls.append((args, kwargs))
            return FakeContext(raw)
        connector._connect = connect
        async with connector(additional_headers={"Authorization": "Bearer old"}) as socket:
            row = json.loads(await socket.recv())
            self.assertTrue(row["_bridge"]["synthetic"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(connector.connector_entries, 1)
        self.assertTrue(connector.transport_closed)
        self.assertEqual(calls[0][0], (ENDPOINT,))
        self.assertEqual(calls[0][1]["additional_headers"], {"x-goog-api-key": KEY})
        self.assertTrue(raw.closed)
        with self.assertRaises(RuntimeError):
            connector()
        self.assertNotIn(KEY, (destination / "gemini-wire-events.jsonl").read_text())

    async def test_private_endpoint_and_qualified_model(self):
        endpoint = "ws://example.invalid/live?version=1&token=private-route"
        for i, model in enumerate(("models/custom-live-1", "projects/demo/locations/test/models/custom-1")):
            with self.subTest(model=model):
                output = self.output / f"custom-{i}"
                connector = GeminiConnect(output, model, KEY)
                calls = []

                def connect(url, **options):
                    calls.append((url, options["additional_headers"]))
                    return FakeContext(self.raw)

                connector._connect = connect
                async with connector(endpoint) as socket:
                    await socket.recv()  # adapter session-created event
                    await socket.send(json.dumps({"type": "session.update", "session": {
                        "turn_detection": {"type": "server_vad"}}}))
                    self.raw.messages.put_nowait(json.dumps({"error": {"message": "rejected private-route"}}))
                    self.assertNotIn("private-route", await socket.recv())
                self.assertEqual(calls, [(endpoint, {"x-goog-api-key": KEY})])
                self.assertEqual(self.raw.sent[-1]["setup"]["model"], model)
                wire = (output / "gemini-wire-events.jsonl").read_text()
                self.assertNotIn("private-route", wire)
                self.assertIn(model, wire)

    async def test_iteration_yields_normalized_events_until_clean_close(self):
        await self.socket.send(json.dumps({"type": "session.update", "session": {
            "turn_detection": {"type": "server_vad"}}}))
        self.raw.messages.put_nowait(json.dumps({"setupComplete": {}}))
        self.raw.messages.put_nowait(ConnectionClosedOK(None, None))
        events = [json.loads(row)["type"] async for row in self.socket]
        self.assertEqual(events, ["session.updated"])

    async def test_connection_and_close_failures_are_sanitized(self):
        for phase in ("enter", "exit"):
            with self.subTest(phase=phase):
                connector = GeminiConnect(self.output / phase, "custom-live", KEY)
                error = RuntimeError("failed with route-token and " + KEY)
                connector._connect = lambda *args, **kwargs: FakeContext(
                    FakeSocket(), enter_error=error if phase == "enter" else None,
                    exit_error=error if phase == "exit" else None)
                with self.assertRaises(GeminiTransportError) as caught:
                    async with connector("wss://example.invalid/live?token=route-token"):
                        pass
                self.assertNotIn(KEY, str(caught.exception))
                self.assertNotIn("route-token", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
