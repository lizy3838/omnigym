from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from websockets.exceptions import ConnectionClosedOK


from omnigym.providers import glm

class FakeSocket:
    def __init__(self, incoming=()):
        self.incoming = list(incoming)
        self.sent, self.closes = [], []

    async def send(self, value):
        self.sent.append(json.loads(value))

    async def recv(self):
        return json.dumps(self.incoming.pop(0))

    async def close(self, **kwargs):
        self.closes.append(kwargs)


class FakeContext:
    def __init__(self, socket):
        self.socket = socket
        self.entries = self.exits = 0

    async def __aenter__(self):
        self.entries += 1
        return self.socket

    async def __aexit__(self, *args):
        self.exits += 1


class GlmTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.socket = FakeSocket()
        self.context = FakeContext(self.socket)
        self.calls = []

        def connector(url, **kwargs):
            self.calls.append((url, kwargs))
            return self.context

        self.factory = glm.GlmConnect(self.root / "wire", "custom-realtime-1", "secret-test-key",
            blob_root=self.root / "cas", connector=connector)

    def session(self):
        return {"type": "session.update", "session": {"modalities": ["text", "audio"],
            "voice": "Tina", "turn_detection": {"type": "server_vad", "threshold": 0.5,
                "prefix_padding_ms": 300, "silence_duration_ms": 500},
            "input_audio_transcription": {"model": "fixture-transcription"},
            "temperature": 0.7, "seed": 123}}

    def records(self):
        return [json.loads(line) for line in (self.root / "wire/wire-events.jsonl").read_text().splitlines()]

    async def test_session_mapping_differences_and_single_connection(self):
        async with self.factory(additional_headers={"Authorization": "other"}) as ws:
            await ws.send(json.dumps(self.session()))
        event = self.socket.sent[0]
        session = event["session"]
        self.assertEqual(session["model"], "custom-realtime-1")
        self.assertEqual(session["input_audio_format"], "pcm16")
        self.assertEqual(session["output_audio_format"], "pcm")
        self.assertEqual(session["beta_fields"]["chat_mode"], "video_passive")
        self.assertEqual(session["voice"], "tongtong")
        for field in ("seed", "input_audio_transcription", "instructions"):
            self.assertNotIn(field, session)
        self.assertEqual(session["turn_detection"], {"type": "server_vad", "create_response": True,
            "interrupt_response": True})
        self.assertEqual(self.calls[0][0], glm.ENDPOINT)
        self.assertEqual(self.calls[0][1]["additional_headers"], {"Authorization": "Bearer secret-test-key"})
        self.assertEqual(self.context.entries, 1)
        self.assertEqual(self.context.exits, 1)
        self.assertEqual(self.factory.connector_entries, 1)
        self.assertTrue(self.factory.transport_closed)
        self.assertEqual(self.factory.evidence_summary()["connector_entries"], 1)
        with self.assertRaises(RuntimeError):
            self.factory("wss://unused.invalid")
        with self.assertRaises(RuntimeError):
            await self.factory.__aenter__()
        raw = (self.root / "wire/wire-events.jsonl").read_text()
        self.assertNotIn("secret-test-key", raw)
        mapping = next(row for row in self.records() if row["kind"] == "adapter.session_mapping")
        self.assertEqual(mapping["omitted_engine_fields"]["seed"], 123)
        self.assertEqual(mapping["omitted_vad_fields"]["silence_duration_ms"], 500)

    async def test_private_endpoint_and_auditable_model(self):
        endpoint = "ws://example.invalid/live?version=1&token=private-route"
        async with self.factory(endpoint) as socket:
            await socket.send(json.dumps(self.session()))
            self.socket.incoming = [{"type": "error", "error": {"message": "rejected private-route"}}]
            await socket.recv()
        self.assertEqual(self.calls[0][0], endpoint)
        self.assertEqual(self.calls[0][1]["additional_headers"], {"Authorization": "Bearer secret-test-key"})
        self.assertEqual(self.socket.sent[0]["session"]["model"], "custom-realtime-1")
        self.assertEqual(self.records()[0]["model"], "custom-realtime-1")
        self.assertNotIn("private-route", (self.root / "wire/wire-events.jsonl").read_text())
        self.assertNotIn("private-route", self.factory.evidence_summary()["endpoint"])

    async def test_iteration_yields_normalized_events_until_clean_close(self):
        incoming = iter([json.dumps({"type": "response.created", "response": {"id": "r1"}})])

        async def recv():
            event = next(incoming, None)
            if event is None:
                raise ConnectionClosedOK(None, None)
            return event

        self.socket.recv = recv
        async with self.factory() as socket:
            events = [json.loads(row)["response"]["id"] async for row in socket]
        self.assertEqual(events, ["r1"])

    async def test_frames_preserved_and_referenced_without_copy(self):
        data = b"\xff\xd8frozen-frame\xff\xd9"
        encoded = base64.b64encode(data).decode()
        async with self.factory() as ws:
            await ws.send(json.dumps({"type": "input_image_buffer.append", "image": encoded}))
        self.assertEqual(self.socket.sent[0]["type"], "input_audio_buffer.append_video_frame")
        self.assertEqual(self.socket.sent[0]["video_frame"], encoded)
        self.assertNotIn("image", self.socket.sent[0])
        sent = next(row for row in self.records() if row["kind"] == "wire.send_started")
        blob = sent["actual_event"]["video_frame"]["$wire_blob"]
        self.assertEqual(blob["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(blob["storage"], "external_frozen_compiled_media")
        self.assertFalse((self.root / "cas").exists())

    async def test_pcm_exact_shared_cas_and_sends_not_deduplicated(self):
        data = b"\x00\x01" * 1600
        encoded = base64.b64encode(data).decode()
        async with self.factory() as ws:
            for _ in range(2):
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": encoded}))
        self.assertEqual(len(self.socket.sent), 2)
        self.assertEqual(self.socket.sent[0]["audio"], encoded)
        files = list((self.root / "cas").glob("*/*"))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].read_bytes(), data)

    async def test_provider_events_errors_and_audio_unchanged(self):
        audio = {"type": "response.audio.delta", "response_id": "native-response", "delta": base64.b64encode(b"\x01\x00" * 10).decode()}
        error = {"type": "error", "error": {"code": "provider_failure", "message": "provider detail"}}
        self.socket.incoming = [audio, error]
        async with self.factory() as ws:
            self.assertEqual(json.loads(await ws.recv()), audio)
            self.assertEqual(json.loads(await ws.recv()), error)
        records = [row for row in self.records() if row["kind"] == "wire.received"]
        self.assertEqual(records[1]["raw_event"], error)
        self.assertFalse(records[0]["synthetic_event"])
        blob = records[0]["raw_event"]["delta"]["$wire_blob"]
        self.assertEqual(base64.b64encode(Path(blob["path"]).read_bytes()).decode(), audio["delta"])

    async def test_local_finish_closes_without_wire_event_or_ack(self):
        async with self.factory() as ws:
            await ws.send(json.dumps({"type": "session.finish"}))
            with self.assertRaises(ValueError):
                await ws.send(json.dumps({"type": "response.cancel"}))
        self.assertEqual(self.socket.sent, [])
        self.assertEqual(len(self.socket.closes), 1)
        finish = next(row for row in self.records() if row["kind"] == "adapter.local_finish")
        self.assertFalse(finish["provider_event_sent"])
        self.assertFalse(finish["synthetic_server_ack"])

    async def test_reject_manual_and_system_injection(self):
        async with self.factory() as ws:
            for kind in ("input_audio_buffer.commit", "response.create", "conversation.item.create"):
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    await ws.send(json.dumps({"type": kind}))
            event = self.session()
            event["session"]["instructions"] = "Injected system prompt"
            with self.assertRaises(ValueError):
                await ws.send(json.dumps(event))
        self.assertEqual(self.socket.sent, [])

    async def test_malformed_media_and_output_format_rejected(self):
        async with self.factory() as ws:
            for event in ({"type": "input_audio_buffer.append", "audio": "AA=="},
                          {"type": "input_image_buffer.append", "image": "AA=="}):
                with self.subTest(event=event), self.assertRaises(ValueError):
                    await ws.send(json.dumps(event))
            self.socket.incoming = [{"type": "session.updated", "session": {"output_audio_format": "mp3"}}]
            with self.assertRaises(ValueError):
                await ws.recv()

    async def test_open_failure_not_retried_and_secret_redacted(self):
        class BrokenContext:
            async def __aenter__(self):
                raise RuntimeError("failed with secret-test-key and route-token")
        self.context = BrokenContext()
        with self.assertRaises(RuntimeError):
            async with self.factory("wss://example.invalid/live?token=route-token"):
                pass
        self.assertNotIn("route-token", str(self.records()))
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("secret-test-key", (self.root / "wire/wire-events.jsonl").read_text())
        self.assertEqual(self.records()[-1]["kind"], "connection.open_failed")

    async def test_send_failure_receipt_and_secret_redaction(self):
        async def fail(value):
            raise RuntimeError("failed with secret-test-key")
        self.socket.send = fail
        with self.assertRaises(RuntimeError):
            async with self.factory() as ws:
                await ws.send(json.dumps({"type": "response.cancel"}))
        rows = self.records()
        self.assertTrue(any(row["kind"] == "wire.send_failed" for row in rows))
        self.assertFalse(any(row["kind"] == "wire.send_completed" for row in rows))
        self.assertNotIn("secret-test-key", (self.root / "wire/wire-events.jsonl").read_text())

    def test_redirects_disabled(self):
        error = RuntimeError("redirect")
        connector = object.__new__(glm.SingleAttemptConnect)
        self.assertIs(connector.process_redirect(error), error)


if __name__ == "__main__":
    unittest.main()
