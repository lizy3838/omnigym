"""Scripted local peer for exercising the realtime scheduler and recording path."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
from pathlib import Path


class MockSocket:
    def __init__(self, script, *, model="scripted"):
        if isinstance(script, (str, Path)):
            script = json.loads(Path(script).read_text(encoding="utf-8"))
        if not isinstance(script, dict) or not isinstance(script.get("responses"), list):
            raise ValueError("A mock script must contain a responses list.")
        replies = script["responses"]
        if not all(isinstance(reply, dict) for reply in replies):
            raise ValueError("Each mock reply must be an object")
        self.named_replies = {}
        if any("utterance_id" in reply for reply in replies):
            for reply in replies:
                uid = reply.get("utterance_id")
                if not isinstance(uid, str) or not uid or uid in self.named_replies:
                    raise ValueError("Each named mock reply needs a unique utterance_id")
                self.named_replies[uid] = reply
        self.responses = iter(replies)
        self.turn = 0
        self.messages = asyncio.Queue()
        self._emit("session.created", session={"model": model})

    def _emit(self, kind, **fields):
        self.messages.put_nowait(json.dumps({"type": kind, **fields}))

    async def send(self, raw):
        message = json.loads(raw)
        if message["type"] == "session.update":
            self._emit("session.updated", session=message["session"])
        elif message["type"] == "input_audio_buffer.commit":
            self._emit("input_audio_buffer.committed", item_id=f"user-{self.turn + 1}")

    async def recv(self):
        return await self.messages.get()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.recv()

    def has_scripted_reply(self, utterance_id):
        """A named reply can deliberately react to an input that calls for silence."""
        return utterance_id in self.named_replies

    async def on_utterance_delivered(self, utterance_id):
        try:
            reply = self.named_replies[utterance_id] if self.named_replies else next(self.responses)
        except (KeyError, StopIteration):
            raise ValueError(f"Mock script lacks a reply for {utterance_id}") from None
        self.turn += 1
        text = reply["text"]
        ms = int(reply.get("audio_ms", 240))
        if not isinstance(text, str) or not 0 <= ms <= 60000:
            raise ValueError("A scripted reply requires text and 0..60000 ms of test audio.")
        rid = f"mock-response-{self.turn}"
        item = f"{rid}-audio"
        self._emit("response.created", response={"id":rid,"status":"in_progress"})
        if ms:
            rate = 24000
            pcm = b"".join(struct.pack("<h", round(1500 * math.cos(2*math.pi*440*i/rate)))
                           for i in range(round(ms*rate/1000)))
            self._emit("response.audio.delta", response_id=rid, item_id=item,
                       delta=base64.b64encode(pcm).decode("ascii"))
        self._emit("response.audio_transcript.done", response_id=rid, item_id=item, transcript=text)
        self._emit("response.done", response={"id":rid,"status":"completed",
                   "output":[{"id":item,"role":"assistant","status":"completed",
                              "content":[{"type":"audio","transcript":text}]}]})
        return rid
