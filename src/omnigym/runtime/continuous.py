"""Isolated v3 extension: continuous 1x source clocks and playback-bound completion."""
from __future__ import annotations

import asyncio
from collections import deque
from copy import deepcopy
import heapq
import json
import math


from . import stream as base



def validate_continuous_contract(plan, continuous):
    if continuous.get("schema_version") != 1 or continuous.get("mode") != "continuous_source_1x":
        raise ValueError("Unsupported continuous source contract")
    if continuous.get("source_clock_rate") != 1.0:
        raise ValueError("Continuous source clock must run at exactly 1x")
    for name in ("source_start_ms", "source_end_ms", "tail_ms"):
        value = continuous.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Invalid continuous contract field: " + name)
    duration = continuous["source_end_ms"] - continuous["source_start_ms"]
    if continuous["source_start_ms"] < 0 or duration <= 0 or duration != plan["duration_ms"]:
        raise ValueError("Compiled duration must equal the bounded continuous source interval")
    if continuous["tail_ms"] < 0:
        raise ValueError("tail_ms must be nonnegative")
    if continuous.get("video_policy") != "continuous_attempts":
        raise ValueError("Only explicit continuous video send attempts are supported")
    if plan.get("video_start_trigger") is not None:
        raise ValueError("An event-started video clock is incompatible with a shared continuous source clock")
    if plan["session"].get("manual_commit_policy", "on_utterance") != "on_utterance":
        raise ValueError("Continuous sessions require per-utterance commit semantics")
    utterances = plan["utterances"]
    ids = [row["id"] for row in utterances]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Continuous sessions require unique necessary speech nodes")
    if any(row.get("expects_response") not in (True, False) for row in utterances):
        raise ValueError("Every speech node must explicitly declare expects_response")
    if set(continuous.get("required_speech_ids", [])) != set(ids) or len(continuous["required_speech_ids"]) != len(ids):
        raise ValueError("Every declared speech node is necessary")
    expected = [row["id"] for row in utterances if row["expects_response"] is True]
    if set(continuous.get("required_response_speech_ids", [])) != set(expected) or len(continuous["required_response_speech_ids"]) != len(expected):
        raise ValueError("Required responses must agree with explicit speech expectations")
    if not expected:
        raise ValueError("At least one necessary response must be declared")
    frames = sorted(plan["frames"], key=lambda row: row["source_ms"])
    if not frames or frames[0]["source_ms"] != 0:
        raise ValueError("Continuous video must start at source time zero")
    if len({row["index"] for row in frames}) != len(frames):
        raise ValueError("Duplicate continuous video frame index")
    times = [row["source_ms"] for row in frames]
    if times != sorted(set(times)) or times[-1] >= duration:
        raise ValueError("Video source sampling must be monotonic within the bounded source")
    if any(row["scheduled_ms"] < row["source_ms"] for row in frames):
        raise ValueError("Video transport cannot send a sample before its source time")
    gaps = [b - a for a, b in zip(times, times[1:])]
    interval = continuous.get("sample_interval_ms", max(gaps, default=duration))
    if not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Invalid continuous video sample interval")
    if gaps and max(gaps) > interval + 0.01:
        raise ValueError("Unexpected gap in compiled source sampling")
    if times[-1] + interval < duration - 0.01:
        raise ValueError("Compiled frames do not cover the declared source interval")
    if not plan["audio_chunks"] or plan["audio_chunks"][-1]["source_end_ms"] != duration:
        raise ValueError("Continuous audio capture must cover the full bounded source interval")
    return deepcopy(continuous)


class ContinuousEngine(base._Engine):
    def __init__(self, *args, continuous, **kwargs):
        manifest = args[1] if len(args) > 1 else kwargs["manifest"]
        self.continuous = validate_continuous_contract(manifest, continuous)
        self.sampled_frames = {}
        self.sent_frames = {}
        self.video_delivery_observations = []
        self.pending_manual_response_ids = deque()
        self.final_completion = None
        self.source_exhausted = False
        super().__init__(*args, **kwargs)
        self.required_end_ms = max((row["source_end_ms"] or 0 for row in self.utterances), default=0)
        self.source_duration_ms = float(self.plan["duration_ms"])
        ticks = sorted(frame["source_ms"] for frame in self.plan["frames"])
        self.scheduler_tolerance_ms = max(50.0, float(self.continuous.get("sample_interval_ms", max((b - a for a, b in zip(ticks, ticks[1:])), default=self.source_duration_ms))))
        self.required_response_ids = set(self.continuous["required_response_speech_ids"])
        self.video_observed_window_open = True
        self.video_observed_window_epoch = 0

    def initialize_schedule(self):
        self.origin_ms = self.elapsed()
        self.video_origin_ms = self.origin_ms
        self.record("media.source_clock_started", source_origin_ms=self.origin_ms,
                    source_clock_rate=1.0, source_start_pts_ms=self.continuous["source_start_ms"],
                    source_end_pts_ms=self.continuous["source_end_ms"],
                    timing_semantics="monotonic source clock; transport delays never pause or remap source PTS")
        for packet in self.plan["audio_chunks"]:
            self.schedule(self.origin_ms + packet["source_end_ms"], "audio.capture", dict(packet), 2)
        for frame in self.plan["frames"]:
            self.schedule(self.origin_ms + frame["source_ms"], "video.sample", dict(frame), 1)
        for utterance in self.utterances:
            if utterance["fired"]:
                self.schedule(self.origin_ms + utterance["source_start_ms"], "user.start", utterance, 0)
                self.schedule(self.origin_ms + utterance["source_end_ms"], "user.end", utterance, 0)

    def capture(self, packet):
        super().capture(packet)
        if packet["source_end_ms"] >= self.source_duration_ms:
            # The legacy engine extends microphone silence indefinitely; this source is bounded.
            self.heap = [item for item in self.heap if not (item[3] == "audio.capture"
                         and item[4]["source_start_ms"] >= self.source_duration_ms)]
            heapq.heapify(self.heap)

    def sample_video(self, frame):
        now = self.elapsed()
        lateness = now - self.origin_ms - frame["source_ms"]
        if lateness > self.scheduler_tolerance_ms:
            self.record("continuous.source_schedule_violation", frame_index=frame["index"],
                        source_ms=frame["source_ms"], scheduler_lateness_ms=lateness,
                        permitted_scheduler_lateness_ms=self.scheduler_tolerance_ms)
            raise base._ScenarioOutcome("source_schedule_violation", "Video source scheduler fell behind its independent 1x clock")
        if frame["index"] in self.sampled_frames:
            raise base._RuntimeInvalid("A continuous source frame was sampled twice")
        self.sampled_frames[frame["index"]] = frame
        self.record("continuous.video_sampled", frame_index=frame["index"],
                    source_time_ms=frame["source_ms"],
                    source_pts_ms=self.continuous["source_start_ms"] + frame["source_ms"],
                    evidence_source_pts_ms=self.continuous["source_start_ms"] + frame.get("evidence_source_ms", frame["source_ms"]),
                    source_clock_now_ms=now - self.origin_ms, sampled_at_client_ms=now,
                    source_sample_due_client_ms=self.origin_ms + frame["source_ms"],
                    scheduler_lateness_ms=max(0.0, now - self.origin_ms - frame["source_ms"]),
                    scheduled_send_source_clock_ms=frame["scheduled_ms"],
                    timing_semantics="precompiled source PTS sample; local scheduling is not provider receipt")
        self.schedule(self.origin_ms + frame["scheduled_ms"], "video.send", frame, 3)

    async def deliver_video(self, frame):
        before = self.sent_video_frames
        start = self.elapsed()
        lateness = start - self.origin_ms - frame["scheduled_ms"]
        if lateness > max(self.scheduler_tolerance_ms, self.plan["transport"]["audio"].get("chunk_ms", 100)):
            raise base._ScenarioOutcome("video_delivery_schedule_violation", "Video send start exceeded prescribed transport schedule tolerance")
        try:
            await super().deliver_video(frame)
        except base._RuntimeInvalid as error:
            raise base._ScenarioOutcome("video_delivery_unavailable", str(error)) from error
        if self.sent_video_frames != before:
            self.sent_frames[frame["index"]] = frame
            row = {"frame_index": frame["index"], "source_time_ms": frame["source_ms"],
                   "source_pts_ms": self.continuous["source_start_ms"] + frame["source_ms"],
                   "evidence_source_pts_ms": self.continuous["source_start_ms"] + frame.get("evidence_source_ms", frame["source_ms"]),
                   "client_send_started_ms": start, "client_send_completed_ms": self.elapsed(),
                   "observed_vad_window_open": self.video_observed_window_open if self.mode == "server_vad" else None,
                   "observed_vad_window_epoch": self.video_observed_window_epoch if self.mode == "server_vad" else None,
                   "server_receipt_confirmed": False, "model_visual_evidence_confirmed": False}
            self.video_delivery_observations.append(row)
            self.record("continuous.video_delivery_observed", **row,
                        timing_semantics="client socket write completed; provider acceptance and model perception are unobserved")

    async def maybe_create_response(self):
        if self.mode == "manual" and self.ready_responses and not self.active and not self.request_pending:
            self.pending_manual_response_ids.append(list(self.ready_responses[0]))
        await super().maybe_create_response()

    async def handle(self, now, message):
        if isinstance(message, dict):
            kind = message.get("type")
            if kind in {"input_audio_buffer.speech_stopped", "input_audio_buffer.committed", "input_audio_buffer.cleared"}:
                self.video_observed_window_open = False
                self.video_observed_window_epoch += 1
            elif kind == "input_audio_buffer.speech_started":
                self.video_observed_window_open = True
                self.video_observed_window_epoch += 1
        kind = await super().handle(now, message)
        if kind == "response.created" and self.mode == "manual":
            row = self.response(message, now)
            row["requested_after_utterance_ids"] = self.pending_manual_response_ids.popleft() if self.pending_manual_response_ids else []
        return kind

    def required_response_states(self, now):
        windows = {row["utterance_id"]: row for row in self.response_observation_windows(now)}
        states = []
        for utterance in self.utterances:
            if utterance["id"] not in self.required_response_ids:
                continue
            candidates = [row for row in self.responses.values()
                          if utterance["id"] in row.get("requested_after_utterance_ids", [])]
            if self.mode != "manual":
                candidates = [self.responses[rid] for rid in windows.get(utterance["id"], {}).get("candidate_response_ids", [])]
            completed = [row for row in candidates if row.get("status") == "completed" and row.get("done_received_ms") is not None]
            final = max(completed, key=lambda row: row["index"]) if completed else None
            finish = self.playback.expected_finish_ms(final["response_id"]) if final else None
            states.append({"utterance_id": utterance["id"], "input_delivered": utterance["delivery_complete"],
                           "last_client_send_ms": utterance["last_client_send_ms"],
                           "candidate_response_ids": [row["response_id"] for row in candidates],
                           "final_completed_response_id": final["response_id"] if final else None,
                           "final_playback_finish_ms": finish,
                           "playback_unavailable": bool(final and finish is None),
                           "satisfied": bool(final and finish is not None and final["response_id"] in self.playback.finished_responses)})
        return states

    def check_response_observation(self, now):
        if not isinstance(self.playback, base.SimulatedPlayback):
            raise base._ScenarioOutcome("playback_queue_unavailable", "Simulated playback queue is unavailable")
        for state in self.required_response_states(now):
            if state["playback_unavailable"]:
                raise base._ScenarioOutcome("playback_queue_unavailable", "Necessary completed response has no complete playable audio: " + state["utterance_id"])
            delivered = state["last_client_send_ms"]
            if state["input_delivered"] and delivered is not None and now >= delivered + self.response_grace_s * 1000:
                if self.pending_commits:
                    raise base._ScenarioOutcome("input_commit_timeout", "Necessary input commit was not acknowledged")
                if not state["final_completed_response_id"]:
                    kind = "model_no_response" if not state["candidate_response_ids"] else "required_response_incomplete"
                    raise base._ScenarioOutcome(kind, "No completed necessary response before observation deadline: " + state["utterance_id"])

    def required_media_delivered(self):
        return all(row["fired"] and row["delivery_complete"] for row in self.utterances)

    def completion_state(self, now):
        states = self.required_response_states(now)
        pending_nodes = [row["id"] for row in self.utterances if not row["fired"] or not row["delivery_complete"]]
        pending_speech_events = [data["id"] for _, _, _, kind, data in self.heap if kind in {"user.start", "user.end"}]
        queue_empty = all(chunk.finished or chunk.stopped_ms is not None for chunk in self.playback.chunks)
        final_playback = max((row["final_playback_finish_ms"] or 0 for row in states), default=0)
        final_playback = max(final_playback, self.playback.tail_ms)
        target = max(self.required_end_ms + self.settle_ms, final_playback - self.origin_ms + self.continuous["tail_ms"])
        required_samples = [frame for frame in self.plan["frames"] if frame["source_ms"] <= target]
        required_frames = [frame for frame in required_samples if frame["scheduled_ms"] <= target]
        future_sends = [frame for frame in required_samples if frame["scheduled_ms"] > target]
        video_covered = (target < self.source_duration_ms
                         and all(frame["index"] in self.sampled_frames for frame in required_samples)
                         and all(frame["index"] in self.sent_frames for frame in required_frames))
        unresolved = bool(self.active or self.request_pending or self.pending_commits or self.ready_responses or self.pending_manual_response_ids)
        settled = now >= max(self.last_server_ms, self.origin_ms + self.required_end_ms) + self.settle_ms
        complete = (not pending_nodes and not pending_speech_events and all(row["satisfied"] for row in states)
                    and not unresolved and self.incoming.empty() and queue_empty and settled and video_covered
                    and now - self.origin_ms >= target)
        return {"complete": complete, "required_responses": states, "pending_speech_ids": pending_nodes,
                "pending_speech_events": pending_speech_events, "active_response_ids": sorted(self.active),
                "request_pending": self.request_pending, "pending_commits": len(self.pending_commits),
                "ready_responses": len(self.ready_responses), "pending_manual_responses": len(self.pending_manual_response_ids),
                "received_event_queue_empty": self.incoming.empty(), "output_playback_queue_empty": queue_empty,
                "final_playback_finish_ms": final_playback, "required_video_source_tail_ms": target,
                "video_tail_covered_by_client_sends": video_covered,
                "video_tail_coverage_definition": "Source sampled through final playback plus tail; only sends scheduled at or before that source endpoint are required. Prescribed transport delays remain intact.",
                "expected_video_frames_sent_by_source_end": len(required_frames),
                "expected_latest_evidence_source_ms_at_source_end": max((frame.get("evidence_source_ms", frame["source_ms"]) for frame in required_frames), default=None),
                "future_video_send_indices_cancelled_at_source_end": [frame["index"] for frame in future_sends if frame["index"] not in self.sent_frames],
                "extra_tail_due_to_prescribed_av_delay_ms": 0,
                "source_end_scheduler_lateness_ms": max(0, now - self.origin_ms - target),
                "last_sampled_source_ms": max((frame["source_ms"] for frame in self.sampled_frames.values()), default=None),
                "last_sent_source_ms": max((frame["source_ms"] for frame in self.sent_frames.values()), default=None),
                "last_sent_evidence_source_ms": max((frame.get("evidence_source_ms", frame["source_ms"]) for frame in self.sent_frames.values()), default=None),
                "source_clock_at_finish_ms": now - self.origin_ms, "source_clock_rate": 1.0,
                "server_video_receipt_confirmed": False, "model_visual_evidence_confirmed": False}

    def finished(self, now):
        self.final_completion = self.completion_state(now)
        return self.final_completion["complete"]

    async def loop(self):
        try:
            async with asyncio.timeout(self.max_duration_s):
                await self.continuous_loop()
        except TimeoutError:
            raise base._ScenarioOutcome("continuous_timeout", "Continuous deadline expired while awaiting local I/O or protocol events") from None

    async def continuous_loop(self):
        while True:
            while not self.incoming.empty():
                await self.handle(*self.incoming.get_nowait())
            now = self.elapsed()
            self.playback.advance(now)
            self.check_response_observation(now)
            if self.finished(now):
                if self.final_completion["source_end_scheduler_lateness_ms"] > self.scheduler_tolerance_ms:
                    raise base._ScenarioOutcome("source_schedule_violation", "Source endpoint was exceeded by unplanned scheduler delay")
                for index in self.final_completion["future_video_send_indices_cancelled_at_source_end"]:
                    frame = self.sampled_frames[index]
                    self.record("continuous.video_send_cancelled_at_source_end", frame_index=index,
                                source_ms=frame["source_ms"], evidence_source_ms=frame.get("evidence_source_ms", frame["source_ms"]),
                                scheduled_ms=frame["scheduled_ms"], source_end_ms=self.final_completion["required_video_source_tail_ms"],
                                reason="prescribed_transport_send_falls_after_source_endpoint", server_receipt_confirmed=False)
                self.record("continuous.completed", **self.final_completion)
                return
            source_now = now - self.origin_ms
            if source_now >= self.source_duration_ms:
                self.source_exhausted = True
                raise base._ScenarioOutcome("video_source_exhausted", "Bounded source exhausted before necessary playback and video tail completed")
            if source_now >= self.max_duration_s * 1000:
                raise base._ScenarioOutcome("continuous_timeout", "Continuous session deadline reached with unfinished requirements")
            missing = [row["id"] for row in self.utterances if not row["fired"]]
            if missing and now > self.observation_deadline_ms():
                raise base._ScenarioOutcome("missing_trigger", "Required dynamic speech never fired: " + ",".join(missing))
            if self.heap and self.heap[0][0] <= now:
                _, _, _, kind, data = heapq.heappop(self.heap)
                if kind == "audio.capture":
                    self.capture(data)
                elif kind == "audio.send":
                    await self.deliver_audio(data)
                elif kind == "video.sample":
                    self.sample_video(data)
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

    async def run(self):
        result = await super().run()
        if not result["success"]:
            self.final_completion = self.completion_state(result["duration_ms"])
        result.update(runtime_version="continuous-source-v1", continuous_contract=self.continuous,
                      continuous_completion=self.final_completion, source_exhausted=self.source_exhausted,
                      source_clock_rate=1.0, source_pts_origin_ms=self.continuous["source_start_ms"],
                      video_delivery_observations=self.video_delivery_observations,
                      semantic_review="pending_review", interaction_review="pending_review")
        result["limitations"].extend([
            "Continuous source PTS advances at 1x without waiting for model output; frame sampling remains discrete.",
            "Video socket write completion does not establish provider acceptance, server receipt, or model visual perception.",
            "Playback timestamps describe the final local FIFO simulation, not speaker hardware.",
            "Transport delays and jitter are injected input scheduling perturbations, not measured network RTT.",
        ])
        (self.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result
