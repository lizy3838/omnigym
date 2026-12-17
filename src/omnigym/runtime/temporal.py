"""Additive, instance-local Temporal degradation over the frozen interaction engine."""
from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
from fractions import Fraction
import hashlib
import heapq
import json
import math
from pathlib import Path
import random


from . import decisions

RUNTIME_VERSION = "omnigym-temporal-v1"
SCHEMA_VERSION = "temporal-degradation-v1"
MODES = {
    "fixed_multimodal_delay", "application_bidirectional_delay", "frame_arrival_jitter",
    "audio_leads_video", "video_leads_audio",
}
base = decisions.base


def validate_temporal_config(value):
    allowed = {"schema_version", "mode", "seed", "audio_delay_ms", "video_delay_ms",
               "video_jitter_ms", "inbound_delay_ms", "protocol_bootstrap"}
    if not isinstance(value, dict) or set(value) != allowed:
        raise ValueError("Temporal config must contain exactly: " + ", ".join(sorted(allowed)))
    value = deepcopy(value)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported Temporal schema_version")
    if value["mode"] not in MODES:
        raise ValueError("Unknown Temporal degradation mode")
    if type(value["seed"]) is not int or not 0 <= value["seed"] < 2 ** 32:
        raise ValueError("Temporal seed must be an unsigned 32-bit integer")
    for name in ("audio_delay_ms", "video_delay_ms", "video_jitter_ms", "inbound_delay_ms"):
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not 0 <= number <= 10000:
            raise ValueError("Temporal delays must be finite between 0 and 10000 ms: " + name)
    if value["protocol_bootstrap"] != "first_silent_audio_packet_unperturbed":
        raise ValueError("The first source audio packet must be a verified silent protocol bootstrap")
    mode, audio, video, jitter, inbound = (value[key] for key in
        ("mode", "audio_delay_ms", "video_delay_ms", "video_jitter_ms", "inbound_delay_ms"))
    valid = {
        "fixed_multimodal_delay": audio == video and audio > 0 and jitter == inbound == 0,
        "application_bidirectional_delay": audio == video and audio > 0 and inbound > 0 and jitter == 0,
        "frame_arrival_jitter": jitter > 0 and audio == inbound == 0,
        "audio_leads_video": video > audio and jitter == inbound == 0,
        "video_leads_audio": audio > video and jitter == inbound == 0,
    }
    if not valid[mode]:
        raise ValueError("Temporal mode does not agree with its numeric interventions")
    return value


def prepare_temporal_manifest(manifest, temporal_config):
    """Return an independent plan; compiled files and imported globals stay unchanged."""
    config = validate_temporal_config(temporal_config)
    plan = deepcopy(manifest)
    if plan.get("video_start_trigger") is not None:
        raise ValueError("Temporal source clocks cannot use an event-started video clock")
    if not plan.get("audio_chunks") or not plan.get("frames"):
        raise ValueError("Temporal media must contain both audio and video")
    first = plan["audio_chunks"][0]
    if first["source_start_ms"] != 0:
        raise ValueError("Protocol bootstrap must be the first source audio packet")
    if any(row.get("at_ms") is not None and row["at_ms"] < first["source_end_ms"] for row in plan["utterances"]):
        raise ValueError("Authored speech must start after the verified silent bootstrap packet")
    previous = -1.0
    for index, packet in enumerate(plan["audio_chunks"]):
        original = packet["scheduled_ms"]
        delay = 0.0 if index == 0 else float(config["audio_delay_ms"])
        target = max(original + delay, previous + 0.001)
        packet.update(temporal_original_scheduled_ms=original,
                      temporal_requested_delay_ms=delay,
                      temporal_protocol_bootstrap=index == 0,
                      scheduled_ms=target)
        previous = target
    bootstrap_target = plan["audio_chunks"][0]["scheduled_ms"]
    rng = random.Random(config["seed"])
    previous = -1.0
    for frame in plan["frames"]:
        original = frame["scheduled_ms"]
        jitter = rng.uniform(0, config["video_jitter_ms"])
        requested = original + config["video_delay_ms"] + jitter
        target = max(requested, previous + 1.0, bootstrap_target + 1.0)
        frame.update(temporal_original_scheduled_ms=original,
                     temporal_requested_delay_ms=float(config["video_delay_ms"]) + jitter,
                     temporal_jitter_ms=jitter,
                     temporal_order_adjustment_ms=target - requested,
                     scheduled_ms=target)
        previous = target
    return plan


def frozen_schedule(manifest, temporal_config):
    plan = prepare_temporal_manifest(manifest, temporal_config)
    return {"schema_version": SCHEMA_VERSION, "config": validate_temporal_config(temporal_config),
            "audio": [{key: value for key, value in row.items() if key != "pcm"} for row in plan["audio_chunks"]],
            "video": deepcopy(plan["frames"]), "source_clock_rate": 1.0,
            "model_received_time": None, "network_rtt_ms": None,
            "rtt_semantics": "No network RTT measurement; outbound media scheduling plus inbound application event release delay."}


class TemporalEngine(decisions.ContinuousEngine):
    def __init__(self, ws, manifest, artifact, output, *, temporal_config, **kwargs):
        self.temporal_config = validate_temporal_config(temporal_config)
        self.temporal_original_manifest = deepcopy(manifest)
        self.temporal_schedule = frozen_schedule(manifest, self.temporal_config)
        plan = prepare_temporal_manifest(manifest, self.temporal_config)
        self.temporal_send_observations = []
        self.temporal_receive_observations = []
        self.temporal_raw_pending = 0
        self.temporal_endpoint_ms = None
        self.temporal_endpoint_observed_ms = None
        self.temporal_captured_packets = {}
        pts_path = Path(artifact) / "frame-pts.json"
        pts_bytes = pts_path.read_bytes()
        pts_metadata = json.loads(pts_bytes)
        pts_rows = pts_metadata["frames"]
        self.temporal_frame_pts = {row["frame_index"]: deepcopy(row) for row in pts_rows}
        if len(self.temporal_frame_pts) != len(pts_rows) or set(self.temporal_frame_pts) != {row["index"] for row in plan["frames"]}:
            raise ValueError("Decoded frame PTS metadata does not cover exactly the compiled frame set")
        for frame in plan["frames"]:
            row = self.temporal_frame_pts[frame["index"]]
            original_pts = float(Fraction(row["pts"]) * Fraction(row["time_base"]) * 1000)
            if (abs(original_pts - row["original_pts_ms"]) > .001
                    or abs(row["sampling_tick_ms"] - frame["source_ms"]) > .001
                    or row["model_frame_sha256"] != frame["sha256"]
                    or original_pts > pts_metadata["original_source_start_ms"] + frame["source_ms"] + .001):
                raise ValueError("Decoded frame PTS or model-frame hash differs from the compiled frame")
        self.temporal_frame_pts_binding = {"path": "frame-pts.json", "sha256": hashlib.sha256(pts_bytes).hexdigest(),
            "source": pts_metadata["source"], "source_sha256": pts_metadata["source_sha256"],
            "original_source_start_ms": pts_metadata["original_source_start_ms"],
            "selection_rule": pts_metadata["selection_rule"]}
        super().__init__(ws, plan, artifact, output, **kwargs)
        packet = self.plan["audio_chunks"][0]
        bootstrap = self.track[packet["start_sample"]:packet["start_sample"] + packet["sample_count"]]
        if len(bootstrap) != packet["sample_count"] or bootstrap.any():
            self.log.close()
            raise ValueError("Protocol bootstrap packet is not entirely original silent PCM")
        if self.continuous["tail_ms"] != 2000:
            # Formal entrypoints always require the authored +2 s contract.
            self.log.close()
            raise ValueError("Temporal formal source tail must be exactly 2000 ms")

    def video_source_evidence(self, index):
        row = self.temporal_frame_pts[index]
        return {key: row.get(key) for key in ("original_pts_ms", "pts", "time_base", "decoded_frame_sha256", "model_frame_sha256")}

    def record(self, kind, **fields):
        if kind in {"continuous.video_sampled", "continuous.video_delivery_observed"}:
            fields.update(source_pts_semantics="legacy_clip_relative_sampling_tick_not_original_decoded_pts",
                          **self.video_source_evidence(fields["frame_index"]))
        return super().record(kind, **fields)

    def initialize_schedule(self):
        super().initialize_schedule()
        self.record("temporal.intervention_started", schema_version=SCHEMA_VERSION,
                    config=self.temporal_config, source_clock_rate=1.0,
                    network_rtt_ms=None, model_received_time=None,
                    control_messages_delayed=False,
                    rtt_semantics="application-layer outbound media and inbound event delays, not measured network RTT",
                    protocol_bootstrap="First original silent audio packet keeps nominal schedule; first video follows its target by at least 1 ms.")

    async def receive(self):
        pending = asyncio.Queue()
        raw_log = (self.output / "raw-received-events.jsonl").open("w", encoding="utf-8")

        async def read_socket():
            try:
                while True:
                    message = json.loads(await self.ws.recv())
                    if not isinstance(message, dict):
                        raise ValueError("Realtime event must be a JSON object")
                    if message.get("type") == "error":
                        details = message.get("error")
                        if isinstance(details, dict) and isinstance(details.get("message"), str):
                            details["message"] = self.safe_error(details["message"])
                    now = self.elapsed()
                    sequence = len(self.temporal_receive_observations)
                    observation = {"sequence": sequence, "event_type": message.get("type"),
                        "event_id": message.get("event_id"), "response_id": message.get("response_id") or (message.get("response") or {}).get("id"),
                        "raw_received_client_ms": now,
                        "release_due_client_ms": now + self.temporal_config["inbound_delay_ms"],
                        "actual_released_client_ms": None,
                        "intentional_delay_ms": self.temporal_config["inbound_delay_ms"],
                        "scheduler_lateness_ms": None, "model_received_time": None,
                        "definition": "Application event release; raw socket receipt is retained independently."}
                    self.temporal_receive_observations.append(observation)
                    self.temporal_raw_pending += 1
                    raw_log.write(json.dumps(self.safe({**observation, "message": message}), ensure_ascii=False) + "\n")
                    raw_log.flush()
                    self.record("temporal.raw_socket_received", **observation)
                    await pending.put((observation, message))
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.temporal_raw_pending += 1
                await pending.put((None, error))

        reader = asyncio.create_task(read_socket(), name="temporal-raw-socket-reader")
        try:
            while True:
                observation, message = await pending.get()
                if observation is None:
                    self.temporal_raw_pending -= 1
                    self.incoming.put_nowait((self.elapsed(), message))
                    return
                await asyncio.sleep(max(0, observation["release_due_client_ms"] - self.elapsed()) / 1000)
                now = self.elapsed()
                observation.update(actual_released_client_ms=now,
                                   scheduler_lateness_ms=max(0, now - observation["release_due_client_ms"]))
                self.record("temporal.application_event_released", **observation)
                if observation["scheduler_lateness_ms"] > self.scheduler_tolerance_ms:
                    raise base._ScenarioOutcome("inbound_release_schedule_violation", "Inbound event release exceeded its perturbation-adjusted target")
                if self.observe_vad_image_window(now, message):
                    self.vad_image_received_events[id(message)] = message
                self.temporal_raw_pending -= 1
                self.incoming.put_nowait((now, message))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.incoming.put_nowait((self.elapsed(), error))
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            raw_log.close()

    def capture(self, packet):
        super().capture(packet)
        self.temporal_captured_packets[packet["index"]] = packet

    def send_observation(self, stream, item, event):
        source = item["source_start_ms"] if stream == "audio" else item["source_ms"]
        original = item["temporal_original_scheduled_ms"]
        row = {"stream": stream, "sequence": item["index"], "planned_source_ms": source,
               "source_relative_sampling_tick_ms": source,
               "source_end_ms": item.get("source_end_ms"),
               "nominal_due_client_ms": self.origin_ms + original,
               "adjusted_due_client_ms": self.origin_ms + item["scheduled_ms"],
               "actual_send_started_client_ms": event["client_send_started_ms"],
               "actual_send_completed_client_ms": event["client_send_completed_ms"],
               "intentional_delay_ms": item["scheduled_ms"] - original,
               "requested_intervention_delay_ms": item["temporal_requested_delay_ms"],
               "order_or_bootstrap_adjustment_ms": item.get("temporal_order_adjustment_ms", 0),
               "jitter_draw_ms": item.get("temporal_jitter_ms", 0),
               "protocol_bootstrap": item.get("temporal_protocol_bootstrap", False),
               "source_asset_path": item.get("path"),
               "start_sample": item.get("start_sample"), "sample_count": item.get("sample_count"),
               "payload_sha256": hashlib.sha256(item["pcm"] if stream == "audio" else base64.b64decode(self.frames[item["index"]])).hexdigest(),
               "payload_encoding": "pcm_s16le_mono_16000" if stream == "audio" else "jpeg",
               "scheduler_lateness_ms": max(0, event["client_send_started_ms"] - self.origin_ms - item["scheduled_ms"]),
               "model_received_time": None, "server_receipt_confirmed": False}
        if stream == "video":
            row.update(**self.video_source_evidence(item["index"]),
                       frame_pts_sha256=self.temporal_frame_pts_binding["sha256"],
                       source_sha256=self.temporal_frame_pts_binding["source_sha256"])
        self.temporal_send_observations.append(row)
        self.record("temporal.media_send_observed", **row)

    async def deliver_audio(self, packet):
        late = self.elapsed() - self.origin_ms - packet["scheduled_ms"]
        if late > self.scheduler_tolerance_ms:
            self.record("temporal.media_send_rejected", stream="audio", sequence=packet["index"],
                        adjusted_due_client_ms=self.origin_ms + packet["scheduled_ms"],
                        attempted_at_client_ms=self.elapsed(), scheduler_lateness_ms=late,
                        permitted_scheduler_lateness_ms=self.scheduler_tolerance_ms)
            raise base._ScenarioOutcome("audio_delivery_schedule_violation", "Audio send exceeded its perturbation-adjusted target")
        await super().deliver_audio(packet)
        event = next(row for row in reversed(self.events) if row["type"] == "client.input_audio_buffer.append" and row["packet_index"] == packet["index"])
        self.send_observation("audio", packet, event)

    async def deliver_video(self, frame):
        late = self.elapsed() - self.origin_ms - frame["scheduled_ms"]
        tolerance = max(self.scheduler_tolerance_ms, self.plan["transport"]["audio"].get("chunk_ms", 100))
        if late > tolerance:
            self.record("temporal.media_send_rejected", stream="video", sequence=frame["index"],
                        adjusted_due_client_ms=self.origin_ms + frame["scheduled_ms"],
                        attempted_at_client_ms=self.elapsed(), scheduler_lateness_ms=late,
                        permitted_scheduler_lateness_ms=tolerance)
            raise base._ScenarioOutcome("video_delivery_schedule_violation", "Video send exceeded prescribed transport schedule tolerance")
        before = self.sent_video_frames
        await super().deliver_video(frame)
        if self.sent_video_frames != before:
            self.video_delivery_observations[-1].update(
                source_pts_semantics="legacy_clip_relative_sampling_tick_not_original_decoded_pts",
                **self.video_source_evidence(frame["index"]))
            event = next(row for row in reversed(self.events) if row["type"] == "client.input_image_buffer.append" and row["frame_index"] == frame["index"])
            self.send_observation("video", frame, event)

    def temporal_completion_base(self, now):
        state = super().completion_state(now)
        source_end = max(state["necessary_speech_source_end_ms"], state["finite_track_source_end_ms"])
        interval = self.continuous["sample_interval_ms"]
        horizon = math.ceil(source_end / interval) * interval
        required = [frame for frame in self.plan["frames"] if frame["source_ms"] <= horizon]
        indices = {frame["index"] for frame in required}
        delivered = indices <= set(self.sent_frames)
        last_sent = max((row["client_send_completed_ms"] for row in self.video_delivery_observations
                         if row["frame_index"] in indices), default=None)
        expected_last_send = self.origin_ms + max((frame["scheduled_ms"] for frame in required), default=0)
        input_end = max(state["last_required_interaction_end_ms"], last_sent or 0)
        anchor = max(state["tail_anchor_client_ms"], input_end, expected_last_send)
        state.update(required_video_input_source_horizon_ms=horizon,
            required_video_input_indices=sorted(indices),
            required_video_input_delivery_complete=delivered,
            last_required_video_completed_client_ms=last_sent,
            required_video_input_definition="All source frames through the next regular video sample tick at or after the final necessary speech/finite-audio source end; tail-only frames are excluded from this finite input cohort.",
            last_required_interaction_end_ms=input_end,
            tail_anchor_client_ms=anchor, tail_anchor_source_ms=anchor - self.origin_ms,
            tail_anchor_definition="max(necessary speech/finite-audio actual writes, finite required-video cohort actual writes, final effective simulated playback); scheduled video due is provisional until that cohort is delivered",
            required_video_source_tail_ms=max(state["required_video_source_tail_ms"],
                anchor - self.origin_ms + self.continuous["tail_ms"]),
            complete=state["complete"] and delivered)
        return state

    def completion_state(self, now):
        state = self.temporal_completion_base(now)
        raw_empty = self.temporal_raw_pending == 0
        state["temporal_received_release_queue_empty"] = raw_empty
        state["received_event_queue_empty"] = state["received_event_queue_empty"] and raw_empty
        state["complete"] = state["complete"] and raw_empty
        if self.temporal_endpoint_ms is None:
            state["complete"] = False
            return state
        target = self.temporal_endpoint_ms
        samples = [frame for frame in self.plan["frames"] if frame["source_ms"] <= target]
        video_complete = all(frame["index"] in self.sent_frames for frame in samples)
        audio_complete = all(index in self.audio_delivery_observations for index in self.temporal_captured_packets)
        requirements = (not state["pending_speech_ids"] and not state["pending_speech_events"]
            and all(row["satisfied"] for row in state["required_responses"])
            and not state["active_response_ids"] and not state["request_pending"]
            and not state["pending_commits"] and not state["ready_responses"] and not state["pending_manual_responses"]
            and state["received_event_queue_empty"] and state["output_playback_queue_empty"]
            and state["finite_tracks_delivery_complete"]
            and state["required_video_input_delivery_complete"]
            and len(self.decisions) == len(self.decision_specs))
        state.update(complete=bool(requirements and video_complete and audio_complete),
            required_video_source_tail_ms=target,
            video_tail_covered_by_client_sends=video_complete,
            expected_video_frames_sent_by_source_end=len(samples),
            future_video_send_indices_cancelled_at_source_end=[],
            expected_latest_evidence_source_ms_at_source_end=max((frame.get("evidence_source_ms", frame["source_ms"]) for frame in samples), default=None),
            source_clock_at_finish_ms=now - self.origin_ms, source_clock_rate=1.0,
            source_end_scheduler_lateness_ms=max(0, self.temporal_endpoint_observed_ms - self.origin_ms - target),
            temporal_source_endpoint_ms=target,
            source_capture_ended_client_ms=self.origin_ms + target,
            temporal_source_endpoint_observed_client_ms=self.temporal_endpoint_observed_ms,
            temporal_transport_drained_client_ms=now if audio_complete and video_complete else None,
            temporal_audio_queue_drained=audio_complete, temporal_video_queue_drained=video_complete,
            temporal_tail_coverage_definition="Independent source clock at 1x through actual required input/effective simulated playback + 2000 ms, then all captured/sampled media writes drain without dropping, repeating, or synthesizing source media.",
            video_tail_coverage_definition="All source samples before the final endpoint must be sent, including sends intentionally delayed beyond that endpoint.")
        return state

    def maybe_close_source(self, now):
        if self.temporal_endpoint_ms is not None:
            return
        state = self.temporal_completion_base(now)
        ready = (not state["pending_speech_ids"] and not state["pending_speech_events"]
            and all(row["satisfied"] for row in state["required_responses"])
            and not state["active_response_ids"] and not state["request_pending"]
            and not state["pending_commits"] and not state["ready_responses"] and not state["pending_manual_responses"]
            and self.incoming.empty() and self.temporal_raw_pending == 0 and state["output_playback_queue_empty"]
            and state["finite_tracks_delivery_complete"] and len(self.decisions) == len(self.decision_specs)
            and state["required_video_input_delivery_complete"]
            and now >= max(self.last_server_ms, self.origin_ms + self.required_end_ms) + self.settle_ms)
        if not ready:
            return
        chunk_ms = self.plan["transport"]["audio"].get("chunk_ms", 100)
        endpoint = math.ceil(state["required_video_source_tail_ms"] / chunk_ms) * chunk_ms
        if now - self.origin_ms < endpoint:
            return
        # At the endpoint first process every capture/sample that belongs to it.
        pending_source = [row for row in self.heap if
            (row[3] == "audio.capture" and row[4]["source_end_ms"] <= endpoint) or
            (row[3] == "video.sample" and row[4]["source_ms"] <= endpoint)]
        if pending_source:
            return
        endpoint = max(endpoint, max((row["source_end_ms"] for row in self.temporal_captured_packets.values()), default=0),
                       max((row["source_ms"] for row in self.sampled_frames.values()), default=0))
        if endpoint >= self.source_duration_ms:
            raise base._ScenarioOutcome("video_source_exhausted", "Temporal tail cannot fit in the bounded original source")
        self.temporal_endpoint_ms = endpoint
        self.temporal_endpoint_observed_ms = now
        self.heap = [row for row in self.heap if row[3] not in {"audio.capture", "video.sample"}]
        heapq.heapify(self.heap)
        self.record("temporal.source_endpoint_fixed", source_endpoint_ms=endpoint,
                    endpoint_observed_client_ms=now, source_clock_rate=1.0,
                    tail_anchor_client_ms=state["tail_anchor_client_ms"],
                    required_tail_ms=self.continuous["tail_ms"],
                    remaining_media_sends=sum(row[3] in {"audio.send", "video.send"} for row in self.heap))

    async def continuous_loop(self):
        while True:
            while not self.incoming.empty():
                await self.handle(*self.incoming.get_nowait())
            now = self.elapsed()
            self.playback.advance(now)
            self.poll_decisions(now)
            self.check_response_observation(now)
            if self.temporal_endpoint_ms is not None:
                latest = self.temporal_completion_base(now)["required_video_source_tail_ms"]
                if latest > self.temporal_endpoint_ms + .01:
                    raise base._ScenarioOutcome("temporal_late_output_after_source_endpoint", "New effective output changed the tail after the bounded source endpoint was closed")
            self.maybe_close_source(now)
            if self.finished(now):
                if self.final_completion["source_end_scheduler_lateness_ms"] > self.scheduler_tolerance_ms:
                    raise base._ScenarioOutcome("source_schedule_violation", "Source endpoint exceeded its unchanged scheduler tolerance")
                self.record("continuous.completed", **self.final_completion)
                return
            source_now = now - self.origin_ms
            if self.temporal_endpoint_ms is None and source_now >= self.source_duration_ms:
                self.source_exhausted = True
                raise base._ScenarioOutcome("video_source_exhausted", "Bounded source exhausted before temporal interaction/tail completion")
            if source_now >= self.max_duration_s * 1000:
                raise base._ScenarioOutcome("continuous_timeout", "Temporal deadline reached before input/event queues drained")
            missing = [node["id"] for node in self.effective_utterances() if not node["fired"]]
            if missing and now > self.observation_deadline_ms():
                raise base._ScenarioOutcome("missing_trigger", "Required speech never fired: " + ",".join(missing))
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
            wait_ms = min(20.0, max(.1, self.heap[0][0] - now)) if self.heap else 20.0
            try:
                incoming = await asyncio.wait_for(self.incoming.get(), wait_ms / 1000)
            except TimeoutError:
                continue
            await self.handle(*incoming)

    async def run(self):
        decisions.write(self.output / "temporal-schedule.json", self.temporal_schedule)
        result = await super().run()
        evidence = {"schema_version": SCHEMA_VERSION, "config": self.temporal_config,
            "decoded_frame_pts_binding": self.temporal_frame_pts_binding,
            "send_observations": self.temporal_send_observations,
            "receive_observations": self.temporal_receive_observations,
            "source_endpoint_ms": self.temporal_endpoint_ms,
            "raw_receive_events_pending_at_finish": self.temporal_raw_pending,
            "network_rtt_ms": None, "model_received_time": None,
            "rtt_semantics": "Application-layer outbound media plus inbound event delay; no measured network RTT increase.",
            "control_messages_delayed": False,
            "playback_semantics": "Local FIFO simulation after application event release, not physical speaker playback."}
        decisions.write(self.output / "temporal-evidence.json", evidence)
        result.update(runtime_version=RUNTIME_VERSION, temporal=evidence,
                      temporal_schedule_file=str(self.output / "temporal-schedule.json"),
                      raw_received_events_file=str(self.output / "raw-received-events.jsonl"),
                      temporal_evidence_file=str(self.output / "temporal-evidence.json"))
        result["limitations"].extend([
            "The first original silent audio packet is an unperturbed protocol bootstrap; QA audio is perturbed.",
            "Raw inbound socket receipt and intentionally delayed application release are different timestamps.",
            "Temporal interventions do not measure or claim increased network RTT, provider receipt time, or model perception time.",
        ])
        decisions.write(self.output / "result.json", result)
        return result
