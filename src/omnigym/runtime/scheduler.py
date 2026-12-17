"""Benchmark instance-local media scheduling over the hash-pinned Temporal engine."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path



from . import temporal
from . import decisions
from . import stream as base

RUNTIME_VERSION = "benchmark-unified-temporal-v1"
SCHEMA_VERSION = "benchmark-media-schedule-v1"
TRIGGER_CAPTURE_BOUND_VERSION = "benchmark-trigger-capture-bound-v1"
MODES = temporal.MODES | {"identity"}
DELAY_FIELDS = ("audio_delay_ms", "video_delay_ms", "video_jitter_ms", "inbound_delay_ms")


def trigger_start_upper_ms(requested_source_start_ms, *, scheduler_tolerance_ms,
                           audio_chunk_ms, sample_rate):
    """Bound capture alignment after the authored event+delay source time.

    requested_source_start_ms already includes the complete author delay.
    This is not a bound on response duration or branch-decision wait itself.
    """
    for name, value in (("requested_source_start_ms", requested_source_start_ms),
                        ("scheduler_tolerance_ms", scheduler_tolerance_ms),
                        ("audio_chunk_ms", audio_chunk_ms), ("sample_rate", sample_rate)):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < 0 or (name != "requested_source_start_ms" and value == 0)):
            raise ValueError("Invalid trigger capture bound parameter: " + name)
    return requested_source_start_ms + scheduler_tolerance_ms + audio_chunk_ms + 1000 / sample_rate


def identity_config(seed=0):
    return {"schema_version": 1, "mode": "identity", "seed": seed,
            **{name: 0 for name in DELAY_FIELDS},
            "protocol_bootstrap": "first_silent_audio_packet_unperturbed"}


def validate_temporal_config(value):
    if not isinstance(value, dict) or value.get("mode") != "identity":
        return temporal.validate_temporal_config(value)
    expected = identity_config()
    if set(value) != set(expected):
        raise ValueError("Identity config must use the exact Temporal sidecar fields")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported identity schema_version")
    if type(value["seed"]) is not int or not 0 <= value["seed"] < 2 ** 32:
        raise ValueError("Identity seed must be an unsigned 32-bit integer")
    if value["protocol_bootstrap"] != expected["protocol_bootstrap"]:
        raise ValueError("Identity requires the verified silent protocol bootstrap")
    if any(isinstance(value[name], bool) or not isinstance(value[name], (int, float))
           or not math.isfinite(value[name]) or value[name] != 0 for name in DELAY_FIELDS):
        raise ValueError("Identity has no Temporal intervention: every delay must be zero")
    return deepcopy(value)


def prepare_temporal_manifest(manifest, temporal_config):
    config = validate_temporal_config(temporal_config)
    for stream in ("audio", "video"):
        transport = manifest["transport"][stream]
        if (transport.get("delay_ms", 0) != 0 or transport.get("jitter_ms", 0) != 0
                or transport.get("bursts", []) or transport.get("preserve_order", True) is not True):
            raise ValueError("Compiled transport must be nominal; all temporal intervention belongs in the sidecar")
    if config["mode"] != "identity":
        return temporal.prepare_temporal_manifest(manifest, config)
    plan = deepcopy(manifest)
    if plan.get("video_start_trigger") is not None:
        raise ValueError("Identity source clocks cannot use an event-started video clock")
    if not plan.get("audio_chunks") or not plan.get("frames"):
        raise ValueError("Identity media must contain both audio and video")
    first = plan["audio_chunks"][0]
    if first["source_start_ms"] != 0:
        raise ValueError("Protocol bootstrap must be the first source audio packet")
    if any(row.get("at_ms") is not None and row["at_ms"] < first["source_end_ms"]
           for row in plan["utterances"]):
        raise ValueError("Authored speech must start after the verified silent bootstrap packet")
    previous = -1.0
    for index, packet in enumerate(plan["audio_chunks"]):
        original = packet["scheduled_ms"]
        target = max(original, previous + 0.001)
        packet.update(temporal_original_scheduled_ms=original,
                      temporal_requested_delay_ms=0.0,
                      temporal_protocol_bootstrap=index == 0,
                      scheduled_ms=target)
        previous = target
    bootstrap_target = plan["audio_chunks"][0]["scheduled_ms"]
    previous = -1.0
    for frame in plan["frames"]:
        original = frame["scheduled_ms"]
        target = max(original, previous + 1.0, bootstrap_target + 1.0)
        frame.update(temporal_original_scheduled_ms=original,
                     temporal_requested_delay_ms=0.0, temporal_jitter_ms=0.0,
                     temporal_order_adjustment_ms=target - original,
                     scheduled_ms=target)
        previous = target
    return plan


def frozen_schedule(manifest, temporal_config):
    config = validate_temporal_config(temporal_config)
    plan = prepare_temporal_manifest(manifest, config)
    return {"schema_version": SCHEMA_VERSION, "config": config,
            "temporal_intervention_enabled": config["mode"] != "identity",
            "audio": [{key: value for key, value in row.items() if key != "pcm"}
                      for row in plan["audio_chunks"]],
            "video": deepcopy(plan["frames"]), "source_clock_rate": 1.0,
            "model_received_time": None, "network_rtt_ms": None,
            "rtt_semantics": "No network RTT measurement; media scheduling and application event release are recorded separately."}


class TemporalEngine(temporal.TemporalEngine):
    def __init__(self, ws, manifest, artifact, output, *, temporal_config=None,
                 scheduler_tolerance_ms=200, per_response_playback_budget_ms=45000,
                 total_playback_budget_ms=90000, response_playback_completion_timeout_ms=45000,
                 trigger_realization_timeout_ms=45000, post_required_input_drain_timeout_ms=45000, **kwargs):
        self.runtime_deadline_limits = {
            "response_playback_completion_timeout_ms": response_playback_completion_timeout_ms,
            "trigger_realization_timeout_ms": trigger_realization_timeout_ms,
            "post_required_input_drain_timeout_ms": post_required_input_drain_timeout_ms}
        for name, value in self.runtime_deadline_limits.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        self.runtime_deadline_observations = {}
        self.runtime_deadline_violation = None
        self.after_realization_observations = []
        self.trigger_realization_observations = []
        self.outerwrite_completion_violation = None
        self.benchmark_source_started = False
        self.playback_budgets = {"per_response_playback_budget_ms": per_response_playback_budget_ms,
                                 "total_playback_budget_ms": total_playback_budget_ms}
        for name, value in self.playback_budgets.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        self.playback_budget_violation = None
        if (isinstance(scheduler_tolerance_ms, bool)
                or not isinstance(scheduler_tolerance_ms, (int, float))
                or not math.isfinite(scheduler_tolerance_ms) or scheduler_tolerance_ms <= 0):
            raise ValueError("scheduler_tolerance_ms must be finite and positive")
        if manifest["transport"]["audio"].get("chunk_ms", 100) > scheduler_tolerance_ms:
            raise ValueError("Audio packet duration cannot exceed the fixed scheduler tolerance")
        self.temporal_config = validate_temporal_config(
            identity_config() if temporal_config is None else temporal_config)
        self.temporal_original_manifest = deepcopy(manifest)
        self.temporal_schedule = frozen_schedule(manifest, self.temporal_config)
        plan = prepare_temporal_manifest(manifest, self.temporal_config)
        self.temporal_send_observations = []
        self.temporal_receive_observations = []
        self.temporal_raw_pending = 0
        self.temporal_endpoint_ms = None
        self.temporal_endpoint_observed_ms = None
        self.temporal_captured_packets = {}
        pts_bytes = (Path(artifact) / "frame-pts.json").read_bytes()
        pts_metadata = json.loads(pts_bytes)
        pts_rows = pts_metadata["frames"]
        self.temporal_frame_pts = {row["frame_index"]: deepcopy(row) for row in pts_rows}
        if (len(self.temporal_frame_pts) != len(pts_rows)
                or set(self.temporal_frame_pts) != {row["index"] for row in plan["frames"]}):
            raise ValueError("Decoded frame PTS metadata must cover exactly the compiled frame set")
        for frame in plan["frames"]:
            row = self.temporal_frame_pts[frame["index"]]
            original_pts = float(Fraction(row["pts"]) * Fraction(row["time_base"]) * 1000)
            if (abs(original_pts - row["original_pts_ms"]) > .001
                    or abs(row["sampling_tick_ms"] - frame["source_ms"]) > .001
                    or row["model_frame_sha256"] != frame["sha256"]
                    or original_pts > pts_metadata["original_source_start_ms"] + frame["source_ms"] + .001):
                raise ValueError("Decoded frame PTS or model-frame hash differs from the compiled frame")
        self.temporal_frame_pts_binding = {
            "path": "frame-pts.json", "sha256": hashlib.sha256(pts_bytes).hexdigest(),
            "source": pts_metadata["source"], "source_sha256": pts_metadata.get("source_sha256"),
            "original_source_start_ms": pts_metadata["original_source_start_ms"],
            "selection_rule": pts_metadata.get("selection_rule")}
        # The frozen constructor forbids identity. Initialize the same parent directly;
        # all capture, FIFO release, decisions, finite-cohort and drain methods remain inherited.
        decisions.ContinuousEngine.__init__(self, ws, plan, artifact, output, **kwargs)
        self.scheduler_tolerance_ms = float(scheduler_tolerance_ms)
        packet = self.plan["audio_chunks"][0]
        bootstrap = self.track[packet["start_sample"]:packet["start_sample"] + packet["sample_count"]]
        if len(bootstrap) != packet["sample_count"] or bootstrap.any():
            self.log.close()
            raise ValueError("Protocol bootstrap packet is not entirely original silent PCM")

    def initialize_schedule(self):
        super().initialize_schedule()
        self.benchmark_source_started = True
        self.record("benchmark.media_schedule_started", schema_version=SCHEMA_VERSION,
                    temporal_intervention_enabled=self.temporal_config["mode"] != "identity",
                    scheduler_tolerance_ms=self.scheduler_tolerance_ms,
                    playback_budgets=self.playback_budgets,
                    runtime_deadline_limits=self.runtime_deadline_limits,
                    identity_semantics="Zero intervention; causal capture and audio-before-image bootstrap still apply.")

    def send_observation(self, stream, item, event):
        super().send_observation(stream, item, event)
        row = self.temporal_send_observations[-1]
        lateness = max(0, event["client_send_completed_ms"] - row["adjusted_due_client_ms"])
        row.update(outerwrite_completion_lateness_ms=lateness,
                   outerwrite_completion_tolerance_ms=self.scheduler_tolerance_ms)
        observation = {"stream": stream, "sequence": item["index"],
            "adjusted_due_client_ms": row["adjusted_due_client_ms"],
            "actual_send_started_client_ms": event["client_send_started_ms"],
            "actual_send_completed_client_ms": event["client_send_completed_ms"],
            "outerwrite_completion_lateness_ms": lateness,
            "permitted_scheduler_lateness_ms": self.scheduler_tolerance_ms,
            "satisfied": lateness <= self.scheduler_tolerance_ms + 1e-6,
            "definition": "The same absolute scheduling tolerance bounds outer socket write completion, not server receipt; actual completed writes are never erased or retried."}
        self.record("benchmark.outerwrite_completion_observed", **observation)
        if not observation["satisfied"]:
            self.outerwrite_completion_violation = observation
            raise base._ScenarioOutcome(stream + "_outerwrite_completion_schedule_violation",
                "Media outer socket write completed after its frozen scheduler bound")

    def observed_playback_budget(self, now):
        by_response = {}
        for chunk in self.playback.chunks:
            end = min(now, chunk.end_ms, chunk.stopped_ms if chunk.stopped_ms is not None else math.inf)
            samples = max(0, min(len(chunk.pcm) // 2, math.floor((end - chunk.start_ms) * 24)))
            by_response[chunk.response_id] = by_response.get(chunk.response_id, 0) + samples
        return {"observed_at_client_ms": now, "sample_rate": 24000,
                "per_response_played_pcm_ms": {key: value / 24 for key, value in by_response.items()},
                "total_played_pcm_ms": sum(by_response.values()) / 24,
                "definition": "Actually simulated-played PCM samples including PCM silence; future queued and discarded samples are excluded. Not voiced duration or physical headphone playback."}

    def check_playback_budget(self, now):
        observed = self.observed_playback_budget(now)
        excess = {key: value - self.playback_budgets["per_response_playback_budget_ms"]
                  for key, value in observed["per_response_played_pcm_ms"].items()
                  if value > self.playback_budgets["per_response_playback_budget_ms"]}
        total_excess = observed["total_played_pcm_ms"] - self.playback_budgets["total_playback_budget_ms"]
        if excess or total_excess > 0:
            self.playback_budget_violation = {**observed, "per_response_excess_ms": excess,
                "total_excess_ms": max(0, total_excess), "limits": self.playback_budgets,
                "client_response_cancel_sent_by_budget_guard": False}
            self.record("benchmark.output_playback_budget_exceeded", **self.playback_budget_violation)
            raise base._ScenarioOutcome("output_playback_budget_exceeded", "Observed simulated playback exceeded a frozen output budget")

    def check_response_observation(self, now):
        self.check_playback_budget(now)
        self.check_runtime_deadlines(now)
        return super().check_response_observation(now)

    def after_speech_ended(self, previous):
        before = {node["id"] for node in self.utterances if node["fired"]}
        super().after_speech_ended(previous)
        for node in self.utterances:
            rule = node.get("after") or {}
            if node["id"] in before or not node["fired"] or rule.get("speech_id") != previous["id"]:
                continue
            limit = previous["source_end_ms"] + max(float(rule.get("delay_ms", 0)),
                self.scheduler_tolerance_ms + self.plan["transport"]["audio"].get("chunk_ms", 100)) + 1000 / self.plan["sample_rate"]
            row = {"utterance_id": node["id"], "previous_speech_id": previous["id"],
                "previous_source_end_ms": previous["source_end_ms"], "source_start_ms": node["source_start_ms"],
                "latest_permitted_source_start_ms": limit, "scheduler_tolerance_ms": self.scheduler_tolerance_ms,
                "satisfied": node["source_start_ms"] <= limit + 1e-6,
                "definition": "Previous source end + max(author delay, fixed scheduler tolerance + audio chunk) + one PCM sample; execution bound, not a content deadline."}
            self.after_realization_observations.append(row)
            self.record("benchmark.after_realization_observed", **row)
            if not row["satisfied"]:
                raise base._ScenarioOutcome("after_realization_schedule_violation", "Audio after-dependency realization exceeded its frozen scheduler bound")

    def realize_speech(self, utterance, requested_start, observed_ms):
        start = super().realize_speech(utterance, requested_start, observed_ms)
        rule = utterance.get("trigger")
        if rule:
            chunk = self.plan["transport"]["audio"].get("chunk_ms", 100)
            limit = trigger_start_upper_ms(requested_start, scheduler_tolerance_ms=self.scheduler_tolerance_ms,
                                          audio_chunk_ms=chunk, sample_rate=self.plan["sample_rate"])
            row = {"schema_version": TRIGGER_CAPTURE_BOUND_VERSION, "utterance_id": utterance["id"],
                "trigger_event": rule["event"], "requested_source_start_ms": requested_start,
                "author_delay_ms": rule.get("delay_ms", 0), "eligible_observed_client_ms": observed_ms,
                "source_start_ms": start, "latest_permitted_source_start_ms": limit,
                "scheduler_tolerance_ms": self.scheduler_tolerance_ms, "audio_chunk_ms": chunk,
                "sample_rate": self.plan["sample_rate"], "satisfied": start <= limit + 1e-6,
                "definition": "Requested event source time plus complete author delay, then fixed scheduler tolerance + one audio chunk + one PCM sample; not a response-duration or decision-window deadline."}
            self.trigger_realization_observations.append(row)
            self.record("benchmark.trigger_realization_observed", **row)
            if not row["satisfied"]:
                raise base._ScenarioOutcome("trigger_realization_schedule_violation",
                    "Triggered speech capture alignment exceeded its frozen scheduler bound")
        return start

    def check_runtime_deadlines(self, now):
        if not self.benchmark_source_started:
            return
        observed = {"observed_at_client_ms": now, "required_responses": [], "triggers": [], "decisions": [],
                    "post_required_input_drain": None}
        self.runtime_deadline_observations = observed
        def enforce(row, kind):
            if now >= row["deadline_client_ms"] and not row["satisfied"]:
                self.runtime_deadline_violation = {"failure_kind": kind, **row, "observed_at_client_ms": now,
                    "client_response_cancel_sent_by_budget_guard": False}
                self.record("benchmark.runtime_deadline_exceeded", **self.runtime_deadline_violation)
                raise base._ScenarioOutcome(kind, "Frozen input-relative runtime completion deadline exceeded")
        for state in self.required_response_states(now):
            anchor = state["last_client_send_ms"]
            if not state["input_delivered"] or anchor is None:
                continue
            deadline = anchor + self.runtime_deadline_limits["response_playback_completion_timeout_ms"]
            finish = state["final_playback_finish_ms"]
            row = {**state, "anchor_client_ms": anchor, "deadline_client_ms": deadline,
                "satisfied": bool(state["satisfied"] and finish is not None and finish <= deadline),
                "binding": "Existing stage response window; complete final response and effective simulated playback must finish by the deadline."}
            observed["required_responses"].append(row)
            enforce(row, "response_playback_completion_timeout")
        speech = {row["id"]: row for row in self.utterances}
        for node in self.effective_utterances():
            rule = node.get("trigger") or {}
            anchor_node = speech.get(rule.get("after_speech_id"))
            if not anchor_node or not anchor_node["delivery_complete"] or anchor_node["last_client_send_ms"] is None:
                continue
            anchor = anchor_node["last_client_send_ms"]
            deadline = anchor + self.runtime_deadline_limits["trigger_realization_timeout_ms"]
            selection = node.get("trigger_selection") or {}
            fired_at = selection.get("eligible_observed_at_ms")
            start = self.origin_ms + node["source_start_ms"] if node["source_start_ms"] is not None else None
            row = {"utterance_id": node["id"], "anchor_speech_id": anchor_node["id"],
                "anchor_client_ms": anchor, "deadline_client_ms": deadline, "fired_observed_client_ms": fired_at,
                "realized_source_start_client_ms": start, "author_delay_ms": rule.get("delay_ms", 0),
                "satisfied": bool(node["fired"] and fired_at is not None and fired_at <= deadline and start is not None and start <= deadline),
                "binding": "Author trigger delay and observation windows are included, not added after the deadline."}
            observed["triggers"].append(row)
            enforce(row, "trigger_realization_timeout")
        for spec in self.decision_specs:
            anchor_node = speech[spec["anchor_speech_id"]]
            if not anchor_node["delivery_complete"] or anchor_node["last_client_send_ms"] is None:
                continue
            anchor = anchor_node["last_client_send_ms"]
            deadline = anchor + self.runtime_deadline_limits["trigger_realization_timeout_ms"]
            selected = self.decisions.get(spec["decision_id"], {})
            row = {"decision_id": spec["decision_id"], "anchor_client_ms": anchor, "deadline_client_ms": deadline,
                "satisfied": selected.get("status") == "selected" and selected.get("decided_at_ms", math.inf) <= deadline,
                "selected_branch_id": selected.get("selected_branch_id")}
            observed["decisions"].append(row)
            enforce(row, "trigger_realization_timeout")
        state = self.temporal_completion_base(now)
        finite_delivered = (not state["pending_speech_ids"] and not state["pending_speech_events"]
            and state["finite_tracks_delivery_complete"] and state["required_video_input_delivery_complete"]
            and len(self.decisions) == len(self.decision_specs))
        if finite_delivered:
            anchor = max(state["necessary_speech_last_client_send_completed_ms"],
                         state["finite_track_last_client_send_completed_ms"],
                         state["last_required_video_completed_client_ms"] or 0)
            deadline = anchor + self.runtime_deadline_limits["post_required_input_drain_timeout_ms"]
            settled = now >= max(self.last_server_ms, self.origin_ms + self.required_end_ms) + self.settle_ms
            last_ready_ms = max(state["final_playback_finish_ms"],
                                max(self.last_server_ms, self.origin_ms + self.required_end_ms) + self.settle_ms)
            drained = (all(row["satisfied"] for row in state["required_responses"])
                and not state["active_response_ids"] and not state["request_pending"] and not state["pending_commits"]
                and not state["ready_responses"] and not state["pending_manual_responses"]
                and self.incoming.empty() and self.temporal_raw_pending == 0 and state["output_playback_queue_empty"]
                and settled and last_ready_ms <= deadline)
            row = {"anchor_client_ms": anchor, "deadline_client_ms": deadline, "satisfied": bool(drained),
                "settled": settled, "last_server_client_ms": self.last_server_ms, "settle_ms": self.settle_ms,
                "last_output_and_settle_ready_client_ms": last_ready_ms,
                "binding": "Last actual write of finite necessary speech/tracks/required-video cohort, never the moving continuous-video tail; output/events and settle must finish within the deadline, source tail is additional."}
            observed["post_required_input_drain"] = row
            enforce(row, "post_required_input_drain_timeout")

    async def handle(self, now, message):
        result = await super().handle(now, message)
        self.check_playback_budget(self.elapsed())
        return result

    async def run(self):
        result = await super().run()
        enabled = self.temporal_config["mode"] != "identity"
        result["runtime_version"] = RUNTIME_VERSION
        result["scheduler_policy"] = {
            "tolerance_ms": self.scheduler_tolerance_ms, "independent_of_video_sample_interval": True,
            "bounds_send_start_and_outerwrite_completion": True,
            "outerwrite_completion_violation": self.outerwrite_completion_violation,
            "definition": "Absolute client scheduling tolerance includes media outerwrite completion, not server receipt or a semantic/interaction-scoring deadline."}
        result["playback_budget"] = {"limits": self.playback_budgets,
            "observed": self.observed_playback_budget(result["duration_ms"]),
            "violation": self.playback_budget_violation,
            "semantics": "A budget overrun is a technical failure, not a model-autonomous stop. Detection uses the client event loop, so the observed overrun is retained, never clipped to the budget."}
        result["runtime_deadlines"] = {"limits": self.runtime_deadline_limits,
            "observed": self.runtime_deadline_observations, "violation": self.runtime_deadline_violation,
            "classification": "Frozen technical execution bounds, not post-hoc content/interaction grading thresholds."}
        result["after_realization_observations"] = self.after_realization_observations
        result["trigger_realization_observations"] = self.trigger_realization_observations
        result["temporal"].update(schema_version=SCHEMA_VERSION, temporal_intervention_enabled=enabled)
        if not enabled:
            result["limitations"] = [line for line in result["limitations"] if line not in {
                "The first original silent audio packet is an unperturbed protocol bootstrap; QA audio is perturbed.",
                "Raw inbound socket receipt and intentionally delayed application release are different timestamps.",
            }]
            result["limitations"].append(
                "Identity scheduling injects no Temporal delay. Raw socket receipt and application release remain distinct observations; first video follows verified silent audio for protocol bootstrap.")
        decisions.write(self.output / "temporal-evidence.json", result["temporal"])
        decisions.write(self.output / "result.json", result)
        return result
