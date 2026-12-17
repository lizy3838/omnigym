"""Closed-loop exclusive decisions over the preserved continuous media engine."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import heapq
import json
import math
from pathlib import Path


from . import completion
from . import stream as base
from .decision_schema import DecisionSpec
from .decision_rules import route_rules
from .io import write

RUNTIME_VERSION = "closed-loop-v1"

def validate_response_completion_contract(plan, config):
    """Response opportunity is distinct from finishing an intentionally interrupted answer."""
    nodes = plan["utterances"]
    expected = {node["id"] for node in nodes if node.get("expects_response") is True}
    interrupted = config.get("interrupted_response_speech_ids", [])
    required = config.get("required_response_speech_ids", [])
    for name, values in (("interrupted_response_speech_ids", interrupted),
                         ("required_response_speech_ids", required)):
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values) or len(values) != len(set(values)):
            raise ValueError("Invalid or duplicate response completion IDs: " + name)
    if not set(interrupted) <= expected:
        raise ValueError("Interrupted responses must retain a declared response opportunity")
    for identifier in interrupted:
        followups = [node for node in nodes if node.get("expects_response") is True
                     and (node.get("trigger") or {}).get("event") == "response.playback_started"
                     and (node.get("trigger") or {}).get("require_completed") is False
                     and (node.get("trigger") or {}).get("after_speech_id") == identifier]
        if not followups:
            raise ValueError("Interrupted response exemption requires an observed playback-started followup: " + identifier)
    if set(required) != expected - set(interrupted) or not required:
        raise ValueError("Response completion requirements disagree with explicit interruption exemptions")
    return set(required)


def validate_continuous_contract(plan, continuous):
    validate_response_completion_contract(plan, continuous)
    compatibility = deepcopy(continuous)
    compatibility["required_response_speech_ids"] = [node["id"] for node in plan["utterances"]
                                                   if node.get("expects_response") is True]
    completion.validate_continuous_contract(plan, compatibility)
    return deepcopy(continuous)


def validate_decisions(plan, artifact):
    metadata = plan.get("preparation", {}).get("decision_metadata")
    if metadata is None:
        if (Path(artifact) / "decisions.json").exists():
            raise ValueError("Unbound decisions.json must not be ignored")
        return []
    if not isinstance(metadata, dict) or metadata.get("path") != "decisions.json":
        raise ValueError("Decision metadata must use decisions.json")
    data = (Path(artifact) / "decisions.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata.get("sha256"):
        raise ValueError("Decision metadata hash mismatch")
    value = json.loads(data)
    decisions = value.get("decisions") if isinstance(value, dict) else None
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1 or not isinstance(decisions, list) or len(decisions) > 1:
        raise ValueError("Exactly zero or one finite decision is supported")
    speech = {row["id"]: row for row in plan["utterances"]}
    decisions = [DecisionSpec.model_validate(row).model_dump(mode="json") for row in decisions]
    for decision in decisions:
        if not isinstance(decision.get("decision_id"), str) or not decision["decision_id"]:
            raise ValueError("A decision requires an identity")
        kind = decision.get("kind")
        if kind not in {"reference_clarification", "visual_unidentifiable", "side_talk_playback", "explicit_rules"}:
            raise ValueError("Unknown decision kind")
        if decision.get("selector_version") != "omnigym-decision-v2":
            raise ValueError("Unknown decision selector version")
        anchor = decision.get("anchor_speech_id")
        if anchor not in speech or speech[anchor].get("expects_response") is not True:
            raise ValueError("Decision anchor must require a response")
        branches = decision.get("branches", [])
        if not 2 <= len(branches) <= 8 or len({row.get("branch_id") for row in branches}) != len(branches):
            raise ValueError("Decision requires two to eight distinct branches")
        ids = set()
        for branch in branches:
            nodes = branch.get("utterance_ids", [])
            if not isinstance(branch.get("branch_id"), str) or not branch["branch_id"] or len(nodes) != 1:
                raise ValueError("Each branch must contain one terminal utterance")
            identifier = nodes[0]
            if identifier not in speech or identifier in ids or identifier == anchor:
                raise ValueError("Branch speech must be present, disjoint and not the anchor")
            ids.add(identifier)
            node = speech[identifier]
            trigger = node.get("trigger") or {}
            if (node.get("at_ms") is not None or node.get("after") is not None
                    or node.get("expects_response") is not True
                    or trigger.get("event") != "response.playback_finished"
                    or trigger.get("after_speech_id") != anchor or trigger.get("require_completed") is not True):
                raise ValueError("Branch roots require completed anchor playback triggers")
        for node in speech.values():
            dependencies = (node.get("after") or {}).get("speech_id"), (node.get("trigger") or {}).get("after_speech_id")
            if any(identifier in ids for identifier in dependencies):
                raise ValueError("Terminal decision branches cannot have descendants or merges")
        observation = decision.get("observation", {})
        for field in ("timeout_ms", "window_start_offset_ms"):
            number = observation.get(field, 0)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
                raise ValueError("Invalid decision observation time")
        if observation.get("timeout_ms", 0) <= 0:
            raise ValueError("Decision response timeout must be positive")
        if observation.get("response_binding") == "playback_started_in_closed_window":
            duration = observation.get("window_duration_ms")
            if (observation.get("window_origin") != "anchor_response_playback_finished"
                    or isinstance(duration, bool) or not isinstance(duration, (int, float))
                    or not math.isfinite(duration) or duration <= 0):
                raise ValueError("Side-talk needs a fixed playback-origin observation window")
            earliest = observation.get("window_start_offset_ms", 0) + duration
            if any(speech[row["utterance_ids"][0]]["trigger"].get("delay_ms", 0) < earliest for row in branches):
                raise ValueError("Side-talk branch speech must start after the entire observation window")
        elif (observation.get("response_binding") != "first_created_after_anchor_delivery"
              or observation.get("require_completed") is not True
              or observation.get("require_playback_finished") is not True):
            raise ValueError("Text decisions require stable completed anchor playback")
    return deepcopy(decisions)


class ContinuousEngine(completion.ContinuousEngine):
    def __init__(self, ws, manifest, artifact, output, **kwargs):
        self.decision_specs = validate_decisions(manifest, artifact)
        continuous = validate_continuous_contract(manifest, kwargs["continuous"])
        exempt = set(continuous.get("interrupted_response_speech_ids", []))
        if exempt & {spec["anchor_speech_id"] for spec in self.decision_specs}:
            raise ValueError("Decision anchors cannot exempt their completed response requirement")
        self.decisions = {}
        self.membership = {}
        self.playback_snapshots = {}
        self.playback_start_evidence = []
        self.decision_anchor_ids = {}
        self.playback_trigger_cache = []
        self.observation_open = True
        for decision in self.decision_specs:
            for branch in decision["branches"]:
                for identifier in branch["utterance_ids"]:
                    self.membership[identifier] = (decision["decision_id"], branch["branch_id"])
        # The pinned engine validates its original all-responses contract. Adapt
        # only this instance, then restore the stricter authored completion set.
        compatibility = deepcopy(continuous)
        compatibility["required_response_speech_ids"] = [node["id"] for node in manifest["utterances"]
                                                       if node.get("expects_response") is True]
        kwargs["continuous"] = compatibility
        super().__init__(ws, manifest, artifact, output, **kwargs)
        self.continuous = continuous
        for node in self.utterances:
            if node["id"] in self.membership:
                decision_id, branch_id = self.membership[node["id"]]
                node.update(execution_state="pending_decision", decision_id=decision_id, branch_id=branch_id)
        self.refresh_requirements()

    def allowed(self, node):
        membership = self.membership.get(node["id"])
        if membership is None:
            return True
        decision = self.decisions.get(membership[0])
        return bool(decision and decision["selected_branch_id"] == membership[1])

    def effective_utterances(self):
        return [node for node in self.utterances if self.allowed(node)]

    def refresh_requirements(self):
        self.required_response_ids = (set(self.continuous["required_response_speech_ids"])
                                      & {node["id"] for node in self.effective_utterances()})
        self.required_end_ms = max((node["source_end_ms"] or 0 for node in self.effective_utterances()), default=0)

    def record(self, kind, **fields):
        if kind == "trigger.unfulfilled" and fields.get("utterance_id") in self.membership:
            membership = self.membership[fields["utterance_id"]]
            selected = self.decisions.get(membership[0], {}).get("selected_branch_id")
            if selected is not None and selected != membership[1]:
                kind = "speech.skipped_by_branch"
                fields.update(decision_id=membership[0], branch_id=membership[1], reason="unselected_branch")
        return super().record(kind, **fields)

    def playback_started(self, response_id, started_ms):
        seen = {row["chunk_index"] for row in self.playback_start_evidence}
        for index, chunk in enumerate(self.playback.chunks):
            if (index not in seen and chunk.response_id == response_id and chunk.start_ms == started_ms
                    and chunk.started and chunk.pcm):
                self.playback_start_evidence.append({"response_id": response_id, "chunk_index": index,
                    "started_ms": started_ms, "observed_at_ms": self.elapsed(), "simulated": True,
                    "definition": "Nonempty PCM chunk onset, not necessarily a response's first audio onset"})
        super().playback_started(response_id, started_ms)

    def playback_finished(self, response_id, finished_ms):
        row = self.responses[response_id]
        snapshot = deepcopy(row)
        snapshot["playback_finished_ms"] = finished_ms
        snapshot["snapshot_observed_at_ms"] = self.elapsed()
        self.playback_snapshots.setdefault(response_id, snapshot)
        super().playback_finished(response_id, finished_ms)

    async def handle(self, now, message):
        if isinstance(message, dict) and message.get("type") == "response.audio.delta" and message.get("delta"):
            rid = message.get("response_id") or (message.get("response") or {}).get("id")
            row = self.responses.get(rid)
            if row is not None and row.get("done_received_ms") is not None:
                self.record("decision.audio_after_terminal_rejected", t_ms=now, response_id=rid,
                            terminal_received_ms=row["done_received_ms"], reason="terminal_playback_evidence_is_no_longer_valid")
                raise base._RuntimeInvalid("Output audio arrived after its terminal response event")
        return await super().handle(now, message)

    def trigger(self, name, row, now):
        if name == "response.playback_finished":
            self.playback_trigger_cache.append((name, deepcopy(row), now))
        for node in self.utterances:
            self.fire_trigger(node, name, row, now)

    def fire_trigger(self, node, name, row, event_ms):
        rule = node.get("trigger")
        if node["fired"] or not self.allowed(node) or not rule or rule["event"] != name:
            return
        # A guarded root must use the exact response frozen by its decision.
        if node["id"] in self.membership:
            decision = self.decisions[self.membership[node["id"]][0]]
            if row["response_id"] != decision["evidence"].get("anchor_response_id"):
                return
        reason, context = self.trigger_eligibility(rule, row)
        if reason is not None:
            return
        if name == "response.text_contains" and not any(term in row["text"] for term in rule.get("contains_any", [])):
            return
        observed = max(event_ms, self.elapsed())
        requested = event_ms - self.origin_ms + float(rule.get("delay_ms", 0))
        start = self.realize_speech(node, requested, observed)
        node["execution_state"] = "selected" if node["id"] in self.membership else "executed"
        node["trigger_selection"] = {"response_id": row["response_id"], "response_index": row["index"],
            "event": name, "event_ms": event_ms, "eligible_observed_at_ms": observed, **context,
            "definition": "Observed anchor association; guarded speech released only after immutable branch decision."}
        self.record("trigger.fired", t_ms=observed, utterance_id=node["id"], trigger_event=name,
                    response_id=row["response_id"], response_index=row["index"], **context,
                    requested_source_ms=requested, source_start_ms=start, realized_at_ms=self.elapsed(),
                    capture_alignment_delay_ms=start - requested)

    def choose(self, spec, *, status, branch_id, rule, reason, evidence, now, fallback=False, activate=True):
        identifier = spec["decision_id"]
        if identifier in self.decisions:
            return
        skipped = [node for branch in spec["branches"] if branch["branch_id"] != branch_id for node in branch["utterance_ids"]]
        decision = {"decision_id": identifier, "status": status, "selected_branch_id": branch_id,
                    "decided_at_ms": now, "matched_rule": rule, "reason": reason,
                    "response_ids": evidence.get("response_ids", []), "evidence": deepcopy(evidence),
                    "skipped_utterance_ids": skipped, "fallback": fallback,
                    "selector_version": spec["selector_version"], "selection_correct": None,
                    "selection_review": "pending_review",
                    "selected_utterance_ids": [node for branch in spec["branches"] if branch["branch_id"] == branch_id for node in branch["utterance_ids"]],
                    "skipped_branch_ids": [branch["branch_id"] for branch in spec["branches"] if branch["branch_id"] != branch_id],
                    "matched_rule_ids": evidence.get("selector", {}).get("matched_rule_ids", []),
                    "default_selected": spec["selector_version"] == "omnigym-decision-v2" and status == "selected" and rule == "default"}
        self.decisions[identifier] = decision
        for node in self.utterances:
            if node["id"] in skipped:
                if node["fired"] or node["first_client_send_ms"] is not None:
                    raise base._RuntimeInvalid("Unselected branch already executed")
                node["execution_state"] = "skipped_by_branch"
            elif self.membership.get(node["id"], (None,))[0] == identifier:
                node["execution_state"] = "selected_pending"
        self.refresh_requirements()
        if not self.log.closed:
            self.record("decision.resolved", **decision)
        if activate:
            for name, row, event_ms in self.playback_trigger_cache:
                for node in self.utterances:
                    if self.membership.get(node["id"], (None,))[0] == identifier:
                        self.fire_trigger(node, name, row, event_ms)

    def poll_decisions(self, now):
        now = max(now, self.elapsed())
        for spec in self.decision_specs:
            identifier = spec["decision_id"]
            if identifier in self.decisions:
                continue
            anchor = next(node for node in self.utterances if node["id"] == spec["anchor_speech_id"])
            boundary = anchor["last_client_send_ms"]
            if not anchor["delivery_complete"] or boundary is None:
                continue
            candidates = [row for row in self.responses.values() if row["created_event_observed"] and boundary <= row["created_received_ms"] <= now]
            if candidates and identifier not in self.decision_anchor_ids:
                first = min(candidates, key=lambda row: (row["created_received_ms"], row["index"]))
                self.decision_anchor_ids[identifier] = first["response_id"]
            rid = self.decision_anchor_ids.get(identifier)
            snapshot = self.playback_snapshots.get(rid)
            observation = spec["observation"]
            deadline = boundary + observation["timeout_ms"]
            valid = bool(snapshot and snapshot["status"] == "completed" and snapshot["done_received_ms"] is not None
                         and rid in self.playback.finished_responses and snapshot["audio_samples"] > 0
                         and max(snapshot["playback_finished_ms"], snapshot["done_received_ms"],
                                 snapshot["snapshot_observed_at_ms"]) <= min(deadline, now))
            if valid:
                evidence = {"as_of_ms": now, "anchor_speech_id": anchor["id"],
                            "anchor_last_client_send_ms": boundary, "anchor_response_id": rid,
                            "response_ids": [rid], "anchor_response_snapshot": deepcopy(snapshot),
                            "anchor_observation_deadline_ms": deadline,
                            "binding": "first_created_after_anchor_delivery", "observation_complete": True}
                if observation.get("response_binding") == "playback_started_in_closed_window":
                    start = snapshot["playback_finished_ms"] + observation.get("window_start_offset_ms", 0)
                    end = start + observation["window_duration_ms"]
                    if now < end or not self.incoming.empty():
                        continue
                    covered = self.observation_open and (self.receiver is None or not self.receiver.done())
                    if not covered:
                        evidence.update(window_start_ms=start, window_end_ms=end, window_closed=True,
                                        observation_complete=False)
                        self.choose(spec, status="unresolved", branch_id=spec["fallback_branch_id"],
                                    rule="side_talk_observation_incomplete", reason="Local receiver coverage ended before decision",
                                    evidence=evidence, now=now, fallback=True, activate=False)
                        raise base._ScenarioOutcome("decision_observation_incomplete", "Cannot infer silence without complete local observation")
                    starts = []
                    for row in self.playback_start_evidence:
                        chunk = self.playback.chunks[row["chunk_index"]]
                        stop = min(end, now, chunk.end_ms, chunk.stopped_ms if chunk.stopped_ms is not None else chunk.end_ms)
                        count = len(chunk.pcm) // 2
                        samples = count if stop >= chunk.end_ms else min(count, math.floor(max(0, stop - chunk.start_ms) * base.OUTPUT_RATE / 1000))
                        if start <= row["started_ms"] < end and row["observed_at_ms"] <= now and samples > 0:
                            starts.append({**row, "effective_played_samples_by_window_end": samples,
                                           "effective_playback_end_by_window_end_ms": stop})
                    evidence.update(window_start_ms=start, window_end_ms=end, window_closed=True,
                                    observation_complete=covered, playback_starts=deepcopy(starts),
                                    coverage_definition="Local receiver remained open, queued events drained, and simulated playback advanced through the fixed endpoint; provider receipt is unobserved")
                    evidence["response_ids"] = list(dict.fromkeys([rid] + [row["response_id"] for row in starts]))
                selection = route_rules(spec, evidence)
                evidence["selector"] = selection["evidence"]
                fallback = selection["status"] != "selected"
                branch = selection["selected_branch_id"]
                self.choose(spec, status=selection["status"], branch_id=branch, rule=selection["matched_rule"],
                            reason=selection["reason"], evidence=evidence, now=now, fallback=fallback)
            elif now >= deadline:
                self.choose(spec, status="unresolved", branch_id=spec["fallback_branch_id"], rule="anchor_response_timeout",
                            reason="Missing completed and genuinely finished anchor playback; absence is not silence",
                            evidence={"as_of_ms": now, "anchor_speech_id": anchor["id"], "anchor_response_id": rid,
                                      "response_ids": [rid] if rid else [], "anchor_last_client_send_ms": boundary,
                                      "anchor_observation_deadline_ms": deadline,
                                      "late_anchor_response_snapshot": deepcopy(snapshot),
                                      "observation_complete": False}, now=now, fallback=True, activate=False)
                raise base._ScenarioOutcome("decision_anchor_unavailable", "No stable playable anchor response before decision deadline")

    def required_media_delivered(self):
        return (len(self.decisions) == len(self.decision_specs)
                and all(node["fired"] and node["delivery_complete"] for node in self.effective_utterances())
                and all(row["delivery_complete"] for row in self.finite_track_states()))

    def observation_deadline_ms(self):
        end = self.origin_ms + self.required_end_ms
        if self.manual_commit_policy == "after_required_media" and self.manual_commit_sent_ms is not None:
            end = max(end, self.manual_commit_sent_ms)
        for node in self.effective_utterances():
            rule = node.get("trigger")
            if node["fired"] or not rule or rule["event"] != "response.playback_finished":
                continue
            for row in self.responses.values():
                if self.trigger_eligibility(rule, row)[0] is None:
                    finish = self.playback.expected_finish_ms(row["response_id"])
                    if finish is not None:
                        end = max(end, finish + float(rule.get("delay_ms", 0)))
        return max([end + self.response_grace_s * 1000,
                    *(window["deadline_ms"] for window in self.response_observation_windows(self.elapsed())
                      if window["deadline_ms"] is not None)])

    def completion_state(self, now):
        if not self.decision_specs:
            return super().completion_state(now)
        nodes = self.effective_utterances()
        states = self.required_response_states(now)
        tracks = self.finite_track_states()
        pending = [node["id"] for node in nodes if not node["fired"] or not node["delivery_complete"]]
        pending_events = [data["id"] for _, _, _, kind, data in self.heap if kind in {"user.start", "user.end"}]
        queue_empty = all(chunk.finished or chunk.stopped_ms is not None for chunk in self.playback.chunks)
        playback_end = max([self.playback.tail_ms] + [row["final_playback_finish_ms"] or 0 for row in states])
        speech_end = max((node["source_end_ms"] or 0 for node in nodes), default=0)
        speech_sent = max((node["last_client_send_ms"] or 0 for node in nodes), default=0)
        track_end = max((row["source_end_ms"] for row in tracks), default=0)
        track_sent = max((row["last_client_send_completed_ms"] or 0 for row in tracks), default=0)
        interaction_end = max(self.origin_ms + max(speech_end, track_end), speech_sent, track_sent)
        tail_anchor = max(interaction_end, playback_end)
        target = max(self.required_end_ms + self.settle_ms, tail_anchor - self.origin_ms + self.continuous["tail_ms"])
        samples = [frame for frame in self.plan["frames"] if frame["source_ms"] <= target]
        sends = [frame for frame in samples if frame["scheduled_ms"] <= target]
        future = [frame for frame in samples if frame["scheduled_ms"] > target]
        covered = (target < self.source_duration_ms and all(frame["index"] in self.sampled_frames for frame in samples)
                   and all(frame["index"] in self.sent_frames for frame in sends))
        unresolved = bool(self.active or self.request_pending or self.pending_commits or self.ready_responses or self.pending_manual_response_ids)
        settled = now >= max(self.last_server_ms, self.origin_ms + self.required_end_ms) + self.settle_ms
        complete = (len(self.decisions) == len(self.decision_specs) and not pending and not pending_events
                    and all(row["satisfied"] for row in states) and not unresolved and self.incoming.empty()
                    and queue_empty and settled and covered and all(row["delivery_complete"] for row in tracks)
                    and now - self.origin_ms >= target)
        return {"complete": complete, "required_responses": states, "pending_speech_ids": pending,
                "pending_speech_events": pending_events, "effective_required_speech_ids": [node["id"] for node in nodes],
                "effective_required_response_speech_ids": sorted(self.required_response_ids),
                "decisions_evaluated": len(self.decisions) == len(self.decision_specs),
                "decision_resolution_complete": len(self.decisions) == len(self.decision_specs) and all(row["status"] == "selected" for row in self.decisions.values()),
                "active_response_ids": sorted(self.active), "request_pending": self.request_pending,
                "pending_commits": len(self.pending_commits), "ready_responses": len(self.ready_responses),
                "pending_manual_responses": len(self.pending_manual_response_ids), "received_event_queue_empty": self.incoming.empty(),
                "output_playback_queue_empty": queue_empty, "final_playback_finish_ms": playback_end,
                "finite_tracks": tracks, "finite_tracks_delivery_complete": all(row["delivery_complete"] for row in tracks),
                "necessary_speech_source_end_ms": speech_end, "necessary_speech_last_client_send_completed_ms": speech_sent,
                "finite_track_source_end_ms": track_end, "finite_track_last_client_send_completed_ms": track_sent,
                "last_required_interaction_end_ms": interaction_end, "tail_anchor_client_ms": tail_anchor,
                "tail_anchor_source_ms": tail_anchor - self.origin_ms, "required_video_source_tail_ms": target,
                "video_tail_covered_by_client_sends": covered,
                "tail_anchor_definition": "max(selected-path necessary input and finite-track completed client sends, final simulated playback finish)",
                "video_tail_coverage_definition": "Independent native source clock continues through selected-path input/playback plus tail; discrete sampling stays at frozen FPS.",
                "expected_video_frames_sent_by_source_end": len(sends),
                "expected_latest_evidence_source_ms_at_source_end": max((frame.get("evidence_source_ms", frame["source_ms"]) for frame in sends), default=None),
                "future_video_send_indices_cancelled_at_source_end": [frame["index"] for frame in future if frame["index"] not in self.sent_frames],
                "source_end_scheduler_lateness_ms": max(0, now - self.origin_ms - target),
                "last_sampled_source_ms": max((frame["source_ms"] for frame in self.sampled_frames.values()), default=None),
                "last_sent_source_ms": max((frame["source_ms"] for frame in self.sent_frames.values()), default=None),
                "last_sent_evidence_source_ms": max((frame.get("evidence_source_ms", frame["source_ms"]) for frame in self.sent_frames.values()), default=None),
                "source_clock_at_finish_ms": now - self.origin_ms, "source_clock_rate": 1.0,
                "server_video_receipt_confirmed": False, "model_visual_evidence_confirmed": False}

    async def continuous_loop(self):
        while True:
            while not self.incoming.empty():
                await self.handle(*self.incoming.get_nowait())
            now = self.elapsed()
            self.playback.advance(now)
            self.poll_decisions(now)
            self.check_response_observation(now)
            if self.finished(now):
                if self.final_completion["source_end_scheduler_lateness_ms"] > self.scheduler_tolerance_ms:
                    raise base._ScenarioOutcome("source_schedule_violation", "Source endpoint exceeded by scheduler delay")
                for index in self.final_completion["future_video_send_indices_cancelled_at_source_end"]:
                    frame = self.sampled_frames[index]
                    self.record("continuous.video_send_cancelled_at_source_end", frame_index=index,
                                source_ms=frame["source_ms"], scheduled_ms=frame["scheduled_ms"],
                                source_end_ms=self.final_completion["required_video_source_tail_ms"],
                                reason="prescribed_transport_send_falls_after_source_endpoint", server_receipt_confirmed=False)
                self.record("continuous.completed", **self.final_completion)
                return
            source_now = now - self.origin_ms
            if source_now >= self.source_duration_ms:
                self.source_exhausted = True
                raise base._ScenarioOutcome("video_source_exhausted", "Bounded source exhausted before selected path and tail completed")
            if source_now >= self.max_duration_s * 1000:
                raise base._ScenarioOutcome("continuous_timeout", "Continuous deadline reached with unfinished requirements")
            missing = [node["id"] for node in self.effective_utterances() if not node["fired"]]
            if missing and now > self.observation_deadline_ms():
                raise base._ScenarioOutcome("missing_trigger", "Required selected-path speech never fired: " + ",".join(missing))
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

    def finalize_unresolved(self, now):
        for spec in self.decision_specs:
            if spec["decision_id"] not in self.decisions:
                rid = self.decision_anchor_ids.get(spec["decision_id"])
                self.choose(spec, status="unresolved", branch_id=spec["fallback_branch_id"], rule="incomplete_observation",
                            reason="Runtime ended before complete decision evidence was available", evidence={
                                "as_of_ms": now, "response_ids": [rid] if rid else [],
                                "anchor_response_id": rid, "observation_complete": False},
                            now=now, fallback=True, activate=False)

    async def run(self):
        result = await super().run()
        self.observation_open = False
        self.finalize_unresolved(result["duration_ms"])
        if self.decision_specs:
            self.final_completion = self.completion_state(result["duration_ms"])
        complete = bool(result["scenario_complete"] and self.final_completion and self.final_completion["complete"])
        resolved = all(row["status"] == "selected" for row in self.decisions.values())
        result.update(runtime_version=RUNTIME_VERSION, finalized=False, engine_finalized=True, decisions=list(self.decisions.values()),
                      continuous_completion=self.final_completion,
                      path_complete=complete, decision_resolution_complete=resolved,
                      scenario_complete=complete and resolved, success=bool(result["success"] and complete and resolved),
                      selection_correct=None, selection_review="pending_review",
                      effective_required_speech_ids=[node["id"] for node in self.effective_utterances()],
                      effective_required_response_speech_ids=sorted(self.required_response_ids),
                      input_complete=self.required_media_delivered(),
                      missing_triggers=[node["id"] for node in self.effective_utterances() if (node.get("trigger") or node.get("after")) and not node["fired"]],
                      utterances=[{key: value for key, value in node.items() if key not in {"samples", "delivered_ranges"}} for node in self.utterances])
        if complete and not resolved and not result.get("failure_kind"):
            result["failure_kind"] = "decision_unresolved"
        write(self.output / "result.json", result)
        return result
