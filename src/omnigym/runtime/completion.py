"""Versioned zero-system runtime with finite-input-bound continuous completion."""
from __future__ import annotations

from copy import deepcopy
import json
import math


from . import continuous

base = continuous.base

validate_continuous_contract = continuous.validate_continuous_contract


class ContinuousEngine(continuous.ContinuousEngine):
    def __init__(self, ws, manifest, artifact, output, **kwargs):
        plan = deepcopy(manifest)
        if plan.get("instructions", "") != "" or plan.get("session", {}).get("instructions", "") != "":
            raise ValueError("Zero-system runtime rejects nonempty compiled instructions")
        # The legacy result builder hashes this internal compatibility value.
        # It is removed at the actual provider-send boundary below.
        plan["instructions"] = ""
        self.finite_tracks = []
        rate = plan.get("sample_rate", 16000)
        for track in plan.get("preparation", {}).get("tracks", []):
            start, count = track.get("at_ms"), track.get("sample_count")
            if (isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start)
                    or start < 0 or isinstance(count, bool) or not isinstance(count, int) or count <= 0):
                raise ValueError("Invalid finite prepared audio track")
            first = round(start * rate / 1000)
            end = first + count
            if end > round(plan["duration_ms"] * rate / 1000):
                raise ValueError("Finite prepared audio track exceeds bounded source")
            packets = [row for row in plan["audio_chunks"]
                       if row["start_sample"] < end and row["start_sample"] + row["sample_count"] > first]
            covered = first
            for packet in sorted(packets, key=lambda row: row["start_sample"]):
                if packet["start_sample"] > covered:
                    raise ValueError("Finite track has an uncovered audio source range")
                covered = max(covered, packet["start_sample"] + packet["sample_count"])
            if covered < end:
                raise ValueError("Finite track is not covered by compiled audio packets")
            self.finite_tracks.append({"track_id": track["id"], "path": track["path"], "sha256": track["sha256"],
                                       "source_kind": track.get("source_kind"), "declared_at_ms": start,
                                       "source_start_ms": first * 1000 / rate, "source_end_ms": end * 1000 / rate,
                                       "sample_count": count, "required_packet_indices": [row["index"] for row in packets]})
        if len({row["track_id"] for row in self.finite_tracks}) != len(self.finite_tracks):
            raise ValueError("Duplicate finite prepared track id")
        self.audio_delivery_observations = {}
        self.zero_system_payloads = []
        super().__init__(ws, plan, artifact, output, **kwargs)

    async def send(self, kind, **payload):
        payload = deepcopy(payload)
        if kind == "session.update":
            session = payload.get("session", {})
            if session.get("instructions", "") != "":
                raise base._RuntimeInvalid("Provider system instructions are forbidden")
            session.pop("instructions", None)
            self.zero_system_payloads.append(deepcopy(session))
            self.record("continuous.zero_system_session_payload", session=session,
                        instructions_field_present=False, system_message_sent=False)
        if kind == "conversation.item.create" and payload.get("item", {}).get("role") in {"system", "developer"}:
            raise base._RuntimeInvalid("Provider system/developer messages are forbidden")
        if "instructions" in payload or "instructions" in payload.get("response", {}):
            raise base._RuntimeInvalid("Provider per-response instructions are forbidden")
        await super().send(kind, **payload)

    async def deliver_audio(self, packet):
        if packet["index"] in self.audio_delivery_observations:
            raise base._RuntimeInvalid("An audio packet was delivered twice")
        await super().deliver_audio(packet)
        event = next(row for row in reversed(self.events)
                     if row["type"] == "client.input_audio_buffer.append" and row["packet_index"] == packet["index"])
        self.audio_delivery_observations[packet["index"]] = {
            "packet_index": packet["index"], "source_start_ms": packet["source_start_ms"],
            "source_end_ms": packet["source_end_ms"], "scheduled_delivery_ms": packet["scheduled_ms"],
            "client_send_started_ms": event["client_send_started_ms"],
            "client_send_completed_ms": event["client_send_completed_ms"],
            "server_receipt_confirmed": False}

    def finite_track_states(self):
        states = []
        for track in self.finite_tracks:
            delivered = [self.audio_delivery_observations[index] for index in track["required_packet_indices"]
                         if index in self.audio_delivery_observations]
            missing = [index for index in track["required_packet_indices"] if index not in self.audio_delivery_observations]
            states.append({**track, "delivered_packet_count": len(delivered), "missing_packet_indices": missing,
                           "delivery_complete": not missing,
                           "last_client_send_completed_ms": max((row["client_send_completed_ms"] for row in delivered), default=None),
                           "server_receipt_confirmed": False})
        return states

    def required_media_delivered(self):
        return super().required_media_delivered() and all(row["delivery_complete"] for row in self.finite_track_states())

    def completion_state(self, now):
        state = super().completion_state(now)
        tracks = self.finite_track_states()
        speech_end = max((row["source_end_ms"] or 0 for row in self.utterances), default=0)
        speech_sent = max((row["last_client_send_ms"] or 0 for row in self.utterances), default=0)
        track_end = max((row["source_end_ms"] for row in tracks), default=0)
        track_sent = max((row["last_client_send_completed_ms"] or 0 for row in tracks), default=0)
        interaction_end = max(self.origin_ms + max(speech_end, track_end), speech_sent, track_sent)
        tail_anchor = max(interaction_end, state["final_playback_finish_ms"])
        target = max(self.required_end_ms + self.settle_ms,
                     tail_anchor - self.origin_ms + self.continuous["tail_ms"])
        samples = [frame for frame in self.plan["frames"] if frame["source_ms"] <= target]
        sends = [frame for frame in samples if frame["scheduled_ms"] <= target]
        future = [frame for frame in samples if frame["scheduled_ms"] > target]
        covered = (target < self.source_duration_ms
                   and all(frame["index"] in self.sampled_frames for frame in samples)
                   and all(frame["index"] in self.sent_frames for frame in sends))
        tracks_complete = all(row["delivery_complete"] for row in tracks)
        state.update(complete=state["complete"] and tracks_complete and covered and now - self.origin_ms >= target,
                     finite_tracks=tracks, finite_tracks_delivery_complete=tracks_complete,
                     necessary_speech_source_end_ms=speech_end,
                     necessary_speech_last_client_send_completed_ms=speech_sent,
                     finite_track_source_end_ms=track_end, finite_track_last_client_send_completed_ms=track_sent,
                     last_required_interaction_end_ms=interaction_end, tail_anchor_client_ms=tail_anchor,
                     tail_anchor_source_ms=tail_anchor - self.origin_ms,
                     tail_anchor_definition="max(final simulated output playback finish, necessary speech source end and completed client sends, finite prepared track source end and all intersecting completed client sends)",
                     required_video_source_tail_ms=target, video_tail_covered_by_client_sends=covered,
                     video_tail_coverage_definition="Source sampled through last required interaction/playback plus tail; only video sends scheduled by that endpoint are required; prescribed input transport remains intact.",
                     expected_video_frames_sent_by_source_end=len(sends),
                     expected_latest_evidence_source_ms_at_source_end=max((frame.get("evidence_source_ms", frame["source_ms"]) for frame in sends), default=None),
                     future_video_send_indices_cancelled_at_source_end=[frame["index"] for frame in future if frame["index"] not in self.sent_frames],
                     source_end_scheduler_lateness_ms=max(0, now - self.origin_ms - target))
        return state

    async def run(self):
        result = await super().run()
        result.update(runtime_version="continuous-source-v2-zero-system",
                      instructions_sha256=None, instructions_sent=False,
                      audio_delivery_observations=list(self.audio_delivery_observations.values()),
                      zero_system={"instructions_field_sent": False, "system_message_sent": False,
                                   "provider_session_payloads": self.zero_system_payloads,
                                   "provider_default_behavior_uncontrolled": True})
        result["limitations"].append("Finite input completion uses completed client socket writes, not provider receipt acknowledgements.")
        (self.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result
