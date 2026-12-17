"""Bind the authored criteria and measured client-side events into a single review packet."""
import json
from pathlib import Path

from .acoustics import retained_asr
from .judge import compact, sha
from .playback import member, read_pcm, reconstruct
from .timing import interruption_events


def _fields(row, names):
    return {name: row[name] for name in names.split() if name in row}


def _clock(origin, rate, source):
    return origin + source/rate if origin is not None and rate and source is not None else None


def _utterances(condition, result):
    metadata = {u.get("utterance_id", u.get("id")): u for u in condition["interaction"]["utterances"]}
    traces = {u["id"]: u for u in result["utterances"]}
    rows = []
    for uid in dict.fromkeys([*metadata, *traces]):
        meta, trace = metadata.get(uid, {}), traces.get(uid, {})
        row = {**_fields(meta, "speaker_role speaker_id addressee text evidence_refs"),
               **_fields(trace, "source_start_ms source_end_ms first_client_send_ms last_client_send_ms delivery_complete "
                                "expects_response clear_playback fired verified_client_audio"), "id": uid}
        asset = meta.get("asset", {})
        rate = asset.get("sample_rate_hz")
        start = trace.get("source_start_ms")
        origin = result.get("source_origin_ms")
        speed = result.get("source_clock_rate")
        row["source_question_start_client_ms"] = _clock(origin, speed, start)
        row["source_question_end_client_ms"] = _clock(origin, speed, trace.get("source_end_ms"))
        for edge, name in (("start","active_start_sample"),("end","active_end_sample_exclusive")):
            source = start+asset[name]*1000/rate if start is not None and rate and asset.get(name) is not None else None
            field = f"active_speech_{edge}_client_ms"
            row[field] = trace.get(field, _clock(origin, speed, source))
            delivery = next((p for p in result.get("audio_delivery_observations", []) if source is not None and
                             p["source_start_ms"] < source <= p["source_end_ms"] + .001), {})
            row[f"active_speech_{edge}_packet_send_client_ms"] = delivery.get("client_send_completed_ms")
        rows.append(row)
    return rows


def _responses(run_dir, result, observations):
    playback = result["playback"]
    rate = playback.get("sample_rate")
    sim = None
    sim_name = playback.get("audio_wav") or playback.get("wav")
    if sim_name and (rate is not None or result["technical_completed"]):
        try:
            sim_data = member(run_dir, sim_name)
        except FileNotFoundError:
            if result["technical_completed"]:
                raise
            sim_data = None
        if sim_data is not None:
            sim_rate, sim = read_pcm(sim_data)
        else:
            sim_rate = rate
        if sim_rate != rate:
            raise ValueError("Playback WAV sample rate disagrees with ledger")
    responses = []
    for raw in result["responses"]:
        rid = raw["response_id"]
        if result["technical_completed"] is False and (not rate or "packets" not in raw or
                                                        (raw.get("audio_samples") and not raw.get("audio_wav"))):
            if rid in observations:
                raise ValueError("Cannot bind a retained-PCM supplement without the packet evidence")
            responses.append({**_fields(raw, "response_id index status created_received_ms done_received_ms"),
                              "retained_samples": None, "retained_interval_bindings": [],
                              "first_nonzero_simulated_playback_ms": None, "last_nonzero_simulated_playback_ms": None,
                              "audible_text": None, "received_caption": raw.get("text"),
                              "caption_basis": "retention_unavailable_after_failure"})
            continue
        pcm = b""
        if raw.get("audio_wav"):
            actual_rate, pcm = read_pcm(member(run_dir, raw["audio_wav"]))
            if actual_rate != rate:
                raise ValueError("Response sample rate disagrees with session")
        kept, verified = reconstruct(pcm, rate, raw["packets"], sim)
        if len(pcm)//2 != raw.get("audio_samples", len(pcm)//2):
            raise ValueError("Response sample count differs from the WAV")
        # Full provider captions are valid only when each packet was retained;
        # allow at most one sample of integer rounding on a nonempty packet.
        rounding = bool(kept) and all((p["received_samples"] == 0 or p["retained_samples"] > 0) and
                        p["received_samples"] - p["retained_samples"] <= 1 for p in raw["packets"])
        caption = raw.get("audio_transcript") or raw.get("text") or None
        row = {**verified, **_fields(raw, "response_id index status done_received_ms cancel_origin client_cancel_requested_ms"),
               "created_received_ms": raw.get("created_received_ms", raw.get("created_ms")),
               "audible_text": caption if rounding and verified["first_nonzero_simulated_playback_ms"] is not None else None,
               "caption_basis": "full_retention" if rounding else "truncated_or_unplayed",
               "received_caption": caption, "packet_edge_rounding_only": rounding and not verified["full_audio_retained"]}
        obs = observations.get(rid)
        if obs:
            if obs.get("retained_pcm_sha256") != sha(kept) or not obs.get("method") or not obs.get("observer"):
                raise ValueError("Supplement must identify the exact retained PCM, method and observer")
            row["retained_observation"] = _fields(obs, "method observer text speech_intervals_ms limitations")
            if kept and obs.get("text") is not None:
                row["audible_text"] = obs["text"]
                row["caption_basis"] = "hash_bound_retained_observation"
        if not row["audible_text"] and not obs:
            asr = retained_asr(kept, rate, raw["packets"])
            if asr is not None:
                row["retained_asr"] = asr
                row["caption_basis"] = "retained_asr_review_required"
        responses.append(row)
    if observations.keys() - {r["response_id"] for r in responses}:
        raise ValueError("Supplement contains an unknown response ID")
    return responses


def _visual(oracle, result):
    frames = [_fields(f, "frame_index source_time_ms original_pts_ms pts time_base model_frame_sha256 client_send_completed_ms")
              for f in result.get("video_delivery_observations", []) if f.get("model_frame_sha256") and f.get("native_send_completed") is True and
              f.get("client_send_completed_ms") is not None]
    timed = [f for f in frames if f.get("original_pts_ms") is not None]
    annotations = []
    for ref in oracle.get("evidence", []):
        target = ref.get("original_source_ms")
        nearest = min(timed, key=lambda f: abs(f["original_pts_ms"]-target)) if timed and target is not None else None
        annotations.append({**_fields(ref, "id source_ms original_source_ms original_source_pts original_source_time_base "
                                          "sha256 visual_review description claim"), "nearest_sent_frame": nearest})
    return {"annotations": annotations, "sent_frames": frames, "server_receipt_confirmed": False,
            "association_limit": "Nearest sampled frame on the original source PTS. Transformations can change its visible contents."}


def _review_view(packet, aliases, field=None):
    """Withhold administrative labels and alias response IDs without changing transcripts."""
    hidden = {"condition_id", "criterion_id", "provider", "model", "severity", "group", "case_id"}
    if isinstance(packet, list):
        return [_review_view(item, aliases, field) for item in packet]
    if isinstance(packet, dict):
        return {key: _review_view(value, aliases, key) for key, value in packet.items()
                if key not in hidden and not (key == "kind" and field == "metric_contract")}
    if isinstance(packet, str) and field and (field.endswith(("response_id", "response_ids")) or field == "anchor_candidates"):
        return aliases.get(packet, packet)
    return packet


def build_packet(condition, run_dir):
    run_dir = Path(run_dir)
    data = (run_dir / "result.json").read_bytes()
    result = json.loads(data)
    if result["condition_id"] != condition["id"]:
        raise ValueError("Execution and evaluator condition IDs differ")
    condition_hash = sha(compact(condition).encode())
    if result.get("condition_sha256") != condition_hash:
        raise ValueError("Execution does not match this version of the frozen condition")
    technical = result.get("technical_completed")
    if technical is None:
        flags = [result.get(k) for k in ("success", "protocol_success", "scenario_complete")]
        if any(v is False for v in flags):
            technical = False
        elif all(v is True for v in flags):
            technical = True
    if type(technical) is not bool:
        raise ValueError("Execution lacks a determinate technical completion record")
    result["technical_completed"] = technical
    trace_fields = {"utterances": [], "responses": [], "decisions": [], "events": [], "playback": {},
                    "response_observation_windows": [], "continuous_completion": {}, "effective_required_speech_ids": None}
    missing = [name for name in trace_fields if name not in result]
    if missing and technical:
        raise ValueError(f"Completed execution lacks trace evidence: {missing}")
    for name in missing:
        result[name] = trace_fields[name]
    result_hash = sha(data)
    supplement = run_dir / "review-observations.json"
    obs = {}
    if supplement.exists():
        obs = json.loads(supplement.read_bytes())
        if obs["result_sha256"] != result_hash:
            raise ValueError("Supplement addresses a different execution")
    oracle, cont = condition["oracle"], condition["continuous"]
    utterances = _utterances(condition, result)
    responses = _responses(run_dir, result, obs.get("responses", {}))
    for response in responses:
        onset, end = response["first_nonzero_simulated_playback_ms"], response["last_nonzero_simulated_playback_ms"]
        probes = []
        for u in utterances:
            lo, hi = u.get("active_speech_start_client_ms"), u.get("active_speech_end_client_ms")
            if u.get("speaker_role") != "primary_user" or None in (lo, hi, onset, end) or onset >= hi or end < lo:
                continue
            probes.append({"utterance_id": u["id"], "primary_active_window_client_ms": [lo, hi],
                           "first_retained_nonzero_ms": onset, "last_retained_nonzero_ms": end,
                           "response_audio_began_before_user": onset < lo,
                           "limitation": "Nonzero audio may be a tone. Substantive speech onset needs acoustic evidence."})
        response["ordinary_overlap_candidates"] = probes
    routes = {d["decision_id"]: d.get("selected_branch_id") for d in result["decisions"]}
    us = {u["id"]: u for u in utterances}
    stages = []
    for authored in oracle["stages"]:
        did = authored.get("decision_id")
        active = True if not did else None if routes.get(did) is None else routes[did] == authored.get("branch_id")
        stages.append({**authored, "active_path": active, "is_final_intent_target": authored["id"] in oracle["final_intent_stage_ids"],
                       "delivered": us[authored["utterance_id"]].get("delivery_complete")})
    windows = result["response_observation_windows"]
    known = {r["response_id"] for r in responses}
    if len(known) != len(responses) or any(set(w["candidate_response_ids"]) - known for w in windows):
        raise ValueError("Unknown or duplicate response ID in observation windows")
    triggers = {e["utterance_id"]: e.get("response_id") for e in result["events"] if e["type"] == "trigger.fired"}
    interruptions = interruption_events(oracle, utterances, responses, triggers, result["playback"].get("render_cutoff_ms"))
    audit = result["continuous_completion"]
    required = result["effective_required_speech_ids"]
    if (technical or required is not None) and not isinstance(required, list):
        raise ValueError("Invalid required-speech audit")
    delivery = all(us.get(uid, {}).get("delivery_complete") is True for uid in (required or []))
    scenario_terminal = technical and result.get("success") is False
    if scenario_terminal:
        # An observed opportunity may end with no reply or a guard miss. Downstream
        # responsive inputs then remain unrealized, even in an assessable execution.
        if not windows or not any(u.get("delivery_complete") for u in us.values()):
            raise ValueError("Assessable terminal scenario lacks observed input and response windows")
    elif technical and (not delivery or audit.get("output_playback_queue_empty") is False or result.get("error")):
        raise ValueError("Positive technical completion contradicts the input or playback trace")
    packet = {"stage_contracts": stages, "final_intent": oracle.get("final_intent"),
              "final_intent_stage_ids": oracle["final_intent_stage_ids"], "metric_contract": condition["metric_contract"],
              "technical_completed": technical, "effective_required_speech_ids": required,
              "frozen_required_speech_ids": cont.get("required_speech_ids"),
              "effective_required_response_speech_ids": result.get("effective_required_response_speech_ids"),
              "frozen_required_response_speech_ids": cont.get("required_response_speech_ids"), "decisions":
              [_fields(d, "decision_id selected_branch_id status") for d in result["decisions"]],
              "utterances": utterances, "responses": responses, "stage_response_windows": windows,
              "visual_evidence": _visual(oracle, result), "common_evidence": audit, "missing_execution_evidence": missing,
              "scenario_evidence": {"checks": oracle.get("interaction_checks", {}), "interruptions": interruptions,
                                    "frozen_decisions": oracle.get("decisions", []),
                                    "timing_policy": oracle.get("timing_policy"), "temporal_policy": oracle.get("temporal_policy"),
                                    "visual_policy": oracle.get("visual_policy")},
              "result_status": _fields(result, "input_complete output_observed path_complete protocol_success scenario_complete failure_kind technical_reason technical_completion_reason"),
              "source_clock_rate": result.get("source_clock_rate"), "source_origin_ms": result.get("source_origin_ms")}
    if result.get("simulated") or result.get("provider") == "mock":
        packet["scripted_reply_bindings"] = [
            _fields(event, "utterance_id response_id") for event in result["events"]
            if event["type"] == "mock.reply_emitted"]
    identity = {"condition_id": condition["id"], "family": condition["family"], "severity": condition["severity"],
                "kind": condition["metric_contract"].get("kind", condition.get("kind", "distractor")), "source_id": condition.get("source_id"),
                "model": result["model"], "provider": result["provider"], "mode": result.get("mode", "adaptive"),
                "simulated": result.get("simulated") is True or result["provider"] == "mock",
                "attempt_id": result.get("attempt_id") or result.get("run_id") or result_hash, "technical_completed": technical,
                "condition_sha256": condition_hash, "result_sha256": result_hash,
                "oracle_sha256": sha(compact(oracle).encode()), "metric_contract_sha256": sha(compact(condition["metric_contract"]).encode())}
    if supplement.exists():
        identity["observation_sha256"] = sha(supplement.read_bytes())
    aliases = {r["response_id"]: f"response_{n}" for n, r in enumerate(responses, 1)}
    identity["response_aliases"] = {alias: native for native, alias in aliases.items()}
    return identity, _review_view(packet, aliases)
