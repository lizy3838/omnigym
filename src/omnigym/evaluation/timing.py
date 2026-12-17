"""Measure stage response and interruption latencies on the session clock."""

LATENCIES = (
    ("source_question_end_to_first_nonzero_retained_playback_ms",
     "source_question_end_client_ms", "first_nonzero_simulated_playback_ms"),
    ("final_pcm_write_to_first_nonzero_retained_playback_ms",
     "last_client_send_ms", "first_nonzero_simulated_playback_ms"),
    ("final_pcm_write_to_first_nonzero_normalized_receive_ms",
     "last_client_send_ms", "first_nonzero_raw_audio_packet_ms"),
    ("final_pcm_write_to_first_nonzero_application_release_ms",
     "last_client_send_ms", "first_nonzero_application_release_ms"),
)


def stage_latencies(packet, answer):
    """Select the earliest verified endpoint among the semantically aligned responses."""
    responses = {r["response_id"]: r for r in packet["responses"]}
    utterances = {u["id"]: u for u in packet["utterances"]}
    stages = {s["id"]: s for s in packet["stage_contracts"]}
    rows = []
    for stage in answer["stages"]:
        sid = stage["stage_id"]
        utterance = utterances[stages[sid]["utterance_id"]]
        aligned = [responses[i] for i in stage["aligned_response_ids"]]
        for metric, start, end in LATENCIES:
            anchor = utterance.get(start) if utterance.get("delivery_complete") else None
            observed = [r for r in aligned if r.get(end) is not None]
            endpoint = owner = None
            if stage["stage_state"] == "unselected" or (not aligned and stage["applicability"] == "not_applicable"):
                status = "not_applicable"
            elif not utterance.get("delivery_complete"):
                status = "not_realized" if packet["technical_completed"] else "censored"
            elif stage["associated"] is None or len(observed) < len(aligned) or anchor is None:
                status = "unknown"
            elif not aligned:
                status = "not_observed" if packet["technical_completed"] else "censored"
            else:
                chosen = min(observed, key=lambda r: r[end])
                status, endpoint, owner = "measured", chosen[end], chosen["response_id"]
            rows.append({"stage_id": sid, "aligned_response_ids": stage["aligned_response_ids"],
                         "response_id": owner, "metric": metric, "anchor": start, "endpoint": end,
                         "clock_domain": "engine_client_monotonic_ms", "status": status,
                         "anchor_ms": anchor, "endpoint_ms": endpoint,
                         "value_ms": endpoint - anchor if status == "measured" else None})
    for event in packet["scenario_evidence"]["interruptions"]:
        cue = event["contract"]["cue_utterance_id"]
        value = event["cue_first_pcm_write_to_old_retained_playback_end_ms"]
        status = ("measured" if value is not None else "censored" if not packet["technical_completed"] else
                  "not_realized" if event["actual_retained_overlap"] is False or event["cue_first_client_send_ms"] is None
                  else "unknown")
        rows.append({"utterance_id": cue, "stage_id": next((s["id"] for s in stages.values() if s["utterance_id"] == cue and
                    s["active_path"] is True), None), "response_id": event["old_response_id"],
                    "metric": "cue_first_pcm_write_to_old_retained_playback_end_ms", "clock_domain": "engine_client_monotonic_ms",
                    "anchor": "cue_first_client_pcm_write", "endpoint": "old_effective_retained_playback_end",
                    "anchor_ms": event["cue_first_client_send_ms"], "endpoint_ms": event["old_effective_retained_end_ms"],
                    "value_ms": value, "status": status, "actual_retained_overlap": event["actual_retained_overlap"],
                    "within_frozen_deadline": event["within_frozen_deadline"], "termination_source": event["termination_source"]})
    return rows


def intervals(response):
    return [p for p in response["retained_interval_bindings"] if p["retained_samples"] > 0]


def _interruption(contract, us, responses, triggers, cutoff):
    uid = contract["cue_utterance_id"]
    cue = us[uid].get("first_client_send_ms")
    target = triggers.get(uid)
    prior_end = us[contract["initial_utterance_id"]].get("last_client_send_ms")
    playing = [r for r in responses if cue is not None and
               any(p["start_ms"] <= cue < p["end_ms"] for p in intervals(r))]
    covered = cue is not None and cutoff is not None and cutoff >= cue
    if not target and covered and len(playing) == 1:
        created = playing[0].get("created_received_ms")
        if prior_end is not None and created is not None and prior_end <= created < cue:
            target = playing[0]["response_id"]
    row = next((r for r in responses if r["response_id"] == target), None)
    overlap = (row in playing if row is not None else False if not playing else None) if covered else None
    endpoint = max((p["end_ms"] for p in intervals(row)), default=None) if row and overlap else None
    if row and row.get("done_received_ms") is None and row.get("client_cancel_requested_ms") is None:
        endpoint = None
    latency = endpoint - cue if endpoint is not None else None
    deadline = contract.get("deadline_ms")
    return {"contract": contract, "old_response_id": target, "actual_retained_overlap": overlap,
            "cue_first_client_send_ms": cue, "old_effective_retained_end_ms": endpoint,
            "cue_first_pcm_write_to_old_retained_playback_end_ms": latency,
            "within_frozen_deadline": latency <= deadline if latency is not None and deadline is not None else None,
            "clock_domain": "engine_client_monotonic_ms",
            "termination_source": row.get("cancel_origin") or row.get("status") if row else None}


def interruption_events(oracle, utterances, responses, triggers, cutoff):
    """Evaluate declared interruption contracts against retained playback intervals."""
    us = {u["id"]: u for u in utterances}
    return [_interruption(item, us, responses, triggers, cutoff) for item in oracle.get("interruptions", [])]
