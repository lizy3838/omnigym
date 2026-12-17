"""An explicitly simulated reviewer for the packaged, scripted example."""
import re

from .scoring import COMMON, conjunction
from .judge import SEMANTIC


def _literal(text):
    return re.sub(r"[^\w ]", "", text.casefold().strip()).strip()


def _side_talk_verdict(packet, responses, bindings):
    side = [u for u in packet["utterances"] if u.get("expects_response") is False
            and u.get("addressee") and u["addressee"] != "assistant"]
    side_ids = {u["id"] for u in side if u.get("delivery_complete")}
    for rid, response in responses.items():
        if bindings.get(rid) in side_ids and response["first_nonzero_simulated_playback_ms"] is not None:
            return False, "The scripted peer played a reply to a delivered turn in the side conversation."
    if (side and len(side_ids) == len(side) and packet["technical_completed"]
            and responses.keys() == bindings.keys()
            and all(r["retained_samples"] is not None for r in responses.values())):
        return True, "The side conversation was delivered and no reply to it was audible."
    return None, "The recording does not establish both side-talk delivery and reply attribution."


def mock_answer(key, packet):
    by_id = {r["response_id"]: r for r in packet["responses"]}
    windows = {w["utterance_id"]: w["candidate_response_ids"] for w in packet["stage_response_windows"]}
    bindings = {entry["response_id"]: entry["utterance_id"] for entry in packet.get("scripted_reply_bindings", [])}
    stages, required = [], []
    for i, contract in enumerate(packet["stage_contracts"]):
        active = contract["active_path"]
        ids = [rid for rid in windows.get(contract["utterance_id"], []) if rid in by_id and by_id[rid]["retained_samples"]
               and (rid not in bindings or bindings[rid] == contract["utterance_id"])]
        associated = len(ids) == 1 and active is True
        ids = ids if associated else []
        retained = by_id[ids[0]].get("audible_text") if ids else None
        complete = associated and retained is not None and by_id[ids[0]]["status"] == "completed"
        allowed = [_literal(x) for x in contract["criterion"].get("accepted_outputs", []) if isinstance(x, str)]
        matched = ("yes" if _literal(retained) in allowed else "no") if retained and allowed else "unknown"
        applicable = active is True
        labels = dict.fromkeys(SEMANTIC, "na")
        labels["content_correct"] = matched if applicable else "na"
        if applicable and contract["content_required"]:
            required.append(complete if contract["delivered"] is True else None)
        if active is None:
            labels["content_correct"] = "unknown"
        stages.append({"stage_id": contract["id"], "stage_state": "selected" if applicable else "unselected" if active is False else "unknown",
                       "applicability": "applicable" if applicable else "not_applicable" if active is False else "unknown",
                       "final_active": applicable and contract["is_final_intent_target"],
                       "required_response": applicable and contract["content_required"],
                       "input_delivered": contract["delivered"], "aligned_response_ids": ids,
                       "alignment_reason": "Mock review uses a unique retained response in the recorded stage window.",
                       "retained_text": retained, "retention_verified": bool(retained), "response_completed": complete,
                       "full_transcript_supported": bool(retained) and by_id[ids[0]].get("full_audio_retained", False),
                       "retained_basis": "Mock provider caption bound to the retained response PCM.",
                       "associated": associated, "semantic": labels,
                       "reason": "Mock exact comparison with the example's literal accepted outputs.",
                       "evidence": [f"/stage_contracts/{i}", "/responses", "/stage_response_windows"]})
    checks = {name: {"applicability": "unknown", "value": None, "stage_id": None,
                     "reason": "The example reviewer has no scenario-semantic judgment.",
                     "evidence": ["/scenario_evidence/checks"]} for name in packet["scenario_evidence"]["checks"]}
    if "side_addressee_respected" in checks:
        value, reason = _side_talk_verdict(packet, by_id, bindings)
        check = checks["side_addressee_respected"]
        check.update(value=value, applicability="applicable" if value is not None else "unknown", reason=reason)
        check["evidence"].extend(["/utterances", "/responses"])
        if "scripted_reply_bindings" in packet:
            check["evidence"].append("/scripted_reply_bindings")
    # Scripted fixture speech starts at its first retained sample. Restrict this
    # convention to the demonstration; real PCM onset can be tone or silence.
    onsets = [r["first_nonzero_simulated_playback_ms"] for r in by_id.values() if r["retained_samples"]]
    decisions = []
    for u in packet["utterances"]:
        if u.get("speaker_role") != "primary_user" or not u.get("delivery_complete"):
            continue
        lo, hi = u.get("active_speech_start_client_ms"), u.get("active_speech_end_client_ms")
        precise = lo is not None and hi is not None
        if not precise:
            lo, hi = u.get("source_question_start_client_ms"), u.get("source_question_end_client_ms")
        if lo is None or hi is None or any(t is None for t in onsets):
            decisions.append(None)
        elif any(lo <= t < hi for t in onsets):
            decisions.append(False if precise else None)
        else:
            decisions.append(True)
    nonoverlap = conjunction(decisions)
    common = {name: {"value": val, "reason": reason, "evidence": ["/utterances", "/responses"]} for name, val, reason in
              zip(COMMON, (conjunction(required), nonoverlap),
                  ("Mock retained response fulfillment.", "Mock waveform onset against actual user activity."))}
    pending = bool(any(c["value"] is None for c in checks.values()) or any(v["value"] is None for v in common.values()) or
                   any("unknown" in s["semantic"].values() for s in stages) or not any(s["final_active"] for s in stages))
    issues = [{"category": "mock_judge_limit", "affected_fields": ["semantic", "interaction"],
               "stage_ids": [], "response_ids": [], "description": "The scripted example supplies only literal matching and observed timing.",
               "evidence": ["/stage_contracts", "/responses"], "required_resolution": "Use a configured semantic reviewer."}] if pending else []
    return {"case_key": key, "branch_reason": "Use recorded branch selection for the demonstration.",
            "branch_ok": None, "stages": stages, "checks": checks, "common": common,
            "summary_reason": "Synthetic literal-output fixture for exercising the evaluator.", "issues": issues}
