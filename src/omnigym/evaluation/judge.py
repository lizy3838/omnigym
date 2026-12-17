"""Render the benchmark rubric, invoke one configured reviewer and validate its evidence links."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from .scoring import COMMON, boolean, conjunction, derive_scores

SEMANTIC = ("content_correct", "target_contradiction", "unsupported_target_guess",
            "abstained", "abstention_justified",
            "clarification_or_reference_correction", "required_branch_actions_satisfied")
APPLICABILITY = {"applicable", "not_applicable", "unknown"}


def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prompt_for(key, packet):
    folder = Path(__file__).parent
    parts = [(folder / name).read_text(encoding="utf8")
             for name in ("policy.txt", "evaluator.txt", "response-format.txt")]
    parts.extend(["Assigned case. Evidence pointers are relative to reviewer_packet.",
                  compact([{"case_key": key, "reviewer_packet": packet}])])
    return "\n\n".join(parts)


def invoke(prompt, backend, model, effort):
    if backend == "codex":
        with tempfile.TemporaryDirectory(prefix="omnigym-judge-") as folder:
            output = Path(folder, "answer.json")
            cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-m", model,
                   "-c", "model_reasoning_effort=" + json.dumps(effort), "--color", "never", "-C", folder,
                   "-o", str(output), "-"]
            run = subprocess.run(cmd, input=prompt, encoding="utf8", capture_output=True, cwd=folder, timeout=1200)
            if run.returncode or not output.is_file():
                raise RuntimeError(f"Codex reviewer did not complete (exit {run.returncode})")
            header = run.stderr.split("\nuser\n", 1)[0][:3000]
            actual = re.search(r"^model:\s*(.+)$", header, re.MULTILINE)
            observed_effort = re.search(r"^reasoning effort:\s*(.+)$", header, re.MULTILINE)
            identity = {"backend": backend, "requested_model": model, "requested_effort": effort,
                        "reported_model": actual.group(1).strip() if actual else None,
                        "reported_effort": observed_effort.group(1).strip() if observed_effort else None}
            if actual and identity["reported_model"] != model:
                raise ValueError("Codex reported a different reviewer model")
            return output.read_text(encoding="utf8"), identity
    if backend != "openai":
        raise ValueError("Judge must be codex, openai, mock or prepare")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install omnigym[judge] to use the OpenAI Responses backend") from exc
    # The client reads OPENAI_API_KEY and OPENAI_BASE_URL from its environment.
    # Disable automatic retries so the selected evidence has one reviewer invocation.
    with OpenAI(timeout=1200, max_retries=0) as client:
        response = client.responses.create(model=model, input=prompt, reasoning={"effort": effort},
                                           text={"format": {"type": "json_object"}}, store=False)
    if response.status != "completed" or not response.output_text:
        raise RuntimeError("Reviewer did not return a complete judgment")
    return response.output_text, {"backend": backend, "requested_model": model, "reported_model": response.model,
                                  "requested_effort": effort, "response_id": response.id}


def parse_answer(raw):
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[raw.index("\n") + 1:-3]
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or len(data["cases"]) != 1:
        raise ValueError("Expected one judgment in the cases array")
    return data["cases"][0]


def _evidence(item, packet):
    if not item.get("reason") or not isinstance(item.get("evidence"), list) or not item["evidence"]:
        raise ValueError("Each review decision needs a reason and at least one evidence pointer")
    for pointer in item["evidence"]:
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            raise ValueError(f"Invalid JSON pointer {pointer!r}")
        value = packet
        for token in pointer[1:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list) and not token.isdecimal():
                raise ValueError(f"Invalid array index in evidence pointer {pointer}")
            try:
                value = value[int(token)] if isinstance(value, list) else value[token]
            except (TypeError, IndexError, KeyError) as exc:
                raise ValueError(f"Unresolved evidence pointer {pointer}") from exc


def score_answer(key, packet, answer):
    if answer["case_key"] != key or not answer.get("branch_reason") or not answer.get("summary_reason"):
        raise ValueError("Wrong case or missing review explanation")
    boolean(answer["branch_ok"])
    contracts = packet["stage_contracts"]
    if [s["stage_id"] for s in answer["stages"]] != [s["id"] for s in contracts]:
        raise ValueError("Review must cover the authored stages in order")
    responses = {r["response_id"]: r for r in packet["responses"]}
    finals = []
    pending = False
    for stage, contract in zip(answer["stages"], contracts):
        _evidence(stage, packet)
        state, app = stage["stage_state"], stage["applicability"]
        if app not in APPLICABILITY or state not in {"selected", "unselected", "unknown", "superseded"}:
            raise ValueError("Unknown stage state or applicability")
        for field in ("final_active", "required_response", "input_delivered", "retention_verified",
                      "associated", "response_completed", "full_transcript_supported"):
            boolean(stage[field])
        if not stage.get("alignment_reason") or not stage.get("retained_basis"):
            raise ValueError("Missing response alignment or retention rationale")
        labels, ids = stage["semantic"], stage["aligned_response_ids"]
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or not set(ids) <= responses.keys():
            raise ValueError("Invalid aligned response IDs")
        if set(labels) != set(SEMANTIC) or not set(labels.values()) <= {"yes", "no", "unknown", "na"}:
            raise ValueError("Missing or invalid stage semantic labels")
        if (state == "unselected" and contract["active_path"] is True) or (state == "selected" and contract["active_path"] is False):
            raise ValueError("Stage selection contradicts the observed branch")
        if stage["associated"] is True and not ids:
            raise ValueError("A task association must name its response")
        if stage["final_active"] is True:
            if state != "selected" or app != "applicable" or contract.get("active_path") is False:
                raise ValueError("A final stage must be on the selected path")
            if not contract["is_final_intent_target"]:
                raise ValueError("Final stage is missing from the authored final-intent contract")
            finals.append(stage)
        elif contract["is_final_intent_target"] and contract["active_path"] is True and state == "selected":
            raise ValueError("An authored, selected final requirement was omitted")
        if labels["content_correct"] == "yes" and not any(responses[i]["retained_samples"] for i in ids):
            raise ValueError("Intent handling credit requires a retained response")
        if stage["response_completed"] is True and not any(responses[i]["retained_samples"] for i in ids):
            raise ValueError("A completed spoken response must have retained audio")
        if stage["full_transcript_supported"] is True and ids:
            if all(responses[i].get("caption_basis") == "truncated_or_unplayed" for i in ids):
                raise ValueError("A truncated response needs packet-bound evidence before its full caption can be credited")
        pending |= "unknown" in labels.values() or app == "unknown" or state == "unknown"
    def final(field):
        values = {"yes": True, "no": False, "unknown": None}
        return conjunction(values[s["semantic"][field]] for s in finals if s["semantic"][field] != "na")
    if set(answer["checks"]) != set(packet["scenario_evidence"]["checks"]) or set(answer["common"]) != set(COMMON):
        raise ValueError("Review must cover every declared scenario check and both common checks")
    checks = {}
    for name, check in answer["checks"].items():
        app, value = check["applicability"], boolean(check["value"])
        if app not in APPLICABILITY or (app != "applicable" and value is not None):
            raise ValueError("Invalid scenario applicability or value")
        if check["stage_id"] is not None and check["stage_id"] not in {s["id"] for s in contracts}:
            raise ValueError("Unknown scenario-check stage")
        _evidence(check, packet)
        if app != "not_applicable":
            checks[name] = value
            pending |= value is None
    common = {}
    for name, item in answer["common"].items():
        _evidence(item, packet)
        common[name] = boolean(item["value"])
        pending |= common[name] is None
    if not isinstance(answer["issues"], list):
        raise ValueError("Review must include an issues list")
    for issue in answer["issues"]:
        if any(not issue[k] for k in ("description", "affected_fields", "category", "required_resolution")):
            raise ValueError("Unresolved issue lacks a description or resolution criterion")
        _evidence({"reason": issue["description"], "evidence": issue["evidence"]}, packet)
    if (pending or not finals) and not answer["issues"]:
        raise ValueError("An unresolved judgment requires a documented issue")
    return derive_scores(packet["technical_completed"], final("content_correct"), common, checks)
