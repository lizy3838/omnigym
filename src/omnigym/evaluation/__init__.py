"""Public evidence preparation, review, scoring and reporting entry points."""
from datetime import datetime, timezone
import json
from pathlib import Path

from .scoring import COMMON, derive_scores
from .evidence import build_packet
from .judge import compact, invoke, parse_answer, prompt_for, score_answer, sha
from .mock import mock_answer
from .timing import stage_latencies

__all__ = ["evaluate", "build_packet", "score_answer", "stage_latencies"]


def _write(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_text(path, data)


def _write_text(path, data):
    # A previous run may have produced some of these files already.
    if path.exists():
        if path.read_text(encoding="utf8") != data:
            raise ValueError(f"{path.name} already contains different evidence. Use another output directory.")
        return
    with path.open("x", encoding="utf8") as out:
        out.write(data)


def evaluate(condition, run_dir, output_dir, *, judge="codex", model="gpt-6-astra", effort="medium"):
    """Prepare one recorded run, optionally review it, and save the evidence-bound summary."""
    if judge not in {"prepare", "mock", "codex", "openai"}:
        raise ValueError("Expected judge prepare/mock/codex/openai")
    out = Path(output_dir)
    out.mkdir(exist_ok=True, parents=True)
    identity, packet = build_packet(condition, run_dir)
    key = sha(compact([identity["result_sha256"], identity["condition_sha256"]]).encode())[:24]
    prompt = prompt_for(key, packet)
    prompt_hash = sha(prompt.encode())
    provenance = {"review_mode": judge, "is_mock_judge": judge == "mock",
                  "simulated": judge == "mock" or identity["simulated"], "case_key": key,
                  "evidence_sha256": sha(compact(packet).encode()), "submitted_prompt_sha256": prompt_hash}
    row = {**identity, **provenance}
    _write(out / "evidence.json", {"case_key": key, "reviewer_packet": packet})
    _write_text(out / "judge-prompt.txt", prompt)
    claim = {**provenance, "requested_model": model if judge in {"codex","openai"} else None,
             "requested_effort": effort if judge in {"codex","openai"} else None}
    _write(out / "evaluation-config.json", claim)
    no_observations = not packet["responses"] and not any(u.get("first_client_send_ms") is not None
                                                         for u in packet["utterances"])
    if not identity["technical_completed"] and (judge == "prepare" or no_observations):
        checks = {k: None for k in packet["scenario_evidence"]["checks"]}
        row.update(derive_scores(False, None, dict.fromkeys(COMMON), checks),
                   review_status="unassessed_technical_failure", reviewer=None,
                   missing_execution_evidence=packet["missing_execution_evidence"])
        if judge not in {"mock", "prepare"}:
            _write(out / "score.json", row)
        _write(out / "run-summary.json", row)
        return row
    if judge == "prepare":
        _write(out / "run-summary.json", row)
        return row
    if judge == "mock" and not identity["simulated"]:
        raise ValueError("The demonstration judge requires a scripted provider run")
    path = out / ("mock-review.json" if judge == "mock" else "semantic-review.json")
    if path.is_file():
        saved = json.loads(path.read_bytes())
        if saved["submitted_prompt_sha256"] != prompt_hash or saved["review_mode"] != judge:
            raise ValueError("Cached review belongs to different evidence")
        answer = saved["answer"]
        reviewer = saved["reviewer"]
    else:
        if judge == "mock":
            answer = mock_answer(key, packet)
            reviewer = {"backend": "mock", "reported_model": None, "method": "scripted_literal_fixture"}
        else:
            # Reserve this output before dispatch. An interrupted call cannot incur an automatic second charge.
            reservation = out / "invocation.json"
            if reservation.exists():
                raise ValueError("This output contains a pending judge invocation. Inspect its returned evidence before retrying.")
            with reservation.open("x", encoding="utf8") as stream:
                json.dump({**claim, "started_at": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
            raw, reviewer = invoke(prompt, judge, model, effort)
            _write_text(out / "judge-return.txt", raw)
            answer = parse_answer(raw)
        score_answer(key, packet, answer)
        reviewer["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
        reviewer["human_listening_performed"] = False
        reviewer["direct_image_inspection_performed"] = False
        _write(path, {**provenance, "reviewer": reviewer, "answer": answer})
    scores = score_answer(key, packet, answer)
    _write(out / "stage-latency.json", stage_latencies(packet, answer))
    row.update(scores, reviewer=reviewer, review_status="needs_review" if answer["issues"] else "complete",
               issues=answer["issues"], review_sha256=sha(path.read_bytes()))
    if judge != "mock":
        _write(out / "score.json", row)
    _write(out / "run-summary.json", row)
    return row
