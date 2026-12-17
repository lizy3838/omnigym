"""Frozen, deliberately conservative text routing; this is not an answer grader.

Only text received before the caller's decision boundary belongs in ``text``.
No rule consumes task labels, expected answers, or later transcript updates.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata


_MAX_TEXT_LENGTH = 32000

EXPLICIT_SELECTOR_VERSION = "omnigym-decision-v2"
_RULE_CLAUSES = re.compile(r"[.!?;:\n\r]+|\b(?:but|however|yet)\b", re.IGNORECASE)
_WORD = re.compile(r"\w+(?:'\w+)*", re.UNICODE)
_NEGATORS = {"no", "not", "never", "neither", "nor", "cannot", "can't", "don't", "doesn't",
             "didn't", "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't", "shouldn't",
             "couldn't", "hasn't", "haven't", "hadn't", "without"}


def _literal_normalized(text: str, *, case_sensitive: bool) -> str:
    value = unicodedata.normalize("NFKC", text).replace("\u2019", "'").replace("\u2018", "'")
    value = " ".join(value.split())
    return value if case_sensitive else value.casefold()


def _finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def route_rules(spec, evidence: dict) -> dict:
    """Evaluate explicit rules against a completed, timestamp-bounded snapshot.

    All referenced evidence must exist before any rule is considered. A normal
    nonmatch selects ``default_branch_id``; missing/late/oversized evidence is a
    technical fallback. Neither labels nor expected answers are accepted here.
    The original quoted text is retained; normalized matches are audit details.
    """
    from .decision_schema import DecisionSpec

    spec = spec if isinstance(spec, DecisionSpec) else DecisionSpec.model_validate(spec)
    if spec.selector_version != EXPLICIT_SELECTOR_VERSION:
        raise ValueError("Explicit routing requires omnigym-decision-v2")
    now = evidence.get("as_of_ms")
    record = {"selector_version": EXPLICIT_SELECTOR_VERSION, "as_of_ms": now,
              "priority": spec.priority, "multi_match_policy": spec.multi_match_policy,
              "is_accuracy_judgment": False, "evaluated_rules": [], "matched_rule_ids": [],
              "quoted_evidence": [], "available_evidence_refs": []}

    def finish(status, rule, reason, branch=None):
        return {"status": status, "selected_branch_id": branch or spec.fallback_branch_id,
                "matched_rule": rule, "reason": reason, "evidence": record,
                "default_selected": rule == "default", "fallback": status != "selected"}

    snapshot = evidence.get("anchor_response_snapshot") or {}
    rid = evidence.get("anchor_response_id")
    timestamps = [snapshot.get(key) for key in
                  ("created_received_ms", "done_received_ms", "playback_finished_ms", "snapshot_observed_at_ms")]
    if (not _finite_time(now) or not rid or snapshot.get("response_id") != rid
            or evidence.get("anchor_speech_id") != spec.anchor_speech_id
            or snapshot.get("created_event_observed") is not True
            or snapshot.get("status") != "completed"
            or not all(_finite_time(value) and value <= now for value in timestamps)
            or snapshot.get("audio_samples", 0) <= 0):
        return finish("unresolved", "missing_or_future_anchor_evidence",
                      "A completed anchor playback snapshot received by the decision boundary is required.")

    refs = {ref for rule in spec.rules for ref in rule.evidence_refs}
    text = snapshot.get("text")
    if "anchor_response.text" in refs:
        if not isinstance(text, str) or not text.strip():
            return finish("unresolved", "missing_text_evidence", "The completed anchor has no usable text evidence.")
        if len(text) > _MAX_TEXT_LENGTH:
            return finish("unresolved", "selector_limit", "Anchor text exceeds the explicit selector's bounded limit.")
        record["available_evidence_refs"].append("anchor_response.text")
        record["quoted_evidence"].append({"evidence_ref": "anchor_response.text", "response_id": rid,
            "quote": text, "observed_at_ms": snapshot["snapshot_observed_at_ms"],
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})

    has_playback = None
    if "playback_window.has_playback" in refs:
        end = evidence.get("window_end_ms")
        start = evidence.get("window_start_ms")
        starts = evidence.get("playback_starts")
        if (evidence.get("observation_complete") is not True or evidence.get("window_closed") is not True
                or not _finite_time(start) or not _finite_time(end) or not start < end <= now
                or not isinstance(starts, list)):
            return finish("unresolved", "missing_window_evidence", "A completely observed closed playback window is required.")
        for row in starts:
            if (not isinstance(row, dict) or not row.get("response_id")
                    or not _finite_time(row.get("observed_at_ms")) or row["observed_at_ms"] > now
                    or not _finite_time(row.get("started_ms")) or not start <= row["started_ms"] < end
                    or not _finite_time(row.get("effective_played_samples_by_window_end"))
                    or row["effective_played_samples_by_window_end"] <= 0):
                return finish("unresolved", "future_or_invalid_window_evidence", "Playback evidence crosses the observation boundary.")
        has_playback = bool(starts)
        record["available_evidence_refs"].append("playback_window.has_playback")
        record["quoted_evidence"].append({"evidence_ref": "playback_window.has_playback", "value": has_playback,
            "window_start_ms": start, "window_end_ms": end,
            "response_ids": list(dict.fromkeys(row["response_id"] for row in starts))})

    for rule in spec.rules:
        trace = {"id": rule.id, "branch_id": rule.branch_id, "evidence_refs": list(rule.evidence_refs),
                 "operator": rule.operator, "case_sensitive": rule.case_sensitive,
                 "negation_policy": rule.negation_policy, "matched": False,
                 "matched_values": [], "matches": [], "excluded_negated_matches": []}
        if rule.operator == "boolean_equals":
            trace["matched"] = has_playback is rule.value
            trace["observed_value"] = has_playback
        else:
            for clause in _RULE_CLAUSES.split(text):
                normalized = _literal_normalized(clause, case_sensitive=rule.case_sensitive)
                tokens = list(_WORD.finditer(normalized))
                negated = bool({token.group().casefold() for token in tokens} & _NEGATORS)
                for term in rule.values:
                    value = _literal_normalized(term, case_sensitive=rule.case_sensitive)
                    if rule.operator == "word_contains_any":
                        found = [token.group() for token in tokens if token.group() == value]
                    else:
                        # Whole phrase boundaries prevent 'cup' matching 'cupcake'.
                        pattern = (r"(?<!\w)" if value[0].isalnum() else "") + re.escape(value)
                        pattern += r"(?!\w)" if value[-1].isalnum() else ""
                        found = [match.group() for match in re.finditer(pattern, normalized)]
                    if not found:
                        continue
                    detail = {"value": term, "quote": clause.strip(), "response_id": rid,
                              "normalized_matches": found[:32]}
                    if rule.negation_policy == "exclude_clause_negated" and negated:
                        trace["excluded_negated_matches"].append(detail)
                    else:
                        trace["matches"].append(detail)
                        if term not in trace["matched_values"]:
                            trace["matched_values"].append(term)
            trace["matched"] = bool(trace["matches"])
        record["evaluated_rules"].append(trace)
        if trace["matched"]:
            record["matched_rule_ids"].append(rule.id)

    if record["matched_rule_ids"]:
        winning = next(rule for rule in spec.rules if rule.id == record["matched_rule_ids"][0])
        return finish("selected", winning.id, "First matching authored rule in list order.", winning.branch_id)
    return finish("selected", "default", "Complete evidence matched no authored rule; normal else branch selected.",
                  spec.default_branch_id)
