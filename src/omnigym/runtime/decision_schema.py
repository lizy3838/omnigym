"""Finite routing metadata, never a grading or provider instruction.

V1 remains frozen. V2 uses authored, ordered rules and a normal else branch.
"""
from __future__ import annotations

from typing import Literal
from pydantic import Field, StrictBool, model_validator
from .contracts import StrictModel


class DecisionObservation(StrictModel):
    response_binding: Literal["first_created_after_anchor_delivery", "playback_started_in_closed_window"] = "first_created_after_anchor_delivery"
    require_completed: Literal[True] = True
    require_playback_finished: Literal[True] = True
    timeout_ms: int = Field(default=30000, ge=1000, le=60000)
    window_origin: Literal["anchor_response_playback_finished"] = "anchor_response_playback_finished"
    window_start_offset_ms: int = Field(default=0, ge=0, le=10000)
    window_duration_ms: int | None = Field(default=None, ge=1, le=60000)


class DecisionBranch(StrictModel):
    branch_id: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    utterance_ids: list[str] = Field(min_length=1, max_length=1)


class DecisionRule(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    branch_id: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    evidence_refs: list[Literal["anchor_response.text", "playback_window.has_playback"]] = Field(min_length=1, max_length=1)
    operator: Literal["word_contains_any", "phrase_contains_any", "boolean_equals"]
    values: list[str] = Field(default_factory=list, max_length=32)
    value: StrictBool | None = None
    case_sensitive: StrictBool = False
    negation_policy: Literal["literal", "exclude_clause_negated"] = "literal"

    @model_validator(mode="after")
    def bounded_typed_evidence(self):
        if self.id == "default":
            raise ValueError("Rule ID 'default' is reserved for the normal else branch")
        if self.operator == "boolean_equals":
            if self.evidence_refs != ["playback_window.has_playback"] or self.value is None or self.values:
                raise ValueError("Boolean rules require playback_window.has_playback and a boolean value")
            if self.case_sensitive or self.negation_policy != "literal":
                raise ValueError("Boolean rules do not use text matching options")
        else:
            if self.evidence_refs != ["anchor_response.text"] or not self.values or self.value is not None:
                raise ValueError("Text rules require anchor_response.text and nonempty values")
            import re
            for value in self.values:
                if not value.strip() or len(value) > 256 or any(ord(char) < 32 for char in value):
                    raise ValueError("Rule values must be nonempty bounded literal text")
                if self.operator == "word_contains_any" and re.fullmatch(r"\w+(?:['\u2019]\w+)*", value) is None:
                    raise ValueError("word_contains_any values must each be one word token")
        return self


class DecisionSpec(StrictModel):
    decision_id: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    kind: Literal["reference_clarification", "visual_unidentifiable", "side_talk_playback", "explicit_rules"]
    anchor_speech_id: str
    selector_version: Literal["omnigym-decision-v2"] = "omnigym-decision-v2"
    observation: DecisionObservation = Field(default_factory=DecisionObservation)
    branches: list[DecisionBranch] = Field(min_length=2, max_length=8)
    on_match: str | None = None
    on_no_match: str | None = None
    rules: list[DecisionRule] = Field(default_factory=list, max_length=32)
    default_branch_id: str | None = None
    priority: Literal["list_order"] = "list_order"
    multi_match_policy: Literal["first_match_wins"] = "first_match_wins"
    fallback_branch_id: str

    @model_validator(mode="after")
    def finite_exclusive_routes(self):
        branch_ids = [branch.branch_id for branch in self.branches]
        utterance_ids = [identifier for branch in self.branches for identifier in branch.utterance_ids]
        if len(set(branch_ids)) != len(branch_ids) or len(set(utterance_ids)) != len(utterance_ids):
            raise ValueError("Decision branches and utterances must be distinct")
        if self.fallback_branch_id not in branch_ids:
            raise ValueError("Fallback must reference an existing frozen branch")
        if (not self.rules or self.default_branch_id not in branch_ids
                or self.on_match is not None or self.on_no_match is not None):
            raise ValueError("V2 requires explicit rules and a default branch, not V1 outcomes")
        if len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("Rule IDs must be distinct")
        if any(rule.branch_id not in branch_ids for rule in self.rules):
            raise ValueError("Every rule must reference an existing frozen branch")
        if {rule.branch_id for rule in self.rules} | {self.default_branch_id, self.fallback_branch_id} != set(branch_ids):
            raise ValueError("Every branch must be reachable by a rule, default, or fallback")
        uses_window = any("playback_window.has_playback" in rule.evidence_refs for rule in self.rules)
        if uses_window and self.observation.response_binding != "playback_started_in_closed_window":
            raise ValueError("Playback evidence requires a closed observation window")
        if self.anchor_speech_id in utterance_ids:
            raise ValueError("A decision cannot depend on its own branch")
        if self.kind == "side_talk_playback" or self.observation.response_binding == "playback_started_in_closed_window":
            if (self.observation.window_duration_ms is None
                    or self.observation.response_binding != "playback_started_in_closed_window"):
                raise ValueError("Side-talk requires a frozen closed playback observation window")
        elif (self.observation.window_duration_ms is not None
              or self.observation.window_start_offset_ms != 0
              or self.observation.response_binding != "first_created_after_anchor_delivery"):
            raise ValueError("Text routing must use its completed anchor response")
        return self


def validate_decision_speech(decisions, speeches):
    if len(decisions) > 1:
        raise ValueError("interaction permits at most one finite decision per condition")
    by_id = {speech.id: speech for speech in speeches}
    guarded = {identifier for decision in decisions for branch in decision.branches
               for identifier in branch.utterance_ids}
    for decision in decisions:
        if decision.anchor_speech_id not in by_id or not by_id[decision.anchor_speech_id].expects_response:
            raise ValueError("Decision anchor requires an existing response-bearing input")
        for branch in decision.branches:
            node = by_id.get(branch.utterance_ids[0])
            if node is None:
                raise ValueError("Unknown branch utterance")
            if node.at_ms is not None or node.after is not None or node.trigger is None:
                raise ValueError("Branch utterances require a gated playback-finished trigger")
            trigger = node.trigger
            if (trigger.event != "response.playback_finished"
                    or trigger.after_speech_id != decision.anchor_speech_id
                    or not trigger.require_completed or not node.expects_response):
                raise ValueError("Branch roots must wait for their completed anchor playback")
            if decision.observation.response_binding == "playback_started_in_closed_window":
                minimum = decision.observation.window_start_offset_ms + decision.observation.window_duration_ms
                if trigger.delay_ms < minimum:
                    raise ValueError("Side-talk followup cannot precede the frozen observation-window end")
    for node in speeches:
        dependencies = ([node.after.speech_id] if node.after is not None else [])
        if node.trigger is not None and node.trigger.after_speech_id is not None:
            dependencies.append(node.trigger.after_speech_id)
        if any(parent in guarded for parent in dependencies):
            raise ValueError("Branch paths must terminate independently; branch joins and loops are forbidden")
