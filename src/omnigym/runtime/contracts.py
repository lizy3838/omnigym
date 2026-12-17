"""Validation for runtime triggers and scheduling dependencies."""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TriggerSpecV3(StrictModel):
    event: Literal["response.first_audio", "response.playback_started", "response.playback_finished",
                   "response.done", "response.text_contains"]
    response_index: int | None = Field(default=None, ge=1)
    after_speech_id: str | None = Field(default=None, min_length=1)
    require_completed: bool = False
    delay_ms: float = Field(default=0, ge=0)
    contains_any: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_terms(self) -> TriggerSpecV3:
        if self.after_speech_id is not None and self.response_index is not None:
            raise ValueError("after_speech_id and response_index are mutually exclusive")
        if self.after_speech_id is None and self.response_index is None:
            self.response_index = 1
        if self.require_completed and self.event not in {"response.done", "response.playback_finished"}:
            raise ValueError("require_completed is only supported for response.done or response.playback_finished")
        if self.event == "response.text_contains":
            if not self.contains_any or any(not text.strip() for text in self.contains_any):
                raise ValueError("response.text_contains requires nonblank contains_any terms")
        elif self.contains_any:
            raise ValueError("contains_any is only supported for response.text_contains")
        return self


class VideoStartTriggerV3(StrictModel):
    event: Literal["input_audio_buffer.speech_started"]
    occurrence: int = Field(default=1, ge=1, strict=True)
    delay_ms: float = Field(default=100, ge=0)


def validate_after_dependencies(speech_ids: set[str], dependencies: dict[str, str]) -> None:
    """Check the speech dependency graph without assuming any response timing."""
    visited: set[str] = set()

    def visit(speech_id: str, active: set[str]) -> None:
        if speech_id not in speech_ids:
            raise ValueError(f"unknown speech dependency reference (after/trigger.after_speech_id): {speech_id!r}")
        if speech_id in active:
            raise ValueError(f"cycle in speech dependencies (after/trigger.after_speech_id) at {speech_id!r}")
        if speech_id in visited:
            return
        if speech_id in dependencies:
            visit(dependencies[speech_id], active | {speech_id})
        visited.add(speech_id)

    for speech_id in dependencies:
        visit(speech_id, set())


def validate_manual_commit_policy(mode: str, policy: str, speech: list[dict[str, Any]], *,
                                  compiled: bool = False) -> None:
    """The all-media policy represents one static input turn, never a dialogue."""
    if policy not in {"on_utterance", "after_required_media"}:
        raise ValueError("unknown manual_commit_policy")
    if policy != "after_required_media":
        return
    if mode != "manual":
        raise ValueError("after_required_media requires manual turn detection")
    if sum(bool(item.get("commit")) for item in speech) != 1:
        raise ValueError("after_required_media requires exactly one commit utterance")
    if any(item.get("trigger") is not None or (compiled and item.get("at_ms") is None)
           for item in speech):
        raise ValueError("after_required_media does not support dynamic trigger/after speech")
