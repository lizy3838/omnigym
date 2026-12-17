from pathlib import Path
import pytest

from omnigym.dsl import load_case, validate_case

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "side_talk_recovery"


def speech(case, identifier):
    return next(row for row in case["timeline"]["audio"]["speech"] if row["id"] == identifier)


def test_stage_references_resolve_against_oracle():
    case = load_case(EXAMPLE)
    assert case["metric_contract"]["stages"][1] is case["oracle"]["stages"][1]
    assert speech(case, "final")["trigger"]["after_speech_id"] == "initial"


@pytest.mark.parametrize("change, message", [
    (lambda c: speech(c, "final")["trigger"].update(after_speech_id="missing"), "dependency"),
    (lambda c: speech(c, "final")["trigger"].update(after_speech_id="final"), "cycle"),
    (lambda c: speech(c, "initial").update(audio_path="../outside.wav"), "relative media"),
    (lambda c: c["continuous"].update(required_speech_ids=["initial"]), "required input"),
    (lambda c: c["execution"].update(trigger_realization_timeout_ms=0), "trigger_realization"),
    (lambda c: c["oracle"]["stages"][0].update(evidence_refs=["missing"]), "stage evidence"),
])
def test_invalid_bindings(change, message):
    case = load_case(EXAMPLE)
    change(case)
    with pytest.raises(ValueError, match=message):
        validate_case(case)
