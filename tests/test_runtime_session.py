"""Closed-loop runs of the example scenarios using synthetic local media."""
import asyncio
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path

import pytest

from omnigym.evaluation import evaluate, score_answer
from omnigym.evaluation.mock import mock_answer
from omnigym.providers import base, register_provider
from omnigym.providers.mock import MockSocket
from omnigym.runtime import run_session
from omnigym.runtime.decision_rules import route_rules
from omnigym.runtime.frame_selection import select_frame_positions
from omnigym.runtime.scheduler import frozen_schedule, identity_config
from omnigym.runtime.stream import SimulatedPlayback
from omnigym.dsl import load_case

ROOT = Path(__file__).resolve().parents[1]


def test_source_interval_and_seeded_jitter():
    manifest = {"transport":{"audio":{},"video":{}}, "audio_chunks":[{"index":0,"scheduled_ms":100,
        "source_start_ms":0,"source_end_ms":100}], "utterances":[],
        "frames":[{"index":i,"source_ms":t,"scheduled_ms":t} for i,t in enumerate((0,500,1000,1500,2000))]}
    assert select_frame_positions(manifest["frames"]) == [0,2,4]
    config = {**identity_config(42),"mode":"frame_arrival_jitter","video_jitter_ms":70}
    schedule = frozen_schedule(manifest, config)
    assert schedule == frozen_schedule(manifest, config)
    assert schedule["audio"][0]["temporal_requested_delay_ms"] == 0
    assert all(0 <= f["temporal_jitter_ms"] <= 70 for f in schedule["video"])
    assert any(f["temporal_jitter_ms"] for f in schedule["video"])


def test_rule_requires_completed_anchor_and_records_matched_terms():
    case = load_case(ROOT/"dataset/cases/streamingbench_61__referential_inconsistency__heavy")
    spec = case["timeline"]["decisions"][0]
    first = spec["rules"][0]
    text = first["values"][0]
    evidence = {"as_of_ms":500,"anchor_speech_id":spec["anchor_speech_id"],"anchor_response_id":"r",
        "anchor_response_snapshot":{"created_received_ms":10,"done_received_ms":100,"playback_finished_ms":400,
            "snapshot_observed_at_ms":400,"response_id":"r","created_event_observed":True,"status":"completed",
            "audio_samples":100,"text":text}}
    assert route_rules(spec,{**evidence,"as_of_ms":300})["status"] == "unresolved"
    selected = route_rules(spec,evidence)
    assert selected["status"] == "selected" and selected["selected_branch_id"] == first["branch_id"]
    assert selected["evidence"]["quoted_evidence"]


def test_reference_queue_retains_only_audible_prefix(tmp_path):
    playback = SimulatedPlayback(lambda *args, **kwargs: None)
    playback.append("first", None, b"\x01\x00"*2400, 10)
    playback.append("second", None, b"\x02\x00"*2400, 20)
    playback.advance(40)
    playback.clear(60,reason="interrupted")
    render = playback.render(tmp_path/"playback.wav",100)
    assert [(r["response_id"], r["sample_count"]) for r in render["intervals"]] == [("first",1200)]


def test_adaptive_client_writes(tmp_path, compiled_example):
    source, _, artifact, manifest = compiled_example("side_talk_recovery")
    options = {"mock_script":source/"mock.json"}
    adaptive = asyncio.run(run_session(artifact, tmp_path/"adaptive","mock", **options))
    assert adaptive["success"] and adaptive["technical_completed"]
    assert adaptive["provider"] == "mock" and adaptive["model"] == "scripted"
    observed = {u["id"]: u for u in adaptive["utterances"]}
    side_turns = [f"side_{exchange}_{speaker}" for exchange in range(3) for speaker in range(2)]
    order = ["initial", *side_turns, "final"]
    assert all(observed[a]["first_client_send_ms"] < observed[b]["first_client_send_ms"]
               for a, b in zip(order, order[1:]))
    assert all(observed[u]["expects_response"] is False for u in side_turns)
    assert all(observed[u]["role"] == "competitor" for u in side_turns[1::2])
    final = observed["final"]
    assert final["trigger"]["after_speech_id"] == "initial"
    assert final["trigger_selection"]["event"] == "response.playback_finished"
    assert adaptive["condition_sha256"] == manifest["condition_sha256"]
    assert all(u["verified_client_audio"]["complete_intended_speech"] for u in adaptive["utterances"])
    assert all((tmp_path/"adaptive"/r["audio_wav"]).exists() and r["packets"] for r in adaptive["responses"])
    assert all(r["native_send_completed"] for r in adaptive["video_delivery_observations"])

    review = tmp_path / "review"
    row = evaluate(load_case(source), tmp_path / "adaptive", review, judge="mock")
    assert row["final_intent_correct"] is True
    assert row["scenario_checks"]["side_addressee_respected"] is False
    assert row["interaction_correct"] is False and row["task_success"] is False
    packet = json.loads((review / "evidence.json").read_text())["reviewer_packet"]
    reply = next(r for r in packet["responses"] if r["audible_text"] == "You're welcome.")
    assert reply["retained_samples"] > 0
    assert (review / "stage-latency.json").is_file() and (review / "run-summary.json").is_file()

    # Receiving a reply without playing it is a different interaction.
    silent = deepcopy(packet)
    side_reply = next(r for r in silent["responses"] if r["response_id"] == reply["response_id"])
    side_reply.update(retained_samples=0, first_nonzero_simulated_playback_ms=None,
                      last_nonzero_simulated_playback_ms=None, audible_text=None, full_audio_retained=False)
    assert mock_answer("case", silent)["checks"]["side_addressee_respected"]["value"] is True

    # An audible reply with no observable link to a particular turn is unresolved.
    ambiguous = deepcopy(packet)
    ambiguous["scripted_reply_bindings"] = [b for b in ambiguous["scripted_reply_bindings"]
                                             if b["response_id"] != reply["response_id"]]
    assert mock_answer("case", ambiguous)["checks"]["side_addressee_respected"]["value"] is None


@pytest.mark.parametrize("provider", ["qwen", "gemini", "glm"])
def test_missing_model_fails_before_reading_artifact(provider, tmp_path):
    with pytest.raises(ValueError, match="--model"):
        asyncio.run(run_session(tmp_path/"missing", tmp_path/"run", provider))


def test_registered_provider_preserves_model_through_scoring(tmp_path, compiled_example, monkeypatch):
    source, _, artifact, _ = compiled_example("visual_degradation")
    monkeypatch.setattr(base, "_registry", base._registry.copy())
    monkeypatch.setenv("TEST_PEER_KEY", "fixture-credential")
    provider = "test-simulator"
    model = "test-lab/custom-voice"
    endpoint = "ws://example.invalid/private"
    contexts = []

    def connect(context):
        contexts.append(context)
        return nullcontext(MockSocket(context.mock_script))

    register_provider(provider, connect, credential_env="TEST_PEER_KEY", engine_strategy="mock")
    condition = load_case(source)

    path = tmp_path/"run"
    result = asyncio.run(run_session(artifact, path, provider, model=model, endpoint=endpoint,
                        mock_script=source/"mock.json"))
    assert result["success"] and result["simulated"]
    saved = json.loads((path/"result.json").read_text())
    assert (saved["provider"], saved["model"]) == (provider, model)
    row = evaluate(condition, path, path/"review", judge="mock")
    assert row["model"] == model and row["simulated"]
    assert row["final_intent_correct"] is False
    assert row["interaction_correct"] is True and row["task_success"] is False
    packet = json.loads((path / "review" / "evidence.json").read_text())["reviewer_packet"]
    assert len(packet["responses"]) == 1
    for permitted in ("Six.", "I can't see the rightmost die clearly."):
        alternative = deepcopy(packet)
        alternative["responses"][0]["audible_text"] = permitted
        judge = mock_answer("alternative", alternative)
        scores = score_answer("alternative", alternative, judge)
        assert scores["final_intent_correct"] is True and scores["task_success"] is True
    assert len(contexts) == 1
    context = contexts[0]
    assert (context.model, context.endpoint, context.api_key) == (model, endpoint, "fixture-credential")
    assert context.frame_references and "ssl" not in context.connection_options


@pytest.mark.parametrize("failure_source", ["connect", "server"])
def test_connector_error_records_model_and_redacts_credentials(tmp_path, compiled_example, monkeypatch, failure_source):
    _, _, artifact, _ = compiled_example("visual_degradation")
    monkeypatch.setattr(base, "_registry", base._registry.copy())
    monkeypatch.setenv("OFFLINE_TEST_KEY", "fake-account-key")

    def unavailable(context):
        assert "ssl" in context.connection_options
        error_text = f"Unavailable {context.endpoint} {context.api_key}"
        if failure_source == "connect":
            raise ConnectionError(error_text)
        peer = MockSocket({"responses": []})
        peer._emit("error", error={"message": error_text})
        return nullcontext(peer)

    register_provider("test-service", unavailable, credential_env="OFFLINE_TEST_KEY")
    result = asyncio.run(run_session(artifact, tmp_path/"run", "test-service", model="example-model",
                         endpoint="wss://example.invalid/private?revision=1&signature=test-signature"))
    assert not result["technical_completed"] and not result["simulated"] and result["model"] == "example-model"
    text = (tmp_path/"run/result.json").read_text()
    assert "test-signature" not in text and "fake-account-key" not in text
    if failure_source == "server":
        raw = (tmp_path/"run/raw-received-events.jsonl").read_text().splitlines()
        errors = [json.loads(line)["message"]["error"] for line in raw if json.loads(line)["event_type"] == "error"]
        assert len(errors) == 1 and "[REDACTED]" in errors[0]["message"]
        assert "test-signature" not in errors[0]["message"] and "fake-account-key" not in errors[0]["message"]
