"""Offline regression coverage for the evaluator's ambiguous and non-applicable cases."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from omnigym.evaluation import evaluate
from omnigym.evaluation.scoring import derive_scores
from omnigym.evaluation.judge import sha
from omnigym.evaluation.playback import reconstruct
from omnigym.evaluation.timing import interruption_events


def pcm(*samples):
    return struct.pack("<" + "h"*len(samples), *samples)


def packet(data, offset, kept, start, received):
    return {"source_offset_samples": offset, "received_samples": len(data)//2, "retained_samples": kept,
            "start_ms": start, "end_ms": start+kept if start is not None else None,
            "raw_received_ms": received, "released_ms": received+1, "pcm_sha256": sha(data)}


def delivery(start, n):
    return {"state": "complete" if n else "not_started", "samples_written": n,
            "first_packet_write_ms": start, "written_samples_match_expected_mix": True,
            "complete_intended_speech": bool(n)}


class ScoringTests(unittest.TestCase):
    def test_packet_clearing_preserves_separate_offsets(self):
        a, b = pcm(0, 2, 3, 4), pcm(5, 6, 7)
        kept, r = reconstruct(a+b, 1000, [packet(a, 0, 2, 12, 5), packet(b, 4, 2, 30, 21)])
        self.assertEqual(kept, pcm(0, 2, 5, 6))
        self.assertFalse(r["full_audio_retained"])
        self.assertEqual((r["first_nonzero_raw_audio_packet_ms"], r["first_nonzero_simulated_playback_ms"],
                          r["last_nonzero_simulated_playback_ms"]), (5, 13, 31))
        with self.assertRaisesRegex(ValueError, "hash"):
            reconstruct(pcm(0, 2, 8, 4)+b, 1000, [packet(a, 0, 2, 12, 5), packet(b, 4, 2, 30, 21)])

    def test_intent_and_interaction_conjunction(self):
        common = {"required_response_fulfillment": True, "ordinary_turn_nonoverlap": True}
        r = derive_scores(True, True, common, {})
        self.assertTrue(r["task_success"])
        self.assertIsNone(r["scenario_interaction_correct"])
        self.assertFalse(derive_scores(True, True, common, {"hold": False})["task_success"])
        self.assertIsNone(derive_scores(True, True, common, {"hold": None})["task_success"])

    def test_interruption_overlap_and_deadline(self):
        oracle = {"stages": [{"id": "s", "utterance_id": "cue"}], "final_intent_stage_ids": ["s"],
                  "interruptions": [{"cue_utterance_id": "cue", "initial_utterance_id": "initial", "deadline_ms": 12}]}
        us = [{"id": "initial", "last_client_send_ms": 5, "verified_client_audio": delivery(1, 5)},
              {"id": "cue", "first_client_send_ms": 20, "verified_client_audio": delivery(20, 5)}]
        rr = {"response_id": "r", "created_received_ms": 10, "done_received_ms": 40, "status": "completed",
              "retained_interval_bindings": [{"start_ms": 15, "end_ms": 31, "retained_samples": 16}]}
        ints = interruption_events(oracle, us, [rr], {}, 50)
        self.assertEqual(ints[0]["old_response_id"], "r")
        self.assertTrue(ints[0]["actual_retained_overlap"])
        self.assertEqual(ints[0]["cue_first_pcm_write_to_old_retained_playback_end_ms"], 11)
        self.assertTrue(ints[0]["within_frozen_deadline"])

    def test_mock_run_evidence_and_scoring(self):
        from omnigym.evaluation.judge import compact
        cond = {"id": "c", "family": "visual_degradation", "severity": "light", "source_id": "s",
                "timeline": {"audio": {"speech": [{"id": "question", "at_ms": 0}]}},
                "oracle": {"final_intent": "color", "final_intent_stage_ids": ["s"],
                           "stages": [{"id": "s", "utterance_id": "question", "content_required": True,
                                       "criterion": {"accepted_outputs": ["blue"]}}]},
                "metric_contract": {}, "interaction": {"utterances": [
                    {"utterance_id": "question", "speaker_role": "primary_user",
                     "asset": {"sample_rate_hz": 1000, "active_start_sample": 1, "active_end_sample_exclusive": 8}}]},
                "continuous": {"required_speech_ids": ["question"]}}
        part = pcm(3, 5, -1)
        trace = {"condition_id": "c", "condition_sha256": sha(compact(cond).encode()),
                 "provider": "mock", "model": "scripted", "mode": "adaptive", "attempt_id": "one",
                 "source_origin_ms": 0, "source_clock_rate": 1, "decisions": [],
                 "events": [], "response_observation_windows": [{"utterance_id": "question", "candidate_response_ids": ["r"]}],
                 "utterances": [{"id": "question", "source_start_ms": 0, "source_end_ms": 10,
                                 "first_client_send_ms": 0, "last_client_send_ms": 11, "delivery_complete": True,
                                 "verified_client_audio": delivery(0, 10)}],
                 "responses": [{"response_id": "r", "audio_wav": "r.wav", "audio_transcript": "Blue!",
                                "created_received_ms": 10, "done_received_ms": 24, "status": "completed",
                                "packets": [packet(part, 0, 3, 20, 18)]}],
                 "effective_required_speech_ids": ["question"], "playback": {"sample_rate": 1000, "render_cutoff_ms": 30},
                 "technical_completed": True, "continuous_completion": {"output_playback_queue_empty": True}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with wave.open(str(root/"r.wav"), "wb") as audio:
                audio.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
                audio.writeframes(part)
            (root/"result.json").write_text(json.dumps(trace))
            out = root/"eval"
            row = evaluate(cond, root, out, judge="mock")
            self.assertTrue(row["task_success"])
            self.assertFalse((out/"score.json").exists())
            self.assertEqual(json.loads((out/"stage-latency.json").read_text())[0]["value_ms"], 10)
            self.assertEqual(evaluate(cond, root, out, judge="mock"), row)
            changed = copy.deepcopy(cond)
            changed["oracle"]["stages"][0]["criterion"]["accepted_outputs"] = ["red"]
            with self.assertRaisesRegex(ValueError, "version"):
                evaluate(changed, root, root/"bad", judge="prepare")

    def test_word_clock_mapping_skips_cleared_audio_and_gap(self):
        from omnigym.evaluation.acoustics import project_word
        p = [{"retained_samples": 5, "start_ms": 20}, {"retained_samples": 0, "start_ms": None},
             {"retained_samples": 4, "start_ms": 60}]
        self.assertEqual(project_word(0.003, 0.008, 1000, p), [[23.0, 25.0], [60.0, 63.0]])

    def test_network_failure_preserves_unknown_content(self):
        from omnigym.evaluation.judge import compact
        c = {"id": "aborted", "family": "mixed", "kind": "distractor", "severity": "heavy",
             "timeline": {"audio": {"speech": [{"id": "q", "at_ms": 0}]}},
             "oracle": {"stages": [{"id": "final", "utterance_id": "q", "content_required": True,
                                    "criterion": {"accepted_outputs": []}}], "final_intent_stage_ids": ["final"]},
             "metric_contract": {}, "interaction": {"utterances": [{"utterance_id": "q", "speaker_role": "primary_user"}]},
             "continuous": {"required_speech_ids": ["q"]}}
        fallback = {"condition_id": c["id"], "condition_sha256": sha(compact(c).encode()), "provider": "example",
                    "model": "realtime", "mode": "adaptive", "success": False, "protocol_success": False,
                    "scenario_complete": False, "failure_kind": "runtime_error", "run_id": "1"}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"result.json").write_text(json.dumps(fallback))
            row = evaluate(c, root, root/"eval", judge="prepare")
            self.assertIsNone(row["final_intent_correct"])
            self.assertIsNone(row["interaction_correct"])
            self.assertFalse(row["task_success"])
            self.assertEqual(row["review_status"], "unassessed_technical_failure")
            evidence = json.loads((root/"eval/evidence.json").read_bytes())["reviewer_packet"]
            self.assertIsNone(evidence["stage_contracts"][0]["delivered"])
            self.assertIn("events", evidence["missing_execution_evidence"])
