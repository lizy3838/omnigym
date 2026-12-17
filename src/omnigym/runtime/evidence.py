"""Verify completed writes against the authored mix and index rendered playback."""
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np


def annotate_input(engine, result, base, authored):
    sends = {r["sequence"]:r for r in engine.temporal_send_observations if r["stream"] == "audio"}
    expected = base.astype(np.int32)
    spans = {}
    for node in engine.utterances:
        if not node["fired"]:
            continue
        start = round(node["source_start_ms"] * 16)
        stop = min(len(expected), start + len(node["samples"]))
        spans[node["id"]] = (start, start + len(node["samples"]))
        if authored[node["id"]].get("at_ms") is None and stop > start:
            expected[start:stop] += node["samples"][:stop-start]
    expected = np.clip(expected, -32768, 32767).astype("<i2")
    checks = []
    for packet in engine.plan["audio_chunks"]:
        observation = sends.get(packet["index"])
        if observation:
            lo = packet["start_sample"]
            hi = lo + packet["sample_count"]
            digest = hashlib.sha256(expected[lo:hi].tobytes()).hexdigest()
            checks.append((lo, hi, observation["payload_sha256"] == digest, observation["actual_send_completed_client_ms"]))
    for row in result["utterances"]:
        lo, hi = spans.get(row["id"], (0, 0))
        observed = [(min(hi,b)-max(lo,a),ok,t) for a,b,ok,t in checks if min(hi,b)>max(lo,a)]
        samples = sum(n for n,_,_ in observed)
        match = all(ok for _,ok,_ in observed)
        full = samples == row["sample_count"] and match
        row["verified_client_audio"] = {"state":"complete" if full else "partial" if samples else "not_started",
            "samples_written":samples,"written_samples_match_expected_mix":match if samples else None,
            "complete_intended_speech":full, "first_packet_write_ms":min((t for _,_,t in observed), default=None)}
    for row in result["video_delivery_observations"]:
        row.update(native_send_completed=True, **engine.video_source_evidence(row["frame_index"]))


def annotate_playback(engine, result):
    retained = {r["chunk_index"]:r for r in result["playback"]["intervals"]}
    by_response = {r["response_id"]:r for r in result["responses"]}
    offsets = defaultdict(int)
    receipts = {r["actual_released_client_ms"]:r for r in engine.temporal_receive_observations
                if r["event_type"]=="response.audio.delta" and r["actual_released_client_ms"] is not None}
    enqueued = [event for event in engine.events if event["type"] == "playback.enqueued"]
    for row in by_response.values():
        row.update(audio_wav=str(Path(row["audio_wav"]).relative_to(engine.output)), packets=[],
                   first_audio_ms=row.get("first_audio_received_ms"),
                   audio_transcript=row.get("text",""))
    for i, chunk in enumerate(engine.playback.chunks):
        rid = chunk.response_id
        retained_interval = retained.get(i,{})
        released = enqueued[i]["t_ms"]
        receipt = receipts[released]
        size = len(chunk.pcm)//2
        by_response[rid]["packets"].append({"source_offset_samples":offsets[rid], "received_samples":size,
            "retained_samples":retained_interval.get("sample_count",0), "start_ms":chunk.start_ms,
            "end_ms":retained_interval.get("end_ms",chunk.start_ms), "raw_received_ms":receipt["raw_received_client_ms"],
            "released_ms":released, "pcm_sha256":hashlib.sha256(chunk.pcm).hexdigest()})
        offsets[rid] += size
    result["playback"]["wav"] = str(Path(result["playback"]["wav"]).relative_to(engine.output))
