"""Offline compilation of continuous, branch-aware audiovisual episodes."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import wave
from array import array
from pathlib import Path

from omnigym.dsl import load_case, media_path
from .video import render


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _input(case, media_root, name):
    path = media_root / media_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"missing external media: {name}")
    checksum = case.get("media_sha256", {}).get(name)
    if checksum and digest(path) != checksum:
        raise ValueError(f"external media checksum mismatch: {name}")
    return path


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(pcm)


def audio(case, media_root, stage):
    timeline = case["timeline"]
    rate = 16000
    total = round(timeline["duration_ms"] * rate / 1000)
    mixed = bytearray(total * 2)
    (stage/"utterances").mkdir()
    utterances, pcm = [], {}
    for u in timeline["audio"]["speech"]:
        src = _input(case,media_root,u["audio_path"])
        with wave.open(str(src), "rb") as wav:
            if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate(),wav.getcomptype()) != (1,2,rate,"NONE"):
                raise ValueError(f"{src.name}: expected mono 16 kHz PCM16")
            samples = wav.getnframes()
            data = wav.readframes(samples)
        if not samples or len(data) != samples*2:
            raise ValueError(f"empty or truncated utterance: {src.name}")
        identifier = u["id"]
        pcm[identifier] = data
        path = f"utterances/{identifier}.wav"
        write_wav(stage/path,data)
        utterances.append({**u,"text":None,"at_ms":u.get("at_ms"),"after":u.get("after"),"trigger":u.get("trigger"),
                           "audio_path":path,"audio_sha256":digest(stage/path),"sample_count":samples,
                           "duration_ms":samples*1000/rate})
    by_id = {u["id"]:u for u in utterances}

    def start(u):
        if u["at_ms"] is not None:
            return round(u["at_ms"]*rate/1000)
        if u["trigger"]:
            return None
        link = u["after"]
        parent = by_id[link["speech_id"]]
        at = start(parent)
        return None if at is None else at + parent["sample_count"] + round(link["delay_ms"]*rate/1000)

    static = []
    for u in utterances:
        at = start(u)
        if at is None:
            continue
        end = at + u["sample_count"]
        if end > total:
            raise ValueError(f"speech extends beyond source window: {u['id']}")
        static.append((at, end, pcm[u["id"]]))
        u.update(at_ms=at*1000/rate, after=None)

    # Most tracks contain a single fixed request and a long silent interval.
    # Mix only overlapping windows, preserving single-round PCM saturation.
    groups = []
    for at, end, data in sorted(static, key=lambda item: item[0]):
        if groups and at < groups[-1][1]:
            left, right, members = groups[-1]
            members.append((at, data))
            groups[-1] = (left, max(right, end), members)
        else:
            groups.append((at, end, [(at, data)]))
    for left, right, members in groups:
        if len(members) == 1:
            mixed[left*2:right*2] = members[0][1]
            continue
        acc = array("i", [0]) * (right-left)
        for at, data in members:
            values = array("h")
            values.frombytes(data)
            if sys.byteorder == "big":
                values.byteswap()
            for i, value in enumerate(values, at-left):
                acc[i] += value
        clipped = array("h", (max(-32768, min(32767, value)) for value in acc))
        if sys.byteorder == "big":
            clipped.byteswap()
        mixed[left*2:right*2] = clipped.tobytes()
    write_wav(stage/"audio_track.wav", mixed)
    size = round(timeline["transport"]["audio"]["chunk_ms"]*rate/1000)
    chunks = []
    for i, at in enumerate(range(0,total,size)):
        n = min(size,total-at)
        end = (at+n)*1000/rate
        chunks.append({"index":i,"start_sample":at,"sample_count":n,"source_start_ms":at*1000/rate,
                       "source_end_ms":end,"scheduled_ms":end})
    return utterances,chunks


def compile_case(case_path, media_root, output, *, ffmpeg="ffmpeg", ffprobe="ffprobe", verify_reference=False):
    """Build a new artifact directory. All decoded frames and PCM are produced offline.

    Cases with a reference block record any digest differences in verification.json.
    Pass verify_reference=True to fail closed when local codec or JPEG library builds
    differ from the reference bytes.
    """
    case = load_case(case_path)
    t = case["timeline"]
    media_root, output = Path(media_root), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"compile output already exists: {output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compile-",dir=output.parent) as scratch:
        stage = Path(scratch) / "artifact"
        stage.mkdir()
        utterances, chunks = audio(case,media_root,stage)
        frames, pts = render(case,_input(case,media_root,t["video"]["source"]),stage,ffmpeg,ffprobe)
        reference = case.get("reference")
        actual = {"frame_count":len(frames),"frames_sha256":hashlib.sha256(
            b"".join(bytes.fromhex(f["sha256"]) for f in frames)).hexdigest(),
                  "audio_track_sha256":digest(stage/"audio_track.wav"),
                  "utterances_sha256":{u["id"]:u["audio_sha256"] for u in utterances}}
        differences = [k for k in actual if reference and actual[k] != reference[k]]
        if differences and verify_reference:
            raise ValueError("compiled bytes differ from the reference: "+", ".join(differences))
        condition_sha256 = hashlib.sha256(json.dumps(case, ensure_ascii=False, sort_keys=True,
            separators=(",",":"), allow_nan=False).encode()).hexdigest()
        manifest = {"version":3,"id":case["id"],"condition_sha256":condition_sha256,"seed":t["deterministic"]["seed"],"instructions":"",
                    "sample_rate":16000,"duration_ms":t["duration_ms"],"session":t["session"],"playback":t["playback"],
                    "transport":t["transport"],"utterances":utterances,"audio_chunks":chunks,"frames":frames,
                    "audio_track":"audio_track.wav","audio_track_sha256":actual["audio_track_sha256"],
                    "video_start_trigger":None,"preparation":{"tracks":[]}}
        files = {"continuous":case["continuous"],"interaction":case["interaction"],
                 "temporal-config":case["temporal"],"execution":case["execution"],"oracle":case["oracle"],
                 "metric-contract":{k:v for k,v in case["metric_contract"].items() if k != "stages"},"frame-pts":pts,
                 "verification":{"has_reference":reference is not None,"differences":differences,"actual":actual}}
        if t.get("decisions"):
            files["decisions"] = {"schema_version":1,"decisions":t["decisions"]}
        bindings = {"interaction":"interaction_metadata", "continuous":"continuous_metadata",
                    "temporal-config":"temporal_metadata", "execution":"execution_metadata",
                    "decisions":"decision_metadata", "frame-pts":"frame_pts_metadata",
                    "oracle":"oracle_metadata", "metric-contract":"metric_contract_metadata"}
        for name, obj in files.items():
            path = stage/(name+".json")
            write_json(path,obj)
            if name in bindings:
                manifest["preparation"][bindings[name]] = {"path":path.name,"sha256":digest(path)}
        write_json(stage/"manifest.json", manifest)
        stage.rename(output)
    return manifest
