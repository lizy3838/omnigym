"""Compile the same synthetic example scenarios used by the CLI."""
import hashlib
import io
import json
import math
import subprocess
import shutil
import wave

import numpy as np
from PIL import Image
import pytest

from omnigym.compiler import compile_case
from omnigym.dsl import load_case

def test_static_pcm_and_reactive_waveform(compiled_example):
    source, media, output, manifest = compiled_example("side_talk_recovery")
    case = load_case(source)
    assert manifest["condition_sha256"] == hashlib.sha256(json.dumps(load_case(source), ensure_ascii=False,
        sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()
    assert manifest["instructions"] == ""
    assert all("rubric" not in str(f) and "intent" not in str(f) for f in manifest["utterances"])
    timeline = case["timeline"]
    assert len(manifest["frames"]) == math.ceil(timeline["duration_ms"] * timeline["video"]["fps"] / 1000)
    assert len(manifest["audio_chunks"]) == math.ceil(timeline["duration_ms"] / timeline["transport"]["audio"]["chunk_ms"])
    speech = {u["id"]: u for u in manifest["utterances"]}
    assert speech["final"]["at_ms"] is None
    assert speech["final"]["trigger"]["event"] == "response.playback_finished"
    # Only the initial question is fixed. All side-talk and the resumed task
    # are played from their separate tracks after the model answers.
    with wave.open(str(output / "audio_track.wav")) as wav:
        initial = speech["initial"]
        start = round(initial["at_ms"] * wav.getframerate() / 1000)
        assert not any(wav.readframes(start))
        with wave.open(str(output / initial["audio_path"])) as reference:
            samples = reference.readframes(reference.getnframes())
        assert any(samples) and wav.readframes(initial["sample_count"]) == samples
        assert not any(wav.readframes(wav.getnframes() - wav.tell()))
    with pytest.raises(FileExistsError):
        compile_case(source, media, output)
    pts = json.loads((output/"frame-pts.json").read_bytes())["frames"]
    assert all(r["pts_ms"] <= r["sampling_tick_ms"] for r in pts)


def test_compilation_pixelates_the_finished_dice_row(compiled_example):
    source, media, output, manifest = compiled_example("visual_degradation")
    case = load_case(source)
    assert case["visual"]["kind"] == "pixelate" and case["visual"]["pixel_size"] == 64
    assert case["oracle"]["stages"][0]["criterion"]["allow_grounded_abstention"] is True

    frame = next(f for f in manifest["frames"] if f["source_ms"] >= 1500)
    source_video = media / case["timeline"]["video"]["source"]
    png = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-i", str(source_video), "-ss", str(frame["source_ms"] / 1000),
        "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-threads", "1", "pipe:1",
    ])
    with Image.open(io.BytesIO(png)) as opened:
        clean = np.array(opened.convert("L"), dtype=float)
    with Image.open(output / frame["path"]) as opened:
        sent = np.array(opened.convert("L").resize((clean.shape[1], clean.shape[0]), Image.Resampling.NEAREST),
                        dtype=float)

    # The clean rightmost die has two columns of three dark pips on white.
    # All six should lose their local contrast in the compiled 64-pixel blocks.
    for x in (504, 544):
        for y in (159, 179, 199):
            assert clean[y + 9, x] - clean[y, x] > 120
            assert abs(sent[y + 9, x] - sent[y, x]) < 30


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_assemble_external_pack_from_archive_and_renamed_wav(tmp_path):
    import zipfile
    from omnigym.compiler import digest
    from omnigym.compiler.media import prepare_media

    inputs = tmp_path/"inputs"
    inputs.mkdir()
    raw = tmp_path/"raw.mp4"
    silent = tmp_path/"expected.mp4"
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-f","lavfi","-i","color=s=32x32:d=1",
                    "-f","lavfi","-i","sine=duration=1","-c:v","mpeg4","-c:a","aac",str(raw)],check=True)
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-i",str(raw),"-map","0:v:0","-an",
                    "-c:v","copy","-movflags","+faststart",str(silent)],check=True)
    with zipfile.ZipFile(inputs/"source.zip","w") as archive:
        archive.write(raw,"sample_1/video.mp4")
        member = archive.getinfo("sample_1/video.mp4")
    speech = inputs/"recording.wav"
    with wave.open(str(speech),"wb") as w:
        w.setparams((1,2,16000,0,"NONE",""))
        w.writeframes(bytes(16000))
    assets = [{"sha256":digest(p),"bytes":p.stat().st_size,"path":k}
              for k,p in [("video/v.mp4",silent),("speech/u.wav",speech)]]
    video = {"raw_sha256":digest(raw),"sha256":digest(silent),"path":"video/v.mp4",
             "archive_member":{"archive":"source.zip","member":member.filename,"crc32":member.CRC,"size":member.file_size}}
    (tmp_path/"media.json").write_text(json.dumps({"assets":assets,"videos":[video]}))
    output = tmp_path/"pack"
    assert prepare_media(tmp_path,inputs,output)["assets"] == 2
    assert [digest(output/r["path"]) for r in assets] == [r["sha256"] for r in assets]
    assert prepare_media(tmp_path,inputs,output)["assets"] == 2


def test_reference_mismatch_records_by_default_and_fails_when_strict(compiled_example, tmp_path, capsys):
    import yaml
    from omnigym import cli
    from omnigym.compiler import digest

    source, media, output, _ = compiled_example("visual_degradation")
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    for name in ("oracle.json", "metric-contract.json"):
        shutil.copy2(source / name, case_dir / name)
    raw = yaml.safe_load((source / "source.yaml").read_text(encoding="utf-8"))
    inputs = [raw["timeline"]["video"]["source"], *(u["audio_path"] for u in raw["timeline"]["audio"]["speech"])]
    raw["media_sha256"] = {rel: digest(media / rel) for rel in inputs}
    actual = json.loads((output / "verification.json").read_text(encoding="utf-8"))["actual"]
    raw["reference"] = dict(actual, frames_sha256="0" * 64)
    (case_dir / "source.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    default_out = tmp_path / "default"
    compile_case(case_dir, media, default_out)
    report = json.loads((default_out / "verification.json").read_text(encoding="utf-8"))
    assert report["has_reference"] is True and report["differences"] == ["frames_sha256"]

    with pytest.raises(ValueError, match="frames_sha256"):
        compile_case(case_dir, media, tmp_path / "strict", verify_reference=True)

    cli_out = tmp_path / "cli_default"
    assert cli.main(["compile", str(case_dir), "--media-root", str(media), "--output", str(cli_out)]) == 0
    captured = capsys.readouterr()
    assert "frames_sha256" in captured.err and "verification.json" in captured.err

    assert cli.main(["compile", str(case_dir), "--media-root", str(media),
                     "--output", str(tmp_path / "cli_strict"), "--strict-reference"]) == 1
    capsys.readouterr()

    compat = cli.parser().parse_args(["compile", "c", "--media-root", "m", "--output", "o", "--allow-encoder-differences"])
    assert compat.strict_reference is False
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["compile", "c", "--media-root", "m", "--output", "o",
                                 "--strict-reference", "--allow-encoder-differences"])
