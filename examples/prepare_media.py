"""Generate small synthetic example videos and English input tracks."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw
import yaml


EXAMPLES = ("side_talk_recovery", "visual_degradation")
EXAMPLES_DIR = Path(__file__).resolve().parent


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    *map(str, args)], check=True)


def scatter_plot():
    image = Image.new("RGB", (640, 360), "#f8fafc")
    pen = ImageDraw.Draw(image)
    for x in range(80, 561, 48):
        pen.line((x, 40, x, 312), fill="#ced8e5", width=2)
    for y in range(40, 313, 34):
        pen.line((80, y, 560, y), fill="#ced8e5", width=2)
    pen.line([(80, 40), (80, 312), (560, 312)], fill="#3c4454", width=4)
    for x, y in [(124, 276), (191, 244), (260, 206), (324, 176),
                 (392, 141), (465, 103), (530, 69)]:
        pen.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#164de8")
    return image


def dice_row(complete):
    image = Image.new("RGB", (640, 360), "#b8c8d6")
    pen = ImageDraw.Draw(image)
    # Rows below give pip centers on each face's 3-by-3 grid.
    faces = [
        [(1, 1)],
        [(0, 0), (2, 2)],
        [(0, 0), (1, 1), (2, 2)],
        [(0, 0), (0, 2), (2, 0), (2, 2)],
        [(0, 0), (2, 0), (0, 1), (2, 1), (0, 2), (2, 2)],
    ]
    for i, pips in enumerate(faces if complete else faces[:-1]):
        left, top = 76 + 102 * i, 139
        pen.rounded_rectangle((left, top, left + 80, top + 80), radius=10,
                              fill="white", outline="#4c5862", width=3)
        for col, row in pips:
            x, y = left + 20 + 20 * col, top + 20 + 20 * row
            pen.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#172032")
    return image


def render_video(example, output, duration_ms, work):
    frames = [scatter_plot()] if example == "side_talk_recovery" else [dice_row(False), dice_row(True)]
    for index, frame in enumerate(frames):
        frame.save(work / f"frame-{index}.png")
    seconds = duration_ms / 1000
    ffmpeg("-framerate", "1", "-i", work / "frame-%d.png",
           "-vf", f"tpad=stop_mode=clone:stop_duration={seconds},fps=10",
           "-t", seconds, "-an", "-c:v", "mpeg4", "-q:v", "2", "-g", "100", "-pix_fmt", "yuv420p",
           "-video_track_timescale", "1000", output)


def render_audio(output, text, third_party, synth, work):
    if synth:
        voice = "en-us+m3" if third_party else "en-us+f3"
        raw = work / "voice.wav"
        subprocess.run([synth, "-v", voice, "-s", "185", "-w", str(raw), text], check=True)
        source = ["-i", raw]
    else:
        seconds = max(0.5, len(text.split()) * 0.13)
        frequency = 660 if third_party else 440
        source = ["-f", "lavfi", "-i", f"sine=frequency={frequency}:duration={seconds}"]
    ffmpeg(*source, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", output)


def prepare(media_dir, *, example, tones=False):
    """Render the source video and the speech files referenced by one example DSL."""
    if example not in EXAMPLES:
        raise ValueError(f"Unknown example: {example}")
    synth = None
    if not tones:
        synth = shutil.which("espeak-ng") or shutil.which("espeak")
        if not synth:
            raise SystemExit("Install espeak-ng or espeak for English speech, or select --tones.")
    source = yaml.safe_load((EXAMPLES_DIR / example / "source.yaml").read_text(encoding="utf-8"))
    video = source["timeline"]["video"]
    media_dir = Path(media_dir)
    video_path = media_dir / video["source"]
    video_path.parent.mkdir(parents=True, exist_ok=True)
    lines = {u["utterance_id"]: u for u in source["interaction"]["utterances"]}
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        render_video(example, video_path, video["input_duration_ms"], work)
        for stage in source["timeline"]["audio"]["speech"]:
            line = lines[stage["id"]]
            output = media_dir / stage["audio_path"]
            output.parent.mkdir(parents=True, exist_ok=True)
            render_audio(output, line["text"], line["speaker_role"] == "third_party", synth, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media_root", type=Path)
    parser.add_argument("--example", choices=EXAMPLES, required=True)
    parser.add_argument("--tones", action="store_true", help="Use test tones in place of spoken questions.")
    args = parser.parse_args()
    prepare(args.media_root, example=args.example, tones=args.tones)
