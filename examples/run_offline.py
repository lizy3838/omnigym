"""Run either bundled failure example with synthetic media and a scripted peer."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

EXAMPLES = ("side_talk_recovery", "visual_degradation")
HERE = Path(__file__).resolve().parent


def cli(*args):
    subprocess.run([sys.executable, "-m", "omnigym.cli", *map(str, args)], check=True)


def run(work, example="all", tones=None):
    work = Path(work).resolve()
    selected = EXAMPLES if example == "all" else (example,)
    for name in selected:
        target = work / name
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise SystemExit(f"Choose a new output directory for {name}: {target}")
    if tones is None:
        tones = not (shutil.which("espeak-ng") or shutil.which("espeak"))
    audio = "test tones" if tones else "synthesized English speech"
    print(f"Running scripted demonstrations using {audio}.", flush=True)
    for name in selected:
        case = HERE / name
        target = work / name
        media, compiled = target / "media", target / "compiled"
        session, evaluation = target / "session", target / "evaluation"
        target.mkdir(parents=True, exist_ok=True)
        prepare = [sys.executable, str(HERE / "prepare_media.py"), str(media), "--example", name]
        if tones:
            prepare.append("--tones")
        subprocess.run(prepare, check=True)
        cli("validate", "--case", case)
        cli("compile", case, "--media-root", media, "--output", compiled)
        cli("run", compiled, "--provider", "mock", "--mock-script", case / "mock.json", "--output", session)
        cli("evaluate", case, session, "--judge", "mock", "--output", evaluation)
        summary = json.loads((evaluation / "run-summary.json").read_text())
        print(f"{name}: intent={summary['final_intent_correct']}, interaction={summary['interaction_correct']}, "
              f"joint={summary['task_success']}. Outputs: {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--example", choices=(*EXAMPLES, "all"), default="all")
    audio_mode = parser.add_mutually_exclusive_group()
    audio_mode.add_argument("--tones", action="store_true", dest="tones", help="Use local PCM test tones.")
    audio_mode.add_argument("--speech", action="store_false", dest="tones", help="Require spoken English input using eSpeak.")
    parser.set_defaults(tones=None)
    args = parser.parse_args()
    run(args.output, args.example, args.tones)
