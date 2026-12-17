"""Command-line entry point for the benchmark and individual scenarios."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

from omnigym.providers import provider_names


def connection_arguments(command):
    command.add_argument("--provider", choices=provider_names(), required=True)
    command.add_argument("--model", help="Realtime model ID (required for remote providers).")
    command.add_argument("--endpoint", help="Override the provider WebSocket endpoint.")


def parser():
    p = argparse.ArgumentParser(prog="omnigym", description="Run multimodal interaction scenarios.")
    subs = p.add_subparsers(dest="command", required=True)
    val = subs.add_parser("validate", help="Check the dataset index, case references and event graphs.")
    val.add_argument("--dataset", type=Path, default=Path("dataset"))
    val.add_argument("--case", type=Path, help="Validate a single case instead of the dataset.")
    media = subs.add_parser("verify-media", help="Check the files on a mounted media root against the dataset catalog.")
    media.add_argument("--dataset", type=Path, default=Path("dataset"))
    media.add_argument("--media-root", type=Path, required=True)
    compile_cmd = subs.add_parser("compile", help="Compile a scenario using externally mounted media.")
    compile_cmd.add_argument("case", type=Path)
    compile_cmd.add_argument("--media-root", type=Path, required=True)
    compile_cmd.add_argument("--output", type=Path, required=True)
    compile_ref = compile_cmd.add_mutually_exclusive_group()
    compile_ref.add_argument("--strict-reference", action="store_true",
                             help="Fail if compiled output bytes differ from the case reference digests.")
    compile_ref.add_argument("--allow-encoder-differences", action="store_true",
                             help=argparse.SUPPRESS)
    audio = subs.add_parser("degrade-audio", help="Render a noise mix or Opus degradation for a new speech track.")
    audio.add_argument("source", type=Path)
    audio.add_argument("--output", required=True, type=Path)
    audio.add_argument("--effect", required=True, choices=("pink", "brown", "rain_bursts", "fan", "competing_speaker", "opus"))
    audio.add_argument("--severity", choices=("light", "medium", "heavy"), required=True)
    audio.add_argument("--seed", type=int, default=0)
    audio.add_argument("--background", type=Path, help="Mono 16 kHz speech for the competing speaker.")
    speak = subs.add_parser("speak", help="Synthesize a user track with a local Piper voice.")
    speak.add_argument("text")
    speak.add_argument("--voice-model", type=Path, required=True)
    speak.add_argument("--output", type=Path, required=True)
    dry = subs.add_parser("dry-run", help="Inspect the realtime provider configuration offline.")
    connection_arguments(dry)
    run = subs.add_parser("run", help="Run a compiled scenario using a realtime or scripted provider.")
    run.add_argument("artifact", type=Path)
    connection_arguments(run)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--mock-script", type=Path, help="Scripted responses for the mock provider.")
    judge = subs.add_parser("evaluate", aliases=["judge"], help="Score one recorded execution.")
    judge.add_argument("case", type=Path)
    judge.add_argument("run_dir", type=Path)
    judge.add_argument("--output", type=Path, required=True)
    judge.add_argument("--judge", choices=("codex", "openai", "mock", "prepare"), default="codex")
    judge.add_argument("--model", default="gpt-6-astra", help="Semantic judge model.")
    return p


def execute(args):
    from omnigym.dsl import load_case, validate_case, validate_dataset

    if args.command == "verify-media":
        from .media import verify_media
        return verify_media(args.dataset, args.media_root)
    if args.command == "validate":
        if args.case:
            case = load_case(args.case)
            validate_case(case)
            return {"case": case["id"], "valid": True}
        return validate_dataset(args.dataset)
    if args.command == "compile":
        from omnigym.compiler import compile_case
        compile_case(args.case, args.media_root, args.output, verify_reference=args.strict_reference)
        verification = json.loads((args.output / "verification.json").read_text(encoding="utf-8"))
        diffs = verification.get("differences") or []
        if diffs:
            print(f"omnigym: compiled bytes differ from reference ({', '.join(diffs)}); "
                  f"see {args.output / 'verification.json'}", file=sys.stderr)
        return {"artifact": str(args.output)}
    if args.command == "degrade-audio":
        from omnigym.compiler.audio_effects import degrade
        return degrade(args.source, args.output, kind=args.effect, severity=args.severity,
                       seed=args.seed, background=args.background)
    if args.command == "speak":
        from omnigym.compiler.audio_effects import synthesize
        return synthesize(args.text, args.voice_model, args.output)
    if args.command == "dry-run":
        from omnigym.providers import describe_config
        return describe_config(args.provider, args.model, endpoint=args.endpoint)
    if args.command == "run":
        from omnigym.runtime import run_session
        opts = {"model": args.model, "endpoint": args.endpoint}
        if args.mock_script:
            opts["mock_script"] = args.mock_script
        result = asyncio.run(run_session(args.artifact, args.output, args.provider, **opts))
        if result.get("success") is not True:
            raise RuntimeError(f"Session did not complete. See {args.output / 'result.json'} for the recorded outcome.")
        return {"run": str(args.output)}
    from omnigym import evaluation
    row = evaluation.evaluate(load_case(args.case), args.run_dir, args.output,
                              judge=args.judge, model=args.model)
    return {"output": str(args.output), "task_success": row.get("task_success")}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = execute(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"omnigym: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
