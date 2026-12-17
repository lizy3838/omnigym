"""Run a compiled episode with one live provider session or a scripted peer."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import ssl
import time
from uuid import uuid4

import certifi

from omnigym.providers import ConnectionContext, resolve_provider
from omnigym.providers.base import endpoint_secrets
from omnigym.providers.qwen_lifecycle import EmptyTurnLifecycle
from .evidence import annotate_input, annotate_playback
from .frame_selection import GeminiEngine
from .io import write
from .scheduler import TemporalEngine


def _read(path):
    return json.loads(path.read_bytes())


def _verified(artifact, name, digest):
    path = (artifact / name).resolve()
    if not path.is_relative_to(artifact):
        raise ValueError("Compiled asset escapes the artifact directory")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Compiled asset hash mismatch: {name}")
    return path


class _QwenEngine(EmptyTurnLifecycle, TemporalEngine):
    """Handle native empty turn endings using per-session ownership evidence."""


class _MockEngine(TemporalEngine):
    async def deliver_audio(self, packet):
        scripted = getattr(self.ws, "has_scripted_reply", None)
        pending = [u for u in self.utterances if not u["delivery_complete"]
                   and (u["expects_response"] or (scripted and scripted(u["id"])))]
        await super().deliver_audio(packet)
        for utterance in pending:
            if utterance["delivery_complete"]:
                rid = await self.ws.on_utterance_delivered(utterance["id"])
                if isinstance(rid, str):
                    self.record("mock.reply_emitted", utterance_id=utterance["id"], response_id=rid)


async def run_session(artifact, output, provider, *, model=None, endpoint=None, mock_script=None):
    """Execute one episode, persisting client writes, received PCM and simulated FIFO playback."""
    artifact = Path(artifact).resolve()
    output = Path(output).resolve()
    resolved = resolve_provider(provider, model, endpoint)
    spec = resolved.spec
    provider, model = spec.name, resolved.model
    scripted = spec.engine_strategy == "mock"
    if scripted and mock_script is None:
        raise ValueError("A scripted engine requires a mock response script")
    if not scripted and mock_script is not None:
        raise ValueError("A mock response script is only used by a scripted engine")
    key = os.environ.get(spec.credential_env) if spec.credential_env else None
    manifest = _read(artifact / "manifest.json")
    for name, binding in manifest.get("preparation", {}).items():
        if name.endswith("_metadata"):
            _verified(artifact, binding["path"], binding["sha256"])
    _verified(artifact, manifest["audio_track"], manifest["audio_track_sha256"])
    for node in manifest["utterances"]:
        _verified(artifact, node["audio_path"], node["audio_sha256"])
    frames = {f["sha256"]:str(_verified(artifact, f["path"], f["sha256"])) for f in manifest["frames"]}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Run output directory must be empty")
    opts = _read(artifact/"execution.json")
    pings = {k:opts.pop(k) for k in ("ping_timeout_s","ping_interval_s")}
    engines = {"default": TemporalEngine, "mock": _MockEngine, "qwen": _QwenEngine, "gemini": GeminiEngine}
    engine_class = engines[spec.engine_strategy]
    secrets = (key,) if key else ()

    engine = engine_class(None, manifest, artifact, output,
            temporal_config=_read(artifact/"temporal-config.json"), continuous=_read(artifact/"continuous.json"),
            secrets=secrets, clock=time.perf_counter, settle_ms=1000, **opts)
    engine.endpoint_secrets = endpoint_secrets(resolved.endpoint)
    original = engine.track
    authored = {n["id"]:n for n in manifest["utterances"]}
    run_id = uuid4().hex
    try:
        if spec.credential_env and not key:
            raise ValueError(f"Set {spec.credential_env} to run {provider}")
        options = dict(proxy=None, open_timeout=opts["open_timeout_s"], max_size=16*1024*1024,
                       ping_timeout=pings["ping_timeout_s"], ping_interval=pings["ping_interval_s"])
        if resolved.endpoint and resolved.endpoint.startswith("wss://"):
            options["ssl"] = ssl.create_default_context(cafile=certifi.where())
        context = ConnectionContext(model=model, endpoint=resolved.endpoint, api_key=key, output=output/"provider-wire",
                                    frame_references=frames, mock_script=mock_script, connection_options=options)
        async with spec.connect(context) as socket:
            engine.ws = socket
            result = await engine.run()
        annotate_input(engine, result, original, authored)
        annotate_playback(engine, result)
    except BaseException as exc:
        engine.log.close()
        result = _read(output/"result.json") if (output/"result.json").exists() else {"responses":[],"utterances":[],"events":engine.events}
        result.update(success=False, failure_kind="runtime_error", protocol_success=False, scenario_complete=False,
                      error={"type":type(exc).__name__, "message":engine.safe_error(str(exc))})
        if isinstance(exc, (asyncio.CancelledError,KeyboardInterrupt,SystemExit)):
            write(output/"result.json", {**result,"run_id":run_id,"provider":provider,"model":model,"mode":"adaptive",
                  "condition_id":manifest["id"],"condition_sha256":manifest["condition_sha256"],"finalized":False, "simulated":scripted})
            raise
    result.update(run_id=run_id, attempt_id=run_id, provider=provider, model=model, mode="adaptive",
                  finalized=True, simulated=scripted, condition_id=manifest["id"], condition_sha256=manifest["condition_sha256"])
    assessable = {"model_no_response", "required_response_incomplete", "missing_trigger", "decision_anchor_unavailable"}
    has_input = any(node.get("verified_client_audio", {}).get("complete_intended_speech") for node in result.get("utterances", []))
    observed = bool(has_input and result.get("response_observation_windows"))
    result["technical_completed"] = bool(result.get("protocol_success") and
        (result.get("success") or (result.get("failure_kind") in assessable and observed)))
    result["technical_disposition"] = ("completed" if result.get("success") else
        "observed_scenario_outcome" if result["technical_completed"] else "incomplete_execution")
    write(output/"result.json", result)
    return result
