# Documentation

- [DSL and System Architecture](DSL_AND_ARCHITECTURE.md) — Timeline DSL specification, bounded decision guards, offline compiler, closed-loop runtime, and realtime provider adapters.
- [Evaluation Protocol and Metrics](EVALUATION.md) — Task metrics, packet-level retained playback reconstruction, symbolic timing checks, AI judge backends, and latency endpoints.
- [Dataset Guide](../dataset/README.md) — Benchmark taxonomy (600 severity-matched cases), quantitative perceptual parameters, external media assembly from StreamingBench, and compilation checks.
- [Examples Guide](../examples/README.md) — Running the two self-contained synthetic examples (`side_talk_recovery` and `visual_degradation`).

## CLI Quick Reference

All commands are available via `omnigym` or `python -m omnigym.cli`.

| Command | Purpose |
| --- | --- |
| `omnigym validate [--dataset DIR \| --case PATH]` | Validate all 600 benchmark cases or a single scenario without external media |
| `omnigym verify-media --media-root DIR [--dataset DIR]` | Verify external media files against `dataset/media.json` SHA-256 digests |
| `omnigym compile CASE --media-root DIR --output DIR` | Compile a scenario into frozen audio tracks, causal JPEG frames, and metadata |
| `omnigym dry-run --provider PROVIDER [--model ID] [--endpoint URL]` | Inspect a provider's native session setup and endpoint offline |
| `omnigym run ARTIFACT --provider PROVIDER [--model ID] --output DIR` | Run a compiled scenario in closed-loop interaction mode |
| `omnigym evaluate CASE RUN_DIR --output DIR` | Score a recorded run (`codex`, `openai`, `prepare`, or `mock`; alias: `judge`) |
| `omnigym speak TEXT --voice-model ONNX --output WAV` | Synthesize a 16 kHz mono speech track with a local Piper voice |
| `omnigym degrade-audio SRC --effect KIND --severity LEVEL --output WAV` | Apply a calibrated noise, competing-speaker, or Opus codec degradation |
