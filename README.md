# OmniGym

**A Closed-Loop Evaluation Framework for Full-Duplex Omni Models**

OmniGym is a programmable framework and benchmark for closed-loop evaluation of real-time, full-duplex audio-visual omni models. Rather than replaying fixed input trajectories, OmniGym models each test case as an executable interaction episode in which an **event-driven user simulator** adapts user turns to live model responses while a **tunable environment emulator** applies controlled perceptual and transport degradations along a shared timeline.

---

## Highlights

- **Closed-Loop Live Runtime**: Combines an event-driven user simulator (pauses, interruptions, clarifications, side-talk, intent revisions) with a tunable environment emulator (audio noise/codec degradation, visual degradation, and audio/video delay & jitter) on a unified playback clock.
- **Unified Timeline DSL**: Encodes user intent $I$, model-dependent user events $\mathcal{E}$, perceptual/delivery conditions $C$, evaluator-only outcome oracles $O$, and measurements $M$ into reproducible YAML/JSON scenario specifications that compile offline and run across providers.
- **Severity-Matched Benchmark (600 Cases)**: 200 base scenarios built on 30 StreamingBench videos, each instantiated at three matched severity tiers (**Light**, **Medium**, **Heavy** — 200 per tier) across 7 distractor categories and mixed perturbations.
- **Evidence-Bound Evaluation**: Pairs deterministic playback reconstruction and symbolic timing checks with semantic LLM judging (`GPT-6-Astra` / OpenAI Responses API) over structured execution traces.

---

## Architecture

```text
  Scenario Specification         Offline Compilation            Closed-Loop Runtime             Evaluation
 ┌──────────────────────┐      ┌──────────────────────┐      ┌───────────────────────┐      ┌────────────────────┐
 │ Timeline DSL (YAML)  │      │ Speech & Audio Mix   │      │    User Simulator     │      │ Time-Aligned Trace │
 │  • User intent (I)   │ ───▶ │ Causal Video Frames  │ ───▶ │  (triggers & guards)  │ ───▶ │  • Receipt clock   │
 │  • Events & DAG (E)  │      │ Frozen Asset Digests │      │          ↕            │      │  • Playback clock  │
 │  • Environment (C)   │      │ Executable Plan (P)  │      │ Environment Emulator  │      │ Symbolic + AI Judge│
 │  • Oracle & rules(O) │      └──────────────────────┘      │  ↔ Realtime Model     │      │ Metrics & Latency  │
 └──────────────────────┘                                    └───────────────────────┘      └────────────────────┘
```

See [docs/DSL_AND_ARCHITECTURE.md](docs/DSL_AND_ARCHITECTURE.md) for the complete schema, compiler, and runtime specification.

---

## Benchmark Summary

Each of the 200 base scenarios shares the same source video (with original audio removed) and final task goal across all three severity levels, isolating distractor severity from source-video variation:

| Distractor Category | Type | Light | Medium | Heavy | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Turn-taking ambiguity | Interaction | 29 | 29 | 29 | 87 |
| Intent evolution | Interaction | 26 | 26 | 26 | 78 |
| Referential inconsistency | Interaction | 27 | 27 | 27 | 81 |
| Side-talk recovery | Interaction | 15 | 15 | 15 | 45 |
| Audio degradation | Perceptual | 29 | 29 | 29 | 87 |
| Visual degradation | Perceptual | 28 | 28 | 28 | 84 |
| Temporal degradation | Perceptual | 29 | 29 | 29 | 87 |
| Mixed distractors | Mixed | 17 | 17 | 17 | 51 |
| **Total** | **All** | **200** | **200** | **200** | **600** |

---

## Quickstart

### 1. Installation

Requires **Python >= 3.11** and **FFmpeg / FFprobe** on `PATH`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Optional extras for authoring and evaluation:

| Extra | Install command | Purpose |
| --- | --- | --- |
| `dev` | `pip install -e ".[dev]"` | Run the test suite (`pytest`) |
| `judge` | `pip install -e ".[judge]"` | Evaluate with the OpenAI Responses API (`--judge openai`) |
| `tts` | `pip install -e ".[tts]"` | Synthesize new speech tracks locally via Piper (`omnigym speak`) |
| `audio-review` | `pip install -e ".[audio-review]"` | Local Whisper ASR (`faster-whisper`) for retained audio review |

### 2. Validate the Benchmark & Run Offline Demo

Validate all 600 DSL test cases (schema, triplet matching, event DAG acyclicity, and oracle contracts) and run the self-contained offline demo without needing external media or API keys:

```bash
omnigym validate --dataset dataset
pytest -q
python examples/run_offline.py runs/demo
```

`examples/run_offline.py` generates lightweight synthetic media for the two bundled example scenarios ([examples/side_talk_recovery/](examples/side_talk_recovery/) and [examples/visual_degradation/](examples/visual_degradation/)), validates and compiles each DSL, runs a scripted closed-loop session, and writes scored JSON outputs (`session/result.json`, `evaluation/evidence.json`, `evaluation/stage-latency.json`, `evaluation/run-summary.json`) under `runs/demo/<example>/`.

---

## Running the Benchmark

### 1. Prepare External Media

Source videos (30 silent clips derived from StreamingBench), prepared speech/noise tracks, and evaluator reference images are distributed separately from this Git repository. Mount the media pack at `MEDIA_ROOT` (containing `video/`, `speech/`, and `evidence/`) and verify its integrity:

```bash
export MEDIA_ROOT=/path/to/omnigym-media
omnigym verify-media --dataset dataset --media-root "$MEDIA_ROOT"
```

See [dataset/README.md](dataset/README.md) for instructions on assembling `MEDIA_ROOT` directly from StreamingBench archives and prepared audio assets.

### 2. Compile a Scenario

```bash
CASE=dataset/cases/streamingbench_119__visual_degradation__heavy
omnigym compile "$CASE" --media-root "$MEDIA_ROOT" --output runs/compiled
```

Any byte-level differences from the reference digests (e.g., across FFmpeg or Pillow builds) are recorded in `runs/compiled/verification.json` without blocking compilation; pass `--strict-reference` to fail on any reference mismatch.

### 3. Configure a Realtime Provider

OmniGym decouples protocol adapters (`--provider`) from specific model deployments (`--model`), and supports custom WebSocket URLs via `--endpoint`. Preview a provider's native session setup offline before making any live calls:

```bash
omnigym dry-run --provider qwen --model "$MODEL_ID"
omnigym dry-run --provider mock
```

Built-in protocol adapters:

| CLI Provider | Credential Env Var | Default Endpoint | Notes |
| --- | --- | --- | --- |
| `qwen` | `DASHSCOPE_API_KEY` | `wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime` | Requires `--model`; override URL via `--endpoint` |
| `gemini` | `GEMINI_API_KEY` | Google `BidiGenerateContent` WebSocket | Requires `--model`; caps input at 1 fps while preserving 0.5 / 0.2 fps tiers |
| `glm` | `GLM_API_KEY` | `wss://open.bigmodel.cn/api/paas/v4/realtime` | Requires `--model`; native WebSocket realtime transport |
| `mock` | *(none)* | *(in-memory)* | Local scripted peer (`--mock-script <path.json>`) for offline testing; defaults to model `scripted` |

You can also plug in any custom full-duplex model (local or remote) using `omnigym.providers.register_provider` — see [docs/DSL_AND_ARCHITECTURE.md](docs/DSL_AND_ARCHITECTURE.md#4-provider-interface-and-built-in-adapters-omnigymproviders).

### 4. Run and Evaluate

```bash
export DASHSCOPE_API_KEY=your-key
export MODEL_ID=your-realtime-model-id

omnigym run runs/compiled \
  --provider qwen --model "$MODEL_ID" \
  --output runs/model-run

omnigym evaluate "$CASE" runs/model-run \
  --judge openai --model gpt-6-astra \
  --output runs/eval-run
```

`omnigym evaluate` (alias `omnigym judge`) supports four judge backends:
- `--judge codex` *(default)*: invokes a local `codex` CLI reviewer (default model `gpt-6-astra`).
- `--judge openai`: calls the OpenAI Responses API (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`; install `omnigym[judge]`).
- `--judge prepare`: extracts the structured evidence packet and prompt (`evidence.json`, `judge-prompt.txt`) for offline or human review.
- `--judge mock`: scores scripted `mock` provider runs.

Each `omnigym evaluate` call writes structured JSON outputs (`run-summary.json`, `stage-latency.json`, `evidence.json`, and `semantic-review.json`) for downstream analysis. See [docs/EVALUATION.md](docs/EVALUATION.md) for metric definitions and output fields.

---

## Authoring Custom Scenarios

OmniGym includes utilities for authoring new speech tracks and controlled audio distractors:

```bash
# Synthesize 16 kHz mono speech with a local Piper ONNX voice (requires omnigym[tts])
omnigym speak "What color is the background?" \
  --voice-model /path/to/en_US-lessac-medium.onnx --output runs/speech.wav

# Apply a calibrated audio distractor (pink, brown, rain_bursts, fan, competing_speaker, opus)
omnigym degrade-audio runs/speech.wav \
  --effect rain_bursts --severity medium --seed 12 --output runs/noisy.wav
```

See [examples/side_talk_recovery/](examples/side_talk_recovery/) and [examples/visual_degradation/](examples/visual_degradation/) for complete runnable scenarios (`source.yaml`, `oracle.json`, `metric-contract.json`, `mock.json`).

---

## Repository Structure

```text
.
├── src/omnigym/
│   ├── dsl/          # Timeline DSL loader & static validator (schema, DAG, contracts)
│   ├── compiler/     # Offline audiovisual compiler, media assembler, audio/visual degradations
│   ├── runtime/      # Closed-loop user simulator, environment emulator, and simulated playback clock
│   ├── providers/    # Realtime WebSocket adapters (Qwen, Gemini, GLM) & scripted mock transport
│   ├── evaluation/   # Evidence extraction, playback reconstruction, symbolic + AI judge, latency
│   └── cli/          # `omnigym` CLI entry point
├── dataset/          # 600 severity-matched DSL test cases, index.json, and media.json catalog
├── examples/         # Runnable synthetic examples (side-talk recovery & visual degradation)
├── docs/             # Detailed architecture, DSL, and evaluation documentation
├── tests/            # Offline unit and integration test suite
└── pyproject.toml    # Package metadata and optional dependency groups
```

---

## Documentation

- [docs/DSL_AND_ARCHITECTURE.md](docs/DSL_AND_ARCHITECTURE.md) — Timeline DSL schema, decision guards, offline compiler, runtime clocks, and provider adapters
- [docs/EVALUATION.md](docs/EVALUATION.md) — Metrics, playback reconstruction, judge backends, and latency endpoints
- [dataset/README.md](dataset/README.md) — Benchmark taxonomy, perceptual degradation parameters, media assembly, and compilation
- [examples/README.md](examples/README.md) — Walkthrough of the two self-contained runnable examples

---

## License

This repository (code, documentation, and benchmark specifications) is released under the [MIT License](LICENSE). External source videos from StreamingBench are not redistributed here and remain subject to their original license.
