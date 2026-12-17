# Timeline DSL and System Architecture

OmniGym represents each benchmark test case as an executable interaction episode $\mathcal{S} = (I, \mathcal{E}, C, O, M)$ rather than a fixed multimodal trace:

| Component | Meaning | Representation in OmniGym |
| --- | --- | --- |
| $I$ | Underlying user intent | Final task goal in `oracle.json` (`final_intent`, `final_intent_stage_ids`) |
| $\mathcal{E}$ | User events and dependencies | Speech actions, triggers, and bounded `decisions` in `source.yaml` |
| $C$ | Media and delivery conditions | Video/audio sources, visual effects (`visual`), and transport perturbations (`temporal`) in `source.yaml` |
| $O$ | Outcome oracle (evaluator-only) | Grounded evidence frames, stage rubrics, and interaction checks in `oracle.json` |
| $M$ | Measurements | Active stage contracts (`metric-contract.json`), time-aligned trace, and latency endpoints |

Keeping the specification declarative allows the same interaction logic to be compiled once and executed reproducibly across different full-duplex omni models, while resolving model-dependent timestamps dynamically at runtime.

---

## 1. Timeline DSL (`source.yaml`)

Each case directory contains `source.yaml` alongside two evaluator-only files (`oracle.json` and `metric-contract.json`). Every `source.yaml` includes six top-level sections:

1. **Case metadata**: `schema_version: 1`, `id`, `family`, `severity`, `parent_id`, `source_id`.
2. **`timeline`**: Session settings (`server_vad`, chunking, playback settings), video stream parameters (`source`, `fps`, `width`, `input_duration_ms`), audio speech nodes (`audio.speech`), and optional bounded decision graphs (`decisions`).
3. **`visual`**: Optional native-geometry visual effect (`local_blur` or `pixelate`, ROI coordinates, and `[start_pts, end_pts]` interval).
4. **`interaction`**: Speaker role bindings (`primary_user`, competing speakers, addressee labels) and utterance transcript/provenance metadata.
5. **`continuous`**: Continuous 1x source clock configuration, required speech/response IDs, intentionally interrupted stage IDs, and completion policy (`all_required_input_and_playback_then_tail`).
6. **`temporal` & `execution`**: Transport delay/jitter configuration and runtime timeouts/playback budgets.

### Event Scheduling and Triggers

Every utterance $e_i = (a_i, \tau_i, g_i)$ in `timeline.audio.speech` binds a 16 kHz mono PCM16 audio file (`audio_path`), a role (`user` or `competitor`), an `expects_response` flag, and exactly one scheduling anchor:

- **Fixed timestamp (`at_ms`)**: Emitted at a known source-clock offset.
- **Utterance-relative (`after`)**: Emitted `delay_ms` after another speech node finishes (`after: {speech_id: ..., delay_ms: ...}`).
- **Model-dependent trigger (`trigger`)**: Emitted `delay_ms` after an observable model event linked to `after_speech_id`:
  - `response.playback_started` (used for mid-response interruptions)
  - `response.playback_finished` (used for turn-by-turn follow-ups and side-talk recovery)
  - `response.first_audio`
  - `response.done`

```yaml
audio:
  speech:
    - id: initial
      audio_path: speech/initial.wav
      at_ms: 1000
      role: user
      expects_response: true
      commit: false
      cancel_policy: none
      clear_playback: false

    - id: final
      audio_path: speech/final.wav
      trigger:
        event: response.playback_finished
        after_speech_id: initial
        require_completed: true
        delay_ms: 200
      role: user
      expects_response: true
      commit: false
      cancel_policy: none
      clear_playback: false
```

`omnigym.dsl.validate_case` checks schema compliance, relative media paths, unique IDs, valid anchor references, and DAG acyclicity before compilation or execution.

### Bounded Decision Graphs (`decisions`)

To support adaptive follow-ups (e.g., clarifying a referential conflict or adjusting a follow-up after side-talk), a scenario may declare bounded decision nodes (`omnigym-decision-v2`):

- Each decision observes an `anchor_speech_id` response (streamed text or playback presence within a closed time window) and evaluates an ordered list of rules using `first_match_wins`.
- Supported rule operators: `boolean_equals`, `word_contains_any`, `phrase_contains_any`.
- Exactly one branch is selected at runtime (falling back to `default_branch_id` if no rule matches, or `fallback_branch_id` on timeout). Utterances on unselected branches remain inactive and are marked inapplicable during evaluation.
- Branch guards control user-simulator routing only; they are never used as correctness oracles.

---

## 2. Offline Compilation (`omnigym.compiler`)

Moving media synthesis and frame processing out of the live runtime loop keeps execution deterministic and low-jitter. Running `omnigym compile`:

1. **Audio preparation (`audio`)**:
   - Validates all bound speech WAVs (mono, 16 kHz, 16-bit PCM).
   - Resolves statically known timings (`at_ms` and static `after` chains) and mixes them onto `audio_track.wav` (preserving sample-accurate saturation on overlaps).
   - Copies response-triggered and branched utterances into `utterances/<id>.wav` for live injection when their runtime triggers fire.
   - Chunks the timeline into `audio_chunks` (default 100 ms per chunk).
2. **Causal visual compilation (`video.render`)**:
   - Extracts frames causally: for each sample tick, selects the latest native frame whose PTS is $\le$ the tick.
   - Applies any declared `local_blur` or `pixelate` transform in the original video geometry over the specified PTS interval and ROI, then resizes with Lanczos to `video.width` and encodes JPEGs.
3. **Artifact manifest & verification**:
   - Writes `manifest.json` along with verified sidecars (`continuous.json`, `interaction.json`, `temporal-config.json`, `execution.json`, `frame-pts.json`, `oracle.json`, `metric-contract.json`, and `decisions.json` if present).
   - For benchmark cases declaring a `reference` section, compares the compiled audio track, utterance WAVs, and ordered JPEG digest sequence against the reference and writes the report to `verification.json` (pass `--strict-reference` to fail on codec byte differences).

### Authoring Utilities

For creating custom scenarios (`omnigym.compiler.audio_effects`):
- `omnigym speak TEXT --voice-model VOICE.onnx --output OUT.wav` synthesizes deterministic 16 kHz mono speech via local Piper ONNX voices (loudness-normalized to `-16 LUFS`).
- `omnigym degrade-audio SRC.wav --effect KIND --severity LEVEL --seed N --output OUT.wav` generates calibrated distractors matching the standard severity tiers:
  - Noise / competing speech (`pink`, `brown`, `rain_bursts`, `fan`, `competing_speaker`): SNR `20 / 12 / 4 dB` for `light / medium / heavy`.
  - Codec impairment (`opus` via `libopus` VoIP CBR): `16 / 10 / 6 kbps` for `light / medium / heavy`.

---

## 3. Closed-Loop Runtime (`omnigym.runtime`)

At runtime, `run_session` verifies all compiled artifact hashes and orchestrates three coupled components on a single monotonic client clock:

1. **Event-Driven User Simulator (`scheduler.py`, `decisions.py`)**:
   - Streams the continuous 1x audiovisual timeline while monitoring incoming model responses.
   - Activates dynamic utterances when their trigger conditions (`response.playback_started`, `response.playback_finished`, etc.) and decision guards are satisfied.
2. **Tunable Environment Emulator (`temporal.py`)**:
   - Injects controlled transport perturbations independently of the compiled media bytes, seeded deterministically via `temporal.seed`:
     - `identity` (no added transport delay)
     - `fixed_multimodal_delay`
     - `application_bidirectional_delay`
     - `frame_arrival_jitter`
     - `audio_leads_video`
     - `video_leads_audio`
   - Keeps the initial silent bootstrap packet unperturbed so session setup remains clean across modes.
3. **Simulated Playback Clock & Telemetry (`stream.py`, `evidence.py`)**:
   - Separately records:
     - **Source time**: position in the input episode.
     - **Client write time**: start and completion of audio/video socket writes.
     - **Client receipt time**: arrival of adapter-normalized response packets.
     - **Simulated playback time**: when PCM audio samples enter and drain from a real-time FIFO playback queue (including truncation or clearing on server/client cancellation).
   - Distinguishing receipt from playback ensures that audio received from the server but discarded after cancellation is never miscounted as audible output.

---

## 4. Provider Interface and Built-In Adapters (`omnigym.providers`)

OmniGym is model-agnostic: the runtime talks to any full-duplex service through a unified JSON event stream contract (`RealtimeSocket`) and provider registry (`omnigym.providers.base`). Protocol families are decoupled from model IDs—remote deployments always pass `--model <MODEL_ID>` (and optionally `--endpoint <WS_URL>`) rather than hardcoding model versions.

### Built-In Reference Adapters

| CLI Provider | Auth Env Var | Default Endpoint | Engine Strategy & Notes |
| --- | --- | --- | --- |
| `qwen` | `DASHSCOPE_API_KEY` | `wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime` | `qwen` strategy (`EmptyTurnLifecycle` for empty server turn markers) |
| `gemini` | `GEMINI_API_KEY` | Google Generative Language `BidiGenerateContent` WebSocket | `gemini` strategy (`GeminiEngine` caps input at 1 fps while preserving 0.5 / 0.2 fps tiers) |
| `glm` | `GLM_API_KEY` | `wss://open.bigmodel.cn/api/paas/v4/realtime` | `default` strategy; normalizes GLM conversation item namespaces |
| `mock` | *(none)* | *(in-memory)* | `mock` strategy; local scripted peer (`--mock-script <path.json>`) for offline testing (`--model` defaults to `scripted`) |

Notes:
- **Explicit deployment selection**: All remote providers require `--model <MODEL_ID>` in the CLI (or `model=...` in `run_session` / `describe_config`) and accept `--endpoint <WS_URL>` (`endpoint=...`) to target custom, regional, or local deployments.
- **Offline inspection**: Run `omnigym dry-run --provider <name> --model <MODEL_ID>` (or `--provider mock`) to verify the resolved endpoint and native session setup payload without credentials or network access.

### Registering a Custom Full-Duplex Model

To evaluate a new realtime model (local server or external API), implement an async context manager `connect(context: ConnectionContext)` yielding a `RealtimeSocket` (supporting `async send(str)`, `async recv() -> str`, and `__aiter__`), then register it with `register_provider`:

```python
from contextlib import asynccontextmanager
import asyncio
from omnigym.providers import ConnectionContext, register_provider
from omnigym.runtime import run_session

@asynccontextmanager
async def connect_my_model(ctx: ConnectionContext):
    # Open your WebSocket / transport using ctx.endpoint, ctx.model, ctx.api_key,
    # ctx.connection_options, and wrap it to yield normalized JSON event strings.
    socket = await MyNormalizedSocket.open(ctx.endpoint, model=ctx.model, api_key=ctx.api_key)
    try:
        yield socket
    finally:
        await socket.close()

register_provider(
    "my_model",
    connect_my_model,
    default_endpoint="ws://localhost:9000/realtime",
    credential_env="MY_MODEL_API_KEY",  # optional; omit for local unauthenticated servers
    engine_strategy="default",          # "default" | "qwen" | "gemini" | "mock"
)

result = asyncio.run(
    run_session("runs/compiled", "runs/my-model-r1", "my_model", model="my-omni-v1")
)
```

`register_provider` also accepts optional `default_model`, `prepare_endpoint(override, model) -> str`, and `preview_setup(model)` hooks for customizing URL formatting and `omnigym dry-run` previews.
