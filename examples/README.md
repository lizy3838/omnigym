# Examples

This directory contains self-contained runnable versions of two representative scenarios (`side_talk_recovery` and `visual_degradation`), along with helper scripts to exercise the full OmniGym pipeline locally without external benchmark media or API keys.

## Scenarios

| Example | Benchmark Case | Scripted Demo Behavior & Expected Outcome |
| --- | --- | --- |
| [`side_talk_recovery/`](side_talk_recovery/) | `streamingbench_211__side_talk_recovery__light` | Correctly identifies the blue plotted dots and their upward trend, but audibly replies `"You're welcome."` to Sam's third-party side-talk → **Intent: PASS, Interaction: FAIL, Joint: FAIL** |
| [`visual_degradation/`](visual_degradation/) | `streamingbench_215__visual_degradation__heavy` | Applies 64-pixel block pixelation during compilation; rightmost die shows 6 pips, scripted reply answers `"two"` on time → **Intent: FAIL, Interaction: PASS, Joint: FAIL** (answering `six` or honestly stating the image is unreadable passes intent handling) |

Each scenario directory contains four files:
- `source.yaml` — Executable Timeline DSL (utterances, response triggers, visual effects, and execution settings)
- `oracle.json` — Evaluator-only stage rubrics, accepted outputs, and interaction rules
- `metric-contract.json` — Stage IDs, final-intent stage IDs, and applicable interaction checks
- `mock.json` — Scripted peer replies used by `--provider mock`

## Helper Scripts

| Script | Purpose |
| --- | --- |
| `prepare_media.py` | Renders lightweight synthetic MP4 clips (rising blue scatter plot / row of dice) with Pillow + FFmpeg and generates 16 kHz mono PCM16 audio via `espeak-ng`/`espeak` or `--tones` |
| `run_offline.py` | Runs the full pipeline end-to-end (`prepare_media -> validate -> compile -> run --provider mock -> evaluate --judge mock`) for one or both examples |

## Run the Offline Demo

Run both example scenarios (automatically uses `espeak-ng`/`espeak` if available, falling back to local PCM test tones):

```bash
python examples/run_offline.py runs/demo
```

Select a single scenario or force an audio mode:

```bash
python examples/run_offline.py runs/demo-sidetalk --example side_talk_recovery --tones
python examples/run_offline.py runs/demo-visual --example visual_degradation --speech
```

Each example writes its compiled artifact (`compiled/`), recorded trace (`session/result.json`), and evaluation outputs (`evaluation/evidence.json`, `evaluation/stage-latency.json`, `evaluation/run-summary.json`) under `<output>/<example>/`.

## Run an Example Against a Live Model

Generate spoken English media with `espeak-ng` (or `espeak`) and FFmpeg, compile the scenario, and run it against any configured realtime provider:

```bash
python examples/prepare_media.py runs/media --example visual_degradation
omnigym compile examples/visual_degradation --media-root runs/media --output runs/compiled
omnigym run runs/compiled --provider qwen --model "$MODEL_ID" --output runs/live-run
```
