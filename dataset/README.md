# OmniGym Benchmark Dataset

The OmniGym benchmark contains **600 severity-matched DSL test cases** constructed from **200 base scenarios** over **30 StreamingBench source videos**. Each base scenario is instantiated at **Light**, **Medium**, and **Heavy** severity while sharing the exact same source video (with original audio stripped) and final task intent, isolating distractor intensity from source-video differences.

---

## Distribution

| Distractor Category | Class | Light | Medium | Heavy | Total | Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `turn_taking_ambiguity` | Interaction | 29 | 29 | 29 | 87 | 14.5% |
| `intent_evolution` | Interaction | 26 | 26 | 26 | 78 | 13.0% |
| `referential_inconsistency` | Interaction | 27 | 27 | 27 | 81 | 13.5% |
| `side_talk_recovery` | Interaction | 15 | 15 | 15 | 45 | 7.5% |
| `audio_degradation` | Perceptual | 29 | 29 | 29 | 87 | 14.5% |
| `visual_degradation` | Perceptual | 28 | 28 | 28 | 84 | 14.0% |
| `temporal_degradation` | Perceptual | 29 | 29 | 29 | 87 | 14.5% |
| `mixed` | Mixed | 17 | 17 | 17 | 51 | 8.5% |
| **Total** | | **200** | **200** | **200** | **600** | **100.0%** |

Interaction, perceptual, and mixed distractors account for **48.5%**, **43.0%**, and **8.5%** of the benchmark, respectively.

### Quantitative Perceptual Degradation Parameters

Perceptual tiers follow the standardized configurations below:

| Degradation Parameter | Light | Medium | Heavy |
| --- | ---: | ---: | ---: |
| Noise / competing-speech SNR (dB) | 20 | 12 | 4 |
| Target audio bitrate (Opus, kbps) | 16 | 10 | 6 |
| Video width (px) | 640 | 320 | 160 |
| Video sampling rate (fps) | 1.0 | 0.5 | 0.2 |
| Local blur radius (px) | 3 | 10 | 24 |
| Pixelation block size (px) | 8 | 24 | 64 |

Audio interference tracks include competing speech, rain bursts (`rain_bursts`), fan noise (`fan`), pink noise (`pink`), and brown noise (`brown`). Temporal degradation applies controlled audio/video transport delay, frame arrival jitter, and A/V lead/lag modes declared in each case's `temporal` block.

---

## Directory Layout

```text
dataset/
├── index.json                              # Catalog of all 600 cases (case_id, parent_id, category, severity, source_id, path)
├── media.json                              # External asset inventory, StreamingBench video revisions, and per-case audio map
└── cases/
    └── <source>__<category>__<severity>/
        ├── source.yaml                     # Executable Timeline DSL, media SHA-256 bindings, temporal & execution config
        ├── oracle.json                     # Evaluator-only criteria, rubrics, grounded visual evidence, interaction rules
        └── metric-contract.json            # Stage IDs, final-intent stage IDs, and applicable interaction check IDs
```

All 600 cases can be validated offline without downloading any media:

```bash
omnigym validate --dataset dataset
```

In Python, load and validate a case directly:

```python
from omnigym.dsl import load_case, validate_dataset

summary = validate_dataset("dataset")
case = load_case("dataset/cases/streamingbench_119__visual_degradation__heavy")
```

Only the compiled audiovisual stream from `source.yaml` is sent to the evaluated model; `oracle.json` and `metric-contract.json` are consumed solely by the evaluator.

---

## External Media Pack

Because source videos and synthesized audio are too large for Git, they are mounted externally at a user-chosen `MEDIA_ROOT` directory (`video/`, `speech/`, `evidence/`):

| Asset Group | Files | Total Size | Description |
| --- | ---: | ---: | --- |
| Silent source videos (`video/`) | 30 | 4.16 GiB (4,462,338,594 B) | StreamingBench clips with original audio removed |
| Speech & interference tracks (`speech/`) | 632 | 87.66 MiB (91,915,348 B) | 472 direct DSL WAVs (62.22 MiB) plus component/noise stems |
| Evaluator reference images (`evidence/`) | 82 | 1.94 MiB (2,030,050 B) | Grounded keyframe snapshots referenced by `oracle.json` |
| **Total** | **744** | **4.24 GiB (4,556,283,992 B)** | Indexed with exact SHA-256 digests in `dataset/media.json` |

### Verifying a Mounted Media Pack

```bash
omnigym verify-media --dataset dataset --media-root /path/to/omnigym-media
```

### Assembling Media from StreamingBench & Local Files

`dataset/media.json` records the exact upstream HuggingFace repository (`mjuicem/StreamingBench`), commit revision, ZIP archive URL, member path, CRC-32, raw MP4 SHA-256, and stripped silent MP4 SHA-256 for all 30 source videos.

If you have the StreamingBench ZIP archives (or extracted MP4s) together with the speech WAVs and reference JPEGs in a directory `/path/to/supplied-files`, assemble and verify `MEDIA_ROOT` automatically:

```bash
python -m omnigym.compiler.media \
  --dataset dataset \
  --from-dir /path/to/supplied-files \
  --media-root /path/to/omnigym-media

omnigym verify-media --dataset dataset --media-root /path/to/omnigym-media
```

The assembler matches files by SHA-256 digest and remuxes upstream StreamingBench videos to silent MP4s (`-map 0:v:0 -an -c:v copy -movflags +faststart`). Individual cases only require their own bound video and speech WAVs to compile.

---

## Compiling Cases

Compile any case into a frozen runtime artifact:

```bash
omnigym compile dataset/cases/streamingbench_119__audio_degradation__light \
  --media-root /path/to/omnigym-media \
  --output runs/compiled-case
```

During compilation, OmniGym:
1. Verifies the input video and speech WAVs against `media_sha256`.
2. Mixes statically scheduled utterances onto a 16 kHz mono PCM16 track (`audio_track.wav`) while preserving response-triggered and branched utterances as individual WAVs under `utterances/`.
3. Extracts causal video frames (selecting the latest native frame whose PTS is at or before each sample tick), applies any declared `local_blur` or `pixelate` transform in native frame geometry, resizes with Lanczos to the declared width, and encodes JPEGs.
4. Compares the compiled audio track, utterance WAVs, and ordered JPEG frame sequence against the case's `reference` digests (generated with Python 3.13, FFmpeg/FFprobe 7.0.2, and Pillow 12.2.0) and writes the result to `verification.json`.

By default, differences caused by other FFmpeg or image codec builds are recorded in `verification.json` without blocking compilation. Pass `--strict-reference` (or `verify_reference=True` in `omnigym.compiler.compile_case`) to enforce exact byte-for-byte matches.
