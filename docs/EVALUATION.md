# Evaluation Protocol and Metrics

OmniGym evaluates each recorded interaction episode using deterministic playback reconstruction, symbolic timing checks, and semantic judging over a structured evidence packet bound to the run's SHA-256 digests.

---

## 1. Metrics

### Task-Level Outcomes

Every evaluated run records three task-level boolean outcomes (stored as `true`, `false`, or `null` when unresolved):

| Metric | Field Name | Definition |
| --- | --- | --- |
| **Intent handling** | `final_intent_correct` | Whether the model's audible response satisfies the user's final active request and task constraints (after any clarifications, corrections, or intent changes), including justified uncertainty or clarification when permitted under severe visual degradation. |
| **Interaction correctness** | `interaction_correct` | Conjunction of common interaction rules (`required_response_fulfillment`, `ordinary_turn_nonoverlap`) and all applicable scenario-specific checks (turn boundaries, interruption stopping, ignoring third-party side-talk, resolving referential conflicts). Trials with no extra scenario-specific rules inherit the common checks. |
| **Joint task success** *(primary)* | `task_success` | `technical_completed AND final_intent_correct AND interaction_correct`. |

Conjunctions use three-valued logic: any definite `false` yields `false`, otherwise any `null` yields `null`. Utterances and stages on unselected decision branches are marked inapplicable and excluded from scoring.

### Latency Measurements (`stage-latency.json`)

All latencies are measured in milliseconds on the client monotonic clock:

- **Response latency** *(primary)*:
  - `source_question_end_to_first_nonzero_retained_playback_ms`: from question source-audio completion to the first nonzero retained simulated playback sample of the aligned response. (When aggregating response-latency distributions, negative values from premature responses can be excluded while keeping measurable responses from failed trials.)
  - Additional diagnostic endpoints are recorded from the final PCM socket write to first nonzero retained playback (`final_pcm_write_to_first_nonzero_retained_playback_ms`), first normalized raw audio packet (`final_pcm_write_to_first_nonzero_normalized_receive_ms`), and first application release (`final_pcm_write_to_first_nonzero_application_release_ms`).
- **Interruption latency**:
  - `cue_first_pcm_write_to_old_retained_playback_end_ms`: from completion of the first interruption-cue PCM write to termination of the interrupted response's retained simulated playback, evaluated against the case's declared stopping deadline (**1,200 ms** in the benchmark).

---

## 2. Evidence Extraction and Playback Reconstruction

Before scoring, `omnigym.evaluation.evidence.build_packet` constructs a self-contained `evidence.json` packet from the case's `oracle.json`, `metric-contract.json`, and `<run_dir>/result.json`:

1. **Packet-level retained playback (`playback.py`)**: Reconstructs which received PCM packets actually entered retained simulated playback. If a response was canceled before any audio played, it counts neither as a delivered answer nor as a spoken reply to side-talk. If a response was truncated mid-speech, only the retained portion is eligible for credit.
2. **Visual evidence alignment**: Attaches the oracle's grounded reference metadata together with the identity and send timestamp of the closest delivered input frame under the tested provider's frame policy.
3. **Optional local ASR (`acoustics.py`)**: If `omnigym[audio-review]` is installed and `OMNIGYM_ASR_MODEL` points to a local Whisper model directory, retained playback clips can be transcribed locally to enrich acoustic evidence.

---

## 3. Running Evaluation (`omnigym evaluate`)

```bash
omnigym evaluate <CASE_DIR> <RUN_DIR> \
  --judge openai \
  --model gpt-6-astra \
  --output <EVAL_DIR>
```

(`omnigym judge` is an alias for `omnigym evaluate`.)

### Supported Judge Backends

| `--judge` Mode | Behavior | Requirements |
| --- | --- | --- |
| `codex` *(default)* | Runs a read-only `codex exec` review session (default model `gpt-6-astra`, medium reasoning effort). | Authenticated `codex` CLI on `PATH` |
| `openai` | Calls the OpenAI Responses API with structured JSON output (`store=False`, `max_retries=0`). | `pip install -e ".[judge]"`, `OPENAI_API_KEY` (optional `OPENAI_BASE_URL`) |
| `prepare` | Generates `evidence.json`, `judge-prompt.txt`, and `run-summary.json` without invoking a model (useful for manual audit). | Offline (no credentials) |
| `mock` | Scores scripted `mock` provider runs deterministically for offline testing and demos. | Offline (mock runs only) |

### Judge Prompt & Validation

The judge prompt is assembled from three versioned text resources under `src/omnigym/evaluation/`:
- `policy.txt` — Core evaluation protocol (active stages, retained playback rules, intent handling, and interaction checks).
- `evaluator.txt` — Step-by-step review procedure.
- `response-format.txt` — Required JSON schema with mandatory JSON-pointer citations (`evidence`) pointing into `reviewer_packet`.

`omnigym.evaluation.judge.score_answer` validates every returned verdict before computing final scores:
- Every stage and declared check must be covered in authored order.
- Every JSON pointer in `evidence` must resolve inside `reviewer_packet`.
- Intent handling credit and response completion require nonzero retained audio samples.
- Truncated responses cannot be credited solely from full unplayed provider captions.

Each evaluation directory records `evidence.json`, `judge-prompt.txt`, `evaluation-config.json`, `semantic-review.json` (or `mock-review.json`), `stage-latency.json`, `score.json`, and `run-summary.json`. All outputs are self-contained machine-readable JSON files that can be parsed directly for any custom multi-run or per-category downstream analysis.
