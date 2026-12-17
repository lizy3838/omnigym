"""Optional, local-only transcription of the packet-bound retained PCM."""
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import wave


@lru_cache(maxsize=1)
def _open_model(directory):
    if not Path(directory).is_dir():
        raise ValueError("OMNIGYM_ASR_MODEL must point to a local CTranslate2 model directory")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("Install omnigym[audio-review] for offline retained-audio transcription") from exc
    return WhisperModel(directory, device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True)


def project_word(start, end, rate, packets):
    """Map a word interval on concatenated retained audio back to the client clock."""
    lo, hi = start*rate, end*rate
    total = 0
    spans = []
    for p in packets:
        n = p["retained_samples"]
        left, right = max(lo, total), min(hi, total+n)
        if right > left:
            spans.append([p["start_ms"]+(left-total)*1000/rate, p["start_ms"]+(right-total)*1000/rate])
        total += n
    return spans


def retained_asr(kept, rate, packets):
    directory = os.environ.get("OMNIGYM_ASR_MODEL")
    if not directory or not kept or not kept.strip(b"\0"):
        return None
    model = _open_model(directory)
    audio = BytesIO()
    with wave.open(audio, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(kept)
    audio.seek(0)
    segments, info = model.transcribe(audio, beam_size=1, condition_on_previous_text=False, word_timestamps=True)
    text, words = [], []
    for segment in segments:
        text.append(segment.text.strip())
        for w in segment.words or []:
            words.append({"text": w.word, "start_s": w.start, "end_s": w.end, "probability": w.probability,
                          "retained_client_intervals_ms": project_word(w.start, w.end, rate, packets)})
    return {"method": "faster-whisper / CTranslate2, CPU int8, beam size 1", "model_directory": Path(directory).name,
            "language": info.language, "language_probability": info.language_probability,
            "text": " ".join(text), "words": words, "source": "actual_retained_pcm",
            "limitations": "Automatic transcription and approximate word timestamps. Neither establishes acoustically "
                           "ambiguous words, tones or precise speech onset."}
