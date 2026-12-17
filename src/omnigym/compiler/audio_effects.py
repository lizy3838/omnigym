"""Render 16 kHz mono speech and audio distractors for authored scenarios."""
from pathlib import Path
import math
import subprocess
import tempfile
import wave

import numpy as np

RATE = 16_000
SNR = {"light": 20, "medium": 12, "heavy": 4}
BITRATE = {"light": 16_000, "medium": 10_000, "heavy": 6_000}


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Expected mono, 16 kHz, 16-bit PCM: {path}")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").copy()


def write_pcm(path, samples):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes(np.clip(samples, -32768, 32767).astype("<i2").tobytes())


def noise_samples(kind, count, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    spectrum = np.fft.rfft(rng.standard_normal(count))
    hz = np.fft.rfftfreq(count, 1 / RATE)
    t = np.arange(count) / RATE
    if kind in {"pink", "brown"}:
        spectrum /= np.maximum(hz, 20) ** (0.5 if kind == "pink" else 1.0)
        spectrum[0] = 0
        noise = np.fft.irfft(spectrum, n=count)
    elif kind == "rain_bursts":
        spectrum *= np.minimum(hz / 500, 1)
        spectrum[0] = 0
        duration = count / RATE
        envelope = np.full(count, 0.06)
        for center in np.linspace(0.15 * duration, 0.85 * duration, max(2, math.ceil(duration / 2))):
            width = rng.uniform(0.08, 0.25) * min(duration, 2)
            amplitude = rng.uniform(0.5, 1.3)
            envelope += amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)
        noise = np.fft.irfft(spectrum, n=count) * envelope
    elif kind == "fan":
        texture = np.fft.irfft(spectrum * np.exp(-hz / 1000), n=count)
        texture /= max(float(np.std(texture)), 1e-12)
        hum = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate((80, 160, 240)))
        noise = (texture * 0.55 + hum) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.7 * t) ** 2)
    else:
        raise ValueError(f"Unknown noise type: {kind}")
    return noise - noise.mean()


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", *map(str, args)], check=True)


def degrade(source, output, *, kind, severity, seed=0, background=None):
    samples = read_pcm(source)
    clean = samples.astype(float) / 32768
    if not len(clean) or not np.any(np.abs(samples.astype(float)) >= 32):
        raise ValueError("Audio degradation requires audible source speech.")
    if severity not in SNR:
        raise ValueError(f"Unknown severity: {severity}")
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("Choose a separate output file for the degraded speech.")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    if kind == "opus":
        with tempfile.TemporaryDirectory() as tmp:
            encoded, decoded = Path(tmp)/"voice.opus", Path(tmp)/"decoded.wav"
            ffmpeg("-i", source, "-map_metadata", "-1", "-ac", 1, "-ar", RATE, "-c:a", "libopus",
                   "-b:a", BITRATE[severity], "-vbr", "off", "-application", "voip", "-frame_duration",
                   20, "-compression_level", 10, "-fflags", "+bitexact", "-flags:a", "+bitexact", encoded)
            ffmpeg("-i", encoded, "-map_metadata", "-1", "-ac", 1, "-ar", RATE, "-c:a", "pcm_s16le", decoded)
            values = read_pcm(decoded)
            if abs(len(values) - len(samples)) > RATE // 10:
                raise ValueError("Opus decoding changed speech duration by over 100 ms.")
            write_pcm(output, np.pad(values, (0,max(0,len(samples)-len(values))))[:len(samples)])
        return {"kind":kind, "bitrate_bps":BITRATE[severity]}
    if kind == "competing_speaker":
        if background is None:
            raise ValueError("Supply a background speech WAV with --background.")
        other = read_pcm(background)
        noise = np.pad(other.astype(float), (0, max(0, len(samples)-len(other))))[:len(samples)]
    else:
        noise = noise_samples(kind,len(clean),seed)
    threshold = max(32, np.abs(samples.astype(float)).max() * 0.01)
    rms = np.sqrt(np.mean(clean[np.abs(samples.astype(float)) >= threshold] ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    if noise_rms == 0:
        raise ValueError("The interference track contains only silence.")
    mixed = clean + noise * (rms / (10 ** (SNR[severity] / 20) * noise_rms))
    gain = min(1.0, 0.98 / max(float(np.abs(mixed).max()),1e-12))
    write_pcm(output, np.rint(mixed * gain * 32767))
    return {"kind":kind, "snr_db":SNR[severity], "gain":gain, "seed":seed}


def synthesize(text, model, output):
    if not text.strip():
        raise ValueError("Speech text is empty.")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)/"speech.wav"
        subprocess.run(["piper", "--model", str(model), "--output-file", str(raw), "--length-scale", "1",
                        "--noise-scale", "0", "--noise-w-scale", "0", "--sentence-silence", "0"],
                       input=text + "\n", text=True, check=True)
        ffmpeg("-i",raw,"-map_metadata","-1","-ac",1,"-ar",RATE,"-af",
               "loudnorm=I=-16:TP=-1.5:LRA=11","-c:a","pcm_s16le",output)
    return {"output":str(output)}
