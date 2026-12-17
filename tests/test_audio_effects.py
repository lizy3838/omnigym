import numpy as np
import pytest
from omnigym.compiler.audio_effects import RATE, degrade, read_pcm, write_pcm

@pytest.mark.parametrize("kind", ["pink", "brown", "fan", "rain_bursts", "competing_speaker"])
def test_measured_snr_and_reproducibility(tmp_path, kind):
    t = np.arange(RATE) / RATE
    signal = np.rint(6000 * np.sin(t * 2 * np.pi * 220)).astype("int16")
    source, background = tmp_path / "user.wav", tmp_path / "other.wav"
    write_pcm(source, signal)
    write_pcm(background, 4000 * np.cos(t * 2 * np.pi * 440))
    for level, target in [("light", 20), ("medium", 12), ("heavy", 4)]:
        out = tmp_path / f"{level}.wav"
        meta = degrade(source, out, kind=kind, severity=level, seed=11, background=background)
        received = read_pcm(out).astype(float)
        expected = signal.astype(float) * meta["gain"] * (32767 / 32768)
        active = np.abs(signal) >= max(32, np.max(np.abs(signal)) * 0.01)
        snr = 10 * np.log10(np.mean(expected[active]**2) / np.mean((received-expected)**2))
        assert snr == pytest.approx(target, abs=0.02)
        second = tmp_path / "again.wav"
        degrade(source, second, kind=kind, severity=level, seed=11, background=background)
        assert out.read_bytes() == second.read_bytes()
