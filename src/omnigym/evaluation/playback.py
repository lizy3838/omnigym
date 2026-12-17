"""Reconstruct each response from the retained prefix of each individual PCM packet."""
from io import BytesIO
from pathlib import Path
import wave

from .judge import sha


def member(root, name):
    name = Path(name)
    if ".." in name.parts:
        raise ValueError(f"Invalid evidence file reference {name}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Evidence file resolves outside the run directory")
    return path.read_bytes()


def read_pcm(data):
    with wave.open(BytesIO(data), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2 or stream.getcomptype() != "NONE":
            raise ValueError("Expected mono signed 16-bit PCM WAV")
        return stream.getframerate(), stream.readframes(stream.getnframes())


def reconstruct(pcm, rate, packets, simulated=None):
    """Check packet hashes/offsets and project nonzero samples onto the session clock."""
    if len(pcm) % 2 or rate <= 0:
        raise ValueError("Invalid PCM or sample rate")
    received_samples = 0
    retained = bytearray()
    bindings = []
    first_raw = first_release = first_play = last_play = None
    seen_raw = False
    for packet in packets:
        offset = packet["source_offset_samples"]
        n, keep = packet["received_samples"], packet["retained_samples"]
        if offset != received_samples or not 0 <= keep <= n:
            raise ValueError("Discontinuous PCM offsets or invalid retained sample count")
        payload = pcm[2*offset:2*(offset+n)]
        if len(payload) != n*2 or sha(payload) != packet["pcm_sha256"]:
            raise ValueError("Response WAV and packet hash disagree")
        received_samples += n
        start, end = packet["start_ms"], packet["end_ms"]
        if payload.strip(b"\0") and not seen_raw:
            first_raw, first_release = packet.get("raw_received_ms"), packet.get("released_ms")
            seen_raw = True
        if keep:
            if start is None or end is None or start < 0 or end < start or abs((end-start)*rate/1000 - keep) > 1.001:
                raise ValueError("Retained interval disagrees with PCM sample count")
            prefix = payload[:2*keep]
            if simulated is not None:
                dest = 2*round(start*rate/1000)
                if simulated[dest:dest+len(prefix)] != prefix:
                    raise ValueError("Retained packet differs from the rendered playback WAV")
            retained.extend(prefix)
            if prefix.strip(b"\0"):
                left = (len(prefix) - len(prefix.lstrip(b"\0")))//2
                right = (len(prefix.rstrip(b"\0"))-1)//2
                t0, t1 = start + 1000*left/rate, start + 1000*right/rate
                first_play = t0 if first_play is None else min(first_play, t0)
                last_play = t1 if last_play is None else max(last_play, t1)
        bindings.append(dict(packet))
    if 2*received_samples != len(pcm):
        raise ValueError("Packet trace does not cover the complete response WAV")
    return bytes(retained), {
        "received_samples": received_samples, "retained_samples": len(retained)//2,
        "received_pcm_sha256": sha(pcm), "retained_pcm_sha256": sha(retained),
        "sample_rate": rate, "retained_interval_bindings": bindings,
        "full_audio_retained": bool(pcm) and len(retained) == len(pcm),
        "first_nonzero_raw_audio_packet_ms": first_raw, "first_nonzero_application_release_ms": first_release,
        "first_nonzero_simulated_playback_ms": first_play, "last_nonzero_simulated_playback_ms": last_play,
    }
