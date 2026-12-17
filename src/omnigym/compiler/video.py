"""Select the latest native PTS at each tick, apply native-resolution effects, and encode model frames."""
from __future__ import annotations

import bisect
import hashlib
import io
import json
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from fractions import Fraction

from PIL import Image


def probe(path, program):
    command = [program, "-v", "error", "-show_frames", "-show_streams", "-show_entries",
               "stream=codec_type,time_base:frame=media_type,best_effort_timestamp,duration_time,pkt_duration_time",
               "-of", "json", str(path)]
    data = json.loads(subprocess.check_output(command))
    streams = data["streams"]
    if [s["codec_type"] for s in streams] != ["video"]:
        raise ValueError("source must contain one silent video stream")
    tb = Fraction(streams[0]["time_base"])
    points = [int(f["best_effort_timestamp"]) for f in data["frames"]]
    if not points or tb <= 0 or any(a > b for a,b in zip(points,points[1:])):
        raise ValueError("missing or nonmonotonic source PTS")
    last = data["frames"][-1]
    length = Fraction(last.get("duration_time") or last.get("pkt_duration_time") or "0")
    if length <= 0 and len(points) > 1:
        length = (points[-1] - points[-2]) * tb
    return tb, points, length


def effect_graph(spec, tb, points):
    if tb != Fraction(spec["time_base"]):
        raise ValueError("visual recipe time base differs from source")
    first, end = (bisect.bisect_left(points, spec[k]) for k in ("start_pts","end_pts"))
    if first >= end or first >= len(points):
        raise ValueError("empty native visual intervention")
    r = spec["roi"]
    x, y, width, height = (r[k] for k in ("x","y","width","height"))
    if spec["kind"] == "local_blur":
        radius = spec["blur_radius"]
        patch = f"boxblur=luma_radius={radius}:luma_power=1:chroma_radius={radius//2}:chroma_power=1"
    elif spec["kind"] == "pixelate":
        size = spec["pixel_size"]
        patch = (f"scale={max(1,width//size)}:{max(1,height//size)}:flags=area,"
                 f"scale={width}:{height}:flags=neighbor,setsar=1")
    else:
        raise ValueError("unknown visual recipe")
    return (f"[0:v:0]split=2[base][patch];[patch]crop={width}:{height}:{x}:{y},{patch}[fx];"
            f"[base][fx]overlay=x={x}:y={y}:eof_action=pass:repeatlast=0:"
            f"enable='gte(n,{first})*lt(n,{end})'[out]")


def read_png(stream):
    signature = stream.read(8)
    if signature != b"\x89PNG\r\n\x1a\n":
        raise ValueError("decoder did not emit the expected PNG")
    parts = [signature]
    while True:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("truncated PNG header")
        size, name = struct.unpack(">I4s", header)
        payload = stream.read(size + 4)
        if len(payload) != size + 4:
            raise ValueError("truncated PNG body")
        parts.extend((header,payload))
        if name == b"IEND":
            return b"".join(parts)


def encode(png, width):
    with Image.open(io.BytesIO(png)) as opened:
        image = opened.convert("RGB")
        height = max(2, round(image.height * width / image.width))
        image = image.resize((width,height), Image.Resampling.LANCZOS)
    for quality in (90, 85, 80, 75, 70, 65, 60):
        stream = io.BytesIO()
        image.save(stream, "JPEG", quality=quality, subsampling=0, optimize=False)
        data = stream.getvalue()
        if 4 * ((len(data) + 2) // 3) <= 256 * 1024:
            return data, height, quality
    raise ValueError("sample exceeds the 256 KiB base64 JPEG budget")


def render(case, source, output, ffmpeg, ffprobe):
    v = case["timeline"]["video"]
    duration = v["input_duration_ms"]
    tb, pts, last_duration = probe(source, ffprobe)
    original_ms = case["continuous"]["original_source_start_ms"]
    tick_ms = tb * 1000
    first = min(range(len(pts)), key=lambda n: abs(float(pts[n]*tick_ms) - original_ms))
    origin = pts[first]
    if abs(float(origin*tick_ms) - original_ms) > 0.01:
        raise ValueError("source interval must begin at an actual frame PTS")
    if (pts[-1] - origin)*tick_ms + last_duration*1000 < duration-1:
        raise ValueError("source too short for the declared continuous interval")
    ticks = [round(i * 1000/v["fps"], 6) for i in range(math.ceil(duration*v["fps"]/1000))]
    selected = [bisect.bisect_right(pts, origin + Fraction(str(t))/tick_ms)-1 for t in ticks]
    unique = sorted(set(selected))
    selection = "+".join(f"eq(n\\,{n})" for n in unique)
    graph = f"select='{selection}',showinfo"
    command = [ffmpeg,"-hide_banner","-loglevel","info","-copyts","-i",str(source)]
    visual = case.get("visual")
    if visual:
        graph = effect_graph(visual, tb, pts) + ";[out]format=yuv420p," + graph + "[sampled]"
        command.extend(["-filter_complex", graph, "-map", "[sampled]"])
    else:
        command.extend(["-map","0:v:0","-vf",graph])
    command.extend(["-an","-fps_mode","passthrough","-frames:v",str(len(unique)),
                    "-c:v","png","-threads","1","-f","image2pipe","pipe:1"])
    frames, timing = [], []
    (output/"frames").mkdir()
    with tempfile.TemporaryFile(mode="w+b") as log:
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log) as proc:
            try:
                previous = None
                for n, (tick, idx) in enumerate(zip(ticks,selected)):
                    if idx != previous:
                        png = read_png(proc.stdout)
                        decoded_sha = hashlib.sha256(png).hexdigest()
                        jpeg, height, quality = encode(png,v["width"])
                        sha = hashlib.sha256(jpeg).hexdigest()
                        previous = idx
                    name = f"frames/{n:06d}.jpg"
                    (output/name).write_bytes(jpeg)
                    relative = float((pts[idx]-origin)*tick_ms)
                    frame = {"index":n,"path":name,"sha256":sha,"source_ms":tick,"evidence_source_ms":relative,
                             "scheduled_ms":tick,"width":v["width"],"height":height}
                    frames.append(frame)
                    timing.append({"frame_index":n,"decode_index":idx,"pts":pts[idx],"time_base":str(tb),
                                   "sampling_tick_ms":tick,"pts_ms":relative,"original_pts_ms":float(pts[idx]*tick_ms),
                                   "source_age_at_sampling_ms":tick-relative,"scheduled_client_send_ms":tick,
                                   "decoded_frame_sha256":decoded_sha,"jpeg_quality":quality,"model_frame_sha256":sha})
                if proc.stdout.read(1) or proc.wait():
                    raise ValueError("decoder emitted unexpected output")
            except BaseException as error:
                proc.kill()
                proc.wait()
                log.seek(0)
                diagnostic = log.read().decode(errors="replace")[-1400:]
                raise ValueError(f"frame extraction failed: {error}\n{diagnostic}") from error
        log.seek(0)
        observed = [int(m.group(1)) for line in log for m in [re.search(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", line)] if m]
        if observed[:len(unique)] != [pts[idx] for idx in unique]:
            raise ValueError("decoder output PTS differs from causal selection")
    with Path(source).open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return frames, {"schema_version":1,"source":v["source"],"source_sha256":source_sha,
                    "selection_rule":"latest decoded frame with PTS <= regular sample tick; no future frame","original_source_start_ms":float(origin*tick_ms),
                    "source_pts_start":pts[0],"source_pts_start_ms":float(pts[0]*tick_ms),"frames":timing}
