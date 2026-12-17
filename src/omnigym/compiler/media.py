"""Assemble a mounted media pack from locally supplied files and StreamingBench ZIPs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from omnigym.dsl import media_path
from . import digest


def publish(source, target, expected):
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"existing media differs from catalog: {target.name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / target.name
        try:
            os.link(source, staged)
        except OSError:
            shutil.copyfile(source, staged)
        if digest(staged) != expected:
            raise ValueError(f"media checksum mismatch: {target.name}")
        try:
            os.link(staged, target)
        except FileExistsError:
            if digest(target) != expected:
                raise ValueError(f"concurrent media checksum mismatch: {target.name}")


def prepare_media(dataset, inputs, output, *, ffmpeg="ffmpeg"):
    """Locate cataloged assets by content; remux missing videos from local pinned originals."""
    catalog = json.loads((Path(dataset) / "media.json").read_bytes())
    output = Path(output).resolve()
    inputs = Path(inputs).resolve()
    if not inputs.is_dir():
        raise ValueError("input media directory does not exist")
    assets = {r["sha256"]:r for r in catalog["assets"]}
    videos = {r["raw_sha256"]:r for r in catalog["videos"]}
    unresolved = {}
    for sha, record in assets.items():
        path = output / media_path(record["path"])
        if path.is_file():
            if digest(path) != sha:
                raise ValueError(f"existing media checksum mismatch: {record['path']}")
        else:
            unresolved[sha] = record
    archives, raw = {}, {}
    archives_wanted = {v["archive_member"]["archive"] for v in videos.values()}
    sizes = {a["bytes"] for a in unresolved.values()} | {r["archive_member"]["size"] for r in videos.values()}
    for path in inputs.rglob("*"):
        if not path.is_file():
            continue
        if path.name in archives_wanted:
            archives[path.name] = path
        if path.stat().st_size not in sizes:
            continue
        sha = digest(path)
        if sha in unresolved:
            record = unresolved.pop(sha)
            publish(path, output / record["path"], sha)
        if sha in videos:
            raw[sha] = path
    for sha, video in videos.items():
        silent = video["sha256"]
        if silent not in unresolved:
            continue
        member = video["archive_member"]
        if sha not in raw and member["archive"] not in archives:
            continue
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as scratch:
            source = raw.get(sha)
            if source is None:
                source = Path(scratch) / "upstream.mp4"
                with zipfile.ZipFile(archives[member["archive"]]) as archive:
                    info = archive.getinfo(member["member"])
                    if info.file_size != member["size"] or info.CRC != member["crc32"]:
                        raise ValueError(f"StreamingBench ZIP member differs: {member['member']}")
                    with archive.open(info) as src, source.open("wb") as dst:
                        shutil.copyfileobj(src,dst)
                if digest(source) != sha:
                    raise ValueError("pinned upstream video checksum mismatch")
            remuxed = Path(scratch) / "silent.mp4"
            subprocess.run([ffmpeg,"-n","-hide_banner","-loglevel","error","-i",str(source),
                            "-map","0:v:0","-an","-c:v","copy","-movflags","+faststart",str(remuxed)],check=True)
            publish(remuxed,output / video["path"],silent)
            del unresolved[silent]
    if unresolved:
        names = [r["path"] for r in unresolved.values()]
        raise ValueError(f"{len(names)} cataloged assets still missing, including {', '.join(names[:3])}")
    return {"assets":len(assets),"bytes":sum(r["bytes"] for r in assets.values())}


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--dataset",default="dataset",type=Path)
    command.add_argument("--from-dir",required=True,type=Path)
    command.add_argument("--media-root",required=True,type=Path)
    command.add_argument("--ffmpeg",default="ffmpeg")
    args = command.parse_args()
    print(json.dumps(prepare_media(args.dataset,args.from_dir,args.media_root,ffmpeg=args.ffmpeg)))


if __name__ == "__main__":
    main()
