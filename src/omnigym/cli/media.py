"""Verify a mounted media bundle against the public dataset catalog."""
import hashlib
import json
from pathlib import Path


def verify_media(dataset, media_root):
    records = json.loads((Path(dataset) / "media.json").read_text(encoding="utf-8"))["assets"]
    root = Path(media_root)
    issues = []
    count = 0
    size = 0
    for item in records:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid catalog path: {relative}")
        path = root / relative
        if not path.is_file():
            issues.append(f"missing {relative}")
            continue
        if path.stat().st_size != item["bytes"]:
            issues.append(f"size mismatch {relative}")
            continue
        with path.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != item["sha256"]:
                issues.append(f"checksum mismatch {relative}")
                continue
        count += 1
        size += item["bytes"]
    if issues:
        raise ValueError(f"{len(issues)} media files need attention: " + ", ".join(issues[:8]))
    return {"verified_assets": count, "bytes": size}
