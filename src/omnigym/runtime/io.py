"""Run-local JSON evidence."""
import json
from pathlib import Path

def write(path, data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
