"""Compile each synthetic example case once per test run."""
from functools import cache
from pathlib import Path
import runpy
import shutil

import pytest

from omnigym.compiler import compile_case


@pytest.fixture(scope="session")
def compiled_example(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires FFmpeg and FFprobe")
    examples = Path(__file__).resolve().parents[1] / "examples"
    prepare = runpy.run_path(str(examples / "prepare_media.py"))["prepare"]

    @cache
    def build(name):
        root = tmp_path_factory.mktemp(name)
        media, artifact = root / "media", root / "compiled"
        source = examples / name
        prepare(media, example=name, tones=True)
        return source, media, artifact, compile_case(source, media, artifact)

    return build
