"""Instance-local 1 fps selection from unchanged, fully validated input frames."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path


from .scheduler import TemporalEngine
from .io import write
VERSION = "gemini-frame-selection-v1"

def select_frame_positions(frames):
    """Keep the first frame, then original frames at least 1000 source ms apart."""
    selected = []
    last_selected = None
    previous = None
    indices = set()
    for position, frame in enumerate(frames):
        source_ms = frame["source_ms"]
        if (isinstance(source_ms, bool) or not isinstance(source_ms, (int, float))
                or not math.isfinite(source_ms) or source_ms < 0
                or (previous is not None and source_ms <= previous)
                or frame["index"] in indices):
            raise ValueError("Original frame source times and indices must be unique and ordered")
        indices.add(frame["index"])
        previous = source_ms
        if last_selected is None or source_ms >= last_selected + 1000:
            selected.append(position)
            last_selected = source_ms
    if not selected:
        raise ValueError("Original frame sequence must not be empty")
    return selected


def reference(path):
    data = Path(path).read_bytes()
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data)}


class GeminiEngine(TemporalEngine):
    def __init__(self, ws, manifest, artifact, output, **kwargs):
        # Validate the complete original PTS/compiled contract before selecting.
        super().__init__(ws, manifest, artifact, output, **kwargs)
        original = self.plan["frames"]
        positions = select_frame_positions(original)
        chosen = set(positions)
        selected = [original[position] for position in positions]
        original_interval = self.continuous["sample_interval_ms"]
        effective_interval = max(original_interval, 1000)
        self.effective_frame_selection = {
            "schema_version": VERSION,
            "selection_rule": "Keep first original frame, then each first source_ms >= last selected source_ms + 1000; retain all frames when already slower.",
            "source_compiled_manifest": reference(Path(artifact) / "manifest.json"),
            "source_continuous_contract": reference(Path(artifact) / "continuous.json"),
            "source_frame_pts": reference(Path(artifact) / "frame-pts.json"),
            "source_frame_count": len(original), "effective_frame_count": len(selected),
            "source_sample_interval_ms": original_interval,
            "effective_sample_interval_ms": effective_interval,
            "source_nominal_fps": 1000 / original_interval,
            "effective_nominal_fps": 1000 / effective_interval,
            "source_plan_frame_indices": [row["index"] for row in original],
            "selected_source_plan_positions": positions,
            "selected_source_plan_frame_indices": [row["index"] for row in selected],
            "omitted_source_plan_frame_indices": [row["index"] for position, row in enumerate(original)
                                                   if position not in chosen],
            "selected_frames": [{"effective_position": ordinal, "source_plan_position": position,
                                 "source_plan_frame_index": original[position]["index"],
                                 "frame": deepcopy(original[position])}
                                for ordinal, position in enumerate(positions)],
            "audio_qa_seed_temporal_delays_and_dynamic_interaction_unchanged": True,
            "original_compiled_artifacts_modified": False,
            "original_full_frame_pts_validation_passed": True,
            "rate_semantics": "1 fps source sampling subset; original Temporal delay, jitter, and order adjustment remain unchanged. Wire send gaps are not rewritten or claimed to be exactly 1000 ms.",
        }
        self.plan["frames"] = selected
        self.temporal_schedule["video"] = deepcopy(selected)
        self.temporal_schedule["gemini_frame_selection_file"] = str(self.output / "effective-frame-selection.json")
        self.continuous["sample_interval_ms"] = effective_interval
        self.frames = {row["index"]: self.frames[row["index"]] for row in selected}
        self.frame_selection_by_index = {row["source_plan_frame_index"]: row
                                         for row in self.effective_frame_selection["selected_frames"]}
        write(self.output / "effective-frame-selection.json", self.effective_frame_selection)
        self.record("gemini.effective_frame_selection", source_frame_count=len(original),
                    effective_frame_count=len(selected),
                    selected_source_plan_frame_indices=[row["index"] for row in selected],
                    mapping_file=str(self.output / "effective-frame-selection.json"))

    def actual_video_sends(self):
        rows = []
        for observation in self.temporal_send_observations:
            if observation["stream"] != "video":
                continue
            mapping = self.frame_selection_by_index[observation["sequence"]]
            rows.append({**deepcopy(observation),
                         "source_plan_frame_index": mapping["source_plan_frame_index"],
                         "source_plan_position": mapping["source_plan_position"],
                         "effective_position": mapping["effective_position"]})
        return rows
