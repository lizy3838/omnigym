"""The release represents 200 tasks, each matched at three severities."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "dataset"


def test_matched_public_benchmark():
    rows = json.loads((ROOT / "index.json").read_text())["cases"]
    assert len(rows) == len({r["case_id"] for r in rows}) == 600
    counts = Counter((r["category"], r["severity"]) for r in rows)
    expected = {"turn_taking_ambiguity": 29, "intent_evolution": 26, "referential_inconsistency": 27,
                "side_talk_recovery": 15, "audio_degradation": 29, "visual_degradation": 28,
                "temporal_degradation": 29, "mixed": 17}
    assert counts == {(group, tier): n for group, n in expected.items() for tier in ("light", "medium", "heavy")}
    parents = defaultdict(list)
    for row in rows:
        path = ROOT / row["path"]
        assert path.is_file() and path.name == "source.yaml"
        scoring = json.loads(path.with_name("oracle.json").read_text())
        parents[row["parent_id"]].append((row["severity"], row["source_id"], scoring["final_intent"]))
    assert len(parents) == 200
    assert len({r["source_id"] for r in rows}) == 30
    for triplet in parents.values():
        assert {item[0] for item in triplet} == {"light", "medium", "heavy"}
        assert len({item[1:] for item in triplet}) == 1
