"""Load a case definition and validate its media, timing and evaluator references."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

FAMILIES = {
    "audio_degradation", "visual_degradation", "temporal_degradation",
    "turn_taking_ambiguity", "referential_inconsistency", "side_talk_recovery",
    "intent_evolution", "mixed",
}
LEVELS = {"light", "medium", "heavy"}
IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
HASH = re.compile(r"[a-f0-9]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def media_path(value):
    require(isinstance(value, str) and bool(value) and "\\" not in value
            and not Path(value).is_absolute() and ".." not in Path(value).parts
            and str(Path(value)) == value and value != ".", f"invalid relative media path {value!r}")
    return value


def number(value, name, *, positive=False):
    minimum = 0
    require(type(value) in (float, int) and math.isfinite(value)
            and (value > minimum if positive else value >= minimum), f"invalid {name}")


def unique_strings(items, name):
    require(isinstance(items, list) and all(isinstance(i, str) for i in items)
            and len(items) == len(set(items)), f"invalid or duplicate {name}")
    return set(items)


def load_case(path):
    """Read source.yaml and its two evaluator-only sibling contracts."""
    path = Path(path)
    if path.is_dir():
        path = path / "source.yaml"
    data = yaml.safe_load(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"case must be a mapping: {path}")
    for key, name in (("oracle", "oracle.json"), ("metric_contract", "metric-contract.json")):
        data[key] = json.loads((path.parent / name).read_bytes())
    metric = data["metric_contract"]
    stages = {s["id"]: s for s in data["oracle"]["stages"]}
    try:
        metric["stages"] = [stages[sid] for sid in metric["stage_ids"]]
    except KeyError as exc:
        raise ValueError(f"unresolved metric stage reference: {exc}") from exc
    validate_case(data)
    return data


def validate_case(case):
    """Raise ValueError for invalid case semantics. Media verification occurs at compile."""
    try:
        _validate(case)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"incomplete or invalid case definition: {exc}") from exc


def _validate(case):
    t = case["timeline"]
    require(case["schema_version"] == 1 and t["version"] == 3, "unsupported schema")
    require(IDENTIFIER.fullmatch(case["id"]) and t["id"] == case["id"], "invalid case ID")
    require(case["family"] in FAMILIES and case["severity"] in LEVELS, "unknown family or severity")
    number(t["duration_ms"], "duration_ms", positive=True)
    require(t["session"]["turn_detection"] == "server_vad" and not t.get("instructions"),
            "continuous protocol requires server VAD and an empty client prompt")
    video = t["video"]
    source = media_path(video["source"])
    number(video["fps"], "video fps", positive=True)
    require(type(video["width"]) is int and video["width"] > 0, "invalid video width")
    require(not video.get("effects") and not video.get("hold_last_frame") and not video.get("start_trigger")
            and video["input_duration_ms"] == t["duration_ms"], "unsupported video input policy")
    require(not t["audio"].get("tracks"), "use preprocessed PCM16 stems for benchmark audio")
    require(set(t["transport"]["audio"]) == {"chunk_ms"} and t["transport"].get("video") == {},
            "separate temporal sidecar required for transport perturbations")
    chunk = t["transport"]["audio"]["chunk_ms"]
    require(type(chunk) is int and 10 <= chunk <= 1000, "invalid audio chunk size")
    speech = t["audio"]["speech"]
    ids = unique_strings([s["id"] for s in speech], "speech IDs")
    require(bool(ids) and all(IDENTIFIER.fullmatch(i) for i in ids), "invalid speech ID")
    inputs = {source}
    parents = {}
    expected = set()
    for u in speech:
        require(set(u) <= {"id", "audio_path", "at_ms", "trigger", "after", "expects_response",
                           "role", "commit", "cancel_policy", "clear_playback"},
                "unsupported speech fields; bind a prepared waveform for each stage")
        inputs.add(media_path(u["audio_path"]))
        require(u["role"] in {"user", "competitor"} and type(u["expects_response"]) is bool,
                "unknown speech role or response expectation")
        require(not u["commit"] and u["cancel_policy"] == "none" and not u["clear_playback"],
                "continuous server-VAD speech cannot force a commit or cancellation")
        if u["expects_response"]:
            expected.add(u["id"])
        timing = [k for k in ("at_ms", "after", "trigger") if u.get(k) is not None]
        require(len(timing) == 1, "speech needs exactly one timing anchor")
        if timing == ["at_ms"]:
            number(u["at_ms"], "speech at_ms")
            require(u["at_ms"] < t["duration_ms"], "speech starts outside episode")
            continue
        anchor = u[timing[0]]
        is_trigger = timing == ["trigger"]
        parent = anchor["after_speech_id" if is_trigger else "speech_id"]
        require(parent in ids, "unknown speech dependency")
        parents[u["id"]] = parent
        number(anchor.get("delay_ms", 0), "anchor delay")
        if is_trigger:
            require(anchor["event"] in {"response.playback_finished", "response.playback_started", "response.done",
                                        "response.first_audio"}, "unknown response event")
            require(not anchor.get("require_completed") or anchor["event"] in {"response.playback_finished","response.done"},
                    "completion required on an incompatible trigger")
    for child in parents:
        visited = set()
        while child in parents:
            require(child not in visited, "cycle in speech dependencies")
            visited.add(child)
            child = parents[child]
    hashes = case.get("media_sha256", {})
    require(set(hashes) <= inputs and all(HASH.fullmatch(h) for h in hashes.values()), "invalid media hash binding")
    if case.get("reference"):
        require(set(hashes) == inputs, "reference case requires hashes for every input")
    config = case["continuous"]
    require(config["source_clock_rate"] == 1 and config["mode"] == "continuous_source_1x"
            and config["completion_policy"] == "all_required_input_and_playback_then_tail"
            and config["source_end_ms"] - config["source_start_ms"] == t["duration_ms"], "invalid source clock")
    number(config["tail_ms"], "tail duration")
    number(config["original_source_start_ms"], "source origin")
    require(unique_strings(config["required_speech_ids"], "required speech") == ids, "missing required input")
    interrupted = unique_strings(config.get("interrupted_response_speech_ids", []), "interrupted stages")
    require(interrupted <= expected and unique_strings(config["required_response_speech_ids"], "required responses")
            == expected - interrupted, "inconsistent completion requirements")
    for stage in interrupted:
        require(any(u["expects_response"] and u.get("trigger", {}).get("after_speech_id") == stage
                    and u["trigger"]["event"] == "response.playback_started" for u in speech),
                "interruption must bind to playback start")
    members = set()
    decisions = t.get("decisions", [])
    unique_strings([d["decision_id"] for d in decisions], "decision IDs")
    for d in decisions:
        require(d["selector_version"] == "omnigym-decision-v2"
                and d["priority"] == "list_order" and d["multi_match_policy"] == "first_match_wins",
                "unsupported route selection policy")
        names = unique_strings([b["branch_id"] for b in d["branches"]], "branches")
        require(d["anchor_speech_id"] in expected and d["default_branch_id"] in names
                and d["fallback_branch_id"] in names, "invalid decision anchor or branch")
        for b in d["branches"]:
            nodes = unique_strings(b["utterance_ids"], "branch speech IDs")
            require(nodes <= ids and not members & nodes, "conflicting branch membership")
            members |= nodes
        unique_strings([r["id"] for r in d["rules"]], "rule IDs")
        for rule in d["rules"]:
            require(rule["operator"] in {"boolean_equals", "word_contains_any", "phrase_contains_any"},
                    "unknown route rule operator")
            require(rule["branch_id"] in names, "route references an unknown branch")
        number(d["observation"]["timeout_ms"], "decision timeout", positive=True)
    temporal = case["temporal"]
    require(temporal["mode"] in {"identity", "fixed_multimodal_delay", "application_bidirectional_delay",
            "frame_arrival_jitter", "audio_leads_video", "video_leads_audio"}, "unrecognized temporal mode")
    require(temporal["protocol_bootstrap"] == "first_silent_audio_packet_unperturbed", "invalid protocol bootstrap")
    require(type(temporal["seed"]) is int and 0 <= temporal["seed"] < 2**32, "invalid temporal seed")
    for name in ("video_delay_ms","video_jitter_ms","audio_delay_ms","inbound_delay_ms"):
        number(temporal[name], name)
        require(temporal[name] <= 10000 and (temporal["mode"] != "identity" or temporal[name] == 0),
                "temporal delay disagrees with intervention")
    for name in ("per_response_playback_budget_ms","total_playback_budget_ms","response_playback_completion_timeout_ms",
                 "trigger_realization_timeout_ms","post_required_input_drain_timeout_ms","max_duration_s"):
        number(case["execution"][name], name, positive=True)
    if case.get("visual"):
        spec = case["visual"]
        require(spec["kind"] in {"local_blur", "pixelate"} and spec["end_pts"] > spec["start_pts"],
                "invalid native visual effect or PTS interval")
        for name in ("x", "y", "width", "height"):
            require(type(spec["roi"][name]) is int and spec["roi"][name] >= (1 if name in ("width","height") else 0),
                    "invalid native ROI")
        strength = spec["blur_radius" if spec["kind"] == "local_blur" else "pixel_size"]
        require(type(strength) is int and strength > 0, "invalid native visual effect strength")
    require(unique_strings([u["utterance_id"] for u in case["interaction"]["utterances"]], "speaker bindings") == ids,
            "incomplete speaker bindings")
    oracle, metric = case["oracle"], case["metric_contract"]
    require(oracle["condition_id"] == metric["condition_id"] == case["id"], "evaluator binding mismatch")
    stages = unique_strings([s["id"] for s in oracle["stages"]], "oracle stages")
    require({s["utterance_id"] for s in oracle["stages"]} <= ids, "unbound oracle stage")
    require(set(oracle["final_intent_stage_ids"]) <= stages and bool(oracle["final_intent_stage_ids"]),
            "unbound final intent")
    require(oracle["stages"] == metric["stages"] and oracle["final_intent_stage_ids"] == metric["final_intent_stage_ids"]
            and set(oracle["interaction_checks"]) == set(metric["interaction_check_ids"]), "inconsistent metric contract")
    evidence = unique_strings([e["id"] for e in oracle.get("evidence", [])], "evidence IDs")
    for s in oracle["stages"]:
        require(set(s.get("evidence_refs", [])) <= evidence and set(s["criterion"].get("evidence_refs", [])) <= evidence,
                "unbound stage evidence")


def validate_dataset(dataset_root):
    """Validate the 600-condition benchmark dataset without accessing external media."""
    root = Path(dataset_root)
    index = json.loads((root / "index.json").read_bytes())
    media = json.loads((root / "media.json").read_bytes())
    catalog = {a["path"]: a["sha256"] for a in media["assets"]}
    unique_strings([r["case_id"] for r in index["cases"]], "index IDs")
    levels = defaultdict(set)
    parent_source = {}
    parent_intent = {}
    families = Counter()
    tiers = Counter()
    grouped = defaultdict(Counter)
    for row in index["cases"]:
        path = media_path(row["path"])
        require(path == f"cases/{row['case_id']}/source.yaml", "unexpected case location")
        case = load_case(root / path)
        for name, field in (("case_id", "id"), ("category", "family"), ("parent_id", "parent_id"),
                            ("severity", "severity"), ("source_id", "source_id")):
            require(row[name] == case[field], f"index disagrees on {name}")
        require(case["source_id"] == parent_source.setdefault(case["parent_id"], case["source_id"]),
                "source changes within severity triplet")
        intent = case["oracle"]["final_intent"]
        require(intent == parent_intent.setdefault(case["parent_id"], intent), "final intent changes within triplet")
        levels[case["parent_id"]].add(case["severity"])
        families[case["family"]] += 1
        tiers[case["severity"]] += 1
        grouped[case["family"]][case["severity"]] += 1
        require(all(catalog.get(k) == v for k,v in case["media_sha256"].items()), "media inventory disagrees")
        require(all(catalog.get(e["path"]) == e["sha256"] for e in case["oracle"]["evidence"]),
                "evaluator evidence missing from media inventory")
        audio = {u["id"]:u["audio_path"] for u in case["timeline"]["audio"]["speech"]}
        require(media["case_audio"][case["id"]]["utterances"] == audio, "utterance map disagrees")
    require(len(index["cases"]) == 600 and len(levels) == 200 and set(families) == FAMILIES
            and all(ls == LEVELS for ls in levels.values()), "incomplete release triplets")
    sources = {v["source_id"] for v in media["videos"]}
    require(len(sources) == 30 and set(parent_source.values()) == sources, "incomplete source video map")
    return {"cases": len(index["cases"]), "parents": len(levels), "videos": len(sources), "families": dict(families),
            "severity_counts": dict(tiers), "family_by_severity": {k:dict(v) for k,v in grouped.items()}}
