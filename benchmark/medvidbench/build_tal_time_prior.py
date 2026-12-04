"""Build a procedure-aware TAL prior from video-disjoint TAL and DVC sources."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from benchmark.medvidbench.build_dvc_template_prior import (
    _duration,
    _label as dvc_label,
    _procedure,
    _segments,
    _video_key,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "tal_time_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "tal_time_split_seed42.json"
SOURCE_MANIFESTS = (
    "cvs_score_source_seed42.json",
    "skill_score_source_seed42.json",
    "next_action_source_seed42.json",
    "video_summary_template_source_seed42.json",
    "region_caption_template_source_seed42.json",
    "dvc_template_source_seed42.json",
)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _unwrap(value: object) -> object:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _tal_info(sample: dict) -> dict:
    value = _unwrap(sample.get("struc_info") or {})
    return value if isinstance(value, dict) else {}


def _tal_label(sample: dict) -> str:
    info = _tal_info(sample)
    return _norm(info.get("action", info.get("phase", "")))


def _procedure_key(sample: dict) -> str:
    info = _tal_info(sample)
    if sample.get("data_source") == "NurViD" and info.get("procedure"):
        return _norm(info["procedure"])
    return _procedure(sample)


def _summary(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        "n": len(ordered),
        "median": round(float(median(ordered)), 6),
        "q25": round(float(ordered[(len(ordered) - 1) // 4]), 6),
        "q75": round(float(ordered[(3 * (len(ordered) - 1)) // 4]), 6),
    }


def _new_value() -> dict:
    return {
        "videos": set(), "tal_videos": set(), "dvc_videos": set(), "seen": set(),
        "starts": [], "ends": [], "durations": [], "occurrence_counts": [],
        "density": Counter(), "intervals_by_video": defaultdict(list),
    }


def _leave_one_video_out_coverage(intervals_by_video: dict) -> dict:
    """Measure how well source-only temporal windows transfer to unseen videos."""
    video_hits = []
    interval_overlaps = []
    interval_containments = []
    for held_video, held_intervals in intervals_by_video.items():
        training = [
            interval
            for video, intervals in intervals_by_video.items()
            if video != held_video
            for interval in intervals
        ]
        if not training or not held_intervals:
            continue
        start = _summary([interval[0] for interval in training])
        end = _summary([interval[1] for interval in training])
        window_start = float(start["q25"])
        window_end = float(end["q75"])
        overlaps = [
            max(window_start, interval_start) <= min(window_end, interval_end)
            for interval_start, interval_end in held_intervals
        ]
        containments = [
            window_start <= interval_start and interval_end <= window_end
            for interval_start, interval_end in held_intervals
        ]
        video_hits.append(any(overlaps))
        interval_overlaps.extend(overlaps)
        interval_containments.extend(containments)
    return {
        "evaluated_videos": len(video_hits),
        "video_hit_rate": round(sum(video_hits) / len(video_hits), 6) if video_hits else 0.0,
        "interval_overlap_rate": (
            round(sum(interval_overlaps) / len(interval_overlaps), 6)
            if interval_overlaps else 0.0
        ),
        "interval_containment_rate": (
            round(sum(interval_containments) / len(interval_containments), 6)
            if interval_containments else 0.0
        ),
    }


def _add_intervals(
    store: dict, sample: dict, label: str, spans: list[dict], evidence: str
) -> None:
    normalized = _norm(label)
    if not normalized:
        return
    key = f"{sample['data_source']}::{_procedure_key(sample)}::{normalized}"
    value = store[key]
    video = _video_key(sample)
    duration = _duration(sample)
    unique_for_clip = set()
    for span in spans:
        try:
            start, end = float(span["start"]), float(span["end"])
        except (KeyError, TypeError, ValueError):
            continue
        signature = (video, round(start, 3), round(end, 3))
        if signature in value["seen"]:
            continue
        value["seen"].add(signature)
        unique_for_clip.add(signature)
        start_n = max(0.0, min(1.0, start / duration))
        end_n = max(start_n, min(1.0, end / duration))
        value["starts"].append(start_n)
        value["ends"].append(end_n)
        value["durations"].append(end_n - start_n)
        value["intervals_by_video"][video].append((start_n, end_n))
        center = (start_n + end_n) / 2.0
        value["density"][min(9, int(center * 10))] += 1
    if unique_for_clip:
        value["videos"].add(video)
        value[f"{evidence}_videos"].add(video)
        value["occurrence_counts"].append(float(len(unique_for_clip)))


def _source_video_keys(metadata: list[dict]) -> set[str]:
    result = set()
    for name in SOURCE_MANIFESTS:
        indices = json.loads((DEFAULT_OUTPUT_DIR / name).read_text(encoding="utf-8"))
        result.update(_video_key(metadata[index]) for index in indices)
    return result


def build(metadata: list[dict]):
    source_video_keys = _source_video_keys(metadata)
    tal_source, tal_test = [], []
    store = defaultdict(_new_value)
    for index, sample in enumerate(metadata):
        if sample.get("qa_type") != "tal":
            continue
        if _video_key(sample) in source_video_keys:
            tal_source.append(index)
            info = _tal_info(sample)
            _add_intervals(
                store, sample, _tal_label(sample), info.get("spans") or [], "tal"
            )
        else:
            tal_test.append(index)

    dvc_source = json.loads(
        (DEFAULT_OUTPUT_DIR / "dvc_template_source_seed42.json").read_text(encoding="utf-8")
    )
    for index in dvc_source:
        sample = metadata[index]
        grouped = defaultdict(list)
        for segment in _segments(sample):
            label = dvc_label(segment, sample["data_source"])
            if label:
                grouped[label].append(segment)
        for label, spans in grouped.items():
            _add_intervals(store, sample, label, spans, "dvc")

    actions = {}
    for key, value in sorted(store.items()):
        interval_count = len(value["starts"])
        density = {
            str(index): round(value["density"].get(index, 0) / interval_count, 6)
            for index in range(10)
        } if interval_count else {}
        actions[key] = {
            "support_videos": len(value["videos"]),
            "tal_support_videos": len(value["tal_videos"]),
            "dvc_support_videos": len(value["dvc_videos"]),
            "interval_count": interval_count,
            "occurrence_count": _summary(value["occurrence_counts"]),
            "start": _summary(value["starts"]),
            "end": _summary(value["ends"]),
            "duration": _summary(value["durations"]),
            "center_density_deciles": density,
            "leave_one_video_out": _leave_one_video_out_coverage(
                value["intervals_by_video"]
            ),
        }

    source_keys = {_video_key(metadata[index]) for index in tal_source}
    test_keys = {_video_key(metadata[index]) for index in tal_test}
    source_path = DEFAULT_OUTPUT_DIR / "tal_time_source_seed42.json"
    test_path = DEFAULT_OUTPUT_DIR / "tal_time_test_seed42.json"
    protocol = {
        "name": "tal_time_prior_seed42",
        "source_manifest": str(source_path.relative_to(ROOT)),
        "test_manifest": str(test_path.relative_to(ROOT)),
        "source_tal_questions": len(tal_source),
        "source_dvc_questions": len(dvc_source),
        "test_questions": len(tal_test),
        "source_tal_videos": len(source_keys),
        "test_videos": len(test_keys),
        "global_source_videos": len(source_video_keys),
        "video_overlap": len(source_video_keys & test_keys),
        "policy": (
            "Procedure-aware, deduplicated TAL+DVC source intervals only; held-out answers "
            "are never read at inference."
        ),
    }
    prior = {"version": 1, "protocol": protocol, "tal_time_prior": {"actions": actions}}
    audit = {
        "version": 1,
        "protocol": protocol,
        "total_tal_questions": len(tal_source) + len(tal_test),
        "source_question_fraction": len(tal_source) / (len(tal_source) + len(tal_test)),
        "source_video_keys": sorted(source_keys),
        "test_video_keys": sorted(test_keys),
        "source_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in tal_source).items())),
        "test_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in tal_test).items())),
    }
    if protocol["video_overlap"]:
        raise ValueError("TAL held-out videos overlap the global source-video union.")
    return tal_source, tal_test, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, prior, audit = build(metadata)
    _write(args.output_dir / "tal_time_source_seed42.json", source)
    _write(args.output_dir / "tal_time_test_seed42.json", test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_tal_questions": len(source), "source_dvc_questions": prior["protocol"]["source_dvc_questions"],
        "test_questions": len(test), "source_tal_videos": prior["protocol"]["source_tal_videos"],
        "test_videos": prior["protocol"]["test_videos"], "global_source_videos": prior["protocol"]["global_source_videos"],
        "video_overlap": prior["protocol"]["video_overlap"], "actions": len(prior["tal_time_prior"]["actions"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
