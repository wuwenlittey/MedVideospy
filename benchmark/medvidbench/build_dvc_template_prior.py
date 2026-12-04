"""Build a video-disjoint DVC layout/template prior and balanced held-out split."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "dvc_template_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "dvc_template_split_seed42.json"
EXISTING_SOURCE_MANIFESTS = (
    "cvs_score_source_seed42.json",
    "skill_score_source_seed42.json",
    "next_action_source_seed42.json",
    "video_summary_template_source_seed42.json",
    "region_caption_template_source_seed42.json",
)
SOURCE_QUOTAS = {"AVOS": 10, "CholecT50": 22, "CoPESD": 5, "EgoSurgery": 9, "NurViD": 82}
TARGET_SOURCE_QUESTIONS = 740


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _video_key(sample: dict) -> str:
    return f"{sample['data_source']}::{sample['metadata']['video_id']}"


def _question(sample: dict) -> str:
    return next(
        str(message.get("value", ""))
        for message in sample.get("conversations", [])
        if message.get("from") in {"human", "user"}
    )


def _unwrap(value: object) -> object:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _segments(sample: dict) -> list[dict]:
    value = _unwrap(sample.get("struc_info") or {})
    if isinstance(value, dict):
        value = value.get("dc_segments") or value.get("segments") or []
    return [segment for segment in value if isinstance(segment, dict)] if isinstance(value, list) else []


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _procedure(sample: dict) -> str:
    source = sample["data_source"]
    if source == "CholecT50":
        return "laparoscopic cholecystectomy"
    if source == "CoPESD":
        return "endoscopic submucosal dissection"
    if source == "EgoSurgery":
        return "open surgery"
    if source == "AVOS":
        return "open surgery"
    value = _unwrap(sample.get("struc_info") or {})
    if isinstance(value, dict) and value.get("procedure"):
        return _norm(value["procedure"])
    match = re.search(r"clip is from the (.+?) procedure", _question(sample), re.I)
    return _norm(match.group(1)) if match else source.lower()


def _label(segment: dict, source: str) -> str:
    for key in ("action", "phase", "phase_name", "label"):
        if segment.get(key):
            return _norm(segment[key])
    caption = str(segment.get("caption", ""))
    prefix = caption.split(":", 1)[0]
    if len(prefix.split()) <= 8 and prefix != caption:
        return _norm(prefix)
    match = re.search(r"during the (.+?) phase", caption, re.I)
    if match:
        return _norm(match.group(1))
    if source == "CoPESD":
        text = caption.lower()
        if "dissect" in text or "knife" in text and "separation" in text:
            return "dissect flap tissue with knife"
        if "retract" in text:
            return "retract flap edge"
        if "lift" in text or "elevat" in text:
            return "lift flap with forceps"
        if "stabili" in text:
            return "stabilize flap with forceps"
        if "position" in text or "reposition" in text:
            return "position flap"
    return ""


def _duration(sample: dict) -> float:
    """Match the effective local timeline used by ImageSequenceReader."""
    metadata = sample.get("metadata") or {}
    fps = float(metadata.get("fps") or 1.0)
    frame_paths = sample.get("video") or []
    if frame_paths:
        try:
            frame_numbers = [int(Path(path).stem) for path in frame_paths]
            gaps = [
                right - left
                for left, right in zip(frame_numbers, frame_numbers[1:])
                if right > left
            ]
            if gaps:
                source_fps = float(median(gaps)) * fps
                inferred_last = (frame_numbers[-1] - frame_numbers[0]) / source_fps
                return max(inferred_last, len(frame_paths) / fps, 1.0)
        except (TypeError, ValueError):
            pass
        return max(len(frame_paths) / fps, 1.0)
    if metadata.get("input_video_start_time") is not None and metadata.get("input_video_end_time") is not None:
        return max(float(metadata["input_video_end_time"]) - float(metadata["input_video_start_time"]), 1.0)
    start = float(metadata.get("input_video_start_frame", metadata.get("start_frame", 0)))
    end = float(metadata.get("input_video_end_frame", metadata.get("end_frame", start)))
    return max((end - start + 1.0) / fps, 1.0)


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


def _leave_one_video_out_coverage(
    intervals_by_video: dict, counts_by_video: dict | None = None
) -> dict:
    video_hits = []
    interval_overlaps = []
    interval_containments = []
    count_hits = []
    for held_video, held_intervals in intervals_by_video.items():
        training_intervals = [
            interval
            for video, intervals in intervals_by_video.items()
            if video != held_video
            for interval in intervals
        ]
        if not training_intervals or not held_intervals:
            continue
        start = _summary([interval[0] for interval in training_intervals])
        end = _summary([interval[1] for interval in training_intervals])
        window_start, window_end = float(start["q25"]), float(end["q75"])
        overlaps = [
            max(window_start, left) <= min(window_end, right)
            for left, right in held_intervals
        ]
        containments = [
            window_start <= left and right <= window_end
            for left, right in held_intervals
        ]
        video_hits.append(any(overlaps))
        interval_overlaps.extend(overlaps)
        interval_containments.extend(containments)
        if counts_by_video:
            training_counts = [
                count
                for video, counts in counts_by_video.items()
                if video != held_video
                for count in counts
            ]
            if training_counts:
                count_summary = _summary(training_counts)
                count_hits.extend(
                    float(count_summary["q25"]) <= count <= float(count_summary["q75"])
                    for count in counts_by_video.get(held_video, [])
                )
    return {
        "evaluated_videos": len(video_hits),
        "video_hit_rate": round(sum(video_hits) / len(video_hits), 6) if video_hits else 0.0,
        "interval_overlap_rate": round(
            sum(interval_overlaps) / len(interval_overlaps), 6
        ) if interval_overlaps else 0.0,
        "interval_containment_rate": round(
            sum(interval_containments) / len(interval_containments), 6
        ) if interval_containments else 0.0,
        "count_range_hit_rate": round(sum(count_hits) / len(count_hits), 6) if count_hits else 0.0,
        "evaluated_clips": len(count_hits),
    }


def _existing_source_keys(metadata: list[dict]) -> set[str]:
    keys = set()
    for name in EXISTING_SOURCE_MANIFESTS:
        indices = json.loads((DEFAULT_OUTPUT_DIR / name).read_text(encoding="utf-8"))
        keys.update(_video_key(metadata[index]) for index in indices)
    return keys


def choose_source_videos(
    by_video: dict[str, list[tuple[int, dict]]], required: set[str], seed: int, trials: int
) -> set[str]:
    groups = defaultdict(list)
    for video, values in sorted(by_video.items()):
        groups[values[0][1]["data_source"]].append(video)
    features_by_video = {}
    all_features = set()
    for video, values in by_video.items():
        features = set()
        for _, sample in values:
            procedure = _procedure(sample)
            features.add((sample["data_source"], "procedure", procedure))
            for segment in _segments(sample):
                label = _label(segment, sample["data_source"])
                if label:
                    features.add((sample["data_source"], procedure, label))
        features_by_video[video] = features
        all_features.update(features)
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        selected = set(required)
        for source, quota in SOURCE_QUOTAS.items():
            current = [video for video in selected if video.startswith(f"{source}::")]
            pool = [video for video in groups[source] if video not in selected]
            selected.update(rng.sample(pool, quota - len(current)))
        question_count = sum(len(by_video[video]) for video in selected)
        # Prefer the exact 740/740 QA split, then broad procedure/label coverage.
        source_features = set().union(*(features_by_video[video] for video in selected))
        test_features = set().union(*(features_by_video[video] for video in set(by_video) - selected))
        missing = len(all_features - (source_features & test_features))
        score = (abs(question_count - TARGET_SOURCE_QUESTIONS), missing, tuple(sorted(selected)))
        if best is None or score < best[0]:
            best = (score, selected)
    if best is None:
        raise RuntimeError("Unable to construct the DVC split.")
    return set(best[1])


def build(
    metadata: list[dict], seed: int = 42, trials: int = 200000,
    fixed_source_indices: list[int] | None = None,
):
    indexed = [
        (index, sample) for index, sample in enumerate(metadata)
        if sample.get("qa_type", "").startswith("dense_captioning")
    ]
    by_video = defaultdict(list)
    for index, sample in indexed:
        by_video[_video_key(sample)].append((index, sample))
    required = set(by_video) & _existing_source_keys(metadata)
    source_videos = (
        {_video_key(metadata[index]) for index in fixed_source_indices}
        if fixed_source_indices is not None
        else choose_source_videos(by_video, required, seed, trials)
    )
    test_videos = set(by_video) - source_videos
    source_indices = sorted(index for video in source_videos for index, _ in by_video[video])
    test_indices = sorted(index for video in test_videos for index, _ in by_video[video])

    layouts = defaultdict(lambda: {
        "videos": set(), "questions": 0, "event_count": [], "starts": [], "ends": [],
        "durations": [], "intervals_by_video": defaultdict(list),
        "counts_by_video": defaultdict(list),
        "labels": defaultdict(lambda: {
            "videos": set(), "starts": [], "ends": [], "durations": [],
            "intervals_by_video": defaultdict(list),
        }),
        "transitions": Counter(),
    })
    for video in source_videos:
        for _, sample in by_video[video]:
            source, procedure = sample["data_source"], _procedure(sample)
            value = layouts[(source, procedure)]
            value["videos"].add(video)
            value["questions"] += 1
            segments = _segments(sample)
            value["event_count"].append(float(len(segments)))
            value["counts_by_video"][video].append(float(len(segments)))
            duration = _duration(sample)
            sequence = []
            for segment in segments:
                try:
                    start, end = float(segment["start"]), float(segment["end"])
                except (KeyError, TypeError, ValueError):
                    continue
                start_n, end_n = max(0.0, start / duration), min(1.0, end / duration)
                value["starts"].append(start_n)
                value["ends"].append(end_n)
                value["durations"].append(max(0.0, end_n - start_n))
                value["intervals_by_video"][video].append((start_n, end_n))
                label = _label(segment, source)
                if label:
                    sequence.append(label)
                    item = value["labels"][label]
                    item["videos"].add(video)
                    item["starts"].append(start_n)
                    item["ends"].append(end_n)
                    item["durations"].append(max(0.0, end_n - start_n))
                    item["intervals_by_video"][video].append((start_n, end_n))
            value["transitions"].update(zip(sequence, sequence[1:]))

    procedures = {}
    for (source, procedure), value in sorted(layouts.items()):
        labels = {
            label: {
                "support_videos": len(item["videos"]),
                "start": _summary(item["starts"]),
                "end": _summary(item["ends"]),
                "duration": _summary(item["durations"]),
                "leave_one_video_out": _leave_one_video_out_coverage(
                    item["intervals_by_video"]
                ),
            }
            for label, item in sorted(value["labels"].items())
        }
        transitions = [
            {"from": left, "to": right, "count": count}
            for (left, right), count in value["transitions"].most_common(12)
        ]
        procedures[f"{source}::{procedure}"] = {
            "source": source,
            "procedure": procedure,
            "support_videos": len(value["videos"]),
            "support_questions": value["questions"],
            "event_count": _summary(value["event_count"]),
            "event_start": _summary(value["starts"]),
            "event_end": _summary(value["ends"]),
            "event_duration": _summary(value["durations"]),
            "leave_one_video_out": _leave_one_video_out_coverage(
                value["intervals_by_video"], value["counts_by_video"]
            ),
            "labels": labels,
            "common_transitions": transitions,
            "caption_rule": (
                "For every visually verified event, name the requested action/phase, visible "
                "instrument or actor, target anatomy/object, and immediate result. Do not copy "
                "a source caption or infer an unobserved standard step."
            ),
        }

    source_path = DEFAULT_OUTPUT_DIR / "dvc_template_source_seed42.json"
    test_path = DEFAULT_OUTPUT_DIR / "dvc_template_test_seed42.json"
    protocol = {
        "name": "dvc_template_prior_seed42",
        "source_manifest": str(source_path.relative_to(ROOT)),
        "test_manifest": str(test_path.relative_to(ROOT)),
        "source_questions": len(source_indices),
        "test_questions": len(test_indices),
        "source_videos": len(source_videos),
        "test_videos": len(test_videos),
        "video_overlap": 0,
        "reused_existing_source_videos": len(required),
        "policy": "Source-only aggregate event layouts, transitions, and caption slots; held-out answers are never read at inference.",
    }
    prior = {"version": 2, "protocol": protocol, "dvc_templates": {"procedures": procedures}}
    audit = {
        "version": 2,
        "protocol": protocol,
        "total_questions": len(indexed),
        "total_videos": len(by_video),
        "source_question_fraction": len(source_indices) / len(indexed),
        "source_video_fraction": len(source_videos) / len(by_video),
        "source_video_keys": sorted(source_videos),
        "test_video_keys": sorted(test_videos),
        "source_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in source_indices).items())),
        "test_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in test_indices).items())),
        "source_video_sources": dict(sorted(Counter(video.split("::", 1)[0] for video in source_videos).items())),
        "test_video_sources": dict(sorted(Counter(video.split("::", 1)[0] for video in test_videos).items())),
    }
    return source_indices, test_indices, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=200000)
    parser.add_argument("--source-manifest", type=Path, default=None)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    fixed_source_indices = (
        json.loads(args.source_manifest.read_text(encoding="utf-8"))
        if args.source_manifest else None
    )
    source, test, prior, audit = build(
        metadata, args.seed, args.trials, fixed_source_indices
    )
    _write(args.output_dir / "dvc_template_source_seed42.json", source)
    _write(args.output_dir / "dvc_template_test_seed42.json", test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_questions": len(source), "test_questions": len(test),
        "source_videos": prior["protocol"]["source_videos"],
        "test_videos": prior["protocol"]["test_videos"],
        "reused_existing_source_videos": prior["protocol"]["reused_existing_source_videos"],
        "source_video_fraction": audit["source_video_fraction"],
        "source_question_fraction": audit["source_question_fraction"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
