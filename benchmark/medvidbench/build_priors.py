"""Build leakage-free MedVidBench priors from a frozen video-disjoint source split."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_SOURCE = ROOT / "experiments/data_splits/main/medvidbench/prior20_source_seed42.json"
DEFAULT_TEST = ROOT / "experiments/data_splits/main/medvidbench/prior20_test_seed42.json"
DEFAULT_OUTPUT = Path(__file__).with_name("assets") / "prior20_seed42.json"
DEFAULT_FRAME_ROOT = Path("data/MedVidBench/MedVidU_ECCV2026_TrainVal/valdata")


def _manifest(path: Path) -> list[int]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value.get("sample_indices", value.get("indices"))
    if not isinstance(value, list):
        raise ValueError(f"Invalid sample manifest: {path}")
    return list(value)


def _video_key(sample: dict) -> str:
    source = sample.get("data_source", sample.get("dataset_name", ""))
    video_id = (sample.get("metadata") or {}).get("video_id", "")
    return f"{source}::{video_id}"


def _duration(sample: dict) -> float:
    metadata = sample.get("metadata") or {}
    fps = float(metadata.get("fps") or 1.0)
    paths = sample.get("video") or []
    if metadata.get("input_video_start_time") is not None and metadata.get("input_video_end_time") is not None:
        return max(float(metadata["input_video_end_time"]) - float(metadata["input_video_start_time"]), 1.0)
    for start_key, end_key in (("input_video_start_frame", "input_video_end_frame"), ("start_frame", "end_frame")):
        if metadata.get(start_key) is not None and metadata.get(end_key) is not None:
            return max((float(metadata[end_key]) - float(metadata[start_key]) + 1) / fps, 1.0)
    for key in ("duration", "video_duration"):
        if metadata.get(key):
            return float(metadata[key])
    return max(len(paths) / fps, 1.0)


def _unwrap_info(value: object) -> object:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _image_size(sample: dict) -> tuple[int, int] | None:
    paths = sample.get("video") or []
    if not paths:
        return None
    path = DEFAULT_FRAME_ROOT / str(paths[0]).removeprefix("/root/data/")
    if not path.is_file():
        return None
    with Image.open(path) as image:
        return image.size


def _norm_label(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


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


def _count_summary(counter: Counter) -> dict:
    total = sum(counter.values())
    return {
        "n": total,
        "distribution": {
            key: round(count / total, 6)
            for key, count in counter.most_common()
        } if total else {},
    }


def build(
    metadata: list[dict],
    source_indices: list[int],
    test_indices: list[int],
    source_manifest: Path = DEFAULT_SOURCE,
    test_manifest: Path = DEFAULT_TEST,
) -> dict:
    source = [metadata[index] for index in source_indices]
    source_keys = {_video_key(sample) for sample in source}
    test_keys = {_video_key(metadata[index]) for index in test_indices}
    if source_keys & test_keys:
        raise ValueError("Source and test splits overlap at video level.")

    tal = defaultdict(lambda: {"start": [], "end": [], "duration": [], "videos": set()})
    next_action = defaultdict(Counter)
    next_action_videos = defaultdict(set)
    dvc_counts = defaultdict(list)
    dvc_videos = defaultdict(set)
    dvc_centers = defaultdict(list)
    stg = defaultdict(lambda: {"cx": [], "cy": [], "w": [], "h": [], "videos": set()})
    region_objects = defaultdict(Counter)
    region_phases = defaultdict(Counter)
    cvs = defaultdict(lambda: defaultdict(Counter))

    for sample in source:
        qa_type = sample.get("qa_type", "")
        source_name = sample.get("data_source", sample.get("dataset_name", "unknown"))
        video_key = _video_key(sample)
        info = _unwrap_info(sample.get("struc_info") or {})
        duration = _duration(sample)

        if qa_type == "tal" and isinstance(info, dict):
            label = info.get("action", info.get("phase"))
            for span in info.get("spans") or []:
                if label is None or not isinstance(span, dict):
                    continue
                start, end = float(span["start"]), float(span["end"])
                key = f"{source_name}::{_norm_label(label)}"
                tal[key]["start"].append(start / duration)
                tal[key]["end"].append(end / duration)
                tal[key]["duration"].append((end - start) / duration)
                tal[key]["videos"].add(video_key)

        elif qa_type == "next_action" and isinstance(info, dict):
            answer = info.get("next_action", info.get("next_phase"))
            candidates = info.get("action_list", info.get("phase_list", [])) or []
            if answer is not None:
                next_action[source_name][_norm_label(answer)] += 1
                next_action_videos[source_name].add(video_key)
                signature = "|".join(sorted(_norm_label(x) for x in candidates))
                signature_key = f"{source_name}::{signature}"
                next_action[signature_key][_norm_label(answer)] += 1
                next_action_videos[signature_key].add(video_key)

        elif qa_type.startswith("dense_captioning") and isinstance(info, dict):
            segments = info.get("dc_segments") or []
            dvc_counts[source_name].append(len(segments))
            dvc_videos[source_name].add(video_key)
            for segment in segments:
                if isinstance(segment, dict) and "start" in segment and "end" in segment:
                    dvc_centers[source_name].append(
                        (float(segment["start"]) + float(segment["end"])) / (2 * duration)
                    )

        elif qa_type.startswith("dense_captioning") and isinstance(info, list):
            segments = [segment for segment in info if isinstance(segment, dict)]
            dvc_counts[source_name].append(len(segments))
            dvc_videos[source_name].add(video_key)
            for segment in segments:
                if "start" in segment and "end" in segment:
                    dvc_centers[source_name].append((float(segment["start"]) + float(segment["end"])) / (2 * duration))

        elif qa_type == "stg" and isinstance(info, dict):
            obj = _norm_label(info.get("object", "unknown"))
            image_size = _image_size(sample)
            for box in (info.get("bbox_dict") or {}).values():
                if not isinstance(box, list) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = map(float, box)
                if max(x1, y1, x2, y2) > 1.0:
                    if image_size is None:
                        continue
                    width, height = image_size
                    x1, x2 = x1 / width, x2 / width
                    y1, y2 = y1 / height, y2 / height
                if min(x1, y1, x2, y2) >= 0.0 and max(x1, y1, x2, y2) <= 1.0:
                    key = f"{source_name}::{obj}"
                    stg[key]["cx"].append((x1 + x2) / 2)
                    stg[key]["cy"].append((y1 + y2) / 2)
                    stg[key]["w"].append(x2 - x1)
                    stg[key]["h"].append(y2 - y1)
                    stg[key]["videos"].add(video_key)

        elif qa_type.startswith("region_caption"):
            inner = info[0] if isinstance(info, list) and info else info
            if isinstance(inner, dict) and isinstance(inner.get("struc_info"), dict):
                inner = inner["struc_info"]
            if isinstance(inner, dict):
                obj = _norm_label(inner.get("object", "unknown"))
                region_objects[source_name][obj] += 1
                phase = inner.get("phase_info")
                if isinstance(phase, dict):
                    phase = phase.get("phase_name", phase.get("phase_idx"))
                if phase:
                    region_phases[f"{source_name}::{obj}"][_norm_label(phase)] += 1

        elif qa_type == "cvs_assessment" and isinstance(info, dict):
            scores = info.get("cvs_scores") or {}
            for criterion, score in scores.items():
                cvs[source_name][_norm_label(criterion)][str(score)] += 1

    return {
        "version": 1,
        "protocol": {
            "source_manifest": str(source_manifest.resolve().relative_to(ROOT)),
            "test_manifest": str(test_manifest.resolve().relative_to(ROOT)),
            "source_questions": len(source_indices),
            "test_questions": len(test_indices),
            "source_videos": len(source_keys),
            "test_videos": len(test_keys),
            "video_overlap": 0,
            "policy": "Aggregate statistics only; held-out answers are never read.",
        },
        "temporal": {
            "tal": {
                key: {
                    "support_videos": len(value["videos"]),
                    "start": _summary(value["start"]),
                    "end": _summary(value["end"]),
                    "duration": _summary(value["duration"]),
                }
                for key, value in sorted(tal.items())
            },
            "next_action": {
                key: {**_count_summary(value), "support_videos": len(next_action_videos[key])}
                for key, value in sorted(next_action.items())
            },
            "dense_captioning": {
                key: {
                    "support_videos": len(dvc_videos[key]),
                    "event_count": _summary([float(x) for x in dvc_counts[key]]),
                    "event_center": _summary(dvc_centers[key]),
                }
                for key in sorted(dvc_counts)
            },
        },
        "spatial_action_object": {
            "stg": {
                key: {
                    "support_videos": len(value["videos"]),
                    "center_x": _summary(value["cx"]),
                    "center_y": _summary(value["cy"]),
                    "width": _summary(value["w"]),
                    "height": _summary(value["h"]),
                }
                for key, value in sorted(stg.items())
            },
            "region_caption": {
                "objects": {
                    key: _count_summary(value) for key, value in sorted(region_objects.items())
                },
                "object_phase": {
                    key: _count_summary(value) for key, value in sorted(region_phases.items())
                },
            },
            "cvs_assessment": {
                source_name: {
                    criterion: _count_summary(scores)
                    for criterion, scores in sorted(criteria.items())
                }
                for source_name, criteria in sorted(cvs.items())
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    result = build(
        metadata,
        _manifest(args.source_manifest),
        _manifest(args.test_manifest),
        args.source_manifest,
        args.test_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["protocol"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
