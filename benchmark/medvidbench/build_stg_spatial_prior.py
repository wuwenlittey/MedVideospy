"""Build a video-disjoint, source-balanced STG spatial prior."""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("data/MedVidBench/MedVidU_ECCV2026_TrainVal")
METADATA = DATA_ROOT / "medvidu_eccv2026_trainval.json"
FRAME_ROOT = DATA_ROOT / "valdata"
SOURCE_OUT = ROOT / "experiments/data_splits/main/medvidbench/stg_spatial_source_seed42.json"
TEST_OUT = ROOT / "experiments/data_splits/main/medvidbench/stg_spatial_test_seed42.json"
PRIOR_OUT = Path(__file__).with_name("assets") / "stg_spatial_prior_seed42.json"
SOURCE_VIDEO_COUNTS = {"CoPESD": 3, "EgoSurgery": 7, "CholecTrack20": 5}


def object_name(value: object) -> str:
    return " ".join(str(value).lower().replace(",", " ").split("_track_")[0].split())


def video_id(sample: dict) -> str:
    return str((sample.get("metadata") or {}).get("video_id", ""))


def image_size(sample: dict) -> tuple[int, int]:
    path = str(sample["video"][0])
    if path.startswith("/root/data/"):
        path = path[len("/root/data/"):]
    with Image.open(FRAME_ROOT / path) as image:
        return image.size


def summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "median": round(float(np.median(array)), 6),
        "q25": round(float(np.quantile(array, 0.25)), 6),
        "q75": round(float(np.quantile(array, 0.75)), 6),
    }


def iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_l = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_r = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return inter / max(area_l + area_r - inter, 1e-9)


def choose_videos(samples: list[dict], indices: list[int], count: int) -> tuple[set[str], dict]:
    by_video: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for index in indices:
        sample = samples[index]
        by_video[video_id(sample)].append((index, object_name(sample["struc_info"][0]["object"])))
    videos = sorted(by_video)
    best = None
    for selected_tuple in itertools.combinations(videos, count):
        selected = set(selected_tuple)
        source_labels = Counter(label for vid in selected for _, label in by_video[vid])
        test_labels = Counter(label for vid in videos if vid not in selected for _, label in by_video[vid])
        covered = sum(n for label, n in test_labels.items() if source_labels[label] >= 1)
        reliable = sum(n for label, n in test_labels.items() if source_labels[label] >= 2)
        both = sum(1 for label in test_labels if source_labels[label] >= 1)
        source_questions = sum(len(by_video[vid]) for vid in selected)
        total = sum(len(value) for value in by_video.values())
        score = (reliable, covered, both, -abs(source_questions - total / 2))
        if best is None or score > best[0]:
            best = (score, selected)
    selected = best[1]
    audit = {"selected_videos": sorted(selected), "all_videos": videos}
    return selected, audit


def build() -> dict:
    samples = json.loads(METADATA.read_text())
    by_source: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        if sample.get("qa_type") == "stg":
            by_source[str(sample.get("data_source"))].append(index)

    source_indices, test_indices, split_audit = [], [], {}
    for source, indices in sorted(by_source.items()):
        selected, audit = choose_videos(samples, indices, SOURCE_VIDEO_COUNTS[source])
        source_part = [index for index in indices if video_id(samples[index]) in selected]
        test_part = [index for index in indices if video_id(samples[index]) not in selected]
        source_indices.extend(source_part)
        test_indices.extend(test_part)
        split_audit[source] = {
            **audit,
            "source_questions": len(source_part),
            "test_questions": len(test_part),
        }

    observations: dict[str, list[dict]] = defaultdict(list)
    for index in source_indices:
        sample = samples[index]
        width, height = image_size(sample)
        key = f'{sample["data_source"]}::{object_name(sample["struc_info"][0]["object"])}'
        for box in sample["struc_info"][0].get("bbox_dict", {}).values():
            x1, y1, x2, y2 = map(float, box)
            observations[key].append({
                "video_id": video_id(sample),
                "box": [x1 / width, y1 / height, x2 / width, y2 / height],
            })

    priors = {}
    for key, values in sorted(observations.items()):
        boxes = np.asarray([value["box"] for value in values], dtype=float)
        videos = sorted({value["video_id"] for value in values})
        loo_ious = []
        for held_out in videos:
            train = np.asarray([v["box"] for v in values if v["video_id"] != held_out])
            held = [v["box"] for v in values if v["video_id"] == held_out]
            if train.size and held:
                median_box = np.median(train, axis=0).tolist()
                loo_ious.extend(iou(median_box, box) for box in held)
        priors[key] = {
            "support_videos": len(videos),
            "support_boxes": len(values),
            "x1": summary(boxes[:, 0].tolist()),
            "y1": summary(boxes[:, 1].tolist()),
            "x2": summary(boxes[:, 2].tolist()),
            "y2": summary(boxes[:, 3].tolist()),
            "center_x": summary(((boxes[:, 0] + boxes[:, 2]) / 2).tolist()),
            "center_y": summary(((boxes[:, 1] + boxes[:, 3]) / 2).tolist()),
            "width": summary((boxes[:, 2] - boxes[:, 0]).tolist()),
            "height": summary((boxes[:, 3] - boxes[:, 1]).tolist()),
            "leave_one_video_out": {
                "evaluated_boxes": len(loo_ious),
                "mean_iou": round(float(np.mean(loo_ious)), 6) if loo_ious else 0.0,
                "median_iou": round(float(np.median(loo_ious)), 6) if loo_ious else 0.0,
            },
        }

    source_videos = {video_id(samples[index]) for index in source_indices}
    test_videos = {video_id(samples[index]) for index in test_indices}
    if source_videos & test_videos:
        raise RuntimeError("STG source/test videos overlap")

    SOURCE_OUT.write_text(json.dumps(sorted(source_indices), indent=2) + "\n")
    TEST_OUT.write_text(json.dumps(sorted(test_indices), indent=2) + "\n")
    prior = {
        "version": 1,
        "protocol": {
            "video_disjoint": True,
            "video_overlap": 0,
            "source_manifest": str(SOURCE_OUT.relative_to(ROOT)),
            "test_manifest": str(TEST_OUT.relative_to(ROOT)),
            "source_videos": len(source_videos),
            "test_videos": len(test_videos),
            "source_questions": len(source_indices),
            "test_questions": len(test_indices),
            "split": split_audit,
        },
        "stg_spatial": priors,
    }
    PRIOR_OUT.write_text(json.dumps(prior, indent=2) + "\n")
    return prior["protocol"] | {"priors": len(priors)}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
