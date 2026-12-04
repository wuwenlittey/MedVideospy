"""Build the reproducible grouped five-fold SD timeline calibration asset."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    load_dataset,
    resolve_metadata,
    write_json,
)


DEFAULT_OUTPUT = Path(__file__).with_name("assets") / "sd_timeline_crossfit_seed42.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args(argv)


def correct_step(sample: dict) -> str:
    return sample["options"][ord(sample["answer"]) - ord("A")][3:]


def relative_position(sample: dict) -> float:
    return sum(sample["interval"]) / 2 / sample["duration_seconds"]


def grouped_folds(samples: list[dict], fold_count: int, seed: int) -> list[list[str]]:
    """Stratify step labels while keeping every video's questions together."""
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(
        n_splits=fold_count, shuffle=True, random_state=seed,
    )
    labels = [correct_step(sample) for sample in samples]
    groups = [sample["video_id"] for sample in samples]
    return [
        sorted({groups[index] for index in evaluation_indices})
        for _, evaluation_indices in splitter.split(samples, labels, groups)
    ]


def build_calibration(samples: list[dict], *, fold_count: int, seed: int) -> dict:
    sd_samples = [sample for sample in samples if sample["capability"] == "SD"]
    if not sd_samples or any(sample["interval"] is None for sample in sd_samples):
        raise ValueError("Expected timestamped SD samples")
    fold_videos = grouped_folds(sd_samples, fold_count, seed)
    video_folds = {
        video_id: fold_id
        for fold_id, videos in enumerate(fold_videos)
        for video_id in videos
    }
    all_videos = set(video_folds)
    folds = {}
    for fold_id, evaluation_videos in enumerate(fold_videos):
        evaluation_set = set(evaluation_videos)
        training_set = all_videos - evaluation_set
        training = [
            sample for sample in sd_samples
            if sample["video_id"] in training_set
        ]
        evaluation = [
            sample for sample in sd_samples
            if sample["video_id"] in evaluation_set
        ]
        positions = {}
        videos_by_step = {}
        for sample in training:
            step = correct_step(sample)
            positions.setdefault(step, []).append(relative_position(sample))
            videos_by_step.setdefault(step, set()).add(sample["video_id"])
        steps = {
            step: {
                "positions": sorted(values),
                "median_position": statistics.median(values),
                "support_videos": len(videos_by_step[step]),
            }
            for step, values in sorted(positions.items())
        }
        folds[str(fold_id)] = {
            "training_video_ids": sorted(training_set),
            "evaluation_video_ids": sorted(evaluation_set),
            "training_questions": len(training),
            "evaluation_questions": len(evaluation),
            "steps": steps,
        }
    return {
        "version": 1,
        "protocol": {
            "name": "grouped_5_fold_cross_fit",
            "seed": seed,
            "folds": fold_count,
            "group": "video_id",
            "training_source": "MedHorizon released test split; development-only",
        },
        "samples": len(sd_samples),
        "videos": len(all_videos),
        "video_folds": video_folds,
        "folds": folds,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata_path = resolve_metadata(args.data_root.expanduser(), args.metadata_path)
    calibration = build_calibration(
        load_dataset(metadata_path), fold_count=args.folds, seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, calibration)
    print(json.dumps({
        "output": str(args.output),
        "samples": calibration["samples"],
        "videos": calibration["videos"],
        "folds": {
            key: {
                "training_videos": len(value["training_video_ids"]),
                "evaluation_videos": len(value["evaluation_video_ids"]),
                "training_questions": value["training_questions"],
                "evaluation_questions": value["evaluation_questions"],
            }
            for key, value in calibration["folds"].items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
