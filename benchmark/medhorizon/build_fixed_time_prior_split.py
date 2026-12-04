"""Build the frozen 20%-of-MedHorizon video split for PR and SD priors."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    load_dataset,
    resolve_metadata,
    write_json,
)


DEFAULT_ASSET = Path(__file__).with_name("assets") / "time_prior_fixed20_seed42.json"
DEFAULT_MANIFEST_DIR = Path(__file__).resolve().parents[2] / "experiments/test/medhorizon"
QUOTAS = {
    "multibypass_overlap": 28,
    "multibypass_pr_only": 11,
    "tmvp": 17,
    "autolaparo": 6,
    "grasp": 3,
    "pitvqa": 3,
}


def label_for(sample: dict) -> str:
    return sample["options"][ord(sample["answer"]) - ord("A")][3:]


def build_split(samples: list[dict]) -> dict:
    pr = [sample for sample in samples
          if sample["capability_kind"] == "surgical_phase"]
    sd = [sample for sample in samples
          if sample["capability_kind"] == "surgical_step"]
    pr_videos = {sample["video_id"] for sample in pr}
    sd_videos = {sample["video_id"] for sample in sd}
    videos = sorted(pr_videos)
    index = {video_id: offset for offset, video_id in enumerate(videos)}

    buckets: dict[str, set[str]] = defaultdict(set)
    for sample in pr:
        video_id = sample["video_id"]
        dataset = sample["dataset"]
        if dataset == "multibypass":
            bucket = "multibypass_overlap" if video_id in sd_videos else "multibypass_pr_only"
        else:
            bucket = dataset
        buckets[bucket].add(video_id)
    if set(buckets) != set(QUOTAS):
        raise ValueError(f"Unexpected source buckets: {sorted(buckets)}")

    label_videos: dict[str, set[str]] = defaultdict(set)
    for sample in pr:
        label_videos[f"PR:{sample['dataset']}:{label_for(sample)}"].add(sample["video_id"])
    for sample in sd:
        label_videos[f"SD:{label_for(sample)}"].add(sample["video_id"])

    # Binary support-tier variables reward broad label coverage first, then up
    # to three distinct supporting videos. Every label retains at least one
    # completely held-out video.
    tiers = [
        (label, level)
        for label, members in sorted(label_videos.items())
        for level in range(
            1, min(3, len(members & pr_videos), len(members) - 1) + 1
        )
    ]
    variable_count = len(videos) + len(tiers)
    objective = np.zeros(variable_count)
    for rank in range(len(videos)):
        objective[rank] = rank * 1e-8
    tier_weights = {1: 9.0, 2: 3.0, 3: 1.0}
    for offset, (_, level) in enumerate(tiers, start=len(videos)):
        objective[offset] = -tier_weights[level]

    rows: list[tuple[dict[int, float], float, float]] = []
    for bucket, quota in QUOTAS.items():
        rows.append(({index[value]: 1.0 for value in buckets[bucket]}, quota, quota))
    for members in label_videos.values():
        candidates = members & pr_videos
        rows.append((
            {index[value]: 1.0 for value in candidates},
            -np.inf,
            max(0, len(members) - 1),
        ))
    for tier_offset, (label, level) in enumerate(tiers, start=len(videos)):
        coefficients = {
            index[value]: -1.0 for value in label_videos[label] & pr_videos
        }
        coefficients[tier_offset] = float(level)
        rows.append((coefficients, -np.inf, 0.0))

    matrix = lil_matrix((len(rows), variable_count), dtype=float)
    lower = np.empty(len(rows))
    upper = np.empty(len(rows))
    for row_id, (coefficients, low, high) in enumerate(rows):
        for column, value in coefficients.items():
            matrix[row_id, column] = value
        lower[row_id], upper[row_id] = low, high
    result = milp(
        c=objective,
        integrality=np.ones(variable_count),
        bounds=Bounds(np.zeros(variable_count), np.ones(variable_count)),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options={"time_limit": 60},
    )
    if not result.success:
        raise RuntimeError(f"Fixed split optimization failed: {result.message}")
    source_videos = {
        video_id for video_id, offset in index.items() if result.x[offset] > 0.5
    }
    if len(source_videos) != 68:
        raise RuntimeError(f"Expected 68 source videos, got {len(source_videos)}")
    pr_source = source_videos & pr_videos
    sd_source = source_videos & sd_videos
    return {
        "version": 1,
        "protocol": {
            "name": "fixed_video_holdout",
            "seed": 42,
            "selection": "MILP label-support coverage without outcome evaluation",
            "total_medhorizon_videos": len({sample["video_id"] for sample in samples}),
            "source_union_target": 68,
        },
        "quotas": QUOTAS,
        "source_video_ids": sorted(source_videos),
        "pr_source_video_ids": sorted(pr_source),
        "sd_source_video_ids": sorted(sd_source),
        "pr_test_video_ids": sorted(pr_videos - source_videos),
        "sd_test_video_ids": sorted(sd_videos - source_videos),
        "manifests": {
            "pr_train": [sample["uid"] for sample in pr if sample["video_id"] in source_videos],
            "pr_test": [sample["uid"] for sample in pr if sample["video_id"] not in source_videos],
            "pr_test_sbp": [
                sample["uid"] for sample in pr
                if sample["video_id"] not in source_videos
                and sample["video_id"].startswith("multibypass_SBP")
            ],
            "sd_train": [sample["uid"] for sample in sd if sample["video_id"] in source_videos],
            "sd_test": [sample["uid"] for sample in sd if sample["video_id"] not in source_videos],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--output", type=Path, default=DEFAULT_ASSET)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    args = parser.parse_args(argv)
    metadata = resolve_metadata(args.data_root.expanduser(), args.metadata_path)
    split = build_split(load_dataset(metadata))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {key: value for key, value in split.items() if key != "manifests"})
    for name, uids in split["manifests"].items():
        write_json(args.manifest_dir / f"time_prior_fixed20_{name}.json", uids)
    print(json.dumps({
        "output": str(args.output),
        "source_union_videos": len(split["source_video_ids"]),
        "source_fraction_all_videos": len(split["source_video_ids"]) / 340,
        "pr_source_videos": len(split["pr_source_video_ids"]),
        "pr_test_videos": len(split["pr_test_video_ids"]),
        "sd_source_videos": len(split["sd_source_video_ids"]),
        "sd_test_videos": len(split["sd_test_video_ids"]),
        "questions": {key: len(value) for key, value in split["manifests"].items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
