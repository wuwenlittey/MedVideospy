"""Build the fixed prior51 MedVidBench source/test split.

The split is video-disjoint.  It maximizes useful source support for temporal
priors while retaining held-out examples: every TAL key seen in at least three
videos receives up to 12 source videos and keeps at least one test video.
Source-level next-action and dense-captioning priors use the same rule.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "prior51_split.json"


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _unwrap(value: object) -> object:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _video_key(sample: dict) -> str:
    source = sample.get("data_source", sample.get("dataset_name", ""))
    video_id = (sample.get("metadata") or {}).get("video_id", "")
    return f"{source}::{video_id}"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_split(metadata: list[dict], support_cap: int = 12) -> tuple[list[int], list[int], dict]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(metadata):
        grouped[_video_key(sample)].append(index)
    video_keys = sorted(grouped)
    video_index = {key: index for index, key in enumerate(video_keys)}

    tal_videos: dict[str, set[int]] = defaultdict(set)
    family_videos: dict[str, set[int]] = defaultdict(set)
    for sample in metadata:
        qa_type = str(sample.get("qa_type", ""))
        source = str(sample.get("data_source", sample.get("dataset_name", "")))
        group_index = video_index[_video_key(sample)]
        info = _unwrap(sample.get("struc_info") or {})
        if qa_type == "tal" and isinstance(info, dict):
            label = info.get("action", info.get("phase"))
            if label is not None and info.get("spans"):
                tal_videos[f"{source}::{_norm(label)}"].add(group_index)
        if qa_type == "next_action":
            family_videos[f"next_action::{source}"].add(group_index)
        elif qa_type.startswith("dense_captioning"):
            family_videos[f"dense_captioning::{source}"].add(group_index)

    rows: list[set[int]] = []
    lower: list[int] = []
    upper: list[float] = []

    # Keys with fewer than three videos cannot have two source videos and a
    # held-out video simultaneously, so they are intentionally left to Base.
    for videos in tal_videos.values():
        if len(videos) < 3:
            continue
        rows.append(videos)
        lower.append(min(support_cap, len(videos) - 1))
        upper.append(len(videos) - 1)

    for videos in family_videos.values():
        rows.append(videos)
        lower.append(min(support_cap, len(videos) - 1))
        upper.append(len(videos) - 1)

    # Preserve every official source and task variant on both sides.
    for field in ("data_source", "qa_type"):
        for value in sorted({sample.get(field) for sample in metadata}):
            videos = {
                video_index[_video_key(sample)]
                for sample in metadata
                if sample.get(field) == value
            }
            rows.append(videos)
            lower.append(1)
            upper.append(len(videos) - 1)

    matrix = lil_matrix((len(rows), len(video_keys)), dtype=float)
    for row_index, videos in enumerate(rows):
        for group_index in videos:
            matrix[row_index, group_index] = 1.0

    objective = np.asarray([len(grouped[key]) for key in video_keys], dtype=float)
    result = milp(
        objective,
        integrality=np.ones(len(video_keys)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
    )
    if result.x is None or result.status != 0:
        raise RuntimeError(f"MILP failed: status={result.status}, {result.message}")

    source_groups = {index for index, value in enumerate(result.x) if value > 0.5}
    source_indices = sorted(
        index
        for group_index in source_groups
        for index in grouped[video_keys[group_index]]
    )
    test_indices = sorted(
        index
        for group_index in range(len(video_keys))
        if group_index not in source_groups
        for index in grouped[video_keys[group_index]]
    )
    source_keys = {video_keys[index] for index in source_groups}
    test_keys = set(video_keys) - source_keys

    def counts(indices: list[int], field: str) -> dict[str, int]:
        return dict(sorted(Counter(str(metadata[index].get(field)) for index in indices).items()))

    audit = {
        "version": 1,
        "protocol": {
            "name": "prior51_video_disjoint_temporal_support",
            "support_cap": support_cap,
            "optimizer": "scipy.optimize.milp",
            "policy": (
                "TAL keys with >=3 videos receive up to support_cap source videos "
                "and retain >=1 test video; rare keys fall back to Base."
            ),
        },
        "total_questions": len(metadata),
        "source_questions": len(source_indices),
        "test_questions": len(test_indices),
        "source_question_fraction": len(source_indices) / len(metadata),
        "total_videos": len(video_keys),
        "source_videos": len(source_keys),
        "test_videos": len(test_keys),
        "video_overlap": len(source_keys & test_keys),
        "source_qa_types": counts(source_indices, "qa_type"),
        "test_qa_types": counts(test_indices, "qa_type"),
        "source_data_sources": counts(source_indices, "data_source"),
        "test_data_sources": counts(test_indices, "data_source"),
        "source_video_keys": sorted(source_keys),
    }
    return source_indices, test_indices, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--support-cap", type=int, default=12)
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, audit = build_split(metadata, args.support_cap)
    _write(args.output_dir / "prior51_source.json", source)
    _write(args.output_dir / "prior51_test.json", test)
    _write(args.audit, audit)
    print(json.dumps({key: audit[key] for key in (
        "source_questions", "test_questions", "source_question_fraction",
        "source_videos", "test_videos", "video_overlap",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
