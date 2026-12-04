"""Build a video-disjoint CVS score-calibration prior and held-out split."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_FRAME_ROOT = ROOT / "data/MedVidBench/MedVidU_ECCV2026_TrainVal/valdata"
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "cvs_score_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "cvs_score_split_seed42.json"
CRITERIA = ("two_structures", "cystic_plate", "hepatocystic_triangle")


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _info(sample: dict) -> dict:
    value = sample.get("struc_info") or {}
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict):
        raise ValueError("CVS sample has invalid struc_info.")
    return value


def _scores(sample: dict) -> dict[str, int]:
    scores = _info(sample).get("cvs_scores") or {}
    return {criterion: int(scores[criterion]) for criterion in CRITERIA}


def _video_id(sample: dict) -> str:
    return str((sample.get("metadata") or {})["video_id"])


def _frame_number(path: str | Path) -> int:
    match = re.search(r"(\d+)$", Path(path).stem)
    if not match:
        raise ValueError(f"Frame path does not end in a number: {path}")
    return int(match.group(1))


def _frame_directory(sample: dict, frame_root: Path) -> Path:
    first = str((sample.get("video") or [""])[0])
    if not first:
        raise ValueError("CVS sample has no video frames.")
    relative = first.removeprefix("/root/data/")
    return (frame_root / relative).parent


def _max_frame(sample: dict, frame_root: Path) -> int:
    directory = _frame_directory(sample, frame_root)
    values = [_frame_number(path) for path in directory.iterdir() if path.is_file()]
    if not values:
        raise FileNotFoundError(f"No frames found in {directory}")
    return max(values)


def _position(sample: dict, max_frame: int) -> float:
    metadata = sample.get("metadata") or {}
    start = float(metadata["start_frame"])
    end = float(metadata["end_frame"])
    return max(0.0, min(1.0, (start + end) / (2.0 * max_frame)))


def _distribution(samples: list[dict]) -> dict:
    result = {}
    for criterion in CRITERIA:
        counter = Counter(str(_scores(sample)[criterion]) for sample in samples)
        total = sum(counter.values())
        result[criterion] = {
            score: {"count": counter.get(score, 0), "ratio": round(counter.get(score, 0) / total, 6)}
            for score in ("0", "1", "2")
        }
    return result


def _joint(sample: dict) -> str:
    scores = _scores(sample)
    return "/".join(str(scores[criterion]) for criterion in CRITERIA)


def choose_source_videos(
    by_video: dict[str, list[dict]],
    positions: dict[int, float],
    source_count: int,
    seed: int,
    trials: int,
    required_source: set[str],
) -> set[str]:
    videos = sorted(by_video)
    if not required_source <= set(videos):
        raise ValueError(f"Unknown required source videos: {sorted(required_source - set(videos))}")
    if not len(required_source) <= source_count < len(videos):
        raise ValueError("source_count must retain at least one held-out video.")
    optional = [video for video in videos if video not in required_source]
    all_samples = [sample for values in by_video.values() for sample in values]
    overall_n = len(all_samples)
    criterion_video_support = Counter()
    joint_video_support = Counter()
    for video, samples in by_video.items():
        criterion_video_support.update({f"{criterion}:{_scores(sample)[criterion]}" for sample in samples for criterion in CRITERIA})
        joint_video_support.update({_joint(sample) for sample in samples})
    overall_criterion = Counter(
        f"{criterion}:{_scores(sample)[criterion]}" for sample in all_samples for criterion in CRITERIA
    )
    overall_joint = Counter(_joint(sample) for sample in all_samples)
    overall_bins = Counter(min(9, int(positions[id(sample)] * 10)) for sample in all_samples)
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        selected = required_source | set(rng.sample(optional, source_count - len(required_source)))
        source = [sample for video in selected for sample in by_video[video]]
        test = [sample for video in videos if video not in selected for sample in by_video[video]]
        source_n = len(source)
        test_n = len(test)
        source_criterion = Counter(
            f"{criterion}:{_scores(sample)[criterion]}" for sample in source for criterion in CRITERIA
        )
        test_criterion = Counter(
            f"{criterion}:{_scores(sample)[criterion]}" for sample in test for criterion in CRITERIA
        )
        source_joint = Counter(_joint(sample) for sample in source)
        test_joint = Counter(_joint(sample) for sample in test)
        source_bins = Counter(min(9, int(positions[id(sample)] * 10)) for sample in source)
        coverage_penalty = sum(
            100.0
            for key, support in criterion_video_support.items()
            if support >= 2 and (source_criterion[key] == 0 or test_criterion[key] == 0)
        )
        coverage_penalty += sum(
            10.0
            for key, support in joint_video_support.items()
            if support >= 2 and (source_joint[key] == 0 or test_joint[key] == 0)
        )
        balance = 20.0 * abs(source_n / overall_n - 0.5)
        balance += sum(
            abs(source_criterion[key] / (3 * source_n) - count / (3 * overall_n))
            for key, count in overall_criterion.items()
        )
        balance += 0.5 * sum(
            abs(source_joint[key] / source_n - count / overall_n)
            for key, count in overall_joint.items()
        )
        balance += 0.5 * sum(
            abs(source_bins[key] / source_n - count / overall_n)
            for key, count in overall_bins.items()
        )
        score = coverage_penalty + balance
        candidate = (score, abs(source_n - test_n), tuple(sorted(selected)))
        if best is None or candidate < best[0]:
            best = (candidate, selected)
    if best is None or best[0][0] >= 100.0:
        raise RuntimeError("Could not find a CVS split with criterion-score coverage on both sides.")
    return set(best[1])


def build(
    metadata: list[dict],
    frame_root: Path,
    source_count: int = 34,
    seed: int = 42,
    trials: int = 50000,
) -> tuple[list[int], list[int], dict, dict]:
    indexed = [(index, sample) for index, sample in enumerate(metadata) if sample.get("qa_type") == "cvs_assessment"]
    by_video_indexed = defaultdict(list)
    for index, sample in indexed:
        by_video_indexed[_video_id(sample)].append((index, sample))
    if len(by_video_indexed) != 68:
        raise ValueError(f"Expected 68 CVS videos, found {len(by_video_indexed)}")
    max_frames = {
        video: _max_frame(values[0][1], frame_root)
        for video, values in sorted(by_video_indexed.items())
    }
    positions = {
        id(sample): _position(sample, max_frames[_video_id(sample)])
        for _, sample in indexed
    }
    by_video = {
        video: [sample for _, sample in values]
        for video, values in by_video_indexed.items()
    }
    source_videos = choose_source_videos(
        by_video, positions, source_count, seed, trials, required_source={"video63"}
    )
    test_videos = set(by_video) - source_videos
    source_indices = sorted(index for video in source_videos for index, _ in by_video_indexed[video])
    test_indices = sorted(index for video in test_videos for index, _ in by_video_indexed[video])
    source_samples = [metadata[index] for index in source_indices]
    test_samples = [metadata[index] for index in test_indices]
    observations = [
        {
            "video_id": _video_id(sample),
            "position": round(positions[id(sample)], 6),
            "scores": _scores(sample),
        }
        for sample in source_samples
    ]
    protocol = {
        "name": "cvs_score_calibration_seed42",
        "source_manifest": "experiments/data_splits/main/medvidbench/cvs_score_source_seed42.json",
        "test_manifest": "experiments/data_splits/main/medvidbench/cvs_score_test_seed42.json",
        "source_questions": len(source_indices),
        "test_questions": len(test_indices),
        "source_videos": len(source_videos),
        "test_videos": len(test_videos),
        "video_overlap": 0,
        "policy": (
            "Fixed 34/34 video-disjoint stratified split; source labels build the prior, "
            "while test video duration is input-only metadata."
        ),
    }
    prior = {
        "version": 1,
        "protocol": protocol,
        "cvs_score_calibration": {
            "bandwidth": 0.08,
            "support_radius": 0.12,
            "minimum_support_videos": 6,
            "criterion_top_probability": 0.65,
            "criterion_margin": 0.25,
            "minimum_reliable_criteria": 2,
            "video_max_frames": max_frames,
            "observations": observations,
        },
    }
    audit = {
        "version": 1,
        "protocol": protocol,
        "total_questions": len(indexed),
        "source_question_fraction": len(source_indices) / len(indexed),
        "source_video_keys": sorted(source_videos),
        "test_video_keys": sorted(test_videos),
        "source_distribution": _distribution(source_samples),
        "test_distribution": _distribution(test_samples),
        "source_joint": dict(sorted(Counter(_joint(sample) for sample in source_samples).items())),
        "test_joint": dict(sorted(Counter(_joint(sample) for sample in test_samples).items())),
    }
    return source_indices, test_indices, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--frame-root", type=Path, default=DEFAULT_FRAME_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--source-videos", type=int, default=34)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=50000)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, prior, audit = build(
        metadata, args.frame_root, args.source_videos, args.seed, args.trials
    )
    _write(args.output_dir / "cvs_score_source_seed42.json", source)
    _write(args.output_dir / "cvs_score_test_seed42.json", test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_questions": len(source),
        "test_questions": len(test),
        "source_question_fraction": audit["source_question_fraction"],
        "source_videos": prior["protocol"]["source_videos"],
        "test_videos": prior["protocol"]["test_videos"],
        "video_overlap": prior["protocol"]["video_overlap"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
