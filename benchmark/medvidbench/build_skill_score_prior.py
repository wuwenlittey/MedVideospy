"""Build a video-disjoint Skill Assessment score-calibration prior."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "skill_score_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "skill_score_split_seed42.json"
ASPECTS = (
    "Respect for tissue",
    "Suture/needle handling",
    "Time and motion",
    "Flow of operation",
    "Overall performance",
    "Quality of final product",
)
SOURCE_QUOTAS = {"Suturing": 15, "Knot Tying": 10, "Needle Passing": 9}


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _info(sample: dict) -> dict:
    value = sample.get("struc_info") or {}
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict):
        raise ValueError("Skill sample has invalid struc_info.")
    return value


def _video_id(sample: dict) -> str:
    return str((sample.get("metadata") or {})["video_id"])


def _task(video_id: str) -> str:
    value = video_id.lower()
    if value.startswith("suturing"):
        return "Suturing"
    if value.startswith("knot_tying"):
        return "Knot Tying"
    if value.startswith("needle_passing"):
        return "Needle Passing"
    raise ValueError(f"Unknown JIGSAWS task in video id: {video_id}")


def _scores(sample: dict) -> dict[str, int]:
    scores = _info(sample).get("skill_scores") or {}
    return {aspect: int(scores[aspect]) for aspect in ASPECTS}


def _representatives(by_video: dict[str, list[tuple[int, dict]]]) -> dict[str, dict]:
    result = {}
    for video, values in by_video.items():
        first = _scores(values[0][1])
        if any(_scores(sample) != first for _, sample in values[1:]):
            raise ValueError(f"Skill scores differ across clips from {video}")
        result[video] = values[0][1]
    return result


def _summary(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "median": float(median(ordered)),
        "q25": float(ordered[(len(ordered) - 1) // 4]),
        "q75": float(ordered[(3 * (len(ordered) - 1)) // 4]),
    }


def _distribution(samples: list[dict]) -> dict:
    result = {}
    for aspect in ASPECTS:
        counter = Counter(str(_scores(sample)[aspect]) for sample in samples)
        total = sum(counter.values())
        result[aspect] = {
            str(score): {
                "count": counter.get(str(score), 0),
                "ratio": round(counter.get(str(score), 0) / total, 6),
            }
            for score in range(1, 6)
        }
    return result


def choose_source_videos(
    by_video: dict[str, list[tuple[int, dict]]],
    seed: int,
    trials: int,
) -> set[str]:
    representatives = _representatives(by_video)
    groups = defaultdict(list)
    for video in sorted(by_video):
        groups[_task(video)].append(video)
    required = "Suturing_I004"
    rng = random.Random(seed)
    all_videos = set(by_video)
    overall = {
        aspect: Counter(_scores(sample)[aspect] for sample in representatives.values())
        for aspect in ASPECTS
    }
    support = Counter(
        (aspect, _scores(sample)[aspect])
        for sample in representatives.values()
        for aspect in ASPECTS
    )
    best = None
    for _ in range(trials):
        selected = {required}
        for task, count in SOURCE_QUOTAS.items():
            pool = groups[task]
            if task == "Suturing":
                selected.update(rng.sample([video for video in pool if video != required], count - 1))
            else:
                selected.update(rng.sample(pool, count))
        source_questions = sum(len(by_video[video]) for video in selected)
        if source_questions != 75:
            continue
        test = all_videos - selected
        coverage_penalty = 0.0
        distribution_error = 0.0
        for aspect in ASPECTS:
            source_counts = Counter(_scores(representatives[video])[aspect] for video in selected)
            test_counts = Counter(_scores(representatives[video])[aspect] for video in test)
            for score, total_count in overall[aspect].items():
                if support[(aspect, score)] >= 2 and (not source_counts[score] or not test_counts[score]):
                    coverage_penalty += 100.0
                distribution_error += abs(source_counts[score] / len(selected) - total_count / len(all_videos))
        candidate = (coverage_penalty + distribution_error, tuple(sorted(selected)))
        if best is None or candidate < best[0]:
            best = (candidate, selected)
    if best is None:
        raise RuntimeError("No 34-video, 75-QA Skill split satisfies the task quotas.")
    if best[0][0] >= 100.0:
        raise RuntimeError("Could not preserve all score classes supported by at least two videos.")
    return set(best[1])


def build(metadata: list[dict], seed: int = 42, trials: int = 50000):
    indexed = [(index, sample) for index, sample in enumerate(metadata) if sample.get("qa_type") == "skill_assessment"]
    by_video = defaultdict(list)
    for index, sample in indexed:
        by_video[_video_id(sample)].append((index, sample))
    if len(indexed) != 150 or len(by_video) != 67:
        raise ValueError(f"Expected 150 Skill questions over 67 videos, found {len(indexed)} over {len(by_video)}")
    source_videos = choose_source_videos(by_video, seed, trials)
    test_videos = set(by_video) - source_videos
    source_indices = sorted(index for video in source_videos for index, _ in by_video[video])
    test_indices = sorted(index for video in test_videos for index, _ in by_video[video])
    if len(source_indices) != 75 or len(test_indices) != 75:
        raise ValueError("Skill split must contain exactly 75 source and 75 test questions.")
    representatives = _representatives(by_video)
    tasks = {}
    for task in SOURCE_QUOTAS:
        videos = sorted(video for video in source_videos if _task(video) == task)
        samples = [representatives[video] for video in videos]
        tasks[task] = {
            "support_videos": len(videos),
            "aspects": {
                aspect: {
                    "n": len(samples),
                    "distribution": {
                        str(score): round(sum(_scores(sample)[aspect] == score for sample in samples) / len(samples), 6)
                        for score in range(1, 6)
                    },
                }
                for aspect in ASPECTS
            },
            "total_score": _summary([sum(_scores(sample).values()) for sample in samples]),
        }
    protocol = {
        "name": "skill_score_calibration_seed42",
        "source_manifest": "experiments/data_splits/main/medvidbench/skill_score_source_seed42.json",
        "test_manifest": "experiments/data_splits/main/medvidbench/skill_score_test_seed42.json",
        "source_questions": 75,
        "test_questions": 75,
        "source_videos": 34,
        "test_videos": 33,
        "video_overlap": 0,
        "policy": "Fixed task-stratified 34/33 video split; each source video contributes once to score calibration.",
    }
    prior = {
        "version": 1,
        "protocol": protocol,
        "skill_score_calibration": {
            "minimum_support_videos": 8,
            "aspect_top_probability": 0.35,
            "aspect_margin": 0.05,
            "minimum_reliable_aspects": 3,
            "tasks": tasks,
        },
    }
    source_representatives = [representatives[video] for video in sorted(source_videos)]
    test_representatives = [representatives[video] for video in sorted(test_videos)]
    audit = {
        "version": 1,
        "protocol": protocol,
        "total_questions": 150,
        "total_videos": 67,
        "source_question_fraction": 0.5,
        "source_video_fraction": 34 / 67,
        "source_video_keys": sorted(source_videos),
        "test_video_keys": sorted(test_videos),
        "source_task_videos": dict(sorted(Counter(_task(video) for video in source_videos).items())),
        "test_task_videos": dict(sorted(Counter(_task(video) for video in test_videos).items())),
        "source_distribution": _distribution(source_representatives),
        "test_distribution": _distribution(test_representatives),
    }
    return source_indices, test_indices, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=50000)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, prior, audit = build(metadata, args.seed, args.trials)
    _write(args.output_dir / "skill_score_source_seed42.json", source)
    _write(args.output_dir / "skill_score_test_seed42.json", test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_questions": len(source), "test_questions": len(test),
        "source_videos": prior["protocol"]["source_videos"],
        "test_videos": prior["protocol"]["test_videos"], "video_overlap": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
