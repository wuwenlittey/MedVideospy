"""Build a video-disjoint Next Action prior and balanced held-out split."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from benchmark.medvidbench.build_priors import build as build_priors


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "next_action_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "next_action_split_seed42.json"
SOURCE_QUOTAS = {
    "CholecT50": 18,
    "NurViD": 8,
    "EgoSurgery": 7,
    "CoPESD": 4,
    "AVOS": 3,
}


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _info(sample: dict) -> dict:
    value = sample.get("struc_info") or {}
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict):
        raise ValueError("Next Action sample has invalid struc_info.")
    return value


def _video_key(sample: dict) -> str:
    return f"{sample['data_source']}::{sample['metadata']['video_id']}"


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _answer(sample: dict) -> str:
    info = _info(sample)
    value = info.get("next_action", info.get("next_phase"))
    if value is None:
        raise ValueError("Next Action sample has no target action.")
    return _norm(value)


def _signature(sample: dict) -> str:
    info = _info(sample)
    candidates = info.get("action_list", info.get("phase_list")) or []
    return "|".join(sorted(_norm(value) for value in candidates))


def choose_source_videos(
    by_video: dict[str, list[tuple[int, dict]]],
    seed: int,
    trials: int,
) -> set[str]:
    groups = defaultdict(list)
    for video, values in sorted(by_video.items()):
        groups[values[0][1]["data_source"]].append(video)
    for source, quota in SOURCE_QUOTAS.items():
        if len(groups[source]) < quota:
            raise ValueError(f"Not enough {source} videos for quota {quota}.")

    all_videos = set(by_video)
    all_samples = [sample for values in by_video.values() for _, sample in values]
    overall_answers = Counter((sample["data_source"], _answer(sample)) for sample in all_samples)
    signature_videos = defaultdict(set)
    for video, values in by_video.items():
        for _, sample in values:
            signature_videos[(sample["data_source"], _signature(sample))].add(video)

    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        selected = set()
        for source, quota in SOURCE_QUOTAS.items():
            selected.update(rng.sample(groups[source], quota))
        source_questions = sum(len(by_video[video]) for video in selected)
        if source_questions != 335:
            continue
        test = all_videos - selected
        source_answers = Counter(
            (sample["data_source"], _answer(sample))
            for video in selected for _, sample in by_video[video]
        )
        coverage_penalty = 0.0
        for videos in signature_videos.values():
            if len(videos) >= 2 and (not videos & selected or not videos & test):
                coverage_penalty += 10.0
        distribution_error = sum(
            abs(source_answers[key] / 335.0 - count / 670.0)
            for key, count in overall_answers.items()
        )
        candidate = (coverage_penalty + distribution_error, tuple(sorted(selected)))
        if best is None or candidate < best[0]:
            best = (candidate, selected)
    if best is None:
        raise RuntimeError("No 40-video, 335-QA Next Action split satisfies the source quotas.")
    return set(best[1])


def build(metadata: list[dict], seed: int = 42, trials: int = 300000):
    indexed = [
        (index, sample)
        for index, sample in enumerate(metadata)
        if sample.get("qa_type") == "next_action"
    ]
    by_video = defaultdict(list)
    for index, sample in indexed:
        by_video[_video_key(sample)].append((index, sample))
    if len(indexed) != 670 or len(by_video) != 81:
        raise ValueError(
            f"Expected 670 Next Action questions over 81 videos, "
            f"found {len(indexed)} over {len(by_video)}"
        )

    source_videos = choose_source_videos(by_video, seed, trials)
    test_videos = set(by_video) - source_videos
    source_indices = sorted(index for video in source_videos for index, _ in by_video[video])
    test_indices = sorted(index for video in test_videos for index, _ in by_video[video])
    if len(source_indices) != 335 or len(test_indices) != 335:
        raise ValueError("Next Action split must contain exactly 335 source and 335 test questions.")

    source_path = DEFAULT_OUTPUT_DIR / "next_action_source_seed42.json"
    test_path = DEFAULT_OUTPUT_DIR / "next_action_test_seed42.json"
    prior = build_priors(metadata, source_indices, test_indices, source_path, test_path)
    prior["protocol"].update({
        "name": "next_action_prior_seed42",
        "policy": (
            "Fixed source-stratified 40/41 video split with 335/335 questions; "
            "candidate-set and source answer distributions use source answers only."
        ),
    })

    def side_summary(videos: set[str]) -> dict:
        samples = [sample for video in videos for _, sample in by_video[video]]
        return {
            "questions": len(samples),
            "videos": len(videos),
            "source_videos": dict(sorted(Counter(sample["data_source"] for video in videos for _, sample in by_video[video][:1]).items())),
            "source_questions": dict(sorted(Counter(sample["data_source"] for sample in samples).items())),
            "answers": {
                source: dict(sorted(Counter(_answer(sample) for sample in samples if sample["data_source"] == source).items()))
                for source in sorted(SOURCE_QUOTAS)
            },
        }

    audit = {
        "version": 1,
        "protocol": prior["protocol"],
        "total_questions": 670,
        "total_videos": 81,
        "source_question_fraction": 0.5,
        "source_video_fraction": 40 / 81,
        "source_video_keys": sorted(source_videos),
        "test_video_keys": sorted(test_videos),
        "source": side_summary(source_videos),
        "test": side_summary(test_videos),
    }
    return source_indices, test_indices, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=300000)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, prior, audit = build(metadata, args.seed, args.trials)
    source_path = args.output_dir / "next_action_source_seed42.json"
    test_path = args.output_dir / "next_action_test_seed42.json"
    _write(source_path, source)
    _write(test_path, test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_questions": len(source),
        "test_questions": len(test),
        "source_videos": len(audit["source_video_keys"]),
        "test_videos": len(audit["test_video_keys"]),
        "video_overlap": len(set(audit["source_video_keys"]) & set(audit["test_video_keys"])),
        "source_video_fraction": audit["source_video_fraction"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
