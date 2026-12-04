"""Build a video-disjoint Video Summary template prior and balanced split."""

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
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "video_summary_template_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "video_summary_template_split_seed42.json"
SOURCE_QUOTAS = {"CholecT50": 20, "CoPESD": 5}

EVENTS = {
    "CholecT50": {
        "exposure_retraction": (
            r"retract|expos|stabili[sz]|traction",
            "[Exposure] State what the grasper retracts and which anatomy becomes visible.",
        ),
        "calot_dissection": (
            r"hepatocystic|calot|carlot|cystic duct|cystic artery|infundibulum",
            "[Triangle dissection] Describe dissection around the infundibulum, cystic duct, or cystic artery only if observed.",
        ),
        "clipping_cutting": (
            r"clip|scissor|transect|divid|cutting",
            "[Clipping/cutting] Identify any structure clipped or divided and preserve its temporal order.",
        ),
        "gallbladder_dissection": (
            r"liver bed|hepatic bed|gallbladder fossa|detach|separat.{0,30}liver|dissect.{0,40}gallbladder",
            "[Gallbladder dissection] Summarize separation of the gallbladder from the liver bed and the instruments used.",
        ),
        "packaging": (
            r"specimen bag|packag|encapsulat|bagged",
            "[Packaging] Describe introduction, opening, and loading of the specimen bag only when visible.",
        ),
        "cleaning_hemostasis": (
            r"irrigat|aspirat|coagulat|hemosta|clean",
            "[Cleaning/hemostasis] Mention irrigation, aspiration, coagulation, or inspection of the operative bed when present.",
        ),
        "extraction": (
            r"extract|withdraw|trocar|remov.{0,30}gallbladder|remov.{0,30}bag",
            "[Extraction] State whether and how the bagged specimen is withdrawn; do not infer completion without evidence.",
        ),
    },
    "CoPESD": {
        "position": (
            r"position|reposition|align|orient",
            "[Position] Describe how forceps and/or knife position or reposition the mucosal flap.",
        ),
        "retract": (
            r"retract|pull|traction",
            "[Retraction] Describe flap-edge retraction and the instrument combination when visible.",
        ),
        "lift": (
            r"lift|elevat",
            "[Lift] Mention lifting or elevation of the flap only when directly observed.",
        ),
        "stabilize": (
            r"stabili[sz]|secure|hold",
            "[Stabilize] Describe stabilization of the flap and its purpose in maintaining the dissection plane.",
        ),
        "dissect": (
            r"dissect|incis|cut",
            "[Dissection] Summarize knife dissection of flap or submucosal tissue and any repeated manipulation cycle.",
        ),
    },
}


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _video_key(sample: dict) -> str:
    return f"{sample['data_source']}::{sample['metadata']['video_id']}"


def _answer(sample: dict) -> str:
    return next(
        str(message.get("value", ""))
        for message in sample.get("conversations", [])
        if message.get("from") in {"gpt", "assistant"}
    )


def _tags(sample: dict) -> tuple[str, ...]:
    answer = _answer(sample).lower()
    return tuple(
        tag for tag, (pattern, _) in EVENTS[sample["data_source"]].items()
        if re.search(pattern, answer)
    )


def choose_source_videos(
    by_video: dict[str, list[tuple[int, dict]]], seed: int, trials: int
) -> set[str]:
    groups = defaultdict(list)
    for video, values in sorted(by_video.items()):
        groups[values[0][1]["data_source"]].append(video)
    all_videos = set(by_video)
    all_samples = [sample for values in by_video.values() for _, sample in values]
    overall_types = Counter(sample["qa_type"] for sample in all_samples)
    overall_tags = Counter((sample["data_source"], tag) for sample in all_samples for tag in _tags(sample))
    tag_videos = defaultdict(set)
    for video, values in by_video.items():
        for _, sample in values:
            for tag in _tags(sample):
                tag_videos[(sample["data_source"], tag)].add(video)

    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        selected = {
            video
            for source, quota in SOURCE_QUOTAS.items()
            for video in rng.sample(groups[source], quota)
        }
        source_samples = [sample for video in selected for _, sample in by_video[video]]
        if len(source_samples) != 290:
            continue
        test = all_videos - selected
        source_types = Counter(sample["qa_type"] for sample in source_samples)
        source_tags = Counter((sample["data_source"], tag) for sample in source_samples for tag in _tags(sample))
        coverage_penalty = sum(
            10.0 for videos in tag_videos.values()
            if len(videos) >= 2 and (not videos & selected or not videos & test)
        )
        distribution_error = sum(
            abs(source_types[key] / 290.0 - count / 580.0)
            for key, count in overall_types.items()
        ) + sum(
            abs(source_tags[key] / 290.0 - count / 580.0)
            for key, count in overall_tags.items()
        )
        candidate = (coverage_penalty + distribution_error, tuple(sorted(selected)))
        if best is None or candidate < best[0]:
            best = (candidate, selected)
    if best is None:
        raise RuntimeError("No 25-video, 290-QA Video Summary split satisfies the source quotas.")
    return set(best[1])


def build(metadata: list[dict], seed: int = 42, trials: int = 500000):
    indexed = [
        (index, sample) for index, sample in enumerate(metadata)
        if sample.get("qa_type", "").startswith("video_summary")
    ]
    by_video = defaultdict(list)
    for index, sample in indexed:
        by_video[_video_key(sample)].append((index, sample))
    if len(indexed) != 580 or len(by_video) != 49:
        raise ValueError(f"Expected 580 VS questions over 49 videos, found {len(indexed)} over {len(by_video)}")
    source_videos = choose_source_videos(by_video, seed, trials)
    test_videos = set(by_video) - source_videos
    source_indices = sorted(index for video in source_videos for index, _ in by_video[video])
    test_indices = sorted(index for video in test_videos for index, _ in by_video[video])
    if len(source_indices) != 290 or len(test_indices) != 290:
        raise ValueError("VS split must contain exactly 290 source and 290 test questions.")

    templates = {}
    for source in SOURCE_QUOTAS:
        videos = {video for video in source_videos if video.startswith(f"{source}::")}
        samples = [sample for video in videos for _, sample in by_video[video]]
        modules = {}
        for tag, (_, instruction) in EVENTS[source].items():
            tagged = [sample for sample in samples if tag in _tags(sample)]
            support_videos = {
                _video_key(sample) for sample in tagged
            }
            modules[tag] = {
                "instruction": instruction,
                "support_questions": len(tagged),
                "support_videos": len(support_videos),
                "question_ratio": round(len(tagged) / len(samples), 6),
            }
        templates[source] = {
            "procedure": (
                "laparoscopic cholecystectomy" if source == "CholecT50"
                else "endoscopic submucosal dissection"
            ),
            "support_videos": len(videos),
            "support_questions": len(samples),
            "mean_reference_words": round(sum(len(_answer(sample).split()) for sample in samples) / len(samples), 2),
            "confidence": "full" if len(videos) >= 10 else "partial",
            "ordered_modules": modules,
            "output_rule": (
                "Write one concise chronological paragraph. Include only visually supported modules; "
                "name instruments, anatomy, action, and immediate result when visible."
            ),
        }

    source_path = DEFAULT_OUTPUT_DIR / "video_summary_template_source_seed42.json"
    test_path = DEFAULT_OUTPUT_DIR / "video_summary_template_test_seed42.json"
    protocol = {
        "name": "video_summary_template_prior_seed42",
        "source_manifest": str(source_path.relative_to(ROOT)),
        "test_manifest": str(test_path.relative_to(ROOT)),
        "source_questions": 290,
        "test_questions": 290,
        "source_videos": 25,
        "test_videos": 24,
        "video_overlap": 0,
        "policy": "Source-only modular answer templates; no held-out answer text is read at inference.",
    }
    prior = {"version": 1, "protocol": protocol, "video_summary_templates": templates}
    audit = {
        "version": 1,
        "protocol": protocol,
        "total_questions": 580,
        "total_videos": 49,
        "source_question_fraction": 0.5,
        "source_video_fraction": 25 / 49,
        "source_video_keys": sorted(source_videos),
        "test_video_keys": sorted(test_videos),
        "source_qa_types": dict(sorted(Counter(metadata[i]["qa_type"] for i in source_indices).items())),
        "test_qa_types": dict(sorted(Counter(metadata[i]["qa_type"] for i in test_indices).items())),
        "source_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in source_indices).items())),
        "test_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in test_indices).items())),
    }
    return source_indices, test_indices, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=500000)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, prior, audit = build(metadata, args.seed, args.trials)
    _write(args.output_dir / "video_summary_template_source_seed42.json", source)
    _write(args.output_dir / "video_summary_template_test_seed42.json", test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_questions": len(source), "test_questions": len(test),
        "source_videos": prior["protocol"]["source_videos"],
        "test_videos": prior["protocol"]["test_videos"], "video_overlap": 0,
        "source_video_fraction": audit["source_video_fraction"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
