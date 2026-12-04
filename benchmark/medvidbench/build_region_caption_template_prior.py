"""Build a video-disjoint Region Caption template prior and held-out split."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(
    "data/MedVidBench/MedVidU_ECCV2026_TrainVal/"
    "medvidu_eccv2026_trainval.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments/data_splits/main/medvidbench"
DEFAULT_PRIOR = Path(__file__).with_name("assets") / "region_caption_template_prior_seed42.json"
DEFAULT_AUDIT = Path(__file__).with_name("assets") / "region_caption_template_split_seed42.json"

# Frozen after source/type/object/phase coverage optimization. Eight videos are
# reused from the already-frozen Next Action or Video Summary source pools.
SOURCE_VIDEO_KEYS = {
    "CholecTrack20::VID02",
    "CholecTrack20::VID04",
    "CholecTrack20::VID12",
    "CholecTrack20::VID23",
    "CoPESD::000937",
    "CoPESD::012710",
    "CoPESD::014014",
    "EgoSurgery::01_1",
    "EgoSurgery::03_2",
    "EgoSurgery::05_1",
    "EgoSurgery::08_1",
    "EgoSurgery::10_1",
    "EgoSurgery::14_1",
    "EgoSurgery::15_1",
}

ROLE_RULES = {
    "hands": (r"hands?", "Identify which visible hand controls or supports the boxed object, then state its sustained action."),
    "grasping_instrument": (r"tweezer|forceps|grasper", "Describe grasping, manipulation, stabilization, or retraction and the visible tissue target."),
    "cutting_dissection_instrument": (r"scalpel|scissor|knife|hook|raspatory|skewer", "Describe cutting, incision, dissection, scraping, or flap manipulation only when observed."),
    "energy_hemostasis_instrument": (r"bipolar|biclamp|cautery", "Describe energy application, coagulation, dissection, and the immediate hemostatic effect when visible."),
    "exposure_support": (r"mouth gag|retractor|gauze", "Describe retraction, wiping, packing, or maintenance of surgical exposure."),
    "suction_delivery": (r"suction|syringe", "Describe suction, fluid removal, irrigation, or delivery and its visible purpose."),
    "suturing_instrument": (r"needle holder", "Describe needle handling, suturing, knot-related manipulation, or closure activity."),
}

ACTION_RULES = {
    "hold_manipulate": r"hold|grasp|manipulat|control|move|position",
    "retract_expose": r"retract|expos|traction|open|access",
    "cut_dissect": r"cut|incis|dissect|separat|scrap",
    "coagulate_hemostasis": r"coagulat|cauteri[sz]|hemosta|bleed|energy",
    "clean_suction": r"wipe|clean|suction|aspirat|irrigat|fluid",
    "stabilize_support": r"stabili[sz]|support|maintain|secure|assist",
    "suture_close": r"sutur|stitch|needle|clos|knot",
}


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _video_key(sample: dict) -> str:
    return f"{sample['data_source']}::{sample['metadata']['video_id']}"


def _inner_info(sample: dict) -> dict:
    value = sample.get("struc_info") or {}
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, dict) and isinstance(value.get("struc_info"), dict):
        value = value["struc_info"]
    if not isinstance(value, dict):
        raise ValueError("Region Caption sample has invalid struc_info.")
    return value


def _answer(sample: dict) -> str:
    return next(
        str(message.get("value", ""))
        for message in sample.get("conversations", [])
        if message.get("from") in {"gpt", "assistant"}
    )


def _role(object_name: str) -> str:
    lowered = object_name.lower()
    for role, (pattern, _) in ROLE_RULES.items():
        if re.search(pattern, lowered):
            return role
    return "other_visible_object"


def build(metadata: list[dict]):
    indexed = [
        (index, sample) for index, sample in enumerate(metadata)
        if sample.get("qa_type", "").startswith("region_caption")
    ]
    by_video = defaultdict(list)
    for index, sample in indexed:
        by_video[_video_key(sample)].append((index, sample))
    if len(indexed) != 310 or len(by_video) != 27:
        raise ValueError(f"Expected 310 RC questions over 27 videos, found {len(indexed)} over {len(by_video)}")
    if not SOURCE_VIDEO_KEYS <= set(by_video):
        raise ValueError("Frozen RC source videos are missing from the metadata.")
    source_videos = set(SOURCE_VIDEO_KEYS)
    test_videos = set(by_video) - source_videos
    source_indices = sorted(index for video in source_videos for index, _ in by_video[video])
    test_indices = sorted(index for video in test_videos for index, _ in by_video[video])
    if len(source_indices) != 155 or len(test_indices) != 155:
        raise ValueError("RC split must contain exactly 155 source and 155 test questions.")

    templates = {}
    for source in ("EgoSurgery", "CholecTrack20", "CoPESD"):
        videos = {video for video in source_videos if video.startswith(f"{source}::")}
        samples = [sample for video in videos for _, sample in by_video[video]]
        grouped = defaultdict(list)
        for sample in samples:
            grouped[_role(str(_inner_info(sample).get("object", "unknown")))].append(sample)
        roles = {}
        for role, role_samples in sorted(grouped.items()):
            objects = Counter(str(_inner_info(sample).get("object", "unknown")) for sample in role_samples)
            actions = Counter()
            action_videos = defaultdict(set)
            for sample in role_samples:
                answer = _answer(sample).lower()
                for action, pattern in ACTION_RULES.items():
                    if re.search(pattern, answer):
                        actions[action] += 1
                        action_videos[action].add(_video_key(sample))
            instruction = ROLE_RULES.get(role, (None, "Identify the boxed object and describe only its directly observed state or action."))[1]
            roles[role] = {
                "instruction": instruction,
                "support_questions": len(role_samples),
                "support_videos": len({_video_key(sample) for sample in role_samples}),
                "source_object_vocabulary": [name for name, _ in objects.most_common()],
                "action_distribution": {
                    action: {
                        "count": count,
                        "ratio": round(count / len(role_samples), 6),
                        "support_videos": len(action_videos[action]),
                    }
                    for action, count in actions.most_common()
                },
            }
        templates[source] = {
            "support_videos": len(videos),
            "support_questions": len(samples),
            "confidence": "full" if len(videos) >= 4 else "partial",
            "roles": roles,
            "output_rule": (
                "Track the object initialized by the visible bounding box over the requested interval. "
                "Write one concise sentence containing its visually identified role, sustained or changing "
                "action, visible target, and immediate purpose/effect; omit unobserved details."
            ),
        }

    source_path = DEFAULT_OUTPUT_DIR / "region_caption_template_source_seed42.json"
    test_path = DEFAULT_OUTPUT_DIR / "region_caption_template_test_seed42.json"
    protocol = {
        "name": "region_caption_template_prior_seed42",
        "source_manifest": str(source_path.relative_to(ROOT)),
        "test_manifest": str(test_path.relative_to(ROOT)),
        "source_questions": 155,
        "test_questions": 155,
        "source_videos": 14,
        "test_videos": 13,
        "video_overlap": 0,
        "policy": (
            "Source-only object-role/action templates. Held-out object names, phases, and answers "
            "are never read by the router."
        ),
    }
    prior = {"version": 1, "protocol": protocol, "region_caption_templates": templates}
    audit = {
        "version": 1,
        "protocol": protocol,
        "total_questions": 310,
        "total_videos": 27,
        "source_question_fraction": 0.5,
        "source_video_fraction": 14 / 27,
        "source_video_keys": sorted(source_videos),
        "test_video_keys": sorted(test_videos),
        "source_qa_types": dict(sorted(Counter(metadata[i]["qa_type"] for i in source_indices).items())),
        "test_qa_types": dict(sorted(Counter(metadata[i]["qa_type"] for i in test_indices).items())),
        "source_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in source_indices).items())),
        "test_data_sources": dict(sorted(Counter(metadata[i]["data_source"] for i in test_indices).items())),
        "existing_prior_reused_videos": 8,
        "new_unique_videos": 6,
    }
    return source_indices, test_indices, prior, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    source, test, prior, audit = build(metadata)
    _write(args.output_dir / "region_caption_template_source_seed42.json", source)
    _write(args.output_dir / "region_caption_template_test_seed42.json", test)
    _write(args.prior, prior)
    _write(args.audit, audit)
    print(json.dumps({
        "source_questions": len(source), "test_questions": len(test),
        "source_videos": prior["protocol"]["source_videos"],
        "test_videos": prior["protocol"]["test_videos"], "video_overlap": 0,
        "source_video_fraction": audit["source_video_fraction"],
        "existing_prior_reused_videos": audit["existing_prior_reused_videos"],
        "new_unique_videos": audit["new_unique_videos"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
