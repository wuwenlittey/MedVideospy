"""Build one frozen SD timeline prior from a fixed UID manifest."""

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
from benchmark.medhorizon.build_sd_calibration import correct_step, relative_position


DEFAULT_OUTPUT = Path(__file__).with_name("assets") / "sd_timeline_fixed20_seed42.json"


def manifest_ids(path: Path) -> list[str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a UID list in {path}")
    return [str(item) for item in value]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    samples = load_dataset(resolve_metadata(args.data_root.expanduser(), args.metadata_path))
    by_uid = {sample["uid"]: sample for sample in samples}
    ids = manifest_ids(args.manifest)
    unknown = set(ids) - by_uid.keys()
    if unknown:
        raise ValueError(f"Unknown MedHorizon UIDs: {sorted(unknown)}")
    selected = [by_uid[uid] for uid in ids]
    if any(sample["capability_kind"] != "surgical_step" for sample in selected):
        raise ValueError("Fixed SD calibration manifest contains non-SD questions")
    positions: dict[str, list[float]] = {}
    videos: dict[str, set[str]] = {}
    for sample in selected:
        step = correct_step(sample)
        positions.setdefault(step, []).append(relative_position(sample))
        videos.setdefault(step, set()).add(sample["video_id"])
    calibration = {
        "version": 1,
        "protocol": {
            "name": "fixed_video_holdout",
            "seed": 42,
            "group": "video_id",
            "source_manifest": str(args.manifest),
        },
        "training_video_ids": sorted({sample["video_id"] for sample in selected}),
        "training_questions": len(selected),
        "steps": {
            step: {
                "positions": sorted(values),
                "median_position": statistics.median(values),
                "support_videos": len(videos[step]),
            }
            for step, values in sorted(positions.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, calibration)
    print(json.dumps({
        "output": str(args.output),
        "training_videos": len(calibration["training_video_ids"]),
        "training_questions": calibration["training_questions"],
        "covered_steps": len(calibration["steps"]),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
