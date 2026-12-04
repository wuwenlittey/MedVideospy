"""Freeze SD high-confidence single-pass and Base-fallback manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    load_dataset,
    resolve_metadata,
    write_json,
)
from videospy.sd_hierarchical import resolve_options, timeline_decision


DEFAULT_CALIBRATION = Path(__file__).with_name("assets") / "sd_timeline_fixed20_seed42.json"
DEFAULT_TEST = Path(__file__).resolve().parents[2] / "experiments/test/medhorizon/time_prior_fixed20_sd_test.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments/test/medhorizon"
GATE = {
    "min_support_videos": 1,
    "min_normalized_score": 0.8,
    "min_normalized_margin": 0.7,
    "max_nearest_distance": 0.1,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    samples = {
        sample["uid"]: sample
        for sample in load_dataset(resolve_metadata(args.data_root.expanduser(), args.metadata_path))
    }
    test_ids = [str(value) for value in json.loads(args.test_manifest.read_text())]
    calibration = json.loads(args.calibration.read_text())
    options = resolve_options({
        "enabled": True,
        "mode": "prior_only",
        "calibration_path": str(args.calibration),
    })
    high, low, audit = [], [], {}
    for uid in test_ids:
        sample = samples[uid]
        decision = timeline_decision(
            video_id=sample["video_id"],
            answer_options=sample["options"],
            interval=sample["interval"],
            duration=sample["duration_seconds"],
            options=options,
        )
        by_letter = {value["letter"]: value for value in decision["candidates"]}
        top = by_letter[decision["ranking"][0]]
        runner_up = by_letter[decision["ranking"][1]]
        positions = calibration["steps"].get(top["step"], {}).get("positions", [])
        nearest = min(
            (abs(decision["relative_position"] - float(value)) for value in positions),
            default=float("inf"),
        )
        margin = top["normalized_score"] - runner_up["normalized_score"]
        accepted = (
            top["support_videos"] >= GATE["min_support_videos"]
            and top["normalized_score"] >= GATE["min_normalized_score"]
            and margin >= GATE["min_normalized_margin"]
            and nearest <= GATE["max_nearest_distance"]
        )
        (high if accepted else low).append(uid)
        audit[uid] = {
            "accepted": accepted,
            "prior_answer": decision["direct_answer"],
            "support_videos": top["support_videos"],
            "normalized_score": top["normalized_score"],
            "normalized_margin": margin,
            "nearest_distance": nearest,
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "sd_fixed20_gated_single_pass.json", high)
    write_json(args.output_dir / "sd_fixed20_gated_base_fallback.json", low)
    write_json(Path(__file__).with_name("assets") / "sd_fixed20_gate_seed42.json", {
        "version": 1,
        "protocol": "thresholds frozen from source-video internal validation",
        "gate": GATE,
        "high_confidence_uids": high,
        "base_fallback_uids": low,
        "audit": audit,
    })
    print(json.dumps({"high_confidence": len(high), "base_fallback": len(low), "gate": GATE}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
