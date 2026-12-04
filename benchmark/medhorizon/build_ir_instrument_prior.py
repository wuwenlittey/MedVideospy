"""Build the fixed-20% IR phase-onset instrument prior and held-out manifests."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from benchmark.medhorizon.dataset import DEFAULT_DATA_ROOT, load_dataset, resolve_metadata, write_json
from videospy.ir_instrument import extract_phase, normalize_label

DEFAULT_SPLIT = Path(__file__).with_name("assets") / "time_prior_fixed20_seed42.json"
DEFAULT_ASSET = Path(__file__).with_name("assets") / "ir_instrument_fixed20_seed42.json"
DEFAULT_MANIFEST_DIR = Path(__file__).resolve().parents[2] / "experiments/test/medhorizon"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_ASSET)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    args = parser.parse_args(argv)
    samples = [sample for sample in load_dataset(resolve_metadata(args.data_root.expanduser(), args.metadata_path)) if sample["capability"] == "IR"]
    split = json.loads(args.split.read_text(encoding="utf-8"))
    source_videos = set(str(value) for value in split["source_video_ids"])
    source = [sample for sample in samples if sample["video_id"] in source_videos]
    test = [sample for sample in samples if sample["video_id"] not in source_videos]
    grouped = defaultdict(lambda: defaultdict(list))
    displays = {}
    for sample in source:
        phase = extract_phase(sample["question"])
        if not phase:
            raise ValueError(f"Cannot extract IR phase from UID {sample['uid']}: {sample['question']}")
        key = normalize_label(phase)
        answer = next(option[3:] for option in sample["options"] if option[0] == sample["answer"])
        grouped[sample["dataset"]][key].append((sample["video_id"], answer))
        displays[(sample["dataset"], key)] = phase
    datasets = {}
    for dataset, phases in grouped.items():
        datasets[dataset] = {}
        for key, rows in phases.items():
            counts = defaultdict(int)
            for _, instrument in rows:
                counts[instrument] += 1
            datasets[dataset][key] = {
                "phase": displays[(dataset, key)],
                "support_questions": len(rows),
                "support_videos": len({video for video, _ in rows}),
                "instrument_questions": dict(sorted(counts.items())),
            }
    asset = {
        "version": 1,
        "protocol": {
            "name": "fixed_video_holdout",
            "seed": split["protocol"]["seed"],
            "source_video_ids": sorted(source_videos),
            "total_medhorizon_videos": split["protocol"]["total_medhorizon_videos"],
            "source_union_videos": len(source_videos),
            "source_ir_videos": len({sample["video_id"] for sample in source}),
            "source_ir_questions": len(source),
            "test_ir_videos": len({sample["video_id"] for sample in test}),
            "test_ir_questions": len(test),
        },
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output, asset)
    write_json(args.manifest_dir / "ir_fixed20_train.json", [sample["uid"] for sample in source])
    write_json(args.manifest_dir / "ir_fixed20_test.json", [sample["uid"] for sample in test])
    print(json.dumps(asset["protocol"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
