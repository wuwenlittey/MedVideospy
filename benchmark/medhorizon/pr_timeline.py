"""Build a reproducible surgical-phase timeline calibration from development IDs."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .dataset import DEFAULT_DATA_ROOT, load_dataset, resolve_metadata, write_json


def _manifest_ids(path: Path) -> list[str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value.get("sample_ids", value.get("uids"))
    if not isinstance(value, list):
        raise ValueError(f"Expected sample IDs in {path}")
    return [str(uid) for uid in value]


def build_calibration(samples: list[dict], sample_ids: list[str], sources: list[str]) -> dict:
    by_uid = {sample["uid"]: sample for sample in samples}
    unknown = set(sample_ids) - by_uid.keys()
    if unknown:
        raise ValueError(f"Unknown MedHorizon sample IDs: {sorted(unknown)}")
    selected = []
    for uid in sample_ids:
        sample = by_uid[uid]
        if sample.get("capability_kind") != "surgical_phase":
            continue
        if sample.get("interval") is None:
            raise ValueError(f"Surgical-phase UID {uid} has no interval")
        selected.append(sample)
    if len({sample["uid"] for sample in selected}) != len(selected):
        raise ValueError("Duplicate surgical-phase IDs in calibration manifests")

    values = defaultdict(list)
    videos = defaultdict(set)
    for sample in selected:
        phase = sample["options"][ord(sample["answer"]) - ord("A")][3:]
        midpoint = sum(sample["interval"]) / 2
        position = midpoint / sample["duration_seconds"]
        key = (sample["dataset"], phase)
        values[key].append(position)
        videos[key].add(sample["video_id"])

    datasets = defaultdict(dict)
    for (dataset, phase), positions in sorted(values.items()):
        median = statistics.median(positions)
        datasets[dataset][phase] = {
            "count": len(positions),
            "support_videos": len(videos[(dataset, phase)]),
            "median_position": round(median, 8),
            "mad": round(statistics.median(abs(value - median) for value in positions), 8),
        }
    return {
        "version": 1,
        "source": {
            "manifests": sources,
            "surgical_phase_samples": len(selected),
            "unique_videos": len({sample["video_id"] for sample in selected}),
        },
        "datasets": dict(datasets),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--manifest", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    ids = []
    for path in args.manifest:
        ids.extend(_manifest_ids(path))
    if len(ids) != len(set(ids)):
        raise ValueError("Calibration manifests contain duplicate sample IDs")
    metadata = resolve_metadata(args.data_root, args.metadata_path)
    value = build_calibration(
        load_dataset(metadata), ids, [str(path) for path in args.manifest]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, value)
    print(json.dumps(value["source"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
