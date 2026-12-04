"""Resolve locally misnumbered MultiBypass SBP files by video duration."""

from __future__ import annotations

import argparse
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decord import VideoReader
from scipy.optimize import linear_sum_assignment

from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    load_dataset,
    resolve_metadata,
    write_json,
)


DEFAULT_OUTPUT = Path(__file__).with_name("assets") / "sd_sbp_video_map.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args(argv)


def video_duration(path: Path) -> float:
    reader = VideoReader(str(path))
    return (len(reader) - 1) / reader.get_avg_fps()


def build_map(samples: list[dict], video_dir: Path, workers: int) -> dict:
    by_video = {}
    for sample in samples:
        if (sample["dataset"] == "multibypass"
                and Path(sample["video_path"]).stem.startswith("SBP")):
            by_video[sample["video_id"]] = sample
    files = sorted((video_dir / "multibypass").glob("SBP*.mp4"))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        durations = dict(zip(files, executor.map(video_duration, files)))

    metadata = sorted(by_video.values(), key=lambda sample: sample["video_id"])
    costs = [
        [abs(sample["duration_seconds"] - durations[path]) for path in files]
        for sample in metadata
    ]
    row_indices, column_indices = linear_sum_assignment(costs)
    mappings = {}
    errors = []
    for row, column in zip(row_indices, column_indices):
        sample = metadata[row]
        path = files[column]
        error = costs[row][column]
        errors.append(error)
        mappings[sample["video_id"]] = {
            "original_video_path": sample["video_path"],
            "resolved_video_path": f"multibypass/{path.name}",
            "declared_duration_seconds": sample["duration_seconds"],
            "actual_duration_seconds": durations[path],
            "duration_error_seconds": error,
        }
    if statistics.median(errors) > 5 or max(errors) > 120:
        raise ValueError(
            "SBP duration matching is too ambiguous: "
            f"median={statistics.median(errors):.3f}s max={max(errors):.3f}s"
        )
    return {
        "version": 1,
        "method": "global_minimum_absolute_duration_sbp_only",
        "metadata_videos": len(metadata),
        "candidate_files": len(files),
        "median_duration_error_seconds": statistics.median(errors),
        "max_duration_error_seconds": max(errors),
        "mappings": mappings,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata_path = resolve_metadata(args.data_root.expanduser(), args.metadata_path)
    video_dir = (args.video_dir or metadata_path.parent).expanduser().resolve()
    value = build_map(load_dataset(metadata_path), video_dir, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, value)
    print(
        f"Wrote {len(value['mappings'])} SBP mappings to {args.output}; "
        f"median error={value['median_duration_error_seconds']:.3f}s, "
        f"max error={value['max_duration_error_seconds']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
