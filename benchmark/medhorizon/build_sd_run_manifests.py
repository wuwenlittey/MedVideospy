"""Build two deterministic, disjoint manifests covering all SD questions."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    load_dataset,
    resolve_metadata,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments/test/medhorizon"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata_path = resolve_metadata(args.data_root.expanduser(), args.metadata_path)
    uids = [sample["uid"] for sample in load_dataset(metadata_path)
            if sample["capability"] == "SD"]
    parts = (uids[::2], uids[1::2])
    if set(parts[0]) & set(parts[1]) or len(parts[0]) + len(parts[1]) != len(uids):
        raise RuntimeError("SD split is not disjoint and exhaustive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, part in enumerate(parts, start=1):
        path = args.output_dir / f"sd_time_visual_crossfit_part{index}.json"
        write_json(path, part)
        print(f"{path}: {len(part)} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
