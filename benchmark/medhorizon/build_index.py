"""Build reusable multimodal indexes for the selected MedHorizon videos."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.medhorizon.dataset import DEFAULT_DATA_ROOT, load_dataset, resolve_metadata
from benchmark.medhorizon.run import positive_int, select_samples
from config.videospy import build_config
from videospy.index.batch import add_build_arguments, build_indexes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path", default=None)
    parser.add_argument("--video-dir", type=Path, help="Root for relative video_path; defaults to annotation directory.")
    parser.add_argument("--capabilities", nargs="+", help="Select routing capabilities, e.g. PR IR.")
    parser.add_argument("--task-ids", nargs="+", help="Select task IDs, e.g. C1 M1.")
    parser.add_argument("--datasets", nargs="+", help="Select source subsets, e.g. tmvp real_colon.")
    parser.add_argument("--limit", type=positive_int, help="Limit questions after filtering and mode-based stride sampling.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect selection without opening videos or building indexes.")
    add_build_arguments(parser)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    return args


def main(argv=None):
    args = parse_args(argv)
    metadata_path = resolve_metadata(args.data_root.expanduser(), args.metadata_path)
    samples = select_samples(load_dataset(metadata_path), args)
    # Filenames and keys can overlap across source subsets; retain the full path.
    video_paths = list(dict.fromkeys(sample["video_path"] for sample in samples))
    video_dir = (args.video_dir or metadata_path.parent).expanduser().resolve()
    print(f"MedHorizon indexing: mode={args.mode}, questions={len(samples)}, "
          f"videos={len(video_paths)}, workers={args.workers}", flush=True)
    if args.dry_run:
        print(f"Video directory: {video_dir}", flush=True)
        return 0

    config = build_config(args, config_paths=[Path(path) for path in args.config_paths])
    index_config = {**config["tools"]["semantic_search"], "benchmark": "medhorizon"}

    from decord import VideoReader
    from videospy.index.store import VideoIndex

    def make_index(relative_path, get_client):
        video_path = video_dir / relative_path
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        return VideoIndex(
            index_config, str(video_path), [], VideoReader(str(video_path)),
            client_factory=get_client,
        )

    return build_indexes(video_paths, make_index, index_config,
                         workers=args.workers, force=args.force, label="MedHorizon")


if __name__ == "__main__":
    raise SystemExit(main())
