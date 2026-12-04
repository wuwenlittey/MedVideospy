"""Build reusable indexes for the selected MedVidBench frame sequences."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.medvidbench.image_sequence import ImageSequenceReader
from benchmark.medvidbench.index import create_index, sequence_key
from benchmark.medvidbench.run import load_dataset, resolve_dataset, select_indices
from config.videospy import build_config
from videospy.index.batch import add_build_arguments, build_indexes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_build_arguments(parser)
    parser.add_argument("--metadata-path", default=None)
    parser.add_argument("--frame-root", default=None)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    return args


def main(argv=None):
    args = parse_args(argv)
    dataset_name, metadata_path, frame_root = resolve_dataset(args)
    dataset = load_dataset(metadata_path)
    selected = select_indices(len(dataset), args.mode, args.sample_manifest)
    unique = {}
    for i in selected:
        unique.setdefault(sequence_key(dataset[i]), i)
    items = list(unique.values())
    config = build_config(args, config_paths=[Path(path) for path in args.config_paths])
    index_config = {**config["tools"]["semantic_search"], "benchmark": "medvidbench"}
    print(f"MedVidBench indexing: dataset={dataset_name}, mode={args.mode}, "
          f"questions={len(selected)}, sequences={len(items)}, workers={args.workers}", flush=True)

    def make_index(i, get_client):
        sample = dataset[i]
        reader = ImageSequenceReader(
            sample["video"], float(sample["metadata"]["fps"]), frame_root,
            rc_info=sample.get("RC_info") if sample.get("is_RC") else None,
        )
        return create_index(index_config, reader, sample["metadata"].get("video_id", f"sample_{i}"),
                            client_factory=get_client)

    return build_indexes(items, make_index, index_config,
                         workers=args.workers, force=args.force, label="MedVidBench")


if __name__ == "__main__":
    raise SystemExit(main())
