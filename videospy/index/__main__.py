import argparse
from pathlib import Path
import time


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m videospy.index")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build or reuse a multimodal video index.")
    build.add_argument("--video_path", required=True)
    build.add_argument("--subtitle_path", default=None)
    build.add_argument("--config", dest="config_paths", action="append", default=[])
    build.add_argument("--force", action="store_true")
    build.add_argument("--benchmark", help="Benchmark cache namespace (defaults to config or custom).")
    args = parser.parse_args(argv)

    from config.videospy import build_config
    from decord import VideoReader
    from videospy.utils import load_subtitles
    from .store import VideoIndex

    config = build_config(args, config_paths=[Path(path) for path in args.config_paths])
    if args.benchmark is not None:
        config["tools"]["semantic_search"]["benchmark"] = args.benchmark
    video_path = str(Path(args.video_path).expanduser().resolve())
    subtitle_path = str(Path(args.subtitle_path).expanduser()) if args.subtitle_path else None
    index = VideoIndex(
        config["tools"]["semantic_search"], video_path,
        load_subtitles(subtitle_path), VideoReader(video_path),
    )
    started = time.perf_counter()
    database = index.ensure(force=args.force, progress=True)
    print(f"Index ready: {index.path.resolve()}")
    print(f"Clips: {len(database)}; elapsed: {time.perf_counter() - started:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
