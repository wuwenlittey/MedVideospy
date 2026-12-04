"""Run VideoSpy or VideoSeek on MedHorizon, without other benchmark adapters."""

import argparse
import copy
import json
import sys
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from videospy.core.answers import normalize_answer
from benchmark.sampling import get_sampling_stride
from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    build_question,
    load_dataset,
    load_records,
    resolve_metadata,
    write_json,
)
from benchmark.medhorizon.evaluate import write_evaluation
from benchmark.medhorizon.utils import (
    attach_task_metrics,
    create_run_dir,
    get_agent_model_name,
    is_completed_record,
    tee_output,
    write_trajectory,
)

SPECIALIZED_ROUTING_CONFIG = Path(__file__).with_name("routing.yml")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("videospy", "videoseek"), default="videospy")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path", default=None)
    parser.add_argument("--video-dir", type=Path, help="Root for relative video_path; defaults to annotation directory.")
    parser.add_argument("--mode", choices=("full", "lite", "debug"), default="full")
    parser.add_argument("--sample-manifest", default=None, help="JSON sample IDs to select before mode-based stride sampling.")
    parser.add_argument("--limit", type=positive_int, help="Limit questions after filtering and mode-based stride sampling.")
    parser.add_argument("--task-ids", nargs="+", help="Select task IDs, e.g. C1 M1.")
    parser.add_argument("--capabilities", nargs="+", help="Select routing capabilities, e.g. PR IR.")
    parser.add_argument("--datasets", nargs="+", help="Select source subsets, e.g. tmvp real_colon.")
    parser.add_argument(
        "--specialized-routes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable MedHorizon capability-specialized routes (default: enabled). "
            "Use --no-specialized-routes for the plain VideoSpy baseline."
        ),
    )
    parser.add_argument("--workers", type=positive_int, default=2)
    parser.add_argument("--run-dir", type=Path, help="Explicit output directory; resume if it already contains run.json.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--dry-run", action="store_true", help="Inspect annotations without videos, model calls or output files.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--config", dest="config_paths", action="append", default=[])
    parser.add_argument("--enabled-tools", nargs="*", default=None,
                        choices=("overview", "semantic_overview", "clip_skim", "frame_inspect", "semantic_search"))
    for name in ("model-name", "api-base", "api-key", "api-version", "evolution-db", "evolution-version"):
        parser.add_argument(f"--{name}", default=None)
    for name in ("evolved-skill", "evolved-memory", "evolved-hyperparameter"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=None)
    for name in ("seed", "max-tokens", "max-completion-tokens", "max-steps"):
        parser.add_argument(f"--{name}", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    return parser.parse_args(argv)


def select_samples(samples: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.sample_manifest:
        values = json.loads(Path(args.sample_manifest).expanduser().read_text(encoding="utf-8"))
        if isinstance(values, dict):
            values = values.get("sample_ids", values.get("uids"))
        if not isinstance(values, list):
            raise ValueError("MedHorizon sample manifest must be a JSON list of sample IDs")
        selected_uids = [str(uid) for uid in values]
        if len(set(selected_uids)) != len(selected_uids):
            raise ValueError("Duplicate MedHorizon sample IDs in manifest")
        by_uid = {sample["uid"]: sample for sample in samples}
        unknown = set(selected_uids) - by_uid.keys()
        if unknown:
            raise ValueError(f"Unknown MedHorizon sample IDs: {sorted(unknown)}")
        samples = [by_uid[uid] for uid in selected_uids]
    for field, selected in (("task_id", args.task_ids), ("dataset", args.datasets), ("capability", args.capabilities)):
        if selected:
            unknown = set(selected) - {sample[field] for sample in samples}
            if unknown:
                raise ValueError(f"Unknown {field}: {sorted(unknown)}")
    samples = [sample for sample in samples
               if (not args.task_ids or sample["task_id"] in args.task_ids)
               and (not args.datasets or sample["dataset"] in args.datasets)
               and (not args.capabilities or sample["capability"] in args.capabilities)]
    samples = samples[::get_sampling_stride("medhorizon", args.mode)][:args.limit]
    if not samples:
        raise ValueError("No questions match the selected filters")
    return samples


def build_agent_config(args: argparse.Namespace) -> dict:
    if args.agent == "videospy":
        from config.videospy import build_config

        config_paths = []
        if args.specialized_routes:
            config_paths.append(SPECIALIZED_ROUTING_CONFIG)
        config_paths.extend(Path(path) for path in args.config_paths)
        config = build_config(args, config_paths=config_paths)
        config["tools"]["semantic_search"]["benchmark"] = "medhorizon"
        return config
    if (args.enabled_tools is not None or args.evolution_db or args.evolution_version
            or any(getattr(args, f"evolved_{name}") is not None for name in ("skill", "memory", "hyperparameter"))):
        raise ValueError("Tool overrides and evolution arguments require --agent videospy")
    if len(args.config_paths) > 1:
        raise ValueError("VideoSeek supports at most one --config")
    from config.videoseek import general_config, init_config, load_config, prompts_config

    base = load_config(Path(args.config_paths[0]).expanduser()) if args.config_paths else general_config
    config = copy.deepcopy(base)
    config.update(copy.deepcopy(prompts_config))
    return init_config(config, args)


def safe_config(value):
    if isinstance(value, dict):
        return {key: "<redacted>" if any(part in key.lower() for part in ("api_key", "secret", "password"))
                else safe_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_config(item) for item in value]
    return value


def selected_route(sample: dict, config: dict, agent: str) -> str:
    """Return the deterministic route selected for a MedHorizon sample."""
    if agent != "videospy" or not config.get("medhorizon_routing", {}).get("enabled", False):
        return "base"
    from benchmark.medhorizon.router import route_sample

    return route_sample(sample, config.get("medhorizon_routing"))


def run_sample(sample: dict, args: argparse.Namespace, config: dict,
               agent_class, video_dir: Path, run_dir: Path) -> tuple[dict, dict | None, str | None]:
    started = perf_counter()
    agent = None
    trajectory = None
    error_traceback = None
    record = {
        "sample_key": sample["uid"], "video_id": sample["video_id"],
        "video_path": sample["video_path"], "question_types": sample["question_types"],
        "capability": sample["capability"], "task_id": sample["task_id"],
        "answer": sample["answer"], "prediction": "",
        "route": selected_route(sample, config, args.agent),
    }
    try:
        # Use the released path, not key + '.mp4': keys differ from filenames.
        resolved_video_path = sample["video_path"]
        video_map_entry = None
        routing_options = config.get("medhorizon_routing", {})
        if (args.agent == "videospy"
                and routing_options.get("resolve_sbp_video_map", False)):
            from videospy.sd_hierarchical import resolve_video_path

            resolved_video_path, video_map_entry = resolve_video_path(
                video_id=sample["video_id"],
                original_video_path=sample["video_path"],
                options=config.get("agent", {}).get("sd_hierarchical", {}),
            )
        video_path = video_dir / resolved_video_path
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if resolved_video_path != sample["video_path"]:
            record["resolved_video_path"] = resolved_video_path
            record["video_map"] = video_map_entry
        task_config = copy.deepcopy(config)
        if args.agent == "videospy":
            from benchmark.medhorizon.router import apply_route

            apply_route(task_config, record["route"])
            task_config.setdefault("_runtime", {})["task_types"] = [sample["capability"], *sample["question_types"]]
            task_config["_runtime"]["question_interval"] = sample.get("interval")
            task_config["_runtime"]["dataset"] = sample.get("dataset")
            task_config["_runtime"]["capability_kind"] = sample.get("capability_kind")
            task_config["_runtime"]["answer_options"] = list(sample.get("options") or [])
            task_config["_runtime"]["question"] = sample.get("question")
            task_config["_runtime"]["declared_duration_seconds"] = sample.get("duration_seconds")
            task_config["_runtime"]["video_id"] = sample.get("video_id")
            task_config["_runtime"]["selected_route"] = record["route"]
        agent = agent_class(
            config=task_config, video_path=str(video_path), subtitle_path=None,
            output_dir=str(run_dir), verbose=args.verbose,
            tools=task_config["tools"]["enabled"] if args.agent == "videospy" else task_config["tools"],
        )
        if args.agent == "videospy":
            from videospy.evolving.common.memory_scope import source_context

            agent.task_types = [sample["capability"], *sample["question_types"]]
            agent.task_type = "|".join(agent.task_types)
            agent.memory_context = {
                **source_context("medhorizon", sample["video_path"]),
                "sample_id": sample["uid"], "query": sample["question"],
                "procedure": sample["dataset"],
            }
        trajectory = agent.run(build_question(sample)).to_dict()
        record["raw_prediction"] = trajectory.get("final_answer", "")
        record["prediction"] = normalize_answer(record["raw_prediction"])
        record["status"] = "success" if record["prediction"] else "failed"
        if not record["prediction"]:
            record["failure_reason"] = "invalid_answer"
    except Exception as error:
        record.update(status="error", prediction="", error=f"{type(error).__name__}: {error}")
        error_traceback = traceback.format_exc()
        snapshot = getattr(agent, "_trajectory", None)
        if callable(snapshot) and getattr(agent, "question", None) == build_question(sample):
            trajectory = snapshot(agent.last_run_rounds, getattr(error, "finish_reason", "error")).to_dict()
    attach_task_metrics(record, agent, trajectory, perf_counter() - started)
    return record, trajectory, error_traceback


def repair_interrupted_append(path: Path) -> None:
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        last_start = data.rfind(b"\n") + 1
        try:
            json.loads(data[last_start:])
        except (json.JSONDecodeError, UnicodeDecodeError):
            path.write_bytes(data[:last_start])
        else:
            with path.open("ab") as file:
                file.write(b"\n")


def run_benchmark(args: argparse.Namespace, agent_class=None) -> int:
    metadata_path = resolve_metadata(args.data_root.expanduser(), args.metadata_path)
    samples = select_samples(load_dataset(metadata_path), args)
    video_dir = (args.video_dir or metadata_path.parent).expanduser().resolve()
    if args.dry_run:
        print(json.dumps({
            "metadata_path": str(metadata_path), "video_dir": str(video_dir),
            "questions": len(samples), "videos": len({s["video_path"] for s in samples}),
            "by_task_id": dict(Counter(s["task_id"] for s in samples)),
            "by_dataset": dict(Counter(s["dataset"] for s in samples)),
            "example_video_path": str(video_dir / samples[0]["video_path"]),
            "example_prompt": build_question(samples[0]),
        }, ensure_ascii=False, indent=2))
        return 0
    config = build_agent_config(args)
    run_dir = create_run_dir(
        "medhorizon", args.mode, args.output_dir, args.run_dir,
        args.agent, get_agent_model_name(config, args.agent),
    )
    manifest = {
        "dataset": "medhorizon", "agent": args.agent, "mode": args.mode,
        "metadata_path": str(metadata_path), "video_dir": str(video_dir),
        "sample_keys": [sample["uid"] for sample in samples],
        "samples": samples, "agent_config": safe_config(config),
    }
    manifest_path = run_dir / "run.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        comparable = copy.deepcopy(manifest)
        for value in (existing, comparable):
            value.get("agent_config", {}).get("_evolution", {}).pop("database_sha256", None)
        if existing != comparable:
            raise ValueError("Run configuration or selected samples changed. Use a new --run-dir.")
    else:
        if any(path.name != "trajectories" or any(path.iterdir()) for path in run_dir.iterdir()):
            raise ValueError("Output directory is not empty and has no run.json")
        write_json(manifest_path, manifest)
    progress_stream = sys.stderr
    with tee_output(run_dir / "run.log"):
        try:
            return _execute_benchmark(args, agent_class, config, video_dir, run_dir,
                                      samples, manifest, progress_stream)
        except Exception:
            traceback.print_exc()
            raise


def _execute_benchmark(args, agent_class, config, video_dir, run_dir,
                       samples, manifest, progress_stream) -> int:
    records_path = run_dir / "records.jsonl"
    repair_interrupted_append(records_path)
    latest = load_records(records_path)
    pending = [sample for sample in samples
               if not is_completed_record(latest.get(sample["uid"], {}))]
    if pending and agent_class is None:
        if args.agent == "videospy":
            from videospy.agent import VideoSpyAgent
            agent_class = VideoSpyAgent
        else:
            from videoseek.agent import VideoSeekAgent
            agent_class = VideoSeekAgent
    print(f"Starting MedHorizon: agent={args.agent}, mode={args.mode}, samples={len(samples)}, "
          f"pending={len(pending)}, workers={args.workers}, verbose={args.verbose}", flush=True)
    print(f"Log file: {run_dir / 'run.log'}", flush=True)
    with tqdm(total=len(samples), initial=len(samples) - len(pending),
              desc=f"MedHorizon {args.mode}", dynamic_ncols=True,
              file=progress_stream, unit="question") as progress, \
            ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_sample, sample, args, config, agent_class,
                                   video_dir, run_dir) for sample in pending}
        for future in as_completed(futures):
            futures.remove(future)
            record, trajectory, error_traceback = future.result()
            if error_traceback:
                print(error_traceback, file=sys.stderr, end="")
            if trajectory is not None:
                record["trajectory"] = write_trajectory(run_dir, record["sample_key"], trajectory)
            with records_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            latest[record["sample_key"]] = record
            progress.update(1)
            progress.set_postfix_str(f"uid={record['sample_key']} {record['status']}")
            print(f"Sample {record['sample_key']}: {record['status']}, "
                  f"rounds={record['agent_rounds']}, tokens={record['token_usage']['total_tokens']}, "
                  f"elapsed={record['elapsed_seconds']:.3f}s", flush=True)
            del trajectory, future
    write_json(run_dir / "predictions.json", {s["uid"]: latest[s["uid"]]["prediction"] for s in samples})
    metrics = write_evaluation(run_dir, samples, latest, manifest)
    overall = metrics["overall"]
    print(f"Accuracy: {overall['correct']}/{overall['total']} = {overall['accuracy']:.4f}; "
          f"unanswered: {overall['unanswered']}. Report: {run_dir / 'report.md'}")
    return int(overall["unanswered"] == overall["total"])


def main(argv: list[str] | None = None) -> int:
    return run_benchmark(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
