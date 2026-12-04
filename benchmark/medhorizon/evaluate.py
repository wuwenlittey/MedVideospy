"""Local option accuracy, with missing and failed predictions counted as wrong."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from videospy.core.answers import normalize_answer

from benchmark.evolution_diagnostics import aggregate_evolution_usage, evolution_usage_notes
from benchmark.medhorizon.dataset import (
    DEFAULT_DATA_ROOT,
    GROUP_FIELDS,
    load_dataset,
    load_records,
    resolve_metadata,
    write_json,
)
from benchmark.medhorizon.utils import aggregate_task_metrics, get_agent_model_name, write_markdown_table


def compute_metrics(samples: list[dict], records: dict[str, dict]) -> dict:
    overall = {"correct": 0, "total": 0, "answered": 0}
    groups = {field: {} for field in GROUP_FIELDS}
    for sample in samples:
        record = records.get(sample["uid"], {})
        prediction = normalize_answer(record.get("prediction", ""))
        answered = record.get("status", "success") == "success" and bool(prediction)
        correct = answered and prediction == sample["answer"]
        buckets = [overall]
        for field in GROUP_FIELDS:
            buckets.append(groups[field].setdefault(
                sample[field], {"correct": 0, "total": 0, "answered": 0}
            ))
        for bucket in buckets:
            bucket["total"] += 1
            bucket["correct"] += int(correct)
            bucket["answered"] += int(answered)
    for bucket in [overall] + [b for group in groups.values() for b in group.values()]:
        bucket["accuracy"] = bucket["correct"] / bucket["total"] if bucket["total"] else 0.0
        bucket["unanswered"] = bucket["total"] - bucket["answered"]
    return {"overall": overall, **{f"by_{field}": dict(sorted(group.items()))
                                  for field, group in groups.items()}}


def write_evaluation(run_dir: Path, samples: list[dict], records: dict[str, dict], manifest: dict) -> dict:
    metrics = compute_metrics(samples, records)
    rows = []
    agent_name = manifest["agent"]
    model_name = get_agent_model_name(manifest["agent_config"], agent_name)
    for group, values in metrics.items():
        for label, score in ({"Overall": values} if group == "overall" else values).items():
            selected = samples if group == "overall" else [
                sample for sample in samples if sample[group.removeprefix("by_")] == label
            ]
            statistics = aggregate_task_metrics([sample["uid"] for sample in selected], records)
            measured = statistics["measured_tasks"]
            average_tokens = statistics["token_usage"]["total_tokens"] / measured if measured else 0.0
            rows.append([
                label if group == "overall" else f"{group.removeprefix('by_')}: {label}",
                agent_name, manifest["mode"], model_name,
                f"{score['answered']}/{score['total']}", f"{score['accuracy'] * 100:.1f}",
                f"{statistics['agent_rounds']['average']:.1f}", f"{average_tokens:.1f}",
                f"{statistics['elapsed_seconds']['average']:.2f}",
            ])
    keys = [sample["uid"] for sample in samples]
    metrics["run_statistics"] = aggregate_task_metrics(keys, records)
    metrics["evolution_usage"] = aggregate_evolution_usage(keys, records)
    write_json(run_dir / "metrics.json", metrics)
    write_markdown_table(
        run_dir / "report.md", "MedHorizon Run Report",
        ["Task", "Agent", "Mode", "Model", "Completed", "Accuracy (%)",
         "Avg. rounds", "Avg. tokens", "Avg. time (s)"], rows,
        notes=["Accuracy is question-weighted. Missing, failed and invalid answers count as wrong.",
               "", *evolution_usage_notes(metrics["evolution_usage"])],
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="Evaluate the selected samples of a saved run.")
    source.add_argument("--predictions", type=Path, help='JSON object {"uid": "A", ...}; evaluate all annotations.')
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--metadata-path", default=None)
    args = parser.parse_args(argv)
    if args.run_dir:
        manifest = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
        if manifest["dataset"] != "medhorizon":
            raise ValueError("Expected a MedHorizon run")
        samples = manifest["samples"]
        metrics = write_evaluation(args.run_dir, samples, load_records(args.run_dir / "records.jsonl"), manifest)
    else:
        samples = load_dataset(resolve_metadata(args.data_root.expanduser(), args.metadata_path))
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
        if not isinstance(predictions, dict) or any(not isinstance(v, str) for v in predictions.values()):
            raise ValueError('Predictions must be a JSON object mapping UIDs to answer strings')
        unknown = predictions.keys() - {sample["uid"] for sample in samples}
        if unknown:
            raise ValueError(f"Unknown prediction UIDs: {sorted(unknown)}")
        metrics = compute_metrics(samples, {uid: {"prediction": value} for uid, value in predictions.items()})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
