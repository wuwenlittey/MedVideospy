"""Local run helpers following LVBench output and resume conventions."""

import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from videospy.utils import append_commit_id, sanitize_run_name_segment

from .dataset import write_json


def get_agent_model_name(config: dict, agent_name: str) -> str:
    if agent_name == "videospy":
        return str(config["agent"]["model"].get("model_name", ""))
    return str(config.get("model_name", ""))


def create_run_dir(
    dataset_name: str,
    mode: str,
    output_dir: str,
    run_dir: str | None,
    agent_name: str = "videoseek",
    model_name: str = "",
) -> Path:
    if run_dir is not None:
        path = Path(run_dir).expanduser().resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_segment = sanitize_run_name_segment(model_name)
        base_run_name = (
            f"{mode}_{model_segment}_{timestamp}"
            if model_segment
            else f"{mode}_{timestamp}"
        )
        run_name = (
            append_commit_id(base_run_name)
            if agent_name == "videospy"
            else base_run_name
        )
        path = (
            Path(output_dir).expanduser().resolve()
            / agent_name
            / dataset_name
            / run_name
        )
    path.mkdir(parents=True, exist_ok=True)
    (path / "trajectories").mkdir(exist_ok=True)
    return path


def has_task_metrics(record: dict) -> bool:
    return all(
        key in record for key in ("agent_rounds", "token_usage", "elapsed_seconds")
    )


def is_completed_record(record: dict) -> bool:
    # Invalid output is a completed attempt, but remains a failed sample.
    return has_task_metrics(record) and (
        record.get("status") == "success"
        or (record.get("status") == "failed" and record.get("failure_reason") == "invalid_answer")
    )


def attach_task_metrics(
    record: dict,
    agent,
    trajectory: dict | None,
    elapsed_seconds: float,
) -> None:
    from benchmark.evolution_diagnostics import attach_evolution_usage
    attach_evolution_usage(record, trajectory, getattr(agent, 'config', {}) or {})
    fallback_rounds = 0
    if trajectory is not None:
        fallback_rounds = trajectory.get(
            "total_steps",
            len(trajectory.get("steps", [])),
        )
    empty_token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
        "calls_without_usage": 0,
    }
    record["agent_rounds"] = getattr(agent, "last_run_rounds", fallback_rounds)
    token_usage = empty_token_usage.copy()
    token_usage.update(getattr(agent, "last_run_token_usage", {}) or {})
    record["token_usage"] = token_usage
    record["elapsed_seconds"] = round(elapsed_seconds, 3)


def aggregate_task_metrics(
    selected_keys: list[str], latest_records: dict[str, dict]
) -> dict:
    records = [
        latest_records[str(key)]
        for key in selected_keys
        if has_task_metrics(latest_records.get(str(key), {}))
    ]
    measured_tasks = len(records)
    token_fields = (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "llm_calls",
        "calls_without_usage",
    )
    token_totals = {
        field: sum(record["token_usage"].get(field, 0) for record in records)
        for field in token_fields
    }
    total_rounds = sum(record["agent_rounds"] for record in records)
    total_elapsed = round(sum(record["elapsed_seconds"] for record in records), 3)
    return {
        "measured_tasks": measured_tasks,
        "agent_rounds": {
            "total": total_rounds,
            "average": total_rounds / measured_tasks if measured_tasks else 0.0,
        },
        "token_usage": token_totals,
        "elapsed_seconds": {
            "total": total_elapsed,
            "average": total_elapsed / measured_tasks if measured_tasks else 0.0,
        },
    }


class _TeeStream:
    def __init__(self, console, log_file):
        self.console = console
        self.log_file = log_file

    def write(self, text):
        self.console.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self):
        self.console.flush()
        self.log_file.flush()

    def isatty(self):
        return self.console.isatty()

    def fileno(self):
        return self.console.fileno()

    @property
    def encoding(self):
        return self.console.encoding


@contextmanager
def tee_output(path: Path):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with path.open("a", encoding="utf-8", buffering=1) as log_file:
        sys.stdout = _TeeStream(original_stdout, log_file)
        sys.stderr = _TeeStream(original_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr


def write_markdown_table(
    path: Path,
    title: str,
    columns: list[str],
    rows: list[list[object]],
    notes: list[str] | None = None,
) -> None:
    def escape(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", "<br>")

    lines = [
        f"# {title}",
        "",
        f"| {' | '.join(map(escape, columns))} |",
        f"| {' | '.join('---' for _ in columns)} |",
    ]
    lines.extend(f"| {' | '.join(map(escape, row))} |" for row in rows)
    if notes:
        lines.extend(["", *notes])
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def write_trajectory(run_dir: Path, sample_key: str, trajectory: dict) -> str:
    filename = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in str(sample_key)
    )
    relative_path = Path("trajectories") / f"{filename}.json"
    write_json(run_dir / relative_path, trajectory)
    return str(relative_path)
