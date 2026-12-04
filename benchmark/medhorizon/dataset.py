"""Read the released, video-level MedHorizon JSONL without opening videos."""

import json
import re
from pathlib import Path


DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data/MedHorizon"
GROUP_FIELDS = (
    "task_id", "task_name", "task_class", "category", "dataset",
    "organ", "scene_type", "duration_tier",
)
CAPABILITY_KINDS = {
    "PR": frozenset({"surgical_phase", "ultrasound_contraction"}),
    "SD": frozenset({"surgical_step"}),
    "RL": frozenset({"gi_region"}),
    "BPQ": frozenset({"bpq"}),
    "LLS": frozenset({"largest_lesion"}),
    "site": frozenset({"lesion_site"}),
    "Hist": frozenset({"lesion_histology"}),
    "size": frozenset({"lesion_size"}),
    "IR": frozenset({"instrument_onset"}),
    "WR": frozenset({"m11_rank_after", "m11_instrument_coverage"}),
    "RSR": frozenset({"m11_primary_step"}),
    "CPR": frozenset({"m11_count", "m11_fraction"}),
    "LA": frozenset({"lesion_distribution"}),
}
KIND_CAPABILITIES = {
    kind: capability
    for capability, kinds in CAPABILITY_KINDS.items()
    for kind in kinds
}


def infer_capability(qa: dict) -> str:
    """Map the released rewrite kind to the established 13 capabilities."""
    kind = qa.get("natural_rewrite_v1_kind")
    try:
        return KIND_CAPABILITIES[kind]
    except KeyError as error:
        raise ValueError(f"Unknown MedHorizon natural_rewrite_v1_kind: {kind!r}") from error


def resolve_metadata(data_root: Path, metadata_path: str | None = None) -> Path:
    if metadata_path:
        return Path(metadata_path).expanduser().resolve()
    for root in (data_root, data_root / "DBD123_MedHorizon"):
        path = root / "medhorizon_test.jsonl"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"medhorizon_test.jsonl not found under {data_root}")


_TIME_RANGE = re.compile(
    r"\b(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:to|and|[-–])\s*(\d{1,2}:\d{2}(?::\d{2})?)\b"
)


def question_interval(question: str) -> list[float] | None:
    """Resolve the interval a question states, in seconds.

    Questions give timestamps as HH:MM:SS, and models mis-convert them often
    enough that the interval is resolved here rather than by the Agent. The
    interval is a list so it survives the JSON round trip through run.json.
    """
    from videospy.utils import parse_video_timestamp

    match = _TIME_RANGE.search(question)
    if match is None:
        return None
    try:
        start = parse_video_timestamp(match.group(1))
        end = parse_video_timestamp(match.group(2))
    except ValueError:
        return None
    return [start, end] if 0 <= start < end else None


def load_dataset(metadata_path: Path) -> list[dict]:
    samples = []
    seen = set()
    with metadata_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            video = json.loads(line)
            for qa in video["qa"]:
                uid = str(qa["uid"])
                if uid in seen:
                    raise ValueError(f"Duplicate MedHorizon UID: {uid}")
                seen.add(uid)
                options = qa["options"]
                if (not isinstance(options, list) or len(options) != 4
                        or any(not isinstance(option, str) or not option.startswith(f"{label}. ")
                               for label, option in zip("ABCD", options))):
                    raise ValueError(f"UID {uid}: expected four labelled options A. through D.")
                if qa["answer"] not in tuple("ABCD"):
                    raise ValueError(f"UID {uid}: invalid reference answer")
                samples.append({
                    "uid": uid,
                    "video_id": str(video["key"]),
                    "video_path": video["video_path"],
                    "duration_seconds": float(video.get("duration_seconds") or 0.0),
                    "question": qa["question"],
                    "options": options,
                    "answer": qa["answer"],
                    "question_types": qa.get("question_type", []),
                    "capability": infer_capability(qa),
                    "capability_kind": qa.get("natural_rewrite_v1_kind"),
                    "interval": question_interval(qa["question"]),
                    **{field: qa.get(field, video.get(field, "unknown"))
                       for field in GROUP_FIELDS},
                })
    if not samples:
        raise ValueError("MedHorizon annotations contain no questions")
    return samples


def build_question(sample: dict) -> str:
    # Without a stated interval the prompt is byte-identical to the plain form,
    # so questions that carry no timestamp stay comparable across runs.
    prompt = (
        "Answer the multiple-choice question based on the medical video.\n\n"
        + sample["question"] + "\n" + "\n".join(sample["options"])
    )
    interval = sample.get("interval")
    if interval is not None:
        start, end = interval
        prompt += (
            f"\n\nQuestion interval: {start:.2f} to {end:.2f} seconds from the "
            "start of the video. Inspect this interval instead of converting "
            "timestamps yourself."
        )
    return (
        prompt
        + "\n\nOutput requirement: Return exactly one uppercase option letter: "
        "A, B, C, or D. Do not include explanations or any other text."
    )


def write_json(path: Path, value) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def load_records(path: Path) -> dict[str, dict]:
    """The latest attempt for each UID wins; tolerate an interrupted final append."""
    if not path.exists():
        return {}
    records = {}
    lines = path.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                break
            raise
        records[str(record["sample_key"])] = record
    return records
