"""First leakage-free MedVidBench router and prior prompt adapter."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path


DEFAULT_PRIOR_PATH = Path(__file__).with_name("assets") / "prior20_seed42.json"

ROUTES = {
    "tal": "temporal_prior",
    "next_action": "temporal_prior",
    "dense_captioning": "temporal_prior",
    "stg": "spatial_prior",
    "region_caption": "spatial_prior",
    "cvs_assessment": "refine",
    "skill_assessment": "base",
    "video_summary": "base",
}


def task_key(qa_type: str) -> str:
    for prefix in ("dense_captioning", "region_caption", "video_summary"):
        if qa_type.startswith(prefix):
            return prefix
    return qa_type


def route_sample(sample: dict) -> str:
    return ROUTES.get(task_key(str(sample.get("qa_type", ""))), "base")


def apply_route(config: dict, route: str) -> dict:
    if route not in {"base", "refine", "temporal_prior", "spatial_prior"}:
        raise ValueError(f"Unknown MedVidBench route: {route}")
    settings = config.setdefault("tools", {}).setdefault("clip_skim", {})
    if route == "refine":
        settings["refinement"] = {
            "high_resolution": True,
            "temporal_fill": True,
            "high_resolution_frames": 4,
            "temporal_frames": 4,
            "max_clips_per_question": 1,
        }
    else:
        settings["refinement"] = {
            "high_resolution": False,
            "temporal_fill": False,
        }
    return config


@lru_cache(maxsize=4)
def load_prior(path: str) -> dict:
    prior_path = Path(path).expanduser()
    if not prior_path.is_absolute() and not prior_path.is_file():
        prior_path = Path(__file__).resolve().parents[2] / prior_path
    value = json.loads(prior_path.resolve().read_text(encoding="utf-8"))
    protocol = value.get("protocol") or {}
    if value.get("version") not in {1, 2} or protocol.get("video_overlap") != 0:
        raise ValueError(f"Invalid or non-disjoint MedVidBench prior: {prior_path}")
    return value


def _question(sample: dict) -> str:
    return " ".join(
        str(message.get("value", ""))
        for message in sample.get("conversations", [])
        if message.get("from") in {"human", "user"}
    )


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _candidate_labels(sample: dict) -> list[str]:
    """Read only the candidate list supplied with a Next Action question."""
    info = sample.get("struc_info") or {}
    while isinstance(info, list) and len(info) == 1:
        info = info[0]
    if not isinstance(info, dict):
        return []
    values = info.get("action_list", info.get("phase_list")) or []
    return [str(value) for value in values]


def _fmt(summary: dict) -> str:
    if not summary:
        return "unavailable"
    return (
        f"median {100 * summary['median']:.1f}% "
        f"(IQR {100 * summary['q25']:.1f}-{100 * summary['q75']:.1f}%, n={summary['n']})"
    )


def _fmt_count(summary: dict) -> str:
    if not summary:
        return "unavailable"
    return f"median {summary['median']:.1f} (IQR {summary['q25']:.1f}-{summary['q75']:.1f}, n={summary['n']})"


def _distribution(value: dict, limit: int = 4) -> str:
    items = list((value.get("distribution") or {}).items())[:limit]
    return ", ".join(f"{label}: {100 * ratio:.1f}%" for label, ratio in items)


def prior_reference(sample: dict, prior_path: str | Path = DEFAULT_PRIOR_PATH) -> str:
    """Return an aggregate reference using only the test input, never its answer fields."""
    prior = load_prior(str(prior_path))
    qa_type = task_key(str(sample.get("qa_type", "")))
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    question = _norm(_question(sample))

    if qa_type == "tal":
        candidates = []
        prefix = f"{source}::"
        for key, value in prior["temporal"]["tal"].items():
            label = key.removeprefix(prefix)
            if key.startswith(prefix) and label and label in question:
                candidates.append((len(label), label, value))
        if candidates:
            _, label, value = max(candidates)
            return (
                f"Source-derived temporal reference for '{label}': start {_fmt(value['start'])}; "
                f"end {_fmt(value['end'])}; normalized duration {_fmt(value['duration'])}; "
                f"support={value['support_videos']} source videos."
            )

    elif qa_type == "next_action":
        candidates = _candidate_labels(sample)
        signature = "|".join(sorted(_norm(value) for value in candidates))
        values = prior["temporal"]["next_action"]
        value = values.get(f"{source}::{signature}") if signature else None
        scope = "candidate-set"
        if value is None:
            value = values.get(source)
            scope = "source"
        if value:
            return (
                f"Source-derived {scope} next-action prior: "
                f"{_distribution(value)} (n={value['n']})."
            )

    elif qa_type == "dense_captioning":
        value = prior["temporal"]["dense_captioning"].get(source)
        if value and value.get("event_count"):
            return (
                "Source-derived event-layout reference: event count "
                f"{_fmt_count(value['event_count'])}; normalized event center {_fmt(value['event_center'])}."
            )

    elif qa_type == "stg":
        candidates = []
        prefix = f"{source}::"
        for key, value in prior["spatial_action_object"]["stg"].items():
            label = key.removeprefix(prefix)
            if key.startswith(prefix) and label and label in question:
                candidates.append((len(label), label, value))
        if candidates:
            _, label, value = max(candidates)
            return (
                f"Source-derived weak spatial reference for '{label}' (normalized image coordinates): "
                f"center=({value['center_x']['median']:.3f}, {value['center_y']['median']:.3f}), "
                f"size=({value['width']['median']:.3f}, {value['height']['median']:.3f}), "
                f"support={value['support_videos']} source videos."
            )

    elif qa_type == "region_caption":
        value = prior["spatial_action_object"]["region_caption"]["objects"].get(source)
        if value:
            return (
                "Source-derived object-context reference: "
                f"{_distribution(value)} (n={value['n']})."
            )

    elif qa_type == "cvs_assessment":
        values = prior["spatial_action_object"]["cvs_assessment"].get(source)
        if values:
            rendered = "; ".join(
                f"{criterion}: {_distribution(value, limit=3)}"
                for criterion, value in values.items()
                if criterion not in {"total", "critical view achieved"}
            )
            return f"Source-derived weak CVS score reference: {rendered}."
    return ""


def augment_question(question: str, sample: dict, prior_path: str | Path | None = DEFAULT_PRIOR_PATH) -> str:
    if route_sample(sample) not in {"temporal_prior", "spatial_prior"}:
        return question
    reference = prior_reference(sample, prior_path or DEFAULT_PRIOR_PATH)
    if not reference:
        return question
    return (
        f"{question}\n\nPrior reference (aggregate statistics from video-disjoint source videos): "
        f"{reference}\nUse it only as a weak search/decision reference. Current visual evidence takes "
        "precedence when it is clear; do not present the prior itself as an observation."
    )
