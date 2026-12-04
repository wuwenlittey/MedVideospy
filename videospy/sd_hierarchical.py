"""SD-only cross-fitted timeline prior and hierarchical visual prompts."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path


DEFAULT_OPTIONS = {
    "enabled": False,
    "mode": "hybrid",
    "calibration_path": None,
    "video_map_path": None,
    "bandwidth": 0.04,
    "context_seconds": 30.0,
    "context_frames_each": 4,
    "core_frames": 12,
}


def resolve_options(raw: dict | None) -> dict:
    options = dict(DEFAULT_OPTIONS)
    options.update(raw or {})
    if not isinstance(options["enabled"], bool):
        raise ValueError("agent.sd_hierarchical.enabled must be a boolean.")
    if options["mode"] not in {"prior_only", "hybrid", "prior_verify"}:
        raise ValueError(
            "agent.sd_hierarchical.mode must be 'prior_only', 'hybrid', or "
            "'prior_verify'."
        )
    for name in ("context_frames_each", "core_frames"):
        value = options[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(
                f"agent.sd_hierarchical.{name} must be a positive integer."
            )
    for name in ("bandwidth", "context_seconds"):
        value = options[name]
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(
                f"agent.sd_hierarchical.{name} must be a finite positive number."
            )
    if options["enabled"] and not options["calibration_path"]:
        raise ValueError(
            "agent.sd_hierarchical.calibration_path is required when enabled."
        )
    return options


@lru_cache(maxsize=8)
def load_calibration(path: str) -> dict:
    calibration_path = Path(path).expanduser()
    if not calibration_path.is_absolute() and not calibration_path.is_file():
        calibration_path = Path(__file__).resolve().parents[1] / calibration_path
    calibration_path = calibration_path.resolve()
    value = json.loads(calibration_path.read_text(encoding="utf-8"))
    protocol = value.get("protocol", {}).get("name")
    valid_crossfit = (
        protocol == "grouped_5_fold_cross_fit"
        and isinstance(value.get("video_folds"), dict)
        and isinstance(value.get("folds"), dict)
    )
    valid_fixed = (
        protocol == "fixed_video_holdout"
        and isinstance(value.get("training_video_ids"), list)
        and isinstance(value.get("steps"), dict)
    )
    if value.get("version") != 1 or not (valid_crossfit or valid_fixed):
        raise ValueError(f"Invalid SD timeline calibration: {calibration_path}")
    return value


@lru_cache(maxsize=8)
def load_video_map(path: str) -> dict:
    mapping_path = Path(path).expanduser()
    if not mapping_path.is_absolute() and not mapping_path.is_file():
        mapping_path = Path(__file__).resolve().parents[1] / mapping_path
    mapping_path = mapping_path.resolve()
    value = json.loads(mapping_path.read_text(encoding="utf-8"))
    if value.get("version") != 1 or not isinstance(value.get("mappings"), dict):
        raise ValueError(f"Invalid SD video map: {mapping_path}")
    return value


def resolve_video_path(
    *, video_id: str, original_video_path: str, options: dict,
) -> tuple[str, dict | None]:
    path = options.get("video_map_path")
    if not path:
        return original_video_path, None
    entry = load_video_map(str(path)).get("mappings", {}).get(video_id)
    if not entry:
        return original_video_path, None
    if entry.get("original_video_path") != original_video_path:
        raise ValueError(
            f"SD video map original path mismatch for {video_id}: "
            f"{entry.get('original_video_path')!r} != {original_video_path!r}"
        )
    return str(entry["resolved_video_path"]), dict(entry)


def _option_step(option: str) -> tuple[str, str]:
    if not isinstance(option, str) or len(option) < 4 or option[1:3] != ". ":
        raise ValueError("SD hierarchical routing expects options A. through D.")
    return option[0], option[3:]


def timeline_decision(
    *, video_id: str, answer_options: list[str], interval: list[float],
    duration: float, options: dict,
) -> dict:
    """Rank the four answer options using only other videos in the fold."""
    if duration <= 0:
        raise ValueError("SD timeline prior requires a positive video duration.")
    relative_position = sum(float(value) for value in interval) / 2 / duration
    calibration = load_calibration(str(options["calibration_path"]))
    if calibration["protocol"]["name"] == "fixed_video_holdout":
        if video_id in set(calibration["training_video_ids"]):
            raise ValueError(
                f"Video {video_id!r} belongs to the fixed SD prior source set."
            )
        fold_id = None
        statistics = calibration
        training_videos = len(calibration["training_video_ids"])
        evaluation_videos = None
        training_questions = int(calibration["training_questions"])
        evaluation_questions = None
    else:
        try:
            fold_id = str(calibration["video_folds"][video_id])
            statistics = calibration["folds"][fold_id]
        except KeyError as error:
            raise ValueError(
                f"Video {video_id!r} is absent from the SD cross-fit calibration."
            ) from error
        training_videos = len(statistics["training_video_ids"])
        evaluation_videos = len(statistics["evaluation_video_ids"])
        training_questions = int(statistics["training_questions"])
        evaluation_questions = int(statistics["evaluation_questions"])

    bandwidth = float(options["bandwidth"])
    candidates = []
    for option in answer_options:
        letter, step = _option_step(option)
        step_stats = statistics.get("steps", {}).get(step)
        positions = (
            [float(value) for value in step_stats.get("positions", [])]
            if step_stats else []
        )
        density = (
            sum(
                math.exp(-0.5 * ((relative_position - value) / bandwidth) ** 2)
                for value in positions
            ) / len(positions)
            if positions else 0.0
        )
        candidates.append({
            "letter": letter,
            "step": step,
            "density": density,
            "median_position": (
                float(step_stats["median_position"]) if step_stats else None
            ),
            "support_questions": len(positions),
            "support_videos": (
                int(step_stats["support_videos"]) if step_stats else 0
            ),
        })
    total_density = sum(value["density"] for value in candidates)
    for candidate in candidates:
        candidate["normalized_score"] = (
            candidate["density"] / total_density if total_density else 0.0
        )
    ranked = sorted(
        candidates,
        key=lambda value: (-value["density"], value["letter"]),
    )
    direct_answer = ranked[0]["letter"] if ranked else "A"
    if not ranked or ranked[0]["density"] <= 0:
        direct_answer = answer_options[0][0]
    return {
        "protocol": calibration["protocol"],
        "fold": int(fold_id) if fold_id is not None else None,
        "training_videos": training_videos,
        "evaluation_videos": evaluation_videos,
        "training_questions": training_questions,
        "evaluation_questions": evaluation_questions,
        "relative_position": relative_position,
        "bandwidth": bandwidth,
        "candidates": candidates,
        "ranking": [value["letter"] for value in ranked],
        "direct_answer": direct_answer,
    }


def visual_context(interval: list[float], duration: float) -> str:
    start, end = interval
    return (
        "Procedure family: Roux-en-Y gastric bypass surgery. "
        f"The target interval is {start / duration:.1%}-{end / duration:.1%} "
        "through the full video. The task is fine-grained surgical-step "
        "recognition, not broad phase recognition."
    )


def visual_query(answer_options: list[str]) -> str:
    options_text = "\n".join(answer_options)
    return (
        "Visually compare every surgical-step candidate below without using "
        "workflow timing or candidate priors. Criteria: (1) action family, "
        "(2) anatomy, (3) instrument or material, (4) action state/progress, "
        "(5) entry/exit transition. Give candidate-specific evidence and cite "
        "core-frame timestamps.\n" + options_text
    )


def verification_visual_query(answer_options: list[str], decision: dict) -> str:
    options_text = "\n".join(answer_options)
    prior = decision["direct_answer"]
    return (
        "Perform one conservative visual verification of the default temporal-"
        f"prior answer {prior}. Look specifically for candidate-specific evidence "
        "that clearly contradicts that default: the performed action, anatomy, "
        "instrument/material, or unmistakable action state. A vague appearance, "
        "workflow expectation, missing detail, or evidence merely compatible with "
        "another option is not a contradiction. Report (1) evidence supporting or "
        "contradicting the default, with core-frame timestamps, and (2) whether a "
        "different option is uniquely established by explicit visual evidence.\n"
        + options_text
    )


def initial_prompt(interval: list[float], answer_options: list[str]) -> str:
    start, end = interval
    return (
        "[SD hierarchical visual protocol]\n"
        f"The target clip is fixed to {start:.3f}-{end:.3f}s. It uses twelve "
        "core frames plus four before-context and four after-context frames. "
        "Compare all four options using action, anatomy, instrument/material, "
        "and action state. Core frames determine the step; context frames only "
        "clarify entry and exit transitions. Do not infer the answer from "
        "workflow timing."
    )


def prior_prompt(answer_options: list[str], decision: dict) -> str:
    candidates = {
        value["letter"]: value for value in decision["candidates"]
    }
    ranking = " > ".join(decision["ranking"])
    support_lines = []
    for option in answer_options:
        letter, step = _option_step(option)
        candidate = candidates[letter]
        support_lines.append(
            f"{letter}. {step}: training support "
            f"{candidate['support_questions']} questions/"
            f"{candidate['support_videos']} videos"
        )
    return (
        "[Post-inspection weak temporal tie-breaker]\n"
        f"Temporal ranking from other videos in this fold: {ranking}. "
        "This ordering is not a confidence score and is not visual evidence. "
        "Use it only if the visual observation is genuinely ambiguous between "
        "candidates. Candidate-specific visual action and anatomy override it.\n"
        + "\n".join(support_lines)
    )


def verification_prompt(answer_options: list[str], decision: dict) -> str:
    candidates = {value["letter"]: value for value in decision["candidates"]}
    prior = decision["direct_answer"]
    prior_step = candidates[prior]["step"]
    options_text = "\n".join(answer_options)
    return (
        "[Conservative prior-anchored decision]\n"
        f"The default answer is {prior}. {prior_step}, selected by the frozen "
        "temporal prior. Keep this answer unless the single visual observation "
        "contains explicit, candidate-specific evidence that BOTH contradicts "
        f"{prior} and uniquely establishes one different option. Missing, vague, "
        "ambiguous, or merely compatible evidence is not enough to override. Do "
        "not override from workflow timing or general plausibility. If the strict "
        "override condition is not fully met, answer the default. Return only the "
        "final option letter.\n"
        + options_text
    )
