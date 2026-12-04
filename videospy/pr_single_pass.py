"""PR-only timeline routing and single-pass visual prompt helpers."""

import json
import math
from functools import lru_cache
from pathlib import Path


PROCEDURE_CONTEXT = {
    "autolaparo": "laparoscopic hysterectomy",
    "grasp": "robot-assisted radical prostatectomy",
    "multibypass": "Roux-en-Y gastric bypass surgery",
    "pitvqa": "endoscopic transsphenoidal pituitary surgery",
    "tmvp": "minimally invasive mitral valve surgery",
}

DEFAULT_OPTIONS = {
    "enabled": False,
    "calibration_path": None,
    "min_support_videos": 3,
    "max_distance": 0.15,
    "min_margin": 0.075,
    "context_seconds": 30.0,
    "context_frames_each": 2,
    "core_frames": 12,
}


def resolve_options(raw: dict | None) -> dict:
    options = dict(DEFAULT_OPTIONS)
    options.update(raw or {})
    if not isinstance(options["enabled"], bool):
        raise ValueError("agent.pr_single_pass.enabled must be a boolean.")
    for name in ("min_support_videos", "context_frames_each", "core_frames"):
        value = options[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"agent.pr_single_pass.{name} must be a positive integer.")
    for name in ("max_distance", "min_margin", "context_seconds"):
        value = options[name]
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0):
            raise ValueError(
                f"agent.pr_single_pass.{name} must be a finite non-negative number."
            )
    if options["enabled"] and not options["calibration_path"]:
        raise ValueError(
            "agent.pr_single_pass.calibration_path is required when enabled."
        )
    return options


@lru_cache(maxsize=8)
def load_calibration(path: str) -> dict:
    calibration_path = Path(path).expanduser()
    if not calibration_path.is_absolute() and not calibration_path.is_file():
        calibration_path = Path(__file__).resolve().parents[1] / calibration_path
    calibration_path = calibration_path.resolve()
    value = json.loads(calibration_path.read_text(encoding="utf-8"))
    if value.get("version") != 1 or not isinstance(value.get("datasets"), dict):
        raise ValueError(f"Invalid PR timeline calibration: {calibration_path}")
    return value


def timeline_decision(
    *, dataset: str, answer_options: list[str], interval: list[float],
    duration: float, options: dict,
) -> dict:
    if duration <= 0:
        raise ValueError("PR single-pass requires a positive video duration.")
    relative_position = sum(float(value) for value in interval) / 2 / duration
    calibration = load_calibration(str(options["calibration_path"]))
    phases = calibration.get("datasets", {}).get(dataset, {})
    candidates = []
    for option in answer_options:
        if not isinstance(option, str) or len(option) < 4 or option[1:3] != ". ":
            raise ValueError("PR single-pass expects labelled answer options A. through D.")
        phase = option[3:]
        phase_stats = phases.get(phase)
        if not phase_stats:
            continue
        candidates.append({
            "letter": option[0],
            "phase": phase,
            "median_position": float(phase_stats["median_position"]),
            "distance": abs(relative_position - float(phase_stats["median_position"])),
            "support_videos": int(phase_stats["support_videos"]),
        })
    candidates.sort(key=lambda value: (value["distance"], value["letter"]))
    reference_candidates = [
        value for value in candidates
        if value["support_videos"] >= options["min_support_videos"]
    ]
    direct_answer = None
    reason = "insufficient_supported_candidates"
    margin = None
    if len(candidates) >= 2:
        best, runner_up = candidates[:2]
        margin = runner_up["distance"] - best["distance"]
        if best["support_videos"] < options["min_support_videos"]:
            reason = "insufficient_phase_support"
        elif best["distance"] > options["max_distance"]:
            reason = "best_phase_too_distant"
        elif margin < options["min_margin"]:
            reason = "ambiguous_timeline_margin"
        else:
            direct_answer = best["letter"]
            reason = "high_confidence_timeline"
    gate_reason = reason
    reference_available = bool(reference_candidates)
    if direct_answer is None:
        reason = (
            "reference_guided_visual"
            if reference_available
            else "no_reliable_timeline_reference"
        )
    return {
        "relative_position": relative_position,
        "candidates": candidates,
        "reference_candidates": reference_candidates,
        "reference_available": reference_available,
        "reference_answer": (
            reference_candidates[0]["letter"] if reference_candidates else None
        ),
        "margin": margin,
        "direct_answer": direct_answer,
        "gate_reason": gate_reason,
        "reason": reason,
    }


def procedure_context(dataset: str) -> str:
    return PROCEDURE_CONTEXT.get(dataset, dataset.replace("_", " "))


def visual_context(dataset: str, interval: list[float], duration: float) -> str:
    start, end = interval
    return (
        f"Procedure family: {procedure_context(dataset)}. "
        f"The target interval is {start / duration:.1%}-{end / duration:.1%} "
        "through the full video. Treat relative position as a weak workflow prior, "
        "not as visual evidence."
    )


def _reference_ranking(decision: dict) -> str:
    return "\n".join(
        f"- {item['letter']}. {item['phase']}: temporal distance "
        f"{item['distance']:.3f}, supported by {item['support_videos']} source videos"
        for item in decision["reference_candidates"]
    )


def initial_prompt(
    interval: list[float], answer_options: list[str], decision: dict,
) -> str:
    start, end = interval
    options_text = "\n".join(answer_options)
    return (
        "[PR single-pass inspection required]\n"
        f"Call clip_skim exactly once with start_time={start:.3f} and "
        f"end_time={end:.3f}. The tool will automatically sample two frames "
        "before, twelve inside, and two after this core interval; do not expand "
        "the requested range yourself. In the query, compare these exact phase "
        "candidates:\n"
        f"{options_text}\n"
        "Ask for candidate-specific anatomy and action evidence. Core frames decide "
        "the answer; context frames only identify entry or exit transitions.\n\n"
        "Reliable timeline references, ranked by proximity (reference only, not "
        "visual evidence):\n"
        f"{_reference_ranking(decision)}\n"
        f"The default reference answer is {decision['reference_answer']}. Treat "
        "the reliable timeline references and their ranking as the primary evidence. "
        "The inspection is a conservative contradiction check, not a fresh "
        "unconstrained classification. First seek evidence consistent with the "
        "reliable references. Report a possible override only when the core frames "
        "contain multiple mutually reinforcing, candidate-specific visual cues and "
        "those cues conflict with the conclusion supported by the reliable prior "
        "information as a whole. Otherwise explicitly report that there is no "
        "sufficient visual counterevidence."
    )


def decision_prompt(answer_options: list[str], decision: dict) -> str:
    options_text = "\n".join(answer_options)
    return (
        "[PR reference-guided decision]\n"
        "You have completed the single allowed visual inspection. Answer from the "
        "following options:\n"
        f"{options_text}\n\n"
        "Reliable timeline references, ranked by proximity:\n"
        f"{_reference_ranking(decision)}\n"
        f"Use {decision['reference_answer']} as the default answer and give the "
        "reliable timeline references decisive priority. An override is allowed "
        "only if ALL of these conditions hold: (1) the core frames contain direct "
        "candidate-specific visual evidence; (2) multiple mutually reinforcing cues "
        "provide sufficient justification, such as action together with anatomy, "
        "instrument, or material; (3) the visual conclusion conflicts with the "
        "conclusion supported by the reliable prior information as a whole, rather "
        "than merely making another option plausible; and (4) the evidence uniquely "
        "establishes exactly one alternative. Transition context, missing details, "
        "weak or ambiguous appearances, general workflow plausibility, or evidence "
        "merely compatible with another option cannot override the prior. If any "
        "condition is unmet, retain the default. Return only the option letter."
    )
