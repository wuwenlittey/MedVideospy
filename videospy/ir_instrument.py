"""IR phase-onset instrument prior with confidence-gated single observation."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path


DEFAULT_OPTIONS = {
    "enabled": False,
    "calibration_path": None,
    "min_support_videos": 4,
    "min_top_ratio": 0.75,
    "min_margin": 0.40,
}

_PHASE_PATTERNS = (
    r"transition into the (.+?) phase",
    r"phase onset for (.+?)(?:,|\?)",
    r"start of the (.+?) phase",
    r"opening moments of the (.+?) phase",
    r"when (?:the )?(.+?) first begins",
    r"when the (.+?) phase begins",
    r"procedure enters the (.+?) phase",
    r"onset of the (.+?) phase",
    r"beginning of (.+?)(?: phase)?,",
)


def resolve_options(raw: dict | None) -> dict:
    options = dict(DEFAULT_OPTIONS)
    options.update(raw or {})
    if not isinstance(options["enabled"], bool):
        raise ValueError("agent.ir_instrument.enabled must be a boolean.")
    value = options["min_support_videos"]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("agent.ir_instrument.min_support_videos must be positive.")
    for name in ("min_top_ratio", "min_margin"):
        value = options[name]
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"agent.ir_instrument.{name} must be in [0, 1].")
    if options["enabled"] and not options["calibration_path"]:
        raise ValueError("agent.ir_instrument.calibration_path is required when enabled.")
    return options


def normalize_label(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def extract_phase(question: str) -> str | None:
    for pattern in _PHASE_PATTERNS:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" '\".?")
    return None


def _option(option: str) -> tuple[str, str]:
    if not isinstance(option, str) or len(option) < 4 or option[1:3] != ". ":
        raise ValueError("IR instrument routing expects options A. through D.")
    return option[0], option[3:]


@lru_cache(maxsize=8)
def load_calibration(path: str) -> dict:
    calibration_path = Path(path).expanduser()
    if not calibration_path.is_absolute() and not calibration_path.is_file():
        calibration_path = Path(__file__).resolve().parents[1] / calibration_path
    value = json.loads(calibration_path.resolve().read_text(encoding="utf-8"))
    if (value.get("version") != 1
            or value.get("protocol", {}).get("name") != "fixed_video_holdout"
            or not isinstance(value.get("datasets"), dict)):
        raise ValueError(f"Invalid IR instrument calibration: {calibration_path}")
    return value


def instrument_decision(
    *, dataset: str, video_id: str, question: str,
    answer_options: list[str], options: dict,
) -> dict:
    calibration = load_calibration(str(options["calibration_path"]))
    if video_id in set(calibration["protocol"]["source_video_ids"]):
        raise ValueError(f"Video {video_id!r} belongs to the IR prior source set.")
    phase = extract_phase(question)
    phase_key = normalize_label(phase or "")
    phase_stats = calibration.get("datasets", {}).get(dataset, {}).get(phase_key)
    candidates = []
    counts_by_name = {}
    if phase_stats:
        counts_by_name = {
            normalize_label(name): int(count)
            for name, count in phase_stats["instrument_questions"].items()
        }
    for option in answer_options:
        letter, instrument = _option(option)
        candidates.append({
            "letter": letter,
            "instrument": instrument,
            "source_questions": counts_by_name.get(normalize_label(instrument), 0),
        })
    candidates.sort(key=lambda value: (-value["source_questions"], value["letter"]))
    direct_answer = None
    reason = "unseen_phase"
    support_videos = int(phase_stats["support_videos"]) if phase_stats else 0
    total = int(phase_stats["support_questions"]) if phase_stats else 0
    distribution = phase_stats.get("instrument_questions", {}) if phase_stats else {}
    ranked_all = sorted(distribution.items(), key=lambda item: (-int(item[1]), item[0]))
    top_instrument = ranked_all[0][0] if ranked_all else None
    top_count = int(ranked_all[0][1]) if ranked_all else 0
    second_count = int(ranked_all[1][1]) if len(ranked_all) > 1 else 0
    top_ratio = top_count / total if total else 0.0
    margin = (top_count - second_count) / total if total else 0.0
    top_letter = next(
        (value["letter"] for value in candidates
         if normalize_label(value["instrument"]) == normalize_label(top_instrument or "")),
        None,
    )
    checks = {
        "support": support_videos >= options["min_support_videos"],
        "top_ratio": top_ratio >= options["min_top_ratio"],
        "margin": margin >= options["min_margin"],
        "top_in_options": top_letter is not None,
    }
    if phase_stats:
        reason = "reference_guided_visual"
        if all(checks.values()):
            direct_answer = top_letter
            reason = "high_confidence_phase_instrument"
    return {
        "dataset": dataset,
        "phase": phase,
        "phase_key": phase_key,
        "support_videos": support_videos,
        "support_questions": total,
        "instrument_distribution": distribution,
        "candidates": candidates,
        "top_instrument": top_instrument,
        "top_ratio": top_ratio,
        "margin": margin,
        "checks": checks,
        "direct_answer": direct_answer,
        "reason": reason,
    }


def _reference_text(decision: dict) -> str:
    distribution = decision["instrument_distribution"]
    if not distribution:
        return "No source-video instrument statistics exist for this phase."
    ordered = sorted(distribution.items(), key=lambda item: (-int(item[1]), item[0]))
    return "; ".join(f"{name}: {count}/{decision['support_questions']}" for name, count in ordered)


def visual_query(answer_options: list[str], decision: dict) -> str:
    return (
        f"Find the earliest visible transition into the {decision['phase']} phase "
        "and identify which listed instrument is already present at that exact "
        "transition. Do not infer the answer from the instrument typically used "
        "during the phase: an instrument may carry over from the preceding phase. "
        "This is one whole-video sampled observation, so explicitly state if the "
        "onset or instrument is not visually resolved. Compare only these options:\n"
        + "\n".join(answer_options)
        + "\nSource-video statistical reference (not visual evidence): "
        + _reference_text(decision)
    )


def decision_prompt(answer_options: list[str], decision: dict) -> str:
    offered = [value for value in decision["candidates"] if value["source_questions"] > 0]
    offered.sort(key=lambda value: (-value["source_questions"], value["letter"]))
    fallback = offered[0]["letter"] if offered else None
    fallback_text = (
        f"If the observation does not explicitly resolve both the target phase "
        f"onset and the instrument identity, answer {fallback}, the highest source-"
        "supported offered option."
        if fallback else
        "No offered option has source support; use the best direct visual evidence."
    )
    return (
        "[IR phase-onset instrument decision]\n"
        f"Target phase: {decision['phase']}. Source reference: "
        f"{_reference_text(decision)}\n"
        "Use a different option only when the observation explicitly identifies "
        "that listed instrument at the target phase's earliest transition. General "
        "workflow knowledge, an instrument seen elsewhere, or an unresolved onset "
        "does not override the source reference. "
        + fallback_text
        + " Return exactly one option letter.\n"
        + "\n".join(answer_options)
    )
