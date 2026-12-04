"""Auditable, opt-in evidence refinement for MedHorizon PR questions.

The strategy contains no procedure knowledge or answer-label heuristics. It
first covers the question interval, then contrasts the most plausible phases
at informative timestamps from that coarse observation. Deterministic
timestamps remain available as a fallback.
"""

from __future__ import annotations

import math


DEFAULT_OPTIONS = {
    "enabled": False,
    "sample_positions": [0.1, 0.35, 0.65, 0.9],
    "min_comparison_frames": 2,
}


def resolve_options(raw: dict | None) -> dict:
    """Validate and merge the small, auditable PR refinement configuration."""
    options = dict(DEFAULT_OPTIONS)
    for key, value in (raw or {}).items():
        if key not in DEFAULT_OPTIONS:
            raise ValueError(
                f"Unknown agent.pr_refinement option {key!r}; supported: "
                f"{', '.join(sorted(DEFAULT_OPTIONS))}."
            )
        options[key] = value
    if not isinstance(options["enabled"], bool):
        raise ValueError("agent.pr_refinement.enabled must be a boolean.")
    minimum = options["min_comparison_frames"]
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 2:
        raise ValueError(
            "agent.pr_refinement.min_comparison_frames must be an integer >= 2."
        )
    positions = options["sample_positions"]
    if not isinstance(positions, list) or not positions:
        raise ValueError("agent.pr_refinement.sample_positions must be a non-empty list.")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
        for value in positions
    ):
        raise ValueError(
            "agent.pr_refinement.sample_positions must contain finite values in [0, 1]."
        )
    options["sample_positions"] = [float(value) for value in positions]
    return options


def _validated_interval(interval: list[float] | tuple[float, float]) -> tuple[float, float]:
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError("PR refinement requires a [start, end] question interval.")
    start, end = map(float, interval)
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise ValueError("PR refinement interval must be finite with 0 <= start < end.")
    return start, end


def frame_timestamps(interval: list[float] | tuple[float, float], positions: list[float],
                     max_frames: int) -> list[float]:
    """Return deterministic fallback timestamps for the configured interval."""
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames <= 0:
        raise ValueError("max_frames must be a positive integer.")
    start, end = _validated_interval(interval)
    timestamps = []
    for position in positions:
        timestamp = round(start + (end - start) * position, 3)
        if timestamp not in timestamps:
            timestamps.append(timestamp)
        if len(timestamps) == max_frames:
            break
    return timestamps


def validate_coarse_range(
    actual: tuple[float, float], expected: tuple[float, float], *, tolerance: float = 0.05
) -> None:
    """Require the coarse PR pass to cover the full resolved question interval."""
    if any(abs(got - want) > tolerance for got, want in zip(actual, expected)):
        raise ValueError(
            "PR coarse inspection must use the complete question interval "
            f"{expected[0]:.3f}s-{expected[1]:.3f}s; got "
            f"{actual[0]:.3f}s-{actual[1]:.3f}s."
        )


def validate_refinement_timestamps(
    timestamps: list[float], interval: list[float] | tuple[float, float],
    *, min_frames: int, max_frames: int,
) -> list[float]:
    """Validate an adaptive PR comparison without choosing its evidence for it."""
    start, end = _validated_interval(interval)
    if len(timestamps) > max_frames:
        raise ValueError(
            f"PR refinement supports at most {max_frames} comparison timestamps."
        )
    distinct = []
    for value in timestamps:
        timestamp = float(value)
        if not math.isfinite(timestamp) or not start <= timestamp <= end:
            raise ValueError(
                "PR refinement timestamps must stay inside the question interval "
                f"{start:.3f}s-{end:.3f}s; got {timestamp!r}."
            )
        if timestamp not in distinct:
            distinct.append(timestamp)
    if len(distinct) < min_frames:
        raise ValueError(
            f"PR refinement requires at least {min_frames} distinct comparison frames."
        )
    return distinct


def initial_prompt(interval: list[float]) -> str:
    start, end = _validated_interval(interval)
    return (
        "[PR coarse phase pass required]\n"
        f"Call clip_skim once on exactly {start:.3f}s-{end:.3f}s. Describe the "
        "visible target anatomy, the action being performed, and whether it appears "
        "to be starting, ongoing, or complete. Cite the clearest sampled timestamps. "
        "Treat generic instruments and normal procedure order as non-discriminative."
    )


def refinement_prompt(
    interval: list[float], fallback_timestamps: list[float], max_frames: int,
    min_frames: int,
) -> str:
    start, end = _validated_interval(interval)
    rendered = ", ".join(f"{timestamp:.3f}s" for timestamp in fallback_timestamps)
    return (
        "[PR contrastive refinement required]\n"
        f"The first pass was a coarse observation of {start:.3f}s-{end:.3f}s. "
        "Identify the two genuinely plausible answer options and the visible fact "
        "that would distinguish them. Then call frame_inspect exactly once with "
        f"{min_frames}-{max_frames} distinct timestamps inside that interval. Prefer "
        "the clearest timestamps explicitly cited by the coarse observation and "
        "include temporally separated states when action or completion matters. If "
        "the coarse observation cited no useful timestamps, use these deterministic "
        f"fallback timestamps: {rendered}. Ask only about direct anatomy, action, "
        "and completion-state differences between the two candidates. Generic "
        "instruments, sutures, or plausible workflow order are not evidence."
    )


JUDGE_PROMPT = (
    "[PR evidence judge]\n"
    "Use the coarse clip and comparison frames together. In the required brief "
    "evidence summary, state the phase-specific visible fact supporting the leading "
    "option and the direct evidence that rejects the strongest alternative; if the "
    "alternative is not actually rejected, state that unresolved distinction. "
    "Generic surgical activity, a visible instrument, and usual procedure order do "
    "not distinguish phases. Make the required choice without inventing a visual fact."
)
