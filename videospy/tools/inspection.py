"""Shared context and coverage for visual inspections."""

import re

from videospy.utils import calendar_time_summary

_ANSWER_LINE = re.compile(
    r"(?im)^[ \\t]*(?:final[ \\t]+answer|answer)[ \\t]*[:：][^\\n]*\\n?"
)


def strip_answer_lines(text):
    """Remove premature option choices from evidence-only observations."""
    return _ANSWER_LINE.sub("", text).rstrip()

def compact_observation(text):
    """Remove identical description lines without altering quoted evidence."""
    section = None
    seen = set()
    lines = []
    removed = 0
    for line in text.splitlines():
        heading = line.strip().strip("*# ").rstrip(":").strip("* ").casefold()
        if heading in {"facts", "interpretation", "unknowns"}:
            section = heading
            seen.clear()
        elif line.strip().strip("* ").endswith(":") or line.lstrip().startswith("#"):
            section = None
            seen.clear()
        elif section and line.strip():
            # Subtitle/transcript lines and quotations are evidence, not narration.
            protected = re.search(r"\b(subtitles?|dialogue|quotes?|transcript)\b|[\"“”]|(?:^|\s)'", line, re.I)
            if not protected and not line.lstrip().startswith(">"):
                if line in seen:
                    removed += 1
                    continue
                seen.add(line)
        lines.append(line)
    if not removed:
        return text
    return "\n".join(lines) + f"\n[Removed {removed} identical description lines within sections; original output retained in trajectory.]"


def inspection_prompt(parameters):
    context = parameters.get("video_context", "")
    task = parameters.get("original_question") or parameters["query"]
    return (
        (f"Video context:\n{context}\n\n" if context else "") +
        f"Original task (read-only context):\n{task}\n\n"
        f"Current inspection goal:\n{parameters['query']}\n\n"
        "Preserve the original task's person, action, time, temporal order and "
        "viewpoint. If the inspection goal changes these constraints, report the "
        "mismatch rather than treating the changed target as the answer. "
        "The task and its options are not evidence; any final-answer formatting "
        "requirement in the original task applies to the agent, not this inspection. "
        "Return concise sections: Facts (directly visible details or quoted subtitles "
        "with timestamps), Interpretation (only judgments supported by those facts, "
        "preserving uncertainty), and Unknowns (answer-critical gaps and plausible "
        "alternatives, or none). Do not repeat the same observation for unchanged "
        "frames. Non-detection in sampled frames does not establish absence throughout "
        "the interval or video. Sample positions are not event numbers; first, last "
        "and total-count claims require evidence of the relevant order or coverage.\n\n"
    )


def sampling_summary(timestamps, *, reader=None):
    times = sorted({float(timestamp) for timestamp in timestamps})
    max_gap = max((b - a for a, b in zip(times, times[1:])), default=0.0)
    summary = (
        f"Actual sampled frames: {len(times)}; timestamp range: "
        f"{times[0]:.3f}s - {times[-1]:.3f}s; "
        f"maximum adjacent sample gap: {max_gap:.3f}s.\n"
        "Coverage: individual sampled frames only, not continuous observation. "
        "Unsampled moments were not inspected.\n"
    )
    calendar = calendar_time_summary(reader, [(timestamp, timestamp) for timestamp in times])
    if calendar:
        summary += calendar + "\n"
    return summary
