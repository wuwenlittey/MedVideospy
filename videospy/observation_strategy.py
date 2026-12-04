"""Deterministic planning for the overview/retrieval overlap observation strategy.

The strategy resolves two location sources from the original question only --
one full-video uniform ``overview`` and one global ``semantic_search`` -- and
turns their agreement into observation anchors. It never reads answer options,
never rewrites the retrieval query after seeing observations, and never treats
retrieval similarity or the overview's own guess as an answer.

Everything here is pure: parsing, interval geometry and prompt rendering. The
Agent owns tool execution and auditing.
"""

import hashlib
import json
import re

STRATEGY_OVERVIEW_RETRIEVAL_OVERLAP = "overview_retrieval_overlap"
SUPPORTED_STRATEGIES = (STRATEGY_OVERVIEW_RETRIEVAL_OVERLAP,)

BRANCH_OVERLAP = "overlap"
BRANCH_NO_OVERLAP = "overview_no_overlap"
BRANCH_RETRIEVAL_FAILED = "overview_retrieval_failed"
BRANCH_LOCATION_UNKNOWN = "overview_location_unknown"

DEFAULT_OPTIONS = {
    # Only explicit ranges become windows by default; bare cited frames stay
    # points. >0 merges nearby cited frames into a coarse window.
    "overview_interval_merge_seconds": 0.0,
    # 0 keeps a single cited frame as a point; >0 gives it a symmetric width.
    "overview_point_width_seconds": 0.0,
    # Off by default: the first version does not expand overlap boundaries.
    "overlap_padding_seconds": 0.0,
    # >0 widens a shorter intersection symmetrically to this length.
    "overlap_min_seconds": 0.0,
    "max_overlap_regions": 4,
    # v1 enforces the branch's adopted intervals for visual tools. Set false to
    # keep the anchors as prompt guidance only.
    "restrict_visual_observations": True,
}

# Lines the overview tool prepends for coverage, not for candidate locations.
_NON_EVIDENCE_PREFIXES = (
    "actual sampled frames:",
    "coverage:",
    "unsampled moments",
    "the video frames are uniformly sampled",
    "the video segment is located at",
    "the video segment covers",
    "the video spans",
    "video subtitles near",
    "indexed subtitles",
)
_FULL_VIDEO_PREFIX = "the video segment spans"

_RANGE_PATTERNS = (
    re.compile(
        r"\[\s*(\d+(?:\.\d+)?)\s*s\s*(?:[–\-—]|to)\s*(\d+(?:\.\d+)?)\s*s\s*\]"
    ),
    re.compile(
        r"(?<![\d.])(\d+(?:\.\d+)?)\s*s\s*(?:[–\-—]|to)\s*(\d+(?:\.\d+)?)\s*s\b"
    ),
)
_TIMESTAMP_PATTERN = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*s\b")
_CANDIDATE_PATTERN = re.compile(
    r"Candidate\s+\d+:\s*region\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+seconds",
    re.IGNORECASE,
)
_SIMILARITY_PATTERN = re.compile(r"Cosine similarity:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_OPTION_LINE = re.compile(r"^(?:\(?[A-Da-d][).)]\s+|\s*[A-Da-d][).)]\s+)")
_OUTPUT_MARKER = re.compile(r"\n\s*Output requirement\s*:", re.IGNORECASE)


def resolve_options(raw: dict | None) -> dict:
    """Merge user options over the defaults, rejecting unknown keys."""
    options = dict(DEFAULT_OPTIONS)
    for key, value in (raw or {}).items():
        if key not in DEFAULT_OPTIONS:
            raise ValueError(
                f"Unknown observation_strategy option {key!r}; "
                f"supported: {', '.join(sorted(DEFAULT_OPTIONS))}."
            )
        options[key] = value
    for key in ("overview_interval_merge_seconds", "overview_point_width_seconds",
                "overlap_padding_seconds", "overlap_min_seconds"):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"observation_strategy.{key} must be a non-negative number.")
        options[key] = float(value)
    regions = options["max_overlap_regions"]
    if isinstance(regions, bool) or not isinstance(regions, int) or regions <= 0:
        raise ValueError("observation_strategy.max_overlap_regions must be a positive integer.")
    if not isinstance(options["restrict_visual_observations"], bool):
        raise ValueError(
            "observation_strategy.restrict_visual_observations must be a boolean."
        )
    return options


def config_fingerprint(strategy: str, options: dict) -> str:
    """Stable identity so audits from different configurations never mix."""
    payload = json.dumps({"strategy": strategy, "options": options}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def search_query_from_question(question: str) -> str:
    """Build the retrieval query from the question stem.

    Answer options and harness-injected interval lines are removed so neither the
    options nor pre-computed times are treated as known facts.
    """
    text = str(question or "")
    marker = _OUTPUT_MARKER.search(text)
    if marker:
        text = text[: marker.start()]
    kept = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _OPTION_LINE.match(line):
            continue
        if line.lower().startswith("question interval:"):
            continue
        kept.append(line)
    query = "\n".join(kept).strip()
    return query or str(question or "").strip()


def _evidence_text(overview_text: str) -> str:
    kept = []
    for raw in str(overview_text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        bare = line.lstrip("-•* ").strip()
        lowered = bare.lower()
        if any(lowered.startswith(prefix) for prefix in _NON_EVIDENCE_PREFIXES):
            continue
        if lowered.startswith(_FULL_VIDEO_PREFIX):
            continue
        kept.append(bare)
    return "\n".join(kept)


def _cluster(values: list[float], gap: float) -> list[list[float]]:
    clusters: list[list[float]] = []
    for value in values:
        if clusters and value - clusters[-1][-1] <= gap:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return clusters


def _clamp(value: float, duration: float) -> float:
    return min(max(value, 0.0), duration)


def parse_overview_intervals(
    overview_text: str, duration: float, options: dict | None = None
) -> list[dict]:
    """Extract coarse candidate intervals from the overview's free-form output.

    Only time references are read. Ranges that cover the whole video are coverage
    statements, not candidates, and are dropped. A single cited frame stays a
    zero-duration point unless ``overview_point_width_seconds`` says otherwise.
    """
    if not isinstance(duration, (int, float)) or duration <= 0:
        return []
    options = {**DEFAULT_OPTIONS, **(options or {})}
    merge = float(options["overview_interval_merge_seconds"])
    point_width = float(options["overview_point_width_seconds"])
    body = _evidence_text(overview_text)

    intervals: list[dict] = []
    seen: set[tuple] = set()

    def add(start: float, end: float, basis: str, timestamps: list[float]) -> None:
        start, end = _clamp(float(start), duration), _clamp(float(end), duration)
        if end < start:
            start, end = end, start
        # Whole-video spans are coverage statements, not candidate locations.
        if start <= 1.0 and end >= duration - 1.0:
            return
        key = (round(start, 3), round(end, 3))
        if key in seen:
            return
        seen.add(key)
        intervals.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "basis": basis,
                "point": end - start <= 0,
                "timestamps": sorted({round(float(t), 3) for t in timestamps}),
            }
        )

    for pattern in _RANGE_PATTERNS:
        for raw_start, raw_end in pattern.findall(body):
            add(float(raw_start), float(raw_end), "cited_range",
                [float(raw_start), float(raw_end)])

    covered = [(item["start"], item["end"]) for item in intervals]
    cited = sorted(
        {
            float(value)
            for value in _TIMESTAMP_PATTERN.findall(body)
            if 0.0 <= float(value) <= duration
            and not any(start <= float(value) <= end for start, end in covered)
        }
    )
    for cluster in _cluster(cited, merge):
        if len(cluster) >= 2:
            add(cluster[0], cluster[-1], "cited_timestamps", cluster)
        else:
            timestamp = cluster[0]
            if point_width > 0:
                add(
                    timestamp - point_width / 2.0,
                    timestamp + point_width / 2.0,
                    "cited_timestamp_window",
                    [timestamp],
                )
            else:
                add(timestamp, timestamp, "cited_timestamp_point", [timestamp])

    intervals.sort(key=lambda item: (item["start"], item["end"]))
    return intervals


def parse_search_candidates(search_text: str, duration: float) -> list[dict]:
    """Parse the semantic_search text into regions with their best similarity."""
    if not isinstance(duration, (int, float)) or duration <= 0:
        return []
    regions: list[dict] = []
    chunks = re.split(r"(?=Candidate\s+\d+:)", str(search_text or ""))
    for chunk in chunks:
        match = _CANDIDATE_PATTERN.search(chunk)
        if match is None:
            continue
        start = _clamp(float(match.group(1)), duration)
        end = _clamp(float(match.group(2)), duration)
        if end <= start:
            continue
        similarities = [float(value) for value in _SIMILARITY_PATTERN.findall(chunk)]
        regions.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "similarity": round(max(similarities), 4) if similarities else None,
            }
        )
    return regions


def intersect_intervals(
    overview_intervals: list[dict],
    search_regions: list[dict],
    duration: float,
    options: dict | None = None,
) -> dict:
    """Compute positive-duration intersections and the observation ranges.

    Touching endpoints do not count as an intersection. Merged overlaps keep both
    sources. Observation ranges apply the configured, fixed padding rules and
    record the raw intersection separately.
    """
    options = {**DEFAULT_OPTIONS, **(options or {})}
    raw: list[dict] = []
    for index, interval in enumerate(overview_intervals):
        for region_index, region in enumerate(search_regions):
            start = max(interval["start"], region["start"])
            end = min(interval["end"], region["end"])
            if end - start <= 0:
                continue
            raw.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "similarity": region.get("similarity"),
                    "overview_index": index,
                    "retrieval_index": region_index,
                    "overview": interval,
                    "retrieval": region,
                }
            )

    merged: list[dict] = []
    for item in sorted(raw, key=lambda row: (row["start"], row["end"])):
        if merged and item["start"] <= merged[-1]["end"]:
            target = merged[-1]
            target["end"] = max(target["end"], item["end"])
            target.setdefault("members", []).append(item)
            values = [
                value
                for value in (target.get("similarity"), item.get("similarity"))
                if value is not None
            ]
            target["similarity"] = max(values) if values else None
            target.setdefault("overview_indices", set()).add(item["overview_index"])
            target.setdefault("retrieval_indices", set()).add(item["retrieval_index"])
        else:
            merged.append(
                {
                    "start": item["start"],
                    "end": item["end"],
                    "similarity": item.get("similarity"),
                    "members": [item],
                    "overview_indices": {item["overview_index"]},
                    "retrieval_indices": {item["retrieval_index"]},
                }
            )

    padding = float(options["overlap_padding_seconds"])
    minimum = float(options["overlap_min_seconds"])
    for item in merged:
        start, end = item["start"], item["end"]
        raw_width = end - start
        if minimum > raw_width:
            extra = (minimum - raw_width) / 2.0
            start, end = start - extra, end + extra
        start -= padding
        end += padding
        item["observed_start"] = round(_clamp(start, duration), 3)
        item["observed_end"] = round(_clamp(end, duration), 3)
        item["overview_intervals"] = [
            overview_intervals[i] for i in sorted(item["overview_indices"])
        ]
        item["retrieval_regions"] = [
            search_regions[i] for i in sorted(item["retrieval_indices"])
        ]

    ordered = sorted(merged, key=lambda row: (-(row.get("similarity") or 0.0), row["start"]))
    for item in ordered:
        item["overview_indices"] = sorted(item["overview_indices"])
        item["retrieval_indices"] = sorted(item["retrieval_indices"])
    limit = int(options["max_overlap_regions"])
    selected = ordered[:limit]
    for item in selected:
        item.pop("members", None)
    return {"raw": raw, "merged": ordered, "selected": selected}


def resolve_branch(
    overview_intervals: list[dict],
    search_regions: list[dict],
    *,
    search_failed: bool,
    overlaps: list[dict],
) -> str:
    """Pick the branch label; overview absence dominates retrieval problems."""
    if not overview_intervals:
        return BRANCH_LOCATION_UNKNOWN
    if search_failed or not search_regions:
        return BRANCH_RETRIEVAL_FAILED
    return BRANCH_OVERLAP if overlaps else BRANCH_NO_OVERLAP


def render_plan_prompt(plan: dict) -> str:
    """Render the plan for the answer model.

    Only adopted anchors and the overview observation are shown. Unused retrieval
    candidates stay in the audit log and never become extra visual evidence.
    """
    branch = plan["branch"]
    restricted = (plan.get("options") or {}).get("restrict_visual_observations", True)
    lines = ["Pre-inspection results (both location sources ran before any targeted inspection)."]
    overview_text = (plan.get("overview_raw") or "").strip()
    if overview_text:
        lines += [
            "", "[Overview: full-video uniform sample]", overview_text, "",
            "The overview is a coarse sample; treat its interpretations as unverified.",
        ]
    if branch == BRANCH_OVERLAP:
        lines += ["", "[Overlap anchors: overview and global retrieval agree on these intervals]"]
        for position, anchor in enumerate(plan["selected_overlaps"], 1):
            similarity = anchor.get("similarity")
            score = f"{similarity:.3f}" if isinstance(similarity, float) else "n/a"
            lines.append(
                f"{position}. {anchor['observed_start']:.1f}s to "
                f"{anchor['observed_end']:.1f}s (retrieval similarity {score})"
            )
        lines += [
            "",
            "Inspect these anchors with clip_skim or frame_inspect, in this order.",
            "semantic_search is unavailable for the rest of this question; do not request it.",
            "Overlap only means both sources point at the same place, not that the answer is correct.",
        ]
        if restricted:
            lines.append(
                "Only these anchors may be inspected; clip_skim and frame_inspect "
                "requests outside them are rejected."
            )
    elif branch == BRANCH_NO_OVERLAP:
        lines += ["", "[Global retrieval did not overlap the overview intervals]"]
        lines += _render_overview_anchors(plan)
        lines += [
            "",
            "Continue with the overview locations above only. Do not chase retrieval-only",
            "locations and do not request semantic_search again; it is unavailable.",
        ]
        if restricted:
            lines += _restriction_lines(plan)
    elif branch == BRANCH_RETRIEVAL_FAILED:
        lines += ["", "[Global retrieval failed or returned no candidates]"]
        lines += _render_overview_anchors(plan)
        lines += [
            "",
            "Continue from the overview observation and the overview locations above.",
            "semantic_search is unavailable for the rest of this question.",
        ]
        if restricted:
            lines += _restriction_lines(plan)
    else:  # overview_location_unknown
        lines += [
            "",
            "[Overview did not cite a usable time interval]",
            "Continue from the overview observation only. Do not invent timestamps and do not",
            "request semantic_search again; it is unavailable.",
        ]
    return "\n".join(lines)


def _restriction_lines(plan: dict) -> list[str]:
    lines = [
        "Only the overview locations above may be inspected; clip_skim and "
        "frame_inspect requests outside them are rejected.",
    ]
    if any(interval.get("point") for interval in plan.get("overview_intervals") or []):
        lines.append(
            "A point can be checked with frame_inspect; clip_skim needs a non-zero interval."
        )
    return lines


def _render_overview_anchors(plan: dict) -> list[str]:
    lines: list[str] = []
    intervals = plan.get("overview_intervals") or []
    if not intervals:
        return lines
    lines.append("Overview candidate locations:")
    for position, interval in enumerate(intervals, 1):
        if interval.get("point"):
            lines.append(
                f"{position}. {interval['start']:.1f}s (point; basis {interval['basis']})"
            )
        else:
            lines.append(
                f"{position}. {interval['start']:.1f}s to {interval['end']:.1f}s "
                f"(basis {interval['basis']})"
            )
    return lines
