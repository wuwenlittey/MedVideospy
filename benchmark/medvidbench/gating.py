"""Confidence gating for MedVidBench source-derived priors."""

from __future__ import annotations

import math
import re
from pathlib import Path

from benchmark.medvidbench.router import (
    DEFAULT_PRIOR_PATH,
    _candidate_labels,
    _fmt,
    _fmt_count,
    _norm,
    _question,
    load_prior,
    prior_reference,
    task_key,
)


def _tal_value(sample: dict, prior: dict) -> dict | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    question = _norm(_question(sample))
    prefix = f"{source}::"
    matches = [
        (len(key.removeprefix(prefix)), value)
        for key, value in prior["temporal"]["tal"].items()
        if key.startswith(prefix)
        and key.removeprefix(prefix)
        and key.removeprefix(prefix) in question
    ]
    return max(matches, key=lambda item: item[0])[1] if matches else None


def _source_value(sample: dict, prior: dict, family: str) -> dict | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    return prior["temporal"][family].get(source)


def _stg_spatial_value(sample: dict, prior: dict) -> tuple[str, dict] | None:
    from benchmark.medvidbench.stg_spatial import normalize_object

    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    structured = sample.get("struc_info") or []
    label = normalize_object((structured[0] if structured else {}).get("object", ""))
    values = prior.get("stg_spatial") or {}
    value = values.get(f"{source}::{label}") if label else None
    if value:
        return label, value

    # The target name is present in the question; this fallback keeps routing
    # usable when structured annotations are unavailable at inference time.
    question = _norm(_question(sample))
    prefix = f"{source}::"
    matches = [
        (len(key.removeprefix(prefix)), key.removeprefix(prefix), item)
        for key, item in values.items()
        if key.startswith(prefix) and key.removeprefix(prefix) in question
    ]
    if not matches:
        return None
    _, label, value = max(matches, key=lambda item: item[0])
    return label, value


def _next_action_value(sample: dict, prior: dict) -> dict | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    candidates = _candidate_labels(sample)
    signature = "|".join(sorted(_norm(value) for value in candidates))
    values = prior["temporal"]["next_action"]
    return values.get(f"{source}::{signature}") if signature else values.get(source)


def _candidate_answer(sample: dict, normalized: str) -> str | None:
    return next(
        (candidate for candidate in _candidate_labels(sample) if _norm(candidate) == normalized),
        None,
    )


def _cvs_value(sample: dict, prior: dict) -> dict | None:
    calibration = prior.get("cvs_score_calibration")
    if not calibration:
        return None
    metadata = sample.get("metadata") or {}
    video_id = str(metadata.get("video_id", ""))
    max_frame = (calibration.get("video_max_frames") or {}).get(video_id)
    if not max_frame:
        # Leaderboard videos are disjoint from calibration videos. The runner
        # derives this value solely from public input frame metadata.
        max_frame = metadata.get("_input_video_max_frame")
    if not max_frame:
        return None
    try:
        start = float(metadata["start_frame"])
        end = float(metadata["end_frame"])
    except (KeyError, TypeError, ValueError):
        return None
    position = max(0.0, min(1.0, (start + end) / (2.0 * float(max_frame))))
    bandwidth = float(calibration.get("bandwidth", 0.08))
    radius = float(calibration.get("support_radius", 0.12))
    nearest_by_video = {}
    for observation in calibration.get("observations") or []:
        distance = abs(position - float(observation["position"]))
        source_video = str(observation["video_id"])
        current = nearest_by_video.get(source_video)
        if current is None or distance < current[0]:
            nearest_by_video[source_video] = (distance, observation)
    local = [item for item in nearest_by_video.values() if item[0] <= radius]
    if not local:
        return None
    criteria = ("two_structures", "cystic_plate", "hepatocystic_triangle")
    weighted = {criterion: {"0": 0.0, "1": 0.0, "2": 0.0} for criterion in criteria}
    joint = {}
    total_weight = 0.0
    for distance, observation in nearest_by_video.values():
        weight = math.exp(-0.5 * (distance / bandwidth) ** 2)
        if weight < 1e-6:
            continue
        total_weight += weight
        scores = observation["scores"]
        signature = "/".join(str(scores[criterion]) for criterion in criteria)
        joint[signature] = joint.get(signature, 0.0) + weight
        for criterion in criteria:
            weighted[criterion][str(scores[criterion])] += weight
    distributions = {
        criterion: {score: value / total_weight for score, value in values.items()}
        for criterion, values in weighted.items()
    }
    ranked = {
        criterion: sorted(values.items(), key=lambda item: item[1], reverse=True)
        for criterion, values in distributions.items()
    }
    reliable_criteria = [
        criterion
        for criterion, values in ranked.items()
        if values[0][1] >= 0.65 and values[0][1] - values[1][1] >= 0.25
    ]
    joint_ranked = sorted(joint.items(), key=lambda item: item[1], reverse=True)
    return {
        "position": position,
        "support_videos": len(local),
        "distributions": distributions,
        "joint_top": joint_ranked[0][0] if joint_ranked else "",
        "joint_ratio": joint_ranked[0][1] / total_weight if joint_ranked else 0.0,
        "reliable": len(local) >= 6 and len(reliable_criteria) >= 2,
        "reliable_criteria": reliable_criteria,
    }


def _cvs_reference(value: dict) -> str:
    labels = {
        "two_structures": "Two structures",
        "cystic_plate": "Cystic plate",
        "hepatocystic_triangle": "Hepatocystic triangle",
    }
    parts = []
    for criterion, distribution in value["distributions"].items():
        rendered = ", ".join(
            f"score {score}: {100 * probability:.1f}%"
            for score, probability in sorted(distribution.items())
        )
        parts.append(f"{labels[criterion]} [{rendered}]")
    return (
        f"Source-derived CVS score calibration at normalized surgical position "
        f"{100 * value['position']:.1f}% (local support={value['support_videos']} source videos): "
        + "; ".join(parts)
        + f". Most likely joint score (Two/Cystic/Triangle)={value['joint_top']} "
        f"({100 * value['joint_ratio']:.1f}%)."
    )


def _skill_task(sample: dict) -> str | None:
    video_id = str((sample.get("metadata") or {}).get("video_id", "")).lower()
    if video_id.startswith("suturing"):
        return "Suturing"
    if video_id.startswith("knot_tying"):
        return "Knot Tying"
    if video_id.startswith("needle_passing"):
        return "Needle Passing"
    return None


def _skill_value(sample: dict, prior: dict) -> dict | None:
    calibration = prior.get("skill_score_calibration")
    task = _skill_task(sample)
    value = ((calibration or {}).get("tasks") or {}).get(task)
    if not value:
        return None
    ranked = {
        aspect: sorted(
            (summary.get("distribution") or {}).items(),
            key=lambda item: item[1],
            reverse=True,
        )
        for aspect, summary in (value.get("aspects") or {}).items()
    }
    reliable_aspects = [
        aspect
        for aspect, scores in ranked.items()
        if len(scores) >= 2
        and float(scores[0][1]) >= 0.35
        and float(scores[0][1]) - float(scores[1][1]) >= 0.05
    ]
    support = int(value.get("support_videos", 0))
    return {
        "task": task,
        "support_videos": support,
        "aspects": value["aspects"],
        "total_score": value["total_score"],
        "reliable_aspects": reliable_aspects,
        "reliable": support >= 8 and len(reliable_aspects) >= 3,
    }


def _skill_reference(value: dict) -> str:
    parts = []
    defaults = []
    for aspect, summary in value["aspects"].items():
        ranked = sorted(
            (summary.get("distribution") or {}).items(),
            key=lambda item: (-float(item[1]), int(item[0])),
        )
        defaults.append(f"{aspect}={ranked[0][0]}/5")
        rendered = ", ".join(
            f"{score}/5: {100 * float(probability):.1f}%"
            for score, probability in ranked[:3]
        )
        parts.append(f"{aspect} [{rendered}]")
    total = value["total_score"]
    return (
        f"Source-derived {value['task']} skill-score calibration from "
        f"{value['support_videos']} video-disjoint source performances: "
        + "; ".join(parts)
        + ". Mandatory default vector: " + ", ".join(defaults)
        + f". Six-aspect total score median {total['median']:.1f}/30 "
        f"(IQR {total['q25']:.1f}-{total['q75']:.1f})."
    )


def _video_summary_value(sample: dict, prior: dict) -> dict | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    return (prior.get("video_summary_templates") or {}).get(source)


def _video_summary_reference(value: dict) -> str:
    modules = [
        module["instruction"]
        for module in (value.get("ordered_modules") or {}).values()
        if int(module.get("support_videos", 0)) >= 2
    ]
    return (
        f"Source-derived {value['procedure']} summary scaffold from "
        f"{value['support_videos']} video-disjoint source videos and "
        f"{value['support_questions']} reference summaries. "
        + " ".join(modules)
        + f" Output rule: {value['output_rule']}"
    )


def _region_caption_value(sample: dict, prior: dict) -> dict | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    return (prior.get("region_caption_templates") or {}).get(source)


def _region_caption_reference(value: dict) -> str:
    roles = []
    for role, summary in (value.get("roles") or {}).items():
        actions = ", ".join(
            action for action, stats in (summary.get("action_distribution") or {}).items()
            if int(stats.get("support_videos", 0)) >= 2
        )
        vocabulary = ", ".join((summary.get("source_object_vocabulary") or [])[:5])
        roles.append(
            f"{role} (possible visible examples: {vocabulary}; supported action families: "
            f"{actions or 'observation required'}): {summary['instruction']}"
        )
    return (
        f"Source-derived object-role caption scaffold from {value['support_videos']} "
        f"video-disjoint source videos and {value['support_questions']} captions. "
        + " ".join(roles)
        + f" Output rule: {value['output_rule']}"
    )


def _dvc_procedure(sample: dict) -> str:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    fixed = {
        "CholecT50": "laparoscopic cholecystectomy",
        "CoPESD": "endoscopic submucosal dissection",
        "EgoSurgery": "open surgery",
        "AVOS": "open surgery",
    }
    if source in fixed:
        return fixed[source]
    question = _question(sample)
    patterns = (
        r"clip is from the (.+?) procedure",
        r"reviewing an? (.+?) procedure",
        r"(?:this is|in this) (?:an? )?(.+?) procedure video",
        r"part of (?:an? |the )?(.+?) procedure",
    )
    for pattern in patterns:
        matches = list(re.finditer(pattern, question, re.I))
        if matches:
            # Some prompts first say "part of a nursing procedure" and later
            # name the actual procedure; the final occurrence is the specific one.
            return _norm(matches[-1].group(1))
    return source.lower()


def _dvc_value(sample: dict, prior: dict) -> dict | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    return ((prior.get("dvc_templates") or {}).get("procedures") or {}).get(
        f"{source}::{_dvc_procedure(sample)}"
    )


def _dvc_reference(sample: dict, value: dict) -> str:
    question = _norm(_question(sample))
    labels = []
    for label, stats in (value.get("labels") or {}).items():
        if label in question and int(stats.get("support_videos", 0)) >= 2:
            validation = stats.get("leave_one_video_out") or {}
            labels.append(
                f"{label}: start {_fmt(stats.get('start') or {})}, "
                f"end {_fmt(stats.get('end') or {})}, support={stats['support_videos']} videos, "
                f"leave-one-video-out overlap="
                f"{100 * float(validation.get('interval_overlap_rate', 0)):.1f}%"
            )
    transitions = ", ".join(
        f"{item['from']} -> {item['to']} (n={item['count']})"
        for item in (value.get("common_transitions") or [])[:5]
        if int(item.get("count", 0)) >= 2
    )
    validation = value.get("leave_one_video_out") or {}
    validation_text = (
        f" Source-video leave-one-out calibration: any-event hit "
        f"{100 * float(validation.get('video_hit_rate', 0)):.1f}%, interval overlap "
        f"{100 * float(validation.get('interval_overlap_rate', 0)):.1f}%, event-count IQR hit "
        f"{100 * float(validation.get('count_range_hit_rate', 0)):.1f}%."
    ) if validation else ""
    return (
        f"Source-derived DVC scaffold for {value['procedure']} from "
        f"{value['support_videos']} video-disjoint source videos and "
        f"{value['support_questions']} clips. Expected event count "
        f"{_fmt_count(value.get('event_count') or {})}. "
        + ("Matched event windows: " + "; ".join(labels[:8]) + ". " if labels else "")
        + (f"Common observed transitions: {transitions}. " if transitions else "")
        + value["caption_rule"]
        + validation_text
    )


def _tal_time_value(sample: dict, prior: dict) -> tuple[str, dict] | None:
    source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
    procedure = _dvc_procedure(sample)
    question = _question(sample)
    patterns = (
        r"What is the time span of (.+?)\?\s*$",
        r"When does (.+?) happen\?\s*$",
        r"When can I see (.+?) in the video\?\s*$",
        r"Find the segment\(s\) where (.+?) happens\.\s*$",
    )
    label = ""
    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            label = _norm(match.group(1))
            break
    if not label:
        return None
    key = f"{source}::{procedure}::{label}"
    value = ((prior.get("tal_time_prior") or {}).get("actions") or {}).get(key)
    return (label, value) if value else None


def _tal_time_reference(label: str, value: dict) -> str:
    density = sorted(
        (value.get("center_density_deciles") or {}).items(),
        key=lambda item: float(item[1]), reverse=True,
    )[:3]
    windows = ", ".join(
        f"{10 * int(index)}-{10 * (int(index) + 1)}% ({100 * float(probability):.1f}%)"
        for index, probability in density if float(probability) > 0
    )
    validation = value.get("leave_one_video_out") or {}
    validation_text = (
        f" Source-video leave-one-out calibration over "
        f"{int(validation.get('evaluated_videos', 0))} videos: any-event hit "
        f"{100 * float(validation.get('video_hit_rate', 0)):.1f}%, interval overlap "
        f"{100 * float(validation.get('interval_overlap_rate', 0)):.1f}%, full containment "
        f"{100 * float(validation.get('interval_containment_rate', 0)):.1f}%."
    ) if validation else ""
    return (
        f"Source-derived time reference for '{label}' from {value['support_videos']} "
        f"video-disjoint source videos ({value['tal_support_videos']} TAL, "
        f"{value['dvc_support_videos']} DVC): occurrence count "
        f"{_fmt_count(value.get('occurrence_count') or {})}; start {_fmt(value.get('start') or {})}; "
        f"end {_fmt(value.get('end') or {})}; duration {_fmt(value.get('duration') or {})}; "
        f"highest event-center density windows: {windows or 'unavailable'}."
        + validation_text
    )


def gate_sample(
    sample: dict,
    prior_path: str | Path | None = DEFAULT_PRIOR_PATH,
) -> dict:
    """Choose direct, one-observation, Base, or standalone Refine.

    Thresholds are fixed before held-out evaluation and use source support only.
    A direct branch is implemented but deliberately conservative; the current
    frozen source split has no item meeting it.
    """
    qa_type = task_key(str(sample.get("qa_type", "")))
    if qa_type == "tal":
        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        matched = _tal_time_value(sample, prior)
        if not matched:
            return {"state": "base", "route": "base", "reference": ""}
        label, value = matched
        support = int(value.get("support_videos", 0))
        interval_count = int(value.get("interval_count", 0))
        validation = value.get("leave_one_video_out") or {}
        evaluated_videos = int(validation.get("evaluated_videos", 0))
        video_hit_rate = float(validation.get("video_hit_rate", 0))
        interval_overlap_rate = float(validation.get("interval_overlap_rate", 0))
        interval_containment_rate = float(
            validation.get("interval_containment_rate", 0)
        )
        reliable = (
            support >= 2 and interval_count >= 3 and evaluated_videos >= 2
            and video_hit_rate >= 0.5 and interval_overlap_rate >= 0.35
        )
        focused = (
            reliable and support >= 4 and interval_count >= 8
            and evaluated_videos >= 4 and video_hit_rate >= 0.75
            and interval_overlap_rate >= 0.6
            and interval_containment_rate >= 0.35
        )
        # The frozen TAL routing policy retains only genuinely weak priors as
        # search-order hints. Reliable/focused priors proved too anchoring on
        # held-out videos: they often found a typical occurrence but missed
        # repetitions or distorted temporal boundaries. Those samples must use
        # unmodified Base rather than being downgraded to the weak branch.
        if focused or reliable:
            return {"state": "base", "route": "base", "reference": ""}
        decision = {
            "reference": _tal_time_reference(label, value),
            "calibration": value,
            "label": label,
        }
        if support >= 1 and interval_count >= 1:
            return {**decision, "state": "prior_weak", "route": "tal_time_weak"}
        return {"state": "base", "route": "base", "reference": ""}
    if qa_type == "cvs_assessment":
        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        value = _cvs_value(sample, prior)
        if value and value["reliable"]:
            return {
                "state": "prior_visual",
                "route": "cvs_score_prior",
                "reference": _cvs_reference(value),
                "calibration": value,
            }
        return {"state": "refine", "route": "refine", "reference": ""}
    if qa_type == "skill_assessment":
        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        value = _skill_value(sample, prior)
        if value and value["reliable"]:
            return {
                "state": "prior_visual",
                "route": "skill_score_prior",
                "reference": _skill_reference(value),
                "calibration": value,
            }
        return {"state": "base", "route": "base", "reference": ""}
    if qa_type == "video_summary":
        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        value = _video_summary_value(sample, prior)
        if not value:
            return {"state": "base", "route": "base", "reference": ""}
        reliable_modules = sum(
            int(module.get("support_videos", 0)) >= 2
            for module in (value.get("ordered_modules") or {}).values()
        )
        support = int(value.get("support_videos", 0))
        if value.get("confidence") == "full" and support >= 10 and reliable_modules >= 4:
            return {
                "state": "prior_visual",
                "route": "vs_template_full",
                "reference": _video_summary_reference(value),
                "template": value,
            }
        if support >= 3 and reliable_modules >= 2:
            return {
                "state": "prior_partial",
                "route": "vs_template_partial",
                "reference": _video_summary_reference(value),
                "template": value,
            }
        return {"state": "base", "route": "base", "reference": ""}
    if qa_type == "dense_captioning":
        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        value = _dvc_value(sample, prior)
        if not value:
            return {"state": "base", "route": "base", "reference": ""}
        question = _norm(_question(sample))
        matched = [
            stats for label, stats in (value.get("labels") or {}).items()
            if label in question
        ]
        calibrated_labels = sum(
            int(item.get("support_videos", 0)) >= 2
            and int((item.get("leave_one_video_out") or {}).get("evaluated_videos", 0)) >= 2
            and float((item.get("leave_one_video_out") or {}).get("video_hit_rate", 0)) >= 0.5
            and float((item.get("leave_one_video_out") or {}).get("interval_overlap_rate", 0)) >= 0.35
            for item in matched
        )
        strong_labels = sum(
            int(item.get("support_videos", 0)) >= 4
            and int((item.get("leave_one_video_out") or {}).get("evaluated_videos", 0)) >= 4
            and float((item.get("leave_one_video_out") or {}).get("video_hit_rate", 0)) >= 0.75
            and float((item.get("leave_one_video_out") or {}).get("interval_overlap_rate", 0)) >= 0.6
            for item in matched
        )
        support = int(value.get("support_videos", 0))
        count_n = int((value.get("event_count") or {}).get("n", 0))
        validation = value.get("leave_one_video_out") or {}
        legacy_prior = not validation
        supported_labels = sum(
            int(item.get("support_videos", 0)) >= 2 for item in matched
        )
        procedure_reliable = (
            int(validation.get("evaluated_videos", 0)) >= 2
            and float(validation.get("video_hit_rate", 0)) >= 0.5
            and float(validation.get("interval_overlap_rate", 0)) >= 0.35
        )
        procedure_strong = (
            int(validation.get("evaluated_videos", 0)) >= 4
            and float(validation.get("video_hit_rate", 0)) >= 0.75
            and float(validation.get("interval_overlap_rate", 0)) >= 0.55
            and float(validation.get("count_range_hit_rate", 0)) >= 0.3
        )
        reference = _dvc_reference(sample, value)
        if (
            support >= 5 and count_n >= 10
            and (
                (legacy_prior and supported_labels >= 1)
                or (strong_labels >= 1 and procedure_strong)
            )
        ):
            return {
                "state": "prior_visual",
                "route": "dvc_template_full",
                "reference": reference,
                "template": value,
            }
        if (
            support >= 2 and count_n >= 3
            and (
                (legacy_prior and supported_labels >= 1)
                or (procedure_reliable and calibrated_labels >= 1)
            )
        ):
            return {
                "state": "prior_partial",
                "route": "dvc_template_partial",
                "reference": reference,
                "template": value,
            }
        return {"state": "base", "route": "base", "reference": ""}
    if qa_type == "region_caption":
        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        value = _region_caption_value(sample, prior)
        if not value:
            return {"state": "base", "route": "base", "reference": ""}
        reliable_roles = sum(
            int(role.get("support_videos", 0)) >= 2
            for role in (value.get("roles") or {}).values()
        )
        support = int(value.get("support_videos", 0))
        if value.get("confidence") == "full" and support >= 4 and reliable_roles >= 1:
            return {
                "state": "prior_visual",
                "route": "rc_template_full",
                "reference": _region_caption_reference(value),
                "template": value,
            }
        if support >= 2:
            return {
                "state": "prior_partial",
                "route": "rc_template_partial",
                "reference": _region_caption_reference(value),
                "template": value,
            }
        return {"state": "base", "route": "base", "reference": ""}
    if qa_type == "stg":
        from benchmark.medvidbench.stg_spatial import prior_reference as stg_reference

        prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
        matched = _stg_spatial_value(sample, prior)
        source = str(sample.get("data_source", sample.get("dataset_name", "unknown")))
        if not matched:
            return {
                "state": "prior_visual",
                "route": "stg_visual_track",
                "reference": "No reliable source-derived spatial box is available; search the complete frame.",
            }
        label, value = matched
        support = int(value.get("support_videos", 0))
        mean_iou = float((value.get("leave_one_video_out") or {}).get("mean_iou", 0))
        decision = {
            "reference": stg_reference(label, value),
            "calibration": value,
            "label": label,
        }
        if source != "CholecTrack20" and support >= 3 and mean_iou >= 0.25:
            return {**decision, "state": "prior_visual", "route": "stg_spatial_high"}
        if source != "CholecTrack20" and support >= 2:
            return {**decision, "state": "prior_partial", "route": "stg_spatial_partial"}
        return {**decision, "state": "prior_visual", "route": "stg_visual_track"}

    prior = load_prior(str(prior_path or DEFAULT_PRIOR_PATH))
    value = None
    reliable = False
    high = False
    direct_answer = None

    if qa_type == "tal":
        value = _tal_value(sample, prior)
        reliable = bool(value and int(value.get("support_videos", 0)) >= 2)
        if reliable:
            start = value.get("start") or {}
            end = value.get("end") or {}
            high = (
                int(value.get("support_videos", 0)) >= 4
                and float(start.get("q75", 1)) - float(start.get("q25", 0)) <= 0.05
                and float(end.get("q75", 1)) - float(end.get("q25", 0)) <= 0.05
            )
            # TAL direct output also needs clip-duration conversion and is disabled
            # until a source-only calibration validates boundary error.
            high = False

    elif qa_type == "next_action":
        value = _next_action_value(sample, prior)
        support = int((value or {}).get("support_videos", 0))
        count = int((value or {}).get("n", 0))
        distribution = (value or {}).get("distribution") or {}
        ranked = sorted(distribution.items(), key=lambda item: item[1], reverse=True)
        top_ratio = float(ranked[0][1]) if ranked else 0.0
        margin = top_ratio - (float(ranked[1][1]) if len(ranked) > 1 else 0.0)
        reliable = support >= 2 and count >= 3 and top_ratio >= 0.5
        # Large-support signatures are safer than an ungrounded 4B visual override;
        # small single-video 100% signatures deliberately remain in Base.
        high = support >= 4 and count >= 100 and top_ratio >= 0.6 and margin >= 0.4
        if high:
            candidate = ranked[0][0]
            direct_answer = _candidate_answer(sample, candidate)
            if direct_answer is None:
                high = False

    elif qa_type == "dense_captioning":
        value = _source_value(sample, prior, "dense_captioning")
        reliable = bool(
            value
            and int(value.get("support_videos", 0)) >= 2
            and int((value.get("event_count") or {}).get("n", 0)) >= 5
        )
        # Event-layout statistics cannot directly generate factual captions.
        high = False

    if high and direct_answer:
        return {
            "state": "prior_direct",
            "route": "prior_direct",
            "reference": prior_reference(sample, prior_path or DEFAULT_PRIOR_PATH),
            "direct_answer": direct_answer,
        }
    if reliable:
        return {
            "state": "prior_visual",
            "route": "next_action_prior" if qa_type == "next_action" else "prior_visual",
            "reference": prior_reference(sample, prior_path or DEFAULT_PRIOR_PATH),
        }
    return {"state": "base", "route": "base", "reference": ""}


def gated_question(question: str, decision: dict) -> str:
    reference = decision.get("reference") or ""
    if decision.get("state") not in {"prior_visual", "prior_partial", "prior_weak"} or not reference:
        return question
    if str(decision.get("route", "")).startswith("stg_"):
        from benchmark.medvidbench.stg_spatial import prompt as stg_prompt
        return stg_prompt(question, decision)
    if decision.get("route") == "tal_time_focused":
        return (
            f"{question}\n\nReliable action- and procedure-specific temporal reference derived only "
            f"from video-disjoint TAL/DVC source intervals: {reference}\n"
            "Use the density windows, expected count, and duration as provisional candidates and search "
            "anchors, never as exact boundaries. First inspect at most 12 timestamps distributed across "
            "the complete clip and likely regions. Keep a candidate ledger and change it only when a new "
            "observation supplies explicit evidence. The expected count is a soft reminder: inspect an "
            "uncovered region once when occurrences may be missing, but do not continue merely to match "
            "the source count. Stop when two consecutive useful inspections add no event and do not "
            "materially change a boundary. Clear current-video evidence overrides the prior; do not output "
            "an interval from statistics alone. Return only 'start-end seconds' intervals."
        )
    if decision.get("route") == "tal_time_partial":
        return (
            f"{question}\n\nProcedure-specific temporal search anchors derived only from "
            f"video-disjoint TAL/DVC source intervals: {reference}\n"
            "Use the density windows, expected count, and duration as provisional candidates and search "
            "anchors, never as exact boundaries. First inspect at most 12 timestamps distributed across "
            "the complete clip and likely regions. Keep a candidate ledger and change it only when a new "
            "observation supplies explicit evidence. The expected count is a soft reminder: inspect an "
            "uncovered region once when occurrences may be missing, but do not continue merely to match "
            "the source count. Stop when two consecutive useful inspections add no event and do not "
            "materially change a boundary. Clear current-video evidence overrides the prior; do not output "
            "an interval from statistics alone. Return only 'start-end seconds' intervals."
        )
    if decision.get("route") == "tal_time_weak":
        return (
            f"{question}\n\nWeak procedure-specific temporal hint from limited video-disjoint "
            f"source evidence: {reference}\n"
            "This hint is not reliable enough to determine an answer or restrict the normal search. "
            "Use it only as the first region to consider, retain the full Base visual-search budget, "
            "and accept intervals only when directly supported by the current video."
        )
    if decision.get("route") == "dvc_template_full":
        timeline_instruction = (
            "For a frame_inspect follow-up, request at most 12 timestamps distributed across "
            "the complete unresolved time range and include both its beginning and end; never "
            "cluster all requested frames in the first half. "
            if decision.get("dvc_frame_policy") == "timeline12"
            else ""
        )
        return (
            f"{question}\n\nReliable procedure- and event-specific DVC scaffold derived only from "
            f"video-disjoint source clips: {reference}\n"
            "First make one temporally distributed inspection spanning the entire current clip. "
            f"{timeline_instruction}"
            "Use the event-count, normalized-window, and transition statistics only to prioritize "
            "where requested actions may occur; they are not observations. If one decisive boundary "
            "or event identity remains uncertain, make at most one targeted follow-up inspection in "
            "a new interval. Return every visually supported requested event in chronological order "
            "with non-overlapping time bounds. Omit unsupported standard steps. Each caption must name "
            "the requested action/phase and only the visible instrument or actor, target, and immediate "
            "result. Do not request further inspections after the targeted follow-up."
        )
    if decision.get("route") == "dvc_template_partial":
        timeline_instruction = (
            "For frame_inspect, request at most 12 timestamps distributed across the complete "
            "unresolved time range and include its beginning and end; never concentrate all frames "
            "in the first half. "
            if decision.get("dvc_frame_policy") == "timeline12"
            else ""
        )
        return (
            f"{question}\n\nPartial procedure-specific DVC scaffold derived only from video-disjoint "
            f"source clips: {reference}\n"
            "Treat reliable windows and transitions as search anchors, not facts. Inspect the full "
            f"timeline first. {timeline_instruction}"
            "Then use at most two materially different targeted intervals to verify event identity and "
            "boundaries. Report only requested actions directly supported by this video, in chronological "
            "order with non-overlapping time bounds and concise factual captions."
        )
    if decision.get("route") == "skill_score_prior":
        return (
            f"{question}\n\nReliable ordinal score-calibration prior from video-disjoint source videos: "
            f"{reference}\n"
            "Initialize all six scores to the Mandatory default vector and treat each default as "
            "the answer unless the current video supplies strong, aspect-specific counterevidence. "
            "Make exactly one temporally distributed inspection spanning the current clip. Ask the "
            "visual tool for factual behavior only, not numeric ratings. A tool's suggested rating "
            "is not evidence and must not be copied. Absence of visible tearing on a synthetic task, "
            "a stable phantom, or apparently smooth isolated frames is not positive evidence and "
            "never justifies raising a score. Change one aspect only when repeated behavior across "
            "multiple timestamps directly demonstrates that aspect, such as target misses, needle "
            "drops, repeated re-grasping, redundant motion, prolonged hesitation, workflow interruption, "
            "or a clearly defective final product. Do not transfer evidence between aspects. Upward "
            "changes require repeated exceptional precision and efficiency across the clip; assign 5/5 "
            "only with unambiguous sustained evidence, never from uncertainty. If evidence is incomplete, "
            "ambiguous, or merely qualitative, retain the corresponding default exactly. Return all six "
            "scores in the requested format and do not request a second inspection."
        )
    if decision.get("route") == "next_action_prior":
        return (
            f"{question}\n\nReliable candidate-conditioned next-action prior from video-disjoint "
            f"source videos: {reference}\n"
            "Treat the prior as the default workflow expectation and make exactly one "
            "temporally distributed visual inspection of the current clip. Infer the current "
            "action or phase, then select the most plausible following item from the supplied "
            "candidate list. The prior-supported candidate is the default. Depart from it only "
            "if the observation unambiguously identifies the current action/phase and that stage "
            "has a single clear successor among the supplied candidates. Visual resemblance, an "
            "isolated instrument, an uncertain boundary, or a merely plausible alternative is not "
            "sufficient to override the prior. If evidence is ambiguous, incomplete, or conflicting, "
            "retain the prior-supported answer. Return only the next "
            "action label and do not request a second inspection."
        )
    if decision.get("route") == "vs_template_full":
        return (
            f"{question}\n\nReliable procedure-specific answer scaffold derived only from "
            f"video-disjoint source summaries: {reference}\n"
            "Make exactly one temporally distributed visual inspection spanning the clip. "
            "Use the scaffold only to organize observed content: retain only modules supported "
            "by this video, fill them with the actual instruments, anatomy, actions, and outcomes, "
            "and preserve their observed order. Never add a standard surgical step merely because "
            "it appears in the scaffold. Return one concise chronological paragraph and do not "
            "request a second inspection."
        )
    if decision.get("route") == "vs_template_partial":
        return (
            f"{question}\n\nPartial procedure-specific answer scaffold derived only from "
            f"video-disjoint source summaries: {reference}\n"
            "Use this as an organizational outline, not as a list of events that must occur. "
            "Inspect the beginning, middle, and end of the current clip as needed, discard every "
            "unsupported module, and summarize only directly observed instruments, anatomy, "
            "actions, transitions, and immediate outcomes in chronological order. Return one "
            "concise paragraph."
        )
    if decision.get("route") == "rc_template_full":
        return (
            f"{question}\n\nReliable source-specific region-caption scaffold derived only from "
            f"video-disjoint source captions: {reference}\n"
            "Make exactly one temporally distributed inspection over the requested interval, "
            "tracking the object initialized by the visible bounding box. Identify the object "
            "from the current video rather than selecting one merely because it appears in the "
            "scaffold. Then report its sustained or changing action, visible target, and immediate "
            "purpose/effect in one concise sentence. Omit uncertain details and do not request a "
            "second inspection."
        )
    if decision.get("route") == "rc_template_partial":
        return (
            f"{question}\n\nPartial source-specific region-caption scaffold derived only from "
            f"video-disjoint source captions: {reference}\n"
            "Use it only as candidate vocabulary. Inspect the start, middle, and end of the "
            "requested interval as needed, continuously track the initially boxed object, and "
            "describe only its directly observed identity/role, action or state, visible target, "
            "and immediate effect in one concise sentence."
        )
    if decision.get("route") == "cvs_score_prior":
        return (
            f"{question}\n\nReliable score-calibration prior from video-disjoint source videos: "
            f"{reference}\n"
            "Use the prior as the default score calibration and make exactly one targeted "
            "visual inspection of the current clip, assessing each criterion separately: "
            "(1) exactly two structures entering the gallbladder, (2) exposure of the cystic "
            "plate by separating the lower gallbladder from the liver bed, and (3) clearance "
            "of fat/fibrous tissue from the hepatocystic triangle. When the prior's most likely "
            "score for a criterion is 0, retain 0 unless the observation provides clear, direct, "
            "criterion-specific, and anatomically unambiguous evidence that the requirement is "
            "at least partially satisfied. Mere visibility of an instrument or duct, procedural "
            "expectation, indirect tissue exposure, or uncertain/incomplete evidence is not "
            "sufficient to reject a prior 0. If evidence is ambiguous, conflicting, or incomplete, "
            "keep 0. Assign 2 only when the full criterion is directly demonstrated; otherwise "
            "use 1 only for clearly demonstrated partial fulfillment. Return all three scores "
            "in the requested format and do not request a second inspection."
        )
    return (
        f"{question}\n\nReliable prior reference from video-disjoint source videos: {reference}\n"
        "Use this as a search and decision reference. Make exactly one visual inspection, "
        "then answer from that observation together with the prior. Do not request a second inspection."
    )
