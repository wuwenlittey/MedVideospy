"""STG prompt helpers and normalized-to-native coordinate conversion."""

from __future__ import annotations

import re


BOX_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s+seconds:\s*\[([^\]]+)\]", re.I)


def normalize_object(value: object) -> str:
    return " ".join(str(value).lower().replace(",", " ").split("_track_")[0].split())


def prior_reference(label: str, value: dict) -> str:
    def interval(name: str) -> str:
        item = value[name]
        return f'{item["median"]:.3f} (IQR {item["q25"]:.3f}-{item["q75"]:.3f})'
    validation = value.get("leave_one_video_out") or {}
    return (
        f"Spatial prior for {label}: normalized center=({interval('center_x')}, "
        f"{interval('center_y')}), size=({interval('width')}, {interval('height')}), "
        f"support={value.get('support_videos', 0)} videos, leave-one-video-out "
        f"mean IoU={float(validation.get('mean_iou', 0)):.3f}."
    )


def prompt(question: str, decision: dict) -> str:
    reference = decision.get("reference") or "No reliable spatial prior is available."
    high = decision.get("route") == "stg_spatial_high"
    policy = (
        "Use the prior box as the default localization and change it only when the current frame "
        "clearly shows a tighter box around the requested target."
        if high else
        "Use the prior only to prioritize the initial search region; current-frame evidence determines the box."
    )
    return (
        f"{question}\n\n{reference}\n{policy} Make exactly one frame_inspect call containing every "
        "timestamp requested by the question. For each frame, locate the same requested object and "
        "return exactly one tight bounding box. Report coordinates in a 0-1000 normalized coordinate "
        "system where (0,0) is the top-left and (1000,1000) is the bottom-right, regardless of image "
        "resolution. Preserve target identity across timestamps; use the preceding location only as a "
        "continuity hint and reacquire from the full frame if the object moves. Output only lines in the "
        "form '<timestamp> seconds: [x1, y1, x2, y2]'."
    )


def to_native_prediction(prediction: str, width: int, height: int) -> str:
    lines, seen = [], set()
    for timestamp, raw in BOX_PATTERN.findall(prediction or ""):
        key = float(timestamp)
        if key in seen:
            continue
        try:
            values = [float(value.strip()) for value in raw.split(",")]
        except ValueError:
            continue
        if len(values) != 4:
            continue
        x1, y1, x2, y2 = values
        # STG prompts require 0..1000 coordinates; convert deterministically.
        x1, x2 = x1 * width / 1000.0, x2 * width / 1000.0
        y1, y2 = y1 * height / 1000.0, y2 * height / 1000.0
        x1, x2 = sorted((max(0.0, min(width - 1.0, x1)), max(0.0, min(width - 1.0, x2))))
        y1, y2 = sorted((max(0.0, min(height - 1.0, y1)), max(0.0, min(height - 1.0, y2))))
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{key:.1f} seconds: [{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}]")
        seen.add(key)
    return "\n".join(lines) if lines else prediction
