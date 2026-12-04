"""Query-guided visual overview using existing clip embeddings."""

import numpy as np

from videospy.model import ModelClient
from videospy.utils import sampled_subtitles_text


semantic_overview_tool = {
    "type": "function",
    "function": {
        "name": "semantic_overview",
        "description": (
            "Retrieve and visually understand specific events relevant to a query, "
            "such as what happens and who or what is involved. Selects up to {top_k} "
            "relevant clips and inspects up to {num_frames} sampled frames in "
            "chronological order. Returns timestamped observations and sampling coverage. "
            "Coverage is limited to retrieved scenes; results cannot establish complete "
            "event counts, global event order, or absence. A different query can select "
            "different scenes."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The specific event to locate and the details to understand.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def execute_semantic_overview(config: dict, parameters: dict) -> str:
    from videospy.tools.images import frame_grid_content
    from videospy.tools.inspection import inspection_prompt, sampling_summary

    num_frames = config["num_frames"]
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames <= 0:
        raise ValueError("semantic_overview.num_frames must be a positive integer.")
    reader = parameters["vr"]
    fps = reader.get_avg_fps()
    clips = sorted(
        parameters["video_index"].search(parameters["query"], top_k=config["top_k"]),
        key=lambda clip: clip["start_time"],
    )
    # Sample only indexed frames from retrieved clips, never the gaps between clips.
    index_for_timestamp = getattr(reader, "index_for_timestamp", None)
    timestamp_for_index = getattr(reader, "timestamp_for_index", None)
    indices = sorted({
        (
            int(index_for_timestamp(timestamp))
            if callable(index_for_timestamp)
            else round(timestamp * fps)
        )
        for clip in clips for timestamp in clip["frame_timestamps"]
        if 0 <= (
            int(index_for_timestamp(timestamp))
            if callable(index_for_timestamp)
            else round(timestamp * fps)
        ) < len(reader)
    })
    if not indices:
        raise ValueError("No retrieved frames to inspect; no visual evidence was collected.")
    positions = np.linspace(0, len(indices) - 1, min(num_frames, len(indices)), dtype=int)
    indices = [indices[position] for position in positions]
    timestamps = [
        float(timestamp_for_index(index)) if callable(timestamp_for_index) else index / fps
        for index in indices
    ]
    clip_ranges = ", ".join(
        f"{clip['start_time']:.1f}-{clip['end_time']:.1f}s" for clip in clips
    )
    coverage = (
        "Inspection mode: semantic_overview\n"
        f"Retrieved clips (video time): {clip_ranges}.\n"
        "Frames are query-selected and ordered chronologically, not verified keyframes. "
        "This is partial coverage, not a full-video overview; missing events and gaps "
        "cannot establish total counts or global event order.\n"
        + sampling_summary(timestamps, reader=reader)
    )
    context_seconds = config.get("subtitle_context_seconds", 0)
    subtitles = sampled_subtitles_text(
        parameters["subtitles"], timestamps,
        enabled=config.get("use_subtitles", True),
        context_seconds=context_seconds,
        start_time=0, end_time=getattr(reader, "duration", len(reader) / fps),
        reader=reader,
    )
    frames = reader.get_batch(indices).asnumpy()
    content = [{"type": "text", "text": coverage}]
    content.extend(frame_grid_content(frames, timestamps))
    content.append({"type": "text", "text": (
        f"Video subtitles near sampled frames (within ±{context_seconds:g}s):\n{subtitles}\n\n"
        f"{inspection_prompt(parameters)}"
        "Describe the retrieved content in chronological order, focusing on the query. "
        "Check whether the retrieved scenes actually match the requested event. "
        "Cite the supplied frame timestamps for visual claims. Quote provided subtitles "
        "with timestamps for dialogue claims; a visible person is not necessarily the speaker. "
        "Do not fill gaps between retrieved clips or assume these are all occurrences. "
        "Give a supported answer when evidence is sufficient; otherwise state what remains unknown."
    )})
    response = ModelClient(config["model"]).chat(
        messages=[{"role": "user", "content": content}]
    )
    return coverage + response["content"].strip()
