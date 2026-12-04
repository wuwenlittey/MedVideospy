import numpy as np

from videospy.model import ModelClient
from .images import frame_grid_content
from .inspection import inspection_prompt, sampling_summary
from videospy.utils import sampled_subtitles_text


overview_tool = {
    "type": "function",
    "function": {
        "name": "overview",
        "description": (
            "Inspect the full video through uniformly sampled frames, with a "
            "configured sampling target of {num_frames} frames (rounded up to "
            "batches of eight and limited by available frames). Use it for "
            "questions about overall content, story structure, recurring patterns, "
            "or events distributed across the video. Call at most once per task. "
            "The sampled frames are fixed; rephrasing the query does not increase "
            "video coverage. If a relevant time or interval is already known, use "
            "clip_skim or frame_inspect directly. If overview misses the target, "
            "inspect relevant local clips or frames instead of calling overview again."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A concise question or purpose for inspecting the full video."
                    ),
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def execute_overview(config: dict, parameters: dict) -> str:
    video_reader = parameters["vr"]
    duration = round(
        getattr(
            video_reader,
            "duration",
            len(video_reader) / video_reader.get_avg_fps(),
        ),
        1,
    )
    total_frames = len(video_reader)
    target_num_frames = int(np.ceil(config["num_frames"] / 8.0) * 8)
    num_frames = (
        min(target_num_frames, total_frames // 8 * 8)
        if total_frames >= 8
        else total_frames
    )

    sampler = getattr(video_reader, "sample_indices", None)
    frame_indices = np.asarray(
        sampler(0.0, duration, num_frames)
        if callable(sampler)
        else np.linspace(0, total_frames - 1, num_frames).astype(int),
        dtype=int,
    )
    timestamp_for_index = getattr(video_reader, "timestamp_for_index", None)
    timestamps = np.array(
        [
            timestamp_for_index(int(index))
            if callable(timestamp_for_index)
            else index / video_reader.get_avg_fps()
            for index in frame_indices
        ],
        dtype=float,
    )
    subtitle_context_seconds = config.get("subtitle_context_seconds", 0)
    subtitles = sampled_subtitles_text(
        parameters["subtitles"],
        timestamps,
        enabled=config.get("use_subtitles", True),
        context_seconds=subtitle_context_seconds,
        start_time=0,
        end_time=duration,
        reader=video_reader,
    )
    timestamp_values = ", ".join(f"{timestamp:.1f}s" for timestamp in timestamps)
    coverage = sampling_summary(timestamps, reader=video_reader)
    frames = video_reader.get_batch(frame_indices).asnumpy()

    content = [
        {
            "type": "text",
            "text": (
                f"The video segment is located at 0.0s - {duration:.1f}s:\n"
                "The video frames are uniformly sampled.\n"
                f"{coverage}"
            ),
        }
    ]
    content.extend(frame_grid_content(frames, timestamps))

    content.append(
        {
            "type": "text",
            "text": (
                f"Video Subtitles near the sampled frames "
                f"(within ±{subtitle_context_seconds:g}s):\n{subtitles}\n\n"
                f"{inspection_prompt(parameters)}"
                "Treat the question only as an inspection goal, not as evidence. "
                "For dialogue claims, quote the provided subtitle, speaker, and timestamp; "
                "the speaker is not necessarily the person visible in the frame. "
                "Use the sampled frames and any provided subtitles to describe "
                "the video's overall content and temporal structure, emphasizing evidence "
                "relevant to the question. For visual claims, cite only these frame timestamps: "
                f"[{timestamp_values}]. Do not infer events unsupported by frames or subtitles. "
                "If the evidence is sufficient, give a direct answer supported by "
                "the relevant observations. If it is insufficient or ambiguous, "
                "state the evidence gap and plausible alternatives. Keep the "
                "response concise and evidence-focused."
            ),
        }
    )

    response = ModelClient(config["model"]).chat(
        messages=[{"role": "user", "content": content}]
    )
    return coverage + response["content"].strip()
