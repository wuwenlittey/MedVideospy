import base64
from io import BytesIO

import numpy as np
from PIL import Image

from videospy.model import ModelClient
from .inspection import inspection_prompt, sampling_summary
from videospy.utils import (
    parse_video_timestamp,
    resolve_clip_range,
    sampled_subtitles_text,
)


clip_skim_tool = {
    "type": "function",
    "function": {
        "name": "clip_skim",
        "description": (
            "Browse a selected video interval by uniformly sampling up to "
            "{num_frames} frames. Use it "
            "for questions about actions, changes, temporal order, or relevant "
            "moments within that interval. This is coarse evidence: brief events "
            "or fine details may fall between sampled frames."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A concise question or purpose for browsing the selected "
                        "video clip."
                    ),
                },
                "start_time": {
                    "type": ["number", "string"],
                    "minimum": 0,
                    "description": (
                        "The clip start time in seconds from the beginning of "
                        "the video, or MM:SS / HH:MM:SS (24:04 = 1444 seconds)."
                    ),
                },
                "end_time": {
                    "type": ["number", "string"],
                    "exclusiveMinimum": 0,
                    "description": (
                        "The clip end time in seconds from the beginning of the "
                        "video, or MM:SS / HH:MM:SS (24:04 = 1444 seconds). "
                        "It must be greater than start_time. A value past "
                        "the video end is clipped."
                    ),
                },
            },
            "required": ["query", "start_time", "end_time"],
            "additionalProperties": False,
        },
    },
}


def _timestamp_for_index(video_reader, index):
    resolver = getattr(video_reader, "timestamp_for_index", None)
    return float(resolver(int(index))) if callable(resolver) else int(index) / video_reader.get_avg_fps()


def _index_for_timestamp(video_reader, timestamp):
    resolver = getattr(video_reader, "index_for_timestamp", None)
    if callable(resolver):
        return int(resolver(float(timestamp)))
    fps = video_reader.get_avg_fps()
    return min(max(int(float(timestamp) * fps), 0), len(video_reader) - 1)


def _sample_frame_indices(video_reader, start_time, end_time, num_frames):
    sampler = getattr(video_reader, "sample_indices", None)
    if callable(sampler):
        return np.asarray(sampler(start_time, end_time, num_frames), dtype=int)
    fps = video_reader.get_avg_fps()
    start_frame = min(max(int(start_time * fps), 0), len(video_reader) - 1)
    end_frame = min(max(int(end_time * fps), start_frame), len(video_reader) - 1)
    sample_count = min(end_frame - start_frame + 1, num_frames)
    return np.linspace(start_frame, end_frame, sample_count).astype(int)


def _sample_frames(video_reader, start_time, end_time, num_frames):
    frame_indices = _sample_frame_indices(video_reader, start_time, end_time, num_frames)
    timestamps = np.asarray(
        [_timestamp_for_index(video_reader, index) for index in frame_indices],
        dtype=float,
    )
    frames = video_reader.get_batch(frame_indices).asnumpy()
    return frames, timestamps


def _sample_multiscale_frames(
    video_reader, start_time, end_time, *, core_frames,
    context_frames_each, context_seconds,
):
    """Use one batch with labelled before/core/after samples for phase recognition."""
    video_end = getattr(
        video_reader,
        "duration",
        (len(video_reader) - 1) / video_reader.get_avg_fps(),
    )
    before_start = max(0.0, start_time - context_seconds)
    after_end = min(video_end, end_time + context_seconds)
    requested = []
    if context_frames_each and before_start < start_time:
        requested.extend(
            (float(value), "before context")
            for value in np.linspace(
                before_start, start_time, context_frames_each + 1
            )[:-1]
        )
    requested.extend(
        (float(value), "core interval")
        for value in np.linspace(start_time, end_time, core_frames)
    )
    if context_frames_each and end_time < after_end:
        requested.extend(
            (float(value), "after context")
            for value in np.linspace(
                end_time, after_end, context_frames_each + 1
            )[1:]
        )

    unique = []
    seen = set()
    for timestamp, label in requested:
        frame_index = _index_for_timestamp(video_reader, timestamp)
        if frame_index in seen:
            continue
        seen.add(frame_index)
        unique.append((frame_index, label))
    indices = [frame_index for frame_index, _ in unique]
    frames = video_reader.get_batch(indices).asnumpy()
    timestamps = np.array(
        [_timestamp_for_index(video_reader, frame_index) for frame_index in indices],
        dtype=float,
    )
    labels = [label for _, label in unique]
    return frames, timestamps, labels


def _resize_frames(frames):
    _, height, width, _ = frames.shape
    scale = 256 / min(height, width)
    target_height = max(1, int(round(height * scale)))
    target_width = max(1, int(round(width * scale)))
    return [
        np.array(
            Image.fromarray(frame).resize(
                (target_width, target_height), Image.BICUBIC
            )
        )
        for frame in frames
    ]


def _frame_content(frames, timestamps, labels=None):
    content = []
    labels = labels or [None] * len(timestamps)
    for frame, timestamp, label in zip(frames, timestamps, labels):
        image_buffer = BytesIO()
        Image.fromarray(frame).save(image_buffer, format="jpeg")
        image_data = base64.b64encode(image_buffer.getvalue()).decode("utf-8")
        content.extend(
            [
                {
                    "type": "text",
                    "text": f"{timestamp:.1f}s" + (f" [{label}]" if label else ""),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                },
            ]
        )
    return content


def execute_clip_skim(config: dict, parameters: dict) -> str:
    num_frames = config["num_frames"]
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    max_duration = config.get("max_duration")
    if max_duration is not None and (
        not isinstance(max_duration, (int, float))
        or isinstance(max_duration, bool)
        or max_duration <= 0
    ):
        raise ValueError(
            f"max_duration must be null or a positive number, got {max_duration!r}."
        )
    subtitle_context_seconds = config.get("subtitle_context_seconds", 0)

    requested_end_time = parse_video_timestamp(parameters["end_time"])
    video_reader = parameters["vr"]
    start_time, end_time = resolve_clip_range(video_reader, parameters["start_time"], requested_end_time)
    clip_duration = end_time - start_time
    if max_duration is not None and clip_duration > max_duration:
        raise ValueError(
            f"clip_skim interval must not exceed {max_duration:g} seconds; "
            f"got {clip_duration:.1f} seconds. Split the inspection into shorter "
            "intervals."
        )

    multiscale = (
        parameters.get("_pr_multiscale") or parameters.get("_sd_multiscale")
    )
    labels = None
    if multiscale:
        core_frames = int(multiscale["core_frames"])
        context_frames_each = int(multiscale["context_frames_each"])
        context_seconds = float(multiscale["context_seconds"])
        if core_frames + 2 * context_frames_each != num_frames:
            raise ValueError(
                "Multiscale frame allocation must equal clip_skim.num_frames."
            )
        frames, timestamps, labels = _sample_multiscale_frames(
            video_reader,
            start_time,
            end_time,
            core_frames=core_frames,
            context_frames_each=context_frames_each,
            context_seconds=context_seconds,
        )
    else:
        frames, timestamps = _sample_frames(
            video_reader,
            start_time,
            end_time,
            num_frames,
        )
    subtitles = sampled_subtitles_text(
        parameters["subtitles"],
        timestamps,
        enabled=config.get("use_subtitles", True),
        context_seconds=subtitle_context_seconds,
        start_time=start_time,
        end_time=end_time,
        reader=video_reader,
    )
    memory_frames = frames
    frames = _resize_frames(frames)
    coverage = sampling_summary(timestamps, reader=video_reader)
    content = [
        {
            "type": "text",
            "text": f"Video clip ({start_time:.1f}s - {end_time:.1f}s):\n{coverage}",
        }
    ]
    # Image.fromarray(frames[0]).show()
    content.extend(_frame_content(frames, timestamps, labels))
    sampling_instruction = (
        "Frames labelled [core interval] are the only frames that determine the "
        "answer. Frames labelled [before context] or [after context] may only "
        "clarify entry and exit transitions; do not classify an adjacent phase "
        "as the target. "
        if multiscale else ""
    )
    content.append(
        {
            "type": "text",
            "text": (
                f"Video Subtitles near the sampled frames "
                f"(within ±{subtitle_context_seconds:g}s):\n{subtitles}\n\n"
                f"{inspection_prompt(parameters)}"
                "Treat the question only as an inspection goal, not as evidence. "
                f"{sampling_instruction}"
                "Do not accept any claim or suggested interpretation in the question "
                "unless the frames or provided subtitles directly support it. "
                "For dialogue claims, quote the subtitle, speaker, and timestamp; "
                "the speaker is not necessarily the person visible in the frame. "
                "In Facts, give one concise bullet per relevant observation, "
                "citing the displayed timestamps. "
                "Use only the provided frame or subtitle timestamps; do not infer unsupported events. "
                "State uncertainty or plausible alternatives when evidence is "
                "ambiguous. If the sampled evidence is sufficient, give a direct "
                "answer supported by the relevant timestamps. If it is insufficient, "
                "state the evidence gap and identify the candidate timestamps where "
                "the relevant evidence is clearest."
            ),
        }
    )

    memory_session = parameters.get("_visual_memory_session")
    if memory_session is not None:
        content = memory_session.augment(
            content, frames=memory_frames, timestamps=timestamps,
            parameters={**parameters, "_visual_memory_model_name": config["model"].get("model_name")},
            tool_name="clip_skim",
        )
    response = ModelClient(config["model"]).chat(
        messages=[{"role": "user", "content": content}]
    )
    if end_time < requested_end_time:
        interval_status = (
            f"Interval adjusted to video bounds: requested {start_time:.1f}s - "
            f"{requested_end_time:.1f}s, inspected {start_time:.1f}s - "
            f"{end_time:.1f}s.\n"
        )
    else:
        interval_status = ""
    return (
        "Inspection mode: clip_skim\n"
        f"{interval_status}Evidence status: coarse clip inspection.\n"
        f"{coverage}"
        f"{response['content']}"
    )
