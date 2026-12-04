"""Timestamped image grids shared by visual inspections."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image


def _encode_image(frame: np.ndarray) -> dict:
    image_buffer = BytesIO()
    Image.fromarray(frame).save(image_buffer, format="jpeg")
    image_data = base64.b64encode(image_buffer.getvalue()).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
    }


def frame_grid_content(frames: np.ndarray, timestamps) -> list[dict]:
    """Pack ordered frames into 2x4 grids; emit leftover frames individually."""
    _, height, width, _ = frames.shape
    scale = 256 / min(height, width)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    frames = np.stack([
        np.array(Image.fromarray(frame).resize(size, Image.BICUBIC))
        for frame in frames
    ])
    content = []
    for start in range(0, len(frames), 8):
        batch = frames[start:start + 8]
        times = timestamps[start:start + 8]
        if len(batch) == 8:
            _, height, width, channels = batch.shape
            grid = batch.reshape(2, 4, height, width, channels)
            grid = grid.transpose(0, 2, 1, 3, 4).reshape(2 * height, 4 * width, channels)
            row_1 = ", ".join(f"{value:.1f}s" for value in times[:4])
            row_2 = ", ".join(f"{value:.1f}s" for value in times[4:])
            content.extend([
                {"type": "text", "text": (
                    f"[{times[0]:.1f}s - {times[-1]:.1f}s]:\n"
                    f"Timestamp Matrix:\n[[{row_1}],\n[{row_2}]]\n"
                )},
                _encode_image(grid),
            ])
        else:
            for frame, timestamp in zip(batch, times):
                content.extend([
                    {"type": "text", "text": f"{timestamp:.1f}s"},
                    _encode_image(frame),
                ])
    return content
