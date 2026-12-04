from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw


class _Batch:
    def __init__(self, frames: np.ndarray):
        self.frames = frames

    def asnumpy(self) -> np.ndarray:
        return self.frames


class ImageSequenceReader:
    """Small Decord-compatible reader for MedVidBench frame sequences."""

    def __init__(
        self,
        frame_paths: list[str],
        fps: float,
        frame_root: Path,
        rc_info: dict | None = None,
    ):
        if not frame_paths:
            raise ValueError("The image sequence is empty.")
        if fps <= 0:
            raise ValueError(f"FPS must be positive, got {fps}.")
        self.original_paths = frame_paths
        self.frame_paths = [
            self._resolve_path(path, frame_root) for path in frame_paths
        ]
        self.fps = fps
        self.frame_timestamps = self._infer_frame_timestamps(frame_paths, fps)
        self.duration = max(self.frame_timestamps[-1], len(frame_paths) / fps)
        self.cache: dict[int, np.ndarray] = {}
        self.rc_frame_index = None
        self.rc_bbox = None
        if rc_info:
            start_frame = rc_info.get("start_frame")
            if start_frame in frame_paths:
                self.rc_frame_index = frame_paths.index(start_frame)
                self.rc_bbox = rc_info.get("start_frame_bbox")

        missing_path = next(
            (path for path in self.frame_paths if not path.is_file()), None
        )
        if missing_path is not None:
            raise FileNotFoundError(f"Frame not found: {missing_path}")

    @staticmethod
    def _resolve_path(path: str, frame_root: Path) -> Path:
        prefix = "/root/data/"
        relative_path = path[len(prefix) :] if path.startswith(prefix) else path
        return frame_root / relative_path

    def __len__(self) -> int:
        return len(self.frame_paths)

    @staticmethod
    def _infer_frame_timestamps(frame_paths: list[str], fps: float) -> list[float]:
        """Recover timestamps for sparse numeric frame sequences when possible."""
        try:
            frame_numbers = [int(Path(path).stem) for path in frame_paths]
        except ValueError:
            return [index / fps for index in range(len(frame_paths))]
        gaps = [
            right - left
            for left, right in zip(frame_numbers, frame_numbers[1:])
            if right > left
        ]
        if not gaps:
            return [index / fps for index in range(len(frame_paths))]
        source_fps = float(median(gaps)) * fps
        first = frame_numbers[0]
        return [(number - first) / source_fps for number in frame_numbers]

    def index_for_timestamp(self, timestamp: float) -> int:
        position = bisect_left(self.frame_timestamps, timestamp)
        if position <= 0:
            return 0
        if position >= len(self.frame_timestamps):
            return len(self.frame_timestamps) - 1
        before = self.frame_timestamps[position - 1]
        after = self.frame_timestamps[position]
        return position - 1 if timestamp - before <= after - timestamp else position

    def timestamp_for_index(self, index: int) -> float:
        return self.frame_timestamps[index]

    def indices_in_range(self, start_time: float, end_time: float) -> list[int]:
        if end_time < start_time:
            raise ValueError("end_time must be greater than or equal to start_time.")
        first = bisect_left(self.frame_timestamps, start_time)
        last = bisect_right(self.frame_timestamps, end_time)
        return list(range(first, last))

    def sample_indices(
        self, start_time: float, end_time: float, count: int
    ) -> list[int]:
        if count <= 0:
            return []
        candidates = self.indices_in_range(start_time, end_time)
        if not candidates:
            return [self.index_for_timestamp((start_time + end_time) / 2)]
        if len(candidates) <= count:
            return candidates
        targets = np.linspace(start_time, end_time, count)
        first, last = candidates[0], candidates[-1]
        indices = []
        for target in targets:
            index = min(max(self.index_for_timestamp(float(target)), first), last)
            if not indices or indices[-1] != index:
                indices.append(index)
        if len(indices) < count:
            selected = set(indices)
            fill_positions = np.linspace(0, len(candidates) - 1, count).astype(int)
            for position in fill_positions:
                index = candidates[int(position)]
                if index not in selected:
                    indices.append(index)
                    selected.add(index)
                    if len(indices) == count:
                        break
            if len(indices) < count:
                for index in candidates:
                    if index not in selected:
                        indices.append(index)
                        selected.add(index)
                        if len(indices) == count:
                            break
        return sorted(indices)

    def get_avg_fps(self) -> float:
        return self.fps

    def get_batch(self, indices) -> _Batch:
        return _Batch(np.stack([self._load_frame(int(index)) for index in indices]))

    def _load_frame(self, index: int) -> np.ndarray:
        if index not in self.cache:
            with Image.open(self.frame_paths[index]) as source:
                image = source.convert("RGB")
                if index == self.rc_frame_index and self.rc_bbox:
                    image = image.copy()
                    ImageDraw.Draw(image).rectangle(
                        self.rc_bbox,
                        outline=(0, 255, 0),
                        width=8,
                    )
                self.cache[index] = np.asarray(image)
        return self.cache[index]
