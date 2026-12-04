import fcntl
from glob import escape
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from nano_vectordb import NanoVectorDB
from tqdm import tqdm

from videospy.utils import parse_video_timestamp, sanitize_run_name_segment
from .client import EMBEDDING_DIM, FRAME_MAX_SIDE, EmbeddingClient, resolve_local_model_path


logger = logging.getLogger(__name__)
logging.getLogger("nano-vectordb").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
INDEX_VERSION = 2


def _positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}.")
    return float(value)


def _cache_identity(identity):
    # Keep the source subset directory: unrelated datasets can reuse video basenames.
    # Moving the dataset root still preserves the relative subset/name pair.
    source = identity["source"]
    result = {**identity, "source": {**source, "path": "/".join(Path(source["path"]).parts[-2:])}}
    result.pop("api_base", None)
    return result


def _compatible_identity(stored, expected):
    stored, expected = _cache_identity(stored), _cache_identity(expected)
    a, b = stored["source"].get("mtime_ns"), expected["source"].get("mtime_ns")
    # Some dataset copies preserve mtime only to whole seconds. Keep precise
    # comparisons when both sides have subsecond timestamps; never ignore mtime.
    second = 1_000_000_000
    if (isinstance(a, int) and isinstance(b, int) and a // second == b // second
            and (a % second == 0 or b % second == 0)):
        stored["source"]["mtime_ns"] = expected["source"]["mtime_ns"] = a // second
    return stored == expected


def normalize_search_range(start_time, end_time, duration):
    start = 0.0 if start_time is None else parse_video_timestamp(start_time, allow_negative=True)
    end = duration if end_time is None else parse_video_timestamp(end_time, allow_negative=True)
    bounded_start = min(max(start, 0.0), duration)
    bounded_end = min(max(end, 0.0), duration)
    return {
        "start_time": bounded_start,
        "end_time": bounded_end,
        "clamped": bounded_start != start or bounded_end != end,
    }


def clip_ranges(duration, clip_seconds):
    for index in range(math.ceil(duration / clip_seconds)):
        yield index, index * clip_seconds, min((index + 1) * clip_seconds, duration)


def sample_frames(reader, start, end, sample_fps):
    fps = reader.get_avg_fps()
    targets = start + np.arange(math.ceil((end - start) * sample_fps)) / sample_fps
    targets = targets[targets < end]
    index_for_timestamp = getattr(reader, "index_for_timestamp", None)
    timestamp_for_index = getattr(reader, "timestamp_for_index", None)
    if callable(index_for_timestamp):
        available = getattr(reader, "indices_in_range", lambda a, b: [])(start, end)
        if not available:
            return np.empty((0,)), []
        first, last = available[0], available[-1]
        indices = sorted({
            min(max(int(index_for_timestamp(float(target))), first), last)
            for target in targets
        })
    else:
        # Source frames belong to the half-open clip interval, including at noninteger FPS.
        first = min(math.ceil(start * fps), len(reader) - 1)
        last = min(math.ceil(end * fps) - 1, len(reader) - 1)
        indices = sorted({min(max(int(t * fps), first), max(first, last)) for t in targets})
    frames = reader.get_batch(indices).asnumpy()
    return frames, [
        float(timestamp_for_index(index)) if callable(timestamp_for_index) else index / fps
        for index in indices
    ]


class VideoIndex:
    def __init__(self, config, video_path, subtitles, video_reader, *, client_factory=None,
                 source_identity=None, time_range=None):
        self.config = config
        self.reader = video_reader
        self.subtitles = subtitles
        self.clip_seconds = _positive_number(config.get("clip_seconds", 10), "clip_seconds")
        self.sample_fps = _positive_number(config.get("sample_fps", 1), "sample_fps")
        self.top_k = config.get("top_k", 24)
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        fps = _positive_number(video_reader.get_avg_fps(), "video FPS")
        start, end = time_range if time_range is not None else (
            0.0, getattr(video_reader, "duration", len(video_reader) / fps)
        )
        self.duration = _positive_number(end, "video duration")
        if not math.isfinite(start) or start < 0 or start >= end:
            raise ValueError("Index time_range must satisfy 0 <= start < end.")
        self.ranges = [(i, start + a, min(start + b, end))
                       for i, a, b in clip_ranges(end - start, self.clip_seconds)]
        if source_identity is not None or time_range is not None:
            # Sparse/image/timeline readers may have no frame in a short interval.
            indices_in_range = getattr(video_reader, "indices_in_range", None)
            self.ranges = [
                (i, a, b) for i, a, b in self.ranges
                if (
                    bool(indices_in_range(a, b))
                    if callable(indices_in_range)
                    else math.ceil(a * fps) / fps < b
                )
            ]
        path = Path(video_path).expanduser().resolve(strict=source_identity is None)
        if source_identity is None:
            if not path.is_file():
                raise ValueError("Video indexing requires a regular local video file.")
            stat = path.stat()
            source_identity = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        self.model_local_path = resolve_local_model_path(config.get("model_local_path"))
        model = config.get("model", {})
        if self.model_local_path is not None:
            model_identity = {"backend": "sentence_transformers", "model_local_path": self.model_local_path}
        else:
            if not model.get("api_base"):
                raise ValueError("tools.semantic_search.model.api_base must be configured.")
            model_identity = {"model": model["model_name"], "api_base": model["api_base"].rstrip("/")}
        self.identity = {
            "version": INDEX_VERSION,
            "source": source_identity,
            "duration": self.duration,
            "subtitles_hash": hashlib.sha256(json.dumps(subtitles, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            **model_identity,
            "embedding_dim": EMBEDDING_DIM,
            "clip_seconds": self.clip_seconds,
            "sample_fps": self.sample_fps,
            "frame_max_side": FRAME_MAX_SIDE,
        }
        if time_range is not None:
            self.identity.update(time_range=[start, end], reader_fps=fps, sampling="reader_grid_v1")
        legacy_key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        key = hashlib.sha256(json.dumps(_cache_identity(self.identity), sort_keys=True).encode()).hexdigest()
        cache_dir = Path(config.get("cache_dir", "./output/videospy/index")).expanduser()
        self.video_id = path.stem
        benchmark = sanitize_run_name_segment(config.get("benchmark") or "custom").strip(".").lower() or "custom"
        if self.model_local_path is not None:
            local_path = Path(self.model_local_path)
            model_name = local_path.name
            if local_path.parent.name == "snapshots" and local_path.parent.parent.name.startswith("models--"):
                model_name = local_path.parent.parent.name.removeprefix("models--").replace("--", "/")
        else:
            model_name = model["model_name"]
        model_dir = sanitize_run_name_segment(model_name).strip(".") or "model"
        filename = f"{self.video_id}.{key}.json"
        model_cache_dir = cache_dir / benchmark / model_dir
        clip_label = str(self.clip_seconds).removesuffix(".0")
        fps_label = str(self.sample_fps).removesuffix(".0")
        sampling_dir = f"clip{clip_label}s_fps{fps_label}"
        self.path = model_cache_dir / f"{EMBEDDING_DIM}d_{sampling_dir}" / filename
        self._legacy_paths = [
            model_cache_dir / f"{EMBEDDING_DIM}d" / sampling_dir / filename,
            model_cache_dir / f"{EMBEDDING_DIM}d" / filename,
            cache_dir / filename,
            cache_dir / f"{key}.json",
            cache_dir / f"{legacy_key}.json",
        ]
        self._lock_path = cache_dir / ".locks" / f"{key}.lock"
        self.database = None
        self._records = []
        self._client = None
        self._client_factory = client_factory

    @property
    def client(self):
        if self._client is None:
            self._client = self._client_factory() if self._client_factory else EmbeddingClient(
                self.config.get("model", {}), model_local_path=self.model_local_path,
            )
        return self._client

    def _load(self, path):
        if not path.is_file():
            return None
        try:
            database = NanoVectorDB(EMBEDDING_DIM, storage_file=str(path))
            metadata = database.get_additional_data()
            if (
                metadata.get("complete") is True
                and _compatible_identity(metadata["identity"], self.identity)
                and len(database) == len(self.ranges)
            ):
                return database
        except (ValueError, TypeError, KeyError, AssertionError, OSError):
            logger.warning("Cannot load video index %s.", path)
        return None

    def _find_existing(self):
        # Older/copied indexes have fingerprints containing the original path/API.
        directories = dict.fromkeys([self.path.parent, *(path.parent for path in self._legacy_paths)])
        for directory in directories:
            for path in sorted(directory.glob(f"{escape(self.video_id)}.*.json")):
                if path == self.path:
                    continue
                database = self._load(path)
                if database is not None:
                    self.path = path
                    logger.debug("Reusing existing video index: %s", path)
                    return database
        return None

    def _set_database(self, database):
        self.database = database
        self._records = database.get([f"clip:{i}" for i, _, _ in self.ranges])
        return database

    def load_existing(self):
        """Load a compatible cache without building, locking, or moving files."""
        if self.database is not None:
            return self.database
        for path in (self.path, *self._legacy_paths):
            database = self._load(path)
            if database is not None:
                self.path = path
                return self._set_database(database)
        database = self._find_existing()
        return None if database is None else self._set_database(database)

    def ensure(self, force=False, progress=False):
        if self.database is not None and not force:
            return self.database
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Use one lock per cache identity across all index layouts.
        with self._lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            database = None if force else self._load(self.path)
            if database is None and not force:
                for legacy_path in self._legacy_paths:
                    database = self._load(legacy_path)
                    if database is not None:
                        os.replace(legacy_path, self.path)
                        database.storage_file = str(self.path)
                        break
            if database is None and not force:
                database = self._find_existing()
            if database is None:
                database = self._build(progress)
            self._set_database(database)
        return database

    def _build(self, progress):
        started = time.perf_counter()
        descriptor, temporary = tempfile.mkstemp(prefix=self.path.stem + ".", suffix=".tmp", dir=self.path.parent)
        os.close(descriptor)
        # NanoVectorDB expects an absent storage file for a new database.
        os.unlink(temporary)
        try:
            database = NanoVectorDB(EMBEDDING_DIM, storage_file=temporary)
            records = []
            for index, start, end in tqdm(
                self.ranges, total=len(self.ranges),
                desc=f"Embedding {self.video_id}", disable=not progress, leave=False,
                dynamic_ncols=True, mininterval=1,
            ):
                frames, timestamps = sample_frames(self.reader, start, end, self.sample_fps)
                subtitles = [
                    item for item in self.subtitles
                    if item["start_time"] < end and item["end_time"] > start
                ]
                vector = self.client.embed_clip(frames, timestamps, subtitles, start)
                records.append({
                    "__id__": f"clip:{index}",
                    "__vector__": vector,
                    "start_time": start,
                    "end_time": end,
                    "frame_timestamps": timestamps,
                    "subtitles": subtitles,
                })
            database.upsert(records)
            database.store_additional_data(identity=self.identity, complete=True)
            database.save()
            os.replace(temporary, self.path)
            database.storage_file = str(self.path)
            logger.debug("Built %d video clips in %.2fs: %s", len(database), time.perf_counter() - started, self.path)
            return database
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def search(self, query, start_time=None, end_time=None, *, top_k=None):
        top_k = self.top_k if top_k is None else top_k
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        search_range = normalize_search_range(start_time, end_time, self.duration)
        start, end = search_range["start_time"], search_range["end_time"]
        if end <= start:
            return []
        self.ensure()
        candidates = self.candidate_ids(start, end)
        if not candidates:
            return []
        started = time.perf_counter()
        vector = self.client.embed_query(query.strip())
        results = self.query_vector(vector, candidates, top_k)
        logger.debug("Searched video index in %.2fs: %s", time.perf_counter() - started, self.path)
        return results

    def candidate_ids(self, start, end, *, available_until=None):
        return {
            row["__id__"] for row in self._records
            if row["start_time"] < end and row["end_time"] > start
            and (available_until is None or (
                row["end_time"] <= available_until
                and all(item["end_time"] <= available_until for item in row["subtitles"])
            ))
        }

    def query_vector(self, vector, candidates, top_k):
        """Query a loaded index with one shared embedding and prefiltered IDs."""
        if not candidates:
            return []
        results = self.database.query(
            vector, top_k=top_k,
            filter_lambda=lambda row: row["__id__"] in candidates,
        )
        return [{
            "start_time": row["start_time"], "end_time": row["end_time"],
            "similarity": float(row["__metrics__"]),
            "frame_timestamps": row["frame_timestamps"], "subtitles": row["subtitles"],
        } for row in results]
