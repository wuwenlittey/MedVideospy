"""Index the exact frame sequence visible to a MedVidBench question."""
import hashlib
import json
from pathlib import Path

from videospy.index.store import VideoIndex
from videospy.utils import sanitize_run_name_segment


def sequence_key(sample):
    frames = sample["video"]
    rc = sample.get("RC_info") if sample.get("is_RC") else None
    annotation = None
    if rc and rc.get("start_frame") in frames and rc.get("start_frame_bbox"):
        annotation = (frames.index(rc["start_frame"]), rc["start_frame_bbox"])
    return json.dumps([frames, float(sample["metadata"]["fps"]), annotation], sort_keys=True)


def create_index(config, reader, video_id, *, client_factory=None):
    files = []
    for original, path in zip(reader.original_paths, reader.frame_paths):
        stat = path.stat()
        # Official paths are dataset-relative after removing /root/data/.
        name = str(reader._resolve_path(original, Path()))
        files.append([name, stat.st_size, stat.st_mtime_ns])
    annotation = None
    if reader.rc_frame_index is not None and reader.rc_bbox:
        annotation = [reader.rc_frame_index, reader.rc_bbox]
    name = sanitize_run_name_segment(str(video_id)) or "frames"
    source = {
        "path": f"{name}.frames", "kind": "medvidbench_frames_v2",
        "frames_hash": hashlib.sha256(json.dumps(files).encode()).hexdigest(),
        "timeline_hash": hashlib.sha256(
            json.dumps(reader.frame_timestamps).encode()
        ).hexdigest(),
        "fps": reader.get_avg_fps(), "annotation": annotation,
    }
    return VideoIndex(config, source["path"], [], reader,
                      source_identity=source, client_factory=client_factory)
