import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from benchmark.medhorizon import build_index, run
from videospy.index.client import EMBEDDING_DIM
from videospy.index.store import VideoIndex


class FakeVideoReader:
    def __len__(self):
        return 20

    def get_avg_fps(self):
        return 10.0

    def get_batch(self, indices):
        return SimpleNamespace(asnumpy=lambda: np.zeros((len(indices), 2, 2, 3), dtype=np.uint8))


class MedHorizonIndexTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.data = self.root / "DBD123_MedHorizon"
        self.paths = ["tmvp/001.mp4", "pitvqa/001.mp4", "multibypass/SBP12.mp4"]
        videos = []
        for path, uids in zip(self.paths, ([0, 1], [2], [3])):
            video = self.data / path
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"test")
            videos.append({
                "key": video.stem, "dataset": video.parent.name, "video_path": path,
                "qa": [{"uid": uid, "question": "Which phase?",
                        "options": ["A. Preparation", "B. Closure", "C. Dissection", "D. Other"],
                        "answer": "A", "natural_rewrite_v1_kind": "surgical_phase", "task_id": "C1" if uid != 1 else "M1"} for uid in uids],
            })
        self.metadata = self.data / "medhorizon_test.jsonl"
        self.metadata.write_text("\n".join(json.dumps(video) for video in videos))
        self.index_config = {
            "clip_seconds": 10, "sample_fps": 1, "top_k": 8,
            "model_local_path": None, "cache_dir": str(self.root / "cache"),
            "model": {"model_name": "test", "api_base": "http://test/v1", "api_key": "EMPTY"},
        }
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"tools": {"semantic_search": self.index_config}}))
        self.args = ["--data-root", str(self.root), "--config", str(self.config), "--workers", "1"]
        self.client = Mock()
        self.vector = np.ones(EMBEDDING_DIM, dtype=np.float32)
        self.client.embed_clip.side_effect = lambda *args: self.vector.copy()
        client_patch = patch("videospy.index.client.EmbeddingClient", return_value=self.client)
        self.clients = client_patch.start()
        self.addCleanup(client_patch.stop)
        decord = ModuleType("decord")
        self.readers = decord.VideoReader = Mock(side_effect=lambda *args: FakeVideoReader())
        module_patch = patch.dict(sys.modules, {"decord": decord})
        module_patch.start()
        self.addCleanup(module_patch.stop)

    def run_main(self, extra=()):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = build_index.main([*self.args, *extra])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_deduplication_cache_reuse_force_and_inference_compatibility(self):
        status, output, _ = self.run_main()
        self.assertEqual(status, 0)
        self.assertIn("questions=4, videos=3", output)
        self.assertEqual([call.args[0] for call in self.readers.call_args_list],
                         [str(self.data / path) for path in self.paths])
        self.clients.assert_called_once()
        self.assertEqual(self.client.embed_clip.call_count, 3)
        args = run.parse_args(["--config", str(self.config)])
        inference_config = run.build_agent_config(args)["tools"]["semantic_search"]
        self.assertEqual(inference_config["benchmark"], "medhorizon")
        caches = []
        for path in self.paths:
            index = VideoIndex(inference_config, str(self.data / path), [], FakeVideoReader())
            self.assertTrue(index.path.is_file())
            self.assertEqual(index.path.parent,
                             self.root / "cache/medhorizon/test/2048d_clip10s_fps1")
            index.ensure()
            caches.append(index.path)
        self.assertEqual(len(set(caches)), 3)
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.client.embed_clip.call_count, 3)
        self.clients.assert_called_once()
        self.assertEqual(self.run_main(["--force"])[0], 0)
        self.assertEqual(self.client.embed_clip.call_count, 6)

    def test_selection_precedes_video_deduplication(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"sample_ids": [3, 0, 1, 2]}))
        status, output, _ = self.run_main(["--sample-manifest", str(manifest), "--mode", "lite"])
        self.assertEqual(status, 0)
        self.assertIn("questions=2, videos=2", output)
        self.assertEqual([call.args[0] for call in self.readers.call_args_list],
                         [str(self.data / path) for path in (self.paths[2], self.paths[1])])

    def test_filters_and_video_directory_override(self):
        video_dir = self.root / "videos"
        video = video_dir / self.paths[0]
        video.parent.mkdir(parents=True)
        video.write_bytes(b"test")
        status, output, _ = self.run_main([
            "--metadata-path", str(self.metadata), "--video-dir", str(video_dir),
            "--datasets", "tmvp", "--task-ids", "M1", "--limit", "1",
        ])
        self.assertEqual(status, 0)
        self.assertIn("questions=1, videos=1", output)
        self.readers.assert_called_once_with(str(video))

    def test_failure_continues_and_rerun_only_builds_missing_index(self):
        video = self.data / self.paths[1]
        video.unlink()
        status, output, errors = self.run_main(["--workers", "2"])
        self.assertEqual(status, 1)
        self.assertIn("ready=2, failed=1", output)
        self.assertIn("FAILED pitvqa/001.mp4: FileNotFoundError", errors)
        self.assertEqual(self.client.embed_clip.call_count, 2)
        video.write_bytes(b"test")
        self.assertEqual(self.run_main(["--workers", "2"])[0], 0)
        self.assertEqual(self.client.embed_clip.call_count, 3)

    def test_dry_run_does_not_open_videos_or_load_model(self):
        for path in self.paths:
            (self.data / path).unlink()
        with patch.object(build_index, "build_config", side_effect=AssertionError("must not load config")):
            status, output, _ = self.run_main(["--dry-run"])
        self.assertEqual(status, 0)
        self.assertIn("questions=4, videos=3", output)
        self.readers.assert_not_called()
        self.clients.assert_not_called()
        self.assertFalse((self.root / "cache").exists())

    def test_arguments_and_repeated_config_overrides(self):
        self.assertEqual(build_index.parse_args([]).workers, 8)
        for value in ("0", "-1", "1.5"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    build_index.parse_args(["--workers", value])
        override = self.root / "override.json"
        override.write_text(json.dumps({"tools": {"semantic_search": {"clip_seconds": 1}}}))
        self.assertEqual(self.run_main(["--config", str(override)])[0], 0)
        self.assertEqual(self.client.embed_clip.call_count, 6)


if __name__ == "__main__":
    unittest.main()
