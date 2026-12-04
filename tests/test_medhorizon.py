import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.medhorizon import dataset, evaluate, router, run
from benchmark.medhorizon.utils import is_completed_record


def video_record():
    return {
        "key": "multibypass_SBP12", "video_path": "multibypass/SBP12.mp4",
        "dataset": "multibypass", "organ": "abdomen", "scene_type": "surgical",
        "duration_tier": "long",
        "qa": [
            {"uid": index, "question": f"Question {index}?",
             "options": ["A. Preparation", "B. Closure", "C. Dissection", "D. Other"],
             "answer": answer, "task_id": task, "task_name": task,
             "natural_rewrite_v1_kind": rewrite_kind,
             "task_class": "control" if task == "C1" else "stress",
             "category": "temporal_localization", "question_type": ["action recognition"]}
            for index, (answer, task, rewrite_kind) in enumerate([
                ("A", "C1", "surgical_phase"),
                ("B", "M1", "instrument_onset"),
                ("C", "C1", "surgical_step"),
            ])
        ],
    }


class MedHorizonTests(unittest.TestCase):
    def setUp(self):
        stderr = contextlib.redirect_stderr(io.StringIO())
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.data = self.root / "DBD123_MedHorizon"
        self.data.mkdir()
        self.metadata = self.data / "medhorizon_test.jsonl"
        self.metadata.write_text(json.dumps(video_record()) + "\n", encoding="utf-8")
        self.samples = dataset.load_dataset(self.metadata)

    def args(self, *extra):
        return run.parse_args(["--data-root", str(self.root), "--run-dir", str(self.root / "run"), *extra])

    def test_load_nested_root_and_prompt_without_reference_leakage(self):
        self.assertEqual(dataset.resolve_metadata(self.root), self.metadata)
        self.assertEqual(dataset.resolve_metadata(self.data), self.metadata)
        self.assertEqual([s["uid"] for s in self.samples], ["0", "1", "2"])
        self.assertEqual(self.samples[0]["video_path"], "multibypass/SBP12.mp4")
        prompt = dataset.build_question(self.samples[0])
        for option in self.samples[0]["options"]:
            self.assertEqual(prompt.count(option), 1)
        changed = {**self.samples[0], "answer": "D", "task_id": "PRIVATE_REFERENCE"}
        self.assertEqual(dataset.build_question(changed), prompt)

    def test_duplicate_uid_and_invalid_options_rejected(self):
        for kind in ("duplicate", "options", "answer"):
            with self.subTest(kind=kind):
                video = video_record()
                if kind == "duplicate":
                    video["qa"][1]["uid"] = 0
                elif kind == "options":
                    video["qa"][0]["options"].pop()
                else:
                    video["qa"][0]["answer"] = "E"
                self.metadata.write_text(json.dumps(video), encoding="utf-8")
                with self.assertRaises(ValueError):
                    dataset.load_dataset(self.metadata)

    def test_filter_and_dry_run_do_not_require_videos_or_agent(self):
        self.assertEqual([s["uid"] for s in run.select_samples(
            self.samples, self.args("--task-ids", "C1", "--limit", "1"))], ["0"])
        with self.assertRaisesRegex(ValueError, "Unknown task_id"):
            run.select_samples(self.samples, self.args("--task-ids", "M99"))
        with patch.object(run, "build_agent_config", side_effect=AssertionError("must not load agent")):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(run.run_benchmark(self.args("--dry-run")), 0)
        summary = json.loads(output.getvalue())
        self.assertEqual((summary["questions"], summary["videos"]), (3, 1))
        self.assertFalse((self.root / "run").exists())

    def test_accuracy_includes_failed_invalid_and_missing_predictions(self):
        records = {"0": {"prediction": "Final answer: A", "status": "success"},
                   "1": {"prediction": "B", "status": "error"}}
        metrics = evaluate.compute_metrics(self.samples, records)
        self.assertEqual(metrics["overall"], {
            "total": 3, "correct": 1, "answered": 1, "unanswered": 2, "accuracy": 1 / 3,
        })
        self.assertEqual(metrics["by_task_id"]["C1"]["accuracy"], 0.5)
        self.assertEqual(metrics["by_task_class"]["stress"]["accuracy"], 0)
        records["1"] = {"prediction": "A or B", "status": "success"}
        self.assertEqual(evaluate.compute_metrics(self.samples, records)["overall"]["answered"], 1)

    def test_inference_resume_and_standalone_evaluation(self):
        video = self.data / "multibypass/SBP12.mp4"
        video.parent.mkdir()
        video.touch()  # Only the fake agent uses this placeholder, never a decoder.
        calls = []

        class FakeAgent:
            last_run_rounds = 2
            last_run_token_usage = {"total_tokens": 11}

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.config = kwargs["config"]

            def run(self, question):
                self_outer.assertEqual(self.kwargs["video_path"], str(video))
                self_outer.assertIn("D. Other", question)
                calls.append(question)
                # Execution errors are retried on resume.
                answer = "A" if "Question 0?" in question else "C"
                if "Question 1?" in question:
                    if calls.count(question) == 1:
                        raise RuntimeError("temporary model error")
                    answer = "B"
                return SimpleNamespace(to_dict=lambda: {"final_answer": answer, "total_steps": 2})

        self_outer = self
        args = self.args("--workers", "2")
        config = {"tools": {"enabled": []}, "agent": {"model": {"api_key": "test-secret-key"}}}
        with patch.object(run, "build_agent_config", return_value=config), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.run_benchmark(args, FakeAgent), 0)
            run_dir = self.root / "run"
            metrics = json.loads((run_dir / "metrics.json").read_text())
            self.assertEqual(metrics["overall"]["accuracy"], 2 / 3)
            # Simulate a process stopping in the middle of the final JSON append.
            with (run_dir / "records.jsonl").open("a") as file:
                file.write('{"sample_key":')
            self.assertEqual(run.run_benchmark(args, FakeAgent), 0)
            self.assertEqual(len(calls), 4)
            self.assertEqual(run.run_benchmark(args, FakeAgent), 0)
            self.assertEqual(len(calls), 4)
            self.assertEqual(evaluate.main(["--run-dir", str(run_dir)]), 0)
            with self.assertRaisesRegex(ValueError, "configuration or selected samples changed"):
                run.run_benchmark(self.args("--limit", "1"), FakeAgent)
        self.assertNotIn("test-secret-key", (run_dir / "run.json").read_text())
        self.assertEqual(json.loads((run_dir / "predictions.json").read_text()), {"0": "A", "1": "B", "2": "C"})
        self.assertEqual(json.loads((run_dir / "metrics.json").read_text())["overall"]["accuracy"], 1)
        self.assertEqual(sorted(p.name for p in (run_dir / "trajectories").glob("*.json")),
                         ["0.json", "1.json", "2.json"])
        manifest = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(manifest["dataset"], "medhorizon")
        self.assertEqual(manifest["sample_keys"], ["0", "1", "2"])
        report = (run_dir / "report.md").read_text()
        self.assertIn("Avg. rounds", report)
        self.assertIn("Avg. tokens", report)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        self.assertEqual(metrics["run_statistics"]["token_usage"]["total_tokens"], 33)
        self.assertEqual(metrics["run_statistics"]["agent_rounds"]["average"], 2)
        self.assertIn("evolution_usage", metrics)
        log = (run_dir / "run.log").read_text()
        self.assertEqual(log.count("Starting MedHorizon"), 3)
        self.assertIn("RuntimeError: temporary model error", log)

    def test_missing_video_records_error(self):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(
            run, "build_agent_config", return_value={"agent": {"model": {}}, "tools": {"enabled": []}}
        ):
            self.assertEqual(run.run_benchmark(self.args("--limit", "1"), object), 1)
        records = dataset.load_records(self.root / "run/records.jsonl")
        self.assertEqual(records["0"]["status"], "error")
        self.assertIn("FileNotFoundError", records["0"]["error"])

    def test_manifest_order_and_stride_sampling(self):
        samples = [{**self.samples[0], "uid": str(index)} for index in range(205)]
        selected = run.select_samples(samples, self.args("--mode", "debug"))
        self.assertEqual([s["uid"] for s in selected], ["0", "100", "200"])
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"sample_ids": [5, 3, 1, 4, 2, 0]}))
        args = self.args("--mode", "lite", "--sample-manifest", str(manifest))
        self.assertEqual([s["uid"] for s in run.select_samples(samples, args)], ["5", "4"])
        args.limit = 1
        self.assertEqual([s["uid"] for s in run.select_samples(samples, args)], ["5"])
        manifest.write_text('["missing"]')
        with self.assertRaisesRegex(ValueError, "Unknown MedHorizon sample IDs"):
            run.select_samples(samples, args)

    def test_invalid_answers_are_completed_attempts(self):
        sample = self.samples[0]
        video = self.data / sample["video_path"]
        video.parent.mkdir()
        video.touch()
        fake = SimpleNamespace(run=lambda question: SimpleNamespace(
            to_dict=lambda: {"final_answer": "uncertain", "total_steps": 2}))
        config = {"agent": {"model": {}}, "tools": {"enabled": []}}
        calls = []

        def factory(**kwargs):
            calls.append(kwargs)
            return fake

        with patch.object(run, "build_agent_config", return_value=config), contextlib.redirect_stdout(io.StringIO()):
            args = self.args("--limit", "1")
            self.assertEqual(run.run_benchmark(args, factory), 1)
            self.assertEqual(run.run_benchmark(args, factory), 1)
        self.assertEqual(len(calls), 1)
        record = dataset.load_records(self.root / "run/records.jsonl")["0"]
        self.assertEqual(record["failure_reason"], "invalid_answer")
        self.assertEqual(record["agent_rounds"], 2)
        self.assertTrue(is_completed_record(record))
        self.assertFalse(is_completed_record({"status": "success"}))

    def test_exception_preserves_partial_trajectory_and_usage(self):
        video = self.data / self.samples[0]["video_path"]
        video.parent.mkdir()
        video.touch()

        class FailingAgent:
            last_run_rounds = 3
            last_run_token_usage = {"total_tokens": 7}

            def __init__(self, **kwargs):
                self.config = kwargs["config"]

            def run(self, question):
                self.question = question
                raise RuntimeError("model unavailable")

            def _trajectory(self, rounds, finish_reason):
                return SimpleNamespace(to_dict=lambda: {
                    "total_steps": rounds, "finish_reason": finish_reason, "final_answer": "",
                })

        record, trajectory, error = run.run_sample(
            self.samples[0], self.args(), {"tools": {"enabled": []}},
            FailingAgent, self.data, self.root,
        )
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["agent_rounds"], 3)
        self.assertEqual(record["token_usage"]["total_tokens"], 7)
        self.assertEqual(trajectory["finish_reason"], "error")
        self.assertIn("RuntimeError: model unavailable", error)
        self.assertFalse(is_completed_record(record))

    def test_pr_specialized_route_is_default_and_can_be_disabled(self):
        routed = run.build_agent_config(self.args())
        self.assertTrue(routed["agent"]["pr_single_pass"]["enabled"])
        self.assertTrue(
            Path(routed["agent"]["pr_single_pass"]["calibration_path"]).is_file()
        )
        sample = {
            **self.samples[0],
            "capability": "PR",
            "capability_kind": "surgical_phase",
            "interval": [10.0, 20.0],
        }
        self.assertEqual(run.selected_route(sample, routed, "videospy"), "pr_timeline_single_pass")
        ultrasound = {**sample, "capability_kind": "ultrasound_contraction"}
        self.assertEqual(run.selected_route(ultrasound, routed, "videospy"), "pr_timeline_single_pass")
        plain = run.build_agent_config(self.args("--no-specialized-routes"))
        self.assertFalse(plain["agent"]["pr_single_pass"]["enabled"])
        self.assertEqual(run.selected_route(sample, plain, "videospy"), "base")

    def test_all_13_capabilities_have_exclusive_routes(self):
        expected = {
            "PR": "pr_timeline_single_pass",
            "LLS": "refine", "CPR": "refine",
            "RL": "base", "RSR": "base", "LA": "base",
            "size": "base", "site": "base", "SD": "sd_gated_prior_base",
            "Hist": "base", "BPQ": "base",
            "IR": "ir_instrument_prior", "WR": "base",
        }
        self.assertEqual(router.CAPABILITY_ROUTES, expected)
        for capability, route_name in expected.items():
            with self.subTest(capability=capability):
                config = {
                    "agent": {
                        "pr_single_pass": {"enabled": True},
                        "pr_refinement": {"enabled": False},
                    },
                    "tools": {"clip_skim": {}, "observation_judge": {}},
                }
                if capability == "SD":
                    with patch.object(
                        router, "load_sd_gate",
                        return_value=(
                            frozenset({"high"}),
                            frozenset({"reference"}),
                            frozenset({"low"}),
                        ),
                    ):
                        high = {**self.samples[2], "uid": "high"}
                        reference = {**self.samples[2], "uid": "reference"}
                        low = {**self.samples[2], "uid": "low"}
                        source = {**self.samples[2], "uid": "source"}
                        self.assertEqual(router.route_sample(high), "sd_time_prior")
                        self.assertEqual(
                            router.route_sample(reference), "sd_prior_verify"
                        )
                        self.assertEqual(router.route_sample(low), "base")
                        self.assertEqual(router.route_sample(source), "base")
                    continue
                router.apply_route(config, route_name)
                self.assertEqual(config["agent"]["pr_single_pass"]["enabled"],
                                 route_name == "pr_timeline_single_pass")
                self.assertEqual(config["tools"]["observation_judge"]["enabled"],
                                 route_name == "judge")
                self.assertEqual(config["tools"]["clip_skim"]["refinement"]["high_resolution"],
                                 route_name == "refine")
                self.assertFalse(config["agent"]["sd_hierarchical"]["enabled"])
                self.assertEqual(config["agent"]["ir_instrument"]["enabled"],
                                 route_name == "ir_instrument_prior")

    def test_force_route_applies_one_route_to_every_capability(self):
        routing = {"force_route": "refine"}
        for sample in self.samples:
            with self.subTest(capability=sample["capability"]):
                self.assertEqual(router.route_sample(sample, routing), "refine")
        with self.assertRaisesRegex(ValueError, "Unsupported forced"):
            router.route_sample(self.samples[0], {"force_route": "unknown"})

    def test_specialized_routes_set_matching_multiscale_frame_counts(self):
        base = {
            "agent": {
                "pr_single_pass": {
                    "core_frames": 12, "context_frames_each": 2,
                },
                "pr_refinement": {"enabled": False},
                "sd_hierarchical": {
                    "core_frames": 12, "context_frames_each": 4,
                },
            },
            "tools": {"clip_skim": {}, "observation_judge": {}},
        }
        pr_config = copy.deepcopy(base)
        router.apply_route(pr_config, "pr_timeline_single_pass")
        self.assertEqual(pr_config["tools"]["clip_skim"]["num_frames"], 16)

        for route_name in ("sd_time_prior", "sd_time_visual", "sd_prior_verify"):
            with self.subTest(route=route_name):
                sd_config = copy.deepcopy(base)
                router.apply_route(sd_config, route_name)
                self.assertEqual(sd_config["tools"]["clip_skim"]["num_frames"], 20)

    def test_core_config_builders_and_videoseek_inference(self):
        spy = run.build_agent_config(self.args("--model-name", "test-model", "--max-steps", "3"))
        self.assertEqual(spy["agent"]["model"]["model_name"], "test-model")
        self.assertEqual(spy["agent"]["max_steps"], 3)
        self.assertEqual(spy["tools"]["semantic_search"]["benchmark"], "medhorizon")
        args = self.args("--agent", "videoseek", "--model-name", "test-model")
        config = run.build_agent_config(args)
        self.assertEqual(config["model_name"], "test-model")
        self.assertIsInstance(config["tools"], list)
        video = self.data / "multibypass/SBP12.mp4"
        video.parent.mkdir()
        video.touch()
        fake = SimpleNamespace(run=lambda question: SimpleNamespace(
            to_dict=lambda: {"final_answer": "B"}))
        with patch.object(run, "build_agent_config", return_value=config), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.run_benchmark(args, lambda **kwargs: fake), 0)
        self.assertEqual(json.loads((self.root / "run/metrics.json").read_text())["overall"]["accuracy"], 1 / 3)

    def test_interrupted_utf8_record_and_complete_record_without_newline(self):
        records = self.root / "records.jsonl"
        first = b'{"sample_key": "0", "prediction": "A"}'
        records.write_bytes(first + b'\n{"error": "\xe4')
        self.assertEqual(list(dataset.load_records(records)), ["0"])
        run.repair_interrupted_append(records)
        self.assertEqual(records.read_bytes(), first + b"\n")
        records.write_bytes(first)
        run.repair_interrupted_append(records)
        self.assertEqual(records.read_bytes(), first + b"\n")

    def test_external_predictions_keep_full_denominator_and_reject_unknown_uid(self):
        predictions = self.root / "predictions.json"
        predictions.write_text('{"0": "A"}')
        args = ["--predictions", str(predictions), "--data-root", str(self.root)]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(evaluate.main(args), 0)
        self.assertEqual(json.loads(output.getvalue())["overall"]["accuracy"], 1 / 3)
        predictions.write_text('{"unknown": "A"}')
        with self.assertRaisesRegex(ValueError, "Unknown prediction UIDs"):
            evaluate.main(args)


if __name__ == "__main__":
    unittest.main()
