import copy
import json
import tempfile
import unittest
from pathlib import Path

from config.videospy import default_config
from tests.test_videospy import FakeModelClient, build_agent
from videospy.tools.registry import ToolRegistry


OPTIONS = [
    "A. Pouch Vertical Stapling",
    "B. Fascia Closure",
    "C. Hiatal Dissection",
    "D. Trocar Placement",
]


def tool_call(arguments):
    return {
        "id": "sd-clip",
        "type": "function",
        "function": {"name": "clip_skim", "arguments": json.dumps(arguments)},
    }


class SDHierarchicalTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.calibration = Path(self.temp.name) / "sd.json"
        self.calibration.write_text(json.dumps({
            "version": 1,
            "protocol": {"name": "grouped_5_fold_cross_fit", "folds": 5},
            "video_folds": {"multibypass_SBP01": 0},
            "folds": {"0": {
                "training_video_ids": ["train-1", "train-2"],
                "evaluation_video_ids": ["multibypass_SBP01"],
                "training_questions": 3,
                "evaluation_questions": 1,
                "steps": {
                    "Pouch Vertical Stapling": {
                        "positions": [0.45, 0.5],
                        "median_position": 0.475,
                        "support_videos": 2,
                    },
                    "Fascia Closure": {
                        "positions": [0.9],
                        "median_position": 0.9,
                        "support_videos": 1,
                    },
                },
            }},
        }), encoding="utf-8")

    def config(self, mode):
        config = copy.deepcopy(default_config)
        config["agent"]["sd_hierarchical"].update({
            "enabled": True,
            "mode": mode,
            "calibration_path": str(self.calibration),
        })
        config["tools"]["enabled"] = ["clip_skim"]
        config["tools"]["clip_skim"]["num_frames"] = 20
        config["_runtime"] = {
            "task_types": ["SD", "action recognition"],
            "question_interval": [40.0, 60.0],
            "declared_duration_seconds": 100.0,
            "dataset": "multibypass",
            "video_id": "multibypass_SBP01",
            "capability_kind": "surgical_step",
            "answer_options": OPTIONS,
        }
        return config

    def test_prior_only_returns_without_model_or_visual_call(self):
        client = FakeModelClient([])
        agent = build_agent(self.config("prior_only"), client)

        result = agent.run("Which surgical step?\n" + "\n".join(OPTIONS)).to_dict()

        self.assertEqual(result["final_answer"], "A")
        self.assertEqual(result["total_steps"], 0)
        self.assertEqual(result["finish_reason"], "sd_time_prior")
        self.assertEqual(client.calls, [])
        audit = result["diagnostics"]["sd_hierarchical"]
        self.assertEqual(audit["timeline"]["fold"], 0)
        self.assertEqual(audit["state"], "complete")

    def test_hybrid_uses_one_exact_twenty_frame_multiscale_clip(self):
        client = FakeModelClient([{"content": "C"}])
        agent = build_agent(self.config("hybrid"), client)
        calls = []

        def inspect(**kwargs):
            calls.append(kwargs["parameters"])
            return "Core frames visually support option C."

        agent.tool_registry = ToolRegistry(
            tools={tool["function"]["name"]: tool for tool in agent.tools},
            tool_functions={"clip_skim": inspect},
        )

        result = agent.run("Which surgical step?\n" + "\n".join(OPTIONS)).to_dict()

        self.assertEqual(result["final_answer"], "C")
        self.assertEqual(result["finish_reason"], "sd_time_visual")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["_sd_multiscale"], {
            "core_frames": 12,
            "context_frames_each": 4,
            "context_seconds": 30.0,
        })
        query = calls[0]["query"]
        for option in OPTIONS:
            self.assertIn(option, query)
        self.assertNotIn("temporal ranking", query)
        self.assertNotIn("temporal_score", query)
        self.assertEqual(result["diagnostics"]["visual_calls"]["executed"], 1)


    def test_prior_verify_anchors_visual_query_and_final_decision(self):
        client = FakeModelClient([{"content": "A"}])
        agent = build_agent(self.config("prior_verify"), client)
        calls = []

        def inspect(**kwargs):
            calls.append(kwargs["parameters"])
            return "The sampled views are ambiguous and contain no explicit contradiction."

        agent.tool_registry = ToolRegistry(
            tools={tool["function"]["name"]: tool for tool in agent.tools},
            tool_functions={"clip_skim": inspect},
        )

        result = agent.run("Which surgical step?\n" + "\n".join(OPTIONS)).to_dict()

        self.assertEqual(result["final_answer"], "A")
        self.assertEqual(result["finish_reason"], "sd_time_visual")
        self.assertEqual(len(calls), 1)
        self.assertIn("default temporal-prior answer A", calls[0]["query"])
        prompts = chr(10).join(
            message.get("content", "") for message in client.calls[0]["messages"]
        )
        self.assertIn("default answer is A", prompts)
        self.assertIn("explicit, candidate-specific evidence", prompts)
        self.assertIn(
            "default answer is A", client.calls[0]["messages"][-1]["content"]
        )


if __name__ == "__main__":
    unittest.main()
