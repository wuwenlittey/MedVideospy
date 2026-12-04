import copy
import json
import tempfile
import unittest
from pathlib import Path

from config.videospy import default_config
from tests.test_videospy import FakeModelClient, FakeVideoReader, build_agent
from videospy.tools.clip_skim import _sample_multiscale_frames
from videospy.tools.registry import ToolRegistry


OPTIONS = ["A. Preparation", "B. Closure", "C. Dissection", "D. Other"]


def tool_call(identifier, arguments):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": "clip_skim", "arguments": json.dumps(arguments)},
    }


class PRSinglePassTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.calibration = Path(self.temp.name) / "timeline.json"

    def config(self, phases):
        self.calibration.write_text(json.dumps({
            "version": 1,
            "datasets": {"multibypass": phases},
        }), encoding="utf-8")
        config = copy.deepcopy(default_config)
        config["agent"]["pr_refinement"]["enabled"] = False
        config["agent"]["pr_single_pass"].update({
            "enabled": True,
            "calibration_path": str(self.calibration),
        })
        config["tools"]["enabled"] = ["clip_skim"]
        config["_runtime"] = {
            "task_types": ["PR", "action recognition"],
            "question_interval": [1.0, 9.0],
            "dataset": "multibypass",
            "capability_kind": "surgical_phase",
            "answer_options": OPTIONS,
        }
        return config

    def test_high_confidence_timeline_returns_without_model_or_visual_call(self):
        config = self.config({
            "Preparation": {"median_position": 0.5, "support_videos": 4},
            "Closure": {"median_position": 0.9, "support_videos": 4},
        })
        client = FakeModelClient([])
        agent = build_agent(config, client)

        result = agent.run("Which phase?\n" + "\n".join(OPTIONS)).to_dict()

        self.assertEqual(result["final_answer"], "A")
        self.assertEqual(result["total_steps"], 0)
        self.assertEqual(result["finish_reason"], "pr_timeline_prior")
        self.assertEqual(client.calls, [])
        audit = result["diagnostics"]["pr_single_pass"]
        self.assertEqual(audit["state"], "complete")
        self.assertEqual(audit["timeline"]["reason"], "high_confidence_timeline")
        self.assertEqual(result["diagnostics"]["visual_calls"]["executed"], 0)

    def test_ambiguous_timeline_uses_one_exact_multiscale_clip(self):
        config = self.config({
            "Preparation": {"median_position": 0.45, "support_videos": 4},
            "Closure": {"median_position": 0.55, "support_videos": 4},
        })
        client = FakeModelClient([
            {"tool_calls": [tool_call("clip", {
                "query": "Compare all four surgical phases",
                "start_time": 1.0,
                "end_time": 9.0,
            })]},
            {"content": "B"},
        ])
        agent = build_agent(config, client)
        calls = []

        def inspect(**kwargs):
            calls.append(kwargs["parameters"])
            return "Core frames support option B."

        agent.tool_registry = ToolRegistry(
            tools={tool["function"]["name"]: tool for tool in agent.tools},
            tool_functions={"clip_skim": inspect},
        )

        result = agent.run("Which phase?\n" + "\n".join(OPTIONS)).to_dict()

        self.assertEqual(result["final_answer"], "B")
        self.assertEqual(result["total_steps"], 2)
        self.assertEqual(result["finish_reason"], "pr_single_pass")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["_pr_multiscale"], {
            "core_frames": 12,
            "context_frames_each": 2,
            "context_seconds": 30.0,
        })
        self.assertIn("Roux-en-Y gastric bypass", calls[0]["video_context"])
        self.assertEqual(
            [tool["function"]["name"] for tool in client.calls[0]["tools"]],
            ["clip_skim"],
        )
        self.assertEqual(result["diagnostics"]["visual_calls"]["executed"], 1)
        self.assertEqual(result["diagnostics"]["pr_single_pass"]["state"], "complete")
        self.assertIn("default reference answer is A", client.calls[0]["messages"][-2]["content"])
        self.assertIn("primary evidence", client.calls[0]["messages"][-2]["content"])
        self.assertIn("Use A as the default answer", client.calls[1]["messages"][-1]["content"])
        self.assertIn("only if ALL of these conditions hold", client.calls[1]["messages"][-1]["content"])
        self.assertIn("prior information as a whole", client.calls[1]["messages"][-1]["content"])

    def test_no_reliable_timeline_reference_falls_back_to_base(self):
        config = self.config({
            "Preparation": {"median_position": 0.45, "support_videos": 2},
            "Closure": {"median_position": 0.55, "support_videos": 1},
        })
        agent = build_agent(config, FakeModelClient([]))

        self.assertEqual(agent._pr_single_pass_state, "base")
        decision = agent._pr_single_pass_audit["timeline"]
        self.assertFalse(decision["reference_available"])
        self.assertIsNone(decision["reference_answer"])
        self.assertEqual(decision["reason"], "no_reliable_timeline_reference")

    def test_multiscale_sampler_allocates_two_twelve_two(self):
        reader = FakeVideoReader(num_frames=2000, fps=10.0)

        _, timestamps, labels = _sample_multiscale_frames(
            reader, 50.0, 110.0,
            core_frames=12,
            context_frames_each=2,
            context_seconds=30.0,
        )

        self.assertEqual(len(timestamps), 16)
        self.assertEqual(labels.count("before context"), 2)
        self.assertEqual(labels.count("core interval"), 12)
        self.assertEqual(labels.count("after context"), 2)
        self.assertTrue(all(value < 50 for value in timestamps[:2]))
        self.assertTrue(all(50 <= value <= 110 for value in timestamps[2:14]))
        self.assertTrue(all(value > 110 for value in timestamps[14:]))


if __name__ == "__main__":
    unittest.main()
