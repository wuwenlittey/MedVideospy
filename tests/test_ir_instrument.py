import copy
import json
import tempfile
import unittest
from pathlib import Path

from config.videospy import default_config
from tests.test_videospy import FakeModelClient, build_agent
from videospy.tools.registry import ToolRegistry

OPTIONS = ["A. Needle Holder", "B. Occlusion Forceps", "C. Knife", "D. Aspirator"]


class IRInstrumentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.asset = Path(self.temp.name) / "ir.json"
        self.asset.write_text(json.dumps({
            "version": 1,
            "protocol": {"name": "fixed_video_holdout", "source_video_ids": ["train"]},
            "datasets": {"tmvp": {
                "leftatriumsuturing": {
                    "phase": "Left Atrium Suturing", "support_questions": 4,
                    "support_videos": 4,
                    "instrument_questions": {"Needle Holder": 3, "Occlusion Forceps": 1},
                },
                "aorticclamping": {
                    "phase": "Aortic Clamping", "support_questions": 4,
                    "support_videos": 4,
                    "instrument_questions": {"Needle Holder": 2, "Occlusion Forceps": 2},
                },
            }},
        }), encoding="utf-8")

    def config(self, question):
        config = copy.deepcopy(default_config)
        config["agent"]["ir_instrument"].update({
            "enabled": True, "calibration_path": str(self.asset),
            "min_support_videos": 4, "min_top_ratio": 0.75, "min_margin": 0.4,
        })
        config["tools"]["enabled"] = ["overview"]
        config["_runtime"] = {
            "task_types": ["IR", "phase-instrument association"],
            "dataset": "tmvp", "video_id": "eval", "capability_kind": "instrument_onset",
            "question": question, "answer_options": OPTIONS,
        }
        return config

    def test_high_confidence_prior_returns_without_model(self):
        question = "Which instrument is present at the start of the Left Atrium Suturing phase?"
        client = FakeModelClient([])
        result = build_agent(self.config(question), client).run(question + "\n" + "\n".join(OPTIONS)).to_dict()
        self.assertEqual(result["final_answer"], "A")
        self.assertEqual(result["total_steps"], 0)
        self.assertEqual(result["finish_reason"], "ir_instrument_prior")
        self.assertEqual(client.calls, [])
        self.assertEqual(result["diagnostics"]["ir_instrument"]["state"], "complete")

    def test_ambiguous_prior_uses_exactly_one_overview(self):
        question = "At the onset of the Aortic Clamping phase, which surgical instrument is visible?"
        client = FakeModelClient([{"content": "B"}])
        agent = build_agent(self.config(question), client)
        calls = []
        def inspect(**kwargs):
            calls.append(kwargs["parameters"])
            return "The phase onset is ambiguous; an occlusion forceps may be present."
        agent.tool_registry = ToolRegistry(
            tools={tool["function"]["name"]: tool for tool in agent.tools},
            tool_functions={"overview": inspect},
        )
        result = agent.run(question + "\n" + "\n".join(OPTIONS)).to_dict()
        self.assertEqual(result["final_answer"], "B")
        self.assertEqual(result["finish_reason"], "ir_instrument_visual")
        self.assertEqual(len(calls), 1)
        self.assertIn("statistical reference", calls[0]["query"])
        self.assertEqual(result["diagnostics"]["visual_calls"]["executed"], 1)
