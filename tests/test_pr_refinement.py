import copy
import json
import unittest

from config.videospy import default_config
from tests.test_videospy import FakeModelClient, build_agent
from videospy import pr_refinement
from videospy.tools.registry import ToolRegistry


def pr_agent(responses=None):
    config = copy.deepcopy(default_config)
    config["agent"]["max_steps"] = 6
    config["agent"]["pr_refinement"]["enabled"] = True
    config["tools"]["enabled"] = ["clip_skim", "frame_inspect"]
    config["_runtime"] = {
        "task_types": ["PR", "action recognition"],
        "question_interval": [1.0, 9.0],
    }
    client = FakeModelClient(responses or [])
    agent = build_agent(config, client)
    calls = []

    def inspect(**kwargs):
        calls.append((kwargs["parameters"], kwargs["config"]))
        return "Direct visual evidence at the requested timestamps."

    agent.tool_registry = ToolRegistry(
        tools={tool["function"]["name"]: tool for tool in agent.tools},
        tool_functions={"clip_skim": inspect, "frame_inspect": inspect},
    )
    return agent, client, calls


def tool_call(identifier, name, arguments):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class PRRefinementTest(unittest.TestCase):
    def test_adaptive_flow_restricts_tools_and_records_selected_frames(self):
        responses = [
            {"tool_calls": [tool_call("coarse", "clip_skim", {
                "query": "Compare phase evidence", "start_time": 1, "end_time": 9,
            })]},
            {"tool_calls": [tool_call("refine", "frame_inspect", {
                "query": "Distinguish the two plausible phases",
                "timestamps": [2.5, 7.5],
            })]},
            {"content": "Visible anatomy supports option B and rejects option A."},
            {"content": "B"},
        ]
        agent, client, calls = pr_agent(responses)

        result = agent.run("Which phase? A. Preparation B. Dissection").to_dict()

        self.assertEqual(result["final_answer"], "B")
        self.assertEqual(
            [tool["function"]["name"] for tool in client.calls[0]["tools"]],
            ["clip_skim"],
        )
        self.assertEqual(
            [tool["function"]["name"] for tool in client.calls[1]["tools"]],
            ["frame_inspect"],
        )
        call_messages = [
            "\n".join(
                str(message.get("content", ""))
                for message in call["messages"]
                if message.get("role") == "user"
            )
            for call in client.calls
        ]
        self.assertIn("exactly 1.000s-9.000s", call_messages[0])
        self.assertIn("two genuinely plausible answer options", call_messages[1])
        self.assertIn("rejects the strongest alternative", call_messages[2])
        self.assertEqual(
            [parameters["query"] for parameters, _ in calls],
            ["Compare phase evidence", "Distinguish the two plausible phases"],
        )
        self.assertEqual(result["diagnostics"]["pr_refinement"], {
            "enabled": True,
            "active": True,
            "interval": [1.0, 9.0],
            "state": "complete",
            "inactive_reason": None,
            "fallback_timestamps": [1.8, 3.8, 6.2, 8.2],
            "refinement_timestamps": [2.5, 7.5],
        })

    def test_missing_interval_falls_back_to_default_agent_flow(self):
        config = copy.deepcopy(default_config)
        config["agent"]["pr_refinement"]["enabled"] = True
        config["tools"]["enabled"] = ["overview"]
        config["_runtime"] = {
            "task_types": ["PR", "action recognition"],
            "question_interval": None,
        }

        agent = build_agent(config, FakeModelClient([]))

        self.assertEqual(agent._pr_refinement_state, "disabled")
        self.assertEqual(agent._pr_refinement_audit, {
            "enabled": True,
            "active": False,
            "interval": None,
            "state": "disabled",
            "inactive_reason": "missing_question_interval",
            "fallback_timestamps": [],
            "refinement_timestamps": [],
        })
        self.assertEqual(
            [tool["function"]["name"] for tool in agent._available_tools()],
            ["overview"],
        )

    def test_state_machine_rejects_partial_coarse_and_invalid_comparisons(self):
        agent, _, calls = pr_agent()
        partial, succeeded = agent._execute_tool_call(tool_call(
            "partial", "clip_skim",
            {"query": "phase", "start_time": 2, "end_time": 8},
        ))
        self.assertFalse(succeeded)
        self.assertIn("complete question interval", partial["content"])
        self.assertEqual(agent._pr_refinement_state, "initial")

        valid, succeeded = agent._execute_tool_call(tool_call(
            "coarse", "clip_skim",
            {"query": "phase", "start_time": 1, "end_time": 9},
        ))
        self.assertTrue(succeeded)
        self.assertEqual(agent._pr_refinement_state, "refine")

        for timestamps, message in (
            ([4], "at least 2"),
            ([0, 4], "inside the question"),
        ):
            with self.subTest(timestamps=timestamps):
                rejected, succeeded = agent._execute_tool_call(tool_call(
                    "bad-" + str(timestamps),
                    "frame_inspect",
                    {"query": "contrast", "timestamps": timestamps},
                ))
                self.assertFalse(succeeded)
                self.assertIn(message, rejected["content"])
                self.assertEqual(agent._pr_refinement_state, "refine")

        accepted, succeeded = agent._execute_tool_call(tool_call(
            "refine", "frame_inspect",
            {"query": "contrast", "timestamps": [3, 7]},
        ))
        self.assertTrue(succeeded)
        self.assertEqual(agent._pr_refinement_state, "judge")
        self.assertEqual(
            agent._pr_refinement_audit["refinement_timestamps"],
            [3.0, 7.0],
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(valid["status"], accepted["status"], "success")

    def test_options_and_timestamp_validation(self):
        with self.assertRaisesRegex(ValueError, "integer >= 2"):
            pr_refinement.resolve_options({"min_comparison_frames": 1})
        with self.assertRaisesRegex(ValueError, "at most 4"):
            pr_refinement.validate_refinement_timestamps(
                [1, 2, 3, 4, 5],
                [0, 10],
                min_frames=2,
                max_frames=4,
            )
        self.assertEqual(
            pr_refinement.validate_refinement_timestamps(
                [1, 1, 9],
                [1, 9],
                min_frames=2,
                max_frames=4,
            ),
            [1.0, 9.0],
        )


if __name__ == "__main__":
    unittest.main()
