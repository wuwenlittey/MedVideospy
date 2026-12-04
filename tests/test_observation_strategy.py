import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videospy import observation_strategy as strategy
from videospy.agent import VideoSpyAgent


class FakeVideoReader:
    def __init__(self, num_frames=600, fps=10.0):
        self.num_frames = num_frames
        self.fps = fps

    def __len__(self):
        return self.num_frames

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, indices):
        frames = np.zeros((len(indices), 2, 2, 3), dtype=np.uint8)
        return types.SimpleNamespace(asnumpy=lambda: frames)


class FakeModelClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": copy.deepcopy(messages), **kwargs})
        return copy.deepcopy(self.responses.pop(0))


def model_config(name):
    return {
        "model_name": name,
        "api_base": "https://example.test/v1",
        "api_key": "TEST_API_KEY",
        "api_version": None,
        "seed": 42,
        "temperature": 0.0,
        "max_retries": 0,
        "max_completion_tokens": 1024,
    }


def strategy_config():
    return {
        "SYSTEM_PROMPT": (
            "overview={overview_num_frames}, skim={clip_skim_num_frames}, "
            "inspect={frame_inspect_max_frames}"
        ),
        "agent": {
            "max_steps": 3,
            "model": model_config("agent-model"),
            "observation_strategy": strategy.STRATEGY_OVERVIEW_RETRIEVAL_OVERLAP,
            "observation_strategy_options": {},
        },
        "tools": {
            "enabled": [
                "overview", "semantic_search", "clip_skim", "frame_inspect",
            ],
            "overview": {
                "num_frames": 8,
                "once_per_task": True,
                "model": model_config("overview-model"),
            },
            "semantic_search": {
                "top_k": 8,
                "model": model_config("embedding-model"),
            },
            "clip_skim": {
                "num_frames": 4,
                "max_duration": None,
                "subtitle_context_seconds": 0,
                "model": model_config("clip-model"),
            },
            "frame_inspect": {
                "max_frames": 4,
                "subtitle_context_seconds": 0,
                "model": model_config("frame-model"),
            },
        },
    }


FAKE_INDEX = types.SimpleNamespace(path=Path("missing.index"))


def build_agent(config, responses, output_dir="output"):
    model_client = FakeModelClient(responses)
    with patch("videospy.agent.ModelClient", return_value=model_client):
        agent = VideoSpyAgent(
            config=config,
            video_path="video.frames",
            subtitle_path=None,
            output_dir=output_dir,
            tools=config["tools"]["enabled"],
            video_reader=FakeVideoReader(),
            video_index=FAKE_INDEX,
        )
    return agent, model_client


def interval(start, end, basis="cited_range"):
    return {
        "start": float(start),
        "end": float(end),
        "basis": basis,
        "point": end - start <= 0,
        "timestamps": [float(start), float(end)],
    }


def region(start, end, similarity=None):
    return {"start": float(start), "end": float(end), "similarity": similarity}


OVERVIEW_TEXT = (
    "Actual sampled frames: 64; timestamp range: 0.000s - 60.000s; "
    "maximum adjacent sample gap: 0.953s.\n"
    "Coverage: individual sampled frames only, not continuous observation.\n"
    "The video segment spans 0.0s - 60.0s.\n"
    "The video segment covers 0.0s-60.0s with uniformly sampled frames.\n"
    "A relevant action appears at 12.0s to 20.0s.\n"
)
SEARCH_TEXT = (
    "Search range: 0.0 to 60.0 seconds. All times are measured from video start.\n"
    "Returned candidates: 2, ranked by highest clip similarity.\n"
    "\nCandidate 1: region 15.0 to 30.0 seconds.\n"
    "  - 15.0 to 25.0 seconds. Cosine similarity: 0.712.\n"
    "  - 25.0 to 30.0 seconds. Cosine similarity: 0.801.\n"
    "\nCandidate 2: region 40.0 to 50.0 seconds.\n"
    "  - 40.0 to 50.0 seconds. Cosine similarity: 0.655.\n"
)


class OverviewParsingTest(unittest.TestCase):
    def test_coverage_header_and_full_span_are_not_candidates(self):
        intervals = strategy.parse_overview_intervals(OVERVIEW_TEXT, 60.0)
        self.assertEqual([(i["start"], i["end"]) for i in intervals], [(12.0, 20.0)])
        self.assertEqual(intervals[0]["basis"], "cited_range")

    def test_single_cited_timestamp_stays_a_point_by_default(self):
        intervals = strategy.parse_overview_intervals(
            "The instrument is visible at 42.5s.", 60.0
        )
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0]["start"], 42.5)
        self.assertEqual(intervals[0]["end"], 42.5)
        self.assertTrue(intervals[0]["point"])

    def test_nearby_cited_frames_stay_points_by_default(self):
        intervals = strategy.parse_overview_intervals(
            "The phase was visible at 100.0s and 120.0s.", 600.0
        )
        self.assertEqual(
            [(i["start"], i["end"]) for i in intervals],
            [(100.0, 100.0), (120.0, 120.0)],
        )
        self.assertTrue(all(i["point"] for i in intervals))

    def test_merge_option_joins_nearby_cited_frames(self):
        intervals = strategy.parse_overview_intervals(
            "The phase was visible at 100.0s and 120.0s.", 600.0,
            {"overview_interval_merge_seconds": 30.0},
        )
        self.assertEqual(
            [(i["start"], i["end"]) for i in intervals], [(100.0, 120.0)]
        )
        self.assertEqual(intervals[0]["basis"], "cited_timestamps")

    def test_point_width_option_only_applies_when_configured(self):
        intervals = strategy.parse_overview_intervals(
            "The instrument is visible at 42.5s.", 60.0,
            {"overview_point_width_seconds": 2.0},
        )
        self.assertEqual((intervals[0]["start"], intervals[0]["end"]), (41.5, 43.5))
        self.assertFalse(intervals[0]["point"])

    def test_parse_search_candidates_keeps_best_similarity(self):
        regions = strategy.parse_search_candidates(SEARCH_TEXT, 60.0)
        self.assertEqual([(r["start"], r["end"]) for r in regions],
                         [(15.0, 30.0), (40.0, 50.0)])
        self.assertEqual(regions[0]["similarity"], 0.801)

    def test_search_query_strips_options_and_interval_lines(self):
        question = (
            "Which instrument is used? A. Scalpel; B. Forceps\n"
            "Question interval: 12.0s to 20.0s\n"
            "A. Scalpel\n"
            "(B) Forceps\n"
            "Output requirement: Return only the option letter."
        )
        self.assertEqual(
            strategy.search_query_from_question(question),
            "Which instrument is used? A. Scalpel; B. Forceps",
        )


class IntersectionTest(unittest.TestCase):
    def test_single_overlap_requires_positive_duration(self):
        result = strategy.intersect_intervals(
            [interval(10, 20)], [region(15, 25, 0.8)], 60.0
        )
        self.assertEqual(len(result["raw"]), 1)
        self.assertEqual(len(result["selected"]), 1)
        anchor = result["selected"][0]
        self.assertEqual((anchor["start"], anchor["end"]), (15.0, 20.0))
        self.assertEqual((anchor["observed_start"], anchor["observed_end"]), (15.0, 20.0))
        self.assertEqual(anchor["overview_indices"], [0])
        self.assertEqual(anchor["retrieval_indices"], [0])

    def test_multiple_overlaps_are_ordered_by_similarity(self):
        result = strategy.intersect_intervals(
            [interval(5, 15), interval(40, 50)],
            [region(10, 20, 0.9), region(45, 60, 0.5)],
            60.0,
        )
        self.assertEqual(len(result["selected"]), 2)
        self.assertEqual(
            [(a["start"], a["end"]) for a in result["selected"]],
            [(10.0, 15.0), (45.0, 50.0)],
        )

    def test_endpoint_contact_is_not_an_overlap(self):
        result = strategy.intersect_intervals(
            [interval(10, 20)], [region(20, 30, 0.99)], 60.0
        )
        self.assertEqual(result["raw"], [])
        self.assertEqual(result["selected"], [])

    def test_adjacent_overlaps_merge_and_keep_both_sources(self):
        result = strategy.intersect_intervals(
            [interval(10, 40)],
            [region(15, 25, 0.6), region(20, 30, 0.9)],
            60.0,
        )
        self.assertEqual(len(result["selected"]), 1)
        anchor = result["selected"][0]
        self.assertEqual((anchor["start"], anchor["end"]), (15.0, 30.0))
        self.assertEqual(anchor["similarity"], 0.9)
        self.assertEqual(anchor["retrieval_indices"], [0, 1])

    def test_selected_regions_are_truncated_by_budget(self):
        result = strategy.intersect_intervals(
            [interval(5, 15), interval(40, 50)],
            [region(10, 20, 0.9), region(45, 60, 0.5)],
            60.0,
            {"max_overlap_regions": 1},
        )
        self.assertEqual(len(result["selected"]), 1)
        self.assertEqual(result["selected"][0]["start"], 10.0)
        self.assertEqual(len(result["merged"]), 2)

    def test_padding_is_off_by_default_and_recorded_separately(self):
        result = strategy.intersect_intervals(
            [interval(10, 20)], [region(15, 25, 0.8)], 60.0,
            {"overlap_padding_seconds": 3.0},
        )
        anchor = result["selected"][0]
        self.assertEqual((anchor["start"], anchor["end"]), (15.0, 20.0))
        self.assertEqual((anchor["observed_start"], anchor["observed_end"]),
                         (12.0, 23.0))

    def test_intersection_output_is_json_serializable(self):
        result = strategy.intersect_intervals(
            [interval(10, 40)], [region(15, 25, 0.6), region(20, 30, 0.9)], 60.0
        )
        json.dumps(result)


class BranchResolutionTest(unittest.TestCase):
    def test_overview_unknown_dominates_retrieval_failure(self):
        self.assertEqual(
            strategy.resolve_branch([], [], search_failed=True, overlaps=[]),
            strategy.BRANCH_LOCATION_UNKNOWN,
        )

    def test_no_overlap_uses_overview_branch(self):
        self.assertEqual(
            strategy.resolve_branch(
                [interval(10, 20)], [region(40, 50, 0.7)],
                search_failed=False, overlaps=[],
            ),
            strategy.BRANCH_NO_OVERLAP,
        )

    def test_retrieval_failure_and_empty_results_share_the_branch(self):
        self.assertEqual(
            strategy.resolve_branch(
                [interval(10, 20)], [], search_failed=True, overlaps=[],
            ),
            strategy.BRANCH_RETRIEVAL_FAILED,
        )
        self.assertEqual(
            strategy.resolve_branch(
                [interval(10, 20)], [], search_failed=False, overlaps=[],
            ),
            strategy.BRANCH_RETRIEVAL_FAILED,
        )

    def test_overlap_branch_requires_selected_overlaps(self):
        self.assertEqual(
            strategy.resolve_branch(
                [interval(10, 20)], [region(15, 25, 0.8)],
                search_failed=False, overlaps=[{"start": 15.0, "end": 20.0}],
            ),
            strategy.BRANCH_OVERLAP,
        )


class PlanPromptTest(unittest.TestCase):
    def test_no_overlap_prompt_hides_retrieval_only_candidates(self):
        plan = {
            "branch": strategy.BRANCH_NO_OVERLAP,
            "overview_raw": "The overview saw a relevant phase.",
            "overview_intervals": [interval(10, 20)],
            "selected_overlaps": [],
        }
        text = strategy.render_plan_prompt(plan)
        self.assertIn("10.0s to 20.0s", text)
        self.assertNotIn("90.0", text)
        self.assertNotIn("Candidate 1", text)
        self.assertIn("it is unavailable", text)

    def test_overlap_prompt_lists_only_adopted_anchors(self):
        plan = {
            "branch": strategy.BRANCH_OVERLAP,
            "overview_raw": "The overview saw a relevant phase.",
            "overview_intervals": [interval(10, 20)],
            "selected_overlaps": [{
                "start": 15.0, "end": 20.0,
                "observed_start": 15.0, "observed_end": 20.0,
                "similarity": 0.812,
            }],
        }
        text = strategy.render_plan_prompt(plan)
        self.assertIn("15.0s to 20.0s", text)
        self.assertIn("0.812", text)
        self.assertNotIn("Candidate", text)

    def test_location_unknown_prompt_does_not_invent_intervals(self):
        plan = {
            "branch": strategy.BRANCH_LOCATION_UNKNOWN,
            "overview_raw": "No usable location was cited.",
            "overview_intervals": [],
            "selected_overlaps": [],
        }
        text = strategy.render_plan_prompt(plan)
        self.assertIn("did not cite a usable time interval", text)
        self.assertNotIn("Overview candidate locations", text)


class AgentStrategyTest(unittest.TestCase):
    def test_preinspection_runs_once_and_locks_both_tools(self):
        agent, _ = build_agent(strategy_config(), [])
        agent.question = "Which phase is shown?\nA. Closing\nB. Suturing"
        agent.memory_context = {"sample_id": "s1"}
        calls = []

        def fake_invoke(function_name, parameters):
            calls.append((function_name, dict(parameters)))
            if function_name == "overview":
                return OVERVIEW_TEXT, []
            return SEARCH_TEXT, []

        agent._invoke_tool = fake_invoke
        plan = agent._prepare_observation_plan()

        self.assertEqual([name for name, _ in calls], ["overview", "semantic_search"])
        self.assertEqual(calls[0][1]["query"], "Which phase is shown?")
        self.assertEqual(calls[1][1], {
            "query": "Which phase is shown?",
            "start_time": 0.0,
            "end_time": 60.0,
        })
        self.assertEqual(plan["branch"], strategy.BRANCH_OVERLAP)
        self.assertEqual(plan["search_range"], {"start": 0.0, "end": 60.0})
        self.assertEqual(
            [(a["start"], a["end"]) for a in plan["selected_overlaps"]],
            [(15.0, 20.0)],
        )

        names = [tool["function"]["name"] for tool in agent._available_tools()]
        self.assertNotIn("semantic_search", names)
        self.assertNotIn("overview", names)
        self.assertIn("clip_skim", names)

        message, succeeded = agent._execute_tool_call({
            "id": "call-late",
            "function": {
                "name": "semantic_search",
                "arguments": json.dumps({
                    "query": "Suturing phase",
                    "start_time": 0.0,
                    "end_time": 60.0,
                }),
            },
        })
        self.assertFalse(succeeded)
        self.assertEqual(message["status"], "error")
        self.assertIn("unavailable", message["content"])
        self.assertEqual(len(calls), 2)

    def test_location_unknown_branch_when_overview_cites_nothing(self):
        agent, _ = build_agent(strategy_config(), [])
        agent.question = "What is shown?"

        def fake_invoke(function_name, parameters):
            if function_name == "overview":
                return "The video shows a procedure.", []
            return SEARCH_TEXT, []

        agent._invoke_tool = fake_invoke
        plan = agent._prepare_observation_plan()
        self.assertEqual(plan["branch"], strategy.BRANCH_LOCATION_UNKNOWN)
        self.assertEqual(plan["overview_intervals"], [])

    def test_retrieval_failure_branch_is_distinct_from_no_overlap(self):
        agent, _ = build_agent(strategy_config(), [])
        agent.question = "What is shown?"

        def fake_invoke(function_name, parameters):
            if function_name == "overview":
                return OVERVIEW_TEXT, []
            raise RuntimeError("index unavailable")

        agent._invoke_tool = fake_invoke
        plan = agent._prepare_observation_plan()
        self.assertTrue(plan["search_failed"])
        self.assertEqual(plan["branch"], strategy.BRANCH_RETRIEVAL_FAILED)

    def test_overlap_branch_rejects_visual_calls_outside_anchors(self):
        agent, _ = build_agent(strategy_config(), [])
        agent.question = "Q"
        agent._strategy_plan = {
            "branch": strategy.BRANCH_OVERLAP,
            "options": {"restrict_visual_observations": True},
            "selected_overlaps": [
                {"observed_start": 10.0, "observed_end": 20.0},
            ],
            "overview_intervals": [],
        }
        agent._strategy_retrieval_locked = True
        agent._invoke_tool = lambda name, parameters: ("ok", [])

        rejected, succeeded = agent._execute_tool_call({
            "id": "c1",
            "function": {
                "name": "clip_skim",
                "arguments": json.dumps({
                    "query": "q", "start_time": 30.0, "end_time": 40.0,
                }),
            },
        })
        self.assertFalse(succeeded)
        self.assertIn("outside the adopted observation intervals",
                      rejected["content"])

        accepted, succeeded = agent._execute_tool_call({
            "id": "c2",
            "function": {
                "name": "clip_skim",
                "arguments": json.dumps({
                    "query": "q", "start_time": 10.0, "end_time": 20.0,
                }),
            },
        })
        self.assertTrue(succeeded)
        self.assertEqual(accepted["status"], "success")

    def test_no_overlap_branch_limits_to_overview_points(self):
        agent, _ = build_agent(strategy_config(), [])
        agent.question = "Q"
        agent._strategy_plan = {
            "branch": strategy.BRANCH_NO_OVERLAP,
            "options": {"restrict_visual_observations": True},
            "selected_overlaps": [],
            "overview_intervals": [interval(42.5, 42.5, "cited_timestamp_point")],
        }
        agent._strategy_retrieval_locked = True
        agent._invoke_tool = lambda name, parameters: ("ok", [])

        accepted, succeeded = agent._execute_tool_call({
            "id": "c1",
            "function": {
                "name": "frame_inspect",
                "arguments": json.dumps({"query": "q", "timestamps": [42.5]}),
            },
        })
        self.assertTrue(succeeded)
        self.assertEqual(accepted["status"], "success")

        rejected, succeeded = agent._execute_tool_call({
            "id": "c2",
            "function": {
                "name": "frame_inspect",
                "arguments": json.dumps({"query": "q", "timestamps": [50.0]}),
            },
        })
        self.assertFalse(succeeded)
        self.assertIn("outside the adopted observation intervals",
                      rejected["content"])

        rejected, succeeded = agent._execute_tool_call({
            "id": "c3",
            "function": {
                "name": "clip_skim",
                "arguments": json.dumps({
                    "query": "q", "start_time": 40.0, "end_time": 45.0,
                }),
            },
        })
        self.assertFalse(succeeded)

    def test_scope_restriction_can_be_disabled(self):
        agent, _ = build_agent(strategy_config(), [])
        agent.question = "Q"
        agent._strategy_plan = {
            "branch": strategy.BRANCH_OVERLAP,
            "options": {"restrict_visual_observations": False},
            "selected_overlaps": [
                {"observed_start": 10.0, "observed_end": 20.0},
            ],
            "overview_intervals": [],
        }
        agent._strategy_retrieval_locked = True
        agent._invoke_tool = lambda name, parameters: ("ok", [])

        accepted, succeeded = agent._execute_tool_call({
            "id": "c1",
            "function": {
                "name": "clip_skim",
                "arguments": json.dumps({
                    "query": "q", "start_time": 30.0, "end_time": 40.0,
                }),
            },
        })
        self.assertTrue(succeeded)
        self.assertEqual(accepted["status"], "success")

    def test_strategy_requires_both_preinspection_tools(self):
        config = strategy_config()
        config["tools"]["enabled"] = ["overview", "clip_skim", "frame_inspect"]
        with self.assertRaises(ValueError):
            build_agent(config, [])

    def test_disabled_strategy_keeps_original_behavior(self):
        config = strategy_config()
        config["agent"]["observation_strategy"] = None
        agent, _ = build_agent(config, [])
        self.assertIsNone(agent.observation_strategy)
        self.assertIsNone(agent.observation_strategy_audit_root)
        self.assertIsNone(agent._strategy_plan)
        names = [tool["function"]["name"] for tool in agent._available_tools()]
        self.assertIn("semantic_search", names)
        self.assertIn("overview", names)

    def test_run_injects_plan_and_writes_audit_without_second_search(self):
        with tempfile.TemporaryDirectory() as directory:
            responses = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "semantic_search",
                            "arguments": json.dumps({
                                "query": "phase",
                                "start_time": 0.0,
                                "end_time": 60.0,
                            }),
                        },
                    }],
                },
                {"role": "assistant", "content": "The relevant phase is early."},
                {"role": "assistant", "content": "A"},
            ]
            agent, client = build_agent(strategy_config(), responses, output_dir=directory)
            agent.subtitles = [
                {"start_time": 0.0, "end_time": 9.0, "subtitle": "suture"}
            ]
            agent.memory_context = {"sample_id": "q1"}
            calls = []

            def fake_invoke(function_name, parameters):
                calls.append(function_name)
                if function_name == "overview":
                    return OVERVIEW_TEXT, []
                return SEARCH_TEXT, []

            agent._invoke_tool = fake_invoke
            trajectory = agent.run("Which phase? A. Closing B. Suturing")

            self.assertEqual(trajectory.finish_reason, "stop")
            self.assertEqual(calls, ["overview", "semantic_search"])
            user_texts = [m["content"] for m in agent.messages if m.get("role") == "user"]
            self.assertTrue(any(
                "Pre-inspection results" in text for text in user_texts
            ))
            first_tools = [
                tool["function"]["name"] for tool in client.calls[0]["tools"]
            ]
            self.assertNotIn("semantic_search", first_tools)
            self.assertNotIn("overview", first_tools)
            rejections = [
                m for m in agent.messages
                if m.get("role") == "tool" and m.get("name") == "semantic_search"
            ]
            self.assertEqual(len(rejections), 1)
            self.assertEqual(rejections[0]["status"], "error")

            audits = list(Path(directory).glob(
                "observation_strategy/overview_retrieval_overlap/*/q1.*.json"
            ))
            self.assertEqual(len(audits), 1)
            audit = json.loads(audits[0].read_text(encoding="utf-8"))
            self.assertEqual(audit["branch"], strategy.BRANCH_OVERLAP)
            self.assertEqual(audit["search_range"], {"start": 0.0, "end": 60.0})
            self.assertEqual(len(audit["strategy_calls"]), 2)
            self.assertEqual(len(audit["post_plan_tool_calls"]), 1)
            self.assertEqual(audit["post_plan_tool_calls"][0]["status"], "error")
            self.assertIn("code_version", audit)
            self.assertIn("usage", audit)
            self.assertEqual(audit["agent_rounds"], 3)


if __name__ == "__main__":
    unittest.main()
