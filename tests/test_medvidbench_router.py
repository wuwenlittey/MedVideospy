import copy
import json

from benchmark.medvidbench.gating import gate_sample, gated_question
from benchmark.medvidbench.router import (
    apply_route,
    augment_question,
    prior_reference,
    route_sample,
)
from benchmark.medvidbench.run import build_task_agent_config


def sample(qa_type="tal"):
    return {
        "qa_type": qa_type,
        "data_source": "NurViD",
        "conversations": [
            {"from": "human", "value": "When does Place an underpad occur?"},
            {"from": "gpt", "value": "secret held-out answer"},
        ],
        "struc_info": [{"spans": [{"start": 1, "end": 2}]}],
    }


def test_route_map():
    assert route_sample(sample("tal")) == "temporal_prior"
    assert route_sample(sample("stg")) == "spatial_prior"
    assert route_sample(sample("cvs_assessment")) == "refine"
    assert route_sample(sample("skill_assessment")) == "base"


def test_prior_does_not_read_answer_or_structured_ground_truth():
    original = sample()
    changed = copy.deepcopy(original)
    changed["conversations"][1]["value"] = "different answer"
    changed["struc_info"] = [{"spans": [{"start": 999, "end": 1000}]}]
    assert prior_reference(original) == prior_reference(changed)


def test_cvs_refine_does_not_inject_score_prior():
    value = sample("cvs_assessment")
    assert augment_question("question", value) == "question"


def test_task_config_enables_per_sample_route():
    config = {
        "medvidbench": {"routing": {"enabled": True}},
        "tools": {"clip_skim": {}},
    }
    routed = build_task_agent_config(config, sample("stg"), "videospy")
    assert routed["_runtime"]["medvidbench_route"] == "stg_visual_track"
    assert routed["tools"]["clip_skim"]["refinement"]["high_resolution"] is False
    assert "_runtime" not in config


def test_base_disables_refinement():
    config = {"tools": {"clip_skim": {}}}
    apply_route(config, "base")
    assert config["tools"]["clip_skim"]["refinement"] == {
        "high_resolution": False,
        "temporal_fill": False,
    }


def test_cvs_score_prior_uses_source_only_calibration_and_one_observation(tmp_path):
    value = sample("cvs_assessment")
    value["metadata"] = {
        "video_id": "held_out_video",
        "start_frame": "400",
        "end_frame": "600",
    }
    prior = {
        "version": 1,
        "protocol": {"video_overlap": 0},
        "cvs_score_calibration": {
            "bandwidth": 0.08,
            "support_radius": 0.12,
            "video_max_frames": {"held_out_video": 1000},
            "observations": [
                {
                    "video_id": f"source_{index}",
                    "position": 0.5,
                    "scores": {
                        "two_structures": 0,
                        "cystic_plate": 0,
                        "hepatocystic_triangle": 0,
                    },
                }
                for index in range(6)
            ],
        },
    }
    prior_path = tmp_path / "prior.json"
    prior_path.write_text(json.dumps(prior), encoding="utf-8")

    decision = gate_sample(value, prior_path)

    assert decision["state"] == "prior_visual"
    assert decision["route"] == "cvs_score_prior"
    assert decision["calibration"]["support_videos"] == 6
    prompt = gated_question("score this clip", decision)
    assert "exactly one targeted visual inspection" in prompt
    assert "secret held-out answer" not in prompt


def test_cvs_without_calibration_keeps_existing_refine_route():
    assert gate_sample(sample("cvs_assessment"))["route"] == "refine"


def test_next_action_prefers_candidate_set_prior_and_preserves_candidate_spelling(tmp_path):
    value = sample("next_action")
    value["struc_info"] = [{
        "action_list": ["Cut Tissue", "Close Wound"],
        "next_action": "held-out answer must not be read",
    }]
    prior = {
        "version": 1,
        "protocol": {"video_overlap": 0},
        "temporal": {
            "next_action": {
                "NurViD::close wound|cut tissue": {
                    "n": 120,
                    "support_videos": 5,
                    "distribution": {"close wound": 0.95, "cut tissue": 0.05},
                },
                "NurViD": {
                    "n": 120,
                    "support_videos": 5,
                    "distribution": {"cut tissue": 0.95, "close wound": 0.05},
                },
            },
            "tal": {},
            "dense_captioning": {},
        },
    }
    prior_path = tmp_path / "prior.json"
    prior_path.write_text(json.dumps(prior), encoding="utf-8")

    decision = gate_sample(value, prior_path)

    assert decision["state"] == "prior_direct"
    assert decision["direct_answer"] == "Close Wound"
    assert "held-out answer" not in decision["reference"]


def test_video_summary_template_has_full_partial_and_base_gates(tmp_path):
    prior = {
        "version": 1,
        "protocol": {"video_overlap": 0},
        "video_summary_templates": {
            "CholecT50": {
                "procedure": "laparoscopic cholecystectomy",
                "support_videos": 20,
                "support_questions": 100,
                "confidence": "full",
                "ordered_modules": {
                    str(index): {"instruction": f"module {index}", "support_videos": 5}
                    for index in range(4)
                },
                "output_rule": "one paragraph",
            },
            "CoPESD": {
                "procedure": "endoscopic submucosal dissection",
                "support_videos": 5,
                "support_questions": 100,
                "confidence": "partial",
                "ordered_modules": {
                    str(index): {"instruction": f"module {index}", "support_videos": 3}
                    for index in range(2)
                },
                "output_rule": "one paragraph",
            },
        },
    }
    prior_path = tmp_path / "prior.json"
    prior_path.write_text(json.dumps(prior), encoding="utf-8")
    full = sample("video_summary_gpt")
    full["data_source"] = "CholecT50"
    partial = sample("video_summary_gemini")
    partial["data_source"] = "CoPESD"
    unsupported = sample("video_summary_gpt")
    unsupported["data_source"] = "unknown"

    assert gate_sample(full, prior_path)["route"] == "vs_template_full"
    assert gate_sample(partial, prior_path)["route"] == "vs_template_partial"
    assert gate_sample(unsupported, prior_path)["route"] == "base"
