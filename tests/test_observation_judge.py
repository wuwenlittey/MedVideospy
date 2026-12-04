import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videospy.observation_judge import ObservationJudgeSession


class ObservationJudgeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "manifest.json").write_text(json.dumps({
            "kind": "observation_fact_bank",
            "count": 2,
            "dimension": 2048,
        }), encoding="utf-8")
        facts = [
            {
                "case_id": "same",
                "procedure": "multibypass",
                "fact_type": "phase",
                "label": "Closure",
                "source_video_id": "train/a.mp4",
                "document": "Facts: suturing closes the operative space.",
            },
            {
                "case_id": "other",
                "procedure": "pitvqa",
                "fact_type": "phase",
                "label": "Dissection",
                "source_video_id": "train/b.mp4",
                "document": "Facts: tissue is dissected.",
            },
        ]
        (root / "facts.jsonl").write_text(
            "".join(json.dumps(fact) + "\n" for fact in facts),
            encoding="utf-8",
        )
        vectors = np.zeros((2, 2048), dtype=np.float32)
        vectors[0, 0] = 1
        vectors[1, 1] = 1
        np.save(root / "vectors.npy", vectors)
        self.config = {
            "enabled": True,
            "observation_bank": str(root),
            "option_gate": True,
            "fail_open": True,
            "embedding": {
                "model_name": "wemm-embedding-2b",
                "api_base": "http://embedding.invalid/v1",
            },
            "model": {
                "model_name": "openai/judge",
                "api_base": "http://judge.invalid/v1",
                "api_key": "EMPTY",
                "max_completion_tokens": 128,
            },
        }

    @patch("videospy.observation_judge.ModelClient")
    @patch("videospy.observation_judge.EmbeddingClient")
    def test_same_procedure_top1_reference_is_verified(self, embedder_cls, judge_cls):
        vector = np.zeros(2048, dtype=np.float32)
        vector[0] = 1
        embedder_cls.return_value.embed_query.return_value = vector
        judge_cls.return_value.chat.return_value = {
            "content": json.dumps({
                "usable": True,
                "reason": "same phase and matching closure features",
                "answer": "B",
            })
        }
        session = ObservationJudgeSession(self.config)

        answer = session.answer(
            question="Which phase?\nA. Preparation\nB. Closure\nC. Dissection\nD. Other",
            observation="Facts: suturing closes the operative space.",
            procedure="multibypass",
        )

        self.assertEqual(answer, "B")
        event = session.audit[0]
        self.assertEqual(event["status"], "answered")
        self.assertEqual(event["reference"]["case_id"], "same")
        self.assertEqual(event["reference"]["procedure"], "multibypass")
        self.assertEqual(event["judge"]["answer"], "B")

    @patch("videospy.observation_judge.EmbeddingClient", side_effect=RuntimeError("offline"))
    def test_embedding_failure_is_fail_open(self, _):
        session = ObservationJudgeSession(self.config)

        answer = session.answer(
            question="Which phase?\nA. Preparation\nB. Closure\nC. Dissection\nD. Other",
            observation="Facts: suturing closes the operative space.",
            procedure="multibypass",
        )

        self.assertIsNone(answer)
        self.assertEqual(session.audit[0]["status"], "failed")
        self.assertEqual(session.audit[0]["reason"], "RuntimeError")

    def test_no_observation_skips_without_loading_services(self):
        session = ObservationJudgeSession(self.config)
        self.assertIsNone(session.answer(
            question="Which phase?\nA. Preparation\nB. Closure\nC. Dissection\nD. Other",
            observation="",
            procedure="multibypass",
        ))
        self.assertEqual(session.audit[0]["reason"], "no_observation")


if __name__ == "__main__":
    unittest.main()
