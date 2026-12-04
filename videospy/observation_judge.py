"""Top-1 observation-fact retrieval followed by a fail-open reference judge."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from .index.client import EMBEDDING_DIM, EmbeddingClient
from .model import ModelClient


JUDGE_PROMPT = """You are a strict evidence verifier for a surgical video multiple-choice question.
You receive the QUESTION with its options, the CURRENT OBSERVATION (a description of
the sampled clip in the current video), and at most one REFERENCE fact retrieved from
another surgery (a description plus its saved label).

Decide whether the reference is safe to use as evidence for THIS question:
1. The reference label must name the same surgical phase, step, anatomical structure
   or lesion attribute that the question asks about, at the same granularity.
2. It must come from the same kind of procedure and task. A neighbouring step is NOT
   usable, for example "X Completion" is not "X", and "X Stapling" is not "X Anastomosis".
3. The reference description must not describe a different event than the current
   observation. When in doubt, return usable=false.

Then answer the question:
- usable=true: choose the option supported by BOTH the observation and the reference.
- usable=false: ignore the reference entirely and choose the option supported by the
  observation and the question only.
- Return exactly one option letter for multiple-choice questions.

Return one JSON object:
{"usable": true or false,
 "reason": "at most 40 words",
 "answer": "A" or "B" or "C" or "D"}
"""

_OPTION_LINE = re.compile(r"(?m)^\s*([A-H])[.)、]\s+(.+?)\s*$")
_OPTION_PREFIX = re.compile(r"^[A-Za-z]\s*[.)]\s+")
_ANSWER_LINE = re.compile(r"(?im)^\s*(?:final[ \t]+answer|answer)\s*[:：]\s*([A-H])\b")


def _resolve_environment(config: dict) -> dict:
    result = dict(config)
    for key in ("model_name", "api_base", "api_key", "api_version"):
        value = result.get(key)
        if isinstance(value, str):
            result[key] = os.getenv(value) or value
    return result


def _question_options(text: str) -> list[str]:
    return [match.group(2).strip() for match in _OPTION_LINE.finditer(str(text))]


def _option_letters(text: str) -> list[str]:
    return sorted(match.group(1).upper() for match in _OPTION_LINE.finditer(str(text)))


def _norm_tokens(text: str) -> set[str]:
    return {
        word for word in re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()
        if len(word) > 2
    }


def _maps_to_options(label: str, options: list[str]) -> bool:
    label_tokens = _norm_tokens(_OPTION_PREFIX.sub("", str(label)).strip())
    if not label_tokens:
        return False
    for option in options:
        option_tokens = _norm_tokens(option)
        if option_tokens and (
            label_tokens == option_tokens
            or label_tokens <= option_tokens
            or option_tokens <= label_tokens
        ):
            return True
    return False


def _observation_body(text: str) -> str:
    value = str(text or "")
    start = value.find("Facts:")
    return (value[start:] if start >= 0 else value).strip()


def _parse_json_object(text: str) -> dict:
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text or "").strip())
    try:
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    except (TypeError, ValueError):
        pass
    decoder = json.JSONDecoder()
    for index, character in enumerate(value):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(value[index:])
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict) and "usable" in parsed:
            return parsed
    raise ValueError("judge returned invalid JSON")


class ObservationJudgeSession:
    """Retrieve one same-procedure fact and let a separate model verify it."""

    def __init__(self, config: dict | None = None):
        value = dict(config or {})
        self.enabled = bool(value.get("enabled", False))
        self.fail_open = bool(value.get("fail_open", True))
        self.option_gate = bool(value.get("option_gate", True))
        self.bank_path = Path(str(value.get("observation_bank") or "")).expanduser()
        self.embedding_config = _resolve_environment(value.get("embedding") or {})
        self.model_config = _resolve_environment(value.get("model") or {})
        model_name = self.model_config.get("model_name")
        if (
            isinstance(model_name, str) and "/" not in model_name
            and self.model_config.get("api_base")
        ):
            self.model_config["model_name"] = "openai/" + model_name
        self.audit: list[dict] = []
        self._facts = None
        self._vectors = None
        self._embedder = None
        self._judge = None
        if self.enabled and not str(value.get("observation_bank") or "").strip():
            raise ValueError("observation_judge.observation_bank is required")

    def reset(self) -> None:
        self.audit.clear()

    def summary(self) -> dict:
        return {
            "enabled": self.enabled,
            "observation_bank": str(self.bank_path),
            "option_gate": self.option_gate,
            "fail_open": self.fail_open,
            "embedding_model": self.embedding_config.get("model_name"),
            "judge_model": self.model_config.get("model_name"),
        }

    def _load(self) -> None:
        if self._facts is not None:
            return
        manifest = json.loads((self.bank_path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("dimension") != EMBEDDING_DIM:
            raise ValueError("observation bank dimension differs from the embedder")
        facts = [
            json.loads(line)
            for line in (self.bank_path / "facts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors = np.load(self.bank_path / "vectors.npy", allow_pickle=False)
        if vectors.shape != (len(facts), EMBEDDING_DIM):
            raise ValueError("observation bank vectors do not match its facts")
        if not np.allclose(np.linalg.norm(vectors.astype(np.float64), axis=1), 1, atol=1e-5):
            raise ValueError("observation bank vectors must be normalized")
        self._facts = facts
        self._vectors = vectors.astype(np.float64)
        self._embedder = EmbeddingClient(self.embedding_config)

    def _reference(self, observation: str, procedure: str | None, options: list[str]):
        self._load()
        eligible = [
            index for index, fact in enumerate(self._facts)
            if fact.get("procedure") == procedure
        ]
        if self.option_gate and options:
            eligible = [
                index for index in eligible
                if _maps_to_options(self._facts[index].get("label", ""), options)
            ]
        if not eligible:
            return None
        body = _observation_body(observation)
        if not body:
            return None
        vector = self._embedder.embed_query(body).astype(np.float64)
        score, index = max(
            (float(self._vectors[candidate] @ vector), candidate)
            for candidate in eligible
        )
        fact = self._facts[index]
        return {
            "case_id": fact.get("case_id"),
            "label": fact.get("label"),
            "fact_type": fact.get("fact_type"),
            "procedure": fact.get("procedure"),
            "source_video_id": fact.get("source_video_id"),
            "score": score,
            "description": fact.get("document", ""),
        }

    def _verify(self, question: str, observation: str, reference: dict | None) -> dict:
        if self._judge is None:
            if not self.model_config.get("model_name"):
                raise ValueError("observation_judge.model.model_name is required")
            self._judge = ModelClient(self.model_config)
        observed = _ANSWER_LINE.findall(observation)
        observed_answer = observed[-1].upper() if observed else None
        payload = {
            "question": question,
            "observation": observation,
            "observed_answer": observed_answer,
            "reference": None if reference is None else {
                "label": reference["label"],
                "fact_type": reference.get("fact_type"),
                "procedure": reference.get("procedure"),
                "description": str(reference.get("description") or "")[:4000],
            },
        }
        message = self._judge.chat(
            [
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            return_json=True,
        )
        try:
            result = _parse_json_object(message.get("content") or "")
        except ValueError:
            result = _parse_json_object(message.get("reasoning_content") or "")
        if not isinstance(result.get("usable"), bool):
            raise ValueError("judge returned an invalid decision")
        answer = str(result.get("answer") or "").strip().upper()[:1]
        allowed = _option_letters(question)
        if answer and answer not in allowed:
            raise ValueError("judge answer letter is not among the question options")
        if not answer and observed_answer in allowed:
            answer = observed_answer
        return {
            "usable": result["usable"],
            "reason": str(result.get("reason") or "")[:400],
            "answer": answer or None,
            "observed_answer": observed_answer,
        }

    def answer(
        self, *, question: str, observation: str, procedure: str | None
    ) -> str | None:
        event = {
            "status": "pending",
            "procedure": procedure,
            "reference": None,
            "judge": None,
        }
        self.audit.append(event)
        if not self.enabled:
            event.update(status="skipped", reason="disabled")
            return None
        try:
            if not observation.strip():
                event.update(status="skipped", reason="no_observation")
                return None
            reference = self._reference(
                observation, procedure, _question_options(question)
            )
            event["reference"] = reference
            result = self._verify(question, observation, reference)
            event["judge"] = result
            event["status"] = "answered" if result.get("answer") else "failed"
            return result.get("answer")
        except Exception as error:
            event.update(
                status="failed",
                reason=type(error).__name__,
                error=str(error)[:500],
            )
            if not self.fail_open:
                raise
            return None
