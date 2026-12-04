import copy
import hashlib
import json
import logging
import re
import time
import traceback
from abc import ABC, abstractmethod
from pathlib import Path

from decord import VideoReader

from . import observation_strategy
from . import ir_instrument
from . import pr_refinement
from . import pr_single_pass
from . import sd_hierarchical
from .core import Trajectory
from .core.prompts import final_answer_message
from .metrics import track_agent_usage
from .model import ModelClient, collect_model_calls
from .tools import DEFAULT_TOOL_REGISTRY
from .tools.clip_refinement import refinement_config, refinement_enabled, refine_clip
from .tools.inspection import compact_observation
from .utils import (
    convert_to_free_form_text_representation,
    current_commit_id,
    load_subtitles,
    parse_video_timestamp,
    resolve_clip_range,
)


VISUAL_TOOLS = {"overview", "semantic_overview", "clip_skim", "frame_inspect"}
INDEX_TOOLS = {"semantic_search", "semantic_overview"}
MAX_TOOL_CALLS_PER_ROUND = 3
STRATEGY_PREINSPECTION_TOOLS = {"semantic_search", "overview"}
_CODE_VERSION = None


def _code_version() -> str:
    global _CODE_VERSION
    if _CODE_VERSION is None:
        _CODE_VERSION = current_commit_id()
    return _CODE_VERSION


def _redacted_config(value):
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>"
                if str(key).lower() in {"api_key", "token", "password", "secret",
                                        "access_key", "secret_key"}
                else _redacted_config(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redacted_config(item) for item in value]
    return value


class VisualEvidenceRequiredError(RuntimeError):
    def __init__(self, message: str, *, finish_reason: str = "error") -> None:
        super().__init__(message)
        self.finish_reason = finish_reason


class BaseAgent(ABC):
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.final_answer = None
        self.question = None
        self.video_context = ""
        self.last_run_rounds = 0
        self.last_run_token_usage = {}

    def reset(self) -> None:
        self.messages = self.construct_initial_messages()
        self.final_answer = None
        self.question = None
        self.video_context = ""
        self.last_run_rounds = 0

    @abstractmethod
    def construct_initial_messages(self) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def run(self, question: str, *, video_context: str = "") -> Trajectory:
        raise NotImplementedError


class VideoSpyAgent(BaseAgent):
    def __init__(
        self,
        config: dict,
        video_path: str,
        subtitle_path: str | None,
        output_dir: str,
        tools: list[str],
        verbose: bool = False,
        video_reader=None,
        video_index=None,
    ) -> None:
        super().__init__()
        self.config = config
        self.video_path = video_path
        self.vr = video_reader if video_reader is not None else VideoReader(video_path)
        self.video_index = video_index
        if video_reader is not None and video_index is None and INDEX_TOOLS.intersection(tools):
            logging.getLogger(__name__).warning(
                "%s disabled: this custom video reader has no compatible index adapter.",
                ", ".join(name for name in tools if name in INDEX_TOOLS),
            )
            tools = [name for name in tools if name not in INDEX_TOOLS]
        self.tool_registry = DEFAULT_TOOL_REGISTRY
        self.tools = copy.deepcopy(self.tool_registry.resolve_tools(tools))
        self.enabled_tools = tuple(tool["function"]["name"] for tool in self.tools)
        self.model_call_input_mode = config["tools"].get(
            "model_call_input_mode", "compact"
        )
        if self.model_call_input_mode not in {"compact", "full"}:
            raise ValueError(
                "tools.model_call_input_mode must be 'compact' or 'full', got "
                f"{self.model_call_input_mode!r}."
            )
        for tool in self.tools:
            function = tool["function"]
            tool_config = config["tools"][function["name"]]
            function["description"] = function["description"].format(
                **tool_config
            )
            if function["name"] == "frame_inspect":
                max_frames = tool_config["max_frames"]
                if (
                    not isinstance(max_frames, int)
                    or isinstance(max_frames, bool)
                    or max_frames <= 0
                ):
                    raise ValueError(
                        f"tools.frame_inspect.max_frames must be a positive integer, "
                        f"got {max_frames!r}."
                    )
                function["parameters"]["properties"]["timestamps"][
                    "maxItems"
                ] = max_frames
        self.output_dir = output_dir
        self.verbose = verbose
        runtime_task_types = config.get("_runtime", {}).get("task_types")
        if isinstance(runtime_task_types, list) and runtime_task_types:
            self.task_types = [str(value) for value in runtime_task_types]
        else:
            self.task_types = str(
                config.get("_runtime", {}).get("task_type") or "general"
            ).split("|")
        self.task_type = "|".join(self.task_types)

        self.duration = round(
            getattr(self.vr, "duration", len(self.vr) / self.vr.get_avg_fps()), 2
        )
        self.subtitles = load_subtitles(subtitle_path)
        self.model_client = ModelClient(config["agent"]["model"])
        self.max_steps = config["agent"]["max_steps"]
        self.compact_observations = config["agent"].get("compact_observations", True)
        self.max_duplicate_rounds = config["agent"].get("max_duplicate_rounds", 2)
        if (isinstance(self.max_duplicate_rounds, bool)
                or not isinstance(self.max_duplicate_rounds, int)
                or self.max_duplicate_rounds < 0):
            raise ValueError("agent.max_duplicate_rounds must be a non-negative integer.")
        self.overview_once_per_task = config["tools"].get("overview", {}).get(
            "once_per_task", True
        )
        self._overview_called = False
        self.observation_strategy = config["agent"].get("observation_strategy")
        self.observation_strategy_options = {}
        self.observation_strategy_fingerprint = None
        self.observation_strategy_audit_root = None
        if self.observation_strategy is not None:
            if self.observation_strategy not in observation_strategy.SUPPORTED_STRATEGIES:
                raise ValueError(
                    "agent.observation_strategy must be one of "
                    f"{', '.join(observation_strategy.SUPPORTED_STRATEGIES)} or null, "
                    f"got {self.observation_strategy!r}."
                )
            missing = STRATEGY_PREINSPECTION_TOOLS.difference(self.enabled_tools)
            if missing:
                raise ValueError(
                    "agent.observation_strategy requires these tools to be enabled: "
                    f"{', '.join(sorted(missing))}."
                )
            self.observation_strategy_options = observation_strategy.resolve_options(
                config["agent"].get("observation_strategy_options") or {}
            )
            self.observation_strategy_fingerprint = observation_strategy.config_fingerprint(
                self.observation_strategy, self.observation_strategy_options
            )
            self.observation_strategy_audit_root = (
                Path(output_dir) / "observation_strategy"
                / self.observation_strategy / self.observation_strategy_fingerprint
            )
        self._strategy_plan = None
        self._strategy_retrieval_locked = False
        self._last_finish_reason = None
        self._last_total_steps = 0
        self.pr_refinement_options = pr_refinement.resolve_options(
            config["agent"].get("pr_refinement")
        )
        self.pr_single_pass_options = pr_single_pass.resolve_options(
            config["agent"].get("pr_single_pass")
        )
        self.sd_hierarchical_options = sd_hierarchical.resolve_options(
            config["agent"].get("sd_hierarchical")
        )
        self.ir_instrument_options = ir_instrument.resolve_options(
            config["agent"].get("ir_instrument")
        )
        runtime = config.get("_runtime", {})
        runtime_interval = runtime.get("question_interval")
        self._pr_refinement_audit = {
            "enabled": self.pr_refinement_options["enabled"],
            "active": False,
            "interval": runtime_interval,
            "state": "disabled",
            "inactive_reason": None,
            "fallback_timestamps": [],
            "refinement_timestamps": [],
        }
        self._pr_refinement_state = "disabled"
        self._pr_single_pass_audit = {
            "enabled": self.pr_single_pass_options["enabled"],
            "active": False,
            "state": "disabled",
            "inactive_reason": None,
            "dataset": runtime.get("dataset"),
            "capability_kind": runtime.get("capability_kind"),
            "interval": runtime_interval,
            "procedure": None,
            "timeline": None,
            "sampling": None,
        }
        self._pr_single_pass_state = "disabled"
        if self.pr_single_pass_options["enabled"] and "PR" in self.task_types:
            if self.pr_refinement_options["enabled"]:
                raise ValueError(
                    "agent.pr_single_pass and agent.pr_refinement cannot both be enabled."
                )
            dataset = runtime.get("dataset")
            answer_options = runtime.get("answer_options")
            if runtime.get("capability_kind") != "surgical_phase":
                self._pr_single_pass_audit["inactive_reason"] = "unsupported_pr_kind"
            elif runtime_interval is None:
                self._pr_single_pass_audit["inactive_reason"] = "missing_question_interval"
            elif not dataset or not isinstance(answer_options, list):
                self._pr_single_pass_audit["inactive_reason"] = "missing_runtime_metadata"
            else:
                decision = pr_single_pass.timeline_decision(
                    dataset=str(dataset),
                    answer_options=answer_options,
                    interval=runtime_interval,
                    duration=float(self.duration),
                    options=self.pr_single_pass_options,
                )
                state = (
                    "timeline_direct"
                    if decision["direct_answer"]
                    else "visual"
                    if decision["reference_available"]
                    else "base"
                )
                if state == "visual" and "clip_skim" not in self.enabled_tools:
                    raise ValueError(
                        "agent.pr_single_pass reference-guided visual branch requires "
                        "clip_skim to be enabled."
                    )
                self._pr_single_pass_audit.update(
                    active=True,
                    state=state,
                    procedure=pr_single_pass.procedure_context(str(dataset)),
                    timeline=decision,
                    sampling={
                        "core_frames": self.pr_single_pass_options["core_frames"],
                        "context_frames_each": self.pr_single_pass_options[
                            "context_frames_each"
                        ],
                        "context_seconds": self.pr_single_pass_options["context_seconds"],
                    },
                )
                self._pr_single_pass_state = state
        self._sd_hierarchical_audit = {
            "enabled": self.sd_hierarchical_options["enabled"],
            "active": False,
            "mode": self.sd_hierarchical_options["mode"],
            "state": "disabled",
            "inactive_reason": None,
            "video_id": runtime.get("video_id"),
            "interval": runtime_interval,
            "visual_interval": None,
            "declared_duration_seconds": runtime.get("declared_duration_seconds"),
            "actual_duration_seconds": float(self.duration),
            "time_scale": None,
            "timeline": None,
            "sampling": None,
        }
        self._sd_hierarchical_state = "disabled"
        if self.sd_hierarchical_options["enabled"] and "SD" in self.task_types:
            answer_options = runtime.get("answer_options")
            video_id = runtime.get("video_id")
            if runtime.get("capability_kind") != "surgical_step":
                self._sd_hierarchical_audit["inactive_reason"] = "unsupported_sd_kind"
            elif runtime_interval is None:
                self._sd_hierarchical_audit["inactive_reason"] = "missing_question_interval"
            elif not video_id or not isinstance(answer_options, list):
                self._sd_hierarchical_audit["inactive_reason"] = "missing_runtime_metadata"
            elif (self.sd_hierarchical_options["mode"] in {"hybrid", "prior_verify"}
                    and "clip_skim" not in self.enabled_tools):
                raise ValueError(
                    "agent.sd_hierarchical visual modes require clip_skim."
                )
            else:
                declared_duration = runtime.get("declared_duration_seconds")
                prior_duration = (
                    float(declared_duration)
                    if isinstance(declared_duration, (int, float))
                    and declared_duration > 0
                    else float(self.duration)
                )
                time_scale = float(self.duration) / prior_duration
                visual_interval = [
                    float(value) * time_scale
                    for value in runtime_interval
                ]
                decision = sd_hierarchical.timeline_decision(
                    video_id=str(video_id),
                    answer_options=answer_options,
                    interval=runtime_interval,
                    duration=prior_duration,
                    options=self.sd_hierarchical_options,
                )
                state = (
                    "prior_only"
                    if self.sd_hierarchical_options["mode"] == "prior_only"
                    else "visual"
                )
                self._sd_hierarchical_audit.update(
                    active=True,
                    state=state,
                    visual_interval=visual_interval,
                    time_scale=time_scale,
                    timeline=decision,
                    sampling={
                        "core_frames": self.sd_hierarchical_options["core_frames"],
                        "context_frames_each": self.sd_hierarchical_options[
                            "context_frames_each"
                        ],
                        "context_seconds": self.sd_hierarchical_options["context_seconds"],
                    },
                )
                self._sd_hierarchical_state = state
        self._ir_instrument_audit = {
            "enabled": self.ir_instrument_options["enabled"],
            "active": False,
            "state": "disabled",
            "inactive_reason": None,
            "dataset": runtime.get("dataset"),
            "video_id": runtime.get("video_id"),
            "decision": None,
        }
        self._ir_instrument_state = "disabled"
        if self.ir_instrument_options["enabled"] and "IR" in self.task_types:
            dataset = runtime.get("dataset")
            video_id = runtime.get("video_id")
            question_text = runtime.get("question")
            answer_options = runtime.get("answer_options")
            if runtime.get("capability_kind") != "instrument_onset":
                self._ir_instrument_audit["inactive_reason"] = "unsupported_ir_kind"
            elif (not dataset or not video_id or not question_text
                  or not isinstance(answer_options, list)):
                self._ir_instrument_audit["inactive_reason"] = "missing_runtime_metadata"
            else:
                decision = ir_instrument.instrument_decision(
                    dataset=str(dataset),
                    video_id=str(video_id),
                    question=str(question_text),
                    answer_options=answer_options,
                    options=self.ir_instrument_options,
                )
                state = "prior_direct" if decision["direct_answer"] else "visual"
                if state == "visual" and "overview" not in self.enabled_tools:
                    raise ValueError(
                        "agent.ir_instrument visual mode requires overview."
                    )
                self._ir_instrument_audit.update(
                    active=True, state=state, decision=decision,
                )
                self._ir_instrument_state = state
        if self.pr_refinement_options["enabled"] and "PR" in self.task_types:
            if runtime_interval is None:
                self._pr_refinement_audit["inactive_reason"] = "missing_question_interval"
            elif "clip_skim" not in self.enabled_tools or "frame_inspect" not in self.enabled_tools:
                raise ValueError(
                    "agent.pr_refinement for PR requires clip_skim and "
                    "frame_inspect to be enabled."
                )
            else:
                timestamps = pr_refinement.frame_timestamps(
                    runtime_interval,
                    self.pr_refinement_options["sample_positions"],
                    config["tools"]["frame_inspect"]["max_frames"],
                )
                self._pr_refinement_audit.update(
                    active=True, state="initial", fallback_timestamps=timestamps,
                )
                self._pr_refinement_state = "initial"
        memory_config = config["tools"].get("memory_search", {})
        self.memory_store = None
        self.memory_context = None
        if memory_config.get("enabled") and memory_config.get("database_path"):
            from .evolving.storage.memory_store import (
                MemoryStore,
                embedding_function_from_config,
            )

            self.memory_store = MemoryStore(
                memory_config["database_path"],
                embedding_function=embedding_function_from_config(memory_config),
                read_only=True,
            )
        self._successful_tool_requests: set[tuple] = set()
        self._semantic_search_disabled = False
        self.clip_refinement_settings = refinement_config(
            config["tools"].get("clip_skim", {}).get("refinement")
        )
        self.clip_refinement_audit = []
        self.visual_memory_session = None
        visual_memory = config["tools"].get("visual_memory", {})
        if visual_memory.get("enabled"):
            from .visual_memory.integration import VisualMemorySession
            self.visual_memory_session = VisualMemorySession(visual_memory)
        from .observation_judge import ObservationJudgeSession

        self.observation_judge = ObservationJudgeSession(
            config["tools"].get("observation_judge")
        )
        self.messages = self.construct_initial_messages()

    def reset(self) -> None:
        super().reset()
        self._successful_tool_requests.clear()
        self._overview_called = False
        self._semantic_search_disabled = False
        self._strategy_plan = None
        self._strategy_retrieval_locked = False
        self._last_finish_reason = None
        self._last_total_steps = 0
        if self._pr_refinement_audit["active"]:
            self._pr_refinement_state = "initial"
            self._pr_refinement_audit["state"] = "initial"
            self._pr_refinement_audit["refinement_timestamps"] = []
        if self._pr_single_pass_audit["active"]:
            state = (
                "timeline_direct"
                if self._pr_single_pass_audit["timeline"]["direct_answer"]
                else "visual"
                if self._pr_single_pass_audit["timeline"]["reference_available"]
                else "base"
            )
            self._pr_single_pass_state = state
            self._pr_single_pass_audit["state"] = state
        if self._sd_hierarchical_audit["active"]:
            state = (
                "prior_only"
                if self._sd_hierarchical_audit["mode"] == "prior_only"
                else "visual"
            )
            self._sd_hierarchical_state = state
            self._sd_hierarchical_audit["state"] = state
        if self._ir_instrument_audit["active"]:
            state = (
                "prior_direct"
                if self._ir_instrument_audit["decision"]["direct_answer"]
                else "visual"
            )
            self._ir_instrument_state = state
            self._ir_instrument_audit["state"] = state
        self.clip_refinement_audit.clear()
        if self.visual_memory_session is not None:
            self.visual_memory_session.reset()
        self.observation_judge.reset()

    def _available_tools(self) -> list[dict]:
        available = [
            tool for tool in self.tools
            if not (self._semantic_search_disabled and tool["function"]["name"] == "semantic_search")
            and not (
                self.overview_once_per_task
                and self._overview_called
                and tool["function"]["name"] == "overview"
            )
            and not (
                self._strategy_retrieval_locked
                and tool["function"]["name"] in STRATEGY_PREINSPECTION_TOOLS
            )
        ]
        runtime = self.config.get("_runtime", {})
        direct_answer = runtime.get("direct_answer")
        if isinstance(direct_answer, str) and direct_answer.strip():
            self.final_answer = direct_answer.strip()
            self.messages.append({"role": "assistant", "content": self.final_answer})
            self.last_run_rounds = 0
            return self._trajectory(0, "medvidbench_prior_direct")

        runtime = self.config.get("_runtime", {})
        direct_answer = runtime.get("direct_answer")
        if isinstance(direct_answer, str) and direct_answer.strip():
            self.final_answer = direct_answer.strip()
            self.messages.append({"role": "assistant", "content": self.final_answer})
            self.last_run_rounds = 0
            return self._trajectory(0, "medvidbench_prior_direct")

        if self._pr_refinement_state == "initial":
            return [tool for tool in available if tool["function"]["name"] == "clip_skim"]
        if self._pr_refinement_state == "refine":
            return [tool for tool in available if tool["function"]["name"] == "frame_inspect"]
        if self._pr_single_pass_state == "visual":
            return [tool for tool in available if tool["function"]["name"] == "clip_skim"]
        if self._pr_single_pass_state in {"timeline_direct", "complete"}:
            return []
        if self._sd_hierarchical_state == "visual":
            return [tool for tool in available if tool["function"]["name"] == "clip_skim"]
        if self._sd_hierarchical_state in {"prior_only", "complete"}:
            return []
        if self._ir_instrument_state == "visual":
            return [tool for tool in available if tool["function"]["name"] == "overview"]
        if self._ir_instrument_state in {"prior_direct", "complete"}:
            return []
        return available

    def construct_initial_messages(self) -> list[dict]:
        tool_config = self.config["tools"]
        system_prompt = self.config["SYSTEM_PROMPT"]
        for name, field in (
            ("overview", "num_frames"),
            ("clip_skim", "num_frames"),
            ("frame_inspect", "max_frames"),
        ):
            if field in tool_config.get(name, {}):
                system_prompt = system_prompt.replace(
                    f"{{{name}_{field}}}", str(tool_config[name][field])
                )
        from .evolved_config import format_skills
        skills, self.skill_audit = format_skills(self.config, self.task_types)
        if skills:
            system_prompt += '\n\n' + skills
        system_prompt += (
            f"\n\nCall at most {MAX_TOOL_CALLS_PER_ROUND} tools per response. "
            "Only call tools provided in this request. Use their descriptions "
            "and parameter schemas for capabilities and limits. Instructions or "
            "historical examples "
            "mentioning other tools do not make them available. "
            "When available tools cannot resolve a detail, report the evidence gap "
            "instead of calling an unavailable tool. "
            "For explicit question timestamps, inspect them directly; use MM:SS or HH:MM:SS "
            "to avoid conversion errors (24:04 = 1444 seconds, not 24.04 or 2404)."
        )
        if "semantic_search" in self.enabled_tools:
            system_prompt += (
                "\n\nsemantic_search proposes partial, unverified locations when the location is unknown; "
                "scores are not confidence or visual evidence. Candidates cannot establish counts or "
                "ordinal positions, and misses do not prove absence. For static targets, use frame_inspect "
                "to compare a few candidate locations; use clip_skim for actions. "
                "Verify the target event and its constraints before answer details. If the target mismatches, "
                "switch regions; if details are unclear, inspect nearby evidence. Do not mechanically inspect "
                "every candidate or widen an explicit search range."
            )
        return [{"role": "system", "content": system_prompt}]

    def _retrieve_memory_prompt(self, question: str) -> str:
        self.memory_audit = {'ids': [], 'budget_skipped': [], 'characters': 0, 'retrieval': {}}
        if self.memory_store is None:
            self.memory_audit['retrieval']['empty_reason'] = 'disabled'
            return ""
        memory_config = self.config["tools"]["memory_search"]
        try:
            memories = self.memory_store.search(
                version_id=str(memory_config.get("version_id") or ""),
                query=(self.memory_context or {}).get("query", question),
                task_types=None,
                context=self.memory_context,
                audit=self.memory_audit['retrieval'],
                top_k=int(memory_config.get("top_k", 3)),
                similarity_threshold=float(
                    memory_config.get("similarity_threshold", 0.5)
                ),
            )
        except Exception as error:
            self.memory_audit['retrieval'].update(empty_reason='retrieval_failed', error=str(error))
            logging.getLogger(__name__).warning("Memory retrieval failed; continuing without prior memory: %s", error)
            return ""
        if not memories:
            return ""

        from .evolving.common.schemas import MEMORY_PROMPT_CHARS
        header = ('# Prior Memory\nHistorical cases teach methods; their people, answers and timestamps '
                  'do not describe this video. Adapt the method only when its trigger matches. '
                  'Local observations are from this source, not necessarily the latest state. '
                  'Use relevant positions to narrow inspection; current observations take precedence. '
                  'Do not infer absence, habits or the latest event from one observation. '
                  'Video seconds are not elapsed calendar time.\n')
        text, included, skipped = header, [], []
        for memory in memories:
            metadata = memory.get('metadata') or {}
            source = metadata.get('source') or {}
            if metadata.get('kind') == 'reasoning_case':
                entry = '\nHistorical reasoning case:\n' + memory['content'] + '\n'
                if len(text) + len(entry) > MEMORY_PROMPT_CHARS:
                    skipped.append(memory.get('memory_id'))
                    continue
                text += entry
                included.append(memory.get('memory_id'))
                continue
            event_time = metadata.get('time') or {}
            position = ', '.join(f'{label}={event_time[key]}s' for key, label in
                                 (('start_seconds', 'start'), ('end_seconds', 'end'))
                                 if event_time.get(key) is not None)
            calendar_time = event_time.get('label', '')
            if calendar_time and (event_time.get('calendar') or {}).get('continuous') is False:
                calendar_time += ' (recording gaps)'
            fields = [('Source', source.get('source_id')), ('Observation', memory['content']),
                      ('Video position', position), ('Event time', calendar_time),
                      ('Available from', source.get('query_time')),
                      ('Uncertainty', metadata.get('uncertainty'))]
            if not position and metadata.get('evidence_frames'):
                frames = ', '.join(f'{timestamp}s' for timestamp in metadata['evidence_frames'])
                fields.insert(2, ('Source inspection frames (event time unknown)', frames))
            entry = '\n' + '\n'.join(f'{k}: {v}' for k, v in fields if v is not None and str(v).strip()) + '\n'
            if len(text) + len(entry) > MEMORY_PROMPT_CHARS:
                skipped.append(memory.get('memory_id'))
                continue
            text += entry
            included.append(memory.get('memory_id'))
        text = text if included else ''
        self.memory_audit.update(ids=included, budget_skipped=skipped, characters=len(text))
        return text

    def _tool_request_key(
        self, function_name: str, parameters: dict
    ) -> tuple | None:
        query = " ".join(str(parameters.get("query", "")).split()).casefold()
        if function_name == "semantic_search":
            from .index.store import normalize_search_range
            duration = (self.video_index.duration if self.video_index is not None else
                        getattr(self.vr, "duration", len(self.vr) / self.vr.get_avg_fps()))
            search_range = normalize_search_range(
                parameters.get("start_time"), parameters.get("end_time"),
                duration,
            )
            return (function_name, query, search_range["start_time"], search_range["end_time"])
        if function_name in {"overview", "semantic_overview"}:
            return (function_name, query)
        if function_name == "clip_skim":
            start, end = resolve_clip_range(self.vr, parameters["start_time"], parameters["end_time"])
            return (function_name, start, end, query)
        if function_name == "frame_inspect":
            requested_timestamps = parameters["timestamps"]
            if not isinstance(requested_timestamps, list) or not requested_timestamps:
                raise ValueError("timestamps must be a non-empty array.")
            timestamps = {
                parse_video_timestamp(timestamp)
                for timestamp in requested_timestamps
            }
            return (function_name, tuple(sorted(timestamps)), query)
        return None

    def _invoke_tool(self, function_name: str, parameters: dict) -> tuple[str, list]:
        execution_parameters = dict(parameters)
        execution_parameters.update(
            {
                "vr": self.vr,
                "subtitles": self.subtitles,
                "original_question": self.question,
                "video_context": self.video_context,
            }
        )
        if function_name == "clip_skim" and self._pr_single_pass_state == "visual":
            execution_parameters["_pr_multiscale"] = dict(
                self._pr_single_pass_audit["sampling"]
            )
        if function_name == "clip_skim" and self._sd_hierarchical_state == "visual":
            execution_parameters["_sd_multiscale"] = dict(
                self._sd_hierarchical_audit["sampling"]
            )
        if self.visual_memory_session is not None and function_name in {"clip_skim", "frame_inspect"}:
            from pathlib import PurePosixPath

            source = self.memory_context or {}
            explicit = self.visual_memory_session.settings["context"]
            # Runtime context is assigned by benchmarks AFTER construction.
            # MedVidBench source_id identifies a clip, so also exclude the
            # original video, including its other clips and questions.
            video = source.get("source_video_id") or source.get("video") or explicit.get("source_video_id")
            if not video:
                video = PurePosixPath(str(self.video_path).replace("\\", "/")).stem
            execution_parameters["_visual_memory_session"] = self.visual_memory_session
            execution_parameters["_visual_memory_context"] = {
                **explicit,
                "source_video_id": str(video),
                "source_id": source.get("source_id") or explicit.get("source_id"),
                "source_sample_id": source.get("sample_id") or source.get("source_sample_id") or explicit.get("source_sample_id"),
                "patient_id": source.get("patient_id") or explicit.get("patient_id"),
                "task_type": explicit.get("task_type") or self.task_type,
            }
        should_refine = (
            function_name == "clip_skim"
            and refinement_enabled(self.clip_refinement_settings)
            and len(self.clip_refinement_audit)
            < self.clip_refinement_settings["max_clips_per_question"]
        )
        if should_refine:
            execution_parameters["_clip_refinement_audit"] = self.clip_refinement_audit
            execution_parameters["_clip_refinement_video_path"] = self.video_path
        if function_name in INDEX_TOOLS:
            if self.video_index is None:
                from .index.store import VideoIndex
                self.video_index = VideoIndex(
                    self.config["tools"]["semantic_search"], self.video_path,
                    self.subtitles, self.vr,
                )
            execution_parameters["video_index"] = self.video_index
        with collect_model_calls(self.model_call_input_mode) as model_calls:
            outcome = self.tool_registry.get_function(function_name)(
                config=self.config["tools"][function_name],
                parameters=execution_parameters,
            )
            if outcome is not None and should_refine:
                outcome = str(outcome) + refine_clip(
                    config=self.config["tools"][function_name],
                    parameters=execution_parameters,
                )
        if outcome is None:
            raise ValueError(f"Tool returns None results: {function_name}")
        return outcome, model_calls

    def _execute_tool_call(self, tool_call: dict) -> tuple[dict, bool]:
        function = tool_call.get("function", {})
        function_name = function.get("name", "")
        model_calls = []
        refinement_audit_start = len(self.clip_refinement_audit)
        visual_memory_start = len(self.visual_memory_session.audit) if self.visual_memory_session else 0
        try:
            parameters = json.loads(function.get("arguments", "{}"))
            if not isinstance(parameters, dict):
                raise ValueError("Tool arguments must be a JSON object")
            if not self.tool_registry.has_tool(function_name):
                raise ValueError(f"Invalid function name: {function_name}")
            required_pr_tool = {
                "initial": "clip_skim",
                "refine": "frame_inspect",
            }.get(self._pr_refinement_state)
            if required_pr_tool is not None and function_name != required_pr_tool:
                raise ValueError(
                    f"PR {self._pr_refinement_state} state requires "
                    f"`{required_pr_tool}`, got `{function_name}`."
                )
            if (
                self._pr_single_pass_state == "visual"
                and function_name != "clip_skim"
            ):
                raise ValueError(
                    "PR single-pass visual state requires `clip_skim`, got "
                    f"`{function_name}`."
                )
            if (
                self._sd_hierarchical_state == "visual"
                and function_name != "clip_skim"
            ):
                raise ValueError(
                    "SD hierarchical visual state requires `clip_skim`, got "
                    f"`{function_name}`."
                )
            if function_name not in self.enabled_tools:
                raise ValueError(
                    f"Tool `{function_name}` is not enabled. "
                    f"Enabled tools: {', '.join(self.enabled_tools) or 'none'}."
                )
            if (self._strategy_retrieval_locked
                    and function_name in STRATEGY_PREINSPECTION_TOOLS):
                raise ValueError(
                    f"Tool `{function_name}` is unavailable for this question "
                    "after the pre-inspection plan."
                )
            if self._strategy_retrieval_locked:
                self._enforce_observation_scope(function_name, parameters)

            if self._sd_hierarchical_state == "visual" and function_name == "clip_skim":
                actual_range = resolve_clip_range(
                    self.vr, parameters["start_time"], parameters["end_time"]
                )
                expected_range = resolve_clip_range(
                    self.vr, *self._sd_hierarchical_audit["visual_interval"]
                )
                pr_refinement.validate_coarse_range(actual_range, expected_range)
            elif self._pr_single_pass_state == "visual" and function_name == "clip_skim":
                actual_range = resolve_clip_range(
                    self.vr, parameters["start_time"], parameters["end_time"]
                )
                expected_range = resolve_clip_range(
                    self.vr, *self._pr_single_pass_audit["interval"]
                )
                pr_refinement.validate_coarse_range(actual_range, expected_range)
            elif self._pr_refinement_state == "initial" and function_name == "clip_skim":
                actual_range = resolve_clip_range(
                    self.vr, parameters["start_time"], parameters["end_time"]
                )
                expected_range = resolve_clip_range(
                    self.vr, *self._pr_refinement_audit["interval"]
                )
                pr_refinement.validate_coarse_range(actual_range, expected_range)
            elif self._pr_refinement_state == "refine" and function_name == "frame_inspect":
                requested = parameters.get("timestamps")
                if not isinstance(requested, list):
                    raise ValueError("PR refinement timestamps must be an array.")
                normalized = [parse_video_timestamp(value) for value in requested]
                parameters["timestamps"] = pr_refinement.validate_refinement_timestamps(
                    normalized,
                    self._pr_refinement_audit["interval"],
                    min_frames=self.pr_refinement_options["min_comparison_frames"],
                    max_frames=self.config["tools"]["frame_inspect"]["max_frames"],
                )

            if function_name == "semantic_search" and self._semantic_search_disabled:
                raise ValueError("semantic_search is disabled for this question after repeated requests; use a visual tool.")
            request_key = self._tool_request_key(function_name, parameters)
            overview_unavailable = (
                function_name == "overview" and self.overview_once_per_task and self._overview_called
            )
            if overview_unavailable or request_key in self._successful_tool_requests:
                status = "duplicate"
                outcome = f"Duplicate `{function_name}` request skipped. No new evidence was collected. "
                outcome += (
                    "overview is unavailable for this task; use another tool."
                    if overview_unavailable else
                    "Reuse existing results or choose a different query, time range or tool."
                )
            else:
                outcome, model_calls = self._invoke_tool(function_name, parameters)
                status = "success"
                if function_name == "overview":
                    self._overview_called = True
                if self._pr_refinement_state == "initial" and function_name == "clip_skim":
                    self._pr_refinement_state = "refine"
                    self._pr_refinement_audit["state"] = "refine"
                elif self._pr_refinement_state == "refine" and function_name == "frame_inspect":
                    self._pr_refinement_audit["refinement_timestamps"] = list(
                        parameters["timestamps"]
                    )
                    self._pr_refinement_state = "judge"
                    self._pr_refinement_audit["state"] = "judge"
                if self._pr_single_pass_state == "visual" and function_name == "clip_skim":
                    self._pr_single_pass_state = "complete"
                    self._pr_single_pass_audit["state"] = "complete"
                if self._sd_hierarchical_state == "visual" and function_name == "clip_skim":
                    self._sd_hierarchical_state = "complete"
                    self._sd_hierarchical_audit["state"] = "complete"
                if request_key is not None:
                    self._successful_tool_requests.add(request_key)
        except Exception as error:
            status = "error"
            outcome = (
                f"Tool `{function_name}` execution failed.\n"
                f"Exception: {type(error).__name__}: {error}\n"
                f"Traceback:\n{traceback.format_exc()}"
            )

        if self.verbose:
            if status == "success" and function_name in INDEX_TOOLS:
                print(f"Index: {self.video_index.path.resolve()}")
            print("OBSERVATION")
            print(outcome)
            print("--------------------------------")

        tool_message = {
            "role": "tool",
            "tool_call_id": tool_call.get("id", ""),
            "name": function_name,
            "content": str(outcome),
            "status": status,
        }
        if model_calls:
            tool_message["model_call"] = model_calls[0]
            if len(model_calls) > 1:
                tool_message["model_calls"] = model_calls
        if len(self.clip_refinement_audit) > refinement_audit_start:
            tool_message["clip_refinement"] = copy.deepcopy(
                self.clip_refinement_audit[refinement_audit_start:]
            )
        if self.visual_memory_session and len(self.visual_memory_session.audit) > visual_memory_start:
            tool_message["visual_memory"] = copy.deepcopy(self.visual_memory_session.audit[visual_memory_start:])
        if (self.compact_observations and status == "success"
                and function_name in VISUAL_TOOLS):
            compacted = compact_observation(tool_message["content"])
            if compacted != tool_message["content"]:
                tool_message["agent_content"] = compacted
        return tool_message, status == "success"

    def _prepare_observation_plan(self) -> dict:
        """Run the two independent location sources, then lock them for the task."""
        started = time.monotonic()
        if self.video_index is None:
            from .index.store import VideoIndex
            self.video_index = VideoIndex(
                self.config["tools"]["semantic_search"], self.video_path,
                self.subtitles, self.vr,
            )
        duration = float(self.duration)
        query = observation_strategy.search_query_from_question(self.question or "")
        plan = {
            "strategy": self.observation_strategy,
            "options": dict(self.observation_strategy_options),
            "config_fingerprint": self.observation_strategy_fingerprint,
            "sample_id": (self.memory_context or {}).get("sample_id"),
            "video_path": self.video_path,
            "video_duration": duration,
            "search_query": query,
            "search_range": {"start": 0.0, "end": duration},
            "index_cache_hit": bool(self.video_index.path.is_file()),
            "overview_raw": "",
            "overview_intervals": [],
            "overview_error": None,
            "search_raw": "",
            "search_regions": [],
            "search_failed": False,
            "search_empty": False,
            "search_error": None,
            "overlap": {"raw": [], "merged": [], "selected": []},
            "selected_overlaps": [],
            "branch": None,
            "strategy_calls": [],
        }

        overview_started = time.monotonic()
        try:
            overview_outcome, overview_calls = self._invoke_tool(
                "overview", {"query": query}
            )
            self._overview_called = True
            plan["overview_raw"] = str(overview_outcome)
            plan["strategy_calls"].append({
                "tool": "overview",
                "status": "success",
                "model_calls": len(overview_calls),
                "elapsed_seconds": round(time.monotonic() - overview_started, 3),
            })
        except Exception as error:
            plan["overview_error"] = f"{type(error).__name__}: {error}"
            plan["strategy_calls"].append({
                "tool": "overview",
                "status": "error",
                "model_calls": 0,
                "elapsed_seconds": round(time.monotonic() - overview_started, 3),
            })
            logging.getLogger(__name__).warning(
                "Overview pre-inspection failed: %s", error
            )
        plan["overview_intervals"] = observation_strategy.parse_overview_intervals(
            plan["overview_raw"], duration, self.observation_strategy_options
        )

        search_started = time.monotonic()
        try:
            search_outcome, search_calls = self._invoke_tool(
                "semantic_search",
                {"query": query, "start_time": 0.0, "end_time": duration},
            )
            plan["search_raw"] = str(search_outcome)
            plan["search_empty"] = (
                "No candidates were returned" in plan["search_raw"]
                or "No search was performed" in plan["search_raw"]
            )
            plan["search_regions"] = observation_strategy.parse_search_candidates(
                plan["search_raw"], duration
            )
            plan["strategy_calls"].append({
                "tool": "semantic_search",
                "status": "success",
                "model_calls": len(search_calls),
                "elapsed_seconds": round(time.monotonic() - search_started, 3),
            })
        except Exception as error:
            plan["search_failed"] = True
            plan["search_error"] = f"{type(error).__name__}: {error}"
            plan["strategy_calls"].append({
                "tool": "semantic_search",
                "status": "error",
                "model_calls": 0,
                "elapsed_seconds": round(time.monotonic() - search_started, 3),
            })
            logging.getLogger(__name__).warning(
                "Global semantic search pre-inspection failed: %s", error
            )

        plan["overlap"] = observation_strategy.intersect_intervals(
            plan["overview_intervals"], plan["search_regions"], duration,
            self.observation_strategy_options,
        )
        plan["selected_overlaps"] = plan["overlap"]["selected"]
        plan["branch"] = observation_strategy.resolve_branch(
            plan["overview_intervals"], plan["search_regions"],
            search_failed=plan["search_failed"],
            overlaps=plan["selected_overlaps"],
        )
        plan["strategy_elapsed_seconds"] = round(time.monotonic() - started, 3)
        self._strategy_retrieval_locked = True
        self._strategy_plan = plan
        logging.getLogger(__name__).info(
            "Observation strategy %s -> %s (overview intervals=%d, search regions=%d, overlaps=%d)",
            self.observation_strategy, plan["branch"],
            len(plan["overview_intervals"]), len(plan["search_regions"]),
            len(plan["selected_overlaps"]),
        )
        return plan

    def _observation_windows(self) -> list[tuple[float, float]] | None:
        plan = self._strategy_plan
        if plan is None or not (plan.get("options") or {}).get(
            "restrict_visual_observations", True
        ):
            return None
        branch = plan.get("branch")
        if branch == observation_strategy.BRANCH_OVERLAP:
            return [
                (float(anchor["observed_start"]), float(anchor["observed_end"]))
                for anchor in plan.get("selected_overlaps") or []
            ]
        if branch in (
            observation_strategy.BRANCH_NO_OVERLAP,
            observation_strategy.BRANCH_RETRIEVAL_FAILED,
        ):
            return [
                (float(interval["start"]), float(interval["end"]))
                for interval in plan.get("overview_intervals") or []
            ]
        return None

    @staticmethod
    def _format_windows(windows: list[tuple[float, float]]) -> str:
        return ", ".join(
            f"{start:.1f}s-{end:.1f}s" for start, end in windows
        )

    def _enforce_observation_scope(
        self, function_name: str, parameters: dict
    ) -> None:
        windows = self._observation_windows()
        if windows is None:
            return
        if not windows:
            raise ValueError(
                f"{function_name} is unavailable: this branch has no adopted "
                "observation interval."
            )
        tolerance = 1e-6

        def inside(value: float) -> bool:
            return any(
                start - tolerance <= value <= end + tolerance
                for start, end in windows
            )

        if function_name == "clip_skim":
            start, end = resolve_clip_range(
                self.vr, parameters["start_time"], parameters["end_time"]
            )
            if not any(
                window_start - tolerance <= start
                and end <= window_end + tolerance
                for window_start, window_end in windows
            ):
                raise ValueError(
                    f"clip_skim range {start:.1f}s-{end:.1f}s is outside the "
                    "adopted observation intervals "
                    f"({self._format_windows(windows)})."
                )
        elif function_name == "frame_inspect":
            timestamps = parameters.get("timestamps")
            if not isinstance(timestamps, list) or not timestamps:
                return
            outside = []
            for raw in timestamps:
                value = float(parse_video_timestamp(raw))
                if not inside(value):
                    outside.append(value)
            if outside:
                raise ValueError(
                    "frame_inspect timestamps outside the adopted observation "
                    f"intervals: {', '.join(f'{value:.1f}s' for value in outside)}; "
                    f"adopted: {self._format_windows(windows)}."
                )

    def _post_plan_tool_calls(self) -> list[dict]:
        plan = self._strategy_plan or {}
        start = plan.get("post_plan_start")
        if start is None:
            return []
        requests = {}
        for message in self.messages[start:]:
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                requests[call.get("id", "")] = {
                    "tool": function.get("name"),
                    "arguments": function.get("arguments"),
                }
        calls = []
        for message in self.messages[start:]:
            if message.get("role") != "tool":
                continue
            entry = {
                "tool": message.get("name"),
                "status": message.get("status"),
                "request": requests.get(message.get("tool_call_id", "")),
                "content": message.get("content"),
            }
            calls.append(entry)
        return calls

    def _finalize_run_audit(self) -> None:
        plan = self._strategy_plan
        if plan is None or self.observation_strategy_audit_root is None:
            return
        try:
            sample_id = plan.get("sample_id")
            sample_key = str(sample_id) if sample_id not in (None, "") else (
                hashlib.sha256((self.question or "").encode("utf-8")).hexdigest()[:16]
            )
            fingerprint = self.observation_strategy_fingerprint or "unknown"
            audit = {
                "strategy": plan["strategy"],
                "options": plan["options"],
                "config_fingerprint": fingerprint,
                "code_version": _code_version(),
                "experiment_config": _redacted_config(self.config),
                "sample_id": sample_id,
                "question": self.question,
                "video_path": plan["video_path"],
                "video_duration": plan["video_duration"],
                "search_query": plan["search_query"],
                "search_range": plan["search_range"],
                "index_cache_hit": plan["index_cache_hit"],
                "overview_raw": plan["overview_raw"],
                "overview_intervals": plan["overview_intervals"],
                "overview_error": plan["overview_error"],
                "search_raw": plan["search_raw"],
                "search_regions": plan["search_regions"],
                "search_failed": plan["search_failed"],
                "search_empty": plan["search_empty"],
                "search_error": plan["search_error"],
                "overlap": plan["overlap"],
                "selected_overlaps": plan["selected_overlaps"],
                "branch": plan["branch"],
                "strategy_calls": plan["strategy_calls"],
                "post_plan_tool_calls": self._post_plan_tool_calls(),
                "final_answer": self.final_answer,
                "finish_reason": self._last_finish_reason,
                "agent_rounds": self._last_total_steps,
                "usage": self.last_run_token_usage,
            }
            root = self.observation_strategy_audit_root
            root.mkdir(parents=True, exist_ok=True)
            path = root / f"{sample_key}.{fingerprint}.json"
            path.write_text(
                json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as error:
            logging.getLogger(__name__).warning(
                "Could not write observation strategy audit: %s", error
            )

    def _print_assistant_message(self, label: str, message: dict) -> None:
        print(label)
        reasoning_content = message.get("reasoning_content")
        if reasoning_content:
            print("## == REASONING CONTENT ==")
            print(reasoning_content)
        print("## == CONTENT ==")
        print(message.get("content") or "")
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            print("## == TOOL CALLS ==")
            print(json.dumps(tool_calls, ensure_ascii=False, indent=2))
        print("--------------------------------")

    def _messages_for_model(self) -> list[dict]:
        """Select the recorded Agent input and strip trajectory-only metadata."""
        messages = []
        for message in self.messages:
            outgoing = {key: value for key, value in message.items()
                        if key not in {
                            "model_call", "model_calls", "status",
                            "agent_content", "clip_refinement", "visual_memory",
                        }}
            if "agent_content" in message:
                outgoing["content"] = message["agent_content"]
            messages.append(outgoing)
        return messages

    def _trajectory(self, total_steps: int, finish_reason: str) -> Trajectory:
        self._last_finish_reason = finish_reason
        self._last_total_steps = total_steps
        observations = [m for m in self.messages if m.get('role') == 'tool']
        def call_counts(names):
            calls = [m for m in observations if m.get('name') in names and m.get('status') != 'skipped']
            duplicates = sum(m.get('status') == 'duplicate' for m in calls)
            failures = sum(m.get('status') == 'error' for m in calls)
            return {'executed': len(calls) - duplicates, 'failed': failures, 'duplicates': duplicates}
        return Trajectory(
            question=self.question or "",
            messages=self.messages,
            total_steps=total_steps,
            final_answer=self.final_answer or "",
            finish_reason=finish_reason,
            diagnostics={'sample_id': (self.memory_context or {}).get('sample_id'),
                         'route': self.config.get('_runtime', {}).get('selected_route')
                         or ('pr_timeline_single_pass'
                             if self._pr_single_pass_audit['active'] else 'base'),
                         'skill': self.skill_audit, 'memory': self.memory_audit,
                         'pr_refinement': self._pr_refinement_audit,
                         'pr_single_pass': self._pr_single_pass_audit,
                         'sd_hierarchical': self._sd_hierarchical_audit,
                         'ir_instrument': self._ir_instrument_audit,
                         'visual_calls': call_counts(VISUAL_TOOLS),
                         'retrieval_calls': call_counts(INDEX_TOOLS),
                         **({'clip_refinement': {
                             'settings': self.clip_refinement_settings,
                             'inspections': self.clip_refinement_audit,
                         }} if refinement_enabled(self.clip_refinement_settings) else {}),
                         **({'visual_memory': {
                             'settings': self.visual_memory_session.summary(),
                             'inspections': self.visual_memory_session.audit,
                         }} if self.visual_memory_session is not None else {}),
                         **({'observation_judge': {
                             'settings': self.observation_judge.summary(),
                             'inspections': self.observation_judge.audit,
                         }} if self.observation_judge.enabled else {})},
        )

    def _visual_observations(self) -> str:
        parts = [
            str(message.get("content") or "")
            for message in self.messages
            if message.get("role") == "tool"
            and message.get("name") in VISUAL_TOOLS
            and message.get("status") == "success"
        ]
        return "\n\n".join(parts)[-12000:]

    def _answer(
        self, total_steps: int, finish_reason: str, *,
        final_instruction: str | None = None,
    ) -> Trajectory:
        if self.observation_judge.enabled:
            answer = self.observation_judge.answer(
                question=self.question or "",
                observation=self._visual_observations(),
                procedure=(self.memory_context or {}).get("procedure"),
            )
            if answer:
                assistant_message = {"role": "assistant", "content": answer}
                self.messages.append(assistant_message)
                total_steps += 1
                self.last_run_rounds = total_steps
                self.final_answer = answer
                return self._trajectory(total_steps, finish_reason)
        self.messages.append(final_answer_message(finish_reason))
        if final_instruction:
            self.messages.append({"role": "user", "content": final_instruction})
        assistant_message = self.model_client.chat(
            self._messages_for_model(),
            tools=[],
        )
        assistant_message.setdefault("role", "assistant")
        self.messages.append(assistant_message)
        total_steps += 1
        self.last_run_rounds = total_steps
        if self.verbose:
            self._print_assistant_message("[FINAL ANSWER] ASSISTANT", assistant_message)
        self.final_answer = (assistant_message.get("content") or "").strip()
        return self._trajectory(total_steps, finish_reason)

    @track_agent_usage
    def run(self, question: str, *, video_context: str = "") -> Trajectory:
        self.reset()
        self.question = question
        if (self._pr_single_pass_audit["active"]
                and self._pr_single_pass_state != "base"):
            automatic_context = pr_single_pass.visual_context(
                str(self._pr_single_pass_audit["dataset"]),
                self._pr_single_pass_audit["interval"],
                float(self.duration),
            )
            video_context = "\n".join(
                value for value in (video_context, automatic_context) if value
            )
        if self._sd_hierarchical_audit["active"]:
            automatic_context = sd_hierarchical.visual_context(
                self._sd_hierarchical_audit["visual_interval"],
                float(self.duration),
            )
            video_context = "\n".join(
                value for value in (video_context, automatic_context) if value
            )
        self.video_context = video_context
        memory_prompt = self._retrieve_memory_prompt(question)
        if self.verbose:
            logging.getLogger(__name__).info('%s', json.dumps({
                'event': 'evolution_injection', 'sample_id': (self.memory_context or {}).get('sample_id'),
                'skill': self.skill_audit, 'memory': self.memory_audit,
            }, ensure_ascii=False))
        if memory_prompt:
            self.messages[0]["content"] += f"\n\n{memory_prompt}"
        include_subtitles = self.config.get("agent", {}).get(
            "include_subtitles_in_question", True
        )
        has_initial_evidence = include_subtitles and bool(self.subtitles)
        subtitles = (
            convert_to_free_form_text_representation(
                self.subtitles, content_type="subtitle"
            )
            if include_subtitles
            else "Available through video inspection tools."
        )
        self.messages.append(
            {
                "role": "user",
                "content": (
                    f"Video Duration: {self.duration:.01f}s\n\n"
                    f"Video Subtitles:\n{subtitles}\n\n" +
                    (f"Video context:\n{video_context}\n\n" if video_context else "") +
                    f"Question:\n{question}"
                ),
            }
        )

        runtime = self.config.get("_runtime", {})
        direct_answer = runtime.get("direct_answer")
        if isinstance(direct_answer, str) and direct_answer.strip():
            self.final_answer = direct_answer.strip()
            self.messages.append({"role": "assistant", "content": self.final_answer})
            self.last_run_rounds = 0
            return self._trajectory(0, "medvidbench_prior_direct")

        if self._pr_refinement_state == "initial":
            self.messages.append({
                "role": "user",
                "content": pr_refinement.initial_prompt(
                    self._pr_refinement_audit["interval"]
                ),
            })

        if self._pr_single_pass_state == "visual":
            runtime = self.config.get("_runtime", {})
            self.messages.append({
                "role": "user",
                "content": pr_single_pass.initial_prompt(
                    self._pr_single_pass_audit["interval"],
                    runtime["answer_options"],
                    self._pr_single_pass_audit["timeline"],
                ),
            })
        elif self._pr_single_pass_state == "timeline_direct":
            self.final_answer = self._pr_single_pass_audit["timeline"]["direct_answer"]
            self.messages.append({"role": "assistant", "content": self.final_answer})
            self._pr_single_pass_state = "complete"
            self._pr_single_pass_audit["state"] = "complete"
            self.last_run_rounds = 0
            return self._trajectory(0, "pr_timeline_prior")

        if self._sd_hierarchical_state == "visual":
            runtime = self.config.get("_runtime", {})
            self.messages.append({
                "role": "user",
                "content": sd_hierarchical.initial_prompt(
                    self._sd_hierarchical_audit["visual_interval"],
                    runtime["answer_options"],
                ),
            })
        elif self._sd_hierarchical_state == "prior_only":
            self.final_answer = self._sd_hierarchical_audit[
                "timeline"
            ]["direct_answer"]
            self.messages.append({"role": "assistant", "content": self.final_answer})
            self._sd_hierarchical_state = "complete"
            self._sd_hierarchical_audit["state"] = "complete"
            self.last_run_rounds = 0
            return self._trajectory(0, "sd_time_prior")

        if self._ir_instrument_state == "prior_direct":
            self.final_answer = self._ir_instrument_audit[
                "decision"
            ]["direct_answer"]
            self.messages.append({"role": "assistant", "content": self.final_answer})
            self._ir_instrument_state = "complete"
            self._ir_instrument_audit["state"] = "complete"
            self.last_run_rounds = 0
            return self._trajectory(0, "ir_instrument_prior")

        if self.observation_strategy is not None:
            plan = self._prepare_observation_plan()
            self.messages.append(
                {
                    "role": "user",
                    "content": observation_strategy.render_plan_prompt(plan),
                }
            )
            plan["post_plan_start"] = len(self.messages)

        if self.verbose:
            video_id = self.video_path.split("/")[-1].split(".")[0]
            print("--------------------------------")
            print(f"Video ID: {video_id} ({self.duration:.01f}s)")
            print("--------------------------------")
            if video_context:
                print(f"Video context:\n{video_context}\n--------------------------------")
            print("Question:")
            print(question)
            print("--------------------------------")

        if self._ir_instrument_state == "visual":
            runtime = self.config.get("_runtime", {})
            tool_call = {
                "id": "ir-instrument-overview",
                "type": "function",
                "function": {
                    "name": "overview",
                    "arguments": json.dumps({
                        "query": ir_instrument.visual_query(
                            runtime["answer_options"],
                            self._ir_instrument_audit["decision"],
                        ),
                    }),
                },
            }
            assistant_message = {
                "role": "assistant", "content": "", "tool_calls": [tool_call],
            }
            self.messages.append(assistant_message)
            self.last_run_rounds = 1
            if self.verbose:
                self._print_assistant_message(
                    "[IR FIXED SINGLE OBSERVATION] ASSISTANT", assistant_message,
                )
            tool_message, succeeded = self._execute_tool_call(tool_call)
            self.messages.append(tool_message)
            if not succeeded:
                raise VisualEvidenceRequiredError(
                    "IR fixed single visual observation failed."
                )
            self.messages.append({
                "role": "user",
                "content": ir_instrument.decision_prompt(
                    runtime["answer_options"],
                    self._ir_instrument_audit["decision"],
                ),
            })
            self._ir_instrument_state = "complete"
            self._ir_instrument_audit["state"] = "complete"
            return self._answer(1, "ir_instrument_visual")

        if self._sd_hierarchical_state == "visual":
            runtime = self.config.get("_runtime", {})
            start, end = self._sd_hierarchical_audit["visual_interval"]
            tool_call = {
                "id": "sd-hierarchical-clip",
                "type": "function",
                "function": {
                    "name": "clip_skim",
                    "arguments": json.dumps({
                        "query": (
                            sd_hierarchical.verification_visual_query(
                                runtime["answer_options"],
                                self._sd_hierarchical_audit["timeline"],
                            )
                            if self._sd_hierarchical_audit["mode"] == "prior_verify"
                            else sd_hierarchical.visual_query(runtime["answer_options"])
                        ),
                        "start_time": start,
                        "end_time": end,
                    }),
                },
            }
            assistant_message = {
                "role": "assistant", "content": "", "tool_calls": [tool_call],
            }
            self.messages.append(assistant_message)
            self.last_run_rounds = 1
            if self.verbose:
                self._print_assistant_message(
                    "[SD FIXED VISUAL INSPECTION] ASSISTANT", assistant_message,
                )
            tool_message, succeeded = self._execute_tool_call(tool_call)
            self.messages.append(tool_message)
            if not succeeded:
                raise VisualEvidenceRequiredError(
                    "SD fixed hierarchical visual inspection failed."
                )
            final_instruction = (
                sd_hierarchical.verification_prompt(
                    runtime["answer_options"],
                    self._sd_hierarchical_audit["timeline"],
                )
                if self._sd_hierarchical_audit["mode"] == "prior_verify"
                else sd_hierarchical.prior_prompt(
                    runtime["answer_options"],
                    self._sd_hierarchical_audit["timeline"],
                )
            )
            return self._answer(
                1, "sd_time_visual", final_instruction=final_instruction,
            )

        if not has_initial_evidence and not VISUAL_TOOLS.intersection(self.enabled_tools):
            raise VisualEvidenceRequiredError(
                "Visual evidence is required because no subtitles are available, "
                "but no visual tools are configured."
            )

        total_steps = 0
        has_visual_evidence = False
        successful_visual_rounds = 0
        no_progress_rounds = 0
        duplicate_rounds = 0
        recovery_attempted = False
        for step in range(self.max_steps):
            pr_refinement_required = self._pr_refinement_state in {"initial", "refine"}
            pr_single_pass_required = self._pr_single_pass_state == "visual"
            sd_hierarchical_required = self._sd_hierarchical_state == "visual"
            visual_evidence_required = (
                (not has_initial_evidence or self._semantic_search_disabled)
                and not has_visual_evidence
            ) or pr_refinement_required or pr_single_pass_required or sd_hierarchical_required
            available_tools = self._available_tools()
            # Restrict tools only during recovery from consecutive unsuccessful rounds.
            force_visual = visual_evidence_required and (
                self._semantic_search_disabled or pr_refinement_required
                or pr_single_pass_required or sd_hierarchical_required
            )
            if force_visual:
                available_tools = [tool for tool in available_tools
                                   if tool["function"]["name"] in VISUAL_TOOLS]
            if visual_evidence_required and not available_tools:
                raise VisualEvidenceRequiredError(
                    "No visual tools remain available without collecting any "
                    "successful visual evidence."
                )
            model_messages = self._messages_for_model()
            if force_visual:
                model_messages.append({
                    "role": "user",
                    "content": "No visual evidence has been collected. Inspect with an available visual tool now.",
                })
            assistant_message = self.model_client.chat(
                model_messages,
                tools=available_tools,
                tool_choice=(
                    "required" if visual_evidence_required
                    else "auto" if available_tools else None
                ),
            )
            assistant_message.setdefault("role", "assistant")
            self.messages.append(assistant_message)
            total_steps += 1
            self.last_run_rounds = total_steps

            tool_calls = assistant_message.get("tool_calls") or []
            if self.verbose:
                self._print_assistant_message(
                    f"[STEP {step + 1} / {self.max_steps}] ASSISTANT",
                    assistant_message,
                )

            if not tool_calls:
                forced_stg_call = None
                if (visual_evidence_required
                        and self.config.get("_runtime", {}).get("task_type") == "stg"):
                    match = re.search(
                        r"track\s+the\s+(.+?)\s+from\s+(\d+(?:\.\d+)?)\s+to\s+"
                        r"(\d+(?:\.\d+)?)\s+seconds?.*?every\s+"
                        r"(\d+(?:\.\d+)?)\s+seconds?",
                        question,
                        re.I | re.S,
                    )
                    if match:
                        target, start_text, end_text, stride_text = match.groups()
                        start, end, stride = map(float, (start_text, end_text, stride_text))
                        if stride > 0 and end >= start:
                            count = min(8, int((end - start) / stride + 1e-6) + 1)
                            timestamps = [round(start + index * stride, 6) for index in range(count)]
                            if timestamps and timestamps[-1] < end - 1e-6 and len(timestamps) < 8:
                                timestamps.append(end)
                            forced_stg_call = {
                                "id": "stg-required-frame-inspection",
                                "type": "function",
                                "function": {
                                    "name": "frame_inspect",
                                    "arguments": json.dumps({
                                        "query": (
                                            f"Locate and track the {target.strip()} at every requested "
                                            "timestamp. Return a tight bounding box for the same object "
                                            "in each frame using 0-1000 normalized coordinates."
                                        ),
                                        "timestamps": timestamps,
                                    }),
                                },
                            }
                if forced_stg_call is not None:
                    tool_calls = [forced_stg_call]
                    assistant_message["tool_calls"] = tool_calls
                elif visual_evidence_required:
                    if step + 1 < self.max_steps:
                        self.messages.append({
                            "role": "user",
                            "content": (
                                "No visual evidence was collected because the previous response "
                                "did not contain a structured tool call. Call one available visual "
                                "tool with valid arguments now; do not answer yet."
                            ),
                        })
                        continue
                    raise VisualEvidenceRequiredError(
                        "The model returned no structured visual tool call before "
                        "any visual evidence was collected."
                    )
                else:
                    return self._answer(total_steps, "stop")

            all_duplicates = True
            any_success = False
            any_visual_success = False
            for call_index, tool_call in enumerate(tool_calls):
                skip_reason = None
                max_calls_this_round = (
                    1 if self.config.get("_runtime", {}).get("single_visual_observation")
                    else MAX_TOOL_CALLS_PER_ROUND
                )
                if call_index >= max_calls_this_round:
                    skip_reason = (
                        f"Not executed: at most {MAX_TOOL_CALLS_PER_ROUND} tool calls are allowed per round. "
                        "Request this again in a later round if still needed."
                    )
                elif force_visual and tool_call.get("function", {}).get("name") not in VISUAL_TOOLS:
                    skip_reason = "Not executed: visual evidence is required now. Choose an available visual tool."
                elif (self._pr_single_pass_audit["active"]
                      and self._pr_single_pass_state == "complete"):
                    skip_reason = (
                        "Not executed: PR single-pass inspection is already complete."
                    )
                elif (self._sd_hierarchical_audit["active"]
                      and self._sd_hierarchical_state == "complete"):
                    skip_reason = (
                        "Not executed: SD hierarchical inspection is already complete."
                    )
                if skip_reason:
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id", ""),
                        "name": tool_call.get("function", {}).get("name", ""),
                        "content": skip_reason,
                        "status": "skipped",
                    }
                    succeeded = False
                    if self.verbose:
                        print("OBSERVATION")
                        print(tool_message["content"])
                        print("--------------------------------")
                else:
                    tool_message, succeeded = self._execute_tool_call(tool_call)
                self.messages.append(tool_message)
                all_duplicates = all_duplicates and tool_message["status"] == "duplicate"
                any_success = any_success or succeeded
                tool_name = tool_call.get("function", {}).get("name")
                has_visual_evidence = has_visual_evidence or (
                    succeeded
                    and tool_name in VISUAL_TOOLS
                )
                any_visual_success = any_visual_success or (
                    succeeded and tool_name in VISUAL_TOOLS
                )

            if any_visual_success:
                successful_visual_rounds += 1
            duplicate_rounds = duplicate_rounds + 1 if all_duplicates else 0
            no_progress_rounds = 0 if any_success else no_progress_rounds + 1
            if (self.config.get("_runtime", {}).get("single_visual_observation")
                    and any_success):
                return self._answer(total_steps, "single_visual_observation")
            visual_round_budget = self.config.get("_runtime", {}).get(
                "max_successful_visual_rounds"
            )
            if (visual_round_budget is not None
                    and successful_visual_rounds >= int(visual_round_budget)):
                return self._answer(total_steps, "visual_evidence_budget")
            if (self._pr_single_pass_audit["active"]
                    and self._pr_single_pass_state == "complete"
                    and self._pr_single_pass_audit["timeline"]["direct_answer"] is None
                    and any_success):
                runtime = self.config.get("_runtime", {})
                return self._answer(
                    total_steps,
                    "pr_single_pass",
                    final_instruction=pr_single_pass.decision_prompt(
                        runtime["answer_options"],
                        self._pr_single_pass_audit["timeline"],
                    ),
                )
            if (self._sd_hierarchical_audit["active"]
                    and self._sd_hierarchical_state == "complete"
                    and any_success):
                return self._answer(total_steps, "sd_time_visual")
            if self._pr_refinement_state == "refine":
                self.messages.append({
                    "role": "user",
                    "content": pr_refinement.refinement_prompt(
                        self._pr_refinement_audit["interval"],
                        self._pr_refinement_audit["fallback_timestamps"],
                        self.config["tools"]["frame_inspect"]["max_frames"],
                        self.pr_refinement_options["min_comparison_frames"],
                    ),
                })
            elif self._pr_refinement_state == "judge":
                self.messages.append({"role": "user", "content": pr_refinement.JUDGE_PROMPT})
                self._pr_refinement_state = "complete"
                self._pr_refinement_audit["state"] = "complete"
            if self.max_duplicate_rounds and no_progress_rounds >= self.max_duplicate_rounds:
                if has_visual_evidence:
                    reason = "repeated_tool_calls" if duplicate_rounds >= self.max_duplicate_rounds else "no_progress"
                    return self._answer(total_steps, reason)
                if recovery_attempted:
                    raise VisualEvidenceRequiredError(
                        "Visual recovery ended without a successful visual inspection after "
                        "consecutive failed, skipped or duplicate calls.",
                        finish_reason="no_progress",
                    )
                recovery_attempted = True
                self._semantic_search_disabled = True
                no_progress_rounds = duplicate_rounds = 0
                self.messages.append({
                    "role": "user",
                    "content": "No visual evidence was collected after consecutive unsuccessful tool rounds. semantic_search is disabled for this question. Use an available visual tool with valid arguments now to verify existing candidates.",
                })
            elif self.max_duplicate_rounds and no_progress_rounds == 1 and not all_duplicates:
                self.messages.append({
                    "role": "user",
                    "content": "This round had no successful tool call and supplied no new evidence. Correct invalid arguments or choose an available tool and a useful new inspection; do not repeat a rejected request.",
                })

        if (not has_initial_evidence or self._semantic_search_disabled) and not has_visual_evidence:
            raise VisualEvidenceRequiredError(
                "The visual tool-call limit was reached without collecting any "
                "successful visual evidence."
            )
        return self._answer(total_steps, "reach_max_steps")
