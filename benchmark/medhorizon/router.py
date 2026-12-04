"""Deterministic MedHorizon routing over the established 13 capabilities."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


DEFAULT_SD_GATE_PATH = Path(__file__).with_name("assets") / "sd_fixed20_gate_seed42.json"


CAPABILITY_ROUTES = {
    "PR": "pr_timeline_single_pass",
    "LLS": "refine",
    "CPR": "refine",
    "RL": "base",
    "RSR": "base",
    "LA": "base",
    "size": "base",
    "site": "base",
    "SD": "sd_gated_prior_base",
    "Hist": "base",
    "BPQ": "base",
    "IR": "ir_instrument_prior",
    "WR": "base",
}

REFINEMENT = {
    "high_resolution": True,
    "temporal_fill": True,
    "high_resolution_frames": 4,
    "temporal_frames": 4,
    "max_clips_per_question": 1,
}
REFINEMENT_OFF = {
    "high_resolution": False,
    "temporal_fill": False,
}

EXPERIMENTAL_ROUTES = frozenset({
    "sd_time_prior", "sd_time_visual", "sd_prior_verify",
})


@lru_cache(maxsize=4)
def load_sd_gate(
    path: str,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Split frozen SD evaluation IDs into direct, reference-visual and Base."""
    gate_path = Path(path).expanduser()
    if not gate_path.is_absolute() and not gate_path.is_file():
        gate_path = Path(__file__).resolve().parents[2] / gate_path
    value = json.loads(gate_path.resolve().read_text(encoding="utf-8"))
    high = frozenset(str(uid) for uid in value.get("high_confidence_uids", []))
    low = frozenset(str(uid) for uid in value.get("base_fallback_uids", []))
    thresholds = value.get("gate") or {}
    audit = value.get("audit") or {}
    min_support = int(thresholds.get("min_support_videos", 1))
    max_distance = float(thresholds.get("max_nearest_distance", 0.1))
    reference = frozenset(
        uid for uid in low
        if uid in audit
        and int(audit[uid].get("support_videos", 0)) >= min_support
        and float(audit[uid].get("nearest_distance", float("inf"))) <= max_distance
    )
    base = low - reference
    if (value.get("version") != 1 or not high or not low or high & low
            or reference & base or reference | base != low):
        raise ValueError(f"Invalid SD confidence gate: {gate_path}")
    return high, reference, base


def route_sample(sample: dict, routing_config: dict | None = None) -> str:
    force_route = (routing_config or {}).get("force_route")
    if force_route is not None:
        allowed_routes = (
            frozenset(CAPABILITY_ROUTES.values()) | EXPERIMENTAL_ROUTES
        )
        if force_route not in allowed_routes:
            raise ValueError(
                f"Unsupported forced MedHorizon route: {force_route!r}"
            )
        return force_route
    capability = sample.get("capability")
    overrides = (routing_config or {}).get("overrides") or {}
    if capability in overrides:
        route = overrides[capability]
        if route not in EXPERIMENTAL_ROUTES:
            raise ValueError(
                f"Unsupported MedHorizon route override for {capability}: {route!r}"
            )
        return route
    if capability == "SD":
        gate_path = (routing_config or {}).get("sd_gate_path", DEFAULT_SD_GATE_PATH)
        high, reference, base = load_sd_gate(str(gate_path))
        uid = str(sample.get("uid"))
        if uid in high:
            return "sd_time_prior"
        if uid in reference:
            return "sd_prior_verify"
        # Frozen out-of-distribution items and all source/non-evaluation items use Base.
        return "base"
    try:
        return CAPABILITY_ROUTES[capability]
    except KeyError as error:
        raise ValueError(f"Unroutable MedHorizon capability: {capability!r}") from error


def apply_route(config: dict, route: str) -> dict:
    """Enable exactly the mechanism selected for one question."""
    leaf_routes = frozenset(CAPABILITY_ROUTES.values()) - {"sd_gated_prior_base"}
    if route not in leaf_routes | EXPERIMENTAL_ROUTES:
        raise ValueError(f"Unknown MedHorizon route: {route!r}")

    agent = config.setdefault("agent", {})
    agent.setdefault("pr_single_pass", {})["enabled"] = route == "pr_timeline_single_pass"
    agent.setdefault("pr_refinement", {})["enabled"] = False
    agent.setdefault("ir_instrument", {})["enabled"] = route == "ir_instrument_prior"
    sd_options = agent.setdefault("sd_hierarchical", {})
    sd_options["enabled"] = route in EXPERIMENTAL_ROUTES
    if route in EXPERIMENTAL_ROUTES:
        sd_options["mode"] = {
            "sd_time_prior": "prior_only",
            "sd_time_visual": "hybrid",
            "sd_prior_verify": "prior_verify",
        }[route]

    tools = config.setdefault("tools", {})
    clip_options = tools.setdefault("clip_skim", {})
    clip_options["refinement"] = dict(
        REFINEMENT if route == "refine" else REFINEMENT_OFF
    )
    if route == "pr_timeline_single_pass":
        pr_options = agent.get("pr_single_pass") or {}
        clip_options["num_frames"] = (
            int(pr_options.get("core_frames", 12))
            + 2 * int(pr_options.get("context_frames_each", 2))
        )
    elif route in EXPERIMENTAL_ROUTES:
        sd_sampling = agent.get("sd_hierarchical") or {}
        clip_options["num_frames"] = (
            int(sd_sampling.get("core_frames", 12))
            + 2 * int(sd_sampling.get("context_frames_each", 4))
        )
    tools.setdefault("observation_judge", {})["enabled"] = route == "judge"
    return config
