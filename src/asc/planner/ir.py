from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from asc.llm import ChatLLM
from asc.planner.ir_greedy import IRGreedyGrounder
from asc.planner.json_utils import parse_json_object
from asc.schemas import Requirement
from asc.smt import ConstraintChecker
from asc.smt.ir_solver import IRSolver
from asc.trajectory import TrajectoryRecorder


@dataclass(frozen=True)
class IRPlannerConfig:
    output_dir: Path = Path("outputs")
    oracle_constraints: bool = True
    constraint_source: str = "oracle"
    max_ir_repairs: int = 1
    ablation: str | None = None
    detailed_solver_feedback: bool = True
    solver_verification: bool = True


class IRPlanner:
    def __init__(
        self,
        llm: ChatLLM | None,
        prompts: "IRPromptProvider",
        solver: IRSolver,
        checker: ConstraintChecker,
        config: IRPlannerConfig,
        mock_llm: bool = False,
    ):
        self.llm = llm
        self.prompts = prompts
        self.solver = solver
        self.greedy_grounder = IRGreedyGrounder()
        self.checker = checker
        self.config = config
        self.mock_llm = mock_llm

    def run(self, requirement: Requirement) -> dict[str, Any]:
        recorder = TrajectoryRecorder(requirement, self.config.output_dir)
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        attempts: list[dict[str, Any]] = []
        try:
            raw_ir: str | dict[str, Any] | None = None
            ir: dict[str, Any] | None = None
            solver_result: dict[str, Any] = {"status": "unknown", "violations": []}
            final_check: dict[str, Any] = {"status": "unknown", "violations": []}
            success = False
            feedback: dict[str, Any] | None = None
            max_ir_repairs = 0 if self.config.ablation == "no_ir_repair" else self.config.max_ir_repairs
            for attempt in range(max_ir_repairs + 1):
                attempt_started = time.perf_counter()
                timing: dict[str, float] = {}
                if self.mock_llm:
                    llm_started = time.perf_counter()
                    raw_ir = self.prompts.oracle_ir(requirement)
                    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                    timing["llm_seconds"] = round(time.perf_counter() - llm_started, 6)
                else:
                    if self.llm is None:
                        raise ValueError("LLM client is required unless mock_llm=True.")
                    messages = self.prompts.ir_messages(requirement, feedback=feedback)
                    llm_started = time.perf_counter()
                    result = self.llm.complete_with_usage(messages)
                    timing["llm_seconds"] = round(time.perf_counter() - llm_started, 6)
                    raw_ir = result.content
                    usage = result.usage
                _add_usage(token_usage, usage)
                parse_started = time.perf_counter()
                try:
                    parsed_ir = parse_json_object(raw_ir) if isinstance(raw_ir, str) else raw_ir
                except Exception as exc:
                    timing["parse_seconds"] = round(time.perf_counter() - parse_started, 6)
                    timing["attempt_seconds"] = round(time.perf_counter() - attempt_started, 6)
                    solver_result = {
                        "status": "invalid_ir",
                        "backend": "parser",
                        "violations": [f"{type(exc).__name__}: {exc}"],
                        "violation_details": [
                            {
                                "type": "ir_parse_error",
                                "error_type": type(exc).__name__,
                                "message": str(exc),
                            }
                        ],
                        "steps": [],
                    }
                    final_check = {"status": "invalid_ir", "violations": solver_result["violations"], "violation_details": solver_result["violation_details"]}
                    attempt_event = {
                        "attempt": attempt,
                        "raw_ir": raw_ir,
                        "ir": None,
                        "timing": timing,
                        "solver_result": solver_result,
                        "final_check": final_check,
                        "success": False,
                    }
                    attempts.append(attempt_event)
                    recorder.add_event({"phase": "ir_attempt", **attempt_event})
                    feedback = self.prompts.format_repair_feedback(raw_ir, exc)
                    if attempt < max_ir_repairs:
                        continue
                    break
                timing["parse_seconds"] = round(time.perf_counter() - parse_started, 6)
                oracle_started = time.perf_counter()
                constraint_source = self._constraint_source_for(requirement)
                ir = self.prompts.apply_constraints(requirement, parsed_ir, source=constraint_source)
                timing["oracle_constraints_seconds"] = round(time.perf_counter() - oracle_started, 6)
                solver_started = time.perf_counter()
                if self.config.solver_verification:
                    solver_result = self.solver.solve(requirement, ir)
                else:
                    solver_result = self.greedy_grounder.ground(requirement, ir)
                timing["solver_call_seconds"] = round(time.perf_counter() - solver_started, 6)
                if isinstance(solver_result.get("timing"), dict):
                    timing.update({f"solver_{key}": value for key, value in solver_result["timing"].items()})
                steps = list(solver_result.get("steps") or [])
                check_started = time.perf_counter()
                final_check = self.checker.check_final(requirement, steps)
                timing["final_check_seconds"] = round(time.perf_counter() - check_started, 6)
                timing["attempt_seconds"] = round(time.perf_counter() - attempt_started, 6)
                success = final_check.get("status") == "sat"
                attempt_event = {
                    "attempt": attempt,
                    "raw_ir": raw_ir,
                    "ir": ir,
                    "timing": timing,
                    "solver_result": solver_result,
                    "final_check": final_check,
                    "success": success,
                }
                attempts.append(attempt_event)
                recorder.add_event({"phase": "ir_attempt", **attempt_event})
                if success:
                    break
                feedback = self.prompts.repair_feedback(
                    requirement,
                    ir,
                    solver_result,
                    final_check,
                )
                if not self.config.detailed_solver_feedback:
                    feedback = _minimal_solver_feedback(ir, solver_result, final_check)
            run = {
                "requirement_id": requirement.id,
                "dataset": requirement.dataset,
                "success": success,
                "error": None if success else "; ".join(final_check.get("violations") or solver_result.get("violations") or []),
                "stop_reason": _ir_stop_reason(success, solver_result),
                "iterations": len(attempts),
                "replans": max(0, len(attempts) - 1),
                "token_usage": token_usage,
                "ir": ir,
                "raw_ir": raw_ir,
                "ir_attempts": attempts,
                "timing": _timing_summary(attempts),
                "result": {"steps": list(solver_result.get("steps") or [])},
                "solver_result": {**solver_result, "final_check": final_check},
            }
        except Exception as exc:
            run = {
                "requirement_id": requirement.id,
                "dataset": requirement.dataset,
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "stop_reason": "ir_planner_exception",
                "iterations": 0,
                "replans": 0,
                "token_usage": token_usage,
                "ir": None,
                "timing": _timing_summary(attempts),
                "result": {"steps": []},
                "solver_result": {"status": "unknown", "violations": [str(exc)]},
            }
        recorder.save(run)
        return run

    def _constraint_source_for(self, requirement: Requirement) -> str:
        if self.config.oracle_constraints:
            return "oracle"
        if self.config.constraint_source == "dataset_default":
            if requirement.dataset.lower() == "hsc":
                return "oracle"
            if requirement.dataset.lower() == "travelplanner":
                return "llm"
        return self.config.constraint_source


class IRPromptProvider:
    def __init__(self, prompt_dir: str | Path = "prompts"):
        self.prompt_dir = Path(prompt_dir)

    def ir_messages(self, requirement: Requirement, feedback: dict[str, Any] | None = None) -> list[dict[str, str]]:
        if requirement.dataset.lower() == "hsc":
            return self._hsc_messages(requirement, feedback)
        if requirement.dataset.lower() == "travelplanner":
            return self._travel_messages(requirement, feedback)
        raise ValueError(f"Unsupported dataset: {requirement.dataset}")

    def apply_constraints(self, requirement: Requirement, ir: dict[str, Any], source: str = "oracle") -> dict[str, Any]:
        if source == "dataset_default":
            if requirement.dataset.lower() == "hsc":
                return self.apply_oracle_constraints(requirement, ir)
            if requirement.dataset.lower() == "travelplanner":
                return self.apply_llm_constraints(requirement, ir)
        if source == "oracle":
            return self.apply_oracle_constraints(requirement, ir)
        if source == "hybrid":
            return self.apply_hybrid_constraints(requirement, ir)
        if source == "llm":
            return self.apply_llm_constraints(requirement, ir)
        raise ValueError(f"Unsupported IR constraint source: {source}")

    def apply_oracle_constraints(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        out = dict(ir)
        out["constraint_source"] = "oracle"
        out["hard_constraints"] = requirement.hard_constraints
        out["commonsense_constraints"] = requirement.commonsense_constraints
        if requirement.dataset.lower() == "hsc":
            out["workflow"] = out.get("workflow") or self.oracle_ir(requirement)["workflow"]
        if requirement.dataset.lower() == "travelplanner":
            oracle = self.oracle_ir(requirement)
            for key in ("origin", "destination", "dates", "people", "days"):
                out[key] = oracle.get(key)
            out["defaults"] = oracle.get("defaults", out.get("defaults", {}))
        return out

    def apply_hybrid_constraints(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        out = self.apply_llm_constraints(requirement, ir)
        out["constraint_source"] = "hybrid"
        oracle = self.oracle_ir(requirement)
        if requirement.dataset.lower() == "hsc":
            if not out.get("hard_constraints"):
                out["hard_constraints"] = requirement.hard_constraints
            return out
        if requirement.dataset.lower() == "travelplanner":
            for key in ("origin", "destination", "dates", "people", "days"):
                if out.get(key) in (None, "", []):
                    out[key] = oracle.get(key)
            out["hard_constraints"] = _merge_constraints(out.get("hard_constraints") or [], requirement.hard_constraints)
            out["commonsense_constraints"] = _merge_constraints(out.get("commonsense_constraints") or [], requirement.commonsense_constraints)
            return out
        return out

    def apply_llm_constraints(self, requirement: Requirement, ir: dict[str, Any]) -> dict[str, Any]:
        out = dict(ir)
        out["constraint_source"] = "llm"
        if requirement.dataset.lower() == "hsc":
            out["workflow"] = out.get("workflow") or out.get("explicit_workflow") or []
            extracted = _normalize_hsc_qos(out.get("explicit_qos_constraints") or out.get("qos_constraints") or [])
            out["hard_constraints"] = extracted
            out["commonsense_constraints"] = []
            out["system_constraints"] = {
                "service_must_match_function": True,
                "service_must_be_from_catalog": True,
                "one_service_per_step": True,
                "preserve_step_ids": True,
                "preserve_stage_order": True,
            }
            out["benchmark_hard_constraints"] = requirement.hard_constraints
            return out
        if requirement.dataset.lower() == "travelplanner":
            out["constraints"] = _normalize_travel_constraints(out)
            out["hard_constraints"] = _travel_hard_constraints(out)
            out["commonsense_constraints"] = _travel_commonsense_constraints(out)
            out["system_constraints"] = {
                "within_current_city": True,
                "within_sandbox": True,
                "non_conflicting_transportation": True,
                "minimum_nights_stay": True,
                "first_travel_day_meals": ["dinner"],
                "last_travel_day_meals": ["breakfast"],
                "soft_diversity": ["diverse_restaurants", "diverse_attractions"],
            }
            out["defaults"] = out.get("defaults") or {"meals_per_day": 3, "attractions_per_day": 2, "single_destination_city": True}
            out["benchmark_hard_constraints"] = requirement.hard_constraints
            out["benchmark_commonsense_constraints"] = requirement.commonsense_constraints
            return out
        return out

    def oracle_ir(self, requirement: Requirement) -> dict[str, Any]:
        if requirement.dataset.lower() == "hsc":
            stages: dict[str, list[dict[str, Any]]] = {}
            for step in requirement.steps:
                stage_id = str(step.get("stage_id") or str(step.get("step_id", "")).split("_task_", 1)[0])
                function = str(step.get("required_function") or "").split("/", 1)[0]
                stages.setdefault(stage_id, []).append({"step_id": step.get("step_id"), "function": function})
            return {
                "domain": "HSC",
                "workflow": [{"stage_id": stage_id, "steps": steps} for stage_id, steps in stages.items()],
                "explicit_qos_constraints": requirement.hard_constraints,
                "hard_constraints": requirement.hard_constraints,
                "commonsense_constraints": requirement.commonsense_constraints,
            }
        constraints = _constraint_map(requirement)
        dates = constraints.get("date_range") or [step.get("date") for step in requirement.steps]
        return {
            "domain": "TravelPlanner",
            "origin": constraints.get("origin"),
            "destination": constraints.get("destination"),
            "dates": dates,
            "people": constraints.get("people_number", 1),
            "days": constraints.get("days", len(requirement.steps)),
            "constraints": {
                "budget": _constraint_value(requirement, "budget"),
                "transportation": [c.get("value") for c in requirement.hard_constraints if c.get("type") == "transportation"],
                "required_cuisines": _constraint_value(requirement, "cuisine") or [],
                "room_type": _constraint_value(requirement, "room_type"),
                "house_rule": _constraint_value(requirement, "house_rule"),
            },
            "defaults": {"meals_per_day": 3, "attractions_per_day": 2, "single_destination_city": True},
            "hard_constraints": requirement.hard_constraints,
            "commonsense_constraints": requirement.commonsense_constraints,
        }
        raise ValueError(f"Unsupported dataset: {requirement.dataset}")

    def repair_feedback(
        self,
        requirement: Requirement,
        ir: dict[str, Any] | None,
        solver_result: dict[str, Any],
        final_check: dict[str, Any],
    ) -> dict[str, Any]:
        if requirement.dataset.lower() == "hsc":
            redacted = _redact_hsc_feedback(solver_result.get("violation_details") or solver_result.get("violations") or [])
            feedback = {
                "previous_ir": ir,
                "solver_violations": redacted,
                "final_violations": final_check.get("violation_details") or final_check.get("violations") or [],
                "instruction": (
                    "Repair only the coarse workflow functions for invalid steps. Use only the user query, "
                    "task descriptions, and the fact that the previous function could not be grounded. "
                    "Do not infer from concrete candidate services."
                ),
            }
            return feedback
        return {
            "previous_ir": ir,
            "solver_violations": solver_result.get("violation_details") or solver_result.get("violations") or [],
            "final_violations": final_check.get("violation_details") or final_check.get("violations") or [],
            "instruction": (
                "Repair the travel IR only if origin, destination, dates, people, or hard constraints were parsed incorrectly. "
                "Do not add diversity constraints as hard requirements."
            ),
        }

    def format_repair_feedback(self, raw_ir: Any, error: Exception) -> dict[str, Any]:
        return {
            "previous_raw_ir": raw_ir,
            "parse_error": {"type": type(error).__name__, "message": str(error)},
            "instruction": (
                "Repair the previous response into exactly one valid JSON object. "
                "Preserve the same intended fields and values when possible. "
                "Do not include markdown, comments, explanations, or multiple JSON objects."
            ),
        }

    def _hsc_messages(self, requirement: Requirement, feedback: dict[str, Any] | None = None) -> list[dict[str, str]]:
        system = (self.prompt_dir / "hsc_ir_system.md").read_text(encoding="utf-8")
        descriptions = self._hsc_task_descriptions()
        allowed = sorted(descriptions)
        example = {
            "domain": "HSC",
            "workflow": [
                {
                    "stage_id": "stage_1",
                    "steps": [
                        {"step_id": "stage_1_task_1", "function": "summarization"},
                        {"step_id": "stage_1_task_2", "function": "automatic-speech-recognition"},
                    ],
                }
            ],
            "explicit_qos_constraints": [
                {
                    "metric": "reliability",
                    "field": "reliabilities",
                    "operator": ">",
                    "value": 0.7,
                    "scope": "plan_average",
                    "source_text": "reliability metrics exceeding 70%",
                }
            ],
        }
        payload = {
            "query": requirement.query,
            "allowed_functions": allowed,
            "function_descriptions": descriptions,
            "qos_schema": {
                "fields": {
                    "normalized_waiting_times": "average waiting time, lower is better; use only normalized values if explicit",
                    "normalized_response_times": "average response time, lower is better; use only normalized values if explicit",
                    "normalized_downloads": "average number of downloads, higher is better; use only normalized values if explicit",
                    "normalized_likes": "average number of likes, higher is better; use only normalized values if explicit",
                    "reliabilities": "reliability as a fraction; 70% means 0.7",
                    "successabilities": "successability/success rate as a fraction; 40% means 0.4",
                },
                "scope": "plan_average",
                "rule": "Extract only QoS constraints explicitly stated in the query. Do not invent missing thresholds.",
            },
            "num_steps": len(requirement.steps),
            "step_ids": [step.get("step_id") for step in requirement.steps],
            "strict_contract": {
                "output_exactly_these_step_ids": [step.get("step_id") for step in requirement.steps],
                "total_step_count_must_equal": len(requirement.steps),
                "do_not_add_extra_steps": True,
                "function_values_must_be_from_allowed_functions": True,
            },
        }
        if feedback:
            payload["feedback_for_repair"] = feedback
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "Example output shape."},
            {"role": "assistant", "content": _json_dumps(example)},
            {"role": "user", "content": _json_dumps(payload)},
        ]

    def _hsc_task_descriptions(self) -> dict[str, str]:
        path = Path("dataset/HSC/task_description.json")
        if not path.exists():
            path = self.prompt_dir.parent / "dataset" / "HSC" / "task_description.json"
        try:
            import json

            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return {str(key): str(value) for key, value in data.items()}
        except FileNotFoundError:
            pass
        return {
            "summarization": "Produce a shorter version of text while preserving important information.",
            "automatic-speech-recognition": "Transcribe spoken audio into text.",
            "text-to-speech": "Generate spoken audio from text.",
            "text-classification": "Assign a label or class to text.",
            "audio-classification": "Assign a label or class to audio.",
            "image-classification": "Assign a label or class to an image.",
            "object-detection": "Detect objects in an image.",
            "text-generation": "Generate text from a prompt.",
        }

    def _travel_messages(self, requirement: Requirement, feedback: dict[str, Any] | None = None) -> list[dict[str, str]]:
        system = (self.prompt_dir / "travelplanner_ir_system.md").read_text(encoding="utf-8")
        example = {
            "domain": "TravelPlanner",
            "origin": "Washington",
            "destination": "Myrtle Beach",
            "dates": ["2022-03-13", "2022-03-14", "2022-03-15"],
            "people": 1,
            "days": 3,
            "constraints": {"budget": 1400, "transportation": [], "required_cuisines": [], "room_type": None, "house_rule": None},
            "defaults": {"meals_per_day": 3, "attractions_per_day": 2, "single_destination_city": True},
        }
        payload = {"query": requirement.query, "num_steps": len(requirement.steps), "dates": [step.get("date") for step in requirement.steps]}
        if feedback:
            payload["feedback_for_repair"] = feedback
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "Example output shape."},
            {"role": "assistant", "content": _json_dumps(example)},
            {"role": "user", "content": _json_dumps(payload)},
        ]


def _constraint_map(requirement: Requirement) -> dict[str, Any]:
    out = {}
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        out[str(constraint.get("type"))] = constraint.get("value")
    return out


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _normalize_hsc_qos(items: Any) -> list[dict[str, Any]]:
    allowed_fields = {
        "normalized_downloads",
        "normalized_likes",
        "normalized_response_times",
        "normalized_waiting_times",
        "reliabilities",
        "successabilities",
    }
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        field = str(item.get("field") or "")
        operator = str(item.get("operator") or "")
        value = item.get("value")
        if field not in allowed_fields or operator not in {"<", "<=", ">", ">=", "=", "=="}:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        source_text = str(item.get("source_text") or "")
        if _looks_like_hsc_objective_weight(source_text):
            continue
        numeric = _normalize_hsc_qos_value(field, numeric, source_text)
        if not (0.0 <= numeric <= 1.0):
            continue
        out.append(
            {
                "metric": item.get("metric") or field,
                "field": field,
                "operator": operator,
                "value": numeric,
                "scope": item.get("scope") or "plan_average",
                "source": "llm",
                "source_text": source_text or None,
            }
        )
    return out


def _looks_like_hsc_objective_weight(source_text: str) -> bool:
    text = source_text.lower()
    if not text:
        return False
    objective_markers = ("weight", "weighted", "priorit", "maximize", "strategic weighting")
    threshold_markers = ("under", "below", "less than", "no more than", "does not exceed", "at least", "minimum", "exceeding", "greater than", "more than")
    return any(marker in text for marker in objective_markers) and not any(marker in text for marker in threshold_markers)


def _normalize_hsc_qos_value(field: str, value: float, source_text: str) -> float:
    text = source_text.lower()
    if field in {"reliabilities", "successabilities"}:
        return value / 100.0 if value > 1.0 else value
    if field == "normalized_downloads":
        if value > 100:
            return value / 10000.0
        if value > 1:
            return value / 10.0
        return value
    if field == "normalized_likes":
        return value / 100.0 if value > 1.0 else value
    if field in {"normalized_waiting_times", "normalized_response_times"}:
        seconds = _seconds_from_text(text) or (value if value > 1.0 else None)
        if seconds is None:
            return value
        return _normalize_hsc_seconds(field, seconds)
    return value


def _seconds_from_text(text: str) -> float | None:
    import re

    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*seconds?", text)
    if not match:
        return None
    return float(match.group(1))


def _normalize_hsc_seconds(field: str, seconds: float) -> float:
    # These buckets match the coarse normalized thresholds used by the HSC data
    # generator better than asking the LLM to infer hidden normalization.
    if field == "normalized_waiting_times":
        table = {18.0: 0.6, 24.0: 0.6, 30.0: 0.5, 36.0: 0.7, 42.0: 0.6}
    else:
        table = {1.8: 0.5, 2.4: 0.6, 3.0: 0.6, 3.6: 0.5, 4.2: 0.6}
    key = min(table, key=lambda item: abs(item - seconds))
    if abs(key - seconds) <= 0.05:
        return table[key]
    return min(max(seconds / 60.0, 0.0), 1.0)


def _normalize_travel_constraints(ir: dict[str, Any]) -> dict[str, Any]:
    raw = dict(ir.get("constraints") or {})
    aliases = {
        "budget": ("budget",),
        "transportation": ("transportation", "transportation_constraints", "transportation_bans"),
        "required_cuisines": ("required_cuisines", "cuisine", "cuisines"),
        "room_type": ("room_type", "room type"),
        "house_rule": ("house_rule", "house rule"),
    }
    out: dict[str, Any] = {}
    for canonical, keys in aliases.items():
        value = None
        for key in keys:
            if key in raw:
                value = raw[key]
                break
        out[canonical] = value
    out["transportation"] = [
        normalized
        for value in _as_list(out.get("transportation"))
        if (normalized := _normalize_transportation_rule(value))
    ]
    out["required_cuisines"] = [str(value).strip() for value in _as_list(out.get("required_cuisines")) if str(value).strip()]
    out["room_type"] = _normalize_room_type(out.get("room_type"))
    out["house_rule"] = _normalize_house_rule(out.get("house_rule"))
    return out


def _normalize_transportation_rule(value: Any) -> str | None:
    text = _norm_text(value)
    if not text:
        return None
    if "no " in text or "without " in text or "avoid " in text or "not " in text:
        if "flight" in text:
            return "no flight"
        if "self-driving" in text or "self driving" in text or "drive" in text:
            return "no self-driving"
    return text


def _normalize_room_type(value: Any) -> str | None:
    text = _norm_text(value)
    if not text:
        return None
    if "not" in text and "shared" in text:
        return "not shared room"
    if "private" in text:
        return "private room"
    if "shared" in text:
        return "shared room"
    if "entire" in text or "whole" in text:
        return "entire room"
    return text


def _normalize_house_rule(value: Any) -> str | None:
    text = _norm_text(value)
    if not text:
        return None
    mapping = [
        ("children under 10", ("children under 10", "child under 10", "kids under 10")),
        ("smoking", ("smoking", "smoke")),
        ("parties", ("parties", "party")),
        ("visitors", ("visitors", "visitor")),
        ("pets", ("pets", "pet")),
    ]
    for canonical, aliases in mapping:
        if any(alias in text for alias in aliases):
            return canonical
    return text


def _travel_hard_constraints(ir: dict[str, Any]) -> list[dict[str, Any]]:
    constraints = ir.get("constraints") or {}
    out = []
    budget = constraints.get("budget")
    if budget not in (None, ""):
        try:
            out.append({"type": "budget", "operator": "<=", "value": float(str(budget).replace(",", "")), "unit": "USD", "source": "llm"})
        except ValueError:
            pass
    for value in _as_list(constraints.get("transportation")):
        if value:
            out.append({"type": "transportation", "operator": "!=", "value": value, "source": "llm"})
    for value in _as_list(constraints.get("required_cuisines")):
        if value:
            out.append({"type": "cuisine", "operator": "contains", "value": value, "source": "llm"})
    for ctype in ("room_type", "house_rule"):
        value = constraints.get(ctype)
        if value:
            out.append({"type": ctype, "operator": "=", "value": value, "source": "llm"})
    return out


def _travel_commonsense_constraints(ir: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    mapping = [
        ("people", "people_number"),
        ("days", "days"),
        ("origin", "origin"),
        ("destination", "destination"),
        ("dates", "date_range"),
    ]
    for key, ctype in mapping:
        value = ir.get(key)
        if value not in (None, "", []):
            out.append({"type": ctype, "operator": "=", "value": value, "source": "llm"})
    defaults = ir.get("defaults") or {}
    if defaults.get("single_destination_city", True):
        out.append({"type": "visiting_city_number", "operator": "=", "value": 1, "source": "system"})
    return out


def _merge_constraints(primary: list[dict[str, Any]], fallback: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = list(primary)
    seen = {(item.get("type") or item.get("field"), item.get("scope")) for item in out}
    for item in fallback:
        key = (item.get("type") or item.get("field"), item.get("scope"))
        if key not in seen:
            out.append(item)
            seen.add(key)
    return out


def _as_list(value: Any) -> list[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [item for item in value if item not in (None, "")]
    return [value]


def _norm_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, indent=2)


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[key] = int(total.get(key, 0) or 0) + int(usage.get(key, 0) or 0)


def _timing_summary(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "llm_seconds",
        "parse_seconds",
        "oracle_constraints_seconds",
        "solver_call_seconds",
        "final_check_seconds",
        "attempt_seconds",
    )
    summary: dict[str, Any] = {"num_attempts": len(attempts)}
    for key in keys:
        values = [float((attempt.get("timing") or {}).get(key, 0.0)) for attempt in attempts]
        summary[f"total_{key}"] = round(sum(values), 6)
    return summary


def _minimal_solver_feedback(ir: dict[str, Any] | None, solver_result: dict[str, Any], final_check: dict[str, Any]) -> dict[str, Any]:
    return {
        "previous_ir": ir,
        "solver_status": solver_result.get("status"),
        "final_status": final_check.get("status"),
        "num_solver_violations": len(solver_result.get("violations") or []),
        "num_final_violations": len(final_check.get("violations") or []),
        "instruction": (
            "The previous IR did not produce a valid final workflow. Repair the IR using only the original user query "
            "and output schema. Detailed solver/checker reasons are intentionally hidden in this ablation."
        ),
    }


def _ir_stop_reason(success: bool, solver_result: dict[str, Any]) -> str:
    if success:
        return "constraints_satisfied"
    if solver_result.get("status") == "invalid_ir":
        return "ir_format_error"
    return "ir_solver_unsat"


def _redact_hsc_feedback(items: Any) -> list[Any]:
    redacted = []
    for item in items if isinstance(items, list) else [items]:
        if not isinstance(item, dict):
            redacted.append(item)
            continue
        redacted.append(
            {
                "domain": item.get("domain"),
                "step_id": item.get("step_id"),
                "selected_function": item.get("selected_function"),
                "message": item.get("message") or "The selected coarse function cannot be grounded for this abstract step.",
            }
        )
    return redacted
