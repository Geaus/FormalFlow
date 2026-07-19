from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from asc.schemas import Requirement
from asc.smt import ConstraintChecker


HSC_OBJECTIVE_METRICS = {
    "average number of downloads": "normalized_downloads",
    "average number of likes": "normalized_likes",
    "average response time": "normalized_response_times",
    "average waiting time": "normalized_waiting_times",
    "reliability": "reliabilities",
    "successability": "successabilities",
}

HSC_QOS_FIELD_NAMES = {
    "normalized_downloads": "downloads",
    "normalized_likes": "likes",
    "normalized_response_times": "response_time",
    "normalized_waiting_times": "waiting_time",
    "reliabilities": "reliability",
    "successabilities": "successability",
}

HSC_MINIMIZE_QOS_FIELDS = {
    "normalized_response_times",
    "normalized_waiting_times",
}


def evaluate_runs(
    requirements: list[Requirement],
    runs: list[dict[str, Any]],
    method: str = "unknown",
) -> list[dict[str, Any]]:
    by_id = {requirement.id: requirement for requirement in requirements}
    grouped: dict[str, list[tuple[Requirement | None, dict[str, Any]]]] = defaultdict(list)
    for run in runs:
        dataset = str(run.get("dataset") or "unknown")
        grouped[dataset].append((by_id.get(str(run.get("requirement_id"))), run))
    return [_evaluate_dataset(dataset, items, method) for dataset, items in sorted(grouped.items())]


def _evaluate_dataset(
    dataset: str,
    items: list[tuple[Requirement | None, dict[str, Any]]],
    method: str,
) -> dict[str, Any]:
    delivered = []
    valid = []
    final_success = []
    iterations = []
    tokens = []
    hard_counter = _ConstraintCounter()
    commonsense_counter = _ConstraintCounter()
    hsc_semantic = _NumericMetric()
    hsc_qos = _HSCQOSMetric()

    for requirement, run in items:
        steps = _steps(run)
        is_delivered = bool(steps)
        delivered.append(is_delivered)
        iterations.append(float(run.get("iterations") or 0))
        tokens.append(float((run.get("token_usage") or {}).get("total_tokens") or 0))

        if requirement is None or not is_delivered:
            valid.append(False)
            final_success.append(False)
            continue

        is_valid = _is_valid(requirement, steps)
        valid.append(is_valid)

        hard_result = _evaluate_constraints(requirement, steps, "hard")
        hard_counter.add_result(hard_result)

        commonsense_result = None
        dataset_name = requirement.dataset.lower()
        if dataset_name == "hsc":
            hsc_semantic.add(_hsc_workflow_semantic_similarity(requirement, steps))
            hsc_qos.add(_hsc_qos_metrics(requirement, steps))
        if dataset_name == "travelplanner":
            commonsense_result = _evaluate_travel_commonsense(requirement, steps)
            commonsense_counter.add_result(commonsense_result)

        final_success.append(
            bool(
                is_delivered
                and is_valid
                and hard_result["all_passed"]
                and (commonsense_result is None or commonsense_result["all_passed"])
            )
        )

    commonsense = None
    if dataset.lower() == "travelplanner":
        commonsense = commonsense_counter.summary()
    hsc_metrics = None
    if dataset.lower() == "hsc":
        hsc_metrics = {
            "workflow_semantic_similarity": hsc_semantic.summary(),
            "qos_objective": hsc_qos.objective_summary(),
            "qos_values": hsc_qos.field_summary(),
        }

    return {
        "dataset": dataset,
        "method": method,
        "num_samples": len(items),
        "delivery_rate": _rate(delivered),
        "validity_rate": _rate(valid),
        "hard_constraints": hard_counter.summary(),
        "commonsense_constraints": commonsense,
        "hsc_metrics": hsc_metrics,
        "final_success_rate": _rate(final_success),
        "avg_iterations": _avg(iterations),
        "avg_tokens": _avg(tokens),
    }


def _steps(run: dict[str, Any]) -> list[dict[str, Any]]:
    steps = ((run.get("result") or {}).get("steps") or [])
    return steps if isinstance(steps, list) else []


def _is_valid(requirement: Requirement, steps: list[dict[str, Any]]) -> bool:
    if len(steps) != len(requirement.steps):
        return False
    required = list((requirement.output_schema or {}).get("step_required_fields") or [])
    for step in steps:
        if not isinstance(step, dict):
            return False
        for field in required:
            if field not in step:
                return False
    structural_requirement = replace(requirement, hard_constraints=[], commonsense_constraints=[])
    return ConstraintChecker().check_final(structural_requirement, steps).get("status") == "sat"


def _evaluate_constraints(requirement: Requirement, steps: list[dict[str, Any]], family: str) -> dict[str, Any]:
    constraints = requirement.hard_constraints if family == "hard" else requirement.commonsense_constraints
    items = []
    for constraint in constraints:
        if family == "hard":
            scoped = replace(
                requirement,
                hard_constraints=[constraint],
                commonsense_constraints=_support_constraints(requirement, constraint),
            )
        else:
            scoped = replace(requirement, hard_constraints=[], commonsense_constraints=[constraint])
        passed = ConstraintChecker().check_final(scoped, steps).get("status") == "sat"
        items.append({"type": _constraint_type(requirement, constraint), "passed": passed})
    return {"items": items, "all_passed": all(item["passed"] for item in items)}


def _support_constraints(requirement: Requirement, constraint: dict[str, Any]) -> list[dict[str, Any]]:
    if requirement.dataset.lower() != "travelplanner":
        return []
    if constraint.get("type") != "budget":
        return []
    return [item for item in requirement.commonsense_constraints if item.get("type") == "people_number"]


def _constraint_type(requirement: Requirement, constraint: dict[str, Any]) -> str:
    if requirement.dataset.lower() == "hsc":
        field = str(constraint.get("field") or constraint.get("metric") or "unknown")
        return {
            "normalized_downloads": "downloads",
            "normalized_likes": "likes",
            "normalized_response_times": "response_time",
            "normalized_waiting_times": "waiting_time",
            "reliabilities": "reliability",
            "successabilities": "successability",
        }.get(field, field)
    return str(constraint.get("type") or "unknown")


def _evaluate_travel_commonsense(requirement: Requirement, steps: list[dict[str, Any]]) -> dict[str, Any]:
    checks = {
        "complete_information": _travel_complete_information(requirement, steps),
        "within_sandbox": _travel_within_sandbox(requirement, steps),
        "within_current_city": _travel_within_current_city(requirement, steps),
        "reasonable_city_route": _travel_reasonable_city_route(requirement, steps),
        "diverse_restaurants": _travel_no_duplicate_fields(steps, ["breakfast", "lunch", "dinner"]),
        "diverse_attractions": _travel_no_duplicate_attractions(steps),
        "non_conflicting_transportation": _travel_non_conflicting_transportation(requirement, steps),
        "minimum_nights_stay": _travel_minimum_nights_stay(steps),
    }
    items = [{"type": key, "passed": value} for key, value in checks.items()]
    return {"items": items, "all_passed": all(checks.values())}


def _travel_complete_information(requirement: Requirement, steps: list[dict[str, Any]]) -> bool:
    if len(steps) != len(requirement.steps):
        return False
    required = ["step_id", "current_city", "transportation", "breakfast", "lunch", "dinner", "attractions", "accommodation"]
    return all(isinstance(step, dict) and all(field in step for field in required) for step in steps)


def _travel_within_sandbox(requirement: Requirement, steps: list[dict[str, Any]]) -> bool:
    return _is_valid(requirement, steps)


def _travel_within_current_city(requirement: Requirement, steps: list[dict[str, Any]]) -> bool:
    index = _resource_index(requirement)
    for step in steps:
        city = _current_city(step.get("current_city"))
        if not city:
            continue
        for field in ("breakfast", "lunch", "dinner", "accommodation"):
            ref_city = _resource_city(index, step.get(field))
            if ref_city and _norm(ref_city) != _norm(city):
                return False
        for ref in step.get("attractions") or []:
            ref_city = _resource_city(index, ref)
            if ref_city and _norm(ref_city) != _norm(city):
                return False
    return True


def _travel_reasonable_city_route(requirement: Requirement, steps: list[dict[str, Any]]) -> bool:
    origin = _constraint_value(requirement, "origin")
    if not origin or not steps:
        return True
    first = str(steps[0].get("current_city") or "")
    last = str(steps[-1].get("current_city") or "")
    if "from " in first.lower() and _norm(origin) not in _norm(first):
        return False
    if "from " in last.lower() and _norm(origin) not in _norm(last):
        return False
    return True


def _travel_no_duplicate_fields(steps: list[dict[str, Any]], fields: list[str]) -> bool:
    seen = set()
    for step in steps:
        for field in fields:
            rid = _resource_id(step.get(field))
            if rid is None:
                continue
            if rid in seen:
                return False
            seen.add(rid)
    return True


def _travel_no_duplicate_attractions(steps: list[dict[str, Any]]) -> bool:
    seen = set()
    for step in steps:
        for ref in step.get("attractions") or []:
            rid = _resource_id(ref)
            if rid is None:
                continue
            if rid in seen:
                return False
            seen.add(rid)
    return True


def _travel_non_conflicting_transportation(requirement: Requirement, steps: list[dict[str, Any]]) -> bool:
    index = _resource_index(requirement)
    for step in steps:
        ref = step.get("transportation")
        if ref in (None, "", "-"):
            continue
        entry = index.get(_resource_id(ref))
        if not entry or entry.get("candidate_type") != "transportation":
            return False
    return True


def _travel_minimum_nights_stay(steps: list[dict[str, Any]]) -> bool:
    if len(steps) <= 1:
        return True
    stayed = sum(1 for step in steps[:-1] if step.get("accommodation") not in (None, "", "-"))
    return stayed >= len(steps) - 1


class _ConstraintCounter:
    def __init__(self) -> None:
        self.total = 0
        self.passed = 0
        self.sample_total = 0
        self.sample_passed = 0
        self.by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    def add_result(self, result: dict[str, Any]) -> None:
        items = list(result.get("items") or [])
        if not items:
            return
        self.sample_total += 1
        self.sample_passed += int(bool(result.get("all_passed")))
        for item in items:
            ctype = str(item.get("type") or "unknown")
            passed = bool(item.get("passed"))
            self.total += 1
            self.passed += int(passed)
            self.by_type[ctype][1] += 1
            self.by_type[ctype][0] += int(passed)

    def summary(self) -> dict[str, Any]:
        return {
            "overall_pass_rate": self.passed / self.total if self.total else None,
            "all_pass_rate": self.sample_passed / self.sample_total if self.sample_total else None,
            "by_type": {
                key: passed / total if total else None
                for key, (passed, total) in sorted(self.by_type.items())
            },
        }


class _NumericMetric:
    def __init__(self) -> None:
        self.values: list[float] = []

    def add(self, value: float | None) -> None:
        if value is None:
            return
        self.values.append(float(value))

    def summary(self) -> dict[str, Any]:
        return {
            "average": _avg(self.values),
            "min": min(self.values) if self.values else None,
            "max": max(self.values) if self.values else None,
            "count": len(self.values),
        }


class _HSCQOSMetric:
    def __init__(self) -> None:
        self.objective = _NumericMetric()
        self.fields: dict[str, _NumericMetric] = {
            name: _NumericMetric() for name in HSC_QOS_FIELD_NAMES.values()
        }

    def add(self, value: dict[str, Any] | None) -> None:
        if value is None:
            return
        self.objective.add(value.get("objective"))
        for field, average in (value.get("field_averages") or {}).items():
            name = HSC_QOS_FIELD_NAMES.get(field)
            if name is not None:
                self.fields[name].add(average)

    def objective_summary(self) -> dict[str, Any]:
        return self.objective.summary()

    def field_summary(self) -> dict[str, Any]:
        return {name: metric.summary() for name, metric in sorted(self.fields.items())}


def _hsc_workflow_semantic_similarity(requirement: Requirement, steps: list[dict[str, Any]]) -> float | None:
    predicted = _hsc_workflow_description(_hsc_functions_by_step(steps), requirement.steps)
    reference = _hsc_workflow_description(
        {spec.get("step_id"): spec.get("required_function") for spec in requirement.steps},
        requirement.steps,
    )
    if not predicted or not reference:
        return None
    embedder = _embedding_model()
    if embedder is None:
        return None
    vectors = embedder.encode([predicted, reference], normalize_embeddings=True)
    return float(sum(float(a) * float(b) for a, b in zip(vectors[0], vectors[1])))


def _hsc_workflow_description(functions_by_step: dict[Any, Any], specs: list[dict[str, Any]]) -> str:
    descriptions = _hsc_task_descriptions()
    parts = []
    for spec in specs:
        coarse = _coarse_function(functions_by_step.get(spec.get("step_id")))
        if not coarse:
            continue
        parts.append(descriptions.get(coarse, coarse.replace("-", " ")))
    return " ".join(parts)


def _hsc_functions_by_step(steps: list[dict[str, Any]]) -> dict[Any, Any]:
    return {step.get("step_id"): step.get("function") for step in steps if isinstance(step, dict)}


def _hsc_qos_metrics(requirement: Requirement, steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    obj_func = _hsc_obj_func(requirement)
    if not obj_func:
        return None
    selected = _hsc_selected_candidates(requirement, steps)
    if len(selected) != len(steps):
        return None
    field_averages = _hsc_qos_field_averages(selected)
    score = 0.0
    total_weight = 0.0
    weighted_terms = {}
    for metric, weight in obj_func.items():
        weight = float(weight or 0.0)
        if weight == 0:
            continue
        field = HSC_OBJECTIVE_METRICS.get(metric)
        if field is None:
            continue
        average_value = field_averages.get(field)
        if average_value is None:
            continue
        objective_value = _hsc_qos_objective_value(field, average_value)
        term = weight * objective_value
        weighted_terms[metric] = term
        score += term
        total_weight += weight
    if not total_weight:
        return None
    return {
        "objective": score,
        "field_averages": field_averages,
        "weighted_terms": weighted_terms,
        "num_services": len(selected),
    }


def _hsc_qos_objective_value(field: str, average_value: float) -> float:
    if field in HSC_MINIMIZE_QOS_FIELDS:
        return 1.0 - average_value
    return average_value


def _hsc_qos_field_averages(selected: list[dict[str, Any]]) -> dict[str, float]:
    field_averages = {}
    for field in HSC_QOS_FIELD_NAMES:
        values = [float(candidate.get("attributes", {}).get(field, 0.0) or 0.0) for candidate in selected]
        if values:
            field_averages[field] = sum(values) / len(values)
    return field_averages


def _hsc_selected_candidates(requirement: Requirement, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates_by_id: dict[str, dict[str, Any]] = {}
    for candidate_set in requirement.candidate_sets.values():
        for candidate in candidate_set.get("candidates", []):
            candidates_by_id[str(candidate.get("resource_id"))] = candidate
    catalog_by_id = _hsc_service_catalog_by_id()
    selected = []
    for step in steps:
        resource_id = str(step.get("selected_resource_id"))
        candidate = candidates_by_id.get(resource_id) or catalog_by_id.get(resource_id)
        if candidate is not None:
            selected.append(candidate)
    return selected


def _hsc_obj_func(requirement: Requirement) -> dict[str, Any]:
    direct = getattr(requirement, "obj_func", None)
    if isinstance(direct, dict):
        return direct
    task_obj = requirement.task_structure.get("obj_func")
    if isinstance(task_obj, dict):
        return task_obj
    source = _hsc_source_workflows()
    index = _hsc_source_index(requirement.id)
    if source is None or index is None or index >= len(source):
        return {}
    obj_func = source[index].get("obj_func") if isinstance(source[index], dict) else None
    return obj_func if isinstance(obj_func, dict) else {}


def _hsc_source_index(requirement_id: str) -> int | None:
    if not requirement_id.startswith("hsc_"):
        return None
    try:
        return int(requirement_id.rsplit("_", 1)[-1])
    except ValueError:
        return None


def _coarse_function(value: Any) -> str:
    if value in (None, ""):
        return ""
    return str(value).split("/", 1)[0].strip()


@lru_cache(maxsize=1)
def _hsc_task_descriptions() -> dict[str, str]:
    path = Path("dataset/HSC/task_description.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {str(key): str(value) for key, value in raw.items()}


@lru_cache(maxsize=1)
def _hsc_source_workflows() -> list[dict[str, Any]] | None:
    path = Path("dataset/HSC/source/workflow.json")
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return raw if isinstance(raw, list) else None


@lru_cache(maxsize=1)
def _hsc_service_catalog_by_id() -> dict[str, dict[str, Any]]:
    path = Path("dataset/HSC/service_catalog.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    services = raw.get("services_by_function", raw) if isinstance(raw, dict) else {}
    index = {}
    for items in services.values():
        if not isinstance(items, list):
            continue
        for candidate in items:
            index[str(candidate.get("resource_id"))] = candidate
    return index


@lru_cache(maxsize=1)
def _embedding_model() -> Any:
    model_path = Path("models/bge-small-en-v1.5")
    if not model_path.exists():
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError:
        return None
    return SentenceTransformer(str(model_path))


def _resource_index(requirement: Requirement) -> dict[Any, dict[str, Any]]:
    index = {}
    for candidate_set in requirement.candidate_sets.values():
        for candidate in candidate_set.get("candidates", []):
            entry = {
                "candidate": candidate,
                "candidate_type": candidate_set.get("candidate_type"),
                "city": candidate_set.get("city"),
            }
            index[candidate.get("resource_id")] = entry
            index[str(candidate.get("resource_id"))] = entry
    return index


def _resource_city(index: dict[Any, dict[str, Any]], ref: Any) -> str | None:
    entry = index.get(_resource_id(ref))
    return None if entry is None else entry.get("city")


def _resource_id(ref: Any) -> Any:
    if ref in (None, "", "-"):
        return None
    if isinstance(ref, dict):
        return ref.get("resource_id")
    return ref


def _current_city(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    if " to " in text:
        return text.rsplit(" to ", 1)[-1]
    return text


def _constraint_value(requirement: Requirement, ctype: str) -> Any:
    for constraint in list(requirement.hard_constraints) + list(requirement.commonsense_constraints):
        if constraint.get("type") == ctype:
            return constraint.get("value")
    return None


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def _rate(values: list[bool]) -> float | None:
    return sum(1 for value in values if value) / len(values) if values else None


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
