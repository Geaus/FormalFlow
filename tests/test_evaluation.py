from asc.evaluation import evaluate_runs
from asc.planner.mock import heuristic_step
from asc.schemas import Requirement
from asc.schemas import load_requirements
import pytest


def test_unified_evaluation_on_synthetic_runs():
    hsc = load_requirements("dataset/HSC/requirements.json")[8]
    travel = load_requirements("dataset/TravelPlanner/requirements.json")[0]
    requirements = [hsc, travel]
    runs = [_synthetic_run(hsc), _synthetic_run(travel)]

    result = {item["dataset"]: item for item in evaluate_runs(requirements, runs, method="test")}

    assert result["HSC"]["delivery_rate"] == 1.0
    assert result["HSC"]["commonsense_constraints"] is None
    assert result["HSC"]["hard_constraints"]["overall_pass_rate"] is not None
    assert result["HSC"]["hsc_metrics"]["workflow_semantic_similarity"]["count"] == 1
    assert result["HSC"]["hsc_metrics"]["qos_objective"]["count"] == 1
    assert result["TravelPlanner"]["delivery_rate"] == 1.0
    assert result["TravelPlanner"]["hsc_metrics"] is None
    assert result["TravelPlanner"]["commonsense_constraints"]["overall_pass_rate"] is not None


def test_hsc_qos_objective_minimizes_latency_fields():
    requirement = Requirement(
        id="hsc_qos_direction",
        dataset="HSC",
        split="test",
        domain="service_composition",
        query="Compose one service.",
        hard_constraints=[],
        commonsense_constraints=[],
        candidate_sets={
            "stage_1_task_1": {
                "candidate_type": "model_service",
                "required_function": "text-generation",
                "candidates": [
                    {
                        "resource_id": 1,
                        "name": "svc",
                        "function": "text-generation",
                        "attributes": {
                            "normalized_downloads": 0.2,
                            "normalized_likes": 0.3,
                            "normalized_response_times": 0.8,
                            "normalized_waiting_times": 0.6,
                            "reliabilities": 0.7,
                            "successabilities": 0.9,
                        },
                    }
                ],
            }
        },
        task_structure={
            "steps": [
                {
                    "step_id": "stage_1_task_1",
                    "stage_id": "stage_1",
                    "candidate_set_id": "stage_1_task_1",
                    "required_function": "text-generation",
                }
            ],
            "obj_func": {
                "average response time": 0.25,
                "average waiting time": 0.75,
            },
        },
        output_schema={},
    )
    run = {
        "requirement_id": requirement.id,
        "dataset": "HSC",
        "iterations": 1,
        "token_usage": {"total_tokens": 0},
        "result": {
            "steps": [
                {
                    "step_id": "stage_1_task_1",
                    "selected_resource_id": 1,
                    "selected_resource_name": "svc",
                    "function": "text-generation",
                }
            ]
        },
    }

    result = evaluate_runs([requirement], [run], method="qos_direction")[0]

    # 0.25 * (1 - 0.8) + 0.75 * (1 - 0.6)
    assert result["hsc_metrics"]["qos_objective"]["average"] == pytest.approx(0.35)


def _synthetic_run(requirement):
    steps = []
    for spec in requirement.steps:
        steps.append(heuristic_step(requirement, spec, steps))
    return {
        "requirement_id": requirement.id,
        "dataset": requirement.dataset,
        "iterations": len(steps),
        "token_usage": {"total_tokens": 0},
        "result": {"steps": steps},
    }
