import json

from asc.planner.mock import heuristic_step
from asc.planner.grounding import normalize_step
from asc.planner.ir import IRPromptProvider
from asc.schemas import Requirement
from asc.schemas import load_requirements
from asc.smt import ConstraintChecker, IRSolver


def test_hsc_unsat_partial_reports_feedback():
    req = _load_hsc("hsc_000006")
    result = ConstraintChecker().check_partial(req, [])
    assert result["status"] == "unsat"
    assert "normalized_likes" in result["violations"][0]


def test_hsc_heuristic_steps_are_grounded_for_satisfiable_case():
    req = _load_hsc("hsc_000012")
    steps = []
    checker = ConstraintChecker()
    for spec in req.steps:
        steps.append(heuristic_step(req, spec, steps))
        assert checker.check_partial(req, steps)["status"] == "sat"
    assert checker.check_final(req, steps)["status"] == "sat"


def test_hsc_name_only_step_is_normalized_to_candidate_id():
    req = _load_hsc("hsc_000012")
    spec = req.steps[0]
    candidate = req.candidate_sets[spec["candidate_set_id"]]["candidates"][0]
    normalized = normalize_step(req, spec, {"selected_resource_name": candidate["name"]})
    assert normalized["step_id"] == spec["step_id"]
    assert normalized["selected_resource_id"] == candidate["resource_id"]
    assert normalized["function"] == candidate["function"]
    assert ConstraintChecker().check_partial(req, [normalized])["status"] == "sat"


def test_hsc_catalog_grounded_resource_can_skip_step_candidate_set():
    with open("dataset/HSC/service_catalog.json", encoding="utf-8") as fh:
        service = json.load(fh)["services_by_function"]["text-classification"][0]
    req = Requirement(
        id="hsc_catalog_unit",
        dataset="HSC",
        split="test",
        domain="service_composition",
        query="classify text",
        hard_constraints=[
            {
                "field": "reliabilities",
                "metric": "reliability",
                "operator": ">",
                "scope": "plan_average",
                "value": 0.0,
            }
        ],
        commonsense_constraints=[],
        candidate_sets={"stage_1_task_1": {"candidate_type": "model_service", "candidates": []}},
        task_structure={
            "steps": [
                {
                    "step_id": "stage_1_task_1",
                    "candidate_set_id": "stage_1_task_1",
                    "required_function": "text-classification/sentiment-analysis",
                }
            ]
        },
        output_schema={},
    )
    step = {
        "step_id": "stage_1_task_1",
        "selected_resource_id": service["resource_id"],
        "selected_resource_name": service["name"],
        "function": "text-classification",
    }
    assert ConstraintChecker().check_final(req, [step])["status"] == "sat"


def test_travel_first_gold_step_is_grounded():
    req = load_requirements("dataset/TravelPlanner/requirements.json")[0]
    first_step = {
        "step_id": "day_1",
        "current_city": "from St. Petersburg to Rockford",
        "transportation": {"resource_id": "flight_F3573659"},
        "breakfast": None,
        "lunch": None,
        "dinner": {"resource_id": "restaurant_0_coco_bambu"},
        "attractions": [],
        "accommodation": {"resource_id": "accommodation_7_pure_luxury_one_bdrm_sofa_bed_on_central_park"},
    }
    result = ConstraintChecker().check_partial(req, [first_step])
    assert result["status"] == "sat"


def test_travel_ir_solver_handles_multi_city_state_destination():
    req = _load_travel("travelplanner_validation_000080")
    ir = IRPromptProvider("prompts").oracle_ir(req)
    result = IRSolver().solve(req, ir)
    assert result["status"] == "sat"
    assert [step["current_city"] for step in result["steps"]] == ["Orlando", "Orlando", "Miami", "Miami", "Miami"]
    assert ConstraintChecker().check_final(req, result["steps"])["status"] == "sat"


def test_travel_llm_constraints_drop_null_cuisine_values():
    req = _load_travel("travelplanner_validation_000148")
    prompts = IRPromptProvider("prompts")
    ir = prompts.oracle_ir(req)
    ir["constraints"]["required_cuisines"] = [None]
    ir = prompts.apply_llm_constraints(req, ir)

    assert ir["constraints"]["required_cuisines"] == []
    result = IRSolver().solve(req, ir)
    assert result["status"] == "sat"
    assert len(result["steps"]) == len(req.steps)


def test_travel_ir_solver_enforces_all_llm_cuisine_constraints():
    req = _load_travel("travelplanner_validation_000137")
    prompts = IRPromptProvider("prompts")
    ir = prompts.oracle_ir(req)
    ir["constraints"].update(
        {
            "budget": 2200,
            "required_cuisines": ["French", "Mexican", "American", "Mediterranean"],
            "room_type": "entire room",
            "house_rule": "pets",
        }
    )
    ir = prompts.apply_llm_constraints(req, ir)

    result = IRSolver().solve(req, ir)
    assert result["status"] == "sat"
    assert ConstraintChecker().check_final(req, result["steps"])["status"] == "sat"


def _load_hsc(requirement_id):
    paths = ["dataset/HSC/requirements.json", "dataset/HSC/requirements.full.json"]
    for path in paths:
        for req in load_requirements(path):
            if req.id == requirement_id:
                return req
    raise AssertionError(f"Missing HSC requirement {requirement_id}")


def _load_travel(requirement_id):
    for req in load_requirements("dataset/TravelPlanner/requirements.json"):
        if req.id == requirement_id:
            return req
    raise AssertionError(f"Missing TravelPlanner requirement {requirement_id}")
