import json

from asc.llm import LLMResult
from asc.planner.ir import IRPlanner, IRPlannerConfig, IRPromptProvider
from asc.planner.smt_code import DirectSMTCodePlanner, DirectSMTCodePlannerConfig
from asc.schemas import Requirement


def test_ir_planner_repairs_invalid_json_response(tmp_path):
    llm = _SequenceLLM(
        [
            '{"domain": "TravelPlanner", "origin": "A"',
            json.dumps(
                {
                    "domain": "TravelPlanner",
                    "origin": "A",
                    "destination": "B",
                    "dates": ["2022-03-01"],
                    "people": 1,
                    "days": 1,
                    "constraints": {
                        "budget": None,
                        "transportation": [],
                        "required_cuisines": [],
                        "room_type": None,
                        "house_rule": None,
                    },
                    "defaults": {"meals_per_day": 3, "attractions_per_day": 2, "single_destination_city": True},
                }
            ),
        ]
    )
    planner = IRPlanner(
        llm=llm,
        prompts=IRPromptProvider("prompts"),
        solver=_SatSolver(),
        checker=_SatChecker(),
        config=IRPlannerConfig(output_dir=tmp_path, oracle_constraints=False, constraint_source="llm", max_ir_repairs=1),
    )

    run = planner.run(_travel_requirement())

    assert run["success"] is True
    assert run["iterations"] == 2
    assert run["ir_attempts"][0]["solver_result"]["status"] == "invalid_ir"
    repair_payload = json.loads(llm.messages[1][-1]["content"])
    assert repair_payload["feedback_for_repair"]["parse_error"]["type"] == "JSONDecodeError"


def test_ir_planner_can_hide_detailed_solver_feedback(tmp_path):
    llm = _SequenceLLM(
        [
            json.dumps({"domain": "HSC", "workflow": []}),
            json.dumps({"domain": "HSC", "workflow": []}),
        ]
    )
    planner = IRPlanner(
        llm=llm,
        prompts=IRPromptProvider("prompts"),
        solver=_UnsatSolver(),
        checker=_UnsatChecker(),
        config=IRPlannerConfig(
            output_dir=tmp_path,
            oracle_constraints=False,
            constraint_source="llm",
            max_ir_repairs=1,
            detailed_solver_feedback=False,
        ),
    )

    planner.run(_hsc_requirement())

    repair_payload = json.loads(llm.messages[1][-1]["content"])
    feedback = repair_payload["feedback_for_repair"]
    assert feedback["solver_status"] == "unsat"
    assert "solver_violations" not in feedback
    assert "final_violations" not in feedback


def test_ir_planner_no_solver_verification_uses_greedy_grounder(tmp_path):
    req = _hsc_requirement_with_catalog_function()
    llm = _SequenceLLM(
        [
            json.dumps(
                {
                    "domain": "HSC",
                    "workflow": [{"stage_id": "stage_1", "steps": [{"step_id": "stage_1_task_1", "function": "text-generation"}]}],
                    "explicit_qos_constraints": [],
                }
            )
        ]
    )
    planner = IRPlanner(
        llm=llm,
        prompts=IRPromptProvider("prompts"),
        solver=_FailIfCalledSolver(),
        checker=_SatChecker(),
        config=IRPlannerConfig(
            output_dir=tmp_path,
            oracle_constraints=False,
            constraint_source="llm",
            max_ir_repairs=0,
            solver_verification=False,
            ablation="no_solver_verification",
        ),
    )

    run = planner.run(req)

    assert run["success"] is True
    assert run["solver_result"]["backend"] == "greedy"
    assert run["result"]["steps"]


def test_dataset_default_constraints_use_oracle_for_hsc_and_llm_for_travel():
    prompts = IRPromptProvider("prompts")
    hsc = prompts.apply_constraints(_hsc_requirement_with_catalog_function(), {"domain": "HSC"}, source="dataset_default")
    travel = prompts.apply_constraints(_travel_requirement(), _travel_llm_ir(), source="dataset_default")

    assert hsc["constraint_source"] == "oracle"
    assert travel["constraint_source"] == "llm"
    assert travel["origin"] == "A"


def test_direct_smt_code_ablation_repairs_runtime_error(tmp_path):
    llm = _SequenceLLM(
        [
            json.dumps({"steps": [{"step_id": "day_1", "role": "travel_day"}]}),
            json.dumps({"code": "def solve(requirement, z3):\n    raise RuntimeError('bad code')"}),
            json.dumps({"code": "def solve(requirement, z3):\n    return {'steps': []}"}),
        ]
    )
    planner = DirectSMTCodePlanner(
        llm=llm,
        checker=_SatChecker(),
        config=DirectSMTCodePlannerConfig(output_dir=tmp_path, max_repairs=1, execution_timeout=5),
    )

    run = planner.run(_travel_requirement())

    assert run["success"] is True
    assert run["iterations"] == 2
    assert run["code_attempts"][0]["execution_result"]["status"] == "code_runtime_error"
    assert run["skeleton_event"]["phase"] == "llm_workflow_skeleton"
    repair_payload = json.loads(llm.messages[2][-1]["content"])
    assert repair_payload["feedback_for_repair"]["execution_status"] == "code_runtime_error"


class _SequenceLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    def complete_with_usage(self, messages):
        self.messages.append(messages)
        return LLMResult(content=self.responses.pop(0), usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})


class _SatSolver:
    def solve(self, requirement, ir):
        return {"status": "sat", "backend": "fake", "violations": [], "steps": []}


class _SatChecker:
    def check_final(self, requirement, steps):
        return {"status": "sat", "violations": []}


class _UnsatSolver:
    def solve(self, requirement, ir):
        return {
            "status": "unsat",
            "backend": "fake",
            "violations": ["coarse function cannot be grounded"],
            "violation_details": [{"message": "coarse function cannot be grounded", "resource_ids": [1, 2]}],
            "steps": [],
        }


class _UnsatChecker:
    def check_final(self, requirement, steps):
        return {
            "status": "unsat",
            "violations": ["final failed"],
            "violation_details": [{"message": "final failed", "resource_ids": [3]}],
        }


class _FailIfCalledSolver:
    def solve(self, requirement, ir):
        raise AssertionError("solver should not be called")


def _travel_requirement():
    return Requirement(
        id="travel_format_repair",
        dataset="TravelPlanner",
        split="test",
        domain="travel_planning",
        query="Plan a one day trip from A to B.",
        hard_constraints=[],
        commonsense_constraints=[],
        candidate_sets={},
        task_structure={"steps": []},
        output_schema={},
    )


def _hsc_requirement():
    return Requirement(
        id="hsc_feedback",
        dataset="HSC",
        split="test",
        domain="service_composition",
        query="Generate a service workflow.",
        hard_constraints=[],
        commonsense_constraints=[],
        candidate_sets={},
        task_structure={"steps": []},
        output_schema={},
    )


def _hsc_requirement_with_catalog_function():
    return Requirement(
        id="hsc_greedy",
        dataset="HSC",
        split="test",
        domain="service_composition",
        query="Generate text.",
        hard_constraints=[],
        commonsense_constraints=[],
        candidate_sets={},
        task_structure={
            "steps": [
                {
                    "step_id": "stage_1_task_1",
                    "stage_id": "stage_1",
                    "candidate_set_id": "stage_1_task_1",
                    "required_function": "text-generation",
                }
            ]
        },
        output_schema={},
    )


def _travel_llm_ir():
    return {
        "domain": "TravelPlanner",
        "origin": "A",
        "destination": "B",
        "dates": ["2022-03-01"],
        "people": 1,
        "days": 1,
        "constraints": {
            "budget": None,
            "transportation": [],
            "required_cuisines": [],
            "room_type": None,
            "house_rule": None,
        },
        "defaults": {"meals_per_day": 3, "attractions_per_day": 2, "single_destination_city": True},
    }
