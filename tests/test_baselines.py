import json

from asc.baselines import BaselineConfig, CandidateBaselinePlanner
from asc.evaluation import evaluate_runs
from asc.llm import LLMResult
from asc.schemas import load_requirements
from asc.smt import ConstraintChecker


def test_direct_candidate_baseline_outputs_evaluable_run(tmp_path):
    req = load_requirements("dataset/HSC/requirements.json")[0]
    llm = _StaticLLM(_hsc_steps_response(req))
    planner = CandidateBaselinePlanner(
        llm=llm,
        checker=ConstraintChecker(),
        config=BaselineConfig(mode="direct", output_dir=tmp_path, candidate_limit=5),
    )

    run = planner.run(req)
    metrics = evaluate_runs([req], [run], method="direct_test")[0]

    assert run["result"]["steps"]
    assert metrics["delivery_rate"] == 1.0
    assert metrics["hsc_metrics"]["qos_objective"]["count"] == 1


def test_rag_candidate_baseline_outputs_evaluable_run_without_embedding_model(tmp_path):
    req = load_requirements("dataset/HSC/requirements.json")[0]
    llm = _StaticLLM(_hsc_steps_response(req))
    planner = CandidateBaselinePlanner(
        llm=llm,
        checker=ConstraintChecker(),
        config=BaselineConfig(mode="rag", output_dir=tmp_path, candidate_limit=5, embedding_model_path=tmp_path / "missing"),
    )

    run = planner.run(req)

    assert run["result"]["steps"]
    assert run["method"] == "baseline_rag_query_global"


def test_workteam_candidate_baseline_outputs_evaluable_run(tmp_path):
    req = load_requirements("dataset/HSC/requirements.json")[0]
    llm = _SequenceLLM(
        [
            {"intent_summary": "compose services", "constraints": [], "orchestrator_task": "plan", "filler_task": "fill"},
            {"workflow_plan": [{"step_id": spec["step_id"], "intent": spec["required_function"]} for spec in req.steps]},
            json.loads(_hsc_steps_response(req)),
        ]
    )
    planner = CandidateBaselinePlanner(
        llm=llm,
        checker=ConstraintChecker(),
        config=BaselineConfig(mode="workteam", output_dir=tmp_path, candidate_limit=5),
    )

    run = planner.run(req)

    assert run["result"]["steps"]
    assert run["iterations"] == 3


def test_llm_check_baseline_repairs_with_checker_feedback(tmp_path):
    req = load_requirements("dataset/HSC/requirements.json")[0]
    bad = json.loads(_hsc_steps_response(req))
    bad["steps"][0]["selected_resource_id"] = "hallucinated_service_id"
    bad["steps"][0]["selected_resource_name"] = "hallucinated service"
    llm = _SequenceLLM(
        [
            {"workflow_plan": [{"step_id": spec["step_id"], "function": spec["required_function"]} for spec in req.steps]},
            bad,
            json.loads(_hsc_steps_response(req)),
        ]
    )
    planner = CandidateBaselinePlanner(
        llm=llm,
        checker=ConstraintChecker(),
        config=BaselineConfig(mode="llm_check", output_dir=tmp_path, candidate_limit=5, max_repairs=1),
    )

    run = planner.run(req)
    metrics = evaluate_runs([req], [run], method="llm_check_test")[0]

    assert run["method"] == "baseline_llm_smt_feedback"
    assert run["success"] is True
    assert run["iterations"] == 2
    assert metrics["delivery_rate"] == 1.0


def test_greedy_baseline_outputs_evaluable_runs(tmp_path):
    hsc = load_requirements("dataset/HSC/requirements.json")[0]
    travel = load_requirements("dataset/TravelPlanner/requirements.json")[0]
    runs = []
    for req in (hsc, travel):
        planner = CandidateBaselinePlanner(
            llm=None,
            checker=ConstraintChecker(),
            config=BaselineConfig(mode="greedy", output_dir=tmp_path),
        )
        runs.append(planner.run(req))

    metrics = {item["dataset"]: item for item in evaluate_runs([hsc, travel], runs, method="greedy_test")}

    assert runs[0]["result"]["steps"]
    assert runs[1]["result"]["steps"]
    assert metrics["HSC"]["delivery_rate"] == 1.0
    assert metrics["TravelPlanner"]["delivery_rate"] == 1.0


def test_hsc_global_catalog_selection_is_evaluable(tmp_path):
    req = load_requirements("dataset/HSC/requirements.json")[0]
    first_spec = req.steps[0]
    candidate_ids = {
        str(item["resource_id"])
        for item in req.candidate_sets[first_spec["candidate_set_id"]]["candidates"]
    }
    global_candidate = _global_hsc_candidate(first_spec["required_function"].split("/", 1)[0], exclude=candidate_ids)
    assert global_candidate is not None
    steps = []
    for spec in req.steps:
        candidate = req.candidate_sets[spec["candidate_set_id"]]["candidates"][0]
        if spec["step_id"] == first_spec["step_id"]:
            candidate = global_candidate
        steps.append(
            {
                "step_id": spec["step_id"],
                "selected_resource_id": candidate["resource_id"],
                "selected_resource_name": candidate["name"],
                "function": candidate["function"],
            }
        )
    run = {
        "requirement_id": req.id,
        "dataset": req.dataset,
        "iterations": 1,
        "token_usage": {"total_tokens": 0},
        "result": {"steps": steps},
    }

    metrics = evaluate_runs([req], [run], method="global_catalog_test")[0]

    assert metrics["delivery_rate"] == 1.0
    assert metrics["validity_rate"] == 1.0
    assert metrics["hsc_metrics"]["qos_objective"]["count"] == 1


class _StaticLLM:
    def __init__(self, response):
        self.response = response

    def complete_with_usage(self, messages):
        return LLMResult(content=self.response, usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})


class _SequenceLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete_with_usage(self, messages):
        response = self.responses.pop(0)
        if not isinstance(response, str):
            response = json.dumps(response)
        return LLMResult(content=response, usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})


def _hsc_steps_response(req):
    steps = []
    for spec in req.steps:
        candidate = req.candidate_sets[spec["candidate_set_id"]]["candidates"][0]
        steps.append(
            {
                "step_id": spec["step_id"],
                "selected_resource_id": candidate["resource_id"],
                "selected_resource_name": candidate["name"],
                "function": candidate["function"],
            }
        )
    return json.dumps({"steps": steps})


def _global_hsc_candidate(coarse_function, *, exclude):
    catalog = json.load(open("dataset/HSC/service_catalog.json", encoding="utf-8"))
    for candidate in catalog["services_by_function"].get(coarse_function, []):
        if str(candidate.get("resource_id")) not in exclude:
            return candidate
    return None
