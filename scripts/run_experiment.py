#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from asc.evaluation import evaluate_runs
from asc.llm import ChatLLM, LLMConfig, LLM_PRESETS, LLM_PROVIDERS
from asc.planner import (
    DirectSMTCodePlanner,
    DirectSMTCodePlannerConfig,
    IRPlanner,
    IRPlannerConfig,
    IRPromptProvider,
    PlannerConfig,
    SMTGuidedPlanner,
)
from asc.prompts import PromptProvider
from asc.schemas import Requirement, load_requirements
from asc.smt import ConstraintChecker, IRSolver


DEFAULT_REQUIREMENTS = [
    Path("dataset/HSC/requirements.json"),
    Path("dataset/TravelPlanner/requirements.json"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an end-to-end ASC experiment and evaluation.")
    parser.add_argument("--experiment-name", required=True, help="Name used to isolate outputs under outputs/experiments/.")
    parser.add_argument("--requirements", nargs="*", type=Path, default=DEFAULT_REQUIREMENTS)
    parser.add_argument("--samples-per-dataset", type=int, default=3)
    parser.add_argument("--sample-strategy", choices=["head", "random"], default="head")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=2, help="Number of planner runs to execute concurrently.")
    parser.add_argument("--request-interval", type=float, default=0.0, help="Seconds to sleep after each completed run to reduce API rate limiting.")
    parser.add_argument(
        "--executor",
        choices=["process", "thread", "serial"],
        default="process",
        help="Process workers isolate z3/native state; serial is useful in restricted sandboxes.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing experiment directory.")

    parser.add_argument("--llm-provider", choices=sorted(LLM_PROVIDERS), help="Use provider defaults for base URL, model, and API key env.")
    parser.add_argument("--model", help="OpenAI-compatible model name. Overrides the provider default.")
    parser.add_argument("--base-url", help="OpenAI-compatible server URL. Overrides the provider default.")
    parser.add_argument("--api-key", help="API key for the OpenAI-compatible server. Overrides provider env/defaults.")
    parser.add_argument("--llm-preset", choices=sorted(LLM_PRESETS), help="Use a built-in LLM endpoint/model preset.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-json-mode", action="store_true", help="Disable OpenAI response_format json_object.")
    parser.add_argument("--trust-env-proxy", action="store_true", help="Let the LLM HTTP client use HTTP_PROXY/ALL_PROXY.")
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic local heuristic instead of an LLM.")
    parser.add_argument("--planner-mode", choices=["step", "ir"], default="step", help="Planner implementation to run.")
    parser.add_argument(
        "--no-oracle-constraints",
        action="store_true",
        help="Deprecated alias for --constraint-source llm in IR mode.",
    )
    parser.add_argument(
        "--constraint-source",
        choices=["oracle", "llm", "hybrid", "dataset_default"],
        default="oracle",
        help=(
            "In IR mode, choose whether constraints come from benchmark fields, LLM extraction, "
            "LLM with benchmark fallback, or dataset defaults (HSC=oracle, TravelPlanner=llm)."
        ),
    )

    parser.add_argument("--max-repairs-per-step", type=int, default=2)
    parser.add_argument("--max-ir-repairs", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument(
        "--ablation",
        choices=["none", "no_ir_repair", "no_detailed_solver_feedback", "no_solver_verification", "llm_smt_code"],
        default="none",
        help="Run an ASC ablation in IR mode.",
    )
    args = parser.parse_args()
    ablation = None if args.ablation == "none" else args.ablation
    constraint_source = "llm" if args.no_oracle_constraints else args.constraint_source

    experiment_dir = args.output_root / _safe_name(args.experiment_name)
    if experiment_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Experiment directory already exists: {experiment_dir}. Use --overwrite or a new name.")
        shutil.rmtree(experiment_dir)
    (experiment_dir / "requirements").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "runs").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "evaluation").mkdir(parents=True, exist_ok=True)

    requirements_by_dataset = _load_by_dataset(args.requirements)
    selected = _select_requirements(
        requirements_by_dataset,
        samples_per_dataset=args.samples_per_dataset,
        strategy=args.sample_strategy,
        seed=args.seed,
    )
    combined_path = experiment_dir / "requirements" / "combined_subset.json"
    _write_json(combined_path, [item.to_dict() for item in selected])

    llm_config = _llm_config(args)
    manifest = {
        "experiment_name": args.experiment_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(experiment_dir),
        "requirements": [str(path) for path in args.requirements],
        "combined_requirements": str(combined_path),
        "selected_ids": [item.id for item in selected],
        "samples_per_dataset": args.samples_per_dataset,
        "sample_strategy": args.sample_strategy,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "executor": args.executor,
        "request_interval": args.request_interval,
        "mock_llm": args.mock_llm,
        "planner_mode": args.planner_mode,
        "llm": None if args.mock_llm else _public_llm_config(llm_config),
        "planner": {
            "max_repairs_per_step": args.max_repairs_per_step,
            "max_iterations": args.max_iterations,
            "max_replans": args.max_replans,
            "max_ir_repairs": args.max_ir_repairs,
            "constraint_source": constraint_source,
            "oracle_constraints": constraint_source == "oracle",
            "dataset_default_constraints": constraint_source == "dataset_default",
            "ablation": ablation,
        },
    }
    _write_json(experiment_dir / "manifest.json", manifest)

    started = time.time()
    print(f"Experiment: {args.experiment_name}")
    print(f"Output: {experiment_dir}")
    print(f"Requirements: {len(selected)}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Executor: {args.executor}")

    runs = _run_all(
        selected,
        llm_config=llm_config,
        experiment_dir=experiment_dir,
        mock_llm=args.mock_llm,
        planner_mode=args.planner_mode,
        constraint_source=constraint_source,
        concurrency=args.concurrency,
        executor=args.executor,
        max_repairs_per_step=args.max_repairs_per_step,
        max_ir_repairs=args.max_ir_repairs,
        max_iterations=args.max_iterations,
        max_replans=args.max_replans,
        ablation=ablation,
        request_interval=args.request_interval,
    )

    metrics = {
        "experiment_name": args.experiment_name,
        "experiment_dir": str(experiment_dir),
        "results": evaluate_runs(selected, runs, method=args.experiment_name),
    }
    _write_json(experiment_dir / "evaluation" / "metrics.json", metrics)

    summary = {
        "experiment_name": args.experiment_name,
        "elapsed_seconds": round(time.time() - started, 3),
        "num_requirements": len(selected),
        "num_runs": len(runs),
        "num_success": sum(1 for run in runs if run.get("success")),
        "paths": {
            "manifest": str(experiment_dir / "manifest.json"),
            "requirements": str(combined_path),
            "runs": str(experiment_dir / "runs"),
            "trajectories": str(experiment_dir / "trajectories"),
            "metrics": str(experiment_dir / "evaluation" / "metrics.json"),
        },
        "metrics": metrics["results"],
    }
    _write_json(experiment_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _load_by_dataset(paths: list[Path]) -> dict[str, list[Requirement]]:
    grouped: dict[str, list[Requirement]] = {}
    for path in paths:
        for requirement in load_requirements(path):
            grouped.setdefault(requirement.dataset, []).append(requirement)
    return grouped


def _select_requirements(
    grouped: dict[str, list[Requirement]],
    *,
    samples_per_dataset: int,
    strategy: str,
    seed: int,
) -> list[Requirement]:
    selected: list[Requirement] = []
    rng = random.Random(seed)
    for dataset in sorted(grouped):
        items = list(grouped[dataset])
        if strategy == "random":
            rng.shuffle(items)
        selected.extend(items[:samples_per_dataset])
    return selected


def _llm_config(args: argparse.Namespace) -> LLMConfig:
    if args.llm_preset:
        return LLMConfig.from_preset(
            args.llm_preset,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            trust_env=True if args.trust_env_proxy else None,
            json_mode=not args.no_json_mode,
        )
    if args.llm_provider:
        return LLMConfig.from_provider(
            args.llm_provider,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            trust_env=True if args.trust_env_proxy else None,
            json_mode=not args.no_json_mode,
        )
    return LLMConfig(
        model=args.model or "llama3.1",
        base_url=args.base_url or "http://localhost:11434/v1",
        api_key=args.api_key or "ollama",
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        trust_env=True if args.trust_env_proxy else None,
        json_mode=not args.no_json_mode,
    )


def _public_llm_config(config: LLMConfig) -> dict[str, Any]:
    values = dict(config.__dict__)
    if values.get("api_key"):
        values["api_key"] = "<redacted>"
    return values


def _run_all(
    requirements: list[Requirement],
    *,
    llm_config: LLMConfig,
    experiment_dir: Path,
    mock_llm: bool,
    planner_mode: str,
    constraint_source: str,
    concurrency: int,
    executor: str,
    max_repairs_per_step: int,
    max_ir_repairs: int,
    max_iterations: int,
    max_replans: int,
    ablation: str | None,
    request_interval: float,
) -> list[dict[str, Any]]:
    runs_by_id: dict[str, dict[str, Any]] = {}
    workers = max(1, concurrency)
    started = time.time()
    completed = 0
    successes = 0
    total = len(requirements)
    if executor == "serial" or workers == 1:
        for requirement in requirements:
            try:
                run = _run_one(
                    requirement,
                    llm_config=llm_config,
                    experiment_dir=experiment_dir,
                    mock_llm=mock_llm,
                    planner_mode=planner_mode,
                    constraint_source=constraint_source,
                    max_repairs_per_step=max_repairs_per_step,
                    max_ir_repairs=max_ir_repairs,
                    max_iterations=max_iterations,
                    max_replans=max_replans,
                    ablation=ablation,
                )
            except Exception as exc:
                run = _failed_run(requirement, exc, experiment_dir)
            runs_by_id[requirement.id] = run
            completed += 1
            successes += int(bool(run.get("success")))
            _print_progress(completed, total, successes, started, run)
            if request_interval > 0 and completed < total:
                time.sleep(request_interval)
        return [runs_by_id[item.id] for item in requirements]

    executor_cls = ProcessPoolExecutor if executor == "process" else ThreadPoolExecutor
    with executor_cls(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _run_one,
                requirement,
                llm_config=llm_config,
                experiment_dir=experiment_dir,
                mock_llm=mock_llm,
                planner_mode=planner_mode,
                constraint_source=constraint_source,
                max_repairs_per_step=max_repairs_per_step,
                max_ir_repairs=max_ir_repairs,
                max_iterations=max_iterations,
                max_replans=max_replans,
                ablation=ablation,
            ): requirement
            for requirement in requirements
        }
        for future in as_completed(futures):
            requirement = futures[future]
            try:
                run = future.result()
            except Exception as exc:
                run = _failed_run(requirement, exc, experiment_dir)
            runs_by_id[requirement.id] = run
            completed += 1
            successes += int(bool(run.get("success")))
            _print_progress(completed, total, successes, started, run)
            if request_interval > 0 and completed < total:
                time.sleep(request_interval)
    return [runs_by_id[item.id] for item in requirements]


def _run_one(
    requirement: Requirement,
    *,
    llm_config: LLMConfig,
    experiment_dir: Path,
    mock_llm: bool,
    planner_mode: str,
    constraint_source: str,
    max_repairs_per_step: int,
    max_ir_repairs: int,
    max_iterations: int,
    max_replans: int,
    ablation: str | None,
) -> dict[str, Any]:
    llm = None if mock_llm else ChatLLM(llm_config)
    if planner_mode == "ir":
        if ablation == "llm_smt_code":
            planner = DirectSMTCodePlanner(
                llm=llm,
                checker=ConstraintChecker(),
                config=DirectSMTCodePlannerConfig(
                    output_dir=experiment_dir,
                    max_repairs=max_ir_repairs,
                ),
                mock_llm=mock_llm,
            )
            return planner.run(requirement)
        planner = IRPlanner(
            llm=llm,
            prompts=IRPromptProvider("prompts"),
            solver=IRSolver(),
            checker=ConstraintChecker(),
            config=IRPlannerConfig(
                output_dir=experiment_dir,
                oracle_constraints=constraint_source == "oracle",
                constraint_source=constraint_source,
                max_ir_repairs=max_ir_repairs,
                ablation=ablation,
                detailed_solver_feedback=ablation != "no_detailed_solver_feedback",
                solver_verification=ablation != "no_solver_verification",
            ),
            mock_llm=mock_llm,
        )
        return planner.run(requirement)
    planner = SMTGuidedPlanner(
        llm=llm,
        prompts=PromptProvider("prompts"),
        checker=ConstraintChecker(),
        config=PlannerConfig(
            max_repairs_per_step=max_repairs_per_step,
            max_iterations=max_iterations,
            max_replans=max_replans,
            output_dir=experiment_dir,
            mock_llm=mock_llm,
        ),
    )
    return planner.run(requirement)


def _print_progress(completed: int, total: int, successes: int, started: float, run: dict[str, Any]) -> None:
    elapsed = time.time() - started
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining = max(0, total - completed)
    eta = remaining / rate if rate > 0 else 0.0
    status = "success" if run.get("success") else "failed"
    pct = (completed / total * 100.0) if total else 100.0
    tokens = int((run.get("token_usage") or {}).get("total_tokens") or 0)
    print(
        f"[{completed}/{total} {pct:5.1f}%] [{status}] "
        f"{run.get('dataset')}/{run.get('requirement_id')} "
        f"ok={successes} fail={completed - successes} "
        f"iter={run.get('iterations', 0)} tokens={tokens} "
        f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}",
        flush=True,
    )


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:d}m{secs:02d}s"


def _failed_run(requirement: Requirement, exc: Exception, experiment_dir: Path) -> dict[str, Any]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = {
        "requirement_id": requirement.id,
        "dataset": requirement.dataset,
        "success": False,
        "error": f"{type(exc).__name__}: {exc}",
        "stop_reason": "experiment_worker_exception",
        "iterations": 0,
        "replans": 0,
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "result": {"steps": []},
        "solver_result": {"status": "unknown", "violations": [str(exc)], "violation_details": []},
    }
    path = experiment_dir / "runs" / f"{requirement.dataset.lower()}_{requirement.id}_{stamp}_failed.json"
    run["output_paths"] = {"run": str(path), "trajectory": None}
    _write_json(path, run)
    return run


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _safe_name(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in name.strip())
    if not safe:
        raise ValueError("Experiment name cannot be empty.")
    return safe


if __name__ == "__main__":
    main()
