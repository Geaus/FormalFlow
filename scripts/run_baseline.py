#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from asc.baselines import BaselineConfig, CandidateBaselinePlanner
from asc.evaluation import evaluate_runs
from asc.llm import ChatLLM, LLMConfig, LLM_PRESETS, LLM_PROVIDERS
from asc.schemas import Requirement, load_requirements
from asc.smt import ConstraintChecker


def main() -> None:
    parser = argparse.ArgumentParser(description="Run candidate-set workflow baselines.")
    parser.add_argument("--baseline", choices=["direct", "rag", "workteam", "greedy", "llm_check"], required=True)
    parser.add_argument("--experiment-name", help="If set, run a batch under outputs/baselines/<name>.")
    parser.add_argument("--requirements", nargs="+", required=True)
    parser.add_argument("--requirement-id", help="Run one requirement id.")
    parser.add_argument("--index", type=int, default=0, help="Run one requirement by index when no batch flags are set.")
    parser.add_argument("--all", action="store_true", help="Run all loaded requirements.")
    parser.add_argument("--samples-per-dataset", type=int, help="Run the first N requirements per dataset.")
    parser.add_argument("--sample-strategy", choices=["head", "random"], default="head")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/baselines"))
    parser.add_argument("--output-dir", type=Path, help="Single-run output directory. Defaults to outputs/.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--request-interval", type=float, default=0.0, help="Seconds to sleep after each run to reduce API rate limiting.")

    parser.add_argument("--llm-provider", choices=sorted(LLM_PROVIDERS))
    parser.add_argument("--llm-preset", choices=sorted(LLM_PRESETS))
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--trust-env-proxy", action="store_true")
    parser.add_argument("--mock-llm", action="store_true")

    parser.add_argument("--candidate-limit", type=int, default=20)
    parser.add_argument("--rag-top-k", type=int, default=10)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--embedding-model-path", type=Path, default=Path("models/bge-small-en-v1.5"))
    args = parser.parse_args()

    requirements = _load_requirements(args.requirements)
    selected = _select_requirements(requirements, args)
    llm_config = None if args.mock_llm or args.baseline == "greedy" else _llm_config(args)

    if args.experiment_name:
        experiment_dir = args.output_root / _safe_name(args.experiment_name)
        if experiment_dir.exists():
            if not args.overwrite:
                raise SystemExit(f"Experiment directory already exists: {experiment_dir}. Use --overwrite or another name.")
            shutil.rmtree(experiment_dir)
        (experiment_dir / "requirements").mkdir(parents=True, exist_ok=True)
        output_dir = experiment_dir
        _write_json(experiment_dir / "requirements" / "combined_subset.json", [item.to_dict() for item in selected])
        manifest = _manifest(args, selected, experiment_dir, llm_config)
        _write_json(experiment_dir / "manifest.json", manifest)
    else:
        output_dir = args.output_dir or Path("outputs")
        experiment_dir = None

    started = time.time()
    runs = []
    for index, requirement in enumerate(selected, start=1):
        run = _run_one(requirement, args, llm_config, output_dir)
        runs.append(run)
        status = "success" if run.get("success") else "failed"
        print(f"[{index}/{len(selected)}] [{status}] {run.get('dataset')}/{run.get('requirement_id')}", flush=True)
        if args.request_interval > 0 and index < len(selected):
            time.sleep(args.request_interval)

    if experiment_dir is not None:
        metrics = {"results": evaluate_runs(selected, runs, method=args.experiment_name)}
        summary = {
            "experiment_name": args.experiment_name,
            "baseline": args.baseline,
            "elapsed_seconds": round(time.time() - started, 3),
            "num_requirements": len(selected),
            "num_runs": len(runs),
            "num_success": sum(1 for run in runs if run.get("success")),
            "paths": {
                "manifest": str(experiment_dir / "manifest.json"),
                "requirements": str(experiment_dir / "requirements" / "combined_subset.json"),
                "runs": str(experiment_dir / "runs"),
                "trajectories": str(experiment_dir / "trajectories"),
                "metrics": str(experiment_dir / "evaluation" / "metrics.json"),
            },
            "metrics": metrics["results"],
        }
        _write_json(experiment_dir / "evaluation" / "metrics.json", metrics)
        _write_json(experiment_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif len(runs) == 1:
        print(json.dumps(runs[0], ensure_ascii=False, indent=2))


def _run_one(requirement: Requirement, args: argparse.Namespace, llm_config: LLMConfig | None, output_dir: Path) -> dict[str, Any]:
    llm = None if args.mock_llm or args.baseline == "greedy" else ChatLLM(llm_config)
    planner = CandidateBaselinePlanner(
        llm=llm,
        checker=ConstraintChecker(),
        config=BaselineConfig(
            mode=args.baseline,
            output_dir=output_dir,
            candidate_limit=args.candidate_limit,
            rag_top_k=args.rag_top_k,
            max_repairs=args.max_repairs,
            mock_llm=args.mock_llm,
            embedding_model_path=args.embedding_model_path,
        ),
    )
    return planner.run(requirement)


def _load_requirements(paths: list[str]) -> list[Requirement]:
    out = []
    for path in paths:
        out.extend(load_requirements(path))
    return out


def _select_requirements(requirements: list[Requirement], args: argparse.Namespace) -> list[Requirement]:
    if args.requirement_id:
        return [next(item for item in requirements if item.id == args.requirement_id)]
    if args.all:
        return list(requirements)
    if args.samples_per_dataset is not None:
        grouped: dict[str, list[Requirement]] = {}
        for item in requirements:
            grouped.setdefault(item.dataset, []).append(item)
        rng = random.Random(args.seed)
        selected = []
        for dataset in sorted(grouped):
            items = list(grouped[dataset])
            if args.sample_strategy == "random":
                rng.shuffle(items)
            selected.extend(items[: args.samples_per_dataset])
        return selected
    return [requirements[args.index]]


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


def _manifest(
    args: argparse.Namespace,
    selected: list[Requirement],
    experiment_dir: Path,
    llm_config: LLMConfig | None,
) -> dict[str, Any]:
    return {
        "experiment_name": args.experiment_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(experiment_dir),
        "baseline": args.baseline,
        "candidate_source": _candidate_source(args.baseline),
        "selected_ids": [item.id for item in selected],
        "requirements": args.requirements,
        "mock_llm": args.mock_llm,
        "llm": None if llm_config is None else _public_llm_config(llm_config),
        "baseline_config": {
            "candidate_limit": args.candidate_limit,
            "rag_top_k": args.rag_top_k,
            "max_repairs": args.max_repairs,
            "embedding_model_path": str(args.embedding_model_path),
        },
    }


def _public_llm_config(config: LLMConfig) -> dict[str, Any]:
    values = dict(config.__dict__)
    if values.get("api_key"):
        values["api_key"] = "<redacted>"
    return values


def _candidate_source(baseline: str) -> str:
    if baseline == "greedy":
        return "global_catalog_greedy"
    if baseline == "rag":
        return "HSC:query_global_retrieval; TravelPlanner:requirement.candidate_sets"
    if baseline in {"direct", "workteam", "llm_check"}:
        return "HSC:llm_function_plan_then_global_retrieval; TravelPlanner:requirement.candidate_sets"
    return "unknown"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _safe_name(name: str | None) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(name or "").strip())
    if not safe:
        raise ValueError("Experiment name cannot be empty.")
    return safe


if __name__ == "__main__":
    main()
