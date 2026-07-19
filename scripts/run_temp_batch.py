#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from asc.llm import ChatLLM, LLMConfig, LLM_PRESETS, LLM_PROVIDERS
from asc.planner import PlannerConfig, SMTGuidedPlanner
from asc.prompts import PromptProvider
from asc.schemas import Requirement, load_requirements
from asc.smt import ConstraintChecker


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a temporary mixed HSC + TravelPlanner batch.")
    parser.add_argument("--hsc-requirements", default="dataset/HSC/requirements.json")
    parser.add_argument("--travel-requirements", default="dataset/TravelPlanner/requirements.json")
    parser.add_argument("--hsc-sample-size", type=int, default=300)
    parser.add_argument("--travel-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--llm-provider", choices=sorted(LLM_PROVIDERS), help="Use provider defaults for base URL, model, and API key env.")
    parser.add_argument("--model", help="OpenAI-compatible model name. Overrides the provider default.")
    parser.add_argument("--base-url", help="OpenAI-compatible server URL. Overrides the provider default.")
    parser.add_argument("--api-key", help="API key for the OpenAI-compatible server. Overrides provider env/defaults.")
    parser.add_argument("--llm-preset", choices=sorted(LLM_PRESETS), help="Use a built-in LLM endpoint/model preset.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--no-json-mode", action="store_true", help="Disable OpenAI response_format json_object.")
    parser.add_argument("--trust-env-proxy", action="store_true", help="Let the LLM HTTP client use HTTP_PROXY/ALL_PROXY from the environment.")
    parser.add_argument("--max-repairs-per-step", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--quiet", action="store_true", help="Print only aggregate summary and report path.")
    args = parser.parse_args()

    out = Path(args.output_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    temp_dir = out / "temp_requirements"
    report_dir = out / "reports"
    temp_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    hsc = load_requirements(args.hsc_requirements)
    travel = load_requirements(args.travel_requirements)
    rng = random.Random(args.seed)
    hsc_sample = rng.sample(hsc, min(args.hsc_sample_size, len(hsc)))
    mixed = hsc_sample + travel[: args.travel_count]
    temp_path = temp_dir / f"mixed_hsc{len(hsc_sample)}_travel{min(args.travel_count, len(travel))}_{stamp}.json"
    temp_path.write_text(json.dumps([item.to_dict() for item in mixed], ensure_ascii=False, indent=2), encoding="utf-8")

    llm = None
    if not args.mock_llm:
        if args.llm_preset:
            config = LLMConfig.from_preset(
                args.llm_preset,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                trust_env=True if args.trust_env_proxy else None,
                json_mode=not args.no_json_mode,
            )
        elif args.llm_provider:
            config = LLMConfig.from_provider(
                args.llm_provider,
                model=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                trust_env=True if args.trust_env_proxy else None,
                json_mode=not args.no_json_mode,
            )
        else:
            config = LLMConfig(
                model=args.model or "llama3.1",
                base_url=args.base_url or "http://localhost:11434/v1",
                api_key=args.api_key or "ollama",
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                trust_env=True if args.trust_env_proxy else None,
                json_mode=not args.no_json_mode,
            )
        llm = ChatLLM(config)

    results = []
    aggregate_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for idx, requirement in enumerate(mixed):
        planner = SMTGuidedPlanner(
            llm=llm,
            prompts=PromptProvider("prompts"),
            checker=ConstraintChecker(),
            config=PlannerConfig(
                max_repairs_per_step=args.max_repairs_per_step,
                max_iterations=args.max_iterations,
                output_dir=out,
                mock_llm=args.mock_llm,
            ),
        )
        final = planner.run(requirement)
        for key in aggregate_usage:
            aggregate_usage[key] += int(final.get("token_usage", {}).get(key, 0) or 0)
        results.append(
            {
                "batch_index": idx,
                "requirement_id": requirement.id,
                "dataset": requirement.dataset,
                "success": final["success"],
                "stop_reason": final.get("stop_reason"),
                "iterations": final.get("iterations"),
                "steps": len(final.get("result", {}).get("steps", [])),
                "backend": (final.get("solver_result") or {}).get("backend"),
                "status": (final.get("solver_result") or {}).get("status"),
                "error": final.get("error"),
                "token_usage": final.get("token_usage"),
                "output_paths": final.get("output_paths"),
            }
        )

    summary = {
        "created_at": stamp,
        "temp_requirements": str(temp_path),
        "count": len(results),
        "success_count": sum(1 for item in results if item["success"]),
        "failure_count": sum(1 for item in results if not item["success"]),
        "by_dataset": _by_dataset(results),
        "token_usage": aggregate_usage,
        "results": results,
    }
    summary_path = report_dir / f"temp_batch_summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.quiet:
        print(
            json.dumps(
                {
                    "temp_requirements": str(temp_path),
                    "summary_path": str(summary_path),
                    "count": summary["count"],
                    "success_count": summary["success_count"],
                    "failure_count": summary["failure_count"],
                    "by_dataset": summary["by_dataset"],
                    "token_usage": summary["token_usage"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def _by_dataset(results: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for item in results:
        dataset = item["dataset"]
        out.setdefault(dataset, {"count": 0, "success_count": 0, "failure_count": 0})
        out[dataset]["count"] += 1
        if item["success"]:
            out[dataset]["success_count"] += 1
        else:
            out[dataset]["failure_count"] += 1
    return out


if __name__ == "__main__":
    main()
