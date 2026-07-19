#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from asc.llm import ChatLLM, LLMConfig, LLM_PRESETS, LLM_PROVIDERS
from asc.planner import PlannerConfig, SMTGuidedPlanner
from asc.prompts import PromptProvider
from asc.schemas import load_requirements
from asc.smt import ConstraintChecker


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ASC SMT-guided LLM planner.")
    parser.add_argument("--requirements", required=True, help="Path to unified requirements.json.")
    parser.add_argument("--requirement-id", help="Run a specific requirement id.")
    parser.add_argument("--index", type=int, default=0, help="Requirement index when --requirement-id is omitted.")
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
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic local heuristic instead of calling an LLM.")
    args = parser.parse_args()

    requirements = load_requirements(args.requirements)
    if args.requirement_id:
        requirement = next(item for item in requirements if item.id == args.requirement_id)
    else:
        requirement = requirements[args.index]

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

    planner = SMTGuidedPlanner(
        llm=llm,
        prompts=PromptProvider("prompts"),
        checker=ConstraintChecker(),
        config=PlannerConfig(
            max_repairs_per_step=args.max_repairs_per_step,
            max_iterations=args.max_iterations,
            max_replans=args.max_replans,
            output_dir=Path(args.output_dir),
            mock_llm=args.mock_llm,
        ),
    )
    final = planner.run(requirement)
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
