#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/tables/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import asc.evaluation.metrics as eval_metrics
from asc.schemas import Requirement


METHODS = [
    ("Greedy Search", Path("outputs/baselines/baseline_greedy_global_1000")),
    ("Direct-LLM", Path("outputs/baselines/baseline_direct_fair_1000")),
    ("Compositio_Prompto", Path("outputs/baselines/baseline_rag_fair_1000")),
    ("WorkTeam", Path("outputs/baselines/baseline_workteam_fair_1000")),
    ("LLM+SMT Feedback", Path("outputs/baselines/baseline_llm_check_fair_1000")),
    ("Ours", Path("outputs/experiments/asc_full_dataset_default_1000")),
]

CATEGORIES = [
    "Invalid output/structure",
    "Hallucinated resource",
    "Numeric constraint violation",
    "Domain rule violation",
    "Other failure",
]

PRIMARY_PRIORITY = [
    "Invalid output/structure",
    "Hallucinated resource",
    "Numeric constraint violation",
    "Domain rule violation",
    "Other failure",
]

OUTCOME_CATEGORIES = ["Success", *CATEGORIES]

CATEGORY_COLORS = {
    "Success": "#009E73",
    "Invalid output/structure": "#7F7F7F",
    "Hallucinated resource": "#E69F00",
    "Numeric constraint violation": "#CC79A7",
    "Domain rule violation": "#0072B2",
    "Other failure": "#D55E00",
}

HSC_FIELDS = {
    "normalized_downloads",
    "downloads",
    "normalized_likes",
    "likes",
    "normalized_response_times",
    "response_times",
    "normalized_waiting_times",
    "waiting_times",
    "reliabilities",
    "reliability",
    "successabilities",
    "successability",
}

TRAVEL_HARD_TYPES = {
    "cuisine",
    "transportation",
    "room_type",
    "house_rule",
}

COMMONSENSE_TYPES = {
    "people_number",
    "days",
    "origin",
    "destination",
    "date_range",
    "visiting_city_number",
    "current_city",
    "within_current_city",
    "within_sandbox",
    "minimum_nights_stay",
    "non_conflicting_transportation",
    "first_travel_day_meals",
    "last_travel_day_meals",
    "step_count",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate failure-cause analysis for FormalFlow and fair baselines.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/tables/figures"))
    args = parser.parse_args()

    rows, examples = _collect_rows(METHODS)
    summary = _summarize(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.output_dir / "error_analysis_data.json"
    csv_path = args.output_dir / "error_analysis_failures.csv"
    tex_path = args.output_dir / "error_analysis_lncs.tex"
    fig_path = args.figure_dir / "outcome_failure_cause_distribution.pdf"
    png_path = args.figure_dir / "outcome_failure_cause_distribution.png"

    json_path.write_text(
        json.dumps({"summary": summary, "examples": examples}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(csv_path, rows)
    _write_figure(summary, fig_path)
    _write_figure(summary, png_path)
    _write_latex(tex_path, summary, fig_path)

    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {tex_path}")
    print(f"Wrote {fig_path}")
    print(f"Wrote {png_path}")


def _collect_rows(methods: list[tuple[str, Path]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = defaultdict(dict)
    for method, root in methods:
        for path in sorted((root / "trajectories").glob("*.json")):
            run = _load_json(path)
            final = run.get("final") or {}
            requirement = run.get("requirement") or final.get("requirement") or {}
            dataset = final.get("dataset") or requirement.get("dataset") or _infer_dataset(path.name)
            evaluated = _evaluate_final_success(requirement, final)
            success = bool(evaluated["success"])
            labels = [] if success else _failure_labels(final, run, evaluated)
            primary = "Success" if success else _primary_label(labels)
            row = {
                "method": method,
                "dataset": dataset,
                "requirement_id": final.get("requirement_id") or requirement.get("id") or path.stem,
                "success": success,
                "generator_success": bool(final.get("success")),
                "evaluated_success": success,
                "evaluated_status": evaluated,
                "primary_failure": primary,
                "failure_labels": labels,
                "stop_reason": final.get("stop_reason"),
                "error": final.get("error"),
                "path": str(path),
            }
            rows.append(row)
            if not success:
                examples.setdefault(dataset, {}).setdefault(method, {}).setdefault(primary, row)
    return rows, examples


def _evaluate_final_success(requirement_raw: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(requirement_raw, dict) or not requirement_raw:
        return {"success": bool(final.get("success")), "reason": "missing_requirement"}
    try:
        requirement = Requirement.from_dict(requirement_raw)
    except Exception:
        return {"success": bool(final.get("success")), "reason": "invalid_requirement"}
    steps = ((final.get("result") or {}).get("steps") or [])
    if not isinstance(steps, list) or not steps:
        return {"success": False, "reason": "not_delivered"}
    valid = eval_metrics._is_valid(requirement, steps)
    hard_result = eval_metrics._evaluate_constraints(requirement, steps, "hard")
    hard = bool(hard_result["all_passed"])
    commonsense = True
    if requirement.dataset.lower() == "travelplanner":
        commonsense_result = eval_metrics._evaluate_travel_commonsense(requirement, steps)
        commonsense = bool(commonsense_result["all_passed"])
    return {
        "success": bool(valid and hard and commonsense),
        "reason": "final_success" if valid and hard and commonsense else "evaluation_failed",
        "delivered": True,
        "valid": valid,
        "hard_all": hard,
        "commonsense_all": commonsense,
    }


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["method"])].append(row)

    out: list[dict[str, Any]] = []
    for dataset in ["HSC", "TravelPlanner"]:
        for method, _ in METHODS:
            items = grouped.get((dataset, method), [])
            total = len(items)
            failures = [item for item in items if not item["success"]]
            counter = Counter(item["primary_failure"] for item in failures)
            multi_counter = Counter(label for item in failures for label in item["failure_labels"])
            outcome_counts = {"Success": total - len(failures)}
            outcome_counts.update({category: counter.get(category, 0) for category in CATEGORIES})
            entry = {
                "dataset": dataset,
                "method": method,
                "total": total,
                "successes": total - len(failures),
                "failures": len(failures),
                "failure_rate": _safe_div(len(failures), total),
                "primary_counts": {category: counter.get(category, 0) for category in CATEGORIES},
                "primary_failure_share": {
                    category: _safe_div(counter.get(category, 0), len(failures)) for category in CATEGORIES
                },
                "outcome_counts": outcome_counts,
                "outcome_share": {
                    category: _safe_div(outcome_counts.get(category, 0), total) for category in OUTCOME_CATEGORIES
                },
                "multi_label_counts": {category: multi_counter.get(category, 0) for category in CATEGORIES},
            }
            out.append(entry)
    return out


def _failure_labels(final: dict[str, Any], run: dict[str, Any], evaluated: dict[str, Any] | None = None) -> list[str]:
    labels: set[str] = set()
    text = _all_failure_text(final, run)
    lower = text.lower()
    evaluated = evaluated or {}
    if _is_external_api_failure(lower):
        return ["Other failure"]

    if evaluated.get("reason") == "not_delivered" or evaluated.get("valid") is False:
        labels.add("Invalid output/structure")
    if evaluated.get("hard_all") is False:
        dataset = str(final.get("dataset") or (run.get("requirement") or {}).get("dataset") or "").lower()
        if dataset == "hsc":
            labels.add("Numeric constraint violation")
        elif _looks_like_numeric_failure(lower):
            labels.add("Numeric constraint violation")
        else:
            labels.add("Domain rule violation")
    if evaluated.get("commonsense_all") is False:
        labels.add("Domain rule violation")

    if _is_output_or_structure_failure(lower, final):
        labels.add("Invalid output/structure")
    if "not grounded" in lower or "invent" in lower or "hallucinat" in lower:
        labels.add("Hallucinated resource")
    if _has_budget_failure(lower, final):
        labels.add("Numeric constraint violation")

    for detail in _violation_details(final):
        constraint = detail.get("constraint") if isinstance(detail, dict) else None
        constraint = constraint if isinstance(constraint, dict) else {}
        field = str(detail.get("field") or constraint.get("field") or "").strip()
        ctype = str(constraint.get("type") or detail.get("type") or "").strip()
        message = json.dumps(detail, ensure_ascii=False).lower()
        if field in HSC_FIELDS or any(field_name in message for field_name in HSC_FIELDS):
            labels.add("Numeric constraint violation")
        if ctype == "budget" or "budget" in message or "cost" in message:
            labels.add("Numeric constraint violation")
        if ctype in TRAVEL_HARD_TYPES or any(token in message for token in TRAVEL_HARD_TYPES):
            labels.add("Domain rule violation")
        if ctype in COMMONSENSE_TYPES or any(token in message for token in COMMONSENSE_TYPES):
            labels.add("Invalid output/structure")

    if any(token in lower for token in HSC_FIELDS):
        labels.add("Numeric constraint violation")
    if any(token in lower for token in ["missing required cuisines", "room type", "house rule", "self-driving"]):
        labels.add("Domain rule violation")
    if any(
        token in lower
        for token in [
            "wrong number of days",
            "date_range",
            "visiting city",
            "current city",
            "origin",
            "destination",
            "expected",
            "steps, got",
            "step count",
        ]
    ):
        labels.add("Invalid output/structure")

    if not labels:
        labels.add("Other failure")
    return sorted(labels, key=lambda item: CATEGORIES.index(item))


def _looks_like_numeric_failure(lower: str) -> bool:
    return any(
        token in lower
        for token in [
            "budget",
            "cost",
            "price",
            "download",
            "likes",
            "response",
            "waiting",
            "reliabil",
            "successabil",
            "qos",
        ]
    )


def _primary_label(labels: list[str]) -> str:
    for category in PRIMARY_PRIORITY:
        if category in labels:
            return category
    return "Other failure"


def _is_output_or_structure_failure(lower: str, final: dict[str, Any]) -> bool:
    stop_reason = str(final.get("stop_reason") or "").lower()
    return any(
        token in lower or token in stop_reason
        for token in [
            "jsondecodeerror",
            "invalid json",
            "invalid_ir",
            "parse",
            "schema",
            "exception",
            "no output",
            "empty response",
            "expected",
            "steps, got",
            "unhashable type",
            "attributeerror",
        ]
    )


def _is_external_api_failure(lower: str) -> bool:
    return any(
        token in lower
        for token in [
            "apitimeouterror",
            "request timed out",
            "rate limit",
            "ratelimiterror",
            "connectionerror",
            "api connection",
            "service unavailable",
            "gateway timeout",
        ]
    )


def _has_budget_failure(lower: str, final: dict[str, Any]) -> bool:
    if "budget" in lower and any(token in lower for token in ["exceed", "over", "cost", "<="]):
        return True
    return any("budget" in json.dumps(detail, ensure_ascii=False).lower() for detail in _violation_details(final))


def _violation_details(final: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in ["solver_result", "final_check"]:
        value = final.get(key)
        if isinstance(value, dict):
            details = value.get("violation_details") or []
            if isinstance(details, list):
                out.extend(item for item in details if isinstance(item, dict))
    return out


def _all_failure_text(final: dict[str, Any], run: dict[str, Any]) -> str:
    parts = [
        str(final.get("error") or ""),
        str(final.get("stop_reason") or ""),
        json.dumps(final.get("solver_result") or {}, ensure_ascii=False),
        json.dumps(final.get("final_check") or {}, ensure_ascii=False),
    ]
    if final.get("error") is None:
        parts.append(json.dumps(run.get("events") or [], ensure_ascii=False)[-3000:])
    return "\n".join(parts)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "method",
                "requirement_id",
                "success",
                "generator_success",
                "evaluated_success",
                "evaluated_status",
                "primary_failure",
                "failure_labels",
                "stop_reason",
                "error",
                "path",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "failure_labels": "; ".join(row["failure_labels"]),
                    "evaluated_status": json.dumps(row.get("evaluated_status") or {}, ensure_ascii=False),
                }
            )


def _write_latex(path: Path, summary: list[dict[str, Any]], fig_path: Path) -> None:
    lines = [
        "% Auto-generated by scripts/generate_error_analysis.py.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Primary failure cause distribution for FormalFlow and fair baselines. Each failed instance is assigned to one dominant cause; percentages are computed over failed instances within each method and dataset.}",
        "\\label{tab:error-analysis}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Dataset & Method & Fail. & Invalid output & Hallucinated resource & Numeric violation & Domain rule & Other \\\\",
        "\\midrule",
    ]
    for dataset in ["HSC", "TravelPlanner"]:
        first = True
        for entry in [item for item in summary if item["dataset"] == dataset]:
            counts = entry["primary_counts"]
            failures = entry["failures"]
            ds = dataset if first else ""
            first = False
            lines.append(
                " & ".join(
                    [
                        ds,
                        entry["method"],
                        str(failures),
                        _count_pct(counts["Invalid output/structure"], failures),
                        _count_pct(counts["Hallucinated resource"], failures),
                        _count_pct(counts["Numeric constraint violation"], failures),
                        _count_pct(counts["Domain rule violation"], failures),
                        _count_pct(counts["Other failure"], failures),
                    ]
                )
                + " \\\\"
            )
        if dataset == "HSC":
            lines.append("\\midrule")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
        ]
    )
    path.write_text("\n".join(lines) + "\n\n" + _figure_latex(fig_path) + "\n", encoding="utf-8")


def _figure_latex(path: Path) -> str:
    return "\n".join(
        [
            "\\begin{figure*}[t]",
            "\\centering",
            f"\\includegraphics[width=\\textwidth]{{{path.as_posix()}}}",
            "\\caption{Outcome distribution with primary failure causes. Each bar is normalized by all evaluated instances, so the success segment directly matches the final success rate reported in the main comparison table while the remaining segments explain dominant failure modes.}",
            "\\label{fig:outcome-failure-causes}",
            "\\end{figure*}",
        ]
    )


def _write_figure(summary: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, dataset in zip(axes, ["HSC", "TravelPlanner"], strict=True):
        entries = [item for item in summary if item["dataset"] == dataset]
        methods = [item["method"] for item in entries]
        bottom = [0.0] * len(entries)
        for category in OUTCOME_CATEGORIES:
            values = [item["outcome_share"][category] for item in entries]
            ax.bar(
                methods,
                values,
                bottom=bottom,
                label=category,
                color=CATEGORY_COLORS[category],
                width=0.72,
            )
            bottom = [left + value for left, value in zip(bottom, values, strict=True)]
        ax.set_title(dataset)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Share of all instances")
        ax.tick_params(axis="x", labelrotation=28)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _count_pct(count: int, total: int) -> str:
    if total <= 0:
        return "--"
    return f"{count} ({100.0 * count / total:.1f}\\%)"


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_dataset(name: str) -> str:
    if re.match(r"hsc_", name, re.IGNORECASE):
        return "HSC"
    if re.match(r"travelplanner_", name, re.IGNORECASE):
        return "TravelPlanner"
    return "Unknown"


if __name__ == "__main__":
    main()
