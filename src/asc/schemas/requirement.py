from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Requirement:
    id: str
    dataset: str
    split: str
    domain: str
    query: str
    hard_constraints: list[dict[str, Any]]
    commonsense_constraints: list[dict[str, Any]]
    candidate_sets: dict[str, dict[str, Any]]
    task_structure: dict[str, Any]
    output_schema: dict[str, Any]
    gold_steps: Any = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Requirement":
        return cls(
            id=str(raw["id"]),
            dataset=str(raw["dataset"]),
            split=str(raw.get("split", "")),
            domain=str(raw.get("domain", "")),
            query=str(raw.get("query", "")),
            hard_constraints=list(raw.get("hard_constraints", [])),
            commonsense_constraints=list(raw.get("commonsense_constraints", [])),
            candidate_sets=dict(raw.get("candidate_sets", {})),
            task_structure=dict(raw.get("task_structure", {})),
            output_schema=dict(raw.get("output_schema", {})),
            gold_steps=raw.get("gold_steps"),
        )

    @property
    def steps(self) -> list[dict[str, Any]]:
        return list(self.task_structure.get("steps", []))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset": self.dataset,
            "split": self.split,
            "domain": self.domain,
            "query": self.query,
            "hard_constraints": self.hard_constraints,
            "commonsense_constraints": self.commonsense_constraints,
            "candidate_sets": self.candidate_sets,
            "task_structure": self.task_structure,
            "output_schema": self.output_schema,
            "gold_steps": self.gold_steps,
        }


def load_requirements(path: str | Path) -> list[Requirement]:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        raw = [raw]
    return [Requirement.from_dict(item) for item in raw]
