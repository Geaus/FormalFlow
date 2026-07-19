from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from asc.schemas import Requirement


class TrajectoryRecorder:
    def __init__(self, requirement: Requirement, output_dir: str | Path):
        self.requirement = requirement
        self.output_dir = Path(output_dir)
        self.events: list[dict[str, Any]] = []

    def add_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def save(self, final: dict[str, Any]) -> dict[str, Path]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = f"{self.requirement.dataset.lower()}_{self.requirement.id}_{stamp}"
        trajectory_dir = self.output_dir / "trajectories"
        run_dir = self.output_dir / "runs"
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = trajectory_dir / f"{base}.json"
        run_path = run_dir / f"{base}.json"
        final["output_paths"] = {
            "trajectory": str(trajectory_path),
            "run": str(run_path),
        }
        trajectory = {
            "requirement": self.requirement.to_dict(),
            "events": self.events,
            "final": final,
        }
        trajectory_path.write_text(json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8")
        run_path.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"trajectory": trajectory_path, "run": run_path}
