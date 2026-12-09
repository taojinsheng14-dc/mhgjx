"""Persist verified round state separately from device input."""

from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .split_ghost_plan import Progress


class Resume(Enum):
    VERIFY_REQUIRED = "verify_required"
    WAIT_BATTLE = "wait_battle"
    RESUME_TASK = "resume_task"
    RECORD_RESULT = "record_result"
    NEXT_ROUND = "next_round"
    FINISHED = "finished"


@dataclass(frozen=True)
class Checkpoint:
    progress: Progress
    phase: str = "ready"

    def __post_init__(self):
        if self.phase not in ("ready", "preparing", "accepted", "battle"):
            raise ValueError("Unknown checkpoint phase")
        if self.phase != "ready" and self.progress.next_round() is None:
            raise ValueError("No pending round")

    def decide(self, *, captain: str | None, rings: tuple[int, int] | None,
               in_battle: bool, result_confirmed: bool = False,
               blocked: bool = False) -> Resume:
        if blocked:
            return Resume.VERIFY_REQUIRED
        plan = self.progress.next_round()
        if plan is None:
            return Resume.FINISHED
        if self.phase == "preparing":
            return Resume.VERIFY_REQUIRED
        if self.phase == "ready":
            if not in_battle and not result_confirmed and rings == self.progress.rings:
                return Resume.NEXT_ROUND
            return Resume.VERIFY_REQUIRED
        if captain != plan.captain or rings != plan.expected_rings:
            return Resume.VERIFY_REQUIRED
        if in_battle:
            return Resume.WAIT_BATTLE
        if self.phase == "battle":
            return Resume.RECORD_RESULT if result_confirmed else Resume.VERIFY_REQUIRED
        return Resume.RESUME_TASK if not result_confirmed else Resume.VERIFY_REQUIRED

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "completed": self.progress.completed,
                "rings": self.progress.rings, "leads": self.progress.leads, "phase": self.phase}
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
                temporary = Path(out.name)
                json.dump(data, out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "Checkpoint":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or type(data.get("completed")) is not int or not 0 <= data["completed"] <= 30:
            raise ValueError("Invalid checkpoint version or completed count")
        expected = Progress.fresh(verified=True)
        for _ in range(data["completed"]):
            plan = expected.next_round()
            expected, _ = expected.record_completed(
                plan, observed=plan.expected_rings, captain=plan.captain, verified_battle_end=True)
        if data.get("rings") != list(expected.rings) or data.get("leads") != list(expected.leads):
            raise ValueError("Checkpoint counts do not match the verified schedule")
        return cls(expected, data["phase"])
