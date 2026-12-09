"""Finite reward schedule for a verified fresh start, separate from UI clicks."""

from dataclasses import dataclass, replace
import re


@dataclass(frozen=True)
class RoundPlan:
    number: int
    captain: str
    skip_accept: str | None
    expected_rings: tuple[int, int]


def read_ring(text: str) -> int | None:
    matches = set(re.findall(r"(?:钟[馗道])?[抓捉]鬼\s*[（(]?\s*第\s*(10|[1-9])\s*个", text))
    return int(next(iter(matches))) if len(matches) == 1 else None


@dataclass(frozen=True)
class Progress:
    completed: int
    rings: tuple[int, int]
    leads: tuple[int, int]

    @classmethod
    def fresh(cls, *, verified: bool):
        if not verified:
            raise ValueError("Both accounts must be verified at a fresh cycle")
        return cls(0, (0, 0), (0, 0))

    def next_round(self) -> RoundPlan | None:
        if self.completed >= 30:
            return None
        n = self.completed + 1
        captain = "B" if 5 <= n <= 10 or 15 <= n <= 20 or n >= 25 else "A"
        skip = "A" if n in (5, 6, 15, 16) else None
        expected = tuple(ring if role == skip else ring % 10 + 1
                         for role, ring in zip(("A", "B"), self.rings))
        return RoundPlan(n, captain, skip, expected)

    def record_completed(self, plan: RoundPlan, *, observed: tuple[int, int],
                         captain: str, verified_battle_end: bool) -> tuple["Progress", str | None]:
        if plan != self.next_round() or not verified_battle_end or captain != plan.captain:
            raise ValueError("Round, captain or battle end not verified")
        if observed != plan.expected_rings:
            raise ValueError("Observed task rings do not match the planned round")
        leads = [0 if old == 10 and new == 1 else count
                 for old, new, count in zip(self.rings, observed, self.leads)]
        index = 0 if captain == "A" else 1
        leads[index] += 1
        reward = captain if observed[index] == 10 and leads[index] >= 6 else None
        return replace(self, completed=plan.number, rings=observed, leads=tuple(leads)), reward
