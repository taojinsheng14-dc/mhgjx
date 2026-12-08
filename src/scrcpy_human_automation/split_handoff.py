"""Guarded split-screen handoff sequence; no input is sent by this module."""

from dataclasses import dataclass
from enum import Enum, auto
import re


@dataclass(frozen=True)
class Pane:
    user: int
    package: str
    bounds: tuple[int, int, int, int]

    def point(self, x: int, y: int) -> tuple[int, int]:
        left, top, right, bottom = self.bounds
        if not (0 <= x < right - left and 0 <= y < bottom - top):
            raise ValueError("Point outside the bound game pane")
        return left + x, top + y


def read_game_panes(report: str) -> dict[str, Pane]:
    panes = set()
    current = None
    for line in report.splitlines():
        if "topResumedActivity=" in line:
            current = re.search(r"\bu(\d+) (com\.netease\.mhxy(?:htb|zxqy))/", line)
        elif current and "CurrentConfiguration=" in line:
            bounds = re.search(r"mBounds=Rect\((\d+), (\d+) - (\d+), (\d+)\)", line)
            if bounds and "mInSplitScreen=true" in line:
                panes.add(Pane(int(current[1]), current[2], tuple(map(int, bounds.groups()))))
            current = None
    if len(panes) != 2:
        raise ValueError("Expected exactly two split-screen game panes")
    upper, lower = sorted(panes, key=lambda pane: pane.bounds[1])
    if (upper.bounds[0] != lower.bounds[0] or upper.bounds[2] != lower.bounds[2]
            or upper.bounds[1] >= upper.bounds[3] or lower.bounds[1] >= lower.bounds[3]
            or upper.bounds[0] >= upper.bounds[2] or upper.bounds[3] > lower.bounds[1]
            or (upper.user, upper.package) == (lower.user, lower.package)):
        raise ValueError("Expected distinct, non-overlapping top and bottom game panes")
    return {"A": lower, "B": upper}


def crop_game_panes(frame, panes: dict[str, Pane]) -> dict:
    height, width = frame.shape[:2]
    crops = {}
    for role, pane in panes.items():
        left, top, right, bottom = pane.bounds
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Video frame does not match split-screen bounds")
        crops[role] = frame[top:bottom, left:right]
    return crops


class Action(Enum):
    TRANSFER = auto()
    ACCEPT_LEADER = auto()
    LEAVE = auto()
    ACCEPT_QUEST = auto()
    INVITE = auto()
    ACCEPT_INVITE = auto()


@dataclass(frozen=True)
class Observation:
    layout_ok: bool
    a_at_zhongkui: bool = False
    a_leads_a_and_b: bool = False
    b_transfer_prompt_from_a: bool = False
    b_leads_a_and_b: bool = False
    a_out_b_ready_to_accept: bool = False
    b_new_quest_confirmed: bool = False
    a_invite_from_b: bool = False
    both_idle: bool = False


class Handoff:
    """One test handoff. A sent action cannot be retried on an unchanged frame."""

    CHECKS = (
        ("a_at_zhongkui", "a_leads_a_and_b", "both_idle"),
        ("b_transfer_prompt_from_a",),
        ("b_leads_a_and_b",),
        ("a_out_b_ready_to_accept",),
        ("b_new_quest_confirmed",),
        ("a_invite_from_b",),
        ("b_leads_a_and_b",),
    )
    ACTIONS = tuple(Action)

    def __init__(self):
        self.phase = 0
        self.last_frame = -1

    def observe(self, frame_id: int, state: Observation) -> tuple[str, Action] | None:
        if frame_id <= self.last_frame or not state.layout_ok or self.complete:
            return None
        self.last_frame = frame_id
        if not all(getattr(state, field) for field in self.CHECKS[self.phase]):
            return None
        phase = self.phase
        self.phase += 1
        if phase == len(self.ACTIONS):
            return None
        action = self.ACTIONS[phase]
        return ("A" if action in {Action.TRANSFER, Action.LEAVE, Action.ACCEPT_INVITE} else "B", action)

    @property
    def complete(self) -> bool:
        return self.phase == len(self.CHECKS)
