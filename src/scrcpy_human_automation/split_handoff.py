"""Guarded split-screen handoff sequence; no input is sent by this module."""

from dataclasses import dataclass
from enum import Enum, auto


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
