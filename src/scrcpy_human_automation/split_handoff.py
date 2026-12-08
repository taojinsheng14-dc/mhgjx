"""Guarded split-screen handoff sequence; no input is sent by this module."""

from dataclasses import dataclass
from enum import Enum, auto
import re
import time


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


def run_team_panel_probe(device, source, ocr, stop, log):
    def layout():
        return read_game_panes(device.run("shell", "dumpsys", "activity", "activities").stdout)

    panes = layout()
    if {pane.bounds for pane in panes.values()} != {(0, 0, 1200, 1292), (0, 1316, 1200, 2608)}:
        raise ValueError("目前仅测试已校准的等比分屏")

    def observe():
        if stop.is_set():
            raise InterruptedError("用户停止")
        frame = source.latest(max_age=0.35)
        crops = crop_game_panes(frame.image, panes)
        rows = {role: ocr(crop)[0] or [] for role, crop in crops.items()}
        return rows, frame.captured_at

    def panel(rows, role):
        return any(text == "队伍列表" and 450 < box[0][0] < 660 and 300 < box[0][1] < 420
                   for box, text, _ in rows[role])

    def entry(rows, role):
        return any(text == "组队" and 790 < box[0][0] < 900 and 1100 < box[0][1] < 1210
                   for box, text, _ in rows[role])

    def tap(role, x, y):
        if stop.is_set() or layout() != panes or stop.is_set():
            raise InterruptedError("测试停止或分屏身份变化")
        device.tap(*panes[role].point(x, y))
        return time.monotonic()

    def confirm(role, opened, sent_at):
        other = "B" if role == "A" else "A"
        for _ in range(3):
            if stop.wait(0.3):
                raise InterruptedError("用户停止")
            rows, frame_at = observe()
            if frame_at >= sent_at and panel(rows, role) == opened and not panel(rows, other):
                if opened or entry(rows, role):
                    return rows
        raise TimeoutError(f"{role} 队伍面板未确认{'打开' if opened else '关闭'}，不补点")

    for role in ("A", "B"):
        rows, _ = observe()
        for key in ("A", "B"):
            if panel(rows, key) or not entry(rows, key) or any(
                text == "系统消息" or "是否接受" in text or "指定为队长" in text or re.search(r"第\s*\d+\s*回合", text)
                for _, text, _ in rows[key]
            ):
                raise ValueError(f"{key} 未确认在可测试主画面，未点击")
        confirm(role, True, tap(role, 857, 1138))
        log(f"分屏测试 {role}：队伍面板已打开，另一屏未打开")
        confirm(role, False, tap(role, 1073, 353))
        log(f"分屏测试 {role}：队伍面板已关闭")
    log("分屏测试通过：上下屏均已开关队伍面板")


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
