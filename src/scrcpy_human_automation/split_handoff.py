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


def invite_matches(rows, name):
    text = re.sub(r"\s+", "", "".join(text for _, text in rows))
    return (name in text and "邀请" in text and "加入" in text
            and "队伍" in text and "接受" in text)


def run_handoff_probe(device, source, ocr, stop, log, *, skip_quest=False):
    """One calibrated A (lower) to B (upper) test; never enters combat."""
    import cv2

    def layout():
        return read_game_panes(device.run("shell", "dumpsys", "activity", "activities").stdout)

    panes = layout()
    if (panes["A"].bounds, panes["B"].bounds) != ((0, 1316, 1200, 2608), (0, 0, 1200, 1292)):
        raise ValueError("不是已校准的上下分屏")

    def read(role, roi=None):
        if stop.is_set():
            raise InterruptedError("用户停止")
        frame = crop_game_panes(source.latest(max_age=.35).image, panes)[role]
        if roi:
            x, y, r, b = roi
            records, _ = ocr(cv2.resize(frame[y:b, x:r], None, fx=2, fy=2))
            return [(tuple((int(q[0] / 2) + x, int(q[1] / 2) + y) for q in box), t) for box, t, _ in records or []]
        records, _ = ocr(frame)
        return [(box, t) for box, t, _ in records or []]

    def wait(role, predicate, label, seconds=8, roi=None):
        deadline = time.monotonic() + seconds
        while not stop.is_set() and time.monotonic() < deadline:
            rows = read(role, roi)
            if predicate(rows):
                return rows
            stop.wait(.3)
        raise TimeoutError(f"{role}：未确认{label}，停止、不补点")

    def has(rows, word, area=None):
        return any(word in t and (area is None or area(box[0])) for box, t in rows)

    def tap(role, x, y):
        if stop.is_set() or layout() != panes or stop.is_set():
            raise InterruptedError("停止或分屏状态已改变")
        device.tap(*panes[role].point(x, y))

    def pick(role, rows, labels, area=lambda q: True):
        matches = [box for box, text in rows if text.strip() in labels and area(box[0])]
        if len(matches) != 1:
            raise TimeoutError(f"{role}：找不到唯一按钮 {labels}，未点击")
        tap(role, *(int(sum(q[i] for q in matches[0]) / 4) for i in (0, 1)))

    def quest(rows):
        return any("鬼" in t and re.search(r"第\s*\d+\s*个", t) and box[0][0] > 850 for box, t in rows)

    def leader(rows, name):
        return has(rows, name, lambda q: 125 < q[0] < 250 and 710 < q[1] < 785)

    def team(role):
        rows = read(role)
        if not has(rows, "队伍列表"):
            if not has(rows, "组队", lambda q: 790 < q[0] < 900 and q[1] > 1100):
                raise TimeoutError(f"{role}：未确认组队入口")
            tap(role, 857, 1138)
        return wait(role, lambda r: has(r, "队伍列表"), "队伍列表")

    def attend(role):
        rows = read(role)
        if not has(rows, "每日活动"):
            hits = [box for box, t in rows if t == "活动" and 380 < box[0][0] < 500 and 100 < box[0][1] < 180]
            if len(hits) != 1:
                raise TimeoutError(f"{role}：未确认活动入口")
            box = hits[0]
            tap(role, int(sum(q[0] for q in box) / 4), int(sum(q[1] for q in box) / 4) - 16)
        rows = wait(role, lambda r: has(r, "每日活动"), "每日活动")
        pick(role, rows, ("日常活动",), lambda q: q[0] < 300)
        aliases = ("钟道捉鬼", "钟馗捉鬼", "钟馗抓鬼", "钟道抓鬼")
        rows = wait(role, lambda r: any(t in aliases and 400 < box[0][0] < 850 for box, t in r), "钟馗活动卡")
        cards = [box for box, t in rows if t in aliases and 400 < box[0][0] < 850]
        if len(cards) != 1:
            raise TimeoutError(f"{role}：钟馗活动卡不唯一")
        x, y = cards[0][0]
        pick(role, rows, ("参加",), lambda q: 100 < q[0] - x < 245 and abs(q[1] - y) < 22)

    a, b = "一宝快乐起飞", "小定成"
    initial = {role: read(role) for role in panes}
    if any(has(rows, "是否接受") or has(rows, "系统消息") or any(
            re.search(r"第\s*\d+\s*回合", t) for _, t in rows) for rows in initial.values()):
        raise TimeoutError("请先回到无弹窗的非战斗主画面")
    if not skip_quest and (quest(initial["A"]) or quest(initial["B"])):
        raise TimeoutError("已有抓鬼任务，避免重复领取；可用跳过接任务模式")

    rows = team("A")
    if not leader(rows, a) or not has(rows, b, lambda q: 260 < q[0] and 710 < q[1] < 785):
        raise TimeoutError("未确认下屏一宝快乐起飞带队且小定成在队")
    if not skip_quest:
        tap("A", 1073, 353)
        wait("A", lambda r: not has(r, "队伍列表"), "队伍面板关闭")
        attend("A")
        wait("A", lambda r: has(r, "我帮你"), "钟馗领取对话（A 不领取）", 85)
        rows = read("A")
        if has(rows, "每日活动"):
            tap("A", 1076, 354)
            wait("A", lambda r: not has(r, "每日活动"), "活动窗关闭")

        rows = team("A")
    if not leader(rows, a):
        raise TimeoutError("下屏一宝快乐起飞不是已确认的队长")
    pick("A", rows, (b,), lambda q: 710 < q[1] < 785)
    rows = wait("A", lambda r: has(r, "升为队长"), "转让选项")
    pick("A", rows, ("升为队长",))
    rows = wait("B", lambda r: has(r, "指定为队长"), "队长转让提示")
    pick("B", rows, ("同意",), lambda q: q[1] > 980)
    rows = wait("A", lambda r: has(r, "队伍列表") and leader(r, b), "小定成为队长")
    pick("A", rows, ("离开队伍",))
    wait("A", lambda r: has(r, "离开了队伍"), "A 已退队")
    log("分屏交接：确认 B 成为队长，A 已退队")

    if not skip_quest:
        attend("B")
        rows = wait("B", lambda r: has(r, "我帮你"), "领取选项", 65)
        pick("B", rows, ("好的，我帮你。", "好的，我帮你", "好的,我帮你"), lambda q: q[0] > 650 and q[1] > 550)
        rows = read("B")
        if has(rows, "每日活动"):
            tap("B", 1076, 354)
            wait("B", lambda r: not has(r, "每日活动"), "活动窗关闭")
        wait("B", quest, "B 接到抓鬼任务")
    else:
        log("分屏交接：按测试要求跳过领取")

    tap("B", 1072, 1045)
    for _ in range(12):
        rows = wait("B", lambda r: has(r, "系统消息", lambda q: 500 < q[0] < 600)
                    or has(r, "好友", lambda q: 150 < q[0] < 385 and 340 < q[1] < 430), "好友列表或系统消息")
        if not has(rows, "系统消息", lambda q: 500 < q[0] < 600):
            break
        frame = crop_game_panes(source.latest(max_age=.35).image, panes)["B"]
        color = [int(v) for v in frame[837, 710]]
        if max(color) - min(color) < 6:
            tap("B", 857, 423)
            wait("B", lambda r: not has(r, "系统消息", lambda q: 500 < q[0] < 600), "系统消息关闭")
            tap("B", 1072, 1045)
        else:
            pick("B", rows, ("下一条",))
    else:
        raise TimeoutError("系统消息处理次数到上限")
    if not has(rows, "所有在线好友"):
        pick("B", rows, ("好友",), lambda q: 270 < q[0] < 385 and 340 < q[1] < 395)
        rows = wait("B", lambda r: has(r, "所有在线好友"), "好友分组")
    if not has(rows, "最近组队"):
        pick("B", rows, ("所有在线好友",), lambda q: 150 < q[0] < 430 and 440 < q[1] < 510)
        rows = wait("B", lambda r: has(r, "最近组队"), "最近组队")
    pick("B", rows, ("一键组队", "键组队"), lambda q: 230 < q[0] < 510 and 540 < q[1] < 625)
    rows = wait("A", lambda r: invite_matches(r, b), "来自小定成的组队邀请",
                seconds=10, roi=(650, 910, 1130, 1085))
    pick("A", rows, ("接受",), lambda q: q[0] > 930 and 1000 < q[1] < 1090)
    rows = team("A")
    if not (leader(rows, b) and has(rows, "宝快乐起飞", lambda q: 260 < q[0] and 710 < q[1] < 785)):
        raise TimeoutError("未确认 B 带队且 A 已归队")
    tap("A", 1073, 353)
    wait("A", lambda r: not has(r, "队伍列表"), "队伍面板关闭")
    rows = read("B")
    if has(rows, "最近组队"):
        header_y = next(box[0][1] for box, text in rows if text == "好友")
        tap("B", 1068, 398 if header_y >= 390 else 351)
        wait("B", lambda r: not has(r, "最近组队"), "好友面板关闭")
    log("分屏交接通过：B 带队、A 已归队，停在开眼前")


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
