"""One live split-screen round, starting from an already accepted quest."""

import re
import random
import time
from dataclasses import dataclass

from .humanizer import RelativeRegion
from .split_ghost_plan import read_ring
from .split_ghost_checkpoint import Checkpoint
from .split_handoff import crop_game_panes, read_game_panes
from .vision import TemplateMatcher


@dataclass(frozen=True)
class RoundEvidence:
    captain: str
    rings: tuple[int, int]


def record_round_evidence(checkpoint, evidence):
    plan = checkpoint.progress.next_round()
    if plan is None or checkpoint.phase != "battle":
        raise ValueError("没有已标记进战的当前场次，不记账")
    progress, reward = checkpoint.progress.record_completed(
        plan, observed=evidence.rings, captain=evidence.captain, verified_battle_end=True)
    return Checkpoint(progress), reward, progress.next_round()


def has_normal_task_hud(records):
    return any(t.strip() == "任务" and float(c) >= .60 for _, t, c in records)


def route_row(rows, ring):
    headings = [box for box, text, conf in rows if text.strip() in ("捉鬼", "抓鬼") and float(conf) >= .55]
    if len(headings) != 1:
        return None
    top = headings[0][0][1]
    task = sorted(((box[0][1], box, text) for box, text, _ in rows if top < box[0][1] < top + 125),
                  key=lambda row: row[0])
    title = next((i for i, (y, box, t) in enumerate(task)
                  if read_ring(t) == ring or any(
                      abs(other_y - y) <= 8 and other[0][0] > box[0][0]
                      and read_ring(t + suffix) == ring for other_y, other, suffix in task)), None)
    if title is None:
        return None
    for y, box, text in task[title + 1:]:
        text = re.sub(r"\s+", "", text)
        if any(word in text for word in ("师门", "神器", "梦幻境", "师父")):
            break
        if text.startswith("去"):
            for other_y, other, suffix in task[title + 1:]:
                if abs(other_y - y) <= 8 and 0 <= other[0][0] - max(p[0] for p in box) <= 22:
                    text += re.sub(r"\s+", "", suffix)
            if re.search(r"\d{1,3}[,，、.]?\d{1,3}(?:附近|处)", text):
                return box, text
    return None


def run_split_combat(device, source, ocr, stop, log, templates, captain, *,
                     expected_rings=None, on_phase=None, resume_accepted=False):
    import cv2

    names = {"eye": "split_eye.png", "fight": "split_ghost_fight.png", "round": "split_battle_round.png"}
    for name in names.values():
        if not (templates / name).is_file():
            raise FileNotFoundError(f"缺少本机分屏模板 {name}；未点击")
    def layout():
        return read_game_panes(device.run("shell", "dumpsys", "activity", "activities").stdout)

    panes = layout()
    if (panes["A"].bounds, panes["B"].bounds) != ((0, 1316, 1200, 2608), (0, 0, 1200, 1292)):
        raise ValueError("不是已校准的上下分屏")
    matcher = TemplateMatcher(device)
    anchor = {"eye": (.35, .73, .96, .91), "fight": (.62, .55, .98, .91), "round": (.30, .04, .72, .18)}

    def latest_panes():
        if stop.is_set():
            raise InterruptedError("用户停止")
        snapshot = source.latest(max_age=.35)
        return snapshot.captured_at, crop_game_panes(snapshot.image, panes)

    def frame():
        return latest_panes()[1][captain]

    def match(image, key):
        return matcher.find_template(templates / names[key], .90, image,
                                     search_region=RelativeRegion.from_ltrb(*anchor[key]))

    def tap(x, y):
        if stop.is_set() or layout() != panes or stop.is_set():
            raise InterruptedError("停止或双屏布局变化")
        device.tap(*panes[captain].point(x, y))

    def tap_match(found):
        x, y, r, b = found.pixel_box
        tap((x + r) // 2, (y + b) // 2)

    def rows(image):
        return crop_rows(image, (870, 215, 1170, 850), 2)

    def crop_rows(image, bounds, scale=1):
        x, y, right, bottom = bounds
        crop = image[y:bottom, x:right]
        if scale != 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale)
        found, _ = ocr(crop)
        return [([(q[0] / scale, q[1] / scale) for q in box], text, confidence)
                for box, text, confidence in found or []]

    def choose(records, names, area=lambda pt: True):
        hits = [b for b, t, _ in records if t.strip() in names and area(b[0])]
        if len(hits) != 1:
            raise ValueError(f"未确认唯一选项 {names}，不点击")
        return hits[0]

    def tap_box(box, origin=(0, 0), dy=0):
        tap(origin[0] + int(sum(q[0] for q in box) / 4),
            origin[1] + int(sum(q[1] for q in box) / 4) + dy)

    def activity_open(image):
        return any("每日活动" in t for _, t, _ in crop_rows(image, (480, 310, 740, 382), 2))

    def task_ring(records):
        return read_ring(" ".join(t for _, t, _ in records))

    def wait(label, seconds, predicate):
        deadline = time.monotonic() + seconds
        while not stop.is_set() and time.monotonic() < deadline:
            result = predicate(frame())
            if result:
                return result
            stop.wait(.4)
        if stop.is_set():
            raise InterruptedError("用户停止")
        raise TimeoutError(f"未确认{label}，暂停，不补点")

    def team_panel(im):
        return any(t.strip() == "队伍列表" for _, t, _ in crop_rows(im, (470, 305, 740, 390), 2))

    def current_rings(*, fresh=False):
        image = matcher.screenshot() if fresh else source.latest(max_age=.35).image
        all_panes = crop_game_panes(image, panes)
        return {role: task_ring(rows(im)) for role, im in all_panes.items()}

    def verify_rings():
        deadline = time.monotonic() + 12
        observed = {"A": None, "B": None}
        while not stop.is_set() and time.monotonic() < deadline:
            observed = current_rings(fresh=True)
            if all(v is not None for v in observed.values()):
                if expected_rings is None or (observed["A"], observed["B"]) == expected_rings:
                    return observed
            stop.wait(.35)
        return observed

    image = frame()
    if resume_accepted and expected_rings is not None:
        image = crop_game_panes(matcher.screenshot(), panes)[captain]
        expected = expected_rings[0 if captain == "A" else 1]
        if task_ring(rows(image)) == expected and any(
                "帮我捉回来" in text for _, text, _ in crop_rows(image, (80, 980, 1120, 1160), 2)):
            tap(600, 1050)
            log("分屏接续：已清理上次领取留下的钟馗对话")
            stop.wait(.4)
            image = frame()
    if not team_panel(image):
        origin = (700, 980)
        try:
            box = choose(crop_rows(image, (700, 980, 1160, 1220), 2), ("组队",),
                         lambda q: 80 < q[0] < 250 and 140 < q[1] < 205)
        except ValueError:
            image = crop_game_panes(matcher.screenshot(), panes)[captain]
            origin = (0, 0)
            box = choose(crop_rows(image, (0, 0, 1200, 1292)), ("组队",),
                         lambda q: 780 < q[0] < 925 and 1100 < q[1] < 1200)
        tap_box(box, origin, dy=-27)
        wait("队伍面板", 8, team_panel)
    panel_image = frame()
    roster = crop_rows(panel_image, (105, 320, 1090, 915), 2)
    expected = {"A": "一宝快乐起飞", "B": "小定成"}[captain]
    if not team_panel(panel_image) or not any(
            expected in t and 20 < box[0][0] < 145 and 390 < box[0][1] < 465 for box, t, _ in roster):
        raise ValueError("未核对到所选角色在队长位")
    tap(1073, 353)
    wait("队伍面板关闭", 8, lambda im: not team_panel(im))
    rings = verify_rings() if resume_accepted else current_rings()
    if resume_accepted and (expected_rings is None or (rings["A"], rings["B"]) != expected_rings):
        raise ValueError(f"实机环数 {rings} 未匹配已接断点，未重新领取")
    if not resume_accepted and expected_rings is not None and any(ring is not None for ring in rings.values()):
        raise ValueError("连续测试起场时已有任务；不重新领取，也不把旧任务记入排班")
    if all(ring is None for ring in rings.values()):
        image = frame()
        # Require two independent captures, not a specific unrelated quest title.
        for _ in range(2):
            for role, pane in crop_game_panes(matcher.screenshot(), panes).items():
                panel = rows(pane)
                if (not has_normal_task_hud(panel) or match(pane, "round")
                        or not any("任务" in t and t.strip() != "任务" for _, t, _ in panel)
                        or task_ring(panel) is not None
                        or any("抓鬼" in t or "捉鬼" in t for _, t, _ in panel)):
                    raise ValueError(f"{role} 任务栏未确认无抓鬼任务，不重复领取")
        image = frame()
        box = choose(crop_rows(image, (330, 65, 535, 184), 2), ("活动",))
        tap_box(box, (330, 65), dy=-16)
        wait("每日活动", 8, activity_open)
        image = frame()
        tap_box(choose(crop_rows(image, (145, 423, 290, 507), 2), ("日常活动",)), (145, 423))
        aliases = ("钟道捉鬼", "钟馗捉鬼", "钟馗抓鬼", "钟道抓鬼")

        def participation(im):
            cards = crop_rows(im, (400, 438, 1060, 850), 2)
            matches = [b for b, t, _ in cards if t.strip() in aliases]
            if len(matches) != 1:
                return None
            x, y = matches[0][0]
            matches = [b for b, t, _ in cards if t.strip() == "参加"
                       and 100 < b[0][0] - x < 245 and abs(b[0][1] - y) < 22]
            return matches[0] if len(matches) == 1 else None

        tap_box(wait("钟馗活动卡的参加按钮", 8, participation), (400, 438))
        log("分屏单只：已点钟馗参加")
        close_at = time.monotonic() + random.uniform(9.5, 11.5)
        close_sent = False

        def accept(im):
            nonlocal close_sent
            records = crop_rows(im, (640, 780, 1170, 1120), 2)
            hits = [b for b, t, _ in records if "好的" in t and "我帮你" in t]
            if len(hits) == 1:
                return hits[0]
            if not close_sent and time.monotonic() >= close_at and activity_open(im):
                close_sent = True
                tap(1076, 354)
            return None

        option = wait("钟馗领取选项", 120, accept)
        if on_phase is not None:
            on_phase("preparing")
        tap_box(option, (640, 780))
        image = frame()
        if any("帮我捉回来" in text for _, text, _ in crop_rows(image, (80, 980, 1120, 1160), 2)):
            tap(600, 1050)
        if activity_open(frame()):
            tap(1076, 354)
            wait("活动窗关闭", 8, lambda im: not activity_open(im))
        wait("队长的新任务环数", 12, lambda im: task_ring(rows(im)))
        rings = verify_rings()
    if any(ring is None for ring in rings.values()):
        raise ValueError(f"未确认双方任务环数：{rings}，不继续")
    if expected_rings is not None and (rings["A"], rings["B"]) != expected_rings:
        raise ValueError(f"两号实际环数 {rings} 与计划 {expected_rings} 不同，不开眼、不计数")
    if on_phase is not None:
        on_phase("accepted")
    log(f"分屏两号任务环数：{rings}")
    records = wait("当前抓鬼环数", 8, lambda im: (r if task_ring(r := rows(im)) else None))
    ring = task_ring(records)
    route = route_row(records, ring)
    if not route:
        fresh = crop_game_panes(matcher.screenshot(), panes)[captain]
        fresh_rows = rows(fresh)
        if task_ring(fresh_rows) == ring:
            route = route_row(fresh_rows, ring)
    if not route:
        raise ValueError("未定位抓鬼任务正文，不点其他任务")
    log(f"分屏单只：{captain} 第 {ring} 只")
    if "附近" in route[1]:
        image = frame()
        if not match(image, "eye"):
            dialog = ocr(image[980:1160])[0] or []
            if any("帮我捉回来" in text for _, text, _ in dialog):
                tap(600, 1050)
                log("分屏单只：已清理钟馗领任务对话")
        tap_match(wait("天眼图标", 5, lambda im: match(im, "eye")))
        def opened(im):
            r = rows(im)
            line = route_row(r, ring) if task_ring(r) == ring else None
            return line if line and ("处抓" in line[1] or
                            ("处" in line[1] and "附近" not in line[1])) else None
        route = wait("开眼后的同一条任务", 12, opened)
    elif "处" not in route[1]:
        raise ValueError("无法判断是否开眼")
    box, _ = route
    tap(870 + int(sum(q[0] for q in box) / 4), 215 + int(sum(q[1] for q in box) / 4))
    tap_match(wait("抓鬼战斗按钮", 240, lambda im: match(im, "fight")))
    wait("进入回合战斗", 30, lambda im: match(im, "round"))
    if on_phase is not None:
        on_phase("battle")
    log("分屏单只：已确认进入战斗")

    misses, last_frame = 0, -1
    deadline = time.monotonic() + 240
    while not stop.is_set() and time.monotonic() < deadline:
        captured_at, images = latest_panes()
        if captured_at > last_frame:
            last_frame = captured_at
            clear = True
            for im in images.values():
                records = rows(im)
                if (match(im, "round") or not has_normal_task_hud(records)
                        or any("抓鬼" in t or "捉鬼" in t for _, t, _ in records)):
                    clear = False
                    break
            misses = misses + 1 if clear else 0
            if misses >= 2:
                if layout() != panes:
                    raise InterruptedError("结算时分屏绑定变化，不记录结果")
                evidence = RoundEvidence(captain, (rings["A"], rings["B"]))
                log(f"分屏单只结束：两屏均确认退出回合且抓鬼任务消失；队长={captain}，接取环数={evidence.rings}")
                return evidence
        stop.wait(.4)
    if stop.is_set():
        raise InterruptedError("用户停止")
    raise TimeoutError("未确认两屏退出回合且原抓鬼任务消失，暂停，不计数")


def run_split_captain_block(device, source, ocr, stop, log, templates, path, *, verified_fresh):
    from .split_ghost_plan import Progress

    checkpoint = Checkpoint.load(path) if path.is_file() else Checkpoint(Progress.fresh(verified=verified_fresh))
    if checkpoint.phase != "ready":
        raise ValueError(f"已有未结算断点（{checkpoint.phase}），不重新开轮")
    first = checkpoint.progress.next_round()
    if first is None:
        return
    if first.captain != "A" or first.skip_accept is not None:
        log("到达换队边界，自动换队尚未接入；不点击")
        return
    while not stop.is_set():
        plan = checkpoint.progress.next_round()
        if plan is None or plan.captain != first.captain or plan.skip_accept is not None:
            log(f"已停在下一场排班边界：{plan}；未自动换队")
            return
        def save_phase(phase):
            nonlocal checkpoint
            candidate = Checkpoint(checkpoint.progress, phase)
            candidate.save(path)
            checkpoint = candidate
        log(f"分屏连测：第 {plan.number} 场，A 带队，预期两号环数 {plan.expected_rings}")
        evidence = run_split_combat(device, source, ocr, stop, log, templates, plan.captain,
                                    expected_rings=plan.expected_rings, on_phase=save_phase)
        candidate, _, following = record_round_evidence(checkpoint, evidence)
        candidate.save(path)
        checkpoint = candidate
        log(f"分屏已记账：完成 {checkpoint.progress.completed} 场，带队 {checkpoint.progress.leads}；下一场 {following}")
