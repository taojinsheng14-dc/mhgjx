"""One live split-screen round, starting from an already accepted quest."""

import re
import time

from .humanizer import RelativeRegion
from .split_ghost_plan import read_ring
from .split_handoff import crop_game_panes, read_game_panes
from .vision import TemplateMatcher


def route_row(rows, ring):
    headings = [box for box, text, conf in rows if text.strip() in ("捉鬼", "抓鬼") and float(conf) >= .60]
    if len(headings) != 1:
        return None
    top = headings[0][0][1]
    task = sorted(((box[0][1], box, text) for box, text, _ in rows if top < box[0][1] < top + 125),
                  key=lambda row: row[0])
    title = next((i for i, (_, _, t) in enumerate(task) if read_ring(t) == ring), None)
    if title is None:
        return None
    for _, box, text in task[title + 1:]:
        text = re.sub(r"\s+", "", text)
        if any(word in text for word in ("师门", "神器", "梦幻境", "师父")):
            break
        if text.startswith("去") and re.search(r"\d{1,3}[,，、.]?\d{1,3}(?:附近|处)", text):
            return box, text
    return None


def run_split_combat(device, source, ocr, stop, log, templates, captain):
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

    def frame():
        if stop.is_set():
            raise InterruptedError("用户停止")
        return crop_game_panes(source.latest(max_age=.35).image, panes)[captain]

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
        return ocr(image[215:850, 870:1150])[0] or []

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

    image = frame()
    full = ocr(image)[0] or []
    expected = {"A": "一宝快乐起飞", "B": "小定成"}[captain]
    if not any(t == "队伍列表" for _, t, _ in full) or not any(
            expected in t and 125 < box[0][0] < 250 and 710 < box[0][1] < 785 for box, t, _ in full):
        raise ValueError("请先打开所选队长的队伍面板；未核对到本机绑定角色在队长位")
    tap(1073, 353)
    records = wait("当前抓鬼环数", 8, lambda im: (r if task_ring(r := rows(im)) else None))
    ring = task_ring(records)
    route = route_row(records, ring)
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
    log("分屏单只：已确认进入战斗")

    misses = 0
    def settled(im):
        nonlocal misses
        if match(im, "round"):
            misses = 0
            return False
        records = rows(im)
        if task_ring(records) is not None or not any(t.strip() == "任务" and float(c) >= .60 for _, t, c in records):
            misses = 0
            return False
        misses += 1
        return misses >= 2

    wait("退出回合且原抓鬼任务消失", 240, settled)
    log(f"分屏单只结束：{captain} 第 {ring} 只；不自动接下一只或换队")
