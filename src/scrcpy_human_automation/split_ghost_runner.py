"""Split-screen run loop; UI evidence and inputs are supplied by an adapter."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .split_ghost_checkpoint import Checkpoint, Resume
from .split_ghost_plan import RoundPlan


@dataclass(frozen=True)
class State:
    captain: str | None
    rings: tuple[int, int] | None
    in_battle: bool = False
    result_confirmed: bool = False
    blocked: bool = False


class Game(Protocol):
    def observe(self, plan: RoundPlan) -> State: ...
    def prepare(self, plan: RoundPlan) -> None: ...
    def enter_battle(self, plan: RoundPlan) -> None: ...
    def wait_for_result(self, plan: RoundPlan) -> None: ...


def run_split_ghosts(game: Game, path: Path, checkpoint: Checkpoint, stop, log, *, alert=None):
    """Resume only from confirmed evidence; mutating calls are never blindly retried."""
    while not stop.is_set():
        plan = checkpoint.progress.next_round()
        if plan is None:
            log("双屏排班已跑完，不自动重置")
            return checkpoint
        try:
            state = game.observe(plan)
            action = checkpoint.decide(
                captain=state.captain, rings=state.rings, in_battle=state.in_battle,
                result_confirmed=state.result_confirmed, blocked=state.blocked)
            if stop.is_set():
                return checkpoint
            if action is Resume.NEXT_ROUND:
                log(f"第 {plan.number} 场：目标队长 {plan.captain}，跳过接取={plan.skip_accept}")
                game.prepare(plan)
                state = game.observe(plan)
                if (state.blocked or state.in_battle or state.result_confirmed
                        or state.rings != plan.expected_rings or state.captain != plan.captain):
                    raise ValueError("接取后未确认预期环数和队长，不继续点击")
                checkpoint = Checkpoint(checkpoint.progress, "accepted")
            elif action is Resume.RESUME_TASK:
                game.enter_battle(plan)
                state = game.observe(plan)
                if state.blocked or not state.in_battle or state.captain != plan.captain or state.rings != plan.expected_rings:
                    raise ValueError("进战未确认，不补点")
                checkpoint = Checkpoint(checkpoint.progress, "battle")
            elif action is Resume.WAIT_BATTLE:
                if checkpoint.phase != "battle":
                    checkpoint = Checkpoint(checkpoint.progress, "battle")
                    checkpoint.save(path)
                game.wait_for_result(plan)
                state = game.observe(plan)
                if state.blocked or state.in_battle or not state.result_confirmed:
                    raise ValueError("战斗结算未确认，不增加计数")
                continue
            elif action is Resume.RECORD_RESULT:
                progress, reward = checkpoint.progress.record_completed(
                    plan, observed=state.rings, captain=state.captain, verified_battle_end=True)
                checkpoint = Checkpoint(progress)
                log(f"确认第 {plan.number} 场结束；环数={progress.rings} 带队={progress.leads} 奖励条件={reward}")
            else:
                raise ValueError("当前状态与断点不符，不重新接任务或换队")
            checkpoint.save(path)
        except (TimeoutError, ValueError, OSError) as exc:
            log(f"双屏流程暂停：{exc}")
            if alert is not None:
                alert()
            return checkpoint
    return checkpoint
