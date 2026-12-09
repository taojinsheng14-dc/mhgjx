import sys
import unittest
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scrcpy_human_automation.split_ghost_plan import Progress, read_ring
from scrcpy_human_automation.split_ghost_checkpoint import Checkpoint, Resume
from scrcpy_human_automation.split_ghost_combat import RoundEvidence, record_round_evidence, route_row, run_split_captain_block


class SplitGhostPlanTests(unittest.TestCase):
    def test_live_block_stops_at_first_swap_and_recovers_no_duplicate(self):
        def play(*args, expected_rings, on_phase):
            for phase in ("preparing", "accepted", "battle"):
                on_phase(phase)
            return RoundEvidence("A", expected_rings)
        with TemporaryDirectory() as tmp, patch(
            "scrcpy_human_automation.split_ghost_combat.run_split_combat", side_effect=play
        ) as play_mock:
            path = Path(tmp) / "progress.json"
            for _ in range(2):
                run_split_captain_block(None, None, None, Event(), lambda _: None, path.parent, path,
                                        verified_fresh=True)
            self.assertEqual(play_mock.call_count, 4)
            self.assertEqual(Checkpoint.load(path).progress.completed, 4)
            self.assertEqual(Checkpoint.load(path).progress.next_round().captain, "B")

    def test_live_settlement_preserves_swap_boundary(self):
        progress = Progress(3, (3, 3), (3, 0))
        waiting = Checkpoint(progress, "battle")
        result, reward, following = record_round_evidence(waiting, RoundEvidence("A", (4, 4)))
        self.assertIsNone(reward)
        self.assertEqual((following.number, following.captain, following.skip_accept), (5, "B", "A"))
        with self.assertRaises(ValueError):
            record_round_evidence(result, RoundEvidence("A", (4, 4)))
        with self.assertRaises(ValueError):
            record_round_evidence(waiting, RoundEvidence("A", (4, 3)))

    def test_route_with_string_confidence_and_split_suffix(self):
        def box(x, y, width):
            return [(x, y), (x + width, y), (x + width, y + 12), (x, y + 12)]
        target = box(20, 95, 109)
        rows = [(box(20, 50, 25), "捉鬼", ".95"),
                (box(20, 75, 100), "钟道抓鬼（第1个）", ".91"),
                (target, "去长寿村124,57", ".89"),
                (box(132, 94, 30), "处抓", ".88")]
        self.assertEqual(route_row(rows, 1), (target, "去长寿村124,57处抓"))
        rows[1:2] = [(box(20, 75, 50), "钟道抓鬼", ".91"),
                     (box(72, 76, 52), "（第1个）", ".91")]
        self.assertEqual(route_row(rows, 1), (target, "去长寿村124,57处抓"))

    def test_restart_preserves_pending_battle_and_requires_result(self):
        original = Checkpoint(Progress.fresh(verified=True), "battle")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            original.save(path)
            loaded = Checkpoint.load(path)
        self.assertEqual(original, loaded)
        self.assertEqual(loaded.decide(captain="A", rings=(1, 1), in_battle=True), Resume.WAIT_BATTLE)
        self.assertEqual(loaded.decide(captain="A", rings=(1, 1), in_battle=False), Resume.VERIFY_REQUIRED)
        self.assertEqual(loaded.decide(captain="A", rings=(1, 1), in_battle=False, result_confirmed=True), Resume.RECORD_RESULT)
        self.assertEqual(loaded.decide(captain="B", rings=(1, 1), in_battle=True), Resume.VERIFY_REQUIRED)

    def test_schedule_and_rewards(self):
        progress = Progress.fresh(verified=True)
        rewards = []
        for n in range(1, 31):
            plan = progress.next_round()
            self.assertEqual(plan.number, n)
            progress, reward = progress.record_completed(
                plan, observed=plan.expected_rings, captain=plan.captain, verified_battle_end=True)
            if reward:
                rewards.append((n, reward))
        self.assertEqual(rewards, [(10, "B"), (12, "A"), (20, "B"), (24, "A"), (30, "B")])
        self.assertIsNone(progress.next_round())

    def test_rejects_unknown_or_duplicate_progress(self):
        with self.assertRaises(ValueError):
            Progress.fresh(verified=False)
        progress = Progress.fresh(verified=True)
        plan = progress.next_round()
        for rings, ended in [((0, 1), True), ((1, 1), False)]:
            with self.assertRaises(ValueError):
                progress.record_completed(plan, observed=rings, captain="A", verified_battle_end=ended)
        progress, _ = progress.record_completed(plan, observed=(1, 1), captain="A", verified_battle_end=True)
        with self.assertRaises(ValueError):
            progress.record_completed(plan, observed=(1, 1), captain="A", verified_battle_end=True)

    def test_ring_rejects_unrelated_or_conflicting_text(self):
        self.assertEqual(read_ring("钟道抓鬼（第10个）"), 10)
        self.assertIsNone(read_ring("师门任务第1个"))
        self.assertIsNone(read_ring("抓鬼第1个 抓鬼第2个"))
