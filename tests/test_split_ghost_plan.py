import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scrcpy_human_automation.split_ghost_plan import Progress, read_ring
from scrcpy_human_automation.split_ghost_checkpoint import Checkpoint, Resume


class SplitGhostPlanTests(unittest.TestCase):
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
