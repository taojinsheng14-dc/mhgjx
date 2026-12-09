from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scrcpy_human_automation.split_ghost_checkpoint import Checkpoint
from scrcpy_human_automation.split_ghost_plan import Progress
from scrcpy_human_automation.split_ghost_runner import State, run_split_ghosts


class Simulation:
    def __init__(self):
        self.state = State("A", (0, 0))
        self.prepared = []
        self.fail = False

    def observe(self, plan):
        if self.state.result_confirmed and len(self.prepared) < plan.number:
            self.state = State(self.state.captain, self.state.rings)
        return self.state

    def prepare(self, plan):
        self.prepared.append(plan)
        self.state = State(plan.captain, plan.expected_rings)

    def enter_battle(self, plan):
        self.state = State(plan.captain, plan.expected_rings, in_battle=True)

    def wait_for_result(self, plan):
        if self.fail:
            raise TimeoutError("no result")
        self.state = State(plan.captain, plan.expected_rings, result_confirmed=True)


class SplitRunnerTests(unittest.TestCase):
    def test_timeout_resumes_current_battle_and_finishes_schedule(self):
        game = Simulation()
        game.fail = True
        logs = []
        with TemporaryDirectory() as temp:
            path = Path(temp) / "state.json"
            initial = Checkpoint(Progress.fresh(verified=True))
            paused = run_split_ghosts(game, path, initial, Event(), logs.append)
            self.assertEqual(paused.progress.completed, 0)
            self.assertEqual(Checkpoint.load(path).phase, "battle")
            game.fail = False
            done = run_split_ghosts(game, path, Checkpoint.load(path), Event(), logs.append)
        self.assertEqual(done.progress.completed, 30)
        self.assertEqual([round.number for round in game.prepared], list(range(1, 31)))
