import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scrcpy_human_automation.split_handoff import Action, Handoff, Observation, crop_game_panes, invite_matches, read_game_panes


class SplitHandoffTests(unittest.TestCase):
    def test_invite_can_wrap_but_must_name_the_expected_player(self):
        rows = [(None, "小定成（129级）邀请你"), (None, "加入他们的队伍，你是否接受？"), (None, "接受")]
        self.assertTrue(invite_matches(rows, "小定成"))
        self.assertFalse(invite_matches(rows, "其他人"))

    def test_panes_and_local_click_coordinates(self):
        report = """topResumedActivity=ActivityRecord{x u0 com.netease.mhxyzxqy/Game}
CurrentConfiguration={mBounds=Rect(0, 1316 - 1200, 2608) mInSplitScreen=true}
topResumedActivity=ActivityRecord{y u999 com.netease.mhxyhtb/Game}
CurrentConfiguration={mBounds=Rect(0, 0 - 1200, 1292) mInSplitScreen=true}
"""
        panes = read_game_panes(report)
        self.assertEqual(panes["A"].point(1073, 353), (1073, 1669))
        self.assertEqual(panes["B"].point(1073, 353), (1073, 353))
        with self.assertRaises(ValueError):
            panes["B"].point(1073, 1316)
        self.assertEqual(crop_game_panes(np.zeros((2608, 1200)), panes)["A"].shape, (1292, 1200))
        with self.assertRaises(ValueError):
            crop_game_panes(np.zeros((1200, 2608)), panes)
        with self.assertRaises(ValueError):
            read_game_panes(report.replace("mInSplitScreen=true", "mInSplitScreen=false"))

    def test_order_and_stop_after_rejoin(self):
        state = Handoff()
        observations = (
            (dict(a_at_zhongkui=True, a_leads_a_and_b=True, both_idle=True), ("A", Action.TRANSFER)),
            (dict(b_transfer_prompt_from_a=True), ("B", Action.ACCEPT_LEADER)),
            (dict(b_leads_a_and_b=True), ("A", Action.LEAVE)),
            (dict(a_out_b_ready_to_accept=True), ("B", Action.ACCEPT_QUEST)),
            (dict(b_new_quest_confirmed=True), ("B", Action.INVITE)),
            (dict(a_invite_from_b=True), ("A", Action.ACCEPT_INVITE)),
            (dict(b_leads_a_and_b=True), None),
        )
        for frame, (evidence, result) in enumerate(observations):
            snapshot = Observation(True, **evidence)
            self.assertEqual(state.observe(frame, snapshot), result)
            self.assertIsNone(state.observe(frame, snapshot))
        self.assertTrue(state.complete)
        self.assertIsNone(state.observe(99, Observation(True, a_at_zhongkui=True)))

    def test_never_leaves_before_transfer_is_verified(self):
        state = Handoff()
        ready = dict(a_at_zhongkui=True, a_leads_a_and_b=True, both_idle=True)
        self.assertIsNone(state.observe(0, Observation(False, **ready)))
        state.observe(1, Observation(True, **ready))
        state.observe(2, Observation(True, b_transfer_prompt_from_a=True))
        self.assertIsNone(state.observe(3, Observation(True, a_out_b_ready_to_accept=True)))
        self.assertEqual(state.observe(4, Observation(True, b_leads_a_and_b=True)), ("A", Action.LEAVE))
