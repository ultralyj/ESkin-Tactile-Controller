"""CPU-only boundary cases for the v2.2.5 paired replay diagnostics."""
import unittest

import numpy as np

from tacdex.armor_metrics import GROUPS
from .edge_metrics import analyze, candidate, compare, decision, first, intervals, segment, summarize


def make_segment(duration, loss=None, success=False):
    active = np.arange(duration) < (duration if loss is None else loss)
    edge = np.zeros((duration, 8))
    edge[active, :2] = .05
    edge[active, 2:4] = .01
    edge[active, 4:] = 1
    edge[0, 6:] = 0
    arms = np.ones((duration, 2, 2))
    slip = np.where(active[:, None], np.full((duration, 2), -1.), np.nan)
    return segment("303-F", 1, active, active, np.arange(duration) >= 401,
                   np.arange(duration) >= 400, edge, np.ones((duration, 4)),
                   arms, slip, success, None)


class TestReplay(unittest.TestCase):
    def test_short_terminal_fragment(self):
        self.assertIsNone(first(np.ones(0, bool), 5))
        self.assertIsNone(first(np.ones(4, bool), 5))
        fields, bins, spans = make_segment(1, success=True)
        self.assertIsNone(fields["loss_s"])
        self.assertIsNone(bins[0]["toward_edge_cm"])
        self.assertEqual(bins[1]["earlier_success"], 1)
        self.assertEqual(bins[1]["risk_drop"], 0)
        self.assertFalse(spans)

    def test_first_loss_boundaries_and_counts(self):
        fields, bins, spans = make_segment(430, 150)
        self.assertEqual(fields["loss_s"], 3.)
        self.assertEqual(fields["drop_s"], 8.)
        self.assertEqual([b["loss"] for b in bins], [0, 1, 0])
        self.assertEqual([b["risk_loss"] for b in bins], [1, 1, 0])
        self.assertEqual([b["land"] for b in bins], [0, 0, 1])
        self.assertEqual([b["drop"] for b in bins], [0, 0, 1])
        self.assertEqual(bins[0]["down_cm"], 3.)
        self.assertAlmostEqual(bins[0]["toward_edge_cm"], 2.98)
        self.assertIsNone(bins[1]["down_cm"])
        self.assertEqual([s["frames"] for s in spans], [50, 50])
        self.assertEqual(spans[0]["L_margin_cm"], 5.)
        self.assertEqual(spans[0]["R_normal_N"], 50.)
        info = summarize([], bins, spans)["drop_pre_loss_minus_supported"]
        self.assertEqual(info["n"], 1)
        self.assertEqual(info["L_margin_cm"], 0.)

    def test_overlapping_windows_excluded_from_pair(self):
        _, bins, spans = make_segment(430, 85)
        self.assertEqual(summarize([], bins, spans)["drop_pre_loss_minus_supported"]["n"], 0)

    def test_padding_and_no_forearm(self):
        loads = np.zeros((12, 1, len(GROUPS), 2))
        loads[:, 0, 2:4] = 1
        edge = np.ones((12, 1, 8))
        edge[1, 0, 4] = 0
        d = dict(steps=[3], armor_impulse_Ns=loads, height_m=np.full((12, 1), .1),
                 dropped=np.zeros((12, 1), bool), edge=edge, edge_loads=loads[:, :, :4, 0],
                 slip_m_s=np.zeros((12, 1, 2)))
        d["dropped"][3:, 0] = True
        score = dict(task="Air", success=False, success_5cm=False, clean_carry=False, min_error_m=.2,
                     airborne_progress_fraction=0., landed=False, regrasp=False, tipped=False,
                     wrist=False, chassis=False)
        rows, windows, spans = analyze("303-F", d, [score])
        self.assertEqual(rows[0]["drop"], 0)
        self.assertEqual(rows[0]["supported"], 3)
        self.assertEqual(summarize(rows, windows, spans)["edge_coverage"], 2/3)
        self.assertIsNone(windows[0]["down_cm"])


def make_row(i, **kwargs):
    row = dict(case=i, task="Air", grasp=1, drop=1, clean=0, hit=0, landed=0,
               wrist=0, chassis=0, tipped=0, best_cm=5.)
    row.update(kwargs)
    return row


def mock_groups(gain, expanded=False, **kwargs):
    modes = ["F", "repeat", "R48", "E48", "R96", "E96"]
    if expanded:
        modes += ["R192", "E192"]
    return {f"{seed}-{m}": [
        make_row(i, clean=1, hit=1, drop=0, **kwargs) if i < gain and m not in ("F", "repeat")
        else make_row(i) for i in range(3)] for seed in (303, 404) for m in modes}


def decide(groups):
    pairs = [p for mode in {tag.split("-")[1] for tag in groups} for p in compare(groups, "F", mode)]
    return decision(groups, pairs)


class TestSelection(unittest.TestCase):
    def test_complete_pair_required(self):
        groups = mock_groups(2)
        del groups["404-E96"]
        self.assertEqual(decide(groups)["action"], "wait")

    def test_gates(self):
        self.assertEqual(decide(mock_groups(0))["action"], "stop")
        self.assertEqual(decide(mock_groups(1))["action"], "extend")
        self.assertEqual(decide(mock_groups(1, expanded=True))["action"], "stop")
        self.assertEqual(decide(mock_groups(2, wrist=1))["action"], "extend")
        self.assertEqual(decide(mock_groups(2, grasp=0))["action"], "stop")
        outcome = decide(mock_groups(2))
        self.assertEqual(outcome["action"], "test")
        self.assertEqual(outcome["selected"], "R48")

    def test_ungrasped_and_newly_dropped(self):
        groups = {"303-F": [make_row(0, drop=0), make_row(1)],
                  "303-R48": [make_row(0), make_row(1, grasp=0, drop=0)]}
        outcome = candidate(list(compare(groups, "F", "R48")), "R48")
        self.assertEqual(outcome["net_saved"], -1)
        self.assertEqual(outcome["saved"], [])
        self.assertEqual(outcome["lost"], [[303, 0]])

    def test_bootstrap_collapses_seeds_first(self):
        rows = [dict(seed=seed, task=task, case=i, clean=1 if seed == 303 else -1,
                     hit=0, grasp=0, drop=0, best_cm=0.)
                for seed in (303, 404) for task in ("Lift", "Air", "Ground") for i in range(64)]
        self.assertEqual(intervals(rows)["Air"]["clean"]["interval95"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
