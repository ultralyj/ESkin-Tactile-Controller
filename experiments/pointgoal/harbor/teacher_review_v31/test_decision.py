"""v3.1.1 B screen. Synthetic CPU replays only."""

import json
from contextlib import nullcontext
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from harbor.teacher_review_v31.decision import EVENTS, _commands, _loss, _pair, decide


NAMES = ["F"] + [f"action{i}" for i in range(1, 16)]


def replay(path):
    stage, rep = path.stem.split("-")
    n = 8 if stage == "stable" else 32
    cols = np.arange(n*16)
    source, action = cols // 16, cols % 16
    t = np.arange(70)[:, None]
    stable = stage == "stable"
    # Index 1 passes in loaded. Action 2 changes source between repetitions.
    # Index 3 loses a stable hit. Index 4 has a new wrist event. Index 5
    # pauses. Index 6 gets four clean rescues. Index 7 sacrifices progress.
    regular = np.isin(action, [1, 3, 4, 5, 7, 8]) & (source < 4)
    shifted = (action == 2) & (source >= int(rep)) & (source < 4+int(rep))
    delay = (regular | shifted) & (stage == "loaded")
    clean = (action == 6) & (source < 4) & (stage == "late")
    loss = np.where(clean | stable, 80, 20 + 25*delay)
    arms = np.zeros((70, len(cols), 9, 2), np.float32)
    arms[:, :, :2] = (t < loss)[..., None, None]
    error = np.full((70, len(cols)), .5)
    error[59, action == 7] += .01
    error[60:] = np.nan  # Padding is never evidence.
    audit = np.zeros((70, len(cols), 24), dtype=np.float32)
    delta = np.zeros(error.shape, dtype=np.float32)
    drive = (action > 0) & (action <= 5)
    audit[10, drive, 23] = 1
    audit[10, drive, 6] = .05
    audit[10, drive, 10] = .2
    audit[10, action >= 6, 22] = 1
    arm_change = (action >= 6) & ~((action == 8) & (source == 3) & (rep == "1"))
    audit[10, arm_change, 14] = .05
    delta[10, arm_change | drive] = .05
    scores = []
    for i in cols:
        hit = bool(clean[i] or (stable and not (action[i] == 3 and source[i] == 0)))
        row = dict.fromkeys(EVENTS, False)
        row.update(case=int(i), task="Air", seconds=1.2, success=hit, clean_carry=hit,
                   wrist=bool(action[i] == 4 and source[i] == 5 and stage == "loaded"))
        scores.append(row)
    return dict(audit=audit, delta=delta, armor_impulse_Ns=arms,
                height_m=np.full_like(error, .1), error_m=error,
                steps=np.full(len(cols), 60), source=source+100,
                branch_frame=np.full(len(cols), 10)), scores


class TestDecision(TestCase):
    def test_sustained_loss_only_after_support(self):
        dual = np.array([False] * 6 + [True] + [False]*4 + [True] + [False]*5)
        self.assertEqual(_loss(dual, dual), (12, 12))
        self.assertEqual(_loss(dual[:-1], dual[:-1]), (None, 12))
        self.assertEqual(_loss(dual, np.zeros_like(dual)), (None, None))

    def test_censoring_progress_and_saved_hit(self):
        f = dict.fromkeys(EVENTS, False)
        f.update(start=1, end=60, source=10, case=0, loss=20, loss_bound=20,
                 success=False, clean_carry=False)
        alt = dict(f, case=1, loss=None, loss_bound=45, end=45, changed=1)
        err = np.ones((60, 2))
        err[45:] = np.nan
        self.assertTrue(_pair(f, alt, err)["win"])
        self.assertFalse(_pair(f, dict(alt, changed=0), err)["win"])
        self.assertFalse(_pair(f, dict(alt, loss_bound=44), err)["win"])
        self.assertFalse(_pair(dict(f, loss=None), alt, err)["win"])
        self.assertFalse(_pair(dict(f, success=True), alt, err)["win"])
        self.assertFalse(_pair(dict(f, clean_carry=True, success=True),
                               dict(alt, success=True), err)["win"])
        self.assertFalse(_pair(f, dict(alt, regrasp=True), err)["win"])
        err[44, 1] += .001
        self.assertFalse(_pair(f, alt, err)["win"])

    def test_two_repeats_per_source_and_controls(self):
        with (patch("numpy.load", side_effect=lambda p, **kw: nullcontext(replay(p)[0])),
              patch.object(Path, "read_text", autospec=True,
                           side_effect=lambda p, **kw: json.dumps(replay(p)[1])),
              patch.object(Path, "write_text", autospec=True) as write):
            out = decide(Path("virtual"), NAMES)
        self.assertEqual(write.call_args.args[0], Path("virtual/decision.json"))
        self.assertEqual(json.loads(write.call_args.args[1]), out)
        self.assertTrue(out["eligible"])
        self.assertFalse(out["local_only"])
        self.assertEqual([(c["stage"], c["index"]) for c in out["candidates"]],
                         [("loaded", 1), ("late", 6)])
        b = out["stages"]["loaded"]["branches"]
        self.assertEqual(b["action2"]["repeated_wins"], [101, 102, 103])
        self.assertIn("stable_regression", b["action3"]["reasons"])
        self.assertEqual(b["action4"]["reps"][0]["new_events"]["wrist"], [105])
        self.assertIn("pause_control_only", b["action5"]["reasons"])
        self.assertEqual(b["action7"]["improved"], 0)
        self.assertEqual(b["action8"]["improved"], 3)
        self.assertNotIn(103, b["action8"]["repeated_changed"])
        self.assertEqual(out["candidates"][1]["repeated_clean"], [100, 101, 102, 103])

    def test_drive_needs_actual_wheel_change_and_gate(self):
        d, _ = replay(Path("loaded-0"))
        audit = d["audit"]
        args = audit, d["delta"], d["branch_frame"], d["steps"]
        audit[10, 2, 10] = 0
        audit[10, 3, 2] = .3
        audit[10, 3, 6] = d["delta"][10, 3] = 0
        audit[61, 0, :] = np.nan
        self.assertEqual(_commands(*args)[:4].tolist(), [0, 1, 0, 0])
        audit[10, 1, 23] = 0
        with self.assertRaisesRegex(ValueError, "gate"):
            _commands(*args)
        audit[10, 1, 23] = 1
        audit[10, 1, 17] = 1
        with self.assertRaisesRegex(ValueError, "protection"):
            _commands(*args)

    def test_reject_invalid_layout(self):
        with self.assertRaises(ValueError):
            decide(Path("virtual"), ["F"] * 16)
        replay_data, scores = replay(Path("loaded-0"))
        replay_data["source"][1] = 999
        with (patch("numpy.load", return_value=nullcontext(replay_data)),
              patch.object(Path, "read_text", return_value=json.dumps(scores)),
              self.assertRaisesRegex(ValueError, "Unpaired")):
            decide(Path("virtual"), NAMES)


if __name__ == "__main__":
    main()
