"""Train-only event timing checks."""
import unittest
import numpy as np
import torch
from . import phase_measure as phase


class Phase(unittest.TestCase):
    def test_requires_two_after_warmup(self):
        data = torch.zeros((100,7))
        data[:,0] = .406
        self.assertEqual(phase.trigger(data), phase.WARM+1)
        data[phase.WARM+1,2] = .1
        self.assertEqual(phase.trigger(data), phase.WARM+3)
        data[phase.WARM:,1] = .02
        self.assertEqual(phase.trigger(data), -1)

    def test_gate_excludes_air_and_far(self):
        x = torch.tensor([[.406,0.,.01,.005,.39,.61,.4]]).repeat(5,1)
        x[1,3] = .05
        x[2,0] = .411
        x[3,2] = -.1
        x[4,0] = .31
        self.assertEqual(phase.near(x).tolist(), [True,False,False,False,False])

    def test_causal_measurement(self):
        x = torch.zeros(120,7)
        x[95:97,0] = .405
        self.assertEqual(phase.trigger(x),95+1)
        self.assertEqual(phase.trigger(x[:97]),96)
        self.assertEqual(phase.trigger(x[:96]),-1)

    def test_reference_needs_four_pauses(self):
        x = np.ones((15,2))
        x[1:4] = 0
        x[6:10,0] = 0
        self.assertEqual(phase.stopped(x),-1)
        x[6:10,1] = 0
        self.assertEqual(phase.stopped(x),6)
        x[0,1] = np.nan
        with self.assertRaises(ValueError):
            phase.stopped(x)

    def test_missed_detections_stay_in_denominator(self):
        r = [dict(source=i,after_stop=84,diff=1) for i in range(20)]
        r[0]["diff"] = None
        self.assertTrue(phase.audit(r)["passed"])
        r[1]["diff"] = None
        self.assertFalse(phase.audit(r)["passed"])
        with self.assertRaises(ValueError):
            phase.audit([r[0],r[0]])


if __name__=="__main__":
    unittest.main()
