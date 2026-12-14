import unittest

import torch

from . import point_drive as drive
from . import point_servo as servo


class TestPointDrive(unittest.TestCase):
    def setUp(self):
        self.actor = drive.drive_audit.cpu_actor()
        torch.manual_seed(632705)
        self.obs = {k:torch.rand((3,*shape)) for k,shape in drive.bc.INPUTS.items()}

    def test_permutation_invariant(self):
        x = self.obs["cloud"]
        actual = drive.features(x)
        self.assertEqual(actual.shape,(3,drive.WIDTH))
        torch.testing.assert_close(actual,drive.features(x[:,:,torch.randperm(128)]))
        self.assertTrue(torch.isfinite(drive.features(torch.zeros_like(x))).all())

    def test_only_issued_base_is_hidden(self):
        altered = {**self.obs,"proprio":self.obs["proprio"].clone()}
        altered["proprio"][:,-2:] = -1.
        baseline = None
        for method in drive.FITS:
            model = drive.Actor(self.actor,method)
            rates = servo.Rates(model)
            y = rates(self.obs)
            self.assertEqual(y.shape,(3,14))
            self.assertTrue(torch.equal(y,rates(altered)))
            if baseline is None:
                baseline = y.detach()
            else:
                torch.testing.assert_close(y,baseline)
                y.sum().backward()
                self.assertGreater(float(model.project.weight.grad.abs().sum()),0.)
            net = servo.Velocity(model,torch.ones(12))
            self.assertTrue(torch.equal(net(self.obs),net(altered)))
            with self.assertRaises(ValueError):
                net(dict(self.obs,teacher=torch.ones(3,42)))

    def test_controlled_feedback(self):
        rows = torch.rand(250,2,sum(drive.bc.WIDTHS))
        from .servo_targets import PREVIOUS
        rows[0,:,PREVIOUS+12:PREVIOUS+14] = 0.
        model = servo.Velocity(drive.Actor(self.actor,"geometry"),torch.ones(12))
        windows = drive.drive_audit.test(model,rows)
        self.assertEqual(sum(w["rows"] for w in windows),500)
        for w in windows:
            self.assertEqual(w["one_step"],w["feedback"])
            self.assertEqual(w["one_step"],w["zero_history"])

    def test_two_replicas_and_physics(self):
        report = {"history":{},"paired":{}}
        for seed in drive.bc.SEEDS:
            report["history"][f"{seed}-mixed"]={"mae":[.2,.4]}
            report["history"][f"{seed}-masked"]={"mae":[.1,.2]}
            report["paired"][f"{seed}-masked"]={"lift_passed":True}
        self.assertTrue(drive.passes(report,"masked"))
        report["paired"][f"{seed}-masked"]["lift_passed"]=False
        self.assertFalse(drive.passes(report,"masked"))
        report["paired"][f"{seed}-masked"]["lift_passed"]=True
        report["history"][f"{seed}-masked"]["mae"][1]=.4
        self.assertFalse(drive.passes(report,"masked"))


if __name__=="__main__":
    unittest.main()
