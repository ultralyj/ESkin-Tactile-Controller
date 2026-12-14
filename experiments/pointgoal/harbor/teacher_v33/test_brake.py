"""3.3.4. Brake activation, guard preservation and replay checks."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

from . import brake, test_hold
from .turn import NAMES


class BrakeTests(unittest.TestCase):
    def test_repeated_F_disagreement(self):
        from .bounded_check import attribute as paired_attribution
        from .bounded_ground import attribute as ground_attribution
        f = dict(hit=False,clean=False,gain=False)
        success = dict(hit=True,clean=True,gain=True)
        records = {"F":f,"Frepeat":success,"first":dict(success)}
        paired_attribution(records,"first",None)
        self.assertFalse(records["first"]["gain"])
        self.assertTrue(records["first"]["unconfirmed"])
        row = dict(gained=[1,4,7],lost=[],net=3,eligible=True)
        ground_attribution(row,{4,8})
        self.assertEqual(row["disputed"],[4])
        self.assertEqual(row["net"],2)
        self.assertFalse(row["eligible"])

    def test_learned_scope(self):
        from .bounded_rank import Bounded
        from .bounded_check import choose, validate_rows
        x = torch.zeros(10,len(NAMES))
        x[:5,[brake.SPEED,brake.BETA,brake.YAW]] = torch.tensor([-.6,.7,.5])
        m = Bounded()
        with torch.no_grad():
            m.head.weight.zero_()
            m.head.bias.copy_(torch.tensor([8.,-8.,-8.]))
        picks, bad = choose(x,[m,m])
        self.assertEqual(picks.tolist(), [0,0,2,0,0,0,0,0,0,0])
        m.cut.fill_(.3)
        picks, bad = choose(x,[m,m])
        self.assertFalse(bad.any())
        self.assertEqual(picks.tolist(), [0,0,2,2,2,0,0,0,0,0])
        row = dict(stage="loaded", source=20, index=0, seed=1, age=44)
        validate_rows([row],[row],1,[1],[2])
        with self.assertRaises(ValueError):
            validate_rows([row],[row],1,[1],[1])
        with self.assertRaises(ValueError):
            validate_rows([row],[dict(row,stage="late")],1,[1],[2])

    def test_held_decision_and_repeated_win(self):
        from .bounded_gate import judge
        from .bounded_study import info
        base = dict(clean_carry=False, success=False, dropped=True, changed=0,
                    arm_changed=0, chassis=False, wrist=False, tipped=False)
        win = dict(base, clean_carry=True, success=True, dropped=False, changed=4, arm_changed=4)
        good = info(base, base, win, 2, dict(ok=True), None)
        off = info(base, base, base, 0, None, None)
        rows = [dict(stage="loaded", source=i, trials=[good if i<4 else off]*2) for i in range(96)]
        chosen = set(range(4))
        self.assertTrue(judge(rows, chosen)["passed"])
        rows[0]["stage"] = "stable"
        self.assertTrue(judge(rows, chosen)["passed"])
        rows[0].pop("stage")
        self.assertTrue(judge(rows, chosen)["passed"])
        rows[1]["trials"] = [good, dict(good, actual=False, win=False)]
        self.assertFalse(judge(rows, chosen)["passed"])
        rows[5]["trials"] = [good, off]
        with self.assertRaises(ValueError):
            judge(rows, chosen)

    def test_fresh_rescue_criteria(self):
        from .bounded_study import eligible, info, robust, summarize
        base = dict(clean_carry=False, success=False, dropped=True, changed=0,
                    arm_changed=0, chassis=False, wrist=False, tipped=False)
        win = dict(base, clean_carry=True, success=True, dropped=False, changed=2, arm_changed=2)
        response = dict(ok=True)
        good = info(base, base, win, 2, response, None)
        miss = info(base, base, base, 0, None, None)
        row = dict(stage="loaded", source=42, trials=[good]*6+[miss]*2)
        self.assertTrue(robust(row, False))
        self.assertFalse(robust(row, True))
        self.assertFalse(eligible(dict(row, stage="stable", trials=[good]*2), 2))
        for r in (info(base, dict(win,changed=0,arm_changed=0), win, 2, response, None),
                  info(base, base, win, 2, response, dict(first=30)),
                  info(base, base, win, 2, dict(ok=False), None),
                  info(base, base, dict(win,tipped=True), 2, response, None)):
            self.assertFalse(r["win"])
        event = info(base, base, dict(win,tipped=True), 2, response, None)
        self.assertEqual(summarize([dict(row,trials=[event])])["active_tips"], [42])
        self.assertFalse(robust(dict(row,trials=[good]*7+[event]), False))

    def test_region_and_stop(self):
        x = torch.zeros(7,len(NAMES))
        x[:, [brake.SPEED, brake.BETA, brake.YAW]] = torch.tensor([
            [-.6,.7,.4], [.5,.25,1.6], [.5,1.,1.], [.499,.3,.4],
            [.6,1.1,.4], [.65,.1,.4], [.68,1.13,1.75]])
        self.assertEqual(brake.permitted(x).tolist(), [True,True,True,False,False,False,False])
        p = torch.tensor([-.8,.23,.04,-.01,0.])
        for _ in range(21):
            q = brake.decelerate(p)
            self.assertTrue(((p*q>=0) & (q.abs()<=p.abs())).all())
            p = q
        self.assertFalse(p.any())

    def test_no_brake_for_uncommitted(self):
        data = test_hold.TestHold()
        data.setUp()
        c = brake.Braked(data.c.env,data.c.actor)
        obs = data.obs
        ids = torch.arange(16)%2*2
        outputs = []
        for i in range(11):
            if i == 1:
                obs["supported"].zero_()
            if i == 7:
                obs["supported"].fill_(1.)
            c.features(obs)
            act = c.act(obs,ids if i == 0 else None)
            self.assertTrue(torch.equal(act[ids==0],c.base[ids==0]))
            self.assertTrue(torch.equal(c.braking,(ids==2) & (i>=5)))
            self.assertFalse((c.braking & ~c.arm_gate).any())
            if i >= 5:
                torch.testing.assert_close(c.park[ids==2],c.env.p.ctrl[ids==2,2:])
            c.env.p.ctrl[:,:2] = c.wheels
            obs["proprio"][:,-2:] = c.expected[:,12:]
            with patch("tacdex.edge.observe",return_value=(c.edge,c.face,None)):
                error,_ = c.after(c.expected, torch.full_like(c.used,i==10))
            self.assertLessEqual(float(error.max()),1e-6)
            outputs.append(c.audit.numpy().copy())
        self.assertFalse(c.braking.any())
        a = np.stack(outputs)
        start,end = np.zeros(16,int),np.full(16,len(a))
        brake.audit(dict(audit=a),start,end)
        a[6,1,2] += .1
        with self.assertRaises(ValueError):
            brake.audit(dict(audit=a),start,end)

    def test_forbidden_speed_and_early_brake(self):
        a = np.zeros((10,2,25))
        start,end = np.zeros(2,int),np.full(2,len(a))
        for k in (2,6,23):
            b = a.copy()
            b[4,0,k] = 1.
            with self.assertRaises((RuntimeError, ValueError)):
                brake.audit(dict(audit=b),start,end)


if __name__ == "__main__":
    unittest.main()
