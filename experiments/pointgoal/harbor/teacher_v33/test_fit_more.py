"""CPU checks use synthetic pre-turn inputs and no observed evaluation labels."""
import unittest
from unittest.mock import patch

import torch

from . import approach, brake, fit_more as fit, more_check, ranker
from .turn import NAMES


class TestExpanded(unittest.TestCase):
    def setUp(self):
        self.x=torch.zeros(8,len(NAMES))
        for name,value in (("forward_command",.74),("abs_arrival_turn_rad",.52),
                ("abs_heading_rad",.83),("height_m",.6),("seconds_left",6.)):
            self.x[:,NAMES.index(name)]=value
        self.x[1,NAMES.index("forward_command")]=.1

    def test_design(self):
        z,_=fit.expanded(self.x)
        self.assertEqual(z.shape,(8,16))
        self.assertTrue(torch.equal(z[:,:8],approach.design(self.x)[0]))
        self.assertAlmostEqual(float(z[0,8]),.74,places=5)
        self.assertTrue(torch.equal(z[0,9:],torch.zeros(7)))
        for col in fit.EXTRA:
            x=self.x.clone()
            x[:,col]+=1.
            self.assertTrue((fit.expanded(x)[0][:,8:]!=z[:,8:]).any())

    def test_mask_rejects_unverified_choices(self):
        self.assertTrue(brake.permitted(self.x)[0])
        net=fit.Load()
        net.cut.fill_(-1.)
        self.assertEqual(net.select(self.x).tolist(),[2,0,2,2,2,2,2,2])
        self.assertTrue(net.rank(self.x)[:,[0,2,3,4]].eq(-2.).all())

    def test_optimizer_bindings_restore(self):
        base=approach.Approach
        original=approach.design
        with patch.object(approach,"fit_fold",side_effect=RuntimeError("interrupted")),self.assertRaises(RuntimeError):
            fit.load_fold(None,None,None,1,None)
        self.assertIs(approach.Approach,base)
        self.assertIs(approach.design,original)

    def test_selection(self):
        def item(good=5,anchors=0,harm=0,chosen=8):
            return dict(out_of_fold=dict(good=good,anchors=anchors,harm=harm,chosen=chosen,threshold=.3))
        rows={recipe:{name:item() for name in ranker.MODEL_FILES} for recipe in fit.RECIPES}
        self.assertEqual(fit.choose(rows),"base")
        rows["load"]["first.pt"]=item(good=7)
        self.assertEqual(fit.choose(rows),"base")
        rows["load"]["second.pt"]=item(good=6)
        self.assertEqual(fit.choose(rows),"load")
        rows["load"]["second.pt"]=item(harm=1)
        self.assertEqual(fit.choose(rows),"base")
        rows["base"]["first.pt"]=item(anchors=2)
        self.assertIsNone(fit.choose(rows))
        self.assertFalse(fit.eligible(item(good=2)["out_of_fold"]))
        self.assertFalse(fit.eligible(item(good=0,chosen=0)["out_of_fold"]))

    def test_three_pair_order(self):
        self.x[0,NAMES.index("turn_command")]=-.20
        models=[fit.Load() for _ in range(6)]
        with torch.no_grad():
            for idx,net in enumerate(models):
                net.head.weight.zero_()
                net.head.bias.fill_(-4.)
                if idx in (1,3,4):
                    net.head.bias[0]=4.
                net.cut.fill_(.3)
        r=more_check.compare(self.x,models)
        self.assertEqual(r.shape,(8,8))
        self.assertEqual(r[0].int().tolist(),[1,1,0,1,0,1,1,0])
        self.assertFalse(r[1].any())
        with self.assertRaises(ValueError):
            more_check.compare(self.x,models[:-2])


if __name__=="__main__":
    unittest.main()
