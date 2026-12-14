import unittest

import torch
from tensordict import TensorDict

from . import turn_resume as restore


class Restore(unittest.TestCase):
    def test_no_extra_rows(self):
        for n in (1,55,330,504,512):
            raw = torch.arange(n*3).reshape(n,3)
            for observation in ({"data":raw},TensorDict({"data":raw},batch_size=[n])):
                widths = []
                def model(obs):
                    widths.append(len(obs["data"]))
                    return 2*obs["data"]+3
                out = restore.infer_at_width(model,observation,torch.arange(n),512)
                self.assertTrue(torch.equal(out,2*raw+3))
                self.assertEqual(widths,[512])

    def test_wrong_batch(self):
        for n in (0,513):
            with self.assertRaises(ValueError):
                restore.infer_at_width(None,None,torch.arange(n),512)

    def test_scope(self):
        original = restore.brake.Braked
        method = restore.pool.restored
        try:
            with restore.alignment(None):
                self.assertIs(restore.brake.Braked,restore.Aligned)
                self.assertIsNot(restore.pool.restored,method)
                raise RuntimeError("interrupt")
        except RuntimeError:
            pass
        self.assertIs(restore.brake.Braked,original)
        self.assertIs(restore.pool.restored,method)
        self.assertEqual(restore.panel.TOL,1e-6)


if __name__=="__main__":
    unittest.main()
