"""3.4.2-r1. Replays must not modify trajectory evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .replay import CHANNELS, check_output, encode, load


class TestIntegrity(unittest.TestCase):
    def test_no_overwrite(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder/"screen-434100-0-0.npz"
            source.write_bytes(b"data")
            score = source.with_suffix(".json")
            score.write_bytes(b"original")
            branch = folder/"branch-0.npz"
            branch.write_bytes(b"fork")
            for collision in (source,branch):
                with self.assertRaises(FileExistsError):
                    encode(SimpleNamespace(source=source,branch=branch,
                                           output=collision.with_suffix(""),preview=None))
            self.assertEqual(score.read_bytes(),b"original")
            self.assertEqual(set(folder.iterdir()),{source,score,branch})

    def test_each_output(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder/"inputs.npz"
            for i,suffix in enumerate((".mp4",".csv",".json",".png")):
                base = folder/f"movie-{i}"
                preview = 1 if suffix==".png" else None
                check_output(source,None,base,preview)
                existing = base.with_suffix(suffix)
                existing.write_bytes(b"original")
                with self.assertRaises(FileExistsError):
                    encode(SimpleNamespace(source=source,branch=None,output=base,preview=preview))
                self.assertEqual(existing.read_bytes(),b"original")

    def test_matching_case_and_tick_not_sufficient(self):
        with TemporaryDirectory() as temp:
            source = Path(temp)/"floor.npz"
            branch = Path(temp)/"branch.npz"
            np.savez(source,steps=[2],first_end=[1],size=[[1,1,1]],goal=[[1,2,3]],
                     rotation=np.eye(3)[None],**{k:np.zeros((2,1)) for k in CHANNELS})
            np.savez(branch,source=[0],at=[1],source_sha="wrong")
            with self.assertRaisesRegex(ValueError,"another trajectory"):
                load(source,0,branch,0)


if __name__=="__main__":
    unittest.main()
