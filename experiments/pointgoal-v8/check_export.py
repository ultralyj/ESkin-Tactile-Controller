"""Portable actor smoke test. Requires only Torch and NumPy."""
from pathlib import Path
import sys
import json
import hashlib
import torch
import numpy as np


def check(folder):
    proof=json.loads((folder/'verification.json').read_text())
    for file,digest in proof['sha256'].items():
        assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==digest,file
    actor=torch.jit.load(str(folder/'actor.ts'),map_location='cpu').eval()
    with torch.no_grad(),np.load(folder/'examples.npz') as sample:
        x={key:torch.tensor(sample[key]) for key in sample.files if key!='expected'}
        delta=actor(**x).numpy()
        assert delta.shape==(12,12)
        np.testing.assert_allclose(delta,sample['expected'],atol=2e-6)
        print('Teacher',proof['version'],'box, cylinder and sphere OK. Max deviation (rad):',
              abs(delta-sample['expected']).max())


if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
