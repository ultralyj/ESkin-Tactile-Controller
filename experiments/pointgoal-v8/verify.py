"""PointGoal v8 archive v1.0. Verify models and recount held-out outcomes on CPU."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from check_export import check


ROOT = Path(__file__).resolve().parent
KINDS = ('box', 'cylinder', 'sphere')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def models():
    for version, iteration, steps in [('8.0', 16, 1216), ('8.3', 48, 17368), ('8.7', 72, 36961)]:
        folder = ROOT / f'v{version}'
        proof = read(folder / 'verification.json')
        check(folder)
        checkpoint = torch.load(folder / 'teacher.pt', map_location='cpu', weights_only=True)
        weights = checkpoint['model'].values()
        fingerprint = hashlib.sha256(b''.join(t.numpy().tobytes() for t in weights)).hexdigest()
        assert fingerprint == checkpoint['hash'] == proof['hash']
        assert (checkpoint['version'], checkpoint['iteration'], checkpoint['total']) == (version, iteration, steps)
        history = (folder / 'training/events.jsonl').read_text(encoding='utf-8').splitlines()
        updates = [row for row in map(json.loads, history) if row['label'] == 'train']
        selected = updates[iteration - 1]
        assert (selected['iteration'], selected['total'], selected['after']) == (iteration, steps, fingerprint)
        for prior, current in zip(updates, updates[1:]):
            assert prior['after'] == current['before']
        assert updates[-1]['after'] == read(folder / 'training/finished.json')['hash']
        for replay in (folder / 'replay').glob('*.json'):
            assert read(replay)['hash'] == fingerprint and replay.with_suffix('.mp4').is_file()
        for cfg in (folder / 'results').glob('*/config.json'):
            settings = read(cfg)
            assert settings['hash'] == fingerprint and settings['actor_steps'] == steps
            summary = read(cfg.with_name('summary.json'))
            for kind in KINDS:
                for mode in settings['modes']:
                    with np.load(cfg.with_name(f'{kind}_{mode}_metrics.npz')) as metrics:
                        for key in ('long', 'stable', 'success'):
                            assert metrics[key].sum() == summary[kind][mode]['all'][key]


def count(folder, field, expected, select=None, mode='normal', kinds=KINDS):
    values = []
    for kind in kinds:
        with np.load(ROOT / folder / f'{kind}_{mode}_metrics.npz') as metrics:
            flags = metrics[field]
            values.append(flags if select is None else flags[select(metrics)])
    flags = np.concatenate(values)
    result = (int(flags.sum()), flags.size)
    print(folder, mode, field, '%d/%d' % result)
    assert result == expected, (result, expected)


def outcomes():
    def horizontal(m):
        return np.linalg.norm(m['target_mm'][:, :2], axis=1) > 5

    def vertical(m):
        return m['target_mm'][:, 2] > 5

    for mode, n in [('normal', 384), ('zero', 128), ('shuffle', 28)]:
        count('v8.0/results/contact', 'long', (n, 384), mode=mode)
    for mode, n in [('normal', 382), ('wrong', 0), ('zero', 297), ('shuffle', 354)]:
        count('v8.3/results/axes', 'success', (n, 384), horizontal, mode)
    count('v8.3/results/axes', 'success', (0, 96), vertical)
    for task, n, total in [('axes', 192, 192), ('ring', 285, 288), ('farther', 272, 288)]:
        for mode in ('normal', 'wrong'):
            count('v8.7/results/' + task, 'success', (n if mode == 'normal' else 0, total), horizontal, mode)
    turn = 'v8.7/results/turn'
    count(turn, 'turn_strict', (72, 72), kinds=('box',))
    count(turn, 'turn_strict', (36, 72), kinds=('cylinder',))
    count(turn, 'turn_strict', (0, 144), mode='wrong', kinds=('box', 'cylinder'))
    with np.load(ROOT / turn / 'cylinder_normal_metrics.npz') as m:
        assert (m['requested_deg'] > 0).sum() == 36
        np.testing.assert_array_equal(m['turn_strict'], m['requested_deg'] > 0)
    axes = 'v8.7/results/axes'
    count(axes, 'success', (0, 48), vertical)
    for kind, expected in zip(KINDS, (84.06, 82.99, 5.06)):
        with np.load(ROOT / axes / f'{kind}_lift.npz') as d:
            with np.load(ROOT / axes / f'{kind}_normal_metrics.npz') as m:
                np.testing.assert_array_equal(d['indices'], np.flatnonzero(vertical(m)))
            assert d['ground'].shape == (250, 16) and d['ground'].all()
            share = d['pad_up_N'][-50:].sum(-1) / (9.81 * d['mass'])
            percent = float(share.mean()) * 100
            assert abs(percent - expected) < 0.005
            print(f'{kind} mean load share {percent:.2f}%, support contact 4000/4000')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable all checks.')
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    models()
    outcomes()
    print('All checks passed.')
