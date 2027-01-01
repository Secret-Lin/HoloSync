"""Validation of the private v3 geometry and counterbalanced schedules."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product

import numpy as np

from .immersion_bank_v2 import BANDS, SIGNS
from .immersion_stimuli import (
    MODEL_MARGIN_M, PROFILES, RADIUS_M, VIEW,
    _answer, _digest, _independent_gaps, _within_frame, project,
)
SITES = ('S1', 'S2', 'S3', 'S4')
KINDS = ('L', 'R', 'near', 'clear')
COUNTS = dict(formal=48, practice=4, reserve=16, slots=48, blocks_per_slot=4, per_block=12)


def _cues(stim):
    zones = project(np.asarray([stim['left'], stim['right']]))[0]
    path = np.asarray(stim['points']).reshape(17, 14, 3)
    ends = project(path[[0, 16], 9])[0]
    return tuple('LR'[int(np.linalg.norm(zones - p, axis=1).argmin())] for p in ends)


def _balanced(rows, fields, levels, count):
    got = Counter(tuple(r[k] for k in fields.split()) for r in rows)
    if got != Counter({key: count for key in product(*levels)}):
        raise ValueError('Imbalanced ' + fields)


def _verify_geometry(stim, row):
    if set(stim) != {'left', 'right', 'radius', 'points'} or stim['radius'] != RADIUS_M:
        raise ValueError('Unexpected presentation payload')
    if row['trajectory_hash'] != _digest(stim['points']) or row['stimulus_hash'] != _digest(stim):
        raise ValueError('Geometry differs from key')
    path = np.asarray(stim['points']).reshape(17, 14, 3)
    zones = np.asarray([stim['left'], stim['right']])
    if (not np.all(_within_frame(path, .020)) or not np.all(_within_frame(zones, RADIUS_M))
            or np.diff(project(zones)[0][:, 0])[0] <= .091):
        raise ValueError('Out-of-frame or inverted stimulus')
    if _cues(stim) != (row['closer_ring_at_start'], row['closer_ring_at_end']):
        raise ValueError('Incorrect endpoint cues')
    for level in ('257', '1025', 'display17', 'interpolated'):
        gaps = np.asarray([float(row[f'gap_{level}_{side}_mm']) for side in ('left', 'right')])
        if _answer(gaps / 1000) != row['correct']:
            raise ValueError('Independent check differs from key')
        if row['correct'] == 'N':
            lo, hi = BANDS[row['difficulty']]
            if not lo <= np.min(gaps) / 1000 <= hi:
                raise ValueError('Incorrect clearance band')
        if level in ('display17', 'interpolated'):
            measured = _independent_gaps(path, zones, 1 if level == 'display17' else 64) * 1000
            if not np.allclose(gaps, measured, rtol=0, atol=5.1e-6):
                raise ValueError('Displayed geometry differs from key')


def validate_study_bank(meta, stimuli, key, order, trials):
    """Additional checks over v3 private materials at generation and PC load."""
    if (meta.get('bank_version') != 3 or meta.get('counts') != COUNTS
            or any(meta.get(k) != v for k, v in VIEW.items())):
        raise ValueError('Invalid study design')
    seeds = set(meta['candidate_bank_hashes'])
    if len(seeds) != 6 or seeds & {'420', *map(str, range(501, 507))}:
        raise ValueError('Unexpected candidate sources')
    expected = {f'{prefix}{i:03d}' for prefix, n in [('V', 48), ('W', 4), ('R', 16)]
                for i in range(1, n + 1)}
    if (len(key) != len(expected) or set(stimuli) != expected
            or {r['stimulus'] for r in key} != expected):
        raise ValueError('Invalid v3 stimulus inventory')
    digest = _digest(meta)
    seen = defaultdict(set)
    rows = defaultdict(list)
    for r in key:
        sid = r['stimulus']
        stim = stimuli[sid]
        if (r['view_hash'] != digest or r['site'] not in SITES or r['profile'] not in PROFILES
                or r['correct'] not in ('L', 'R', 'N') or str(r['seed']) not in seeds
                or not r['source_item'].startswith(str(r['seed']) + '-')
                or int(r['direction_sign']) not in SIGNS
                or np.sign(float(r['amplitude_rad'])) != int(r['direction_sign'])
                or (r['difficulty'] not in BANDS if r['correct'] == 'N' else r['difficulty'] != 'hit')):
            raise ValueError('Invalid v3 private label')
        _verify_geometry(stim, r)
        seen['motion'].add(r['trajectory_hash'])
        seen['regions'].add(_digest([stim['left'], stim['right']]))
        seen['cell'].add((str(r['seed']), r['profile'], r['site']))
        seen['source'].add(r['source_item'])
        rows[sid[0]].append(dict(r, seed=str(r['seed']), direction_sign=int(r['direction_sign']),
                                 kind=r['difficulty'] if r['correct'] == 'N' else r['correct']))
    if any(len(v) != len(key) for v in seen.values()):
        raise ValueError('Repeated source, motion, region or counterfactual cell')
    _balanced(rows['R'], 'profile kind', (PROFILES, KINDS), 1)
    _balanced(rows['W'], 'kind', (KINDS,), 1)
    _balanced(rows['W'], 'site', (SITES,), 1)
    _balanced(rows['W'], 'profile', (PROFILES,), 1)
    core = rows['V']
    _balanced(core, 'set_id profile correct', ('1234', PROFILES, 'LRN'), 1)
    _balanced(core, 'set_id site', ('1234', SITES), 3)
    _balanced(core, 'set_id seed', ('1234', seeds), 2)
    _balanced(core, 'set_id correct direction_sign', ('1234', 'LRN', SIGNS), 2)
    _balanced(core, 'profile correct direction_sign', (PROFILES, 'LRN', SIGNS), 2)
    if meta.get('balance_site_sign'):
        _balanced(core, 'site correct direction_sign', (SITES, 'LRN', SIGNS), 2)
    _balanced(core, 'site correct', (SITES, 'LRN'), 4)
    _balanced(core, 'site profile', (SITES, PROFILES), 3)
    _balanced(core, 'correct closer_ring_at_start closer_ring_at_end', ('LRN', 'LR', 'LR'), 4)
    for endpoint in ('start', 'end'):
        _balanced(core, f'set_id correct closer_ring_at_{endpoint}', ('1234', 'LRN', 'LR'), 2)
    negatives = [r for r in core if r['correct'] == 'N']
    for field, labels in [('set_id', '1234'), ('site', SITES), ('profile', PROFILES)]:
        _balanced(negatives, field + ' difficulty', (labels, BANDS), 2)
    blocks = defaultdict(list)
    for r in order:
        blocks[r['slot']].append(r)
    rotations = Counter((''.join(b['condition'] for b in group),
                         ''.join(b['stimulus_set'] for b in group)) for group in blocks.values())
    if rotations != Counter({k: 3 for k in product(('ABDC', 'BCAD', 'CDBA', 'DACB'),
                                                  ('1234', '2341', '3412', '4123'))}):
        raise ValueError('Unexpected sequence or form rotation')
    _balanced(trials, 'condition trial stimulus',
              ('ABCD', tuple(map(str, range(1, 13))), {r['stimulus'] for r in core}), 1)
