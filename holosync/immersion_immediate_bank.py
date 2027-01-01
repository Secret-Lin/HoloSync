"""Reader and slot assignment for a private v6 immediate-response bank."""
from __future__ import annotations

from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import random
import re

from . import immersion_spatial_bank as v5

DEFAULT_ROOT = v5.ROOT / 'artifacts' / 'immersion_immediate' / 'bank'
SOURCE = '33462a2bed3c60fb6de91cccf33524adbab0eabbfdc686e9f326f5a20dd83980'
MODES = ('T2', 'T3')
VERSION = 6
SEED = 620731
FOV = 41
GUARD_MM = 8.
NEAR_MM = 20.
RADIUS = .080
VIEWS = ('front', 'north', 'south')


def _check(ok, why):
    if not ok:
        raise ValueError('Immediate intent bank: ' + why)


def _score(points, cues):
    centers = cues[:3], cues[3:]
    margin = math.inf
    for k, p in enumerate(points):
        row = [(math.dist(p, c)-RADIUS)*1000 for c in centers]
        margin = min(margin, abs(min(row)))
        if min(row) <= 0:
            return row.index(min(row)), k, margin
    return 2, -1, margin


def _elbow(points):
    return [points[i:i+3] for i in (12, 54, 96)]


def _strata():
    for a, near in itertools.product(range(3), (True, False)):
        for phase in (range(3) if a < 2 else (-1,)):
            yield a, phase, near


def _validate(deck):
    items = deck['items']
    _check(deck['version']==VERSION and deck['meta']['source_v5_sha256']==SOURCE, 'bad source')
    _check(len(items)==len({t['id'] for t in items})==40, 'nonunique question')
    _check(v5._sha(v5._bytes(deck['refs']))==deck['meta']['reference_sha256'], 'bad FK reference')
    for t in items:
        s = deck['scenes'][t['uid']]
        _check(len(s['P3'])==126 and len(s['cubes'])==44 and s['color'] in (0,1,2), 'scene size')
        _check(t['question']=='Q1' and len(t['cues'])==6 and
               math.dist(t['cues'][:3], t['cues'][3:])>.17, 'cue geometry')
        for points, name in [(deck['refs'][t['uid']], 'margin_mm'),
                             (_elbow(s['P3']), 'preview_margin_mm')]:
            a,p,m = _score(points, t['cues'])
            _check((a,p)==(t['answer'],t['first_phase']) and math.isclose(m,t[name]) and
                   m>=GUARD_MM and (m<=NEAR_MM)==t['boundary'], 'reference mismatch')
    practice = {t['uid'] for t in items if not t['group']}
    for g in (1, 2):
        group = [t for t in items if t['group']==g]
        _check(len(group)==18 and not practice.intersection(t['uid'] for t in group) and
               set(Counter(t['uid'] for t in group).values())=={2} and
               len({(t['uid'],t['view']) for t in group})==18, 'motion allocation')
        _check(Counter((t['answer'], t['view'], t['boundary']) for t in group) ==
               Counter(itertools.product(range(3), VIEWS, (False, True))), 'view balance')
        _check(Counter((t['answer'],t['first_phase'],t['boundary']) for t in group) ==
               {k: 3 if k[0]==2 else 1 for k in _strata()}, 'phase balance')


class Bank:
    def __init__(self, root=DEFAULT_ROOT):
        path = Path(root)
        raw = (path/'bank.json').read_bytes()
        self.id = v5._sha(raw)
        _check(self.id==(path/'bank.sha256').read_text(encoding='ascii').strip(), 'SHA-256 mismatch')
        self._deck = json.loads(raw)
        _validate(self._deck)
        self._items = {t['id']:t for t in self._deck['items']}

    def sequence(self, slot):
        """Two independent orders crossed every four slots."""
        _check(isinstance(slot, str) and re.fullmatch(r'I(?:0[1-9]|[1-9][0-9]{1,2})', slot),
               'slot must be I01 to I999')
        index = int(slot[1:])-1
        modes = MODES[::-1] if index%2 else MODES
        groups = (2,1) if (index//2)%2 else (1,2)
        rng = random.Random(SEED+index)
        result = []
        for block, group in enumerate((0, *groups)):
            items = [t for t in self._items.values() if t['group']==group]
            for _ in range(5000):
                rng.shuffle(items)
                trial = result[-2:]+items
                if not block or (all(a['uid']!=b['uid'] for a,b in zip(trial[1:], trial[2:])) and
                                 all(len({t['answer'] for t in trial[j:j+3]})>1
                                     for j in range(len(trial)-2))):
                    break
            else:
                raise ValueError('Cannot order trials')
            for i,t in enumerate(items):
                fields = ('id','uid','question','view','answer','margin_mm','first_phase','boundary')
                mode = modes[block-1 if block else i%2]
                result.append(dict({k:t[k] for k in fields}, mode=mode, block=block, practice=not block))
        return result

    def stimulus(self, entry):
        """Responses, archive keys and actual elbow poses stay private."""
        t = self._items[entry['id']]
        mode = entry['mode']
        _check(mode in MODES and entry['question']=='Q1', 'invalid condition')
        scene = self._deck['scenes'][t['uid']]
        return dict(mode=mode, question='Q1', eye=t['eye'].copy(), look_at=t['look_at'].copy(),
                    points=scene['P3'].copy(), cues=t['cues'].copy(), cubes=scene['cubes'].copy(),
                    color=scene['color'])
