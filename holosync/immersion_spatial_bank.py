"""Reader and slot assignment for a private v5 spatial bank."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / 'artifacts' / 'immersion_spatial' / 'bank'
MODES = ('T0', 'T1', 'T2', 'T3')
PHASES = ('lift_loaded', 'carry', 'lower_to_support')
COLORS = ('red', 'green', 'blue')
VERSION = 1
SEED = 483721
CLEARANCE_MM = 10.
NEAR_MM = 20.
GUARD_MM = 2.
# One Williams square applies to modes, another independently to item blocks.
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def _check(ok, why):
    if not ok:
        raise ValueError('T0–T3 bank: ' + why)


def _bytes(obj):
    return json.dumps(obj, allow_nan=False, separators=(',', ':'), sort_keys=True).encode('utf8')


def _sha(blob):
    return sha256(blob).hexdigest()


def _reference(question, rows):
    """Three recorded endpoints. No interpolation and no simulated answers."""
    _check(len(rows) == 3 and all(len(r) == 2 and all(map(math.isfinite, r)) for r in rows),
           'invalid measurement')
    if question == 'Q1':
        # Signed distance from the L4 centre to each sphere. After a first
        # entry, later contacts are irrelevant for the boundary stratum.
        _check(all(max(row) > 0 for row in rows), 'intersecting A and B regions')
        margin = math.inf
        for row in rows:
            margin = min(margin, abs(min(row)))
            if min(row) <= 0:
                return row.index(min(row)), margin, None, None
        return 2, margin, None, None
    _check(question == 'Q2', 'unknown question')
    primary, backup = map(min, zip(*rows))
    answer = 0 if primary >= CLEARANCE_MM else 1 if backup >= CLEARANCE_MM else 2
    return answer, abs(primary - CLEARANCE_MM), primary, backup


def _validate(deck):
    _check(deck['version']==VERSION and len(deck['items'])==52, 'wrong deck version or length')
    seen = set()
    for item in deck['items']:
        q = item['question']
        case = item['uid'], item['view'], q
        _check(case not in seen, 'repeated transfer and view')
        seen.add(case)
        answer, margin, p, b = _reference(q, item['reference'])
        _check(answer==item['answer'] and item['primary_mm']==p and item['backup_mm']==b and
               margin==item['margin_mm'] and item['boundary']==(margin <= NEAR_MM) and
               margin>=GUARD_MM and (not answer or b is None or abs(b-CLEARANCE_MM)>=GUARD_MM),
               'reference mismatch')
        _check(len(item['cues'])==(6 if q=='Q1' else 18) and
               len(item['eye'])==len(item['look_at'])==3, 'invalid cue geometry')
    _check(len({t['id'] for t in deck['items']})==52, 'nonunique key')
    expected = Counter((q, a, near) for q in ('Q1','Q2') for a in range(3) for near in (True, False))
    for group in range(1, 5):
        block = [t for t in deck['items'] if t['group']==group]
        _check(Counter((t['question'], t['answer'], t['boundary']) for t in block)==expected and
               len({(t['uid'], t['view']) for t in block})==12 and
               Counter(t['view'] for t in block)==dict(front=4,south=4,north=4), 'block balance')
    _check(sum(t['group']==0 for t in deck['items'])==4, 'practice block')
    for scene in deck['scenes'].values():
        _check(len(scene['cubes'])==44 and scene['color'] in range(3), 'scene size')
        _check(len(scene['P1'])==len(scene['P3'])==126, 'arm size')
        for k in (0,42,84):
            _check(scene['P1'][k+24:k+42]==scene['P3'][k+24:k+42], 'inconsistent TCP and fingers')


class Bank:
    def __init__(self, root=DEFAULT_ROOT):
        path = Path(root)
        raw = (path / 'bank.json').read_bytes()
        self.id = _sha(raw)
        _check(self.id==(path / 'bank.sha256').read_text(encoding='ascii').strip(), 'SHA-256 mismatch')
        self._deck = json.loads(raw)
        _validate(self._deck)
        self._items = {item['id']: item for item in self._deck['items']}

    def sequence(self, slot):
        """Stable slot allocation. Balance mode order every 4 and item order every 16."""
        _check(isinstance(slot, str) and re.fullmatch(r'S(?:0[1-9]|[1-9][0-9]{1,2})', slot),
               'slot must be S01 to S999')
        index = int(slot[1:])-1
        modes = WILLIAMS[index%4]
        order = WILLIAMS[(index//4)%4]
        rng = random.Random(SEED+index)
        result = []
        for block, source in enumerate((0, *(n+1 for n in order))):
            items = [t for t in self._items.values() if t['group']==source]
            for _ in range(5000):
                rng.shuffle(items)
                trial = result[-1:] + items
                if all(a['uid']!=b['uid'] for a,b in zip(trial, trial[1:])) and all(
                        len({t['question'] for t in trial[j:j+4]})>1 for j in range(len(trial)-3)):
                    break
            else:
                raise ValueError('Cannot order trials')
            for i,t in enumerate(items):
                fields = ('id', 'question', 'answer', 'boundary', 'uid', 'view', 'primary_mm', 'backup_mm')
                mode = MODES[modes[block-1 if block else i]]
                result.append(dict({k:t[k] for k in fields}, mode=mode, block=block, practice=not block))
        return result

    def stimulus(self, entry):
        """Explicit allowlist. Return a fresh copy, never the stored answer key."""
        mode = entry['mode']
        t = self._items[entry['id']]
        _check(mode in MODES and entry['question']==t['question'], 'invalid condition')
        scene = self._deck['scenes'][t['uid']]
        points = scene['P1' if mode in ('T0', 'T1') else 'P3'].copy()
        if mode=='T0':
            for start in (0, 42, 84):
                points[start:start+24] = [0.]*24
        return dict(mode=mode, question=t['question'], eye=t['eye'].copy(),
                    look_at=t['look_at'].copy(), points=points, cues=t['cues'].copy(),
                    cubes=scene['cubes'].copy(), color=scene['color'])
