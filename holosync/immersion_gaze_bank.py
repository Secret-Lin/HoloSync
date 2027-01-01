"""Reader for a private v4 manifest and its indexed frame archive."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import struct

VERSION = 4
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / 'artifacts' / 'immersion_gaze' / 'bank'
MODES = 'CDE'
PNG_HEADER = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + struct.pack('>IIBB', 640, 684, 8, 2)
PNG_END = b'\x00\x00\x00\x00IEND\xaeB\x60\x82'
STAGES = 'abc'


def _check(condition, description):
    if not condition:
        raise ValueError('Immersion bank: ' + description)


def _digest(blob):
    return hashlib.sha256(blob).hexdigest()


def _id(obj):
    return _digest(json.dumps(obj, separators=(',', ':'), sort_keys=True,
                              allow_nan=False).encode('utf8'))


def _image_ok(blob, sha):
    return (blob.startswith(PNG_HEADER) and blob.endswith(PNG_END)
            and _digest(blob) == sha)


class Bank:
    """Immutable, fully checked archive. Caller owns each sequence copy."""
    version = VERSION

    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)
        raw = json.loads((self.root / 'bank.json').read_bytes())
        self.id = raw.pop('id')
        _check(raw['version'] == self.version and _id(raw) == self.id,
               'wrong version or manifest digest mismatch')
        digest = raw['data_sha256']
        _check(re.fullmatch('[a-f0-9]{64}', digest), 'invalid data digest')
        self._data = self.root / (digest + '.bin')
        self._offsets = raw['offsets']
        self._entries = raw['entries']
        self._orders = raw['orders']
        self._playback = raw['playback']
        self._validate()
        file_hash = hashlib.sha256()
        with self._data.open('rb') as stream:
            for sha, (pos, size) in self._offsets.items():
                _check(pos == stream.tell() and 0 < size <= 2_000_000, 'invalid offset')
                blob = stream.read(size)
                _check(len(blob) == size and _image_ok(blob, sha), 'invalid frame')
                file_hash.update(blob)
            _check(not stream.read(1) and file_hash.hexdigest() == digest, 'invalid payload')

    def _validate(self):
        _check(len(self._entries) == 126 and set(self._entries) == set(self._playback),
               'incomplete layout bank')
        _check(len(self._orders) == 2, 'missing notification condition')
        used, frames = set(), set()
        for k, item in self._entries.items():
            v = item['info']
            ticks = item['ticks']
            _check(item['key'] == k and item['method'] in MODES and item['practice'] == v['practice']
                   and item['offered'] == v['offered'] and item['offered'] in (1, 2, 3)
                   and item['offered'] & (1 << (v['preferred'] - 1))
                   and all(v[w] | item['offered'] == item['offered']
                           for w in ('valid0', 'valid1', 'alternate')), 'invalid task')
            _check(ticks == v['ticks'] and len(ticks) in (8, 15)
                   and ticks == [(ticks[0] + i) % 61 for i in range(len(ticks))], 'invalid phase')
            clips = self._playback[k]
            _check(set(clips) == set(STAGES) and
                   [len(clips[s]) for s in STAGES] == [61, len(ticks), 61], 'invalid clips')
            for clip in clips.values():
                frames.update(clip)
        _check(frames == set(self._offsets), 'missing or unused frame')
        for forms in self._orders:
            _check(len(forms) == 6, 'missing order')
            for order in forms:
                used.update(order)
                seq = [self._entries[k] for k in order]
                _check(len(order) == len({e['info']['layout'] for e in seq}) == 21,
                       'repeated or missing layout')
                _check(all(e['block'] == (0 if i < 3 else 1 + (i-3)//6)
                           and e['practice'] == (i < 3) for i, e in enumerate(seq)), 'bad block')
                _check(Counter(e['method'] for e in seq[:3]) == Counter(MODES) and
                       all(e['method'] == seq[e['block']-1]['method'] for e in seq[3:]),
                       'unbalanced order')
            _check(len({tuple(self._entries[k]['method'] for k in form[:3])
                        for form in forms}) == 6, 'duplicate treatment order')
        _check(used == set(self._entries), 'unused entry')
        for a, b in zip(*self._orders):
            for x, y in zip(a, b):
                p, q = self._entries[x], self._entries[y]
                _check(p['method'] == q['method'] and p['info'] == q['info'],
                       'mismatched notification conditions')
                changed = p['info']['prior'] != p['info']['current']
                _check(all((self._playback[x][s] != self._playback[y][s])
                           == (s == 'b' and changed) for s in STAGES), 'wrong cue timing')

    def sequence(self, banner: bool, order: int):
        if type(banner) is not bool or type(order) is not int or not 1 <= order <= 6:
            raise ValueError('Expected boolean banner and order 1..6')
        return [deepcopy(self._entries[k]) for k in self._orders[int(banner)][order-1]]

    def frames(self, entry, stage: str):
        key = entry['key']
        _check(stage in ('a', 'b', 'c') and self._entries.get(key) == entry,
               'invalid stage or altered entry')
        frames = []
        with self._data.open('rb') as file:
            for sha in self._playback[key][stage]:
                pos, n = self._offsets[sha]
                if file.tell() != pos:
                    file.seek(pos)
                blob = file.read(n)
                _check(_image_ok(blob, sha), 'frame modified after validation')
                frames.append(blob)
        return frames
