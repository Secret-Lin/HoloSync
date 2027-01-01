"""Private, offline scoring for the four-condition Quest observer study.

No code in the presentation client should import this module. The scored files
contain the answer key. Paired summaries are a diagnostic alongside, not a
substitute for, the prespecified mixed models in the exported R script.
"""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


CONDITIONS = {
    'A': ('still', 'panel'), 'B': ('sequence', 'panel'),
    'C': ('still', 'registered'), 'D': ('sequence', 'registered'),
}
PROFILES = ('early', 'middle', 'late', 'broad')
QUESTIONS = (
    'mreq23', 'mreq11', 'mreq15', 'quesi_workload', 'quesi_goal', 'quesi_learning',
    'quesi_familiarity', 'quesi_error', 'tlx_mental', 'tlx_physical', 'tlx_temporal',
    'tlx_performance', 'tlx_effort', 'tlx_frustration', 'discomfort',
)
BOOTSTRAPS = 10_000
SEED = 20270104
HIGH_CONFIDENCE = 4


@dataclass(frozen=True)
class AnalysisPlan:
    """Bind question, baseline and timing to the protocol, never to observed scores."""
    version: int
    baseline: str
    subscale: str
    subscale_title: str
    clock: str

    @property
    def comparison(self):
        return 'D-' + self.baseline

    @property
    def hypotheses(self):
        return {'H1': self.comparison + ' marginal accuracy',
                'H2': self.comparison + ' ' + self.subscale_title,
                'H3': 'D/B higher shared-space rating odds'}


def analysis_plan(version):
    if version == 3:
        return AnalysisPlan(3, 'B', 'quesi_workload', 'low mental workload', 'prompt_ns')
    if version == 1:
        return AnalysisPlan(1, 'C', 'quesi_learning', 'low learning effort', 'first_present_ns')
    raise ValueError(f'Unsupported observer study protocol {version}')


def _read(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(required.split()) <= set(names):
            raise ValueError(f'Invalid headers in {path.name}, required {required}')
        rows = []
        for r in reader:
            if None in r or None in r.values():
                raise ValueError(f'Malformed {path.name}, row {reader.line_num}')
            rows.append({k: v.strip() for k, v in r.items()})
    return rows


def _number(raw, field, lo, hi, *, integer=False):
    if raw in ('', None):
        return None
    x = int(raw) if integer else float(raw)
    if not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f'Out of range {field}: {raw}')
    return x


def _mean(items):
    x = [v for v in items if v is not None]
    return sum(x)/len(x) if x else None


def _percentile(items, q):
    x = [v for v in items if v is not None]
    return float(np.percentile(x, q)) if x else None


def _blocks(path):
    lookup, assigned = {}, set()
    for b in _read(path, 'slot period condition'):
        s, p, c = b['slot'], int(b['period']), b['condition']
        if not s or p not in range(1, 5) or c not in CONDITIONS or (s, p) in lookup or (s, c) in assigned:
            raise ValueError(f'Conflicting block {s} {p} {c}')
        assigned.add((s, c))
        render, presentation = CONDITIONS[c]
        if b.get('render', render) != render or b.get('presentation', presentation) != presentation:
            raise ValueError(f'Inconsistent presentation in {s} {p} {c}')
        data = dict(slot=s, period=p, condition=c, render=render, presentation=presentation)
        for k in QUESTIONS:
            if k.startswith('mreq'):
                data[k] = _number(b.get(k), k, 1, 7, integer=True)
            elif k.startswith('quesi'):
                data[k] = _number(b.get(k), k, 1, 5)
            elif k == 'discomfort':
                data[k] = _number(b.get(k), k, 0, 10)
            else:
                data[k] = _number(b.get(k), k, 0, 100)
        # Require all six axes. Input performance is already keyed high = worse.
        tlx = [data[k] for k in QUESTIONS if k.startswith('tlx_')]
        data['raw_tlx'] = _mean(tlx) if None not in tlx else None
        lookup[s, p] = data
    if not lookup:
        raise ValueError('Empty condition order')
    return lookup


def _adjudicate(row, deadline_ns, plan):
    """First choice only. A late response is a miss, never a technical exclusion."""
    status, reason = row['status'], row.get('invalid_reason', '')
    choice = row['answer']
    present = int(row['first_present_ns'] or 0)
    response = int(row['response_ns'] or 0)
    if status not in ('completed', 'invalid', 'planned', 'began', 'started', 'presented'):
        raise ValueError(f"Unknown status for {row['trial_id']}: {status}")
    if status != 'completed':
        if status == 'invalid':
            return '', None, reason or 'unspecified', present > 0
        if (plan.version == 3 and status == 'started' and row.get('choice_saved') == '1'):
            # Confidence is still open. The checkpoint must remain visible for audit
            # without being scored twice when the final result arrives.
            return '', None, '', present > 0
        if choice or response or reason:
            raise ValueError(f"Unfinished attempt with response {row['trial_id']}")
        return '', None, '', False
    if reason or present <= 0 or choice not in ('L', 'R', 'N', 'U', 'T'):
        raise ValueError(f"Invalid completed record {row['trial_id']}")
    origin = int(row.get(plan.clock) or 0)
    if plan.version == 3 and not present < int(row['display_end_ns'] or 0) <= origin:
        raise ValueError(f"Invalid prompt clock {row['trial_id']}")
    if choice == 'T':
        if response and response < origin + deadline_ns:
            raise ValueError(f"Premature timeout {row['trial_id']}")
        return choice, None, '', True
    if response < origin:
        raise ValueError(f"Invalid response clock {row['trial_id']}")
    elapsed = response - origin
    if elapsed >= deadline_ns:
        return 'T', None, '', True
    return choice, elapsed/1e6, '', True


def _head_motion(raw):
    """Measure the largest displacement from the initial submitted head center."""
    if not raw:
        return 0, None
    payload = json.loads(raw)
    samples = payload.get('head_samples') if isinstance(payload,dict) else None
    if not isinstance(samples, list):
        return 0, None
    centers = []
    for sample in samples:
        if isinstance(sample,dict) and sample.get('tracked') is True:
            point = sample.get('position')
            if (isinstance(point,list) and len(point)==3 and
                    all(type(x) in (int,float) and abs(x)<100 for x in point)):
                centers.append(point)
    peak = max(math.dist(x, centers[0]) for x in centers)*1000 if len(centers)>1 else None
    return len(centers), peak


def _score(root, blocks, deadline_ns, plan, per_block):
    key = {}
    for r in _read(root/'private'/'key.csv', 'stimulus correct profile'):
        stimulus = r['stimulus']
        if stimulus.startswith('W'):
            continue
        profile = 'middle' if r['profile'] == 'mid' else r['profile']
        if not stimulus or stimulus in key or r['correct'] not in ('L', 'R', 'N') or profile not in PROFILES:
            raise ValueError(f'Invalid or duplicate key {stimulus}')
        band = r.get('difficulty', '')
        if plan.version == 3 and band not in (('near','clear') if r['correct']=='N' else ('hit',)):
            raise ValueError(f'Invalid difficulty for {stimulus}')
        key[stimulus] = (r['correct'], profile, band)

    required = ('trial_id slot period trial condition stimulus status first_present_ns '
                'response_ns answer replacement_for')
    if plan.version == 3:
        required += ' prompt_ns display_end_ns presentation_order attempt_order'
    rows = _read(root/'observer_trials.csv', required)
    by_id, primary, used, replaced = {}, {}, set(), set()
    scored = []
    # Validate links independent of file order. Neither a repeated answer nor a
    # better second attempt can replace a valid first response.
    for r in sorted(rows, key=lambda x: bool(x['replacement_for'])):
        tid, item = r['trial_id'], r['stimulus']
        if r.get('practice', '').lower() in ('1', 'true') or r['period'] == '0':
            continue
        s, p, i, c = r['slot'], int(r['period']), int(r['trial']), r['condition']
        if not tid or tid in by_id or not 1 <= i <= per_block:
            raise ValueError(f'Invalid or duplicate trial {tid}')
        block = blocks.get((s, p))
        if not block or block['condition'] != c:
            raise ValueError(f'Trial {tid} conflicts with condition order')
        if item not in key or (s, item) in used:
            raise ValueError(f'Unscorable or repeated stimulus {item} for {s}')
        used.add((s, item))
        target, profile, difficulty = key[item]
        ref = r['replacement_for']
        if ref:
            if (ref in replaced or primary.get((s, p, i)) != ref or
                    by_id[ref]['status'] != 'invalid' or by_id[ref]['profile'] != profile or
                    by_id[ref]['target'] != target or by_id[ref]['difficulty'] != difficulty or
                    by_id[ref]['invalid_reason'] in ('withdrawn', 'user_pause')):
                raise ValueError(f'Invalid replacement {tid} for {ref}')
            replaced.add(ref)
        else:
            if (s, p, i) in primary:
                raise ValueError(f'Duplicate primary position {s} {p} {i}')
            primary[s, p, i] = tid
        answer, rt, reason, exposed = _adjudicate(r, deadline_ns, plan)
        valid = r['status'] == 'completed'
        pose_age = _number(r.get('headset_pose_age_ms'), 'pose age', -1, math.inf)
        data = dict(
            slot=s, period=p, trial=i, condition=c, trial_id=tid, stimulus=item,
            render=block['render'], presentation=block['presentation'], profile=profile, difficulty=difficulty,
            status=r['status'], replacement_for=ref, invalid_reason=reason,
            presented=int(exposed), valid=int(valid), target=target,
            logged_answer=r['answer'], answer=answer, hit=int(answer == target) if valid else None,
            proxy_rt_ms=rt, confidence=_number(r.get('confidence'), 'confidence', 1, 5, integer=True)
            if valid and answer != 'T' else None,
            headset_pose_age_ms=pose_age if pose_age != -1 else None,
            device_drop=_number(r.get('device_drop'), 'device drop', 0, math.inf, integer=True),
            frame_gap_ms=_number(r.get('frame_gap_ms'), 'frame gap', 0, math.inf),
            timing_source=r.get('timing_source',''), rt_origin=plan.clock, build=r.get('build',''),
            calibration_id=r.get('calibration_id',''),
            reference_id=r.get('reference_id',''), choice_saved=int(r.get('choice_saved')=='1'),
            interruption=r.get('interruption',''), tracking_valid=r.get('tracking_valid',''),
        )
        samples, displacement = _head_motion(r.get('telemetry_json')) if plan.version == 3 else (0,None)
        data.update(n_head_samples=samples, peak_head_displacement_mm=displacement)
        # Keep exact device timestamps as decimal integers, never convert ns to float.
        for field in ('first_present_ns','display_end_ns','prompt_ns','response_ns'):
            data[field] = int(r.get(field) or 0) or None
        for field in ('attempt_order','presentation_order','early_count','conflict_count',
                      'pose_count','displayed_frames'):
            data[field] = _number(r.get(field), field, 1 if field.endswith('_order') else 0,
                                  math.inf, integer=True)
        by_id[tid] = data
        scored.append(data)
    if not scored:
        raise ValueError('No formal trial positions')
    _exposure_order(scored, plan)
    return sorted(scored, key=lambda r: (r['slot'], r['period'], r['attempt_order'] or math.inf, r['trial']))


def _exposure_order(scored, plan):
    """An appended make-up item must never count as the original early exposure."""
    groups = defaultdict(list)
    for row in scored:
        groups[row['slot'], row['period']].append(row)
    for key, rows in groups.items():
        if plan.version == 1:
            # Legacy sessions schedule all originals first and append make-ups.
            order = sorted(rows, key=lambda r: (bool(r['replacement_for']), r['trial']
                if not r['replacement_for'] else r['first_present_ns'] or math.inf))
            seen = 0
            for i, row in enumerate(order, 1):
                if row['status'] != 'planned':
                    row['attempt_order'] = i
                if row['first_present_ns']:
                    seen += 1
                    row['presentation_order'] = seen
        else:
            attempted = [r for r in rows if r['attempt_order'] is not None]
            ordered = sorted(attempted, key=lambda r: r['attempt_order'])
            seen = [r for r in ordered if r['presentation_order']]
            if (len(set(r['attempt_order'] for r in ordered)) != len(ordered) or
                    any(r['valid'] and not r['presentation_order'] for r in rows) or
                    any(r['presentation_order'] and not (r['first_present_ns'] and r['attempt_order']) for r in rows) or
                    [r['presentation_order'] for r in seen] != list(range(1,len(seen)+1))):
                raise ValueError(f'Inconsistent exposure order for {key}')
        n_seen = sum(bool(r['presentation_order']) for r in rows)
        for row in rows:
            pos = row['presentation_order']
            row['exposures_in_block'] = n_seen
            row['exposure_from_end'] = n_seen-pos+1 if pos else None


def _measures(rows):
    valid = [r for r in rows if r['valid']]
    attempts = [r for r in rows if r['status'] in ('completed','invalid') and r['invalid_reason'] != 'withdrawn']
    incomplete = [r for r in attempts if not r['valid']]
    invalid = [r for r in incomplete if r['invalid_reason'] != 'user_pause']
    exposed = len(valid) + sum(r['presented'] for r in incomplete)
    correct = [r for r in valid if r['hit']]
    negatives = [r for r in valid if r['target'] == 'N']
    positives = [r for r in valid if r['target'] in ('L','R')]
    explicit = [r for r in valid if r['answer'] in ('L','R','N')]
    rated = [r for r in explicit if r['confidence'] is not None]
    confident = [r for r in rated if r['confidence'] >= HIGH_CONFIDENCE]
    rated_errors = [r for r in rated if not r['hit']]
    dropped = [r['device_drop'] for r in attempts if r['device_drop'] is not None]
    def rate(group, check):
        return _mean(check(r) for r in group)
    def wrong_side(r):
        return r['answer'] in ('L','R') and not r['hit']
    return dict(
        n_attempts=len(attempts), n_valid=len(valid), n_hit=len(correct), n_invalid=len(invalid), n_presented=exposed,
        n_withdrawn_attempts=sum(r['invalid_reason']=='withdrawn' for r in rows),
        n_replacements=sum(bool(r['replacement_for']) for r in valid),
        n_presented_invalid=sum(r['presented'] for r in invalid),
        n_interrupted=len(incomplete)-len(invalid),
        n_user_skip=sum(r['interruption']=='user_pause' for r in valid),
        n_checkpoints=sum(r['choice_saved'] for r in attempts),
        n_after_choice=sum(r['interruption']=='after_choice' for r in attempts),
        n_checkpoints_pending=sum(r['choice_saved'] for r in rows if r['status']=='started'),
        tech_invalid_rate=len(invalid)/len(attempts) if attempts else None,
        accuracy=_mean(r['hit'] for r in valid),
        sensitivity_accuracy=len(correct)/exposed if exposed else None,
        n_explicit=len(explicit), coverage=len(explicit)/len(valid) if valid else None,
        selective_accuracy=_mean(r['hit'] for r in explicit),
        n_explicit_wrong=len(explicit)-len(correct),
        n_uncertain=sum(r['answer']=='U' for r in valid),
        n_timeout=sum(r['answer']=='T' for r in valid),
        uncertainty_rate=rate(valid, lambda r:r['answer']=='U'),
        timeout_rate=rate(valid, lambda r:r['answer']=='T'),
        n_entered=len(positives),
        n_side_hit=sum(r['hit'] for r in positives),
        n_wrong_side=sum(wrong_side(r) for r in positives),
        n_miss=sum(r['answer']=='N' for r in positives),
        side_hit_rate=_mean(r['hit'] for r in positives),
        wrong_side_rate=rate(positives, wrong_side),
        miss_rate=rate(positives, lambda r:r['answer']=='N'),
        n_neither=len(negatives),
        n_false_left=sum(r['answer']=='L' for r in negatives),
        n_false_right=sum(r['answer']=='R' for r in negatives),
        n_false_alarm=sum(r['answer'] in ('L','R') for r in negatives),
        n_correct_rejection=sum(r['hit'] for r in negatives),
        false_alarm_rate=_mean(r['answer'] in ('L','R') for r in negatives),
        correct_rejection_rate=_mean(r['hit'] for r in negatives),
        choice_median_ms=_percentile((r['proxy_rt_ms'] for r in valid), 50),
        correct_median_ms=_percentile((r['proxy_rt_ms'] for r in correct), 50),
        correct_p95_ms=_percentile((r['proxy_rt_ms'] for r in correct), 95),
        confidence_mean=_mean(r['confidence'] for r in valid),
        n_missing_confidence=sum(r['confidence'] is None and r['answer']!='T' for r in valid),
        n_explicit_rated=len(rated), n_errors_rated=len(rated_errors),
        n_high_confidence=len(confident),
        n_high_confidence_wrong=sum(not r['hit'] for r in confident),
        error_given_high_confidence=rate(confident, lambda r:not r['hit']),
        high_confidence_given_error=rate(rated_errors,lambda r:r['confidence']>=HIGH_CONFIDENCE),
        n_early_inputs=sum(r['early_count'] or 0 for r in attempts),
        n_conflicts=sum(r['conflict_count'] or 0 for r in attempts),
        n_pose_age_known=sum(r['headset_pose_age_ms'] is not None for r in attempts),
        n_head_motion_known=sum(r['peak_head_displacement_mm'] is not None for r in valid),
        head_displacement_median_mm=_percentile((r['peak_head_displacement_mm'] for r in valid),50),
        n_drops_known=len(dropped),
        pose_age_p95_ms=_percentile((r['headset_pose_age_ms'] for r in attempts), 95),
        frame_gap_p95_ms=_percentile((r['frame_gap_ms'] for r in attempts), 95),
        device_drops=sum(dropped) if dropped else None,
    )


def _audit_events(events, trials, blocks, practice_ids):
    """Join operator and headset events by immutable identities, including after a reconnect."""
    by_id = {r['trial_id']:r for r in trials}
    ratings, choices, results = set(), set(), set()
    for event in events:
        name,slot,info = event['event'],event['slot'],event.get('detail',{})
        if name == 'operator_ratings':
            key = (slot,info.get('period'))
            values = info.get('values') or {}
            if (key not in blocks or key in ratings or
                    any(values.get(k)!=blocks[key][k] for k in QUESTIONS)):
                raise ValueError(f'Questionnaire event conflicts with block {key}')
            ratings.add(key)
            continue
        if name not in ('choice','result'):
            continue
        token = info.get('token')
        if token in practice_ids:
            continue
        row = by_id.get(token)
        if not row or row['slot']!=slot or token in results:
            raise ValueError(f'Unexpected or duplicate {name} event for {slot}')
        if name == 'choice':
            if token in choices or not row['choice_saved'] or info.get('confidence'):
                raise ValueError(f'Invalid first-choice checkpoint for {slot}')
            choices.add(token)
        else:
            results.add(token)
            if info.get('status')!=row['status'] or (info.get('invalid_reason') or '')!=row['invalid_reason']:
                raise ValueError(f'Attempt status differs from its result event for {slot}')
            if row['valid'] and row['answer']!='T' and (info.get('confidence') or None)!=row['confidence']:
                raise ValueError(f'Confidence differs from its result event for {slot}')
        if ((info.get('answer') or '')!=row['logged_answer'] or
                any((info.get(field) or None)!=row[field] for field in ('response_ns','prompt_ns'))):
            raise ValueError(f'First choice or timing differs from its {name} event for {slot}')
    if choices!={r['trial_id'] for r in trials if r['choice_saved']}:
        raise ValueError('Missing first-choice event')
    if results!={r['trial_id'] for r in trials if r['status'] in ('completed','invalid')
                 and r['invalid_reason']!='withdrawn'}:
        raise ValueError('Missing finalized result event')
    if ratings!={key for key,block in blocks.items() if any(block[k] is not None for k in QUESTIONS)}:
        raise ValueError('Missing questionnaire event')
    return dict(ratings_by_period=[sum(p==i for _,p in ratings) for i in range(1,5)],
                n_choices=len(choices), n_results=len(results))


def _audit(root, manifest, hashes, trials, blocks, plan):
    """Verify the frozen allocation and count withdrawals even between blocks."""
    sources = manifest.get('sources', {})
    if 'observer_trials.csv' in sources:
        archive = 'private/observer_trials.csv'
        hashes[archive] = hashlib.sha256((root/archive).read_bytes()).hexdigest()
        if hashes[archive] != sources['observer_trials.csv']:
            raise ValueError('Archived allocation differs from the manifest')
        planned = {(x['slot'], int(x['period']), int(x['trial'])):(x['condition'], x['stimulus'])
                   for x in _read(root/archive, 'slot period trial condition stimulus')}
        for x in trials:
            pos = (x['slot'], x['period'], x['trial'])
            if not x['replacement_for'] and planned.get(pos) != (x['condition'], x['stimulus']):
                raise ValueError(f'Trial differs from the frozen allocation {pos}')
    withdrawn = {r['slot'] for r in trials if r['invalid_reason']=='withdrawn'}
    events = root/'events.jsonl'
    event_check = None
    if events.is_file():
        hashes['events.jsonl'] = hashlib.sha256(events.read_bytes()).hexdigest()
        with events.open(encoding='utf-8-sig') as stream:
            records = [json.loads(line) for line in stream]
        withdrawn.update(e['slot'] for e in records if e['event']=='operator_withdraw')
        if plan.version == 3:
            practice_ids = set()
            if (root/'practice.csv').is_file():
                hashes['practice.csv'] = hashlib.sha256((root/'practice.csv').read_bytes()).hexdigest()
                practice_ids = {r['trial_id'] for r in _read(root/'practice.csv','trial_id')}
            event_check = _audit_events(records, trials, blocks, practice_ids)
    elif plan.version == 3 and (sources or not manifest['simulated']):
        raise ValueError('Missing observer audit log')
    return withdrawn, event_check


def _holm(values):
    """Holm adjustment keeps the family of three even if a test is unavailable."""
    out = [None] * len(values)
    running = 0.
    for i, (p, index) in enumerate(sorted((p, k) for k,p in enumerate(values) if p is not None)):
        running = max(running, min(1., p*(len(values)-i)))
        out[index] = running
    return out


def _contrast(name, metric, weights, slots, rng):
    diffs = []
    for s in sorted(slots):
        values = [slots[s].get(c, {}).get(metric) for c in weights]
        if None not in values:
            diffs.append(sum(a*b for a,b in zip(values, weights.values())))
    n = len(diffs)
    average = _mean(diffs)
    lo = hi = p = None
    if n >= 2:
        # Each bootstrap draw resamples paired slots, never individual trials.
        boot = rng.choice(diffs, size=(BOOTSTRAPS, n)).mean(axis=1)
        lo, hi = map(float, np.quantile(boot, [.025, .975]))
        se = float(np.std(diffs, ddof=1))/math.sqrt(n)
        if se > 1e-12 and name in ('H1','H2','H3'):
            p = float(2*student_t.sf(abs(average)/se, n-1))
    comparison = ''.join(('+' if coeff>0 else '-') + c for c,coeff in weights.items()).lstrip('+')
    return dict(contrast=name, comparison=comparison, metric=metric, n_pairs=n, estimate=average, lo95=lo,
                hi95=hi, diagnostic_p=p, diagnostic_holm=None)


def _paired(slots, plan):
    rng = np.random.default_rng(SEED)
    dc = {'D':1,'C':-1}
    db = {'D':1,'B':-1}
    primary = {'D':1,plan.baseline:-1}
    secondary = ('spatial_D-B',db) if plan.baseline=='C' else ('time_D-C',dc)
    rows = [
        _contrast('H1', 'accuracy', primary, slots, rng),
        _contrast('H2', plan.subscale, primary, slots, rng),
        _contrast('H3', 'mreq23', db, slots, rng),
        _contrast('sensitivity_'+plan.comparison, 'sensitivity_accuracy', primary, slots, rng),
        _contrast('correct_RT_'+plan.comparison, 'correct_median_ms', primary, slots, rng),
        _contrast(secondary[0], 'accuracy', secondary[1], slots, rng),
        _contrast('time_B-A', 'accuracy', {'B':1,'A':-1}, slots, rng),
        _contrast('spatial_C-A', 'accuracy', {'C':1,'A':-1}, slots, rng),
        _contrast('interaction_(D-C)-(B-A)', 'accuracy', {'D':1,'C':-1,'B':-1,'A':1}, slots, rng),
    ]
    if plan.version == 3:
        for metric in ('coverage','selective_accuracy','uncertainty_rate','false_alarm_rate',
                       'quesi_learning','mreq11','mreq15'):
            rows.append(_contrast('secondary_D-B', metric, db, slots, rng))
    for row, p in zip(rows[:3], _holm([r['diagnostic_p'] for r in rows[:3]])):
        row['diagnostic_holm'] = p
    return rows


def _stratified(trials):
    """Preserve the slot pairing within each secondary contrast."""
    rng = np.random.default_rng(SEED)
    output = []
    for field, levels, metric in [('profile', ('early','late'), 'accuracy'),
                                  ('profile', ('middle','broad'), 'accuracy'),
                                  ('difficulty', ('near',), 'false_alarm_rate'),
                                  ('difficulty', ('clear',), 'false_alarm_rate')]:
        groups = defaultdict(list)
        for row in trials:
            if row[field] in levels:
                groups[row['slot'], row['condition']].append(row)
        slots = defaultdict(dict)
        for (slot,c), group in sorted(groups.items()):
            slots[slot][c] = _measures(group)
        for high,low in ('DB','DC','BA'):
            output.append(_contrast('_'.join(levels), metric, {high:1,low:-1}, slots, rng))
    return output


def _items(trials):
    """Count distinct error-producing items as well as repeated decisions."""
    groups = defaultdict(list)
    for row in trials:
        groups[row['condition'],row['stimulus']].append(row)
    summaries=[]
    for (condition,item), group in sorted(groups.items()):
        target = group[0]['target']
        counts = Counter(r['answer'] for r in group if r['valid'])
        summaries.append(dict(condition=condition, stimulus=item, target=target,
                              profile=group[0]['profile'],difficulty=group[0]['difficulty'],
                              n_valid=sum(counts.values()), n_hit=counts[target],
                              n_false_alarm=counts['L']+counts['R'] if target=='N' else 0,
                              **{a:counts[a] for a in 'LRNUT'}))
    return summaries


def _fmt(x, spec='.2f'):
    return format(x, spec) if x is not None else '—'


def _write_report(out, result):
    simulated = result['simulated']
    plan = analysis_plan(result['protocol_version'])
    timing = ('Measured from the first response prompt after the full preview. This measures choice time after viewing.'
              if plan.version == 3 else 'Measured from first preview submission.')
    note = ('**SIMULATED ONLY.** All slots, responses and ratings are synthetic. '
            'These records verify the workflow. They provide no human performance or immersion evidence. '
            'Repeated views can share an image-based decision. Timings, confidence and questionnaires are test inputs. '
            'Intervals across slots describe this simulation only.'
            if simulated else '**Private observer data.** Check eligibility, calibration, exclusions and questionnaire keys before inference.')
    if result['data_source']=='REHEARSAL':
        note = '**REHEARSAL ONLY.** These records are excluded from study inference.'
    lines = [
        '# Intuitive Immersion | Offline scoring', '', note, '',
        f"Protocol v{plan.version} · {result['formal_per_slot']} planned trials per slot · "
        f"{result['n_complete']}/{result['n_slots']} complete trial sets · "
        f"{result['n_rated']}/{result['n_slots']} complete questionnaire sets",
        '', f"Across {result['n_attempts']} finalized attempts excluding withdrawals, the log contains "
        f"{result['n_valid']} valid trials, {result['n_invalid']} technical failures and "
        f"{result['n_interrupted']} observer interruptions. "
        f"It also records {result['n_withdrawn']} withdrawals and {result['n_pending']} open trials.",
        '', '![Descriptive checks](diagnostics.svg)', '',
        '|Condition|Valid|Correct|Accuracy|Technical failures|Failures counted as misses¹|Uncertain|Timeout|False alarm²|Correct RT³|',
        '|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c, v in result['conditions'].items():
        lines.append(f"|{c} {' / '.join(CONDITIONS[c])}|{v['n_valid']}|{v['n_hit']}|"
                     f"{_fmt(v['accuracy'],'.1%')}|{v['n_invalid']}|{_fmt(v['sensitivity_accuracy'],'.1%')}|"
                     f"{v['n_uncertain']}|{v['n_timeout']}|{_fmt(v['false_alarm_rate'],'.1%')}|"
                     f"{_fmt(v['correct_median_ms'],'.1f')}|")
    lines.extend([
        '', '¹ Sensitivity accuracy includes every presented technical failure or interruption, even if replaced. '
        'Unpresented failures remain in the failure count. Uncertainty and timeouts count as misses in both analyses.',
        '', '² A left or right response on a neither trial is a false alarm. See confusion.csv for all first choices.',
        '', '³ Median milliseconds on correct trials. ' + timing + ' The device uses one monotonic clock. '
        'The rendering timestamp gives a proxy for visual onset.',
        '', '## Decision coverage and errors', '',
        '|Condition|Explicit / valid|Correct among explicit|Correct direction / entries|Wrong side|Missed entry|Errors / high-confidence choices|',
        '|:---|---:|---:|---:|---:|---:|---:|',
    ])
    for c, v in result['conditions'].items():
        lines.append(f"|{c}|{v['n_explicit']}/{v['n_valid']}|{_fmt(v['selective_accuracy'],'.1%')}|"
                     f"{v['n_side_hit']}/{v['n_entered']}|{v['n_wrong_side']}|{v['n_miss']}|"
                     f"{v['n_high_confidence_wrong']}/{v['n_high_confidence']}|")
    lines.extend([
        '', 'Explicit choices are left, right and neither. A missed entry means choosing neither on a left or right trial. '
        f'High confidence means {HIGH_CONFIDENCE} or 5 on a five-point scale. Missing ratings stay missing. '
        'An empty denominator indicates that the corresponding rate is unavailable.',
    ])
    if plan.version == 3:
        lines.extend(['', '![First choices by geometry](decisions.svg)', '',
                      '### Trials with no entry', '',
                      '|Condition|Clearance|Valid|False left|False right|False alarm rate|Correct rejections|Uncertain|Timeout|',
                      '|:---|---|---:|---:|---:|---:|---:|---:|---:|'])
        for v in result['clearance']:
            lines.append(f"|{v['condition']}|{v['difficulty']}|{v['n_neither']}|{v['n_false_left']}|"
                         f"{v['n_false_right']}|{_fmt(v['false_alarm_rate'],'.1%')}|{v['n_correct_rejection']}|"
                         f"{v['n_uncertain']}|{v['n_timeout']}|")
        lines.extend(['','Each rate uses all valid no-entry trials in the indicated band. '
                      'The near band spans 10–24 mm and the clear band 30–95 mm in the simulated geometry.',
                      '', '### Concentration of errors across items', '',
                      '|Display|Distinct items with valid choices|Items with false alarms|Items with uncertain choices|',
                      '|:---|---:|---:|---:|'])
        for c,v in result['conditions'].items():
            lines.append(f"|{c}|{v['items_valid']}|{v['items_false_alarm']}|{v['items_uncertain']}|")
        lines.extend(['','Each item counts once per display if it has at least one such choice. '
                      'The private items.csv table identifies repeated responses to the same stimulus.',
                      '', '### Protocol checks', '',
                      '|Saved first choices in finalized attempts|Disconnected after choice|Pending first choices|Valid replacements|',
                      '|---:|---:|---:|---:|',
                      f"|{result['n_checkpoints']}|{result['n_after_choice']}|{result['n_checkpoints_pending']}|{result['n_replacements']}|",
                      '', '|Display|Technical / attempts|Shown failures|Early presses|Conflicts|Missing confidence|Median head movement (mm)|Frame gap P95 (ms)|',
                      '|:---|---:|---:|---:|---:|---:|---:|---:|'])
        for c, v in result['conditions'].items():
            lines.append(f"|{c}|{v['n_invalid']}/{v['n_attempts']}|{v['n_presented_invalid']}|{v['n_early_inputs']}|"
                         f"{v['n_conflicts']}|{v['n_missing_confidence']}|{_fmt(v['head_displacement_median_mm'])}|"
                         f"{_fmt(v['frame_gap_p95_ms'])}|")
        lines.extend(['','Head movement is the peak displacement from the first tracked head center in each valid trial '
                     'with at least two samples. A timeout needs no confidence rating.'])
        if result['event_check']:
            check = result['event_check']
            counts = ', '.join(map(str,check['ratings_by_period']))
            lines.extend(['',f"The audit matched {check['n_choices']} saved first choices and "
                          f"{check['n_results']} final results to formal attempts. "
                          f"Questionnaire counts for periods 1 through 4 were {counts}."])
    lines.extend([
        '', '## Paired diagnostics', '',
        '|Contrast|Measure|Pairs|Difference|95% interval|',
        '|:---|:---|---:|---:|---:|',
    ])
    for row in result['contrasts'] + result['stratified_contrasts']:
        ratio = 'accuracy' in row['metric'] or row['metric'].endswith('_rate') or row['metric']=='coverage'
        def fmt(x):
            return '—' if x is None else f'{100*x:.2f} pp' if ratio else f'{x:.2f}'
        label = row['contrast']
        if row['comparison'] not in label and not label.startswith('interaction'):
            label += ' '+row['comparison']
        lines.append(f"|{label}|{row['metric']}|{row['n_pairs']}|{fmt(row['estimate'])}|"
                     f"{fmt(row['lo95'])} to {fmt(row['hi95'])}|")
    lines.extend([
        '', f'H1 compares D with {plan.baseline} on accuracy. H2 compares D with {plan.baseline} on {plan.subscale_title}. '
        'H3 compares D with B on the shared-space item. Differences in proportions use percentage points (pp). '
        'The H3 paired score difference is descriptive. No composite immersion score is computed.',
        '', 'Each available slot contributes one paired difference. The intervals use 10,000 percentile '
        'bootstrap draws over these differences. Missing responses and ratings are never imputed. '
        'The block table retains incomplete slots. A dash denotes insufficient observations.',
        '', 'The CSV paired t checks and three-way Holm adjustment are diagnostics. '
        'See scipy_models.md after model fitting. The separate mixed_models.R script checks the H1 binomial '
        'and H3 ordinal models, paired H2 and their joint Holm adjustment. '
        'Inspect convergence, sparsity and proportional odds before interpreting any fit.',
        '', '## Data checks', '',
        '- trials_scored.csv contains first-choice scoring and technical failures, excluding practice.',
        '- blocks.csv contains keyed QUESI scores and separate MREQ items. TLX performance must be entered '
        'as higher burden. Ratings are summarized only when recorded.',
        '- profiles.csv uses actual exposure order. Last-four summaries require at least eight presentations '
        'to avoid overlapping the first four. Legacy exports reconstruct that order from scheduled items and appended replacements.',
        '- conditions.csv includes pooled choices and ratings. Technical measures cover finalized attempts '
        'including failures, excluding withdrawals. Coverage fields show the number with telemetry. '
        'rating_counts.csv preserves all MREQ response levels.',
        '- summary.json includes input checksums and invalidation counts. Keep every scored output private.',
    ])
    if result['invalid_reasons']:
        lines.extend(['', '### Invalidations', ''])
        lines.extend(f'- {str(k).replace(chr(10), " ")} — {n}' for k,n in result['invalid_reasons'].items())
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def _chart(out, result):
    """Pure SVG keeps the private report portable and works on a headless PC."""
    badge = result['data_source'] + ('   /   WORKFLOW CHECK ONLY' if result['simulated'] else '   /   DESCRIPTIVE ONLY')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="290" viewBox="0 0 940 290">',
           '<rect width="940" height="290" fill="#fff"/>',
           '<g font-family="Arial,sans-serif" fill="#252B30" font-size="15">',
           f'<text x="20" y="26" font-weight="bold" fill="#896231">{badge}</text>',
           '<text x="20" y="54">Display</text>']
    plan = analysis_plan(result['protocol_version'])
    for i, (field, limit, title) in enumerate([
            ('accuracy', 1, 'First choice (%)'), (plan.subscale, 5, plan.subscale_title.capitalize()+' (1–5)'),
            ('mreq23', 7, 'Shared space (1–7)')]):
        x = 232+i*236
        svg.append(f'<text x="{x}" y="54">{title}</text>')
        for k, (c, row) in enumerate(result['conditions'].items()):
            y = 78 + k*42
            if i == 0:
                name = ' / '.join(CONDITIONS[c])
                svg.append(f'<text x="20" y="{y+13}">{c}   {name}</text>')
            value = row[field]
            color = '#326C90' if c in 'BD' else '#A6B4BD'
            svg.append(f'<rect x="{x}" y="{y}" width="148" height="17" fill="#edf0f2"/>')
            if value is not None:
                svg.append(f'<rect x="{x}" y="{y}" width="{148*value/limit:.2f}" height="17" fill="{color}"/>')
            label = _fmt(value,'.1%' if i==0 else '.2f')
            svg.append(f'<text x="{x+155}" y="{y+13}">{label}</text>')
    svg.append('<text x="20" y="267" fill="#326C90">Blue shows 17 poses. Grey shows a frozen pose. '
               'Accuracy pools trials. Ratings average available blocks.</text></g></svg>')
    (out/'diagnostics.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')


def _choice_chart(out, result):
    """Show how explicit mistakes and abstention differ across the two negative strata."""
    fields = [('Correct','#20746d'), ('Wrong','#bf6039'), ('Unsure','#bba15c'), ('Timeout','#6c7a99')]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="664" viewBox="0 0 1000 664">',
           '<rect width="1000" height="664" fill="white"/>',
           '<g font-family="Arial,sans-serif" fill="#252B30" font-size="16">',
           '<text x="24" y="32" font-weight="bold">First choices by geometry</text>',
           f'<text x="977" text-anchor="end" y="32" fill="#896231">{result["data_source"]} / '
           + ('WORKFLOW CHECK ONLY' if result['simulated'] else 'DESCRIPTIVE ONLY') + '</text>',
           '<text x="24" y="72">Display</text><text x="112" y="72">Share of valid trials</text>']
    for k,(name,color) in enumerate(fields):
        x=637+96*k
        svg += [f'<rect x="{x-12}" y="60" width="12" height="12" fill="{color}"/>',
                f'<text x="{x+5}" y="72">{name}</text>']
    for i, (band,title) in enumerate([('hit','Entry into the left or right region'),
                                   ('near','No entry, 10–24 mm clearance'),
                                   ('clear','No entry, 30–95 mm clearance')]):
        y=100+i*178
        svg += [f'<rect x="24" y="{y-16}" width="952" height="24" fill="#edf0f2"/>',
                f'<text x="32" y="{y+2}" font-weight="bold">{title}</text>']
        for j,c in enumerate(CONDITIONS):
            v=result['choices_by_band'][c][band]
            yrow=y+35+j*34
            svg.append(f'<text x="32" y="{yrow}">{c}</text>')
            x=112
            svg.append(f'<rect x="{x}" y="{yrow-14}" width="479" height="17" fill="#edf0f2"/>')
            for k, ((_,color),field) in enumerate(zip(fields,('n_hit','n_explicit_wrong','n_uncertain','n_timeout'))):
                count=v[field]
                width=479*count/v['n_valid'] if v['n_valid'] else 0
                svg += [f'<rect x="{x:.3f}" y="{yrow-14}" width="{width:.3f}" height="17" fill="{color}"/>',
                        f'<text x="{661+96*k}" text-anchor="middle" y="{yrow}">{count}</text>']
                x+=width
    svg += ['<text x="24" y="643" font-size="14">Numbers are counts. A and B use a panel. C and D use the workspace. B and D show continuous motion.</text></g></svg>']
    (out/'decisions.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')


def analyze(root: Path, out: Path):
    """Join private geometry labels only after recording. Returns JSON-safe diagnostics."""
    root, out = Path(root), Path(out)
    if out.resolve() == root.resolve():
        raise ValueError('Use a separate private output directory')
    paths = ('manifest.json', 'observer_trials.csv', 'condition_order.csv', 'private/key.csv')
    hashes = {f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in paths}
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    simulated = manifest.get('simulated')
    if not isinstance(simulated, bool):
        raise ValueError('Manifest requires an explicit boolean simulated flag')
    if 'mode' in manifest and (manifest['mode'] not in ('rehearsal','study','simulated') or
                               simulated != (manifest['mode']!='study')):
        raise ValueError('Conflicting data source flags in manifest')
    source = 'REHEARSAL' if manifest.get('mode')=='rehearsal' else ('SIMULATED' if simulated else 'OBSERVED')
    expected = manifest.get('sources', {}).get('key.csv')
    if expected is not None and expected != hashes['private/key.csv']:
        raise ValueError('Private scoring key differs from the material manifest')
    protocol = manifest.get('protocol', {})
    plan = analysis_plan(protocol.get('version', 1))
    counts = manifest.get('counts', {})
    per_block = int(counts.get('per_block', 12))
    formal = int(counts.get('formal', per_block*len(CONDITIONS)))
    if per_block < 1 or formal != per_block*len(CONDITIONS):
        raise ValueError('Conflicting number of formal positions')
    if (out/'summary.json').is_file():
        previous = json.loads((out/'summary.json').read_text(encoding='utf-8'))
        if previous.get('data_source') != source or previous.get('protocol_version',1) != plan.version:
            raise ValueError('Simulated, rehearsal and observed reports need separate output folders')
    deadline_ms = int(protocol.get('deadline_ms', 4000 if plan.version == 1 else 0))
    if deadline_ms <= 0:
        raise ValueError('Invalid response deadline')
    blocks = _blocks(root/'condition_order.csv')
    trials = _score(root, blocks, deadline_ms*1_000_000, plan, per_block)
    withdrawn, event_check = _audit(root, manifest, hashes, trials, blocks, plan)
    if hashes != {f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in hashes}:
        raise ValueError('Input changed during analysis. Score a stable export.')

    by_block, by_condition, by_slot = defaultdict(list), defaultdict(list), defaultdict(dict)
    for r in trials:
        by_block[r['slot'], r['period']].append(r)
        by_condition[r['condition']].append(r)
    for (s,p), block in sorted(blocks.items()):
        block['withdrawn'] = int(s in withdrawn)
        block['ratings_complete'] = int(all(block[k] is not None for k in QUESTIONS))
        block.update(_measures(by_block[s,p]))
        by_slot[s][block['condition']] = block
    conditions, profiles, confusion, ratings, clearance, bands = {}, [], [], [], [], {}
    items = _items(trials)
    for c in CONDITIONS:
        group = by_condition[c]
        conditions[c] = summary = _measures(group)
        scored_items = [item for item in items if item['condition']==c and item['n_valid']]
        summary.update(items_valid=len(scored_items),
                       items_false_alarm=sum(r['n_false_alarm']>0 for r in scored_items),
                       items_uncertain=sum(r['U']>0 for r in scored_items))
        scores = [b for b in blocks.values() if b['condition']==c]
        for k in (*QUESTIONS, 'raw_tlx'):
            available = [b[k] for b in scores if b[k] is not None]
            summary[k] = _mean(available)
            summary[k+'_n'] = len(available)
            if k.startswith('mreq'):
                for score in range(1, 8):
                    ratings.append(dict(condition=c, item=k, rating=score, count=available.count(score)))
        counts = Counter((r['target'], r['answer']) for r in group if r['valid'])
        for target in 'LRN':
            confusion.append(dict(condition=c, target=target, **{a:counts[target,a] for a in 'LRNUT'}))
        if plan.version == 3:
            bands[c] = {band:_measures([r for r in group if r['difficulty']==band])
                        for band in ('hit','near','clear')}
            for band in ('near','clear'):
                clearance.append(dict(condition=c, difficulty=band, **bands[c][band]))
        subsets = {pr:[r for r in group if r['profile']==pr] for pr in PROFILES}
        subsets.update(first_block=[r for r in group if r['period']==1],
                       first_four=[r for r in group if r['presentation_order'] and r['presentation_order']<=4],
                       last_four=[r for r in group if r['exposure_from_end'] and r['exposure_from_end']<=4
                                  and r['exposures_in_block']>=8])
        for name, subset in subsets.items():
            profiles.append(dict(condition=c, subset=name, **_measures(subset)))
    overall = _measures(trials)
    pending = sum(not r['valid'] and r['status']!='invalid' for r in trials)
    results = dict(
        simulated=simulated, data_source=source, n_slots=len(by_slot), n_withdrawn=len(withdrawn),
        n_rated=sum(sum(b['ratings_complete'] for b in x.values()) == 4 for x in by_slot.values()),
        n_complete=sum(sum(b['n_valid'] for b in x.values()) == formal for x in by_slot.values()),
        formal_per_slot=formal,
        n_pending=pending, unrecorded_positions=formal*len(by_slot)-sum(not t['replacement_for'] for t in trials),
        **overall, conditions=conditions, contrasts=_paired(by_slot, plan),
        protocol_version=plan.version, analysis_plan=asdict(plan), hypotheses=plan.hypotheses,
        high_confidence_cutoff=HIGH_CONFIDENCE, clearance=clearance, choices_by_band=bands,
        stratified_contrasts=_stratified(trials) if plan.version == 3 else [],
        invalid_reasons=dict(Counter(r['invalid_reason'] for r in trials if r['invalid_reason'])),
        bootstrap_replicates=BOOTSTRAPS, seed=SEED, deadline_ms=deadline_ms,
        input_sha256=hashes, event_check=event_check, mixed_models_fitted=False, report=str((out/'report.md').resolve()),
    )
    out.mkdir(exist_ok=True, parents=True)
    files = {'trials_scored':trials, 'blocks':list(blocks.values()),
             'conditions':[dict(condition=c, **v) for c,v in conditions.items()],
             'confusion':confusion, 'profiles':profiles, 'rating_counts':ratings, 'contrasts':results['contrasts']}
    if plan.version == 3:
        files.update(items=items, clearance=clearance, stratified_contrasts=results['stratified_contrasts'])
    for name, vals in files.items():
        with (out/f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=['data_source', *vals[0]])
            w.writeheader()
            for row in vals:
                w.writerow(dict(data_source=source, **row))
    _chart(out, results)
    if plan.version == 3:
        _choice_chart(out, results)
    _write_report(out, results)
    (out/'mixed_models.R').write_text(_model_script(plan), encoding='utf8')
    (out/'summary.json').write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                                    encoding='utf8')
    return results


def _model_script(plan):
    # Factor levels below put registered before panel and still before sequence.
    # D-B uses +registered -panel within sequence. D-C uses +sequence -still.
    if plan.baseline == 'B':
        h1 = "~ display | render), list(DB=c(1,-1))"
        keep = "render=='sequence'"
    else:
        h1 = "~ render | display), list(DC=c(-1,1))"
        keep = "display=='registered'"
    return (_MODELS.replace('@h1@',h1).replace('@keep@',keep)
            .replace('@scale@',plan.subscale).replace('@baseline@',plan.baseline)
            .replace('@compare@',plan.comparison).replace('@scale_title@',plan.subscale_title))


# Optional export for an independent R environment. Python scoring has no
# runtime dependency on R. Fit only after the study, eligibility and exclusions
# are locked. This template does not certify a fit or replace model checks.
_MODELS = r"""# Run Rscript mixed_models.R from this private report directory.
# Requires lme4, emmeans, ordinal. No installation, downloads or data uploads.
library(lme4)
library(emmeans)
library(ordinal)
load_data <- function(path) {
  d <- read.csv(path, fileEncoding = 'UTF-8-BOM', na.strings = '', stringsAsFactors = FALSE)
  d$slot <- factor(d$slot)
  d$period <- factor(d$period)
  d
}
tr <- subset(load_data('trials_scored.csv'), valid == 1)
bl <- load_data('blocks.csv')
src <- unique(c(tr$data_source, bl$data_source))
stopifnot(length(src) == 1, nrow(tr)>0, nlevels(droplevels(tr$slot)) > 1)
if (src != 'OBSERVED') warning('Workflow check only. This is not a human study.')
tr$stimulus <- factor(tr$stimulus)
tr$profile <- factor(tr$profile)
tr$render <- factor(tr$render, levels=c('still','sequence'))
tr$display <- factor(tr$presentation, levels=c('registered','panel'))
h1 <- glmer(hit ~ render*display + period + profile + (1|slot) + (1|stimulus),
            data=tr, family=binomial())
if (isSingular(h1)) warning('H1 singular fit. Review before interpretation.')
# Response probability at zero random effects, equally standardized across
# periods and detour profiles. Regrid before averaging on the response scale.
rg <- regrid(ref_grid(h1), transform='response')
d1 <- as.data.frame(summary(contrast(emmeans(rg, @h1@),
                            infer=c(TRUE,TRUE), level=.95))
d1 <- subset(d1, @keep@)
stopifnot(nrow(d1)==1)
lo <- grep('LCL$|lower.CL$',names(d1), value=TRUE)
hi <- grep('UCL$|upper.CL$',names(d1), value=TRUE)
stopifnot(length(lo)==1,length(hi)==1)
subscale <- function(arm) {
  subset(bl, condition==arm & !is.na(@scale@), select=c(slot,@scale@))
}
paired <- merge(subscale('D'), subscale('@baseline@'), by='slot', suffixes=c('.D','.@baseline@'))
h2 <- t.test(paired$@scale@.D, paired$@scale@.@baseline@, paired=TRUE)
# Positive coefficient means greater cumulative odds of a higher score.
bl <- subset(bl, !is.na(mreq23))
bl$rating <- ordered(bl$mreq23)
bl$render <- factor(bl$render, levels=c('sequence','still'))
bl$display <- factor(bl$presentation, levels=c('panel','registered'))
h3 <- clmm(rating ~ render*display + period + (1|slot), data=bl, link='logit',
           Hess=TRUE, nAGQ=7)
j <- 'displayregistered'
beta <- coef(h3)[j]
se <- sqrt(vcov(h3)[j,j])
stopifnot(is.finite(beta),is.finite(se),se>0)
coefs <- data.frame(
  data_source=src, hypothesis=c('H1','H2','H3'),
  contrast=c('@compare@ accuracy','@compare@ @scale_title@','D/B shared-space odds'),
  estimate=c(d1$estimate,h2$estimate,exp(beta)),
  lo95=c(d1[[lo]],h2$conf.int[1],exp(beta-qnorm(.975)*se)),
  hi95=c(d1[[hi]],h2$conf.int[2],exp(beta+qnorm(.975)*se)),
  p=c(d1$p.value,h2$p.value,2*pnorm(-abs(beta/se))))
stopifnot(all(is.finite(coefs$p)))
coefs$p_holm <- p.adjust(coefs$p, method='holm')
write.csv(coefs,'mixed_estimates.csv',row.names=FALSE)
print(coefs)
# Proportional odds diagnostic. Inspect threshold-specific effects, sparse
# cells, singularity and convergence. These fits are not extra hypotheses.
threshold_check <- function(cut) {
  z <- transform(bl, over=as.integer(mreq23>cut))
  if (length(unique(z$over))<2) return(c(logOR=NA_real_,SE=NA_real_))
  mod <- glmer(over ~ render*display + period + (1|slot),data=z,family=binomial())
  c(logOR=unname(fixef(mod)[j]),SE=sqrt(vcov(mod)[j,j]))
}
check <- data.frame(data_source=src,cut=1:6,t(vapply(1:6,threshold_check,numeric(2))))
write.csv(check,'ordinal_diagnostic.csv',row.names=FALSE)
capture.output(src,summary(h1),h2,summary(h3),table(bl$condition,bl$rating),
               check,sessionInfo(),file='model_checks.txt')
"""
