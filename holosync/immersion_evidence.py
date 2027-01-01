"""Observer protocol v3. Validate submissions without access to stimulus labels."""
from __future__ import annotations

import hashlib
import json
import math
import re

NS_MS=1_000_000
STUDY_V3={"version":3, "fixation_ms":800, "display_ms":2400, "deadline_ms":2000}
LOCKED=("answer","response_ns","first_present_ns","display_end_ns","prompt_ns",
        "pose_indices","pose_first_ns","pose_last_ns","pose_frames","pose_count",
        "displayed_frames","early_count","conflict_count","head_samples","frame_gap_ms",
        "tracking_valid","timing_source","world_from_stimulus","device_drop")


def choice_digest(msg):
    data={k:msg.get(k) for k in LOCKED}
    return hashlib.sha256(json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _vector(v,n):
    return (isinstance(v,list) and len(v)==n and
            all(type(x) in (int,float) and math.isfinite(x) and abs(x)<100 for x in v))


def _int(x):
    return type(x) is int and 0<=x<2**63


def check_approval(bank, approval, study_id):
    """A reviewed display manifest binds the frozen files to a particular setup."""
    if (bank.version!=3 or bank.meta.get('simulation_only') is not False
        or not isinstance(approval,dict) or approval.get('sources')!=bank.hashes
        or approval.get('study_id')!=study_id or not str(approval.get('reviewer','')).strip()
        or approval.get('protocol')!=STUDY_V3):
        raise ValueError("Missing or mismatched reviewed study configuration")
    for k in ('build','calibration_id','reference_id'):
        x=approval.get(k)
        if (not isinstance(x,str) or not x.strip() or
            re.search('editor|synthe|simula|mock|rehearsal|unknown|fixture',x,re.I)):
            raise ValueError("Unverified display configuration")
    if not re.fullmatch('[a-f0-9]{64}',approval['reference_id']):
        raise ValueError("Expected a reviewed reference image digest")
    matrix=approval.get('world_from_stimulus')
    if not _vector(matrix,16) or matrix[12:]!=[0,0,0,1]:
        raise ValueError("Expected reviewed display transform")
    from math import isclose
    axes=[matrix[i:i+3] for i in (0,4,8)]
    for i,u in enumerate(axes):
        for j,v in enumerate(axes):
            if not isclose(sum(a*b for a,b in zip(u,v)),float(i==j),abs_tol=.001):
                raise ValueError("Display transform contains scale or shear")
    a,b,c=axes
    if sum(a[i]*(b[(i+1)%3]*c[(i+2)%3]-b[(i+2)%3]*c[(i+1)%3]) for i in range(3))>=0:
        raise ValueError("Expected right-handed to left-handed transform")


def pose_error(msg, animated, first, end):
    indices=msg.get('pose_indices')
    expected=list(range(17)) if animated else [8]
    if (indices!=expected or not all(_int(x) for x in indices)
        or msg.get('pose_count')!=len(expected) or not _int(msg.get('pose_count'))):
        return 'incomplete_pose_set'
    timestamps=[msg.get(k) for k in ('pose_first_ns','pose_last_ns','pose_frames')]
    if not all(isinstance(a,list) and len(a)==len(expected) and all(map(_int,a)) for a in timestamps):
        return 'missing_pose_times'
    begin,finish,frames=timestamps
    if (not _int(msg.get('displayed_frames')) or sum(frames)!=msg['displayed_frames']
        or min(frames)<=0 or not _int(msg.get('device_drop')) or msg['device_drop']!=0):
        return 'missing_keyframes'
    if (begin[0]!=first or finish[-1]>=end
        or any(b>f or ((n==1)!=(b==f)) for b,f,n in zip(begin,finish,frames))
        or any(b<=f for b,f in zip(begin[1:],finish))):
        return 'pose_clock'
    # At least one actual submission of each animation phase in its own time bin.
    if animated:
        duration=STUDY_V3['display_ms']*NS_MS
        if any((t-first)*17//duration!=i for i,t in enumerate(begin)):
            return 'pose_timing'
    samples=msg.get('head_samples')
    if not isinstance(samples,list) or not samples:
        return 'missing_head_samples'
    previous=0
    seen=set()
    for sample in samples:
        if not isinstance(sample,dict):
            return 'invalid_head_sample'
        i,t=sample.get('pose'),sample.get('ns')
        if not _int(i) or i not in indices or not _int(t) or not previous<t<=end:
            return 'head_clock'
        j=indices.index(i)
        if t<begin[j] or t>(end if j==len(indices)-1 else begin[j+1]-1):
            return 'head_pose_mismatch'
        if sample.get('tracked') is not True:
            return 'tracking_lost'
        if not _vector(sample.get('position'),3) or not _vector(sample.get('rotation'),4):
            return 'invalid_head_sample'
        for eye in ('left','right'):
            for key,n in [(eye,3),(eye+'_rotation',4)]:
                if sample.get(key) and not _vector(sample[key],n):
                    return 'invalid_eye_sample'
        seen.add(i)
        previous=t
    if seen!=set(indices):
        return 'missing_head_samples'
    return ''


def evidence_error(msg, row, approval=None):
    """Return a technical invalidity reason. A voluntary skip cannot hide another failure."""
    first,end,prompt,at=(msg.get(k,0) for k in
        ('first_present_ns','display_end_ns','prompt_ns','response_ns'))
    reason=msg.get('invalid_reason') or ''
    if reason and reason!='user_pause':
        return reason
    if msg.get('tracking_valid') is not True:
        return 'tracking_lost'
    if not row.get('first_present_ns') or first!=row['first_present_ns']:
        return 'missing_or_inconsistent_presentation'
    if not all(map(_int,(first,end,prompt,at))):
        return 'invalid_clock'
    if reason=='user_pause' and not prompt:
        return 'user_pause' if not end and not at else 'incomplete_display'
    if not first or end-first<STUDY_V3['display_ms']*NS_MS or prompt<end:
        return 'incomplete_display'
    if (not all(_int(msg.get(k)) for k in ('early_count','conflict_count'))
        or not msg.get('timing_source') or msg.get('frame_gap_ms') is None):
        return 'missing_timing'
    if approval:
        matrix=msg.get('world_from_stimulus')
        if (msg['timing_source']!='unity_before_render_proxy' or not _vector(matrix,16)
            or any(abs(a-b)>1e-5 for a,b in zip(matrix,approval['world_from_stimulus']))):
            return 'display_mismatch'
    problem=pose_error(msg,row['condition'] in 'BD',first,end)
    if problem:
        return problem
    if msg.get('answer')=='T':
        if at or msg.get('confidence'):
            return 'timeout_with_press'
    # Preserve a late press in the audit. Scoring maps it to a timeout and it
    # must never earn a replacement. Presses before the prompt are invalid.
    elif msg.get('answer') not in ('L','R','N','U') or at<prompt:
        return 'response_clock'
    return ''
