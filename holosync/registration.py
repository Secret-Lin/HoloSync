"""Versioned registration files and offline, time-aligned rigid-transform replay."""
import json
import math
from pathlib import Path
from .spatial import RigidTransform


def validate(data, device_id, world_id, now):
    if data.get('schema_version') != 1 or data.get('units') != 'm' or data.get('frame_id') != 'ots_world':
        raise ValueError('Unsupported schema, units or global frame')
    if data.get('device_id') != device_id or data.get('local_world_id') != world_id:
        raise ValueError('Device/world mismatch: re-registration required')
    if data.get('source') not in ('synthetic', 'calibrated'):
        raise ValueError('Explicit registration source required')
    expires = data.get('expires_unix_seconds')
    if type(expires) not in (int, float) or not math.isfinite(expires):
        raise ValueError('Finite expiry required')
    if data['source'] == 'calibrated' and expires <= now:
        raise ValueError('Calibration expired')
    if data['source'] == 'calibrated' and (data.get('quality_status') != 'accepted' or
            not data.get('calibration_id') or not data.get('pose_frame_id')):
        raise ValueError('Calibration quality/provenance missing or rejected')
    pose = data['global_from_local']
    q = pose['rotation']
    if len(q) != 4 or abs(math.hypot(*q)-1) > .001:
        raise ValueError('Unit quaternion required')
    return RigidTransform(pose['position'], q)


def estimate(global_from_marker, device_from_marker, local_from_device):
    return global_from_marker.compose(device_from_marker.inverse()).compose(local_from_device.inverse())


def replay(path, max_skew_seconds=.02):
    """Inputs must already use metres, protocol axes, and the SAME clock domain."""
    results = []
    previous = None
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        stamp, other = row['global_time'], row['local_time']
        if not all(type(t) in (int, float) and math.isfinite(t) for t in (stamp, other)):
            raise ValueError('Finite timestamps required')
        if previous is not None and stamp <= previous:
            raise ValueError('Replay timestamps must increase')
        previous = stamp
        if not row.get('same_clock_domain') or abs(stamp-other) > max_skew_seconds:
            results.append({'time': stamp, 'status': 'Invalid', 'reason': 'clock domain or time skew'})
            continue
        if not row.get('tracking_valid'):
            results.append({'time': stamp, 'status': 'Invalid', 'reason': 'tracking lost'})
            continue
        transforms = [RigidTransform(**row[key]) for key in ('global_from_marker', 'device_from_marker', 'local_from_device')]
        pose = estimate(*transforms)
        results.append({'time': stamp, 'status': 'Valid', 'local_world_id': row['local_world_id'],
                        'position': pose.position, 'rotation': pose.rotation})
    return results
