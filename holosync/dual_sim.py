"""Real local WebSocket experiment; synthetic registration, no headset required."""
import asyncio
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from .demo import hello, command, receive
from .server import CollaborationServer
from .spatial import RigidTransform


def yaw(degrees):
    a = math.radians(degrees) / 2
    return (0, math.sin(a), 0, math.cos(a))


def reference_local(position, angle, origin, heading):
    # Independent analytic yaw inverse, not RigidTransform.inverse().
    x, y, z = (p-o for p, o in zip(position, origin))
    a = math.radians(heading)
    return RigidTransform((math.cos(a)*x-math.sin(a)*z, y,
                           math.sin(a)*x+math.cos(a)*z), yaw(angle-heading))


def errors(actual, expected):
    distance = math.dist(actual.position, expected.position)
    # q and -q encode the same orientation; chord angle is stable near zero.
    chord = min(math.dist(actual.rotation, expected.rotation),
                math.dist(actual.rotation, tuple(-v for v in expected.rotation)))
    return distance, math.degrees(4*math.asin(min(1, chord/2)))


async def snapshot_at(socket, revision):
    async with asyncio.timeout(5):
        while True:
            snapshot = await receive(socket, 'snapshot')
            if snapshot['revision'] >= revision:
                return snapshot


async def run():
    origins = [(0.5, 0.2, -0.5), (2., -0.3, 1.)]
    headings = [-30, 90]
    names = ['Quest simulated', 'HL2 simulated']
    registrations = [RigidTransform(p, yaw(h)) for p, h in zip(origins, headings)]
    frames = []
    service = CollaborationServer()
    async with serve(service.handle, '127.0.0.1', 0) as server:
        uri = f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}'
        async with connect(uri) as q, connect(uri) as h:
            sockets = [q, h]
            for socket, name in zip(sockets, names):
                await hello(socket, name)
            ack = await command(q, 'create', pose={'position': [1, 1, 2], 'rotation': yaw(0), 'scale': [.15]*3})
            obj = ack['object']
            for socket in sockets:
                await snapshot_at(socket, ack['revision'])
            for owner in range(2):
                ack = await command(sockets[owner], 'acquire', object_id=obj['object_id'], expected_revision=obj['revision'])
                obj = ack['object']
                for step in range(13):
                    phase = (owner*13+step)/25
                    position = (1+math.sin(phase*2*math.pi)*.6, 1+phase*.4, 2+phase*.8)
                    angle = phase*270
                    local = reference_local(position, angle, origins[owner], headings[owner])
                    sent = registrations[owner].compose(local)
                    ack = await command(sockets[owner], 'update', object_id=obj['object_id'], expected_revision=obj['revision'],
                                        pose={'position': sent.position, 'rotation': sent.rotation, 'scale': [.15]*3})
                    obj = ack['object']
                    views = []
                    for i, socket in enumerate(sockets):
                        snap = await snapshot_at(socket, ack['revision'])
                        observed = next(o for o in snap['objects'] if o['object_id'] == obj['object_id'])
                        pose = observed['pose']
                        global_pose = RigidTransform(pose['position'], pose['rotation'])
                        local_pose = registrations[i].inverse().compose(global_pose)
                        expected = reference_local(position, angle, origins[i], headings[i])
                        local_error = errors(local_pose, expected)
                        global_error = errors(global_pose, RigidTransform(position, yaw(angle)))
                        if max(local_error[0], global_error[0]) > 1e-8 or max(local_error[1], global_error[1]) > 1e-6:
                            raise AssertionError(f'{names[i]} pose mismatch: {local_error}, {global_error}')
                        if observed['owner'] != names[owner] or pose['scale'] != [.15]*3:
                            raise AssertionError('Ownership or scale mismatch')
                        views.append({'position': local_pose.position, 'rotation': local_pose.rotation,
                                      'yaw': angle-headings[i], 'position_error_m': max(local_error[0], global_error[0]),
                                      'rotation_error_deg': max(local_error[1], global_error[1])})
                    frames.append({'owner': names[owner], 'revision': ack['revision'], 'global_position': position,
                                   'global_yaw': angle, 'views': views})
                ack = await command(sockets[owner], 'release', object_id=obj['object_id'], expected_revision=obj['revision'])
                obj = ack['object']
                for socket in sockets:
                    snap = await snapshot_at(socket, ack['revision'])
                    if snap['objects'][0]['owner'] is not None:
                        raise AssertionError('Release did not reach both clients')
            ack = await command(q, 'acquire', object_id=obj['object_id'], expected_revision=obj['revision'])
            ack = await command(q, 'delete', object_id=obj['object_id'], expected_revision=ack['object']['revision'])
            for socket in sockets:
                if (await snapshot_at(socket, ack['revision']))['objects']:
                    raise AssertionError('Delete did not reach both clients')
    return {'result': 'PASS', 'time': datetime.now(timezone.utc).isoformat(), 'synthetic': True,
            'names': names, 'origins': origins, 'headings': headings, 'frames': frames,
            'max_position_error_m': max(v['position_error_m'] for f in frames for v in f['views']),
            'max_rotation_error_deg': max(v['rotation_error_deg'] for f in frames for v in f['views']),
            'checks': ['26 poses observed by both clients', 'independent analytic position and rotation reference',
                       'ownership handoff', 'scale preservation', 'release snapshots', 'delete snapshots']}


def main():
    output = Path(__file__).resolve().parents[1] / 'artifacts/dual_sim'
    output.mkdir(parents=True, exist_ok=True)
    try:
        report = asyncio.run(run())
    except Exception as exc:
        report = {'result': 'FAIL', 'error': str(exc)}
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        (output / 'replay.html').write_text('<h1>FAIL — see report.json</h1>', encoding='utf-8')
        raise
    data = json.dumps(report, ensure_ascii=False)
    (output / 'report.json').write_text(data, encoding='utf-8')
    template = (Path(__file__).parent / 'dual_sim.html').read_text(encoding='utf-8')
    (output / 'replay.html').write_text(template.replace('__REPORT__', data), encoding='utf-8')
    print(f"PASS: 26 poses / 52 observations; position error {report['max_position_error_m']:.3g} m; rotation error {report['max_rotation_error_deg']:.3g} deg")
    print(output / 'replay.html')


if __name__ == '__main__':
    main()
