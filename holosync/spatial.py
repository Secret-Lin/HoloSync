"""Rigid transforms in the canonical right-handed frame (metres, xyzw)."""
from dataclasses import dataclass
import math


def quaternion(value):
    if len(value) != 4 or not all(math.isfinite(float(v)) for v in value):
        raise ValueError("rotation must contain four finite numbers")
    norm = math.hypot(*(float(v) for v in value))
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    return tuple(float(v) / norm for v in value)


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return (w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z)


def rotate(q, point):
    return multiply(multiply(q, (*point, 0)), (-q[0], -q[1], -q[2], q[3]))[:3]


@dataclass(frozen=True)
class RigidTransform:
    """T_A_B maps B coordinates to A; compose follows matrix multiplication."""
    position: tuple = (0., 0., 0.)
    rotation: tuple = (0., 0., 0., 1.)

    def __post_init__(self):
        if len(self.position) != 3 or not all(math.isfinite(float(v)) for v in self.position):
            raise ValueError("position must contain three finite numbers")
        object.__setattr__(self, "position", tuple(float(v) for v in self.position))
        object.__setattr__(self, "rotation", quaternion(self.rotation))

    def point(self, value):
        return tuple(a+b for a, b in zip(self.position, rotate(self.rotation, value)))

    def compose(self, other):
        return RigidTransform(self.point(other.position), multiply(self.rotation, other.rotation))

    def inverse(self):
        q = (*(-v for v in self.rotation[:3]), self.rotation[3])
        return RigidTransform(rotate(q, tuple(-v for v in self.position)), q)
