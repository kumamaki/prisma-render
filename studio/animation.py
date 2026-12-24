"""Temporal sampling and camera paths for Photoreal animation."""

from bisect import bisect_right
from fractions import Fraction
from math import ceil, hypot

from model import fields, number, require, vector


def frame_count(start, end, fps):
    # Decide the half-open frame count in decimal input units so floating-point
    # rounding cannot accidentally put a frame on the exclusive endpoint.
    a, b, rate = (Fraction(str(x)) for x in (start, end, fps))
    return ceil((b - a) * rate)


def slice_times(center, duration, slices):
    for i in range(slices):
        time = center + duration * ((i + 0.5) / slices - 0.5)
        yield max(0, min(3600, time))


class CameraPath:
    def __init__(self, keys):
        require(isinstance(keys, list) and keys, "expected one or more camera keyframes")
        self.times, self.poses = [], []
        for key in keys:
            fields(key, "time eye target fov")
            time = number(key["time"], 0, 3600)
            require(not self.times or time > self.times[-1],
                    "camera keyframe times must increase")
            pose = (*vector(key["eye"]), *vector(key["target"]), number(key["fov"], 1, 150))
            self.check(pose)
            self.times.append(time)
            self.poses.append(pose)

    @staticmethod
    def check(pose):
        require(hypot(pose[0] - pose[3], pose[2] - pose[5]) > 0.01,
                "vertical or coincident camera on path")

    def sample(self, time):
        if time <= self.times[0]:
            return self.poses[0]
        if time >= self.times[-1]:
            return self.poses[-1]
        i = bisect_right(self.times, time) - 1
        if time == self.times[i]:
            return self.poses[i]
        a, b = self.times[i:i + 2]
        left, right = self.poses[i:i + 2]
        prev = self.poses[max(0, i - 1)]
        following = self.poses[min(len(self.poses) - 1, i + 2)]
        # Time-aware Catmull-Rom tangents, with zero velocity at the clamped ends.
        # Multiply each derivative by this segment's duration for the cubic.
        m0 = (b - a) / (b - self.times[i - 1]) if i else 0
        m1 = (b - a) / (self.times[i + 2] - a) if i + 2 < len(self.times) else 0
        u = (time - a) / (b - a)
        smooth = u * u * (3 - 2 * u)
        f, g = u * (1 - u) ** 2 * m0, -(1 - u) * u * u * m1
        pose = tuple(x + (y - x) * smooth + (y - p) * f + (n - x) * g
                     for p, x, y, n in zip(prev, left, right, following))
        self.check(pose)
        return (*pose[:6], max(1, min(150, pose[6])))
