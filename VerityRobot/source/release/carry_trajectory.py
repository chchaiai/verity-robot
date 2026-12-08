"""Plan and inspect a Xiangqi carry trajectory without writing to the robot."""
from dataclasses import dataclass
from math import ceil, dist, isfinite

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class Sample:
    time_ms: int
    progress: float
    pulses: tuple


@dataclass(frozen=True)
class CarryLeg:
    start: tuple
    end: tuple
    samples: tuple
    derivative_bounds: tuple
    max_model_error_us: float

    @property
    def duration_ms(self):
        return self.samples[-1].time_ms


def carry_legs(stages):
    """Select the lift after grip and the high approach before each placement."""
    result = []
    for grip, place in zip(stages[::2], stages[1::2]):
        contact = tuple(grip[1][1:])
        start = tuple(grip[3][1:])
        end = tuple(place[0][1:])
        if (grip[2][0] != "pick" or place[2][0] != "down"
                or contact[:2] != start[:2] or start[2] <= contact[2]
                or end[2] != start[2]):
            raise ValueError("搬运路径缺少垂直抬升或等高横移。")
        result.append((contact, start))
        if dist(start, end) >= .001:
            result.append((start, end))
    return result


def progress_at(time):
    """Integrated quintic velocity ramps, with a constant middle speed."""
    ramp, peak = .25, 4 / 3

    def ramp_distance(u):
        return peak * ramp * u**4 * (2.5 - 3 * u + u * u)

    if time < ramp:
        return ramp_distance(time / ramp)
    if time > 1 - ramp:
        return 1 - ramp_distance((1 - time) / ramp)
    return peak * (time - ramp / 2)


def spline_extrema(spline, derivative, axis):
    curve = spline.derivative(derivative)
    # Find stationary points per axis, plus knots for derivatives that jump there.
    knots = spline.x
    if derivative == 3:
        return curve.c[0, :, axis]
    roots = curve.derivative().roots(extrapolate=False)[axis]
    within = roots[np.isfinite(roots) & (roots > 0) & (roots < 1)]
    return curve(np.concatenate((knots, within)))[:, axis]


def plan_leg(start, end, resolve, continuous_pulses, pulse_limits, *,
             period_ms, speed, acceleration, jerk, maximum_model_error_us=2.5):
    """Use measured limits when available. Units are pulse µs and seconds.

    resolve returns (angles, integer pulses, distance) from the running version.
    continuous_pulses uses the same model before integer quantization.
    The result is a timed reference. It has no device or command queue.
    """
    if (len(start) != 3 or len(end) != 3 or not all(map(isfinite, (*start, *end)))
            or (start[:2] != end[:2] and start[2] != end[2])):
        raise ValueError("连续轨迹需要独立的等高横移或垂直运动。")
    if (type(period_ms) is not int or period_ms <= 0
            or not all(isfinite(value) and value > 0
                       for value in (speed, acceleration, jerk, maximum_model_error_us))):
        raise ValueError("轨迹周期及关节约束必须为正数。")

    length = dist(start, end)
    if length < .001:
        raise ValueError("连续轨迹需要不同的起止点。")
    origin, direction = np.asarray(start), np.asarray(end) - start
    steps = max(4, ceil(length / 4))
    knots = np.linspace(0, 1, steps + 1)
    points = [tuple(origin + u * direction) for u in knots]
    points[0], points[-1] = start, end
    pulses = np.asarray([continuous_pulses(point) for point in points], dtype=float)
    if pulses.shape != (len(points), 3) or not np.all(np.isfinite(pulses)):
        raise ValueError("关节模型返回了无效脉宽。")
    endpoint_pulses = [tuple(resolve(point)[1]) for point in (start, end)]
    pulses[0], pulses[-1] = endpoint_pulses
    spline = CubicSpline(knots, pulses, extrapolate=False)

    probes = np.linspace(0, 1, steps * 8 + 1)
    model = np.asarray([resolve(tuple(origin + u * direction))[1] for u in probes])
    model_error = float(np.max(np.abs(spline(probes) - model)))
    if model_error > maximum_model_error_us:
        raise ValueError(f"插值偏离标定模型 {model_error:.2f} µs。")

    derivatives = []
    for axis in range(3):
        low, high = pulse_limits[axis]
        values = spline_extrema(spline, 0, axis)
        if np.min(values) < low or np.max(values) > high:
            raise ValueError(f"S{axis} 插值超出脉宽限制。")
        # Reject spline overshoot between samples of the underlying smooth model.
        for index, width in enumerate(np.diff(knots)):
            coeff = spline.c[:, index, axis]
            turning = np.roots(np.polyder(coeff))
            at_turn = [np.polyval(coeff, u.real) for u in turning
                       if abs(u.imag) < 1e-10 and 0 < u.real < width]
            a, b = pulses[index:index+2, axis]
            if any(value < min(a, b) - .5 or value > max(a, b) + .5 for value in at_turn):
                raise ValueError(f"S{axis} 关节样条在相邻采样间出现额外反转。")
        derivatives.append([float(np.max(np.abs(spline_extrema(spline, order, axis))))
                            for order in (1, 2, 3)])

    # Bounds for progress derivatives with respect to normalized time.
    v, a, j = 4 / 3, 10., (4 / 3) * (10 / np.sqrt(3)) / .25**2
    bounds = [(d1 * v, d2 * v**2 + d1 * a, d3 * v**3 + 3 * d2 * v * a + d1 * j)
              for d1, d2, d3 in derivatives]
    seconds = max(max(velocity / speed, (accel / acceleration)**.5, (change / jerk)**(1/3))
                  for velocity, accel, change in bounds)
    count = max(1, ceil(1000 * seconds / period_ms))
    elapsed = count * period_ms / 1000
    realized = tuple((velocity / elapsed, accel / elapsed**2, change / elapsed**3)
                     for velocity, accel, change in bounds)
    samples = tuple(Sample(n * period_ms, u, tuple(round(float(p)) for p in spline(u)))
                    for n in range(count + 1) for u in (progress_at(n / count),))
    return CarryLeg(start, end, samples, realized, model_error)
