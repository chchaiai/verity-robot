"""Compare installed motion with an offline candidate using real calibration.

Run under the frozen test executable. All HID reports go to a recording handle.
"""
from dataclasses import asdict
from math import dist
from types import SimpleNamespace

import numpy as np
from tkinter import messagebox

from carry_trajectory import carry_legs, plan_leg, progress_at
from robot import full_game, runtime_flow, usb_hid, vacuum_control, window_robot
from robot.chess_transfer import transfer
from test_execution_sync import G7, H9, Handle, model, replace


PERIOD_MS = 100
CONSTRAINTS = dict(speed=300, acceleration=1500, jerk=18000)


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class TimedHandle(Handle):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.timestamps = []

    def write(self, report):
        self.timestamps.append(self.clock.monotonic())
        return super().write(report)


def inspect():
    arm, board, _, poses = model()
    limits = window_robot.load_limits(window_robot.Path(window_robot.ROOT))
    clock = Clock()
    handle = TimedHandle(clock)
    arm.control.lease = SimpleNamespace(claim=lambda: None)
    arm.serial = usb_hid.HidPort(b"offline recorder")
    arm.serial._handle = handle
    arm.link_ready = arm.connecting = True
    arm.show_status = lambda *_: None

    def wait(duration):
        clock.sleep(duration)
        return arm.cancel_motion.is_set()

    arm.cancel_motion.wait = wait
    cases = [
        ("H9-G7", H9, G7), ("G7-G6", G7, (6, 6)),
        ("G6-C6", (6, 6), (2, 6)), ("C6-C0", (2, 6), (2, 0)),
        ("C0-A0", (2, 0), (0, 0)), ("A0-I9", (0, 0), (8, 9)),
    ]
    old_send = arm.send_pose
    motion = []

    def record(pose, duration=None, point=None):
        beginning = clock.now
        first = len(handle.payloads)
        old_send(pose, duration, point=point)
        parsed = usb_hid.parse_pwm(handle.payloads[first])[1]
        assert len(handle.payloads) == first + 1
        assert tuple(axis for axis, _, _ in parsed) == (0, 1, 2)
        assert len({value for _, _, value in parsed}) == 1
        motion.append(dict(point=point, wait_ms=round(1000 * (clock.now - beginning)),
                           sent_ms=round(1000 * handle.timestamps[first]),
                           pulses=tuple(pulse for _, pulse, _ in parsed), t_ms=parsed[0][2]))

    arm.send_pose = record

    def corrected_before_rounding(point):
        angles = arm.resolve_pose(point)[0]
        multipliers = (-7.28, -7.28, 7.28)
        nominal = tuple(window_robot.INIT_ENGINE + k * value for value, k in zip(angles, multipliers))
        assert all(abs(p - arm.angle2engine(angles[i], i)) <= 1 for i, p in enumerate(nominal))
        return np.asarray(nominal) + arm.surface.correction(*point[:2])

    assert PERIOD_MS >= usb_hid.WRITE_INTERVAL * 1000
    results = {}
    with replace(window_robot, "time", clock), replace(runtime_flow, "time", clock), replace(
            usb_hid, "time", clock), replace(messagebox, "askyesno", lambda *_a, **_kw: True):
        arm.resume_motion()
        for name, source_square, target_square in cases:
            start = arm.last_cartesian_point
            source = board.xyz(source_square, board.heights[0])
            if source_square == H9:
                source = (274.40417674846896, 88.18223439560255, source[2])
            target = board.xyz(target_square, board.heights[1])
            operations = transfer(source, target)
            expanded = vacuum_control.segmented_transfer(operations, start)
            beginning = clock.now
            motion.clear()
            first_packet = len(handle.payloads)
            arm.do_command("chess prepare " + full_game.json.dumps(operations))
            arm.do_command("chess step 0")
            arm.do_command("chess step 1")
            assert target in [item["point"] for item in motion]
            packets = [usb_hid.parse_pwm(payload)[1] for payload in handle.payloads[first_packet:]]
            pump_starts = [i for i, fields in enumerate(packets) if fields[0][0] == 3]
            assert len(pump_starts) == 3
            for point, pump_index in zip((source, target), pump_starts):
                previous = packets[pump_index - 1]
                assert tuple(axis for axis, _, _ in previous) == (0, 1, 2)
                assert tuple(pulse for _, pulse, _ in previous) == tuple(arm.resolve_pose(point)[1])
            assert arm.control.confidence == "estimated"
            assert all(item["point"][:2] != vacuum_control.PARK_POINT[:2]
                       for item in motion if item["point"][:2] != start[:2])

            baseline_points = [start] + [item["point"] for item in motion]
            for item in motion:
                assert item["wait_ms"] >= item["t_ms"] + 100
            assert all(b["sent_ms"] - a["sent_ms"] >= a["t_ms"] + 100
                       for a, b in zip(motion, motion[1:]))
            pickup_index = expanded[0].index(("pick",))
            lift_count = len(expanded[0]) - pickup_index - 1
            lateral_count = 0
            for kind, x, y, z in expanded[1][:expanded[1].index(("down",))]:
                if z != expanded[0][-1][3]:
                    break
                lateral_count += 1
            lift_begin = pickup_index
            replace_count = lift_count + lateral_count
            replaced = list(motion[lift_begin:lift_begin+replace_count])

            # Retain the same vertical and horizontal geometry and hard checkpoints.
            # The vision-triggered inspection path is outside this normal-path comparison.
            legs = carry_legs(operations_with_height(operations, expanded))
            candidates = []
            for origin, end in legs:
                try:
                    leg = plan_leg(origin, end, arm.resolve_pose, corrected_before_rounding, limits,
                                   period_ms=PERIOD_MS, **CONSTRAINTS)
                except ValueError as error:
                    candidates.append(dict(start=origin, end=end, rejected=str(error)))
                    continue
                assert leg.samples[0].pulses == tuple(arm.resolve_pose(origin)[1])
                assert leg.samples[-1].pulses == tuple(arm.resolve_pose(end)[1])
                assert all(a.progress <= b.progress for a, b in zip(leg.samples, leg.samples[1:]))
                assert all(all(actual <= bound + 1e-8 for actual, bound in zip(row, CONSTRAINTS.values()))
                           for row in leg.derivative_bounds)
                assert all(s.time_ms == i * PERIOD_MS for i,s in enumerate(leg.samples))
                duplicate_samples = sum(a.pulses == b.pulses for a, b in zip(leg.samples, leg.samples[1:]))
                candidates.append(dict(asdict(leg), duration_ms=leg.duration_ms,
                                       duplicate_samples=duplicate_samples))
            accepted = all("duration_ms" in candidate for candidate in candidates)
            baseline = round(1000 * (clock.now - beginning))
            replaced_ms = sum(item["wait_ms"] for item in replaced)
            candidate_ms = (baseline - replaced_ms + sum(c["duration_ms"] + 100 for c in candidates)
                            if accepted else None)
            results[name] = dict(baseline_ms=baseline, candidate_ms=candidate_ms,
                                 replaced_axis_reports=len(replaced), replaced_ms=replaced_ms,
                                 minimum_axis_report_gap_ms=min(b["sent_ms"]-a["sent_ms"]
                                                               for a,b in zip(motion,motion[1:])),
                                 baseline_points=baseline_points, baseline_reports=list(motion),
                                 candidate_legs=candidates, contact_pulses=dict(
                                     pick=arm.resolve_pose(source)[1], release=poses[full_game.item(target_square)][1]),
                                 average_axis_report_rate_hz=1000 * len(motion) / baseline,
                                 horizontal_mm=dist(source[:2], target[:2]))
    assert progress_at(0) == 0 and progress_at(1) == 1
    np.testing.assert_allclose(np.diff([progress_at(t) for t in (.3, .4, .5, .6, .7)]), 2 / 15)
    return dict(cases=results, theoretical_period_ms=PERIOD_MS,
                constraints_us=CONSTRAINTS, hid_host_minimum_interval_ms=usb_hid.WRITE_INTERVAL * 1000,
                actual_device_writes=0, candidate_is_offline_only=True,
                timing_excludes_frame_capture_inference_and_optional_inspection=True)


def operations_with_height(operations, expanded):
    level = expanded[0][-1][3]
    result = []
    for above, contact, pump, lift in operations:
        result.append(((*above[:3], level), contact, pump, (*lift[:3], level)))
    return result
