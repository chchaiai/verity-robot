"""Use the frozen runtime and local calibration with a recording HID handle."""
from contextlib import contextmanager
from math import dist
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from tkinter import messagebox

import numpy as np
from robot import full_game as game, vacuum_control as vacuum, window_robot as controller
from robot.board_mapping import BoardMappingStore, SQUARES
from robot.chess_transfer import transfer
from robot.usb_hid import HidPort, parse_pwm, report_payload


H9, G7 = (7, 9), (6, 7)


@contextmanager
def replace(owner, attribute, value):
    original = getattr(owner, attribute)
    setattr(owner, attribute, value)
    try:
        yield
    finally:
        setattr(owner, attribute, original)


class Handle:
    def __init__(self):
        self.payloads = []
        self.short_writes = {}

    def write(self, report):
        payload = report_payload(report)
        self.payloads.append(payload.encode("ascii") if isinstance(payload, str) else payload)
        return self.short_writes.get(len(self.payloads), len(report))


def reject(function, error_type):
    try:
        function()
    except error_type as error:
        return str(error)
    raise AssertionError("The action was unexpectedly accepted.")


def model():
    root = Path(controller.ROOT).resolve()
    assert root == Path(os.environ["XQ_QA"]).resolve() / "main" / "robot"
    board = BoardMappingStore(root).load()
    arm = object.__new__(controller.RobotSerialPortWindow)
    arm.setup_flow(None)
    arm.surface = arm.root = arm.connection = None
    arm.last_angle_list = [0.] * 3
    arm.per_angle_time = controller.PER_ANGLE_TIME
    arm.last_engine_list = [None] * 3
    arm.load_fit()
    assert arm.surface is not None
    poses = {game.item(point): [arm.resolve_pose(board.xyz(point, height))[1]
                               for height in board.heights] for point in SQUARES}
    assert len(poses) == 90
    session = object.__new__(game.ConfirmedSession)
    session.board = board
    corners = np.float32([[112, 91], [532, 68], [560, 490], [82, 461]])
    session.view = game.GridBoardView(corners)
    grid = [game.grid_point(point) for point in SQUARES]
    pixels = game.transform_points(np.linalg.inv(session.view.matrix), grid)
    restored = game.transform_points(session.view.matrix, pixels)
    np.testing.assert_allclose(restored, grid, atol=.0002)
    return arm, board, session, poses


def transfer_checks(*, legacy=False):
    arm, board, _, _ = model()
    handle = Handle()
    arm.control.lease = SimpleNamespace(claim=lambda: None)
    arm.serial = HidPort(b"path recorder")
    arm.serial._handle = handle
    arm.link_ready = arm.connecting = True
    arm.show_status = lambda *_: None
    arm.motion_pending = lambda: False
    arm.cancel_motion.wait = lambda _: arm.cancel_motion.is_set()
    with replace(messagebox, "askyesno", lambda *_a, **_kw: True):
        arm.resume_motion()
        moves = []
        original = arm.send_pose

        def record(pose, duration=None, point=None):
            moves.append(tuple(point))
            return original(pose, duration, point=point)

        arm.send_pose = record
        cases = [
            ("H9-G7", H9, G7), ("G7-G6", G7, (6, 6)),
            ("G6-C6", (6, 6), (2, 6)), ("C6-C0", (2, 6), (2, 0)),
            ("C0-A0", (2, 0), (0, 0)), ("A0-I9", (0, 0), (8, 9)),
        ]
        result = {}
        for name, a, b in cases:
            start = arm.last_cartesian_point
            source = board.xyz(a, board.heights[0])
            if a == H9:
                source = (274.40417674846896, 88.18223439560255, source[2])
            target = board.xyz(b, board.heights[1])
            path = transfer(source,target,vacuum.PARK_POINT) if legacy else transfer(source,target)
            arm.do_command("chess prepare " + game.json.dumps(path))
            assert arm.last_cartesian_point == start
            moves.clear()
            arm.do_command("chess step 0")
            lift = moves.copy()
            moves.clear()
            arm.do_command("chess step 1")
            level = lift[-1][2]
            assert source in lift and target in moves
            for p,q in zip([start]+lift+moves, lift+moves):
                if p[:2] != q[:2]:
                    assert p[2] == q[2] == level and dist(p,q) <= vacuum.TRAVEL_STEP_MM + .001
                else:
                    assert dist(p,q) <= vacuum.VERTICAL_STEP_MM + .001
            transport = [(*source[:2],level)] + lift[lift.index(source) + 1:] + moves[:moves.index(target)]
            carried_mm = sum(dist(p[:2],q[:2]) for p,q in zip(transport,transport[1:]))
            if not legacy:
                assert lift[-1] == (*source[:2],level)
                assert moves[-1] == (*target[:2],level)
                assert abs(carried_mm - dist(source[:2],target[:2])) < .001
                assert all(p[:2] != vacuum.PARK_POINT[:2] for p in lift+moves
                           if p[2] <= level and p[:2] != start[:2])
            result[name] = dict(start=start,source=source,target=target,pickup=lift,placement=moves.copy(),
                                carried_horizontal_mm=carried_mm, waypoint_count=len(lift)+len(moves))

        if not legacy:
            source = board.xyz(H9,board.heights[0])
            target = board.xyz(G7,board.heights[1])
            path = game.json.dumps(transfer(source,target))
            arm.do_command("chess prepare " + path)
            arm.do_command("chess step 0")
            above = arm.last_cartesian_point
            packets = len(handle.payloads)
            arm.do_command("chess view")
            assert 44.99 < dist(above,arm.last_cartesian_point) < 45.01
            assert arm.last_cartesian_point[2] == above[2] and len(handle.payloads) > packets
            assert arm._vacuum_output is arm.serial
            reject(lambda:arm.do_command("chess view"),ValueError)
            held = len(handle.payloads)
            arm.do_command("chess review_hold")
            reject(lambda:arm.do_command("chess step 1"),ValueError)
            assert arm.vacuum_state == "VACUUM_HOLDING" and len(handle.payloads) == held
            arm.do_command("chess review_resume")
            assert len(handle.payloads) == held
            arm.do_command("chess step 1")
            assert arm.last_cartesian_point == (*target[:2],above[2])
            arm.do_command("chess view")
            assert arm._vacuum_output is None and arm.last_cartesian_point[2] == above[2]
            reject(lambda:arm.do_command("chess view"),ValueError)
            arm.do_command("chess park")
            assert arm.last_cartesian_point == vacuum.PARK_POINT
            for trial in range(3):
                arm.do_command("chess prepare " + path)
                arm.do_command("chess step 0")
                at = len(handle.payloads)
                arm.do_command("chess carry")
                assert arm.last_cartesian_point == (*target[:2],above[2])
                assert all(b"#003" not in packet and b"#004" not in packet for packet in handle.payloads[at:])
                arm.do_command("chess review_hold")
                reject(lambda:arm.do_command("chess step 1"),ValueError)
                arm.do_command("chess review_resume")
                arm.do_command("chess step 1")
                assert arm._vacuum_output is None
            result["three_staged_transfers"] = True
            result["view_and_explicit_parking"] = True
            arm.do_command("chess prepare " + path)
            arm.do_command("chess step 0")
            def stop_while_travelling(_):
                arm.pause()
                return True
            with replace(arm.cancel_motion,"wait",stop_while_travelling):
                reject(lambda:arm.do_command("chess step 1"),RuntimeError)
            assert arm.last_cartesian_point is None and arm._chess_path is None
            reject(lambda:arm.do_command("chess step 1"),RuntimeError)
            assert arm._vacuum_output is arm.serial and handle.payloads[-1] == b"$DST!"
            arm.resume_motion()
            assert arm.cancel_motion.is_set()
            vacuum.reset_outputs(arm, reason="test_operator_secured_piece")
            arm.resume_motion()
            arm.do_command("chess prepare " + path)
            arm.do_command("chess step 0")
            arm.do_command("chess step 1")
            assert arm.last_cartesian_point == (*target[:2],above[2])
            for trigger in ("ordinary_pause","emergency_stop"):
                arm.do_command("chess prepare " + path)
                arm.do_command("chess step 0")
                assert arm.vacuum_state == "VACUUM_HOLDING"
                at = len(handle.payloads)
                if trigger == "ordinary_pause":
                    arm.pause()
                else:
                    arm._send_stop()
                assert arm.cancel_motion.is_set() and arm._chess_path is None
                assert handle.payloads[at:] == [b"$DST!"]
                assert arm._vacuum_output is arm.serial
                arm.resume_motion()
                assert arm.cancel_motion.is_set()
                vacuum.reset_outputs(arm,reason="test_operator_secured_piece")
                arm.resume_motion()
                assert not arm.cancel_motion.is_set()
                result[trigger] = "stop_only_no_pneumatic_write"
            result["stop_during_transport_then_reconfirm_and_replan"] = True
    return result


def check(*, model_only=False):
    arm, board, session, poses = model()
    result = dict(poses=poses, coordinates={game.item(p): board.xyz(p, board.heights[1])
                                           for p in (H9, G7)})
    if model_only:
        return result

    handle = Handle()
    arm.control.lease = SimpleNamespace(claim=lambda: None)
    arm.serial = HidPort(b"recording only")
    arm.serial._handle = handle
    arm.link_ready = arm.connecting = True
    arm.show_status = lambda *_: None
    arm.motion_pending = lambda: False
    arm.cancel_motion.wait = lambda _: arm.cancel_motion.is_set()
    with replace(messagebox, "askyesno", lambda *_a, **_kw: True):
        arm.resume_motion()
        initial = arm.control.safe.copy()
        source = (274.40417674846896, 88.18223439560255, board.heights[0])
        target = board.xyz(G7, board.heights[1])
        route = transfer(source, target)
        prepared = game.json.dumps(route)
        arm.do_command("chess prepare " + prepared)
        arm.do_command("chess step 0")
        pickup_end = arm.control.current
        assert pickup_end == arm.last_cartesian_point and pickup_end != initial["point"]
        assert arm.control.settled > 1 and arm.control.confidence == "estimated"
        arm.do_command("chess step 1")
        assert pickup_end[:2] == source[:2]
        assert arm.control.start == pickup_end and arm.control.current[:2] == target[:2]
        assert arm.control.safe == initial and arm.control.source == "cartesian_command_elapsed"
        assert arm.control.pulses == arm.last_engine_list
        moves = [payload for payload in handle.payloads if not payload.startswith(b"$")]
        pump = [tuple(pulse for axis, pulse, _ in parse_pwm(payload)[1] if axis >= 3)
                for payload in moves]
        profile = vacuum.load(controller.ROOT)
        assert [p for p in pump if p] == [
            (profile["grip_p3"], profile["grip_p4"]),
            (profile["release_p3"], profile["release_p4"]), (1500, 1500)]
        release_index = pump.index((profile["release_p3"], profile["release_p4"]))
        assert tuple(pulse for axis, pulse, _ in parse_pwm(moves[release_index - 1])[1] if axis < 3) == poses["G7"][1]
        reject(lambda: arm.do_command("chess step 1"), ValueError)

        for failure in (-1, 63):
            arm.do_command("chess prepare " + prepared)
            at = len(handle.payloads)
            handle.short_writes[at + 2] = failure
            reject(lambda: arm.do_command("chess step 0"), OSError)
            assert handle.payloads[at:].count(b"$DST!") == 1
            assert len(handle.payloads) == at + 3
            assert arm.control.current is None and arm.last_cartesian_point is None
            assert arm.control.fault and arm.cancel_motion.is_set() and not arm.link_ready
            assert arm._chess_path is None and arm.control.safe == initial
            reject(lambda: arm.do_command("chess step 1"), RuntimeError)
            arm.resume_motion()
            assert arm.cancel_motion.is_set()
            arm.link_ready = True
            reject(lambda: arm.do_command("chess prepare " + prepared), RuntimeError)
            arm.resume_motion()
            assert arm.control.source == "operator_measured" and not arm.cancel_motion.is_set()
            initial = arm.control.safe.copy()

        arm.do_command("chess prepare " + prepared)
        arm.do_command("chess step 0")
        at = len(handle.payloads)
        handle.short_writes.update({at + 1: -1, at + 2: -1})
        reject(lambda: arm.do_command("chess step 1"), OSError)
        arm._send_stop()
        assert len(handle.payloads) == at + 2 and handle.payloads[-1] == b"$DST!"
        assert arm._vacuum_output is arm.serial and not arm.link_ready
        arm.link_ready = True
        arm.resume_motion()
        assert arm.cancel_motion.is_set()
        vacuum.reset_outputs(arm)
        arm.resume_motion()
        assert not arm.cancel_motion.is_set()
        initial = arm.control.safe.copy()

        at = len(handle.payloads)
        arm.do_command("chess prepare " + prepared)
        def interrupted(_):
            arm.pause()
            return True
        arm.cancel_motion.wait = interrupted
        reject(lambda: arm.do_command("chess step 0"), RuntimeError)
        assert len(handle.payloads) == at + 2 and handle.payloads[-1] == b"$DST!"
        assert arm.control.current is None and arm.control.safe == initial

    layout = {G7: "n"}
    session.snapshot = lambda _: SimpleNamespace(timestamp=monotonic())
    session.stable_photos = lambda frame, **_: [frame] * 3
    session.physical_evidence = lambda *_: (game.board_colours(layout), np.ones(90, bool), [])
    session.emit = lambda *_: None
    session.relock_board = lambda *_: None
    pixel = game.transform_points(np.linalg.inv(session.view.matrix), [game.grid_point(G7)])[0]
    shot = SimpleNamespace(rectified=np.zeros((12, 12), np.uint8))
    axes, _, _ = game.fit_board(board.anchors, board.size)
    scale = np.column_stack(((np.asarray(axes[8, 0])-axes[0, 0])/(8*game.STEP_X),
                             (np.asarray(axes[0, 9])-axes[0, 0])/(9*game.STEP_Y)))
    for difference in (1.8, 2.6):
        rim = game.grid_point(G7) + np.linalg.solve(scale, [difference, 0])
        with replace(game, "board_rims", lambda *_: ({}, 10)), replace(
                game, "piece_center", lambda *_: SimpleNamespace(x=rim[0], y=rim[1])):
            centers, offsets = session.coordinates(shot, layout, require=(G7,), samples=(shot, shot))
        np.testing.assert_allclose(offsets[G7], [difference, 0], atol=.0001)
        assert np.linalg.norm(centers[G7][0] - pixel) < 9
        session.coordinates = lambda *_a, **_k: (centers, offsets)
        session.stable_photos = lambda frame, **_: [frame] * 3
        if difference <= game.LANDING_LIMIT_MM:
            session.wait_snapshot(layout, landing=G7, timeout=.025)
        else:
            assert "2.6 mm" in reject(lambda: session.wait_snapshot(layout, landing=G7, timeout=.025),
                                      game.VisionUncertain)
        del session.coordinates
    frame = object()
    session.observations = lambda _: ({G7: "c"}, frame)
    reject(lambda: session.verify_identities(frame, layout, required=G7), game.VisionUncertain)
    result["checks"] = ["multisegment", "pump_and_release_packets", "no_step_replay",
                        "HID_-1_and_63", "stop_short_write_while_carrying",
                        "cancel_and_reconfirm", "G7_1.8_and_2.6_mm",
                        "wrong_piece_blocks_checkpoint"]
    return result
