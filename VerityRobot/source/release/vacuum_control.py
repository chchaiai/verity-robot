"""Pump and valve profiles for the installed Fe-Fool controller."""
import json
from math import ceil, dist, isfinite
from pathlib import Path
import socket
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk

from robot.calibration_points import atomic_text

FIELDS = (
    ("grip_p3", "吸子 · S3 泵", 500, 2500),
    ("grip_p4", "吸子 · S4 电磁阀", 500, 2500),
    ("release_p3", "放子 · S3 泵", 500, 2500),
    ("release_p4", "放子 · S4 电磁阀", 500, 2500),
)
DEFAULTS = dict(grip_p3=2500, grip_p4=2500, release_p3=2500, release_p4=1500)
FILENAME = "xiangqi_vacuum.json"
PICKUP_DWELL_SECONDS = 1.5


def validate(values, *, require_grip=False):
    result = {}
    for key, label, low, high in FIELDS:
        value = values.get(key)
        if key.startswith("grip") and value is None and not require_grip:
            result[key] = None
            continue
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{label}须为 {low} 至 {high} µs 的整数。")
        result[key] = value
    return result


def load(root):
    path = Path(root) / FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("格式无效")
        return validate(data)
    except FileNotFoundError:
        return DEFAULTS.copy()
    except (ValueError, OSError) as error:
        raise ValueError("泵阀设置无法读取，请在调试窗口重新保存。") from error


def save(root, values):
    data = validate(values, require_grip=True)
    atomic_text(Path(root) / FILENAME, json.dumps(dict(version=1, **data)) + "\n")


def packet(p3, p4):
    return f"{{#003P{p3:04d}T0200!#004P{p4:04d}T0200!}}".encode("ascii")


NEUTRAL = packet(1500, 1500)
RESET_SENT = "泵阀重置指令已发送（P3、P4 均为 1500 µs）。"


def vacuum_transition(controller, state, reason, command=None):
    from robot.operation_log import event, context
    control = getattr(controller, "control", None)
    previous = getattr(controller, "vacuum_state", "VACUUM_OFF")
    controller.vacuum_state = state
    task = getattr(control, "task", None) or context.get()[0] or getattr(controller, "_vacuum_task", None)
    event("vacuum_transition", task_id=task, module=__name__, reason=reason,
          before=previous, vacuum_state=state, arm_state=getattr(control, "state", None),
          command=command.decode("ascii").strip() if command else None,
          physical_feedback=None, piece_confirmation="unknown")
    return task


def grip(controller, profile):
    profile = validate(profile, require_grip=True)
    with controller.wire_lock:
        controller.require_motion()
        if getattr(controller, "_vacuum_output", None) is not None:
            raise RuntimeError("吸嘴状态待核对。")
        cmd = packet(profile["grip_p3"], profile["grip_p4"])
        controller._vacuum_task = vacuum_transition(controller, "VACUUM_STARTING", "pickup", cmd)
        controller._vacuum_output = controller.serial
        try:
            controller._authorized_air_packet = cmd
            controller.write_pwm(cmd)
            from robot.operation_log import event
            event("vacuum_command_written",task_id=getattr(controller.control,"task",None),
                  command=cmd.decode("ascii"),usb_write="complete",board_ack="unavailable",
                  physical_attachment="unverified",piece_follow="unverified",release_confirmation="unverified")
        except Exception:
            vacuum_transition(controller, "VACUUM_ERROR", "pickup_write_failed")
            raise
        finally:
            controller._authorized_air_packet = None
    controller.motion_wait(PICKUP_DWELL_SECONDS)
    with controller.wire_lock:
        controller.require_motion()
        vacuum_transition(controller, "VACUUM_HOLDING", "hold_command_active_no_sensor")


def release(controller, profile, *, reason="planned_placement"):
    with controller.wire_lock:
        controller.require_motion()
        cmd = packet(profile["release_p3"], profile["release_p4"])
        vacuum_transition(controller, "VACUUM_RELEASING", reason, cmd)
        controller._vacuum_output = controller.serial
        try:
            controller._authorized_air_packet = cmd
            controller.write_pwm(cmd)
            from robot.operation_log import event
            event("vacuum_command_written",task_id=getattr(controller.control,"task",None),
                  command=cmd.decode("ascii"),usb_write="complete",board_ack="unavailable",
                  physical_attachment="unverified",piece_follow="unverified",release_confirmation="unverified")
            revision = controller._vacuum_revision
        except Exception:
            vacuum_transition(controller, "VACUUM_ERROR", "release_write_failed")
            raise
        finally:
            controller._authorized_air_packet = None
    controller.motion_wait(.35)
    with controller.wire_lock:
        controller.require_motion()
        if revision != controller._vacuum_revision:
            raise RuntimeError("泵阀状态已改变，请现场核对。")
        reset_outputs(controller, reason=reason)


def reset_outputs(controller, *, reason="operator_reset", pending_only=False):
    """Send the neutral pump states on the selected connection even after an arm stop."""
    with controller.wire_lock:
        pending = getattr(controller, "_vacuum_output", None)
        if pending_only and pending is None:
            return
        control = getattr(controller, "control", None)
        if control is not None and control.fault is not None and (pending_only or not controller.link_ready):
            raise RuntimeError("通信异常后，请先检查 USB，再现场核对并手动重置泵阀。")
        controller._vacuum_revision=getattr(controller,"_vacuum_revision",0)+1
        port = controller.serial
        if not controller.connecting or not port.isOpen() or (pending_only and pending is not port):
            raise RuntimeError("泵阀重置指令未送达，请检查控制板连接和泵阀状态。")
        controller._vacuum_output = port
        vacuum_transition(controller, "VACUUM_RELEASING", reason, NEUTRAL)
        data = NEUTRAL + b"\n"
        try:
            if port.write(data) != len(data):
                raise OSError("泵阀重置指令写入不完整")
        except OSError as error:
            vacuum_transition(controller, "VACUUM_ERROR", "neutral_write_failed")
            controller.fail_link(error)
            raise RuntimeError("泵阀重置指令发送失败，请检查控制板连接和泵阀状态。") from error
        controller._vacuum_output = None
        vacuum_transition(controller, "VACUUM_OFF", reason)
        from robot.operation_log import event
        event("pump_reset_written",module=__name__,reason=reason,task_id=getattr(control,"task",None) or getattr(controller,"_vacuum_task",None),command=data.decode("ascii"),bytes_written=len(data),physical_feedback=None,status="WRITTEN")


def mark_interrupted(controller):
    with controller.wire_lock:
        if getattr(controller, "_vacuum_output", None) is not None:
            vacuum_transition(controller, "VACUUM_ERROR", "interrupted_verify_piece_and_outputs")


def open_settings(controller, root):
    previous = getattr(controller, "_vacuum_dialog", None)
    if previous is not None and previous.winfo_exists():
        previous.lift()
        return
    top = controller._vacuum_dialog = tk.Toplevel(controller.root)
    top.title("吸放设置")
    top.transient(controller.root)
    top.resizable(False, False)
    panel = ttk.Frame(top, padding=14)
    panel.grid(sticky="nsew")
    values = {}
    status = tk.StringVar(master=top)
    try:
        profile = load(root)
    except ValueError as error:
        profile = DEFAULTS
        status.set(str(error))

    for row, (key, label, low, high) in enumerate(FIELDS):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=3)
        initial = profile[key]
        variable = values[key] = tk.StringVar(master=top, value="" if initial is None else str(initial))
        entry = ttk.Entry(panel, width=9, textvariable=variable)
        entry.grid(row=row, column=1, padx=8)
        ttk.Label(panel, text=f"{low}–{high} µs").grid(row=row, column=2, sticky="w")

    def form(*, for_grip):
        current = {}
        for key, label, _, _ in FIELDS:
            raw = values[key].get().strip()
            if not raw and key.startswith("grip"):
                current[key] = None
                continue
            if not raw.isascii() or not raw.isdecimal():
                raise ValueError(f"{label}请输入整数脉宽。")
            current[key] = int(raw)
        return validate(current, require_grip=for_grip)

    def apply():
        try:
            save(root, form(for_grip=True))
        except (ValueError, OSError) as error:
            status.set(str(error))
        else:
            status.set("已保存。下次启动时自动读取。")

    trial = None
    resetting = False
    close_after_reset = False

    def test(for_grip):
        nonlocal trial
        if resetting:
            return
        try:
            profile = form(for_grip=for_grip)
        except (ValueError, OSError) as error:
            status.set(str(error))
            return
        label = "试吸" if for_grip else "试放"
        cancelled = Event()

        def run():
            try:
                if for_grip:
                    grip(controller, profile)
                    for _ in range(20):
                        if cancelled.is_set():
                            return
                        controller.motion_wait(.1)
                if not cancelled.is_set():
                    release(controller, profile, reason="settings_trial")
            finally:
                mark_interrupted(controller)

        def finish(_):
            if top.winfo_exists() and not resetting and not cancelled.is_set():
                status.set(f"{label}完成，已发送泵阀重置指令。")

        if controller.run_motion(label, run, finish):
            trial = cancelled

    def reset(close=False):
        nonlocal resetting, close_after_reset
        capture_dialog = getattr(controller, "_vacuum_capture_dialog", None)
        if capture_dialog is not None and capture_dialog.winfo_exists():
            if close:
                capture_dialog.lift()
                status.set("请先结束单次吃子试搬。")
                return
            if controller.action_lock.locked():
                status.set("请先停止单次吃子试搬。")
                return
        if resetting:
            close_after_reset = close_after_reset or close
            return
        if controller.service is not None:
            if close:
                top.destroy()
            else:
                status.set("请先结束下棋和抓取，再重置泵阀。")
            return
        if close:
            top.destroy()
            return
        if getattr(controller, "_vacuum_output", None) is not None:
            from tkinter import messagebox
            if not messagebox.askyesno("手动复位泵阀", "请确认棋子已有支撑或吸嘴为空，再复位泵阀。",
                                       default=messagebox.NO, parent=top):
                return
        resetting = True
        close_after_reset = close
        status.set("正在重置泵阀…")
        if trial is not None:
            trial.set()

        def finished(message):
            nonlocal resetting
            if not top.winfo_exists():
                return
            resetting = False
            status.set(message or RESET_SENT)
            if close_after_reset and not message:
                top.destroy()

        def write():
            try:
                reset_outputs(controller, reason="operator_reset")
            except RuntimeError as error:
                message = str(error)
                controller.ui_events.put((message, finished, message))
            else:
                controller.ui_events.put((RESET_SENT, finished, None))

        def submit():
            if not top.winfo_exists():
                return
            if controller.action_lock.locked() or controller.stop_pending.is_set():
                top.after(30, submit)
            elif not controller._start_action("重置泵阀", write, None, require_ready=False):
                finished("控制器正在执行其他操作，请稍后重试。")

        submit()

    ttk.Label(panel, text="吸泵启动后先等待 1.5 秒，试吸再保持约 2 秒后重置。重置将 P3、P4 都设为 1500 µs。",
              wraplength=330, justify="left").grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 4))
    ttk.Label(panel, textvariable=status, wraplength=330, justify="left").grid(
        row=5, column=0, columnspan=4, sticky="w")
    for column, (label, command) in enumerate((
        ("试吸", lambda: test(True)), ("试放", lambda: test(False)),
        ("重置泵阀", reset), ("保存", apply),
    )):
        ttk.Button(panel, text=label, command=command).grid(row=6, column=column, padx=(0, 4), pady=(8, 0))
    from robot.chess_transfer import open_setup
    ttk.Button(panel, text="棋盘高度与收纳", command=lambda: open_setup(controller, root)).grid(
        row=7, column=0, columnspan=2, sticky="w", pady=(9, 0))
    ttk.Button(panel, text="单次吃子试搬", command=lambda: open_capture_trial(top, controller, root)).grid(
        row=7, column=2, columnspan=2, sticky="e", pady=(9, 0))
    top.protocol("WM_DELETE_WINDOW", lambda: reset(close=True))
    top.bind("<Escape>", lambda _: reset(close=True))


START_POSE_MESSAGE = "吸嘴起点未知。请先在机械臂控制窗口建立已知坐标。"
PARK_POINT = (70., 120., 55.)
TRAVEL_EXTRA_MM = 5.0
TRAVEL_STEP_MM = 35.0
PICK_TRAVEL_MIN_Z_MM = 65.0
VERTICAL_STEP_MM = 12.0


def cartesian_leg(start, end, stride):
    distance = dist(start, end)
    if distance < .001:
        return []
    count = ceil(distance / stride)
    moves = [("move", *(a + (b - a) * (index / count) for a,b in zip(start,end)))
             for index in range(1, count)]
    moves.append(("move", *end))
    return moves


def parking_route(start, board_top):
    if start is None or len(start) != 3 or not all(isfinite(q) for q in start):
        raise ValueError(START_POSE_MESSAGE)
    level = max(start[2], PARK_POINT[2], board_top + 30 + TRAVEL_EXTRA_MM)
    above_start = (*start[:2], level)
    above_park = (*PARK_POINT[:2], level)
    return (cartesian_leg(start, above_start, VERTICAL_STEP_MM)
            + cartesian_leg(above_start, above_park, TRAVEL_STEP_MM)
            + cartesian_leg(above_park, PARK_POINT, VERTICAL_STEP_MM))


def segmented_transfer(stages, start):
    """Build Cartesian legs before the controller converts them to joint targets."""
    if start is None or len(start) != 3 or not all(isfinite(q) for q in start):
        raise ValueError(START_POSE_MESSAGE)
    level = max(start[2], PICK_TRAVEL_MIN_Z_MM,
                max(max(stage[0][3], stage[3][3]) for stage in stages) + TRAVEL_EXTRA_MM)
    point = tuple(start)

    def leg(end, stride):
        nonlocal point
        moves = cartesian_leg(point, end, stride)
        point = end
        return moves

    expanded = []
    for stage in stages:
        contact = tuple(stage[1][1:])
        x, y, z = contact
        if z >= level:
            raise ValueError("取放接触高度必须低于横移高度。")
        route = leg((*point[:2], level), VERTICAL_STEP_MM)
        route += leg((x, y, level), TRAVEL_STEP_MM)
        route += leg(contact, VERTICAL_STEP_MM)
        route.append(tuple(stage[2]))
        route += leg((x, y, level), VERTICAL_STEP_MM)
        expanded.append(route)
    return expanded


def inspection_points(current, other):
    """Try the direct line first, then short lateral moves at the same height."""
    x, y, z = current
    dx, dy = other[0] - x, other[1] - y
    span = dist(current[:2], other[:2])
    ux, uy = (dx / span, dy / span) if span > .001 else (1., 0.)
    clearance = 45.
    if span >= 2 * clearance:
        yield x + clearance * ux, y + clearance * uy, z
    # Try the side farther from the arm base first and validate both travel legs.
    sides = [(x - clearance * uy, y + clearance * ux, z),
             (x + clearance * uy, y - clearance * ux, z)]
    yield from sorted(sides, key=lambda p: p[0]**2 + p[1]**2, reverse=True)


def prepare_capture_trial(controller, root, square):
    from robot.chess_board import load_piece_top_z
    from robot.chess_transfer import FIXED_STORAGE, Settings, transfer
    from robot.manual_chess import ManualRobot
    settings = Settings(root)
    pick_z, place_z = settings.heights()
    arm = ManualRobot()
    try:
        x, y, _ = arm.square_xyz(square)
        from robot.board_mapping import BoardMappingStore, square_label
        from robot import point_trims
        source = (x,y,pick_z)
        label = square_label(square)
        trim_store = point_trims.Store(root)
        if label in point_trims.POINTS and trim_store.path.exists():
            trims = trim_store.read()
            if trims["points"][label]["enabled"]:
                store = BoardMappingStore(root)
                board = store.load()
                if board is None or store.issue(board):
                    raise ValueError("试吸前请重新核对锁定点位。")
                source = point_trims.target(trims,board,square,source)
        path = transfer(source, FIXED_STORAGE,
                        clearance_z=max(place_z, load_piece_top_z(Path(root))), elevated_target=True)
    finally:
        arm.close()
    first, second = controller.prepare_segmented_transfer(path)
    pick = first.index(("pick",))
    return first[:pick], first[pick+1:], second


def open_capture_trial(parent, controller, root):
    previous = getattr(controller, "_vacuum_capture_dialog", None)
    if previous is not None and previous.winfo_exists():
        previous.lift()
        return
    top = controller._vacuum_capture_dialog = tk.Toplevel(parent)
    top.title("单次吃子试搬")
    top.transient(parent)
    body = ttk.Frame(top, padding=14)
    body.grid(sticky="nsew")
    body.columnconfigure(1, weight=1)
    status = tk.StringVar(master=top)
    choices = tuple(f"{chr(65+x)}{y}" for y in range(10) for x in range(9))
    selector = ttk.Combobox(body, values=choices, state="readonly", width=7)
    ttk.Label(body, text="棋子格位").grid(row=0, column=0, sticky="w")
    selector.grid(row=0, column=1, sticky="w", padx=8)
    ttk.Label(body, text="固定收纳点  X 198  Y −200  Z 55 mm").grid(
        row=1, column=0, columnspan=2, sticky="w", pady=(8, 4))
    ttk.Label(body, textvariable=status, wraplength=365, justify="left").grid(
        row=2, column=0, columnspan=2, sticky="w", pady=(0, 8))
    enabled = None
    active = False
    default = "把一枚棋子放在选定格的中心。让收纳容器就绪后，再对准棋子。"
    status.set(default)

    def update():
        selector.configure(state="disabled" if active or enabled is not None else "readonly")
        main.configure(state="disabled" if active else "normal",
                       text="确认轻贴，吸取搬运" if enabled is not None else "对准棋子")
        cancel.configure(text="停止动作" if active else "原位抬升" if enabled is not None else "关闭")

    def submit(label, worker, finish):
        nonlocal active
        def run():
            try:
                return worker(), None
            except (RuntimeError, ValueError, OSError) as error:
                return None, str(error)

        def done(result):
            nonlocal active
            if top.winfo_exists():
                active = False
                finish(*result)
                update()

        active = True
        update()
        if not controller.run_motion(label, run, done):
            active = False
            status.set("请先连接控制板、退出下棋与抓取，并等当前操作结束。")
            update()

    def verify_position(point):
        current = controller.current_calibration_position()
        if current is None or current != point:
            raise ValueError("吸嘴位置已变化，请抬升至高位后重新对准。")

    def move(operations):
        try:
            controller.execute_plan(operations)
        except Exception:
            controller.pause()
            raise

    def start():
        nonlocal enabled
        if enabled is not None:
            carry()
            return
        selected = selector.get()
        if selected not in choices:
            status.set("请选择有棋子的格位。")
            return
        square = ord(selected[0])-65, int(selected[1])

        def approach():
            if getattr(controller, "_vacuum_output", None) is not None:
                raise ValueError("请先重置泵阀。")
            controller.require_motion()
            profile = validate(load(root), require_grip=True)
            first, lift, place = prepare_capture_trial(controller, root, square)
            if first:
                move(first)
            contact = controller.current_calibration_position()
            if contact is None:
                raise ValueError("未取得取子目标坐标，请核对机械臂状态。")
            return contact, lift, place, profile

        def finish(result, error):
            nonlocal enabled
            enabled = result
            if error:
                status.set(error)
            else:
                z = enabled[0][0][2]
                status.set(f"{selected} 的取子目标 Z {z:g} mm。确认吸嘴轻贴棋子，移开手后再继续。")

        status.set(f"正在对准 {selected}…")
        submit("对准试搬棋子", approach, finish)

    def carry():
        contact, lift, place, profile = enabled
        drop = place.index(("down",))

        def run():
            controller.require_motion()
            verify_position(contact)
            if getattr(controller, "_vacuum_output", None) is not None:
                raise ValueError("请先重置泵阀。")
            try:
                grip(controller, profile)
                controller.execute_plan(lift)
                controller.execute_plan(place[:drop])
                release(controller, profile)
                controller.execute_plan(place[drop+1:])
            except Exception:
                controller.pause()
                raise

        def finish(_, error):
            nonlocal enabled
            enabled = None
            status.set(error or "试搬指令已完成，吸嘴已撤离。")

        status.set("正在试搬。发现碰擦请立即停止。")
        submit("单次吃子试搬", run, finish)

    def withdraw():
        nonlocal enabled
        if active:
            controller.pause()
            status.set("停止指令已发送，请核对吸嘴和棋子位置。")
            return
        if enabled is None:
            top.destroy()
            return
        contact, lift, _, _ = enabled

        def run():
            verify_position(contact)
            move(lift)

        def finish(_, error):
            nonlocal enabled
            enabled = None
            status.set(error or default)

        status.set("正在原位抬升…")
        submit("试搬原位撤离", run, finish)

    main = ttk.Button(body, command=start)
    main.grid(row=3, column=0, sticky="w", padx=(0, 8))
    cancel = ttk.Button(body, command=withdraw)
    cancel.grid(row=3, column=1, sticky="e")
    top.protocol("WM_DELETE_WINDOW", withdraw)
    top.bind("<Escape>", lambda _: withdraw())
    update()


def request_park(controller):
    if getattr(controller, "_park_requested", False):
        return
    if controller.action_lock.locked() or controller.motion_pending():
        controller.show_status("当前动作未完成，机器人停稳后再停靠。")
        return
    if controller.cancel_motion.is_set() or controller.stop_pending.is_set() or controller.current_calibration_position() is None:
        controller.resume_motion()
        return
    listener = controller.service
    if listener is None:
        controller.run_motion("正在停靠…", controller.park_nozzle,
                              lambda _: controller.show_status("停靠完成，可以开始或继续对局。"))
        return
    if controller.connection is not None:
        controller.show_status("对局正在与机械臂通信，当前动作结束后再停靠。")
        return

    from robot.operation_log import Task, wire_command
    task = Task("机械臂归位")
    task.state("QUEUED")
    controller._park_requested = True
    controller.show_status("正在停靠…")

    def run():
        with task.activate():
            task.state("RUNNING")
            park_worker()

    def park_worker():
        try:
            address = listener.getsockname()
            host = "127.0.0.1" if address[0] == "0.0.0.0" else address[0]
            with socket.create_connection((host, address[1]), timeout=3) as peer:
                peer.settimeout(45)
                peer.sendall((wire_command("chess park")+"\n").encode("ascii"))
                with peer.makefile("rb") as response:
                    reply = response.readline(4096).decode("utf-8").strip()
            if reply != "done":
                raise RuntimeError(reply.removeprefix("error:").strip() or "未收到停靠回执，请检查机械臂状态。")
            text = "停靠完成，可以开始或继续对局。"
            task.state("SUCCEEDED", result="控制流程结束", position_confidence="estimated")
        except (OSError, ValueError, RuntimeError) as error:
            task.state("FAILED", error=str(error))
            text = f"停靠未完成。{error}"
        finally:
            controller._park_requested = False
        controller.ui_events.put((text, None, None))

    Thread(target=run, name="xiangqi-park", daemon=True).start()


def install_checked_plan(namespace, cls, execute):
    from threading import Timer
    from robot.board_mapping import square_label
    from robot.chess_transfer import Settings, transfer
    from robot.snapshot_vision import SQUARES

    old_command = cls.do_command

    def validate_routes(self, stages):
        planner = namespace["prepare_plan"]
        limits = namespace["load_limits"](Path(namespace["ROOT"]))
        centers = (namespace["INIT_ENGINE"],) * namespace["ENGINE_NUM"]
        for steps in stages:
            planner(steps, self.resolve_pose, limits, centers)

    def prepare_segmented_transfer(self, stages):
        validate_routes(self, stages)
        expanded = segmented_transfer(stages,self.last_cartesian_point)
        validate_routes(self, expanded)
        return expanded

    def discard_previous_plan(self):
        path = getattr(self, "_chess_path", None)
        if (path is not None and path["peer"] is not self.connection
                and getattr(self, "_vacuum_output", None) is None and not self.motion_pending()):
            if path["timer"] is not None:
                path["timer"].cancel()
            self._chess_path = None

    def park_nozzle(self):
        from robot.chess_board import load_piece_top_z

        with self.wire_lock:
            self.require_motion()
            discard_previous_plan(self)
        if getattr(self, "_chess_path", None) is not None or getattr(self, "_vacuum_output", None) is not None:
            raise ValueError("当前路径或吸子状态待核对，暂停后再停靠。")
        known = self.current_calibration_position()
        if known is None:
            raise ValueError(START_POSE_MESSAGE)
        route = parking_route(known[0], load_piece_top_z(Path(namespace["ROOT"])))
        if route:
            execute(self, route)
        while self.motion_pending():
            self.motion_wait(.05)
        self.require_motion()

    def run(self, message):
        if not message.startswith("chess "):
            if getattr(self, "_chess_path", None) is not None:
                raise ValueError("象棋已有一条待执行路径。")
            return old_command(self, message)
        operation, _, tail = message[6:].partition(" ")
        self.require_motion()
        if operation == "park" and not tail:
            return park_nozzle(self)
        if operation in ("ready", "recovery_check") and not tail:
            with self.wire_lock:
                discard_previous_plan(self)
            if getattr(self, "_vacuum_output", None) is not None or getattr(self, "_chess_path", None) is not None:
                raise ValueError("请先核对上一动作和吸嘴状态。")
            if self.current_calibration_position() is None:
                raise ValueError(START_POSE_MESSAGE)
            return
        if operation == "validate":
            if self.surface is None or self.point_ready:
                raise ValueError("请先完成机械臂九点校准。")
            points = json.loads(tail)
            if not isinstance(points, list) or len(points) != len(SQUARES) or any(
                    not isinstance(xy, list) or len(xy) != 2
                    or not all(type(n) in (int, float) and isfinite(n) for n in xy) for xy in points):
                raise ValueError("须提供完整的 90 个棋盘点位。")
            pick, place = Settings(namespace["ROOT"]).heights()
            failed = []
            servo_points = []
            for square, (x, y) in zip(SQUARES, points):
                try:
                    routes = transfer((x, y, pick), (x, y, place))
                    validate_routes(self, segmented_transfer(routes,PARK_POINT))
                    servo_points.append(dict(square=square_label(square),xy=[x,y],
                                            pick=list(self.resolve_pose((x,y,pick))[1]),
                                            place=list(self.resolve_pose((x,y,place))[1])))
                except (ValueError, RuntimeError) as error:
                    if not failed:
                        reason = str(error)
                    failed.append(square_label(square))
            if failed:
                raise ValueError(f"{len(failed)} 个点位超出机械臂可用范围（{'、'.join(failed[:12])}）。{reason}")
            from robot.board_mapping import calibration_key, validation_key
            root = Path(namespace["ROOT"])
            atomic_text(root/"xiangqi_grid_pulses.json",json.dumps(dict(version=1,
                        calibration=calibration_key(root),validation=validation_key(root),
                        heights=[pick,place],points=servo_points),allow_nan=False))
            return
        if operation in ("hover_status","hover_confirm","hover_clear","verify"):
            # Bind an operator confirmation to the connection to the physical board,
            # stop generation, and every change to the pump/valve outputs.
            from robot.operation_log import event
            fields=tail.split()
            tokens=[f[6:] for f in fields if f.startswith("group=")]
            if len(tokens)!=1 or len(tokens[0])!=32:
                raise ValueError("请从悬停复测窗口发起现场确认。")
            group=tokens[0]
            fields=[f for f in fields if not f.startswith("group=")]
            tail=" ".join(fields)
            with self.wire_lock:
                self.require_motion()
                if (self.surface is None or self.point_ready or getattr(self,"_chess_path",None) is not None
                        or getattr(self,"_vacuum_output",None) is not None or self.motion_pending()
                        or self.current_calibration_position() is None):
                    raise ValueError("悬停前请核对九点校准、已知起点、泵阀及待执行动作。")
                stamp=(self.serial,self.control.generation,getattr(self,"_vacuum_revision",0),group)
                if operation=="hover_confirm":
                    if getattr(self,"_hover_challenge",None)!=stamp:
                        raise ValueError("现场确认已失效，请重新核对。")
                    self._hover_verified=stamp
                    self._hover_challenge=None
                    event("vacuum_operator_confirmed",group=group,physical_sensor=False)
                    return
                if getattr(self,"_hover_verified",None)!=stamp:
                    if operation=="hover_status":
                        self._hover_challenge=stamp
                        from robot.arm_control import OperatorConfirmationNeeded
                        raise OperatorConfirmationNeeded("需要现场确认泵阀")
                    raise ValueError("现场确认已失效，请重新核对。")
            if operation=="hover_status":
                return
            probe=getattr(self.serial,"check_link",None)
            if not callable(probe):
                raise ValueError("当前连接未提供控制板状态回包，无法开始悬停。")
            try:
                reply=probe()
            except (OSError,RuntimeError) as error:
                self.fail_link(error)
                raise
            self.require_motion()
            event("hover_usb_reply",task_id=self.control.task,reply=reply)
            if operation=="hover_clear":
                receipt=getattr(self,"_hover_receipt",None)
                point=self.current_calibration_position()
                if not receipt or receipt[0]!=stamp or not point or tuple(point[0])!=receipt[1]:
                    raise ValueError("没有匹配的上一轮悬停位置，不能自动让位。")
                start,origin,level=receipt[1:]
                above=(*start[:2],level)
                route=cartesian_leg(start,above,VERTICAL_STEP_MM)+cartesian_leg(above,(*origin[:2],level),TRAVEL_STEP_MM)
                validate_routes(self,[route])
                self._hover_receipt=None
                execute(self,route)
                while self.motion_pending():
                    self.motion_wait(.05)
                self.require_motion()
                return
        if operation == "verify":
            if (self.surface is None or self.point_ready or getattr(self, "_chess_path", None) is not None
                    or getattr(self, "_vacuum_output", None) is not None or self.motion_pending()):
                raise ValueError("请完成九点校准并等待机械臂停稳。")
            fields = tail.split()
            if len(fields)>=2 and fields[-2].startswith("id="):
                fields.pop(-2)
            if len(fields) not in (3,4) or fields[-1] != "track":
                raise ValueError("验证点位无效。")
            x, y = map(float, fields[:2])
            if not (isfinite(x) and isfinite(y)):
                raise ValueError("验证点位无效。")
            self.require_motion()
            point = self.current_calibration_position()
            if point is None:
                raise ValueError(START_POSE_MESSAGE)
            pick, place = Settings(namespace["ROOT"]).heights()
            start = point[0]
            level = max(start[2], PICK_TRAVEL_MIN_Z_MM, max(pick, place) + 35)
            hover = max(pick,place)+5 if len(fields)==3 else float(fields[2])
            if not isfinite(hover) or hover < max(pick,place)+5:
                raise ValueError("悬停高度不足。")
            level = max(level,hover)
            above_start, above_target = (*start[:2], level), (x, y, level)
            route = (cartesian_leg(start, above_start, VERTICAL_STEP_MM)
                     + cartesian_leg(above_start, above_target, TRAVEL_STEP_MM)
                     + cartesian_leg(above_target, (x, y, hover), VERTICAL_STEP_MM))
            validate_routes(self, [route])
            self._chess_tracking = self.connection
            try:
                execute(self, route)
                while self.motion_pending():
                    self.motion_wait(.05)
                self.require_motion()
                previous=getattr(self,"_hover_receipt",None)
                clear_origin=previous[2] if previous and previous[0]==stamp and previous[1]==tuple(start) else start
                self._hover_receipt=(stamp,(x,y,hover),tuple(clear_origin),level)
            finally:
                self._chess_tracking = None
            return
        if operation == "empty_pick" and not tail:
            with self.wire_lock:
                path = getattr(self,"_chess_path",None)
                if (path is None or path["peer"] is not self.connection or path["index"] != 1
                        or self.motion_pending() or self.last_cartesian_point != path["position"]
                        or len(path["stages"]) != 2):
                    raise ValueError("空吸恢复前无法确认吸嘴当前位置。")
                self.require_motion()
                raise ValueError("请先现场确认吸嘴为空并手动复位。")
        if operation == "prepare":
            discard_previous_plan(self)
            if getattr(self, "_chess_path", None) is not None or self.current_calibration_position() is None:
                raise ValueError("请先核对吸嘴起点和上一次搬运。")
            if getattr(self, "_vacuum_output", None) is not None:
                raise ValueError("吸嘴状态待核对，不能重新规划。")
            stages = json.loads(tail)
            if not isinstance(stages, list) or len(stages) not in (2, 4):
                raise ValueError("象棋搬运路径格式不正确。")
            for index, steps in enumerate(stages):
                kinds = tuple(step[0] for step in steps)
                expected = ("move", "move", "pick", "move") if index % 2 == 0 else (
                    "move", "move", "down", "move")
                if kinds != expected:
                    raise ValueError("象棋搬运步骤格式不正确。")
            start = self.last_cartesian_point
            stages = prepare_segmented_transfer(self,stages)
            profile = validate(load(namespace["ROOT"]), require_grip=True)
            with self.wire_lock:
                self.require_motion()
                self._chess_review = None
                self._chess_path = dict(stages=stages, index=0, peer=self.connection,
                                        profile=profile, timer=None, position=start, viewed=False,
                                        audit_task=self.control.task)
            return
        if operation in ("review_hold", "review_resume") and not tail:
            with self.wire_lock:
                path = getattr(self, "_chess_path", None)
                if (not path or path["peer"] is not self.connection or not path["viewed"]
                        or path["index"] % 2 != 1 or self.motion_pending()
                        or self.last_cartesian_point != path["position"]
                        or self._vacuum_output is not self.serial
                        or self.vacuum_state != "VACUUM_HOLDING"):
                    raise ValueError("复核位置或吸嘴输出已变化。")
                path["review_hold"] = operation == "review_hold"
                if path["timer"] is not None:
                    path["timer"].cancel()
                    path["timer"] = None
                vacuum_transition(self, self.vacuum_state, operation)
            return
        if operation in ("view","carry") and tail in ("", "track"):
            with self.wire_lock:
                path = getattr(self, "_chess_path", None)
                carrying = path is not None
                current = self.last_cartesian_point
                if carrying:
                    index = path["index"]
                    if (index % 2 != 1 or path["viewed"] or path["peer"] is not self.connection
                            or current != path["position"] or self._vacuum_output is not self.serial):
                        raise ValueError("取子复核位置已失效。")
                    placement = path["stages"][index]
                    other = tuple(placement[-1][1:])
                else:
                    receipt = getattr(self, "_chess_review", None)
                    if (receipt is None or receipt[:3] != (self.connection, self.control.generation, current)
                            or self._vacuum_output is not None):
                        raise ValueError("落子复核位置已失效。")
                    other = receipt[3]
            if operation == "carry":
                if not carrying or self.vacuum_state != "VACUUM_HOLDING":
                    raise ValueError("缺少正在吸取的棋子搬运计划。")
                above_target = ("move", *other[:2], current[2])
                split = placement.index(above_target)+1 if current[:2]!=other[:2] else 0
                route,remaining = placement[:split],placement[split:]
                if any(step[0] != "move" or step[3] != current[2] for step in route):
                    raise ValueError("横移路径未保持搬运高度。")
            else:
                for point in inspection_points(current,other):
                    route = cartesian_leg(current,point,TRAVEL_STEP_MM)
                    if carrying:
                        # Replace the original horizontal approach. Keep descent, release and lift.
                        above_target = (*other[:2], current[2])
                        approach_end = placement.index(("move", *above_target)) + 1 if current[:2] != other[:2] else 0
                        remaining = cartesian_leg(point,above_target,TRAVEL_STEP_MM) + placement[approach_end:]
                    try:
                        validate_routes(self,[route,remaining] if carrying else [route])
                    except (ValueError, RuntimeError):
                        continue
                    break
                else:
                    raise ValueError("附近没有通过校验的高位复核路径。")
            with self.wire_lock:
                self.require_motion()
                if carrying:
                    if self._chess_path is not path:
                        raise ValueError("取子期间已停止。")
                    path["viewed"] = True
                else:
                    self._chess_review = None
            self._chess_tracking = self.connection if tail == "track" else None
            try:
                execute(self,route)
                while self.motion_pending():
                    self.motion_wait(.05)
                with self.wire_lock:
                    self.require_motion()
                    if carrying:
                        path["position"] = self.last_cartesian_point
                        path["stages"][index] = remaining
            except Exception:
                self.pause()
                raise
            finally:
                self._chess_tracking = None
            return
        if operation == "transfer" and tail in ("", "track"):
            from robot.chess_board import load_piece_top_z

            path = getattr(self, "_chess_path", None)
            if (path is None or path["peer"] is not self.connection or path["index"] != 0
                    or len(path["stages"]) != 2 or self.last_cartesian_point != path["position"]):
                raise ValueError("缺少本次已校验的取放路径。")
            end = tuple(path["stages"][-1][-1][1:])
            validate_routes(self, [parking_route(end, load_piece_top_z(Path(namespace["ROOT"])))])
            suffix = " track" if tail else ""
            run(self, "chess step 0" + suffix)
            run(self, "chess step 1" + suffix)
            return park_nozzle(self)
        if operation != "step":
            raise ValueError("未知象棋动作。")
        index_text, _, option = tail.partition(" ")
        if option not in ("","track"):
            raise ValueError("未知坐标回报选项。")

        with self.wire_lock:
            path = getattr(self, "_chess_path", None)
            if path is None or path["peer"] is not self.connection or path.get("review_hold") or str(path["index"]) != index_text:
                raise ValueError("象棋动作重复、超时或连接已变化，请重新核对盘面。")
            if self.last_cartesian_point != path["position"]:
                raise ValueError("吸嘴起点已变化，请重新核对盘面。")
            index = path["index"]
            origin = path["position"]
            path["index"] += 1
            if path["timer"] is not None:
                path["timer"].cancel()
                path["timer"] = None
        self._vacuum_profile = path["profile"]
        self._chess_tracking = path["peer"] if option=="track" else None
        try:
            execute(self, path["stages"][index])
            while self.motion_pending():
                self.motion_wait(.05)
            with self.wire_lock:
                self.require_motion()
                path["position"] = self.last_cartesian_point
                if index % 2 == 0:
                    def timeout():
                        with self.wire_lock:
                            if getattr(self, "_chess_path", None) is path and path["index"] == index + 1 and path["timer"] is timer:
                                with scope(path.get("audit_task")):
                                    audit("motion_timeout", level="ERROR", status="FAILED", error="等待放置超时")
                                    self.pause()
                    timer = Timer(35, timeout)
                    timer.daemon = True
                    path["timer"] = timer
                    timer.start()
                elif path["index"] == len(path["stages"]):
                    self._chess_path = None
                    self._chess_review = (self.connection, self.control.generation, path["position"], origin)
                if index % 2:
                    path["viewed"] = False
        except Exception:
            self.pause()
            raise
        finally:
            self._vacuum_profile = None
            self._chess_tracking = None

    cls.do_command = run
    cls.prepare_segmented_transfer = prepare_segmented_transfer
    cls.park_nozzle = park_nozzle



def estimate_settled_xyz(resolve, pulses, seed):
    """Invert the same calibrated pulse model near a previous Cartesian target."""
    import numpy as np

    requested = np.asarray(pulses,dtype=float)
    start = np.asarray(seed,dtype=float)
    point = start.copy()
    basis = np.eye(3)*1.5
    for _ in range(10):
        try:
            observed = np.asarray(resolve(tuple(point))[1],dtype=float)
            residual = requested - observed
            if max(np.abs(residual))<=1:
                return tuple(map(float,point))
            slope = np.column_stack([
                (np.asarray(resolve(tuple(point+delta))[1],dtype=float)
                 - np.asarray(resolve(tuple(point-delta))[1],dtype=float))/3
                for delta in basis])
            if np.linalg.cond(slope)>40:
                return None
            delta = np.linalg.solve(slope,residual)
        except (ValueError,np.linalg.LinAlgError):
            return None
        length = np.linalg.norm(delta)
        point += delta * min(1.,8./max(length,.01))
        if np.linalg.norm(point-start)>35:
            return None
    return None


def install(namespace):
    from tkinter import messagebox
    from robot.board_mapping import BoardMappingStore
    from robot.calibration_history import install as install_calibration_history
    from robot.calibration_travel import CLEARANCE_MM
    from robot.chess_board import load_piece_top_z

    cls = namespace["RobotSerialPortWindow"]
    root = namespace["ROOT"]
    from threading import get_ident
    from robot.arm_control import Control
    from robot.operation_log import Task, context, event as audit, interaction, scope, take_wire_context
    if cls.__dict__.get("_control_installed"):
        return
    old_setup = cls.setup_flow
    old_open, old_fail = cls.serialopen, cls.fail_link
    old_service = cls.start_service
    def start_service(self):
        if self.service is not None:
            return
        try:
            self.require_motion()
            self.control.lease.claim()
        except (RuntimeError, OSError) as error:
            self.show_status(str(error))
            return
        return old_service(self)

    old_start, old_write = cls._start_action, cls.write_pwm
    old_wait = cls.motion_wait

    def current_point(self):
        return self.control.current

    def set_current_point(self, point):
        # The frozen controller uses this attribute for planning and clears it on raw moves.
        self.control.current = tuple(point) if point is not None else None

    def setup(self, *args, **kwargs):
        self.vacuum_state = "VACUUM_OFF"
        self.control = Control(self, root, namespace["LOG"])
        result=old_setup(self, *args, **kwargs)
        from robot.operation_log import attach
        from robot.operation_log import attach_hid_log
        attach_hid_log()
        if getattr(self,"root",None) is not None:
            attach(self.root)
        return result

    def serialopen(self, *args, **kwargs):
        try:
            self.control.lease.claim()
        except (RuntimeError, OSError) as error:
            audit('usb_connection', status='FAILED', error=str(error))
            self.show_status(str(error))
            return
        try:
            was_connected = self.connecting
            result = old_open(self, *args, **kwargs)
            if not was_connected and self.connecting:
                self.cancel_motion.set()
                self.control.stop("new_connection")
            audit("usb_connection", status="CONNECTED" if self.connecting else "FAILED",
                  device=str(getattr(self.serial, "port", None)))
            return result
        finally:
            if not self.connecting and not self.serial.isOpen():
                self.control.lease.close()

    def start_action(self, title, worker, complete, require_ready):
        if not require_ready:
            return old_start(self, title, worker, complete, require_ready)
        state = "EXECUTING"
        if "定位" in title:
            state = "LOCATING"
        elif "校准" in title or "前往第" in title:
            state = "CALIBRATING"
        elif "停靠" in title:
            state = "PARKING"
        user = interaction.get()
        cal = getattr(self, "_audit_calibration", None)
        generation = self.control.generation
        def guarded_work():
            if generation != self.control.generation:
                raise RuntimeError("停止前排队的任务已失效。")
            return worker()
        def run():
            token = interaction.set(user)
            try:
                if cal:
                    with cal.activate():
                        return self.control.run(state, title, guarded_work)
                return self.control.run(state, title, guarded_work)
            finally:
                interaction.reset(token)
        return old_start(self,title,run,complete,require_ready)

    def write_pwm(self, data):
        if self.control.owner != get_ident():
            raise RuntimeError("控制指令缺少当前运动任务。")
        with self.wire_lock:
            self.require_motion()
            control = self.control
            if control.current is None and control.confidence == "unknown":
                raise ValueError("请先实测并确认吸嘴参考位置。")
            if b"#003P" in data or b"#004P" in data:
                if getattr(self, "_authorized_air_packet", None) != data:
                    raise ValueError("泵阀写入需要吸放阶段授权。")
                from robot.operation_log import event
                self._vacuum_revision=getattr(self,"_vacuum_revision",0)+1
                event("pump_command",task_id=self.control.task,command=data.decode("ascii","replace"),physical_feedback=None)
            _, commands = namespace["parse_pwm"](data)
            axes = [(axis, pulse) for axis, pulse, _ in commands if axis < 3]
            control.sending(data, getattr(self, "_nozzle_request", None), axes)
            audit("servo_command", source="MOTION", status="REQUESTED", command=data.decode("ascii"),
                  axes=axes, timings_ms=[(axis, ms) for axis, _, ms in commands],
                  stage=getattr(self, "_audit_stage", None))
            try:
                wait = old_write(self, data)
            except Exception as error:
                audit("usb_command_failed", status="FAILED", error=str(error), command=data.decode("ascii"))
                if control.pending is not None:
                    control.pending = None
                    control.current = self.last_cartesian_point = self._pulse_xyz_anchor = None
                    control.confidence, control.source = "unknown", "command_failed"
                    self.pause()
                raise
            control.sent(axes)
            return wait

    def motion_wait(self, seconds):
        old_wait(self, seconds)
        with self.wire_lock:
            pending = self.control.pending
            if pending is not None and pending[1] is None and not self.motion_pending():
                self.require_motion()
                self.control.settled_position(None, pending[0])

    def fail_link(self, error):
        self.cancel_motion.set()
        with self.wire_lock:
            control = self.control
            first_failure = control.fault is None
            if first_failure and getattr(self, "_vacuum_output", None) is not None:
                vacuum_transition(self, "VACUUM_ERROR", "usb_link_failure")
            if first_failure:
                control.fault = str(error)
            result = old_fail(self,error)
            audit("usb_link_failure", status="FAILED", error=str(error), task_id=control.task or getattr(self,"_interrupted_task",None))
            self._pulse_xyz_anchor = self._stopped_reference = None
            self._hover_receipt = self._hover_verified = self._hover_challenge = None
            path = getattr(self, "_chess_path", None)
            self._chess_path = None
            if path and path["timer"] is not None:
                path["timer"].cancel()
            if first_failure:
                control.stop("transport_fault")
            transition = "link_failure" if first_failure else "link_fault_followup"
            control.event("ERROR", transition, str(error), save=True)
            return result

    old_calibration_path = namespace["calibration_path"]
    old_plan = cls.execute_plan
    old_stop, old_poll, old_send = cls._send_stop, cls.poll_flow, cls.sendmsg
    old_disconnect = cls.serialclose
    old_send_pose, old_update_label = cls.send_pose, cls.update_link_label
    old_locate_menu = cls.locatebuttoncmd

    def locate_menu(self):
        opening = self.locatebutton["text"] == "棋盘定位"
        result = old_locate_menu(self)
        if opening and self.locatebutton["text"] == "结束定位":
            window = self.locatewindow
            for widget in window.grid_slaves():
                row = int(widget.grid_info()["row"])
                if row in (1, 2):
                    widget.destroy()
                elif row > 2:
                    widget.grid_configure(row=row-2)
            window.update_idletasks()
            window.geometry(f"{max(650,window.winfo_reqwidth())}x{window.winfo_reqheight()}")
        return result

    def locate_chess(self):
        if self.calcparambutton["text"] != "机械臂校准" or self.point_ready:
            self.show_status("请先完成并关闭机械臂九点校准。")
            return
        try:
            self.require_motion()
            if self.surface is None:
                raise ValueError("请先完成机械臂九点校准。")
            if self.service is not None or self.action_lock.locked():
                raise ValueError("请先退出「下棋&抓取」，并等机械臂停稳。")
        except (ValueError, RuntimeError) as error:
            self.show_status(str(error))
            return
        initial = self.current_calibration_position() is None
        if initial:
            self.resume_motion()
            return

        def finish(_result):
            parent = self.locatewindow if self.locatewindow.winfo_exists() else self.root
            if messagebox.askyesno("确认棋盘位置",
                    "请确认吸嘴依次经过了棋盘河界两端的外框中点正上方，且红方朝向相机画面上侧。"
                    "确认后保持棋盘和相机固定，打开对弈画面，程序会自动计算 90 个点位。",
                    default=messagebox.NO,parent=parent):
                try:
                    BoardMappingStore(root).confirm_fixture()
                except (OSError, ValueError) as error:
                    self.show_status(str(error))
                else:
                    self.show_status("棋盘位置已确认，请保持原位并打开对弈。")
            else:
                self.show_status("请将棋盘河界两端对准定位位置，再确认象棋棋盘定位。")

        self.run_motion("正在定位象棋棋盘两侧中点",
                        lambda: self.locate_chess_board(allow_initial_approach=initial),finish)

    def minimum_horizontal_z():
        return load_piece_top_z(Path(root)) + 15

    def calibration_path(current, target, target_pose, nominal_pose, *,
                         allow_initial_approach=False, clearance_mm=CLEARANCE_MM):
        # Use the same height floor for planning and for the lateral motion guard.
        clearance_mm = max(clearance_mm, minimum_horizontal_z() - target[2])
        return old_calibration_path(current, target, target_pose, nominal_pose,
                                    allow_initial_approach=allow_initial_approach,
                                    clearance_mm=clearance_mm)

    def execute_plan(self, operations, **options):
        paired = any(isinstance(step, (list, tuple)) and step and step[0] in ("pick", "down")
                     for step in operations) if isinstance(operations, (list, tuple)) else False
        if not paired:
            return old_plan(self, operations, **options)
        self._vacuum_profile = validate(load(root), require_grip=True)
        try:
            return old_plan(self, operations, **options)
        finally:
            try:
                mark_interrupted(self)
            finally:
                self._vacuum_profile = None

    def pick(self):
        profile = getattr(self, "_vacuum_profile", None)
        if profile is None:
            raise ValueError("请使用完整搬运计划或「吸放设置」试吸。")
        return grip(self, profile)

    def down(self):
        profile = getattr(self, "_vacuum_profile", None)
        if profile is None:
            raise ValueError("放子需要已核对的搬运计划。")
        return release(self, profile)

    old_resolve = cls.resolve_pose
    def resolve_pose(self, point, *args, **kwargs):
        try:
            result = old_resolve(self, point, *args, **kwargs)
        except (ValueError, RuntimeError) as error:
            audit("pose_rejected", status="FAILED", xyz=point, error=str(error))
            raise
        if context.get()[0]:
            audit("pose_resolved", level="DEBUG", xyz=point, joint_angles=result[0], pulses=result[1])
        return result

    def send_pose(self, pose, duration=None, point=None):
        current = self.last_cartesian_point
        if point is not None and current is not None and dist(current[:2], point[:2]) > .2:
            try:
                floor = minimum_horizontal_z()
            except (ValueError, RuntimeError, OSError):
                floor = None
            if floor is not None and min(current[2], point[2]) < floor:
                raise ValueError("吸嘴在低位。先原地抬高，再横移，最后原地下降。")
        audit("pose_started", status="RUNNING", task_id=self.control.task, start=current, target=point, pose=pose,
              requested_duration_ms=duration, stage=getattr(self,"_audit_stage",None),
              position_confidence=self.control.confidence)
        self._nozzle_request = tuple(point) if point is not None else None
        generation = self.control.generation
        try:
            result = old_send_pose(self, pose, duration, point=point)
            with self.wire_lock:
                self.require_motion()
                if generation != self.control.generation:
                    raise RuntimeError("动作期间机械臂位置参考已失效。")
                if point is not None:
                    self._pulse_xyz_anchor = tuple(point)
                    self.control.settled_position(tuple(point), generation)
            return result
        finally:
            self._nozzle_request = self._nozzle_in_flight = None

    def update_link_label(self):
        old_update_label(self)
        label = getattr(self, "z_readout", None)
        if label is None:
            return
        active = getattr(self, "_nozzle_in_flight", None)
        ready = (self.connecting and self.link_ready and not self.cancel_motion.is_set()
                 and not self.stop_pending.is_set())
        point = (active or self.last_cartesian_point) if ready else None
        if point is None:
            text = "吸嘴目标  — mm"
            seed = getattr(self,"_pulse_xyz_anchor",None)
            pulses = tuple(self.last_engine_list)
            if ready and seed is not None and len(pulses)==3 and None not in pulses and not self.motion_pending():
                key = (pulses,seed)
                if getattr(self,"_pulse_xyz_key",None)!=key:
                    self._pulse_xyz_key = key
                    self._pulse_xyz_estimate = None

                    def calculate():
                        estimate = estimate_settled_xyz(self.resolve_pose,pulses,seed)
                        if self._pulse_xyz_key==key:
                            self._pulse_xyz_estimate = estimate

                    Thread(target=calculate,name="xiangqi-pulse-xyz",daemon=True).start()
                estimate = self._pulse_xyz_estimate
                if estimate is not None:
                    x,y,z = estimate
                    text = f"吸嘴脉冲估算  X {x:.1f}   Y {y:.1f}   Z {z:.1f} mm"
        else:
            x, y, z = point
            basis = "吸嘴目标" if active is not None else (
                "吸嘴实测参考" if self.control.confidence == "operator" else "吸嘴估计位置")
            text = f"{basis}  X {x:.1f}   Y {y:.1f}   Z {z:.1f} mm"
            if active is not None:
                text += " · 运动中"
        label.configure(text=text, width=0)

    def sendmsg(self, engine0, engine1, engine2, engine3, run_time):
        duration = max(0, min(round(run_time), 9999))
        fields = "".join(f"#{axis:03d}P{round(value):04d}T{duration:04d}!"
                         for axis, value in enumerate((engine0, engine1, engine2)) if value is not None)
        if fields:
            wait = self.write_pwm(("{" + fields + "}\n").encode("ascii"))
            self._nozzle_in_flight = getattr(self, "_nozzle_request", None)
            peer = getattr(self,"_chess_tracking",None)
            if peer is not None and self._nozzle_in_flight is not None:
                data = json.dumps(self._nozzle_in_flight, allow_nan=False)
                peer.sendall(("pose " + data + "\n").encode("ascii"))
            self.motion_wait(wait)
    sendmsg.__defaults__ = old_send.__defaults__

    def stop(self):
        self.cancel_motion.set()
        task = self.control.task or (getattr(self, "_chess_path", None) or {}).get("audit_task") or context.get()[0]
        if task:
            self._interrupted_task = task
        with scope(task or context.get()[0], context.get()[1]):
            audit("motion_stop", source="SYSTEM", status="PAUSED")
            cal = getattr(self, "_audit_calibration", None)
            if cal:
                cal.state("CANCELLED", result="校准中断")
                self._audit_calibration = None
            return stop_internal(self)

    def stop_internal(self):
        with self.wire_lock:
            port = self.serial
            control = self.control
            if control.stop_port is port:
                return
            control.stop_port = port
            self._stopped_reference = None
            known = None
            if (control.fault is None and not self.action_lock.locked() and not self.motion_pending()
                    and getattr(self, "_nozzle_in_flight", None) is None
                    and getattr(self, "_vacuum_output", None) is None):
                known = self.current_calibration_position()
            if control.fault is None:
                control.stop()
            self._pulse_xyz_anchor = None
            try:
                path = getattr(self, "_chess_path", None)
                self._chess_path = None
                if path and path["timer"] is not None:
                    path["timer"].cancel()
                result = old_stop(self)
                if known and self.serial is port and self.connecting and self.link_ready and port.isOpen():
                    self._stopped_reference = (port, tuple(known[0]), tuple(known[1]))
                return result
            finally:
                if control.fault is None:
                    mark_interrupted(self)

    def disconnect(self):
        self._resume_requested = False
        self._pulse_xyz_anchor = None
        self._pulse_xyz_key = None
        self._pulse_xyz_estimate = None
        if not self.action_lock.locked() and not self.motion_pending() and not self.stop_pending.is_set():
            mark_interrupted(self)
        try:
            return old_disconnect(self)
        finally:
            if not self.serial.isOpen():
                self.control.closed()
                audit("usb_disconnected", status="DISCONNECTED")
                self._stopped_reference = None

    def resume_motion(self):
        task = Task("故障恢复", parent_task_id=getattr(self, "_interrupted_task", None))
        with task.activate():
            task.state("RECOVERING")
            result = resume_internal(self)
            if isinstance(result,str):
                task.state("FAILED",error=result)
                return None
            task.state("SUCCEEDED" if result else "CANCELLED",
                       result="现场确认并建立位置参考" if result else "未建立新位置参考")
            return result

    def resume_internal(self):
        def ready():
            return (self.serial is port and self.connecting and self.link_ready and port.isOpen()
                    and not self.motion_pending() and not self.stop_pending.is_set()
                    and not getattr(self,"_vacuum_output",None) and not getattr(self,"_chess_path",None)
                    and self.control.generation == generation and self.control.owner is None)
        if (not self.cancel_motion.is_set() and self.control.confidence == "operator"
                and self.current_calibration_position() is not None):
            return
        port = self.serial
        generation = self.control.generation
        if not ready() or self.action_lock.locked():
            self.show_status("请等待停止流程完成，并核对控制板和泵阀。")
            return
        reference = getattr(self, "_stopped_reference", None)
        point = reference[1] if reference and reference[0] is port else PARK_POINT
        if not messagebox.askyesno("恢复机械臂位置",
                f"请实测吸嘴已停在 {point} mm，泵阀已复位、吸嘴为空。全部核实后确认。",
                default=messagebox.NO,parent=self.root):
            return
        if not self.action_lock.acquire(blocking=False):
            return
        try:
            with self.wire_lock:
                if not ready():
                    self.show_status("状态已改变，请重新核对。")
                    return
                self.control.lease.claim()
                if reference and reference[0] is port:
                    pulses = reference[2]
                elif self.surface is None:
                    pulses = self.calibration_nominal(point)[1]
                else:
                    pulses = self.resolve_pose(point)[1]
                from robot.pulse_limits import enforce_limits, load_limits
                enforce_limits(load_limits(Path(root)),enumerate(pulses))
                self.control.event("STOPPED","operator_confirmed_stationary")
                self.control.event("RECOVERING","checking_reference")
                pulse_source = "last_command" if reference and reference[0] is port else "model"
                self.control.confirm_reference(point, pulses, pulse_source)
                self.control.event("RECOVERING","operator_confirmed_reference",save=True)
                self.last_cartesian_point = self._pulse_xyz_anchor = tuple(point)
                self.last_engine_list = list(pulses)
                self._stopped_reference = None
                self.cancel_motion.clear()
                self.control.event("IDLE","recovered")
        except (OSError, RuntimeError, ValueError) as error:
            self.show_status(str(error))
            return str(error)
        finally:
            self.action_lock.release()
        self.show_status("已记录实测位置。请核对棋盘后继续。")
        self._interrupted_task = None
        return True

    def poll(self):
        run = getattr(self, "runbutton", None)
        button = getattr(self, "_vacuum_settings_button", None)
        if run is not None and run.winfo_exists() and (button is None or not button.winfo_exists()):
            group = run.master
            children = group.pack_slaves()
            index = children.index(run) if run in children else 0
            if index and isinstance(children[index - 1], tk.Label) and not children[index - 1].cget("text"):
                children[index - 1].pack_forget()
            tools = ttk.Frame(group)
            tools.pack(before=run, pady=(4, 2))
            button = ttk.Button(tools, text="吸放设置", command=lambda: open_settings(self, root))
            button.pack(side="left")
            park = ttk.Button(tools, text="一键停靠", command=lambda: request_park(self))
            park.pack(side="left", padx=(6, 0))
            from robot.operation_log import show_in_controller
            logs = ttk.Button(group, text="操作日志", command=lambda: show_in_controller(self.root))
            logs.pack(after=tools, pady=(0, 3))
            self._vacuum_settings_button, self._park_button = button, park
            # The original frame height clipped the status after adding the controls.
            group.pack_propagate(True)
            group.pack_configure(fill="x")
            label = self.link_label
            label.configure(justify="left")
            label.pack_configure(fill="x", padx=6, pady=(4, 4))
            group.bind("<Configure>", lambda event: label.configure(wraplength=max(100, event.width - 12)), add="+")
        return old_poll(self)

    cls.execute_plan, cls.suckup, cls.suckdown = execute_plan, pick, down
    cls.sendmsg, cls._send_stop, cls.poll_flow = sendmsg, stop, poll
    cls.serialclose = disconnect
    cls.resume_motion = resume_motion
    cls.locatebuttoncmd = locate_menu
    cls.chesslocatebuttoncmd = locate_chess
    cls.send_pose, cls.update_link_label = send_pose, update_link_label
    cls.resolve_pose = resolve_pose
    namespace["calibration_path"] = calibration_path
    install_checked_plan(namespace, cls, old_plan)
    checked = cls.do_command
    def dispatch(self, message):
        base, marker, header = message.rpartition(" @audit=")
        if marker and base.startswith("chess "):
            _, metadata = take_wire_context("@audit=" + header + " " + base)
            if metadata[0]:
                with scope(*metadata):
                    return dispatch_internal(self, base)
        return dispatch_internal(self, message)

    def dispatch_internal(self, message):
        operation_fields = message.split()
        if operation_fields[:2] not in (["chess","hover_status"],["chess","hover_confirm"],
                                       ["chess","verify"],["chess","hover_clear"]):
            self._hover_receipt=None
        operation = operation_fields[:2]
        if operation != ["chess", "view"]:
            self._chess_review = None
        label = " ".join(operation)
        state = {"chess park":"PARKING","chess validate":"LOCATING","chess verify":"LOCATING",
                 "chess hover_clear":"LOCATING","chess recovery_check":"RECOVERING"}.get(label, "EXECUTING")
        request=next((v[3:] for v in operation_fields if v.startswith("id=")),None) if label in ("chess verify","chess hover_clear") else None
        def work():
            previous = getattr(self, "_audit_stage", None)
            self._audit_stage = ("取棋与安全抬升" if operation_fields[2:3] == ["0"] else
                                 "搬运、放置与安全抬升") if label == "chess step" else label
            try:
                result = checked(self, message)
                audit("control_reply", source="COMMUNICATION", status="FLOW_ENDED",
                      operation=label)
                return result
            except Exception as error:
                audit("control_reply", source="COMMUNICATION", status="FAILED",
                      operation=label, error=str(error))
                raise
            finally:
                self._audit_stage = previous
        return self.control.run(state,label,work,task_id=request)
    cls.do_command = dispatch
    cls.last_cartesian_point = property(current_point, set_current_point)
    cls.setup_flow, cls.serialopen, cls.fail_link = setup, serialopen, fail_link
    cls.start_service = start_service
    cls._start_action, cls.write_pwm = start_action, write_pwm
    cls.motion_wait = motion_wait
    install_calibration_history(namespace)
    cls._control_installed = True
