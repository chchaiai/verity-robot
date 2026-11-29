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


def grip(controller, profile):
    profile = validate(profile, require_grip=True)
    with controller.wire_lock:
        controller.require_motion()
        controller._vacuum_output = controller.serial
        controller.write_pwm(packet(profile["grip_p3"], profile["grip_p4"]))
    controller.motion_wait(PICKUP_DWELL_SECONDS)


def release(controller, profile):
    with controller.wire_lock:
        controller.require_motion()
        controller._vacuum_output = controller.serial
        controller.write_pwm(packet(profile["release_p3"], profile["release_p4"]))
    controller.motion_wait(.35)
    with controller.wire_lock:
        controller.require_motion()
        reset_outputs(controller)


def reset_outputs(controller, *, pending_only=False):
    """Send the neutral pump states on the selected connection even after an arm stop."""
    with controller.wire_lock:
        pending = getattr(controller, "_vacuum_output", None)
        if pending_only and pending is None:
            return
        port = controller.serial
        if not controller.connecting or not port.isOpen() or (pending_only and pending is not port):
            raise RuntimeError("泵阀重置指令未送达，请检查控制板连接和泵阀状态。")
        controller._vacuum_output = port
        data = NEUTRAL + b"\n"
        try:
            if port.write(data) != len(data):
                raise OSError("泵阀重置指令写入不完整")
        except OSError as error:
            controller.fail_link(error)
            raise RuntimeError("泵阀重置指令发送失败，请检查控制板连接和泵阀状态。") from error
        controller._vacuum_output = None


def stop_outputs(controller):
    try:
        reset_outputs(controller, pending_only=True)
    except RuntimeError as error:
        controller.ui_events.put((str(error), None, None))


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
                    release(controller, profile)
            finally:
                stop_outputs(controller)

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
        if close and not controller.connecting and getattr(controller, "_vacuum_output", None) is None:
            top.destroy()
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
                reset_outputs(controller)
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


START_POSE_MESSAGE = ("吸嘴起点未知。请先在机械臂控制窗口建立已知坐标，"
                      "再点「一键停靠」。")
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
    level = max(start[2], PICK_TRAVEL_MIN_Z_MM, max(max(stage[0][3], stage[-2 if i % 2 else -1][3])
                              for i,stage in enumerate(stages)) + TRAVEL_EXTRA_MM)
    point = tuple(start)

    def leg(end, stride):
        nonlocal point
        moves = cartesian_leg(point, end, stride)
        point = end
        return moves

    expanded = []
    for index, stage in enumerate(stages):
        contact = tuple(stage[1][1:])
        x, y, z = contact
        if z >= level:
            raise ValueError("取放接触高度必须低于横移高度。")
        route = leg((*point[:2], level), VERTICAL_STEP_MM)
        route += leg((x, y, level), TRAVEL_STEP_MM)
        route += leg(contact, VERTICAL_STEP_MM)
        route.append(tuple(stage[2]))
        route += leg((x, y, level), VERTICAL_STEP_MM)
        if index % 2:
            park = tuple(stage[-1][1:])
            route += leg((*park[:2], level), TRAVEL_STEP_MM)
            route += leg(park, VERTICAL_STEP_MM)
        expanded.append(route)
    return expanded


def prepare_capture_trial(controller, root, square):
    from robot.chess_board import load_piece_top_z
    from robot.chess_transfer import FIXED_STORAGE, Settings, transfer
    from robot.manual_chess import ManualRobot
    settings = Settings(root)
    pick_z, place_z = settings.heights()
    arm = ManualRobot()
    try:
        x, y, _ = arm.square_xyz(square)
        path = transfer((x,y,pick_z), FIXED_STORAGE, PARK_POINT,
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
    listener = controller.service
    if listener is None:
        controller.run_motion("正在停靠…", controller.park_nozzle,
                              lambda _: controller.show_status("停靠完成，可以开始或继续对局。"))
        return
    if controller.connection is not None:
        controller.show_status("对局正在与机械臂通信，当前动作结束后再停靠。")
        return

    controller._park_requested = True
    controller.show_status("正在停靠…")

    def run():
        try:
            address = listener.getsockname()
            host = "127.0.0.1" if address[0] == "0.0.0.0" else address[0]
            with socket.create_connection((host, address[1]), timeout=3) as peer:
                peer.settimeout(45)
                peer.sendall(b"chess park\n")
                with peer.makefile("rb") as response:
                    reply = response.readline(4096).decode("utf-8").strip()
            if reply != "done":
                raise RuntimeError(reply.removeprefix("error:").strip() or "未收到停靠回执，请检查机械臂状态。")
            text = "停靠完成，可以开始或继续对局。"
        except (OSError, ValueError, RuntimeError) as error:
            text = f"停靠未完成。{error}"
        finally:
            controller._park_requested = False
        controller.ui_events.put((text, None, None))

    Thread(target=run, name="xiangqi-park", daemon=True).start()


def install_checked_plan(namespace, cls, execute):
    from threading import Timer

    old_command = cls.do_command

    def prepare_segmented_transfer(self, stages):
        planner = namespace["prepare_plan"]
        limits = namespace["load_limits"](Path(namespace["ROOT"]))
        centers = (namespace["INIT_ENGINE"],) * namespace["ENGINE_NUM"]
        for steps in stages:
            planner(steps, self.resolve_pose, limits, centers)
        expanded = segmented_transfer(stages, self.last_cartesian_point)
        for steps in expanded:
            planner(steps, self.resolve_pose, limits, centers)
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
        if operation == "ready" and not tail:
            with self.wire_lock:
                discard_previous_plan(self)
            if self.current_calibration_position() is None:
                raise ValueError(START_POSE_MESSAGE)
            return
        if operation == "prepare":
            if getattr(self, "_vacuum_output", None) is not None:
                raise ValueError("吸嘴状态待核对，不能重新规划。")
            stages = json.loads(tail)
            if not isinstance(stages, list) or len(stages) not in (2, 4):
                raise ValueError("象棋搬运路径格式不正确。")
            for index, steps in enumerate(stages):
                kinds = tuple(step[0] for step in steps)
                expected = ("move", "move", "pick", "move") if index % 2 == 0 else (
                    "move", "move", "down", "move", "move")
                if kinds != expected:
                    raise ValueError("象棋搬运步骤格式不正确。")
            start = self.last_cartesian_point
            stages = prepare_segmented_transfer(self, stages)
            profile = validate(load(namespace["ROOT"]), require_grip=True)
            with self.wire_lock:
                self.require_motion()
                self._chess_path = dict(stages=stages, index=0, peer=self.connection,
                                        profile=profile, timer=None, position=start)
            return
        if operation != "step":
            raise ValueError("未知象棋动作。")
        index_text, _, option = tail.partition(" ")
        if option not in ("","track"):
            raise ValueError("未知坐标回报选项。")

        with self.wire_lock:
            path = getattr(self, "_chess_path", None)
            if path is None or path["peer"] is not self.connection or str(path["index"]) != index_text:
                raise ValueError("象棋动作重复、超时或连接已变化，请重新核对盘面。")
            if self.last_cartesian_point != path["position"]:
                raise ValueError("吸嘴起点已变化，请重新核对盘面。")
            index = path["index"]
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
                            if getattr(self, "_chess_path", None) is path and path["index"] == index + 1:
                                self.pause()
                    timer = Timer(15, timeout)
                    timer.daemon = True
                    path["timer"] = timer
                    timer.start()
                elif path["index"] == len(path["stages"]):
                    self._chess_path = None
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
    cls = namespace["RobotSerialPortWindow"]
    root = namespace["ROOT"]
    old_plan = cls.execute_plan
    old_stop, old_poll, old_send = cls._send_stop, cls.poll_flow, cls.sendmsg
    old_disconnect = cls.serialclose
    old_send_pose, old_update_label = cls.send_pose, cls.update_link_label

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
                stop_outputs(self)
            finally:
                self._vacuum_profile = None

    def pick(self):
        profile = getattr(self, "_vacuum_profile", None)
        if profile is None:
            raise ValueError("请使用完整搬运计划或「吸放设置」试吸。")
        return grip(self, profile)

    def down(self):
        profile = getattr(self, "_vacuum_profile", None)
        return release(self, profile if profile is not None else load(root))

    def send_pose(self, pose, duration=None, point=None):
        current = self.last_cartesian_point
        if point is not None and current is not None and dist(current[:2], point[:2]) > .2:
            from robot.chess_board import load_piece_top_z
            try:
                board_top = load_piece_top_z(Path(root))
            except (ValueError, RuntimeError, OSError):
                board_top = None
            if board_top is not None and min(current[2], point[2]) < board_top + 15:
                raise ValueError("吸嘴在低位。先原地抬高，再横移，最后原地下降。")
        self._nozzle_request = tuple(point) if point is not None else None
        try:
            result = old_send_pose(self, pose, duration, point=point)
            if point is not None:
                self._pulse_xyz_anchor = tuple(point)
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
            text = f"吸嘴目标  X {x:.1f}   Y {y:.1f}   Z {z:.1f} mm"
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
        with self.wire_lock:
            port = self.serial
            known = None
            if (not self.action_lock.locked() and not self.motion_pending()
                    and getattr(self, "_nozzle_in_flight", None) is None
                    and getattr(self, "_vacuum_output", None) is None):
                known = self.current_calibration_position()
            try:
                path = getattr(self, "_chess_path", None)
                self._chess_path = None
                if path and path["timer"] is not None:
                    path["timer"].cancel()
                result = old_stop(self)
                if known and self.serial is port and self.connecting and self.link_ready and port.isOpen():
                    self.last_cartesian_point, pulses = known
                    self.last_engine_list = list(pulses)
                return result
            finally:
                stop_outputs(self)

    def disconnect(self):
        self._pulse_xyz_anchor = None
        self._pulse_xyz_key = None
        self._pulse_xyz_estimate = None
        if not self.action_lock.locked() and not self.motion_pending() and not self.stop_pending.is_set():
            stop_outputs(self)
        return old_disconnect(self)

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
    cls.send_pose, cls.update_link_label = send_pose, update_link_label
    install_checked_plan(namespace, cls, old_plan)
