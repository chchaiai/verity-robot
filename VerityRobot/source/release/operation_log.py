"""Operation events shared by the GUI, controller and vision workers."""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
from functools import wraps
import json
import logging
import os
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock, Thread
from uuid import UUID, uuid4

SESSION = uuid4().hex
context = ContextVar("operation_task", default=(None, None, None))
interaction = ContextVar("operation_interaction", default=None)
PROTOCOL = "@audit="
STARTUP = False


def directory():
    return Path(os.environ["LOCALAPPDATA"]) / "VerityRobot" / "logs" / "operations"


class Writer:
    def __init__(self):
        self.queue = Queue(maxsize=16384)
        self.thread = None
        self.start_lock = Lock()
        self.failure = None
        self.lost = 0

    def report(self, error):
        self.lost += 1
        message = f"操作日志写入失败（累计 {self.lost} 项）：{error}"
        if self.failure is None:
            try:
                logging.getLogger("Robot").error("%s", message)
            except Exception:
                pass
        self.failure = message

    def append(self, row):
        if self.thread is None:
            with self.start_lock:
                if self.thread is None:
                    thread = Thread(target=self.run, name="operation-writer", daemon=True)
                    thread.start()
                    self.thread = thread
        try:
            self.queue.put_nowait(row)
        except Full:
            self.lost += 1
            self.failure = f"操作日志写入队列已满（累计 {self.lost} 项）"

    def run(self):
        cleaned = None
        while True:
            first = self.queue.get()
            if first is None:
                self.queue.task_done()
                return
            rows = [first]
            stopping = False
            for _ in range(255):
                try:
                    row = self.queue.get_nowait()
                except Empty:
                    break
                if row is None:
                    self.queue.task_done()
                    stopping = True
                    break
                rows.append(row)
            folder = None
            try:
                folder = directory()
                folder.mkdir(parents=True, exist_ok=True)
                today = datetime.now().date()
                if today != cleaned:
                    expiry = (today - timedelta(days=30)).isoformat()
                    for path in folder.glob("????-??-??-*.jsonl"):
                        if path.name[:10] < expiry:
                            try:
                                path.unlink(missing_ok=True)
                            except OSError as error:
                                self.report(error)
                    cleaned = today
                groups = {}
                for entry in rows:
                    groups.setdefault(entry["timestamp"][:10], []).append(entry)
                for day, entries in groups.items():
                    with (folder / f"{day}-{os.getpid()}-{SESSION}.jsonl").open("a", encoding="utf8") as out:
                        out.writelines(json.dumps(entry, ensure_ascii=False, default=str) + "\n" for entry in entries)
            except Exception as error:
                self.report(error)
                if folder is not None:
                    try:
                        with (folder.parent / f"operation-write-errors-{os.getpid()}.txt").open("a", encoding="utf8") as out:
                            out.write(f"{datetime.now().isoformat()} {error} ({len(rows)} events)\n")
                    except OSError:
                        pass
            finally:
                for _ in rows:
                    self.queue.task_done()
            if stopping:
                return

    def stop(self):
        if self.thread is not None:
            try:
                self.queue.put(None, timeout=0.25)
                self.thread.join(timeout=2)
            except Full:
                self.report("退出前写入队列未能排空")


writer = Writer()
atexit.register(writer.stop)

LABELS = {
    "controller_transition": "控制器状态", "task_released": "控制器本段结束",
    "ui_invoke": "界面操作", "app_opened": "打开软件", "task_created": "创建任务",
    "task_state": "任务状态", "hid_report": "USB HID 发送", "pump_command": "泵阀指令",
    "landing_measurement": "落点测量", "pose_resolved": "坐标与关节逆解",
    "chess_stage": "搬运阶段", "vision_result": "视觉识别",
    "control_request": "发送控制服务请求", "control_reply": "控制流程回执",
    "pose_started": "开始运动", "pose_rejected": "位置不可达", "servo_command": "舵机指令",
    "usb_link_failure": "USB 通信异常", "usb_connection": "连接 USB 控制板",
    "usb_disconnected": "断开 USB 控制板", "motion_stop": "停止机械臂",
    "pump_grip": "启用吸盘", "pump_release": "释放吸盘", "pump_reset_written": "泵阀复位指令已发送",
    "vision_review_started": "开始视觉复核", "vision_review_failed": "视觉复核未通过",
    "board_coordinates": "棋盘坐标计算", "board_registered": "棋盘定位完成",
    "calibration_point_arrived": "校准点运动结束", "calibration_confirm_requested": "确认校准点",
    "calibration_pulse_adjustment": "调整舵机脉宽", "calibration_point_accepted": "已记录校准点",
    "vision_camera_requested": "请求连接相机", "vision_camera_connection": "相机连接结果",
    "ui_board_square": "选择棋格", "game_move_committed": "棋步已记入棋局",
}


def classification(kind, fields):
    transition = fields.get("transition")
    if kind.startswith(("ui_", "operator_")) or kind == "app_opened":
        return "USER"
    if kind.startswith(("hid_", "usb_", "control_")) or "usb_reply" in kind:
        return "COMMUNICATION"
    if kind.startswith(("pump_", "vacuum_")):
        return "SUCTION"
    if kind.startswith(("vision_", "landing_", "board_")) or "vision" in kind:
        return "VISION"
    if kind.startswith(("pose_", "chess_stage", "servo_")) or transition in ("sending", "sent", "waypoint_elapsed"):
        return "MOTION"
    return "SYSTEM"


def event(kind, **fields):
    """Capture a snapshot and enqueue. Logging failure cannot alter control flow."""
    try:
        task, parent, task_type = context.get()
        task = fields.pop("task_id", None) or task
        linked = interaction.get()
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        error = fields.get("error")
        status = fields.pop("status", None)
        level = fields.pop("level", None) or ("ERROR" if error or status == "FAILED" else "INFO")
        source = fields.pop("source", None) or classification(kind, fields)
        message = fields.pop("message", None) or LABELS.get(kind, kind)
        parent = fields.pop("parent_event_id", None) or parent or linked
        row = dict(timestamp=timestamp, session_id=SESSION, task_id=task,
                   event_id=uuid4().hex, parent_event_id=parent, level=level, source=source,
                   event_type=kind, message=message, status=status,
                   task_type=fields.pop("task_type", None) or task_type,
                   parent_task_id=fields.pop("parent_task_id", None), details=snapshot(fields))
        writer.append(row)
        return row["event_id"]
    except Exception as error:
        writer.report(error)
        return None


def snapshot(value):
    if isinstance(value, dict):
        return {str(key): snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [snapshot(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@contextmanager
def scope(task_id, parent=None, task_type=None):
    token = context.set((task_id, parent, task_type))
    try:
        yield
    finally:
        context.reset(token)


class Task:
    def __init__(self, task_type, *, task_id=None, parent_task_id=None, **details):
        self.id = task_id or uuid4().hex
        self.kind = task_type
        self.root = event("task_created", task_id=self.id, task_type=task_type,
                          parent_task_id=parent_task_id, status="CREATED", **details)

    def state(self, status, **details):
        level = {"FAILED": "ERROR", "SUCCEEDED": "SUCCESS", "CANCELLED": "WARNING"}.get(status, "INFO")
        return event("task_state", task_id=self.id, task_type=self.kind, parent_event_id=self.root,
                     status=status, level=level, **details)

    def activate(self):
        return scope(self.id, self.root, self.kind)


def tracked(task_type, parameters=None):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            if context.get()[2] == task_type:
                return fn(*args, **kwargs)
            details = parameters(*args, **kwargs) if parameters else {}
            task = Task(task_type, parent_task_id=context.get()[0], **details)
            with task.activate():
                task.state("RUNNING")
                try:
                    result = fn(*args, **kwargs)
                except Exception as error:
                    task.state("FAILED", error=str(error))
                    raise
                task.state("SUCCEEDED")
                return result
        return run
    return decorate


def wire_command(message):
    task, parent, kind = context.get()
    if task is None or not message.startswith("chess "):
        return message
    sent = event("control_request", source="COMMUNICATION", command=message)
    return f"{message} {PROTOCOL}{task}/{sent or parent or '-'}/{(kind or '').encode('utf8').hex()}"


def take_wire_context(message):
    header, space, command = message.partition(" ")
    if space and header.startswith(PROTOCOL):
        try:
            task, parent, encoded = header[len(PROTOCOL):].split("/")
            kind = bytes.fromhex(encoded).decode("utf8") if encoded else None
            return command, (UUID(task).hex, UUID(parent).hex if parent != "-" else None, kind)
        except ValueError:
            pass
    return message, (None, None, None)


def attach_hid_log():
    logger = logging.getLogger("Robot")
    if not getattr(logger, "_operation_hid", False):
        original_debug = logger.debug

        def debug(message, *args, **kwargs):
            # Capture HID's validated raw count even when file DEBUG is filtered out.
            if message == "HID OUT %s (%s/64 bytes)" and len(args) == 2:
                command, written = args
                ok = written == 64
                event("hid_report", level="DEBUG" if ok else "ERROR",
                      status="WRITTEN" if ok else "FAILED", command=command,
                      written_bytes=written, report_bytes=64, stop=command == "$DST!",
                      error=None if ok else f"{written}/64 字节")
            return original_debug(message, *args, **kwargs)
        logger.debug = debug
        logger._operation_hid = True


def attach(root):
    import tkinter as tk
    global STARTUP
    root = root._root()
    if getattr(root, "_operation_audit", False):
        return
    root._operation_audit = True
    if not STARTUP:
        STARTUP = True
        event("app_opened")
    attach_hid_log()

    def mapped(e):
        widget = e.widget
        if not hasattr(widget, "keys") or getattr(widget, "_audit_invoke", False):
            return
        try:
            if widget.winfo_class() not in ("TButton", "Button", "TCheckbutton", "Checkbutton",
                                           "Radiobutton", "TRadiobutton", "Menu"):
                return
            if any(getattr(widget.nametowidget(".".join(str(widget).split(".")[:i]) or "."), "_audit_panel", False)
                   for i in range(1, len(str(widget).split(".")) + 1)):
                return
            tokens = []
            def enter(command, mode):
                words = widget.tk.splitlist(command)
                token = None
                if len(words) > 1 and words[1] == "invoke":
                    try:
                        label = (widget.entrycget(words[2], "label") if widget.winfo_class() == "Menu"
                                 else str(widget.cget("text")))
                        identifier = event("ui_invoke", message=f"发起操作 · {label}", feature=label,
                                           window=widget.winfo_toplevel().title(), status="REQUESTED")
                        token = interaction.set(identifier)
                    except (tk.TclError, IndexError):
                        pass
                tokens.append(token)

            def leave(command, code, result, mode):
                token = tokens.pop() if tokens else None
                if token is not None:
                    interaction.reset(token)

            widget.tk.call("trace", "add", "execution", str(widget), "enter", widget.register(enter))
            widget.tk.call("trace", "add", "execution", str(widget), "leave", widget.register(leave))
            widget._audit_invoke = True
        except (tk.TclError, KeyError):
            pass

    root.bind_all("<Map>", mapped, add="+")


def show_in_controller(root):
    if not getattr(root, "_operation_panel", None):
        from robot.operation_panel import Panel
        root._operation_panel = Panel(root)
    root._operation_panel.show()
