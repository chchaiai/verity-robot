"""Serialize robot work and retain diagnostic position history across stops."""
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import RLock, get_ident
from uuid import uuid4

from robot.calibration_points import atomic_text


class OperatorConfirmationNeeded(ValueError):
    pass


class ServiceLease:
    """One open control device across all Verity Robot windows in this login."""
    def __init__(self):
        self.handle = None
        self.lock = RLock()
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.api.CreateMutexW.restype = wintypes.HANDLE
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]

    def claim(self):
        with self.lock:
            if self.handle:
                return
            ctypes.set_last_error(0)
            handle = self.api.CreateMutexW(None, False, r"Local\VerityRobot.ArmControl")
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            if ctypes.get_last_error() == 183:
                self.api.CloseHandle(handle)
                raise RuntimeError("已有控制窗口连接机械臂。请使用原控制窗口。")
            self.handle = handle

    def close(self):
        with self.lock:
            if self.handle:
                self.api.CloseHandle(self.handle)
                self.handle = None


class Control:
    def __init__(self, arm, root, log):
        self.arm = arm
        self.log = log
        self.file = Path(root) / "arm_position_history.json"
        self.lease = ServiceLease()
        self.state = "IDLE"
        self.owner = self.task = self.action = None
        self.generation = self.progress = 0
        self.start = self.target = self.safe = None
        self.pulses = [None] * 3
        self.confidence = "unknown"
        try:
            self.safe = json.loads(self.file.read_text(encoding="utf8")).get("confirmed")
        except (OSError, ValueError, AttributeError):
            pass

    def event(self, state, event, reason=None, save=False):
        before, self.state = self.state, state
        data = dict(time=datetime.now(timezone.utc).isoformat(), task=self.task, action=self.action,
                    before=before, after=state, event=event, reason=reason, pulses=self.pulses,
                    start=self.start, target=self.target, progress=self.progress,
                    confidence=self.confidence, confirmed=self.safe)
        if event != "sent":
            from robot.operation_log import event as audit
            arm=self.arm
            audit("controller_transition",**{k:v for k,v in data.items() if k not in ("event","time")},
                  transition=event,task_id=self.task,owner=self.owner,
                  action_locked=arm.action_lock.locked(),cancel_event=arm.cancel_motion.is_set(),
                  stop_requested=arm.stop_pending.is_set(),queue_pending=arm.motion_pending(),
                  connected=arm.connecting,link_ready=arm.link_ready,
                  vacuum_output_pending=getattr(arm,"_vacuum_output",None) is not None,
                  vacuum_physical_feedback="unavailable")
        line = json.dumps(data, ensure_ascii=False, default=str, allow_nan=False)
        self.log.info("arm_control %s", line)
        if save:
            atomic_text(self.file, line + "\n")

    def run(self, state, label, work, *, task_id=None):
        if self.owner == get_ident():
            return work()
        with self.arm.wire_lock:
            if self.owner is not None:
                raise RuntimeError("机械臂已有活动任务。")
            self.arm.require_motion()
            self.lease.claim()
            self.arm.require_motion()
            self.task = task_id or uuid4().hex
            self.action = label
            self.owner = get_ident()
            self.start = self.arm.last_cartesian_point
            self.target = None
            self.progress = 0
            generation = self.generation
            previous_state=self.state
            self.event(state, "started")
        try:
            result = work()
        except OperatorConfirmationNeeded:
            with self.arm.wire_lock:
                if generation==self.generation:
                    self.event(previous_state,"confirmation_needed")
            raise
        except Exception as error:
            with self.arm.wire_lock:
                if generation == self.generation:
                    self.event("ERROR", "failed", str(error))
                    if self.progress:
                        self.arm.pause()
            raise
        else:
            with self.arm.wire_lock:
                if generation == self.generation and not self.arm.cancel_motion.is_set():
                    self.event("IDLE", "expected_end")
            return result
        finally:
            with self.arm.wire_lock:
                completed_task=self.task
                self.owner = self.task = self.action = None
                from robot.operation_log import event as audit
                audit("task_released",task_id=completed_task,operation=label,state=self.state,
                      owner=self.owner,queue_pending=self.arm.motion_pending(),
                      action_locked=self.arm.action_lock.locked(),cancel_event=self.arm.cancel_motion.is_set(),
                      stop_requested=self.arm.stop_pending.is_set())

    def stop(self):
        self.generation += 1
        self.confidence = "unknown"
        self.event("RECOVERING", "stop_requested")

    def closed(self):
        self.stop()
        self.pulses = [None] * 3
        self.lease.close()

