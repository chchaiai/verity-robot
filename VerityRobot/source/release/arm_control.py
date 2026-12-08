"""Serialize robot work and retain diagnostic position history across stops."""
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import RLock, get_ident

from robot.calibration_points import atomic_text
from robot.operation_log import Task, context, event as audit, scope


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
        self.current = self.waypoint_start = None
        self.pulses = [None] * 3
        self.command = self.pending = None
        self.settled = 0
        self.fault = None
        self.stop_port = None
        self.confidence = "unknown"
        self.source = "no_current_reference"
        try:
            self.safe = json.loads(self.file.read_text(encoding="utf8")).get("confirmed")
            if isinstance(self.safe, dict):
                self.safe.setdefault("source", "historical_operator_confirmation")
                self.safe.setdefault("pulse_source", "model")
        except (OSError, ValueError, AttributeError):
            pass

    def event(self, state, event, reason=None, save=False):
        before, self.state = self.state, state
        data = dict(time=datetime.now(timezone.utc).isoformat(), task=self.task, action=self.action,
                    before=before, after=state, event=event, reason=reason, pulses=self.pulses,
                    start=self.start, waypoint_start=self.waypoint_start, target=self.target,
                    current=self.current, command=self.command, progress=self.progress,
                    completed_waypoints=self.settled, confidence=self.confidence,
                    position_source=self.source, confirmed=self.safe)
        arm=self.arm
        audit("controller_transition",**{k:v for k,v in data.items() if k not in ("event","time")},
              transition=event,task_id=self.task,owner=self.owner,
              status={'sending':'REQUESTED','sent':'WRITTEN','waypoint_elapsed':'ESTIMATED',
                      'flow_ended':'FLOW_ENDED','failed':'FAILED'}.get(event,state),
              level='ERROR' if state=='ERROR' else 'INFO',
              action_locked=arm.action_lock.locked(),cancel_event=arm.cancel_motion.is_set(),
              stop_requested=arm.stop_pending.is_set(),queue_pending=arm.motion_pending(),
              connected=arm.connecting,link_ready=arm.link_ready,
              vacuum_state=getattr(arm,"vacuum_state","VACUUM_OFF"),
              vacuum_output_pending=getattr(arm,"_vacuum_output",None) is not None,
              vacuum_physical_feedback="unavailable")
        line = json.dumps(data, ensure_ascii=False, default=str, allow_nan=False)
        self.log.info("arm_control %s", line)
        if save:
            try:
                atomic_text(self.file, line + "\n")
            except OSError:
                self.log.exception("Unable to store arm position history")

    def sending(self, data, target, axes):
        self.command = data.decode("ascii")
        self.target = target
        self.waypoint_start = self.current
        if axes:
            self.pending = (self.generation, target)
            self.current = None
            self.confidence = "moving"
            self.source = "command_pending"
        self.event(self.state, "sending")

    def sent(self, axes):
        for axis, pulse in axes:
            self.pulses[axis] = pulse
        self.progress += 1
        self.event(self.state, "sent")

    def settled_position(self, point, generation):
        if self.pending != (generation, point) or generation != self.generation:
            return
        self.pending = None
        self.current = point
        self.settled += 1
        self.confidence = "estimated"
        self.source = "cartesian_command_elapsed" if point is not None else "joint_command_elapsed"
        self.event(self.state, "waypoint_elapsed")

    def confirm_reference(self, point, pulses, pulse_source):
        self.fault = self.stop_port = None
        self.pending = None
        self.current = tuple(point)
        self.pulses = list(pulses)
        self.confidence = "operator"
        self.source = "operator_measured"
        self.safe = dict(point=self.current, reference_pulses=self.pulses.copy(), source=self.source,
                         pulse_source=pulse_source, time=datetime.now(timezone.utc).isoformat())

    def run(self, state, label, work, *, task_id=None):
        current_id, parent, kind = context.get()
        if self.owner == get_ident():
            return work()
        if current_id or task_id:
            with scope(current_id or task_id, parent, kind):
                return self._run(state, label, work, current_id or task_id)
        kind = {"CALIBRATING":"九点校准","LOCATING":"棋盘定位",
                "PARKING":"机械臂归位","RECOVERING":"故障恢复"}.get(state,"手动控制")
        task = Task(kind, operation=label)
        with task.activate():
            task.state("RUNNING")
            try:
                result = self._run(state, label, work, task.id)
            except Exception as error:
                task.state("FAILED", error=str(error))
                raise
            task.state("SUCCEEDED", result="控制流程结束", position_confidence=self.confidence)
            return result

    def _run(self, state, label, work, task_id):
        if self.owner == get_ident():
            return work()
        with self.arm.wire_lock:
            if self.owner is not None:
                raise RuntimeError("机械臂已有活动任务。")
            self.arm.require_motion()
            self.lease.claim()
            self.arm.require_motion()
            self.task = task_id
            self.action = label
            self.owner = get_ident()
            self.start = self.arm.last_cartesian_point
            self.current = self.start
            self.waypoint_start = self.target = self.command = None
            self.progress = self.settled = 0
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
                self.arm.require_motion()
                if generation != self.generation:
                    raise RuntimeError("动作期间机械臂位置参考已失效。")
                self.event("IDLE", "flow_ended", save=True)
            return result
        finally:
            with self.arm.wire_lock:
                completed_task=self.task
                self.owner = self.task = self.action = None
                audit("task_released",task_id=completed_task,operation=label,state=self.state,
                      owner=self.owner,queue_pending=self.arm.motion_pending(),
                      action_locked=self.arm.action_lock.locked(),cancel_event=self.arm.cancel_motion.is_set(),
                      stop_requested=self.arm.stop_pending.is_set())

    def stop(self, source="stop_requested"):
        self.generation += 1
        self.current = self.pending = None
        self.confidence = "unknown"
        self.source = source
        self.event("RECOVERING", source, save=True)

    def closed(self):
        self.stop("disconnected")
        self.pulses = [None] * 3
        self.lease.close()

