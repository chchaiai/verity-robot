"""Archive completed nine-point calibrations and apply them to the controller."""

from datetime import datetime
import json
from pathlib import Path
import re
from time import time_ns
from tkinter import messagebox, ttk
from typing import NamedTuple
from uuid import uuid4

from robot.calibration_points import (POINT_FILE, PREVIOUS_FILE, PulseSurface,
                                      atomic_text, profile_document, read_profile)
from robot.pulse_limits import enforce_limits, load_limits


RECORD_ID = re.compile(r"[0-9]{19}-[0-9a-f]{32}")


class Record(NamedTuple):
    key: str
    targets: tuple

    def label(self):
        seconds, nanos = divmod(int(self.key.split("-", 1)[0]), 1_000_000_000)
        return f"{datetime.fromtimestamp(seconds):%Y-%m-%d %H:%M:%S}.{nanos // 1_000_000:03d}"


class CalibrationHistory:
    def __init__(self, directory, positions):
        self.directory = Path(directory)
        self.positions = positions
        self.archive = self.directory / "calibration_history"

    def read(self, path):
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        targets = tuple(tuple(pulses) for pulses in read_profile(document, path.parent, self.positions))
        return document, targets

    def write(self, path, document):
        atomic_text(path, json.dumps(document, indent=2) + "\n")

    def records(self):
        records = []
        for path in sorted(self.archive.glob("*.json"), reverse=True):
            if not RECORD_ID.fullmatch(path.stem):
                continue
            try:
                _, targets = self.read(path)
            except (OSError, ValueError):
                continue
            records.append(Record(path.stem, targets))
        return records

    def source_record(self, path, records):
        try:
            document, targets = self.read(path)
        except (FileNotFoundError, ValueError):
            return None
        key = document.get("history_id")
        return (next((record for record in records if record.key == key and record.targets == targets), None)
                or next((record for record in records if record.targets == targets), None))

    def snapshot(self, targets, recorded_ns):
        key = f"{recorded_ns:019d}-{uuid4().hex}"
        self.archive.mkdir(exist_ok=True)
        document = profile_document(self.positions, targets)
        self.write(self.archive / (key + ".json"), document)
        return Record(key, tuple(tuple(pulses) for pulses in targets))

    def import_existing(self, *sources):
        known = {record.targets for record in self.records()}
        for path in (self.directory / POINT_FILE, self.directory / PREVIOUS_FILE, *sources):
            try:
                _, targets = self.read(path)
                recorded_ns = path.stat().st_mtime_ns
            except (FileNotFoundError, ValueError):
                continue
            if targets not in known:
                self.snapshot(targets, recorded_ns)
                known.add(targets)

    def activate(self, record):
        active = self.directory / POINT_FILE
        try:
            previous, _ = self.read(active)
        except (FileNotFoundError, ValueError):
            previous = None
        if previous is not None:
            self.write(self.directory / PREVIOUS_FILE, previous)
        document = profile_document(self.positions, record.targets)
        document["history_id"] = record.key
        self.write(active, document)

    def save(self, targets):
        self.import_existing()
        self.activate(self.snapshot(targets, time_ns()))


def add_panel(window, store, apply_record):
    panel = ttk.LabelFrame(window, text="九点校准历史", padding=10)
    panel.grid(row=9, column=1, columnspan=2, padx=16, pady=(4, 12), sticky="ew")
    panel.columnconfigure(0, weight=1)
    status = ttk.Label(panel)
    status.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
    choice = ttk.Combobox(panel, width=24, state="readonly")
    choice.grid(row=1, column=0, sticky="ew", padx=(0, 8))
    records = []
    active = None

    def clicked():
        index = choice.current()
        if index < 0:
            return
        try:
            apply_record(records[index])
        except (OSError, ValueError) as error:
            messagebox.showerror("无法应用九点校准", str(error), parent=window)
        else:
            refresh()

    apply = ttk.Button(panel, text="设为全局校准", command=clicked)
    apply.grid(row=1, column=1, sticky="ew")

    def update_button(_event=None):
        index = choice.current()
        apply.configure(state="normal" if index >= 0 and records[index] != active else "disabled")

    def refresh():
        nonlocal records, active
        try:
            store.import_existing()
            records = store.records()
            active = store.source_record(store.directory / POINT_FILE, records)
        except OSError as error:
            records, active = [], None
            status.configure(text="无法读取校准记录")
            messagebox.showerror("九点校准历史", str(error), parent=window)
        else:
            status.configure(text=f"当前生效　{active.label()}" if active else "当前生效　未保存校准")
        choice.configure(values=[record.label() for record in records],
                         state="readonly" if records else "disabled")
        if records:
            choice.current(records.index(active) if active else 0)
        else:
            choice.set("暂无校准记录")
        update_button()

    choice.bind("<<ComboboxSelected>>", update_button)
    refresh()
    window.update_idletasks()
    window.minsize(window.winfo_reqwidth(), window.winfo_reqheight())
    return refresh


def install(namespace):
    cls = namespace["RobotSerialPortWindow"]
    store = CalibrationHistory(namespace["ROOT"], namespace["NINE_POINT"])
    old_window, old_save = cls.calcparam, cls.calcbuttoncmd
    old_arrived = cls.calibration_arrived
    from robot.operation_log import Task, event

    old_first, old_confirm, old_nudge = cls.do_first_point, cls.addparabuttoncmd, cls.nudge
    old_reset = cls.stop_calc

    def first(self):
        previous = getattr(self, "_audit_calibration", None)
        if previous:
            previous.state("CANCELLED", result="重新开始校准")
        task = self._audit_calibration = Task("九点校准", points=len(store.positions))
        task.state("RUNNING")
        with task.activate():
            result = old_first(self)
        if not self.action_lock.locked() and not self.point_ready:
            task.state("CANCELLED", result="校准未启动")
            self._audit_calibration = None
        return result

    def confirm(self):
        task = getattr(self, "_audit_calibration", None)
        if not task:
            return old_confirm(self)
        index = self.point_count
        with task.activate():
            event("calibration_confirm_requested", source="USER", status="REQUESTED", index=index + 1,
                  pulses=self.last_engine_list)
            result = old_confirm(self)
            if self.point_count != index:
                event("calibration_point_accepted", status="RECORDED", index=index + 1)
            return result

    def nudge(self, axis, change):
        task = getattr(self, "_audit_calibration", None)
        event("calibration_pulse_adjustment", source="USER", status="REQUESTED",
              task_id=task.id if task else None, axis=axis, change_us=change, index=self.point_count + 1)
        return old_nudge(self, axis, change)

    def stop(self):
        result = old_reset(self)
        task = getattr(self, "_audit_calibration", None)
        if task and not self.point_ready and not self.action_lock.locked():
            task.state("CANCELLED", result="结束校准")
            self._audit_calibration = None
        return result

    def arrived(self, *args, **kwargs):
        was_ready = self.point_ready
        result = old_arrived(self, *args, **kwargs)
        task = getattr(self, "_audit_calibration", None)
        if task and self.point_ready:
            with task.activate():
                event("calibration_point_arrived", source="MOTION", status="ESTIMATED",
                      index=self.point_count + 1, point=store.positions[self.point_count],
                      pulses=self.last_engine_list)
        if not was_ready and self.point_ready and self.point_count == 0:
            atomic_text(store.directory / "calibration_session.txt", str(time_ns()))
        return result

    def apply_record(self, record):
        if self.point_ready:
            raise ValueError("请先完成或停止本轮校准，再选择历史记录。")
        if (self.service is not None or self.motion_pending() or self.stop_pending.is_set()
                or not self.action_lock.acquire(blocking=False)):
            raise ValueError("请等机械臂停稳并退出下棋与抓取，再应用校准。")
        try:
            with self.wire_lock:
                limits = load_limits(store.directory)
                for pulses in record.targets:
                    enforce_limits(limits, enumerate(pulses))
                nominal = [self.calibration_nominal(point)[1] for point in store.positions]
                surface = PulseSurface(store.positions, record.targets, nominal)
                store.activate(record)
                self.surface = surface
                self.last_cartesian_point = self._pulse_xyz_anchor = None
                self._pulse_xyz_key = self._pulse_xyz_estimate = None
        finally:
            self.action_lock.release()
        self.show_status(f"已应用九点校准 {record.label()}。")

    def open_window(self):
        previous = getattr(self, "paramwindow", None)
        old_window(self)
        window = getattr(self, "paramwindow", None)
        if window is not None and window is not previous and window.winfo_exists():
            window.refresh_history = add_panel(window, store, lambda record: apply_record(self, record))

    def refresh_history(self):
        window = getattr(self, "paramwindow", None)
        refresh = getattr(window, "refresh_history", None)
        if refresh is not None and window.winfo_exists():
            refresh()

    def save(self):
        task = getattr(self, "_audit_calibration", None)
        try:
            old_save(self)
        except Exception as error:
            if task:
                task.state("FAILED", error=str(error))
            raise
        if task:
            task.state("SUCCEEDED", result="已保存九点校准")
            self._audit_calibration = None
        refresh_history(self)

    def restore(self):
        try:
            store.import_existing()
            record = store.source_record(store.directory / PREVIOUS_FILE, store.records())
            if record is None:
                raise ValueError("暂无上一次使用的九点校准。")
            if messagebox.askyesno("恢复上次校准", f"应用 {record.label()} 的校准？", parent=self.paramwindow):
                apply_record(self, record)
                refresh_history(self)
        except (OSError, ValueError) as error:
            messagebox.showerror("恢复上次校准", str(error), parent=self.paramwindow)

    def archive_targets(_directory, _positions, targets):
        store.save(targets)

    namespace["save_targets"] = archive_targets
    cls.calcparam, cls.calcbuttoncmd, cls.restore_calibration = open_window, save, restore
    cls.calibration_arrived = arrived
    cls.do_first_point, cls.addparabuttoncmd, cls.nudge, cls.stop_calc = first, confirm, nudge, stop
