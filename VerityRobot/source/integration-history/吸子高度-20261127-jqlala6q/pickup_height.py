"""Pickup contact height for a Xiangqi game, relative to the calibrated piece top."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from robot.chess_board import load_piece_top_z, validate_piece_top_z, MIN_PIECE_TOP_Z
from robot.calibration_points import atomic_text

STEP = 0.5
LIMIT = 5.0

def validate_offset(value):
    if type(value) not in (int, float) or not -LIMIT <= value <= LIMIT or value % STEP != 0:
        raise ValueError("吸子高度偏移须为 −5 至 +5 mm，以 0.5 mm 为一步。")
    return float(value)

class PickupHeight:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.file = self.directory / "xiangqi_pickup_offset.json"

    def calibrated(self):
        return load_piece_top_z(self.directory)

    def read(self):
        try:
            document = json.loads(self.file.read_text(encoding="utf-8-sig"))
            if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != 1:
                raise ValueError("设置格式无效")
            return validate_offset(document.get("offset_mm"))
        except FileNotFoundError:
            return 0.0
        except (ValueError, OSError) as error:
            raise ValueError("无法读取吸子高度，请在「吸子高度」中重新保存。") from error

    def save(self, offset):
        offset = validate_offset(offset)
        validate_piece_top_z(self.calibrated() + offset)
        atomic_text(self.file, json.dumps({"version":1, "offset_mm":offset}) + "\n")

class HeightControl:
    def __init__(self, parent, settings):
        self.settings = settings
        self.dialog = None
        self.button = ttk.Button(parent, command=self.open)
        self.update_label()

    def update_label(self):
        try:
            z = self.settings.calibrated() + self.settings.read()
            validate_piece_top_z(z)
            text = f"吸子高度　{z:.1f} mm"
        except (ValueError, RuntimeError, OSError):
            text = "吸子高度　请检查"
        self.button.configure(text=text)

    def open(self):
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.lift()
            return
        top = self.dialog = tk.Toplevel(self.button)
        top.title("调整吸子高度")
        top.transient(self.button.winfo_toplevel())
        top.resizable(False, False)
        body = ttk.Frame(top, padding=15)
        body.grid(sticky="nsew")
        self.base_label = ttk.Label(body)
        self.base_label.grid(row=0, column=0, columnspan=3, sticky="w")
        self.lower = ttk.Button(body, text="降低 0.5 mm", command=lambda:self.adjust(-STEP))
        self.lower.grid(row=1, column=0, pady=10)
        self.display = ttk.Label(body, anchor="center", width=12, font=("Microsoft YaHei UI",14,"bold"))
        self.display.grid(row=1, column=1)
        self.raise_height = ttk.Button(body, text="升高 0.5 mm", command=lambda:self.adjust(STEP))
        self.raise_height.grid(row=1, column=2)
        self.status = ttk.Label(body, justify="left", wraplength=330)
        self.status.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0,10))
        self.reset = ttk.Button(body, text="恢复标定高度", command=lambda:self.set_offset(0.0))
        self.reset.grid(row=3, column=0)
        ttk.Button(body, text="取消", command=self.close).grid(row=3, column=1)
        self.apply = ttk.Button(body, text="保存", command=self.save)
        self.apply.grid(row=3, column=2)
        top.bind("<Escape>", lambda event:self.close())
        top.protocol("WM_DELETE_WINDOW",self.close)
        try:
            self.base = self.settings.calibrated()
        except (ValueError, RuntimeError, OSError) as error:
            self.status.configure(text=str(error))
            for button in (self.apply,self.lower,self.raise_height,self.reset):
                button.state(["disabled"])
            return
        self.base_label.configure(text=f"标定棋面高度　{self.base:.1f} mm")
        try:
            self.set_offset(self.settings.read())
        except ValueError as error:
            self.set_offset(0.0)
            self.status.configure(text=str(error))
        self.apply.focus_set()

    def adjust(self, delta):
        self.set_offset(self.offset + delta)

    def set_offset(self, value):
        self.offset = validate_offset(value)
        z = self.base + self.offset
        self.display.configure(text=f"{z:.1f} mm")
        self.lower.configure(state="normal" if self.offset > -LIMIT and z - STEP >= MIN_PIECE_TOP_Z else "disabled")
        self.raise_height.configure(state="normal" if self.offset < LIMIT else "disabled")
        self.apply.configure(state="normal" if z >= MIN_PIECE_TOP_Z else "disabled")
        self.status.configure(text=f"相对标定 {self.offset:+.1f} mm。保存后用于下一次搬运的取子动作。")

    def save(self):
        try:
            current = self.settings.calibrated()
            if current != self.base:
                self.base = current
                self.base_label.configure(text=f"标定棋面高度　{current:.1f} mm")
                self.set_offset(self.offset)
                self.status.configure(text="标定高度已更新，请核对新的吸子高度后保存。")
                return
            self.settings.save(self.offset)
        except (ValueError, RuntimeError, OSError) as error:
            self.status.configure(text="保存失败。" + str(error))
            return
        self.update_label()
        self.close()

    def close(self):
        if self.dialog is not None:
            self.dialog.destroy()
            self.dialog = None

