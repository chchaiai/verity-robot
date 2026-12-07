"""Capture dataset photos from the camera without creating a video file."""

from datetime import datetime
import errno
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk
from uuid import uuid4

import cv2
from PIL import Image, ImageTk

from .camera_input import CameraStream, camera_choices


def save_frame(path, frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("这张画面无法转换成 JPEG。")
    partial = path.with_suffix(".tmp")
    output = partial.open("xb")
    try:
        with output:
            output.write(encoded.tobytes())
        partial.rename(path)
    finally:
        partial.unlink(missing_ok=True)


def capture_error(error):
    if isinstance(error, PermissionError):
        return "没有权限写入所选目录，请换一个保存目录。"
    if isinstance(error, OSError) and (error.errno == errno.ENOSPC or getattr(error, "winerror", None) == 112):
        return "磁盘空间不足，请清理空间或选择其他磁盘。"
    return str(error) or "采集失败。"


def capture_frames(camera, directory, interval, stop, updates, preview):
    stream = CameraStream(camera, stop.is_set)
    count = 0
    failure = ""
    prefix = datetime.now().strftime("frame_%Y%m%d_%H%M%S_") + uuid4().hex[:8]
    try:
        _, frame = stream.open()
        if not stop.is_set():
            updates.put(("started", None))
        next_save = 0.0
        next_preview = 0.0
        while not stop.is_set():
            now = monotonic()
            if now >= next_preview:
                try:
                    preview.put_nowait(frame)
                except Full:
                    pass
                next_preview = now + 0.08
            if now >= next_save:
                save_frame(directory / f"{prefix}_{count + 1:06d}.jpg", frame)
                count += 1
                updates.put(("saved", count))
                next_save = now + interval
            if not stop.is_set():
                frame = stream.read()
    except Exception as error:
        if not stop.is_set() or isinstance(error, OSError):
            failure = capture_error(error)
    finally:
        try:
            stream.release()
        except RuntimeError as error:
            if not failure:
                failure = str(error)
        updates.put(("finished", (count, failure)))


class DatasetCaptureWindow:
    def __init__(self, owner):
        self.window = tk.Toplevel(owner)
        self.window.title("数据集采集")
        self.window.minsize(600, 500)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Destroy>", self.on_destroy)

        self.cameras = {}
        self.refreshing = False
        self.running = False
        self.closing = False
        self.stop = Event()
        self.updates = Queue()
        self.preview = Queue(maxsize=1)
        self.photo = None
        self.poll_job = None

        self.camera = tk.StringVar(self.window)
        self.directory = tk.StringVar(self.window)
        self.interval = tk.StringVar(self.window, "1.0")
        self.status = tk.StringVar(self.window, "正在查找相机…")
        self.count = tk.StringVar(self.window, "已保存 0 张")

        body = ttk.Frame(self.window, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)

        options = ttk.Frame(body)
        options.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text="相机").grid(row=0, column=0, sticky="w")
        self.camera_box = ttk.Combobox(options, textvariable=self.camera, state="disabled")
        self.camera_box.grid(row=0, column=1, sticky="ew", padx=10, pady=3)
        self.refresh_button = ttk.Button(options, text="刷新相机", command=self.refresh)
        self.refresh_button.grid(row=0, column=2, sticky="ew")
        ttk.Label(options, text="保存目录").grid(row=1, column=0, sticky="w")
        self.folder_entry = ttk.Entry(options, textvariable=self.directory)
        self.folder_entry.grid(row=1, column=1, sticky="ew", padx=10, pady=3)
        self.browse_button = ttk.Button(options, text="选择目录…", command=self.choose_folder)
        self.browse_button.grid(row=1, column=2, sticky="ew")
        ttk.Label(options, text="取帧间隔（秒）").grid(row=2, column=0, sticky="w")
        self.interval_box = ttk.Spinbox(
            options, from_=0.1, to=60.0, increment=0.1, textvariable=self.interval, width=8
        )
        self.interval_box.grid(row=2, column=1, sticky="w", padx=10, pady=3)

        self.canvas = tk.Canvas(body, width=640, height=400, bg="#182330", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.picture_id = self.canvas.create_image(320, 200)
        self.placeholder_id = self.canvas.create_text(
            320, 200, text="开始采集后显示相机画面", fill="#FFFFFF"
        )
        self.canvas.bind("<Configure>", self.center_preview)
        footer = ttk.Frame(body)
        footer.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        self.start_button = ttk.Button(footer, text="开始采集", command=self.start_capture, state="disabled")
        self.start_button.pack(side="left", ipadx=8, ipady=4)
        self.stop_button = ttk.Button(footer, text="停止采集", command=self.stop_capture, state="disabled")
        self.stop_button.pack(side="left", padx=(8, 0), ipadx=8, ipady=4)
        ttk.Label(footer, textvariable=self.count).pack(side="right")
        ttk.Label(body, textvariable=self.status, wraplength=558).grid(
            row=3, column=0, sticky="w", pady=(8, 0)
        )

        self.refresh()
        self.poll_updates()

    def choose_folder(self):
        current = self.directory.get().strip()
        directory = filedialog.askdirectory(
            parent=self.window, title="选择图片保存目录", initialdir=current or None, mustexist=True
        )
        if directory:
            self.directory.set(directory)

    def refresh(self):
        self.refreshing = True
        self.status.set("正在查找相机…")
        self.set_controls()

        def discover():
            try:
                self.updates.put(("devices", camera_choices()))
            except Exception as error:
                self.updates.put(("device_error", str(error)))

        Thread(target=discover, name="Dataset camera discovery", daemon=True).start()

    def show_devices(self, devices):
        self.refreshing = False
        self.cameras = devices
        self.camera_box.configure(values=tuple(devices))
        if self.camera.get() not in devices:
            default = "LRCP G480P" if "LRCP G480P" in devices else next(iter(devices), "") if len(devices) == 1 else ""
            self.camera.set(default)
        self.set_controls()

    def set_controls(self):
        self.camera_box.configure(state="disabled" if self.running or self.refreshing or not self.cameras else "readonly")
        self.refresh_button.configure(state="disabled" if self.running or self.refreshing else "normal")
        self.start_button.configure(state="disabled" if self.running or self.refreshing or not self.cameras else "normal")
        for widget in (self.folder_entry, self.browse_button, self.interval_box):
            widget.configure(state="disabled" if self.running else "normal")
        self.stop_button.configure(state="normal" if self.running and not self.stop.is_set() else "disabled")

    def start_capture(self):
        camera = self.cameras.get(self.camera.get())
        if self.running or self.refreshing:
            return
        if camera is None:
            self.status.set("请先选择相机。")
            self.camera_box.focus_set()
            return
        folder = self.directory.get().strip()
        try:
            directory = Path(folder).expanduser()
            if not folder or not directory.is_absolute() or not directory.is_dir():
                raise ValueError
        except (OSError, ValueError):
            self.status.set("请选择一个有效的保存目录。")
            self.browse_button.focus_set()
            return
        try:
            interval = float(self.interval.get())
            if not 0.1 <= interval <= 60.0:
                raise ValueError
        except ValueError:
            self.status.set("取帧间隔应为 0.1 到 60 秒。")
            self.interval_box.focus_set()
            return

        self.stop.clear()
        self.running = True
        self.count.set("已保存 0 张")
        self.status.set(f"正在打开 {camera.name}…")
        self.set_controls()
        Thread(target=capture_frames, args=(camera, directory, interval, self.stop, self.updates, self.preview),
               name="Dataset image capture").start()

    def stop_capture(self):
        self.stop.set()
        self.stop_button.configure(state="disabled")
        self.status.set("正在停止采集并释放相机…")

    def poll_updates(self):
        self.poll_job = None
        while True:
            try:
                kind, value = self.updates.get_nowait()
            except Empty:
                break
            if kind == "devices":
                self.show_devices(value)
                self.status.set("选择相机和保存目录，然后开始采集。" if value else "没有找到相机，请连接后刷新。")
            elif kind == "device_error":
                self.show_devices({})
                self.status.set(f"无法列出相机。{value}")
            elif kind == "started" and not self.stop.is_set():
                self.status.set("正在采集 JPEG 图片")
            elif kind == "saved":
                self.count.set(f"已保存 {value} 张")
            elif kind == "finished":
                count, failure = value
                self.running = False
                self.count.set(f"已保存 {count} 张")
                self.status.set(f"采集结束。{failure}" if failure else "已停止采集")
                self.set_controls()
                if self.closing:
                    self.window.destroy()
                    return

        try:
            frame = self.preview.get_nowait()
        except Empty:
            pass
        else:
            self.show_frame(frame)
        self.poll_job = self.window.after(70, self.poll_updates)

    def show_frame(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.canvas.winfo_width() / width, self.canvas.winfo_height() / height, 1.0)
        if scale < 1.0:
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                        master=self.window)
        self.canvas.itemconfigure(self.picture_id, image=self.photo)
        self.canvas.itemconfigure(self.placeholder_id, state="hidden")

    def center_preview(self, event):
        center = (event.width // 2, event.height // 2)
        self.canvas.coords(self.picture_id, *center)
        self.canvas.coords(self.placeholder_id, *center)

    def close(self):
        if self.running:
            self.closing = True
            self.stop_capture()
        else:
            self.window.destroy()

    def on_destroy(self, event):
        if event.widget == self.window:
            self.stop.set()
            if self.poll_job is not None:
                self.window.after_cancel(self.poll_job)
                self.poll_job = None


def open_dataset_capture(owner):
    existing = getattr(owner, "_dataset_capture", None)
    if existing is not None and existing.window.winfo_exists():
        existing.window.deiconify()
        existing.window.lift()
        return existing
    capture = DatasetCaptureWindow(owner)
    owner._dataset_capture = capture
    return capture

