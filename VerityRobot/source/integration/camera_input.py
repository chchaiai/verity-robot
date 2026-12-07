"""Camera discovery and video validation for the original recognition window."""

from queue import Empty, Queue
from threading import Event, Thread
import time
from typing import NamedTuple

import cv2
import numpy as np

if __package__:
    from .camera_devices import CAP_DSHOW, CAP_MSMF, camera_apartment, list_native_cameras
else:
    from camera_devices import CAP_DSHOW, CAP_MSMF, camera_apartment, list_native_cameras


class Route(NamedTuple):
    index: int
    backend: int


class Camera(NamedTuple):
    key: tuple
    name: str
    virtual: bool
    routes: tuple


def camera_choices():
    devices = {}
    failures = []
    for backend in (CAP_DSHOW, CAP_MSMF):
        try:
            entries = list_native_cameras(backend)
        except RuntimeError as error:
            failures.append(str(error))
            continue
        for index, name, path in entries:
            identity = path.lower().removeprefix("@device:pnp:")
            if identity.startswith("\\\\?\\usb#"):
                identity = identity.split("#{", 1)[0]
            key = ("device", identity) if identity else ("index", backend, index, name)
            virtual = path.lower().startswith("@device:sw:") or "virtual camera" in name.lower()
            if key not in devices:
                devices[key] = Camera(key, name, virtual, ())
            camera = devices[key]
            if not any(route.backend == backend for route in camera.routes):
                devices[key] = camera._replace(routes=(*camera.routes, Route(index, backend)))
    if not devices and len(failures) == 2:
        raise RuntimeError("；".join(failures))

    choices = {}
    for camera in sorted(devices.values(), key=lambda item: item.virtual):
        label = f"{camera.name}（虚拟）" if camera.virtual else camera.name
        if label in choices:
            route = camera.routes[0]
            label += f"（{backend_name(route.backend)} {route.index}）"
        choices[label] = camera
    return choices


def backend_name(backend):
    return "DirectShow" if backend == CAP_DSHOW else "Media Foundation"


def valid_color_frame(frame):
    return (frame is not None and frame.dtype == np.uint8 and frame.ndim == 3
            and frame.shape[2] == 3 and min(frame.shape[:2]) >= 32)


def shows_snow(frame):
    """Find wide bands of high chroma and pixel-scale variation in both axes."""
    stride = max(1, max(frame.shape[:2]) // 640)
    small = frame[::stride, ::stride]
    blue, green, red = cv2.split(small)
    chroma = cv2.subtract(cv2.max(cv2.max(blue, green), red), cv2.min(cv2.min(blue, green), red))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    affected_bands = 0
    for luminance, spread in zip(np.array_split(gray, 4), np.array_split(chroma, 4)):
        if np.mean(spread > 45) < 0.55:
            continue
        across = cv2.absdiff(luminance[:, 1:], luminance[:, :-1])
        down = cv2.absdiff(luminance[1:], luminance[:-1])
        if np.mean(across > 22) >= 0.32 and np.mean(down > 22) >= 0.25:
            affected_bands += 1
    return affected_bands >= 2


def profiles(camera, route):
    if not camera.virtual and route.backend == CAP_DSHOW:
        return (None, "MJPG", None)
    return (None,)


def read_clear_frame(capture, cancelled, timeout, required=1):
    deadline = time.monotonic() + timeout
    consecutive = 0
    corrupt = False
    while not cancelled() and time.monotonic() < deadline:
        ok, frame = capture.read()
        if ok and valid_color_frame(frame):
            if not shows_snow(frame):
                consecutive += 1
                if consecutive >= required:
                    return frame, corrupt
                continue
            corrupt = True
        consecutive = 0
        time.sleep(0.05)
    return None, corrupt


def start_camera(selected, cancelled):
    """Resolve the selected device and wait for usable frames on its owner thread."""
    current = next((camera for camera in camera_choices().values() if camera.key == selected.key), None)
    if current is None and not cancelled():
        time.sleep(0.4)
        current = next((camera for camera in camera_choices().values() if camera.key == selected.key), None)
    if current is None:
        raise RuntimeError(f"找不到 {selected.name}，请刷新相机列表。")
    corrupt = False
    opened = False
    for route in current.routes:
        for attempt, pixel_format in enumerate(profiles(current, route)):
            if attempt and not cancelled():
                # Give the USB driver time to finish releasing the previous capture.
                time.sleep(0.4)
            if cancelled():
                raise RuntimeError("相机窗口已关闭。")
            capture = None
            retain = False
            try:
                capture = cv2.VideoCapture(route.index, route.backend)
                if not capture.isOpened():
                    continue
                opened = True
                if pixel_format == "MJPG":
                    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*pixel_format))
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    capture.set(cv2.CAP_PROP_FPS, 30)
                frame, saw_snow = read_clear_frame(capture, cancelled, 2.0, required=2)
                corrupt |= saw_snow
                if frame is not None:
                    retain = True
                    return capture, route, frame
            except cv2.error:
                continue
            finally:
                if capture is not None and not retain:
                    capture.release()
    if cancelled():
        raise RuntimeError("相机窗口已关闭。")
    if corrupt:
        if current.virtual:
            raise RuntimeError(f"{current.name} 返回花屏。请选择实体棋盘相机，或检查虚拟相机的画面来源。")
        raise RuntimeError(f"{current.name} 返回花屏。请重新插接相机后刷新。")
    if not opened:
        raise RuntimeError(f"无法打开 {current.name}。请确认连接，并检查是否有其他程序正在使用它。")
    raise RuntimeError(f"{current.name} 已打开，但没有返回画面。请刷新相机后重试。")


class CameraStream:
    """Open, read and release the native capture on one Windows thread."""

    def __init__(self, selected, window_closed):
        self._selected = selected
        self._window_closed = window_closed
        self._stop = Event()
        self._opened = Queue(maxsize=1)
        self._reads = Queue()
        self._worker = Thread(target=self._run, name="Camera capture", daemon=True)

    def _cancelled(self):
        return self._stop.is_set() or self._window_closed()

    def _run(self):
        announced = False
        try:
            with camera_apartment():
                capture, route, frame = start_camera(self._selected, self._cancelled)
                try:
                    self._opened.put((route, frame))
                    announced = True
                    while not self._cancelled():
                        try:
                            reply = self._reads.get(timeout=0.1)
                        except Empty:
                            continue
                        try:
                            frame, corrupt = read_clear_frame(capture, self._cancelled, 1.2)
                            if frame is None:
                                problem = "持续花屏" if corrupt else "没有返回画面"
                                raise RuntimeError(f"{self._selected.name} {problem}，请重新选择相机。")
                            reply.put(frame)
                        except Exception as error:
                            reply.put(error)
                            break
                finally:
                    capture.release()
        except Exception as error:
            if not announced:
                self._opened.put(error)
        finally:
            self._stop.set()

    def open(self):
        self._worker.start()
        try:
            result = self._opened.get(timeout=14)
        except Empty:
            self._stop.set()
            raise RuntimeError(f"等待 {self._selected.name} 启动超时。") from None
        if isinstance(result, Exception):
            raise result
        return result

    def read(self):
        if self._cancelled():
            raise RuntimeError("相机已经停止，请重新选择相机。")
        reply = Queue(maxsize=1)
        self._reads.put(reply)
        try:
            frame = reply.get(timeout=3)
        except Empty:
            self._stop.set()
            raise RuntimeError(f"从 {self._selected.name} 读取画面超时，请重新选择相机。") from None
        if isinstance(frame, Exception):
            raise frame
        return frame

    def release(self):
        self._stop.set()
        if self._worker.ident is not None:
            self._worker.join(timeout=4)
        if self._worker.is_alive():
            raise RuntimeError("相机还在释放，请稍后再选择。")


def install_camera(namespace):
    cls = namespace["DetecterWindow"]

    def refresh_cameras(self, on_ready=None):
        self.status.set("正在查找相机")
        self.refresh_camera.configure(state="disabled")
        self.cameraselect.configure(state="disabled", width=30)

        def ready(choices):
            self._camera_choices = choices
            self.cameraselect.configure(values=tuple(choices), state="readonly")
            self.refresh_camera.configure(state="normal")
            active = getattr(self, "_camera_key", None) if self.preview_running else None
            current = next((label for label, camera in choices.items() if camera.key == active), "")
            self.cameraselect.set(current)
            if not self.preview_running:
                self.status.set("请选择棋盘相机" if choices else "Windows 未报告可用相机，接好后点击刷新")
            if on_ready is not None:
                on_ready(choices)

        def failed(message):
            self.refresh_camera.configure(state="normal")
            self.cameraselect.configure(state="readonly")
            self.status.set(f"查询相机失败，{message}")

        return self.background(camera_choices, ready, failed)

    def select_camera(self, _event=None):
        label = self.cameraselect.get()
        selected = getattr(self, "_camera_choices", {}).get(label)
        if selected is not None:
            self.open_camera(selected)

    def open_camera(self, selected):
        self.preview_running = False
        self.latest_preview = None
        self.cameraselect.configure(state="disabled")
        self.refresh_camera.configure(state="disabled")
        self.detect_button.grid_forget()
        self.status.set(f"正在打开 {selected.name}")

        def open_device():
            with self.camera_lock:
                if self.capture is not None:
                    self.capture.release()
                    self.capture = None
                capture = CameraStream(selected, lambda: self.closed)
                self.capture = capture
                try:
                    route, frame = capture.open()
                    if self.closed:
                        raise RuntimeError("相机窗口已关闭。")
                except Exception:
                    try:
                        capture.release()
                    finally:
                        if not capture._worker.is_alive():
                            self.capture = None
                    raise
                self.camera_index = route.index
                self._camera_key = selected.key
            return capture, route, frame

        def ready(result):
            capture, route, frame = result
            self.latest_preview = frame
            self.preview_running = True
            self.cameraselect.configure(state="readonly")
            self.refresh_camera.configure(state="normal")
            self.detect_button.grid(row=4, column=1)
            height, width = frame.shape[:2]
            self.status.set(f"{selected.name} · {backend_name(route.backend)} · {width}×{height}，棋盘入镜后点击开始检测")

            def preview():
                while self.preview_running and self.capture is capture:
                    pixels = self.get_video_frame()
                    if self.preview_running and self.capture is capture:
                        self.latest_preview = pixels
                    time.sleep(0.05)

            def failed(message):
                if self.capture is capture and self.preview_running:
                    self.capture_error(message)

            self.background(preview, None, failed)

        return self.background(open_device, ready, self.capture_error)

    def get_video_frame(self):
        with self.camera_lock:
            if self.capture is None:
                raise RuntimeError("请先选择相机。")
            return self.capture.read()

    cls.refresh_cameras = refresh_cameras
    cls.select_camera = select_camera
    cls.open_camera = open_camera
    cls.get_video_frame = get_video_frame
