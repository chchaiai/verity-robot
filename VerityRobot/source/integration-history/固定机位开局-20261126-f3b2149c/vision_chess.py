"""Use opening recognition, snapshots, and a continuous hand monitor to play Xiangqi."""

from base64 import b64decode
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Event
from time import monotonic
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from robot import LOG, chess
from robot import manual_chess as manual
from robot.vision_references import REFERENCE_JPEGS
from robot.opening_grid import (
    BoardModels, LAYOUT_NAME, MIN_BOARD_LIGHT, POSE_NAME, board_light,
    central_light, clipped_face, confirm_layout, landmark_candidates,
)
from robot.snapshot_vision import (
    BoardView, LABEL_TO_PIECE, OpeningTemplates, PoseTracker, SQUARES,
    VisionUncertain, WARP_SIZE, appearance_change, board_transform,
    changed_pair, locate_board, nearest_square, rectify, transform_points,
)
from robot.tools import play_sound_thread
from robot.yolo26_detector import Yolo26Detector


OPENING_TIMEOUT = 34.0
CAMERA_TIMEOUT = 6.0
VERIFY_TIMEOUT = 12.0
STABLE_SAMPLES = 2
OPENING_YOLO_NAME = "lrcp-opening-yolo26.onnx"
LOW_LIGHT_MESSAGE = "棋盘太暗，无法确认开局。请使用能看清棋子字迹的画面。"


class SessionEnded(RuntimeError):
    pass


class OpeningDetector:
    def __init__(self, window, pieces=None):
        self.window = window
        self.pieces = pieces

    def read(self, image):
        model = self.pieces if self.pieces is not None else getattr(self.window.self_yolo, "pieces", None)
        if model is not None:
            raw = model.detect(image, conf_threshold=0.20, classes=tuple(LABEL_TO_PIECE))
            return [((x1+x2)/2, (y1+y2)/2, LABEL_TO_PIECE[int(kind)], float(score))
                    for x1,y1,x2,y2,score,kind in raw]
        legacy = self.window.self_yolo
        names = legacy.model.names
        label_map = {names[i]: piece for i, piece in LABEL_TO_PIECE.items()}
        h, w = image.shape[:2]
        with self.window.model_lock:
            _, boxes = legacy.detect(image.copy())
        return [(x * w, y * h, label_map[names[int(kind)]], 0.40)
                for x,y,_,_,kind in boxes if names[int(kind)] in label_map]

    def validate(self, image, corners, expected, raw_boxes=None):
        matrix = board_transform(corners)
        warped = rectify(image, matrix)
        evidence = {}
        extra = {}
        centers = {}
        self.last_centers = {}

        def track(predictions, xy):
            for idx, detection in enumerate(predictions):
                _, _, piece, confidence = detection
                square = nearest_square(xy[idx], 0.46)
                if square is None:
                    continue
                if square not in expected:
                    extra[square] = max(confidence, extra.get(square, 0.0))
                    continue
                scores = evidence.setdefault(square, {})
                hits = scores.setdefault(piece, [])
                hits.append(confidence)
                if piece == expected[square]:
                    centers.setdefault(square, []).append((confidence, xy[idx]))

        raw = raw_boxes if raw_boxes is not None else self.read(image)
        if raw:
            track(raw, transform_points(matrix, [(x,y) for x,y,_,_ in raw]))

        def matches():
            matched = set()
            for square, kind in expected.items():
                votes = evidence.get(square, {})
                found = votes.get(kind, [])
                other = max((max(v) for k,v in votes.items() if k != kind), default=0.0)
                if not found:
                    continue
                score = max(found)
                if score < 0.26 and (score < 0.21 or len(found) < 2):
                    continue
                if other > max(0.67, score + 0.16) and len(found) < 2:
                    continue
                matched.add(square)
            wrong = sum(v >= 0.62 for v in extra.values())
            return matched, wrong

        def result():
            matched, extra_count = matches()
            self.last_centers = {square: max(centers[square], key=lambda x: x[0])[1] for square in matched}
            return len(matched), extra_count, warped

        matched, extra_count = matches()
        if len(matched) == len(expected) and not extra_count:
            return result()
        for kind in range(4):
            if kind == 0:
                adapted = warped
            elif kind == 1:
                adapted = cv2.rotate(warped, cv2.ROTATE_180)
            elif kind == 2:
                adapted = cv2.copyMakeBorder(warped, 33, 33, 33, 33, cv2.BORDER_REPLICATE)
            else:
                adapted = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
            detected = self.read(adapted)
            xy = [(x, y) for x, y, _, _ in detected]
            if kind == 1:
                xy = [(WARP_SIZE - 1 - x, WARP_SIZE - 1 - y) for x,y in xy]
            elif kind == 2:
                xy = [(x - 33, y - 33) for x,y in xy]
            elif kind == 3:
                xy = [(y, WARP_SIZE - 1 - x) for x, y in xy]
            track(detected, xy)
            matched, extra_count = matches()
            if len(matched) == len(expected) and not extra_count:
                break
        matched, extra_count = matches()
        if 18 <= len(matched) < len(expected):
            side = WARP_SIZE
            cut = int(side * 0.65)
            for x0, y0 in ((0, 0), (side-cut, 0), (0, side-cut), (side-cut, side-cut)):
                tile = warped[y0:y0+cut, x0:x0+cut]
                hits = [item for item in self.read(tile)
                        if (x0 == 0 or item[0] > 18) and (x0 + cut == side or item[0] < cut - 18)
                        and (y0 == 0 or item[1] > 18) and (y0 + cut == side or item[1] < cut - 18)]
                track(hits, [(x+x0, y+y0) for x,y,_,_ in hits])
                matched, extra_count = matches()
                if len(matched) == len(expected) and not extra_count:
                    break
        return result()


@dataclass
class OpeningFrame:
    count: int = 0
    status: str = "正在定位棋盘。请把四条外框放入相机画面。"
    warped: np.ndarray = None
    view: BoardView = None
    tracker: PoseTracker = None
    rescued: tuple = ()


class OpeningRecognizer:
    def __init__(self, window, model_dir=None):
        references = [
            (cv2.imdecode(np.frombuffer(b64decode(blob), dtype=np.uint8), cv2.IMREAD_GRAYSCALE),
             np.asarray(matrix)) for blob, matrix in REFERENCE_JPEGS
        ]
        self.templates = OpeningTemplates(references) if references else None
        directory = Path(model_dir) if model_dir else Path(sys.executable).resolve().parent / "xiangqi_vision"
        user_model = getattr(window.self_yolo, "pieces", None)
        selected_path = getattr(user_model, "model_path", None)
        if selected_path is not None and Path(selected_path).resolve() == directory / "yolo26-chess.onnx":
            if (directory / OPENING_YOLO_NAME).is_file():
                try:
                    user_model = Yolo26Detector(directory / OPENING_YOLO_NAME)
                except Exception:
                    LOG.exception("外接相机开局权重加载失败，继续使用已选权重")
        self.detector = OpeningDetector(window, pieces=user_model)
        self.models = None
        if (directory / POSE_NAME).is_file() and (directory / LAYOUT_NAME).is_file():
            try:
                self.models = BoardModels(directory)
            except Exception:
                LOG.exception("开局定位与逐格识别模型加载失败")

    def poses(self, raw):
        if self.models is not None:
            yield from landmark_candidates(self.models, raw)
        corners = locate_board(raw)
        if corners is not None:
            yield corners
        if self.templates is not None:
            yield from self.templates.find(raw)[:2]

    def classify(self, raw, corners, expected, boxes):
        matrix = board_transform(corners)
        warped = rectify(raw, matrix)
        if board_light(warped) < MIN_BOARD_LIGHT:
            return OpeningFrame(status=LOW_LIGHT_MESSAGE, warped=warped), {}
        if clipped_face(warped, expected):
            return OpeningFrame(status="有棋子被遮挡或落在画面边缘。请让 32 枚棋子完整入镜。", warped=warped), {}
        if self.models is None:
            count, extras, warped = self.detector.validate(raw, corners, expected, boxes)
            centers, rescued = self.detector.last_centers, ()
        else:
            def retry_centers():
                _, extra_count, _ = self.detector.validate(raw, corners, expected, boxes)
                return self.detector.last_centers if not extra_count else {}

            result = confirm_layout(self.models, warped, matrix, expected, boxes, retry_centers)
            count, extras, centers, rescued = (
                result.confirmed, result.extras, result.centers, result.rescued
            )
        status = f"开局已确认 {count}/32 枚。请核对棋子、反光和外框。"
        if extras:
            status = f"开局已确认 {count}/32 枚。请核对错摆、多余棋子及遮挡。"
        return OpeningFrame(count, status, warped, rescued=rescued), centers if not extras else {}

    def scan(self, raw, expected):
        if central_light(raw) < MIN_BOARD_LIGHT:
            return OpeningFrame(status=LOW_LIGHT_MESSAGE)
        best = OpeningFrame()
        boxes = None
        seen = []
        for corners in self.poses(raw):
            if any(np.linalg.norm(corners - old, axis=1).max() < 3.0 for old in seen):
                continue
            seen.append(corners)
            if boxes is None:
                boxes = self.detector.read(raw)
            result, centers = self.classify(raw, corners, expected, boxes)
            if len(centers) == len(expected):
                try:
                    view = BoardView(corners, result.warped, expected, centers)
                    tracker = PoseTracker(raw, view, expected)
                except VisionUncertain as error:
                    result.status = str(error)
                else:
                    result.view, result.tracker = view, tracker
                    return result
            if result.count > best.count or best.warped is None:
                best = result
        return best

    def confirm(self, raw, corners, expected):
        result, centers = self.classify(raw, corners, expected, self.detector.read(raw))
        return len(centers) == len(expected), result


def opening_positions(state):
    return {square: piece for square in SQUARES if (piece := manual.piece_at(state, square)) != "."}


def legal_plays(state):
    result = []
    for source, target in state.gen_moves():
        if manual.legal_move(state, (source, target)) is None:
            continue
        coords = [chess.render(index) for index in (source,target)]
        result.append(tuple((chess.POS_LIST.index(point[0]), int(point[1])) for point in coords))
    return result


def describe(pair):
    return " → ".join(manual.square_name(square).upper() for square in pair)


@dataclass
class Snapshot:
    timestamp: float
    raw: np.ndarray
    rectified: np.ndarray


class VisionSession:
    def __init__(self, window, cancelled, recheck, notify):
        self.window = window
        self.cancelled = cancelled
        self.recheck = recheck
        self.notify = notify
        self.game = manual.ManualGame(window.chess_think_depth)
        self.view = None
        self.tracker = None
        self.watch = manual.HandWatch(window)
        self.last_snapshot = 0.0

    def check_running(self):
        if self.cancelled.is_set():
            raise SessionEnded("对弈已停止，请核对实体棋盘。")

    def safe_frame(self, deadline):
        while monotonic() < deadline:
            self.check_running()
            with self.watch.lock:
                problem = self.watch.problem
                observation = self.watch.observation
                clear = self.watch.clear_frames
            if problem:
                raise VisionUncertain(problem)
            if observation is not None:
                timestamp, frame, hand = observation
                if timestamp > self.last_snapshot and clear >= 2 and not hand:
                    if monotonic() - timestamp < manual.HAND_FRAME_MAX_AGE:
                        self.last_snapshot = timestamp
                        return timestamp, frame
                if monotonic() - timestamp > CAMERA_TIMEOUT:
                    raise VisionUncertain("相机画面未更新。")
            self.cancelled.wait(0.048)
        return None

    def opening(self):
        expected = opening_positions(self.game.history[-1])
        decoder = OpeningRecognizer(self.window)
        deadline = monotonic() + OPENING_TIMEOUT
        status = "棋盘外框未定位。请让红方朝上，四边完整入镜。"
        while monotonic() < deadline:
            packet = self.safe_frame(deadline)
            if packet is None:
                break
            _, raw = packet
            result = decoder.scan(raw, expected)
            status = result.status
            if result.view is None:
                self.notify(status, result.warped)
                continue
            self.view, self.tracker = result.view, result.tracker
            self.notify("已识别 32 枚棋子，正在复核开局画面。", result.warped)
            follow = self.stable_snapshot(result.warped, deadline)
            if follow is None:
                status = "棋盘画面未稳定。请保持棋盘与相机固定。"
                continue
            if decoder.models is not None:
                correct, next_result = decoder.confirm(follow.raw, self.view.corners, expected)
                if not correct:
                    status = next_result.status
                    self.notify(status, next_result.warped)
                    continue
            self.check_running()
            play_sound_thread("start")
            self.notify("32 枚开局棋子已确认，请走红方。", follow.rectified, self.game.history[-1])
            return follow
        raise VisionUncertain(status)

    def snapshot(self, deadline):
        packet = self.safe_frame(deadline)
        if packet is None:
            return None
        timestamp, raw = packet
        if not self.tracker.verify(raw):
            self.notify("棋盘位置变化或画面遮挡。请恢复到已定位的位置。")
            return None
        return Snapshot(timestamp, raw, self.view.snapshot(raw))

    def stable_snapshot(self, expected, deadline):
        while monotonic() < deadline:
            result = self.snapshot(deadline)
            if result is None:
                continue
            if max(self.view.differences(expected, result.rectified).values()) < 0.028:
                return result
        return None

    def recognize_red(self, baseline):
        plays = legal_plays(self.game.history[-1])
        candidate = None
        previous = None
        streak = 0
        while True:
            shot = self.snapshot(monotonic() + .9)
            if shot is None:
                candidate = previous = None
                streak = 0
                continue
            measures = self.view.differences(baseline.rectified, shot.rectified)
            move = changed_pair(measures, plays)
            if move is None:
                candidate = previous = None
                streak = 0
                if max(measures.values()) >= .048:
                    self.notify("画面变化还不能对应一手合法走法。请核对红棋和棋盘位置。", shot.rectified)
                else:
                    self.notify("等待红方落子。")
                continue
            if move == candidate and previous is not None:
                if max(self.view.differences(previous.rectified, shot.rectified).values()) < 0.028:
                    streak += 1
                else:
                    streak = 1
            else:
                streak = 1
            candidate, previous = move, shot
            if streak < STABLE_SAMPLES:
                continue
            disk = self.view.find(baseline.rectified, move[0])
            if disk is not None and appearance_change(self.view, baseline.rectified, shot.rectified, move, disk):
                self.notify(f"已识别红方 {describe(move)}，正在计算黑方。", shot.rectified)
                return move, shot
            self.notify("已发现格点变化，棋子来源或落点还需确认。请检查画面。", shot.rectified)
            candidate = previous = None
            streak = 0

    def move_black(self, turn, red):
        start_disc = None

        def prepare(watch):
            nonlocal start_disc
            with watch.lock:
                last = watch.observation
            if last is None or last[2] or monotonic() - last[0] > manual.HAND_FRAME_MAX_AGE:
                raise VisionUncertain("搬运前快照已失效。")
            _, raw, _ = last
            if not self.tracker.verify(raw):
                raise VisionUncertain("搬运前未能确认棋盘位置。")
            fresh = self.view.snapshot(raw)
            if max(self.view.differences(red.rectified, fresh).values()) > .031:
                raise VisionUncertain("红方落子后的棋盘发生变化。")
            source, target = turn.black_move
            start_disc = self.view.find(fresh, source, min_support=0.44)
            if start_disc is None:
                raise VisionUncertain("黑棋起点的中心无法确认。")
            offsets = {source: self.view.piece_offset(fresh, source)}
            if turn.captures:
                offsets[target] = self.view.piece_offset(fresh, target)
            LOG.info("视觉象棋取棋偏移 mm %s", {manual.square_name(k): v for k,v in offsets.items()})
            self.notify(f"取棋中心已确认，黑方 {describe(turn.black_move)}。", fresh, turn.red_position)
            return offsets

        manual.execute_turn(self.window, turn, self.cancelled, self.notify, watch=self.watch, prepare=prepare)
        with self.watch.lock:
            self.last_snapshot = self.watch.last_frame
        return start_disc

    def verify_black(self, turn, red, disk):
        while True:
            self.notify("机械臂已返回，正在拍照复核起点和落点。")
            deadline = monotonic() + VERIFY_TIMEOUT
            previous = None
            while monotonic() < deadline:
                current = self.snapshot(deadline)
                if current is None:
                    continue
                correct = appearance_change(self.view, red.rectified, current.rectified, turn.black_move, disk)
                if correct and previous is not None:
                    if max(self.view.differences(previous.rectified, current.rectified).values()) < 0.028:
                        return current
                previous = current if correct else None
            self.recheck.clear()
            self.notify("搬运核对未通过。检查实体棋子是否到指定格后，点「重新拍照验证」。",
                        action="retry")
            while not self.recheck.wait(.12):
                self.check_running()
                with self.watch.lock:
                    if self.watch.problem:
                        raise VisionUncertain(self.watch.problem)

    def run(self):
        self.watch.worker.start()
        try:
            baseline = self.opening()
            while True:
                move, red = self.recognize_red(baseline)
                turn = self.game.prepare(*move)
                if not turn.black_move:
                    return f"{turn.winner}获胜。"
                self.notify(f"黑方准备走 {describe(turn.black_move)}。", red.rectified, turn.red_position)
                disc = self.move_black(turn, red)
                baseline = self.verify_black(turn, red, disc)
                self.game.history = turn.history
                if turn.winner:
                    self.notify(f"{turn.winner}获胜。", baseline.rectified, turn.position)
                    play_sound_thread("lost")
                    return f"{turn.winner}获胜。"
                play_sound_thread("your")
                self.notify("黑棋落点已核对，请走红方。", baseline.rectified, turn.position)
        finally:
            self.watch.stop.set()


class VisionPanel:
    def __init__(self, owner, on_close):
        self.owner = owner
        self.on_close = on_close
        self.closed = False
        self.close_requested = False
        self.cancelled = Event()
        self.recheck = Event()
        self.phase = "ready"
        self.session = None
        self.root = tk.Toplevel(owner.root)
        self.root.title("象棋 · 视觉自动对弈")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Destroy>", self.destroyed, add="+")
        panel = ttk.Frame(self.root, padding=12)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="按机械臂定位摆好棋盘。相机画面红方在上，四边入镜。").pack(anchor="w")
        self.preview = ttk.Label(panel)
        self.preview.pack(pady=9)
        self.status = tk.StringVar(master=self.root, value="摆好标准开局后，点击识别。")
        ttk.Label(panel, textvariable=self.status, wraplength=490, justify="left").pack(anchor="w")
        actions = ttk.Frame(panel)
        actions.pack(anchor="w", pady=(8, 0))
        self.primary = ttk.Button(actions, text="识别开局", command=self.start)
        self.primary.pack(side="left")
        self.stop_button = ttk.Button(actions, text="退出对弈", command=self.stop_or_close)
        self.stop_button.pack(side="left", padx=7)
        self.last_message = ""

    def start(self):
        if self.phase == "busy":
            return
        self.cancelled.clear()
        self.recheck.clear()
        self.session = None
        self.phase = "busy"
        self.primary.configure(state="disabled")
        self.stop_button.configure(text="停止对弈")
        self.status.set("正在拍摄开局照片。请将手移出画面。")

        def run():
            self.session = VisionSession(self.owner, self.cancelled, self.recheck, self.post)
            try:
                return self.session.run()
            except (SessionEnded, VisionUncertain, manual.MoveInterrupted) as error:
                return str(error)

        self.owner.background(run, self.finished, self.finished)

    def post(self, message, frame=None, position=None, action=None):
        if self.closed or self.cancelled.is_set():
            return
        if message == self.last_message and frame is None and action is None:
            return
        self.last_message = message
        self.owner.events.put((self.update, (message, frame, position, action)))

    def update(self, payload):
        if self.closed or self.cancelled.is_set():
            return
        message, frame, position, action = payload
        self.status.set(message)
        if frame is not None:
            from PIL import Image, ImageTk
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            picture = ImageTk.PhotoImage(Image.fromarray(cv2.resize(rgb, (415, 415))), master=self.root)
            self.preview.configure(image=picture)
            self.preview.image = picture
        if action == "retry":
            self.primary.configure(text="重新拍照验证", state="normal", command=self.retry)

    def retry(self):
        self.primary.configure(state="disabled")
        self.recheck.set()

    def finished(self, message):
        if self.closed:
            return
        self.phase = "ready"
        if self.close_requested:
            self.root.destroy()
            return
        self.status.set(message)
        self.primary.configure(text="重新识别开局", state="normal", command=self.start)
        self.stop_button.configure(text="退出对弈", state="normal")

    def stop_or_close(self):
        if self.phase == "busy":
            self.cancelled.set()
            self.status.set("正在停止，请确认机械臂停稳。")
            self.primary.configure(state="disabled")
            self.stop_button.configure(state="disabled")
        else:
            self.close()

    def close(self):
        if self.phase == "busy":
            self.close_requested = True
            self.stop_or_close()
        elif not self.closed:
            self.root.destroy()

    def destroyed(self, event):
        if event.widget is self.root and not self.closed:
            self.closed = True
            self.cancelled.set()
            self.on_close()

