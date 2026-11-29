"""Track changed intersections from the last confirmed position."""
from threading import Condition
from time import monotonic

import cv2
import numpy as np
from robot import chess, manual_chess as manual
from robot import vision_chess as vision
from robot.game_read import cells_from
from robot.colour_read import ColourReader, coordinates, shell_points
from robot.pikafish_game import EngineGame
from robot.snapshot_vision import (
    BoardView, PoseTracker, VisionUncertain, grid_point, board_transform,
    changed_pair, rectify,
)


class FrameFeed:
    """Share the preview camera with the hand monitor using fresh, distinct frames."""
    def __init__(self, owner):
        self.owner = owner
        self.condition = Condition()
        self.latest = None
        self.serial = 0

    def put(self, raw, corners):
        with self.condition:
            self.serial += 1
            self.latest = monotonic(), raw, corners
            self.condition.notify_all()

    def invalidate(self):
        with self.condition:
            self.latest = None
            self.condition.notify_all()


class SessionCamera:
    def __init__(self, owner, cancelled):
        self.owner = owner
        self.cancelled = cancelled
        self.feed = owner.board_feed
        self.pickup_height = owner.live_board.pickup_height
        self.capture = owner.capture
        self.self_yolo = owner.self_yolo
        self.model_lock = owner.model_lock
        self.chess_think_depth = owner.chess_think_depth
        self.seen = self.feed.serial
        self.pose_for_frame = {}

    @property
    def preview_running(self):
        return (not self.cancelled.is_set() and self.owner.detect_flag and
                self.owner.connect_flag and self.owner.capture is self.capture and not self.owner.closed)

    def get_video_frame(self):
        end = monotonic()+2
        with self.feed.condition:
            while self.preview_running:
                packet = self.feed.latest
                if self.feed.serial != self.seen and packet is not None:
                    self.seen = self.feed.serial
                    stamp, raw, corners = packet
                    if monotonic()-stamp > .7:
                        continue
                    # Keep a bounded set, tying pose to the very same image as the hand check.
                    self.pose_for_frame[id(raw)] = (raw,corners)
                    if len(self.pose_for_frame)>5:
                        self.pose_for_frame.pop(next(iter(self.pose_for_frame)))
                    return raw
                if monotonic() >= end:
                    raise RuntimeError("相机画面未更新，请检查相机。")
                self.feed.condition.wait(.10)
        raise RuntimeError("本局已停止。")

    def corners(self, raw):
        with self.feed.condition:
            pair = self.pose_for_frame.get(id(raw))
            return None if pair is None or pair[0] is not raw else pair[1]


def thumbnail(image):
    small = cv2.resize(image,(96,96),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.int16)


class ConfirmedSession(vision.VisionSession):
    def __init__(self, owner, cancelled, recheck, emit):
        self.emit = emit
        self.last_notice = None
        super().__init__(SessionCamera(owner,cancelled),cancelled,recheck,self.notice)
        self.reader = ColourReader()
        self.game = EngineGame(self.window.chess_think_depth,cancelled)
        self.coordinate_robot = manual.ManualRobot()

    def notice(self, message, frame=None, position=None, action=None):
        notice = message, action
        if notice != self.last_notice:
            self.last_notice = notice
            self.emit("notice",notice)

    def read_position(self, shot, previous=None, expected=None, plays=()):
        photos = [shot.raw]
        newest = shot
        deadline = monotonic()+2.4
        while len(photos)<3:
            current = self.snapshot(deadline)
            if current is None or max(self.view.differences(shot.rectified,current.rectified).values())>=.028:
                return None,None,"取样时棋盘有变化，请放稳棋子并移开手。"
            photos.append(current.raw)
            newest = current
        decision,reason = self.reader.read(photos,self.colour_points,previous,expected,plays)
        self.check_running()
        if decision is None:
            return None,None,reason
        # Inference takes time. Check a freshly hand-screened frame against the last image.
        # This also checks the board pose again before returning to the game.
        fresh = self.snapshot(monotonic()+1.8)
        if fresh is None or max(self.view.differences(newest.rectified,fresh.rectified).values())>=.028:
            return None,None,"读盘后画面已变化，请保持棋盘静止。"
        return decision,fresh,""

    def commit_observation(self,shot,state):
        self.reader.commit_frame()
        self.emit("coordinates",coordinates(shot.raw,self.view,vision.opening_positions(state),self.coordinate_robot))

    def opening(self):
        expected = vision.opening_positions(self.game.history[-1])
        deadline = monotonic()+28
        reason = "未取得无遮挡的棋盘画面。请移开手，让四角完整入镜。"
        while monotonic()<deadline:
            packet = self.safe_frame(deadline)
            if packet is None:
                break
            _, raw = packet
            corners = self.window.corners(raw)
            if corners is None:
                continue
            warped = rectify(raw,board_transform(corners))
            try:
                self.view = BoardView(corners,warped,expected,{p:grid_point(p) for p in expected})
                self.tracker = PoseTracker(raw,self.view,expected)
                self.colour_points = shell_points(corners)
            except VisionUncertain as error:
                reason = str(error)
                self.notice(reason)
                continue
            baseline = self.stable_snapshot(warped,min(deadline,monotonic()+2))
            if baseline is not None:
                matched,current,reason=self.read_position(baseline,expected=cells_from(expected))
                if matched:
                    self.window.owner.board_reference = self.view
                    return current
                self.notice("全盘识别：" + reason)
                continue
            reason = "棋盘在拍照时发生变化。请摆回标准开局后重试。"
        raise VisionUncertain(reason)

    def recognize_red(self, baseline):
        position = self.game.history[-1]
        plays = vision.legal_plays(position)
        before = cells_from(vision.opening_positions(position))
        reference = thumbnail(baseline.rectified)
        previous = None
        previous_move = None
        last_lift = None
        while True:
            shot = self.snapshot(monotonic()+.9)
            if shot is None:
                previous = previous_move = None
                continue
            delta = thumbnail(shot.rectified)-reference
            delta -= round(float(np.median(delta)))
            if np.max(np.abs(delta)) <= 5:
                previous = previous_move = last_lift = None
                self.emit("lift",None)
                self.notice("请走红棋，放稳后移开手。")
                continue
            scores = self.view.differences(baseline.rectified,shot.rectified)
            move = changed_pair(scores,plays)
            changed = [p for p,value in scores.items() if value>=.048]
            if move is None and len(changed)<2:
                previous = previous_move = None
                lifted = None
                if len(changed)==1 and manual.piece_at(position,changed[0]).isupper():
                    p = changed[0]
                    if self.view.find(shot.rectified,p,min_support=.47) is None:
                        if last_lift==p:
                            lifted = p
                        last_lift = p
                    else:
                        last_lift = None
                else:
                    last_lift = None
                self.emit("lift",lifted)
                if lifted is not None:
                    self.notice("请将拿起的红棋放到合法落点，再移开手。")
                elif changed:
                    self.notice("等待落子稳定，请只走一枚红棋。")
                else:
                    self.notice("请走红棋，放稳后移开手。")
                continue
            self.emit("lift",None)
            last_lift = None
            if previous is not None and previous_move==move:
                stable = max(self.view.differences(previous.rectified,shot.rectified).values())<.028
                if stable:
                    detected,current,reason=self.read_position(shot,previous=before,plays=plays)
                    if detected is not None and (move is None or move==detected):
                        return detected,current
                    self.notice("红方全盘复核：" + (reason or "走法与起止格外观不一致，请核对实体棋盘。"))
                    previous = previous_move = None
                    continue
            previous_move,previous = move,shot

    def verify_black(self, turn, red, disc):
        expected=cells_from(vision.opening_positions(turn.position))
        before=cells_from(vision.opening_positions(turn.red_position))
        while True:
            deadline=monotonic()+vision.VERIFY_TIMEOUT
            reason="等待黑棋落到指定位置。"
            while monotonic()<deadline:
                shot=self.snapshot(deadline)
                if shot is None:continue
                good,current,reason=self.read_position(shot,previous=before,expected=expected)
                if good:return current
            self.recheck.clear()
            self.notice("黑方全盘复核：" + reason + " 核对后点“重新核对落点”。",action="retry")
            while not self.recheck.wait(.12):
                self.check_running()
                with self.watch.lock:
                    if self.watch.problem:raise VisionUncertain(self.watch.problem)

    def run(self):
        self.watch.worker.start()
        try:
            baseline = self.opening()
            self.check_running()
            self.commit_observation(baseline,self.game.history[-1])
            self.emit("ready",self.game.history[-1])
            while True:
                move, red = self.recognize_red(baseline)
                self.check_running()
                position = self.game.history[-1]
                indices = tuple(chess.parse(manual.square_name(p)) for p in move)
                red_position = manual.legal_move(position,indices).rotate()
                self.commit_observation(red,red_position)
                self.emit("red",(move,red_position))
                turn = self.game.prepare(*move)
                if not turn.black_move:
                    self.emit("end",turn.winner+"获胜")
                    return
                self.emit("black",(turn.black_move,turn.red_position))
                disc = self.move_black(turn,red)
                self.emit("verify",None)
                baseline = self.verify_black(turn,red,disc)
                self.check_running()
                self.game.commit(turn)
                self.commit_observation(baseline,turn.position)
                self.emit("ready",turn.position)
                if turn.winner:
                    self.emit("end",turn.winner+"获胜")
                    return
        finally:
            if self.window.owner.board_reference is self.view:
                self.window.owner.board_reference = None
            self.watch.stop.set()
            self.watch.worker.join(timeout=2)
            self.game.close()
            self.coordinate_robot.close()

