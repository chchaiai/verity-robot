"""Manual Xiangqi turns in the original detection window."""

from dataclasses import dataclass
import json
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

from robot import LOG, chess, robot_master
from robot.tools import play_sound_thread


HAND_FRAME_MAX_AGE = 1.5
HAND_WAIT_SECONDS = 20
MOVE_REPLY_TIMEOUT = 90
PIECES = dict(zip("RNBAKCP rnbakcp", "车马相仕帅炮兵 车马象士将炮卒"))


class IllegalMove(ValueError):
    pass


class MoveInterrupted(RuntimeError):
    def __init__(self, message, motion_requested=False):
        super().__init__(message)
        self.motion_requested = motion_requested


def square_name(square):
    column, row = square
    return chess.POS_LIST[column] + str(row)


def piece_at(position, square):
    return position.board[chess.parse(square_name(square))]


def legal_move(position, move):
    if move not in position.gen_moves():
        return None
    after = position.move(move)
    king = after.board.find("k")
    if king == -1 or any(target == king for _, target in after.gen_moves()):
        return None
    return after


def can_play(position):
    return any(legal_move(position, move) is not None for move in position.gen_moves())


@dataclass(frozen=True)
class Turn:
    red_position: chess.Position
    black_move: tuple
    captures: bool
    history: tuple
    winner: str

    @property
    def position(self):
        return self.history[-1] if self.black_move else self.red_position


class ManualGame:
    def __init__(self, depth):
        self.depth = depth
        self.history = tuple(chess.Chess(think_depth=depth).hist)

    def prepare(self, source, target):
        move = tuple(chess.parse(square_name(square)) for square in (source, target))
        after_red = legal_move(self.history[-1], move)
        if after_red is None:
            raise IllegalMove("这步不符合象棋规则。请先将实体棋盘还原到走子前。")
        red_position = after_red.rotate()
        if not can_play(after_red):
            return Turn(red_position, (), False, self.history + (after_red,), "红方")

        engine = chess.Chess(think_depth=self.depth)
        engine.hist = list(self.history)
        black_source, black_target, result = engine.player_down(source, target)
        if result not in (0, 2, 3) or black_source is None or black_target is None:
            raise RuntimeError("象棋引擎未返回有效的黑方走法。")
        # The engine returns squares from Red's view. Its turn after Red is rotated.
        black_move = tuple(
            chess.parse(square_name((8 - x, 9 - y))) for x, y in (black_source, black_target)
        )
        after_black = legal_move(after_red, black_move)
        if after_black is None or after_black.board != engine.hist[-1].board:
            raise RuntimeError("象棋引擎给出的黑方走法未通过复核。")
        captures = piece_at(red_position, black_target).isupper()
        winner = "" if can_play(after_black) else "黑方"
        return Turn(
            red_position, (black_source, black_target), captures,
            self.history + (after_red, after_black), winner,
        )


class ManualRobot(robot_master.ChessRobotMaster):
    def get_our_class(self):
        # Squares and pieces come from the game state.
        pass

    def square_xyz(self, square):
        x, y = self.pos_to_coordinate(*square)
        x, y = robot_master.plane_coordinate_transform(
            x, y, robot_master.TRANSFORM_X_CHESS,
            robot_master.CENTER_Y_CHESS - self.length / 2, 0,
        )
        return float(x), float(y), self.piece_top_z

    def plan(self, turn, pickup_offsets=None, *, pickup_z_offset=0.0):
        source, target = map(self.square_xyz, turn.black_move)
        offsets = pickup_offsets or {}

        def pickup(point, square):
            dx, dy = offsets.get(square, (0, 0))
            x, y, z = point
            return x + dx, y + dy, z

        if pickup_z_offset:
            from robot.pickup_height import validate_offset
            from robot.chess_board import validate_piece_top_z
            validate_offset(pickup_z_offset)
            validate_piece_top_z(source[2] + pickup_z_offset)
            if turn.captures:
                validate_piece_top_z(target[2] + pickup_z_offset)
        source = pickup(source, turn.black_move[0])
        steps = []
        if turn.captures:
            center_x, center_y, height = robot_master.CHESS_DUMP_COORDINATE
            discard = (
                center_x + robot_master.random.randint(-25, 25),
                center_y + robot_master.random.randint(-25, 25),
                height,
            )
            steps.extend(transfer(pickup(target, turn.black_move[1]), discard, discard=True, pickup_z_offset=pickup_z_offset))
        steps.extend(transfer(source, target, pickup_z_offset=pickup_z_offset))
        steps.append(("move", *self.start_point))
        return steps


def transfer(source, target, discard=False, *, pickup_z_offset=0.0):
    x, y, z = source
    steps = [
        ("move", x, y, z + 20), ("wait", 1.5),
        ("move", x, y, z + pickup_z_offset), ("pick",), ("move", x, y, z + 30),
    ]
    x, y, z = target
    if discard:
        steps.extend((("move", *target), ("down",)))
    else:
        steps.extend((
            ("move", x, y, z + 20), ("wait", 1.5),
            ("move", *target), ("down",), ("move", x, y, z + 30),
        ))
    return steps


class HandWatch:
    def __init__(self, window):
        self.window = window
        self.capture = window.capture
        self.detector = getattr(window.self_yolo, "legacy", window.self_yolo)
        names = self.detector.model.names
        indices = (
            (int(index) for index, name in names.items() if name == "hand")
            if isinstance(names, dict)
            else (index for index, name in enumerate(names) if name == "hand")
        )
        self.hand_class = next(indices, None)
        if self.hand_class is None:
            raise MoveInterrupted("当前模型没有手部检测类别，请选择原版模型或默认 ONNX。")
        self.lock = Lock()
        self.stop = Event()
        self.worker = Thread(target=self.watch, daemon=True, name="xiangqi-hand")
        self.clear_frames = 0
        self.last_frame = 0.0
        self.observation = None
        self.problem = ""
        self.moving = False

    def watch(self):
        while not self.stop.is_set():
            try:
                if (not self.window.preview_running or
                        self.window.capture is not self.capture):
                    raise RuntimeError("相机预览已中断")
                captured_at = monotonic()
                frame = self.window.get_video_frame()
                with self.window.model_lock:
                    classes = self.detector.classes
                    try:
                        self.detector.classes = [self.hand_class]
                        _, detections = self.detector.detect(frame.copy())
                    finally:
                        self.detector.classes = classes
                hand_seen = any(item[-1] == self.hand_class for item in detections)
            except Exception as error:
                LOG.warning("手部检测中断 %s", error)
                with self.lock:
                    self.problem = f"手部检测中断（{error}）"
                return
            with self.lock:
                if hand_seen or captured_at - self.last_frame > HAND_FRAME_MAX_AGE:
                    self.clear_frames = 0
                self.last_frame = captured_at
                self.observation = (captured_at, frame, hand_seen)
                if hand_seen and self.moving:
                    self.problem = "检测到手进入相机画面"
                    return
                if not hand_seen:
                    self.clear_frames += 1
            self.stop.wait(0.07)

    def wait_clear(self, cancelled):
        deadline = monotonic() + HAND_WAIT_SECONDS
        while not cancelled.is_set():
            with self.lock:
                if self.problem:
                    raise MoveInterrupted(self.problem)
                if monotonic() - self.last_frame < HAND_FRAME_MAX_AGE and self.clear_frames >= 2:
                    self.moving = True
                    return
            if monotonic() >= deadline:
                raise MoveInterrupted("等待手离开画面超时，请移开手并重试。")
            cancelled.wait(0.05)
        raise MoveInterrupted("已取消，本次未发送机械臂动作。")

    def current_problem(self):
        with self.lock:
            if self.problem:
                return self.problem
            if monotonic() - self.last_frame >= HAND_FRAME_MAX_AGE:
                return "手部检测画面没有及时更新"
        return ""


def receive_ack(robot, replies):
    try:
        reply = robot.responses.readline(4096).decode("utf-8").strip()
        if reply != "done":
            raise RuntimeError(reply.removeprefix("error:") or "机械臂控制连接已中断")
        replies.put(None)
    except Exception as error:
        replies.put(error)


def execute_turn(window, turn, cancelled, notify, *, watch=None, prepare=None):
    if cancelled.is_set():
        raise MoveInterrupted("已取消，本次未发送机械臂动作。")
    owns_watch = watch is None
    watch = HandWatch(window) if owns_watch else watch
    robot = ManualRobot()
    sent = False
    try:
        if robot.connect_robot() != 0:
            raise MoveInterrupted("请先在机械臂控制窗口连接设备并开启下棋&抓取。")
        robot.client.settimeout(MOVE_REPLY_TIMEOUT)
        notify("请将手移出相机画面，确认后机械臂走黑棋。")
        if owns_watch:
            watch.worker.start()
        watch.wait_clear(cancelled)
        offsets = prepare(watch) if prepare is not None else None
        height = getattr(window, "pickup_height", None)
        plan = robot.plan(turn, offsets, pickup_z_offset=height.read() if height else 0.0)
        if cancelled.is_set() or watch.current_problem():
            raise MoveInterrupted("尚未确认手已离开，动作未发送。")
        sent = True
        robot.send_line("plan " + json.dumps(plan, separators=(",", ":"), allow_nan=False))
        LOG.info("手动象棋提交黑方 %s → %s", *map(square_name, turn.black_move))
        replies = Queue(maxsize=1)
        Thread(target=receive_ack, args=(robot, replies), daemon=True).start()
        notify("机械臂正在走黑棋，请保持手离开棋盘。")
        while True:
            problem = "已请求停止走棋" if cancelled.is_set() else watch.current_problem()
            if problem:
                raise MoveInterrupted(problem, motion_requested=True)
            try:
                error = replies.get(timeout=0.05)
            except Empty:
                continue
            if error is not None:
                raise error
            return
    except Exception as error:
        if sent:
            try:
                robot.send_line("pause")
            except OSError:
                LOG.warning("手动象棋暂停指令未送达，将断开控制连接。")
            raise MoveInterrupted(str(error), motion_requested=True) from error
        if isinstance(error, MoveInterrupted):
            raise
        raise MoveInterrupted(str(error)) from error
    finally:
        if owns_watch:
            watch.stop.set()
        else:
            with watch.lock:
                watch.moving = False
                watch.clear_frames = 0
        robot.close()


class ManualPanel:
    LEFT = 43
    TOP = 42
    STEP = 42

    def __init__(self, owner, on_close):
        self.owner = owner
        self.on_close = on_close
        self.game = ManualGame(owner.chess_think_depth)
        self.board = self.game.history[-1]
        self.phase = "opening"
        self.source = self.target = None
        self.pending = None
        self.cancelled = Event()
        self.close_requested = False
        self.closed = False

        self.root = tk.Toplevel(owner.root)
        self.root.title("象棋 · 手动点格")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Destroy>", self.on_destroy, add="+")
        self.root.bind("<Escape>", self.clear)
        panel = ttk.Frame(self.root, padding=12)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="红方在上，黑方在下。请对照相机画面。").pack(anchor="w")
        self.canvas = tk.Canvas(panel, width=422, height=466, bg="#f6e3bc", highlightthickness=0)
        self.canvas.pack(pady=8)
        self.canvas.bind("<Button-1>", self.select)
        self.status = tk.StringVar(master=self.root)
        ttk.Label(panel, textvariable=self.status, wraplength=416, justify="left").pack(anchor="w")
        buttons = ttk.Frame(panel)
        buttons.pack(anchor="w", pady=(9, 0))
        self.primary = ttk.Button(buttons, command=self.action)
        self.primary.pack(side="left")
        self.secondary = ttk.Button(buttons, command=self.secondary_action)
        self.secondary.pack(side="left", padx=6)
        self.root.resizable(False, False)
        self.update("请按机械臂已定位的位置摆好标准开局，然后确认。")

    def xy(self, column, row):
        return self.LEFT + self.STEP * column, self.TOP + self.STEP * row

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        left, top = self.xy(0, 0)
        right, bottom = self.xy(8, 9)
        for row in range(10):
            _, y = self.xy(0, row)
            canvas.create_line(left, y, right, y, fill="#776048")
            canvas.create_text(left - 25, y, text=str(row), fill="#5c4736")
        for column in range(9):
            x, _ = self.xy(column, 0)
            if column in (0, 8):
                canvas.create_line(x, top, x, bottom, fill="#776048")
            else:
                canvas.create_line(x, top, x, self.xy(0, 4)[1], fill="#776048")
                canvas.create_line(x, self.xy(0, 5)[1], x, bottom, fill="#776048")
            canvas.create_text(x, top - 27, text=chess.POS_LIST[column].upper(), fill="#5c4736")
        for row in (0, 7):
            canvas.create_line(*self.xy(3, row), *self.xy(5, row + 2), fill="#776048")
            canvas.create_line(*self.xy(5, row), *self.xy(3, row + 2), fill="#776048")
        canvas.create_text(*self.xy(2, 4.5), text="楚河", fill="#765436", font=("Microsoft YaHei UI", 16))
        canvas.create_text(*self.xy(6, 4.5), text="汉界", fill="#765436", font=("Microsoft YaHei UI", 16))
        marked = (self.source, self.target)
        if self.pending is not None and self.pending.black_move:
            marked = self.pending.black_move
        for column in range(9):
            for row in range(10):
                point = column, row
                x, y = self.xy(*point)
                if point in marked:
                    canvas.create_rectangle(x - 20, y - 20, x + 20, y + 20, outline="#1c6399", width=2)
                piece = piece_at(self.board, point)
                if piece in PIECES:
                    color = "#a12429" if piece.isupper() else "#262221"
                    canvas.create_oval(x - 17, y - 17, x + 17, y + 17, fill="#fff2d7", outline=color, width=2)
                    canvas.create_text(x, y - 1, text=PIECES[piece], fill=color, font=("Microsoft YaHei UI", 15, "bold"))

    def update(self, message):
        if self.closed:
            return
        self.status.set(message)
        labels = {
            "opening": "确认标准开局", "red": "提交红方走法", "busy": "处理中",
            "retry": "重试黑方走子", "verify": "确认黑棋已到位", "end": "重开标准局",
            "stopped": "重开标准局",
        }
        enabled = self.phase != "busy" and (self.phase != "red" or self.target is not None)
        self.primary.configure(text=labels[self.phase], state="normal" if enabled else "disabled")
        if self.phase == "busy":
            text = "停止走棋"
        elif self.phase == "red":
            text = "清除选点"
        else:
            text = "退出对弈"
        self.secondary.configure(text=text, state="normal")
        self.draw()

    def clear(self, _event=None):
        if self.phase == "red":
            self.source = self.target = None
            self.update("请走好实体红棋，点选它的起点和终点。")

    def select(self, event):
        if self.phase != "red":
            return
        column = round((event.x - self.LEFT) / self.STEP)
        row = round((event.y - self.TOP) / self.STEP)
        if not (0 <= column < 9 and 0 <= row < 10):
            return
        square = column, row
        piece = piece_at(self.board, square)
        if piece.isupper():
            self.source, self.target = square, None
            self.update(f"已选红{PIECES[piece]} {square_name(square).upper()}，请选终点。")
        elif self.source is not None:
            self.target = square
            self.update(f"红方 {square_name(self.source).upper()} → {square_name(square).upper()}，核对实体走法后提交。")

    def action(self):
        if self.phase == "opening":
            self.phase = "red"
            self.clear()
            play_sound_thread("start")
        elif self.phase in ("end", "stopped"):
            self.game = ManualGame(self.owner.chess_think_depth)
            self.board = self.game.history[-1]
            self.phase = "opening"
            self.update("请先把实体棋盘恢复到标准开局，然后确认。")
        elif self.phase == "verify":
            self.commit_turn(self.pending)
        elif self.phase in ("red", "retry"):
            if self.phase == "red" and (self.source is None or self.target is None):
                return
            self.phase = "busy"
            self.cancelled.clear()
            self.update("正在核对走法并计算黑方应对。")
            self.owner.background(self.run, self.complete, self.failed)

    def run(self):
        try:
            turn = self.pending or self.game.prepare(self.source, self.target)
        except IllegalMove as error:
            return None, error
        if not turn.black_move:
            return turn, None
        self.owner.events.put((self.show_pending, turn))

        def notify(message):
            self.owner.events.put((self.update, message))

        try:
            execute_turn(self.owner, turn, self.cancelled, notify)
        except MoveInterrupted as error:
            return turn, error
        return turn, None

    def show_pending(self, turn):
        if self.closed:
            return
        self.pending = turn
        self.board = turn.red_position
        self.draw()

    def complete(self, result):
        if self.closed:
            return
        if self.close_requested:
            self.root.destroy()
            return
        turn, error = result
        if isinstance(error, IllegalMove):
            self.phase = "red"
            self.source = self.target = None
            self.update(str(error))
        elif error is not None and error.motion_requested:
            self.phase = "stopped"
            self.pending = None
            self.update(f"走子中断。{error}。请在控制窗口确认机械臂停稳并核对实体棋盘。")
        elif error is not None:
            self.phase = "retry"
            self.update(f"{error} 可重试同一手黑棋。")
        elif not turn.black_move:
            self.commit_turn(turn)
        else:
            self.phase = "verify"
            self.board = turn.position
            source, target = map(square_name, turn.black_move)
            self.update(f"控制器已完成 {source.upper()} → {target.upper()}。请核对实体黑棋确实到位。")

    def commit_turn(self, turn):
        self.game.history = turn.history
        self.board = turn.position
        self.pending = None
        self.source = self.target = None
        if turn.winner:
            self.phase = "end"
            self.update(f"{turn.winner}获胜。")
            play_sound_thread("win" if turn.winner == "红方" else "lost")
        else:
            self.phase = "red"
            self.clear()
            play_sound_thread("your")

    def failed(self, message):
        if not self.closed:
            if self.close_requested:
                self.root.destroy()
                return
            self.phase = "stopped"
            self.pending = None
            self.update(f"对弈中断。{message}。请核对实体棋盘后重开。")

    def secondary_action(self):
        if self.phase == "busy":
            self.cancelled.set()
            self.update("正在停止本次走棋，请等待控制器处理。")
        elif self.phase == "red":
            self.clear()
        else:
            self.close()

    def close(self):
        if self.phase == "busy":
            self.close_requested = True
            self.secondary_action()
        elif not self.closed:
            self.root.destroy()

    def on_destroy(self, event):
        if event.widget is self.root and not self.closed:
            self.closed = True
            self.cancelled.set()
            self.on_close()


def install_manual_chess(namespace):
    cls = namespace["DetecterWindow"]
    original_window = cls.window
    original_poll = cls.poll_window
    original_close = cls.close

    def window(self, root):
        original_window(self, root)
        self.manual_panel = None
        self.manual_button = ttk.Button(root, text="手动点格对弈", command=lambda: open_game(self, ManualPanel))
        self.vision_button = ttk.Button(root, text="视觉自动对弈", command=lambda: open_vision(self))

    def open_vision(self):
        from robot.vision_chess import VisionPanel
        open_game(self, VisionPanel)

    def open_game(self, panel_type):
        if not self.preview_running or self.detect_flag or self.connect_flag or self.manual_panel:
            return

        def on_close():
            panel = self.manual_panel
            self.manual_panel = None
            if self.closed:
                return
            if panel.close_requested and getattr(self, "_close_after_manual", False):
                original_close(self)
                return
            self.cameraselect.configure(state="readonly")
            self.refresh_camera.configure(state="normal")
            self.detect_button.configure(state="normal")
            self.manual_button.configure(state="normal")
            self.vision_button.configure(state="normal")

        try:
            self.manual_panel = panel_type(self, on_close)
        except Exception as error:
            namespace["LOG"].exception("打开象棋对弈失败")
            self.status.set(str(error))
            return
        self.manual_button.configure(state="disabled")
        self.vision_button.configure(state="disabled")
        self.cameraselect.configure(state="disabled")
        self.refresh_camera.configure(state="disabled")
        self.detect_button.configure(state="disabled")

    def poll(self):
        if not self.closed:
            if self.preview_running and not self.detect_flag and not self.connect_flag:
                if not self.manual_button.winfo_manager():
                    self.manual_button.grid(row=4, column=2, padx=6)
                    self.vision_button.grid(row=4, column=0, padx=6)
                active = self.manual_panel is not None
                state = "disabled" if active else "normal"
                self.manual_button.configure(state=state)
                self.vision_button.configure(state=state)
                if active:
                    self.cameraselect.configure(state="disabled")
                    self.refresh_camera.configure(state="disabled")
                    self.detect_button.configure(state="disabled")
            elif self.manual_button.winfo_manager():
                self.manual_button.grid_remove()
                self.vision_button.grid_remove()
        original_poll(self)

    def close(self):
        if self.manual_panel is not None:
            if self.manual_panel.phase == "busy":
                self._close_after_manual = True
                self.manual_panel.close()
                return
            self.manual_panel.close()
        original_close(self)

    cls.window = window
    cls.poll_window = poll
    cls.close = close

