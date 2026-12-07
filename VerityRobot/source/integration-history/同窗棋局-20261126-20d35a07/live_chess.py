"""Read-only Xiangqi board and turn feedback for the detection window."""
import threading
from time import monotonic
import tkinter as tk
from tkinter import ttk

from robot import chess
from robot.chess_focus import chess_observation
from robot.manual_chess import PIECES, legal_move, piece_at, square_name
from robot.snapshot_vision import LABEL_TO_PIECE, SQUARES
from robot.vision_chess import legal_plays

OPENING = chess.Position(chess.initial, 0)
SHEET = "#fcf5e6"
INK = "#2e302b"
RED = "#a02c28"
GREEN = "#007266"


def board_of(position):
    return {p: piece_at(position, p) for p in SQUARES if piece_at(position, p) != "."}


def coord(point):
    return square_name(point).upper()


def move_text(piece, source, target):
    return ("红" if piece.isupper() else "黑") + PIECES[piece] + "  " + coord(source) + " → " + coord(target)


def observe(rows):
    # Use the controller's camera-to-intersection mapping. Keep ambiguous cells visible.
    cells, conflicts = {}, set()
    outside = 0
    for row in rows:
        if int(row[4]) not in LABEL_TO_PIECE:
            continue
        point = chess_observation((row,))
        if not point:
            outside += 1
            continue
        col, rank, label = point[0]
        square = col, rank
        if square in cells:
            conflicts.add(square)
        cells[square] = LABEL_TO_PIECE[int(label)]
    for square in conflicts:
        cells.pop(square)
    return cells, conflicts, outside


class LiveGame:
    def __init__(self):
        self.cells = {}
        self.conflicts = set()
        self.outside = 0
        self.frame_time = 0
        self.previous = None
        self.stable = False
        self.phase = "opening"
        self.position = OPENING
        self.expected = board_of(OPENING)
        self.legal = ()
        self.selected = None
        self.red_move = None
        self.black_move = None
        self.turns = 0
        self.problem = ""
        self.verified = False
        self.winner = ""

    def receive(self, frame):
        cells, conflicts, outside = frame
        self.stable = frame == self.previous and not conflicts and not outside
        self.previous = frame
        self.frame_time = monotonic()
        self.cells, self.conflicts, self.outside = frame
        if self.phase == "verify" and self.stable and self.cells == self.expected:
            self.verified = True
            self.begin_red(self.position)
            if self.winner:
                self.phase = "end"

    def begin_red(self, position):
        self.position = position
        self.expected = board_of(position)
        self.legal = tuple(legal_plays(position))
        self.phase = "red"
        self.selected = None
        self.problem = ""

    def event(self, kind, data):
        if kind == "start":
            self.begin_red(data)
        elif kind == "candidate":
            source, target = data
            self.phase = "think"
            self.selected = None
            self.problem = ""
            self.red_move = source, target, self.expected.get(source, "P")
            self.black_move = None
        elif kind == "illegal":
            self.phase = "red"
            self.red_move = None
            self.problem = "这步未被棋规接受，请还原后重新落子。"
        elif kind == "plan":
            source, target, position, code = data
            self.position = position
            self.expected = board_of(position)
            self.black_move = source, target, self.expected[target]
            self.phase = "plan"
            self.turns += 1
            self.verified = False
            self.winner = "黑方获胜" if code == 2 else ""
        elif kind == "moving":
            self.phase = "moving"
        elif kind == "verify" and self.phase == "moving":
            self.phase = "verify"
            self.previous = None
            self.stable = False
        elif kind == "end":
            self.phase, self.winner = "end", data
        elif kind == "error":
            self.phase, self.problem = "error", data

    def differences(self):
        return {p for p in self.expected.keys() | self.cells.keys() if self.expected.get(p) != self.cells.get(p)}

    def lifted(self):
        if self.phase == "red" and self.stable:
            diff = self.differences()
            if len(diff) == 1:
                p = next(iter(diff))
                if p not in self.cells and self.expected.get(p, ".").isupper():
                    return p
        return None

    def summary(self, connected, located, stale):
        if self.phase == "error":
            return "走棋中断", self.problem
        if self.phase == "end":
            return "对局结束", self.winner
        if self.phase == "moving":
            return "黑方搬棋中", "请将手移开，等待机械臂返回。"
        if self.phase == "plan":
            return "轮到黑方", "黑方已选好起点和落点，正在检查搬运条件。"
        if self.phase == "think":
            return "核对红方走法", "正在核对落子并计算黑方应手。"
        if not located or stale:
            return "等待棋盘画面", "请让四角完整入镜，红方朝上。已有棋子显示上次读数。"
        if self.conflicts or self.outside:
            where = "、".join(coord(p) for p in sorted(self.conflicts)[:4])
            message = f"{where} 有重叠框。" if where else "有检测框超出棋盘。"
            return "识别有疑点", message + ("请核对开局并移开手，等提示红方走棋。" if self.phase == "opening" else "请移开手，让起点和落点都能看清。")
        if not connected:
            return "棋局预览", "选择「象棋」并点击「开始工作」后，红方先走。"
        diff = self.differences()
        if self.phase == "opening":
            if diff:
                missing = "、".join(coord(p) for p in sorted(diff, key=lambda p:(p[1],p[0]))[:4])
                return "等待确认标准开局", f"请核对 {missing} 等 {len(diff)} 个位置。开局确认后再拿子。"
            return "正在确认开局", "保持棋子静止，等待连续画面一致。"
        if self.phase == "verify":
            return "核对黑方落点", "机械臂已返回，等待相机确认走子后的盘面。"
        lifted = self.lifted()
        focus = lifted or self.selected
        if focus is not None and (lifted or not diff):
            options = sorted(coord(b) for a,b in self.legal if a == focus)
            where = "、".join(options[:4]) + (f" 等 {len(options)} 处" if len(options)>4 else "")
            name = f"{coord(focus)} 红{PIECES[self.expected[focus]]}"
            hint = f"{name}可走 {where}。放稳后移开手。" if where else f"{name}当前没有合法落点，请选择其他红棋。"
            return ("红方待落子" if lifted else "红方可走位置"), hint
        if self.problem and diff:
            return "请核对红方走法", self.problem
        if diff:
            return "等待确认红方落点", "请把红棋放稳并移开手，让起点、落点都能看清。"
        return "轮到你走红棋", "拿起红棋，放到目标交叉点，再移开手。点右侧红棋可看合法落点。"

    def marks(self):
        focus = self.lifted() or self.selected
        targets = {b for a, b in self.legal if a == focus} if self.phase == "red" else set()
        return focus, targets


class BoardPanel:
    def __init__(self, owner):
        self.owner = owner
        self.game = LiveGame()
        self.visible = False
        self.key = None
        self.pause = False
        root = owner.root
        self.stage = ttk.Frame(root)
        self.stage.grid_propagate(False)
        self.stage.rowconfigure(0, weight=1)
        self.stage.columnconfigure(0, weight=3, uniform="views")
        self.stage.columnconfigure(1, weight=2, uniform="views")
        self.camera = tk.Label(self.stage, bg="#191b1b", bd=0)
        self.camera.grid(row=0, column=0, sticky="nsew")
        side = ttk.Frame(self.stage, padding=(12, 5, 8, 4))
        side.grid(row=0, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(1, weight=1)
        header = ttk.Frame(side)
        header.grid(row=0, column=0, sticky="ew", pady=(0,4))
        ttk.Label(header, text="当前棋局", font=("Microsoft YaHei UI", 13, "bold")).pack(side="left")
        self.count = ttk.Label(header)
        self.count.pack(side="right")
        self.show_labels = False
        labels = tk.BooleanVar(master=root, value=False)
        self.labels = ttk.Checkbutton(header,text="框标签",variable=labels,
                                      command=lambda:setattr(self,"show_labels",labels.get()))
        self.labels.pack(side="right",padx=7)
        self.canvas = tk.Canvas(side, bg=SHEET, highlightthickness=0, width=1, height=1, takefocus=True)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Escape>", lambda e: self.choose(None))
        self.canvas.bind("<Key>", self.key_select)
        self.cursor = (4,3)
        self.head = ttk.Label(side, font=("Microsoft YaHei UI", 12, "bold"), foreground=GREEN)
        self.head.grid(row=2, column=0, sticky="w", pady=(6,1))
        self.hint = ttk.Label(side, justify="left", wraplength=300)
        self.hint.grid(row=3, column=0, sticky="ew")
        self.record = ttk.Label(side, justify="left", foreground="#384b4a")
        self.record.grid(row=4, column=0, sticky="w", pady=(3,0))
        side.bind("<Configure>", lambda e:self.hint.configure(wraplength=max(100,e.width-24)))
        self.stage.bind("<Configure>", self.fit)

    def show(self, yes):
        if yes == self.visible:
            return
        self.visible = yes
        root, panel = self.owner.root, self.owner.panel
        if yes:
            width = min(1040, max(640, root.winfo_screenwidth()-130))
            height = min(540, max(295, root.winfo_screenheight()-285))
            self.stage.configure(width=width, height=height)
            self.stage.grid(row=0, column=0, columnspan=3, sticky="nsew")
            root.grid_columnconfigure(1, weight=1)
            root.grid_rowconfigure(0, weight=1)
            panel.grid_remove()
            panel._board_view = self.camera
        else:
            self.stage.grid_remove()
            panel.grid(in_=root, row=0, column=1, sticky="ew")
            panel._board_view = None
            self.camera.configure(image="")
            self.camera.pyimage1 = None
            self.game = LiveGame()
            self.key = None

    def fit(self, event):
        if self.visible:
            self.camera._board_size = max(64, event.width*3//5-2), max(64,event.height-2)

    def click(self, event):
        self.canvas.focus_set()
        x,y,step = self.geometry()
        p = round((event.x-x)/step),round((event.y-y)/step)
        self.choose(p)

    def key_select(self, event):
        dxdy = {"Left":(-1,0),"Right":(1,0),"Up":(0,-1),"Down":(0,1)}
        if event.keysym in dxdy:
            x,y = self.cursor
            dx,dy = dxdy[event.keysym]
            self.cursor = min(8,max(0,x+dx)),min(9,max(0,y+dy))
            self.draw()
        elif event.keysym in ("Return","space"):
            self.choose(self.cursor)

    def choose(self, point):
        g = self.game
        g.selected = point if g.phase == "red" and g.expected.get(point, ".").isupper() else None
        self.draw()

    def geometry(self):
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        step = max(1,min((w-32)/9,(h-24)/10))
        return (w-8*step)/2,(h-9*step)/2+3,step

    def draw(self):
        c,g = self.canvas,self.game
        c.delete("all")
        left,top,step = self.geometry()
        if step < 8:
            return
        def xy(p):
            return left+p[0]*step,top+p[1]*step
        def line(a,b,**opts):
            return c.create_line(*xy(a),*xy(b),**opts)
        grid = "#a99573"
        small = ("Segoe UI",-max(9,round(step*.30)))
        for row in range(10):
            line((0,row),(8,row), fill=grid)
            x,y=xy((0,row))
            c.create_text(x-step*.70,y,text=row,fill="#635744",font=small)
        for col in range(9):
            line((col,0),(col,4),fill=grid)
            line((col,5),(col,9),fill=grid)
            if col in (0,8):
                line((col,4),(col,5),fill=grid)
            x,y=xy((col,0))
            c.create_text(x,y-step*.68,text=coord((col,0))[0],fill="#635744",font=small)
        for row in (0,7):
            line((3,row),(5,row+2),fill=grid)
            line((5,row),(3,row+2),fill=grid)
        c.create_text(*xy((4,4.5)), text="楚 河          汉 界", font=("Microsoft YaHei UI",-max(10,round(step*.38))), fill="#87775c")
        focus,targets = g.marks()
        for p,piece in g.cells.items():
            x,y = xy(p)
            r=step*.405
            color = RED if piece.isupper() else INK
            c.create_oval(x-r,y-r,x+r,y+r,fill="#fffaf0",outline=color,width=2)
            c.create_text(x,y,text=PIECES[piece],fill=color,font=("Microsoft YaHei UI",-max(10,round(step*.56)),"bold"))
        for p in targets | ({focus} if focus else set()):
            x,y = xy(p)
            r=step*(.45 if p==focus or p in g.cells else .10)
            c.create_oval(x-r,y-r,x+r,y+r,outline=GREEN,width=2,fill="" if r>step*.2 else GREEN)
        for p in g.conflicts:
            c.create_text(*xy(p),text="?", fill=RED,font=("Segoe UI",-max(12,round(step*.66)),"bold"))
        mark = g.black_move or g.red_move
        if mark and g.phase not in ("opening","error") and not focus:
            a,b,_ = mark
            x,y = xy(a)
            u,v = xy(b)
            length = max(1,((u-x)**2+(v-y)**2)**.5)
            dx,dy=(u-x)/length,(v-y)/length
            r=step*.42
            c.create_oval(x-r,y-r,x+r,y+r,outline=GREEN,width=2,dash=(3,2))
            c.create_line(x+dx*r,y+dy*r,u-dx*r,v-dy*r,fill=GREEN,width=3,arrow="last")
            c.create_rectangle(u-r,v-r,u+r,v+r,outline=GREEN,width=2)
        if c.focus_get() is c:
            x,y=xy(self.cursor)
            r=step*.48
            c.create_rectangle(x-r,y-r,x+r,y+r,outline="#526b87",dash=(2,2))

    def refresh(self):
        w,g = self.owner,self.game
        self.show(bool(w.detect_flag and w.detection_mode in (0,2)))
        if not self.visible:
            return
        stale = not g.frame_time or monotonic()-g.frame_time>4
        head,hint = g.summary(w.connect_flag,w.chess_board_ready,stale)
        if self.pause and g.phase == "moving":
            head,hint = "机械臂已暂停","请将手移出工作区域。"
        def label(move):
            return move_text(move[2],move[0],move[1]) if move else "—"
        red = label(g.red_move)
        black = label(g.black_move)
        key = (head,hint,tuple(sorted(g.cells.items())),frozenset(g.conflicts),g.marks(),red,black,g.turns,g.verified)
        if key != self.key:
            self.key = key
            self.head.configure(text=head)
            self.hint.configure(text=hint)
            self.count.configure(text=f"识别 {len(g.cells)} 子" if g.frame_time else "等待画面")
            number = g.turns + (0 if g.black_move else 1)
            self.record.configure(text=f"第 {number} 回合　{red}\n黑方应手　{black}" if g.red_move else "走棋顺序　红方先走 → 黑方应手")
            self.draw()

def attach_controller(owner, robot):
    """Forward events from this window's actual controller to the UI thread."""
    owner.live_epoch += 1
    epoch = owner.live_epoch
    panel = owner.live_board
    panel.game = LiveGame()
    panel.pause = False
    owner.live_observation = None

    def post(kind, data=None):
        def deliver(_):
            if epoch == owner.live_epoch and not owner.closed:
                panel.game.event(kind, data)
        owner.events.put((deliver, None))

    check = robot.check_start
    def check_start(coordinates):
        was_started = robot.start_flag
        ok = check(coordinates)
        if ok and not was_started:
            post("start", robot.chess_ai.hist[-1])
        return ok
    robot.check_start = check_start

    # The original black-piece check rejects every red capture because a black
    # square disappears. Accept this case only after matching the full observed
    # board to exactly one legal capture. Normal stability checks still apply.
    check_black = robot.check_some_wrong
    def check_opponent(current):
        old = robot.robot_history_set
        removed = old - current
        frame = owner.live_observation
        if len(removed) == 1 and not (current - old) and frame and not (frame[1] or frame[2]):
            target = next(iter(removed))
            position = robot.chess_ai.hist[-1]
            before = board_of(position)
            cells = frame[0]
            gone = before.keys() - cells.keys()
            if len(gone) == 1 and before.get(target, ".").islower():
                source = next(iter(gone))
                piece = before[source]
                if piece.isupper() and cells.get(target) == piece:
                    after = before.copy()
                    del after[source]
                    after[target] = piece
                    indices = tuple(chess.parse(square_name(p)) for p in (source, target))
                    if after == cells and legal_move(position, indices) is not None:
                        return True
        return check_black(current)
    robot.check_some_wrong = check_opponent

    def follow_engine(engine):
        player_down = engine.player_down
        def play(source, target):
            post("candidate", (source,target))
            captured = piece_at(engine.hist[-1], target).islower()
            answer = player_down(source,target)
            a,b,result = answer
            if captured and result != -1:
                robot.robot_history_set.discard(target)
            if result == -1:
                post("illegal")
            elif result == 1:
                post("end", "红方获胜")
            elif a is not None and b is not None:
                post("plan", (tuple(a),tuple(b),engine.hist[-1],result))
            return answer
        engine.player_down = play
    follow_engine(robot.chess_ai)

    reach = robot.is_robot_has_ik
    def reachable(point):
        ok = reach(point)
        if not ok:
            post("error", "起点或落点超出可达范围。请检查棋盘定位和棋子高度。")
        return ok
    robot.is_robot_has_ik = reachable

    locate = robot.find_real_coordinate
    def find_centers(*args):
        result = locate(*args)
        if not result[0]:
            post("error", "未找到取棋中心。请核对黑棋的起点与摆放位置。")
        return result
    robot.find_real_coordinate = find_centers

    move = robot.robot_move_to
    def transfer(*args, **kwargs):
        post("moving")
        return move(*args, **kwargs)
    robot.robot_move_to = transfer
    back = robot.robot_back
    def return_home():
        result = back()
        post("verify")
        return result
    robot.robot_back = return_home

    restart = robot.restart
    def new_game():
        old = robot.chess_ai
        result = restart()
        if old is not robot.chess_ai:
            follow_engine(robot.chess_ai)
            def clear(_):
                if epoch == owner.live_epoch:
                    panel.game = LiveGame()
            owner.events.put((clear,None))
        return result
    robot.restart = new_game


def install(namespace):
    cls = namespace["DetecterWindow"]
    window = cls.window
    poll = cls.poll_window
    register = cls.register
    disconnect = cls.disconnect_robot
    select = cls.select_mode
    loop = cls.detect_loop
    run = cls.run_yolo
    render = namespace["tk_show_img"]
    publish = cls.publish
    local = threading.local()

    def create(self, root):
        window(self, root)
        self.live_epoch = 0
        self.live_board = BoardPanel(self)

    def refresh(self):
        result = poll(self)
        if not self.closed:
            self.live_board.refresh()
        return result

    def register_robot(self, observer, topic):
        if self.detection_mode == 2 and topic == "yolo_res":
            attach_controller(self,observer)
        return register(self,observer,topic)

    def reset(self):
        self.live_epoch += 1
        self.live_board.game = LiveGame()
        self.live_board.pause = False
        self.live_board.key = None

    def leave(self):
        reset(self)
        return disconnect(self)

    def select_mode(self, *args):
        old = self.detection_mode
        result = select(self, *args)
        if old != self.detection_mode:
            reset(self)
        return result

    def detect_loop(self):
        local.preview = self
        try:
            return loop(self)
        finally:
            local.preview = None

    def run_yolo(self, frame):
        epoch = self.live_epoch
        mode = self.detection_mode
        image, rows = run(self, frame)
        if getattr(local,"preview",None) is self and mode in (0,2):
            packet = observe(rows)
            if epoch == self.live_epoch:
                self.live_observation = packet
            def receive(_):
                if epoch == self.live_epoch and self.detect_flag and not self.closed:
                    self.live_board.game.receive(packet)
            self.events.put((receive,None))
            if not self.live_board.show_labels:
                import cv2
                image = frame.copy()
                height,width = image.shape[:2]
                for x,y,w,h,kind in rows:
                    if kind not in LABEL_TO_PIECE:
                        continue
                    a = round((x-w/2)*width),round((y-h/2)*height)
                    b = round((x+w/2)*width),round((y+h/2)*height)
                    color = (91,150,235) if LABEL_TO_PIECE[kind].isupper() else (173,166,92)
                    cv2.rectangle(image,a,b,color,1,cv2.LINE_AA)
        return image,rows

    def notify(self, topic, *message):
        if topic == "safety" and self.detection_mode == 2 and message:
            epoch = self.live_epoch
            def set_pause(value):
                if epoch == self.live_epoch:
                    self.live_board.pause = value
            self.events.put((set_pause,message[0] == "pause"))
        return publish(self,topic,*message)

    def picture(panel, image):
        panel = getattr(panel, "_board_view", None) or panel
        size = getattr(panel,"_board_size",None)
        if not size or image is None:
            return render(panel,image)
        from PIL import Image,ImageTk
        import cv2
        height,width = image.shape[:2]
        factor = min(size[0]/width,size[1]/height)
        small = cv2.resize(image,(max(1,round(width*factor)),max(1,round(height*factor))),
                           interpolation=cv2.INTER_AREA if factor<=1 else cv2.INTER_LINEAR)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small,cv2.COLOR_BGR2RGB)),master=panel)
        panel.configure(image=photo)
        panel.pyimage1 = photo

    cls.window, cls.poll_window = create, refresh
    cls.register, cls.disconnect_robot = register_robot, leave
    cls.select_mode, cls.detect_loop = select_mode, detect_loop
    cls.run_yolo, cls.publish = run_yolo, notify
    namespace["tk_show_img"] = picture

