"""Display the confirmed Xiangqi position in the original detection window."""
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
from robot import chess, manual_chess as manual
from robot.fixed_turns import ConfirmedSession, FrameFeed
from robot.manual_chess import PIECES, square_name
from robot.vision_chess import legal_plays, opening_positions
from robot.snapshot_vision import board_transform, locate_board, rectify

OPENING = chess.Position(chess.initial,0)
SHEET = "#fcf5e6"
INK = "#2e302b"
RED = "#a02c28"
GREEN = "#007266"


def coord(point):
    return square_name(point).upper()


def move_text(piece, source, target):
    return ("红" if piece.isupper() else "黑") + PIECES[piece] + "  " + coord(source) + " → " + coord(target)


class LiveGame:
    def __init__(self):
        self.cells = opening_positions(OPENING)
        self.phase = "opening"
        self.hint = ""
        self.legal = ()
        self.selected = self.lift = None
        self.red_move = self.black_move = None
        self.turns = 0
        self.confirmed = False
        self.retry = False

    def event(self, kind, data):
        if kind == "notice":
            self.hint, action = data
            if action == "retry":
                self.retry = True
        elif kind == "lift":
            self.lift = data
        elif kind == "ready":
            self.cells = opening_positions(data)
            self.legal = legal_plays(data)
            self.phase = "red"
            self.hint = "请走红棋，放稳后移开手。"
            self.selected = self.lift = None
            self.confirmed = True
            self.retry = False
        elif kind == "red":
            (a,b), position = data
            self.red_move = a,b,self.cells[a]
            self.black_move = None
            self.cells = opening_positions(position)
            self.turns += 1
            self.phase, self.hint = "think","已记下红方走法，正在计算黑方应手。"
            self.selected = self.lift = None
        elif kind == "black":
            (a,b), position = data
            self.black_move = a,b,manual.piece_at(position,a)
            self.phase, self.hint = "black","等待取棋中心确认，请将手移开。"
        elif kind == "verify":
            self.phase,self.hint = "verify","请等相机核对黑棋的起点和落点。"
        elif kind in ("end","error"):
            self.phase,self.hint = kind,data
            self.selected = self.lift = None
            self.retry = False

    def marks(self):
        point = self.lift or self.selected
        targets = {b for a,b in self.legal if a==point} if self.phase=="red" else set()
        return point,targets

    def summary(self, connected, located):
        if self.phase=="opening":
            if not located:
                return "等待棋盘定位","请让四角完整入镜，按右图摆好棋子，红方在上。"
            if not connected:
                return "标准开局预览","摆好棋盘，选择「象棋」，点击「开始工作」。"
            return "请确认标准开局","摆好实体棋盘，点「确认标准开局」后，相机会核对全部 90 个位置。"
        if self.phase=="red":
            if "棋盘位置变化" in self.hint:
                return "等待棋盘归位",self.hint
            point,targets = self.marks()
            if point is not None:
                names = sorted(coord(p) for p in targets)
                dest = "、".join(names[:5]) + (f" 等 {len(names)} 处" if len(names)>5 else "")
                desc = f"{coord(point)} 红{PIECES[self.cells[point]]}"
                return ("红方待落子" if self.lift else "红方可走位置"), (f"{desc}可走 {dest}。" if dest else f"{desc}当前没有合法落点。")
        titles = {"starting":"正在记下开局","red":"轮到你走红棋","think":"红方走法已确认","black":"轮到机械臂走黑棋",
                  "verify":"正在核对黑方落点","error":"对弈已暂停","end":"对局结束","stopping":"正在退出对弈"}
        return titles[self.phase],self.hint



class BoardPanel:
    def __init__(self, owner):
        self.owner = owner
        self.game = LiveGame()
        self.visible = False
        self.key = None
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
        self.title = ttk.Label(header, text="标准开局", font=("Microsoft YaHei UI", 13, "bold"))
        self.title.pack(side="left")
        self.count = ttk.Label(header)
        self.count.pack(side="right")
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
        self.button = ttk.Button(side,text="确认标准开局",command=self.action)
        self.button.grid(row=5,column=0,sticky="w",pady=(4,0))
        self.button.grid_remove()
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
        g.selected = point if g.phase == "red" and g.cells.get(point, ".").isupper() else None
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



    def action(self):
        w,g = self.owner,self.game
        if not w.connect_flag or not getattr(w,"confirmed_link",False):
            return
        if g.retry and w.board_job:
            g.retry = False
            w.board_job[1].set()
            return
        if w.board_job is not None or g.phase not in ("opening","error","end") or not w.chess_board_ready:
            return
        if g.confirmed and g.phase in ("error","end"):
            self.game = LiveGame()
            self.refresh()
            return
        epoch = w.live_epoch
        self.game = g = LiveGame()
        g.phase,g.hint = "starting","请移开手，全盘模型正在核对 90 个交叉点。"
        cancelled, recheck = threading.Event(),threading.Event()
        w.board_job = cancelled,recheck
        last_lift = [object()]

        def emit(kind, data):
            if kind=="lift":
                if last_lift[0]==data:
                    return
                last_lift[0]=data
            def deliver(_):
                if w.live_epoch==epoch and not w.closed and not cancelled.is_set():
                    self.game.event(kind,data)
            w.events.put((deliver,None))

        def run():
            try:
                ConfirmedSession(w,cancelled,recheck,emit).run()
                return ""
            except Exception as error:
                return str(error)

        def finished(message):
            if w.board_job is None or w.board_job[0] is not cancelled:
                return
            w.board_job = None
            if w.board_close_after:
                w.close()
            elif w.board_leaving:
                w.board_finish_leave()
            elif w.live_epoch==epoch and not w.closed:
                if message:
                    self.game.event("error",message)
        w.background(run,finished,finished)
        self.refresh()

    def refresh(self):
        w,g = self.owner,self.game
        self.show(bool(w.detect_flag and w.detection_mode in (0,2)))
        if not self.visible:
            return
        head,hint = g.summary(w.connect_flag,w.chess_board_ready)
        def label(move):
            return move_text(move[2],move[0],move[1]) if move else "—"
        text = "重新核对落点" if g.retry else "确认标准开局"
        if g.phase in ("error","end"):
            text = "重新摆棋" if g.confirmed else "重拍开局"
        show_action = w.connect_flag and (g.retry or g.phase in ("opening","error","end"))
        enabled = g.retry or (w.board_job is None and w.chess_board_ready)
        key = (head,hint,tuple(g.cells.items()),g.marks(),g.red_move,g.black_move,g.turns,g.confirmed,text,show_action,enabled)
        if self.key==key:
            return
        self.key = key
        self.head.configure(text=head)
        self.hint.configure(text=hint)
        self.title.configure(text="当前棋局" if g.confirmed else "标准开局")
        self.count.configure(text=f"已确认 {len(g.cells)} 子" if g.confirmed else "摆棋参考")
        self.button.configure(text=text,state="normal" if enabled else "disabled")
        if show_action:
            self.button.grid()
        else:
            self.button.grid_remove()
        self.record.configure(text=(f"第 {g.turns} 回合　{label(g.red_move)}\n黑方应手　{label(g.black_move)}"
                                    if g.red_move else "走棋顺序　红方先走 → 黑方应手"))
        if w.confirmed_link and not w.board_leaving:
            status = ("已连接机械臂控制服务，请核对标准开局。" if g.phase=="opening" else
                      "全盘模型正在监看对局，右侧显示已确认棋局。" if g.confirmed else "正在核对开局画面。")
            if g.phase=="error":
                status = "本局已暂停，请查看棋盘下方提示。"
            w.status.set(status)
        self.draw()


def install(namespace):
    cls = namespace["DetecterWindow"]
    create_window, poll, old_loop, old_yolo = cls.window,cls.poll_window,cls.detect_loop,cls.run_yolo
    old_connect,old_disconnect,old_select,old_close = cls.connect_robot,cls.disconnect_robot,cls.select_mode,cls.close
    original_finder,render = namespace["ChessFocusFinder"],namespace["tk_show_img"]
    current = threading.local()

    class Finder(original_finder):
        def find_focus(self, image, **options):
            owner = getattr(current,"window",None)
            if owner is None or owner.detection_mode not in (0,2):
                return super().find_focus(image,**options)
            view = owner.board_reference
            if view is not None:
                # Use the opening geometry for the preview. The session checks the
                # stationary board features independently before accepting a move.
                owner.board_feed.put(image,view.corners)
                return view.snapshot(image),True
            result,found = super().find_focus(image,**options)
            pose = self.corners.copy() if found and self.corners is not None else None
            if pose is None:
                candidate = locate_board(image)
                if candidate is None:
                    from robot.game_board import Locator
                    from robot.game_read import shell_from_grid
                    if not hasattr(self,"owner_locator"):self.owner_locator=Locator()
                    candidate=shell_from_grid(image,self.owner_locator)
                past = getattr(self,"alternative",None)
                close = candidate is not None and past is not None and np.max(np.linalg.norm(candidate-past,axis=1))<3
                self.repeats = self.repeats+1 if close else 1
                self.alternative = candidate
                if candidate is not None and self.repeats>=3:
                    pose = candidate
                    result = rectify(image,board_transform(pose))
            owner.board_feed.put(image,pose)
            return result,pose is not None

    def window(self, root):
        create_window(self,root)
        self.live_epoch = 0
        self.board_job = None
        self.board_reference = None
        self.confirmed_link = self.board_leaving = self.board_close_after = False
        self.board_feed = FrameFeed(self)
        self.live_board = BoardPanel(self)
        self.board_finish_leave = lambda:finish_leave(self)

    def refresh(self):
        result = poll(self)
        if not self.closed:
            self.live_board.refresh()
        return result

    def select(self,*args):
        mode = self.detection_mode
        result = old_select(self,*args)
        if mode != self.detection_mode:
            self.live_epoch += 1
            self.board_feed.invalidate()
            self.live_board.game = LiveGame()
        return result

    def connect(self,mode):
        if mode != 2:
            return old_connect(self,mode)
        if self.board_job is not None or self.connect_flag:
            return False
        # Check the usual local control service. The existing checked motion plan
        # opens its own connection only after the red move has been verified.
        check = manual.ManualRobot()
        try:
            if check.connect_robot()!=0:
                return False
        finally:
            check.close()
        self.live_epoch += 1
        self.confirmed_link = self.connect_flag = True
        self.robot_master = None
        self.live_board.game = LiveGame()
        for widget in (self.chess_think_depth_scale,self.chess_think_depth_label,self.radio_button_gobang,
                       self.radio_button_chess,self.radio_button_grab):
            widget.grid_remove()
        return True

    def finish_leave(self):
        self.live_epoch += 1
        self.board_leaving = self.confirmed_link = self.connect_flag = False
        self.board_reference = None
        self.board_feed.invalidate()
        self.live_board.game = LiveGame()
        self.connect_button.configure(state="normal",text="开始工作")
        if self.detect_flag and not self.closed:
            for widget in (self.chess_think_depth_scale,self.chess_think_depth_label,self.radio_button_gobang,
                           self.radio_button_chess,self.radio_button_grab):
                widget.grid()
            self.status.set("已退出本局，可重新选择模式。")

    def leave(self):
        if not self.confirmed_link:
            return old_disconnect(self)
        if self.board_job is None:
            finish_leave(self)
        else:
            self.live_epoch += 1
            self.board_leaving = True
            self.board_job[0].set()
            self.board_job[1].set()
            self.live_board.game.phase,self.live_board.game.hint = "stopping","正在停止本次走棋。"
            self.connect_button.configure(state="disabled")

    def close(self):
        if self.board_job:
            self.board_close_after = True
            leave(self)
            return
        if self.confirmed_link:
            finish_leave(self)
        return old_close(self)

    def loop(self):
        current.window = self
        try:
            return old_loop(self)
        finally:
            current.window = None

    def yolo(self,frame):
        if getattr(current,"window",None) is self and self.detection_mode in (0,2):
            return frame,()
        return old_yolo(self,frame)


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

    cls.window,cls.poll_window,cls.detect_loop,cls.run_yolo = window,refresh,loop,yolo
    cls.connect_robot,cls.disconnect_robot,cls.select_mode,cls.close = connect,leave,select,close
    namespace["ChessFocusFinder"],namespace["tk_show_img"] = Finder,picture
