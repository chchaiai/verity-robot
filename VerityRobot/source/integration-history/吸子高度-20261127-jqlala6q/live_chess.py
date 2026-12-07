"""Display the confirmed Xiangqi position in the original detection window."""
import threading
import time
import cv2
import tkinter as tk
from tkinter import ttk
import numpy as np
from robot import chess, manual_chess as manual
from robot.fixed_turns import ConfirmedSession, FrameFeed
from robot.pickup_height import HeightControl, PickupHeight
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
        self.coordinates = {}

    def event(self, kind, data):
        if kind == "coordinates":
            self.coordinates = data
        elif kind == "notice":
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
                return "等待棋盘入镜","红方朝画面上方，四角完整入镜。"
            if not connected:
                return "标准开局","摆好棋子，点「开始对弈」。"
            return "标准开局","相机正在核对红子、黑子和空点。"
        if self.phase=="red":
            if "棋盘位置变化" in self.hint:
                return "等待棋盘归位",self.hint
            point,targets = self.marks()
            if point is not None and self.cells.get(point,".").isupper():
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
        left=ttk.Frame(self.stage,padding=(10,6));left.grid(row=0,column=0,sticky="nsew")
        left.columnconfigure(0,weight=1);left.rowconfigure(1,weight=1)
        bar=ttk.Frame(left);bar.grid(row=0,column=0,sticky="ew",pady=(0,6))
        ttk.Label(bar,text="相机",font=("Microsoft YaHei UI",13,"bold")).pack(side="left")
        self.selector=ttk.Combobox(bar,width=21,state="readonly");self.selector.pack(side="left",padx=7)
        self.selector.bind("<<ComboboxSelected>>",lambda _:owner.pick_camera(self.selector.get()))
        self.refresh_cam=ttk.Button(bar,text="刷新相机",command=lambda:owner.reload_camera());self.refresh_cam.pack(side="left")
        self.camera = tk.Label(left, bg="#191b1b", bd=0,text="等待相机画面",fg="#d9dfdb")
        self.camera.grid(row=1, column=0, sticky="nsew");self.camera._game_owner=owner
        side = ttk.Frame(self.stage, padding=(12, 5, 8, 4))
        side.grid(row=0, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(1, weight=1)
        header = ttk.Frame(side)
        header.grid(row=0, column=0, sticky="ew", pady=(0,4))
        self.title = ttk.Label(header, text="模拟棋盘", font=("Microsoft YaHei UI", 13, "bold"))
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
        self.button = ttk.Button(side,text="开始对弈",command=self.action)
        self.button.grid(row=5,column=0,sticky="w",pady=(4,0))
        self.button.grid_remove()
        self.stop=ttk.Button(side,text="结束对弈",command=lambda:owner.disconnect_robot())
        self.stop.grid(row=5,column=0,sticky="e",pady=(4,0));self.stop.grid_remove()
        self.pickup_height = PickupHeight(manual.robot_master.ROOT)
        self.height_control = HeightControl(side, self.pickup_height)
        self.height_control.button.grid(row=6, column=0, sticky="w", pady=(4,0))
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
        g.selected = point if point is not None and 0<=point[0]<9 and 0<=point[1]<10 else None
        self.key=None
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
        if not w.connect_flag:
            if not w.chess_board_ready:return
            if not w.connect_robot(2):
                w.game_message="请先在主程序连接机械臂，再点「开始对弈」。";return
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
        g.phase,g.hint = "starting","请移开手，正在核对 90 点的红、黑、空状态。"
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
        w,g=self.owner,self.game
        for widget in w.root.grid_slaves():
            if widget is not self.stage:widget.grid_remove()
        choices=tuple(getattr(w,"_camera_choices",{}))
        if tuple(self.selector.cget("values"))!=choices:self.selector.configure(values=choices)
        if w.camera_label_now:self.selector.set(w.camera_label_now)
        self.selector.configure(state="disabled" if w.board_job else "readonly")
        self.refresh_cam.configure(state="disabled" if w.board_job else "normal")
        head,hint=g.summary(w.connect_flag,w.chess_board_ready)
        if w.game_message:hint=w.game_message
        elif g.phase=="opening" and not w.detect_flag:hint=w.status.get()
        elif g.phase=="opening" and w.opening_hint:hint=w.opening_hint
        text="重新核对落点" if g.retry else "重新摆棋" if g.phase in ("error","end") else "开始对弈"
        enabled=g.retry or (w.board_job is None and w.chess_board_ready)
        selected=g.lift or g.selected
        positions=g.coordinates if g.confirmed else w.preview_points
        if selected is not None and selected in positions:
            pt,xyz,measured=positions[selected]
            kind=g.cells.get(selected,".")
            what=("红" if kind.isupper() else "黑")+PIECES[kind] if kind!="." else "空点"
            if not g.confirmed:what=("空点","红子","黑子")[w.preview_states.get(selected,0)]
            detail=f"{coord(selected)}　{what}　{'棋心' if measured else '交点'} ({pt[0]:.0f}, {pt[1]:.0f}) px\n机械臂 ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) mm"
        elif g.red_move:
            detail=move_text(g.red_move[2],*g.red_move[:2])
            if g.black_move:detail+="　／　"+move_text(g.black_move[2],*g.black_move[:2])
        else:detail="点选交叉点可查看相机和机械臂坐标。"
        visible=g.retry or w.board_job is None
        key=(head,hint,text,enabled,visible,bool(w.connect_flag),detail,g.phase,len(g.cells),g.red_move,g.black_move,selected,g.turns,w.preview_count)
        if key==self.key:return
        self.key=key
        self.head.configure(text=head);self.hint.configure(text=hint);self.record.configure(text=detail)
        self.count.configure(text=(f"第 {g.turns} 回合 · {len(g.cells)} 子" if g.confirmed else w.preview_count))
        self.button.configure(text=text,state="normal" if enabled else "disabled")
        self.button.grid() if visible else self.button.grid_remove()
        self.stop.grid() if w.connect_flag else self.stop.grid_remove()
        self.draw()

def install(namespace):
    cls=namespace["DetecterWindow"]
    original_window,old_poll,old_close=cls.window,cls.poll_window,cls.close
    original_render=namespace["tk_show_img"]
    def window(self,root):
        original_window(self,root)
        self.live_epoch=0;self.board_job=None;self.board_reference=None
        self.confirmed_link=self.board_leaving=self.board_close_after=False
        self.board_feed=FrameFeed(self);self.game_message="";self.camera_label_now=""
        self.preview_points={};self.preview_states={};self.preview_count="";self.opening_hint="";self.opening_camera=False
        self.preview_epoch=0;self.auto_tried=set();self.model_requested=False
        self.live_board=BoardPanel(self);self.game_mode.set(2);self.detection_mode=2
        root.title("Verity Robot · 象棋对弈")
        root.minsize(730,470);root.geometry(f"{min(1140,root.winfo_screenwidth()-45)}x{min(690,root.winfo_screenheight()-90)}")
        self.live_board.show(True)
        self.board_finish_leave=lambda:finish_leave(self)
        self.live_board.refresh()
        root.after(80,lambda:boot(self))
    def boot(self):
        if self.closed:return
        if self.self_yolo is None and not self.model_requested:
            self.model_requested=True
            self.inp1.delete(0,"end");self.inp1.insert(0,"cpu")
            self.load_model()
    def reload_camera(self):
        if self.board_job:return
        self.game_message="";self.auto_tried.clear()
        if self.self_yolo is None:
            self.model_requested=False;boot(self)
        else:self.refresh_cameras()
    def pick_camera(self,label):
        if self.closed or self.board_job or self.opening_camera:return
        choice=getattr(self,"_camera_choices",{}).get(label)
        if choice is None:return
        self.preview_epoch+=1;self.detect_flag=False;self.chess_board_ready=False;self.preview_points={};self.preview_count=""
        self.preview_states={};self.opening_hint=""
        self.board_feed.invalidate();self.auto_tried.add(label);self.camera_label_now=label
        self.opening_camera=True;self.game_message=""
        self.cameraselect.set(label);self.open_camera(choice)
    def refresh(self):
        # The camera widget loader and the hand detector keep their original background jobs.
        result=old_poll(self)
        if self.closed:return result
        if self.opening_camera and (self.preview_running or str(self.refresh_camera.cget("state"))=="normal"):
            self.opening_camera=False
        choices=getattr(self,"_camera_choices",{})
        if self.self_yolo is not None and not self.capture and not self.opening_camera and not self.auto_tried and choices:
            real=[k for k,v in choices.items() if not v.virtual]
            best=next((k for k in real if "lrcp" in k.lower()),None)
            if best or len(real)==1:self.pick_camera(best or real[0])
        if self.preview_running and self.capture is not None and not self.detect_flag:
            self.preview_running=False;self.detect_flag=True
            epoch=self.preview_epoch
            def failed(message):
                if epoch==self.preview_epoch and not self.closed:
                    self.game_message=message;self.detect_flag=False;self.chess_board_ready=False
                    if self.board_job:self.disconnect_robot()
            self.background(lambda:camera_loop(self,epoch),None,failed)
        self.live_board.refresh()
        return result
    def camera_loop(self,epoch):
        from robot.game_board import Locator
        from robot.game_read import cells_from
        from robot.colour_read import ColourReader,stable_opening,preview_read,colours,same_camera_pose
        standard=colours(cells_from(opening_positions(OPENING)))
        from robot.snapshot_vision import grid_point,transform_points
        locator=Locator();reader=ColourReader();arm=manual.ManualRobot()
        previous=reference=cached=None;last_scan=last_read=0.;last_small=None;recent=[]
        try:
            while not self.closed and self.detect_flag and self.preview_epoch==epoch:
                raw=self.get_video_frame()
                if self.preview_epoch!=epoch or self.closed:return
                now=time.monotonic();view=self.board_reference
                self.latest_preview=raw
                if view is not None:
                    pose=view.corners
                else:
                    small=cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY),(48,36)).astype(np.float32)
                    if last_small is not None and np.abs(small-last_small).mean()>6:
                        cached=None;previous=None;last_scan=0;recent=[]
                    last_small=small
                    if not recent or not np.array_equal(raw,recent[-1]):
                        recent=(recent+[raw])[-3:]
                    if len(recent)==3 and (self.board_job is None or cached is None) and now-last_scan>(4.0 if cached is not None else .16):
                        if previous is not None and reference is not None and same_camera_pose(reference,raw,previous):
                            cached=previous
                        else:
                            previous=stable_opening(recent,locator,reader,standard)
                            reference=raw.copy() if previous is not None else None
                            cached=previous
                        last_scan=now
                    pose=cached
                self.board_feed.put(raw,pose);self.chess_board_ready=pose is not None
                if pose is not None and self.board_job is None and now-last_read>.8:
                    mat=np.linalg.inv(board_transform(pose))
                    squares=[(x,y) for y in range(10) for x in range(9)]
                    pts=transform_points(mat,[grid_point(p) for p in squares])
                    q,vis=preview_read(reader,recent,pts[[0,8,89,81]])
                    self.preview_points={p:(pt,arm.square_xyz(p),False) for p,pt in zip(squares,pts)}
                    states=q.argmax(1);self.preview_states=dict(zip(squares,map(int,states)))
                    self.preview_count=f"红 {sum(states==1)} · 黑 {sum(states==2)}" if vis.all() else "棋盘边缘未入镜"
                    different=[coord(squares[j]) for j in np.flatnonzero(states!=standard)]
                    self.opening_hint=("开局待核对格位　"+"、".join(different[:8]) if different else "90 点与标准开局相符。点「开始对弈」执红先行。")
                    last_read=now
                elif pose is None and self.board_job is None:
                    self.preview_points={};self.preview_states={};self.preview_count="";self.opening_hint=""
                self.latest_preview=raw
                time.sleep(.025)
        finally:arm.close()
    def connect(self,mode):
        if mode!=2 or self.board_job or self.connect_flag:return False
        link=manual.ManualRobot()
        try:
            if link.connect_robot()!=0:return False
        finally:link.close()
        self.game_message="";self.live_epoch+=1;self.confirmed_link=self.connect_flag=True
        self.robot_master=None;return True
    def finish_leave(self):
        self.live_epoch+=1;self.board_leaving=self.confirmed_link=self.connect_flag=False
        self.board_reference=None;self.board_feed.invalidate();self.live_board.game=LiveGame()
        self.game_message=""
    def leave(self):
        if self.board_job:
            self.board_leaving=True;self.board_job[0].set();self.board_job[1].set()
            self.live_board.game.phase="stopping"
        else:finish_leave(self)
    def close(self):
        if self.board_job:
            self.board_close_after=True;leave(self);return
        finish_leave(self);return old_close(self)
    def picture(panel,image):
        target=getattr(panel,"_board_view",None)
        if target is None:return original_render(panel,image)
        if image is None:return
        from PIL import Image,ImageTk
        h,w=image.shape[:2];ratio=min(max(1,target.winfo_width())/w,max(1,target.winfo_height())/h)
        frame=cv2.resize(image,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
        owner=target._game_owner;g=owner.live_board.game
        for p,(pixel,_,measured) in (g.coordinates if g.confirmed else owner.preview_points).items():
            if p!=g.selected and (p not in g.cells if g.confirmed else not owner.preview_states.get(p)):continue
            xy=tuple(round(float(a)*ratio) for a in pixel)
            cv2.circle(frame,xy,7 if p==g.selected else 3,(225,235,50) if p==g.selected else (120,221,200),1,cv2.LINE_AA)
        ph=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),master=target)
        target.configure(image=ph,text="");target.pyimage1=ph
    cls.window=window;cls.poll_window=refresh;cls.connect_robot=connect;cls.disconnect_robot=leave;cls.close=close
    cls.pick_camera=pick_camera;cls.reload_camera=reload_camera
    namespace["tk_show_img"]=picture

