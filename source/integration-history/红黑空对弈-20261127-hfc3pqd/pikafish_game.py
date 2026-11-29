"""Use the official Pikafish UCI engine with the existing robot's validated turn format."""
from pathlib import Path
from queue import Queue,Empty
from threading import Thread
from time import monotonic
import subprocess,sys
from robot import chess,manual_chess as manual

def notation(square):
    x,y=square
    return chr(ord("i")-x)+str(y)

def square(text):
    if len(text)!=2 or text[0] not in "abcdefghi" or text[1] not in "0123456789":
        raise ValueError("引擎返回了无效坐标")
    return ord("i")-ord(text[0]),int(text[1])

class Engine:
    def __init__(self,cancelled,folder=None):
        self.cancelled=cancelled
        folder=Path(folder) if folder else Path(sys.executable).parent/"engines"/"Pikafish-2026-09-06"
        if not (folder/"pikafish.nnue").is_file():raise RuntimeError("缺少 Pikafish 评估网络，请检查安装。")
        self.lines=Queue()
        self.proc=subprocess.Popen([str(folder/"Pikafish-Windows-x86-64-universal.exe")],cwd=str(folder),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW,bufsize=1)
        def receive():
            try:
                for line in self.proc.stdout:self.lines.put(line.strip())
            finally:self.lines.put(None)
        self.thread=Thread(target=receive,daemon=True);self.thread.start()
        try:
            self.send("uci");self.wait("uciok",15)
            self.send("setoption name Threads value 2");self.send("setoption name Hash value 32")
            self.send("ucinewgame");self.send("isready");self.wait("readyok",18)
        except Exception:
            self.close();raise
    def send(self,line):
        self.proc.stdin.write(line+"\n");self.proc.stdin.flush()
    def wait(self,prefix,timeout):
        end=monotonic()+timeout
        while monotonic()<end and not self.cancelled.is_set():
            try:line=self.lines.get(timeout=.1)
            except Empty:continue
            if line is None:raise RuntimeError("Pikafish 已退出，请重新开始对局。")
            if line.split(" ",1)[0]==prefix:return line
        raise RuntimeError("对弈已停止。" if self.cancelled.is_set() else "Pikafish 应答超时。")
    def reply(self,moves):
        self.send("position startpos moves "+" ".join(moves));self.send("go movetime 700")
        fields=self.wait("bestmove",12).split()
        if len(fields)<2 or len(fields[1])!=4:raise RuntimeError("引擎没有返回可执行的走法。")
        token=fields[1]
        return square(token[:2]),square(token[2:])
    def close(self):
        try:
            if self.proc.poll() is None:
                self.send("quit")
                try:self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        except (BrokenPipeError,OSError):
            if self.proc.poll() is None:self.proc.kill();self.proc.wait()
        self.thread.join(timeout=1)
        self.proc.stdin.close();self.proc.stdout.close()

class EngineGame(manual.ManualGame):
    def __init__(self,depth,cancelled):
        super().__init__(depth);self.cancelled=cancelled;self.engine=None;self.moves=[]
    def prepare(self,source,target):
        red=manual.legal_move(self.history[-1],tuple(chess.parse(manual.square_name(p)) for p in (source,target)))
        if red is None:raise manual.IllegalMove("红方走法不合法。")
        physical=red.rotate()
        if not manual.can_play(red):
            return manual.Turn(physical,(),False,self.history+(red,),"红方")
        if self.engine is None:self.engine=Engine(self.cancelled)
        red_token=notation(source)+notation(target)
        move=self.engine.reply(self.moves+[red_token])
        black=manual.legal_move(red,tuple(chess.parse(manual.square_name((8-x,9-y))) for x,y in move))
        if black is None:raise RuntimeError("引擎走法与当前棋局不一致，已暂停。")
        self.pending=[red_token,notation(move[0])+notation(move[1])]
        return manual.Turn(physical,move,manual.piece_at(physical,move[1]).isupper(),self.history+(red,black),"" if manual.can_play(black) else "黑方")
    def commit(self,turn):
        self.history=turn.history;self.moves.extend(self.pending);self.pending=[]
    def close(self):
        if self.engine is not None:self.engine.close()

