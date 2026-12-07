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
        self.fen=None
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
        initial = "fen " + self.fen if self.fen else "startpos"
        self.send("position " + initial + (" moves " + " ".join(moves) if moves else ""))
        self.send("go movetime 700")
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
        self.fen=None
    def prepare(self, source, target):
        return self.player_move(source, target, False)

    def player_move(self, source, target, human_black):
        move = tuple(chess.parse(manual.square_name((8-x,9-y) if human_black else (x,y)))
                     for x,y in (source,target))
        after = manual.legal_move(self.history[-1], move)
        if after is None:
            raise manual.IllegalMove("走法不合法，请核对实体棋盘。")
        physical = after if human_black else after.rotate()
        if not manual.can_play(after):
            return manual.Turn(physical, (), False, self.history+(after,), "黑方" if human_black else "红方")
        return self.machine_reply(after, not human_black, self.history+(after,),
                                  [notation(source)+notation(target)])

    def prepare_black(self):
        return self.prepare_machine(True)

    def prepare_machine(self, black):
        return self.machine_reply(self.history[-1], black, self.history, [])

    def machine_reply(self, position, black, history, tokens):
        physical = position.rotate() if black else position
        if self.engine is None:
            self.engine=Engine(self.cancelled)
            self.engine.fen=self.fen
        move=self.engine.reply(self.moves+tokens)
        following=manual.legal_move(position,tuple(chess.parse(manual.square_name((8-x,9-y) if black else (x,y))) for x,y in move))
        if following is None:
            raise RuntimeError("引擎走法与当前棋局不一致，已暂停。")
        self.pending=tokens+[notation(move[0])+notation(move[1])]
        captures=manual.piece_at(physical,move[1])!="."
        winner=("" if manual.can_play(following) else "黑方" if black else "红方")
        return manual.Turn(physical,move,captures,history+(following,),winner)

    def commit(self,turn):
        self.history=turn.history;self.moves.extend(self.pending);self.pending=[]
    def close(self):
        if self.engine is not None:self.engine.close()

