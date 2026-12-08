"""Offline hover acceptance using the shipped client and controller command parser."""
from pathlib import Path
from threading import Event,Lock,RLock,Thread
from types import SimpleNamespace as NS
import logging
import socket
import tkinter.messagebox as dialogs

from robot import full_game as game,vacuum_control as vacuum
from robot.arm_control import Control
from robot.chess_transfer import Settings

def check(root):
    calls=[]; probes=[]; confirmations=[]
    class Arm:
        def do_command(self,m):raise AssertionError(m)
        def require_motion(self):
            if self.cancel_motion.is_set() or self.stop_pending.is_set() or not self.link_ready: raise RuntimeError("stopped")
        def current_calibration_position(self):return self.last_cartesian_point,(0,0,0)
        def motion_pending(self):return self.pending
        def motion_wait(self,t):pass
        def fail_link(self,error): self.link_ready=False;self.control.stop()
        def pause(self):self.cancel_motion.set();self.control.stop()
        def resolve_pose(self,p):return p
    def execute(a,route):
        assert not a.pending
        a.pending=True
        try:
            a.require_motion()
            calls.append((a.control.task,a.control.state,len(route)))
            a.last_cartesian_point=tuple(route[-1][1:])
        finally:a.pending=False
    vacuum.install_checked_plan(dict(ROOT=root,prepare_plan=lambda *args:None,load_limits=lambda _:[],
        INIT_ENGINE=1500,ENGINE_NUM=3),Arm,execute)
    a=Arm();a.cancel_motion=Event();a.stop_pending=Event();a.action_lock=Lock();a.wire_lock=RLock()
    a.last_cartesian_point=(70.,120.,55.);a.pending=False;a.connecting=a.link_ready=True
    a.serial=NS(check_link=lambda:probes.append(True) or "board / fw / ON")
    a.surface=True;a.point_ready=False;a.connection=None
    a.control=Control(a,root,logging.getLogger("test"))
    a.control.lease=NS(claim=lambda:None)
    workers=[];commands=[]
    class Peer:
        def connect_robot(self):
            self.client,server=socket.socketpair();self.responses=self.client.makefile("rb")
            def serve():
                with server,server.makefile("rb") as incoming:
                    for line in incoming:
                        m=line.decode().strip().partition(" @audit=")[0];commands.append(m)
                        if m=="pause":
                            a.pause();continue
                        try:
                            with a.action_lock:
                                a.connection=server
                                label=" ".join(m.split()[:2]);request=next((v[3:] for v in m.split() if v.startswith("id=")),None)
                                a.control.run("LOCATING",label,lambda:a.do_command(m),task_id=request)
                                a.require_motion()
                            reply="done"
                        except Exception as e:reply="error:"+str(e)
                        server.sendall((reply+"\n").encode())
            worker=Thread(target=serve);worker.start();workers.append(worker)
            return 0
        def send_line(self,m):self.client.sendall((m+"\n").encode())
        def close(self):self.client.close();self.responses.close()
    original=game.manual.ManualRobot;old_ask=dialogs.askyesno;old_heights=Settings.heights
    game.manual.ManualRobot=Peer;dialogs.askyesno=lambda *args,**kw:confirmations.append(args[0]) or True
    Settings.heights=lambda _: (18.,18.)
    owner=NS(board_reference=None,closed=False,root=None,events=NS(put=lambda pair:pair[0](pair[1])))
    s=object.__new__(game.InstructionSession);s.window=NS(owner=owner);s.cancelled=Event()
    s.require_board=s.check_running=lambda:None;s.camera_problem=lambda:"";s.emit=lambda *args:None
    s.view=None;s.fresh_after=lambda frames:frames[-1]
    obstructed=False
    def observe(**kw):
        nonlocal obstructed
        if obstructed:
            obstructed=False
            raise game.VisionUncertain("请核对这些格的棋子或遮挡：A5")
        return object(),{}
    s.observe_board=observe
    from robot import live_chess
    owner.board_job=None;owner.board_config_busy=False;owner.chess_board_ready=True;owner.connect_flag=True
    owner.live_epoch=1;owner.board_close_after=False;owner.board_leaving=False
    panel=object.__new__(live_chess.BoardPanel);panel.owner=owner;panel.game=live_chess.LiveGame()
    panel.motion_revision=0;panel.mapping_issue=lambda:"";panel.refresh=lambda:None
    backend=live_chess.InstructionSession
    live_chess.InstructionSession=lambda *args:s
    def background(run,finished,failed):
        result=[]
        worker=Thread(target=lambda:result.append(run()));worker.start();worker.join(8)
        assert not worker.is_alive()
        finished(result[0])
    owner.background=background
    def ready(message):
        assert not message,message
        assert owner.board_job is None and not panel.instruction_running and panel.game.phase=="opening"
    try:
        for i in range(20):
            obstructed=i==1
            panel.action((None,False,False,{}),retest=((0,5+i%3),(130.+i%3,10.+19*(i%3),32.),ready))
            workers[-1].join(2)
            assert not workers[-1].is_alive() and a.control.owner is None and a.control.state=="IDLE"
            assert not a.pending and not a.action_lock.locked()
        assert confirmations.count("悬停前现场确认")==1 and confirmations.count("复测视野受阻")==1 and len(probes)==21 and len(calls)==21
        assert sum(m.startswith("chess verify ") for m in commands)==20
        assert not any("park" in m for m in commands)
        def reject(fn):
            try:fn()
            except (OSError,RuntimeError,ValueError):return
            raise AssertionError("unsafe action accepted")
        group=" group="+owner.hover_group
        cmd="chess verify 130 10 32"+group+" track"
        a.pending=True;reject(lambda:a.do_command(cmd));a.pending=False
        a._vacuum_output=a.serial;reject(lambda:a.do_command(cmd));a._vacuum_output=None
        a._vacuum_revision=1;reject(lambda:a.do_command(cmd))
        s.retest((0,5),(130.,10.,32.));assert confirmations.count("悬停前现场确认")==2
        a.pause();reject(lambda:a.do_command(cmd));assert a.control.owner is None
        a.cancel_motion.clear();reject(lambda:a.do_command(cmd))
        s.retest((0,5),(130.,10.,32.));assert confirmations.count("悬停前现场确认")==3
        def offline():raise OSError("no board response")
        a.serial.check_link=offline
        before=len(calls);reject(lambda:a.do_command(cmd));assert len(calls)==before and not a.link_ready
        a.link_ready=True
        entered,finish=Event(),Event()
        def interrupted():
            entered.set()
            assert finish.wait(3)
            a.require_motion()
        failure=[]
        def active_task():
            try:a.control.run("LOCATING","interrupt test",interrupted)
            except RuntimeError as error:failure.append(str(error))
        worker=Thread(target=active_task);worker.start()
        assert entered.wait(3)
        reject(lambda:a.control.run("LOCATING","concurrent",lambda:None))
        a.pause();finish.set();worker.join(3)
        assert not worker.is_alive() and failure and a.control.owner is None and a.cancel_motion.is_set()

        return dict(consecutive_hovers=20,park_commands=0,clearance_routes=1,operator_checks_in_series=1,
                    task_release_checks=20,queue_release_checks=20,stop_blocks=True,active_stop_and_overlap=True,usb_failure_blocks=True,
                    vacuum_change_invalidates=True,physical_motion_commands=0)
    finally:
        live_chess.InstructionSession=backend
        game.manual.ManualRobot=original;dialogs.askyesno=old_ask;Settings.heights=old_heights
        for w in workers:w.join(2)

