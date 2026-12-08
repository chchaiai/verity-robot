"""Runs inside an isolated copy of the installed frozen runtime with a recording port."""
import json
import os
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
import traceback

def check():
    import tkinter.messagebox as dialogs
    from robot import window_robot as module
    from robot.arm_control import ServiceLease
    from robot.board_mapping import BoardMappingStore
    from robot.calibration_points import load_targets
    from robot.chess_board import locator_midpoints
    from robot.chess_transfer import Settings
    from robot import vacuum_control as vacuum

    root = Path(module.ROOT).resolve()
    assert root == Path(os.environ["XQ_QA"]).resolve() / "main" / "robot"
    mode = os.environ["XQ_MODE"]
    if mode == "lease":
        try:
            ServiceLease().claim()
        except RuntimeError:
            return {"second_process_blocked":True}
        raise AssertionError("second process obtained lease")
    if mode == "game":
        from robot.pikafish_game import EngineGame
        from robot.full_game import ConfirmedSession, player_plays
        game=EngineGame(3,Event())
        session=object.__new__(ConfirmedSession)
        session.settings=Settings(root)
        session.board=BoardMappingStore(root).load()
        session.game=game
        session.human_black=False
        try:
            for i in range(2):
                move=next(iter(player_plays(game.history[-1],False)))
                turn=game.prepare(*move)
                game.commit(turn)
                session.checkpoint(game.history[-1])
                saved=session.settings.pending()
                assert saved["confirmed"] and len(saved["tokens"])==2*(i+1)
            return {"plies":len(game.moves),"positions":len(game.history)}
        finally:
            game.close()
    if mode == "checkpoint":
        from robot.full_game import ConfirmedSession, physical_position
        from robot import chess
        from robot.pikafish_game import EngineGame
        data=Settings(root).pending()
        session=object.__new__(ConfirmedSession)
        session.settings=Settings(root)
        session.human_black=data["human_black"]
        session.board=BoardMappingStore(root).load()
        session.game=SimpleNamespace(history=tuple(chess.Position(*p) for p in data["history"]),
                                     moves=data["tokens"],fen=data["fen"])
        session.checkpoint(physical_position(session.game.history[-1],session.human_black))
        saved=Settings(root).pending()
        assert saved["confirmed"] and saved["before"]==data["final"] and saved["tokens"]==data["tokens"]
        return {"confirmed":True,"history_length":len(saved["history"])}
    if mode == "grid":
        arm=object.__new__(module.RobotSerialPortWindow)
        arm.setup_flow(None)
        arm.connecting=arm.link_ready=True
        arm.serial=SimpleNamespace(isOpen=lambda:True)
        arm.last_engine_list=[None]*3
        arm.surface=None
        arm.load_fit()
        board=BoardMappingStore(root).load()
        assert not BoardMappingStore(root).issue(board)
        arm.do_command("chess validate "+json.dumps(list(board.xy.values())))
        data=json.loads((root/"xiangqi_grid_pulses.json").read_text())
        assert len(data["points"])==90 and all(len(p[k])==3 for p in data["points"] for k in ("pick","place"))
        return {"validated":90}
    if mode == "read":
        board = BoardMappingStore(root).load()
        game = Settings(root).pending()
        assert len(board.xy)==90 and game["history"] and len(load_targets(root,module.NINE_POINT))==9
        pulses = root/"xiangqi_grid_pulses.json"
        return dict(points=list(map(list,board.xy.values())),midpoints=locator_midpoints(),
                    grid_pulses=json.loads(pulses.read_text()) if pulses.exists() else None,
                    calibration=load_targets(root,module.NINE_POINT),history=game["history"],
                    tokens=game["tokens"],before=game["before"],step=game.get("step"),confirmed=game.get("confirmed",False))
    class Port:
        def __init__(self):
            self.writes=[]
            self.open=True
        def isOpen(self): return self.open
        def write(self,data):
            if not self.open: raise OSError("disconnected")
            self.writes.append(data)
            return len(data)
        def close(self): self.open=False
    arm=object.__new__(module.RobotSerialPortWindow)
    arm.setup_flow(None)
    arm.serial=Port()
    arm.connecting=arm.link_ready=True
    arm.root=None
    arm.surface=None
    arm.last_engine_list=[None]*3
    msgs=[]
    arm.show_status=msgs.append
    dialogs.askyesno=lambda *a,**k:True
    arm.resolve_pose=lambda xyz:((0.,0.,0.),(1300,1400,1500),0.)
    arm.motion_wait=lambda _:None
    arm.motion_pending=lambda:False
    arm.calibration_nominal = arm.resolve_pose
    arm.resume_motion()
    assert arm.control.confidence=="operator" and not arm.serial.writes
    results={}
    arm.do_command("chess ready")
    arm.control.run("CALIBRATING","calibration",lambda:None)
    arm.control.run("LOCATING","locate",lambda:None)
    results["idle_after_tasks"]=arm.control.state
    entered,release=Event(),Event()
    def hold():
        entered.set()
        assert release.wait(5)
    thread=Thread(target=lambda:arm.control.run("EXECUTING","held",hold))
    thread.start()
    assert entered.wait(3)
    try: arm.do_command("chess park")
    except RuntimeError: pass
    else: raise AssertionError("overlapping task admitted")
    arm._send_stop()
    release.set()
    thread.join(5)
    assert not thread.is_alive() and arm.cancel_motion.is_set() and arm.control.owner is None
    results["stop_during_task"]=True
    arm.resume_motion()
    arm.do_command("chess ready")
    arm._send_stop()
    arm._send_stop()
    assert arm.cancel_motion.is_set()
    arm.resume_motion()
    assert not arm.cancel_motion.is_set()
    results["stop_after_task_and_repeat"]=True
    arm.last_cartesian_point=None
    arm.last_engine_list=[None]*3
    start=len(arm.serial.writes)
    dialogs.askyesno=lambda *a,**k:False
    vacuum.request_park(arm)
    assert len(arm.serial.writes)==start and arm.last_cartesian_point is None
    results["unknown_park_no_write"]=True
    dialogs.askyesno=lambda *a,**k:True
    arm.serial.open=False
    arm.resume_motion()
    assert arm.last_cartesian_point is None
    arm.serial=Port()
    arm.resume_motion()
    assert arm.control.confidence=="operator" and not arm.serial.writes
    results["reconnect_needs_reference"]=True
    arm._vacuum_output=arm.serial
    arm._send_stop()
    assert arm.cancel_motion.is_set() and arm._vacuum_output is arm.serial
    results["stop_preserves_pump_command"]=True
    import subprocess,sys
    env=dict(os.environ,XQ_MODE="lease",XQ_RESULT=str(root.parent.parent/"lease.json"))
    child=subprocess.run([sys.executable],env=env,timeout=60)
    assert child.returncode==0 and json.loads(Path(env["XQ_RESULT"]).read_text())["second_process_blocked"]
    arm.control.lease.close()
    other=ServiceLease()
    other.claim()
    other.close()
    results["cross_process_exclusion_and_release"]=True
    return results

if __name__=="__main__":
    try: result=check()
    except BaseException:
        Path(os.environ["XQ_RESULT"]).write_text(traceback.format_exc(),encoding="utf8")
        os._exit(2)
    Path(os.environ["XQ_RESULT"]).write_text(json.dumps(result,ensure_ascii=True),encoding="utf8")
    os._exit(0)

