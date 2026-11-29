"""Native checks against recording transports and the normal Tk camera window."""
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic, sleep
import traceback
from types import SimpleNamespace
import tkinter as tk

import numpy as np

from robot import manual_chess as manual, window_robot as control
from robot import vacuum_control as vacuum
from robot.chess_transfer import Settings, transfer
from robot.usb_hid import HidPort, parse_pwm, report_payload

ROOT = Path(os.environ["XQ_QA"])
STOP = "$DST!"


class Wire:
    def __init__(self, hid=False):
        self.hid = hid
        self.events = []
        self.live = True

    def isOpen(self):
        return self.live

    def write(self, data):
        payload = report_payload(data) if self.hid else data
        payload = payload.encode("ascii") if isinstance(payload, str) else bytes(payload)
        payload = payload.strip()
        if payload.startswith(b"$"):
            self.events.append(payload.decode("ascii"))
        else:
            _, rows = parse_pwm(payload)
            self.events.append([(c,p) for c,p,_ in rows])
        return len(data)

    def close(self):
        self.live = False


def wait(root, check, seconds=20):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        root.update()
        if check():
            return True
        sleep(.008)
    return False


def wire_checks():
    from robot.pulse_limits import save_limits
    root = tk.Tk()
    root.attributes("-alpha", 0)
    previous = tk.Misc.mainloop
    tk.Misc.mainloop = lambda *_: None
    try:
        board = control.RobotSerialPortWindow(SimpleNamespace(value=1), lambda: None,
                                             parent=None, root=root)
    finally:
        tk.Misc.mainloop = previous
    root.update()
    board.poll_flow()
    assert board._vacuum_settings_button.winfo_ismapped()
    board._vacuum_settings_button.invoke()
    root.update()
    dialog = board._vacuum_dialog
    assert dialog.winfo_exists()
    labels = [str(w.cget("text")) for container in dialog.winfo_children()
              for w in container.winfo_children() if w.winfo_class() in ("TButton","TLabel")]
    assert {"试吸","试放","重置泵阀","保存","棋盘高度与收纳"}.issubset(labels), labels
    dialog.destroy()

    # The native controls point at an isolated fixture supplied to the probe.
    fixture = ROOT / "settings"
    assert fixture.resolve().is_relative_to(ROOT.resolve()), str(fixture)
    from robot.pulse_limits import load_limits
    control.load_limits = lambda _: load_limits(fixture)
    original_load = vacuum.load
    vacuum.load = lambda _: original_load(fixture)
    board.last_cartesian_point = park_start = (70.,120.,50.)
    board.resolve_pose = lambda p, **kwargs: ((0., 0., 0.), (1500, 1500, 1500), 200.)
    pick = (180., 20., 12.)
    tray = (160., 130., 20.)
    landing = (180., 0., 13.)
    park = (70.,120.,50.)
    stages = list(transfer(pick, tray, park) + transfer(pick, landing, park))
    saved = vacuum.DEFAULTS.copy()
    assert saved == {"grip_p3":2500,"grip_p4":2500,"release_p3":2500,"release_p4":1500}
    assert vacuum.load(fixture) == saved
    prompt = "chess prepare " + json.dumps(stages, separators=(",",":"))
    checks = {}
    grip, release = [[(3,2500),(4,2500)],[(3,2500),(4,1500)]]
    for name in ("serial", "hid"):
        wire = Wire(name == "hid")
        port = wire
        if name == "hid":
            port = HidPort(b"offline")
            port._handle = wire
        board.serial = port
        board.link_ready = board.connecting = True
        board.cancel_motion.clear()
        board.connection = object()
        timeline=[]
        original_write=wire.write
        def logged_write(data):
            result=original_write(data)
            timeline.append(("packet",wire.events[-1]))
            return result
        wire.write=logged_write
        def record_wait(seconds):
            timeline.append(("wait",seconds))
            board.motion_until = 0
        board.motion_wait = record_wait
        board.last_cartesian_point = park_start
        board.last_angle_list = [0.]*3
        board.last_engine_list = [None]*3
        try:
            board.do_command("chess ready")
        except ValueError as error:
            assert "吸嘴起点未知" in str(error)
        else:
            raise AssertionError("unknown startup pose accepted")
        board.last_engine_list = [1500]*3
        board.do_command("chess ready")
        assert not wire.events
        board.last_cartesian_point = (180.,20.,19.)
        try:
            board.send_pose(board.resolve_pose((198,-200,55)), point=(198,-200,55))
        except ValueError as error:
            assert "先原地抬高" in str(error)
        else:
            raise AssertionError("low diagonal motion accepted")
        assert not wire.events
        board.last_cartesian_point = park_start
        board.do_command(prompt)
        assert not wire.events
        board.do_command("chess step 0")
        assert [e for e in wire.events if isinstance(e,list) and e[0][0] > 2] == [grip]
        energize=timeline.index(("packet",grip))
        assert timeline[energize+1]==("wait",1.5)
        assert timeline[energize+2][0]=="packet" and all(axis<3 for axis,_ in timeline[energize+2][1])
        try:
            board.do_command("chess step 0")
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate step accepted")
        board.do_command("chess step 1")
        board.do_command("chess step 2")
        board.do_command("chess step 3")
        outputs = [e for e in wire.events if isinstance(e,list) and e[0][0] > 2]
        neutral = [(3,1500),(4,1500)]
        assert outputs == [grip,release,neutral,grip,release,neutral], outputs
        assert all(all(axis < 3 for axis,_ in e) for e in wire.events if isinstance(e,list) and e[0][0] < 3)
        wire.events.clear()
        board.do_command("chess prepare " + json.dumps(stages[:2]))
        board.do_command("chess step 0")
        board.pause()
        assert wire.events[-2:] == [STOP,neutral], wire.events
        assert board._chess_path is None and board._vacuum_output is None
        board.cancel_motion.clear()
        board.last_cartesian_point = park_start
        wire.events.clear()
        saved_pose = board.resolve_pose
        def unreachable(p, **_):
            if p[0] == landing[0] and p[1] == landing[1]:
                raise ValueError("unreachable")
            return saved_pose(p)
        board.resolve_pose = unreachable
        try:
            board.do_command(prompt)
        except ValueError:
            pass
        else:
            raise AssertionError("unreachable path accepted")
        finally:
            board.resolve_pose = saved_pose
        assert not wire.events
        checks[name] = {"grip":grip,"release":release,"capture_cycles":2,"pickup_dwell_seconds":1.5,
                        "duplicate_rejected":True,"stop_released":True,"unreachable_writes":0}
    store = Settings(fixture)
    config = store.read()
    store.read = lambda: config
    store.save = lambda _: None
    for side in ("left","right"):
        config["slots"][side] = [{"point":[150,120 if side=="left" else -120,22],"state":"empty"},
                                 {"point":[175,120 if side=="left" else -120,22],"state":"empty"}]
    for side in ("left","right"):
        config["side"] = side
        a,b = store.reserve(),store.reserve()
        assert (a[0],a[1],b[1]) == (side,0,1)
        config = store.read()
        store.mark(side,0,"occupied")
        config = store.read()
    board.connection = None
    root.destroy()
    return {"transports":checks, "two_trays":True}


def travel_checks():
    from math import dist
    start = (198,-200,19)
    source = (144.79044,48.42799,14)
    target = (166.25,48.6111,19)
    park = (70,120,50)
    route = vacuum.segmented_transfer(transfer(source,target,park), start)
    point = start
    horizontal = vertical = 0
    for stage in route:
        for operation, *args in stage:
            if operation != "move":
                assert point == (source if operation == "pick" else target)
                continue
            following = tuple(args)
            if following[:2] != point[:2]:
                assert point[2] == following[2] == vacuum.PICK_TRAVEL_MIN_Z_MM
                assert dist(point,following) <= vacuum.TRAVEL_STEP_MM + .001
                horizontal += 1
            else:
                assert dist(point,following) <= vacuum.VERTICAL_STEP_MM + .001
                vertical += 1
            point = following
    assert route[0][0][1:3] == start[:2] and point == park
    try:
        vacuum.segmented_transfer(transfer(source,target,park), None)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown arm position was accepted")
    return {"horizontal_legs":horizontal,"vertical_legs":vertical,"traverse_z_mm":vacuum.PICK_TRAVEL_MIN_Z_MM,
            "log_contact_z_mm":14, "log_place_z_mm":19, "unknown_start_blocked":True}


def travel_preflight_checks():
    from robot.pulse_limits import load_limits
    root = tk.Tk()
    root.attributes("-alpha", 0)
    old_mainloop = tk.Misc.mainloop
    tk.Misc.mainloop = lambda *_: None
    try:
        board = control.RobotSerialPortWindow(SimpleNamespace(value=1), lambda: None,
                                             parent=None, root=root)
    finally:
        tk.Misc.mainloop = old_mainloop
    try:
        limits=load_limits(Path(control.ROOT))
        park=(70,120,50)
        start=(198,-200,55)
        logged_pairs = (
            ((144.79044,48.42799,14),(166.25,48.6111,19)),
            ((275.96861,48.31395,16),(276,0,21)),
        )
        from robot.chess_transfer import FIXED_STORAGE
        checks=[]
        pairs=(*logged_pairs,(logged_pairs[1][0],FIXED_STORAGE))
        for source,target in pairs:
            base_route=transfer(source,target,park,clearance_z=21,elevated_target=target==FIXED_STORAGE)
            route=vacuum.segmented_transfer(base_route,start)
            for stage in route:
                control.prepare_plan(stage, board.resolve_pose, limits, (control.INIT_ENGINE,)*control.ENGINE_NUM)
            checks.append({"source":source, "target":target, "steps":sum(map(len,route))})
        arm=manual.ManualRobot()
        try:
            centers = [tuple(arm.square_xyz((x,y))[:2])+(14,) for y in range(10) for x in range(9)]
            for source in centers:
                route=vacuum.segmented_transfer(transfer(source,source,vacuum.PARK_POINT),vacuum.PARK_POINT)[0]
                assert route[0]==("move",*vacuum.PARK_POINT[:2],vacuum.PICK_TRAVEL_MIN_Z_MM)
                control.prepare_plan(route,board.resolve_pose,limits,(control.INIT_ENGINE,)*control.ENGINE_NUM)
        finally:
            arm.close()
        return {"recorded_routes":checks,"installed_calibration":True,"physical_commands":0,
                "approaches_verified":len(centers),"minimum_traverse_z_mm":vacuum.PICK_TRAVEL_MIN_Z_MM}
    finally:
        root.destroy()


def occlusion_transfer_checks():
    from queue import Queue
    from threading import Event,Lock
    from robot.full_game import ConfirmedSession, flatten, manual
    from robot.snapshot_vision import VisionUncertain

    root=tk.Tk()
    root.attributes("-alpha",0)
    mainloop=tk.Misc.mainloop
    tk.Misc.mainloop=lambda *_:None
    try:
        board=control.RobotSerialPortWindow(SimpleNamespace(value=1),lambda:None,parent=None,root=root)
    finally:
        tk.Misc.mainloop=mainloop
    source,landing=(7,7),(4,7)
    picked=(276.3159343437258,49.07806183743117,14.)
    arm=manual.ManualRobot()
    target=(*arm.square_xyz(landing)[:2],Settings(control.ROOT).heights()[1])
    arm.close()
    before={source:"c"}
    final={landing:"c"}
    frame=SimpleNamespace(rectified=object())
    wire=Wire()
    board.serial=wire
    board.connecting=board.link_ready=True
    board.connection=SimpleNamespace(sendall=lambda _:None)
    def motion_wait(_):
        board.require_motion()
        board.motion_until=0
    board.motion_wait=motion_wait
    poses=[]
    original_send=board.send_pose
    def send(pose,duration=None,point=None):
        poses.append(point)
        return original_send(pose,duration,point)
    board.send_pose=send

    def outputs():
        return [value for value in wire.events if isinstance(value,list) and value[0][0]>=3]

    old_robot=manual.ManualRobot
    try:
        for scenario in ("normal","cancel_after_return","hand","hand_before"):
            hand_interruption = scenario=="hand"
            history=[]
            checked=[]
            blocked=False
            poses.clear()
            wire.events.clear()
            replies=Queue()
            board.cancel_motion.clear()
            board.last_cartesian_point=vacuum.PARK_POINT
            board.last_engine_list=list(board.resolve_pose(vacuum.PARK_POINT)[1])
            state={"move":[source,landing],"before":flatten(before),"middle":flatten(before),
                   "final":flatten(final),"slot":None,"step":""}

            class FakeArm:
                client=SimpleNamespace(settimeout=lambda _:None)
                responses=SimpleNamespace(readline=lambda _limit:replies.get(timeout=2))
                def connect_robot(self):return 0
                def close(self):pass
                def send_line(self,message):
                    nonlocal blocked
                    history.append(message)
                    if message=="pause":
                        board.pause()
                        return
                    if message=="chess step 1 track":
                        assert blocked and outputs()==[[(3,2500),(4,2500)]]
                    board.do_command(message)
                    if message.startswith("chess step"):
                        blocked=message=="chess step 0 track"
                    replies.put(b"done\n")
            manual.ManualRobot=FakeArm

            def wait_snapshot(expected,*,landing=None,**_):
                assert not blocked, "board recognition ran with the arm covering the source"
                checked.append(landing)
                if landing is not None:
                    assert expected==final and target in poses
                    assert board.last_cartesian_point==vacuum.PARK_POINT
                    if scenario=="cancel_after_return":
                        raise VisionUncertain("结束对局")
                return frame

            def wait_clear(_):
                if scenario=="hand_before" or (hand_interruption and blocked):
                    raise VisionUncertain("检测到手进入相机画面")
            session=SimpleNamespace(
                settings=SimpleNamespace(heights=lambda:(picked[2],target[2]),record=lambda _:None),
                emit=lambda *_:None,wait_snapshot=wait_snapshot,
                view=SimpleNamespace(differences=lambda *_:{}),stable_photos=lambda _:[frame]*3,
                coordinates=lambda *_a,**_k:({source:(None,picked,True),landing:(None,target,False)},
                                              {source:(0,0)}),
                check_running=lambda:None,cancelled=Event(),
                watch=SimpleNamespace(wait_clear=wait_clear,current_problem=lambda:"",lock=Lock(),
                                      moving=False,clear_frames=0))
            session.pickup_sample=lambda *a:ConfirmedSession.pickup_sample(session,*a)
            session.command=lambda *a,**k:ConfirmedSession.command(session,*a,**k)
            session.pause_arm=lambda a:ConfirmedSession.pause_arm(session,a)
            if scenario=="hand_before":
                try:
                    ConfirmedSession.execute(session,state,frame,"black")
                except VisionUncertain:
                    pass
                else:
                    raise AssertionError("motion started while a hand was detected")
                assert STOP not in wire.events and not poses and not board.cancel_motion.is_set()
                assert board.current_calibration_position()[0]==vacuum.PARK_POINT
            elif hand_interruption:
                try:
                    ConfirmedSession.execute(session,state,frame,"black")
                except VisionUncertain as error:
                    assert "检测到手" in str(error)
                else:
                    raise AssertionError("place continued after detecting a hand")
                assert checked==[None]
                assert history[-1]=="pause" and target not in poses
            else:
                if scenario=="cancel_after_return":
                    try:
                        ConfirmedSession.execute(session,state,frame,"black")
                    except VisionUncertain as error:
                        assert str(error)=="结束对局"
                    else:
                        raise AssertionError("game unexpectedly continued")
                    assert not board.cancel_motion.is_set() and STOP not in wire.events
                    board.connection=SimpleNamespace(sendall=lambda _:None)
                    board.do_command("chess ready")
                    assert board.current_calibration_position()[0]==vacuum.PARK_POINT
                    board.do_command("chess park")
                else:
                    assert ConfirmedSession.execute(session,state,frame,"black") is frame
                assert checked==[None,landing]
                assert history[-2:]==["chess step 0 track","chess step 1 track"]
                assert outputs()==[[(3,2500),(4,2500)],[(3,2500),(4,1500)],[(3,1500),(4,1500)]]
        return {"h7_pickup":picked,"e7_landing":target,"final_park":vacuum.PARK_POINT,
                "placed_during_simulated_board_occlusion":True,"board_verified_after_return":True,
                "end_during_final_verification_reuses_park":True,
                "hand_detection_still_blocks_placement":True,
                "hand_before_motion_preserves_calibration":True,"actual_calibration":True,"physical_commands":0}
    finally:
        manual.ManualRobot=old_robot
        board.connecting=False
        root.destroy()


def pickup_recovery_checks():
    from robot import full_game
    from threading import Event
    from robot.live_chess import BoardPanel

    frames=[SimpleNamespace(raw=np.full((6,6,3),q,np.uint8),rectified=q) for q in range(5)]
    sequence=iter([None,frames[1],frames[2],frames[2],frames[3],frames[4]])
    view=SimpleNamespace(differences=lambda old,new:{(1,7):.11 if old<2 and new>=2 else .01})
    fixture=SimpleNamespace(snapshot=lambda _:next(sequence),view=view)
    stable=full_game.ConfirmedSession.stable_photos(fixture,frames[0])
    assert [f.rectified for f in stable]==[2,3,4]
    checks=[]
    def coordinates(*_a,**_k):
        checks.append(1)
        if len(checks)==1:
            raise full_game.VisionUncertain("B7 圆心待核对")
        return {(1,7):(None,(143,49,19),True)},{(1,7):(0,0)}
    fixture.coordinates=coordinates
    fixture.stable_photos=lambda _:[frames[2],frames[3],frames[4]]
    shot,_,_=full_game.ConfirmedSession.pickup_sample(fixture,frames[2],{(1,7):"c"},((1,7),))
    assert shot is frames[4] and len(checks)==2

    dark=np.full((64,64,3),30,np.uint8)
    shadow=full_game.shadow_detail(dark)
    assert shadow.mean()>dark.mean() and shadow.shape==dark.shape
    probabilities=np.tile([.98,.01,.01],(90,1))
    cell=7*9+1
    probabilities[cell]=(.025,.025,.95)
    reader=SimpleNamespace(inspect=lambda image,_:(probabilities,None,np.ones(90,dtype=bool)))
    raw_states=np.zeros(90,dtype=int)
    valid=np.ones(90,dtype=bool)
    valid[cell]=False
    reference=np.zeros(90,dtype=int)
    reference[cell]=2
    states,clear=full_game.fill_shadow_evidence(reader,[dark]*3,None,dark,reference,raw_states,valid)
    assert clear[cell] and states[cell]==2

    root=tk.Tk()
    root.attributes("-alpha",0)
    latch=Event()
    owner=SimpleNamespace(root=root,board_job=(Event(),latch),connect_flag=True,chess_board_ready=True,
                          game_message="",preview_points={},preview_states={},opening_hint="",camera_label_now="",
                          detect_flag=True)
    panel=BoardPanel(owner)
    try:
        panel.game.event("recovering",("检测到手。请移开手后继续。",{(1,7):"c"}))
        panel.refresh()
        assert panel.button.winfo_manager() and panel.button.cget("text")=="继续对弈"
        panel.action()
        assert latch.is_set() and panel.button.winfo_manager() and panel.button.instate(("disabled",))
        assert panel.button.cget("text")=="正在复核…"
        panel.game.event("notice",("请继续核对 B7。","retry"))
        panel.refresh()
        assert panel.button.instate(("!disabled",))
    finally:
        owner.closed=True
        root.destroy()
    return {"transient_occlusion_resampled":True,"circle_check_retried":True,"dark_piece_recovered":True,
            "hand_pause_resume_entry_remains_visible":True,"physical_commands":0}


def recovery_stage_checks():
    from threading import Lock
    from robot.full_game import ConfirmedSession, classify_player, flatten, board_colours, VisionUncertain

    source, target = (7,7),(4,7)
    before = {source:"c",(4,0):"K",(4,9):"k",(4,4):"P",target:"P"}
    middle = {p:piece for p,piece in before.items() if p!=target}
    final = {p:piece for p,piece in middle.items() if p!=source}
    final[target] = "c"
    state = {"before":flatten(before),"middle":flatten(middle),"final":flatten(final),
             "move":(source,target),"step":"放下棋子并撤离","slot":("fixed",0,(198,-200,55)),
             "capture":True}
    events = []
    frame = SimpleNamespace(raw=object(),rectified=object())
    session = object.__new__(ConfirmedSession)
    session.watch = SimpleNamespace(lock=Lock(), moving=True, problem=False)
    session.recheck = SimpleNamespace(clear=lambda:None)
    session.emit = lambda *_:None
    session.notice = lambda *_a,**_k:None
    session.wait_user = lambda:None
    session.snapshot = lambda _:frame
    session.stable_photos = lambda f:[f]*3
    session.fresh_after = lambda photos:photos[-1]
    session.physical_evidence = lambda *_:(np.asarray(board_colours(current)),np.ones(90,bool),[])
    session.observations = lambda _:({**current,(4,0):"R"},frame)
    session.coordinates = lambda *_a,**_k:({}, {})
    session.wait_snapshot = lambda pieces,landing,**_:events.append(("verify",pieces,landing)) or frame
    session.execute = lambda state,fresh,stage:events.append(("execute",stage)) or frame
    for current, wanted in ((final,("verify",final,target)),(middle,("execute","black")),
                            (before,("execute","capture"))):
        events.clear()
        assert session.recover(state) is frame and events == [wanted]
    current = {**final}
    current[(4,5)] = current.pop((4,4))
    try:
        session.recovery_position(frame,[before,middle,final],final)
    except VisionUncertain as error:
        assert "E4" in str(error) and "E5" in str(error)
    else:
        raise AssertionError("changed human pawn was accepted")
    current = final
    session.view = SimpleNamespace(snapshot=lambda raw:raw,differences=lambda *_:{p:.12 if p==(4,4) else 0 for p in final})
    try:
        session.recovery_position(frame,[before,middle,final],final,baseline=frame)
    except VisionUncertain as error:
        assert "E4" in str(error)
    else:
        raise AssertionError("same-colour appearance change was ignored")
    pawn_move = ((4,4),(4,5))
    assert classify_player(board_colours(final),(pawn_move,),board_colours(
        {**{p:v for p,v in final.items() if p!=pawn_move[0]},pawn_move[1]:"P"}),np.ones(90,bool)) == pawn_move
    return {"next_legal_move_accepted":True,"finished_checks_landing_without_move":True,"partial_capture_moves_once":True,
            "before_retries_one_capture":True,"extra_human_move_rejected":True,
            "changed_stationary_piece_rejected":True,"physical_commands":0}



def landing_samples_checks():
    from robot.full_game import ConfirmedSession, VisionUncertain, board_colours

    landing = (4,7)
    layout = {landing:"c"}
    frames = [object(),object(),object()]
    after = object()
    clear = np.ones(90,bool)
    checked = np.asarray(board_colours(layout))
    distance = [1.1]
    got = []
    snapshots = iter((frames[0],None))
    ctx = SimpleNamespace(snapshot=lambda _:next(snapshots,None),
        read_colours=lambda *_a,**_k:(True,frames[0],""),
        stable_photos=lambda _:frames,
        physical_evidence=lambda *_:(checked,clear,[]),
        fresh_after=lambda _:after,emit=lambda *_:None)

    def coordinates(shot, pieces, *, require, samples):
        got.append((shot,pieces,require,samples))
        return None,{landing:(distance[0],0)}

    ctx.coordinates = coordinates
    assert ConfirmedSession.wait_snapshot(ctx,layout,landing=landing,timeout=.05) is after
    assert got == [(frames[-1],layout,(landing,),frames[:-1])]
    snapshots = iter((frames[0],None))
    distance[0] = 2.3
    try:
        ConfirmedSession.wait_snapshot(ctx,layout,landing=landing,timeout=.05)
    except VisionUncertain as error:
        assert "E7" in str(error) and "2.3" in str(error)
    else:
        raise AssertionError("off-center landing was accepted")
    snapshots = iter((frames[0],None))
    clear[67] = False
    got.clear()
    try:
        ConfirmedSession.wait_snapshot(ctx,layout,landing=landing,timeout=.05)
    except VisionUncertain:
        assert not got
    else:
        raise AssertionError("ambiguous occupancy passed landing verification")
    return {"three_center_samples":True,"off_center_landing_blocked":True,
            "ambiguous_board_blocked":True}



def automatic_pick_retry_checks():
    from robot import full_game
    from robot.full_game import PickupMissed, VisionUncertain, flatten

    class Arm:
        client = SimpleNamespace(settimeout=lambda _:None)
        def connect_robot(self):
            return 0
        def close(self):
            pass

    a,b=(7,7),(4,7)
    initial={a:"c",(4,4):"P"}
    landed={b:"c",(4,4):"P"}
    shot=SimpleNamespace(rectified=object())
    centers={a:((0,0),(276.,48.,14.),True),b:((0,0),(210.,48.,19.),False)}
    commands=[]
    saved=[]
    session=object.__new__(full_game.ConfirmedSession)
    session.view=SimpleNamespace(differences=lambda *_:{})
    session.settings=SimpleNamespace(heights=lambda:(14.,19.),record=lambda state:
        saved.append(state.get("automatic_pick_retries",{}).copy()))
    session.emit=lambda *_:None
    session.pause_arm=lambda _:commands.append("pause")
    def command(arm,message,*,motion=False,on_motion=None):
        if on_motion:
            on_motion()
        commands.append(message)
    session.command=command
    session.pickup_sample=lambda *_:(shot,centers,{a:(0.,0.)})
    def state():
        return {"move":(a,b),"before":flatten(initial),"middle":flatten(initial),
                "final":flatten(landed),"slot":None}

    original=full_game.manual.ManualRobot
    full_game.manual.ManualRobot=Arm
    try:
        count=[0]
        def read(expected,*,missed=None,**_):
            if missed is None:
                return shot
            assert missed==(initial,a)
            count[0]+=1
            if count[0]==1:
                raise PickupMissed(shot,a)
            return shot
        session.wait_snapshot=read
        pending=state()
        assert session.execute(pending,shot,"black") is shot
        assert [c for c in commands if not c.startswith("chess prepare")] == [
            "chess step 0","chess step 1","chess step 0","chess step 1"]
        assert pending["automatic_pick_retries"]=={"H7":1}
        assert pending["pickup_xyz"]["H7"]==(276.7,48.,14.)
        assert pending["landing_xyz"]==(210.,48.,19.)
        plans=[json.loads(c[14:]) for c in commands if c.startswith("chess prepare ")]
        assert len(plans)==2 and plans[1][0][1][1:]==[276.7,48.,14.]
        def failed(expected,*,missed=None,**_):
            if missed is None:
                return shot
            raise PickupMissed(shot,a)
        session.wait_snapshot=failed
        commands.clear()
        try:
            session.execute(state(),shot,"black")
        except VisionUncertain as error:
            assert "重吸后" in str(error)
        else:
            raise AssertionError("second miss failed to pause")
        assert len([c for c in commands if c.startswith("chess prepare")])==2
        commands.clear()
        def obstructed(expected,*,missed=None,**_):
            if missed is None:
                return shot
            raise VisionUncertain("棋盘遮挡")
        session.wait_snapshot=obstructed
        try:
            session.execute(state(),shot,"black")
        except VisionUncertain:
            assert len([c for c in commands if c.startswith("chess prepare")])==1
        else:
            raise AssertionError("unknown board caused a retry")
        commands.clear()
        capture_before = {**initial,b:"P"}
        pending=state()
        pending.update(before=flatten(capture_before),slot=("fixed",0,(198.,-200.,55.)))
        checked=[]
        def capture(expected,*,missed=None,**_):
            if missed is None:
                return shot
            checked.append((expected,missed))
            if len(checked)==1:
                raise PickupMissed(shot,b)
            return shot
        session.wait_snapshot=capture
        session.pickup_sample=lambda *_:(shot,centers,{a:(0.,0.),b:(0.,0.)})
        assert session.execute(pending,shot,"capture") is shot
        assert [m for m in commands if m.startswith("chess step")] == [
            "chess step 0","chess step 1","chess step 0","chess step 1","chess step 0","chess step 1"]
        assert checked==[(initial,(capture_before,b)),(initial,(capture_before,b)),(landed,(initial,a))]
        assert pending["automatic_pick_retries"]=={"E7":1}
    finally:
        full_game.manual.ManualRobot=original
    return {"bounded_retry":True,"xy_adjustment_mm":.7,"original_z_retained":True,
            "ambiguous_board_no_retry":True,"captured_piece_retry_does_not_repeat_black":True,"physical_commands":0}


def dark_replay_checks():
    import cv2
    from robot.colour_read import ColourReader,shell_points
    from robot.full_game import board_colours,board_evidence,fill_shadow_evidence,shadow_detail
    from robot.game_board import read_image
    from robot.snapshot_vision import board_transform,rectify,find_disc,grid_point
    from robot.vision_chess import opening_positions

    setup=opening_positions(manual.ManualGame(2).history[0])
    setup[(4,4)]=setup.pop((4,3))
    expected=board_colours(setup)
    reader=ColourReader()
    results=[]
    for name,quad in (("b7-zoom",((141,308),(757,312),(744,932),(136,923))),
                      ("b7-wide",((260,318),(784,320),(786,860),(243,851)))):
        raw=read_image(ROOT/(name+".png"))[216:964,15:1010]
        corners=np.float32(quad)-(15,216)
        points=shell_points(corners)
        for gain in (1.,.55,.35,.16):
            sample=np.uint8(raw*gain)
            row=reader.inspect(sample,points)
            flat=rectify(sample,board_transform(corners))
            states,clear=board_evidence([row]*3,flat,expected)
            old=int(np.sum(clear & (states==expected)))
            states,clear=fill_shadow_evidence(reader,[sample]*3,points,flat,expected,states,clear)
            new=int(np.sum(clear & (states==expected)))
            assert new>=old
            results.append({"image":name,"artificial_darkening_gain":gain,
                            "raw_correct_of_90":old,"with_shadow_fallback_correct_of_90":new,
                            "b7_rim_raw":find_disc(flat,grid_point((1,7)),min_support=.44) is not None,
                            "b7_rim_enhanced":find_disc(shadow_detail(flat),grid_point((1,7)),min_support=.52) is not None,
                            "b7_detected_as_black":bool(clear[64] and states[64]==2)})
    return {"annotated_screenshots_with_estimated_corners":True,"repeated_still_frames":True,"samples":results}


def rim_light_checks():
    import cv2
    from robot.game_board import read_image
    from robot.piece_rim import board_rims, top_rim
    from robot.snapshot_vision import find_disc, grid_point, board_transform, rectify, transform_points, SQUARE_SIZE

    raw = read_image(ROOT / "replay.png")[168:916, 14:1010]
    corners = np.float32([(140,260),(755,256),(753,872),(142,873)]) - (14,168)
    matrix = board_transform(corners)
    inverse = np.linalg.inv(matrix)
    # Approximate centers marked on the visible top faces in the supplied screenshot.
    marks = {(1,2):(242,417), (7,2):(651,425), (2,3):(309,480), (6,4):(585,537),
             (2,6):(310,665), (4,6):(445,665), (1,7):(241,726), (7,7):(650,724),
             (2,9):(315,840), (3,9):(383,842), (8,9):(718,843)}
    rows = []
    for gain, bias in ((1.,0),(.35,0),(.18,0),(1.45,38),(1.7,56)):
        frame = np.uint8(np.clip(raw.astype(np.float32)*gain+bias,0,255))
        flat = rectify(frame,matrix)
        errors = [{},{}]
        measured, radius = board_rims(flat, {square: grid_point(square) for square in marks}, SQUARE_SIZE)
        for square, mark in marks.items():
            center = grid_point(square)
            pair = (find_disc(flat,center,min_support=.44),measured[square])
            for results, rim in zip(errors,pair):
                if rim:
                    xy = transform_points(inverse,[[rim.x,rim.y]])[0] + (14,168)
                    results[square] = float(np.linalg.norm(xy-mark))
        old, new = errors
        common = set(old) & set(new)
        means = [float(np.mean([e[s] for s in common])) for e in errors] if common else []
        if gain in (1.,.35):
            assert len(new)>=9 and means[1]<.6*means[0]
            assert new[7,7]<8 and new[7,7]<old[7,7]*.55
        elif gain == .18:
            assert len(new)>=8
        elif gain == 1.45:
            assert len(new)>=5 and means[1]<.75*means[0]
            assert (7,7) not in new or new[7,7]<9
        rows.append({"gain":gain,"bias":bias,"previous_measured":len(old),"measured":len(new),
                     "common_count":len(common),"estimated_radius_rectified_px":radius,"common_mean_screenshot_px_old_new":means,
                     "h7_error_screenshot_px_old_new":[old.get((7,7)),new.get((7,7))]})

    patch = np.full((92,92,3),104,np.uint8)
    cv2.line(patch,(10,46),(80,46),(42,42,42),2)
    cv2.line(patch,(46,10),(46,80),(42,42,42),2)
    assert top_rim(patch,(46,46),50) is None
    assert top_rim(np.full_like(patch,255),(46,46),50) is None
    cv2.circle(patch,(51,41),23,(55,55,55),-1,cv2.LINE_AA)
    cv2.circle(patch,(47,51),19,(204,212,220),-1,cv2.LINE_AA)
    cv2.ellipse(patch,(50,57),(10,6),0,0,360,(255,255,255),-1,cv2.LINE_AA)
    simulated = []
    for gain,bias in ((1.,0),(.23,0),(1.36,19)):
        changed = np.uint8(np.clip(patch.astype(np.float32)*gain+bias,0,255))
        rim = top_rim(changed,(46,46),50)
        assert rim is not None
        distance = float(np.hypot(rim.x-47,rim.y-51))
        assert distance < 2.5
        simulated.append(distance)
    rng = np.random.default_rng(3921)
    yy,xx = np.mgrid[0:96,0:96].astype(np.float32)
    exact = {}
    for tag,gain,bias in (("normal",1.,0),("dim",.23,2),("side_light",.53,4),("bright",1.43,35)):
        errors = []
        for _ in range(20):
            cx,cy = rng.uniform(39,57,2)
            radius = rng.uniform(18,24)
            direction = rng.uniform(0,2*np.pi)
            dx,dy = np.cos(direction),np.sin(direction)
            radial = np.hypot(xx-cx,yy-cy)
            shadow = np.hypot(xx-cx-5*dx,yy-cy-5*dy) < radius+3
            board = 100+25*rng.uniform(-1,1)+rng.normal(0,8,xx.shape)
            board[shadow] *= .55
            illumination = np.clip(1+.017*((xx-cx)*dx+(yy-cy)*dy),.28,1.78)
            face = 195+7*radial/radius
            if tag in ("side_light","bright"):
                face += 105*np.exp(-((xx-cx-11*dx)**2+(yy-cy-11*dy)**2)/190)
            silhouette = np.clip(radius+.5-radial,0,1)
            light = (board*(1-silhouette)+face*silhouette)*illumination
            gray = np.uint8(np.clip(light*gain+bias+rng.normal(0,2,xx.shape),0,255))
            rim = top_rim(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),(48,48),50,expected_radius=radius)
            assert rim is not None
            errors.append(float(np.hypot(rim.x-cx,rim.y-cy)))
        exact[tag] = {"count":len(errors),"mean_px":float(np.mean(errors)),"p95_px":float(np.percentile(errors,95))}
        assert exact[tag]["mean_px"] < (.27 if tag=="bright" else .12)
    return {"reference":"approximate top face marks, screenshot pixels",
            "replay":rows,"synthetic_error_px":simulated,"known_centers":exact,"blank_and_saturated_rejected":True}


def review_lighting_checks():
    import cv2
    from robot import full_game
    from robot.snapshot_vision import grid_point

    indices = (64,79)
    first, second = indices
    flat = np.full((512,512,3),75,dtype=np.uint8)
    target = tuple(round(n) for n in grid_point((first%9,first//9)))
    cv2.circle(flat,target,21,(212,212,212),-1,cv2.LINE_AA)
    scope = {first}
    frame = SimpleNamespace(raw=flat, rectified=flat)
    cells = [0]*90
    colours = np.zeros((90,3))
    colours[:,0] = 1
    colours[first] = (0,0,1)
    valid = np.ones(90,dtype=bool)
    calls = []
    fallback = lambda _,unknown:(calls.append(unknown.copy()) or {first:"c"})
    context = SimpleNamespace(
        stable_photos=lambda *a:[frame]*3, fresh_after=lambda _:frame,
        colour_points=None, view=SimpleNamespace(
            points={(i%9,i//9):grid_point((i%9,i//9)) for i in indices}),
        typed=SimpleNamespace(observe=lambda *a,**k:None, decide=lambda *a,**k:{"cells":cells,"unknown":scope}),
        reader=SimpleNamespace(inspect=lambda *a:(colours,None,valid)))
    actual,_ = full_game.ConfirmedSession.observations(context,frame,cloud=fallback)
    assert actual == {(first%9,first//9):"c"} and calls == [{first:2}]
    scope.add(second)
    calls.clear()
    try:
        full_game.ConfirmedSession.observations(context,frame,cloud=fallback)
    except full_game.VisionUncertain:
        assert not calls
    else:
        raise AssertionError("cloud called with an unresolved empty cell")
    dark = np.full_like(flat,8)
    dark[:40,:40] = 255
    frozen = SimpleNamespace(raw=dark, rectified=dark)
    context.stable_photos = lambda *a:[frozen]*3
    try:
        full_game.ConfirmedSession.observations(context,frozen,cloud=fallback)
    except full_game.VisionUncertain as exc:
        assert "棋面太暗" in str(exc) and not calls
    else:
        raise AssertionError("local glare hid an unreadable board")
    return {"cloud_only_for_confirmed_piece":True,"ambiguous_occupancy_blocks_cloud":True,
            "near_black_with_glare_rejected":True,"live_cloud_called":False}


def a4_ui_checks():
    import cv2
    from robot.full_game import a4_red_centers, stable_a4_calibration
    from robot.game_board import read_image
    from robot.live_chess import BoardPanel

    paper=read_image(ROOT/"calibration.png")
    zoom=cv2.resize(cv2.rotate(paper,cv2.ROTATE_90_CLOCKWISE),(560,395),interpolation=cv2.INTER_AREA)
    a4=np.full((480,640,3),90,np.uint8)
    a4[45:440,40:600]=zoom
    dots=a4_red_centers(a4)
    assert dots is not None and dots.shape==(9,2)
    frames=[a4.copy() for _ in range(3)]
    frames[1][0,0]=10
    frames[2][0,0]=11
    calibration=stable_a4_calibration(frames)
    assert calibration is not None and calibration.max_error_mm<.7
    assert stable_a4_calibration([a4,np.roll(a4,7,axis=1),a4]) is None
    no_paper=np.full_like(a4,190)
    assert stable_a4_calibration([no_paper]*3) is None

    from robot.window_detection import DetecterWindow
    class Camera:
        sequence=0
        def read(self):
            sleep(.037)
            self.sequence+=1
            frame=a4.copy()
            frame[0,0]=self.sequence%251
            return frame
        def release(self): pass

    root=tk.Tk()
    root.attributes("-alpha",0)
    window=DetecterWindow(root,SimpleNamespace(value=1))
    window.capture=Camera()
    window.self_yolo=object()
    window.preview_running=True
    try:
        assert wait(root,lambda:window.camera_calibration_status=="A4 九点已识别",14)
        assert window.camera_calibration is None and "移开校准纸" in window.camera_calibration_issue
        panel=window.live_board
        assert wait(root,lambda:bool(panel.calibration.winfo_manager()),5)
        assert panel.calibration.winfo_class()=="TLabel"
        return {"real_pdf_render_automatic_nine_dots":True,
                "fit_error_mm":calibration.max_error_mm,"moving_sheet_rejected":True,
                "manual_marking_button_removed":True,"native_preview_auto_calibrated":True}
    finally:
        window.close()


def a4_restore_checks():
    from robot import full_game
    from robot.live_chess import BoardPanel
    from robot.snapshot_vision import VisionUncertain,transform_points

    key=("device","usb-fixture")
    other=("device","usb-different")
    store=full_game.A4CalibrationStore(ROOT)
    device=store.device_id(key)
    shape=(480,640)
    unit_to_image=np.array([[2.,.04,-125.],[.02,1.7,237.],[0.,0.,1.]])
    uv=transform_points(unit_to_image,full_game.A4_REFERENCE_POINTS)
    calibration=full_game.A4CameraCalibration(uv,shape)
    world_pose=((110,-100),(310,-100),(310,100),(110,100))
    corners=transform_points(unit_to_image,world_pose)
    robot=manual.ManualRobot()
    calibration.bind_board(corners,robot)
    original=full_game.atomic_text
    documents={}
    full_game.atomic_text=lambda path,text: documents.update(json.loads(text))
    read_profiles=full_game.A4CalibrationStore.profiles
    full_game.A4CalibrationStore.profiles=lambda self: documents.get("devices",{})

    def reject(pose, frame_shape, arm):
        try:
            saved.verify_board(pose,frame_shape,arm)
        except VisionUncertain:
            return True
        raise AssertionError("an incompatible saved calibration was accepted")
    try:
        store.save(device,calibration)
        saved=full_game.A4CalibrationStore(ROOT).load(device)
        assert saved is not calibration and np.allclose(saved.matrix,calibration.matrix)
        saved.verify_board(corners+(1,1),shape,robot)
        assert full_game.A4CalibrationStore(ROOT).load(store.device_id(other)) is None
        assert store.device_id(("index",700,0,"test")) is None
        reject(corners+(12,4),shape,robot)
        reject(corners,(720,1280),robot)
        changed=SimpleNamespace(square_xyz=lambda p: (robot.square_xyz(p)[0]+1,*robot.square_xyz(p)[1:]))
        reject(corners,shape,changed)

        root=tk.Tk()
        root.attributes("-alpha",0)
        owner=SimpleNamespace(root=root,board_job=None,game_message="",preview_points={},
                              preview_states={},opening_hint="",camera_label_now="",detect_flag=True,
                              chess_board_ready=True,connect_flag=False,camera_calibration_status="",
                              camera_calibration_issue="相机或棋盘位置与上次标定不符。")
        try:
            panel=BoardPanel(owner)
            panel.refresh()
            assert panel.button.instate(("disabled",))
            panel.action()
            assert panel.hint.cget("text")==owner.camera_calibration_issue
            owner.camera_calibration_issue=""
            owner.camera_calibration_status="A4 已恢复"
            panel.refresh()
            assert panel.button.instate(("!disabled",))
            assert panel.calibration.cget("text")=="A4 已恢复"
        finally:
            owner.closed=True
            root.destroy()
        return {"same_device_reloaded":True,"resolution_changes_blocked":True,"pose_changes_blocked":True,
                "different_device_ignored":True,"layout_changes_blocked":True,"validated_restore_in_ui":True}
    finally:
        full_game.atomic_text=original
        full_game.A4CalibrationStore.profiles=read_profiles
        robot.close()


def a4_reopen_checks():
    from robot import colour_read, full_game, live_chess
    from robot.snapshot_vision import transform_points
    from robot.window_detection import DetecterWindow

    shape=(480,640)
    matrix=np.array([[2.,.04,-125.],[.02,1.7,237.],[0.,0.,1.]])
    raw_paper=transform_points(matrix,full_game.A4_REFERENCE_POINTS)
    corners=transform_points(matrix,[(110,-100),(310,-100),(310,100),(110,100)])
    history={}
    loaded, written = [],[]
    attrs=[
        (full_game.A4CalibrationStore,"profiles",lambda self:history.get("devices",{})),
        (full_game,"atomic_text",lambda path,text:(written.append(path),history.update(json.loads(text)))),
        (live_chess,"stable_a4_calibration",lambda frames:full_game.A4CameraCalibration(raw_paper,shape)
            if all(frame[0,0,2]==1 for frame in frames) else None),
        (colour_read,"stable_opening",lambda frames,*_:corners.copy() if frames[-1][0,0,2]==0 else None),
    ]
    original = [(module,name,getattr(module,name)) for module,name,_ in attrs]
    from robot import game_read
    original.append((game_read,"shell_from_grid",game_read.shell_from_grid))
    game_read.shell_from_grid=lambda *_:None
    for module,name,value in attrs:setattr(module,name,value)

    class Camera:
        sequence=0
        def __init__(self,paper):self.paper=paper
        def read(self):
            sleep(.04)
            self.sequence+=1
            frame=np.full((*shape,3),225 if self.paper else 140,np.uint8)
            frame[0,0]=(self.sequence%251,0,int(self.paper))
            return frame
        def release(self):pass

    def start(paper):
        root=tk.Tk()
        root.attributes("-alpha",0)
        window=DetecterWindow(root,SimpleNamespace(value=1))
        window.capture=Camera(paper)
        window._camera_key=("device","startup-replay")
        window.self_yolo=object()
        window.preview_running=True
        return root,window
    try:
        root,window=start(True)
        try:
            assert wait(root,lambda:window.camera_calibration_status=="A4 九点已识别",12)
            assert not written and window.camera_calibration is None
            window.capture.paper=False
            assert wait(root,lambda:window.camera_calibration_status=="A4 已保存",15),window.camera_calibration_issue
            assert len(written)==1 and window.camera_calibration.saved_pose is not None
        finally:
            window.close()
        root,window=start(False)
        try:
            assert window.camera_calibration is None
            assert wait(root,lambda:window.camera_calibration_status=="A4 已恢复",15),window.camera_calibration_issue
            assert not window.camera_calibration_issue and len(written)==1
        finally:
            window.close()
        return {"camera_window_saved_after_sheet_removed":True,"new_camera_window_restored_without_paper":True,
                "duplicate_saves":len(written)-1,"write_model":"recorded"}
    finally:
        for module,name,value in original:setattr(module,name,value)


def pulse_xy_checks():
    root=tk.Tk()
    root.attributes("-alpha",0)
    old_loop=tk.Misc.mainloop
    tk.Misc.mainloop=lambda *_: None
    try:
        board=control.RobotSerialPortWindow(SimpleNamespace(value=1),lambda:None,parent=None,root=root)
    finally:
        tk.Misc.mainloop=old_loop
    try:
        seed=(198.,-100.,55.)
        expected=(203.,-96.,51.)
        pulses=board.resolve_pose(expected)[1]
        xyz=vacuum.estimate_settled_xyz(board.resolve_pose,pulses,seed)
        error=float(np.linalg.norm(np.subtract(expected,xyz)))
        assert error<.7, (xyz,expected)
        assert vacuum.estimate_settled_xyz(board.resolve_pose,(100.,100.,100.),seed) is None
        wire=Wire()
        board.serial=wire
        board.connecting=board.link_ready=True
        board.last_cartesian_point=None
        board.last_engine_list=list(pulses)
        board.motion_until=0
        board._pulse_xyz_anchor=seed
        def shown():
            board.update_link_label()
            return "脉冲估算" in board.z_readout.cget("text")
        assert wait(root,shown,4)
        assert board.last_cartesian_point is None and not wire.events
        return {"configured_surface_inverse":True,"simulated_runtime_error_mm":error,
                "display_is_estimated":True,"estimated_not_motion_reference":True,"physical_commands":0}
    finally:
        root.destroy()


def pickup_xy_checks():
    from robot.full_game import A4CameraCalibration, A4_REFERENCE_POINTS, ConfirmedSession, pickup_axes
    from robot.snapshot_vision import STEP_X,STEP_Y,VisionUncertain,grid_point,transform_points
    from robot import manual_chess

    robot = manual_chess.ManualRobot()
    try:
        reference=np.asarray(A4_REFERENCE_POINTS,dtype=np.float32)
        world_to_image=np.array([[1.9,.04,16.0],[-.07,1.7,132], [.00014,-.0002,1.]])
        paper_uv=transform_points(world_to_image,reference)
        camera=A4CameraCalibration(paper_uv,(480,640,3))
        assert camera.max_error_mm < .001
        assert np.allclose(transform_points(camera.matrix,paper_uv),reference,atol=.001)
        points=paper_uv.copy()
        points[4]+=19
        try:
            A4CameraCalibration(points,(480,640,3))
        except ValueError:
            pass
        else:
            raise AssertionError("displaced calibration dot accepted")
        # Emulate an exact board transform in the same registered camera plane.
        axes=pickup_axes(robot)
        origin=np.asarray(robot.square_xyz((0,0))[:2])
        translation=origin-axes @ grid_point((0,0))
        grid_world=np.eye(3)
        grid_world[:2,:2]=axes
        grid_world[:2,2]=translation
        image_to_grid=np.linalg.inv(world_to_image @ grid_world)
        square=(1,7)
        base=grid_point(square)
        frame=np.zeros((480,640,3),dtype=np.uint8)
        def image(delta):
            flat = np.full((512,512,3),65,dtype=np.uint8)
            cv2.circle(flat, tuple(map(int,np.rint(np.add(base,delta)*16))), 19*16,
                       (190,190,190), -1, cv2.LINE_AA, shift=4)
            return SimpleNamespace(raw=frame,rectified=flat)
        import cv2
        view=SimpleNamespace(points={square:base},matrix=image_to_grid,top_inverse=np.eye(2,3))
        session=SimpleNamespace(view=view,coordinate_robot=robot,typed=SimpleNamespace(detector=None),
                                camera_calibration=camera)
        expected_offset=axes @ (3.,-5.)
        centers, offsets=ConfirmedSession.coordinates(session,image((3,-5)),{square:"c"},
            require=(square,),samples=(image((3.2,-5.12)),image((2.8,-4.9))))
        expected=np.asarray(robot.square_xyz(square)[:2])+expected_offset
        assert np.allclose(offsets[square],expected_offset,atol=.45)
        assert np.allclose(centers[square][1][:2],expected,atol=.45)
        try:
            ConfirmedSession.coordinates(session,image((3,-5)),{square:"c"},require=(square,),
                samples=(image((3,-5)),image((-4,3))))
        except VisionUncertain:
            pass
        else:
            raise AssertionError("unstable pickup center was accepted")
        session.camera_calibration=None
        centers, offsets=ConfirmedSession.coordinates(session,image((3,-5)),{square:"c"},require=(square,))
        assert np.allclose(offsets[square],expected_offset,atol=.45)
        # Derive the old sample's image residual by undoing its fixed axis swap.
        old=np.array((142.6971563722469,49.05180719720077))
        from robot.snapshot_vision import PX_PER_MM
        nominal=np.asarray(robot.square_xyz(square)[:2])
        corrected=nominal+axes @ ((old-nominal)[::-1]*PX_PER_MM)
        return {"pdf_points":A4_REFERENCE_POINTS,"fit_max_error_mm":camera.max_error_mm,
                "actual_board_axes":axes.tolist(),"b7_nominal_mm":nominal.tolist(),
                "old_logged_xy_mm":old.tolist(),"same_residual_corrected_xy_mm":corrected.tolist(),
                "unstable_center_blocked":True,"invalid_calibration_blocked":True,"physical_commands":0}
    finally:
        robot.close()


def fixed_capture_checks():
    from robot.chess_transfer import FIXED_STORAGE
    from robot.full_game import ConfirmedSession, flatten, manual
    from threading import Event

    source, target = (7,7),(4,7)
    before = {source:"c",target:"P"}
    middle = {source:"c"}
    final = {target:"c"}
    state={"move":[source,target],"before":flatten(before),"middle":flatten(middle),
           "final":flatten(final),"slot":("fixed",0,FIXED_STORAGE),"step":""}
    calls = []
    frame = SimpleNamespace(rectified=None)
    class FakeArm:
        start_point = (70,120,50)
        client = SimpleNamespace(settimeout=lambda _: None)
        def connect_robot(self): return 0
        def close(self): pass
        def square_xyz(self, square): return (*square, 19.)

    def wait_user():
        raise AssertionError("capture paused for storage confirmation")

    def command(_arm, command, **_):
        if command.startswith("chess prepare "):
            assert state["pickup_xyz"]=={"H7":(*source,14),"E7":(target[0]+1,target[1]-2,14)}
            assert state["landing_xyz"]==(*target,19)
            calls.append(json.loads(command[len("chess prepare "):]))
        else:
            calls.append(command)

    session = SimpleNamespace(
        emit=lambda *_: None,
        settings=SimpleNamespace(heights=lambda: (14,19), record=lambda _: None,
                                 mark=lambda *item: calls.append(item)),
        watch=None, recheck=Event(), wait_user=wait_user,
        wait_snapshot=lambda *_a,**_k: frame, stable_photos=lambda _: [frame]*3,
        view=SimpleNamespace(differences=lambda *_: {}),
        coordinates=lambda *_a,**_k: (
            {source:(None,(*source,19),True),target:(None,(target[0]+1,target[1]-2,19),True)},
            {source:(0,0),target:(1,-2)}),
        command=command,
    )
    session.pickup_sample=lambda *args:ConfirmedSession.pickup_sample(session,*args)
    old_robot = manual.ManualRobot
    manual.ManualRobot = FakeArm
    try:
        assert ConfirmedSession.execute(session,state,frame,"capture") is frame
    finally:
        manual.ManualRobot = old_robot
    stages = calls[0]
    assert stages[0][1] == ["move",target[0]+1,target[1]-2,14.]
    assert stages[1][1] == ["move",198.,-200.,55.]
    assert stages[1][2] == ["down"]
    assert stages[3][1] == ["move",*target,19.]
    assert stages[3][-1] == ["move",*vacuum.PARK_POINT]
    assert calls[1:] == ["chess step 0","chess step 1","chess step 2","chess step 3"]
    return {"captured_drop_mm":FIXED_STORAGE, "ordinary_destination_is_board":True,
            "capture_continues_without_storage_confirmation":True,
            "pickup_and_grid_landing_share_preflight_sample":True, "physical_commands":0}


def single_trial_checks():
    from threading import RLock
    from robot import chess_transfer, manual_chess

    root = tk.Tk()
    root.attributes("-alpha",0)
    actions = []
    reserved = []
    class FakeController:
        connecting = True
        wire_lock = RLock()
        serial = Wire()
        last_cartesian_point = (198,-200,55)
        _vacuum_output = None
        def require_motion(self): pass
        def motion_wait(self, seconds): actions.append(("wait",seconds))
        def write_pwm(self, data): return self.serial.write(data)
        def pause(self): actions.append(("stop",))
        def current_calibration_position(self):
            return self.last_cartesian_point, (1500,1500,1500)
        def run_motion(self, label, work, done):
            done(work())
            return True
        def prepare_segmented_transfer(self, stages):
            return vacuum.segmented_transfer(stages,self.last_cartesian_point)
        def execute_plan(self, route):
            assert all(step[0]=="move" for step in route)
            actions.extend(route)
            self.last_cartesian_point = route[-1][1:]

    class TrialSettings:
        def __init__(self, directory): pass
        def read(self): return {"slots":{"fixed":[{"state":"occupied"}]}}
        def heights(self): return 14,19
        def reserve(self, *, side): reserved.append((side,"reserved"))
        def mark(self, side, index, value): reserved.append((side,value))

    class Robot:
        start_point = (70,120,50)
        def square_xyz(self, square):
            assert square==(7,7)
            return 276,48.3,19
        def close(self): pass

    prev_store,prev_robot=chess_transfer.Settings,manual_chess.ManualRobot
    chess_transfer.Settings,manual_chess.ManualRobot=TrialSettings,Robot
    try:
        board=FakeController()
        vacuum.open_capture_trial(root,board,control.ROOT)
        top=board._vacuum_capture_dialog
        body=top.winfo_children()[0]
        selector=next(w for w in body.winfo_children() if w.winfo_class()=="TCombobox")
        primary,secondary=[w for w in body.winfo_children() if w.winfo_class()=="TButton"]
        assert len(selector.cget("values"))==90
        selector.set("H7")
        primary.invoke()
        assert board.last_cartesian_point == (276,48.3,14)
        assert not board.serial.events and not reserved
        assert primary.cget("text") == "确认轻贴，吸取搬运"
        secondary.invoke()
        assert board.last_cartesian_point[:2] == (276,48.3) and board.last_cartesian_point[2]>=65
        assert not board.serial.events and not reserved
        primary.invoke()
        reach=len(actions)
        primary.invoke()
        assert actions[reach] == ("wait",1.5)
        assert ("move",198.,-200.,55.) in actions[reach:]
        assert board.last_cartesian_point == vacuum.PARK_POINT
        assert board.serial.events == [[(3,2500),(4,2500)],[(3,2500),(4,1500)],[(3,1500),(4,1500)]]
        assert not reserved
        return {"selected_square":"H7","no_suction_before_confirmation":True,
                "vertical_cancel":True,"drop_mm":[198,-200,55],"park_mm":vacuum.PARK_POINT,
                "legacy_occupied_fixed_slot_allowed":True,"physical_commands":0}
    finally:
        chess_transfer.Settings,manual_chess.ManualRobot=prev_store,prev_robot
        root.destroy()


def native_trial_checks():
    from robot import chess_transfer
    from robot.pulse_limits import load_limits
    root=tk.Tk()
    root.attributes("-alpha",0)
    prev_loop=tk.Misc.mainloop
    tk.Misc.mainloop=lambda *_: None
    try:
        board=control.RobotSerialPortWindow(SimpleNamespace(value=1),lambda:None,parent=None,root=root)
    finally:
        tk.Misc.mainloop=prev_loop
    serial=Wire()
    board.serial=serial
    board.connecting=board.link_ready=True
    board.last_cartesian_point=(198,-200,55)
    board.last_engine_list=[1500]*3
    board.cancel_motion.clear()
    board.motion_wait=lambda _: board.require_motion()
    old_store=chess_transfer.Settings
    class Store(old_store):
        def read(self):
            data=super().read()
            data["slots"]["fixed"][0]["state"]="occupied"
            return data
        def reserve(self, *, side):
            raise AssertionError("fixed trial tried to reserve storage")
        def mark(self, side, index, state):
            raise AssertionError("fixed trial tried to set occupancy")
    chess_transfer.Settings=Store

    def pump_packets():
        return [event for event in serial.events if isinstance(event,list) and event[0][0]>=3]
    try:
        vacuum.open_capture_trial(root,board,control.ROOT)
        top=board._vacuum_capture_dialog
        children=top.winfo_children()[0].winfo_children()
        selector=next(w for w in children if w.winfo_class()=="TCombobox")
        primary=next(w for w in children if w.winfo_class()=="TButton")
        selector.set("H7")
        for count in (0,1):
            primary.invoke()
            assert wait(root,lambda: primary.cget("text")=="确认轻贴，吸取搬运",10), [w.cget("text") for w in children if w.winfo_class()=="TLabel"]
            assert len(pump_packets())==count*3
            contact=board.last_cartesian_point
            assert contact[2]==Store(control.ROOT).heights()[0]
            primary.invoke()
            assert wait(root,lambda:primary.cget("text")=="对准棋子" and not board.action_lock.locked(),10)
            assert board.last_cartesian_point==vacuum.PARK_POINT
        assert pump_packets()==[[(3,2500),(4,2500)],[(3,2500),(4,1500)],[(3,1500),(4,1500)]]*2
        return {"native_worker_callbacks":True,"actual_calibration":True,"mock_wire":True,
                "contact":contact,"consecutive_transfers_without_storage_confirmation":2}
    finally:
        chess_transfer.Settings=old_store
        board.connecting=False
        root.destroy()


def pickupcontact_checks():
    from threading import Lock
    from robot.chess_transfer import open_setup
    root = tk.Tk()
    root.attributes("-alpha", 0)
    folder = ROOT / "contact"
    legacy = folder / "xiangqi_pickup_offset.json"
    previous = legacy.read_text(encoding="utf-8")
    saved = {}
    original_read, original_save = Settings.read, Settings.save

    def read(store):
        return saved.copy() if saved else original_read(store)

    def save(store, config):
        saved.update(config)

    Settings.read, Settings.save = read, save
    settings = Settings(folder)
    assert settings.heights() == (16,21)
    controller = SimpleNamespace(root=root, service=None, action_lock=Lock(),
                                 require_motion=lambda: None, motion_pending=lambda: False,
                                 current_calibration_position=lambda: ((276,48.3,15.25),None))
    try:
        open_setup(controller, folder)
        dialog = controller._tray_dialog
        box = dialog.winfo_children()[0]
        fields = {int(w.grid_info()["row"]):w for w in box.winfo_children()
                  if w.winfo_class()=="TSpinbox"}
        buttons = {w.cget("text"):w for w in box.winfo_children() if w.winfo_class()=="TButton"}
        field = fields[1]
        save = buttons["保存高度和收纳侧"]
        teach = buttons["读取当前目标 Z"]
        assert field.get() == "16" and float(field.cget("increment")) == .5
        field.set("15.5")
        save.invoke()
        assert Settings(folder).heights() == (15.5,21)
        field.set("4.5")
        save.invoke()
        assert Settings(folder).heights() == (15.5,21)
        controller.service = object()
        field.set("15")
        save.invoke()
        assert Settings(folder).heights() == (15.5,21)
        controller.service = None
        teach.invoke()
        assert field.get() == "15.25" and settings.heights() == (15.5,21)
        save.invoke()
        assert Settings(folder).heights() == (15.25,21)
        assert legacy.read_text(encoding="utf-8") == previous
        park=(70,120,50)
        lift, land = transfer((276,48.3,15.25),(243,0,21),park)
        assert lift == [("move",276,48.3,51),("move",276,48.3,15.25),("pick",),("move",276,48.3,51)]
        assert land[:3] == [("move",243,0,51),("move",243,0,21),("down",)]
        tray_lift, _ = transfer((276,48.3,15.25),(175,-120,14),park,clearance_z=21)
        assert tray_lift[0][-1] == 51
        return {"legacy_contact_mm":16, "adjusted_contact_mm":15.5, "taught_contact_mm":15.25,
                "place_mm":21, "clearance_mm":51, "lower_limit_blocked":True,
                "busy_setting_blocked":True, "legacy_preserved":True}
    finally:
        Settings.read, Settings.save = original_read, original_save
        root.destroy()


def reset_checks():
    from robot.pulse_limits import load_limits
    control.load_limits = lambda _: load_limits(ROOT / "settings")
    neutral = [(3,1500),(4,1500)]
    grip = [(3,2500),(4,2500)]
    report = {}
    for name, scale, size in (("serial", 1.33, "960x720"), ("hid", 2.0, "960x720")):
        root = tk.Tk()
        root.tk.call("tk", "scaling", scale)
        root.attributes("-alpha", 0)
        previous = tk.Misc.mainloop
        tk.Misc.mainloop = lambda *_: None
        try:
            board = control.RobotSerialPortWindow(SimpleNamespace(value=1), lambda: None,
                                                 parent=None, root=root)
        finally:
            tk.Misc.mainloop = previous
        root.geometry(size)
        board.poll_flow()
        wire = Wire(name == "hid")
        if name == "hid":
            port = HidPort(b"offline")
            port._handle = wire
        else:
            port = wire
        board.serial = port
        board.link_ready = board.connecting = True
        board.link_detail = "USB 写入成功，未在 2 秒内收到板卡状态回包"
        board.update_link_label()
        root.update()
        label = board.link_label
        assert label.winfo_ismapped()
        assert label.winfo_height() >= label.winfo_reqheight(), (name,label.winfo_height(),label.winfo_reqheight())
        bottom = label.winfo_rooty() + label.winfo_height()
        assert bottom <= label.master.winfo_rooty() + label.master.winfo_height()
        assert bottom <= board.sendbutton.winfo_rooty(), (name,bottom,board.sendbutton.winfo_rooty())
        assert bottom <= root.winfo_rooty()+root.winfo_height()
        label_size = [label.winfo_width(), label.winfo_height()]

        def dialog_widgets():
            board._vacuum_settings_button.invoke()
            root.update()
            dialog = board._vacuum_dialog
            panel = dialog.winfo_children()[0]
            buttons = {str(w.cget("text")):w for w in panel.winfo_children() if w.winfo_class()=="TButton"}
            inputs = [w.get() for w in panel.winfo_children() if w.winfo_class()=="TEntry"]
            return dialog, buttons, inputs

        dialog, buttons, inputs = dialog_widgets()
        buttons["重置泵阀"].invoke()
        assert wait(root, lambda: bool(wire.events) and not board.action_lock.locked(), 3)
        assert wire.events == [neutral] and dialog.winfo_exists()
        assert [w.get() for w in dialog.winfo_children()[0].winfo_children() if w.winfo_class()=="TEntry"] == inputs
        assert wait(root, lambda: any("已发送" in str(w.cget("text")) for w in dialog.winfo_children()[0].winfo_children()
                                      if w.winfo_class()=="TLabel"), 3)
        wire.events.clear()
        board.link_ready = False
        board.cancel_motion.set()
        buttons["重置泵阀"].invoke()
        assert wait(root, lambda: bool(wire.events) and not board.action_lock.locked(), 3)
        assert wire.events == [neutral] and board.cancel_motion.is_set()
        assert wait(root, lambda: any("已发送" in str(w.cget("text")) for w in dialog.winfo_children()[0].winfo_children()
                                      if w.winfo_class()=="TLabel"), 3)

        board.link_ready = True
        board.cancel_motion.clear()
        wire.events.clear()
        buttons["试吸"].invoke()
        assert wait(root, lambda: grip in wire.events, 4), wire.events
        dialog.tk.call(dialog.protocol("WM_DELETE_WINDOW"))
        assert wait(root, lambda: not dialog.winfo_exists(), 6)
        assert wire.events[0]==grip and wire.events[-1]==neutral
        assert all(event==neutral for event in wire.events[1:]), wire.events
        assert not board.action_lock.locked()
        root.update()

        dialog, buttons, _ = dialog_widgets()
        damaged = wire.write
        def short_write(_):
            raise OSError("simulated disconnect")
        wire.write = short_write
        dialog.tk.call(dialog.protocol("WM_DELETE_WINDOW"))
        assert wait(root, lambda: any("发送失败" in str(w.cget("text")) for w in dialog.winfo_children()[0].winfo_children()
                                      if w.winfo_class()=="TLabel"), 3)
        assert dialog.winfo_exists()
        wire.write = damaged
        dialog.tk.call(dialog.protocol("WM_DELETE_WINDOW"))
        assert wait(root, lambda: not dialog.winfo_exists(), 5)
        assert wire.events[-1]==neutral
        report[name] = {"scale": scale, "status_label_px": label_size,
                        "explicit_reset": True, "reset_while_paused": True,
                        "close_interrupts_grip": True, "failed_reset_visible": True, "profile_preserved": True}
        root.destroy()
    return report


def board_ui_checks():
    from robot import chess
    from robot.live_chess import BoardPanel, move_text
    root = tk.Tk()
    root.attributes("-alpha", 0)
    root.geometry("900x620")
    root.rowconfigure(0, weight=1)
    root.columnconfigure(0, weight=1)
    owner = SimpleNamespace(
        root=root, closed=False, camera_label_now="LRCP G480P", board_job=(object(),object()),
        connect_flag=True, chess_board_ready=True, game_message="", detect_flag=True,
        opening_hint="", preview_points={}, preview_states={},
    )
    panel = BoardPanel(owner)
    panel.stage.grid(row=0,column=0,sticky="nsew")
    panel.visible = True
    game = panel.game
    opening = manual.ManualGame(2).history[0]
    game.event("ready", opening)
    panel.refresh()
    root.update()
    assert panel.head.cget("text")=="轮到红方"
    assert not panel.hint.winfo_manager() and not panel.record.winfo_manager()

    a,b=(0,3),(0,4)
    red = manual.legal_move(opening,tuple(chess.parse(manual.square_name(p)) for p in (a,b))).rotate()
    game.event("red",((a,b),red))
    panel.refresh()
    root.update()
    assert panel.head.cget("text")=="黑方思考中"
    assert "红兵" in panel.record.cget("text") and "A3 → A4" in panel.record.cget("text")
    assert panel.canvas.find_withtag("last_move")
    black_move=(7,9),(6,7)
    game.event("black",(black_move,red))
    panel.refresh()
    root.update()
    assert panel.head.cget("text")=="黑方走棋中"
    assert panel.record.cget("text").startswith("本步  黑")
    assert "H9 → G7" in panel.record.cget("text")
    assert panel.canvas.itemcget(panel.canvas.find_withtag("last_move")[0],"dash")
    game.event("notice",("请复核吸嘴后继续。","resume"))
    panel.refresh()
    root.update()
    assert panel.hint.winfo_ismapped() and panel.button.cget("text")=="继续对弈"

    black = manual.legal_move(red.rotate(),tuple(chess.parse(manual.square_name((8-x,9-y))) for x,y in black_move))
    game.event("ready",black)
    panel.refresh()
    root.update()
    assert panel.head.cget("text")=="轮到红方"
    assert panel.record.cget("text").startswith("上一步  黑")
    assert "H9 → G7" in panel.record.cget("text") and not panel.hint.winfo_manager()
    assert panel.canvas.itemcget(panel.canvas.find_withtag("last_move")[0],"dash")==""
    game.coordinates={(6,7):((120,120),(180,35,21),True)}
    panel.choose((6,7))
    panel.refresh()
    root.update()
    assert "H9 → G7" in panel.record.cget("text") and "mm" in panel.detail.cget("text")
    assert panel.record.winfo_rooty()+panel.record.winfo_height() <= panel.canvas.winfo_rooty()
    result={"red_and_black_turns":True,"pending_and_last_move":True,"board_arrow":True,
            "contextual_hint":True,"coordinates_on_selection":True,"chess_window_px":[root.winfo_width(),root.winfo_height()]}
    owner.closed = True
    root.destroy()
    return result


def correction_checks():
    from threading import Event
    from robot.live_chess import BoardPanel
    root=tk.Tk()
    root.attributes("-alpha",0)
    event=Event()
    b6,b7=(1,6),(1,7)
    owner=SimpleNamespace(root=root,closed=False,camera_label_now="replay", board_job=None,
                          connect_flag=True,chess_board_ready=True,game_message="",detect_flag=True,
                          opening_hint="开局待核对格位 B6、B7",preview_points={},
                          preview_states={b6:2,b7:0})
    panel=BoardPanel(owner)
    panel.stage.grid()
    panel.visible=True
    old_popup=tk.Menu.tk_popup

    def select_menu(menu, *_):
        if selected[0]=="空格":
            menu.invoke(0)
        else:
            idx=next(i for i in range(menu.index("end")+1) if menu.entrycget(i,"label")=="黑方")
            submenu=menu.nametowidget(menu.entrycget(idx,"menu"))
            idx=next(i for i in range(submenu.index("end")+1) if submenu.entrycget(i,"label")==manual.PIECES["c"])
            submenu.invoke(idx)

    selected=["空格"]
    tk.Menu.tk_popup=select_menu
    try:
        panel.refresh()
        assert panel.display_cells[b6]=="-"
        panel.choose(b6)
        selected[0]="黑炮"
        panel.choose(b7)
        assert panel.game.opening_edits=={b6:None,b7:"c"}
        owner.preview_states={b6:2,b7:0,(0,3):1}
        panel.refresh()
        assert b6 not in panel.display_cells and panel.display_cells[b7]=="c"
        owner.board_job=(Event(),event)
        panel.game.event("setup",({b7:"c"},False,{b6:0}))
        panel.refresh()
        assert panel.display_cells[b6]=="?" and panel.button.instate(("disabled",))
        selected[0]="空格"
        panel.choose(b6)
        panel.button.invoke()
        assert event.is_set() and owner.position_draft=={b7:"c"}
        return {"opening_menu":True,"preview_correction_survives_refresh":True,
                "empty_and_piece_choices":True,"setup_unknown_can_be_corrected":True}
    finally:
        tk.Menu.tk_popup=old_popup
        owner.closed=True
        root.destroy()


def park_checks():
    import socket
    from threading import Thread
    from robot.chess_board import load_piece_top_z

    root = tk.Tk()
    root.attributes("-alpha",0)
    original = tk.Misc.mainloop
    tk.Misc.mainloop = lambda *_: None
    try:
        board=control.RobotSerialPortWindow(SimpleNamespace(value=1),lambda:None,parent=None,root=root)
    finally:
        tk.Misc.mainloop=original
    root.geometry("960x720")
    board.poll_flow()
    root.update()
    button=board._park_button
    assert button.winfo_ismapped() and button.cget("text")=="一键停靠"
    assert button.winfo_rootx()+button.winfo_width() <= button.master.master.winfo_rootx()+button.master.master.winfo_width()

    wire = Wire()
    board.serial = wire
    board.connecting = board.link_ready = True
    board.cancel_motion.clear()
    board.motion_wait=lambda _: board.require_motion()
    notes,targets=[],[]
    board.show_status=notes.append
    original_send=board.send_pose
    def log_pose(pose, duration=None, point=None):
        targets.append(point)
        return original_send(pose,duration,point)
    board.send_pose=log_pose
    listener=socket.socket()
    listener.bind(("127.0.0.1",0))
    listener.listen(2)
    listener.settimeout(.15)
    board.service=listener
    worker=Thread(target=board.serve,args=(listener,),daemon=True)
    worker.start()

    def finished():
        return not getattr(board,"_park_requested",False) and board.connection is None
    try:
        board.last_cartesian_point=None
        board.last_engine_list=[None]*3
        button.invoke()
        assert wait(root,lambda:finished() and any("吸嘴起点未知" in q for q in notes),5),notes
        assert not wire.events and not targets and board.service is listener
        start=(198.0,-100.0,19.0)
        board.last_cartesian_point=start
        board.last_engine_list=list(board.resolve_pose(start)[1])
        button.invoke()
        assert wait(root,lambda:finished() and any("停靠完成" in q for q in notes),10),notes
        assert board.last_cartesian_point==vacuum.PARK_POINT
        assert board.service is listener and board.current_calibration_position()[0]==vacuum.PARK_POINT
        assert targets[0][:2]==start[:2] and targets[-1]==vacuum.PARK_POINT
        top=load_piece_top_z(Path(control.ROOT))
        for before,after in zip((start,*targets),targets):
            if before[:2]!=after[:2]:
                assert before[2]==after[2] and after[2]>=top+35
        assert wire.events and all(isinstance(p,list) and all(axis<3 for axis,_ in p) for p in wire.events)
        captured=len(wire.events)
        board.do_command("chess ready")
        assert len(wire.events)==captured
        board._chess_path={"index":1,"peer":board.connection,"timer":None}
        try:
            board.park_nozzle()
        except ValueError:
            pass
        else:
            raise AssertionError("park accepted pending chess path")
        board._chess_path=None
        assert len(wire.events)==captured
        service_waypoints=len(targets)
        board.service=None
        listener.close()
        worker.join(timeout=1)
        start=(198.,-100.,45.)
        board.last_cartesian_point=start
        board.last_engine_list=list(board.resolve_pose(start)[1])
        notes.clear()
        button.invoke()
        assert wait(root,lambda: any("停靠完成" in q for q in notes),10),notes
        assert board.last_cartesian_point==vacuum.PARK_POINT and board.service is None
        return {"visible_button":True,"local_parking":True,"unknown_start_no_motion":True,
                "active_chess_service_kept":True,"all_moves_joint_only":True,
                "preflight_used_installed_calibration":True,"ready_after_parking":True,
                "park_mm":vacuum.PARK_POINT,"service_waypoints":service_waypoints,"physical_commands":0}
    finally:
        board.service=None
        listener.close()
        worker.join(timeout=1)
        board.connecting=False
        root.destroy()


def idle_pose_checks():
    root=tk.Tk()
    root.attributes("-alpha",0)
    mainloop=tk.Misc.mainloop
    tk.Misc.mainloop=lambda *_:None
    try:
        board=control.RobotSerialPortWindow(SimpleNamespace(value=1),lambda:None,parent=None,root=root)
    finally:
        tk.Misc.mainloop=mainloop
    wire=Wire()
    board.serial=wire
    board.connecting=board.link_ready=True
    board.service=None
    pulses=tuple(board.resolve_pose(vacuum.PARK_POINT)[1])
    def set_parked():
        board.last_cartesian_point=vacuum.PARK_POINT
        board.last_engine_list=list(pulses)
        board.motion_until=0
    try:
        set_parked()
        board.pause()
        assert board.cancel_motion.is_set() and STOP in wire.events
        assert board.current_calibration_position()==(vacuum.PARK_POINT,pulses)
        board.resume_motion()
        assert not board.cancel_motion.is_set()
        board.do_command("chess ready")
        board.do_command("chess park")
        assert wire.events==[STOP]
        old_peer=object()
        board._chess_path={"peer":old_peer,"timer":None}
        board.connection=object()
        board.do_command("chess ready")
        assert board._chess_path is None and board.current_calibration_position() is not None
        set_parked()
        board.motion_until=monotonic()+5
        board.pause()
        assert board.current_calibration_position() is None
        return {"idle_stop_preserves_settled_pose":True,"resume_does_not_need_calibration":True,
                "fresh_game_discards_idle_old_plan":True,"interrupted_motion_still_invalidates_pose":True,
                "physical_commands":0}
    finally:
        board.connecting=False
        root.destroy()


def ready_probe_checks():
    import socket
    from threading import Thread
    from robot import robot_master
    from robot.window_detection import DetecterWindow

    backend = object.__new__(control.RobotSerialPortWindow)
    backend.setup_flow(lambda: None)
    backend.serial = Wire()
    backend.link_ready = backend.connecting = True
    backend.last_cartesian_point = None
    backend.last_engine_list = [None]*3
    server = socket.socket()
    server.bind(("127.0.0.1",0))
    server.listen(2)
    server.settimeout(.15)
    backend.service=server
    previous=robot_master.SERVER_ADDR
    robot_master.SERVER_ADDR=server.getsockname()
    worker=Thread(target=backend.serve,args=(server,),daemon=True)
    worker.start()
    root=tk.Tk()
    root.attributes("-alpha",0)
    window=DetecterWindow(root,SimpleNamespace(value=1))
    try:
        response=window.connect_robot(2)
        assert "吸嘴起点未知" in response and not window.connect_flag
        backend.last_cartesian_point=(70,120,55)
        backend.last_engine_list=[1500]*3
        assert window.connect_robot(2) is True and window.connect_flag
        assert not backend.serial.events
        return {"unknown_position_response_reaches_game_window":True,"checked_before_game":True,
                "known_point_allowed":True,"physical_commands":0}
    finally:
        window.close()
        backend.service=None
        server.close()
        worker.join(timeout=1)
        robot_master.SERVER_ADDR=previous


def nozzle_checks():
    from threading import Event, Thread
    from robot.pulse_limits import load_limits
    control.load_limits = lambda _: load_limits(ROOT / "settings")
    result = {}
    for dpi in (1.33, 2.0):
        root = tk.Tk()
        root.tk.call("tk","scaling",dpi)
        root.attributes("-alpha",0)
        original = tk.Misc.mainloop
        tk.Misc.mainloop = lambda *_: None
        try:
            board = control.RobotSerialPortWindow(SimpleNamespace(value=1),lambda:None,parent=None,root=root)
        finally:
            tk.Misc.mainloop = original
        root.geometry("960x720")
        port = Wire()
        board.serial = port
        board.connecting = board.link_ready = True
        board.cancel_motion.clear()
        board.last_engine_list = [None]*3
        release_wait = Event()
        def motion_wait(_):
            if not release_wait.wait(4):
                raise RuntimeError("test wait expired")
        board.motion_wait = motion_wait
        point = (198.,-100.,21.)
        pose = ((0.,0.,0.), (1500,1500,1500), 198.)
        worker = Thread(target=lambda: board.send_pose(pose, duration=300, point=point))
        label = board.z_readout
        board.update_link_label()
        assert "—" in label.cget("text")
        worker.start()
        assert wait(root,lambda: "运动中" in label.cget("text"), 2)
        assert all(token in label.cget("text") for token in ("X 198.0","Y -100.0","Z 21.0","mm"))
        assert label.winfo_width() >= label.winfo_reqwidth()
        assert board.z_up.winfo_ismapped()
        assert board.z_up.winfo_rootx()+board.z_up.winfo_width() <= root.winfo_rootx()+root.winfo_width()
        release_wait.set()
        worker.join(2)
        assert wait(root,lambda: "Z 21.0" in label.cget("text") and "运动中" not in label.cget("text"), 2)
        board.send_pose(pose, duration=300, point=(198.,-100.,22.))
        assert wait(root,lambda: "Z 22.0" in label.cget("text"), 2)
        board.write_pwm(b"{#003P1500T0200!#004P1500T0200!}")
        assert "Z 22.0" in label.cget("text")
        board.write_pwm(b"{#000P1500T0200!}")
        assert wait(root,lambda: "—" in label.cget("text"), 2)
        board.send_pose(pose, duration=300, point=point)
        board.pause()
        assert wait(root,lambda: "—" in label.cget("text"), 2)
        board.serialclose()
        assert wait(root,lambda: "—" in label.cget("text"), 2)
        result[str(dpi)] = {"target_during_motion":True,"new_z":True,"raw_command_clears":True,"stop_clears":True,"disconnect_clears":True,"fits":True}
        root.destroy()
    return result


def opening_preview_checks():
    from robot.full_game import ConfirmedSession
    from robot.live_chess import BoardPanel, preview_layout
    from robot.colour_read import ColourReader, colours
    from robot.game_read import cells_from
    from robot.snapshot_vision import VisionUncertain
    from robot.vision_chess import Snapshot, opening_positions, legal_plays

    position=manual.ManualGame(2).history[0]
    opening=opening_positions(position)
    indices=cells_from(opening)
    legal=legal_plays(position)
    def layout(cells):
        return {(i%9,i//9):k for i,k in enumerate(colours(cells_from(cells)))}
    moved=opening.copy()
    moved[(2,4)]=moved.pop((2,3))
    session=object.__new__(ConfirmedSession)
    session.assign_opening=True
    session.colour_points=None
    session.reader=object.__new__(ColourReader)
    session.reader.anchor=None
    session.view=SimpleNamespace(differences=lambda *_:{"board":0.})
    assigned=[]
    session.coordinates=lambda fresh,board:assigned.append(board.copy())
    class UnknownGlyphs:
        @staticmethod
        def observe(*_,**__):
            raise AssertionError("opening should assign identities from standard setup")
    session.typed=UnknownGlyphs()

    def observe(cells, unclear=()):
        states=np.array(colours(cells_from(cells)))
        distribution=np.eye(3)[states]
        for index in unclear:
            distribution[index]=(.34,.33,.33)
        session.reader.inspect=lambda *_:(distribution,np.zeros((90,1,1,1)),np.ones(90,dtype=bool))
        frames=iter([Snapshot(monotonic(),np.full((8,8,3),k,np.uint8),np.zeros((8,8,3))) for k in (1,2,3,4)])
        session.snapshot=lambda _:next(frames,None)
        return next(frames)

    accepted, _, reason=session.read_position(observe(opening),expected=indices)
    assert accepted and not reason and assigned[-1][(2,0)]=="B"
    rejected, _, reason=session.read_position(observe(moved),expected=indices)
    assert rejected is None and "C3" in reason and "C4" in reason
    rejected, _, reason=session.read_position(observe(opening,(2,)),expected=indices)
    assert rejected is None and "C0" in reason
    candidate, _, _=session.read_position(observe(moved),previous=indices,plays=legal)
    assert candidate==((2,3),(2,4)) and assigned[-1][(2,4)]=="P"
    assert preview_layout(layout(moved),opening,legal)[(2,4)]=="P"
    unfamiliar=opening.copy()
    unfamiliar[(0,5)]=unfamiliar.pop((0,3))
    assert preview_layout(layout(unfamiliar),opening,legal)[(0,5)]=="+"

    root=tk.Tk()
    root.attributes("-alpha",0)
    root.geometry("900x620")
    root.columnconfigure(0,weight=1);root.rowconfigure(0,weight=1)
    owner=SimpleNamespace(root=root,closed=False,camera_label_now="LRCP",
                          board_job=None, connect_flag=False,chess_board_ready=True,
                          game_message="",detect_flag=True,opening_hint="",
                          preview_points={},preview_states=layout(opening))
    board=BoardPanel(owner)
    board.stage.grid(row=0,column=0,sticky="nsew")
    board.visible=True
    board.game.phase="error"
    board.refresh()
    root.update()
    assert board.display_cells[(2,3)]=="P"
    owner.preview_states=layout(moved)
    board.refresh()
    root.update()
    assert (2,3) not in board.display_cells and board.display_cells[(2,4)]=="P"
    assert (2,3) in board.game.cells and (2,4) not in board.game.cells
    owner.closed=True
    root.destroy()
    return {"opening_assigns_known_identity":True,"moved_piece_blocks_opening":True,
            "unclear_occupancy_blocks_opening":True,"legal_first_move":True,
            "paused_board_updates":True,"preview_preserves_confirmed_game":True}


def arbitrary_checks():
    import io
    from threading import Event
    from robot.position_setup import initial_position, review_chips, KEY_NAME
    from robot import position_setup
    from robot.pikafish_game import EngineGame
    from robot.full_game import GridBoardView, positioned_view
    from robot.vision_chess import opening_positions

    opening=opening_positions(manual.ManualGame(2).history[0])
    _, fen=initial_position(opening)
    assert fen=="rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",fen
    cells={(4,0):"K",(3,9):"k",(1,3):"R",(8,6):"r",(4,6):"p"}
    physical,fen=initial_position(cells,black=True)
    assert opening_positions(physical)==cells
    game=EngineGame(2,Event())
    game.fen=fen
    game.history=(physical.rotate(),)
    try:
        turn=game.prepare_black()
        assert turn.black_move and opening_positions(turn.red_position)==cells
        game.commit(turn)
        assert len(game.moves)==1
    finally:
        game.close()
    cells={(4,0):"K",(3,9):"k",(1,3):"R",(8,6):"r",(4,6):"p"}
    physical,fen=initial_position(cells)
    game=EngineGame(2,Event())
    game.fen=fen
    game.history=(physical,)
    try:
        turn=game.prepare((1,3),(1,4))
        assert turn.black_move
    finally:
        game.close()

    try:
        initial_position({(4,0):"K",(4,9):"k"})
    except ValueError:
        pass
    else:
        raise AssertionError("accepted facing kings")
    view=positioned_view(np.float32(((0,0),(511,0),(511,511),(0,511))), np.zeros((512,512,3),np.uint8),cells)
    assert isinstance(view,GridBoardView) and len(view.points)==90 and len(view.masks)==90

    handled=[]
    os.environ[KEY_NAME]="qa-placeholder"
    original=position_setup.urlopen
    def fake(request,timeout):
        body=json.loads(request.data)
        assert request.full_url==position_setup.TOKENHUB and body["model"]==position_setup.MODEL and timeout==18
        assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        handled.append(1)
        return io.BytesIO(json.dumps({"choices":[{"message":{"content":'{"C0":"B","C6":"P"}'}}]}).encode())
    position_setup.urlopen=fake
    try:
        assert review_chips(np.zeros((90,72,72,3),np.uint8),{2:1,56:2})=={2:"B",56:"p"}
    finally:
        position_setup.urlopen=original
        os.environ.pop(KEY_NAME,None)
    assert handled
    from robot.live_chess import BoardPanel
    root=tk.Tk()
    root.attributes("-alpha",0)
    root.geometry("900x620")
    root.columnconfigure(0,weight=1);root.rowconfigure(0,weight=1)
    answer=Event()
    owner=SimpleNamespace(root=root,closed=False,camera_label_now="LRCP",
                          board_job=(Event(),answer),connect_flag=True,chess_board_ready=True,
                          game_message="",detect_flag=True,opening_hint="",preview_points={},preview_states={})
    panel=BoardPanel(owner)
    panel.stage.grid(row=0,column=0,sticky="nsew")
    panel.visible=True
    partial=cells.copy()
    partial.pop((1,3))
    panel.game.event("setup",(partial,False,{(1,3):1}))
    panel.refresh()
    root.update()
    assert panel.display_cells[(1,3)]=="+" and panel.button.instate(("disabled",))
    panel.assign_kind((1,3),"R")
    root.update()
    assert panel.button.instate(("!disabled",)) and panel.display_cells[(1,3)]=="R"
    panel.button.invoke()
    assert answer.is_set() and owner.position_draft==cells
    owner.closed=True
    root.destroy()
    return {"fen_orientation":True,"pikafish_red_start":True,"pikafish_black_start":True,
            "sparse_grid":True,"illegal_rejected":True,"cloud_mock":True,"manual_piece_confirmation":True}


def camera_check(replay=False):
    from robot.window_detection import DetecterWindow
    from robot.game_board import read_image
    root = tk.Tk()
    root.attributes("-alpha",0)
    window = DetecterWindow(root, SimpleNamespace(value=1))
    if replay:
        frames = [read_image(p) for p in sorted((ROOT/"live").glob("*.png"))]
        assert len(frames) >= 3
        class Camera:
            i = 0
            def read(self):
                self.i = (self.i + 1) % len(frames)
                sleep(.037)
                return frames[self.i]
            def release(self):
                pass
        window.self_yolo = object()
        window.capture = Camera()
        window.camera_label_now = "LRCP replay"
        window.preview_running = True
    if os.environ.get("XQ_MODE") == "livebridge":
        import mmap
        import struct
        class LiveCamera:
            sequence = 0
            def __init__(self,path):
                self.handle = path.open("rb")
                self.feed = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
            def read(self):
                deadline = monotonic()+1.3
                while monotonic()<deadline:
                    seq = struct.unpack_from("<Q",self.feed,0)[0]
                    if seq>self.sequence and seq%2==0:
                        pixels=self.feed[16:]
                        if struct.unpack_from("<Q",self.feed,0)[0]==seq:
                            self.sequence=seq
                            return np.frombuffer(pixels,np.uint8).reshape(480,640,3)
                    sleep(.002)
                raise RuntimeError("实时相机采集转接已停止。")
            def release(self):
                self.feed.close()
                self.handle.close()
        frame_path = ROOT.parent / "livebridge.bin"
        assert wait(root,lambda: frame_path.exists() and frame_path.stat().st_size>16,15)
        window.self_yolo = object()
        window.capture = LiveCamera(frame_path)
        window.camera_label_now = "LRCP G480P (live local feed)"
        window.preview_running = True
    panel = window.live_board
    screenshot = os.environ.get("XQ_MODE") == "screenshot"
    if screenshot:
        panel.game.phase = "error"
    started = monotonic()
    ready = wait(root, lambda: len(panel.display_stats) >= 100, 40)
    if replay and ready:
        ready = wait(root, lambda: len(window.preview_points) == 90, 25)
    ready_seconds = monotonic() - started
    capture = list(panel.capture_stats)
    drawn = list(panel.display_stats)
    shape = panel.last_timing[1].shape if panel.last_timing is not None else None
    result = {"ready":ready,"camera":window.camera_label_now,"shape":shape,"cells":len(window.preview_points),
              "status":window.status.get(),"hint":window.opening_hint,"capture_count":len(capture),
              "drawn_count":len(drawn),"arm_connected":bool(window.connect_flag),"setup_and_sampling_seconds":round(ready_seconds,2)}
    if len(capture)>1 and len(drawn)>1:
        delays = [latency for _,latency in drawn]
        result.update({"capture_fps":round((len(capture)-1)/(capture[-1]-capture[0]),2),
                       "preview_fps":round((len(drawn)-1)/(drawn[-1][0]-drawn[0][0]),2),
                       "preview_delay_median_ms":round(median(delays),2),
                       "preview_delay_p95_ms":round(float(np.percentile(delays,95)),2)})
    if replay:
        assert ready and len(window.preview_points) == 90, result
    if screenshot:
        matched = wait(root, lambda: panel.display_cells.get((2,4)) == "P"
                       and (2,3) not in panel.display_cells, 15)
        result["right_preview"] = {"c3":panel.display_cells.get((2,3)),
                                   "c4":panel.display_cells.get((2,4)), "matched":matched,
                                   "occupied":len(panel.display_cells)}
        assert matched, result
    window.close()
    return result


def typed_checks():
    import cv2
    from robot.full_game import ConfirmedSession
    from robot.vision_chess import opening_positions, Snapshot
    from robot.colour_read import shell_points
    from robot.game_decoder import DiscReader
    from robot.game_read import cells_from
    from robot.snapshot_vision import BoardView, board_transform, grid_point, rectify
    from robot.game_board import read_image
    opening = opening_positions(manual.ManualGame(3).history[0])
    corners = np.float32(((104,22),(615,22),(615,533),(104,533)))
    session = object.__new__(ConfirmedSession)
    session.typed = DiscReader()
    session.colour_points = shell_points(corners)
    session.coordinate_robot = manual.ManualRobot()
    results = {}
    try:
        for name in ("opening","red","black"):
            source = read_image(ROOT.parent / "games" / ("replay-" + name + ".png"))
            scene = np.full((560,720,3),185,np.uint8)
            scene[22:534,104:616] = source
            if name == "opening":
                rectified = rectify(scene,board_transform(corners))
                session.view = BoardView(corners, rectified, opening, {p:grid_point(p) for p in opening})
            photographs = []
            for i in range(4):
                frame = scene.copy()
                frame[0,0] = i
                photographs.append(Snapshot(monotonic(),frame,session.view.snapshot(frame)))
            samples = iter(photographs[1:])
            session.snapshot = lambda _: next(samples)
            expected = opening.copy()
            if name != "opening":
                expected[(0,4)] = expected.pop((0,3))
            if name == "black":
                expected[(6,7)] = expected.pop((7,9))
            status, photo, failure = session.read_position(photographs[0],expected=cells_from(expected))
            results[name] = {"accepted":bool(status),"reason":failure}
            if status:
                known, offsets = session.coordinates(photo, expected)
                results[name].update(coordinates=len(known),measured=len(offsets))
    finally:
        session.coordinate_robot.close()
    return results


def flow_checks():
    import cv2
    import socket
    from threading import Event, Thread
    from robot import full_game, robot_master
    from robot.game_board import LETTERS, read_image
    from robot.pikafish_game import Engine
    from robot.snapshot_vision import PIECE_TO_LABEL, grid_point
    from robot.vision_chess import opening_positions
    from robot.window_detection import DetecterWindow

    files = ROOT.parent
    blank = read_image(files / "games" / "blank.png")
    with np.load(files / "test-faces.npz") as bag:
        faces = dict(bag)
    layouts = {}
    def scene(cells):
        sheet = blank.copy()
        for square, piece in cells.items():
            label = PIECE_TO_LABEL[piece]
            patch, radius = faces["p"+str(label)], faces["r"+str(label)]
            y, x = np.ogrid[:64,:64]
            iy, ix = np.where(np.hypot(x-31.5,y-31.5) <= radius)
            cx, cy = (round(q) for q in grid_point(square))
            sheet[iy+cy-32,ix+cx-32] = patch[iy,ix]
        frame = np.full((560,720,3),185,np.uint8)
        frame[22:534,104:616] = sheet
        key = len(layouts) + 1
        frame[0,0] = key
        layouts[key] = [LETTERS.index(ch) for ch in full_game.flatten(cells)]
        return frame

    class ReadFixture:
        detector = None
        def observe(self, frame, **_):
            return layouts[int(frame[0,0,0])]
        def decide(self, cells, **_):
            return dict(cells=cells)

    class Camera:
        seq = 0
        def read(self):
            sleep(.025)
            self.seq += 1
            frame = self.frame.copy()
            frame[0,1] = self.seq % 251
            return frame
        def release(self):
            pass

    hidden_hand = Event()
    class Hand:
        classes = None
        model = SimpleNamespace(names=["hand"])
        def detect(self, image):
            return image, [(0,0,0,0,0)] if hidden_hand.is_set() else []

    config = {"version":1,"side":"left","place":0.0,"slots":{"left":[],"right":[]}}
    for channel, y in (("left",125),("right",-125)):
        config["slots"][channel] = [{"point":[150,y,21],"state":"empty"},
                                    {"point":[175,y,21],"state":"empty"}]

    class FixtureSettings(Settings):
        saved = None
        def read(self):
            return config
        def save(self, _):
            pass
        def heights(self):
            return 21.,21.
        def record(self, state):
            FixtureSettings.saved = state.copy()
        def pending(self):
            return FixtureSettings.saved
        def clear(self):
            FixtureSettings.saved = None
        def abandon(self):
            FixtureSettings.saved = None

    full_game.DiscReader = ReadFixture
    full_game.Settings = FixtureSettings
    opening = opening_positions(manual.ManualGame(3).history[0])
    camera = Camera()
    camera.frame = scene(opening)
    backend = object.__new__(control.RobotSerialPortWindow)
    backend.setup_flow(lambda: None)
    backend.serial = Wire()
    backend.link_ready = backend.connecting = True
    backend.per_angle_time = control.PER_ANGLE_TIME
    backend.last_cartesian_point = (70.,120.,50.)
    backend.last_angle_list = [0.]*3
    backend.last_engine_list = [1500]*3
    backend.motion_wait = lambda _: None
    backend.motion_pending = lambda: False
    backend.resolve_pose = lambda p, **_: ((0.,0.,0.), (1500,1500,1500), 200.)
    calls = []
    incoming = {}
    dispatch = backend.do_command

    def execute(command):
        dispatch(command)
        if command.startswith("chess step "):
            stage = int(command.split()[2])
            calls.append(stage)
            camera.frame = incoming[stage]
    backend.do_command = execute
    service = socket.socket()
    service.bind(("127.0.0.1",0))
    service.listen(2)
    service.settimeout(.15)
    robot_master.SERVER_ADDR = service.getsockname()
    backend.service = service
    worker = Thread(target=backend.serve,args=(service,),daemon=True)
    worker.start()
    root = tk.Tk()
    root.attributes("-alpha",0)
    window = DetecterWindow(root,SimpleNamespace(value=1))
    window.capture, window.self_yolo = camera, SimpleNamespace(legacy=Hand())
    window.preview_running = True
    panel = window.live_board
    panel.transfer_settings=FixtureSettings(ROOT)

    def expect(predicate, seconds=28):
        if not wait(root,predicate,seconds):
            raise RuntimeError((panel.game.phase,panel.hint.cget("text"),window.game_message,
                                panel.game.retry, calls, window.chess_board_ready))
    report = []
    reply = Engine.reply
    try:
        for tray_side, fault in ((None,False),("left",False),("right",False),(None,True)):
            calls.clear()
            config["side"] = tray_side or "left"
            camera.frame = scene(opening)
            expect(lambda: window.chess_board_ready and panel.button.winfo_ismapped())
            panel.button.invoke()
            expect(lambda: panel.game.phase in ("red","error"))
            assert panel.game.phase=="red",panel.game.hint
            after_landing = []
            if tray_side:
                a,b = (1,2),(1,9)
                move = (0,9),(1,9)
                Engine.reply = lambda *_: move
            else:
                a,b = (0,3),(0,4)
                def observe_engine(self,moves):
                    result = reply(self,moves)
                    set_stages(result)
                    return result
                Engine.reply = observe_engine
            red = opening.copy()
            red[b] = red.pop(a)

            def set_stages(black_move):
                start,end = black_move
                interim = red.copy()
                if tray_side:
                    interim.pop(end)
                    incoming[0] = incoming[1] = scene(interim)
                lift = interim.copy()
                lift.pop(start)
                final = interim.copy()
                final[end] = final.pop(start)
                offset = 2 if tray_side else 0
                incoming[offset], incoming[offset+1] = scene(red if fault else lift), scene(final)
                after_landing[:] = [incoming[offset+1]]
                return final

            if tray_side:
                final = set_stages(move)
            hidden_hand.set()
            camera.frame = scene(red)
            wait(root,lambda: False,.8)
            assert not calls and panel.game.turns==0
            hidden_hand.clear()
            if fault:
                expect(lambda:panel.game.phase=="paused" and panel.game.retry=="retry",30)
                assert calls==[0],calls
                camera.frame = after_landing[0]
                panel.button.invoke()
            expect(lambda: panel.game.phase=="red" and panel.game.turns==1,35)
            assert calls==([0] if fault else list(range(4 if tray_side else 2))),calls
            if tray_side:
                assert panel.game.cells==final
                assert config["slots"][tray_side][0]["state"]=="occupied"
            report.append(dict(side=tray_side,grip_failure_recovered_without_motion=fault,
                               stages=list(calls),turns=panel.game.turns,
                               centers=sum(item[2] for item in panel.game.coordinates.values())))
            panel.stop.invoke()
            expect(lambda: window.board_job is None and not window.connect_flag)
        backend.cancel_motion.clear()
        backend.last_cartesian_point = (70.,120.,50.)
        calls.clear()
        camera.frame = scene(opening)
        panel.role.current(1)
        FixtureSettings.saved={"step":"old failed pickup","move":[[7,7],[4,7]]}
        def update_for_machine(move, layout):
            origin,target=move
            assert layout[origin].isupper() and target not in layout
            following=layout.copy()
            following[target]=following.pop(origin)
            lifted=layout.copy()
            lifted.pop(origin)
            incoming[0],incoming[1]=scene(lifted),scene(following)
            return following
        first_move=((2,3),(2,4))
        waiting=update_for_machine(first_move,opening)
        Engine.reply=lambda *_:first_move
        expect(lambda:window.chess_board_ready and panel.button.winfo_ismapped())
        assert panel.button.cget("text")=="开始对局", (panel.game.phase,panel.button.cget("text"),panel.hint.cget("text"))
        panel.button.invoke()
        expect(lambda:panel.game.phase=="red" and panel.game.human_black and panel.head.cget("text")=="轮到黑方")
        assert panel.head.cget("text")=="轮到黑方"
        assert calls==[0,1] and panel.game.cells==waiting and panel.game.nozzle is not None
        assert "吸嘴目标" in panel.nozzle.cget("text") and "X " in panel.nozzle.cget("text")
        calls.clear()
        user_position=waiting.copy()
        user_position[(0,5)]=user_position.pop((0,6))
        red_reply=((0,3),(0,4))
        target=update_for_machine(red_reply,user_position)
        Engine.reply=lambda *_:red_reply
        hidden_hand.set()
        camera.frame=scene(user_position)
        wait(root,lambda:False,.7)
        assert not calls
        hidden_hand.clear()
        expect(lambda:panel.game.phase=="red" and panel.game.turns==1)
        assert calls==[0,1] and panel.game.cells==target
        assert panel.head.cget("text")=="轮到黑方"
        panel.stop.invoke()
        expect(lambda:window.board_job is None and not window.connect_flag)
        assert panel.game.nozzle is None
        return {"checks":report,"human_black_full_turn":True,"live_nozzle":True,"synthetic_readings":True,"physical_motion":False}
    finally:
        Engine.reply = reply
        window.close()
        backend.service = None
        service.close()


def screenshot_comparison():
    import cv2
    from robot.colour_read import stable_opening,ColourReader,shell_points
    from robot.full_game import board_evidence,board_colours,classify_player
    from robot.game_board import Locator,read_image
    from robot.snapshot_vision import board_transform,grid_point,rectify,find_disc
    from robot.vision_chess import opening_positions,legal_plays
    from robot.live_chess import preview_layout
    standard=manual.ManualGame(2).history[0]
    initial=opening_positions(standard)
    reference=np.array(board_colours(initial))
    reader=ColourReader()
    locator=Locator()
    results=[]
    for key in ("initial","moved"):
        files=sorted((ROOT/key).glob("*.png"))
        assert len(files)==3
        frames=[read_image(path) for path in files]
        pose=stable_opening(frames,locator,reader,reference)
        assert pose is not None,key
        flat=rectify(frames[-1],board_transform(pose))
        rows=[reader.inspect(frame,shell_points(pose)) for frame in frames]
        median=np.median([row[0] for row in rows],axis=0)
        old=median.argmax(1)
        q=np.sort(median,axis=1)
        visible=np.logical_and.reduce([row[2] for row in rows])
        oldclear=visible&(q[:,-1]>=.54)&(q[:,-1]-q[:,-2]>=.12)
        for i in np.flatnonzero(oldclear & (old!=0)&(old!=reference)):
            if find_disc(flat,grid_point((i%9,i//9)),max_distance=.43,min_support=.62) is None:
                old[i]=0
        expected=initial.copy()
        if key=="moved":
            expected[(2,4)]=expected.pop((2,3))
        target=board_colours(expected)
        now,clear=board_evidence(rows,flat,reference)
        showing=preview_layout(dict(zip(((i%9,i//9) for i in range(90)),np.where(clear,now,3))),initial,legal_plays(standard))
        results.append({"frame":key,"old_complete":int(sum(oldclear&(old==target))),
                        "new_complete":int(sum(clear&(now==target))),
                        "old_unknown":[f"{chr(65+i%9)}{i//9}" for i in np.flatnonzero(~oldclear)],
                        "new_wrong":[f"{chr(65+i%9)}{i//9}" for i in np.flatnonzero(~clear|(now!=target))],
                        "C3":showing.get((2,3)),"C4":showing.get((2,4)),
                        "move":classify_player(reference,legal_plays(standard),now,clear)})
    return results


def replay_colour_comparison():
    from robot.colour_read import stable_opening,ColourReader,shell_points
    from robot.full_game import opening_evidence,board_colours
    from robot.game_board import Locator,read_image
    from robot.game_read import cells_from, shell_from_grid
    from robot.snapshot_vision import board_transform,rectify
    from robot.vision_chess import opening_positions
    rows=json.loads((ROOT/"val.json").read_text(encoding="utf8"))
    expected=opening_positions(manual.ManualGame(2).history[0])
    reference=np.array(board_colours(expected))
    reader=ColourReader()
    location=Locator()
    baseline=[]
    for row in [r for r in rows if r["full"]][:50]:
        image=read_image(Path(row["path"]))
        pose=stable_opening([image]*3,location,reader,reference)
        fallback=pose is None
        if fallback:
            pose=shell_from_grid(image,location)
        if pose is None:
            continue
        frames=[image.copy() for _ in range(3)]
        for index,frame in enumerate(frames):frame[0,0]=index
        points=shell_points(pose)
        old_valid,_=reader.read(frames,points,expected=cells_from(expected))
        states,clear=opening_evidence(reader,frames,pose,reference,rectify(frames[-1],board_transform(pose)))
        new_valid=bool(clear.all() and np.array_equal(states,reference))
        baseline.append({"id":row["id"],"old":bool(old_valid) and not fallback,"new":new_valid,
                         "grid_fallback":fallback,"new_correct_grids":int(sum(clear&(states==reference))),
                         "review":[(f"{chr(65+i%9)}{i//9}",reference[i].item(),states[i].item(),clear[i].item())
                                   for i in np.flatnonzero(~clear|(states!=reference))]})
    assert baseline
    return {"poses":len(baseline),"old_exact":sum(x["old"] for x in baseline),
            "new_exact":sum(x["new"] for x in baseline),"cases":baseline,"standard_photos":True}


def projection_checks():
    import cv2
    from robot.live_chess import projected_grid
    from robot.snapshot_vision import grid_point
    image=np.full((512,512,3),225,np.uint8)
    shift=np.array([5,-4])
    def point(x,y):
        return tuple(np.rint(np.array(grid_point((x,y)))+shift).astype(int))
    for x in range(9):
        cv2.line(image,point(x,0),point(x,9),(55,55,55),1)
    for y in range(10):
        cv2.line(image,point(0,y),point(8,y),(55,55,55),1)
    corners=np.float32(((0,0),(511,0),(511,511),(0,511)))
    points=projected_grid(image,corners)
    distances=[np.linalg.norm(uv-point(*square)) for square,uv in points.items()]
    assert len(points)==90 and max(distances)<1.6, max(distances)
    return {"synthetic_grid":True,"intersections":90,"mean_error_px":float(np.mean(distances)),
            "max_error_px":float(max(distances)),"uncorrected_shift_px":float(np.linalg.norm(shift))}


def vision_speed_checks():
    from time import perf_counter
    from robot.colour_read import ColourReader, shell_points
    from robot.game_board import Locator,read_image
    from robot.colour_read import stable_opening
    from robot.full_game import board_colours
    from robot.vision_chess import opening_positions
    frames=[read_image(p) for p in sorted((ROOT/"moved").glob("*.png"))]
    reader=ColourReader()
    before=board_colours(opening_positions(manual.ManualGame(2).history[0]))
    pose=stable_opening(frames,Locator(),reader,before)
    points=shell_points(pose)
    reader.inspect(frames[0],points)
    import cv2
    default=cv2.getNumThreads()
    cases={}
    for threads in dict.fromkeys((default,2,1,4)):
        cv2.setNumThreads(threads)
        samples=[]
        for _ in range(15):
            start=perf_counter()
            for frame in frames:
                reader.inspect(frame,points)
            samples.append((perf_counter()-start)*1000)
        cases[threads]={"median_ms":median(samples),"p95_ms":float(np.percentile(samples,95))}
    return {"default_threads":default,"cases":cases,"samples":15,"frames_per_sample":3}

def photos_check():
    import cv2
    from robot.colour_read import stable_opening, ColourReader, colours, shell_points
    from robot.full_game import ConfirmedSession, diagnostic
    from robot.game_board import Locator, read_image
    from robot.game_decoder import DiscReader
    from robot.game_read import cells_from
    from robot.snapshot_vision import BoardView, board_transform, grid_point, rectify
    from robot.vision_chess import opening_positions, Snapshot
    rows = json.loads((ROOT.parent/"val.json").read_text(encoding="utf-8"))
    opening = opening_positions(manual.ManualGame(3).history[0])
    expected = cells_from(opening)
    locator = Locator()
    classifier = ColourReader()
    standard = colours(expected)
    tested = []
    session = object.__new__(ConfirmedSession)
    session.typed = DiscReader()
    session.coordinate_robot = manual.ManualRobot()
    try:
        for row in [r for r in rows if r["full"] and r["corners"]][:22]:
            image = read_image(Path(row["path"]))
            pose = stable_opening([image,image,image],locator,classifier,standard)
            if pose is None:
                continue
            shot = rectify(image,board_transform(pose))
            try:
                session.view = BoardView(pose,shot,opening,{p:grid_point(p) for p in opening})
            except RuntimeError:
                continue
            session.colour_points = shell_points(pose)
            photos = []
            for i in range(4):
                frame=image.copy()
                frame[0,0]=i
                photos.append(Snapshot(monotonic(),frame,session.view.snapshot(frame)))
            fifo=iter(photos[1:])
            session.snapshot=lambda _:next(fifo)
            accepted, found, reason=session.read_position(photos[0],expected=expected)
            measured = len(session.coordinates(found,opening,strict=False)[1]) if accepted else 0
            tested.append({"id":row["id"],"matched_all_32":bool(accepted),"centers_measured":measured,"reason":reason})
    finally:
        session.coordinate_robot.close()
    return tested


try:
    mode = os.environ.get("XQ_MODE", "wire")
    checks = {"projection":projection_checks,"speed":vision_speed_checks,"park":park_checks,"idle_pose":idle_pose_checks,"ready_probe":ready_probe_checks,"correction":correction_checks,"native_trial":native_trial_checks,"single_trial":single_trial_checks,"pulse_xy":pulse_xy_checks,"a4_reopen":a4_reopen_checks,"a4_restore":a4_restore_checks,"occlusion_transfer":occlusion_transfer_checks,"dark_replay":dark_replay_checks,"rim_light":rim_light_checks,"review_lighting":review_lighting_checks,"pickup_recovery":pickup_recovery_checks,"recovery_stage":recovery_stage_checks,"landing_samples":landing_samples_checks,"automatic_pick_retry":automatic_pick_retry_checks,"a4_ui":a4_ui_checks,"pickup_xy":pickup_xy_checks,"fixed_capture":fixed_capture_checks,"travel_preflight":travel_preflight_checks,"travel":travel_checks,"pickupcontact":pickupcontact_checks,"wire":wire_checks,"reset":reset_checks,"boardui":board_ui_checks,"compare":screenshot_comparison,"replay_accuracy":replay_colour_comparison,"nozzle":nozzle_checks,"openingpreview":opening_preview_checks,"arbitrary":arbitrary_checks,"typed":typed_checks,"flow":flow_checks,"photos":photos_check}
    result = checks[mode]() if mode in checks else camera_check(mode in ("replay","screenshot"))
    print("QA " + json.dumps(result), flush=True)
except BaseException:
    print("ERROR " + json.dumps(traceback.format_exc()), flush=True)
    os._exit(2)
os._exit(0)
