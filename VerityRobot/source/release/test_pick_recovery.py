"""Offline regression for the locked grid and the two capture stages."""
import json
from types import SimpleNamespace as NS
from contextlib import contextmanager
from io import BytesIO
from threading import Event

class Recorder:
    def __init__(self, side_effect=None, return_value=None):
        self.side_effect, self.return_value = side_effect, return_value
        self.calls = []

    def __call__(self,*args,**kwargs):
        self.calls.append(args)
        if isinstance(self.side_effect,Exception):
            raise self.side_effect
        if self.side_effect:
            return self.side_effect(*args,**kwargs)
        return self.return_value

@contextmanager
def patch_game(**overrides):
    originals = {name:getattr(game,name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(game,name,value)
        yield
    finally:
        for name, value in originals.items():
            setattr(game,name,value)


@contextmanager
def fake_arm():
    original = game.manual.ManualRobot
    game.manual.ManualRobot = lambda:NS(connect_robot=lambda:0, client=NS(settimeout=Recorder()),close=Recorder())
    try:
        yield
    finally:
        game.manual.ManualRobot = original

import numpy as np
from robot import full_game as game

G7, E6, G6 = (6,7), (4,6), (6,6)
before = {G7:"n", E6:"P", G6:"p"}
middle = {G7:"n", G6:"p"}
final = {E6:"n", G6:"p"}

def check():
    session = object.__new__(game.ConfirmedSession)
    session.board = NS(heights=(10.,12.),xyz=lambda p,z:(20.,30.,z),identity=lambda:"locked")
    session.require_board = Recorder()
    session.settings = NS(record=Recorder(),mark=Recorder())
    session.notice = session.emit = session.wait_drop_clear = Recorder()
    session.wait_user = Recorder()
    session.command = Recorder(side_effect=lambda a,m,**k:k.get("on_motion",lambda:None)())
    session.pause_arm = Recorder()
    frame = NS(raw=np.zeros((12,12,3),np.uint8),rectified=None)
    frame.rectified=np.zeros((500,500,3),np.uint8)
    session.view=NS(points={G7:(100,100),E6:(200,200)})
    session.observations = lambda f: (_ for _ in ()).throw(game.VisionUncertain("glyph"))
    checks = []
    session.recheck = Event()
    session.check_running = Recorder()
    session.snapshot = lambda deadline:frame
    session.pickup_sample = lambda f,layout,required: (f,{required[0]:((3.,4.),(31.,22.,10.),True)},
                                                       {required[0]:(0.,1.)})
    state = dict(move=(G7,E6),before=game.flatten(before),middle=game.flatten(middle),
                 final=game.flatten(final),slot=("fixed",0,(60.,80.,12.)))
    reviewed = []
    def review(layout, *, missed, landing, **_):
        commands = [call[1] for call in session.command.calls]
        assert commands[-1] == "chess transfer" and not state["in_flight"]
        reviewed.append(landing)
        if landing and reviewed.count(landing) <= 4:
            assert missed == (middle,G7)
            raise game.PickupMissed(frame,G7)
        return frame

    session.wait_snapshot = review
    session.wait_user.calls.clear()
    with fake_arm():
        assert session.execute(state,frame,"capture") is frame
    commands = [call[1] for call in session.command.calls]
    assert len(commands) == 12 and commands[1::2] == ["chess transfer"] * 6
    assert len(set(commands[2::2])) == 1
    assert reviewed == [None,E6,E6,E6,E6,E6]
    assert not session.wait_user.calls and not session.pause_arm.calls
    assert state["capture_verified"] and state["actual"] == game.flatten(final)
    assert state["events"][-1]["stage"] == "landing_verified"
    checks.append("default_empty_storage_skips_both_confirmations_and_retries_only_mover")

    taught_state = dict(move=(G7,E6),before=game.flatten(before),middle=game.flatten(middle),
                       final=game.flatten(final),slot=("left",0,(60.,80.,12.)))
    session.wait_snapshot = lambda *a,**kw:frame
    with fake_arm():
        assert session.execute(taught_state,frame,"capture") is frame
    assert len(session.wait_user.calls) == 1
    assert session.settings.mark.calls == [("left",0,"occupied")]
    checks.append("selected_empty_taught_slot_only_checks_after_drop")

    for error in (game.ReviewObstructed("camera"),game.VisionUncertain("unexpected layout")):
        state = dict(move=(G7,E6),before=game.flatten(middle),middle=game.flatten(middle),
                     final=game.flatten(final),slot=None)
        session.wait_snapshot = Recorder(side_effect=error)
        session.command.calls.clear()
        with fake_arm():
            try: session.execute(state,frame,"black")
            except type(error): pass
            else: raise AssertionError("uncertain result committed")
        assert len(session.command.calls) == 2 and not state["in_flight"]
        assert not state.get("actual") and not session.pause_arm.calls
    checks.append("uncertain_or_unexpected_board_does_not_retry")

    camera = Recorder(side_effect=lambda: "camera lost" if len(camera.calls)>1 else "")
    wire = NS(responses=BytesIO(b"done\n"),send_line=Recorder())
    cancelled = Event()
    game.send_arm_command(wire,"chess transfer",camera,cancelled,Recorder())
    assert len(camera.calls) == len(wire.send_line.calls) == 1
    wire.responses=BytesIO(b"done\n")
    camera.calls.clear()
    try:
        game.send_arm_command(wire,"chess transfer",camera,cancelled,Recorder(),on_motion=cancelled.set)
    except game.VisionUncertain:
        assert wire.send_line.calls[-1] == ("pause",)
    else:
        raise AssertionError("stop ignored")
    checks.append("camera_does_not_interrupt_started_transfer_and_stop_is_honoured")

    states=game.board_colours(middle)
    session.stable_photos=lambda *a,**kw:[frame]*3
    session.physical_evidence=lambda *a:(states.copy(),np.ones(90,bool),[None]*3)
    session.confirm_exposed_marks=Recorder()
    session.view=NS(differences=Recorder(side_effect=AssertionError("appearance veto")))
    session.observations=Recorder(return_value=(middle,frame))
    for name in ("G6_rotation","G6_same_cell_shift","G6_lighting"):
        assert session.recovery_position(frame,[before,middle,final],final,frame)[0]==middle
        checks.append(name)
    swapped = middle.copy()
    swapped[G6],swapped[G7]=swapped[G7],swapped[G6]
    session.observations=Recorder(return_value=(swapped,frame))
    try: session.recovery_position(frame,[before,middle,final],final,frame)
    except game.VisionUncertain: pass
    else: raise AssertionError("same-colour swap missed")
    checks.append("identity_swap_detected")
    rows = []
    for i in range(3):
        prob=np.eye(3)[states]
        if i==0: prob[6+6*9]=[1.,0.,0.]
        rows.append((prob,None,np.ones(90,bool)))
    observed,clear=game.board_evidence(rows)
    assert clear.all() and np.array_equal(states,observed)
    rows[1][2][60]=False
    assert not game.board_evidence(rows)[1][60]
    rows[1][2][60]=True
    assert game.board_evidence(rows)[1][60]
    checks.extend(["one_frame_misclassification","occlusion_and_clear"])
    dropped = middle.copy()
    dropped[(5,5)] = dropped.pop(G7)
    assert game.dropped_square(middle,dropped,G7,E6)==(5,5)
    dropped[G6]="N"
    assert game.dropped_square(middle,dropped,G7,E6) is None
    checks.append("drop_requires_unique_identity")
    ids = session.identities(before)
    after = session.moved_ids(ids,(G7,E6))
    assert after["E6"]==ids["G7"] and after["G6"]==ids["G6"] and ids["E6"] not in after.values()
    checks.append("capture_preserves_mover_identity")
    import cv2
    anchors=((0.,0.),(0.,160.),(-180.,0.))
    size=(0.,0.,160.,180.)
    xy,_,_=game.fit_board(anchors,size)
    session.board=NS(anchors=anchors,size=size,xy=xy,heights=(10.,12.),xyz=lambda p,z:(*xy[p],z))
    session.view=NS(matrix=np.eye(3),top_inverse=np.eye(2,3),points={p:game.grid_point(p) for p in xy})
    center=np.array(game.grid_point(G6))
    frames=[]
    for shift,light,angle in ((3,140,0),(3,170,45),(4,155,90)):
        img=np.full((game.WARP_SIZE,game.WARP_SIZE,3),55,np.uint8)
        disc=tuple((center+(shift,0)).round().astype(int))
        cv2.circle(img,disc,round(.41*game.SQUARE_SIZE),(light,)*3,-1,cv2.LINE_AA)
        rad=np.deg2rad(angle)
        tip=(disc[0]+round(8*np.cos(rad)),disc[1]+round(8*np.sin(rad)))
        cv2.line(img,disc,tip,(45,)*3,2)
        frames.append(NS(rectified=img,raw=img))
    coords,delta=session.coordinates(frames[-1],{G6:"p"},require=(G6,),samples=frames[:-1])
    assert abs(delta[G6][0])<.6 and .5 < delta[G6][1] < 2.2, delta
    assert np.allclose(coords[G6][1][:2],np.array(xy[G6])+delta[G6])
    checks.append("rotated_lit_shifted_rims_to_rotated_robot_axes")
    # A timed-out controller and an expected end cannot advance the engine.
    session = object.__new__(game.ConfirmedSession)
    checkpoint = Recorder()
    session.game=NS(commit=Recorder(),moves=[],pending=[],fen="")
    session.board=NS(identity=lambda:"locked")
    session.settings=NS(record=Recorder(),reserve=lambda:("fixed",0,(2,3,4)),archive_move=Recorder())
    session.human_black=False
    session.emit=session.check_running=Recorder()
    turn=NS(black_move=(G7,E6),red_position=before,position=final,captures=True,history=[],winner="")
    session.execute=Recorder(side_effect=game.VisionUncertain("expected_end"))
    session.recover=Recorder(side_effect=game.VisionUncertain("unverified"))
    old_opening,old_physical=game.vision.opening_positions,game.physical_position
    game.vision.opening_positions=lambda p:p
    game.physical_position=lambda p,_:p
    try:
        try: session.play_machine(turn,frame)
        except game.VisionUncertain: pass
        else: raise AssertionError("turn committed without final board")
    finally:
        game.vision.opening_positions,game.physical_position=old_opening,old_physical
    assert not session.game.commit.calls and not session.settings.archive_move.calls
    checks.append("no_commit_on_expected_end")
    checks.extend(check_board_shift())
    return checks


def check_board_shift():
    session = object.__new__(game.ConfirmedSession)
    session.recheck = Event()
    session.check_running = Recorder()
    session.emit = Recorder()
    session.notice = Recorder()
    session.wait_user = Recorder(side_effect=AssertionError("unexpected confirmation"))
    session.check_recovery_arm = Recorder()
    session.settings = NS(record=Recorder(),mark=Recorder())
    session.coordinates = lambda *_args,**_kwargs:({}, {})
    session.verify_identities = lambda shot,*_args,**_kwargs:shot
    frame = object()
    session.snapshot = lambda _:frame
    session.wait_snapshot = Recorder(return_value=frame)

    def resume(state):
        state["mapping"] = "new-grid"
        session.board = new

    old, new = object(), object()
    session.board_store = NS(was_moved=lambda board:board is old)
    session.reregister_shifted_board = Recorder(side_effect=resume)
    session.require_board = Recorder(side_effect=lambda: session.board is new or
                                     (_ for _ in ()).throw(game.BoardShift(game.BOARD_MOVED)))
    session.execute = Recorder(return_value=frame)
    for layout, stages in ((before,["capture"]),(middle,["black"]),(final,[])):
        session.board = old
        session.execute.calls.clear()
        session.reregister_shifted_board.calls.clear()
        session.wait_snapshot.calls.clear()
        session.recovery_position = lambda shot,*_args:(layout,shot)
        state = dict(move=(G7,E6),before=game.flatten(before),middle=game.flatten(middle),
                     final=game.flatten(final),slot=("fixed",0,(60.,80.,12.)),in_flight=False,
                     step="控制器已完成取放及停靠",mapping="old-grid",
                     tokens=["old-token"],history=[["position",0]],human_black=True)
        assert session.recover(state) is frame
        assert state["tokens"]==["old-token"] and state["history"]==[["position",0]] and state["human_black"]
        assert state["mapping"]=="new-grid" and len(session.reregister_shifted_board.calls)==1
        assert [args[2] for args in session.execute.calls]==stages
        assert len(session.wait_snapshot.calls)==(layout==final)

    state = dict(before=game.flatten(final),mapping="old-grid",confirmed=True)
    session.board = old
    session.recovery_position = Recorder(return_value=(final,frame))
    session.observations = lambda _: (final,frame)
    assert session.confirm_checkpoint(state) is frame and state["mapping"]=="new-grid"

    # Validate all points before adopting a new map, with a second frame check afterwards.
    shell = np.float32([(60,50),(520,50),(520,520),(60,520)])
    shifted = shell + (5,4)
    old = NS(calibration="cal",validation="limits",fixture=0,camera=repr("camera"),
             shape=(600,600),shell=shell,size=(200,200,175,175))
    new = NS(calibration="cal",validation="limits",fixture=0,shape=old.shape,shell=shifted,
             corners=shifted,xy={p:(float(p[0]+5),float(p[1]+4)) for p in [(c,r) for r in range(10) for c in range(9)]},identity=lambda:"new-grid")
    owner = NS(_camera_key="camera",board_mapping=old)
    session.window = NS(owner=owner)
    session.board_store = NS(root=None,recent_fixture=lambda _:0,save=Recorder(),
                             automatic_registration=Recorder(return_value=new))
    session.command = Recorder()
    image = np.zeros((*old.shape,3),np.uint8)
    for current, expect_success in ((shifted+(8,0),False),(shifted,True)):
        session.board = owner.board_mapping = old
        session.board_store.save.calls.clear()
        session.command.calls.clear()
        session.safe_frame = lambda _deadline: (0.,image)
        corners = iter([shifted]*3+[current])
        state = dict(before=game.flatten(before),mapping="old-grid")
        with fake_arm(), patch_game(calibration_key=lambda _: "cal", validation_key=lambda _: "limits",
                                   locate_board=lambda _: next(corners), grid_matches=lambda *_: True,
                                   SessionPoseTracker=lambda *_: object()):
            try:
                game.ConfirmedSession.reregister_shifted_board(session,state)
            except game.VisionUncertain:
                assert not expect_success
            else:
                assert expect_success
        assert len(session.command.calls)==1
        command = session.command.calls[0][1]
        assert command.startswith("chess validate ") and len(json.loads(command[15:]))==90
        assert bool(session.board_store.save.calls)==expect_success
        assert owner.board_mapping is (new if expect_success else old)
        assert state["mapping"]==("new-grid" if expect_success else "old-grid")
    from robot.live_chess import LiveGame
    ui = LiveGame()
    ui.human_black = True
    ui.cells = middle.copy()
    ui.move_order = [(G7,E6,"n")]
    ui.event("relocating","90 个点位待校验")
    assert ui.summary(True) == ("棋盘重新定位","90 个点位待校验")
    assert ui.human_black and ui.cells == middle and ui.move_order == [(G7,E6,"n")]
    assert not ui.retry
    return ["live_game_keeps_board_side_and_move_history","shift_before_capture_resumes_same_turn","shift_after_capture_moves_only_mover",
            "shift_after_landing_only_verifies","shift_during_human_turn_rechecks_checkpoint",
            "validates_90_points_and_rejects_stale_pose"]


if __name__=="__main__":
    import os,traceback
    from pathlib import Path
    try: result=dict(passed=check())
    except BaseException: result=dict(error=traceback.format_exc())
    Path(os.environ["VERITY_REGRESSION_RESULT"]).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
