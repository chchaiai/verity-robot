"""Offline regression for the locked grid and the two capture stages."""
import json
from types import SimpleNamespace as NS
from contextlib import contextmanager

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
    session.notice = session.wait_user = session.emit = session.wait_drop_clear = Recorder()
    session.command = Recorder(side_effect=lambda a,m,**k:k.get("on_motion",lambda:None)())
    session.pause_arm = Recorder()
    frame = NS(raw=np.zeros((12,12,3),np.uint8),rectified=None)
    session.observations = lambda f: (_ for _ in ()).throw(game.VisionUncertain("glyph"))
    checks = []
    def perform(repeated=False):
        state = dict(move=(G7,E6),before=game.flatten(before),middle=game.flatten(middle),
                     final=game.flatten(final),slot=("fixed",0,(60.,80.,12.)))
        samples = iter([31.,32.,32. if repeated else 33.])
        def sample(f,layout,required):
            p = required[0]
            x = next(samples)
            return f,{p:((3.,4.),(x,22.,10.),True)},{p:(x-31.,1.)}
        session.pickup_sample = sample
        failed = False
        def read(layout,*,missed=None,**kwargs):
            nonlocal failed
            if missed and missed[1]==G7 and G7 not in layout and E6 not in layout and not failed:
                failed=True
                raise game.PickupMissed(frame,G7)
            return frame
        session.wait_snapshot = read
        session.command.calls.clear()
        with fake_arm():
            try:
                session.execute(state,frame,"capture")
            except game.VisionUncertain as err:
                assert repeated and "重合" in str(err)
            else:
                assert not repeated and state["actual"]==game.flatten(final)
        calls=[call[1] for call in session.command.calls]
        assert state["capture_verified"] and len(state["attempts"]["E6"])==1
        assert calls.count("chess empty_pick")==1
        assert calls.count("chess step 1")==(1 if repeated else 2)
        assert len(state["attempts"]["G7"])==(1 if repeated else 2)
        if repeated: assert state["actual"]==game.flatten(middle)
    perform()
    perform(True)
    checks += ["partial_capture_new_center","repeated_center_blocked"]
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
    return checks

if __name__=="__main__":
    import os,traceback
    from pathlib import Path
    try: result=dict(passed=check())
    except BaseException: result=dict(error=traceback.format_exc())
    Path(os.environ["VERITY_REGRESSION_RESULT"]).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
