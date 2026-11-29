"""Read the camera frames already checked by the game's hand and pose monitors."""
import numpy as np
from robot.snapshot_vision import GRID_MARGIN, STEP_X, STEP_Y, transform_points

ENDPOINTS=((0,0),(8,0),(8,9),(0,9))

def cells_from(position):
    from robot.game_board import LETTERS
    return [LETTERS.index(position.get((x,y),".")) for y in range(10) for x in range(9)]

def grid_corners(view):
    return transform_points(np.linalg.inv(view.matrix),[view.points[p] for p in ENDPOINTS])

def shell_from_grid(frame,locator):
    from robot.game_board import full_frame,project
    mat=locator.locate(frame)
    if mat is None or not full_frame(mat,frame.shape):return None
    x,y=GRID_MARGIN/STEP_X,GRID_MARGIN/STEP_Y
    corners=project(mat,[(-x,-y),(8+x,-y),(8+x,9+y),(-x,9+y)])
    h,w=frame.shape[:2]
    return corners if ((corners>=0).all() and (corners[:,0]<w).all() and (corners[:,1]<h).all()) else None

def observed_move(before,after,plays):
    if after is None:return None
    changed=[i for i,(a,b) in enumerate(zip(before,after)) if a!=b]
    if len(changed)!=2:return None
    for a,b in (changed,changed[::-1]):
        pair=((a%9,a//9),(b%9,b//9))
        if before[a]>=8 and after[a]==0 and after[b]==before[a] and pair in plays:return pair
    return None

class GameReader:
    def __init__(self):
        from robot.game_decoder import DiscReader
        self.model=DiscReader()

    def read(self,photos,points,previous=None,expected=None,plays=()):
        from robot.game_temporal import burst
        records={}
        appearance={}
        reader=self.model
        class PosedReader:
            def assess(self,image,**options):
                obs=reader.observe(image,points=points)
                result=reader.decide(obs,previous=options.get("previous"),game=True)
                appearance[id(image)]=reader.decide(obs,game=False)
                records[id(image)]=result
                return result
            def local_posterior(self,*args):
                return reader.local_posterior(*args)
        _,result=burst(PosedReader(),photos,previous,True)
        cells=result["cells"]
        def refuse(reason):
            return None,reason
        if cells is None or result.get("unknown"):
            return refuse(result["reason"] or "还有棋种未辨清。")
        if result.get("stable_frames",0)<3 or result.get("edge_review"):
            return refuse(result["reason"] or "请将棋盘四边完整入镜，并让棋子保持静止。")
        move=None
        if expected is None:
            move=observed_move(previous,cells,plays)
            if move is None:return refuse("全盘读数还不能对应红方的一手合法走法。")
        elif cells!=expected:
            discrepancies=[chr(65+j%9)+str(j//9) for j,(a,b) in enumerate(zip(cells,expected)) if a!=b]
            return refuse("请核对 "+"、".join(discrepancies[:5])+" 的棋子。")
        # Class-count constraints can turn a third apparent cannon into a horse.
        # For play, independently verify the landing's identity before committing a move.
        appearances=list(appearance.values())
        if any(r["cells"] is None for r in appearances):
            return refuse("棋盘边缘尚未看清，请调整取景。")
        for j,kind in enumerate(cells):
            opposing=[r["cells"][j] for r in appearances if r["cells"][j]!=kind and r["point_confidence"][j]>=.85]
            if opposing and max(opposing.count(k) for k in set(opposing))>=2:
                return refuse(chr(65+j%9)+str(j//9)+" 的棋面读数与局面不符，请核对。")
        landings=[] if previous is None else [j for j,(a,b) in enumerate(zip(previous,cells)) if a!=b and b]
        if any(sum(r["cells"][j]==cells[j] and j not in r.get("unknown",[]) for r in appearances)<2 for j in landings):
            return refuse("落点棋种的原图读数不一致，请重新取样。")
        # The button attests the starting layout; later the last accepted board and legal move
        # constrain the interpretation. Never resolve a conflicting or unknown piece by this route.
        if result["status"]!="连续帧确认":
            if len(records)!=len(photos) or any(r["cells"]!=cells or r.get("unknown") or r.get("edge_review") for r in records.values()):
                return refuse(result["reason"] or "多帧读数仍有分歧。")
            if len(result.get("uncertain",[]))>20:
                return refuse("存疑位置过多，请检查光线与清晰度。")
            # The session separately verifies that the source disc disappeared, then matches
            # its appearance to the landing disc. Require class confidence on the landing.
            if any(j in result["uncertain"] and sum(j not in r["uncertain"] for r in records.values())<2 for j in landings):
                return refuse("落点的棋种仍需复核。")
        return (move if expected is None else True),""

