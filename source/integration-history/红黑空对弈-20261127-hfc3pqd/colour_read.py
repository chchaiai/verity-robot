"""Three-state observations, independent of the simulated piece identities."""
import hashlib
import cv2
import numpy as np
from robot.game_board import plane,GRID,project
from robot.game_disc import patch_set,centre,visibility,STEP

LABELS=("空","红","黑")
def colours(pieces):
    return [0 if k==0 else 1 if k>=8 else 2 for k in pieces]
def name(i):return chr(65+i%9)+str(i//9)
def resolve(before,after,plays):
    changed=[i for i,(x,y) in enumerate(zip(before,after)) if x!=y]
    if len(changed)!=2:return None
    for src,dst in (changed,changed[::-1]):
        move=((src%9,src//9),(dst%9,dst//9))
        if before[src]==1 and after[src]==0 and before[dst] in (0,2) and after[dst]==1 and move in plays:return move
    return None

def shell_points(pose):
    from robot.game_read import ENDPOINTS
    from robot.snapshot_vision import grid_point,board_transform,transform_points
    return transform_points(np.linalg.inv(board_transform(pose)),[grid_point(p) for p in ENDPOINTS])

def same_camera_pose(before,after,shell):
    source=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
    target=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
    if source.shape!=target.shape:return False
    mask=np.zeros_like(source)
    cv2.fillConvexPoly(mask,np.int32(shell),255)
    points=cv2.goodFeaturesToTrack(source,55,.015,6,mask=mask)
    if points is None or len(points)<14:return False
    new,status,_=cv2.calcOpticalFlowPyrLK(source,target,points,None,winSize=(19,19),maxLevel=2)
    if new is None:return False
    good=status.ravel()!=0
    if good.sum()<.78*len(points):return False
    delta=np.linalg.norm((new-points).reshape(-1,2)[good],axis=1)
    return bool(np.percentile(delta,85)<max(1.8,min(source.shape)*.004))

def opening_shell(image,locator,reader,expected):
    from robot.snapshot_vision import locate_board,GRID_MARGIN,STEP_X,STEP_Y
    from robot.game_decoder import locate_contrast
    x,y=GRID_MARGIN/STEP_X,GRID_MARGIN/STEP_Y
    extensions=[(-x,-y),(8+x,-y),(8+x,9+y),(-x,9+y)]
    best=None
    def consider(shell):
        nonlocal best
        if shell is None:return False
        try:
            q,_,vis=reader.inspect(image,shell_points(shell))
        except (ValueError,cv2.error,np.linalg.LinAlgError):
            return False
        if not vis.all():return False
        evidence=q[np.arange(90),expected]
        score=(int(np.sum(q.argmax(1)==expected)),float(np.mean(np.log(np.maximum(evidence,1e-7)))))
        if best is None or score>best[0]:best=score,shell
        return score[0]==90 and evidence.min()>=.70
    if not consider(locate_board(image)):
        for register in (locator.locate,lambda im:locate_contrast(locator,im)):
            h=register(image)
            if h is not None and consider(project(h,extensions)):break
    if best is None or best[0][0]<90:
        from robot.disc_grid import starting_grids
        def try_ranks(sample):
            for four in starting_grids(sample):
                # Each back rank contains nine discs. Their ink colour fixes which one is red.
                for oriented in (four,np.roll(four,2,axis=0)):
                    if consider(project(plane(oriented),extensions)):return True
            return False
        if not try_ranks(image) and (best is None or best[0][0]<90):
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            normal=cv2.createCLAHE(2.,(8,8)).apply(gray)
            try_ranks(cv2.cvtColor(normal,cv2.COLOR_GRAY2BGR))
    if best is None or best[0][0]<89:
        from robot.disc_grid import bright_boards
        for outer in bright_boards(image):
            # The bright contour follows the playing surface or protruding disc faces.
            # It does not include the full dark rim. Test the two corresponding insets.
            for k in (0,2,1,3):
                points=np.roll(outer,k,axis=0)
                transform=cv2.getPerspectiveTransform(np.float32([[0,0],[1,0],[1,1],[0,1]]),points)
                for inset in (.035,.0625):
                    p=np.float32([[inset,inset],[1-inset,inset],[1-inset,1-inset],[inset,1-inset]])
                    shell=project(plane(project(transform,p)),extensions)
                    if consider(shell):return best[1]
    return None if best is None or best[0][0]<82 else best[1]

def preview_read(reader,frames,points):
    observed=[reader.inspect(im,points) for im in frames]
    prob=np.median([row[0] for row in observed],axis=0)
    visible=np.logical_and.reduce([row[2] for row in observed])
    return prob,visible

def stable_opening(frames,locator,reader,standard):
    best=None;poses=[]
    for im in frames:
        pose=opening_shell(im,locator,reader,standard)
        if pose is None or any(np.max(np.abs(pose-p))<.7 for p in poses):continue
        poses.append(pose)
        if not same_camera_pose(frames[0],frames[-1],pose):continue
        q,visible=preview_read(reader,frames,shell_points(pose))
        if not visible.all():continue
        likelihood=q[np.arange(90),standard]
        score=(int((q.argmax(1)==standard).sum()),float(np.mean(np.log(np.maximum(likelihood,1e-7)))))
        if best is None or score>best[0]:best=score,pose
        if score[0]==90 and likelihood.min()>.8:break
    return None if best is None else best[1]

class ColourReader:
    def __init__(self,model=None):
        import onnxruntime as ort
        if model is None:
            from robot.colour_weights import WEIGHTS
            model=WEIGHTS
        opts=ort.SessionOptions();opts.intra_op_num_threads=2
        self.net=ort.InferenceSession(model,opts,providers=["CPUExecutionProvider"])
        from robot.game_assets import OCCUPIED
        self.occupied=ort.InferenceSession(OCCUPIED,opts,providers=["CPUExecutionProvider"])
        self.anchor=None;self.candidate=None

    def inspect(self,im,points):
        H=plane(points);patches=patch_set(im,H)
        rgb=np.stack([cv2.resize(p,(48,48),interpolation=cv2.INTER_AREA)[:,:,::-1] for p in patches])
        x=rgb.transpose(0,3,1,2).astype(np.float32)/255
        prob=np.mean([self.net.run(None,{"squares":np.ascontiguousarray(np.rot90(x,i,(2,3)))})[0] for i in range(4)],axis=0)
        # Measure the ink colour against the bright material on the same disc. This is
        # effective when the board camera desaturates the background and leaves only faint red strokes.
        yy,xx=np.ogrid[:48,:48];centre_mask=(yy-24)**2+(xx-24)**2<12**2
        samples=rgb[:,centre_mask].astype(np.float32)
        luminance=samples.mean(2);chroma=samples[:,:,0]-samples[:,:,1]
        background=np.nanmedian(np.where(luminance>=np.median(luminance,axis=1)[:,None],chroma,np.nan),axis=1)
        ink=np.percentile(chroma,95,axis=1)-background
        gray=np.stack([cv2.cvtColor(p,cv2.COLOR_RGB2GRAY) for p in rgb]).astype(np.float32)[:,None]/255
        occupancy=self.occupied.run(None,{"patches":np.ascontiguousarray(gray)})[0][:,1]
        # Only arbitrate disagreements when the independent sensor or the ink strongly supports a disc.
        red=(ink>19)&(np.percentile(chroma,95,axis=1)>18)
        from robot.snapshot_vision import find_disc
        black=(ink<10)&(occupancy>.80)&(prob[:,2]>.40)
        anchors=np.flatnonzero((red|black)&(occupancy>.80))
        reliable=[find_disc(patches[j],(36,36),max_distance=.30,min_support=.80)
                  for j in anchors[::max(1,(len(anchors)+5)//6)]]
        radii=[r.radius for r in reliable if r is not None]
        reference=float(np.median(radii)) if len(radii)>=3 else 21.
        for j in np.flatnonzero((ink<10)&(occupancy>.13)&(prob[:,1]<.45)&~black):
            rim=find_disc(patches[j],(36,36),max_distance=.30,min_support=.78)
            if rim and .78*reference<=rim.radius<=1.5*reference and rim.support>=(.87 if occupancy[j]>=.5 else .90):
                black[j]=True
        for side,select,confidence in ((1,red,.96),(2,black,.93)):
            prob[select]*=(1-confidence)
            prob[select,side]+=confidence
        # Rim-independent coverage: a full intersection and its physical neighbourhood must be in shot.
        inside,area=visibility(H,im.shape,np.zeros((90,2)),np.full(90,20))
        tiny=np.stack([cv2.resize(p[15:57,15:57],(12,12),interpolation=cv2.INTER_AREA) for p in patches]).astype(np.float32)
        return prob,tiny,inside&(area>=np.where(prob.argmax(1)==0,.65,.86))

    def read(self,photos,points,previous=None,expected=None,plays=()):
        self.candidate=None
        if len({hashlib.sha256(f.tobytes()).digest() for f in photos})<3:return None,"等待三张不同的稳定画面。"
        seen=[self.inspect(f,points) for f in photos]
        probs=np.array([v[0] for v in seen]);avg=np.median(probs,axis=0)
        states=avg.argmax(1);top=np.sort(avg,axis=1)
        if not np.array([s[2] for s in seen]).all():return None,"请让边缘交叉点和棋面完整入镜。"
        clear=(top[:,-1]>=.54)&(top[:,-1]-top[:,-2]>=.12)&((probs.argmax(2)==states).sum(0)>=2)
        image=np.median(np.array([s[1] for s in seen]),axis=0)
        if previous is not None and self.anchor is not None:
            # Use unchanged local appearance to carry over a committed intersection through exposure fluctuations.
            old=np.array(colours(previous))
            delta=image-self.anchor
            delta-=np.median(delta,axis=(0,1,2))
            quiet=np.mean(np.abs(delta),axis=(1,2,3))<3.5
            states[quiet]=old[quiet];clear[quiet]=True
        if not clear.all():return None,"红黑或空点待复核："+"、".join(name(j) for j in np.flatnonzero(~clear)[:5])
        layout=states.tolist()
        if expected is None:
            decision=resolve(colours(previous),layout,plays)
            if decision is None:return None,"盘面变化没有对应一手合法红棋，请放稳后移开手。"
        else:
            desired=colours(expected)
            if layout!=desired:return None,"请核对 "+"、".join(name(j) for j in range(90) if layout[j]!=desired[j])+" 的红黑或空点。"
            decision=True
        self.candidate=image
        return decision,""

    def commit_frame(self):
        if self.candidate is not None:self.anchor=self.candidate;self.candidate=None

def coordinates(raw,view,occupied,robot):
    H=np.linalg.inv(view.matrix);flat=view.snapshot(raw);result={}
    for square in view.points:
        disc=view.find(flat,square) if square in occupied else None
        center=(disc.x,disc.y) if disc else view.points[square]
        px=project(H,[center])[0]
        xyz=robot.square_xyz(square)
        if disc:
            try:
                dx,dy=view.piece_offset(flat,square)
                # Mirrors ManualRobot.plan's camera-to-arm offset convention.
                xyz=(xyz[0]+dy,xyz[1]+dx,xyz[2])
            except RuntimeError:disc=None
        result[square]=(tuple(float(c) for c in px),tuple(float(c) for c in xyz),disc is not None)
    return result

