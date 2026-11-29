"""Verified visual Xiangqi turns using the existing camera, rules, and arm service."""
import json
from collections import Counter
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import cv2
import numpy as np

from robot import chess, manual_chess as manual
from robot.calibration_points import atomic_text
from robot import vision_chess as vision
from robot.chess_transfer import LANDING_LIMIT_MM, Settings, slot_name, transfer
from robot.fixed_turns import ConfirmedSession as PreviousSession
from robot.game_board import LETTERS, plane
from robot.game_disc import patch_set, STEP
from robot.game_decoder import DiscReader
from robot.game_fusion import four_views
from robot.game_read import cells_from
from robot.piece_rim import board_rims, top_rim
from robot.position_setup import initial_position, review_chips
from robot.snapshot_vision import (
    BoardView, PoseTracker, VisionUncertain, board_transform, grid_point, locate_board,
    GRID_MARGIN, nearest_square, rectify, transform_points, STEP_X, STEP_Y, MAX_OFFSET_MM, find_disc, SQUARE_SIZE, WARP_SIZE,
)
from robot.colour_read import shell_points, colours
from robot.vacuum_control import PARK_POINT


def points(cells):
    return {(i % 9, i // 9): LETTERS[value] for i, value in enumerate(cells) if value}


def item(point):
    return f"{chr(65 + point[0])}{point[1]}"


def flatten(cells):
    return "".join(cells.get((x, y), ".") for y in range(10) for x in range(9))


def unflatten(text):
    return points([LETTERS.index(letter) for letter in text])


def differences(observed, expected):
    return [
        point for point in sorted(set(observed) | set(expected), key=lambda p: (p[1], p[0]))
        if observed.get(point) != expected.get(point)
    ]


def description(piece):
    if not piece:
        return "空"
    return ("红" if piece.isupper() else "黑") + manual.PIECES[piece]


def diagnostic(observed, expected):
    changes = differences(observed, expected)
    return "，".join(f"{item(p)} 预期{description(expected.get(p))}，实测{description(observed.get(p))}"
                   for p in changes[:8])


def position_data(history):
    return [[pos.board, pos.score] for pos in history]


class SessionPoseTracker(PoseTracker):
    def __init__(self, frame, view, occupied):
        super().__init__(frame,view,occupied)
        self.reference_frame = frame.copy()


class GridBoardView(BoardView):
    """Use the calibrated board grid when too few discs are visible for a global rim fit."""
    def __init__(self, corners):
        self.corners = np.asarray(corners,dtype=np.float32)
        self.matrix = board_transform(self.corners)
        self.top = self.top_inverse = np.eye(2,3,dtype=np.float32)
        self.fit_count = 0
        self.points = {(x,y):grid_point((x,y)) for y in range(10) for x in range(9)}
        axis=np.arange(-round(.42*SQUARE_SIZE),round(.42*SQUARE_SIZE)+1)
        dy,dx=np.meshgrid(axis,axis,indexing="ij")
        keep=np.hypot(dx,dy)<=.41*SQUARE_SIZE
        self.masks={p:(np.clip(round(y)+dy[keep],0,WARP_SIZE-1),
                       np.clip(round(x)+dx[keep],0,WARP_SIZE-1))
                    for p,(x,y) in self.points.items()}


PICK_CENTER_SPREAD_MM = 1.5


A4_REFERENCE_POINTS = tuple((x,y) for x in (300,198,120) for y in (-100,0,100))


def a4_red_centers(frame):
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(0,105,55),(12,255,255))
    mask |= cv2.inRange(hsv,(165,105,55),(179,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),dtype=np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    short = min(frame.shape[:2])
    candidates = [(center,area) for (_,_,w,h,area),center in zip(stats[1:],centers[1:])
                  if max(9,short**2*.000035)<=area<=short**2*.0025
                  and .65<=w/h<=1.52 and area>=.52*w*h]
    if len(candidates)!=9:
        return None
    spots, areas = zip(*candidates)
    if max(areas) > 2.35*min(areas):
        return None
    # On this installation, robot +X points to camera right and +Y points down.
    columns = sorted(spots,key=lambda p:p[0],reverse=True)
    points = np.float32([p for start in (0,3,6) for p in sorted(columns[start:start+3],key=lambda p:p[1])])
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    hull = np.zeros(gray.shape,np.uint8)
    cv2.fillConvexPoly(hull,cv2.convexHull(points.astype(np.int32)),255)
    paper = gray[hull!=0]
    if not paper.size or np.mean(paper>=150)<.76:
        return None
    return points


def stable_a4_calibration(frames):
    points = [a4_red_centers(frame) for frame in frames]
    if any(candidate is None for candidate in points):
        return None
    median = np.median(points,axis=0)
    if np.max(np.linalg.norm(points-median,axis=2)) > 1.8:
        return None
    try:
        return A4CameraCalibration(median,frames[-1].shape)
    except (ValueError,cv2.error):
        return None


class A4CameraCalibration:
    """Map camera pixels on the flat calibration sheet to robot millimetres."""
    def __init__(self, pixels, frame_shape):
        image_points = np.asarray(pixels, dtype=np.float32)
        world = np.asarray(A4_REFERENCE_POINTS, dtype=np.float32)
        if (image_points.shape != (9,2) or not np.isfinite(image_points).all()
                or len(np.unique(image_points,axis=0)) != 9
                or cv2.contourArea(cv2.convexHull(image_points)) < 1400):
            raise ValueError("九点分布不足，请按 A4 校准纸上的圆心重新选择。")
        matrix, _ = cv2.findHomography(image_points, world)
        if matrix is None:
            raise ValueError("无法计算相机九点映射。")
        error = np.linalg.norm(transform_points(matrix, image_points)-world, axis=1)
        if not np.isfinite(error).all() or max(error) > 2.0:
            raise ValueError("九点误差超出 2 mm，请核对校准纸是否放平及点选顺序。")
        self.matrix = matrix
        self.pixels = image_points
        self.frame_shape = tuple(frame_shape[:2])
        self.max_error_mm = float(max(error))
        self.saved_pose = None
        self.saved_layout = None

    @staticmethod
    def layout_corners(robot):
        return np.asarray([robot.square_xyz(p)[:2] for p in ((0,0),(8,0),(8,9),(0,9))])

    def bind_board(self, pose, robot):
        self.saved_pose = np.asarray(pose,dtype=np.float32).copy()
        self.saved_layout = self.layout_corners(robot)

    def verify_board(self, pose, frame_shape, robot):
        if tuple(frame_shape[:2]) != self.frame_shape:
            raise VisionUncertain("相机分辨率已变化，请重新放入 A4 校准纸。")
        if self.saved_pose is None:
            return
        actual, saved = (transform_points(self.matrix, points) for points in (pose,self.saved_pose))
        layout = self.layout_corners(robot)
        if (not np.isfinite(actual).all() or np.max(np.linalg.norm(actual-saved,axis=1)) > 3.0
                or not np.allclose(layout,self.saved_layout,atol=.05,rtol=0)):
            raise VisionUncertain("相机或棋盘位置与上次标定不符，请重新放入 A4 校准纸。")

    def board_transform(self, view, shot, robot):
        self.verify_board(getattr(view,'corners',None),shot.raw.shape,robot)
        mapping = self.matrix @ np.linalg.inv(view.matrix)
        corners = ((0,0),(8,0),(8,9),(0,9))
        projected = transform_points(mapping, [grid_point(p) for p in corners])
        nominal = self.layout_corners(robot)
        if (not np.isfinite(projected).all()
                or np.max(np.linalg.norm(projected-nominal,axis=1)) > 12.0):
            raise VisionUncertain("相机九点和棋盘定位不一致，请核对校准纸方向、原点和相机位置。")
        return mapping


class A4CalibrationStore:
    def __init__(self, root):
        self.path = Path(root) / "a4_camera_calibration.json"

    @staticmethod
    def device_id(key):
        return key[1] if key and key[0]=="device" and len(key)==2 else None

    def profiles(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return {}
        if not isinstance(data,dict) or data.get("version")!=1 or not isinstance(data.get("devices"),dict):
            raise ValueError("A4 标定记录无效。")
        return data["devices"]

    def load(self, device):
        if device is None:
            return None
        row = self.profiles().get(device)
        if row is None:
            return None
        shape = row["frame_shape"]
        if len(shape)!=2 or any(type(n) is not int or n<32 for n in shape):
            raise ValueError("A4 标定分辨率无效。")
        calibration = A4CameraCalibration(row["pixels"],shape)
        pose = np.asarray(row["board"],dtype=np.float32)
        layout = np.asarray(row["layout"],dtype=float)
        if (pose.shape!=(4,2) or layout.shape!=(4,2) or not np.isfinite(pose).all()
                or not np.isfinite(layout).all() or cv2.contourArea(pose)<1400):
            raise ValueError("A4 标定棋盘记录无效。")
        calibration.saved_pose = pose
        calibration.saved_layout = layout
        return calibration

    def save(self, device, calibration):
        try:
            devices = self.profiles()
        except ValueError:
            devices = {}
        devices[device] = dict(frame_shape=calibration.frame_shape,pixels=calibration.pixels.tolist(),
                               board=calibration.saved_pose.tolist(),layout=calibration.saved_layout.tolist())
        atomic_text(self.path,json.dumps(dict(version=1,devices=devices),allow_nan=False)+"\n")


def pickup_axes(robot):
    origin = np.asarray(robot.square_xyz((0,0))[:2])
    column = (np.asarray(robot.square_xyz((8,0))[:2]) - origin) / (8 * STEP_X)
    row = (np.asarray(robot.square_xyz((0,9))[:2]) - origin) / (9 * STEP_Y)
    return np.column_stack((column, row))


def positioned_view(corners, rectified, pieces):
    if len(pieces)>=12:
        try:
            return BoardView(corners,rectified,pieces)
        except VisionUncertain:
            pass
    return GridBoardView(corners)


def board_evidence(rows, rectified=None, reference=None):
    """Combine three observations and reject printed marks that lack a piece rim."""
    probabilities = np.array([row[0] for row in rows])
    median = np.median(probabilities, axis=0)
    states = median.argmax(1)
    margins = np.sort(median, axis=1)
    visible = np.logical_and.reduce([row[2] for row in rows])
    clear = (visible & (margins[:,-1]>=.54) & (margins[:,-1]-margins[:,-2]>=.12)
             & ((probabilities.argmax(2)==states).sum(0)>=2))
    if rectified is not None and reference is not None:
        reference = np.asarray(reference)
        # Useful for empty intersections marked by a black cross on this board.
        printed = (states==2) & ((reference==1) | ((reference==0) & (median[:,2]<.80)))
        conflict = visible & (printed | (~clear & (reference!=0) & (median[:,0]>=.23)))
        for i in np.flatnonzero(conflict):
            center = grid_point((i%9,i//9))
            rim = top_rim(rectified,center,SQUARE_SIZE,max_distance=.38)
            if rim is None:
                rim = find_disc(rectified,center,max_distance=.43,min_support=.62)
            if rim is None:
                states[i],clear[i]=0,True
    return states,clear


def grid_alignment(frame, corners):
    transform = board_transform(corners)
    gray = cv2.cvtColor(rectify(frame,transform),cv2.COLOR_BGR2GRAY)
    segments = cv2.HoughLinesP(cv2.Canny(gray,45,105),1,np.pi/180,35,
                               minLineLength=60,maxLineGap=10)
    buckets = ({},{})
    pitches = (STEP_X,STEP_Y)
    if segments is not None:
        for x0,y0,x1,y1 in segments[:,0]:
            dx,dy = abs(x1-x0),abs(y1-y0)
            if dy>=60 and dx<=.085*dy:
                axis,center,length = 0,(x0+x1)/2,dy
            elif dx>=60 and dy<=.085*dx:
                axis,center,length = 1,(y0+y1)/2,dx
            else:
                continue
            index = round((center-GRID_MARGIN)/pitches[axis])
            nominal = GRID_MARGIN+index*pitches[axis]
            if 0<=index<(9,10)[axis] and abs(center-nominal)<=.39*pitches[axis]:
                buckets[axis].setdefault(index,[]).append((length,center))
    affine = np.eye(3)
    supported = []
    for axis, rows in enumerate(buckets):
        # Two sharp edges of a line and partial traces can all vote.
        values = [(GRID_MARGIN+i*pitches[axis],float(np.median(
            [center for length,center in traces if length>=.56*max(item[0] for item in traces)])))
                  for i,traces in rows.items()]
        if len(values)<4:
            continue
        model,actual = np.asarray(values).T
        line, flags = cv2.estimateAffinePartial2D(
            np.float32(np.column_stack((model,np.zeros_like(model)))),
            np.float32(np.column_stack((actual,np.zeros_like(actual)))),
            method=cv2.RANSAC,ransacReprojThreshold=3.2)
        if line is None:
            continue
        good = flags.ravel()!=0
        if np.count_nonzero(good)<4 or np.ptp(model[good])<3.9*pitches[axis]:
            continue
        scale, shift = line[0,0],line[0,2]
        if not .91<=scale<=1.10 or max(abs(shift),abs(511*(scale-1)+shift))>26:
            continue
        affine[axis,axis],affine[axis,2]=scale,shift
        supported.append(axis)
    return np.linalg.inv(transform)@affine, len(supported)==2


def corrected_board(frame,corners,*,require_grid=False):
    if corners is None:
        return None
    transform,valid = grid_alignment(frame,corners)
    if require_grid and not valid:
        return None
    edge = WARP_SIZE-1
    return transform_points(transform,((0,0),(edge,0),(edge,edge),(0,edge)))


def projected_grid(frame,corners):
    transform, _ = grid_alignment(frame,corners)
    points = [(x,y) for y in range(10) for x in range(9)]
    return dict(zip(points,transform_points(transform,[grid_point(p) for p in points])))


def frame_exposure(image):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    middle, hi = np.percentile(gray[::4,::4], (50,90))
    return middle, hi


def board_too_dark(rectified):
    # Ignore isolated bright reflections when most of the board is near black.
    sample = rectified[::4, ::4]
    light = cv2.cvtColor(sample,cv2.COLOR_BGR2GRAY)
    return np.percentile(light,75) < 15


def dark_exposure(image, hi):
    # Restore the amplitude of ink colour as well as luminance.
    if 12 <= hi < 112:
        gain = min(4.,165 / max(1,hi))
        scale = (np.arange(256,dtype=np.float32) * gain).clip(0,255)
        # Leave headroom for the pale disc and retain detail in partial highlights.
        shoulder = scale > 170
        scale[shoulder] = 170 + (scale[shoulder] - 170) * .72
        return cv2.LUT(image,scale.astype(np.uint8))
    return image


def recognition_frame(image):
    return dark_exposure(image,frame_exposure(image)[1])


def shadow_detail(image):
    middle, hi = frame_exposure(image)
    corrected = dark_exposure(image,hi)
    if corrected is not image:
        return corrected
    lab = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    light = lab[:,:,0]
    local = cv2.createCLAHE(clipLimit=1.8,tileGridSize=(8,8)).apply(light)
    gamma = .84 if middle < 102 else 1.0
    curve = np.uint8(255 * (np.arange(256) / 255)**gamma)
    lab[:,:,0] = cv2.LUT(cv2.addWeighted(light,.68,local,.32,0),curve)
    return cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)


def inspect_piece_types(reader, frame, points):
    observation = reader.observe(frame,points=points)
    if observation is not None and "centered" in observation:
        uncertain = (observation["occ"] >= .62) & (observation["area"] >= .95)
        uncertain &= observation["visual"][:,1:].max(axis=1) < .90
        indices = np.flatnonzero(uncertain)
        if len(indices):
            patches = patch_set(frame,plane(points))
            recentered = []
            squares = []
            for i in indices:
                rim = top_rim(patches[i],(36,36),STEP)
                if rim is None or rim.support < .59:
                    continue
                offset = np.asarray((rim.x-36,rim.y-36))
                if np.linalg.norm(offset-observation["offsets"][i]) < 2.5:
                    continue
                side = round(np.clip(2.45*rim.radius,40,54))
                crop = cv2.getRectSubPix(patches[i],(side,side),(rim.x,rim.y))
                recentered.append(cv2.resize(crop,(48,48),interpolation=cv2.INTER_AREA))
                squares.append(i)
            if squares:
                # The existing model accepts a fixed batch of 90 chips.
                batch = np.zeros((90,48,48,3),dtype=np.uint8)
                batch[:len(squares)] = recentered
                predicted = four_views(batch,lambda x:reader.net.run(None,{"pieces":x})[0])
                observation["centered"] = observation["centered"].copy()
                observation["centered"][squares] = predicted[:len(squares)]
    return reader.decide(observation,game=False)


def fill_shadow_evidence(reader, frames, points, rectified, reference, states, clear):
    if clear.all():
        return states, clear
    enhanced = [reader.inspect(shadow_detail(frame),points) for frame in frames]
    alternative, reliable = board_evidence(enhanced,shadow_detail(rectified),reference)
    # Keep confident raw observations; support must still agree across enhanced frames.
    if not np.any(clear & reliable & (states!=alternative)):
        adopt=~clear & reliable
        states[adopt],clear[adopt]=alternative[adopt],True
    return states, clear


def opening_evidence(reader, frames, corners, reference, rectified):
    points = shell_points(corners)
    rows = [reader.inspect(recognition_frame(frame), points) for frame in frames]
    states, clear = board_evidence(rows, rectified, reference)
    if clear.all():
        return states, clear
    refined_corners = corrected_board(frames[-1],corners)
    if np.max(np.linalg.norm(refined_corners-corners,axis=1)) < 1.:
        return fill_shadow_evidence(reader,frames,points,rectified,reference,states,clear)
    refined = shell_points(refined_corners)
    alternative = [reader.inspect(recognition_frame(frame), refined) for frame in frames]
    alternate_states, alternate_clear = board_evidence(alternative, rectified, reference)
    disagreements = clear & alternate_clear & (states != alternate_states)
    if not disagreements.any():
        adopt = ~clear & alternate_clear
        states[adopt], clear[adopt] = alternate_states[adopt], True
    return fill_shadow_evidence(reader,frames,points,rectified,reference,states,clear)


def stable_change(scores):
    values=tuple(scores.values())
    return max(values,default=0.)<.075 and sum(q>=.036 for q in values)<=2


def board_colours(board):
    return colours(cells_from(board))


def physical_position(position, black):
    return position.rotate() if black else position


def player_plays(position, black):
    plays=vision.legal_plays(position)
    if not black:
        return plays
    return tuple(((8-a[0],9-a[1]),(8-b[0],9-b[1])) for a,b in plays)


def classify_player(before, plays, states, clear):
    trial_matches=[]
    for origin,target in plays:
        i,j=origin[1]*9+origin[0],target[1]*9+target[0]
        if not clear[i] or not clear[j] or states[i]!=0 or states[j]!=before[i]:
            continue
        trial=list(before)
        trial[i],trial[j]=0,before[i]
        if all(clear) and np.array_equal(states,trial):
            trial_matches.append((origin,target))
    return trial_matches[0] if len(trial_matches)==1 else None


class PickupMissed(VisionUncertain):
    def __init__(self, shot, square):
        super().__init__(f"{item(square)} 棋子仍在原格，未吸取成功。")
        self.shot = shot


class ConfirmedSession(PreviousSession):
    def __init__(self, owner, cancelled, recheck, emit, start_position=None):
        super().__init__(owner, cancelled, recheck, emit)
        self.typed = DiscReader()
        self.start_position = start_position
        self.human_black = bool(start_position and len(start_position)>2 and start_position[2])
        self.machine_black = not self.human_black
        self.cloud_used = False
        self.opening_edits = start_position[3] if start_position and len(start_position)>3 else {}
        self.camera_calibration = getattr(owner, "camera_calibration", None)
        self.settings = Settings(manual.robot_master.ROOT)

    def arbitrary_opening(self, black, use_cloud):
        deadline = monotonic() + 28
        while monotonic() < deadline:
            pair = self.safe_frame(deadline)
            if pair is None:
                break
            _, raw = pair
            corners = corrected_board(raw,self.window.corners(raw))
            if corners is None:
                continue
            matrix = board_transform(corners)
            self.colour_points = shell_points(corners)
            rectified = rectify(raw, matrix)
            self.view = positioned_view(corners, rectified, {})
            self.tracker = SessionPoseTracker(raw, self.view, {})
            shot = self.stable_snapshot(rectified, min(deadline,monotonic()+3))
            if shot is None:
                continue
            photos = self.stable_photos(shot)
            standard=vision.opening_positions(chess.Position(chess.initial,0))
            reference=board_colours(standard)
            states,clear=opening_evidence(self.reader,[p.raw for p in photos],corners,reference,photos[-1].rectified)
            if black is None and clear.all() and not self.opening_edits and np.array_equal(states,reference):
                fresh=self.fresh_after(photos)
                self.view=positioned_view(corners,fresh.rectified,standard)
                self.tracker=SessionPoseTracker(fresh.raw,self.view,standard)
                self.window.owner.board_reference=self.view
                if max(self.view.differences(photos[-1].rectified, fresh.rectified).values(), default=0.) >= .028:
                    fresh = self.wait_snapshot(standard, timeout=10)
                else:
                    self.coordinates(fresh, standard)
                self.setup_turn_black=False
                return fresh,chess.Position(chess.initial,0)
            if black is None:
                black = bool(classify_player(reference,vision.legal_plays(chess.Position(chess.initial,0)),states,clear))
            inferred=classify_player(reference,vision.legal_plays(chess.Position(chess.initial,0)),states,clear)
            pieces,unknown={},{}
            if inferred:
                origin,target=inferred
                pieces=standard.copy()
                pieces[target]=pieces.pop(origin)
            else:
                guesses=[inspect_piece_types(self.typed,recognition_frame(p.raw),self.colour_points)
                         for p in photos]
                for index,side in enumerate(states):
                    if not clear[index]:
                        unknown[index]=0
                        continue
                    if not side:
                        continue
                    votes=Counter()
                    for answer in guesses:
                        if answer.get("cells") is None or index in answer.get("unknown",()):
                            continue
                        glyph=LETTERS[answer["cells"][index]]
                        if glyph!="." and (1 if glyph.isupper() else 2)==side:
                            votes[glyph]+=1
                    ranked=votes.most_common(1)
                    if ranked and ranked[0][1]>=2:
                        pieces[index%9,index//9]=ranked[0][0]
                    else:
                        unknown[index]=int(side)
            cloud_error = ""
            typed_unknown = {i:side for i,side in unknown.items() if side}
            if typed_unknown and use_cloud and not self.cloud_used:
                self.cloud_used=True
                self.notice("正在用腾讯云复核棋种。请保持盘面静止。")
                chips=patch_set(photos[-1].raw,plane(self.colour_points))
                try:
                    reviewed=review_chips(chips,typed_unknown)
                except ValueError as error:
                    cloud_error=str(error)
                else:
                    for index,piece in reviewed.items():
                        pieces[index%9,index//9]=piece
                        unknown.pop(index)
            fresh=self.fresh_after(photos)
            missing={(i%9,i//9):side for i,side in unknown.items()}
            occupied=pieces | {p:"P" if side==1 else "p" for p,side in missing.items() if side}
            for point,kind in self.opening_edits.items():
                missing.pop(point,None)
                if kind is None:
                    pieces.pop(point,None)
                else:
                    pieces[point]=kind
            self.view=positioned_view(corners,fresh.rectified,occupied)
            self.tracker=SessionPoseTracker(fresh.raw,self.view,occupied)
            self.window.owner.board_reference=self.view
            self.emit("setup", (pieces,black,missing))
            if cloud_error:
                self.notice(cloud_error + " 可点棋子选择棋种。",action="confirm_setup")
            while True:
                self.wait_setup(fresh,occupied)
                reviewed=getattr(self.window.owner,"position_draft",None)
                if reviewed is None:
                    self.notice("请补齐所有棋种，核对红黑位置。",action="confirm_setup")
                    continue
                try:
                    black=bool(getattr(self.window.owner,"position_black",black))
                    position,fen=initial_position(reviewed,black)
                    checked=self.wait_snapshot(reviewed, timeout=4)
                except (ValueError, VisionUncertain) as error:
                    self.notice(str(error),action="confirm_setup")
                    continue
                pieces=reviewed
                break
            self.setup_turn_black=black
            self.game.fen=fen
            self.game.history=(position.rotate() if black else position,)
            return checked,position
        raise VisionUncertain("未能定位当前棋盘，请让四角完整入镜。")

    def wait_setup(self, baseline, occupied):
        expected=cells_from(occupied)
        while not self.recheck.wait(.15):
            self.check_running()
            shot=self.snapshot(monotonic()+.55)
            if shot is None or stable_change(self.view.differences(baseline.rectified,shot.rectified)):
                continue
            try:
                _,_,reason=self.read_colours(shot,expected=expected)
            except VisionUncertain:
                continue
            if reason.startswith("棋子位置待核对"):
                raise VisionUncertain("棋局已变化，正在识别新局面。")
        self.recheck.clear()
        self.last_notice=None

    def opening(self):
        self.assign_opening = True
        try:
            return super().opening()
        finally:
            self.assign_opening = False

    def stable_photos(self, initial, collected=3):
        photos = [initial]
        seen = {initial.raw.tobytes()}
        deadline = monotonic() + 3
        while len(photos) < collected and monotonic() < deadline:
            shot = self.snapshot(deadline)
            if shot is None:
                # A board-position check can reject an individual frame.
                continue
            data = shot.raw.tobytes()
            if any(not stable_change(self.view.differences(previous.rectified,shot.rectified)) for previous in (photos[0],photos[-1])):
                photos,seen = [shot],{data}
            elif data not in seen:
                photos.append(shot)
                seen.add(data)
        if len(photos) != collected:
            raise VisionUncertain("未取得稳定画面，请移开手和遮挡，待盘面静止后继续。")
        return photos

    def fresh_after(self, photos):
        fresh = self.snapshot(monotonic() + 2)
        if fresh is None or not stable_change(self.view.differences(photos[-1].rectified, fresh.rectified)):
            raise VisionUncertain("识别后画面变化，请保持棋盘静止。")
        return fresh

    def physical_evidence(self, photos, reference):
        if all(board_too_dark(photo.rectified) for photo in photos):
            raise VisionUncertain("棋面太暗，棋子字样无法安全确认，请改善照明。")
        frames = [recognition_frame(photo.raw) for photo in photos]
        evidence = [self.reader.inspect(frame,self.colour_points) for frame in frames]
        states, clear = board_evidence(evidence,photos[-1].rectified,reference)
        states, clear = fill_shadow_evidence(self.reader,[p.raw for p in photos],self.colour_points,
                                              photos[-1].rectified,reference,states,clear)
        # A faint black cross or reflection can look like ink. Require an
        # independent occupancy check and reject a supported physical rim.
        candidates = [i for i in np.flatnonzero(~clear)
                      if all(row[2][i] and row[0][i,1] < .20 for row in evidence)
                      and sum(row[0][i].argmax() == 0 for row in evidence) >= 2]
        if candidates:
            occupied = []
            for frame in frames:
                patch = patch_set(frame,plane(self.colour_points))
                gray = np.stack([cv2.resize(cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY),(48,48),
                                            interpolation=cv2.INTER_AREA) for chip in patch])
                batch = np.ascontiguousarray(gray[:,None],dtype=np.float32) / 255.
                occupied.append(self.reader.occupied.run(None,{"patches":batch})[0][:,1])
            for i in candidates:
                if any(row[i] >= .47 for row in occupied):
                    continue
                square = i%9,i//9
                center = self.view.points[square]
                rims = [top_rim(photo.rectified,center,SQUARE_SIZE) for photo in photos]
                if all(rim is None or rim.support < .57 for rim in rims):
                    states[i],clear[i] = 0,True
        return states,clear,evidence

    def read_colours(self, shot, *, expected=None, previous=None, plays=(), baseline=None):
        photos=self.stable_photos(shot)
        reference=colours(expected if expected is not None else previous)
        states,clear,evidence = self.physical_evidence(photos,reference)
        if baseline is not None and not clear.all():
            distances=[self.view.differences(baseline.rectified,p.rectified) for p in photos]
            for i in np.flatnonzero(~clear):
                square=i%9,i//9
                if all(row[2][i] for row in evidence) and all(d[square]<.014 for d in distances):
                    states[i],clear[i]=reference[i],True
        if not all(clear):
            return None,None,"盘面待核对："+ "、".join(item((i%9,i//9)) for i in np.flatnonzero(~clear)[:8])
        if expected is None:
            decision=classify_player(reference,plays,states,clear)
            if decision is None:
                return None,None,"请只走一枚棋子，落稳后移开手。"
        elif not np.array_equal(states,reference):
            spots=np.flatnonzero(states!=reference)
            return None,None,"棋子位置待核对："+ "、".join(item((i%9,i//9)) for i in spots[:8])
        else:
            decision=True
        return decision,self.fresh_after(photos),""

    def recognize_player(self, baseline):
        position=self.game.history[-1]
        physical=physical_position(position,self.human_black)
        before=cells_from(vision.opening_positions(physical))
        plays=player_plays(position,self.human_black)
        recent=None
        while True:
            shot=self.snapshot(monotonic()+1)
            if shot is None:
                recent=None
                continue
            scores=self.view.differences(baseline.rectified,shot.rectified)
            changed=[p for p,value in scores.items() if value>=.033]
            if len(changed)<2:
                self.notice("" if not changed else "落子后请移开手。")
                recent=None
                continue
            if recent is not None and stable_change(self.view.differences(recent.rectified,shot.rectified)):
                move,current,reason=self.read_position(shot,previous=before,plays=plays,baseline=baseline)
                if move is not None and all(scores[p]>=.028 for p in move):
                    return move,current
                self.notice(reason or "落点待核对。")
                recent=None
            else:
                recent=shot

    def observations(self, initial, collected=3, cloud=None):
        photos = self.stable_photos(initial, collected)
        if all(board_too_dark(photo.rectified) for photo in photos):
            raise VisionUncertain("棋面太暗，棋子字样无法安全确认，请改善照明。")

        def classify(frames):
            runs = [inspect_piece_types(self.typed,frame,self.colour_points) for frame in frames]
            return runs, [row for row in runs if row.get("cells") is not None and not row.get("edge_review")]

        def unanimous(rows, index):
            values = [row["cells"][index] for row in rows if index not in row.get("unknown", ())]
            if len(values) == collected and len(set(values)) == 1:
                return values[0]
            return None

        raw = [photo.raw for photo in photos]
        preferred = [recognition_frame(frame) for frame in raw]
        adjusted = any(source is not output for source,output in zip(raw,preferred))
        runs, checks = classify(preferred)
        if len(checks) != collected and adjusted:
            runs, checks = classify(raw)
            adjusted = False
        if len(checks) != collected:
            raise VisionUncertain(next((r.get("reason") for r in runs if r.get("reason")), "无法读取完整棋盘。"))
        choice = [unanimous(checks,i) for i in range(90)]
        scope = [i for i,value in enumerate(choice) if value is None]
        if scope:
            enhanced = [shadow_detail(frame) for frame in raw]
            _, alternate = classify(raw if adjusted else enhanced)
            evidence = [self.reader.inspect(frame,self.colour_points) for frame in preferred]
            states, clear = board_evidence(evidence)
            states, clear = fill_shadow_evidence(self.reader,raw,self.colour_points,
                                                 photos[-1].rectified,None,states,clear)
            unknown_types = {}
            for i in scope:
                if not clear[i]:
                    continue
                square = i % 9, i // 9
                rim = top_rim(photos[-1].rectified,self.view.points[square],SQUARE_SIZE)
                replacement = unanimous(alternate,i)
                # Enhancement can confirm a glyph only after the local
                # occupancy and colour agree with the glyph.
                glyph = LETTERS[replacement] if replacement is not None else "."
                if (states[i] == 0 and replacement == 0 and rim is None
                        and all(row[2][i] and row[0][i].argmax() == 0 for row in evidence)):
                    choice[i] = 0
                elif rim is not None and states[i]:
                    side = int(states[i])
                    if glyph != "." and (1 if glyph.isupper() else 2) == side:
                        choice[i] = replacement
                    else:
                        unknown_types[i] = side
            if cloud is not None and unknown_types and all(
                    choice[i] is not None or i in unknown_types for i in scope):
                for i,piece in cloud(enhanced[-1],unknown_types).items():
                    choice[i] = LETTERS.index(piece)
        uncertain = [item((i % 9,i // 9)) for i,value in enumerate(choice) if value is None]
        if uncertain:
            raise VisionUncertain("棋种或有无棋子待核对：" + "、".join(uncertain[:12]))
        observed = points(choice)
        if len(observed) > 32:
            raise VisionUncertain("识别出的棋子超过 32 枚，请核对棋盘光照和遮挡。")
        return observed, self.fresh_after(photos)

    def coordinates(self, shot, occupied, *, strict=True, require=(), samples=()):
        result = {}
        offsets = {}
        problems = []
        transform = np.linalg.inv(self.view.matrix)
        axes = pickup_axes(self.coordinate_robot)
        calibration = getattr(self, "camera_calibration", None)
        mapping = calibration.board_transform(self.view, shot, self.coordinate_robot) if calibration else None
        measured_rims, board_radius = board_rims(
            shot.rectified, {square: self.view.points[square] for square in occupied}, SQUARE_SIZE)

        def offset(square, center):
            real = nominal_point(*center)
            if nearest_square(real,.36) != square:
                return None
            grid = grid_point(square)
            if mapping is None:
                return axes @ (real - grid)
            actual, nominal = transform_points(mapping,[real,grid])
            return actual - nominal

        def nominal_point(x, y):
            return self.view.top_inverse @ np.asarray((x, y, 1.0))

        def locate(frame, square):
            if square in require and board_radius is not None:
                rim = top_rim(frame.rectified, self.view.points[square], SQUARE_SIZE,
                              expected_radius=board_radius)
            elif frame is shot:
                rim = measured_rims.get(square)
            else:
                rim = top_rim(frame.rectified, self.view.points[square], SQUARE_SIZE)
            if rim is not None:
                return rim.x, rim.y
            return None

        for square in self.view.points:
            center = self.view.points[square]
            nominal = self.coordinate_robot.square_xyz(square)
            if mapping is not None:
                x, y = transform_points(mapping, [grid_point(square)])[0]
                nominal = float(x),float(y),nominal[2]
            xyz = nominal
            measured = False
            if square in occupied:
                frames = (*samples, shot) if square in require else (shot,)
                centers = [locate(frame, square) for frame in frames]
                candidate_offsets = [offset(square, point) if point is not None else None
                                     for point in centers]
                if all(offset is not None for offset in candidate_offsets):
                    median_offset = np.median(candidate_offsets, axis=0)
                    spread = np.max(np.linalg.norm(candidate_offsets - median_offset, axis=1))
                    if square not in require or (spread <= PICK_CENTER_SPREAD_MM and
                                                  np.linalg.norm(median_offset) <= MAX_OFFSET_MM):
                        dx, dy = map(float, median_offset)
                        xyz = nominal[0] + dx, nominal[1] + dy, nominal[2]
                        offsets[square] = dx, dy
                        center = np.median(centers, axis=0)
                        measured = True
                if square in require and not measured:
                    problems.append(item(square))
            pixel = tuple(float(n) for n in transform_points(transform, [center])[0])
            result[square] = pixel, xyz, measured

        if strict:
            detector = self.typed.detector
            if detector is not None:
                boxes = detector.detect(shot.raw)
                claimed = {}
                for x1, y1, x2, y2, confidence, _ in boxes:
                    if confidence < .45:
                        continue
                    p = transform_points(self.view.matrix, [[(x1+x2)/2, (y1+y2)/2]])[0]
                    normalized = nominal_point(*p)
                    candidate = nearest_square(normalized, .50)
                    if candidate is None:
                        continue
                    previous = claimed.get(candidate)
                    if candidate not in occupied:
                        rim = top_rim(shot.rectified,self.view.points[candidate],SQUARE_SIZE)
                        if rim is not None and rim.support >= .57:
                            problems.append(item(candidate))
                        continue
                    if nearest_square(normalized, .43) is None:
                        if candidate in require:
                            problems.append(item(candidate))
                    elif previous is not None and np.linalg.norm(p - previous) > .34*min(STEP_X, STEP_Y):
                        problems.append(item(candidate))
                    else:
                        claimed[candidate] = p
            if problems:
                raise VisionUncertain("圆心、重叠棋子或归格待核对：" + "、".join(dict.fromkeys(problems)))
        return result, offsets

    def read_position(self, shot, previous=None, expected=None, plays=(), baseline=None):
        try:
            if expected is not None and not getattr(self, "assign_opening", False):
                observed, fresh = self.observations(shot)
                if observed != points(expected):
                    return None, None, diagnostic(observed, points(expected))
                self.coordinates(fresh, observed)
                return True, fresh, ""
            if expected is not None:
                decision, fresh, reason = self.read_colours(shot, expected=expected)
                known = points(expected)
            else:
                decision, fresh, reason = self.read_colours(shot, previous=previous, plays=plays,baseline=baseline)
                known = points(previous)
                if decision is not None:
                    origin, target = decision
                    known[target] = known.pop(origin)
            if decision is not None:
                self.coordinates(fresh, known)
            return decision, fresh, reason
        except VisionUncertain as error:
            return None, None, str(error)

    def commit_observation(self, shot, state):
        self.reader.commit_frame()
        self.emit("coordinates", self.coordinates(shot, vision.opening_positions(state), strict=False)[0])

    def relock_board(self, expected, deadline):
        # Detect the printed geometry independently of the old feature tracker.
        old = self.view
        reference = getattr(self.tracker,"reference_frame",None)
        if reference is None:
            return None
        anchor = corrected_board(reference,locate_board(reference),require_grid=True)
        if anchor is None:
            anchor = corrected_board(reference,old.corners,require_grid=True)
        if anchor is None:
            return None
        captures = []
        span = np.ptp(anchor,axis=0)
        limit = max(2.5,float(min(span))*.010)
        while monotonic() < deadline and len(captures) < 3:
            packet = self.safe_frame(deadline)
            if packet is None:
                return None
            timestamp, raw = packet
            pose = corrected_board(raw,locate_board(raw),require_grid=True)
            if pose is None:
                pose = corrected_board(raw,old.corners,require_grid=True)
            if pose is None or np.max(np.linalg.norm(pose-anchor,axis=1))>limit:
                return None
            if captures and np.max(np.linalg.norm(pose-captures[0][2],axis=1))>2.5:
                return None
            captures.append((timestamp,raw,pose))
        if len(captures) != 3:
            return None
        corners = np.float32(np.median([pose for _,_,pose in captures],axis=0))
        if self.camera_calibration is not None:
            self.camera_calibration.verify_board(corners,captures[-1][1].shape,self.coordinate_robot)
        timestamp,raw,_ = captures[-1]
        flat = rectify(raw,board_transform(corners))
        view = positioned_view(corners,flat,expected)
        tracker = SessionPoseTracker(raw,view,expected)
        if not all(tracker.verify(frame) for _,frame,_ in captures):
            return None
        self.view,self.tracker = view,tracker
        self.colour_points = shell_points(corners)
        self.window.owner.board_reference = view
        return vision.Snapshot(timestamp,raw,flat)

    def wait_snapshot(self, expected, *, landing=None, timeout=12, missed=None, relock=False):
        deadline = monotonic() + timeout
        last = "等待清晰的新画面。"
        can_relock = relock

        def refresh_pose():
            nonlocal can_relock
            if can_relock:
                can_relock = False
                return self.relock_board(expected,deadline)
            return None

        while monotonic() < deadline:
            shot = self.snapshot(deadline)
            if shot is None and can_relock:
                shot = refresh_pose()
                if shot is None:
                    last = "请让棋盘四边完整入镜，并核对棋盘位置。"
            if shot is None:
                continue
            try:
                if missed is None and landing is None:
                    matched,fresh,reason = self.read_colours(shot,expected=cells_from(expected))
                    if matched:
                        self.coordinates(fresh,expected)
                        return fresh
                    last = reason or last
                    continue
                samples = self.stable_photos(shot)
                target = board_colours(expected)
                states,clear,_ = self.physical_evidence(samples,target)
                if not clear.all():
                    last = "有无棋子或颜色待核对：" + "、".join(
                        item((i%9,i//9)) for i in np.flatnonzero(~clear)[:8])
                    refresh_pose()
                    continue
                if missed is not None and np.array_equal(states,board_colours(missed[0])):
                    raise PickupMissed(self.fresh_after(samples),missed[1])
                if not np.array_equal(states,target):
                    last = "棋子位置待核对：" + "、".join(
                        item((i%9,i//9)) for i in np.flatnonzero(states!=target)[:8])
                    refresh_pose()
                    continue
                centers, offsets = self.coordinates(samples[-1],expected,require=(landing,) if landing is not None else (),
                                                    samples=samples[:-1])
                if landing is not None:
                    delta = np.linalg.norm(offsets[landing])
                    if delta > LANDING_LIMIT_MM:
                        raise VisionUncertain(f"{item(landing)} 落子偏差 {delta:.1f} mm，目标不超过 {LANDING_LIMIT_MM:g} mm。")
                fresh = self.fresh_after(samples)
                self.emit("coordinates",centers)
                return fresh
            except PickupMissed:
                raise
            except VisionUncertain as error:
                last = str(error)
        raise VisionUncertain(last)

    def command(self, arm, message, *, motion=False, on_motion=None):
        self.check_running()
        if motion:
            self.watch.wait_clear(self.cancelled)
        replies = Queue(maxsize=1)
        try:
            def receive():
                try:
                    while True:
                        line=arm.responses.readline(4096).decode("utf-8").strip()
                        if line.startswith("pose "):
                            point=json.loads(line[5:])
                            if (isinstance(point,list) and len(point)==3 and
                                    all(type(q) in (int,float) and math.isfinite(q) for q in point)):
                                self.emit("nozzle",tuple(point))
                            continue
                        replies.put(None if line=="done" else RuntimeError(line.removeprefix("error:") or "机械臂连接已关闭。"))
                        return
                except (OSError,ValueError) as error:
                    replies.put(error)
            if on_motion is not None:
                on_motion()
            arm.send_line(message + (" track" if motion else ""))
            Thread(target=receive,daemon=True).start()
            deadline = monotonic() + 50
            while monotonic() < deadline:
                if motion:
                    problem = self.watch.current_problem()
                    if problem:
                        raise VisionUncertain(problem)
                try:
                    result = replies.get(timeout=.05)
                except Empty:
                    if motion:
                        self.check_running()
                    continue
                if result is not None:
                    raise result
                return
            raise VisionUncertain("机械臂回执超时。")
        finally:
            if motion:
                with self.watch.lock:
                    self.watch.moving = False
                    self.watch.clear_frames = 0

    def pause_arm(self, arm):
        try:
            arm.send_line("pause")
        except OSError:
            pass

    def pickup_sample(self, baseline, observed, required):
        for attempt in range(2):
            photos = self.stable_photos(baseline)
            shot = photos[-1]
            if not stable_change(self.view.differences(baseline.rectified,shot.rectified)):
                raise VisionUncertain("开始搬运前盘面发生变化，请重新识别。")
            try:
                centers, offsets = self.coordinates(shot,observed,require=required,samples=photos[:-1])
            except VisionUncertain:
                if attempt:
                    raise
            else:
                return shot,centers,offsets

    def execute(self, state, baseline, first_stage):
        a, b = [tuple(p) for p in state["move"]]
        before, middle, final = [unflatten(state[key]) for key in ("before", "middle", "final")]
        arm = manual.ManualRobot()
        transfer_pending = False

        def begin_transfer():
            nonlocal transfer_pending
            transfer_pending = True

        try:
            if arm.connect_robot() != 0:
                raise VisionUncertain("请在机械臂控制窗口开启下棋&抓取。")
            arm.client.settimeout(50)
            pick_z, place_z = self.settings.heights()
            observed = middle if first_stage == "black" else before
            fresh = self.wait_snapshot(observed, timeout=10)
            if not stable_change(self.view.differences(baseline.rectified,fresh.rectified)):
                raise VisionUncertain("开始搬运前盘面发生变化，请重新识别。")
            baseline = fresh
            required = (a,b) if first_stage == "capture" else (a,)
            baseline,centers,offsets = self.pickup_sample(baseline,observed,required)
            self.emit("coordinates", centers)

            def pick(p):
                x, y, _ = centers[p][1]
                return x, y, pick_z

            state["pickup_xyz"] = {item(p): pick(p) for p in required}
            # Use the same calibrated sample for pickup and placement. For captures,
            # remove the victim's measured offset to get the target intersection.
            x,y,_ = centers[b][1]
            dx,dy = offsets.get(b,(0.,0.))
            target = (x-dx,y-dy,place_z)
            state["landing_xyz"] = target
            black = transfer(pick(a), target, PARK_POINT)
            actions = list(black)
            if first_stage == "capture":
                tray = state["slot"]
                capture_route = transfer(pick(b), tray[2], PARK_POINT, clearance_z=place_z,
                                         elevated_target=tray[0] == "fixed")
                actions = list(capture_route) + actions
            self.command(arm, "chess prepare " + json.dumps(actions, separators=(",", ":"), allow_nan=False))
            def run_pair(index, source, origin, result, destination, pick_label, place_label, *, landing=None,
                         clearance_z=None, elevated_target=False):
                nonlocal transfer_pending,baseline
                source_id = item(source)
                retries = state.setdefault("automatic_pick_retries",{})
                commanded = tuple(state["pickup_xyz"][source_id])
                replanned = False
                while True:
                    state["step"] = pick_label
                    self.settings.record(state)
                    self.emit("step", (pick_label,origin))
                    self.command(arm, f"chess step {index}", motion=True, on_motion=begin_transfer)
                    state["step"] = place_label
                    self.settings.record(state)
                    self.emit("step", (place_label, result if landing is None else None))
                    self.command(arm, f"chess step {index+1}", motion=True)
                    transfer_pending = False
                    if landing is not None:
                        self.emit("verify",None)
                    try:
                        baseline = self.wait_snapshot(result,landing=landing,
                            missed=(origin,source),relock=True)
                        return replanned
                    except PickupMissed as miss:
                        if retries.get(source_id,0):
                            raise VisionUncertain(f"{source_id} 重吸后棋子仍在原格，请检查吸嘴后继续。") from miss
                        baseline, positions, deltas = self.pickup_sample(miss.shot,origin,(source,))
                        x,y,_ = positions[source][1]
                        if np.linalg.norm(np.subtract((x,y),commanded[:2])) < .35:
                            # A second contact still lies within one millimetre of the observed centre.
                            dx,dy = deltas[source]
                            shift = -.70 if dx>0 else .70
                            if math.hypot(dx+shift,dy)<=MAX_OFFSET_MM:
                                x += shift
                        commanded = (x,y,pick_z)
                        if landing is not None:
                            tx,ty,_ = positions[landing][1]
                            ox,oy = deltas.get(landing,(0.,0.))
                            destination = (tx-ox,ty-oy,place_z)
                            state["landing_xyz"] = destination
                        retries[source_id] = 1
                        state["pickup_xyz"][source_id] = commanded
                        state["step"] = f"微调吸嘴并重吸 {source_id}"
                        self.settings.record(state)
                        self.emit("coordinates",positions)
                        self.emit("step",(state["step"],origin))
                        route = transfer(commanded,destination,PARK_POINT,clearance_z=clearance_z,
                                         elevated_target=elevated_target)
                        self.command(arm, "chess prepare " + json.dumps(route,separators=(",",":"),allow_nan=False))
                        index,replanned = 0,True
                        pick_label = state["step"]

            start = 0
            if first_stage == "capture":
                tray_side,index,tray_point = state["slot"]
                retried = run_pair(0,b,before,middle,tray_point,"取走被吃棋子",
                    f"放入{slot_name(tray_side,index)}",clearance_z=place_z,elevated_target=tray_side=="fixed")
                if tray_side != "fixed":
                    self.settings.mark(tray_side,index,"occupied")
                baseline,centers,new_offsets = self.pickup_sample(baseline,middle,(a,))
                self.emit("coordinates", centers)
                start = 2
                if retried or np.linalg.norm(np.subtract(new_offsets[a], offsets[a])) > .7:
                    state["pickup_xyz"][item(a)] = pick(a)
                    x,y,_ = centers[b][1]
                    target = (x,y,place_z)
                    state["landing_xyz"] = target
                    route = transfer(pick(a),target,PARK_POINT)
                    self.command(arm, "chess prepare " + json.dumps(route,separators=(",",":"),allow_nan=False))
                    start = 0
            run_pair(start,a,middle,final,target,"吸取机器棋子","放下棋子并撤离",landing=b)
            return baseline
        except Exception:
            self.emit("nozzle",None)
            if transfer_pending:
                self.pause_arm(arm)
            raise
        finally:
            arm.close()

    def wait_user(self):
        while not self.recheck.wait(.1):
            self.check_running()
        self.recheck.clear()
        self.last_notice = None

    def recovery_view(self, state):
        expected = unflatten(state["before"])
        deadline = monotonic() + 22
        while monotonic() < deadline:
            shot = self.safe_frame(deadline)
            if shot is None:
                break
            _, raw = shot
            corners = corrected_board(raw,self.window.corners(raw))
            if corners is None:
                continue
            try:
                self.view = positioned_view(corners, rectify(raw, board_transform(corners)), expected)
                self.tracker = SessionPoseTracker(raw, self.view, expected)
                self.colour_points = shell_points(corners)
            except VisionUncertain:
                continue
            self.window.owner.board_reference = self.view
            return
        raise VisionUncertain("恢复时无法定位棋盘，请恢复相机视野后重新打开对弈。")

    def recovery_position(self, shot, allowed, final, baseline=None):
        photos = self.stable_photos(shot)
        states, clear, _ = self.physical_evidence(photos,None)
        if not clear.all():
            spots = np.flatnonzero(~clear)
            raise VisionUncertain("有无棋子或颜色待核对：" + "、".join(
                item((i%9,i//9)) for i in spots[:8]))
        options = [layout for layout in allowed if np.array_equal(states,board_colours(layout))]
        fresh = self.fresh_after(photos)
        if len(options) != 1:
            reference = board_colours(final)
            names = ("空","红子","黑子")
            spots = np.flatnonzero(states != reference)
            info = "，".join(f"{item((i%9,i//9))} 应为{names[reference[i]]}，相机为{names[states[i]]}"
                             for i in spots[:8])
            raise VisionUncertain("盘面与本步不符：" + info)
        matched = options[0]
        if baseline is not None:
            unchanged = {p for p,piece in matched.items() if all(layout.get(p) == piece for layout in allowed)}
            changes = self.view.differences(self.view.snapshot(baseline.raw),fresh.rectified)
            shifted = sorted(p for p in unchanged if changes[p] >= .055)
            if shifted:
                raise VisionUncertain("以下棋子外观或位置也有变化，请核对：" +
                                      "、".join(item(p) for p in shifted[:8]))
        else:
            # A resumed session has no pre-move image for stationary pieces.
            # A full reading that preserves the inventory can still reveal a swap.
            try:
                typed, fresh = self.observations(fresh)
            except VisionUncertain:
                pass
            else:
                if typed != matched and Counter(typed.values()) == Counter(matched.values()):
                    raise VisionUncertain("已识别到棋种位置变化：" + diagnostic(typed,matched))
        return matched,fresh

    def recover(self, state, baseline=None):
        before, middle, final = [unflatten(state[key]) for key in ("before", "middle", "final")]
        _, b = [tuple(p) for p in state["move"]]
        with self.watch.lock:
            self.watch.moving = False
        self.recheck.clear()
        motion_stopped = state["step"].startswith(("吸取","取走","放下","放入"))
        if motion_stopped:
            guidance = ("请移开手并等机械臂停稳。若控制窗口显示已停止，先恢复动作；"
                        "若吸嘴起点未知，先建立安全位置。核对吸嘴和实物盘面后继续。")
        else:
            guidance = "请移开手和遮挡，摆正提示格的棋子后继续。"
        message = f"{state['step']}。{guidance}"
        self.emit("recovering", (message,before))
        while True:
            self.notice(message, action="retry")
            self.wait_user()
            allowed = [before]
            if state["slot"] or not state.get("capture"):
                if middle != before and state["slot"]:
                    allowed.append(middle)
                allowed.append(final)
            try:
                if self.watch.problem:
                    self.watch.stop.set()
                    self.watch.worker.join(timeout=2)
                    self.watch = manual.HandWatch(self.window)
                    self.watch.worker.start()
                deadline = monotonic() + 8
                last = "棋盘被挡住或没有新帧。"
                while monotonic() < deadline:
                    shot = self.snapshot(deadline)
                    if shot is None:
                        shot = self.relock_board(final,deadline)
                    if shot is None:
                        continue
                    try:
                        observed, fresh = self.recovery_position(shot,allowed,final,baseline)
                        centers,_ = self.coordinates(fresh,observed,strict=False)
                        self.emit("coordinates",centers)
                    except VisionUncertain as error:
                        last = str(error)
                    else:
                        break
                else:
                    shot = None
                if shot is None:
                    raise VisionUncertain(last)
                slot = state["slot"]
                if (observed == final and (slot or not state.get("capture"))) or (observed == middle and slot):
                    if slot and slot[0]!="fixed":
                        self.settings.mark(slot[0],slot[1],"occupied")
                    if observed == final:
                        return self.wait_snapshot(final, landing=b, relock=True)
                    self.notice("吃子已完成，确认吸嘴为空并准备好后，只续搬机器棋子。", action="resume")
                    self.wait_user()
                    return self.execute(state, fresh, "black")
                if observed == before:
                    if state.get("capture", bool(slot)) and slot is None:
                        slot = self.settings.reserve()
                        state["slot"] = slot
                        self.settings.record(state)
                    if slot and slot[0]!="fixed":
                        self.notice(f"请确认吸嘴和{slot_name(*slot[:2])}为空，再继续搬运。", action="resume")
                    else:
                        self.notice("请确认吸嘴为空且机械臂可用，再继续搬运。", action="resume")
                    self.wait_user()
                    if slot and slot[0]!="fixed":
                        self.settings.mark(slot[0], slot[1], "reserved")
                    return self.execute(state, fresh, "capture" if slot else "black")
            except (RuntimeError, ValueError, OSError) as error:
                self.check_running()
                message = str(error)

    def run(self):
        self.watch.worker.start()
        try:
            state = None
            if self.start_position is None:
                state=self.settings.pending()
            else:
                self.settings.abandon()
            if state is not None:
                self.human_black=bool(state.get("human_black",False))
                self.machine_black=not self.human_black
                self.emit("sides",self.human_black)
                self.recovery_view(state)
                baseline = self.recover(state)
                self.game.history = tuple(chess.Position(*p) for p in state["history"])
                self.game.moves = state["tokens"]
                self.game.fen = state.get("fen")
                self.settings.clear()
                if state["winner"]:
                    self.emit("end", state["winner"] + "获胜")
                    return
            else:
                self.emit("sides",self.human_black)
                turn_black=False
                if self.start_position is not None:
                    black,use_cloud=self.start_position[:2]
                    while True:
                        try:
                            baseline,initial=self.arbitrary_opening(black,use_cloud)
                        except VisionUncertain as error:
                            self.check_running()
                            self.emit("scanning",str(error))
                            continue
                        break
                    turn_black=self.setup_turn_black
                    if not manual.can_play(self.game.history[-1]):
                        self.emit("end","当前行棋方无合法走法。")
                        return
                    if turn_black != self.human_black:
                        self.commit_observation(baseline,initial)
                        baseline=self.play_machine(self.game.prepare_machine(self.machine_black),baseline)
                        if not manual.can_play(self.game.history[-1]):
                            return
                else:
                    baseline=self.opening()
            while True:
                self.check_running()
                position=self.game.history[-1]
                physical=physical_position(position,self.human_black)
                self.commit_observation(baseline,physical)
                self.emit("ready",(physical,player_plays(position,self.human_black)) if self.human_black else physical)
                move, observed = self.recognize_player(baseline)
                indices=tuple(chess.parse(manual.square_name((8-x,9-y) if self.human_black else (x,y))) for x,y in move)
                after=manual.legal_move(position,indices)
                player_position=physical_position(after,self.machine_black)
                self.commit_observation(observed,player_position)
                self.emit("red",(move,player_position))
                turn=self.game.player_move(*move,self.human_black) if self.human_black else self.game.prepare(*move)
                if not turn.black_move:
                    self.emit("end",turn.winner+"获胜")
                    return
                baseline=self.play_machine(turn,observed)
                if turn.winner:
                    return
        finally:
            if self.window.owner.board_reference is self.view:
                self.window.owner.board_reference = None
            self.watch.stop.set()
            self.watch.worker.join(timeout=2)
            self.game.close()
            self.coordinate_robot.close()

    def play_machine(self,turn,baseline):
        self.emit("black", (turn.black_move, turn.red_position))
        before = vision.opening_positions(turn.red_position)
        middle = before.copy()
        if turn.captures:
            middle.pop(turn.black_move[1])
        actual=physical_position(turn.position,self.human_black)
        final=vision.opening_positions(actual)
        state = {"move": turn.black_move, "before": flatten(before), "middle": flatten(middle),
                 "final": flatten(final), "slot": None, "capture": turn.captures,
                 "step": "复核和路径校验",
                 "history": position_data(turn.history), "tokens": self.game.moves + self.game.pending,
                 "winner": turn.winner, "fen": self.game.fen, "human_black":self.human_black}
        self.settings.record(state)
        try:
            if turn.captures:
                state["slot"] = self.settings.reserve()
                self.settings.record(state)
            baseline = self.execute(state, baseline, "capture" if turn.captures else "black")
        except (RuntimeError, ValueError, OSError) as error:
            self.check_running()
            state["step"] += "：" + str(error)
            self.settings.record(state)
            baseline = self.recover(state, baseline)
        self.game.commit(turn)
        self.reader.commit_frame()
        self.settings.clear()
        if turn.winner:
            self.commit_observation(baseline,actual)
            self.emit("ready",(actual,()) if self.human_black else actual)
            self.emit("end", turn.winner + "获胜")
        return baseline
