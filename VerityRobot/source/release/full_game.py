"""Verified visual Xiangqi turns using the existing camera, rules, and arm service."""
import json
from collections import Counter
import math
from queue import Empty, Queue
from threading import Thread
from time import monotonic, time_ns
from uuid import uuid4

import cv2
import numpy as np

from robot.operation_log import context, event as audit, tracked, wire_command
from robot import point_trims
from robot import chess, manual_chess as manual
from robot.board_mapping import (
    BOARD_MAPPING_REQUIRED, BOARD_MOVED, calibration_key, validation_key, logical_corners, same_pose,
    fit_board, same_camera_scene, scene_features,
)
from robot import vision_chess as vision
from robot.chess_transfer import LANDING_LIMIT_MM, Settings, slot_name, transfer
from robot.fixed_turns import ConfirmedSession as PreviousSession, SessionCamera
from robot.pikafish_game import EngineGame
from robot.game_speech import turn_prompt
from robot.game_board import LETTERS, plane
from robot.game_disc import patch_set, STEP
from robot.game_decoder import DiscReader
from robot.game_fusion import four_views
from robot.game_read import cells_from
from robot.piece_rim import board_rims, top_rim
from robot.position_setup import initial_position, review_chips
from robot.snapshot_vision import (
    BoardView, PoseTracker, VisionUncertain, board_transform, frame_score, grid_point,
    locate_board as locate_board_contour, order_corners,
    GRID_MARGIN, nearest_square, rectify, transform_points, STEP_X, STEP_Y, MAX_OFFSET_MM, find_disc, SQUARE_SIZE, WARP_SIZE,
)
from robot.colour_read import ColourReader, shell_points, colours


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


def positioned_view(corners, rectified, pieces):
    if len(pieces)>=12:
        try:
            return BoardView(corners,rectified,pieces)
        except VisionUncertain:
            pass
    return GridBoardView(corners)


def board_evidence(rows, rectified=None, reference=None, *, images=(), centers=None):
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
            def empty_rim(frame):
                return (top_rim(frame,center,SQUARE_SIZE,max_distance=.38) is None and
                        find_disc(frame,center,max_distance=.43,min_support=.62) is None)
            if all(empty_rim(frame) for frame in (images or (rectified,))):
                states[i],clear[i]=0,True
    if len(images) >= 3:
        # The river lettering and shadows at the lower left can dominate a
        # square-centred crop. Check red ink inside the measured piece face.
        for i in np.flatnonzero(visible & (states != 0) & ((states != 1) | ~clear)):
            square = i % 9, i // 9
            if square[1] not in (4, 5) and not (square[0] <= 3 and square[1] >= 6):
                continue
            center = centers[square] if centers is not None else grid_point(square)
            if sum(red_piece_face(frame, center) for frame in images) >= 2:
                states[i], clear[i] = 1, True
    return states,clear


def red_piece_face(image, center):
    rim = top_rim(image, center, SQUARE_SIZE, max_distance=.38)
    if rim is None or rim.support < .59:
        return False
    size = 2 * round(.64 * rim.radius) + 1
    chip = cv2.getRectSubPix(image, (size, size), (rim.x, rim.y))
    axis = np.arange(size) - size // 2
    interior = np.hypot(axis[:, None], axis) <= .63 * rim.radius
    ink = chip[interior].astype(np.float32)
    light = ink.mean(axis=1)
    chroma = ink[:, 2] - np.maximum(ink[:, 0], ink[:, 1])
    background = np.median(chroma[light >= np.median(light)])
    red_hue = ink[:, 1] - ink[:, 0] <= .45 * (ink[:, 2] - ink[:, 1]) + 3
    return np.mean(red_hue & (chroma >= 16) & (chroma - background >= 13)) >= .035


def refine_bezel(gray, corners):
    """Fit each outer edge away from the corners and the folding seam."""
    lo, hi = 8, 200
    target = np.float32(((lo, lo), (hi, lo), (hi, hi), (lo, hi)))
    matrix = cv2.getPerspectiveTransform(corners, target)
    flat = cv2.warpPerspective(gray, matrix, (209, 209)).astype(np.float32)
    positions = np.r_[24:90, 119:185]
    lines = []
    for i in range(4):
        band = flat[lo-5:lo+6, positions]
        gradient = band[:-2] - band[2:]
        strongest = gradient.argmax(axis=0)
        keep = gradient[strongest, np.arange(len(positions))] >= 20
        if np.count_nonzero(keep) < len(positions) / 2:
            return corners
        points = np.float32(np.column_stack((positions[keep], lo-4+strongest[keep])))
        for _ in range(i):
            points = np.column_stack((208-points[:, 1], points[:, 0]))
        vx, vy, x, y = cv2.fitLine(points, cv2.DIST_L1, 0, .01, .01).ravel()
        lines.append((vy, -vx, vy*x-vx*y))
        flat = np.rot90(flat)
    refined = np.float32([
        np.linalg.solve(np.array([lines[i-1][:2], lines[i][:2]]),
                        np.array([lines[i-1][2], lines[i][2]]))
        for i in range(4)
    ])
    return transform_points(np.linalg.inv(matrix), refined)


def locate_board(frame):
    """Find the bezel even when the folding seam splits its contour."""
    shell = locate_board_contour(frame)
    if shell is not None:
        return shell

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    limit = int(np.clip(np.percentile(gray, 42) - 18, 43, 117))
    dark = cv2.inRange(smooth, 0, limit)
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    best_score = 0.0
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:38]:
        if cv2.contourArea(contour) <= .085 * width * height:
            break
        hull = cv2.convexHull(contour)
        outline = cv2.approxPolyDP(hull, .01 * cv2.arcLength(hull, True), True)
        if len(outline) != 4 or cv2.contourArea(outline) >= .88 * width * height:
            continue
        corners = order_corners(outline)
        if np.any(corners < 1) or np.any(corners > (width - 2, height - 2)):
            continue
        sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
        if sides.min() < 90 or sides.max() > 2.65 * sides.min():
            continue
        matrix = board_transform(corners)
        flat = cv2.resize(rectify(gray, matrix), (192, 192))
        score = frame_score(flat)
        if score <= best_score:
            continue
        # A hull can bridge gaps. Require a visible dark bezel on every side.
        mask = cv2.resize(rectify(dark, matrix), (192, 192), interpolation=cv2.INTER_NEAREST)
        borders = (mask[1:10, 15:-15], mask[-10:-1, 15:-15],
                   mask[15:-15, 1:10].T, mask[15:-15, -10:-1].T)
        if any(np.max(np.mean(side != 0, axis=1)) < .50 for side in borders):
            continue
        shell, best_score = refine_bezel(smooth, corners), score
    return shell


def grid_matches(frame, corners):
    """Require printed line evidence across both axes of the detected shell."""
    flat = cv2.cvtColor(rectify(frame,board_transform(corners)),cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(flat,35,90) > 0
    lo, hi = round(GRID_MARGIN), round(WARP_SIZE-1-GRID_MARGIN)
    area = edges[lo:hi+1,lo:hi+1]
    for axis, (step,count) in enumerate(((STEP_X,9),(STEP_Y,10))):
        profile = area.mean(axis=axis)
        supported = []
        for i in range(count):
            center = round(i*step)
            radius = round(.16*step)
            band = profile[max(0,center-radius):center+radius+1]
            if len(band) and np.max(band) >= max(.10,np.median(profile)*2):
                supported.append(i)
        if len(supported)<4 or supported[-1]-supported[0]<4:
            return False
    return True


def refine_grid_corners(frame, corners):
    """Fit the printed rows and columns inside the coarse shell projection."""
    matrix = board_transform(corners)
    gray = cv2.cvtColor(rectify(frame,matrix),cv2.COLOR_BGR2GRAY)
    lines = cv2.HoughLinesP(cv2.Canny(gray,36,94),1,np.pi/360,36,
                           minLineLength=56,maxLineGap=12)
    if lines is None:
        return None
    bands = ({},{})
    middle = (WARP_SIZE-1)/2
    for a,b,c,d in lines[:,0].astype(float):
        dx,dy = c-a,d-b
        if abs(dy)>=56 and abs(dx)<=.14*abs(dy):
            axis, slope, start, orthogonal, length = 0,dx/dy,a,b,abs(dy)
        elif abs(dx)>=56 and abs(dy)<=.14*abs(dx):
            axis, slope, start, orthogonal, length = 1,dy/dx,b,a,abs(dx)
        else:
            continue
        step,count = ((STEP_X,9),(STEP_Y,10))[axis]
        center = start+slope*(middle-orthogonal)
        index = round((center-GRID_MARGIN)/step)
        if 0<=index<count and abs(center-GRID_MARGIN-index*step)<=.43*step:
            bands[axis].setdefault(index,[]).append((center,slope,length))

    def representative(groups):
        result = {}
        for index,traces in groups.items():
            data = np.asarray(traces)
            support = (np.abs(data[:,0,None]-data[:,0])<5) @ data[:,2]
            dominant = (data[support.argmax(),0])
            good = np.abs(data[:,0]-dominant)<5
            center,slope = np.average(data[good,:2],axis=0,weights=data[good,2])
            result[index] = center-slope*middle,slope
        return result

    cols,rows = map(representative,bands)
    if any(len(axis)<4 or max(axis)-min(axis)<4 for axis in (cols,rows)):
        return None
    source, observed = [], []
    for col,(x0,dy) in cols.items():
        for row,(y0,dx) in rows.items():
            x = (x0+dy*y0)/(1-dx*dy)
            source.append(grid_point((col,row)))
            observed.append((x,y0+dx*x))
    fit, mask = cv2.findHomography(np.float32(source),np.float32(observed),cv2.RANSAC,.095*SQUARE_SIZE)
    if fit is None or mask.sum()<.60*len(source):
        return None
    inliers = np.asarray(source)[mask.ravel()!=0]
    if np.any(np.ptp(inliers,axis=0)<[4*STEP_X,4*STEP_Y]):
        return None
    edge = WARP_SIZE-1
    bounds = np.float32(((0,0),(edge,0),(edge,edge),(0,edge)))
    measured = transform_points(fit,bounds)
    if (not np.isfinite(measured).all() or not cv2.isContourConvex(measured)
            or np.max(np.linalg.norm(measured-bounds,axis=1)) > .82*SQUARE_SIZE):
        return None
    return transform_points(np.linalg.inv(matrix),measured)


def piece_center(image, expected, radius=None):
    # Prefer the local rim before including edges from neighbouring pieces.
    rim = top_rim(image,expected,SQUARE_SIZE,max_distance=.30,expected_radius=radius)
    if rim is None and radius is not None:
        local = top_rim(image,expected,SQUARE_SIZE,max_distance=.30)
        if local is not None and local.support >= .48 and abs(local.radius-radius)<=.12*radius:
            rim = local
    if rim is None:
        rim = top_rim(image,expected,SQUARE_SIZE,max_distance=.38,expected_radius=radius)
    if rim is None:
        rim = find_disc(image,expected,max_distance=.40,min_support=.63)
        if rim is not None and (not .32*SQUARE_SIZE <= rim.radius <= .56*SQUARE_SIZE
                or (radius is not None and abs(rim.radius-radius)>.14*radius)):
            return None
    return rim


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


def inspect_piece_types(reader, frame, points, focus=()):
    observation = reader.observe(frame,points=points)
    if observation is not None and "centered" in observation:
        uncertain = (observation["occ"] >= .62) & (observation["area"] >= .95)
        uncertain &= observation["visual"][:,1:].max(axis=1) < .90
        indices = sorted(set(np.flatnonzero(uncertain)) | {i for i in focus if observation["area"][i] >= .95})
        if len(indices):
            patches = patch_set(frame,plane(points))
            recentered = []
            squares = []
            for i in indices:
                rim = top_rim(patches[i],(36,36),STEP,max_distance=.38 if i in focus else .30)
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


def fill_shadow_evidence(reader, frames, points, rectified, reference, states, clear, *, images=()):
    if clear.all():
        return states, clear
    enhanced = [reader.inspect(shadow_detail(frame),points) for frame in frames]
    alternative, reliable = board_evidence(enhanced,shadow_detail(rectified),reference,
                                           images=[shadow_detail(frame) for frame in images])
    # Keep confident raw observations; support must still agree across enhanced frames.
    if not np.any(clear & reliable & (states!=alternative)):
        adopt=~clear & reliable
        states[adopt],clear[adopt]=alternative[adopt],True
    return states, clear


def opening_evidence(reader, frames, corners, reference, rectified):
    points = shell_points(corners)
    rows = [reader.inspect(recognition_frame(frame), points) for frame in frames]
    matrix = board_transform(corners)
    images = tuple(rectify(frame, matrix) for frame in frames)
    states, clear = board_evidence(rows, rectified, reference, images=images)
    if not clear.all():
        return fill_shadow_evidence(reader,frames,points,rectified,reference,states,clear)
    return states, clear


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


def exposed_position_mark(image, center):
    """Recognize the four printed right angles around a cannon intersection."""
    scale = SQUARE_SIZE
    x, y = np.rint(center).astype(int)
    reach = round(.35 * scale)
    patch = image[y-reach:y+reach+1, x-reach:x+reach+1]
    if patch.shape[:2] != (2*reach+1, 2*reach+1):
        return False
    # Red ink or an unambiguous piece rim vetoes the printed-mark match.
    hue, saturation, value = cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
    if np.mean(((hue <= 10) | (hue >= 168)) & (saturation >= 60) & (value >= 60)) > .025:
        return False
    gray = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    cutoff = np.percentile(gray,65) - 22
    dark = gray < cutoff
    near = round(.12*scale)
    far = round(.24*scale)
    thickness = max(1,round(.04*scale))
    shift = round(.08*scale)
    arms = np.arange(near,far+1)
    for cy in range(reach-shift,reach+shift+1):
        for cx in range(reach-shift,reach+shift+1):
            matched = 0
            for sx, sy in ((-1,-1),(1,-1),(1,1),(-1,1)):
                across = cx + sx*arms
                down = cy + sy*arms
                vertical = dark[np.ix_(down,np.arange(cx+sx*near-thickness,cx+sx*near+thickness+1))]
                horizontal = dark[np.ix_(np.arange(cy+sy*near-thickness,cy+sy*near+thickness+1),across)]
                if vertical.any(axis=1).mean() >= .65 and horizontal.any(axis=0).mean() >= .65:
                    matched += 1
            if matched >= 3:
                rim = top_rim(image,center,scale,max_distance=.30)
                if rim is None:
                    return True
                if rim.radius >= .37*scale:
                    return rim.support < .52
                # The printed brackets can produce a strong but undersized arc.
                return top_rim(image,center,scale,max_distance=.30,expected_radius=.44*scale) is None
    return False


class LayoutMismatch(VisionUncertain):
    pass


def dropped_square(origin, observed, source, target):
    if source in observed or target in observed or source not in origin:
        return None
    added = set(observed)-set(origin)
    if len(added) != 1:
        return None
    square = added.pop()
    trial = origin.copy()
    trial[square] = trial.pop(source)
    return square if trial == observed else None


class PickupMissed(VisionUncertain):
    def __init__(self, shot, square):
        super().__init__(f"{item(square)} 棋子仍在原格，未吸取成功。")
        self.shot = shot


MAX_CAMERA_FRAME_AGE = 1.5


class ReviewObstructed(VisionUncertain):
    """Fresh evidence could not establish a visible board state."""


def send_arm_command(arm, message, camera_problem, cancelled, report, *, motion=True, on_motion=None):
    if motion:
        if cancelled.is_set():
            raise VisionUncertain("已停止机械臂动作。")
        problem = camera_problem()
        if problem:
            raise VisionUncertain(problem)
    complete_transfer = message == "chess transfer"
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
                            report(tuple(point))
                        continue
                    replies.put(None if line=="done" else RuntimeError(line.removeprefix("error:") or "机械臂连接已关闭。"))
                    return
            except (OSError,ValueError) as error:
                replies.put(error)
        if on_motion is not None:
            on_motion()
        arm.send_line(wire_command(message + (" track" if motion else "")))
        Thread(target=receive,daemon=True).start()
        deadline = monotonic() + (90 if complete_transfer else 50)
        while monotonic() < deadline:
            if motion and not complete_transfer:
                problem = camera_problem()
                if problem:
                    raise VisionUncertain(problem)
            try:
                result = replies.get(timeout=.05)
            except Empty:
                if motion and cancelled.is_set():
                    raise VisionUncertain("已停止机械臂动作。")
                continue
            if result is not None:
                raise result
            if motion and cancelled.is_set():
                raise VisionUncertain("已停止机械臂动作。")
            return
        audit("usb_service_timeout", status="FAILED", error="机械臂回执超时", command=message)
        raise VisionUncertain("机械臂回执超时。")
    except Exception:
        if motion:
            try:
                arm.send_line("pause")
            except OSError:
                pass
        raise
class BoardShift(VisionUncertain):
    pass


class ConfirmedSession(PreviousSession):
    def __init__(self, owner, cancelled, recheck, emit, start_position=None):
        self.configure_session(owner,cancelled,recheck,emit)
        self.game = EngineGame(self.window.chess_think_depth,cancelled)
        self.typed = DiscReader()
        self.start_position = start_position
        self.human_black = bool(start_position and len(start_position)>2 and start_position[2])
        self.machine_black = not self.human_black
        self.cloud_used = False
        self.opening_edits = start_position[3] if start_position and len(start_position)>3 else {}

    def configure_session(self, owner, cancelled, recheck, emit):
        self.window = SessionCamera(owner,cancelled)
        self.cancelled, self.recheck, self.emit = cancelled,recheck,emit
        self.notify = self.notice
        self.last_notice = None
        self.reader = ColourReader()
        self.frame_serial = self.window.feed.serial
        self.view = None
        self.tracker = None
        self.board = owner.board_mapping
        self.board_store = owner.board_store
        reference = getattr(owner,"visual_reference",None)
        self.grid_corners = (reference[1] if self.board is not None and reference is not None
                             and same_pose(reference[0],self.board.corners)
                             else self.board.corners if self.board is not None else None)
        self.settings = Settings(manual.robot_master.ROOT)

    def camera_problem(self):
        feed = self.window.feed
        with feed.condition:
            frame = feed.latest
            if (not self.window.preview_running or frame is None
                    or monotonic()-frame[0] >= MAX_CAMERA_FRAME_AGE):
                return "相机画面未及时更新，机械臂动作已中止。"
        return ""

    def safe_frame(self, deadline):
        feed = self.window.feed
        with feed.condition:
            while monotonic() < deadline:
                self.check_running()
                if not self.window.preview_running:
                    raise VisionUncertain("相机预览已中断，请检查相机连接。")
                packet = feed.latest
                if packet is not None and feed.serial != self.frame_serial:
                    self.frame_serial = feed.serial
                    stamp,raw,_ = packet
                    if monotonic()-stamp < MAX_CAMERA_FRAME_AGE:
                        return stamp,raw
                feed.condition.wait(max(0.,min(.1,deadline-monotonic())))
        return None

    def arbitrary_opening(self, black, use_cloud):
        deadline = monotonic() + 28
        positioned = False
        while monotonic() < deadline:
            pair = self.safe_frame(deadline)
            if pair is None:
                break
            _, raw = pair
            corners = self.grid_corners
            if not positioned:
                shell = locate_board(raw)
                if tuple(raw.shape[:2]) != tuple(self.board.shape) or not same_pose(shell,self.board.shell):
                    continue
                positioned = True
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
        shot, _ = self.arbitrary_opening(None, False)
        return shot

    def stable_photos(self, initial, collected=3, *, logical=False):
        photos = [initial]
        seen = {initial.raw.tobytes()}
        deadline = monotonic() + 3
        while len(photos) < collected and monotonic() < deadline:
            shot = self.snapshot(deadline)
            if shot is None:
                # A board-position check can reject an individual frame.
                continue
            data = shot.raw.tobytes()
            if not logical and any(not stable_change(self.view.differences(previous.rectified,shot.rectified)) for previous in (photos[0],photos[-1])):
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
        images = [p.rectified for p in photos]
        states, clear = board_evidence(evidence,images[-1],reference,images=images,centers=self.view.points)
        states, clear = fill_shadow_evidence(self.reader,[p.raw for p in photos],self.colour_points,
                                              photos[-1].rectified,reference,states,clear,images=[p.rectified for p in photos])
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
        if reference is not None:
            self.confirm_exposed_marks(photos,evidence,states,clear,np.asarray(reference)==0)
        return states,clear,evidence

    def confirm_exposed_marks(self, photos, evidence, states, clear, allow_empty):
        if len(photos) < 3 or len(evidence) != len(photos):
            return
        for i in np.flatnonzero(allow_empty & ((states!=0) | ~clear)):
            if not all(row[2][i] for row in evidence):
                continue
            center = self.view.points[i%9,i//9]
            if all(exposed_position_mark(photo.rectified,center) for photo in photos):
                states[i],clear[i] = 0,True

    def read_colours(self, shot, *, expected=None, previous=None, plays=(), baseline=None):
        photos=self.stable_photos(shot,logical=expected is not None)
        reference=colours(expected if expected is not None else previous)
        states,clear,evidence = self.physical_evidence(photos,reference)
        if baseline is not None and not clear.all():
            distances=[self.view.differences(baseline.rectified,p.rectified) for p in photos]
            for i in np.flatnonzero(~clear):
                square=i%9,i//9
                if all(row[2][i] for row in evidence) and all(d[square]<.014 for d in distances):
                    states[i],clear[i]=reference[i],True
            unknown = np.flatnonzero(~clear)
            if expected is None and len(unknown) == 1:
                i = unknown[0]
                square = i%9,i//9
                if (reference[i] != 0 and all(row[2][i] for row in evidence)
                        and all(d[square] >= .028 for d in distances)):
                    trial_states, trial_clear = states.copy(), clear.copy()
                    trial_states[i], trial_clear[i] = 0, True
                    move = classify_player(reference,plays,trial_states,trial_clear)
                    if (move is not None and move[0] == square
                            and all(d[move[1]] >= .028 for d in distances)
                            and all(exposed_position_mark(p.rectified,self.view.points[square]) for p in photos)):
                        states, clear = trial_states, trial_clear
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
        return decision,(photos[-1] if expected is not None else self.fresh_after(photos)),""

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
                try:
                    self.relock_board(vision.opening_positions(physical),monotonic()+3)
                except BoardShift:
                    baseline = self.confirm_checkpoint(self.settings.pending())
                    self.commit_observation(baseline,physical)
                    self.emit("ready",(physical,plays) if self.human_black else physical)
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
        pick, _ = self.board.heights
        inverse = np.linalg.inv(self.view.matrix)
        pixels = transform_points(inverse,[grid_point(p) for p in self.board.xy])
        result = {p:(pixel,self.board.xyz(p,pick),False) for p,pixel in zip(self.board.xy,pixels)}
        offsets = {}
        xy, _, _ = fit_board(self.board.anchors, self.board.size)
        axes = np.column_stack(((np.asarray(xy[8,0])-xy[0,0])/(8*STEP_X),
                                (np.asarray(xy[0,9])-xy[0,0])/(9*STEP_Y)))
        if not strict:
            for square in occupied:
                rim = piece_center(shot.rectified,self.view.points[square])
                if rim is None:
                    continue
                rectified_center = self.view.top_inverse @ np.array((rim.x,rim.y,1.))
                if nearest_square(rectified_center,.43) == square:
                    pixel = transform_points(inverse,[(rim.x,rim.y)])[0]
                    delta = axes @ (rectified_center-grid_point(square))
                    if np.linalg.norm(delta) <= MAX_OFFSET_MM:
                        offsets[square] = tuple(delta)
                        result[square] = pixel,(*tuple(np.asarray(self.board.xy[square])+delta),pick),True
            return result, offsets
        if not require:
            return result, offsets
        _, radius = board_rims(shot.rectified, {p:self.view.points[p] for p in occupied}, SQUARE_SIZE)
        problems = []
        for square in require:
            readings = []
            rim_centers = []
            for frame in (*samples, shot):
                rim = piece_center(frame.rectified,self.view.points[square],radius)
                if rim is None:
                    break
                center = self.view.top_inverse @ np.array((rim.x,rim.y,1.))
                if nearest_square(center,.36) != square:
                    break
                readings.append(axes @ (center-grid_point(square)))
                rim_centers.append((rim.x, rim.y))
            if len(readings) == len(samples)+1:
                median = np.median(readings,axis=0)
                if (np.linalg.norm(median) <= MAX_OFFSET_MM
                        and np.max(np.linalg.norm(readings-median,axis=1)) <= PICK_CENTER_SPREAD_MM):
                    offsets[square] = tuple(median)
                    pixel = transform_points(inverse,[np.median(rim_centers,axis=0)])[0]
                    result[square] = pixel,(*tuple(np.asarray(self.board.xy[square])+median),pick),True
                    continue
            problems.append(item(square))
        if problems:
            raise VisionUncertain("请将棋子摆正到锁定交点并移开遮挡：" + "、".join(problems))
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
        # Recover visual tracking after an obstruction without changing the registration.
        captures = []
        displaced = []
        while monotonic() < deadline and len(captures) < 3:
            packet = self.safe_frame(deadline)
            if packet is None:
                return None
            timestamp, raw = packet
            shell = locate_board(raw)
            if shell is None:
                return None
            if tuple(raw.shape[:2]) != tuple(self.board.shape):
                return None
            if not same_pose(shell,self.board.shell):
                captures.clear()
                if not grid_matches(raw,logical_corners(shell,self.board.size)):
                    return None
                if displaced and not same_pose(shell,displaced[0]):
                    displaced.clear()
                displaced.append(shell)
                if len(displaced) == 3:
                    self.board_store.mark_moved(self.board)
                    raise BoardShift(BOARD_MOVED)
                continue
            displaced.clear()
            captures.append((timestamp,raw))
        if len(captures) != 3:
            return None
        timestamp,raw = captures[-1]
        corners = self.grid_corners
        flat = rectify(raw,board_transform(corners))
        view = positioned_view(corners,flat,expected)
        tracker = SessionPoseTracker(raw,view,expected)
        if not all(tracker.verify(frame) for _,frame in captures):
            return None
        self.view,self.tracker = view,tracker
        self.colour_points = shell_points(corners)
        self.window.owner.board_reference = view
        return vision.Snapshot(timestamp,raw,flat)

    def wait_snapshot(self, expected, *, landing=None, timeout=12, missed=None, relock=False):
        audit("vision_review_started", status="RUNNING", target=item(landing) if landing else None)
        try:
            result = self._wait_snapshot(expected, landing=landing, timeout=timeout, missed=missed, relock=relock)
        except Exception as error:
            audit("vision_review_failed", status="FAILED", level="WARNING", error=str(error))
            raise
        audit("vision_result", status="VERIFIED", level="SUCCESS", pieces=flatten(expected))
        return result

    def _wait_snapshot(self, expected, *, landing=None, timeout=12, missed=None, relock=False):
        observed_after = monotonic()
        deadline = observed_after + timeout
        last = "等待清晰的新画面。"
        can_relock = relock
        last_landing = None
        mismatch = False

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
            if shot is None or shot.timestamp <= observed_after:
                continue
            try:
                if missed is None and landing is None:
                    matched,fresh,reason = self.read_colours(shot,expected=cells_from(expected))
                    if matched:
                        self.coordinates(fresh,expected)
                        return fresh
                    last = reason or last
                    continue
                samples = self.stable_photos(shot,logical=True)
                target = board_colours(expected)
                states,clear,_ = self.physical_evidence(samples,target)
                if not clear.all():
                    last = "有无棋子或颜色待核对：" + "、".join(
                        item((i%9,i//9)) for i in np.flatnonzero(~clear)[:8])
                    refresh_pose()
                    continue
                if missed is not None and np.array_equal(states,board_colours(missed[0])):
                    raise PickupMissed(samples[-1],missed[1])
                if not np.array_equal(states,target):
                    mismatch = True
                    last = "棋子位置待核对：" + "、".join(
                        item((i%9,i//9)) for i in np.flatnonzero(states!=target)[:8])
                    refresh_pose()
                    continue
                centers, offsets = self.coordinates(samples[-1],expected,require=(landing,) if landing is not None else (),
                                                    samples=samples[:-1])
                if landing is not None:
                    offset = tuple(map(float, offsets[landing]))
                    delta = math.hypot(*offset)
                    evidence = dict(square=item(landing), pixel=tuple(map(float, centers[landing][0])),
                                    target_xy=tuple(self.board.xy[landing]), offset_xy_mm=offset,
                                    error_mm=delta, limit_mm=LANDING_LIMIT_MM, passed=delta <= LANDING_LIMIT_MM,
                                    frames=len(samples))
                    if last_landing != evidence["passed"]:
                        audit("landing_measurement", **evidence, status="VERIFIED" if evidence["passed"] else "REJECTED",
                              level="SUCCESS" if evidence["passed"] else "WARNING")
                    last_landing = evidence["passed"]
                    if delta > LANDING_LIMIT_MM:
                        raise VisionUncertain(f"{item(landing)} 落子偏差 {delta:.1f} mm，目标不超过 {LANDING_LIMIT_MM:g} mm。")
                fresh = samples[-1]
                self.emit("coordinates",centers)
                return fresh
            except (PickupMissed, BoardShift):
                raise
            except VisionUncertain as error:
                last = str(error)
        if not mismatch and last_landing is None:
            raise ReviewObstructed(last)
        raise VisionUncertain(last)

    def command(self, arm, message, *, motion=False, on_motion=None):
        self.check_running()
        if motion:
            self.require_board()
        return send_arm_command(arm,message,self.camera_problem,self.cancelled,
                                lambda point:self.emit("nozzle",point),motion=motion,on_motion=on_motion)

    def pause_arm(self, arm):
        try:
            arm.send_line("pause")
        except OSError:
            pass

    def pickup_sample(self, baseline, observed, required):
        for attempt in range(2):
            photos = self.stable_photos(baseline,logical=True)
            shot = photos[-1]
            states, clear, _ = self.physical_evidence(photos,board_colours(observed))
            expected = board_colours(observed)
            indices = [square[1]*9+square[0] for square in required]
            if not all(clear[i] and states[i]==expected[i] for i in indices):
                raise VisionUncertain("取子格的棋子颜色或位置尚未确认。")
            try:
                centers, offsets = self.coordinates(shot,observed,require=required,samples=photos[:-1])
            except VisionUncertain:
                if attempt:
                    raise
            else:
                return shot,centers,offsets

    def wait_drop_clear(self, square, baseline):
        """Confirm the landing area against the verified pre-pick image."""
        settled_at = monotonic()
        deadline = settled_at + 6
        index = square[1]*9 + square[0]
        observations = []
        center = self.view.points[square]
        x, y = map(round,center)
        radius = round(.49*SQUARE_SIZE)
        region = np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
        expected = cv2.cvtColor(baseline.rectified[region],cv2.COLOR_BGR2GRAY)
        baseline_mark = exposed_position_mark(baseline.rectified,center)
        while monotonic() < deadline:
            packet = self.safe_frame(deadline)
            if packet is None:
                break
            stamp, raw = packet
            if stamp <= settled_at:
                continue
            if raw.shape[:2] != tuple(self.board.shape):
                break
            flat = rectify(raw,self.view.matrix)
            patch = cv2.cvtColor(flat[region],cv2.COLOR_BGR2GRAY)
            aligned = self.tracker.verify(raw)
            matching_pattern = (expected.std() >= 8 and patch.std() >= 8
                and cv2.matchTemplate(patch,expected,cv2.TM_CCOEFF_NORMED)[0,0] > .88)
            clear_pattern = expected.std() < 8 or matching_pattern
            evidence = self.reader.inspect(raw,self.colour_points)
            changed = self.view.differences(baseline.rectified,flat).get(square,1.)
            if not (aligned and evidence[2][index] and clear_pattern and changed < .035):
                observations.clear()
                continue
            rim = find_disc(flat,center,max_distance=.37,min_support=.62)
            # Printed corners can fool both the colour reader and the generic disc
            # detector. Require the same corners before pickup and in each new frame.
            same_mark = baseline_mark and matching_pattern and exposed_position_mark(flat,center)
            if rim is not None and not same_mark:
                observations.clear()
                continue
            observations = (observations+[(evidence,rim is None,same_mark)])[-3:]
            if len(observations) == 3:
                if all(mark for _,_,mark in observations):
                    return
                states, clear = board_evidence([row for row,_,_ in observations])
                if clear[index] and states[index] == 0 and all(no_rim for _,no_rim,_ in observations):
                    return
        raise ReviewObstructed(f"{item(square)} 落子区未能确认安全，请移开遮挡并核对目标格。")

    def require_board(self):
        problem = self.board_store.issue(self.board)
        if problem:
            raise VisionUncertain(problem)
        locked = self.board_store.load()
        if locked is None or locked.identity() != self.board.identity():
            raise VisionUncertain("锁定棋盘版本已变化，请重新核对点位。")
        guard=getattr(self,"check_point_revision",None)
        if guard is not None:
            guard()

    def execute(self, state, baseline, first_stage, *, displaced=None):
        self.require_board()
        a, b = [tuple(p) for p in state["move"]]
        before, middle, final = [unflatten(state[key]) for key in ("before", "middle", "final")]
        if displaced is not None:
            middle[displaced] = middle.pop(a)
            a = displaced
        pick_z, place_z = self.board.heights
        trims = (point_trims.Store(self.board_store.root).load(self.board)
                 if any(p in point_trims.POINTS.values() for p in (a,b)) else {"points":{}})
        if trims["points"]:
            def check_revision():
                rows=point_trims.Store(self.board_store.root).read()["points"]
                if any(rows.get(item(p))!=trims["points"].get(item(p)) for p in (a,b)):
                    raise VisionUncertain("本次取放点的微调已变化，请重新规划。")
            self.check_point_revision=check_revision
        nominal_target = self.board.xyz(b,place_z)
        target = point_trims.target(trims,self.board,b,nominal_target)
        capture = first_stage == "capture"
        state["audit_task_id"] = context.get()[0]
        audit("board_coordinates", source="VISION", start=item(a), destination=item(b),
              nominal_target=nominal_target, target=target, trim_xyz=tuple(t-n for t,n in zip(target,nominal_target)))
        state["landing_xyz"] = target
        state["landing_nominal_xyz"] = nominal_target
        state["landing_trim_xyz"] = tuple(t-n for t,n in zip(target,nominal_target))
        state["mapping"] = self.board.identity()
        if capture:
            tray_side,index,tray_point = state["slot"]
            tray_name = slot_name(tray_side,index)

        arm = manual.ManualRobot()
        transfer_pending = False

        def begin_transfer():
            nonlocal transfer_pending
            transfer_pending = True
            state["released_mover"] = False
            state["in_flight"] = True
            record("已保存本次取放坐标，准备执行取放和停靠", stage="pickup_requested")

        def record(event, **details):
            stage = details.get("stage")
            source = "VISION" if stage in ("empty_pick", "removed_from_board", "landing_verified") else "MOTION"
            audit("chess_stage", message=event, source=source,
                  status="VERIFIED" if source == "VISION" else None,
                  level="SUCCESS" if source == "VISION" else "INFO", **details)
            state["step"] = event
            state.setdefault("events",[]).append(dict(time_ns=time_ns(),event=event, **details))
            self.settings.record(state)

        def run_pair(origin, result, source, pick_label, place_label, landing=None):
            nonlocal transfer_pending,baseline
            label = item(source)
            attempts = state.setdefault("attempts",{}).setdefault(label,[])
            while True:
                self.check_running()
                self.require_board()
                fresh = self.snapshot(monotonic()+4)
                if fresh is None:
                    fresh = self.relock_board(origin,monotonic()+4)
                if fresh is None:
                    raise VisionUncertain("抓取前无法确认棋盘位置。")
                baseline,centers,offsets = self.pickup_sample(fresh,origin,(source,))
                self.emit("coordinates",centers)
                commanded = point_trims.target(trims,self.board,source,centers[source][1])
                drop_point = target if landing is not None else tray_point
                route = (transfer(commanded,drop_point) if landing is not None else
                         transfer(commanded,drop_point,clearance_z=place_z,elevated_target=tray_side=="fixed"))
                if landing is not None:
                    self.wait_drop_clear(landing,baseline)
                self.require_board()
                self.command(arm,"chess prepare " + json.dumps(route,separators=(",",":"),allow_nan=False))
                attempts.append(commanded)
                state.setdefault("pickup_xyz",{})[label] = commanded
                record(pick_label,square=label,piece=origin[source],pixel=tuple(map(float,centers[source][0])),
                       offset=offsets[source],
                       base_xyz=centers[source][1],trim_xyz=tuple(v-u for v,u in zip(commanded,centers[source][1])),
                       xyz=commanded,destination=item(landing) if landing else tray_name,
                       destination_xyz=drop_point,attempt=len(attempts))
                self.emit("step",(pick_label,origin))
                self.command(arm,"chess transfer",motion=True,on_motion=begin_transfer)
                transfer_pending = False
                state["in_flight"] = False
                record("控制器已完成取放及停靠，开始复检棋盘", stage="transfer_parked")
                self.emit("step",(place_label,None))
                self.emit("nozzle",None)
                self.emit("verify",None)
                try:
                    baseline = self.wait_snapshot(result,landing=landing,missed=(origin,source),relock=True)
                except PickupMissed as error:
                    if not state.get("instruction"):
                        self.verify_identities(error.shot,origin,required=source)
                    state["actual"] = flatten(origin)
                    record("停靠后确认棋子仍在原格，自动重试",stage="empty_pick",start=label,
                           destination=item(landing) if landing else tray_name,piece=origin[source])
                    self.emit("step",(f"{label} 棋子仍在原格，正在自动重试",origin))
                else:
                    break
            if not state.get("instruction"):
                baseline = self.verify_identities(baseline,result,required=landing)
            state["released_mover"] = landing is not None
            state["actual"] = flatten(result)
            manual_tray_check = landing is None and tray_side != "fixed"
            if manual_tray_check:
                self.recheck.clear()
                self.notice(f"请确认棋子已进入{tray_name}、吸嘴已空，再继续。",action="resume")
                self.wait_user()
            if landing is None:
                state["capture_verified"] = True
            audit("release_confirmation",source="USER" if manual_tray_check else "VISION",
                  square=item(landing) if landing else tray_name,physical_feedback=None,
                  evidence="operator_tray_and_empty_nozzle" if manual_tray_check else "board_after_parking",
                  confirmed_board=state["actual"])
            record("视觉确认被吃棋子已离开棋盘" if landing is None else "视觉确认搬运和落位通过",
                   stage="removed_from_board" if landing is None else "landing_verified")


        try:
            if arm.connect_robot() != 0:
                raise VisionUncertain("请在机械臂控制窗口开启下棋&抓取。")
            arm.client.settimeout(90)
            if capture:
                run_pair(before,middle,b,"取走被吃棋子",f"已停靠，正在复检{tray_name}搬运结果")
                if tray_side != "fixed":
                    self.settings.mark(tray_side,index,"occupied")
            pick_label = "吸取指定棋子" if state.get("instruction") else "吸取机器棋子"
            run_pair(middle,final,a,pick_label,"已停靠，正在复检落子",b)
            return baseline
        except Exception as error:
            audit("transfer_interrupted", status="PAUSED", trigger_module=__name__, reason=str(error),
                  in_flight=transfer_pending, last_verified_board=state.get("actual"))
            self.emit("nozzle",None)
            if transfer_pending:
                self.pause_arm(arm)
            raise
        finally:
            self.check_point_revision=None
            arm.close()

    def wait_user(self):
        audit("game_waiting_for_confirmation", status="PAUSED")
        self.window.owner._audit_active_task = context.get()[0]
        while not self.recheck.wait(.1):
            self.check_running()
        self.recheck.clear()
        audit("game_confirmation_received", status="RECOVERING")
        self.last_notice = None

    def recovery_view(self, state):
        expected = unflatten(state["before"])
        deadline = monotonic() + 22
        while monotonic() < deadline:
            shot = self.safe_frame(deadline)
            if shot is None:
                break
            _, raw = shot
            if tuple(raw.shape[:2]) != tuple(self.board.shape) or not same_pose(locate_board(raw),self.board.shell):
                continue
            corners = self.grid_corners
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
        photos = self.stable_photos(shot,logical=True)
        states, clear, evidence = self.physical_evidence(photos,None)
        layouts = [board_colours(layout) for layout in allowed]
        self.confirm_exposed_marks(photos,evidence,states,clear,np.any(np.asarray(layouts)==0,axis=0))
        if not clear.all():
            spots = np.flatnonzero(~clear)
            raise VisionUncertain("有无棋子或颜色待核对：" + "、".join(
                item((i%9,i//9)) for i in spots[:8]))
        options = [layout for layout,colours in zip(allowed,layouts) if np.array_equal(states,colours)]
        fresh = photos[-1]
        if len(options) != 1:
            reference = board_colours(final)
            names = ("空","红子","黑子")
            spots = np.flatnonzero(states != reference)
            info = "，".join(f"{item((i%9,i//9))} 应为{names[reference[i]]}，相机为{names[states[i]]}"
                             for i in spots[:8])
            raise LayoutMismatch("盘面与本步不符：" + info)
        matched = options[0]
        return matched,self.verify_identities(fresh,matched)

    def verify_identities(self, fresh, matched, *, required=None):
        try:
            typed, fresh = self.observations(fresh)
        except VisionUncertain:
            # The locked cells and three-frame colour/occupancy evidence matched.
            # An unreadable glyph alone cannot displace a historical identity.
            return fresh
        if ((required is not None and typed.get(required) != matched.get(required))
                or (typed != matched and Counter(typed.values()) == Counter(matched.values()))):
            raise VisionUncertain("已识别到棋种位置变化：" + diagnostic(typed,matched))
        return fresh

    def check_recovery_arm(self):
        arm = manual.ManualRobot()
        try:
            if arm.connect_robot() != 0:
                raise VisionUncertain("恢复前需要重新连接机械臂控制服务。")
            arm.client.settimeout(3)
            self.command(arm,"chess recovery_check")
        finally:
            arm.close()

    def identities(self, layout):
        if not getattr(self,"piece_ids",None):
            self.piece_ids = {item(p):uuid4().hex for p in layout}
        if set(self.piece_ids) != {item(p) for p in layout}:
            raise VisionUncertain("棋子身份记录与已确认格点不一致。")
        return self.piece_ids.copy()

    @staticmethod
    def moved_ids(identities, move):
        updated = identities.copy()
        updated[item(move[1])] = updated.pop(item(move[0]))
        return updated

    def checkpoint(self, physical, winner=""):
        self.settings.record(dict(confirmed=True,piece_ids=self.identities(vision.opening_positions(physical)),before=flatten(vision.opening_positions(physical)),
            history=position_data(self.game.history), tokens=list(self.game.moves),
            winner=winner,fen=self.game.fen,human_black=self.human_black,mapping=self.board.identity()))

    @tracked("棋盘定位", lambda self, state: dict(points=90, reason="对局中棋盘偏移"))
    def reregister_shifted_board(self, state):
        owner, previous = self.window.owner, self.board
        store = self.board_store
        camera = repr(getattr(owner,"_camera_key",None))
        if (camera != previous.camera or calibration_key(store.root) != previous.calibration
                or validation_key(store.root) != previous.validation
                or store.recent_fixture(previous.calibration) > previous.fixture):
            raise VisionUncertain("相机或校准设置已变化，请恢复原设置后继续。")
        self.recheck.clear()
        self.emit("relocating","正在重新定位并校验 90 个点位，请保持棋盘静止。")
        deadline = monotonic()+8
        shells = []
        while monotonic() < deadline:
            packet = self.safe_frame(deadline)
            if packet is None:
                break
            _, raw = packet
            shell = locate_board(raw)
            if (tuple(raw.shape[:2]) != tuple(previous.shape) or shell is None
                    or not grid_matches(raw,logical_corners(shell,previous.size))):
                shells.clear()
                continue
            if shells and not same_pose(shells[0],shell):
                shells.clear()
            shells.append(shell)
            if len(shells)==3:
                break
        if len(shells)!=3:
            raise VisionUncertain("棋盘位置尚未稳定，请移开遮挡后继续。")
        shell = np.median(shells,axis=0)
        returned = same_pose(shell,previous.shell)
        if returned:
            if not same_camera_scene(previous.scene,scene_features(raw,shell),previous.shape):
                raise VisionUncertain("无法确认相机位置保持固定，请恢复原机位后继续。")
            candidate = previous
        else:
            candidate = store.automatic_registration(previous,raw,shell,camera)
        arm = manual.ManualRobot()
        try:
            if arm.connect_robot()!=0:
                raise VisionUncertain("请连接机械臂并开启「下棋&抓取」后继续。")
            arm.client.settimeout(20)
            payload = json.dumps([candidate.xy[p] for p in candidate.xy],separators=(",",":"))
            self.command(arm,"chess validate "+payload)
        finally:
            arm.close()
        packet = self.safe_frame(monotonic()+3)
        if packet is None:
            raise VisionUncertain("点位校验后未取得新的相机画面，请继续复核。")
        _, raw = packet
        if (raw.shape[:2] != tuple(candidate.shape) or not same_pose(locate_board(raw),candidate.shell)
                or not grid_matches(raw,candidate.corners)):
            raise VisionUncertain("点位校验期间棋盘位置有变化，请待棋盘静止后继续。")
        self.check_running()
        if (calibration_key(store.root) != candidate.calibration or validation_key(store.root) != candidate.validation
                or store.recent_fixture(candidate.calibration) > candidate.fixture or owner.board_mapping is not previous
                or camera != repr(getattr(owner,"_camera_key",None))):
            raise VisionUncertain("点位校验期间设置已变化，请核对后继续。")
        expected = unflatten(state.get("actual",state["before"]))
        corners = candidate.corners
        view = positioned_view(corners,rectify(raw,board_transform(corners)),expected)
        tracker = SessionPoseTracker(raw,view,expected)
        store.save(candidate)
        if returned:
            store.invalid.unlink(missing_ok=True)
        owner.board_mapping = self.board = candidate
        owner.mapping_pose_ok = True
        owner.board_mapping_error = ""
        owner.board_draft = None
        self.grid_corners = corners
        self.view,self.tracker = view,tracker
        self.colour_points = shell_points(corners)
        owner.board_reference = view
        self.last_notice = None
        state["mapping"] = candidate.identity()
        self.settings.record(state)
        audit("board_registered", source="VISION", status="VERIFIED", points=len(candidate.xy))
        self.emit("verify",None)

    def confirm_checkpoint(self, state):
        expected = unflatten(state["before"])
        while True:
            self.check_running()
            try:
                if self.board_store.was_moved(self.board):
                    self.reregister_shifted_board(state)
                shot = self.wait_snapshot(expected,relock=True)
                self.recovery_position(shot,[expected],expected)
                typed, shot = self.observations(shot)
                if typed != expected:
                    raise VisionUncertain("棋种位置未核实：" + diagnostic(typed,expected))
                self.check_recovery_arm()
                return shot
            except BoardShift:
                continue
            except (ValueError,RuntimeError,OSError) as error:
                self.notice(str(error), action="retry")
                self.wait_user()

    def recover(self, state, baseline=None):
        from robot.operation_log import Task
        owner_task = context.get()[0]
        if owner_task and owner_task == state.get("audit_task_id"):
            return self._recover(state, baseline)
        task = Task("故障恢复", parent_task_id=state.get("audit_task_id") or owner_task,
                    move=state.get("move"))
        with task.activate():
            task.state("RECOVERING")
            try:
                result = self._recover(state, baseline)
            except Exception as error:
                task.state("FAILED", error=str(error))
                raise
            task.state("SUCCEEDED", result="盘面复核完成")
            return result

    def _recover(self, state, baseline=None):
        before, middle, final = [unflatten(state[key]) for key in ("before", "middle", "final")]
        _, b = [tuple(p) for p in state["move"]]
        self.recheck.clear()
        motion_stopped = state.get("in_flight",False) or state["step"].startswith(("吸取","取走","放下","放入"))
        if motion_stopped:
            guidance = ("请移开手并等机械臂停稳。若控制窗口显示已停止，先恢复动作；"
                        "若吸嘴起点未知，先建立安全位置。核对吸嘴和实物盘面后继续。")
        else:
            guidance = "请移开手和遮挡，摆正提示格的棋子后继续。"
        message = f"{state['step']}。{guidance}"
        self.emit("recovering", (message,unflatten(state.get("actual",state["before"]))))
        auto_review = not state.get("in_flight",motion_stopped)
        shifted = False
        while True:
            self.check_running()
            try:
                if self.board_store.was_moved(self.board):
                    shifted = True
                    self.reregister_shifted_board(state)
                    baseline = None
                self.require_board()
            except (RuntimeError, ValueError, OSError) as error:
                self.notice(str(error), action="retry")
                self.wait_user()
                continue
            operator_review = not auto_review
            if operator_review:
                self.notice(message, action="retry")
                self.wait_user()
            auto_review = False
            allowed = [before]
            if state["slot"] or not state.get("capture"):
                if middle != before and state["slot"]:
                    allowed.append(middle)
                allowed.append(final)
            try:
                deadline = monotonic() + 8
                last = "棋盘被挡住或没有新帧。"
                while monotonic() < deadline:
                    shot = self.snapshot(deadline)
                    if shot is None:
                        shot = self.relock_board(final,deadline)
                    if shot is None:
                        continue
                    try:
                        try:
                            observed, fresh = self.recovery_position(shot,allowed,final,baseline)
                        except LayoutMismatch:
                            # Only recover a displaced mover after a verified release, with
                            # an empty destination and unanimous piece recognition.
                            if (state.get("in_flight",True) or not state.get("released_mover")
                                    or state.get("drop_retries",0) >= 2):
                                raise
                            typed, fresh = self.observations(shot)
                            source = tuple(state["move"][0])
                            displaced = dropped_square(middle,typed,source,b)
                            if displaced is None:
                                raise
                            observed, fresh = self.recovery_position(fresh,[typed],final)
                            self.check_recovery_arm()
                            state["drop_retries"] = state.get("drop_retries",0)+1
                            state["actual"] = flatten(observed)
                            state.setdefault("events",[]).append(dict(event="确认掉落位置",square=item(displaced),
                                                                      time_ns=time_ns()))
                            self.settings.record(state)
                            return self.execute(state,fresh,"black",displaced=displaced)
                        centers,_ = self.coordinates(fresh,observed,strict=False)
                        self.emit("coordinates",centers)
                    except BoardShift:
                        raise
                    except VisionUncertain as error:
                        last = str(error)
                    else:
                        break
                else:
                    shot = None
                if shot is None:
                    raise VisionUncertain(last)
                state["actual"] = flatten(observed)
                self.settings.record(state)
                self.check_recovery_arm()
                if operator_review:
                    state["attempts"] = {}
                slot = state["slot"]
                if (observed == final and (slot or not state.get("capture"))) or (observed == middle and slot):
                    if slot and slot[0]!="fixed":
                        self.settings.mark(slot[0],slot[1],"occupied")
                    if observed == final:
                        verified = self.wait_snapshot(final, landing=b, relock=True)
                        verified = self.verify_identities(verified, final, required=b)
                        state.setdefault("events", []).append(dict(time_ns=time_ns(),
                            event="恢复后视觉确认搬运和落位通过", stage="landing_verified"))
                        self.settings.record(state)
                        return verified
                    if (motion_stopped or state.get("in_flight")
                            or (slot[0] != "fixed" and not state.get("capture_verified"))):
                        self.notice(f"请确认棋子已进入{slot_name(*slot[:2])}、吸嘴已空，再只续搬机器棋子。",action="resume")
                        self.wait_user()
                    state["capture_verified"] = True
                    state["actual"] = flatten(middle)
                    self.settings.record(state)
                    return self.execute(state, fresh, "black")
                if observed == before:
                    if state.get("capture_verified"):
                        raise VisionUncertain("已确认收纳的棋子重新出现在棋盘，请核对。")
                    if state.get("capture", bool(slot)) and slot is None:
                        slot = self.settings.reserve()
                        state["slot"] = slot
                        self.settings.record(state)
                    if motion_stopped or not shifted:
                        self.notice("请确认吸嘴为空且机械臂可用，再继续搬运。", action="resume")
                        self.wait_user()
                    return self.execute(state, fresh, "capture" if slot else "black")
            except BoardShift:
                auto_review = not state.get("in_flight",motion_stopped)
                continue
            except (RuntimeError, ValueError, OSError) as error:
                self.check_running()
                message = str(error)
                state.setdefault("events",[]).append(dict(event="恢复待复核",reason=message,time_ns=time_ns()))
                self.settings.record(state)

    def run(self):
        if self.board is None:
            raise VisionUncertain(BOARD_MAPPING_REQUIRED)
        self.require_board()
        try:
            state = None
            turn_intro = "对局开始。"
            if self.start_position is None:
                state=self.settings.pending()
            else:
                self.settings.abandon()
            if state is not None:
                if state.get("mapping") != self.board.identity():
                    raise VisionUncertain("原对局的点位与当前点位不同。请核对实物盘面。若要另开一局，请先结束原对局。")
                self.human_black=bool(state.get("human_black",False))
                self.machine_black=not self.human_black
                self.emit("sides",self.human_black)
                self.recovery_view(state)
                baseline = self.confirm_checkpoint(state) if state.get("confirmed") else self.recover(state)
                if not state.get("confirmed"):
                    self.settings.archive_move(state)
                self.piece_ids = state.get("piece_ids") if state.get("confirmed") else state.get("expected_ids")
                self.game.history = tuple(chess.Position(*p) for p in state["history"])
                self.game.moves = state["tokens"]
                self.game.fen = state.get("fen")
                self.checkpoint(physical_position(self.game.history[-1],self.human_black),state["winner"])
                if state["winner"]:
                    self.settings.abandon()
                    result = state["winner"] + "获胜"
                    self.emit("end", result)
                    self.emit("speech", "对局结束。" + result + "。")
                    return
                turn_intro = "对局继续。"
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
                        self.emit("speech", "对局结束。当前行棋方无合法走法。")
                        return
                    if turn_black != self.human_black:
                        self.commit_observation(baseline,initial)
                        self.emit("speech", turn_prompt(self.machine_black, turn_intro))
                        turn = self.game.prepare_machine(self.machine_black)
                        baseline = self.play_machine(turn, baseline)
                        if turn.winner:
                            return
                        turn_intro = "吃子。" if turn.captures else ""
                else:
                    baseline=self.opening()
            while True:
                self.check_running()
                position=self.game.history[-1]
                physical=physical_position(position,self.human_black)
                self.commit_observation(baseline,physical)
                self.checkpoint(physical)
                self.emit("ready",(physical,player_plays(position,self.human_black)) if self.human_black else physical)
                self.emit("speech", turn_prompt(self.human_black, turn_intro))
                move, observed = self.recognize_player(baseline)
                player_captured = manual.piece_at(physical, move[1]) != "."
                indices=tuple(chess.parse(manual.square_name((8-x,9-y) if self.human_black else (x,y))) for x,y in move)
                after=manual.legal_move(position,indices)
                player_position=physical_position(after,self.machine_black)
                self.piece_ids = self.moved_ids(self.identities(vision.opening_positions(physical)),move)
                self.commit_observation(observed,player_position)
                self.emit("red",(move,player_position))
                player_intro = "吃子。" if player_captured else ""
                if manual.can_play(after):
                    self.emit("speech", turn_prompt(self.machine_black, player_intro))
                turn=self.game.player_move(*move,self.human_black) if self.human_black else self.game.prepare(*move)
                if not turn.black_move:
                    self.settings.abandon()
                    result = turn.winner + "获胜"
                    self.emit("end", result)
                    self.emit("speech", player_intro + "对局结束。" + result + "。")
                    return
                baseline=self.play_machine(turn,observed)
                if turn.winner:
                    return
                turn_intro = "吃子。" if turn.captures else ""
        finally:
            if self.window.owner.board_reference is self.view:
                self.window.owner.board_reference = None
            self.game.close()

    @tracked("对弈搬运", lambda self, turn, baseline: dict(start=item(turn.black_move[0]), target=item(turn.black_move[1])))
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
                 "winner": turn.winner, "fen": self.game.fen, "human_black":self.human_black,
                 "mapping": self.board.identity()}
        state["actual"] = flatten(before)
        state["piece_ids"] = self.identities(before)
        state["expected_ids"] = self.moved_ids(state["piece_ids"],turn.black_move)
        self.settings.record(state)
        try:
            if turn.captures:
                state["slot"] = self.settings.reserve()
                self.settings.record(state)
            baseline = self.execute(state, baseline, "capture" if turn.captures else "black")
        except (RuntimeError, ValueError, OSError) as error:
            self.check_running()
            audit("chess_motion_error", status="FAILED", error=str(error))
            audit("chess_recovery", status="RECOVERING")
            state["failure_reason"] = str(error)
            state["step"] += "：" + str(error)
            self.settings.record(state)
            baseline = self.recover(state, baseline)
        self.settings.archive_move(state)
        self.game.commit(turn)
        audit("game_move_committed", status="COMMITTED", move=turn.black_move)
        self.piece_ids = state["expected_ids"]
        self.reader.commit_frame()
        self.checkpoint(actual,turn.winner)
        if turn.winner:
            self.commit_observation(baseline,actual)
            self.settings.abandon()
            self.emit("ready",(actual,()) if self.human_black else actual)
            result = turn.winner + "获胜"
            self.emit("end", result)
            self.emit("speech", ("吃子。" if turn.captures else "") + "对局结束。" + result + "。")
        return baseline


class InstructionSession(ConfirmedSession):
    """Execute a single user-selected transfer without starting a chess game."""

    def __init__(self, owner, cancelled, recheck, emit):
        self.configure_session(owner,cancelled,recheck,emit)
        self.settings.journal = self.settings.journal.with_name("xiangqi_instruction_recovery.json")

    def observe_board(self, *, retry_uncertain=False):
        deadline = monotonic() + 10
        last = None
        displaced = []
        while monotonic() < deadline:
            packet = self.safe_frame(deadline)
            if packet is None:
                break
            timestamp,raw = packet
            if raw.shape[:2] != tuple(self.board.shape):
                continue
            shell = locate_board(raw)
            cache = getattr(self.window.owner,"hover_pose_reference",None)
            identity = self.board.identity()
            if shell is not None and not same_pose(shell,self.board.shell):
                self.window.owner.hover_pose_reference = None
                if grid_matches(raw,logical_corners(shell,self.board.size)):
                    if displaced and not same_pose(shell,displaced[-1]):
                        displaced.clear()
                    displaced.append(shell)
                    if len(displaced)>=3:
                        self.board_store.mark_moved(self.board)
                        raise VisionUncertain(BOARD_MOVED)
                continue
            if shell is not None:
                displaced.clear()
            if shell is None and not (retry_uncertain and cache and cache[0]==identity
                    and cache[1] is self.window.feed and cache[2].verify(raw)):
                continue
            self.colour_points = shell_points(self.grid_corners)
            self.view = GridBoardView(self.grid_corners)
            self.tracker = SessionPoseTracker(raw,self.view,{})
            initial = vision.Snapshot(timestamp,raw,self.view.snapshot(raw))
            try:
                photos = self.stable_photos(initial)
                states,clear,_ = self.physical_evidence(photos,None)
                unknown=np.flatnonzero(~clear)
                if retry_uncertain:
                    idx=self.hover_square[1]*9+self.hover_square[0]
                    unknown=[] if clear[idx] else [idx]
                if len(unknown):
                    unclear = "、".join(item((i%9,i//9)) for i in unknown[:8])
                    raise VisionUncertain("请核对这些格的棋子或遮挡："+unclear)
                occupied = {(i%9,i//9): ("P" if state==1 else "p")
                            for i,state in enumerate(states) if state and clear[i]}
                fresh = self.fresh_after(photos)
            except VisionUncertain as error:
                self.check_running()
                if not retry_uncertain:
                    raise
                last = str(error)
                audit("hover_vision_retry",task_id=getattr(self,"hover_id",None),reason=last)
                continue
            self.view = positioned_view(self.grid_corners,fresh.rectified,occupied)
            self.tracker = SessionPoseTracker(fresh.raw,self.view,occupied)
            self.window.owner.board_reference = self.view
            if retry_uncertain and shell is not None:
                self.window.owner.hover_pose_reference = (identity,self.window.feed,self.tracker)
            return fresh,occupied
        raise VisionUncertain(last or "无法核对棋盘位置，请保持棋盘原位并让四角完整入镜。")

    @tracked("手动搬运", lambda self, source, target: dict(start=item(source), target=item(target)))
    def run(self, source, target):
        if self.board is None:
            raise VisionUncertain(BOARD_MAPPING_REQUIRED)
        if source not in self.board.xy or target not in self.board.xy or source == target:
            raise ValueError("请选择两个不同的棋格。")
        self.require_board()
        try:
            baseline,before = self.observe_board()
            if source not in before:
                raise VisionUncertain(f"{item(source)} 没有可移动的棋子。")
            if target in before:
                raise VisionUncertain(f"{item(target)} 已有棋子，请选择空格。")
            final = before.copy()
            final[target] = final.pop(source)
            self.settings.abandon()
            state = dict(instruction=True,move=(source,target),before=flatten(before),
                         middle=flatten(before),final=flatten(final))
            self.execute(state,baseline,"black")
            self.settings.clear()
        finally:
            if self.window.owner.board_reference is self.view:
                self.window.owner.board_reference = None

    def confirm_hover(self,title,message):
        from tkinter import messagebox
        owner=self.window.owner
        answer=Queue(maxsize=1)
        def ask(_):
            if self.cancelled.is_set() or owner.closed:
                answer.put(False)
                return
            try:
                accepted=messagebox.askyesno(title,message,default=messagebox.NO,parent=owner.root)
            except Exception:
                accepted=False
            answer.put(accepted)
        owner.events.put((ask,None))
        while True:
            self.check_running()
            try:
                accepted=answer.get(timeout=.1)
            except Empty:
                continue
            audit("operator_dialog",task_id=self.hover_id,title=title,accepted=accepted)
            return accepted

    def retest(self, square, xy, task_id=None):
        self.hover_square = square
        self.hover_id = task_id or uuid4().hex
        self.require_board()
        arm = manual.ManualRobot()
        try:
            if arm.connect_robot() != 0:
                raise VisionUncertain("请在机械臂控制窗口开启「下棋&抓取」。")
            owner=self.window.owner
            if not getattr(owner,"hover_group",None):
                owner.hover_group=uuid4().hex
            group=" group="+owner.hover_group
            try:
                self.command(arm,"chess hover_status"+group)
            except RuntimeError as error:
                if str(error)!="需要现场确认泵阀":
                    raise
                if not self.confirm_hover("悬停前现场确认",
                        "请现场确认泵已停、阀已复位、吸嘴为空、运动范围无人。开始本组悬停复测？"):
                    raise VisionUncertain("未确认泵阀状态。")
                self.command(arm,"chess hover_confirm"+group)
                owner.hover_completed=False
            try:
                baseline,occupied=self.observe_board(retry_uncertain=True)
                if square in occupied:
                    raise VisionUncertain(f"{item(square)} 目标格被占用或遮挡。")
            except VisionUncertain as error:
                self.check_running()
                if not getattr(owner,"hover_completed",False) or not ("遮挡" in str(error) or "稳定画面" in str(error)) :
                    raise
                if not self.confirm_hover("复测视野受阻",
                        "请确认仅上一轮悬停的机械臂遮挡视野，手已移开且抬升、退回观察位置的路径畅通。允许本次让位后重新识别？"):
                    raise VisionUncertain("视野受阻，已取消让位。")
                self.require_board()
                self.command(arm,"chess hover_clear id="+self.hover_id+group,motion=True)
                owner.hover_completed=False
                baseline,occupied=self.observe_board(retry_uncertain=True)
                if square in occupied:
                    raise VisionUncertain(f"请先移走 {item(square)} 的棋子，再悬停复测。")
            self.fresh_after([baseline])
            self.command(arm,"chess verify "+" ".join(map(str,xy))+" id="+self.hover_id+group,motion=True)
            owner.hover_completed=True
            audit("hover_motion_completed",task_id=self.hover_id,square=item(square),target=xy,
                  motion="controller_flow_ended",position="estimated",vision="pre_move_verified",physical_position="unverified")
        finally:
            arm.close()
            if self.window.owner.board_reference is self.view:
                self.window.owner.board_reference = None
