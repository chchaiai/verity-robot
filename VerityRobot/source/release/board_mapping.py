"""Register the physical board once and persist its robot and image positions."""
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import time_ns
from types import MappingProxyType
from uuid import uuid4

import cv2
import numpy as np

from robot.calibration_points import POINT_FILE, atomic_text
from robot.chess_transfer import Settings
from robot.snapshot_vision import (
    SQUARES, board_transform, grid_point, transform_points,
)

DEFAULT_DIMENSIONS = (200., 200., 175., 175.)
REFERENCE_SQUARES = ((0, 0), (8, 0), (0, 9))
BOARD_MAPPING_REQUIRED = "首次使用请在机械臂控制窗口完成并确认「象棋棋盘定位」。"
BOARD_MOVED = "棋盘或相机位置已变化。请结束对局并重新定位棋盘。"


def square_label(square):
    return f"{chr(65 + square[0])}{square[1]}"


def calibration_key(root):
    root = Path(root)
    try:
        data = (root / POINT_FILE).read_bytes()
    except FileNotFoundError as error:
        raise ValueError("请先完成机械臂九点校准，或应用一条九点校准历史。") from error
    session = root / "calibration_session.txt"
    stamp = session.read_bytes() if session.is_file() else b""
    return sha256(data + b"\0" + stamp).hexdigest()


def validation_key(root, heights=None):
    root = Path(root)
    from robot.pulse_limits import load_limits
    values = (load_limits(root), Settings(root).heights() if heights is None else heights)
    return sha256(json.dumps(values, allow_nan=False).encode()).hexdigest()


def dimensions(values):
    width, depth, grid_width, grid_depth = map(float, values)
    if not (100 <= grid_width < width <= 400 and 100 <= grid_depth < depth <= 400):
        raise ValueError("请输入实测的外框与最外侧棋线间距，单位为 mm。")
    return width, depth, grid_width, grid_depth


def fit_board(anchors, size):
    """Fit a rigid board to three measurements in the robot's XY plane."""
    refs = np.asarray(anchors, dtype=float)
    if refs.shape != (3, 2) or not np.isfinite(refs).all():
        raise ValueError("请填写 A0、I0、A9 三个交点的机械臂 X、Y。")
    _, _, width, depth = size
    local = np.array(((0, 0), (width, 0), (0, depth)))
    middle = local.mean(axis=0)
    center = refs.mean(axis=0)
    u, _, vh = np.linalg.svd((local - middle).T @ (refs - center))
    axes = u @ vh
    origin = center - middle @ axes
    errors = np.linalg.norm(origin + local @ axes - refs, axis=1)
    if max(errors) > 3.0:
        raise ValueError(f"三个实测点与棋盘尺寸最大相差 {max(errors):.1f} mm，请复核坐标、编号和尺寸。")
    xy = {square: tuple(origin + np.array((square[0] * width / 8, square[1] * depth / 9)) @ axes)
          for square in SQUARES}
    return xy, tuple(origin + np.array((width / 2, depth / 2)) @ axes), float(
        np.degrees(np.arctan2(axes[0, 1], axes[0, 0])))


def logical_corners(shell, size):
    """Normalize measured board proportions to the recognition grid."""
    width, depth, grid_width, grid_depth = size
    x, y = .5 - grid_width / (1.75 * width), .5 - grid_depth / (1.75 * depth)
    edge = 511
    virtual = np.array(((x, y), (1-x, y), (1-x, 1-y), (x, 1-y))) * edge
    return transform_points(np.linalg.inv(board_transform(shell)), virtual)


def same_pose(left, right, *, tolerance=2.2):
    if left is None or right is None:
        return False
    left, right = np.asarray(left), np.asarray(right)
    span = min(np.linalg.norm(left - np.roll(left, 1, axis=0), axis=1))
    return np.max(np.linalg.norm(left - right, axis=1)) <= max(tolerance, span * .009)


def scene_features(frame, shell):
    mask = np.full(frame.shape[:2], 255, dtype=np.uint8)
    middle = np.mean(shell,axis=0)
    expanded = np.rint(middle + 1.12*(np.asarray(shell)-middle)).astype(np.int32)
    cv2.fillConvexPoly(mask,expanded,0)
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    keys, descriptors = cv2.ORB_create(nfeatures=320).detectAndCompute(gray,mask)
    if descriptors is None:
        return ()
    return tuple((point.pt[0],point.pt[1],row.tobytes().hex()) for point,row in zip(keys,descriptors))


def same_camera_scene(reference, observed, shape):
    if min(len(reference),len(observed)) < 12:
        return False
    old = np.array([list(bytes.fromhex(row[2])) for row in reference],dtype=np.uint8)
    new = np.array([list(bytes.fromhex(row[2])) for row in observed],dtype=np.uint8)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(old,new,k=2)
    matches = [a for a,b in pairs if a.distance < .7*b.distance]
    if len(matches) < 12:
        return False
    before = np.float32([reference[m.queryIdx][:2] for m in matches])
    after = np.float32([observed[m.trainIdx][:2] for m in matches])
    # A single textured object cannot establish that the whole camera stayed fixed.
    still = before[np.linalg.norm(before-after,axis=1)<=2.]
    return (len(still)>=12 and len(still)/len(matches)>=.8
            and np.all(np.ptp(still,axis=0) >= np.asarray(shape[::-1])*.25))


@dataclass(frozen=True)
class Registration:
    camera: str
    shape: tuple
    shell: tuple
    size: tuple
    anchors: tuple
    calibration: str
    validation: str
    heights: tuple
    adjustments: tuple = ()
    camera_basis: tuple = ()
    scene: tuple = ()
    fixture: int = 0

    def __post_init__(self):
        if (len(self.shape) != 2 or any(type(n) is not int or n < 100 for n in self.shape)
                or not isinstance(self.camera, str) or self.camera == "None"
                or not self.camera or len(self.calibration) != 64 or len(self.validation) != 64):
            raise ValueError("棋盘定位记录缺少相机或校准信息。")
        if len(self.heights) != 2 or not all(type(z) in (int,float) and np.isfinite(z) for z in self.heights):
            raise ValueError("棋盘定位记录的取放高度无效。")
        shell = np.asarray(self.shell, dtype=np.float32)
        if (shell.shape != (4, 2) or not np.isfinite(shell).all() or np.any(shell < 1)
                or np.any(shell >= np.asarray(self.shape[::-1]) - 1)
                or not cv2.isContourConvex(shell) or cv2.contourArea(shell, oriented=True) < 1400):
            raise ValueError("棋盘外框无效，请让棋盘四边完整入镜。")
        size = dimensions(self.size)
        xy, center, angle = fit_board(self.anchors, size)
        offsets = {}
        column = (np.asarray(xy[8, 0]) - xy[0, 0]) / 8
        row = (np.asarray(xy[0, 9]) - xy[0, 0]) / 9
        inverse = np.linalg.inv(np.column_stack((column, row)))
        for x, y, dx, dy in self.adjustments:
            square = (x, y)
            offset = np.asarray((dx, dy), dtype=float)
            if (square not in xy or square in offsets or not np.isfinite(offset).all()
                    or np.any(np.abs(inverse @ offset) >= 1)):
                raise ValueError("单格补偿须小于棋盘横向和纵向各一个格距。")
            offsets[square] = (dx, dy)
        points = {p: tuple(a+b for a,b in zip(point, offsets.get(p, (0., 0.)))) for p,point in xy.items()}
        corners = logical_corners(shell, size)
        pixels = transform_points(np.linalg.inv(board_transform(corners)), list(map(grid_point, SQUARES)))
        projected = dict(zip(SQUARES,map(tuple,pixels.tolist())))
        reference = self.camera_basis
        if len(reference) == 0:
            corners_to_fit = ((0,0), (8,0), (8,9), (0,9))
            reference = cv2.getPerspectiveTransform(np.float32([projected[p] for p in corners_to_fit]),
                                                     np.float32([xy[p] for p in corners_to_fit])).tolist()
        matrix = np.asarray(reference, dtype=float)
        if matrix.shape != (3,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-8:
            raise ValueError("相机定位基准无效。")
        object.__setattr__(self, "xy", MappingProxyType(points))
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "angle", angle)
        object.__setattr__(self, "corners", tuple(map(tuple, corners.tolist())))
        object.__setattr__(self, "pixels", MappingProxyType(projected))
        object.__setattr__(self, "camera_basis", tuple(map(tuple,matrix.tolist())))

    def xyz(self, square, height):
        return (*self.xy[square], height)

    def locate_again(self, shell, size):
        """Reuse the camera's planar reference while its mount and board height stay fixed."""
        new_pixels = transform_points(np.linalg.inv(board_transform(logical_corners(shell,size))),
                                      [grid_point(p) for p in REFERENCE_SQUARES])
        return tuple(map(tuple,transform_points(np.asarray(self.camera_basis),new_pixels).tolist()))

    def adjust(self, square, x, y):
        offsets = {(c,r): (dx,dy) for c,r,dx,dy in self.adjustments}
        dx, dy = offsets.get(square, (0., 0.))
        old_x, old_y = self.xy[square]
        offsets[square] = (dx + (x - old_x), dy + (y - old_y))
        candidate = replace(self, adjustments=tuple((*p, *offset) for p,offset in sorted(offsets.items())
                                                    if offset != (0., 0.)))
        points = dict(self.xy)
        points[square] = (x, y)
        object.__setattr__(candidate, "xy", MappingProxyType(points))
        return candidate

    def document(self):
        return dict(camera=self.camera, shape=self.shape, shell=self.shell, size=self.size,
                    anchors=self.anchors, calibration=self.calibration, validation=self.validation,
                    heights=self.heights, adjustments=self.adjustments, camera_basis=self.camera_basis,
                    scene=self.scene, fixture=self.fixture,
                    points=[self.xy[p] for p in SQUARES])

    def compensation_basis(self):
        # Compensation is measured for a particular board pose and contact height.
        basis = (self.camera, self.shape, self.shell, self.size, self.anchors,
                 self.calibration, self.camera_basis, self.fixture, self.heights)
        return sha256(json.dumps(basis, allow_nan=False).encode()).hexdigest()

    def with_compensation(self, adjustments):
        candidate = replace(self, adjustments=adjustments)
        before = {(x,y):(dx,dy) for x,y,dx,dy in self.adjustments}
        after = {(x,y):(dx,dy) for x,y,dx,dy in adjustments}
        points = {p: self.xy[p] if before.get(p) == after.get(p) else candidate.xy[p] for p in SQUARES}
        object.__setattr__(candidate, "xy", MappingProxyType(points))
        return candidate

    def identity(self):
        return sha256(json.dumps(self.document(), sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class CompensationVersion:
    name: str
    stamp: int
    basis: str
    adjustments: tuple

    def label(self):
        seconds, nanos = divmod(self.stamp, 1_000_000_000)
        time = datetime.fromtimestamp(seconds)
        return f"{self.name} · {time:%Y-%m-%d %H:%M:%S}.{nanos // 1_000_000:03d}"

    def matches(self, board):
        return self.basis == board.compensation_basis() and self.adjustments == tuple(map(tuple,board.adjustments))

    def apply_to(self, board):
        if self.basis != board.compensation_basis():
            raise ValueError("此版本的棋盘位置、九点校准或取放高度与当前设置不同。")
        return board.with_compensation(self.adjustments)


class BoardMappingStore:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "xiangqi_board_mapping.json"
        self.invalid = self.root / "xiangqi_board_moved.txt"
        self.fixture = self.root / "xiangqi_fixture_confirmation.json"
        self.compensation_archive = self.root / "xiangqi_compensation_history"

    def compensation_versions(self):
        records = []
        for path in self.compensation_archive.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["version"] != 1 or not isinstance(data["name"], str):
                    continue
                record = CompensationVersion(data["name"], data["stamp"], data["basis"],
                                             tuple(tuple(row) for row in data["adjustments"]))
                if type(record.stamp) is not int or record.stamp <= 0 or not isinstance(record.basis, str):
                    continue
                record.label()
                if len(record.adjustments) > len(SQUARES) or any(
                        len(row) != 4 or not all(type(n) is int for n in row[:2])
                        or not all(type(n) in (int, float) and np.isfinite(n) for n in row[2:])
                        for row in record.adjustments):
                    continue
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                continue
            records.append(record)
        return sorted(records, key=lambda record:record.stamp, reverse=True)

    def archive_compensation(self, board, name):
        name = name.strip()
        if not name or len(name) > 40 or any(ord(c) < 32 for c in name):
            raise ValueError("请输入 1 至 40 个字符作为版本名称。")
        record = CompensationVersion(name, time_ns(), board.compensation_basis(), tuple(map(tuple,board.adjustments)))
        self.compensation_archive.mkdir(exist_ok=True)
        path = self.compensation_archive / f"{record.stamp:019d}-{uuid4().hex}.json"
        atomic_text(path, json.dumps(dict(version=1, name=record.name, stamp=record.stamp,
                                         basis=record.basis, adjustments=record.adjustments),
                                    ensure_ascii=False, allow_nan=False) + "\n")
        return record

    def confirm_fixture(self):
        document = dict(stamp=time_ns(),calibration=calibration_key(self.root))
        atomic_text(self.fixture,json.dumps(document))

    def recent_fixture(self, calibration):
        try:
            record = json.loads(self.fixture.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return 0
        stamp = record["stamp"]
        if 0 <= time_ns()-stamp < 300_000_000_000 and record["calibration"] == calibration:
            return stamp
        return 0

    def revalidation(self, board):
        if (board is None or self.was_moved(board)
                or calibration_key(self.root) != board.calibration
                or self.recent_fixture(board.calibration) > board.fixture):
            return None
        heights = Settings(self.root).heights()
        validation = validation_key(self.root,heights)
        if validation == board.validation and heights == tuple(board.heights):
            return None
        candidate = replace(board,validation=validation,heights=heights)
        object.__setattr__(candidate,"xy",board.xy)
        return candidate

    def automatic_registration(self, previous, frame, shell, camera):
        calibration = calibration_key(self.root)
        validation = validation_key(self.root)
        heights = Settings(self.root).heights()
        shape = frame.shape[:2]
        shell = tuple(map(tuple,np.asarray(shell).tolist()))
        fixture = self.recent_fixture(calibration)
        if fixture and (previous is None or fixture > previous.fixture):
            from robot.chess_board import locator_midpoints
            high, low = locator_midpoints()
            size = DEFAULT_DIMENSIONS
            x0 = (high[0]+low[0])/2 - size[2]/2
            y0 = (high[1]+low[1])/2 - size[3]/2
            anchors = ((x0,y0),(x0+size[2],y0),(x0,y0+size[3]))
            return Registration(camera,shape,shell,size,anchors,calibration,validation,heights,
                                scene=scene_features(frame,shell),fixture=fixture)
        if (previous is None or previous.camera != camera or tuple(previous.shape) != shape
                or previous.calibration != calibration):
            raise ValueError(BOARD_MAPPING_REQUIRED)
        if same_pose(previous.shell,shell):
            if self.was_moved(previous):
                raise ValueError(BOARD_MAPPING_REQUIRED)
            return replace(previous,validation=validation,heights=heights)
        if not same_camera_scene(previous.scene,scene_features(frame,shell),shape):
            raise ValueError("无法确认相机位置保持固定。请在机械臂控制窗口重新确认象棋棋盘定位。")
        anchors = previous.locate_again(shell,previous.size)
        return Registration(camera,shape,shell,previous.size,anchors,calibration,validation,heights,
                            camera_basis=previous.camera_basis,scene=previous.scene,fixture=previous.fixture)

    def load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None
        if data.pop("version") != 1:
            raise ValueError("棋盘定位记录版本无效。")
        points = data.pop("points")
        board = Registration(**data)
        actual = np.asarray([board.xy[p] for p in SQUARES])
        if np.shape(points) != (90, 2) or not np.allclose(points, actual, rtol=0, atol=.00001):
            raise ValueError("已保存的 90 个点位与定位记录不一致。")
        object.__setattr__(board, "xy", MappingProxyType(dict(zip(SQUARES,map(tuple,points)))))
        return board

    def issue(self, board):
        if board is None:
            return BOARD_MAPPING_REQUIRED
        if calibration_key(self.root) != board.calibration:
            return "生效的九点校准已变化，请重新定位并锁定棋盘。"
        if self.was_moved(board):
            return BOARD_MOVED
        if (validation_key(self.root) != board.validation
                or Settings(self.root).heights() != tuple(board.heights)):
            return "舵机限位或取放高度已变化，请复验锁定点位。"
        return ""

    def mark_moved(self, board):
        atomic_text(self.invalid, board.identity())

    def was_moved(self, board):
        try:
            return self.invalid.read_text(encoding="ascii") == board.identity()
        except FileNotFoundError:
            return False

    def save(self, board):
        atomic_text(self.path, json.dumps(dict(version=1, **board.document()), allow_nan=False) + "\n")
        self.invalid.unlink(missing_ok=True)
