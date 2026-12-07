"""Board landmarks and an independent classification for each of the 90 intersections."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import snapshot_vision as grid
else:
    import snapshot_vision as grid


POSE_NAME = "theone1006-board-pose.onnx"
LAYOUT_NAME = "theone1006-swin.onnx"
LAYOUT_CLASSES = ".xKABNRCPkabnrcp"
IMAGENET_MEAN = np.array((123.675, 116.28, 103.53), dtype=np.float32)
IMAGENET_STD = np.array((58.395, 57.12, 57.375), dtype=np.float32)
GRID_CORNERS = ((0, 0), (8, 0), (8, 9), (0, 9))
GRID_POINTS = np.float32([grid.grid_point(square) for square in GRID_CORNERS])
SHELL_POINTS = np.float32(((0, 0), (511, 0), (511, 511), (0, 511)))


def model_input(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None])


def board_light(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return float(min(np.median(gray[43:249, 40:-40]), np.median(gray[263:470, 40:-40])))


def improve_exposure(image, levels=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    level = np.median(gray) if levels is None else levels
    gamma = float(np.clip(np.log(.53) / np.log(np.clip(level / 255, .018, .92)), .43, 1.0))
    table = np.uint8(np.round(np.power(np.arange(256, dtype=np.float32) / 255, gamma) * 255))
    return cv2.LUT(image, table)


@dataclass(frozen=True)
class LayoutPrediction:
    labels: np.ndarray
    probability: np.ndarray
    margin: np.ndarray

    def value(self, square):
        x, y = square
        return self.labels[y, x], float(self.probability[y, x]), float(self.margin[y, x])


class BoardModels:
    """CPU-only helpers for the opening. The loaded chess detector is used separately."""

    def __init__(self, directory, *, pose_file=None, layout_file=None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        directory = Path(directory)
        pose_path = Path(pose_file) if pose_file else directory / POSE_NAME
        layout_path = Path(layout_file) if layout_file else directory / LAYOUT_NAME
        self.pose = ort.InferenceSession(str(pose_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.layout = ort.InferenceSession(str(layout_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.pose_input, = self.pose.get_inputs()
        self.layout_input, = self.layout.get_inputs()
        if tuple(self.pose_input.shape[1:]) != (3, 256, 256) or len(self.pose.get_outputs()) != 2:
            raise ValueError("棋盘定位模型接口无效。")
        if len(self.layout_input.shape) != 4 or self.layout_input.shape[1] != 3 or len(self.layout.get_outputs()) != 1:
            raise ValueError("棋盘布局模型接口无效。")

    def locate(self, frame, region=None):
        """Recover the four outer intersections, then project the board shell."""
        h, w = frame.shape[:2]
        left, top, right, bottom = (0, 0, w, h) if region is None else region
        width, height = right - left, bottom - top
        size = 1.25 * max(width, height)
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        multiplier = 256.0 / size
        affine = np.float32(((multiplier, 0, 128 - center_x * multiplier),
                             (0, multiplier, 128 - center_y * multiplier)))
        scaled = cv2.warpAffine(frame, affine, (256, 256))
        sx, sy = self.pose.run(None, {self.pose_input.name: model_input(scaled)})
        if sx.shape != (1, 4, 512) or sy.shape != sx.shape:
            raise ValueError("棋盘定位模型输出无效。")
        x, y = sx[0], sy[0]
        score = x.max(axis=1) * y.max(axis=1)
        positions = np.float32(np.column_stack((x.argmax(axis=1), y.argmax(axis=1)))) * .5
        points = cv2.transform(positions[None], cv2.invertAffineTransform(affine))[0][[3, 2, 0, 1]]
        return points, np.asarray(score)[[3, 2, 0, 1]]

    @staticmethod
    def corners(points):
        frame_from_grid = cv2.getPerspectiveTransform(GRID_POINTS, np.asarray(points, dtype=np.float32))
        return grid.transform_points(frame_from_grid, SHELL_POINTS)

    def classify(self, board):
        layout_points = np.float32(((17.5, 17.5), (262.5, 17.5), (262.5, 297.5), (17.5, 297.5)))
        matrix = cv2.getPerspectiveTransform(GRID_POINTS, layout_points)
        resized = cv2.warpPerspective(board, matrix, (280, 315))
        confidence, = self.layout.run(None, {self.layout_input.name: model_input(resized)})
        if confidence.shape != (1, 90, 16) or not np.isfinite(confidence).all():
            raise ValueError("棋盘布局模型输出无效。")
        probabilities = confidence.reshape(10, 9, 16)
        indexes = np.argmax(probabilities, axis=2)
        confidence_sorted = np.sort(probabilities, axis=2)
        return LayoutPrediction(np.array(list(LAYOUT_CLASSES))[indexes],
                                confidence_sorted[:, :, -1],
                                confidence_sorted[:, :, -1] - confidence_sorted[:, :, -2])


MIN_BOARD_LIGHT = 25.0
MIN_YOLO_AGREEMENT = 18


def central_light(image):
    height, width = image.shape[:2]
    sample = image[height//4:height*3//4:3, width//4:width*3//4:3]
    return float(np.median(cv2.cvtColor(np.ascontiguousarray(sample), cv2.COLOR_BGR2GRAY)))


def clipped_face(warped, expected):
    """Reject a dark cut across a piece even when its partial glyph is recognized."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    radius = round(.27 * grid.SQUARE_SIZE)
    axis = np.arange(-radius, radius + 1)
    disk = axis[:, None]**2 + axis[None, :]**2 <= radius**2
    for square in expected:
        x, y = (round(value) for value in grid.grid_point(square))
        face = gray[y-radius:y+radius+1, x-radius:x+radius+1][disk]
        if (face < 10).mean() > .24:
            return True
    return False


def landmark_candidates(models, frame):
    """Keep the measured board bounds and the red-side orientation of the installation."""
    pixels, scores = models.locate(frame)
    if not np.isfinite(pixels).all() or not np.isfinite(scores).all() or scores.min() < .12:
        return []
    corners = models.corners(pixels)
    if not grid.board_footprint_visible(grid.order_corners(corners), frame.shape):
        return []
    # The rig has been used with red toward the top, and with the camera turned left.
    axis = corners[2:].mean(axis=0) - corners[:2].mean(axis=0)
    if axis[np.abs(axis).argmax()] <= 0:
        return []
    return [corners]


@dataclass
class OpeningMatch:
    confirmed: int
    extras: int
    centers: dict
    rescued: tuple


def red_ink(chroma, center, minimum=137, contrast=5):
    """Detect red pigment in the centre of a white disc using Lab chroma."""
    x, y = (round(float(value)) for value in center)
    radius = 13
    patch = chroma[y-radius:y+radius+1, x-radius:x+radius+1]
    axis = np.arange(-radius, radius+1)
    disk = axis[:, None]**2 + axis[None, :]**2 <= radius**2
    if patch.shape != disk.shape:
        return False
    values = patch[disk]
    upper = np.percentile(values, 93)
    return upper >= minimum and upper - np.median(values) >= contrast


def _wrong_color(chroma, center, sees_red):
    return red_ink(chroma, center, 144, 9) or (sees_red and red_ink(chroma, center))


def confirm_layout(models, warped, transform, expected, boxes, retry_centers):
    """Confirm occupied intersections from YOLO, layout classification and the photographed discs."""
    best = {}
    if len(boxes):
        coordinates = grid.transform_points(transform, [(x, y) for x, y, _, _ in boxes])
        for center, (_, _, piece, confidence) in zip(coordinates, boxes):
            square = grid.nearest_square(center, .46)
            previous = best.get(square)
            if square is not None and (previous is None or confidence > previous[1]):
                best[square] = piece, confidence, center

    agrees = {square: center for square, (piece, score, center) in best.items()
              if score >= .28 and piece == expected.get(square)}
    chroma = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)[:, :, 1]
    extra_boxes = {
        square for square, (_, score, center) in best.items()
        if square not in expected and score >= .62
        and grid.find_disc(warped, center, max_distance=.25) is not None
    }
    predictions = [models.classify(warped)]
    result = _confirm_predictions(predictions, warped, chroma, expected, best, agrees, extra_boxes)
    if result.confirmed == len(expected) and not result.extras:
        return result

    light = board_light(warped)
    extra_view = improve_exposure(warped, light) if light < 100 else warped
    reversed_board = cv2.rotate(extra_view, cv2.ROTATE_180)
    prediction = models.classify(reversed_board)
    predictions.append(LayoutPrediction(
        prediction.labels[::-1, ::-1], prediction.probability[::-1, ::-1], prediction.margin[::-1, ::-1]
    ))
    result = _confirm_predictions(predictions, warped, chroma, expected, best, agrees, extra_boxes)
    if 20 <= result.confirmed < len(expected) and not result.extras:
        rescanned = retry_centers()
        if rescanned:
            result = _confirm_predictions(predictions, warped, chroma, expected, best,
                                          {**agrees, **rescanned}, extra_boxes)
    return result


def _confirm_predictions(predictions, warped, chroma, expected, best, agrees, extra_boxes):
    centers = {}
    rescued = []
    extras = set(extra_boxes)
    for square in grid.SQUARES:
        values = [prediction.value(square) for prediction in predictions]
        want = expected.get(square)
        if want is None:
            empty = any(piece == "." and confidence >= .55 for piece, confidence, _ in values)
            if not empty:
                extras.add(square)
            continue

        hit = best.get(square)
        point = grid.grid_point(square)
        center = agrees.get(square, hit[2] if hit is not None else point)
        sees_red = any(piece.isupper() and confidence >= .27 for piece, confidence, _ in values)
        if want.islower() and _wrong_color(chroma, center, sees_red):
            continue
        support = [confidence for piece, confidence, margin in values
                   if piece == want and confidence >= .36 and margin >= .12]
        opposition = [confidence for piece, confidence, margin in values
                      if piece != want and confidence >= .56 and margin >= .22]
        if opposition and (not support or max(opposition) > max(support) + .12):
            continue
        if square in agrees:
            centers[square] = agrees[square]
            continue
        if len(agrees) < MIN_YOLO_AGREEMENT or not support:
            continue
        if hit is not None and hit[0] != want and hit[1] >= .65:
            if max(support) < .63 and len(support) < 2:
                continue
        disc = grid.find_disc(warped, point, max_distance=.40, min_support=.36)
        if disc is not None and (want.isupper() or not _wrong_color(chroma, (disc.x, disc.y), sees_red)):
            centers[square] = (disc.x, disc.y)
            rescued.append(square)
        elif hit is not None and hit[0] == want and max(support) >= .52:
            centers[square] = center
            rescued.append(square)
    return OpeningMatch(len(centers), len(extras), centers, tuple(rescued))
