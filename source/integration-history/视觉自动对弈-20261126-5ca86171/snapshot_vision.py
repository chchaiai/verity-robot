"""Rectified snapshots and per-square measurements for Xiangqi."""

from dataclasses import dataclass

import cv2
import numpy as np


WARP_SIZE = 512
SHELL_WIDTH_MM = 200.0
SHELL_LENGTH_MM = 200.0
GRID_WIDTH_MM = 175.0
GRID_LENGTH_MM = 175.0
PX_PER_MM = (WARP_SIZE - 1) / SHELL_WIDTH_MM
GRID_MARGIN = (SHELL_WIDTH_MM - GRID_WIDTH_MM) * PX_PER_MM / 2
STEP_X = GRID_WIDTH_MM * PX_PER_MM / 8
STEP_Y = GRID_LENGTH_MM * PX_PER_MM / 9
SQUARE_SIZE = min(STEP_X, STEP_Y)
SQUARES = tuple((x, y) for y in range(10) for x in range(9))
MAX_OFFSET_MM = 4.5
LABEL_TO_PIECE = dict(zip(range(2, 16), "rnbakcpRNBAKCP"))
PIECE_TO_LABEL = {piece: number for number, piece in LABEL_TO_PIECE.items()}
ANGLES = np.arange(80, dtype=np.float32) * (np.pi / 40)
CIRCLE_X, CIRCLE_Y = np.cos(ANGLES), np.sin(ANGLES)


class VisionUncertain(RuntimeError):
    pass


def grid_point(square):
    column, row = square
    return (GRID_MARGIN + STEP_X * column, GRID_MARGIN + STEP_Y * row)


def nearest_square(center, tolerance=0.46):
    x = (center[0] - GRID_MARGIN) / STEP_X
    y = (center[1] - GRID_MARGIN) / STEP_Y
    square = round(x), round(y)
    if square in SQUARES and max(abs(x - square[0]), abs(y - square[1])) <= tolerance:
        return square
    return None


def transform_points(matrix, points):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def board_transform(corners):
    far = WARP_SIZE - 1
    return cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32),
                                       np.float32(((0, 0), (far, 0), (far, far), (0, far))))


def rectify(frame, matrix):
    return cv2.warpPerspective(frame, matrix, (WARP_SIZE, WARP_SIZE))


@dataclass(frozen=True)
class Disc:
    x: float
    y: float
    radius: float
    support: float


def find_disc(image, expected, max_distance=0.38, min_support=0.40):
    """Fit a local disc rim, with support around several sides of the piece."""
    x, y = expected
    reach = round(SQUARE_SIZE * (0.55 + max_distance))
    x0, x1 = max(0, int(x) - reach), min(image.shape[1], int(x) + reach + 1)
    y0, y1 = max(0, int(y) - reach), min(image.shape[0], int(y) + reach + 1)
    if x1 - x0 < 34 or y1 - y0 < 34:
        return None
    patch = image[y0:y1, x0:x1]
    gray = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.15, minDist=11, param1=68, param2=15,
        minRadius=round(0.30 * SQUARE_SIZE), maxRadius=round(0.61 * SQUARE_SIZE),
    )
    if circles is None:
        return None
    scored = []
    for cx, cy, radius in circles[0]:
        distance = np.hypot(cx + x0 - x, cy + y0 - y) / SQUARE_SIZE
        if distance > max_distance:
            continue
        ring = radius + np.arange(-2, 3, dtype=np.float32)[:, None]
        xs = (cx + ring * CIRCLE_X).astype(np.float32)
        ys = (cy + ring * CIRCLE_Y).astype(np.float32)
        radial = np.abs(cv2.remap(gx, xs, ys, cv2.INTER_LINEAR) * CIRCLE_X
                        + cv2.remap(gy, xs, ys, cv2.INTER_LINEAR) * CIRCLE_Y)
        peaks = radial.max(axis=0)
        strong = peaks >= 8.0
        quadrants = strong.reshape(4, -1).mean(axis=1)
        support = float(strong.mean())
        if support < min_support or np.count_nonzero(quadrants >= 0.25) < 3:
            continue
        best_r = radial.argmax(axis=0)
        points = np.float32(np.column_stack((xs[best_r, np.arange(len(ANGLES))],
                                             ys[best_r, np.arange(len(ANGLES))])))[strong]
        (ex, ey), (width, height), _ = cv2.fitEllipse(points)
        if (min(width, height) > 0 and 0.72 < width / height < 1.39
                and np.hypot(ex - cx, ey - cy) < 3):
            cx, cy, radius = ex, ey, (width + height) / 4
        score = support + float(np.median(peaks)) / 210 - 0.62 * distance
        scored.append((score, Disc(float(cx + x0), float(cy + y0), float(radius), support)))
    return max(scored, key=lambda pair: pair[0])[1] if scored else None


class BoardView:
    """Hold the board pose fixed and account for the apparent shift of raised pieces."""

    def __init__(self, corners, opening, occupied, center_hints=None):
        self.corners = np.asarray(corners, dtype=np.float32)
        self.matrix = board_transform(self.corners)
        self.top = np.eye(2, 3, dtype=np.float32)
        self.top_inverse = self.top.copy()
        self.fit_count = 0
        pairs = []
        for square in occupied:
            point = grid_point(square)
            disc = find_disc(opening, point, max_distance=0.41)
            if disc:
                pairs.append((point, (disc.x, disc.y)))
        candidates = [pairs]
        if center_hints:
            candidates.append([(grid_point(square), center) for square, center in center_hints.items()])
        for points in candidates:
            if len(points) < 12:
                continue
            nominal, observed = np.asarray(points, dtype=np.float32).transpose(1, 0, 2)
            fit, inliers = cv2.estimateAffinePartial2D(
                np.ascontiguousarray(nominal), np.ascontiguousarray(observed),
                method=cv2.RANSAC, ransacReprojThreshold=5.2,
            )
            if fit is None:
                continue
            keep = nominal[inliers.ravel() != 0]
            scale = np.linalg.norm(fit[:, 0])
            span = np.ptp(keep, axis=0) if len(keep) else np.zeros(2)
            fitted = cv2.transform(np.ascontiguousarray(nominal[None]), fit)[0]
            drift = np.max(np.linalg.norm(fitted - nominal, axis=1))
            if (len(keep) < 11 or min(span) <= WARP_SIZE * 0.51
                    or not 0.93 <= scale <= 1.12 or abs(fit[1, 0]) >= 0.059
                    or drift >= 0.42 * SQUARE_SIZE):
                continue
            self.top = fit
            self.top_inverse = cv2.invertAffineTransform(fit)
            self.fit_count = len(keep)
            break
        if not self.fit_count:
            raise VisionUncertain("棋子中心校准未通过。请将开局棋子摆到交点，调整反光后重新识别。")
        self.points = {square: self.top @ np.asarray((*grid_point(square), 1)) for square in SQUARES}
        self.masks = {}
        axis = np.arange(-round(SQUARE_SIZE * 0.42), round(SQUARE_SIZE * 0.42) + 1)
        ys, xs = np.meshgrid(axis, axis, indexing="ij")
        keep = np.hypot(xs, ys) <= SQUARE_SIZE * 0.41
        for square, (x, y) in self.points.items():
            yy = np.clip(round(y) + ys[keep], 0, WARP_SIZE - 1)
            xx = np.clip(round(x) + xs[keep], 0, WARP_SIZE - 1)
            self.masks[square] = yy, xx

    def moved(self, corners, image_shape):
        return np.max(np.linalg.norm(corners - self.corners, axis=1)) > max(3.5, min(image_shape[:2]) * 0.009)

    def snapshot(self, raw):
        return rectify(raw, self.matrix)

    def find(self, image, square, min_support=0.40):
        return find_disc(image, self.points[square], max_distance=0.30, min_support=min_support)

    def piece_offset(self, image, square):
        disc = self.find(image, square, min_support=0.44)
        if disc is None:
            raise VisionUncertain("局部画面无法确认取棋中心。请检查遮挡、反光和棋子位置。")
        real = self.top_inverse @ np.asarray((disc.x, disc.y, 1))
        offset = (real - grid_point(square)) / PX_PER_MM
        if np.linalg.norm(offset) > MAX_OFFSET_MM:
            raise VisionUncertain("棋子中心偏离棋盘交点过多。请核对并将棋子放正。")
        return tuple(float(v) for v in offset)

    def differences(self, before, after):
        a = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2LAB), (5, 5), 0)
        b = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2LAB), (5, 5), 0)
        diff = b.astype(np.int16) - a.astype(np.int16)
        bias = np.median(diff[::8, ::8, :].reshape(-1, 3), axis=0)
        absolute = np.abs(diff - np.clip(bias, -18, 18))
        intensity = absolute[:, :, 0] + 0.72 * (absolute[:, :, 1] + absolute[:, :, 2])
        return {
            square: float(np.mean(intensity[ys, xs].clip(0, 88)) / 255)
            for square, (ys, xs) in self.masks.items()
        }


def changed_pair(scores, plausible):
    """Accept one legal pair when both signals exceed background and are unambiguous."""
    base = float(np.median(list(scores.values())))
    if base > 0.052:
        return None
    first_threshold = max(0.037, base + 0.025)
    second_threshold = max(0.024, base + 0.018)
    ranked = sorted(plausible,
                    key=lambda move: min(scores[move[0]], scores[move[1]]) * 1.5 + max(scores[move[0]], scores[move[1]]),
                    reverse=True)
    for source, target in ranked[:1]:
        lower, upper = sorted((scores[source], scores[target]))
        if upper < first_threshold or lower < second_threshold:
            return None
        extra = max(scores[square] for square in scores if square not in (source, target))
        if extra > max(second_threshold, lower * 0.71):
            return None
        return source, target
    return None


def signature(image, disc):
    """Represent the character inside the rim using a brightness-normalized patch."""
    width = 44
    side = 1.18 * disc.radius
    swatch = cv2.getRectSubPix(image, (max(10, round(side)), max(10, round(side))), (disc.x, disc.y))
    gray = cv2.cvtColor(cv2.resize(swatch, (width, width)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 3.0)


def same_disc(before, source, after, target):
    identity = signature(before, source)
    observed = signature(after, target)
    best = -1.0
    for rotation in (0, -12, 12, -24, 24, -36, 36, -50, 50, -70, 70, -90, 90, 180):
        matrix = cv2.getRotationMatrix2D((21.5, 21.5), rotation, 1)
        rotated = cv2.warpAffine(identity, matrix, (44, 44), borderMode=cv2.BORDER_REFLECT)
        scores = cv2.matchTemplate(observed, rotated[5:-5, 5:-5], cv2.TM_CCOEFF_NORMED)
        best = max(best, float(scores.max()))
    return best


def appearance_change(view, before, after, move, source_disc):
    scores = view.differences(before, after)
    if changed_pair(scores, (move,)) != move:
        return False
    source, target = move
    if view.find(after, source, min_support=0.47) is not None:
        return False
    landing = view.find(after, target)
    if landing is None:
        return False
    xy = view.top_inverse @ np.asarray((landing.x, landing.y, 1))
    if np.linalg.norm(xy - grid_point(target)) / PX_PER_MM > MAX_OFFSET_MM:
        return False
    return same_disc(before, source_disc, after, landing) >= 0.43

def order_corners(outline):
    corners = np.asarray(outline, dtype=np.float32).reshape(4, 2)
    midpoint = corners.mean(axis=0)
    order = np.argsort(np.arctan2(corners[:, 1] - midpoint[1], corners[:, 0] - midpoint[0]))
    corners = corners[order]
    return np.roll(corners, -int((corners[:, 0] + corners[:, 1]).argmin()), axis=0)


def frame_score(gray_rect):
    size = gray_rect.shape[0]
    interior = gray_rect[round(size * .11):round(size * .90), round(size * .11):round(size * .90)]
    brightness = float(np.percentile(interior, 60))
    if brightness < 48:
        return 0.0
    dark = max(25, brightness - 43)
    mid = size // 2
    line = gray_rect[mid - 5:mid + 6, round(size * 0.10):round(size * 0.90)]
    seam = float(np.max(np.mean(line < dark, axis=1)))
    if seam < 0.64:
        return 0.0
    strips = np.concatenate((gray_rect[1:10, 15:-15], gray_rect[-10:-1, 15:-15],
                             gray_rect[15:-15, 1:10].T, gray_rect[15:-15, -10:-1].T))
    border = float(np.median(np.max(np.mean((strips < dark).reshape(4, 9, -1), axis=2), axis=1)))
    if border < 0.36:
        return 0.0
    horizontal = []
    vertical = []
    for row in (1, 4, 5, 8):
        y = round(grid_point((4, row))[1] * (size - 1) / (WARP_SIZE - 1))
        local = gray_rect[y - 6:y + 7, 18:-18]
        surround = np.median(gray_rect[y - 11:y + 12, 18:-18])
        horizontal.append(np.max(np.mean(local < surround - 16, axis=1)))
    for column in (1, 3, 5, 7):
        x = round(grid_point((column, 4))[0] * (size - 1) / (WARP_SIZE - 1))
        local = gray_rect[22:-22, x - 5:x + 6]
        surround = np.median(gray_rect[22:-22, x - 9:x + 10])
        vertical.append(np.max(np.mean(local < surround - 16, axis=0)))
    grid = min(float(np.median(horizontal)), float(np.median(vertical)))
    if grid < 0.24:
        return 0.0
    return 0.45 * seam + 0.25 * border + 0.3 * grid


def locate_board(frame):
    """Find the outer shell using its dark bezel, folding seam and grid lines."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    filters = [cv2.Canny(smooth, 26, 86), cv2.inRange(smooth, 0, int(np.clip(np.percentile(gray, 42) - 18, 43, 117)))]
    candidates = []
    visited = []
    for mask in filters:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:38]:
            area = cv2.contourArea(contour) / (width * height)
            if not 0.085 < area < 0.88:
                continue
            perimeter = cv2.arcLength(contour, True)
            for epsilon in (0.010, 0.017, 0.026):
                outline = cv2.approxPolyDP(contour, perimeter * epsilon, True)
                if len(outline) != 4 or not cv2.isContourConvex(outline):
                    continue
                corners = order_corners(outline)
                if np.any(corners < 1) or np.any(corners > (width - 2, height - 2)):
                    continue
                if any(np.max(np.linalg.norm(corners - seen, axis=1)) < 2 for seen in visited):
                    continue
                visited.append(corners)
                distances = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
                if min(distances) < 90 or max(distances) > 2.65 * min(distances):
                    continue
                rect = cv2.resize(rectify(gray, board_transform(corners)), (192, 192))
                score = frame_score(rect)
                if score > 0:
                    candidates.append((score + .12 * area, corners))
    return max(candidates, key=lambda row: row[0])[1] if candidates else None

class PoseTracker:
    """Measure movement of the fixed board from features away from piece centres."""

    def __init__(self, frame, view, opening_squares):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        side = WARP_SIZE - 1
        mask = np.zeros((WARP_SIZE, WARP_SIZE), dtype=np.uint8)
        cv2.rectangle(mask, (3, 3), (side - 3, side - 3), 255, 28)
        mask[side // 2 - 23:side // 2 + 24, 2:-2] = 255
        for square in opening_squares:
            x, y = view.points[square]
            cv2.circle(mask, (round(x), round(y)), round(0.56 * SQUARE_SIZE), 0, -1)
        mask = cv2.warpPerspective(mask, np.linalg.inv(view.matrix),
                                   self.gray.shape[::-1], flags=cv2.INTER_NEAREST)
        self.points = cv2.goodFeaturesToTrack(
            self.gray, maxCorners=110, qualityLevel=0.008, minDistance=5, mask=mask, blockSize=5,
        )
        if self.points is None or len(self.points) < 12:
            raise VisionUncertain("棋盘边缘和河界的参照点太少。请让外框完整入镜。")
        self.corners = view.corners.copy()
        self.range = np.ptp(self.corners, axis=0)

    def verify(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.gray.shape:
            return False
        flow_options = dict(winSize=(19, 19), maxLevel=2,
                            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, 0.03))
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **flow_options)
        if moved is None or not status.any():
            return False
        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, moved, None, **flow_options)
        if returned is None:
            return False
        keep = (status.ravel() != 0) & (back_status.ravel() != 0)
        keep &= np.linalg.norm(returned[:, 0] - self.points[:, 0], axis=1) < 1.2
        if np.count_nonzero(keep) < 10:
            return False
        origin = self.points[keep, 0]
        new = moved[keep, 0]
        transform, inliers = cv2.estimateAffinePartial2D(origin, new, method=cv2.RANSAC, ransacReprojThreshold=1.6)
        if transform is None or np.count_nonzero(inliers) < 9:
            return False
        inlier_points = origin[inliers.ravel() != 0]
        if np.any(np.ptp(inlier_points, axis=0) < self.range * 0.42):
            return False
        shift = np.linalg.norm(cv2.transform(self.corners[None], transform)[0] - self.corners, axis=1)
        return float(shift.max()) <= max(2.6, float(min(self.range)) * 0.009)


class OpeningTemplates:
    """Use close views of the physical board as optional pose references."""

    def __init__(self, reference_images):
        self.extractor = cv2.SIFT_create(nfeatures=750, contrastThreshold=0.018)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=45))
        self.references = []
        for image, matrix in reference_images:
            keys, descriptors = self.extractor.detectAndCompute(image, None)
            if descriptors is not None:
                self.references.append((keys, descriptors, matrix))

    def find(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keys, descriptors = self.extractor.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 2:
            return []
        candidates = []
        for ref_keys, ref_descriptors, to_board in self.references:
            matches = self.matcher.knnMatch(ref_descriptors, descriptors, k=2)
            good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance]
            if len(good) < 16:
                continue
            src = np.float32([ref_keys[m.queryIdx].pt for m in good])
            dst = np.float32([keys[m.trainIdx].pt for m in good])
            transform, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=1300)
            if transform is None:
                continue
            keep = inliers.ravel() != 0
            count = int(keep.sum())
            if count < 14 or count / len(matches) < 0.016 or count / len(good) < 0.50:
                continue
            rectified = transform_points(to_board, src[keep])
            if np.any(np.ptp(rectified, axis=0) < WARP_SIZE * 0.42):
                continue
            last = WARP_SIZE - 1
            mapping = transform @ np.linalg.inv(to_board)
            corners = transform_points(mapping, ((0, 0), (last, 0), (last, last), (0, last)))
            h, w = gray.shape
            if not board_footprint_visible(corners, gray.shape):
                continue
            candidates.append((count, corners))
        return [row[1] for row in sorted(candidates, key=lambda row: row[0], reverse=True)]

def board_footprint_visible(corners, shape):
    """Check the playing grid even when the inferred shell and the top plane differ."""
    height, width = shape[:2]
    shell_margin = 0.08 * max(height, width)
    if (not np.isfinite(corners).all() or np.any(corners < -shell_margin)
            or np.any(corners > (width + shell_margin, height + shell_margin))
            or not cv2.isContourConvex(corners)
            or not 0.11 < cv2.contourArea(corners) / (height * width) < 1.04
            or corners[0, 0] > corners[1, 0] or corners[0, 1] > corners[3, 1]):
        return False
    grid = [grid_point(square) for square in ((0, 0), (8, 0), (8, 9), (0, 9))]
    pixels = transform_points(np.linalg.inv(board_transform(corners)), grid)
    room = max(5, min(np.ptp(pixels, axis=0)) / 27)
    return bool(np.all(pixels > room) and np.all(pixels < (width-room, height-room)))

