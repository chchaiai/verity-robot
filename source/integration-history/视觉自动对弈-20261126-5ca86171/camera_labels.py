"""Label a standard-opening capture sequence using board registration and visible rims."""

from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

from snapshot_vision import (
    ANGLES, CIRCLE_X, CIRCLE_Y, LABEL_TO_PIECE, PIECE_TO_LABEL,
    SQUARE_SIZE, WARP_SIZE, board_transform, find_disc, grid_point,
    nearest_square, order_corners, rectify, transform_points,
)


def opening():
    board = {}
    for row, pieces in enumerate(("RNBAKABNR", ".........", ".C.....C.", "P.P.P.P.P",
                                  ".........", ".........", "p.p.p.p.p", ".c.....c.",
                                  ".........", "rnbakabnr")):
        for column, piece in enumerate(pieces):
            if piece != ".":
                board[column, row] = PIECE_TO_LABEL[piece]
    return board


EXPECTED = opening()
OUTLINE = np.float32(((0, 0), (511, 0), (511, 511), (0, 511)))


def image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def labels(path):
    if not path.is_file():
        return []
    return [[int(s[0]), *map(float, s[1:])] for row in path.read_text(encoding="utf-8-sig").splitlines()
            if len(s := row.split()) == 5]


def features(frame, detector, mask=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, mask)


def anchor_matrix(rows, frame):
    height, width = frame.shape[:2]
    pairs = []
    for category in LABEL_TO_PIECE:
        left = sorted([square for square, kind in EXPECTED.items() if kind == category])
        right = sorted([(x*width, y*height) for kind, x, y, _, _ in rows if kind == category])
        if len(left) == len(right):
            pairs.extend((grid_point(square), location) for square, location in zip(left, right))
    if len(pairs) < 24:
        return None
    nominal, actual = np.float32(pairs).transpose((1, 0, 2))
    matrix, mask = cv2.findHomography(nominal, actual, cv2.RANSAC, 4.0, maxIters=1500)
    if matrix is None or mask.sum() < 21:
        return None
    quad = transform_points(matrix, OUTLINE)
    area = cv2.contourArea(quad)
    if not 0.12 < area / (width*height) < 1.02 or not cv2.isContourConvex(quad):
        return None
    return np.linalg.inv(matrix)


def registered_matrix(anchor, target, matcher, shape):
    keys_a, desc_a, matrix_a = anchor
    keys_b, desc_b = target
    if desc_a is None or desc_b is None or len(desc_b) < 2:
        return None
    good = [pair[0] for pair in matcher.knnMatch(desc_a, desc_b, k=2)
            if len(pair) == 2 and pair[0].distance < 0.76 * pair[1].distance]
    if len(good) < 16:
        return None
    base = np.float32([keys_a[m.queryIdx].pt for m in good])
    moved = np.float32([keys_b[m.trainIdx].pt for m in good])
    motion, mask = cv2.findHomography(base, moved, cv2.RANSAC, 3.0, maxIters=1600)
    if motion is None:
        return None
    keep = mask.ravel() != 0
    number = int(keep.sum())
    if number < 14 or number / len(good) < 0.47:
        return None
    source_spread = np.ptp(transform_points(matrix_a, base[keep]), axis=0)
    dest_spread = np.ptp(moved[keep], axis=0)
    if min(source_spread) < 126 or min(dest_spread) < 55:
        return None
    matrix = motion @ np.linalg.inv(matrix_a)
    quad = transform_points(matrix, OUTLINE)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        return None
    height, width = shape[:2]
    area = cv2.contourArea(quad) / (height * width)
    if not 0.10 < area < 4.0 or np.any(np.abs(quad) > 3 * max(height, width)):
        return None
    return number * np.sqrt(float(np.prod(source_spread))) / 512, np.linalg.inv(matrix)


def bounds_on_frame(box, shape):
    height, width = shape[:2]
    x0, y0, x1, y1 = map(float, box)
    area = max(0, x1 - x0) * max(0, y1 - y0)
    if area <= 0:
        return None
    best = np.clip((x0, y0, x1, y1), 0, (width, height, width, height))
    w, h = best[2:] - best[:2]
    if min(w, h) < 9 or w*h/area < 0.44 or not 0.27 < w/h < 3.4:
        return None
    return best


def to_yolo(box, kind, shape):
    h, w = shape[:2]
    x, y, x2, y2 = box
    return [int(kind), float((x + x2)/(2*w)), float((y + y2)/(2*h)),
            float((x2 - x)/w), float((y2 - y)/h)]


def normalize_scores(detections, matrix):
    hit = {}
    wrong = {}
    if not len(detections):
        return hit, wrong
    centers = transform_points(matrix, (detections[:, :2]+detections[:, 2:4])/2)
    for pos, detection in zip(centers, detections):
        a, b, c, d, score, kind = detection
        square = nearest_square(pos, 0.47)
        if square is None or square not in EXPECTED:
            continue
        group = hit if EXPECTED[square] == int(kind) else wrong
        if square not in group or group[square][4] < score:
            group[square] = detection
    return hit, wrong


def measure(frame, matrix, detections):
    warped = rectify(frame, matrix)
    inv = np.linalg.inv(matrix)
    got, wrong = normalize_scores(detections, matrix)
    evidence = len(got)
    if evidence < 6 or evidence < len(wrong) * 1.1:
        return None
    rows = []
    unconfirmed = []
    for square, kind in EXPECTED.items():
        center = grid_point(square)
        outline = transform_points(inv, [(center[0] + SQUARE_SIZE*0.45*x, center[1] + SQUARE_SIZE*0.45*y)
                                         for x, y in zip(CIRCLE_X, CIRCLE_Y)])
        predicted_region = bounds_on_frame((*outline.min(axis=0), *outline.max(axis=0)), frame.shape)
        if predicted_region is None:
            continue
        disc = find_disc(warped, center, max_distance=.42, min_support=.38)
        match = got.get(square)
        if match is not None and match[4] >= .28:
            box = bounds_on_frame(match[:4], frame.shape)
        elif disc:
            rim = transform_points(inv, np.column_stack((disc.x + disc.radius * CIRCLE_X,
                                                         disc.y + disc.radius * CIRCLE_Y)))
            box = bounds_on_frame((*rim.min(axis=0), *rim.max(axis=0)), frame.shape)
        else:
            box = None
        if box is not None:
            rows.append(to_yolo(box, kind, frame.shape))
        else:
            unconfirmed.append(square)
    if len(rows) < 6:
        return None
    return rows, unconfirmed, evidence


def when_unregistered(frame, detections, other, whole):
    from scipy.optimize import linear_sum_assignment
    if not len(detections) or not len(other):
        return []
    a, b = detections, other
    overlap = np.maximum(0, np.minimum(a[:, None, 2:4], b[None, :, 2:4])
                         - np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
    union = (a[:, 2:4]-a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:4]-b[:, :2]).prod(axis=1) - overlap
    validity = (a[:, 5, None] == b[None, :, 5]) & (overlap/np.maximum(1, union) >= .54)
    best = validity * overlap/np.maximum(1, union)
    first, second = linear_sum_assignment(best, maximize=True)
    rows = []
    for i, j in zip(first, second):
        if not validity[i, j] or a[i, 4] < .48 or b[j, 4] < .43:
            continue
        box = bounds_on_frame((a[i, :4]+b[j, :4])/2, frame.shape)
        if box is not None:
            rows.append(to_yolo(box, int(a[i, 5]), frame.shape))
    return rows


def overlay(frame, data):
    img = frame.copy()
    h,w = img.shape[:2]
    for kind,x,y,dx,dy in data:
        one = round((x-dx/2)*w), round((y-dy/2)*h)
        two = round((x+dx/2)*w), round((y+dy/2)*h)
        color=(45,210,255) if kind >=9 else (60,230,95)
        cv2.rectangle(img,one,two,color,1)
        cv2.putText(img,LABEL_TO_PIECE[kind],(one[0]+1,max(8,one[1]+8)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.35,color,1,cv2.LINE_AA)
    return img


def write_preview(audit, sources, out):
    marked = [(f, image(sources / f["image"])) for f in audit]
    for start in range(0, len(marked), 30):
        page = np.full((5 * 143, 6 * 184, 3), 248, dtype=np.uint8)
        for index,(item,frm) in enumerate(marked[start:start+30]):
            y,x = divmod(index,6)
            data = labels(out/"labels"/Path(item["image"]).with_suffix(".txt").name)
            thumb = cv2.resize(overlay(frm,data),(182,122),interpolation=cv2.INTER_AREA)
            page[y*143:y*143+122,x*184:x*184+182]=thumb
            suffix=item["image"].rsplit("_",1)[1].split(".")[0]
            cv2.putText(page, f"{suffix} {item['boxes']} {item['status'][:4]}", (x*184+4,y*143+136),
                        cv2.FONT_HERSHEY_SIMPLEX,.43,(50,50,50),1,cv2.LINE_AA)
        cv2.imencode(".jpg",page)[1].tofile(out/f"review-{start//30+1}.jpg")


def run(args):
    sys.path.insert(0, str(args.integration))
    from yolo26_detector import Yolo26Detector
    cv2.setNumThreads(2)
    model = Yolo26Detector(args.teacher)
    backup = Yolo26Detector(args.active)
    detector = cv2.SIFT_create(nfeatures=680, contrastThreshold=0.018)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=45))
    out = args.out
    (out/"labels").mkdir(parents=True, exist_ok=False)
    poses = json.loads(args.corners.read_text(encoding="utf-8"))
    known = [p for p in sorted(args.images.glob("frame_20261125_235841*.jpg")) if len(labels(p.with_suffix(".txt"))) == 32]
    anchors = []
    for p in known[::max(1,len(known)//13)]:
        frm = image(p)
        m = anchor_matrix(labels(p.with_suffix(".txt")), frm)
        if m is None:
            continue
        inv = np.linalg.inv(m)
        hull = np.round(transform_points(inv, OUTLINE)).astype(np.int32)
        mask = np.zeros(frm.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        keys, desc = features(frm, detector, mask)
        if desc is not None:
            anchors.append((keys, desc, m))
    if len(anchors) < 5:
        raise RuntimeError("insufficient labeled reference angles")
    rows = []
    prior = []
    for p in sorted(args.images.glob(args.pattern)):
        frame = image(p)
        detected = model.detect(frame,conf_threshold=.15,classes=tuple(LABEL_TO_PIECE))
        image_features = features(frame, detector)
        candidates = []
        if p.name in poses:
            candidates.append((2.0, board_transform(poses[p.name])))
        for anchor in anchors + prior[-6:]:
            found = registered_matrix(anchor, image_features, matcher, frame.shape)
            if found is not None:
                candidates.append(found)
        ranked = []
        for weight, m in candidates:
            true, false = normalize_scores(detected, m)
            ranked.append((len(true) - 0.5 * len(false), float(weight), m))
        measured = None
        for _, weight, matrix in sorted(ranked, key=lambda x: x[:2], reverse=True)[:4]:
            measured = measure(frame, matrix, detected)
            if measured is not None:
                break
        existing = p.with_suffix(".txt")
        if existing.is_file():
            fitted = labels(existing)
            status = "existing"
            missing = []
            support = len(fitted)
        elif measured is None:
            fallback = backup.detect(frame,conf_threshold=.34,classes=tuple(LABEL_TO_PIECE))
            fitted = when_unregistered(frame, detected, fallback, True)
            status = "review" if fitted else "unresolved"
            missing = []
            support = 0
        else:
            fitted, missing, support = measured
            status = "verified" if not missing and support >= min(12,len(fitted)*0.72) else "review"
            if support >= 13 and len(fitted) >= 18 and len(missing) <= 4:
                prior.append((*image_features,matrix))
        if fitted:
            filename = out/"labels"/p.with_suffix(".txt").name
            with filename.open("x", encoding="utf-8") as file:
                for c,x,y,w,h in fitted:
                    file.write(f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n")
        rows.append({"image":p.name,"boxes":len(fitted),"status":status,
                     "registered_class_matches":support,"unconfirmed":missing,
                     "matrix":matrix.tolist() if measured is not None else None,
                     "source_sha256":sha256(p.read_bytes()).hexdigest()})
        if len(rows)%15==0:
            print(len(rows),dict(Counter(v['status'] for v in rows)),flush=True)
    (out/"annotation-audit.json").write_text(json.dumps(
        {"counts":dict(Counter(x["status"] for x in rows)), "frames":rows},
        ensure_ascii=False, indent=2),encoding="utf-8")
    write_preview(rows,args.images,out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("images","out","active","teacher","corners","integration"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--pattern",default="frame_20261126_015300*.jpg")
    run(parser.parse_args())

