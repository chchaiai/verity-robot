"""Locate the visible top face of a light-bodied Xiangqi piece."""

from dataclasses import dataclass

import cv2
import numpy as np


_ANGLES = np.arange(64, dtype=np.float32) * (2 * np.pi / 64)
_RAYS = np.float32([np.cos(_ANGLES), np.sin(_ANGLES)])
_REFINEMENT = np.float32(np.meshgrid(*([[-1, 0, 1]] * 3))).reshape(3, -1).T


@dataclass(frozen=True)
class Rim:
    x: float
    y: float
    radius: float
    support: float


def top_rim(image, expected, spacing, max_distance=.30, expected_radius=None):
    """Measure the top-face boundary using a locally bounded, signed radial fit."""
    x, y = expected
    reach = round(spacing * (.62 + max_distance))
    left, top = max(0, round(x) - reach), max(0, round(y) - reach)
    patch = image[top:round(y) + reach + 1, left:round(x) + reach + 1]
    if min(patch.shape[:2]) < spacing:
        return None

    light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # A fractional power makes small differences in shadows usable. Clipped
    # samples stay clipped and cannot contribute where both sides are flat.
    clipped = np.mean(light >= 250) >= .12
    light = cv2.GaussianBlur(255 * (light / 255)**.68, (3, 3), .65)
    low, high = np.percentile(light, [8, 92])
    if high - low < 3:
        return None
    threshold = float(np.clip((high - low) * .065, 1.6, 7.0))
    origin = np.float32([x - left, y - top])
    radius_min, radius_max = .32 * spacing, .56 * spacing
    if expected_radius is not None:
        radius_min = max(radius_min, .87 * expected_radius)
        radius_max = min(radius_max, 1.13 * expected_radius)

    def score(candidates):
        cx, cy, radius = np.float32(candidates).T[:, :, None]
        visible = ((cx + (radius + 3) * _RAYS[0] >= 0)
                   & (cx + (radius + 3) * _RAYS[0] <= light.shape[1] - 1)
                   & (cy + (radius + 3) * _RAYS[1] >= 0)
                   & (cy + (radius + 3) * _RAYS[1] <= light.shape[0] - 1))
        samples = []
        for distance in (-3, -1, 1, 3):
            xx = cx + (radius + distance) * _RAYS[0]
            yy = cy + (radius + distance) * _RAYS[1]
            samples.append(cv2.remap(light, xx, yy, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE))
        inner, near_inside, near_outside, outer = samples
        # The visible top face is generally lighter than the side or its
        # shadow. The outer boundary of a cast shadow usually reverses this.
        signed = .65 * (near_inside - near_outside) + .35 * (inner - outer)
        positive = np.where(visible, np.maximum(signed, 0), 0)
        strong = positive >= threshold
        sectors = strong.reshape(-1, 8, 8).mean(axis=2)
        opposed = np.minimum(sectors[:, :4], sectors[:, 4:])
        distance = np.linalg.norm(candidates[:, :2] - origin, axis=1) / spacing
        quality = (positive / (positive + 3 * threshold)).mean(axis=1)
        quality += .29 * opposed.mean(axis=1) - .13 * distance
        valid = (distance <= max_distance) & (radius[:, 0] >= radius_min) & (radius[:, 0] <= radius_max)
        valid &= (strong.mean(axis=1) >= .29) & ((sectors >= .25).sum(axis=1) >= 4)
        valid &= (opposed >= .25).sum(axis=1) >= 1
        return np.where(valid, quality, -np.inf), strong.mean(axis=1)

    step = max(2., spacing * .063)
    grid = np.arange(-int(max_distance * spacing / step),
                     int(max_distance * spacing / step) + 1) * step
    radii = np.linspace(radius_min, radius_max, 7)
    initial = np.float32(np.meshgrid(origin[0] + grid, origin[1] + grid, radii)).reshape(3, -1).T
    quality, _ = score(initial)
    winner = quality.argmax()
    if not np.isfinite(quality[winner]):
        return None
    def refine(best):
        for delta in (step * .55, step * .25, step * .12):
            candidates = best + _REFINEMENT * delta
            scores, supports = score(candidates)
            index = scores.argmax()
            best = candidates[index]
        return best, scores[index], supports[index]

    best, best_quality, best_support = refine(initial[winner])
    # Refine the next spatially distinct candidate before comparing support.
    # Comparing the coarse samples alone can reject an accurate fit in shadows.
    separated = np.linalg.norm(initial[:, :2] - best[:2], axis=1) >= .22 * spacing
    alternatives = np.where(separated, quality, -np.inf)
    other = alternatives.argmax()
    if alternatives[other] >= best_quality - .035:
        candidate, alternative_quality, _ = refine(initial[other])
        if (np.linalg.norm(candidate[:2] - best[:2]) >= .20 * spacing
                and alternative_quality >= best_quality - .025):
            return None

    # Refit the subpixel radial edge after the full-ring search. A single
    # highlight or character stroke cannot pull the fit far from its seed.
    offset = np.arange(-1.5,1.6,.5,dtype=np.float32)[:,None]
    rings = best[2] + offset
    def along(radii):
        return cv2.remap(light, best[0]+radii*_RAYS[0], best[1]+radii*_RAYS[1],
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    edge = along(rings-1) - along(rings+1)
    track = np.arange(edge.shape[1])
    index = edge.argmax(axis=0)
    peak = edge[index,track]
    outer = best[2] + 3
    end_x, end_y = best[:2, None] + outer * _RAYS
    visible = (end_x >= 0) & (end_x <= light.shape[1]-1) & (end_y >= 0) & (end_y <= light.shape[0]-1)
    keep = (index>0)&(index<edge.shape[0]-1)&(peak>=2*threshold)&visible
    directions = _RAYS[:,keep].T
    if len(directions)>=22:
        kk, angular = index[keep],track[keep]
        along_left, middle, along_right = edge[kk-1,angular], peak[keep],edge[kk+1,angular]
        adjustments = .25*(along_left-along_right)/np.minimum(along_left-2*middle+along_right,-.01)
        measured = offset[kk,0]+np.clip(adjustments,-.25,.25)
        design = np.column_stack((directions,np.ones(len(kk))))
        if np.linalg.cond(design)<3:
            delta = np.linalg.lstsq(design,measured,rcond=None)[0]
            errors = np.abs(design@delta-measured)
            keep = errors <= max(.38, 2.5*np.median(errors))
            if keep.sum()>=18 and np.linalg.cond(design[keep])<3:
                delta = np.linalg.lstsq(design[keep],measured[keep],rcond=None)[0]
                proposed = best + delta
                if np.linalg.norm(delta[:2])<=.8 and np.isfinite(score(proposed[None])[0][0]):
                    best = proposed

    if clipped and best[2] < .40 * spacing and best_support < .70:
        return None
    if expected_radius is not None and best_support < .57:
        return None
    return Rim(float(best[0] + left), float(best[1] + top),
               float(best[2]), float(best_support))


def board_rims(image, points, spacing):
    rims = {square: top_rim(image, point, spacing) for square, point in points.items()}
    radii = [rim.radius for rim in rims.values() if rim and rim.support >= .70]
    if len(radii) < 4:
        return rims, None
    radius = float(np.median(radii))
    for square, rim in rims.items():
        if rim is None or not .90 * radius <= rim.radius <= 1.10 * radius:
            rims[square] = top_rim(image, points[square], spacing, expected_radius=radius)
    return rims, radius
