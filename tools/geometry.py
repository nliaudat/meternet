"""Rectangles round counters. NumPy only, so that it also runs outside Docker."""
import numpy as np


def rect_from_boxes(boxes):
    """(centre, half-width vector, half-height vector) in pixels, from upright boxes round tilted digits.

    The line through the box centres gives the tilt, their spacing the wheel width w. An upright box
    round a wheel tilted by a is w cos a + h sin a wide and w sin a + h cos a tall, which gives h.
    """
    b = np.array(boxes, float)
    mid = (b[:, :2] + b[:, 2:]) / 2
    centre = mid.mean(0)
    axis = np.linalg.svd(mid - centre, full_matrices=False)[2][0]
    along = np.sort((mid - centre) @ axis)
    pitch = float(np.median(np.diff(along)))
    c, s = np.abs(axis)
    wide, tall = np.median(b[:, 2] - b[:, 0]), np.median(b[:, 3] - b[:, 1])
    height = tall * c + wide * s - 2 * pitch * s * c
    if pitch <= 1 or not 0.7 < height / pitch < 4:              # boxes that do not form a row of wheels
        return None
    centre = centre + axis * (along[0] + along[-1]) / 2
    return centre, axis * (along[-1] - along[0] + pitch) / 2, np.array([-axis[1], axis[0]]) * height / 2


def min_area_rect(points):
    """(centre, half-width vector along the longer side, half-height vector) of the smallest rectangle."""
    pts = sorted(set(map(tuple, np.asarray(points, float))))

    def half(seq):
        out = []
        for c in seq:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (c[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (c[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(c)
        return out[:-1]

    hull = np.array(half(pts) + half(pts[::-1]))
    best = None
    for edge in np.diff(np.vstack([hull, hull[:1]]), axis=0):
        u = edge / np.linalg.norm(edge)
        v = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ v
        size = np.ptp(a), np.ptp(b)
        if best is None or size[0] * size[1] < best[0]:
            centre = u * (a.min() + a.max()) / 2 + v * (b.min() + b.max()) / 2
            long, short = (u, v) if size[0] >= size[1] else (v, u)
            best = size[0] * size[1], centre, long * max(size) / 2, short * min(size) / 2
    return best[1:]
