"""
Lane hook for speed_warning_final.py using your lane model (yolo26n-seg, classes: left_ego_boundary, right_ego_boundary).

in_lane(frame, box) -> True  : pothole overlaps the ego lane (between the two detected boundaries at the pothole's row)
                       False : pothole is clearly outside the ego lane
                       None  : lane unknown (counted as inside by the pipeline, so we never hide a pothole we cannot judge)

Settings (environment variables, all optional):
  LANE_MODEL     path to the weights            (default: lane_model_best.pt next to this file)
  LANE_CONF      detection confidence           (default 0.25)
  LANE_IMGSZ     inference size                 (default 640, the size the model was trained at)
  LANE_OVERLAP   fraction of the pothole box width that must overlap the lane to count as inside (default 0.25)
  LANE_DEBUG     if set to a folder, writes a debug picture every 30th call showing the detected boundaries
"""
import os, zlib
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL = None
_CACHE = {'key': None, 'edges': None}
_CALLS = {'n': 0, 'frames': 0}
CONF = float(os.environ.get('LANE_CONF', 0.25))
IMGSZ = int(os.environ.get('LANE_IMGSZ', 640))
OVERLAP = float(os.environ.get('LANE_OVERLAP', 0.25))
CENTRE_TOL = float(os.environ.get('LANE_CENTRE_TOL', 0.20))   # how far from the picture centre the camera may sit
DEBUG = os.environ.get('LANE_DEBUG')


def _model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        _MODEL = YOLO(os.environ.get('LANE_MODEL', os.path.join(_HERE, 'lane_model_best.pt')))
    return _MODEL


def _row_profile(poly):
    """polygon points -> (rows, x at each row) using the mean x per integer row."""
    ys = np.round(poly[:, 1]).astype(int)
    rows = np.unique(ys)
    xs = np.array([poly[ys == r, 0].mean() for r in rows])
    return rows.astype(float), xs


def _detect(frame):
    """Up to two boundary lines (best of each class). Class names are NOT trusted downstream: on our clips the model
    sometimes calls the right-hand line 'left' and vice versa, so the lines are sorted by position instead.
    Returns {'left': (rows, xs) | None, 'right': ...} exactly as detected (names only used to keep two instances)."""
    res = _model().predict(frame, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
    out = {'left': None, 'right': None}
    best = {'left': 0.0, 'right': 0.0}
    if res.masks is None:
        return out
    for poly, c, p in zip(res.masks.xy, res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        name = 'left' if int(c) == 0 else 'right'
        if len(poly) >= 3 and p > best[name]:
            rows, xs = _row_profile(np.asarray(poly, float))
            if len(rows) >= 5:
                out[name], best[name] = (rows, xs), p
    return out


def _x_at(profile, y, H):
    """x of the boundary at row y: interpolate inside the detected range, extrapolate (straight line) a little outside."""
    rows, xs = profile
    if rows[0] <= y <= rows[-1]:
        return float(np.interp(y, rows, xs))
    if y > rows[-1] + 0.35 * H or y < rows[0] - 0.35 * H:
        return None
    k = max(5, len(rows) // 4)
    sel = slice(-k, None) if y > rows[-1] else slice(0, k)
    if np.ptp(rows[sel]) < 10:
        return None
    a, b = np.polyfit(rows[sel], xs[sel], 1)
    return float(a * y + b)


def lane_edges(frame):
    h, w = frame.shape[:2]
    key = zlib.adler32(np.ascontiguousarray(frame[::24, ::24]).tobytes())      # one lane run per video frame
    if _CACHE['key'] != key:
        _CACHE['key'], _CACHE['edges'] = key, _detect(frame)
        _CALLS['frames'] += 1
    return _CACHE['edges']


def lane_interval(edges, y, W, H):
    """(xl, xr) of the ego lane at image row y, built from the detected lines by POSITION, or (xl, None) / (None, xr)
    when only one line is usable, or (None, None) when nothing reliable is known."""
    lines = [p for p in (edges['left'], edges['right']) if p is not None]
    pts = []
    for p in lines:
        xy, xb = _x_at(p, y, H), _x_at(p, H - 1.0, H)        # x at the pothole row and at the bottom of the picture
        if xy is not None and xb is not None:
            pts.append((xy, xb))
    if len(pts) >= 2:
        pts.sort()
        (xl, xlb), (xr, xrb) = pts[0], pts[-1]
        # sanity: at the bottom of the picture the camera centre must lie between the two lines
        if xl < xr and xlb < W * (0.5 + CENTRE_TOL) and xrb > W * (0.5 - CENTRE_TOL) and xlb < xrb:
            return xl, xr
        pts = [min(pts, key=lambda q: abs(q[1] - W * 0.5))]     # lines do not straddle the car: trust only the one nearest the centre
    if len(pts) == 1:
        xy, xb = pts[0]
        return (xy, None) if xb < W * 0.5 else (None, xy)       # which side it is on comes from its position, not its name
    return None, None


def in_lane(frame, box):
    H, W = frame.shape[:2]
    edges = lane_edges(frame)
    x1, y1, x2, y2 = box
    y = float(y2)                                        # row where the pothole touches the road
    xl, xr = lane_interval(edges, y, W, H)
    verdict = None
    if xl is not None and xr is not None:
        ov = max(0.0, min(x2, xr) - max(x1, xl)) / max(1.0, x2 - x1)
        verdict = ov >= OVERLAP
    elif xl is not None:
        verdict = False if x2 < xl else None             # only a left line is known: judge only what is clearly left of it
    elif xr is not None:
        verdict = False if x1 > xr else None
    if DEBUG:
        _CALLS['n'] += 1
        if _CALLS['n'] % 30 == 1:
            import cv2
            dbg = draw_lane(frame.copy(), edges)
            cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 200, 0) if verdict else ((0, 0, 255) if verdict is False else (180, 180, 180)), 2)
            os.makedirs(DEBUG, exist_ok=True)
            cv2.imwrite(os.path.join(DEBUG, f'lane_debug_{_CALLS["n"]:05d}.jpg'), dbg)
    return verdict


def draw_lane(img, edges):
    """Shade the ego lane (where both lines are usable) and mark single lines. For checking by eye."""
    import cv2
    H, W = img.shape[:2]
    left, right = [], []
    for y in range(int(H * 0.45), int(H * 0.97), 6):
        xl, xr = lane_interval(edges, float(y), W, H)
        if xl is not None and xr is not None:
            left.append((int(xl), y)); right.append((int(xr), y))
        elif xl is not None:
            cv2.circle(img, (int(xl), y), 2, (255, 120, 0), -1)
        elif xr is not None:
            cv2.circle(img, (int(xr), y), 2, (0, 220, 255), -1)
    if len(left) > 2:
        poly = np.array(left + right[::-1], np.int32)
        ov = img.copy(); cv2.fillPoly(ov, [poly], (0, 200, 0)); img = cv2.addWeighted(ov, 0.30, img, 0.70, 0)
    return img
