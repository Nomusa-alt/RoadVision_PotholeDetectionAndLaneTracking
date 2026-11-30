"""
lane_hook_v15.py - Nomusa's V15.3 adaptive per-depth lane tracker, wrapped as an in_lane(frame, box) hook for
speed_warning_final.py (--lane-module). The tracking code is V15.3 unchanged; only the Colab/video parts were removed
and the per-frame steps A-I of the main loop moved into _process(). Stateful: frames must arrive in order (they do).

Env: LANE_MODEL (default lane_model_best.pt beside this file), LANE_DEBUG (folder for sample pictures),
     LANE_MARGIN (px-fraction of box width allowed outside the corridor, default 0.25 overlap rule as before)
"""
import os, zlib
from pathlib import Path
from collections import deque
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from scipy.interpolate import PchipInterpolator

MODEL_PATH = Path(os.environ.get('LANE_MODEL', Path(__file__).with_name('lane_model_best.pt')))
OVERLAP = float(os.environ.get('LANE_OVERLAP', 0.25))
DEBUG = os.environ.get('LANE_DEBUG')
# Geometry profile (fractions of image height). Defaults = original V15.3 (road visible from 0.36H to 0.95H).
# For a camera whose bonnet/hood hides the lower part of the picture, set LANE_ROAD_BOTTOM to the row where the road
# ends (e.g. 0.72) - the tracking depths, display band and processing ROI are then squeezed into the visible road.
_RB = os.environ.get('LANE_ROAD_BOTTOM')
_RT = float(os.environ.get('LANE_ROAD_TOP', 0.0))   # optional: first row to use (0 = default)
DRAW_EXTEND = float(os.environ.get('LANE_DRAW_EXTEND', 0.0))   # DRAWING only: extra corridor length ahead (fraction of H)
EXTRAP = float(os.environ.get('LANE_EXTRAP', 0.15))   # how far (fraction of H) the corridor edges may be extended up/down
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
# ======================================================================
# 2. MODEL SETTINGS
# ======================================================================
IMGSZ = 640
MODEL_CONF = 0.20
MASK_THRESHOLD = 0.50

# ======================================================================
# 3. PROCESSING ROI
# ======================================================================
PROCESS_TOP_RATIO = 0.36
PROCESS_BOTTOM_RATIO = 0.95

# ======================================================================
# 4. MASK -> CENTRELINE
# ======================================================================
MIN_MASK_PIXELS = 60
MIN_VERTICAL_SPAN_RATIO = 0.055
NUM_CENTRELINE_BINS = 36
MIN_BIN_PIXELS = 5
MIN_RAW_POINTS = 4

# ======================================================================
# 5. INTERNAL TRACKING DEPTHS
# ======================================================================
TRACK_Y_RATIOS = np.array(
    [
        0.55, 0.58, 0.61, 0.64, 0.67,
        0.70, 0.73, 0.76, 0.79, 0.82, 0.85, 0.88, 0.91
    ],
    dtype=np.float32
)

# ======================================================================
# 6. PER-DEPTH TEMPORAL FILTER
# ======================================================================
HISTORY_LENGTH = 5
SMALL_MOVE_RATIO = 0.006
MEDIUM_MOVE_RATIO = 0.015
LARGE_MOVE_RATIO = 0.035
ALPHA_SMALL = 0.12
ALPHA_MEDIUM = 0.24
ALPHA_LARGE = 0.42
ALPHA_VERY_LARGE = 0.55
MAX_POINT_STEP_RATIO = 0.030

# ======================================================================
# 7. DEPTH-DEPENDENT RESPONSE
# ======================================================================
DEPTH_RESPONSE = np.array(
    [
        0.79, 0.82, 0.85, 0.88, 0.91,
        0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12, 1.15
    ],
    dtype=np.float32
)

# ======================================================================
# 8. NEIGHBOUR CONSISTENCY
# ======================================================================
NEIGHBOUR_WEIGHT = 0.18
NEIGHBOUR_RESIDUAL_RATIO = 0.025

# ======================================================================
# 9. MASK CONSTRAINT
# ======================================================================
MASK_CONSTRAINT_RATIO = 0.026
MIN_MASK_CONSTRAINT_PX = 12

# ======================================================================
# 10. MISSING MEASUREMENTS
# ======================================================================
POINT_HOLD_FRAMES = 5
FULL_BOUNDARY_HOLD_FRAMES = 6

# ======================================================================
# 11. WHOLE-BOUNDARY ASSOCIATION
# ======================================================================
ASSOCIATION_MIN_COMMON = 4
ASSOCIATION_MEDIAN_RATIO = 0.060
ASSOCIATION_P90_RATIO = 0.115
ASSOCIATION_INLIER_RATIO = 0.070
ASSOCIATION_MIN_INLIER_FRACTION = 0.50

# ======================================================================
# 12. CANDIDATE REACQUISITION
# ======================================================================
CANDIDATE_REQUIRED_FRAMES = 4
CANDIDATE_MIN_POINTS = 6
CANDIDATE_MAX_MEDIAN_RATIO = 0.050
CANDIDATE_RESET_AFTER_MISS = 2

# ======================================================================
# 13. GRADUAL HANDOVER
# ======================================================================
HANDOVER_ALPHA = 0.22
HANDOVER_MAX_STEP_RATIO = 0.026
HANDOVER_COMPLETE_RATIO = 0.020

# ======================================================================
# 14. DISPLAY (road-hugging corridor)
# ======================================================================
DISPLAY_TOP_RATIO = 0.68
DISPLAY_BOTTOM_RATIO = 0.91
DISPLAY_DENSE_STEP = 2

DISPLAY_HISTORY = 4
DISPLAY_ALPHA_SMALL = 0.16
DISPLAY_ALPHA_MEDIUM = 0.28
DISPLAY_ALPHA_LARGE = 0.45
DISPLAY_SMALL_MOVE_RATIO = 0.005
DISPLAY_MEDIUM_MOVE_RATIO = 0.015
DISPLAY_MAX_STEP_RATIO = 0.025

DISPLAY_POINT_HOLD = 5
DISPLAY_FULL_HOLD = 6

# ======================================================================
# 15. CORRIDOR
# ======================================================================
MIN_CORRIDOR_WIDTH_RATIO = 0.025
MIN_CORRIDOR_POINTS = 10

# ======================================================================
# 16. DRAWING
# ======================================================================
LANE_FILL_ALPHA = 0.27
BOUNDARY_THICKNESS = 4
SHOW_RAW_CENTRELINE = False
SHOW_CONTROL_POINTS = False

# ======================================================================
# 16b. SHADE-INVARIANT / SWAP-GUARD SETTINGS
# ======================================================================
ENABLE_SHADE_INVARIANT = True
SHADE_CLAHE_CLIP = 2.0
SHADE_CLAHE_TILE = (8, 8)
SHADE_SOBEL_THRESHOLD = 25
SHADE_MASK_DILATE = (9, 9)
SHADE_MIN_SUPPORT_RATIO = 0.40

ENABLE_SWAP_GUARD = True
SWAP_GUARD_NEAR_FIELD_RATIO = 0.70
SWAP_GUARD_MIN_POINTS = 10

# ======================================================================
# 16c. V15.3 HOUGH FALLBACK SETTINGS
#     Only used when YOLO gives no usable measurement for a side.
# ======================================================================
ENABLE_HOUGH_FALLBACK = True

HOUGH_CANNY_LOW = 60
HOUGH_CANNY_HIGH = 160
HOUGH_ACCUM_THRESHOLD = 40
HOUGH_MIN_LINE_LENGTH_RATIO = 0.10    # of frame height
HOUGH_MAX_LINE_GAP_RATIO = 0.06       # of frame height
HOUGH_SLOPE_MIN = 0.30                # reject near-horizontal lines
HOUGH_SLOPE_MAX = 3.0                 # reject near-vertical noise
HOUGH_MIN_LINES = 2                   # need at least N consistent lines
HOUGH_MIN_MEASUREMENT_POINTS = 6
HOUGH_MAX_MEDIAN_DISTANCE_RATIO = 0.10  # from previous tracker state

if _RB is not None:
    _rb = float(_RB)
    PROCESS_BOTTOM_RATIO = _rb + 0.02
    TRACK_Y_RATIOS = np.linspace((_RT or 0.40), _rb, 13).astype(np.float32)
    DISPLAY_TOP_RATIO = (_RT or 0.40) + 0.04
    DISPLAY_BOTTOM_RATIO = _rb
_DT = os.environ.get('LANE_DISPLAY_TOP')               # row (fraction of H) where the corridor starts; lower = longer (original V15.3: 0.68)
if _DT:
    DISPLAY_TOP_RATIO = float(_DT)
elif _RB is None:
    DISPLAY_TOP_RATIO = 0.62                           # a longer corridor; also lets it survive when one line leaves the picture early
MIN_DISPLAY_SPAN = 0.10 if _RB is None else 0.05      # of H: shortest drawable corridor


W = H = None
_model = None
_S = {}

def _setup(w, h):
    global W, H, TRACK_Y, PROCESS_TOP_Y, PROCESS_BOTTOM_Y, DISPLAY_TOP_Y, DISPLAY_BOTTOM_Y
    global SMALL_MOVE_PX, MEDIUM_MOVE_PX, LARGE_MOVE_PX, MAX_POINT_STEP_PX, NEIGHBOUR_RESIDUAL_PX, MASK_CONSTRAINT_PX
    global ASSOCIATION_MEDIAN_PX, ASSOCIATION_P90_PX, ASSOCIATION_INLIER_PX, CANDIDATE_MAX_MEDIAN_PX
    global HANDOVER_MAX_STEP_PX, HANDOVER_COMPLETE_PX, DISPLAY_SMALL_MOVE_PX, DISPLAY_MEDIUM_MOVE_PX, DISPLAY_MAX_STEP_PX
    global MIN_CORRIDOR_WIDTH_PX, HOUGH_MIN_LINE_LENGTH_PX, HOUGH_MAX_LINE_GAP_PX, HOUGH_MAX_MEDIAN_DISTANCE_PX
    global left_tracker, right_tracker, left_display_tracker, right_display_tracker, _model
    W, H = int(w), int(h)
    TRACK_Y = (TRACK_Y_RATIOS * H).astype(np.float32)

    PROCESS_TOP_Y = int(PROCESS_TOP_RATIO * H)
    PROCESS_BOTTOM_Y = int(PROCESS_BOTTOM_RATIO * H)

    DISPLAY_TOP_Y = DISPLAY_TOP_RATIO * H
    DISPLAY_BOTTOM_Y = DISPLAY_BOTTOM_RATIO * H

    # ======================================================================
    # 20. PIXEL-SCALE PARAMETERS
    # ======================================================================
    SMALL_MOVE_PX = max(3.0, SMALL_MOVE_RATIO * W)
    MEDIUM_MOVE_PX = max(6.0, MEDIUM_MOVE_RATIO * W)
    LARGE_MOVE_PX = max(12.0, LARGE_MOVE_RATIO * W)

    MAX_POINT_STEP_PX = max(8.0, MAX_POINT_STEP_RATIO * W)

    NEIGHBOUR_RESIDUAL_PX = max(10.0, NEIGHBOUR_RESIDUAL_RATIO * W)

    MASK_CONSTRAINT_PX = max(MIN_MASK_CONSTRAINT_PX, MASK_CONSTRAINT_RATIO * W)

    ASSOCIATION_MEDIAN_PX = max(25.0, ASSOCIATION_MEDIAN_RATIO * W)
    ASSOCIATION_P90_PX = max(45.0, ASSOCIATION_P90_RATIO * W)
    ASSOCIATION_INLIER_PX = max(30.0, ASSOCIATION_INLIER_RATIO * W)

    CANDIDATE_MAX_MEDIAN_PX = max(20.0, CANDIDATE_MAX_MEDIAN_RATIO * W)

    HANDOVER_MAX_STEP_PX = max(8.0, HANDOVER_MAX_STEP_RATIO * W)
    HANDOVER_COMPLETE_PX = max(8.0, HANDOVER_COMPLETE_RATIO * W)

    DISPLAY_SMALL_MOVE_PX = max(3.0, DISPLAY_SMALL_MOVE_RATIO * W)
    DISPLAY_MEDIUM_MOVE_PX = max(7.0, DISPLAY_MEDIUM_MOVE_RATIO * W)
    DISPLAY_MAX_STEP_PX = max(7.0, DISPLAY_MAX_STEP_RATIO * W)

    MIN_CORRIDOR_WIDTH_PX = max(12.0, MIN_CORRIDOR_WIDTH_RATIO * W)

    # Hough derived pixel thresholds
    HOUGH_MIN_LINE_LENGTH_PX = max(40, int(HOUGH_MIN_LINE_LENGTH_RATIO * H))
    HOUGH_MAX_LINE_GAP_PX = max(15, int(HOUGH_MAX_LINE_GAP_RATIO * H))
    HOUGH_MAX_MEDIAN_DISTANCE_PX = max(40.0, HOUGH_MAX_MEDIAN_DISTANCE_RATIO * W)
    left_tracker = AdaptiveDepthBoundaryTracker("left"); right_tracker = AdaptiveDepthBoundaryTracker("right")
    left_display_tracker = DisplayControlTracker("left"); right_display_tracker = DisplayControlTracker("right")
    if _model is None:
        _model = YOLO(str(MODEL_PATH))


def shade_invariant_mask(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=SHADE_CLAHE_CLIP,
        tileGridSize=SHADE_CLAHE_TILE
    )
    gray = clahe.apply(gray)

    sobelx = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    if sobelx.max() > 0:
        sobelx = 255.0 * sobelx / sobelx.max()

    edges = (sobelx > SHADE_SOBEL_THRESHOLD).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return edges

# ======================================================================
# 22b. HOUGH-ORIENTED CLASSICAL MASK (thin line-oriented)
#      Deliberately avoids heavy morphological closing so lines stay thin.
# ======================================================================
def classical_lane_mask_for_hough(frame):
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    _, L, S = cv2.split(hls)

    white = (L > 160).astype(np.uint8) * 255
    yellow = ((S > 45) & (L > 65) & (L < 225)).astype(np.uint8) * 255
    colour = cv2.bitwise_or(white, yellow)

    # Very light closing only — preserves thin line geometry for Hough
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    colour = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, kernel)

    # Restrict to processing ROI
    colour[:PROCESS_TOP_Y] = 0
    colour[PROCESS_BOTTOM_Y + 1:] = 0

    return colour

# ======================================================================
# 22c. HOUGH LANE MEASUREMENT
#      Returns a fixed-depth measurement vector, or (None, 0).
# ======================================================================
def hough_lane_measurement(mask, side, prev_state):
    if mask is None or mask.sum() == 0:
        return None, 0

    edges = cv2.Canny(mask, HOUGH_CANNY_LOW, HOUGH_CANNY_HIGH)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=HOUGH_ACCUM_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH_PX,
        maxLineGap=HOUGH_MAX_LINE_GAP_PX
    )
    if lines is None:
        return None, 0

    candidates = []
    for line in lines:
        x1, y1, x2, y2 = np.asarray(line, dtype=np.float32).reshape(-1)[:4]   # robust to OpenCV (N,1,4) or (N,4)
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1e-6:
            continue

        slope = dy / dx

        if side == "left":
            if not (-HOUGH_SLOPE_MAX < slope < -HOUGH_SLOPE_MIN):
                continue
        else:
            if not (HOUGH_SLOPE_MIN < slope < HOUGH_SLOPE_MAX):
                continue

        y_top = min(y1, y2)
        y_bot = max(y1, y2)
        if (y_bot - y_top) < HOUGH_MIN_LINE_LENGTH_PX:
            continue

        # Sample x along the line at each TRACK_Y
        xs = x1 + (TRACK_Y - y1) / slope

        valid = (TRACK_Y >= y_top) & (TRACK_Y <= y_bot)
        if valid.sum() < HOUGH_MIN_MEASUREMENT_POINTS:
            continue

        # Keep only samples inside the frame
        in_frame = valid & (xs >= 0) & (xs < W)
        if in_frame.sum() < HOUGH_MIN_MEASUREMENT_POINTS:
            continue

        # Reject if too far from previous tracker state
        if prev_state is not None:
            common = in_frame & np.isfinite(prev_state)
            if common.sum() >= 3:
                d = np.abs(xs[common] - prev_state[common])
                if float(np.median(d)) > HOUGH_MAX_MEDIAN_DISTANCE_PX:
                    continue

        candidates.append((y_bot - y_top, xs, in_frame))

    if len(candidates) < HOUGH_MIN_LINES:
        return None, 0

    # Use the longest few candidates to build a median consensus
    candidates.sort(key=lambda c: c[0], reverse=True)
    top = candidates[:min(4, len(candidates))]

    measurement = np.full(len(TRACK_Y), np.nan, dtype=np.float32)
    for i in range(len(TRACK_Y)):
        vals = [xs[i] for (_span, xs, valid) in top if valid[i]]
        if len(vals) >= 2:
            measurement[i] = float(np.median(vals))

    n = int(np.isfinite(measurement).sum())
    if n < HOUGH_MIN_MEASUREMENT_POINTS:
        return None, 0

    return measurement, n

# ======================================================================
# 23. EXTRACT MASKS (POSITION-BASED + SHADE SUPPORT)
# ======================================================================
def extract_masks(result, frame):
    left_mask = np.zeros((H, W), dtype=np.uint8)
    right_mask = np.zeros((H, W), dtype=np.uint8)
    left_conf = 0.0
    right_conf = 0.0

    if result.masks is None or result.boxes is None:
        return left_mask, right_mask, left_conf, right_conf

    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()

    if ENABLE_SHADE_INVARIANT:
        edge_support = shade_invariant_mask(frame)
    else:
        edge_support = None

    cx = W / 2.0
    near_y_threshold = SWAP_GUARD_NEAR_FIELD_RATIO * H

    best_left = (0.0, None, None)
    best_right = (0.0, None, None)

    for mask, cls, conf in zip(masks, classes, confidences):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)
        mask = (mask > MASK_THRESHOLD).astype(np.uint8)

        mask[:PROCESS_TOP_Y] = 0
        mask[PROCESS_BOTTOM_Y + 1:] = 0

        if mask.sum() < MIN_MASK_PIXELS:
            continue

        if ENABLE_SHADE_INVARIANT and edge_support is not None:
            yolo_dil = cv2.dilate(
                mask, np.ones(SHADE_MASK_DILATE, np.uint8), iterations=1
            )
            supported = cv2.bitwise_and(yolo_dil, edge_support)

            if supported.sum() > mask.sum() * SHADE_MIN_SUPPORT_RATIO:
                supported = cv2.dilate(
                    supported,
                    np.ones(SHADE_MASK_DILATE, np.uint8),
                    iterations=1
                )
                supported = cv2.bitwise_and(supported, yolo_dil)
                mask = supported

        if mask.sum() < MIN_MASK_PIXELS:
            continue

        ys, xs = np.where(mask > 0)
        near = ys > near_y_threshold

        if near.sum() < SWAP_GUARD_MIN_POINTS:
            mean_x = float(xs.mean())
        else:
            mean_x = float(xs[near].mean())

        if mean_x < cx:
            if conf > best_left[0]:
                best_left = (float(conf), mask, mean_x)
        else:
            if conf > best_right[0]:
                best_right = (float(conf), mask, mean_x)

    if best_left[1] is not None:
        left_mask = best_left[1]
        left_conf = best_left[0]

    if best_right[1] is not None:
        right_mask = best_right[1]
        right_conf = best_right[0]

    return left_mask, right_mask, left_conf, right_conf

# ======================================================================
# 24. MASK -> CENTRELINE
# ======================================================================
def mask_to_centreline(mask):
    ys, xs = np.where(mask > 0)

    if len(xs) < MIN_MASK_PIXELS:
        return (np.array([], dtype=np.float32),
                np.array([], dtype=np.float32))

    y_min = int(ys.min())
    y_max = int(ys.max())

    if (y_max - y_min) / H < MIN_VERTICAL_SPAN_RATIO:
        return (np.array([], dtype=np.float32),
                np.array([], dtype=np.float32))

    edges = np.linspace(y_min, y_max + 1, NUM_CENTRELINE_BINS + 1)

    centre_y = []
    centre_x = []

    for i in range(NUM_CENTRELINE_BINS):
        top = int(np.floor(edges[i]))
        bottom = int(np.ceil(edges[i + 1]))
        bottom = min(H, bottom)

        if bottom <= top:
            continue

        local_y, local_x = np.where(mask[top:bottom, :] > 0)

        if len(local_x) < MIN_BIN_PIXELS:
            continue

        centre_y.append(float(np.median(local_y + top)))
        centre_x.append(float(np.median(local_x)))

    centre_y = np.asarray(centre_y, dtype=np.float32)
    centre_x = np.asarray(centre_x, dtype=np.float32)

    if len(centre_x) < MIN_RAW_POINTS:
        return (np.array([], dtype=np.float32),
                np.array([], dtype=np.float32))

    order = np.argsort(centre_y)
    return centre_y[order], centre_x[order]

# ======================================================================
# 25. CLEAN RAW CENTRELINE
# ======================================================================
def clean_centreline(y, x):
    if len(x) < 7:
        return y, x

    keep = np.ones(len(x), dtype=bool)
    threshold = max(28.0, 0.040 * W)

    for i in range(2, len(x) - 2):
        neighbour_median = float(np.median(
            [x[i - 2], x[i - 1], x[i + 1], x[i + 2]]
        ))
        if abs(x[i] - neighbour_median) > threshold:
            keep[i] = False

    if keep.sum() < MIN_RAW_POINTS:
        return y, x

    return y[keep], x[keep]

# ======================================================================
# 26. CENTRELINE -> FIXED DEPTH MEASUREMENT
# ======================================================================
def centreline_to_measurement(centre_y, centre_x):
    measurement = np.full(len(TRACK_Y), np.nan, dtype=np.float32)

    if len(centre_y) < MIN_RAW_POINTS:
        return measurement

    centre_y, centre_x = clean_centreline(centre_y, centre_x)

    if len(centre_y) < 2:
        return measurement

    valid = (TRACK_Y >= centre_y.min()) & (TRACK_Y <= centre_y.max())
    if valid.sum() == 0:
        return measurement

    measurement[valid] = np.interp(
        TRACK_Y[valid], centre_y, centre_x
    )
    return measurement

# ======================================================================
# 27. LOCAL SHAPE REGULARISATION
# ======================================================================
def regularise_shape(values):
    output = np.asarray(values, dtype=np.float32).copy()
    original = output.copy()

    for i in range(1, len(output) - 1):
        if not (np.isfinite(original[i - 1])
                and np.isfinite(original[i])
                and np.isfinite(original[i + 1])):
            continue

        expected = (original[i - 1] + original[i + 1]) / 2.0
        residual = original[i] - expected

        if abs(residual) < NEIGHBOUR_RESIDUAL_PX:
            local_smoothed = (
                0.25 * original[i - 1]
                + 0.50 * original[i]
                + 0.25 * original[i + 1]
            )
            output[i] = (
                (1.0 - NEIGHBOUR_WEIGHT) * original[i]
                + NEIGHBOUR_WEIGHT * local_smoothed
            )

    return output

# ======================================================================
# 28. WHOLE-BOUNDARY ASSOCIATION
# ======================================================================
def association_test(state, measurement):
    if state is None:
        return True, "INITIAL"

    common = np.isfinite(state) & np.isfinite(measurement)

    if common.sum() < ASSOCIATION_MIN_COMMON:
        return False, "LOW_OVERLAP"

    displacement = np.abs(measurement[common] - state[common])
    median = float(np.median(displacement))
    p90 = float(np.percentile(displacement, 90))
    inlier_fraction = float(np.mean(displacement <= ASSOCIATION_INLIER_PX))

    bad = (
        median > ASSOCIATION_MEDIAN_PX
        and (p90 > ASSOCIATION_P90_PX
             or inlier_fraction < ASSOCIATION_MIN_INLIER_FRACTION)
    )

    if bad:
        return False, "OUTLIER"

    return True, "ASSOCIATED"

# ======================================================================
# 29. CANDIDATE TRACK
# ======================================================================
class CandidateTrack:
    def __init__(self):
        self.frames = deque(maxlen=CANDIDATE_REQUIRED_FRAMES)
        self.misses = 0

    def reset(self):
        self.frames.clear()
        self.misses = 0

    def update(self, measurement):
        valid = np.isfinite(measurement)

        if valid.sum() < CANDIDATE_MIN_POINTS:
            self.misses += 1
            if self.misses > CANDIDATE_RESET_AFTER_MISS:
                self.reset()
            return False, None

        self.misses = 0

        if len(self.frames) > 0:
            previous = self.frames[-1]
            common = np.isfinite(previous) & valid

            if common.sum() >= ASSOCIATION_MIN_COMMON:
                displacement = np.abs(measurement[common] - previous[common])
                if np.median(displacement) > CANDIDATE_MAX_MEDIAN_PX:
                    self.reset()

        self.frames.append(measurement.copy())

        if len(self.frames) < CANDIDATE_REQUIRED_FRAMES:
            return False, None

        stack = np.stack(list(self.frames), axis=0)
        consensus = np.full(measurement.shape, np.nan, dtype=np.float32)

        for i in range(measurement.shape[0]):
            vals = stack[:, i]
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                consensus[i] = float(np.median(vals))

        if np.isfinite(consensus).sum() < CANDIDATE_MIN_POINTS:
            return False, None

        return True, consensus

# ======================================================================
# 30. ADAPTIVE PER-DEPTH BOUNDARY TRACKER
# ======================================================================
class AdaptiveDepthBoundaryTracker:
    def __init__(self, name):
        self.name = name
        self.state = np.full(len(TRACK_Y), np.nan, dtype=np.float32)
        self.history = [
            deque(maxlen=HISTORY_LENGTH)
            for _ in range(len(TRACK_Y))
        ]
        self.missing = np.zeros(len(TRACK_Y), dtype=np.int32)
        self.initialised = False
        self.full_missing = 0
        self.candidate = CandidateTrack()
        self.handover_active = False
        self.handover_target = None

    def initialise(self, measurement):
        self.state[:] = np.nan
        valid = np.isfinite(measurement)
        self.state[valid] = measurement[valid]
        self.state = regularise_shape(self.state)
        self.missing[:] = 0

        for i in range(len(TRACK_Y)):
            self.history[i].clear()
            if valid[i]:
                self.history[i].append(float(measurement[i]))

        self.initialised = True
        self.full_missing = 0

    def handover_step(self):
        if not self.handover_active or self.handover_target is None:
            return

        common = np.isfinite(self.state) & np.isfinite(self.handover_target)
        target_only = ~np.isfinite(self.state) & np.isfinite(self.handover_target)

        self.state[target_only] = self.handover_target[target_only]

        if common.sum() == 0:
            return

        delta = self.handover_target[common] - self.state[common]
        step = HANDOVER_ALPHA * delta
        step = np.clip(step, -HANDOVER_MAX_STEP_PX, HANDOVER_MAX_STEP_PX)
        self.state[common] += step
        self.state = regularise_shape(self.state)

        remaining = np.abs(
            self.handover_target[common] - self.state[common]
        )

        if np.median(remaining) <= HANDOVER_COMPLETE_PX:
            self.handover_active = False
            self.handover_target = None
            self.candidate.reset()

    def adaptive_alpha(self, movement, depth_index):
        if movement <= SMALL_MOVE_PX:
            alpha = ALPHA_SMALL
        elif movement <= MEDIUM_MOVE_PX:
            alpha = ALPHA_MEDIUM
        elif movement <= LARGE_MOVE_PX:
            alpha = ALPHA_LARGE
        else:
            alpha = ALPHA_VERY_LARGE

        alpha *= float(DEPTH_RESPONSE[depth_index])
        return float(np.clip(alpha, 0.08, 0.65))

    def update(self, measurement):
        measurement = np.asarray(measurement, dtype=np.float32)
        valid = np.isfinite(measurement)
        valid_count = int(valid.sum())

        if not self.initialised:
            if valid_count >= CANDIDATE_MIN_POINTS:
                self.initialise(measurement)
                return self.state.copy(), "TRACKED", "INITIALISED"
            return None, "UNKNOWN", "NO_INITIAL_TRACK"

        if valid_count < MIN_RAW_POINTS:
            self.full_missing += 1

            if self.handover_active:
                self.handover_step()
                return self.state.copy(), "HANDOVER", "NO_MEASUREMENT"

            if self.full_missing <= FULL_BOUNDARY_HOLD_FRAMES:
                return self.state.copy(), "HELD", "NO_MEASUREMENT"

            return self.state.copy(), "STALE", "LONG_MISSING"

        self.full_missing = 0

        if self.handover_active:
            if self.handover_target is not None:
                candidate_common = np.isfinite(self.handover_target) & valid
                if candidate_common.sum() >= ASSOCIATION_MIN_COMMON:
                    d = np.abs(
                        measurement[candidate_common]
                        - self.handover_target[candidate_common]
                    )
                    if np.median(d) <= CANDIDATE_MAX_MEDIAN_PX:
                        self.handover_target[candidate_common] = (
                            0.70 * self.handover_target[candidate_common]
                            + 0.30 * measurement[candidate_common]
                        )
            self.handover_step()
            return self.state.copy(), "HANDOVER", "CANDIDATE_HANDOVER"

        accepted, association_reason = association_test(
            self.state, measurement
        )

        if not accepted:
            candidate_confirmed, candidate_state = self.candidate.update(
                measurement
            )
            if candidate_confirmed:
                self.handover_target = candidate_state.copy()
                self.handover_active = True
                self.handover_step()
                return self.state.copy(), "HANDOVER", "CANDIDATE_CONFIRMED"
            return self.state.copy(), "REJECTED", association_reason

        self.candidate.reset()
        new_state = self.state.copy()

        for i in range(len(TRACK_Y)):
            if valid[i]:
                observed = float(measurement[i])
                self.missing[i] = 0
                self.history[i].append(observed)

                history_values = np.asarray(
                    self.history[i], dtype=np.float32
                )
                robust_observation = float(np.median(history_values))

                if not np.isfinite(self.state[i]):
                    new_state[i] = robust_observation
                    continue

                previous = float(self.state[i])
                raw_delta = robust_observation - previous
                movement = abs(raw_delta)
                alpha = self.adaptive_alpha(movement, i)

                limited_delta = float(np.clip(
                    raw_delta, -MAX_POINT_STEP_PX, MAX_POINT_STEP_PX
                ))

                filtered = previous + alpha * limited_delta
                filtered = float(np.clip(
                    filtered,
                    observed - MASK_CONSTRAINT_PX,
                    observed + MASK_CONSTRAINT_PX
                ))
                new_state[i] = filtered

            else:
                if np.isfinite(self.state[i]):
                    self.missing[i] += 1
                    if self.missing[i] > POINT_HOLD_FRAMES:
                        new_state[i] = np.nan
                        self.history[i].clear()

        new_state = regularise_shape(new_state)

        for i in np.where(valid)[0]:
            if np.isfinite(new_state[i]):
                new_state[i] = float(np.clip(
                    new_state[i],
                    measurement[i] - MASK_CONSTRAINT_PX,
                    measurement[i] + MASK_CONSTRAINT_PX
                ))

        self.state = new_state
        return self.state.copy(), "TRACKED", association_reason

# ======================================================================
# 31. DISPLAY CONTROL-POINT TRACKER
# ======================================================================
class DisplayControlTracker:
    def __init__(self, name):
        self.name = name
        self.state = np.full(len(TRACK_Y), np.nan, dtype=np.float32)
        self.history = [
            deque(maxlen=DISPLAY_HISTORY) for _ in range(len(TRACK_Y))
        ]
        self.missing = np.zeros(len(TRACK_Y), dtype=np.int32)
        self.initialised = False
        self.full_missing = 0

    def update(self, tracked_state):
        if tracked_state is None:
            self.full_missing += 1
            if self.initialised and self.full_missing <= DISPLAY_FULL_HOLD:
                return self.state.copy(), "HELD"
            return None, "UNKNOWN"

        measurement = np.asarray(tracked_state, dtype=np.float32)
        valid = np.isfinite(measurement)

        if valid.sum() < 3:
            self.full_missing += 1
            if self.initialised and self.full_missing <= DISPLAY_FULL_HOLD:
                return self.state.copy(), "HELD"
            return None, "UNKNOWN"

        self.full_missing = 0

        if not self.initialised:
            self.state = measurement.copy()
            for i in np.where(valid)[0]:
                self.history[i].append(float(measurement[i]))
            self.initialised = True
            return self.state.copy(), "TRACKED"

        new_state = self.state.copy()

        for i in range(len(TRACK_Y)):
            if valid[i]:
                self.missing[i] = 0
                self.history[i].append(float(measurement[i]))
                values = np.asarray(self.history[i], dtype=np.float32)
                target = float(np.median(values))

                if not np.isfinite(self.state[i]):
                    new_state[i] = target
                    continue

                delta = float(target - self.state[i])
                movement = abs(delta)

                if movement <= DISPLAY_SMALL_MOVE_PX:
                    alpha = DISPLAY_ALPHA_SMALL
                elif movement <= DISPLAY_MEDIUM_MOVE_PX:
                    alpha = DISPLAY_ALPHA_MEDIUM
                else:
                    alpha = DISPLAY_ALPHA_LARGE

                alpha *= float(DEPTH_RESPONSE[i])
                alpha = float(np.clip(alpha, 0.10, 0.55))

                delta = float(np.clip(
                    delta, -DISPLAY_MAX_STEP_PX, DISPLAY_MAX_STEP_PX
                ))

                new_state[i] = self.state[i] + alpha * delta
            else:
                if np.isfinite(self.state[i]):
                    self.missing[i] += 1
                    if self.missing[i] > DISPLAY_POINT_HOLD:
                        new_state[i] = np.nan

        new_state = regularise_shape(new_state)
        self.state = new_state
        return self.state.copy(), "TRACKED"

# ======================================================================
# 32. STATE -> PCHIP CURVE
# ======================================================================
def state_to_pchip_curve(state):
    if state is None:
        return None

    state = np.asarray(state, dtype=np.float32)
    valid = np.isfinite(state)

    if valid.sum() < 4:
        return None

    y = TRACK_Y[valid]
    x = state[valid]

    order = np.argsort(y)
    y = y[order]
    x = x[order]

    unique_y, unique_indices = np.unique(y, return_index=True)
    y = unique_y
    x = x[unique_indices]

    if len(y) < 4:
        return None

    top = max(DISPLAY_TOP_Y, float(y.min()))
    bottom = min(DISPLAY_BOTTOM_Y, float(y.max()))

    if bottom <= top:
        return None

    if (bottom - top) < MIN_DISPLAY_SPAN * H:
        return None

    dense_y = np.arange(
        top, bottom + 1, DISPLAY_DENSE_STEP, dtype=np.float32
    )

    if len(dense_y) < 4:
        return None

    try:
        interpolator = PchipInterpolator(y, x, extrapolate=False)
        dense_x = interpolator(dense_y).astype(np.float32)
    except Exception:
        dense_x = np.interp(dense_y, y, x).astype(np.float32)

    finite = np.isfinite(dense_x)
    dense_y = dense_y[finite]
    dense_x = dense_x[finite]

    if len(dense_x) < 4:
        return None

    if len(dense_x) >= 7:
        kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        kernel /= kernel.sum()
        pad = len(kernel) // 2
        padded = np.pad(dense_x, (pad, pad), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
        dense_x = 0.85 * dense_x + 0.15 * smoothed

    dense_x = np.clip(dense_x, 0, W - 1)

    return np.column_stack((dense_x, dense_y)).astype(np.float32)

# ======================================================================
# 33. LONGEST CONTIGUOUS TRUE RUN
# ======================================================================
def longest_true_run(valid):
    best_start = None
    best_end = None
    best_length = 0
    current_start = None

    for i, flag in enumerate(valid):
        if flag:
            if current_start is None:
                current_start = i
        else:
            if current_start is not None:
                length = i - current_start
                if length > best_length:
                    best_length = length
                    best_start = current_start
                    best_end = i
                current_start = None

    if current_start is not None:
        length = len(valid) - current_start
        if length > best_length:
            best_length = length
            best_start = current_start
            best_end = len(valid)

    if best_start is None or best_length == 0:
        return None

    return slice(best_start, best_end)

# ======================================================================
# 34. BUILD EGO-LANE CORRIDOR
# ======================================================================
def build_corridor(semantic_left, semantic_right):
    if semantic_left is None or semantic_right is None:
        return None, None, None

    ly = semantic_left[:, 1]
    lx = semantic_left[:, 0]
    ry = semantic_right[:, 1]
    rx = semantic_right[:, 0]

    top = max(float(ly.min()), float(ry.min()))
    bottom = min(float(ly.max()), float(ry.max()))

    if bottom <= top:
        return None, None, None

    common_y = np.arange(
        top, bottom + 1, DISPLAY_DENSE_STEP, dtype=np.float32
    )

    if len(common_y) < MIN_CORRIDOR_POINTS:
        return None, None, None

    semantic_left_x = np.interp(common_y, ly, lx)
    semantic_right_x = np.interp(common_y, ry, rx)

    physical_left_x = np.minimum(semantic_left_x, semantic_right_x)
    physical_right_x = np.maximum(semantic_left_x, semantic_right_x)

    width = physical_right_x - physical_left_x

    valid = (
        np.isfinite(physical_left_x)
        & np.isfinite(physical_right_x)
        & (width >= MIN_CORRIDOR_WIDTH_PX)
    )

    run = longest_true_run(valid)
    if run is None:
        return None, None, None

    common_y = common_y[run]
    physical_left_x = physical_left_x[run]
    physical_right_x = physical_right_x[run]

    if len(common_y) < MIN_CORRIDOR_POINTS:
        return None, None, None

    physical_left = np.column_stack(
        (physical_left_x, common_y)
    ).astype(np.float32)

    physical_right = np.column_stack(
        (physical_right_x, common_y)
    ).astype(np.float32)

    polygon = np.vstack(
        (physical_left, physical_right[::-1])
    ).astype(np.int32)

    return physical_left, physical_right, polygon

# ======================================================================
# 35. DRAW CORRIDOR
# ======================================================================
def draw_corridor(frame, left_curve, right_curve, polygon):
    output = frame.copy()

    if left_curve is None or right_curve is None or polygon is None:
        return output

    overlay = output.copy()
    cv2.fillPoly(overlay, [polygon], (0, 220, 0))
    output = cv2.addWeighted(
        overlay, LANE_FILL_ALPHA,
        output, 1.0 - LANE_FILL_ALPHA, 0
    )

    for curve in (left_curve, right_curve):
        pts = curve.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(
            output, [pts], False, (0, 80, 0),
            BOUNDARY_THICKNESS + 3, cv2.LINE_AA
        )
        cv2.polylines(
            output, [pts], False, (60, 255, 80),
            BOUNDARY_THICKNESS, cv2.LINE_AA
        )

    return output

# ======================================================================
# 36. OPTIONAL DEBUG CONTROL POINTS
# ======================================================================
def draw_control_points(frame, state, colour):
    if state is None:
        return

    for y, x in zip(TRACK_Y, state):
        if np.isfinite(x):
            cv2.circle(
                frame, (int(x), int(y)), 4, colour, -1, cv2.LINE_AA
            )

# ======================================================================
# 37. SAMPLE CURVE FOR MOTION METRIC
# ======================================================================
def sample_curve(curve, y_value):
    if curve is None:
        return np.nan

    y = curve[:, 1]
    x = curve[:, 0]

    if y_value < y.min() or y_value > y.max():
        return np.nan

    return float(np.interp(y_value, y, x))

# ======================================================================
# 38. SWAP GUARD
# ======================================================================
def swap_guard(left_meas, right_meas, prev_left_state, prev_right_state):
    if not ENABLE_SWAP_GUARD:
        return left_meas, right_meas

    if prev_left_state is None or prev_right_state is None:
        return left_meas, right_meas

    lm_valid = np.isfinite(left_meas)
    rm_valid = np.isfinite(right_meas)

    if lm_valid.sum() < SWAP_GUARD_MIN_POINTS:
        return left_meas, right_meas
    if rm_valid.sum() < SWAP_GUARD_MIN_POINTS:
        return left_meas, right_meas

    left_med = float(np.nanmedian(left_meas))
    right_med = float(np.nanmedian(right_meas))

    prev_left_med = float(np.nanmedian(prev_left_state))
    prev_right_med = float(np.nanmedian(prev_right_state))

    d_keep = (
        abs(left_med - prev_left_med)
        + abs(right_med - prev_right_med)
    )

    d_swap = (
        abs(left_med - prev_right_med)
        + abs(right_med - prev_left_med)
    )

    if d_swap < d_keep * 0.6:
        return right_meas.copy(), left_meas.copy()

    return left_meas, right_meas

LAST_MODEL_SEEN = (False, False)   # set by every _process(): (left, right) = did the model itself find each ego-lane boundary


def _process(frame):
    """Steps A-I of V15.3's main loop. Returns (physical_left, physical_right, polygon) or (None, None, None)."""
    global result, LAST_MODEL_SEEN
    result = _model.predict(frame, imgsz=IMGSZ, conf=MODEL_CONF, device=DEVICE, verbose=False)[0]

    # ----------------------------------------------------------------
    # B. MASK EXTRACTION
    # ----------------------------------------------------------------
    (left_mask, right_mask,
     left_conf, right_conf) = extract_masks(result, frame)

    # ----------------------------------------------------------------
    # C. MASK CENTRELINES
    # ----------------------------------------------------------------
    left_raw_y, left_raw_x = mask_to_centreline(left_mask)
    right_raw_y, right_raw_x = mask_to_centreline(right_mask)

    # ----------------------------------------------------------------
    # D. FIXED DEPTH MEASUREMENTS (from YOLO)
    # ----------------------------------------------------------------
    left_measurement = centreline_to_measurement(
        left_raw_y, left_raw_x
    )
    right_measurement = centreline_to_measurement(
        right_raw_y, right_raw_x
    )

    # ----------------------------------------------------------------
    # E. SWAP GUARD (applies to YOLO-derived measurements only)
    # ----------------------------------------------------------------
    prev_left_state = None
    prev_right_state = None
    if left_tracker.initialised:
        prev_left_state = left_tracker.state.copy()
    if right_tracker.initialised:
        prev_right_state = right_tracker.state.copy()

    left_measurement, right_measurement = swap_guard(
        left_measurement, right_measurement,
        prev_left_state, prev_right_state
    )

    # ----------------------------------------------------------------
    # E2. HOUGH FALLBACK (V15.3)
    #     Only substitute when YOLO measurement is too weak.
    # ----------------------------------------------------------------
    yolo_left_n = int(np.isfinite(left_measurement).sum())
    yolo_right_n = int(np.isfinite(right_measurement).sum())
    # did the MODEL itself see both lane lines in this frame? (the Hough fallback below can invent lines on unmarked roads)
    LAST_MODEL_SEEN = (yolo_left_n >= MIN_RAW_POINTS, yolo_right_n >= MIN_RAW_POINTS)

    left_source = "YOLO"
    right_source = "YOLO"

    if ENABLE_HOUGH_FALLBACK:
        need_left = yolo_left_n < MIN_RAW_POINTS
        need_right = yolo_right_n < MIN_RAW_POINTS

        if need_left or need_right:
            hough_mask = classical_lane_mask_for_hough(frame)

            if need_left:
                h_meas, h_n = hough_lane_measurement(
                    hough_mask, "left", prev_left_state
                )
                if h_meas is not None:
                    left_measurement = h_meas
                    left_source = "HOUGH"
                else:
                    left_source = "NONE"

            if need_right:
                h_meas, h_n = hough_lane_measurement(
                    hough_mask, "right", prev_right_state
                )
                if h_meas is not None:
                    right_measurement = h_meas
                    right_source = "HOUGH"
                else:
                    right_source = "NONE"

    # ----------------------------------------------------------------
    # F. ADAPTIVE PER-DEPTH INTERNAL TRACKING
    # ----------------------------------------------------------------
    (left_state, left_status, left_reason) = left_tracker.update(
        left_measurement
    )
    (right_state, right_status, right_reason) = right_tracker.update(
        right_measurement
    )

    # ----------------------------------------------------------------
    # G. DISPLAY CONTROL POINTS
    # ----------------------------------------------------------------
    left_display_state, left_display_status = left_display_tracker.update(
        left_state
    )
    right_display_state, right_display_status = right_display_tracker.update(
        right_state
    )

    # ----------------------------------------------------------------
    # H. PCHIP CURVES
    # ----------------------------------------------------------------
    semantic_left_curve = state_to_pchip_curve(left_display_state)
    semantic_right_curve = state_to_pchip_curve(right_display_state)

    # ----------------------------------------------------------------
    # I. BUILD EGO-LANE CORRIDOR
    # ----------------------------------------------------------------
    (physical_left, physical_right, polygon) = build_corridor(
        semantic_left_curve, semantic_right_curve
    )

    corridor_valid = polygon is not None
    return physical_left, physical_right, polygon


def lane_polygon(frame):
    """Run V15.3 once per distinct frame (cached) and return the ego-lane polygon (or None)."""
    key = (frame.shape, zlib.adler32(np.ascontiguousarray(frame[::24, ::24]).tobytes()))
    if _S.get('key') == key:
        return _S['out']
    if W is None or (frame.shape[1], frame.shape[0]) != (W, H):
        _setup(frame.shape[1], frame.shape[0])
    out = _process(frame)
    _S['key'], _S['out'] = key, out
    return out



def corridor_x_at(pl, pr, y):
    """Left/right corridor edge x at image row y. Inside the drawn band: interpolation. Up to EXTRAP*H above/below it:
    straight-line extension along the edge's own slope. Otherwise (None, None)."""
    ext = EXTRAP * H
    def x_at(c):
        yy, xx = c[:, 1], c[:, 0]
        if yy.min() <= y <= yy.max():
            return float(np.interp(y, yy, xx))
        if y < yy.min() - ext or y > yy.max() + ext:
            return None
        k = max(3, len(yy) // 4)
        sel = slice(0, k) if y < yy.min() else slice(len(yy) - k, None)
        if np.ptp(yy[sel]) < 1e-3:
            return None
        m, b = np.polyfit(yy[sel], xx[sel], 1)
        return float(m * y + b)
    return x_at(pl), x_at(pr)


def extend_edges(pl, pr, frac=None):
    """For DRAWING the corridor longer: add points above the fitted band, each edge continued along its own slope for
    frac*H rows (never more than EXTRAP*H, and stopped where the two edges would meet). Does not change the lane
    measurements or the in-lane tests."""
    frac = DRAW_EXTEND if frac is None else frac
    frac = min(float(frac), EXTRAP)
    if frac == 0 or pl is None or pr is None:
        return pl, pr
    pl = pl[np.argsort(pl[:, 1])]; pr = pr[np.argsort(pr[:, 1])]
    if frac < 0:
        # NEGATIVE = draw the corridor SHORTER: cut this fraction (0..0.6) of the band's length off the far (top) end.
        # Drawing only; the lane measurements and in-lane tests still use the full fitted band.
        cut = min(-frac, 0.6)
        y0 = max(float(pl[0, 1]), float(pr[0, 1])); y1 = min(float(pl[-1, 1]), float(pr[-1, 1]))
        if y1 - y0 < 20:
            return pl, pr
        yc = y0 + cut * (y1 - y0)
        out = []
        for e in (pl, pr):
            keep = e[e[:, 1] > yc]
            xc = float(np.interp(yc, e[:, 1], e[:, 0]))
            out.append(np.vstack(([[xc, yc]], keep)) if len(keep) else e)
        return out[0], out[1]
    ytop = min(float(pl[0, 1]), float(pr[0, 1]))
    el, er = [], []
    for y in np.linspace(ytop - frac * H, ytop, 6)[:-1]:
        xl, xr = corridor_x_at(pl, pr, float(y))
        if xl is None or xr is None or xr - xl < 6:
            continue
        el.append((xl, y)); er.append((xr, y))
    if not el:
        return pl, pr
    return np.vstack((np.array(el), pl)), np.vstack((np.array(er), pr))


_CALLS = {'n': 0}

def in_lane(frame, box):
    pl, pr, poly = lane_polygon(frame)
    x1, y1, x2, y2 = box
    verdict = None
    if pl is not None and pr is not None:
        y = float(y2)
        xl, xr = corridor_x_at(pl, pr, y)
        if xl is not None and xr is not None and xr > xl:
            ov = max(0.0, min(x2, xr) - max(x1, xl)) / max(1.0, x2 - x1)
            verdict = ov >= OVERLAP
        # box outside the tracked depth range (too far / too near): lane unknown there -> None (counted inside)
    if DEBUG:
        _CALLS['n'] += 1
        if _CALLS['n'] % 30 == 1:
            dbg = draw_corridor(frame, pl, pr, poly)
            cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 200, 0) if verdict else ((0, 0, 255) if verdict is False else (180, 180, 180)), 2)
            os.makedirs(DEBUG, exist_ok=True)
            cv2.imwrite(os.path.join(DEBUG, f'lane_debug_{_CALLS["n"]:05d}.jpg'), dbg)
    return verdict
