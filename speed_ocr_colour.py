"""Reader for a COLOURED speed stamp (bright yellow / orange digits, e.g. the 'Km/h' overlay of a phone speedometer app).

Why it exists: the general readers (speed_ocr_legacy, speed_ocr_v3_core) were built for white stamps. On a thin italic yellow font they
found no stamp, and with the box given by hand they read 10 km/h as 0 or 7, which would silence the warnings. This reader
  1. keeps only the bright yellow/orange pixels (HSV),
  2. cuts the mask into digits at the empty columns between them (two touching italic digits are cut at the thinnest column),
  3. calls a narrow stroke a '1' (a '1' is less than 0.3 of a digit's height wide; Tesseract misses it in this font),
  4. reads every other digit with Tesseract in single-word mode on several thicknesses of the glyph and takes the majority,
and gives up (None) unless every digit has a clear majority (at least 5 of 8 votes and 3 more than the runner-up). White stamps contain no yellow pixels, so they never reach this reader.
The unit (km/h or mph) is read from the white text to the right of the digits.
"""
import copy
from pathlib import Path
import cv2
import numpy as np

try:
    import pytesseract
except Exception:                                      # pragma: no cover
    pytesseract = None

SEED_PATH = Path(__file__).with_name('font_bank_phone_kmh.npz')     # digit shapes of the phone speedometer overlay (built by build_font_bank.py)
HSV_LO, HSV_HI = (10, 90, 140), (40, 255, 255)
MIN_PIXELS = 120                                       # fewer yellow pixels in the box than this: not a coloured stamp


def colour_mask(roi_bgr):
    return cv2.inRange(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV), HSV_LO, HSV_HI)


def has_colour_stamp(roi_bgr):
    return int((colour_mask(roi_bgr) > 0).sum()) >= MIN_PIXELS


def _segments(m, min_w=3):
    cols = (m > 0).sum(0) > 0
    segs, s = [], None
    for x, c in enumerate(cols):
        if c and s is None:
            s = x
        if not c and s is not None:
            if x - s >= min_w:
                segs.append((s, x))
            s = None
    if s is not None and len(cols) - s >= min_w:
        segs.append((s, len(cols)))
    return segs


def _one_digit(glyph, thick, psm):
    g = cv2.resize(glyph, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (0, 0), 2)
    g = cv2.threshold(g, 100, 255, cv2.THRESH_BINARY)[1]
    if thick:
        g = cv2.dilate(g, np.ones((thick, thick), np.uint8))
    img = cv2.copyMakeBorder(255 - g, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    t = pytesseract.image_to_string(img, config=f'--psm {psm} -c tessedit_char_whitelist=0123456789').strip()
    return t[:1] if t else ''


def _glyphs(roi_bgr):
    """-> list of (mask crop, width/height) for the digits in the box, left to right, or None if the box cannot be cut into digits."""
    m = colour_mask(roi_bgr)
    if int((m > 0).sum()) < MIN_PIXELS:
        return None
    rows = np.where((m > 0).sum(1) > 0)[0]
    if len(rows) == 0:
        return None
    h = max(float(rows.max() - rows.min() + 1), 0.75 * roi_bgr.shape[0])      # digit height: the box was cut around the digits, so a glyph found shorter than that is damaged
    colsum = (m > 0).sum(0)
    spans = []
    for a, b in _segments(m):
        w = b - a
        if 0.80 < w / h <= 1.60:                        # two italic digits that touch: cut at the thinnest column in the middle part
            lo, hi = a + int(0.30 * w), a + int(0.70 * w)
            cut = lo + int(np.argmin(colsum[lo:hi + 1]))
            spans += [(a, cut), (cut, b)]
        elif w / h > 1.60:
            return None
        else:
            spans.append((a, b))
    if not spans or len(spans) > 3:
        return None
    return [(m[:, max(0, a - 2):b + 2], (b - a) / h) for a, b in spans]


def _vote(glyph):
    """Tesseract digit and its vote count / margin, or (None, 0): the majority of 8 readings on 4 thicknesses and 2 modes."""
    votes = {}
    for thick in (0, 3, 5, 7):
        for psm in (8, 13):
            d = _one_digit(glyph, thick, psm)
            if d:
                votes[d] = votes.get(d, 0) + 1
    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    best, second = ranked[0][1], (ranked[1][1] if len(ranked) > 1 else 0)
    if best < 5 or best - second < 3:                    # a clear majority, or no reading (a wrong number is worse than none)
        return None
    return ranked[0][0]


def _feature(glyph):
    g = cv2.resize(glyph, (24, 40), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return g / n if n > 0 else g


def load_seed(path=None):
    """Digit templates shipped with the app (digit -> list of features), or {} if the file is missing."""
    path = Path(path) if path else SEED_PATH
    if not path.exists():
        return {}
    z = np.load(str(path))
    out = {}
    for k in z.files:
        out.setdefault(k[1:2], []).append(z[k])
    return out


def read_digits(roi_bgr):
    """-> integer, or None. `roi_bgr`: the box around the stamp (digits and unit). One frame on its own, no learning."""
    return read_series([roi_bgr], learn=False, seed=False)[0]


def read_series(rois, learn=True, min_score=0.80, min_margin=0.08, seed=True):
    """Read a list of boxes (one per sampled frame). Pass 1 reads every digit by Tesseract vote; a digit with a clear majority is also kept
    as a template of THIS stamp's font. Pass 2 reads the digits Tesseract could not decide by comparing them with those templates (normalised
    correlation; the best digit must score at least `min_score` and beat the next digit by `min_margin`). A digit with no template, or no
    clear match, stays unread. -> list of int / None."""
    if pytesseract is None:
        return [None] * len(rois)
    parsed = []
    sd = seed if isinstance(seed, dict) else (load_seed() if seed else {})
    bank = copy.deepcopy(sd)
    for roi in rois:
        gl = _glyphs(roi)
        if gl is None:
            parsed.append(None)
            continue
        row = []
        for g, ratio in gl:
            if ratio <= 0.30:
                row.append(('1', _feature(g)))                  # a narrow stroke is a '1' (Tesseract misses it in this font)
                bank.setdefault('1', []).append(row[-1][1])
                continue
            d = _vote(g)
            f = _feature(g)
            row.append((d, f))
            if d is not None:
                bank.setdefault(d, []).append(f)
        parsed.append(row)
    out = []
    for row in parsed:
        if row is None:
            out.append(None)
            continue
        txt = ''
        for d, f in row:
            if d is None and learn and bank:
                scores = sorted(((max(float((f * t).sum()) for t in ts), k) for k, ts in bank.items()), reverse=True)
                if scores[0][0] >= min_score and (len(scores) == 1 or scores[0][0] - scores[1][0] >= min_margin):
                    d = scores[0][1]
            if d is None:
                txt = ''
                break
            txt += d
        out.append(int(txt) if txt and len(txt) <= 3 else None)
    return out


def read_unit(roi_bgr):
    """'kmh' / 'mph' / None, from the light-coloured text to the right of the yellow digits."""
    if pytesseract is None:
        return None
    m = colour_mask(roi_bgr)
    cols = np.where((m > 0).sum(0) > 0)[0]
    if len(cols) == 0:
        return None
    right = roi_bgr[:, min(roi_bgr.shape[1] - 1, cols.max() + 3):]
    if right.shape[1] < 20:
        return None
    gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = 255 - bw
    img = cv2.copyMakeBorder(255 - cv2.resize(bw, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    t = pytesseract.image_to_string(img, config='--psm 7').lower()
    if '/' in t or 'km' in t:
        return 'kmh'
    if 'mph' in t or 'p' in t:
        return 'mph'
    return None


def find_boxes(cap, count, n=12):
    """Candidate boxes for a persistent yellow/orange stamp: pixels that are yellow in at least half of `n` sampled frames, in the top or
    bottom third of the picture, as compact blobs (a wide thin blob is a progress bar or a road line, not digits).
    Returns a list of (box, None), largest blob first, each box widened to the right to include the unit text. The caller must check
    that digits can really be read in a box: a phone player's yellow progress bar is also persistent and can be larger than the digits."""
    H, W = int(cap.get(4)), int(cap.get(3))
    acc, k = None, 0
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * count / n))
        ok, fr = cap.read()
        if not ok:
            continue
        m = (colour_mask(fr) > 0).astype(np.uint8)
        acc = m.astype(np.int32) if acc is None else acc + m
        k += 1
    if not k:
        return None
    # digits change from frame to frame, so use a loose test: yellow in at least half the frames
    persist = (acc >= max(2, int(0.5 * k))).astype(np.uint8)
    band = np.zeros_like(persist)
    band[:int(H * 0.33)] = 1; band[int(H * 0.67):] = 1
    persist *= band
    persist = cv2.dilate(persist, np.ones((9, 25), np.uint8))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(persist)
    cands = []
    for j in range(1, n_lab):
        x, y, w, h, area = stats[j]
        if area < 400 or h < 14 or w > 3.5 * h:
            continue
        cands.append((area, x, y, w, h))
    out = []
    for area, x, y, w, h in sorted(cands, reverse=True)[:4]:
        x0, y0 = max(0, x), max(0, y - 6)
        x1, y1 = min(W, x + w + int(2.2 * h)), min(H, y + h + 6)      # room for the unit text on the right
        out.append(((int(x0), int(y0), int(x1), int(y1)), None))
    return out


def find_box(cap, count, n=12):
    """First candidate of find_boxes, or None (kept for callers that want one box)."""
    c = find_boxes(cap, count, n)
    return c[0] if c else None
