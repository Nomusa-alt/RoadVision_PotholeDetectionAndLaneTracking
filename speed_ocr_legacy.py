"""Find the burned-in speed text in a dashcam video by itself, then read it once per second.
Handles km/h and mph (mph is converted to km/h).
  python auto_speed.py VIDEO.mp4 --find            # only show where it found the speed text
  python auto_speed.py VIDEO.mp4 --out speed.csv   # find + read the whole clip
  python auto_speed.py VIDEO.mp4 --roi X0 Y0 X1 Y1 # skip the search, use your own box
"""
import argparse, csv, re
import cv2, numpy as np, pytesseract
import os
if os.environ.get('TESSERACT_CMD'):
    pytesseract.pytesseract.tesseract_cmd = os.environ['TESSERACT_CMD']     # Windows: path to tesseract.exe

UNIT = re.compile(r'(\d{1,3})\s*(K\s*M\s*[/I|1]?\s*H|KPH|M\s*P\s*H)', re.I)
WL = '0123456789KMHPIkmhpi/'
MPH_TO_KMH = 1.609344

def unit_of(s):
    s = s.upper().replace(' ', '')
    return 'mph' if 'MPH' in s else 'kmh'

def ocr_img(gray_mask, psm=7):
    m = cv2.copyMakeBorder(255 - gray_mask, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
    try: return pytesseract.image_to_string(m, config=f'--psm {psm} -c tessedit_char_whitelist={WL}', timeout=10).strip()
    except Exception: return ''

def read_mask(mask):
    """OCR a text mask. Returns (value, unit) or None.
    Punctuation (a comma, colon, full stop) is much shorter than a digit, so the number is only the digits
    that sit between the last punctuation mark and the unit. That stops '...12.8V,5KM/H' reading as 85."""
    m = cv2.copyMakeBorder(255 - mask, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
    try: rows = [r.split() for r in pytesseract.image_to_boxes(m, config=f'--psm 7 -c tessedit_char_whitelist={WL}', timeout=10).splitlines()]
    except Exception: return None
    ch = [(r[0], int(r[1]), int(r[3])) for r in rows if len(r) >= 6]
    if not ch: return None
    txt = ''.join(c[0] for c in ch).upper()
    mt = UNIT.search(txt)
    if not mt: return None
    k_left = ch[mt.start(2)][1]
    n, _, st, _ = cv2.connectedComponentsWithStats(((255 - m) > 0).astype(np.uint8), connectivity=8)
    comps = [(st[i, 0], st[i, 0] + st[i, 2], st[i, 3], st[i, 4]) for i in range(1, n)]
    if not comps: return None
    hmax = float(np.percentile([c[2] for c in comps], 90))
    punct_right = -1
    for x0, x1, h, area in comps:
        if h < 0.55 * hmax and area >= (0.15 * hmax) ** 2 and x1 <= k_left + 2: punct_right = max(punct_right, x1)
    idx = [j for j in range(mt.start(1), mt.end(1))
           if (ch[j][1] + ch[j][2]) / 2 > punct_right and ch[j][2] <= k_left + 4]
    # keep only digits that touch each other and the unit: a separate digit far to the left
    # (a counter or another stamp on the same line) must not be glued onto the speed
    keep, nxt_left = [], k_left
    for j in reversed(idx):
        if nxt_left - ch[j][2] > 1.2 * hmax: break
        keep.append(j); nxt_left = ch[j][1]
    digits = ''.join(txt[j] for j in reversed(keep))
    if not digits or int(digits) > 300: return None
    return int(digits), unit_of(mt.group(2))

def read_box(frame, box, scales=(4, 6), thrs=(130, 170, 200, 230)):
    """OCR one box; vote across scales/thresholds. returns (value, unit) or (None, None)"""
    x0, y0, x1, y1 = box
    crop = frame[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0: return None, None
    votes = []
    for sc in scales:
        z = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        g = z.min(axis=2)
        masks = [(g > th).astype(np.uint8) * 255 for th in thrs]
        masks.append(cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        masks.append((g > max(120, 0.85 * np.percentile(g, 99))).astype(np.uint8) * 255)
        for mk in masks:
            r = read_mask(mk)
            if r: votes.append(r)
    if not votes: return None, None
    return max(set(votes), key=votes.count)

def text_lines(frame):
    """boxes of bright, wide, short blobs = lines of text"""
    g = frame.min(axis=2)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    m = ((th > 40) & (g > 150)).astype(np.uint8) * 255          # small, bright and brighter than its surroundings
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if 6 <= h <= 60 and w >= 30 and w / h >= 2.2: out.append((x, y, w, h))
    return out

def match_in(crop, thr=110, modes=('local', 'hi', 'otsu', 'fixed')):
    """OCR a crop char by char. Returns (value, unit, x0, x1) in crop pixels for '<digits><unit>', else None.
    Only digits that touch the unit (no gap) count, so neighbouring text such as '12.8V,' is ignored."""
    sc = float(np.clip(44.0 / max(crop.shape[0], 1), 2, 7))
    z = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    cfg = f'--psm 7 -c tessedit_char_whitelist={WL}'
    for mode in modes:
        gz = z.min(axis=2)
        if mode == 'local':
            k = max(5, int(crop.shape[0] * sc * 0.25)) | 1
            tz = cv2.morphologyEx(gz, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
            bw = (tz > max(25, 0.35 * tz.max())).astype(np.uint8) * 255
        elif mode == 'hi': bw = (gz > max(120, 0.85 * np.percentile(gz, 99))).astype(np.uint8) * 255
        elif mode == 'otsu': bw = cv2.threshold(gz, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        else: bw = (gz > thr).astype(np.uint8) * 255
        m = cv2.copyMakeBorder(255 - bw, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
        try: rows = [r.split() for r in pytesseract.image_to_boxes(m, config=cfg, timeout=10).splitlines()]
        except Exception: rows = []
        if UNIT.search(''.join(r[0] for r in rows if len(r) >= 6).upper()): break
    rows = rows
    ch = [(r[0], int(r[1]), int(r[3])) for r in rows if len(r) >= 6]      # char, left, right
    s = ''.join(c[0] for c in ch).upper()
    mt = UNIT.search(s)
    if not mt: return None
    # digit chars that sit directly before the unit
    i_unit = mt.start(2)
    ds = [i for i in range(mt.start(1), mt.end(1))]
    gap = 0.9 * (ch[ds[0]][2] - ch[ds[0]][1]) * 1.0 + 2
    for a, b in zip(ds[:-1], ds[1:]):
        if ch[b][1] - ch[a][2] > 0.8 * max(ch[a][2] - ch[a][1], 8) * 1.2: return None
    if i_unit < len(ch) and ds and ch[i_unit][1] - ch[ds[-1]][2] > 1.6 * max(ch[ds[-1]][2] - ch[ds[-1]][1], 8): return None
    x0 = (ch[ds[0]][1] - 15) / sc; x1 = (ch[min(mt.end(2), len(ch)) - 1][2] - 15) / sc
    return int(mt.group(1)), unit_of(mt.group(2)), x0, x1

def search_frame(frame):
    """find boxes in this frame whose text looks like '<digits> km/h|mph'"""
    H, W = frame.shape[:2]; hits = []
    for (x, y, w, h) in text_lines(frame):
        y0, y1 = max(0, y - 3), min(H, y + h + 3)
        wins = [((max(0, x - 3), min(W, x + w + 3)), ('local', 'hi', 'otsu', 'fixed'))]
        if w > 7 * h:                                             # long line: also slide windows along it
            for k in (6.5,):
                ww = int(h * k); st = max(6, int(h * 2.2))
                for xs in range(x - 3, x + w - ww + st, st): wins.append(((max(0, xs), min(W, xs + ww)), ('local', 'hi')))
        for (xa, xb), md in wins:
            xb = min(W, xb)
            if xb - xa < 20: continue
            r = match_in(frame[y0:y1, xa:xb], modes=md)
            if r:
                v, u, a0, a1 = r
                hits.append(((int(xa + a0) - 3, y0, int(xa + a1) + 4, y1), v, u))
    return hits

def find_speed_box(cap, n, samples=8, verbose=True):
    allh = []
    for k in np.linspace(n * 0.05, n * 0.95, samples).astype(int):
        if len({h[3] for h in allh}) >= 4 and len(allh) >= 6: break
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, f = cap.read()
        if not ok: continue
        for box, v, u in search_frame(f): allh.append((box, v, u, int(k)))
    if not allh: return None
    # cluster by box centre (windows overlap, so be generous), pick the busiest cluster
    cl = []
    for h in allh:
        cx, cy = (h[0][0] + h[0][2]) / 2, (h[0][1] + h[0][3]) / 2
        for c in cl:
            if abs(c['cx'] - cx) < 25 and abs(c['cy'] - cy) < 8: c['hits'].append(h); break
        else: cl.append({'cx': cx, 'cy': cy, 'hits': [h]})
    def score(c):
        frames = len({h[3] for h in c['hits']}); vals = len({h[1] for h in c['hits']})
        return frames * 2 + min(vals, 5)          # seen in many frames, and the number changes
    best = max(cl, key=score)
    units = [h[2] for h in best['hits']]; unit = max(set(units), key=units.count)
    xs0 = int(np.min([h[0][0] for h in best['hits']])); xs1 = int(np.max([h[0][2] for h in best['hits']]))
    y0 = int(np.median([h[0][1] for h in best['hits']])); y1 = int(np.median([h[0][3] for h in best['hits']]))
    if verbose:
        print(f'found speed text near x={xs0}-{xs1}, y={y0}-{y1}, unit={unit}, '
              f'seen in {len({h[3] for h in best["hits"]})} of {samples} sampled frames, values seen: '
              f'{sorted({h[1] for h in best["hits"]})}')
    hh = y1 - y0                                                 # leave room: numbers get wider (9 -> 100)
    return (max(0, xs0 - int(0.8 * hh)), max(0, y0 - 2), xs1 + int(0.6 * hh), y1 + 2), unit

def _pass(vals, rel, floor):
    out = []
    for i, v in enumerate(vals):
        if v is None: out.append(None); continue
        prev = next((out[j] for j in range(i - 1, max(-1, i - 3), -1) if out[j] is not None), None)   # already-cleaned values behind
        nxt = next((vals[j] for j in range(i + 1, min(len(vals), i + 3)) if vals[j] is not None), None)
        if prev is not None and nxt is not None and abs(prev - nxt) <= max(10, 0.4 * max(prev, nxt)):
            pred = (prev + nxt) / 2
            if abs(v - pred) > max(floor, rel * pred): v = None
        out.append(v)
    return out

def clean(vals):
    """Drop readings that disagree with their neighbours (speed changes smoothly, a misread digit does not):
    a loose pass removes gross errors, then a tight pass catches smaller ones such as 59 read as 50."""
    return _pass(_pass(vals, 0.25, 6), 0.10, 6)

def fill_gaps(vals, max_gap=3):
    """interpolate short gaps between two good readings; leave long gaps empty (do not invent speed)"""
    out = list(vals); i = 0
    while i < len(out):
        if out[i] is None:
            j = i
            while j < len(out) and out[j] is None: j += 1
            if i > 0 and j < len(out) and (j - i) <= max_gap:
                for k in range(i, j): out[k] = out[i - 1] + (out[j] - out[i - 1]) * (k - i + 1) / (j - i + 1)
            i = j
        else: i += 1
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('--out', default='speed.csv')
    ap.add_argument('--every', type=float, default=1.0); ap.add_argument('--find', action='store_true')
    ap.add_argument('--roi', nargs=4, type=int); ap.add_argument('--unit', choices=['kmh', 'mph'])
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print('video size', int(cap.get(3)), 'x', int(cap.get(4)), '| fps', round(fps, 1), '| frames', n)
    if a.roi: box, unit = tuple(a.roi), a.unit
    else:
        r = find_speed_box(cap, n)
        if r is None: print('could not find any "<number> km/h" or "mph" text. Try --roi X0 Y0 X1 Y1'); raise SystemExit(1)
        box, unit = r
    if a.find: print('ROI to reuse:', *box); raise SystemExit
    step = max(1, int(a.every * fps)); T, V, U = [], [], []
    for k in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read()
        if not ok: break
        v, u = read_box(f, box); T.append(k / fps); V.append(v); U.append(u)
    units = [u for u in U if u]; unit = unit or (max(set(units), key=units.count) if units else 'kmh')
    good = clean(V); filled = fill_gaps(good)
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['time_s', 'shown_value', 'unit', 'speed_kmh'])
        for t, v, g in zip(T, V, filled):
            kmh = (g * MPH_TO_KMH if unit == 'mph' else g) if g is not None else ''
            w.writerow([f'{t:.1f}', v if v is not None else '', unit, round(kmh, 1) if kmh != '' else ''])
    print(len(T), 'rows | unit:', unit, '| unreadable:', sum(v is None for v in V), '| rejected as misreads:', sum(g is None for g in good) - sum(v is None for v in V), '| still empty:', sum(g is None for g in filled))
    print('saved', a.out)


def find_speed_box_static(cap, n, samples=12, verbose=True):
    """Second way to find the speed stamp: text that stays in the SAME place while the road changes.
    Bright text-like pixels are counted over many frames; the places that are text-like in at least half
    of them (the 'km/h' part, the digit area) are the overlay. Every candidate is then checked by really
    reading it in several frames - only a box that reads '<number> km/h' in most of them is accepted."""
    acc, H, W = None, 0, 0
    idx = np.linspace(n * 0.04, n * 0.96, samples).astype(int)
    for k in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, f = cap.read()
        if not ok: continue
        g = f.min(axis=2)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        m = ((th > 40) & (g > 150)).astype(np.uint8)
        acc = m.astype(np.int16) if acc is None else acc + m
        H, W = m.shape
    if acc is None: return None
    pers0 = (acc >= max(3, samples // 2)).astype(np.uint8) * 255
    cands = []
    for kx in (41, 15):                                       # wide merge first, then a tighter one (separates neighbouring stamps)
        pers = cv2.dilate(pers0, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 9)))
        cs, _ = cv2.findContours(pers, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if 10 <= h <= 90 and w >= 40 and w / h >= 2.0:
                cands.append((int(acc[y:y + h, x:x + w].sum()), x, y, w, h))
    cands.sort(reverse=True)
    probe = np.linspace(n * 0.08, n * 0.92, 6).astype(int)
    best, seen = None, set()
    for mass, x, y, w, h in cands[:12]:
        hh = h - 8                                            # remove the dilation margin
        box = (max(0, int(x - 1.0 * hh)), max(0, y - 2), min(W, int(x + w + 0.6 * hh)), min(H, y + h + 2))
        if box in seen: continue
        seen.add(box)
        good, vals, units = 0, [], []
        for k in probe:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, f = cap.read()
            if not ok: continue
            v, u = read_box(f, box, scales=(4,), thrs=(130, 200))
            if v is not None: good += 1; vals.append(v); units.append(u)
        if verbose: print(f'  static candidate x={box[0]}-{box[2]} y={box[1]}-{box[3]}: reads {good}/{len(probe)} {vals}')
        width = box[2] - box[0]
        if good >= 4 and (best is None or good > best[0] or (good == best[0] and width < best[3])):
            best = (good, box, max(set(units), key=units.count), width)
        if best and best[0] == len(probe): break
    if best is None: return None
    if verbose: print(f'found speed text (static overlay) at {best[1]}, unit={best[2]}, read in {best[0]} of {len(probe)} test frames')
    return best[1], best[2]
