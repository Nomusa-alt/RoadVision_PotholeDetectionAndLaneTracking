"""Hybrid automatic dashcam speed OCR V4.

Auto ROI: V3 multi-frame overlay search, with legacy text search fallback.
Read: legacy multi-threshold OCR + V3 candidate voting, reconciled over time.
Units: km/h, KM/H, kmh, kph, mph, MP/H, case-insensitive.
Output CSV columns compatible with speed_warning_v2.py.

python auto_speed_v4.py VIDEO --out speed.csv --debug speed_roi.jpg --check speed_check.jpg

--check writes a contact sheet: for each sampled second, the crop of the camera's own speed stamp from the ORIGINAL video and, under it,
the value the OCR read. The output videos of the application draw an information bar over the top of the picture, which can hide a stamp
that sits there, so this sheet is how a reading is checked against what the stamp really shows.
"""
import argparse
import csv
import math
from pathlib import Path
import cv2
import numpy as np
import speed_ocr_legacy as legacy
import speed_ocr_v3_core as v3
import speed_ocr_colour as colour

MPH_TO_KMH = 1.609344


def find_roi(cap, fps, count):
    # Tight box from the legacy text search first: a wide window can contain other
    # stamps/counters on the same line. V3's coarse window is only the fallback.
    st = legacy.find_speed_box_static(cap, count)
    if st:
        return st[0], st[1], 'static overlay ROI (verified by reading it)'
    for cb in colour.find_boxes(cap, count):             # a coloured (yellow / orange) stamp whose digits READ in at least half of 8 frames beats the weaker white-text guesses below
        if colour_box_reads(cap, fps, count, cb[0]):
            return cb[0], cb[1], 'coloured stamp found by colour (yellow / orange digits)'
    old = legacy.find_speed_box(cap, count)
    if old:
        box, unit = old
        return box, unit, 'legacy auto ROI (tight)'
    auto = v3.auto_roi(cap, fps, count)
    if auto:
        box, unit, seen = auto
        return box, unit, f'v3 auto ROI window ({seen} sampled frames) - check the debug image'
    return None


def colour_box_reads(cap, fps, count, box, n=8, need=4):
    """A colour box is accepted only if its digits can really be read in at least `need` of `n` sampled frames."""
    x0, y0, x1, y1 = box
    ok_n = 0
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * count / n))
        ok, fr = cap.read()
        if ok and colour.read_digits(fr[y0:y1, x0:x1]) is not None:
            ok_n += 1
    return ok_n >= need


def is_colour_stamp(cap, count, box, n=8):
    """True if the ROI holds bright yellow / orange pixels in at least half of `n` sampled frames (a coloured stamp)."""
    x0, y0, x1, y1 = box
    hit = 0
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * count / n))
        ok, fr = cap.read()
        if ok and colour.has_colour_stamp(fr[y0:y1, x0:x1]):
            hit += 1
    return hit >= n // 2


def colour_unit(cap, count, box, n=6):
    x0, y0, x1, y1 = box
    votes = {}
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * count / n))
        ok, fr = cap.read()
        if ok:
            u = colour.read_unit(fr[y0:y1, x0:x1])
            if u:
                votes[u] = votes.get(u, 0) + 1
    return max(votes, key=votes.get) if votes else None


def candidate_read(frame, box):
    """Return legacy reading and multi-preprocessing V3 reading separately."""
    a, au = legacy.read_box(frame, box)
    b, bu, votes = v3.read_frame(frame, box)
    return a, au, b, bu, votes


def choose_candidate(a, au, b, bu, votes, unit):
    if au is not None and au != unit:
        a = None
    if bu is not None and bu != unit:
        b = None
    # Favor the legacy reader on disagreement: it preserved full two-digit
    # readings in the user's sample where V3 occasionally dropped the tens digit.
    # Still subject every choice to temporal validation below.
    if a is not None:
        return float(a), 'legacy_ocr' if b != a else 'ocr_agreement'
    if b is not None and votes >= 2:
        return float(b), 'v3_ocr'
    return None, 'missing'


def clean_temporal(raw, max_accel=14.0):
    """Reject isolated implausible readings; never invent values in long gaps."""
    out = list(raw)
    n = len(out)
    # Robust local interpolation check: strong disagreements with BOTH nearby
    # observations are suspicious (not every abrupt braking event is wrong).
    for i in range(1, n - 1):
        a, b, c = raw[i-1], raw[i], raw[i+1]
        if None in (a, b, c):
            continue
        if abs(a-c) <= 12 and abs(b-(a+c)/2) > max(12, .35*max(a,c)):
            out[i] = None
    # Remove isolated unrealistic jumps; keep if the next reading corroborates.
    for i in range(1, n):
        if out[i] is None:
            continue
        j = next((j for j in range(i-1, -1, -1) if out[j] is not None), None)
        if j is None:
            continue
        if abs(out[i]-out[j]) > max_accel*(i-j):
            nxt = raw[i+1] if i+1<n else None
            if nxt is None or abs(nxt-out[i])>8:
                out[i] = None
    # The first and last samples have only one neighbour, so check them against it.
    def _end(i, j, k):
        if raw[i] is None or raw[j] is None or raw[k] is None:
            return
        if abs(raw[j]-raw[k]) <= 8 and abs(raw[i]-raw[j]) > max(12, .35*max(raw[j], raw[k])):
            out[i] = None
    if n >= 3:
        _end(0, 1, 2)
        _end(n-1, n-2, n-3)
    return out


def fill_short_gaps(vals, max_gap=2, max_jump=None):
    """Interpolate gaps of up to `max_gap` samples. `max_jump` (km/h or mph per sample step), if given, refuses to fill a gap whose two
    ends differ by more than that per step: a car does not change speed that fast, so the stamp changed in the gap and a straight line would invent a value."""
    out = list(vals)
    i = 0
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < len(out) and out[j] is None:
            j += 1
        if i > 0 and j < len(out) and j-i <= max_gap and (max_jump is None or abs(out[j]-out[i-1]) <= max_jump*(j-i+1)):
            left, right = out[i-1], out[j]
            for k in range(i,j):
                out[k] = left+(right-left)*(k-i+1)/(j-i+1)
        i = j
    return out


def write_check_sheet(video, box, unit, readings, raw, filled, methods, path, max_cells=48, cols=4):
    """Contact sheet: stamp crop from the original video + the OCR value for up to `max_cells` evenly spaced samples."""
    x0, y0, x1, y1 = box
    n = len(readings)
    idx = list(range(n)) if n <= max_cells else sorted(set(int(round(i * (n - 1) / (max_cells - 1))) for i in range(max_cells)))
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    mx, my = int((x1 - x0) * 0.25), int((y1 - y0) * 0.5)
    cx0, cy0, cx1, cy1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
    cw = 300
    ch = max(40, int(round(cw * (cy1 - cy0) / float(max(1, cx1 - cx0)))))
    lab_h = 54
    cells = []
    for i in idx:
        t = readings[i][0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        cell = np.full((ch + lab_h, cw, 3), 30, np.uint8)
        if ok:
            cell[:ch] = cv2.resize(fr[cy0:cy1, cx0:cx1], (cw, ch), interpolation=cv2.INTER_AREA)
        v, o, src = filled[i], raw[i], methods[i]
        if v is None:
            txt, col = 'no reading', (80, 80, 255)
        else:
            kmh = v * (MPH_TO_KMH if unit == 'mph' else 1)
            txt = f'OCR {v:g} {unit}' + (f' = {kmh:.0f} km/h' if unit == 'mph' else '')
            col = (255, 255, 255) if o is not None else (60, 200, 255)
        cv2.putText(cell, f't = {t:.0f} s', (6, ch + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(cell, txt, (6, ch + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
        if o is None and v is not None:
            cv2.putText(cell, 'interpolated', (cw - 120, ch + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 200, 255), 1, cv2.LINE_AA)
        cell[:, -1] = 90; cell[-1, :] = 90
        cells.append(cell)
    cap.release()
    rows = (len(cells) + cols - 1) // cols
    sheet = np.full((rows * (ch + lab_h) + 44, cols * cw, 3), 30, np.uint8)
    cv2.putText(sheet, f'Speed stamp check: crop from the original video, and the value the OCR read ({Path(video).name}, unit {unit})',
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    for k, cell in enumerate(cells):
        r, c = divmod(k, cols)
        sheet[44 + r * (ch + lab_h):44 + (r + 1) * (ch + lab_h), c * cw:(c + 1) * cw] = cell
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video')
    p.add_argument('--out', default='speed_v4.csv')
    p.add_argument('--debug', default='speed_roi_v4.jpg')
    p.add_argument('--roi', type=int, nargs=4, metavar=('X0','Y0','X1','Y1'))
    p.add_argument('--unit', choices=['kmh','mph'], help='Manual unit override only')
    p.add_argument('--every', type=float, default=1.0)
    p.add_argument('--max-gap', type=int, default=2, help='Maximum missing samples to interpolate (0 disables)')
    p.add_argument('--check', default='', help='write a contact sheet of stamp crops with the OCR value under each (JPEG path)')
    args = p.parse_args()
    if args.every <= 0 or args.max_gap < 0:
        p.error('--every must be positive and --max-gap nonnegative')
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit('Cannot open video: '+args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(3)), int(cap.get(4))
    if count < 1:
        raise SystemExit('No frames in video')
    if args.roi:
        box, unit, method = tuple(args.roi), args.unit, 'manual ROI'
    else:
        found = find_roi(cap, fps, count)
        if found is None:
            raise SystemExit('Speed overlay not located automatically. No speed CSV written. Inspect the video or use --roi.')
        box, unit, method = found
        if args.unit:
            unit = args.unit
    x0,y0,x1,y1 = box
    if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
        raise SystemExit(f'ROI {box} outside {W}x{H} video')
    print(f'Video: {W}x{H}, {fps:.2f} fps, {count} frames')
    print(f'Speed region: {box} | {method} | unit: {unit or "auto"}')
    try:                                              # where the stamp is: the result video draws a copy of it next to the value in use (stamp_inset.py)
        import json
        Path(args.out).with_suffix('.roi.json').write_text(json.dumps({'box': [int(x0), int(y0), int(x1), int(y1)], 'method': method, 'video_size': [W, H]}))
    except Exception:
        pass
    if args.debug:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(count-1, int(count*.35)))
        ok, frame = cap.read()
        if ok:
            cv2.rectangle(frame, (x0,y0), (x1-1,y1-1), (0,255,0), 3)
            Path(args.debug).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.debug, frame)
    step = max(1, round(args.every*fps))
    use_colour = method.startswith('coloured stamp') or is_colour_stamp(cap, count, box)
    if use_colour:
        if not unit:
            unit = colour_unit(cap, count, box)
        if not unit:
            unit = 'kmh'
            print('UNIT NOT READ from the coloured stamp: assuming km/h. If the stamp says mph, run again with --unit mph (the check sheet shows the stamp).')
        print(f'Coloured stamp: read by the colour reader (unit {unit})')
    readings=[]
    if use_colour:
        times, rois = [], []
        for k in range(0, count, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            if ok:
                times.append(k/fps); rois.append(frame[y0:y1, x0:x1].copy())
        vals = colour.read_series(rois)               # two passes: Tesseract vote, then templates learned from the clear readings of the same video
        readings = [(t, v, unit if v is not None else None, None, None, 0) for t, v in zip(times, vals)]
    else:
        for k in range(0, count, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            if not ok:
                continue
            a,au,b,bu,votes = candidate_read(frame,box)
            readings.append((k/fps,a,au,b,bu,votes))
    cap.release()
    if not readings:
        raise SystemExit('No readable frames')
    if not unit:
        from collections import Counter
        units = Counter(u for _,_,au,_,bu,_ in readings for u in (au,bu) if u)
        if not units:
            raise SystemExit('Could not recognize speed units (km/h or mph). No speed CSV written.')
        unit = units.most_common(1)[0][0]
    raw, methods = [], []
    for t,a,au,b,bu,votes in readings:
        value,method = choose_candidate(a,au,b,bu,votes,unit)
        if use_colour and value is not None:
            method = 'colour_ocr'
        raw.append(value)
        methods.append(method)
    cleaned = clean_temporal(raw)
    filled = fill_short_gaps(cleaned,args.max_gap, max_jump=(4.0 if use_colour else None))
    out = Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['time_s','shown_value','unit','speed_kmh','source','ocr_votes','legacy_value','v3_value'])
        for (t,a,au,b,bu,votes),original,clean,value,method in zip(readings,raw,cleaned,filled,methods):
            if value is None:
                source='missing'
            elif clean is None:
                source='interpolated'
            else:
                source=method
            kmh = round(value*(MPH_TO_KMH if unit=='mph' else 1),2) if value is not None else ''
            shown = round(original,2) if original is not None else ''
            writer.writerow([f'{t:.3f}',shown,unit,kmh,source,votes,
                             a if a is not None else '',b if b is not None else ''])
    if args.check:
        try:
            write_check_sheet(args.video, box, unit, readings, raw, filled, methods, args.check)
            print(f'Check sheet: {args.check}')
        except Exception as e:                         # the sheet is a convenience: never fail the speed reading because of it
            print(f'Check sheet not written: {e}')
    valid=sum(v is not None for v in filled)
    interpolated=sum(v is not None and c is None for v,c in zip(filled,cleaned))
    print(f'Saved: {out} | {len(readings)} samples | {valid} usable | {interpolated} interpolated | {len(readings)-valid} missing')
    print('IMPORTANT: Automatic OCR and interpolation are estimates. Check speeds against the video before TTC calculations.')

if __name__=='__main__':
    main()
