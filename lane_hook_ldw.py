"""
lane_hook_ldw.py - lane plug-in for speed_warning_final.py (--lane-module). ONE video, ONE pipeline:
  * lane corridor from the V15.3 tracker (lane_hook_v15.py)  -> potholes outside the lane never alarm (in_lane)
  * LANE DEPARTURE WARNING (LDW) from the car's offset in the lane (same logic as lane_assist.py)
  * pothole POSITION IN LANE (LEFT / CENTRE / RIGHT) drawn next to every in-lane pothole and logged
  * per-frame lane CSV + LDW events CSV
Research / demo use. Not a safety device. The camera is assumed to be centred on the car (or auto-centred, see below).

Settings come from environment variables (the app / roadvision_core.py sets them; defaults in brackets):
  LANE_MODEL            lane weights (.pt)                                     [lane_model_best.pt beside lane_hook_v15.py]
  LANE_ROAD_BOTTOM      row (fraction of H) where the road ends, for cameras with the bonnet in view [unset]
  LANE_PROC_WIDTH       frames are shrunk to this width for the lane model (speed) [640; 0 = full size]
  LANE_EVERY            run the lane tracker on every Nth frame and hold the corridor in between (speed) [1]
  LANE_LDW              1 = lane departure warning on, 0 = lane filter only    [1]
  LANE_CAM_X            camera position across the picture: a number such as 0.5, or 'auto' [auto]
                        'auto' = the median offset seen so far is taken as 'centred' (assumes the driver is mostly centred);
                        no warnings are given during the first LANE_WARMUP seconds
  LANE_WARMUP           seconds before warnings start when LANE_CAM_X=auto     [3.0]
  LANE_LINE_OFFSET      offset (lane widths) at which the wheel reaches the line [0.24]
  LANE_TTLC             time-to-line-crossing threshold, seconds               [1.0]
  LANE_FRAMES_CSV       per-frame lane log                                     [none]
  LANE_EVENTS_CSV       LDW events log                                         [none]
  LANE_POS_CSV          pothole position-in-lane log                           [none]
"""
import atexit
import bisect
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lane_hook_v15 as L                                        # reads LANE_MODEL / LANE_ROAD_BOTTOM at import time
from lane_assist import LDW, LaneChange, GapCrossing, LaneEvidence, RefRow, parse_indicator, indicator_on, lane_position

PROC_W = int(float(os.environ.get('LANE_PROC_WIDTH', 640)))
EVERY = max(1, int(float(os.environ.get('LANE_EVERY', 1))))      # run the lane tracker on every Nth frame, hold in between
USE_LDW = os.environ.get('LANE_LDW', '1') != '0'
CAM_X_ENV = os.environ.get('LANE_CAM_X', 'auto').strip().lower()
WARMUP = float(os.environ.get('LANE_WARMUP', 3.0))
LINE = float(os.environ.get('LANE_LINE_OFFSET', 0.24))
TTLC = float(os.environ.get('LANE_TTLC', 1.0))
GRACE = 2.0
EVIDENCE = float(os.environ.get('LANE_EVIDENCE', 0.25))        # lane is 'clear' only if the model itself saw EACH line in this fraction of the last 2 s (0 = off)
CREDIBLE = float(os.environ.get('LANE_CREDIBLE', 0.70))     # slow road check: each line seen in this fraction of the last 15 s (0 = off), see lane_assist.LaneEvidence
IND = []                       # the turn indicator is not used (removed in v2.7)

COL = {'OK': (60, 200, 60), 'CAUTION': (0, 190, 255), 'WARNING': (0, 0, 230), 'SUPPRESSED': (170, 170, 170),
       'INDICATOR': (255, 160, 60), 'LANE CHANGE': (255, 200, 0), 'UNAVAILABLE': (110, 110, 110), 'NOT CLEAR': (150, 150, 150), 'CALIBRATING': (200, 200, 120), 'LANE OFF': (110, 110, 110)}

_S = dict(fps=30.0, W=None, H=None, i=-1, t=0.0, scale=1.0, lane=None, d_raw=None, d=None, ttlc=None, state='UNAVAILABLE',
          alert_until=-1.0, alert_text='', alert_t=None, ldw=None, lcd=None, refrow=None, lc=False, lc_side=None, width=None, lane_init=False, evid=None, clear=True, unclear=False, offsets=[], files={}, writers={}, n_alerts=0)


# ---------------------------------------------------------------------------------------------------------------- logs
def _writer(key, header):
    path = os.environ.get({'frames': 'LANE_FRAMES_CSV', 'events': 'LANE_EVENTS_CSV', 'pos': 'LANE_POS_CSV'}[key])
    if not path:
        return None
    if key not in _S['writers']:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fh = open(path, 'w', newline='')
        _S['files'][key] = fh
        w = csv.writer(fh); w.writerow(header)
        _S['writers'][key] = w
    return _S['writers'][key]


def _close():
    for fh in _S['files'].values():
        try:
            fh.flush(); fh.close()
        except Exception:
            pass


atexit.register(_close)


# ---------------------------------------------------------------------------------------------------------------- hooks
def set_video(fps, w, h):
    _S.update(fps=float(fps) if fps else 30.0, W=int(w), H=int(h))
    _S['ldw'] = LDW(line=LINE, ttlc_s=TTLC, indicator_grace_s=GRACE)
    _S['lcd'] = LaneChange(); _S['gapx'] = GapCrossing()
    _S['refrow'] = RefRow()
    _S['evid'] = LaneEvidence(min_frac=EVIDENCE, long_frac=CREDIBLE); _S['clear'] = True
    _S['scale'] = (w / PROC_W) if PROC_W and w > PROC_W else 1.0


def set_camera(estimator):          # part of the hook interface; the lane tracker does not need the camera numbers
    pass


REF_ROW = float(os.environ.get('LANE_REF_ROW', 0) or 0)      # fraction of H; 0 = bottom of the corridor (old behaviour)


def lane_update(frame):
    """Advance the lane tracker (and the LDW) by one frame. Called by the pipeline on EVERY frame, in order."""
    s = _S
    s['i'] += 1
    s['t'] = s['i'] / s['fps']
    h, w = frame.shape[:2]
    if s['W'] is None:
        set_video(30.0, w, h)
    small = frame
    if PROC_W and w > PROC_W:
        small = cv2.resize(frame, (PROC_W, int(round(h * PROC_W / w))), interpolation=cv2.INTER_AREA)
    s['scale'] = w / small.shape[1]
    if s['i'] % EVERY == 0 or 'lane' not in s or s['lane_init'] is False:
        pl, pr, _poly = L.lane_polygon(small)
        s['lane'] = (pl, pr) if (pl is not None and pr is not None) else None
        s['lane_init'] = True
        if EVIDENCE > 0 and s['evid'] is not None:
            s['clear'] = s['evid'].update(s['t'], L.LAST_MODEL_SEEN)
    s['unclear'] = bool(EVIDENCE > 0 and not s['clear'])
    if s['unclear']:
        s['lane'] = None                    # the model does not see lane lines here: the lane is unknown, never invented
    s['d_raw'] = None
    s['width'] = None
    if s['lane'] is not None:
        pl, pr = s['lane']
        Hs, Ws = small.shape[:2]
        y_ref = min(float(pl[:, 1].max()), float(pr[:, 1].max())) - 4
        xl = xr = None
        if REF_ROW > 0:                       # a FIXED row: the offset no longer jumps when the visible end of the lines moves
            xl, xr = L.corridor_x_at(pl, pr, REF_ROW * Hs)
        if xl is None or xr is None:
            xl, xr = L.corridor_x_at(pl, pr, y_ref)
        if xl is not None and xr is not None and xr - xl > 0.05 * Ws:
            cam = 0.5 if CAM_X_ENV == 'auto' else float(CAM_X_ENV)
            s['d_raw'] = (cam * Ws - 0.5 * (xl + xr)) / (xr - xl)
            fl, fr_ = L.corridor_x_at(pl, pr, s['refrow'].row(y_ref))
            s['width'] = float(fr_ - fl) if (fl is not None and fr_ is not None and fr_ > fl) else None
    # ---- LDW
    ind = indicator_on(s['t'], IND)
    if not USE_LDW:
        s['state'], s['d'], s['ttlc'] = 'LANE OFF', s['d_raw'], None
    else:
        neutral = 0.0
        if CAM_X_ENV == 'auto' and s['d_raw'] is not None:
            bisect.insort(s['offsets'], s['d_raw'])
        if CAM_X_ENV == 'auto' and s['offsets']:
            neutral = s['offsets'][len(s['offsets']) // 2]
        d = None if s['d_raw'] is None else s['d_raw'] - neutral
        if CAM_X_ENV == 'auto' and s['t'] < WARMUP:
            s['state'], s['d'], s['ttlc'] = 'CALIBRATING', d, None
        else:
            if s['unclear']:
                s['lcd'].reset()
            s['lc'], s['lc_side'], lc_new = s['lcd'].update(s['t'], s['width'], d)
            gx = s['gapx'].update(s['t'], d)
            if lc_new:
                s['last_lc_t'] = s['t']
            if gx and not s['lc'] and s['t'] - s.get('last_lc_t', -1e9) > 6.0:
                s['last_lc_t'] = s['t']
                ew = _writer('events', ['time_s', 'kind', 'message']) if s['t'] - s.get('last_ev_t', -1e9) >= 3.0 else None
                if ew:
                    s['last_ev_t'] = s['t']
                    ew.writerow([f'{gx[1]:.2f}', 'LANE_CHANGE', ('LANE CHANGED ' + gx[0]) if gx[0] else 'LANE CHANGED']); _S['files']['events'].flush()
                s['gap_until'] = s['t'] + 1.5; s['gap_side'] = gx[0]; s['gap_t'] = s['t']
            if s['t'] < s.get('gap_until', -1.0) and not s['lc']:
                s['lc'] = True; s['lc_side'] = s['lc_side'] or s.get('gap_side')
            if s['lc'] and not s['lc_side'] and s['t'] - s.get('gap_t', -1e9) < 6.0:
                s['lc_side'] = s.get('gap_side')
            if lc_new:
                ew = _writer('events', ['time_s', 'kind', 'message']) if s['t'] - s.get('last_ev_t', -1e9) >= 3.0 else None
                if ew:
                    s['last_ev_t'] = s['t']
                    ew.writerow([f'{s["t"]:.2f}', 'LANE_CHANGE', ('LANE CHANGED ' + s['lc_side']) if s['lc_side'] else 'LANE CHANGED']); _S['files']['events'].flush()
            st, ds, ttlc, alert = s['ldw'].update(s['t'], d, ind, lane_change=s['lc'])
            s['state'], s['d'], s['ttlc'] = st, ds, ttlc
            if s['unclear']:
                s['state'] = 'NOT CLEAR'
            if alert:
                s['n_alerts'] += 1
                s['alert_text'] = f'LANE DEPARTURE {alert} - STEER BACK'
                s['alert_until'] = s['t'] + 3.0
                ew = _writer('events', ['time_s', 'kind', 'message'])
                if ew:
                    ew.writerow([f'{s["t"]:.2f}', 'LDW', s['alert_text']]); _S['files']['events'].flush()
    fw = _writer('frames', ['frame', 'time_s', 'lane_available', 'offset_lane_widths', 'ldw_state', 'ttlc_s', 'indicator'])
    if fw:
        fw.writerow([s['i'], f'{s["t"]:.3f}', int(s['lane'] is not None), '' if s['d'] is None else f'{s["d"]:.3f}',
                     s['state'], '' if s['ttlc'] is None else f'{s["ttlc"]:.2f}', int(ind)])
        if s['i'] % 50 == 0:
            _S['files']['frames'].flush()


def _box_small(box):
    k = _S['scale']
    return [v / k for v in box]


def _pos(box):
    """('LEFT'|'CENTRE'|'RIGHT', None) of the pothole inside the lane, or (None, verdict-less) when the lane is unknown."""
    s = _S
    if s['lane'] is None:
        return None
    pl, pr = s['lane']
    x1, y1, x2, y2 = _box_small(box)
    xl, xr = L.corridor_x_at(pl, pr, float(y2))
    if xl is None or xr is None or xr <= xl:
        return None
    return lane_position(xl, xr, 0.5 * (x1 + x2))[0]


def in_lane(frame, box):
    """True / False / None (lane unknown -> counted as inside), using the corridor computed in lane_update()."""
    s = _S
    if s['lane'] is None:
        return None
    pl, pr = s['lane']
    x1, y1, x2, y2 = _box_small(box)
    xl, xr = L.corridor_x_at(pl, pr, float(y2))
    if xl is None or xr is None or xr <= xl:
        return None
    ov = max(0.0, min(x2, xr) - max(x1, xl)) / max(1.0, x2 - x1)
    return ov >= L.OVERLAP


def lane_overlay(frame, bev_items):
    """Draw corridor, state and gauge on the full-size frame; label in-lane potholes with their position in the lane."""
    s = _S
    h, w = frame.shape[:2]
    k = s['scale']
    st = s['state']
    col = COL.get(st, (60, 200, 60))
    if s['lane'] is not None and not s['lc']:                    # lane region is switched off while the car changes lane
        pl, pr = (c * k for c in L.extend_edges(*s['lane']))     # drawn a little longer than the fitted band (LANE_DRAW_EXTEND)
        poly = np.vstack((pl, pr[::-1])).astype(np.int32)
        ov = frame.copy(); cv2.fillPoly(ov, [poly], col)
        cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)
        for c in (pl, pr):
            cv2.polylines(frame, [c.reshape(-1, 1, 2).astype(np.int32)], False, (60, 255, 80), max(2, w // 400), cv2.LINE_AA)
    if s['lc']:                                                  # big label instead of the region
        lt = f'LANE CHANGED {s["lc_side"] or ""}'.strip(); lf = 1.3 * max(min(w, h) / 700.0, 0.8)
        (tw0, _), _ = cv2.getTextSize(lt, cv2.FONT_HERSHEY_SIMPLEX, lf, 4)
        cv2.putText(frame, lt, ((w - tw0) // 2, int(h * 0.52)), cv2.FONT_HERSHEY_SIMPLEX, lf, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(frame, lt, ((w - tw0) // 2, int(h * 0.52)), cv2.FONT_HERSHEY_SIMPLEX, lf, (255, 200, 0), 4, cv2.LINE_AA)
    # in-lane pothole position
    pw = _writer('pos', ['frame', 'time_s', 'track_id', 'position'])
    fs = max(0.45, w / 1800)
    for box, shown, tid, lane_state in bev_items:
        if lane_state != 'IN':
            continue
        p = _pos(box)
        if p is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.putText(frame, f'in lane: {p}', (max(0, x1), min(h - 4, y2 + int(22 * fs * 1.6))), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if pw:
            pw.writerow([s['i'], f'{s["t"]:.3f}', tid, p])
    # status line + gauge (bottom)
    txt = ('LANE NOT CLEAR  (model sees no lane lines)' if st == 'NOT CLEAR' else f'LANE CHANGED {s["lc_side"] or ""}'.strip() if st == 'LANE CHANGE' else f'LANE {st}') + ('' if s['d'] is None else f'   offset {s["d"]:+.2f} lane widths') + \
          ('' if s['ttlc'] is None else f'   TTLC {s["ttlc"]:.1f}s')
    scale = max(0.5, w / 1500)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    y_txt = h - int(96 * scale)
    cv2.rectangle(frame, (6, y_txt - th - 8), (6 + tw + 12, y_txt + 8), (20, 20, 20), -1)
    cv2.putText(frame, txt, (12, y_txt), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
    if s['d'] is not None and USE_LDW:
        gx0, gx1, gy = int(w * 0.3), int(w * 0.7), h - int(62 * scale)
        cv2.line(frame, (gx0, gy), (gx1, gy), (200, 200, 200), 2)
        cv2.line(frame, ((gx0 + gx1) // 2, gy - 8), ((gx0 + gx1) // 2, gy + 8), (200, 200, 200), 2)
        for sgn in (-LINE, LINE):
            x = int((gx0 + gx1) / 2 + sgn / 0.5 * (gx1 - gx0) / 2)
            cv2.line(frame, (x, gy - 10), (x, gy + 10), (0, 0, 230), 3)
        x = int((gx0 + gx1) / 2 + max(-0.5, min(0.5, s['d'])) / 0.5 * (gx1 - gx0) / 2)
        cv2.circle(frame, (x, gy), 8, col, -1)
    # banner for a fresh LDW alert (the advisory step draws the pothole banners and the sound)
    if s['t'] < s['alert_until'] and os.environ.get('LANE_BANNER', '1') != '0':
        y0, bh = int(h * 0.16), int(60 * max(w / 1280, 0.6))
        ov = frame.copy(); cv2.rectangle(ov, (0, y0), (w, y0 + bh), (0, 0, 220), -1)
        cv2.addWeighted(ov, 0.8, frame, 0.2, 0, frame)
        f2 = 1.0 * max(w / 1280, 0.6)
        (tw2, th2), _ = cv2.getTextSize(s['alert_text'], cv2.FONT_HERSHEY_SIMPLEX, f2, 3)
        cv2.putText(frame, s['alert_text'], ((w - tw2) // 2, y0 + (bh + th2) // 2), cv2.FONT_HERSHEY_SIMPLEX, f2, (255, 255, 255), 3, cv2.LINE_AA)
