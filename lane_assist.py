#!/usr/bin/env python3
"""
lane_assist.py - lane features on top of the V15.3 tracker (lane_hook_v15.py). Offline, research/demo use, NOT a safety device.

Features
  1. LANE DEPARTURE WARNING (LDW): lateral offset of the camera from the lane centre, as a fraction of lane width
     (no calibration needed). Warns when the car is close to a line or drifting toward it fast (time-to-line-crossing).
  2. POTHOLE POSITION IN LANE: confirmed potholes inside the lane are announced as LEFT / CENTRE / RIGHT of the lane.
  3. LANE STATUS: TRACKED / HELD / UNAVAILABLE is shown and logged (availability figure for the report).

Modes (matches the three user-selectable modes):  --mode lane | pothole | combined

  python lane_assist.py VIDEO --lane lane_model_best.pt --pothole best.pt --road-bottom 0.72 --mode combined \
         --out assist.mp4 --csv assist_frames.csv --events-out assist_events.csv

Assumptions you must know about (also printed at the end):
  * Offset is measured from the picture centre (--cam-x, default 0.5). If the camera is not mounted in the middle of the
    car, use --auto-center (default ON): the clip's median offset is taken as "centred". This assumes the driver is
    mostly centred in the lane, which is normally true but is an assumption.
  * Turn-signal state is NOT visible to the camera. Give it as an input instead (like a real car does):
        --indicator "12.0-15.5,30-33"      seconds during which the indicator was ON (warnings are suppressed, state INDICATOR,
                                           plus --indicator-grace s after it goes off while the lane change completes)
        --indicator-file signals.csv        one 'start,end' (seconds) per line; '#' comments and a header line are ignored
    Without it, a deliberate lane change looks like a departure; it is detected (offset sweeps past --lane-change-offset)
    and warnings are suppressed for a few seconds, but the first moments of a lane change can still trigger one.
    Every LDW alert is also classified afterwards in the events CSV / summary: 'drift' (stayed in lane or recovered) or
    'unsignalled lane change?' (offset passed --lane-change-offset within 4 s of the alert).
  * Thresholds are starting values (3.5 m lane, 1.8 m car -> the wheel reaches the line at about 0.24 lane widths).
"""
import argparse, csv, math, os, shutil, subprocess, sys, tempfile
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ----------------------------------------------------------------------------------------------------------------------
# Pure logic (no video, no models) - unit-testable
# ----------------------------------------------------------------------------------------------------------------------
class LDW:
    """Lane-departure state machine on a series of offsets d (lane-width fractions, +right). Call update(t, d or None)."""

    def __init__(self, line=0.24, margin=0.04, ttlc_s=1.0, min_drift=0.15, clear=0.12,
                 persist_s=0.20, repeat_s=3.0, lane_change=0.45, suppress_s=3.0, hold_s=0.5, indicator_grace_s=2.0, rearm_s=15.0):
        self.line, self.margin, self.ttlc_s, self.min_drift, self.clear = line, margin, ttlc_s, min_drift, clear
        self.persist_s, self.repeat_s, self.lane_change, self.suppress_s, self.hold_s = persist_s, repeat_s, lane_change, suppress_s, hold_s
        self.indicator_grace_s = indicator_grace_s
        self.rearm_s = rearm_s    # one warning per drift: no new one until the car is back near the centre (or this long)
        self.armed = True
        self.hist = []            # (t, d) last ~0.6 s
        self.last_good_t = None
        self.active_since = None
        self.last_alert_t = -1e9
        self.suppress_until = -1e9
        self.state = 'UNAVAILABLE'
        self.d_s = None
        self.ttlc = None

    def update(self, t, d, indicator=False, lane_change=False):
        """returns (state, d_smoothed, ttlc, new_alert_side or None).
        state: OK / CAUTION / WARNING / SUPPRESSED / INDICATOR / LANE CHANGE / UNAVAILABLE"""
        if lane_change:                                                   # the car is crossing into another lane: never a departure
            self.suppress_until = max(self.suppress_until, t + 1.0)
            self.state, self.active_since, self.ttlc = 'LANE CHANGE', None, None
            self.hist.clear(); self.armed = True
            if d is not None and np.isfinite(d):
                self.d_s = d; self.last_good_t = t
            return self.state, self.d_s, None, None
        if d is None or not np.isfinite(d):
            if indicator:
                self.suppress_until = max(self.suppress_until, t + self.indicator_grace_s)
            if self.last_good_t is not None and t - self.last_good_t <= self.hold_s and self.d_s is not None:
                return self.state, self.d_s, self.ttlc, None            # short gap: keep last state
            self.state, self.ttlc, self.active_since = 'UNAVAILABLE', None, None
            self.hist.clear(); self.d_s = None
            return self.state, None, None, None
        # corridor jump (handover / lane change) -> do not interpret as drift
        if self.d_s is not None and abs(d - self.d_s) > 0.30:
            self.suppress_until = t + 1.0
            self.hist.clear(); self.d_s = d
        self.last_good_t = t
        a = 0.35
        self.d_s = d if self.d_s is None else (1 - a) * self.d_s + a * d
        self.hist.append((t, self.d_s))
        while self.hist and t - self.hist[0][0] > 0.6:
            self.hist.pop(0)
        rate = 0.0                                                        # lane widths per second, +right
        if len(self.hist) >= 4 and self.hist[-1][0] - self.hist[0][0] >= 0.25:
            ts = np.array([h[0] for h in self.hist]); ds = np.array([h[1] for h in self.hist])
            rate = float(np.polyfit(ts, ds, 1)[0])
        ad = abs(self.d_s)
        toward = (self.d_s * rate) > 0
        self.ttlc = None
        if toward and abs(rate) > 1e-3:
            self.ttlc = max(0.0, (self.line - ad) / abs(rate))
        if ad >= self.lane_change:
            self.suppress_until = t + self.suppress_s
        if indicator:                                                     # driver signalled: intentional, no warning
            self.suppress_until = max(self.suppress_until, t + self.indicator_grace_s)
            self.state, self.active_since = 'INDICATOR', None
            return self.state, self.d_s, self.ttlc, None
        if t < self.suppress_until:
            self.state, self.active_since = 'SUPPRESSED', None
            return self.state, self.d_s, self.ttlc, None
        near = ad >= self.line - self.margin
        fast = toward and ad >= self.min_drift and self.ttlc is not None and self.ttlc < self.ttlc_s
        if near or fast:
            if self.active_since is None:
                self.active_since = t
            self.state = 'WARNING' if (t - self.active_since >= self.persist_s) else self.state
            if self.state not in ('WARNING',):
                self.state = 'CAUTION'
        elif ad < self.clear and not toward:
            self.state, self.active_since = 'OK', None
        elif self.state == 'WARNING' and ad < self.clear:
            self.state, self.active_since = 'OK', None
        elif self.state not in ('WARNING', 'CAUTION'):
            self.state = 'OK'
        alert = None
        if self.state == 'OK':
            self.armed = True
        if self.state == 'WARNING' and t - self.last_alert_t >= self.repeat_s and (self.armed or t - self.last_alert_t >= self.rearm_s):
            self.last_alert_t = t
            self.armed = False
            alert = 'RIGHT' if self.d_s > 0 else 'LEFT'
        return self.state, self.d_s, self.ttlc, alert


class RefRow:
    """One fixed image row for the width measurement: the median of the first `n` rows where the corridor ended, then it never moves."""

    def __init__(self, n=15):
        self.n, self.ys, self.y = n, [], None

    def row(self, y_now):
        if self.y is None:
            self.ys.append(float(y_now))
            if len(self.ys) >= self.n:
                self.y = float(np.median(self.ys))
            return float(y_now)
        return self.y


class LaneChange:
    """Recognises a lane change from the WIDTH of the tracked lane.

    While the car drives inside its lane the corridor width (pixels, measured on the same row) stays within about 15% of
    its recent median. When the car crosses a lane line the tracker re-attaches to the neighbouring lines and the width
    jumps away from normal: either much WIDER (it grabbed a line further out: 1.3x - 1.7x on LaneTracking_2_1) or much
    NARROWER (it grabbed a line closer in: down to 0.34x on Lanetracking.mp4). A width ratio >= `ratio_on` (1.20) or
    <= `ratio_low` (0.75) held for `min_s` (0.4 s) starts a lane change; it ends when the width is back between
    `ratio_low_off` (0.85) and `ratio_off` (1.10), plus `hold_s`, or after `max_s` (5 s, then the baseline is rebuilt).
    The width must also change FAST (by 0.15 of normal within 0.8 s): a lane that slowly widens or narrows with the road (pothole7: +19% over
    3 s) is not a lane change. The width is measured on one FIXED row (RefRow), so a line that starts or ends a few rows higher or lower does not look like a jump.
    Normal driving on pothole8 / pothole3 never left 0.85 - 1.21.
    Side = which way the car was off-centre BEFORE the width jumped (the offset in the last 1.5 s of ordinary frames). The offset measured
    after the jump is on the NEW lane and has the opposite sign (a car that crosses the left line re-appears at +0.8, near the right edge of the
    neighbouring lane), so it is used only if the car was centred before (then the opposite sign of the new offset, or no side at all)."""

    def __init__(self, ratio_on=1.20, ratio_off=1.10, ratio_low=0.75, ratio_low_off=0.85, min_s=0.4, hist_s=6.0, hold_s=1.0,
                 min_base=12, max_s=5.0, jump=0.15, jump_s=0.8):
        self.ratio_on, self.ratio_off, self.ratio_low, self.ratio_low_off = ratio_on, ratio_off, ratio_low, ratio_low_off
        self.min_s, self.hist_s, self.hold_s, self.min_base, self.max_s = min_s, hist_s, hold_s, min_base, max_s
        self.jump, self.jump_s = jump, jump_s      # the width must also CHANGE FAST: by `jump` (fraction of normal) within `jump_s`
        self.rec = []                      # (t, ratio) of the last `jump_s` seconds
        self.jumped = 0.0
        self.base = []                     # (t, width) of ordinary frames
        self.elev_since = None
        self.active = False
        self.active_since = None
        self.side = None
        self.end_t = -1e9
        self.last_t = None
        self.d0 = 0.0
        self.dhist = []                    # (t, d) of ordinary frames: the offset BEFORE a jump decides the side

    def reset(self):
        """Forget everything (the lane became unclear): no lane change stays 'active' without a lane to judge it on."""
        self.rec, self.jumped, self.base, self.elev_since, self.dhist = [], 0.0, [], None, []
        self.active, self.active_since, self.side, self.end_t, self.last_t = False, None, None, -1e9, None

    def _side(self):
        """'LEFT' / 'RIGHT' / None. Offset before the jump (largest |d| in the 1.5 s before the width went away) decides."""
        t0 = self.elev_since if self.elev_since is not None else 1e9
        ent = [h[1] for h in self.dhist if t0 - 1.5 <= h[0] < t0]
        for i in range(1, len(ent)):                  # the first jump in the offset = the tracker re-attaching: later values belong to the NEW lane
            if abs(ent[i] - ent[i - 1]) >= 0.4:
                ent = ent[:i]; break
        pre = [v for v in ent if abs(v) <= 0.65]
        if pre:
            d_pre = max(pre, key=abs)
            if abs(d_pre) >= 0.08:
                return 'RIGHT' if d_pre > 0 else 'LEFT'
        if abs(self.d0) >= 0.30:                       # centred before: the new offset sits on the side the car came from
            return 'LEFT' if self.d0 > 0 else 'RIGHT'
        return None

    def update(self, t, width, d):
        """-> (active, side, started_now). width in pixels (None if no lane), d = offset in lane widths (+ right) or None."""
        started = False
        if width is None or not np.isfinite(width):
            if self.last_t is not None and t - self.last_t > 0.5:
                self.elev_since = None
            return self.active or t < self.end_t, self.side, False
        self.last_t = t
        self.base = [b for b in self.base if t - b[0] <= self.hist_s]
        med = float(np.median([b[1] for b in self.base])) if len(self.base) >= self.min_base else None
        ratio = (width / med) if med else None
        away = ratio is not None and (ratio >= self.ratio_on or ratio <= self.ratio_low)
        normal = ratio is not None and self.ratio_low_off <= ratio < self.ratio_off
        if ratio is not None:
            self.rec = [r for r in self.rec if t - r[0] <= self.jump_s]
            if self.rec:
                self.jumped = max(self.jumped, max(abs(ratio - r[1]) for r in self.rec)) if away else 0.0
            self.rec.append((t, ratio))
        if away:
            if self.elev_since is None:
                self.elev_since = t
                self.d0 = 0.0 if d is None else float(d)
            if not self.active and t - self.elev_since >= self.min_s and self.jumped >= self.jump:
                self.active, started = True, True
                self.active_since = t
                self.side = self._side()
        elif normal:
            if d is not None and np.isfinite(d):
                self.dhist = [h for h in self.dhist if t - h[0] <= 3.0] + [(t, float(d))]
            self.elev_since = None; self.jumped = 0.0
            if self.active:
                self.active = False
                self.end_t = t + self.hold_s
        if self.active and t - self.active_since > self.max_s:          # a new, different lane width: start a fresh baseline
            self.active = False; self.end_t = t; self.elev_since = None; self.base = []
        if ratio is None or (normal and not self.active and t >= self.end_t):
            self.base.append((t, float(width)))
        return self.active or t < self.end_t, self.side, started


class GapCrossing:
    """Lane changes the width rule cannot see (the new lane has the same width, so the width does not jump). Two signs, same idea:
    the car was close to one line and then the tracker re-attaches to the NEIGHBOURING lane, so the offset SNAPS back across the lane.
      1. SNAP: within `snap_s` (1.0 s) the offset moves by at least `snap` (0.35 lane widths) towards / across the centre, starting from
         |offset| >= `near` (0.30). A steering correction is slow (about 0.1-0.2 lane widths per second); a tracker re-attaching is not.
      2. GAP: the lane is lost for <= `max_gap_s` (4 s) (a dashed line vanishes while crossing), and when it comes back the offset has the
         OPPOSITE sign and moved by >= `jump` (0.40).
    Feed it every frame with the offset in lane widths (None = lane unknown). Returns (side, t_start) once per lane change, else None.
    On the 7 clips checked it found the one lane change the width rule missed and raised nothing else."""

    def __init__(self, near=0.30, snap=0.35, snap_s=1.0, jump=0.40, max_gap_s=4.0, cooldown_s=6.0, far=0.65):
        self.near, self.snap, self.snap_s, self.jump, self.max_gap, self.cool = near, snap, snap_s, jump, max_gap_s, cooldown_s
        self.far = far              # |offset| beyond this (0.5 = on the line) is the NEW lane after the tracker already jumped: the side of the move is then unknown
        self.last = None            # (t, d) last frame with a lane
        self.gap_from = None        # (t, d) of the last good frame before the current gap
        self.in_gap = False
        self.hist = []
        self.last_fire = -1e9

    def reset(self):
        self.last = None; self.gap_from = None; self.in_gap = False; self.hist = []

    def _side(self, d0):
        """Side of the move = the side of the line the car was close to. If that offset is far out (> `far`), the tracker had already
        jumped to the neighbouring lane, the offset is a settling value of the NEW lane and says nothing reliable: no side (None)."""
        if abs(d0) > self.far:
            return None
        return 'LEFT' if d0 < 0 else 'RIGHT'

    def update(self, t, d):
        if d is None:
            if not self.in_gap and self.last is not None:
                self.in_gap, self.gap_from = True, self.last
            return None
        out = None
        if t - self.last_fire >= self.cool:
            if self.in_gap and self.gap_from is not None:
                t0, d0 = self.gap_from
                if t - t0 <= self.max_gap and abs(d0) >= self.near and d * d0 < 0 and abs(d - d0) >= self.jump:
                    out = (self._side(d0), t0)
            if out is None and self.hist:
                t0, d0 = max(self.hist, key=lambda h: abs(h[1]))
                if abs(d0) >= self.near and (d - d0) * d0 < 0 and abs(d - d0) >= self.snap:
                    out = (self._side(d0), t0)
            if out:
                self.last_fire = t
        self.in_gap = False
        self.hist = [h for h in self.hist if h[0] >= t - self.snap_s] + [(t, d)]
        self.last = (t, d)
        return out


class LaneEvidence:
    """Is the lane MODEL really seeing the lane lines? On a road with no (or very faint) markings the tracker can still draw a lane,
    because its backup line-finder (Hough) fills the gap. Such a lane is a guess, so no departure or lane-change claim may rest on it.
    Fed once per freshly tracked frame with (left seen, right seen); the lane counts as CLEAR when EACH side was found by the model in at
    least `min_frac` of the last `window_s` seconds (and at least `min_n` frames were seen). Each side separately, so a dashed line that is
    only visible between dashes still counts, while a road with no paint does not.
    Measured with the raw lane model, share of frames judged clear: 94-100% on every clip with painted lines (including a highway with
    dashed lines, where both sides are seen together in only 43% of frames), 0% on an unmarked township road."""

    def __init__(self, window_s=2.0, min_frac=0.25, min_n=4, long_s=15.0, long_frac=0.70, long_min_s=4.0):
        self.win, self.min_frac, self.min_n = window_s, min_frac, min_n
        self.h = []
        self.frac = 0.0
        # Second, slower check (v2.5): a lane is only believed on a road where the model has found EACH line in at least `long_frac`
        # of the last `long_s` seconds. On patchy or unpainted roads the model finds odd features (kerbs, gravel edges) for a few
        # seconds at a time, which passes the 2 s check but produced false LANE CHANGED labels. long_frac = 0 switches this check off.
        self.long_s, self.long_frac, self.long_min_s = long_s, long_frac, long_min_s
        self.hl = []
        self.lfrac = 1.0

    def update(self, t, seen):
        ls, rs = (seen if isinstance(seen, (tuple, list)) else (bool(seen), bool(seen)))
        self.h.append((t, bool(ls), bool(rs)))
        self.h = [x for x in self.h if x[0] >= t - self.win]
        n = len(self.h)
        self.fl = sum(1 for x in self.h if x[1]) / n; self.fr = sum(1 for x in self.h if x[2]) / n
        self.frac = min(self.fl, self.fr)
        ok = n >= self.min_n and self.frac >= self.min_frac
        if self.long_frac > 0:
            self.hl.append((t, bool(ls), bool(rs)))
            self.hl = [x for x in self.hl if x[0] >= t - self.long_s]
            m = len(self.hl)
            if self.hl[-1][0] - self.hl[0][0] >= self.long_min_s:      # enough history to judge the road; before that only the 2 s check applies
                self.lfrac = min(sum(1 for x in self.hl if x[1]) / m, sum(1 for x in self.hl if x[2]) / m)
                ok = ok and self.lfrac >= self.long_frac
        return ok


def drop_alerts_before_lane_change(alerts, lc_starts, lead=4.0):
    """The departure ping is fired when the car first drifts toward the line; the width test only recognises the lane change
    a moment later. An alert that is followed by a lane change within `lead` seconds was part of that lane change: remove it."""
    return [a for a in alerts if not any(0 <= ts - a <= lead for ts in lc_starts)]


def parse_indicator(spec=None, path=None):
    """'12-15.5,30-33' and/or a file with 'start,end' lines -> sorted list of (start, end) seconds."""
    out = []
    items = [x for x in (spec or '').split(',') if x.strip()]
    for it in items:
        a, b = it.replace(' ', '').split('-')
        out.append((float(a), float(b)))
    if path:
        for line in open(path):
            line = line.split('#')[0].strip()
            if not line: continue
            parts = [x for x in line.replace(';', ',').replace('\t', ',').split(',') if x.strip()]
            try:
                out.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue                                                  # header or junk line
    for a, b in out:
        if b < a: raise ValueError(f'indicator range ends before it starts: {a}-{b}')
    return sorted(out)


def indicator_on(t, ranges):
    return any(a <= t <= b for a, b in ranges)


def classify_alert(t_alert, frames, lane_change=0.45, horizon=4.0):
    """'unsignalled lane change?' if |offset| reaches lane_change within `horizon` s after the alert, else 'drift'."""
    m = [abs(f['d']) for f in frames if t_alert <= f['t'] <= t_alert + horizon and f.get('d') is not None]
    return 'unsignalled lane change?' if m and max(m) >= lane_change else 'drift'


def lane_position(xl, xr, cx):
    """Position of x=cx inside [xl, xr] -> ('LEFT'|'CENTRE'|'RIGHT', fraction 0..1). Thirds, matching the two wheel paths."""
    f = (cx - xl) / max(1e-6, (xr - xl))
    return ('LEFT' if f < 1 / 3 else 'RIGHT' if f > 2 / 3 else 'CENTRE'), float(f)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class SimpleTracker:
    """Greedy IoU tracker; a track is 'confirmed' after min_frames detections."""

    def __init__(self, min_frames=3, iou_thr=0.2, max_miss=6):
        self.tracks, self.next_id, self.min_frames, self.iou_thr, self.max_miss = {}, 1, min_frames, iou_thr, max_miss

    def update(self, boxes):
        out = {}
        unmatched = list(range(len(boxes)))
        for tid, tr in list(self.tracks.items()):
            best, bi = 0.0, None
            for i in unmatched:
                v = iou(tr['box'], boxes[i])
                if v > best: best, bi = v, i
            if bi is not None and best >= self.iou_thr:
                tr['box'], tr['n'], tr['miss'] = boxes[bi], tr['n'] + 1, 0
                unmatched.remove(bi); out[tid] = tr
            else:
                tr['miss'] += 1
                if tr['miss'] > self.max_miss: del self.tracks[tid]
        for i in unmatched:
            self.tracks[self.next_id] = dict(box=boxes[i], n=1, miss=0, announced=False)
            out[self.next_id] = self.tracks[self.next_id]; self.next_id += 1
        return {k: v for k, v in out.items() if v['miss'] == 0}


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--mode', choices=['lane', 'pothole', 'combined'], default='combined')
    ap.add_argument('--lane', default=os.path.join(HERE, 'lane_model_best.pt'))
    ap.add_argument('--pothole'); ap.add_argument('--road-bottom'); ap.add_argument('--road-top')
    ap.add_argument('--width', type=int, default=960, help='frames are resized to this width before the models (0 = keep)')
    ap.add_argument('--pothole-imgsz', type=int, default=960); ap.add_argument('--pothole-conf', type=float, default=0.30)
    ap.add_argument('--hood', type=float, default=0.80, help='ignore pothole boxes whose bottom is below this fraction of H')
    ap.add_argument('--lane-extend', type=float, default=0.0, help='draw the lane corridor this much longer ahead (fraction of H, 0 = as fitted)')
    ap.add_argument('--lane-every', type=int, default=1, help='run the lane tracker on every Nth frame, hold in between')
    ap.add_argument('--min-frames', type=int, default=3, help='frames before a pothole is announced')
    ap.add_argument('--cam-x', type=float, default=0.5); ap.add_argument('--no-auto-center', action='store_true')
    ap.add_argument('--ref-row', type=float, default=0.0, help='row (fraction of H) where offset is measured; 0 = bottom of the corridor')
    ap.add_argument('--line-offset', type=float, default=0.24); ap.add_argument('--ttlc', type=float, default=1.0)
    ap.add_argument('--lane-change-offset', type=float, default=0.45)
    ap.add_argument('--indicator', default='', help='seconds with the turn indicator ON, e.g. "12-15.5,30-33"')
    ap.add_argument('--indicator-file', default='', help='file with one "start,end" (seconds) per line')
    ap.add_argument('--indicator-grace', type=float, default=2.0, help='seconds of no warnings after the indicator goes off')
    ap.add_argument('--evidence', type=float, default=0.25, help='lane counts as clear only if the lane model itself saw EACH line in at least this '
                    'fraction of the last 2 s (0 = off). Below it: LANE NOT CLEAR, no departure / lane-change claims')
    ap.add_argument('--credible', type=float, default=0.70, help='slow road check: the lane model must have seen EACH line in at least this fraction of the last 15 s '
                    '(once 4 s of video exist) before any lane claim is made (0 = off)')
    ap.add_argument('--max-seconds', type=float, default=0); ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--out', default='assist.mp4'); ap.add_argument('--csv', default='assist_frames.csv')
    ap.add_argument('--events-out', default='assist_events.csv')
    a = ap.parse_args()
    if a.road_bottom: os.environ['LANE_ROAD_BOTTOM'] = a.road_bottom
    if a.road_top: os.environ['LANE_ROAD_TOP'] = a.road_top
    os.environ['LANE_MODEL'] = a.lane
    use_lane = a.mode in ('lane', 'combined'); use_poth = a.mode in ('pothole', 'combined')
    if use_poth and not a.pothole: sys.exit('--pothole weights are required for modes pothole/combined')
    L = None
    if use_lane:
        import lane_hook_v15 as L
    PM = None
    if use_poth:
        from ultralytics import YOLO
        PM = YOLO(a.pothole)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened(): sys.exit('cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.max_seconds: n_total = min(n_total, int(a.max_seconds * fps))

    # ---------------- pass 1: models -> per-frame data ----------------
    frames = []                       # dicts
    tracker = SimpleTracker(a.min_frames)
    last_lane = (None, None, None)
    refrow = RefRow()
    evid = LaneEvidence(min_frac=a.evidence, long_frac=a.credible)
    lane_clear = True
    i = 0
    while i < n_total:
        ok, fr = cap.read()
        if not ok: break
        if a.width and fr.shape[1] != a.width:
            fr = cv2.resize(fr, (a.width, int(fr.shape[0] * a.width / fr.shape[1])))
        H, W = fr.shape[:2]
        rec = dict(i=i, t=i / fps, W=W, H=H, lane=None, d_raw=None, boxes=[])
        if use_lane:
            if i % a.lane_every == 0:
                last_lane = L.lane_polygon(fr)
                rec['fresh'] = True
                if a.evidence > 0:
                    lane_clear = evid.update(i / fps, L.LAST_MODEL_SEEN)
            pl, pr, poly = last_lane
            rec['unclear'] = bool(a.evidence > 0 and not lane_clear)
            if rec['unclear']:
                pl = pr = None                       # the model does not see lane lines here: treat the lane as unknown, never invent one
            if pl is not None and pr is not None:
                rec['lane'] = (pl, pr)
                y_bot = min(float(pl[:, 1].max()), float(pr[:, 1].max())) - 4
                xl = xr = None
                if a.ref_row:                     # a FIXED row: the offset no longer jumps when the visible end of the lines moves
                    xl, xr = L.corridor_x_at(pl, pr, a.ref_row * H)
                if xl is None or xr is None:
                    xl, xr = L.corridor_x_at(pl, pr, y_bot)
                if xl is not None and xr is not None and xr - xl > 0.05 * W:
                    rec['d_raw'] = (a.cam_x * W - 0.5 * (xl + xr)) / (xr - xl)
                    fl, fr_ = L.corridor_x_at(pl, pr, refrow.row(y_bot))
                    rec['lane_w_px'] = (fr_ - fl) if (fl is not None and fr_ is not None and fr_ > fl) else None
        if use_poth:
            r = PM.predict(fr, imgsz=a.pothole_imgsz, conf=a.pothole_conf, verbose=False)[0]
            boxes = [tuple(float(v) for v in b) for b in r.boxes.xyxy.cpu().numpy()]
            confs = [float(c) for c in r.boxes.conf.cpu().numpy()]
            keep = [(b, c) for b, c in zip(boxes, confs) if b[3] <= a.hood * H]
            tr = tracker.update([b for b, _ in keep])
            confmap = {tuple(b): c for b, c in keep}
            for tid, t_ in tr.items():
                b = t_['box']; entry = dict(id=tid, box=b, n=t_['n'], conf=confmap.get(tuple(b), 0.0), pos=None, inlane=None)
                if rec['lane'] is not None:
                    xl, xr = L.corridor_x_at(*rec['lane'], b[3])
                    if xl is not None and xr is not None and xr > xl:
                        ov = max(0.0, min(b[2], xr) - max(b[0], xl)) / max(1.0, b[2] - b[0])
                        entry['inlane'] = ov >= L.OVERLAP
                        if entry['inlane']:
                            entry['pos'], entry['frac'] = lane_position(xl, xr, 0.5 * (b[0] + b[2]))
                rec['boxes'].append(entry)
        frames.append(rec); i += 1
        if i % 25 == 0: print(f'processed {i}/{n_total}', flush=True)
    cap.release()
    if not frames: sys.exit('no frames read')

    # ---------------- pass 2: LDW + messages ----------------
    neutral = 0.0
    ds = [f['d_raw'] for f in frames if f['d_raw'] is not None]
    if use_lane and ds and not a.no_auto_center:
        neutral = float(np.median(ds))
    ldw = LDW(line=a.line_offset, ttlc_s=a.ttlc, lane_change=a.lane_change_offset, indicator_grace_s=a.indicator_grace)
    ind = parse_indicator(a.indicator, a.indicator_file or None)
    if ind: print('indicator ON ranges (s):', ind)
    events = []    # (t, kind, text, voice)
    announced = set()
    lcd = LaneChange()
    gapx = GapCrossing()
    gap_hold_until = -1.0
    gap_side, gap_side_t = None, -1e9      # side found by the snap rule: also names the lane change the width rule recognises a moment later
    last_lc_t = -1e9
    last_ev_t = -1e9                  # one LANE CHANGED event per change: the width rule and the snap rule often both see it (0.4-0.8 s apart)
    lc_starts = []
    for f in frames:
        if use_lane:
            d = None if f['d_raw'] is None else f['d_raw'] - neutral
            if f.get('unclear'):
                lcd.reset()
            lc_on, lc_side, lc_new = lcd.update(f['t'], f.get('lane_w_px'), d)
            gx = gapx.update(f['t'], d)
            if lc_new:
                last_lc_t = f['t']
            if gx and not lc_on and f['t'] - last_lc_t > 6.0:     # snapped back across the lane / crossed a line while the lane was lost
                lc_starts.append(gx[1])
                if f['t'] - last_ev_t >= 3.0:
                    events.append((gx[1], 'LANE_CHANGE', ('LANE CHANGED ' + gx[0]) if gx[0] else 'LANE CHANGED', '')); last_ev_t = f['t']
                gap_hold_until = f['t'] + 1.5; last_lc_t = f['t']; gap_side, gap_side_t = gx[0], f['t']
            if f['t'] < gap_hold_until and not lc_on:
                lc_on = True; lc_side = lc_side or gap_side
            if lc_on and not lc_side and f['t'] - gap_side_t < 6.0:
                lc_side = gap_side
            f['lc'], f['lc_side'] = lc_on, lc_side
            if lc_new:
                lc_starts.append(f['t'])
                if f['t'] - last_ev_t >= 3.0:
                    events.append((f['t'], 'LANE_CHANGE', ('LANE CHANGED ' + lc_side) if lc_side else 'LANE CHANGED', '')); last_ev_t = f['t']      # label only: no sound, no banner
                elif lc_side and events and events[-1][1] == 'LANE_CHANGE' and events[-1][2] == 'LANE CHANGED':
                    events[-1] = (events[-1][0], 'LANE_CHANGE', 'LANE CHANGED ' + lc_side, '')      # same change, the snap rule had no side, the width rule has
            st, ds_, ttlc, alert = ldw.update(f['t'], d, indicator_on(f['t'], ind), lane_change=lc_on)
            f['ldw'], f['d'], f['ttlc'] = st, ds_, ttlc
            if f.get('unclear'):
                f['ldw'] = 'NOT CLEAR'
            if alert:
                side = alert
                events.append((f['t'], 'LDW', f'LANE DEPARTURE {side}', ''))      # a ping only: no voice, no banner
        for b in f['boxes']:
            if b['n'] >= a.min_frames and b['id'] not in announced and b['inlane']:
                announced.add(b['id'])
                # one spoken/banner message per cluster: a second pothole within 1.5 s (often the same patch split in two
                # boxes) is still counted as a track but not announced again
                if any(e[1] == 'POTHOLE' and 0 <= f['t'] - e[0] < 1.5 for e in events):
                    continue
                txt = {'LEFT': 'POTHOLE LEFT', 'CENTRE': 'POTHOLE AHEAD - CENTRE', 'RIGHT': 'POTHOLE RIGHT'}[b['pos']]
                events.append((f['t'], 'POTHOLE', txt, txt.replace(' - CENTRE', ' centre').capitalize().replace('Pothole ahead centre', 'Pothole ahead, centre')))
    if lc_starts:                                           # an alert just before a lane change belongs to that lane change
        keep_t = set(drop_alerts_before_lane_change([e[0] for e in events if e[1] == 'LDW'], lc_starts))
        events = [e for e in events if e[1] != 'LDW' or e[0] in keep_t]
    events.sort()
    notes = {}
    for t, k, tx, _ in events:
        if k == 'LDW': notes[(t, k)] = classify_alert(t, frames, a.lane_change_offset)

    # the video is drawn after the whole clip is analysed, so one lane-change label can carry the same side from its first frame:
    # a side found a moment later (width rule after the snap rule) is copied back over the frames of the same label (no "LANE CHANGED" -> "LANE CHANGED LEFT" flicker)
    i0 = 0
    while i0 < len(frames):
        if frames[i0].get('lc'):
            i1 = i0
            while i1 + 1 < len(frames) and frames[i1 + 1].get('lc'):
                i1 += 1
            sides = [fr_.get('lc_side') for fr_ in frames[i0:i1 + 1] if fr_.get('lc_side')]
            if sides:
                for fr_ in frames[i0:i1 + 1]:
                    fr_['lc_side'] = sides[0]
            i0 = i1 + 1
        else:
            i0 += 1

    # ---------------- logs ----------------
    with open(a.csv, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['frame', 'time_s', 'lane_available', 'offset_lane_widths', 'ldw_state', 'ttlc_s', 'n_boxes', 'n_confirmed_in_lane'])
        for f in frames:
            w.writerow([f['i'], f'{f["t"]:.3f}', int(f['lane'] is not None), '' if f.get('d') is None else f'{f["d"]:.3f}',
                        f.get('ldw', ''), '' if f.get('ttlc') is None else f'{f["ttlc"]:.2f}', len(f['boxes']),
                        sum(1 for b in f['boxes'] if b['n'] >= a.min_frames and b['inlane'])])
    with open(a.events_out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['time_s', 'kind', 'message', 'note'])
        for t, k, tx, _ in events: w.writerow([f'{t:.2f}', k, tx, notes.get((t, k), '')])

    # ---------------- summary ----------------
    N = len(frames)
    print('\n=== SUMMARY ===')
    if use_lane:
        avail = sum(1 for f in frames if f['lane'] is not None)
        meas = sum(1 for f in frames if f['d_raw'] is not None)
        print(f'lane corridor available: {avail}/{N} frames ({100*avail/N:.0f}%) | offset measured: {meas}/{N}')
        if ds:
            dd = np.array([f['d'] for f in frames if f.get('d') is not None])
            print(f'offset (lane widths, + = right of centre, neutral {neutral:+.3f}): mean {dd.mean():+.3f}, '
                  f'P5 {np.percentile(dd,5):+.3f}, P95 {np.percentile(dd,95):+.3f}, max |d| {np.abs(dd).max():.3f}')
        unc = sum(1 for f in frames if f.get('unclear'))
        if unc:
            print(f'lane NOT CLEAR (the lane model did not see both lane lines): {unc}/{N} frames ({100*unc/N:.0f}%): no departure or lane-change claims there')
        states = {}
        for f in frames: states[f.get('ldw', '')] = states.get(f.get('ldw', ''), 0) + 1
        print('LDW states:', states, '| LDW alerts:', sum(1 for e in events if e[1] == 'LDW'))
    if use_poth:
        conf_ids = {b['id'] for f in frames for b in f['boxes'] if b['n'] >= a.min_frames}
        print(f'confirmed pothole tracks: {len(conf_ids)} | announced (in lane): {len(announced)}')
    for t, k, tx, _ in events: print(f'  {t:6.2f}s  {k:8s} {tx}' + (f'   [{notes[(t, k)]}]' if (t, k) in notes else ''))
    print('events ->', a.events_out, '| frame log ->', a.csv)
    if a.no_video: return

    # ---------------- render ----------------
    sys.path.insert(0, HERE)
    import advisory_layer as adv
    cap = cv2.VideoCapture(a.video)
    H0, W0 = frames[0]['H'], frames[0]['W']
    with tempfile.TemporaryDirectory() as tmp:
        tv = os.path.join(tmp, 'v.mp4')
        vw = cv2.VideoWriter(tv, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W0, H0))
        col = {'OK': (60, 200, 60), 'CAUTION': (0, 190, 255), 'WARNING': (0, 0, 230), 'SUPPRESSED': (170, 170, 170), 'INDICATOR': (255, 160, 60), 'LANE CHANGE': (255, 200, 0), 'UNAVAILABLE': (110, 110, 110), 'NOT CLEAR': (150, 150, 150), '': (60, 200, 60)}
        for f in frames:
            ok, fr = cap.read()
            if not ok: break
            if fr.shape[1] != W0: fr = cv2.resize(fr, (W0, H0))
            st = f.get('ldw', '')
            if f['lane'] is not None and not f.get('lc'):
                pl, pr = L.extend_edges(*f['lane'], a.lane_extend)
                poly = np.vstack((pl, pr[::-1])).astype(np.int32)
                ov = fr.copy(); cv2.fillPoly(ov, [poly], col.get(st, (60, 200, 60))); fr = cv2.addWeighted(ov, 0.28, fr, 0.72, 0)
                for c in (pl, pr): cv2.polylines(fr, [c.reshape(-1, 1, 2).astype(np.int32)], False, (60, 255, 80), 3, cv2.LINE_AA)
            for b in f['boxes']:
                if b['n'] < 2: continue
                x1, y1, x2, y2 = [int(v) for v in b['box']]
                c = (0, 200, 0) if b['inlane'] else ((0, 0, 220) if b['inlane'] is False else (180, 180, 180))
                lab = (b['pos'] + ' of lane') if b['inlane'] else ('off lane' if b['inlane'] is False else 'lane unknown')
                cv2.rectangle(fr, (x1, y1), (x2, y2), c, 2); cv2.putText(fr, lab, (x1, max(14, y1 - 6)), 0, 0.5, c, 2, cv2.LINE_AA)
            # panel + offset gauge
            cv2.rectangle(fr, (0, 0), (W0, 54), (15, 20, 25), -1)
            txt = ('LANE NOT CLEAR  (model sees no lane lines)' if st == 'NOT CLEAR' else f'LANE CHANGED {f.get("lc_side") or ""}'.strip() if st == 'LANE CHANGE' else f'LANE {st or "-"}') + ('' if f.get('d') is None else f'   offset {f["d"]:+.2f} lane widths') + ('' if f.get('ttlc') is None else f'   TTLC {f["ttlc"]:.1f}s')
            cv2.putText(fr, txt if use_lane else 'pothole mode', (10, 34), 0, 0.8 * W0 / 1280 + 0.25, col.get(st, (255, 255, 255)), 2, cv2.LINE_AA)
            if use_lane and f.get('d') is not None:
                gx0, gx1, gy = int(W0 * 0.3), int(W0 * 0.7), H0 - 18
                cv2.line(fr, (gx0, gy), (gx1, gy), (200, 200, 200), 2); cv2.line(fr, ((gx0 + gx1) // 2, gy - 8), ((gx0 + gx1) // 2, gy + 8), (200, 200, 200), 2)
                for s in (-a.line_offset, a.line_offset):
                    x = int((gx0 + gx1) / 2 + s / 0.5 * (gx1 - gx0) / 2); cv2.line(fr, (x, gy - 10), (x, gy + 10), (0, 0, 230), 3)
                x = int((gx0 + gx1) / 2 + max(-0.5, min(0.5, f['d'])) / 0.5 * (gx1 - gx0) / 2); cv2.circle(fr, (x, gy), 8, col.get(st, (255, 255, 255)), -1)
            if f.get('lc'):                                    # lane region switched off, big label instead
                lt = f'LANE CHANGED {f.get("lc_side") or ""}'.strip(); lf = 1.3 * max(min(W0, H0) / 700.0, 0.8)
                (tw, th), _ = cv2.getTextSize(lt, 0, lf, 4)
                cv2.putText(fr, lt, ((W0 - tw) // 2, int(H0 * 0.52)), 0, lf, (0, 0, 0), 8, cv2.LINE_AA)
                cv2.putText(fr, lt, ((W0 - tw) // 2, int(H0 * 0.52)), 0, lf, (255, 200, 0), 4, cv2.LINE_AA)
            cur = None
            for et, kind, text, _ in events:
                if kind not in ('LDW', 'LANE_CHANGE') and et <= f['t'] < et + 3.0: cur = (kind, text)       # lane departure / lane change: no banner
            if cur:
                y0 = int(H0 * 0.12); bh = int(60 * max(W0 / 1280, 0.6))
                ov = fr.copy(); cv2.rectangle(ov, (0, y0), (W0, y0 + bh), (0, 0, 220) if cur[0] == 'LDW' else (0, 140, 255), -1)
                fr = cv2.addWeighted(ov, 0.8, fr, 0.2, 0)
                fs = 1.0 * max(W0 / 1280, 0.6); (tw, th), _ = cv2.getTextSize(cur[1], 0, fs, 3)
                cv2.putText(fr, cur[1], ((W0 - tw) // 2, y0 + (bh + th) // 2), 0, fs, (255, 255, 255), 3, cv2.LINE_AA)
            vw.write(fr)
        vw.release(); cap.release()
        wav = os.path.join(tmp, 'a.wav'); has_voice = adv.make_audio([e for e in events if e[1] != 'LANE_CHANGE'], len(frames) / fps, wav, tmp)
        if shutil.which('ffmpeg'):
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tv, '-i', wav, '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-preset', 'fast', '-crf', '21', '-c:a', 'aac', '-shortest', a.out], check=True)
            print(f'saved {a.out} | voice: {"yes" if has_voice else "no (install espeak-ng) - chime only"}')
        else:
            shutil.copy(tv, a.out)
            print(f'saved {a.out} | NO SOUND: ffmpeg not found (video only)')


if __name__ == '__main__':
    main()
