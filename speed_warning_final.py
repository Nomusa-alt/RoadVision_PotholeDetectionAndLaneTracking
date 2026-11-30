"""Final offline pothole warning pipeline. Research/demo use only, not a safety device.

Runs detector/tracker once, overlays estimates and writes frame/event CSV.
Distance assumes calibrated flat-road geometry; warnings are *estimates*.
"""
import argparse
import csv
import math
import os
import bisect
from collections import deque
from scipy.optimize import linear_sum_assignment
from pathlib import Path

import cv2
import numpy as np
from speed_warning_legacy import load_detector, DistanceEstimator, iou


def speed_table(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            try:
                t = float(r['time_s'])
                v = float(r.get('speed_kmh') or r.get('gps_speed_kmh') or 'nan')
                src = r.get('source', 'ocr')
                if math.isfinite(t) and math.isfinite(v) and 0 <= v <= 220:
                    rows.append((t, v, src))
            except (ValueError, KeyError, TypeError):
                continue
    if not rows:
        raise ValueError(f'No valid speed readings in {path}')
    rows.sort(key=lambda x: x[0])
    # Duplicate timestamps can otherwise cause a zero-division in interpolation.
    unique = {}
    for row in rows: unique[row[0]] = row
    rows = list(unique.values())
    # Preserve missing intervals by allowing interpolation only between nearby valid samples.
    return rows


DIRECT_SOURCES = {'ocr', 'ocr_agreement', 'legacy_ocr', 'v3_ocr'}

def get_speed(t, samples, max_gap, mode='hold'):
    """Speed at time t.
    mode 'hold' (default): the last speed READ from the stamp at or before t (sample-and-hold). The stamp itself changes
        once per second, so this shows exactly what the on-screen stamp shows and never a number that was not displayed.
        Valid for up to max_gap seconds after the last sample, otherwise missing.
    mode 'linear': linear interpolation between neighbouring samples (smooth, but shows values the stamp never showed)."""
    if samples is None:
        return None, 'missing'
    times = [x[0] for x in samples]
    if mode == 'hold':
        j = bisect.bisect_right(times, t + 1e-6) - 1
        if j < 0 or t - samples[j][0] > max_gap:
            return None, 'missing'
        v, src = samples[j][1], samples[j][2]
        return v, ('stamp' if src in DIRECT_SOURCES else src)
    j = bisect.bisect_left(times, t)
    if j < len(samples) and abs(samples[j][0] - t) < 1e-6:
        return samples[j][1], samples[j][2]
    if j == 0 or j == len(samples):
        return None, 'missing'
    a, b = samples[j-1], samples[j]
    if b[0] - a[0] > max_gap:
        return None, 'missing'
    v = a[1] + (b[1] - a[1]) * (t-a[0]) / (b[0]-a[0])
    source = 'between_ocr' if a[2] in DIRECT_SOURCES and b[2] in DIRECT_SOURCES else 'interpolated'
    return v, source


class TrackManager:
    """Motion-aware one-to-one association with bounded missed-frame recovery.

    IDs are not ground-truth identities; evaluate fragmentation on annotated clips.
    """
    def __init__(self, votes=2, window=3, max_misses=8, iou_min=0.08):
        if not (1 <= votes <= window):
            raise ValueError('votes must be between 1 and window')
        self.votes, self.window, self.max_misses, self.iou_min = votes, window, max_misses, iou_min
        self.tracks = []
        self.next_id = 1

    @staticmethod
    def center(box):
        return np.array([(box[0]+box[2])/2, (box[1]+box[3])/2], dtype=float)

    def update(self, detections):
        for tr in self.tracks:
            tr['hits'].append(0)
            tr['misses'] += 1
        n, m = len(self.tracks), len(detections)
        matched_d = set()
        if n and m:
            cost = np.full((n, m), 1e5, dtype=float)
            for ti, tr in enumerate(self.tracks):
                tb = tr['box']; center = self.center(tb)
                pred = center + tr['velocity'] * min(tr['misses'], 5)
                tw = max(1., tb[2]-tb[0]); th = max(1., tb[3]-tb[1])
                for di, d in enumerate(detections):
                    db = d[:4]; dc = self.center(db)
                    dw = max(1., db[2]-db[0]); dh = max(1., db[3]-db[1])
                    # Compare predicted-position box with candidate box.
                    shift = pred - center
                    predicted_box = (tb[0]+shift[0],tb[1]+shift[1],tb[2]+shift[0],tb[3]+shift[1])
                    overlap = iou(predicted_box, db)
                    norm = max(tw, th, dw, dh, 20.)
                    displacement = np.linalg.norm(dc-pred)/norm
                    scale = max(tw/dw, dw/tw, th/dh, dh/th)
                    # Close moving boxes can match even with poor IoU, but not arbitrary jumps.
                    stale = tr['misses'] > 2
                    if scale <= (1.8 if stale else 2.8) and (overlap >= (0.25 if stale else self.iou_min) or displacement <= (0.30 if stale else 0.55)):
                        cost[ti, di] = 0.65*(1-overlap) + 0.35*displacement + 0.07*(scale-1)
            rows, cols = linear_sum_assignment(cost)
            for ti, di in zip(rows, cols):
                if cost[ti, di] >= 1e4: continue
                tr = self.tracks[ti]; d = detections[di]
                prev_center = self.center(tr['box']); new_center = self.center(d[:4])
                delta = (new_center-prev_center)/max(1, tr['misses'])
                tr['velocity'] = 0.6*tr['velocity'] + 0.4*delta
                tr['box'] = tuple(map(float,d[:4])); tr['conf'] = float(d[4])
                tr['hits'][-1] = 1; tr['misses'] = 0
                tr['observed'] += 1
                matched_d.add(di)
        for di, d in enumerate(detections):
            if di in matched_d: continue
            db = d[:4]
            # Avoid creating another ID for a near-identical existing detection.
            # Do not silently discard overlapping *unmatched* detections: they
            # may represent distinct adjacent potholes. YOLO performs NMS.
            self.tracks.append(dict(id=self.next_id, box=tuple(map(float,db)), conf=float(d[4]),
                                    hits=deque([1],maxlen=self.window), misses=0,
                                    velocity=np.zeros(2), observed=1))
            self.next_id += 1
        self.tracks = [tr for tr in self.tracks if tr['misses'] <= self.max_misses]
        return [tr for tr in self.tracks if tr['misses'] == 0 and sum(tr['hits']) >= self.votes]


def path_geometry(y, h, w, center, near_width, far_width, far_y, near_y):
    """Heuristic trapezoidal corridor; NOT a detected lane or calibrated trajectory."""
    alpha = float(np.clip((y / h - far_y) / (near_y - far_y), 0, 1))
    half_width = (far_width + alpha * (near_width - far_width)) / 2.0
    return w * (center - half_width), w * (center + half_width)


def in_path(box, h, w, args):
    # Bottom-center approximates the road contact location, not box center.
    x = (box[0] + box[2]) / 2.0
    left, right = path_geometry(box[3], h, w, args.path_center,
                                args.path_near_width, args.path_far_width,
                                args.path_far_y, args.path_near_y)
    return left <= x <= right


def hud_size(w, h):
    return max(0.52, w/1600, min(w, h)/900)


def plain_status(kmh, quiet_below, active_below, nearest):
    """One plain-English line for the top bar. nearest = (status, distance_m) of the closest pothole in the lane, or None."""
    if kmh is None:
        return 'Speed unknown: no pothole warnings'
    if kmh < quiet_below:
        return f'Driving slowly (below {quiet_below:g} km/h): warnings paused'
    if kmh >= active_below:
        return f'Speed {active_below:g} km/h or more: single potholes are only marked (rough-road warning is on)'
    if nearest is None:
        return 'No pothole ahead in your lane'
    st, d = nearest
    tail = {'BRAKE': 'cannot stop in time at this speed',
            'WARN': 'brake soon, little room left',
            'AHEAD': 'enough room to stop'}.get(st, '')
    return f'Nearest pothole {d:.1f} m ahead: {tail}'


def overlay(frame, lines, severity):
    colors = {'BRAKE': (0, 0, 220), 'WARN': (0, 165, 255), 'AHEAD': (0, 190, 0),
              'UNKNOWN': (160, 160, 160), 'STOPPED': (160, 160, 160), 'PASSIVE': (180, 180, 180), 'LOW_SPEED': (255, 170, 0)}
    h, w = frame.shape[:2]
    size = hud_size(w, h)                      # follows the picture size: a 1080x1920 clip gets text about 2x larger than before
    dy = max(24, int(31 * size))
    top = max(65, dy * (len(lines)+1))
    cv2.rectangle(frame, (0,0), (w, top), (24,24,24), -1)
    th = 2 if size < 1.0 else 3
    fit = size                                 # shrink only if the longest line would run off the picture
    for line in lines:
        tw = cv2.getTextSize(line[:110], cv2.FONT_HERSHEY_SIMPLEX, size, th)[0][0]
        if tw > w - 24:
            fit = min(fit, size * (w - 24) / tw)
    for k, line in enumerate(lines):
        cv2.putText(frame, line[:110], (12, (k+1)*dy), cv2.FONT_HERSHEY_SIMPLEX,
                    fit, (255,255,255), th, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video'); p.add_argument('--model', required=True)
    p.add_argument('--speed'); p.add_argument('--speed-const', type=float)
    p.add_argument('--out', default='result_v3_2.mp4'); p.add_argument('--log', default='frames_v3_2.csv')
    p.add_argument('--events', default='events_v3_2.csv')
    p.add_argument('--conf', type=float, default=0.25); p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--votes', type=int, default=2); p.add_argument('--window', type=int, default=3)
    p.add_argument('--max-misses', type=int, default=8); p.add_argument('--iou', type=float, default=0.08)
    p.add_argument('--cam-height', type=float, default=1.2)
    p.add_argument('--pitch', type=float, default=-8.0)
    p.add_argument('--hfov', type=float, default=55.0)
    p.add_argument('--dmin', type=float, default=3.0)
    p.add_argument('--max-dist', type=float, default=80.0)
    p.add_argument('--hood', type=float, default=0.80)
    p.add_argument('--tpr', type=float, default=1.5)
    p.add_argument('--tproc', type=float, default=0.4)
    p.add_argument('--mu', type=float, default=0.7)
    p.add_argument('--warn-buffer-s', type=float, default=2.0)
    p.add_argument('--active-below', type=float, default=40.0)
    p.add_argument('--hysteresis-kmh', type=float, default=2.0, help='the single-pothole banner window ends at --active-below and only comes back below it; a speed that jitters by less than this does not switch it on and off')
    p.add_argument('--quiet-below-kmh', type=float, default=0.0,
                   help='Below this speed no WARN/BRAKE alert, banner or voice is raised (the driver is already slow). '
                        'Potholes are still boxed and logged as LOW_SPEED. 0 = off.')
    p.add_argument('--speed-max-gap', type=float, default=2.5,
                   help='Maximum time between neighboring valid OCR speed samples (hold: seconds a reading stays valid)')
    p.add_argument('--speed-mode', choices=['hold', 'linear'], default='hold',
                   help='hold = show the last speed read from the stamp (default, matches the on-screen stamp); linear = interpolate')
    p.add_argument('--calib', type=float, nargs=4, metavar=('Y1','D1','Y2','D2'),
                   help='Two measured image rows and distances (pixels, metres)')
    p.add_argument('--no-guides', action='store_true')
    p.add_argument('--path-center', type=float, default=0.5, help='Approximate road-path centre, fraction of width')
    p.add_argument('--path-width', type=float, default=1.0, help='Approximate path width fraction; 1 disables filtering')
    p.add_argument('--lane-module', help='Python file with in_lane(frame, box) -> True/False/None (None = lane unknown). '
                                         'Potholes outside the lane are logged as OFF_PATH and never alarm.')
    p.add_argument('--path-near-width', type=float, default=0.68,
                   help='Heuristic corridor width at near image row (fraction of image)')
    p.add_argument('--path-far-width', type=float, default=0.24,
                   help='Heuristic corridor width at far image row (fraction of image)')
    p.add_argument('--path-far-y', type=float, default=0.25)
    p.add_argument('--path-near-y', type=float, default=0.80)
    p.add_argument('--path-filter', action='store_true',
                   help='Enable experimental trapezoidal driving-path filter')
    p.add_argument('--alert-cooldown-s', type=float, default=4.0,
                   help='Suppress repeat alerts for a track within this interval')
    p.add_argument('--stamp-check', action='store_true', help='draw a box with an enlarged crop of the speed stamp of the ORIGINAL video next to the speed value in use, so the OCR can be compared with the stamp (the top bar hides the stamp)')
    p.add_argument('--stamp-roi', type=int, nargs=4, metavar=('X0','Y0','X1','Y1'), help='position of the stamp for --stamp-check (default: saved next to the speed file, else searched)')
    p.add_argument('--preview', help='write the current frame (<=640 px wide) to this JPEG every 5 frames, for a live preview')
    p.add_argument('--alert-frames', type=int, default=3, help='Consecutive warning frames required before displaying WARN/BRAKE')
    a = p.parse_args()
    if a.speed is None and a.speed_const is None:
        p.error('Supply --speed CSV or --speed-const KMH')
    if not 0 < a.path_width <= 1 or not 0 <= a.path_center <= 1 or a.alert_frames < 1:
        p.error('Invalid path/alert parameters')
    if not (0 < a.path_far_width <= 1 and 0 < a.path_near_width <= 1
            and 0 <= a.path_far_y < a.path_near_y <= 1 and a.alert_cooldown_s >= 0):
        p.error('Invalid corridor/cooldown parameters')
    if a.mu <= 0 or a.cam_height <= 0 or not 0 < a.hfov < 180 or a.speed_max_gap <= 0:
        p.error('Invalid physical parameters')
    if not 0 < a.hood <= 1 or a.dmin < 0 or a.max_dist <= a.dmin:
        p.error('Invalid image exclusion parameters')
    if a.speed_const is not None and not 0 <= a.speed_const <= 220:
        p.error('Invalid constant speed')
    in_lane = None
    if a.lane_module:
        import importlib.util
        spec = importlib.util.spec_from_file_location('lane_hook', a.lane_module)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        in_lane = mod.in_lane
        lane_update = getattr(mod, 'lane_update', None)
        lane_set_camera = getattr(mod, 'set_camera', None)
        lane_overlay = getattr(mod, 'lane_overlay', None)
        lane_set_video = getattr(mod, 'set_video', None)
    else:
        lane_update = lane_overlay = lane_set_camera = lane_set_video = None
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit('Cannot open video: ' + a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise SystemExit('Video has invalid FPS')
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        raise SystemExit('Video dimensions invalid')
    estimator = DistanceEstimator(w, h, a.cam_height, a.pitch, a.hfov)
    if a.calib:
        from scipy.optimize import least_squares
        y1,d1,y2,d2 = a.calib
        if d1 <= 0 or d2 <= 0:
            p.error('Calibration distances must be positive')
        def residual(params):
            e = DistanceEstimator(w,h,params[0],params[1],a.hfov)
            return [(e.estimate(y1) or 1e3)-d1, (e.estimate(y2) or 1e3)-d2]
        fit = least_squares(residual, [a.cam_height, a.pitch], bounds=([0.4,-20],[3.5,45]))
        estimator = DistanceEstimator(w,h,float(fit.x[0]),float(fit.x[1]),a.hfov)
        print(f'Calibrated height={estimator.h:.3f}m pitch={math.degrees(estimator.pitch):.2f}deg; residual={np.linalg.norm(fit.fun):.2f}m')
    if lane_set_video is not None:
        lane_set_video(fps, w, h)        # optional hook: lets a lane module turn frame numbers into seconds
    print(f'Camera estimate: height={estimator.h:.2f}m, pitch={math.degrees(estimator.pitch):.1f}deg, HFOV={a.hfov:.1f}deg')
    print('WARNING: distance and TTC are unvalidated estimates until checked against measured ground truth.')
    speeds = speed_table(a.speed) if a.speed and a.speed_const is None else None
    detector = load_detector(a.model, a.conf, a.imgsz, fps=fps,
                             speed_kmh=a.speed_const if a.speed_const is not None else 40.0)
    tracker = TrackManager(a.votes, a.window, a.max_misses, a.iou)
    for dest in [a.out, a.log, a.events]:
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    inset = None
    if a.stamp_check and a.speed and a.speed_const is None:
        import stamp_inset
        sbox = stamp_inset.load_roi(a.speed, a.video, a.stamp_roi)
        if sbox:
            inset = stamp_inset.StampInset(sbox, w, h)
            print(f'Speed stamp check box: stamp at {sbox}')
        else:
            print('Speed stamp check box: the stamp could not be located, no box drawn')
    if not writer.isOpened():
        raise SystemExit('Could not open output video writer: ' + a.out)
    summary = {}
    warning_streak = {}
    brake_streak = {}
    max_active_tracks = 0
    dist_skipped = set(); dist_near = set(); dist_far = set(); dist_ever_ok = set()
    last_announced = {}
    alert_counts = {'WARN': 0, 'BRAKE': 0}
    columns = ['frame','time_s','speed_kmh','speed_source','track_id','confidence',
               'distance_m','ttc_s','stopping_distance_m','margin_s','status','alert_active','in_path','lane_state','alert_new','alert_suppressed','x1','y1','x2','y2']
    frames_seen = 0
    active_state = False
    with open(a.log,'w',newline='') as logfile:
        log = csv.DictWriter(logfile, fieldnames=columns); log.writeheader()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                stamp_crop = inset.grab(frame) if inset is not None else None      # clean copy before anything is drawn
                t = frames_seen / fps
                if a.speed_const is not None:
                    kmh, speed_source = a.speed_const, 'constant'
                else:
                    kmh, speed_source = get_speed(t, speeds, a.speed_max_gap, a.speed_mode)
                v = kmh / 3.6 if kmh is not None else None
                ssd = v*(a.tpr+a.tproc) + v*v/(2*a.mu*9.81) if v is not None else None
                if kmh is None:
                    active_state = False
                elif active_state:
                    active_state = kmh < a.active_below + a.hysteresis_kmh      # stays on until clearly above the limit
                else:
                    active_state = kmh < a.active_below
                active = active_state
                if lane_set_camera is not None:
                    lane_set_camera(estimator)    # ground-plane (bird's-eye) geometry uses the same camera numbers as the distance
                if lane_update is not None:
                    lane_update(frame)           # advance the lane tracker on EVERY frame, before anything is drawn
                dets = [d for d in detector(frame) if d[3] <= a.hood*h]
                tracks = tracker.update(dets)
                # Warning evidence must be consecutive and tied to the same
                # severity; no carryover through a missing detection.
                visible_ids = {tr['id'] for tr in tracks}
                for old_id in list(warning_streak):
                    if old_id not in visible_ids:
                        warning_streak.pop(old_id, None)
                        brake_streak.pop(old_id, None)
                max_active_tracks = max(max_active_tracks, len(tracks))
                top_status = 'AHEAD'
                rank = {'AHEAD':0,'LOW_SPEED':0,'STOPPED':0,'PASSIVE':0,'OFF_PATH':0,'UNKNOWN':1,'WARN':2,'BRAKE':3}
                bev_items = []
                nearest = None                           # closest pothole in the lane that is being judged
                for tr in tracks:
                    box = tr['box']
                    bx = (box[0]+box[2])/(2*w)
                    # Preserve original rectangular option when path filter is off.
                    inside = in_path(box, h, w, a) if a.path_filter else abs(bx-a.path_center) <= a.path_width/2
                    dist = estimator.estimate(box[3])
                    if dist is None or not a.dmin <= dist <= a.max_dist:
                        dist_skipped.add(tr['id'])      # counted and reported at the end: the camera numbers may not fit this video
                        if dist is not None and dist < a.dmin:
                            dist_near.add(tr['id'])
                        else:
                            dist_far.add(tr['id'])          # beyond max-dist, or no distance at all (box above the horizon)
                        continue
                    dist_ever_ok.add(tr['id'])
                    lane_state = ''
                    if inside and in_lane is not None:
                        lv = in_lane(frame, box)
                        lane_state = 'UNKNOWN' if lv is None else ('IN' if lv else 'OUT')
                        inside = lv is not False      # None (lane unknown) counts as inside
                    ttc = margin = None
                    if v is None:
                        status = 'UNKNOWN'
                    elif v < 0.8:
                        status = 'STOPPED'
                    else:
                        ttc = dist/v
                        margin = (dist-ssd)/v
                        status = 'BRAKE' if margin <= 0 else ('WARN' if margin <= a.warn_buffer_s else 'AHEAD')
                    shown = status if active else ('UNKNOWN' if kmh is None else 'PASSIVE')
                    if shown in ('WARN','BRAKE','AHEAD') and kmh is not None and kmh < a.quiet_below_kmh:
                        shown = 'LOW_SPEED'     # already slow: still boxed and logged, never alarms
                    if not inside:
                        shown = 'OFF_PATH'      # logged and drawn grey, never raises an alert
                    tid = tr['id']
                    if shown in ('BRAKE','WARN'):
                        warning_streak[tid] = warning_streak.get(tid,0)+1          # any warning level
                        brake_streak[tid] = brake_streak.get(tid,0)+1 if shown == 'BRAKE' else 0
                        if shown == 'BRAKE' and brake_streak[tid] < a.alert_frames:
                            # BRAKE needs its own confirmation, but never drops below a confirmed WARN
                            shown = 'WARN' if warning_streak[tid] >= a.alert_frames else 'AHEAD'
                        elif shown == 'WARN' and warning_streak[tid] < a.alert_frames:
                            shown = 'AHEAD'
                    else:
                        warning_streak[tid] = 0
                        brake_streak[tid] = 0
                    # Alert events are edge-triggered and per-track cooldown-limited.
                    # The visual risk state remains visible; only new alerts are suppressed.
                    new_alert = 0
                    suppressed = 0
                    if shown in ('WARN', 'BRAKE'):
                        previous = last_announced.get(tid)
                        escalated = previous is not None and rank[shown] > rank.get(previous[1], 0)
                        # a first alert and any escalation (WARN -> BRAKE) are announced at once;
                        # only a repeat at the same level waits for the cooldown
                        if previous is None or escalated or t - previous[0] >= a.alert_cooldown_s:
                            new_alert = 1
                            last_announced[tid] = (t, shown)
                            alert_counts[shown] += 1
                        else:
                            suppressed = 1
                    if rank[shown] > rank[top_status]: top_status = shown
                    if shown in ('BRAKE','WARN','AHEAD') and (nearest is None or dist < nearest[1]): nearest = (status, dist)      # the physical verdict (margin), not the 3-frame display state, so the text never says 'enough room' for a pothole that is already too close
                    tid = tr['id']
                    rec = summary.setdefault(tid, dict(first_t=t, first_d=dist, first_speed=kmh,
                                                      first_warning_t='', first_warning_d='', n=0, last_t=t, max_status='AHEAD', alerts=0))
                    rec['n'] += 1
                    rec['alerts'] += new_alert
                    rec['last_t'] = t
                    if rank[shown] > rank[rec['max_status']]: rec['max_status'] = shown
                    if shown in ('BRAKE','WARN') and rec['first_warning_t'] == '':
                        rec['first_warning_t'], rec['first_warning_d'] = round(t,3),round(dist,2)
                    log.writerow(dict(frame=frames_seen,time_s=f'{t:.3f}',
                                      speed_kmh='' if kmh is None else f'{kmh:.2f}', speed_source=speed_source,
                                      track_id=tid,confidence=f'{tr["conf"]:.3f}',distance_m=f'{dist:.2f}',
                                      ttc_s='' if ttc is None else f'{ttc:.2f}',
                                      stopping_distance_m='' if ssd is None else f'{ssd:.2f}',
                                      margin_s='' if margin is None else f'{margin:.2f}',
                                      status=shown,alert_active=int(active),in_path=int(inside),lane_state=lane_state,
                                      alert_new=new_alert,alert_suppressed=suppressed,x1=int(box[0]),y1=int(box[1]),x2=int(box[2]),y2=int(box[3])))
                    bev_items.append((box, shown, tid, lane_state))
                    x1,y1,x2,y2 = [int(q) for q in box]
                    color = {'BRAKE':(0,0,255),'WARN':(0,165,255),'AHEAD':(0,200,0),'OFF_PATH':(200,200,200),
                             'PASSIVE':(150,150,150),'UNKNOWN':(170,170,170),'STOPPED':(170,170,170),'LOW_SPEED':(255,170,0)}[shown]
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,max(2, min(w,h)//300))
                    label = f'#{tid} {dist:.1f}m '+(f'TTC {ttc:.1f}s ' if ttc is not None else '')+shown.replace('_',' ')
                    if lane_state:
                        label += {'IN':' | IN LANE','OUT':' | OFF LANE','UNKNOWN':' | LANE?'}[lane_state]
                    lab_size = max(0.45, w/1800, min(w,h)/1000)
                    cv2.putText(frame,label,(max(0,x1),max(55,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,
                                lab_size,color,2 if lab_size < 0.9 else 3,cv2.LINE_AA)
                if lane_overlay is not None:
                    lane_overlay(frame, bev_items)
                if a.path_filter:
                    for frac in np.linspace(a.path_far_y, a.path_near_y, 12):
                        yy = int(frac * h)
                        xl, xr = path_geometry(yy, h, w, a.path_center,
                                               a.path_near_width, a.path_far_width,
                                               a.path_far_y, a.path_near_y)
                        if frac > a.path_far_y:
                            cv2.circle(frame, (int(xl), yy), 2, (255, 255, 0), -1)
                            cv2.circle(frame, (int(xr), yy), 2, (255, 255, 0), -1)
                if not a.no_guides:
                    for distance in (3,5,8,12,20):
                        y = int(estimator.row_at(distance))
                        if 65 < y < h:
                            cv2.line(frame,(0,y),(18,y),(255,255,255),1)
                            cv2.putText(frame,f'{distance}m',(20,y+3),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1)
                hud = [(f'Speed: {kmh:.0f} km/h' + (' (assumed, not measured)' if speed_source == 'constant' else '')) if kmh is not None else 'Speed unknown: pothole warnings off',
                       f'Stopping distance at this speed: {ssd:.1f} m' if ssd is not None else 'Stopping distance unavailable',
                       plain_status(kmh, a.quiet_below_kmh, a.active_below, nearest)]
                overlay(frame,hud,top_status)
                if inset is not None:
                    inset.draw(frame, stamp_crop, kmh)
                writer.write(frame)
                if a.preview and frames_seen % 5 == 0:
                    try:
                        pv = frame if w <= 640 else cv2.resize(frame, (640, int(h * 640 / w)))
                        tmp_pv = a.preview + '.tmp.jpg'
                        cv2.imwrite(tmp_pv, pv, [cv2.IMWRITE_JPEG_QUALITY, 80]); os.replace(tmp_pv, a.preview)
                    except Exception:
                        pass
                frames_seen += 1
                if frames_seen % 25 == 0: print(f'Processed {frames_seen} frames',flush=True)
        finally:
            cap.release(); writer.release()
    with open(a.events,'w',newline='') as f:
        fieldnames = ['track_id','first_time_s','first_distance_m','first_speed_kmh',
                      'first_warning_time_s','first_warning_distance_m','observed_frames','last_time_s','max_status','new_alerts']
        out = csv.DictWriter(f,fieldnames=fieldnames); out.writeheader()
        for tid,r in sorted(summary.items()):
            out.writerow(dict(track_id=tid,first_time_s=f'{r["first_t"]:.3f}',
                              first_distance_m=f'{r["first_d"]:.2f}',
                              first_speed_kmh='' if r['first_speed'] is None else f'{r["first_speed"]:.1f}',
                              first_warning_time_s=r['first_warning_t'],
                              first_warning_distance_m=r['first_warning_d'],observed_frames=r['n'],
                              last_time_s=f"{r['last_t']:.3f}",max_status=r['max_status'],new_alerts=r['alerts']))
    print(f'Done: {frames_seen} frames, {len(summary)} confirmed track IDs (not ground-truth pothole count).')
    # Every pothole you drive towards ends up closer than dmin for its last frames, so those do NOT count: only tracks that were NEVER inside the window are reported.
    never = dist_skipped - dist_ever_ok
    print(f'Distance outside {a.dmin:g}-{a.max_dist:g} m (not drawn, not logged): {len(never)} confirmed track IDs (closer than {a.dmin:g} m: {len(dist_near - dist_ever_ok)}, farther than {a.max_dist:g} m or above the horizon: {len(dist_far - dist_ever_ok)})'
          f' | tracks that only passed under {a.dmin:g} m in their last frames (normal): {len(dist_skipped & dist_ever_ok)}')
    print(f'Maximum simultaneously confirmed tracks: {max_active_tracks}')
    print(f'New alert events (per-track cooldown): {alert_counts}')
    print('Path filter:', 'HEURISTIC ON (not lane tracking)' if a.path_filter else 'OFF')
    print('Video:',a.out,'\nFrame log:',a.log,'\nEvent log:',a.events)

if __name__ == '__main__':
    main()
