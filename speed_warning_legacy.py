"""Run the pothole model on a video and use the vehicle speed to decide when to warn.
Uses the project's own design numbers by default (report sections 3.2, 4.1, 4.2 and the revised SSD):
  camera h = 1.5 m, pitch 27 deg, HFOV 90 deg  ->  distance from the pothole's bottom edge row (pinhole + pitch)
  near-field exclusion d_min = 3.0 m           ->  detections closer than this are ignored (bonnet / bumper)
  SSD_corrected = v*(t_pr + t_proc) + v^2/(2*mu*g),  t_pr = 1.5 s, t_proc = 0.4 s, mu = 0.7 (dry)

  python speed_warning.py VIDEO --model best.pt --speed speed.csv
      [--conf 0.15] [--imgsz 960] [--active-below 60] [--dmin 3.0]
      [--cam-height 1.5] [--pitch 27] [--hfov 90]       project geometry (use the real mount numbers if different)
      [--tpr 1.5] [--tproc 0.4] [--mu 0.7]
      [--selfcalib]                                     camera is NOT the project's (e.g. a level dashcam): fit it from the video
      [--calib Y1 D1 Y2 D2]                             or from two tape-measured marks
      [--speed-const KMH] [--out result.mp4] [--log events.csv]
"""
import argparse, csv, math
from collections import deque
import cv2, numpy as np

# ---------------------------------------------------------------- detector
def load_detector(path, conf, imgsz, fps=25.0, speed_kmh=40.0):
    if path == 'fake':                                   # synthetic potholes that obey the real geometry, only for testing
        rng = np.random.default_rng(0); state = {'i': 0}
        v = speed_kmh / 3.6; h_t, p_t = 1.4, math.radians(2.0)
        def run(frame):
            H, W = frame.shape[:2]; i = state['i']; state['i'] += 1; out = []
            fy = (W / 2) / math.tan(math.radians(90.0) / 2)
            for k0, xc in ((0, 0.45), (40, 0.6), (95, 0.5)):
                j = (i - k0) % 150; d = 16.0 - v * j / fps
                if 3.0 < d <= 16.0 and i >= k0:
                    y = H / 2 + fy * math.tan(math.atan(h_t / d) - p_t) + rng.normal(0, 1.0); wpx = 2600.0 / d / 3.0
                    out.append((W * xc - wpx, y - wpx * 0.4, W * xc + wpx, y, 0.6))
            return out
        return run
    from ultralytics import YOLO
    model = YOLO(path)
    def run(frame):
        r = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0: return []
        xyxy = b.xyxy.cpu().numpy(); cf = b.conf.cpu().numpy()
        return [(*xyxy[i], float(cf[i])) for i in range(len(cf))]
    return run

# ---------------------------------------------------------------- speed
def load_speed(path):
    ts, vs = [], []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            v = r.get('speed_kmh') or r.get('gps_speed_kmh') or ''
            if v != '': ts.append(float(r['time_s'])); vs.append(float(v))
    if not ts: raise SystemExit('no speed values found in ' + path)
    return np.array(ts), np.array(vs)

# ---------------------------------------------------------------- tracking (3-of-5 voting)
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0

class Tracks:
    def __init__(self): self.t, self.next = [], 1
    def update(self, dets):
        for tr in self.t: tr['hist'].append(0)
        used = set()
        for d in sorted(dets, key=lambda z: -z[4]):
            best, bi = 0.15, None
            for k, tr in enumerate(self.t):
                if k in used: continue
                v = iou(d[:4], tr['box'])
                cxd, cyd = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2; cxt, cyt = (tr['box'][0] + tr['box'][2]) / 2, (tr['box'][1] + tr['box'][3]) / 2
                size = max(tr['box'][2] - tr['box'][0], tr['box'][3] - tr['box'][1], d[2] - d[0], d[3] - d[1], 1)
                if math.hypot(cxd - cxt, cyd - cyt) < 0.9 * size: v = max(v, 0.16)      # close enough = same pothole
                if v > best: best, bi = v, k
            if bi is None:
                self.t.append({'id': self.next, 'box': d[:4], 'conf': d[4], 'hist': deque([1], maxlen=5), 'miss': 0, 'born': True, 'sum': None})
                used.add(len(self.t) - 1); self.next += 1
            else:
                tr = self.t[bi]; tr['box'] = d[:4]; tr['conf'] = d[4]; tr['hist'][-1] = 1; tr['miss'] = 0; used.add(bi)
        for tr in self.t:
            if tr['hist'][-1] == 0: tr['miss'] += 1
        self.t = [tr for tr in self.t if tr['miss'] <= 3]
        return [tr for tr in self.t if sum(tr['hist']) >= 3 and tr['miss'] == 0]   # confirmed: seen in 3 of last 5 frames

# ---------------------------------------------------------------- distance estimator (same model as your DistanceEstimator)
class DistanceEstimator:
    """Flat road, one camera. d = camera_height / tan(pitch + atan((y_bottom - cy) / fy)).
    pitch = how far the camera is tilted down. Same maths as your pothole-only script."""
    def __init__(self, W, H, cam_height, pitch_deg, hfov_deg):
        self.H, self.cy = H, H / 2.0
        self.fy = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)     # same as your vfov/fy formula for square pixels
        self.h, self.pitch = cam_height, math.radians(pitch_deg)
    def horizon_row(self): return self.cy - self.fy * math.tan(self.pitch)
    def row_at(self, d): return self.cy + self.fy * math.tan(math.atan(self.h / d) - self.pitch)
    def estimate(self, y_bottom):
        theta = self.pitch + math.atan2(y_bottom - self.cy, self.fy)
        if theta <= math.radians(1.0): return None
        d = self.h / math.tan(theta)
        return float(d) if math.isfinite(d) and d > 0 else None

def fit_camera(tracks, W, H, hfov_deg, h0, pitch0):
    """SELF-CALIBRATION. A pothole is fixed on the road, so (distance to it + distance the car has driven) stays the
    same in every frame where we see it. Find the camera height and pitch that make that true for all potholes.
    It uses the same distance formula; it only chooses its two unknown numbers. Needs the speed, nothing else."""
    from scipy.optimize import least_squares
    cy = H / 2.0; fy = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    def res(p):
        h, pit = p[0], math.radians(p[1]); r = []
        for y, S in tracks:
            th = np.maximum(pit + np.arctan((y - cy) / fy), math.radians(1.0))
            q = h / np.tan(th) + S
            r.append(q - q.mean())
        return np.concatenate(r)
    lo, hi = [0.4, -8.0], [3.5, 45.0]
    sol = least_squares(res, [h0, min(max(pitch0, -7.0), 44.0)], bounds=(lo, hi), loss='soft_l1', f_scale=0.5)
    h, pit = sol.x
    bound = h < lo[0] * 1.05 or h > hi[0] * 0.97 or pit < lo[1] + 0.3 or pit > hi[1] - 0.3
    return float(h), float(pit), float(np.sqrt(np.mean(res(sol.x) ** 2))), bound

# ---------------------------------------------------------------- main
COL = {'BRAKE': (0, 0, 255), 'WARN': (0, 165, 255), 'AHEAD': (0, 200, 0), 'LOGGED': (170, 170, 170), 'STOPPED': (200, 200, 0)}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('--model', required=True)
    ap.add_argument('--speed'); ap.add_argument('--speed-const', type=float)
    ap.add_argument('--conf', type=float, default=0.15); ap.add_argument('--imgsz', type=int, default=960)
    ap.add_argument('--tpr', type=float, default=1.5, help='driver perception-reaction time (s)')
    ap.add_argument('--tproc', type=float, default=0.4, help='system processing latency (s)')
    ap.add_argument('--mu', type=float, default=0.7, help='tyre-road friction (0.7 dry, 0.4 wet)')
    ap.add_argument('--pitch', type=float, default=27.0, help='camera pitch below horizontal (deg)')
    ap.add_argument('--dmin', type=float, default=3.0, help='near-field exclusion distance (m)')
    ap.add_argument('--active-below', type=float, default=60.0)
    ap.add_argument('--cam-height', type=float, default=1.5); ap.add_argument('--hfov', type=float, default=90.0)
    ap.add_argument('--calib', type=float, nargs=4, metavar=('Y1', 'D1', 'Y2', 'D2'))
    ap.add_argument('--selfcalib', action='store_true', help='work out the camera numbers from the video itself (potholes + speed)')
    ap.add_argument('--fake-speed', type=float, default=40.0, help=argparse.SUPPRESS)
    ap.add_argument('--max-dist', type=float, default=80.0)
    ap.add_argument('--hood', type=float, default=1.0, help='ignore detections whose bottom edge is below this fraction of the frame height (car bonnet)')
    ap.add_argument('--no-guides', action='store_true', help='hide the distance ticks drawn on the left edge')
    ap.add_argument('--out', default='result.mp4'); ap.add_argument('--log', default='events.csv')
    a = ap.parse_args()
    if a.speed is None and a.speed_const is None: raise SystemExit('give --speed speed.csv or --speed-const KMH')

    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    est = DistanceEstimator(W, H, a.cam_height, a.pitch, a.hfov)
    if a.calib:
        from scipy.optimize import least_squares
        y1, d1, y2, d2 = a.calib
        def _r(p):
            e = DistanceEstimator(W, H, p[0], p[1], a.hfov)
            return [(e.estimate(y1) or 99.0) - d1, (e.estimate(y2) or 99.0) - d2]
        sol = least_squares(_r, [a.cam_height, a.pitch], bounds=([0.4, -8.0], [3.5, 45.0]))
        est = DistanceEstimator(W, H, float(sol.x[0]), float(sol.x[1]), a.hfov)
        how = f'camera from your two marks: height {est.h:.2f} m, pitch {math.degrees(est.pitch):.1f} deg (horizon row {est.horizon_row():.0f})'
    else:
        how = (f'PROJECT camera: h={a.cam_height} m, pitch={a.pitch:g} deg, HFOV={a.hfov:g} deg (horizon row {est.horizon_row():.0f}), '
               f'near-field exclusion d_min={a.dmin:g} m')
    def dist_of(yb): return est.estimate(yb)
    print(f'video {W}x{H} @ {fps:.1f} fps, {n} frames | {how}')
    spd_t, spd_v = (load_speed(a.speed) if a.speed else (None, None))
    detect = load_detector(a.model, a.conf, a.imgsz, fps, a.fake_speed)

    # ---------- pass 1: detect + track every frame, remember what was seen
    tracker = Tracks(); per_frame = []; S = 0.0; trk_pts = {}
    for i in range(n):
        ok, f = cap.read()
        if not ok: break
        t = i / fps
        kmh = a.speed_const if a.speed_const is not None else float(np.interp(t, spd_t, spd_v))
        S += kmh / 3.6 / fps
        seen = []
        for tr in tracker.update([d for d in detect(f) if d[3] <= a.hood * H]):
            box = tuple(float(z) for z in tr['box']); seen.append((tr['id'], box, tr['conf']))
            trk_pts.setdefault(tr['id'], []).append((box[3], S, kmh))
        per_frame.append((t, kmh, seen))
    cap.release()

    # ---------- optional: calibrate from the footage itself
    if a.selfcalib and not a.calib:
        use = []
        for tid, pts in trk_pts.items():
            y = np.array([p[0] for p in pts]); Sx = np.array([p[1] for p in pts]); vv = np.array([p[2] for p in pts])
            if len(y) >= 8 and (y.max() - y.min()) >= 12 and vv.mean() >= 8 and Sx[-1] - Sx[0] >= 1.0: use.append((y, Sx))
        npts = sum(len(u[0]) for u in use)
        if len(use) < 3 or npts < 40:
            print(f'\nself-calibration skipped: only {len(use)} usable potholes / {npts} detections (need 3+ potholes seen while moving).')
        else:
            hf, pf, rms, bound = fit_camera(use, W, H, a.hfov, est.h, math.degrees(est.pitch))
            e2 = DistanceEstimator(W, H, hf, pf, a.hfov)
            print(f'\nself-calibration from {len(use)} potholes / {npts} detections: camera height {hf:.2f} m, pitch {pf:.1f} deg, '
                  f'horizon row {e2.horizon_row():.0f}  (fit error {rms:.2f} m){"  <-- hit a limit, do not trust" if bound else ""}')
            if rms > 1.0 or bound: print('  the fit is poor, so the project camera numbers stay in use; treat distances as rough.')
            else:
                est = e2
                print(f'  using these numbers (same distance formula as the project; HFOV assumed {a.hfov:g} deg, so the height is an effective value).')

    # ---------- pass 2: distances, status, drawing
    cap = cv2.VideoCapture(a.video)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    sc = max(0.4, W / 1000.0) * 1.1; th = max(1, int(round(sc * 2)))
    log = open(a.log, 'w', newline=''); lw = csv.writer(log)
    lw.writerow(['time_s', 'speed_kmh', 'mode', 'pothole_id', 'conf', 'distance_m', 'ttc_s', 'warn_distance_m', 'margin_s', 'status'])
    summ = {}; excluded = 0
    for (t, kmh, seen) in per_frame:
        ok, f = cap.read()
        if not ok: break
        v = kmh / 3.6; active = kmh < a.active_below
        d_warn = v * (a.tpr + a.tproc) + v * v / (2 * a.mu * 9.81)
        for (tid, box, tconf) in seen:
            x1, y1, x2, y2 = [int(z) for z in box]
            yb = box[3]
            dist = dist_of(yb)
            if dist is not None and dist < a.dmin: excluded += 1; continue          # near-field exclusion
            if dist is not None and dist > a.max_dist: dist = None
            if dist is None or v < 0.8: status = 'STOPPED' if v < 0.8 else 'AHEAD'; ttc = margin = None
            else:
                ttc = dist / v; margin = (dist - d_warn) / v
                status = 'BRAKE' if margin <= 0 else ('WARN' if margin <= 2.0 else 'AHEAD')
            shown = status if active else 'LOGGED'
            lw.writerow([f'{t:.2f}', f'{kmh:.1f}', 'ACTIVE' if active else 'PASSIVE', tid, f'{tconf:.2f}',
                         f'{dist:.1f}' if dist else '', f'{ttc:.2f}' if ttc else '', f'{d_warn:.1f}', f'{margin:.2f}' if margin is not None else '', status])
            s = summ.setdefault(tid, {'first_t': t, 'first_d': dist, 'first_v': kmh, 'min_d': dist, 'warn_t': None, 'warn_d': None, 'warn_ttc': None,
                                      'brake_t': None, 'n': 0, 'mode_at_warn': None})
            s['n'] += 1
            if dist is not None and (s['min_d'] is None or dist < s['min_d']): s['min_d'] = dist
            if status in ('WARN', 'BRAKE') and s['warn_t'] is None:
                s.update(warn_t=t, warn_d=dist, warn_ttc=ttc, mode_at_warn='ACTIVE' if active else 'PASSIVE')
            if status == 'BRAKE' and s['brake_t'] is None: s['brake_t'] = t
            c = COL[shown]
            cv2.rectangle(f, (x1, y1), (x2, y2), c, th)
            lab = f'#{tid} ' + (f'{dist:.0f}m' if dist else '--') + (f' TTC {ttc:.1f}s' if ttc else '') + f' {shown}'
            (tw, thh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, sc * 0.7, 1)
            ly = y1 - 4 if y1 - thh - 8 > 0 else y2 + thh + 6
            cv2.rectangle(f, (x1, ly - thh - 4), (x1 + tw + 4, ly + 3), (0, 0, 0), -1)
            cv2.putText(f, lab, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, sc * 0.7, c, 1, cv2.LINE_AA)
        hud = f'{kmh:.0f} km/h | {"ACTIVE ALERT" if active else "PASSIVE LOG"} | SSD {d_warn:.0f} m (t_pr {a.tpr:g}+{a.tproc:g}s, mu {a.mu:g})'
        cv2.rectangle(f, (0, 0), (W, int(34 * sc * 1.1)), (0, 0, 0), -1)
        cv2.putText(f, hud, (6, int(24 * sc * 1.1)), cv2.FONT_HERSHEY_SIMPLEX, sc * 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        if not a.no_guides:                                   # distance ticks: check by eye that 3 m is just ahead of the bonnet etc.
            for dg in (3, 5, 8, 12):
                row = est.row_at(dg)
                if 40 < row < H - 2:
                    cv2.line(f, (0, int(row)), (16, int(row)), (255, 255, 255), 1)
                    cv2.putText(f, f'{dg}m', (19, int(row) + 4), cv2.FONT_HERSHEY_SIMPLEX, sc * 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            hr = est.horizon_row()
            if 40 < hr < H - 2: cv2.line(f, (W - 16, int(hr)), (W, int(hr)), (255, 255, 0), 1)
        vw.write(f)
    vw.release(); log.close()

    print(f'\nignored as near-field (closer than {a.dmin:g} m): {excluded} detection-frames')
    kept = sum(s['n'] for s in summ.values())
    if excluded > kept and excluded > 20:
        print('  WARNING: most detections were thrown away as "too close". The camera numbers (height / pitch) probably do not match this video.'
              ' Re-run with --selfcalib (or look at the white distance ticks on the left edge of the video: 3 m should sit just ahead of the bonnet).')
    print(f'confirmed potholes (3-of-5 frame voting): {len(summ)}')
    for k, s in sorted(summ.items()):
        fd = f"{s['first_d']:.1f} m" if s['first_d'] else '--'
        if s['warn_t'] is None: res = 'no warning needed (passed far enough away / speed low)'
        else: res = (f"{s['mode_at_warn']} warning at t={s['warn_t']:.1f}s, {s['warn_d']:.1f} m away" if s['warn_d'] else f"warning at t={s['warn_t']:.1f}s") + \
                    (f", {s['warn_ttc']:.1f}s before reaching it" if s['warn_ttc'] else '')
        print(f"  #{k}: first confirmed t={s['first_t']:.1f}s at {fd}, speed {s['first_v']:.0f} km/h -> {res}")
    print('\nannotated video:', a.out, '| per-frame log:', a.log)
