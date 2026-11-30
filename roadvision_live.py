#!/usr/bin/env python3
"""
roadvision_live.py - LIVE CAMERA mode for RoadVision (research / demo use, not a safety device).

Same models, tracker, distance geometry, warning rules and lane tracker as the offline application, but the frames
come from a connected USB camera (or, for testing, from a video file played back at its own speed like a camera).

Design (why it stays responsive and what happens when the computer is slower than the camera):
  * GRABBER thread   - reads the camera as fast as it delivers and keeps ONLY THE NEWEST frame. Old frames are overwritten,
                       so a slow model never builds a queue and the picture never falls seconds behind.
  * WORKER thread    - takes the newest frame, runs the pipeline, publishes the annotated result. Frames the worker had no
                       time for are counted as DROPPED (shown on screen and written to the summary).
  * MAIN thread      - only shows the newest result and reads the keyboard, so the window never freezes while a model runs.
  * Camera lost      - if the camera stops delivering frames the picture says so, the grabber tries to re-open it, and the
                       run goes on when it returns. Nothing crashes, and the time without a camera is reported.

Keys in the window:  q or Esc = quit   + / - = vehicle speed +/- 5 km/h   space = pause the analysis (video keeps running)
No speed sensor is read in live mode: the speed is the number you set (--speed, then + / -).

Examples (Windows PowerShell, from the RoadVision folder):
  python roadvision_live.py --list-cameras
  python roadvision_live.py --source 0 --mode detect
  python roadvision_live.py --source 0 --mode combined --speed 30 --preset "Phone, portrait mount" --record
  python roadvision_live.py --source clip.mp4 --simulate-camera --mode combined --max-seconds 30 --headless   # test without a camera
Everything is written to live_runs/<date_time>/ : frames.csv, events.csv, summary.txt (+ recording.mp4 with --record).
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# ------------------------------------------------------------------------------------------------------------------ constants
GREY, WHITE, AMBER, RED, ORANGE, GREEN, BLUE = (170, 170, 170), (255, 255, 255), (0, 200, 255), (0, 0, 230), (0, 165, 255), (60, 200, 60), (255, 170, 0)
POTHOLE_GAP_S = 8.0          # same as the application: at most one single-pothole banner per 8 s
BANNER_HOLD_S = 4.0
RANK = {'AHEAD': 0, 'LOW_SPEED': 0, 'STOPPED': 0, 'PASSIVE': 0, 'OFF_PATH': 0, 'UNKNOWN': 1, 'WARN': 2, 'BRAKE': 3}


def now():
    return time.perf_counter()


# ------------------------------------------------------------------------------------------------------------------ camera
def open_capture(source, backend, width=None, height=None):
    """-> cv2.VideoCapture or None. A number means a camera index; anything else is a file path."""
    if isinstance(source, int):
        api = {'auto': None, 'dshow': getattr(cv2, 'CAP_DSHOW', None), 'msmf': getattr(cv2, 'CAP_MSMF', None),
               'v4l2': getattr(cv2, 'CAP_V4L2', None)}.get(backend)
        if backend == 'auto' and os.name == 'nt':
            api = getattr(cv2, 'CAP_DSHOW', None)            # DirectShow opens USB webcams faster and more reliably on Windows
        cap = cv2.VideoCapture(source, api) if api is not None else cv2.VideoCapture(source)
        if cap is not None and cap.isOpened():
            if width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)              # ignored by some drivers; the grabber thread does the real dropping
            return cap
        return None
    cap = cv2.VideoCapture(str(source))
    return cap if cap is not None and cap.isOpened() else None


class LatestFrameGrabber(threading.Thread):
    """Reads the camera continuously and keeps only the newest frame (older ones are overwritten = dropped)."""

    def __init__(self, opener, paced_fps=None, stall_s=2.0, reopen_every_s=1.0, is_file=False, loop=False):
        super().__init__(daemon=True)
        self.loop = loop
        self.opener, self.paced_fps, self.stall_s, self.reopen_every_s, self.is_file = opener, paced_fps, stall_s, reopen_every_s, is_file
        self.cv = threading.Condition()
        self.frame, self.seq, self.t_cap = None, 0, 0.0
        self.captured = 0
        self.reconnects = 0
        self.lost_s = 0.0                    # total time with no camera frames (after the first frame)
        self.connected = False
        self.ended = False
        self.stop_flag = threading.Event()
        self.size = None
        self.fps_reported = 0.0
        self._t_first = None

    def run(self):
        cap = self.opener()
        last_ok = now()
        lost_since = None
        next_t = now()
        while not self.stop_flag.is_set():
            if cap is None:
                if lost_since is None:
                    lost_since = now()
                time.sleep(self.reopen_every_s)
                cap = self.opener()
                if cap is not None:
                    self.reconnects += 1
                elif self.is_file:
                    break
                continue
            if self.paced_fps:                                # a file played like a live camera: frames arrive at the file's own speed
                next_t += 1.0 / self.paced_fps
                delay = next_t - now()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = now()
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                if self.is_file:
                    if self.loop:                                 # test clips: start again from the beginning
                        cap.release(); cap = self.opener(); continue
                    self.ended = True
                    break
                if lost_since is None:
                    lost_since = now()
                self.connected = False
                if now() - last_ok > self.stall_s:            # camera has stopped: release it and try to open it again
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                else:
                    time.sleep(0.02)
                continue
            if lost_since is not None and self._t_first is not None:
                self.lost_s += now() - lost_since
            lost_since = None
            last_ok = now()
            self.connected = True
            if self._t_first is None:
                self._t_first = now()
                self.size = (frame.shape[1], frame.shape[0])
            with self.cv:
                self.frame, self.t_cap = frame, now()
                self.seq += 1
                self.captured += 1
                self.cv.notify_all()
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        with self.cv:
            self.ended = True
            self.cv.notify_all()

    def read_latest(self, after_seq, timeout=0.5):
        """Newest frame newer than after_seq, or None after the timeout."""
        with self.cv:
            if self.seq <= after_seq and not self.ended:
                self.cv.wait(timeout)
            if self.seq <= after_seq or self.frame is None:
                return None
            return self.frame, self.seq, self.t_cap

    def mark(self):
        """Start counting from now (called when the analysis is ready, so model start-up time is not counted as dropped frames)."""
        with self.cv:
            self.captured = 0
            self._t_first = now()
            return self.seq

    def capture_fps(self):
        return self.captured / max(1e-6, now() - self._t_first) if self._t_first else 0.0

    def stop(self):
        self.stop_flag.set()


# ------------------------------------------------------------------------------------------------------------------ sound
class Sound:
    """Rough-road beep + voice and the lane-departure ping (Windows: winsound + SAPI). Single potholes are always silent."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.lock = threading.Lock()

    def _run(self, fn):
        if self.enabled:
            threading.Thread(target=fn, daemon=True).start()

    def ping(self):
        def f():
            try:
                import winsound
                winsound.Beep(1200, 150)
            except Exception:
                print('\a', end='', flush=True)
        self._run(f)

    def rough(self, text='Rough road ahead. Reduce speed.'):
        def f():
            with self.lock:
                try:
                    import winsound
                    winsound.Beep(880, 180)
                    cmd = ['powershell', '-NoProfile', '-Command',
                           f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')"]
                    subprocess.run(cmd, timeout=15, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), capture_output=True)
                except ImportError:
                    for exe in ('espeak-ng', 'espeak'):
                        try:
                            subprocess.run([exe, text], timeout=15, capture_output=True); return
                        except Exception:
                            continue
                    print('\a', end='', flush=True)
                except Exception:
                    pass
        self._run(f)


# ------------------------------------------------------------------------------------------------------------------ pipeline
class Engine:
    """One frame in -> annotated frame + events out. The warning rules are the application's (speed_warning_final.py +
    advisory_layer.py + roadvision_core.py); only the video file is replaced by a live source."""

    def __init__(self, a, cfg, W, H, sound, events_writer):
        import speed_warning_final as swf
        import speed_warning_legacy as swl
        self.swf, self.a, self.cfg, self.W, self.H, self.sound = swf, a, cfg, W, H, sound
        self.mode = a.mode
        self.detector = swl.load_detector(a.pothole_model, cfg.conf, cfg.imgsz, fps=30.0)
        self.tracker = swf.TrackManager(cfg.votes, cfg.window, 8, 0.08)
        self.est = swl.DistanceEstimator(W, H, cfg.height, cfg.pitch, cfg.hfov)
        self.kmh = float(a.speed)
        self.warn_streak, self.brake_streak, self.last_announced = {}, {}, {}
        self.seen_rows, self.qualify = {}, []
        self.last_zone = -1e9
        self.banner = None                    # (until_t, text, colour)
        self.last_pothole_banner = -1e9
        self.n_pothole_banners = self.n_rough = self.n_ldw = 0
        self.ev = events_writer
        self.t_seen_tracks = set()
        self.lane = None
        if self.mode == 'combined':
            self._load_lane()
        self._warm_up()

    def _warm_up(self):
        """The first model calls are slow (weights loaded into memory, CPU kernels prepared). Do them BEFORE the camera is used,
        so the first live frames are not delayed by several seconds."""
        blank = np.full((self.H, self.W, 3), 114, np.uint8)
        for _ in range(2):
            self.detector(blank)
        if self.lane is not None:
            LH = self.lane
            for _ in range(2):
                LH.L.lane_polygon(blank + np.uint8(_))
            LH.L._setup(self.W, self.H)                                  # forget the blank frames
            LH.set_video(30.0, self.W, self.H)
            LH._S.update(i=-1, lane=None, lane_init=False)
        self.tracker = self.swf.TrackManager(self.cfg.votes, self.cfg.window, 8, 0.08)

    # -------------------------------------------------------------------------------- lane
    def _load_lane(self):
        a, cfg = self.a, self.cfg
        os.environ['LANE_MODEL'] = str(a.lane_model)
        os.environ['LANE_BANNER'] = '0'                                  # banners are drawn here, once
        os.environ['LANE_EVERY'] = str(max(1, a.lane_every))
        os.environ['LANE_PROC_WIDTH'] = str(self.W)
        os.environ['LANE_LDW'] = '1'
        os.environ.setdefault('LANE_CAM_X', 'auto')
        if cfg.road_bottom:
            os.environ['LANE_ROAD_BOTTOM'] = str(cfg.road_bottom)
        import lane_hook_ldw as LH
        self.lane = LH
        LH.set_video(30.0, self.W, self.H)
        LH.set_camera(self.est)
        self.lane_n_alerts = 0

    # -------------------------------------------------------------------------------- one frame
    def step(self, frame, t):
        a, cfg, swf = self.a, self.cfg, self.swf
        W, H = self.W, self.H
        kmh = self.kmh
        events = []
        if self.lane is not None:
            LH = self.lane
            LH._S['fps'] = (LH._S['i'] + 1) / t if (LH._S['i'] + 1) > 0 and t > 0 else 30.0      # so that the hook's own clock (i / fps) equals real time
            LH.lane_update(frame)
            if LH._S['n_alerts'] > self.lane_n_alerts:
                self.lane_n_alerts = LH._S['n_alerts']
                self.n_ldw += 1
                self.banner = (t + 3.0, LH._S['alert_text'], RED)
                events.append((t, 'LDW', LH._S['alert_text']))
                self.sound.ping()
        dets = [d for d in self.detector(frame) if d[3] <= cfg.hood * H]
        tracks = self.tracker.update(dets)
        held = []
        if self.mode == 'detect':
            held = [tr for tr in self.tracker.tracks if 0 < tr['misses'] <= 4 and tr['observed'] >= cfg.votes
                    and not any(self._iou(tr['box'], cur['box']) > 0.2 for cur in tracks)]
        visible = {tr['id'] for tr in tracks}
        for old in list(self.warn_streak):
            if old not in visible:
                self.warn_streak.pop(old, None); self.brake_streak.pop(old, None)
        top = 'AHEAD'
        nearest = None
        bev, rows = [], []
        active = kmh < cfg.switch_kmh
        ssd = None
        if self.mode != 'detect':
            v = kmh / 3.6
            ssd = v * (1.5 + 0.4) + v * v / (2 * 0.7 * 9.81)
        for tr in tracks:
            box, tid = tr['box'], tr['id']
            x1, y1, x2, y2 = [int(q) for q in box]
            if self.mode == 'detect':
                self.t_seen_tracks.add(tid)
                cv2.rectangle(frame, (x1, y1), (x2, y2), AMBER, max(2, min(W, H) // 200))
                self._text(frame, f'Pothole {tr["conf"] * 100:.0f}%', (max(2, x1), max(52, y1 - 6)), 0.6, AMBER)
                continue
            dist = self.est.estimate(box[3])
            if dist is None or not 3.0 <= dist <= 80.0:
                continue
            lane_state, inside = '', True
            if self.lane is not None:
                lv = self.lane.in_lane(frame, box)
                lane_state = 'UNKNOWN' if lv is None else ('IN' if lv else 'OUT')
                inside = lv is not False
            if kmh < 0.8:
                status = 'STOPPED'
            else:
                margin = (dist - ssd) / (kmh / 3.6)
                status = 'BRAKE' if margin <= 0 else ('WARN' if margin <= 2.0 else 'AHEAD')
            shown = status if active else 'PASSIVE'
            if shown in ('WARN', 'BRAKE', 'AHEAD') and kmh < cfg.quiet_below:
                shown = 'LOW_SPEED'
            if not inside:
                shown = 'OFF_PATH'
            if shown in ('BRAKE', 'WARN'):
                self.warn_streak[tid] = self.warn_streak.get(tid, 0) + 1
                self.brake_streak[tid] = self.brake_streak.get(tid, 0) + 1 if shown == 'BRAKE' else 0
                if shown == 'BRAKE' and self.brake_streak[tid] < 3:
                    shown = 'WARN' if self.warn_streak[tid] >= 3 else 'AHEAD'
                elif shown == 'WARN' and self.warn_streak[tid] < 3:
                    shown = 'AHEAD'
            else:
                self.warn_streak[tid] = 0; self.brake_streak[tid] = 0
            new_alert = 0
            if shown in ('WARN', 'BRAKE'):
                prev = self.last_announced.get(tid)
                if prev is None or RANK[shown] > RANK.get(prev[1], 0) or t - prev[0] >= 4.0:
                    new_alert = 1
                    self.last_announced[tid] = (t, shown)
            if RANK[shown] > RANK[top]:
                top = shown
            if shown in ('BRAKE', 'WARN', 'AHEAD') and (nearest is None or dist < nearest[1]):
                nearest = (status, dist)             # the physical verdict (margin), not the 3-frame display state
            if shown != 'OFF_PATH':                                        # a pothole outside the ego lane never counts towards a rough road
                self.seen_rows[tid] = self.seen_rows.get(tid, 0) + 1
            if shown != 'OFF_PATH' and self.seen_rows.get(tid, 0) == 3:                                   # a real pothole: seen in 3 different frames
                if not self.qualify or t - self.qualify[-1] >= 1.0:        # boxes of one patch less than 1 s apart count once
                    self.qualify.append(t)
            if new_alert and t - self.last_pothole_banner >= POTHOLE_GAP_S:
                pos = self.lane._pos(box) if (self.lane is not None and lane_state == 'IN') else None
                text = f'POTHOLE {pos} - SLOW DOWN' if pos else 'POTHOLE AHEAD - SLOW DOWN'
                self.banner = (t + BANNER_HOLD_S, text, RED)               # a banner only: no beep, no speech
                self.last_pothole_banner = t
                self.n_pothole_banners += 1
                events.append((t, 'POTHOLE', text))
            colour = {'BRAKE': RED, 'WARN': ORANGE, 'AHEAD': GREEN, 'OFF_PATH': GREY, 'PASSIVE': GREY, 'STOPPED': GREY, 'LOW_SPEED': BLUE, 'UNKNOWN': GREY}[shown]
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, max(2, min(W, H) // 200))
            label = f'#{tid} {dist:.1f}m ' + shown.replace('_', ' ') + ({'IN': ' | IN LANE', 'OUT': ' | OFF LANE', 'UNKNOWN': ' | LANE?'}.get(lane_state, ''))
            self._text(frame, label, (max(2, x1), max(52, y1 - 6)), 0.5, colour)
            bev.append((box, shown, tid, lane_state))
            rows.append((tid, tr['conf'], dist, shown, lane_state))
        # rough road: rough_min different potholes inside rough_window_s seconds, at or above the 'quiet below' speed
        if self.mode != 'detect':
            recent = sum(1 for q in self.qualify if t - cfg.rough_window_s <= q <= t)
            if recent >= cfg.rough_min and kmh >= max(cfg.rough_min_kmh, cfg.quiet_below) and t - self.last_zone >= 15.0:
                self.last_zone = t
                self.n_rough += 1
                self.banner = (t + BANNER_HOLD_S, 'ROUGH ROAD AHEAD - REDUCE SPEED', RED)
                events.append((t, 'ROUGH_ROAD', f'ROUGH ROAD AHEAD - REDUCE SPEED ({recent} potholes in {cfg.rough_window_s:g} s at {kmh:.0f} km/h)'))
                self.sound.rough()
        for tr in held:
            x1, y1, x2, y2 = [int(q) for q in tr['box']]
            cv2.rectangle(frame, (x1, y1), (x2, y2), AMBER, 1)
        if self.lane is not None:
            self.lane.lane_overlay(frame, bev)
        for e in events:
            self.ev.writerow([f'{e[0]:.2f}', e[1], e[2]])
        self.top = top
        self.nearest = nearest
        self.n_tracks = len(tracks)
        return frame, rows

    @staticmethod
    def _iou(a, b):
        x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0

    @staticmethod
    def _text(img, text, org, scale, colour):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)

    def draw_hud(self, frame, t, stats):
        lines = [f'LIVE | mode {self.mode} | analysis {stats["proc_fps"]:.1f} fps | camera {stats["cap_fps"]:.1f} fps | dropped {stats["drop_pct"]:.0f}% | delay {stats["lat_ms"]:.0f} ms']
        if self.mode == 'detect':
            lines.append(f'Potholes in view: {self.n_tracks} | seen so far: {len(self.t_seen_tracks)}')
            sev = 'AHEAD'
        else:
            lines.append(f'Speed (set by you, + / -): {self.kmh:.0f} km/h | stopping distance: {0 if self.kmh <= 0 else (self.kmh / 3.6 * 1.9 + (self.kmh / 3.6) ** 2 / (2 * 0.7 * 9.81)):.1f} m')
            lines.append(self.swf.plain_status(self.kmh, self.cfg.quiet_below, self.cfg.switch_kmh, getattr(self, 'nearest', None)))
            sev = self.top
        self.swf.overlay(frame, lines, sev)
        if self.banner is not None and t < self.banner[0]:
            h, w = frame.shape[:2]
            y0 = max(70, 31 * (len(lines) + 1)) + 6
            bh = max(40, int(h * 0.08))
            ov = frame.copy(); cv2.rectangle(ov, (0, y0), (w, y0 + bh), self.banner[2], -1)
            cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)
            sc = max(0.6, min(1.1, w / 700))
            (tw, th), _ = cv2.getTextSize(self.banner[1], cv2.FONT_HERSHEY_SIMPLEX, sc, 3)
            cv2.putText(frame, self.banner[1], (max(6, (w - tw) // 2), y0 + (bh + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, sc, WHITE, 3, cv2.LINE_AA)
        return frame


# ------------------------------------------------------------------------------------------------------------------ run
def percentile(x, p):
    return float(np.percentile(x, p)) if len(x) else float('nan')


def list_cameras():
    print('Looking for cameras (index 0-5)...')
    found = False
    for i in range(6):
        cap = open_capture(i, 'auto')
        if cap is not None:
            ok, fr = cap.read()
            print(f'  camera {i}: opens' + (f', frame {fr.shape[1]}x{fr.shape[0]}' if ok and fr is not None else ', but gives no frame'))
            cap.release(); found = True
    if not found:
        print('  none found. Check the USB plug, close other programs that use the camera (Teams, Zoom, Camera app) and allow camera access in Windows Settings > Privacy > Camera.')


def main():
    from roadvision_core import Config, CAMERA_PRESETS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', default='0', help='camera index (0, 1, ...) or a video file')
    p.add_argument('--simulate-camera', action='store_true', help='play a video file at its own speed like a live camera (testing without a camera)')
    p.add_argument('--loop', action='store_true', help='with a video file: repeat it (testing)')
    p.add_argument('--list-cameras', action='store_true')
    p.add_argument('--mode', choices=['detect', 'pothole', 'combined'], default='detect')
    p.add_argument('--pothole-model', default=str(HERE / 'pothole_best.pt'))
    p.add_argument('--lane-model', default=str(HERE / 'lane_model_ft1.pt'))
    p.add_argument('--preset', default='Typical dashcam (default estimates)', help='camera numbers: ' + ' | '.join(CAMERA_PRESETS))
    p.add_argument('--speed', type=float, default=30.0, help='vehicle speed in km/h (change with + / - in the window)')
    p.add_argument('--imgsz', type=int, default=640, help='pothole model size: 640 = fast (default for live), 960 = more accurate and slower')
    p.add_argument('--width', type=int, default=640, help='frames are shrunk to this width before analysis')
    p.add_argument('--lane-every', type=int, default=2, help='run the lane model on every Nth analysed frame')
    p.add_argument('--conf', type=float, default=0.30)
    p.add_argument('--backend', choices=['auto', 'dshow', 'msmf', 'v4l2'], default='auto')
    p.add_argument('--cam-width', type=int, default=640); p.add_argument('--cam-height', type=int, default=480)
    p.add_argument('--record', action='store_true', help='save the annotated picture to recording.mp4')
    p.add_argument('--out-dir', default=str(HERE / 'live_runs'))
    p.add_argument('--max-seconds', type=float, default=0, help='stop after this many seconds (0 = until you press q)')
    p.add_argument('--headless', action='store_true', help='no window (tests, servers)')
    p.add_argument('--no-sound', action='store_true')
    p.add_argument('--sound', action='store_true', help='play the rough-road beep + voice and the lane ping (off by default: the speed is an assumed number)')
    a = p.parse_args()
    if a.list_cameras:
        list_cameras(); return

    src = a.source
    is_cam = src.isdigit() and not a.simulate_camera
    source = int(src) if src.isdigit() else src
    if not is_cam and not os.path.isfile(str(source)):
        raise SystemExit('Cannot find the video file: ' + str(source))

    cfg = Config(video='live', mode=a.mode)
    cfg.apply_preset(a.preset if a.preset in CAMERA_PRESETS else 'Typical dashcam (default estimates)')
    cfg.imgsz, cfg.conf = a.imgsz, a.conf
    if not os.path.isfile(a.pothole_model):
        raise SystemExit('Pothole model not found: ' + a.pothole_model)
    if a.mode == 'combined' and not os.path.isfile(a.lane_model):
        raise SystemExit('Lane model not found: ' + a.lane_model)

    out = Path(a.out_dir) / datetime.now().strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True, exist_ok=True)
    cap_probe = open_capture(source, a.backend, a.cam_width, a.cam_height)
    if cap_probe is None:
        print('Cannot open the camera' if is_cam else 'Cannot open the video')
        if is_cam:
            list_cameras()
        raise SystemExit(1)
    file_fps = cap_probe.get(cv2.CAP_PROP_FPS) if not is_cam else 0
    cap_probe.release()

    grabber = LatestFrameGrabber(lambda: open_capture(source, a.backend, a.cam_width, a.cam_height),
                                 paced_fps=(file_fps if (not is_cam and file_fps and file_fps > 0) else (30.0 if not is_cam else None)),
                                 is_file=not is_cam, loop=a.loop)
    grabber.start()
    t_wait = now()
    while grabber.size is None and now() - t_wait < 10:
        time.sleep(0.05)
    if grabber.size is None:
        raise SystemExit('The camera opened but delivered no picture within 10 s.')
    gw, gh = grabber.size
    W = min(a.width, gw) if a.width else gw
    H = int(round(gh * W / gw))
    print(f'Source {"camera " + src if is_cam else a.source}: {gw}x{gh}, analysing at {W}x{H}; mode {a.mode}; model size {a.imgsz}')

    ev_fh = open(out / 'events.csv', 'w', newline='', encoding='utf-8'); ev = csv.writer(ev_fh); ev.writerow(['time_s', 'kind', 'message'])
    fr_fh = open(out / 'frames.csv', 'w', newline='', encoding='utf-8'); fw = csv.writer(fr_fh)
    fw.writerow(['seq', 'time_s', 'process_ms', 'delay_ms', 'dropped_before', 'tracks', 'speed_kmh'])
    use_sound = a.sound and not a.no_sound
    if not use_sound:
        print('Sound: off. The speed in live mode is the number you set, not a measured speed, so warnings are shown but not spoken (add --sound to turn the sound on for a test).')
    engine = Engine(a, cfg, W, H, Sound(use_sound), ev)

    shared = dict(img=None, n=0, t=0.0, stats=dict(proc_fps=0.0, cap_fps=0.0, drop_pct=0.0, lat_ms=0.0), t_pub=now())
    lock = threading.Lock()
    stop = threading.Event()
    paused = threading.Event()
    M = dict(processed=0, dropped=0, proc_ms=[], lat_ms=[], errors=0)
    t0 = now()
    writer = [None]

    def worker():
        last_seq = grabber.mark()
        first = True
        ema = None
        while not stop.is_set():
            got = grabber.read_latest(last_seq, 0.3)
            if got is None:
                if grabber.ended and grabber.seq <= last_seq:
                    stop.set()
                continue
            frame, seq, tcap = got
            if paused.is_set():
                M['dropped'] += seq - last_seq - 1; last_seq = seq
                with lock:
                    f = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA) if frame.shape[1] != W else frame.copy()
                    cv2.putText(f, 'ANALYSIS PAUSED', (20, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, WHITE, 3, cv2.LINE_AA)
                    shared['img'], shared['n'] = f, shared['n'] + 1; shared['t_pub'] = now()
                continue
            dropped = seq - last_seq - 1
            last_seq = seq
            M['dropped'] += dropped
            t = tcap - t0
            ts = now()
            try:
                f = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA) if frame.shape[1] != W else frame.copy()
                f, _rows = engine.step(f, t)
                proc_ms = (now() - ts) * 1000
                M['processed'] += 1
                lat = (now() - tcap) * 1000
                M['proc_ms'].append(proc_ms); M['lat_ms'].append(lat)
                ema = proc_ms if ema is None else 0.9 * ema + 0.1 * proc_ms
                total = M['processed'] + M['dropped']
                st = dict(proc_fps=1000.0 / ema if ema else 0.0, cap_fps=grabber.capture_fps(), drop_pct=100.0 * M['dropped'] / max(1, total), lat_ms=lat)
                f = engine.draw_hud(f, t, st)
                fw.writerow([seq, f'{t:.3f}', f'{proc_ms:.1f}', f'{lat:.1f}', dropped, engine.n_tracks, f'{engine.kmh:.0f}'])
                if a.record:
                    if writer[0] is None:
                        writer[0] = cv2.VideoWriter(str(out / 'recording.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (W, H))
                    writer[0].write(f)
                with lock:
                    shared['img'], shared['stats'], shared['n'] = f, st, shared['n'] + 1
                    shared['t_pub'] = now()
            except Exception as e:                                   # a failure in one frame must not end the run
                M['errors'] += 1
                if M['errors'] <= 5:
                    print('Frame skipped after an error:', repr(e), flush=True)
                time.sleep(0.01)

    th = threading.Thread(target=worker, daemon=True); th.start()
    win = 'RoadVision LIVE  (q = quit, + / - = speed, space = pause)'
    shown_n = 0
    try:
        if not a.headless:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        last_print = now()
        while not stop.is_set():
            if a.max_seconds and now() - t0 >= a.max_seconds:
                break
            with lock:
                img, n, t_pub = shared['img'], shared['n'], shared['t_pub']
            if not a.headless:
                if img is not None and n != shown_n:
                    shown_n = n
                    cv2.imshow(win, img)
                elif img is not None and now() - t_pub > 1.5:           # nothing new for 1.5 s: say so, keep the window alive
                    msg = img.copy()
                    cv2.rectangle(msg, (0, H // 2 - 30), (W, H // 2 + 30), (30, 30, 30), -1)
                    cv2.putText(msg, 'NO CAMERA SIGNAL - waiting...' if is_cam else 'waiting for frames...', (14, H // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
                    cv2.imshow(win, msg)
                key = cv2.waitKey(15) & 0xFF
                try:
                    if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                if key in (ord('q'), 27):
                    break
                if key in (ord('+'), ord('=')):
                    engine.kmh = min(220.0, engine.kmh + 5)
                if key in (ord('-'), ord('_')):
                    engine.kmh = max(0.0, engine.kmh - 5)
                if key == ord(' '):
                    paused.clear() if paused.is_set() else paused.set()
            else:
                time.sleep(0.05)
            if now() - last_print > 5:
                last_print = now()
                s = shared['stats']
                print(f'  {now() - t0:5.0f} s | analysed {M["processed"]} | dropped {M["dropped"]} ({s["drop_pct"]:.0f}%) | analysis {s["proc_fps"]:.1f} fps | camera {s["cap_fps"]:.1f} fps', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set(); grabber.stop()
        th.join(timeout=3)
        if writer[0] is not None:
            writer[0].release()
        ev_fh.close(); fr_fh.close()
        if not a.headless:
            cv2.destroyAllWindows()

    dur = now() - t0
    total = M['processed'] + M['dropped']
    lines = [
        f'RoadVision LIVE run, {datetime.now():%Y-%m-%d %H:%M}',
        f'source: {"camera " + src if is_cam else "video file played as a camera: " + a.source}   mode: {a.mode}   pothole model size: {a.imgsz}   analysis width: {W}',
        f'duration: {dur:.1f} s',
        f'frames delivered by the camera: {grabber.captured}  ({grabber.captured / max(dur, 1e-6):.1f} fps)',
        f'frames analysed: {M["processed"]}  ({M["processed"] / max(dur, 1e-6):.1f} fps)',
        f'frames dropped (newer frame arrived before the analysis was free): {M["dropped"]}  ({100.0 * M["dropped"] / max(1, total):.1f}% of frames seen)',
        f'analysis time per frame: mean {np.mean(M["proc_ms"]) if M["proc_ms"] else float("nan"):.0f} ms, median {percentile(M["proc_ms"], 50):.0f} ms, P95 {percentile(M["proc_ms"], 95):.0f} ms',
        f'delay camera -> annotated picture: mean {np.mean(M["lat_ms"]) if M["lat_ms"] else float("nan"):.0f} ms, P95 {percentile(M["lat_ms"], 95):.0f} ms, max {max(M["lat_ms"]) if M["lat_ms"] else float("nan"):.0f} ms',
        f'camera re-connections: {grabber.reconnects}   time without camera frames: {grabber.lost_s:.1f} s   frames that raised an error: {M["errors"]}',
        f'warnings: pothole banners {engine.n_pothole_banners}, rough-road {engine.n_rough}, lane-departure {engine.n_ldw}',
        'Speed was the number set by the user (no speed sensor in live mode). Distances need the camera numbers of the chosen preset to be right.',
    ]
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines)); print('Saved to', out)


if __name__ == '__main__':
    main()
