"""
roadvision_core.py - the RoadVision chain for ONE video, no GUI (the app calls this; you can also run it from a terminal).

  mode laneraw  : the lane model's RAW output on any video (lane_raw.py): no tracker, no camera settings, no warnings
  mode combinedraw : both raw models on one video (raw_combined.py): pothole boxes + raw lane lines, nothing else
  mode detect   : JUST DETECT potholes (pothole_detect.py): boxes + confidence, no camera settings, no speed, no warnings
  mode pothole  : speed-aware pothole warnings (speed_warning_final.py), no lane
  mode lane     : lane tracking + lane departure warning (lane_assist.py)
  mode combined : speed-aware pothole warnings + lane filter + lane departure warning + pothole position in lane,
                  all in ONE video (speed_warning_final.py with lane_hook_ldw.py)

Everything goes into outputs/<video>_<time>/ : result.mp4 (banners, plus sound when ffmpeg is installed), CSV logs,
events_all.csv, summary.txt / summary.json, run_settings.json.

  python roadvision_core.py clip.mp4 --mode combined --pothole-model best.pt --speed-const 30 --preset "Dashcam, bonnet in view (pothole3 clip ONLY)"

Research / demo use. Distances are ESTIMATES from a flat-road single-camera formula. Not a safety device.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = os.environ.get('RV_PYTHON') or sys.executable
DEFAULT_LANE_MODEL = HERE / ('lane_model_ft1.pt' if (HERE / 'lane_model_ft1.pt').is_file() else 'lane_model_best.pt')   # same default as the app window


def setup_ffmpeg():
    """Make sure the command 'ffmpeg' works for this program and the steps it starts. Looks on PATH, then in the usual Windows places
    (C:\\ffmpeg\\bin, the app folder), then in the pip package imageio-ffmpeg (copied once to _ffmpeg_bin/ffmpeg.exe).
    Returns the path, or None (the saved videos then have no sound)."""
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    name = 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
    for c in (Path(r'C:\ffmpeg\bin') / name, Path(r'C:\Program Files\ffmpeg\bin') / name, HERE / 'ffmpeg' / 'bin' / name, HERE / name):
        try:
            if c.is_file():
                os.environ['PATH'] = str(c.parent) + os.pathsep + os.environ.get('PATH', '')
                return shutil.which('ffmpeg')
        except OSError:
            pass
    try:
        import imageio_ffmpeg
        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        dst_dir = HERE / '_ffmpeg_bin'
        dst = dst_dir / name
        if not dst.is_file():
            dst_dir.mkdir(exist_ok=True)
            shutil.copy2(src, dst)
            try:
                dst.chmod(0o755)
            except OSError:
                pass
        os.environ['PATH'] = str(dst_dir) + os.pathsep + os.environ.get('PATH', '')
        return shutil.which('ffmpeg')
    except Exception:
        return None


FFMPEG = setup_ffmpeg()

# camera numbers: height (m), pitch (deg, + = tilted down), horizontal field of view (deg), hood fraction, road-bottom row
# (road_bottom is only for cameras that see their own bonnet). All are ESTIMATES, see CAMERA_NOTES.md.
CAMERA_PRESETS = {
    'Typical dashcam (default estimates)':    dict(height=1.3,  pitch=0,   hfov=110, hood=0.88, road_bottom=None),
    'Phone, portrait mount':                  dict(height=1.2,  pitch=-8,  hfov=55,  hood=0.80, road_bottom=None),
    '70mai dashcam (first guess)':            dict(height=1.3,  pitch=-12, hfov=100, hood=0.80, road_bottom=None),
    'Dashcam, bonnet in view (pothole3 clip ONLY)':     dict(height=1.3,  pitch=0,   hfov=70,  hood=0.72, road_bottom=0.72),
    'Dashcam cropped to portrait (fitted on pothole4)': dict(height=1.3, pitch=-3.0, hfov=31, hood=0.84, road_bottom=0.82),
    'Hyundai i10 + phone, portrait video (measured)':  dict(height=1.5, pitch=-0.6, hfov=46, hood=0.74, road_bottom=None),
    'Hyundai i10 + phone, landscape video (measured)': dict(height=1.5, pitch=-0.6, hfov=74, hood=0.93, road_bottom=None),
    'Highway dashcam (pothole8)':             dict(height=1.17, pitch=2.5, hfov=110, hood=0.88, road_bottom=None),
    'Custom (type the numbers)':              dict(height=1.2,  pitch=-8,  hfov=60,  hood=0.80, road_bottom=None),
}


# Clips we already know: recognised by the file name, so the camera numbers fill in by themselves (the person can still change
# them). Only clips whose camera was actually looked at are listed; any other file keeps whatever is selected.
POTHOLE_GAP_S = 8.0        # at most one (silent) single-pothole banner per this many seconds
APP_VERSION = '2.9.2 + big video (F11)'  # shown in the window header so you can tell which files you are running

KNOWN_CLIPS = [
    (r'pothole[ _-]?7(?!\d)',        dict(preset='Phone, portrait mount', note='portrait crop of a dashcam clip: the 110-degree typical-dashcam numbers put its potholes under 3 m (all dropped), so the narrower phone preset is used')),
    (r'pothole[ _-]?4(?!\d)',        dict(preset='Dashcam cropped to portrait (fitted on pothole4)', note='portrait crop of a dashcam clip: camera numbers were FITTED from its pothole tracks and the on-screen speed (horizon at 55% of the height, about 31 degrees across); height 1.3 m is assumed')),
    (r'pothole[ _-]?8(?!\d)',        dict(preset='Highway dashcam (pothole8)', lane_extend=0.06)),
    (r'pothole[ _-]?3(?!\d)',        dict(preset='Dashcam, bonnet in view (pothole3 clip ONLY)')),
    (r'lane[ _-]?tracking[ _-]?2', dict(preset='Custom (type the numbers)', road_bottom=0.66, note='bonnet in view: road ends at 66% of the height')),
]


def guess_clip_profile(video):
    """-> dict(preset=..., [road_bottom=...], name=...) for a clip we already know, else None. Matches on the file name."""
    stem = Path(video).stem.lower()
    for pat, prof in KNOWN_CLIPS:
        if re.search(pat, stem):
            out = dict(prof)
            out['name'] = re.search(pat, stem).group(0)
            return out
    return None


@dataclass
class Config:
    video: str
    mode: str = 'detect'                   # detect | laneraw | pothole | lane | combined
    auto_road_bottom: bool = True          # lane modes: when 'road ends' is empty, find it by trying a few values on the first 3 s
    out_root: str = str(HERE / 'outputs')
    pothole_model: str = ''
    lane_model: str = str(DEFAULT_LANE_MODEL)
    speed_source: str = 'const'            # const | csv | ocr
    speed_const: float = 30.0
    ref_row: float = 0.0                   # row (fraction of H) where the lane offset is measured; 0 = bottom of the corridor
    lane_extend: float = -0.20             # DRAWING length of the lane corridor: negative = cut that fraction of its length off the far end (default -0.2), positive = longer ahead (fraction of picture height), 0 = as fitted
    rough_window_s: float = 10.0           # rough-road warning: rough_min different potholes within this many seconds
    rough_min: int = 5                     # ... this many (the ONLY pothole warning with sound: beep + voice)
    switch_kmh: float = 40.0               # below: a silent single-pothole banner (from quiet_below) | at or above: single potholes are only boxed and logged and the rough-road warning takes over
    rough_min_kmh: float = 40.0            # the rough-road warning (beep + voice) is only given at this speed or more; no upper limit (tested up to 100 km/h)
    quiet_below: float = 15.0              # km/h: below this no alert/banner/beep (driver already slow); 0 = off
    speed_csv: str = ''
    height: float = 1.2
    pitch: float = -8.0
    hfov: float = 60.0
    hood: float = 0.80
    road_bottom: float | None = None       # bonnet-in-view cameras only
    imgsz: int = 960
    conf: float = 0.30
    votes: int = 3
    window: int = 5
    lane_width: int = 640                  # frames are shrunk to this width for the lane model (speed)
    lane_every: int = 1                    # run the lane tracker on every Nth frame (speed)
    preview: bool = True                   # write a live preview picture while processing
    ldw: bool = True
    cam_x: str = 'auto'                    # 'auto' or 0..1
    sound: bool = True                     # sounds: rough-road beep + voice, lane-departure ping. Single potholes are always silent. (ffmpeg needed to put sound into the video)

    preset_name: str = ''                  # name of the camera preset chosen in box 4 (decides whether the speed-stamp check box is drawn)

    def apply_preset(self, name):
        p = CAMERA_PRESETS[name]
        self.preset_name = name
        self.height, self.pitch, self.hfov, self.hood, self.road_bottom = p['height'], p['pitch'], p['hfov'], p['hood'], p['road_bottom']


def stem_of(video):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', Path(video).stem)[:40]


class Stopped(Exception):
    pass


class Runner:
    """run(cfg) -> result dict. log(str) gets every line; progress(fraction 0..1, text) is called as it goes."""

    def __init__(self, cfg, log=print, progress=lambda f, t: None, stop=None):
        self.cfg, self.log, self.progress = cfg, log, progress
        self.stop = stop or threading.Event()
        self.proc = None
        self.warnings = []
        self.out_dir = None

    # ------------------------------------------------------------------------------------------------ helpers
    def _check(self):
        c = self.cfg
        if c.mode not in ('detect', 'laneraw', 'combinedraw', 'pothole', 'lane', 'combined'):
            raise ValueError('mode must be detect, laneraw, combinedraw, pothole, lane or combined')
        if not os.path.isfile(c.video):
            raise FileNotFoundError(f'Video not found: {c.video}')
        if c.mode in ('detect', 'pothole', 'combined', 'combinedraw'):
            if not c.pothole_model or not os.path.isfile(c.pothole_model):
                raise FileNotFoundError('Pothole weights (.pt) not found. Browse to your best.pt.')
        if c.mode in ('pothole', 'combined'):
            if c.speed_source == 'csv' and not os.path.isfile(c.speed_csv):
                raise FileNotFoundError(f'Speed CSV not found: {c.speed_csv}')
            if c.speed_source == 'const' and not (0 <= c.speed_const <= 220):
                raise ValueError('Assumed speed must be between 0 and 220 km/h')
        if c.mode in ('lane', 'combined', 'laneraw', 'combinedraw') and not os.path.isfile(c.lane_model):
            raise FileNotFoundError(f'Lane weights not found: {c.lane_model}')
        if c.speed_source == 'ocr' and c.mode in ('pothole', 'combined'):
            tess = shutil.which('tesseract') or self._env().get('TESSERACT_CMD')
            if not tess:
                raise RuntimeError('Reading the speed stamp needs Tesseract OCR, which was not found. Install it (Windows: '
                                   'github.com/UB-Mannheim/tesseract/wiki) or choose "Assumed constant" / "Speed CSV".')
            import importlib.util
            if PY == sys.executable and importlib.util.find_spec('pytesseract') is None:
                raise RuntimeError('Python package pytesseract is missing: pip install pytesseract')
        if c.cam_x != 'auto':
            float(c.cam_x)

    def _run(self, cmd, env, on_line):
        self.log('$ ' + ' '.join(str(x) for x in cmd))
        kw = dict(cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                  encoding='utf-8', errors='replace', bufsize=1)
        if os.name == 'nt':
            kw['creationflags'] = subprocess.CREATE_NO_WINDOW
        self.proc = subprocess.Popen([str(x) for x in cmd], **kw)
        tail = []
        for line in self.proc.stdout:
            line = line.rstrip()
            if line:
                self.log(line); tail.append(line); tail = tail[-12:]
                on_line(line)
            if self.stop.is_set():
                self.proc.terminate()
        code = self.proc.wait()
        self.proc = None
        if self.stop.is_set():
            raise Stopped()
        if code != 0:
            raise RuntimeError(f'A step failed (exit {code}). Last lines:\n' + '\n'.join(tail[-6:]))

    def abort(self):
        self.stop.set()
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass

    @staticmethod
    def _frames(video):
        import cv2
        cap = cv2.VideoCapture(str(video))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        return n, fps

    def _env(self):
        c = self.cfg
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'; env['PYTHONIOENCODING'] = 'utf-8'
        env['LANE_MODEL'] = str(c.lane_model)
        if c.road_bottom:
            env['LANE_ROAD_BOTTOM'] = str(c.road_bottom)
        else:
            env.pop('LANE_ROAD_BOTTOM', None)
        env['LANE_PROC_WIDTH'] = str(c.lane_width)
        env['LANE_EVERY'] = str(max(1, int(c.lane_every)))
        env['LANE_DRAW_EXTEND'] = str(c.lane_extend)
        env['LANE_REF_ROW'] = str(c.ref_row)
        env['LANE_LDW'] = '1' if c.ldw else '0'
        env['LANE_CAM_X'] = str(c.cam_x)
        env['LANE_BANNER'] = '0'            # banners are drawn once, by the advisory step
        if not shutil.which('tesseract'):
            for p in (r'C:\Program Files\Tesseract-OCR\tesseract.exe', r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe'):
                if os.path.isfile(p):
                    env['TESSERACT_CMD'] = p
        return env

    # ------------------------------------------------------------------------------------------------ unreadable codecs (AV1 etc.)
    @staticmethod
    def _ffmpeg_exe():
        exe = shutil.which('ffmpeg')
        if exe:
            return exe
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def _ensure_readable(self, out):
        """OpenCV cannot decode every codec (phone / TikTok / some dashcam files are AV1 or HEVC). If the first frame cannot be read,
        convert the video to H.264 with ffmpeg into the result folder and use that copy for everything. The original is never touched."""
        import cv2
        c = self.cfg
        cap = cv2.VideoCapture(c.video)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return
        exe = self._ffmpeg_exe()
        if not exe:
            raise RuntimeError('This video uses a format OpenCV cannot read here (for example AV1 or HEVC), and ffmpeg was not found to convert it. '
                               'Install ffmpeg (or run: pip install imageio-ffmpeg), or convert the video to H.264 mp4 with VLC / HandBrake and choose that file.')
        self.progress(0.005, 'Converting the video to H.264 (this format cannot be read directly)')
        conv = out / 'source_h264.mp4'
        self.log('Video format not readable by OpenCV: converting to H.264 -> ' + str(conv))
        r = subprocess.run([exe, '-y', '-loglevel', 'error', '-i', c.video, '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-an', str(conv)],
                           capture_output=True, text=True, **({'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}))
        if r.returncode != 0 or not conv.is_file():
            raise RuntimeError('Converting the video with ffmpeg failed: ' + (r.stderr or '')[-300:])
        self.orig_video = c.video
        c.video = str(conv)
        self.warnings.append('The video was in a format OpenCV cannot read, so a H.264 copy (source_h264.mp4) was made in the result folder and used. The original is untouched.')

    # ------------------------------------------------------------------------------------------------ main
    def run(self):
        c = self.cfg
        self._check()
        stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', Path(c.video).stem)[:40]
        out = Path(c.out_root) / f'{stem}_{datetime.now():%Y%m%d_%H%M%S}'
        out.mkdir(parents=True, exist_ok=True)
        self.out_dir = out
        self.orig_video = c.video
        self._ensure_readable(out)
        json.dump(asdict(c), open(out / 'run_settings.json', 'w'), indent=2)
        n_frames, fps = self._frames(c.video)
        env = self._env()
        t0 = time.time()
        files = {}
        self.progress(0.01, 'Starting')
        if c.mode in ('lane', 'combined') and c.auto_road_bottom and not c.road_bottom:
            rb = self._auto_road_bottom(out, env)
            if rb:
                c.road_bottom = rb
                env = self._env()
                json.dump(asdict(c), open(out / 'run_settings.json', 'w'), indent=2)
        if c.mode == 'detect':
            res = self._detect_only(out, env, n_frames, fps)
        elif c.mode == 'laneraw':
            res = self._lane_raw(out, env, n_frames, fps)
        elif c.mode == 'combinedraw':
            res = self._combined_raw(out, env, n_frames, fps)
        elif c.mode == 'lane':
            res = self._lane_only(out, env, n_frames, fps)
        else:
            res = self._pothole_pipeline(out, env, n_frames, fps)
        res.update(out_dir=str(out), elapsed_s=time.time() - t0, warnings=self.warnings, frames=n_frames, fps=fps)
        c.video = self.orig_video                                    # the summary names the video the person chose, not the converted copy
        txt = self._summary_text(res)
        open(out / 'summary.txt', 'w', encoding='utf-8').write(txt)
        json.dump({k: v for k, v in res.items() if k != 'events'}, open(out / 'summary.json', 'w'), indent=2, default=str)
        res['summary_text'] = txt
        self.progress(1.0, 'Done')
        self.log(f'\nResults are in {out}')
        return res

    # ------------------------------------------------------------------------------------------------ automatic 'road ends'
    def _auto_road_bottom(self, out, env):
        """Cameras that see their own bonnet need the 'road ends' row, or the lane tracker mistakes the bonnet for road (0% of frames on
        LaneTracking_2_1 without it). Try 'no value' first on the first 3 s; only when the lane is found in under 90% of those frames
        try 0.66 / 0.72 / 0.80 / 0.88 and keep the value that finds the lane most often (it must beat 'no value' by 15 points)."""
        self.progress(0.02, 'Finding where the road ends in the picture (first 3 s, a few trials)')
        results = {}
        for rb in (None, 0.66, 0.72, 0.80, 0.88):
            got = []
            cmd = [PY, HERE / 'lane_assist.py', self.cfg.video, '--mode', 'lane', '--lane', self.cfg.lane_model, '--width', 640,
                   '--lane-every', 3, '--max-seconds', 3, '--no-video', '--csv', out / 'auto_rb.csv', '--events-out', out / 'auto_rb_events.csv']
            if rb:
                cmd += ['--road-bottom', rb]

            def on_line(line, got=got):
                m = re.search(r'lane corridor available: (\d+)/(\d+)', line)
                if m:
                    got.append(int(m.group(1)) / max(1, int(m.group(2))))
            try:
                self._run(cmd, env, on_line)
            except Stopped:
                raise
            except Exception:
                got = []
            results[rb] = got[0] if got else 0.0
            if rb is None and results[None] >= 0.90:
                break
        for f in ('auto_rb.csv', 'auto_rb_events.csv'):
            (out / f).unlink(missing_ok=True)
        best = max(results, key=lambda k: (results[k], -(k or 0)))
        if best is not None and results[best] >= results[None] + 0.15:
            self.warnings.append(f'Road-ends row chosen automatically: {best:g} (lane found in {results[best] * 100:.0f}% of the first 3 s, '
                                 f'against {results[None] * 100:.0f}% with no value). Type your own value in section 5 to override.')
            self.log(f'Auto road-ends: {best:g}  trials: ' + ', '.join(f'{k if k else "none"}={v * 100:.0f}%' for k, v in results.items()))
            return best
        self.log('Auto road-ends: none needed  trials: ' + ', '.join(f'{k if k else "none"}={v * 100:.0f}%' for k, v in results.items()))
        return None

    # ------------------------------------------------------------------------------------------------ raw lane model
    def _lane_raw(self, out, env, n_frames, fps):
        """The lane model's own output on any video: no tracker, no camera numbers, no warnings, no sound."""
        c = self.cfg
        raw = out / 'lane_raw_tmp.mp4'
        cmd = [PY, HERE / 'lane_raw.py', c.video, '--model', c.lane_model, '--out', raw, '--csv', out / 'lane_raw_frames.csv',
               '--every', max(1, int(c.lane_every))]
        if c.preview:
            cmd += ['--preview', out / 'preview.jpg']

        def on_line(line):
            m = re.match(r'Processed (\d+) frames', line)
            if m:
                self.progress(0.03 + 0.85 * min(1.0, int(m.group(1)) / max(1, n_frames)), f'Analysing frame {m.group(1)} of {n_frames}')
        self._run(cmd, env, on_line)
        self.progress(0.92, 'Writing the final video')
        final = out / 'result.mp4'
        if shutil.which('ffmpeg'):
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-preset', 'fast', '-crf', '21', str(final)], check=True)
            raw.unlink(missing_ok=True)
        else:
            raw.replace(final)
        rows = self._read_csv(out / 'lane_raw_frames.csv')
        n = max(1, len(rows))
        lf = sum(1 for r in rows if r['left_boundary_conf'])
        rf = sum(1 for r in rows if r['right_boundary_conf'])
        both = sum(1 for r in rows if r['left_boundary_conf'] and r['right_boundary_conf'])
        self._write_events(out, [])
        return dict(mode='laneraw', events=[], video=str(final),
                    laneraw=dict(left_pct=round(100.0 * lf / n, 1), right_pct=round(100.0 * rf / n, 1), both_pct=round(100.0 * both / n, 1)))

    # ------------------------------------------------------------------------------------------------ raw combined
    def _combined_raw(self, out, env, n_frames, fps):
        """Both raw models on one video: pothole boxes + raw lane lines. No camera numbers, no speed, no tracker, no warnings, no sound."""
        c = self.cfg
        raw = out / 'combined_raw_tmp.mp4'
        cmd = [PY, HERE / 'raw_combined.py', c.video, '--pothole-model', c.pothole_model, '--lane-model', c.lane_model, '--conf', c.conf,
               '--imgsz', c.imgsz, '--lane-every', max(1, int(c.lane_every)), '--out', raw, '--csv', out / 'detect_boxes.csv',
               '--tracks-csv', out / 'detect_potholes.csv', '--lane-csv', out / 'lane_raw_frames.csv']
        if c.preview:
            cmd += ['--preview', out / 'preview.jpg']

        def on_line(line):
            m = re.match(r'Processed (\d+) frames', line)
            if m:
                self.progress(0.03 + 0.85 * min(1.0, int(m.group(1)) / max(1, n_frames)), f'Analysing frame {m.group(1)} of {n_frames}')
        self._run(cmd, env, on_line)
        self.progress(0.92, 'Writing the final video')
        final = out / 'result.mp4'
        if shutil.which('ffmpeg'):
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-preset', 'fast', '-crf', '21', str(final)], check=True)
            raw.unlink(missing_ok=True)
        else:
            raw.replace(final)
        rows = self._read_csv(out / 'detect_potholes.csv')
        boxes = self._read_csv(out / 'detect_boxes.csv')
        lrows = self._read_csv(out / 'lane_raw_frames.csv')
        events = [dict(t=float(r['first_time_s']), kind='DETECTED', voice='',
                       text=f'Pothole #{r["track_id"]} first seen ({r["position_when_first_seen"].lower()}, best confidence '
                            f'{float(r["best_confidence"]) * 100:.0f}%, in view until {float(r["last_time_s"]):.1f}s)') for r in rows]
        events.sort(key=lambda e: e['t'])
        self._write_events(out, events)
        frames_with = len({b['frame'] for b in boxes})
        n = max(1, len(lrows))
        lf = sum(1 for r in lrows if r['left_boundary_conf']); rf = sum(1 for r in lrows if r['right_boundary_conf'])
        both = sum(1 for r in lrows if r['left_boundary_conf'] and r['right_boundary_conf'])
        return dict(mode='combinedraw', events=events, video=str(final),
                    detect=dict(potholes=len(rows), frames_with_box=frames_with, pct_frames=round(100.0 * frames_with / max(1, n_frames), 1)),
                    laneraw=dict(left_pct=round(100.0 * lf / n, 1), right_pct=round(100.0 * rf / n, 1), both_pct=round(100.0 * both / n, 1)))

    # ------------------------------------------------------------------------------------------------ detect only
    def _detect_only(self, out, env, n_frames, fps):
        """Boxes only: no camera numbers, no speed, no distances, no warnings, no sound."""
        c = self.cfg
        raw = out / 'detect_raw.mp4'
        cmd = [PY, HERE / 'pothole_detect.py', c.video, '--model', c.pothole_model, '--conf', c.conf, '--imgsz', c.imgsz,
               '--out', raw, '--csv', out / 'detect_boxes.csv', '--tracks-csv', out / 'detect_potholes.csv']
        if c.preview:
            cmd += ['--preview', out / 'preview.jpg']

        def on_line(line):
            m = re.match(r'Processed (\d+) frames', line)
            if m:
                self.progress(0.03 + 0.85 * min(1.0, int(m.group(1)) / max(1, n_frames)), f'Analysing frame {m.group(1)} of {n_frames}')
        self._run(cmd, env, on_line)
        self.progress(0.92, 'Writing the final video')
        final = out / 'result.mp4'
        if shutil.which('ffmpeg'):
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-preset', 'fast', '-crf', '21', str(final)], check=True)
            raw.unlink(missing_ok=True)
        else:
            raw.replace(final)
        rows = self._read_csv(out / 'detect_potholes.csv')
        boxes = self._read_csv(out / 'detect_boxes.csv')
        events = []
        for r in rows:
            events.append(dict(t=float(r['first_time_s']), kind='DETECTED', voice='',
                               text=f'Pothole #{r["track_id"]} first seen ({r["position_when_first_seen"].lower()}, best confidence '
                                    f'{float(r["best_confidence"]) * 100:.0f}%, in view until {float(r["last_time_s"]):.1f}s)'))
        events.sort(key=lambda e: e['t'])
        self._write_events(out, events)
        frames_with = len({b['frame'] for b in boxes})
        confs = [float(b['confidence']) for b in boxes]
        stats = dict(potholes=len(rows), frames_with_box=frames_with,
                     pct_frames=round(100.0 * frames_with / max(1, n_frames), 1),
                     mean_conf=round(sum(confs) / len(confs), 2) if confs else None)
        return dict(mode='detect', events=events, video=str(final), detect=stats)

    def _lane_events(self, path):
        """Lane events from lane_events.csv: departure pings (LDW) and lane-change labels (LANE_CHANGE). A departure ping that
        is followed by a lane change within 4 s was the start of that lane change, so it is removed."""
        sys.path.insert(0, str(HERE))
        from lane_assist import drop_alerts_before_lane_change
        rows = self._read_csv(path)
        lc = [float(r['time_s']) for r in rows if r.get('kind') == 'LANE_CHANGE']
        keep_t = set(drop_alerts_before_lane_change([float(r['time_s']) for r in rows if r.get('kind') != 'LANE_CHANGE'], lc))
        out = []
        for r in rows:
            t = float(r['time_s'])
            if r.get('kind') == 'LANE_CHANGE':
                out.append(dict(t=t, kind='LANE_CHANGE', text=r['message'], voice=''))          # a label only: no sound, no banner
            elif t in keep_t:
                out.append(dict(t=t, kind='LDW', text=r['message'], voice=''))                  # ping only: no voice, no banner
        return out

    # ------------------------------------------------------------------------------------------------ lane only
    def _lane_only(self, out, env, n_frames, fps):
        c = self.cfg
        cmd = [PY, HERE / 'lane_assist.py', c.video, '--mode', 'lane', '--lane', c.lane_model, '--width', c.lane_width,
               '--out', out / 'result.mp4', '--csv', out / 'lane_frames.csv', '--events-out', out / 'lane_events.csv',
               '--lane-every', max(1, int(c.lane_every)), '--lane-extend', c.lane_extend, '--ref-row', c.ref_row]
        if c.road_bottom:
            cmd += ['--road-bottom', c.road_bottom]
        if c.cam_x != 'auto':
            cmd += ['--cam-x', c.cam_x, '--no-auto-center']

        def on_line(line):
            m = re.match(r'processed (\d+)/(\d+)', line)
            if m:
                self.progress(0.05 + 0.80 * int(m.group(1)) / max(1, int(m.group(2))), f'Lane tracking {m.group(1)}/{m.group(2)} frames')
            elif line.startswith('=== SUMMARY'):
                self.progress(0.88, 'Writing the video')
        self._run(cmd, env, on_line)
        events = self._lane_events(out / 'lane_events.csv')
        self._write_events(out, events)
        return dict(mode='lane', events=events, lane=self._lane_stats(out / 'lane_frames.csv'),
                    video=str(out / 'result.mp4'))

    # ------------------------------------------------------------------------------------------------ pothole / combined
    def _pothole_pipeline(self, out, env, n_frames, fps):
        c = self.cfg
        combined = c.mode == 'combined'
        speed_note = ''
        # ---- speed
        if c.speed_source == 'ocr':
            self.progress(0.02, 'Reading the speed stamp (slow, a few minutes)')
            speed_csv = out / 'speed_from_stamp.csv'
            vs = Path(self.orig_video).stat()           # key on the file the person chose (a converted copy changes every run)
            cache = Path(c.out_root) / 'speed_cache' / f'{stem_of(self.orig_video)}_{vs.st_size}_{int(vs.st_mtime)}.csv'
            chk_cache = cache.with_name(cache.stem + '_check.jpg')
            roi_cache = cache.with_name(cache.stem + '_roi.json')
            if cache.exists():
                shutil.copy(cache, speed_csv)
                if chk_cache.exists():
                    shutil.copy(chk_cache, out / 'speed_check.jpg')
                if roi_cache.exists():
                    shutil.copy(roi_cache, speed_csv.with_suffix('.roi.json'))
                self.log(f'Using the speed readings saved from an earlier run of this video: {cache.name}')
            else:
                self._run([PY, HERE / 'auto_speed_v4.py', c.video, '--out', speed_csv, '--debug', out / 'speed_roi.jpg', '--check', out / 'speed_check.jpg'], env, lambda l: None)
                cache.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(speed_csv, cache)
                if (out / 'speed_check.jpg').exists():
                    shutil.copy(out / 'speed_check.jpg', chk_cache)
                if speed_csv.with_suffix('.roi.json').exists():
                    shutil.copy(speed_csv.with_suffix('.roi.json'), roi_cache)
            # the enlarged-stamp check box in the result video is drawn only for the Hyundai i10 camera presets; other cameras keep the plain video
            speed_arg = ['--speed', speed_csv] + (['--stamp-check'] if str(c.preset_name).startswith('Hyundai i10') else [])
            speed_note = 'stamp (OCR)'
        elif c.speed_source == 'csv':
            speed_arg, speed_note = ['--speed', c.speed_csv], 'speed CSV given'
        else:
            speed_arg, speed_note = ['--speed-const', c.speed_const], f'ASSUMED constant {c.speed_const:g} km/h'
        raw = out / 'pipeline_raw.mp4'
        cmd = [PY, HERE / 'speed_warning_final.py', c.video, '--model', c.pothole_model] + speed_arg + [
            '--quiet-below-kmh', c.quiet_below, '--active-below', c.switch_kmh, '--votes', c.votes, '--window', c.window, '--conf', c.conf, '--imgsz', c.imgsz, '--cam-height', c.height,
            f'--pitch={c.pitch}', '--hfov', c.hfov, '--hood', c.hood,
            '--out', raw, '--log', out / 'pothole_frames.csv', '--events', out / 'pothole_events.csv']
        if c.preview:
            cmd += ['--preview', out / 'preview.jpg']
        if combined:
            env['LANE_FRAMES_CSV'] = str(out / 'lane_frames.csv')
            env['LANE_EVENTS_CSV'] = str(out / 'lane_events.csv')
            env['LANE_POS_CSV'] = str(out / 'lane_pothole_position.csv')
            cmd += ['--lane-module', HERE / 'lane_hook_ldw.py']
        base = 0.10 if c.speed_source == 'ocr' else 0.03

        def on_line(line):
            m = re.match(r'Processed (\d+) frames', line)
            if m:
                self.progress(base + (0.80 - base) * min(1.0, int(m.group(1)) / max(1, n_frames)),
                              f'Analysing frame {m.group(1)} of {n_frames}')
            m = re.match(r'Distance outside ([\d.]+)-([\d.]+) m .*: (\d+) confirmed track IDs \(closer than [\d.]+ m: (\d+), farther than [\d.]+ m[^:]*: (\d+)\)', line)
            if m and int(m.group(3)) > 0:
                near, far = int(m.group(4)), int(m.group(5))
                why = (f'{far} looked farther than {m.group(2)} m and {near} closer than {m.group(1)} m. ' if near and far else
                       (f'All looked farther than {m.group(2)} m (small boxes high up in the picture). ' if far else
                        f'All only ever appeared closer than {m.group(1)} m: at high speed a pothole is under the car a fraction of a second after it is first confirmed. '))
                self.warnings.append(f'{m.group(3)} pothole track IDs (the same pothole can get several) were found by the model but their ESTIMATED distance was never inside '
                                     f'{m.group(1)}-{m.group(2)} m, so they are NOT drawn or counted. {why}'
                                     'Potholes that merely pass under the near limit at the end of their track are normal and are not counted here. '
                                     'If the other cases look wrong, the estimate depends on the camera numbers: try the camera preset closest to your camera.')
        self._run(cmd, env, on_line)
        # ---- events (pothole alerts with position in lane, rough-road advisories, lane departure)
        self.progress(0.82, 'Building warnings')
        events = self._build_events(out, combined)
        self._write_events(out, events)
        # ---- final video: banners (+ sound if ffmpeg exists)
        self.progress(0.86, 'Writing the final video')
        video = self._finalize_video(raw, out, events)
        stats = self._pothole_stats(out)
        return dict(mode=c.mode, events=events, video=str(video), speed_note=speed_note, pothole=stats,
                    lane=self._lane_stats(out / 'lane_frames.csv') if combined else None)

    def _build_events(self, out, combined):
        sys.path.insert(0, str(HERE))
        import advisory_layer as adv
        frames_csv = out / 'pothole_frames.csv'
        rows = adv.load_frames(str(frames_csv)) if frames_csv.exists() and frames_csv.stat().st_size > 0 else []
        pos = {}
        if combined and (out / 'lane_pothole_position.csv').exists():
            for r in self._read_csv(out / 'lane_pothole_position.csv'):
                pos[(int(r['frame']), int(float(r['track_id'])))] = r['position']
        events = []
        for r in self._read_csv(frames_csv):
            if int(float(r.get('alert_new') or 0)) != 1:
                continue
            p = pos.get((int(r['frame']), int(float(r['track_id']))))
            brake = r['status'] == 'BRAKE'
            where = {'LEFT': 'left', 'RIGHT': 'right', 'CENTRE': 'in the middle'}.get(p, '')
            # ONE pothole warning text (WARN and BRAKE look the same to the driver) + the rough-road warning = two warnings
            text = f'POTHOLE {p} - SLOW DOWN' if p else 'POTHOLE AHEAD - SLOW DOWN'
            events.append(dict(t=float(r['time_s']), kind='POTHOLE', text=text, voice=''))      # a banner only: no beep, no speech
        # rough road: rough_min different potholes inside rough_window_s seconds, at 'rough road from' km/h or more (default 40).
        # This is the only pothole warning that makes a sound (beep + voice), at most once per 15 s.
        ns = argparse.Namespace(min_frames=3, min_potholes=self.cfg.rough_min, window=self.cfg.rough_window_s, min_speed=max(self.cfg.rough_min_kmh, self.cfg.quiet_below), repeat=15.0, min_gap=1.0, hyst=2.0)
        if rows:
            for t, kind, text, voice in adv.build_events(rows, ns)[0]:
                if kind == 'ROUGH_ROAD':
                    ev = adv.LAST_EVIDENCE.get(round(float(t), 3))
                    detail = (f'{ev["n"]} different potholes within {ev["last"] - ev["first"]:.1f} s (tracks {", ".join(str(i) for i in ev["ids"])}) '
                              f'at {ev["speed"]:.0f} km/h') if ev else ''
                    events.append(dict(t=float(t), kind='ROUGH_ROAD', text=text, voice=voice, detail=detail))
        if combined:
            events += self._lane_events(out / 'lane_events.csv')
        events.sort(key=lambda e: e['t'])
        # one banner per POTHOLE_GAP_S seconds: a row of potholes (or one patch split in several boxes) must not become a row of banners.
        # The suppressed ones are still in pothole_frames.csv / pothole_events.csv; only the announcement is skipped.
        keep, skipped = [], 0
        for e in events:
            if e['kind'] == 'POTHOLE' and any(k['kind'] == 'POTHOLE' and 0 <= e['t'] - k['t'] < POTHOLE_GAP_S for k in keep):
                skipped += 1
                continue
            keep.append(e)
        if skipped:
            self.warnings.append(f'{skipped} further pothole warning(s) came within {POTHOLE_GAP_S:g} s of another and were not announced (no banner). '
                                 'They are still in pothole_frames.csv.')
        return keep

    def _finalize_video(self, raw, out, events):
        sys.path.insert(0, str(HERE))
        import advisory_layer as adv
        final = out / 'result.mp4'
        tup = [(e['t'], e['kind'], e['text'], e['voice']) for e in events]
        with tempfile.TemporaryDirectory() as tmp:
            import cv2
            cap = cv2.VideoCapture(str(raw)); W = int(cap.get(3)); Hh = int(cap.get(4)); cap.release()
            size = max(0.52, W / 1600, min(W, Hh) / 900); dy = max(24, int(31 * size)); hud_h = max(65, dy * 4)      # same formula as speed_warning_final.overlay
            banner, fps, n, _ = adv.render(str(raw), [e for e in tup if e[1] not in ('LDW', 'LANE_CHANGE')], str(final) + '.tmp.mp4', 4.0, tmp, banner_top_px=hud_h + 6)
            assumed = self.cfg.mode in ('pothole', 'combined') and self.cfg.speed_source == 'const'
            if assumed:
                self.log('Sound: off, because the speed is an assumed number and not a real speed (banners are still shown)')
            if self.cfg.sound and not assumed and shutil.which('ffmpeg'):
                wav = os.path.join(tmp, 'a.wav')
                has_voice = adv.make_audio([e for e in tup if e[1] in ('ROUGH_ROAD', 'LDW')], n / fps, wav, tmp)      # single potholes are silent
                subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', banner, '-i', wav, '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                '-preset', 'fast', '-crf', '21', '-c:a', 'aac', '-shortest', str(final)], check=True)
                self.log('Sound: rough-road beep + voice and the lane-departure ping only; single potholes are silent')
            else:
                shutil.copy(banner, final)
                self.warnings.append('No sound: the speed is an assumed number, so the warnings are shown but not spoken.' if assumed else
                                     'The saved video has no sound (ffmpeg not found). The app plays the warning sounds itself when you press Play.'
                                     if not shutil.which('ffmpeg') else 'Sound was switched off.')
        raw_removed = False
        try:
            Path(str(final) + '.tmp.mp4').unlink(missing_ok=True); raw.unlink(); raw_removed = True
        except Exception:
            pass
        return final

    # ------------------------------------------------------------------------------------------------ logs and stats
    @staticmethod
    def _read_csv(path):
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            return []
        with open(path, newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _write_events(out, events):
        with open(out / 'events_all.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(['time_s', 'kind', 'message', 'voice', 'detail'])
            for e in events:
                w.writerow([f'{e["t"]:.2f}', e['kind'], e['text'], e['voice'], e.get('detail', '')])

    def _lane_stats(self, path):
        rows = self._read_csv(path)
        if not rows:
            return None
        n = len(rows)
        avail = sum(1 for r in rows if r['lane_available'] == '1')
        offs = [float(r['offset_lane_widths']) for r in rows if r.get('offset_lane_widths') not in ('', None)]
        states = {}
        for r in rows:
            states[r['ldw_state']] = states.get(r['ldw_state'], 0) + 1
        return dict(frames=n, availability_pct=round(100 * avail / n, 1), states=states,
                    max_abs_offset=round(max((abs(v) for v in offs), default=0), 3))

    def _pothole_stats(self, out):
        rows = self._read_csv(out / 'pothole_frames.csv')
        ev = self._read_csv(out / 'pothole_events.csv')
        speeds = [float(r['speed_kmh']) for r in rows if r.get('speed_kmh') not in ('', None)]
        alerts = sum(1 for r in rows if r.get('alert_new') == '1')
        by_track = {}
        for r in rows:
            by_track.setdefault(r['track_id'], set()).add(r['status'])
        off_only = {t for t, st in by_track.items() if st == {'OFF_PATH'}}
        passive_tracks = {t for t, st in by_track.items() if 'PASSIVE' in st}
        in_time = 0; judged = 0
        first = {}
        for r in rows:
            first.setdefault(r['track_id'], r)
        for e in ev:
            r = first.get(e['track_id'])
            if r and r.get('stopping_distance_m') not in ('', None):
                judged += 1
                if float(e['first_distance_m']) >= float(r['stopping_distance_m']):
                    in_time += 1
        return dict(tracks=len(ev), off_lane=len(off_only), passive_tracks=len(passive_tracks), new_alerts=alerts,
                    speed_range=(round(min(speeds)), round(max(speeds))) if speeds else None,
                    first_seen_in_time=f'{in_time} of {judged}')

    def _summary_text(self, res):
        c = self.cfg
        if res.get('mode') == 'laneraw':
            d = res['laneraw']
            L = [f'RoadVision result - {Path(c.video).name}',
                 f'mode: lane model, raw output | processed {res["frames"]} frames at {res["fps"]:.1f} fps in {res["elapsed_s"]/60:.1f} min '
                 f'({res["frames"]/max(res["elapsed_s"],1e-6):.2f} frames/s)',
                 f'left boundary predicted in {d["left_pct"]}% of frames | right boundary in {d["right_pct"]}% | both in {d["both_pct"]}%',
                 'Blue = left ego-lane boundary, orange = right ego-lane boundary, with the model\'s confidence. This is the model alone: no tracker, '
                 'no camera settings, no road-ends value, no warnings, no sound.', '',
                 'Limits: a missing mask means the model did not predict that boundary in that frame (faint paint, glare, bonnet, lane splits). '
                 'The tracked-lane modes fill short gaps; this mode does not. Research demo, not a safety device.']
            L += ['NOTE: ' + w for w in res.get('warnings', [])]
            return '\n'.join(L) + '\n'
        if res.get('mode') == 'combinedraw':
            d, ln = res['detect'], res['laneraw']
            L = [f'RoadVision result - {Path(c.video).name}',
                 f'mode: raw combined (both models, nothing else) | processed {res["frames"]} frames at {res["fps"]:.1f} fps in {res["elapsed_s"]/60:.1f} min',
                 f'potholes confirmed: {d["potholes"]} (a track ID is not a pothole count) | frames with a pothole box: {d["pct_frames"]}%',
                 f'lane lines: left predicted in {ln["left_pct"]}% of frames | right in {ln["right_pct"]}% | both in {ln["both_pct"]}%',
                 'Amber boxes = pothole model. Blue = left lane line, orange = right lane line, as the lane model predicts them. '
                 'No tracker, camera numbers, speed, warnings or sound.']
            L += ['NOTE: ' + w for w in res.get('warnings', [])]
            return '\n'.join(L) + '\n'
        if res.get('mode') == 'detect':
            d = res['detect']
            L = [f'RoadVision result - {Path(c.video).name}',
                 f'mode: detect only | processed {res["frames"]} frames at {res["fps"]:.1f} fps in {res["elapsed_s"]/60:.1f} min '
                 f'({res["frames"]/max(res["elapsed_s"],1e-6):.2f} frames/s)',
                 f'potholes confirmed: {d["potholes"]} (a track ID is not a pothole count: one pothole can get two IDs, two close ones can share one)',
                 f'frames with at least one pothole box: {d["frames_with_box"]} of {res["frames"]} ({d["pct_frames"]}%)'
                 + (f' | average confidence {d["mean_conf"]}' if d['mean_conf'] is not None else ''),
                 f'settings: confidence {c.conf:g}, image size {c.imgsz}',
                 'No camera settings, speed, distances, warnings or sound are used in this mode.', '',
                 'Potholes (time first seen):']
            for e in res['events']:
                L.append(f'  {e["t"]:6.2f}s  {e["text"]}')
            L += ['', 'Limits: boxes are the model\'s output, not ground truth. Watch the video for false boxes (raise confidence) and '
                      'missed potholes (lower confidence, or use image size 960). Research demo, not a safety device.']
            L += ['NOTE: ' + w for w in res.get('warnings', [])]
            return '\n'.join(L) + '\n'
        L = [f'RoadVision result - {Path(c.video).name}', f'mode: {c.mode} | processed {res["frames"]} frames at {res["fps"]:.1f} fps '
             f'in {res["elapsed_s"]/60:.1f} min ({res["frames"]/max(res["elapsed_s"],1e-6):.2f} frames/s)']
        if res.get('speed_note'):
            L.append('speed: ' + res['speed_note'])
        p = res.get('pothole')
        if p:
            L.append(f'potholes: {p["tracks"]} confirmed track IDs (an ID is not a pothole count) | warnings shown: {p["new_alerts"]}'
                     f' | off-lane tracks ignored: {p["off_lane"]}' + (f' | speed {p["speed_range"][0]}-{p["speed_range"][1]} km/h' if p['speed_range'] else ''))
            L.append(f'detected early enough to stop (estimated distance vs stopping distance): {p["first_seen_in_time"]}')
        ln = res.get('lane')
        if ln:
            L.append(f'lane: found in {ln["availability_pct"]}% of frames | largest offset {ln["max_abs_offset"]} lane widths | states {ln["states"]}')
        ev = res.get('events') or []
        L.append(f'warnings in the video: {len(ev)}')
        for e in ev:
            L.append(f'  {e["t"]:6.2f}s  {e["kind"]:10s} {e["text"]}' + (f'  [{e["detail"]}]' if e.get('detail') else ''))
        L += ['', 'Limits: distances are estimates from a flat-road one-camera formula (calibrate before quoting numbers); '
                  f'single potholes: silent banner below {c.switch_kmh:g} km/h, only boxed and logged at or above it; rough-road warning (beep + voice) when {c.rough_min} different potholes come within {c.rough_window_s:g} s at {max(c.rough_min_kmh, c.quiet_below):g} km/h or more. Research demo, not a safety device.']
        if res.get('lane') or res.get('mode') == 'lane':
            L.append('Lane offset assumes the camera is centred on the car (or auto-centred on the clip median). The camera cannot see the '
                     'turn indicator, so a deliberate lane change can still give a lane drift warning.')
        L += ['NOTE: ' + w for w in res.get('warnings', [])]
        return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--mode', choices=['detect', 'laneraw', 'combinedraw', 'pothole', 'lane', 'combined'], default='detect')
    ap.add_argument('--out-root', default=str(HERE / 'outputs'))
    ap.add_argument('--pothole-model', default=''); ap.add_argument('--lane-model', default=str(DEFAULT_LANE_MODEL))
    ap.add_argument('--speed-const', type=float); ap.add_argument('--speed-csv'); ap.add_argument('--speed-ocr', action='store_true')
    ap.add_argument('--preset', choices=list(CAMERA_PRESETS), default=None, help='camera preset; if left out, a clip we know by file name (pothole8, pothole3, LaneTracking_2) gets its own')
    ap.add_argument('--height', type=float); ap.add_argument('--pitch', type=float); ap.add_argument('--hfov', type=float)
    ap.add_argument('--switch-kmh', type=float, help='km/h: below = silent single-pothole banner, at or above = single potholes only boxed and logged (default 40)')
    ap.add_argument('--rough-n', type=int, help='rough-road warning (beep + voice): this many different potholes ... (default 5)')
    ap.add_argument('--rough-window', type=float, help='... within this many seconds (default 10)')
    ap.add_argument('--rough-kmh', type=float, help='the rough-road warning is only given at this speed or more (default 40; tested up to 100 km/h)')
    ap.add_argument('--ref-row', type=float, help='row (fraction of H) where the lane offset is measured (0 = bottom of the corridor)')
    ap.add_argument('--lane-extend', type=float, help='drawn lane length: negative = cut this fraction off the far end (default -0.2), 0 = as fitted, positive = longer ahead (fraction of H, max 0.15)')
    ap.add_argument('--quiet-below', type=float, help='km/h; no alert/banner/beep below this speed (default 15, 0 = off)')
    ap.add_argument('--hood', type=float); ap.add_argument('--road-bottom', type=float)
    ap.add_argument('--imgsz', type=int, default=960); ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--lane-width', type=int, default=640); ap.add_argument('--lane-every', type=int, default=1)
    ap.add_argument('--no-ldw', action='store_true'); ap.add_argument('--cam-x', default='auto')
    ap.add_argument('--no-sound', action='store_true')
    a = ap.parse_args()
    cfg = Config(video=a.video, mode=a.mode, out_root=a.out_root, pothole_model=a.pothole_model, lane_model=a.lane_model,
                 imgsz=a.imgsz, conf=a.conf, lane_width=a.lane_width, lane_every=a.lane_every, ldw=not a.no_ldw, cam_x=a.cam_x,
                 sound=not a.no_sound)
    prof = guess_clip_profile(a.video) if a.preset is None else None
    cfg.apply_preset(a.preset or (prof['preset'] if prof else 'Typical dashcam (default estimates)'))
    if prof:
        print(f'Recognised clip "{prof["name"]}": camera settings taken from its profile ({prof["preset"]})')
        if 'road_bottom' in prof:
            cfg.road_bottom = prof['road_bottom']
    if prof and 'lane_extend' in prof:
        cfg.lane_extend = prof['lane_extend']
    if a.ref_row is not None:
        cfg.ref_row = a.ref_row
    if a.lane_extend is not None:
        cfg.lane_extend = a.lane_extend
    if a.switch_kmh is not None:
        cfg.switch_kmh = a.switch_kmh
    if a.quiet_below is not None:
        cfg.quiet_below = a.quiet_below
    if a.rough_n is not None:
        cfg.rough_min = a.rough_n
    if a.rough_window is not None:
        cfg.rough_window_s = a.rough_window
    if a.rough_kmh is not None:
        cfg.rough_min_kmh = a.rough_kmh
    for k in ('height', 'pitch', 'hfov', 'hood', 'road_bottom'):
        if getattr(a, k.replace('-', '_')) is not None:
            setattr(cfg, k, getattr(a, k))
    if a.speed_csv:
        cfg.speed_source, cfg.speed_csv = 'csv', a.speed_csv
    elif a.speed_ocr:
        cfg.speed_source = 'ocr'
    elif a.speed_const is not None:
        cfg.speed_const = a.speed_const
    res = Runner(cfg, progress=lambda f, t: print(f'[{f*100:3.0f}%] {t}', flush=True)).run()
    print('\n' + res['summary_text'])


if __name__ == '__main__':
    main()
