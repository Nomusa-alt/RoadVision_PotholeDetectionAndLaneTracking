#!/usr/bin/env python3
"""
bench_fps.py - measure end-to-end speed of the pothole + lane pipeline on THIS machine (works on Windows/PowerShell, Linux, Colab).

  python bench_fps.py VIDEO --pothole best.pt [--lane lane_model_best.pt] [--width 640] [--pothole-imgsz 640]
                      [--lane-every 1] [--frames 150] [--road-bottom 0.72] [--threads 4]

Reports mean / median / P95 milliseconds per stage and the resulting FPS. Frames are resized to --width (keeping aspect)
BEFORE both models, like the Phase 2 benchmark (640x360). The first 5 frames are warm-up and are not counted.
FPS = 1000 / mean total ms per frame (lane cost is averaged over frames when --lane-every > 1).
"""
import argparse, os, sys, time
import numpy as np, cv2

p = argparse.ArgumentParser()
p.add_argument('video'); p.add_argument('--pothole', required=True); p.add_argument('--lane')
p.add_argument('--width', type=int, default=640); p.add_argument('--pothole-imgsz', type=int, default=640)
p.add_argument('--lane-every', type=int, default=1); p.add_argument('--frames', type=int, default=150)
p.add_argument('--road-bottom'); p.add_argument('--threads', type=int, default=0)
a = p.parse_args()
if a.road_bottom: os.environ['LANE_ROAD_BOTTOM'] = a.road_bottom
if a.lane: os.environ['LANE_MODEL'] = a.lane
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
if a.threads: torch.set_num_threads(a.threads)
from ultralytics import YOLO
pm = YOLO(a.pothole)
lane = None
if a.lane:
    import lane_hook_v15 as lane
cap = cv2.VideoCapture(a.video); assert cap.isOpened(), 'cannot open video'
tp, tl, tt = [], [], []
n = 0
while n < a.frames + 5:
    ok, f = cap.read()
    if not ok: break
    if f.shape[1] != a.width:
        f = cv2.resize(f, (a.width, int(f.shape[0] * a.width / f.shape[1])))
    t0 = time.perf_counter()
    pm.predict(f, imgsz=a.pothole_imgsz, conf=0.25, verbose=False)
    t1 = time.perf_counter()
    lane_ms = 0.0
    if lane is not None and n % a.lane_every == 0:
        lane.lane_polygon(f); lane_ms = (time.perf_counter() - t1) * 1000
    elif lane is not None:
        lane_ms = 0.0
    if n >= 5:
        tp.append((t1 - t0) * 1000); tl.append(lane_ms); tt.append((t1 - t0) * 1000 + lane_ms)
    n += 1
def s(x): x = np.array(x); return f'mean {x.mean():6.1f}  median {np.median(x):6.1f}  P95 {np.percentile(x,95):6.1f} ms'
print(f'\nframes timed: {len(tt)}  | frame {a.width}px wide | pothole imgsz {a.pothole_imgsz} | lane every {a.lane_every} | threads {torch.get_num_threads()}')
print('pothole :', s(tp))
if lane is not None: print('lane    :', s(tl), '(0 on skipped frames)')
print('total   :', s(tt))
print(f'==> {1000/np.mean(tt):.1f} FPS mean | {1000/np.percentile(tt,95):.1f} FPS at the P95 (worst-case) frame')
