"""RAW combined: the pothole model's boxes AND the lane model's raw lane lines on the same video.
No tracker, no corridor, no camera numbers, no speed, no warnings, no sound. It is the two raw models side by side.

    python raw_combined.py clip.mp4 --pothole-model best.pt --lane-model lane_model_ft1.pt --out raw_combined.mp4
Writes the video plus the same CSVs the two raw modes write (detect_boxes.csv, detect_potholes.csv, lane_raw_frames.csv).
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

from speed_warning_legacy import load_detector, iou
from speed_warning_final import TrackManager
from pothole_detect import put_text, position_word, BOX, WHITE
from lane_raw import x_at_row, REF_ROWS

LCOL = {0: (255, 140, 0), 1: (0, 140, 255)}           # BGR: left boundary = blue, right boundary = orange


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--pothole-model', required=True); ap.add_argument('--lane-model', required=True)
    ap.add_argument('--out', default='raw_combined.mp4')
    ap.add_argument('--csv', default='detect_boxes.csv'); ap.add_argument('--tracks-csv', default='detect_potholes.csv')
    ap.add_argument('--lane-csv', default='lane_raw_frames.csv')
    ap.add_argument('--conf', type=float, default=0.30); ap.add_argument('--imgsz', type=int, default=960)
    ap.add_argument('--lane-conf', type=float, default=0.20); ap.add_argument('--lane-imgsz', type=int, default=640)
    ap.add_argument('--lane-every', type=int, default=1)
    ap.add_argument('--votes', type=int, default=2); ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--max-misses', type=int, default=8); ap.add_argument('--iou', type=float, default=0.08)
    ap.add_argument('--hold', type=int, default=4)
    ap.add_argument('--preview')
    a = ap.parse_args()

    from ultralytics import YOLO
    import torch
    lane_model = YOLO(a.lane_model)
    device = 0 if torch.cuda.is_available() else 'cpu'
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit('Could not open video: ' + a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for dest in (a.out, a.csv, a.tracks_csv, a.lane_csv):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    if not writer.isOpened():
        raise SystemExit('Could not open the output video file: ' + a.out)
    detector = load_detector(a.pothole_model, a.conf, a.imgsz, fps=fps)
    tracker = TrackManager(a.votes, a.window, a.max_misses, a.iou)

    short = min(W, H)
    fs = max(0.9, short / 700.0); th = max(2, int(round(fs * 1.6))); box_th = max(3, int(round(short / 260.0)))
    bar_h = int(round(46 * fs)) + 14
    seen = {}; frames = 0; last = []; lseen = {0: 0, 1: 0}
    fb = open(a.csv, 'w', newline='', encoding='utf-8'); wb = csv.writer(fb)
    wb.writerow(['frame', 'time_s', 'track_id', 'confidence', 'x1', 'y1', 'x2', 'y2', 'width_pct_of_frame', 'position'])
    fl = open(a.lane_csv, 'w', newline=''); wl = csv.writer(fl)
    wl.writerow(['frame', 'time_s', 'left_boundary_conf', 'right_boundary_conf'] + [f'{s}_x_at_{int(r * 100)}pct' for r in REF_ROWS for s in ('left', 'right')])
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frames / fps
            clean = frame.copy()                      # the pothole model must see the picture WITHOUT the lane colours
            # ---- lane model, raw
            if frames % max(1, a.lane_every) == 0:
                r = lane_model.predict(clean, imgsz=a.lane_imgsz, conf=a.lane_conf, device=device, verbose=False)[0]
                last = []
                if r.masks is not None and r.boxes is not None:
                    for poly, cls, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                        if len(poly) >= 3:
                            last.append((poly.astype(np.int32), int(cls), float(cf)))
            best = {0: 0.0, 1: 0.0}; bx = {0: {}, 1: {}}
            ov = frame.copy()
            for poly, cls, cf in last:
                cv2.fillPoly(ov, [poly], LCOL.get(cls, (0, 255, 0)))
                if cf >= best.get(cls, 0.0):
                    bx[cls] = {r: x_at_row(poly, r * frame.shape[0]) for r in REF_ROWS}
                best[cls] = max(best.get(cls, 0.0), cf)
            frame = cv2.addWeighted(ov, 0.5, frame, 0.5, 0)
            for poly, cls, cf in last:
                cv2.polylines(frame, [poly], True, LCOL.get(cls, (0, 255, 0)), max(1, short // 400), cv2.LINE_AA)
            for k in (0, 1):
                lseen[k] += best[k] > 0
            wl.writerow([frames, f'{t:.3f}', f'{best[0]:.2f}' if best[0] else '', f'{best[1]:.2f}' if best[1] else '',
                      *[(f'{bx[k][r] / frame.shape[1]:.4f}' if bx[k].get(r) is not None else '') for r in REF_ROWS for k in (0, 1)]])
            # ---- pothole model, raw (same drawing as the detect-only mode)
            tracks = tracker.update(detector(clean))
            held = [tr for tr in tracker.tracks if 0 < tr['misses'] <= a.hold and tr['observed'] >= a.votes
                    and not any(iou(tr['box'], cur['box']) > 0.2 for cur in tracks)]
            for tr in tracks:
                x1, y1, x2, y2 = [int(round(q)) for q in tr['box']]; conf = tr['conf']
                pos = position_word(((x1 + x2) / 2.0) / W)
                wb.writerow([frames, f'{t:.3f}', tr['id'], f'{conf:.3f}', x1, y1, x2, y2, f'{100.0 * (x2 - x1) / W:.1f}', pos])
                rec = seen.setdefault(tr['id'], dict(first=t, last=t, n=0, best=0.0, pos=pos))
                rec['last'] = t; rec['n'] += 1; rec['best'] = max(rec['best'], conf)
                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX, box_th)
                label = f'Pothole {conf * 100:.0f}%'
                (tw, thh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, th)
                ty = y1 - 8 if y1 - 8 - thh > bar_h else y2 + thh + 10
                put_text(frame, label, (max(2, min(x1, W - tw - 4)), ty), fs * 0.8, BOX, th)
            for tr in held:
                x1, y1, x2, y2 = [int(round(q)) for q in tr['box']]
                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX, max(1, box_th // 2))
            bar = frame[:bar_h].copy(); frame[:bar_h] = (bar * 0.25).astype(bar.dtype)
            n_now = len(tracks) + len(held)
            put_text(frame, f'Potholes in view: {n_now}', (14, int(bar_h * 0.72)), fs * 0.95, BOX if n_now else WHITE, th)
            parts = []
            for k, label in ((0, 'LEFT'), (1, 'RIGHT')):
                txt = f'{label}: {best[k] * 100:.0f}%' if best[k] else f'{label}: not seen'
                parts.append((txt, k, cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, th)[0][0]))
            x = W - 14
            for txt, k, tw in reversed(parts):
                x -= tw; put_text(frame, txt, (x, int(bar_h * 0.70)), fs * 0.75, LCOL[k], th); x -= 26
            writer.write(frame)
            frames += 1
            if frames % 25 == 0:
                print(f'Processed {frames} frames', flush=True)
            if a.preview and frames % 5 == 0:
                try:
                    pv = frame if W <= 640 else cv2.resize(frame, (640, int(H * 640 / W)))
                    tmp = a.preview + '.tmp.jpg'
                    cv2.imwrite(tmp, pv, [cv2.IMWRITE_JPEG_QUALITY, 80]); os.replace(tmp, a.preview)
                except Exception:
                    pass
    finally:
        cap.release(); writer.release(); fb.close(); fl.close()
    with open(a.tracks_csv, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['track_id', 'first_time_s', 'last_time_s', 'frames_drawn', 'best_confidence', 'position_when_first_seen'])
        for tid, r in sorted(seen.items()):
            wr.writerow([tid, f'{r["first"]:.2f}', f'{r["last"]:.2f}', r['n'], f'{r["best"]:.3f}', r['pos']])
    print(f'Done: {frames} frames, {len(seen)} potholes confirmed | left line seen in {100 * lseen[0] / max(1, frames):.0f}%, '
          f'right line in {100 * lseen[1] / max(1, frames):.0f}% of frames', flush=True)


if __name__ == '__main__':
    main()
