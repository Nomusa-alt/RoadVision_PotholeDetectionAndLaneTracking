"""RAW lane model output. No tracker, no corridor, no road-bottom, no camera numbers, no warnings.

For every frame the lane model is run once and exactly what it predicts is drawn: the LEFT and RIGHT ego-lane boundary masks
(blue = left boundary, orange = right boundary) with the model's confidence. Use it to show what the model itself sees on any video;
the tracked lane / departure / lane-change modes build on top of this output.

    python lane_raw.py clip.mp4 --model lane_model_ft1.pt --out lane_raw.mp4 --csv lane_raw_frames.csv
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

COL = {0: (255, 140, 0), 1: (0, 140, 255)}          # BGR: left boundary = blue, right boundary = orange
NAME = {0: 'left boundary', 1: 'right boundary'}
BLACK, WHITE = (0, 0, 0), (255, 255, 255)


REF_ROWS = (0.62, 0.70, 0.78, 0.86)     # fixed image rows (fraction of height) where the boundary positions are logged


def x_at_row(poly, y):
    """Mean x where the boundary mask crosses image row y (None if the mask does not reach that row)."""
    xs = []
    p = poly.astype(float); q = np.roll(p, -1, axis=0)
    for (x1, y1), (x2, y2) in zip(p, q):
        if (y1 - y) * (y2 - y) <= 0 and y1 != y2:
            xs.append(x1 + (x2 - x1) * (y - y1) / (y2 - y1))
    return float(np.mean(xs)) if xs else None


def put_text(img, text, org, scale, color, thick):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='lane_raw.mp4'); ap.add_argument('--csv', default='lane_raw_frames.csv')
    ap.add_argument('--conf', type=float, default=0.20, help='model confidence threshold (the lane tracker uses 0.20)')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--every', type=int, default=1, help='run the model on every Nth frame, repeat the drawing in between')
    ap.add_argument('--preview', help='write the current frame to this .jpg every 5 frames (live preview in the app)')
    a = ap.parse_args()

    from ultralytics import YOLO
    import torch
    model = YOLO(a.model)
    device = 0 if torch.cuda.is_available() else 'cpu'
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit('Could not open video: ' + a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for dest in (a.out, a.csv):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    if not writer.isOpened():
        raise SystemExit('Could not open the output video file: ' + a.out)

    short = min(W, H)
    fs = max(0.8, short / 800.0); th = max(2, int(round(fs * 1.6))); bar_h = int(round(44 * fs)) + 14
    n = 0; last = []; seen = {0: 0, 1: 0}
    with open(a.csv, 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['frame', 'time_s', 'left_boundary_conf', 'right_boundary_conf'] + [f'{s}_x_at_{int(r * 100)}pct' for r in REF_ROWS for s in ('left', 'right')])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % max(1, a.every) == 0:
                r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=device, verbose=False)[0]
                last = []
                if r.masks is not None and r.boxes is not None:
                    for poly, cls, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                        if len(poly) >= 3:
                            last.append((poly.astype(np.int32), int(cls), float(cf)))
            best = {0: 0.0, 1: 0.0}; bx = {0: {}, 1: {}}
            ov = frame.copy()
            for poly, cls, cf in last:
                cv2.fillPoly(ov, [poly], COL.get(cls, (0, 255, 0)))
                if cf >= best.get(cls, 0.0):
                    bx[cls] = {r: x_at_row(poly, r * H) for r in REF_ROWS}
                best[cls] = max(best.get(cls, 0.0), cf)
            frame = cv2.addWeighted(ov, 0.5, frame, 0.5, 0)
            for poly, cls, cf in last:
                cv2.polylines(frame, [poly], True, COL.get(cls, (0, 255, 0)), max(1, short // 400), cv2.LINE_AA)
                x, y = poly[:, 0].mean(), poly[:, 1].min()
                put_text(frame, f'{NAME.get(cls, cls)} {cf * 100:.0f}%', (int(max(4, min(x - 60, W - 260))), int(max(bar_h + 20, y - 8))), fs * 0.6, WHITE, 2)
            for k in (0, 1):
                seen[k] += best[k] > 0
            wr.writerow([n, f'{n / fps:.3f}', f'{best[0]:.2f}' if best[0] else '', f'{best[1]:.2f}' if best[1] else '',
                         *[(f'{bx[k][r] / W:.4f}' if bx[k].get(r) is not None else '') for r in REF_ROWS for k in (0, 1)]])
            bar = frame[:bar_h].copy(); frame[:bar_h] = (bar * 0.25).astype(bar.dtype)
            put_text(frame, 'Lane model, raw output', (12, int(bar_h * 0.72)), fs * 0.85, WHITE, th)
            parts = []
            for k, label in ((0, 'LEFT'), (1, 'RIGHT')):
                txt = f'{label}: {best[k] * 100:.0f}%' if best[k] else f'{label}: not seen'
                parts.append((txt, k, cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, th)[0][0]))
            x = W - 14
            for txt, k, tw in reversed(parts):
                x -= tw
                put_text(frame, txt, (x, int(bar_h * 0.70)), fs * 0.75, COL[k], th)
                x -= 26
            writer.write(frame)
            n += 1
            if n % 25 == 0:
                print(f'Processed {n} frames', flush=True)
            if a.preview and n % 5 == 0:
                try:
                    pv = frame if W <= 640 else cv2.resize(frame, (640, int(H * 640 / W)))
                    tmp = a.preview + '.tmp.jpg'
                    cv2.imwrite(tmp, pv, [cv2.IMWRITE_JPEG_QUALITY, 80]); os.replace(tmp, a.preview)
                except Exception:
                    pass
    cap.release(); writer.release()
    print(f'Done: {n} frames | left boundary seen in {seen[0]} ({100 * seen[0] / max(1, n):.0f}%), '
          f'right boundary seen in {seen[1]} ({100 * seen[1] / max(1, n):.0f}%)', flush=True)


if __name__ == '__main__':
    main()
