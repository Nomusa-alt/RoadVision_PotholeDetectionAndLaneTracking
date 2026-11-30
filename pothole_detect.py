"""Pothole DETECTION only. No camera numbers, no speed, no distances, no warnings.

For every frame: run the pothole model, keep a pothole only after it has been seen in `--votes` of the last
`--window` frames (so single-frame flickers are not drawn), draw a box with the model's confidence, and write
  - the video (boxes + a large "Potholes in view" counter),
  - a per-frame CSV (one row per drawn box, with where it is in the picture),
  - a per-pothole CSV (first and last time seen, best confidence).

    python pothole_detect.py clip.mp4 --model best.pt --out result.mp4 --csv boxes.csv --tracks-csv potholes.csv
"""
import argparse
import csv
import os
from pathlib import Path

import cv2

from speed_warning_legacy import load_detector, iou
from speed_warning_final import TrackManager

BOX = (0, 200, 255)       # amber (BGR): one colour for every pothole, because nothing here judges danger
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def put_text(img, text, org, scale, color, thick):
    """Text with a dark outline so it can be read on any road surface."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def position_word(cx_frac):
    return 'LEFT' if cx_frac < 0.40 else ('RIGHT' if cx_frac > 0.60 else 'CENTRE')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video')
    p.add_argument('--model', required=True)
    p.add_argument('--out', default='result_detect.mp4')
    p.add_argument('--csv', default='detect_boxes.csv')
    p.add_argument('--tracks-csv', default='detect_potholes.csv')
    p.add_argument('--conf', type=float, default=0.30, help='model confidence threshold (higher = fewer, surer boxes)')
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--votes', type=int, default=2, help='a pothole must be seen in this many of the last --window frames')
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--max-misses', type=int, default=8)
    p.add_argument('--iou', type=float, default=0.08)
    p.add_argument('--hold', type=int, default=4,
                   help='keep drawing a confirmed pothole for this many frames after the model misses it (thin box, no %%); 0 = off')
    p.add_argument('--preview', help='write the current frame to this .jpg every 5 frames (live preview in the app)')
    a = p.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit('Could not open video: ' + a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for dest in (a.out, a.csv, a.tracks_csv):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    if not writer.isOpened():
        raise SystemExit('Could not open the output video file: ' + a.out)

    detector = load_detector(a.model, a.conf, a.imgsz, fps=fps)
    tracker = TrackManager(a.votes, a.window, a.max_misses, a.iou)

    short = min(W, H)
    fs = max(0.9, short / 700.0)                      # text size follows the picture size (1080 px wide -> about 1.5)
    th = max(2, int(round(fs * 1.6)))
    box_th = max(3, int(round(short / 260.0)))
    bar_h = int(round(46 * fs)) + 14

    seen = {}                                          # track id -> first/last time, frames, best conf, position
    frames = 0
    with open(a.csv, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['frame', 'time_s', 'track_id', 'confidence', 'x1', 'y1', 'x2', 'y2', 'width_pct_of_frame', 'position'])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frames / fps
            tracks = tracker.update(detector(frame))
            held = [tr for tr in tracker.tracks if 0 < tr['misses'] <= a.hold and tr['observed'] >= a.votes
                    and not any(iou(tr['box'], cur['box']) > 0.2 for cur in tracks)]     # no thin duplicate beside a live box
            for tr in tracks:
                x1, y1, x2, y2 = [int(round(q)) for q in tr['box']]
                conf = tr['conf']
                pos = position_word(((x1 + x2) / 2.0) / W)
                wr.writerow([frames, f'{t:.3f}', tr['id'], f'{conf:.3f}', x1, y1, x2, y2, f'{100.0 * (x2 - x1) / W:.1f}', pos])
                rec = seen.setdefault(tr['id'], dict(first=t, last=t, n=0, best=0.0, pos=pos))
                rec['last'] = t; rec['n'] += 1; rec['best'] = max(rec['best'], conf)
                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX, box_th)
                label = f'Pothole {conf * 100:.0f}%'
                (tw, thh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, th)
                ty = y1 - 8 if y1 - 8 - thh > bar_h else y2 + thh + 10      # keep the label out of the top bar
                put_text(frame, label, (max(2, min(x1, W - tw - 4)), ty), fs * 0.8, BOX, th)
            for tr in held:                            # briefly missed by the model: thin box, no confidence, not logged
                x1, y1, x2, y2 = [int(round(q)) for q in tr['box']]
                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX, max(1, box_th // 2))
            # top bar: one large line, nothing else
            bar = frame[:bar_h].copy()
            frame[:bar_h] = (bar * 0.25).astype(bar.dtype)
            n_now = len(tracks) + len(held)
            put_text(frame, f'Potholes in view: {n_now}', (14, int(bar_h * 0.72)), fs * 0.95, BOX if n_now else WHITE, th)
            tot = f'seen so far: {len(seen)}'
            (tw2, _), _ = cv2.getTextSize(tot, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, th)
            put_text(frame, tot, (W - tw2 - 14, int(bar_h * 0.70)), fs * 0.75, WHITE, th)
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
    cap.release(); writer.release()

    with open(a.tracks_csv, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['track_id', 'first_time_s', 'last_time_s', 'frames_drawn', 'best_confidence', 'position_when_first_seen'])
        for tid, r in sorted(seen.items()):
            wr.writerow([tid, f'{r["first"]:.2f}', f'{r["last"]:.2f}', r['n'], f'{r["best"]:.3f}', r['pos']])
    print(f'Done: {frames} frames, {len(seen)} potholes confirmed (a track ID is not a ground-truth pothole count).', flush=True)


if __name__ == '__main__':
    main()
