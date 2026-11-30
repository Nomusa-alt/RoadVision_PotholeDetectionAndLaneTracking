"""Speed-stamp check box for the result videos.

Why: the information bar that every result video draws over the top of the picture covers a speed stamp that sits there, so a reader of the
result cannot compare the number the OCR read with the number the camera printed. This module keeps a CLEAN copy of the stamp from the
original frame (taken before anything is drawn) and draws it, enlarged, in a small box in the bottom-right corner of the result, with the
speed value the application is using at that moment under it. The two can be compared on any frame.

Used by speed_warning_final.py (pothole and combined stages) when the speed comes from the stamp (--stamp-check).
The stamp position is read from <speed csv>.roi.json (written by auto_speed_v4.py); if that file is missing the stamp is searched again.
"""
import json
from pathlib import Path

import cv2
import numpy as np


def roi_path(speed_csv):
    return Path(speed_csv).with_suffix('.roi.json')


def load_roi(speed_csv, video, explicit=None):
    """(x0, y0, x1, y1) of the stamp, or None. Order: given by hand, saved next to the speed file, searched again in the video."""
    if explicit:
        return tuple(int(v) for v in explicit)
    if speed_csv:
        try:
            with open(roi_path(speed_csv)) as fh:
                return tuple(int(v) for v in json.load(fh)['box'])
        except Exception:
            pass
    try:                                                    # older speed file without the position: find the stamp again (a few seconds)
        import auto_speed_v4 as A
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        found = A.find_roi(cap, fps, count)
        cap.release()
        return tuple(int(v) for v in found[0]) if found else None
    except Exception:
        return None


class StampInset:
    def __init__(self, box, W, H):
        x0, y0, x1, y1 = box
        pad = 4
        self.x0, self.y0 = max(0, x0 - pad), max(0, y0 - pad)
        self.x1, self.y1 = min(W, x1 + pad), min(H, y1 + pad)
        self.W, self.H = W, H
        cw, ch = self.x1 - self.x0, self.y1 - self.y0
        tw = max(200, int(0.20 * W))                         # box about a fifth of the picture wide
        self.scale = min(6.0, tw / max(1, cw))
        self.pw, self.ph = int(cw * self.scale), int(ch * self.scale)
        self.fs = max(0.5, W / 1800.0)

    def grab(self, frame):
        """Clean copy of the stamp: call right after reading the frame, before anything is drawn on it."""
        return frame[self.y0:self.y1, self.x0:self.x1].copy()

    def draw(self, frame, crop, kmh):
        if crop is None or crop.size == 0:
            return
        fs, th = self.fs, 1 if self.fs < 0.8 else 2
        big = cv2.resize(crop, (self.pw, self.ph), interpolation=cv2.INTER_CUBIC)
        cap_h = int(30 * fs / 0.5 * 0.55) + 8                  # caption strips above and below the crop
        bw, bh = self.pw + 2 * 6, self.ph + 2 * cap_h
        x = self.W - bw - 12
        y = self.H - bh - 12
        if x < 0 or y < 0:
            return
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (18, 22, 26), -1)
        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), (200, 200, 200), 1)
        cv2.putText(frame, 'Speed stamp in the original video', (x + 6, y + cap_h - 8), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.62, (255, 255, 255), th, cv2.LINE_AA)
        frame[y + cap_h:y + cap_h + self.ph, x + 6:x + 6 + self.pw] = big
        txt = 'Value used (read once per second): ' + ('no reading' if kmh is None else f'{kmh:.0f} km/h')
        col = (80, 200, 255) if kmh is None else (120, 255, 120)
        cv2.putText(frame, txt, (x + 6, y + cap_h + self.ph + cap_h - 8), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.62, col, th, cv2.LINE_AA)
