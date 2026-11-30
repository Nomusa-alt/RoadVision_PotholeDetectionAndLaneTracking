"""Build font_bank_phone_kmh.npz: digit templates for the coloured phone speedometer stamp, from frames whose value was read by eye.

    python build_font_bank.py OUT.npz VIDEO X0 Y0 X1 Y1 LABELS.csv [VIDEO X0 Y0 X1 Y1 LABELS.csv ...]  (box = the stamp box, as printed by auto_speed_v4.py)

LABELS.csv has the columns time_s,value (the number the stamp shows at that second). Frames whose number of glyphs differs from the number of
digits in the label are skipped. Up to 6 templates are kept per digit, spread over the frames. The file is only used to read digits that Tesseract
cannot decide (see speed_ocr_colour.read_series); it does not override a clear Tesseract reading.
"""
import csv
import sys
import cv2
import numpy as np
import speed_ocr_colour as C


def collect(video, box, labels):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    x0, y0, x1, y1 = box
    out = {}
    for t, val in labels:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        gl = C._glyphs(fr[y0:y1, x0:x1])
        digits = str(int(val))
        if gl is None or len(gl) != len(digits):
            continue
        for (g, _), d in zip(gl, digits):
            out.setdefault(d, []).append(C._feature(g))
    cap.release()
    return out


def main(argv):
    out_path, rest = argv[1], argv[2:]
    bank = {}
    for i in range(0, len(rest), 6):
        video, x0, y0, x1, y1, lab = rest[i], *map(int, rest[i + 1:i + 5]), rest[i + 5]
        labels = [(float(r['time_s']), float(r['value'])) for r in csv.DictReader(open(lab))]
        for d, fs in collect(video, (x0, y0, x1, y1), labels).items():
            bank.setdefault(d, []).extend(fs)
    arrays = {}
    for d, fs in bank.items():
        keep = [fs[int(round(i * (len(fs) - 1) / max(1, min(6, len(fs)) - 1)))] for i in range(min(6, len(fs)))] if len(fs) > 1 else fs
        for n, f in enumerate(keep):
            arrays[f'd{d}_{n}'] = f
    np.savez_compressed(out_path, **arrays)
    print('digits with templates:', sorted(bank), '| templates:', len(arrays))


if __name__ == '__main__':
    main(sys.argv)
