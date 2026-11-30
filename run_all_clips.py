#!/usr/bin/env python3
"""
run_all_clips.py - run the WHOLE chain on every clip listed in clips.json and print one results table.

Per clip: convert to H.264 -> speed (OCR 'auto', an existing CSV, or none) -> warning pipeline -> playable video
          -> advisory layer (banner + chime + voice) -> summary row.
Outputs go to <workdir>/results/ :  <name>_frames.csv, <name>_events.csv, <name>_advisory.mp4 (the demo video), ...
and results_summary.csv / results_summary.md.

  python run_all_clips.py --config clips.json --workdir /content/drive/MyDrive/PotholeDetectionFinal/speed_ocr \
        --model /content/drive/MyDrive/PotholeDetectionFinal/runs/pothole_yolo26n_v4_960_e80/weights/best.pt
  options: --only name1,name2   --force (redo finished steps)   --no-advisory   --lane-module hook.py

clips.json entry:
  {"name": "pothole7", "video": "pothole7.mp4", "speed": "auto" | "file.csv" | null, "speed_const": null,
   "camera": [height_m, pitch_deg, hfov_deg, hood_fraction], "enabled": true, "note": "..."}
  speed "auto" runs the OCR reader (uses <name>_speed_fixed.csv if you made one); null + speed_const N = ASSUMED speed N km/h;
  A clip must have one of the two (the pipeline needs a speed). For a video with no speed use speed_const and treat the
  detection counts as the result; ignore its in-time column (it is based on an assumed speed) and use in_time_only_below_kmh.
"""
import argparse, json, os, subprocess, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
T, MU, G = 1.9, 0.7, 9.81


def run(cmd):
    print('   $', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def vmax_kmh(d):
    a = MU * G
    return (-a * T + np.sqrt((a * T) ** 2 + 2 * a * np.asarray(d, float))) * 3.6


def process(c, a, out):
    name = c['name']
    src = c['video'] if os.path.isabs(c['video']) else os.path.join(a.workdir, c['video'])
    if not os.path.exists(src):
        return None, f'video not found: {src}'
    h264 = os.path.join(a.workdir, f'{name}_h264.mp4')
    if src.endswith('_h264.mp4'):
        h264 = src                      # already converted
    elif a.force or not os.path.exists(h264):
        run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-an', h264])
    # ---- speed
    speed_arg, speed_note = [], 'none (detection only)'
    spec = c.get('speed')
    if spec == 'auto':
        fixed = os.path.join(a.workdir, f'{name}_speed_fixed.csv')
        auto = os.path.join(a.workdir, f'{name}_speed.csv')
        if os.path.exists(fixed):
            use, speed_note = fixed, 'stamp (hand-corrected rows)'
        else:
            if a.force or not os.path.exists(auto):
                run([sys.executable, os.path.join(HERE, 'auto_speed_v4.py'), h264, '--out', auto,
                     '--debug', os.path.join(out, f'{name}_speed_roi.jpg')])
            use, speed_note = auto, 'stamp (OCR)'
        speed_arg = ['--speed', use]
    elif spec:
        use = spec if os.path.isabs(spec) else os.path.join(a.workdir, spec)
        if not os.path.exists(use):
            return None, f'speed file not found: {use}'
        speed_arg, speed_note = ['--speed', use], 'stamp (given CSV)'
    elif c.get('speed_const'):
        speed_arg, speed_note = ['--speed-const', c['speed_const']], f'ASSUMED {c["speed_const"]} km/h'
    else:
        return None, 'no speed given: set "speed" (auto or a CSV) or "speed_const" (an ASSUMED speed, label it so) in clips.json'
    # ---- pipeline
    h, pitch, hfov, hood = c['camera']
    res = os.path.join(out, f'{name}_result.mp4')
    frames, events = os.path.join(out, f'{name}_frames.csv'), os.path.join(out, f'{name}_events.csv')
    cmd = [sys.executable, os.path.join(HERE, 'speed_warning_final.py'), h264, '--model', a.model] + speed_arg + [
        '--votes', 3, '--window', 5, '--conf', 0.30, '--imgsz', 960, '--cam-height', h, f'--pitch={pitch}',
        '--hfov', hfov, '--hood', hood, '--out', res, '--log', frames, '--events', events]
    if a.lane_module:
        cmd += ['--lane-module', a.lane_module]
    run(cmd)
    play = os.path.join(out, f'{name}_play.mp4')
    run(['ffmpeg', '-y', '-loglevel', 'error', '-i', res, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', play])
    # ---- advisory (demo video with sound)
    adv_events = os.path.join(out, f'{name}_advisory_events.csv')
    demo = play
    if not a.no_advisory:
        demo = os.path.join(out, f'{name}_advisory.mp4')
        run([sys.executable, os.path.join(HERE, 'advisory_layer.py'), '--frames', frames, '--video', play,
             '--out', demo, '--events-out', adv_events])
    # ---- summary row
    e = pd.read_csv(events)
    f = pd.read_csv(frames) if os.path.getsize(frames) > 0 else pd.DataFrame()
    row = dict(clip=name, speed_source=speed_note, tracks=len(e))
    if len(f) and f.speed_kmh.notna().any():
        row['speed_kmh'] = f'{f.speed_kmh.min():.0f}-{f.speed_kmh.max():.0f}'
        ssd = f.groupby('track_id').stopping_distance_m.first()
        e['ssd'] = e.track_id.map(ssd)
        ok = e.ssd.notna()
        row['in_time'] = f'{int((e.first_distance_m[ok] >= e.ssd[ok]).sum())} of {int(ok.sum())}'
    else:
        row['speed_kmh'] = 'unknown'; row['in_time'] = 'n/a'
    if len(e):
        row['median_first_seen_m'] = round(float(e.first_distance_m.median()), 1)
        row['in_time_only_below_kmh'] = round(float(np.median(vmax_kmh(e.first_distance_m))), 1)
    else:
        row['median_first_seen_m'] = row['in_time_only_below_kmh'] = ''
    if os.path.exists(adv_events) and not a.no_advisory:
        ae = pd.read_csv(adv_events)
        row['pothole_alerts'] = int((ae.kind == 'POTHOLE').sum()); row['rough_road_advisories'] = int((ae.kind == 'ROUGH_ROAD').sum())
    row['demo_video'] = os.path.basename(demo)
    return row, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=os.path.join(HERE, 'clips.json'))
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--only')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-advisory', action='store_true')
    ap.add_argument('--lane-module')
    a = ap.parse_args()
    clips = json.load(open(a.config))
    only = set(a.only.split(',')) if a.only else None
    out = os.path.join(a.workdir, 'results'); os.makedirs(out, exist_ok=True)
    rows, skipped = [], []
    for c in clips:
        if only and c['name'] not in only:
            continue
        if not c.get('enabled', True) and not only:
            skipped.append((c['name'], 'disabled in clips.json (fill in its details first)')); continue
        print(f'\n===== {c["name"]} =====', flush=True)
        try:
            row, why = process(c, a, out)
        except subprocess.CalledProcessError as ex:
            row, why = None, f'a step failed: {ex}'
        if row: rows.append(row)
        else: skipped.append((c['name'], why)); print('   SKIPPED:', why)
    if rows:
        df = pd.DataFrame(rows)
        summ = os.path.join(out, 'results_summary.csv')
        if os.path.exists(summ):                       # keep rows from earlier batches; replace clips re-run now
            try:
                old = pd.read_csv(summ)
                old = old[~old['clip'].isin(df['clip'])]
                df = pd.concat([old, df], ignore_index=True)
            except Exception as ex:
                print('   (could not merge with the earlier summary:', ex, ')')
        order = {c['name']: i for i, c in enumerate(clips)}
        df = df.sort_values('clip', key=lambda col: col.map(lambda n: order.get(n, 999))).reset_index(drop=True)
        df.to_csv(summ, index=False)
        md = df.to_markdown(index=False) if hasattr(df, 'to_markdown') and _has_tabulate() else df.to_string(index=False)
        open(os.path.join(out, 'results_summary.md'), 'w').write(md + '\n')
        print('\n' + md)
    for n, why in skipped:
        print(f'skipped {n}: {why}')
    print('\nDemo videos (with banner + sound) are in', out)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == '__main__':
    main()
