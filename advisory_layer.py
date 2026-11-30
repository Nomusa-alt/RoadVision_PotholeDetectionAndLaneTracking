#!/usr/bin/env python3
"""
advisory_layer.py  -  OPTIONAL driver-advisory layer. Does NOT touch detection.

It reads the frame log written by speed_warning_final.py (frames CSV) and the result video, then:
  1. POTHOLE alert  - repeats the pipeline's own WARN/BRAKE alerts (alert_new == 1) as banner + chime + voice.
  2. ROUGH-ROAD advisory - if several DIFFERENT potholes are confirmed within a short window while the car is
     moving at a meaningful speed, say "rough road ahead, reduce speed".  This is the useful message at highway
     speed, where no single pothole can be warned about in time (detection range ~3-15 m, see report).

Honest scope: the rough-road advisory is about the STRETCH of road (potholes cluster), not a guarantee about
the next pothole. It is a prototype and has not been validated as a safety function.

Usage:
  python advisory_layer.py --frames p8_frames.csv --video p8_play.mp4 --out p8_advisory.mp4
  python advisory_layer.py --frames p8_frames.csv --no-video          # events + statistics only (fast)

Voice needs espeak-ng (Colab: apt-get install -y espeak-ng). Without it you get a chime only.
"""
import argparse, csv, os, shutil, subprocess, sys, tempfile, wave
import numpy as np

SR = 22050


LAST_EVIDENCE = {}      # ROUGH_ROAD time -> the potholes (track ids, times) and the speed that made it fire


def load_frames(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            try:
                t = float(r['time_s'])
            except (ValueError, KeyError):
                continue
            def num(k):
                try:
                    v = float(r.get(k, ''))
                    return v if v == v else None
                except ValueError:
                    return None
            rows.append(dict(t=t, track=int(float(r['track_id'])), speed=num('speed_kmh'),
                             alert_new=int(float(r.get('alert_new') or 0)), status=r.get('status', '')))
    rows.sort(key=lambda x: x['t'])
    return rows


def build_events(rows, a):
    """Causal: a track counts as a real pothole only once it has been seen in min_frames different frames."""
    global LAST_EVIDENCE
    LAST_EVIDENCE = {}
    seen, qualify_times, qualify_ids = {}, [], {}
    speed_pts = [(r['t'], r['speed']) for r in rows if r['speed'] is not None]
    alerts = []
    for r in rows:
        if r.get('status') == 'OFF_PATH':        # a pothole outside the ego lane never counts towards a rough road (same rule as for a single pothole)
            continue
        k = r['track']
        seen.setdefault(k, 0)
        seen[k] += 1
        if seen[k] == a.min_frames:
            qualify_times.append(r['t']); qualify_ids[r['t']] = k
        if r['alert_new']:
            alerts.append((r['t'], r['status']))

    def speed_at(t):
        v = None
        for tt, s in speed_pts:
            if tt <= t:
                v = s
            else:
                break
        return v

    gap = float(getattr(a, 'min_gap', 0.0) or 0.0)       # boxes of one patch often get several track ids: qualifying times closer than this count once
    if gap > 0:
        kept = []
        for q in qualify_times:
            if not kept or q - kept[-1] >= gap:
                kept.append(q)
        qualify_times = kept
    events = []   # (time, kind, text, voice)
    for t, status in alerts:
        events.append((t, 'POTHOLE', 'POTHOLE AHEAD - SLOW DOWN', 'Pothole ahead. Slow down.'))
    last_zone = -1e9
    hyst = float(getattr(a, 'hyst', 0.0) or 0.0)      # rough road switches on at min_speed and off only below min_speed - hyst, so a jittering speed does not flip it
    rough_on = False
    t_end = rows[-1]['t'] if rows else 0
    step = 0.1
    t = 0.0
    while t <= t_end + 1e-9:
        recent = sum(1 for q in qualify_times if t - a.window <= q <= t)
        sp = speed_at(t)
        if sp is None:
            rough_on = False
        elif rough_on:
            rough_on = sp >= a.min_speed - hyst
        else:
            rough_on = sp >= a.min_speed
        if recent >= a.min_potholes and rough_on and t - last_zone >= a.repeat:
            events.append((t, 'ROUGH_ROAD', 'ROUGH ROAD AHEAD - REDUCE SPEED', 'Rough road ahead. Reduce speed.'))
            last_zone = t
            ev = [(q, qualify_ids.get(q)) for q in qualify_times if t - a.window <= q <= t]     # the potholes that made this warning
            LAST_EVIDENCE[round(t, 3)] = dict(n=len(ev), first=ev[0][0], last=ev[-1][0], ids=[i for _, i in ev], speed=sp)
        t += step
    events.sort()
    return events, len(qualify_times)


def chime():
    def tone(f, d):
        n = int(SR * d)
        x = np.arange(n) / SR
        env = np.minimum(1, np.minimum(x / 0.01, (d - x) / 0.03))
        return 0.5 * np.sin(2 * np.pi * f * x) * env
    return (0.7 * tone(880, 0.18)).astype(np.float32)        # ONE short, soft beep (was three tones + speech)


def ping():
    """Lane-departure sound: ONE short high beep. No words."""
    n = int(SR * 0.15)
    x = np.arange(n) / SR
    env = np.minimum(1, np.minimum(x / 0.005, (0.15 - x) / 0.02))
    return (0.5 * np.sin(2 * np.pi * 1200 * x) * env).astype(np.float32)


def voice(text, tmpdir):
    exe = shutil.which('espeak-ng') or shutil.which('espeak')
    out = os.path.join(tmpdir, 'v_%d.wav' % abs(hash(text)))
    if not exe and sys.platform.startswith('win'):
        # Windows has a built-in voice (SAPI): no install needed. Untested outside Windows.
        try:
            clean = ''.join(ch for ch in text if ch.isalnum() or ch in ' .,-')
            ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.SetOutputToWaveFile('{out}'); $s.Speak('{clean}'); $s.Dispose()")
            subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True, capture_output=True, timeout=30,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            exe = 'sapi'
        except Exception:
            return None
    if not exe:
        return None
    try:
        if exe != 'sapi':
            subprocess.run([exe, '-s', '150', '-w', out, text], check=True, capture_output=True)
        with wave.open(out) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
            if w.getnchannels() > 1:
                x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        if sr != SR:
            x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x).astype(np.float32)
        return 0.9 * x
    except Exception:
        return None


def make_audio(events, duration, path, tmpdir):
    track = np.zeros(int(SR * (duration + 4)), dtype=np.float32)
    c = chime()
    cache = {}
    for t, kind, text, vtext in events:
        clip = ping() if kind == 'LDW' else c
        if vtext:
            if vtext not in cache:
                cache[vtext] = voice(vtext, tmpdir)
            v = cache[vtext]
            if v is not None:
                clip = np.concatenate([c, np.zeros(int(SR * 0.1), np.float32), v])
        i = int(t * SR)
        track[i:i + len(clip)] += clip[:max(0, len(track) - i)]
    track = np.clip(track, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((track * 32767).astype(np.int16).tobytes())
    return any(v is not None for v in cache.values())


def render(video, events, out, hold, tmpdir, banner_top_px=None):
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit('cannot open video ' + video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tmp_video = os.path.join(tmpdir, 'banner.mp4')
    vw = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    scale = max(W / 1280.0, min(W, H) / 700.0)      # banner text follows the picture size
    i, active_frames = 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / fps
        cur = None
        for et, kind, text, _ in events:
            if et <= t < et + hold:
                cur = (kind, text)
        if cur:
            active_frames += 1
            color = (0, 0, 220) if cur[0] == 'POTHOLE' else (0, 140, 255)
            bar_h = int(70 * max(scale, 0.6))
            y0 = int(H * 0.12) if banner_top_px is None else int(banner_top_px)
            ov = fr.copy()
            cv2.rectangle(ov, (0, y0), (W, y0 + bar_h), color, -1)
            fr = cv2.addWeighted(ov, 0.8, fr, 0.2, 0)
            fs = 1.1 * max(scale, 0.6)
            (tw, th), _ = cv2.getTextSize(cur[1], cv2.FONT_HERSHEY_SIMPLEX, fs, 3)
            cv2.putText(fr, cur[1], ((W - tw) // 2, y0 + (bar_h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        vw.write(fr)
        i += 1
    vw.release(); cap.release()
    return tmp_video, fps, i, active_frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', required=True)
    p.add_argument('--video')
    p.add_argument('--out', default='advisory.mp4')
    p.add_argument('--events-out', default='advisory_events.csv')
    p.add_argument('--no-video', action='store_true')
    p.add_argument('--min-frames', type=int, default=3, help='frames a track must be seen to count as a real pothole')
    p.add_argument('--min-potholes', type=int, default=3, help='different potholes inside the window to call it rough road')
    p.add_argument('--window', type=float, default=10.0, help='seconds')
    p.add_argument('--min-speed', type=float, default=60.0, help='km/h; do not tell a slow driver to slow down')
    p.add_argument('--repeat', type=float, default=15.0, help='seconds between repeated rough-road messages')
    p.add_argument('--hold', type=float, default=4.0, help='seconds the banner stays on screen')
    a = p.parse_args()

    rows = load_frames(a.frames)
    events, n_real = build_events(rows, a) if rows else ([], 0)   # no confirmed potholes at all -> no advisories
    with open(a.events_out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['time_s', 'kind', 'message'])
        for t, kind, text, _ in events:
            w.writerow([f'{t:.2f}', kind, text])
    n_zone = sum(1 for e in events if e[1] == 'ROUGH_ROAD')
    n_pot = sum(1 for e in events if e[1] == 'POTHOLE')
    print(f'tracks seen >= {a.min_frames} frames (counted as potholes): {n_real}')
    print(f'pothole alerts (from pipeline): {n_pot} | rough-road advisories: {n_zone} | log: {a.events_out}')
    if a.no_video or not a.video:
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_video, fps, nframes, active = render(a.video, events, a.out + '.tmp.mp4', a.hold, tmp)
        wav = os.path.join(tmp, 'audio.wav')
        has_voice = make_audio(events, nframes / fps, wav, tmp)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp_video, '-i', wav,
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '21',
                        '-c:a', 'aac', '-shortest', a.out], check=True)
    print(f'banner on screen {100 * active / max(nframes, 1):.0f}% of the clip | voice: {"yes" if has_voice else "no (install espeak-ng) - chime only"}')
    print('saved', a.out)


if __name__ == '__main__':
    main()
