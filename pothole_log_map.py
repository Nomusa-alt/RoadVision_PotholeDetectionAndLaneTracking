#!/usr/bin/env python3
"""RoadVision log -> pothole register + route map.
Post-processing only: reads the CSV logs RoadVision already writes. It does NOT change the app.

What it does
  1. Works out how far the car travelled (speed x time) so every pothole gets a position ALONG THE ROUTE (metres from the start).
  2. Drops tracks seen in fewer than --min-frames frames (the same rule the app uses: unconfirmed = not a pothole).
  3. Merges sightings that are within --merge-m metres along the route (the same pothole re-detected under a new track ID).
  4. Writes pothole_register.csv and route_map.png.
  4b. NEW: counts potholes per stretch (default every 100 m), finds the roughest 100 m, and writes stretch_summary.csv.
  4c. NEW: writes drive_summary.pdf, a one-page summary of the whole drive.
  5. OPTIONAL: with --gps gps.csv (columns time_s,lat,lon, time = video time) it also gives each pothole a latitude/longitude
     and writes potholes.geojson and map.html. Without GPS, positions are route metres only.

Usage
  python pothole_log_map.py --selftest                      (checks the script against a made-up drive with known answers)
  python pothole_log_map.py --events X_events.csv --frames X_frames.csv --out out_folder
  python pothole_log_map.py --folder logs_folder --out out_folder        (MANY videos at once, plus one all_videos_summary.csv)
  python pothole_log_map.py --events X_events.csv --frames X_frames.csv --gps gps.csv --out out_folder

Limits (be honest about them)
  * Route distance comes from the speed read off the video, so it inherits the speed error.
  * Pothole distance has the same error as the app (about 1 m at 3-10 m, worse further out). Merging uses --merge-m for that reason.
  * Phone GPS is typically only good to several metres, so two nearby potholes may share a position.
  * Nothing here is validated against surveyed pothole positions.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

STATUS_ORDER = ['BRAKE', 'WARN', 'AHEAD', 'PASSIVE', 'STOPPED', 'UNKNOWN']
COLOURS = {'BRAKE': '#d23f3f', 'WARN': '#e29a0b', 'AHEAD': '#2e9e5b', 'PASSIVE': '#5b6678', 'STOPPED': '#5b6678', 'UNKNOWN': '#9aa3b2'}


def route_curve(frames):
    """cumulative distance travelled (m) as a function of video time, from the logged speed"""
    frames = frames.dropna(subset=['time_s', 'speed_kmh'])   # rows with no speed reading (UNKNOWN) cannot be used
    g = frames.groupby('time_s', as_index=False)['speed_kmh'].mean().sort_values('time_s')
    t = g['time_s'].to_numpy(float)
    v = g['speed_kmh'].to_numpy(float) / 3.6
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    return t, v, s


def worst(statuses):
    for s in STATUS_ORDER:
        if s in set(statuses):
            return s
    return 'UNKNOWN'


def build_register(events, frames, min_frames, merge_m):
    t, v, s = route_curve(frames)
    ev = events.copy()
    if 'max_status' not in ev.columns:      # older app versions did not save it: take the worst status from the frames log
        if 'status' in frames.columns:
            w = frames.groupby('track_id')['status'].agg(lambda x: worst(list(x)))
            ev['max_status'] = ev['track_id'].map(w).fillna('UNKNOWN')
        else:
            ev['max_status'] = 'UNKNOWN'
    ev['car_route_m'] = np.interp(ev['first_time_s'], t, s)
    ev['route_m'] = ev['car_route_m'] + ev['first_distance_m']
    kept = ev[ev['observed_frames'] >= min_frames].sort_values('route_m').reset_index(drop=True)
    groups, cur = [], []
    for _, r in kept.iterrows():
        if cur and r['route_m'] - cur[-1]['route_m'] > merge_m:
            groups.append(cur); cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    rows = []
    for i, g in enumerate(groups, 1):
        gd = pd.DataFrame(g)
        rows.append(dict(pothole_id=i, route_m=round(gd['route_m'].mean(), 1), first_seen_s=round(gd['first_time_s'].min(), 3),
                         n_tracks_merged=len(gd), frames_seen=int(gd['observed_frames'].sum()),
                         worst_status=worst(gd['max_status']), speed_kmh_at_first_seen=round(gd['first_speed_kmh'].iloc[0], 1),
                         track_ids=' '.join(str(int(x)) for x in gd['track_id'])))
    reg = pd.DataFrame(rows)
    info = dict(tracks_in_log=len(events), tracks_confirmed=len(kept), potholes_after_merge=len(reg), route_length_m=float(s[-1]),
                duration_s=float(t[-1] - t[0]), min_frames=min_frames, merge_m=merge_m)
    return reg, (t, v, s), info



def stretch_stats(reg, route_len, bin_m, window_m):
    """potholes per bin along the route, and the roughest window (most potholes inside any window_m of road)"""
    end = max(route_len, reg['route_m'].max() if len(reg) else 0.0)
    edges = np.arange(0, end + bin_m, bin_m)
    counts, _ = np.histogram(reg['route_m'], bins=edges) if len(reg) else (np.zeros(len(edges) - 1, int), None)
    bins = pd.DataFrame(dict(from_m=edges[:-1], to_m=edges[1:], potholes=counts))
    best = dict(count=0, start_m=0.0, end_m=float(window_m))
    for x in (reg['route_m'].to_numpy() if len(reg) else []):
        c = int(((reg['route_m'] >= x) & (reg['route_m'] < x + window_m)).sum())
        if c > best['count']:
            best = dict(count=c, start_m=float(x), end_m=float(x + window_m))
    per_km = len(reg) / (route_len / 1000.0) if route_len >= 200 else float('nan')   # too short a stretch gives a meaningless rate
    return bins, best, per_km

def add_gps(reg, curve, gps):
    t, v, s = curve
    gps = gps.sort_values('time_s')
    # time when the car reaches each pothole's position along the route
    t_pass = np.interp(reg['route_m'], s, t)
    reg['extrapolated'] = reg['route_m'] > s[-1]
    reg['time_car_reaches_s'] = np.round(t_pass, 2)
    reg['lat'] = np.round(np.interp(t_pass, gps['time_s'], gps['lat']), 6)
    reg['lon'] = np.round(np.interp(t_pass, gps['time_s'], gps['lon']), 6)
    return reg


def plot(reg, curve, info, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t, v, s = curve
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 4.6), gridspec_kw=dict(height_ratios=[1, 1.1]), sharex=True)
    for st in STATUS_ORDER:
        sub = reg[reg['worst_status'] == st]
        if len(sub):
            a1.scatter(sub['route_m'], np.zeros(len(sub)), s=40 + 18 * np.minimum(sub['n_tracks_merged'], 6), c=COLOURS[st],
                       edgecolor='white', linewidth=.8, label=f'{st} ({len(sub)})', zorder=3, alpha=.95)
    a1.axhline(0, color='#cfd6e2', lw=6, zorder=1, solid_capstyle='round')
    a1.set_yticks([]); a1.set_ylim(-0.6, 0.6)
    a1.set_title(title, loc='left', fontsize=12, fontweight='bold', color='#12284c')
    a1.legend(ncol=6, loc='upper center', frameon=False, fontsize=8.5, title='worst status reached', title_fontsize=8)
    for sp in ('top', 'right', 'left'):
        a1.spines[sp].set_visible(False)
    a2.plot(s, v * 3.6, color='#1d3a6b', lw=1.6)
    a2.set_ylabel('speed (km/h)'); a2.set_xlabel('distance along the drive (m)')
    a2.set_xlim(0, max(s[-1], reg['route_m'].max() if len(reg) else 1) * 1.01)
    a2.grid(alpha=.25)
    for sp in ('top', 'right'):
        a2.spines[sp].set_visible(False)
    fig.text(0.01, 0.005, f"{info['potholes_after_merge']} potholes from {info['tracks_confirmed']} confirmed tracks "
             f"({info['tracks_in_log']} in log) over {info['route_length_m']:.0f} m. Positions are estimates; bigger dot = more sightings merged.",
             fontsize=8, color='#5b6678')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)



def write_summary_pdf(reg, curve, info, bins, best, per_km, window_m, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    t, v, s = curve
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.955, 'RoadVision drive summary', fontsize=20, fontweight='bold', color='#12284c')
    fig.text(0.07, 0.932, title, fontsize=11, color='#5b6678')
    fig.text(0.07, 0.915, 'Estimates built from the CSV logs of the RoadVision app. Not a survey.', fontsize=8.5, color='#9a6400')
    kp = [(str(info['potholes_after_merge']), 'potholes found'),
          ('%.1f' % per_km if per_km == per_km else 'n/a', 'potholes per km'),
          ('%d of %d' % (info['tracks_confirmed'], info['tracks_in_log']), 'tracks confirmed'),
          ('%.0f m' % info['route_length_m'], 'distance covered'),
          ('%.0f s' % info['duration_s'], 'duration')]
    for i, (big, small) in enumerate(kp):
        x = 0.07 + i * 0.185
        fig.patches.append(plt.Rectangle((x - 0.01, 0.842), 0.17, 0.055, transform=fig.transFigure, facecolor='#12284c', edgecolor='none'))
        fig.text(x + 0.075, 0.872, big, ha='center', fontsize=15, fontweight='bold', color='white')
        fig.text(x + 0.075, 0.851, small, ha='center', fontsize=7.8, color='#b9cdef')
    fig.text(0.07, 0.795, 'Roughest %d m: %d potholes, between %.0f m and %.0f m along the drive.' % (window_m, best['count'], best['start_m'], best['end_m']),
             fontsize=10.5, color='#12284c', fontweight='bold')
    gs = fig.add_gridspec(3, 1, left=0.09, right=0.95, top=0.765, bottom=0.255, hspace=0.5, height_ratios=[0.8, 1, 1])
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2], sharex=None)
    a1.axhline(0, color='#cfd6e2', lw=6, zorder=1, solid_capstyle='round')
    for st in STATUS_ORDER:
        sub = reg[reg['worst_status'] == st]
        if len(sub):
            a1.scatter(sub['route_m'], np.zeros(len(sub)), s=30 + 14 * np.minimum(sub['n_tracks_merged'], 6), c=COLOURS[st], edgecolor='white',
                       linewidth=.7, zorder=3, label='%s (%d)' % (st, len(sub)))
    a1.axvspan(best['start_m'], best['end_m'], color='#e29a0b', alpha=.18, zorder=0, label='roughest %d m' % window_m)
    a1.set_yticks([]); a1.set_ylim(-.5, 1.0); a1.set_xlim(0, max(s[-1], reg['route_m'].max() if len(reg) else 1) * 1.01)
    a1.legend(ncol=4, loc='upper right', frameon=False, fontsize=7.5)
    a1.set_title('Potholes along the drive (worst status reached)', loc='left', fontsize=9.5, color='#12284c', pad=6)
    for sp in ('top', 'right', 'left'):
        a1.spines[sp].set_visible(False)
    a2.bar(bins['from_m'], bins['potholes'], width=(bins['to_m'] - bins['from_m']).iloc[0] * 0.9, align='edge', color='#1d3a6b')
    a2.set_title('Potholes per %d m stretch' % (bins['to_m'] - bins['from_m']).iloc[0], loc='left', fontsize=9.5, color='#12284c')
    a2.set_ylabel('potholes'); a2.set_xlim(a1.get_xlim())
    a3.plot(s, v * 3.6, color='#1d3a6b', lw=1.5)
    a3.set_title('Speed read from the video', loc='left', fontsize=9.5, color='#12284c')
    a3.set_ylabel('km/h'); a3.set_xlabel('distance along the drive (m)'); a3.set_xlim(a1.get_xlim()); a3.grid(alpha=.25)
    for a in (a2, a3):
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    counts = reg['worst_status'].value_counts().to_dict() if len(reg) else {}
    fig.text(0.07, 0.185, 'By worst status reached:  ' + ',  '.join('%s %d' % (k, counts[k]) for k in STATUS_ORDER if k in counts), fontsize=9, color='#1b2433')
    notes = ['How to read this: a dot is one pothole after merging repeat sightings (bigger dot = more sightings merged).',
             'Distance along the drive = speed x time. Position = distance travelled when first seen + estimated distance ahead.',
             'Errors: speed reading, pothole distance (about 1 m at 3-10 m, worse further out) and the 27% of potholes the detector misses.',
             'Tracks seen in fewer than %d frames are ignored. Sightings within %.0f m are merged as one pothole.' % (info['min_frames'], info['merge_m']),
             'The drive length is the stretch between the first and last logged detection, not necessarily the whole video. Per-km needs 200 m or more.']
    for i, n in enumerate(notes):
        fig.text(0.07, 0.15 - i * 0.021, n, fontsize=7.8, color='#5b6678')
    fig.text(0.07, 0.03, 'Nomusa Thusi · 222025782 · RoadVision, project JT3-CE', fontsize=8, color='#5b6678')
    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)

def write_geo(reg, out):
    feats = [dict(type='Feature', geometry=dict(type='Point', coordinates=[float(r.lon), float(r.lat)]),
                  properties=dict(id=int(r.pothole_id), worst_status=r.worst_status, route_m=float(r.route_m), first_seen_s=float(r.first_seen_s),
                                  sightings=int(r.n_tracks_merged))) for r in reg.itertuples()]
    json.dump(dict(type='FeatureCollection', features=feats), open(os.path.join(out, 'potholes.geojson'), 'w'))
    html = f'''<!doctype html><meta charset="utf-8"><title>RoadVision potholes</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{{height:100%;margin:0}}</style><div id="m"></div><script>
var C={json.dumps(COLOURS)};var d={json.dumps(dict(type='FeatureCollection', features=feats))};
var m=L.map('m');L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap'}}).addTo(m);
var g=L.geoJSON(d,{{pointToLayer:function(f,p){{return L.circleMarker(p,{{radius:7,color:'#fff',weight:1.5,fillColor:C[f.properties.worst_status]||'#999',fillOpacity:.95}})}},
onEachFeature:function(f,l){{var p=f.properties;l.bindPopup('Pothole '+p.id+'<br>worst status: '+p.worst_status+'<br>sightings: '+p.sightings+'<br>seen at '+p.first_seen_s+' s')}}}}).addTo(m);
m.fitBounds(g.getBounds().pad(.2));</script>'''
    open(os.path.join(out, 'map.html'), 'w').write(html)



def selftest():
    """Builds a made-up drive with KNOWN answers, runs the whole pipeline on it, and checks every answer."""
    import tempfile
    t = np.arange(0, 31.0, 1.0)
    fr = pd.DataFrame(dict(time_s=t, speed_kmh=36.0))                 # 36 km/h = exactly 10 m/s, so 300 m in 30 s (31 readings, 30 gaps)
    ev = pd.DataFrame(dict(
        track_id=[1, 2, 3, 4, 5, 6], first_time_s=[1.0, 1.2, 2.0, 5.0, 5.5, 30.0],
        first_distance_m=[20, 18, 15, 10, 20, 10], first_speed_kmh=36.0,
        observed_frames=[5, 4, 2, 6, 3, 8], max_status=['AHEAD', 'BRAKE', 'AHEAD', 'WARN', 'AHEAD', 'AHEAD']))
    reg, curve, info = build_register(ev, fr, 3, 3.0)
    bins, best, per_km = stretch_stats(reg, info['route_length_m'], 100, 100)
    checks = [
        ('route length is 300 m (30 s at 10 m/s)', abs(info['route_length_m'] - 300) < 1e-6),
        ('6 tracks in the log, 5 confirmed (track 3 has only 2 frames)', info['tracks_in_log'] == 6 and info['tracks_confirmed'] == 5),
        ('5 confirmed tracks merge into 4 potholes (tracks 1 and 2 are the same pothole at 30 m)', info['potholes_after_merge'] == 4),
        ('pothole positions are 30, 60, 75 and 310 m', list(np.round(reg['route_m']).astype(int)) == [30, 60, 75, 310]),
        ('the merged pothole keeps the worst status (BRAKE beats AHEAD)', reg.loc[0, 'worst_status'] == 'BRAKE'),
        ('roughest 100 m holds 3 potholes and starts at 30 m', best['count'] == 3 and abs(best['start_m'] - 30) < 1e-6),
        ('potholes per km = 4 / 0.30 km = 13.3', abs(per_km - 13.333) < 0.01),
        ('stretch counts per 100 m are 3, 0, 0, 1', list(bins['potholes']) == [3, 0, 0, 1]),
    ]
    ok = True
    for name, passed in checks:
        print(('PASS  ' if passed else 'FAIL  ') + name)
        ok &= bool(passed)
    d = tempfile.mkdtemp()
    plot(reg, curve, info, os.path.join(d, 'a.png'), 'selftest')
    write_summary_pdf(reg, curve, info, bins, best, per_km, 100, os.path.join(d, 'a.pdf'), 'selftest')
    made = os.path.getsize(os.path.join(d, 'a.png')) > 1000 and os.path.getsize(os.path.join(d, 'a.pdf')) > 1000
    print(('PASS  ' if made else 'FAIL  ') + 'picture and one-page PDF were written')
    ok &= made
    print('\nALL CHECKS PASSED' if ok else '\nSOMETHING FAILED')
    sys.exit(0 if ok else 1)

def process(events_path, frames_path, out, title, a, gps_path=None):
    """one video: read its two logs, write everything into the folder `out`, return a one-line summary dict"""
    for p in [events_path, frames_path] + ([gps_path] if gps_path else []):
        if not os.path.isfile(p):
            sys.exit('cannot find the file: ' + p)
    ev = pd.read_csv(events_path); fr = pd.read_csv(frames_path)
    need_e = {'track_id', 'first_time_s', 'first_distance_m', 'first_speed_kmh', 'observed_frames'}
    need_f = {'time_s', 'speed_kmh'}
    if not need_e <= set(ev.columns) or not need_f <= set(fr.columns):
        sys.exit(f'{events_path}: missing columns. events needs {sorted(need_e)}, frames needs {sorted(need_f)}')
    if ev.empty or fr.dropna(subset=['speed_kmh']).empty:
        print(f'{events_path}: no pothole tracks or no speed readings in the log, nothing to map')
        return None
    os.makedirs(out, exist_ok=True)
    reg, curve, info = build_register(ev, fr, a.min_frames, a.merge_m)
    if gps_path:
        gps = pd.read_csv(gps_path)
        if not {'time_s', 'lat', 'lon'} <= set(gps.columns):
            sys.exit('gps file needs columns time_s,lat,lon')
        reg = add_gps(reg, curve, gps)
    reg.to_csv(os.path.join(out, 'pothole_register.csv'), index=False)
    bins, best, per_km = stretch_stats(reg, info['route_length_m'], a.bin_m, a.window_m)
    bins.to_csv(os.path.join(out, 'stretch_summary.csv'), index=False)
    plot(reg, curve, info, os.path.join(out, 'route_map.png'), title)
    write_summary_pdf(reg, curve, info, bins, best, per_km, a.window_m, os.path.join(out, 'drive_summary.pdf'), title)
    if gps_path and len(reg):
        write_geo(reg, out)
    pk = ('%.1f' % per_km) if per_km == per_km else 'n/a (drive under 200 m)'
    print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items()}))
    print('potholes per km: %s | roughest %.0f m: %d potholes, from %.0f m to %.0f m' % (pk, a.window_m, best['count'], best['start_m'], best['end_m']))
    print('written to', out)
    return dict(video=title, tracks_in_log=info['tracks_in_log'], tracks_confirmed=info['tracks_confirmed'], potholes=info['potholes_after_merge'],
                logged_length_m=round(info['route_length_m'], 1), potholes_per_km=(round(per_km, 1) if per_km == per_km else 'n/a'),
                roughest_window_count=best['count'], roughest_from_m=round(best['start_m']), roughest_to_m=round(best['end_m']), folder=out)


def batch(folder, out, a):
    """every NAME_events.csv in `folder` that has a NAME_frames.csv next to it is processed; one summary table at the end"""
    names = sorted(f[:-len('_events.csv')] for f in os.listdir(folder) if f.endswith('_events.csv'))
    rows = []
    for n in names:
        fr = os.path.join(folder, n + '_frames.csv')
        if not os.path.isfile(fr):
            print(f'skipping {n}: no {n}_frames.csv next to it'); continue
        print('=== ' + n)
        r = process(os.path.join(folder, n + '_events.csv'), fr, os.path.join(out, n), n, a)
        if r:
            rows.append(r)
    if not rows:
        sys.exit('no NAME_events.csv + NAME_frames.csv pairs found in ' + folder)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'all_videos_summary.csv'), index=False)
    print('\nall_videos_summary.csv written to', out, '(' + str(len(rows)) + ' videos)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selftest', action='store_true', help='check the script against a made-up drive with known answers')
    ap.add_argument('--events'); ap.add_argument('--frames')
    ap.add_argument('--folder', help='process every NAME_events.csv + NAME_frames.csv pair in this folder (many videos at once)')
    ap.add_argument('--gps'); ap.add_argument('--out', default='pothole_map_out')
    ap.add_argument('--min-frames', type=int, default=3); ap.add_argument('--merge-m', type=float, default=3.0)
    ap.add_argument('--title', default='Potholes along the drive')
    ap.add_argument('--bin-m', type=float, default=100.0, help='length of each stretch for the per-stretch count')
    ap.add_argument('--window-m', type=float, default=100.0, help='length of the "roughest stretch" window')
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.folder:
        if not os.path.isdir(a.folder):
            sys.exit('cannot find the folder: ' + a.folder)
        batch(a.folder, a.out, a); return
    if not a.events or not a.frames:
        sys.exit('give --events and --frames, or --folder, or run with --selftest')
    process(a.events, a.frames, a.out, a.title, a, a.gps)


if __name__ == '__main__':
    main()
