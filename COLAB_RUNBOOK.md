# Colab runbook

## A. After a disconnect - reconnect and reinstall (run this first, every time)
Put `pothole_final_complete.zip` in Drive at PotholeDetectionFinal/ . Videos live in PotholeDetectionFinal/speed_ocr/ .
```python
from google.colab import drive; drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/PotholeDetectionFinal'; SPD = f'{BASE}/speed_ocr'; CODE = f'{BASE}/code'
MODEL = f'{BASE}/runs/pothole_yolo26n_v4_960_e80/weights/best.pt'
!apt-get -qq update
!apt-get -qq install -y tesseract-ocr ffmpeg espeak-ng > /dev/null
!which espeak-ng tesseract ffmpeg   # all three paths must print; if espeak-ng is missing you only get the chime
!pip -q install ultralytics pytesseract scipy tabulate
!rm -rf "{BASE}/_unz" && unzip -oq "{BASE}/pothole_final_complete.zip" -d "{BASE}/_unz"
!mkdir -p "{CODE}" && cp -r "{BASE}/_unz/pothole_final_complete/." "{CODE}/"
!ls "{CODE}"; ls "{SPD}"
```

## B. All clips, one command (edit clips.json in the code folder first: names, camera numbers, enabled)
Try one clip first, then all (or run in batches with --only a,b,c : the summary table keeps rows from earlier batches):
```python
%cd {CODE}
!python run_all_clips.py --config clips.json --workdir "{SPD}" --model "{MODEL}" --only pothole7
!python run_all_clips.py --config clips.json --workdir "{SPD}" --model "{MODEL}"
```
Results land in speed_ocr/results/ : <clip>_advisory.mp4 (demo video: banner + sound), <clip>_events.csv, <clip>_frames.csv, results_summary.csv.
Add `--force` to redo finished steps, `--lane-module hook.py` to use the lane tracker.

## C. Check the sound and download
```python
import glob
for f in sorted(glob.glob(f'{SPD}/results/*_advisory.mp4')):
    print(f.split('/')[-1]); !ffprobe -v error -select_streams a -show_entries stream=codec_name,duration -of csv=p=0 "{f}"
from google.colab import files
files.download(f'{SPD}/results/results_summary.csv')
```
Open the videos from Drive or download them; the inline Colab player and chat previews are often muted.

## D. One clip step by step (original cells)

Folder layout in Drive: PotholeDetectionFinal/ { speed_ocr/ (videos + outputs), runs/pothole_yolo26n_v4_960_e80/weights/best.pt, code/ (this package, flat) }

## Cell 1 - setup
```python
from google.colab import drive; drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/PotholeDetectionFinal'; SPD = f'{BASE}/speed_ocr'; CODE = f'{BASE}/code'
MODEL = f'{BASE}/runs/pothole_yolo26n_v4_960_e80/weights/best.pt'
!apt-get -qq install -y tesseract-ocr ffmpeg espeak-ng > /dev/null
!pip -q install ultralytics pytesseract scipy
N = 6          # clip number: pothole{N}.mp4 in speed_ocr/
```

## Cell 2 - convert to H.264 and read the speed
```python
H264 = f'{SPD}/pothole{N}_h264.mp4'
!ffmpeg -y -loglevel error -i "{SPD}/pothole{N}.mp4" -c:v libx264 -preset fast -crf 20 -an "{H264}"
%cd {CODE}
!python auto_speed_v4.py "{H264}" --out "{SPD}/pothole{N}_speed.csv" --debug "{SPD}/pothole{N}_roi.jpg"
import pandas as pd; from IPython.display import Image, display
display(Image(f'{SPD}/pothole{N}_roi.jpg')); print(pd.read_csv(f'{SPD}/pothole{N}_speed.csv').to_string())
```
CHECK the table against the video: cut stamp crops with ffmpeg (-ss before -i) at a few times and compare. If a value is wrong, fix it by hand and save as pothole{N}_speed_fixed.csv (source = manual).

## Cell 3 - run the pipeline  (set camera numbers from CAMERA_NOTES.md)
```python
CAM_H, PITCH, HFOV, HOOD = 1.3, 4, 110, 0.66
import os
sp = f'{SPD}/pothole{N}_speed_fixed.csv'
if not os.path.exists(sp): sp = f'{SPD}/pothole{N}_speed.csv'
%cd {CODE}
!python speed_warning_final.py "{H264}" --model "{MODEL}" --speed "{sp}" \
  --votes 3 --window 5 --conf 0.30 --imgsz 960 --cam-height {CAM_H} --pitch={PITCH} --hfov {HFOV} --hood {HOOD} \
  --out "{SPD}/p{N}_result.mp4" --log "{SPD}/p{N}_frames.csv" --events "{SPD}/p{N}_events.csv"
# speed on screen = last stamp reading (default --speed-mode hold); add  --speed-mode linear  for smoothed values
# no speed available?  replace  --speed "{sp}"  with  --speed-const 40   (ASSUMED speed - label it so)
# with the lane tracker: add  --lane-module your_lane_hook.py
```

## Cell 4 - summary table
```python
import pandas as pd
e = pd.read_csv(f'{SPD}/p{N}_events.csv'); f = pd.read_csv(f'{SPD}/p{N}_frames.csv')
e['ssd_m'] = e.track_id.map(f.groupby('track_id').stopping_distance_m.first())
e['in_time'] = e.first_distance_m >= e.ssd_m
print(e[['track_id','first_distance_m','first_speed_kmh','ssd_m','in_time','max_status']].round(1).to_string())
print(f'clip {N}: {len(e)} tracks, {int(e.in_time.sum())} in time')
```

## Cell 5 - playable video, advisory layer, speed-independent summary
```python
!ffmpeg -y -loglevel error -i "{SPD}/p{N}_result.mp4" -c:v libx264 -pix_fmt yuv420p "{SPD}/p{N}_play.mp4"
%cd {CODE}
!python advisory_layer.py --frames "{SPD}/p{N}_frames.csv" --video "{SPD}/p{N}_play.mp4" --out "{SPD}/p{N}_advisory.mp4" --events-out "{SPD}/p{N}_advisory_events.csv"
!python vmax_table.py "{SPD}/p{N}_events.csv"
```

## Notes
- Do not seek video by milliseconds when checking speed stamps; use ffmpeg `-ss` before `-i`.
- A video playback preview may be muted; download advisory videos to hear the audio.

## E. Lane filter (prototype) - optional
**Recommended: `lane_hook_v15.py` = your own V15.3 tracker (temporal tracking, swap guard, Hough fallback) wrapped as the hook. Use it in the commands below instead of `lane_hook.py` (the simpler per-frame version, kept as a fallback).** On pothole7/8 it gave a corridor in 98% / 86% of sampled frames. Corridor edges are extended up to 15% of image height along their own slope; outside that, or when no corridor, the pothole counts as inside.
Files: `lane_hook.py` + `lane_model_best.pt` (your MODEL2_FINAL_NEW_50E run, yolo26n-seg). Keep them in the code folder.
```
!LANE_MODEL=/content/drive/MyDrive/PotholeDetectionFinal/code/lane_model_best.pt \
 python run_all_clips.py --only pothole6 --lane-module /content/drive/MyDrive/PotholeDetectionFinal/code/lane_hook.py --force
```
Compare the result with the no-lane run: potholes on the shoulder / snowbank should become OFF_PATH, potholes in the lane must stay.
Rules: the two detected lines are sorted by position (class names are not trusted); lane only judged when both lines are usable, or
when a pothole is clearly outside the single known line; anything unknown = counted INSIDE (never hides a pothole).
Debug pictures: add `LANE_DEBUG=/content/lane_dbg` before `python`.
Honest limits: model mask mAP50 0.90 on TuSimple-style validation; on our clips both lines found in ~59% (pothole8) and ~73% (pothole7)
of sampled frames, one line in most of the rest. Not validated as a safety function.

### Lane filter output - bird's-eye view
- The camera picture shows only the two tracked lane lines (no filled area). A bird's-eye-view (BEV) panel in the top-right corner shows the road from above in metres:
  car at the bottom, lane corridor (green), potholes as coloured blocks by status (#id), grid every 5 m up to 30 m.
- The ground plane uses the SAME camera numbers as the distance (--cam-height --pitch --hfov): pixel -> (X sideways, Z ahead).
- IN LANE / OFF LANE is decided in metres: the pothole's footprint must overlap the lane edges at its distance (overlap >= 25%).
  Each box is labelled `IN LANE`, `OFF LANE` or `LANE?` (unknown -> counted inside, never hidden). CSV column `lane_state` = IN / OUT / UNKNOWN.
- Plausibility check: if the lane width in the BEV is not 1.5-6.5 m the lane is treated as UNKNOWN. This also tests the camera numbers:
  a correct pitch/height gives ~3.5 m that stays constant with distance (pothole7 preset: 3.6-3.9 m from 6 to 20 m).
- The two tracked lane lines ARE drawn on the road (lines only, no fill); LANE_LINES=0 turns them off; LANE_BEV_RANGE=30 (metres shown).

### Lane hook and cars with a visible bonnet (pothole3)
`lane_hook_v15.py` assumes the road is visible down to ~91% of the image height. On pothole3 the bonnet hides everything below ~72%,
so the original V15.3 geometry drew NO corridor (0/377 frames) although the model found both lines. Set the row where the road ends:
`LANE_ROAD_BOTTOM=0.72` (optional `LANE_ROAD_TOP=0.46`) in front of the command. With it: corridor in 375/377 sampled frames.
Leave it unset for pothole7/8 (unchanged behaviour).

## F. Test pothole3 with lane filter (one clip)
Copy `pothole3_speed.csv` (already checked against the stamp) to the speed_ocr folder next to pothole3.mp4, so the 10-minute OCR is skipped, then:
```
!LANE_ROAD_BOTTOM=0.72 LANE_MODEL=/content/drive/MyDrive/PotholeDetectionFinal/code/lane_model_best.pt \
 python run_all_clips.py --only pothole3 --lane-module /content/drive/MyDrive/PotholeDetectionFinal/code/lane_hook_v15.py --force \
 --workdir /content/drive/MyDrive/PotholeDetectionFinal/speed_ocr --model /content/drive/MyDrive/PotholeDetectionFinal/runs/pothole_yolo26n_v4_960_e80/weights/best.pt
```
Do not use LANE_ROAD_BOTTOM in a batch together with other clips (it is a per-camera setting).

## F. Speed benchmark on your own machine (Windows PowerShell or Colab)
```
python bench_fps.py pothole3.mp4 --pothole best.pt --lane lane_model_best.pt --road-bottom 0.72 --width 640 --pothole-imgsz 640 --lane-every 3 --frames 150
```
Compare `--pothole-imgsz 640` vs `960`, and `--lane-every 1/2/3`. Report mean FPS AND the P95 (worst-case) FPS. PowerShell env vars: `$env:LANE_ROAD_BOTTOM="0.72"`.

## G. Lane features (lane_assist.py): departure warning + pothole position in lane
```
python lane_assist.py pothole3.mp4 --mode combined --pothole best.pt --lane lane_model_best.pt --road-bottom 0.72 --hood 0.72 --lane-every 2 \
       --out assist.mp4 --csv assist_frames.csv --events-out assist_events.csv
```
Modes: `lane` (departure warning only), `pothole`, `combined`. Needs lane_hook_v15.py beside it. The summary printout gives lane availability, offset statistics and the alerts.

## H. Label your own lane frames in Colab (lane_labeler.py) - 2 classes
Drive layout: MyDrive/LaneDataset/videos (RAW original videos only - never result videos with banners) -> frames/ -> labels/ + polylines/ (auto) -> yolo/ (export).
1. `LL.extract_frames(videos, frames, every_s=1.0, max_per_video=60)`   2. `LL.LaneLabeler(root, model_path='lane_model_best.pt').show()`
3. `LL.export_yolo(root, root+'/yolo', val_prefixes=['LaneTracking_2','pothole3'])`  (whole videos held out for validation)
Class 0 = left boundary of YOUR lane, class 1 = right boundary. Dashed line = one continuous line through the dashes.

## I. Turn indicator input for lane_assist.py
A camera cannot see intent, so tell the program when the indicator was on (like a real car):
  python lane_assist.py clip.mp4 --mode lane --road-bottom 0.66 --indicator "15-19"              # seconds, several: "15-19,40-43"
  python lane_assist.py clip.mp4 ... --indicator-file signals.csv                                # lines: start,end
During those seconds the state is INDICATOR (orange), no warnings; --indicator-grace (default 2 s) after it ends covers the
lane change finishing. Events CSV has a 'note' column: 'drift' or 'unsignalled lane change?' for every LDW alert.
For test videos you write the ranges by hand from what you remember/see; do not guess them to make alerts disappear.
