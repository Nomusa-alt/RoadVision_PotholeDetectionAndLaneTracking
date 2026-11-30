# RoadVision app (Windows, CPU) - how to set up and use

This is the real app: it runs YOUR pipeline (pothole detector + speed-aware warnings + V15.3 lane tracker + lane departure warning)
on a video and plays the result in a window. It replaces the placeholder window from the earlier chat.

## One-time setup (PowerShell, in this folder)
```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
If PowerShell blocks `Activate.ps1`, skip it and put `.\.venv\Scripts\python.exe` in front of every `python` below.
Tkinter comes with the normal python.org Windows installer (tick "tcl/tk" if you customised the install).

Put your pothole weights in this folder and name them **pothole_best.pt** (copy `best.pt` from
`PotholeDetectionFinal/runs/pothole_yolo26n_v4_960_e80/weights/` on Drive). The app finds it by itself; otherwise use Browse.
The lane weights are `lane_model_ft1.pt` (fine-tuned on your own frames) and `lane_model_best.pt` (the older one).

Optional extras (the app works without them):
* **ffmpeg**: puts the warning sounds INTO the saved result.mp4 (without it the saved video is silent; the app still plays the sounds itself). Easiest: `python -m pip install imageio-ffmpeg`, the app finds it by itself. See FFMPEG_GUIDE.md. The header says "ffmpeg not found" when it is missing.
* **Tesseract OCR** (github.com/UB-Mannheim/tesseract/wiki): only for "read the speed stamp from the video".

## Start
```
python roadvision_app.py
```

## Use (the window: RoadVision | Detection Studio)
The six buttons at the top right (01 RAW, 02 POTHOLES, 03 LANES, 03B RAW LANES, 04 COMBINED, 04B RAW COMBINED) are the same choice as "Test stage" on the left.
04B RAW COMBINED shows the raw pothole boxes and the raw lane lines together, with no settings, tracker, speed or warnings. Show it before 04 COMBINED to separate what the models see from what the rules do.
03B RAW LANES shows exactly what the lane model predicts on any video, with no settings.
"How do the warnings work?" (left, under Vehicle speed) lists the three warnings and what is only information. "Lane length drawn" (Short / Normal / Long) only changes how far up the road the green lane is drawn.
The numbers in front of the left-hand sections count only the sections shown for the chosen stage.
1. **Choose video**. If the file name contains pothole7, pothole8, pothole3 or LaneTracking_2 the camera settings are filled in for you.
   Any other video starts with "Typical dashcam (default estimates)": a guess for a windscreen dashcam (1.3 m high, 110 degree view). It is NOT measured.
2. Pick the **test stage**.  3. Check the weights.
4. **Speed** (pothole stages): an assumed constant speed, a speed CSV, or read the stamp. An assumed speed is NOT real speed.
5. **Camera**: pick the closest preset or type height / pitch / field of view / hood. They are estimates (CAMERA_NOTES.md).
   If your bonnet is visible, type the row where the road ends under "road ends" (e.g. 0.72), or leave it empty and the lane stages find it themselves.
6. **Lane options**: lane departure warning on/off, and the camera position (auto-centred on the clip, or 0.5).
7. Press **START TEST**. Progress and time left are shown at the bottom. Press Stop to cancel.
8. When it finishes the video plays in the VIDEO tab. The four cards above it show the speed setting, the potholes tracked, the lane state at the playhead and the latest event. The timeline under the video shows the lane offset and the warning events; click it to jump.
   Double-click a line in the **WARNINGS** or **DETECTIONS** tab to jump to that moment. **CSV** shows every csv file of the result as a table (pick the file in the list; "Open in Excel" opens it). The summary (numbers, notes, limits) is at the end of the **LOG** tab and is saved as `summary.txt`. Everything is saved in `outputs\<video>_<time>\`:
   `result.mp4`, `pothole_frames.csv`, `pothole_events.csv`, `lane_frames.csv`, `lane_pothole_position.csv`, `events_all.csv`,
   `summary.txt`, `run_settings.json`.

## Demonstrating it when processing is slow
Process your demo clips BEFORE the meeting (10-20 s clips are best), then in the app press **Previous result**. A list of every earlier run in `outputs` opens (newest first, with its mode and time).
Double-click one: the video, warnings and csv files appear instantly and play with their sounds - no waiting. "Browse..." in that list opens a folder from somewhere else.
Run one clip live only if the clip is short. Reading the speed stamp (OCR) is slow but is saved after the first run of a video.
   (With the "Hyundai i10 + phone" camera settings the result video also shows a small box in the bottom-right corner with an enlarged copy of the stamp, for a direct comparison; other camera settings do not draw it.) The result videos draw the information bar over the top of the picture, so a speed stamp that sits at the top of your video is hidden in them. To check what the OCR read, open `speed_check.jpg` in the run folder: for every sampled second it shows the stamp cropped from the ORIGINAL video with the OCR value under it (the sheet is saved with the readings and reused on later runs of the same video).

## Speed on a CPU
Measured on a 2-core cloud CPU (your laptop will differ; read "frames/s" in the summary at the end of the LOG tab and tell me your number):
combined at pothole 960 + lane 640: about 3 frames/s | pothole only at 640: about 8 frames/s | lane only at 640: about 6 frames/s.
It processes the video OFFLINE (not live). For a faster demo use pothole size 640 (can miss small potholes) and lane width 480-640.

## "Stay quiet below N km/h" (default 15)
When the car is already slow, "POTHOLE AHEAD - SLOW DOWN" is pointless. Below this speed the app draws the pothole in light blue
("LOW SPEED"), logs it, and raises no banner or sound. Set it to 0 to always warn. 15 km/h is a starting value, not a validated number.

## Making it faster ("Fast demo settings" button)
Pothole image size 640, lane width 480 and "lane tracker every 3 frames" together. Measured on a 2-core cloud CPU, combined mode on an 8 s clip:
4.1 frames/s with 640 / 640 / every frame, 6.5 frames/s with the fast settings (pothole only at 640 was about 8). It is still NOT real time on that
machine. Smaller pothole size can miss small potholes and the lane follows curves a little later. While a video is processing the window shows a
live preview, so the audience sees the frames as they are analysed.

## The three warnings, and everything else (Pothole / Combined stages)
RoadVision gives exactly **three warnings**. Everything else on the screen or in the video is **information**: it never makes a sound and never asks the driver to do anything.

| # | Warning | What the driver sees | Sound | When it fires | How often |
|---|---------|---------------------|-------|---------------|-----------|
| 1 | **POTHOLE AHEAD - SLOW DOWN** (shown as "POTHOLE LEFT/CENTRE/RIGHT - SLOW DOWN" when the lane is known) | red banner for 4 s | none | a pothole in your lane has a time margin of 2 s or less before you must brake (WARN) or none left (BRAKE), on 3 frames in a row; speed from 15 up to below 40 km/h | at most once per 8 s |
| 2 | **ROUGH ROAD AHEAD - REDUCE SPEED** | banner | one beep and the voice "Rough road ahead. Reduce speed." | 5 different confirmed potholes (not outside your lane) within 10 s, speed **40 km/h or more** (box "Rough road only from"), no upper limit in the code; tested from 79 to 100 km/h | at most once per 15 s |
| 3 | **LANE DRIFT** | lane corridor turns red | one short high beep, no speech | the car drifts over its lane line (offset of 0.20 lane widths, or heading for the line with under 1 s left) | once per drift |

**Information (never a warning):** the box colours (green = enough room to stop, orange = little room, red = cannot stop in time, grey = not in your lane or not judged, blue = driving slowly), the top bar
("Speed ...", "Stopping distance at this speed ...", "Nearest pothole 5.9 m ahead: cannot stop in time at this speed"), "LANE CHANGED", "LANE NOT CLEAR", "Driving slowly (below 15 km/h): warnings paused", "assumed, not measured", and the detections list.

Rules that apply to all three:
* **Below 15 km/h** ("Stay quiet below") there are no warnings at all. The rough-road warning starts higher, at 40 km/h, because below that speed a bumpy surface is already obvious to the driver. At **40 km/h or more** the single-pothole warning is off (the potholes are only boxed and logged), because the camera cannot see far enough for it to be in time and its warnings were only seen between 15 and 34 km/h in the field videos; the rough-road warning takes over from 40 km/h and has no upper limit (tested up to 100 km/h). Lane drift stays on at every speed. The two limits are a clean hand-over: single potholes 15 to 39 km/h, rough road 40 km/h and above. Each limit has 2 km/h of hysteresis, so a speed that jitters around 40 does not flip the warnings on and off.
* **A single pothole never makes a sound.** The rough road warning is the only pothole sound. Boxes that come less than 1 s apart count once, so one patch split into several boxes does not trigger it.
  Each ROUGH ROAD line lists the potholes that triggered it ("5 different potholes within 7.9 s (tracks 1, 4, 14, 20, 29) at 87 km/h") so you can check it. If the road really keeps giving 5 potholes in every 10 s, the warning repeats every 15 s, because 15 s is the pause between repeats.
* **Assumed speed = no sound.** If box 5 is "Assumed constant" (a number you typed, not a real speed) in the Pothole or Combined stage, nothing is spoken and no beep is played, neither in the saved video nor in the app; the banners are still shown and the top bar says "assumed, not measured". Use the speed stamp (OCR) or a speed file when you want the sound. The live script (`roadvision_live.py`) is silent by default for the same reason (`--sound` switches it on).
* The WARNINGS tab says "WARNING: ..." or "Information: ..." in its first column and has a "sound" column. Old results keep the sound baked into their result.mp4; the app's own beeps follow the new rules. Untick "Sound" to silence the app's own beeps.
* The version number is the first line of CHANGES.md (the window header no longer shows it). If you still hear "pothole left, slow down", you are running older files: replace the whole folder with the new zip.

## Lane drift (warning 3) = one beep only, once per drift
When the car drifts out of its lane the app plays one short high beep. No speech and no banner text; the lane corridor turns red and the
Warnings tab lists the time. After the beep there is no new warning until the car is back near the centre of the lane (or 15 s later),
so a long stretch near the line gives one warning, not one every 3 s. The camera cannot see the turn indicator, so a deliberate lane change can still give one lane drift warning.
The drawn/measured lane region now starts further ahead by default (row 0.62 of the picture height instead of 0.68, setting LANE_DISPLAY_TOP).
That also keeps the lane when one line leaves the picture early (on pothole8 the lane was found in 58% of frames before, 100% now).
"Draw lane region longer by" adds an extra, draw-only continuation along the lane edges (default 0 = off; 0.15 maximum).
Cameras with the bonnet in view still use the "road ends" number instead.

## Detect-only mode (the default) - start here
"Just detect potholes": boxes and a confidence percentage on every confirmed pothole, a large "Potholes in view" counter, and nothing else.
No camera settings, no speed, no distances, no banner, no speech, no sound. Use it to judge the detector itself.
You can change only the image size (640 faster, 960 finds smaller potholes) and the confidence (higher = fewer, surer boxes).
A pothole is drawn only after the model has found it in 2 of 3 frames in a row; if the model misses it for up to 4 frames a thinner box
stays on it so the picture does not flicker. Results: result.mp4, detect_boxes.csv (every box, with LEFT/CENTRE/RIGHT position),
detect_potholes.csv (one row per pothole: first and last time, best confidence), summary.txt.

## Suggested demo for the supervisor (5 minutes)
1. Pothole mode on a clip with a speed stamp: show speed, stopping distance, the warning banner, and say WHY it is only active from 15 to 39 km/h.
2. Combined mode: potholes outside the lane are ignored (grey), in-lane ones show "LEFT / CENTRE / RIGHT of lane".
3. Lane mode on LaneTracking_2: the lane departure warning, the lane-change label, and why a lane change gives no further warning.
4. Show the CSV tab (events_all.csv, pothole_frames.csv, lane_frames.csv) and the honest limits below.

## Honest limits (say these before he asks)
* Distances are estimates (flat road, one camera, guessed camera numbers). Validate with a cone at a known distance before quoting numbers.
* Detection range is about 3-15 m, so a pothole can be warned about in time only at low speed.
* The lane tracker is checked by eye on a few clips only; there is no accuracy figure yet. The right boundary can curl at the bonnet.
* The lane offset assumes the camera is centred (or auto-centres on the clip median). The departure warning cannot see the turn indicator.
* Not a safety device. Offline research demo.

## Command line (same thing without a window)
```
python roadvision_core.py clip.mp4 --mode combined --pothole-model pothole_best.pt --lane-model lane_model_ft1.pt ^
       --speed-const 30 --preset "Dashcam, bonnet in view (pothole3 clip ONLY)"
```

## Lane change and known clips
* **Lane change.** When the car crosses a lane line on purpose, the tracked lane suddenly becomes much wider (the tracker grabs the next line over).
  The app notices that (width 1.2x the normal or 0.75x or less, for 0.4 s: the tracker can also grab a nearer line, which makes the lane narrower), switches the green region off, writes "LANE CHANGED LEFT/RIGHT" on the picture
  and does NOT warn. It is recognised about 1 s after the car starts to cross, so the red "LANE WARNING" bar can show for that first second.
  A lane drift warning that was fired up to 4 s before the lane change is removed. Checked on your clips: LaneTracking_2_1 has two real lane
  changes (found), pothole3 and pothole8 have none (none found). Not tested: lane changes on roads with a different marking style, or when the lane lines are faint.
  The app cannot tell dashed from solid lines (tried; it mistook the solid yellow line on pothole3 for dashed), and the turn indicator is not seen at all.
* **Known clips.** If the file name contains `pothole7`, `pothole8`, `pothole3` or `LaneTracking_2`, choosing the video fills in that clip's camera settings
  (and the "road ends" row for LaneTracking_2: 0.66). Other file names keep what is selected, so check section 3 for a new clip.

## Lane model, raw output, and automatic "road ends"
* **Lane model, raw output** (mode 2 in the window, `--mode laneraw` on the command line): shows only what the lane model itself predicts on ANY video: blue = left boundary,
  orange = right boundary, with confidence. No tracker, no camera settings, no warnings, no sound. Use it when someone gives you a random video and asks how the lane model works.
  A missing colour means the model did not predict that boundary in that frame; the tracked-lane modes fill short gaps, this one does not.
* **Automatic "road ends".** In Lane and Combined modes, leave "road ends" empty and the app tries a few values on the first 3 s of the video and keeps the one where the lane is found most often
  (it only changes anything when no value finds the lane in under 90% of those frames). It tells you what it chose in the NOTE lines of the summary (end of the LOG tab). A value you type always wins.
* **Lane change** now also needs the lane width to change quickly (0.15 of normal within 0.8 s), measured on one fixed row. This removed a false lane change on pothole7, where the lane only widened slowly with the road.

## Videos in AV1 and the speed finder
* Some phone/TikTok downloads are AV1, which OpenCV cannot decode. The app now notices, makes an H.264 copy (source_h264.mp4 in the result folder; the original is untouched) and uses it. It needs ffmpeg on PATH or `pip install imageio-ffmpeg`.
* The speed stamp finder has a second method: it looks for text that stays in the same place while the road changes, then READS every candidate in six frames and only accepts a box that reads "<number> km/h" in at least 4 of 6.
  It found the stamp of pothole4 (spaced digits on a blue bonnet) in about 20 s, and still finds pothole3, pothole7 and Lanetracking. If neither method finds it, give the speed by hand (constant or CSV).
* A third method handles a COLOURED stamp (bright yellow or orange digits, for example a phone speedometer overlay): `speed_ocr_colour.py`. It is used only when the other two find nothing. It assumes km/h unless the unit can be read (`auto_speed_v4.py --unit mph` to change). Always look at `speed_check.jpg` after a run on a new kind of stamp. When the speed comes from the stamp, the result video also carries a small box in the bottom-right corner: an enlarged copy of the stamp from the original video and the value the application is using, so the OCR can be checked on any frame (the information bar covers a stamp at the top of the picture). It starts from the template bank `font_bank_phone_kmh.npz` (digits of the yellow phone stamp); `build_font_bank.py` makes a bank for another stamp. Tested on two clips: with templates from the other clip 0 wrong readings (86 of 89 exact, 3 left blank). Blank seconds are only filled from neighbours (up to 2 s, 4 km/h per second).
* "Dashcam cropped to portrait (fitted on pothole4)" is a new camera preset (height 1.3, pitch -3, field of view 31, hood 0.84). It was fitted on that one clip, see CAMERA_NOTES.md; the app picks it automatically for a file named pothole4.

## Typical dashcam preset and where the lane model fails
* "Typical dashcam (default estimates)" is the default for a video the app does not know (height 1.3 m, pitch 0, field of view 110 degrees, hood 0.88). It is a guess so the pothole distances are estimates only; for a real number measure your camera height and film a cone at a known distance.
* The lane model found NO lane at all on a snowy road with a double yellow line and on a letterboxed (black bars above and below) city clip. A clip with black bars should be cropped first.
  The lane change check cannot say anything on a clip where no lane is found.

## "LANE NOT CLEAR": the app does not invent a lane
The lane tracker has a backup line-finder that fills in when the lane model misses a line. On a road with no (or very faint) painted lines that backup can draw a lane
that is not there, and a lane change or departure "found" on it means nothing (seen on a township road: two false "LANE CHANGED LEFT" labels, 11 s in total).
So the app now also asks the lane model itself: if it did not find EACH lane line in at least a quarter of the last 2 seconds (each side separately, so dashed lines count), the lane is not drawn, the bar says
"LANE NOT CLEAR (model sees no lane lines)" and there is no lane drift warning and no lane-change label. Measured with the raw lane model: both lines seen in 93-100% of frames
on LaneTracking_2_1, Lanetracking, pothole3, pothole7, pothole8 and a snow road, but in 0% (and 13% for the left line) on the township road. On the six clips with
painted lines it switches off the lane for the first ~0.2 s only, and the lane-change results did not change (LaneTracking_2_1: 2, Lanetracking: 1, others 0).
Switch it off with `--evidence 0` (lane_assist.py) or the environment variable `LANE_EVIDENCE=0` (combined mode). It does NOT fix a faint line the model still half-sees (the snow road still gives 2 lane drift warnings that I could not confirm either way).
Also new: if the pothole model finds potholes but their ESTIMATED distance falls outside 3-80 m (wrong camera numbers), the summary now says so instead of silently showing nothing.

## Lane change: three signs (v5)
1. The lane width jumps (the car crosses a line and the tracker grabs the neighbouring lines). Found 3 real changes before.
2. NEW: the car was near a line (offset 0.30 lane widths or more) and the offset snaps back by 0.35 or more within 1 s: the tracker re-attached to the neighbouring lane.
3. NEW: the lane is lost for under 4 s while crossing a dashed line and comes back on the other side.
A lane change is a label only (no sound). A lane drift warning just before it is dropped, and none is raised for 1.5 s after it.
Checked on 8 clips: found the lane change on pothole3_nslanetracking (6.2 s), still finds the 19.6 s one on Lanetracking, raised nothing on pothole7, pothole3, pothole8, the snow road, the two WhatsApp clips and the township road.
Not proven: only 3 clips with a real lane change exist, so this is a test result, not an accuracy figure.


## Checking tools (command line)
* `python audit_rough_road.py outputs\<result folder>` re-counts the potholes behind every ROUGH ROAD warning, from pothole_frames.csv, without the warning code. It prints OK or CHECK for each warning.
* `python check_lane_change.py lane_raw_frames.csv` (from stage 03B or 04B) finds the moments when BOTH raw lane lines move by about one lane width the same way: a real lane change. Compare with the LANE CHANGED labels.
