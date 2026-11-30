> Older notes on the command-line pipeline. The desktop app (see README_APP.md and the main README) is the current version, and some defaults described here (for example the 60 km/h switch) may differ from it.

# JT3 Pothole warning pipeline - FINAL (frozen)

Everything needed to go from a dashcam video to speed-aware pothole warnings. Keep all files in ONE folder (they import each other).

| File | What it does |
|---|---|
| `auto_speed_v4.py` (+ `speed_ocr_legacy.py`, `speed_ocr_v3_core.py`) | Reads the speed stamp from the video (tesseract OCR) -> speed CSV |
| `speed_warning_final.py` (+ `speed_warning_legacy.py`) | Detector + tracker + stopping-distance logic -> result video, frames CSV, events CSV |
| `lane_hook_example.py` | Template for the lane-tracker hook (`in_lane(frame, box)`) |
| `run_all_clips.py` + `clips.json` | ONE COMMAND for every clip: convert -> speed -> pipeline -> advisory video -> one results table (`results/results_summary.csv`) |
| `advisory_layer.py` | Optional: banner + chime + voice ("pothole ahead" / "rough road ahead - reduce speed") |
| `vmax_table.py` | Speed-independent summary: highest speed at which each detection would be in time. Works with no speed data |
| `roadvision_app.py` + `roadvision_core.py` + `lane_hook_ldw.py` | **The desktop app** (window) and its engine: pothole + speed + lane + lane departure in one video. See `README_APP.md` |
| `lane_assist.py` | Lane departure warning and pothole position in lane as a standalone script (also used by the app's Lane mode) |
| `lane_labeler.py` | Colab tool to label your own lane frames (2 classes) |
| `COLAB_RUNBOOK.md` | The Colab cells: reconnect after a disconnect, run everything, or run one clip step by step |
| `CAMERA_NOTES.md` | Camera numbers used for each clip, and how to measure them for a new one |

## The logic in one paragraph
Required stopping distance SSD = v*(1.5 s + 0.4 s) + v^2/(2*0.7*9.81). Margin = (distance - SSD)/v. Status BRAKE (margin <= 0), WARN (<= 2 s), AHEAD. Alerts are ACTIVE below 60 km/h and PASSIVE (logged only) at or above 60 km/h. A pothole must be confirmed (3 of 5 frames) and an alert must persist 3 frames before it is shown. Distance comes from a flat-road single-camera formula and is an ESTIMATE.

## Speed shown on the video
The HUD shows the last speed read from the stamp (sample-and-hold, whole km/h, label `stamp`), so it matches the stamp in the picture. Use `--speed-mode linear` only if you want smoothed values. `manual` = fixed by hand, `interpolated` = filled by the OCR reader between two reads.

## Lane tracking (next step)
Write `in_lane(frame, box)` -> True (inside ego lane) / False (outside) / None (lane unknown, counted as inside); `box` = (x1, y1, x2, y2) in full-frame pixels (use the box bottom-centre against your lane polygon).
Run with `--lane-module your_lane_hook.py`. Potholes outside the lane are logged as OFF_PATH and never alarm. Compare against a run without the hook (baseline). `--path-filter` is only a heuristic trapezoid, not lane tracking.

## Results so far (measured with this pipeline; distances are estimates)
| Clip | Speed km/h | Confirmed tracks | In time |
|---|---|---|---|
| Phone | 6-34 | 21 | 9 |
| pothole5 (70mai) | 64-70 | 6 | 0 |
| pothole6 (D1000) | 56-60 | 1 (shoulder object, false) | 0 |
| pothole7 | 66-84 | 4 | 0 |
| pothole8 | 79-100 (edit at ~42 s) | 118 IDs (not a pothole count) | 0 of 117 |
Model (best.pt, validation split): mAP@0.5 0.878, mAP@0.5:0.95 0.631, P/R at conf 0.30 about 0.87/0.83. Test-split numbers still to be added.

## Known limits (state these in the report)
- Detection range is about 3-15 m, so a warning can be in time only at low speed (about 13 km/h and below on the phone clip).
- Camera height/pitch/field of view are estimates; distances are unvalidated until checked against one measured distance.
- Track IDs fragment: one pothole can get several IDs.
- Speed OCR can drop a digit on low-resolution stamps (36 read as 6): always compare a few stamp crops with the speed CSV.
- Active/Passive switch is fixed at 60 km/h.
- Rough-road advisory is a prototype, not a validated safety function.

## Sound
The warning pipeline's own video (`*_result.mp4`, `*_play.mp4`) has NO sound. Sound comes only from the advisory step, which writes `*_advisory.mp4` (banner + chime + voice). It plays only when something is announced (pothole alert at low speed, or a rough-road advisory); a clip with nothing to announce has a silent audio track. Voice needs espeak-ng (apt-get install -y espeak-ng); without it you get the chime only.
