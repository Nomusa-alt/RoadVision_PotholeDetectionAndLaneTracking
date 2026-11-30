# RoadVision: Pothole Detection and Lane Tracking

A single-camera system that detects potholes and tracks the driver's lane on an ordinary CPU (no graphics card),
and turns both into speed-aware advisory warnings. Final-year project, BSc Computer Engineering, University of KwaZulu-Natal (2026).

> **Advisory prototype, not a safety system.** It has only been tested in daylight with one phone in one car.
> The driver stays responsible.

## What it does
- **Pothole detection:** a YOLO26n detector finds potholes in each video frame.
- **Tracking:** a pothole counts once it is seen in 3 of 5 frames, so one-frame flickers are ignored.
- **Distance:** the box's position in the image is converted to metres with a flat-road, single-camera model
  (camera height 1.5 m, calibrated with tape-measured markers at 3, 5, 8 and 10 m).
- **Decision:** the distance is compared with the stopping distance at the current speed and shown as AHEAD, WARN or BRAKE.
- **Lane tracking:** a YOLO26n-seg model finds the lane boundaries; the car's offset in the lane is measured in lane widths,
  with a lane-departure caution and a LANE NOT CLEAR state when the markings cannot be trusted.
- **Outputs:** annotated video, on-screen banner, beep and voice (for rough road), and CSV event logs.

## Results (from the project report)
| Measure | Result |
|---|---|
| Pothole detector, 107 held-out test images (270 potholes) | precision 0.908, recall 0.728, F1 0.808, mAP@0.5 0.857 |
| Road-video check (sampled frames) | 67 of 101 clear potholes found, 4 false boxes |
| Lane model (mask mAP@0.5) | 0.858 on 62 validation frames, 0.979 on 105 further frames |
| Speed on the evaluation CPU | 11.2 FPS (timed benchmark); about 7 to 9 FPS live |

## Limitations
- About 27 in 100 potholes are missed (recall 0.728).
- A full stop is only possible at low speed (about 12 km/h in typical use), because potholes are usually confirmed at 5 to 8 m.
- The distance model assumes a flat road and a calibrated camera; it applies to one phone in one car.
- Not tested at night, in rain, or at junctions and roundabouts.
- Camera settings for clips from other cameras were estimated, not measured.

## Setup (Windows, CPU)
```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
The model weights (`pothole_best.pt`, `lane_model_ft1.pt`, `lane_model_best.pt`) are included in this repository.
Then start the app with `python roadvision_app.py` or `start_roadvision.bat`.
Optional: ffmpeg (`pip install imageio-ffmpeg`) for sound inside saved videos, and Tesseract OCR to read a speed stamp from a video.
See `README_APP.md` for the full guide. `README_PIPELINE.md` has older notes on the command-line pipeline.

## Extra: pothole map (prototype)
`pothole_log_map.py` reads the CSV logs the app saves and builds a list, a route map and a one-page summary of the potholes along a drive. It is a prototype and not part of the evaluated system. Run `python pothole_log_map.py --selftest` to check it, then see the comments at the top of the file.

## Data and videos
Training datasets and test videos are **not** included: they come from public sources and the author's own footage, under their own licences.

## Licence
This project uses [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), so it is released under the **GNU AGPL-3.0**.
See `LICENSE`.

## Author
Nomusa Thusi, supervised by Prof. Jules R. Tapamo, UKZN Computer Engineering (project JT3-CE).
