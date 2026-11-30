# Camera numbers used (height m, pitch deg, HFOV deg, hood fraction)

PITCH SIGN: positive = camera tilted DOWN (horizon above the frame centre); negative = tilted UP (horizon below the centre).
Pitch from the horizon row: pitch = atan((cy - horizon_row) / fy), fy = (W/2)/tan(HFOV/2), cy = H/2.
Hood fraction = row where the bonnet/dash starts / frame height (detections below it are ignored).
Camera height: with the horizon row known, height = lane_width_m * (row - horizon_row) / lane_width_px (use 3.5 m for a lane).

| Clip | Height | Pitch | HFOV | Hood | Status |
|---|---|---|---|---|---|
| Phone (portrait mount) | 1.2 | -8 | 55 | 0.80 | used from the start |
| pothole5 (70mai) | 1.3 | -12 | 100 | 0.80 | FIRST GUESS - check the horizon on a frame before quoting distances |
| pothole6 (D1000, TikTok) | 1.3 | +4 | 110 | 0.66 | estimated from the frame |
| pothole7 (TikTok crop) | 1.15 | -8 | 60 | 0.88 | height measured from the frame, HFOV a guess (crop) |
| pothole8 (highway dashcam) | 1.17 | +2.5 | 110 | 0.88 | height measured from the frame, HFOV a guess |
| pothole4 (portrait crop of a dashcam) | 1.3 (assumed) | -3.0 | 31 | 0.84 | FITTED from 9 pothole tracks + the on-screen speed (see below) |

HFOV changes every distance. Distances scale roughly with 1/tan(HFOV/2); for 50-110 degrees that is up to about 3x.
To validate: place a cone at a known distance (e.g. 10 m), film it, and compare with the pipeline distance.

## How the pothole4 numbers were fitted
A pothole is fixed on the road, so (distance to it + distance the car has driven) must stay the same in every frame where the model sees it. The distance driven comes from the speed stamp (41 -> 6 -> 17 km/h, 171 m in 30 s).
Fitting pitch and field of view on 9 pothole tracks (boxes above the bonnet only) gave a horizon at 55% of the frame height (the same place you see it by eye), HFOV about 28-36 degrees for a camera height of 1.1-1.5 m (height and field of view trade off against each other, so the height 1.3 m is an assumption), pitch about -3 degrees (tilted up), RMS 0.8 m.
Leaving one track out at a time moved the horizon by less than 0.01 of the height in 8 of 9 cases. One long track (a big puddle whose box changes shape) disagreed, so treat the numbers as an estimate, not a measurement.
Portrait width 31 degrees matches a landscape dashcam of about 80 degrees that was cropped to a portrait strip. The bonnet starts at 0.82 of the height.
Still needed to make it a measurement: film a cone at a known distance, and measure the camera height.

## Hyundai Grand i10, camera at the centre of the windscreen, height MEASURED 1.5 m (tape-measure photos)
Four photos with a tape measure on the road: markers at 3, 5, 8 and 10 m. The 5 m point was seen twice (end of the 5 m tape, start of the 10 m tape) and landed on the same row, which also confirms the photos line up.
Rows of the markers (3:4 photo, 1600 px tall): 3 m = 1131, 5 m = 1058, 8 m = 966, 10 m = 935.
Fit (height fixed at 1.5 m, image centre row 800): camera tilt about -0.6 degrees (practically level, horizon at about the middle of the picture), focal length about 1070 px for the 1600 px tall photo
(vertical field of view about 74 degrees, which is what a phone main camera gives on its long side), and the tape zero is about 1.85 m in FRONT of the camera (the distance was measured from the front of the car).
Error of the fit: about 11 px (roughly 0.1-0.3 m at 3-10 m). Only 4 distances, all at one side of the road, one photo each: a calibration, not a proof.
Presets: portrait video (9:16, HFOV 46, hood 0.74) and landscape video (16:9, HFOV 74, hood 0.93). The vertical view is the same; only the width differs.
Distances in the app are measured from the CAMERA. The distance to the front bumper is about 1.85 m less.
Not valid beyond 10 m (nothing measured there) and only if the phone is mounted the same way.
