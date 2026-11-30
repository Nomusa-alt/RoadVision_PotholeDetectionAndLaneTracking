# RoadVision warning guide (one page)

RoadVision gives exactly **three warnings**. Everything else is **information**: it never makes a sound and never asks the driver to act.

| # | Warning | Driver sees | Sound | Fires when | Rate limit |
|---|---------|-------------|-------|------------|------------|
| 1 | POTHOLE AHEAD - SLOW DOWN | red banner, 4 s | none | a pothole **in your lane** is closer than the stopping distance, or within 2 s of it (3 frames in a row); speed 15 to under 40 km/h | once per 8 s |
| 2 | ROUGH ROAD AHEAD - REDUCE SPEED | banner | one beep + voice "Rough road ahead. Reduce speed." | 5 different confirmed potholes (none outside the lane) within 10 s; speed 40 km/h or more; no upper limit in the code, tested from 79 to 100 km/h | once per 15 s |
| 3 | LANE DRIFT | lane corridor turns red | one short beep | the car drifts over its lane line | once per drift |

**Information only:** box colours (green = enough room to stop, orange = little room, red = cannot stop in time, grey = outside your lane or not judged, blue = driving slowly); the top bar ("Nearest pothole 5.9 m ahead: cannot stop in time at this speed"); LANE CHANGED; LANE NOT CLEAR; "Driving slowly (below 15 km/h): warnings paused"; "assumed, not measured"; the detections list.

**Switches that apply to everything**
* Below 15 km/h: no warnings at all. Warning 2 starts higher, at 40 km/h (setting "Rough road only from").
* 40 km/h or more: warning 1 is off (potholes boxed and logged only) and warning 2 takes over; it has no upper limit in the code (tested up to 100 km/h). Warning 3 works at every speed. The hand-over has 2 km/h of hysteresis so a jittering speed does not flip it. This is a limit of the prototype, not a statement that the road is safe.
* Assumed speed (a typed number, not a real speed): banners shown, no beep, no voice. Live mode: sound off unless `--sound`.
* A lane that is unknown ("not clear") gives the pothole an UNKNOWN lane state; it stays eligible for warning 1. A pothole outside the lane never counts for warnings 1 or 2.

**Why the red box says BRAKE inside the files:** BRAKE is a software label for "the distance is already shorter than the stopping distance". It does not promise that braking avoids the pothole.
