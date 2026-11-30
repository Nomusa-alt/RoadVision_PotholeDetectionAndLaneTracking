#!/usr/bin/env python3
"""Speed-independent summary: for each detection, the highest speed at which a warning would still have been in time.
Needs only first_distance_m from an events CSV, so it also works for videos with no speed.
  python vmax_table.py events1.csv events2.csv ...
Assumptions: reaction 1.5 s + processing 0.4 s, friction 0.7 (same as the pipeline). Distances are camera-geometry estimates."""
import sys, numpy as np, pandas as pd
T, MU, G = 1.9, 0.7, 9.81
a = MU * G
def vmax_kmh(d):
    return (-a * T + np.sqrt((a * T) ** 2 + 2 * a * np.asarray(d, float))) * 3.6
if len(sys.argv) < 2: sys.exit(__doc__)
for f in sys.argv[1:]:
    e = pd.read_csv(f)
    if e.empty: print(f, 'no tracks'); continue
    v = vmax_kmh(e.first_distance_m)
    print(f'{f}: {len(e)} tracks | median first seen {e.first_distance_m.median():.1f} m -> in time only below '
          f'{np.median(v):.1f} km/h | best {v.max():.1f} km/h')
