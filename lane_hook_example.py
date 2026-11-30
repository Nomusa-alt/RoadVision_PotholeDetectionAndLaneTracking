"""Example lane hook. Replace the body with a call into your lane tracker.
in_lane(frame, box) -> True (pothole is inside the ego lane), False (outside), None (lane not found).
box = (x1, y1, x2, y2) in pixels of the full frame."""
_state = {}

def in_lane(frame, box):
    h, w = frame.shape[:2]
    cx = (box[0] + box[2]) / 2
    # DEMO ONLY: accept the middle 60% of the picture. Use your lane polygon here instead,
    # e.g.  return cv2.pointPolygonTest(poly, (cx, box[3]), False) >= 0
    return abs(cx / w - 0.5) <= 0.30
