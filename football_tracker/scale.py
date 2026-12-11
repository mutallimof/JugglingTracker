"""Scale check from gravity: an independent way to get pixels per metre.

A ball in free flight falls with 9.81 m/s^2. Fit y(t) = y0 + vy*t + a*t^2/2 to the seen ball positions of one flight
(between two touches); a / 9.81 = pixels per metre. This does not need the ball size, so it checks the size-based
scale (ball diameter in pixels / 0.22 m), which is noisy (blur makes the box bigger) and wrong for a non-size-5 ball.
Only the vertical movement is used, so a ball flying towards the camera does not matter, but a tilted camera does
(the check is then a little too small)."""
import numpy as np

G = 9.81


def flight_scales(meas, touch_frames, fps, margin=3, min_frames=8, max_rms_frac=0.15):
    """meas: list of (frame, x, y, diameter_px) of SEEN balls (no guesses). touch_frames: frames of the counted touches.
    Returns a list of (first_frame, last_frame, px_per_m_from_gravity, px_per_m_from_size) one per usable flight."""
    meas = sorted(meas)
    cuts = sorted(touch_frames)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        pts = [m for m in meas if a + margin <= m[0] <= b - margin]
        if len(pts) < min_frames or (pts[-1][0] - pts[0][0]) / fps < 0.35:
            continue
        t = np.array([(p[0] - pts[0][0]) / fps for p in pts])
        y = np.array([p[2] for p in pts])
        A = np.stack([np.ones_like(t), t, 0.5 * t * t], 1)
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        rms = float(np.sqrt(np.mean((A @ c - y) ** 2)))
        d = float(np.median([p[3] for p in pts]))
        if c[2] <= 0 or rms > max_rms_frac * d:           # must accelerate downwards and fit well
            continue
        out.append((pts[0][0], pts[-1][0], c[2] / G, d / 0.22))
    return out


def summarize(flights):
    """-> (n, median gravity scale, median size scale, median ratio gravity/size, spread of the ratio) or None."""
    if not flights:
        return None
    g = np.array([f[2] for f in flights])
    s = np.array([f[3] for f in flights])
    r = g / s
    return len(flights), float(np.median(g)), float(np.median(s)), float(np.median(r)), float(np.percentile(r, 75) - np.percentile(r, 25))
