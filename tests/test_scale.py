"""Test of the gravity scale check with simulated flights (no video, no models).
Run: python tests/test_scale.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from football_tracker.scale import flight_scales, summarize

G = 9.81


def simulate(ppm, fps, time_factor=1.0, n_flights=6, noise=1.0, seed=1):
    """Flights of 0.6 s between touches; time_factor < 1 = the real time per frame is shorter than assumed (slow motion)."""
    rng = np.random.default_rng(seed)
    meas, touches, f = [], [], 0
    dt_real = time_factor / fps
    for _ in range(n_flights):
        touches.append(f)
        vy = -rng.uniform(2.5, 3.5) * ppm                          # upward after a touch, px/s
        n = int(0.6 / dt_real)
        for k in range(1, n):
            t = k * dt_real
            y = 500 + vy * t + 0.5 * G * ppm * t * t
            meas.append((f + k, 300 + 10 * k + rng.normal(0, noise), y + rng.normal(0, noise), 0.22 * ppm))
        f += n
    touches.append(f)
    return meas, touches


for ppm in (100, 350, 420):
    meas, touches = simulate(ppm, 30)
    sc = summarize(flight_scales(meas, touches, 30))
    assert sc and abs(sc[3] - 1.0) < 0.08, f"ppm {ppm}: ratio {sc}"
meas, touches = simulate(400, 30, time_factor=0.5)               # 2x slow motion: ratio must be about 0.25
sc = summarize(flight_scales(meas, touches, 30))
assert sc and abs(sc[3] - 0.25) < 0.04, f"slow motion: {sc}"
assert flight_scales([], [], 30) == [] and summarize([]) is None
print("ALL PASS: gravity scale recovers px/m within 8 %, and a 2x slow-motion clip gives ratio 0.25")
