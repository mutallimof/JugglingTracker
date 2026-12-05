"""Touch detection: a touch is a sudden change of the ball's velocity that gravity cannot explain (an impulse).

TouchDetector.push() takes one tracked ball position per frame and returns a touch event (or None):
  1. fit a gravity path to the frames before and after each moment; the velocity jump is the impulse
  2. reject impulses that are too small, too soon after the last touch, impossible (> 20 m/s), or from a messy path
  3. find the exact contact point (where the 'before' and 'after' paths meet) and the closest body zone there
  4. reject contacts nobody is near; mark touches built on guessed frames or far from the body as 'unsure'
"""
from collections import deque
import numpy as np
from .ball import G
from .body import ACTIVE_REACH, FAR_DV, FAR_REACH, capsule_motion, classify_contact, lifted_leg

SURE_FRAC = 0.5    # a touch is 'sure' when the ball is closer than 0.5 ball diameters to the body


def _fit(pts, dt, g_px):
    """Fit a ballistic path (x linear, y quadratic with known gravity) -> (velocity, rms error, position) at the first sample."""
    n = len(pts)
    t = np.arange(n) * dt
    A = np.stack([np.ones(n), t], 1)
    cx = np.linalg.lstsq(A, pts[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(A, pts[:, 1] - 0.5 * g_px * t ** 2, rcond=None)[0]
    pred = np.stack([A @ cx, A @ cy + 0.5 * g_px * t ** 2], 1)
    rms = float(np.sqrt(np.mean(np.sum((pred - pts) ** 2, 1))))
    return np.array([cx[1], cy[1]]), rms, np.array([cx[0], cy[0]])


class TouchDetector:
    POST_FIT = 1.2                                          # m/s: the 3 frames after a gap must fit the straight path this well

    def __init__(self, fps, dv_thresh=2.0, reach=1.0, rms_frac=0.2, allow_arms=False, dv_max=20.0):
        self.fps, self.dt = fps, 1.0 / fps
        self.W = max(3, round(0.12 * fps))                  # frames before / after the contact used for the fit
        self.cool = max(2, round(0.25 * fps))               # minimum frames between two touches (0.25 s)
        self.dv_thresh, self.reach, self.rms_frac, self.allow_arms, self.dv_max = dv_thresh, reach, rms_frac, allow_arms, dv_max
        self.hist = deque(maxlen=2 * self.W + 8)
        self.last = -10 ** 9
        self.rejected = []                                  # speed changes that were NOT counted, and why (tracker.py --debug writes them)
        self._last_rej = (-10 ** 9, "")
        self.glitch = deque(maxlen=20)                      # contact frames of tracking glitches (impossible speeds)
        self.pending = None                                 # a gap whose fill is not decided yet (see _backfill)

    def clear(self):
        self.hist.clear()

    def _reject(self, why, dv, part="", dist=-1.0, diam=0.0, active=False):
        """Write down a speed change that was thrown away (once per about 3 frames and reason)."""
        n, W = len(self.hist), self.W
        h = self.hist[max(0, n - W)]
        if h["i"] - self._last_rej[0] < 3 and why == self._last_rej[1]:
            return
        self._last_rej = (h["i"], why)
        self.rejected.append({"frame": h["i"], "why": why, "dv": dv, "part": part, "dist_px": dist, "diam_px": diam,
                              "active": active, "ball": h["pos"].copy(), "pose": h["kps"] is not None})

    def _fill(self, pg):
        """Replace the guessed positions of one gap by the gravity path between its two seen ends."""
        for r in self.hist:
            if pg["fj"] < r["i"] < pg["fe"]:
                t = (r["i"] - pg["fj"]) * self.dt
                r["pos"] = pg["pa"] + pg["va"] * t + np.array([0.0, 0.5 * pg["g"] * t * t])

    def _backfill(self, px_per_m):
        """After 2-10 unseen frames the filter's guesses are often wrong, which spoils the next touch. So when the ball
        is seen again, replace the guesses by the gravity path between the last and first seen position, but only if one
        path really fits: (1) the speed before the gap fits -> fill now; (2) if not, wait for 3 seen frames after the
        gap: if they fit, fill; if not, a touch happened inside the gap -> leave it so the touch is found."""
        h = self.hist
        pg = self.pending
        if pg is not None:                                     # a gap is waiting for its decision
            post = [r for r in h if r["i"] >= pg["fe"]]
            if len(h) and h[-1]["i"] - pg["fe"] > 14:
                self.pending = None
            elif len(post) >= 3 and all(r["m"] for r in post[:3]):
                vp = _fit(np.array([r["pos"] for r in post[:3]]), self.dt, pg["g"])[0]
                T = (pg["fe"] - pg["fj"]) * self.dt
                v_in = pg["va"] + np.array([0.0, pg["g"]]) * T               # speed at the end of the gap on the straight path
                if float(np.linalg.norm(vp - v_in)) / pg["ppm"] <= self.POST_FIT:
                    self._fill(pg)
                self.pending = None
            elif len(post) >= 3:
                self.pending = None
        if not px_per_m or len(h) < 4 or not h[-1]["m"] or h[-2]["m"]:
            return
        j = len(h) - 2
        while j >= 0 and not h[j]["m"]:
            j -= 1
        gap = len(h) - 2 - j
        if j < 0 or gap < 2 or gap > 10:
            return
        T = (h[-1]["i"] - h[j]["i"]) * self.dt
        pa, pb, g = h[j]["pos"], h[-1]["pos"], G * px_per_m
        va = (pb - pa - np.array([0.0, 0.5 * g * T * T])) / T
        gp = {"fj": h[j]["i"], "fe": h[-1]["i"], "pa": pa.copy(), "va": va, "g": g, "ppm": px_per_m}
        pre = []
        q = j
        while q >= 0 and h[q]["m"] and len(pre) < 4:
            pre.append(h[q]["pos"])
            q -= 1
        if len(pre) >= 3 and (self.last >= h[j]["i"] - 4):                  # a touch inside the 'before' frames: speed not clean
            pre = []
        if len(pre) >= 3:                                       # (with fewer seen frames the speed is unknown: just fill)
            v0 = _fit(np.array(pre[::-1]), self.dt, g)[0]
            v_out = v0 + np.array([0.0, g]) * ((len(pre) - 1) * self.dt)    # speed at the last seen frame
            if float(np.linalg.norm(va - v_out)) / px_per_m > self.dv_thresh:
                self.pending = gp                               # does not fit: decide after 3 more seen frames
                return
        self._fill(gp)

    def push(self, frame_i, pos, kps, kconf, diam, px_per_m, measured=True):
        """Add one tracked ball position. Returns a touch event dict or None."""
        self.hist.append({"i": frame_i, "pos": np.array(pos, float), "kps": kps, "kconf": kconf, "m": bool(measured)})
        self._backfill(px_per_m)
        W, n = self.W, len(self.hist)
        if n < 2 * W or not px_per_m:
            return None
        in_cooldown = frame_i - self.last < self.cool
        arr = np.array([h["pos"] for h in list(self.hist)[n - 2 * W:]])
        g = G * px_per_m
        vb, rb, pb = _fit(arr[:W], self.dt, g)
        va, ra, pa = _fit(arr[W:], self.dt, g)
        v_exp = vb + np.array([0.0, g]) * (W * self.dt)      # where the velocity should be if nothing hit the ball
        dv = float(np.linalg.norm(va - v_exp)) / px_per_m    # m/s
        if dv < self.dv_thresh:
            return None                                      # no speed change: the ball just flies
        # From here on a real speed change was seen. If we throw it away, we write down why (see self.rejected).
        if in_cooldown:
            self._reject("too soon after the last touch", dv, diam=diam)
            return None
        if dv > self.dv_max:                                 # physically impossible (a tracking glitch)
            self.glitch.append(self.hist[max(0, n - W)]["i"])
            self._reject("impossible speed (tracking glitch)", dv, diam=diam)
            return None
        if max(rb, ra) > self.rms_frac * diam:               # one of the windows is not a clean flight
            self._reject("ball path before/after not clean (missed or jumping detections)", dv, diam=diam)
            return None
        # exact contact: the moment where the path before and the path after the touch meet
        grav = np.array([0.0, 0.5 * g])
        best_s, best_gap, contact = None, 1e18, None
        for s in np.linspace((W - 2) * self.dt, (W + 1) * self.dt, 31):
            before = pb + vb * s + grav * s * s
            tt = s - W * self.dt
            after = pa + va * tt + grav * tt * tt
            gap = float(np.linalg.norm(before - after))
            if gap < best_gap:
                best_s, best_gap, contact = s, gap, (before + after) / 2
        hl = list(self.hist)
        k = int(np.clip(round(best_s / self.dt), 0, 2 * W - 1)) + (n - 2 * W)
        coasted = sum(h["m"] for h in hl[n - 2 * W:]) < 0.6 * 2 * W    # most of these frames were guessed, not seen
        motion = capsule_motion(hl, k, self.allow_arms)
        r0 = classify_contact(contact, hl[k]["kps"], hl[k]["kconf"], self.allow_arms, motion, diam)
        common = {"dv": dv, "speed_after": float(np.linalg.norm(va)) / px_per_m,
                  "vy_before": float(v_exp[1]), "vy_after": float(va[1])}
        if r0 is None:                                       # no skeleton (person turned away): physics still says 'touch'
            self.last = frame_i
            return {"frame": hl[k]["i"], "part": "unknown", "dist_px": 0.0, "sure": False,
                    "ball": np.array(contact, float), "seg": (contact, contact), **common}
        far = False
        if r0[1] > (ACTIVE_REACH if r0[5] else self.reach) * diam:
            # a strong speed change only a bit too far from the (often wrong) raised-leg skeleton is kept, as 'unsure'
            if dv >= FAR_DV and r0[1] <= FAR_REACH * diam:
                far = True
            else:
                self._reject("nobody near the ball at contact", dv, r0[2], r0[1], diam, r0[5])
                return None                                      # impulse but nobody near at the exact contact: wall, ground or a bounce
        # the label comes from the exact contact point only (searching nearby frames turned thigh touches into 'head')
        if any(abs(hl[k]["i"] - gf) <= max(2, int(0.15 * self.fps)) for gf in self.glitch):
            self._reject("next to a tracking glitch (the filter followed a wrong detection)", dv, r0[2], r0[1], diam, r0[5])
            return None
        best = (r0[4], k, np.array(contact, float), r0)
        _, jj, cand, (name, d, p0, p1, _s, _act) = best
        if name == "chest":
            side = lifted_leg(hl, k)
            if side:                                          # raised leg -> thigh, not chest
                name = f"{side} thigh"
                far = True                                    # and never 'sure'
        self.last = frame_i
        return {"frame": hl[jj]["i"], "part": name, "dist_px": d, "sure": (d <= SURE_FRAC * diam) and not coasted and not far,
                "ball": cand.copy(), "seg": (p0, p1), **common}
