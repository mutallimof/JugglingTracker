"""Ball tracking: three independent estimates of where the ball is, and their combination.

  BallTracker : Kalman filter that knows gravity (smooth path, fills short gaps, ignores other round objects)
  PhysicsBall : one gravity curve fitted through the last few detections (no filter)
  FusedBall   : combines YOLO + Kalman + physics, each with its own uncertainty (for display, not used for touches)
"""
import math
import numpy as np

G = 9.81            # gravity, m/s^2
BALL_D = 0.22       # diameter of a size-5 football, m


class BallTracker:
    def __init__(self, fps, max_lost_s=0.6):
        self.dt = 1.0 / fps
        self.max_lost = max(2, round(max_lost_s * fps))
        self.x = None            # state [x, y, vx, vy] in pixels and pixels/second
        self.P = None
        self.lost = 0
        self.rejected = 0
        self.diam = None         # smoothed ball diameter in pixels
        self.last_det = None     # the detection used in the last step (cx, cy, diameter, confidence) or None

    @property
    def px_per_m(self):
        return None if self.diam is None else self.diam / BALL_D

    def _predict(self):
        dt, g = self.dt, G * (self.px_per_m or 0.0)          # gravity in px/s^2 (image y points down)
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.x = F @ self.x + np.array([0, 0.5 * g * dt * dt, 0, g * dt])
        q = (20.0 * (self.px_per_m or 100.0)) ** 2           # allow touches (accelerations up to ~20 m/s^2)
        blk = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = blk
        Q[np.ix_([1, 3], [1, 3])] = blk
        self.P = F @ self.P @ F.T + Q

    def _update(self, cx, cy):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        R = np.eye(2) * 2.5 ** 2
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.array([cx, cy]) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P

    def _choose(self, dets):
        """Pick the detection that fits the track best (so a second round object does not steal it)."""
        if not dets:
            return None
        if self.x is None:
            return max(dets, key=lambda d: d[3])
        gate = max((3 + self.lost) * (self.diam or 20), 100)     # about 3 ball widths per frame, more after missed frames
        near = [d for d in dets if math.hypot(d[0] - self.x[0], d[1] - self.x[1]) < gate]
        if near:
            self.rejected = 0
            return min(near, key=lambda d: math.hypot(d[0] - self.x[0], d[1] - self.x[1]))
        self.rejected += 1
        if self.rejected >= 3:                                # the track was wrong: jump to the best detection
            self.x, self.rejected = None, 0
            return max(dets, key=lambda d: d[3])
        return None

    def step(self, dets):
        """dets: list of (cx, cy, diameter_px, confidence). Returns (position or None, measured)."""
        if self.x is not None:
            self._predict()
        det = self._choose(dets)
        self.last_det = det
        measured = False
        if det is not None:
            cx, cy, d, _ = det
            if self.x is None:
                self.x = np.array([cx, cy, 0.0, 0.0])
                self.P = np.diag([25.0, 25.0, 4e5, 4e5])
                self.diam = d if self.diam is None else self.diam
            else:
                self._update(cx, cy)
                self.diam = 0.85 * self.diam + 0.15 * d
            self.lost, measured = 0, True
        elif self.x is not None:
            self.lost += 1
            if self.lost > self.max_lost:
                self.x = None
        if self.x is None:
            return None, False
        return (float(self.x[0]), float(self.x[1])), measured


class PhysicsBall:
    """Fit ONE ballistic path (straight line in x, gravity in y) through the last few detections.
    A detection far from the path means a touch (or a wrong detection): the old points are dropped and a new path starts."""
    def __init__(self, fps, window_s=0.25, max_lost_s=0.6):
        self.dt = 1.0 / fps
        self.win = max(4, round(window_s * fps))
        self.max_lost = max(2, round(max_lost_s * fps))
        self.buf, self.lost = [], 0                       # buf = [(frame, x, y)]
        self.rms, self.npts = 0.0, 0

    def _eval(self, i, g):
        f = np.array([b[0] for b in self.buf], float)
        t = (f - f[0]) * self.dt
        A = np.stack([np.ones(len(t)), t], 1)
        cx = np.linalg.lstsq(A, np.array([b[1] for b in self.buf]), rcond=None)[0]
        cy = np.linalg.lstsq(A, np.array([b[2] for b in self.buf]) - 0.5 * g * t ** 2, rcond=None)[0]
        ti = (i - f[0]) * self.dt
        tt = (f - f[0]) * self.dt                     # residual of the fit = uncertainty of this source (used by FusedBall)
        rx = np.array([b[1] for b in self.buf]) - (cx[0] + cx[1] * tt)
        ry = np.array([b[2] for b in self.buf]) - (cy[0] + cy[1] * tt + 0.5 * g * tt ** 2)
        self.rms = float(np.sqrt(np.mean(rx ** 2 + ry ** 2)))
        self.npts = len(self.buf)
        return np.array([cx[0] + cx[1] * ti, cy[0] + cy[1] * ti + 0.5 * g * ti ** 2])

    def step(self, i, det, diam, px_per_m):
        """det = (cx, cy, d, conf) or None. Returns (x, y) or None."""
        g = G * (px_per_m or 0.0)
        if det is not None:
            self.lost = 0
            if len(self.buf) >= 4 and diam:
                if np.linalg.norm(self._eval(i, g) - np.array(det[:2])) > 0.8 * diam:
                    self.buf = []                           # the path broke: a touch (or a wrong detection)
            self.buf.append((i, float(det[0]), float(det[1])))
            self.buf = [b for b in self.buf if b[0] > i - self.win]
        else:
            self.lost += 1
            if self.lost > self.max_lost:
                self.buf = []
        if len(self.buf) >= 3:
            p = self._eval(i, g)
            return float(p[0]), float(p[1])
        if det is not None:
            return float(det[0]), float(det[1])
        return None


class FusedBall:
    """One ball position from three sources, each a Gaussian (mean + sigma in pixels):
        YOLO    : sigma grows with ball size, shrinks with confidence (absent when YOLO missed the ball)
        Kalman  : sigma from its covariance P (grows by itself while the ball is hidden)
        Physics : sigma from the residual of the gravity fit (grows with missed frames)
    The sources share the same detections, so they are not independent. Covariance intersection is the safe way to
    combine them: weights proportional to precision 1/sigma^2, summing to 1."""
    def step(self, det, kal_pos, kal_P, phys_pos, phys, diam, lost):
        d = diam or 60.0
        src = {}
        if det is not None:
            src["yolo"] = (np.array(det[:2], float), max(2.0, 0.06 * d) / max(0.35, float(det[3])) ** 0.5)
        if kal_pos is not None and kal_P is not None:
            src["kalman"] = (np.array(kal_pos, float), max(1.5, float(np.sqrt(0.5 * (kal_P[0, 0] + kal_P[1, 1])))))
        if phys_pos is not None and phys.npts >= 3:
            src["physics"] = (np.array(phys_pos, float),
                              float(np.hypot(phys.rms, 0.04 * d)) * (1.0 + 0.5 * lost))
        if not src:
            self.sources, self.fused, self.sigma, self.share = {}, None, None, {}
            return None, None
        # consensus check: drop a source that disagrees with the others by more than ~3 sigma (wrong detection, lagging filter, ...)
        keep = dict(src)
        for _ in range(2):
            if len(keep) < 2:
                break
            pr = {k: 1.0 / v[1] ** 2 for k, v in keep.items()}
            m = sum(pr[k] * keep[k][0] for k in keep) / sum(pr.values())
            far = {k for k in keep if np.linalg.norm(keep[k][0] - m) > 3.0 * keep[k][1] + 0.25 * d}
            if not far or len(far) == len(keep):
                break
            worst = max(far, key=lambda k: np.linalg.norm(keep[k][0] - m) / keep[k][1])
            keep.pop(worst)
        src = keep
        prec = {k: 1.0 / v[1] ** 2 for k, v in src.items()}
        tot = sum(prec.values())
        w = {k: p / tot for k, p in prec.items()}                       # covariance-intersection weights
        den = sum(w[k] * prec[k] for k in src)
        mean = sum(w[k] * prec[k] * src[k][0] for k in src) / den
        self.sources, self.fused, self.sigma, self.share = src, mean, float(np.sqrt(1.0 / den)), w
        return (float(mean[0]), float(mean[1])), self.sigma
