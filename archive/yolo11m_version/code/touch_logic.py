"""touch_logic.py: the brain of the football tracker. Numpy only, no AI model inside (so test_logic.py can test it).

What is in here, from top to bottom:
  BallTracker  : Kalman filter that knows gravity. Smooth ball path, fills short gaps, ignores wrong round objects.
  PhysicsBall  : second opinion for the ball: one gravity curve fitted through the last few detections (no filter).
  PoseSmoother : fixes the skeleton: swaps left/right back when the AI flips them, optional smoothing (--smooth).
  toe_points   : ESTIMATED toe for each foot (the AI model has no toe point).
  body_capsules / classify_contact : the body as simple shapes (thigh, shin, foot zone, head, chest) and
                 "which shape is the ball closest to?".
  TouchDetector: a touch = the ball's velocity changes by more than gravity can explain (an impulse).
                 The body part is the closest shape at the exact contact moment. Guards: impacts above 20 m/s are
                 ignored, contact must be near a body part, touches built from guessed frames are marked unsure,
                 touches with no skeleton are kept as 'unknown'.
"""
import math
from collections import deque
import numpy as np

G = 9.81            # m/s^2
SURE_FRAC = 0.5    # a touch is 'sure' when the ball is closer than 0.5 ball diameters to the body
BALL_D = 0.22       # m, size 5 football


# ------------------------------------------------------------------ ball tracker (Kalman + gravity)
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


# ------------------------------------------------------------------ pure physics ball (no filter)
class PhysicsBall:
    """Pure physics: fit ONE ballistic path (straight line in x, gravity in y) through the last few detections.
    It has no noise model like the Kalman filter. When a new detection is far from the path (a touch changed the
    flight), the old points are thrown away and a new path starts."""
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
        # residual of the fit = how much the path disagrees with its own points (used as the uncertainty by FusedBall)
        tt = (f - f[0]) * self.dt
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


# ------------------------------------------------------------------ fusion of YOLO + Kalman + physics
class FusedBall:
    """One ball position from three sources, each with its own uncertainty (a Gaussian: mean + sigma in pixels).
        YOLO    : sigma grows with ball size and shrinks with detection confidence (absent when YOLO missed the ball)
        Kalman  : sigma from its own covariance matrix P (grows by itself while the ball is hidden)
        Physics : sigma from the residual of the ballistic fit (+ a small floor, grows with missed frames)
    The sources are NOT independent (Kalman and physics are both built from the YOLO detections), so plain
    inverse-variance weighting would be over-confident. Covariance intersection is the safe rule for that case:
        1/sigma_f^2 = sum(w_i / sigma_i^2),  mean_f = sigma_f^2 * sum(w_i * mean_i / sigma_i^2),  sum(w_i) = 1
    with w_i proportional to the precision 1/sigma_i^2 (the sharper a source, the more it counts)."""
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
        # consensus check: a source that disagrees with the others by more than ~3 sigma is wrong at this moment
        # (a wrong YOLO detection, a Kalman filter that lags behind a touch, a physics path that is already broken)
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


# ------------------------------------------------------------------ skeleton helpers
# COCO keypoint numbers: 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists,
#                        11/12 hips, 13/14 knees, 15/16 ankles   (odd = left, even = right)
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


class PoseSmoother:
    """Two small fixes for the skeleton from the AI model.
    1) left/right flip fix: when the person turns, the model sometimes swaps ALL left and right joints in one frame.
       If swapping them back fits the previous frame much better, we swap them back.
    2) optional smoothing (smooth=True): a 'one euro' filter. It smooths slow joints a lot (less jitter) and
       fast joints only a little (so a quick kick is not delayed)."""
    def __init__(self, fps, smooth=False, min_cutoff=2.5, beta=0.03):
        self.dt, self.smooth = 1.0 / fps, smooth
        self.min_cutoff, self.beta = min_cutoff, beta
        self.prev = None                              # last output skeleton (17 x 2)
        self.prev_ok = np.zeros(17, bool)             # which joints were reliable in the last frame
        self.xh = np.zeros((17, 2))                   # filtered positions
        self.dxh = np.zeros((17, 2))                  # filtered velocities
        self.age = np.full(17, 99)                    # frames since the joint was last reliable
        self.flips = 0                                # how many times we swapped left/right (for the report)

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def step(self, kps, kconf, thr=0.3):
        if kps is None:
            return None, None
        k, c = np.array(kps, float).copy(), np.array(kconf, float).copy()
        if self.prev is not None:                     # ---- 1. flip fix
            same, swap, n = 0.0, 0.0, 0                # how well 'as is' and 'swapped' fit the previous frame
            for l, r in PAIRS:
                if min(c[l], c[r]) > thr and self.prev_ok[l] and self.prev_ok[r]:
                    same += np.linalg.norm(k[l] - self.prev[l]) + np.linalg.norm(k[r] - self.prev[r])
                    swap += np.linalg.norm(k[l] - self.prev[r]) + np.linalg.norm(k[r] - self.prev[l])
                    n += 1
            if n >= 3 and swap < 0.6 * same:
                for l, r in PAIRS:
                    k[[l, r]] = k[[r, l]]
                    c[[l, r]] = c[[r, l]]
                self.flips += 1
        ok = c > thr
        if self.smooth:                               # ---- 2. smoothing
            for i in range(17):
                if not ok[i]:
                    self.age[i] += 1
                    continue
                if self.age[i] > 5:                   # joint was lost for a while: restart the filter here
                    self.xh[i], self.dxh[i], self.age[i] = k[i], 0.0, 0
                    continue
                dx = (k[i] - self.xh[i]) / self.dt
                self.dxh[i] += self._alpha(1.0, self.dt) * (dx - self.dxh[i])
                cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dxh[i]))
                self.xh[i] += self._alpha(cutoff, self.dt) * (k[i] - self.xh[i])
                k[i], self.age[i] = self.xh[i], 0
        else:
            self.age = np.where(ok, 0, self.age + 1)
        self.prev, self.prev_ok = k.copy(), ok
        return k, c


def toe_points(kps, kconf, thr=0.3):
    """ESTIMATED toe for each foot. The AI model has no toe point (the foot ends at the ankle), so we guess:
    the toe is a bit in front of the ankle, in the direction the person faces (nose vs shoulders).
    If the person faces the camera or away, we just continue the shin. Returns {'left': (ankle, toe), ...}."""
    out = {}
    if kps is None:
        return out
    P = lambda i: np.asarray(kps[i], float) if kconf[i] > thr else None
    sh = [P(5), P(6)]
    hp = [P(11), P(12)]
    if any(v is None for v in sh + hp):
        return out
    scale = float(np.linalg.norm((sh[0] + sh[1]) / 2 - (hp[0] + hp[1]) / 2))
    nose = P(0)
    face = 0.0
    if nose is not None:
        dx = nose[0] - (sh[0][0] + sh[1][0]) / 2
        face = 0.0 if abs(dx) < 0.08 * scale else math.copysign(1.0, dx)    # +1 = faces right in the picture, -1 = left
    for side, (kn, an) in (("left", (13, 15)), ("right", (14, 16))):
        k, a = P(kn), P(an)
        if k is None or a is None:
            continue
        if len(kps) >= 23:                                   # v9: a real toe point exists, no guessing
            off = 0 if side == "left" else 1
            real = [t for t in (P(17 + off), P(19 + off)) if t is not None]
            if real:
                out[side] = (a, np.mean(real, axis=0))
                continue
        shin = a - k
        shin_len = float(np.linalg.norm(shin)) or 1.0
        if face != 0.0:
            toe = a + np.array([face * 0.45 * shin_len, 0.10 * shin_len])
        else:
            toe = a + 0.30 * shin
        out[side] = (a, toe)
    return out


# ------------------------------------------------------------------ body capsules
def body_capsules(kps, kconf, thr=0.3, allow_arms=False):
    """Body parts as capsules: (name_near_start, name_near_end, split_t, p0, p1, radius_px, bias_px).
    bias = a handicap in pixels: a part with a bias only wins when it is clearly closer than the others.
    Arms and hands are left out by default: in juggling the ball is (almost) never played with the arms,
    but the arms hang right next to the thigh and would steal its touches in a 2D video."""
    if kps is None:
        return []
    P = lambda i: np.asarray(kps[i], float) if kconf[i] > thr else None
    shl, shr, hpl, hpr = P(5), P(6), P(11), P(12)
    if shl is not None and shr is not None and hpl is not None and hpr is not None:
        scale = float(np.linalg.norm((shl + shr) / 2 - (hpl + hpr) / 2))
    elif shl is not None and shr is not None:
        scale = 1.4 * float(np.linalg.norm(shl - shr))
    else:
        return []
    if scale < 20:
        return []
    caps = []
    for side, (sh, el, wr, hp, kn, an) in (("left", (5, 7, 9, 11, 13, 15)), ("right", (6, 8, 10, 12, 14, 16))):
        s, e, w, h, k, a = P(sh), P(el), P(wr), P(hp), P(kn), P(an)
        if h is not None and k is not None:                 # thigh first: on a tie the thigh/knee wins over the shin
            # v8: a clearly lifted leg (its ankle is far higher than the other ankle) is the leg that plays the ball,
            # so its thigh gets a bonus against the chest that stands behind it in the 2D picture
            oa = P(15 if side == "right" else 16)
            raised = a is not None and oa is not None and (oa[1] - a[1]) > 0.35 * scale
            caps.append((f"{side} thigh", f"{side} knee", 0.75, h, k, 0.16 * scale, -0.45 * scale if raised else 0.0))
        if k is not None and a is not None:
            shin = float(np.linalg.norm(a - k))
            toe = heel = None
            if len(kps) >= 23:                              # v9: real toe and heel points (RTMPose), rows 17..22
                off = 0 if side == "left" else 1
                toes = [t for t in (P(17 + off), P(19 + off)) if t is not None]
                toe = np.mean(toes, axis=0) if toes else None
                heel = P(21 + off)
            if toe is not None:                             # the foot = heel -> toe, a real boot-shaped zone
                caps.append((f"{side} foot", f"{side} foot", 1.0, heel if heel is not None else a, toe, 0.32 * shin, 0.0))
            else:
                # the foot: a big zone around the ankle (the ankle joint is not where the ball hits the boot)
                caps.append((f"{side} foot", f"{side} foot", 1.0, a, a + 0.3 * (a - k), 0.45 * shin, 0.0))
            caps.append((f"{side} shin", f"{side} shin", 1.0, k + 0.25 * (a - k), a, 0.10 * scale, 0.0))
        if allow_arms:
            if s is not None and e is not None:
                caps.append((f"{side} arm", f"{side} arm", 1.0, s, e, 0.10 * scale, 0.0))
            if e is not None and w is not None:
                caps.append((f"{side} arm", f"{side} hand", 0.8, e, w + 0.25 * (w - e), 0.10 * scale, 0.0))
    face = [np.asarray(kps[i], float) for i in range(5) if kconf[i] > thr]
    if face:
        c = np.mean(face, axis=0)
        caps.append(("head", "head", 1.0, c, c, 0.22 * scale, 0.0))
    if shl is not None and shr is not None and hpl is not None and hpr is not None:
        # chest: a handicap, because the raised thigh overlaps the chest in a 2D picture
        caps.append(("chest", "chest", 1.0, (shl + shr) / 2, (hpl + hpr) / 2, 0.18 * scale, 0.15 * scale))
    return caps


ACTIVE_FRAC = 0.30     # a leg zone is 'active' when its ends move more than 0.3 ball widths per frame around the contact
ACTIVE_BONUS = 0.5     # an active leg zone gets a bonus of 0.5 ball widths: the part that MOVES into the ball is the one that hit it
FAR_REACH = 1.9       # v7: strong impulses up to 1.9 ball widths from a body part are kept as "unsure"
FAR_DV = 4.0          # ... only if the speed change is at least this many m/s
ACTIVE_REACH = 1.8     # an active leg may touch a ball that is up to 1.8 ball widths away from its (2D, often wrong) zone
LEG_WORDS = ("thigh", "knee", "shin", "foot")


def capsule_motion(hl, k, allow_arms=False, span=2):
    """How fast each body zone moves around frame k (pixels per frame, the faster end of the zone).
    hl = list of frame records with 'kps' and 'kconf'. A kicking or lifting leg moves a lot; head and chest hardly."""
    a, b = max(0, k - span), min(len(hl) - 1, k + span)
    if b <= a or hl[a]["kps"] is None or hl[b]["kps"] is None:
        return {}
    ca = {c[0]: (c[3], c[4]) for c in body_capsules(hl[a]["kps"], hl[a]["kconf"], allow_arms=allow_arms)}
    cb = {c[0]: (c[3], c[4]) for c in body_capsules(hl[b]["kps"], hl[b]["kconf"], allow_arms=allow_arms)}
    return {n: max(float(np.linalg.norm(cb[n][0] - ca[n][0])), float(np.linalg.norm(cb[n][1] - ca[n][1]))) / (b - a)
            for n in ca if n in cb}


def classify_contact(ball, kps, kconf, allow_arms=False, motion=None, diam=None):
    """Which body part is the ball touching?
    -> (name, distance_px beyond the body surface, capsule p0, p1, score, active) or None if there is no skeleton.
    score = distance + handicap. With motion (from capsule_motion) a leg zone that is moving gets a bonus, so a
    raised thigh wins against the head or chest that merely stand behind the ball in the 2D picture."""
    best = None
    b = np.asarray(ball, float)
    for lo, hi, split, p0, p1, r, bias in body_capsules(kps, kconf, allow_arms=allow_arms):
        v = p1 - p0
        L2 = float(v @ v)
        t = 0.0 if L2 < 1e-9 else float(np.clip(((b - p0) @ v) / L2, 0, 1))
        d = max(0.0, float(np.linalg.norm(b - (p0 + t * v))) - r)
        name = lo if t <= split else hi
        active = bool(motion and diam and any(w in lo for w in LEG_WORDS) and motion.get(lo, 0.0) >= ACTIVE_FRAC * diam)
        score = d + bias - (ACTIVE_BONUS * diam if active else 0.0)
        if best is None or score < best[0]:
            best = (score, d, name, p0, p1, active)
    return None if best is None else (best[2], best[1], best[3], best[4], best[0], best[5])


# ------------------------------------------------------------------ touch detection (impulse = physics)
def _fit(pts, dt, g_px):
    """Fit a ballistic path (x linear, y quadratic with known gravity) -> velocity and position at the first sample, rms error."""
    n = len(pts)
    t = np.arange(n) * dt
    A = np.stack([np.ones(n), t], 1)
    cx = np.linalg.lstsq(A, pts[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(A, pts[:, 1] - 0.5 * g_px * t ** 2, rcond=None)[0]
    pred = np.stack([A @ cx, A @ cy + 0.5 * g_px * t ** 2], 1)
    rms = float(np.sqrt(np.mean(np.sum((pred - pts) ** 2, 1))))
    return np.array([cx[1], cy[1]]), rms, np.array([cx[0], cy[0]])


def lifted_leg(hl, k, span=2):
    """Which leg is clearly lifted around frame k? ('left' / 'right' / None).
    A foot counts as lifted when its ankle is higher than the other ankle by more than 0.25 body lengths (shoulder-hip).
    In a front view the thigh of a raised leg points at the camera, so the 2D skeleton cannot show it near the ball;
    but a chest touch with one foot off the ground is very unlikely, the raised leg is the one that played the ball."""
    best = (0.0, None)
    for i in range(max(0, k - span), min(len(hl), k + span + 1)):
        kp, kc = hl[i]["kps"], hl[i]["kconf"]
        if kp is None or min(kc[5], kc[6], kc[11], kc[12], kc[15], kc[16]) < 0.3:
            continue
        scale = float(np.linalg.norm((np.asarray(kp[5]) + np.asarray(kp[6])) / 2 - (np.asarray(kp[11]) + np.asarray(kp[12])) / 2))
        if scale < 20:
            continue
        dl = (kp[15][1] - kp[16][1]) / scale        # >0: right ankle is higher (smaller y) than the left one
        if abs(dl) > best[0]:
            best = (abs(dl), "right" if dl > 0 else "left")
    return best[1] if best[0] > 0.25 else None


class TouchDetector:
    def __init__(self, fps, dv_thresh=2.0, reach=1.0, rms_frac=0.2, allow_arms=False, dv_max=20.0):
        self.fps, self.dt = fps, 1.0 / fps
        self.W = max(3, round(0.12 * fps))                  # frames before / after the contact used for the fit
        self.cool = max(2, round(0.25 * fps))               # minimum frames between two touches (0.25 s)
        self.dv_thresh, self.reach, self.rms_frac, self.allow_arms, self.dv_max = dv_thresh, reach, rms_frac, allow_arms, dv_max
        self.hist = deque(maxlen=2 * self.W + 8)
        self.last = -10 ** 9
        self.rejected = []                                  # speed changes that were NOT counted, and why (tracker.py --debug writes them)
        self._last_rej = (-10 ** 9, "")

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

    def push(self, frame_i, pos, kps, kconf, diam, px_per_m, measured=True):
        """Add one tracked ball position. Returns a touch event dict or None."""
        self.hist.append({"i": frame_i, "pos": np.array(pos, float), "kps": kps, "kconf": kconf, "m": bool(measured)})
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
        # v5: do not trust one frame. Look at the frames around the contact (+-0.1 s) and label from the one
        # where the ball is closest to a body part (each frame uses its own skeleton).
        coasted = sum(h["m"] for h in hl[n - 2 * W:]) < 0.6 * 2 * W    # most of these frames were guessed, not seen
        motion = capsule_motion(hl, k, self.allow_arms)
        r0 = classify_contact(contact, hl[k]["kps"], hl[k]["kconf"], self.allow_arms, motion, diam)
        common = {"dv": dv, "speed_after": float(np.linalg.norm(va)) / px_per_m,
                  "vy_before": float(v_exp[1]), "vy_after": float(va[1])}
        if r0 is None:                                       # no skeleton at all (person turned away / lost): the physics still says "touch"
            self.last = frame_i
            return {"frame": hl[k]["i"], "part": "unknown", "dist_px": 0.0, "sure": False,
                    "ball": np.array(contact, float), "seg": (contact, contact), **common}
        far = False
        if r0[1] > (ACTIVE_REACH if r0[5] else self.reach) * diam:
            # v7: a strong speed change that is only a bit too far from the (often wrong) raised-leg skeleton is kept,
            # but always as 'unsure' (the 2D skeleton of a high thigh/knee is often off by a ball width or more)
            if dv >= FAR_DV and r0[1] <= FAR_REACH * diam:
                far = True
            else:
                self._reject("nobody near the ball at contact", dv, r0[2], r0[1], diam, r0[5])
                return None                                      # impulse but nobody near at the exact contact: wall, ground or a bounce
        # The label comes from the exact contact point (where the paths before and after the touch meet).
        # (v5 tried searching the frames around it for a closer body part. On your video that turned two thigh touches
        #  into "head", because after a touch the ball flies away toward the head. So it was removed.)
        best = (r0[4], k, np.array(contact, float), r0)
        _, jj, cand, (name, d, p0, p1, _s, _act) = best
        if name == "chest":
            side = lifted_leg(hl, k)
            if side:                                          # v9: raised leg -> thigh, not chest
                name = f"{side} thigh"
                far = True                                    # and never 'sure'
        self.last = frame_i
        return {"frame": hl[jj]["i"], "part": name, "dist_px": d, "sure": (d <= SURE_FRAC * diam) and not coasted and not far,
                "ball": cand.copy(), "seg": (p0, p1), **common}
