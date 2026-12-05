"""The body: skeleton clean-up, body zones, and "which zone is the ball touching?".

  PoseSmoother      : swaps left/right back when the pose model flips them, optional smoothing
  toe_points        : toe for each foot (real toe from RTMPose, else estimated)
  body_capsules     : the body as simple shapes (thigh, shin, foot, head, chest)
  capsule_motion    : how fast each zone moves around a frame
  classify_contact  : the zone closest to the ball at the moment of contact
  lifted_leg        : which leg is clearly raised (used to tell a raised thigh from the chest)
Keypoints are COCO-17 (0 nose, 5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles; odd = left). RTMPose adds 6 foot rows (17-22).
"""
import math
import numpy as np

# left/right joint pairs (used to swap them back after a flip)
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


class PoseSmoother:
    """Two small fixes for the pose model output.
    1) left/right flip: when the person turns, the model sometimes swaps ALL left and right joints in one frame.
       If swapping them back fits the previous frame much better, swap them back.
    2) optional smoothing (smooth=True): a one-euro filter (slow joints smoothed a lot, fast joints hardly)."""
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
    """Toe for each foot -> {'left': (ankle, toe), 'right': ...}. Uses the real toe from RTMPose when there is one;
    otherwise a guess: a bit in front of the ankle in the facing direction (nose vs shoulders), or the shin's line if facing the camera."""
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
        if len(kps) >= 23:                                   # real toe point (RTMPose): no guessing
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


def body_capsules(kps, kconf, thr=0.3, allow_arms=False):
    """Body zones as capsules: (name_near_start, name_near_end, split_t, p0, p1, radius_px, bias_px).
    bias = handicap in pixels (negative = bonus). Arms are off by default: they hang next to the thigh and would steal its touches."""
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
            # a clearly lifted leg (ankle far above the other ankle) plays the ball: its thigh gets a bonus against the chest behind it
            oa = P(15 if side == "right" else 16)
            raised = a is not None and oa is not None and (oa[1] - a[1]) > 0.35 * scale
            caps.append((f"{side} thigh", f"{side} knee", 0.75, h, k, 0.16 * scale, -0.45 * scale if raised else 0.0))
        if k is not None and a is not None:
            shin = float(np.linalg.norm(a - k))
            toe = heel = None
            if len(kps) >= 23:                              # real toe and heel points (RTMPose rows 17-22)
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


ACTIVE_FRAC = 0.30     # a leg zone is 'active' when its ends move more than 0.3 ball widths per frame
ACTIVE_BONUS = 0.5     # an active zone gets a bonus of 0.5 ball widths: the part that MOVES into the ball hit it
FAR_REACH = 1.9        # strong impulses up to 1.9 ball widths from a body part are kept, but as 'unsure'
FAR_DV = 4.0           # ... only if the speed change is at least this many m/s
ACTIVE_REACH = 1.8     # an active leg may touch a ball up to 1.8 ball widths away from its (often wrong) 2D zone
LEG_WORDS = ("thigh", "knee", "shin", "foot")


def capsule_motion(hl, k, allow_arms=False, span=2):
    """How fast each body zone moves around frame k (pixels per frame, faster end). hl = frame records with 'kps' and 'kconf'."""
    a, b = max(0, k - span), min(len(hl) - 1, k + span)
    if b <= a or hl[a]["kps"] is None or hl[b]["kps"] is None:
        return {}
    ca = {c[0]: (c[3], c[4]) for c in body_capsules(hl[a]["kps"], hl[a]["kconf"], allow_arms=allow_arms)}
    cb = {c[0]: (c[3], c[4]) for c in body_capsules(hl[b]["kps"], hl[b]["kconf"], allow_arms=allow_arms)}
    return {n: max(float(np.linalg.norm(cb[n][0] - ca[n][0])), float(np.linalg.norm(cb[n][1] - ca[n][1]))) / (b - a)
            for n in ca if n in cb}


def classify_contact(ball, kps, kconf, allow_arms=False, motion=None, diam=None):
    """Which body part is the ball touching? -> (name, distance_px beyond the surface, p0, p1, score, active) or None without a skeleton.
    score = distance + handicap; a moving leg zone gets a bonus, so a raised thigh beats the head or chest standing behind the ball."""
    cands = []                                           # (score, distance, name, p0, p1, active, leg zone name)
    b = np.asarray(ball, float)
    for lo, hi, split, p0, p1, r, bias in body_capsules(kps, kconf, allow_arms=allow_arms):
        v = p1 - p0
        L2 = float(v @ v)
        t = 0.0 if L2 < 1e-9 else float(np.clip(((b - p0) @ v) / L2, 0, 1))
        d = max(0.0, float(np.linalg.norm(b - (p0 + t * v))) - r)
        name = lo if t <= split else hi
        active = bool(motion and diam and any(w in lo for w in LEG_WORDS) and motion.get(lo, 0.0) >= ACTIVE_FRAC * diam)
        score = d + bias - (ACTIVE_BONUS * diam if active else 0.0)
        # a ball past the knee end and clearly below it is on the shin/foot, not the thigh
        below_knee = bool(name.endswith("knee") and t >= 0.999 and diam and b[1] > p1[1] + 0.3 * diam)
        cands.append((score, d, name.replace("knee", "shin") if below_knee else name, p0, p1, active, lo))
    best = min(cands, key=lambda c: c[0]) if cands else None
    if best is not None and diam:
        # rule 1: a ball right ON a shin/foot (within 0.2 ball widths) is a shin/foot touch, whatever the raised-thigh bonus says
        if best[2].endswith(("thigh", "knee")):
            low = [c for c in cands if c[2].endswith(("foot", "shin"))]
            lb = min(low, key=lambda c: c[1]) if low else None
            if lb is not None and lb[1] <= 0.2 * diam:
                best = lb
        # rule 2: two zones fit about equally well (within 0.12 ball widths): the leg that moves at least twice as much played the ball
        if motion and best[6] in motion:
            mb = motion.get(best[6], 0.0)
            near = [c for c in cands if c is not best and c[0] <= best[0] + 0.12 * diam and c[6] in motion
                    and any(w in c[6] for w in LEG_WORDS) and any(w in best[6] for w in LEG_WORDS)]
            if near:
                c = max(near, key=lambda c: motion.get(c[6], 0.0))
                if motion.get(c[6], 0.0) >= max(2.0 * mb, 0.15 * diam):
                    best = c
    return None if best is None else (best[2], best[1], best[3], best[4], best[0], best[5])


def lifted_leg(hl, k, span=2):
    """Which leg is clearly lifted around frame k? ('left' / 'right' / None): its ankle is more than 0.25 body lengths
    above the other one. A raised thigh points at the camera (the 2D skeleton misses it), and a chest touch on one leg is unlikely."""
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


def simple_label(part):
    """Final label: knee -> thigh and shin -> foot (the side stays: 'left thigh', 'right foot')."""
    return part.replace("knee", "thigh").replace("shin", "foot")
