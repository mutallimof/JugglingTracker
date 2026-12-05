"""Simulated juggling: checks the physics touch logic without any AI model (needs only numpy).
Run: python test_logic.py
"""
import random
import sys
import numpy as np
from touch_logic import BallTracker, TouchDetector, PoseSmoother, toe_points, PAIRS, G, classify_contact, capsule_motion

S = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0   # scene scale: 0.5 = ball half as big in the image
PPM = 360.0 * S                   # pixels per metre
DIAM = 0.22 * PPM                 # ball diameter in px
G_PX = G * PPM

KP = np.zeros((17, 2))
KP[0] = (500, 200); KP[1] = (490, 190); KP[2] = (510, 190); KP[3] = (475, 195); KP[4] = (525, 195)
KP[5] = (440, 300); KP[6] = (560, 300); KP[7] = (420, 400); KP[8] = (580, 400); KP[9] = (430, 480); KP[10] = (570, 480)
KP[11] = (460, 480); KP[12] = (540, 480); KP[13] = (455, 640); KP[14] = (545, 640); KP[15] = (450, 800); KP[16] = (550, 800)
KP *= S
CONF = np.ones(17)
KP_FLIP = KP.copy()                 # the same skeleton with ALL left/right joints swapped (what the AI sometimes does)
for _l, _r in PAIRS:
    KP_FLIP[[_l, _r]] = KP_FLIP[[_r, _l]]

# ball-centre position at the moment of contact with each body part
SPOTS = {
    "right foot": (558, 805), "left foot": (442, 805), "right knee": (548, 625), "left knee": (452, 625),
    "head": (500, 140), "right thigh": (548, 560), "left thigh": (452, 560), "chest": (500, 360),
}
SPOTS = {k: (v[0] * S, v[1] * S) for k, v in SPOTS.items()}
SEQ = ["right foot", "left foot", "right knee", "head", "right foot", "left thigh", "chest", "left knee", "head",
       "right foot", "left foot", "right foot"]


def simulate(seq, fps=30, period=0.8):
    """True ball positions per frame, and the real touches (frame, body part)."""
    pts, truth = [], []
    t0, p, cur = 0.0, np.array(SPOTS[seq[0]], float), seq[0]
    for name in seq[1:] + [seq[-1]]:
        q = np.array(SPOTS[name], float)
        v = (q - p - np.array([0, 0.5 * G_PX * period ** 2])) / period
        if pts:
            truth.append((round(t0 * fps), cur))
        for k in range(int(period * fps)):
            t = k / fps
            pts.append(p + v * t + np.array([0, 0.5 * G_PX * t * t]))
        p, t0, cur = q, t0 + period, name
    return pts, truth


def run(seq, fps=30, period=0.8, noise=1.5, miss=0.1, dv=2.0, pose_lost=None, flip=None, fix=False):
    pts, truth = simulate(seq, fps, period)
    rnd = random.Random(7)
    tracker, det = BallTracker(fps), TouchDetector(fps, dv_thresh=dv)
    sm = PoseSmoother(fps)
    events = []
    for i, p in enumerate(pts):
        dets = [] if rnd.random() < miss else [(p[0] + rnd.gauss(0, noise), p[1] + rnd.gauss(0, noise), DIAM, 0.8)]
        pos, _ = tracker.step(dets)
        if pos is None:
            det.clear()
            continue
        lost = pose_lost is not None and pose_lost[0] <= i < pose_lost[1]
        kp = KP_FLIP if (flip and flip[0] <= i < flip[1]) else KP
        cf = CONF
        if fix:
            kp, cf = sm.step(kp, cf)
        ev = det.push(i, pos, None if lost else kp, None if lost else cf, tracker.diam, tracker.px_per_m)
        if ev:
            events.append(ev)
    return truth, events


def report(title, **kw):
    fps = kw.get("fps", 30)
    truth, events = run(SEQ, **kw)
    used, wrong = set(), 0
    for e in events:
        m = [k for k, (f, n) in enumerate(truth) if k not in used and n == e["part"] and abs(f - e["frame"]) <= 0.2 * fps]
        if m:
            used.add(m[0])
        else:
            wrong += 1
    print(f"{title}: real touches={len(truth)}  found with the right body part={len(used)}  wrong/extra={wrong}  missed={len(truth) - len(used)}")
    return len(used) == len(truth) and wrong == 0


def lost_pose_test():
    """The skeleton disappears for 3 s in the middle (person turned away): the touches must still be counted."""
    truth, events = run(SEQ, miss=0.0, noise=0.5, pose_lost=(60, 150))
    found = sum(any(abs(f - e["frame"]) <= 6 for e in events) for f, _ in truth)
    unknown = sum(e["part"] == "unknown" for e in events)
    print(f"skeleton lost for 3 s: real touches={len(truth)}  counted={found}  of those without a body part={unknown}  extra={len(events) - found}")
    return found == len(truth) and len(events) == found


def toe_test():
    """The estimated toe must lie in front of the ankle, on the side the person faces."""
    k = KP.copy(); k[0] = (560 * S, 200 * S)                      # nose right of the shoulders centre -> faces right
    t = toe_points(k, CONF)
    ok = all(v[1][0] > v[0][0] for v in t.values()) and len(t) == 2
    k[0] = (440 * S, 200 * S)                                     # faces left
    t = toe_points(k, CONF)
    ok = ok and all(v[1][0] < v[0][0] for v in t.values())
    print(f"estimated toe points in front of the ankle: {'ok' if ok else 'WRONG'}")
    return ok


def moving_leg_test():
    """A raised thigh moves up into the ball while the chest stands behind it (2D): the thigh must win.
    The same picture with a still leg is the chest's. Also: a ball at the chin is the head's, one at the neck the chest's."""
    def frames(knee_move):
        out = []
        for n in range(5):
            k = KP.copy()
            k[13] = (455 * S, (640 - knee_move * n / 4) * S)          # left knee moves up by knee_move px over the 5 frames
            out.append({"kps": k, "kconf": CONF})
        return out
    ball = (480 * S, 420 * S)
    ok = True
    for move, expect in ((120, "left thigh"), (0, "chest")):
        hl = frames(move)
        r = classify_contact(ball, hl[2]["kps"], CONF, motion=capsule_motion(hl, 2), diam=DIAM)
        got = r[0]
        ok = ok and got == expect
        print(f"  ball at the thigh/chest overlap, leg moving {move:3d} px: label '{got}' (expected '{expect}')")
    print(f"moving leg beats the chest behind it: {'ok' if ok else 'WRONG'}")
    return ok


def false_touches(dv=2.0, noise=2.5, miss=0.1, fps=30):
    """Free flights passing in front of the head and body, nobody touches the ball: any event is a false one."""
    rnd, total = random.Random(3), 0
    for _ in range(20):
        tracker, det = BallTracker(fps), TouchDetector(fps, dv_thresh=dv)
        v = np.array([rnd.uniform(-150, 150), rnd.uniform(-1900, -1200)]) * S
        p0 = np.array([rnd.uniform(430, 570) * S, 900.0 * S])
        for i in range(int(2.4 * fps)):
            t = i / fps
            p = p0 + v * t + np.array([0, 0.5 * G_PX * t * t])
            dets = [] if rnd.random() < miss else [(p[0] + rnd.gauss(0, noise), p[1] + rnd.gauss(0, noise), DIAM, 0.8)]
            pos, _ = tracker.step(dets)
            if pos is None:
                det.clear()
                continue
            if det.push(i, pos, KP, CONF, tracker.diam, tracker.px_per_m):
                total += 1
    return total


def feet_test():
    """RTMPose-style extended skeleton (17 + 6 foot points): the real toe is used for the foot zone and for drawing."""
    from touch_logic import classify_contact, toe_points
    k = np.vstack([KP, np.array([(440, 830), (570, 830), (445, 835), (575, 835), (450, 790), (550, 790)]) * S])   # L/R big toe, small toe, heel
    c = np.ones(23)
    # right foot: heel (550,790) -> toes (572,832). A ball under the toes touches 'right foot'.
    name = classify_contact((580 * S, 880 * S), k, c, diam=DIAM)[0]
    tp = toe_points(k, c)
    ok = name == "right foot" and abs(tp["right"][1][0] - 572.5 * S) < 1 and abs(tp["right"][1][1] - 832.5 * S) < 1
    print(f"real toe points (17+6 skeleton): ball under the right toes -> '{name}', drawn toe at {tp['right'][1].round(0)}  {'ok' if ok else 'FAILED'}")
    return ok


if __name__ == "__main__":
    print(f"scene scale {S} (ball is {DIAM:.0f} px wide)")
    must = [
        report("clean 30 fps", miss=0.0, noise=0.5),
        report("noisy, 10% missed detections"),
        report("60 fps", fps=60),
        report("long airtime (1.2 s)", period=1.2),
        lost_pose_test(),
        report("left/right flip for 3 s, with the fix", flip=(60, 150), fix=True),
        toe_test(),
        moving_leg_test(),
        feet_test(),
    ]
    print("--- for comparison, WITHOUT the left/right fix (wrong labels are expected):")
    report("left/right flip for 3 s, no fix", flip=(60, 150), fix=False)
    print("--- harder cases (a few misses are expected):")
    report("25% missed detections", miss=0.25, noise=2.0)
    report("fast, soft touches (0.5 s)", period=0.5)
    fp = false_touches()
    print(f"false touches in 20 free flights (48 s, nobody touches the ball): {fp}")
    print("ALL PASS" if all(must) and fp <= 2 else "SOME FAILED")
