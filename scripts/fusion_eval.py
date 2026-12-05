"""Does fusing YOLO + Kalman + physics really give a better ball position? Two honest tests.
  1. simulation with KNOWN truth (noise, missed detections, wrong detections)      python scripts/fusion_eval.py
  2. real video, no labels needed: hide every 4th YOLO detection, predict it from the others, compare.   python scripts/fusion_eval.py out/IMG_9790_ball.csv
Numbers are pixel errors (smaller = better)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from football_tracker.ball import BALL_D, G, BallTracker, FusedBall, PhysicsBall


def run(dets_seq, fps, diam_hint):
    kt, ph, fu = BallTracker(fps), PhysicsBall(fps), FusedBall()
    out = []
    for i, dets in enumerate(dets_seq):
        pos, _ = kt.step(dets)
        p = ph.step(i, kt.last_det, kt.diam, kt.px_per_m)
        best = max(dets, key=lambda d: d[3]) if dets else None
        f, sg = fu.step(kt.last_det, pos, kt.P if kt.x is not None else None, p, ph, kt.diam, kt.lost)
        out.append({"yolo": None if best is None else np.array(best[:2]), "kalman": None if pos is None else np.array(pos),
                    "physics": None if p is None else np.array(p), "fused": None if f is None else np.array(f), "sigma": sg})
    return out


def simulate(seed, fps=30, secs=40, diam=80.0, noise=3.0, miss=0.25, outlier=0.02):
    rng = np.random.default_rng(seed)
    ppm = diam / BALL_D
    g = G * ppm
    truth, dets = [], []
    pos, t_left = np.array([900.0, 700.0]), 0
    vel = np.zeros(2)
    for i in range(int(secs * fps)):
        if t_left <= 0:                                    # a touch: new flight
            T = rng.uniform(0.5, 0.8)
            t_left = T
            vel = np.array([rng.normal(0, 0.6) * ppm, -g * T / 2 + rng.normal(0, 0.3) * ppm])
            if pos[0] < 500: vel[0] = abs(vel[0])
            if pos[0] > 1400: vel[0] = -abs(vel[0])
        dt = 1.0 / fps
        pos = pos + vel * dt + np.array([0, 0.5 * g * dt * dt]); vel = vel + np.array([0, g * dt]); t_left -= dt
        truth.append(pos.copy())
        d = []
        if rng.random() > miss:
            conf = float(np.clip(rng.normal(0.7, 0.15), 0.3, 0.95))
            d.append((pos[0] + rng.normal(0, noise), pos[1] + rng.normal(0, noise), diam + rng.normal(0, 2), conf))
        if rng.random() < outlier:
            d.append((pos[0] + rng.uniform(-300, 300), pos[1] + rng.uniform(-300, 300), diam, 0.5))
        dets.append(d)
    return np.array(truth), dets


def sim_report():
    errs = {k: [] for k in ("yolo", "kalman", "physics", "fused")}
    errs_hidden = {k: [] for k in errs}
    cover1 = cover2 = ncov = 0
    for seed in range(8):
        truth, dets = simulate(seed)
        res = run(dets, 30, 80.0)
        for i, r in enumerate(res[30:], 30):                 # skip the first second (tracks start)
            if r["fused"] is None or any(r[k] is None for k in ("kalman", "physics")):
                continue
            hidden = r["yolo"] is None
            for k in errs:
                if r[k] is None: continue
                e = float(np.linalg.norm(r[k] - truth[i]))
                errs[k].append(e)
                if hidden: errs_hidden[k].append(e)
            e = float(np.linalg.norm(r["fused"] - truth[i])); ncov += 1
            cover1 += e < 1.5 * r["sigma"]; cover2 += e < 3.0 * r["sigma"]
    print("1. SIMULATION (known truth, 8 runs x 40 s, noise 3 px, 25% missed detections, 2% wrong detections)")
    print("   frames where all of kalman, physics and fused exist (yolo only where it saw the ball)")
    for name, d in (("all frames", errs), ("frames where YOLO missed the ball", errs_hidden)):
        print(f"   {name}:")
        for k in d:
            if d[k]:
                a = np.array(d[k]); print(f"     {k:8s} rms {math.sqrt(np.mean(a**2)):5.2f} px   median {np.median(a):5.2f}   95% {np.percentile(a,95):6.2f}   n={len(a)}")
    print(f"   is the fused sigma honest? truth within 1.5 sigma: {100*cover1/ncov:.0f}%, within 3 sigma: {100*cover2/ncov:.0f}%  (a Gaussian would give 68%/99%)")


def real_report(path):
    rows = [l.strip().split(",") for l in open(path)][1:]
    fr = [int(r[0]) for r in rows]
    raw = [None if r[1] == "" else (float(r[1]), float(r[2])) for r in rows]
    fps, diam = 30.0, 80.0
    dets_full = [[] if p is None else [(p[0], p[1], diam, 0.7)] for p in raw]
    print(f"2. REAL VIDEO {path}: {len(raw)} frames, detections in {sum(p is not None for p in raw)}")
    errs = {k: [] for k in ("kalman", "physics", "fused")}
    for off in range(4):                                     # hide frames off, off+4, ... in turn, predict them, compare with YOLO
        hidden = {i for i in range(len(raw)) if i % 4 == off and raw[i] is not None and i > 30}
        seq = [[] if i in hidden else d for i, d in enumerate(dets_full)]
        res = run(seq, fps, diam)
        for i in hidden:
            r = res[i]
            if any(r[k] is None for k in errs): continue
            for k in errs:
                errs[k].append(float(np.linalg.norm(r[k] - np.array(raw[i]))))
    print("   error of the PREDICTION of a hidden YOLO detection (the detection itself is also a bit noisy):")
    for k, v in errs.items():
        a = np.array(v); print(f"     {k:8s} rms {math.sqrt(np.mean(a**2)):6.2f} px   median {np.median(a):6.2f}   95% {np.percentile(a,95):6.1f}   n={len(a)}")


if __name__ == "__main__":
    sim_report()
    if len(sys.argv) > 1:
        real_report(sys.argv[1])
