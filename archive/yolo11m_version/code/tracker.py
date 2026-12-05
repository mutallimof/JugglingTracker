"""Football tracker v5: skeleton + ball (Kalman filter and physics fit) + touch detection with body part,
statistics, and a picture of every touch. The logic is in touch_logic.py. Guide: football-tracker-guide-v5.md
Run:  python tracker.py IMG_9790.mp4 --save
      python tracker.py IMG_9790.mp4 --nowindow      (no preview window, faster, good for batch runs)
      python tracker.py IMG_9790.mp4 --stride=2      (use every 2nd frame instead of the automatic stride)
      python tracker.py IMG_9790.mp4 --ballsize=1280 (bigger ball detector input: slower, finds the small ball better)
      python tracker.py IMG_9790.mp4 --view=3way     (draw 3 ball estimates: yellow = YOLO, blue = Kalman, red = physics)
      python tracker.py IMG_9790.mp4 --snaps         (save a picture of every touch + one contact sheet: easy to check the labels)
      python tracker.py IMG_9790.mp4 --smooth        (smooth the skeleton joints: less jitter, try it and compare)
      python tracker.py IMG_9790.mp4 --pose=yolo11n-pose.pt   (the small, fast skeleton model; default is now yolo11m-pose.pt)\n      python tracker.py IMG_9790.mp4 --pose=rtmpose   (17 body points + real toes and heels; pip install rtmlib onnxruntime-gpu)
      python tracker.py IMG_9790.mp4 --ball=my_ball.pt --ballclass=0   (your own trained ball detector)
      python tracker.py IMG_9790.mp4 --debug         (also write out\\<name>_rejected.csv: every speed change that was NOT counted, and why)
      python tracker.py IMG_9790.mp4 --noground      (do not end the streak when the ball rests on the floor)
      python tracker.py IMG_9790.mp4 --arms          (also allow arm and hand touches; off by default)
      python tracker.py 0                            (webcam)
Needs touch_logic.py in the same folder.   Keys: q = quit, r = reset counters
Outputs: out\\<name>_tracked.mp4 (with --save) and out\\<name>_touches.csv (always: one line per touch)
"""
import csv, math, os, sys, time
from collections import Counter
import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
from touch_logic import BallTracker, TouchDetector, PhysicsBall, PoseSmoother, FusedBall, toe_points, classify_contact
import hud

# ---------- settings you can tune ----------
DV_THRESH = 2.0             # m/s: how big a sudden ball velocity change must be to count as a touch
STREAK_GAP_S = 2.0          # seconds without a touch before the juggle streak ends
CONF_BALL = 0.15            # minimum confidence of a ball detection
BALL_IMGSZ = 960            # ball detector input size. The ball is small: 640 shrinks it too much. 1280 = better but slower
GROUND_RULE = False         # True = a floor bounce near the feet ends the streak at once (can mistake low foot touches for bounces)

# ---------- input ----------
args = [a for a in sys.argv[1:] if not a.startswith("--")]
arg = args[0] if args else "0"
SRC = int(arg) if arg.isdigit() else arg
SAVE, NOWIN, ARMS = "--save" in sys.argv, "--nowindow" in sys.argv, "--arms" in sys.argv
VIEW3 = "--view=3way" in sys.argv
NOGROUND = "--noground" in sys.argv
DEBUG = "--debug" in sys.argv
SMOOTH, SNAPS = "--smooth" in sys.argv, "--snaps" in sys.argv
opt = lambda key, cast, default: next((cast(a.split("=")[1]) for a in sys.argv if a.startswith(f"--{key}=")), default)
STRIDE_ARG, DV = opt("stride", int, None), opt("dv", float, DV_THRESH)
BALL_SZ = opt("ballsize", int, BALL_IMGSZ)
POSE_W, BALL_W, BALL_CLS = opt("pose", str, "yolo11m-pose.pt"), opt("ball", str, "yolo11n.pt"), opt("ballclass", int, 32)
is_file = isinstance(SRC, str)

RTM = pose_model = None
if POSE_W.lower().startswith("rtmpose"):                # --pose=rtmpose : 17 body points + real toes and heels (needs: pip install rtmlib onnxruntime-gpu)
    import onnxruntime as ort
    from rtmlib import BodyWithFeet
    RTM = BodyWithFeet(mode=opt("rtmmode", str, "balanced"), to_openpose=False, backend="onnxruntime",
                       device="cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu")
else:
    pose_model = YOLO(POSE_W)                           # skeleton model (17 body points)


def read_pose(frame):
    """Largest person -> (17 keypoints, 17 confidences, 6 foot points or None, 6 foot confidences).
    Foot points (RTMPose only): left big toe, right big toe, left small toe, right small toe, left heel, right heel."""
    if RTM is not None:
        kp, sc = RTM(frame)
        if len(kp) == 0:
            return None, None, None, None
        i = int(np.argmax([(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min()) for k in kp]))
        return np.array(kp[i][:17], float), np.array(sc[i][:17], float), np.array(kp[i][20:26], float), np.array(sc[i][20:26], float)
    pr = pose_model(frame, verbose=False)[0]
    if pr.keypoints is None or len(pr.boxes) == 0:
        return None, None, None, None
    wh = pr.boxes.xywh.cpu().numpy()
    i = int((wh[:, 2] * wh[:, 3]).argmax())
    return pr.keypoints.xy[i].cpu().numpy(), pr.keypoints.conf[i].cpu().numpy(), None, None
ball_model = YOLO(BALL_W)                              # ball model (class 32 = "sports ball" in the standard model)

EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
FONT = cv2.FONT_HERSHEY_SIMPLEX
CATS = ["foot", "thigh", "chest", "head", "hand", "arm", "unknown"]


def simplify(part):
    """v8 labels: knee -> thigh and shin -> foot (the side stays: left/right thigh, left/right foot)."""
    return part.replace("knee", "thigh").replace("shin", "foot")


YELLOW, BLUE, RED = (0, 255, 255), (255, 110, 0), (60, 60, 255)      # BGR: YOLO raw, Kalman, physics fit
FLASH_COL = (255, 255, 255) if VIEW3 else (60, 60, 255)               # touched body part (white in 3way view, red is the physics ball)


def draw_trail(img, pts, color):
    """Fading line through the last ball positions (None = no estimate that frame)."""
    n = len(pts)
    for k in range(1, n):
        if pts[k - 1] is not None and pts[k] is not None:
            f = 0.2 + 0.8 * k / n
            c = tuple(int(v * f) for v in color)
            cv2.line(img, tuple(map(int, pts[k - 1])), tuple(map(int, pts[k])), c, 2, cv2.LINE_AA)


def text(img, s, xy, scale, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, xy, FONT, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)   # dark outline
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def save_snap(raw, ev, n, t_s, diam, outdir, tiles):
    """Picture of the contact: crop around the ball at the exact contact frame, with the touched body part marked."""
    bx, by = int(ev["ball"][0]), int(ev["ball"][1])
    R = int(max(260, 3.2 * (diam or 60)))
    x0, y0 = max(0, bx - R), max(0, by - R)
    x1, y1 = min(raw.shape[1], bx + R), min(raw.shape[0], by + R)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return
    crop = raw[y0:y1, x0:x1].copy()
    p0, p1 = ev["seg"]
    cv2.line(crop, (int(p0[0] - x0), int(p0[1] - y0)), (int(p1[0] - x0), int(p1[1] - y0)), (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(crop, (bx - x0, by - y0), int((diam or 60) / 2) + 6, (0, 255, 255), 2, cv2.LINE_AA)
    label = f"#{n} {t_s:.2f}s {ev['part']}"
    tile = np.zeros((360, 360, 3), np.uint8)
    s_ = 360 / max(crop.shape[:2])
    small = cv2.resize(crop, (max(1, int(crop.shape[1] * s_)), max(1, int(crop.shape[0] * s_))))
    tile[:small.shape[0], :small.shape[1]] = small
    cv2.rectangle(tile, (0, 0), (360, 30), (0, 0, 0), -1)
    cv2.putText(tile, label, (6, 22), FONT, 0.65, (0, 255, 255) if ev["sure"] else (120, 120, 255), 2, cv2.LINE_AA)
    cv2.imwrite(f"{outdir}/{n:02d}_{ev['part'].replace(' ', '_')}.jpg", tile)
    tiles.append(tile)


if is_file and not os.path.exists(SRC):
    sys.exit(f"\nERROR: the video '{SRC}' is not in this folder.\n"
             f"  Folder: {os.getcwd()}\n  Files here: {sorted(os.listdir('.'))}\n"
             "  On Colab: upload the video again (left panel > Files > upload). Colab forgets files after a restart.")
cap = cv2.VideoCapture(SRC)
if not cap.isOpened():
    sys.exit(f"\nERROR: could not open the video '{SRC}'. Is the file complete (not still uploading) and a normal .mp4?")
src_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30.0
if not src_fps or src_fps < 1:
    src_fps = 30.0
STRIDE = (STRIDE_ARG or max(1, round(src_fps / 30))) if is_file else 1
fps = src_fps / STRIDE                                   # processed frames per real second
print(f"source {src_fps:.0f} fps, stride {STRIDE}, effective {fps:.0f} fps")
name = os.path.splitext(os.path.basename(SRC))[0] if is_file else "webcam"
os.makedirs("out", exist_ok=True)

tracker, detector = BallTracker(fps), TouchDetector(fps, dv_thresh=DV, allow_arms=ARMS)
phys = PhysicsBall(fps)
smoother = PoseSmoother(fps, smooth=SMOOTH)               # fixes left/right flips (always) and smooths joints (--smooth)
events_log, cur_apex = [], float("inf")                   # every touch, and the highest point of the current flight (for the stats)
raw_buf, tiles = deque(maxlen=24), []                     # --snaps: the last raw frames and the small pictures of each touch
snapdir = f"out/{name}_snaps"
if SNAPS:
    os.makedirs(snapdir, exist_ok=True)
fused = FusedBall()
ftrail = deque(maxlen=14)
trails = {k: deque(maxlen=14) for k in ("raw", "kal", "phys")}
hist3 = {k: [] for k in ("raw", "kal", "phys")}        # every frame, for the comparison at the end
ballcsv = None
if VIEW3:
    ballfile = open(f"out/{name}_ball.csv", "w", newline="")
    ballcsv = csv.writer(ballfile)
    ballcsv.writerow(["frame", "yolo_x", "yolo_y", "kalman_x", "kalman_y", "physics_x", "physics_y", "fused_x", "fused_y", "fused_sigma_px"])
log = open(f"out/{name}_touches.csv", "w", newline="")
csvw = csv.writer(log)
csvw.writerow(["n", "time_s", "frame", "body_part", "distance_px", "impact_ms", "ball_speed_after_kmh", "streak", "sure"])

writer = None
ground_y, speed_s = None, 0.0
touches, streak, best, drops, last_touch, frame_i = 0, 0, 0, 0, -10 ** 9, 0
by_part = Counter()
flash = None                                             # last touch, shown for a moment
flash_text, flash_until = "", 0
last_kps = last_kconf = None                              # last good skeleton (reused for a moment if the person is lost)
last_kps_frame, ground_run = -10 ** 9, 0
t_start = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    for _ in range(STRIDE - 1):                          # skip frames (120 fps clips -> about 30 fps)
        cap.grab()
    frame_i += 1
    h, w = frame.shape[:2]
    if SNAPS:
        raw_buf.append((frame_i, frame.copy()))          # untouched copy, before anything is drawn on it
    if not is_file:                                      # webcam: use the real measured frame rate
        tracker.dt = detector.dt = phys.dt = max(1e-3, (time.time() - t_start) / frame_i)
        fps = 1.0 / tracker.dt

    # ---- 1. skeleton (largest person) ----
    kps, kconf, feet, fconf = read_pose(frame)
    if kps is not None:
        flips0 = smoother.flips
        kps, kconf = smoother.step(kps, kconf)
        if feet is not None and smoother.flips != flips0:        # left/right were swapped back: swap the foot points too
            for l_, r_ in ((0, 1), (2, 3), (4, 5)):
                feet[[l_, r_]], fconf[[l_, r_]] = feet[[r_, l_]].copy(), fconf[[r_, l_]].copy()
        ank = [kps[j][1] for j in (15, 16) if kconf[j] > 0.3]
        if ank:                                          # ground line from the lowest ankle
            ground_y = max(ank) if ground_y is None else 0.95 * ground_y + 0.05 * max(ank)
    kps_e, kconf_e = kps, kconf                          # extended skeleton: 17 body points + (RTMPose) 6 foot points
    if kps is not None and feet is not None:
        kps_e, kconf_e = np.vstack([kps, feet]), np.concatenate([kconf, fconf])

    kps_l, kconf_l = kps_e, kconf_e                      # skeleton used for the touch logic
    if kps is not None:
        last_kps, last_kconf, last_kps_frame = kps_e, kconf_e, frame_i
    elif last_kps is not None and frame_i - last_kps_frame <= 0.6 * fps:
        kps_l, kconf_l = last_kps, last_kconf             # person lost for a moment (turned away): keep the last skeleton

    # ---- 2. ball detections (all of them, the tracker picks the right one) ----
    br = ball_model(frame, classes=[BALL_CLS], conf=CONF_BALL, imgsz=BALL_SZ, verbose=False)[0]
    dets = []
    if len(br.boxes) > 0:
        bx, bc = br.boxes.xyxy.cpu().numpy(), br.boxes.conf.cpu().numpy()
        dets = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, ((b[2] - b[0]) + (b[3] - b[1])) / 2, float(c)) for b, c in zip(bx, bc)]

    # ---- 3. physics Kalman tracking (knows gravity, fills gaps) ----
    pos, measured = tracker.step(dets)
    raw = tuple(max(dets, key=lambda d: d[3])[:2]) if dets else None       # YOLO alone: its best detection
    ph = phys.step(frame_i, tracker.last_det, tracker.diam, tracker.px_per_m)
    fused.step(tracker.last_det, pos, tracker.P if tracker.x is not None else None, ph, phys, tracker.diam, tracker.lost)   # one estimate with its uncertainty
    for key, p in (("raw", raw), ("kal", pos), ("phys", ph)):
        trails[key].append(p)
        hist3[key].append(p)
    if ballcsv:
        ballcsv.writerow([frame_i] + [("%.1f" % v) if p else "" for p in (raw, pos, ph) for v in (p if p else (0, 0))]
                       + (["%.1f" % fused.fused[0], "%.1f" % fused.fused[1], "%.2f" % fused.sigma] if fused.fused is not None else ["", "", ""]))
    event = None
    if pos is None:
        detector.clear()
    else:
        event = detector.push(frame_i, pos, kps_l, kconf_l, tracker.diam, tracker.px_per_m, measured)
        v = tracker.x[2:4] / tracker.px_per_m
        speed_s = 0.7 * speed_s + 0.3 * float(np.linalg.norm(v)) * 3.6

    # a touch with no skeleton ('unknown') is only believed when the ball is clearly above the floor and the person was lost < 3 s
    if event and event["part"] == "unknown" and (ground_y is None or event["ball"][1] > ground_y - 0.6 * (tracker.diam or 30)
                                                  or frame_i - last_kps_frame > 3 * fps):
        event = None
    # ball resting or rolling on the floor = the juggle is over (counted after a short moment)
    if pos is not None and measured and ground_y is not None and streak > 0 and not NOGROUND:
        slow = float(np.linalg.norm(tracker.x[2:4])) / tracker.px_per_m < 2.0
        ground_run = ground_run + 1 if (pos[1] > ground_y - 0.35 * tracker.diam and slow) else 0
    elif pos is None or measured:
        ground_run = 0

    if pos is not None and measured:
        cur_apex = min(cur_apex, pos[1])                 # highest point (smallest y) of this flight

    # ---- 4. touch event ----
    if event:
        on_ground = GROUND_RULE and (ground_y is not None and event["ball"][1] > ground_y - 0.12 * tracker.diam
                     and event["vy_before"] > 0 > event["vy_after"] and streak > 0)
        if on_ground:                                    # ball bounced on the floor near the feet: drop, not a touch
            best, drops = max(best, streak), drops + 1
            flash_text, flash_until = f"DROP ({streak})", frame_i + int(0.8 * fps)
            streak = 0
        else:
            touches += 1
            streak += 1
            last_touch = frame_i
            part = simplify(event["part"])
            by_part[part.split()[-1]] += 1
            flash, flash_text, flash_until = event, part.upper(), frame_i + int(0.8 * fps)
            t_s = (event["frame"] - 1) * STRIDE / src_fps if is_file else event["frame"] * tracker.dt
            csvw.writerow([touches, f"{t_s:.2f}", event["frame"], part, f"{event['dist_px']:.0f}",
                           f"{event['dv']:.1f}", f"{event['speed_after'] * 3.6:.0f}", streak, "yes" if event["sure"] else "unsure"])
            log.flush()
            apex_m = (ground_y - cur_apex) / tracker.px_per_m if (ground_y is not None and cur_apex < float("inf") and tracker.px_per_m) else None
            events_log.append({"n": touches, "t": t_s, "part": part, "sure": event["sure"], "kmh": event["speed_after"] * 3.6,
                               "streak": streak, "apex": apex_m})
            cur_apex = float("inf")
            if SNAPS:
                snap_frame = next((f for i_, f in raw_buf if i_ == event["frame"]), None)
                if snap_frame is not None:
                    save_snap(snap_frame, event, touches, t_s, tracker.diam, snapdir, tiles)

    # ---- 5. streak ends when no touch for a while ----
    hidden = pos is None or tracker.lost > 3             # ball not seen for a moment: more patience before calling it a drop
    gap_limit = (STREAK_GAP_S + (1.0 if hidden else 0.0)) * fps
    if streak > 0 and (frame_i - last_touch > gap_limit or ground_run >= max(3, round(0.4 * fps))):
        best, drops = max(best, streak), drops + 1
        flash_text, flash_until = f"DROP ({streak})", frame_i + int(0.8 * fps)
        streak, ground_run = 0, 0

    # ---- 6. drawing (blueprint look, see hud.py) ----
    sc = max(1.0, w / 1280)
    if kps is not None:
        hud.skeleton(frame, kps, kconf, EDGES, toe_points(kps_e, kconf_e))
    if tracker.diam:                                     # ONE ring: the best combined estimate (Kalman if the fusion has nothing)
        best_pos = (tuple(fused.fused) if fused.fused is not None else pos)
        ftrail.append(best_pos)
        hud.ball(frame, ftrail, best_pos, tracker.diam)
    is_drop = flash_text.startswith("DROP")
    if flash is not None and frame_i < flash_until and not is_drop:   # where and with what the ball was touched
        p0, p1 = flash["seg"]
        cv2.line(frame, tuple(map(int, p0)), tuple(map(int, p1)), hud.ACCENT, 8, cv2.LINE_AA)
        cv2.circle(frame, tuple(map(int, flash["ball"])), int((tracker.diam or 30) / 2) + 22, hud.ACCENT, 2, cv2.LINE_AA)
        hud.tag(frame, f"#{touches} {flash_text}", flash["ball"], sc, flash["sure"])
    elif frame_i < flash_until and is_drop:
        hud.banner(frame, flash_text, sc)
    hud.stats_card(frame, sc, streak, best, touches, drops, by_part, CATS, speed_s)
    if VIEW3:
        hud.dist_panels(frame, fused, sc)
    if hidden and streak > 0:
        hud.note(frame, "BALL HIDDEN", sc)

    if SAVE:
        if writer is None:
            writer = cv2.VideoWriter(f"out/{name}_tracked.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    if not NOWIN:
        show = frame if h <= 900 else cv2.resize(frame, (int(w * 900 / h), 900))
        cv2.imshow("Football Tracker (q quit, r reset)", show)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            touches = streak = best = drops = 0
            by_part.clear()
    elif frame_i % 100 == 0:
        print(f"  frame {frame_i}: touches {touches}")

if frame_i == 0:
    print("\nWARNING: no frame could be read from the video, so nothing was processed. Check the file.")
best = max(best, streak)
log.close()
print(f"RESULT {name}: touches = {touches}, best streak = {best}, drops = {drops}")
print("  by body part:", dict(by_part))
print(f"  every touch with time and body part: out\\{name}_touches.csv")
if VIEW3:
    ballfile.close()
    def jitter(seq):                                     # median size of the frame-to-frame change of velocity (px)
        d = [np.linalg.norm(np.array(seq[k + 1]) - 2 * np.array(seq[k]) + np.array(seq[k - 1]))
             for k in range(1, len(seq) - 1) if None not in (seq[k - 1], seq[k], seq[k + 1])]
        return float(np.median(d)) if d else float("nan")
    have = lambda k: sum(p is not None for p in hist3[k])
    print("  --- ball estimate comparison (frames with an estimate, smoothness: lower = smoother) ---")
    for key, label in (("raw", "YOLO alone"), ("kal", "Kalman filter"), ("phys", "Physics fit")):
        print(f"  {label:14s} frames {have(key):5d}   jitter {jitter(hist3[key]):5.1f} px")
    print(f"  per-frame positions: out\\{name}_ball.csv")

# ---------- statistics ----------
if events_log:
    L = []
    add = lambda s_: (L.append(s_), print("  " + s_))
    n_sure = sum(e["sure"] for e in events_log)
    add(f"touches {len(events_log)} (sure {n_sure}, unsure {len(events_log) - n_sure}),  best streak {best},  drops {drops}")
    runs, cur = [], 0
    for e in events_log:                                 # streak lengths from the touch list
        if e["streak"] == 1 and cur:
            runs.append(cur)
        cur = e["streak"]
    runs.append(cur)
    add(f"streaks: {runs}")
    left = sum(e["part"].startswith("left") for e in events_log)
    right = sum(e["part"].startswith("right") for e in events_log)
    mid = len(events_log) - left - right
    add(f"left side {left}, right side {right}, centre (head, chest, unknown) {mid}")
    gaps_ = [b["t"] - a["t"] for a, b in zip(events_log, events_log[1:]) if b["streak"] == a["streak"] + 1]
    if gaps_:
        med = float(np.median(gaps_))
        add(f"time between touches: median {med:.2f} s, fastest {min(gaps_):.2f} s, slowest {max(gaps_):.2f} s, "
            f"steadiness {100 * float(np.std(gaps_)) / med:.0f}% (lower = steadier rhythm)")
    ap = [e["apex"] for e in events_log if e["apex"] is not None and e["apex"] > 0]
    if ap:
        add(f"ball height above the ankle line before a touch: median {np.median(ap):.2f} m, highest {max(ap):.2f} m")
    kmh = [e["kmh"] for e in events_log]
    add(f"ball speed after a touch: median {np.median(kmh):.0f} km/h, fastest {max(kmh):.0f} km/h (rough: depends on the camera angle)")
    add(f"left/right flips of the skeleton fixed: {smoother.flips}")
    open(f"out/{name}_stats.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"  statistics saved: out\\{name}_stats.txt")
if DEBUG:
    rows = detector.rejected
    with open(f"out/{name}_rejected.csv", "w", newline="") as f_:
        w_ = csv.writer(f_)
        w_.writerow(["time_s", "frame", "why", "speed_change_ms", "nearest_part", "distance_px", "ball_width_px", "leg_moving", "skeleton", "ball_x", "ball_y"])
        for r_ in rows:
            ts_ = (r_["frame"] - 1) * STRIDE / src_fps if is_file else r_["frame"] * tracker.dt
            w_.writerow([f"{ts_:.2f}", r_["frame"], r_["why"], f"{r_['dv']:.1f}", r_["part"], f"{r_['dist_px']:.0f}", f"{r_['diam_px']:.0f}",
                         "yes" if r_["active"] else "no", "yes" if r_["pose"] else "NO", f"{r_['ball'][0]:.0f}", f"{r_['ball'][1]:.0f}"])
    print(f"  not counted: {len(rows)} speed changes, see out\\{name}_rejected.csv")
if SNAPS and tiles:
    cols = 6
    rows_ = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows_ * 360, cols * 360, 3), np.uint8)
    for k_, tl in enumerate(tiles):
        sheet[(k_ // cols) * 360:(k_ // cols + 1) * 360, (k_ % cols) * 360:(k_ % cols + 1) * 360] = tl
    cv2.imwrite(f"out/{name}_sheet.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"  contact sheet: out\\{name}_sheet.jpg   single pictures: {snapdir}\\")

cap.release()
if writer:
    writer.release()
if not NOWIN:
    cv2.destroyAllWindows()
