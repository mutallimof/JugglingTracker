"""The pipeline: video (or a saved cache) -> pose + ball detections -> tracking -> touches -> overlay video, tables, statistics.

  Session : all per-frame logic and drawing (no video, no models: it is fed the detections)
  run()   : opens the video, runs the models (or loads the cache), feeds the Session, writes the outputs
"""
import csv
import os
import pickle
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from . import overlay
from .ball import BallTracker, FusedBall, PhysicsBall
from .body import PoseSmoother, simple_label, toe_points
from .scale import flight_scales, summarize
from .touches import TouchDetector

# ---------- settings you can tune ----------
DV_THRESH = 2.0        # m/s: how big a sudden ball velocity change must be to count as a touch
STREAK_GAP_S = 2.0     # seconds without a touch before the juggle streak ends
BALL_IMGSZ = 960       # ball detector input size (the ball is small: 640 shrinks it too much; 1280 is better but slower)
GROUND_RULE = False    # True: a floor bounce near the feet ends the streak at once (can mistake low foot touches for bounces)
CATS = ["foot", "thigh", "chest", "head", "hand", "arm", "unknown"]    # body-part groups shown on the stats card


@dataclass
class Options:
    video: str = "0"                     # file path, or a camera number
    save: bool = False                   # write out/<name>_tracked.mp4
    nowindow: bool = False               # no preview window (needed on Colab)
    stride: Optional[int] = None         # use every n-th frame (default: automatic, about 30 fps)
    dv: float = DV_THRESH
    ballsize: int = BALL_IMGSZ
    arms: bool = False                   # also allow arm and hand touches
    view: str = ""                       # "3way": draw the three ball-source charts
    snaps: bool = False                  # save a picture of every touch + one contact sheet
    smooth: bool = False                 # smooth the skeleton joints
    pose: str = "rtmpose"                # "rtmpose" or a YOLO pose weights file
    rtmmode: str = "balanced"            # RTMPose size: lightweight / balanced / performance
    ball: str = "yolo11n.pt"
    ballclass: int = 32
    noground: bool = False               # do not end the streak when the ball rests on the floor
    debug: bool = False                  # also write out/<name>_rejected.csv
    replay: bool = False                 # reuse out/<name>_cache.pkl instead of running the models


class Session:
    """State and logic for one video. update() takes the detections of one frame, draw() paints the overlay."""

    def __init__(self, o, name, fps, src_fps, stride, is_file):
        self.o, self.name, self.fps, self.src_fps, self.stride, self.is_file = o, name, fps, src_fps, stride, is_file
        self.tracker = BallTracker(fps)
        self.detector = TouchDetector(fps, dv_thresh=o.dv, allow_arms=o.arms)
        self.phys = PhysicsBall(fps)
        self.smoother = PoseSmoother(fps, smooth=o.smooth)         # always fixes left/right flips; smooths joints with --smooth
        self.fused = FusedBall()
        self.ftrail = deque(maxlen=14)                             # trail of the drawn ball ring
        self.hist = {k: [] for k in ("raw", "kal", "phys")}        # ball estimates of every frame (comparison at the end)
        self.events = []                                           # every touch (for the statistics)
        self.meas = []                                             # (frame, x, y, diameter) of every SEEN ball (gravity scale check)
        self.cur_apex = float("inf")                               # highest point of the current flight
        self.raw_buf, self.tiles = deque(maxlen=24), []            # --snaps: last raw frames, small pictures of each touch
        self.snapdir = f"out/{name}_snaps"
        if o.snaps:
            os.makedirs(self.snapdir, exist_ok=True)
        self.ball_csv = None
        if o.view == "3way":
            self.ball_file = open(f"out/{name}_ball.csv", "w", newline="")
            self.ball_csv = csv.writer(self.ball_file)
            self.ball_csv.writerow(["frame", "yolo_x", "yolo_y", "kalman_x", "kalman_y", "physics_x", "physics_y",
                                    "fused_x", "fused_y", "fused_sigma_px"])
        self.log = open(f"out/{name}_touches.csv", "w", newline="")
        self.touch_csv = csv.writer(self.log)
        self.touch_csv.writerow(["n", "time_s", "frame", "body_part", "distance_px", "impact_ms", "ball_speed_after_kmh", "streak", "sure"])
        self.ground_y, self.speed_s = None, 0.0
        self.touches = self.streak = self.best = self.drops = 0
        self.last_touch = -10 ** 9
        self.by_part = Counter()
        self.flash, self.flash_text, self.flash_until = None, "", 0     # last touch, shown for a moment
        self.last_kps = self.last_kconf = None                     # last good skeleton (reused when the person is lost briefly)
        self.last_kps_frame, self.ground_run = -10 ** 9, 0
        self.hidden, self.view = False, {}

    # ---------- helpers ----------
    def set_fps(self, fps):
        """Webcam: use the real measured frame rate."""
        self.fps = fps
        self.tracker.dt = self.detector.dt = self.phys.dt = 1.0 / fps

    def remember(self, frame_i, frame):
        """--snaps: keep an untouched copy of the frame (before anything is drawn on it)."""
        self.raw_buf.append((frame_i, frame.copy()))

    def reset(self):
        self.touches = self.streak = self.best = self.drops = 0
        self.by_part.clear()

    def _time(self, frame):
        return (frame - 1) * self.stride / self.src_fps if self.is_file else frame * self.tracker.dt

    # ---------- per frame: logic ----------
    def update(self, frame_i, kps, kconf, feet, fconf, dets):
        tracker, fused, o = self.tracker, self.fused, self.o
        fps = self.fps
        # 1. skeleton: fix left/right flips, find the ground line
        if kps is not None:
            flips0 = self.smoother.flips
            kps, kconf = self.smoother.step(kps, kconf)
            if feet is not None and self.smoother.flips != flips0:        # swapped back: swap the foot points too
                for l, r in ((0, 1), (2, 3), (4, 5)):
                    feet[[l, r]], fconf[[l, r]] = feet[[r, l]].copy(), fconf[[r, l]].copy()
            ank = [kps[j][1] for j in (15, 16) if kconf[j] > 0.3]
            if ank:                                                       # ground line from the lowest ankle
                self.ground_y = max(ank) if self.ground_y is None else 0.95 * self.ground_y + 0.05 * max(ank)
        kps_e, kconf_e = kps, kconf                                       # extended skeleton: 17 body points + 6 foot points (RTMPose)
        if kps is not None and feet is not None:
            kps_e, kconf_e = np.vstack([kps, feet]), np.concatenate([kconf, fconf])
        kps_l, kconf_l = kps_e, kconf_e                                   # skeleton used for the touch logic
        if kps is not None:
            self.last_kps, self.last_kconf, self.last_kps_frame = kps_e, kconf_e, frame_i
        elif self.last_kps is not None and frame_i - self.last_kps_frame <= 0.6 * fps:
            kps_l, kconf_l = self.last_kps, self.last_kconf               # person lost for a moment: keep the last skeleton

        # 2. ball: Kalman filter, physics fit, fusion
        pos, measured = tracker.step(dets)
        if tracker.last_det is not None:
            self.meas.append((frame_i, tracker.last_det[0], tracker.last_det[1], tracker.last_det[2]))
        raw = tuple(max(dets, key=lambda d: d[3])[:2]) if dets else None  # YOLO alone: its best detection
        ph = self.phys.step(frame_i, tracker.last_det, tracker.diam, tracker.px_per_m)
        fused.step(tracker.last_det, pos, tracker.P if tracker.x is not None else None, ph, self.phys, tracker.diam, tracker.lost)
        for key, p in (("raw", raw), ("kal", pos), ("phys", ph)):
            self.hist[key].append(p)
        if self.ball_csv:
            self.ball_csv.writerow([frame_i] + [("%.1f" % v) if p else "" for p in (raw, pos, ph) for v in (p if p else (0, 0))]
                                   + (["%.1f" % fused.fused[0], "%.1f" % fused.fused[1], "%.2f" % fused.sigma] if fused.fused is not None else ["", "", ""]))

        # 3. touch detection
        event = None
        if pos is None:
            self.detector.clear()
        else:
            event = self.detector.push(frame_i, pos, kps_l, kconf_l, tracker.diam, tracker.px_per_m, measured)
            v = tracker.x[2:4] / tracker.px_per_m
            self.speed_s = 0.7 * self.speed_s + 0.3 * float(np.linalg.norm(v)) * 3.6
        # a touch with no skeleton ('unknown') is only believed when the ball is clearly above the floor and the person was lost < 3 s
        if event and event["part"] == "unknown" and (self.ground_y is None or event["ball"][1] > self.ground_y - 0.6 * (tracker.diam or 30)
                                                     or frame_i - self.last_kps_frame > 3 * fps):
            event = None
        # ball resting or rolling on the floor = the juggle is over (counted after a short moment)
        if pos is not None and measured and self.ground_y is not None and self.streak > 0 and not o.noground:
            slow = float(np.linalg.norm(tracker.x[2:4])) / tracker.px_per_m < 2.0
            self.ground_run = self.ground_run + 1 if (pos[1] > self.ground_y - 0.35 * tracker.diam and slow) else 0
        elif pos is None or measured:
            self.ground_run = 0
        if pos is not None and measured:
            self.cur_apex = min(self.cur_apex, pos[1])                    # highest point (smallest y) of this flight

        # 4. a touch (or a bounce on the floor = drop)
        if event:
            on_ground = GROUND_RULE and (self.ground_y is not None and event["ball"][1] > self.ground_y - 0.12 * tracker.diam
                                         and event["vy_before"] > 0 > event["vy_after"] and self.streak > 0)
            if on_ground:
                self.best, self.drops = max(self.best, self.streak), self.drops + 1
                self.flash_text, self.flash_until = f"DROP ({self.streak})", frame_i + int(0.8 * fps)
                self.streak = 0
            else:
                self._count_touch(frame_i, event)

        # 5. the streak ends when there is no touch for a while
        self.hidden = pos is None or tracker.lost > 3                    # ball not seen for a moment: more patience before a drop
        gap_limit = (STREAK_GAP_S + (1.0 if self.hidden else 0.0)) * fps
        if self.streak > 0 and (frame_i - self.last_touch > gap_limit or self.ground_run >= max(3, round(0.4 * fps))):
            self.best, self.drops = max(self.best, self.streak), self.drops + 1
            self.flash_text, self.flash_until = f"DROP ({self.streak})", frame_i + int(0.8 * fps)
            self.streak, self.ground_run = 0, 0
        self.view = {"kps": kps, "kconf": kconf, "kps_e": kps_e, "kconf_e": kconf_e, "pos": pos}

    def _count_touch(self, frame_i, event):
        tracker = self.tracker
        self.touches += 1
        self.streak += 1
        self.last_touch = frame_i
        part = simple_label(event["part"])
        self.by_part[part.split()[-1]] += 1
        self.flash, self.flash_text, self.flash_until = event, part.upper(), frame_i + int(0.8 * self.fps)
        t_s = self._time(event["frame"])
        self.touch_csv.writerow([self.touches, f"{t_s:.2f}", event["frame"], part, f"{event['dist_px']:.0f}", f"{event['dv']:.1f}",
                                 f"{event['speed_after'] * 3.6:.0f}", self.streak, "yes" if event["sure"] else "unsure"])
        self.log.flush()
        apex_m = ((self.ground_y - self.cur_apex) / tracker.px_per_m
                  if (self.ground_y is not None and self.cur_apex < float("inf") and tracker.px_per_m) else None)
        self.events.append({"n": self.touches, "t": t_s, "frame": event["frame"], "part": part, "sure": event["sure"], "kmh": event["speed_after"] * 3.6,
                            "streak": self.streak, "apex": apex_m})
        self.cur_apex = float("inf")
        if self.o.snaps:
            snap = next((f for i, f in self.raw_buf if i == event["frame"]), None)
            if snap is not None:
                self._save_snap(snap, event, self.touches, t_s)

    def _save_snap(self, raw, ev, n, t_s):
        """Picture of the contact: crop around the ball at the exact contact frame, touched body zone marked."""
        diam = self.tracker.diam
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
        tile = np.zeros((360, 360, 3), np.uint8)
        k = 360 / max(crop.shape[:2])
        small = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
        tile[:small.shape[0], :small.shape[1]] = small
        cv2.rectangle(tile, (0, 0), (360, 30), (0, 0, 0), -1)
        cv2.putText(tile, f"#{n} {t_s:.2f}s {ev['part']}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 255, 255) if ev["sure"] else (120, 120, 255), 2, cv2.LINE_AA)
        cv2.imwrite(f"{self.snapdir}/{n:02d}_{ev['part'].replace(' ', '_')}.jpg", tile)
        self.tiles.append(tile)

    # ---------- per frame: drawing ----------
    def draw(self, frame_i, frame):
        v, tracker, fused = self.view, self.tracker, self.fused
        sc = max(1.0, frame.shape[1] / 1280)
        if v["kps"] is not None:
            overlay.skeleton(frame, v["kps"], v["kconf"], overlay.EDGES, toe_points(v["kps_e"], v["kconf_e"]))
        if tracker.diam:                                                  # ONE ring: the best combined estimate (Kalman if fusion has none)
            best_pos = tuple(fused.fused) if fused.fused is not None else v["pos"]
            self.ftrail.append(best_pos)
            overlay.ball(frame, self.ftrail, best_pos, tracker.diam)
        is_drop = self.flash_text.startswith("DROP")
        if self.flash is not None and frame_i < self.flash_until and not is_drop:      # where and with what the ball was touched
            p0, p1 = self.flash["seg"]
            cv2.line(frame, tuple(map(int, p0)), tuple(map(int, p1)), overlay.ACCENT, 8, cv2.LINE_AA)
            cv2.circle(frame, tuple(map(int, self.flash["ball"])), int((tracker.diam or 30) / 2) + 22, overlay.ACCENT, 2, cv2.LINE_AA)
            overlay.tag(frame, f"#{self.touches} {self.flash_text}", self.flash["ball"], sc, self.flash["sure"])
        elif frame_i < self.flash_until and is_drop:
            overlay.banner(frame, self.flash_text, sc)
        overlay.stats_card(frame, sc, self.streak, self.best, self.touches, self.drops, self.by_part, CATS, self.speed_s)
        if self.o.view == "3way":
            overlay.dist_panels(frame, fused, sc)
        if self.hidden and self.streak > 0:
            overlay.note(frame, "BALL HIDDEN", sc)

    # ---------- end of video: summary files ----------
    def finish(self, n_frames):
        o, name = self.o, self.name
        if n_frames == 0:
            print("\nWARNING: no frame could be read from the video, so nothing was processed. Check the file.")
        self.best = max(self.best, self.streak)
        self.log.close()
        return n_frames

    def report(self):
        o, name = self.o, self.name
        print(f"RESULT {name}: touches = {self.touches}, best streak = {self.best}, drops = {self.drops}")
        print("  by body part:", dict(self.by_part))
        print(f"  every touch with time and body part: out/{name}_touches.csv")
        if self.ball_csv:
            self.ball_file.close()
            self._print_ball_comparison()
        if self.events:
            self._write_stats()
        if o.debug:
            self._write_rejected()
        if o.snaps and self.tiles:
            self._write_sheet()

    def _print_ball_comparison(self):
        def jitter(seq):                                  # median frame-to-frame change of velocity (px)
            d = [np.linalg.norm(np.array(seq[k + 1]) - 2 * np.array(seq[k]) + np.array(seq[k - 1]))
                 for k in range(1, len(seq) - 1) if None not in (seq[k - 1], seq[k], seq[k + 1])]
            return float(np.median(d)) if d else float("nan")
        print("  --- ball estimate comparison (frames with an estimate, smoothness: lower = smoother) ---")
        for key, label in (("raw", "YOLO alone"), ("kal", "Kalman filter"), ("phys", "Physics fit")):
            print(f"  {label:14s} frames {sum(p is not None for p in self.hist[key]):5d}   jitter {jitter(self.hist[key]):5.1f} px")
        print(f"  per-frame positions: out/{self.name}_ball.csv")

    def _write_stats(self):
        ev, lines = self.events, []
        add = lambda s: (lines.append(s), print("  " + s))
        n_sure = sum(e["sure"] for e in ev)
        add(f"touches {len(ev)} (sure {n_sure}, unsure {len(ev) - n_sure}),  best streak {self.best},  drops {self.drops}")
        runs, cur = [], 0
        for e in ev:                                      # streak lengths from the touch list
            if e["streak"] == 1 and cur:
                runs.append(cur)
            cur = e["streak"]
        runs.append(cur)
        add(f"streaks: {runs}")
        left = sum(e["part"].startswith("left") for e in ev)
        right = sum(e["part"].startswith("right") for e in ev)
        add(f"left side {left}, right side {right}, centre (head, chest, unknown) {len(ev) - left - right}")
        gaps = [b["t"] - a["t"] for a, b in zip(ev, ev[1:]) if b["streak"] == a["streak"] + 1]
        if gaps:
            med = float(np.median(gaps))
            add(f"time between touches: median {med:.2f} s, fastest {min(gaps):.2f} s, slowest {max(gaps):.2f} s, "
                f"steadiness {100 * float(np.std(gaps)) / med:.0f}% (lower = steadier rhythm)")
        ap = [e["apex"] for e in ev if e["apex"] is not None and e["apex"] > 0]
        if ap:
            add(f"ball height above the ankle line before a touch: median {np.median(ap):.2f} m, highest {max(ap):.2f} m")
        kmh = [e["kmh"] for e in ev]
        add(f"ball speed after a touch: median {np.median(kmh):.0f} km/h, fastest {max(kmh):.0f} km/h (rough: depends on the camera angle)")
        sc = summarize(flight_scales(self.meas, [e["frame"] for e in self.events], self.fps))
        if sc:
            add(f"scale check ({sc[0]} flights): gravity says {sc[1]:.0f} px/m, ball size says {sc[2]:.0f} px/m "
                f"(ratio {sc[3]:.2f}, spread {sc[4]:.2f}; 1.00 = the speeds in km/h are right)")
            if sc[4] < 0.15 and not 0.8 <= sc[3] <= 1.25:
                add(f"WARNING: the two scales disagree consistently. Possible causes: a slow-motion file (real time per frame "
                    f"would be about {sc[3] ** 0.5:.2f}x what the program assumes), a ball that is not size 5, or a tilted camera. "
                    f"Speeds in km/h and heights in m are not reliable for this clip.")
        add(f"left/right flips of the skeleton fixed: {self.smoother.flips}")
        open(f"out/{self.name}_stats.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print(f"  statistics saved: out/{self.name}_stats.txt")

    def _write_rejected(self):
        rows = self.detector.rejected
        with open(f"out/{self.name}_rejected.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "frame", "why", "speed_change_ms", "nearest_part", "distance_px", "ball_width_px", "leg_moving",
                        "skeleton", "ball_x", "ball_y"])
            for r in rows:
                w.writerow([f"{self._time(r['frame']):.2f}", r["frame"], r["why"], f"{r['dv']:.1f}", r["part"], f"{r['dist_px']:.0f}",
                            f"{r['diam_px']:.0f}", "yes" if r["active"] else "no", "yes" if r["pose"] else "NO",
                            f"{r['ball'][0]:.0f}", f"{r['ball'][1]:.0f}"])
        print(f"  not counted: {len(rows)} speed changes, see out/{self.name}_rejected.csv")

    def _write_sheet(self):
        cols = 6
        rows = (len(self.tiles) + cols - 1) // cols
        sheet = np.zeros((rows * 360, cols * 360, 3), np.uint8)
        for k, tile in enumerate(self.tiles):
            sheet[(k // cols) * 360:(k // cols + 1) * 360, (k % cols) * 360:(k % cols + 1) * 360] = tile
        cv2.imwrite(f"out/{self.name}_sheet.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"  contact sheet: out/{self.name}_sheet.jpg   single pictures: {self.snapdir}/")


# ---------------------------------------------------------------------------------------------------- run
def _load_cache(path, o):
    if not os.path.exists(path):
        sys.exit(f"\nERROR: --replay needs {path} (it is written by every normal run). Run once without --replay first, on the GPU.")
    with open(path, "rb") as f:
        data = pickle.load(f)
    meta = data["meta"]
    if o.stride is not None and o.stride != meta["stride"]:
        sys.exit(f"\nERROR: the cache was made with stride {meta['stride']}, but --stride={o.stride} was given. Remove --stride or run without --replay.")
    print(f"REPLAY: using {path} ({len(data['frames'])} frames; pose {meta.get('pose')}, ball {meta.get('ball')}, ballsize {meta.get('ballsize')})")
    return data["frames"], meta


def _find_labels(name):
    for p in (f"labels/{name}.txt", f"labels_{name}.txt"):
        if os.path.exists(p):
            return p
    return None


def run(o):
    is_file = not str(o.video).isdigit()
    src = o.video if is_file else int(o.video)
    name = os.path.splitext(os.path.basename(src))[0] if is_file else "webcam"
    cache_file = f"out/{name}_cache.pkl"
    fast = o.replay and o.nowindow and not (o.save or o.snaps)     # replay with no video work at all: seconds
    frames, meta = _load_cache(cache_file, o) if o.replay else ([], {})

    # ---- open the video (a fast replay does not need it) ----
    cap = None
    if not (fast and is_file and not os.path.exists(src)):
        if is_file and not os.path.exists(src):
            sys.exit(f"\nERROR: the video '{src}' is not there.\n  Folder: {os.getcwd()}\n"
                     "  On Colab: upload the video again (left panel > Files > upload). Colab forgets files after a restart.")
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sys.exit(f"\nERROR: could not open the video '{src}'. Is the file complete (not still uploading) and a normal .mp4?")
    src_fps = (cap.get(cv2.CAP_PROP_FPS) if (cap is not None and is_file) else meta.get("src_fps", 30.0)) or 30.0
    if src_fps < 1:
        src_fps = 30.0
    stride = (o.stride or meta.get("stride") or max(1, round(src_fps / 30))) if is_file else 1
    fps = src_fps / stride                                          # processed frames per real second
    print(f"source {src_fps:.0f} fps, stride {stride}, effective {fps:.0f} fps")
    os.makedirs("out", exist_ok=True)

    reader = detector = None
    if not o.replay:
        from .models import BallDetector, PoseReader
        reader = PoseReader(o.pose, o.rtmmode)
        detector = BallDetector(o.ball, o.ballclass, o.ballsize)
    sess = Session(o, name, fps, src_fps, stride, is_file)

    # ---- the frame loop ----
    writer, cache_out, frame_i, t_start, size = None, [], 0, time.time(), None
    blank = np.zeros((2, 2, 3), np.uint8)
    while True:
        if fast:
            if frame_i >= len(frames):
                break
            frame = blank
        else:
            ok, frame = cap.read()
            if not ok:
                break
            for _ in range(stride - 1):                             # skip frames (120 fps clips -> about 30 fps)
                cap.grab()
        frame_i += 1
        if o.snaps:
            sess.remember(frame_i, frame)
        if not is_file:
            sess.set_fps(1.0 / max(1e-3, (time.time() - t_start) / frame_i))
        if o.replay:                                                # saved model results of this frame (no model is run)
            rec = frames[frame_i - 1] if frame_i - 1 < len(frames) else {"kps": None, "kconf": None, "feet": None, "fconf": None, "dets": []}
            kps, kconf, feet, fconf = (None if rec[k] is None else rec[k].copy() for k in ("kps", "kconf", "feet", "fconf"))
            dets = list(rec["dets"])
        else:
            kps, kconf, feet, fconf = reader.read(frame)
            dets = detector.detect(frame)
            cache_out.append({"kps": None if kps is None else kps.copy(), "kconf": None if kconf is None else kconf.copy(),
                              "feet": None if feet is None else feet.copy(), "fconf": None if fconf is None else fconf.copy(), "dets": dets})
        sess.update(frame_i, kps, kconf, feet, fconf, dets)
        if not fast:
            sess.draw(frame_i, frame)
        h, w = frame.shape[:2]
        size = (w, h)
        if o.save:
            if writer is None:
                writer = cv2.VideoWriter(f"out/{name}_tracked.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if not o.nowindow:
            cv2.imshow("Football Tracker (q quit, r reset)", frame if h <= 900 else cv2.resize(frame, (int(w * 900 / h), 900)))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                sess.reset()
        elif frame_i % 100 == 0:
            print(f"  frame {frame_i}: touches {sess.touches}")

    # ---- the end: cache, tables, statistics, score ----
    sess.finish(frame_i)
    if not o.replay and frame_i > 0:                                # model results of every frame: re-run the logic any time with --replay
        meta = {"pose": reader.name, "ball": o.ball, "ballsize": o.ballsize, "stride": stride, "src_fps": src_fps, "frames": frame_i,
                "size": size}
        with open(cache_file, "wb") as f:
            pickle.dump({"meta": meta, "frames": cache_out}, f)
        print(f"  model results saved: {cache_file}  (re-run the logic any time with: python track.py {os.path.basename(str(src))} --replay)")
    sess.report()
    if cap is not None:
        cap.release()
    if writer:
        writer.release()
    labels = _find_labels(name) if is_file else None
    if labels:                                                      # hand labels exist: score the touches against them
        from .scoring import print_score
        print(f"\n--- score against {labels} ---")
        print_score(labels, [f"out/{name}_touches.csv"])
    if not o.nowindow:
        cv2.destroyAllWindows()
    return sess
