# Guide: how to run it and how it works

## 1. What it does
You film yourself juggling. The program produces: a video with skeleton, ball, juggle counter and the body part of every
touch; `out/<name>_touches.csv` (one row per touch); `out/<name>_stats.txt` (balance, rhythm, ball height and speed);
optionally a picture of every touch and one contact sheet to check the labels in a minute.

| Part | Kind | Job |
|---|---|---|
| Pose model (RTMPose, fallback YOLO11m-pose) | AI | 17 body points + real toes and heels per frame |
| Ball detector (YOLO11n, "sports ball") | AI | ball position per frame (misses it in ~17 % of frames) |
| Kalman filter | maths | smooth ball path with gravity, bridges short gaps |
| Physics fit | maths | one gravity curve through the last frames, second opinion |
| Touch detector | maths | a touch = velocity change gravity cannot explain |

## 2. Commands (run from the project folder)
```
python tests/test_simulation.py          # logic check with a simulated juggler, 5 s, no video needed
python tests/test_replay.py              # regression check with real saved data, 2 s
python track.py videos/IMG_9790.mp4 --save --nowindow --ballsize=1280 --view=3way --snaps --debug
python track.py videos/IMG_9790.mp4 --replay --nowindow     # re-run the logic on saved model results (2 s)
python scripts/run_all.py videos/IMG_9790.mp4 videos/IMG_9789.mp4 --save --snaps   # several videos + summary table
python scripts/score_labels.py labels/IMG_9790.txt out/IMG_9790_touches.csv
```

| Flag | Meaning |
|---|---|
| `--save` | write `out/<name>_tracked.mp4` |
| `--nowindow` | no preview window (needed on Colab) |
| `--ballsize=1280` | bigger ball-detector input: finds the small ball better, slower |
| `--view=3way` | draw the three ball-source charts, write `out/<name>_ball.csv` |
| `--snaps` | picture of every touch + `out/<name>_sheet.jpg` |
| `--debug` | write `out/<name>_rejected.csv`: every speed change that was NOT counted, with the reason |
| `--replay` | reuse `out/<name>_cache.pkl` (model results of the last normal run): no GPU, no models |
| `--pose=rtmpose` / `--pose=yolo11m-pose.pt` | pose model; `--rtmmode=lightweight/balanced/performance` |
| `--smooth` | smooth the skeleton (off by default) |
| `--arms` | allow arm/hand touches (off: arms hang next to the thigh and steal its touches) |
| `--noground` | do not end the streak when the ball rests on the floor |
| `--dv=1.5` | smallest speed change counted as a touch (default 2.0 m/s) |
| `--stride=2` | use every 2nd frame (default: automatic, about 30 fps) |
| `--ball=my_ball.pt --ballclass=0` | your own trained ball model |

Every normal run saves the model results of each frame to `out/<name>_cache.pkl`. After that you can change the
logic in `football_tracker/` and test it with `--replay` in seconds. That is how all tuning was done.

## 3. Code map (`football_tracker/`)
| File | Content |
|---|---|
| `models.py` | `PoseReader`, `BallDetector` (the only AI code, imported lazily) |
| `ball.py` | `BallTracker` (Kalman + gravity), `PhysicsBall`, `FusedBall` |
| `body.py` | skeleton clean-up, body zones (capsules), `classify_contact`, raised-leg logic |
| `touches.py` | `TouchDetector`: impulse detection, gap filling, filters, sure/unsure |
| `pipeline.py` | `Session` (per-frame logic and drawing) and `run()` (video loop, cache, outputs) |
| `overlay.py` | drawing only (skeleton, ball ring, stats card, charts) |
| `scoring.py` | compare touches with hand labels |
| `cli.py` | command-line flags |

## 4. How a touch is found and labelled
1. The ball is tracked per frame (YOLO detection, Kalman filter, physics fit, fused for display).
2. Around every frame a gravity path is fitted to the 0.12 s before and after. A velocity jump above `--dv` (and below
   20 m/s) is an impulse; touches within 0.25 s of the last one are ignored.
3. Gaps of 2-10 unseen frames are filled with a gravity path only if one path really fits; otherwise a touch
   probably happened inside the gap and it is kept.
4. The contact point is where the paths before and after meet. The nearest body zone wins, with two rules:
   a ball right on a shin/foot beats a raised-thigh bonus; two near-equal zones are decided by which leg moves more.
5. Touches far from the body are dropped; touches built on guessed frames or somewhat far from the body are `unsure`.
6. A streak ends after 2 s without a touch (3 s if the ball is hidden) or when the ball rests on the floor.

## 5. Reading the outputs
- `touches.csv`: `n, time_s, frame, body_part, distance_px, impact_ms, ball_speed_after_kmh, streak, sure`.
  `distance_px` near 0 = clear touch; `unknown` = no skeleton at that moment; speed is rough (assumes a side-on camera).
- `sheet.jpg`: one picture per touch, white line = touched zone. Fastest way to check the labels yourself.
- `stats.txt`: touches, streaks, left/right, rhythm, ball height, speed.


## 5b. Scale check from gravity
`stats.txt` has a line `scale check`: for every free flight between two touches a gravity curve is fitted to the seen ball
positions; its acceleration divided by 9.81 m/s^2 gives pixels per metre without using the ball size. It is compared with the
size-based scale (ball diameter / 0.22 m). Ratio about 1.00 = speeds in km/h and heights in m are right (IMG_9790: 0.97,
IMG_9789: 0.98). A consistent ratio far from 1 (IMG_5745: 0.25) prints a WARNING: probably a slow-motion file (real time per
frame shorter than assumed), a ball that is not size 5, or a tilted camera. It only reports; it never changes the touches.
Idea taken from the tennis-cv guide (calibrate from known physical quantities and cross-check), adapted to gravity.
Not adopted after testing on the three clips: a higher confidence needed to START a ball track (no gain, one wrong body part on IMG_9790).

## 6. Results and honesty
On `IMG_9790` (43 labelled touches) the current code finds 43/43 and labels all 43 correctly. The rules were tuned on
exactly these labels, so this is NOT evidence for new videos: label ~30 touches of another clip to measure real accuracy.
Earlier runs on the same clip: 86 % (first RTMPose run), 93 % (before the last two labelling rules).
Known limits: one camera (a raised thigh pointing at the camera is ambiguous), the ball detector misses fast or blurred
balls, one person in the picture.

