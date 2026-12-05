# Football Tracker: solo juggling analysis with computer vision

![Demo: skeleton, ball, touch labels and juggle counter](docs/images/demo.gif)

Film yourself juggling a football. The program finds your **skeleton**, tracks the **ball**, detects every **touch**,
says **which body part** touched the ball (left/right foot, thigh, chest, head), counts the **juggle streak until a drop**,
and measures ball speed and rhythm. It draws everything on the video.

## Results
Scored against my hand labels (every touch checked by eye against the video, by video time):

| Clip | Labelled touches | Found | Body part exactly right | Note |
|---|---|---|---|---|
| IMG_9790 | 43 | 43 | 43 (100 %) | development clip: the rules were tuned on it |
| IMG_9789 | 26 | 26 | 25 (96 %) | not used for tuning |
| IMG_5745 | 30 (+1 fake, +1 missed) | 30 | 28 (93 %) | not used for tuning; 1 fake touch shown, 1 chest touch missed |

IMG_9790 is a development result, not a benchmark. The other two are the honest numbers. Tables, contact sheets and tracked
videos of every run are in `results/`. The scores are reproducible: `python scripts/score_labels.py labels/IMG_9789.txt results/out/out_9789/IMG_9789_touches.csv`.

## How it works (short)
1. **Pose model** (RTMPose, fallback YOLO11m-pose): 17 body points + real toes and heels per frame.
2. **Ball detector** (YOLO11n): ball position per frame. It misses the ball in about 1 of 6 frames.
3. **Ball tracking**: a Kalman filter with gravity and a ballistic (physics) fit fill the gaps; a fusion step combines both with YOLO.
4. **Touch detection**: a touch is a sudden velocity change that gravity cannot explain. The contact point is where the paths before and after meet.
5. **Body part**: the body zone (thigh, shin, foot, chest, head) nearest to the contact point, with two rules that use leg motion for close calls.

More detail: [docs/GUIDE.md](docs/GUIDE.md).

## Install
Python 3.10+ is needed. An NVIDIA GPU is strongly recommended for the AI models (Google Colab's free T4 works).
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```
Careful: install only **one** of `onnxruntime-gpu` / `onnxruntime`. Having both makes RTMPose run on the CPU (about 10x slower);
the program prints a warning if that happens. The YOLO weights (`yolo11n.pt`, `yolo11m-pose.pt`) download automatically on first use,
or put them in `models/`.

## Run
```bash
python tests/test_simulation.py                          # check the logic, no video needed
python track.py videos/IMG_9790.mp4 --save --nowindow    # analyse a video -> out/
python track.py videos/IMG_9790.mp4 --replay --nowindow  # re-run only the logic on saved model results (seconds)
```
Outputs in `out/`: `<name>_tracked.mp4`, `<name>_touches.csv`, `<name>_stats.txt`, and with `--snaps` a contact sheet of all touches.
All flags: `python track.py --help` or [docs/GUIDE.md](docs/GUIDE.md). For a free GPU use `notebooks/football_tracker_colab.ipynb`.

## Accuracy check with your own labels
Write `labels/<video name>.txt` with one line per touch by video time (`15.37 chest`, `20.71 right thigh`, `10.64 fake`).
The tracker then prints the score after every run, or run `python scripts/score_labels.py labels/IMG_9790.txt out/IMG_9790_touches.csv`.

## Project layout
```
track.py                 command-line entry point
football_tracker/        the code: models, ball, body, touches, pipeline, overlay, scoring, cli
scripts/                 run several videos, score labels, compare pose models, evaluate ball fusion, preview the overlay
tests/                   simulated-juggler tests + a regression test on saved real data
labels/                  hand labels
notebooks/               Google Colab notebook
docs/                    guide
archive/                 an earlier version with the YOLO11m pose model and its results
```

## Honest limits
- The ball detector is the generic COCO "sports ball" class; a custom-trained detector would help with blurred or hidden balls.
- Ball speed in km/h is approximate (assumes a side-on camera and a size-5 ball).

## Acknowledgements
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) (OpenMMLab) and [rtmlib](https://github.com/Tau-J/rtmlib) for the body, toe and heel keypoints.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) for the ball detector and the fallback pose model.
- The physics (Kalman filter with gravity, ballistic fit, covariance intersection) follows standard textbook methods.

## Third-party software
This project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), [rtmlib](https://github.com/Tau-J/rtmlib) / RTMPose (Apache-2.0),
ONNX Runtime, OpenCV and NumPy. They are installed with pip and are not part of this repository; check their licences before commercial use.

## Author and licence
Written by Fikrat Mutallimov, 2026. Released under the [MIT License](LICENSE).
