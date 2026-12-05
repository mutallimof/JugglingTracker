"""Command line: python track.py VIDEO [flags]   (see README.md for what each flag does)."""
import argparse
from .pipeline import BALL_IMGSZ, DV_THRESH, Options, run


def parse(argv=None):
    p = argparse.ArgumentParser(prog="track.py", description="Juggling tracker: ball, touches, body part, streaks.")
    p.add_argument("video", nargs="?", default="0", help="video file, or a camera number (default 0)")
    p.add_argument("--save", action="store_true", help="write out/<name>_tracked.mp4")
    p.add_argument("--nowindow", action="store_true", help="no preview window (Colab)")
    p.add_argument("--stride", type=int, default=None, help="use every n-th frame (default: automatic, about 30 fps)")
    p.add_argument("--dv", type=float, default=DV_THRESH, help="minimum speed change in m/s that counts as a touch")
    p.add_argument("--ballsize", type=int, default=BALL_IMGSZ, help="ball detector input size")
    p.add_argument("--arms", action="store_true", help="allow arm and hand touches")
    p.add_argument("--view", default="", choices=["", "3way"], help="3way: draw the ball-source charts, write the ball csv")
    p.add_argument("--snaps", action="store_true", help="picture of every touch + contact sheet")
    p.add_argument("--smooth", action="store_true", help="smooth the skeleton")
    p.add_argument("--pose", default="rtmpose", help="rtmpose (default) or a YOLO pose file, e.g. yolo11m-pose.pt")
    p.add_argument("--rtmmode", default="balanced", choices=["lightweight", "balanced", "performance"])
    p.add_argument("--ball", default="yolo11n.pt", help="ball detector weights")
    p.add_argument("--ballclass", type=int, default=32, help="class id of the ball in the detector (32 = sports ball)")
    p.add_argument("--noground", action="store_true", help="do not end the streak when the ball rests on the floor")
    p.add_argument("--debug", action="store_true", help="also write out/<name>_rejected.csv")
    p.add_argument("--replay", action="store_true", help="reuse out/<name>_cache.pkl: no models, seconds instead of minutes")
    a = p.parse_args(argv)
    return Options(video=a.video, save=a.save, nowindow=a.nowindow, stride=a.stride, dv=a.dv, ballsize=a.ballsize, arms=a.arms,
                   view=a.view, snaps=a.snaps, smooth=a.smooth, pose=a.pose, rtmmode=a.rtmmode, ball=a.ball,
                   ballclass=a.ballclass, noground=a.noground, debug=a.debug, replay=a.replay)


def main(argv=None):
    run(parse(argv))
