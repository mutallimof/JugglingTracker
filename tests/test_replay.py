"""Regression test with real data: replays the saved model results of IMG_9790 (no video, no models needed) and
checks that the touches are exactly the expected ones and that all hand labels are found with the right body part.
Run: python tests/test_replay.py"""
import csv
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from football_tracker.cli import parse
from football_tracker.pipeline import run
from football_tracker.scoring import read_labels, read_touches, score

work = tempfile.mkdtemp()
os.makedirs(os.path.join(work, "out"))
shutil.copy(os.path.join(HERE, "fixtures", "IMG_9790_cache.pkl"), os.path.join(work, "out"))
os.chdir(work)
run(parse(["IMG_9790.mp4", "--replay", "--nowindow"]))
got = read_touches("out/IMG_9790_touches.csv")
want = read_touches(os.path.join(HERE, "fixtures", "IMG_9790_touches_expected.csv"))
s = score(read_labels(os.path.join(ROOT, "labels", "IMG_9790.txt")), got)
os.chdir(ROOT)
shutil.rmtree(work, ignore_errors=True)
assert got == want, "touches differ from the expected list"
assert s["found"] == s["n_real"] and s["exact"] == s["n_real"], f"labels: {s['exact']}/{s['n_real']} exact"
print(f"ALL PASS: {len(got)} touches identical to the expected list, {s['exact']}/{s['n_real']} labels exact")
