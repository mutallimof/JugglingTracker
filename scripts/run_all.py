"""Runs track.py on several videos in ONE go and prints one summary table (also saved to out/summary.txt).
  python scripts/run_all.py                       -> every .mp4 in videos/
  python scripts/run_all.py IMG_9790.mp4 IMG_9789.mp4 --view=3way --snaps --debug     (flags are passed on to track.py)
  python scripts/run_all.py --replay              -> re-run the logic on all saved caches (no GPU, no models: seconds)
If labels/<video name>.txt exists, that video is also scored against it."""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

flags = [a for a in sys.argv[1:] if a.startswith("--")]
vids = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(glob.glob("videos/*.mp4") + glob.glob("*.mp4"))
if not vids:
    sys.exit("No .mp4 videos found in videos/.")
base = ["--nowindow"]
rows = []
for v in vids:
    print(f"\n=== {v} ===", flush=True)
    p = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "track.py"), v] + [f for f in flags if f != "--nowindow"] + base,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in p.stdout:                                    # show progress while it runs, keep everything for the summary
        lines.append(line)
        if line.startswith(("source", "pose model", "WARNING", "NOTE", "REPLAY", "ERROR", "  frame")):
            print(line, end="", flush=True)
    p.wait()
    out = "".join(lines)
    if p.returncode != 0:
        print(out[-1500:])
        rows.append((v, "FAILED", "", "", ""))
        continue
    res = re.search(r"RESULT .*?touches = (\d+), best streak = (\d+), drops = (\d+)", out)
    st = re.search(r"touches \d+ \(sure (\d+), unsure (\d+)\)", out)
    sc = re.search(r"body part exactly right.*?= (\d+)%.*?right kind.*?= (\d+)%", out)
    found = re.search(r"labelled touches found: (\d+/\d+)", out)
    rows.append((v, f"{res.group(1)} (sure {st.group(1) if st else '?'})" if res else "?", res.group(2) if res else "?", res.group(3) if res else "?",
                 f"found {found.group(1)}, part {sc.group(1)}%, kind {sc.group(2)}%" if sc and found else "no labels"))
    print("\n".join(l for l in out.splitlines() if l.startswith(("RESULT", "  touches", "  by body", "  not counted")) or "wrong:" in l or "fake" in l or "found" in l))
head = f"{'video':18s} {'touches':16s} {'best streak':12s} {'drops':6s} score vs your labels"
lines = [head] + [f"{v:18s} {t:16s} {b:12s} {d:6s} {s}" for v, t, b, d, s in rows]
print("\n" + "\n".join(lines))
os.makedirs("out", exist_ok=True)
open("out/summary.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
