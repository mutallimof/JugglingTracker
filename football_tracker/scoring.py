"""Scores touch tables against YOUR hand labels.

Label file, one line per touch, by VIDEO TIME in seconds:
    15.37 chest
    20.71 right thigh
    10.64 fake          <- the program shows a touch here, but nobody touched the ball
    9.40 missed         <- optional: a real touch, body part unknown (counts only for 'found')
A label matches the nearest touch within 0.15 s. 'knee' counts as thigh and 'shin' as foot.
"""
import csv
import re

TOL = 0.15      # seconds


def norm(p):
    p = p.strip().lower().replace("knee", "thigh").replace("shin", "foot")
    return re.sub(r"\s+", " ", p)


def kind(p):
    """Body part without the side."""
    return p.replace("left ", "").replace("right ", "")


def read_labels(path):
    out = []
    for line in open(path, encoding="utf-8-sig"):
        m = re.match(r"^(\d+(?:\.\d+)?)\s*[, ;:]\s*(.+)$", line.strip())
        if m:
            out.append((float(m.group(1)), norm(m.group(2))))
    return out


def read_touches(path):
    return [(float(r["time_s"]), norm(r["body_part"])) for r in csv.DictReader(open(path, encoding="utf-8"))]


def score(labels, touches):
    """-> dict with counts and the lists of wrong / missing / fake touches."""
    real = [(t, p) for t, p in labels if p not in ("fake", "missed")]
    fake = [t for t, p in labels if p == "fake"]
    missed = [t for t, p in labels if p == "missed"]
    exact = typ = found = 0
    wrong, not_found = [], []
    for t, p in real:
        near = min(touches, key=lambda x: abs(x[0] - t), default=None)
        if near is None or abs(near[0] - t) > TOL:
            not_found.append(t)
            continue
        found += 1
        exact += near[1] == p
        typ += kind(near[1]) == kind(p)
        if near[1] != p:
            wrong.append((t, near[1], p))
    return {"n_labels": len(labels), "n_real": len(real), "n_fake": len(fake), "n_missed": len(missed), "found": found,
            "exact": exact, "kind": typ, "wrong": wrong, "not_found": not_found, "n_touches": len(touches),
            "fake_shown": [t for t in fake if any(abs(x[0] - t) <= TOL for x in touches)],
            "missed_found": [t for t in missed if any(abs(x[0] - t) <= TOL for x in touches)]}


def print_score(label_path, touch_paths):
    labels = read_labels(label_path)
    print(f"{len(labels)} labels: {sum(p not in ('fake', 'missed') for _, p in labels)} with a body part, "
          f"{sum(p == 'fake' for _, p in labels)} fake, {sum(p == 'missed' for _, p in labels)} real-but-missed\n")
    for path in touch_paths:
        s = score(labels, read_touches(path))
        n = max(1, s["n_real"])
        print(f"== {path}   ({s['n_touches']} touches in the file)")
        print(f"   labelled touches found: {s['found']}/{s['n_real']}   body part exactly right (side too): {s['exact']}/{s['n_real']} = "
              f"{100 * s['exact'] / n:.0f}%   right kind (foot/thigh/chest/head): {s['kind']}/{s['n_real']} = {100 * s['kind'] / n:.0f}%")
        if s["n_fake"]:
            print(f"   fake touches still shown: {len(s['fake_shown'])}/{s['n_fake']}  {[round(t, 2) for t in s['fake_shown']]}")
        if s["n_missed"]:
            print(f"   real touches that were missed and are now found: {len(s['missed_found'])}/{s['n_missed']}")
        for t, got, want in s["wrong"]:
            print(f"   wrong: {t:.2f}: program '{got}', you '{want}'")
        if s["not_found"]:
            print("   no touch near:", [round(t, 2) for t in s["not_found"]])
        print()
