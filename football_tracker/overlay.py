"""Overlay drawing (OpenCV only, no extra fonts or files): skeleton, ball ring, stats card, touch tags and the
three ball-source charts on the right edge. Colours are BGR.

Layout: round badge with the juggle count (top left), stats card below it, charts on the right edge."""
import cv2
import numpy as np

DARK, WHITE, MUTED, LIGHT, ACCENT = (30, 26, 24), (250, 250, 250), (170, 170, 170), (235, 235, 235), (120, 230, 170)
SRC_COL = {"yolo": (200, 130, 75), "kalman": (90, 190, 90), "physics": (70, 80, 235), "fused": (245, 245, 245)}
F, FD, FC = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX_SMALL


def tx(img, s, xy, font, scale, col, th=1, anchor="l"):
    (w, _h), _ = cv2.getTextSize(s, font, scale, th)
    x, y = xy
    if anchor == "c":
        x -= w / 2
    elif anchor == "r":
        x -= w
    cv2.putText(img, s, (int(x), int(y)), font, scale, col, th, cv2.LINE_AA)


def fit(img, s, xy, font, scale, col, maxw, th=1):
    """Draw text, shrinking it until it fits into maxw pixels (so nothing runs over the card edge)."""
    while scale > 0.25 and cv2.getTextSize(s, font, scale, th)[0][0] > maxw:
        scale -= 0.02
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), font, scale, col, th, cv2.LINE_AA)


def rrect(img, x, y, w, h, r, col, alpha=1.0):
    """Rounded, semi-transparent rectangle."""
    x, y, w, h, r = int(x), int(y), int(w), int(h), int(r)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(m, (x + r, y), (x + w - r, y + h), 255, -1)
    cv2.rectangle(m, (x, y + r), (x + w, y + h - r), 255, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    a = (m.astype(np.float32) / 255 * alpha)[..., None]
    img[:] = (img * (1 - a) + np.array(col, np.float32) * a).astype(np.uint8)


# ---------------------------------------------------------------- skeleton: coloured limbs, white joints
# pairs of COCO keypoints that are drawn as limbs
EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
LIMB = {(5, 6): (160, 70, 150), (0, 5): (80, 190, 80), (0, 6): (0, 200, 255),
        (5, 7): (0, 215, 255), (7, 9): (230, 140, 30), (6, 8): (80, 190, 80), (8, 10): (120, 220, 120),
        (5, 11): (230, 140, 30), (6, 12): (0, 215, 255), (11, 12): (160, 70, 150),
        (11, 13): (235, 200, 80), (13, 15): (80, 190, 80), (12, 14): (60, 60, 230), (14, 16): (230, 140, 30)}


def skeleton(img, kps, kconf, edges=EDGES, toes=None):
    lw = max(3, int(img.shape[1] / 330))
    for a, b in edges:
        if kconf[a] > 0.3 and kconf[b] > 0.3:
            p, q = tuple(map(int, kps[a])), tuple(map(int, kps[b]))
            cv2.line(img, p, q, (20, 20, 20), lw + 2, cv2.LINE_AA)
            cv2.line(img, p, q, LIMB.get((a, b), WHITE), lw, cv2.LINE_AA)
    for k in range(17):
        if kconf[k] > 0.3:
            c = (int(kps[k][0]), int(kps[k][1]))
            cv2.circle(img, c, lw + 2, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, c, lw + 1, (255, 255, 255), -1, cv2.LINE_AA)
    for a, toe in (toes or {}).values():                       # toe: real (RTMPose) or estimated
        cv2.line(img, tuple(map(int, a)), tuple(map(int, toe)), (20, 20, 20), lw + 2, cv2.LINE_AA)
        cv2.line(img, tuple(map(int, a)), tuple(map(int, toe)), (60, 90, 240), lw, cv2.LINE_AA)
        cv2.circle(img, (int(toe[0]), int(toe[1])), lw + 1, (255, 255, 255), -1, cv2.LINE_AA)


# ---------------------------------------------------------------- ball: ONE ring = the best combined estimate
def ball(img, trail, pos, diam):
    pts = list(trail)
    n = len(pts)
    for k in range(1, n):
        if pts[k - 1] is not None and pts[k] is not None:
            f = 0.25 + 0.75 * k / n
            col = tuple(int(c * f + 255 * (1 - f) * 0.3) for c in (60, 90, 240))
            cv2.line(img, tuple(map(int, pts[k - 1])), tuple(map(int, pts[k])), col, 2, cv2.LINE_AA)
    if pos is not None:
        r = int(diam / 2) + 6
        cv2.circle(img, (int(pos[0]), int(pos[1])), r + 2, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.circle(img, (int(pos[0]), int(pos[1])), r, (255, 255, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------- left side: badge with the streak + stats card
def stats_card(img, sc, streak, best, touches, drops, by_part, cats, speed_kmh):
    cx, cy, r = int(120 * sc), int(100 * sc), int(60 * sc)           # badge: high enough to leave a gap above the card
    ov = img.copy()
    cv2.circle(ov, (cx, cy), r, DARK, -1, cv2.LINE_AA)
    img[:] = cv2.addWeighted(ov, 0.80, img, 0.20, 0)
    frac = min(1.0, streak / max(best, 10, streak))
    cv2.ellipse(img, (cx, cy), (r, r), -90, 0, 360 * frac, ACCENT, max(4, int(6 * sc)), cv2.LINE_AA)
    tx(img, str(streak), (cx, cy + 14 * sc), FD, 1.9 * sc, WHITE, max(2, int(3 * sc)), "c")
    tx(img, "JUGGLES", (cx, cy + 38 * sc), F, 0.5 * sc, MUTED, 1, "c")
    x, y, w, h = int(40 * sc), int(200 * sc), int(330 * sc), int(168 * sc)
    rrect(img, x, y, w, h, 16 * sc, DARK, 0.80)
    for i, (lab, val) in enumerate((("BEST", max(best, streak)), ("TOUCHES", touches), ("DROPS", drops), ("KM/H", int(speed_kmh)))):
        yy = y + 32 * sc + i * 28 * sc
        tx(img, lab, (x + 20 * sc, yy), F, 0.6 * sc, MUTED)
        tx(img, str(val), (x + 160 * sc, yy), F, 0.7 * sc, WHITE, max(1, int(sc)))
    parts = "  ".join(f"{c.upper()} {by_part[c]}" for c in cats if by_part[c]) or "no touches yet"
    fit(img, parts, (x + 20 * sc, y + 152 * sc), F, 0.55 * sc, ACCENT, w - 40 * sc)


def tag(img, s, anchor, sc, sure=True):
    """A small dark label with a leader line to the touch point."""
    (tw, th), _ = cv2.getTextSize(s, F, 0.65 * sc, 1)
    bx = float(np.clip(anchor[0] + 70 * sc, 10 * sc, img.shape[1] - tw - 40 * sc))
    by = float(np.clip(anchor[1] - 70 * sc, 40 * sc, img.shape[0] - 20 * sc))
    cv2.line(img, (int(anchor[0]), int(anchor[1])), (int(bx), int(by)), ACCENT if sure else MUTED, 1, cv2.LINE_AA)
    rrect(img, bx - 12 * sc, by - th - 12 * sc, tw + 24 * sc, th + 24 * sc, 10 * sc, DARK, 0.88)
    tx(img, s, (bx, by), F, 0.65 * sc, WHITE, 1)


def banner(img, s, sc):
    (tw, th), _ = cv2.getTextSize(s, FD, 1.4 * sc, 2)
    x, y = (img.shape[1] - tw) / 2, 110 * sc
    rrect(img, x - 26 * sc, y - th - 20 * sc, tw + 52 * sc, th + 44 * sc, 20 * sc, DARK, 0.88)
    tx(img, s, (x, y), FD, 1.4 * sc, WHITE, 2)


def note(img, s, sc):
    tx(img, s, (img.shape[1] / 2, 160 * sc), F, 0.7 * sc, WHITE, 1, "c")


# ---------------------------------------------------------------- right side: three charts + one line for the ring
CHARTS = (("yolo", "YOLO", "what the camera sees"),
          ("kalman", "KALMAN", "smoothed path"),
          ("physics", "PHYSICS", "fitted gravity arc"))
HIDDEN_SIGMA = 18.0          # px: when even the best estimate is this unsure, the ball counts as hidden


def dist_panels(img, fused, sc, span=36.0):
    """Three charts (same x axis = px offset from the ring, same height scale: taller and narrower = more certain).
    Dashed white line = the ring (best estimate). Dot = where this source puts the ball right now (its curve peak),
    so the gap between dot and dashed line shows how much that source disagrees. One plain line of text per chart.
    When no source really has the ball (hidden), everything turns grey and says so."""
    h, w = img.shape[:2]
    hidden = fused.fused is None or fused.sigma > HIDDEN_SIGMA
    cw, ch, gap = 280 * sc, 148 * sc, 12 * sc
    x0, y0 = w - cw - 36 * sc, 36 * sc
    xs = np.linspace(-span, span, 90)
    curves, top = {}, 1e-9
    if not hidden:
        for key, _t, _s in CHARTS:
            if key in fused.sources:
                m, s = fused.sources[key]
                off = m[0] - fused.fused[0]
                curves[key] = (np.exp(-0.5 * ((xs - off) / s) ** 2) / s, s, off)
                top = max(top, curves[key][0].max())
    for n, (key, title, sub) in enumerate(CHARTS):
        y = y0 + n * (ch + gap)
        rrect(img, x0, y, cw, ch, 16 * sc, DARK, 0.62 if hidden else 0.80)
        tw = cv2.getTextSize(title, F, 0.62 * sc, 1)[0][0]
        tx(img, title, (x0 + 16 * sc, y + 28 * sc), F, 0.62 * sc, MUTED if hidden else WHITE, 1)
        fit(img, sub, (x0 + 16 * sc + tw + 12 * sc, y + 28 * sc), F, 0.45 * sc, (120, 120, 120) if hidden else MUTED,
            cw - 32 * sc - tw - 12 * sc)
        gx, gw, gy, gh = x0 + 16 * sc, cw - 32 * sc, y + 44 * sc, 62 * sc            # curve band
        base = int(gy + gh)
        cv2.line(img, (int(gx), base), (int(gx + gw), base), (110, 110, 110), 1)
        mid = int(gx + gw / 2)
        for yy in range(int(gy), base, int(8 * sc)):                                    # dashed line = the ring
            cv2.line(img, (mid, yy), (mid, min(base, yy + int(4 * sc))), (150, 150, 150) if hidden else WHITE, 1)
        if hidden:
            tx(img, "ball hidden", (x0 + cw / 2, gy + gh / 2 + 6 * sc), F, 0.7 * sc, (140, 140, 140), 1, "c")
            tx(img, "waiting for the ball", (x0 + 16 * sc, y + 134 * sc), F, 0.55 * sc, (120, 120, 120), 1)
        elif key in curves:
            c, s, off = curves[key]
            pts = np.array([[gx + (x + span) / (2 * span) * gw, gy + gh - (v / top) * (gh - 4)] for x, v in zip(xs, c)], np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [np.vstack([pts, [[int(gx + gw), base], [int(gx), base]]])], SRC_COL[key])
            img[:] = cv2.addWeighted(ov, 0.28, img, 0.72, 0)
            cv2.polylines(img, [pts], False, SRC_COL[key], 2, cv2.LINE_AA)
            px = int(gx + (float(np.clip(off, -span, span)) + span) / (2 * span) * gw)       # the dot: this source, now
            py = int(gy + gh - (c.max() / top) * (gh - 4))
            cv2.circle(img, (px, py), int(6 * sc), (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), int(4.5 * sc), SRC_COL[key], -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), int(4.5 * sc), WHITE, 1, cv2.LINE_AA)
            fit(img, f"typical error {s:.0f} px", (x0 + 16 * sc, y + 134 * sc), F, 0.6 * sc, LIGHT, cw - 32 * sc)
        else:
            tx(img, "no estimate this frame", (x0 + 16 * sc, y + 134 * sc), F, 0.55 * sc, MUTED, 1)
    # the ring: one line under the charts
    y = y0 + 3 * (ch + gap)
    fh = 58 * sc
    rrect(img, x0, y, cw, fh, 14 * sc, DARK, 0.62 if hidden else 0.80)
    cv2.circle(img, (int(x0 + 30 * sc), int(y + fh / 2)), int(11 * sc), (140, 140, 140) if hidden else WHITE, 2, cv2.LINE_AA)
    if hidden:
        tx(img, "RING  hidden", (x0 + 56 * sc, y + fh / 2 + 6 * sc), F, 0.6 * sc, (140, 140, 140), 1)
    else:
        tx(img, "RING  all three combined", (x0 + 56 * sc, y + 24 * sc), F, 0.55 * sc, WHITE, 1)
        fit(img, f"typical error {fused.sigma:.0f} px", (x0 + 56 * sc, y + 46 * sc), F, 0.5 * sc, LIGHT, cw - 72 * sc)
