"""Draws the overlay once on a made-up frame (no video, no models needed): python scripts/overlay_preview.py
-> previews/hud_preview.png (normal) and previews/hud_preview_hidden.png (ball hidden)"""
from collections import deque

import cv2
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from football_tracker import overlay as hud
from football_tracker.ball import FusedBall

W, H = 1920, 1080
sc = max(1.0, W / 1280)


def frame(hidden):
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = 120 + 40 * (yy / H); img[..., 1] = 150 + 30 * (yy / H); img[..., 2] = 150 - 40 * (yy / H)    # soft grey-green "grass/sky"
    img = cv2.GaussianBlur((img.astype(np.int16) + np.random.default_rng(1).integers(-12, 12, img.shape)).clip(0, 255).astype(np.uint8), (0, 0), 2)
    k = np.zeros((17, 2)); c = np.ones(17)       # a person (COCO 17 keypoints) with the right leg lifted
    k[0] = (960, 330); k[5] = (900, 420); k[6] = (1020, 420); k[7] = (870, 520); k[8] = (1055, 520); k[9] = (860, 610); k[10] = (1070, 610)
    k[11] = (925, 620); k[12] = (995, 620); k[13] = (915, 770); k[14] = (1040, 700); k[15] = (905, 930); k[16] = (1060, 790)
    for i in (1, 2, 3, 4): k[i] = k[0] + (0, 0)
    hud.skeleton(img, k, c, hud.EDGES, {"l": (k[15], k[15] + (40, 14)), "r": (k[16], k[16] + (36, 10))})
    f = FusedBall()
    class P: rms, npts = 2.2, 7
    if hidden:
        f.fused, f.sigma, f.sources, f.share = (1100.0, 640.0), 24.0, {}, {}        # ball unseen for several frames
    else:
        # the three sources disagree a little, like in a real frame
        f.step((1106, 636, 84, 0.7), (1100, 642), np.diag([30.0, 30.0, 1e3, 1e3]), (1096, 644), P, 84, 0)
        trail = deque([(1180 - 10 * i, 520 + 14 * i) for i in range(13, -1, -1)], maxlen=14)
        hud.ball(img, trail, (1100, 640), 84)
        cv2.line(img, (1040, 700), (1088, 652), hud.ACCENT, 8, cv2.LINE_AA)
        hud.tag(img, "#18 RIGHT THIGH", (1088, 652), sc, False)
    hud.stats_card(img, sc, 18, 21, 43, 0, {"foot": 20, "thigh": 18, "chest": 1, "head": 2}, ["foot", "thigh", "chest", "head"], 11)
    hud.dist_panels(img, f, sc)
    return img


os.makedirs("previews", exist_ok=True)
cv2.imwrite("previews/hud_preview.png", frame(False))
cv2.imwrite("previews/hud_preview_hidden.png", frame(True))
print("saved previews/hud_preview.png and previews/hud_preview_hidden.png")
