"""Compares three pose models on a few moments of your video (does the skeleton find the raised leg, the ankle, the toes?):
   A  yolo11n-pose  (what the tracker uses now)       B  yolo11m-pose  (bigger)       C  RTMPose Halpe26 (rtmlib, has toes + heels)
Run (needs rtmlib + onnxruntime-gpu):  python scripts/pose_compare.py videos/IMG_9790.mp4 15.37 20.71 27.61
Output: previews/pose_compare_<time>.jpg (A | B | C side by side) and the printed ankle/toe heights."""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

video = sys.argv[1]
times = [float(t) for t in sys.argv[2:]] or [15.37, 20.71, 27.61]
os.makedirs("previews", exist_ok=True)
COCO = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

try:
    import onnxruntime as ort
    from rtmlib import BodyWithFeet
    dev = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    rtm = BodyWithFeet(mode="balanced", to_openpose=False, backend="onnxruntime", device=dev)
except Exception as e:                                   # keep going with A and B if rtmlib is not installed
    print("RTMPose not available:", e)
    rtm = None
yolo_a, yolo_b = YOLO("yolo11n-pose.pt"), YOLO("yolo11m-pose.pt")


def yolo_person(model, frame):
    r = model(frame, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return None, None
    wh = r.boxes.xywh.cpu().numpy(); i = int((wh[:, 2] * wh[:, 3]).argmax())
    return r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy()


def draw(frame, kp, conf, feet=None, title=""):
    im = frame.copy()
    if kp is not None:
        for a, b in COCO:
            if conf[a] > 0.3 and conf[b] > 0.3:
                cv2.line(im, tuple(map(int, kp[a])), tuple(map(int, kp[b])), (0, 255, 255), 3, cv2.LINE_AA)
        for i in range(len(kp)):
            if conf[i] > 0.3:
                cv2.circle(im, tuple(map(int, kp[i])), 6, (255, 255, 255), -1, cv2.LINE_AA)
        for i in (15, 16):
            if conf[i] > 0.3:
                cv2.circle(im, tuple(map(int, kp[i])), 10, (0, 0, 255), 3, cv2.LINE_AA)       # ankles in red
    for p, c in (feet or []):
        if c > 0.3:
            cv2.circle(im, tuple(map(int, p)), 8, (0, 140, 255), -1, cv2.LINE_AA)           # toes and heels in orange
    cv2.putText(im, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(im, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
    return im


cap = cv2.VideoCapture(video)
for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        print(f"t={t}: could not read the frame"); continue
    ka, ca = yolo_person(yolo_a, frame)
    kb, cb = yolo_person(yolo_b, frame)
    panels, line = [draw(frame, ka, ca, title="A yolo11n")], [f"t={t:.2f}s"]
    panels.append(draw(frame, kb, cb, title="B yolo11m"))
    for name, kp, cf in (("A", ka, ca), ("B", kb, cb)):
        if kp is not None:
            line.append(f"{name}: ankle y L{kp[15][1]:.0f} R{kp[16][1]:.0f}")
    if rtm is not None:
        kps, sc = rtm(frame)
        if len(kps):
            i = int(np.argmax([(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min()) for k in kps]))
            kc, cc = kps[i], sc[i]
            feet = [(kc[j], cc[j]) for j in range(20, 26)]
            panels.append(draw(frame, kc[:17], cc[:17], feet, "C RTMPose"))
            line.append(f"C: ankle y L{kc[15][1]:.0f} R{kc[16][1]:.0f}, toes y L{kc[20][1]:.0f} R{kc[21][1]:.0f}")
    h, w = frame.shape[:2]
    x0, x1 = int(w * 0.25), int(w * 0.75)                # crop around the middle: the person
    row = np.hstack([p[:, x0:x1] for p in panels])
    cv2.imwrite(f"previews/pose_compare_{t:.2f}.jpg", row, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("  ".join(line))
print("pictures: previews/pose_compare_<time>.jpg   (red ring = ankle, orange = toes/heels, only model C has toes)")
