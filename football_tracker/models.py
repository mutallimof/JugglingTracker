"""The two AI models: pose (RTMPose or YOLO-pose) and the ball detector (YOLO).
Imported only when needed, so `--replay` runs without any model, GPU or ultralytics."""
import os
import numpy as np

CONF_BALL = 0.15          # minimum confidence of a ball detection


def weights(name):
    """models/<name> if it exists there, otherwise the name (ultralytics downloads it)."""
    path = os.path.join("models", name)
    return path if os.path.exists(path) else name


class PoseReader:
    """Largest person in the frame -> (17 keypoints, 17 confidences, 6 foot points or None, 6 foot confidences).
    Foot points exist for RTMPose only: left/right big toe, left/right small toe, left/right heel."""

    def __init__(self, name="rtmpose", rtm_mode="balanced"):
        self.name, self.rtm, self.yolo = name, None, None
        if name.lower().startswith("rtmpose"):           # default: body + real toes and heels (pip install rtmlib onnxruntime-gpu)
            try:
                import onnxruntime as ort
                from rtmlib import BodyWithFeet
                dev = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
                self.rtm = BodyWithFeet(mode=rtm_mode, to_openpose=False, backend="onnxruntime", device=dev)
                self.name = "rtmpose"
                print(f"pose model: RTMPose on {dev.upper()}")
                if dev == "cpu":
                    print("WARNING: RTMPose runs on the CPU (very slow). Fix: pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu")
            except Exception as e:                       # not installed: fall back to the YOLO skeleton (no toe points)
                print(f"NOTE: RTMPose is not available ({e}). Using yolo11m-pose instead. Install: pip install rtmlib onnxruntime-gpu")
                self.name = "yolo11m-pose.pt"
        if self.rtm is None:
            from ultralytics import YOLO
            self.yolo = YOLO(weights(self.name))

    def read(self, frame):
        if self.rtm is not None:
            kp, sc = self.rtm(frame)
            if len(kp) == 0:
                return None, None, None, None
            i = int(np.argmax([(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min()) for k in kp]))
            return np.array(kp[i][:17], float), np.array(sc[i][:17], float), np.array(kp[i][20:26], float), np.array(sc[i][20:26], float)
        pr = self.yolo(frame, verbose=False)[0]
        if pr.keypoints is None or len(pr.boxes) == 0:
            return None, None, None, None
        wh = pr.boxes.xywh.cpu().numpy()
        i = int((wh[:, 2] * wh[:, 3]).argmax())
        return pr.keypoints.xy[i].cpu().numpy(), pr.keypoints.conf[i].cpu().numpy(), None, None


class BallDetector:
    """YOLO ball detector. detect(frame) -> list of (cx, cy, diameter_px, confidence); the tracker picks the right one."""

    def __init__(self, name="yolo11n.pt", cls=32, imgsz=960):
        from ultralytics import YOLO
        self.model, self.cls, self.imgsz = YOLO(weights(name)), cls, imgsz      # class 32 = "sports ball" in the standard model

    def detect(self, frame):
        r = self.model(frame, classes=[self.cls], conf=CONF_BALL, imgsz=self.imgsz, verbose=False)[0]
        if len(r.boxes) == 0:
            return []
        xy, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        return [(float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2), float(((b[2] - b[0]) + (b[3] - b[1])) / 2), float(c))
                for b, c in zip(xy, conf)]
