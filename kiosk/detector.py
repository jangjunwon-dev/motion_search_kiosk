"""손동작 객체탐지기 — YOLO(Ultralytics) / RF-DETR / mock 백엔드를 같은 인터페이스로 감쌈.

모든 탐지기는 detect(frame_bgr) → List[Detection] 을 제공합니다.
좌표는 0~1 정규화 (x1, y1, x2, y2) 로 통일
→ 카메라 해상도가 달라도 gestures.py 가 그대로 동작합니다.

무거운 라이브러리(torch, ultralytics, rfdetr)는 실제로 그 백엔드를 쓸 때만 import 합니다.
→ mock 모드와 테스트는 GPU·모델 없이도 실행됩니다.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .gestures import Detection, HandPose


class BaseDetector:
    name = "base"

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:  # pragma: no cover
        raise NotImplementedError

    def timed_detect(self, frame_bgr: np.ndarray) -> tuple[List[Detection], float]:
        """탐지 + 소요 시간(ms). 성능평가(지연시간) 기록에 사용."""
        t0 = time.perf_counter()
        dets = self.detect(frame_bgr)
        return dets, (time.perf_counter() - t0) * 1000.0


class MockDetector(BaseDetector):
    """모델 없이 개발할 때 쓰는 가짜 탐지기.

    script 가 주어지면 [(label, box), ...] 를 프레임마다 순서대로 돌려주고, 없으면 빈 결과.
    화면 쪽은 키보드·마우스로 같은 이벤트를 흉내낼 수 있으므로(web/app.js)
    보통은 빈 결과로 충분합니다.
    """

    name = "mock"

    def __init__(self, script: Optional[Sequence[Optional[tuple]]] = None) -> None:
        self.script = list(script or [])
        self.i = 0

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if not self.script:
            return []
        item = self.script[self.i % len(self.script)]
        self.i += 1
        if item is None:
            return []
        label, box = item
        return [Detection(label, 0.9, tuple(box))]


class YoloDetector(BaseDetector):
    """Ultralytics YOLO (YOLO26 / YOLO11 / YOLOv13 등 .pt 가중치)."""

    name = "yolo"

    def __init__(self, model_path: str, conf: float = 0.4, imgsz: int = 640,
                 device: Optional[str] = None,
                 label_map: Optional[Dict[str, str]] = None) -> None:
        from ultralytics import YOLO  # 지연 import

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"모델 파일이 없습니다: {model_path}\n"
                "→ 공유 드라이브 models/ 에서 받아 저장소 models/ 폴더에 넣으세요."
                " (models/README.md)")
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.label_map = label_map or {}

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        res = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        names = res.names
        out: List[Detection] = []
        if res.boxes is None:
            return out
        for xyxy, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                              res.boxes.cls.cpu().numpy().astype(int)):
            label = names[int(k)]
            label = self.label_map.get(label, label)
            x1, y1, x2, y2 = xyxy
            out.append(Detection(label, float(c), (x1 / w, y1 / h, x2 / w, y2 / h)))
        return out


class RFDetrDetector(BaseDetector):
    """Roboflow RF-DETR (DETR 계열 실시간 탐지기, NMS 없음)."""

    name = "rfdetr"

    def __init__(self, model_path: str, class_names: Sequence[str], conf: float = 0.4,
                 size: str = "base", label_map: Optional[Dict[str, str]] = None) -> None:
        import rfdetr  # 지연 import

        cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "base": "RFDETRBase",
               "medium": "RFDETRMedium"}.get(size, "RFDETRBase")
        self.model = getattr(rfdetr, cls)(pretrain_weights=model_path)
        try:
            self.model.optimize_for_inference()
        except Exception:  # 버전에 따라 없을 수 있음
            pass
        self.class_names = list(class_names)
        self.conf = conf
        self.label_map = label_map or {}

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1].copy()
        dets = self.model.predict(rgb, threshold=self.conf)
        out: List[Detection] = []
        for xyxy, c, k in zip(dets.xyxy, dets.confidence, dets.class_id):
            k = int(k)
            label = self.class_names[k] if 0 <= k < len(self.class_names) else str(k)
            label = self.label_map.get(label, label)
            x1, y1, x2, y2 = xyxy
            out.append(Detection(label, float(c), (x1 / w, y1 / h, x2 / w, y2 / h)))
        return out


def pose_crop_region(box: Tuple[float, float, float, float], w: int, h: int,
                     scale: float = 1.8) -> Tuple[int, int, int]:
    """손 박스(0~1) 주변을 정사각형으로 넓힌 잘라낼 영역 (x0, y0, 한 변) — 픽셀, 사진 안으로 맞춤.

    관절점 모델은 손이 크게 찍힌 사진으로 학습돼 웹캠 전체 화면 속 작은 손에는 신뢰도가 낮다
    (실측 0.28 < 기준 0.4 → 관절점이 전부 버려짐). 손 주변만 잘라 크게 보여 주면 해결된다.
    web/local_ai.js 의 poseCropRegion 과 같은 계산.
    """
    x1, y1, x2, y2 = box
    side = max((x2 - x1) * w, (y2 - y1) * h) * scale
    def rnd(v: float) -> int:    # JS Math.round 와 같게 (0.5 는 항상 올림)
        return int(np.floor(v + 0.5))

    side = rnd(min(max(side, 32.0), float(min(w, h))))
    cx, cy = (x1 + x2) / 2 * w, (y1 + y2) / 2 * h
    x0 = rnd(min(max(cx - side / 2, 0.0), float(w - side)))
    y0 = rnd(min(max(cy - side / 2, 0.0), float(h - side)))
    return x0, y0, side


class YoloHandPose:
    """손 관절점 21개 포즈 모델 (Ultralytics YOLO26n-pose, training/train_hand_pose.py 로 학습).

    손동작 판정은 하지 않고 '검지 끝이 어디 있는지'만 알려 줌 → 커서·화면 효과용.
    """

    name = "yolo-pose"

    def __init__(self, model_path: str, conf: float = 0.4, imgsz: int = 640,
                 device: Optional[str] = None, crop: bool = True, crop_scale: float = 1.8,
                 crop_imgsz: int = 320) -> None:
        from ultralytics import YOLO  # 지연 import

        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.crop = crop
        self.crop_scale = crop_scale
        self.crop_imgsz = crop_imgsz

    def estimate(self, frame_bgr: np.ndarray,
                 hand_box: Optional[Tuple[float, float, float, float]] = None) -> List[HandPose]:
        """hand_box(손동작 모델이 찾은 손, 0~1)가 있고 crop 이 켜져 있으면 그 주변만 잘라서 추정."""
        h, w = frame_bgr.shape[:2]
        if self.crop and hand_box is not None:
            x0, y0, side = pose_crop_region(hand_box, w, h, self.crop_scale)
            sub = frame_bgr[y0:y0 + side, x0:x0 + side]
            res = self.model.predict(sub, conf=self.conf, imgsz=self.crop_imgsz,
                                     device=self.device, verbose=False)[0]
            return self._to_poses(res, w, h, x0, y0)
        res = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        return self._to_poses(res, w, h)

    @staticmethod
    def _to_poses(res, w: int, h: int, x0: int = 0, y0: int = 0) -> List[HandPose]:
        """Ultralytics 결과(잘라낸 사진 기준 픽셀) → 원래 사진 기준 0~1 HandPose 목록."""
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()            # (손 수, 21, 2) 픽셀
        kconf = res.keypoints.conf
        kconf = kconf.cpu().numpy() if kconf is not None else np.ones(kxy.shape[:2])
        out: List[HandPose] = []
        for (x1, y1, x2, y2), pts, cs in zip(boxes, kxy, kconf):
            kpts = tuple(((px + x0) / w, (py + y0) / h, c) for (px, py), c in zip(pts, cs))
            out.append(HandPose(((x1 + x0) / w, (y1 + y0) / h, (x2 + x0) / w, (y2 + y0) / h),
                                kpts))
        return out


class MediaPipeHand3D:
    """MediaPipe Hand Landmarker — 손 주변을 잘라 3D 관절점(world landmarks, 미터) 21개를 구함.

    손동작 판정·커서에는 쓰지 않고, 탐지 모델이 '주먹'이라고 한 손이 사실은 옆으로 든 검지인지
    검증만 한다 (KioskEngine.verify_labels). 판정 주체는 계속 객체탐지 모델.
    """

    name = "mediapipe-3d"

    def __init__(self, model_path: str, crop_scale: float = 1.8, min_conf: float = 0.3) -> None:
        from mediapipe.tasks import python as mpt  # 지연 import
        from mediapipe.tasks.python import vision

        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf)
        self.model = vision.HandLandmarker.create_from_options(opts)
        self.crop_scale = crop_scale

    def world_landmarks(self, frame_bgr: np.ndarray, box: Tuple[float, float, float, float]
                        ) -> Optional[List[Tuple[float, float, float]]]:
        """손 박스(0~1) 주변을 잘라서 → 못 찾으면 화면 전체로 한 번 더. 못 찾으면 None."""
        import cv2
        import mediapipe as mp

        h, w = frame_bgr.shape[:2]
        x0, y0, side = pose_crop_region(box, w, h, self.crop_scale)
        for img in (frame_bgr[y0:y0 + side, x0:x0 + side], frame_bgr):
            if img.size == 0:
                continue
            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            res = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.hand_world_landmarks:
                return [(p.x, p.y, p.z) for p in res.hand_world_landmarks[0]]
        return None


def build_verify3d(cfg: Optional[dict]) -> Optional[MediaPipeHand3D]:
    """configs/app.yaml 의 verify3d 항목. 꺼져 있거나 mediapipe·모델 파일이 없으면 None (검증 없이 실행)."""
    if not cfg or not cfg.get("enabled", False):
        return None
    path = cfg.get("model_path", "")
    if not Path(path).exists():
        print(f"[3D 검증] MediaPipe 손 모델이 없어 끄고 실행합니다: {path}\n"
              "          → curl.exe -L -o models\\hand_landmarker.task "
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/latest/hand_landmarker.task")
        return None
    try:
        v = MediaPipeHand3D(path, crop_scale=cfg.get("crop_scale", 1.8),
                            min_conf=cfg.get("min_conf", 0.3))
    except ImportError:
        print("[3D 검증] mediapipe 가 설치돼 있지 않아 끄고 실행합니다 → python -m pip install mediapipe")
        return None
    print(f"[3D 검증] MediaPipe 손 관절점으로 '주먹' 오인 검증: {Path(path).name}")
    return v


def build_pose(cfg: Optional[dict]) -> Optional[YoloHandPose]:
    """configs/app.yaml 의 pose 항목으로 포즈 모델 생성. 꺼져 있거나 파일이 없으면 None (박스만 사용)."""
    if not cfg or not cfg.get("enabled", False):
        return None
    path = cfg.get("model_path", "")
    if not Path(path).exists():
        print(f"[포즈] 모델 파일이 없어 손 관절점 없이 실행합니다: {path}\n"
              "       → training/train_hand_pose.py 로 학습해 models/ 에 넣으면 검지 끝 커서가 켜져요.")
        return None
    pose = YoloHandPose(path, conf=cfg.get("conf", 0.4), imgsz=cfg.get("imgsz", 640),
                        device=cfg.get("device"), crop=cfg.get("crop", True),
                        crop_scale=cfg.get("crop_scale", 1.8),
                        crop_imgsz=cfg.get("crop_imgsz", 320))
    print(f"[포즈] 손 관절점 모델 사용: {Path(path).name}")
    return pose


def resolve_model_path(cfg: dict) -> str:
    """model_path 파일이 없으면 fallback_model_path(경로 하나 또는 목록) 중 처음 있는 파일 (안내 출력)."""
    path = cfg.get("model_path", "")
    fallback = cfg.get("fallback_model_path") or []
    if isinstance(fallback, (str, Path)):
        fallback = [fallback]
    if Path(path).exists():
        return path
    found = next((f for f in fallback if Path(f).exists()), None)
    if found is None:
        return path   # 모두 없으면 원래 경로 → 탐지기가 '모델 파일이 없습니다' 안내
    print(f"[탐지기] {Path(path).name} 이(가) 없어 대신 실행합니다: {Path(found).name}\n"
          f"         → {Path(path).name} 을(를) models/ 에 넣으면 다음 실행부터 그 모델을 씁니다.")
    return str(found)


def build_detector(cfg: dict) -> BaseDetector:
    """configs/app.yaml 의 detector 항목으로 탐지기 생성."""
    backend = cfg.get("backend", "mock")
    label_map = cfg.get("label_map") or {}
    if backend == "mock":
        return MockDetector()
    if backend == "yolo":
        return YoloDetector(resolve_model_path(cfg), conf=cfg.get("conf", 0.4),
                            imgsz=cfg.get("imgsz", 640), device=cfg.get("device"),
                            label_map=label_map)
    if backend == "rfdetr":
        return RFDetrDetector(cfg["model_path"], cfg["class_names"], conf=cfg.get("conf", 0.4),
                              size=cfg.get("rfdetr_size", "base"), label_map=label_map)
    raise ValueError(f"알 수 없는 탐지기 backend: {backend} (mock / yolo / rfdetr)")
