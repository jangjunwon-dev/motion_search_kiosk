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
from typing import Dict, List, Optional, Sequence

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


class YoloHandPose:
    """손 관절점 21개 포즈 모델 (Ultralytics YOLO26n-pose, training/train_hand_pose.py 로 학습).

    손동작 판정은 하지 않고 '검지 끝이 어디 있는지'만 알려 줌 → 커서·화면 효과용.
    """

    name = "yolo-pose"

    def __init__(self, model_path: str, conf: float = 0.4, imgsz: int = 640,
                 device: Optional[str] = None) -> None:
        from ultralytics import YOLO  # 지연 import

        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def estimate(self, frame_bgr: np.ndarray) -> List[HandPose]:
        h, w = frame_bgr.shape[:2]
        res = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()            # (손 수, 21, 2) 픽셀
        kconf = res.keypoints.conf
        kconf = kconf.cpu().numpy() if kconf is not None else np.ones(kxy.shape[:2])
        out: List[HandPose] = []
        for (x1, y1, x2, y2), pts, cs in zip(boxes, kxy, kconf):
            kpts = tuple((px / w, py / h, c) for (px, py), c in zip(pts, cs))
            out.append(HandPose((x1 / w, y1 / h, x2 / w, y2 / h), kpts))
        return out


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
                        device=cfg.get("device"))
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
