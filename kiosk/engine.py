"""카메라 → 탐지 → 제스처 해석 → 이벤트 전달을 반복하는 백그라운드 엔진.

웹서버(server.py)와는 콜백 하나(on_event)로만 연결됩니다.
엔진은 별도 스레드에서 돌고, 서버는 asyncio 이벤트 루프에서 돌기 때문에
서버 쪽 콜백은 loop.call_soon_threadsafe 로 넘겨받습니다.
"""

from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from typing import Callable, List, Optional

import numpy as np

from .config import ROOT, gesture_config
from .detector import (BaseDetector, MediaPipeHand3D, YoloHandPose, build_detector, build_pose,
                       build_verify3d)
from .gestures import Detection, GestureInterpreter, HandPose, iou, point_by_3d

EventCallback = Callable[[dict], None]

def overlay(dets: List[Detection], poses: List[HandPose], active=None) -> dict:
    """화면에 그릴 손 정보. boxes: [이름, 신뢰도, x1, y1, x2, y2], kpts: 손마다 [[x, y, 신뢰도] × 21],
    active: 지금 조작 중인 손 박스 [x1, y1, x2, y2] (다른 손은 화면에서 '무시'로 흐리게)."""
    return {
        "active": [round(v, 3) for v in active] if active else None,
        "boxes": [[d.label, round(d.conf, 2), *(round(v, 3) for v in d.box)] for d in dets],
        "kpts": [[[round(x, 3), round(y, 3), round(c, 2)] for x, y, c in p.kpts] for p in poses],
    }


class KioskEngine:
    def __init__(self, cfg: dict, detector: Optional[BaseDetector] = None,
                 pose: Optional[YoloHandPose] = None,
                 verify3d: Optional[MediaPipeHand3D] = None) -> None:
        self.cfg = cfg
        self.detector = detector or build_detector(cfg["detector"])
        # 손 관절점 포즈 모델 (선택). mock 모드·테스트에서는 켜지 않음
        if pose is None and detector is None and cfg["detector"].get("backend") != "mock":
            pose = build_pose(cfg.get("pose"))
        self.pose = pose
        # 3D 관절점 검증 (선택) — 탐지 모델의 '주먹' 오인(옆으로 든 검지)을 가리키기로 바로잡음
        if verify3d is None and detector is None and cfg["detector"].get("backend") != "mock":
            verify3d = build_verify3d(cfg.get("verify3d"))
        self.verify3d = verify3d
        self.verify_fixed = 0            # 바로잡은 장면 수 (상태 표시·로그용)
        self.last_poses: List[HandPose] = []
        self.interpreter = GestureInterpreter(gesture_config(cfg))
        self.on_event: Optional[EventCallback] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._jpeg: Optional[bytes] = None
        self._jpeg_lock = threading.Lock()
        # 탐지기 1개를 노트북 웹캠 루프와 폰 카메라(원격) 여러 대가 같이 쓰므로 한 번에 하나씩
        self._detect_lock = threading.Lock()
        self.remote_clients = 0
        self.fps = 0.0
        self.latency_ms = 0.0
        self.frames = 0
        self.camera_ok = False
        self.last_detections: List[Detection] = []
        self._log_writer = None
        self._log_file = None

    # ------------------------------------------------------------------ 상태
    def status(self) -> dict:
        return {
            "type": "status",
            "backend": self.detector.name,
            "camera": self.camera_ok,
            "fps": round(self.fps, 1),
            "latency_ms": round(self.latency_ms, 1),
            "frames": self.frames,
            "gesture": self.interpreter.stable_gesture,
            "hands": len(self.last_detections),
            "pose": self.pose is not None,
            "verify3d": self.verify3d is not None,
            "verify_fixed": self.verify_fixed,
            "cursor_source": self.interpreter.cursor_source,
            # 화면의 카메라 창에 손 효과를 그리기 위한 값 (좌표 0~1, 카메라 원본 기준)
            **overlay(self.last_detections, self.last_poses, self.interpreter.active_box),
        }

    def latest_jpeg(self) -> Optional[bytes]:
        with self._jpeg_lock:
            return self._jpeg

    # ------------------------------------------------------------------ 시작/정지
    def start(self) -> None:
        if not self.cfg["camera"].get("enabled", True):
            print("[엔진] camera.enabled=false → 카메라 없이 실행 (화면은 키보드·마우스로 조작)")
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="kiosk-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._log_file:
            self._log_file.close()

    # ------------------------------------------------------------------ 처리 1프레임
    def process_frame(self, frame_bgr: np.ndarray, t: Optional[float] = None) -> List[dict]:
        """프레임 1장 처리. 테스트·녹화영상 평가에서도 직접 호출 가능."""
        t = time.monotonic() if t is None else t
        dets, poses, ms = self.detect_all(frame_bgr)
        self.last_detections = dets
        self.last_poses = poses
        self.latency_ms = ms if self.frames == 0 else 0.9 * self.latency_ms + 0.1 * ms
        self.frames += 1
        events = [e.to_dict() for e in self.interpreter.update(dets, t, poses)]
        for e in events:
            self._log(e, ms)
            if self.on_event:
                self.on_event(e)
        return events

    # ------------------------------------------------------------------ 폰 카메라(원격)
    def new_interpreter(self) -> GestureInterpreter:
        """폰 1대마다 따로 쓰는 제스처 해석기 (커서 기준점·다수결 기록이 섞이지 않게)."""
        return GestureInterpreter(gesture_config(self.cfg))

    def detect_all(self, frame_bgr: np.ndarray) -> tuple[List[Detection], List[HandPose], float]:
        """박스 탐지(손동작) + 포즈(관절점). 반환: (탐지들, 포즈들, 걸린 시간 ms)."""
        t0 = time.perf_counter()
        with self._detect_lock:  # 웹캠 루프와 폰 여러 대가 모델을 같이 쓰므로 한 번에 하나씩
            dets = self.verify_labels(frame_bgr, self.detector.detect(frame_bgr))
            if self.pose and dets:
                poses = self.pose.estimate(frame_bgr, self._pose_target(dets))
            elif self.pose and self.cfg.get("pose", {}).get("find_hand_when_none", True):
                # 손동작 모델이 손을 못 찾은 장면(옆으로 세운 손 등)은 관절 모델로 화면 전체에서 손을 찾음
                # → 좌우 흔들기(넘기기) 판정에만 씀 (2026-12-13 "옆으로 세운 손으로 좌우 넘기기")
                poses = self.pose.estimate(frame_bgr, None)
            else:
                poses = []
        return dets, poses, (time.perf_counter() - t0) * 1000.0

    def verify_labels(self, frame_bgr: np.ndarray, dets: List[Detection]) -> List[Detection]:
        """조작 중인 손을 탐지 모델이 주먹(엄지 위·아래)이라고 했으면 3D 관절점으로 한 번 더 확인.

        검지만 펴진 손이면 이름을 가리키기로 바꾼 새 목록을 돌려준다 (박스·신뢰도는 그대로).
        옆으로 든 검지를 YOLO26n 이 주먹으로 착각해 가리키는데 클릭되는 것 방지 (2026-12-14 실측).
        """
        vcfg = self.cfg.get("verify3d") or {}
        if self.verify3d is None or not dets:
            return dets
        target = self._pose_target(dets)
        i = next(k for k, d in enumerate(dets) if d.box == target)
        d = dets[i]
        if d.label not in vcfg.get("fix_from", ["fist", "like", "dislike"]):
            return dets
        world = self.verify3d.world_landmarks(frame_bgr, d.box)
        if world is None or not point_by_3d(world, vcfg.get("index_min", 1.1),
                                             vcfg.get("others_max", 1.0)):
            return dets
        self.verify_fixed += 1
        fixed = list(dets)
        fixed[i] = Detection(vcfg.get("to_label", "one"), d.conf, d.box)
        return fixed

    def _pose_target(self, dets: List[Detection]) -> tuple:
        """관절점을 볼 손: 지금 조작 중인 손과 겹치는 박스, 없으면 가장 큰 박스."""
        active = self.interpreter.active_box
        if active is not None:
            best = max(dets, key=lambda d: iou(d.box, active))
            if iou(best.box, active) > 0.1:
                return best.box
        return max(dets, key=lambda d: d.area).box

    def detect_remote(self, jpeg: bytes) -> tuple[List[Detection], List[HandPose], float]:
        """폰이 보낸 JPEG 1장 → 탐지·포즈 결과와 소요 시간(ms). 노트북 웹캠과 같은 모델을 씀."""
        import cv2

        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return [], [], 0.0
        return self.detect_all(frame)

    def _loop(self) -> None:
        import cv2

        cam = self.cfg["camera"]
        video = cam.get("video")  # 녹화 영상 파일 (웹캠 대신) — 재현 가능한 테스트·시연 백업용
        if video:
            cap = cv2.VideoCapture(str(video))
            frame_dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
            source = f"영상 {video}"
        else:
            cap = cv2.VideoCapture(cam.get("index", 0))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.get("width", 1280))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.get("height", 720))
            frame_dt = 0.0
            source = f"카메라 {cam.get('index', 0)}"
        self.camera_ok = cap.isOpened()
        if not self.camera_ok:
            what = "camera.video 경로" if video else "camera.index"
            print(f"[엔진] ⚠️ {source} 을(를) 열 수 없습니다. {what} 를 확인하세요."
                  " 키보드·마우스 모드로 계속합니다.")
            return
        print(f"[엔진] {source} 시작, 탐지기 = {self.detector.name}")
        last_status = 0.0
        prev = time.monotonic()
        next_due = prev
        while self._running:
            if frame_dt:  # 영상은 원래 속도로 재생 (제스처 판정이 시간 기준이므로)
                wait = next_due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                next_due = max(next_due + frame_dt, time.monotonic() - frame_dt)
            ok, frame = cap.read()
            if not ok:
                if video and cam.get("loop", True):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 끝나면 처음부터 반복
                    continue
                if video:
                    print("[엔진] 영상 재생 끝")
                    break
                time.sleep(0.01)
                continue
            now = time.monotonic()
            dt = now - prev
            prev = now
            if dt > 0:
                self.fps = 1 / dt if self.fps == 0 else 0.9 * self.fps + 0.1 / dt
            self.process_frame(frame, now)
            self._update_preview(frame)
            if now - last_status > 1 / 30 and self.on_event:
                self.on_event(self.status())
                last_status = now
        cap.release()

    # ------------------------------------------------------------------ 미리보기·로그
    def _update_preview(self, frame: np.ndarray) -> None:
        """카메라 창용 영상 (거울 반전 + 축소). 손 박스·관절점 효과는 화면(app.js)이 그 위에 그림."""
        import cv2

        h, w = frame.shape[:2]
        vis = cv2.flip(frame, 1) if self.cfg["gesture"].get("mirror", True) else frame
        vis = cv2.resize(vis, (w * 360 // h, 360))
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._jpeg_lock:
                self._jpeg = buf.tobytes()

    def _log(self, event: dict, ms: float) -> None:
        """명령 이벤트를 CSV로 기록 → 성능평가(명령 인식률·지연) 자료."""
        if not self.cfg.get("log_events", True) or event["type"] in ("cursor", "hold"):
            return
        if self._log_writer is None:
            d = ROOT / "logs"
            d.mkdir(exist_ok=True)
            path = d / f"events_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._log_file = open(path, "w", newline="", encoding="utf-8")
            self._log_writer = csv.writer(self._log_file)
            self._log_writer.writerow(["time", "type", "gesture", "direction", "detect_ms"])
        self._log_writer.writerow([f"{time.time():.3f}", event["type"], event.get("gesture", ""),
                                   event.get("direction", ""), f"{ms:.1f}"])
        self._log_file.flush()
