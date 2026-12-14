"""3D 관절점 검증 (MediaPipe) — 탐지 모델의 '주먹' 오인을 가리키기로 바로잡는지.

mediapipe 없이 돌도록 가짜 검증기(world_landmarks 만 있는 객체)를 넣어 엔진 규칙만 확인한다.
"""

import numpy as np

from kiosk.config import load_config
from kiosk.detector import MockDetector
from kiosk.engine import KioskEngine
from kiosk.gestures import point_by_3d

BOX = (0.4, 0.3, 0.6, 0.8)


def _world(index_tip_z: float, index_tip_y: float = -0.02) -> list:
    """손목(원점)·검지·나머지 손가락 3D 점 (미터). 나머지 세 손가락은 접힘."""
    pts = [(0.0, 0.0, 0.0)] * 21
    pts[6] = (0.0, -0.06, 0.0)                    # 검지 둘째 마디
    pts[8] = (0.0, index_tip_y, index_tip_z)      # 검지 끝: z 가 크면 카메라 쪽으로 뻗은 것
    for pip, tip, x in ((10, 12, 0.02), (14, 16, 0.035), (18, 20, 0.05)):
        pts[pip] = (x, -0.06, 0.0)
        pts[tip] = (x, -0.03, 0.0)                # 끝이 손목 쪽으로 말림 → 펴짐 0.5 정도
    return pts


def test_3d로_카메라쪽_검지는_펴짐_주먹은_접힘():
    # 2D(x,y)로는 검지 끝이 둘째 마디보다 손목에 가까워 '접힘'처럼 보이지만 z 로 뻗어 있음
    assert point_by_3d(_world(index_tip_z=-0.08), 1.1, 1.0)
    assert not point_by_3d(_world(index_tip_z=0.0), 1.1, 1.0)    # 진짜 주먹


def test_3d_점이_모자라면_판단_안_함():
    assert not point_by_3d([(0.0, 0.0, 0.0)] * 5, 1.1, 1.0)


class FakeVerifier:
    def __init__(self, world):
        self.world = world
        self.calls = 0

    def world_landmarks(self, frame, box):
        self.calls += 1
        return self.world


def _engine(world, label="fist"):
    cfg = load_config()
    cfg["detector"] = {"backend": "mock"}
    eng = KioskEngine(cfg, detector=MockDetector([(label, BOX)]), verify3d=FakeVerifier(world))
    return eng


def test_엔진이_주먹_오인을_가리키기로_바꿈():
    eng = _engine(_world(index_tip_z=-0.08))
    dets, _, _ = eng.detect_all(np.zeros((240, 320, 3), np.uint8))
    assert [d.label for d in dets] == ["one"]
    assert dets[0].box == BOX and eng.verify_fixed == 1


def test_엔진이_진짜_주먹은_그대로_둠():
    eng = _engine(_world(index_tip_z=0.0))
    dets, _, _ = eng.detect_all(np.zeros((240, 320, 3), np.uint8))
    assert [d.label for d in dets] == ["fist"] and eng.verify_fixed == 0


def test_가리키기나_손바닥은_검증하지_않음():
    eng = _engine(_world(index_tip_z=-0.08), label="palm")
    dets, _, _ = eng.detect_all(np.zeros((240, 320, 3), np.uint8))
    assert [d.label for d in dets] == ["palm"] and eng.verify3d.calls == 0


def test_mock_모드는_3d_검증을_켜지_않음():
    cfg = load_config()
    cfg["detector"] = {"backend": "mock"}
    assert KioskEngine(cfg).verify3d is None
