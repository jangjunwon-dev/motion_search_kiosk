"""엔진·서버 통합 테스트 — mock 탐지기로 프레임 → 이벤트 → WebSocket 흐름 확인."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kiosk.config import load_config
from kiosk.detector import MockDetector
from kiosk.engine import KioskEngine
from kiosk.server import create_app

BOX = (0.4, 0.4, 0.6, 0.6)


def mock_cfg():
    cfg = load_config()
    cfg["detector"]["backend"] = "mock"
    cfg["camera"]["enabled"] = False
    cfg["log_events"] = False
    return cfg


def test_엔진_프레임처리_클릭까지():
    fist_box = (0.4, 0.45, 0.6, 0.6)   # 검지를 접으면 박스 위쪽이 내려옴
    script = [("one", BOX)] * 8 + [("fist", fist_box)] * 4
    eng = KioskEngine(mock_cfg(), detector=MockDetector(script))
    frame = np.zeros((480, 640, 3), np.uint8)
    got = []
    for i in range(len(script)):
        got += eng.process_frame(frame, t=i / 30)
    kinds = [e["type"] for e in got]
    assert "cursor" in kinds and "click" in kinds
    assert eng.status()["frames"] == len(script)


def test_서버_화면과_API():
    app = create_app(mock_cfg())
    with TestClient(app) as c:
        assert "모션인식" in c.get("/").text
        content = c.get("/api/content").json()
        assert len(content["categories"]) >= 3
        st = c.get("/api/status").json()
        assert st["backend"] == "mock" and st["camera"] is False


def test_웹소켓_이벤트_전달():
    eng = KioskEngine(mock_cfg(), detector=MockDetector([("like", BOX)]))
    app = create_app(mock_cfg(), engine=eng)
    frame = np.zeros((120, 160, 3), np.uint8)
    with TestClient(app) as c:
        with c.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "status"
            for i in range(30):
                eng.process_frame(frame, t=i / 30)
            seen = set()
            for _ in range(40):
                seen.add(ws.receive_json()["type"])
                if "confirm" in seen:
                    break
            assert "confirm" in seen


def test_사용중인_포트는_다음번호로():
    import socket

    from kiosk.__main__ import pick_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        used = busy.getsockname()[1]
        got = pick_port("127.0.0.1", used)
        assert got != used and used < got < used + 10


def _jpeg(w=160, h=120):
    import cv2

    ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_폰카메라_사진을_보내면_그_폰에_이벤트():
    eng = KioskEngine(mock_cfg(), detector=MockDetector([("one", BOX)]))
    app = create_app(mock_cfg(), engine=eng)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/cam") as ws:
            types = []
            for _ in range(6):  # 사진 1장마다 이벤트들 + status 1개로 끝남
                ws.send_bytes(_jpeg())
                while True:
                    e = ws.receive_json()
                    types.append(e["type"])
                    if e["type"] == "status":
                        assert e["remote"] is True and e["camera"] is True and e["hands"] == 1
                        assert e["boxes"][0][:2] == ["one", 0.9]  # 폰에 그릴 손 박스
                        break
            assert "cursor" in types
            assert eng.remote_clients == 1
    assert eng.remote_clients == 0  # 연결이 끊기면 인원 수 복구


def test_폰카메라_접속자_상한():
    cfg = mock_cfg()
    cfg["server"]["max_remote"] = 1
    eng = KioskEngine(cfg, detector=MockDetector([]))
    app = create_app(cfg, engine=eng)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/cam") as first:
            first.send_bytes(_jpeg())
            assert first.receive_json()["type"] == "status"
            with c.websocket_connect("/ws/cam") as second:
                e = second.receive_json()
                assert e["type"] == "status" and "error" in e


def test_깨진_사진은_무시하고_계속():
    eng = KioskEngine(mock_cfg(), detector=MockDetector([("one", BOX)]))
    app = create_app(mock_cfg(), engine=eng)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/cam") as ws:
            ws.send_bytes(b"not a jpeg")
            e = ws.receive_json()
            assert e["type"] == "status" and e["hands"] == 0


def test_휴대폰_링크_주소_찾기():
    from kiosk.__main__ import TUNNEL_URL

    assert not TUNNEL_URL.search("failed to request https://api.trycloudflare.com/tunnel")
    m = TUNNEL_URL.search("INF |  https://wild-cat-12.trycloudflare.com  |")
    assert m and m.group(0) == "https://wild-cat-12.trycloudflare.com"


def test_화면_파일은_캐시하지_않음():
    app = create_app(mock_cfg())
    with TestClient(app) as c:
        for path in ("/", "/app.js", "/style.css"):
            assert c.get(path).headers["cache-control"] == "no-cache"


class FakePose:
    """포즈 모델 대신: 손 박스 위쪽에 검지 끝이 있는 관절점 21개."""

    def estimate(self, frame, hand_box=None):
        from kiosk.gestures import HandPose

        self.hand_box = hand_box   # 엔진이 손동작 모델의 손 박스를 넘겨줬는지 확인용

        kpts = [(0.5, 0.55, 0.9)] * 21
        kpts[8] = (0.5, 0.42, 0.95)
        return [HandPose(BOX, kpts)]


def test_포즈_모델이_있으면_관절점과_검지끝_커서():
    eng = KioskEngine(mock_cfg(), detector=MockDetector([("one", BOX)]), pose=FakePose())
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(6):
        eng.process_frame(frame, t=i / 30)
    st = eng.status()
    assert st["pose"] is True and st["cursor_source"] == "finger"
    assert len(st["kpts"]) == 1 and len(st["kpts"][0]) == 21
    assert st["boxes"][0][0] == "one"
    assert eng.pose.hand_box == pytest.approx(BOX, abs=1e-3)   # 손 주변만 잘라 보도록 박스 전달


def test_폰카메라도_관절점_전달():
    eng = KioskEngine(mock_cfg(), detector=MockDetector([("one", BOX)]), pose=FakePose())
    app = create_app(mock_cfg(), engine=eng)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/cam") as ws:
            ws.send_bytes(_jpeg())
            while (e := ws.receive_json())["type"] != "status":
                pass
            assert len(e["kpts"][0]) == 21 and e["pose"] is True


def test_QR_결제_그림():
    app = create_app(mock_cfg())
    with TestClient(app) as c:
        r = c.get("/api/qr", params={"text": "수업용 데모 · 주문번호 123 · 7,500원"})
        assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
        assert "<svg" in r.text and 'xmlns="http://www.w3.org/2000/svg"' in r.text  # <img> 로 보이려면 필요


def test_우리_모델이_없으면_공개_모델로_대체(tmp_path, capsys):
    from kiosk.detector import resolve_model_path
    ours, public = tmp_path / "gesture_yolo26n.pt", tmp_path / "YOLOv10n_gestures.pt"
    cfg = {"model_path": str(ours), "fallback_model_path": str(public)}
    assert resolve_model_path(cfg) == str(ours)          # 둘 다 없음 → 원래 경로(오류 안내용)
    public.write_bytes(b"x")
    assert resolve_model_path(cfg) == str(public)        # 우리 모델 없음 → 공개 모델
    assert "대신 실행" in capsys.readouterr().out
    ours.write_bytes(b"x")
    assert resolve_model_path(cfg) == str(ours)          # 우리 모델 생기면 그걸 사용
    assert resolve_model_path({"model_path": str(tmp_path / "없음.pt"),
                               "fallback_model_path": None}) == str(tmp_path / "없음.pt")


def test_대체_모델_목록은_순서대로(tmp_path):
    from kiosk.detector import resolve_model_path
    multi, ours, public = (tmp_path / n for n in ("multi.pt", "ours.pt", "public.pt"))
    cfg = {"model_path": str(multi), "fallback_model_path": [str(ours), str(public)]}
    public.write_bytes(b"x")
    assert resolve_model_path(cfg) == str(public)
    ours.write_bytes(b"x")
    assert resolve_model_path(cfg) == str(ours)
    multi.write_bytes(b"x")
    assert resolve_model_path(cfg) == str(multi)


def test_pose_crop_region_stays_inside_and_maps_back():
    """관절점 모델용 손 주변 자르기: 사진 밖으로 안 나가고, 좌표가 원래 사진 기준으로 돌아옴."""
    import numpy as np
    import pytest

    from kiosk.detector import YoloHandPose, pose_crop_region

    # 손 박스 64×96 픽셀 → 한 변 96×1.8 ≈ 173, 손 중심(288, 240)이 가운데
    assert pose_crop_region((0.4, 0.4, 0.5, 0.6), 640, 480) == (202, 154, 173)
    x0, y0, side = pose_crop_region((0.9, 0.85, 1.0, 1.0), 640, 480)   # 오른쪽 아래 구석
    assert x0 + side <= 640 and y0 + side <= 480 and x0 >= 0 and y0 >= 0
    assert pose_crop_region((0.0, 0.0, 1.0, 1.0), 640, 480)[2] == 480   # 사진보다 크면 맞춤

    class _T:      # Ultralytics 텐서 흉내
        def __init__(self, a):
            self.a = np.asarray(a, dtype=float)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class _Boxes:
        xyxy = _T([[10, 20, 50, 80]])

        def __len__(self):
            return 1

    class _Kpts:
        xy = _T([[[30, 25]] * 21])
        conf = _T([[0.9] * 21])

    class _Res:
        boxes = _Boxes()
        keypoints = _Kpts()

    poses = YoloHandPose._to_poses(_Res(), 640, 480, x0=100, y0=40)   # 잘라낸 사진 기준 픽셀
    assert poses[0].box == pytest.approx((110 / 640, 60 / 480, 150 / 640, 120 / 480))
    assert poses[0].kpts[8][:2] == pytest.approx((130 / 640, 65 / 480))


def test_menu_images_api_lists_only_image_files(tmp_path, monkeypatch):
    """메뉴 사진 목록 API: web/content/images/ 의 그림 파일 이름만 (README 등은 제외)."""
    from fastapi.testclient import TestClient

    import kiosk.server as server

    web = tmp_path / "web"
    (web / "content" / "images").mkdir(parents=True)
    (web / "content" / "kiosk_content.json").write_text("{}", encoding="utf-8")
    for name in ("teri.jpg", "coke.PNG", "README.md"):
        (web / "content" / "images" / name).write_bytes(b"x")
    monkeypatch.setattr(server, "WEB_DIR", web)
    client = TestClient(server.create_app(mock_cfg()))
    assert client.get("/api/menu-images").json() == ["coke.PNG", "teri.jpg"]
