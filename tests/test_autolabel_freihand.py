"""training/autolabel_freihand.py 테스트 — 3D 관절점으로 '카메라를 향한 검지'도 가리키기로 판정되는지."""

import json

from training.autolabel_freihand import convert, hand_box, project
from training.autolabel_keypoints import classify_hand

K = [[500.0, 0.0, 112.0], [0.0, 500.0, 112.0], [0.0, 0.0, 1.0]]


def hand3d(index_toward_camera=False, ext=(True, False, False, False)):
    """카메라 앞 0.5m 에 있는 가짜 손 (단위 m). 손가락은 위(-y), 검지는 선택적으로 카메라 쪽(-z)."""
    z0 = 0.5
    pts = [(0.0, 0.0, z0)] * 21
    pts[1:5] = [(-0.03, -0.02, z0), (-0.04, -0.04, z0), (-0.025, -0.055, z0), (-0.005, -0.06, z0)]
    for k, (base, e) in enumerate(zip((5, 9, 13, 17), ext)):
        x = -0.015 + 0.015 * k
        mcp = (x, -0.08, z0)
        if e and k == 0 and index_toward_camera:
            # 카메라 쪽으로 곧게: 카메라 중심과 MCP 를 잇는 직선 위 → 사진에선 한 점으로 겹침
            chain = [tuple(c * (1 - t) for c in mcp) for t in (0.0, 0.06, 0.10, 0.14)]
        elif e:
            chain = [mcp, (x, -0.11, z0), (x, -0.13, z0), (x, -0.15, z0)]
        else:
            chain = [mcp, (x, -0.10, z0 - 0.01), (x, -0.085, z0 - 0.025), (x, -0.07, z0 - 0.02)]
        pts[base:base + 4] = chain
    return pts


def test_camera_facing_index_is_one_in_3d():
    pts = hand3d(index_toward_camera=True)
    assert classify_hand(pts) == "one"                     # 3D: 곧게 펴진 검지
    assert classify_hand(project(pts, K)) != "one"         # 사진(2D)만 보면 판정 못 함
    assert classify_hand(hand3d(ext=(False,) * 4)) == "fist"


def test_box_from_projection():
    cx, cy, w, h = hand_box(project(hand3d(), K), (224, 224))
    assert 0 < w < 1 and 0 < h < 1 and 0 < cx < 1 and 0 < cy < 1


def test_convert_keeps_versions_in_same_split(tmp_path):
    import cv2
    import numpy as np

    src = tmp_path / "FreiHAND_pub_v2"
    rgb = src / "training" / "rgb"
    rgb.mkdir(parents=True)
    poses = [hand3d(), hand3d(ext=(False,) * 4), hand3d(ext=(True, False, False, True))]
    (src / "training_xyz.json").write_text(json.dumps(poses))
    (src / "training_K.json").write_text(json.dumps([K] * 3))
    jpg = cv2.imencode(".jpg", np.zeros((224, 224, 3), np.uint8))[1].tobytes()
    for i in range(3 * 4):
        (rgb / f"{i:08d}.jpg").write_bytes(jpg)
    st = convert(src, tmp_path / "out", val_every=2)   # 자세 0, 2 → val / 1 → train
    assert st["poses_used"] == {"one": 1, "fist": 1}
    assert st["images"]["val"] == {"one": 4} and st["images"]["train"] == {"fist": 4}
    lbl = (tmp_path / "out/yolo/labels/val/fh_hom_00000.txt").read_text().split()
    assert lbl[0] == "0"


def test_max_other_caps_only_non_one_fist(tmp_path):
    import cv2
    import numpy as np

    src = tmp_path / "fh"
    rgb = src / "training" / "rgb"
    rgb.mkdir(parents=True)
    poses = [hand3d()] * 3 + [hand3d(ext=(True,) * 4)] * 3   # 가리키기 3, 손바닥 3
    (src / "training_xyz.json").write_text(json.dumps(poses))
    (src / "training_K.json").write_text(json.dumps([K] * 6))
    jpg = cv2.imencode(".jpg", np.zeros((224, 224, 3), np.uint8))[1].tobytes()
    for i in range(6 * 4):
        (rgb / f"{i:08d}.jpg").write_bytes(jpg)
    st = convert(src, tmp_path / "out", versions=("gs",), max_other=1)
    assert st["poses_used"] == {"one": 3, "palm": 1}
