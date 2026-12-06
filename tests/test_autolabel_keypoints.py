"""관절점 → 손동작 자동 라벨 규칙 테스트 (가짜 손 좌표로, 사진·모델 없이)."""

import math

import pytest

from training.autolabel_keypoints import (classify_hand, convert, label_image,
                                          write_combined_yaml)


def make_hand(ext, thumb_out=False, angle=0.0, scale=1.0, cx=0.5, cy=0.5):
    """손가락이 위(-y)를 향한 가짜 손 21점. ext = (검지, 중지, 약지, 새끼) 펴짐 여부."""
    pts = [(0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0)  # 손목
    # 엄지: 손바닥 옆에 붙임 / 밖으로 뻗음
    if thumb_out:
        pts[1:5] = [(-0.08, -0.05), (-0.14, -0.08), (-0.2, -0.1), (-0.26, -0.12)]
    else:
        pts[1:5] = [(-0.06, -0.05), (-0.08, -0.1), (-0.05, -0.14), (-0.01, -0.16)]
    for k, (base, e) in enumerate(zip((5, 9, 13, 17), ext)):
        x = -0.03 + 0.03 * k
        mcp = (x, -0.2)
        if e:
            chain = [mcp, (x, -0.28), (x, -0.34), (x, -0.39)]
        else:  # 위로 조금 갔다가 손바닥 쪽으로 말려 내려옴
            chain = [mcp, (x, -0.25), (x + 0.005, -0.2), (x + 0.005, -0.15)]
        pts[base:base + 4] = chain
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return [(cx + scale * (x * c - y * s), cy + scale * (x * s + y * c)) for x, y in pts]


def test_기본_손동작_판정():
    assert classify_hand(make_hand((True, False, False, False))) == "one"
    assert classify_hand(make_hand((False, False, False, False))) == "fist"
    assert classify_hand(make_hand((True, True, True, True))) == "palm"
    assert classify_hand(make_hand((True, True, False, False))) == "peace"


def test_사진이_돌아가거나_크기가_달라도_같은_결과():
    for ang in (0, 45, 90, 135, 180, 270):
        for sc in (0.3, 1.0):
            one = make_hand((True, False, False, False), angle=ang, scale=sc)
            fist = make_hand((False, False, False, False), angle=ang, scale=sc)
            assert classify_hand(one) == "one" and classify_hand(fist) == "fist"


def test_엄지가_나온_주먹은_좋아요일_수_있어_제외():
    assert classify_hand(make_hand((False, False, False, False), thumb_out=True)) is None


def test_다른_손동작은_제외():
    assert classify_hand(make_hand((True, False, False, True))) is None   # 락 손동작
    assert classify_hand(make_hand((False, True, True, True))) is None


def _line(pts, vis=2.0):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    box = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))
    kp = " ".join(f"{x:.5f} {y:.5f} {vis}" for x, y in pts)
    return f"0 {box[0]:.5f} {box[1]:.5f} {box[2]:.5f} {box[3]:.5f} {kp}"


def test_사진에_애매한_손이_하나라도_있으면_통째로_뺌():
    one = _line(make_hand((True, False, False, False), scale=0.3, cx=0.3))
    rock = _line(make_hand((True, False, False, True), scale=0.3, cx=0.7))
    hands, why = label_image(one + "\n" + rock)
    assert hands is None and why == "애매한 손"
    hands, why = label_image(one)
    assert why == "사용" and hands[0][0] == "one"
    hands, why = label_image(_line(make_hand((True, False, False, False)), vis=0))
    assert hands is None and why == "가려진 관절점"


def test_변환_결과는_우리_클래스_번호(tmp_path):
    import cv2
    import numpy as np

    src = tmp_path / "hk"
    for split in ("train", "val"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
    img = np.zeros((32, 32, 3), np.uint8)
    for i, ext in enumerate([(True, False, False, False), (False, False, False, False),
                             (True, False, False, True)]):
        # cv2.imwrite 는 Windows 한글 경로(pytest 임시 폴더 = 한글 테스트 이름)에 저장을 못 함
        (src / "images" / "train" / f"a{i}.jpg").write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
        (src / "labels" / "train" / f"a{i}.txt").write_text(_line(make_hand(ext, scale=0.5)))
    out = tmp_path / "out"
    stats = convert(src, out)
    tr = stats["splits"]["train"]
    assert tr["images"] == 2 and tr["boxes"] == {"one": 1, "fist": 1}
    labels = sorted(p.read_text().split()[0] for p in (out / "yolo/labels/train").glob("*.txt"))
    assert labels == ["0", "1"]   # one=0, fist=1 (prepare_hagrid.py 순서)
    assert (out / "yolo/data.yaml").exists()

    hagrid = tmp_path / "hagrid/yolo"
    for split in ("train", "val", "test"):
        (hagrid / "images" / split).mkdir(parents=True)
    text = write_combined_yaml(out / "combined.yaml", [hagrid, out / "yolo"], test_root=hagrid)
    assert text.count("images/train") == 2 and "hagrid/yolo/images/test" in text


def test_모델과_같을_때만_사용():
    from training.autolabel_keypoints import model_agrees

    hands = [("fist", (0.5, 0.5, 0.2, 0.2))]
    assert model_agrees(hands, [("fist", (0.41, 0.4, 0.6, 0.6))])[0]
    ok, bad = model_agrees(hands, [("dislike", (0.4, 0.4, 0.6, 0.6))])
    assert not ok and bad == [("fist", "dislike")]
    ok, bad = model_agrees(hands, [("fist", (0.0, 0.0, 0.1, 0.1))])   # 다른 위치
    assert not ok and bad == [("fist", "못찾음")]


def test_불일치_사진은_빼고_기록(tmp_path):
    import cv2
    import numpy as np

    src = tmp_path / "hk"
    (src / "images/train").mkdir(parents=True)
    (src / "labels/train").mkdir(parents=True)
    for i in range(2):
        jpg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1].tobytes()
        (src / f"images/train/b{i}.jpg").write_bytes(jpg)
        (src / f"labels/train/b{i}.txt").write_text(
            _line(make_hand((False, False, False, False), scale=0.5)))

    cx, cy, w, h = map(float, _line(make_hand((False,) * 4, scale=0.5)).split()[1:5])
    box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def checker(path):   # b0 은 주먹, b1 은 싫어요라고 하는 가짜 모델
        return [("fist" if path.stem == "b0" else "dislike", box)]

    stats = convert(src, tmp_path / "out", checker=checker, splits=("train",))
    tr = stats["splits"]["train"]
    assert tr["images"] == 1 and tr["disagree"] == {"규칙 fist / 모델 dislike": 1}


def test_사진_밖으로_나간_박스는_잘라냄():
    from training.autolabel_keypoints import clip_box
    cx, cy, w, h = clip_box((0.95, 0.5, 0.2, 0.2))   # 오른쪽이 1.05 까지 나감
    assert abs((cx + w / 2) - 1.0) < 1e-9 and abs((cx - w / 2) - 0.85) < 1e-9
    assert clip_box((0.5, 0.5, 0.2, 0.2)) == pytest.approx((0.5, 0.5, 0.2, 0.2))
