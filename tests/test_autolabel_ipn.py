"""training/autolabel_ipn.py 테스트 — IPN 주석의 '가리키기' 구간만 one 으로 라벨링되는지."""

import cv2
import numpy as np

from kiosk.detector import MockDetector
from training.autolabel_ipn import (ONE_FINGER, autolabel_ipn, pick_frames, prune_to_classes,
                                    read_annotations)


def test_pick_frames_drops_segment_edges():
    assert pick_frames(1, 100, 10) == [16, 26, 36, 46, 56, 66, 76]   # 앞뒤 15% 버림
    assert pick_frames(5, 5, 10) == [5]
    assert pick_frames(10, 9, 10) == []


def test_ipn_point_segments_only(tmp_path):
    # 영상 이름에 '#' 가 들어가는 IPN 형식 그대로 (Windows 한글 경로 문제를 피해 테스트 이름은 영어)
    videos, annot = tmp_path / "videos", tmp_path / "annot"
    videos.mkdir()
    annot.mkdir()
    out_v = cv2.VideoWriter(str(videos / "1CM1_4_R_#229.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                            30, (64, 48))
    for _ in range(120):
        out_v.write(np.full((48, 64, 3), 128, np.uint8))
    out_v.release()
    (annot / "trainlistall.txt").write_text(
        "./frames/1CM1_4_R_#229 1 1 20\n"     # 손동작 아님 → 안 씀
        "./frames/1CM1_4_R_#229 2 21 80\n"    # 한 손가락 가리키기 → one
        "./frames/1CM1_4_R_#229 3 81 100\n"   # 두 손가락 가리키기 → 안 씀
        "./frames/1CM1_4_R_#229 4 101 120\n"  # 한 손가락 클릭 → 기본은 안 씀 (검지 접는 장면 섞임)
        "./frames/없는영상 2 1 30\n", encoding="utf-8")
    (annot / "vallistall.txt").write_text("", encoding="utf-8")
    assert read_annotations(annot / "trainlistall.txt")[1] == ("1CM1_4_R_#229", 2, 21, 80)

    det = MockDetector([("fist", (0.2, 0.2, 0.8, 0.8))])   # 기존 모델은 주먹이라고 착각
    st = autolabel_ipn(videos, annot, tmp_path / "out", det, every=10)
    n = len(pick_frames(21, 80, 10))
    assert st["saved"] == {"train": n, "val": 0}
    assert st["model_said"]["train"] == {"fist": st["saved"]["train"]}
    assert st["missing_video"] == ["없는영상"]
    labels = list((tmp_path / "out/yolo/labels/train").glob("*.txt"))
    assert labels and all(p.read_text().split()[0] == "0" for p in labels)   # one = 0번
    assert not any("#" in p.name for p in labels)


    # 예전 방식(클릭 구간 포함)으로 만든 데이터 → prune 으로 가리키기 구간만 남김
    old = autolabel_ipn(videos, annot, tmp_path / "old", det, every=10, class_ids=ONE_FINGER)
    assert old["saved"]["train"] == n + len(pick_frames(101, 120, 10))
    res = prune_to_classes(tmp_path / "old", annot)
    assert res == {"kept": n, "removed": len(pick_frames(101, 120, 10))}
    left = sorted(p.stem for p in (tmp_path / "old/yolo/labels/train").glob("*.txt"))
    assert len(left) == n and all(int(s.rsplit("_", 1)[1]) <= 80 for s in left)

