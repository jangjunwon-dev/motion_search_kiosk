"""training/autolabel_video.py 테스트 — 모델 박스 + 사람이 정한 이름으로 YOLO 라벨이 만들어지는지."""

import csv

import cv2
import numpy as np

from kiosk.detector import MockDetector
from training.autolabel_video import autolabel, yolo_line


def _video(path, n=30):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(n):
        out.write(np.full((48, 64, 3), 128, np.uint8))
    out.release()


def test_박스는_모델_이름은_지정한_것으로(tmp_path):
    vid = tmp_path / "point_front.mp4"
    _video(vid, 30)
    # 모델은 '주먹'이라고 착각 → 저장되는 이름은 사람이 정한 one(0번)
    det = MockDetector([("fist", (0.25, 0.25, 0.75, 0.75)), None])
    out = tmp_path / "extra"
    st = autolabel([vid], det, "one", out, every=3)  # 30장 중 10장 사용, 그중 절반은 손 없음
    assert st["saved"] == 5 and st["no_hand"] == 5
    assert st["orig"] == {"fist": 5}
    labels = sorted((out / "yolo" / "labels").rglob("*.txt"))
    assert len(labels) == 5
    assert labels[0].read_text(encoding="utf-8").split()[0] == "0"
    assert len(list((out / "yolo" / "images").rglob("*.jpg"))) == 5
    assert st["val"] >= 1 and st["train"] >= 1          # 영상 뒤쪽 일부는 검증용
    rows = list(csv.DictReader(open(out / "autolabel_log.csv", encoding="utf-8")))
    assert rows[0]["model_label"] == "fist" and rows[0]["label"] == "one"
    assert "names:" in (out / "yolo" / "data.yaml").read_text(encoding="utf-8")


def test_yolo_좌표_형식():
    assert yolo_line(1, (0.2, 0.4, 0.6, 0.8)) == "1 0.400000 0.600000 0.400000 0.400000"
