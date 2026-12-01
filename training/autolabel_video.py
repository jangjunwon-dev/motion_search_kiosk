"""녹화 영상 → YOLO 학습 데이터 자동 라벨링 (박스 위치는 모델이, 이름은 사람이 정함).

왜 필요한가
    검지를 카메라 쪽으로 눕혀 가리키면 지금 모델이 '주먹(fist) 90%' 로 착각한다 (손가락이 앞뒤로 짧아 보여서).
    이 모양을 '가리키기(one)' 로 다시 가르치려면 그런 사진과 라벨이 필요하다.
    모델이 찾는 '손 박스 위치'는 이미 정확하므로, 박스는 그대로 쓰고 **이름만 사람이 정한 것으로 바꿔** 저장하면
    라벨링을 손으로 하지 않아도 된다 (의사 라벨링, pseudo-labeling 의 한 방식).

    영상 1개 = 한 가지 손동작만 찍는다 (예: 눕힌 검지만 1~2분) → 그 영상의 모든 박스 이름 = --label

출력 (training/prepare_hagrid.py 와 같은 형식 → 그대로 합쳐서 학습)
    <out>/yolo/images/{train,val}/<prefix>_<영상이름>_<프레임>.jpg
    <out>/yolo/labels/{train,val}/<같은 이름>.txt        "클래스번호 cx cy w h" (0~1)
    <out>/yolo/data.yaml
    <out>/preview/*.jpg      박스를 그린 확인용 사진 → 잘못 잡힌 것은 images·labels 에서 같은 이름을 지우기
    <out>/autolabel_log.csv  어떤 영상·프레임에서, 모델이 원래 뭐라고 했는지(원래 이름·신뢰도)

사용 예 (노트북 PowerShell, 저장소 폴더에서)
    python training/autolabel_video.py --video videos/point_front_1.mp4 videos/point_front_2.mp4 `
        --label one --out data/processed/extra_point_front
    python training/autolabel_video.py --video videos/fist_front.mp4 --label fist `
        --out data/processed/extra_fist_front

학습 데이터에 합치기: 각 <out>/yolo/images/train 의 사진과 labels/train 의 txt 를
    hagrid_v1/yolo/images/train, labels/train 에 복사 (val 도 같은 방식). 이름 앞에 prefix 가 붙어 겹치지 않음.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kiosk.gestures import Detection  # noqa: E402

DEFAULT_CLASSES = ["one", "fist", "palm", "like", "dislike", "peace"]  # prepare_hagrid.py 와 같은 순서


def iter_frames(path: Path, every: int) -> Iterator[Tuple[int, np.ndarray]]:
    """영상에서 every 장마다 1장씩 (프레임 번호, 이미지). 연속 프레임은 거의 같아서 다 쓰면 중복만 늘어남."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {path}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every == 0:
                yield i, frame
            i += 1
    finally:
        cap.release()


def pick_box(dets: Sequence[Detection], min_conf: float) -> Optional[Detection]:
    """가장 큰 손 1개 (화면에 한 손만 나오게 찍는다는 전제). 이름은 무시 — 박스 위치만 씀."""
    cands = [d for d in dets if d.conf >= min_conf and d.label != "no_gesture"]
    return max(cands, key=lambda d: d.area) if cands else None


def imwrite(path: Path, img: np.ndarray, quality: int = 92) -> None:
    """한글 경로에도 저장되는 imwrite (Windows 의 cv2.imwrite 는 한글 경로면 오류 없이 저장을 안 함)."""
    import cv2

    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"이미지 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())


def yolo_line(class_id: int, box: Tuple[float, float, float, float]) -> str:
    x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in box)
    return f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def autolabel(videos: Iterable[Path], detector, label: str, out: Path,
              classes: Sequence[str] = DEFAULT_CLASSES, every: int = 10, min_conf: float = 0.25,
              val_ratio: float = 0.2, prefix: Optional[str] = None,
              preview_every: int = 5) -> dict:
    """영상들을 라벨링해 out 에 저장. 반환: 통계 (저장 수·건너뛴 수·원래 이름 분포)."""
    if label not in classes:
        raise ValueError(f"--label 은 {list(classes)} 중 하나여야 합니다: {label}")
    class_id = list(classes).index(label)
    prefix = prefix or f"auto_{label}"
    for split in ("train", "val"):
        (out / "yolo" / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "yolo" / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)

    stats = {"saved": 0, "train": 0, "val": 0, "no_hand": 0, "orig": {}}
    log_path = out / "autolabel_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as fh:
        log = csv.writer(fh)
        if new_log:
            log.writerow(["file", "video", "frame", "split", "label", "model_label", "model_conf"])
        for video in videos:
            video = Path(video)
            frames: List[Tuple[int, np.ndarray]] = list(iter_frames(video, every))
            # 같은 영상의 앞뒤 장면은 거의 같으므로 무작위가 아니라 '뒤쪽 일부'를 검증용으로 (정보 새는 것 방지)
            n_val = int(round(len(frames) * val_ratio))
            for k, (idx, frame) in enumerate(frames):
                det = pick_box(detector.detect(frame), min_conf)
                if det is None:
                    stats["no_hand"] += 1
                    continue
                split = "val" if k >= len(frames) - n_val else "train"
                name = f"{prefix}_{video.stem}_{idx:05d}"
                imwrite(out / "yolo" / "images" / split / f"{name}.jpg", frame)
                (out / "yolo" / "labels" / split / f"{name}.txt").write_text(
                    yolo_line(class_id, det.box) + "\n", encoding="utf-8")
                log.writerow([name, video.name, idx, split, label, det.label, round(det.conf, 3)])
                stats["saved"] += 1
                stats[split] += 1
                stats["orig"][det.label] = stats["orig"].get(det.label, 0) + 1
                if stats["saved"] % preview_every == 1 or preview_every == 1:
                    _save_preview(out / "preview" / f"{name}.jpg", frame, det, label)

    (out / "yolo" / "data.yaml").write_text(
        f"path: {(out / 'yolo').resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)), encoding="utf-8")
    return stats


def _save_preview(path: Path, frame: np.ndarray, det: Detection, label: str) -> None:
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(det.box[0] * w), int(det.box[1] * h), int(det.box[2] * w),
                      int(det.box[3] * h))
    vis = frame.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 3)
    # 글자는 영어로 (OpenCV 기본 글꼴은 한글 불가)
    cv2.putText(vis, f"{label} (model: {det.label} {det.conf:.2f})", (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    scale = 480 / max(h, w)
    imwrite(path, cv2.resize(vis, (int(w * scale), int(h * scale))))


def main() -> None:
    ap = argparse.ArgumentParser(description="녹화 영상 → YOLO 학습 데이터 자동 라벨링")
    ap.add_argument("--video", nargs="+", required=True, type=Path, help="영상 파일들 (한 영상 = 한 손동작)")
    ap.add_argument("--label", required=True, help="이 영상들의 손동작 이름 (one / fist / ...)")
    ap.add_argument("--out", type=Path, required=True, help="출력 폴더 (예: data/processed/extra_point_front)")
    ap.add_argument("--model", default=str(ROOT / "models" / "YOLOv10n_gestures.pt"),
                    help="박스를 찾을 모델 (손 위치만 씀)")
    ap.add_argument("--every", type=int, default=10, help="몇 프레임마다 1장 (30fps 영상이면 10 → 초당 3장)")
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--prefix", default=None, help="파일 이름 앞부분 (기본 auto_<label>)")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from kiosk.config import load_config
    from kiosk.detector import YoloDetector

    label_map = load_config()["detector"].get("label_map") or {}
    detector = YoloDetector(args.model, conf=args.min_conf, device=args.device, label_map=label_map)
    stats = autolabel(args.video, detector, args.label, args.out, classes=args.classes,
                      every=args.every, min_conf=args.min_conf, val_ratio=args.val_ratio,
                      prefix=args.prefix)
    print(f"✅ 저장 {stats['saved']}장 (학습 {stats['train']} / 검증 {stats['val']}),"
          f" 손을 못 찾아 건너뜀 {stats['no_hand']}장")
    print("   모델이 원래 붙인 이름:", stats["orig"])
    print(f"   👉 {args.out / 'preview'} 의 사진을 훑어보고, 박스가 손을 잘못 잡은 것은"
          " images·labels 에서 같은 이름의 파일을 지우세요.")


if __name__ == "__main__":
    main()
