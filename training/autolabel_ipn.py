"""IPN Hand (비접촉 화면 조작 손동작 영상) → '가리키기(one)' 학습 데이터 자동 라벨링.

왜 이 데이터인가
    IPN Hand 는 50명이 자기 PC 웹캠 앞에서 **화면을 손가락으로 가리키며 조작하는** 장면을 찍은 영상 데이터
    (640×480, 30fps, 약 30가지 장소·조명, CC BY 4.0). 키오스크 상황과 거의 같다.
    영상마다 "몇 번째 장면부터 몇 번째까지 어떤 손동작" 인지 사람이 적어 둔 표가 있다.
    → '한 손가락으로 가리키기·클릭·더블클릭' 구간의 장면을 뽑아, 손 위치는 모델이 찾고 이름은 표대로 one 으로 붙인다
      (training/autolabel_video.py 와 같은 의사 라벨링, 이름은 사람이 적은 정답이라 믿을 수 있음)

    덤: 같은 장면에서 기존 모델이 원래 뭐라고 했는지 기록 → "기존 모델이 가리키기를 몇 % 주먹으로 착각했나" 측정

입력 (IPN Hand 공식 배포본, 구글 드라이브에서 받음)
    <videos>/<영상이름>.avi 또는 .mp4         원본 영상 (640×480)
    <annot>/trainlistall.txt, vallistall.txt  "./frames/<영상이름> <클래스번호> <시작> <끝>" (장면 번호 1부터)
    클래스번호 2 = B0A (Pointing with one finger)  ← annotation_ipnGesture/classIndAll.txt
    주석 파일은 GitHub 저장소(GibranBenitez/IPN-hand)의 annotation_ipnGesture 폴더에도 있음

출력 (prepare_hagrid.py 와 같은 YOLO 형식 → autolabel_keypoints.py --combine 으로 합침)
    <out>/yolo/images/{train,val}/ipn_*.jpg, labels/..., data.yaml
    <out>/preview/*.jpg, <out>/autolabel_log.csv, <out>/ipn_stats.json

사용 예
    python training/autolabel_ipn.py --videos /content/ipn/videos \
        --annot /content/IPN-hand/annotation_ipnGesture --out /content/ipn_point
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.autolabel_video import (DEFAULT_CLASSES, _save_preview, imwrite,  # noqa: E402
                                      pick_box, yolo_line)

# classIndAll.txt 번호. 검지 하나만 든 손 모양인 구간을 모두 one 으로:
#   2 B0A 한 손가락 가리키기, 4 G01 한 손가락 클릭, 11 G08 한 손가락 더블클릭
#   (클릭은 검지를 살짝 굽혔다 펴는 동작 → 키오스크에선 '주먹'만 클릭이므로 이것도 가리키기로 가르쳐야
#    검지를 까딱일 때 주먹으로 오인식해 잘못 눌리는 것을 줄임)
POINT_ONE = 2
ONE_FINGER = (2, 4, 11)
# 기본은 2번(검지로 가리키기)만. 4·11번(클릭·더블클릭)은 검지를 '까딱 접는' 장면이 섞여
# 각진 주먹까지 one 으로 배우는 원인이 됐다 (v2 모델: 주먹 → one 오답 67%, docs/experiments.md)
POINT_ONLY = (2,)
Segment = Tuple[str, int, int, int]   # (영상이름, 클래스번호, 시작, 끝)


def read_annotations(path: Path) -> List[Segment]:
    """'./frames/1CM1_4_R_#229 3 56 284' 줄들 → [(영상이름, 클래스, 시작, 끝)]."""
    segs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        segs.append((Path(parts[0]).name, int(parts[1]), int(parts[2]), int(parts[3])))
    return segs


def pick_frames(start: int, end: int, every: int, trim: float = 0.15) -> List[int]:
    """구간 앞뒤 trim 비율은 버림(손을 올리고 내리는 중간 동작) → every 장마다 1장. 장면 번호는 1부터."""
    length = end - start + 1
    cut = int(length * trim)
    a, b = start + cut, end - cut
    return list(range(a, b + 1, every)) if b >= a else []


def index_videos(videos: Path) -> Dict[str, Path]:
    """폴더 아래(하위 폴더 포함) 영상 파일 → {영상이름: 경로}. 압축을 풀면 폴더 구조가 다를 수 있어서."""
    return {p.stem: p for p in videos.rglob("*")
            if p.suffix.lower() in (".avi", ".mp4") and p.is_file()}


def read_frames(video: Path, numbers: Sequence[int]) -> Iterator[Tuple[int, np.ndarray]]:
    """원하는 장면 번호(1부터)만 읽기. 순서대로 넘기며 읽어 avi 에서도 정확함."""
    import cv2

    want = set(numbers)
    last = max(numbers) if numbers else 0
    cap = cv2.VideoCapture(str(video))
    i = 0
    try:
        while i < last:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i in want:
                yield i, frame
    finally:
        cap.release()


def autolabel_ipn(videos: Path, annot: Path, out: Path, detector, label: str = "one",
                  class_ids: Sequence[int] = POINT_ONLY, every: int = 10,
                  min_conf: float = 0.25, classes: Sequence[str] = DEFAULT_CLASSES,
                  max_videos: int = 0, preview_every: int = 20) -> Dict:
    """IPN 주석의 지정 클래스 구간 → <label> 박스 라벨.

    trainlist → train, vallist → val (IPN 이 사람 단위로 나눠 둬서 같은 사람이 겹치지 않음).
    """
    class_id = list(classes).index(label)
    (out / "preview").mkdir(parents=True, exist_ok=True)
    stats: Dict = {"saved": {}, "no_hand": 0, "missing_video": [], "model_said": {}}
    log_f = open(out / "autolabel_log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["file", "video", "frame", "split", "label", "model_label", "model_conf"])
    saved = 0
    index = index_videos(videos)
    try:
        for split, fname in (("train", "trainlistall.txt"), ("val", "vallistall.txt")):
            (out / "yolo" / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "yolo" / "labels" / split).mkdir(parents=True, exist_ok=True)
            by_video: Dict[str, List[int]] = defaultdict(list)
            for name, cid, s, e in read_annotations(annot / fname):
                if cid in class_ids:
                    by_video[name] += pick_frames(s, e, every)
            said: Counter = Counter()
            n = 0
            for vi, (name, numbers) in enumerate(sorted(by_video.items())):
                if max_videos and vi >= max_videos:
                    break
                video = index.get(name)
                if video is None:
                    stats["missing_video"].append(name)
                    continue
                for idx, frame in read_frames(video, sorted(numbers)):
                    det = pick_box(detector.detect(frame), min_conf)
                    if det is None:
                        stats["no_hand"] += 1
                        continue
                    stem = f"ipn_{label}_{name.replace('#', '')}_{idx:05d}"
                    imwrite(out / "yolo" / "images" / split / f"{stem}.jpg", frame)
                    (out / "yolo" / "labels" / split / f"{stem}.txt").write_text(
                        yolo_line(class_id, det.box) + "\n", encoding="utf-8")
                    log.writerow([stem, name, idx, split, label, det.label, round(det.conf, 3)])
                    said[det.label] += 1
                    n += 1
                    saved += 1
                    if saved % preview_every == 1:
                        _save_preview(out / "preview" / f"{stem}.jpg", frame, det, label)
            stats["saved"][split] = n
            stats["model_said"][split] = dict(said.most_common())
            right = said.get(label, 0)
            print(f"[{split}] 저장 {n}장 · 기존 모델이 원래 붙인 이름 {dict(said.most_common(5))}"
                  + (f" → '{label}' 로 맞힌 비율 {right / n:.1%}" if n else ""))
    finally:
        log_f.close()
    (out / "yolo" / "data.yaml").write_text(
        f"path: {(out / 'yolo').resolve().as_posix()}\n"
        "train: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)), encoding="utf-8")
    (out / "ipn_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    if stats["missing_video"]:
        print(f"⚠️ 영상을 못 찾음 {len(stats['missing_video'])}개 (예: {stats['missing_video'][:3]})")
    return stats


def prune_to_classes(out: Path, annot: Path, class_ids: Sequence[int] = POINT_ONLY) -> Dict:
    """이미 만든 IPN 데이터에서 class_ids 구간이 아닌 장면을 지움 (다시 받지 않고 고치기).

    파일 이름 ipn_<label>_<영상이름(# 제거)>_<장면번호>.jpg 로 어느 구간인지 찾는다.
    """
    allowed = set()
    for fname in ("trainlistall.txt", "vallistall.txt"):
        for name, cid, s, e in read_annotations(annot / fname):
            if cid in class_ids:
                key = name.replace("#", "")
                allowed.update((key, i) for i in range(s, e + 1))
    removed = kept = 0
    for img in sorted((out / "yolo" / "images").rglob("ipn_*.jpg")):
        body = img.stem.split("_", 2)[2]          # ipn_one_<영상>_<번호> → <영상>_<번호>
        video, num = body.rsplit("_", 1)
        if (video, int(num)) in allowed:
            kept += 1
            continue
        img.unlink()
        lbl = out / "yolo" / "labels" / img.parent.name / f"{img.stem}.txt"
        if lbl.exists():
            lbl.unlink()
        removed += 1
    print(f"✂️ IPN 정리: {kept}장 남김, {removed}장 지움 (남긴 IPN 클래스 {list(class_ids)})")
    return {"kept": kept, "removed": removed}


def main() -> None:
    ap = argparse.ArgumentParser(description="IPN Hand 가리키기 구간 → YOLO 학습 데이터")
    ap.add_argument("--videos", type=Path, default=None, help="IPN 영상 폴더 (.avi/.mp4)")
    ap.add_argument("--annot", type=Path, required=True,
                    help="annotation_ipnGesture 폴더 (trainlistall.txt, vallistall.txt)")
    ap.add_argument("--out", type=Path, default=Path("data/processed/ipn_point"))
    ap.add_argument("--model", default=str(ROOT / "models" / "YOLOv10n_gestures.pt"),
                    help="손 위치를 찾을 모델 (이름은 무시하고 위치만 씀)")
    ap.add_argument("--every", type=int, default=10, help="몇 장면마다 1장 (30fps → 초당 3장)")
    ap.add_argument("--classes-ipn", nargs="+", type=int, default=list(POINT_ONLY),
                    help="쓸 IPN 클래스 번호 (2 가리키기, 4 클릭, 11 더블클릭 — 모두 검지 하나)")
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--max-videos", type=int, default=0, help="시험용: 앞의 영상 몇 개만 (0=전부)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--prune-only", action="store_true",
                    help="새로 만들지 않고, 이미 만든 --out 에서 --classes-ipn 구간이 아닌 사진만 지움")
    args = ap.parse_args()
    if args.prune_only:
        prune_to_classes(args.out, args.annot, args.classes_ipn)
        return
    if args.videos is None:
        ap.error("--videos 가 필요합니다 (--prune-only 가 아니면)")

    from kiosk.config import load_config
    from kiosk.detector import YoloDetector

    label_map = load_config()["detector"].get("label_map") or {}
    det = YoloDetector(args.model, conf=args.min_conf, device=args.device, label_map=label_map)
    stats = autolabel_ipn(args.videos, args.annot, args.out, det, every=args.every,
                          class_ids=args.classes_ipn,
                          min_conf=args.min_conf, max_videos=args.max_videos)
    print(f"✅ 저장 {stats['saved']}, 손을 못 찾아 건너뜀 {stats['no_hand']}장 → {args.out}")
    print(f"   👉 {args.out / 'preview'} 를 훑어보고 손이 아닌 곳을 잡은 사진은 images·labels 에서 지우기")


if __name__ == "__main__":
    main()
