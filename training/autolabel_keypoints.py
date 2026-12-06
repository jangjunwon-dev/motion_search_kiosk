"""손 관절점(21점) 데이터 → 손동작 박스 라벨 자동 생성 (여러 각도·자세 데이터 늘리기).

왜 필요한가
    HaGRID 는 사람이 카메라 정면에서 손동작을 보여 주는 사진이 대부분이라,
    비스듬히·옆으로·눕혀 든 손은 학습한 적이 적다 → 키오스크에서 각도가 바뀌면 오인식.
    손 관절점 데이터(Ultralytics Hand Keypoints, 약 2만 6천 장)는 손 각도·배경이 다양하지만
    '손동작 이름'이 없다. 관절점 위치로 손가락이 펴졌는지/접혔는지 계산해 이름을 자동으로 붙인다.

판정 규칙 (사진이 돌아가 있어도 같은 결과 — 각도와 거리 '비율'만 사용)
    손가락 하나(검지·중지·약지·새끼) = MCP(뿌리) → PIP → DIP → TIP(끝) 4점
      펴짐: 두 마디에서 꺾인 각도 합이 작고(거의 일직선) 끝이 PIP 보다 손목에서 멀다
      접힘: 끝이 PIP 보다 손목에 가깝다(손바닥 쪽으로 말림) 또는 크게 꺾였다
      그 사이(애매): 판정 안 함
    손동작
      one(가리키기) = 검지만 펴짐, 나머지 셋 접힘 (엄지는 상관없음)
      fist(주먹)    = 네 손가락 접힘 + 엄지가 손바닥 가까이 (엄지가 나와 있으면 like/dislike 일 수 있어 제외)
      palm(손바닥)  = 네 손가락 모두 펴짐
      peace(브이)   = 검지·중지 펴짐, 약지·새끼 접힘
    사진 속 손 중 하나라도 애매하거나 다른 손동작이면 그 사진은 통째로 뺀다
    (라벨 없는 손이 남으면 모델이 '손이 아님'으로 잘못 배움)

두 번 확인 (--check-model, 권장)
    이 데이터의 관절점은 사람이 아니라 MediaPipe 가 찍은 것이라 틀린 경우가 있다
    (직접 확인: 엄지를 내린 '싫어요' 손이 엄지 점이 손바닥에 찍혀 '주먹'으로 판정되는 등).
    그래서 HaGRID 로 학습된 공개 모델에도 같은 사진을 보여 주고,
    **관절점 규칙과 모델이 같은 손동작이라고 할 때만** 쓴다
    (두 방법이 서로 다르게 틀리므로 둘 다 틀릴 확률이 낮음).
    일치하지 않은 조합은 stats.json 의 disagree 에 기록 → 발표 자료(규칙 vs 모델 비교)로 사용

입력 (Ultralytics pose 형식)
    <src>/images/{train,val}/*.jpg
    <src>/labels/{train,val}/*.txt   "0 cx cy w h  x1 y1 v1 ... x21 y21 v21" (0~1)
출력 (prepare_hagrid.py · autolabel_video.py 와 같은 YOLO 탐지 형식, 클래스 번호도 같음)
    <out>/yolo/images/{train,val}/kp_*.jpg, labels/{train,val}/kp_*.txt, data.yaml
    <out>/autolabel_keypoints_stats.json  손동작별 개수, 버린 사진 수

사용 예 (Colab 노트북 9~10번 셀이 이 순서로 실행)
    python training/autolabel_keypoints.py --out /content/kp_gesture          # 데이터 자동 다운로드
    python training/autolabel_keypoints.py --src D:/datasets/hand-keypoints --out data/processed/kp_gesture
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:   # python training/xxx.py 로 실행해도 kiosk 패키지를 찾게
    sys.path.insert(0, str(ROOT))

DEFAULT_CLASSES = ["one", "fist", "palm", "like", "dislike", "peace"]  # prepare_hagrid.py 와 같은 순서
KEEP = ("one", "fist", "palm", "peace")   # 관절점으로 확실히 판정 가능한 것만

WRIST = 0
THUMB_TIP = 4
INDEX_MCP, MIDDLE_MCP = 5, 9
FINGERS = {  # 손가락: (MCP, PIP, DIP, TIP) 번호
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# 임계값 (도·비율) — 바꾸면 docs/experiments.md 에 이유 기록
EXT_MAX_BEND = 50.0      # 펴짐: PIP·DIP 에서 꺾인 각도 합이 이보다 작음
CURL_MIN_BEND = 120.0    # 접힘: 꺾인 각도 합이 이보다 큼
THUMB_OUT_RATIO = 0.9    # 엄지 끝~검지 뿌리 거리 > 손바닥 길이 × 이 값 → 엄지가 나와 있음

Point = Sequence[float]   # (x, y) 사진 좌표 또는 (x, y, z) 3D 좌표 — 둘 다 같은 규칙


def _dist(a: Point, b: Point) -> float:
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def _bend(a: Point, b: Point, c: Point) -> Optional[float]:
    """b 에서 꺾인 각도(도). 일직선 = 0, 완전히 되접힘 = 180. 길이가 0 이면 None."""
    v1 = [q - p for p, q in zip(a, b)]
    v2 = [q - p for p, q in zip(b, c)]
    n1 = math.sqrt(sum(v * v for v in v1))
    n2 = math.sqrt(sum(v * v for v in v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos = max(-1.0, min(1.0, sum(p * q for p, q in zip(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def finger_state(kpts: Sequence[Point], finger: str) -> Optional[str]:
    """'ext'(펴짐) / 'curl'(접힘) / None(애매)."""
    mcp, pip, dip, tip = (kpts[i] for i in FINGERS[finger])
    wrist = kpts[WRIST]
    b1, b2 = _bend(mcp, pip, dip), _bend(pip, dip, tip)
    if b1 is None or b2 is None:
        return None   # 손가락이 카메라를 똑바로 향해 점이 겹침 → 판정 불가
    bend = b1 + b2
    tip_far = _dist(wrist, tip) > _dist(wrist, pip)
    if bend < EXT_MAX_BEND and tip_far:
        return "ext"
    if not tip_far or bend > CURL_MIN_BEND:
        return "curl"
    return None


def thumb_out(kpts: Sequence[Point]) -> bool:
    """엄지가 손바닥에서 떨어져 나와 있는가 (손바닥 길이 = 손목~중지 뿌리)."""
    palm = _dist(kpts[WRIST], kpts[MIDDLE_MCP])
    if palm < 1e-6:
        return True   # 판정 불가 → 주먹으로 보지 않게
    return _dist(kpts[THUMB_TIP], kpts[INDEX_MCP]) > palm * THUMB_OUT_RATIO


def classify_hand(kpts: Sequence[Point]) -> Optional[str]:
    """관절점 21개 → 손동작 이름 (one/fist/palm/peace) 또는 None(애매·다른 동작)."""
    s = {f: finger_state(kpts, f) for f in FINGERS}
    if None in s.values():
        return None
    pattern = tuple(s[f] == "ext" for f in ("index", "middle", "ring", "pinky"))
    if pattern == (True, False, False, False):
        return "one"
    if pattern == (False, False, False, False):
        return None if thumb_out(kpts) else "fist"
    if pattern == (True, True, True, True):
        return "palm"
    if pattern == (True, True, False, False):
        return "peace"
    return None


def parse_pose_line(line: str) -> Optional[Tuple[Tuple[float, float, float, float], List[Point],
                                                 List[float]]]:
    """'0 cx cy w h x y v ...' → (박스, 관절점 21개, 보임 값). 형식이 다르면 None."""
    vals = [float(v) for v in line.split()]
    if len(vals) == 5 + 21 * 3:
        k = vals[5:]
        pts = [(k[i * 3], k[i * 3 + 1]) for i in range(21)]
        vis = [k[i * 3 + 2] for i in range(21)]
    elif len(vals) == 5 + 21 * 2:
        k = vals[5:]
        pts = [(k[i * 2], k[i * 2 + 1]) for i in range(21)]
        vis = [1.0] * 21
    else:
        return None
    return (vals[1], vals[2], vals[3], vals[4]), pts, vis


Hands = List[Tuple[str, Tuple[float, float, float, float]]]


def clip_box(box: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """사진 밖으로 조금 나간 박스(손이 가장자리에 잘린 사진)를 0~1 안으로 자름.

    그대로 두면 Ultralytics 가 'out of bounds coordinates' 로 그 사진을 통째로 버림.
    """
    cx, cy, w, h = box
    x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
    x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    return ((x1 + x2) / 2, (y1 + y2) / 2, max(0.0, x2 - x1), max(0.0, y2 - y1))


def label_image(label_text: str, keep: Sequence[str] = KEEP) -> Tuple[Optional[Hands], str]:
    """한 사진의 라벨 파일 → ([(손동작, 박스), ...], 사유). 하나라도 애매하면 (None, 사유)."""
    out = []
    for line in label_text.strip().splitlines():
        if not line.strip():
            continue
        parsed = parse_pose_line(line)
        if parsed is None:
            return None, "형식 다름"
        box, pts, vis = parsed
        if min(vis) <= 0:
            return None, "가려진 관절점"
        name = classify_hand(pts)
        if name is None:
            return None, "애매한 손"
        if name not in keep:
            return None, "제외한 손동작"
        out.append((name, clip_box(box)))
    if not out:
        return None, "손 없음"
    return out, "사용"


Box = Tuple[float, float, float, float]
Checker = Callable[[Path], List[Tuple[str, Box]]]   # 사진 → [(손동작, (x1,y1,x2,y2) 0~1), ...]


def _xyxy(b: Box) -> Box:
    cx, cy, w, h = b
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def model_agrees(hands: Hands, preds: List[Tuple[str, Box]], min_iou: float = 0.4
                 ) -> Tuple[bool, List[Tuple[str, str]]]:
    """모든 손이 '겹치는 위치에 같은 이름'으로 모델에게도 탐지됐는가. 다른 손: (규칙, 모델) 목록."""
    from kiosk.gestures import iou

    bad = []
    for name, box in hands:
        xy = _xyxy(box)
        best = max(preds, key=lambda p: iou(xy, p[1]), default=None)
        got = best[0] if best and iou(xy, best[1]) >= min_iou else "못찾음"
        if got != name:
            bad.append((name, got))
    return not bad, bad


def yolo_checker(model_path: str, conf: float = 0.3) -> Checker:
    """공개 HaGRID 모델(34클래스)로 확인. configs/app.yaml 의 label_map 으로 이름을 우리 이름에 맞춤."""
    import cv2

    from kiosk.config import load_config
    from kiosk.detector import YoloDetector

    label_map = load_config()["detector"].get("label_map") or {}
    det = YoloDetector(model_path, conf=conf, imgsz=320, label_map=label_map)

    def check(img_path: Path) -> List[Tuple[str, Box]]:
        frame = cv2.imread(str(img_path))
        return [(d.label, tuple(d.box)) for d in det.detect(frame)] if frame is not None else []
    return check


def find_source() -> Path:
    """Ultralytics Hand Keypoints 데이터 위치 (없으면 자동 다운로드, 약 369MB)."""
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset("hand-keypoints.yaml")
    return Path(info["path"])


def convert(src: Path, out: Path, classes: Sequence[str] = DEFAULT_CLASSES,
            keep: Sequence[str] = KEEP, splits: Sequence[str] = ("train", "val"),
            prefix: str = "kp", max_per_class: int = 0,
            checker: Optional[Checker] = None) -> Dict:
    """관절점 데이터 → YOLO 탐지 데이터.

    max_per_class>0 이면 손동작별 사진 수 상한(손바닥 사진이 너무 많아 쏠리는 것 방지).
    checker 가 있으면 모델도 같은 손동작이라고 할 때만 사용 (두 번 확인).
    """
    stats: Dict = {"source": str(src), "splits": {}}
    for split in splits:
        img_dir, lbl_dir = src / "images" / split, src / "labels" / split
        if not lbl_dir.exists():
            continue
        o_img, o_lbl = out / "yolo" / "images" / split, out / "yolo" / "labels" / split
        o_img.mkdir(parents=True, exist_ok=True)
        o_lbl.mkdir(parents=True, exist_ok=True)
        kept: Counter = Counter()
        images: Counter = Counter()
        reasons: Counter = Counter()
        disagree: Counter = Counter()
        for lbl in sorted(lbl_dir.glob("*.txt")):
            hands, why = label_image(lbl.read_text(encoding="utf-8"), keep)
            reasons[why] += 1
            if hands is None:
                continue
            main = hands[0][0]
            if max_per_class and images[main] >= max_per_class:
                reasons["상한 초과"] += 1
                continue
            img = next((p for p in (img_dir / f"{lbl.stem}{e}" for e in (".jpg", ".jpeg", ".png"))
                        if p.exists()), None)
            if img is None:
                reasons["사진 없음"] += 1
                continue
            if checker is not None:
                ok, bad = model_agrees(hands, checker(img))
                if not ok:
                    reasons["모델과 불일치"] += 1
                    disagree.update(f"규칙 {r} / 모델 {m}" for r, m in bad)
                    continue
            name = f"{prefix}_{lbl.stem}"
            shutil.copy2(img, o_img / f"{name}{img.suffix}")
            (o_lbl / f"{name}.txt").write_text(
                "".join(f"{classes.index(n)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n"
                        for n, b in hands), encoding="utf-8")
            images[main] += 1
            kept.update(n for n, _ in hands)
        stats["splits"][split] = {"boxes": dict(kept), "images": sum(images.values()),
                                  "reasons": dict(reasons),
                                  "disagree": dict(disagree.most_common())}
        print(f"[{split}] 사용 {sum(images.values())}장 · 손동작별 박스 {dict(kept)}")
        print(f"        사유별 사진 수 {dict(reasons)}")
        if disagree:
            print(f"        규칙·모델 불일치 상위 {disagree.most_common(6)}")
    write_data_yaml(out / "yolo" / "data.yaml", out / "yolo", classes, splits)
    (out / "autolabel_keypoints_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def write_data_yaml(path: Path, root: Path, classes: Sequence[str],
                    splits: Sequence[str] = ("train", "val")) -> None:
    lines = [f"path: {root.as_posix()}"]
    for s in splits:
        lines.append(f"{s}: images/{s}")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(classes)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_combined_yaml(path: Path, roots: Sequence[Path], classes: Sequence[str] = DEFAULT_CLASSES,
                        test_root: Optional[Path] = None) -> str:
    """여러 YOLO 데이터 폴더(<root>/images/{train,val})를 복사 없이 합쳐 학습하는 data.yaml.

    test 는 test_root(보통 HaGRID) 하나만 → 기존 모델과 같은 시험 문제로 비교 가능.
    """
    def lst(split: str) -> List[str]:
        return [(Path(r) / "images" / split).as_posix() for r in roots
                if (Path(r) / "images" / split).exists()]

    lines = ["train:"] + [f"  - {p}" for p in lst("train")]
    lines += ["val:"] + [f"  - {p}" for p in lst("val")]
    if test_root and (Path(test_root) / "images" / "test").exists():
        lines.append(f"test: {(Path(test_root) / 'images' / 'test').as_posix()}")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(classes)]
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="손 관절점 데이터 → 손동작 박스 라벨 자동 생성")
    ap.add_argument("--src", type=Path, default=None,
                    help="hand-keypoints 폴더 (images/, labels/). 없으면 자동 다운로드")
    ap.add_argument("--out", type=Path, default=Path("data/processed/kp_gesture"))
    ap.add_argument("--keep", nargs="+", default=list(KEEP), help="만들 손동작")
    ap.add_argument("--max-per-class", type=int, default=2000,
                    help="손동작별 사진 수 상한 (0=제한 없음). 손바닥이 대부분이라 상한을 둠")
    ap.add_argument("--check-model", default=None,
                    help="두 번 확인용 공개 모델 (예: models/YOLOv10n_gestures.pt). 없으면 규칙만 사용")
    ap.add_argument("--combine", nargs="*", type=Path, default=None,
                    help="함께 학습할 YOLO 폴더들 (예: /content/hagrid_v1/yolo)"
                         " → <out>/combined.yaml 생성")
    args = ap.parse_args()

    src = args.src or find_source()
    checker = yolo_checker(args.check_model) if args.check_model else None
    if checker is None:
        print("⚠️ --check-model 없이 관절점 규칙만 사용합니다 (틀린 라벨이 섞일 수 있음)")
    convert(src, args.out, keep=args.keep, max_per_class=args.max_per_class, checker=checker)
    if args.combine is not None:
        roots = [*args.combine, args.out / "yolo"]
        text = write_combined_yaml(args.out / "combined.yaml", roots,
                                   test_root=args.combine[0] if args.combine else None)
        print(f"✅ 합친 학습 설정 → {args.out / 'combined.yaml'}\n{text}")


if __name__ == "__main__":
    main()
