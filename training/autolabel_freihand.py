"""FreiHAND (손 3D 관절점 정답) → 손동작 박스 라벨 자동 생성.

왜 이 데이터인가
    FreiHAND 는 32명의 손을 여러 대의 카메라로 찍어 **3D 관절점 21개를 정밀하게 맞춘** 데이터
    (32,560 자세 × 배경을 바꾼 4가지 버전 = 130,240장, 224×224 손 사진, 연구용·비상업 무료).
    Ultralytics Hand Keypoints 는 MediaPipe 가 찍은 2D 점이라 틀린 게 섞였지만, 여기는 3D 정답이라 믿을 수 있다.
    특히 **검지가 카메라 쪽을 향해 사진에선 짧아 보이는 자세**도 3D 로는 '곧게 펴짐'이 그대로 보여서
    키오스크에서 문제였던 '정면으로 눕힌 검지'를 one 으로 정확히 라벨링할 수 있다.

판정 규칙
    training/autolabel_keypoints.py 의 classify_hand 를 그대로 사용 (각도·거리 비율 → 2D·3D 모두 같은 규칙)
    박스: 3D 점을 카메라 행렬 K 로 사진에 투영 → 점을 감싸는 상자를 15% 넓힘 (손바닥 가장자리까지)

입력 (FreiHAND_pub_v2.zip 을 푼 폴더)
    training_xyz.json  [32560][21][3]   training_K.json  [32560][3][3]
    training/rgb/%08d.jpg  (번호 = 자세번호 + 32560 × 버전번호, 버전: gs/hom/sample/auto)
출력: <out>/yolo/images/{train,val}/fh_*.jpg, labels/..., data.yaml, freihand_stats.json
    같은 자세의 4가지 버전은 같은 split 에 둠 (검증 정보가 새지 않게, 자세번호 % 10 == 0 → val)

사용 예
    python training/autolabel_freihand.py --src /content/FreiHAND_pub_v2 --out /content/fh_gesture
출처 표기: Zimmermann et al., "FreiHAND", ICCV 2019 (발표 자료·보고서에 인용)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.autolabel_keypoints import (DEFAULT_CLASSES, KEEP, classify_hand,  # noqa: E402
                                          write_data_yaml)

N_POSES = 32560
VERSIONS = ("gs", "hom", "sample", "auto")


def project(xyz: Sequence[Sequence[float]],
            K: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
    """3D 점 → 사진 좌표(픽셀). uv = K · xyz 를 z 로 나눔."""
    out = []
    for x, y, z in xyz:
        u = K[0][0] * x + K[0][1] * y + K[0][2] * z
        v = K[1][0] * x + K[1][1] * y + K[1][2] * z
        w = K[2][0] * x + K[2][1] * y + K[2][2] * z
        out.append((u / w, v / w))
    return out


def hand_box(uv: Sequence[Tuple[float, float]], size: Tuple[int, int],
             pad: float = 0.15) -> Optional[Tuple[float, float, float, float]]:
    """투영한 점 → YOLO 박스 (cx, cy, w, h, 0~1). 사진 밖으로 많이 나가면 None."""
    W, H = size
    xs, ys = [p[0] for p in uv], [p[1] for p in uv]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, x2 = max(0.0, x1 - px), min(float(W), x2 + px)
    y1, y2 = max(0.0, y1 - py), min(float(H), y2 + py)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def _find(src: Path, name: str) -> Path:
    hits = sorted(src.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} 을(를) {src} 아래에서 찾지 못했습니다")
    return hits[0]


def convert(src: Path, out: Path, classes: Sequence[str] = DEFAULT_CLASSES,
            keep: Sequence[str] = KEEP, versions: Sequence[str] = VERSIONS,
            max_per_class: int = 0, max_other: int = 0, val_every: int = 10,
            image_size: Tuple[int, int] = (224, 224), prefix: str = "fh") -> Dict:
    """FreiHAND → YOLO 탐지 데이터.

    max_per_class: 손동작별 '자세' 수 상한 (버전 수만큼 사진이 곱해짐, 0=제한 없음)
    max_other: one·fist 를 뺀 손동작(손바닥 등)만의 상한 → 검지·주먹은 전부 쓰고 나머지 쏠림만 막음
    """
    xyz_all = json.loads(_find(src, "training_xyz.json").read_text())
    K_all = json.loads(_find(src, "training_K.json").read_text())
    rgb = src / "training" / "rgb"
    if not rgb.exists():
        rgb = _find(src, "rgb")
    n = len(xyz_all)
    for split in ("train", "val"):
        (out / "yolo" / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "yolo" / "labels" / split).mkdir(parents=True, exist_ok=True)

    poses: Counter = Counter()      # 손동작별 사용한 자세 수
    every_pose: Counter = Counter()  # 손동작별 전체 자세 수 (상한 전)
    images = {"train": Counter(), "val": Counter()}
    skipped: Counter = Counter()
    for i in range(n):
        name = classify_hand(xyz_all[i])
        every_pose[name or "애매/기타"] += 1
        if name is None or name not in keep:
            continue
        if max_per_class and poses[name] >= max_per_class:
            continue
        if max_other and name not in ("one", "fist") and poses[name] >= max_other:
            continue
        box = hand_box(project(xyz_all[i], K_all[i]), image_size)
        if box is None:
            skipped["박스 이상"] += 1
            continue
        split = "val" if i % val_every == 0 else "train"
        line = f"{list(classes).index(name)} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n"
        used = False
        for v in versions:
            img = rgb / f"{i + n * VERSIONS.index(v):08d}.jpg"
            if not img.exists():
                skipped["사진 없음"] += 1
                continue
            stem = f"{prefix}_{v}_{i:05d}"
            shutil.copy2(img, out / "yolo" / "images" / split / f"{stem}.jpg")
            (out / "yolo" / "labels" / split / f"{stem}.txt").write_text(line, encoding="utf-8")
            images[split][name] += 1
            used = True
        if used:
            poses[name] += 1

    write_data_yaml(out / "yolo" / "data.yaml", out / "yolo", classes)
    stats = {"source": str(src), "poses_all": dict(every_pose), "poses_used": dict(poses),
             "images": {k: dict(v) for k, v in images.items()}, "skipped": dict(skipped)}
    (out / "freihand_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(f"전체 {n}개 자세의 판정: {dict(every_pose.most_common())}")
    print(f"사용한 자세 {dict(poses)} → 사진 train {dict(images['train'])} / val {dict(images['val'])}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="FreiHAND 3D 관절점 → 손동작 박스 라벨")
    ap.add_argument("--src", type=Path, required=True, help="FreiHAND_pub_v2 를 푼 폴더")
    ap.add_argument("--out", type=Path, default=Path("data/processed/fh_gesture"))
    ap.add_argument("--keep", nargs="+", default=list(KEEP))
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS,
                    help="배경 버전 (4개 모두 = 같은 자세를 배경만 바꿔 4장)")
    ap.add_argument("--max-per-class", type=int, default=0, help="손동작별 자세 수 상한 (0=제한 없음)")
    ap.add_argument("--max-other", type=int, default=1000,
                    help="one·fist 외 손동작의 자세 수 상한 (검지·주먹은 전부 사용)")
    args = ap.parse_args()
    convert(args.src, args.out, keep=args.keep, versions=args.versions,
            max_per_class=args.max_per_class, max_other=args.max_other)


if __name__ == "__main__":
    main()
