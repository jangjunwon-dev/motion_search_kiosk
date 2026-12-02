"""추가로 받은 HaGRID 사진에서 기존 데이터(hagrid_v1)와 겹치는 것을 빼기 (시험 문제 유출 방지).

왜 필요한가
    HaGRID 384p 축소판(약 50만 장)은 원본 HaGRID 거의 전체라
    hagrid_v1(일부만 뽑은 것)과 같은 사진이 들어 있다.
    1) 같은 사진이 학습에 두 번 → 중복 (빼기)
    2) hagrid_v1 의 검증·시험(val/test) 사진, 또는 **같은 사람**의 다른 사진이 학습에 들어가면
       시험 점수가 부풀려져 기존 모델과 공정하게 비교할 수 없음 → 그 사람(user_id)의 사진은 모두 빼기

사용 예 (Colab 9-c 셀)
    python training/filter_overlap.py --extra /content/hagrid_more/yolo \
        --ref /content/hagrid_v1/yolo --ann-dir /content/hagrid384
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Set

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def stems(root: Path, splits: Iterable[str]) -> Set[str]:
    """<root>/images/<split>/ 의 파일 이름(확장자 뺀 것 = HaGRID 이미지ID)."""
    out: Set[str] = set()
    for s in splits:
        d = root / "images" / s
        if d.exists():
            out |= {p.stem for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    return out


def user_index(ann_dir: Path) -> Dict[str, str]:
    """HaGRID 주석 JSON 전부 → {이미지ID: user_id}."""
    idx: Dict[str, str] = {}
    for js in ann_dir.rglob("*.json"):
        try:
            data = json.loads(js.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict) and v.get("user_id"):
                    idx[k] = str(v["user_id"])
    return idx


def filter_overlap(extra: Path, ref: Path, users: Dict[str, str]) -> Dict[str, int]:
    """extra 의 모든 split 에서 ref 와 같은 사진, ref val/test 와 같은 사람의 사진을 지움."""
    ref_all = stems(ref, ("train", "val", "test"))
    held_out = stems(ref, ("val", "test"))
    banned_users = {users[s] for s in held_out if s in users}
    removed = {"같은 사진": 0, "시험용과 같은 사람": 0, "남음": 0}
    for split in ("train", "val", "test"):
        d = extra / "images" / split
        if not d.exists():
            continue
        for img in list(d.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            why = None
            if img.stem in ref_all:
                why = "같은 사진"
            elif users.get(img.stem) in banned_users:
                why = "시험용과 같은 사람"
            if why is None:
                removed["남음"] += 1
                continue
            img.unlink()
            lbl = extra / "labels" / split / f"{img.stem}.txt"
            if lbl.exists():
                lbl.unlink()
            removed[why] += 1
    return removed


def main() -> None:
    ap = argparse.ArgumentParser(description="추가 HaGRID 데이터에서 기존 데이터와 겹치는 사진 빼기")
    ap.add_argument("--extra", type=Path, required=True, help="추가 데이터 YOLO 폴더")
    ap.add_argument("--ref", type=Path, required=True, help="기존 데이터 YOLO 폴더 (hagrid_v1/yolo)")
    ap.add_argument("--ann-dir", type=Path, required=True, help="추가 데이터의 HaGRID 주석 폴더")
    args = ap.parse_args()
    res = filter_overlap(args.extra, args.ref, user_index(args.ann_dir))
    print(f"✅ 겹침 정리: {res}")


if __name__ == "__main__":
    main()
