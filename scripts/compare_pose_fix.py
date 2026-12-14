"""관절점 보정(pose_fix_point) 효과 측정 — 같은 웹캠 영상에서 보정 전/후 손동작 정답률 비교.

키오스크와 똑같이 KioskEngine 으로 손동작 탐지 + 손 관절점을 돌리고, 장면마다
  · 보정 전: 조작 중인 손(active hand)의 탐지 모델 이름 그대로
  · 보정 후: 관절점상 '검지만 펴짐'이면 주먹·엄지 위·아래를 '가리키기'로 고친 이름
을 정답과 비교한다. 정답은 영상 파일 이름으로 정함 (point·side_index → one, fist → fist).

사용 예 (PowerShell, 저장소 폴더에서)
    python scripts\\compare_pose_fix.py videos\\gesture_test\\20261206_202142\\point.mp4 `
        videos\\gesture_test\\20261206_202333\\fist.mp4 videos\\gesture_test\\20261206_202333\\side_index.mp4 `
        --models models/gesture_yolo26n.pt models/YOLOv10n_gestures.pt

결과는 화면과 logs/pose_fix_compare_<시각>.md 에 저장 → docs/experiments.md 로 옮겨 적기.
관절점 모델(models/hand_pose_yolo26n.pt)이 없으면 보정이 일어나지 않으니 먼저 넣어 둘 것.
"""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kiosk.config import load_config  # noqa: E402
from kiosk.engine import KioskEngine  # noqa: E402
from kiosk.gestures import iou  # noqa: E402

TRUTH = {"point": "one", "side_index": "one", "fist": "fist"}


def truth_of(video: Path) -> str:
    stem = video.stem.lower()
    for key, label in TRUTH.items():
        if stem.startswith(key):
            return label
    return stem   # 파일 이름이 클래스 이름이면 그대로 (예: palm.mp4)


def run(video: Path, cfg: dict) -> dict:
    import cv2  # 지연 import

    engine = KioskEngine(cfg)
    if engine.pose is None:
        print("  ⚠️ 관절점 모델이 없어 보정이 일어나지 않습니다 (models/hand_pose_yolo26n.pt)")
    gi = engine.interpreter
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    truth = truth_of(video)
    n = raw_ok = fix_ok = raw_none = changed = 0
    ms_sum = 0.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets, poses, ms = engine.detect_all(frame)
        ms_sum += ms
        gi.update(dets, i / fps, poses)
        i += 1
        n += 1
        if gi.active_box is None or not dets:
            raw_none += 1
            continue
        raw = max(dets, key=lambda d: iou(d.box, gi.active_box))
        fixed = gi._pose_fix(raw)
        raw_ok += raw.label == truth
        fix_ok += fixed.label == truth
        changed += fixed.label != raw.label
    cap.release()
    return {"video": video.name, "truth": truth, "n": n, "raw": raw_ok, "fix": fix_ok,
            "none": raw_none, "changed": changed, "ms": ms_sum / max(n, 1)}


def pct(a: int, n: int) -> str:
    return f"{100 * a / n:.0f}%" if n else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description="관절점 보정 전/후 손동작 정답률 비교")
    ap.add_argument("videos", nargs="+", type=Path, help="웹캠 영상 .mp4 (이름: point/fist/side_index…)")
    ap.add_argument("--models", nargs="+", default=["models/gesture_yolo26n.pt"])
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    base = load_config()
    lines = [f"# 관절점 보정 전/후 비교 ({datetime.now():%Y%m%d_%H%M%S})", "",
             f"- conf ≥ {args.conf} · imgsz {args.imgsz} · 관절점 {base['pose'].get('model_path')}",
             "- 정답률 = 조작 중인 손의 이름이 정답인 장면 / 전체 장면 (손을 못 찾은 장면은 오답으로 셈)", "",
             "| 영상 (정답) | 모델 | 보정 전 | 보정 후 | 바뀐 장면 | 손 못 찾음 | 평균 ms/장 (탐지+관절점) |",
             "|---|---|---|---|---|---|---|"]
    for m in args.models:
        cfg = copy.deepcopy(base)
        cfg["detector"].update(backend="yolo", model_path=str((ROOT / m) if not Path(m).is_absolute() else m),
                               conf=args.conf, imgsz=args.imgsz, fallback_model_path=[])
        print(f"[{Path(m).stem}]")
        for v in args.videos:
            r = run(v, cfg)
            print(f"  {r['video']}: 보정 전 {pct(r['raw'], r['n'])} → 보정 후 {pct(r['fix'], r['n'])}")
            lines.append(f"| {r['video']} ({r['truth']}) | {Path(m).stem} | {pct(r['raw'], r['n'])} | "
                         f"{pct(r['fix'], r['n'])} | {r['changed']} | {pct(r['none'], r['n'])} | {r['ms']:.1f} |")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    out = ROOT / "logs" / f"pose_fix_compare_{datetime.now():%Y%m%d_%H%M%S}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
