"""같은 녹화 영상에 여러 손동작 모델을 돌려 장면별 인식 결과를 표로 비교.

    python scripts/compare_models.py videos/gesture_test/20261206_201500
    python scripts/compare_models.py 폴더 --scene-s 0.5 --snapshots
    python scripts/compare_models.py 폴더 --models models/a.pt models/b.pt

앱과 같은 조건: kiosk/detector.py 의 YoloDetector, configs/app.yaml 의 imgsz·device·label_map,
원본(좌우 반전 안 한) 프레임. 인식 기준 = detector.conf (기본 0.4) 이상인 박스 중 신뢰도 최고.
원인 분석용으로 0.05 이상 약한 박스도 기록 (정답 클래스가 임계값 아래로만 나오는지 확인).

결과: logs/model_compare_<시각>.md (표), logs/model_compare_<시각>_frames.csv (장면마다 모든 박스),
      --snapshots 면 logs/model_compare_<시각>/ 에 장면별 모델 박스 비교 그림
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kiosk.config import load_config  # noqa: E402
from kiosk.detector import YoloDetector  # noqa: E402

DEFAULT_MODELS = ["models/gesture_yolo26n_multi.pt", "models/gesture_yolo26n_multi_e3.pt",
                  "models/YOLOv10n_gestures.pt"]
LOW_CONF = 0.05   # 원인 분석용으로 이 값 이상은 전부 기록
# 파일명에 클래스 이름이 없을 때 정답 추정 (manifest.json 이 있으면 그걸 우선)
GUESS = {"point": "one", "side_index": "one", "fist": "fist"}


def load_clips(paths: list[Path]) -> list[dict]:
    clips = []
    for p in paths:
        if p.is_dir():
            man = p / "manifest.json"
            if man.exists():
                for c in json.loads(man.read_text(encoding="utf-8"))["clips"]:
                    clips.append({**c, "path": p / c["file"]})
            else:
                clips += [{"path": f, "gesture": f.stem, "expected": GUESS.get(f.stem)}
                          for f in sorted(p.glob("*.mp4"))]
        else:
            clips.append({"path": p, "gesture": p.stem, "expected": GUESS.get(p.stem)})
    return clips


def read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps < 240 else 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def cell(dets_per_frame: list[list], thr: float, expected: str | None) -> tuple[str, dict]:
    """한 장면(여러 장면 프레임)의 결과 → 표 칸 글자 + 집계 수치."""
    n = len(dets_per_frame)
    tops = []          # 임계값 이상 최고 박스 (label, conf)
    exp_best = []      # 장면마다 정답 클래스의 최고 신뢰도 (임계값 아래 포함)
    for dets in dets_per_frame:
        ok = [d for d in dets if d.conf >= thr]
        if ok:
            top = max(ok, key=lambda d: d.conf)
            tops.append((top.label, top.conf))
        if expected:
            exp_best.append(max((d.conf for d in dets if d.label == expected), default=0.0))
    stats = {"n": n, "det": len(tops),
             "hit": sum(1 for lab, _ in tops if lab == expected),
             "exp_best": float(np.mean(exp_best)) if exp_best else 0.0}
    if not tops:
        weak = max((d for dets in dets_per_frame for d in dets), key=lambda d: d.conf,
                   default=None)
        txt = "— 없음" + (f" (최고 {weak.label} {weak.conf:.2f})" if weak else "")
        return txt, stats
    cnt = Counter(lab for lab, _ in tops)
    lab, k = cnt.most_common(1)[0]
    mean = np.mean([c for l2, c in tops if l2 == lab])
    mark = "" if expected is None else (" ✅" if lab == expected else " ❌")
    txt = f"{lab} {mean:.2f} ({k}/{n}){mark}"
    others = [f"{o}{m}" for o, m in cnt.most_common()[1:3]]
    if others:
        txt += " · " + ",".join(others)
    return txt, stats


def draw(frame: np.ndarray, dets: list, thr: float, title: str) -> np.ndarray:
    h, w = frame.shape[:2]
    vis = frame.copy()
    for d in dets:
        if d.conf < 0.2:
            continue
        x1, y1, x2, y2 = (int(d.box[0] * w), int(d.box[1] * h), int(d.box[2] * w),
                          int(d.box[3] * h))
        col = (0, 200, 0) if d.conf >= thr else (0, 165, 255)   # 초록=인식, 주황=임계값 아래
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
        cv2.putText(vis, f"{d.label} {d.conf:.2f}", (x1, max(30, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
    cv2.putText(vis, title, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    return cv2.resize(vis, (w * 360 // h, 360))


def main() -> None:
    cfg = load_config()["detector"]
    ap = argparse.ArgumentParser(description="녹화 영상으로 손동작 모델 비교")
    ap.add_argument("inputs", nargs="+", type=Path, help="녹화 폴더(manifest.json) 또는 .mp4")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--scene-s", type=float, default=1.0, help="장면 하나의 길이(초)")
    ap.add_argument("--conf", type=float, default=cfg.get("conf", 0.4), help="인식 임계값")
    ap.add_argument("--imgsz", type=int, default=cfg.get("imgsz", 640))
    ap.add_argument("--device", default=cfg.get("device"))
    ap.add_argument("--snapshots", action="store_true", help="장면별 박스 비교 그림 저장")
    args = ap.parse_args()

    clips = load_clips(args.inputs)
    if not clips:
        sys.exit("영상을 찾지 못했습니다.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    snap_dir = log_dir / f"model_compare_{stamp}"
    if args.snapshots:
        snap_dir.mkdir()

    names = [Path(m).stem for m in args.models]
    # results[clip][model] = 장면마다 박스 목록
    results: dict[str, dict[str, list[list]]] = {}
    frames_cache: dict[str, tuple[list[np.ndarray], float]] = {}
    for c in clips:
        frames_cache[c["gesture"]] = read_frames(c["path"])
        results[c["gesture"]] = {}

    for mpath, mname in zip(args.models, names):
        print(f"[{mname}] 불러오는 중…")
        det = YoloDetector(str(ROOT / mpath) if not Path(mpath).is_absolute() else mpath,
                           conf=LOW_CONF, imgsz=args.imgsz, device=args.device,
                           label_map=cfg.get("label_map") or {})
        det.detect(frames_cache[clips[0]["gesture"]][0][0])   # 첫 실행 준비(워밍업)
        for c in clips:
            frames, _ = frames_cache[c["gesture"]]
            out, ms = [], []
            for f in frames:
                d, t = det.timed_detect(f)
                out.append(d)
                ms.append(t)
            results[c["gesture"]][mname] = out
            print(f"  {c['gesture']}: {len(frames)}장, 평균 {np.mean(ms):.1f} ms/장")

    # ---- 표 만들기 ----
    md = [f"# 손동작 모델 비교 ({stamp})", "",
          f"- 영상: {', '.join(str(c['path'].relative_to(ROOT) if c['path'].is_relative_to(ROOT) else c['path']) for c in clips)}",
          f"- 인식 임계값 conf ≥ {args.conf} · imgsz {args.imgsz} · 장면 {args.scene_s}초",
          "- 칸 = `가장 많이 나온 클래스 평균신뢰도 (그 클래스가 나온 장면 프레임 수/전체)` "
          "✅정답 ❌오답, `·` 뒤는 같은 장면의 다른 클래스(프레임 수)", ""]
    summary_rows = []
    csv_rows = []
    for c in clips:
        g, exp = c["gesture"], c.get("expected")
        frames, fps = frames_cache[g]
        per = max(1, round(fps * args.scene_s))
        md += [f"## {g} (정답: {exp or '?'})", "",
               "| 장면 | " + " | ".join(names) + " |",
               "|---|" + "---|" * len(names)]
        tot = {m: {"n": 0, "det": 0, "hit": 0, "exp_best": []} for m in names}
        for s in range(0, len(frames), per):
            row = [f"{s / fps:.1f}–{min(len(frames), s + per) / fps:.1f}s"]
            for m in names:
                txt, st = cell(results[g][m][s:s + per], args.conf, exp)
                row.append(txt)
                for k in ("n", "det", "hit"):
                    tot[m][k] += st[k]
                tot[m]["exp_best"].append(st["exp_best"])
            md.append("| " + " | ".join(row) + " |")
            if args.snapshots:
                mid = min(len(frames) - 1, s + per // 2)
                tiles = [draw(frames[mid], results[g][m][mid], args.conf, m) for m in names]
                cv2.imwrite(str(snap_dir / f"{g}_{s / fps:05.1f}s.jpg"), np.hstack(tiles))
        md.append("")
        for m in names:
            t = tot[m]
            summary_rows.append(
                f"| {g} ({exp}) | {m} | {t['hit'] / t['n']:.0%} | "
                f"{(t['det'] - t['hit']) / t['n']:.0%} | {1 - t['det'] / t['n']:.0%} | "
                f"{np.mean(t['exp_best']):.2f} |")
        for i in range(len(frames)):
            for m in names:
                for d in results[g][m][i]:
                    csv_rows.append([g, exp, i, round(i / fps, 3), m, d.label, round(d.conf, 4),
                                     *[round(v, 4) for v in d.box]])

    md[6:6] = ["## 요약 (프레임 단위)", "",
               "| 영상 (정답) | 모델 | 정답 인식 | 오답 | 못 찾음 | 정답 클래스 평균 최고신뢰도 |",
               "|---|---|---|---|---|---|", *summary_rows, "",
               "> 정답 클래스 평균 최고신뢰도: 임계값 아래도 포함한 장면마다 정답 클래스 박스 신뢰도의 평균. "
               "이 값이 0.2~0.4 근처면 '알긴 하는데 자신이 없음', 0 근처면 '그 손동작으로 전혀 안 봄'.", ""]
    md_path = log_dir / f"model_compare_{stamp}.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    with open(log_dir / f"model_compare_{stamp}_frames.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["clip", "expected", "frame", "t_s", "model", "label", "conf",
                    "x1", "y1", "x2", "y2"])
        w.writerows(csv_rows)
    print("\n".join(md))
    print(f"\n저장: {md_path}" + (f"\n그림: {snap_dir}" if args.snapshots else ""))


if __name__ == "__main__":
    main()
