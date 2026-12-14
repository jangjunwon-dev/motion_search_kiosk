"""시연용 손동작 모델 결정 측정 — 실제 키오스크와 같은 경로로 녹화 영상을 돌려 명령 단위로 비교.

경로 (kiosk/ 코드를 그대로 사용, 수정 없음)
    KioskEngine(cfg) → 프레임마다 engine.detect_all(frame)   (YOLO 탐지 + 3D 검증 + 커서용 관절점)
                     → engine.interpreter.update(dets, t, poses)   t = 프레임 번호 / fps (영상 시각)

측정값 (영상마다 interpreter·verify_fixed 를 새로 시작)
    1. detect_all 1회 시간 평균·p95 (ms) → FPS = 1000 / 평균  (카메라 읽기·화면 전송은 제외)
    2. 오발동: point·side_index 영상에서 나온 click, confirm/back/home 이벤트 수
    3. 주먹 인식: fist 영상에서 조작 중인 손(select_active_hand 결과) 라벨이 grab_labels 인 장면 비율
    4. 가리키기 유지: point·side_index 영상에서 stable_gesture 가 pointer_labels 인 장면 비율
    5. 바로잡은 장면 수: engine.verify_fixed
    비율의 분모 = 영상의 전체 장면(프레임) 수

사용 예 (PowerShell, 저장소 폴더에서)
    python scripts\\decide_demo_model.py                       # 기본 모델 2개 × 기본 영상 3개, device 설정값
    python scripts\\decide_demo_model.py --device cpu          # CPU 강제
결과: 화면 + logs/decide_demo_model_<시각>_<장치>.md
"""

from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kiosk.config import load_config  # noqa: E402
from kiosk.engine import KioskEngine  # noqa: E402

DEFAULT_MODELS = ["models/YOLOv10n_gestures.pt", "models/gesture_yolo26n.pt"]
DEFAULT_VIDEOS = ["videos/gesture_test/20261206_202142/point.mp4",
                  "videos/gesture_test/20261206_202333/fist.mp4",
                  "videos/gesture_test/20261206_202333/side_index.mp4"]
POINTING = ("point", "side_index")          # 가리키기만 한 영상 (파일 이름 기준)
MISFIRE_HOLD = ("confirm", "back", "home")  # 가리키기 영상에서 나오면 오발동


def read_video(path: Path) -> tuple[list[np.ndarray], float]:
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


def run_video(engine: KioskEngine, frames: list[np.ndarray], fps: float) -> dict:
    """영상 1개를 처음부터 끝까지 키오스크 경로로 돌림 (해석기·보정 횟수는 새로 시작)."""
    engine.interpreter = engine.new_interpreter()
    engine.verify_fixed = 0
    cfg = engine.interpreter.cfg
    ms, events = [], Counter()
    grab = pointer = hand_found = 0
    for i, frame in enumerate(frames):
        dets, poses, dt = engine.detect_all(frame)
        ms.append(dt)
        for e in engine.interpreter.update(dets, i / fps, poses):
            events[e.type] += 1
        active = engine.interpreter.active_box
        if active is not None:
            hand_found += 1
            # 조작 중인 손 = active_box 와 같은 박스 (같은 박스가 여럿이면 신뢰도 최고 — 해석기와 같은 규칙)
            label = max((d for d in dets if d.box == active), key=lambda d: d.conf).label
            grab += label in cfg.grab_labels
        pointer += engine.interpreter.stable_gesture in cfg.pointer_labels
    n = len(frames)
    return {"n": n, "ms": ms, "events": events, "grab": grab / n, "pointer": pointer / n,
            "hand": hand_found / n, "fixed": engine.verify_fixed}


def main() -> None:
    ap = argparse.ArgumentParser(description="시연 모델 결정 측정 (키오스크 경로 그대로)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--videos", nargs="+", type=Path, default=[ROOT / v for v in DEFAULT_VIDEOS])
    ap.add_argument("--device", default=None,
                    help="cpu / 0 … 생략하면 configs/app.yaml 값 (null = GPU 있으면 GPU)")
    ap.add_argument("--warmup", type=int, default=5, help="측정 전 버리는 실행 횟수 (모델 준비)")
    args = ap.parse_args()

    base = load_config()
    videos = [(v, *read_video(v)) for v in args.videos]
    for v, frames, fps in videos:
        print(f"영상 {v.name}: {len(frames)}장, {fps:.2f} fps")

    rows = {}
    for model in args.models:
        cfg = copy.deepcopy(base)
        cfg["detector"]["model_path"] = model
        cfg["detector"]["fallback_model_path"] = None   # 없는 모델이 다른 모델로 바뀌지 않게
        if args.device is not None:
            cfg["detector"]["device"] = args.device
            cfg["pose"]["device"] = args.device
        cfg["log_events"] = False                       # 측정 중 logs/events_*.csv 안 만듦
        engine = KioskEngine(cfg)
        assert engine.pose is not None and engine.verify3d is not None, \
            "관절점 모델 또는 3D 검증이 꺼져 있음 — 실제 키오스크와 조건이 다름"
        for _ in range(args.warmup):
            engine.detect_all(videos[0][1][0])
        name = Path(model).stem
        rows[name] = {}
        for v, frames, fps in videos:
            r = run_video(engine, frames, fps)
            rows[name][v.stem] = r
            print(f"[{name}] {v.stem}: 평균 {np.mean(r['ms']):.1f} ms, 이벤트 {dict(r['events'])}, "
                  f"바로잡음 {r['fixed']}")

    dev = args.device or base["detector"].get("device") or "auto"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md = [f"# 시연 모델 결정 측정 ({stamp}, device={dev})", "",
          "영상: " + ", ".join(str(v.relative_to(ROOT)) if v.is_relative_to(ROOT) else str(v)
                             for v, _, _ in videos), "",
          "## 요약", "",
          "| 모델 | 평균 ms (FPS) | p95 ms (FPS) | 오발동 click | 오발동 confirm/back/home "
          "| 주먹 인식 (grab) | 가리키기 유지 | 바로잡은 장면 |",
          "|---|---|---|---|---|---|---|---|"]
    for name, per in rows.items():
        all_ms = np.concatenate([r["ms"] for r in per.values()])
        mean, p95 = float(np.mean(all_ms)), float(np.percentile(all_ms, 95))
        pts = [per[k] for k in per if k in POINTING]
        click = sum(r["events"]["click"] for r in pts)
        hold = sum(r["events"][k] for r in pts for k in MISFIRE_HOLD)
        fist = per.get("fist")
        keep_n = sum(r["pointer"] * r["n"] for r in pts)
        keep = keep_n / sum(r["n"] for r in pts) if pts else float("nan")
        md.append(f"| {name} | {mean:.1f} ({1000 / mean:.1f}) | {p95:.1f} ({1000 / p95:.1f}) | "
                  f"{click} | {hold} | {fist['grab']:.0%} | {keep:.0%} | "
                  f"{sum(r['fixed'] for r in per.values())} |" if fist else f"| {name} | … |")
    md += ["", "## 영상별", "",
           "| 모델 | 영상 | 장면 | 평균 ms | p95 ms | FPS(평균) | 손 잡힘 | 주먹 인식(grab) "
           "| 가리키기 유지 | 바로잡음 | 이벤트 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, per in rows.items():
        for vid, r in per.items():
            m = float(np.mean(r["ms"]))
            ev = ", ".join(f"{k} {c}" for k, c in sorted(r["events"].items())) or "없음"
            md.append(f"| {name} | {vid} | {r['n']} | {m:.1f} | "
                      f"{np.percentile(r['ms'], 95):.1f} | {1000 / m:.1f} | {r['hand']:.0%} | "
                      f"{r['grab']:.0%} | {r['pointer']:.0%} | {r['fixed']} | {ev} |")
    md += ["", "- FPS = 1000 / detect_all 시간 (탐지 + 3D 검증 + 커서용 관절점). 카메라 읽기·화면 전송 제외",
           "- 영상의 모든 장면(30 fps)을 넣음. 실제 키오스크가 더 느리면 장면을 건너뛰므로 다수결 결과가 다를 수 있음"]
    out = ROOT / "logs" / f"decide_demo_model_{stamp}_{dev}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
