"""웹 버전(GitHub Pages, 서버 없이 브라우저에서 YOLO 실행)용 파일 만들기.

    python -m kiosk.export_web                 # configs/app.yaml 의 모델로 web/models/*.onnx + web/config.json
    python -m kiosk.export_web --imgsz 416     # 브라우저 입력 크기 (작을수록 빠름, 손이 작으면 놓침)
    python -m kiosk.export_web --config-only   # 모델은 그대로, 설정(web/config.json)만 다시 쓰기

하는 일
    1) 손동작 모델(.pt) → ONNX (end2end: 모델 안에서 NMS 까지 끝냄 → 출력 [1, 300, 6] = x1 y1 x2 y2 점수 클래스)
    2) 손 관절점 포즈 모델(.pt) → ONNX (출력 [1, 300, 6 + 21×3])
    3) configs/app.yaml 의 gesture·detector·pose 설정 + 클래스 이름 → web/config.json
       (web/gestures.js 가 같은 규칙으로 해석. tests/test_web_parity.py 가 Python 과 같은지 검사)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from .config import ROOT, gesture_config, load_config

WEB_DIR = ROOT / "web"
GESTURE_ONNX = "models/gesture.onnx"
POSE_ONNX = "models/hand_pose.onnx"


def web_config(cfg: Dict[str, Any], names: Optional[list] = None, imgsz: int = 416,
               pose_on: bool = True) -> Dict[str, Any]:
    """브라우저가 쓰는 설정. 경로는 web/ 기준 상대경로."""
    det = cfg["detector"]
    pose = cfg.get("pose") or {}
    return {
        "gesture": dataclasses.asdict(gesture_config(cfg)),
        "detector": {
            "model": GESTURE_ONNX, "imgsz": imgsz, "conf": det.get("conf", 0.4),
            "names": names or [], "label_map": det.get("label_map") or {},
        },
        "pose": {"enabled": bool(pose_on), "model": POSE_ONNX, "imgsz": imgsz,
                 "conf": pose.get("conf", 0.4), "crop": bool(pose.get("crop", True)),
                 "crop_scale": pose.get("crop_scale", 1.8),
                 "find_hand_when_none": bool(pose.get("find_hand_when_none", True))},
    }


def export_onnx(pt_path: Path, dst: Path, imgsz: int) -> list:
    """Ultralytics .pt → end2end ONNX. 반환: 클래스 이름 목록 (번호 순)."""
    from ultralytics import YOLO  # 지연 import (무거움)

    model = YOLO(str(pt_path))
    out = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, end2end=True,
                       dynamic=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), dst)
    names = model.names
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="웹 버전용 ONNX 모델·설정 만들기")
    ap.add_argument("--gesture", type=Path, default=None, help="손동작 모델 .pt (기본: app.yaml)")
    ap.add_argument("--pose", type=Path, default=None, help="손 관절점 모델 .pt (기본: app.yaml)")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--config-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config()
    out_cfg = WEB_DIR / "config.json"
    old = json.loads(out_cfg.read_text(encoding="utf-8")) if out_cfg.exists() else {}
    names = old.get("detector", {}).get("names", [])
    pose_on = old.get("pose", {}).get("enabled", True)
    if not args.config_only:
        from .detector import resolve_model_path

        gesture_pt = args.gesture or Path(resolve_model_path(cfg["detector"]))
        names = export_onnx(gesture_pt, WEB_DIR / GESTURE_ONNX, args.imgsz)
        print(f"✅ 손동작 모델 {gesture_pt.name} → web/{GESTURE_ONNX} (클래스 {names})")
        pose_pt = args.pose or Path((cfg.get("pose") or {}).get("model_path", ""))
        pose_on = pose_pt.exists()
        if pose_on:
            export_onnx(pose_pt, WEB_DIR / POSE_ONNX, args.imgsz)
            print(f"✅ 손 관절점 모델 {pose_pt.name} → web/{POSE_ONNX}")
        else:
            print(f"⚠️ 손 관절점 모델이 없어 웹 버전은 손 박스로만 커서를 움직입니다: {pose_pt}")
    data = web_config(cfg, names, args.imgsz, pose_on)
    out_cfg.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"✅ 설정 → {out_cfg.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
