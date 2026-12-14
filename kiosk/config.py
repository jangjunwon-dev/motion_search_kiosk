"""설정 파일(configs/app.yaml) 읽기."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from .gestures import GestureConfig

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "app.yaml"


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("camera", {})
    cfg.setdefault("detector", {"backend": "mock"})
    cfg.setdefault("gesture", {})
    cfg.setdefault("server", {})
    cfg.setdefault("pose", {"enabled": False})
    cfg.setdefault("verify3d", {"enabled": False})
    # 상대 경로는 저장소 루트 기준으로
    for section in ("detector", "pose", "verify3d"):
        for key in ("model_path", "fallback_model_path"):
            mp = (cfg[section] or {}).get(key)
            if isinstance(mp, list):   # 대체 모델은 여러 개(순서대로)일 수 있음
                cfg[section][key] = [str(p if Path(p).is_absolute() else ROOT / p) for p in mp]
            elif mp and not Path(mp).is_absolute():
                cfg[section][key] = str(ROOT / mp)
    return cfg


def gesture_config(cfg: Dict[str, Any]) -> GestureConfig:
    g = dict(cfg.get("gesture") or {})
    for key in ("active_region", "cursor_range", "pose_cursor_range", "pointer_labels", "grab_labels", "swipe_labels"):
        if key in g:
            g[key] = tuple(g[key])
    return GestureConfig(**g)
