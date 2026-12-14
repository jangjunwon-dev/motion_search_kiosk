"""웹(브라우저) 버전 손동작 해석(web/gestures.js)이 Python(kiosk/gestures.py)과 같은 결과를 내는지.

GitHub Pages 에서는 서버 없이 브라우저가 직접 해석하므로 규칙이 두 곳에 있다.
여러 상황(가리키기·주먹 클릭·손바닥 넘기기·유지형 명령·손 2개·관절점·손 놓침)을 무작위로 섞은
같은 장면들을 양쪽에 넣고 이벤트를 비교한다. node 가 없으면 건너뜀.
"""

import dataclasses
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from kiosk.config import gesture_config, load_config
from kiosk.engine import overlay
from kiosk.gestures import Detection, GestureInterpreter, HandPose

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")


def _box(cx, cy, w, h):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def make_frames(seed: int, n: int = 700):
    """무작위 상황 장면들: [{t, dets:[{label, conf, box}], poses:[{box, kpts}]}]"""
    rng = random.Random(seed)
    frames, t = [], 0.0
    x, y, h = 0.5, 0.5, 0.3
    mode, left = "one", 0
    labels = ["one", "fist", "palm", "like", "dislike", "peace"]
    for _ in range(n):
        t += rng.uniform(0.02, 0.09)
        if left <= 0:
            mode = rng.choice(["one", "one", "click", "swipe", "like", "dislike", "peace",
                               "mixed", "gone", "ambig", "curl", "curl", "sidefist"])
            left = rng.randint(12, 40)
            h = rng.uniform(0.2, 0.4)
        left -= 1
        dets, poses = [], []
        if mode == "gone":
            frames.append({"t": round(t, 4), "dets": [], "poses": []})
            continue
        x = min(0.9, max(0.1, x + rng.uniform(-0.03, 0.03)))
        y = min(0.9, max(0.1, y + rng.uniform(-0.03, 0.03)))
        conf_lo = 0.35
        if mode == "click":   # 검지 → 주먹 (박스가 작아짐)
            label = "one" if left > 7 else "fist"
            hh = h if label == "one" else h * 0.7
            conf_lo = 0.7
        elif mode == "swipe":
            label, hh = "palm", h
            x = min(0.95, max(0.05, x + 0.06))
        elif mode == "mixed":
            label, hh = rng.choice(labels), h * rng.uniform(0.7, 1.1)
        elif mode == "ambig":
            label, hh = "dislike", h
            dets.append({"label": "one", "conf": round(rng.uniform(0.5, 0.8), 3),
                         "box": _box(x, y, h * 0.7, h)})
        else:
            label, hh = mode, h
        dets.append({"label": label, "conf": round(rng.uniform(conf_lo, 0.95), 3),
                     "box": _box(x, y, hh * 0.7, hh)})
        if rng.random() < 0.3:   # 뒤에 다른 사람 손
            dets.append({"label": rng.choice(labels), "conf": round(rng.uniform(0.4, 0.9), 3),
                         "box": _box(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), 0.15, 0.2)})
        if mode == "curl":       # 검지를 천천히 접으며 클릭 (관절점: 손목·둘째 마디·끝)
            label = "one" if left > 8 else "fist"
            dets[-1]["label"] = label
            if label == "fist":   # 주먹은 박스가 작아짐 (클릭 조건)
                dets[-1]["box"] = _box(x, y, hh * 0.5, hh * 0.7)
            k = (40 - left) / 40
            tip = [x + rng.uniform(-0.01, 0.01), y - hh * 0.45 + hh * 0.9 * k]
            if rng.random() < 0.1:   # 관절점 순간 튐
                tip = [tip[0] + rng.uniform(-0.2, 0.2), tip[1] + rng.uniform(-0.2, 0.2)]
            kpts = [[x, y + hh * 0.45, 0.9]] * 21
            kpts[6] = [x, y, 0.9]
            kpts[8] = [tip[0], tip[1], 0.9]
            poses.append({"box": _box(x, y, hh * 0.75, hh * 1.05), "kpts": kpts})
        elif mode == "sidefist":  # 옆으로 든 검지를 모델이 주먹으로 봄 (관절점은 검지만 펴짐/가끔 접힘)
            dets[-1]["label"] = rng.choice(["fist", "fist", "one", "like"])
            kc = 0.9 if rng.random() < 0.85 else 0.3
            wx, wy = x, y + hh * 0.45
            itip = y - hh * 0.4 if rng.random() < 0.8 else y + hh * 0.1
            kpts = [[wx, wy, kc]] * 21
            kpts[6] = [x, y, kc]
            kpts[8] = [x + rng.uniform(-0.01, 0.01), itip, kc]
            for pip, tip, dx in ((10, 12, 0.02), (14, 16, 0.04), (18, 20, 0.06)):
                kpts[pip] = [x + dx, y + hh * 0.05, kc]
                kpts[tip] = [x + dx, y + hh * 0.25, kc]
            poses.append({"box": _box(x, y, hh * 0.75, hh * 1.05), "kpts": kpts})
        elif rng.random() < 0.6:   # 관절점
            kc = rng.uniform(0.3, 0.9)
            kpts = [[x + rng.uniform(-0.05, 0.05), y + rng.uniform(-0.1, 0.1), kc] for _ in range(21)]
            poses.append({"box": _box(x, y, hh * 0.75, hh * 1.05), "kpts": kpts})
        frames.append({"t": round(t, 4), "dets": dets, "poses": poses})
    return frames


def run_python(cfg, frames):
    gi = GestureInterpreter(cfg)
    out = []
    for f in frames:
        dets = [Detection(d["label"], d["conf"], tuple(d["box"])) for d in f["dets"]]
        poses = [HandPose(tuple(p["box"]), tuple(tuple(k) for k in p["kpts"])) for p in f["poses"]]
        events = [e.to_dict() for e in gi.update(dets, f["t"], poses)]
        out.append({"events": events, "stable": gi.stable_gesture, "source": gi.cursor_source,
                    "overlay": overlay(dets, poses, gi.active_box)})
    return out


def _same(a, b, path="") -> None:
    if isinstance(a, float) or isinstance(b, float):
        assert isinstance(a, (int, float)) and isinstance(b, (int, float)), path
        assert abs(a - b) <= 2e-4, f"{path}: {a} != {b}"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: {a} != {b}"
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{path}: {a} != {b}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.skipif(NODE is None, reason="node 가 없어 웹 버전 비교를 건너뜀")
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_web_gestures_match_python(seed, tmp_path):
    cfg = gesture_config(load_config())
    frames = make_frames(seed)
    data = tmp_path / "frames.json"
    data.write_text(json.dumps({"config": dataclasses.asdict(cfg), "frames": frames}),
                    encoding="utf-8")
    res = subprocess.run([NODE, str(ROOT / "tests" / "js" / "run_gestures.js"), str(data)],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    js = json.loads(res.stdout)
    py = run_python(cfg, frames)
    kinds = {e["type"] for f in py for e in f["events"]}
    assert {"cursor", "click"} <= kinds, f"장면이 너무 단순함: {kinds}"
    for i, (a, b) in enumerate(zip(py, js)):
        _same(a, b, f"frame{i}")


def test_web_config_matches_app_yaml():
    """web/config.json(웹 버전 설정)이 configs/app.yaml 과 같은지 — 다르면 python -m kiosk.export_web"""
    from kiosk.export_web import web_config

    saved = json.loads((ROOT / "web" / "config.json").read_text(encoding="utf-8"))
    _same(saved["gesture"], web_config(load_config())["gesture"])


@pytest.mark.skipif(NODE is None, reason="node 가 없어 웹 버전 비교를 건너뜀")
def test_pose_crop_region_matches_js():
    """관절점용 손 주변 자르기 계산이 서버(Python)와 브라우저(JS)에서 같은지."""
    from kiosk.detector import pose_crop_region

    rng = random.Random(7)
    cases = []
    for _ in range(300):
        x1, y1 = rng.uniform(-0.05, 0.95), rng.uniform(-0.05, 0.95)
        box = [x1, y1, x1 + rng.uniform(0.01, 0.6), y1 + rng.uniform(0.01, 0.6)]
        w, h = rng.choice([(640, 480), (1280, 720), (480, 640), (1920, 1080)])
        cases.append([box, w, h, rng.choice([1.0, 1.5, 1.8, 2.5])])
    script = ("const k=require('./web/local_ai.js');const c=JSON.parse(require('fs')"
              ".readFileSync(0,'utf8'));console.log(JSON.stringify(c.map(a=>k.poseCropRegion(...a))));")
    out = subprocess.run(["node", "-e", script], input=json.dumps(cases), capture_output=True,
                         text=True, cwd=ROOT, check=True).stdout
    js = json.loads(out)
    py = [list(pose_crop_region(tuple(b), w, h, s)) for b, w, h, s in cases]
    assert js == py
