"""손동작 테스트 영상 녹화 — 손동작마다 10초씩 웹캠 영상을 찍어 모델 비교(compare_models.py)에 사용.

    python scripts/record_gesture_clips.py                       # 가리키기 → 주먹 → 옆으로 든 검지
    python scripts/record_gesture_clips.py --seconds 10 --camera 1
    python scripts/record_gesture_clips.py --gestures fist        # 하나만 다시 찍기

창이 뜨면 손동작 안내를 보고 [스페이스] → 3초 카운트다운 → 10초 녹화. [q] = 그만두기.
영상은 좌우 반전 없이 원본 그대로 저장합니다 (키오스크도 원본 프레임을 탐지기에 넣음).
결과: videos/gesture_test/<시각>/ 에 손동작별 .mp4 + manifest.json (정답 클래스 기록)
    → python scripts/compare_models.py videos/gesture_test/<시각>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kiosk.config import load_config  # noqa: E402

# 손동작 이름 → (화면 안내, 정답 클래스)
GESTURES = {
    "point": ("가리키기: 검지를 세워 화면을 가리키며 천천히 움직이기", "one"),
    "fist": ("주먹: 주먹을 쥐고 위치·각도를 조금씩 바꾸기", "fist"),
    "side_index": ("옆으로 든 검지: 검지를 옆으로 눕혀 들고 조금씩 움직이기", "one"),
}

_FONT_PATHS = ["C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
               "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]


def _load_font(size: int):
    """한글 글꼴 (Pillow). 없으면 None → OpenCV 영문 글꼴 사용."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for p in _FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return None


FONT = _load_font(28)


def put_text(img: np.ndarray, text: str, org: tuple[int, int], color=(255, 255, 255)) -> np.ndarray:
    """한글이 깨지지 않게 Pillow 로 글자를 그림 (글꼴이 없으면 cv2 로 대체)."""
    if FONT is None:
        cv2.putText(img, text.encode("ascii", "ignore").decode(), org,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return img
    from PIL import Image, ImageDraw

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(org, text, font=FONT, fill=color[::-1], stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def show(win: str, frame: np.ndarray, lines: list[str], color=(255, 255, 255)) -> int:
    """미리보기는 거울처럼 좌우 반전해서 보여줌 (저장되는 영상은 원본)."""
    vis = cv2.flip(frame, 1)
    for i, line in enumerate(lines):
        vis = put_text(vis, line, (20, 20 + 40 * i), color)
    cv2.imshow(win, vis)
    return cv2.waitKey(1) & 0xFF


def record_one(cap: cv2.VideoCapture, win: str, name: str, guide: str, seconds: float,
               out_path: Path) -> dict | None:
    """스페이스 대기 → 카운트다운 3초 → seconds 초 녹화. 취소(q)면 None."""
    while True:
        frame = read_frame(cap)
        key = show(win, frame, [f"[{name}] {guide}", "[스페이스] 녹화 시작   [q] 그만두기"])
        if key == ord("q"):
            return None
        if key == ord(" "):
            break

    t0 = time.time()
    while (left := 3 - (time.time() - t0)) > 0:
        frame = read_frame(cap)
        if show(win, frame, [f"[{name}] {guide}", f"{left:.0f}초 뒤 녹화 시작"],
                (0, 255, 255)) == ord("q"):
            return None

    h, w = frame.shape[:2]
    # 일부 웹캠(DirectShow)은 fps 를 -1 로 알려줌 → 30 으로 시작, 녹화 후 실제 fps 로 다시 저장
    fps_guess = cap.get(cv2.CAP_PROP_FPS)
    fps_guess = fps_guess if 0 < fps_guess < 240 else 30.0
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_guess, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"영상 파일을 만들 수 없습니다: {out_path}")
    stamps: list[float] = []
    t0 = time.time()
    while (el := time.time() - t0) < seconds:
        try:
            frame = read_frame(cap)
        except RuntimeError:
            writer.release()
            out_path.unlink(missing_ok=True)
            raise RuntimeError(f"녹화 중 카메라가 끊겼습니다 ({len(stamps)}장 찍고 {el:.1f}초에). "
                               "빈 영상은 지웠습니다.") from None
        writer.write(frame)
        stamps.append(time.time() - t0)
        if show(win, frame, [f"[{name}] {guide}", f"● 녹화 중 {seconds - el:4.1f}초"],
                (0, 0, 255)) == ord("q"):
            writer.release()
            return None
    writer.release()

    real_fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else fps_guess
    if abs(real_fps - fps_guess) > 1.0:
        # 웹캠 실제 속도가 표기와 다르면 영상 시간이 어긋나므로 실제 fps 로 다시 저장
        _rewrite_fps(out_path, real_fps)
    print(f"  저장: {out_path.name}  ({len(stamps)}장, 실제 {real_fps:.1f} fps)")
    return {"file": out_path.name, "gesture": name, "expected": GESTURES[name][1],
            "frames": len(stamps), "fps": round(real_fps, 2), "size": [w, h]}


def read_frame(cap: cv2.VideoCapture, retries: int = 30) -> np.ndarray:
    """웹캠이 잠깐 빈 프레임을 주는 경우가 있어 몇 번 다시 시도 (약 1초). 계속 안 되면 오류."""
    for _ in range(retries):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.03)
    raise RuntimeError("카메라 프레임을 읽지 못했습니다. 다른 프로그램(키오스크·Zoom·카메라 앱)이 "
                       "카메라를 쓰고 있지 않은지, 렌즈 가리개·연결을 확인하세요.")


def _rewrite_fps(path: Path, fps: float) -> None:
    tmp = path.with_suffix(".tmp.mp4")
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        wr.write(f)
    cap.release()
    wr.release()
    tmp.replace(path)


def main() -> None:
    cfg = load_config()["camera"]
    ap = argparse.ArgumentParser(description="손동작 테스트 영상 녹화 (모델 비교용)")
    ap.add_argument("--gestures", nargs="+", default=list(GESTURES), choices=list(GESTURES))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--camera", type=int, default=cfg.get("index", 0))
    ap.add_argument("--width", type=int, default=cfg.get("width", 1280))
    ap.add_argument("--height", type=int, default=cfg.get("height", 720))
    ap.add_argument("--out", type=Path, default=ROOT / "videos" / "gesture_test")
    args = ap.parse_args()

    out_dir = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"카메라 {args.camera} 번을 열 수 없습니다. --camera 1 로 바꿔 보세요.")

    win = "gesture recorder"
    clips = []
    try:
        for name in args.gestures:
            clip = record_one(cap, win, name, GESTURES[name][0], args.seconds,
                              out_dir / f"{name}.mp4")
            if clip is None:
                print("중단했습니다.")
                break
            clips.append(clip)
            # 영상 하나 찍을 때마다 기록 → 중간에 멈춰도 찍은 영상은 비교 가능
            (out_dir / "manifest.json").write_text(
                json.dumps({"created": datetime.now().isoformat(timespec="seconds"),
                            "clips": clips}, ensure_ascii=False, indent=2), encoding="utf-8")
    except RuntimeError as e:
        print(f"\n[오류] {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not clips:
        if not any(out_dir.iterdir()):
            out_dir.rmdir()
        print("저장된 영상이 없습니다.")
        return
    done = "완료" if len(clips) == len(args.gestures) else f"일부만 저장 ({len(clips)}개)"
    print(f"\n{done}: {out_dir}\n다음: python scripts/compare_models.py \"{out_dir}\"")


if __name__ == "__main__":
    main()
