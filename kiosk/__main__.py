"""실행: python -m kiosk [--config configs/app.yaml] [--mock] [--port 8000]

--mock     : 카메라·모델 없이 실행 (화면은 키보드·마우스로 조작) — 화면 개발용
--share    : 다른 사람 휴대폰에서 열 수 있는 https 링크 만들기 (cloudflared 필요)
             configs/app.yaml 의 server.share: true 면 기본으로 만듦, 끄려면 --no-share
--no-camera: 노트북 웹캠은 끄고 폰 카메라 접속만 받기 (노트북 부담 줄이기)
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
import webbrowser

import uvicorn

from .config import load_config
from .server import create_app


def port_free(host: str, port: int) -> bool:
    """그 포트로 서버를 열 수 있는지 (다른 프로그램이 쓰고 있지 않은지)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_port(host: str, port: int, tries: int = 10) -> int:
    """포트가 사용 중이면 다음 번호(+1, +2 ...)로 자동 변경."""
    for p in range(port, port + tries):
        if port_free(host, p):
            if p != port:
                print(f"[키오스크] ⚠️ {port}번 포트를 다른 프로그램이 쓰고 있어 {p}번으로 실행합니다.")
            return p
    raise SystemExit(f"❌ {port}~{port + tries - 1}번 포트가 모두 사용 중입니다. --port 로 지정하세요.")


# api.trycloudflare.com 은 cloudflared 가 링크를 받으러 가는 주소(오류 로그에 나옴) → 제외
TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str | None:
    """PATH 에서 찾고, 없으면 Windows 기본 설치 폴더도 확인 (설치 직후 PATH 가 반영 안 된 창 대비)."""
    exe = shutil.which("cloudflared")
    if exe:
        return exe
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            cand = Path(base) / "cloudflared" / "cloudflared.exe"
            if cand.exists():
                return str(cand)
    return None


def start_tunnel(port: int, required: bool = True) -> subprocess.Popen | None:
    """cloudflared 무료 터널로 https 공개 링크를 만듦 (계정·설정 불필요).

    노트북의 http://127.0.0.1:port 를 https://xxxx.trycloudflare.com 으로 연결해 줌.
    https 여야 폰 브라우저가 카메라를 켜 줌. 링크는 실행할 때마다 바뀜.
    """
    exe = find_cloudflared()
    if not exe and not required:
        # 설정으로 켠 경우엔 키오스크는 그대로 실행하고 안내만
        print("[키오스크] ⚠️ cloudflared 가 없어 휴대폰 링크 없이 실행합니다.\n"
              "           설치: winget install --id Cloudflare.cloudflared (설치 후 새 창)")
        return None
    if not exe:
        raise SystemExit(
            "❌ cloudflared 가 없습니다. PowerShell 에서 설치 후 새 창을 여세요:\n"
            "   winget install --id Cloudflare.cloudflared")
    # Windows: cloudflared 를 콘솔 창과 분리해서 실행.
    # 같은 콘솔을 쓰면 종료 신호가 키오스크 서버에도 전달돼 서버가 바로 꺼짐 (종료 코드 0)
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(
        [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", creationflags=flags)

    shown = threading.Event()

    def watch() -> None:
        for line in proc.stdout:  # cloudflared 는 만든 주소를 로그로 알려 줌
            m = TUNNEL_URL.search(line)
            if m and not shown.is_set():
                shown.set()
                print("\n" + "=" * 60)
                print(f"📱 휴대폰 링크: {m.group(0)}")
                print("   이 주소를 카톡 등으로 보내면 폰 카메라로 조작할 수 있어요.")
                print("   (이 창을 끄면 링크도 꺼집니다)")
                print("=" * 60 + "\n")

    def warn_if_slow() -> None:
        if not shown.wait(30):
            print("[키오스크] ⚠️ 30초가 지나도 휴대폰 링크가 안 만들어졌어요. 인터넷 연결을 확인하고"
                  " 다시 실행하세요. (학교·회사 와이파이는 막혀 있을 수 있어요 → 휴대폰 핫스팟으로 시도)")

    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=warn_if_slow, daemon=True).start()
    print("[키오스크] 휴대폰 링크 만드는 중… (5~10초)")
    return proc


def main() -> None:
    ap = argparse.ArgumentParser(description="모션인식 탐색 키오스크 실행")
    ap.add_argument("--config", default=None, help="설정 파일 (기본 configs/app.yaml)")
    ap.add_argument("--mock", action="store_true", help="카메라·모델 없이 실행")
    ap.add_argument("--backend", choices=["mock", "yolo", "rfdetr"], help="탐지기 강제 지정")
    ap.add_argument("--model", help="모델 가중치 경로 (configs 값 대신)")
    ap.add_argument("--camera", type=int, help="카메라 번호 (기본 0)")
    ap.add_argument("--video", help="웹캠 대신 녹화 영상 파일로 실행 (테스트·시연 백업)")
    ap.add_argument("--no-loop", action="store_true", help="--video 를 한 번만 재생")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true", help="브라우저 자동 실행 안 함")
    ap.add_argument("--share", action="store_true", help="휴대폰용 https 링크 만들기")
    ap.add_argument("--no-share", action="store_true", help="휴대폰 링크 만들지 않기")
    ap.add_argument("--no-camera", action="store_true", help="노트북 웹캠 끄기 (폰 접속만)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mock:
        cfg["detector"]["backend"] = "mock"
        cfg["camera"]["enabled"] = False
    if args.backend:
        cfg["detector"]["backend"] = args.backend
    if args.model:
        cfg["detector"]["model_path"] = args.model
        cfg["detector"]["fallback_model_path"] = None   # 직접 지정한 파일은 대체하지 않음
    if args.camera is not None:
        cfg["camera"]["index"] = args.camera
    if args.video:
        cfg["camera"]["video"] = args.video
        cfg["camera"]["enabled"] = True
        cfg["camera"]["loop"] = not args.no_loop
    if args.no_camera:
        cfg["camera"]["enabled"] = False

    host = cfg["server"].get("host", "127.0.0.1")
    port = pick_port(host, args.port or cfg["server"].get("port", 8000))
    url = f"http://{host}:{port}"
    print(f"[키오스크] {url} 에서 실행합니다. (탐지기: {cfg['detector']['backend']})")
    if not args.no_browser:
        webbrowser.open(url)
    # 휴대폰 링크: --share 면 반드시, 아니면 설정(server.share)대로, --no-share 면 끔
    share = args.share or (bool(cfg["server"].get("share", False)) and not args.no_share)
    tunnel = start_tunnel(port, required=args.share) if share else None
    # timeout_graceful_shutdown: 카메라 미리보기(/video)처럼 계속 열려 있는 연결이 있어도
    # Ctrl+C 후 최대 2초만 기다리고 종료 (Windows 에서 Ctrl+C 가 안 먹던 문제)
    try:
        uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning",
                    timeout_graceful_shutdown=2)
    finally:
        if tunnel:
            tunnel.terminate()
        print("[키오스크] 서버를 종료했습니다.")


if __name__ == "__main__":
    main()
