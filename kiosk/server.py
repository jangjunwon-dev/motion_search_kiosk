"""FastAPI 웹서버 — 키오스크 화면(web/) 제공 + WebSocket 으로 제스처 이벤트 전달.

엔드포인트
    GET  /                 키오스크 화면 (web/index.html)
    GET  /api/content      안내 콘텐츠 JSON (web/content/kiosk_content.json)
    GET  /api/status       엔진 상태 (FPS, 지연시간, 탐지기 종류)
    GET  /video            카메라 미리보기 (MJPEG, 박스 표시)
    WS   /ws               이벤트 스트림 (cursor / click / swipe / confirm / back / home ...)
    WS   /ws/cam           폰 카메라 모드 — 폰이 JPEG 를 보내면 그 폰에게만 이벤트를 돌려줌
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT
from .engine import KioskEngine, overlay

WEB_DIR = ROOT / "web"


class NoCacheMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_header(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [(b"cache-control", b"no-cache")]
            await send(message)

        await self.app(scope, receive, send_with_header)


def create_app(cfg: dict, engine: Optional[KioskEngine] = None) -> FastAPI:
    engine = engine or KioskEngine(cfg)
    clients: Set[WebSocket] = set()
    state: dict = {"loop": None}

    async def broadcast(event: dict) -> None:
        dead = []
        # default=float: numpy 숫자가 섞여 와도 이벤트가 사라지지 않게 하는 안전장치
        msg = json.dumps(event, ensure_ascii=False, default=float)
        for ws in list(clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    def on_event(event: dict) -> None:
        # 엔진 스레드 → asyncio 루프로 안전하게 넘김
        loop = state["loop"]
        if loop is not None:
            loop.call_soon_threadsafe(lambda: asyncio.ensure_future(broadcast(event)))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["loop"] = asyncio.get_running_loop()
        engine.on_event = on_event
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="모션인식 탐색 키오스크", lifespan=lifespan)
    app.state.engine = engine

    # 브라우저가 옛날 app.js·style.css 를 저장해 두고 쓰면 코드를 고쳐도 화면이 안 바뀜
    # → 응답마다 "저장해 두지 말고 매번 확인" 표시 (Ctrl+F5 안 눌러도 됨)
    # 미리보기 영상(/video)처럼 끝없는 응답도 그대로 흘려보내도록 순수 ASGI 방식으로 헤더만 추가
    app.add_middleware(NoCacheMiddleware)

    @app.get("/api/status")
    def api_status():
        return engine.status()

    @app.get("/api/content")
    def api_content():
        with open(WEB_DIR / "content" / "kiosk_content.json", encoding="utf-8") as f:
            return JSONResponse(json.load(f))

    @app.get("/api/menu-images")
    def api_menu_images():
        """web/content/images/ 의 메뉴 사진 파일 이름 목록 (파일 이름 = 메뉴 id). 폴더가 없으면 빈 목록.

        사진은 저장소에 올리지 않는 로컬 폴더(.gitignore) — 수업 발표용으로 각자 넣어 씀.
        """
        folder = WEB_DIR / "content" / "images"
        if not folder.is_dir():
            return []
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        return sorted(p.name for p in folder.iterdir() if p.suffix.lower() in exts)

    @app.get("/api/qr")
    def api_qr(text: str = ""):
        """QR 결제(데모) 화면용 QR 그림 (SVG). 담는 것은 주문 정보 글자뿐 — 실제 결제 링크 아님."""
        import segno  # 지연 import (순수 파이썬 QR 생성, 의존성 없음)

        import io

        qr = segno.make(text[:300] or "수업용 데모", error="m")
        buf = io.BytesIO()
        # <img> 로 보여 주려면 독립된 SVG 파일이어야 함 (xmlns 포함). svg_inline 은 HTML 안에 넣는 용이라 안 됨
        qr.save(buf, kind="svg", scale=8, border=2, dark="#111111", light="#ffffff", xmldecl=False)
        return Response(buf.getvalue(), media_type="image/svg+xml")

    @app.get("/video")
    async def video():
        async def gen():
            while True:
                jpg = engine.latest_jpeg()
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                await asyncio.sleep(1 / 15)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        await ws.send_text(json.dumps(engine.status(), ensure_ascii=False))
        try:
            while True:
                await ws.receive_text()  # 화면 → 서버 메시지는 현재 사용 안 함 (연결 유지용)
        except WebSocketDisconnect:
            clients.discard(ws)

    max_remote = int(cfg["server"].get("max_remote", 4))
    max_bytes = 2_000_000  # 사진 1장 상한 (비정상적으로 큰 데이터 차단)

    @app.websocket("/ws/cam")
    async def ws_cam(ws: WebSocket):
        """폰 카메라 모드.

        폰 → 서버: 카메라 사진(JPEG, 바이너리) 1장
        서버 → 폰: 그 사진으로 만든 이벤트들(cursor, click ...) + 마지막에 status 1개
        폰은 status 를 받은 뒤에 다음 사진을 보냄 → 서버가 느려도 사진이 밀려 쌓이지 않음
        """
        await ws.accept()
        if engine.remote_clients >= max_remote:
            await ws.send_text(json.dumps({"type": "status", "camera": False, "remote": True,
                                           "error": "접속자가 많아요. 잠시 후 다시 시도하세요."},
                                          ensure_ascii=False))
            await ws.close()
            return
        engine.remote_clients += 1
        interp = engine.new_interpreter()  # 폰마다 따로
        fps, prev = 0.0, None
        try:
            while True:
                data = await ws.receive_bytes()
                if len(data) > max_bytes:
                    continue
                t = time.monotonic()
                if prev is not None and t > prev:
                    fps = 1 / (t - prev) if fps == 0 else 0.8 * fps + 0.2 / (t - prev)
                prev = t
                # 모델 추론은 오래 걸리므로 별도 스레드에서 (서버가 멈추지 않게)
                dets, poses, ms = await asyncio.to_thread(engine.detect_remote, data)
                for e in interp.update(dets, t, poses):
                    await ws.send_text(json.dumps(e.to_dict(), ensure_ascii=False, default=float))
                await ws.send_text(json.dumps({
                    "type": "status", "backend": engine.detector.name, "camera": True,
                    "remote": True, "fps": round(fps, 1), "latency_ms": round(ms, 1),
                    "hands": len(dets), "gesture": interp.stable_gesture,
                    "pose": engine.pose is not None, "cursor_source": interp.cursor_source,
                    **overlay(dets, poses, interp.active_box),  # 폰 카메라 창에 그릴 손 박스·관절점
                }, ensure_ascii=False, default=float))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            engine.remote_clients -= 1

    # 정적 파일은 맨 마지막에 마운트 (위 경로들이 먼저 매칭되도록)
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
