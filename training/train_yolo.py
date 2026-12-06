"""YOLO 손동작 탐지 모델 학습 (Ultralytics).

GPU가 없으면 Colab 사용 권장 → training/colab_train.ipynb

사용 예
    python training/train_yolo.py --data data/processed/hagrid_v1/yolo/data.yaml \
        --model yolo26n.pt --epochs 50 --imgsz 640 --name gesture_yolo26n

학습이 끝나면 runs/detect/<name>/weights/best.pt 를 models/<name>.pt 로 복사합니다.

중간에 끊겼을 때 (Colab 사용량 제한 등) — 마지막 epoch 부터 이어서
    python training/train_yolo.py --resume <project>/<name>/weights/last.pt
    (epoch 수·학습률 일정·데이터 설정이 last.pt 안에 저장돼 있어 그대로 이어짐)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 어디서 실행해도 저장소 models/ 에 저장


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="data.yaml (--resume 이면 필요 없음)")
    ap.add_argument("--model", default="yolo26n.pt",
                    help="사전학습 가중치: yolo26n.pt / yolo26s.pt / yolo11n.pt 등")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 / cpu")
    ap.add_argument("--name", default="gesture_yolo26n")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--close-mosaic", type=int, default=-1,
                    help="마지막 몇 epoch 동안 mosaic 증강을 끌지 (-1 = 자동: epoch 의 1/5, 최대 10)")
    ap.add_argument("--resume", default=None, help="끊긴 학습의 last.pt → 그 epoch 부터 이어서")
    args = ap.parse_args()
    if not args.resume and not args.data:
        ap.error("--data 또는 --resume 중 하나가 필요합니다")

    from ultralytics import YOLO

    if args.resume:
        # 이어 하려면 last.pt 안에 epoch·optimizer 상태가 있어야 함. 없으면 Ultralytics 가 경고만 하고
        # 기본 설정(coco8, 100 epoch)으로 '새 학습'을 시작해 버림 → 실제로 겪은 사고라 여기서 막음
        if not _resumable(args.resume):
            raise SystemExit(
                f"❌ {args.resume} 는 이어서 학습할 수 없는 파일입니다 (epoch/optimizer 정보 없음).\n"
                "   → 이 가중치에서 '추가 학습'을 하려면 --resume 대신\n"
                "     --model <그 파일> --data <data.yaml> --epochs N --name <새 이름> 으로 실행하세요.")
        model = YOLO(args.resume)
        model.train(resume=True)
        _copy_best(model, args.name)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, project=args.project, name=args.name, exist_ok=True,
        patience=15,
        # mosaic(사진 4장을 작게 이어 붙이는 증강)는 '작게 찍힌 손'을 배우는 데 중요하다.
        # Ultralytics 기본값 close_mosaic=10 은 epoch 가 10 이하면 처음부터 mosaic 를 꺼 버림
        # (v2 학습에서 실제로 9 epoch 전부 mosaic 없이 학습됨) → epoch 수에 맞춰 줄임
        close_mosaic=close_mosaic_epochs(args.epochs, args.close_mosaic),
        # 좌우 반전 증강 유지: 손 모양 클래스는 좌우 대칭 → 왼손·오른손 모두 학습되는 효과
        fliplr=0.5,
        # 조명이 다양한 실내 환경 대비 색 증강을 약간 강하게
        hsv_v=0.5,
    )
    _copy_best(model, args.name)


def close_mosaic_epochs(epochs: int, requested: int = -1) -> int:
    """mosaic 를 끌 마지막 epoch 수. requested < 0 이면 자동(전체의 1/5, 1~10)."""
    if requested >= 0:
        return min(requested, max(0, epochs - 1))
    return max(1, min(10, epochs // 5)) if epochs > 1 else 0


def _resumable(path: str) -> bool:
    """Ultralytics 체크포인트가 이어서 학습 가능한지 (학습이 끝나면 optimizer 를 지워 버림)."""
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:   # 읽을 수 없으면 Ultralytics 에 맡김
        return True
    return isinstance(ckpt, dict) and ckpt.get("optimizer") is not None \
        and int(ckpt.get("epoch", -1)) >= 0


def _copy_best(model, name: str) -> None:
    """학습이 끝난 best.pt → 저장소 models/<name>.pt"""
    # Ultralytics 버전에 따라 결과 폴더가 runs/detect/runs/detect/... 처럼 겹칠 수 있음
    # → 경로를 짐작하지 않고 trainer 가 실제로 저장한 위치를 사용
    best = Path(getattr(model.trainer, "best", "") or
                Path(model.trainer.save_dir) / "weights" / "best.pt")
    if best.exists():
        (ROOT / "models").mkdir(exist_ok=True)
        dst = ROOT / "models" / f"{name}.pt"
        shutil.copy2(best, dst)
        print(f"✅ 가중치 복사 완료 → {dst}")
        print("   공유 드라이브 models/ 에도 올리고 models/README.md 표를 갱신하세요.")


if __name__ == "__main__":
    main()
