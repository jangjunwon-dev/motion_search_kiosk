"""손가락 관절점(21개) 포즈 모델 학습 — YOLO26n-pose + Ultralytics Hand Keypoints 데이터셋.

왜 필요한가
    손동작 탐지 모델(박스)은 '손이 어디 있고 어떤 모양인지'만 알려 줌 → 커서가 손 전체를 따라가서 동작이 큼.
    포즈 모델은 손목·손가락 마디 21개 점을 찾아 줌 → 검지 끝(8번 점)으로 커서를 움직이면
    손가락만 까딱해도 커서가 움직이고, 화면에 손 관절 효과도 그릴 수 있음.
    (손동작 6종 판정은 그대로 박스 탐지 모델이 담당. 포즈 모델은 커서·화면 효과용 보조)

데이터셋
    Ultralytics Hand Keypoints: 손 이미지 26,768장 (학습 18,776 / 검증 7,992), 클래스 1개(hand),
    손마다 21개 점. 처음 실행하면 약 369MB 를 자동으로 내려받음.
    공식 학습 가중치는 배포되지 않으므로 직접 학습해야 함.

21개 점 번호
    0 손목 / 1~4 엄지 / 5~8 검지 / 9~12 중지 / 13~16 약지 / 17~20 새끼 (각 손가락 끝 = 4, 8, 12, 16, 20)

사용 예 (Colab T4 GPU 권장, 걸린 시간은 직접 재서 docs/experiments.md 에 기록)
    python training/train_hand_pose.py --epochs 30
    # (아래 줄: 데이터 2%·1에폭으로 동작만 확인)
    python training/train_hand_pose.py --epochs 1 --fraction 0.02 --imgsz 320 --device cpu

학습이 끝나면 models/hand_pose_yolo26n.pt 로 복사 → configs/app.yaml 의 pose.model_path 와 같은 이름.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="손 관절점 포즈 모델 학습 (YOLO26n-pose)")
    ap.add_argument("--data", default="hand-keypoints.yaml",
                    help="Ultralytics 내장 데이터셋 설정 (자동 다운로드)")
    ap.add_argument("--model", default="yolo26n-pose.pt",
                    help="사전학습 가중치 (사람 몸 17점으로 학습된 포즈 모델 → 손 21점으로 전이학습)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--fraction", type=float, default=1.0, help="학습 이미지 중 사용할 비율 (빠른 확인용)")
    ap.add_argument("--device", default=None, help="0 / cpu")
    ap.add_argument("--name", default="hand_pose_yolo26n")
    ap.add_argument("--project", default="runs/pose")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        fraction=args.fraction, device=args.device, project=args.project, name=args.name,
        exist_ok=True, patience=10,
        # 좌우 반전: 데이터셋 설정의 flip_idx 로 점 번호도 같이 바뀜 → 왼손·오른손 모두 학습
        fliplr=0.5,
        hsv_v=0.5,  # 실내 조명 차이 대비
    )
    # 저장 위치는 Ultralytics 버전·설정에 따라 달라질 수 있으므로(예: runs/pose/runs/pose/...)
    # 짐작하지 않고 학습기가 실제로 저장한 경로를 사용
    run_dir = Path(model.trainer.save_dir)
    best = Path(model.trainer.best)
    if not best.exists():
        print("⚠️ best.pt 가 없습니다. 학습 로그를 확인하세요.")
        return

    # 검증 성능 (박스 mAP + 관절점 mAP) — docs/experiments.md 에 실제 값만 기록
    metrics = YOLO(str(best)).val(data=args.data, imgsz=args.imgsz, device=args.device,
                                  verbose=False)
    result = {
        "model": args.name, "epochs": args.epochs, "imgsz": args.imgsz,
        "fraction": args.fraction,
        "box_mAP50": round(float(metrics.box.map50), 4),
        "box_mAP50_95": round(float(metrics.box.map), 4),
        "pose_mAP50": round(float(metrics.pose.map50), 4),
        "pose_mAP50_95": round(float(metrics.pose.map), 4),
    }
    (run_dir / "pose_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print("검증 결과:", result)

    (ROOT / "models").mkdir(exist_ok=True)
    dst = ROOT / "models" / f"{args.name}.pt"
    shutil.copy2(best, dst)
    print(f"✅ 가중치 복사 완료 → {dst}")
    print("   공유 드라이브 models/ 에도 올리고 models/README.md 표를 갱신하세요.")


if __name__ == "__main__":
    main()
