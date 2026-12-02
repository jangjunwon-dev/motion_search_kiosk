# models/ — 학습된 모델 가중치

> 가중치 파일(`*.pt`, `*.pth`, `*.onnx`)은 **GitHub에 올리지 않습니다.** 공유 드라이브에서 받아 이 폴더에 둡니다.
> 공유 드라이브: [Google Drive `motion_search_kiosk/models`](https://drive.google.com/drive/folders/1q2Haz1n99AqQtkrMhgt8ve6sQu1UChOb)

## 기본 경로
- `configs/app.yaml` → `detector.model_path: models/gesture_yolo26n_multi.pt` (여러 자세 데이터 모델)
- 없으면 `fallback_model_path` 목록 순서대로 자동 실행: `gesture_yolo26n.pt` (🅐 HaGRID 모델) → `YOLOv10n_gestures.pt` (공개 모델)
- 2026-12-02 현재 `gesture_yolo26n_multi.pt` = Colab 1 epoch 결과 (드라이브 `실험결과/multi_runs/epoch1_last.pt`). 남은 학습 후 교체
- 다른 파일로 실행: `python -m kiosk --model models/파일명.pt` (직접 지정하면 대체하지 않음)
- RF-DETR: `python -m kiosk --backend rfdetr --model models/gesture_rfdetr_base.pth`

## 📋 모델 기록 (측정한 값만 기입)

| 파일명 | 기반 모델 | 데이터 버전 | epochs / imgsz | mAP50 | mAP50-95 | CPU 지연(ms) | GPU 지연(ms) | 날짜 | 담당 |
|---|---|---|---|---|---|---|---|---|---|
| `gesture_yolo26n.pt` | yolo26n.pt | `hagrid_v1` | | | | | | | 🅐 성민수 |
| `gesture_yolo26s.pt` | yolo26s.pt | `hagrid_v1` | | | | | | | 🅐 성민수 |
| `gesture_rfdetr_base.pth` | RF-DETR Base | `hagrid_v1` (COCO) | | | | | | | 🅐 성민수 |
| `gesture_yolo26n_multi.pt` (여러 자세) | yolo26n.pt | `hagrid_v1` + 관절점 자동 라벨 + IPN + FreiHAND + HaGRID one·fist 전부 + 직접 찍은 영상 | | | | | | | |
| `hand_pose_yolo26n.pt` (포즈, 손 21점) | yolo26n-pose.pt | Ultralytics Hand Keypoints (val 7,847장) | 30 / 640 | box 0.987 / pose 0.911 | box 0.881 / pose 0.766 | | 5.3 (Colab T4, 추론만) | 2026-12-01 | 🅑 장준원 |

측정 방법: `training/evaluate.py` (mAP: test split, 지연: `kiosk/detector.py` 래퍼로 동일 이미지 200장)

포즈 모델은 손동작을 판정하지 않고 **검지 끝(8번 점)으로 커서를 움직이는 보조 모델**입니다.
`training/train_hand_pose.py` (Colab 노트북 7~8번 셀)로 학습 → `models/hand_pose_yolo26n.pt` 에 두면 키오스크가 자동으로 사용
(`configs/app.yaml` 의 `pose:`). 파일이 없으면 박스만으로 동작합니다.

## 🔁 공개 모델 (비교·임시용) — HaGRID 공식 YOLOv10n

우리 모델이 나오기 전 🅑 튜닝용, 그리고 발표 때 **"공개 모델 vs 우리가 학습한 YOLO26"** 비교 대상.

```powershell
# 저장소 폴더에서 (브라우저 다운로드는 막힐 수 있음 → PowerShell 로)
curl.exe -L -o models\YOLOv10n_gestures.pt "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/YOLOv10n_gestures.pt"
python -m kiosk --model models/YOLOv10n_gestures.pt
```

- 출처: github.com/hukenovs/hagrid (HaGRIDv2 Gesture detectors, README 기재 mAP 88.2 — 공식 34클래스 기준이며 우리가 측정한 값 아님)
- 34클래스 (우리 6클래스 포함). `configs/app.yaml` 의 `label_map: {point: one, stop: palm}` 로 비슷한 손동작을 합침
- 11/30 장준원 노트북 CPU: 키오스크 상태 표시 13~16 FPS · 44~54 ms (참고값, evaluate.py 측정 아님)
