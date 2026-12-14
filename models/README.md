# models/ — 학습된 모델 가중치

> 가중치 파일(`*.pt`, `*.pth`, `*.onnx`)은 **GitHub에 올리지 않습니다.** 공유 드라이브에서 받아 이 폴더에 둡니다.
>
> 공유 드라이브: [Google Drive `motion_search_kiosk/models`](https://drive.google.com/drive/folders/1q2Haz1n99AqQtkrMhgt8ve6sQu1UChOb)

## 기본 경로

- `configs/app.yaml` → `detector.model_path: models/gesture_yolo26n_multi.pt` (여러 자세 데이터 모델)
- 없으면 `fallback_model_path` 목록 순서대로 자동 실행: `gesture_yolo26n.pt` (🅐 HaGRID 모델) → `YOLOv10n_gestures.pt` (공개 모델)
- 2026-12-02 기준 `gesture_yolo26n_multi.pt` = Colab 1 epoch 결과 (드라이브 `실험결과/multi_runs/epoch1_last.pt`). 남은 학습 후 교체
- 다른 파일로 실행: `python -m kiosk --model models/파일명.pt` (직접 지정하면 대체하지 않음)
- RF-DETR: `python -m kiosk --backend rfdetr --model models/gesture_rfdetr_base.pth`
- 2026-12-14 기준 `gesture_yolo26n.pt`, `gesture_yolo26s.pt`의 50 Epoch 학습 및 Test 평가 완료. 공유 드라이브에 가중치 및 실험 결과 업로드 완료

## 📋 모델 기록 (측정한 값만 기입)

| 파일명 | 기반 모델 | 데이터 버전 | epochs / imgsz | mAP50 | mAP50-95 | CPU 지연(ms) | GPU 지연(ms) | 날짜 | 담당 |
|---|---|---|---|---|---|---|---|---|---|
| `gesture_yolo26n.pt` | yolo26n.pt | `hagrid_v1` | 50 / 640 | 0.9981 | 0.8750 | | | 2026-12-13 | 🅐 성민수 |
| `gesture_yolo26s.pt` | yolo26s.pt | `hagrid_v1` | 50 / 640 | 0.9966 | 0.8802 | | | 2026-12-14 | 🅐 성민수 |
| `gesture_rfdetr_base.pth` | RF-DETR Base | `hagrid_v1` (COCO) | | | | | | | 🅐 성민수 |
| `gesture_yolo26n_multi.pt` (여러 자세) | yolo26n.pt | `hagrid_v1` + 관절점 자동 라벨 + IPN + FreiHAND + HaGRID one·fist 전부 + 직접 찍은 영상 | | | | | | | |
| `hand_pose_yolo26n.pt` (포즈, 손 21점) | yolo26n-pose.pt | Ultralytics Hand Keypoints (val 7,847장) | 30 / 640 | box 0.987 / pose 0.911 | box 0.881 / pose 0.766 | | 5.3 (Colab T4, 추론만) | 2026-12-01 | 🅑 장준원 |

측정 방법: `training/evaluate.py` (mAP: test split, 지연: `kiosk/detector.py` 래퍼로 동일 이미지 200장)

YOLO26n과 YOLO26s의 CPU 및 GPU 지연 시간은 동일 장비와 동일 측정 방식으로 비교한 후 기입할 예정입니다.

포즈 모델은 손동작을 판정하지 않고 **검지 끝(8번 점)으로 커서를 움직이는 보조 모델**입니다.

`training/train_hand_pose.py` (Colab 노트북 7~8번 셀)로 학습 → `models/hand_pose_yolo26n.pt`에 두면 키오스크가 자동으로 사용합니다.

(`configs/app.yaml`의 `pose:`). 파일이 없으면 박스만으로 동작합니다.

## 🖥️ YOLO26n · YOLO26s 학습 환경

| 항목 | 설정 |
|---|---|
| OS | WSL2 Ubuntu |
| GPU | NVIDIA GeForce RTX 4090 |
| GPU Memory | 24GB |
| 시스템 RAM | 16GB |
| Python | 3.12.16 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| CUDA | 12.8 |
| Ultralytics | 8.4.236 |
| OpenCV | 5.1.0 |

## 📂 데이터셋 및 학습 조건

YOLO26n과 YOLO26s의 성능을 비교하기 위해 동일한 HaGRID 데이터셋과 학습 조건을 적용했습니다.

| 항목 | YOLO26n | YOLO26s |
|---|---:|---:|
| 데이터셋 | hagrid_v1 | hagrid_v1 |
| Train | 17,998 | 17,998 |
| Validation | 3,600 | 3,600 |
| Test | 3,600 | 3,600 |
| 전체 이미지 | 25,198 | 25,198 |
| Classes | 6 | 6 |
| Epochs | 50 | 50 |
| Batch size | 32 | 32 |
| Image size | 640 | 640 |
| Workers | 0 | 0 |
| Cache | False | False |
| Optimizer | MuSGD | MuSGD |

사용 클래스: `one`, `fist`, `palm`, `like`, `dislike`, `peace`

## 📊 YOLO26n · YOLO26s 성능 비교

### Validation 결과

| Metric | YOLO26n | YOLO26s |
|---|---:|---:|
| Precision | 0.997 | 1.000 |
| Recall | 0.997 | 0.997 |
| mAP50 | 0.998 | 0.997 |
| mAP50-95 | 0.878 | 0.884 |

### Test 결과

| Metric | YOLO26n | YOLO26s |
|---|---:|---:|
| Precision | 0.9961 | **0.9986** |
| Recall | **0.9970** | 0.9962 |
| mAP50 | **0.9981** | 0.9966 |
| mAP50-95 | 0.8750 | **0.8802** |
| Training Time | **2.599h** | 2.739h |
| 전체 실행 시간 | 2시간 36분 53초 | 2시간 45분 9초 |
| Parameters (Fused) | 2,390,950 | 9,467,502 |
| GFLOPs (Fused) | 5.4 | 20.8 |
| Model Size | 5.4MB | 20.3MB |

### 클래스별 AP50 (Test)

| Class | YOLO26n | YOLO26s |
|---|---:|---:|
| one | 0.9997 | **0.9998** |
| fist | **0.9999** | 0.9899 |
| palm | 1.0000 | 1.0000 |
| like | **1.0000** | 0.9998 |
| dislike | **0.9991** | 0.9900 |
| peace | 0.9901 | **1.0000** |
| 전체 mAP50 | **0.9981** | 0.9966 |

### RTX 4090 Test 평가 속도 (참고)

| 항목 | YOLO26n | YOLO26s |
|---|---:|---:|
| Preprocess | 0.8ms | 0.8ms |
| Inference | 0.9ms | 1.3ms |
| Postprocess | 0.7ms | 0.8ms |
| Total | 2.4ms | 2.9ms |

위 수치는 Ultralytics Test 평가 과정에서 측정된 이미지당 처리 시간입니다. 실제 키오스크 지연 시간 및 FPS와는 다르며, RF-DETR과의 최종 비교 시 동일 장비에서 별도로 측정합니다.

## 🛠️ 학습 과정 및 시행착오

초기 학습은 RTX 4090에서 Batch size 64, DataLoader Workers 8로 진행했습니다. 하지만 WSL에 할당된 시스템 RAM이 약 7.6GiB로 제한되어 있어 첫 번째 Epoch에 진입하기 전 메모리 부족으로 학습이 중단되었습니다.

시스템 메모리 사용량과 `dmesg` 로그를 확인하여 GPU VRAM 부족이 아닌 시스템 메모리 부족 문제임을 확인했습니다.

| 설정 | 변경 전 | 변경 후 |
|---|---:|---:|
| Batch size | 64 | 32 |
| Workers | 8 | 0 |
| Cache | 확인되지 않음 | False |
| Epochs | 50 | 50 |
| Image size | 640 | 640 |

학습 설정을 변경한 후 YOLO26n과 YOLO26s 모두 50 Epoch 학습을 정상적으로 완료했습니다.

또한 기존 Ultralytics 설정으로 인해 이전 프로젝트 폴더에 결과가 저장되는 문제가 발생하여, 학습 결과 저장 경로를 절대경로로 지정하고 `runs_dir` 설정을 수정했습니다.

## 📈 실험 결과 분석

- YOLO26n은 Test mAP50에서 YOLO26s보다 0.15%p 높은 성능을 보였습니다.
- YOLO26s는 Test mAP50-95에서 YOLO26n보다 0.52%p 높은 성능을 보였습니다.
- YOLO26n은 YOLO26s보다 모델 크기가 약 73.4% 작고 연산량도 약 74% 적습니다.
- RTX 4090 Test 평가에서 YOLO26n의 추론 시간이 약 30.8% 짧았습니다.
- YOLO26s는 더 높은 바운딩 박스 검출 정밀도를 보였지만, 모델 크기 증가에 비해 전체적인 성능 향상 폭은 크지 않았습니다.

현재 실험 결과에서는 YOLO26n이 경량성과 검출 성능의 균형 측면에서 실시간 키오스크에 적합한 후보라고 판단했습니다.

단, HaGRID 데이터셋에서의 검출 성능이 실제 웹캠 환경의 인식 성능을 보장하지는 않습니다. RF-DETR 및 공개 모델과의 비교, 실제 웹캠 인식 테스트를 진행한 후 최종 모델을 선정할 예정입니다.

## 📁 학습 및 평가 결과 저장 위치

### 최종 모델

- `models/gesture_yolo26n.pt`
- `models/gesture_yolo26s.pt`

### 학습 결과

- `runs/detect/gesture_yolo26n/`
- `runs/detect/gesture_yolo26s/`

각 폴더에 다음 결과가 저장되어 있습니다.

- `weights/best.pt`
- `weights/last.pt`
- `args.yaml`
- `results.csv`
- `results.png`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `BoxF1_curve.png`
- `BoxPR_curve.png`
- `BoxP_curve.png`
- `BoxR_curve.png`
- 학습 및 Validation 이미지

### Test 평가 결과

- YOLO26n: `runs/eval/map_yolo_20261213_235006.json`
- YOLO26s: `runs/eval/map_yolo_20261214_093539.json`

### 학습 및 평가 로그

- `logs/yolo26n_train.log` (초기 메모리 부족 발생)
- `logs/yolo26n_train_retry.log` (정상 학습 완료)
- `logs/yolo26n_test.log`
- `logs/yolo26s_train.log`
- `logs/yolo26s_test.log`

최종 모델 가중치 및 실험 결과는 팀 공유 Google Drive에 업로드했습니다.

## ▶️ 직접 학습한 모델 실행

### YOLO26n

```bash
python -m kiosk --model models/gesture_yolo26n.pt
```

### YOLO26s

```bash
python -m kiosk --model models/gesture_yolo26s.pt
```

### RF-DETR

```bash
python -m kiosk --backend rfdetr --model models/gesture_rfdetr_base.pth
```

## 🔁 공개 모델 (비교·임시용) — HaGRID 공식 YOLOv10n

우리 모델이 나오기 전 🅑 튜닝용, 그리고 발표 때 **"공개 모델 vs 우리가 학습한 YOLO26"** 비교 대상.

```powershell
# 저장소 폴더에서 (브라우저 다운로드는 막힐 수 있음 → PowerShell로)
curl.exe -L -o models\YOLOv10n_gestures.pt "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/YOLOv10n_gestures.pt"
python -m kiosk --model models/YOLOv10n_gestures.pt
```

- 출처: github.com/hukenovs/hagrid (HaGRIDv2 Gesture detectors, README 기재 mAP 88.2 — 공식 34클래스 기준이며 우리가 측정한 값 아님)
- 34클래스 (우리 6클래스 포함). `configs/app.yaml`의 `label_map: {point: one, stop: palm}`으로 비슷한 손동작을 합침
- 11/30 장준원 노트북 CPU: 키오스크 상태 표시 13~16 FPS · 44~54ms (참고값, evaluate.py 측정 아님)