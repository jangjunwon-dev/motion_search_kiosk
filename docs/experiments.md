# 실험 기록

> **측정한 값만** 적습니다. 발표 "성능평가" 슬라이드의 원본입니다. 결과 파일(runs/eval/*.json, logs/*.csv)은 공유 드라이브 `발표·보고서/실험결과/` 에 보관.

## 1. 탐지 성능 (test split)

| 날짜 | 모델 | 데이터 | epochs | imgsz | mAP50 | mAP50-95 | P | R | 비고 |
|---|---|---|---|---|---|---|---|---|---|
| | YOLO26n | hagrid_v1 | | 640 | | | | | |
| | YOLO26s | hagrid_v1 | | 640 | | | | | |
| | RF-DETR Base | hagrid_v1 | | 560 | | | — | — | |

클래스별 AP50 (가장 잘/못 되는 클래스와 이유):

| 클래스 | YOLO26n | YOLO26s | RF-DETR |
|---|---|---|---|
| one | | | |
| fist | | | |
| palm | | | |
| like | | | |
| dislike | | | |
| peace | | | |

### 1-1. 손 관절점 포즈 모델 (검지 끝 커서용, val split)

| 날짜 | 모델 | 데이터 | epochs | imgsz | box mAP50 | box mAP50-95 | pose mAP50 | pose mAP50-95 | 학습 시간 | 비고 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-01 | YOLO26n-pose | Ultralytics Hand Keypoints (train 18,392 / val 7,847장, 좌표 오류 라벨 529장 자동 제외) | 30 | 640 | 0.987 | 0.881 | 0.911 | 0.766 | 3.44시간 (Colab T4, batch 32) | 1에폭 후 pose mAP50 0.445 → 30에폭 0.911. 추론 5.3ms/장 (T4) |

- pose mAP 는 예측 점과 정답 점의 거리를 손 크기로 나눈 OKS 를 IoU 대신 써서 계산
- 노트북 RTX 5050 Laptop GPU(50W)로도 시험: 같은 설정에서 초당 약 9장 처리 (Colab T4 약 54장) → Colab 으로 학습.
  Windows 에서 작업자 8개로 검증 시작 시 `WinError 1455` (가상 메모리 부족)

### 1-2. 여러 자세 데이터 — 관절점 자동 라벨 (`training/autolabel_keypoints.py`)

데이터: Ultralytics Hand Keypoints (train 18,776 / val 7,992장, 모두 224×224 손 주변 자른 사진). 2026-12-02 규칙만 적용(모델 확인 전) 결과:

| split | 사용 | 애매한 손 | 가려진 관절점 | 손동작별 박스 (상한 전) |
|---|---|---|---|---|
| train | 11,938장 | 3,793장 | 3,045장 | 전체(train+val) palm 14,696 · fist 1,732 · one 347 · peace 293 |
| val | 5,130장 | 1,613장 | 1,249장 | |

- 손바닥이 대부분 → 손동작별 2,000장 상한 (train 사용 3,642장: palm 2,000 · fist 1,213 · one 230 · peace 199)
- 무작위 30장씩 눈으로 확인: `fist` 중 상당수가 실제로는 엄지를 내린 **싫어요**(관절점의 엄지 끝이 손바닥에 찍힘),
  `one` 에도 엄지 내린 손·L자 손이 섞임 → 관절점 라벨이 MediaPipe 자동 생성이라 생기는 오류. **모델 두 번 확인(`--check-model`) 필수**
- 가리키기(`one`)는 이 데이터에 적음(347개) → 눕힌 검지 등은 직접 찍은 영상(`docs/09`)이 계속 필요
- **IPN Hand 가리키기 보강** (`autolabel_ipn.py`, 노트북 9-a 셀): 주석 표 기준 '한 손가락 가리키기' 구간
  train 745개(영상 148개) / val 264개(영상 52개) → 10장면마다 1장, 앞뒤 15% 제외 시 train 11,754 · val 4,358장면 (손을 못 찾은 장면은 빠짐)
  - 기존 모델이 이 장면들을 `one` 으로 맞힌 비율: Colab 실행 후 `ipn_stats.json` 의 model_said 로 기록 →
  - 한 손가락 클릭(G01)·더블클릭(G08) 구간도 포함 시 (주석 표 기준): train 1,041구간 · 13,208장면 / val 368구간 · 4,898장면
- **FreiHAND** (`autolabel_freihand.py`, 9-b 셀): 3D 관절점으로 판정, one·fist 는 전부·나머지는 자세 1,000개 상한 × 배경 4버전.
  손동작별 자세 수는 Colab 실행 후 `freihand_stats.json` 에서 기록 →
- **HaGRID 384p 축소판 one·fist 전부** (`prepare_hagrid.py` + `filter_overlap.py`, 9-c 셀): 추가 장수·제외 장수는 실행 후 기록 →
- 학습·비교 결과 (Colab 노트북 9~11번 셀, HaGRID test / 관절점 val 두 시험):

| 날짜 | 모델 | 데이터 | 두 번 확인 후 사용 장수 | HaGRID test mAP50 | 관절점 val mAP50 | 학습 시간 | 비고 |
|---|---|---|---|---|---|---|---|
| | gesture_yolo26n (기존) | hagrid_v1 | - | | | | |
| | gesture_yolo26n_multi | hagrid_v1 + 관절점 자동 라벨 + IPN 가리키기·클릭 + FreiHAND + HaGRID one·fist 전부 (+ 직접 찍은 영상) | | | | | |

## 2. 속도 (`evaluate.py speed`, 200장)

| 날짜 | 모델 | 장치 | 평균 ms | p95 ms | FPS |
|---|---|---|---|---|---|
| | YOLO26n | CPU (노트북 모델명) | | | |
| | YOLO26n | GPU | | | |
| | RF-DETR Base | CPU | | | |

## 3. 서비스 성능 — 명령 인식률 (`eval_commands.py`)

| 날짜 | 모델 | 설정 변경 | 사용자 | 시나리오 | 반복 | 명령 인식률 | 오발동률 | 주요 실패 |
|---|---|---|---|---|---|---|---|---|
| | YOLO26n | 기본값 | 장준원 | basic | 3 | | | |
| | YOLO26n | 기본값 | 성민수 | basic | 3 | | | |

## 4. 임계값 튜닝 기록 (`configs/app.yaml`)

| 날짜 | 바꾼 값 | 이전 → 이후 | 이유(관찰한 문제) | 결과 |
|---|---|---|---|---|
| | | | | |
