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
- **2026-12-02 두 번 확인(`--check-model` 공개 모델) 적용 결과** (Colab, 상한 2,000):
  - train: 규칙 통과 11,938장 중 모델과 불일치 3,645장 제외 → 사용 2,385장 (palm 2,000 · fist 280 · peace 53 · one 52)
  - val: 규칙 통과 5,130장 중 불일치 3,882장 제외 → 사용 1,248장 (palm 1,109 · fist 101 · one 26 · peace 12)
  - 불일치 상위 (train): 규칙 palm/모델 못찾음 733 · 규칙 palm/모델 two_up_inverted 662 · **규칙 fist/모델 dislike 342** ·
    규칙 palm/모델 stop_inverted 238 · 규칙 fist/모델 one 212 · 규칙 palm/모델 middle_finger 165
  - → 눈으로 본 문제(엄지 내린 '싫어요'가 관절점 규칙으론 '주먹')가 숫자로도 확인됨. 이 데이터는 가리키기·주먹 보강 효과는 작고 손바닥 위주
- 가리키기(`one`)는 이 데이터에 적음(347개) → 눕힌 검지 등은 직접 찍은 영상(`docs/09`)이 계속 필요
- **IPN Hand 가리키기 보강** (`autolabel_ipn.py`, 노트북 9-a 셀): 주석 표 기준 '한 손가락 가리키기' 구간
  train 745개(영상 148개) / val 264개(영상 52개) → 10장면마다 1장, 앞뒤 15% 제외 시 train 11,754 · val 4,358장면 (손을 못 찾은 장면은 빠짐)
  - 2026-12-02 Colab 실행 결과 (가리키기·클릭·더블클릭, 10장면마다 1장, 영상 200개, 15분):
    저장 train 12,045 · val 4,592장, 손을 못 찾아 건너뜀 1,469장
  - **공개 모델(HaGRID YOLOv10n)이 이 장면을 `one` 으로 맞힌 비율: train 66.0% · val 63.3%**
    - 틀린 이름 (train): middle_finger 1,842 · like 432 · fist 421 · little_finger 165
    - val: middle_finger 699 · fist 244 · like 159 · two_up 81
    - → 웹캠을 향해 가리키는 손을 3장 중 1장꼴로 다른 손동작으로 착각. 특히 '가운뎃손가락'으로 많이 착각
      (손가락 하나가 카메라 쪽으로 나온 모양이 비슷). 이 데이터를 추가 학습하는 이유
  - 한 손가락 클릭(G01)·더블클릭(G08) 구간도 포함 시 (주석 표 기준): train 1,041구간 · 13,208장면 / val 368구간 · 4,898장면
- **FreiHAND** (`autolabel_freihand.py`, 9-b 셀): 3D 관절점으로 판정, one·fist 는 전부·나머지는 자세 1,000개 상한 × 배경 4버전.
  2026-12-02 Colab 실행 결과 (9분): 전체 32,560 자세 판정 palm 15,432 · 애매/기타 13,352 · fist 1,496 · peace 1,416 · one 864
  → 사용 자세 palm 1,000 · one 864 · fist 1,496 · peace 1,000 (× 배경 4버전)
  → 사진 train palm 3,596 · one 3,064 · fist 5,456 · peace 3,624 / val palm 404 · one 392 · fist 528 · peace 376
- **HaGRID 384p 축소판 one·fist 전부** (`prepare_hagrid.py` + `filter_overlap.py`, 9-c 셀): 추가 장수·제외 장수는 실행 후 기록 →
- **v2 손동작별 결과 (2026-12-06)**
  - HaGRID test AP50: one 0.9972 · fist 0.9992 · palm 1.0 · like 0.9998 · dislike 0.9901 · peace 0.9968
  - 합친 val (여러 각도·IPN 포함) mAP50 / mAP50-95: one 0.966/0.865 · fist 0.967/0.764 · palm 0.987/0.885 ·
    like 0.999/0.840 · dislike 1.0/0.857 · peace 0.953/0.811 — 여러 각도 데이터에서는 fist·peace 가 상대적으로 낮음
  - epoch 별 합친 val mAP50: 0.971 → 0.969 → 0.973 → 0.975 → 0.977 → 0.978 → 0.978 → 0.979 (계속 조금씩 오름)
- 학습·비교 결과 (Colab 노트북 9~11번 셀, HaGRID test / 관절점 val 두 시험):

| 날짜 | 모델 | 데이터 | 두 번 확인 후 사용 장수 | HaGRID test mAP50 | 관절점 val mAP50 | 학습 시간 | 비고 |
|---|---|---|---|---|---|---|---|
| | gesture_yolo26n (기존) | hagrid_v1 | - | | | | |
| | gesture_yolo26n_multi | hagrid_v1 + 관절점 자동 라벨 + IPN 가리키기·클릭 + FreiHAND + HaGRID one·fist 전부 (+ 직접 찍은 영상) | | | | | |
| 2026-12-06 | gesture_yolo26n_multi_v2 | hagrid_v1 + IPN 가리키기·클릭 + FreiHAND + 관절점 자동 라벨 (train 48,168 / val 11,140장) | - | **0.9972** (mAP50-95 0.8675, P 0.991, R 0.993) | 합친 val 0.979 (mAP50-95 0.837) | 98분 (T4, 8 epoch) | 시작 가중치: 1 epoch(전체 데이터)+2 epoch(IPN·HaGRID 추가분 빠짐) 모델의 best.pt. HaGRID 384p 추가분은 다운로드 실패로 제외 |

- **실사용 비교: 직접 찍은 웹캠 영상 3개** (`scripts/record_gesture_clips.py` → `scripts/compare_models.py`, 2026-12-06,
  장준원 노트북 웹캠, 각 10초, 앱과 같은 조건 conf 0.4 · imgsz 640, 장면 단위 정답률)

| 손동작 (정답) | gesture_yolo26n_multi (v2) | gesture_yolo26n_multi_e3 | YOLOv10n_gestures (공개) |
|---|---|---|---|
| 가리키기 (one) | 100% | 63% | 75% |
| 옆으로 든 검지 (one) | 100% | 45% | 68% |
| 주먹 (fist) | **28%** (67% 는 one 으로 오답) | 74% | 71% |

  - v2 는 정면 주먹은 맞히지만, 손목을 세우거나 옆에서 본 주먹을 신뢰도 0.78~0.92 로 one 이라고 틀림
    → 임계값으로는 못 고침. 키오스크에서는 "주먹을 쥐어도 클릭이 안 되고 커서만 움직임" 으로 나타남
  - val mAP 는 v2 가 더 높음(0.837 vs 0.822) — val 도 같은 방식의 자동 라벨이라 이 편향이 점수에 안 잡힘
    → **모델 교체 전에는 반드시 이 영상 3개로 compare_models.py 비교** (학습 데이터에는 넣지 않음)
  - 추정 원인: IPN 클릭·더블클릭 구간(검지를 까딱 접는 장면)까지 one 으로 넣음, 직접 찍은 영상(extra_*)을
    한 이름으로 라벨, 9 epoch < close_mosaic 10 → mosaic 없이 학습 (학습 데이터 장수·각도는 직접 확인 못 함)
  - 조치: 노트북 기본 모델을 e3 로 되돌림. v3 = IPN 가리키기(2번)만 · extra_* 제외 · mosaic 켬 (Colab 10-d 셀)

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
| 2026-12-06 | `pose.conf`, `pose.crop` | 0.4 → 0.25, 화면 전체 → 손 주변 1.8배 잘라 320 | 실행 중 관절점이 안 나옴. 같은 웹캠 사진에서 손동작 모델은 손을 찾았지만 관절점 모델 신뢰도 0.276 (< 0.4) | 노트북에서 확인 예정 |
| 2026-12-06 | 커서 멈춤·클릭 위치 (`pose_curl_ratio` 1.0, `pose_curl_drop` 0.15, `tip_max_jump` 0.08, `click_dwell_*`) | 새로 추가 | 녹화 영상: 주먹을 쥐는 1초 넘게 모델이 one 으로 보는 동안 커서가 화면 구석까지 밀려, 클릭이 빈 곳·'직원호출'에 눌림 | 시뮬레이션 테스트 통과, 실사용 확인 예정 |
| | | | | |
