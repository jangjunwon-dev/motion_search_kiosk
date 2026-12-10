# 02. 진행 계획 & 현황판

> **두 사람과 각자의 AI가 이 파일을 기준으로 현재 단계를 판단합니다.** 작업을 끝내면 체크박스를 갱신해 PR에 포함하세요.
> 발표: **12월 14일(월) 또는 16일(수)**, 팀별 15분 (PPT + 서비스 시연). 제출: 발표 PPT(**PDF 불가**) + 소스코드.

## 🗓️ 단계별 일정

| 단계 | 기간(안) | 목표 | 완료 기준 |
|---|---|---|---|
| **0. 환경·뼈대** | 11/24 ~ 11/26 | 2명 동일 환경, mock 화면 실행 | 둘 다 `check_env.py` ✅, `python -m kiosk --mock` 실행 |
| **1. 데이터·제스처 확정** | 11/26 ~ 11/29 | HaGRID 6클래스 확보, 손동작↔명령 표 합의 | `data/processed/hagrid_v1` 공유 드라이브 업로드 |
| **2. 파트별 개발** | 11/29 ~ 12/06 | 🅐 성민수: YOLO26 학습 / 🅑 장준원: 화면·제스처 튜닝 | 아래 체크리스트 |
| **3. 통합·사용자 테스트** | 12/06 ~ 12/09 | 웹캠으로 전체 시나리오 동작 | `training/scenarios/basic.txt` 끝까지 성공 |
| **4. 성능평가·발표 준비** | 12/09 ~ 12/13 | 수치 측정, 시연 영상, PPT | `docs/experiments.md` 표 채움, PPT 리허설 2회 |
| **발표** | 12/14 또는 12/16 | | |

## ✅ 체크리스트

### 공통 (단계 0~1)
- [x] 저장소·가이드·뼈대 코드 생성 (mock 모드 동작, 테스트 27개 통과)
- [x] 공유 드라이브 폴더 생성·팀원 공유 (`data/ models/ 발표·보고서/ 시연영상/`)
- [x] GitHub 저장소 생성 + `himmelmin` Collaborator 초대·수락 (`main` 보호 규칙은 걸지 않음)
- [x] 팀원 이름 README·AGENTS 역할 표에 기입, 역할 최종 확정
- [ ] 둘 다 환경 구축 완료 (`check_env.py` 결과 공유)
- [ ] 손동작 ↔ 명령 표 최종 합의 (README "손동작 → 명령")
- [x] 키오스크 콘텐츠 주제 확정: 롯데리아 메뉴 비접촉 주문 (수업용 데모) → `web/content/kiosk_content.json`

### 🅐 손동작 탐지 모델 — 성민수(himmelmin)
- [x] HaGRID 6클래스 경량판 다운로드 (Colab 3-c, HF `cj-mills/hagrid-sample-500k-384p`)
- [x] `prepare_hagrid.py` 변환 (YOLO + COCO) → `hagrid_v1` (사람 단위로 train/val/test 분리)
- [ ] Colab 에서 **YOLO26n** 학습 → `gesture_yolo26n.pt`
- [ ] YOLO26s 학습 (정확도 vs 속도 비교용)
- [ ] **RF-DETR** 학습 (다른 계열 모델 비교) → `gesture_rfdetr_base.pth`
- [ ] `evaluate.py map` / `speed` 측정 → `models/README.md`, `docs/experiments.md`
- [ ] (선택) `no_gesture` 클래스 포함 학습으로 오탐 감소 실험
- [ ] (선택) 시연 장소에서 찍은 사진 추가 학습
- [x] 여러 자세 모델 `gesture_yolo26n_multi` (관절점 자동 라벨 + IPN + FreiHAND + HaGRID 추가) v2 학습·실사용 비교
      → 주먹을 one 으로 착각(주먹 28%) 확인, 원인 정리 (`docs/experiments.md`)
- [ ] **v3 학습** (Colab `10-d` 셀: IPN 가리키기만 · extra_* 제외 · mosaic 켬) → `compare_models.py` 로 v2·e3·공개 모델과 비교

### 🅑 키오스크 서비스 — 장준원
- [x] 제스처 해석 로직 (다수결·커서·클릭·스와이프·유지 명령·쿨다운) + 테스트
- [x] FastAPI + WebSocket 서버, 카메라 미리보기(MJPEG), 이벤트 CSV 로그
- [x] 키오스크 화면 (대기·홈·목록·상세·팝업, 주먹 클릭(dwell 자동 클릭은 오클릭 때문에 끔), 유지 게이지, 제스처 안내)
- [x] 전체 연결 점검: 가짜 데이터로 변환→YOLO26n 학습→평가→서버(WebSocket·미리보기)까지 실행 확인
- [x] 녹화 영상 입력 `--video` (재현 테스트·시연 백업), 겹친 박스는 신뢰도 높은 쪽 선택
- [x] 실제 웹캠 + 모델로 임계값 튜닝 (`configs/app.yaml`) → 바꾼 이유 `docs/experiments.md` (12/06~12/10, 녹화 6개로 확인)
- [x] 손 관절점 모델(검지 끝 커서) + 손 주변 잘라 추정, 주먹 쥘 때 커서 멈춤·클릭 위치 보정
- [x] 브라우저 AI 웹 버전 코드 (`web/local_ai.js`, GitHub Pages 워크플로) — 모델 변환·Pages 켜기는 남음
- [x] 주문 화면: 메뉴 → 단품/세트 담기 → 장바구니(수량 ±) → 주문번호, 버거 가격은 출처 기록
- [ ] 사이드·음료 실제 가격 확인 (지금은 "예시 가격")
- [ ] 화면 다듬기: 도움말 화면 애니메이션, 큰 글씨 모드 등
- [ ] 명령 인식률 측정 (`eval_commands.py`, 2명 × 시나리오 3회 이상)

### 발표 (단계 4) — 같이
- [ ] 시연 영상 녹화 (화면 + 손 동시 촬영, OBS 권장) → 공유 드라이브 `시연영상/`
- [ ] PPT 작성 (`docs/05_presentation_guide.md` 구성) → `발표·보고서/`
- [ ] 각자 `docs/06_how_it_works.md` 로 **작동 원리 설명 연습** (질의응답 대비)
- [ ] 리허설 2회 (15분 타이머)

## 📍 12/10 기준 남은 일 (발표 12/14 또는 12/16)

### 🅐 성민수가 할 일 (모델 비교·성능평가 = 과제 '사용 모델 특징·성능평가' 항목)
1. **기준 모델 3종 학습·평가** — 같은 `hagrid_v1` 로 공정 비교. Colab 노트북 순서대로 (T4 GPU)
   - YOLO26n → `gesture_yolo26n.pt` (노트북에 이 파일이 없어 지금은 다른 모델로 대신 실행 중)
   - YOLO26s → `gesture_yolo26s.pt`
   - RF-DETR Base → `gesture_rfdetr_base.pth` (`train_rfdetr.py`)
2. **test split 평가** `python training/evaluate.py map ...` → `docs/experiments.md` 1번 표(mAP50·mAP50-95·P·R)와 클래스별 AP50 표
3. **속도 측정** `python training/evaluate.py speed ...` (노트북 CPU 로, 200장) → 2번 표. **노트북 CPU 이름**도 같이 적기
4. `models/README.md` 표 채우기 (위 결과 + 날짜·담당)
5. (가능하면) **v3 학습** — Colab `1) → 2) → 3-d) → 10-d)`. 시작 전 장준원 노트북의 `models\gesture_yolo26n_multi_e3.pt` 를 드라이브 `models/` 에 올려 두기
   끝나면 장준원 노트북에서 `scripts\compare_models.py` 로 v2·e3·공개 모델과 비교 → 주먹 인식률이 e3(74%)보다 낮으면 쓰지 않음
6. 발표 자료의 '모델 비교' 슬라이드 (YOLO26 = CNN·NMS 없는 구조 vs RF-DETR = 트랜스포머, 정확도·속도 표)

### 🅑 장준원이 할 일
1. 최신 코드로 노트북 실사용 확인 (`git pull` → 주문 끝까지 3회) — 화면 녹화는 FPS 를 떨어뜨리니 확인할 때는 끄고
2. **시연용 손동작 모델 결정** — 현재 실사용에서는 공개 모델(YOLOv10n_gestures)이 가장 고름. 발표에서는 "직접 학습한 모델과 실사용 비교 후 선택"으로 설명
3. **명령 인식률 측정** `training/eval_commands.py` — 2명 × basic 시나리오 3회 → 3번 표
4. 시연 영상 녹화 (OBS, 화면 + 손) → 드라이브 `시연영상/` (시연 실패 대비 백업)

### 🔎 찾아서 넣어야 하는 것
| 무엇 | 왜 | 어디에 |
|---|---|---|
| 사이드·음료 실제 가격과 출처 (롯데리아 공식/물가 조사 페이지) | 지금은 "(예시)" 가격 — 출처 없는 정보는 예시 표기 규칙 | `web/content/kiosk_content.json` 의 `price` + `source` |
| 노트북 CPU 모델명 (설정 → 시스템 → 정보) | 속도 표의 '장치' 칸 | `docs/experiments.md` 2번 표 |
| `gesture_yolo26n_multi_e3.pt` 드라이브 업로드 | v3 학습 시작 가중치 | 공유 드라이브 `models/` |
| 웹 버전용 모델 파일 2개 (시연 모델 .pt + `hand_pose_yolo26n.pt`) | ONNX 로 변환해 GitHub Pages 링크 만들기 | 채팅에 첨부 → `python -m kiosk.export_web` |
| GitHub 저장소 Settings → Pages → Source 를 **GitHub Actions** 로 | 웹 버전 자동 배포 (권한 문제로 직접 켜야 함) | GitHub 저장소 설정 |
| 시연 장소(강의실) 조명·거리 확인, 가능하면 그 자리에서 10초 녹화 | 조명·거리 따라 인식률이 크게 달라짐 | `scripts\record_gesture_clips.py` |
| 데이터 출처·라이선스 정리 (HaGRID CC BY-SA 4.0, IPN CC BY 4.0, FreiHAND 연구용, Hand Keypoints, 공개 모델 YOLOv10n_gestures) | 발표 '데이터' 슬라이드, 출처 표기 | PPT + `data/README.md` |

## 📌 결정 사항 기록

| 날짜 | 결정 | 이유 | 결정자 |
|---|---|---|---|
| 2026-11-24 | 주제: 모션인식 탐색 키오스크 (비접촉 손동작 조작) | 후보 3개(야간 저조도 탐지, 키오스크, 시각장애인 대중교통 알림) 중 구현 가능성·시연 효과 | 팀 |
| 2026-11-24 | 수어 제외, 손동작 6종으로 조작 | 수어 사용자는 화면을 볼 수 있어 터치 가능 → 비접촉 필요성은 위생·접근성 쪽이 명확 | 팀 |
| 2026-11-24 | 탐지 모델: YOLO26 주력 + RF-DETR 비교 | CNN(NMS-free) vs 트랜스포머(DETR) 계열 비교로 '사용 모델 특징·성능평가' 항목 충실 | 팀 |
| 2026-11-24 | 데이터: HaGRID (라벨 포함 공개 데이터) | 라벨링 시간 절약, 다양한 사람·배경·거리(0.5~4m) | 팀 |
| 2026-11-24 | 웹 서비스: FastAPI + 순수 HTML/JS | 시연 PC에서 설치 최소, 브라우저 전체화면으로 키오스크처럼 | 팀 |
| 2026-11-24 | 역할: 🅐 모델 = 성민수, 🅑 서비스·저장소 = 장준원 | 모델 학습과 화면 개발을 동시에 진행 (mock 모드로 의존 없음) | 팀 |
| 2026-11-25 | 콘텐츠: 롯데리아 메뉴 비접촉 주문 키오스크 (캠퍼스 안내 → 변경) | 누구나 아는 패스트푸드 주문 흐름이라 시연·실용성 설명이 쉬움. 로고 없이 "수업용 데모" 표기 | 장준원 |
| 2026-11-25 | `main` 보호 규칙(승인 필수) 사용 안 함 | 2인 팀이라 승인 대기 없이 진행 | 장준원 |
