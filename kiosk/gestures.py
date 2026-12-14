"""손동작 탐지 결과(바운딩 박스) → 키오스크 명령으로 바꾸는 순수 로직.

이 모듈은 카메라·모델·웹서버에 의존하지 않습니다. (pytest 로 단독 테스트 가능)

흐름 (프레임마다 update() 1회 호출)
    1) 활성 손 고르기   : 일정 크기 이상인 손 중 가장 큰 것 = 키오스크 앞에 선 사용자
    2) 제스처 안정화    : 최근 N프레임 다수결 → 순간 오탐(깜빡임) 제거
    3) 커서 계산        : 'one'(검지) 박스 위쪽 중앙 → 화면 좌표, 좌우 반전 + EMA 평활화
    4) 명령 판정        : 클릭(one→fist), 스와이프(palm 좌우 이동),
                          유지형 명령(like=확인, dislike=뒤로, peace=홈)
    5) 쿨다운           : 명령 직후 일정 시간 같은 명령 재발생 차단
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple


@dataclass
class Detection:
    """탐지기 1개 결과. 좌표는 0~1 로 정규화된 (x1, y1, x2, y2)."""

    label: str
    conf: float
    box: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        # YOLO·RF-DETR 는 numpy float32 를 돌려준다. 그대로 두면 커서 좌표가 float32 가 되어
        # 웹으로 보낼 때 JSON 변환이 실패한다 → 여기서 파이썬 float 로 통일.
        self.label = str(self.label)
        self.conf = float(self.conf)
        self.box = tuple(float(v) for v in self.box)  # type: ignore[assignment]

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


# 손 관절점 번호 (Ultralytics Hand Keypoints = MediaPipe 와 같은 21점 순서)
#   0 손목 / 1~4 엄지 / 5~8 검지 / 9~12 중지 / 13~16 약지 / 17~20 새끼
WRIST = 0
INDEX_PIP = 6
INDEX_TIP = 8
OTHER_FINGERS = ((10, 12), (14, 16), (18, 20))   # (둘째 마디, 끝) — 중지·약지·새끼
HAND_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))


@dataclass
class HandPose:
    """포즈 모델(YOLO26n-pose) 결과 1개 — 손 박스 + 관절점 21개 [(x, y, 신뢰도)], 좌표 0~1.

    커서를 검지 끝으로 움직이는 데와 화면 효과, 그리고 탐지 결과 검증(_pose_fix)에 씀.
    (Detection 형식은 팀 합의 사항이라 그대로 두고 따로 전달)
    """

    box: Tuple[float, float, float, float]
    kpts: Tuple[Tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        self.box = tuple(float(v) for v in self.box)  # type: ignore[assignment]
        self.kpts = tuple((float(x), float(y), float(c)) for x, y, c in self.kpts)


def finger_ext(pose: HandPose, pip: int, tip: int, min_conf: float) -> Optional[float]:
    """손가락 펴짐 정도 = (끝~손목) / (둘째 마디~손목). 관절점이 흐릿하거나 뭉쳐 있으면 None.

    펴면 끝이 둘째 마디보다 손목에서 멀어 1.3 이상, 접으면 끝이 손바닥 쪽으로 말려 1 근처 이하.
    손 크기·거리와 상관없는 비율이라 가까이/멀리 서도 같은 기준을 쓴다.
    """
    if len(pose.kpts) <= max(pip, tip):
        return None
    wx, wy, wc = pose.kpts[WRIST]
    px, py, pc = pose.kpts[pip]
    tx, ty, tc = pose.kpts[tip]
    if min(wc, pc, tc) < min_conf:
        return None
    pip_d = math.hypot(px - wx, py - wy)
    if pip_d < 0.01:
        return None
    return math.hypot(tx - wx, ty - wy) / pip_d


def point_by_3d(world: Sequence[Tuple[float, float, float]], index_min: float,
                others_max: float) -> bool:
    """3D 관절점(MediaPipe world landmarks, 미터)으로 본 '검지만 펴진 손' 여부.

    2D 사진에서는 카메라 쪽으로 향한 검지가 짧아 보여 주먹과 구분이 안 되지만(펴짐 정도 0.66),
    깊이(z)까지 넣은 3D 거리로 재면 펴진 검지가 1.1 이상으로 나온다 (2026-12-14 실측:
    옆 검지 오인 장면 80/89 통과, 진짜 주먹 0/254 통과 — docs/experiments.md).
    """
    if len(world) <= 20:
        return False

    def ext(pip: int, tip: int) -> float:
        d = math.dist(world[pip], world[WRIST])
        return math.dist(world[tip], world[WRIST]) / d if d > 1e-6 else 0.0

    if ext(INDEX_PIP, INDEX_TIP) < index_min:
        return False
    return all(ext(p, t) <= others_max for p, t in OTHER_FINGERS)


def pose_says_point(pose: HandPose, index_min: float, others_max: float,
                    min_conf: float) -> bool:
    """관절점상 '검지만 펴진 손'(가리키기)인지. 점 하나라도 흐릿하면 False (판단 안 함)."""
    idx = finger_ext(pose, INDEX_PIP, INDEX_TIP, min_conf)
    if idx is None or idx < index_min:
        return False
    for pip, tip in OTHER_FINGERS:
        e = finger_ext(pose, pip, tip, min_conf)
        if e is None or e > others_max:
            return False
    return True


def _center_dist(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """두 박스 중심 사이 거리 (정규화 좌표)."""
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """두 박스의 겹침 정도 (Intersection over Union, 0~1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class GestureConfig:
    """제스처 해석 파라미터. configs/app.yaml 의 gesture 항목과 1:1 대응."""

    min_conf: float = 0.5            # 이보다 낮은 신뢰도 탐지는 버림
    min_hand_area: float = 0.004     # 화면 대비 손 박스 면적 — 멀리 지나가는 사람 무시
    vote_window: int = 5             # 다수결에 쓰는 최근 프레임 수
    vote_min: int = 3                # 다수결 최소 득표
    cursor_alpha: float = 0.35       # EMA 평활화 계수 (클수록 반응 빠르고 떨림 큼)
    active_region: Tuple[float, float, float, float] = (0.15, 0.10, 0.85, 0.80)
    mirror: bool = True              # 셀피 카메라 → 좌우 반전해야 손 방향과 커서 방향 일치
    click_window_s: float = 0.8      # one → fist 전환이 이 시간 안에 일어나면 클릭
    click_lookback_s: float = 0.25   # 클릭 위치 = 이만큼 전에 가리키던 곳 (손 모양 바뀌며 밀린 커서 무시)
    cursor_anchor: str = "hand"      # hand: 손을 처음 든 자리가 화면 가운데 / fixed: active_region 사용
    cursor_range: Tuple[float, float] = (0.40, 0.40)
    pose_cursor_range: Tuple[float, float] = (0.25, 0.25)  # 검지 끝으로 움직일 때 (손가락 움직임은 작으므로 더 민감)
    curl_shrink: float = 0.12        # 최근 박스 높이보다 이만큼(12%) 줄면 '손가락 접는 중' → 커서 멈춤
    curl_window_s: float = 0.35      # 위 비교에 쓰는 최근 구간
    track_lock: bool = True          # 처음 잡은 손(조작하는 사람)만 계속 따라감, 다른 손은 무시
    track_max_jump: float = 0.25     # 장면 사이 손 중심이 이보다 멀리 가면 다른 손으로 봄 (화면 비율)
    click_min_shrink: float = 0.15   # 클릭 조건: 주먹 박스 높이가 가리킬 때보다 15% 이상 작아야 함 (0 = 끔)
    #   검지를 카메라 쪽으로 눕혀 가리키면 모델이 주먹으로 착각하기도 하는데, 그때는 박스 크기가 그대로라 걸러짐  # hand 모드: 카메라 화면의 이 폭·높이 = 화면 전체
    use_pose_tip: bool = True        # 포즈 모델이 있으면 검지 끝(8번 점)으로 커서 이동
    pose_kpt_conf: float = 0.5       # 검지 끝 점 신뢰도가 이보다 낮으면 박스로 대신
    pose_match_iou: float = 0.3      # 포즈 손 박스와 탐지 손 박스가 이만큼 겹쳐야 같은 손
    pose_curl_ratio: float = 0.0     # 검지 끝~손목 거리 < 둘째 마디~손목 거리 × 이 값 → 접는 중 (0 = 끔:
    #                                  카메라 쪽으로 가리키면 손가락이 짧아 보여 계속 멈춰 버림)
    pose_curl_drop: float = 0.15     # 검지 펴짐 정도(위 두 거리의 비)가 최근 최대보다 이만큼 줄면 접는 중 (0 = 끔)
    click_pose_drop: float = 0.25    # 박스가 덜 줄어도, 관절점 펴짐 정도가 가리킬 때보다 이만큼 줄면 '정말 쥠' (0 = 끔)
    pose_fix_point: bool = True      # 탐지 모델이 주먹 등으로 봐도 관절점상 검지만 펴졌으면 '가리키기'로 고침
    pose_fix_from: Tuple[str, ...] = ("fist", "grabbing", "grip", "like", "dislike")
    pose_point_index_min: float = 1.3   # 검지 펴짐 정도가 이 이상이고
    pose_point_others_max: float = 1.1  # 중지·약지·새끼는 모두 이 이하(접힘)일 때만 고침
    curl_freeze_max_s: float = 0.5   # 관절점 때문에 멈춘 커서는 손동작이 계속 '가리키기'면 이 시간 뒤 다시 움직임
    click_dwell_s: float = 0.2       # 클릭 위치 = 커서가 이 시간 이상 머물렀던 마지막 자리 (버튼을 겨누던 곳)
    click_dwell_radius: float = 0.04  # '머물렀다' = 이 거리(화면 비율) 안에서만 움직임
    click_dwell_search_s: float = 1.5  # 머문 자리를 찾는 범위 (멈춘 시각부터 거꾸로)
    tip_max_jump: float = 0.08       # 검지 끝이 한 장면 사이 이보다 멀리 뛰면 그 장면은 커서에 안 씀 (0 = 끔)
    click_freeze_lookback_s: float = 0.1  # 클릭 위치 = 커서가 멈추기 시작한 때보다 이만큼 전 위치
    swipe_window_s: float = 0.45     # 스와이프 판정 구간
    swipe_min_dx: float = 0.18       # 구간 내 손바닥 중심 x 이동량 (정규화)
    swipe_max_dy: float = 0.12       # 세로 흔들림 허용치
    hold_s: float = 0.7              # like/dislike/peace 를 이만큼 유지해야 명령
    hold_min_conf: float = 0.5       # 유지형 명령 손동작의 신뢰도가 이보다 낮은 장면은 유지 시간 초기화
    hold_ambig_margin: float = 0.2   # 같은 손에 다른 이름 박스가 (신뢰도 - 이 값) 이상이면 '애매' → 초기화
    cooldown_s: float = 0.9          # 명령 직후 재발생 차단 시간
    lost_after_s: float = 1.0        # 손이 안 보인 지 이 시간이 지나면 hand_lost
    same_hand_iou: float = 0.5       # 이만큼 겹치는 박스는 같은 손으로 보고 신뢰도 높은 쪽 선택
    # 제스처 클래스 → 역할 (모델 클래스 이름이 달라도 여기서 맞춤)
    pointer_labels: Tuple[str, ...] = ("one", "point")
    grab_labels: Tuple[str, ...] = ("fist", "grabbing", "grip")
    swipe_labels: Tuple[str, ...] = ("palm", "stop")
    wave_enabled: bool = True        # 손을 좌우로 흔들기 = 다음 페이지 (손 모양 상관없음 — 흔들면 모델이 손바닥으로 못 봄)
    wave_window_s: float = 1.0       # 이 시간 안에
    wave_min_amp: float = 0.10       # 한 번 움직일 때 이만큼(카메라 폭 비율) 이상 가고
    wave_reversals: int = 2          # 방향이 이만큼 바뀌면 흔들기 (오른→왼→오른 = 2번)
    wave_gap_s: float = 0.25         # 흔들 때 흐려져 손이 잠깐 안 잡혀도 이어서 판정
    swipe_gap_s: float = 0.2         # 손바닥이 이 시간 이내로 잠깐 다른 이름으로 보여도 쓸기 궤적 유지 (움직이면 흐려짐)
    hold_commands: dict = field(default_factory=lambda: {
        "like": "confirm",
        "dislike": "back",
        "peace": "home",
    })


@dataclass
class KioskEvent:
    """웹 화면으로 보내는 이벤트. to_dict() 결과가 WebSocket JSON 이 됨."""

    type: str                       # cursor / click / swipe / confirm / back / home / hand_lost
    x: Optional[float] = None
    y: Optional[float] = None
    direction: Optional[str] = None  # swipe: left / right
    gesture: Optional[str] = None
    conf: Optional[float] = None
    progress: Optional[float] = None  # 유지형 명령 진행률 0~1 (화면 게이지용)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class GestureInterpreter:
    """프레임 단위 탐지 결과를 받아 키오스크 이벤트 목록을 돌려준다."""

    def __init__(self, cfg: Optional[GestureConfig] = None) -> None:
        self.cfg = cfg or GestureConfig()
        self._votes: Deque[str] = deque(maxlen=self.cfg.vote_window)
        self._cursor: Optional[Tuple[float, float]] = None
        self._palm_track: Deque[Tuple[float, float, float]] = deque()  # (t, x, y)
        self._last_pointer_t: Optional[float] = None
        self._anchor: Optional[Tuple[float, float]] = None      # 손을 처음 든 자리 (카메라 좌표)
        self._cursor_hist: Deque[Tuple[float, float, float]] = deque(maxlen=60)  # (t, x, y)
        self._hold_label: Optional[str] = None
        self._rival_conf: float = 0.0     # 같은 손에 겹친 '다른 이름' 박스 중 최고 신뢰도
        self._hold_start: float = 0.0
        self._cooldown_until: float = 0.0
        self._wave_track: Deque[Tuple[float, float, float]] = deque(maxlen=90)  # (t, x, y) 흔들기 판정용
        self._last_seen_t: Optional[float] = None
        self._lost_sent = True
        self.stable_gesture: Optional[str] = None
        self._poses: List[HandPose] = []
        self._offset: Optional[Tuple[float, float]] = None   # 기준점에서 얼마나 떨어졌는지 (범위 단위)
        self._heights: Deque[Tuple[float, float]] = deque(maxlen=30)
        self._pointer_heights: Deque[Tuple[float, float]] = deque(maxlen=60)  # 가리키던 때 박스 높이 기록
        self.cursor_source = "box"
        self._last_tip: Optional[Tuple[str, float, float]] = None   # 직전 커서 기준점 (출처, x, y)
        self._freeze_t: Optional[float] = None   # 가리키다가 커서를 멈춘 시각 (클릭 위치 기준)
        self._ext_hist: Deque[Tuple[float, float]] = deque(maxlen=30)  # (t, 검지 펴짐 정도)
        self._pointer_ext: Deque[Tuple[float, float]] = deque(maxlen=60)  # 가리키던 때 펴짐 정도
        self._ext_dropping = False   # 이번 장면에도 펴짐 정도가 계속 줄고 있나 (= 진짜로 접는 중)
        self._click_ref_t: Optional[float] = None   # 클릭할 위치의 시각 (= 접기 시작 직전)
        self.active_box: Optional[Tuple[float, float, float, float]] = None  # 지금 따라가는 손 (화면 표시용)
        self._lock_box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # 커서를 무엇으로 움직였는지: finger(검지 끝) / box(손 박스)

    # ------------------------------------------------------------------ 공개 API
    def update(self, detections: List[Detection], t: float,
               poses: Optional[List[HandPose]] = None) -> List[KioskEvent]:
        """t: 현재 시각(초, 단조 증가). poses: 포즈 모델 결과(없으면 박스로 커서).
        반환: 이번 프레임에 발생한 이벤트들."""
        events: List[KioskEvent] = []
        self._poses = poses or []
        hand = self.select_active_hand(detections, t)
        self.active_box = hand.box if hand is not None else None

        # 좌우 흔들기: 손 모양·다수결과 상관없이 손 위치만 봄 (no_gesture·흐린 장면 포함)
        if self._check_wave(detections, t) and t >= self._cooldown_until:
            self._start_cooldown(t)
            self._palm_track.clear()
            self._hold_label = None
            events.append(KioskEvent("swipe", direction="left", gesture="wave"))
            return events

        if hand is None:
            self._votes.append("none")
            self._palm_track.clear()
            self._hold_label = None
            if (self._last_seen_t is not None and not self._lost_sent
                    and t - self._last_seen_t >= self.cfg.lost_after_s):
                self._lost_sent = True
                self._cursor = None
                self._anchor = None          # 손을 다시 들면 그 자리가 새 기준점
                self._cursor_hist.clear()
                self._heights.clear()
                self._pointer_heights.clear()
                self._pointer_ext.clear()
                self._last_tip = None
                self._freeze_t = None
                self._ext_hist.clear()
                self.stable_gesture = None
                events.append(KioskEvent("hand_lost"))
            return events

        self._last_seen_t = t
        self._lost_sent = False
        hand = self._pose_fix(hand)
        self._votes.append(hand.label)
        gesture = self._vote()
        prev = self.stable_gesture
        self.stable_gesture = gesture

        # 커서: 포인터 제스처일 때만 움직임.
        # 다수결(gesture)은 아직 'one' 이어도 이번 장면(hand.label)이 다른 모양이면
        # = 손 모양을 바꾸는 중 → 커서를 멈춘다 (주먹 쥐는 동안 박스가 바뀌며 커서가 밀리는 것 방지)
        if hand.label in self.cfg.pointer_labels:
            self._pointer_heights.append((t, hand.box[3] - hand.box[1]))
            ext = self._ext_of(hand)
            if ext is not None:
                self._pointer_ext.append((t, ext))
        if gesture in self.cfg.pointer_labels:
            self._last_pointer_t = t
            # 커서를 멈추는 경우 (주먹 쥐는 중 → 클릭할 곳이 밀리지 않게)
            #   ① 이번 장면이 이미 다른 모양  ② 박스 높이가 갑자기 줄어듦
            #   ③ 관절점상 검지가 접힘        ④ 검지 끝 좌표가 한 장면 만에 크게 튐
            # ②는 매 장면 높이 기록이 필요해서 항상 먼저 계산한다
            curling = self._curling(hand, t)
            moved = None
            onset_t = None
            if hand.label in self.cfg.pointer_labels and not curling:
                finger_block = self._finger_curled(hand, t)
                if finger_block:
                    # 펴짐 정도가 최대(±0.02)였던 마지막 때 = 손가락을 접기 시작하기 직전
                    top = max(e for _, e in self._ext_hist)
                    onset_t = max(ht for ht, e in self._ext_hist if e >= top - 0.02)
                if (finger_block and not self._ext_dropping and self._freeze_t is not None
                        and t - self._freeze_t > self.cfg.curl_freeze_max_s):
                    # 오래 멈춰 있고 손가락도 더 접히지 않는데 모델은 계속 가리키기
                    # → 관절점 판정이 틀린 것 (앞으로 가리킨 손 등). 계속 접히는 중이면 그대로 멈춤
                    finger_block = False
                    self._ext_hist.clear()
                if not finger_block:
                    moved = self._update_cursor(hand)
            if moved is None:
                if self._freeze_t is None and self._cursor is not None:
                    self._freeze_t = t
                    ref = t - self.cfg.click_freeze_lookback_s
                    self._click_ref_t = min(ref, onset_t) if onset_t is not None else ref
            else:
                self._freeze_t = None
                cx, cy = moved
                self._cursor_hist.append((t, cx, cy))
                events.append(KioskEvent("cursor", x=cx, y=cy, gesture=gesture,
                                         conf=round(hand.conf, 3)))
        elif gesture not in self.cfg.grab_labels:
            self._freeze_t = None

        if t < self._cooldown_until:
            return events

        # 클릭: 직전까지 포인터였다가 주먹으로 바뀌면
        if (gesture in self.cfg.grab_labels and prev in self.cfg.pointer_labels
                and self._last_pointer_t is not None
                and t - self._last_pointer_t <= self.cfg.click_window_s
                and self._cursor is not None and self._really_closed(hand, t)):
            # 1순위: 손가락을 접기 시작하기 직전 위치 (관절점 펴짐 정도가 가장 컸던 때,
            #        관절점이 없으면 커서가 멈추기 시작한 순간보다 조금 전)
            # 2순위: 멈춤이 없었으면 커서가 잠깐 머물던 마지막 자리 → 그것도 없으면 조금 전 위치
            # (머문 자리를 1순위로 하면, 글자 위에 머물렀다가 버튼으로 옮겨 바로 쥐었을 때
            #  예전 자리인 글자를 눌러 버림 — 2026-12-10 녹화)
            if self._freeze_t is not None and self._click_ref_t is not None:
                cx, cy = self._point_at(self._click_ref_t)
            else:
                dwell = self._dwell_point(t)
                cx, cy = dwell if dwell is not None else self._click_point(t)
            self._freeze_t = None
            events.append(KioskEvent("click", x=cx, y=cy, gesture=gesture))
            self._start_cooldown(t)
            return events

        # 스와이프: 손바닥 중심의 가로 이동
        swipe = self._check_swipe(hand, gesture, t)
        if swipe:
            events.append(KioskEvent("swipe", direction=swipe, gesture=gesture))
            self._start_cooldown(t)
            return events

        # 유지형 명령
        hold_evt = self._check_hold(gesture, t, hand)
        if hold_evt:
            events.append(hold_evt)
        return events

    def select_active_hand(self, detections: List[Detection],
                           t: Optional[float] = None) -> Optional[Detection]:
        """조작하는 사람의 손 1개 고르기.

        1) 신뢰도·크기 조건을 통과한 손만 (멀리 지나가는 사람의 작은 손 제외)
        2) 잠금(track_lock): 이미 따라가는 손이 있으면 **직전 위치 근처의 손만** 고른다.
           뒤에 다른 사람 손이 더 크게 잡혀도 커서가 넘어가지 않음. 조작하던 손이 lost_after_s 동안
           안 보이면(손을 내림) 잠금을 풀고 새로 잡는다 — 이때는 ☝️ 검지를 든 손 우선, 없으면 가장 큰 손.
        3) 같은 손에 클래스만 다른 박스가 겹쳐 나오는 경우(예: palm 0.45 + like 0.44, 손 모양이 바뀌는 순간)는
           그 손과 많이 겹치는(IoU ≥ same_hand_iou) 박스 중 신뢰도가 가장 높은 것을 고른다 (라벨 깜빡임 방지).
        """
        cands = [d for d in detections
                 if d.conf >= self.cfg.min_conf and d.area >= self.cfg.min_hand_area
                 and d.label != "no_gesture"]
        if not cands:
            return None
        # 마지막으로 내 손을 본 지 lost_after_s 가 안 지났으면 잠금 유지 (한두 장면 놓쳐도 다른 손으로 안 넘어감)
        locked = (self.cfg.track_lock and t is not None and self._last_seen_t is not None
                  and t - self._last_seen_t < self.cfg.lost_after_s)
        if locked:
            prev = self._lock_box
            near = [d for d in cands if _center_dist(d.box, prev) <= self.cfg.track_max_jump
                    or iou(d.box, prev) > 0]
            if not near:
                return None          # 내 손이 잠깐 안 보임 → 다른 사람 손으로 넘어가지 않고 기다림
            anchor = min(near, key=lambda d: _center_dist(d.box, prev))
        else:
            # 새로 잡을 때는 ☝️ 검지를 든 손 우선 (키오스크를 쓰려는 사람은 검지를 들고 시작) → 없으면 가장 큰 손
            pointers = [d for d in cands if d.label in self.cfg.pointer_labels]
            anchor = max(pointers or cands, key=lambda d: d.area)
        same_hand = [d for d in cands if iou(d.box, anchor.box) >= self.cfg.same_hand_iou]
        hand = max(same_hand, key=lambda d: d.conf)
        self._rival_conf = max((d.conf for d in same_hand if d.label != hand.label), default=0.0)
        self._lock_box = hand.box
        return hand

    # ------------------------------------------------------------------ 내부 로직
    def _vote(self) -> Optional[str]:
        label, count = Counter(self._votes).most_common(1)[0]
        if label == "none" or count < min(self.cfg.vote_min, len(self._votes)):
            return self.stable_gesture if label != "none" else None
        return label

    def to_screen(self, x: float, y: float) -> Tuple[float, float]:
        """카메라 정규화 좌표 → 화면 정규화 좌표 (활성 영역 확대 + 좌우 반전)."""
        ax1, ay1, ax2, ay2 = self.cfg.active_region
        sx = (x - ax1) / (ax2 - ax1)
        sy = (y - ay1) / (ay2 - ay1)
        if self.cfg.mirror:
            sx = 1.0 - sx
        return (min(1.0, max(0.0, sx)), min(1.0, max(0.0, sy)))

    def _click_point(self, t: float) -> Tuple[float, float]:
        """클릭 위치 = click_lookback_s 전에 가리키던 곳 (손을 쥐기 시작하기 전)."""
        return self._point_at(t - self.cfg.click_lookback_s)

    def _dwell_point(self, end_t: float) -> Optional[Tuple[float, float]]:
        """end_t 이전 click_dwell_search_s 안에서, 커서가 click_dwell_s 이상
        click_dwell_radius 안에 머물렀던 가장 최근 자리. 없으면 None."""
        c = self.cfg
        if c.click_dwell_s <= 0:
            return None
        hist = [h for h in self._cursor_hist if end_t - c.click_dwell_search_s <= h[0] <= end_t]
        for i in range(len(hist) - 1, -1, -1):      # 최근 것부터
            ti, xi, yi = hist[i]
            if min(xi, yi) < 0.01 or max(xi, yi) > 0.99:
                continue   # 화면 끝에 붙어 '멈춘' 것은 겨눈 게 아님 (손은 계속 움직이는 중)
            j, ok = i, True
            # ti 기준 click_dwell_s 전까지의 점들이 모두 반경 안인가
            while j > 0 and ti - hist[j - 1][0] <= c.click_dwell_s:
                j -= 1
                if math.hypot(hist[j][1] - xi, hist[j][2] - yi) > c.click_dwell_radius:
                    ok = False
                    break
            # 구간이 기록으로 다 채워졌는지 (더 오래된 점이 있거나, 첫 점부터 충분히 길게)
            if ok and (j > 0 or ti - hist[0][0] >= c.click_dwell_s):
                return (xi, yi)
        return None

    def _point_at(self, target_t: float) -> Tuple[float, float]:
        """target_t 시각(또는 그 직전)의 커서 위치. 기록이 모두 그 뒤면 가장 오래된 위치."""
        point = self._cursor
        for ht, hx, hy in self._cursor_hist:   # 오래된 것부터
            if ht <= target_t:
                point = (hx, hy)
            else:
                break
        if point is self._cursor and self._cursor_hist:
            # 기록이 모두 target_t 이후면(아주 짧게 가리킨 경우) 가장 오래된 위치
            point = (self._cursor_hist[0][1], self._cursor_hist[0][2])
        return point  # type: ignore[return-value]

    def to_screen_anchored(self, x: float, y: float,
                           rng: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
        """손을 처음 든 자리(anchor)를 화면 가운데로, 그 주변 rng 범위를 화면 전체로.

        작은 손동작으로도 화면 끝까지 닿고, 손이 카메라 어디에 있든 쓸 수 있다.
        """
        if self._anchor is None:
            self._anchor = (x, y)
        ax, ay = self._anchor
        rw, rh = rng or self.cfg.cursor_range
        ox, oy = (x - ax) / rw, (y - ay) / rh      # 기준점에서 떨어진 정도 (범위 단위)
        # 화면 끝을 넘어가면 기준점을 같이 밀어 줌 (마우스를 화면 끝에서 더 밀 때처럼)
        # → 손이 처음 든 자리보다 많이 내려가도, 다시 올리는 즉시 커서가 따라 올라옴 (끝에 붙어 있지 않음)
        if abs(ox) > 0.5:
            ax = x - math.copysign(0.5, ox) * rw
            ox = math.copysign(0.5, ox)
        if abs(oy) > 0.5:
            ay = y - math.copysign(0.5, oy) * rh
            oy = math.copysign(0.5, oy)
        self._anchor = (ax, ay)
        self._offset = (ox, oy)
        sx, sy = 0.5 + ox, 0.5 + oy
        if self.cfg.mirror:
            sx = 1.0 - sx
        return (min(1.0, max(0.0, sx)), min(1.0, max(0.0, sy)))

    def _really_closed(self, hand: Detection, t: float) -> bool:
        """정말 손을 쥐었는지: 지금 박스 높이가 직전에 가리키던 때(click_window_s 안)보다 충분히 작은가.

        세운 검지를 접어 주먹을 쥐면 박스 위쪽이 내려와 높이가 25~40% 줄어든다.
        검지를 카메라 쪽으로 눕혀 가리킬 때 모델이 '주먹'으로 착각하면 손 모양은 그대로라 높이도 그대로 → 클릭 아님.
        """
        if self.cfg.click_min_shrink <= 0:
            return True
        recent = [h for ht, h in self._pointer_heights if t - ht <= self.cfg.click_window_s + 0.5]
        if not recent:
            return True    # 비교할 기록이 없으면 예전처럼 클릭 허용
        h = hand.box[3] - hand.box[1]
        if h <= (1.0 - self.cfg.click_min_shrink) * max(recent):
            return True
        # 박스로는 덜 줄었어도(카메라 쪽으로 가리키다 쥔 손 등) 관절점상 검지가 확실히 접혔으면 클릭
        # (2026-12-10 녹화: '누르기'로 인식됐는데 박스가 덜 줄어 클릭이 계속 무시됨)
        if self.cfg.click_pose_drop > 0:
            ext = self._ext_of(hand)
            pe = [e for et, e in self._pointer_ext if t - et <= self.cfg.click_window_s + 0.5]
            if ext is not None and pe:
                return ext <= (1.0 - self.cfg.click_pose_drop) * max(pe)
        return False

    def _pose_fix(self, hand: Detection) -> Detection:
        """탐지 모델이 '주먹'(또는 엄지 위·아래)이라고 해도 관절점상 검지만 펴졌으면 '가리키기'로 고친다.

        옆으로 세운 검지를 탐지 모델이 주먹으로 자주 착각함 (2026-12-14 실사용 비교: YOLO26n 은
        옆 검지 장면의 30% 를 오답, 대부분 fist) → 가리키는데 클릭되는 오발동.
        손동작 판정은 여전히 탐지 모델이 하고, 관절점은 이 한 경우만 바로잡는 검증용.
        진짜로 주먹을 쥐면 검지 펴짐 정도가 1 근처로 떨어지므로 고치지 않는다.
        """
        c = self.cfg
        if not c.pose_fix_point or hand.label not in c.pose_fix_from or not c.pointer_labels:
            return hand
        pose = self._pose_of(hand)
        if pose is None or not pose_says_point(pose, c.pose_point_index_min,
                                               c.pose_point_others_max, c.pose_kpt_conf):
            return hand
        return Detection(c.pointer_labels[0], hand.conf, hand.box)

    def _ext_of(self, hand: Detection) -> Optional[float]:
        """검지 펴짐 정도 = (끝~손목) / (둘째 마디~손목). 관절점이 없거나 흐릿하면 None."""
        pose = self._pose_of(hand)
        if pose is None:
            return None
        return finger_ext(pose, INDEX_PIP, INDEX_TIP, self.cfg.pose_kpt_conf)

    def _curling(self, hand: Detection, t: float) -> bool:
        """검지를 접는 중인지: 박스 높이가 최근 최대보다 curl_shrink 이상 줄었으면 True.

        주먹을 쥐기 시작하면 아직 'one' 으로 보이는 동안에도 박스 위쪽이 내려와 커서가 아래로 밀린다.
        그 순간부터 커서를 멈추면 클릭할 곳이 흔들리지 않는다.
        """
        h = hand.box[3] - hand.box[1]
        while self._heights and t - self._heights[0][0] > self.cfg.curl_window_s:
            self._heights.popleft()
        self._heights.append((t, h))
        recent_max = max(hh for _, hh in self._heights)
        return h < (1.0 - self.cfg.curl_shrink) * recent_max

    def _pose_of(self, hand: Detection) -> Optional[HandPose]:
        """이 손과 가장 많이 겹치는 포즈 결과. 충분히 안 겹치면 None."""
        if not self.cfg.use_pose_tip or not self._poses:
            return None
        best = max(self._poses, key=lambda p: iou(p.box, hand.box))
        if iou(best.box, hand.box) < self.cfg.pose_match_iou or len(best.kpts) <= INDEX_TIP:
            return None
        return best

    def _finger_curled(self, hand: Detection, t: float) -> bool:
        """관절점으로 본 '검지를 접는 중' 여부.

        검지를 펴면 끝(8번)이 둘째 마디(6번)보다 손목(0번)에서 멀고,
        주먹을 쥐기 시작하면 끝이 손바닥 쪽으로 말려 들어와 손목에 더 가까워진다.
        펴짐 정도 = (끝~손목) / (둘째 마디~손목). 손 크기·거리와 상관없는 비율이다.
          · 펴짐 정도 < pose_curl_ratio            → 이미 반쯤 접힘
          · 최근 최대보다 pose_curl_drop 이상 감소 → 접기 시작함 (더 일찍 잡음)
        손동작 모델이 아직 'one' 이라고 해도 이 순간부터 커서를 멈춘다.
        """
        if self.cfg.pose_curl_ratio <= 0 and self.cfg.pose_curl_drop <= 0:
            return False
        ext = self._ext_of(hand)
        if ext is None:
            return False
        prev_min = min((e for _, e in self._ext_hist), default=None)
        self._ext_dropping = prev_min is not None and ext < prev_min - 0.02
        while self._ext_hist and t - self._ext_hist[0][0] > self.cfg.curl_window_s:
            self._ext_hist.popleft()
        self._ext_hist.append((t, ext))
        if ext < self.cfg.pose_curl_ratio:
            return True
        recent_max = max(e for _, e in self._ext_hist)
        return self.cfg.pose_curl_drop > 0 and ext < (1.0 - self.cfg.pose_curl_drop) * recent_max

    def fingertip(self, hand: Detection) -> Optional[Tuple[float, float]]:
        """이 손과 겹치는 포즈 결과의 검지 끝 좌표. 없거나 흐릿하면 None."""
        best = self._pose_of(hand)
        if best is None:
            return None
        x, y, c = best.kpts[INDEX_TIP]
        return (x, y) if c >= self.cfg.pose_kpt_conf else None

    def _update_cursor(self, hand: Detection) -> Optional[Tuple[float, float]]:
        """커서를 한 장면만큼 옮긴다. 기준점이 갑자기 튄 장면이면 옮기지 않고 None."""
        x1, y1, x2, y2 = hand.box
        # 박스만 있을 때: 검지 끝은 박스 위쪽에 있으므로 위쪽 20% 지점을 포인터로 사용
        box_tip = ((x1 + x2) / 2, y1 + 0.2 * (y2 - y1))
        finger = self.fingertip(hand)
        tip = finger or box_tip
        source = "finger" if finger else "box"
        # 튐 방지: 같은 출처끼리 한 장면 만에 tip_max_jump 이상 움직이면 이번 장면은 건너뜀
        # (진짜로 빨리 움직인 거라면 다음 장면부터는 가까우므로 바로 따라감)
        last, self._last_tip = self._last_tip, (source, tip[0], tip[1])
        if (self.cfg.tip_max_jump > 0 and last is not None and last[0] == source
                and math.hypot(tip[0] - last[1], tip[1] - last[2]) > self.cfg.tip_max_jump):
            return None
        rng = self.cfg.pose_cursor_range if source == "finger" else self.cfg.cursor_range
        # 박스 ↔ 검지 끝으로 기준이 바뀌는 순간(감도도 다름) 커서가 튀지 않게:
        # 직전 '기준점에서 떨어진 정도'가 그대로 유지되도록 기준점을 다시 잡음
        if self._anchor is not None and source != self.cursor_source and self._offset is not None:
            ox, oy = self._offset
            self._anchor = (tip[0] - ox * rng[0], tip[1] - oy * rng[1])
        self.cursor_source = source
        if self.cfg.cursor_anchor == "hand":
            target = self.to_screen_anchored(*tip, rng=rng)
        else:
            target = self.to_screen(*tip)
        if self._cursor is None:
            self._cursor = target
        else:
            a = self.cfg.cursor_alpha
            self._cursor = (a * target[0] + (1 - a) * self._cursor[0],
                            a * target[1] + (1 - a) * self._cursor[1])
        return (round(self._cursor[0], 4), round(self._cursor[1], 4))

    def _check_swipe(self, hand: Detection, gesture: Optional[str], t: float) -> Optional[str]:
        # 다수결 결과 또는 이번 장면 탐지 이름 중 하나라도 손바닥이면 궤적에 넣음
        # (손을 빠르게 쓸면 흔들려서 다수결이 손바닥으로 굳기 전에 끝나 버림 — 2026-12-13 "넘기기가 잘 안 됨")
        if gesture not in self.cfg.swipe_labels and hand.label not in self.cfg.swipe_labels:
            if self._palm_track and t - self._palm_track[-1][0] > self.cfg.swipe_gap_s:
                self._palm_track.clear()
            return None     # 잠깐 다른 이름으로 보인 장면은 건너뛰고 궤적은 유지
        cx, cy = hand.center
        self._palm_track.append((t, cx, cy))
        while self._palm_track and t - self._palm_track[0][0] > self.cfg.swipe_window_s:
            self._palm_track.popleft()
        if len(self._palm_track) < 3:
            return None
        xs = [p[1] for p in self._palm_track]
        ys = [p[2] for p in self._palm_track]
        dx = xs[-1] - xs[0]
        if abs(dx) >= self.cfg.swipe_min_dx and max(ys) - min(ys) <= self.cfg.swipe_max_dy:
            self._palm_track.clear()
            # 반환값 = 사용자가 보는 화면 기준으로 손이 움직인 방향.
            # 셀피 카메라 원본에서 x 감소(dx<0) = 사용자 기준 오른쪽 이동 (거울 반전)
            moved_right_on_screen = (dx < 0) if self.cfg.mirror else (dx > 0)
            # 화면(web/app.js)에서는 left = 다음 페이지, right = 이전 페이지 (스마트폰과 동일)
            return "right" if moved_right_on_screen else "left"
        return None

    def _check_wave(self, detections: List[Detection], t: float) -> bool:
        """손을 좌우로 흔들었나 (방향이 wave_reversals 번 이상 바뀜).

        흔드는 손은 흐려져서 모델이 손바닥·가리키기·no_gesture 를 오가므로(2026-12-13 녹화)
        이름은 보지 않고 위치만 본다. 커서를 옮기는 손은 한 방향으로 가거나 천천히 움직여서
        1초 안에 크게 두 번 꺾이는 일은 드묾.
        """
        c = self.cfg
        if not c.wave_enabled:
            return False
        cands = [d for d in detections if d.conf >= c.min_conf and d.area >= c.min_hand_area]
        if not cands:   # 손동작 모델이 못 찾은 손(옆으로 세운 손)은 관절 모델이 찾은 손 위치로
            cands = [Detection("hand", 1.0, p.box) for p in self._poses
                     if Detection("hand", 1.0, p.box).area >= c.min_hand_area]
        while self._wave_track and t - self._wave_track[0][0] > c.wave_window_s:
            self._wave_track.popleft()
        if not cands:
            if self._wave_track and t - self._wave_track[-1][0] > c.wave_gap_s:
                self._wave_track.clear()
            return False
        if self._wave_track:   # 직전 위치와 가장 가까운 손 (여러 손이 있을 때)
            _, lx, ly = self._wave_track[-1]
            d = min(cands, key=lambda d: (d.center[0] - lx) ** 2 + (d.center[1] - ly) ** 2)
        else:
            d = max(cands, key=lambda d: d.area)
        cx, cy = d.center
        self._wave_track.append((t, cx, cy))
        ref, direction, rev = self._wave_track[0][1], 0, 0
        for _, x, _ in list(self._wave_track)[1:]:
            if direction == 0:
                if abs(x - ref) >= c.wave_min_amp:
                    direction, ref = (1 if x > ref else -1), x
            elif direction == 1:
                if x > ref:
                    ref = x
                elif ref - x >= c.wave_min_amp:
                    direction, ref, rev = -1, x, rev + 1
            else:
                if x < ref:
                    ref = x
                elif x - ref >= c.wave_min_amp:
                    direction, ref, rev = 1, x, rev + 1
        if rev >= c.wave_reversals:
            self._wave_track.clear()
            return True
        return False

    def _hold_frame_ok(self, gesture: str, hand: Optional[Detection]) -> bool:
        """이번 장면이 유지형 명령(확인·이전·처음으로)으로 '확실한' 장면인가.

        잘못 눌리면 화면이 바뀌어 버리므로, 아래 중 하나라도 해당하면 유지 시간을 처음부터 다시 잰다.
        - 이번 장면의 실제 탐지 이름이 다름 (다수결로만 이어지고 있는 경우)
        - 신뢰도가 hold_min_conf 미만
        - 같은 손에 다른 이름 박스가 비슷한 신뢰도로 겹침 (예: 옆으로 든 검지가 가리키기 0.70 / 싫어요 0.62)
        """
        if hand is None or hand.label != gesture:
            return False
        if hand.conf < self.cfg.hold_min_conf:
            return False
        return self._rival_conf < hand.conf - self.cfg.hold_ambig_margin

    def _check_hold(self, gesture: Optional[str], t: float,
                    hand: Optional[Detection] = None) -> Optional[KioskEvent]:
        cmd = self.cfg.hold_commands.get(gesture or "")
        if cmd is None:
            self._hold_label = None
            return None
        if not self._hold_frame_ok(gesture, hand):
            self._hold_label = None      # 애매한 장면 → 유지 시간 초기화, 진행 표시도 안 함
            return None
        if self._hold_label != gesture:
            self._hold_label = gesture
            self._hold_start = t
        progress = (t - self._hold_start) / self.cfg.hold_s
        if progress >= 1.0:
            self._hold_label = None
            self._start_cooldown(t)
            return KioskEvent(cmd, gesture=gesture, progress=1.0)
        return KioskEvent("hold", gesture=gesture, progress=round(progress, 3))

    def _start_cooldown(self, t: float) -> None:
        self._cooldown_until = t + self.cfg.cooldown_s
        self._palm_track.clear()
        self._hold_label = None
