"""gestures.py 단위 테스트 — 카메라·모델 없이 제스처 → 명령 변환 규칙을 검증."""

import pytest

from kiosk.gestures import Detection, GestureConfig, GestureInterpreter

FPS = 30
DT = 1 / FPS


def hand(label, cx=0.5, cy=0.5, size=0.2, conf=0.9):
    h = size / 2
    return Detection(label, conf, (cx - h, cy - h, cx + h, cy + h))


def feed(gi, frames, t0=0.0):
    """frames: [[Detection...], ...] → (모든 이벤트, 마지막 시각)"""
    events = []
    t = t0
    for dets in frames:
        events += gi.update(dets, t)
        t += DT
    return events, t


def types(events):
    return [e.type for e in events]


def test_작은손과_낮은신뢰도는_무시():
    gi = GestureInterpreter()
    assert gi.select_active_hand([hand("one", size=0.02)]) is None
    assert gi.select_active_hand([hand("one", conf=0.2)]) is None
    big = hand("one", size=0.3)
    assert gi.select_active_hand([hand("palm", size=0.15), big]) is big


def test_no_gesture_클래스는_무시():
    gi = GestureInterpreter()
    assert gi.select_active_hand([hand("no_gesture", size=0.3)]) is None


def test_포인터_제스처가_커서를_만든다():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("one", cx=0.5, cy=0.5)]] * 5)
    cur = [e for e in ev if e.type == "cursor"]
    assert cur, "커서 이벤트가 있어야 함"
    assert 0.0 <= cur[-1].x <= 1.0 and 0.0 <= cur[-1].y <= 1.0


def test_좌우반전_매핑():
    gi = GestureInterpreter(GestureConfig(mirror=True, active_region=(0, 0, 1, 1)))
    assert gi.to_screen(0.2, 0.5)[0] == 0.8   # 카메라 왼쪽 = 사용자 화면 오른쪽
    gi2 = GestureInterpreter(GestureConfig(mirror=False, active_region=(0, 0, 1, 1)))
    assert gi2.to_screen(0.2, 0.5)[0] == 0.2


def test_활성영역_밖은_가장자리로_고정():
    gi = GestureInterpreter(GestureConfig(mirror=False))
    assert gi.to_screen(0.0, 0.0) == (0.0, 0.0)
    assert gi.to_screen(1.0, 1.0) == (1.0, 1.0)


def test_순간_오탐은_다수결로_무시():
    gi = GestureInterpreter()
    frames = [[hand("one")]] * 6 + [[hand("like")]] + [[hand("one")]] * 3
    feed(gi, frames)
    assert gi.stable_gesture == "one"


def test_가리키다_주먹이면_클릭():
    gi = GestureInterpreter()
    # 검지를 접으면 손 박스가 작아짐 (0.20 → 0.16, 20% 감소)
    ev, _ = feed(gi, [[hand("one")]] * 8 + [[hand("fist", size=0.16)]] * 4)
    assert "click" in types(ev)


def test_박스_크기가_그대로인_주먹은_클릭_아님():
    """검지를 카메라 쪽으로 눕혀 가리키면 모델이 주먹으로 착각하기도 함 → 손 모양은 그대로라 박스 크기도 그대로."""
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("one")]] * 8 + [[hand("fist")]] * 6)
    assert "click" not in types(ev)


def test_크기_조건을_끄면_예전처럼_클릭():
    gi = GestureInterpreter(GestureConfig(click_min_shrink=0))
    ev, _ = feed(gi, [[hand("one")]] * 8 + [[hand("fist")]] * 4)
    assert "click" in types(ev)


def test_포인터없이_주먹만이면_클릭_아님():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("fist")]] * 15)
    assert "click" not in types(ev)


def test_손바닥_좌우이동은_스와이프():
    gi = GestureInterpreter()
    # 카메라 기준 x 0.7 → 0.3 (dx<0) = 사용자 화면 기준 오른쪽 이동 (mirror)
    xs = [0.7 - 0.04 * i for i in range(11)]
    ev, _ = feed(gi, [[hand("palm", cx=x)] for x in xs])
    sw = [e for e in ev if e.type == "swipe"]
    assert len(sw) == 1 and sw[0].direction == "right"


def test_반대방향_스와이프():
    gi = GestureInterpreter()
    xs = [0.3 + 0.04 * i for i in range(11)]
    ev, _ = feed(gi, [[hand("palm", cx=x)] for x in xs])
    sw = [e for e in ev if e.type == "swipe"]
    assert len(sw) == 1 and sw[0].direction == "left"


def test_손바닥_정지는_스와이프_아님():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("palm", cx=0.5)]] * 30)
    assert "swipe" not in types(ev)


def test_대각선_흔들기는_스와이프_아님():
    gi = GestureInterpreter()
    pts = [(0.3 + 0.04 * i, 0.2 + 0.05 * i) for i in range(11)]
    ev, _ = feed(gi, [[hand("palm", cx=x, cy=y)] for x, y in pts])
    assert "swipe" not in types(ev)


def test_엄지위_유지하면_확인_한번만():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("like")]] * int(FPS * 1.5))
    assert types(ev).count("confirm") == 1
    holds = [e for e in ev if e.type == "hold"]
    assert holds and all(0 <= e.progress < 1 for e in holds)


def test_짧게_보인_엄지는_확인_아님():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("like")]] * int(FPS * 0.3) + [[]] * 5)
    assert "confirm" not in types(ev)


def test_유지명령_매핑():
    for label, cmd in (("dislike", "back"), ("peace", "home")):
        gi = GestureInterpreter()
        ev, _ = feed(gi, [[hand(label)]] * FPS)
        assert cmd in types(ev)


def test_가리키기와_싫어요가_겹치면_이전_명령_안함():
    """옆으로 든 검지가 가리키기 0.70 / 싫어요 0.72 로 같은 손에 겹쳐 나오는 경우 (실제 화면에서 발견)."""
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("dislike", conf=0.72), hand("one", conf=0.70)]] * (FPS * 2))
    assert "back" not in types(ev) and "hold" not in types(ev)


def test_싫어요가_뚜렷하면_겹친_박스가_있어도_이전():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("dislike", conf=0.9), hand("one", conf=0.4)]] * FPS)
    assert "back" in types(ev)


def test_신뢰도_낮은_유지명령은_무시():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("dislike", conf=0.4)]] * (FPS * 2))
    assert "back" not in types(ev)


def test_중간에_다른_이름이_섞이면_유지시간_처음부터():
    """다수결로는 계속 '싫어요'여도 실제 탐지가 가리키기로 바뀐 장면이 있으면 0.7초를 다시 잰다."""
    gi = GestureInterpreter()
    frames = []
    for _ in range(6):   # 0.5초(15장면) 싫어요 + 1장면 가리키기 → 한 번도 0.7초를 못 채움
        frames += [[hand("dislike")]] * 15 + [[hand("one")]]
    ev, _ = feed(gi, frames)
    assert "back" not in types(ev)


def test_손이_사라지면_hand_lost_한번():
    gi = GestureInterpreter()
    ev, _ = feed(gi, [[hand("one")]] * 5 + [[]] * int(FPS * 2))
    assert types(ev).count("hand_lost") == 1


def test_쿨다운중에는_명령_재발생_없음():
    gi = GestureInterpreter(GestureConfig(cooldown_s=5.0))
    ev, _ = feed(gi, [[hand("like")]] * (FPS * 3))
    assert types(ev).count("confirm") == 1


def test_같은손에_겹친_박스는_신뢰도_높은쪽():
    """palm 박스가 조금 더 커도, 같은 손 위의 like 신뢰도가 높으면 like 를 고른다."""
    gi = GestureInterpreter(GestureConfig(min_conf=0.3))
    big_palm = hand("palm", size=0.22, conf=0.45)
    like = hand("like", size=0.20, conf=0.80)
    assert gi.select_active_hand([big_palm, like]).label == "like"


def test_떨어진_다른손은_신뢰도보다_크기우선():
    """멀리 있는 작은 손(뒤에 지나가는 사람)은 신뢰도가 높아도 고르지 않는다."""
    gi = GestureInterpreter(GestureConfig(min_conf=0.3))
    near = hand("palm", cx=0.3, size=0.25, conf=0.5)
    far = hand("like", cx=0.8, size=0.08, conf=0.95)
    assert gi.select_active_hand([near, far]).label == "palm"


def test_numpy_float32_탐지도_JSON으로_보낼수있음():
    """YOLO 는 numpy float32 를 돌려줌 → 커서 이벤트가 JSON 변환에 실패하던 버그(11/30) 재발 방지."""
    import json

    import numpy as np

    gi = GestureInterpreter(GestureConfig())
    box = tuple(np.float32(v) for v in (0.66, 0.42, 0.84, 0.80))
    events = []
    for i in range(6):
        events += gi.update([Detection("one", np.float32(0.93), box)], t=i * 0.05)
    cursor = [e for e in events if e.type == "cursor"]
    assert cursor, "검지가 계속 보이면 커서 이벤트가 나와야 함"
    for e in events:
        json.dumps(e.to_dict())  # TypeError 가 나면 실패
    assert type(cursor[-1].x) is float


def test_손을_처음_든_자리가_화면_가운데():
    """cursor_anchor=hand: 손이 카메라 어디에 있든 처음 든 자리 = 화면 가운데."""
    gi = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    ev, _ = feed(gi, [[hand("one", cx=0.8, cy=0.3)]] * 5)
    cur = [e for e in ev if e.type == "cursor"][-1]
    assert abs(cur.x - 0.5) < 1e-6 and abs(cur.y - 0.5) < 1e-6


def test_작은_동작으로_화면_끝까지():
    """카메라 화면의 10% 만 움직여도(범위 40%) 커서는 화면의 25% 이동 — 좌우 반전 포함."""
    gi = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    ev, t = feed(gi, [[hand("one", cx=0.5)]] * 5)
    ev, _ = feed(gi, [[hand("one", cx=0.6)]] * 3, t0=t)
    cur = [e for e in ev if e.type == "cursor"][-1]
    assert abs(cur.x - 0.25) < 1e-6          # 카메라 오른쪽 = 사용자 왼쪽 → 화면 왼쪽
    ev, _ = feed(gi, [[hand("one", cx=0.75)]] * 3, t0=t + 1)
    assert [e for e in ev if e.type == "cursor"][-1].x == 0.0   # 범위 밖은 가장자리에 고정


def test_손을_내렸다_들면_기준점_새로():
    gi = GestureInterpreter(GestureConfig(cursor_alpha=1.0, lost_after_s=0.2))
    ev, t = feed(gi, [[hand("one", cx=0.3)]] * 5)
    ev, t = feed(gi, [[]] * 12, t0=t)                       # 손 내림 → hand_lost
    assert "hand_lost" in types(ev)
    ev, _ = feed(gi, [[hand("one", cx=0.7)]] * 5, t0=t)      # 다른 자리에서 다시 듦
    assert abs([e for e in ev if e.type == "cursor"][-1].x - 0.5) < 1e-6


def test_주먹_쥐는_동안_커서_멈춤_클릭은_직전_위치():
    """검지 → 주먹으로 바꾸는 동안 박스가 아래로 내려가도 커서는 멈추고,
    클릭은 쥐기 전에 가리키던 곳에서 일어난다."""
    gi = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    ev, t = feed(gi, [[hand("one", cx=0.5, cy=0.5)]] * 12)          # 가만히 가리킴
    before = [e for e in ev if e.type == "cursor"][-1]
    # 주먹으로 바꾸는 중: 박스가 점점 아래로 (다수결은 아직 one 인 장면 포함)
    frames = [[hand("fist", cx=0.5, cy=0.5 + 0.03 * i, size=0.16)] for i in range(1, 6)]
    ev, _ = feed(gi, frames, t0=t)
    assert "cursor" not in types(ev)                                  # 커서 안 움직임
    click = [e for e in ev if e.type == "click"]
    assert click and abs(click[0].x - before.x) < 1e-6 and abs(click[0].y - before.y) < 1e-6


# ---------------------------------------------------------------- 포즈(검지 끝) 커서
def _pose(box, tip, conf=0.9):
    from kiosk.gestures import HandPose

    kpts = [(0.5, 0.5, 0.9)] * 21
    kpts[8] = (tip[0], tip[1], conf)
    return HandPose(box, kpts)


def test_포즈가_있으면_검지_끝으로_커서():
    from kiosk.gestures import Detection, GestureConfig, GestureInterpreter

    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.4, 0.6, 0.8)
    for i in range(5):
        g.update([Detection("one", 0.9, box)], i / 30, [_pose(box, (0.50, 0.40))])
    assert g.cursor_source == "finger"
    start = g._cursor
    # 손 박스는 그대로, 손가락 끝만 카메라 기준 왼쪽으로 4% → 화면에서는 오른쪽으로 (거울)
    # 검지 끝은 손가락 전용 감도(pose_cursor_range 0.25) → 4% 움직임이 화면 16%
    ev = g.update([Detection("one", 0.9, box)], 6 / 30, [_pose(box, (0.46, 0.40))])
    cur = [e for e in ev if e.type == "cursor"][0]
    assert cur.x - start[0] == pytest.approx(0.04 / 0.25, abs=1e-3)


def test_검지_끝이_흐리면_박스로_대신하고_튀지_않음():
    from kiosk.gestures import Detection, GestureConfig, GestureInterpreter

    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.4, 0.6, 0.8)
    for i in range(5):
        g.update([Detection("one", 0.9, box)], i / 30, [_pose(box, (0.52, 0.38))])
    before = g._cursor
    ev = g.update([Detection("one", 0.9, box)], 6 / 30, [_pose(box, (0.52, 0.38), conf=0.1)])
    cur = [e for e in ev if e.type == "cursor"][0]
    assert g.cursor_source == "box"
    assert (cur.x, cur.y) == pytest.approx(before, abs=1e-3)  # 기준이 바뀌어도 그 자리


def test_다른_손의_포즈는_무시():
    from kiosk.gestures import Detection, GestureInterpreter

    g = GestureInterpreter()
    box = (0.4, 0.4, 0.6, 0.8)
    g.update([Detection("one", 0.9, box)], 0.0, [_pose((0.0, 0.0, 0.1, 0.1), (0.05, 0.05))])
    assert g.cursor_source == "box"


def test_검지를_접는_중에는_커서_멈춤():
    """주먹을 쥐기 시작하면 아직 'one' 이어도 박스 위쪽이 내려온다 → 그 순간부터 커서 정지."""
    from kiosk.gestures import Detection, GestureConfig, GestureInterpreter

    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    for i in range(6):
        g.update([Detection("one", 0.9, (0.4, 0.30, 0.6, 0.80))], i / 30)
    before = g._cursor
    # 라벨은 아직 one, 박스 위쪽만 0.30 → 0.40 (높이 0.50 → 0.40, 20% 줄어듦)
    ev = g.update([Detection("one", 0.9, (0.4, 0.40, 0.6, 0.80))], 6 / 30)
    assert not [e for e in ev if e.type == "cursor"]
    assert g._cursor == before


def test_평소_박스_흔들림은_멈추지_않음():
    from kiosk.gestures import Detection, GestureConfig, GestureInterpreter

    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    for i in range(6):
        g.update([Detection("one", 0.9, (0.4, 0.30, 0.6, 0.80))], i / 30)
    ev = g.update([Detection("one", 0.9, (0.4, 0.33, 0.6, 0.80))], 6 / 30)  # 높이 6% 변화
    assert [e for e in ev if e.type == "cursor"]


# ---------------------------------------------------------------- 여러 손: 조작하는 손 잠금
def test_뒤에서_더_큰_손이_나와도_내_손을_계속_따라감():
    gi = GestureInterpreter()
    mine = hand("one", cx=0.5, cy=0.5, size=0.2)
    feed(gi, [[mine]] * 5)
    other = hand("palm", cx=0.15, cy=0.3, size=0.3)        # 다른 사람 손이 더 크게 등장
    ev, _ = feed(gi, [[mine, other]] * 5, t0=5 * DT)
    assert gi.active_box == mine.box
    assert "swipe" not in types(ev)


def test_내_손이_잠깐_안_보여도_다른_손으로_안_넘어감():
    gi = GestureInterpreter()
    mine = hand("one", cx=0.5, cy=0.5)
    other = hand("one", cx=0.15, cy=0.3, size=0.3)
    _, t = feed(gi, [[mine]] * 5)
    _, t = feed(gi, [[other]] * 6, t0=t)                      # 0.2초 동안 다른 손만 보임
    assert gi.active_box is None                              # 다른 손을 잡지 않고 기다림
    _, t = feed(gi, [[mine, other]], t0=t)
    assert gi.active_box == mine.box


def test_손을_내리면_잠금이_풀려_다음_사람_손을_잡음():
    gi = GestureInterpreter()
    mine = hand("one", cx=0.5, cy=0.5)
    other = hand("one", cx=0.15, cy=0.3, size=0.3)
    _, t = feed(gi, [[mine]] * 5)
    _, t = feed(gi, [[]] * 35, t0=t)                          # 1초 넘게 손 없음 → 잠금 해제
    feed(gi, [[other]], t0=t)
    assert gi.active_box == other.box


def test_내_손이_움직여도_따라감():
    gi = GestureInterpreter()
    frames = [[hand("one", cx=0.3 + 0.02 * i, cy=0.5), hand("palm", cx=0.85, cy=0.2, size=0.3)]
              for i in range(20)]                             # 손을 천천히 오른쪽으로
    feed(gi, [[hand("one", cx=0.3, cy=0.5)]] * 3)
    feed(gi, frames, t0=3 * DT)
    assert abs((gi.active_box[0] + gi.active_box[2]) / 2 - (0.3 + 0.02 * 19)) < 1e-6


def test_처음에는_검지를_든_손을_먼저_잡음():
    gi = GestureInterpreter()
    mine = hand("one", cx=0.5, cy=0.5, size=0.15)
    other = hand("palm", cx=0.85, cy=0.3, size=0.3)           # 뒤 사람 손이 더 크게 먼저 보여도
    feed(gi, [[mine, other]] * 3)
    assert gi.active_box == mine.box


# ---------------------------------------------------------------- 주먹 쥘 때 커서 밀림 방지 (관절점)
def _hand_pose(box, tip, pip=(0.50, 0.55), wrist=(0.50, 0.78), conf=0.9):
    """손목·검지 둘째 마디·검지 끝만 의미 있는 관절점 (나머지는 손목 자리)."""
    from kiosk.gestures import HandPose

    kpts = [(wrist[0], wrist[1], conf)] * 21
    kpts[6] = (pip[0], pip[1], conf)
    kpts[8] = (tip[0], tip[1], conf)
    return HandPose(box, kpts)


def test_관절점상_검지가_접히면_모델이_one이어도_커서_멈춤():
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.3, 0.6, 0.8)
    for i in range(6):
        g.update([Detection("one", 0.9, box)], i / 30, [_hand_pose(box, (0.50, 0.35))])
    before = g._cursor
    # 박스·라벨은 그대로인데 검지 끝이 손바닥 쪽(손목 가까이)으로 말려 들어옴
    ev = g.update([Detection("one", 0.9, box)], 6 / 30, [_hand_pose(box, (0.52, 0.65))])
    assert "cursor" not in types(ev)
    assert g._cursor == before


def test_검지_끝이_한번에_크게_튀면_무시하고_진짜_이동은_따라감():
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.3, 0.6, 0.8)
    for i in range(6):
        g.update([Detection("one", 0.9, box)], i / 30, [_hand_pose(box, (0.50, 0.35))])
    before = g._cursor
    ev = g.update([Detection("one", 0.9, box)], 6 / 30, [_hand_pose(box, (0.30, 0.20))])
    assert "cursor" not in types(ev) and g._cursor == before          # 순간 튐 → 무시
    ev = g.update([Detection("one", 0.9, box)], 7 / 30, [_hand_pose(box, (0.31, 0.20))])
    assert "cursor" in types(ev)                                       # 그 자리에 머물면 따라감


def test_주먹_쥐며_커서가_밀려도_멈추기_직전_위치를_클릭():
    """증상 재현: 주먹을 쥐는 1초 동안 모델이 계속 one 이라고 해서 커서가 구석까지 밀림."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.3, 0.6, 0.8)
    t = 0.0
    for _ in range(15):                                   # 버튼 위를 가만히 가리킴
        g.update([Detection("one", 0.9, box)], t, [_hand_pose(box, (0.50, 0.35))])
        t += DT
    target = g._cursor
    # 검지를 접기 시작 — 라벨은 one 그대로, 끝은 아래로 말려 들어오며 박스 거의 그대로
    for i in range(1, 25):
        tip = (0.50 + 0.002 * i, 0.35 + 0.012 * i)
        g.update([Detection("one", 0.9, box)], t, [_hand_pose(box, tip)])
        t += DT
    clicks = []
    for _ in range(8):                                    # 드디어 주먹으로 인식
        clicks += [e for e in g.update([Detection("fist", 0.9, (0.4, 0.5, 0.6, 0.8))], t,
                                       [_hand_pose(box, (0.52, 0.66))])
                   if e.type == "click"]
        t += DT
    assert clicks
    # 밀림 폭이 최대 검지 끝 이동량만큼 생길 수 있었지만, 멈춘 직전 위치는 처음 자리와 거의 같음
    assert abs(clicks[0].x - target[0]) < 0.05 and abs(clicks[0].y - target[1]) < 0.1


def test_화면_끝을_넘어간_뒤_되돌리면_바로_따라옴():
    """처음 든 자리보다 손을 많이 내렸다가 올리면, 커서가 바닥에 붙어 있지 않고 바로 올라와야 함."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0, use_pose_tip=False))
    t = 0.0
    for _ in range(6):
        g.update([hand("one", cy=0.3)], t)
        t += DT
    for i in range(1, 30):                       # 천천히 한참 아래로 (화면 끝을 훨씬 넘음)
        g.update([hand("one", cy=0.3 + 0.015 * i)], t)
        t += DT
    assert g._cursor[1] == pytest.approx(1.0)
    ev = []
    for i in range(1, 6):                        # 조금만 다시 올림
        ev += g.update([hand("one", cy=0.3 + 0.015 * 29 - 0.012 * i)], t)
        t += DT
    ys = [e.y for e in ev if e.type == "cursor"]
    assert ys and ys[-1] < 0.9                   # 바로 위로 움직임


def test_카메라_쪽으로_가리켜_손가락이_짧아_보여도_커서는_움직임():
    """앞으로 가리키면 관절점상 검지가 짧게(접힌 것처럼) 보임 → 계속 멈추면 안 됨 (2026-12-10 녹화)."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    t = 0.0
    moves = 0
    for i in range(40):
        x = 0.45 + 0.004 * i                    # 손을 천천히 오른쪽으로
        box = (x - 0.1, 0.3, x + 0.1, 0.8)
        # 끝(8)이 둘째 마디(6)보다 손목에 가까움 = '짧아 보이는' 손가락, 그 상태가 계속 유지됨
        pose = _hand_pose(box, (x, 0.6), pip=(x, 0.52), wrist=(x, 0.78))
        ev = g.update([Detection("one", 0.9, box)], t, [pose])
        moves += sum(e.type == "cursor" for e in ev)
        t += DT
    assert moves > 30


def test_관절점으로_멈춘_커서도_계속_가리키면_다시_움직임():
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.3, 0.6, 0.8)
    t = 0.0
    for _ in range(6):
        g.update([Detection("one", 0.9, box)], t, [_hand_pose(box, (0.50, 0.35))])
        t += DT
    # 갑자기 짧아짐(접기 시작처럼 보임) → 멈춤, 하지만 계속 'one' 이고 손이 움직임
    ev_all = []
    for i in range(30):
        b = (0.4 + 0.004 * i, 0.3, 0.6 + 0.004 * i, 0.8)
        ev_all.append(g.update([Detection("one", 0.9, b)], t,
                               [_hand_pose(b, (0.5 + 0.004 * i, 0.50))]))
        t += DT
    first = [i for i, ev in enumerate(ev_all) if any(e.type == "cursor" for e in ev)]
    assert first and first[0] * DT <= 0.6 + DT     # 0.5초 남짓 뒤에는 다시 따라감


def test_다른_곳에_머물다_버튼으로_옮겨_바로_쥐면_버튼을_누름():
    """글자 위에 머물렀다가 아래 버튼으로 옮겨 곧바로 주먹 → 예전 자리(글자)가 아니라 버튼 (2026-12-10 녹화)."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    t = 0.0

    def at(y_tip, label="one", tip_y_off=0.0, frames=1):
        nonlocal t
        out = []
        for _ in range(frames):
            box = (0.4, y_tip - 0.05, 0.6, y_tip + 0.45)
            pose = _hand_pose(box, (0.5, y_tip + tip_y_off), pip=(0.5, y_tip + 0.17),
                              wrist=(0.5, y_tip + 0.4))
            det_box = box if label == "one" else (0.4, y_tip + 0.15, 0.6, y_tip + 0.45)
            out += g.update([Detection(label, 0.9, det_box)], t, [pose])
            t += DT
        return out

    at(0.30, frames=20)                      # 글자 위에 오래 머묾
    for i in range(1, 6):                    # 아래 버튼으로 이동
        at(0.30 + 0.01 * i)
    button = g._cursor
    for k in range(1, 6):                    # 바로 검지를 접기 시작 (끝이 손바닥 쪽으로)
        at(0.35, tip_y_off=0.04 * k)
    ev = at(0.35, label="fist", tip_y_off=0.25, frames=8)
    clicks = [e for e in ev if e.type == "click"]
    assert clicks and abs(clicks[0].y - button[1]) < 0.06


def test_박스가_덜_줄어도_관절점상_검지가_접히면_클릭():
    """카메라 쪽으로 가리키다 주먹 → 박스 높이는 거의 그대로지만 검지는 확실히 접힘 (2026-12-10 녹화)."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.4, 0.6, 0.7)
    t = 0.0
    for _ in range(12):
        g.update([Detection("one", 0.9, box)], t, [_hand_pose(box, (0.50, 0.42))])
        t += DT
    clicks = []
    for _ in range(8):     # 박스 높이 5%만 줄었지만 검지 끝이 손바닥 쪽으로 (펴짐 정도 크게 감소)
        ev = g.update([Detection("fist", 0.9, (0.4, 0.415, 0.6, 0.7))], t,
                      [_hand_pose(box, (0.50, 0.66))])
        clicks += [e for e in ev if e.type == "click"]
        t += DT
    assert clicks


def test_모양은_그대로인데_주먹으로_잘못_보면_클릭_안됨():
    """모델이 가리키는 손을 잠깐 주먹으로 착각: 박스도 관절점도 그대로 → 클릭 아님 (기존 보호 유지)."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.4, 0.6, 0.7)
    t = 0.0
    for _ in range(12):
        g.update([Detection("one", 0.9, box)], t, [_hand_pose(box, (0.50, 0.42))])
        t += DT
    clicks = []
    for _ in range(8):
        ev = g.update([Detection("fist", 0.9, box)], t, [_hand_pose(box, (0.50, 0.42))])
        clicks += [e for e in ev if e.type == "click"]
        t += DT
    assert not clicks


def test_빠르게_쓸다가_한두_장면_다른_이름으로_보여도_넘기기():
    """손을 쓸면 흔들려서 중간에 다른 이름이 섞임 → 그래도 넘기기 (2026-12-13 '넘기기가 잘 안 됨')."""
    cfg = GestureConfig(swipe_window_s=0.6, swipe_min_dx=0.15)
    g = GestureInterpreter(cfg)
    t = 0.0
    labels = ["palm", "palm", "four", "palm", "fist", "palm", "palm", "palm", "palm", "palm"]
    swipes = []
    for i, lab in enumerate(labels):
        swipes += [e for e in g.update([hand(lab, cx=0.75 - 0.03 * i, cy=0.5)], t) if e.type == "swipe"]
        t += DT
    assert len(swipes) == 1


def test_손을_좌우로_흔들면_모양과_상관없이_다음_페이지():
    """흔드는 손은 흐려져 손바닥·가리키기·no_gesture 를 오가고 가끔 안 잡힘 (2026-12-13 녹화)."""
    g = GestureInterpreter(GestureConfig())
    xs = [0.5, 0.56, 0.62, 0.66, 0.6, 0.53, 0.47, 0.44, None, 0.52, 0.58, 0.64]
    labs = ["palm", "palm", "one", "no_gesture", "no_gesture", "one", "palm", "no_gesture", None,
            "one", "palm", "no_gesture"]
    t, evs = 0.0, []
    for x, lab in zip(xs, labs):
        dets = [] if x is None else [hand(lab, cx=x, cy=0.5)]
        evs += g.update(dets, t)
        t += DT
    sw = [e for e in evs if e.type == "swipe"]
    assert len(sw) == 1 and sw[0].gesture == "wave" and sw[0].direction == "left"


def test_가리키며_커서를_한쪽으로_옮기면_흔들기_아님():
    g = GestureInterpreter(GestureConfig())
    t, evs = 0.0, []
    for i in range(40):                      # 오른쪽으로 크게 한 번, 천천히 조금 되돌아옴
        x = 0.3 + 0.012 * min(i, 30) - 0.003 * max(0, i - 30)
        evs += g.update([hand("one", cx=x, cy=0.5)], t)
        t += DT
    assert not [e for e in evs if e.type == "swipe"]


def test_옆으로_세운_손은_관절_모델_위치로_흔들기():
    """손동작 모델이 옆으로 세운 손을 못 찾아도 관절 모델이 찾은 손 위치로 좌우 흔들기 (2026-12-13)."""
    from kiosk.gestures import HandPose

    g = GestureInterpreter(GestureConfig())
    t, evs = 0.0, []
    for x in [0.5, 0.56, 0.62, 0.66, 0.6, 0.53, 0.47, 0.44, 0.52, 0.58, 0.64]:
        box = (x - 0.06, 0.3, x + 0.06, 0.7)
        evs += g.update([], t, [HandPose(box, tuple((x, 0.5, 0.9) for _ in range(21)))])
        t += DT
    assert [e.gesture for e in evs if e.type == "swipe"] == ["wave"]


# ---------------------------------------------------------------- 관절점으로 '주먹' 오인 바로잡기
def _full_pose(box, index_tip, others_tip_y=0.66, conf=0.9):
    """손목·다섯 손가락이 다 있는 관절점. 중지·약지·새끼는 접힘(끝이 손목 쪽)."""
    from kiosk.gestures import HandPose

    kpts = [(0.50, 0.78, conf)] * 21
    kpts[6] = (0.50, 0.55, conf)              # 검지 둘째 마디
    kpts[8] = (index_tip[0], index_tip[1], conf)
    for pip, tip, x in ((10, 12, 0.52), (14, 16, 0.54), (18, 20, 0.56)):
        kpts[pip] = (x, 0.58, conf)
        kpts[tip] = (x, others_tip_y, conf)
    return HandPose(box, kpts)


def _side_index_run(fix: bool):
    """가리키다가 → 모델이 '주먹'이라고 함(박스도 20% 작아짐) — 하지만 관절점은 검지가 펴져 있음."""
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0, pose_fix_point=fix))
    box = (0.4, 0.3, 0.6, 0.8)
    small = (0.4, 0.4, 0.6, 0.8)
    evs = []
    for i in range(8):
        evs += g.update([Detection("one", 0.9, box)], i / 30, [_full_pose(box, (0.50, 0.35))])
    for i in range(8, 20):
        evs += g.update([Detection("fist", 0.9, small)], i / 30, [_full_pose(small, (0.50, 0.35))])
    return g, evs


def test_관절점상_검지만_펴졌으면_주먹이라고_해도_클릭_안함():
    g, evs = _side_index_run(fix=True)
    assert "click" not in types(evs)
    assert g.stable_gesture == "one"


def test_관절점_보정을_끄면_예전처럼_주먹으로_클릭됨():
    g, evs = _side_index_run(fix=False)
    assert "click" in types(evs)


def test_진짜로_주먹을_쥐면_관절점_보정이_있어도_클릭():
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.3, 0.6, 0.8)
    small = (0.4, 0.45, 0.6, 0.8)
    evs = []
    for i in range(8):
        evs += g.update([Detection("one", 0.9, box)], i / 30, [_full_pose(box, (0.50, 0.35))])
    for i in range(8, 14):   # 검지 끝이 손바닥 쪽으로 말림 → 펴짐 정도 0.7
        evs += g.update([Detection("fist", 0.9, small)], i / 30, [_full_pose(small, (0.51, 0.62))])
    assert "click" in types(evs)


def test_엄지_위는_관절점상_검지가_접혀_있으면_그대로():
    g = GestureInterpreter(GestureConfig(cursor_alpha=1.0))
    box = (0.4, 0.3, 0.6, 0.8)
    for i in range(30):
        g.update([Detection("like", 0.9, box)], i / 30, [_full_pose(box, (0.51, 0.62))])
    assert g.stable_gesture == "like"
