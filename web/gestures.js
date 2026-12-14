/* 손동작 탐지 결과 → 키오스크 명령 (kiosk/gestures.py 를 브라우저용으로 옮긴 것)
 *
 * GitHub Pages(서버 없음)에서는 모델도 브라우저에서 돌리므로, 해석 규칙도 브라우저에 있어야 함.
 * ⚠️ 규칙의 기준은 kiosk/gestures.py. 그쪽을 고치면 여기도 똑같이 고칠 것
 *    → tests/test_web_parity.py 가 같은 입력을 Python·JS 에 넣어 결과가 같은지 검사함.
 *
 * 탐지 1개: { label, conf, box: [x1, y1, x2, y2] } (0~1)
 * 포즈 1개: { box: [...], kpts: [[x, y, c] × 21] }
 * 이벤트:   { type, x, y, direction, gesture, conf, progress } (값이 없는 키는 빠짐) — 서버 WebSocket 과 같음
 */
(function (root) {
  "use strict";

  const WRIST = 0, INDEX_PIP = 6, INDEX_TIP = 8;
  const OTHER_FINGERS = [[10, 12], [14, 16], [18, 20]];   // (둘째 마디, 끝) — 중지·약지·새끼

  // 손가락 펴짐 정도 = (끝~손목) / (둘째 마디~손목). 흐릿하거나 뭉쳐 있으면 null (gestures.py finger_ext)
  function fingerExt(pose, pip, tip, minConf) {
    if (pose.kpts.length <= Math.max(pip, tip)) return null;
    const [wx, wy, wc] = pose.kpts[WRIST];
    const [px, py, pc] = pose.kpts[pip];
    const [tx, ty, tc] = pose.kpts[tip];
    if (Math.min(wc, pc, tc) < minConf) return null;
    const pipD = Math.hypot(px - wx, py - wy);
    if (pipD < 0.01) return null;
    return Math.hypot(tx - wx, ty - wy) / pipD;
  }

  // 관절점상 '검지만 펴진 손'인지 (gestures.py pose_says_point)
  function poseSaysPoint(pose, indexMin, othersMax, minConf) {
    const idx = fingerExt(pose, INDEX_PIP, INDEX_TIP, minConf);
    if (idx === null || idx < indexMin) return false;
    for (const [pip, tip] of OTHER_FINGERS) {
      const e = fingerExt(pose, pip, tip, minConf);
      if (e === null || e > othersMax) return false;
    }
    return true;
  }

  const DEFAULT_CONFIG = {
    min_conf: 0.5, min_hand_area: 0.004, vote_window: 5, vote_min: 3, cursor_alpha: 0.35,
    active_region: [0.15, 0.10, 0.85, 0.80], mirror: true, click_window_s: 0.8,
    click_lookback_s: 0.25, cursor_anchor: "hand", cursor_range: [0.40, 0.40],
    pose_cursor_range: [0.25, 0.25], pose_curl_ratio: 0.0, pose_curl_drop: 0.15, curl_freeze_max_s: 0.5, click_pose_drop: 0.25, tip_max_jump: 0.08,
    pose_fix_point: true, pose_fix_from: ["fist", "grabbing", "grip", "like", "dislike"],
    pose_point_index_min: 1.3, pose_point_others_max: 1.1,
    click_dwell_s: 0.2, click_dwell_radius: 0.04, click_dwell_search_s: 1.5,
    click_freeze_lookback_s: 0.1, curl_shrink: 0.12, curl_window_s: 0.35, track_lock: true,
    track_max_jump: 0.25, click_min_shrink: 0.15, use_pose_tip: true, pose_kpt_conf: 0.5,
    pose_match_iou: 0.3, swipe_window_s: 0.45, swipe_min_dx: 0.18, swipe_max_dy: 0.12,
    hold_s: 0.7, hold_min_conf: 0.5, hold_ambig_margin: 0.2, cooldown_s: 0.9,
    lost_after_s: 1.0, same_hand_iou: 0.5,
    pointer_labels: ["one", "point"], grab_labels: ["fist", "grabbing", "grip"],
    swipe_labels: ["palm", "stop"], swipe_gap_s: 0.2,
    wave_enabled: true, wave_window_s: 1.0, wave_min_amp: 0.10, wave_reversals: 2, wave_gap_s: 0.25,
    hold_commands: { like: "confirm", dislike: "back", peace: "home" },
  };

  // Python round(x, n) 과 같게: 실제 2진수 값 기준으로 반올림(toFixed 는 정확한 십진 전개로 계산),
  // 십진으로 정확히 절반(…5000…)일 때만 짝수 쪽 (toFixed 는 이때 큰 쪽으로 올림)
  function round(x, n) {
    const exact = x.toFixed(Math.min(100, n + 40));
    const rest = exact.slice(exact.indexOf(".") + 1 + n);
    if (/^50*$/.test(rest)) {
      const m = Math.pow(10, n);
      const f = Math.floor(Math.abs(x) * m);
      return Math.sign(x) * (f % 2 === 0 ? f : f + 1) / m;
    }
    return parseFloat(x.toFixed(n));
  }
  const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const center = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
  const centerDist = (a, b) => Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2);

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return union > 0 ? inter / union : 0;
  }
  // Python max/min(key=) 처럼 같은 값이면 앞의 것
  function maxBy(arr, f) { let best = arr[0], bv = f(best); for (const v of arr) { const x = f(v); if (x > bv) { best = v; bv = x; } } return best; }
  function minBy(arr, f) { let best = arr[0], bv = f(best); for (const v of arr) { const x = f(v); if (x < bv) { best = v; bv = x; } } return best; }
  const clamp01 = (v) => Math.min(1, Math.max(0, v));

  function event(type, fields) {
    const e = { type };
    for (const [k, v] of Object.entries(fields || {})) if (v !== null && v !== undefined) e[k] = v;
    return e;
  }

  class GestureInterpreter {
    constructor(cfg) {
      this.cfg = Object.assign({}, DEFAULT_CONFIG, cfg || {});
      this._votes = [];
      this._cursor = null;
      this._palmTrack = [];
      this._lastPointerT = null;
      this._anchor = null;
      this._cursorHist = [];        // 최대 60개
      this._holdLabel = null;
      this._rivalConf = 0;
      this._holdStart = 0;
      this._cooldownUntil = 0;
      this._waveTrack = [];         // [t, x, y] 흔들기 판정용 (최대 90개)
      this._lastSeenT = null;
      this._lostSent = true;
      this.stableGesture = null;
      this._poses = [];
      this._offset = null;
      this._heights = [];           // 최대 30개
      this._pointerHeights = [];    // 최대 60개
      this.cursorSource = "box";
      this._lastTip = null;         // 직전 커서 기준점 [출처, x, y]
      this._freezeT = null;         // 가리키다가 커서를 멈춘 시각 (클릭 위치 기준)
      this._extHist = [];           // [t, 검지 펴짐 정도] 최대 30개
      this._pointerExt = [];        // [t, 가리키던 때 펴짐 정도] 최대 60개
      this._extDropping = false;    // 이번 장면에도 펴짐 정도가 계속 줄고 있나
      this._clickRefT = null;       // 클릭할 위치의 시각 (= 접기 시작 직전)
      this.activeBox = null;
      this._lockBox = [0, 0, 0, 0];
    }

    static _push(arr, v, maxlen) { arr.push(v); if (arr.length > maxlen) arr.shift(); }

    update(detections, t, poses) {
      const c = this.cfg;
      const events = [];
      this._poses = poses || [];
      let hand = this.selectActiveHand(detections, t);
      this.activeBox = hand ? hand.box : null;

      // 좌우 흔들기: 손 모양과 상관없이 위치만 봄 (gestures.py 와 같음)
      if (this._checkWave(detections, t) && t >= this._cooldownUntil) {
        this._startCooldown(t);
        this._palmTrack = [];
        this._holdLabel = null;
        events.push(event("swipe", { direction: "left", gesture: "wave" }));
        return events;
      }

      if (!hand) {
        GestureInterpreter._push(this._votes, "none", c.vote_window);
        this._palmTrack = [];
        this._holdLabel = null;
        if (this._lastSeenT !== null && !this._lostSent && t - this._lastSeenT >= c.lost_after_s) {
          this._lostSent = true;
          this._cursor = null;
          this._anchor = null;
          this._cursorHist = [];
          this._heights = [];
          this._pointerHeights = [];
          this._pointerExt = [];
          this._lastTip = null;
          this._freezeT = null;
          this._extHist = [];
          this.stableGesture = null;
          events.push(event("hand_lost"));
        }
        return events;
      }

      this._lastSeenT = t;
      this._lostSent = false;
      hand = this._poseFix(hand);
      GestureInterpreter._push(this._votes, hand.label, c.vote_window);
      const gesture = this._vote();
      const prev = this.stableGesture;
      this.stableGesture = gesture;

      if (c.pointer_labels.includes(hand.label)) {
        GestureInterpreter._push(this._pointerHeights, [t, hand.box[3] - hand.box[1]], 60);
        const ext = this._extOf(hand);
        if (ext !== null) GestureInterpreter._push(this._pointerExt, [t, ext], 60);
      }
      if (c.pointer_labels.includes(gesture)) {
        this._lastPointerT = t;
        // 커서 멈춤: 이번 장면이 다른 모양 / 박스 높이 급감 / 관절점상 검지 접힘 / 검지 끝 튐
        const curling = this._curling(hand, t);
        let moved = null;
        let onsetT = null;
        if (c.pointer_labels.includes(hand.label) && !curling) {
          let fingerBlock = this._fingerCurled(hand, t);
          if (fingerBlock) {   // 펴짐 정도가 최대(±0.02)였던 마지막 때 = 접기 시작 직전
            const top = Math.max(...this._extHist.map(([, e]) => e));
            for (const [ht, e] of this._extHist) if (e >= top - 0.02) onsetT = ht;
          }
          // 오래 멈춰 있는데 모델은 계속 가리키기 → 관절점 판정이 틀린 것 (gestures.py 와 같음)
          if (fingerBlock && !this._extDropping && this._freezeT !== null
              && t - this._freezeT > c.curl_freeze_max_s) {
            fingerBlock = false;
            this._extHist = [];
          }
          if (!fingerBlock) moved = this._updateCursor(hand);
        }
        if (moved === null) {
          if (this._freezeT === null && this._cursor !== null) {
            this._freezeT = t;
            const ref = t - c.click_freeze_lookback_s;
            this._clickRefT = onsetT !== null ? Math.min(ref, onsetT) : ref;
          }
        } else {
          this._freezeT = null;
          const [cx, cy] = moved;
          GestureInterpreter._push(this._cursorHist, [t, cx, cy], 60);
          events.push(event("cursor", { x: cx, y: cy, gesture, conf: round(hand.conf, 3) }));
        }
      } else if (!c.grab_labels.includes(gesture)) {
        this._freezeT = null;
      }

      if (t < this._cooldownUntil) return events;

      if (c.grab_labels.includes(gesture) && c.pointer_labels.includes(prev)
          && this._lastPointerT !== null && t - this._lastPointerT <= c.click_window_s
          && this._cursor !== null && this._reallyClosed(hand, t)) {
        // 1순위: 커서가 멈추기 시작한 순간보다 조금 전 / 2순위: 머문 자리 / 3순위: 조금 전 (gestures.py 와 같음)
        let cx, cy;
        if (this._freezeT !== null && this._clickRefT !== null) {
          [cx, cy] = this._pointAt(this._clickRefT);
        } else {
          const dwell = this._dwellPoint(t);
          [cx, cy] = dwell !== null ? dwell : this._clickPoint(t);
        }
        this._freezeT = null;
        events.push(event("click", { x: cx, y: cy, gesture }));
        this._startCooldown(t);
        return events;
      }

      const swipe = this._checkSwipe(hand, gesture, t);
      if (swipe) {
        events.push(event("swipe", { direction: swipe, gesture }));
        this._startCooldown(t);
        return events;
      }

      const holdEvt = this._checkHold(gesture, t, hand);
      if (holdEvt) events.push(holdEvt);
      return events;
    }

    selectActiveHand(detections, t) {
      const c = this.cfg;
      const cands = detections.filter((d) => d.conf >= c.min_conf && area(d.box) >= c.min_hand_area
        && d.label !== "no_gesture");
      if (!cands.length) return null;
      const locked = c.track_lock && t !== undefined && t !== null && this._lastSeenT !== null
        && t - this._lastSeenT < c.lost_after_s;
      let anchor;
      if (locked) {
        const prev = this._lockBox;
        const near = cands.filter((d) => centerDist(d.box, prev) <= c.track_max_jump || iou(d.box, prev) > 0);
        if (!near.length) return null;
        anchor = minBy(near, (d) => centerDist(d.box, prev));
      } else {
        const pointers = cands.filter((d) => c.pointer_labels.includes(d.label));
        anchor = maxBy(pointers.length ? pointers : cands, (d) => area(d.box));
      }
      const sameHand = cands.filter((d) => iou(d.box, anchor.box) >= c.same_hand_iou);
      const hand = maxBy(sameHand, (d) => d.conf);
      const rivals = sameHand.filter((d) => d.label !== hand.label).map((d) => d.conf);
      this._rivalConf = rivals.length ? Math.max(...rivals) : 0;
      this._lockBox = hand.box;
      return hand;
    }

    _vote() {
      // Python Counter.most_common(1): 개수가 같으면 먼저 나온 것
      const counts = new Map();
      for (const v of this._votes) counts.set(v, (counts.get(v) || 0) + 1);
      let label = null, count = -1;
      for (const [k, n] of counts) if (n > count) { label = k; count = n; }
      if (label === "none" || count < Math.min(this.cfg.vote_min, this._votes.length)) {
        return label !== "none" ? this.stableGesture : null;
      }
      return label;
    }

    toScreen(x, y) {
      const [ax1, ay1, ax2, ay2] = this.cfg.active_region;
      let sx = (x - ax1) / (ax2 - ax1);
      const sy = (y - ay1) / (ay2 - ay1);
      if (this.cfg.mirror) sx = 1 - sx;
      return [clamp01(sx), clamp01(sy)];
    }

    _clickPoint(t) {
      return this._pointAt(t - this.cfg.click_lookback_s);
    }

    _dwellPoint(endT) {
      const c = this.cfg;
      if (c.click_dwell_s <= 0) return null;
      const hist = this._cursorHist.filter((h) => endT - c.click_dwell_search_s <= h[0] && h[0] <= endT);
      for (let i = hist.length - 1; i >= 0; i--) {
        const [ti, xi, yi] = hist[i];
        if (Math.min(xi, yi) < 0.01 || Math.max(xi, yi) > 0.99) continue;   // 화면 끝에 붙은 건 제외
        let j = i, ok = true;
        while (j > 0 && ti - hist[j - 1][0] <= c.click_dwell_s) {
          j -= 1;
          if (Math.hypot(hist[j][1] - xi, hist[j][2] - yi) > c.click_dwell_radius) { ok = false; break; }
        }
        if (ok && (j > 0 || ti - hist[0][0] >= c.click_dwell_s)) return [xi, yi];
      }
      return null;
    }

    _pointAt(target) {
      let point = this._cursor;
      let fromHist = false;
      for (const [ht, hx, hy] of this._cursorHist) {
        if (ht <= target) { point = [hx, hy]; fromHist = true; } else break;
      }
      if (!fromHist && this._cursorHist.length) point = [this._cursorHist[0][1], this._cursorHist[0][2]];
      return point;
    }

    toScreenAnchored(x, y, rng) {
      if (this._anchor === null) this._anchor = [x, y];
      let [ax, ay] = this._anchor;
      const [rw, rh] = rng || this.cfg.cursor_range;
      let ox = (x - ax) / rw, oy = (y - ay) / rh;
      // 화면 끝을 넘어가면 기준점을 같이 밀어 줌 (gestures.py 와 같음)
      if (Math.abs(ox) > 0.5) { ox = Math.sign(ox) * 0.5; ax = x - ox * rw; }
      if (Math.abs(oy) > 0.5) { oy = Math.sign(oy) * 0.5; ay = y - oy * rh; }
      this._anchor = [ax, ay];
      this._offset = [ox, oy];
      let sx = 0.5 + ox;
      const sy = 0.5 + oy;
      if (this.cfg.mirror) sx = 1 - sx;
      return [clamp01(sx), clamp01(sy)];
    }

    _reallyClosed(hand, t) {
      const c = this.cfg;
      if (c.click_min_shrink <= 0) return true;
      const recent = this._pointerHeights.filter(([ht]) => t - ht <= c.click_window_s + 0.5).map(([, h]) => h);
      if (!recent.length) return true;
      const h = hand.box[3] - hand.box[1];
      if (h <= (1 - c.click_min_shrink) * Math.max(...recent)) return true;
      // 박스로는 덜 줄었어도 관절점상 검지가 확실히 접혔으면 클릭 (gestures.py 와 같음)
      if (c.click_pose_drop > 0) {
        const ext = this._extOf(hand);
        const pe = this._pointerExt.filter(([et]) => t - et <= c.click_window_s + 0.5).map(([, e]) => e);
        if (ext !== null && pe.length) return ext <= (1 - c.click_pose_drop) * Math.max(...pe);
      }
      return false;
    }

    // 탐지 모델이 주먹 등으로 봐도 관절점상 검지만 펴졌으면 '가리키기'로 고침 (gestures.py _pose_fix)
    _poseFix(hand) {
      const c = this.cfg;
      if (!c.pose_fix_point || !c.pose_fix_from.includes(hand.label) || !c.pointer_labels.length) return hand;
      const pose = this._poseOf(hand);
      if (!pose || !poseSaysPoint(pose, c.pose_point_index_min, c.pose_point_others_max, c.pose_kpt_conf)) return hand;
      return { label: c.pointer_labels[0], conf: hand.conf, box: hand.box };
    }

    // 검지 펴짐 정도 = (끝~손목) / (둘째 마디~손목). 관절점이 없거나 흐릿하면 null
    _extOf(hand) {
      const pose = this._poseOf(hand);
      if (!pose) return null;
      return fingerExt(pose, INDEX_PIP, INDEX_TIP, this.cfg.pose_kpt_conf);
    }

    _curling(hand, t) {
      const h = hand.box[3] - hand.box[1];
      while (this._heights.length && t - this._heights[0][0] > this.cfg.curl_window_s) this._heights.shift();
      GestureInterpreter._push(this._heights, [t, h], 30);
      const recentMax = Math.max(...this._heights.map(([, hh]) => hh));
      return h < (1 - this.cfg.curl_shrink) * recentMax;
    }

    _poseOf(hand) {
      const c = this.cfg;
      if (!c.use_pose_tip || !this._poses.length) return null;
      const best = maxBy(this._poses, (p) => iou(p.box, hand.box));
      if (iou(best.box, hand.box) < c.pose_match_iou || best.kpts.length <= INDEX_TIP) return null;
      return best;
    }

    // 검지 끝(8)이 둘째 마디(6)보다 손목(0)에 가까우면 '접는 중' (gestures.py 와 같은 규칙)
    _fingerCurled(hand, t) {
      const c = this.cfg;
      if (c.pose_curl_ratio <= 0 && c.pose_curl_drop <= 0) return false;
      const ext = this._extOf(hand);
      if (ext === null) return false;
      this._extDropping = this._extHist.length > 0
        && ext < Math.min(...this._extHist.map(([, e]) => e)) - 0.02;
      while (this._extHist.length && t - this._extHist[0][0] > c.curl_window_s) this._extHist.shift();
      GestureInterpreter._push(this._extHist, [t, ext], 30);
      if (ext < c.pose_curl_ratio) return true;
      const recentMax = Math.max(...this._extHist.map(([, e]) => e));
      return c.pose_curl_drop > 0 && ext < (1 - c.pose_curl_drop) * recentMax;
    }

    fingertip(hand) {
      const c = this.cfg;
      const best = this._poseOf(hand);
      if (!best) return null;
      const [x, y, cf] = best.kpts[INDEX_TIP];
      return cf >= c.pose_kpt_conf ? [x, y] : null;
    }

    _updateCursor(hand) {
      const c = this.cfg;
      const [x1, y1, x2, y2] = hand.box;
      const boxTip = [(x1 + x2) / 2, y1 + 0.2 * (y2 - y1)];
      const finger = this.fingertip(hand);
      const tip = finger || boxTip;
      const source = finger ? "finger" : "box";
      const last = this._lastTip;
      this._lastTip = [source, tip[0], tip[1]];
      if (c.tip_max_jump > 0 && last !== null && last[0] === source
          && Math.hypot(tip[0] - last[1], tip[1] - last[2]) > c.tip_max_jump) return null;
      const rng = source === "finger" ? c.pose_cursor_range : c.cursor_range;
      if (this._anchor !== null && source !== this.cursorSource && this._offset !== null) {
        const [ox, oy] = this._offset;
        this._anchor = [tip[0] - ox * rng[0], tip[1] - oy * rng[1]];
      }
      this.cursorSource = source;
      const target = c.cursor_anchor === "hand" ? this.toScreenAnchored(tip[0], tip[1], rng) : this.toScreen(tip[0], tip[1]);
      if (this._cursor === null) {
        this._cursor = target;
      } else {
        const a = c.cursor_alpha;
        this._cursor = [a * target[0] + (1 - a) * this._cursor[0], a * target[1] + (1 - a) * this._cursor[1]];
      }
      return [round(this._cursor[0], 4), round(this._cursor[1], 4)];
    }

    _checkWave(detections, t) {
      const c = this.cfg;
      if (!c.wave_enabled) return false;
      let cands = detections.filter((d) => d.conf >= c.min_conf && area(d.box) >= c.min_hand_area);
      if (!cands.length) {   // 손동작 모델이 못 찾은 손(옆으로 세운 손)은 관절 모델이 찾은 손 위치로
        cands = this._poses.filter((p) => area(p.box) >= c.min_hand_area).map((p) => ({ label: "hand", conf: 1, box: p.box }));
      }
      while (this._waveTrack.length && t - this._waveTrack[0][0] > c.wave_window_s) this._waveTrack.shift();
      if (!cands.length) {
        const last = this._waveTrack[this._waveTrack.length - 1];
        if (last && t - last[0] > c.wave_gap_s) this._waveTrack = [];
        return false;
      }
      let d;
      if (this._waveTrack.length) {
        const [, lx, ly] = this._waveTrack[this._waveTrack.length - 1];
        const dist = (b) => { const [x, y] = center(b.box); return (x - lx) ** 2 + (y - ly) ** 2; };
        d = cands[0];
        for (const e of cands) if (dist(e) < dist(d)) d = e;
      } else {
        d = cands[0];
        for (const e of cands) if (area(e.box) > area(d.box)) d = e;
      }
      const [cx, cy] = center(d.box);
      GestureInterpreter._push(this._waveTrack, [t, cx, cy], 90);
      let ref = this._waveTrack[0][1], dir = 0, rev = 0;
      for (const [, x] of this._waveTrack.slice(1)) {
        if (dir === 0) {
          if (Math.abs(x - ref) >= c.wave_min_amp) { dir = x > ref ? 1 : -1; ref = x; }
        } else if (dir === 1) {
          if (x > ref) ref = x;
          else if (ref - x >= c.wave_min_amp) { dir = -1; ref = x; rev++; }
        } else if (x < ref) ref = x;
        else if (x - ref >= c.wave_min_amp) { dir = 1; ref = x; rev++; }
      }
      if (rev >= c.wave_reversals) { this._waveTrack = []; return true; }
      return false;
    }

    _checkSwipe(hand, gesture, t) {
      const c = this.cfg;
      // 다수결 또는 이번 장면 탐지 이름 중 하나라도 손바닥이면 궤적에 넣음 (gestures.py 와 같음)
      if (!c.swipe_labels.includes(gesture) && !c.swipe_labels.includes(hand.label)) {
        const last = this._palmTrack[this._palmTrack.length - 1];
        if (last && t - last[0] > c.swipe_gap_s) this._palmTrack = [];
        return null;
      }
      const [cx, cy] = center(hand.box);
      this._palmTrack.push([t, cx, cy]);
      while (this._palmTrack.length && t - this._palmTrack[0][0] > c.swipe_window_s) this._palmTrack.shift();
      if (this._palmTrack.length < 3) return null;
      const xs = this._palmTrack.map((p) => p[1]);
      const ys = this._palmTrack.map((p) => p[2]);
      const dx = xs[xs.length - 1] - xs[0];
      if (Math.abs(dx) >= c.swipe_min_dx && Math.max(...ys) - Math.min(...ys) <= c.swipe_max_dy) {
        this._palmTrack = [];
        const movedRight = c.mirror ? dx < 0 : dx > 0;
        return movedRight ? "right" : "left";
      }
      return null;
    }

    _holdFrameOk(gesture, hand) {
      const c = this.cfg;
      if (!hand || hand.label !== gesture) return false;
      if (hand.conf < c.hold_min_conf) return false;
      return this._rivalConf < hand.conf - c.hold_ambig_margin;
    }

    _checkHold(gesture, t, hand) {
      const cmd = this.cfg.hold_commands[gesture || ""];
      if (cmd === undefined) { this._holdLabel = null; return null; }
      if (!this._holdFrameOk(gesture, hand)) { this._holdLabel = null; return null; }
      if (this._holdLabel !== gesture) { this._holdLabel = gesture; this._holdStart = t; }
      const progress = (t - this._holdStart) / this.cfg.hold_s;
      if (progress >= 1) {
        this._holdLabel = null;
        this._startCooldown(t);
        return event(cmd, { gesture, progress: 1.0 });
      }
      return event("hold", { gesture, progress: round(progress, 3) });
    }

    _startCooldown(t) {
      this._cooldownUntil = t + this.cfg.cooldown_s;
      this._palmTrack = [];
      this._holdLabel = null;
    }
  }

  // 화면에 그릴 손 정보 (kiosk/engine.py overlay() 와 같은 모양)
  function overlay(dets, poses, active) {
    return {
      active: active ? active.map((v) => round(v, 3)) : null,
      boxes: dets.map((d) => [d.label, round(d.conf, 2), ...d.box.map((v) => round(v, 3))]),
      kpts: poses.map((p) => p.kpts.map(([x, y, c]) => [round(x, 3), round(y, 3), round(c, 2)])),
    };
  }

  const api = { GestureInterpreter, DEFAULT_CONFIG, iou, overlay, round };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Gestures = api;
})(typeof window !== "undefined" ? window : globalThis);
