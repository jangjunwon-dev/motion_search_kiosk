/* 브라우저 안에서 YOLO 실행 (GitHub Pages 처럼 서버가 없을 때)
 *
 * 노트북 서버 방식: 카메라 사진 → 서버(Python YOLO) → 이벤트
 * 이 방식:          카메라 사진 → 이 파일(ONNX Runtime Web 으로 같은 YOLO) → web/gestures.js → 이벤트
 *
 * 모델: python -m kiosk.export_web 이 만든 web/models/*.onnx (end2end: 모델 안에서 겹친 박스 정리까지 끝남)
 *   손동작 출력 [1, 300, 6]        = x1, y1, x2, y2(입력 사진 픽셀), 점수, 클래스 번호
 *   관절점 출력 [1, 300, 6 + K×3]  = 위 + 관절점마다 x, y, 신뢰도
 * 전처리는 Ultralytics 와 같게: 비율 유지 축소 + 가운데 정렬 + 회색(114) 여백 → RGB 0~1, CHW
 */
(function (root) {
  "use strict";

  const ORT_VERSION = "1.31.1";
  const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

  // 비율 유지 축소 + 가운데 여백 (Ultralytics LetterBox(center=True) 와 같은 계산)
  function letterboxParams(w, h, size) {
    const r = Math.min(size / w, size / h);
    const nw = Math.round(w * r), nh = Math.round(h * r);
    const dw = (size - nw) / 2, dh = (size - nh) / 2;
    return { r, nw, nh, left: Math.round(dw - 0.1), top: Math.round(dh - 0.1), size, w, h };
  }

  // RGBA 픽셀(size×size, 이미 여백까지 그려진 것) → Float32 CHW (RGB, 0~1)
  function toTensorData(rgba, size) {
    const n = size * size;
    const out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      out[i] = rgba[i * 4] / 255;
      out[n + i] = rgba[i * 4 + 1] / 255;
      out[2 * n + i] = rgba[i * 4 + 2] / 255;
    }
    return out;
  }

  const clamp01 = (v) => Math.min(1, Math.max(0, v));

  // 입력 사진 픽셀 좌표 → 원래 카메라 사진 기준 0~1
  function unletter(x, y, lb) {
    return [clamp01((x - lb.left) / lb.r / lb.w), clamp01((y - lb.top) / lb.r / lb.h)];
  }

  // 손동작 출력 → [{label, conf, box}] (kiosk/detector.py YoloDetector 와 같은 형식)
  function parseDetections(data, dims, lb, conf, names, labelMap) {
    const [, n, k] = dims;
    const out = [];
    for (let i = 0; i < n; i++) {
      const o = i * k;
      const score = data[o + 4];
      if (score < conf) continue;
      const cls = Math.round(data[o + 5]);
      let label = names[cls] !== undefined ? names[cls] : String(cls);
      label = labelMap[label] || label;
      const [x1, y1] = unletter(data[o], data[o + 1], lb);
      const [x2, y2] = unletter(data[o + 2], data[o + 3], lb);
      out.push({ label, conf: score, box: [x1, y1, x2, y2] });
    }
    return out;
  }

  // 손 박스(0~1) 주변 정사각형 [x0, y0, 한 변] 픽셀 — kiosk/detector.py pose_crop_region 과 같은 계산
  // (관절점 모델은 크게 찍힌 손으로 학습돼 화면 전체 속 작은 손은 신뢰도가 낮음 → 손 주변만 크게)
  function poseCropRegion(box, w, h, scale) {
    const [x1, y1, x2, y2] = box;
    let side = Math.max((x2 - x1) * w, (y2 - y1) * h) * scale;
    side = Math.round(Math.min(Math.max(side, 32), Math.min(w, h)));
    const cx = (x1 + x2) / 2 * w, cy = (y1 + y2) / 2 * h;
    const x0 = Math.round(Math.min(Math.max(cx - side / 2, 0), w - side));
    const y0 = Math.round(Math.min(Math.max(cy - side / 2, 0), h - side));
    return [x0, y0, side];
  }

  // 잘라낸 사진 기준 0~1 관절점 → 원래 사진 기준 0~1
  function uncropPoses(poses, region, w, h) {
    const [x0, y0, side] = region;
    const fx = (v) => (x0 + v * side) / w, fy = (v) => (y0 + v * side) / h;
    return poses.map((p) => ({
      box: [fx(p.box[0]), fy(p.box[1]), fx(p.box[2]), fy(p.box[3])],
      kpts: p.kpts.map(([x, y, c]) => [fx(x), fy(y), c]),
    }));
  }

  // 관절점 출력 → [{box, kpts: [[x, y, c] ...]}]
  function parsePoses(data, dims, lb, conf) {
    const [, n, k] = dims;
    const nk = Math.floor((k - 6) / 3);
    const out = [];
    for (let i = 0; i < n; i++) {
      const o = i * k;
      if (data[o + 4] < conf) continue;
      const [x1, y1] = unletter(data[o], data[o + 1], lb);
      const [x2, y2] = unletter(data[o + 2], data[o + 3], lb);
      const kpts = [];
      for (let j = 0; j < nk; j++) {
        const p = o + 6 + j * 3;
        const [kx, ky] = unletter(data[p], data[p + 1], lb);
        kpts.push([kx, ky, data[p + 2]]);
      }
      out.push({ box: [x1, y1, x2, y2], kpts });
    }
    return out;
  }

  /* ------------------------------------------------------------ 브라우저 전용 */
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error("스크립트를 불러오지 못함: " + src));
      document.head.appendChild(s);
    });
  }

  class LocalAI {
    constructor(cfg) {
      this.cfg = cfg;
      this.det = null;
      this.pose = null;
      this.backend = "";
      this.canvas = null;
      this.ctx = null;
      this.lb = null;
      this.slowCount = 0;
    }

    // ONNX Runtime 을 CDN 에서 받고 모델 2개를 준비 (WebGPU 가 되면 GPU, 아니면 CPU(WASM))
    async init(onProgress) {
      if (!root.ort) await loadScript(ORT_CDN + "ort.min.js");
      const ort = root.ort;
      ort.env.wasm.wasmPaths = ORT_CDN;
      ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
      // 주소에 ?cpu 를 붙이면 GPU(WebGPU) 를 건너뜀 (그래픽카드가 2개인 노트북 등에서 WebGPU 가 멈출 때)
      const forceCpu = /[?&]cpu\b/.test((root.location && root.location.search) || "");
      this.tries = navigator.gpu && !forceCpu ? [["webgpu"], ["wasm"]] : [["wasm"]];
      if (onProgress) onProgress("model");
      await this._load();
      const size = this.cfg.detector.imgsz;
      this.canvas = document.createElement("canvas");
      this.canvas.width = size;
      this.canvas.height = size;
      this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    }

    // 모델 2개 준비. WebGPU 가 15초 안에 준비되지 않으면(멈춤) CPU(WASM) 로
    async _load() {
      const ort = root.ort;
      const make = async (url) => {
        let lastErr;
        for (const eps of this.tries) {
          try {
            const wait = eps[0] === "webgpu" ? 15000 : 120000;
            const s = await Promise.race([
              ort.InferenceSession.create(url, { executionProviders: eps }),
              new Promise((_, rej) => setTimeout(() => rej(new Error(eps[0] + " 준비 시간 초과")), wait)),
            ]);
            this.backend = eps[0];
            return s;
          } catch (e) { lastErr = e; console.warn("[브라우저 AI]", eps[0], "실패 →", e); }
        }
        throw lastErr;
      };
      this.det = await make(this.cfg.detector.model);
      this.pose = null;
      if (this.cfg.pose && this.cfg.pose.enabled) {
        try { this.pose = await make(this.cfg.pose.model); } catch (e) { this.pose = null; }
      }
    }

    // GPU(WebGPU) 로 실행하다 오류가 나면 CPU(WASM) 로 다시 준비 (한 번만)
    async fallbackToCpu() {
      if (this.backend !== "webgpu") return false;
      console.warn("[브라우저 AI] WebGPU 실행 오류 → CPU(WASM) 로 전환");
      this.tries = [["wasm"]];
      await this._load();
      return true;
    }

    _tensor(video) {
      const size = this.cfg.detector.imgsz;
      const w = video.videoWidth, h = video.videoHeight;
      if (!this.lb || this.lb.w !== w || this.lb.h !== h) this.lb = letterboxParams(w, h, size);
      const lb = this.lb;
      this.ctx.fillStyle = "rgb(114,114,114)";
      this.ctx.fillRect(0, 0, size, size);
      this.ctx.drawImage(video, lb.left, lb.top, lb.nw, lb.nh);
      const rgba = this.ctx.getImageData(0, 0, size, size).data;
      return new root.ort.Tensor("float32", toTensorData(rgba, size), [1, 3, size, size]);
    }

    // 손 주변만 잘라 관절점 모델 입력으로 (정사각형이라 여백 없이 꽉 참)
    _poseTensor(video, region) {
      const size = this.cfg.pose.imgsz;
      if (!this.pcanvas) {
        this.pcanvas = document.createElement("canvas");
        this.pcanvas.width = size;
        this.pcanvas.height = size;
        this.pctx = this.pcanvas.getContext("2d", { willReadFrequently: true });
      }
      const [x0, y0, side] = region;
      const lb = letterboxParams(side, side, size);
      this.pctx.fillStyle = "rgb(114,114,114)";
      this.pctx.fillRect(0, 0, size, size);
      this.pctx.drawImage(video, x0, y0, side, side, lb.left, lb.top, lb.nw, lb.nh);
      const rgba = this.pctx.getImageData(0, 0, size, size).data;
      return { x: new root.ort.Tensor("float32", toTensorData(rgba, size), [1, 3, size, size]), lb };
    }

    // 카메라 1장 → {dets, poses, ms}. 손이 있을 때만 관절점 모델 실행 (서버와 같음)
    // activeBox: 지금 조작 중인 손 (있으면 그 손 주변을 관절점 모델로 봄)
    async detect(video, activeBox) {
      const t0 = performance.now();
      const x = this._tensor(video);
      const d = this.cfg.detector;
      const r = await this.det.run({ [this.det.inputNames[0]]: x });
      const o = r[this.det.outputNames[0]];
      const dets = parseDetections(o.data, o.dims, this.lb, d.conf, d.names, d.label_map || {});
      let poses = [];
      // 손이 없을 때 화면 전체 관절점 찾기는 무거워서(모델 2번 실행) 6장면에 1번만 — 브라우저가 버벅이지 않게
      this.noHandCount = dets.length ? 0 : (this.noHandCount || 0) + 1;
      if (this.pose && !dets.length && this.cfg.pose.find_hand_when_none !== false
          && this.noHandCount % 6 === 1) {
        // 손동작 모델이 손을 못 찾은 장면은 관절 모델로 화면 전체에서 손 찾기 (좌우 흔들기용, kiosk/engine.py 와 같음)
        const rp = await this.pose.run({ [this.pose.inputNames[0]]: x });
        const op = rp[this.pose.outputNames[0]];
        poses = parsePoses(op.data, op.dims, this.lb, this.cfg.pose.conf);
      } else if (this.pose && dets.length) {
        const pc = this.cfg.pose;
        if (pc.crop !== false) {
          const W = video.videoWidth, H = video.videoHeight;
          const target = pickPoseTarget(dets, activeBox);
          const region = poseCropRegion(target, W, H, pc.crop_scale || 1.8);
          const { x: px, lb } = this._poseTensor(video, region);
          const rp = await this.pose.run({ [this.pose.inputNames[0]]: px });
          const op = rp[this.pose.outputNames[0]];
          poses = uncropPoses(parsePoses(op.data, op.dims, lb, pc.conf), region, W, H);
        } else {
          const rp = await this.pose.run({ [this.pose.inputNames[0]]: x });
          const op = rp[this.pose.outputNames[0]];
          poses = parsePoses(op.data, op.dims, this.lb, pc.conf);
        }
      }
      const ms = performance.now() - t0;
      // 아주 느린 기기: 관절점 모델을 끄고 손 박스만으로 (커서는 박스 위쪽으로)
      this.slowCount = ms > 250 ? this.slowCount + 1 : 0;
      if (this.slowCount >= 10 && this.pose) { this.pose = null; this.slowCount = 0; }
      return { dets, poses, ms };
    }
  }

  // 관절점을 볼 손: 조작 중인 손과 겹치는 박스, 없으면 가장 큰 박스 (kiosk/engine.py _pose_target)
  function pickPoseTarget(dets, active) {
    const iou = (a, b) => {
      const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
      const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      const inter = ix * iy;
      const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
      return u > 0 ? inter / u : 0;
    };
    if (active) {
      let best = dets[0];
      for (const d of dets) if (iou(d.box, active) > iou(best.box, active)) best = d;
      if (iou(best.box, active) > 0.1) return best.box;
    }
    let big = dets[0];
    const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);
    for (const d of dets) if (area(d.box) > area(big.box)) big = d;
    return big.box;
  }

  const api = { LocalAI, letterboxParams, toTensorData, parseDetections, parsePoses,
    poseCropRegion, uncropPoses, pickPoseTarget, ORT_VERSION };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LocalAIKit = api;
})(typeof window !== "undefined" ? window : globalThis);
