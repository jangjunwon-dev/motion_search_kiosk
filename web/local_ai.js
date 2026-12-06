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
      const tries = navigator.gpu ? [["webgpu"], ["wasm"]] : [["wasm"]];
      const make = async (url) => {
        let lastErr;
        for (const eps of tries) {
          try {
            const s = await ort.InferenceSession.create(url, { executionProviders: eps });
            this.backend = eps[0];
            return s;
          } catch (e) { lastErr = e; }
        }
        throw lastErr;
      };
      if (onProgress) onProgress("model");
      this.det = await make(this.cfg.detector.model);
      if (this.cfg.pose && this.cfg.pose.enabled) {
        try { this.pose = await make(this.cfg.pose.model); } catch (e) { this.pose = null; }
      }
      const size = this.cfg.detector.imgsz;
      this.canvas = document.createElement("canvas");
      this.canvas.width = size;
      this.canvas.height = size;
      this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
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

    // 카메라 1장 → {dets, poses, ms}. 손이 있을 때만 관절점 모델 실행 (서버와 같음)
    async detect(video) {
      const t0 = performance.now();
      const x = this._tensor(video);
      const d = this.cfg.detector;
      const r = await this.det.run({ [this.det.inputNames[0]]: x });
      const o = r[this.det.outputNames[0]];
      const dets = parseDetections(o.data, o.dims, this.lb, d.conf, d.names, d.label_map || {});
      let poses = [];
      if (this.pose && dets.length) {
        const rp = await this.pose.run({ [this.pose.inputNames[0]]: x });
        const op = rp[this.pose.outputNames[0]];
        poses = parsePoses(op.data, op.dims, this.lb, this.cfg.pose.conf);
      }
      const ms = performance.now() - t0;
      // 아주 느린 기기: 관절점 모델을 끄고 손 박스만으로 (커서는 박스 위쪽으로)
      this.slowCount = ms > 250 ? this.slowCount + 1 : 0;
      if (this.slowCount >= 10 && this.pose) { this.pose = null; this.slowCount = 0; }
      return { dets, poses, ms };
    }
  }

  const api = { LocalAI, letterboxParams, toTensorData, parseDetections, parsePoses, ORT_VERSION };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LocalAIKit = api;
})(typeof window !== "undefined" ? window : globalThis);
