/* Spotter — camera object detection in the browser.
   Everything is served from this origin: runtime, wasm, models. After the first
   load the camera path makes no network request at all. */
(function () {
  'use strict';

  var BUNDLE = 'vendor/vision_bundle.mjs';
  var WASM_DIR = 'vendor';
  var WASM_BIN = 'vendor/vision_wasm_internal.wasm';
  var MODEL = 'vendor/efficientdet_lite0.tflite';
  var FACE_MODEL = 'vendor/blaze_face_short_range.tflite';

  var MIN_SCORE = 0.38;
  var MAX_BOXES = 24;
  var DETECT_EVERY_MS = 55;
  var FACE_EVERY_MS = 110;
  var PROC_W = 384;          // inference runs on a downscaled frame
  var TRACK_TTL = 700;       // a box survives this long after its last detection
  var ACCENT = '#e3b341';

  var el = {};
  ['intro', 'stage', 'frame', 'cam', 'photo', 'overlay', 'count', 'fps', 'btn-start',
   'btn-photo-intro', 'btn-switch', 'btn-photo', 'btn-back', 'btn-retry',
   'btn-photo-2', 'btn-zoom', 'note', 'error', 'file', 'stage-error', 'stage-error-text',
   'progress', 'progress-bar'
  ].forEach(function (id) {
    el[id.replace(/-([a-z0-9])/g, function (m, c) { return c.toUpperCase(); })] = document.getElementById(id);
  });

  var S = {
    mp: null, fileset: null, det: null, imgDet: null, faceDet: null,
    ready: false, enginePromise: null,
    stream: null, mode: 'none', facing: 'environment',
    running: false, tracks: [], face: null,
    detFps: 0, lastDetect: 0, lastFace: 0, lastTs: 0, lastFrame: 0,
    proc: null, procCtx: null,
    zoomOn: true, zs: 1, zx: 0, zy: 0
  };

  /* ---------- helpers ---------- */
  function note(msg) { if (el.note) el.note.textContent = msg || ''; }

  function setProgress(pct, msg) {
    if (el.progress) {
      if (pct === null) {
        el.progress.hidden = true;
      } else {
        el.progress.hidden = false;
        el.progressBar.style.width = Math.max(2, Math.min(100, pct)) + '%';
      }
    }
    if (msg !== undefined) note(msg);
  }

  function showError(msg) { if (el.error) { el.error.textContent = msg; el.error.hidden = false; } }
  function clearError() { if (el.error) { el.error.hidden = true; el.error.textContent = ''; } }
  function stageError(msg) { if (el.stageError) { el.stageErrorText.textContent = msg; el.stageError.hidden = false; } }
  function clearStageError() { if (el.stageError) el.stageError.hidden = true; }
  function showStage() { el.intro.hidden = true; el.stage.hidden = false; }

  function preload(urls, onProgress) {
    var sizes = new Array(urls.length);
    var done = new Array(urls.length);
    function report() {
      var total = 0, loaded = 0;
      for (var i = 0; i < urls.length; i++) {
        if (sizes[i] === undefined) continue;
        total += sizes[i];
        loaded += Math.min(done[i] || 0, sizes[i]);
      }
      if (total > 0) onProgress(loaded / total);
    }
    return Promise.all(urls.map(function (u, i) {
      return fetch(u, { cache: 'force-cache' }).then(function (r) {
        if (!r.ok) throw new Error('http ' + r.status);
        var len = parseInt(r.headers.get('content-length') || '0', 10);
        if (len > 0) sizes[i] = len;
        done[i] = 0;
        report();
        if (!r.body || !r.body.getReader) {
          return r.arrayBuffer().then(function (b) {
            done[i] = b.byteLength;
            if (!sizes[i]) sizes[i] = b.byteLength;
            report();
          });
        }
        var reader = r.body.getReader();
        return (function pump() {
          return reader.read().then(function (res) {
            if (res.done) { done[i] = sizes[i] || done[i] || 0; report(); return; }
            done[i] += res.value.byteLength;
            report();
            return pump();
          });
        })();
      }).catch(function () { return null; });
    }));
  }

  /* ---------- engine ---------- */
  async function makeDetector(mode) {
    var opts = {
      baseOptions: { modelAssetPath: MODEL, delegate: 'GPU' },
      runningMode: mode,
      scoreThreshold: 0.30,
      maxResults: MAX_BOXES
    };
    try {
      return await S.mp.ObjectDetector.createFromOptions(S.fileset, opts);
    } catch (e) {
      opts.baseOptions = { modelAssetPath: MODEL, delegate: 'CPU' };
      return await S.mp.ObjectDetector.createFromOptions(S.fileset, opts);
    }
  }

  async function makeFaceDetector() {
    var opts = {
      baseOptions: { modelAssetPath: FACE_MODEL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      minDetectionConfidence: 0.5
    };
    try {
      return await S.mp.FaceDetector.createFromOptions(S.fileset, opts);
    } catch (e) {
      opts.baseOptions = { modelAssetPath: FACE_MODEL, delegate: 'CPU' };
      return await S.mp.FaceDetector.createFromOptions(S.fileset, opts);
    }
  }

  function initEngine() {
    if (S.ready) return Promise.resolve();
    if (S.enginePromise) return S.enginePromise;

    S.enginePromise = (async function () {
      setProgress(0, 'Loading detector…');
      await preload([MODEL, FACE_MODEL, WASM_BIN], function (frac) {
        setProgress(frac * 100, 'Loading detector… ' + Math.round(frac * 100) + '%');
      });
      setProgress(null, 'Starting detector…');
      S.mp = await import('./' + BUNDLE);
      S.fileset = await S.mp.FilesetResolver.forVisionTasks(WASM_DIR);
      S.det = await makeDetector('VIDEO');
      S.faceDet = await makeFaceDetector().catch(function () { return null; });
      S.ready = true;
      note('');
      setProgress(null, '');
      return true;
    })();

    S.enginePromise.catch(function (err) {
      S.enginePromise = null;
      setProgress(null, '');
      showError('The detector did not load. Check the connection and try again.');
      if (!el.stage.hidden) stageError('The detector did not load. Try again.');
      console.error('engine', err);
    });
    return S.enginePromise;
  }

  /* ---------- camera ---------- */
  function stopCamera() {
    if (S.stream) {
      S.stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} });
      S.stream = null;
    }
    if (el.cam) el.cam.srcObject = null;
  }

  function cameraErrorMessage(err) {
    var name = (err && err.name) || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      return 'Camera access was blocked. Allow it for this site in the browser settings, then try again.';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'OverconstrainedError') {
      return 'No camera found on this device. Try a photo instead.';
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return 'The camera is in use by another app. Close it and try again.';
    }
    if (err && err.message === 'insecure') {
      return 'Browsers only allow the camera on a secure (https) page.';
    }
    return 'The camera did not start. Try again, or use a photo.';
  }

  function startCamera() {
    clearError();
    clearStageError();
    if (el.btnStart) el.btnStart.disabled = true;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (el.btnStart) el.btnStart.disabled = false;
      var insecure = location.protocol !== 'https:' && location.hostname !== 'localhost';
      showError(insecure ? 'Browsers only allow the camera on a secure (https) page.' : 'This browser has no camera support.');
      return Promise.resolve(false);
    }

    stopCamera();
    S.mode = 'camera';
    S.tracks = [];
    S.face = null;
    resetZoom();
    el.photo.hidden = true;
    el.cam.hidden = false;
    el.btnBack.hidden = true;
    el.btnSwitch.hidden = false;
    el.btnZoom.hidden = false;
    el.fps.hidden = false;

    return navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: S.facing === 'user' ? { ideal: 'user' } : { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      }
    }).then(function (stream) {
      S.stream = stream;
      el.cam.srcObject = stream;
      el.cam.classList.toggle('mirror', S.facing === 'user');
      var p = el.cam.play();
      if (p && p.catch) p.catch(function () {});
      showStage();
      if (el.btnStart) el.btnStart.disabled = false;
      if (!S.running) { S.running = true; requestAnimationFrame(loop); }
      initEngine().catch(function () {});
      return true;
    }).catch(function (err) {
      if (el.btnStart) el.btnStart.disabled = false;
      S.running = false;
      var msg = cameraErrorMessage(err);
      showError(msg);
      if (!el.stage.hidden) stageError(msg);
      return false;
    });
  }

  /* ---------- photo ---------- */
  function openPhoto(file) {
    if (!file) return;
    openPhotoSrc(URL.createObjectURL(file), true);
  }

  function openPhotoSrc(src, revoke) {
    clearError();
    clearStageError();
    stopCamera();
    S.mode = 'photo';
    S.tracks = [];
    S.face = null;
    resetZoom();
    el.fps.hidden = true;
    el.btnZoom.hidden = true;
    showStage();
    el.cam.hidden = true;
    el.cam.classList.remove('mirror');
    el.photo.hidden = false;
    el.btnSwitch.hidden = true;
    el.btnBack.hidden = false;
    el.count.textContent = 'Scanning';

    el.photo.onerror = function () {
      stageError('That image did not load. Try another one.');
    };
    el.photo.onload = function () {
      if (revoke) URL.revokeObjectURL(src);
      initEngine().then(async function () {
        if (!S.imgDet) S.imgDet = await makeDetector('IMAGE');
        var res = S.imgDet.detect(el.photo);
        var w = el.photo.naturalWidth, h = el.photo.naturalHeight;
        var shot = document.createElement('canvas');
        shot.width = w; shot.height = h;
        shot.getContext('2d').drawImage(el.photo, 0, 0, w, h);
        S.tracks = normalize(res, 1, 1).map(function (p, i) {
          return {
            id: i, cls: p.cls, score: p.score, target: p.box, disp: p.box.slice(),
            vel: [0, 0], seen: performance.now(),
            attr: attributes(p.box, shot, w, h, 1, 1)
          };
        });
        updateHud();
        draw(performance.now());
      }).catch(function () {
        stageError('Detection failed on that image. Try again.');
      });
    };
    el.photo.src = src;
  }

  /* ---------- inference ---------- */
  function prepFrame() {
    var vw = el.cam.videoWidth, vh = el.cam.videoHeight;
    if (!vw || !vh) return null;
    var w = PROC_W, h = Math.round(PROC_W * vh / vw);
    if (!S.proc) {
      S.proc = document.createElement('canvas');
      S.procCtx = S.proc.getContext('2d');
    }
    if (S.proc.width !== w || S.proc.height !== h) { S.proc.width = w; S.proc.height = h; }
    S.procCtx.drawImage(el.cam, 0, 0, w, h);
    return { canvas: S.proc, sx: vw / w, sy: vh / h };
  }

  function normalize(res, sw, sh) {
    var out = [];
    var dets = (res && res.detections) || [];
    for (var i = 0; i < dets.length; i++) {
      var c = dets[i].categories && dets[i].categories[0];
      if (!c || c.score < MIN_SCORE) continue;
      var b = dets[i].boundingBox;
      out.push({
        cls: c.categoryName || c.displayName || 'object',
        score: c.score,
        box: [b.originX * sw, b.originY * sh, b.width * sw, b.height * sh]
      });
    }
    return out;
  }

  function loop(ts) {
    if (!S.running) return;
    requestAnimationFrame(loop);
    if (S.mode === 'camera' && S.det && el.cam.readyState >= 2) {
      if (ts - S.lastDetect >= DETECT_EVERY_MS) {
        S.lastDetect = ts;
        runDetect(ts);
      }
    }
    advanceTracks(ts);
    draw(ts);
    applyZoom(ts);
  }

  function runDetect(ts) {
    var t0 = performance.now();
    try {
      var frame = prepFrame();
      if (!frame) return;
      var stamp = Math.max(S.lastTs + 1, Math.round(ts));
      S.lastTs = stamp;

      var preds = normalize(S.det.detectForVideo(frame.canvas, stamp), frame.sx, frame.sy);
      mergeTracks(preds, ts, frame);

      if (S.faceDet && ts - S.lastFace >= FACE_EVERY_MS) {
        S.lastFace = ts;
        runFace(frame, stamp, ts);
      }

      var took = performance.now() - t0;
      var inst = 1000 / Math.max(took, 1);
      S.detFps = S.detFps ? (S.detFps * 0.8 + inst * 0.2) : inst;
      window.__spotter = { detMs: Math.round(took), fps: Math.round(S.detFps), tracks: S.tracks.length, face: !!S.face, zoom: +S.zs.toFixed(2), procW: PROC_W };
      updateHud();
    } catch (e) { /* dropped frame */ }
  }

  function runFace(frame, stamp, ts) {
    try {
      var res = S.faceDet.detectForVideo(frame.canvas, stamp);
      var best = null;
      var dets = (res && res.detections) || [];
      for (var i = 0; i < dets.length; i++) {
        var d = dets[i];
        var sc = d.categories && d.categories[0] ? d.categories[0].score : 0;
        if (!best || sc > best.score) best = { score: sc, box: d.boundingBox, kp: d.keypoints || [] };
      }
      if (!best) { S.face = null; return; }
      var b = best.box;
      var face = {
        box: [b.originX * frame.sx, b.originY * frame.sy, b.width * frame.sx, b.height * frame.sy],
        eyes: null
      };
      var pts = [];
      for (var k = 0; k < best.kp.length; k++) {
        var p = best.kp[k];
        var nx = p.x <= 1.5 ? p.x * frame.canvas.width * frame.sx : p.x * frame.sx;
        var ny = p.y <= 1.5 ? p.y * frame.canvas.height * frame.sy : p.y * frame.sy;
        pts.push({ x: nx, y: ny, label: p.label || '' });
      }
      var eyeA = null, eyeB = null;
      for (var j = 0; j < pts.length; j++) {
        var lab = (pts[j].label || '').toLowerCase();
        if (lab.indexOf('eye') >= 0) {
          if (!eyeA) eyeA = pts[j]; else if (!eyeB) eyeB = pts[j];
        }
      }
      if (!eyeA && pts.length >= 2) { eyeA = pts[0]; eyeB = pts[1]; }
      if (eyeA && eyeB) face.eyes = [eyeA, eyeB];
      S.face = face;
    } catch (e) { /* ignore */ }
  }

  /* ---------- tracking ---------- */
  function iou(a, b) {
    var ax2 = a[0] + a[2], ay2 = a[1] + a[3];
    var bx2 = b[0] + b[2], by2 = b[1] + b[3];
    var x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    var x2 = Math.min(ax2, bx2), y2 = Math.min(ay2, by2);
    var iw = x2 - x1, ih = y2 - y1;
    if (iw <= 0 || ih <= 0) return 0;
    var inter = iw * ih;
    return inter / (a[2] * a[3] + b[2] * b[3] - inter);
  }

  function mergeTracks(preds, ts, frame) {
    var dt = Math.max((ts - (S.lastMerge || ts)) / 1000, 0.001);
    S.lastMerge = ts;
    var used = {};
    var i, j;

    for (i = 0; i < preds.length; i++) {
      var p = preds[i];
      var bestIdx = -1, bestScore = 0;
      for (j = 0; j < S.tracks.length; j++) {
        if (used[j]) continue;
        var t = S.tracks[j];
        var ov = iou(p.box, t.target);
        var same = t.cls === p.cls ? 1.15 : 1;
        var sc = ov * same;
        if (ov > 0.18 && sc > bestScore) { bestScore = sc; bestIdx = j; }
      }
      if (bestIdx >= 0) {
        var tr = S.tracks[bestIdx];
        used[bestIdx] = 1;
        var cx = p.box[0] + p.box[2] / 2, cy = p.box[1] + p.box[3] / 2;
        var ox = tr.target[0] + tr.target[2] / 2, oy = tr.target[1] + tr.target[3] / 2;
        tr.vel = [tr.vel[0] * 0.5 + ((cx - ox) / dt) * 0.5, tr.vel[1] * 0.5 + ((cy - oy) / dt) * 0.5];
        tr.target = p.box;
        tr.cls = p.cls;
        tr.score = p.score;
        tr.seen = ts;
        tr.hits++;
        if (!tr.attr) tr.attr = attributes(p.box, frame.canvas, frame.canvas.width, frame.canvas.height, frame.sx, frame.sy);
      } else {
        S.tracks.push({
          id: Math.random(), cls: p.cls, score: p.score,
          target: p.box, disp: p.box.slice(), vel: [0, 0], seen: ts, hits: 1,
          attr: attributes(p.box, frame.canvas, frame.canvas.width, frame.canvas.height, frame.sx, frame.sy)
        });
      }
    }

    S.tracks = S.tracks.filter(function (t) { return ts - t.seen < TRACK_TTL; });

    // colour/shape readback is expensive: one track per 400ms, round-robin
    if (ts - (S.lastAttr || 0) > 400 && S.tracks.length) {
      S.attrIdx = ((S.attrIdx || 0) + 1) % S.tracks.length;
      var a = S.tracks[S.attrIdx];
      a.attr = attributes(a.target, frame.canvas, frame.canvas.width, frame.canvas.height, frame.sx, frame.sy);
      S.lastAttr = ts;
    }
  }

  function advanceTracks(ts) {
    var dt = Math.min((ts - (S.lastFrame || ts)) / 1000, 0.1);
    S.lastFrame = ts;
    for (var i = 0; i < S.tracks.length; i++) {
      var t = S.tracks[i];
      if (ts - t.seen > DETECT_EVERY_MS * 1.6) {
        // coast: keep moving the last known box along its own velocity, damped
        var damp = 0.55;
        t.target[0] += t.vel[0] * dt * damp;
        t.target[1] += t.vel[1] * dt * damp;
      }
      var k = 1 - Math.pow(0.001, dt); // frame-rate independent smoothing
      k = Math.min(0.55, Math.max(0.12, k));
      for (var c = 0; c < 4; c++) t.disp[c] += (t.target[c] - t.disp[c]) * k;
    }
  }

  /* ---------- attributes ---------- */
  function attributes(box, canvas, cw, ch, sx, sy) {
    try {
      var ctx = canvas.getContext('2d', { willReadFrequently: true });
      var x = Math.max(0, Math.round(box[0] / (sx || 1)));
      var y = Math.max(0, Math.round(box[1] / (sy || 1)));
      var w = Math.max(1, Math.round(box[2] / (sx || 1)));
      var h = Math.max(1, Math.round(box[3] / (sy || 1)));
      w = Math.min(w, cw - x); h = Math.min(h, ch - y);
      if (w < 2 || h < 2) return '';
      var ix = Math.round(w * 0.22), iy = Math.round(h * 0.22);
      var iw2 = Math.max(1, Math.round(w * 0.56)), ih2 = Math.max(1, Math.round(h * 0.56));
      var d = ctx.getImageData(x + ix, y + iy, iw2, ih2).data;
      w = iw2; h = ih2;
      var r = 0, g = 0, b = 0, n = 0;
      var stepX = Math.max(1, Math.floor(w / 6)), stepY = Math.max(1, Math.floor(h / 6));
      for (var yy = 0; yy < h; yy += stepY) {
        for (var xx = 0; xx < w; xx += stepX) {
          var idx = (yy * w + xx) * 4;
          r += d[idx]; g += d[idx + 1]; b += d[idx + 2]; n++;
        }
      }
      if (!n) return '';
      r /= n; g /= n; b /= n;
      var colour = colourName(r, g, b);
      var area = (box[2] * box[3]) / (cw * ch * (sx || 1) * (sy || 1));
      var size = area > 0.16 ? 'close' : area > 0.045 ? 'mid' : 'far';
      var shape = box[2] / Math.max(box[3], 1) > 1.7 ? 'wide' : box[2] / Math.max(box[3], 1) < 0.62 ? 'tall' : '';
      return shape ? (colour + ', ' + size + ', ' + shape) : (colour + ', ' + size);
    } catch (e) { return ''; }
  }

  function colourName(r, g, b) {
    var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    var l = (mx + mn) / 510;
    var sat = mx === 0 ? 0 : (mx - mn) / mx;
    if (l < 0.16) return 'black';
    if (l > 0.9 && sat < 0.2) return 'white';
    if (sat < 0.14) return l < 0.42 ? 'dark grey' : 'grey';
    var h;
    if (mx === mn) h = 0;
    else if (mx === r) h = (60 * ((g - b) / (mx - mn)) + 360) % 360;
    else if (mx === g) h = 60 * ((b - r) / (mx - mn)) + 120;
    else h = 60 * ((r - g) / (mx - mn)) + 240;
    if (h < 15 || h >= 345) return 'red';
    if (h < 40) return 'orange';
    if (h < 68) return 'yellow';
    if (h < 160) return 'green';
    if (h < 200) return 'teal';
    if (h < 255) return 'blue';
    if (h < 290) return 'purple';
    return 'pink';
  }

  function updateHud() {
    var n = S.tracks.length;
    el.count.textContent = n ? (n + (n === 1 ? ' object' : ' objects')) : 'Scanning';
    if (S.mode === 'camera') el.fps.textContent = S.detFps ? (Math.round(S.detFps) + ' fps') : '';
  }

  /* ---------- zoom ---------- */
  function resetZoom() {
    S.zs = 1; S.zx = 0; S.zy = 0;
    if (el.frame) el.frame.style.transform = 'translate(0px, 0px) scale(1)';
  }

  function applyZoom(ts) {
    if (!el.frame) return;
    var W = el.frame.clientWidth, H = el.frame.clientHeight;
    var targetS = 1, targetX = 0, targetY = 0;

    if (S.mode === 'camera' && S.zoomOn && S.face && S.face.eyes) {
      var m = mapBox([0, 0, 0, 0], W, H); // gets the cover mapping for this frame
      var e1 = m.point(S.face.eyes[0]), e2 = m.point(S.face.eyes[1]);
      var dx = e2.x - e1.x, dy = e2.y - e1.y;
      var dist = Math.sqrt(dx * dx + dy * dy);
      if (dist > 6) {
        targetS = Math.min(2.9, Math.max(1.12, (0.30 * W) / dist));
        var cx = (e1.x + e2.x) / 2, cy = (e1.y + e2.y) / 2;
        targetX = W * 0.5 - targetS * cx;
        targetY = H * 0.42 - targetS * cy;
      }
    }

    var k = 0.11;
    S.zs += (targetS - S.zs) * k;
    S.zx += (targetX - S.zx) * k;
    S.zy += (targetY - S.zy) * k;
    if (Math.abs(S.zs - 1) < 0.002 && Math.abs(S.zx) < 0.5 && Math.abs(S.zy) < 0.5) {
      S.zs = 1; S.zx = 0; S.zy = 0;
    }
    el.frame.style.transform = 'translate(' + S.zx.toFixed(2) + 'px,' + S.zy.toFixed(2) + 'px) scale(' + S.zs.toFixed(3) + ')';
  }

  /* ---------- draw ---------- */
  function mapBox(box, W, H) {
    var isCam = S.mode === 'camera';
    var mw = isCam ? el.cam.videoWidth : el.photo.naturalWidth;
    var mh = isCam ? el.cam.videoHeight : el.photo.naturalHeight;
    if (!mw || !mh) mw = mh = 1;
    var k = isCam ? Math.max(W / mw, H / mh) : Math.min(W / mw, H / mh);
    var ox = (W - mw * k) / 2;
    var oy = (H - mh * k) / 2;
    var mirror = isCam && S.facing === 'user';
    return {
      scale: k,
      rect: function (b) {
        var w = b[2] * k, h = b[3] * k;
        var x = b[0] * k + ox;
        if (mirror) x = W - x - w;
        return [x, b[1] * k + oy, w, h];
      },
      point: function (p) {
        var x = p.x * k + ox;
        if (mirror) x = W - x;
        return { x: x, y: p.y * k + oy };
      }
    };
  }

  function draw(ts) {
    var c = el.overlay;
    if (!c || !c.clientWidth) return;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var W = c.clientWidth, H = c.clientHeight;
    var pw = Math.round(W * dpr), ph = Math.round(H * dpr);
    if (c.width !== pw || c.height !== ph) { c.width = pw; c.height = ph; }

    var ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var m = mapBox(null, W, H);
    var now = ts || performance.now();

    // face + eyes
    if (S.face && S.mode === 'camera') {
      var fr = m.rect(S.face.box);
      ctx.strokeStyle = 'rgba(227,179,65,.55)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(fr[0], fr[1], fr[2], fr[3]);
      ctx.setLineDash([]);
      if (S.face.eyes) {
        for (var e = 0; e < 2; e++) {
          var pt = m.point(S.face.eyes[e]);
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(227,179,65,.9)';
          ctx.fill();
        }
      }
    }

    var fs = W < 420 ? 11 : 12;
    for (var i = 0; i < S.tracks.length; i++) {
      var t = S.tracks[i];
      var r = m.rect(t.disp);
      if (r[2] < 8 || r[3] < 8) continue;
      var age = now - t.seen;
      var alpha = age > 0 ? Math.max(0.35, 1 - age / TRACK_TTL) : 1;

      ctx.globalAlpha = alpha;
      ctx.strokeStyle = ACCENT;
      ctx.lineWidth = 1.75;
      ctx.strokeRect(r[0], r[1], r[2], r[3]);

      var label = t.cls + '  ' + Math.round(t.score * 100) + '%';
      ctx.font = '500 ' + fs + 'px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif';
      var tw = ctx.measureText(label).width;
      var padX = 6, chipH = fs + 10;
      var chipW = Math.min(tw + padX * 2, W - 8);
      var cx = Math.max(2, Math.min(r[0], W - chipW - 2));
      var cy = r[1] - chipH - 4;
      if (cy < 2) cy = Math.min(r[1] + 4, H - chipH - 2);

      ctx.fillStyle = ACCENT;
      ctx.fillRect(cx, cy, chipW, chipH);
      ctx.fillStyle = '#0a0a0b';
      ctx.save();
      ctx.beginPath();
      ctx.rect(cx + 1, cy, chipW - 2, chipH);
      ctx.clip();
      ctx.fillText(label, cx + padX, cy + chipH / 2 + 0.5);
      ctx.restore();

      if (t.attr && r[2] > 64 && r[3] > 42) {
        ctx.font = '400 9.5px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif';
        var aw = ctx.measureText(t.attr).width + 10;
        var ay = cy + chipH + 3;
        ctx.fillStyle = 'rgba(10,10,11,.72)';
        ctx.fillRect(cx, ay, Math.min(aw, W - cx - 4), 15);
        ctx.fillStyle = 'rgba(255,255,255,.86)';
        ctx.fillText(t.attr, cx + 5, ay + 8);
      }
      ctx.globalAlpha = 1;
    }
  }

  /* ---------- ui ---------- */
  function wire() {
    el.btnStart.addEventListener('click', function () { startCamera(); });
    el.btnRetry.addEventListener('click', function () { startCamera(); });
    el.btnSwitch.addEventListener('click', function () {
      S.facing = S.facing === 'environment' ? 'user' : 'environment';
      startCamera();
    });
    el.btnBack.addEventListener('click', function () { startCamera(); });
    el.btnPhoto.addEventListener('click', function () { el.file.click(); });
    el.btnPhoto2.addEventListener('click', function () { openPhotoSrc('sample.jpg'); });
    el.btnPhotoIntro.addEventListener('click', function () { openPhotoSrc('sample.jpg'); });
    el.btnZoom.addEventListener('click', function () {
      S.zoomOn = !S.zoomOn;
      el.btnZoom.setAttribute('aria-pressed', S.zoomOn ? 'true' : 'false');
      el.btnZoom.classList.toggle('on', S.zoomOn);
    });
    el.file.addEventListener('change', function (e) {
      var f = e.target.files && e.target.files[0];
      if (f) openPhoto(f);
      e.target.value = '';
    });

    window.addEventListener('resize', function () { draw(performance.now()); });
    window.addEventListener('orientationchange', function () { setTimeout(function () { draw(performance.now()); }, 300); });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        S.running = false;
        stopCamera();
      } else if (S.mode === 'camera' && !el.stage.hidden && !S.stream) {
        startCamera();
      }
    });
  }

  function init() {
    wire();
    initEngine().catch(function () {});
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
