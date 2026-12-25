/* Spotter — camera object detection in the browser.
   Everything is served from this origin: the runtime, the wasm and the model.
   After the first load the camera path makes no network request at all. */
(function () {
  'use strict';

  var BUNDLE = 'vendor/vision_bundle.mjs';
  var WASM_DIR = 'vendor';
  var WASM_BIN = 'vendor/vision_wasm_internal.wasm';
  var MODEL = 'vendor/efficientdet_lite0.tflite';

  var MIN_SCORE = 0.40;
  var MAX_BOXES = 24;
  var DETECT_EVERY_MS = 70;
  var ACCENT = '#e3b341';

  var el = {};
  ['intro', 'stage', 'cam', 'photo', 'overlay', 'count', 'fps', 'btn-start',
   'btn-photo-intro', 'btn-switch', 'btn-photo', 'btn-back', 'btn-retry',
   'btn-photo-2', 'note', 'error', 'file', 'stage-error', 'stage-error-text',
   'progress', 'progress-bar'
  ].forEach(function (id) {
    el[id.replace(/-([a-z0-9])/g, function (m, c) { return c.toUpperCase(); })] = document.getElementById(id);
  });

  var S = {
    mp: null, fileset: null, det: null, imgDet: null, ready: false, enginePromise: null,
    stream: null, mode: 'none', facing: 'environment',
    running: false, preds: [], detFps: 0, lastDetect: 0, lastTs: 0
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

  function showError(msg) {
    if (!el.error) return;
    el.error.textContent = msg;
    el.error.hidden = false;
  }
  function clearError() { if (el.error) { el.error.hidden = true; el.error.textContent = ''; } }
  function stageError(msg) { if (el.stageError) { el.stageErrorText.textContent = msg; el.stageError.hidden = false; } }
  function clearStageError() { if (el.stageError) el.stageError.hidden = true; }
  function showStage() { el.intro.hidden = true; el.stage.hidden = false; }

  /* stream both local files and report real progress; failures are ignored */
  function preload(urls, onProgress) {
    var sizes = new Array(urls.length);
    var done = new Array(urls.length);
    function report() {
      var total = 0, loaded = 0, unknown = false;
      for (var i = 0; i < urls.length; i++) {
        if (sizes[i] === undefined) { unknown = true; continue; }
        total += sizes[i];
        loaded += Math.min(done[i] || 0, sizes[i]);
      }
      if (total > 0) onProgress(loaded / total, unknown);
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
      scoreThreshold: 0.32,
      maxResults: MAX_BOXES
    };
    try {
      return await S.mp.ObjectDetector.createFromOptions(S.fileset, opts);
    } catch (e) {
      opts.baseOptions = { modelAssetPath: MODEL, delegate: 'CPU' };
      return await S.mp.ObjectDetector.createFromOptions(S.fileset, opts);
    }
  }

  function initEngine() {
    if (S.ready) return Promise.resolve();
    if (S.enginePromise) return S.enginePromise;

    S.enginePromise = (async function () {
      setProgress(0, 'Loading detector…');
      await preload([MODEL, WASM_BIN], function (frac) {
        setProgress(frac * 100, 'Loading detector… ' + Math.round(frac * 100) + '%');
      });
      setProgress(null, 'Starting detector…');
      S.mp = await import('./' + BUNDLE);
      S.fileset = await S.mp.FilesetResolver.forVisionTasks(WASM_DIR);
      S.det = await makeDetector('VIDEO');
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
    el.photo.hidden = true;
    el.cam.hidden = false;
    el.btnBack.hidden = true;
    el.btnSwitch.hidden = false;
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
    el.fps.hidden = true;
    S.preds = [];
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
        S.preds = normalize(res);
        updateHud();
        draw();
      }).catch(function () {
        stageError('Detection failed on that image. Try again.');
      });
    };
    el.photo.src = src;
  }

  /* ---------- loop ---------- */
  function loop(ts) {
    if (!S.running) return;
    requestAnimationFrame(loop);
    if (S.mode === 'camera' && S.det && el.cam.readyState >= 2 && ts - S.lastDetect >= DETECT_EVERY_MS) {
      S.lastDetect = ts;
      runDetect(ts);
    }
    draw();
  }

  function normalize(res) {
    var out = [];
    var dets = (res && res.detections) || [];
    for (var i = 0; i < dets.length; i++) {
      var c = dets[i].categories && dets[i].categories[0];
      if (!c || c.score < MIN_SCORE) continue;
      var b = dets[i].boundingBox;
      out.push({
        cls: c.categoryName || c.displayName || 'object',
        score: c.score,
        box: [b.originX, b.originY, b.width, b.height]
      });
    }
    return out;
  }

  function runDetect(ts) {
    var t0 = performance.now();
    try {
      var stamp = Math.max(S.lastTs + 1, Math.round(ts));
      S.lastTs = stamp;
      S.preds = normalize(S.det.detectForVideo(el.cam, stamp));
      var inst = 1000 / Math.max(performance.now() - t0, 1);
      S.detFps = S.detFps ? (S.detFps * 0.75 + inst * 0.25) : inst;
      updateHud();
    } catch (e) { /* dropped frame */ }
  }

  function updateHud() {
    var n = S.preds.length;
    el.count.textContent = n ? (n + (n === 1 ? ' object' : ' objects')) : 'Scanning';
    if (S.mode === 'camera') el.fps.textContent = S.detFps ? (Math.round(S.detFps) + ' fps') : '';
  }

  /* ---------- draw ---------- */
  function rr(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); return; }
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function draw() {
    var c = el.overlay;
    if (!c || !c.clientWidth) return;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var W = c.clientWidth, H = c.clientHeight;
    var pw = Math.round(W * dpr), ph = Math.round(H * dpr);
    if (c.width !== pw || c.height !== ph) { c.width = pw; c.height = ph; }

    var ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!S.preds.length) return;

    var isCam = S.mode === 'camera';
    var mw = isCam ? el.cam.videoWidth : el.photo.naturalWidth;
    var mh = isCam ? el.cam.videoHeight : el.photo.naturalHeight;
    if (!mw || !mh) return;

    var k = isCam ? Math.max(W / mw, H / mh) : Math.min(W / mw, H / mh);
    var ox = (W - mw * k) / 2;
    var oy = (H - mh * k) / 2;
    var mirror = isCam && S.facing === 'user';

    ctx.lineJoin = 'miter';
    ctx.textBaseline = 'middle';

    for (var i = 0; i < S.preds.length; i++) {
      var p = S.preds[i];
      var b = p.box;
      var w = b[2] * k, h = b[3] * k;
      if (w < 8 || h < 8) continue;
      var x = b[0] * k + ox;
      var y = b[1] * k + oy;
      if (mirror) x = W - x - w;

      ctx.strokeStyle = ACCENT;
      ctx.lineWidth = 1.75;
      ctx.strokeRect(x, y, w, h);

      var label = p.cls + '  ' + Math.round(p.score * 100) + '%';
      var fs = W < 420 ? 11 : 12;
      ctx.font = '500 ' + fs + 'px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif';
      var tw = ctx.measureText(label).width;
      var padX = 6, chipH = fs + 10;
      var chipW = Math.min(tw + padX * 2, W - 8);
      var cx = Math.max(2, Math.min(x, W - chipW - 2));
      var cy = y - chipH - 4;
      if (cy < 2) cy = Math.min(y + 4, H - chipH - 2);

      ctx.fillStyle = ACCENT;
      ctx.fillRect(cx, cy, chipW, chipH);

      ctx.save();
      ctx.beginPath();
      ctx.rect(cx + 1, cy, chipW - 2, chipH);
      ctx.clip();
      ctx.fillStyle = '#0a0a0b';
      ctx.fillText(label, cx + padX, cy + chipH / 2 + 0.5);
      ctx.restore();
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
    el.file.addEventListener('change', function (e) {
      var f = e.target.files && e.target.files[0];
      if (f) openPhoto(f);
      e.target.value = '';
    });

    window.addEventListener('resize', function () { draw(); });
    window.addEventListener('orientationchange', function () { setTimeout(draw, 300); });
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
