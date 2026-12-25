/* عين — كاميرا بتشوف
   الموديل (EfficientDet-Lite0) بيشتغل جوه المتصفح على الجهاز نفسه.
   مفيش سيرفر ومفيش رفع صور: كل الحساب محلي. */
(function () {
  'use strict';

  var MP_VER = '1.5.0';
  var MP_BUNDLE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@' + MP_VER + '/vision_bundle.mjs';
  var MP_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@' + MP_VER + '/wasm';
  var MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite';

  var MIN_SCORE = 0.40;
  var MAX_BOXES = 24;
  var DETECT_EVERY_MS = 70;

  var AR = {
    person: 'شخص', bicycle: 'عجلة', car: 'عربية', motorcycle: 'موتوسيكل',
    airplane: 'طيارة', bus: 'أتوبيس', train: 'قطر', truck: 'شاحنة', boat: 'مركب',
    'traffic light': 'إشارة مرور', 'fire hydrant': 'حنفية حريق', 'stop sign': 'لافتة قف',
    'parking meter': 'عداد ركن', bench: 'دكة', bird: 'طير', cat: 'قطة', dog: 'كلب',
    horse: 'حصان', sheep: 'خروف', cow: 'بقرة', elephant: 'فيل', bear: 'دب',
    zebra: 'حمار وحشي', giraffe: 'زرافة', backpack: 'شنطة ضهر', umbrella: 'شمسية',
    handbag: 'شنطة يد', tie: 'كرافتة', suitcase: 'شنطة سفر', frisbee: 'طبق طاير',
    skis: 'سكي', snowboard: 'سنوبورد', 'sports ball': 'كورة', kite: 'طايرة ورق',
    'baseball bat': 'مضرب بيسبول', 'baseball glove': 'جوانتي بيسبول',
    skateboard: 'سكيت بورد', surfboard: 'سرف بورد', 'tennis racket': 'مضرب تنس',
    bottle: 'إزازة', 'wine glass': 'كوباية', cup: 'كوباية', fork: 'شوكة',
    knife: 'سكينة', spoon: 'معلقة', bowl: 'طبق', banana: 'موزة', apple: 'تفاحة',
    sandwich: 'ساندوتش', orange: 'برتقانة', broccoli: 'بروكلي', carrot: 'جزرة',
    'hot dog': 'هوت دوج', pizza: 'بيتزا', donut: 'دونت', cake: 'تورتة',
    chair: 'كرسي', couch: 'كنبة', 'potted plant': 'زرعة', bed: 'سرير',
    'dining table': 'ترابيزة', toilet: 'تواليت', tv: 'تليفزيون', laptop: 'لابتوب',
    mouse: 'ماوس', remote: 'ريموت', keyboard: 'كيبورد', 'cell phone': 'موبايل',
    microwave: 'ميكروويف', oven: 'فرن', toaster: 'توستر', sink: 'حوض',
    refrigerator: 'تلاجة', book: 'كتاب', clock: 'ساعة', vase: 'فازة',
    scissors: 'مقص', 'teddy bear': 'دبدوب', 'hair drier': 'سيشوار',
    toothbrush: 'فرشاية سنان'
  };

  var PALETTE = ['#7cf29b', '#63d3ff', '#ffd166', '#ff8fa3', '#c4a7ff', '#ffa94d'];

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
      if (pct === null) { el.progress.hidden = true; }
      else { el.progress.hidden = false; el.progressBar.style.width = Math.max(2, Math.min(100, pct)) + '%'; }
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

  function colorFor(cls) {
    var h = 0;
    for (var i = 0; i < cls.length; i++) h = (h * 31 + cls.charCodeAt(i)) >>> 0;
    return PALETTE[h % PALETTE.length];
  }

  /* يبعت طلب لكل ملف وبيتابع نسبة التحميل (مش شرط ينجح، الفشل بيتبلع) */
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
            if (!sizes[i] && done[i] > 0) sizes[i] = 0;
            report();
            return pump();
          });
        })();
      }).catch(function () { return null; });
    }));
  }

  /* ---------- المحرك ---------- */
  async function makeDetector(mode, modelUrl) {
    var opts = {
      baseOptions: { modelAssetPath: modelUrl, delegate: 'GPU' },
      runningMode: mode,
      scoreThreshold: 0.32,
      maxResults: MAX_BOXES
    };
    try {
      return await S.mp.ObjectDetector.createFromOptions(S.fileset, opts);
    } catch (e) {
      opts.baseOptions = { modelAssetPath: modelUrl, delegate: 'CPU' };
      return await S.mp.ObjectDetector.createFromOptions(S.fileset, opts);
    }
  }

  function initEngine() {
    if (S.ready) return Promise.resolve();
    if (S.enginePromise) return S.enginePromise;

    S.enginePromise = (async function () {
      setProgress(0, 'بنزّل الموديل… أول مرة بس، حوالي ١٠ ميجا.');
      await preload([MODEL_URL, MP_WASM + '/vision_wasm_internal.wasm'], function (frac) {
        setProgress(frac * 100, 'بنزّل الموديل… ' + Math.round(frac * 100) + '%');
      });

      setProgress(null, 'بنجهز الموديل…');
      S.mp = await import(MP_BUNDLE);
      S.fileset = await S.mp.FilesetResolver.forVisionTasks(MP_WASM);

      S.det = await makeDetector('VIDEO', MODEL_URL);

      S.ready = true;
      note('');
      setProgress(null, '');
      return true;
    })();

    S.enginePromise.catch(function (err) {
      S.enginePromise = null;
      setProgress(null, '');
      showError('الموديل مفتحش. اتأكد إن فيه نت، وبعدها اضغط "حاول تاني".');
      if (!el.stage.hidden) stageError('الموديل مفتحش. اتأكد من النت واضغط "حاول تاني".');
      console.error('engine', err);
    });
    return S.enginePromise;
  }

  /* ---------- الكاميرا ---------- */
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
      return 'المتصفح رفض إذن الكاميرا. اضغط على علامة القفل جنب اللينك فوق، اسمح بالكاميرا، وبعدها اضغط "حاول تاني".';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'OverconstrainedError') {
      return 'مفيش كاميرا متاحة على الجهاز ده. جرّب صورة من الجاليري.';
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return 'الكاميرا مشغولة بتطبيق تاني. اقفل التطبيق التاني وجرّب تاني.';
    }
    if (err && err.message === 'insecure') {
      return 'المتصفح مش بيسمح بالكاميرا غير على رابط https.';
    }
    return 'الكاميرا مفتحتش. جرّب تاني، أو جرّب صورة من الجاليري.';
  }

  function startCamera() {
    clearError();
    clearStageError();
    if (el.btnStart) el.btnStart.disabled = true;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (el.btnStart) el.btnStart.disabled = false;
      var insecure = location.protocol !== 'https:' && location.hostname !== 'localhost';
      showError(insecure ? 'المتصفح مش بيسمح بالكاميرا غير على رابط https.' : 'المتصفح ده مش بيدعم الكاميرا.');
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

  /* ---------- صورة من الجاليري ---------- */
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
    el.count.textContent = 'بيدور…';

    el.photo.onerror = function () {
      stageError('الصورة مفتحتش. جرّب صورة من الجاليري.');
    };
    el.photo.onload = function () {
      if (revoke) URL.revokeObjectURL(src);
      initEngine().then(async function () {
        if (!S.imgDet) S.imgDet = await makeDetector('IMAGE', MODEL_URL);
        var res = S.imgDet.detect(el.photo);
        S.preds = normalize(res);
        updateHud();
        draw();
      }).catch(function () {
        stageError('التعرف على الصورة ماأشتغلش. جرّب تاني.');
      });
    };
    el.photo.src = src;
  }

  /* ---------- اللوب ---------- */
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
        cls: c.categoryName || c.displayName || '?',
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
    } catch (e) { /* إطار ضاع */ }
  }

  function updateHud() {
    var n = S.preds.length;
    el.count.textContent = n ? (n + (n === 1 ? ' حاجة' : ' حاجات')) : 'بيدور…';
    el.fps.textContent = S.detFps ? (Math.round(S.detFps) + '/ث') : '0';
  }

  /* ---------- الرسم ---------- */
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

    ctx.lineJoin = 'round';
    ctx.textBaseline = 'middle';

    for (var i = 0; i < S.preds.length; i++) {
      var p = S.preds[i];
      var b = p.box;
      var w = b[2] * k, h = b[3] * k;
      if (w < 8 || h < 8) continue;
      var x = b[0] * k + ox;
      var y = b[1] * k + oy;
      if (mirror) x = W - x - w;

      var color = colorFor(p.cls);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.shadowColor = 'rgba(0,0,0,.45)';
      ctx.shadowBlur = 6;
      rr(ctx, x, y, w, h, Math.max(6, Math.min(14, w * 0.08)));
      ctx.stroke();
      ctx.shadowBlur = 0;

      var label = (AR[p.cls] || p.cls) + ' ' + Math.round(p.score * 100) + '%';
      var fs = W < 420 ? 12 : 13;
      ctx.font = '700 ' + fs + 'px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Tahoma,Arial,sans-serif';
      var tw = ctx.measureText(label).width;
      var padX = 7, chipH = fs + 11;
      var chipW = Math.min(tw + padX * 2, W - 8);
      var cx = Math.max(4, Math.min(x, W - chipW - 4));
      var cy = y - chipH - 6;
      if (cy < 4) cy = Math.min(y + 6, H - chipH - 4);

      ctx.fillStyle = color;
      rr(ctx, cx, cy, chipW, chipH, 6);
      ctx.fill();

      ctx.save();
      ctx.beginPath();
      ctx.rect(cx + 2, cy, chipW - 4, chipH);
      ctx.clip();
      ctx.fillStyle = '#08110b';
      ctx.fillText(label, cx + padX, cy + chipH / 2 + 0.5);
      ctx.restore();
    }
  }

  /* ---------- الواجهة ---------- */
  function wire() {
    el.btnStart.addEventListener('click', function () { startCamera(); });
    el.btnRetry.addEventListener('click', function () { startCamera(); });
    el.btnSwitch.addEventListener('click', function () {
      S.facing = S.facing === 'environment' ? 'user' : 'environment';
      startCamera();
    });
    el.btnBack.addEventListener('click', function () { startCamera(); });
    el.btnPhoto.addEventListener('click', function () { el.file.click(); });
    el.btnPhoto2.addEventListener('click', function () { el.file.click(); });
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
