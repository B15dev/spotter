# Spotter

Point a camera at something and it draws a box around it with its name. Runs entirely in the browser: no server, no account, no upload. Nothing leaves the device.

## Files

```
index.html                      page
styles.css                      styles
app.js                          camera, detector, overlay
sample.jpg                      sample photo for the "Sample photo" button
vendor/vision_bundle.mjs          MediaPipe Tasks Vision runtime
vendor/vision_wasm_internal.js    wasm loader
vendor/vision_wasm_internal.wasm  wasm binary
vendor/efficientdet_lite0.tflite  detector model (EfficientDet-Lite0, int8)
vendor/blaze_face_short_range.tflite  face model (BlazeFace short range)
```

Every request the page makes is same-origin. No CDN, no font host, no analytics, no third-party script or image. A Content-Security-Policy in `index.html` enforces it: with `connect-src 'self'` and `default-src 'self'`, anything off-origin is blocked by the browser itself.

Once the page has loaded, the camera and detection path makes no network request at all.

## What it does

- Recognises the 80 COCO classes and adds a colour, a distance and a shape to each box, so a label reads like "car 74%" with "red, mid" underneath.
- Tracks each box between detections: boxes are matched frame to frame, smoothed, and kept alive for 0.7 s after a miss, so they sit on the object instead of flickering.
- Finds faces and eyes with BlazeFace, and when both eyes are visible the view eases in on them (toggle bottom-left, on by default). Faces and eyes are drawn as a dashed box and two dots.
- Inference runs on a 480 px copy of the frame, not the full camera image, which is most of the speed.

## First load

About 7.6 MB compressed over the wire (13 MB of wasm and 4.4 MB of model, both gzipped by the host). The browser caches all of it, so the second visit is instant and works offline.

## Run it locally

The camera needs https or localhost:

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

## Deploy

Static files, no build step. Any host that serves files over https works: GitHub Pages, Netlify, Vercel, an S3 bucket, nginx.

## Tuning

- `MIN_SCORE` in `app.js` — detection confidence floor (0.40). Lower it for more boxes.
- `DETECT_EVERY_MS` — minimum gap between inferences (70 ms).
- `ACCENT` in `app.js` and `--accent` in `styles.css` — the one accent colour.
- Swap `vendor/efficientdet_lite0.tflite` for another MediaPipe object-detection model if you want a different trade of speed and accuracy.

## Model

EfficientDet-Lite0 (int8), trained on the 80 COCO classes: person, car, phone, cup, laptop, chair and so on. Inference runs on the device through MediaPipe Tasks Vision, using WebGL where available and falling back to CPU.
