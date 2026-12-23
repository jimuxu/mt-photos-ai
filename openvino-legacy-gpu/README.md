# openvino-legacy-gpu (Intel J4125 / Gemini Lake, fnOS)

Variant of the OpenVINO image for hosts whose iGPU only works with the older
OpenCL runtime (tested on J4125 / UHD Graphics 600 / fnOS, same as
`devfox101/mt-photos-ai:1.5.0` base image).

## What is changed

| File | Purpose |
|---|---|
| `app/ov_session.py` | Drop-in `insightface.model_zoo` session that compiles `det_10g` (1x3x640x640) and `w600k_r50` (1x3x112x112) directly through OpenVINO with static shapes, falling back to CPU if GPU compile fails. |
| `app/server.py` | `load_face_model()` patches `PickableInferenceSession` to `OVSession`; everything else stays as upstream. |
| `app/clip.py` | CLIP image/text models compiled on `CLIP_DEVICE` (default `GPU`) with CPU fallback instead of `AUTO`. |
| `app/watchdog.py` | PID1 wrapper: samples server CPU/RSS every 60s and restarts the container (kills child, exits 1) when CPU >= 80% or RSS >= 85% for 10 consecutive samples. |
| `Dockerfile` | Adds the legacy OpenCL runtime (`rootfs/`, see `ROOTFS.md`), copies the files above, sets `ENV CLIP_DEVICE=GPU` and `CMD ["python3", "/app/watchdog.py"]`. |

OCR still uses `rapidocr_openvino` on OpenVINO CPU on purpose: on these iGPUs
the OpenVINO GPU plugin is slower and misses text lines with the dynamic-shape
PP-OCR models.

## Build & run

```bash
# 1. prepare legacy OpenCL libs into ./rootfs (see ROOTFS.md)
# 2. build
docker build -t mt-photos-ai:openvino-legacy-gpu .
# 3. run
docker run -d --name mt-photos-ai --device /dev/dri:/dev/dri \
  --network host --restart always \
  -e API_AUTH_KEY=mt-ai -e TZ=Asia/Shanghai \
  mt-photos-ai:openvino-legacy-gpu
```

## Notes

- `OVSession` triggers on file names containing `det_10g` / `w600k_r50`; add
  shapes to `STATIC_SHAPES` in `app/ov_session.py` if you change models.
- If the legacy ICD files are missing the server still starts, but OpenVINO GPU
  compile fails and falls back to CPU (slow).
