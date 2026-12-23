# rk3566 (Rockchip RK3566 / RK3568 NPU)

MT Photos AI server with RKNN NPU acceleration, based on
`devfox101/mt-photos-ai:arm-latest` (aarch64, ONNX Runtime). Tested on an
RK3566 TV box (4x Cortex-A55, 8 GB RAM, Debian 12, kernel 6.18, RKNPU 0.8 TOPS).

## What runs on the NPU

| Feature | Models | Runtime | Fallback |
|---|---|---|---|
| Face detection | `det_10g.rknn` (input 1x3x640x640) | RKNNLite | onnxruntime CPU |
| Face embedding | `w600k_r50.rknn` (input 1x3x112x112) | RKNNLite | onnxruntime CPU |
| CLIP image encoder | `clip_img.rknn` (1x3x224x224) | RKNNLite | onnxruntime CPU |
| CLIP text encoder | `clip_txt.rknn` (int64 tokens 1x52) | RKNNLite | onnxruntime CPU |
| OCR det / rec / cls | 11 det aspect-ratio buckets + 12 rec widths + cls | RKNNLite | rapidocr onnxruntime CPU |

Measured on the test box (warm, single image): face represent 1.25 s
(CPU 14.3 s), CLIP img 1.2 s, CLIP txt ~0.5 s, OCR single line 0.78 s
(CPU 2.5-5.3 s), 12-line document 3.2 s (CPU 18.4 s).
Accuracy vs CPU: face boxes identical, embedding cosine >= 0.99995; CLIP cosine
>= 0.99997; OCR texts identical on test documents (NPU is even better on a few
long lines).

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Copies RKNN runtime, app files and converted models into the arm64 base image. |
| `entrypoint.sh` | Symlinks `/dev/dri/renderD128` -> `renderD129` (RKNNLite looks for renderD129) and starts `watchdog.py`. |
| `app/rknn_session.py` | `RKNNLiteSession`, onnxruntime-compatible session for InsightFace; converts NCHW input to NHWC. |
| `app/ocr_rk.py` | `RapidOCR_RK`, fixed-shape RKNN OCR with aspect-ratio buckets and per-line width buckets; reuses rapidocr pre/post-processing; per-stage CPU fallback. |
| `app/clip.py` | CLIP wrapper that tries `vit-b-16.img.rknn` / `vit-b-16.txt.rknn` first. |
| `app/server.py` | Hooks `RKNNLiteSession` into `insightface.model_zoo` and `RapidOCR_RK` into `load_ocr_model()`. |
| `app/watchdog.py` | PID1 watchdog (see `../watchdog/README.md`). |
| `scripts/convert_models.py` | ONNX -> RKNN conversion for all models (`rknn-toolkit2==2.5.0`). |

## Prepare `libs/` and `models/` (not committed)

`libs/` (from `rknn-toolkit-lite2==2.5.0` wheel and `librknnrt.so` 2.5.0 from
`airockchip/rknn-toolkit2`):

```
libs/librknnrt.so                         -> /usr/lib/librknnrt.so
libs/rknnlite/                            -> site-packages/rknnlite
libs/psutil/                              -> site-packages/psutil (if base lacks it)
libs/ruamel/                              -> site-packages/ruamel (needed by rapidocr/insightface deps)
```

Models (`scripts/convert_models.py` outputs must be placed as below):

```
models/det_10g.rknn
models/w600k_r50.rknn
models/clip_img.rknn
models/clip_txt.rknn
models/ocr_rknn/det_*.rknn  rec_*.rknn  cls_48x192.rknn
```

Conversion example (run on the target or an aarch64/x86 Linux host with
`rknn-toolkit2==2.5.0`; source ONNX files can be copied out of the arm base
image):

```bash
python3 scripts/convert_models.py \
  --insightface-dir /path/to/buffalo_l \
  --clip-dir /path/to/clip_onnx \
  --rapidocr-dir /path/to/rapidocr/models \
  --out models
```

Models are FP16 (`do_quantization=False`). INT8 quantization was tested and
rejected (det accuracy collapses; negligible speed gain).

## Build & run

```bash
docker build -t mt-photos-ai:rk3566 .
docker run -d --name mt-photos-ai \
  --privileged --device /dev/dri:/dev/dri \
  --network host --restart always \
  -e API_AUTH_KEY=mt-ai -e TZ=Asia/Shanghai \
  mt-photos-ai:rk3566
```

Notes:

- `--privileged` (or bind-mounting `/sys/firmware/devicetree/base`) is needed
  because RKNNLite reads `/proc/device-tree/compatible` to detect the NPU.
- Env switches: `RKNN_DEVICE=off` forces all CPU; `OCR_RKNN=off` disables only
  NPU OCR; `OCR_RKNN_DIR` overrides the OCR `.rknn` directory (default
  `/app/utils/ocr_rknn`).
- NPU frequency governor defaults to `rknpu_ondemand`; the first request after
  idle is slower while it ramps up (optional:
  `echo 600000000 > /sys/class/devfreq/*.npu/min_freq`).
- OCR is ~3x slower if `rapidocr_onnxruntime` cannot find its bundled models;
  make sure the base image's package is intact.
