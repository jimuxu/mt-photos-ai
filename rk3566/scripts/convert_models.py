#!/usr/bin/env python3
"""Convert the ONNX models used by mt-photos-ai into RKNN models for RK3566.

Requires:
    pip install rknn-toolkit2==2.5.0        (on the conversion host)
    source ONNX models:
      --insightface-dir  det_10g.onnx, w600k_r50.onnx   (buffalo_l)
      --clip-dir         vit-b-16.img.fp32.onnx,
                         vit-b-16.txt.fp32.onnx
      --rapidocr-dir     ch_PP-OCRv4_det_infer.onnx,
                         ch_PP-OCRv4_rec_infer.onnx,
                         ch_ppocr_mobile_v2.0_cls_infer.onnx

In the base image devfox101/mt-photos-ai:arm-latest these live in:
    /root/.insightface/models/buffalo_l
    /app/utils
    /usr/local/lib/python3.11/site-packages/rapidocr_onnxruntime/models

Output layout matches rk3566/Dockerfile:
    <out>/det_10g.rknn
    <out>/w600k_r50.rknn
    <out>/clip_img.rknn
    <out>/clip_txt.rknn
    <out>/ocr_rknn/det_<h>x<w>.rknn
    <out>/ocr_rknn/rec_<w>.rknn
    <out>/ocr_rknn/cls_48x192.rknn

All models are built as FP16 (do_quantization=False).  INT8 was tested and
rejected: det output collapses (cos ~0.02) and boxes break, while speed only
improves marginally.
"""
import argparse
import os
import time

from rknn.api import RKNN

TARGET = "rk3566"

# PP-OCRv4 det input buckets: (H, W) chosen by closest aspect ratio
DET_BUCKETS = [
    (736, 736), (736, 992), (736, 1056), (736, 1184), (736, 1312), (736, 1568),
    (992, 736), (1056, 736), (1120, 736), (1312, 736), (1600, 736),
]
# PP-OCRv4 rec input widths; lines needing more than 1600 px fall back to CPU
REC_WIDTHS = [192, 256, 320, 384, 480, 576, 704, 832, 960, 1152, 1344, 1600]


def _check(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)


def convert(src, dst, input_name, input_shape, float_input=True, overwrite=False):
    if os.path.exists(dst) and not overwrite:
        print("SKIP", dst, flush=True)
        return
    _check(src)
    t0 = time.time()
    r = RKNN(verbose=False)
    try:
        cfg = {"target_platform": TARGET}
        if float_input:
            # models already receive normalised inputs in the app; identity
            # mean/std keeps the graph numerically identical to ONNX
            cfg["mean_values"] = [[0, 0, 0]]
            cfg["std_values"] = [[1, 1, 1]]
        ret = r.config(**cfg)
        if ret != 0:
            raise RuntimeError("config failed (%s)" % ret)
        ret = r.load_onnx(model=src, inputs=[input_name], input_size_list=[input_shape])
        if ret != 0:
            raise RuntimeError("load_onnx failed (%s)" % ret)
        ret = r.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError("build failed (%s)" % ret)
        ret = r.export_rknn(dst)
        if ret != 0:
            raise RuntimeError("export_rknn failed (%s)" % ret)
        print("WROTE %s %d bytes %.1fs" % (dst, os.path.getsize(dst), time.time() - t0), flush=True)
    finally:
        r.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--insightface-dir", required=True)
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--rapidocr-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = args.out
    ocr_out = os.path.join(out, "ocr_rknn")
    os.makedirs(ocr_out, exist_ok=True)
    kw = dict(overwrite=args.overwrite)

    # InsightFace buffalo_l
    convert(os.path.join(args.insightface_dir, "det_10g.onnx"),
            os.path.join(out, "det_10g.rknn"), "input.1", [1, 3, 640, 640], **kw)
    convert(os.path.join(args.insightface_dir, "w600k_r50.onnx"),
            os.path.join(out, "w600k_r50.rknn"), "input.1", [1, 3, 112, 112], **kw)

    # CLIP image / text encoders
    convert(os.path.join(args.clip_dir, "vit-b-16.img.fp32.onnx"),
            os.path.join(out, "clip_img.rknn"), "image", [1, 3, 224, 224], **kw)
    # text encoder input is int64 token ids: do NOT set mean/std for it
    convert(os.path.join(args.clip_dir, "vit-b-16.txt.fp32.onnx"),
            os.path.join(out, "clip_txt.rknn"), "text", [1, 52], float_input=False, **kw)

    # RapidOCR PP-OCRv4 det / rec / cls
    det = os.path.join(args.rapidocr_dir, "ch_PP-OCRv4_det_infer.onnx")
    for bh, bw in DET_BUCKETS:
        convert(det, os.path.join(ocr_out, "det_%dx%d.rknn" % (bh, bw)),
                "x", [1, 3, bh, bw], **kw)
    rec = os.path.join(args.rapidocr_dir, "ch_PP-OCRv4_rec_infer.onnx")
    for w in REC_WIDTHS:
        convert(rec, os.path.join(ocr_out, "rec_%d.rknn" % w),
                "x", [1, 3, 48, w], **kw)
    cls = os.path.join(args.rapidocr_dir, "ch_ppocr_mobile_v2.0_cls_infer.onnx")
    convert(cls, os.path.join(ocr_out, "cls_48x192.rknn"),
            "x", [1, 3, 48, 192], **kw)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
