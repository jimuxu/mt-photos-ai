# -*- coding: utf-8 -*-
"""RKNN (Rockchip RK3566 NPU) accelerated OCR engine for mt-photos-ai.

Drop-in replacement for rapidocr_onnxruntime.RapidOCR:
  - PP-OCRv4 det / rec and the mobile cls model run on the NPU via RKNNLite
  - preprocess / postprocess are reused from the rapidocr package so the
    returned boxes/texts/scores keep the exact same format
  - every stage falls back to the original onnxruntime CPU path on failure

Because RKNN needs fixed input shapes:
  - det runs on a fixed-size canvas picked from a small set of aspect-ratio
    buckets; the image is resized directly onto the closest bucket, so boxes
    map back linearly
  - rec runs on the smallest compiled width bucket that can hold the line
  - cls runs at its native fixed 1x3x48x192 shape
"""
import math
import os
import threading
import time

import cv2
import numpy as np

from rapidocr_onnxruntime.main import RapidOCR

RKNN_DEVICE = os.getenv("RKNN_DEVICE", "on") == "on"
MODEL_DIR = os.getenv(
    "OCR_RKNN_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "ocr_rknn"),
)

# (H, W) candidates for the det model. The image is resized directly
# (stretched) onto the closest-aspect bucket, so boxes map back linearly.
DET_BUCKETS = [
    (736, 736),    # 1:1
    (736, 992),    # 4:3 landscape
    (736, 1056),   # A4 landscape
    (736, 1184),   # 16:10 landscape
    (736, 1312),   # 16:9 landscape
    (736, 1568),   # ~2.13:1 landscape
    (992, 736),    # 3:4 portrait
    (1056, 736),   # A4 portrait
    (1120, 736),   # 2:3 portrait
    (1312, 736),   # 9:16 portrait
    (1600, 736),   # 9:19.5 portrait
]
REC_H = 48
REC_WIDTHS = [192, 256, 320, 384, 480, 576, 704, 832, 960, 1152, 1344, 1600]


class _Lite(object):
    def __init__(self, path):
        from rknnlite.api import RKNNLite

        self.path = path
        self.lock = threading.Lock()
        self.lite = RKNNLite()
        if self.lite.load_rknn(path) != 0:
            raise RuntimeError("load_rknn failed: %s" % path)
        if self.lite.init_runtime() != 0:
            raise RuntimeError("init_runtime failed: %s" % path)

    def infer(self, x_nhwc):
        x = np.ascontiguousarray(x_nhwc, dtype=np.float32)
        with self.lock:
            outs = self.lite.inference(inputs=[x])
        if outs is None:
            raise RuntimeError("rknn inference returned None")
        return [np.asarray(o) for o in outs]


class _ModelPool(object):
    """Lazily loaded RKNNLite instances keyed by model file name."""

    def __init__(self):
        self._lites = {}
        self._lock = threading.Lock()
        self._broken = set()

    def get(self, fname):
        if fname in self._broken:
            return None
        with self._lock:
            lite = self._lites.get(fname)
            if lite is None:
                path = os.path.join(MODEL_DIR, fname)
                if not os.path.exists(path):
                    self._broken.add(fname)
                    return None
                try:
                    lite = _Lite(path)
                except Exception as e:
                    print("[ocr-rk] load %s failed (%r)" % (fname, e), flush=True)
                    self._broken.add(fname)
                    return None
                self._lites[fname] = lite
                print("[ocr-rk] loaded %s" % fname, flush=True)
            return lite

    def drop(self, fname):
        with self._lock:
            self._broken.add(fname)
            lite = self._lites.pop(fname, None)
        if lite is not None:
            try:
                lite.lite.release()
            except Exception:
                pass


_POOL = _ModelPool()


class DetRK(object):
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, orig):
        self.orig = orig
        # share the post processor so rapidocr's kwargs updates still apply
        self.postprocess_op = orig.postprocess_op

    @staticmethod
    def _pick_bucket(w, h):
        # closest aspect ratio in log space (handles portrait/landscape)
        la = math.log(w / float(h))
        return min(DET_BUCKETS, key=lambda s: abs(math.log(s[1] / float(s[0])) - la))

    def __call__(self, img):
        t0 = time.perf_counter()
        if img is None:
            raise ValueError("img is None")
        h, w = img.shape[:2]
        bh, bw = self._pick_bucket(w, h)
        # extremely unusual aspect ratios would be distorted too much by the
        # stretch resize; let the CPU path handle those rare cases
        if abs(math.log((w / float(h)) / (bw / float(bh)))) > 0.30:
            return self.orig(img)
        fname = "det_%dx%d.rknn" % (bh, bw)
        lite = _POOL.get(fname)
        if lite is None:
            return self.orig(img)
        try:
            resized = cv2.resize(img, (bw, bh))
            x = (resized.astype(np.float32) / 255.0 - self.MEAN) / self.STD
            outs = lite.infer(x[np.newaxis, :])
            preds = np.asarray(outs[0])
            # expected [1, 1, bh, bw]
            if preds.ndim != 4 or preds.shape[2] != bh or preds.shape[3] != bw:
                raise RuntimeError("unexpected det output shape %s" % (preds.shape,))
            dt_boxes, _scores = self.postprocess_op(preds, (h, w))
            dt_boxes = self.orig.filter_tag_det_res(dt_boxes, (h, w))
            return dt_boxes, time.perf_counter() - t0
        except Exception as e:
            print("[ocr-rk] det %s failed (%r), fallback to CPU" % (fname, e), flush=True)
            _POOL.drop(fname)
            return self.orig(img)


class RecRK(object):
    def __init__(self, orig):
        self.orig = orig
        self.postprocess_op = orig.postprocess_op
        self.rec_batch_num = orig.rec_batch_num
        self.rec_image_shape = orig.rec_image_shape

    @staticmethod
    def _pick_width(need):
        for wb in REC_WIDTHS:
            if wb >= need:
                return wb
        return None

    def _norm(self, img, wb):
        h, w = img.shape[:2]
        need = int(REC_H * w / float(h))
        resized_w = max(1, min(need, wb))
        resized = cv2.resize(img, (resized_w, REC_H))
        resized = resized.astype(np.float32).transpose((2, 0, 1)) / 255.0
        resized = (resized - 0.5) / 0.5
        pad = np.zeros((3, REC_H, wb), dtype=np.float32)
        pad[:, :, :resized_w] = resized
        return pad

    def _fallback_one(self, img):
        h, w = img.shape[:2]
        need = max(1, int(REC_H * w / float(h)))
        pad = self._norm(img, need)
        preds = self.orig.session(pad[np.newaxis, :])[0]
        return self.postprocess_op(preds)[0]

    def __call__(self, img_list):
        if isinstance(img_list, np.ndarray):
            img_list = [img_list]
        n = len(img_list)
        rec_res = [("", 0.0)] * n
        elapse = 0.0
        for i, img in enumerate(img_list):
            h, w = img.shape[:2]
            need = max(1, int(REC_H * w / float(h)))
            wb = self._pick_width(need)
            lite = _POOL.get("rec_%d.rknn" % wb) if wb is not None else None
            if lite is None:
                t = time.time()
                rec_res[i] = self._fallback_one(img)
                elapse += time.time() - t
                continue
            try:
                t = time.time()
                pad = self._norm(img, wb)
                nhwc = np.ascontiguousarray(np.transpose(pad, (1, 2, 0))[np.newaxis, :])
                outs = lite.infer(nhwc)
                preds = np.asarray(outs[0])
                if preds.ndim != 3:
                    raise RuntimeError("unexpected rec output shape %s" % (preds.shape,))
                rec_res[i] = self.postprocess_op(preds[:1])[0]
                elapse += time.time() - t
            except Exception as e:
                print("[ocr-rk] rec_%s failed (%r), fallback to CPU" % (wb, e), flush=True)
                _POOL.drop("rec_%d.rknn" % wb)
                t = time.time()
                rec_res[i] = self._fallback_one(img)
                elapse += time.time() - t
        return rec_res, elapse


class ClsRK(object):
    def __init__(self, orig):
        self.orig = orig
        self.cls_image_shape = orig.cls_image_shape
        self.cls_thresh = orig.cls_thresh
        self.postprocess_op = orig.postprocess_op

    def __call__(self, img_list):
        if isinstance(img_list, np.ndarray):
            img_list = [img_list]
        img_list = list(img_list)
        cls_res = []
        elapse = 0.0
        lite = _POOL.get("cls_48x192.rknn")
        if lite is None:
            return self.orig(img_list)
        for i, im in enumerate(img_list):
            try:
                t = time.time()
                norm = self.orig.resize_norm_img(im)  # [3, 48, 192]
                nhwc = np.ascontiguousarray(np.transpose(norm, (1, 2, 0))[np.newaxis, :])
                outs = lite.infer(nhwc)
                probs = np.asarray(outs[0]).reshape(1, -1)
                label, score = self.postprocess_op(probs)[0]
                elapse += time.time() - t
            except Exception as e:
                print("[ocr-rk] cls failed (%r), fallback to CPU" % (e,), flush=True)
                _POOL.drop("cls_48x192.rknn")
                return self.orig(img_list)
            cls_res.append([label, score])
            if "180" in label and score > self.cls_thresh:
                img_list[i] = cv2.rotate(img_list[i], 1)
        return img_list, cls_res, elapse


class RapidOCR_RK(RapidOCR):
    """RapidOCR with det/rec/cls running on RKNN NPU when models are present."""

    def __init__(self, config_path=None, **kwargs):
        super(RapidOCR_RK, self).__init__(config_path=config_path, **kwargs)
        if RKNN_DEVICE:
            self.text_det = DetRK(self.text_det)
            self.text_rec = RecRK(self.text_rec)
            self.text_cls = ClsRK(self.text_cls)
            print("[ocr-rk] NPU OCR enabled, models dir=%s" % MODEL_DIR, flush=True)
        else:
            print("[ocr-rk] RKNN_DEVICE=off, using onnxruntime CPU", flush=True)
