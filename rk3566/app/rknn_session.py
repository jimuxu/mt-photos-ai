"""RKNNLite-backed drop-in replacement for insightface's onnxruntime session.

Used by mt-photos-ai on Rockchip NPU (RK3566/RK3568). Falls back to
onnxruntime CPU when the converted .rknn model is missing or fails to load.
"""
import os
import threading

import numpy as np

# ONNX file basename -> (input shape, output shapes)
KNOWN_MODELS = {
    "det_10g": ([1, 3, 640, 640],
                [[12800, 1], [3200, 1], [800, 1],
                 [12800, 4], [3200, 4], [800, 4],
                 [12800, 10], [3200, 10], [800, 10]]),
    "w600k_r50": ([1, 3, 112, 112], [[1, 512]]),
}


class _TensorInfo(object):
    def __init__(self, name, shape):
        self.name = name
        self.shape = tuple(shape)
        self.type = "float32"


def _rknn_path(onnx_path):
    return os.path.splitext(onnx_path)[0] + ".rknn"


class RKNNLiteSession(object):
    """Mimics onnxruntime.InferenceSession for insightface model_zoo."""

    def __init__(self, model_path, providers=None, provider_options=None, **kwargs):
        self.model_path = model_path
        self._providers = providers or ["CPUExecutionProvider"]
        self._provider_options = provider_options or [{}]
        self._lock = threading.Lock()
        self._lite = None
        self._fallback = None

        base = os.path.splitext(os.path.basename(model_path))[0]
        in_name, out_names, out_shapes, in_shape = self._describe(model_path)
        if base in KNOWN_MODELS:
            k_in, k_out = KNOWN_MODELS[base]
            if in_shape is None or any(d is None for d in in_shape):
                in_shape = list(k_in)
            if out_shapes is None:
                out_names = ["out_%d" % i for i in range(len(k_out))]
                out_shapes = k_out
        if in_shape is None:
            in_shape = [1, 3, 112, 112]
        if out_names is None:
            out_names, out_shapes = ["output"], [[1, 512]]
        self._in_name = in_name
        self._in_shape = in_shape
        self._inputs = [_TensorInfo(in_name, in_shape)]
        self._outputs = [_TensorInfo(n, s) for n, s in zip(out_names, out_shapes)]

        rknn_path = _rknn_path(model_path)
        if os.path.exists(rknn_path) and os.getenv("RKNN_DEVICE", "on") == "on":
            try:
                from rknnlite.api import RKNNLite
                lite = RKNNLite()
                if lite.load_rknn(rknn_path) != 0:
                    raise RuntimeError("load_rknn failed")
                if lite.init_runtime() != 0:
                    raise RuntimeError("init_runtime failed")
                self._lite = lite
                print("[rknn] %s -> %s input=%s" % (os.path.basename(model_path),
                                                   os.path.basename(rknn_path), in_shape), flush=True)
            except Exception as e:
                print("[rknn] %s failed (%r), falling back to onnxruntime" % (rknn_path, e), flush=True)
                self._lite = None

        if self._lite is None:
            import onnxruntime
            self._fallback = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            print("[rknn] %s using onnxruntime CPU" % os.path.basename(model_path), flush=True)

    @staticmethod
    def _describe(model_path):
        in_name, out_names, out_shapes, in_shape = "input.1", None, None, None
        try:
            import onnx
            m = onnx.load(model_path)
            in_cfg = m.graph.input[0]
            in_name = in_cfg.name
            in_shape = [d.dim_value if d.dim_value else None for d in in_cfg.type.tensor_type.shape.dim]
            out_names, out_shapes = [], []
            for o in m.graph.output:
                out_names.append(o.name)
                out_shapes.append([d.dim_value if d.dim_value else None
                                   for d in o.type.tensor_type.shape.dim])
        except Exception as e:
            print("[rknn] onnx introspect failed: %r" % (e,), flush=True)
        return in_name, out_names, out_shapes, in_shape

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def set_providers(self, providers=None, provider_options=None):
        return None

    def run(self, output_names, input_feed, run_options=None):
        if self._fallback is not None:
            return self._fallback.run(output_names, input_feed, run_options)

        x = np.asarray(input_feed[self._in_name], dtype=np.float32)
        if x.ndim != 4:
            raise RuntimeError("rknn session expects 4D NCHW input, got %s" % (x.shape,))
        cur = x[0:1]
        cur = np.ascontiguousarray(np.transpose(cur, (0, 2, 3, 1)))  # RKNN runtime wants NHWC
        with self._lock:
            r = self._lite.inference(inputs=[cur])
        if r is None:
            raise RuntimeError("rknn inference returned None")
        return [np.asarray(o) for o in r]
