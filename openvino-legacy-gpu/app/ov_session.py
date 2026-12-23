"""OpenVINO-backed drop-in session for insightface (onnxruntime-compatible subset).

Why this exists:
  On Intel Gemini Lake / J4125 hosts (UHD Graphics 600, e.g. fnOS) the OpenVINO GPU plugin
  only compiles models with static input shapes through the legacy OpenCL
  driver.  insightface's buffalo_l ONNX models have dynamic dims, so the
  onnxruntime OpenVINO EP fails with "Program build failed".  This wrapper
  fixes the input shapes (det_10g -> 1x3x640x640, w600k_r50 -> 1x3x112x112)
  and runs the models directly through OpenVINO on GPU (with CPU fallback).
"""
import os
import threading
import numpy as np
from openvino.runtime import Core

STATIC_SHAPES = {
    "det_10g": [1, 3, 640, 640],
    "w600k_r50": [1, 3, 112, 112],
}


class _TensorInfo:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class OVSession:
    def __init__(self, model_path, providers=None, provider_options=None, **kwargs):
        self.model_path = model_path
        self._providers = providers or ["OpenVINOExecutionProvider"]
        self._provider_options = provider_options or [{}]
        device = "GPU"
        try:
            opts = self._provider_options[0] if isinstance(self._provider_options, (list, tuple)) else self._provider_options
            if isinstance(opts, dict) and opts.get("device_type"):
                device = str(opts["device_type"]).upper()
        except Exception:
            pass
        if device not in ("GPU", "CPU"):
            device = "GPU"

        base = os.path.basename(model_path)
        core = Core()
        model = core.read_model(model_path)
        inp = model.input(0)
        in_name = sorted(inp.get_names())[0]
        pshape = inp.get_partial_shape()
        static = None
        for key, shape in STATIC_SHAPES.items():
            if key in base:
                static = shape
                break
        if pshape.is_dynamic and static is not None:
            model.reshape({in_name: static})
            dims = list(static)
        elif pshape.is_dynamic:
            dims = [d.get_length() if d.is_static else 1 for d in pshape]
        else:
            dims = list(pshape.to_shape())
        self._batch = dims[0] if dims else 1
        self._input = _TensorInfo(in_name, dims)
        self._outputs = []
        for o in model.outputs:
            try:
                oname = o.get_any_name()
            except Exception:
                oname = sorted(o.get_names())[0] if o.get_names() else "out"
            self._outputs.append(_TensorInfo(oname, [d.get_length() if d.is_static else -1 for d in o.get_partial_shape()]))

        self._lock = threading.Lock()
        self._compiled = None
        self.device = None
        for dev in ([device, "CPU"] if device == "GPU" else ["CPU"]):
            try:
                self._compiled = core.compile_model(model, dev)
                self.device = list(self._compiled.get_property("EXECUTION_DEVICES"))
                print("[ov_session] %s -> %s input=%s" % (base, self.device, dims), flush=True)
                break
            except Exception as e:
                print("[ov_session] %s compile on %s failed: %s" % (base, dev, str(e).strip().splitlines()[-1]), flush=True)
        if self._compiled is None:
            raise RuntimeError("failed to compile " + base)

    # ---- onnxruntime.InferenceSession compatible subset ----
    def get_inputs(self):
        return [self._input]

    def get_outputs(self):
        return list(self._outputs)

    def set_providers(self, providers=None, provider_options=None):
        if providers is not None:
            self._providers = providers
        if provider_options is not None:
            self._provider_options = provider_options

    def run(self, output_names, input_feed, run_options=None):
        arr = None
        for k, v in input_feed.items():
            arr = v
            break
        arr = np.asarray(arr)
        with self._lock:
            if arr.ndim >= 1 and self._batch and arr.shape[0] != self._batch:
                chunks = []
                for i in range(0, arr.shape[0], self._batch):
                    out = self._compiled(arr[i:i + self._batch])
                    chunks.append([np.array(out[o]) for o in self._compiled.outputs])
                return [np.concatenate([c[j] for c in chunks], axis=0) for j in range(len(self._compiled.outputs))]
            out = self._compiled(arr)
            return [np.array(out[o]) for o in self._compiled.outputs]
