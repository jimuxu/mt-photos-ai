# MT Photos AI server tuned for Intel Gemini Lake / J4125 (UHD Graphics 600)
# builds on devfox101/mt-photos-ai:1.5.0 (merged CLIP + OCR + InsightFace, OpenVINO)
#
#   - bundles the older fnOS OpenCL runtime (intel-opencl-icd-legacy1 24.35,
#     IGC 1.0.17537, opencl-clang 14) because the newer runtime bundled in the
#     base image hangs this iGPU (i915 GPU HANG / clWaitForEvents -14)
#   - forces CLIP to GPU (OpenVINO AUTO falls back to CPU on this box)
#   - runs InsightFace det_10g / w600k_r50 directly on OpenVINO GPU with
#     static input shapes (the legacy OpenCL driver rejects dynamic shapes)
#   - CMD uses watchdog.py instead of server.py directly
FROM devfox101/mt-photos-ai:1.5.0
USER root
COPY rootfs/ /
COPY app/clip.py /app/utils/clip.py
COPY app/server.py /app/server.py
COPY app/ov_session.py /app/ov_session.py
COPY app/watchdog.py /app/watchdog.py
RUN printf '%s\n' '/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl_legacy1.so' > /etc/OpenCL/vendors/intel.icd \
 && rm -f /etc/OpenCL/vendors/intel_legacy1.icd \
 && echo '/usr/local/lib' > /etc/ld.so.conf.d/zz-legacy-igc.conf \
 && ldconfig \
 && python3 -c "import ast; [ast.parse(open(f).read()) for f in ['/app/server.py','/app/ov_session.py','/app/utils/clip.py','/app/watchdog.py']]" \
 && echo BUILD_OK
ENV CLIP_DEVICE=GPU
CMD ["python3", "/app/watchdog.py"]
