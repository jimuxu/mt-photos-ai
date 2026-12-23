# Preparing `rootfs/`

`rootfs/` holds the fnOS legacy Intel OpenCL runtime (not committed here because
the binaries are third-party, ~230 MB).  Put the following files into
`openvino-legacy-gpu/rootfs/` keeping their absolute paths (copy them from a
working fnOS / J4125 host that runs the legacy driver, e.g. via
`docker cp <container>:/usr/... ./rootfs/usr/...`):

```
usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl_legacy1.so
usr/lib/x86_64-linux-gnu/libocloc_legacy1.so
usr/local/lib/libiga64.so
usr/local/lib/libiga64.so.1
usr/local/lib/libigc.so
usr/local/lib/libigc.so.1
usr/local/lib/libigdfcl.so
usr/local/lib/libigdfcl.so.1
usr/local/lib/libopencl-clang.so.14
```

The Dockerfile replaces `/etc/OpenCL/vendors/intel.icd` with the legacy ICD and
adds `/usr/local/lib` to ld.so.conf so the legacy IGC is picked up at runtime.
