#!/bin/sh
# RKNN runtime expects /dev/dri/renderD129 inside containers; map it to the real NPU node.
if [ -e /dev/dri/renderD128 ] && [ ! -e /dev/dri/renderD129 ]; then
    ln -sf /dev/dri/renderD128 /dev/dri/renderD129 2>/dev/null
fi
exec python3 /app/watchdog.py
