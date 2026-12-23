# watchdog

Small PID1 wrapper used by the custom variants in this repository.

It starts `python3 /app/server.py` as a child process and samples the server
process tree every 60 seconds:

- CPU >= 80 % or memory >= 85 % (of cgroup limit or host MemTotal) for **10
  consecutive samples** -> kills the server process group and exits non-zero,
  so Docker's `--restart always` recreates the container.
- If the server exits on its own, watchdog exits non-zero as well (container
  restarts).
- SIGTERM/SIGINT are forwarded to the server process group.

Usage: copy `watchdog.py` into the image at `/app/watchdog.py` and set

```dockerfile
CMD ["python3", "/app/watchdog.py"]
```

It is bundled as `app/watchdog.py` in `openvino-legacy-gpu/` and `rk3566/`.
