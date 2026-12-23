#!/usr/bin/env python3
"""Built-in watchdog for mt-photos-ai.

Runs the API server as a child process and samples its CPU / RSS every minute.
If CPU >= 80% or memory >= 85% for 10 consecutive samples, the server process
group is killed; the container exits and Docker's restart policy ("always")
brings it back up.
"""
import os
import signal
import subprocess
import sys
import time

SERVER_CMD = ["python3", "/app/server.py"]
INTERVAL = 60
CPU_LIMIT = 80.0
MEM_LIMIT = 85.0
LIMIT_COUNT = 10
HZ = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def log(msg):
    print("[watchdog] %s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def read_mem_total():
    for path in ("/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                v = f.read().strip()
            if v.isdigit():
                n = int(v)
                if 0 < n < (1 << 60):
                    return n
        except OSError:
            pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def read_ppid_map():
    children = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % name) as f:
                data = f.read()
        except OSError:
            continue
        lp = data.rfind(")")
        if lp < 0:
            continue
        fields = data[lp + 2:].split()
        if len(fields) < 2:
            continue
        try:
            ppid = int(fields[1])
            children.setdefault(ppid, []).append(int(name))
        except ValueError:
            continue
    return children


def process_tree(root_pid):
    children = read_ppid_map()
    out, stack = [], [root_pid]
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, []))
    return out


def read_proc_stat(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            data = f.read()
        lp = data.rfind(")")
        fields = data[lp + 2:].split()
        ticks = int(fields[11]) + int(fields[12])  # utime + stime
        rss = int(fields[21]) * PAGE
        return ticks, rss
    except (OSError, ValueError, IndexError):
        return None, None


def sample(root_pid):
    total_ticks = 0
    total_rss = 0
    for pid in process_tree(root_pid):
        t, r = read_proc_stat(pid)
        if t is not None:
            total_ticks += t
            total_rss += r
    return total_ticks, total_rss, time.monotonic()


def main():
    log("starting server: %s" % " ".join(SERVER_CMD))
    child = subprocess.Popen(SERVER_CMD, start_new_session=True)

    def forward(signum, frame):
        log("received signal %s, stopping server" % signum)
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            child.wait(timeout=15)
        except Exception:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except OSError:
                pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)

    mem_total = read_mem_total()
    prev = None
    count = 0
    while True:
        cur = sample(child.pid)
        if prev is not None:
            dt = cur[2] - prev[2]
            cpu = (cur[0] - prev[0]) / HZ / dt * 100.0 if dt > 0 else 0.0
            mem = cur[1] / mem_total * 100.0 if mem_total else 0.0
            high = cpu >= CPU_LIMIT or mem >= MEM_LIMIT
            if high:
                count += 1
                if count >= LIMIT_COUNT:
                    log("HIGH cpu=%.1f%% mem=%.1f%% for %d samples -> kill server, container will restart"
                        % (cpu, mem, count))
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        child.wait(timeout=10)
                    except Exception:
                        pass
                    sys.exit(1)
                if count == 1:
                    log("high usage start: cpu=%.1f%% mem=%.1f%% (1/%d)" % (cpu, mem, LIMIT_COUNT))
            elif count > 0:
                log("back to normal: cpu=%.1f%% mem=%.1f%% (had %d)" % (cpu, mem, count))
                count = 0
        prev = cur

        try:
            rc = child.wait(timeout=INTERVAL)
            log("server exited with code %s" % rc)
            sys.exit(1)
        except subprocess.TimeoutExpired:
            pass


if __name__ == "__main__":
    main()
