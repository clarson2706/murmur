"""Live dashboard: a small local web page with real-time stats while Murmur runs.

Serves on 127.0.0.1 only (nothing leaves the machine), opens in a small app-style window, and goes
away when the run ends. Disable with --no-dash or MURMUR_NO_DASH=1.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__

UPDATE_HZ = 30     # how often live numbers (GPU, speed, progress) refresh
SAMPLE_S = 1.0     # how often the history graphs get a point
RATE_WINDOW_S = 6  # the "now" speed is averaged over this long (batched output arrives in bursts)
HISTORY = 240
CLOSE_GRACE_S = 2.5  # how long the finished state stays on screen before the window closes
MIN_VISIBLE_S = 12.0  # the window stays up at least this long after opening, so a quick run can still be seen


class _Nvml:
    """GPU stats straight from the driver's NVML library: microseconds per read, so 30 Hz is free
    (launching nvidia-smi takes ~100 ms). Falls back to nvidia-smi if the library isn't there."""

    def __init__(self):
        import ctypes
        names = (["nvml.dll", r"C:\Windows\System32\nvml.dll", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"]
                 if os.name == "nt" else ["libnvidia-ml.so.1"])
        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if lib is None or lib.nvmlInit_v2() != 0:
            raise OSError("NVML not available")
        h = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
            raise OSError("no GPU")
        self.c, self.lib, self.h = ctypes, lib, h
        buf = ctypes.create_string_buffer(96)
        lib.nvmlDeviceGetName(h, buf, 96)
        self.name = buf.value.decode(errors="replace")

        class Util(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        class Mem(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
        self.Util, self.Mem = Util, Mem

    def read(self) -> dict:
        c, lib, h = self.c, self.lib, self.h
        u, m, t, p = self.Util(), self.Mem(), c.c_uint(), c.c_uint()
        lib.nvmlDeviceGetUtilizationRates(h, c.byref(u))
        lib.nvmlDeviceGetMemoryInfo(h, c.byref(m))
        lib.nvmlDeviceGetTemperature(h, 0, c.byref(t))
        lib.nvmlDeviceGetPowerUsage(h, c.byref(p))
        return {"name": self.name, "util": float(u.gpu), "mem_used": m.used / 1048576, "mem_total": m.total / 1048576,
                "temp": float(t.value), "power": p.value / 1000}


def _gpu_stats() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # no console flash
        out = subprocess.run(
            [exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
            creationflags=flags).stdout.strip().splitlines()[0].split(",")
        name, util, used, total, temp, power = (x.strip() for x in out)
        num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None  # noqa: E731
        return {"name": name, "util": num(util), "mem_used": num(used), "mem_total": num(total),
                "temp": num(temp), "power": num(power)}
    except Exception:
        return None


class Dash:
    def __init__(self, model: str = "", device: str = "", files_total: int = 0):
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.s = {"version": __version__, "phase": "starting", "model": model, "device": device,
                  "files_total": files_total, "file_index": 0, "file": "", "file_dur": 0.0, "audio_pos": 0.0,
                  "words": 0, "segments": 0, "total_words": 0, "total_audio": 0.0, "speakers": 0,
                  "labelling": False, "recent": [], "done": [], "peak_rt": 0.0, "queue": []}
        self.history: deque = deque(maxlen=HISTORY)
        self._marks: deque = deque()  # (wall time, audio position) for the windowed speed
        self._file_t = self.t0
        self._stop = threading.Event()
        self.server = None
        self.url = ""
        self._opened = time.time()
        self._window = None  # (process, profile dir) of the app window we opened, so we can close it

    # ---- updates from the run (all cheap; called from the transcription loop)
    def phase(self, name: str, **kw) -> None:
        with self.lock:
            self.s.update(phase=name, **kw)

    def set_queue(self, names: list[str]) -> None:
        with self.lock:
            self.s["queue"] = list(names)

    def file_start(self, index: int, name: str, duration: float) -> None:
        with self.lock:
            self.s.update(phase="transcribing", file_index=index, file=name, file_dur=duration,
                          audio_pos=0.0, words=0, segments=0, labelling=False, recent=[])
            self._marks.clear()
            self._file_t = time.time()
            self._marks.append((self._file_t, 0.0))

    def segment(self, start: float, end: float, text: str) -> None:
        n = len(text.split())
        now = time.time()
        with self.lock:
            self.s["words"] += n
            self.s["total_words"] += n
            self.s["segments"] += 1
            self.s["audio_pos"] = max(self.s["audio_pos"], end)
            self.s["recent"] = (self.s["recent"] + [{"t": start, "text": text.strip()}])[-4:]
            self._marks.append((now, self.s["audio_pos"]))

    def labelling(self, on: bool) -> None:
        with self.lock:
            self.s["labelling"] = on

    def file_done(self, duration: float, elapsed: float, speakers: int = 0) -> None:
        with self.lock:
            self.s["labelling"] = False
            self.s["total_audio"] += duration
            self.s["speakers"] = speakers
            self.s["audio_pos"] = duration
            self.s["done"] = (self.s["done"] + [{
                "name": self.s["file"], "dur": duration, "rt": duration / elapsed if elapsed else 0,
                "words": self.s["words"], "speakers": speakers}])[-8:]

    def finish(self) -> None:
        with self.lock:
            self.s["phase"] = "complete"
            self.s["labelling"] = False
        # the page shows COMPLETE for a moment (and a short run's window stays up long enough to be seen)
        time.sleep(max(CLOSE_GRACE_S, MIN_VISIBLE_S - (time.time() - self._opened)) if self._window else CLOSE_GRACE_S)

    def fail(self) -> None:
        with self.lock:
            self.s["phase"] = "stopped"

    # ---- snapshots
    def _rt_now(self) -> float:
        now = time.time()
        while len(self._marks) > 2 and now - self._marks[1][0] > RATE_WINDOW_S:
            self._marks.popleft()
        if self.s["phase"] != "transcribing" or len(self._marks) < 2:
            return 0.0
        (t1, a1), (t2, a2) = self._marks[0], (now, self._marks[-1][1])
        return max(0.0, (a2 - a1) / (t2 - t1)) if t2 > t1 else 0.0

    def snapshot(self) -> dict:
        with self.lock:
            s = dict(self.s)
            s["rt_now"] = self._rt_now()
            wall = time.time() - self._file_t
            s["rt_file"] = s["audio_pos"] / wall if wall > 0 and s["phase"] == "transcribing" else 0.0
            s["elapsed"] = time.time() - self.t0
            s["history"] = list(self.history)
        s["gpu"] = self.gpu
        return s

    gpu: dict | None = None

    def _sampler(self) -> None:
        try:
            nvml = _Nvml()
        except Exception:
            nvml = None
        period, next_point = 1.0 / UPDATE_HZ, 0.0
        while not self._stop.is_set():
            now = time.time()
            try:
                self.gpu = nvml.read() if nvml else (_gpu_stats() if now >= next_point else self.gpu)
            except Exception:
                self.gpu = None
            if now >= next_point:   # the history graphs get one point a second
                next_point = now + SAMPLE_S
                with self.lock:
                    rt = self._rt_now()
                    self.s["peak_rt"] = max(self.s["peak_rt"], rt)
                    g = self.gpu or {}
                    self.history.append({"t": round(now - self.t0, 1), "rt": round(rt, 1),
                                         "util": g.get("util"), "mem": g.get("mem_used"),
                                         "words": self.s["total_words"]})
            self._stop.wait(max(0.0, period - (time.time() - now)))

    # ---- server
    def start(self, open_window: bool = True) -> str:
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def do_GET(self):
                host = (self.headers.get("Host") or "").split(":")[0]
                if host not in ("127.0.0.1", "localhost"):  # not reachable by DNS-rebinding tricks
                    self.send_error(403)
                    return
                if self.path.startswith("/state"):
                    body, ctype = json.dumps(dash.snapshot()).encode(), "application/json"
                elif self.path in ("/", "/index.html"):
                    body, ctype = PAGE.encode("utf-8"), "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True, name="dash-http").start()
        threading.Thread(target=self._sampler, daemon=True, name="dash-sample").start()
        if open_window:
            self._window = _open_small_window(self.url)
            self._opened = time.time()
        return self.url

    def stop(self) -> None:
        self._stop.set()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self._window:
            _close_window(*self._window)
            self._window = None


def _close_window(proc, profile: str) -> None:
    """End the app window's whole process tree, then delete its throwaway profile."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                           timeout=10, creationflags=0x08000000)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    shutil.rmtree(profile, ignore_errors=True)


def _open_small_window(url: str):
    """A compact app-style window (no tabs or address bar) if Edge/Chrome is around, else the default browser.

    It gets its own throwaway profile, which makes it a separate browser process that we can close when the
    run ends. Returns (process, profile dir), or None if we can't close what we opened.
    """
    size = ["--window-size=600,940", "--window-position=40,40"]
    cands = []
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
            if base:
                cands += [os.path.join(base, r"Microsoft\Edge\Application\msedge.exe"),
                          os.path.join(base, r"Google\Chrome\Application\chrome.exe")]
    else:
        cands = [shutil.which(n) for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")]
    for exe in cands:
        if exe and os.path.exists(exe):
            profile = tempfile.mkdtemp(prefix="murmur-dash-")
            try:
                proc = subprocess.Popen(
                    [exe, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
                     "--no-default-browser-check", *size],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=os.name != "nt")
                return proc, profile
            except OSError:
                shutil.rmtree(profile, ignore_errors=True)
    webbrowser.open(url)
    return None


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>MURMUR // LIVE</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#070b14;--tx:#e8eefc;--dim:#7d8aa6;--blue:#4c8dff;--cy:#6cc6ff;--vi:#8b6cff;--or:#ff8a3d;--gr:#34d399;--rd:#ff6b6b;
--card:rgba(22,30,50,.58);--ln:rgba(255,255,255,.075)}
*{box-sizing:border-box;margin:0}
html,body{height:100%}
body{background:
 radial-gradient(520px 420px at 8% 4%,rgba(60,110,255,.30),transparent 70%),
 radial-gradient(460px 520px at 104% 52%,rgba(255,120,40,.26),transparent 70%),
 radial-gradient(500px 360px at 70% 108%,rgba(70,90,200,.20),transparent 70%),var(--bg);
 color:var(--tx);font:12px/1.35 "Segoe UI Variable","Segoe UI",system-ui,sans-serif;display:flex;overflow-x:hidden}
nav{width:54px;flex:none;position:sticky;top:0;height:100vh;display:flex;flex-direction:column;align-items:center;gap:8px;padding:14px 0;
 background:linear-gradient(180deg,rgba(255,255,255,.05),rgba(255,255,255,.02));border-right:1px solid var(--ln);backdrop-filter:blur(14px)}
nav .ic{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;color:var(--dim)}
nav .ic.on{background:linear-gradient(135deg,#2f6bff,#4c8dff);color:#fff;box-shadow:0 6px 18px rgba(60,120,255,.55)}
nav svg{width:17px;height:17px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
nav .sp{flex:1}
main{flex:1;min-width:0;padding:14px 14px 18px;display:grid;grid-template-columns:1fr 1fr;gap:10px;align-content:start}
.card{background:linear-gradient(160deg,rgba(255,255,255,.075),rgba(255,255,255,.02) 55%),var(--card);border:1px solid var(--ln);border-radius:16px;
 padding:12px 13px;position:relative;backdrop-filter:blur(16px);box-shadow:0 10px 30px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.06);min-width:0}
.h{display:flex;justify-content:space-between;align-items:center;font-size:12px;font-weight:600;margin-bottom:8px}
.h small{font-weight:400;color:var(--dim);font-size:10px}
.mut{color:var(--dim);font-size:10.5px}
.sm{font-size:10px;color:var(--dim)}
canvas{display:block;width:100%}
.hello .g{color:var(--dim);font-size:11px}
.hello .n{font-size:21px;font-weight:700;margin:1px 0 4px;letter-spacing:.02em}
.hello .s{color:var(--dim);font-size:10.5px}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:9.5px;padding:2px 8px;border-radius:99px;background:rgba(255,255,255,.07);color:var(--tx)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--gr);box-shadow:0 0 9px var(--gr);animation:p 1.3s infinite}
@keyframes p{50%{opacity:.3}}
.right{text-align:right}.right .d{font-size:12px;font-weight:600}.right .w{color:var(--dim);font-size:10px}
.big{font-size:30px;font-weight:700;line-height:1;margin:6px 0 2px}
.big u{text-decoration:none;font-size:13px;color:var(--cy);font-weight:600;margin-left:3px}
.ringbox{position:relative;width:104px;height:104px;margin:2px auto 0}.ringbox canvas{position:absolute;left:-18px;top:-18px;width:calc(100% + 36px);height:calc(100% + 36px);pointer-events:none}
.ringbox .c{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.ringbox .c b{font-size:21px;line-height:1.05;letter-spacing:.01em}.ringbox .c span{font-size:9px;color:var(--dim)}
.two{display:flex;justify-content:space-between;margin-top:6px}.two div{text-align:center;flex:1}.two b{display:block;font-size:15px}
.hr{height:1px;background:var(--ln);margin:6px 0}
.row{display:flex;align-items:center;gap:8px;padding:5px 0;border-top:1px solid var(--ln)}.row:first-of-type{border-top:0}
.row .ck{width:15px;height:15px;border-radius:50%;flex:none;display:grid;place-items:center;border:1.5px solid var(--dim);font-size:9px;color:transparent}
.row.done .ck{background:var(--blue);border-color:var(--blue);color:#fff}.row.cur .ck{border-color:var(--blue);box-shadow:0 0 0 3px rgba(76,141,255,.25)}
.row .t{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:11px}
.row.done .t{color:var(--dim)}
.badge{font-size:9px;padding:1px 6px;border-radius:5px;flex:none}
.b-d{color:var(--gr);background:rgba(52,211,153,.12)}.b-c{color:var(--or);background:rgba(255,138,61,.14)}.b-q{color:var(--dim);background:rgba(255,255,255,.06)}
.tiles{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px}
.tile{background:rgba(255,255,255,.055);border:1px solid var(--ln);border-radius:11px;padding:7px 4px 6px;text-align:center;min-width:0}
.tile svg{width:15px;height:15px;stroke:var(--cy);fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;margin-bottom:2px}
.tile b{display:block;font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.tile span{font-size:9px;color:var(--dim)}
.ev{display:flex;gap:8px;align-items:flex-start;padding:5px 0;border-top:1px solid var(--ln)}.ev:first-of-type{border-top:0}
.ev i{width:7px;height:7px;border-radius:50%;margin-top:4px;flex:none}
.ev .x{flex:1;min-width:0;font-size:10.5px;line-height:1.3;max-height:2.7em;overflow:hidden;color:var(--dim)}.ev:last-child .x{color:var(--tx)}
.ev em{font-style:normal;font-size:9.5px;color:var(--dim);flex:none;font-variant-numeric:tabular-nums}
.bar{height:5px;border-radius:3px;background:rgba(255,255,255,.08);overflow:hidden;margin:3px 0 7px}.bar i{display:block;height:100%;border-radius:3px;width:0}
.kv{display:flex;justify-content:space-between;font-size:10px;color:var(--dim)}.kv b{color:var(--tx);font-weight:600}
.span2{grid-column:span 2}
.lab{display:none;margin-left:6px;color:var(--or);background:rgba(255,138,61,.14);font-size:9px;padding:1px 6px;border-radius:5px;font-weight:600}
.lab.on{display:inline-block;animation:p 1.4s infinite}
</style></head><body>
<nav>
 <div class="ic on"><svg viewBox="0 0 24 24"><path d="M3 11l9-8 9 8v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/></svg></div>
 <div class="ic"><svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg></div>
 <div class="ic"><svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/></svg></div>
 <div class="ic"><svg viewBox="0 0 24 24"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg></div>
 <div class="ic"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.5-2-3.4-2.3 1a7 7 0 0 0-2-1.2L14 3h-4l-.6 2.7a7 7 0 0 0-2 1.2l-2.3-1-2 3.4 2 1.5a7 7 0 0 0 0 2.4l-2 1.5 2 3.4 2.3-1a7 7 0 0 0 2 1.2L10 21h4l.6-2.7a7 7 0 0 0 2-1.2l2.3 1 2-3.4-2-1.5c.1-.4.1-.8.1-1.2z"/></svg></div>
 <div class="sp"></div>
 <div class="ic"><svg viewBox="0 0 24 24"><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/><circle cx="12" cy="12" r="3.5"/></svg></div>
</nav>
<main>
 <div class="card hello"><div class="g" id="greet">Good evening,</div><div class="n">Murmur</div><div class="s" id="tag">Fast, accurate, private.</div>
  <canvas id="spark" style="height:46px;margin-top:8px"></canvas></div>
 <div class="card right"><div class="d" id="date">—</div><div class="w" id="wk">&nbsp;</div>
  <div class="big"><span id="rt">0</span><u>x</u></div><div class="mut">realtime speed</div><div class="hr"></div>
  <div class="kv"><span>AVG <b id="avg">—</b></span><span>PEAK <b id="peak">—</b></span></div>
  <div style="margin-top:8px"><span class="pill"><span class="dot" id="dot"></span><span id="stt">LINKING</span></span></div></div>

 <div class="card"><div class="h">Progress <small id="fof">&nbsp;</small></div>
  <div class="ringbox"><canvas id="r1"></canvas><div class="c"><b id="pct">0%</b><span id="pmsg">Waiting</span></div></div>
  <div class="two"><div><b id="wf">0</b><span class="sm">Words</span></div><div><b id="sg">0</b><span class="sm">Segments</span></div></div></div>
 <div class="card"><div class="h">Time Left <small id="fnm">&nbsp;</small></div>
  <div class="ringbox"><canvas id="r2"></canvas><div class="c"><b id="eta">—</b><span id="etas">ETA</span></div></div>
  <div class="two"><div><b id="aud">0:00</b><span class="sm">Audio</span></div><div><b id="el">0:00</b><span class="sm">Elapsed</span></div></div></div>

 <div class="card"><div class="h">Files <small id="fq">&nbsp;</small><span class="lab" id="lab">LABELLING</span></div><div id="queue"></div></div>
 <div class="card"><div class="h">Current Speed</div><div style="font-size:15px;font-weight:600;color:var(--cy)" id="mood">Idle</div>
  <canvas id="wave" style="height:70px;margin:6px 0 2px"></canvas><div class="kv"><span>file avg <b id="favg">—</b></span><span>now <b id="rt2">—</b></span></div></div>

 <div class="card"><div class="h">Throughput <small>last minute</small></div><canvas id="bars" style="height:104px"></canvas></div>
 <div class="card"><div class="h">Stats</div><div class="tiles" id="tiles"></div></div>

 <div class="card"><div class="h">Live Transcript <small id="nseg">&nbsp;</small></div><div id="recent"></div></div>
 <div class="card"><div class="h">GPU <small id="gname">&nbsp;</small></div>
  <div class="ringbox" style="width:84px;height:84px"><canvas id="r3"></canvas><div class="c"><b id="gu" style="font-size:17px">—</b><span>load</span></div></div>
  <div style="margin-top:8px"><div class="kv"><span>VRAM</span><b id="vram">—</b></div><div class="bar"><i id="vb" style="background:linear-gradient(90deg,#4c8dff,#8b6cff)"></i></div>
  <div class="kv"><span>Temp</span><b id="temp">—</b></div><div class="bar"><i id="tb" style="background:linear-gradient(90deg,#34d399,#ff8a3d)"></i></div>
  <div class="kv"><span>Power</span><b id="pw">—</b></div></div></div>
</main>
<script>
const $=id=>document.getElementById(id);
const ts=s=>{s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;return (h?h+':'+String(m).padStart(2,'0'):m)+':'+String(x).padStart(2,'0')};
const fmt=n=>Math.round(n).toLocaleString(),esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function cv(c){const r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}
 const g=c.getContext('2d');g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);return[g,w,h]}
function ring(id,p,c1,c2,lw){const c=$(id),[g,w,h]=cv(c),R=(Math.min(w,h)-36)/2-lw/2,cx=w/2,cy=h/2;
 g.lineWidth=lw;g.lineCap='round';g.strokeStyle='rgba(255,255,255,.08)';g.beginPath();g.arc(cx,cy,R,0,7);g.stroke();
 if(p<=0)return;const gr=g.createLinearGradient(0,0,w,h);gr.addColorStop(0,c1);gr.addColorStop(1,c2);
 g.strokeStyle=gr;g.shadowColor=c1;g.shadowBlur=12;g.beginPath();g.arc(cx,cy,R,-Math.PI/2,-Math.PI/2+Math.PI*2*Math.min(p,.999));g.stroke()}
function smooth(g,pts){g.moveTo(pts[0][0],pts[0][1]);for(let i=1;i<pts.length-1;i++){const mx=(pts[i][0]+pts[i+1][0])/2,my=(pts[i][1]+pts[i+1][1])/2;g.quadraticCurveTo(pts[i][0],pts[i][1],mx,my)}
 const l=pts[pts.length-1];g.lineTo(l[0],l[1])}
function line(id,ys,c1,fill){const[g,w,h]=cv($(id));const v=ys.map(x=>x||0);if(v.length<3)return;const m=Math.max(1,...v)*1.2,N=60,a=v.slice(-N);
 const pts=a.map((y,i)=>[w-(a.length-1-i)*(w/(N-1)),h-3-(h-8)*(y/m)]);
 g.beginPath();smooth(g,pts);g.shadowColor=c1;g.shadowBlur=10;g.strokeStyle=c1;g.lineWidth=2;g.stroke();g.shadowBlur=0;
 if(fill){g.lineTo(pts[pts.length-1][0],h);g.lineTo(pts[0][0],h);g.closePath();const f=g.createLinearGradient(0,0,0,h);f.addColorStop(0,c1+'66');f.addColorStop(1,c1+'00');g.fillStyle=f;g.fill()}}
function bars(id,vals){const[g,w,h]=cv($(id)),n=vals.length,m=Math.max(1,...vals)*1.15,bw=(w-8)/n,pad=bw*.28,base=h-18,top=16;
 g.fillStyle='rgba(255,255,255,.05)';for(let i=0;i<4;i++){g.fillRect(0,top+(base-top)*i/3,w,1)}
 vals.forEach((v,i)=>{const x=4+i*bw+pad/2,bh=Math.max(3,(base-top)*(v/m)),y=base-bh,last=i===n-1,gr=g.createLinearGradient(0,y,0,base);
  gr.addColorStop(0,last?'#8fd0ff':'#4c8dff');gr.addColorStop(1,last?'#3a7bff':'rgba(76,141,255,.25)');g.fillStyle=gr;g.shadowColor='#4c8dff';g.shadowBlur=last?14:0;
  g.beginPath();g.roundRect(x,y,bw-pad,bh,4);g.fill();g.shadowBlur=0;
  if(last){const t=Math.round(v)+'x',tw=g.measureText(t).width+12;g.fillStyle='#e8eefc';g.font='600 10px Segoe UI';g.beginPath();g.roundRect(Math.min(w-tw-2,x+(bw-pad)/2-tw/2),y-17,tw,14,5);g.fill();g.fillStyle='#0b1226';g.textAlign='center';g.fillText(t,Math.min(w-tw/2-2,x+(bw-pad)/2),y-7)}});
 g.fillStyle='#7d8aa6';g.font='9px Segoe UI';g.textAlign='left';g.fillText('-60s',4,h-4);g.textAlign='right';g.fillText('now',w-4,h-4)}
const IC={w:'<path d="M4 6h16M4 12h10M4 18h14"/>',s:'<path d="M5 5h14v10H9l-4 4z"/>',a:'<path d="M3 12h3l3-8 4 16 3-8h5"/>',p:'<circle cx="9" cy="8" r="3"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M17 11a3 3 0 0 0 0-6"/>',m:'<rect x="6" y="3" width="12" height="18" rx="2"/><path d="M9 8h6"/>',d:'<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M7 10h2M7 14h6"/>'};
const tile=(k,v,l)=>'<div class="tile"><svg viewBox="0 0 24 24">'+IC[k]+'</svg><b>'+esc(v)+'</b><span>'+l+'</span></div>';
let last=null,off=0,shown=0;const HC={};const H=(id,h)=>{if(HC[id]!==h){HC[id]=h;$(id).innerHTML=h}};
function draw(s){last=s;const done=s.phase==='complete',lab=s.labelling,tgt=done?1:(s.file_dur?Math.min(1,s.audio_pos/s.file_dur):0);shown=Math.abs(tgt-shown)<.0005||tgt<shown?tgt:shown+(tgt-shown)*.35;const pct=shown;
 const hr=new Date().getHours();$('greet').textContent=hr<12?'Good morning,':hr<18?'Good afternoon,':'Good evening,';
 $('tag').textContent=done?'All done.':lab?'Telling voices apart…':s.phase==='transcribing'?'Listening, fast and private.':'Getting ready…';
 const d=new Date();$('date').textContent=d.toLocaleDateString(undefined,{month:'short',day:'numeric',year:'numeric'});$('wk').textContent=d.toLocaleDateString(undefined,{weekday:'long'})+' · '+d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
 const live=(done||lab)?null:s.rt_now;$('rt').textContent=live==null?'—':live.toFixed(0);$('avg').textContent=s.rt_file?s.rt_file.toFixed(0)+'x':'—';$('peak').textContent=s.peak_rt?s.peak_rt.toFixed(0)+'x':'—';
 const rts=s.history.map(p=>p.rt);line('spark',rts,'#6cc6ff',true);
 ring('r1',pct,'#4c8dff','#8b6cff',9);$('pct').textContent=Math.round(pct*100)+'%';$('pmsg').textContent=done?'All done!':lab?'Labelling…':pct>.66?'Almost there!':pct>.2?'Great progress!':s.phase==='transcribing'?'Just started':'Waiting';
 $('fof').textContent=s.files_total?'File '+Math.max(1,s.file_index)+' of '+s.files_total:'';$('wf').textContent=fmt(s.words);$('sg').textContent=fmt(s.segments);
 const rate=(s.rt_now>1?s.rt_now:s.rt_file)||0,left=Math.max(0,s.file_dur-s.audio_pos),eta=rate>0?left/rate:0;
 ring('r2',done?0:(s.file_dur?1-pct:0),'#ff8a3d','#ffc46b',9);
 $('eta').textContent=done?'Done':lab?'…':rate>0&&!done?ts(eta):'—';$('etas').textContent=lab?'labelling':'remaining';$('fnm').textContent=s.file?(s.file.length>16?s.file.slice(0,15)+'…':s.file):'';
 $('aud').textContent=ts(s.total_audio+(done?0:s.audio_pos));$('el').textContent=ts(s.elapsed);
 // queue
 const q=s.queue&&s.queue.length?s.queue:(s.file?[s.file]:[]),cur=Math.max(0,s.file_index-1),st=Math.min(Math.max(0,cur-1),Math.max(0,q.length-4));
 H('queue',q.slice(st,st+4).map((n,k)=>{const i=st+k,isDone=done||i<cur,isCur=!done&&i===cur&&s.phase!=='ready'&&s.phase!=='loading model';
  return '<div class="row '+(isDone?'done':isCur?'cur':'')+'"><span class="ck">✓</span><span class="t">'+esc(n)+'</span><span class="badge '+(isDone?'b-d':isCur?'b-c':'b-q')+'">'+(isDone?'Done':isCur?(lab?'Labelling':'Running'):'Queued')+'</span></div>'}).join('')||'<span class="mut">no files yet</span>');
 $('fq').textContent=q.length>4?q.length+' total':'';$('lab').classList.toggle('on',lab);
 // speed wave
 const nowv=live==null?0:live;$('mood').textContent=done?'Finished':lab?'Labelling speakers':nowv>80?'Blazing':nowv>30?'Cruising':nowv>0?'Steady':'Idle';
 line('wave',rts,'#8fd0ff',false);$('favg').textContent=s.rt_file?s.rt_file.toFixed(0)+'x':'—';$('rt2').textContent=live==null?'—':live.toFixed(0)+'x';
 // bars: last 12 buckets of ~5 samples
 const B=12,sz=5,bk=[];for(let i=0;i<B;i++){const hi=rts.length-(B-1-i)*sz,lo=hi-sz,seg=rts.slice(Math.max(0,lo),Math.max(0,hi));bk.push(seg.length?seg.reduce((a,b)=>a+(b||0),0)/seg.length:0)}bars('bars',bk);
 H('tiles',tile('w',fmt(s.total_words),'Words')+tile('s',fmt(s.segments),'Segments')+tile('a',ts(s.total_audio+(done?0:s.audio_pos)),'Audio')+tile('p',s.speakers||'—','Speakers')+tile('m',(s.model||'—').replace('large-',''),'Model')+tile('d',(s.device||'—').toUpperCase(),'Device'));
 const cols=['#4c8dff','#8b6cff','#ff8a3d','#34d399'];
 H('recent',s.recent.map((r,i)=>'<div class="ev"><i style="background:'+cols[i%4]+'"></i><span class="x">'+esc(r.text)+'</span><em>'+ts(r.t)+'</em></div>').join('')||'<span class="mut">waiting for speech…</span>');$('nseg').textContent=s.segments?s.segments+' segments':'';
 const g=s.gpu;if(g){$('gname').textContent=g.name.replace('NVIDIA GeForce ','');$('gu').textContent=Math.round(g.util||0)+'%';ring('r3',(g.util||0)/100,'#4c8dff','#ff8a3d',8);
  const u=g.mem_used/g.mem_total;$('vram').textContent=(g.mem_used/1024).toFixed(1)+' / '+(g.mem_total/1024).toFixed(1)+' GB';$('vb').style.width=(u*100)+'%';
  $('temp').textContent=Math.round(g.temp)+'°C';$('tb').style.width=Math.min(100,g.temp)+'%';$('pw').textContent=(g.power||0).toFixed(0)+' W'}else{$('gname').textContent='no NVIDIA GPU';$('gu').textContent='—'}
 const dot=$('dot');if(done){$('stt').textContent='COMPLETE';dot.style.animation='none'}else if(s.phase==='stopped'){$('stt').textContent='STOPPED';dot.style.background='var(--or)'}else $('stt').textContent=lab?'LABELLING':s.phase==='transcribing'?'TRANSCRIBING':s.phase.toUpperCase()}
async function tick(){try{const r=await fetch('/state',{cache:'no-store'});draw(await r.json());off=0}catch(e){if(++off>2&&last){const done=last.phase==='complete';if(done)window.close();$('stt').textContent=done?'COMPLETE · OFFLINE':'OFFLINE';$('dot').style.animation='none';$('dot').style.background=done?'var(--gr)':'var(--rd)'}}}
const loop=async()=>{const t=performance.now();await tick();setTimeout(loop,Math.max(0,1000/30-(performance.now()-t)))};loop();addEventListener('resize',()=>last&&draw(last));
</script></body></html>
"""
