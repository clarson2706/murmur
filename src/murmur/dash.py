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

SAMPLE_S = 1.0     # how often the history graphs get a point
RATE_WINDOW_S = 6  # the "now" speed is averaged over this long (batched output arrives in bursts)
HISTORY = 240
CLOSE_GRACE_S = 2.5  # how long the finished state stays on screen before the window closes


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
                  "labelling": False, "recent": [], "done": [], "peak_rt": 0.0}
        self.history: deque = deque(maxlen=HISTORY)
        self._marks: deque = deque()  # (wall time, audio position) for the windowed speed
        self._file_t = self.t0
        self._stop = threading.Event()
        self.server = None
        self.url = ""
        self._window = None  # (process, profile dir) of the app window we opened, so we can close it

    # ---- updates from the run (all cheap; called from the transcription loop)
    def phase(self, name: str, **kw) -> None:
        with self.lock:
            self.s.update(phase=name, **kw)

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
        time.sleep(CLOSE_GRACE_S)  # the page shows COMPLETE for a moment, then the window closes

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
        while not self._stop.is_set():
            self.gpu = _gpu_stats()
            with self.lock:
                rt = self._rt_now()
                self.s["peak_rt"] = max(self.s["peak_rt"], rt)
                g = self.gpu or {}
                self.history.append({"t": round(time.time() - self.t0, 1), "rt": round(rt, 1),
                                     "util": g.get("util"), "mem": g.get("mem_used"),
                                     "words": self.s["total_words"]})
            self._stop.wait(SAMPLE_S)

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
    size = ["--window-size=520,900", "--window-position=40,40"]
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
:root{--bg:#04070d;--panel:#0a111c;--line:#12304a;--cy:#22e6ff;--mg:#ff3df0;--gr:#38ffa8;--am:#ffc43d;--tx:#b9d4e6;--dim:#4d6a80}
*{box-sizing:border-box;margin:0}
body{background:radial-gradient(1200px 500px at 50% -10%,#0b2238 0,var(--bg) 60%) fixed;color:var(--tx);
font:12px/1.4 "Cascadia Mono","JetBrains Mono",Consolas,monospace;padding:14px;min-height:100vh;overflow-x:hidden}
body:before{content:"";position:fixed;inset:0;pointer-events:none;background:repeating-linear-gradient(0deg,#0000 0 2px,#00000030 2px 3px);opacity:.35}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
h1{font-size:15px;letter-spacing:.28em;color:var(--cy);text-shadow:0 0 12px var(--cy)}
h1 small{color:var(--dim);letter-spacing:.1em;text-shadow:none;font-size:10px}
#st{display:flex;align-items:center;gap:7px;font-size:10px;letter-spacing:.2em;color:var(--gr)}
#dot{width:9px;height:9px;border-radius:50%;background:var(--gr);box-shadow:0 0 10px var(--gr);animation:p 1.2s infinite}
@keyframes p{50%{opacity:.25}}
.card{background:linear-gradient(180deg,#0c1626cc,#08101acc);border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin-bottom:10px;position:relative;
box-shadow:0 0 18px #22e6ff10 inset}
.card:before,.card:after{content:"";position:absolute;width:9px;height:9px;border:1px solid var(--cy);opacity:.8}
.card:before{top:-1px;left:-1px;border-right:0;border-bottom:0}.card:after{bottom:-1px;right:-1px;border-left:0;border-top:0}
.lbl{font-size:9px;letter-spacing:.22em;color:var(--dim);margin-bottom:4px}
.row{display:flex;gap:12px;align-items:center}
#ring{flex:none}
#fname{color:#fff;font-size:12px;word-break:break-all;margin-bottom:3px}
.big{font-size:26px;font-weight:700;color:var(--cy);text-shadow:0 0 14px #22e6ff80;line-height:1.1}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px}
.grid .card{margin:0}
.u{font-size:10px;color:var(--dim);margin-left:3px;font-weight:400;text-shadow:none}
.mg{color:var(--mg);text-shadow:0 0 14px #ff3df080}.gr{color:var(--gr);text-shadow:0 0 14px #38ffa880}.am{color:var(--am);text-shadow:0 0 14px #ffc43d80}
canvas{width:100%;height:78px;display:block}
.bar{height:5px;background:#0d2236;border-radius:3px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--cy),var(--mg));box-shadow:0 0 8px var(--cy);width:0}
#recent div{color:var(--tx);opacity:.45;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
#recent div:last-child{opacity:1;color:#fff;white-space:normal}
#recent b{color:var(--cy);font-weight:400;margin-right:6px}
#done div{display:flex;justify-content:space-between;gap:8px;margin-top:3px}#done span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#done span:last-child{color:var(--gr);flex:none}
.tag{display:inline-block;font-size:9px;letter-spacing:.15em;border:1px solid var(--mg);color:var(--mg);padding:0 5px;border-radius:2px;margin-left:6px;animation:p 1.4s infinite}
.hide{display:none}
</style></head><body>
<header><h1>MURMUR <small>// LIVE</small></h1><div id="st"><span id="dot"></span><span id="stt">LINKING</span></div></header>

<div class="card"><div class="lbl">CURRENT FILE <span id="lab" class="tag hide">LABELLING SPEAKERS</span></div>
<div class="row"><canvas id="ring" width="104" height="104" style="width:104px;height:104px"></canvas>
<div style="min-width:0"><div id="fname">—</div><div class="lbl" id="fmeta">&nbsp;</div><div class="lbl" id="fof">&nbsp;</div></div></div></div>

<div class="grid">
<div class="card"><div class="lbl">SPEED NOW</div><div class="big"><span id="rt">0</span><span class="u">x realtime</span></div><div class="lbl" id="rtsub">&nbsp;</div></div>
<div class="card"><div class="lbl">WORDS (FILE)</div><div class="big mg" id="words">0</div><div class="lbl" id="wsub">&nbsp;</div></div>
<div class="card"><div class="lbl">AUDIO DONE</div><div class="big gr" id="aud">0:00</div><div class="lbl" id="audsub">&nbsp;</div></div>
<div class="card"><div class="lbl">ELAPSED</div><div class="big am" id="el">0:00</div><div class="lbl" id="elsub">&nbsp;</div></div>
</div>

<div class="card"><div class="lbl">TRANSCRIPTION RATE · x REALTIME</div><canvas id="g1"></canvas></div>
<div class="card"><div class="lbl">GPU LOAD · % <span id="gname" style="color:var(--dim)"></span></div><canvas id="g2"></canvas>
<div class="row" style="justify-content:space-between;margin-top:6px"><span id="vram">VRAM —</span><span id="temp">—</span></div><div class="bar"><i id="vbar"></i></div></div>
<div class="card"><div class="lbl">WORDS TRANSCRIBED · TOTAL</div><canvas id="g3"></canvas></div>
<div class="card"><div class="lbl">LIVE TRANSCRIPT</div><div id="recent"></div></div>
<div class="card"><div class="lbl">COMPLETED</div><div id="done"><span style="color:var(--dim)">none yet</span></div></div>

<script>
const $=id=>document.getElementById(id),C={cy:'#22e6ff',mg:'#ff3df0',gr:'#38ffa8'};
const ts=s=>{s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;return (h?h+':'+String(m).padStart(2,'0'):m)+':'+String(x).padStart(2,'0')};
const fmt=n=>Math.round(n).toLocaleString();
function fit(c){const r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;if(c.width!==w*r){c.width=w*r;c.height=h*r}const g=c.getContext('2d');g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);return[g,w,h]}
function graph(id,ys,color,max,fill=true){const[g,w,h]=fit($(id));
 g.strokeStyle='#12304a';g.lineWidth=1;g.fillStyle='#4d6a80';g.font='9px monospace';
 for(let i=0;i<=3;i++){const y=4+(h-12)*i/3;g.globalAlpha=.5;g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke();g.globalAlpha=1}
 const vals=ys.filter(v=>v!=null);if(vals.length<2){return}
 const m=max||Math.max(1,...vals)*1.15,n=ys.length,X=i=>w-(n-1-i)*(w/(HIST-1)),Y=v=>h-8-(h-14)*(v/m);
 g.fillText(fmt(m),2,11);
 g.beginPath();ys.forEach((v,i)=>{v=v==null?0:v;i?g.lineTo(X(i),Y(v)):g.moveTo(X(i),Y(v))});
 g.shadowColor=color;g.shadowBlur=10;g.strokeStyle=color;g.lineWidth=1.8;g.stroke();g.shadowBlur=0;
 if(fill){g.lineTo(X(n-1),h-8);g.lineTo(X(0),h-8);g.closePath();const f=g.createLinearGradient(0,0,0,h);f.addColorStop(0,color+'55');f.addColorStop(1,color+'00');g.fillStyle=f;g.fill()}
 const lx=X(n-1),ly=Y(ys[n-1]||0);g.fillStyle='#fff';g.beginPath();g.arc(lx-2,ly,2.5,0,7);g.fill()}
const HIST=240;
function ring(p,col){const c=$('ring'),r=devicePixelRatio||1;c.width=104*r;c.height=104*r;const g=c.getContext('2d');g.scale(r,r);
 g.lineWidth=7;g.strokeStyle='#0d2236';g.beginPath();g.arc(52,52,42,0,7);g.stroke();
 g.shadowColor=col;g.shadowBlur=14;g.strokeStyle=col;g.lineCap='round';g.beginPath();g.arc(52,52,42,-Math.PI/2,-Math.PI/2+Math.PI*2*p);g.stroke();g.shadowBlur=0;
 g.fillStyle='#fff';g.font='700 19px monospace';g.textAlign='center';g.fillText(Math.round(p*100)+'%',52,58)}
let last=null,off=0;
function draw(s){last=s;const pct=s.file_dur?Math.min(1,s.audio_pos/s.file_dur):0;
 const complete=s.phase==='complete',stopped=s.phase==='stopped';
 ring(complete?1:pct,complete?C.gr:s.labelling?C.mg:C.cy);
 $('fname').textContent=s.file||(complete?'all files done':'—');
 $('fmeta').textContent=s.file?ts(s.audio_pos)+' / '+ts(s.file_dur)+' AUDIO':s.phase.toUpperCase();
 $('fof').textContent=s.files_total?'FILE '+s.file_index+' OF '+s.files_total:'';
 $('lab').classList.toggle('hide',!s.labelling);
 $('rt').textContent=(complete||s.labelling)?'—':s.rt_now.toFixed(0);$('rtsub').textContent='FILE AVG '+(s.rt_file?s.rt_file.toFixed(0):'—')+'x · PEAK '+s.peak_rt.toFixed(0)+'x';
 $('words').textContent=fmt(s.words);$('wsub').textContent=fmt(s.total_words)+' TOTAL · '+s.segments+' SEGMENTS';
 $('aud').textContent=ts(s.total_audio+(complete?0:s.audio_pos));
 $('audsub').textContent=s.speakers?s.speakers+' SPEAKERS LABELLED':'AUDIO TRANSCRIBED';
 $('el').textContent=ts(s.elapsed);$('elsub').textContent=(s.model||'').toUpperCase()+(s.device?' · '+s.device.toUpperCase():'');
 const h=s.history;graph('g1',h.map(p=>p.rt),C.cy);graph('g2',h.map(p=>p.util),C.mg,100);
 const wl=h.map(p=>p.words);graph('g3',wl,C.gr);
 const g=s.gpu;if(g){$('gname').textContent=g.name;const u=g.mem_used/g.mem_total;$('vram').textContent='VRAM '+(g.mem_used/1024).toFixed(1)+' / '+(g.mem_total/1024).toFixed(1)+' GB';
  $('temp').textContent=g.temp+'°C · '+(g.power||0).toFixed(0)+' W';$('vbar').style.width=(u*100)+'%'}else{$('vram').textContent='NO NVIDIA GPU';$('temp').textContent=''}
 $('recent').innerHTML=s.recent.map(r=>'<div><b>'+ts(r.t)+'</b>'+r.text.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))+'</div>').join('')||'<span style="color:var(--dim)">waiting for speech…</span>';
 $('done').innerHTML=s.done.length?s.done.slice().reverse().map(d=>'<div><span>'+d.name.replace(/[&<>]/g,'')+'</span><span>'+d.rt.toFixed(0)+'x · '+fmt(d.words)+'w</span></div>').join(''):'<span style="color:var(--dim)">none yet</span>';
 const dot=$('dot'),st=$('stt');
 if(complete){st.textContent='COMPLETE';dot.style.background=dot.style.boxShadow='';dot.style.animation='none'}
 else if(stopped){st.textContent='STOPPED';dot.style.background='var(--am)'}
 else st.textContent=s.phase==='transcribing'?'TRANSCRIBING':s.phase.toUpperCase();}
async function tick(){try{const r=await fetch('/state',{cache:'no-store'});draw(await r.json());off=0}catch(e){if(++off>2&&last){const done=last.phase==='complete';if(done)window.close();$('stt').textContent=done?'COMPLETE · OFFLINE':'OFFLINE';$('dot').style.animation='none';$('dot').style.background=done?'var(--gr)':'#f55'}}}
tick();setInterval(tick,500);addEventListener('resize',()=>last&&draw(last));
</script></body></html>
"""
