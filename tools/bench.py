"""Accuracy and speed benchmark on public clips that come with human transcripts.

    uv run --with jiwer --with whisper-normalizer python tools/bench.py base:"-m turbo" vad:"--vad-threshold 0.35"

Each argument is `name:murmur options`. Clips are fetched once into bench-data/ (AMI meetings on a distant
and a headset mic, LibriSpeech noisy read speech, Earnings22 calls): about 29 minutes in total. Text is
normalised with Whisper's English normaliser before scoring, so "4%" and "four percent" match.
"""
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "bench-data"
API = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}&offset={off}&length={n}"
SETS = [("ami_sdm", "edinburghcstr/ami", "sdm", "test", 3000, 150),
        ("ami_ihm", "edinburghcstr/ami", "ihm", "test", 3000, 150),
        ("libri_other", "openslr/librispeech_asr", "other", "test", 0, 100),
        ("earnings22", "distil-whisper/earnings22", "chunked", "test", 0, 60)]


HOLDOUT = [(n, d, c, sp, {3000: 9000, 0: 2500}[o], k) for n, d, c, sp, o, k in SETS]   # different clips, same sources
if "--holdout" in sys.argv:
    sys.argv.remove("--holdout")
    SETS = HOLDOUT
    DATA = DATA.parent / "bench-data-holdout"


def fetch_rows(ds, cfg, split, off, n):
    rows = []
    while len(rows) < n:
        url = API.format(ds=ds, cfg=cfg, split=split, off=off + len(rows), n=min(100, n - len(rows)))
        rows += [r["row"] for r in json.load(urllib.request.urlopen(url))["rows"]]
    return rows


def decode(data: bytes):
    import av
    import numpy as np
    out = []
    with av.open(io.BytesIO(data)) as c:
        r = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for f in c.decode(audio=0):
            for x in r.resample(f):
                out.append(x.to_ndarray().reshape(-1))
    return np.concatenate(out)


def build():
    import numpy as np
    DATA.mkdir(exist_ok=True)
    for name, ds, cfg, split, off, n in SETS:
        if (DATA / f"{name}.wav").exists():
            continue
        print(f"fetching {name} ...", file=sys.stderr)
        parts, text, gap = [], [], np.zeros(8000, np.int16)
        for r in fetch_rows(ds, cfg, split, off, n):
            parts += [decode(urllib.request.urlopen(r["audio"][0]["src"]).read()), gap]
            text.append(r.get("text") or r.get("transcription") or "")
        with wave.open(str(DATA / f"{name}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes(np.concatenate(parts).tobytes())
        (DATA / f"{name}.ref.txt").write_text(" ".join(text), encoding="utf-8")


def score(ref: str, hyp: str, norm) -> tuple[int, int]:
    import jiwer
    r, h = norm(ref), norm(hyp)
    o = jiwer.process_words(r, h)
    return o.substitutions + o.deletions + o.insertions, len(r.split())


def main():
    from whisper_normalizer.english import EnglishTextNormalizer
    build()
    norm = EnglishTextNormalizer()
    variants = [a.split(":", 1) for a in sys.argv[1:]] or [["base", ""]]
    names = [s[0] for s in SETS]
    print(f"{'variant':26}" + "".join(f"{n:>13}" for n in names) + f"{'ALL':>8}{'speed':>9}")
    for vname, opts in variants:
        out = DATA / f"out_{re.sub(r'[^a-z0-9]+', '_', vname)}"
        t = time.time()
        subprocess.run([sys.executable, "-m", "murmur", str(DATA), "-o", str(out), "-f", "txt", "--force", "--no-dash",
                        *opts.split()], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wall = time.time() - t
        errs = words = 0
        row = f"{vname:26}"
        for n in names:
            e, w = score((DATA / f"{n}.ref.txt").read_text(encoding="utf-8"), (out / f"{n}.txt").read_text(encoding="utf-8"), norm)
            errs, words = errs + e, words + w
            row += f"{e / w:>13.1%}"
        audio = sum(wave.open(str(DATA / f"{n}.wav")).getnframes() for n in names) / 16000
        print(row + f"{errs / words:>8.1%}{audio / wall:>8.0f}x", flush=True)


if __name__ == "__main__":
    main()
