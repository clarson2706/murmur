"""Speaker labels ("who is speaking"), fully offline.

Uses sherpa-onnx: a pyannote segmentation model finds who speaks when, and a speaker-embedding
model plus clustering groups the turns by voice. Neither model needs an account or token, and
together they are ~45 MB. Install the extra with `pip install "murmur[speakers]"`.
"""
from __future__ import annotations

import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path

SR = 16000
_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEG_URL = _BASE + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMB_URL = _BASE + "speaker-recongition-models/nemo_en_titanet_small.onnx"  # (sic: upstream's spelling)
SEG_NAME, EMB_NAME = "pyannote-segmentation-3-0.onnx", "nemo_en_titanet_small.onnx"
GRID = 0.02  # seconds per cell when mapping speaker turns onto words


class SpeakersUnavailable(RuntimeError):
    pass


def models_dir() -> Path:
    base = os.environ.get("MURMUR_HOME") or (Path.home() / ".cache" / "murmur")
    return Path(base) / "speaker-models"


def _fetch(url: str, dest: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        with urllib.request.urlopen(url, timeout=60) as r:
            while chunk := r.read(1 << 20):
                tmp.write(chunk)
    os.replace(tmp.name, dest)


def ensure_models(log=lambda m: None) -> tuple[Path, Path]:
    d = models_dir()
    d.mkdir(parents=True, exist_ok=True)
    seg, emb = d / SEG_NAME, d / EMB_NAME
    if not (seg.exists() and emb.exists()):
        log("-> first run with --speakers: downloading speaker models (~45 MB, one time only)")
    if not seg.exists():
        archive = d / "seg.tar.bz2"
        _fetch(SEG_URL, archive)
        with tarfile.open(archive) as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith("/model.onnx"))
            member.name = SEG_NAME
            tf.extract(member, d)  # a single named file, renamed: no path from the archive is used
        archive.unlink()
    if not emb.exists():
        _fetch(EMB_URL, emb)
    return seg, emb


class Diarizer:
    """Who spoke when, for 16 kHz mono float32 audio.

    The audio is cut at quiet points into pieces that are diarized in parallel worker processes
    (one ONNX session per worker: threads inside a session don't speed it up, and Python threads
    don't run it in parallel). Each piece's local speakers are then described by one voice embedding
    apiece and clustered across the whole recording, so "Speaker 1" means the same person throughout.
    """

    PIECE_S = 150          # target piece length: long enough for stable local speakers
    SAME_VOICE = 0.55      # cosine similarity above which two voices are merged
    MIN_SPEAKER_S = 6.0    # a "speaker" with less speech than this is folded into the closest voice

    def __init__(self, num_speakers: int = 0, workers: int | None = None, log=lambda m: None):
        try:
            import sherpa_onnx  # noqa: F401
            import numpy  # noqa: F401
        except ImportError as e:
            raise SpeakersUnavailable(
                'speaker labels need the sherpa-onnx package: pip install "murmur[speakers]" '
                "(or: uv tool install --with sherpa-onnx murmur)") from e
        self.paths = tuple(map(str, ensure_models(log)))
        self.num_speakers = max(0, num_speakers)
        self.workers = workers or max(1, min(6, (os.cpu_count() or 4) // 2))
        self._pool = None
        _models(self.paths)  # fail now, not after the transcript is done

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown()
            self._pool = None

    def __call__(self, audio) -> list[tuple[float, float, int]]:
        import numpy as np
        n = len(audio)
        piece = min(max(self.PIECE_S * SR, n // max(self.workers, 1)), 300 * SR)
        cuts = [0] + [_quiet_cut(audio, k) for k in range(piece, n - piece // 2, piece)] + [n]
        spans = list(zip(cuts, cuts[1:]))
        if len(spans) == 1 or self.workers == 1:
            results = [_piece_job(self.paths, audio[a:b], a) for a, b in spans]
        else:
            if self._pool is None:
                from concurrent.futures import ProcessPoolExecutor
                self._pool = ProcessPoolExecutor(max_workers=self.workers)
            futures = [self._pool.submit(_piece_job, self.paths, audio[a:b], a) for a, b in spans]
            results = [f.result() for f in futures]

        keys, embs, weights = [], [], []
        for pi, (_, voices) in enumerate(results):
            for spk, (v, w) in voices.items():
                keys.append((pi, spk))
                embs.append(v)
                weights.append(w)
        if not keys:
            return []
        groups = _cluster(np.stack(embs), np.array(weights), self.num_speakers,
                          self.SAME_VOICE, 0 if self.num_speakers else self.MIN_SPEAKER_S)
        label = dict(zip(keys, groups))
        turns = [(s, e, label[(pi, k)]) for pi, (ts, _) in enumerate(results) for s, e, k in ts
                 if (pi, k) in label]
        return _join(sorted(turns))


_MODELS: dict = {}  # per process: (diarizer, embedding extractor)
EMB_MAX_S = 30      # audio used per local speaker for its voice embedding
EMB_MIN_S = 1.5     # local speakers with less speech than this are ignored (noise, coughs)


def _models(paths):
    if paths not in _MODELS:
        import sherpa_onnx
        seg, emb = paths
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg), num_threads=2),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb, num_threads=1),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5),  # local only; merged later
            min_duration_on=0.3, min_duration_off=0.5)
        if not cfg.validate():
            raise SpeakersUnavailable("speaker model configuration is invalid")
        _MODELS[paths] = (sherpa_onnx.OfflineSpeakerDiarization(cfg), sherpa_onnx.SpeakerEmbeddingExtractor(cfg.embedding))
    return _MODELS[paths]


def _piece_job(paths, audio, offset: int):
    """Local turns for one piece, plus {local id: (embedding, seconds of speech)}. Runs in a worker process."""
    import numpy as np
    sd, ext = _models(paths)
    turns = [(float(t.start), float(t.end), int(t.speaker)) for t in sd.process(audio).sort_by_start_time()]
    voices = {}
    for spk in {t[2] for t in turns}:
        mine = sorted((t for t in turns if t[2] == spk), key=lambda t: t[0] - t[1])  # longest first
        total = sum(e - s for s, e, _ in mine)
        if total < EMB_MIN_S:
            continue
        chunks, got = [], 0.0
        for s, e, _ in mine:
            chunks.append(audio[int(s * SR):int(e * SR)])
            got += e - s
            if got >= EMB_MAX_S:
                break
        stream = ext.create_stream()
        stream.accept_waveform(sample_rate=SR, waveform=np.concatenate(chunks))
        stream.input_finished()
        v = np.asarray(ext.compute(stream), dtype=np.float32)
        voices[spk] = (v / (np.linalg.norm(v) + 1e-9), total)
    shift = offset / SR
    return [(s + shift, e + shift, k) for s, e, k in turns], voices


def _quiet_cut(audio, target: int, window: int = SR // 2, search: int = 10 * SR) -> int:
    """Sample index near `target` in the quietest half-second, so a cut never lands inside a word."""
    import numpy as np
    lo, hi = max(0, target - search), min(len(audio), target + search)
    seg = audio[lo:hi]
    n = len(seg) // window
    if n < 2:
        return target
    energy = np.square(seg[: n * window].reshape(n, window)).mean(axis=1)
    return lo + int(energy.argmin()) * window + window // 2


def _cluster(embs, weights, n_target: int, sim_thr: float, min_weight: float) -> list[int]:
    """Merge the most similar voices (by weighted centroid) until n_target remain, or none is similar
    enough; then fold any voice with under min_weight seconds of speech into its closest neighbour."""
    import numpy as np
    members = [[i] for i in range(len(embs))]

    def centroids():
        out = []
        for m in members:
            c = (embs[m] * weights[m][:, None]).sum(axis=0)
            out.append(c / (np.linalg.norm(c) + 1e-9))
        return np.stack(out)

    def weight(m):
        return float(weights[m].sum())

    def merge_closest(only=None):
        cs = centroids()
        sim = cs @ cs.T
        np.fill_diagonal(sim, -2)
        if only is not None:
            mask = np.full_like(sim, -2)
            mask[only, :] = sim[only, :]
            sim = mask
        a, b = np.unravel_index(int(sim.argmax()), sim.shape)
        return a, b, float(sim[a, b])

    while len(members) > 1:
        a, b, s = merge_closest()
        if n_target and len(members) > n_target or (not n_target and s >= sim_thr):
            members[a] += members[b]
            del members[b]
        else:
            break
    while not n_target and len(members) > 1:
        small = min(range(len(members)), key=lambda i: weight(members[i]))
        if weight(members[small]) >= min_weight:
            break
        a, b, _ = merge_closest(only=small)
        members[b] += members[a]
        del members[a]
    labels = [0] * len(embs)
    for g, m in enumerate(members):
        for i in m:
            labels[i] = g
    return labels


def _join(turns, gap: float = 0.6):
    """Merge neighbouring turns by the same speaker."""
    out: list[list] = []
    for s, e, k in turns:
        if out and out[-1][2] == k and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, k])
    return [tuple(t) for t in out]


def make_diarizer(num_speakers: int = 0, log=lambda m: None) -> Diarizer:
    """num_speakers 0 = work it out from the voices; N = exactly N speakers."""
    return Diarizer(num_speakers, log=log)


def diarize(sd: Diarizer, audio) -> list[tuple[float, float, int]]:
    """(start, end, speaker id) turns for 16 kHz mono float32 audio."""
    return sd(audio)


# ---------------------------------------------------------------- merging with the transcript

def _paint(turns, duration: float):
    import numpy as np
    n = int(duration / GRID) + 2
    grid = np.full(n, -1, dtype=np.int32)
    for s, e, spk in turns:
        grid[int(s / GRID):int(e / GRID) + 1] = spk
    return grid


def _word_labels(words, grid):
    """Speaker id per word: the one covering most of the word, else the nearest turn."""
    import numpy as np
    n = len(grid)
    idx = np.arange(n)
    voiced = grid >= 0
    prev_i = np.maximum.accumulate(np.where(voiced, idx, -1))
    next_i = np.minimum.accumulate(np.where(voiced, idx, n + 10**9)[::-1])[::-1]
    out = []
    for w in words:
        a = min(max(int(w["start"] / GRID), 0), n - 1)
        b = min(max(int(w["end"] / GRID) + 1, a + 1), n)
        cells = grid[a:b]
        cells = cells[cells >= 0]
        if len(cells):
            out.append(int(np.bincount(cells).argmax()))
            continue
        mid = (a + b) // 2
        p, q = prev_i[mid], next_i[mid]
        if p < 0 and q >= n:
            out.append(-1)
        elif p < 0 or (q < n and q - mid < mid - p):
            out.append(int(grid[q]))
        else:
            out.append(int(grid[p]))
    return out


def _smooth(labels, max_run: int = 2):
    """A 1-2 word blip between two stretches of the same speaker is a boundary error, not a speaker."""
    runs, i = [], 0
    while i < len(labels):
        j = i
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        runs.append([i, j])
        i = j
    for k in range(1, len(runs) - 1):
        (a, b), prev, nxt = runs[k], runs[k - 1], runs[k + 1]
        if b - a <= max_run and labels[prev[0]] == labels[nxt[0]] != labels[a]:
            for x in range(a, b):
                labels[x] = labels[prev[0]]
    return labels


def assign(segments: list[dict], turns: list[tuple[float, float, int]]) -> tuple[list[dict], int]:
    """Give every segment a "speaker" ("Speaker 1", ...), splitting segments where the voice changes.

    Speakers are numbered in order of first appearance. Returns (segments, number of speakers).
    """
    import numpy as np
    if not turns or not segments:
        return segments, 0
    grid = _paint(turns, max(s["end"] for s in segments) + 1)
    flat = [w for s in segments for w in s.get("words") or []]
    labels = iter(_smooth(_word_labels(flat, grid)))
    names: dict[int, str] = {}

    def name(spk: int) -> str | None:
        if spk < 0:
            return None
        return names.setdefault(spk, f"Speaker {len(names) + 1}")

    out: list[dict] = []
    for s in segments:
        words = s.get("words")
        if not words:  # no word timings: use the speaker covering most of the segment
            cells = grid[int(s["start"] / GRID):int(s["end"] / GRID) + 1]
            cells = cells[cells >= 0]
            spk = int(np.bincount(cells).argmax()) if len(cells) else -1
            out.append({**s, "speaker": name(spk)})
            continue
        run: list[dict] = []
        run_spk = None
        for w in words:
            spk = next(labels)
            if run and spk != run_spk:
                out.append(_run_segment(run, name(run_spk)))
                run = []
            run.append(w)
            run_spk = spk
        if run:
            out.append(_run_segment(run, name(run_spk)))
    return out, len(names)


def _run_segment(words: list[dict], speaker: str | None) -> dict:
    return {"start": words[0]["start"], "end": words[-1]["end"],
            "text": "".join(w["word"] for w in words).strip(), "speaker": speaker, "words": words}
