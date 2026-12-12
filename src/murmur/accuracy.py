"""Accuracy settings that were measured (tools/bench.py), not guessed.

What helped: a more sensitive voice detector for turbo (it was dropping quiet speech), and float16 compute
on GPUs with room for it. What was tried and left out, because it did not help or cost speed: overlapping
chunks (worse: 3.4% -> 10% on read speech), re-decoding unsure chunks with large-v3 (no gain, -30% speed),
loudness levelling (helps distant mics, loses words on calls), band-pass and denoise filters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TURBO_VAD_THRESHOLD = 0.35   # silero speech probability needed to count as speech (faster-whisper default 0.5)
LARGE_VAD_THRESHOLD = 0.5    # large-v3 showed no reliable gain from a lower value


@dataclass
class Opts:
    vad_threshold: float = 0.5
    vad_pad_ms: int = 400
    vad_min_silence_ms: int = 160     # a pause this long may end a chunk
    tidy: bool = True

    @classmethod
    def from_args(cls, a, large: bool) -> "Opts":
        o = cls(vad_threshold=LARGE_VAD_THRESHOLD if large else TURBO_VAD_THRESHOLD)
        for k in cls.__dataclass_fields__:
            v = getattr(a, "x_" + k, None)
            if v is not None:
                setattr(o, k, v)
        return o


def vad_options(opts: Opts, chunk_s: float = 30.0):
    import faster_whisper.vad as fv
    return fv.VadOptions(threshold=opts.vad_threshold, speech_pad_ms=opts.vad_pad_ms, max_speech_duration_s=chunk_s,
                         min_silence_duration_ms=opts.vad_min_silence_ms)


# ---------------------------------------------------------------- text tidy

# phrases Whisper invents on silence or music
_GHOSTS = re.compile(r"^(thanks? you( so much)?( for watching)?[.!]?|thanks for watching[.!]?|please subscribe[.!]?|"
                     r"bye[.!]?|you[.!]?|\.+)$", re.I)


def collapse_repeats(text: str, max_run: int = 3) -> str:
    """'and and and and and' -> 'and and and'; the same for repeated phrases of up to 8 words."""
    words = text.split()
    for n in range(1, 9):
        i, out = 0, []
        while i < len(words):
            run = 1
            while words[i + run * n:i + (run + 1) * n] == words[i:i + n] and i + (run + 1) * n <= len(words):
                run += 1
            if run > max_run:
                out += words[i:i + n] * max_run
                i += n * run
            else:
                out.append(words[i])
                i += 1
        words = out
    return " ".join(words)


def tidy(segments: list[dict]) -> list[dict]:
    """Collapse runaway repetition, and drop stock phrases the model made up where it was unsure."""
    out = []
    for s in segments:
        t = collapse_repeats(s["text"])
        unsure = s.get("_lp", 0) < -0.9 or s.get("_ns", 0) > 0.6
        if unsure and _GHOSTS.match(t.strip()):
            continue
        if t != s["text"]:
            s = {k: v for k, v in s.items() if k != "words"} | {"text": t}
        out.append(s)
    return out
