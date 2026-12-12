# Changelog

## Unreleased

- Dashboard: the glow around the rings is round again (it was clipped to a square), and live numbers now update 30 times a second (GPU stats are read from the driver instead of launching nvidia-smi). The window also stays up at least 12 s so quick runs are visible.

- More accurate, same speed. On public clips with human transcripts (AMI meetings, LibriSpeech, Earnings22; about
  58 minutes in two separate slices), turbo's word error rate fell from 18.2% to 16.3% and from 12.2% to 11.7%.
  - The turbo voice detector is more sensitive (threshold 0.35 instead of 0.5), so quiet speech is kept.
  - Float16 compute is used on GPUs with 7 GB or more (int8 weights below that). It scored a little better at the same speed.
  - Runaway repetition is collapsed and stock phrases the model invents on silence are dropped (`--no-tidy` turns it off).
  - New `--vad-threshold`, `--vad-pad`, `--vad-silence` options.
- `tools/bench.py` reproduces those numbers: `uv run --with jiwer --with whisper-normalizer python tools/bench.py base:"" mine:"--vad-threshold 0.3"`.
  Tried and left out because they did not help: overlapping chunks, a large-v3 re-decode of unsure chunks,
  loudness levelling, denoising.

- Dashboard redesigned as a dark glass UI: progress and time-left rings, file queue, live speed wave,
  throughput bars, stat tiles, live transcript and a GPU gauge.

- The live dashboard window closes itself when the run ends.
- Live dashboard: a small local window with real-time speed, word count, current file, GPU stats and
  scrolling graphs while a run is in progress. `--no-dash` or `MURMUR_NO_DASH=1` turns it off.
- `-s/--speakers` labels who is speaking (`Speaker 1`, `Speaker 2`, ...) in every output format, and
  `-n/--num-speakers` fixes the speaker count. Runs offline on the CPU with sherpa-onnx (optional
  `murmur[speakers]` extra), in parallel with GPU transcription.

## 0.1.0 (2026-11-14)

First release.

- Transcribes audio and video files, or whole folders, with Whisper large-v3-turbo on an NVIDIA
  GPU, at about 100x realtime.
- Writes Markdown with timestamps, plain text, JSON segments, and SRT/VTT subtitles cut from word timings.
- Picks the batch size from GPU memory, falls back to CPU automatically, and installs CUDA
  libraries as pip packages (no CUDA toolkit needed).
- Runs voice detection in parallel and prepares the next file during transcription.
- Skips files that are already transcribed, and keeps outputs separate when two inputs share a name.
- `murmur --check` shows the detected hardware and the settings it will use.
