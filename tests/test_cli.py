"""Fast unit tests: no GPU and no model download needed."""
import json

import numpy as np
import pytest

from murmur import __version__, cli


def test_fmt_ts():
    assert cli.fmt_ts(0) == "0:00"
    assert cli.fmt_ts(75.4) == "1:15"
    assert cli.fmt_ts(3725) == "1:02:05"
    assert cli.fmt_ts(3725.5, srt=True) == "01:02:05,500"


def test_paragraphs_break_on_pause_and_length():
    segs = [{"start": 0, "end": 5, "text": "Hello there."},
            {"start": 5.2, "end": 9, "text": "Same paragraph."},
            {"start": 15, "end": 18, "text": "After a pause."},
            {"start": 18, "end": 18, "text": "   "}]
    paras = cli.paragraphs(segs)
    assert [p["text"] for p in paras] == ["Hello there. Same paragraph.", "After a pause."]
    assert paras[1]["start"] == 15

    long = [{"start": i * 10, "end": i * 10 + 10, "text": f"Sentence {i}."} for i in range(20)]
    assert all(p["end"] - p["start"] <= 160 for p in cli.paragraphs(long))
    assert len(cli.paragraphs(long)) > 1


def test_output_stems_keep_extension_only_on_clash(tmp_path):
    a, b, c = tmp_path / "x.mp3", tmp_path / "x.qta", tmp_path / "y.m4a"
    stems = cli.output_stems([a, b, c], None)
    assert stems[a].name == "x.mp3" and stems[b].name == "x.qta" and stems[c].name == "y"
    out = tmp_path / "out"
    assert cli.output_stems([c], str(out))[c] == out / "y"


def test_collect_inputs(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("a.mp3", "b.QTA", "notes.txt", "sub/c.mp4"):
        (tmp_path / name).write_bytes(b"")
    flat = {p.name for p in cli.collect_inputs([str(tmp_path)], recursive=False)}
    deep = {p.name for p in cli.collect_inputs([str(tmp_path)], recursive=True)}
    assert flat == {"a.mp3", "b.QTA"}
    assert deep == {"a.mp3", "b.QTA", "c.mp4"}
    dup = cli.collect_inputs([str(tmp_path / "a.mp3"), str(tmp_path / "a.mp3")], recursive=False)
    assert len(dup) == 1


def test_quiet_cut_lands_in_silence():
    sr = cli.SR
    audio = np.random.default_rng(0).normal(0, 0.3, 60 * sr).astype("float32")
    audio[33 * sr: 34 * sr] = 0.0  # one silent second, 3 s after the target
    cut = cli.quiet_cut(audio, 30 * sr)
    assert 33 * sr <= cut <= 34 * sr


def test_parallel_vad_covers_audio_contiguously(monkeypatch):
    import faster_whisper.vad as fv
    calls = []

    def fake(audio, vad_options=None, sampling_rate=16000, **kw):
        calls.append(len(audio))
        return [{"start": 0, "end": len(audio)}]

    monkeypatch.setattr(fv, "get_speech_timestamps", fake)
    monkeypatch.setattr(fv, "_murmur_original", fake, raising=False)
    cli.install_parallel_vad(workers=4)
    audio = np.zeros(10 * 60 * cli.SR, dtype="float32")
    spans = fv.get_speech_timestamps(audio, None)
    assert len(calls) >= 4  # actually split
    assert spans[0]["start"] == 0 and spans[-1]["end"] == len(audio)
    assert all(a["end"] == b["start"] for a, b in zip(spans, spans[1:]))


def test_pick_batch_size():
    assert cli.pick_batch_size("large-v3-turbo", False, 8) == 16
    assert cli.pick_batch_size("large-v3-turbo", True, 8) == 24
    assert cli.pick_batch_size("large-v3", False, 8) == 8
    assert cli.pick_batch_size("large-v3-turbo", False, 4) == 4
    assert cli.pick_batch_size("large-v3-turbo", False, 24) == 32
    assert cli.pick_batch_size("large-v3-turbo", False, None) == 16


def test_write_outputs_all_formats(tmp_path):
    segs = [{"start": 0.0, "end": 2.5, "text": "Hello world."}, {"start": 6.0, "end": 8.0, "text": "Bye."}]
    info = {"duration": 8.0, "language": "en", "language_probability": 0.99, "model": "large-v3-turbo"}
    src = tmp_path / "talk.mp3"
    written = cli.write_outputs(src, tmp_path / "talk", segs, info, {"md", "txt", "json", "srt", "vtt"})
    assert {p.suffix for p in written} == {".md", ".txt", ".json", ".srt", ".vtt"}
    md = (tmp_path / "talk.md").read_text(encoding="utf-8")
    assert "**[0:00]** Hello world." in md and "**[0:06]** Bye." in md and __version__ in md
    assert (tmp_path / "talk.txt").read_text(encoding="utf-8") == "Hello world.\n\nBye.\n"
    assert "00:00:06,000 --> 00:00:08,000" in (tmp_path / "talk.srt").read_text(encoding="utf-8")
    assert (tmp_path / "talk.vtt").read_text(encoding="utf-8").startswith("WEBVTT")
    data = json.loads((tmp_path / "talk.json").read_text(encoding="utf-8"))
    assert data["source"] == "talk.mp3" and len(data["segments"]) == 2


def test_cues_split_long_segments_on_words():
    words = [{"start": i * 0.5, "end": i * 0.5 + 0.4, "word": f" w{i}" + ("." if i == 9 else "")} for i in range(40)]
    seg = {"start": 0, "end": 20, "text": "x", "words": words}
    cs = cli.cues([seg])
    assert len(cs) > 2
    assert all(c["end"] - c["start"] <= 6.0 for c in cs)
    assert cs[0]["text"].endswith("w9.")  # breaks at the sentence end
    assert cli.cues([{"start": 0, "end": 3, "text": " plain "}]) == [{"start": 0, "end": 3, "text": "plain"}]


def test_json_drops_words_unless_requested(tmp_path):
    segs = [{"start": 0, "end": 1, "text": "Hi.", "words": [{"start": 0, "end": 1, "word": " Hi.", "p": 0.9}]}]
    info = {"duration": 1, "language": "en", "language_probability": 1, "model": "m"}
    cli.write_outputs(tmp_path / "a.mp3", tmp_path / "a", segs, info, {"json", "srt"})
    assert "words" not in json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["segments"][0]
    cli.write_outputs(tmp_path / "a.mp3", tmp_path / "b", segs, info, {"json"}, keep_words=True)
    assert "words" in json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))["segments"][0]


def test_cli_argument_errors(tmp_path, capsys):
    assert cli.main([]) == 2
    f = tmp_path / "a.mp3"
    f.write_bytes(b"")
    assert cli.main([str(f), "-f", "docx"]) == 2
    assert cli.main([str(tmp_path / "missing.mp3")]) == 1


def test_skips_finished_files(tmp_path, capsys):
    f = tmp_path / "a.mp3"
    f.write_bytes(b"")
    (tmp_path / "a.md").write_text("done", encoding="utf-8")
    assert cli.main([str(f)]) == 0
    assert "skip" in capsys.readouterr().err


def test_version_flag(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert __version__ in capsys.readouterr().out


# ---------------------------------------------------------------- speaker labels

def _words(text, start, step=0.5):
    out = []
    for i, w in enumerate(text.split()):
        out.append({"start": start + i * step, "end": start + (i + 1) * step - 0.05,
                    "word": ("" if i == 0 else " ") + w, "p": 1.0})
    return out


def test_assign_splits_segment_where_voice_changes_and_numbers_by_appearance():
    from murmur import speakers
    words = _words("hello there everyone", 0) + _words("thanks for having me", 2.0)
    segs = [{"start": 0, "end": 4, "text": "x", "words": words}]
    turns = [(0, 1.95, 7), (2.0, 4.0, 3)]  # raw ids are arbitrary
    out, n = speakers.assign(segs, turns)
    assert n == 2
    assert [(s["speaker"], s["text"]) for s in out] == [
        ("Speaker 1", "hello there everyone"), ("Speaker 2", "thanks for having me")]


def test_assign_absorbs_one_word_blip_and_uses_nearest_turn_in_gaps():
    from murmur import speakers
    words = _words("one two three four five", 0)
    segs = [{"start": 0, "end": 2.5, "text": "x", "words": words}]
    # the third word falls in a sliver labelled as another speaker; the fifth is in a gap after the turn
    turns = [(0, 1.0, 0), (1.0, 1.5, 1), (1.5, 2.0, 0)]
    out, n = speakers.assign(segs, turns)
    assert n == 1 and len(out) == 1 and out[0]["speaker"] == "Speaker 1"
    assert out[0]["text"] == "one two three four five"


def test_assign_without_turns_leaves_segments_alone():
    from murmur import speakers
    segs = [{"start": 0, "end": 1, "text": "hi"}]
    assert speakers.assign(segs, []) == (segs, 0)


def test_speaker_output_formats(tmp_path):
    segs = [{"start": 0, "end": 2, "text": "Hello.", "speaker": "Speaker 1"},
            {"start": 2.2, "end": 4, "text": "Hi there.", "speaker": "Speaker 2"}]
    info = {"duration": 4, "language": "en", "language_probability": 1.0, "model": "m", "speakers": 2}
    files = cli.write_outputs(tmp_path / "a.wav", tmp_path / "a", segs, info, {"md", "txt", "srt", "json"})
    by_ext = {f.suffix: f.read_text(encoding="utf-8") for f in files}
    assert "**Speaker 1:** Hello." in by_ext[".md"] and "- Speakers: 2" in by_ext[".md"]
    assert by_ext[".txt"] == "Speaker 1: Hello.\n\nSpeaker 2: Hi there.\n"
    assert "Speaker 2: Hi there." in by_ext[".srt"]
    assert json.loads(by_ext[".json"])["segments"][1]["speaker"] == "Speaker 2"


def test_no_speaker_labels_when_not_requested(tmp_path):
    segs = [{"start": 0, "end": 2, "text": "Hello."}]
    info = {"duration": 2, "language": "en", "language_probability": 1.0, "model": "m"}
    files = cli.write_outputs(tmp_path / "a.wav", tmp_path / "a", segs, info, {"md", "txt"})
    assert all("Speaker" not in f.read_text(encoding="utf-8") for f in files)


def test_cluster_merges_same_voice_and_folds_tiny_speakers():
    import numpy as np
    from murmur import speakers
    a, b = np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32)
    near_a = np.array([0.95, 0.1, 0], dtype=np.float32)
    near_a /= np.linalg.norm(near_a)
    tiny = np.array([0.3, 0.3, 0.9], dtype=np.float32)
    tiny /= np.linalg.norm(tiny)
    embs = np.stack([a, b, near_a, tiny])
    w = np.array([60.0, 50.0, 20.0, 2.0])
    g = speakers._cluster(embs, w, 0, 0.55, 6.0)
    assert g[0] == g[2] and g[0] != g[1] and len(set(g)) == 2  # tiny folded into a neighbour
    assert len(set(speakers._cluster(embs, w, 3, 0.55, 0))) == 3  # exact count wins


def test_join_merges_neighbouring_turns_of_same_speaker():
    from murmur import speakers
    assert speakers._join([(0, 1, 0), (1.2, 2, 0), (2.1, 3, 1), (5, 6, 1)]) == [(0, 2, 0), (2.1, 3, 1), (5, 6, 1)]


# ---------------------------------------------------------------- live dashboard

def test_dash_tracks_words_progress_and_files():
    from murmur.dash import Dash
    d = Dash("m", "cuda", 2)
    d.file_start(1, "a.m4a", 100.0)
    d.segment(0, 10, "one two three")
    d.segment(10, 20, "four five")
    s = d.snapshot()
    assert (s["words"], s["segments"], s["audio_pos"], s["file"], s["files_total"]) == (5, 2, 20, "a.m4a", 2)
    assert s["recent"][-1]["text"] == "four five"
    d.file_done(100.0, 2.0)
    d.file_start(2, "b.m4a", 50.0)
    s = d.snapshot()
    assert s["words"] == 0 and s["total_words"] == 5 and s["total_audio"] == 100.0
    assert s["done"][0]["rt"] == 50.0


def test_dash_serves_state_and_page_on_localhost_only():
    import urllib.request
    from murmur.dash import Dash
    d = Dash("m", "cpu", 1)
    url = d.start(open_window=False)
    try:
        assert "MURMUR" in urllib.request.urlopen(url, timeout=5).read().decode()
        d.file_start(1, "x.wav", 10.0)
        state = json.loads(urllib.request.urlopen(url + "state", timeout=5).read())
        assert state["file"] == "x.wav" and state["phase"] == "transcribing"
        req = urllib.request.Request(url + "state", headers={"Host": "evil.example"})
        with pytest.raises(Exception):
            urllib.request.urlopen(req, timeout=5)
        assert url.startswith("http://127.0.0.1:")
    finally:
        d.stop()


# ---------------------------------------------------------------- accuracy helpers

def test_collapse_repeats_trims_loops_but_keeps_normal_text():
    from murmur import accuracy
    assert accuracy.collapse_repeats("and and and and and then we left") == "and and and then we left"
    assert accuracy.collapse_repeats("thank you thank you thank you thank you thank you") == "thank you thank you thank you"
    assert accuracy.collapse_repeats("no no we said no") == "no no we said no"


def test_tidy_drops_invented_phrase_only_when_unsure():
    from murmur import accuracy
    sure = {"text": "Thank you.", "_lp": -0.2, "_ns": 0.0}
    unsure = {"text": "Thank you.", "_lp": -1.4, "_ns": 0.1}
    assert accuracy.tidy([sure]) == [sure]
    assert accuracy.tidy([unsure]) == []


def test_vad_threshold_defaults_by_model():
    import argparse
    from murmur import accuracy
    ns = argparse.Namespace()
    assert accuracy.Opts.from_args(ns, large=False).vad_threshold == 0.35
    assert accuracy.Opts.from_args(ns, large=True).vad_threshold == 0.5
    ns = argparse.Namespace(x_vad_threshold=0.2)
    assert accuracy.Opts.from_args(ns, large=False).vad_threshold == 0.2
