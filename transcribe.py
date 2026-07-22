#!/usr/bin/env python3
"""
Local voice-memo transcription via faster-whisper (CPU, int8).
Point it at files, globs, or folders; get .txt (+ optional .srt/.vtt/.json) back.

Examples:
    transcribe memo.m4a
    transcribe ~/memos/                       # every audio file in the folder
    transcribe *.mp3 --format srt
    transcribe rambling.wav --model medium     # faster, slightly less accurate
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

AUDIO_EXTS = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".opus",
              ".aac", ".wma", ".mp4", ".mov", ".webm", ".mkv"}


def collect_inputs(paths):
    files = []
    for p in paths:
        pp = Path(p).expanduser()
        if pp.is_dir():
            files += [f for f in sorted(pp.rglob("*")) if f.suffix.lower() in AUDIO_EXTS]
        elif pp.exists():
            files.append(pp)
        else:  # let the shell not-expand a glob still work
            from glob import glob
            files += [Path(g) for g in sorted(glob(p))]
    # de-dupe, keep order
    seen, out = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def probe_duration(path):
    """Audio/video length in seconds via ffprobe, or None if it can't be read."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except (ValueError, subprocess.SubprocessError, OSError):
        return None


def fmt_dur(seconds):
    """Human duration: 04:12 or 1:02:33."""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_ts(seconds, sep=","):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def consume_with_progress(segments, total, stop, progress_path=None,
                          progress_words=100, progress_frac=0.10,
                          verbose=0, live_path=None):
    """Drain the transcribe() generator, drawing a live bar off segment end-times.
    Whisper emits segments in time order, so seg.end/duration ~= how far along we are.
    `stop` is a threading.Event set from the main thread on Ctrl+C — we bail at the
    next segment boundary so the partial transcript still gets written.
    If `progress_path` is set, the running transcript is rewritten there every
    ~progress_words words (or every progress_frac of the audio), so you can peek at
    partial output mid-run and keep something if the process is hard-killed.
    If `verbose` > 0 and `live_path` is set, the growing transcript is rewritten to
    live_path every `verbose` words so you can tail -f the real output file."""
    segs = []
    interrupted = False
    width = 32
    words_since = 0
    last_frac = 0.0
    live_words = []   # flat list of segment chunks for the --verbose live file
    live_since = 0

    def flush_progress():
        try:
            progress_path.write_text(
                "\n".join(x.text.strip() for x in segs) + "\n", encoding="utf-8")
        except OSError:
            pass  # a failed checkpoint must never kill the actual transcription

    def flush_live():
        try:
            live_path.write_text("".join(live_words).strip() + "\n", encoding="utf-8")
        except OSError:
            pass

    try:
        for s in segments:
            if stop.is_set():
                interrupted = True
                break
            segs.append(s)
            frac = min(s.end / total, 1.0) if total else 0.0
            if total:
                filled = int(frac * width)
                bar = "#" * filled + "-" * (width - filled)
                sys.stderr.write(f"\r    [{bar}] {frac*100:5.1f}%  "
                                 f"{s.end:6.1f}/{total:.0f}s")
            else:  # unknown duration: just show elapsed audio + a spinner-ish count
                sys.stderr.write(f"\r    ...{len(segs)} segments, {s.end:6.1f}s")
            sys.stderr.flush()

            # --verbose: stream the growing transcript to the real output file
            # (segment granularity — flush once >= `verbose` new words have landed)
            if verbose and live_path:
                live_words.append(" " + s.text.strip())
                live_since += len(s.text.split())
                if live_since >= verbose:
                    flush_live()
                    live_since = 0

            if progress_path:
                words_since += len(s.text.split())
                if ((progress_words and words_since >= progress_words)
                        or (total and frac - last_frac >= progress_frac)):
                    flush_progress()
                    words_since = 0
                    last_frac = frac
    except KeyboardInterrupt:
        interrupted = True  # keep whatever we've decoded so far
    if verbose and live_path and live_since:
        flush_live()  # write the trailing < N words
    sys.stderr.write("\r" + " " * 60 + "\r")  # wipe the bar line
    sys.stderr.flush()
    return segs, interrupted


def write_outputs(src, segs, info, outdir, formats, raw_lines=False):
    stem = src.stem
    base = (outdir / stem) if outdir else src.with_suffix("")
    written = []

    if "txt" in formats:
        p = base.with_suffix(".txt")
        if raw_lines:  # one line per Whisper segment (breaks at every pause)
            body = "\n".join(s.text.strip() for s in segs)
        else:          # flow segments into continuous prose
            body = " ".join(s.text.strip() for s in segs)
        p.write_text(body + "\n", encoding="utf-8")
        written.append(p)
    if "srt" in formats:
        p = base.with_suffix(".srt")
        lines = []
        for i, s in enumerate(segs, 1):
            lines += [str(i),
                      f"{fmt_ts(s.start)} --> {fmt_ts(s.end)}",
                      s.text.strip(), ""]
        p.write_text("\n".join(lines), encoding="utf-8")
        written.append(p)
    if "vtt" in formats:
        p = base.with_suffix(".vtt")
        lines = ["WEBVTT", ""]
        for s in segs:
            lines += [f"{fmt_ts(s.start, '.')} --> {fmt_ts(s.end, '.')}",
                      s.text.strip(), ""]
        p.write_text("\n".join(lines), encoding="utf-8")
        written.append(p)
    if "json" in formats:
        p = base.with_suffix(".json")
        payload = {
            "source": str(src),
            "language": info.language,
            "language_probability": round(info.language_probability, 3),
            "duration": round(info.duration, 2),
            "segments": [{"start": round(s.start, 2), "end": round(s.end, 2),
                          "text": s.text.strip()} for s in segs],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(p)
    return written, segs


def main():
    ap = argparse.ArgumentParser(description="Local transcription with faster-whisper.")
    ap.add_argument("inputs", nargs="+", help="audio files, globs, or folders")
    ap.add_argument("--model", default="large-v3",
                    help="large-v3 (best) | distil-large-v3 (fast, EN) | medium | small | base | tiny")
    ap.add_argument("--lang", default=None, help="force language code (e.g. en); default: auto-detect")
    ap.add_argument("--format", default="txt",
                    help="comma list: txt,srt,vtt,json  (or 'all')")
    ap.add_argument("--outdir", default=None, help="write transcripts here (default: next to source)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    ap.add_argument("--compute-type", default="int8", help="int8 | int8_float32 | float32")
    ap.add_argument("--no-vad", action="store_true", help="disable voice-activity filtering")
    ap.add_argument("--progress-words", type=int, default=100,
                    help="rewrite <name>-progress.txt every N words (0 = off)")
    ap.add_argument("--no-progress-file", action="store_true",
                    help="don't write the live <name>-progress.txt checkpoint")
    ap.add_argument("--raw-lines", action="store_true",
                    help="txt: one line per segment (default: flow into prose)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-transcribe files even if a .txt already exists (default: skip them)")
    ap.add_argument("--verbose", type=int, default=0, metavar="N",
                    help="live-write the real .txt every N words as it transcribes; "
                         "tail -f it to watch (segment granularity)")
    args = ap.parse_args()

    formats = {"txt", "srt", "vtt", "json"} if args.format == "all" \
        else {f.strip() for f in args.format.split(",") if f.strip()}

    inputs = collect_inputs(args.inputs)
    if not inputs:
        sys.exit("No audio files matched.")

    outdir = Path(args.outdir).expanduser() if args.outdir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)

    # Do all the heavy lifting in a daemon thread; the main thread stays free to
    # catch Ctrl+C *instantly* (a sleeping thread gets the signal, native code can't).
    stop = threading.Event()
    worker = threading.Thread(
        target=run_all, args=(inputs, outdir, formats, args, stop), daemon=True)
    worker.start()
    try:
        while worker.is_alive():
            worker.join(0.2)  # wake every 0.2s so a pending Ctrl+C can raise here
    except KeyboardInterrupt:
        stop.set()  # ask the worker to bail at the next segment & flush a partial
        sys.stderr.write("\n^C — stopping (saving any completed work)...\n")
        sys.stderr.flush()
        worker.join(2.0)  # brief grace for the current segment to finish writing
        os._exit(130)     # hard exit past the stuck CTranslate2 native threads


def run_all(inputs, outdir, formats, args, stop):
    prog_t0 = time.time()
    last_elapsed = None
    print(f"Started {datetime.now():%Y-%m-%d %H:%M:%S}  ·  {len(inputs)} file(s)",
          file=sys.stderr)

    # Skip files that already have a .txt sitting next to them (resume a batch).
    if not args.overwrite:
        kept, skipped = [], 0
        for src in inputs:
            done = ((outdir / src.stem) if outdir else src.with_suffix("")).with_suffix(".txt")
            if done.exists():
                skipped += 1
            else:
                kept.append(src)
        if skipped:
            print(f"Skipping {skipped} already-transcribed (have .txt) · "
                  f"--overwrite to redo. {len(kept)} left.", file=sys.stderr)
        inputs = kept
    if not inputs:
        print("Nothing to do — everything's already transcribed.", file=sys.stderr)
        return

    # Preflight: add up how much audio we're about to chew through.
    print("Scanning durations...", file=sys.stderr, flush=True)
    total_audio = 0.0
    n_known = 0
    for src in inputs:
        if stop.is_set():
            return
        d = probe_duration(src)
        if d:
            total_audio += d
            n_known += 1
    unknown = len(inputs) - n_known
    extra = f" ({unknown} unreadable/skipped in tally)" if unknown else ""
    eta = f"  ~{fmt_dur(total_audio / 1.5)} est @ 1.5x" if total_audio else ""
    print(f"Queue: {len(inputs)} file(s) · {fmt_dur(total_audio)} of audio{extra}{eta}\n",
          file=sys.stderr)

    from faster_whisper import WhisperModel
    print(f"Loading model '{args.model}' (cpu/{args.compute_type})... "
          f"first run downloads it (~once).", file=sys.stderr)
    t0 = time.time()
    model = WhisperModel(args.model, device="cpu",
                         compute_type=args.compute_type,
                         cpu_threads=args.threads)
    print(f"Model ready in {time.time()-t0:.1f}s. {len(inputs)} file(s).\n", file=sys.stderr)

    for i, src in enumerate(inputs, 1):
        if stop.is_set():
            break
        last_str = fmt_dur(last_elapsed) if last_elapsed is not None else "—"
        print(f"[{datetime.now():%H:%M:%S}] [{i}/{len(inputs)}] {src.name}  "
              f"(total {fmt_dur(time.time() - prog_t0)} · last file {last_str})",
              file=sys.stderr, flush=True)
        t = time.time()
        # --- transcription core: original, untouched. leave this alone. ---
        segments, info = model.transcribe(
            str(src),
            language=args.lang,
            vad_filter=not args.no_vad,
            beam_size=5,
        )
        # -----------------------------------------------------------------
        dur = getattr(info, "duration", 0) or 0

        obase = (outdir / src.stem) if outdir else src.with_suffix("")

        # live checkpoint file: <stem>-progress.txt next to where output lands
        prog_path = None
        if not args.no_progress_file:
            prog_path = obase.with_name(f"{obase.name}-progress.txt")

        # --verbose live-writes the REAL output .txt as it goes
        live_path = obase.with_suffix(".txt") if (args.verbose and "txt" in formats) else None

        segs, interrupted = consume_with_progress(
            segments, dur, stop, progress_path=prog_path,
            progress_words=args.progress_words,
            verbose=args.verbose, live_path=live_path)
        elapsed = time.time() - t

        if interrupted:
            # Interrupted mid-file: do NOT write a final .txt. skip-existing keys on
            # .txt, so a partial .txt would make the next run skip the rest of the
            # file. Stash what we decoded in <name>-progress.txt (which skip ignores)
            # so the rerun re-transcribes the whole thing.
            if prog_path:
                try:
                    prog_path.write_text(
                        " ".join(s.text.strip() for s in segs) + "\n", encoding="utf-8")
                except OSError:
                    pass
            # if --verbose was live-writing the real .txt, drop that partial too
            if live_path and live_path.exists():
                try:
                    live_path.unlink()
                except OSError:
                    pass
            where = prog_path.name if prog_path else "(nowhere: --no-progress-file)"
            print(f"    {info.language} · {len(segs)} segments so far · PARTIAL kept "
                  f"in {where}, .txt NOT written", file=sys.stderr)
            print("^C — stopped. Rerun to transcribe this file from scratch.",
                  file=sys.stderr)
            return

        written, segs = write_outputs(src, segs, info, outdir, formats,
                                      raw_lines=args.raw_lines)

        # final .txt now exists and supersedes the checkpoint — drop it.
        if prog_path and "txt" in formats:
            try:
                prog_path.unlink(missing_ok=True)
            except OSError:
                pass

        speed = (dur / elapsed) if elapsed else 0
        print(f"    {info.language} · {dur:.0f}s audio in {elapsed:.0f}s "
              f"({speed:.1f}x) · {len(segs)} segments", file=sys.stderr)
        for w in written:
            print(f"    -> {w}", file=sys.stderr)
        last_elapsed = elapsed
        print(file=sys.stderr)

    print(f"Done  ·  {len(inputs)} file(s) in {fmt_dur(time.time() - prog_t0)} total",
          file=sys.stderr)


if __name__ == "__main__":
    main()
