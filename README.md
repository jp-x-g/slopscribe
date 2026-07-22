# slopscribe

Local voice-memo transcription via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CPU, int8). No cloud, no API keys — point it at files, globs, or folders and get `.txt` (and optionally `.srt`/`.vtt`/`.json`) back.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Needs `ffmpeg`/`ffprobe` on your PATH for duration scanning and decoding.

## Usage

```bash
./transcribe memo.m4a
./transcribe ~/memos/                    # every audio file in the folder, recursively
./transcribe *.mp3 --format srt
./transcribe rambling.wav --model medium # faster, slightly less accurate
```

`transcribe` is a thin wrapper that runs `transcribe.py` inside `.venv`.

## Handy flags

- `--model` — `large-v3` (default, best) · `distil-large-v3` (fast, EN) · `medium`/`small`/`base`/`tiny`
- `--format` — comma list of `txt,srt,vtt,json`, or `all`
- `--outdir DIR` — write transcripts there instead of next to the source
- `--lang en` — skip auto-detect and force a language
- `--verbose N` — live-write the real `.txt` every N words as it decodes (`tail -f` to watch)
- `--overwrite` — re-do files that already have a `.txt` (default: skip, so batches resume)
- `--raw-lines` — one line per segment in the `.txt` (default: flow into prose)
- `--progress-words N` / `--no-progress-file` — tune or disable the mid-run checkpoint

## Notes

- Batches are **resumable**: files with an existing `.txt` are skipped unless `--overwrite`.
- Writes a `<name>-progress.txt` checkpoint as it goes, so a hard kill mid-file still leaves partial output. It's deleted once the final `.txt` lands.
- `Ctrl+C` stops cleanly at the next segment boundary and saves whatever's decoded so far.
