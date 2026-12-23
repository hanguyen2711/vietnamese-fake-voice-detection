"""Fast channel simulation: many short clips are joined into one stream (with silence between them),
encoded and decoded ONCE per codec with ffmpeg, then cut back into clips.

This replaces two ffmpeg processes per file (slow on Colab's 2 CPU cores) by two per chunk.
The codec delay is measured by cross-correlation at the start and the end of each chunk
and corrected (linear in between), so every clip is cut at the right place.
"""
import subprocess

import numpy as np

SR = 16000
ENC = {
    "g711": "-ar 8000 -c:a pcm_mulaw -f wav",
    "amrnb": "-ar 8000 -c:a libopencore_amrnb -b:a 12.2k -f amr",
    "opus": "-c:a libopus -b:a 16k -f ogg",
    "mp3": "-c:a libmp3lame -b:a 64k -f mp3",
}
NEED = {"g711": "pcm_mulaw", "amrnb": "libopencore_amrnb", "opus": "libopus", "mp3": "libmp3lame"}


def _run_codec(x, cond):
    """float32 mono 16 kHz -> encode with `cond` -> decode -> float32 mono 16 kHz."""
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    cmd = (f"ffmpeg -nostdin -hide_banner -loglevel error -f s16le -ar {SR} -ac 1 -i pipe:0 {ENC[cond]} pipe:1 | "
           f"ffmpeg -nostdin -hide_banner -loglevel error -i pipe:0 -f s16le -ar {SR} -ac 1 pipe:1")
    p = subprocess.run(cmd, shell=True, input=pcm, capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"ffmpeg {cond} failed: {p.stderr.decode()[-500:]}")
    return np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32767


def _lag(ref, out, start, length, max_lag):
    """Delay (samples) of `out` relative to `ref` around position `start`, searched in [-max_lag, max_lag]."""
    a = ref[start:start + length]
    best, best_v = 0, -np.inf
    lo, hi = -max_lag, max_lag
    seg = out[max(0, start + lo): start + length + hi]
    off = max(0, start + lo) - start
    # normalised cross-correlation via FFT
    n = len(seg) + len(a)
    c = np.fft.irfft(np.fft.rfft(seg, n) * np.conj(np.fft.rfft(a, n)), n)[: len(seg) - len(a) + 1]
    lags = np.arange(len(c)) + off
    ok = (lags >= lo) & (lags <= hi)
    i = np.argmax(np.where(ok, c, -np.inf))
    return int(lags[i]), float(c[i] / (np.linalg.norm(a) * np.linalg.norm(seg[i:i + len(a)]) + 1e-9))


def codec_clips(clips, cond, gap_sec=0.5, chunk=800, max_lag=4000, progress=True):
    """clips: list of float32 arrays at 16 kHz. Returns (list of processed arrays of the same lengths,
    list of per-chunk (lag_start, lag_end, corr_start, corr_end) for checking)."""
    gap = np.zeros(int(gap_sec * SR), dtype=np.float32)
    out_clips, diag = [], []
    rng = range(0, len(clips), chunk)
    if progress:
        from tqdm.auto import tqdm
        rng = tqdm(rng, desc=f"Codec {cond}", unit="lô")
    for c0 in rng:
        part = clips[c0:c0 + chunk]
        starts, pieces, pos = [], [gap], len(gap)
        for x in part:
            starts.append(pos)
            pieces += [x.astype(np.float32), gap]
            pos += len(x) + len(gap)
        ref = np.concatenate(pieces)
        dec = _run_codec(ref, cond)
        dec = np.concatenate([dec, np.zeros(max(0, len(ref) + 2 * max_lag - len(dec)), np.float32)])
        L0 = min(len(part[0]), 2 * SR)
        L1 = min(len(part[-1]), 2 * SR)
        lag0, r0 = _lag(ref, dec, starts[0], L0, max_lag)
        lag1, r1 = _lag(ref, dec, starts[-1], L1, max_lag)
        diag.append((lag0, lag1, r0, r1))
        span = max(1, starts[-1] - starts[0])
        for s, x in zip(starts, part):
            lag = int(round(lag0 + (lag1 - lag0) * (s - starts[0]) / span))
            b = s + lag
            seg = dec[b:b + len(x)]
            if len(seg) < len(x):
                seg = np.concatenate([seg, np.zeros(len(x) - len(seg), np.float32)])
            out_clips.append(seg)
    return out_clips, diag
