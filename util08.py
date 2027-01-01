"""Helpers for notebook 08: AASIST embeddings, ViMD preparation, false alarms by region, timing."""
import io
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf


# ------------------------------------------------------------------ AASIST
def pad(x, n=64600):
    """Same as AASIST's data_utils.pad: cut or repeat to n samples (about 4 s at 16 kHz)."""
    if len(x) >= n:
        return x[:n]
    return np.tile(x, int(n / len(x)) + 1)[:n]


def load16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    assert sr == 16000, f"{path}: {sr} Hz"
    return x


def aasist_extract(net, device, paths, root, out, batch=64):
    """Pooled embedding that feeds AASIST's final layer (160 values) + its bona fide logit."""
    import torch
    if os.path.exists(out):
        print("đã có", os.path.basename(out))
        return
    embs, scores = [], []
    for i in range(0, len(paths), batch):
        x = torch.tensor(np.stack([pad(load16k(os.path.join(root, p))) for p in paths[i:i + batch]])).to(device)
        with torch.no_grad():
            h, o = net(x)
        embs.append(h.float().cpu().numpy().astype(np.float16))
        scores.append(o[:, 1].float().cpu().numpy())
    tmp = out + ".tmp.npz"
    np.savez(tmp, path=np.array(paths, dtype=str), emb=np.concatenate(embs), score=np.concatenate(scores))
    os.replace(tmp, out)
    print("saved", os.path.basename(out))


def time_forward(fn, x, device, runs=20, warm=3):
    """Median time of one forward pass in milliseconds."""
    import torch
    ts = []
    with torch.no_grad():
        for i in range(warm + runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            fn(x)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warm:
                ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


# ------------------------------------------------------------------ ViMD
def _pick(cols, *names):
    for n in names:
        if n in cols:
            return n
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def decode_audio(a):
    """ViMD stores audio as {'bytes': ..., 'path': ...} (Hugging Face Audio). Returns mono float32 and rate."""
    if isinstance(a, dict):
        if a.get("array") is not None:
            return np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])
        data = a.get("bytes")
    else:
        data = a
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return x.mean(axis=1), sr
    except Exception:
        import librosa
        x, sr = librosa.load(io.BytesIO(data), sr=None, mono=True)
        return x.astype(np.float32), sr


def prepare_vimd(parquet_files, out_dir, open_file=open, max_per_region=None, seed=0):
    """Write every recording as 16 kHz mono FLAC (out_dir/<filename>.flac) and return its metadata.
    `open_file` lets the caller read from Hugging Face (HfFileSystem.open) or from local files."""
    import librosa
    import pyarrow.parquet as pq
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for f in parquet_files:
        with open_file(f, "rb") as fh:
            pf = pq.ParquetFile(fh)
            cols = pf.schema_arrow.names
            c_audio = _pick(cols, "audio")
            c_name = _pick(cols, "filename", "file_name", "id", "name")
            c_region = _pick(cols, "region")
            c_prov = _pick(cols, "province", "province_code")
            c_spk = _pick(cols, "speakerID", "speaker_id", "speaker")
            c_gender = _pick(cols, "gender")
            assert c_audio and c_region, f"Không thấy cột audio/region. Các cột: {cols} – chụp gửi Claude"
            for batch in pf.iter_batches(batch_size=32):
                for r in batch.to_pylist():
                    name = str(r[c_name]) if c_name else f"vimd_{len(rows):05d}"
                    name = os.path.splitext(os.path.basename(name))[0]
                    path = f"{name}.flac"
                    if not os.path.exists(os.path.join(out_dir, path)):
                        x, sr = decode_audio(r[c_audio])
                        if sr != 16000:
                            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
                        sf.write(os.path.join(out_dir, path), x, 16000, format="FLAC")
                        dur = len(x) / 16000
                    else:
                        dur = sf.info(os.path.join(out_dir, path)).duration
                    rows.append(dict(path=path, region=r[c_region],
                                     province=r.get(c_prov) if c_prov else None,
                                     speaker=r.get(c_spk) if c_spk else None,
                                     gender=r.get(c_gender) if c_gender else None,
                                     duration_s=dur))
    meta = pd.DataFrame(rows)
    if max_per_region:
        meta = (meta.groupby("region", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), max_per_region), random_state=seed))
                .reset_index(drop=True))
    return meta


# ------------------------------------------------------------------ false alarms by region
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def thresholds(y, s, fa=0.01):
    """Threshold at the EER point and at 1% false alarms, both set on SEA-Spoof data (y: 1 = bona fide)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, t = roc_curve(y, s, pos_label=1)
    t_eer = t[np.nanargmin(np.abs((1 - tpr) - fpr))]
    t_fa = np.quantile(s[y == 1], fa)     # 1% of SEA-Spoof genuine speech falls below it
    return {"EER point": t_eer, "1% FA": t_fa}


def false_alarms(groups, s, thr):
    """False-alarm rate (% of genuine utterances scored below the threshold) per group, with Wilson CI,
    and a chi-square test of whether the rate differs between groups."""
    from scipy.stats import chi2_contingency
    rows, table = [], []
    for g in pd.unique(groups):
        m = np.asarray(groups) == g
        k, n = int((s[m] < thr).sum()), int(m.sum())
        lo, hi = wilson(k, n)
        rows.append((g, n, 100 * k / n, lo, hi, float(np.mean(s[m]))))
        table.append([k, n - k])
    table = np.array(table)
    p = chi2_contingency(table)[1] if len(table) > 1 and table[:, 0].sum() > 0 and table[:, 1].sum() > 0 else np.nan
    df = pd.DataFrame(rows, columns=["group", "n", "FA_%", "CI_low", "CI_high", "mean_score"])
    return df, p
