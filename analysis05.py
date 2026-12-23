"""Extra analyses requested in review (CPU only).

All functions take plain DataFrames / arrays so they can be tested without the real data.
Scores: higher = more bona fide. labels: 1 = bona fide, 0 = spoof.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


# ---------------------------------------------------------------- metrics
def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2


def thr_eer(y, s):
    fpr, tpr, t = roc_curve(y, s, pos_label=1)
    return t[np.nanargmin(np.abs((1 - tpr) - fpr))]


def thr_fa(y, s, fa=0.01):
    """Threshold rejecting a fraction `fa` of bona fide trials (false-alarm target)."""
    return np.quantile(np.asarray(s)[np.asarray(y) == 1], fa)


def rates(y, s, t):
    y, s = np.asarray(y), np.asarray(s)
    return 100 * np.mean(s[y == 1] < t), 100 * np.mean(s[y == 0] >= t)  # false alarm, miss


def strat_folds(meta, k=2, seed=0):
    """Fold id per row, stratified by generator (bona fide is its own group)."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(meta), dtype=int)
    for _, idx in meta.groupby("generator").indices.items():
        idx = rng.permutation(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


# ---------------------------------------------------------------- RQ3: thresholds without test leakage
def crossfit_rates(meta, scores, conds, k=2, seed=0, fa_target=0.01):
    """scores: dict cond -> score array aligned with meta (must include 'clean').
    The threshold is chosen on clean audio of the other folds and applied to the held-out fold.
    Returns rows (condition, operating_point, false_alarm_%, miss_%)."""
    y = (meta["label"] == "bonafide").astype(int).to_numpy()
    fold = strat_folds(meta, k, seed)
    out = []
    for op in ["EER-clean", f"FA{int(fa_target*100)}%-clean"]:
        for cond in ["clean"] + conds:
            fa_n = miss_n = n_b = n_s = 0
            for f in range(k):
                cal, tst = fold != f, fold == f
                sc = scores["clean"]
                t = thr_eer(y[cal], sc[cal]) if op.startswith("EER") else thr_fa(y[cal], sc[cal], fa_target)
                s = scores[cond][tst]; yy = y[tst]
                fa_n += np.sum(s[yy == 1] < t); n_b += np.sum(yy == 1)
                miss_n += np.sum(s[yy == 0] >= t); n_s += np.sum(yy == 0)
            out.append((cond, op, 100 * fa_n / n_b, 100 * miss_n / n_s))
    return pd.DataFrame(out, columns=["condition", "operating_point", "false_alarm_%", "miss_%"])


def paired_delta(meta, s_clean, s_cond, n_boot=1000, seed=0):
    """EER(cond) - EER(clean) on the same utterances, paired stratified bootstrap. Returns (delta, lo, hi, rel%)."""
    y = (meta["label"] == "bonafide").astype(int).to_numpy()
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    base = eer(y, s_clean)
    d0 = eer(y, s_cond) - base
    ds = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        ds.append(eer(y[i], s_cond[i]) - eer(y[i], s_clean[i]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, lo, hi, 100 * d0 / base if base > 0 else np.nan


def score_shift(meta, s_clean, s_cond):
    """Mean score change per group (bona fide / each generator), in units of the clean pooled SD."""
    sd = np.std(s_clean)
    rows = []
    for g, idx in meta.groupby("generator").indices.items():
        rows.append((g, np.mean(s_clean[idx]), np.mean(s_cond[idx]), (np.mean(s_cond[idx]) - np.mean(s_clean[idx])) / sd))
    return pd.DataFrame(rows, columns=["group", "mean_clean", "mean_codec", "shift_in_sd"])


# ---------------------------------------------------------------- RQ2 robustness (on frozen embeddings)
def subsample_repeats(fit, score, Xtr, ytr, gtr, Xte, yte, gte, train_gens, n_rep=10, frac=0.8, seed=0):
    """Refit the final layer on random 80% subsets of the adaptation set; EER per generator, mean and SD."""
    rng = np.random.default_rng(seed)
    keep_tr = (ytr == 1) | np.isin(gtr, train_gens)
    idx_all = np.where(keep_tr)[0]
    gens = sorted(set(gte[yte == 0]))
    res = {g: [] for g in ["All"] + gens}
    for _ in range(n_rep):
        idx = rng.choice(idx_all, int(frac * len(idx_all)), replace=False)
        clf = fit(Xtr[idx], ytr[idx])
        s = score(clf, Xte)
        res["All"].append(eer(yte, s))
        for g in gens:
            m = (yte == 1) | (gte == g)
            res[g].append(eer(yte[m], s[m]))
    return pd.DataFrame([(g, np.mean(v), np.std(v, ddof=1)) for g, v in res.items()],
                        columns=["generator", "EER_mean_%", "EER_sd"])


def size_matched_aug(fit, score, feats, conds, held, seed=0):
    """Codec augmentation with the SAME number of training rows as clean-only training:
    the training utterances are split across clean + the other codecs (each utterance used once)."""
    mt, Xc = feats["train"]["clean"]
    y = (mt["label"] == "bonafide").astype(int).to_numpy()
    rng = np.random.default_rng(seed)
    use = ["clean"] + [c for c in conds if c != held]
    part = rng.permutation(len(y)) % len(use)
    X = np.concatenate([feats["train"][c][1][part == j] for j, c in enumerate(use)])
    yy = np.concatenate([y[part == j] for j in range(len(use))])
    return fit(X, yy)


# ---------------------------------------------------------------- shortcut checks
def audio_meta_features(x, sr=16000):
    """Simple non-linguistic features: duration, loudness, peak, silence and spectral shape."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    frame = int(0.025 * sr); hop = int(0.010 * sr)
    if n < frame:
        x = np.pad(x, (0, frame - n))
    nf = 1 + (len(x) - frame) // hop
    fr = np.lib.stride_tricks.as_strided(x, (nf, frame), (x.strides[0] * hop, x.strides[0]))
    e = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-10)
    sil = e < (e.max() - 40)
    lead = np.argmax(~sil) if (~sil).any() else nf
    trail = np.argmax(~sil[::-1]) if (~sil).any() else nf
    spec = np.abs(np.fft.rfft(fr * np.hanning(frame), axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    cum = np.cumsum(spec, axis=1)
    roll = freqs[np.argmax(cum >= 0.95 * cum[:, -1:], axis=1)]
    centroid = (spec * freqs).sum(1) / (spec.sum(1) + 1e-10)
    zcr = np.mean(np.abs(np.diff(np.sign(x))) > 0)
    return dict(duration_s=n / sr, rms_db=10 * np.log10(np.mean(x ** 2) + 1e-10), peak=float(np.max(np.abs(x))),
                silence_frac=float(sil.mean()), lead_sil_s=lead * hop / sr, trail_sil_s=trail * hop / sr,
                rolloff95_mean=float(roll.mean()), centroid_mean=float(centroid.mean()), zcr=float(zcr))


def overlap_report(meta_all):
    """meta_all: SEA-Spoof Vietnamese metadata (all splits). Text overlap between splits, by label,
    and bona fide sources."""
    m = meta_all.copy()
    m["text_norm"] = m["text"].astype(str).str.lower().str.replace(r"[^\w\s]", "", regex=True).str.split().str.join(" ")
    tr_text = set(m.loc[m["split"] == "train", "text_norm"])
    rows = []
    for split in [x for x in m["split"].dropna().unique() if x != "train"]:
        for lab in ["bonafide", "spoof"]:
            sub = m[(m["split"] == split) & (m["label"] == lab)]
            rows.append((split, lab, len(sub), 100 * sub["text_norm"].isin(tr_text).mean()))
    text = pd.DataFrame(rows, columns=["split", "label", "n", "text_seen_in_train_%"])
    src_cols = [c for c in ["source_dataset", "mapping_source", "text_source"] if c in m]
    sources = m[m["label"] == "bonafide"].groupby(["split"] + src_cols[:1]).size().rename("n").reset_index() if src_cols else None
    return text, sources
