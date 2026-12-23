import re
import unicodedata
import numpy as np
import pandas as pd

GEN_KEYS = ["vits", "edge", "f5", "heygen", "chatgpt", "minimax", "online"]


def trim_silence(x, sr=16000, top_db=40.0, pad_s=0.05, min_s=0.3):
    """Cut leading and trailing frames quieter than (loudest frame - top_db), keep pad_s on each side.
    Same 25 ms / 10 ms frames and 40 dB rule as the silence measure in audio_meta_features.
    Returns (trimmed signal, removed_lead_s, removed_trail_s); the original if the result would be < min_s."""
    x = np.asarray(x, dtype=np.float32)
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < frame:
        return x, 0.0, 0.0
    nf = 1 + (len(x) - frame) // hop
    fr = np.lib.stride_tricks.as_strided(x, (nf, frame), (x.strides[0] * hop, x.strides[0]))
    e = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-10)
    on = np.flatnonzero(e >= e.max() - top_db)
    if len(on) == 0:
        return x, 0.0, 0.0
    pad = int(pad_s * sr)
    a = max(0, on[0] * hop - pad)
    b = min(len(x), on[-1] * hop + frame + pad)
    if b - a < min_s * sr:
        return x, 0.0, 0.0
    return x[a:b], a / sr, (len(x) - b) / sr


def norm_text(s):
    """Lower-case, NFC, drop punctuation (Python re, so Vietnamese letters are kept), collapse spaces."""
    f = lambda t: " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", str(t)).lower()).split())
    return pd.Series([f(t) for t in s], index=s.index)


def annotate(df, meta_all):
    """Add label/generator/text from SEA-Spoof metadata, plus bona fide source, VIVOS speaker and
    whether the text occurs anywhere in the SEA-Spoof train split."""
    df = df[["path"]].copy()
    df["utterance_id"] = df["path"].str.split("/").str[-1].str.replace(r"\.[^.]+$", "", regex=True)
    df["split"] = df["path"].str.split("/").str[0]
    m = meta_all[["utterance_id", "split", "label", "generator", "text"]].drop_duplicates(["utterance_id", "split"])
    df = df.merge(m, on=["utterance_id", "split"], how="left")
    assert df["label"].notna().all(), "some utterances have no metadata"
    bona = df["label"] == "bonafide"
    df["src"] = np.where(~bona, "spoof", np.where(df["path"].str.contains("common_voice"), "CommonVoice", "VIVOS"))
    df["spk"] = np.where(bona, df["path"].str.extract(r"(VIVOS(?:SPK|DEV)\d+)")[0], None)
    train_text = set(norm_text(meta_all.loc[meta_all["split"] == "train", "text"]))
    df["text_unseen"] = ~norm_text(df["text"]).isin(train_text)
    return df


def lab(df):
    return (df["label"] == "bonafide").astype(int).to_numpy()


def per_source_eer(df, s, eer_ci, n_boot=500):
    """Pooled EER with all bona fide, Common Voice bona fide only, VIVOS bona fide only (spoofs: all)."""
    y = lab(df)
    rows = []
    for name, keep in [("all_bona", np.ones(len(df), bool)),
                       ("CommonVoice_bona", (df["src"] != "VIVOS").to_numpy()),
                       ("VIVOS_bona", (df["src"] != "CommonVoice").to_numpy())]:
        e, lo, hi = eer_ci(y[keep], np.asarray(s)[keep], n_boot)
        rows.append((name, e, lo, hi, int(y[keep].sum())))
    return pd.DataFrame(rows, columns=["bona_fide_set", "EER_%", "CI_low", "CI_high", "n_bona"])


def speaker_split(df):
    """Deterministic half split of the VIVOS speakers in df: every second speaker in sorted order goes to B."""
    spk = sorted(df["spk"].dropna().unique())
    return set(spk[1::2])


def probe_eval(tr, ev, Xtr, Xev, fit, score, eer_ci, gens, held_spk, n_boot=500):
    """Train the output layer on bona fide + `gens`; evaluate on several test sets.
    'spk_*' rows compare two classifiers on the same test set (VIVOS speakers B vs all spoofs):
    one trained with those speakers' train-split utterances, one trained without them."""
    ytr, yev = lab(tr), lab(ev)
    base = (ytr == 1) | tr["generator"].isin(gens).to_numpy()
    s = score(fit(Xtr[base], ytr[base]), Xev)
    no_b = base & ~tr["spk"].isin(held_spk).to_numpy()
    s_nob = score(fit(Xtr[no_b], ytr[no_b]), Xev)
    spoof = (ev["label"] == "spoof").to_numpy()
    sets = [
        ("full", s, np.ones(len(ev), bool)),
        ("text_unseen", s, ev["text_unseen"].to_numpy()),
        ("CommonVoice_bona", s, spoof | (ev["src"] == "CommonVoice").to_numpy()),
        ("VIVOS_bona", s, spoof | (ev["src"] == "VIVOS").to_numpy()),
        ("spk_B_seen_in_training", s, spoof | ev["spk"].isin(held_spk).to_numpy()),
        ("spk_B_unseen_in_training", s_nob, spoof | ev["spk"].isin(held_spk).to_numpy()),
    ]
    rows = []
    for name, sc, keep in sets:
        yk = yev[keep]
        if yk.sum() < 10 or (yk == 0).sum() < 10:
            rows.append((name, np.nan, np.nan, np.nan, int(yk.sum()), int((yk == 0).sum()), int(base.sum())))
            continue
        e, lo, hi = eer_ci(yk, np.asarray(sc)[keep], n_boot)
        rows.append((name, e, lo, hi, int(yev[keep].sum()), int((yev[keep] == 0).sum()), int(no_b.sum()) if "unseen_in" in name else int(base.sum())))
    return pd.DataFrame(rows, columns=["test_set", "EER_%", "CI_low", "CI_high", "n_bona", "n_spoof", "n_train"]), s
