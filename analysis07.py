import numpy as np
import pandas as pd

# Needs from earlier cells: eer, eer_ci, thr_eer, strat_folds, paired_delta, lab, fit, bona_score, OFFLINE, ONLINE


def corpus_out(tr, ev, Xtr, Xev, gens, n_boot=500, seed=0):
    """Leave-one-genuine-corpus-out. For each held-out corpus H, train the final layer with genuine speech
    from the other corpus only (+ spoofs of `gens`) and test on H's genuine speech vs all spoofs.
    Control: same number of genuine training utterances drawn from BOTH corpora."""
    rng = np.random.default_rng(seed)
    ytr, yev = lab(tr), lab(ev)
    spoof_tr = tr["generator"].isin(gens).to_numpy() & (ytr == 0)
    spoof_ev = yev == 0
    rows, scores = [], {}
    for held, other in [("CommonVoice", "VIVOS"), ("VIVOS", "CommonVoice")]:
        b_other = np.flatnonzero((tr["src"] == other).to_numpy())
        b_both = np.flatnonzero(ytr == 1)
        b_both = rng.choice(b_both, len(b_other), replace=False)
        for setting, bona_idx in [(f"train genuine: {other} only", b_other), ("train genuine: both (size-matched)", b_both)]:
            idx = np.concatenate([bona_idx, np.flatnonzero(spoof_tr)])
            s = bona_score(fit(Xtr[idx], ytr[idx]), Xev)
            scores[held, setting] = s
            for test_src in [held, other]:
                keep = spoof_ev | (ev["src"] == test_src).to_numpy()
                e, lo, hi = eer_ci(yev[keep], s[keep], n_boot)
                rows.append((held, setting, f"test genuine: {test_src}", e, lo, hi, int(yev[keep].sum()), len(bona_idx)))
    out = pd.DataFrame(rows, columns=["held_out_corpus", "training", "test", "EER_%", "CI_low", "CI_high", "n_bona_test", "n_bona_train"])
    return out, scores


def rej_crossfit(y, s_clean, s_cond, fold):
    """Per-utterance rejection (score below threshold); threshold = clean EER point of the other fold."""
    rej = np.zeros(len(y), bool)
    for f in np.unique(fold):
        t = thr_eer(y[fold != f], s_clean[fold != f])
        rej[fold == f] = s_cond[fold == f] < t
    return rej


def mcnemar_p(r0, r1):
    from scipy.stats import binomtest
    n01, n10 = int(np.sum(r0 & ~r1)), int(np.sum(~r0 & r1))
    return (binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0), n01, n10


def independent_sets(meta_train, n_sets=5, n_bona=2100, n_per_gen=290, seed=1):
    """Disjoint adaptation sets drawn from the SEA-Spoof training split. Returns a DataFrame with a 'set' column."""
    rng = np.random.default_rng(seed)
    parts = []
    groups = [("bonafide", n_bona)] + [(g, n_per_gen) for g in sorted(meta_train.loc[meta_train["label"] == "spoof", "generator"].unique())]
    for g, n in groups:
        pool = meta_train[meta_train["generator"] == g]
        need = n * n_sets
        assert len(pool) >= need, f"{g}: only {len(pool)} < {need}"
        pick = pool.iloc[rng.permutation(len(pool))[:need]].copy()
        pick["set"] = np.repeat(np.arange(n_sets), n)
        parts.append(pick)
    return pd.concat(parts, ignore_index=True)


def rms_normalize(x, target_db=-23.0):
    r = np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-10
    y = x * (10 ** (target_db / 20) / r)
    peak = np.max(np.abs(y))
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)
