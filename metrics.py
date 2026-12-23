import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def eer(labels, scores):
    """labels: 1 = bona fide, 0 = spoof; scores: higher = more bona fide. Returns EER in %."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2


def eer_ci(labels, scores, n_boot=1000, seed=0):
    """EER with a 95% bootstrap interval (resampling bona fide and spoof separately)."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(eer(labels[idx], scores[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return eer(labels, scores), lo, hi


def eer_table(df, score_col="score", n_boot=1000):
    """df needs columns: label ('bonafide'/'spoof'), generator, score.
    Returns pooled EER plus one row per generator (all bona fide vs that generator's spoofs)."""
    y = (df["label"] == "bonafide").astype(int).to_numpy()
    rows = [("All", *eer_ci(y, df[score_col], n_boot), int((y == 0).sum()))]
    bona = df[df["label"] == "bonafide"]
    for g in sorted(df.loc[df["label"] == "spoof", "generator"].unique()):
        sub = pd.concat([bona, df[(df["label"] == "spoof") & (df["generator"] == g)]])
        ys = (sub["label"] == "bonafide").astype(int).to_numpy()
        rows.append((g, *eer_ci(ys, sub[score_col], n_boot), int((ys == 0).sum())))
    return pd.DataFrame(rows, columns=["generator", "EER_%", "CI_low", "CI_high", "n_spoof"])


def eer_threshold(labels, scores):
    """Score threshold at the EER point (scores >= threshold are accepted as bona fide)."""
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return thr[i]


def error_rates(labels, scores, threshold):
    """At a fixed threshold: false alarm = bona fide rejected (%), miss = spoof accepted (%)."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    false_alarm = 100 * np.mean(scores[labels == 1] < threshold)
    miss = 100 * np.mean(scores[labels == 0] >= threshold)
    return false_alarm, miss
