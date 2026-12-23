"""RQ2 + codec mitigation: retrain only the final linear layer (logistic regression) on frozen AntiDeepfake embeddings.

feats[split][cond] = (meta DataFrame with label/generator, X float array) ; split in {"train", "eval"}
orig[cond] = original detector scores aligned with feats["eval"][cond] meta.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OFFLINE = ["VITS", "Edge-TTS", "F5-TTS"]
ONLINE = ["ChatGPT-TTS", "ElevenLabs", "HeyGen", "MiniMax"]


def fit(X, y, C=0.1):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    return clf.fit(X, y)


def bona_score(clf, X):
    return clf.decision_function(X)  # positive class = 1 = bona fide


def select(meta, X, gens):
    """Rows that are bona fide or spoof from one of `gens`."""
    m = (meta["label"] == "bonafide") | meta["generator"].isin(gens)
    return meta[m], X[m.to_numpy()]


def labels(meta):
    return (meta["label"] == "bonafide").astype(int).to_numpy()


def run_all(feats, orig, conds, eer_table, eer_threshold, error_rates, n_boot=300):
    """Returns (eer_long, fixed_threshold, logo) DataFrames."""
    gens = sorted(feats["eval"]["clean"][0].query("label == 'spoof'")["generator"].unique())
    rows, fixed = [], []

    def evaluate(name, scorer):
        mc, Xc = feats["eval"]["clean"]
        thr = eer_threshold(labels(mc), scorer("clean", Xc))
        for cond in ["clean"] + conds:
            me, Xe = feats["eval"][cond]
            s = scorer(cond, Xe)
            t = eer_table(me.assign(score=s), n_boot=n_boot)
            t.insert(0, "condition", cond); t.insert(0, "experiment", name)
            rows.append(t)
            fa, miss = error_rates(labels(me), s, thr)
            fixed.append((name, cond, fa, miss))

    # E0: original detector (same 4-s crop)
    evaluate("original", lambda cond, X: orig[cond])

    mt, Xt = feats["train"]["clean"]
    # E1: retrain head on clean Vietnamese, all 7 generators (in-domain reference)
    clf_all = fit(Xt, labels(mt))
    evaluate("retrain_all7", lambda cond, X: bona_score(clf_all, X))

    # E2: retrain head on free/offline generators only -> commercial ones unseen
    mo, Xo = select(mt, Xt, OFFLINE)
    clf_off = fit(Xo, labels(mo))
    evaluate("retrain_offline3", lambda cond, X: bona_score(clf_off, X))

    # E3: leave-one-generator-out (clean)
    logo = []
    me, Xe = feats["eval"]["clean"]
    for g in gens:
        mtr, Xtr = select(mt, Xt, [x for x in gens if x != g])
        clf = fit(Xtr, labels(mtr))
        mte, Xte = select(me, Xe, [g])
        t = eer_table(mte.assign(score=bona_score(clf, Xte)), n_boot=n_boot)
        r = t[t["generator"] == g].iloc[0]
        base = eer_table(mte.assign(score=orig["clean"][((me["label"] == "bonafide") | (me["generator"] == g)).to_numpy()]), n_boot=n_boot)
        b = base[base["generator"] == g].iloc[0]
        logo.append((g, b["EER_%"], r["EER_%"], r["CI_low"], r["CI_high"]))
    logo = pd.DataFrame(logo, columns=["held_out_generator", "original_EER_%", "retrained_EER_%", "CI_low", "CI_high"])

    # E4: codec augmentation, leave-one-codec-out (all 7 generators)
    for held in conds:
        parts = [feats["train"][c] for c in ["clean"] + [c for c in conds if c != held]]
        m_aug = pd.concat([p[0] for p in parts], ignore_index=True)
        X_aug = np.concatenate([p[1] for p in parts])
        clf = fit(X_aug, labels(m_aug))
        name = f"retrain_codecaug_minus_{held}"
        mc, Xc = feats["eval"]["clean"]
        thr = eer_threshold(labels(mc), bona_score(clf, Xc))
        for cond in ["clean", held]:
            me2, Xe2 = feats["eval"][cond]
            s = bona_score(clf, Xe2)
            t = eer_table(me2.assign(score=s), n_boot=n_boot)
            t.insert(0, "condition", cond); t.insert(0, "experiment", name)
            rows.append(t)
            fa, miss = error_rates(labels(me2), s, thr)
            fixed.append((name, cond, fa, miss))

    res = pd.concat(rows, ignore_index=True)
    fx = pd.DataFrame(fixed, columns=["experiment", "condition", "false_alarm_%", "miss_%"])
    return res, fx, logo
