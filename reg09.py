"""Notebook 09: extending the adaptation data with regional genuine speech (ViMD), province-disjoint.

Question (teacher: "extend data thêm vùng miền"): if genuine speech from Vietnamese provinces is added to the
data used to retrain the final layer, do false alarms on genuine speech from *other, unseen provinces* fall,
for every region, without hurting spoof detection on SEA-Spoof? And does a region need its own data?

Design
  * ViMD test split (2,026 genuine recordings, 63 provinces). Speakers are nested in provinces, so a
    province-disjoint split is also speaker-disjoint.
  * K = 5 folds of provinces, built separately inside each region (so every fold has Northern, Central and
    Southern provinces) and balanced by number of recordings. Every recording is scored exactly once by a
    model that saw no recording of its province. Three fold seeds.
  * Heads (all on the frozen embeddings of the three detectors, labels 1 = bona fide):
      original      the detector's own final layer
      base          RQ2 transfer learning on all seven generators, SEA-Spoof only
      all           base + ViMD genuine speech of the training provinces (all regions)
      same          base + ViMD of the training provinces of the TARGET region only   } size-matched pair,
      other         base + the same number of ViMD recordings from the two other regions } scored on the target region
      eeh_base      proposed expandable expert head (five tasks), SEA-Spoof only
      eeh_all       the same with the ViMD training genuine speech split over the five tasks
      all_block     as `all`, but the eight coastal Central provinces whose recordings share a distinct format
                    (found in notebook 08b) form ONE group, so none of them is in training when they are tested
      lc_<n>        learning curve: base + n ViMD recordings per region (fold seed 0)
  * Every model gets its own thresholds, set on the SEA-Spoof evaluation subset exactly as in RQ5
    (EER point and 1% false alarms), and its SEA-Spoof EER is recorded to check spoof detection.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

import cl08

REGIONS = ["North", "Central", "South"]
C8 = [38, 73, 74, 43, 76, 77, 78, 86]      # coastal Central provinces with a distinct recording format (nb 08b)
LC_SIZES = [10, 25, 50, 100, 200, 400]


# ------------------------------------------------------------------ helpers
def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * (fpr[i] + 1 - tpr[i]) / 2


def thresholds(y, s, fa=0.01):
    fpr, tpr, t = roc_curve(y, s, pos_label=1)
    return t[np.nanargmin(np.abs((1 - tpr) - fpr))], np.quantile(s[y == 1], fa)


def make_folds(vimd, k=5, seed=0, block_c8=False):
    """Fold id (0..k-1) of every ViMD recording. Groups = provinces (optionally the eight coastal provinces
    as one block); groups are assigned inside each region to the currently smallest fold (largest group first,
    ties broken at random), so folds are balanced in size and contain all three regions."""
    rng = np.random.default_rng(seed)
    prov = vimd["province"].astype(int).to_numpy()
    group = prov.astype(str).astype(object)
    if block_c8:
        group[np.isin(prov, C8)] = "C8"
    fold = np.full(len(vimd), -1)
    for r in REGIONS:
        m = (vimd["region"] == r).to_numpy()
        g, n = np.unique(group[m], return_counts=True)
        order = rng.permutation(len(g))
        order = order[np.argsort(-n[order], kind="stable")]
        load = np.zeros(k)
        for j in order:
            f = int(rng.choice(np.flatnonzero(load == load.min())))
            fold[m & (group == g[j])] = f
            load[f] += n[j]
    assert (fold >= 0).all()
    return fold


# ------------------------------------------------------------------ proposed model with extra genuine speech
def fit_eeh_extra(tr, Xtr, Xextra, seed=0, mlp_epochs=40, mlp_lr=1e-3):
    """cl08.fit_eeh, with the extra genuine embeddings split into five disjoint shares, one per task."""
    torch.manual_seed(seed)
    tasks = cl08.make_tasks(tr, seed)
    ytr = cl08.labels_of(tr)
    rng = np.random.default_rng(seed)
    shares = np.array_split(rng.permutation(len(Xextra)), len(tasks)) if len(Xextra) else [np.array([], int)] * len(tasks)
    Xt = [np.concatenate([Xtr[idx], Xextra[sh]]) for idx, sh in zip(tasks, shares)]
    yt = [np.concatenate([ytr[idx], np.ones(len(sh), int)]) for idx, sh in zip(tasks, shares)]
    std = cl08.Standardizer(Xt[0])
    experts = []
    for step, (X, y) in enumerate(zip(Xt, yt), start=1):
        Z = std(X).astype(np.float32)
        e = cl08.train(cl08.expert_head(Z.shape[1]), Z, y, mlp_epochs, mlp_lr, seed=seed + 100 + step)
        sb = cl08.predict(e, Z[y == 1])
        experts.append((e, sb.mean(), sb.std() + 1e-6))
    return std, experts


# ------------------------------------------------------------------ one detector
def run_detector(det, tr, Xtr, ev, Xev, S0ev, vimd, Xv, S0v, fit, bona_score, seeds=(0, 1, 2), k=5,
                 lc=True, log=print):
    """All heads for one detector. Returns (per-recording scores, per-model SEA-Spoof metrics)."""
    ytr, yev = cl08.labels_of(tr), cl08.labels_of(ev)
    src = ev["src"].to_numpy()
    region = vimd["region"].to_numpy()
    U, M = [], []

    def record(seed, scheme, head, fold, s_ev, s_v, rows, n_extra):
        te, tf = thresholds(yev, s_ev)
        U.append(pd.DataFrame({"detector": det, "seed": seed, "scheme": scheme, "head": head, "fold": fold,
                               "path": vimd["path"].to_numpy()[rows], "score": np.round(s_v[rows], 5),
                               "thr_eer": te, "thr_fa1": tf}))
        keep_cv, keep_vv = src != "VIVOS", src != "CommonVoice"
        spoof = yev == 0
        yv = np.concatenate([np.ones(len(rows)), np.zeros(spoof.sum())])
        M.append(dict(detector=det, seed=seed, scheme=scheme, head=head, fold=fold, n_vimd_train=n_extra,
                      sea_eer=eer(yev, s_ev), sea_eer_cv=eer(yev[keep_cv], s_ev[keep_cv]),
                      sea_eer_vivos=eer(yev[keep_vv], s_ev[keep_vv]),
                      cross_eer_vimd=eer(yv, np.concatenate([s_v[rows], s_ev[spoof]])) if len(rows) else np.nan))

    def fit_plus(extra_idx):
        X = np.concatenate([Xtr, Xv[extra_idx]])
        y = np.concatenate([ytr, np.ones(len(extra_idx), int)])
        c = fit(X, y)
        return bona_score(c, Xev), bona_score(c, Xv)

    allrows = np.arange(len(vimd))
    # fold-independent heads (scored on every recording once; fold = -1)
    record(-1, "none", "original", -1, S0ev, S0v, allrows, 0)
    c = fit(Xtr, ytr)
    s_ev_base, s_v_base = bona_score(c, Xev), bona_score(c, Xv)
    record(-1, "none", "base", -1, s_ev_base, s_v_base, allrows, 0)

    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        eb = cl08.fit_eeh(tr, Xtr, seed=seed)
        record(seed, "none", "eeh_base", -1, cl08.eeh_predict(eb, Xev), cl08.eeh_predict(eb, Xv), allrows, 0)
        for scheme, block in [("province", False), ("block", True)]:
            fold = make_folds(vimd, k, seed, block_c8=block)
            for f in range(k):
                test, train_ = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
                s_ev, s_v = fit_plus(train_)
                record(seed, scheme, "all" if scheme == "province" else "all_block", f, s_ev, s_v, test, len(train_))
                if scheme == "block":
                    continue
                em = fit_eeh_extra(tr, Xtr, Xv[train_], seed=seed)
                record(seed, scheme, "eeh_all", f, cl08.eeh_predict(em, Xev), cl08.eeh_predict(em, Xv), test, len(train_))
                for r in REGIONS:
                    tr_r = train_[region[train_] == r]
                    te_r = test[region[test] == r]
                    oth = train_[region[train_] != r]
                    n = len(tr_r)
                    # other regions, size-matched, as evenly as possible from the two other regions
                    parts = [oth[region[oth] == q] for q in REGIONS if q != r]
                    n1 = min(len(parts[0]), max(n - len(parts[1]), n // 2))
                    o_idx = np.concatenate([rng.choice(parts[0], n1, replace=False),
                                            rng.choice(parts[1], n - n1, replace=False)])
                    s_ev, s_v = fit_plus(tr_r)
                    record(seed, scheme, f"same", f, s_ev, s_v, te_r, n)
                    s_ev, s_v = fit_plus(o_idx)
                    record(seed, scheme, f"other", f, s_ev, s_v, te_r, n)
            log(f"{det}: seed {seed} scheme {scheme} done")
    if lc:
        fold = make_folds(vimd, k, 0)
        rng = np.random.default_rng(7)
        for f in range(k):
            test, train_ = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
            for n in LC_SIZES:
                idx = np.concatenate([rng.choice(train_[region[train_] == r], min(n, (region[train_] == r).sum()),
                                                 replace=False) for r in REGIONS])
                s_ev, s_v = fit_plus(idx)
                record(0, "province", f"lc_{n}", f, s_ev, s_v, test, len(idx))
        log(f"{det}: learning curve done")
    return pd.concat(U, ignore_index=True), pd.DataFrame(M)


# ------------------------------------------------------------------ summaries
def attach(U, vimd):
    v = vimd[["path", "region", "province"]].copy()
    v["group"] = np.where(v["province"].astype(int).isin(C8), "Central-8", v["region"])
    U = U.merge(v, on="path", how="left")
    U["fa_eer"] = U["score"] < U["thr_eer"]
    U["fa_1"] = U["score"] < U["thr_fa1"]
    return U


def fa_summary(U, col="fa_1"):
    """FA (%) per detector/scheme/head/region, mean and range over seeds (fold-independent heads have seed -1),
    plus the eight coastal provinces and the other Central provinces separately."""
    a = U.groupby(["detector", "head", "scheme", "seed", "region"])[col].mean().mul(100).rename("FA").reset_index()
    b = U[U["region"] == "Central"].groupby(["detector", "head", "scheme", "seed", "group"])[col].mean().mul(100) \
        .rename("FA").reset_index().rename(columns={"group": "region"})
    b["region"] = b["region"].replace({"Central": "Central-other"})
    t = pd.concat([a, b])
    return t.groupby(["detector", "head", "scheme", "region"])["FA"].agg(["mean", "min", "max", "count"]).reset_index()


def tests(U, col="fa_1"):
    """Per detector, head and seed: chi-square test across the three regions; McNemar exact test of `all` (and
    eeh_all) against its no-ViMD counterpart on the same recordings."""
    from scipy.stats import chi2_contingency, binomtest
    out = []
    for (det, head, seed), g in U.groupby(["detector", "head", "seed"]):
        if head in ("same", "other") or head.startswith("lc_"):
            continue
        tab = np.array([[g.loc[g.region == r, col].sum(), (~g.loc[g.region == r, col]).sum()] for r in REGIONS])
        p = chi2_contingency(tab)[1] if tab[:, 0].sum() and tab[:, 1].sum() else np.nan
        out.append(dict(detector=det, head=head, seed=seed, test="chi2_regions", p=p))
    for det in U.detector.unique():
        for head, ref in [("all", "base"), ("eeh_all", "eeh_base"), ("all_block", "base")]:
            for seed in sorted(U.loc[(U.detector == det) & (U["head"] == head), "seed"].unique()):
                a = U[(U.detector == det) & (U["head"] == head) & (U.seed == seed)].set_index("path")[col]
                rs = seed if ref == "eeh_base" else -1
                b = U[(U.detector == det) & (U["head"] == ref) & (U.seed == rs)].set_index("path")[col].reindex(a.index)
                n01, n10 = int((b & ~a).sum()), int((~b & a).sum())
                p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                out.append(dict(detector=det, head=f"{head} vs {ref}", seed=seed, test="mcnemar",
                                p=p, fixed=n01, broken=n10))
    return pd.DataFrame(out)


def same_vs_other(U, col="fa_1"):
    """Size-matched comparison on each target region: FA with the region's own data vs the other regions'."""
    g = U[U["head"].isin(["same", "other"])]
    t = g.groupby(["detector", "region", "head", "seed"])[col].mean().mul(100).rename("FA").reset_index()
    return t.pivot_table(index=["detector", "region", "seed"], columns="head", values="FA").reset_index()
