"""Ablation of the proposed expandable expert head (EEH), notebook 10. CPU only, on the frozen embeddings.

Each design choice of EEH is changed while everything else stays as in notebook 08:
  depth        1, 2, 3 (proposed) or 4 layers per expert
  combination  minimum (proposed), mean or maximum over experts
  z-score      with (proposed) or without standardising each expert on its own genuine training speech
  task order   the order of the paper, its reverse and five random orders; replay, EWC and repeated
               fine-tuning go through the same orders for comparison

The 3-layer experts of the paper's order are the ones of notebook 08 (same code, same seeds), so the
"proposed" row can be checked against B_cl_long.csv. Nothing is selected here: the design was fixed
before, and the test subset is used only to see what each choice contributes.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import cl08

PAPER_ORDER = [list(t) for t in cl08.TASKS]
DEPTH = {1: [], 2: [256], 3: [256, 64], 4: [256, 128, 64]}
AGG = {"min": lambda a: a.min(0), "mean": lambda a: a.mean(0), "max": lambda a: a.max(0)}


def expert(d, hidden, p=0.2):
    layers, prev = [], d
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p)]
        prev = h
    return nn.Sequential(*layers, nn.Linear(prev, 1))


def n_params(d, hidden):
    return sum(p.numel() for p in expert(d, hidden).parameters())


def raw_scores(experts, *Zs):
    """Raw score of every expert on every matrix (experts x rows), and each expert's mu and sd."""
    return [np.stack([cl08.predict(e, Z) for e, _, _ in experts]) for Z in Zs], \
        np.array([m for _, m, _ in experts]), np.array([s for _, _, s in experts])


def standardised(tr, X, *others, seed=0):
    tasks = cl08.make_tasks(tr, seed)
    std = cl08.Standardizer(X[tasks[0]])
    return tasks, [std(A).astype(np.float32) for A in (X,) + others]


def run_paper_order(tr, Xtr, ev, Xev, S0, Xv, seed, lam):
    """All methods of notebook 08, keeping the experts of EEH. Returns (long table, experts' raw scores)."""
    kept, original = {}, cl08.eeh_score

    def keep(experts, Z):
        kept["experts"] = list(experts)
        return original(experts, Z)

    cl08.eeh_score = keep
    try:
        long = cl08.run_stream(tr, Xtr, ev, Xev, S0, seed=seed, ewc_lambda=lam)
    finally:
        cl08.eeh_score = original
    _, (_, Zev, Zv) = standardised(tr, Xtr, Xev, Xv, seed=seed)
    return long, raw_scores(kept["experts"], Zev, Zv)


def train_depth(tr, Xtr, Xev, Xv, hidden, seed):
    """EEH with another expert depth, trained exactly like the proposed one."""
    tasks, (Ztr, Zev, Zv) = standardised(tr, Xtr, Xev, Xv, seed=seed)
    y = cl08.labels_of(tr)
    lr, epochs = (1e-2, 60) if not hidden else (1e-3, 40)       # linear: settings of the linear heads
    experts = []
    for step, idx in enumerate(tasks, start=1):
        torch.manual_seed(10_000 + 100 * seed + step)
        e = cl08.train(expert(Ztr.shape[1], hidden), Ztr[idx], y[idx], epochs, lr, seed=seed + 100 + step)
        sb = cl08.predict(e, Ztr[idx][y[idx] == 1])
        experts.append((e, sb.mean(), sb.std() + 1e-6))
    return raw_scores(experts, Zev, Zv)


def evaluate(ev, raw, agg="min", z=True):
    """EER after every task and false alarms on ViMD genuine speech (threshold: 1% false alarms on SEA-Spoof)."""
    (R_ev, R_v), mu, sd = raw
    if z:
        R_ev, R_v = (R_ev - mu[:, None]) / sd[:, None], (R_v - mu[:, None]) / sd[:, None]
    rows = []
    for k in range(1, len(mu) + 1):
        for g, v in cl08.eer_by_generator(ev, AGG[agg](R_ev[:k])).items():
            rows.append(("x", k, g, v))
    s = cl08.summarize(pd.DataFrame(rows, columns=["method", "step", "generator", "EER_%"])).iloc[0]
    s_ev, s_v = AGG[agg](R_ev), AGG[agg](R_v)
    thr = np.quantile(s_ev[cl08.labels_of(ev) == 1], 0.01)
    return dict(final_EER=s["final_pooled_EER"], final_task_EER=s["final_mean_task_EER"],
                forgetting=s["avg_forgetting"], unseen_EER=s["mean_EER_unseen"]), s_v < thr


VARIANTS = [("proposed", 3, "min", True), ("1 layer", 1, "min", True), ("2 layers", 2, "min", True),
            ("4 layers", 4, "min", True), ("mean", 3, "mean", True), ("max", 3, "max", True),
            ("min, no z-score", 3, "min", False), ("mean, no z-score", 3, "mean", False)]


def design(det, tr, Xtr, ev, Xev, S0, vimd, Xv, lam, seeds=(0, 1, 2, 3, 4), c8=(38, 73, 74, 43, 76, 77, 78, 86), log=print):
    """Depth, combination and z-score. Returns (one row per variant and seed, long tables, raw scores)."""
    far = ~vimd["province"].astype(int).isin(c8).to_numpy()
    rows, longs, keep = [], [], {}
    for seed in seeds:
        long, raw3 = run_paper_order(tr, Xtr, ev, Xev, S0, Xv, seed, lam)
        long.insert(0, "seed", seed); long.insert(0, "detector", det); longs.append(long)
        raw = {3: raw3, **{d: train_depth(tr, Xtr, Xev, Xv, DEPTH[d], seed) for d in (1, 2, 4)}}
        for name, d, agg, z in VARIANTS:
            m, fa = evaluate(ev, raw[d], agg, z)
            rows.append(dict(detector=det, seed=seed, variant=name, depth=d, agg=agg, z=z,
                             params_per_expert=n_params(Xtr.shape[1], DEPTH[d]), **m,
                             vimd_FA=100 * fa.mean(), vimd_FA_without_8=100 * fa[far].mean()))
        for d, ((a, b), mu, sd) in raw.items():
            keep.update({f"{det}_s{seed}_d{d}_ev": a.astype(np.float32), f"{det}_s{seed}_d{d}_vimd": b.astype(np.float32),
                         f"{det}_s{seed}_d{d}_mu": mu, f"{det}_s{seed}_d{d}_sd": sd})
        log(f"  {det} seed {seed}: EER cuối của mô hình đề xuất = {rows[-len(VARIANTS)]['final_EER']:.2f}%")
    return pd.DataFrame(rows), pd.concat(longs, ignore_index=True), keep


def orders(n_random=5, seed=0):
    rng = np.random.default_rng(seed)
    out = {"paper": PAPER_ORDER, "reverse": PAPER_ORDER[::-1]}
    while len(out) < n_random + 2:
        o = [PAPER_ORDER[i] for i in rng.permutation(len(PAPER_ORDER))]
        if o not in out.values():
            out[f"random {len(out) - 1}"] = o
    return out


def order_ablation(det, tr, Xtr, ev, Xev, S0, lam, seed=0, log=print):
    """The same methods with the tasks arriving in other orders (one seed, so only the order changes)."""
    rows = []
    for name, o in orders().items():
        cl08.TASKS = o
        try:
            s = cl08.summarize(cl08.run_stream(tr, Xtr, ev, Xev, S0, seed=seed, ewc_lambda=lam,
                                               methods=["tl_seq", "replay", "ewc", "eeh"]))
        finally:
            cl08.TASKS = PAPER_ORDER
        s.insert(0, "sequence", " > ".join("free" if len(t) > 1 else t[0] for t in o))
        s.insert(0, "order", name); s.insert(0, "detector", det); rows.append(s)
        log(f"  {det}, thứ tự {name}: xong")
    return pd.concat(rows, ignore_index=True)


def check_against_nb08(longs, old):
    """Largest EER difference (points) between this run and the table of notebook 08 (seeds 0-2)."""
    k = ["detector", "seed", "method", "step", "generator"]
    m = longs.merge(old, on=k, suffixes=("", "_old"))
    return m.assign(d=(m["EER_%"] - m["EER_%_old"]).abs()).groupby(["detector", "method"])["d"].max().unstack()
