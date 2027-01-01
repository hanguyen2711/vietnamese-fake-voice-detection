"""Transfer learning and continual learning on frozen detector embeddings (notebook 08).

Every method here sees only the pooled embedding that feeds a detector's final layer, so the detector
itself (AASIST, AntiDeepfake MMS-300M, AntiDeepfake XLS-R-1B) stays frozen.

Labels: 1 = bona fide, 0 = spoof. Scores: higher = more bona fide.

Task stream (generators arrive over time):
    T1 = free generators (VITS, Edge-TTS, F5-TTS), T2 = ChatGPT-TTS, T3 = ElevenLabs, T4 = HeyGen, T5 = MiniMax.
Each task brings its own spoofs plus a disjoint share of the genuine training speech.

Methods
    original        the detector's own final layer (no training)
    tl_once         transfer learning once: linear layer retrained on T1, then reused unchanged
    tl_seq          transfer learning repeated: the same linear layer fine-tuned on each new task only
    mlp_seq         as tl_seq but with a 3-layer head (same capacity as one expert of the proposed model)
    replay          linear layer fine-tuned on each new task plus a small memory of earlier samples
    ewc             linear layer fine-tuned on each new task with an elastic weight consolidation penalty
    eeh (proposed)  expandable expert heads: each task ADDS a new 3-layer expert, earlier experts are frozen;
                    each expert's score is standardised on its own genuine training speech and the final
                    bona fide score is the minimum over experts (an utterance is fake if any expert says so)
    joint           linear layer retrained on all data seen so far (upper bound; needs to keep all old data)
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve

OFFLINE = ["VITS", "Edge-TTS", "F5-TTS"]
ONLINE = ["ChatGPT-TTS", "ElevenLabs", "HeyGen", "MiniMax"]
GENS = OFFLINE + ONLINE
TASKS = [OFFLINE, ["ChatGPT-TTS"], ["ElevenLabs"], ["HeyGen"], ["MiniMax"]]
TASK_NAMES = ["T1 free", "T2 ChatGPT-TTS", "T3 ElevenLabs", "T4 HeyGen", "T5 MiniMax"]
METHODS = ["original", "tl_once", "tl_seq", "mlp_seq", "replay", "ewc", "eeh", "joint"]


# ------------------------------------------------------------------ metrics
def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2


def labels_of(meta):
    return (meta["label"] == "bonafide").astype(int).to_numpy()


def eer_by_generator(meta, s):
    """Pooled EER and EER of every generator (all genuine vs that generator's spoofs)."""
    y = labels_of(meta)
    out = {"All": eer(y, s)}
    for g in GENS:
        m = (y == 1) | (meta["generator"] == g).to_numpy()
        if (m & (y == 0)).any():
            out[g] = eer(y[m], s[m])
    return out


# ------------------------------------------------------------------ task stream
def make_tasks(tr, seed):
    """Index arrays of the training rows of each task. Genuine speech is split into disjoint, equal shares."""
    rng = np.random.default_rng(seed)
    y = labels_of(tr)
    bona = rng.permutation(np.where(y == 1)[0])
    shares = np.array_split(bona, len(TASKS))
    out = []
    for k, gens in enumerate(TASKS):
        spoof = np.where((y == 0) & tr["generator"].isin(gens).to_numpy())[0]
        out.append(np.sort(np.concatenate([shares[k], spoof])))
    return out


# ------------------------------------------------------------------ heads
def linear_head(d):
    return nn.Linear(d, 1)


def expert_head(d, h1=256, h2=64, p=0.2):
    """The block the proposed model adds for every new task: three layers."""
    return nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(h2, 1))


def train(model, X, y, epochs, lr, wd=1e-4, batch=128, seed=0, penalty=None):
    """Class-balanced logistic loss; `penalty(model)` is added to every step (used by EWC)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    n_pos, n_neg = float(y.sum()), float(len(y) - y.sum())
    w = torch.where(y == 1, len(y) / (2 * max(n_pos, 1)), len(y) / (2 * max(n_neg, 1)))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), batch):
            b = perm[i:i + batch]
            logit = model(X[b]).squeeze(-1)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y[b], reduction="none") * w[b]).mean()
            if penalty is not None:
                loss = loss + penalty(model)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).squeeze(-1).numpy()


def fisher_diag(model, X, y):
    """Diagonal Fisher information of the logistic loss (empirical, one pass)."""
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    F = [torch.zeros_like(p) for p in model.parameters()]
    model.eval()
    for i in range(0, len(y), 64):
        model.zero_grad()
        logit = model(X[i:i + 64]).squeeze(-1)
        nn.functional.binary_cross_entropy_with_logits(logit, y[i:i + 64], reduction="sum").backward()
        for f, p in zip(F, model.parameters()):
            f += p.grad.detach() ** 2
    return [f / len(y) for f in F]


# ------------------------------------------------------------------ the stream
class Standardizer:
    """Fitted once on the first task, then kept: a real system cannot refit it on data it has not seen."""

    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6

    def __call__(self, X):
        return (X - self.mu) / self.sd


def run_stream(tr, Xtr, ev, Xev, orig_ev, seed=0, lin_epochs=60, lin_lr=1e-2, mlp_epochs=40, mlp_lr=1e-3,
               mem_per_gen=50, mem_bona_per_task=100, ewc_lambda=100.0, methods=METHODS):
    """Run every method through the task stream. Returns a long DataFrame:
    method, step (1..5), generator ('All' or a generator name), EER_%."""
    torch.manual_seed(seed)
    tasks = make_tasks(tr, seed)
    ytr = labels_of(tr)
    std = Standardizer(Xtr[tasks[0]])
    Ztr, Zev = std(Xtr).astype(np.float32), std(Xev).astype(np.float32)
    d = Ztr.shape[1]
    rng = np.random.default_rng(seed)
    rows = []

    def log(method, step, s):
        for g, v in eer_by_generator(ev, s).items():
            rows.append((method, step, g, v))

    state = {}
    for step, idx in enumerate(tasks, start=1):
        Xt, yt = Ztr[idx], ytr[idx]
        seen = np.concatenate(tasks[:step])

        if "original" in methods:
            log("original", step, orig_ev)

        if "tl_once" in methods:
            if step == 1:
                state["tl_once"] = train(linear_head(d), Xt, yt, lin_epochs, lin_lr, seed=seed)
            log("tl_once", step, predict(state["tl_once"], Zev))

        if "tl_seq" in methods:
            m = state.get("tl_seq") or linear_head(d)
            state["tl_seq"] = train(m, Xt, yt, lin_epochs, lin_lr, seed=seed + step)
            log("tl_seq", step, predict(state["tl_seq"], Zev))

        if "mlp_seq" in methods:
            m = state.get("mlp_seq") or expert_head(d)
            state["mlp_seq"] = train(m, Xt, yt, mlp_epochs, mlp_lr, seed=seed + step)
            log("mlp_seq", step, predict(state["mlp_seq"], Zev))

        if "replay" in methods:
            m = state.get("replay") or linear_head(d)
            mem = state.get("memory", np.array([], dtype=int))
            Xr = np.concatenate([Xt, Ztr[mem]]) if len(mem) else Xt
            yr = np.concatenate([yt, ytr[mem]]) if len(mem) else yt
            state["replay"] = train(m, Xr, yr, lin_epochs, lin_lr, seed=seed + step)
            log("replay", step, predict(state["replay"], Zev))
            # memory update: a few samples of every generator of this task + some genuine speech
            add = []
            for gname in TASKS[step - 1]:
                pool = idx[(ytr[idx] == 0) & (tr["generator"].to_numpy()[idx] == gname)]
                add.append(rng.choice(pool, min(mem_per_gen, len(pool)), replace=False))
            pool = idx[ytr[idx] == 1]
            add.append(rng.choice(pool, min(mem_bona_per_task, len(pool)), replace=False))
            state["memory"] = np.concatenate([mem] + add).astype(int)

        if "ewc" in methods:
            m = state.get("ewc") or linear_head(d)
            anchors = state.get("ewc_anchors", [])

            def penalty(model, anchors=anchors):
                tot = 0.0
                for F, P in anchors:
                    for f, p0, p in zip(F, P, model.parameters()):
                        tot = tot + (f * (p - p0) ** 2).sum()
                return ewc_lambda / 2 * tot

            state["ewc"] = train(m, Xt, yt, lin_epochs, lin_lr, seed=seed + step,
                                 penalty=penalty if anchors else None)
            anchors.append((fisher_diag(state["ewc"], Xt, yt), [p.detach().clone() for p in state["ewc"].parameters()]))
            state["ewc_anchors"] = anchors
            log("ewc", step, predict(state["ewc"], Zev))

        if "eeh" in methods:
            experts = state.get("experts", [])
            e = train(expert_head(d), Xt, yt, mlp_epochs, mlp_lr, seed=seed + 100 + step)
            for p in e.parameters():          # freeze: later tasks never change it
                p.requires_grad_(False)
            sb = predict(e, Xt[yt == 1])
            experts.append((e, sb.mean(), sb.std() + 1e-6))
            state["experts"] = experts
            log("eeh", step, eeh_score(experts, Zev))

        if "joint" in methods:
            m = train(linear_head(d), Ztr[seen], ytr[seen], lin_epochs, lin_lr, seed=seed + step)
            log("joint", step, predict(m, Zev))

    return pd.DataFrame(rows, columns=["method", "step", "generator", "EER_%"])


def eeh_score(experts, Z):
    """Standardise each expert on its own genuine training speech, then take the minimum."""
    zs = np.stack([(predict(e, Z) - mu) / sd for e, mu, sd in experts])
    return zs.min(axis=0)


def fit_eeh(tr, Xtr, seed=0, mlp_epochs=40, mlp_lr=1e-3):
    """Run the proposed model through all five tasks and keep it (for scoring new data, e.g. ViMD)."""
    torch.manual_seed(seed)
    tasks = make_tasks(tr, seed)
    ytr = labels_of(tr)
    std = Standardizer(Xtr[tasks[0]])
    Z = std(Xtr).astype(np.float32)
    experts = []
    for step, idx in enumerate(tasks, start=1):
        e = train(expert_head(Z.shape[1]), Z[idx], ytr[idx], mlp_epochs, mlp_lr, seed=seed + 100 + step)
        sb = predict(e, Z[idx][ytr[idx] == 1])
        experts.append((e, sb.mean(), sb.std() + 1e-6))
    return std, experts


def eeh_predict(model, X):
    std, experts = model
    return eeh_score(experts, std(X).astype(np.float32))


def pick_ewc_lambda(tr, Xtr, grid=(1.0, 10.0, 100.0), seed=0, val_frac=0.2):
    """Choose the EWC strength on a validation part of the TRAINING data (never on the test set):
    20% of every generator and of the genuine speech is held out, the stream runs on the rest."""
    rng = np.random.default_rng(seed)
    key = np.where(tr["label"] == "bonafide", "bonafide", tr["generator"])
    val = np.zeros(len(tr), bool)
    for k in np.unique(key):
        idx = np.where(key == k)[0]
        val[rng.choice(idx, int(round(val_frac * len(idx))), replace=False)] = True
    trn, vl = tr[~val].reset_index(drop=True), tr[val].reset_index(drop=True)
    res = {}
    for lam in grid:
        long = run_stream(trn, Xtr[~val], vl, Xtr[val], np.zeros(val.sum()), seed=seed, ewc_lambda=lam, methods=["ewc"])
        res[lam] = long[(long["step"] == len(TASKS)) & (long["generator"] == "All")]["EER_%"].iloc[0]
    return min(res, key=res.get), res


# ------------------------------------------------------------------ summaries
def task_eer(long, method, step, k):
    """EER on the generators of task k (pooled when the task has several generators) after `step`."""
    gens = TASKS[k - 1]
    sub = long[(long["method"] == method) & (long["step"] == step) & long["generator"].isin(gens)]
    return sub["EER_%"].mean()


def summarize(long):
    """Final pooled EER, mean EER of each task right after it is learned, final mean task EER,
    average forgetting (final minus just-learned, tasks 1..4) and the EER on not-yet-seen generators."""
    out = []
    T = len(TASKS)
    for method in long["method"].unique():
        final_all = long[(long["method"] == method) & (long["step"] == T) & (long["generator"] == "All")]["EER_%"].iloc[0]
        just = [task_eer(long, method, k, k) for k in range(1, T + 1)]
        final = [task_eer(long, method, T, k) for k in range(1, T + 1)]
        forget = np.mean([final[k] - just[k] for k in range(T - 1)])
        unseen = []
        for step in range(1, T):
            future = [g for gs in TASKS[step:] for g in gs]
            sub = long[(long["method"] == method) & (long["step"] == step) & long["generator"].isin(future)]
            unseen.append(sub["EER_%"].mean())
        out.append((method, final_all, np.mean(final), np.mean(just), forget, np.mean(unseen)))
    return pd.DataFrame(out, columns=["method", "final_pooled_EER", "final_mean_task_EER",
                                      "mean_EER_when_learned", "avg_forgetting", "mean_EER_unseen"])


# ------------------------------------------------------------------ transfer learning (RQ2 protocol)
def transfer_table(tr, Xtr, ev, Xev, orig_ev, fit, bona_score, eer_ci, n_boot=300):
    """original / free only / all seven / leave-one-generator-out, same logistic-regression head as RQ2."""
    ytr, yev = labels_of(tr), labels_of(ev)
    rows = []

    def add(training, s):
        for g, v in eer_by_generator(ev, s).items():
            m = np.ones(len(yev), bool) if g == "All" else (yev == 1) | (ev["generator"] == g).to_numpy()
            e, lo, hi = eer_ci(yev[m], s[m], n_boot)
            rows.append((training, g, e, lo, hi))

    add("original_layer", orig_ev)
    for name, gens in [("free_only", OFFLINE), ("all_seven", GENS)]:
        m = (ytr == 1) | tr["generator"].isin(gens).to_numpy()
        add(name, bona_score(fit(Xtr[m], ytr[m]), Xev))
    for g in GENS:
        m = (ytr == 1) | ((ytr == 0) & (tr["generator"] != g).to_numpy())
        s = bona_score(fit(Xtr[m], ytr[m]), Xev)
        keep = (yev == 1) | (ev["generator"] == g).to_numpy()
        e, lo, hi = eer_ci(yev[keep], s[keep], n_boot)
        rows.append(("leave_one_out", g, e, lo, hi))
    return pd.DataFrame(rows, columns=["training", "generator", "EER_%", "CI_low", "CI_high"])
