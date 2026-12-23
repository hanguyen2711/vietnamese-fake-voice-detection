"""Reproduce the per-genuine-source codec analysis (paper Tables 5-7) from the released scores alone.

Usage (from the repository root):
    python src/codec_by_genuine_source.py
Writes results/codec_by_genuine_source/{fa_by_source,delta_by_source}.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
exec(open(os.path.join(HERE, "analysis05.py")).read())  # eer, thr_eer, thr_fa, strat_folds, paired_delta

DETS = ["aasist", "adf_mms300m", "adf_xlsr1b"]
CONDS = ["g711", "amrnb", "opus", "mp3"]


def main():
    sub = pd.read_csv(os.path.join(ROOT, "lists", "eval_subset_3600.csv"))
    y = (sub["label"] == "bonafide").astype(int).to_numpy()
    S = {}
    for d in DETS:
        for c in ["clean"] + CONDS:
            f = (os.path.join(ROOT, "scores", "zero_shot_full_eval", f"scores_{d}.csv") if c == "clean"
                 else os.path.join(ROOT, "scores", "codec_subset", f"scores_{d}_{c}.csv"))
            m = sub.merge(pd.read_csv(f), on="path", how="left")
            assert m["score"].notna().all(), f"missing scores for {d}/{c}"
            S[d, c] = m["score"].to_numpy()
    fold = strat_folds(sub, 2, 0)

    rows = []
    for d in DETS:
        for op in ["EER", "FA1"]:
            for c in ["clean"] + CONDS:
                rej = np.zeros(len(y), bool)
                for f in (0, 1):
                    cal = fold != f
                    t = thr_eer(y[cal], S[d, "clean"][cal]) if op == "EER" else thr_fa(y[cal], S[d, "clean"][cal], 0.01)
                    rej[fold == f] = S[d, c][fold == f] < t
                r = {"detector": d, "op": op, "cond": c, "FA_all": 100 * rej[y == 1].mean(), "miss": 100 * (~rej[y == 0]).mean()}
                for s in ["CommonVoice", "VIVOS"]:
                    r["FA_" + s] = 100 * rej[(sub["genuine_source"] == s).to_numpy()].mean()
                rows.append(r)
    out = os.path.join(ROOT, "results", "codec_by_genuine_source")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "fa_by_source.csv"), index=False)

    rows = []
    for d in DETS:
        for s in ["all", "CommonVoice", "VIVOS"]:
            keep = np.ones(len(y), bool) if s == "all" else ((sub["genuine_source"] == s) | (sub["label"] == "spoof")).to_numpy()
            ss = sub[keep].reset_index(drop=True)
            for c in CONDS:
                dE, lo, hi, _ = paired_delta(ss, S[d, "clean"][keep], S[d, c][keep], n_boot=1000)
                rows.append((d, s, c, eer(y[keep], S[d, "clean"][keep]), eer(y[keep], S[d, c][keep]), dE, lo, hi))
    pd.DataFrame(rows, columns=["detector", "genuine", "cond", "EER_clean", "EER_codec", "delta", "lo", "hi"]).to_csv(
        os.path.join(out, "delta_by_source.csv"), index=False)
    print("written to", out)


if __name__ == "__main__":
    sys.exit(main())
