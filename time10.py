"""Speed, size and accuracy of the AntiDeepfake detectors in 32-bit and 8-bit (notebook 10).

  python -I time10.py --repo /content/AntiDeepfake --hf_repo nii-yamagishilab/xls-r-1b-anti-deepfake --arch xlsr_1b \
      --mode fp32 --out timing_xlsr1b_fp32.json
  ... --mode int8 --out timing_xlsr1b_int8.json [--list clips.csv --root /content/orig --feat feat_int8_xlsr1b.npz]

Why int8 failed in notebook 08, and the fix used here
  1. quantize_dynamic copies the model first, but fairseq's positional convolution uses weight_norm, whose
     weight is a non-leaf tensor that cannot be deep-copied  -> quantise in place.
  2. fairseq's attention normally passes `q_proj.weight` etc. straight to a PyTorch function. In a quantised
     linear layer `weight` is a method, not a tensor -> switch every attention block to fairseq's own
     step-by-step path, which calls the projection layers. It computes the same result (checked below).
Each mode runs in its own process and the 32-bit weights are freed before timing, so XLS-R-1B fits in memory.
"""
import argparse
import gc
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F


def bench(model, device, runs, warm, n=64000):
    x = torch.randn(1, n, generator=torch.Generator().manual_seed(0))
    x = F.layer_norm(x, x.shape[1:]).to(device)
    ts = []
    with torch.no_grad():
        for i in range(warm + runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            model.analysis(x)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= warm:
                ts.append(1000 * (time.perf_counter() - t))
    return dict(ms=float(np.median(ts)), ms_min=float(min(ts)), ms_max=float(max(ts)), runs=runs)


def cpu_name():
    try:
        return next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        return "unknown"


def size_mb(model):
    """Size of the saved weights (packed 8-bit weights included)."""
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.save(model.state_dict(), f.name)
        return os.path.getsize(f.name) / 2 ** 20


def to_int8(model):
    for m in model.modules():
        if hasattr(m, "_set_skip_embed_dim_check"):
            m._set_skip_embed_dim_check()
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--hf_repo", default="")
    ap.add_argument("--arch", required=True)
    ap.add_argument("--mode", choices=["fp32", "int8"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu_runs", type=int, default=10)
    ap.add_argument("--list", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--feat", default="", help="int8 mode: also extract embeddings of the clips in --list")
    ap.add_argument("--random", action="store_true", help="random weights (tests only)")
    args = ap.parse_args()
    sys.path.insert(0, args.repo)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from models.W2V import Model
    from extract_antideepfake import run_job
    from score_antideepfake import fetch_state, load_weights

    torch.manual_seed(0)
    model = Model(args.arch).eval()
    if not args.random:
        state = fetch_state(args.hf_repo, os.environ.get("HF_TOKEN"))
        load_weights(model, state)
        del state
        gc.collect()
    n_params = sum(p.numel() for p in model.parameters())
    cores = os.cpu_count()
    rows = []

    def add(device, r, **kw):
        rows.append(dict(detector=args.arch, device=device, mode=args.mode, **r, **kw, params_M=n_params / 1e6,
                         real_time_factor=r["ms"] / 4000, threads=torch.get_num_threads(), cores=cores, cpu=cpu_name()))
        json.dump(rows, open(args.out, "w"), indent=1)          # saved after every measurement
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    if args.mode == "fp32":
        if torch.cuda.is_available():
            model.cuda()
            add("GPU", bench(model, "cuda", 30, 5), gpu=torch.cuda.get_device_name(0))
            model.cpu()
            torch.cuda.empty_cache()
            gc.collect()
        add("CPU", bench(model, "cpu", args.cpu_runs, 2), size_MB=n_params * 4 / 2 ** 20)
        return

    x = torch.randn(1, 64000, generator=torch.Generator().manual_seed(1))
    x = F.layer_norm(x, x.shape[1:])
    with torch.no_grad():
        ref = model.analysis(x)[1]
        for m in model.modules():
            if hasattr(m, "_set_skip_embed_dim_check"):
                m._set_skip_embed_dim_check()
        alt = model.analysis(x)[1]
    path_diff = float((ref - alt).abs().max() / ref.abs().max())
    print("step-by-step attention vs original, max relative difference:", path_diff, flush=True)
    assert path_diff < 1e-3, "attention paths disagree"
    model = to_int8(model)
    gc.collect()
    with torch.no_grad():
        q = model.analysis(x)[1]
    cos = float(F.cosine_similarity(ref, q).mean())
    add("CPU", bench(model, "cpu", args.cpu_runs, 2), size_MB=size_mb(model), path_diff=path_diff, emb_cosine=cos)
    if args.feat:
        run_job(model, "cpu", args.list, args.root, args.feat, 4.0, 1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
