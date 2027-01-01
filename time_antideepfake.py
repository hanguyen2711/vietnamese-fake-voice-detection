"""Time one forward pass of an AntiDeepfake detector on a 4-second input (GPU, CPU, CPU with int8 weights).

  python -I time_antideepfake.py --repo /content/AntiDeepfake --hf_repo nii-yamagishilab/mms-300m-anti-deepfake \
      --arch mms_300m --out timing_mms.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def bench(model, device, runs, warm, n=64000):
    x = torch.randn(1, n)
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
                ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--hf_repo", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu_runs", type=int, default=5)
    args = ap.parse_args()
    sys.path.insert(0, args.repo)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from models.W2V import Model
    from score_antideepfake import fetch_state, load_weights

    model = Model(args.arch)
    load_weights(model, fetch_state(args.hf_repo, os.environ.get("HF_TOKEN")))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    rows = []
    if torch.cuda.is_available():
        model.cuda()
        rows.append(dict(device="GPU (T4)", ms=bench(model, "cuda", 20, 3)))
        model.cpu()
        torch.cuda.empty_cache()
    rows.append(dict(device=f"CPU ({os.cpu_count()} cores)", ms=bench(model, "cpu", args.cpu_runs, 1)))
    try:
        q = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        rows.append(dict(device=f"CPU ({os.cpu_count()} cores), int8", ms=bench(q, "cpu", args.cpu_runs, 1)))
    except Exception as e:  # quantisation is optional
        print("int8 skipped:", e, flush=True)
    for r in rows:
        r.update(detector=args.arch, params_M=n_params / 1e6, size_MB_fp32=n_params * 4 / 2 ** 20,
                 real_time_factor=r["ms"] / 4000)
    json.dump(rows, open(args.out, "w"), indent=1)
    print(json.dumps(rows, indent=1), flush=True)


if __name__ == "__main__":
    main()
