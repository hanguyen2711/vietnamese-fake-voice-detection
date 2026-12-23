"""Extract pooled embeddings + original scores from an AntiDeepfake model (authors' code), in batches.

Each utterance is cut to its first --crop_sec seconds (shorter ones are repeated), normalised with
layer_norm like the authors do, and passed through Model.analysis(), which returns the logits and the
pooled embedding that feeds the final linear layer.

  python -I extract_antideepfake.py --repo /content/AntiDeepfake --hf_repo nii-yamagishilab/mms-300m-anti-deepfake \
      --arch mms_300m --jobs jobs.json            # jobs: [{"list": csv, "root": dir, "out": file.npz}, ...]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F


def crop(x, n):
    if len(x) >= n:
        return x[:n]
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def run_job(model, device, list_csv, root, out, crop_sec, batch):
    if os.path.exists(out):
        print("skip (exists)", out, flush=True)
        return
    paths = pd.read_csv(list_csv)["path"].tolist()
    n = int(crop_sec * 16000)
    embs, scores = [], []
    for i in range(0, len(paths), batch):
        xs = []
        for rel in paths[i:i + batch]:
            wav, sr = sf.read(os.path.join(root, rel), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            assert sr == 16000, f"{rel}: {sr} Hz"
            w = torch.from_numpy(crop(wav, n))
            xs.append(F.layer_norm(w, w.shape))
        x = torch.stack(xs).to(device)
        with torch.no_grad():
            pred, emb = model.analysis(x)
        pred = pred.float().cpu()
        scores.append((pred[:, 1] - pred[:, 0]).numpy())
        embs.append(emb.float().cpu().numpy().astype(np.float16))
        if (i // batch) % 50 == 0:
            print(f"{i}/{len(paths)}", flush=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, path=np.array(paths, dtype=str), emb=np.concatenate(embs), score=np.concatenate(scores))
    os.replace(tmp, out)
    print("saved", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--hf_repo", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--crop_sec", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--state", default="", help="local safetensors (tests only)")
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from models.W2V import Model
    from score_antideepfake import fetch_state, load_weights

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(args.arch)
    if args.state:
        from safetensors.torch import load_file
        state = load_file(args.state)
    else:
        state = fetch_state(args.hf_repo, os.environ.get("HF_TOKEN"))
    print("weights loaded, prefix:", repr(load_weights(model, state)), "| device:", device, flush=True)
    model.to(device).eval()
    for job in json.load(open(args.jobs)):
        print("job", job["out"], flush=True)
        run_job(model, device, job["list"], job["root"], job["out"], args.crop_sec, args.batch)
    print("done", flush=True)


if __name__ == "__main__":
    main()
