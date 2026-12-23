"""Score audio files with an AntiDeepfake checkpoint (nii-yamagishilab) using the authors' model code.

Run with the Python 3.10 + fairseq environment:
  python -I score_antideepfake.py --repo /content/AntiDeepfake --hf_repo nii-yamagishilab/mms-300m-anti-deepfake \
      --arch mms_300m --list files.csv --root /content/sea_spoof_vi --out scores.csv
Score = logit(real) - logit(fake): higher means more bona fide.
"""
import argparse
import os
import sys

import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F


def load_weights(model, state):
    """Load a state dict whose keys may carry an extra or missing prefix."""
    target = set(model.state_dict())
    keys = list(state)
    for prefix in ["", "model.", "module.", "detector.", "net."]:
        cand = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)} if prefix else dict(state)
        if target <= set(cand):
            model.load_state_dict({k: cand[k] for k in target})
            return prefix
    # maybe the checkpoint lacks a prefix that the model has
    for prefix in ["model.", "m_ssl."]:
        cand = {prefix + k: v for k, v in state.items()}
        if target <= set(cand):
            model.load_state_dict({k: cand[k] for k in target})
            return "+" + prefix
    missing = sorted(target - set(keys))[:5]
    raise RuntimeError(f"Checkpoint keys do not match the model. Example missing: {missing}; example present: {keys[:5]}")


def fetch_state(hf_repo, token):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files(hf_repo, token=token)
    for name in ["model.safetensors", "pytorch_model.bin"]:
        if name in files:
            path = hf_hub_download(hf_repo, name, token=token)
            break
    else:
        cands = [f for f in files if f.endswith((".safetensors", ".bin", ".pth", ".ckpt"))]
        if not cands:
            raise RuntimeError(f"No weight file in {hf_repo}: {files}")
        path = hf_hub_download(hf_repo, cands[0], token=token)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    state = torch.load(path, map_location="cpu")
    return state.get("state_dict", state) if isinstance(state, dict) else state


def score_files(model, device, list_csv, root, out, max_sec):
    files = pd.read_csv(list_csv)
    done = set()
    if os.path.exists(out):  # resume after a disconnect
        done = set(pd.read_csv(out)["path"])
    mode = "a" if done else "w"
    with open(out, mode) as w:
        if not done:
            w.write("path,score\n")
        todo = [p for p in files["path"] if p not in done]
        for i, rel in enumerate(todo):
            wav, sr = sf.read(os.path.join(root, rel), dtype="float32", always_2d=True)
            wav = torch.from_numpy(wav.mean(axis=1))
            if sr != 16000:
                import torchaudio
                wav = torchaudio.functional.resample(wav, sr, 16000)
            if max_sec:
                wav = wav[: int(max_sec * 16000)]
            x = F.layer_norm(wav, wav.shape)[None].to(device)
            with torch.no_grad():
                logit = model(x)[0].float().cpu()
            w.write(f"{rel},{float(logit[1] - logit[0]):.6f}\n")
            if i % 500 == 0:
                w.flush()
                print(f"{i}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--hf_repo", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--list", help="CSV with a 'path' column relative to --root")
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--jobs", default="", help="JSON file: list of {list, root, out}; model is loaded once")
    ap.add_argument("--max_sec", type=float, default=0, help="0 = whole file")
    ap.add_argument("--state", default="", help="local state file (tests only)")
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    from models.W2V import Model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(args.arch)
    if args.state:
        from safetensors.torch import load_file
        state = load_file(args.state)
    else:
        state = fetch_state(args.hf_repo, os.environ.get("HF_TOKEN"))
    how = load_weights(model, state)
    print("weights loaded, prefix:", repr(how), "| device:", device, flush=True)
    model.to(device).eval()

    import json
    jobs = json.load(open(args.jobs)) if args.jobs else [{"list": args.list, "root": args.root, "out": args.out}]
    for job in jobs:
        print("job", job["out"], flush=True)
        score_files(model, device, job["list"], job["root"], job["out"], args.max_sec)
    print("done", flush=True)


if __name__ == "__main__":
    main()
