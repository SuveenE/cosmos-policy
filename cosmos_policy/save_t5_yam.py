"""Compute T5 embeddings for arbitrary task strings and write a deploy.py-compatible pickle."""
import argparse, os, pickle
import torch
from cosmos_policy._src.predict2.inference.get_t5_emb import get_text_embedding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_labels", nargs="+", required=True,
                    help="One or more task strings to embed.")
    ap.add_argument("--out_path", required=True,
                    help="Full path to the output pickle file.")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out = {}
    for cmd in args.task_labels:
        print(f"Embedding: {cmd!r}")
        emb = get_text_embedding(cmd).to(dtype=torch.bfloat16).cpu()   # (1, 512, 1024)
        out[cmd] = emb

    with open(args.out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"Wrote {len(out)} embedding(s) to {args.out_path}")


if __name__ == "__main__":
    main()