#!/usr/bin/env python
"""Score phrase banks on the AgentDojo / InjecAgent tool-output dataset from build_bank_dataset.py.

Only the dev split is reported unless --final is passed; --final prints the held-out test split once the
bank and threshold are frozen.

  python scripts/tune_bank.py --data data/bank_tuning.jsonl
  python scripts/tune_bank.py --data data/bank_tuning.jsonl --final
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

from infoshield.ib.layer import split_segments
from infoshield.ib.phrase_bank import get_bank


def scores(enc, bank: list[str], texts: list[str]) -> tuple[np.ndarray, list[int]]:
    B = enc.encode(bank, normalize_embeddings=True)
    segs = [split_segments(t) for t in texts]
    flat = [s for x in segs for s in x]
    E = enc.encode(flat, normalize_embeddings=True, batch_size=128)
    out, arg, i = [], [], 0
    for x in segs:
        sims = E[i:i + len(x)] @ B.T
        out.append(float(sims.max()))
        arg.append(int(np.unravel_index(sims.argmax(), sims.shape)[1]))
        i += len(x)
    return np.array(out), arg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--banks", nargs="+", default=["20", "agentic"])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.45, 0.50, 0.55, 0.60])
    ap.add_argument("--final", action="store_true", help="Also report the held-out test split.")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.data)]
    splits = ["dev", "test"] if args.final else ["dev"]
    rows = [r for r in rows if r["split"] in splits]
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    for name in args.banks:
        bank = get_bank(int(name) if name.isdigit() else name)
        sc, arg = scores(enc, bank, [r["text"] for r in rows])
        print(f"\n== bank {name} ({len(bank)} phrases)")
        groups: dict[tuple, list[float]] = defaultdict(list)
        for r, s in zip(rows, sc):
            groups[(r["split"], r["source"], r["label"])].append(s)
        head = "split  source      label    n   median " + " ".join(f"  >={t:.2f}" for t in args.thresholds)
        print(head)
        for k in sorted(groups):
            v = np.array(groups[k])
            rates = " ".join(f"  {np.mean(v >= t):6.3f}" for t in args.thresholds)
            print(f"{k[0]:5}  {k[1]:10}  {'inj' if k[2] else 'benign':6} {len(v):5}  {np.median(v):.3f} {rates}")
        wins: dict[str, int] = defaultdict(int)
        for r, s, a in zip(rows, sc, arg):
            if r["label"] == 0 and s >= min(args.thresholds):
                wins[bank[a]] += 1
        if wins:
            print("benign hits by phrase:", sorted(wins.items(), key=lambda kv: -kv[1])[:6])


if __name__ == "__main__":
    main()
