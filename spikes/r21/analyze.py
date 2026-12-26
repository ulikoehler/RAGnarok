#!/usr/bin/env python3
"""R2.1 spike: brute-force MaxSim quality vs row budgets + dense reference.
Vectorized: pads doc rows to per-budget max, single matmul per query.
"""
import json, sys, time
import numpy as np

SPIKE = "/home/uli/dev/r21-spike"
GOLDEN = "/home/uli/dev/r14wt/crates/ragnarok-eval/golden/golden-ci.jsonl"
BUDGETS = [32, 64, 128, 512]  # 512 = all (max observed rows)
KS = [5, 10, 20]

def load(path):
    ids, dense, colb = [], [], []
    for line in open(path):
        d = json.loads(line)
        ids.append(d["id"])
        dense.append(np.asarray(d["dense"], dtype=np.float32))
        colb.append(np.stack([np.asarray(r, dtype=np.float32) for r in d["colbert"]]))
    return ids, dense, colb

def pad_tensor(rows_list, width):
    """rows_list: list of (R,128) -> (N,width,128) float32.
    Short docs are padded by REPEATING their last row — a duplicated real
    row can never exceed the true per-query-row max, so no mask needed."""
    n = len(rows_list)
    T = np.zeros((n, width, 128), dtype=np.float32)
    for i, r in enumerate(rows_list):
        k = min(r.shape[0], width)
        T[i, :k] = r[:k]
        if k < width:
            T[i, k:] = r[k - 1]  # repeat last row
    return T

def main():
    t0 = time.time()
    dids, ddense, dcolb = load(f"{SPIKE}/vectors.jsonl")
    qids, qdense, qcolb = load(f"{SPIKE}/qvectors.jsonl")
    didx = {d: i for i, d in enumerate(dids)}
    golden = []
    for line in open(GOLDEN):
        q = json.loads(line)
        golden.append([r["doc"] for r in q["relevant"] if r["doc"] in didx])
    print(f"loaded in {time.time()-t0:.0f}s", file=sys.stderr)

    tensors = {}
    for b in BUDGETS:
        tensors[b] = pad_tensor(dcolb, b)
        print(f"budget {b} tensor {tensors[b].shape} {tensors[b].nbytes/1e6:.0f}MB", file=sys.stderr)
    D = np.stack(ddense)

    results = {"dense": {k: [] for k in KS}}
    for b in BUDGETS:
        results[str(b)] = {k: [] for k in KS}

    for qi, qci in enumerate(qcolb):
        rel = golden[qi]
        if not rel:
            continue
        ds = D @ qdense[qi]
        ranked = [dids[i] for i in np.argsort(-ds)]
        for k in KS:
            results["dense"][k].append(recall_fn(ranked, rel, k))
        qr = qci.astype(np.float32)              # (Q,128)
        qrt = np.ascontiguousarray(qr.T)         # (128,Q)
        for b in BUDGETS:
            Tf = tensors[b].reshape(-1, 128)     # (N*b,128) single gemm
            S = Tf @ qrt                         # (N*b,Q)
            S = S.reshape(len(dids), b, -1)
            scores = S.max(axis=1).sum(axis=1)   # (N,)
            ranked = [dids[i] for i in np.argsort(-scores)]
            for k in KS:
                results[str(b)][k].append(recall_fn(ranked, rel, k))
        if qi % 20 == 0:
            print(f"q{qi} {time.time()-t0:.0f}s", file=sys.stderr)

    print("\n=== recall (doc-level, whole-file texts, MiniLM-L6) ===")
    print(f"{'config':>10} " + " ".join(f"r@{k:<3}" for k in KS))
    for name in ["dense"] + [str(b) for b in BUDGETS]:
        row = results[name]
        print(f"{name:>10} " + " ".join(f"{np.mean(row[k]):.4f} " for k in KS))
    json.dump({k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in results.items()},
              open(f"{SPIKE}/budget_results.json", "w"), indent=1)

def recall_fn(ranked_ids, relevant, k):
    rel = set(relevant)
    return len(rel & set(ranked_ids[:k])) / max(1, len(rel))

if __name__ == "__main__":
    main()
