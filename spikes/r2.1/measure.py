#!/usr/bin/env python3
"""R2.1 spike measurements (issue #21).

Consumes the fixture bins written by `r21-harness embed` and produces:

  sweep     — row-budget x selection MaxSim quality on golden-ci
              (pure numpy; qdrant multivec with m=0 is exact MaxSim,
              so numpy IS the ground truth qdrant would return)
  fidelity  — upserts a deterministic subset into throwaway qdrant
              collections per (dim, datatype), compares server scores
              and rankings vs numpy ground truth, times queries,
              measures quantization read-back error
  storage   — per-datatype bytes/row from qdrant's on-disk segments

Usage:
  python3 spikes/r2.1/measure.py sweep    --fixtures spikes/r2.1/fixtures
  python3 spikes/r2.1/measure.py fidelity --fixtures spikes/r2.1/fixtures \
      --qdrant http://127.0.0.1:6333 --du-cmd "docker exec ragnarok-qdrant-1 du -sb"
  python3 spikes/r2.1/measure.py all      ...same flags...

Results land in spikes/r2.1/results/<name>.json.
"""
import argparse
import json
import math
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

FIX = None  # set in main


# ---------------------------------------------------------------- io --
def read_bin(path, dim):
    """Return list of [n_rows, dim] float32 arrays from the harness format."""
    out = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(4)
            if len(hdr) < 4:
                break
            (n,) = struct.unpack("<I", hdr)
            arr = np.frombuffer(f.read(4 * n * dim), dtype="<f4").reshape(n, dim)
            out.append(arr.copy())
    return out


def load_fixtures(fx):
    manifest = json.loads((fx / "manifest.json").read_text())
    paths = [m["path"] for m in manifest]
    rows1024 = read_bin(fx / "rows1024.bin", 1024)
    rows128 = read_bin(fx / "rows128.bin", 128)
    # pre-normalization row L2 norms (R2.3 attention signal); absent on
    # fixtures generated before the harness recorded them
    norms_path = fx / "norms.bin"
    norms = read_bin(norms_path, 1) if norms_path.exists() else None
    q = json.loads((fx / "queries.json").read_text())
    q1024 = read_bin(fx / "qrows1024.bin", 1024)
    q128 = read_bin(fx / "qrows128.bin", 128)
    return paths, rows1024, rows128, norms, q, q1024, q128


# ------------------------------------------------------------ maxsim --
def maxsim_scores(query_rows, doc_rows):
    """query_rows [nq,d], doc_rows [nd,d] -> scalar MaxSim."""
    if len(query_rows) == 0 or len(doc_rows) == 0:
        return 0.0
    q = np.asarray(query_rows, dtype=np.float32)
    d = np.asarray(doc_rows, dtype=np.float32)
    return float((q @ d.T).max(axis=1).sum())


def select_rows(rows, k, strategy, norms=None):
    """k=None -> all rows; 'first'/'uniform'/'attention' -> k rows.

    'attention' keeps the k rows with the largest PRE-normalization
    hidden-state L2 norm (norms.bin), ties by position, output in
    document order — mirrors tokenselect.rs."""
    n = len(rows)
    if k is None or k >= n:
        return rows
    if strategy == "first":
        return rows[:k]
    if strategy == "attention":
        assert norms is not None and len(norms) == n, \
            "attention selection needs per-row norms"
        nv = np.asarray(norms, dtype=np.float64).reshape(-1)
        order = sorted(range(n), key=lambda i: (-nv[i], i))[:k]
        return rows[sorted(order)]
    idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
    return rows[idx]


def rank_docs(qrows, docs_rows, limit=50):
    scores = np.array([maxsim_scores(qrows, d) for d in docs_rows])
    return np.argsort(-scores, kind="stable")[:limit]


def score_ranking(order, relevant):
    """Mirror ragnarok-eval score.rs on a doc-level ranking.

    order: doc indices best-first; relevant: {doc_idx: grade}."""
    pos = {idx: r for r, idx in enumerate(order)}
    matched = sorted((pos[i], g) for i, g in relevant.items() if i in pos)
    res = {}
    for k in (5, 10, 20):
        res[f"recall@{k}"] = sum(1 for r, _ in matched if r < k) / len(relevant)
    res["mrr@10"] = next((1.0 / (r + 1) for r, _ in matched if r < 10), 0.0)
    dcg = sum((2 ** min(g, 10) - 1) / math.log2(r + 2)
              for r, g in matched if r < 10)
    ideal = sorted(relevant.values(), reverse=True)[:10]
    idcg = sum((2 ** min(g, 10) - 1) / math.log2(i + 2)
               for i, g in enumerate(ideal))
    res["ndcg@10"] = dcg / idcg if idcg else 0.0
    return res


# --------------------------------------------------------------- qdrant --
def qreq(method, path, body=None, base="http://127.0.0.1:6333"):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(base + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def qdrant_collection(base, name, dim, datatype, max_rows=None):
    vec = {"size": dim, "distance": "Cosine",
           "multivector_config": {"comparator": "max_sim"},
           "hnsw_config": {"m": 0}}
    if datatype:
        vec["datatype"] = datatype
    body = {"vectors": {"colbert": vec}}
    if max_rows:
        body["strict_mode_config"] = {
            "enabled": True,
            "multivector_config": {"colbert": {"max_vectors": max_rows}},
        }
    st, r = qreq("PUT", f"/collections/{name}", body, base)
    if st != 200:
        raise RuntimeError(f"create {name}: {st} {r}")


def upsert_points(base, name, points, batch=50):
    for i in range(0, len(points), batch):
        st, r = qreq("PUT", f"/collections/{name}/points?wait=true",
                     {"points": points[i:i + batch]}, base)
        if st != 200:
            raise RuntimeError(f"upsert {name} @{i}: {st} {json.dumps(r)[:300]}")


def multivec_query(base, name, qrows, limit):
    body = {"query": [list(map(float, r)) for r in qrows],
            "using": "colbert", "limit": limit, "with_payload": True}
    st, r = qreq("POST", f"/collections/{name}/points/query", body, base)
    if st != 200:
        raise RuntimeError(f"query {name}: {st} {json.dumps(r)[:300]}")
    return r["result"]["points"]


def du_bytes(du_cmd, name):
    out = subprocess.run(f"{du_cmd} /qdrant/storage/collections/{name}",
                         shell=True, capture_output=True, text=True,
                         timeout=120)
    if out.returncode != 0:
        return None
    return int(out.stdout.split()[0])


# ---------------------------------------------------------------- main --
def cmd_sweep(args):
    paths, r1024, r128, doc_norms, q, q1024, q128 = load_fixtures(FIX)
    path_idx = {p: i for i, p in enumerate(paths)}
    all_queries = q["queries"]
    if args.nqueries:
        # even stride keeps tag mix representative on the 20-query sample
        step = max(1, len(all_queries) // args.nqueries)
        keep = list(range(0, len(all_queries), step))[: args.nqueries]
    else:
        keep = list(range(len(all_queries)))
    queries = [all_queries[i] for i in keep]

    qrels = []
    for qu in queries:
        rel = {path_idx[r["doc"]]: r["grade"] for r in qu["relevant"]
               if r["doc"] in path_idx}
        qrels.append(rel)
    n_with_rel = sum(1 for r in qrels if r)
    print(f"sweep: {len(queries)} queries ({n_with_rel} with relevant), "
          f"{len(paths)} docs", file=sys.stderr)

    results = {}
    dims = [("128", r128, q128, None)]
    if args.full_1024:
        dims.append(("1024", r1024, q1024, args.subset1024))
    for dim_name, docs_rows, qs_rows, subset_n in dims:
        doc_subset = list(range(len(docs_rows)))
        if subset_n:
            doc_subset = doc_subset[:: max(1, len(docs_rows) // subset_n)]
        sub_qrels = []
        for rel in qrels:
            sidx = {i: k for k, i in enumerate(doc_subset)}
            sub_qrels.append({sidx[i]: g for i, g in rel.items() if i in sidx})
        for budget in [32, 64, 128, None]:
            bname = "all" if budget is None else str(budget)
            for strat in ["first", "uniform", "attention"]:
                sel_docs = [select_rows(docs_rows[i], budget, strat,
                                        None if doc_norms is None else doc_norms[i])
                            for i in doc_subset]
                agg = {k: 0.0 for k in
                       ("recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10")}
                nq = 0
                for qi_pos, qi in enumerate(keep):
                    rel = sub_qrels[qi_pos]
                    if not rel:
                        continue
                    order = rank_docs(qs_rows[qi], sel_docs)
                    s = score_ranking(order, rel)
                    nq += 1
                    for k in agg:
                        agg[k] += s[k]
                cell = {k: v / max(nq, 1) for k, v in agg.items()}
                cell["queries"] = nq
                cell["docs"] = len(doc_subset)
                results[f"{dim_name}d/{strat}-{bname}"] = cell
                print(f"  {dim_name}d {strat}-{bname}: "
                      f"r@10={cell['recall@10']:.4f} "
                      f"ndcg={cell['ndcg@10']:.4f}", file=sys.stderr)
    out = FIX.parent / "results" / "sweep.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"cells": results}, indent=1))
    print(f"wrote {out}")


def cmd_fidelity(args):
    paths, r1024, r128, _norms, q, q1024, q128 = load_fixtures(FIX)
    queries = q["queries"]
    base = args.qdrant

    relevant_set = {r["doc"] for qu in queries for r in qu["relevant"]}
    step = max(1, len(paths) // args.docs)
    subset = set(range(0, len(paths), step))
    subset |= {i for i, p in enumerate(paths)
               if p in relevant_set and i not in subset}
    subset = sorted(subset)
    print(f"fidelity: {len(subset)} docs", file=sys.stderr)

    qi = list(range(0, len(queries), max(1, len(queries) // args.nqueries)))
    qi = qi[: args.nqueries]

    results = {}
    for dim_name, rows_all, qrows_all, cap, ndocs in (
        ("128", r128, q128, args.cap128, args.docs),
        ("1024", r1024, q1024, args.cap1024, args.docs1024),
    ):
        dim = int(dim_name)
        sub = subset if dim == 128 else subset[:: max(1, len(subset) // ndocs)]
        sub_rows_cache = [select_rows(rows_all[i], cap, "first") for i in sub]
        for dtype in [d.strip() for d in args.datatypes.split(",") if d.strip()]:
            name = f"r21-fid-{dim_name}d-{dtype}"
            qreq("DELETE", f"/collections/{name}", base=base)
            qdrant_collection(base, name, dim, dtype, max_rows=cap * 2)
            points = [{
                "id": i + 1,
                "vector": {"colbert": [list(map(float, r)) for r in rows]},
                "payload": {"path": paths[i]},
            } for i, rows in zip(sub, sub_rows_cache)]
            t0 = time.time()
            upsert_points(base, name, points)
            up_s = time.time() - t0
            time.sleep(args.settle)

            lat, qres = [], []
            for qi_ in qi:
                t0 = time.time()
                pts = multivec_query(base, name, qrows_all[qi_], 50)
                lat.append((time.time() - t0) * 1000)
                qres.append(pts)
            lat.sort()

            truth = [np.array([maxsim_scores(qrows_all[qi_], d)
                               for d in sub_rows_cache]) for qi_ in qi]
            id2pos = {i + 1: k for k, i in enumerate(sub)}
            score_err, rank_overlap = [], []
            for k in range(len(qi)):
                srv_scores = {p["id"]: p["score"] for p in qres[k]}
                for pid, sc in srv_scores.items():
                    if pid in id2pos:
                        score_err.append(abs(sc - truth[k][id2pos[pid]]))
                srv_order = [id2pos[p["id"]] for p in qres[k] if p["id"] in id2pos]
                np_order = list(np.argsort(-truth[k])[:len(srv_order)])
                rank_overlap.append(
                    len(set(srv_order[:10]) & set(np_order[:10])) / 10.0)

            cell = {
                "docs": len(sub), "cap_rows": cap, "queries": len(qi),
                "upsert_s": round(up_s, 1),
                "lat_p50_ms": round(lat[len(lat) // 2], 1),
                "lat_p95_ms": round(lat[int(len(lat) * 0.95) - 1], 1),
                "score_mae": float(np.mean(score_err)) if score_err else None,
                "score_max_err": float(np.max(score_err)) if score_err else None,
                "top10_overlap": float(np.mean(rank_overlap)),
            }
            # read-back fidelity: does the store keep originals?
            st, r = qreq("GET",
                         f"/collections/{name}/points/{sub[0] + 1}?with_vector=true",
                         base=base)
            if st == 200:
                got = np.array(r["result"]["vector"]["colbert"], dtype=np.float32)
                orig = np.array(sub_rows_cache[0], dtype=np.float32)
                n = min(len(got), len(orig))
                err = np.abs(got[:n] - orig[:n])
                cell["readback"] = {
                    "rows": int(n),
                    "max_abs_err": float(err.max()),
                    "mean_abs_err": float(err.mean()),
                }
            results[f"{dim_name}d/{dtype}"] = cell
            print(f"  {dim_name}d {dtype}: mae={cell['score_mae']:.5f} "
                  f"overlap={cell['top10_overlap']:.3f} "
                  f"p50={cell['lat_p50_ms']}ms", file=sys.stderr)
            if args.du_cmd:
                cell["disk_bytes"] = du_bytes(args.du_cmd, name)
    out = FIX.parent / "results" / "fidelity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


def cmd_storage(args):
    """Bytes/row per collection left behind by fidelity (or fresh upserts)."""
    results = {}
    for coll in qreq("GET", "/collections", base=args.qdrant)[1]["result"]["collections"]:
        name = coll["name"]
        if not name.startswith("r21-"):
            continue
        st, info = qreq("GET", f"/collections/{name}", base=args.qdrant)
        if st != 200:
            continue
        res = info["result"]
        n_points = res.get("points_count", 0)
        vec = res["config"]["params"]["vectors"].get("colbert", {})
        dim = vec.get("size")
        dtype = vec.get("datatype", "float32")
        b = du_bytes(args.du_cmd, name) if args.du_cmd else None
        results[name] = {
            "points": n_points, "dim": dim, "datatype": dtype,
            "disk_bytes": b,
        }
    out = FIX.parent / "results" / "storage.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


def main():
    global FIX
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep", "fidelity", "storage", "all"])
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--qdrant", default="http://127.0.0.1:6333")
    ap.add_argument("--du-cmd",
                    default="docker exec ragnarok-qdrant-1 du -sb")
    ap.add_argument("--datatypes", default="float32,float16,turbo4,turbo8,turbo16")
    ap.add_argument("--docs", type=int, default=400)
    ap.add_argument("--docs1024", type=int, default=150)
    ap.add_argument("--nqueries", type=int, default=20)
    ap.add_argument("--cap128", type=int, default=128)
    ap.add_argument("--cap1024", type=int, default=64)
    ap.add_argument("--settle", type=float, default=8.0)
    ap.add_argument("--subset1024", type=int, default=300)
    ap.add_argument("--full-1024", action="store_true")
    ap.add_argument("--skip-upsert", action="store_true")
    args = ap.parse_args()
    FIX = args.fixtures

    if args.cmd in ("sweep", "all"):
        cmd_sweep(args)
    if args.cmd in ("fidelity", "all") and not args.skip_upsert:
        cmd_fidelity(args)
    if args.cmd in ("storage", "all"):
        cmd_storage(args)


if __name__ == "__main__":
    main()
