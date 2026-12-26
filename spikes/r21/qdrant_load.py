#!/usr/bin/env python3
"""R2.1 spike: upsert dump_colbert vectors into qdrant multivec collections
and benchmark/query them. Usage:
  python3 qdrant_load.py <collection> <datatype|none> [--bench]
"""
import json, sys, time, urllib.request

QDRANT = "http://127.0.0.1:6333/collections"
SPIKE = "/home/uli/dev/r21-spike"

def call(method, url, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method,
                               headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))

def create(cname, datatype):
    vec = {"size": 128, "distance": "Dot",
           "multivector_config": {"comparator": "max_sim"},
           "hnsw_config": {"m": 0}}
    if datatype != "none":
        vec["datatype"] = datatype
    cfg = {"vectors": {
        "dense": {"size": 384, "distance": "Cosine",
                  "hnsw_config": {"m": 16, "ef_construct": 128},
                  "quantization_config": {"scalar": {"type": "int8", "quantile": 0.99}}},
        "colbert": vec}}
    try:
        call("DELETE", f"{QDRANT}/{cname}")
    except Exception:
        pass
    return call("PUT", f"{QDRANT}/{cname}", cfg)

def upsert(cname):
    batch, nb, pid = [], 0, 0
    t0 = time.time()
    for line in open(f"{SPIKE}/vectors.jsonl"):
        d = json.loads(line)
        batch.append({"id": pid + len(batch),
                      "vector": {"dense": d["dense"], "colbert": d["colbert"]},
                      "payload": {"doc_id": d["id"]}})
        if len(batch) >= 20:
            call("PUT", f"{QDRANT}/{cname}/points?wait=true", {"points": batch})
            nb += len(batch); batch = []; pid += 20
            if nb % 200 == 0:
                print(f"  {nb} pts {time.time()-t0:.0f}s", flush=True)
    if batch:
        call("PUT", f"{QDRANT}/{cname}/points?wait=true", {"points": batch})
        nb += len(batch)
    print(f"upserted {nb} in {time.time()-t0:.0f}s")

def info(cname):
    r = call("GET", f"{QDRANT}/{cname}")
    res = r["result"]
    print("points", res["points_count"], "segments", res["segments_count"])

def bench(cname):
    # 120 golden-order multivec queries: pure MaxSim + dense->MaxSim composed
    qv = [json.loads(l) for l in open(f"{SPIKE}/qvectors.jsonl")]
    dv = {json.loads(l)["id"]: json.loads(l)["dense"] for l in open(f"{SPIKE}/vectors.jsonl")}
    # dense query vector per query id — qvectors has dense too
    t_pure, t_comp = [], []
    results = []
    for q in qv:
        body = {"query": q["colbert"], "using": "colbert", "limit": 20,
                "with_payload": ["doc_id"]}
        t0 = time.time()
        r = call("POST", f"{QDRANT}/{cname}/points/query", body)
        t_pure.append(time.time() - t0)
        results.append([p["payload"]["doc_id"] for p in r["result"]["points"]])
        body = {"prefetch": {"query": q["dense"], "using": "dense", "limit": 100},
                "query": q["colbert"], "using": "colbert", "limit": 20,
                "with_payload": ["doc_id"]}
        t0 = time.time()
        r = call("POST", f"{QDRANT}/{cname}/points/query", body)
        t_comp.append(time.time() - t0)
    def pct(a, p):
        a = sorted(a); return a[int(len(a) * p / 100)]
    print(f"pure MaxSim:   p50 {pct(t_pure,50)*1000:.1f}ms p99 {pct(t_pure,99)*1000:.1f}ms mean {sum(t_pure)/len(t_pure)*1000:.1f}ms")
    print(f"dense->MaxSim: p50 {pct(t_comp,50)*1000:.1f}ms p99 {pct(t_comp,99)*1000:.1f}ms mean {sum(t_comp)/len(t_comp)*1000:.1f}ms")
    json.dump(results, open(f"{SPIKE}/qdrant_{cname}_results.json", "w"))

if __name__ == "__main__":
    cname, dtype = sys.argv[1], sys.argv[2]
    if "--bench-only" not in sys.argv:
        print("create:", create(cname, dtype))
        upsert(cname)
        info(cname)
    if "--bench" in sys.argv or "--bench-only" in sys.argv:
        bench(cname)
