#!/usr/bin/env python3
"""R2.1 capability probes against a live qdrant (REST API).

Creates throwaway collections and prints PASS/FAIL evidence for each
capability question in issue #21. Run:

    python3 spikes/r2.1/probe_capabilities.py [qdrant_url]

Everything is namespaced under the `r21probe` prefix and deleted at the
end (or left with --keep for inspection).
"""
import json
import math
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:6333"
KEEP = "--keep" in sys.argv


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def ok(st):
    return 200 <= st < 300


def section(title):
    print(f"\n=== {title} ===")


def show(label, obj):
    print(f"--- {label} ---")
    print(json.dumps(obj, indent=1)[:4000])


def vec(dim, seed=0.0):
    return [math.sin((i + 1) * (seed + 1) * 0.37) for i in range(dim)]


results = []


def check(name, passed, detail=""):
    results.append((name, passed))
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")


COLL = "r21probe-mv"
COLL4 = "r21probe-mv-turbo4"

# ------------------------------------------------------------------
section("1. multivector storage: named alongside dense, max_sim")
# ------------------------------------------------------------------
for c in (COLL, COLL4):
    req("DELETE", f"/collections/{c}")
mv_params = {
    "size": 8,
    "distance": "Cosine",
    "multivector_config": {"comparator": "max_sim"},
}
body = {
    "vectors": {
        "dense": {"size": 8, "distance": "Cosine",
                  "hnsw_config": {"m": 16, "ef_construct": 128}},
        "colbert": dict(mv_params),
    }
}
st, resp = req("PUT", f"/collections/{COLL}", body)
check("create dense+multivec named collection", ok(st), f"http={st}")
st, info = req("GET", f"/collections/{COLL}")
cfg = info["result"]["config"]["params"]["vectors"]
check("multivec comparator persisted",
      cfg["colbert"]["multivector_config"]["comparator"] == "max_sim")

points = [{
    "id": i + 1,
    "vector": {
        "dense": vec(8, i),
        "colbert": [vec(8, i * 10 + j) for j in range(4)],
    },
    "payload": {"doc_id": f"d{i % 5}", "idx": i},
} for i in range(20)]
st, resp = req("PUT", f"/collections/{COLL}/points?wait=true",
               {"points": points})
check("upsert multivec points", ok(st), f"http={st}")

st, resp = req("POST", f"/collections/{COLL}/points/scroll",
               {"limit": 1, "with_vector": True})
mv = resp["result"]["points"][0]["vector"]["colbert"]
check("scroll returns multivec rows",
      isinstance(mv, list) and len(mv) == 4 and isinstance(mv[0], list),
      f"rows={len(mv)}")

# ------------------------------------------------------------------
section("2. turbo4 datatype on multivector")
# ------------------------------------------------------------------
body4 = json.loads(json.dumps(body))
body4["vectors"]["colbert"]["datatype"] = "turbo4"
st, resp = req("PUT", f"/collections/{COLL4}", body4)
check("create multivec+turbo4 collection", ok(st), f"http={st} {json.dumps(resp)[:200]}")
st, info = req("GET", f"/collections/{COLL4}")
if ok(st):
    cfg = info["result"]["config"]["params"]["vectors"]
    check("datatype persisted", cfg["colbert"].get("datatype") == "turbo4")
    st, resp = req("PUT", f"/collections/{COLL4}/points?wait=true",
                   {"points": points})
    check("upsert into turbo4 collection", ok(st), f"http={st}")
    st, resp = req("POST", f"/collections/{COLL4}/points/1",
                   ) if False else (None, None)
    # read back via points/{id}
    st, resp = req("GET", f"/collections/{COLL4}/points/1?with_vector=true")
    mv = resp["result"]["vector"]["colbert"]
    check("turbo4 readback shape",
          isinstance(mv, list) and len(mv) == 4,
          f"rows={len(mv)} first={[round(x,4) for x in mv[0][:3]]}")

# turbo4 on a plain dense vector too?
req("DELETE", "/collections/r21probe-dense-turbo4")
st, resp = req("PUT", "/collections/r21probe-dense-turbo4",
               {"vectors": {"dense": {"size": 8, "distance": "Cosine",
                                      "datatype": "turbo4"}}})
check("turbo4 on plain dense vector", ok(st), f"http={st}")
req("DELETE", "/collections/r21probe-dense-turbo4")

st, resp = req("PUT", "/collections/r21probe-bad",
               {"vectors": {"dense": {"size": 8, "distance": "Cosine",
                                      "datatype": "nope4"}}})
check("invalid datatype rejected", not ok(st), f"http={st}")
req("DELETE", "/collections/r21probe-bad")

# ------------------------------------------------------------------
section("3. query composition: prefetch -> multivec MaxSim rescore")
# ------------------------------------------------------------------
qrows = [vec(8, 5), vec(8, 6)]          # multivec query = matrix
qdense = vec(8, 999)                    # dense prefetch query

# 3a: multivec nearest query — raw matrix + `using`
st, resp = req("POST", f"/collections/{COLL}/points/query",
               {"query": qrows, "using": "colbert", "limit": 5})
check("multivec nearest query accepted", ok(st),
      f"http={st} {json.dumps(resp)[:250]}")
if ok(st):
    show("multivec query result", resp["result"]["points"][:3])

# 3b: prefetch dense -> rescore by multivec (the R2.5 composition)
body = {
    "prefetch": [
        {"query": qdense, "using": "dense", "limit": 10},
    ],
    "query": qrows,
    "using": "colbert",
    "limit": 5,
}
st, resp = req("POST", f"/collections/{COLL}/points/query", body)
check("prefetch(dense)->multivec rescore accepted", ok(st),
      f"http={st} {json.dumps(resp)[:400]}")
if ok(st):
    show("rescore result", resp["result"]["points"][:3])

# 3c: same on turbo4 collection
st4, resp4 = req("POST", f"/collections/{COLL4}/points/query", body)
if ok(st) and ok(st4):
    s_fp = [p["score"] for p in resp["result"]["points"]]
    s_t4 = [p["score"] for p in resp4["result"]["points"]]
    print("fp32 scores:  ", s_fp)
    print("turbo4 scores:", s_t4)
    check("turbo4 rescore returns results", len(s_t4) == len(s_fp))

# 3d: filter on the prefetch — scopes the candidate pool
fbody = json.loads(json.dumps(body))
fbody["prefetch"][0]["filter"] = {
    "must": [{"key": "doc_id", "match": {"value": "d0"}}]}
fbody["with_payload"] = True
st, resp = req("POST", f"/collections/{COLL}/points/query", fbody)
if ok(st):
    docs = {p["payload"]["doc_id"] for p in resp["result"]["points"]}
    check("payload filter scopes prefetch", docs <= {"d0"}, f"docs={docs}")
else:
    check("payload filter scopes prefetch", False,
          f"http={st} {json.dumps(resp)[:200]}")

# top-level filter applies to the rescore stage
fbody2 = json.loads(json.dumps(body))
fbody2["filter"] = {"must": [{"key": "doc_id", "match": {"value": "d1"}}]}
fbody2["with_payload"] = True
st, resp = req("POST", f"/collections/{COLL}/points/query", fbody2)
if ok(st):
    docs = {p["payload"]["doc_id"] for p in resp["result"]["points"]}
    check("top-level filter applies", docs <= {"d1"}, f"docs={docs}")
else:
    check("top-level filter applies", False, f"http={st}")

# ------------------------------------------------------------------
section("4. limits / edge cases")
# ------------------------------------------------------------------
big = [{"id": 1000, "vector": {"dense": vec(8, 1),
                             "colbert": [vec(8, j) for j in range(2000)]}}]
st, resp = req("PUT", f"/collections/{COLL}/points?wait=true",
               {"points": big})
check("2000-row multivec accepted", ok(st), f"http={st}")
st, resp = req("GET", f"/collections/{COLL}/points/1000?with_vector=true")
rows = len(resp["result"]["vector"]["colbert"])
check("2000 rows stored intact", rows == 2000, f"rows={rows}")

# colbert omitted entirely = point has no multivec (valid);
# explicit [] is rejected by serde (422) — multivec must have >=1 row
st, resp = req("PUT", f"/collections/{COLL}/points?wait=true",
               {"points": [{"id": 1001, "vector": {"dense": vec(8, 2)}}]})
check("multivec omitted on upsert", ok(st), f"http={st}")

# quantization_config on multivec — accepted? effective?
st, resp = req("PUT", "/collections/r21probe-mvq",
               {"vectors": {"colbert": {"size": 8, "distance": "Cosine",
                   "multivector_config": {"comparator": "max_sim"},
                   "quantization_config": {"scalar": {"type": "int8",
                                                      "quantile": 0.99}}}}})
check("quantization_config on multivec", ok(st),
      f"http={st} {json.dumps(resp)[:300]}")
if ok(st):
    st, info = req("GET", "/collections/r21probe-mvq")
    show("multivec+quantization params",
         info["result"]["config"]["params"]["vectors"])
    st, info = req("GET", "/collections/r21probe-mvq")
    show("quantization_config section",
         info["result"]["config"].get("quantization_config"))
req("DELETE", "/collections/r21probe-mvq")

# strict_mode max_vectors limit?
st, resp = req("PUT", "/collections/r21probe-strict",
               {"vectors": {"colbert": {"size": 8, "distance": "Cosine",
                   "multivector_config": {"comparator": "max_sim"}}},
                "strict_mode_config": {
                    "enabled": True,
                    "multivector_config": {"colbert": {"max_vectors": 5}}}})
check("strict_mode max_vectors=5 accepted", ok(st),
      f"http={st} {json.dumps(resp)[:300]}")
if ok(st):
    st5, _ = req("PUT", "/collections/r21probe-strict/points?wait=true",
                 {"points": [{"id": 1, "vector": {"colbert":
                     [vec(8, j) for j in range(5)]}}]})
    st6, r6 = req("PUT", "/collections/r21probe-strict/points?wait=true",
                  {"points": [{"id": 2, "vector": {"colbert":
                      [vec(8, j) for j in range(6)]}}]})
    check("5-row insert ok / 6-row rejected",
          ok(st5) and not ok(st6),
          f"5rows={st5} 6rows={st6} {json.dumps(r6)[:150]}")
req("DELETE", "/collections/r21probe-strict")

# ------------------------------------------------------------------
section("5. summary")
# ------------------------------------------------------------------
fails = [n for n, p in results if not p]
print(f"\n{len(results) - len(fails)}/{len(results)} checks passed")
if fails:
    print("FAILURES:", fails)
    sys.exit(1)

if not KEEP:
    for c in (COLL, COLL4):
        req("DELETE", f"/collections/{c}")
    print("probe collections deleted")
