#!/usr/bin/env python3
"""R4.4 (#38) disaster drill — executed recovery paths on a live system.

Reuses scripts/fresh-install-drill.py for environment, fixture world,
ingest and helpers, then executes the two real disasters:

  A. postgres volume destroyed  → `ragnarok restore-backup` from the
     latest S8 `.pgdump.gz` → integrity battery.
  B. qdrant storage destroyed   → daemon recreates the collection →
     full reindex rebuilds all vectors from postgres metadata →
     search battery.

Timings land in $WORK/results.json next to daemon.log. Exit 0 = every
check passed.

Usage: scripts/disaster-drill.py [--keep] [--work DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "freshdrill", REPO / "scripts" / "fresh-install-drill.py")
drill = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drill)

log, check, run = drill.log, drill.check, drill.run
http, api, compose = drill.http, drill.api, drill.compose
wait_http, wait_ready = drill.wait_http, drill.wait_ready
RESULTS, PROCS = drill.RESULTS, drill.PROCS
BASE = drill.BASE


def stop_daemon() -> None:
    """SIGTERM only the ragnarok daemon — fixture helpers (the web
    source's http.server etc.) must stay up or their docs get reaped as
    vanished remote originals."""
    for p in list(PROCS):
        args = getattr(p, "args", [])
        if p.poll() is None and any("ragnarok" in str(a) for a in
                                    (args if isinstance(args, (list, tuple)) else [args])):
            p.terminate()
    deadline = time.time() + 30
    while time.time() < deadline:
        st, _ = http("GET", f"{BASE}/healthz", timeout=3)
        if st == 0:
            return
        time.sleep(0.5)
    log("warning: daemon did not stop within 30s — killing")
    for p in PROCS:
        try:
            p.kill()
        except Exception:
            pass


def start_daemon(work: Path, multivec: bool = False) -> bool:
    return drill.phase_daemon_up(work, RESULTS["project"], multivec=multivec)


def login_token() -> str | None:
    return drill.login()


def doc_total(token: str) -> int:
    st, v = api("GET", "/api/v1/documents?limit=1", token)
    return v.get("total", -1) if isinstance(v, dict) else -1


def marker_hits(token: str) -> int:
    st, v = api("POST", "/api/v1/search", token,
                {"query": drill.MARKER, "limit": 8})
    if not isinstance(v, list):
        return -1
    return sum(1 for h in v
               if isinstance(h, dict) and "ZZ-DRILL-MARKER" in str(h.get("path", "")))


def wait_reindex_done(token: str, timeout: float = 900.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, v = api("GET", "/api/v1/admin/reindex", token)
        if isinstance(v, dict) and v.get("running") is False:
            return v
        time.sleep(3)
    return {}


def phase_backup(token: str) -> str | None:
    log("phase D3: metadata backup (S8 pgdump)")
    st, v = api("POST", "/api/v1/admin/backup", token)
    name = v.get("name") if isinstance(v, dict) else None
    ok = st in (200, 201) and bool(name)
    check("backup created", ok, f"{st} {name} {v.get('bytes') if isinstance(v, dict) else ''}")
    RESULTS["backup_name"] = name
    RESULTS["backup_bytes"] = v.get("bytes") if isinstance(v, dict) else None
    if not ok:
        return None
    path = Path(RESULTS["work_dir"]) / "data" / "backups" / name
    check("backup file exists", path.exists(), str(path))
    return str(path) if path.exists() else None


def phase_pg_destroy_restore(work: Path, project: str, backup_file: str,
                             expect_docs: int) -> None:
    log("phase D4a: destroy postgres volume")
    stop_daemon()
    compose(project, "stop", "postgres")
    compose(project, "rm", "-sf", "postgres")
    r = run(["docker", "volume", "rm", f"{project}_pg-data"])
    if r.returncode != 0:
        log(f"  volume rm: {r.stderr.strip()} (continuing — may not exist)")
    compose(project, "up", "-d", "--wait", "postgres")
    c = compose(project, "exec", "-T", "postgres", "pg_isready", "-U", "ragnarok")
    check("fresh empty postgres up", c.returncode == 0)

    log("phase D4b: restore-backup into empty pg")
    env = dict(os.environ)
    env["RAGNAROK_PG_URL"] = drill.PG_URL
    cfg = work / "config.toml"
    t = time.time()
    r = subprocess.run(
        [str(drill.REPO / "target/debug/ragnarok"), "--config", str(cfg),
         "--data-dir", str(work / "data"), "restore-backup", backup_file, "--yes"],
        env=env, capture_output=True, text=True, cwd=drill.REPO, timeout=300)
    RESULTS["timings"]["pg_restore_s"] = round(time.time() - t, 1)
    check("restore-backup exit 0", r.returncode == 0,
          (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else "")
    if r.returncode != 0:
        RESULTS["errors"].append("restore failed: " + r.stderr[-1500:])
        return

    log("phase D4c: daemon on restored metadata")
    if not start_daemon(work):
        return
    token = login_token()
    if not token:
        check("login after restore", False, "admin login failed")
        return
    check("login after restore", True)
    total = doc_total(token)
    check("document inventory restored", total == expect_docs,
          f"expected={expect_docs} got={total}")
    mh = marker_hits(token)
    check("marker search after restore", mh > 0, f"hits={mh}")
    st, users = api("GET", "/api/v1/admin/users", token)
    names = [u.get("username") for u in users] if isinstance(users, list) else []
    check("users/grants restored", "alice" in names and "bob" in names,
          json.dumps(names))
    st, v = api("GET", "/api/v1/chat/threads", token)
    nth = len(v.get("threads", [])) if isinstance(v, dict) else -1
    check("chat threads restored", nth >= 1, f"{nth} threads")
    st, v = api("GET", "/api/v1/admin/staleness", token)
    check("staleness endpoint post-restore",
          st == 200 and isinstance(v, dict), f"{st}")


def phase_qdrant_destroy_rebuild(work: Path, project: str,
                                 expect_docs: int) -> None:
    log("phase D5a: destroy qdrant storage")
    stop_daemon()
    compose(project, "stop", "qdrant")
    compose(project, "rm", "-sf", "qdrant")
    # tmpfs storage dies with the container — no volume rm needed
    compose(project, "up", "-d", "--wait", "qdrant")
    check("fresh empty qdrant up",
          wait_http(f"http://127.0.0.1:{drill.QDRANT_REST}/healthz", 120))

    log("phase D5b: daemon recreates collection, full reindex rebuilds")
    t_boot = time.time()
    if not start_daemon(work):
        return
    RESULTS["timings"]["qdrant_loss_boot_s"] = round(time.time() - t_boot, 1)
    token = login_token()
    if not token:
        check("login after qdrant loss", False)
        return
    # vectors are gone but pg stamps still match — staleness CANNOT see
    # this; only an explicit full reindex rebuilds. That is the documented
    # operator action for derived-state loss.
    t = time.time()
    st, v = api("POST", "/api/v1/admin/reindex", token, {})
    if st not in (200, 202):
        check("full reindex start", False, f"{st} {v}")
        return
    job = wait_reindex_done(token)
    RESULTS["timings"]["qdrant_rebuild_s"] = round(time.time() - t, 1)
    check("reindex job finished", bool(job) and job.get("running") is False,
          f"done={job.get('done')}/{job.get('total')} failed={job.get('failed')} "
          f"in {RESULTS['timings']['qdrant_rebuild_s']}s")
    mh = marker_hits(token)
    check("marker search after rebuild", mh > 0, f"hits={mh}")
    total = doc_total(token)
    check("inventory intact after rebuild", total == expect_docs,
          f"expected={expect_docs} got={total}")
    st, v = api("POST", "/api/v1/search", token, {"query": "invoice", "limit": 3})
    check("hybrid search post-rebuild", st == 200, f"{st}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--work", default=os.environ.get("DRILL_WORK"))
    ap.add_argument("--profile", default="small", choices=["small", "ci"])
    args = ap.parse_args()

    work = Path(args.work) if args.work else Path(
        __import__("tempfile").mkdtemp(prefix="ragnarok-disaster-"))
    work.mkdir(parents=True, exist_ok=True)
    RESULTS["checks"].clear()
    RESULTS["timings"].clear()
    RESULTS["errors"].clear()
    RESULTS.update({"work_dir": str(work), "project": "ragnarok-disaster",
                    "drill": "disaster", "profile": args.profile})
    log(f"work dir: {work}")
    t_all = time.time()
    project = RESULTS["project"]
    expect_docs = 0
    try:
        if not drill.phase_preflight():
            return drill.finish(work, args)
        if not drill.phase_deps_up(project):
            return drill.finish(work, args)
        corpus = drill.phase_corpus(work, args.profile)
        if not drill.phase_daemon_up(work, project):
            return drill.finish(work, args)
        token = login_token()
        if not token:
            return drill.finish(work, args)
        fx = drill.phase_fixture_world(work, corpus, token)
        RESULTS["fixture"] = {k: v for k, v in fx.items() if k != "chat_sse_tail"}
        expect_docs = drill.phase_ingest(token)
        backup_file = phase_backup(token)
        if backup_file:
            phase_pg_destroy_restore(work, project, backup_file, expect_docs)
            phase_qdrant_destroy_rebuild(work, project, expect_docs)
    except Exception as e:
        RESULTS["errors"].append(f"unhandled: {e!r}")
        import traceback; traceback.print_exc()
    finally:
        RESULTS["timings"]["total_s"] = round(time.time() - t_all, 1)
        drill.teardown(project, args.keep or bool(args.work))
    return drill.finish(work, args)


if __name__ == "__main__":
    sys.exit(main())
