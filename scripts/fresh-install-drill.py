#!/usr/bin/env python3
"""R4.3 fresh-install drill (issue #37).

Proves a from-scratch deployment works end to end: fresh postgres +
qdrant containers, a locally built daemon, a realistic fixture world
(users, grants, filters, API keys, chat with a tool call, three source
types, audit trail, IMAP state), a verification battery, the R4.1
staleness → only_stale reindex loop, and failure injection (postgres
kill mid-ingest, qdrant disk-full, daemon restart idempotence).

Everything runs against the *new* system only: fixture state is created
through the HTTP API (or, for the imap_state bookkeeping row that no API
exposes, a single documented SQL INSERT). The only direct-SQL touch is
that one row — it exists purely so inventory/stats surfaces see a
realistic mixed estate.

Usage:
    scripts/fresh-install-drill.py [--keep] [--profile small|ci]

Env knobs:
    DRILL_WORK       work dir (default: mktemp -d, removed unless --keep)
    DRILL_PROJECT    compose project name (default: ragnarok-drill)
    DRILL_PORT       daemon port (default: 18787)
    DRILL_SKIP_BUILD=1  reuse target/debug/ragnarok as-is

Exit code 0 = every check passed; 1 = a check failed (details in the
JSON summary printed at the end and stored at $DRILL_WORK/results.json).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COMPOSE_FILES = ["-f", "docker-compose.yml", "-f", "compose.drill.yml"]

PG_PORT = 15432
QDRANT_REST = 16333
QDRANT_GRPC = 16334
DAEMON_PORT = int(os.environ.get("DRILL_PORT", "18787"))
BASE = f"http://127.0.0.1:{DAEMON_PORT}"
ADMIN_PW = "drill-admin-password"
PG_URL = f"postgres://ragnarok:ragnarok-dev@127.0.0.1:{PG_PORT}/ragnarok"
QDRANT_URL = f"http://127.0.0.1:{QDRANT_GRPC}"
MARKER = "ZXQDRILL987-MARKER"
MBOX_MARKER = "ZXQDRILLMBOX987-MARKER"

RESULTS: dict = {"checks": [], "timings": {}, "errors": []}
PROCS: list[subprocess.Popen] = []


def log(msg: str) -> None:
    print(f"[drill {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    log(f"  {'PASS' if ok else 'FAIL'} {name}" + (f" — {detail}" if detail else ""))
    return ok


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, **kw)


def compose(project: str, *args: str) -> subprocess.CompletedProcess:
    return run(["docker", "compose", "-p", project, *COMPOSE_FILES, *args])


def http(method: str, url: str, body=None, token: str | None = None,
         timeout: float = 30.0, raw: bool = False):
    """Minimal HTTP client. Returns (status, parsed_json_or_text)."""
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["content-type"] = "application/json"
    if token:
        headers["authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        payload = e.read()
        status = e.code
    except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError) as e:
        return 0, str(e)
    if raw:
        return status, payload
    text = payload.decode("utf-8", "replace")
    try:
        return status, json.loads(text)
    except json.JSONDecodeError:
        return status, text


def api(method: str, path: str, token: str, body=None, timeout=30.0):
    return http(method, f"{BASE}{path}", body=body, token=token, timeout=timeout)


def wait_http(url: str, timeout: float, token: str | None = None,
              want_status: int = 200) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, _ = http("GET", url, token=token, timeout=5)
        if st == want_status:
            return True
        time.sleep(1.0)
    return False


def wait_ready(timeout: float = 180.0) -> bool:
    return wait_http(f"{BASE}/readyz", timeout)


def wait_docs_stable(token: str, timeout: float = 600.0) -> int:
    """Poll /api/v1/documents until `total` stops growing. Returns total."""
    deadline = time.time() + timeout
    last, stable = -1, 0
    while time.time() < deadline:
        st, v = api("GET", "/api/v1/documents?limit=1", token)
        total = v.get("total", -1) if isinstance(v, dict) else -1
        if total >= 0:
            if total == last and total > 0:
                stable += 1
                if stable >= 3:
                    return total
            else:
                stable = 0
            last = total
        time.sleep(4.0)
    return last


# ---------------------------------------------------------------- mock LLM

class MockLLM(BaseHTTPRequestHandler):
    """Tiny OpenAI-compatible endpoint: first completion requests a
    `search` tool call; once a tool result is in the message list it
    answers with plain text. Exercises the chat agent's tool-call loop
    end to end without a real provider."""

    def log_message(self, *a):  # quiet
        pass

    def _sse(self, chunks: list[dict]) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if not self.path.endswith("/chat/completions"):
            self.send_response(404)
            self.end_headers()
            return
        # stage on completed tool rounds: 0 → search, 1 → task_done
        # (the agent's explicit completion signal), ≥2 → final text.
        # Ending without task_done parks the run as awaiting_continue and
        # never persists the assistant row.
        tool_rounds = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
        base = {
            "id": "chatcmpl-drill", "object": "chat.completion.chunk",
            "created": 0, "model": body.get("model", "mock"),
        }

        def tool_call_chunk(name: str, args: str) -> dict:
            return {**base, "choices": [{"index": 0, "delta": {
                "role": "assistant",
                "tool_calls": [{"index": 0, "id": f"call_drill{tool_rounds}",
                                "type": "function",
                                "function": {"name": name, "arguments": args}}]},
                "finish_reason": None}]}

        if body.get("stream"):
            if tool_rounds == 0:
                chunks = [
                    tool_call_chunk("search", "{\"query\": \"ZXQDRILL987\", \"limit\": 3}"),
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            elif tool_rounds == 1:
                chunks = [
                    tool_call_chunk("task_done", "{\"summary\": \"Marker-Dokument gefunden und gelistet.\"}"),
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                ]
            else:
                chunks = [
                    {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Der Marker wurde gefunden."}, "finish_reason": None}]},
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {**base, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
                ]
            self._sse(chunks)
        else:
            content = "Der Marker wurde gefunden."
            payload = {"id": "chatcmpl-drill", "object": "chat.completion",
                       "created": 0, "model": body.get("model", "mock"),
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path.endswith("/models"):
            data = json.dumps({"object": "list", "data": [{"id": "mock-1", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()


def start_mock_llm() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockLLM)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    RESULTS["mock_llm_port"] = port
    return port


# ---------------------------------------------------------------- phases

def phase_preflight() -> bool:
    log("phase 0: preflight")
    for tool in ("docker", "cargo", "python3"):
        if shutil.which(tool) is None:
            return check(f"tool {tool}", False, "not on PATH")
    if os.environ.get("DRILL_SKIP_BUILD") != "1":
        t = time.time()
        r = run(["cargo", "build", "--bin", "ragnarok"])
        RESULTS["timings"]["cargo_build_s"] = round(time.time() - t, 1)
        if r.returncode != 0:
            RESULTS["errors"].append("cargo build failed:\n" + r.stderr[-3000:])
            return check("cargo build", False, r.stderr[-500:])
        check("cargo build", True, f"{RESULTS['timings']['cargo_build_s']}s")
    else:
        check("cargo build", True, "skipped (DRILL_SKIP_BUILD=1)")
    return True


def phase_deps_up(project: str) -> bool:
    log("phase 1: fresh postgres + qdrant (compose project %s)" % project)
    r = compose(project, "up", "-d", "--wait", "postgres", "qdrant")
    if r.returncode != 0:
        RESULTS["errors"].append("compose up failed:\n" + r.stderr[-2000:])
        return check("compose up", False, r.stderr[-400:])
    ok_q = wait_http(f"http://127.0.0.1:{QDRANT_REST}/healthz", 120)
    # pg has no HTTP — probe via docker exec pg_isready
    c = compose(project, "exec", "-T", "postgres", "pg_isready", "-U", "ragnarok")
    ok_p = c.returncode == 0
    return check("deps healthy", ok_q and ok_p,
                 f"qdrant={ok_q} postgres={ok_p}")


def phase_corpus(work: Path, profile: str) -> Path:
    log("phase 2: fixture corpus (corpusgen --profile %s)" % profile)
    corpus = work / "corpus"
    t = time.time()
    r = run(["cargo", "run", "-q", "-p", "ragnarok-corpusgen", "--",
             "--profile", profile, "--out", str(corpus)])
    RESULTS["timings"]["corpusgen_s"] = round(time.time() - t, 1)
    if r.returncode != 0:
        RESULTS["errors"].append("corpusgen failed:\n" + r.stderr[-2000:])
        check("corpusgen", False, r.stderr[-300:])
        return corpus
    check("corpusgen", True, r.stdout.strip().splitlines()[-1] if r.stdout else "")
    # deterministic self-check: a marker doc the battery can search for
    marker = corpus / "docs" / "ZZ-DRILL-MARKER.md"
    marker.write_text(
        f"# Drill marker\n\nThis document exists only for the fresh-install "
        f"drill. Unique token: {MARKER}.\n")
    # #67: a multi-message .mbox fixture exercises per-message splitting
    # ({file}#msg:{n} children) through the real filesystem source path.
    mbox = corpus / "docs" / "ZZ-DRILL-MBOX.mbox"
    mbox.write_text(
        "From drill-a@example.com Mon Jan  1 00:00:00 2024\r\n"
        "From: Drill Alice <drill-a@example.com>\r\n"
        "To: Drill Bob <drill-b@example.com>\r\n"
        "Subject: Drill mbox message one\r\n"
        "Message-ID: <drill-mbox-1@example.com>\r\n"
        "Date: Mon, 1 Jan 2024 00:00:00 +0000\r\n\r\n"
        f"First mbox message with unique token {MBOX_MARKER}.\r\n\r\n"
        "From drill-b@example.com Mon Jan  1 00:01:00 2024\r\n"
        "From: Drill Bob <drill-b@example.com>\r\n"
        "To: Drill Alice <drill-a@example.com>\r\n"
        "Subject: Drill mbox message two\r\n"
        "Message-ID: <drill-mbox-2@example.com>\r\n"
        "Date: Mon, 1 Jan 2024 00:01:00 +0000\r\n\r\n"
        "Second mbox message with unrelated text.\r\n")
    return corpus


def write_config(work: Path, multivec: bool) -> Path:
    cfg = work / "config.toml"
    cfg.write_text(
        '[server]\nbind = "127.0.0.1:%d"\n\n'
        '[multivec]\nenabled = %s\n' % (DAEMON_PORT, "true" if multivec else "false"))
    return cfg


def phase_daemon_up(work: Path, project: str, multivec: bool = False) -> bool:
    log("phase 3: daemon boot")
    data = work / "data"
    data.mkdir(exist_ok=True)
    cfg = write_config(work, multivec)
    env = dict(os.environ)
    env.update({
        "RAGNAROK_PG_URL": PG_URL,
        "RAGNAROK_QDRANT_URL": QDRANT_URL,
        "RAGNAROK_ADMIN_PASSWORD": ADMIN_PW,
    })
    logf = open(work / "daemon.log", "ab")
    proc = subprocess.Popen(
        [str(REPO / "target/debug/ragnarok"), "--config", str(cfg),
         "--data-dir", str(data), "--bind", f"127.0.0.1:{DAEMON_PORT}", "serve"],
        env=env, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO)
    PROCS.append(proc)
    RESULTS["daemon_pid"] = proc.pid
    t = time.time()
    ok = wait_ready(240)
    RESULTS["timings"]["boot_to_ready_s"] = round(time.time() - t, 1)
    if not ok:
        RESULTS["errors"].append("daemon never became ready; see daemon.log")
    return check("daemon readyz", ok, f"{RESULTS['timings']['boot_to_ready_s']}s")


def login() -> str | None:
    st, v = http("POST", f"{BASE}/api/v1/auth/login",
                 body={"username": "admin", "password": ADMIN_PW})
    if st == 200 and isinstance(v, dict) and v.get("token"):
        return v["token"]
    RESULTS["errors"].append(f"admin login failed: {st} {v}")
    return None


def phase_fixture_world(work: Path, corpus: Path, token: str) -> dict:
    """Build the realistic estate through the API only."""
    log("phase 4: fixture world (users/grants/filters/keys/sources/chat)")
    fx: dict = {}
    llm_port = start_mock_llm()

    # --- users ---------------------------------------------------------
    for name in ("alice", "bob"):
        st, v = api("POST", "/api/v1/admin/users", token,
                    {"username": name, "password": f"{name}-password-1", "role": "user"})
        if st not in (200, 201):
            check(f"create user {name}", False, f"{st} {v}")
            return fx
    st, users = api("GET", "/api/v1/admin/users", token)
    ids = {u["username"]: u["id"] for u in users} if isinstance(users, list) else {}
    check("users created", "alice" in ids and "bob" in ids, json.dumps(ids))
    fx["alice_id"], fx["bob_id"] = ids.get("alice"), ids.get("bob")

    # --- filters + grants ----------------------------------------------
    # alice may see ONLY the fs source; bob is denied it (sees the rest).
    st, v = api("POST", "/api/v1/filters", token, {
        "name": "drill-fs-only", "global": True,
        "expr": {"include": {"sourceName": "drill-fs"}},
    })
    fid = v.get("id") if isinstance(v, dict) else None
    check("filter created", st in (200, 201) and bool(fid), f"{st} {v}")
    fx["filter_id"] = fid
    st, v = api("PUT", f"/api/v1/admin/users/{fx['alice_id']}/grants", token,
                [[fid, "allow"]])
    check("alice grant", st in (200, 204), f"{st} {v}")
    st, v = api("PUT", f"/api/v1/admin/users/{fx['bob_id']}/grants", token,
                [[fid, "deny"]])
    check("bob deny-grant", st in (200, 204), f"{st} {v}")

    # --- api key bound to alice, scope-narrowed to the fs source -------
    st, v = api("POST", "/api/v1/apikeys", token, {
        "name": "drill-service", "user_id": fx["alice_id"],
        "scope": {"include": {"sourceName": "drill-fs"}},
    })
    fx["api_key"] = v.get("key") if isinstance(v, dict) else None
    check("api key minted", st in (200, 201) and bool(fx["api_key"]), f"{st}")

    # --- sources --------------------------------------------------------
    # fs docs (incl. the marker file), maildir corpus, and a "remote"
    # web source served by python's http.server.
    web = work / "web"
    web.mkdir(exist_ok=True)
    (web / "index.html").write_text(
        "<html><body><h1>Drill remote page</h1><p>Remote-source fixture "
        f"content mentioning {MARKER} for the verification battery.</p></body></html>")
    (web / "second.html").write_text(
        "<html><body><p>Second remote page with unrelated drill text.</p></body></html>")
    websrv = subprocess.Popen(
        [sys.executable, "-m", "http.server", "18790", "--bind", "127.0.0.1",
         "--directory", str(web)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    PROCS.append(websrv)
    time.sleep(0.5)

    sources = [
        ("drill-fs", {"type": "file_system", "path": str(corpus / "docs"),
                      "recursive": True, "watch": False}),
        ("drill-maildir", {"type": "maildir", "path": str(corpus / "maildir")}),
        ("drill-web", {"type": "web",
                       "urls": ["http://127.0.0.1:18790/index.html",
                                "http://127.0.0.1:18790/second.html"]}),
    ]
    fx["source_ids"] = {}
    for name, cfg in sources:
        st, v = api("POST", "/api/v1/sources", token, {"name": name, "config": cfg})
        sid = v.get("id") if isinstance(v, dict) else None
        fx["source_ids"][name] = sid
        check(f"source {name}", st in (200, 201) and bool(sid), f"{st} {v}")

    # --- imap_state row (no API exists; fixture realism only) ----------
    pg = compose(RESULTS["project"], "ps", "-q", "postgres").stdout.strip()
    if pg:
        r = subprocess.run(
            ["docker", "exec", pg, "psql", "-U", "ragnarok", "-d", "ragnarok", "-c",
             "INSERT INTO imap_state(mailbox, uidvalidity, last_uid, last_sync) "
             "VALUES ('INBOX', 777001, 4815162342, extract(epoch from now())::bigint) "
             "ON CONFLICT (mailbox) DO UPDATE SET last_uid=EXCLUDED.last_uid"],
            capture_output=True, text=True)
        check("imap_state seeded", r.returncode == 0, r.stderr.strip()[:200])

    # --- saved search ----------------------------------------------------
    st, v = api("POST", "/api/v1/saved-searches", token,
                {"name": "drill-marker", "request": {"query": MARKER, "limit": 5}})
    fx["saved_id"] = v.get("id") if isinstance(v, dict) else None
    check("saved search", st in (200, 201) and bool(fx["saved_id"]), f"{st} {v}")

    # --- chat: provider → mock LLM, thread, message (SSE, tool call) ----
    st, v = api("PUT", "/api/v1/chat/settings", token, {
        "baseUrl": f"http://127.0.0.1:{llm_port}/v1",
        "apiKey": "mock-key", "model": "mock-1"})
    check("chat settings", st in (200, 204), f"{st} {v}")
    st, v = api("POST", "/api/v1/chat/threads", token, {"title": "drill thread"})
    tid = v.get("id") if isinstance(v, dict) else None
    fx["thread_id"] = tid
    check("chat thread", st in (200, 201) and bool(tid), f"{st} {v}")
    if tid:
        # SSE response — read until the agent run finishes (bounded)
        st, payload = http("POST", f"{BASE}/api/v1/chat/threads/{tid}/messages",
                           body={"content": "Finde den Drill-Marker."},
                           token=token, timeout=60, raw=True)
        text = payload.decode("utf-8", "replace") if isinstance(payload, bytes) else str(payload)
        fx["chat_sse_tail"] = text[-400:]
        check("chat message accepted", st == 200 and "tool_call" in text,
              f"status={st} tool_call={'tool_call' in text}")

    # audit rows are produced by every mutation above
    st, v = api("GET", "/api/v1/audit", token)
    n = v.get("total", 0) if isinstance(v, dict) else 0
    check("audit trail", st == 200 and n > 0, f"{n} entries")
    fx["audit_entries"] = n
    return fx


def phase_ingest(token: str) -> int:
    log("phase 5: wait for ingest to settle")
    t = time.time()
    total = wait_docs_stable(token)
    RESULTS["timings"]["ingest_settle_s"] = round(time.time() - t, 1)
    RESULTS["doc_total"] = total
    check("documents ingested", total and total > 0, f"total={total}")
    return total or 0


def phase_battery(token: str, fx: dict) -> None:
    log("phase 6: verification battery")
    # health surfaces
    check("healthz", http("GET", f"{BASE}/healthz")[0] == 200)
    check("readyz", http("GET", f"{BASE}/readyz")[0] == 200)
    st, me = http("GET", f"{BASE}/api/v1/auth/me", token=token)
    check("auth/me", st == 200 and isinstance(me, dict), f"{st}")

    # scoped search: alice (allow fs) finds marker; bob (deny fs) does not
    st_la, va = http("POST", f"{BASE}/api/v1/auth/login",
                     body={"username": "alice", "password": "alice-password-1"})
    st_lb, vb = http("POST", f"{BASE}/api/v1/auth/login",
                     body={"username": "bob", "password": "bob-password-1"})
    ta = va.get("token") if isinstance(va, dict) else None
    tb = vb.get("token") if isinstance(vb, dict) else None

    def marker_hits(tok):
        """Count hits whose path is the fs marker doc — dense search always
        returns `limit` rows, so presence of the path is the real signal."""
        s, v = api("POST", "/api/v1/search", tok, {"query": MARKER, "limit": 8})
        if not isinstance(v, list):
            return -1
        return sum(1 for h in v
                   if isinstance(h, dict) and "ZZ-DRILL-MARKER" in str(h.get("path", "")))
    na, nb = marker_hits(ta) if ta else -1, marker_hits(tb) if tb else -1
    check("alice sees marker doc", na > 0, f"marker hits={na}")
    check("bob denied marker doc", nb == 0, f"marker hits={nb}")

    # api key auth (bound to alice → same scope as alice's session)
    st, v = http("GET", f"{BASE}/api/v1/documents?limit=1",
                 token=fx.get("api_key") or "")
    check("api key auth", st == 200, f"{st}")

    # documents inventory + sources
    st, v = api("GET", "/api/v1/documents?limit=1", token)
    total = v.get("total") if isinstance(v, dict) else None
    check("document inventory", st == 200 and (total or 0) > 0, f"total={total}")

    # #67: .mbox fixture split into per-message child documents
    st, v = api("POST", "/api/v1/search", token, {"query": MBOX_MARKER, "limit": 8})
    mbox_hits = [h for h in v if isinstance(h, dict)] if isinstance(v, list) else []
    check("mbox message child searchable",
          any(".mbox#msg:" in str(h.get("path", "")) for h in mbox_hits),
          f"hits={[h.get('path') for h in mbox_hits][:4]}")
    st, v = api("GET", "/api/v1/documents?q=ZZ-DRILL-MBOX&limit=10", token)
    items = v.get("items", []) if isinstance(v, dict) else []
    paths = [str(d.get("path", "")) for d in items]
    check("mbox manifest + children ingested",
          any(p.endswith(".mbox") for p in paths)
          and any(".mbox#msg:1" in p for p in paths)
          and any(".mbox#msg:2" in p for p in paths),
          f"paths={paths}")
    st, v = api("GET", "/api/v1/sources", token)
    ns = len(v) if isinstance(v, list) else (len(v.get("sources", [])) if isinstance(v, dict) else 0)
    check("sources listed", st == 200 and ns >= 3, f"{ns} sources")

    # saved search run + chat history
    if fx.get("saved_id"):
        st, v = api("POST", f"/api/v1/saved-searches/{fx['saved_id']}/run", token)
        check("saved search run", st == 200, f"{st}")
    if fx.get("thread_id"):
        # the assistant row lands at the end of the agent run — poll
        # briefly instead of racing the SSE close
        n = 0
        for _ in range(15):
            st, v = api("GET", f"/api/v1/chat/threads/{fx['thread_id']}/messages", token)
            if isinstance(v, dict):
                n = len(v.get("messages", []))
                if n >= 2:
                    break
            time.sleep(1)
        calls = v.get("toolCalls", []) if isinstance(v, dict) else []
        check("chat thread has messages", n >= 2,
              f"{n} messages, {len(calls)} tool calls")

    # staleness endpoint shape (pre-change: all zeros)
    st, v = api("GET", "/api/v1/admin/staleness", token)
    ok = st == 200 and all(k in v for k in
        ("total", "staleByEmbedder", "staleByBm25", "staleByMultivec", "staleByDedup"))
    check("staleness endpoint", ok, f"{st} total={v.get('total') if isinstance(v, dict) else '?'}")


def phase_staleness_reindex(work: Path, token: str) -> None:
    """Flip [multivec] on → restart → everything goes stale → only_stale
    reindex → clean. Exercises the R4.1 framework end to end."""
    log("phase 7: staleness → only_stale reindex")
    RESULTS["timings"].pop("reindex_stale_s", None)
    write_config(work, multivec=True)
    st, v = api("POST", "/api/v1/admin/restart", token)
    check("admin restart accepted", st in (200, 202, 204), f"{st} {v}")
    # /admin/restart re-execs; the port frees and the child rebinds.
    deadline = time.time() + 240
    while time.time() < deadline:
        st, _ = http("GET", f"{BASE}/readyz", timeout=5)
        if st == 200:
            break
        time.sleep(1.5)
    else:
        check("restart → readyz", False)
        return
    check("restart → readyz", True)
    token = login() or token  # sessions may survive; re-login to be safe

    # the daemon may still be re-binding routes right after readyz — retry
    # the staleness read a few times before believing a bad payload
    v = {}
    for _ in range(10):
        st, v = api("GET", "/api/v1/admin/staleness", token)
        if isinstance(v, dict):
            break
        time.sleep(2)
    stale_mv = v.get("staleByMultivec", -1) if isinstance(v, dict) else -1
    check("multivec flip marks docs stale", stale_mv > 0,
          f"staleByMultivec={stale_mv} total={v.get('total') if isinstance(v, dict) else v}")

    t = time.time()
    st, v = api("POST", "/api/v1/admin/reindex", token, {"onlyStale": True})
    if st not in (200, 202):
        check("only_stale reindex start", False, f"{st} {v}")
        return
    # poll job status
    while time.time() - t < 900:
        st, v = api("GET", "/api/v1/admin/reindex", token)
        if isinstance(v, dict) and v.get("running") is False:
            break
        time.sleep(3.0)
    RESULTS["timings"]["reindex_stale_s"] = round(time.time() - t, 1)
    st, v = api("GET", "/api/v1/admin/staleness", token)
    # `total` is the whole corpus size — `staleDocs` is the stale count
    remaining = v.get("staleDocs", -1) if isinstance(v, dict) else -1
    check("staleness cleared after reindex", remaining == 0,
          f"staleDocs={remaining} reindex={RESULTS['timings']['reindex_stale_s']}s")
    st, v = api("POST", "/api/v1/search", token, {"query": MARKER, "limit": 3})
    check("search works post-reindex", st == 200, f"{st}")


def phase_pg_kill(project: str, token: str) -> None:
    """Stop postgres, poke the API, restart, verify no loss/dup."""
    log("phase 8a: postgres kill mid-flight")
    st, v = api("GET", "/api/v1/documents?limit=200", token)
    ids_before = sorted(d.get("id") for d in v.get("items", [])) if isinstance(v, dict) else []
    compose(project, "stop", "postgres")
    time.sleep(2)
    # API should degrade, not corrupt: healthz may go red, process stays up
    st_h, _ = http("GET", f"{BASE}/healthz", timeout=10)
    st_r, _ = api("POST", "/api/v1/search", token, {"query": "x", "limit": 1}, timeout=15)
    log(f"  during outage: healthz={st_h} search={st_r}")
    t_rec = time.time()
    compose(project, "start", "postgres")
    deadline = time.time() + 120
    ok = False
    while time.time() < deadline:
        c = compose(project, "exec", "-T", "postgres", "pg_isready", "-U", "ragnarok")
        if c.returncode == 0 and wait_http(f"{BASE}/readyz", 10):
            ok = True
            break
        time.sleep(2)
    RESULTS["timings"]["pg_recovery_s"] = round(time.time() - t_rec, 1)
    check("postgres recovery", ok, f"{RESULTS['timings']['pg_recovery_s']}s")
    st, v = api("GET", "/api/v1/documents?limit=200", token, timeout=30)
    ids_after = sorted(d.get("id") for d in v.get("items", [])) if isinstance(v, dict) else []
    check("no doc loss/dup after pg restart",
          ids_before == ids_after and len(ids_after) == len(set(ids_after)),
          f"before={len(ids_before)} after={len(ids_after)}")


def phase_qdrant_diskfull(project: str, token: str, fx: dict) -> None:
    """Fill the tmpfs-backed qdrant storage, verify graceful failure,
    free space, verify recovery."""
    log("phase 8b: qdrant disk-full injection")
    # pick a real document to reindex as the canary
    st, v = api("GET", "/api/v1/documents?limit=5", token)
    items = v.get("items", []) if isinstance(v, dict) else []
    if not items:
        check("disk-full canary doc", False, "no documents")
        return
    doc_id = items[0].get("id")

    r = subprocess.run(
        ["docker", "compose", "-p", project, *COMPOSE_FILES, "exec", "-T", "qdrant",
         "df", "-m", "--output=avail", "/qdrant/storage"],
        capture_output=True, text=True, cwd=REPO)
    try:
        avail_mb = int(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        check("disk-full: df probe", False, r.stdout + r.stderr)
        return
    fill_mb = max(avail_mb - 64, 16)
    log(f"  filling qdrant tmpfs: {fill_mb} MiB of {avail_mb} MiB available")
    r = subprocess.run(
        ["docker", "compose", "-p", project, *COMPOSE_FILES, "exec", "-T", "qdrant",
         "dd", "if=/dev/zero", "of=/qdrant/storage/.drillfill", "bs=1M",
         f"count={fill_mb}"],
        capture_output=True, text=True, cwd=REPO, timeout=300)
    if r.returncode != 0:
        check("disk-full: fill", False, r.stderr[-300:])
        return
    # canary: document reindex must fail (or the daemon must surface the
    # outage) — what matters is it doesn't hang or corrupt silently
    st, v = api("POST", f"/api/v1/documents/{doc_id}/reindex", token, timeout=120)
    degraded = st >= 500 or (isinstance(v, dict) and v.get("error")) or st == 0
    st_h, _ = http("GET", f"{BASE}/healthz", timeout=10)
    check("disk-full: failure is surfaced", degraded or st_h != 200,
          f"reindex_status={st} healthz={st_h}")
    # free the space and confirm recovery
    subprocess.run(
        ["docker", "compose", "-p", project, *COMPOSE_FILES, "exec", "-T", "qdrant",
         "rm", "-f", "/qdrant/storage/.drillfill"],
        capture_output=True, text=True, cwd=REPO)
    time.sleep(2)
    st, v = api("POST", f"/api/v1/documents/{doc_id}/reindex", token, timeout=120)
    st_h2, _ = http("GET", f"{BASE}/healthz", timeout=10)
    ok = (st in (200, 202) or (isinstance(v, dict) and not v.get("error"))) and st_h2 == 200
    check("disk-full: recovery after cleanup", ok, f"status={st} healthz={st_h2}")


def phase_restart_idempotent(project: str, token: str, before: int) -> None:
    """Restart the daemon, rescan everything: hash dedupe must mean zero
    new documents."""
    log("phase 8c: restart idempotence")
    api("POST", "/api/v1/admin/restart", token)
    deadline = time.time() + 240
    while time.time() < deadline:
        if wait_http(f"{BASE}/readyz", 10):
            break
        time.sleep(1.5)
    else:
        check("restart idempotence: readyz", False)
        return
    token = login() or token
    st, v = api("GET", "/api/v1/sources", token)
    srcs = v if isinstance(v, list) else v.get("sources", []) if isinstance(v, dict) else []
    for s in srcs:
        sid = s.get("id")
        if sid:
            api("POST", f"/api/v1/sources/{sid}/rescan", token)
    total = wait_docs_stable(token, timeout=300)
    check("restart: no duplicate ingestion", total == before,
          f"before={before} after={total}")


def teardown(project: str, keep: bool) -> None:
    for p in PROCS:
        try:
            p.terminate()
        except Exception:
            pass
    time.sleep(1)
    for p in PROCS:
        try:
            p.kill()
        except Exception:
            pass
    # /admin/restart re-execs the daemon — the live process is no longer
    # our Popen child. Kill by the drill's unique bind port only.
    subprocess.run(
        ["pkill", "-f", f"ragnarok.*--bind 127.0.0.1:{DAEMON_PORT}"],
        capture_output=True)
    if not keep:
        compose(project, "down", "-v", "--remove-orphans")
        log("compose project %s torn down (-v)" % project)
    else:
        log("compose project %s LEFT RUNNING (--keep)" % project)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", action="store_true", help="leave containers/workdir up")
    ap.add_argument("--profile", default="small", choices=["small", "ci", "full"])
    ap.add_argument("--project", default=os.environ.get("DRILL_PROJECT", "ragnarok-drill"))
    ap.add_argument("--work", default=os.environ.get("DRILL_WORK") or None)
    args = ap.parse_args()

    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="ragnarok-drill-"))
    work.mkdir(parents=True, exist_ok=True)
    RESULTS["work_dir"] = str(work)
    RESULTS["project"] = args.project
    RESULTS["profile"] = args.profile
    log(f"work dir: {work}")

    t_all = time.time()
    try:
        if not phase_preflight():
            return finish(work, args)
        if not phase_deps_up(args.project):
            return finish(work, args)
        corpus = phase_corpus(work, args.profile)
        if not phase_daemon_up(work, args.project):
            return finish(work, args)
        token = login()
        if not token:
            return finish(work, args)
        fx = phase_fixture_world(work, corpus, token)
        RESULTS["fixture"] = {k: v for k, v in fx.items() if k != "chat_sse_tail"}
        doc_total = phase_ingest(token)
        phase_battery(token, fx)
        phase_staleness_reindex(work, token)
        phase_pg_kill(args.project, token)
        phase_qdrant_diskfull(args.project, token, fx)
        phase_restart_idempotent(args.project, token, doc_total)
    except Exception as e:  # drill must report, not traceback-vanish
        RESULTS["errors"].append(f"unhandled: {e!r}")
        import traceback; traceback.print_exc()
    finally:
        RESULTS["timings"]["total_s"] = round(time.time() - t_all, 1)
        teardown(args.project, args.keep or bool(args.work))
    return finish(work, args)


def finish(work: Path, args) -> int:
    (work / "results.json").write_text(json.dumps(RESULTS, indent=2))
    failed = [c for c in RESULTS["checks"] if not c["ok"]]
    log(f"done: {len(RESULTS['checks']) - len(failed)}/{len(RESULTS['checks'])} checks passed "
        f"in {RESULTS['timings'].get('total_s', '?')}s — results: {work}/results.json")
    if args.keep or args.work:
        log(f"work dir kept: {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
        log("work dir removed (pass --keep to inspect daemon.log/results.json)")
    return 1 if failed or RESULTS["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
