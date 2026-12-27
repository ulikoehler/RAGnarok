#!/usr/bin/env python3
"""Lightweight documentation/assets consistency checks (#68).

Guards the canonical docs against known stale claims that have been
corrected repeatedly during the redesign audits, and checks that the
committed Angular bundle reflects the frontend source (the dedup chip
marker must be present in the built main chunk).

Usage: scripts/check-docs-consistency.py   (exit 0 = consistent)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
errors: list[str] = []


def read(rel: str) -> str:
    p = REPO / rel
    if not p.is_file():
        errors.append(f"missing file: {rel}")
        return ""
    return p.read_text(encoding="utf-8", errors="replace")


def require(rel: str, needle: str, why: str) -> None:
    if needle not in read(rel):
        errors.append(f"{rel}: expected {needle!r} ({why})")


def forbid(rel: str, needle: str, why: str) -> None:
    if needle in read(rel):
        errors.append(f"{rel}: stale claim {needle!r} ({why})")


def main() -> int:
    # AGENTS.md — remote multivec + native token rows + recovery/locks
    forbid("AGENTS.md", "`colbert` comes from a local", "remote has no local ColBERT fallback")
    forbid("AGENTS.md", "HashingEmbedder so hybrid RRF", "remote + multivec is refused")
    require("AGENTS.md", "native hidden width", "ONNX token rows are native-dim (#60)")
    require("AGENTS.md", "reset-index-locks", "executable lock recovery (#65)")
    require("AGENTS.md", "dedup.fp", "dedup policy fingerprint (#66)")
    require("AGENTS.md", "lex_text", "BM25 lexical input persistence (#62)")

    # SERIES.md — R3 verified/closed, #60 native rows correction
    forbid("docs/redesign/closeouts/SERIES.md", "SHIPPED THROUGH R3.5, OPEN", "R3 closeout landed")
    forbid("docs/redesign/closeouts/SERIES.md", "R3.6) and epic closeout (R3.7) are still open", "R3.6/R3.7 landed")
    forbid("docs/redesign/closeouts/SERIES.md", "FIXED** — turbo4 product quantization", "strided resampling was not fixed by turbo4")
    require("docs/redesign/closeouts/SERIES.md", "native hidden-dim", "native token rows (#60)")
    require("docs/redesign/closeouts/SERIES.md", "R3-dedup-measurements.md", "R3 verification committed")
    require("docs/redesign/closeouts/SERIES.md", "**CLOSED** — #28–#32", "R3 bookkeeping closed")

    # breaking-changes.md — fusion=server rejected, new recovery/stamps
    forbid("docs/redesign/breaking-changes.md", "`fusion = \"server\"` | added option", "fusion=server is rejected")
    require("docs/redesign/breaking-changes.md", "`fusion = \"server\"` | **rejected**", "fusion=server rejected")
    require("docs/redesign/breaking-changes.md", "reset-index-locks", "lock recovery documented")
    require("docs/redesign/breaking-changes.md", "native hidden-dim", "token-row representation change documented")

    # deployment.md — executable recovery + native token width
    require("docs/deployment.md", "reset-index-locks", "lock recovery runbook")
    require("docs/deployment.md", "native token width", "multivec schema native dim")
    forbid("docs/deployment.md", "multivector to\nthe chunks collection (128d rows", "stale 128d schema claim")
    # #68 second pass: dedup masking is per-chunk-partial, claims and
    # refs have different commit timing — both were previously
    # overstated as absolute invariants.
    forbid(
        "docs/deployment.md",
        "the\nchunk produces no vector points on any channel",
        "only fully-deduped chunks skip all vector channels",
    )
    require(
        "docs/deployment.md",
        "partially masked chunks still write all channels",
        "partial-mask vector behavior documented",
    )
    forbid(
        "docs/deployment.md",
        "Registry claims/refs commit in the same transaction",
        "claims commit pre-embedding in their own transaction",
    )
    require("docs/deployment.md", "claim_dedup", "claim/commit split documented")

    # ADR-1 — spike quarantined, env redirection removed
    require("docs/redesign/ADR-1-bm25-implementation.md", "Quarantine note (#70)", "spike quarantine note")
    forbid("docs/redesign/ADR-1-bm25-implementation.md", "retained behind\n`RAGNAROK_SPIKE_BM25`", "spike no longer wired")

    # R2 closeout — correction note for strided resampling
    require("docs/redesign/closeouts/R2-multivec.md", "#60 correction", "R2 closeout wording corrected")
    require("docs/redesign/closeouts/R2-multivec.md", "native hidden-dim", "R2 closeout native rows")
    # #68 second pass: shipped default is enabled=false; the 72 B/row
    # storage figure is the synthetic 128d width only.
    forbid(
        "docs/redesign/closeouts/R2-multivec.md",
        "Recommended production config: the shipped defaults** —\n  `enabled=true`",
        "shipped default is enabled=false — opt-in is deliberate",
    )
    require(
        "docs/redesign/closeouts/R2-multivec.md",
        "shipped default is `enabled = false`",
        "default-off multivec documented",
    )
    require(
        "docs/redesign/closeouts/R2-multivec.md",
        "Width caveat",
        "hashing-128d storage figures qualified vs native ONNX width",
    )
    require(
        "docs/redesign/closeouts/R2-multivec.md",
        "520 B/row",
        "native-width per-row cost cited",
    )

    # SERIES.md — turbo4 per-row cost must be width-qualified
    forbid(
        "docs/redesign/closeouts/SERIES.md",
        "turbo4-quantized (~72 B/row vs ~512 B/row fp32-128d); dense already int8",
        "72 B/row is synthetic-128d only — qualify vs native ONNX width",
    )
    require(
        "docs/redesign/closeouts/SERIES.md",
        "synthetic hashing 128d",
        "SERIES row 4 width qualification present",
    )

    # breaking-changes.md — pre-v6 dedup carriers need an explicit
    # stale/reindex path, not "no action"
    require(
        "docs/redesign/breaking-changes.md",
        "Operator action for deduped content",
        "lex_text migration path spelled out (#62/#68)",
    )
    require(
        "docs/redesign/breaking-changes.md",
        "lex_input_v",
        "pre-v6 carrier stamp documented",
    )

    # #67 verification doc + mbox drill fixture exist
    require(
        "docs/redesign/verification/R67-verification-gaps.md",
        "# Verification gap closure (#67)",
        "verification gap report committed",
    )
    forbid(
        "docs/redesign/verification/R67-verification-gaps.md",
        "__ONNX_RESULTS__",
        "ONNX measurement results filled in",
    )
    if not (REPO / "docs/redesign/verification/r67-onnx-bge-m3-int8-multivec.json").is_file():
        errors.append(
            "docs/redesign/verification/r67-onnx-bge-m3-int8-multivec.json: "
            "ONNX measurement artifact missing"
        )
    require(
        "scripts/fresh-install-drill.py",
        "ZZ-DRILL-MBOX.mbox",
        "fresh-install drill includes .mbox fixture (#67)",
    )
    # #67 second pass: the chunk-level dedup audit must stay exact —
    # token-fidelity + line-level mask checks, not edge-token probes.
    require(
        "crates/ragnarok-corpusgen/tests/dedup_chunk_audit.rs",
        "fidelity_mismatch",
        "chunk embed token-exactness check present (#67)",
    )
    forbid(
        "crates/ragnarok-corpusgen/tests/dedup_chunk_audit.rs",
        "embed_tokens.contains(first)",
        "first/last-token probe replaced by exact checks (#67)",
    )

    # Production spike module must not exist; quarantined copy must.
    if (REPO / "crates/ragnarok-store/src/spike.rs").exists():
        errors.append("crates/ragnarok-store/src/spike.rs: spike must stay out of production (#70)")
    if not (REPO / "spikes/r1.1-bm25-flavor/spike.rs").is_file():
        errors.append("spikes/r1.1-bm25-flavor/spike.rs: quarantined spike missing")

    # UI assets must be rebuilt from frontend source (dedup chip marker).
    src = read("crates/ragnarok-ui/frontend/src/app/documents.component.ts")
    if "dedup.deduped" in src:
        assets = sorted((REPO / "crates/ragnarok-ui/assets").glob("main-*.js"))
        if not assets:
            errors.append("crates/ragnarok-ui/assets/main-*.js: missing built bundle")
        elif not any("dedup.deduped" in p.read_text(encoding="utf-8", errors="replace") for p in assets):
            errors.append(
                "crates/ragnarok-ui/assets/main-*.js: stale bundle — run `npx ng build` "
                "in crates/ragnarok-ui/frontend"
            )

    if errors:
        for e in errors:
            print(f"docs-consistency: {e}", file=sys.stderr)
        return 1
    print("docs-consistency: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
