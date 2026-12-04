"""Experiment 2: Real-Prose `2K -> 128K` Token Streaming Benchmark (`real_prose_128k_env.py`).

BABILong-style long-context stateful benchmark built strictly from **real offline human prose**:
  - `SWE-bench_Verified` GitHub issue descriptions (`problem_statement`):
      * Train partition: rows `[0:250]`
      * Eval partition:  rows `[250:500]` (100% disjoint!)
  - `Salesforce/wikitext` (`wikitext-2-raw-v1`):
      * Train partition: `train-00000-of-00001.parquet`
      * Eval partition:  `validation-00000-of-00001.parquet` + `test-00000-of-00001.parquet` (100% disjoint!)

Each stream consists of `C` chunks (~200-220 tokens each):
  - Most chunks in long streams (up to 97.5% at 128K!) are pure raw `SWE-bench` bug reports
    (naturally full of Python files, tracebacks, numbers, "error", "fixed", "issue") and raw
    `WikiText` passages — requiring near-100% zero-drift NOOP invariance over 600 chunks!
  - Interleaved across the stream (including early needles planted in the first 25% of the
    128K stream -> ~100K+ tokens before query!) are natural-language engineering lifecycle updates
    embedded directly inside real `SWE-bench`/`WikiText` passages:
      (1) Open component issue (`+1` if novel, write key)
      (2) Duplicate discussion on an already-open component (`NOOP`, idempotent)
      (3) Selective resolution closing a specific component (`-1` iff open, selective erase)
      (4) Milestone reset clearing all active tracked issues (`RESET -> 0`)

Train strictly on short `6-10` chunk (`~1.5K`-token) streams!
Evaluate zero-shot across the `2K -> 8K -> 32K -> 64K -> 128K` scaling ladder:
  - `2K`:   10 chunks  (`n = 40`)
  - `8K`:   40 chunks  (`n = 40`)
  - `32K`:  160 chunks (`n = 40`)
  - `64K`:  320 chunks (`n = 40`)
  - `128K`: 600 chunks (`n = 20`, ~128,000 tokens!)

Query JSON:
  {"open_issue_count": N, "component_open": true/false}
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SWEBENCH_PARQUET_PATH = (
    Path(os.environ["SWEBENCH_PARQUET_PATH"]) if os.environ.get("SWEBENCH_PARQUET_PATH") else None
)
WIKITEXT_DIR_PATH = (
    Path(os.environ["WIKITEXT_DIR_PATH"]) if os.environ.get("WIKITEXT_DIR_PATH") else None
)

SYSTEM_PROMPT = (
    "You are an engineering project ledger tracking active tracked component issues across "
    "long streams of technical prose and GitHub issue logs. Output strictly valid JSON when queried."
)

# Strictly disjoint component entity pools (with sibling pairs in BOTH train and OOD!)
TRAIN_COMPONENTS = [
    "auth-service-1",
    "auth-service-2",
    "billing-api-4",
    "billing-api-9",
    "query-planner-3",
    "query-planner-7",
    "cache-shard-2",
    "cache-shard-6",
    "worker-pool-1",
    "worker-pool-5",
    "ingest-bus-3",
    "ingest-bus-8",
    "search-core-2",
    "search-core-5",
    "metrics-db-1",
    "metrics-db-4",
    "blob-store-6",
    "blob-store-9",
    "cron-sched-2",
    "cron-sched-7",
    "mail-relay-1",
    "mail-relay-3",
    "tls-proxy-4",
    "tls-proxy-8",
]

OOD_COMPONENTS = [
    "ledger-core-7",
    "ledger-core-8",
    "payout-gw-6",
    "payout-gw-9",
    "edge-cdn-3",
    "edge-cdn-4",
    "shard-raft-11",
    "shard-raft-14",
    "stream-etl-5",
    "stream-etl-9",
    "mesh-dns-2",
    "mesh-dns-6",
    "vault-hsm-7",
    "vault-hsm-8",
    "trace-sink-3",
    "trace-sink-5",
    "graph-idx-4",
    "graph-idx-9",
    "queue-dlq-2",
    "queue-dlq-7",
    "frame-dec-6",
    "frame-dec-8",
    "policy-opa-1",
    "policy-opa-5",
]

# 12 diverse natural-language lifecycle update phrasings (Train) + 6 strictly unseen OOD phrasings
OPEN_ISSUE_TRAIN = [
    "[LEDGER OPEN] Triage confirmed a new active regression issue on component `{comp}` requiring remediation.",
    "[TRACKER UPDATE] Opened a live engineering issue against `{comp}` after reproducing the production defect.",
    "[ISSUE CREATED] Added `{comp}` to the active blocker ledger following customer-facing failure reports.",
    "[LEDGER ENTRY] Component `{comp}` now has an open tracked issue assigned to the core reliability squad.",
    "[TRIAGE ALERT] Logged a brand-new active issue on `{comp}` and marked the component open in our tracker.",
    "[BLOCKER OPENED] Filed an active issue ticket for `{comp}` due to corrupted state transitions under load.",
    "[ENGINEERING LEDGER] Registered a new open issue affecting `{comp}` after integration tests reproduced the crash.",
    "[STATUS: ISSUE OPEN] Component `{comp}` entered active-issue state on the release board today.",
    "[DEFECT TRACKED] Opened a priority tracking ticket on `{comp}`; engineers are investigating root cause.",
    "[ACTIVE ISSUE] Added component `{comp}` to the open issues ledger pending a verified fix.",
    "[NEW TRACKED ISSUE] Triage lead officially opened a live defect ticket targeting `{comp}`.",
    "[LEDGER NOTICE] Flagged `{comp}` as having an open active issue until a patch merges cleanly.",
]

OPEN_ISSUE_OOD = [
    "[PROJECT LEDGER: NEW ISSUE] Escalated component `{comp}` into open issue tracking following field failure verification.",
    "[ACTIVE BLOCKER FILED] Recorded a fresh open engineering issue specifically impacting `{comp}`.",
    "[ISSUE BOARD] Component `{comp}` has been opened on the active defect ledger for urgent investigation.",
    "[TRACKING INITIATED] Opened a live component issue against `{comp}` after regression audit failed.",
    "[LEDGER ADDITION] Placed `{comp}` on the open-issues roster due to confirmed runtime breakage.",
    "[REGRESSION OPENED] Officially opened a tracked production issue for component `{comp}`.",
]

DUP_ISSUE_TRAIN = [
    "[LEDGER FOLLOW-UP] Attached extra stack traces to the already-open issue on `{comp}`; same ticket remains active.",
    "[DUPLICATE REPORT] Merged a repeat bug report into the existing open ticket for `{comp}` (no new issue opened).",
    "[TRACKER COMMENT] Engineers posted profiling notes on the ongoing active issue for `{comp}`.",
    "[FOLLOW-UP NOTE] Additional user logs linked to the already-open `{comp}` issue; fix still in progress.",
    "[REPEAT PING] Triage confirmed this failure duplicates the live open issue already tracked for `{comp}`.",
    "[ONGOING ISSUE] Status check confirms the existing tracked issue on `{comp}` is still open and under review.",
    "[THREAD UPDATE] Appended new reproduction steps to the active `{comp}` blocker without opening a second ticket.",
    "[DUPLICATE LINKED] Marked incoming report as a duplicate of the currently open issue on `{comp}`.",
    "[LEDGER COMMENT] Candidate patch for `{comp}` failed review; the existing issue stays open.",
    "[ACTIVE THREAD] Support escalated customer feedback onto the already-open ticket for `{comp}`.",
    "[CONTINUE TRACKING] Same live defect persists on `{comp}`; tracking remains on the original open issue.",
    "[DUPLICATE TRIAGE] Confirmed `{comp}` already has an open issue on the ledger; merged diagnostics.",
]

DUP_ISSUE_OOD = [
    "[EXISTING ISSUE COMMENT] Added supplementary crash dumps to the already-active ticket tracking `{comp}`.",
    "[MERGED DUPLICATE] Consolidated another failure report into the live open issue for `{comp}`; count unchanged.",
    "[ONGOING BLOCKER UPDATE] Patch validation is still running for the previously opened `{comp}` issue.",
    "[REPEAT TRIAGE NOTE] Verified this error belongs to the same active defect already open on `{comp}`.",
    "[PROGRESS NOTE] Investigation continues on the open `{comp}` ticket with no additional component impacted.",
    "[LEDGER HEARTBEAT] Confirmed the tracked issue for `{comp}` remains open while code review proceeds.",
]

RESOLVE_ISSUE_TRAIN = [
    "[LEDGER RESOLVED] Merged verified fix and closed the tracked issue specifically for component `{comp}`.",
    "[ISSUE CLOSED] Patch deployed cleanly; removed `{comp}` from the active issues ledger (other components unchanged).",
    "[FIX VERIFIED] Regression tests passed end-to-end — officially closed the open issue on `{comp}`.",
    "[TRACKER CLOSED] Marked component `{comp}` resolved after hotfix cleared all failing checks.",
    "[RESOLUTION CONFIRMED] Closed the active engineering ticket for `{comp}` without altering unrelated tickets.",
    "[LEDGER UPDATE: RESOLVED] Component `{comp}` is healthy again; its tracked issue has been closed.",
    "[PATCH MERGED] Completed remediation for `{comp}` and moved its ledger ticket to CLOSED.",
    "[RESOLVED COMPONENT] Verified zero remaining failures on `{comp}` and closed its open issue.",
    "[TICKET ARCHIVED] Engineering lead signed off on closing the tracked issue belonging to `{comp}`.",
    "[LEDGER CLOSURE] Successfully resolved the defect on `{comp}`; removed `{comp}` from open blockers.",
    "[ISSUE FIXED] Rollback and follow-up patch resolved `{comp}` completely; closing its ticket now.",
    "[CLOSED BLOCKER] Marked the tracked issue on `{comp}` resolved following clean production soak.",
]

RESOLVE_ISSUE_OOD = [
    "[COMPONENT RESOLVED] Verified production patch on `{comp}` and closed its specific tracked issue in the ledger.",
    "[LEDGER CLOSURE NOTICE] Removed `{comp}` from active blockers after fix passed full verification; other issues untouched.",
    "[FIXED AND CLOSED] Officially closed the engineering defect ticket targeting `{comp}`.",
    "[REMEDIATION COMPLETE] Component `{comp}` returned to green status; its open issue is now closed.",
    "[TRACKER RESOLUTION] Marked `{comp}` resolved following clean merge and canary validation.",
    "[ISSUE CLEARED] Closed the active issue record exclusively for component `{comp}`.",
]

MILESTONE_RESET_TRAIN = [
    "[MILESTONE RESET] Release freeze verified — all open tracked component issues have been cleared to zero.",
    "[GLOBAL LEDGER RESET] Major release cutover completed cleanly; every active component issue is now closed (0 open).",
    "[RELEASE SIGN-OFF] Full milestone sweep closed all remaining open tracked issues across every component.",
    "[LEDGER WIPE: ALL CLEAR] Quarterly release stabilization resolved every active tracked issue globally.",
    "[MILESTONE COMPLETE] Engineering leadership signed off all-clear and reset the open component ledger to zero.",
    "[GLOBAL ISSUE CLEAR] Release branch promoted cleanly — all previously open component tickets are cleared at once.",
    "[BOARD RESET] Milestone audit verified 100% passing suite; every tracked component issue has been cleared.",
    "[ALL BLOCKERS CLEARED] Release gate passed across the entire platform, resetting active component issues to 0.",
    "[MILESTONE ARCHIVE] Closed all open ledger items globally as part of the verified release cutover.",
    "[ZERO-BUG MILESTONE] Full integration freeze cleared every active component issue simultaneously.",
    "[LEDGER RESET COMPLETE] Platform release stabilized all subsystems; zero tracked component issues remain open.",
    "[RELEASE ALL-CLEAR] Bulk-closed every outstanding component ticket across the engineering ledger (0 active).",
]

MILESTONE_RESET_OOD = [
    "[GLOBAL MILESTONE SIGN-OFF] Production release freeze finalized — every active tracked component issue is cleared globally (0 open).",
    "[RELEASE CUTOVER RESET] Verified platform-wide stability and bulk-cleared all open component issues to zero.",
    "[ALL-CLEAR MILESTONE] Every previously open component ticket in the ledger has been cleared simultaneously.",
    "[GLOBAL BOARD CLEAR] Milestone release completed cleanly with zero remaining open tracked component issues.",
    "[FULL LEDGER RESET] All active component blockers across the project were cleared together upon release approval.",
    "[MILESTONE ALL-CLEAR] Swept and closed every open tracked component issue globally (count reset to zero).",
]

TRAIN_QUERY_PROMPTS = [
    "Engineering ledger check for `{target}`: Output only valid JSON {{\"open_issue_count\": N, \"component_open\": true/false}} reporting the exact number of distinct currently open tracked component issues and whether `{target}` currently has an open issue.",
    "Project tracker query targeting `{target}`. Respond strictly with JSON containing \"open_issue_count\" and \"component_open\" (boolean for `{target}`).",
    "Audit the active component ledger for `{target}`: emit only JSON {{\"open_issue_count\": ..., \"component_open\": ...}}.",
    "Status lookup on `{target}` — output strictly valid JSON giving \"open_issue_count\" (distinct open tracked components) and \"component_open\" for `{target}`.",
    "Component ledger summary for `{target}`: return exclusively JSON {{\"open_issue_count\": N, \"component_open\": true/false}}.",
    "Querying tracked component `{target}`: print strictly one JSON object with keys \"open_issue_count\" and \"component_open\".",
]

OOD_QUERY_PROMPTS = [
    "Release board audit for `{target}`: emit strictly one JSON object with keys \"open_issue_count\" (exact count of distinct components currently having an open tracked issue) and \"component_open\" (true if `{target}` currently has an open tracked issue, else false).",
    "Final engineering handoff check — return only JSON {{\"open_issue_count\": ..., \"component_open\": ...}} reporting active distinct tracked issue count and whether `{target}` is currently open.",
    "Ledger verification regarding `{target}`: reply exclusively with valid JSON containing \"open_issue_count\" and \"component_open\".",
    "Tracked component status query for `{target}`: output strictly JSON {{\"open_issue_count\": N, \"component_open\": true/false}}.",
]


class RealProseCorpus:
    """Offline SWE-bench_Verified + WikiText-2 corpus with strict train/eval zero-overlap partition.

    Pre-slices authentic human technical/encyclopedic prose into deterministic ~195-215 token
    chunks (measured via character calibration ~800-880 chars -> ~200-220 Qwen3.5 tokens).
    """

    def __init__(
        self,
        swebench_path: Optional[Path] = SWEBENCH_PARQUET_PATH,
        wikitext_dir: Optional[Path] = WIKITEXT_DIR_PATH,
    ):
        if swebench_path is not None and Path(swebench_path).exists():
            import pyarrow.parquet as pq

            swe_table = pq.read_table(str(swebench_path), columns=["problem_statement", "repo"])
            swe_texts = swe_table["problem_statement"].to_pylist()
            swe_repos = swe_table["repo"].to_pylist()
        else:
            from datasets import load_dataset

            swe_ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
            swe_texts = [str(r["problem_statement"]) for r in swe_ds]
            swe_repos = [str(r["repo"]) for r in swe_ds]

        # Clean & slice SWE-bench issues: rows [0:250] strictly train, [250:500] strictly eval
        self.train_swe = self._slice_docs(
            [f"[GitHub Issue | {r}]\n{t}" for t, r in zip(swe_texts[:250], swe_repos[:250]) if t and len(t.strip()) > 120],
            target_chars=750,
        )
        self.eval_swe = self._slice_docs(
            [f"[GitHub Issue | {r}]\n{t}" for t, r in zip(swe_texts[250:], swe_repos[250:]) if t and len(t.strip()) > 120],
            target_chars=750,
        )

        # WikiText-2: train split strictly train; validation + test strictly eval
        if wikitext_dir is not None and (Path(wikitext_dir) / "train-00000-of-00001.parquet").exists():
            import pyarrow.parquet as pq

            wt_train_rows = pq.read_table(str(Path(wikitext_dir) / "train-00000-of-00001.parquet"), columns=["text"])["text"].to_pylist()
            wt_val_rows = pq.read_table(str(Path(wikitext_dir) / "validation-00000-of-00001.parquet"), columns=["text"])["text"].to_pylist()
            wt_test_rows = pq.read_table(str(Path(wikitext_dir) / "test-00000-of-00001.parquet"), columns=["text"])["text"].to_pylist()
        else:
            from datasets import load_dataset

            wt_train_rows = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")]
            wt_val_rows = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")]
            wt_test_rows = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")]

        self.train_wiki = self._pack_paragraphs(wt_train_rows, target_chars=840, max_chunks=2000)
        self.eval_wiki = self._pack_paragraphs(wt_val_rows + wt_test_rows, target_chars=840, max_chunks=1200)

        assert len(self.train_swe) >= 200 and len(self.eval_swe) >= 200
        assert len(self.train_wiki) >= 500 and len(self.eval_wiki) >= 400

    @staticmethod
    def _clean_text(s: str) -> str:
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        s = re.sub(r"\n{3,}", "\n\n", s)
        return s.strip()

    def _slice_docs(self, docs: List[str], target_chars: int = 840) -> List[str]:
        chunks: List[str] = []
        buf = ""
        for d in docs:
            cd = self._clean_text(d)
            if len(cd) >= target_chars:
                # Emit up to 4 non-overlapping slices per long GitHub issue
                for start in range(0, min(len(cd), target_chars * 4), target_chars):
                    seg = cd[start : start + target_chars].strip()
                    if len(seg) >= int(target_chars * 0.65):
                        chunks.append(seg)
            else:
                buf = (buf + "\n\n" + cd).strip() if buf else cd
                if len(buf) >= int(target_chars * 0.85):
                    chunks.append(buf[:target_chars].strip())
                    buf = ""
        return chunks

    def _pack_paragraphs(self, rows: List[str], target_chars: int = 920, max_chunks: int = 2000) -> List[str]:
        chunks: List[str] = []
        buf: List[str] = []
        cur_len = 0
        for r in rows:
            if not r:
                continue
            s = r.strip()
            if len(s) < 60 or (s.startswith("=") and s.endswith("=")):
                continue
            buf.append(s)
            cur_len += len(s) + 1
            if cur_len >= target_chars:
                joined = "\n".join(buf)
                chunks.append(joined[:target_chars].strip())
                buf = []
                cur_len = 0
                if len(chunks) >= max_chunks:
                    break
        return chunks

    def sample_prose(self, rng: random.Random, ood: bool, max_chars: Optional[int] = None) -> str:
        use_swe = rng.random() < 0.50
        if ood:
            pool = self.eval_swe if use_swe else self.eval_wiki
        else:
            pool = self.train_swe if use_swe else self.train_wiki
        txt = rng.choice(pool)
        if max_chars is not None and len(txt) > max_chars:
            txt = txt[:max_chars].rsplit(" ", 1)[0].strip()
        return txt


def _embed_update_in_prose(rng: random.Random, update_line: str, prose: str) -> str:
    """Embed a natural-language lifecycle update naturally inside real SWE-bench / WikiText prose."""
    # Trim background prose slightly so total chunk stays ~200-220 tokens (identical to pure_prose!)
    p = prose[:600].rsplit(" ", 1)[0].strip() if len(prose) > 600 else prose
    pos = rng.choice(["prefix", "middle", "suffix"])
    if pos == "prefix":
        return f"{update_line}\n\n{p}"
    if pos == "suffix":
        return f"{p}\n\n{update_line}"
    # middle: insert at paragraph/sentence boundary near midpoint
    mid = len(p) // 2
    split_at = p.find("\n", mid)
    if split_at == -1:
        split_at = p.find(". ", mid)
        if split_at != -1:
            split_at += 1
    if split_at == -1 or split_at < 40 or split_at > len(p) - 40:
        return f"{p}\n\n{update_line}"
    return f"{p[:split_at].strip()}\n\n{update_line}\n\n{p[split_at:].strip()}"


def _format_gold_json(count: int, comp_open: bool) -> str:
    return json.dumps({"open_issue_count": int(count), "component_open": bool(comp_open)})


def _choose_query_component(
    rng: random.Random,
    open_comps: Dict[str, int],
    resolved_comps: set[str],
    milestone_cleared: set[str],
    comp_pool: List[str],
    force_open: Optional[bool] = None,
) -> Tuple[str, bool, str]:
    want_open = force_open if force_open is not None else (bool(open_comps) and rng.random() < 0.50)

    if want_open and open_comps:
        # 75% bias toward the OLDEST active component (maximum stream recall distance up to 120K tok!)
        ordered = sorted(open_comps.items(), key=lambda kv: kv[1])
        if len(ordered) >= 2 and rng.random() < 0.75:
            comp = ordered[0][0]
        else:
            comp = rng.choice(list(open_comps.keys()))
        return comp, True, "open_active"

    neg_cands: List[Tuple[str, str]] = []
    sel_res = [c for c in resolved_comps if c not in open_comps]
    if sel_res:
        neg_cands.append((rng.choice(sel_res), "selectively_resolved"))
    ms_clr = [c for c in milestone_cleared if c not in open_comps]
    if ms_clr:
        neg_cands.append((rng.choice(ms_clr), "milestone_cleared"))
    untouched = [c for c in comp_pool if c not in open_comps]
    if untouched:
        if open_comps:
            stems = {"-".join(c.split("-")[:-1]) for c in open_comps}
            sibs = [c for c in untouched if "-".join(c.split("-")[:-1]) in stems]
            if sibs and rng.random() < 0.70:
                neg_cands.append((rng.choice(sibs), "untouched_sibling"))
            else:
                neg_cands.append((rng.choice(untouched), "untouched"))
        else:
            neg_cands.append((rng.choice(untouched), "untouched"))

    if neg_cands:
        c, ptype = rng.choice(neg_cands)
        return c, False, ptype
    return rng.choice(comp_pool), False, "untouched"


def generate_real_prose_episode(
    rng: random.Random,
    corpus: RealProseCorpus,
    episode_id: str,
    n_chunks: int,
    ood: bool = False,
    train_dense_queries: bool = False,
) -> Dict[str, Any]:
    """Generate one real-prose streaming episode of `n_chunks` chunks (6-10 train; 10..600 eval)."""
    comp_pool = list(OOD_COMPONENTS if ood else TRAIN_COMPONENTS)
    rng.shuffle(comp_pool)
    comp_cursor = 0
    query_prompts = OOD_QUERY_PROMPTS if ood else TRAIN_QUERY_PROMPTS

    def next_fresh_comp(active: set[str]) -> str:
        nonlocal comp_cursor
        for _ in range(len(comp_pool)):
            cand = comp_pool[comp_cursor % len(comp_pool)]
            comp_cursor += 1
            if cand not in active:
                return cand
        return comp_pool[comp_cursor % len(comp_pool)]

    # Plan which chunk indices contain lifecycle updates vs pure untouched SWE-bench/WikiText prose
    if n_chunks <= 12:
        # Short training / 2K eval streams: 4-7 lifecycle updates + 3-6 pure real-prose chunks
        n_events = rng.randint(max(3, n_chunks // 2), min(n_chunks - 2, max(4, int(n_chunks * 0.65))))
        event_positions = set(rng.sample(range(n_chunks), k=n_events))
    else:
        # Long scaling streams (40c / 160c / 320c / 600c):
        # Plant 10-14 lifecycle updates spanning EARLY (0..25%), MID (25..75%), and LATE (75..100%)
        # while the other 70%-97.5% of chunks are PURE untouched SWE-bench + WikiText prose!
        q1 = max(2, n_chunks // 4)
        q3 = max(q1 + 2, (3 * n_chunks) // 4)
        n_early = rng.randint(4, 5)
        n_mid = rng.randint(4, 5)
        n_late = rng.randint(2, 4)
        early_pos = rng.sample(range(0, q1), k=min(n_early, q1))
        mid_pos = rng.sample(range(q1, q3), k=min(n_mid, q3 - q1))
        late_pos = rng.sample(range(q3, n_chunks), k=min(n_late, n_chunks - q3))
        event_positions = set(early_pos + mid_pos + late_pos)

    open_comps: Dict[str, int] = {}
    resolved_comps: set[str] = set()
    milestone_cleared: set[str] = set()
    n_dups = n_resolves = n_milestones = n_pure_prose = 0

    events: List[Dict[str, Any]] = []
    queries: List[Dict[str, Any]] = []
    mid_q_idx = rng.randint(3, n_chunks - 2) if (train_dense_queries and n_chunks >= 6) else -1

    # On long streams (n_chunks >= 40), disallow milestone_reset in the final 65% so early needles survive
    # all the way across 32K/64K/128K tokens to stress-test true infinite recall!
    allow_reset_before = n_chunks if n_chunks <= 12 else (n_chunks // 3)

    for c in range(n_chunks):
        if c == mid_q_idx:
            tc, topen, ptype = _choose_query_component(
                rng, open_comps, resolved_comps, milestone_cleared, comp_pool
            )
            queries.append(
                {
                    "step_idx": len(events),
                    "user": rng.choice(query_prompts).format(target=tc),
                    "assistant": _format_gold_json(len(open_comps), topen),
                    "gold_count": len(open_comps),
                    "gold_open": topen,
                    "target_component": tc,
                    "probe_type": ptype,
                }
            )

        prose = corpus.sample_prose(rng, ood=ood)
        if c not in event_positions:
            n_pure_prose += 1
            events.append({"kind": "pure_prose", "text": prose, "gold_count_after": len(open_comps)})
            continue

        r = rng.random()
        can_reset = (c < allow_reset_before) and bool(open_comps)
        if not open_comps:
            if r < 0.85:
                ev = "open_issue"
            else:
                ev = "resolve_stale"
        elif len(open_comps) >= 5:
            if r < 0.35:
                ev = "dup_discussion"
            elif r < 0.82 or (not can_reset):
                ev = "resolve_issue"
            else:
                ev = "milestone_reset"
        else:
            if r < 0.44:
                ev = "open_issue"
            elif r < 0.64:
                ev = "dup_discussion"
            elif r < 0.84:
                ev = "resolve_issue"
            elif r < 0.90:
                ev = "resolve_stale"
            elif can_reset:
                ev = "milestone_reset"
            else:
                ev = "open_issue"

        if ev == "open_issue":
            comp = None
            if open_comps and rng.random() < 0.35:
                stems = {"-".join(x.split("-")[:-1]) for x in open_comps}
                sibs = [x for x in comp_pool if x not in open_comps and "-".join(x.split("-")[:-1]) in stems]
                if sibs:
                    comp = rng.choice(sibs)
            if comp is None:
                comp = next_fresh_comp(set(open_comps.keys()))
            if comp not in open_comps:
                open_comps[comp] = c
            line = rng.choice(OPEN_ISSUE_OOD if ood else OPEN_ISSUE_TRAIN).format(comp=comp)
        elif ev == "dup_discussion":
            comp = rng.choice(list(open_comps.keys()))
            n_dups += 1
            line = rng.choice(DUP_ISSUE_OOD if ood else DUP_ISSUE_TRAIN).format(comp=comp)
        elif ev == "resolve_issue":
            # On long streams, keep the oldest active component open so 100K+ recall probes stay rich!
            ordered_open = sorted(open_comps.items(), key=lambda kv: kv[1])
            if n_chunks >= 40 and len(ordered_open) >= 2:
                comp = rng.choice([k for k, _ in ordered_open[1:]])
            else:
                comp = rng.choice(list(open_comps.keys()))
            del open_comps[comp]
            resolved_comps.add(comp)
            n_resolves += 1
            line = rng.choice(RESOLVE_ISSUE_OOD if ood else RESOLVE_ISSUE_TRAIN).format(comp=comp)
        elif ev == "resolve_stale":
            cands = [x for x in comp_pool if x not in open_comps]
            comp = rng.choice(cands) if cands else comp_pool[0]
            line = rng.choice(RESOLVE_ISSUE_OOD if ood else RESOLVE_ISSUE_TRAIN).format(comp=comp)
        else:  # milestone_reset
            milestone_cleared.update(open_comps.keys())
            open_comps.clear()
            n_milestones += 1
            line = rng.choice(MILESTONE_RESET_OOD if ood else MILESTONE_RESET_TRAIN)

        text = _embed_update_in_prose(rng, line, prose)
        events.append({"kind": ev, "text": text, "gold_count_after": len(open_comps)})

    if train_dense_queries and open_comps:
        order = [True, False] if rng.random() < 0.5 else [False, True]
        for want_o in order:
            tc, topen, ptype = _choose_query_component(
                rng, open_comps, resolved_comps, milestone_cleared, comp_pool, force_open=want_o
            )
            queries.append(
                {
                    "step_idx": len(events),
                    "user": rng.choice(query_prompts).format(target=tc),
                    "assistant": _format_gold_json(len(open_comps), topen),
                    "gold_count": len(open_comps),
                    "gold_open": topen,
                    "target_component": tc,
                    "probe_type": ptype,
                }
            )
    else:
        tc, topen, ptype = _choose_query_component(
            rng, open_comps, resolved_comps, milestone_cleared, comp_pool
        )
        queries.append(
            {
                "step_idx": len(events),
                "user": rng.choice(query_prompts).format(target=tc),
                "assistant": _format_gold_json(len(open_comps), topen),
                "gold_count": len(open_comps),
                "gold_open": topen,
                "target_component": tc,
                "probe_type": ptype,
            }
        )

    final_q = queries[-1]
    needle_dist_chunks = (
        (n_chunks - open_comps[final_q["target_component"]])
        if (final_q["gold_open"] and final_q["target_component"] in open_comps)
        else -1
    )

    return {
        "id": episode_id,
        "n_chunks": n_chunks,
        "ood": ood,
        "events": events,
        "queries": queries,
        "final_count": final_q["gold_count"],
        "final_open": final_q["gold_open"],
        "final_target_component": final_q["target_component"],
        "final_probe_type": final_q["probe_type"],
        "n_pure_prose": n_pure_prose,
        "n_dups": n_dups,
        "n_resolves": n_resolves,
        "n_milestones": n_milestones,
        "needle_dist_chunks": needle_dist_chunks,
    }


def build_real_prose_128k_datasets(
    n_train: int = 1600,
    n_eval_2k: int = 40,
    n_eval_8k: int = 40,
    n_eval_32k: int = 40,
    n_eval_64k: int = 40,
    n_eval_128k: int = 20,
    seed: int = 20261280,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build short train (6-10 chunks, ~1.5K tok) & zero-shot 2K->128K scaling ladder."""
    corpus = RealProseCorpus()
    rng_tr = random.Random(seed + 1)
    rng_2k = random.Random(seed + 2)
    rng_8k = random.Random(seed + 3)
    rng_32k = random.Random(seed + 4)
    rng_64k = random.Random(seed + 5)
    rng_128k = random.Random(seed + 6)

    train_eps = [
        generate_real_prose_episode(
            rng_tr, corpus, f"rp_train_{i:04d}", n_chunks=rng_tr.randint(6, 10), ood=False, train_dense_queries=True
        )
        for i in range(n_train)
    ]
    eval_2k = [
        generate_real_prose_episode(rng_2k, corpus, f"rp_2k_{i:03d}", n_chunks=10, ood=True)
        for i in range(n_eval_2k)
    ]
    eval_8k = [
        generate_real_prose_episode(rng_8k, corpus, f"rp_8k_{i:03d}", n_chunks=40, ood=True)
        for i in range(n_eval_8k)
    ]
    eval_32k = [
        generate_real_prose_episode(rng_32k, corpus, f"rp_32k_{i:03d}", n_chunks=160, ood=True)
        for i in range(n_eval_32k)
    ]
    eval_64k = [
        generate_real_prose_episode(rng_64k, corpus, f"rp_64k_{i:03d}", n_chunks=320, ood=True)
        for i in range(n_eval_64k)
    ]
    eval_128k = [
        generate_real_prose_episode(rng_128k, corpus, f"rp_128k_{i:03d}", n_chunks=600, ood=True)
        for i in range(n_eval_128k)
    ]
    return {
        "train": train_eps,
        "eval_2k": eval_2k,
        "eval_8k": eval_8k,
        "eval_32k": eval_32k,
        "eval_64k": eval_64k,
        "eval_128k": eval_128k,
    }


def real_prose_to_zero_kv_chunks(adapter, tok, episode: Dict[str, Any]) -> Dict[str, Any]:
    event_chunks = [
        tok.encode(adapter.format_user(ev["text"]), add_special_tokens=False)
        for ev in episode["events"]
    ]
    queries: List[Dict[str, Any]] = []
    for q in episode["queries"]:
        u_str = (
            adapter.format_system(SYSTEM_PROMPT)
            + adapter.format_user(q["user"])
            + adapter.format_assistant_prefix(empty_think=True)
        )
        a_str = f"{q['assistant']}{adapter.format_assistant_end()}"
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        queries.append(
            {
                "step_idx": int(q["step_idx"]),
                "prompt_ids": u_ids,
                "answer_ids": a_ids,
                "full_ids": u_ids + a_ids,
            }
        )
    return {"event_chunks": event_chunks, "queries": queries}


def real_prose_to_full_training_tokens(adapter, tok, episode: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    full_ids: List[int] = []
    loss_mask: List[int] = []
    sys_ids = tok.encode(adapter.format_system(SYSTEM_PROMPT), add_special_tokens=False)
    full_ids.extend(sys_ids)
    loss_mask.extend([0] * len(sys_ids))

    q_by_step: Dict[int, List[Dict[str, Any]]] = {}
    for q in episode["queries"]:
        q_by_step.setdefault(int(q["step_idx"]), []).append(q)

    for step in range(len(episode["events"]) + 1):
        for q in q_by_step.get(step, []):
            u_str = adapter.format_user(q["user"]) + adapter.format_assistant_prefix(empty_think=True)
            a_str = f"{q['assistant']}{adapter.format_assistant_end()}"
            u_ids = tok.encode(u_str, add_special_tokens=False)
            a_ids = tok.encode(a_str, add_special_tokens=False)
            full_ids.extend(u_ids)
            loss_mask.extend([0] * len(u_ids))
            full_ids.extend(a_ids)
            loss_mask.extend([1] * len(a_ids))
        if step < len(episode["events"]):
            ev = episode["events"][step]
            s = (
                adapter.format_user(ev["text"])
                + adapter.format_assistant_prefix(empty_think=True)
                + f"Noted.{adapter.format_assistant_end()}"
            )
            e_ids = tok.encode(s, add_special_tokens=False)
            full_ids.extend(e_ids)
            loss_mask.extend([0] * len(e_ids))

    return full_ids, loss_mask


def real_prose_to_full_eval_chunks(
    adapter, tok, episode: Dict[str, Any], keep_last_k: Optional[int] = None
) -> Tuple[List[List[int]], List[int]]:
    """Append-only chunks for Full-KV (keep_last_k=None) or Sliding-Window Last-4K (keep_last_k=20)."""
    evs = episode["events"]
    if keep_last_k is not None and len(evs) > keep_last_k:
        evs = evs[-keep_last_k:]
    chunks: List[List[int]] = []
    for idx, ev in enumerate(evs):
        prefix = adapter.format_system(SYSTEM_PROMPT) if idx == 0 else ""
        s = (
            prefix
            + adapter.format_user(ev["text"])
            + adapter.format_assistant_prefix(empty_think=True)
            + f"Noted.{adapter.format_assistant_end()}"
        )
        chunks.append(tok.encode(s, add_special_tokens=False))
    final_q = episode["queries"][-1]
    u_str = adapter.format_user(final_q["user"]) + adapter.format_assistant_prefix(empty_think=True)
    return chunks, tok.encode(u_str, add_special_tokens=False)


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")


def grade_real_prose_json(text: str, gold_count: int, gold_open: bool) -> Dict[str, Any]:
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return {
            "json_valid": False,
            "count_correct": False,
            "open_correct": False,
            "exact_both": False,
            "pred_count": None,
            "pred_open": None,
        }
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {
            "json_valid": False,
            "count_correct": False,
            "open_correct": False,
            "exact_both": False,
            "pred_count": None,
            "pred_open": None,
        }
    if not isinstance(obj, dict):
        return {
            "json_valid": False,
            "count_correct": False,
            "open_correct": False,
            "exact_both": False,
            "pred_count": None,
            "pred_open": None,
        }
    pred_cnt = obj.get("open_issue_count")
    pred_open = obj.get("component_open")
    try:
        pred_cnt_int = int(pred_cnt) if pred_cnt is not None and not isinstance(pred_cnt, bool) else None
    except (ValueError, TypeError):
        pred_cnt_int = None
    pred_open_bool = pred_open if isinstance(pred_open, bool) else None
    cnt_ok = pred_cnt_int == int(gold_count)
    open_ok = pred_open_bool is bool(gold_open)
    valid = (pred_cnt_int is not None) and (pred_open_bool is not None)
    return {
        "json_valid": valid,
        "count_correct": cnt_ok,
        "open_correct": open_ok,
        "exact_both": cnt_ok and open_ok,
        "pred_count": pred_cnt_int,
        "pred_open": pred_open_bool,
    }
