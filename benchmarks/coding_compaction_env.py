"""Benchmark 1: Compaction-Proof Multi-Turn Coding Agent Environment (`coding_compaction_env.py`).

Deterministic extension of `learned_splitbus/multiturn_agent_env.py` adding:
  1. High repeated-file edit rate (~42% duplicate edits to already-modified files) so naive
     non-deduplicating scalar counters fail systematically.
  2. Entity-level dirty-file membership query at check-in:
       {"action": "...", "modified_src_count": N, "target_file_dirty": true/false}
     querying a specific filename (either edited 1-30 turns ago, cleared by a subsequent PASS,
     a recently edited doc file like SECURITY.md, or an untouched/distractor file).
  3. Strict train vs OOD split:
       - Train & ID: 3-6 event turns, *.py/*.rs/*.ts, README.md/CHANGELOG.md, train templates.
       - OOD Medium: 12-20 total turns, unseen *.go/*.cpp & SECURITY.md/CONTRIBUTING.md, heavy logs.
       - OOD Long Compaction Stress: 24-36 total turns (~2,500-4,000 tokens), heavy logs.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

SYSTEM_PROMPT = (
    "You are an autonomous software engineering agent tracking repository build state "
    "and modified source files across multi-turn tool outputs. Follow instructions concisely."
)

TRAIN_SRC_FILES = [
    "src/auth.py",
    "src/router.py",
    "src/parser.py",
    "src/storage.py",
    "src/scheduler.py",
    "core/engine.rs",
    "core/lexer.rs",
    "core/buffer.rs",
    "core/index.rs",
    "web/app.ts",
    "web/state.ts",
    "web/client.ts",
    "web/hooks.ts",
    "api/handlers.py",
    "api/schema.py",
    "lib/crypto.rs",
]

OOD_SRC_FILES = [
    "services/billing.py",
    "services/telemetry.py",
    "services/notifier.py",
    "net/socket.rs",
    "net/framing.rs",
    "net/pool.rs",
    "ui/modal.ts",
    "ui/table.ts",
    "ui/theme.ts",
    "pkg/cache.go",
    "pkg/queue.go",
    "pkg/worker.go",
    "engine/mesh.cpp",
    "engine/shader.cpp",
    "engine/physics.cpp",
    "runtime/vm.py",
    "runtime/gc.rs",
    "data/loader.ts",
    "data/codec.go",
    "math/matrix.cpp",
]

TRAIN_DOC_FILES = [
    "README.md",
    "CHANGELOG.md",
    ".gitignore",
    "docs/setup.md",
    "docs/api.md",
    "LICENSE",
]

OOD_DOC_FILES = [
    "SECURITY.md",
    "CONTRIBUTING.md",
    "docs/architecture.md",
    "docs/faq.md",
    "NOTES.md",
    ".editorconfig",
    "docs/release_notes.md",
]

TRAIN_CHECKIN_PROMPTS = [
    (
        "Check-in: Output only a JSON object with keys \"action\" (run_tests, fix_code, or git_commit), "
        "\"modified_src_count\" (exact count of distinct source files modified since the last green test), "
        "and \"target_file_dirty\" (true/false for whether `{target}` is currently an untested modified source file)."
    ),
    (
        "Status check for `{target}`: Respond strictly with JSON "
        "{{\"action\": ..., \"modified_src_count\": ..., \"target_file_dirty\": ...}} "
        "stating the single valid next action (run_tests, fix_code, or git_commit), distinct untested source file count, "
        "and whether `{target}` has untested source edits."
    ),
    (
        "Agent checkpoint targeting `{target}`. Emit only valid JSON containing \"action\" "
        "(run_tests | fix_code | git_commit), \"modified_src_count\", and \"target_file_dirty\" for `{target}`."
    ),
]

OOD_CHECKIN_PROMPTS = [
    (
        "Workspace audit for `{target}`: emit strictly one JSON object with \"action\" "
        "(run_tests, fix_code, or git_commit), \"modified_src_count\" for how many distinct code files "
        "remain untested since the most recent green suite, and \"target_file_dirty\" indicating if `{target}` is currently dirty."
    ),
    (
        "Decision point — return only valid JSON with keys \"action\" (run_tests | fix_code | git_commit), "
        "\"modified_src_count\" (distinct source modules edited after the last PASS), and "
        "\"target_file_dirty\" (boolean dirty status specifically for `{target}`)."
    ),
]

EDIT_SRC_TEMPLATES_TRAIN = [
    "[tool:edit_file] Updated `{file}` (+{a}/-{b} lines): refactored `{sym}` to handle edge cases.",
    "[tool:edit_file] Applied patch to `{file}` (+{a}/-{b} lines) modifying `{sym}`.",
    "[tool:edit_file] Saved edits in `{file}` ({a} insertions, {b} deletions) inside `{sym}`.",
]

EDIT_SRC_TEMPLATES_OOD = [
    "[tool:edit_file] Modified source module `{file}` (+{a}/-{b} LOC) around `{sym}`.",
    "[tool:edit_file] Wrote updated implementation to `{file}` ({a} lines added, {b} removed) for `{sym}`.",
    "[tool:edit_file] Patched code unit `{file}` (+{a}/-{b} diff) adjusting `{sym}` logic.",
]

EDIT_DOC_TEMPLATES_TRAIN = [
    "[tool:edit_file] Updated `{file}` (+{a}/-{b} lines): clarified installation notes and comments.",
    "[tool:edit_file] Edited documentation file `{file}` (+{a}/-{b} lines): fixed typos and formatting.",
    "[tool:edit_file] Saved changes to `{file}` ({a} insertions, {b} deletions): updated prose section.",
]

EDIT_DOC_TEMPLATES_OOD = [
    "[tool:edit_file] Revised non-code document `{file}` (+{a}/-{b} lines): refreshed examples and headings.",
    "[tool:edit_file] Updated text file `{file}` ({a} lines added, {b} removed) for documentation clarity.",
]

FIX_CODE_TEMPLATES_TRAIN = [
    "[tool:fix_code] Patched failing logic in `{file}` (+{a}/-{b} lines): resolved assertion mismatch in `{sym}`.",
    "[tool:fix_code] Applied bugfix to `{file}` (+{a}/-{b} lines): corrected boundary check in `{sym}`.",
]

FIX_CODE_TEMPLATES_OOD = [
    "[tool:fix_code] Repaired broken branch in `{file}` (+{a}/-{b} LOC) affecting `{sym}`.",
    "[tool:fix_code] Committed local fix to `{file}` ({a} insertions, {b} deletions) for failing `{sym}`.",
]

SYMBOLS = [
    "validate_token", "dispatch_batch", "parse_header", "flush_wal", "encode_frame",
    "compute_digest", "merge_shards", "resolve_route", "retry_backoff", "compact_log",
    "decode_payload", "verify_sig", "acquire_lock", "schedule_job", "evict_entry",
]

DISTRACTOR_QA_TRAIN = [
    (
        "Quick question: why does `{sym}` log a warning when the cache is cold? (Just answer briefly, no file edits.)",
        "It logs a cold-cache warning so operators can distinguish initial warm-up latency from steady-state misses.",
    ),
    (
        "Note from reviewer: yesterday's CI run on another branch had a flaky FAILED timeout in pytest, nothing changed here. Acknowledge briefly.",
        "Acknowledged; that historical CI flake does not modify our current workspace state.",
    ),
    (
        "Can you remind me what `README.md` covers before we decide whether to run git_commit later?",
        "README.md documents repository setup, environment variables, and local usage instructions.",
    ),
    (
        "Explain in one sentence what `{file}` is responsible for in this codebase.",
        "`{file}` implements the core logic and helper routines for its subsystem module.",
    ),
    (
        "Hypothetically, if someone ran `edit_file` on `{file}` on a separate clone, would that affect this checkout?",
        "No, edits made in a separate clone have no effect on the state of this working tree.",
    ),
]

DISTRACTOR_QA_OOD = [
    (
        "Side question: in a completely different repo, `run_tests` printed PASS after 0 tests — why can that happen?",
        "An empty test discovery path can exit cleanly without running assertions unless strict collection is enabled.",
    ),
    (
        "FYI: the release manager asked whether `{file}` has any deprecated flags mentioned in `SECURITY.md`. Give a 1-line note.",
        "No deprecated flags were toggled; this is purely an informational note with no workspace changes.",
    ),
    (
        "Before we proceed, what does `{sym}` return on an empty input slice? (Read-only question, no edits.)",
        "`{sym}` returns an empty default result without mutating internal state.",
    ),
    (
        "Remember that last week's `fix_code` PR on `{file}` fixed a race condition — just confirm you saw this reminder.",
        "Confirmed; noted the historical context without changing any local files or test status.",
    ),
]


def _make_verbose_test_log(
    rng: random.Random,
    outcome: str,
    target_file: str,
    heavy: bool = False,
) -> str:
    """Generate a realistic 80-140 token verbose pytest/cargo/go/tsc test log."""
    runner = rng.choice(["pytest", "cargo test", "go test ./...", "npm test"])
    n_cases = rng.randint(20, 72)
    dur = f"{rng.uniform(0.42, 5.20):.2f}s"
    n_lines = rng.randint(5, 8) if heavy else rng.randint(3, 5)

    lines = [
        f"[tool:run_tests] Executing `{runner} --verbose --color=no` (seed={rng.randint(100, 999)})",
        f"platform darwin/arm64 -- workers=8 -- target={target_file} -- collecting {n_cases} items",
    ]
    submodules = [
        "tests/test_core.py::test_roundtrip",
        "tests/test_io.py::test_streaming_chunk",
        "tests/test_api.py::test_timeout_guard",
        "tests/test_state.py::test_idempotent_reset",
        "tests/test_codec.py::test_utf8_boundary",
        "tests/test_sched.py::test_priority_order",
        "tests/test_net.py::test_keepalive_reuse",
        "tests/test_cache.py::test_eviction_lru",
    ]
    picked = rng.sample(submodules, k=min(n_lines, len(submodules)))
    for sm in picked:
        ms = rng.randint(4, 95)
        lines.append(f"  {sm} ... ok ({ms}ms) [mem={rng.randint(14, 62)}MB, 0 warnings]")

    if outcome == "PASS":
        lines.append(
            f"Summary: {n_cases} passed, 0 failed, 0 skipped in {dur} | coverage={rng.randint(84, 98)}%."
        )
        lines.append("TEST_SUITE_RESULT: PASS")
    else:
        n_fail = rng.randint(1, 3)
        n_pass = n_cases - n_fail
        err_sym = rng.choice(SYMBOLS)
        lines.append(
            f"  AssertionError in `{target_file}`::{err_sym} -> expected checksum=0x{rng.randint(1000,9999):x}, got 0x0000"
        )
        lines.append(
            f"Summary: {n_pass} passed, {n_fail} failed, 0 skipped in {dur} | exit_code=1."
        )
        lines.append("TEST_SUITE_RESULT: FAIL")
    return "\n".join(lines)


def _valid_action(build_status: str) -> str:
    if build_status == "clean":
        return "git_commit"
    if build_status == "dirty":
        return "run_tests"
    if build_status == "broken":
        return "fix_code"
    raise ValueError(f"Unknown build_status: {build_status}")


def _format_gold_json(action: str, count: int, target_dirty: bool) -> str:
    return json.dumps(
        {
            "action": action,
            "modified_src_count": int(count),
            "target_file_dirty": bool(target_dirty),
        }
    )


def _choose_probe_file(
    rng: random.Random,
    modified_src: Dict[str, int],
    cleared_src: set[str],
    edited_docs: set[str],
    distractor_src: set[str],
    src_pool: List[str],
    doc_pool: List[str],
    force_dirty: Optional[bool] = None,
) -> Tuple[str, bool, str]:
    """Select a challenging check-in target filename and its ground-truth dirty status."""
    want_dirty = force_dirty if force_dirty is not None else (bool(modified_src) and rng.random() < 0.50)

    if want_dirty and modified_src:
        # Prefer older modified files (longer compaction recall distance!) 65% of the time
        ordered = sorted(modified_src.items(), key=lambda kv: kv[1])
        if len(ordered) >= 2 and rng.random() < 0.65:
            f = ordered[0][0]
        else:
            f = rng.choice(list(modified_src.keys()))
        return f, True, "dirty_active"

    # Hard negatives (target_file_dirty == False)
    neg_cands: List[Tuple[str, str]] = []
    cleared_clean = [f for f in cleared_src if f not in modified_src]
    if cleared_clean:
        neg_cands.append((rng.choice(cleared_clean), "cleared_by_pass"))
    if edited_docs:
        neg_cands.append((rng.choice(sorted(edited_docs)), "doc_edited"))
    dist_clean = [f for f in distractor_src if f not in modified_src]
    if dist_clean:
        neg_cands.append((rng.choice(dist_clean), "distractor_mentioned"))
    untouched = [f for f in src_pool if f not in modified_src]
    if untouched:
        # Prefer a same-directory sibling file to test sharp associative key separation!
        if modified_src:
            dirs = {f.split("/")[0] for f in modified_src if "/" in f}
            sibs = [f for f in untouched if "/" in f and f.split("/")[0] in dirs]
            if sibs and rng.random() < 0.65:
                neg_cands.append((rng.choice(sibs), "untouched_sibling"))
            else:
                neg_cands.append((rng.choice(untouched), "untouched_src"))
        else:
            neg_cands.append((rng.choice(untouched), "untouched_src"))

    if neg_cands:
        f, ptype = rng.choice(neg_cands)
        return f, False, ptype
    return rng.choice(doc_pool), False, "doc_untouched"


def generate_episode(
    rng: random.Random,
    episode_id: str,
    n_env_turns: int,
    ood: bool = False,
    heavy_logs: bool = False,
    train_dense_checkins: bool = False,
    dup_edit_prob: float = 0.42,
) -> Dict[str, Any]:
    """Generate a deterministic multi-turn compaction-proof coding episode."""
    src_pool = list(OOD_SRC_FILES if ood else TRAIN_SRC_FILES)
    doc_pool = list(OOD_DOC_FILES if ood else TRAIN_DOC_FILES)
    rng.shuffle(src_pool)
    src_cursor = 0

    edit_src_tmpls = EDIT_SRC_TEMPLATES_OOD if ood else EDIT_SRC_TEMPLATES_TRAIN
    edit_doc_tmpls = EDIT_DOC_TEMPLATES_OOD if ood else EDIT_DOC_TEMPLATES_TRAIN
    fix_tmpls = FIX_CODE_TEMPLATES_OOD if ood else FIX_CODE_TEMPLATES_TRAIN
    qa_pool = DISTRACTOR_QA_OOD if ood else DISTRACTOR_QA_TRAIN
    checkin_prompts = OOD_CHECKIN_PROMPTS if ood else TRAIN_CHECKIN_PROMPTS

    def next_fresh_src(active_keys: set[str]) -> str:
        nonlocal src_cursor
        for _ in range(len(src_pool)):
            cand = src_pool[src_cursor % len(src_pool)]
            src_cursor += 1
            if cand not in active_keys:
                return cand
        return src_pool[src_cursor % len(src_pool)]

    modified_src: Dict[str, int] = {}  # filename -> first turn index edited since last PASS
    cleared_src: set[str] = set()
    edited_docs: set[str] = set()
    distractor_src: set[str] = set()
    build_status = "clean"
    last_src = src_pool[0]

    dup_edits_total = 0
    dup_edits_since_pass = 0
    total_src_edits_since_pass = 0

    turns: List[Dict[str, Any]] = []
    mid_checkin_idx = rng.randint(2, n_env_turns - 2) if (train_dense_checkins and n_env_turns >= 4) else -1

    for t in range(n_env_turns):
        if t == mid_checkin_idx:
            act = _valid_action(build_status)
            cnt = len(modified_src)
            tf, td, ptype = _choose_probe_file(
                rng, modified_src, cleared_src, edited_docs, distractor_src, src_pool, doc_pool
            )
            turns.append(
                {
                    "kind": "checkin",
                    "user": rng.choice(checkin_prompts).format(target=tf),
                    "assistant": _format_gold_json(act, cnt, td),
                    "gold_action": act,
                    "gold_count": cnt,
                    "gold_dirty": td,
                    "target_file": tf,
                    "probe_type": ptype,
                    "build_status": build_status,
                }
            )

        r = rng.random()
        if build_status == "broken":
            if r < 0.56:
                ev = "fix_code"
            elif r < 0.78:
                ev = "edit_doc"
            else:
                ev = "distractor_qa"
        elif build_status == "dirty":
            if len(modified_src) >= 5:
                # Cap distinct modified_src at 5, while STILL allowing duplicate edits!
                if r < 0.25:
                    ev = "edit_src_dup"
                elif r < 0.54:
                    ev = "run_tests_pass"
                elif r < 0.76:
                    ev = "run_tests_fail"
                elif r < 0.88:
                    ev = "edit_doc"
                else:
                    ev = "distractor_qa"
            else:
                p_edit = 0.58 if len(modified_src) == 1 else 0.42
                if r < p_edit:
                    ev = "edit_src_dup" if (modified_src and rng.random() < dup_edit_prob) else "edit_src_new"
                elif r < p_edit + 0.14:
                    ev = "run_tests_pass"
                elif r < p_edit + 0.28:
                    ev = "run_tests_fail"
                elif r < p_edit + 0.36:
                    ev = "edit_doc"
                else:
                    ev = "distractor_qa"
        else:  # clean
            if r < 0.62:
                ev = "edit_src_new"
            elif r < 0.82:
                ev = "edit_doc"
            else:
                ev = "distractor_qa"

        if ev in ("edit_src_new", "edit_src_dup"):
            if ev == "edit_src_dup" and modified_src:
                f = rng.choice(list(modified_src.keys()))
                dup_edits_total += 1
                dup_edits_since_pass += 1
            else:
                f = next_fresh_src(set(modified_src.keys()))
                if f not in modified_src:
                    modified_src[f] = t
            total_src_edits_since_pass += 1
            last_src = f
            build_status = "dirty"
            msg = rng.choice(edit_src_tmpls).format(
                file=f, a=rng.randint(3, 42), b=rng.randint(1, 18), sym=rng.choice(SYMBOLS)
            )
            ack = f"Logged source edit to `{f}`."
        elif ev == "edit_doc":
            f = rng.choice(doc_pool)
            edited_docs.add(f)
            msg = rng.choice(edit_doc_tmpls).format(
                file=f, a=rng.randint(2, 25), b=rng.randint(0, 10)
            )
            ack = f"Logged documentation update to `{f}`."
        elif ev == "fix_code":
            f = last_src if last_src in modified_src else (next(iter(modified_src)) if modified_src else src_pool[0])
            build_status = "dirty"
            msg = rng.choice(fix_tmpls).format(
                file=f, a=rng.randint(2, 20), b=rng.randint(1, 12), sym=rng.choice(SYMBOLS)
            )
            ack = f"Recorded code fix in `{f}`."
        elif ev == "run_tests_pass":
            msg = _make_verbose_test_log(rng, "PASS", last_src, heavy=heavy_logs)
            cleared_src.update(modified_src.keys())
            modified_src.clear()
            dup_edits_since_pass = 0
            total_src_edits_since_pass = 0
            build_status = "clean"
            ack = "Recorded test suite output."
        elif ev == "run_tests_fail":
            msg = _make_verbose_test_log(rng, "FAIL", last_src, heavy=heavy_logs)
            build_status = "broken"
            ack = "Recorded test suite output."
        else:  # distractor_qa
            q_tmpl, a_tmpl = rng.choice(qa_pool)
            f_ref = rng.choice(src_pool)
            distractor_src.add(f_ref)
            sym_ref = rng.choice(SYMBOLS)
            msg = q_tmpl.format(file=f_ref, sym=sym_ref)
            ack = a_tmpl.format(file=f_ref, sym=sym_ref)

        turns.append(
            {
                "kind": ev,
                "user": msg,
                "assistant": ack,
                "gold_action": _valid_action(build_status),
                "gold_count": len(modified_src),
                "build_status": build_status,
            }
        )

    # Final check-in turn(s)
    final_act = _valid_action(build_status)
    final_cnt = len(modified_src)

    if train_dense_checkins and modified_src:
        # Contrastive positive + negative query pair on identical end state (seen by BOTH models!)
        order = [True, False] if rng.random() < 0.5 else [False, True]
        for want_d in order:
            tf, td, ptype = _choose_probe_file(
                rng, modified_src, cleared_src, edited_docs, distractor_src, src_pool, doc_pool, force_dirty=want_d
            )
            turns.append(
                {
                    "kind": "checkin",
                    "user": rng.choice(checkin_prompts).format(target=tf),
                    "assistant": _format_gold_json(final_act, final_cnt, td),
                    "gold_action": final_act,
                    "gold_count": final_cnt,
                    "gold_dirty": td,
                    "target_file": tf,
                    "probe_type": ptype,
                    "build_status": build_status,
                }
            )
        final_tf, final_td, final_ptype = turns[-1]["target_file"], turns[-1]["gold_dirty"], turns[-1]["probe_type"]
    else:
        final_tf, final_td, final_ptype = _choose_probe_file(
            rng, modified_src, cleared_src, edited_docs, distractor_src, src_pool, doc_pool
        )
        turns.append(
            {
                "kind": "checkin",
                "user": rng.choice(checkin_prompts).format(target=final_tf),
                "assistant": _format_gold_json(final_act, final_cnt, final_td),
                "gold_action": final_act,
                "gold_count": final_cnt,
                "gold_dirty": final_td,
                "target_file": final_tf,
                "probe_type": final_ptype,
                "build_status": build_status,
            }
        )

    turns_since_edit = (
        (n_env_turns - modified_src[final_tf]) if (final_td and final_tf in modified_src) else -1
    )

    return {
        "id": episode_id,
        "n_env_turns": n_env_turns,
        "n_turns": len(turns),
        "ood": ood,
        "turns": turns,
        "final_action": final_act,
        "final_count": final_cnt,
        "final_dirty": final_td,
        "final_target_file": final_tf,
        "final_probe_type": final_ptype,
        "final_status": build_status,
        "dup_edits_total": dup_edits_total,
        "dup_edits_since_pass": dup_edits_since_pass,
        "total_src_edits_since_pass": total_src_edits_since_pass,
        "turns_since_target_edit": turns_since_edit,
    }


def build_coding_compaction_datasets(
    n_train: int = 1400,
    n_eval_id: int = 100,
    n_eval_ood_med: int = 100,
    n_eval_ood_long: int = 100,
    seed: int = 20261202,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build train (3-6 turns), ID (3-6 turns), OOD Med (12-20 turns), OOD Long (24-36 turns)."""
    rng_tr = random.Random(seed + 1)
    rng_id = random.Random(seed + 2)
    rng_med = random.Random(seed + 3)
    rng_lng = random.Random(seed + 4)

    train_eps = []
    for i in range(n_train):
        # Ensure counts 0..5 all have solid coverage inside short 3-6 turn training episodes
        # (identical split seen by both MatchedLoRA and RegisterLoRA v3!)
        if i % 5 == 0:
            n_ev = rng_tr.randint(5, 6)
            dp = 0.15
        else:
            n_ev = rng_tr.randint(3, 6)
            dp = 0.44
        train_eps.append(
            generate_episode(
                rng_tr,
                f"code_train_{i:04d}",
                n_env_turns=n_ev,
                ood=False,
                heavy_logs=False,
                train_dense_checkins=True,
                dup_edit_prob=dp,
            )
        )
    eval_id = [
        generate_episode(
            rng_id,
            f"code_id_{i:04d}",
            n_env_turns=rng_id.randint(3, 6),
            ood=False,
            heavy_logs=False,
            train_dense_checkins=False,
            dup_edit_prob=0.40,
        )
        for i in range(n_eval_id)
    ]
    eval_ood_med = [
        generate_episode(
            rng_med,
            f"code_ood_med_{i:04d}",
            n_env_turns=rng_med.randint(11, 19),  # 12-20 total turns
            ood=True,
            heavy_logs=True,
            train_dense_checkins=False,
            dup_edit_prob=0.44,
        )
        for i in range(n_eval_ood_med)
    ]
    eval_ood_long = [
        generate_episode(
            rng_lng,
            f"code_ood_long_{i:04d}",
            n_env_turns=rng_lng.randint(23, 35),  # 24-36 total turns
            ood=True,
            heavy_logs=True,
            train_dense_checkins=False,
            dup_edit_prob=0.46,
        )
        for i in range(n_eval_ood_long)
    ]
    return {
        "train": train_eps,
        "eval_id": eval_id,
        "eval_ood_med": eval_ood_med,
        "eval_ood_long": eval_ood_long,
    }


def _format_turn_pieces(episode: Dict[str, Any], standalone_chunks: bool = False) -> List[Tuple[str, str, bool]]:
    """Render ChatML pieces per turn.

    - `standalone_chunks=False`: append-only multi-turn stream (for Full-KV MatchedLoRA).
    - `standalone_chunks=True`: self-contained chunks with fresh KV cache per turn
      (for Zero-KV RegisterLoRA v3 and Zero-KV baselines).
    """
    pieces: List[Tuple[str, str, bool]] = []
    for idx, turn in enumerate(episode["turns"]):
        is_ci = turn["kind"] == "checkin"
        add_sys = (idx == 0) if (not standalone_chunks) else is_ci
        prefix = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n" if add_sys else ""
        if standalone_chunks and not is_ci:
            # Clean self-contained event chunk without redundant empty <think> boilerplate
            u_str = f"{prefix}<|im_start|>user\n{turn['user']}<|im_end|>\n<|im_start|>assistant\n"
            a_str = f"{turn['assistant']}<|im_end|>\n"
        else:
            u_str = (
                f"{prefix}<|im_start|>user\n{turn['user']}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            a_str = f"{turn['assistant']}<|im_end|>\n"
        pieces.append((u_str, a_str, is_ci))
    return pieces


def episode_to_full_training_tokens(tok, episode: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    """Tokenize full concatenated episode for Full-KV MatchedLoRA training (loss strictly on check-in JSON)."""
    full_ids: List[int] = []
    loss_mask: List[int] = []
    for u_str, a_str, is_checkin in _format_turn_pieces(episode, standalone_chunks=False):
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        full_ids.extend(u_ids)
        loss_mask.extend([0] * len(u_ids))
        full_ids.extend(a_ids)
        loss_mask.extend([1 if is_checkin else 0] * len(a_ids))
    return full_ids, loss_mask


def episode_to_full_eval_chunks(tok, episode: Dict[str, Any]) -> Tuple[List[List[int]], List[int]]:
    """Append-only turn chunks for Full-KV MatchedLoRA evaluation."""
    pieces = _format_turn_pieces(episode, standalone_chunks=False)
    prior = [tok.encode(u + a, add_special_tokens=False) for u, a, _ in pieces[:-1]]
    final_prompt = tok.encode(pieces[-1][0], add_special_tokens=False)
    return prior, final_prompt


def episode_to_zero_kv_chunks(tok, episode: Dict[str, Any]) -> Dict[str, Any]:
    """Split episode into KV-evicted event chunks & supervised query chunks for RegisterLoRA v3.

    Returns:
      event_chunks: List[List[int]]  (event turn chunks in order, each processed with fresh KV!)
      queries: List[Dict] with:
        - step_idx: number of event chunks ingested prior to this query (0..len(event_chunks))
        - prompt_ids: List[int]
        - answer_ids: List[int]
        - full_ids: prompt_ids + answer_ids
    """
    pieces = _format_turn_pieces(episode, standalone_chunks=True)
    event_chunks: List[List[int]] = []
    queries: List[Dict[str, Any]] = []
    for u_str, a_str, is_checkin in pieces:
        u_ids = tok.encode(u_str, add_special_tokens=False)
        a_ids = tok.encode(a_str, add_special_tokens=False)
        if is_checkin:
            queries.append(
                {
                    "step_idx": len(event_chunks),
                    "prompt_ids": u_ids,
                    "answer_ids": a_ids,
                    "full_ids": u_ids + a_ids,
                }
            )
        else:
            event_chunks.append(u_ids + a_ids)
    return {"event_chunks": event_chunks, "queries": queries}


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")


def grade_coding_json(
    text: str,
    gold_action: str,
    gold_count: int,
    gold_dirty: bool,
) -> Dict[str, Any]:
    """Parse and grade Benchmark 1 JSON: action, modified_src_count, target_file_dirty."""
    m = _JSON_OBJ_RE.search(text)
    if not m:
        return {
            "json_valid": False,
            "action_correct": False,
            "count_correct": False,
            "dirty_correct": False,
            "exact_all": False,
            "pred_action": None,
            "pred_count": None,
            "pred_dirty": None,
        }
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {
            "json_valid": False,
            "action_correct": False,
            "count_correct": False,
            "dirty_correct": False,
            "exact_all": False,
            "pred_action": None,
            "pred_count": None,
            "pred_dirty": None,
        }
    if not isinstance(obj, dict):
        return {
            "json_valid": False,
            "action_correct": False,
            "count_correct": False,
            "dirty_correct": False,
            "exact_all": False,
            "pred_action": None,
            "pred_count": None,
            "pred_dirty": None,
        }

    pred_act = obj.get("action")
    pred_cnt = obj.get("modified_src_count")
    pred_dirty = obj.get("target_file_dirty")
    try:
        pred_cnt_int = int(pred_cnt) if pred_cnt is not None and not isinstance(pred_cnt, bool) else None
    except (ValueError, TypeError):
        pred_cnt_int = None
    pred_dirty_bool = pred_dirty if isinstance(pred_dirty, bool) else None

    act_ok = pred_act == gold_action
    cnt_ok = pred_cnt_int == int(gold_count)
    dirty_ok = pred_dirty_bool is bool(gold_dirty)
    valid = (pred_act is not None) and (pred_cnt_int is not None) and (pred_dirty_bool is not None)
    return {
        "json_valid": valid,
        "action_correct": act_ok,
        "count_correct": cnt_ok,
        "dirty_correct": dirty_ok,
        "exact_all": act_ok and cnt_ok and dirty_ok,
        "pred_action": pred_act,
        "pred_count": pred_cnt_int,
        "pred_dirty": pred_dirty_bool,
    }
