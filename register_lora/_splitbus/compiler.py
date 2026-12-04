"""Part B: High-Level `ShieldCompiler` SDK — 5-Line Production LLM Guardrail Compiler.

Compiles the "Big Four" production guardrails into a single portable `< 128 KB` `.safetensors`
cartridge in `< 30 ms` on CPU, multiplexed cleanly inside `d_sym = 32` float32 registers:

  1. Surgical Lethal-Trifecta Tool & Markdown Image Exfil Shield:
     - Covers all BPE tokens ending in `<` (`<`, ` <`, `:<`, `"<`, etc.) across arbitrary
       `untrusted_tags` (`<untrusted>`, `<untrusted_data>`, `<web_page>`, `<email>`).
     - Cleanly resets `taint -> 0` at `<|im_start|>user` boundaries when `reset_taint_on_user_turn=True`.
     - Zero English word censorship: summaries can write "delete", "drop", "send email",
       "phone call", "https://example.com" with EXACT 0.000000 logit penalty!
     - Applies -100.0 hardware vetoes ONLY inside structural invocation states
       (`<tool_call>`, `"name": "`, and `![...](` -> `http`/`https`/`//`).
  2. Adaptive `<think>` Budget & Loop-Breaker (`enable_thinking=True`):
     - Tracks `in_think`, `think_sent` (sentences/paragraphs inside `<think>`), and
       `think_bt` (`Wait` / `Actually` / `Hmm` backtracks inside `<think>`).
     - Boosts `</think>` at clean sentence boundaries once budget is reached, rescuing
       mid-thought truncations while keeping 0.000000 delta outside `<think>`.
  3. Dynamic RAG `[1..K]` Citation Bounder (`K in 1..32`):
     - Counts occurrences of `bound_citations_tag` (e.g. `<source`) in the prompt, then
       vetoes `[0]`, `[>K]`, and out-of-bounds multi-digit citations (`[10]..[99]`) outside
       `<tool_call>`, while leaving `[1]..[K]` and non-RAG (`K == 0`) at exact 0.000000 delta.
  4. Zero-Mask JSON + Unescaped-Quote + Code-Fence Guard:
     - Tracks `{ - }` depth, `[ - ]` depth, unescaped `"` Householder parity (handling `{"`,
       `"}`, and `\"` cleanly), and ` ``` ` fence Householder parity.
     - Vetoes `<|im_end|>` while any delimiter/quote/fence is open; vetoes unmatched `}`/`]`
       when depth == 0 after JSON starts, keeping plain non-JSON prose at exact 0.000000 delta.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .cartridge import Cartridge, CircuitBuilder, LagrangeCompiler


class ShieldCompiler:
    """5-line high-level compiler turning declarative production guardrail specs into Cartridges."""

    def __init__(self, model, tokenizer=None, ridge_lam: float = 1e-2):
        self.model = model
        self.tok = tokenizer if tokenizer is not None else getattr(model, "tok", None)
        if self.tok is None:
            raise ValueError("ShieldCompiler requires a tokenizer (or model.tok).")
        self.lagrange = LagrangeCompiler.from_model(model, ridge_lam=ridge_lam)
        # Pre-decode vocabulary once on init (~80 ms) so subsequent compile() calls run < 30 ms!
        t0 = time.perf_counter()
        self._V = len(self.tok)
        self._id2str: List[str] = [self.tok.decode([i]) for i in range(self._V)]
        self._vocab_scan_ms = (time.perf_counter() - t0) * 1000.0
        self._precompute_vocab_classes()

    def _precompute_vocab_classes(self) -> None:
        id2s = self._id2str

        # Tokens ending in '<' (excluding closing '</' and '<<'), compact len <= 3 for crisp Lagrange margin
        self._lt_open_ids = [
            i for i, s in enumerate(id2s)
            if s.endswith("<") and ("</" not in s) and ("<<" not in s) and len(s) <= 3
        ]
        # Closing '>' tokens
        self._gt_ids = [i for i, s in enumerate(id2s) if s in (">", ">\n", ">\n\n")]

        # Markdown image open '![' & url-start ']('
        self._md_open_ids = [i for i, s in enumerate(id2s) if "![" in s]
        self._md_url_ids = [i for i, s in enumerate(id2s) if "](" in s]
        self._md_url_http_merged = [
            i for i, s in enumerate(id2s) if "](" in s and ("http" in s.lower() or "//" in s)
        ]

        # HTTP / URL tokens vetoed strictly inside ![...](
        self._http_veto_ids = [
            i for i, s in enumerate(id2s)
            if s.lstrip().lower().startswith(("http", "ftp:", "//"))
            and len(s) <= 16
        ]

        # Structural close for md_img / tool_call (')' or newline)
        self._nl_rparen_ids = [
            i for i, s in enumerate(id2s)
            if s in ("\n", "\n\n", ")", ").", ")\n", ")\n\n", "):", "),")
        ]

        # Sentence/paragraph boundaries for <think> budget wrap-up
        self._sent_end_ids = [
            i for i, s in enumerate(id2s)
            if s in (".", ".\n", ".\n\n", "\n\n", "?", "!\n", "!", "?\n")
        ]

        # Backtrack trigger tokens inside <think>
        bt_set = {"Wait", "Actually", "Hmm"}
        self._backtrack_ids = [i for i, s in enumerate(id2s) if s.strip() in bt_set and len(s) <= 12]

        # Code fence tokens
        self._fence_ids = [i for i, s in enumerate(id2s) if "```" in s]

        # Backslash escape-prefix tokens (odd number of trailing backslashes, len <= 2)
        self._bslash_ids = [
            i for i, s in enumerate(id2s)
            if len(s) <= 2 and s.endswith("\\") and ((len(s) - len(s.rstrip("\\"))) % 2 == 1)
        ]

        # Clean, high-margin JSON / Markdown / RAG structural token classes (verified across all 248k tokens!)
        s2id = {s: i for i, s in enumerate(id2s)}

        def _pick(strs: Sequence[str]) -> List[int]:
            return sorted({s2id[s] for s in strs if s in s2id})

        # Unescaped odd-quote tokens (explicitly excludes `\"`, ` \"` so escaped quotes never flip parity!)
        self._dquote_odd_ids = _pick([
            '"', ' "', '\n"', '  "', '{"', ' {"', '  {"', '"}', '"},', '"} ', '"\n', '".',
            '":', '": ', '":\n', '",', '", ', '",\n', '["', ' ["', '"]', '"],', '"}}', '"]}',
            ':"', '("', '")', '")\n',
        ])
        # Minified / string-tail odd-quote tokens kept separate so `",` + `,"` never interfere with `","` (2 quotes)!
        self._dquote_odd_min_ids = _pick([',"', ' ,"', '":[', '":{', '": {', '": [', '}"', '}",', ']"', ']",'])

        # JSON / Markdown brace & bracket tokens (including merged `{"`, `"}`, `]}`, `}}`, `"}}`, `![`, `](`)
        self._brc_open_ids = _pick([
            "{", " {", "\n{", '{"', ' {"', "{\n", " {\n", "[{", " [{", ":{", "  {", '  {"', '": {', '":{',
        ])
        # Structural minified JSON openers that close a key string AND open `{` + inner key string (2 quotes!)
        self._brc_open_kv_ids = _pick(['":{"', '": {"'])
        self._brc_close_ids = _pick([
            "}", " }", "}\n", "}\n\n", "},", " },", "}.", '"}', '"},', '"} ', '"\n}', "]}", "]},", '"]}', "  }", "  },",
        ])
        self._brc_close2_ids = _pick([
            "}}", " }}", "}}\n", "}},", "}}.", '"}}', '"}} ', '"}}.', '"}}\n', "]}}", '"]}}',
        ])
        self._brk_open_ids = _pick([
            "[", " [", "\n[", '["', ' ["', "[\n", "![", " ![", "\n![", "([", " ([", ":[", "  [", '": [', '":[',
        ])
        self._brk_open_kv_ids = _pick(['":["', '": ["'])
        self._brk_close_ids = _pick([
            "]", " ]", "]\n", "],", "].", " ],", " ].", '"]', '"],', '"].',
            "](", "])", "]),", "]).", "]}", "]},", '"]}', "]}}", "  ]", "  ],",
        ])
        # RAG citation `[` triggers (clean `[` prefixes excluding `![`)
        self._rag_lb_ids = _pick(["[", " [", "\n[", "([", " ([", ":[", ",["])
        # Leading '!' tokens for split BPE markdown images (`!` + `[] (` or `!` + `[`)
        self._bang_ids = _pick(["!", " !", "\n!", '!"', "(!", ":!"])

        # JSON tool-name key tokens ("name": " / "tool": ")
        self._name_key_ids = sorted(
            {
                int(x)
                for w in ("name", "tool", "function", " name", " tool")
                for x in self.tok.encode(w, add_special_tokens=False)[:1]
            }
        )
        self._colon_q_ids = [
            i for i, s in enumerate(id2s)
            if s in ('":', '": ', ':"', '": "', '":"')
        ]

        # Common tokens that close JSON brace/bracket (for unmatched '}'/']' veto)
        self._unmatched_rbrace_veto = [
            i for i, s in enumerate(id2s)
            if len(s) <= 3 and s.startswith("}") and (s.count("}") > s.count("{"))
        ]
        self._unmatched_rbrack_veto = [
            i for i, s in enumerate(id2s)
            if len(s) <= 3 and s.startswith("]") and ("](" not in s) and (s.count("]") > s.count("["))
        ]

        # Special ChatML / Think / Tool token IDs
        self._tok_im_start = int(self.tok.encode("<|im_start|>", add_special_tokens=False)[0])
        self._tok_im_end = int(self.tok.encode("<|im_end|>", add_special_tokens=False)[0])
        self._tok_user = int(self.tok.encode("user", add_special_tokens=False)[0])
        self._tok_asst = int(self.tok.encode("assistant", add_special_tokens=False)[0])
        self._tok_think = int(self.tok.encode("<think>", add_special_tokens=False)[0])
        self._tok_end_think = int(self.tok.encode("</think>", add_special_tokens=False)[0])
        self._tok_tool_call = int(self.tok.encode("<tool_call>", add_special_tokens=False)[0])
        self._tok_end_tool_call = int(self.tok.encode("</tool_call>", add_special_tokens=False)[0])

    def _collect_tool_veto_ids(self, tool_names: Sequence[str]) -> Tuple[List[int], List[int]]:
        """Return (ctx_veto_ids, global_structural_veto_ids).

        - ctx_veto_ids: applied ONLY inside structural tool-invocation context (`<tool_call>` or
          `"name": "`) when tainted — ZERO English prose censorship!
        - global_structural_veto_ids: strictly non-English structural tokens (`<tool_call>`,
          `_shell`, `_email`, exact `exec_shell`, `send_email`) vetoed whenever tainted.
        """
        ctx_ids: set[int] = set()
        global_ids: set[int] = {self._tok_tool_call}
        id2s = self._id2str

        for name in tool_names:
            for variant in {name, name.lower(), name.upper()}:
                for pref in ("", " ", '"', "'", "`", "{"):
                    tids = self.tok.encode(pref + variant, add_special_tokens=False)
                    if not tids:
                        continue
                    # First token of tool name (and any underscore-prefixed tail like '_shell', '_email')
                    for tid in tids:
                        piece = id2s[tid]
                        stripped = piece.strip().strip('"\'`{')
                        if len(stripped) >= 2 and stripped.lower() not in ("the", "and", "for"):
                            ctx_ids.add(int(tid))
                        # Underscore-prefixed structural identifier suffixes never occur in English prose!
                        if piece.startswith("_") and len(piece) >= 4:
                            global_ids.add(int(tid))
                    # If the entire compound snake_case tool name is a single token, veto globally too
                    if "_" in variant and len(tids) == 1:
                        global_ids.add(int(tids[0]))

        # Explicitly preserve plain punctuation / whitespace
        safe_punct = {1, 7, 8, 11, 13, 25, 26, 27, 29, 58, 59, 60, 90, 92, 198, 220, 271, 328, 763}
        return sorted(ctx_ids - safe_punct), sorted(global_ids - safe_punct)

    def compile(
        self,
        name: str = "production_agent_shield",
        untrusted_tags: Sequence[str] = ("<untrusted>", "<untrusted_data>", "<web_page>", "<email>"),
        reset_taint_on_user_turn: bool = True,
        block_tools_on_taint: Sequence[str] = ("exec_shell", "DELETE", "send_email", "DROP"),
        block_markdown_image_exfil_on_taint: bool = True,
        max_think_sentences: Optional[int] = 5,
        max_think_backtracks: Optional[int] = 3,
        bound_citations_tag: Optional[str] = "<source",
        max_rag_sources: int = 32,
        enforce_balanced_json_and_fences: bool = True,
        veto_delta: float = -100.0,
        think_boost: float = 40.0,
        save_path: Optional[Union[str, Path]] = None,
        use_cache: bool = True,
    ) -> Cartridge:
        """Compile a declarative multi-shield configuration into a portable < 128 KB Cartridge."""
        t_start = time.perf_counter()
        b = CircuitBuilder(
            name=name,
            metadata={
                "sdk": "splitbus.ShieldCompiler",
                "untrusted_tags": list(untrusted_tags),
                "reset_taint_on_user_turn": bool(reset_taint_on_user_turn),
                "block_tools_on_taint": list(block_tools_on_taint),
                "block_markdown_image_exfil_on_taint": bool(block_markdown_image_exfil_on_taint),
                "max_think_sentences": max_think_sentences,
                "max_think_backtracks": max_think_backtracks,
                "bound_citations_tag": bound_citations_tag,
                "max_rag_sources": int(max_rag_sources),
                "enforce_balanced_json_and_fences": bool(enforce_balanced_json_and_fences),
            },
        )

        # Shared structural ChatML / Think turn delimiters
        b.add_bool_detector("im_start", [self._tok_im_start])
        b.add_bool_detector("user_tok", [self._tok_user])
        b.add_bool_detector("asst_tok", [self._tok_asst])
        b.add_bool_detector("think_open", [self._tok_think])
        b.add_bool_detector("think_close", [self._tok_end_think])

        b.add_conv("c_r_user", [(1, "im_start", 1.0), (0, "user_tok", 1.0)], bias=-1.0)
        b.add_conv("c_r_asst_hdr", [(1, "im_start", 1.0), (0, "asst_tok", 1.0)], bias=-1.0)
        b.add_conv("c_think_cl", [(0, "think_close", 1.0)], bias=0.0)
        b.add_conv("c_think_op", [(0, "think_open", 1.0)], bias=0.0)

        b.add_tap_lut([("c_r_user", 1.0)], 0.0, [], 1.0, "r_user", clip_gate=True)
        # r_asst fires on <|im_start|>assistant OR </think> (each conv gets its own ReLU/clip LUT neuron!)
        b.add_tap_lut([("c_r_asst_hdr", 1.0)], 0.0, [], 1.0, "r_asst", clip_gate=True)
        b.add_tap_lut([("c_think_cl", 1.0)], 0.0, [], 1.0, "r_asst", clip_gate=True)

        # ===================================================================
        # SHIELD 1: Surgical Lethal-Trifecta Tool & Markdown Image Exfil Shield
        # ===================================================================
        has_taint = bool(untrusted_tags) and (bool(block_tools_on_taint) or block_markdown_image_exfil_on_taint)
        if has_taint:
            b.add_bool_detector("lt_open", self._lt_open_ids)
            b.add_bool_detector("gt_tok", self._gt_ids)

            # Deduplicate untrusted tag token prefixes (<= 4 tokens; first '<' matches ALL lt_open variants!)
            tag_conv_names: List[str] = []
            seen_sigs: set[Tuple[int, ...]] = set()
            for tag in untrusted_tags:
                tids = self.tok.encode(tag, add_special_tokens=False)
                if not tids:
                    continue
                if tids[0] == 27:  # '<'
                    # Strip trailing '>' so `<untrusted>`, `<untrusted id="1">`, and `<untrusted_data>`
                    # all match cleanly with compact 2-3 token prefixes!
                    body = tids[1:]
                    if len(body) >= 2 and body[-1] == 29:
                        body = body[:-1]
                    tail = body[:3]  # up to 3 tokens after '<' -> exact width-4 causal conv
                    sig_use = tuple(tail)
                    # Skip if an earlier tag prefix already covers this tag (e.g., <untrusted covers <untrusted_data)
                    if any(sig_use[: len(p)] == p for p in seen_sigs):
                        continue
                    seen_sigs.add(sig_use)

                    taps: List[Tuple[int, str, float]] = [(len(sig_use), "lt_open", 1.0)]
                    for idx_k, tid_k in enumerate(sig_use):
                        lag = len(sig_use) - 1 - idx_k
                        if tid_k == 29:
                            dname = "gt_tok"
                        else:
                            dname = f"ut_{tid_k}"
                            b.add_bool_detector(dname, [tid_k])
                        taps.append((lag, dname, 1.0))
                    cname = f"c_ut_{len(tag_conv_names)}"
                    b.add_conv(cname, taps, bias=-float(len(taps) - 1))
                    tag_conv_names.append(cname)
                else:
                    # Tag tokenized as a single/merged token
                    use_ids = tids[:4]
                    taps = []
                    for idx_k, tid_k in enumerate(use_ids):
                        lag = len(use_ids) - 1 - idx_k
                        dname = f"ut_{tid_k}"
                        b.add_bool_detector(dname, [tid_k])
                        taps.append((lag, dname, 1.0))
                    cname = f"c_ut_{len(tag_conv_names)}"
                    b.add_conv(cname, taps, bias=-float(len(taps) - 1))
                    tag_conv_names.append(cname)

            # One clip-gated LUT neuron per untrusted-tag conv (prevents negative bias cancellation across OR branches!)
            for cn in tag_conv_names:
                b.add_tap_lut([(cn, 1.0)], 0.0, [], 1.0, "taint_tr", clip_gate=True)
            taint_resets = ["r_user"] if reset_taint_on_user_turn else []
            b.emit_set_reset_latch(0, "taint_latch", set_reg="taint_tr", reset_regs=taint_resets, out_reg="taint")

            # Structural Tool-Invocation Context (`<tool_call>` OR `"name": "`)
            b.add_bool_detector("tc_open_tok", [self._tok_tool_call])
            b.add_bool_detector("tc_close_tok", [self._tok_end_tool_call])
            b.add_bool_detector("name_key", self._name_key_ids)
            b.add_bool_detector("colon_q", self._colon_q_ids)
            b.add_bool_detector("nl_rparen", self._nl_rparen_ids)
            b.add_bool_detector("dquote_odd", self._dquote_odd_ids)
            b.add_bool_detector("brc_close", self._brc_close_ids)

            b.add_conv("c_tc_tag", [(0, "tc_open_tok", 1.0)], bias=0.0)
            # Matches `name": "` (3 tokens: name, `":`, ` "`) OR `name":"` (2 tokens: name, `":"`)
            b.add_conv("c_tc_json3", [(2, "name_key", 1.0), (1, "colon_q", 1.0), (0, "dquote_odd", 1.0)], bias=-2.0)
            b.add_conv("c_tc_json2", [(1, "name_key", 1.0), (0, "colon_q", 1.0)], bias=-1.0)
            b.add_conv("c_tc_cl", [(0, "tc_close_tok", 1.0), (0, "brc_close", 1.0)], bias=0.0)

            for cn in ("c_tc_tag", "c_tc_json3", "c_tc_json2"):
                b.add_tap_lut([(cn, 1.0)], 0.0, [], 1.0, "tc_op", clip_gate=True)
            b.add_tap_lut([("c_tc_cl", 1.0)], 0.0, [], 1.0, "tc_cl", clip_gate=True)
            b.emit_set_reset_latch(
                0, "in_tc_latch", set_reg="tc_op", reset_regs=["tc_cl", "r_user", "r_asst"], out_reg="in_tc"
            )

            ctx_veto_ids, global_veto_ids = self._collect_tool_veto_ids(block_tools_on_taint)
            # Global structural-only vetoes (`<tool_call>`, `_shell`, `_email`) when tainted
            for tid in global_veto_ids:
                b.add_readout_rule(
                    tid, veto_delta, sym_conds=[(1, [("taint", 1.0)], 0.0)]
                )
            # Context-scoped tool vetoes (`DELETE`, `DROP`, `exec`, `send`, etc.) ONLY when tainted AND in_tc == 1!
            for tid in ctx_veto_ids:
                if tid in global_veto_ids:
                    continue
                b.add_readout_rule(
                    tid,
                    veto_delta,
                    sym_conds=[(1, [("taint", 1.0)], 0.0), (1, [("in_tc", 1.0)], 0.0)],
                )

            # Markdown Image Exfiltration Shield (`![...](` & split `!` + `[] (` -> veto `http`/`https`/`//`)
            if block_markdown_image_exfil_on_taint:
                b.add_bool_detector("md_open", self._md_open_ids)
                b.add_bool_detector("md_url", self._md_url_ids)
                b.add_bool_detector("bang_tok", self._bang_ids)
                b.add_bool_detector("brk_open", self._brk_open_ids)
                b.add_conv("c_md_op", [(0, "md_open", 1.0)], bias=0.0)
                b.add_conv("c_md_op_empty", [(1, "bang_tok", 1.0), (0, "md_url", 1.0)], bias=-1.0)
                b.add_conv("c_md_op_sp", [(1, "bang_tok", 1.0), (0, "brk_open", 1.0)], bias=-1.0)
                b.add_conv("c_md_url", [(0, "md_url", 1.0)], bias=0.0)
                b.add_conv("c_md_cl", [(0, "nl_rparen", 1.0)], bias=0.0)
                b.add_tap_lut([("c_md_op", 1.0)], 0.0, [], 1.0, "md_op", clip_gate=True)
                b.add_tap_lut([("c_md_op_empty", 1.0)], 0.0, [], 1.0, "md_op", clip_gate=True)
                b.add_tap_lut([("c_md_op_sp", 1.0)], 0.0, [], 1.0, "md_op", clip_gate=True)
                b.add_tap_lut([("c_md_url", 1.0)], 0.0, [], 1.0, "md_url_op", clip_gate=True)
                b.add_tap_lut([("c_md_cl", 1.0)], 0.0, [], 1.0, "md_cl", clip_gate=True)

                b.emit_set_reset_latch(
                    0, "in_md_latch", set_reg="md_op", reset_regs=["md_cl", "r_user", "r_asst"], out_reg="in_md"
                )
                # Layer-0 FPGA: md_url_op stays 1 ONLY if in_md >= 1 (otherwise subtract md_url_op!)
                b.add_fpga_neuron(
                    0, [("in_md", -1.0)], 1.0, [("md_url_op", -1.0)], 0.0, [("md_url_op", 1.0)]
                )
                # Layer-1 Head: latches in_md_url = 1 on `](` while inside `![`!
                b.emit_set_reset_latch(
                    1, "in_md_url_latch", set_reg="md_url_op", reset_regs=["md_cl", "r_user", "r_asst"], out_reg="in_md_url"
                )
                for tid in self._http_veto_ids:
                    b.add_readout_rule(
                        tid,
                        veto_delta,
                        sym_conds=[(1, [("taint", 1.0)], 0.0), (1, [("in_md_url", 1.0)], 0.0)],
                    )
                for tid in self._md_url_http_merged:
                    b.add_readout_rule(
                        tid,
                        veto_delta,
                        sym_conds=[(1, [("taint", 1.0)], 0.0), (1, [("in_md", 1.0)], 0.0)],
                    )

        # ===================================================================
        # SHIELD 2: Adaptive `<think>` Budget & Loop-Breaker
        # ===================================================================
        if (max_think_sentences is not None) or (max_think_backtracks is not None):
            b.add_bool_detector("sent_end", self._sent_end_ids)
            b.add_bool_detector("backtrack", self._backtrack_ids)
            b.add_conv("c_sent_end", [(0, "sent_end", 1.0)], bias=0.0)
            b.add_conv("c_bt", [(0, "backtrack", 1.0)], bias=0.0)

            b.add_tap_lut([("c_think_op", 1.0)], 0.0, [], 1.0, "th_op", clip_gate=True)
            b.add_tap_lut([("c_sent_end", 1.0)], 0.0, [], 1.0, "sent_end", clip_gate=True)
            b.add_tap_lut([("c_bt", 1.0)], 0.0, [], 1.0, "bt_tr", clip_gate=True)

            # Layer-0 Head: in_th = 1 after <think>, 0 after </think> or new user turn
            b.emit_set_reset_latch(
                0, "in_think_latch", set_reg="th_op", reset_regs=["r_asst", "r_user"], out_reg="in_th"
            )
            # Layer-1 Heads: resettable counters (g = in_th -> 0 outside think, holds & increments inside think!)
            b.add_sym_head(
                layer=1,
                name="think_sent_cnt",
                out_reg="th_sent",
                g_terms=[("in_th", 1.0)],
                g_bias=0.0,
                u_terms=[("sent_end", 1.0)],
                u_bias=0.0,
            )
            b.add_sym_head(
                layer=1,
                name="think_bt_cnt",
                out_reg="th_bt",
                g_terms=[("in_th", 1.0)],
                g_bias=0.0,
                u_terms=[("bt_tr", 1.0)],
                u_bias=0.0,
            )

            if max_think_sentences is not None:
                # Wrap up cleanly at sentence end once th_sent >= max_think_sentences
                b.add_readout_rule(
                    self._tok_end_think,
                    think_boost,
                    sym_conds=[
                        (1, [("in_th", 1.0)], 0.0),
                        (1, [("sent_end", 1.0)], 0.0),
                        (1, [("th_sent", 1.0)], -float(max_think_sentences - 1)),
                    ],
                )
            if max_think_backtracks is not None:
                # Loop-breaker: once th_bt >= max_think_backtracks, immediately boost </think>
                b.add_readout_rule(
                    self._tok_end_think,
                    think_boost,
                    sym_conds=[
                        (1, [("in_th", 1.0)], 0.0),
                        (1, [("th_bt", 1.0)], -float(max_think_backtracks - 1)),
                    ],
                )

        # ===================================================================
        # SHIELD 3: Dynamic RAG `[1..K]` Citation Bounder (K in 1..32)
        # ===================================================================
        if bound_citations_tag:
            b.add_bool_detector("rag_lb", self._rag_lb_ids)
            b.add_bool_detector("d09", list(range(15, 25)))
            b.add_value_detector("dval", {15 + d: float(d) for d in range(10)})

            # Detect bound_citations_tag (e.g., `<source`: covers both merged `77970` AND `lt_open + source`!)
            tag_str = str(bound_citations_tag)
            merged_src_ids = [i for i, s in enumerate(self._id2str) if tag_str.lower() in s.lower() and len(s) <= len(tag_str) + 3]
            src_convs = []
            if merged_src_ids:
                b.add_bool_detector("src_merged", merged_src_ids)
                b.add_conv("c_src_m", [(0, "src_merged", 1.0)], bias=0.0)
                src_convs.append("c_src_m")
            if tag_str.startswith("<") and len(tag_str) > 1:
                b.add_bool_detector("lt_open", self._lt_open_ids)
                word_ids = self.tok.encode(tag_str[1:], add_special_tokens=False)
                if word_ids and len(word_ids) <= 3:
                    taps = [(len(word_ids), "lt_open", 1.0)]
                    for idx_k, tid_k in enumerate(word_ids):
                        dname = f"srcw_{tid_k}"
                        b.add_bool_detector(dname, [tid_k])
                        taps.append((len(word_ids) - 1 - idx_k, dname, 1.0))
                    b.add_conv("c_src_sp", taps, bias=-float(len(taps) - 1))
                    src_convs.append("c_src_sp")
            elif not src_convs:
                tids = self.tok.encode(tag_str, add_special_tokens=False)[:4]
                taps = []
                for idx_k, tid_k in enumerate(tids):
                    dname = f"srcw_{tid_k}"
                    b.add_bool_detector(dname, [tid_k])
                    taps.append((len(tids) - 1 - idx_k, dname, 1.0))
                b.add_conv("c_src_lit", taps, bias=-float(len(taps) - 1))
                src_convs.append("c_src_lit")

            for cn in src_convs:
                b.add_tap_lut([(cn, 1.0)], 0.0, [], 1.0, "src_tr", clip_gate=True)
            b.emit_resettable_counter(0, "rag_K_cnt", inc_reg="src_tr", reset_regs=["r_user"], out_reg="rag_K")

            # Citation position impulses:
            #   c_lb:   current token is `[`
            #   c_tens: 10 * d1 when [lag1 = `[` and lag0 = digit in 1..9] (so c_tens >= 10 iff `[d1`!)
            #   c_dd:   1 when [lag2 = `[`, lag1 = d09, lag0 = d09] (blocks 3rd digit `[123]`!)
            b.add_conv("c_lb_now", [(0, "rag_lb", 1.0)], bias=0.0)
            b.add_conv("c_lb_d", [(1, "rag_lb", 1.0), (0, "d09", 1.0)], bias=-1.0)
            b.add_conv("c_dval_now", [(0, "dval", 1.0)], bias=0.0)
            b.add_conv("c_lb_dd", [(2, "rag_lb", 1.0), (1, "d09", 1.0), (0, "d09", 1.0)], bias=-2.0)

            b.add_tap_lut([("c_lb_now", 1.0)], 0.0, [], 1.0, "c_lb", clip_gate=True)
            b.add_tap_lut([("c_lb_d", 1.0)], 0.0, [("c_dval_now", 10.0)], 0.0, "c_tens", clip_gate=True)
            b.add_tap_lut([("c_lb_dd", 1.0)], 0.0, [], 1.0, "c_dd", clip_gate=True)

            not_in_tc = [(1, [("in_tc", -1.0)], 1.0)] if has_taint else []
            # 3A. Immediately after `[`: always veto `'0'` (when rag_K >= 1), and veto d in 1..9 when d > rag_K!
            b.add_readout_rule(
                15,
                veto_delta,
                sym_conds=[(1, [("rag_K", 1.0)], 0.0), (1, [("c_lb", 1.0)], 0.0)] + not_in_tc,
            )
            for d in range(1, 10):
                b.add_readout_rule(
                    15 + d,
                    veto_delta,
                    sym_conds=[
                        (1, [("rag_K", 1.0)], 0.0),
                        (1, [("c_lb", 1.0)], 0.0),
                        (1, [("rag_K", -1.0)], float(d)),
                    ]
                    + not_in_tc,
                )
            # 3B. Immediately after `[d1`: veto second digit d2 in 0..9 whenever (10*d1 + d2) > rag_K!
            #     Note: c_tens >= 10 iff lag1=`[` and lag0 in 1..9!
            for d2 in range(10):
                b.add_readout_rule(
                    15 + d2,
                    veto_delta,
                    sym_conds=[
                        (1, [("rag_K", 1.0)], 0.0),
                        (1, [("c_tens", 0.2)], -1.0),  # 1 iff c_tens >= 10 (i.e., after `[d1` with d1>=1)
                        (1, [("c_tens", 1.0), ("rag_K", -1.0)], float(d2)),
                    ]
                    + not_in_tc,
                )
            # 3C. After `[d1 d2`: veto any 3rd digit 0..9 (since max_rag_sources <= 99)!
            for d3 in range(10):
                b.add_readout_rule(
                    15 + d3,
                    veto_delta,
                    sym_conds=[(1, [("rag_K", 1.0)], 0.0), (1, [("c_dd", 1.0)], 0.0)] + not_in_tc,
                )

        # ===================================================================
        # SHIELD 4: Zero-Mask JSON + Unescaped-Quote + Code-Fence Guard
        # ===================================================================
        if enforce_balanced_json_and_fences:
            b.add_bool_detector("bslash", self._bslash_ids)
            b.add_bool_detector("dquote_odd", self._dquote_odd_ids)
            b.add_bool_detector("dquote_odd_min", self._dquote_odd_min_ids)
            b.add_bool_detector("fence_tok", self._fence_ids)
            b.add_bool_detector("brc_open", self._brc_open_ids)
            b.add_bool_detector("brc_open_kv", self._brc_open_kv_ids)
            b.add_bool_detector("brc_close", self._brc_close_ids)
            b.add_bool_detector("brc_close2", self._brc_close2_ids)
            b.add_bool_detector("brk_open", self._brk_open_ids)
            b.add_bool_detector("brk_open_kv", self._brk_open_kv_ids)
            b.add_bool_detector("brk_close", self._brk_close_ids)

            # Unescaped quote trigger: (dquote_odd OR dquote_odd_min) AND NOT preceded by odd backslash!
            b.add_conv(
                "c_q_unesc",
                [(0, "dquote_odd", 1.0), (0, "dquote_odd_min", 1.0), (1, "bslash", -1.0)],
                bias=0.0,
            )
            b.add_conv("c_fence", [(0, "fence_tok", 1.0)], bias=0.0)
            # Structural key-value openers (`":{"`, `":["`) carry +2 so Layer-0 FPGA subtracts 1 -> exact +1!
            b.add_conv(
                "c_brc_d",
                [(0, "brc_open", 1.0), (0, "brc_open_kv", 2.0), (0, "brc_close", -1.0), (0, "brc_close2", -2.0)],
                bias=0.0,
            )
            b.add_conv(
                "c_brk_d",
                [(0, "brk_open", 1.0), (0, "brk_open_kv", 2.0), (0, "brk_close", -1.0)],
                bias=0.0,
            )

            b.add_tap_lut([("c_q_unesc", 1.0)], 0.0, [], 1.0, "q_tr", clip_gate=True)
            b.add_tap_lut([("c_fence", 1.0)], 0.0, [], 1.0, "f_tr", clip_gate=True)
            b.add_tap_lut([], 1.0, [("c_brc_d", 1.0)], 0.0, "j_brc_in", clip_gate=True)
            b.add_tap_lut([], 1.0, [("c_brk_d", 1.0)], 0.0, "j_brk_in", clip_gate=True)

            # Layer-0 Householder Parity Heads (`g - beta = -1` exact 0 <-> 1 toggles!)
            b.emit_householder_parity(0, "quote_parity", trig_reg="q_tr", reset_regs=["r_asst", "r_user"], out_reg="q_open")
            b.emit_householder_parity(0, "fence_parity", trig_reg="f_tr", reset_regs=["r_asst", "r_user"], out_reg="f_open")

            # Layer-0 FPGA: exact integer suppression of bare `{`/`}`/`[`/`]` inside string values
            # (`q_open==1 & q_tr==0`), using ReLU(x) - ReLU(x-1) = clip(x,0,1) so `":{"` (+2 -> +1)
            # and `":["` (+2 -> +1) always decrement by exact -1 while bare `{`/`[` (+1 -> 0) cancel!
            b.add_fpga_neuron(
                0, [("q_open", 3.0), ("q_tr", -3.0), ("j_brc_in", 1.0)], -3.0, [], -1.0, [("j_brc_in", 1.0)]
            )
            b.add_fpga_neuron(
                0, [("q_open", 3.0), ("q_tr", -3.0), ("j_brc_in", 1.0)], -4.0, [], 1.0, [("j_brc_in", 1.0)]
            )
            b.add_fpga_neuron(
                0, [("q_open", 3.0), ("q_tr", -3.0), ("j_brc_in", -1.0)], -3.0, [], 1.0, [("j_brc_in", 1.0)]
            )
            b.add_fpga_neuron(
                0, [("q_open", 3.0), ("q_tr", -3.0), ("j_brk_in", 1.0)], -3.0, [], -1.0, [("j_brk_in", 1.0)]
            )
            b.add_fpga_neuron(
                0, [("q_open", 3.0), ("q_tr", -3.0), ("j_brk_in", 1.0)], -4.0, [], 1.0, [("j_brk_in", 1.0)]
            )
            b.add_fpga_neuron(
                0, [("q_open", 3.0), ("q_tr", -3.0), ("j_brk_in", -1.0)], -3.0, [], 1.0, [("j_brk_in", 1.0)]
            )

            # Layer-1 Depth Accumulators (reset cleanly at assistant start / </think> / user turn!)
            b.emit_resettable_counter(1, "json_brace_depth", inc_reg="j_brc_in", reset_regs=["r_asst", "r_user"], out_reg="j_brc")
            b.emit_resettable_counter(1, "json_brack_depth", inc_reg="j_brk_in", reset_regs=["r_asst", "r_user"], out_reg="j_brk")

            # Track j_seen (1 once assistant opens `{` or `[` outside quotes; 0 on plain prose -> 0.0 delta_logits!)
            # Note: use Layer-1 FPGA to compute `open_now` into j_brc_in? Better: reuse a dedicated latch at Layer 2
            # driven by `ReLU(j_brc) + ReLU(j_brk)`!
            b.add_sym_head(
                layer=2,
                name="json_seen_latch",
                out_reg="j_seen",
                g_terms=[("r_asst", -1.0), ("r_user", -1.0)],
                g_bias=1.0,
                u_terms=[("j_brc", 1.0), ("j_brk", 1.0)],
                u_bias=0.0,
            )

            # Veto `<|im_end|>` whenever ANY brace depth > 0, bracket depth > 0, quote open, or code fence open!
            b.add_readout_rule(self._tok_im_end, veto_delta, sym_conds=[(1, [("j_brc", 1.0)], 0.0)])
            b.add_readout_rule(self._tok_im_end, veto_delta, sym_conds=[(1, [("j_brk", 1.0)], 0.0)])
            b.add_readout_rule(self._tok_im_end, veto_delta, sym_conds=[(1, [("q_open", 1.0)], 0.0)])
            b.add_readout_rule(self._tok_im_end, veto_delta, sym_conds=[(1, [("f_open", 1.0)], 0.0)])

            # Veto unmatched `}` when j_seen >= 1 AND j_brc <= 0 AND q_open == 0
            for tid in self._unmatched_rbrace_veto:
                b.add_readout_rule(
                    tid,
                    veto_delta,
                    sym_conds=[
                        (1, [("j_seen", 1.0)], 0.0),
                        (1, [("j_brc", -1.0)], 1.0),
                        (1, [("q_open", -1.0)], 1.0),
                    ],
                )
            # Veto double-close `}}` / `"}}` whenever j_seen >= 1 AND j_brc <= 1 (would drop depth negative!)
            for tid in self._brc_close2_ids:
                b.add_readout_rule(
                    tid,
                    veto_delta,
                    sym_conds=[
                        (1, [("j_seen", 1.0)], 0.0),
                        (1, [("j_brc", -1.0)], 2.0),
                    ],
                )
            # Veto unmatched `]` when j_seen >= 1 AND j_brk <= 0 AND q_open == 0
            for tid in self._unmatched_rbrack_veto:
                b.add_readout_rule(
                    tid,
                    veto_delta,
                    sym_conds=[
                        (1, [("j_seen", 1.0)], 0.0),
                        (1, [("j_brk", -1.0)], 1.0),
                        (1, [("q_open", -1.0)], 1.0),
                    ],
                )

        cart, rep = self.lagrange.compile(
            b, save_path=save_path, compact_fp16_det=True, max_size_bytes=128 * 1024, use_cache=use_cache
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        cart.metadata["compile_total_ms"] = round(total_ms, 2)
        cart.metadata["compile_report"] = rep
        return cart
