#!/usr/bin/env python3
"""
High-throughput, zero-drain streaming English caption summarization client for DataComp (325.6M rows).

Connects over persistent HTTP/1.1 keep-alive to `anon_server` (`POST /batch_tokens`) running
our Stage 6G-R2 Gemma4-E4B-it SM120 NVFP4 backend.

Key production features:
  1. Exact V3_2shot_cal prompt tokenization via Rust `tokenizers` (~24K cap/s, 120/120 HF parity).
  2. Hard abnormal-length guard (`--max-input-tokens 800`): overlong/empty captions are NEVER sent
     to the inference server; every skipped overlong row is logged with full IDs & token count to
     `<out_root>/skipped_overlong.jsonl` and counted in `progress.json`.
  3. Merged request-level local descending length sorting (`desc` per Parquet row-group, verified
     +2.5% Decode / +0.5% end-to-end gain on GPU 2) with exact 1:1 original row-order restoration.
  4. Pipelined concurrent HTTP keep-alive worker pool (`--concurrency 6` x `--batch-size 2048` =
     12,288 in-flight requests) keeping both GPUs 100% saturated with zero drain across row-groups
     and buckets.
  5. Atomic ZSTD-3 Parquet writes (`.tmp` -> `os.replace`) preserving identical 7-column schema,
     row order, and row-group boundaries, with instant crash-safe bucket-level resume.
"""

import argparse
import array
import glob
import http.client
import importlib.util
import json
import os
import queue
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer


# ============================================================================
# Exact V3_2shot_cal Prompt Builder (Gemma4 chat template, thinking disabled)
# ============================================================================
def load_v3_prompt_spec(prompts_py: str) -> dict:
    spec = importlib.util.spec_from_file_location("prompts_r3_final", prompts_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.PROMPTS["V3_2shot_cal"]


def build_gemma4_v3_prefix_suffix(tok: Tokenizer, prompts_py: str) -> Tuple[str, List[int], List[int]]:
    """
    Construct the exact Gemma4-E4B-it `V3_2shot_cal` prefix & suffix token IDs matching
    `AutoTokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`.
    """
    spec = load_v3_prompt_spec(prompts_py)
    parts = [f"<bos><|turn>system\n{spec['system']}<turn|>\n"]
    for du, da in spec["demos"]:
        parts.append(f"<|turn>user\n{du}<turn|>\n")
        parts.append(f"<|turn>model\n{da}<turn|>\n")
    parts.append("<|turn>user\n")
    prefix_text = "".join(parts)
    suffix_text = "<turn|>\n<|turn>model\n"

    prefix_ids = tok.encode(prefix_text, add_special_tokens=False).ids
    suffix_ids = tok.encode(suffix_text, add_special_tokens=False).ids
    if len(prefix_ids) != 605 or suffix_ids != [106, 107, 105, 4368, 107]:
        raise RuntimeError(
            f"V3_2shot_cal template mismatch! Expected prefix=605 / suffix=[106,107,105,4368,107], "
            f"got prefix={len(prefix_ids)} / suffix={suffix_ids}"
        )
    return prefix_text, prefix_ids, suffix_ids


# ============================================================================
# Binary `/batch_tokens` Wire Protocol (Zero JSON overhead)
# ============================================================================
def pack_batch_tokens(prefix_ids: List[int], suffix_ids: List[int], items_ids: List[List[int]]) -> bytes:
    n = len(items_ids)
    offsets = array.array("I", [0] * (n + 1))
    flat = array.array("i")
    cur = 0
    for i, seq in enumerate(items_ids):
        flat.extend(seq)
        cur += len(seq)
        offsets[i + 1] = cur

    hdr = struct.pack("<III", n, len(prefix_ids), len(suffix_ids))
    pfx_arr = array.array("i", prefix_ids)
    sfx_arr = array.array("i", suffix_ids)
    return hdr + pfx_arr.tobytes() + sfx_arr.tobytes() + offsets.tobytes() + flat.tobytes()


def unpack_batch_tokens(buf: bytes, expect_n: int) -> Tuple[List[str], List[int], List[int]]:
    if len(buf) < 4:
        raise RuntimeError(f"Short binary response: {len(buf)} bytes")
    (n,) = struct.unpack_from("<I", buf, 0)
    if n != expect_n:
        raise RuntimeError(f"Response batch size mismatch: got {n}, expected {expect_n}")
    pos = 4
    offs_sz = (n + 1) * 4
    out_offs = struct.unpack_from(f"<{n + 1}I", buf, pos)
    pos += offs_sz
    comp_toks = list(struct.unpack_from(f"<{n}i", buf, pos))
    pos += n * 4
    fin_codes = list(buf[pos : pos + n])
    pos += n
    utf8_buf = memoryview(buf)[pos:]
    if len(utf8_buf) != out_offs[n]:
        raise RuntimeError(f"UTF-8 payload length mismatch: {len(utf8_buf)} vs {out_offs[n]}")

    texts = [bytes(utf8_buf[out_offs[i] : out_offs[i + 1]]).decode("utf-8", errors="replace").strip() for i in range(n)]
    return texts, comp_toks, fin_codes


class KeepAliveClient:
    def __init__(self, host: str, port: int, timeout: float = 600.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.conn: Optional[http.client.HTTPConnection] = None

    def _connect(self):
        self.close()
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def post_batch_tokens(
        self, payload: bytes, expect_n: int, max_new_tokens: int, max_retries: int = 6
    ) -> Tuple[List[str], List[int], List[int]]:
        headers = {
            "Content-Type": "application/octet-stream",
            "Connection": "keep-alive",
            "X-Max-Tokens": str(max_new_tokens),
            "X-Skip-Special": "1",
        }
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                if self.conn is None:
                    self._connect()
                assert self.conn is not None
                self.conn.request("POST", "/batch_tokens", body=payload, headers=headers)
                resp = self.conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {data[:300]!r}")
                return unpack_batch_tokens(data, expect_n)
            except Exception as ex:
                last_err = ex
                self.close()
                time.sleep(min(2.0 * (attempt + 1), 10.0))
        raise RuntimeError(f"POST /batch_tokens failed after {max_retries} retries: {last_err}")

    def get_health(self) -> dict:
        c = http.client.HTTPConnection(self.host, self.port, timeout=10.0)
        try:
            c.request("GET", "/health")
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise RuntimeError(f"/health HTTP {r.status}: {body[:200]!r}")
            return json.loads(body.decode("utf-8"))
        finally:
            c.close()


# ============================================================================
# Row-Group State & Bucket Coordinator
# ============================================================================
@dataclass
class RowGroupState:
    bucket_name: str
    bucket_idx: int
    rg_idx: int
    num_rgs_in_bucket: int
    out_path: str
    tmp_path: str
    schema: pa.Schema
    table_non_caption_cols: List[pa.Array]
    caption_col_idx: int
    num_rows: int
    outputs: List[str]
    remaining_batches: int
    done_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    sent_rows: int = 0
    skipped_overlong: int = 0
    skipped_empty: int = 0
    empty_outputs: int = 0
    max_len_hits: int = 0
    total_prompt_tokens: int = 0
    total_output_tokens: int = 0


def write_readme(out_root: str, args):
    readme_path = os.path.join(out_root, "README.md")
    if os.path.exists(readme_path):
        return
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            "# DataComp Recaptions (English ~64-tok Summary — Gemma4-E4B-it Stage 6G-R2)\n\n"
            f"- Source: `{args.input_dir}`\n"
            "- Model: `/data/ai-models/google/gemma-4-E4B-it` (`SelAll-NVFP4 MinQKV-4L`, `NVFP4 KV`, `FP8 Embed/PLE`, `LM NVFP4`)\n"
            "- Prompt: `V3_2shot_cal` (exact 605-tok shared prefix, 592-tok page-aligned KV cache)\n"
            f"- Abnormal input guard: captions with `> {args.max_input_tokens}` tokens (or empty) are skipped (never sent to GPU), "
            "recorded in `skipped_overlong.jsonl`, and written as `\"\"` to preserve exact 1:1 row alignment.\n"
            "- Schema: Identical 7 columns to source (`caption_text` contains the concise ~40-48 word English summary).\n"
            "- Compression: Parquet ZSTD level 3, row-order & row-group aligned 1:1 with source buckets.\n"
        )


def run_holdout_gate(client: KeepAliveClient, tok: Tokenizer, prefix_ids: List[int], suffix_ids: List[int], args):
    """Pre-flight verification on Holdout-120 through the live anon_server `/batch_tokens` route."""
    import re
    from collections import Counter

    hold = json.load(open("/data/caption-sum-eval/en64/holdout_120.json"))
    m0 = json.load(open("/data/anon-gemma4/opt_state/stage2_holdout/m0_bf16.json"))
    m0_txts = [x["summary"].strip() if isinstance(x, dict) and "summary" in x else x.get("output", x.get("text", "")).strip() for x in m0]
    caps = [x["caption"] for x in hold]
    encs = [e.ids for e in tok.encode_batch(caps, add_special_tokens=False)]

    t0 = time.perf_counter()
    payload = pack_batch_tokens(prefix_ids, suffix_ids, encs)
    texts, comp_toks, fin_codes = client.post_batch_tokens(payload, len(encs), args.max_new_tokens)
    dt = time.perf_counter() - t0

    def wf1(a, b):
        ca = Counter(re.findall(r"[a-z0-9]+", a.lower()))
        cb = Counter(re.findall(r"[a-z0-9]+", b.lower()))
        if not ca or not cb:
            return 0.0
        inter = sum((ca & cb).values())
        return 2.0 * inter / (sum(ca.values()) + sum(cb.values())) if inter else 0.0

    f1s = [wf1(a, b) for a, b in zip(texts, m0_txts)]
    empties = sum(1 for t in texts if not t)
    truncs = sum(1 for t in texts if t and t[-1] not in '.!?"\')')
    avg_out = sum(comp_toks) / len(comp_toks)
    print(
        f"[HOLDOUT-120 LIVE SERVER GATE] {len(texts)} items in {dt:.3f}s ({len(texts)/dt:.1f} cap/s) | "
        f"mean_wordF1={sum(f1s)/len(f1s):.4f} | min_F1={min(f1s):.4f} | avg_out={avg_out:.1f} tok | "
        f"empty={empties} | trunc={truncs}",
        flush=True,
    )
    print(f"  [sample id=0 ] {texts[0]}", flush=True)
    print(f"  [sample id=12] {texts[12]}", flush=True)
    if empties > 0 or sum(f1s) / len(f1s) < 0.70:
        raise RuntimeError("Live Holdout-120 gate FAILED!")


def main():
    ap = argparse.ArgumentParser(description="High-throughput DataComp English caption summarization client")
    ap.add_argument("--server-url", default="http://127.0.0.1:18400")
    ap.add_argument("--input-dir", default="/data/datasets/datacomp-recap-qwen3p5-35b-a3b/data")
    ap.add_argument("--output-dir", default="/data/datasets/datacomp-recap-qwen3p5-35b-a3b-en64/data")
    ap.add_argument("--tokenizer-json", default="/data/ai-models/google/gemma-4-E4B-it/tokenizer.json")
    ap.add_argument("--prompts-py", default="/data/caption-sum-eval/en64/prompts_r3_final.py")
    ap.add_argument("--max-input-tokens", type=int, default=800,
                    help="Skip captions exceeding this token count (logged to skipped_overlong.jsonl, never sent)")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--prefetch-rgs", type=int, default=4)
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--no-sort-desc", action="store_true", help="Disable per-row-group descending length sorting")
    ap.add_argument("--start-bucket", type=int, default=0)
    ap.add_argument("--end-bucket", type=int, default=999999)
    ap.add_argument("--max-rgs", type=int, default=0, help="If >0, process only N row-groups total (smoke test)")
    ap.add_argument("--verify-holdout", action="store_true", help="Run live Holdout-120 gate before processing")
    ap.add_argument("--holdout-only", action="store_true", help="Run live Holdout-120 gate and exit")
    args = ap.parse_args()

    u = urlparse(args.server_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 18400

    # 1. Load fast Rust tokenizer & verify exact V3_2shot_cal prefix/suffix
    tok = Tokenizer.from_file(args.tokenizer_json)
    tok.no_truncation()
    tok.no_padding()
    _, prefix_ids, suffix_ids = build_gemma4_v3_prefix_suffix(tok, args.prompts_py)
    print(f"[client] Tokenizer ready | prefix={len(prefix_ids)} tok | suffix={len(suffix_ids)} tok | "
          f"max_input_tokens={args.max_input_tokens} | sort_desc={not args.no_sort_desc}", flush=True)

    # 2. Wait for anon_server health
    probe = KeepAliveClient(host, port)
    health = probe.get_health()
    print(f"[client] Connected to anon_server {args.server_url} | health={health}", flush=True)

    if args.verify_holdout or args.holdout_only:
        run_holdout_gate(probe, tok, prefix_ids, suffix_ids, args)
        if args.holdout_only:
            probe.close()
            return

    probe.close()

    # 3. Discover buckets & resume state
    os.makedirs(args.output_dir, exist_ok=True)
    out_root = os.path.dirname(os.path.normpath(args.output_dir))
    write_readme(out_root, args)
    skipped_log_path = os.path.join(out_root, "skipped_overlong.jsonl")
    progress_path = os.path.join(out_root, "progress.json")

    all_inputs = sorted(glob.glob(os.path.join(args.input_dir, "train-bucket-*.parquet")))
    if not all_inputs:
        raise RuntimeError(f"No train-bucket-*.parquet found in {args.input_dir}")

    total_buckets = len(all_inputs)
    selected: List[Tuple[int, str]] = []
    already_done_buckets = 0
    already_done_rows = 0
    total_dataset_rows = 0

    for idx, inp in enumerate(all_inputs):
        pf = pq.ParquetFile(inp)
        nrows = pf.metadata.num_rows
        total_dataset_rows += nrows
        bname = os.path.basename(inp)
        out_p = os.path.join(args.output_dir, bname)
        if os.path.exists(out_p) and os.path.getsize(out_p) > 0:
            already_done_buckets += 1
            already_done_rows += nrows
            continue
        if args.start_bucket <= idx < args.end_bucket:
            selected.append((idx, inp))

    print(
        f"[client] Dataset: {total_buckets} buckets ({total_dataset_rows:,} rows) | "
        f"already_done={already_done_buckets} ({already_done_rows:,} rows) | to_run={len(selected)}",
        flush=True,
    )
    if not selected:
        print("[client] Nothing to process — all selected buckets already completed!", flush=True)
        return

    # Shared state & shutdown flag
    stop_event = threading.Event()
    fatal_error: List[BaseException] = []
    error_lock = threading.Lock()

    def record_error(ex: BaseException):
        with error_lock:
            if not fatal_error:
                fatal_error.append(ex)
        stop_event.set()

    def on_sig(signum, _frame):
        print(f"\n[client] Signal {signum} received — draining cleanly...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    send_q: queue.Queue = queue.Queue(maxsize=max(args.concurrency * 4, 24))
    write_q: queue.Queue = queue.Queue(maxsize=args.prefetch_rgs + 2)
    rg_sem = threading.Semaphore(args.prefetch_rgs)
    skipped_log_lock = threading.Lock()

    # Live counters
    stats_lock = threading.Lock()
    t_session_start = time.perf_counter()
    completed_buckets = already_done_buckets
    total_rows_done = already_done_rows
    session_rows = 0
    session_sent_rows = 0
    session_skipped_overlong = 0
    session_skipped_empty = 0
    session_empty_outputs = 0
    session_max_len_hits = 0
    session_prompt_tokens = 0
    session_output_tokens = 0
    last_stat_t = t_session_start
    last_stat_rows = 0

    def write_progress(force_log: bool = False):
        nonlocal last_stat_t, last_stat_rows
        now = time.perf_counter()
        with stats_lock:
            elapsed = max(now - t_session_start, 1e-6)
            dt_win = max(now - last_stat_t, 1e-6)
            inst_cps = (session_rows - last_stat_rows) / dt_win
            avg_cps = session_rows / elapsed
            avg_out = (session_output_tokens / max(session_sent_rows, 1))
            avg_tot_tps = (session_prompt_tokens + session_output_tokens) / elapsed
            rem_rows = max(total_dataset_rows - total_rows_done, 0)
            eta_hours = (rem_rows / avg_cps / 3600.0) if avg_cps > 1.0 else 0.0
            payload = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "server_url": args.server_url,
                "completed_buckets": completed_buckets,
                "total_buckets": total_buckets,
                "total_rows_done": total_rows_done,
                "total_dataset_rows": total_dataset_rows,
                "progress_pct": round(100.0 * total_rows_done / max(total_dataset_rows, 1), 4),
                "session_rows": session_rows,
                "session_elapsed_sec": round(elapsed, 2),
                "inst_cap_per_sec": round(inst_cps, 2),
                "avg_cap_per_sec": round(avg_cps, 2),
                "avg_total_tok_per_sec": round(avg_tot_tps, 1),
                "avg_out_tokens": round(avg_out, 2),
                "eta_hours": round(eta_hours, 2),
                "eta_days": round(eta_hours / 24.0, 3),
                "quality": {
                    "sent_rows": session_sent_rows,
                    "skipped_overlong": session_skipped_overlong,
                    "skipped_empty": session_skipped_empty,
                    "empty_outputs": session_empty_outputs,
                    "max_len_hits": session_max_len_hits,
                },
            }
            if force_log or dt_win >= 5.0:
                last_stat_t = now
                last_stat_rows = session_rows

        tmp_p = progress_path + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_p, progress_path)
        if force_log:
            print(
                f"[progress] buckets={payload['completed_buckets']}/{payload['total_buckets']} "
                f"({payload['progress_pct']:.2f}%) | rows={payload['session_rows']:,} | "
                f"inst={payload['inst_cap_per_sec']:.1f} avg={payload['avg_cap_per_sec']:.1f} cap/s | "
                f"out={payload['avg_out_tokens']:.1f} tok | skip_overlong={session_skipped_overlong} | "
                f"empty_out={session_empty_outputs} | max_len={session_max_len_hits} | "
                f"ETA={payload['eta_days']:.2f}d",
                flush=True,
            )

    # ---- HTTP Worker Threads ----
    def http_worker(wid: int):
        nonlocal session_empty_outputs, session_max_len_hits, session_output_tokens
        cli = KeepAliveClient(host, port, timeout=600.0)
        try:
            while True:
                item = send_q.get()
                if item is None:
                    send_q.task_done()
                    break
                rg_state, orig_indices, payload = item
                try:
                    if stop_event.is_set() and fatal_error:
                        continue
                    texts, comp_toks, fin_codes = cli.post_batch_tokens(
                        payload, len(orig_indices), args.max_new_tokens
                    )
                    empties = 0
                    max_hits = 0
                    sum_out = 0
                    for k, r_i in enumerate(orig_indices):
                        t = texts[k]
                        rg_state.outputs[r_i] = t
                        if not t:
                            empties += 1
                        if fin_codes[k] == 2:  # FinishReason::Length (0=None, 1=Stop, 2=Length)
                            max_hits += 1
                        sum_out += comp_toks[k]

                    with rg_state.lock:
                        rg_state.empty_outputs += empties
                        rg_state.max_len_hits += max_hits
                        rg_state.total_output_tokens += sum_out
                        rg_state.remaining_batches -= 1
                        if rg_state.remaining_batches == 0:
                            rg_state.done_event.set()
                except BaseException as ex:
                    record_error(ex)
                    rg_state.done_event.set()
                finally:
                    send_q.task_done()
        finally:
            cli.close()

    # ---- Producer Thread (PyArrow read + Rust tokenize + abnormal filter + local desc sort) ----
    def producer():
        rgs_processed = 0
        char_guard = args.max_input_tokens * 12  # Fast pre-filter for extreme multi-KB garbage
        try:
            for b_idx, inp_path in selected:
                if stop_event.is_set():
                    break
                bname = os.path.basename(inp_path)
                out_path = os.path.join(args.output_dir, bname)
                tmp_path = out_path + ".tmp"
                pf = pq.ParquetFile(inp_path)
                schema = pf.schema_arrow
                cap_col_idx = schema.get_field_index("caption_text")
                img_id_idx = schema.get_field_index("stable_image_id")
                var_id_idx = schema.get_field_index("caption_variant_id")
                num_rgs = pf.num_row_groups
                if args.max_rgs > 0:
                    num_rgs = min(num_rgs, args.max_rgs - rgs_processed)

                global_row_base = 0
                for rg_i in range(num_rgs):
                    if stop_event.is_set():
                        break
                    rg_sem.acquire()
                    if stop_event.is_set():
                        rg_sem.release()
                        break

                    tbl = pf.read_row_group(rg_i)
                    nrows = tbl.num_rows
                    caps_list = tbl.column(cap_col_idx).to_pylist()
                    img_ids = tbl.column(img_id_idx).to_pylist() if img_id_idx >= 0 else None
                    var_ids = tbl.column(var_id_idx).to_pylist() if var_id_idx >= 0 else None
                    non_cap_cols = [tbl.column(c).combine_chunks() for c in range(tbl.num_columns) if c != cap_col_idx]

                    # Step 1: Pre-filter empty & extreme char-length rows BEFORE tokenizing
                    cand_indices: List[int] = []
                    cand_texts: List[str] = []
                    skipped_records: List[dict] = []
                    skipped_empty = 0
                    skipped_overlong = 0

                    for r_i, s in enumerate(caps_list):
                        if not s or not s.strip():
                            skipped_empty += 1
                            continue
                        if len(s) > char_guard:
                            skipped_overlong += 1
                            skipped_records.append({
                                "bucket": bname,
                                "row_group": rg_i,
                                "row_idx": global_row_base + r_i,
                                "rg_row_idx": r_i,
                                "stable_image_id": img_ids[r_i] if img_ids else "",
                                "caption_variant_id": var_ids[r_i] if var_ids else "",
                                "char_len": len(s),
                                "token_len": -1,
                                "reason": "char_len_exceeds_guard",
                            })
                            continue
                        cand_indices.append(r_i)
                        cand_texts.append(s)

                    # Step 2: Fast Rust batch tokenization (~24,000+ cap/s)
                    valid_pairs: List[Tuple[int, List[int]]] = []
                    tot_prompt_tok = 0
                    if cand_texts:
                        encs = tok.encode_batch(cand_texts, add_special_tokens=False)
                        pfx_sfx = len(prefix_ids) + len(suffix_ids)
                        for r_i, s, enc in zip(cand_indices, cand_texts, encs):
                            ids = enc.ids
                            tlen = len(ids)
                            if tlen == 0:
                                skipped_empty += 1
                                continue
                            if tlen > args.max_input_tokens:
                                skipped_overlong += 1
                                skipped_records.append({
                                    "bucket": bname,
                                    "row_group": rg_i,
                                    "row_idx": global_row_base + r_i,
                                    "rg_row_idx": r_i,
                                    "stable_image_id": img_ids[r_i] if img_ids else "",
                                    "caption_variant_id": var_ids[r_i] if var_ids else "",
                                    "char_len": len(s),
                                    "token_len": tlen,
                                    "reason": "overlong_input_tokens",
                                })
                                continue
                            valid_pairs.append((r_i, ids))
                            tot_prompt_tok += tlen + pfx_sfx

                    # Record abnormally long captions immediately to JSONL (NEVER sent to GPU)
                    if skipped_records:
                        with skipped_log_lock:
                            with open(skipped_log_path, "a", encoding="utf-8") as sf:
                                for rec in skipped_records:
                                    sf.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    # Step 3: Merged Request-Level Optimization — per-RG descending length sort (`desc`)
                    if not args.no_sort_desc and len(valid_pairs) > 1:
                        valid_pairs.sort(key=lambda x: len(x[1]), reverse=True)

                    # Step 4: Slice into HTTP `/batch_tokens` sub-batches & enqueue
                    bs = args.batch_size
                    batches: List[Tuple[List[int], bytes]] = []
                    for pos in range(0, len(valid_pairs), bs):
                        chunk = valid_pairs[pos : pos + bs]
                        idxs = [x[0] for x in chunk]
                        seqs = [x[1] for x in chunk]
                        batches.append((idxs, pack_batch_tokens(prefix_ids, suffix_ids, seqs)))

                    rg_state = RowGroupState(
                        bucket_name=bname,
                        bucket_idx=b_idx,
                        rg_idx=rg_i,
                        num_rgs_in_bucket=num_rgs,
                        out_path=out_path,
                        tmp_path=tmp_path,
                        schema=schema,
                        table_non_caption_cols=non_cap_cols,
                        caption_col_idx=cap_col_idx,
                        num_rows=nrows,
                        outputs=[""] * nrows,
                        remaining_batches=len(batches),
                        sent_rows=len(valid_pairs),
                        skipped_overlong=skipped_overlong,
                        skipped_empty=skipped_empty,
                        total_prompt_tokens=tot_prompt_tok,
                    )
                    if not batches:
                        rg_state.done_event.set()

                    write_q.put(rg_state)
                    for idxs, payload in batches:
                        send_q.put((rg_state, idxs, payload))

                    global_row_base += nrows
                    rgs_processed += 1
                    if args.max_rgs > 0 and rgs_processed >= args.max_rgs:
                        break
                if args.max_rgs > 0 and rgs_processed >= args.max_rgs:
                    break
        except BaseException as ex:
            record_error(ex)
        finally:
            for _ in range(args.concurrency):
                send_q.put(None)
            write_q.put(None)

    # ---- Ordered Atomic Parquet Writer Thread ----
    def writer():
        nonlocal completed_buckets, total_rows_done, session_rows, session_sent_rows
        nonlocal session_skipped_overlong, session_skipped_empty
        nonlocal session_empty_outputs, session_max_len_hits
        nonlocal session_prompt_tokens, session_output_tokens

        cur_writer: Optional[pq.ParquetWriter] = None
        cur_tmp: Optional[str] = None
        cur_out: Optional[str] = None
        cur_expected_rgs = 0
        cur_written_rgs = 0
        last_prog_t = time.perf_counter()

        try:
            while True:
                rg_state: Optional[RowGroupState] = write_q.get()
                if rg_state is None:
                    write_q.task_done()
                    break
                try:
                    rg_state.done_event.wait()
                    if fatal_error:
                        continue

                    if cur_writer is None:
                        cur_tmp = rg_state.tmp_path
                        cur_out = rg_state.out_path
                        cur_expected_rgs = rg_state.num_rgs_in_bucket
                        cur_written_rgs = 0
                        cur_writer = pq.ParquetWriter(
                            cur_tmp, rg_state.schema, compression="zstd", compression_level=args.zstd_level
                        )

                    # Reconstruct exact 7-column RecordBatch in 1:1 original row order
                    cap_arr = pa.array(rg_state.outputs, type=pa.string())
                    cols = list(rg_state.table_non_caption_cols)
                    cols.insert(rg_state.caption_col_idx, cap_arr)
                    batch = pa.RecordBatch.from_arrays(cols, schema=rg_state.schema)
                    cur_writer.write_batch(batch)
                    cur_written_rgs += 1

                    # Release heavy arrays immediately
                    rg_state.table_non_caption_cols.clear()
                    rg_state.outputs.clear()

                    with stats_lock:
                        total_rows_done += rg_state.num_rows
                        session_rows += rg_state.num_rows
                        session_sent_rows += rg_state.sent_rows
                        session_skipped_overlong += rg_state.skipped_overlong
                        session_skipped_empty += rg_state.skipped_empty
                        session_empty_outputs += rg_state.empty_outputs
                        session_max_len_hits += rg_state.max_len_hits
                        session_prompt_tokens += rg_state.total_prompt_tokens
                        session_output_tokens += rg_state.total_output_tokens

                    bucket_done = (cur_written_rgs == cur_expected_rgs)
                    if bucket_done:
                        cur_writer.close()
                        cur_writer = None
                        assert cur_tmp is not None and cur_out is not None
                        os.replace(cur_tmp, cur_out)
                        cur_tmp = cur_out = None
                        with stats_lock:
                            completed_buckets += 1
                        write_progress(force_log=True)
                        last_prog_t = time.perf_counter()
                    elif time.perf_counter() - last_prog_t >= 10.0:
                        write_progress(force_log=True)
                        last_prog_t = time.perf_counter()
                finally:
                    rg_sem.release()
                    write_q.task_done()
        except BaseException as ex:
            record_error(ex)
        finally:
            if cur_writer is not None:
                try:
                    cur_writer.close()
                except Exception:
                    pass
                # Never leave partial `.tmp` renamed as final `.parquet`!
                if cur_tmp and os.path.exists(cur_tmp):
                    try:
                        os.remove(cur_tmp)
                    except Exception:
                        pass

    workers = [threading.Thread(target=http_worker, args=(i,), daemon=True) for i in range(args.concurrency)]
    prod_t = threading.Thread(target=producer, daemon=True)
    writ_t = threading.Thread(target=writer, daemon=True)

    for w in workers:
        w.start()
    writ_t.start()
    prod_t.start()

    prod_t.join()
    for w in workers:
        w.join()
    writ_t.join()

    if fatal_error:
        print(f"[client] FATAL ERROR: {fatal_error[0]!r}", file=sys.stderr, flush=True)
        sys.exit(1)

    write_progress(force_log=True)
    print("[client] Finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
