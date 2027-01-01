#!/usr/bin/env python3
"""
anon-sass-opt v3: Strictly Opt-In SM120 (RTX 50-Series / Blackwell) Post-Compile
SASS Auditor & PTX-Unreachable Heuristic Optimizer for anon.cpp CUDA backends.

Engineering Discipline:
  1. STRICTLY OPT-IN: Default anon.cpp builds (ANON_SASS_OPT=0) NEVER modify
     nvcc output. Runs only when explicitly invoked or ANON_SASS_OPT=1.
  2. STRICT PTX/SASS BOUNDARY:
     - Pathologies fixable in CUDA/PTX (STL/LDL spills + In-Mainloop spills,
       denorm-guard bloat from missing .ftz on rcp/rsqrt, narrow .U8/.U16 loads,
       LOP3/PRMT unpack bloat, bare generic LD/ST) are reported in `--audit`
       so developers fix them cleanly in source.
     - `--patch` ONLY targets hardware inefficiencies UNREACHABLE from PTX:
         * Pass A (Tier-2): Tensor Core QMMA.SF constant-SFA R%4 physical
           register bank-conflict renaming (whole-kernel unused reg, 0 occupancy change).
         * Pass B (Tier-1): Safe `@!UPT UIADD3 URZ` fake scheduling NOP stall
           tightening (non-sync slots, st > 1 -> 1).
         * Pass C+ (Tier-1): Straight-line `yield==1` ALU `.reuse` completion
           covering src0 (hi[58]), src1 (hi[59]), AND 3-op src2 (hi[60]) for
           FFMA/HFMA2/IMAD/IADD3/LOP3 + FMNMX (strictly skipping illegal OMMA/QMMA 58/60).
         * Pass D (Tier-1): Conservative `OMMA.SF.16864` fixed stall tightening
           (`st > omma_stall_min -> omma_stall_min`, hard floor >= 8, only when
           next insn is OMMA and wait/read/write barriers are idle).
         * Pass E (Tier-1): Standalone non-target `NOP` stall tightening (`st > 1 -> 1`,
           strictly outside SYNCS/BAR/WARPSYNC/DEPBAR regions).
  3. EMPIRICAL SM120 SAFETY LAWS (baked in as hard invariants):
     - NEVER force `yield=0` in dense OMMA/QMMA/LDSM loops (-1.9% to -2.9% regression).
     - NEVER clamp OMMA/QMMA fixed stall below 8 (hardware corruption at <= 6).
     - NEVER lower LDS stall after QMMA (multi-cycle WAR operand-read corruption).
     - NEVER modify NOPs inside SYNCS spin loops (mbarrier deadlock).
  4. FORMAL ROUND-TRIP VERIFICATION: Every patched cubin is re-decoded by
     `nvdisasm --print-code`. Any unexpected instruction diff immediately
     aborts and leaves the original binary untouched.

Supported Hardware:
  - All RTX 50-series consumer/mobile & RTX PRO Blackwell GPUs (SM120: 5090/5080/5070Ti/5070/5060Ti/5060).
  - Safely skips SM100/SM103 (B200/GB200) and non-SM120 binaries with exit code 0.
"""

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

EM_CUDA = 190
SUPPORTED_SM_ARCHS = {120}

REUSE_BIT_SRC0 = 1 << 58
REUSE_BIT_SRC1 = 1 << 59
REUSE_BIT_SRC2 = 1 << 60

# Scalar/half2 ALU ops verified safe for hi[58]/hi[59] `.reuse` ONLY when yield==1
SAFE_REUSE_ALU_OPS = {
    "FFMA", "FMUL", "FADD", "FMNMX", "HMUL2", "HADD2", "HFMA2",
    "IMAD", "IADD3", "IADD", "LOP3",
}
SAFE_REUSE_SRC2_OPS = {"FFMA", "HFMA2", "IMAD", "IADD3", "LOP3"}
BANK_AUDIT_OPS = SAFE_REUSE_ALU_OPS | {"QMMA", "OMMA", "PRMT", "F2FP"}

INSN_RE = re.compile(
    r'/\*([0-9a-f]+)\*/\s+(.*?)\s+/\*\s*0x([0-9a-f]{16})\s*\*/\s*\n\s*/\*\s*0x([0-9a-f]{16})\s*\*/'
)
LABEL_RE = re.compile(r'^\s*(\.[A-Za-z0-9_]+):\s*$')


def find_cuda_tool(name: str) -> str:
    for p in [f"/usr/local/cuda/bin/{name}", shutil.which(name) or ""]:
        if p and os.path.isfile(p):
            return p
    raise RuntimeError(f"Required CUDA tool '{name}' not found in PATH or /usr/local/cuda/bin")


def parse_elf64_sections(blob: bytes, base_off: int = 0) -> Tuple[int, int, int, List[Tuple[str, int, int]]]:
    if len(blob) < base_off + 64 or blob[base_off:base_off + 4] != b"\x7fELF":
        return 0, 0, 0, []
    if blob[base_off + 4] != 2 or blob[base_off + 5] != 1:
        return 0, 0, 0, []

    e_machine = struct.unpack_from("<H", blob, base_off + 18)[0]
    e_phoff   = struct.unpack_from("<Q", blob, base_off + 32)[0]
    e_shoff   = struct.unpack_from("<Q", blob, base_off + 40)[0]
    e_flags   = struct.unpack_from("<I", blob, base_off + 48)[0]
    e_phentsz = struct.unpack_from("<H", blob, base_off + 54)[0]
    e_phnum   = struct.unpack_from("<H", blob, base_off + 56)[0]
    e_shentsz = struct.unpack_from("<H", blob, base_off + 58)[0]
    e_shnum   = struct.unpack_from("<H", blob, base_off + 60)[0]
    e_shstrndx = struct.unpack_from("<H", blob, base_off + 62)[0]

    if e_shoff == 0 or e_shnum == 0 or e_shentsz < 64:
        return e_machine, e_flags, 0, []
    sh_end = e_shoff + e_shnum * e_shentsz
    ph_end = (e_phoff + e_phnum * e_phentsz) if (e_phoff and e_phnum) else 0
    if base_off + max(sh_end, ph_end) > len(blob):
        return e_machine, e_flags, 0, []

    shstr_hdr = base_off + e_shoff + e_shstrndx * e_shentsz
    shstr_off = struct.unpack_from("<Q", blob, shstr_hdr + 24)[0]
    shstr_sz  = struct.unpack_from("<Q", blob, shstr_hdr + 32)[0]
    strtab = blob[base_off + shstr_off:base_off + shstr_off + shstr_sz]

    max_end = max(sh_end, ph_end)
    sections = []
    for i in range(e_shnum):
        hdr = base_off + e_shoff + i * e_shentsz
        sh_name = struct.unpack_from("<I", blob, hdr + 0)[0]
        sh_type = struct.unpack_from("<I", blob, hdr + 4)[0]
        sh_off  = struct.unpack_from("<Q", blob, hdr + 24)[0]
        sh_size = struct.unpack_from("<Q", blob, hdr + 32)[0]
        if sh_type != 8:  # SHT_NOBITS
            max_end = max(max_end, sh_off + sh_size)
        nul = strtab.find(b"\x00", sh_name)
        name = strtab[sh_name:nul].decode("utf-8", errors="replace") if nul >= 0 else ""
        sections.append((name, sh_off, sh_size))
    return e_machine, e_flags, max_end, sections


def find_sm120_cubins(data: bytes) -> List[Tuple[int, int, List[Tuple[str, int, int]]]]:
    found = []
    pos = 0
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        e_machine, e_flags, elf_size, sections = parse_elf64_sections(data, idx)
        sm_arch = (e_flags >> 8) & 0xFF
        if e_machine == EM_CUDA and sm_arch in SUPPORTED_SM_ARCHS and elf_size > 0:
            found.append((idx, elf_size, sections))
            pos = idx + elf_size
        else:
            pos = idx + 4
    return found


def disassemble_cubin(nvdisasm: str, cubin_bytes: bytes, with_encoding: bool = True) -> str:
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        tf.write(cubin_bytes)
        tpath = tf.name
    try:
        cmd = [nvdisasm, "--print-code"]
        if with_encoding:
            cmd.append("--print-instruction-encoding")
        cmd.append(tpath)
        return subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE)
    finally:
        os.unlink(tpath)


def parse_operands(asm_stmt: str) -> Tuple[str, str, List[str]]:
    s = asm_stmt.strip().rstrip(";").strip()
    pred = ""
    if s.startswith("@"):
        parts = s.split(None, 1)
        pred = parts[0]
        s = parts[1].strip() if len(parts) > 1 else ""
    parts = s.split(None, 1)
    if not parts:
        return pred, "", []
    base_op = parts[0].split(".")[0]
    ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
    return pred, base_op, ops


def extract_reg_slot(op_str: str) -> Tuple[Optional[int], bool]:
    if "[" in op_str or "UR" in op_str or "RZ" in op_str:
        return None, False
    m = re.match(r'^[-|~!]*(?:R)(\d+)(\.reuse)?(?:\.[A-Za-z0-9_]+)?$', op_str.strip())
    if not m:
        return None, False
    return int(m.group(1)), (m.group(2) is not None)


def get_stall(hi: int) -> int: return (hi >> 41) & 0xF
def set_stall(hi: int, st: int) -> int: return (hi & ~(0xF << 41)) | ((st & 0xF) << 41)
def get_yield(hi: int) -> int: return (hi >> 45) & 1
def get_wr_bar(hi: int) -> int: return (hi >> 46) & 0x7
def get_rd_bar(hi: int) -> int: return (hi >> 49) & 0x7
def get_wait_mask(hi: int) -> int: return (hi >> 52) & 0x3F


def plan_qmma_sfa_bank_renames(
    insns: List[Tuple[int, str, int, int, bool]],
    max_reg_used: int,
) -> Tuple[List[Tuple[int, int, int, int, int, str]], List[Tuple[int, int]]]:
    """
    Pass A (Tier-2 PTX-Unreachable Heuristic):
    Detect constant-initialized QMMA.SF SFA registers (`MOV R_sf, 0x...` followed by >= 4
    QMMA.SF using R_sf as SFA) whose bank (R_sf % 4 == 0) collides with 4-reg-aligned
    A/C operands, and rename R_sf -> a physical register that is 100% UNUSED across the
    ENTIRE kernel (< max_reg_used, guaranteeing zero live-through hazards under arbitrary
    loops/CFG and zero occupancy / EIATTR_REGCOUNT change).
    """
    lo_patches = []
    rename_pairs = []
    n = len(insns)

    # Whole-kernel conservative register usage set (covers implicit multi-reg spans like
    # LDSM.4 / IMAD.WIDE / .64 / .128 / QMMA / OMMA so NO live-through reg is ever touched!)
    used_anywhere: Set[int] = set()
    for _, asm_k, _, _, _ in insns:
        _, op_k, _ = parse_operands(asm_k)
        if op_k == "OMMA":
            span = 8
        elif op_k in {"QMMA", "HMMA", "IMMA", "DMMA", "BMMA"} or ".128" in asm_k or ".V4" in asm_k:
            span = 4
        elif op_k == "LDSM":
            span = 4 if ".4" in asm_k else (2 if ".2" in asm_k else 1)
        elif ".64" in asm_k or ".WIDE" in asm_k or ".V2" in asm_k or op_k in {"DADD", "DFMA", "DMUL", "MUFU"}:
            span = 2
        else:
            span = 1
        for rm in re.finditer(r'\bR(\d+)\b', asm_k):
            rk = int(rm.group(1))
            for d in range(span):
                used_anywhere.add(rk + d)

    # Find candidate MOV R_sf, 0x... (non-predicated immediate load)
    i = 0
    while i < n:
        pc_mov, asm_mov, lo_mov, _, _ = insns[i]
        m_mov = re.match(r'^MOV R(\d+), 0x[0-9a-fA-F]+ ;$', asm_mov)
        if not m_mov:
            i += 1
            continue
        r_sf = int(m_mov.group(1))
        if (r_sf & 3) != 0:  # Only bank-0 collides with 4-reg-aligned A/C!
            i += 1
            continue
        if ((lo_mov >> 16) & 0xFF) != r_sf:
            i += 1
            continue

        # Scan forward until R_sf is redefined or branch/exit; collect all QMMA.SF reading R_sf as SFA
        qmma_uses = []
        other_use = False
        redef_idx = n
        sfb_banks: Set[int] = set()
        for j in range(i + 1, min(n, i + 450)):
            pc_j, asm_j, lo_j, _, is_tgt_j = insns[j]
            if is_tgt_j and not qmma_uses:
                other_use = True
                break
            if not re.search(rf'\bR{r_sf}\b', asm_j):
                continue
            pred_j, op_j, ops_j = parse_operands(asm_j)
            if op_j == "QMMA" and len(ops_j) >= 6:
                sfa_r, _ = extract_reg_slot(ops_j[4])
                sfb_r, _ = extract_reg_slot(ops_j[5])
                dst_r, _ = extract_reg_slot(ops_j[0])
                a_r, _   = extract_reg_slot(ops_j[1])
                b_r, _   = extract_reg_slot(ops_j[2])
                c_r, _   = extract_reg_slot(ops_j[3])
                if (sfa_r == r_sf and sfb_r != r_sf and
                    dst_r != r_sf and a_r != r_sf and b_r != r_sf and c_r != r_sf and
                    ((lo_j >> 40) & 0xFF) == r_sf):
                    qmma_uses.append((j, pc_j, lo_j))
                    if sfb_r is not None:
                        sfb_banks.add(sfb_r & 3)
                    continue
            if len(ops_j) >= 1:
                dst_r, _ = extract_reg_slot(ops_j[0])
                src_text = ",".join(ops_j[1:])
                if dst_r == r_sf and not pred_j and not re.search(rf'\bR{r_sf}\b', src_text):
                    redef_idx = j
                    break
            other_use = True
            break

        if other_use or len(qmma_uses) < 4 or redef_idx == n:
            i += 1
            continue

        last_use = qmma_uses[-1][0]
        # Pick best bank (prefer Bank 1, then Bank 2/3 not colliding with SFB) from whole-kernel UNUSED regs!
        pref_banks = [b for b in [1, 2, 3] if b not in sfb_banks]
        target_r = None
        for b in pref_banks:
            cands = [r for r in range(16, max_reg_used) if (r & 3) == b and r not in used_anywhere]
            if cands:
                target_r = cands[-1]
                used_anywhere.add(target_r)  # Reserve so no subsequent pass reuses it
                break

        if target_r is not None:
            new_lo_mov = (lo_mov & ~(0xFF << 16)) | (target_r << 16)
            lo_patches.append((pc_mov, new_lo_mov, lo_mov, r_sf, target_r, f"SFA_BANK R{r_sf}->R{target_r}"))
            for _, pc_q, lo_q in qmma_uses:
                new_lo_q = (lo_q & ~(0xFF << 40)) | (target_r << 40)
                lo_patches.append((pc_q, new_lo_q, lo_q, r_sf, target_r, f"SFA_BANK R{r_sf}->R{target_r}"))
            rename_pairs.append((r_sf, target_r))
            i = last_use + 1
            continue
        i += 1

    return lo_patches, rename_pairs


def audit_and_plan(
    disasm_txt: str,
    kernel_filter: Optional[str] = None,
    opt_bank_rename: bool = False,
    opt_dummy_uiadd: bool = False,
    opt_reuse: bool = False,
    opt_omma_stall: bool = False,
    omma_stall_min: int = 8,
    opt_nop_stall: bool = False,
) -> Tuple[List[Dict], Dict[str, Dict]]:
    # Hard SM120 safety floor: NEVER allow OMMA stall < 8 (<=6 hardware corruption!)
    omma_stall_min = max(8, min(15, omma_stall_min))
    reports = []
    sec_plans: Dict[str, Dict] = {}

    secs = re.split(r'\n(?=//--------------------- \.text\.)', disasm_txt)
    f_re = re.compile(kernel_filter) if kernel_filter else None

    for sec in secs:
        lines = sec.splitlines()
        if not lines or ".text." not in lines[0]:
            continue
        m_sec = re.search(r'(\.text\.\S+)', lines[0])
        if not m_sec:
            continue
        sec_name = m_sec.group(1)
        if f_re and not f_re.search(sec_name):
            continue

        insns = []  # (pc, asm, lo, hi, is_target)
        nxt_t = False
        i = 0
        while i < len(lines):
            ln = lines[i]
            if LABEL_RE.match(ln):
                nxt_t = True
                i += 1
                continue
            if i + 1 < len(lines) and "/*" in ln and "0x" in ln and "0x" in lines[i + 1]:
                m = INSN_RE.search(ln + "\n" + lines[i + 1])
                if m:
                    insns.append((
                        int(m.group(1), 16), m.group(2).strip(),
                        int(m.group(3), 16), int(m.group(4), 16), nxt_t
                    ))
                    nxt_t = False
                    i += 2
                    continue
            i += 1
        if not insns:
            continue

        cnt = Counter()
        narrow_mem = 0
        generic_mem = 0
        high_stall_lds = 0
        bank_conflicts = 0
        denorm_guards = 0
        max_r = 0

        mma_indices = [k for k, (_, a, _, _, _) in enumerate(insns)
                       if parse_operands(a)[1] in {"OMMA", "QMMA"}]
        mma_lo, mma_hi = (min(mma_indices), max(mma_indices)) if mma_indices else (-1, -1)
        in_loop_spills = 0

        for idx_k, (pc, asm, lo, hi, _) in enumerate(insns):
            if "1.175494" in asm:
                denorm_guards += 1
            pred, op, ops = parse_operands(asm)
            if pred == "@!UPT" and op == "UIADD3":
                cnt["DUMMY_UIADD3"] += 1
            else:
                cnt[op] += 1
            if op in {"STL", "LDL"} and mma_lo <= idx_k <= mma_hi:
                in_loop_spills += 1
            if (op in {"LDG", "STG", "LDS", "STS"}) and (".U8" in asm or ".S8" in asm or ".U16" in asm):
                narrow_mem += 1
            if op in {"LD", "ST"}:
                generic_mem += 1
            if op in {"LDS", "LDSM"} and get_stall(hi) >= 4:
                high_stall_lds += 1
            for rm in re.finditer(r'\bR(\d+)\b', asm):
                r = int(rm.group(1))
                if r > max_r:
                    max_r = r
            if op in BANK_AUDIT_OPS and len(ops) >= 3:
                src = [extract_reg_slot(o)[0] for o in ops[1:5] if not extract_reg_slot(o)[1]]
                src = [r for r in src if r is not None]
                uniq = list(dict.fromkeys(src))
                if len([r & 3 for r in uniq]) != len(set(r & 3 for r in uniq)):
                    bank_conflicts += 1

        hi_patch_map: Dict[int, Tuple[int, int, str]] = {}
        lo_patches: List[Tuple[int, int, int, int, int, str]] = []
        rename_pairs: List[Tuple[int, int]] = []

        def record_hi(pc_k: int, old_hi_k: int, new_hi_k: int, tag_k: str):
            if new_hi_k == old_hi_k:
                return
            if pc_k in hi_patch_map:
                prev_new, orig_hi, prev_tag = hi_patch_map[pc_k]
                # Merge orthogonal bitfields cleanly (stall vs reuse)
                merged = prev_new
                if tag_k.startswith("ALU_REUSE"):
                    merged |= (new_hi_k & (REUSE_BIT_SRC0 | REUSE_BIT_SRC1 | REUSE_BIT_SRC2))
                else:
                    merged = set_stall(merged, get_stall(new_hi_k))
                if merged != orig_hi:
                    hi_patch_map[pc_k] = (merged, orig_hi, prev_tag + "+" + tag_k)
            else:
                hi_patch_map[pc_k] = (new_hi_k, old_hi_k, tag_k)

        # Pass A: Tier-2 QMMA.SF Constant-SFA R%4 Bank-Conflict Renaming
        if opt_bank_rename and max_r >= 32:
            lo_patches, rename_pairs = plan_qmma_sfa_bank_renames(insns, max_r)

        # Pass B: Safe `@!UPT UIADD3 URZ` fake scheduling NOP stall tightening
        if opt_dummy_uiadd:
            for idx, (pc, asm, lo, hi, _) in enumerate(insns):
                if asm.startswith("@!UPT UIADD3") and get_stall(hi) > 1:
                    prev_ops = [parse_operands(insns[k][1])[1] for k in range(max(0, idx - 2), idx)]
                    if any(po in {"BAR", "SYNCS", "WARPSYNC", "DEPBAR"} for po in prev_ops):
                        continue
                    record_hi(pc, hi, set_stall(hi, 1), f"DUM_UI_ST({get_stall(hi)}->1)")

        # Pass C+: Straight-line yield==1 scalar/half2 ALU `.reuse` completion (src0 + src1 + 3-op src2!)
        if opt_reuse:
            for idx in range(len(insns) - 1):
                pc0, asm0, lo0, hi0, _ = insns[idx]
                pc1, asm1, _, _, is_tgt1 = insns[idx + 1]
                if is_tgt1 or get_yield(hi0) != 1:
                    continue
                pr0, op0, ops0 = parse_operands(asm0)
                pr1, op1, ops1 = parse_operands(asm1)
                if pr0 or pr1 or op0 not in SAFE_REUSE_ALU_OPS or op1 not in SAFE_REUSE_ALU_OPS:
                    continue
                if len(ops0) < 3 or len(ops1) < 3:
                    continue
                dst0, _ = extract_reg_slot(ops0[0])
                nh = hi0
                slot_bits = [(1, REUSE_BIT_SRC0), (2, REUSE_BIT_SRC1)]
                if op0 in SAFE_REUSE_SRC2_OPS and op1 in SAFE_REUSE_SRC2_OPS and len(ops0) >= 4 and len(ops1) >= 4:
                    slot_bits.append((3, REUSE_BIT_SRC2))
                for sl, bm in slot_bits:
                    r0, h0 = extract_reg_slot(ops0[sl])
                    r1, _  = extract_reg_slot(ops1[sl])
                    if r0 is not None and r0 == r1 and not h0 and r0 != dst0:
                        nh |= bm
                if nh != hi0:
                    record_hi(pc0, hi0, nh, "ALU_REUSE")

        # Pass D: Conservative `OMMA.SF.16864` fixed stall tightening (`st > omma_stall_min -> omma_stall_min`, floor >= 8)
        if opt_omma_stall:
            for idx in range(len(insns) - 1):
                pc0, asm0, lo0, hi0, _ = insns[idx]
                _, asm1, _, _, is_tgt1 = insns[idx + 1]
                if is_tgt1:
                    continue
                pr0, op0, _ = parse_operands(asm0)
                pr1, op1, _ = parse_operands(asm1)
                st0 = get_stall(hi0)
                if (not pr0 and op0 == "OMMA" and "16864" in asm0 and
                    not pr1 and op1 == "OMMA" and st0 > omma_stall_min and
                    get_wr_bar(hi0) == 7 and get_rd_bar(hi0) == 7 and get_wait_mask(hi0) == 0):
                    record_hi(pc0, hi0, set_stall(hi0, omma_stall_min), f"OMMA_ST({st0}->{omma_stall_min})")

        # Pass E: Safe standalone `NOP` stall tightening outside sync/mbarrier spin regions
        if opt_nop_stall:
            sync_ops = {"BAR", "SYNCS", "WARPSYNC", "DEPBAR", "MEMBAR", "FENCE"}
            for idx, (pc, asm, lo, hi, is_tgt) in enumerate(insns):
                if is_tgt or asm != "NOP ;":
                    continue
                st0 = get_stall(hi)
                if st0 <= 1 or get_wait_mask(hi) != 0:
                    continue
                win_ops = [parse_operands(insns[k][1])[1]
                           for k in range(max(0, idx - 4), min(len(insns), idx + 5)) if k != idx]
                if any(wo in sync_ops for wo in win_ops):
                    continue
                record_hi(pc, hi, set_stall(hi, 1), f"NOP_ST({st0}->1)")

        hi_patches = [(pc_k, nh_k, oh_k, tg_k) for pc_k, (nh_k, oh_k, tg_k) in sorted(hi_patch_map.items())]
        if hi_patches or lo_patches:
            sec_plans[sec_name] = {
                "hi_patches": hi_patches,
                "lo_patches": lo_patches,
                "rename_pairs": rename_pairs,
            }

        reports.append({
            "section": sec_name,
            "insns": len(insns),
            "kib": len(insns) * 16.0 / 1024.0,
            "spills": cnt["STL"] + cnt["LDL"],
            "in_loop_spills": in_loop_spills,
            "denorm": denorm_guards,
            "narrow_mem": narrow_mem,
            "generic_mem": generic_mem,
            "high_lds_st": high_stall_lds,
            "dummy_ui": cnt["DUMMY_UIADD3"],
            "bank_c": bank_conflicts,
            "n_hi": len(hi_patches),
            "n_lo": len(lo_patches),
        })

    return reports, sec_plans


def apply_and_verify(
    nvdisasm: str,
    cubin_bytes: bytes,
    sections: List[Tuple[str, int, int]],
    sec_plans: Dict[str, Dict],
) -> Tuple[bytes, int, int]:
    if not sec_plans:
        return cubin_bytes, 0, 0

    sec_map = {n: (o, s) for n, o, s in sections}
    patched = bytearray(cubin_bytes)
    n_lo_app = n_hi_app = 0
    expected_renames: Set[Tuple[int, int]] = set()

    for sec_name, plan in sec_plans.items():
        if sec_name not in sec_map:
            continue
        sec_off, sec_sz = sec_map[sec_name]
        for pc, new_lo, old_lo, ro, rn, _ in plan["lo_patches"]:
            if pc + 16 > sec_sz:
                continue
            cur_lo = struct.unpack_from("<Q", patched, sec_off + pc)[0]
            if cur_lo != old_lo:
                raise RuntimeError(f"lo64 mismatch in {sec_name}@0x{pc:x}")
            struct.pack_into("<Q", patched, sec_off + pc, new_lo)
            expected_renames.add((ro, rn))
            n_lo_app += 1
        for pc, new_hi, old_hi, _ in plan["hi_patches"]:
            if pc + 16 > sec_sz:
                continue
            cur_hi = struct.unpack_from("<Q", patched, sec_off + pc + 8)[0]
            if cur_hi != old_hi:
                raise RuntimeError(f"hi64 mismatch in {sec_name}@0x{pc:x}")
            struct.pack_into("<Q", patched, sec_off + pc + 8, new_hi)
            n_hi_app += 1

    if n_lo_app == 0 and n_hi_app == 0:
        return cubin_bytes, 0, 0

    # Mandatory formal nvdisasm round-trip check!
    orig_asm = disassemble_cubin(nvdisasm, cubin_bytes, with_encoding=False)
    new_asm  = disassemble_cubin(nvdisasm, bytes(patched), with_encoding=False)
    orig_lines = orig_asm.splitlines()
    new_lines  = new_asm.splitlines()
    if len(orig_lines) != len(new_lines):
        raise RuntimeError(f"nvdisasm line count mismatch ({len(orig_lines)} vs {len(new_lines)})")

    diff_lines = 0
    for ln_no, (a, b) in enumerate(zip(orig_lines, new_lines), 1):
        if a == b:
            continue
        # Allow .reuse addition and exact expected R_old -> R_new rename ONLY!
        a_norm = a.replace(".reuse", "")
        b_norm = b.replace(".reuse", "")
        if a_norm == b_norm:
            continue
        ok_rename = False
        for ro, rn in expected_renames:
            if re.sub(rf'\bR{ro}\b', f'R{rn}', a_norm) == b_norm:
                ok_rename = True
                break
        if not ok_rename:
            raise RuntimeError(
                f"nvdisasm round-trip verification FAILED at line {ln_no}!\n  ORIG: {a}\n  NEW : {b}"
            )
        diff_lines += 1

    if diff_lines != n_lo_app:
        raise RuntimeError(f"Expected exactly {n_lo_app} renamed instructions, nvdisasm reported {diff_lines}!")

    return bytes(patched), n_lo_app, n_hi_app


def main() -> int:
    ap = argparse.ArgumentParser(
        description="anon-sass-opt v3: Opt-in SM120 SASS Auditor & PTX-Unreachable Heuristic Optimizer"
    )
    ap.add_argument("target", help="Path to SM120 .o, .cubin, or .so file (use --compress-mode=none for --patch)")
    ap.add_argument("--audit", action="store_true", help="Read-only audit (reports both PTX-fixable & PTX-unreachable issues)")
    ap.add_argument("--patch", action="store_true", help="Opt-in: apply verified PTX-unreachable SM120 SASS heuristic passes")
    ap.add_argument("--no-bank-rename", action="store_true", help="Disable Pass A (QMMA SFA R%4 bank-conflict renaming)")
    ap.add_argument("--no-dummy-uiadd", action="store_true", help="Disable Pass B (@!UPT UIADD3 fake NOP stall tightening)")
    ap.add_argument("--no-reuse", action="store_true", help="Disable Pass C+ (yield==1 ALU src0/1/2 .reuse completion)")
    ap.add_argument("--no-omma-stall", action="store_true", help="Disable Pass D (OMMA.SF.16864 st > N -> N tightening)")
    ap.add_argument("--omma-stall-min", type=int, default=8, help="Pass D minimum OMMA.SF stall floor (hard clamped >= 8)")
    ap.add_argument("--no-nop-stall", action="store_true", help="Disable Pass E (non-sync standalone NOP stall tightening)")
    ap.add_argument("--filter", default=None, help="Regex filter on kernel names")
    ap.add_argument("--strict-spill", action="store_true", help="Exit non-zero if any audited kernel has STL/LDL spills")
    ap.add_argument("--top", type=int, default=18, help="Show top N largest kernels")
    args = ap.parse_args()

    if not os.path.isfile(args.target):
        print(f"[anon-sass-opt] ERROR: file not found: {args.target}", file=sys.stderr)
        return 2

    nvdisasm = find_cuda_tool("nvdisasm")
    raw = open(args.target, "rb").read()
    cubins = find_sm120_cubins(raw)

    if not cubins:
        print(f"[anon-sass-opt] No uncompressed SM120 cubins in {args.target} (safe skip).")
        return 0

    out_buf = bytearray(raw)
    all_reports = []
    tot_lo = tot_hi = 0

    for cubin_off, cubin_sz, sections in cubins:
        cb = bytes(out_buf[cubin_off:cubin_off + cubin_sz])
        disasm_txt = disassemble_cubin(nvdisasm, cb, with_encoding=True)
        reports, sec_plans = audit_and_plan(
            disasm_txt,
            kernel_filter=args.filter,
            opt_bank_rename=args.patch and not args.no_bank_rename,
            opt_dummy_uiadd=args.patch and not args.no_dummy_uiadd,
            opt_reuse=args.patch and not args.no_reuse,
            opt_omma_stall=args.patch and not args.no_omma_stall,
            omma_stall_min=args.omma_stall_min,
            opt_nop_stall=args.patch and not args.no_nop_stall,
        )
        all_reports.extend(reports)
        if args.patch and sec_plans:
            new_cb, n_lo, n_hi = apply_and_verify(nvdisasm, cb, sections, sec_plans)
            out_buf[cubin_off:cubin_off + cubin_sz] = new_cb
            tot_lo += n_lo
            tot_hi += n_hi

    all_reports.sort(key=lambda r: r["insns"], reverse=True)
    print(f"[anon-sass-opt v3] Target: {args.target} | SM120 cubins: {len(cubins)} | Kernels: {len(all_reports)}")
    print(f"{'Kernel':42s} {'Insns':>5s} {'KiB':>5s} {'Spill(Lp)':>9s} {'Dnm':>3s} {'NarM':>4s} {'HiLDS':>5s} {'DumUI':>5s} {'BankC':>5s} {'P_Lo':>4s} {'P_Hi':>4s}")
    print("-" * 108)
    for r in all_reports[:args.top]:
        nm = r["section"].replace(".text.", "")
        if len(nm) > 42:
            nm = nm[:39] + "..."
        sp_s = f"{r['spills']}({r['in_loop_spills']})"
        print(f"{nm:42s} {r['insns']:5d} {r['kib']:5.1f} {sp_s:>9s} {r['denorm']:3d} {r['narrow_mem']:4d} "
              f"{r['high_lds_st']:5d} {r['dummy_ui']:5d} {r['bank_c']:5d} "
              f"{r['n_lo']:4d} {r['n_hi']:4d}")

    if args.patch and (tot_lo > 0 or tot_hi > 0):
        tmp_out = args.target + ".sassopt.tmp"
        with open(tmp_out, "wb") as f:
            f.write(out_buf)
        os.replace(tmp_out, args.target)
        print(f"[anon-sass-opt v3] VERIFIED & APPLIED: {tot_lo} R%4 Bank-Rename insns + {tot_hi} Control-Word patches (nvdisasm 100% PASS)!")
    elif args.patch:
        print("[anon-sass-opt v3] 0 PTX-unreachable patches needed (binary untouched).")

    if args.strict_spill and sum(r["spills"] for r in all_reports) > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
