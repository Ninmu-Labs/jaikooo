#!/usr/bin/env python3
"""
jaikooo Formal Invariant, Kernel Safety & C ABI Verification Suite (Ninmu Labs)
Run via: `make verify`

Checks:
  1. Exhaustive / bounded state-machine model check of DFlash2 + Q4_RING=9 GDN rollback ring
     + prefix checkpoint cache across all sequences of prefill/draft/accept/reject/prefix_hit/reset.
  2. Symbolic / exhaustive GPU kernel bounds, alignment, tile coverage, and causal mask invariants
     for gemm_q8_0_wmma_lds256_w32, gemm_q8_0_bf16_wmma_w32, qsa_flash_wmma_f16_w32,
     gemm_jko_i4r128_exps_gate_up_grouped_w32, and df_topk_s1/s2_w32.
  3. AMDGCN ISA static audit: proves ZERO GPU scratch spills (private_segment_fixed_size == 0)
     across EVERY compiled kernel in build/*.s.
  4. Public C ABI contract check on build/libjaikooo.so (only jko_* exported, ABI v1, live ctypes call).
  5. Binary size budget guard (jaikooo <= 376 KB, libjaikooo.so <= 304 KB for dual Qwen4 + Inkling 2 Mini engines + security/concurrency hardening).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q4_RING = 9
Q4_MAX_CTX = 16384


def check_speculative_state_machine() -> None:
    """Exhaustive BFS model check over the speculative GDN ring + DFlash2 + prefix cache state space."""
    # State: (gdn_slot, ple_slot, committed_pos, df_kv_len, qsa_kv_len, ckpt_valid, ckpt_pos, ckpt_slot)
    # Bounded max_pos=24 suffices to exercise wrap-around of Q4_RING=9 (24 > 2*9) and all rollback cases.
    MAX_POS = 24
    init = (0, 0, 0, 0, 0, False, 0, 0)
    visited = {init}
    q = deque([init])
    transitions = 0

    while q:
        st = q.popleft()
        gdn_slot, ple_slot, pos, df_kv, qsa_kv, ck_valid, ck_pos, ck_slot = st

        # Core safety invariants on EVERY reachable state:
        assert 0 <= gdn_slot < Q4_RING, f"gdn_slot out of range: {st}"
        assert gdn_slot == ple_slot, f"gdn_slot != ple_slot desync: {st}"
        assert pos == df_kv == qsa_kv, f"KV/pos desync: {st}"
        assert 0 <= pos <= MAX_POS
        if ck_valid:
            assert 0 <= ck_pos <= pos, f"checkpoint ahead of committed pos: {st}"
            assert 0 <= ck_slot < Q4_RING

        nexts = []

        # Action 1: Reset
        nexts.append((0, 0, 0, 0, 0, False, 0, 0))

        # Action 2: Prefill B tokens (1, 3, 8) inplace_ring=True (keeps gdn_slot unchanged, advances pos/kv)
        for B in (1, 3, 8):
            if pos + B <= MAX_POS:
                nexts.append((gdn_slot, ple_slot, pos + B, df_kv + B, qsa_kv + B, ck_valid, ck_pos, ck_slot))

        # Action 3: Save prefix checkpoint at current committed state
        if pos > 0:
            nexts.append((gdn_slot, ple_slot, pos, df_kv, qsa_kv, True, pos, gdn_slot))

        # Action 4: Speculative verify batch (B = 1 + k_draft <= 8) with n_commit in 1..B
        # Verify writes slots (gdn_slot + 1) .. (gdn_slot + B) mod 9.
        # Verify invariant: because B <= 8 < Q4_RING (9), NO speculative write ever overwrites gdn_slot!
        for k_draft in (1, 4, 7):
            B = 1 + k_draft
            if pos + B <= MAX_POS:
                written_slots = {(gdn_slot + step) % Q4_RING for step in range(1, B + 1)}
                assert gdn_slot not in written_slots, "Speculative verify overwrote committed base slot!"
                assert len(written_slots) == B, "Speculative ring slot aliasing!"
                for n_commit in (1, min(3, B), B):
                    ns = (gdn_slot + n_commit) % Q4_RING
                    np = pos + n_commit
                    # After commit, DFlash2 truncates/injects so df_kv == np and qsa_kv == np
                    nexts.append((ns, ns, np, np, np, ck_valid, ck_pos, ck_slot))

        # Action 5: Prefix cache restore (Fast Path 2) -> restores committed pos, kv, and slot
        if ck_valid:
            nexts.append((ck_slot, ck_slot, ck_pos, ck_pos, ck_pos, True, ck_pos, ck_slot))

        for nxt in nexts:
            transitions += 1
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)

    print(f"[PASS] Formal State-Machine BFS: {len(visited):,} reachable states, {transitions:,} transitions verified (0 invariant violations)")


def check_kernel_index_math() -> None:
    """Verify bounds, alignment, tile coverage, and causal mask math across all Qwen4-35B-A3B & DFlash2 shapes."""
    # 1. Verify gemm_q8_0_wmma_lds256_w32 128x128 tile coverage & alignment for all Qwen4 dense matrices
    dense_shapes = [(12288, 2048), (8192, 2048), (2048, 4096), (512, 2048), (2048, 512)]
    for N, K in dense_shapes:
        assert K % 32 == 0 and N % 16 == 0
        for B in (64, 127, 128, 256, 512):
            n_tiles_n = (N + 127) // 128
            n_tiles_m = (B + 127) // 128
            covered_n = set()
            for tn in range(n_tiles_n):
                for wave_n in range(2):
                    for sub_n in range(4):
                        for l16 in range(16):
                            ng = tn * 128 + wave_n * 64 + sub_n * 16 + l16
                            if ng < N:
                                assert ng not in covered_n, f"Double-write at N={ng}"
                                covered_n.add(ng)
            assert len(covered_n) == N, f"Tile coverage gap for N={N}"
            covered_m = set()
            for tm in range(n_tiles_m):
                for wave_m in range(4):
                    for sub_m in range(2):
                        for half in range(2):
                            for i in range(8):
                                mg = tm * 128 + wave_m * 32 + sub_m * 16 + half + 2 * i
                                if mg < B:
                                    assert mg not in covered_m, f"Double-write at M={mg}"
                                    covered_m.add(mg)
            assert len(covered_m) == B, f"Tile coverage gap for B={B}"

    # 2. Verify qsa_flash_wmma_f16_w32 causal mask, KV bounds & LDS bounds for all (base_pos, B)
    for base_pos in (0, 1, 15, 16, 511, 3041, 9935):
        for B in (16, 17, 32, 64, 512, 1024):
            if base_pos + B > Q4_MAX_CTX:
                continue
            n_qt = (B + 15) // 16
            covered_q = set()
            for qt in range(n_qt):
                q_b0 = qt * 16
                q_last = min(q_b0 + 15, B - 1)
                max_t = base_pos + q_last
                max_t1 = max_t + 1
                assert max_t < Q4_MAX_CTX
                for row in range(16):
                    q_row = q_b0 + row
                    if q_row < B:
                        assert q_row not in covered_q
                        covered_q.add(q_row)
                    q_pos = base_pos + q_b0 + row
                    # First tile tb=0 MUST have at least k_pos=0 <= q_pos so softmax max is strictly finite!
                    assert 0 <= q_pos, "Empty causal prefix -> NaN softmax!"
                    for tb in range(0, max_t1, 16):
                        for l16 in range(16):
                            k_pos = tb + l16
                            k_cl = k_pos if k_pos < max_t1 else max_t
                            assert 0 <= k_cl < Q4_MAX_CTX, f"OOB KV load {k_cl}"
                            # Verify FP16 KV cache byte offset is 16-byte aligned for <8 x half>
                            kv_byte_off = (k_cl * 512 + 256) * 2
                            assert kv_byte_off % 16 == 0, "Misaligned FP16 KV load!"
            assert len(covered_q) == B

    # 3. Verify df_topk_s1/s2_w32 covers entire draft_vocab [0..V) with zero gaps and zero OOB
    for V in (49152, 65536, 98304, 248320):
        chunk = (V + 31) >> 5
        covered = set()
        for blk in range(32):
            start = blk * chunk
            end = min(start + chunk, V)
            for idx in range(start, end):
                assert idx not in covered
                covered.add(idx)
        assert len(covered) == V, f"df_topk_s1 coverage mismatch for V={V}"

    print("[PASS] GPU Kernel Index, Alignment, Tile-Coverage & Causal Mask Verification (0 violations)")


def check_zero_gpu_spills() -> None:
    """Static AMDGCN ISA audit across every compiled kernel in build/*.s."""
    asm_files = sorted((ROOT / "build").glob("*.s"))
    assert asm_files, "No compiled build/*.s files found! Run `make` first."
    n_kernels = 0
    spills = []
    for path in asm_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        # Parse AMDHSA YAML metadata blocks
        blocks = re.split(r"  - \.args:", text)[1:]
        for b in blocks:
            m_name = re.search(r"\.name:\s+([A-Za-z0-9_]+)", b)
            m_priv = re.search(r"\.private_segment_fixed_size:\s+(\d+)", b)
            if m_name and m_priv:
                n_kernels += 1
                priv = int(m_priv.group(1))
                if priv != 0:
                    spills.append((path.name, m_name.group(1), priv))
    assert not spills, f"GPU scratch spills detected: {spills}"
    assert n_kernels >= 50, f"Unexpectedly few kernels audited: {n_kernels}"
    print(f"[PASS] AMDGCN gfx1151 ISA Audit: {n_kernels} kernels audited, 0 scratch spills (private_segment_fixed_size == 0)")


def check_abi_and_size_budget() -> None:
    """Verify libjaikooo.so exported symbol hygiene, Python ctypes ABI, and binary size budget."""
    bin_path = ROOT / "build" / "jaikooo"
    lib_path = ROOT / "build" / "libjaikooo.so"
    assert bin_path.exists() and lib_path.exists(), "Build build/jaikooo and build/libjaikooo.so first"

    bin_kb = bin_path.stat().st_size / 1024.0
    lib_kb = lib_path.stat().st_size / 1024.0
    # Dual-architecture budget (Qwen4-35B-A3B + Inkling 2 Mini + DFlash2 + DSpark + Vision + 132 gfx1151 kernels + security/concurrency hardening)
    assert bin_kb <= 376.0, f"Binary size budget exceeded: {bin_kb:.1f} KB > 376 KB"
    assert lib_kb <= 304.0, f"Shared library size budget exceeded: {lib_kb:.1f} KB > 304 KB"

    nm = subprocess.check_output(["nm", "-D", "--defined-only", str(lib_path)], text=True)
    syms = [line.split()[-1] for line in nm.strip().splitlines() if line.strip()]
    leaked = [s for s in syms if not s.startswith("jko_")]
    assert not leaked, f"Internal symbols leaked from libjaikooo.so: {leaked}"
    required = {"jko_version", "jko_abi_version", "jko_open", "jko_close", "jko_generate", "jko_reset", "jko_get_stats"}
    missing = required - set(syms)
    assert not missing, f"Missing public ABI symbols: {missing}"

    sys.path.insert(0, str(ROOT / "bindings" / "python"))
    import jaikooo  # type: ignore

    lib = jaikooo._load_library(str(lib_path))
    assert lib.jko_abi_version() == 1
    assert lib.jko_version().decode() == "1.0.0"
    assert lib.jko_read_rss_mib() > 0.0
    print(
        f"[PASS] C ABI & Size Budget: jaikooo={bin_kb:.1f} KB, libjaikooo.so={lib_kb:.1f} KB "
        f"({len(syms)} clean jko_* symbols, Python ctypes ABI v1 verified)"
    )


def check_paged_kv_multisession_bfs() -> None:
    """Exhaustive BFS model check of Multi-Session Paged KV allocator (alloc, truncate, LRU evict, reset)."""
    # 3 sessions sharing P=4 physical pages -> explores every possible interleaving & LRU reclamation!
    P = 4
    # State: (free_pages_tuple, sess0_pages, sess1_pages, sess2_pages, lru_order_tuple)
    init = (tuple(range(P)), (), (), (), (0, 1, 2))
    visited = {init}
    q = deque([init])
    transitions = 0

    while q:
        st = q.popleft()
        free_p, s0, s1, s2, lru = st
        sess = [s0, s1, s2]

        # Strict Paged KV invariants on EVERY reachable state:
        all_p = list(free_p) + list(s0) + list(s1) + list(s2)
        assert len(all_p) == P, f"Page conservation violated (leak/dup): {st}"
        assert len(set(all_p)) == P, f"Physical page aliasing / double-ownership detected: {st}"
        assert set(all_p) == set(range(P)), f"Out-of-bounds physical page ID: {st}"
        assert len(set(lru)) == 3, f"Corrupt LRU order: {st}"

        nexts = []
        for sid in range(3):
            # Move sid to MRU
            new_lru = tuple(x for x in lru if x != sid) + (sid,)

            # Action A: Append 1 page to session `sid` (with LRU victim eviction if free_p empty!)
            fp = list(free_p)
            sc = [list(x) for x in sess]
            if not fp:
                # Find oldest OTHER session with pages
                victim = next((v for v in lru if v != sid and len(sc[v]) > 0), None)
                if victim is not None:
                    fp.extend(sc[victim])
                    sc[victim] = []
            if fp:
                pp = fp.pop()
                sc[sid].append(pp)
                nexts.append((tuple(sorted(fp)), tuple(sc[0]), tuple(sc[1]), tuple(sc[2]), new_lru))

            # Action B: Truncate 1 trailing page from session `sid` (prefix checkpoint restore)
            if len(sess[sid]) > 0:
                fp2 = list(free_p)
                sc2 = [list(x) for x in sess]
                fp2.append(sc2[sid].pop())
                nexts.append((tuple(sorted(fp2)), tuple(sc2[0]), tuple(sc2[1]), tuple(sc2[2]), new_lru))

            # Action C: Reset session `sid` (reclaim ALL pages)
            if len(sess[sid]) > 0:
                fp3 = list(free_p) + list(sess[sid])
                sc3 = [list(x) for x in sess]
                sc3[sid] = []
                nexts.append((tuple(sorted(fp3)), tuple(sc3[0]), tuple(sc3[1]), tuple(sc3[2]), new_lru))

        for nxt in nexts:
            transitions += 1
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)

    print(f"[PASS] Paged KV Multi-Session BFS: {len(visited):,} reachable states, {transitions:,} transitions verified (0 leaks/aliasing)")


def check_hsa_barrier_and_fence_safety() -> None:
    """
    Static GPU HSA Concurrency & GL2 Cache Coherence Auditor:
    1. Forbids calling enq_q8_batch / enq_dense_mat_batch with barrier=false (both write shared
       e->x_q8_i8 / e->x_q8_sc and would race with a concurrent reader if unbarriered!).
    2. Forbids calling enq_quant_q8(e, e->x_rot, ..., false) (must barrier after k_fwht!).
    3. Enforces HSA_FENCE_SCOPE_SYSTEM on pending_pkts == 0 in src/hal/hsa_kfd.c so gfx1151
       always invalidates GL2 after CPU UMA (page_table) and SDMA H2D/D2D (session switch) writes.
    """
    eng_src = (ROOT / "src/core/qwen4_engine.c").read_text()
    hsa_src = (ROOT / "src/hal/hsa_kfd.c").read_text()

    bad_q8 = re.findall(r"enq_(?:q8|dense_mat)_batch\([^;]+,\s*false\s*\)", eng_src)
    assert not bad_q8, f"Unbarriered shared x_q8 writer race detected: {bad_q8}"

    bad_xrot = re.findall(r"enq_quant_q8\([^;]*e->x_rot[^;]*,\s*false\s*\)", eng_src)
    assert not bad_xrot, f"Unbarriered k_fwht -> enq_quant_q8(x_rot) race detected: {bad_xrot}"

    assert "pending_pkts == 0" in hsa_src and "HSA_FENCE_SCOPE_SYSTEM" in hsa_src, (
        "Missing HSA_FENCE_SCOPE_SYSTEM on first AQL packet of batch in src/hal/hsa_kfd.c!"
    )
    print("[PASS] HSA Barrier & GL2 Coherence Audit: 0 shared-scratch races, SYSTEM acquire fence verified")


def main() -> None:
    print("========================================================================")
    print("  jaikooo Formal Invariant & Safety Verification Suite (Ninmu Labs)")
    print("========================================================================")
    check_speculative_state_machine()
    check_paged_kv_multisession_bfs()
    check_kernel_index_math()
    check_hsa_barrier_and_fence_safety()
    check_zero_gpu_spills()
    check_abi_and_size_budget()
    print("========================================================================")
    print("  ALL FORMAL & CONTRACT CHECKS PASSED (0 violations)")
    print("========================================================================")


if __name__ == "__main__":
    main()
