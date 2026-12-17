; jaikooo-braid — Native Wave32 gfx1151 (RDNA 3.5) Kernels for DeepSeek-V4.1-Flash-1017
; Ninmu Labs (London, UK) — MIT License
;
; All quantized GEMV kernels map 1 Wave32 (32 lanes) per output row, 4 waves/WG (128 threads = 4 rows/WG),
; with zero LDS and zero scratch spills (private_segment_fixed_size == 0):
;   1. ds41_gemv_iq1m_w32     — GGML IQ1_M   (56 B / 256 elems, 1 lane = 8 elems -> 32 lanes = 1 super-block!)
;   2. ds41_gemv_iq2xxs_w32   — GGML IQ2_XXS (66 B / 256 elems, 1 lane = 8 elems -> 32 lanes = 1 super-block!)
;   3. ds41_gemv_iq2xs_w32    — GGML IQ2_XS  (74 B / 256 elems, 1 lane = 8 elems -> 32 lanes = 1 super-block!)
;   4. ds41_gemv_q5k_w32      — GGML Q5_K    (176 B / 256 elems, 32 lanes x 4x2 elems!)
;   5. ds41_gemv_q8_0_w32     — GGML Q8_0    (34 B / 32 elems)
;   6. ds41_gemv_bf16_w32     — BF16 GEMV    (2 B / elem, F32 accumulate)
;   7. ds41_rmsnorm_w32       — Wave32 RMSNorm (exact eps = 1e-20f, optional weight)
;   8. ds41_swiglu_clamp_w32  — Exact DeepSeek-V4.1 min(g,L)*sig(min(g,L))*clamp(u,-L,L)
;   9. ds41_hc_post_w32       — Fused 4-stream mHC post-mix (comb[4,4]*res + post[4]*x)
;  10. ds41_engram_add_w32    — Fused 4-stream Engram gate + residual add
;  11. ds41_mla_attn_w32      — 64-head Wave32 MLA/SWA-128 + Top-K compressed-KV attention + attn_sinks
;  12. ds41_indexer_score_w32 — 32-head Lightning Indexer ReLU dot-product scorer

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

; ---------- Wave32 Register-Only Reduction Helpers (ZERO LDS!) ----------
define internal float @wave32_sum_f32(float %val) alwaysinline {
entry:
  %i0 = bitcast float %val to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)
  %f1 = bitcast i32 %s1 to float
  %v1 = fadd float %val, %f1

  %i1 = bitcast float %v1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2 = bitcast i32 %s2 to float
  %v2 = fadd float %v1, %f2

  %i2 = bitcast float %v2 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4 = bitcast i32 %s4 to float
  %v4 = fadd float %v2, %f4

  %i4 = bitcast float %v4 to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8 = bitcast i32 %s8 to float
  %v8 = fadd float %v4, %f8

  %i8  = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = fadd float %v8, %f16
  ret float %v16
}

define internal float @wave32_max_f32(float %val) alwaysinline {
entry:
  %i0 = bitcast float %val to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i0, i32 1055)
  %f1 = bitcast i32 %s1 to float
  %v1 = call float @llvm.maxnum.f32(float %val, float %f1)

  %i1 = bitcast float %v1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i1, i32 2079)
  %f2 = bitcast i32 %s2 to float
  %v2 = call float @llvm.maxnum.f32(float %v1, float %f2)

  %i2 = bitcast float %v2 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i2, i32 4127)
  %f4 = bitcast i32 %s4 to float
  %v4 = call float @llvm.maxnum.f32(float %v2, float %f4)

  %i4 = bitcast float %v4 to i32
  %s8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %i4, i32 8223)
  %f8 = bitcast i32 %s8 to float
  %v8 = call float @llvm.maxnum.f32(float %v4, float %f8)

  %i8  = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = call float @llvm.maxnum.f32(float %v8, float %f16)
  ret float %v16
}

define internal float @load_f16_as_f32(ptr addrspace(1) %p) alwaysinline {
  %h = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %h to float
  ret float %f
}

define internal float @load_u16_le_f16(ptr addrspace(1) %p) alwaysinline {
  %b0 = load i8, ptr addrspace(1) %p, align 1
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 1
  %b1 = load i8, ptr addrspace(1) %p1, align 1
  %z0 = zext i8 %b0 to i16
  %z1 = zext i8 %b1 to i16
  %s1 = shl i16 %z1, 8
  %u  = or i16 %z0, %s1
  %h  = bitcast i16 %u to half
  %f  = fpext half %h to float
  ret float %f
}

define internal i32 @load_u32_le(ptr addrspace(1) %p) alwaysinline {
  %b0 = load i8, ptr addrspace(1) %p, align 1
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 1
  %b1 = load i8, ptr addrspace(1) %p1, align 1
  %p2 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 2
  %b2 = load i8, ptr addrspace(1) %p2, align 1
  %p3 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 3
  %b3 = load i8, ptr addrspace(1) %p3, align 1
  %z0 = zext i8 %b0 to i32
  %z1 = zext i8 %b1 to i32
  %z2 = zext i8 %b2 to i32
  %z3 = zext i8 %b3 to i32
  %s1 = shl i32 %z1, 8
  %s2 = shl i32 %z2, 16
  %s3 = shl i32 %z3, 24
  %o0 = or i32 %z0, %s1
  %o1 = or i32 %o0, %s2
  %o2 = or i32 %o1, %s3
  ret i32 %o2
}

; Dot product of 8 FP16 grid values (<4 x i32> bitcast to <8 x half>) + scalar %delta against x[0..7]
; Lowers directly to 8x v_fma_mix_f32 on gfx1151 (ZERO v_bfe_i32, ZERO v_cvt_f32_i32!)
define internal float @dot8_f16_delta(<4 x i32> %g_raw, float %delta, ptr addrspace(1) %px) alwaysinline {
entry:
  %gh  = bitcast <4 x i32> %g_raw to <8 x half>
  %x0  = load <4 x float>, ptr addrspace(1) %px, align 4
  %px4 = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %x1  = load <4 x float>, ptr addrspace(1) %px4, align 4

  %e0 = extractelement <4 x float> %x0, i32 0
  %e1 = extractelement <4 x float> %x0, i32 1
  %e2 = extractelement <4 x float> %x0, i32 2
  %e3 = extractelement <4 x float> %x0, i32 3
  %e4 = extractelement <4 x float> %x1, i32 0
  %e5 = extractelement <4 x float> %x1, i32 1
  %e6 = extractelement <4 x float> %x1, i32 2
  %e7 = extractelement <4 x float> %x1, i32 3

  %sx01 = fadd float %e0, %e1
  %sx23 = fadd float %e2, %e3
  %sx45 = fadd float %e4, %e5
  %sx67 = fadd float %e6, %e7
  %sx03 = fadd float %sx01, %sx23
  %sx47 = fadd float %sx45, %sx67
  %sx   = fadd float %sx03, %sx47

  %h0 = extractelement <8 x half> %gh, i32 0
  %f0 = fpext half %h0 to float
  %pa0 = fmul float %f0, %e0
  %h1 = extractelement <8 x half> %gh, i32 1
  %f1 = fpext half %h1 to float
  %pb0 = fmul float %f1, %e1
  %h2 = extractelement <8 x half> %gh, i32 2
  %f2 = fpext half %h2 to float
  %pa1 = call float @llvm.fma.f32(float %f2, float %e2, float %pa0)
  %h3 = extractelement <8 x half> %gh, i32 3
  %f3 = fpext half %h3 to float
  %pb1 = call float @llvm.fma.f32(float %f3, float %e3, float %pb0)
  %h4 = extractelement <8 x half> %gh, i32 4
  %f4 = fpext half %h4 to float
  %pa2 = call float @llvm.fma.f32(float %f4, float %e4, float %pa1)
  %h5 = extractelement <8 x half> %gh, i32 5
  %f5 = fpext half %h5 to float
  %pb2 = call float @llvm.fma.f32(float %f5, float %e5, float %pb1)
  %h6 = extractelement <8 x half> %gh, i32 6
  %f6 = fpext half %h6 to float
  %pa3 = call float @llvm.fma.f32(float %f6, float %e6, float %pa2)
  %h7 = extractelement <8 x half> %gh, i32 7
  %f7 = fpext half %h7 to float
  %pb3 = call float @llvm.fma.f32(float %f7, float %e7, float %pb2)
  %dq  = fadd float %pa3, %pb3
  %res = call float @llvm.fma.f32(float %delta, float %sx, float %dq)
  ret float %res
}

; Dot product of 8 FP16 grid values XORed with precomputed sign mask <4 x i32> against x[0..7]
; Replaces 48 VALU sign/unpack ops with 4x v_xor_b32 + 8x v_fma_mix_f32!
define internal float @dot8_f16_signed(<4 x i32> %g_raw, <4 x i32> %sm_xor, ptr addrspace(1) %px) alwaysinline {
entry:
  %gs  = xor <4 x i32> %g_raw, %sm_xor
  %gh  = bitcast <4 x i32> %gs to <8 x half>
  %x0  = load <4 x float>, ptr addrspace(1) %px, align 4
  %px4 = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %x1  = load <4 x float>, ptr addrspace(1) %px4, align 4

  %e0 = extractelement <4 x float> %x0, i32 0
  %e1 = extractelement <4 x float> %x0, i32 1
  %e2 = extractelement <4 x float> %x0, i32 2
  %e3 = extractelement <4 x float> %x0, i32 3
  %e4 = extractelement <4 x float> %x1, i32 0
  %e5 = extractelement <4 x float> %x1, i32 1
  %e6 = extractelement <4 x float> %x1, i32 2
  %e7 = extractelement <4 x float> %x1, i32 3

  %h0 = extractelement <8 x half> %gh, i32 0
  %f0 = fpext half %h0 to float
  %pa0 = fmul float %f0, %e0
  %h1 = extractelement <8 x half> %gh, i32 1
  %f1 = fpext half %h1 to float
  %pb0 = fmul float %f1, %e1
  %h2 = extractelement <8 x half> %gh, i32 2
  %f2 = fpext half %h2 to float
  %pa1 = call float @llvm.fma.f32(float %f2, float %e2, float %pa0)
  %h3 = extractelement <8 x half> %gh, i32 3
  %f3 = fpext half %h3 to float
  %pb1 = call float @llvm.fma.f32(float %f3, float %e3, float %pb0)
  %h4 = extractelement <8 x half> %gh, i32 4
  %f4 = fpext half %h4 to float
  %pa2 = call float @llvm.fma.f32(float %f4, float %e4, float %pa1)
  %h5 = extractelement <8 x half> %gh, i32 5
  %f5 = fpext half %h5 to float
  %pb2 = call float @llvm.fma.f32(float %f5, float %e5, float %pb1)
  %h6 = extractelement <8 x half> %gh, i32 6
  %f6 = fpext half %h6 to float
  %pa3 = call float @llvm.fma.f32(float %f6, float %e6, float %pa2)
  %h7 = extractelement <8 x half> %gh, i32 7
  %f7 = fpext half %h7 to float
  %pb3 = call float @llvm.fma.f32(float %f7, float %e7, float %pb2)
  %res = fadd float %pa3, %pb3
  ret float %res
}

; ============================================================================
; 1. ds41_gemv_iq1m_w32 — GGML IQ1_M (56 B / 256 elems, 4 rows/WG, WG=128)
;    Uniform SGPR row base + FP16 LUT + v_fma_mix_f32 + 2x block unroll!
; ============================================================================
define amdgpu_kernel void @ds41_gemv_iq1m_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M,
    i32 %K,
    float %scale,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 56
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row

  ; iq1s_f16[2048][8] starts at byte offset 35008 in ds41_gpu_luts_t
  %iq1_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 35008

  %ib     = lshr i32 %lane, 2
  %l      = and i32 %lane, 3
  %l_hi   = lshr i32 %l, 1
  %l_odd  = and i32 %l, 1
  %ib2    = shl i32 %ib, 1
  %qh_idx = add i32 %ib2, %l_hi
  %qh_off = add i32 %qh_idx, 32
  %qh_off64 = zext i32 %qh_off to i64
  %lane64 = zext i32 %lane to i64
  %x_lane_off = shl i32 %lane, 3

  %sc_idx = lshr i32 %ib, 1
  %ib_odd = and i32 %ib, 1
  %sh_a   = mul i32 %ib_odd, 6
  %sh_b   = mul i32 %l_hi, 3
  %sc_sh  = add i32 %sh_a, %sh_b

  %is_odd   = icmp ne i32 %l_odd, 0
  %qh_shift = select i1 %is_odd, i32 4, i32 8
  %d_mask   = select i1 %is_odd, i32 128, i32 8
  %use_hi   = icmp uge i32 %sc_idx, 2
  %sc_sub   = and i32 %sc_idx, 1
  %sc_wsh   = shl i32 %sc_sub, 4
  %nb_even  = and i32 %nb, -2
  %has2     = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi2  = phi i32 [ 0, %prep ], [ %bi2_n, %loop2 ]
  %acc2 = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0    = mul i64 %bi2_64, 56
  %blk0   = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 56

  ; Issue ALL weight loads for BOTH blocks upfront (2x MLP!)
  %psc0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 48
  %sc_lo0 = load i32, ptr addrspace(1) %psc0_0, align 4
  %psc4_0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 52
  %sc_hi0 = load i32, ptr addrspace(1) %psc4_0, align 4
  %pqs0   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lane64
  %qs0    = load i8, ptr addrspace(1) %pqs0, align 1
  %pqh0   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_off64
  %qh0    = load i8, ptr addrspace(1) %pqh0, align 1

  %psc0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 48
  %sc_lo1 = load i32, ptr addrspace(1) %psc0_1, align 4
  %psc4_1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 52
  %sc_hi1 = load i32, ptr addrspace(1) %psc4_1, align 4
  %pqs1   = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lane64
  %qs1    = load i8, ptr addrspace(1) %pqs1, align 1
  %pqh1   = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_off64
  %qh1    = load i8, ptr addrspace(1) %pqh1, align 1

  ; Compute LUT indices & issue BOTH 128-bit FP16 LUT gathers back-to-back!
  %qs0_32 = zext i8 %qs0 to i32
  %qh0_32 = zext i8 %qh0 to i32
  %qh0_hi = shl i32 %qh0_32, %qh_shift
  %qh0_m  = and i32 %qh0_hi, 1792
  %gi0    = or i32 %qs0_32, %qh0_m
  %gi0_64 = zext i32 %gi0 to i64
  %pg0    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi0_64
  %g0     = load <4 x i32>, ptr addrspace(1) %pg0, align 16

  %qs1_32 = zext i8 %qs1 to i32
  %qh1_32 = zext i8 %qh1 to i32
  %qh1_hi = shl i32 %qh1_32, %qh_shift
  %qh1_m  = and i32 %qh1_hi, 1792
  %gi1    = or i32 %qs1_32, %qh1_m
  %gi1_64 = zext i32 %gi1 to i64
  %pg1    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi1_64
  %g1     = load <4 x i32>, ptr addrspace(1) %pg1, align 16

  ; Block 0 scale + delta + dot8
  %s0_0 = trunc i32 %sc_lo0 to i16
  %s1_0r = lshr i32 %sc_lo0, 16
  %s1_0 = trunc i32 %s1_0r to i16
  %s2_0 = trunc i32 %sc_hi0 to i16
  %s3_0r = lshr i32 %sc_hi0, 16
  %s3_0 = trunc i32 %s3_0r to i16
  %u0_0 = lshr i16 %s0_0, 12
  %u1_0a = lshr i16 %s1_0, 8
  %u1_0 = and i16 %u1_0a, 240
  %u2_0a = lshr i16 %s2_0, 4
  %u2_0 = and i16 %u2_0a, 3840
  %u3_0 = and i16 %s3_0, 61440
  %t01_0 = or i16 %u0_0, %u1_0
  %t23_0 = or i16 %u2_0, %u3_0
  %df0i  = or i16 %t01_0, %t23_0
  %df0h  = bitcast i16 %df0i to half
  %d0    = fpext half %df0h to float
  %scw0  = select i1 %use_hi, i32 %sc_hi0, i32 %sc_lo0
  %scv0  = lshr i32 %scw0, %sc_wsh
  %scr0  = lshr i32 %scv0, %sc_sh
  %sc3_0 = and i32 %scr0, 7
  %sc2_0 = shl i32 %sc3_0, 1
  %sco0  = or i32 %sc2_0, 1
  %scf0  = uitofp i32 %sco0 to float
  %dl0   = fmul float %d0, %scf0
  %db0   = and i32 %qh0_32, %d_mask
  %dn0   = icmp ne i32 %db0, 0
  %del0  = select i1 %dn0, float -1.250000e-01, float 1.250000e-01

  %kb0   = shl i32 %bi2, 8
  %ki0   = add i32 %kb0, %x_lane_off
  %ki0_64 = zext i32 %ki0 to i64
  %px0   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %ki0_64
  %dot0  = call float @dot8_f16_delta(<4 x i32> %g0, float %del0, ptr addrspace(1) %px0)
  %acc_m = call float @llvm.fma.f32(float %dl0, float %dot0, float %acc2)

  ; Block 1 scale + delta + dot8
  %s0_1 = trunc i32 %sc_lo1 to i16
  %s1_1r = lshr i32 %sc_lo1, 16
  %s1_1 = trunc i32 %s1_1r to i16
  %s2_1 = trunc i32 %sc_hi1 to i16
  %s3_1r = lshr i32 %sc_hi1, 16
  %s3_1 = trunc i32 %s3_1r to i16
  %u0_1 = lshr i16 %s0_1, 12
  %u1_1a = lshr i16 %s1_1, 8
  %u1_1 = and i16 %u1_1a, 240
  %u2_1a = lshr i16 %s2_1, 4
  %u2_1 = and i16 %u2_1a, 3840
  %u3_1 = and i16 %s3_1, 61440
  %t01_1 = or i16 %u0_1, %u1_1
  %t23_1 = or i16 %u2_1, %u3_1
  %df1i  = or i16 %t01_1, %t23_1
  %df1h  = bitcast i16 %df1i to half
  %d1    = fpext half %df1h to float
  %scw1  = select i1 %use_hi, i32 %sc_hi1, i32 %sc_lo1
  %scv1  = lshr i32 %scw1, %sc_wsh
  %scr1  = lshr i32 %scv1, %sc_sh
  %sc3_1 = and i32 %scr1, 7
  %sc2_1 = shl i32 %sc3_1, 1
  %sco1  = or i32 %sc2_1, 1
  %scf1  = uitofp i32 %sco1 to float
  %dl1   = fmul float %d1, %scf1
  %db1   = and i32 %qh1_32, %d_mask
  %dn1   = icmp ne i32 %db1, 0
  %del1  = select i1 %dn1, float -1.250000e-01, float 1.250000e-01

  %px1   = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  %dot1  = call float @dot8_f16_delta(<4 x i32> %g1, float %del1, ptr addrspace(1) %px1)
  %acc2_n = call float @llvm.fma.f32(float %dl1, float %dot1, float %acc_m)

  %bi2_n = add i32 %bi2, 2
  %m2    = icmp ult i32 %bi2_n, %nb_even
  br i1 %m2, label %loop2, label %chk_tail

chk_tail:
  %acc_t = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %reduce

tail:
  %bt64  = zext i32 %nb_even to i64
  %bot   = mul i64 %bt64, 56
  %blkt  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %psc0t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 48
  %sclt  = load i32, ptr addrspace(1) %psc0t, align 4
  %psc4t = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 52
  %scht  = load i32, ptr addrspace(1) %psc4t, align 4
  %pqst  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lane64
  %qst   = load i8, ptr addrspace(1) %pqst, align 1
  %pqht  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_off64
  %qht   = load i8, ptr addrspace(1) %pqht, align 1

  %qst32 = zext i8 %qst to i32
  %qht32 = zext i8 %qht to i32
  %qhth  = shl i32 %qht32, %qh_shift
  %qhtm  = and i32 %qhth, 1792
  %git   = or i32 %qst32, %qhtm
  %git64 = zext i32 %git to i64
  %pgt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %git64
  %gt    = load <4 x i32>, ptr addrspace(1) %pgt, align 16

  %s0t = trunc i32 %sclt to i16
  %s1tr = lshr i32 %sclt, 16
  %s1t = trunc i32 %s1tr to i16
  %s2t = trunc i32 %scht to i16
  %s3tr = lshr i32 %scht, 16
  %s3t = trunc i32 %s3tr to i16
  %u0t = lshr i16 %s0t, 12
  %u1ta = lshr i16 %s1t, 8
  %u1t = and i16 %u1ta, 240
  %u2ta = lshr i16 %s2t, 4
  %u2t = and i16 %u2ta, 3840
  %u3t = and i16 %s3t, 61440
  %t01t = or i16 %u0t, %u1t
  %t23t = or i16 %u2t, %u3t
  %dft  = or i16 %t01t, %t23t
  %dfth = bitcast i16 %dft to half
  %dt   = fpext half %dfth to float
  %scwt = select i1 %use_hi, i32 %scht, i32 %sclt
  %scvt = lshr i32 %scwt, %sc_wsh
  %scrt = lshr i32 %scvt, %sc_sh
  %sc3t = and i32 %scrt, 7
  %sc2t = shl i32 %sc3t, 1
  %scot = or i32 %sc2t, 1
  %scft = uitofp i32 %scot to float
  %dlt  = fmul float %dt, %scft
  %dbt  = and i32 %qht32, %d_mask
  %dnt  = icmp ne i32 %dbt, 0
  %delt = select i1 %dnt, float -1.250000e-01, float 1.250000e-01

  %kbt   = shl i32 %nb_even, 8
  %kit   = add i32 %kbt, %x_lane_off
  %kit64 = zext i32 %kit to i64
  %pxt   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %kit64
  %dott  = call float @dot8_f16_delta(<4 x i32> %gt, float %delt, ptr addrspace(1) %pxt)
  %acc_tf = call float @llvm.fma.f32(float %dlt, float %dott, float %acc_t)
  br label %reduce

reduce:
  %acc_fin = phi float [ %acc_t, %chk_tail ], [ %acc_tf, %tail ]
  %sum = call float @wave32_sum_f32(float %acc_fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %do_add, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %scaled
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 2. ds41_gemv_iq2xxs_w32 — GGML IQ2_XXS (66 B / 256 elems, 4 rows/WG, WG=128)
;    Uniform SGPR row base + FP16 LUT + ksigns_f16xor + v_fma_mix_f32 + 2x unroll!
; ============================================================================
define amdgpu_kernel void @ds41_gemv_iq2xxs_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M,
    i32 %K,
    float %scale,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 66
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row

  ; iq2xxs_f16 @ 22720, ksigns_f16xor @ 67776
  %g_lut  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_lut = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776

  %ib     = lshr i32 %lane, 2
  %l      = and i32 %lane, 3
  %ib8    = shl i32 %ib, 3
  %ib8_p2 = add i32 %ib8, 2
  %ib8_64 = zext i32 %ib8_p2 to i64
  %ib8_s4 = add i32 %ib8_p2, 4
  %ib8_s4_64 = zext i32 %ib8_s4 to i64
  %g_sh   = shl i32 %l, 3
  %s_sh   = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi2  = phi i32 [ 0, %prep ], [ %bi2_n, %loop2 ]
  %acc2 = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0    = mul i64 %bi2_64, 66
  %blk0   = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 66

  ; Issue BOTH blocks' weight loads upfront!
  %d0     = call float @load_f16_as_f32(ptr addrspace(1) %blk0)
  %pa0_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %ib8_64
  %pa1_0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %ib8_s4_64
  %aux0_0 = load i32, ptr addrspace(1) %pa0_0, align 2
  %aux1_0 = load i32, ptr addrspace(1) %pa1_0, align 2

  %d1     = call float @load_f16_as_f32(ptr addrspace(1) %blk1)
  %pa0_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %ib8_64
  %pa1_1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %ib8_s4_64
  %aux0_1 = load i32, ptr addrspace(1) %pa0_1, align 2
  %aux1_1 = load i32, ptr addrspace(1) %pa1_1, align 2

  ; Issue BOTH blocks' FP16 grid + sign-XOR LUT gathers back-to-back!
  %gr0    = lshr i32 %aux0_0, %g_sh
  %gi0    = and i32 %gr0, 255
  %gi0_64 = zext i32 %gi0 to i64
  %pg0    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_lut, i64 %gi0_64
  %g0     = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %sr0    = lshr i32 %aux1_0, %s_sh
  %si0    = and i32 %sr0, 127
  %si0_64 = zext i32 %si0 to i64
  %ps0    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_lut, i64 %si0_64
  %sm0    = load <4 x i32>, ptr addrspace(1) %ps0, align 16

  %gr1    = lshr i32 %aux0_1, %g_sh
  %gi1    = and i32 %gr1, 255
  %gi1_64 = zext i32 %gi1 to i64
  %pg1    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_lut, i64 %gi1_64
  %g1     = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %sr1    = lshr i32 %aux1_1, %s_sh
  %si1    = and i32 %sr1, 127
  %si1_64 = zext i32 %si1 to i64
  %ps1    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_lut, i64 %si1_64
  %sm1    = load <4 x i32>, ptr addrspace(1) %ps1, align 16

  %sci0   = lshr i32 %aux1_0, 28
  %scf0   = uitofp i32 %sci0 to float
  %sch0   = fadd float %scf0, 5.000000e-01
  %db0a   = fmul float %d0, %sch0
  %db0    = fmul float %db0a, 2.500000e-01
  %kb0    = shl i32 %bi2, 8
  %ki0    = add i32 %kb0, %x_lane_off
  %ki0_64 = zext i32 %ki0 to i64
  %px0    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %ki0_64
  %dot0   = call float @dot8_f16_signed(<4 x i32> %g0, <4 x i32> %sm0, ptr addrspace(1) %px0)
  %acc_m  = call float @llvm.fma.f32(float %db0, float %dot0, float %acc2)

  %sci1   = lshr i32 %aux1_1, 28
  %scf1   = uitofp i32 %sci1 to float
  %sch1   = fadd float %scf1, 5.000000e-01
  %db1a   = fmul float %d1, %sch1
  %db1    = fmul float %db1a, 2.500000e-01
  %px1    = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  %dot1   = call float @dot8_f16_signed(<4 x i32> %g1, <4 x i32> %sm1, ptr addrspace(1) %px1)
  %acc2_n = call float @llvm.fma.f32(float %db1, float %dot1, float %acc_m)

  %bi2_n = add i32 %bi2, 2
  %m2    = icmp ult i32 %bi2_n, %nb_even
  br i1 %m2, label %loop2, label %chk_tail

chk_tail:
  %acc_t = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %reduce

tail:
  %bt64  = zext i32 %nb_even to i64
  %bot   = mul i64 %bt64, 66
  %blkt  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %dt    = call float @load_f16_as_f32(ptr addrspace(1) %blkt)
  %pa0t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %ib8_64
  %pa1t  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %ib8_s4_64
  %aux0t = load i32, ptr addrspace(1) %pa0t, align 2
  %aux1t = load i32, ptr addrspace(1) %pa1t, align 2
  %scit  = lshr i32 %aux1t, 28
  %scft  = uitofp i32 %scit to float
  %scht  = fadd float %scft, 5.000000e-01
  %dbta  = fmul float %dt, %scht
  %dbt   = fmul float %dbta, 2.500000e-01
  %grt   = lshr i32 %aux0t, %g_sh
  %git   = and i32 %grt, 255
  %git64 = zext i32 %git to i64
  %pgt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %g_lut, i64 %git64
  %gt    = load <4 x i32>, ptr addrspace(1) %pgt, align 16
  %srt   = lshr i32 %aux1t, %s_sh
  %sit   = and i32 %srt, 127
  %sit64 = zext i32 %sit to i64
  %pst   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_lut, i64 %sit64
  %smt   = load <4 x i32>, ptr addrspace(1) %pst, align 16
  %kbt   = shl i32 %nb_even, 8
  %kit   = add i32 %kbt, %x_lane_off
  %kit64 = zext i32 %kit to i64
  %pxt   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %kit64
  %dott  = call float @dot8_f16_signed(<4 x i32> %gt, <4 x i32> %smt, ptr addrspace(1) %pxt)
  %acc_tf = call float @llvm.fma.f32(float %dbt, float %dott, float %acc_t)
  br label %reduce

reduce:
  %acc_fin = phi float [ %acc_t, %chk_tail ], [ %acc_tf, %tail ]
  %sum = call float @wave32_sum_f32(float %acc_fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %do_add, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %scaled
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 3. ds41_gemv_iq2xs_w32 — GGML IQ2_XS (74 B / 256 elems, 4 rows/WG, WG=128)
;    Uniform SGPR row base + FP16 LUT + ksigns_f16xor + v_fma_mix_f32 + 2x unroll!
; ============================================================================
define amdgpu_kernel void @ds41_gemv_iq2xs_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M,
    i32 %K,
    float %scale,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 74
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row

  ; iq2xs_f16 @ 26816, ksigns_f16xor @ 67776
  %iq2xs_lut = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_lut    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776

  %ib     = lshr i32 %lane, 2
  %l      = and i32 %lane, 3
  %l_hi   = icmp uge i32 %l, 2
  %sc_sh  = select i1 %l_hi, i32 4, i32 0
  %lane2  = shl i32 %lane, 1
  %qs_bo  = add i32 %lane2, 2
  %qs_bo64 = zext i32 %qs_bo to i64
  %sc_bo  = add i32 %ib, 66
  %sc_bo64 = zext i32 %sc_bo to i64
  %x_lane_off = shl i32 %lane, 3
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi2  = phi i32 [ 0, %prep ], [ %bi2_n, %loop2 ]
  %acc2 = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0    = mul i64 %bi2_64, 74
  %blk0   = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 74

  %d0     = call float @load_u16_le_f16(ptr addrspace(1) %blk0)
  %psc0   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc_bo64
  %scb0   = load i8, ptr addrspace(1) %psc0, align 1
  %pqs0   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q16_0  = load i16, ptr addrspace(1) %pqs0, align 2

  %d1     = call float @load_u16_le_f16(ptr addrspace(1) %blk1)
  %psc1   = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc_bo64
  %scb1   = load i8, ptr addrspace(1) %psc1, align 1
  %pqs1   = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q16_1  = load i16, ptr addrspace(1) %pqs1, align 2

  %q32_0  = zext i16 %q16_0 to i32
  %gi0    = and i32 %q32_0, 511
  %si0    = lshr i32 %q32_0, 9
  %gi0_64 = zext i32 %gi0 to i64
  %pg0    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_lut, i64 %gi0_64
  %g0     = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %si0_64 = zext i32 %si0 to i64
  %ps0    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_lut, i64 %si0_64
  %sm0    = load <4 x i32>, ptr addrspace(1) %ps0, align 16

  %q32_1  = zext i16 %q16_1 to i32
  %gi1    = and i32 %q32_1, 511
  %si1    = lshr i32 %q32_1, 9
  %gi1_64 = zext i32 %gi1 to i64
  %pg1    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_lut, i64 %gi1_64
  %g1     = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %si1_64 = zext i32 %si1 to i64
  %ps1    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_lut, i64 %si1_64
  %sm1    = load <4 x i32>, ptr addrspace(1) %ps1, align 16

  %sc0_32 = zext i8 %scb0 to i32
  %sc0_r  = lshr i32 %sc0_32, %sc_sh
  %sc0_4  = and i32 %sc0_r, 15
  %sc0_f  = uitofp i32 %sc0_4 to float
  %sc0_h  = fadd float %sc0_f, 5.000000e-01
  %db0a   = fmul float %d0, %sc0_h
  %db0    = fmul float %db0a, 2.500000e-01
  %kb0    = shl i32 %bi2, 8
  %ki0    = add i32 %kb0, %x_lane_off
  %ki0_64 = zext i32 %ki0 to i64
  %px0    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %ki0_64
  %dot0   = call float @dot8_f16_signed(<4 x i32> %g0, <4 x i32> %sm0, ptr addrspace(1) %px0)
  %acc_m  = call float @llvm.fma.f32(float %db0, float %dot0, float %acc2)

  %sc1_32 = zext i8 %scb1 to i32
  %sc1_r  = lshr i32 %sc1_32, %sc_sh
  %sc1_4  = and i32 %sc1_r, 15
  %sc1_f  = uitofp i32 %sc1_4 to float
  %sc1_h  = fadd float %sc1_f, 5.000000e-01
  %db1a   = fmul float %d1, %sc1_h
  %db1    = fmul float %db1a, 2.500000e-01
  %px1    = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  %dot1   = call float @dot8_f16_signed(<4 x i32> %g1, <4 x i32> %sm1, ptr addrspace(1) %px1)
  %acc2_n = call float @llvm.fma.f32(float %db1, float %dot1, float %acc_m)

  %bi2_n = add i32 %bi2, 2
  %m2    = icmp ult i32 %bi2_n, %nb_even
  br i1 %m2, label %loop2, label %chk_tail

chk_tail:
  %acc_t = phi float [ 0.0, %prep ], [ %acc2_n, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %reduce

tail:
  %bt64  = zext i32 %nb_even to i64
  %bot   = mul i64 %bt64, 74
  %blkt  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %dt    = call float @load_u16_le_f16(ptr addrspace(1) %blkt)
  %psct  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sc_bo64
  %scbt  = load i8, ptr addrspace(1) %psct, align 1
  %sc32t = zext i8 %scbt to i32
  %scrt  = lshr i32 %sc32t, %sc_sh
  %sc4t  = and i32 %scrt, 15
  %scft  = uitofp i32 %sc4t to float
  %scht  = fadd float %scft, 5.000000e-01
  %dbta  = fmul float %dt, %scht
  %dbt   = fmul float %dbta, 2.500000e-01
  %pqst  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q16t  = load i16, ptr addrspace(1) %pqst, align 2
  %q32t  = zext i16 %q16t to i32
  %git   = and i32 %q32t, 511
  %sit   = lshr i32 %q32t, 9
  %git64 = zext i32 %git to i64
  %pgt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_lut, i64 %git64
  %gt    = load <4 x i32>, ptr addrspace(1) %pgt, align 16
  %sit64 = zext i32 %sit to i64
  %pst   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_lut, i64 %sit64
  %smt   = load <4 x i32>, ptr addrspace(1) %pst, align 16
  %kbt   = shl i32 %nb_even, 8
  %kit   = add i32 %kbt, %x_lane_off
  %kit64 = zext i32 %kit to i64
  %pxt   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %kit64
  %dott  = call float @dot8_f16_signed(<4 x i32> %gt, <4 x i32> %smt, ptr addrspace(1) %pxt)
  %acc_tf = call float @llvm.fma.f32(float %dbt, float %dott, float %acc_t)
  br label %reduce

reduce:
  %acc_fin = phi float [ %acc_t, %chk_tail ], [ %acc_tf, %tail ]
  %sum = call float @wave32_sum_f32(float %acc_fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %do_add, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %scaled
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 4. ds41_gemv_q5k_w32 — GGML Q5_K (176 B / 256 elems, 4 rows/WG, WG=128)
;    block_q5_K: d@0 (f16), dmin@2 (f16), scales[12]@4, qh[32]@16, qs[128]@48
; ============================================================================
define internal i32 @q5k_sc(ptr addrspace(1) %sc, i32 %is) alwaysinline {
  %lt4 = icmp ult i32 %is, 4
  br i1 %lt4, label %lo, label %hi
lo:
  %i64 = zext i32 %is to i64
  %p0 = getelementptr inbounds i8, ptr addrspace(1) %sc, i64 %i64
  %v0 = load i8, ptr addrspace(1) %p0, align 1
  %z0 = zext i8 %v0 to i32
  %r0 = and i32 %z0, 63
  ret i32 %r0
hi:
  %im4 = sub i32 %is, 4
  %ia  = add i32 %is, 4
  %ia64 = zext i32 %ia to i64
  %im64 = zext i32 %im4 to i64
  %pa = getelementptr inbounds i8, ptr addrspace(1) %sc, i64 %ia64
  %pm = getelementptr inbounds i8, ptr addrspace(1) %sc, i64 %im64
  %va = load i8, ptr addrspace(1) %pa, align 1
  %vm = load i8, ptr addrspace(1) %pm, align 1
  %za = zext i8 %va to i32
  %zm = zext i8 %vm to i32
  %a_lo = and i32 %za, 15
  %m_hi = lshr i32 %zm, 6
  %m_sh = shl i32 %m_hi, 4
  %res  = or i32 %a_lo, %m_sh
  ret i32 %res
}

define internal i32 @q5k_mn(ptr addrspace(1) %sc, i32 %is) alwaysinline {
  %lt4 = icmp ult i32 %is, 4
  br i1 %lt4, label %lo, label %hi
lo:
  %i4  = add i32 %is, 4
  %i64 = zext i32 %i4 to i64
  %p0  = getelementptr inbounds i8, ptr addrspace(1) %sc, i64 %i64
  %v0  = load i8, ptr addrspace(1) %p0, align 1
  %z0  = zext i8 %v0 to i32
  %r0  = and i32 %z0, 63
  ret i32 %r0
hi:
  %ia  = add i32 %is, 4
  %ia64 = zext i32 %ia to i64
  %i64h = zext i32 %is to i64
  %pa = getelementptr inbounds i8, ptr addrspace(1) %sc, i64 %ia64
  %pm = getelementptr inbounds i8, ptr addrspace(1) %sc, i64 %i64h
  %va = load i8, ptr addrspace(1) %pa, align 1
  %vm = load i8, ptr addrspace(1) %pm, align 1
  %za = zext i8 %va to i32
  %zm = zext i8 %vm to i32
  %a_hi = lshr i32 %za, 4
  %m_hi = lshr i32 %zm, 6
  %m_sh = shl i32 %m_hi, 4
  %res  = or i32 %a_hi, %m_sh
  ret i32 %res
}

define amdgpu_kernel void @ds41_gemv_q5k_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    float %scale,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64
  br label %loop

loop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_next, %loop ]
  %acc = phi float [ 0.0, %prep ], [ %acc7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  ; Wave-uniform header loads: d, dmin, 12 scale bytes (3 x i32) -> SALU!
  %d    = call float @load_f16_as_f32(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @load_f16_as_f32(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4

  ; Issue all 5 coalesced byte loads (qh + ql[0..3]) upfront to hide memory latency!
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %pqh0, i64 %lane64
  %qh_b = load i8, ptr addrspace(1) %pqh, align 1
  %qh32 = zext i8 %qh_b to i32

  %pql0_b = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pql0   = getelementptr inbounds i8, ptr addrspace(1) %pql0_b, i64 %lane64
  %pql1   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 32
  %pql2   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 64
  %pql3   = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 96
  %ql0_b  = load i8, ptr addrspace(1) %pql0, align 1
  %ql1_b  = load i8, ptr addrspace(1) %pql1, align 1
  %ql2_b  = load i8, ptr addrspace(1) %pql2, align 1
  %ql3_b  = load i8, ptr addrspace(1) %pql3, align 1
  %ql0    = zext i8 %ql0_b to i32
  %ql1    = zext i8 %ql1_b to i32
  %ql2    = zext i8 %ql2_b to i32
  %ql3    = zext i8 %ql3_b to i32

  %k_blk  = shl i32 %bi, 8
  %k0_32  = add i32 %k_blk, %lane
  %k0_64  = zext i32 %k0_32 to i64
  %px0    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k0_64

  ; ---- g = 0 (sub-blocks 0, 1: k + 0, k + 32) ----
  %s0i = and i32 %sw0, 63
  %m0i = and i32 %sw1, 63
  %sw0_8 = lshr i32 %sw0, 8
  %sw1_8 = lshr i32 %sw1, 8
  %s1i = and i32 %sw0_8, 63
  %m1i = and i32 %sw1_8, 63
  %s0f = uitofp i32 %s0i to float
  %m0f = uitofp i32 %m0i to float
  %s1f = uitofp i32 %s1i to float
  %m1f = uitofp i32 %m1i to float
  %dd0 = fmul float %d, %s0f
  %mm0 = fmul float %dmin, %m0f
  %dd1 = fmul float %d, %s1f
  %mm1 = fmul float %dmin, %m1f
  %h0  = shl i32 %qh32, 4
  %h0m = and i32 %h0, 16
  %h1  = shl i32 %qh32, 3
  %h1m = and i32 %h1, 16
  %q0l = and i32 %ql0, 15
  %q0h = lshr i32 %ql0, 4
  %v0  = or i32 %q0l, %h0m
  %v1  = or i32 %q0h, %h1m
  %v0f = uitofp i32 %v0 to float
  %v1f = uitofp i32 %v1 to float
  %w0a = fmul float %dd0, %v0f
  %w0s = fsub float %w0a, %mm0
  %w1a = fmul float %dd1, %v1f
  %w1s = fsub float %w1a, %mm1
  %xv0 = load float, ptr addrspace(1) %px0, align 4
  %px1 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 32
  %xv1 = load float, ptr addrspace(1) %px1, align 4
  %acc0 = call float @llvm.fma.f32(float %w0s, float %xv0, float %acc)
  %acc1 = call float @llvm.fma.f32(float %w1s, float %xv1, float %acc0)

  ; ---- g = 1 (sub-blocks 2, 3: k + 64, k + 96) ----
  %sw0_16 = lshr i32 %sw0, 16
  %sw1_16 = lshr i32 %sw1, 16
  %s2i = and i32 %sw0_16, 63
  %m2i = and i32 %sw1_16, 63
  %sw0_24 = lshr i32 %sw0, 24
  %sw1_24 = lshr i32 %sw1, 24
  %s3i = and i32 %sw0_24, 63
  %m3i = and i32 %sw1_24, 63
  %s2f = uitofp i32 %s2i to float
  %m2f = uitofp i32 %m2i to float
  %s3f = uitofp i32 %s3i to float
  %m3f = uitofp i32 %m3i to float
  %dd2 = fmul float %d, %s2f
  %mm2 = fmul float %dmin, %m2f
  %dd3 = fmul float %d, %s3f
  %mm3 = fmul float %dmin, %m3f
  %h2  = shl i32 %qh32, 2
  %h2m = and i32 %h2, 16
  %h3  = shl i32 %qh32, 1
  %h3m = and i32 %h3, 16
  %q1l = and i32 %ql1, 15
  %q1h = lshr i32 %ql1, 4
  %v2  = or i32 %q1l, %h2m
  %v3  = or i32 %q1h, %h3m
  %v2f = uitofp i32 %v2 to float
  %v3f = uitofp i32 %v3 to float
  %w2a = fmul float %dd2, %v2f
  %w2s = fsub float %w2a, %mm2
  %w3a = fmul float %dd3, %v3f
  %w3s = fsub float %w3a, %mm3
  %px2 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 64
  %px3 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 96
  %xv2 = load float, ptr addrspace(1) %px2, align 4
  %xv3 = load float, ptr addrspace(1) %px3, align 4
  %acc2 = call float @llvm.fma.f32(float %w2s, float %xv2, float %acc1)
  %acc3 = call float @llvm.fma.f32(float %w3s, float %xv3, float %acc2)

  ; ---- g = 2 (sub-blocks 4, 5: k + 128, k + 160) ----
  %a4_lo = and i32 %sw2, 15
  %a4_hi = lshr i32 %sw2, 4
  %a4_h4 = and i32 %a4_hi, 15
  %s4_h  = lshr i32 %sw0, 2
  %s4_hm = and i32 %s4_h, 48
  %s4i   = or i32 %a4_lo, %s4_hm
  %m4_h  = lshr i32 %sw1, 2
  %m4_hm = and i32 %m4_h, 48
  %m4i   = or i32 %a4_h4, %m4_hm

  %sw2_8 = lshr i32 %sw2, 8
  %a5_lo = and i32 %sw2_8, 15
  %a5_hi = lshr i32 %sw2_8, 4
  %a5_h4 = and i32 %a5_hi, 15
  %s5_h  = lshr i32 %sw0_8, 2
  %s5_hm = and i32 %s5_h, 48
  %s5i   = or i32 %a5_lo, %s5_hm
  %m5_h  = lshr i32 %sw1_8, 2
  %m5_hm = and i32 %m5_h, 48
  %m5i   = or i32 %a5_h4, %m5_hm

  %s4f = uitofp i32 %s4i to float
  %m4f = uitofp i32 %m4i to float
  %s5f = uitofp i32 %s5i to float
  %m5f = uitofp i32 %m5i to float
  %dd4 = fmul float %d, %s4f
  %mm4 = fmul float %dmin, %m4f
  %dd5 = fmul float %d, %s5f
  %mm5 = fmul float %dmin, %m5f
  %h4m = and i32 %qh32, 16
  %h5  = lshr i32 %qh32, 1
  %h5m = and i32 %h5, 16
  %q2l = and i32 %ql2, 15
  %q2h = lshr i32 %ql2, 4
  %v4  = or i32 %q2l, %h4m
  %v5  = or i32 %q2h, %h5m
  %v4f = uitofp i32 %v4 to float
  %v5f = uitofp i32 %v5 to float
  %w4a = fmul float %dd4, %v4f
  %w4s = fsub float %w4a, %mm4
  %w5a = fmul float %dd5, %v5f
  %w5s = fsub float %w5a, %mm5
  %px4 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 128
  %px5 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 160
  %xv4 = load float, ptr addrspace(1) %px4, align 4
  %xv5 = load float, ptr addrspace(1) %px5, align 4
  %acc4 = call float @llvm.fma.f32(float %w4s, float %xv4, float %acc3)
  %acc5 = call float @llvm.fma.f32(float %w5s, float %xv5, float %acc4)

  ; ---- g = 3 (sub-blocks 6, 7: k + 192, k + 224) ----
  %sw2_16 = lshr i32 %sw2, 16
  %a6_lo  = and i32 %sw2_16, 15
  %a6_hi  = lshr i32 %sw2_16, 4
  %a6_h4  = and i32 %a6_hi, 15
  %s6_h   = lshr i32 %sw0_16, 2
  %s6_hm  = and i32 %s6_h, 48
  %s6i    = or i32 %a6_lo, %s6_hm
  %m6_h   = lshr i32 %sw1_16, 2
  %m6_hm  = and i32 %m6_h, 48
  %m6i    = or i32 %a6_h4, %m6_hm

  %sw2_24 = lshr i32 %sw2, 24
  %a7_lo  = and i32 %sw2_24, 15
  %a7_hi  = lshr i32 %sw2_24, 4
  %a7_h4  = and i32 %a7_hi, 15
  %s7_h   = lshr i32 %sw0_24, 2
  %s7_hm  = and i32 %s7_h, 48
  %s7i    = or i32 %a7_lo, %s7_hm
  %m7_h   = lshr i32 %sw1_24, 2
  %m7_hm  = and i32 %m7_h, 48
  %m7i    = or i32 %a7_h4, %m7_hm

  %s6f = uitofp i32 %s6i to float
  %m6f = uitofp i32 %m6i to float
  %s7f = uitofp i32 %s7i to float
  %m7f = uitofp i32 %m7i to float
  %dd6 = fmul float %d, %s6f
  %mm6 = fmul float %dmin, %m6f
  %dd7 = fmul float %d, %s7f
  %mm7 = fmul float %dmin, %m7f
  %h6  = lshr i32 %qh32, 2
  %h6m = and i32 %h6, 16
  %h7  = lshr i32 %qh32, 3
  %h7m = and i32 %h7, 16
  %q3l = and i32 %ql3, 15
  %q3h = lshr i32 %ql3, 4
  %v6  = or i32 %q3l, %h6m
  %v7  = or i32 %q3h, %h7m
  %v6f = uitofp i32 %v6 to float
  %v7f = uitofp i32 %v7 to float
  %w6a = fmul float %dd6, %v6f
  %w6s = fsub float %w6a, %mm6
  %w7a = fmul float %dd7, %v7f
  %w7s = fsub float %w7a, %mm7
  %px6 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 192
  %px7 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 224
  %xv6 = load float, ptr addrspace(1) %px6, align 4
  %xv7 = load float, ptr addrspace(1) %px7, align 4
  %acc6 = call float @llvm.fma.f32(float %w6s, float %xv6, float %acc5)
  %acc7 = call float @llvm.fma.f32(float %w7s, float %xv7, float %acc6)

  %bi_next = add i32 %bi, 1
  %more = icmp ult i32 %bi_next, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sum = call float @wave32_sum_f32(float %acc7)
  %is0_lane = icmp eq i32 %lane, 0
  br i1 %is0_lane, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %do_add, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %scaled
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 5. ds41_gemv_q8_0_w32 — GGML Q8_0 (34 B / 32 elems, 4 rows/WG, WG=128)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_q8_0_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    float %scale,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb     = lshr i32 %K, 5
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 34
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane_p2 = add i32 %lane, 2
  %lane_p2_64 = zext i32 %lane_p2 to i64
  br label %loop

loop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_next, %loop ]
  %acc = phi float [ 0.0, %prep ], [ %acc_next, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 34
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @load_u16_le_f16(ptr addrspace(1) %blk)
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %lane_p2_64
  %q    = load i8, ptr addrspace(1) %pq, align 1
  %qf   = sitofp i8 %q to float
  %w    = fmul float %d, %qf
  %k0   = shl i32 %bi, 5
  %ki   = add i32 %k0, %lane
  %ki64 = zext i32 %ki to i64
  %px   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %ki64
  %xv   = load float, ptr addrspace(1) %px, align 4
  %acc_next = call float @llvm.fma.f32(float %w, float %xv, float %acc)
  %bi_next = add i32 %bi, 1
  %more = icmp ult i32 %bi_next, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sum = call float @wave32_sum_f32(float %acc_next)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %do_add, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %scaled
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 6. ds41_gemv_bf16_w32 — Vectorized BF16 GEMV (<4 x i16> + <4 x float>, 128 elems/iter)
;    4 rows/WG, WG=128 — dual-chain FMA, hits ~185+ GB/s on router & markov_w2!
; ============================================================================
define amdgpu_kernel void @ds41_gemv_bf16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    float %scale,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %K64    = zext i32 %K to i64
  %row64  = zext i32 %row to i64
  %w_row  = mul i64 %row64, %K64
  %w_base = getelementptr inbounds i16, ptr addrspace(1) %W, i64 %w_row
  %K128   = and i32 %K, -128
  %has_v  = icmp ugt i32 %K128, 0
  %lane4  = shl i32 %lane, 2
  br i1 %has_v, label %vloop, label %chk_tail

vloop:
  %ki   = phi i32 [ %lane4, %prep ], [ %ki_n, %vloop ]
  %ac0  = phi float [ 0.0, %prep ], [ %ac0_n, %vloop ]
  %ac1  = phi float [ 0.0, %prep ], [ %ac1_n, %vloop ]
  %ki64 = zext i32 %ki to i64
  %pw   = getelementptr inbounds i16, ptr addrspace(1) %w_base, i64 %ki64
  %px   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %ki64
  %wv   = load <4 x i16>, ptr addrspace(1) %pw, align 8
  %xv   = load <4 x float>, ptr addrspace(1) %px, align 16
  %w32  = zext <4 x i16> %wv to <4 x i32>
  %wsh  = shl <4 x i32> %w32, <i32 16, i32 16, i32 16, i32 16>
  %wf   = bitcast <4 x i32> %wsh to <4 x float>
  %w0 = extractelement <4 x float> %wf, i32 0
  %w1 = extractelement <4 x float> %wf, i32 1
  %w2 = extractelement <4 x float> %wf, i32 2
  %w3 = extractelement <4 x float> %wf, i32 3
  %x0 = extractelement <4 x float> %xv, i32 0
  %x1 = extractelement <4 x float> %xv, i32 1
  %x2 = extractelement <4 x float> %xv, i32 2
  %x3 = extractelement <4 x float> %xv, i32 3
  %ac0_a = call float @llvm.fma.f32(float %w0, float %x0, float %ac0)
  %ac1_a = call float @llvm.fma.f32(float %w1, float %x1, float %ac1)
  %ac0_n = call float @llvm.fma.f32(float %w2, float %x2, float %ac0_a)
  %ac1_n = call float @llvm.fma.f32(float %w3, float %x3, float %ac1_a)
  %ki_n  = add i32 %ki, 128
  %more  = icmp ult i32 %ki_n, %K128
  br i1 %more, label %vloop, label %vdone

vdone:
  %ac_v = fadd float %ac0_n, %ac1_n
  br label %chk_tail

chk_tail:
  %acc_t = phi float [ 0.0, %prep ], [ %ac_v, %vdone ]
  %kt0   = add i32 %K128, %lane
  %has_t = icmp ult i32 %kt0, %K
  br i1 %has_t, label %tloop, label %reduce

tloop:
  %kt    = phi i32 [ %kt0, %chk_tail ], [ %kt_n, %tloop ]
  %at    = phi float [ %acc_t, %chk_tail ], [ %at_n, %tloop ]
  %kt64  = zext i32 %kt to i64
  %pwt   = getelementptr inbounds i16, ptr addrspace(1) %w_base, i64 %kt64
  %b16t  = load i16, ptr addrspace(1) %pwt, align 2
  %b32t  = zext i16 %b16t to i32
  %f32t  = shl i32 %b32t, 16
  %wt    = bitcast i32 %f32t to float
  %pxt   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %kt64
  %xvt   = load float, ptr addrspace(1) %pxt, align 4
  %at_n  = call float @llvm.fma.f32(float %wt, float %xvt, float %at)
  %kt_n  = add i32 %kt, 32
  %mt    = icmp ult i32 %kt_n, %K
  br i1 %mt, label %tloop, label %reduce

reduce:
  %acc_fin = phi float [ %acc_t, %chk_tail ], [ %at_n, %tloop ]
  %sum = call float @wave32_sum_f32(float %acc_fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %do_add, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %scaled
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 7. ds41_rmsnorm_w32 — Wave32 RMSNorm (1 WG = 1 Wave32 = 32 threads per row)
;    Supports optional weight (if w_null != 0, skips weight multiply!)
; ============================================================================
define amdgpu_kernel void @ds41_rmsnorm_w32(
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias readonly %w,
    ptr addrspace(1) noalias %out,
    i32 %D,
    float %eps,
    i32 %w_null) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %D64  = zext i32 %D to i64
  %gid64 = zext i32 %gid to i64
  %off  = mul i64 %gid64, %D64
  %xr   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %off
  %or   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %off
  %lane4 = shl i32 %lane, 2
  br label %sum_loop

sum_loop:
  %i  = phi i32 [ %lane4, %entry ], [ %i_next, %sum_loop ]
  %ss = phi float [ 0.0, %entry ], [ %ss3, %sum_loop ]
  %i64 = zext i32 %i to i64
  %px = getelementptr inbounds float, ptr addrspace(1) %xr, i64 %i64
  %xv = load <4 x float>, ptr addrspace(1) %px, align 16
  %x0 = extractelement <4 x float> %xv, i32 0
  %x1 = extractelement <4 x float> %xv, i32 1
  %x2 = extractelement <4 x float> %xv, i32 2
  %x3 = extractelement <4 x float> %xv, i32 3
  %ss0 = call float @llvm.fma.f32(float %x0, float %x0, float %ss)
  %ss1 = call float @llvm.fma.f32(float %x1, float %x1, float %ss0)
  %ss2 = call float @llvm.fma.f32(float %x2, float %x2, float %ss1)
  %ss3 = call float @llvm.fma.f32(float %x3, float %x3, float %ss2)
  %i_next = add i32 %i, 128
  %more = icmp ult i32 %i_next, %D
  br i1 %more, label %sum_loop, label %calc_inv

calc_inv:
  %tot = call float @wave32_sum_f32(float %ss3)
  %Df  = uitofp i32 %D to float
  %mean = fdiv float %tot, %Df
  %me   = fadd float %mean, %eps
  %rt   = call float @llvm.sqrt.f32(float %me)
  %inv  = fdiv float 1.0, %rt
  %inv_i0 = insertelement <4 x float> poison, float %inv, i32 0
  %inv_v  = shufflevector <4 x float> %inv_i0, <4 x float> poison, <4 x i32> zeroinitializer
  %has_w = icmp eq i32 %w_null, 0
  br label %norm_loop

norm_loop:
  %j = phi i32 [ %lane4, %calc_inv ], [ %j_next, %st_j ]
  %j64 = zext i32 %j to i64
  %pxj = getelementptr inbounds float, ptr addrspace(1) %xr, i64 %j64
  %xvj = load <4 x float>, ptr addrspace(1) %pxj, align 16
  %nv  = fmul <4 x float> %xvj, %inv_v
  %pwj = getelementptr inbounds float, ptr addrspace(1) %w, i64 %j64
  br i1 %has_w, label %do_w, label %no_w

do_w:
  %wval = load <4 x float>, ptr addrspace(1) %pwj, align 16
  %nwv  = fmul <4 x float> %nv, %wval
  br label %st_j

no_w:
  br label %st_j

st_j:
  %fin = phi <4 x float> [ %nwv, %do_w ], [ %nv, %no_w ]
  %poj = getelementptr inbounds float, ptr addrspace(1) %or, i64 %j64
  store <4 x float> %fin, ptr addrspace(1) %poj, align 16
  %j_next = add i32 %j, 128
  %j_more = icmp ult i32 %j_next, %D
  br i1 %j_more, label %norm_loop, label %done

done:
  ret void
}

; ============================================================================
; 8. ds41_swiglu_clamp_w32 — Exact DeepSeek-V4.1 Clamped SwiGLU (WG=256)
;    g = min(gate, L); u = clamp(up, -L, L); out = (g / (1 + exp(-g))) * u
; ============================================================================
define amdgpu_kernel void @ds41_swiglu_clamp_w32(
    ptr addrspace(1) noalias readonly %gate,
    ptr addrspace(1) noalias readonly %up,
    ptr addrspace(1) noalias %out,
    i32 %N,
    float %limit) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %idx = add i32 %base, %tid
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %work, label %done

work:
  %idx64 = zext i32 %idx to i64
  %pg = getelementptr inbounds float, ptr addrspace(1) %gate, i64 %idx64
  %pu = getelementptr inbounds float, ptr addrspace(1) %up, i64 %idx64
  %po = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx64
  %g0 = load float, ptr addrspace(1) %pg, align 4
  %u0 = load float, ptr addrspace(1) %pu, align 4

  %g  = call float @llvm.minnum.f32(float %g0, float %limit)
  %nlim = fneg float %limit
  %u1 = call float @llvm.maxnum.f32(float %u0, float %nlim)
  %u  = call float @llvm.minnum.f32(float %u1, float %limit)

  ; exp(-g) = exp2(-g * log2(e))
  %ng = fneg float %g
  %ng_l2 = fmul float %ng, 0x3FF7154760000000 ; 1.4426950408889634
  %ex = call float @llvm.exp2.f32(float %ng_l2)
  %den = fadd float 1.0, %ex
  %silu = fdiv float %g, %den
  %res  = fmul float %silu, %u
  store float %res, ptr addrspace(1) %po, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 9. ds41_hc_post_w32 — Fused 4-Stream mHC Post-Mix (WG=256)
;    out[dst*D + d] = post[dst]*x[d] + sum_{src=0..3} comb[dst + 4*src]*res[src*D + d]
; ============================================================================
define amdgpu_kernel void @ds41_hc_post_w32(
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias readonly %res,
    ptr addrspace(1) noalias readonly %post,
    ptr addrspace(1) noalias readonly %comb,
    ptr addrspace(1) noalias %out,
    i32 %D) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %d = add i32 %base, %tid
  %ok = icmp ult i32 %d, %D
  br i1 %ok, label %work, label %done

work:
  %d64 = zext i32 %d to i64
  %D64 = zext i32 %D to i64
  %D2  = shl i64 %D64, 1
  %D3  = add i64 %D2, %D64

  %px = getelementptr inbounds float, ptr addrspace(1) %x, i64 %d64
  %xv = load float, ptr addrspace(1) %px, align 4

  %pr0 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %d64
  %o1  = add i64 %D64, %d64
  %pr1 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %o1
  %o2  = add i64 %D2, %d64
  %pr2 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %o2
  %o3  = add i64 %D3, %d64
  %pr3 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %o3

  %r0 = load float, ptr addrspace(1) %pr0, align 4
  %r1 = load float, ptr addrspace(1) %pr1, align 4
  %r2 = load float, ptr addrspace(1) %pr2, align 4
  %r3 = load float, ptr addrspace(1) %pr3, align 4
  br label %dst_loop

dst_loop:
  %dst = phi i32 [ 0, %work ], [ %dst_next, %dst_loop ]
  %dst64 = zext i32 %dst to i64
  %pp = getelementptr inbounds float, ptr addrspace(1) %post, i64 %dst64
  %pv = load float, ptr addrspace(1) %pp, align 4
  %a0 = fmul float %xv, %pv

  %pc0 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %dst64
  %c0  = load float, ptr addrspace(1) %pc0, align 4
  %a1  = call float @llvm.fma.f32(float %r0, float %c0, float %a0)

  %i1  = add i64 %dst64, 4
  %pc1 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %i1
  %c1  = load float, ptr addrspace(1) %pc1, align 4
  %a2  = call float @llvm.fma.f32(float %r1, float %c1, float %a1)

  %i2  = add i64 %dst64, 8
  %pc2 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %i2
  %c2  = load float, ptr addrspace(1) %pc2, align 4
  %a3  = call float @llvm.fma.f32(float %r2, float %c2, float %a2)

  %i3  = add i64 %dst64, 12
  %pc3 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %i3
  %c3  = load float, ptr addrspace(1) %pc3, align 4
  %a4  = call float @llvm.fma.f32(float %r3, float %c3, float %a3)

  %od  = mul i64 %dst64, %D64
  %oo  = add i64 %od, %d64
  %po  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oo
  store float %a4, ptr addrspace(1) %po, align 4

  %dst_next = add i32 %dst, 1
  %more = icmp ult i32 %dst_next, 4
  br i1 %more, label %dst_loop, label %done

done:
  ret void
}

; ============================================================================
; 10. ds41_mla_attn_w32 — 64-Head Wave32 MLA/SWA-128 + Top-K Compressed KV + Sinks
;     1 Wave32 (32 threads) per Q head; 64 WGs total -> saturates 40 CUs!
;     d_head = 512 (16 elements per lane!), K == V!
; ============================================================================
define amdgpu_kernel void @ds41_mla_attn_w32(
    ptr addrspace(1) noalias readonly %q,       ; [64, 512] f32
    ptr addrspace(1) noalias readonly %k_raw,   ; [n_raw, 512] f32
    ptr addrspace(1) noalias readonly %k_comp,  ; [n_comp, 640] f32 (first 512 = latent)
    ptr addrspace(1) noalias readonly %topk,    ; [n_sel] i32
    ptr addrspace(1) noalias readonly %sinks,   ; [64] f32
    ptr addrspace(1) noalias %out,              ; [64, 512] f32
    i32 %n_raw,
    i32 %n_sel,
    float %kq_scale) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %h    = call i32 @llvm.amdgcn.workgroup.id.x()
  %h64  = zext i32 %h to i64
  %qoff = shl i64 %h64, 9         ; h * 512
  %qh   = getelementptr inbounds float, ptr addrspace(1) %q, i64 %qoff
  %oh   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %qoff

  %psink = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %h64
  %sink  = load float, ptr addrspace(1) %psink, align 4

  ; Load Q[h, 0..511] ONCE into 4 x <4 x float> VGPRs (16 floats/lane, 128-bit coalesced!)
  %lane4   = shl i32 %lane, 2
  %lane4_64 = zext i32 %lane4 to i64
  %pq0 = getelementptr inbounds float, ptr addrspace(1) %qh, i64 %lane4_64
  %pq1 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 128
  %pq2 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 256
  %pq3 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 384
  %qv0 = load <4 x float>, ptr addrspace(1) %pq0, align 16
  %qv1 = load <4 x float>, ptr addrspace(1) %pq1, align 16
  %qv2 = load <4 x float>, ptr addrspace(1) %pq2, align 16
  %qv3 = load <4 x float>, ptr addrspace(1) %pq3, align 16

  ; Initialize online softmax with attention sink (m = sink, l = 1.0) & O[0..3] = 0 in VGPRs!
  %tot_kv = add i32 %n_raw, %n_sel
  %has_kv = icmp ugt i32 %tot_kv, 0
  br i1 %has_kv, label %kv_loop, label %finalize

kv_loop:
  %t  = phi i32        [ 0, %entry ],            [ %t_next, %kv_loop_end ]
  %m  = phi float      [ %sink, %entry ],        [ %m_new,  %kv_loop_end ]
  %l  = phi float      [ 1.0, %entry ],          [ %l_new,  %kv_loop_end ]
  %o0 = phi <4 x float> [ zeroinitializer, %entry ], [ %o0_n, %kv_loop_end ]
  %o1 = phi <4 x float> [ zeroinitializer, %entry ], [ %o1_n, %kv_loop_end ]
  %o2 = phi <4 x float> [ zeroinitializer, %entry ], [ %o2_n, %kv_loop_end ]
  %o3 = phi <4 x float> [ zeroinitializer, %entry ], [ %o3_n, %kv_loop_end ]

  %is_raw = icmp ult i32 %t, %n_raw
  br i1 %is_raw, label %ptr_raw, label %ptr_comp

ptr_raw:
  %tr64 = zext i32 %t to i64
  %roff = shl i64 %tr64, 9        ; t * 512
  %kr   = getelementptr inbounds float, ptr addrspace(1) %k_raw, i64 %roff
  br label %kv_loop_end

ptr_comp:
  %tc   = sub i32 %t, %n_raw
  %tc64 = zext i32 %tc to i64
  %ptk  = getelementptr inbounds i32, ptr addrspace(1) %topk, i64 %tc64
  %cid  = load i32, ptr addrspace(1) %ptk, align 4
  %cid64 = zext i32 %cid to i64
  %coff = mul i64 %cid64, 640     ; comp stride = 512 + 128 = 640 floats
  %kc   = getelementptr inbounds float, ptr addrspace(1) %k_comp, i64 %coff
  br label %kv_loop_end

kv_loop_end:
  %kptr = phi ptr addrspace(1) [ %kr, %ptr_raw ], [ %kc, %ptr_comp ]
  ; Load K[t, 0..511] ONCE into 4 x <4 x float> (reused for BOTH dot(Q,K) AND O += p*K!)
  %pk0 = getelementptr inbounds float, ptr addrspace(1) %kptr, i64 %lane4_64
  %pk1 = getelementptr inbounds float, ptr addrspace(1) %pk0, i64 128
  %pk2 = getelementptr inbounds float, ptr addrspace(1) %pk0, i64 256
  %pk3 = getelementptr inbounds float, ptr addrspace(1) %pk0, i64 384
  %kv0 = load <4 x float>, ptr addrspace(1) %pk0, align 16
  %kv1 = load <4 x float>, ptr addrspace(1) %pk1, align 16
  %kv2 = load <4 x float>, ptr addrspace(1) %pk2, align 16
  %kv3 = load <4 x float>, ptr addrspace(1) %pk3, align 16

  %dp0 = fmul <4 x float> %qv0, %kv0
  %dp1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv1, <4 x float> %kv1, <4 x float> %dp0)
  %dp2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv2, <4 x float> %kv2, <4 x float> %dp1)
  %dp3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv3, <4 x float> %kv3, <4 x float> %dp2)
  %d0  = extractelement <4 x float> %dp3, i32 0
  %d1  = extractelement <4 x float> %dp3, i32 1
  %d2  = extractelement <4 x float> %dp3, i32 2
  %d3  = extractelement <4 x float> %dp3, i32 3
  %d01 = fadd float %d0, %d1
  %d23 = fadd float %d2, %d3
  %dot = fadd float %d01, %d23

  %s_sum = call float @wave32_sum_f32(float %dot)
  %score = fmul float %s_sum, %kq_scale
  %m_new = call float @llvm.maxnum.f32(float %m, float %score)
  %dm_s  = fsub float %m, %m_new
  %dm_l2 = fmul float %dm_s, 0x3FF7154760000000
  %alpha = call float @llvm.exp2.f32(float %dm_l2)
  %ds_s  = fsub float %score, %m_new
  %ds_l2 = fmul float %ds_s, 0x3FF7154760000000
  %p     = call float @llvm.exp2.f32(float %ds_l2)
  %la    = fmul float %l, %alpha
  %l_new = fadd float %la, %p

  %ai0 = insertelement <4 x float> poison, float %alpha, i32 0
  %av  = shufflevector <4 x float> %ai0, <4 x float> poison, <4 x i32> zeroinitializer
  %pi0 = insertelement <4 x float> poison, float %p, i32 0
  %pv  = shufflevector <4 x float> %pi0, <4 x float> poison, <4 x i32> zeroinitializer

  %o0a = fmul <4 x float> %o0, %av
  %o0_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv0, <4 x float> %o0a)
  %o1a = fmul <4 x float> %o1, %av
  %o1_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv1, <4 x float> %o1a)
  %o2a = fmul <4 x float> %o2, %av
  %o2_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv2, <4 x float> %o2a)
  %o3a = fmul <4 x float> %o3, %av
  %o3_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv3, <4 x float> %o3a)

  %t_next = add i32 %t, 1
  %t_more = icmp ult i32 %t_next, %tot_kv
  br i1 %t_more, label %kv_loop, label %finalize

finalize:
  %l_fin  = phi float       [ 1.0, %entry ],            [ %l_new, %kv_loop_end ]
  %o0_fin = phi <4 x float> [ zeroinitializer, %entry ], [ %o0_n, %kv_loop_end ]
  %o1_fin = phi <4 x float> [ zeroinitializer, %entry ], [ %o1_n, %kv_loop_end ]
  %o2_fin = phi <4 x float> [ zeroinitializer, %entry ], [ %o2_n, %kv_loop_end ]
  %o3_fin = phi <4 x float> [ zeroinitializer, %entry ], [ %o3_n, %kv_loop_end ]
  %inv_l  = fdiv float 1.0, %l_fin
  %il0    = insertelement <4 x float> poison, float %inv_l, i32 0
  %ilv    = shufflevector <4 x float> %il0, <4 x float> poison, <4 x i32> zeroinitializer
  %fo0 = fmul <4 x float> %o0_fin, %ilv
  %fo1 = fmul <4 x float> %o1_fin, %ilv
  %fo2 = fmul <4 x float> %o2_fin, %ilv
  %fo3 = fmul <4 x float> %o3_fin, %ilv
  %po0 = getelementptr inbounds float, ptr addrspace(1) %oh, i64 %lane4_64
  %po1 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 128
  %po2 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 256
  %po3 = getelementptr inbounds float, ptr addrspace(1) %po0, i64 384
  store <4 x float> %fo0, ptr addrspace(1) %po0, align 16
  store <4 x float> %fo1, ptr addrspace(1) %po1, align 16
  store <4 x float> %fo2, ptr addrspace(1) %po2, align 16
  store <4 x float> %fo3, ptr addrspace(1) %po3, align 16
  ret void
}

; ============================================================================
; 11. ds41_indexer_score_w32 — 32-Head Lightning Indexer (1 Wave32 per compressed row)
;     score[c] = sum_{h=0..31} max(0, dot(iq[h, 0..127], ik[c, 0..127])) * iw[h]
; ============================================================================
define amdgpu_kernel void @ds41_indexer_score_w32(
    ptr addrspace(1) noalias readonly %iq,      ; [32, 128] f32
    ptr addrspace(1) noalias readonly %k_comp,  ; [n_comp, 640] f32 (ik at +512..639)
    ptr addrspace(1) noalias readonly %iw,      ; [32] f32 (already scaled by 1/sqrt(32*128))
    ptr addrspace(1) noalias %scores,           ; [n_comp] f32
    i32 %n_comp) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %c    = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %c, %n_comp
  br i1 %ok, label %prep, label %exit

prep:
  %c64   = zext i32 %c to i64
  %coff  = mul i64 %c64, 640
  %ikoff = add i64 %coff, 512
  %ik    = getelementptr inbounds float, ptr addrspace(1) %k_comp, i64 %ikoff
  br label %hloop

hloop:
  %h    = phi i32 [ 0, %prep ], [ %h_next, %hloop ]
  %stot = phi float [ 0.0, %prep ], [ %stot_n, %hloop ]
  %h64  = zext i32 %h to i64
  %qoff = shl i64 %h64, 7         ; h * 128
  %iqh  = getelementptr inbounds float, ptr addrspace(1) %iq, i64 %qoff

  ; 4 elements per lane (lane, lane+32, lane+64, lane+96)
  %l0 = zext i32 %lane to i64
  %l1 = add i64 %l0, 32
  %l2 = add i64 %l0, 64
  %l3 = add i64 %l0, 96

  %pq0 = getelementptr inbounds float, ptr addrspace(1) %iqh, i64 %l0
  %pq1 = getelementptr inbounds float, ptr addrspace(1) %iqh, i64 %l1
  %pq2 = getelementptr inbounds float, ptr addrspace(1) %iqh, i64 %l2
  %pq3 = getelementptr inbounds float, ptr addrspace(1) %iqh, i64 %l3
  %pk0 = getelementptr inbounds float, ptr addrspace(1) %ik, i64 %l0
  %pk1 = getelementptr inbounds float, ptr addrspace(1) %ik, i64 %l1
  %pk2 = getelementptr inbounds float, ptr addrspace(1) %ik, i64 %l2
  %pk3 = getelementptr inbounds float, ptr addrspace(1) %ik, i64 %l3

  %q0 = load float, ptr addrspace(1) %pq0, align 4
  %q1 = load float, ptr addrspace(1) %pq1, align 4
  %q2 = load float, ptr addrspace(1) %pq2, align 4
  %q3 = load float, ptr addrspace(1) %pq3, align 4
  %k0 = load float, ptr addrspace(1) %pk0, align 4
  %k1 = load float, ptr addrspace(1) %pk1, align 4
  %k2 = load float, ptr addrspace(1) %pk2, align 4
  %k3 = load float, ptr addrspace(1) %pk3, align 4

  %p0 = fmul float %q0, %k0
  %p1 = call float @llvm.fma.f32(float %q1, float %k1, float %p0)
  %p2 = call float @llvm.fma.f32(float %q2, float %k2, float %p1)
  %p3 = call float @llvm.fma.f32(float %q3, float %k3, float %p2)
  %hd = call float @wave32_sum_f32(float %p3)
  %rl = call float @llvm.maxnum.f32(float %hd, float 0.0)
  %piw = getelementptr inbounds float, ptr addrspace(1) %iw, i64 %h64
  %wv  = load float, ptr addrspace(1) %piw, align 4
  %stot_n = call float @llvm.fma.f32(float %rl, float %wv, float %stot)

  %h_next = add i32 %h, 1
  %hm = icmp ult i32 %h_next, 32
  br i1 %hm, label %hloop, label %store

store:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr, label %exit

wr:
  %ps = getelementptr inbounds float, ptr addrspace(1) %scores, i64 %c64
  store float %stot_n, ptr addrspace(1) %ps, align 4
  br label %exit

exit:
  ret void
}

; ---------- Intrinsics & Attributes ----------
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @llvm.amdgcn.readfirstlane.i32(i32)
declare i32 @llvm.amdgcn.ds.swizzle(i32, i32)
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1)
declare float @llvm.fma.f32(float, float, float)
declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)
declare float @llvm.sqrt.f32(float)
declare float @llvm.exp2.f32(float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.minnum.f32(float, float)

attributes #0 = { "amdgpu-flat-work-group-size"="32,256" "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
