; jaikooo-braid Phase 2 — GPU-Native mHC, RoPE/YaRN, MXFP4 & Batched B=1..5 Quantized GEMM Kernels
; Ninmu Labs (London, UK) — MIT License
;
; All kernels are Wave32 gfx1151 with ZERO scratch spills (private_segment_fixed_size == 0):
;   1. ds41_hc_mixes_proj_w32 — GPU RMSNorm(inpL[20480]) + F32 hc_fn[24, 20480] GEMV (24 WGs x 32)
;   2. ds41_hc_sinkhorn_w32   — GPU pre[4], post[4], Sinkhorn-20 comb[16] (1 WG x 32)
;   3. ds41_hc_pre_w32        — GPU 4-stream pre-collapse (D=5120, WG=256)
;   4. ds41_rope_off_w32      — GPU exact standard/YaRN RoPE & inverse de-RoPE at offset n_nope (n_head WGs x 32)
;   5. ds41_gemv_f32_w32      — GPU F32 GEMV (DSpark router, 4 rows/WG, WG=128)
;   6. ds41_gemv_mxfp4_w32    — GPU Wave32 MXFP4 GEMV (17 B/32 elems, v_perm_b32 FP4 E2M1 + E8M0, 4 rows/WG)
;   7. ds41_gemm_q5k_b5_w32   — Batched B=1..5 Q5_K GEMM (1 weight load serves up to 5 tokens -> 5x BW!)
;   8. ds41_gemm_q8_0_b5_w32  — Batched B=1..5 Q8_0 GEMM (1 weight load serves up to 5 tokens -> 5x BW!)
;   9. ds41_gemm_bf16_b5_w32  — Batched B=1..5 BF16 GEMM (1 weight load serves up to 5 tokens -> 5x BW!)
;  10. ds41_gemm_iq1m_b5_w32  — Masked B=1..5 IQ1_M expert GEMM (1 weight load serves all masked tokens!)
;  11. ds41_gemm_iq2xxs_b5_w32— Masked B=1..5 IQ2_XXS expert GEMM
;  12. ds41_gemm_iq2xs_b5_w32 — Masked B=1..5 IQ2_XS expert GEMM
;  13. ds41_gemm_mxfp4_b5_w32 — Masked B=1..5 MXFP4 DSpark expert GEMM

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@p2_lds_hc   = internal addrspace(3) global [16 x float] undef, align 16
@p2_lds_am_v = internal addrspace(3) global [8 x float]  undef, align 16
@p2_lds_am_i = internal addrspace(3) global [8 x i32]    undef, align 16
@p2_lds_prn  = internal addrspace(3) global [8 x float]  undef, align 16

define internal float @p2_wave32_sum(float %val) alwaysinline {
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
  %i8 = bitcast float %v8 to i32
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %i8, i32 %i8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16 = bitcast i32 %s16 to float
  %v16 = fadd float %v8, %f16
  ret float %v16
}

define internal float @p2_exp_f32(float %x) alwaysinline {
  %xl = fmul float %x, 0x3FF7154760000000
  %e  = call float @llvm.exp2.f32(float %xl)
  ret float %e
}

define internal float @p2_sig_f32(float %x) alwaysinline {
  %nx = fneg float %x
  %ex = call float @p2_exp_f32(float %nx)
  %dn = fadd float 1.0, %ex
  %r  = fdiv float 1.0, %dn
  ret float %r
}

; Exact 5-instruction v_perm_b32 FP4 E2M1 nibble [0..15] -> IEEE FP32 (0.0 ULP bit-exact!)
define internal float @p2_fp4_e2m1_to_f32(i32 %nib) alwaysinline {
  %msel = and i32 %nib, 7
  ; LUT hi-bytes of FP16: {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}
  %hb   = call i32 @llvm.amdgcn.perm(i32 1178878528, i32 1044133888, i32 %msel) ; 0x46444240, 0x3E3C3800
  %hb8  = and i32 %hb, 255
  %sbit = and i32 %nib, 8
  %s8   = shl i32 %sbit, 4           ; 0x80 if negative
  %hi   = or i32 %hb8, %s8
  %f16i = shl i32 %hi, 8
  %f16t = trunc i32 %f16i to i16
  %h    = bitcast i16 %f16t to half
  %f    = fpext half %h to float
  ret float %f
}

; Exact GGML E8M0 scale (2^(e - 127)) to FP32!
define internal float @p2_e8m0_to_f32(i8 %eb) alwaysinline {
  %e32 = zext i8 %eb to i32
  %z   = icmp eq i32 %e32, 0
  %sh  = shl i32 %e32, 23
  %u   = select i1 %z, i32 4194304, i32 %sh ; e=0 -> 2^-127 = 0x00400000? Wait: GGML_E8M0_TO_FP32_HALF(0)=2^-128, so full 2^(e-127) for e=0 is 2^-127 = 0x00400000
  %f   = bitcast i32 %u to float
  ret float %f
}

define internal float @p2_load_f16(ptr addrspace(1) %p) alwaysinline {
  %h = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %h to float
  ret float %f
}

define internal float @p2_load_u16_f16(ptr addrspace(1) %p) alwaysinline {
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

; ============================================================================
; 1. ds41_hc_mixes_proj_w32 — GPU RMSNorm(inpL[D4]) + hc_fn[24, D4] GEMV
;    Grid: 24 WGs x 256 threads (8 Wave32s per mix row -> 192 waves across 40 CUs!).
;    Computes ss (norm) & dot(hc_fn[r], inpL) in ONE single vectorized pass!
; ============================================================================
define amdgpu_kernel void @ds41_hc_mixes_proj_w32(
    ptr addrspace(1) noalias readonly %inpL,   ; [D4] f32
    ptr addrspace(1) noalias readonly %hc_fn,  ; [24, D4] f32
    ptr addrspace(1) noalias %mixes_out,       ; [24] f32
    i32 %D4,
    float %norm_eps) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %r    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %r64  = zext i32 %r to i64
  %D64  = zext i32 %D4 to i64
  %w_off = mul i64 %r64, %D64
  %wr   = getelementptr inbounds float, ptr addrspace(1) %hc_fn, i64 %w_off
  %tid4 = shl i32 %tid, 2
  %has0 = icmp ult i32 %tid4, %D4
  br i1 %has0, label %loop, label %wred

loop:
  %i   = phi i32 [ %tid4, %entry ], [ %i_n, %loop ]
  %ss  = phi float [ 0.0, %entry ], [ %ss3, %loop ]
  %dot = phi float [ 0.0, %entry ], [ %dot3, %loop ]
  %i64 = zext i32 %i to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %wr, i64 %i64
  %xv  = load <4 x float>, ptr addrspace(1) %px, align 16
  %wv  = load <4 x float>, ptr addrspace(1) %pw, align 16
  %x0 = extractelement <4 x float> %xv, i32 0
  %x1 = extractelement <4 x float> %xv, i32 1
  %x2 = extractelement <4 x float> %xv, i32 2
  %x3 = extractelement <4 x float> %xv, i32 3
  %w0 = extractelement <4 x float> %wv, i32 0
  %w1 = extractelement <4 x float> %wv, i32 1
  %w2 = extractelement <4 x float> %wv, i32 2
  %w3 = extractelement <4 x float> %wv, i32 3
  %ss0  = call float @llvm.fma.f32(float %x0, float %x0, float %ss)
  %ss1  = call float @llvm.fma.f32(float %x1, float %x1, float %ss0)
  %ss2  = call float @llvm.fma.f32(float %x2, float %x2, float %ss1)
  %ss3  = call float @llvm.fma.f32(float %x3, float %x3, float %ss2)
  %dot0 = call float @llvm.fma.f32(float %w0, float %x0, float %dot)
  %dot1 = call float @llvm.fma.f32(float %w1, float %x1, float %dot0)
  %dot2 = call float @llvm.fma.f32(float %w2, float %x2, float %dot1)
  %dot3 = call float @llvm.fma.f32(float %w3, float %x3, float %dot2)
  %i_n = add i32 %i, 1024
  %m   = icmp ult i32 %i_n, %D4
  br i1 %m, label %loop, label %wred

wred:
  %ss_f  = phi float [ 0.0, %entry ], [ %ss3, %loop ]
  %dot_f = phi float [ 0.0, %entry ], [ %dot3, %loop ]
  %wss   = call float @p2_wave32_sum(float %ss_f)
  %wdot  = call float @p2_wave32_sum(float %dot_f)
  %is0   = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_lds, label %sync

wr_lds:
  %ps_l = getelementptr inbounds [16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 %wave
  store float %wss, ptr addrspace(3) %ps_l, align 4
  %wd_i = add i32 %wave, 8
  %pd_l = getelementptr inbounds [16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 %wd_i
  store float %wdot, ptr addrspace(3) %pd_l, align 4
  br label %sync

sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %st, label %exit

st:
  %s0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 0), align 4
  %s1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 1), align 4
  %s2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 2), align 4
  %s3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 3), align 4
  %s4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 4), align 4
  %s5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 5), align 4
  %s6 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 6), align 4
  %s7 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 7), align 4
  %sa = fadd float %s0, %s1
  %sb = fadd float %s2, %s3
  %sc = fadd float %s4, %s5
  %sd = fadd float %s6, %s7
  %s03 = fadd float %sa, %sb
  %s47 = fadd float %sc, %sd
  %tot_ss = fadd float %s03, %s47

  %d0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 8),  align 4
  %d1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 9),  align 4
  %d2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 10), align 4
  %d3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 11), align 4
  %d4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 12), align 4
  %d5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 13), align 4
  %d6 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 14), align 4
  %d7 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @p2_lds_hc, i32 0, i32 15), align 4
  %da = fadd float %d0, %d1
  %db = fadd float %d2, %d3
  %dc = fadd float %d4, %d5
  %dd = fadd float %d6, %d7
  %d03 = fadd float %da, %db
  %d47 = fadd float %dc, %dd
  %tot_dot = fadd float %d03, %d47

  %Df   = uitofp i32 %D4 to float
  %mean = fdiv float %tot_ss, %Df
  %me   = fadd float %mean, %norm_eps
  %rt   = call float @llvm.sqrt.f32(float %me)
  %res  = fdiv float %tot_dot, %rt
  %po   = getelementptr inbounds float, ptr addrspace(1) %mixes_out, i64 %r64
  store float %res, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 2. ds41_hc_sinkhorn_w32 — GPU pre[4], post[4], Sinkhorn-20 comb[16]
;    1 WG x 32 threads (16 lanes hold comb[dst + 4*src] in VGPRs -> ZERO scratch!)
; ============================================================================
define amdgpu_kernel void @ds41_hc_sinkhorn_w32(
    ptr addrspace(1) noalias readonly %mixes,   ; [24] f32
    ptr addrspace(1) noalias readonly %scale,   ; [3] f32
    ptr addrspace(1) noalias readonly %base,    ; [24] f32
    ptr addrspace(1) noalias %pre_out,          ; [4] f32
    ptr addrspace(1) noalias %post_out,         ; [4] f32
    ptr addrspace(1) noalias %comb_out,         ; [16] f32
    float %hc_eps,
    i32 %iters) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %sc0  = load float, ptr addrspace(1) %scale, align 4
  %psc1 = getelementptr inbounds float, ptr addrspace(1) %scale, i64 1
  %sc1  = load float, ptr addrspace(1) %psc1, align 4
  %psc2 = getelementptr inbounds float, ptr addrspace(1) %scale, i64 2
  %sc2  = load float, ptr addrspace(1) %psc2, align 4

  ; Lanes 0..3 compute pre[0..3] and post[0..3]
  %is_lt4 = icmp ult i32 %lane, 4
  br i1 %is_lt4, label %do_pp, label %check_comb

do_pp:
  %l64 = zext i32 %lane to i64
  %pm0 = getelementptr inbounds float, ptr addrspace(1) %mixes, i64 %l64
  %pb0 = getelementptr inbounds float, ptr addrspace(1) %base, i64 %l64
  %m0  = load float, ptr addrspace(1) %pm0, align 4
  %b0  = load float, ptr addrspace(1) %pb0, align 4
  %v0  = call float @llvm.fma.f32(float %m0, float %sc0, float %b0)
  %s0  = call float @p2_sig_f32(float %v0)
  %pr  = fadd float %s0, %hc_eps
  %ppr = getelementptr inbounds float, ptr addrspace(1) %pre_out, i64 %l64
  store float %pr, ptr addrspace(1) %ppr, align 4

  %l4  = add i64 %l64, 4
  %pm1 = getelementptr inbounds float, ptr addrspace(1) %mixes, i64 %l4
  %pb1 = getelementptr inbounds float, ptr addrspace(1) %base, i64 %l4
  %m1  = load float, ptr addrspace(1) %pm1, align 4
  %b1  = load float, ptr addrspace(1) %pb1, align 4
  %v1  = call float @llvm.fma.f32(float %m1, float %sc1, float %b1)
  %s1  = call float @p2_sig_f32(float %v1)
  %po  = fmul float %s1, 2.0
  %ppo = getelementptr inbounds float, ptr addrspace(1) %post_out, i64 %l64
  store float %po, ptr addrspace(1) %ppo, align 4
  br label %check_comb

check_comb:
  ; Lanes 0..15 hold c[k] where k = dst + 4*src (dst = lane & 3, src = lane >> 2)
  %k_cl = and i32 %lane, 15
  %k64  = zext i32 %k_cl to i64
  %k8   = add i64 %k64, 8
  %pmc  = getelementptr inbounds float, ptr addrspace(1) %mixes, i64 %k8
  %pbc  = getelementptr inbounds float, ptr addrspace(1) %base, i64 %k8
  %mc   = load float, ptr addrspace(1) %pmc, align 4
  %bc   = load float, ptr addrspace(1) %pbc, align 4
  %cv   = call float @llvm.fma.f32(float %mc, float %sc2, float %bc)

  ; Row softmax over dst (XOR 1 & XOR 2 within each 4-lane quad = same src!)
  %ci0  = bitcast float %cv to i32
  %mx1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %ci0, i32 1055)
  %mx1f = bitcast i32 %mx1i to float
  %mx1  = call float @llvm.maxnum.f32(float %cv, float %mx1f)
  %mx1a = bitcast float %mx1 to i32
  %mx2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mx1a, i32 2079)
  %mx2f = bitcast i32 %mx2i to float
  %rmx  = call float @llvm.maxnum.f32(float %mx1, float %mx2f)

  %dc   = fsub float %cv, %rmx
  %ec   = call float @p2_exp_f32(float %dc)
  %ei0  = bitcast float %ec to i32
  %sm1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %ei0, i32 1055)
  %sm1f = bitcast i32 %sm1i to float
  %sm1  = fadd float %ec, %sm1f
  %sm1a = bitcast float %sm1 to i32
  %sm2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %sm1a, i32 2079)
  %sm2f = bitcast i32 %sm2i to float
  %rsm  = fadd float %sm1, %sm2f

  %c_sm = fdiv float %ec, %rsm
  %c_0  = fadd float %c_sm, %hc_eps

  ; First column norm over src (XOR 4 & XOR 8 -> same dst across src=0..3!)
  %c0i  = bitcast float %c_0 to i32
  %cs1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %c0i, i32 4127)
  %cs1f = bitcast i32 %cs1i to float
  %cs1  = fadd float %c_0, %cs1f
  %cs1a = bitcast float %cs1 to i32
  %cs2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %cs1a, i32 8223)
  %cs2f = bitcast i32 %cs2i to float
  %csum = fadd float %cs1, %cs2f
  %cden = fadd float %csum, %hc_eps
  %c_1  = fdiv float %c_0, %cden
  br label %sk_loop

sk_loop:
  %it = phi i32 [ 1, %check_comb ], [ %it_n, %sk_loop ]
  %c  = phi float [ %c_1, %check_comb ], [ %c_col, %sk_loop ]

  ; Row norm (XOR 1 & XOR 2)
  %ri0  = bitcast float %c to i32
  %rs1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %ri0, i32 1055)
  %rs1f = bitcast i32 %rs1i to float
  %rs1  = fadd float %c, %rs1f
  %rs1a = bitcast float %rs1 to i32
  %rs2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %rs1a, i32 2079)
  %rs2f = bitcast i32 %rs2i to float
  %rsum = fadd float %rs1, %rs2f
  %rden = fadd float %rsum, %hc_eps
  %c_row = fdiv float %c, %rden

  ; Col norm (XOR 4 & XOR 8)
  %ki0  = bitcast float %c_row to i32
  %ks1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %ki0, i32 4127)
  %ks1f = bitcast i32 %ks1i to float
  %ks1  = fadd float %c_row, %ks1f
  %ks1a = bitcast float %ks1 to i32
  %ks2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %ks1a, i32 8223)
  %ks2f = bitcast i32 %ks2i to float
  %ksum = fadd float %ks1, %ks2f
  %kden = fadd float %ksum, %hc_eps
  %c_col = fdiv float %c_row, %kden

  %it_n = add i32 %it, 1
  %more = icmp ult i32 %it_n, %iters
  br i1 %more, label %sk_loop, label %sk_done

sk_done:
  %is_lt16 = icmp ult i32 %lane, 16
  br i1 %is_lt16, label %st_c, label %exit

st_c:
  %pco = getelementptr inbounds float, ptr addrspace(1) %comb_out, i64 %k64
  store float %c_col, ptr addrspace(1) %pco, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 3. ds41_hc_pre_w32 — GPU 4-stream pre-collapse (WG=256)
; ============================================================================
define amdgpu_kernel void @ds41_hc_pre_w32(
    ptr addrspace(1) noalias readonly %inpL,
    ptr addrspace(1) noalias readonly %pre,
    ptr addrspace(1) noalias %cur_out,
    i32 %D,
    i32 %has_pre) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b   = shl i32 %gid, 8
  %d   = add i32 %b, %tid
  %ok  = icmp ult i32 %d, %D
  br i1 %ok, label %work, label %done

work:
  %d64 = zext i32 %d to i64
  %D64 = zext i32 %D to i64
  %p0  = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %d64
  %v0  = load float, ptr addrspace(1) %p0, align 4
  %hp  = icmp ne i32 %has_pre, 0
  br i1 %hp, label %mix, label %copy0

copy0:
  %po0 = getelementptr inbounds float, ptr addrspace(1) %cur_out, i64 %d64
  store float %v0, ptr addrspace(1) %po0, align 4
  br label %done

mix:
  %D2  = shl i64 %D64, 1
  %D3  = add i64 %D2, %D64
  %o1  = add i64 %D64, %d64
  %o2  = add i64 %D2, %d64
  %o3  = add i64 %D3, %d64
  %p1  = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %o1
  %p2  = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %o2
  %p3  = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %o3
  %v1  = load float, ptr addrspace(1) %p1, align 4
  %v2  = load float, ptr addrspace(1) %p2, align 4
  %v3  = load float, ptr addrspace(1) %p3, align 4

  %w0 = load float, ptr addrspace(1) %pre, align 4
  %pw1 = getelementptr inbounds float, ptr addrspace(1) %pre, i64 1
  %w1 = load float, ptr addrspace(1) %pw1, align 4
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %pre, i64 2
  %w2 = load float, ptr addrspace(1) %pw2, align 4
  %pw3 = getelementptr inbounds float, ptr addrspace(1) %pre, i64 3
  %w3 = load float, ptr addrspace(1) %pw3, align 4

  %a0 = fmul float %v0, %w0
  %a1 = call float @llvm.fma.f32(float %v1, float %w1, float %a0)
  %a2 = call float @llvm.fma.f32(float %v2, float %w2, float %a1)
  %a3 = call float @llvm.fma.f32(float %v3, float %w3, float %a2)
  %po = getelementptr inbounds float, ptr addrspace(1) %cur_out, i64 %d64
  store float %a3, ptr addrspace(1) %po, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 4. ds41_rope_off_w32 — GPU Exact Standard / YaRN RoPE & De-RoPE at offset n_nope
;    Grid: n_heads WGs x 32 threads (1 lane = 1 pair (2*lane, 2*lane+1) for n_rope=64!)
; ============================================================================
define amdgpu_kernel void @ds41_rope_off_w32(
    ptr addrspace(1) noalias %vec,
    i32 %head_dim,
    i32 %n_nope,
    i32 %n_rope,
    i32 %pos,
    float %freq_base,
    i32 %is_yarn,
    float %yarn_factor,
    float %low_c,
    float %high_c,
    float %mscale,
    i32 %inverse) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %h    = call i32 @llvm.amdgcn.workgroup.id.x()
  %half = lshr i32 %n_rope, 1
  %ok   = icmp ult i32 %lane, %half
  br i1 %ok, label %work, label %exit

work:
  ; freq = freq_base ^ (-2*lane / n_rope) = exp2((-2*lane/n_rope) * log2(freq_base))
  %lf   = uitofp i32 %lane to float
  %rf   = uitofp i32 %n_rope to float
  %t2   = fmul float %lf, -2.0
  %exp_p = fdiv float %t2, %rf
  %l2b  = call float @llvm.log2.f32(float %freq_base)
  %p_l2 = fmul float %exp_p, %l2b
  %fr0  = call float @llvm.exp2.f32(float %p_l2)

  %use_y = icmp ne i32 %is_yarn, 0
  br i1 %use_y, label %yarn, label %no_yarn

yarn:
  %num  = fsub float %lf, %low_c
  %den0 = fsub float %high_c, %low_c
  %den  = call float @llvm.maxnum.f32(float %den0, float 1.000000e-03)
  %r0   = fdiv float %num, %den
  %r1   = call float @llvm.maxnum.f32(float %r0, float 0.0)
  %ramp = call float @llvm.minnum.f32(float %r1, float 1.0)
  %omr  = fsub float 1.0, %ramp
  %f_lo = fdiv float %fr0, %yarn_factor
  %fa   = fmul float %fr0, %omr
  %fry  = call float @llvm.fma.f32(float %f_lo, float %ramp, float %fa)
  br label %rot

no_yarn:
  br label %rot

rot:
  %freq = phi float [ %fry, %yarn ], [ %fr0, %no_yarn ]
  %ms   = select i1 %use_y, float %mscale, float 1.0
  ; High-precision FP64 range reduction for exact RoPE even at 1M context!
  %pd   = uitofp i32 %pos to double
  %fd   = fpext float %freq to double
  %thd0 = fmul double %pd, %fd
  %thd1 = fmul double %thd0, 0x3FC45F306DC9C883 ; 1 / (2*pi)
  %flr  = call double @llvm.floor.f64(double %thd1)
  %frac = fsub double %thd1, %flr
  %th_r = fmul double %frac, 0x401921FB54442D18 ; 2*pi
  %th0  = fptrunc double %th_r to float
  %nth0 = fneg float %th0
  %inv  = icmp ne i32 %inverse, 0
  %th   = select i1 %inv, float %nth0, float %th0

  %cs0  = call float @llvm.cos.f32(float %th)
  %sn0  = call float @llvm.sin.f32(float %th)
  %cs   = fmul float %cs0, %ms
  %sn   = fmul float %sn0, %ms

  %h64  = zext i32 %h to i64
  %hd64 = zext i32 %head_dim to i64
  %nn64 = zext i32 %n_nope to i64
  %base = mul i64 %h64, %hd64
  %off0 = add i64 %base, %nn64
  %l2   = shl i32 %lane, 1
  %l2_64 = zext i32 %l2 to i64
  %idx0 = add i64 %off0, %l2_64
  %idx1 = add i64 %idx0, 1

  %p0 = getelementptr inbounds float, ptr addrspace(1) %vec, i64 %idx0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %vec, i64 %idx1
  %x0 = load float, ptr addrspace(1) %p0, align 4
  %x1 = load float, ptr addrspace(1) %p1, align 4

  %nsn = fneg float %sn
  %y0a = fmul float %x0, %cs
  %y0  = call float @llvm.fma.f32(float %x1, float %nsn, float %y0a)
  %y1a = fmul float %x0, %sn
  %y1  = call float @llvm.fma.f32(float %x1, float %cs, float %y1a)

  store float %y0, ptr addrspace(1) %p0, align 4
  store float %y1, ptr addrspace(1) %p1, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 5. ds41_gemv_f32_w32 — GPU F32 GEMV (4 rows/WG, WG=128)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_f32_w32(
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
  %K64   = zext i32 %K to i64
  %row64 = zext i32 %row to i64
  %woff  = mul i64 %row64, %K64
  %wr    = getelementptr inbounds float, ptr addrspace(1) %W, i64 %woff
  br label %loop

loop:
  %ki  = phi i32 [ %lane, %prep ], [ %ki_n, %loop ]
  %acc = phi float [ 0.0, %prep ], [ %acc_n, %loop ]
  %k64 = zext i32 %ki to i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %wr, i64 %k64
  %px  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k64
  %wv  = load float, ptr addrspace(1) %pw, align 4
  %xv  = load float, ptr addrspace(1) %px, align 4
  %acc_n = call float @llvm.fma.f32(float %wv, float %xv, float %acc)
  %ki_n = add i32 %ki, 32
  %m   = icmp ult i32 %ki_n, %K
  br i1 %m, label %loop, label %red

red:
  %sum = call float @p2_wave32_sum(float %acc_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %sc = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da = icmp ne i32 %add_flag, 0
  br i1 %da, label %sa, label %ss

sa:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sc
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

ss:
  store float %sc, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 6. ds41_gemv_mxfp4_w32 — Exact GGML MXFP4 (17 B / 32 elems, 4 rows/WG, WG=128)
;    block_mxfp4: e@0 (u8 E8M0), qs[16]@1..16 (lo4 -> elem 0..15, hi4 -> elem 16..31)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_mxfp4_w32(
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
  %row_b  = mul i64 %nb64, 17
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row

  ; Split-half layout: lane 0..15 reads lo4 of qs[lane], lane 16..31 reads hi4 of qs[lane-16]
  %qidx   = and i32 %lane, 15
  %qbo    = add i32 %qidx, 1
  %qbo64  = zext i32 %qbo to i64
  %is_hi  = lshr i32 %lane, 4
  %nsh    = shl i32 %is_hi, 2      ; 0 or 4
  br label %loop

loop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %acc = phi float [ 0.0, %prep ], [ %acc_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 17
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %eb  = load i8, ptr addrspace(1) %blk, align 1
  %d   = call float @p2_e8m0_to_f32(i8 %eb)
  %pq  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qbo64
  %qb  = load i8, ptr addrspace(1) %pq, align 1
  %q32 = zext i8 %qb to i32
  %qr  = lshr i32 %q32, %nsh
  %nib = and i32 %qr, 15
  %val = call float @p2_fp4_e2m1_to_f32(i32 %nib)
  %w   = fmul float %val, %d

  %k0  = shl i32 %bi, 5
  %ki  = add i32 %k0, %lane
  %k64 = zext i32 %ki to i64
  %px  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k64
  %xv  = load float, ptr addrspace(1) %px, align 4
  %acc_n = call float @llvm.fma.f32(float %w, float %xv, float %acc)

  %bi_n = add i32 %bi, 1
  %m    = icmp ult i32 %bi_n, %nb
  br i1 %m, label %loop, label %red

red:
  %sum = call float @p2_wave32_sum(float %acc_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %sc = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da = icmp ne i32 %add_flag, 0
  br i1 %da, label %sa, label %ss

sa:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sc
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

ss:
  store float %sc, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 7. ds41_gemm_q5k_b5_w32 — Batched B=1..5 Q5_K GEMM (1 weight load -> 5 tokens!)
;    x layout: [B, K] f32; y layout: [B, M] f32. Zero scratch spills!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %B,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64

  ; Clamped base pointers for b=0..4 (never OOB even if B < 5!)
  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %b3c = icmp ugt i32 %B, 3
  %b4c = icmp ugt i32 %B, 4
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %b1c, i64 %K64, i64 0
  %o2  = select i1 %b2c, i64 %K2,  i64 0
  %o3  = select i1 %b3c, i64 %K3,  i64 0
  %o4  = select i1 %b4c, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4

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
  %px0_0  = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %k0_64
  %px1_0  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %px2_0  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64
  %px3_0  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k0_64
  %px4_0  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k0_64

  ; ---- g = 0 (sub-blocks 0, 1: +0, +32) ----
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
  %w0  = fsub float %w0a, %mm0
  %w1a = fmul float %dd1, %v1f
  %w1  = fsub float %w1a, %mm1

  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 32
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 32
  %x0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %x0_1 = load float, ptr addrspace(1) %p0_1,  align 4
  %x1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %x1_1 = load float, ptr addrspace(1) %p1_1,  align 4
  %x2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %x2_1 = load float, ptr addrspace(1) %p2_1,  align 4
  %x3_0 = load float, ptr addrspace(1) %px3_0, align 4
  %x3_1 = load float, ptr addrspace(1) %p3_1,  align 4
  %x4_0 = load float, ptr addrspace(1) %px4_0, align 4
  %x4_1 = load float, ptr addrspace(1) %p4_1,  align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)
  %a3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %a3)
  %a3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %a3_0)
  %a4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %a4)
  %a4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %a4_0)

  ; ---- g = 1 (sub-blocks 2, 3: +64, +96) ----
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
  %w2  = fsub float %w2a, %mm2
  %w3a = fmul float %dd3, %v3f
  %w3  = fsub float %w3a, %mm3

  %p0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %p0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %p1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %p1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %p2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %p2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %p3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 64
  %p3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 96
  %p4_2 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 64
  %p4_3 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 96
  %x0_2 = load float, ptr addrspace(1) %p0_2, align 4
  %x0_3 = load float, ptr addrspace(1) %p0_3, align 4
  %x1_2 = load float, ptr addrspace(1) %p1_2, align 4
  %x1_3 = load float, ptr addrspace(1) %p1_3, align 4
  %x2_2 = load float, ptr addrspace(1) %p2_2, align 4
  %x2_3 = load float, ptr addrspace(1) %p2_3, align 4
  %x3_2 = load float, ptr addrspace(1) %p3_2, align 4
  %x3_3 = load float, ptr addrspace(1) %p3_3, align 4
  %x4_2 = load float, ptr addrspace(1) %p4_2, align 4
  %x4_3 = load float, ptr addrspace(1) %p4_3, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)
  %a3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %a3_1)
  %a3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %a3_2)
  %a4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %a4_1)
  %a4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %a4_2)

  ; ---- g = 2 (sub-blocks 4, 5: +128, +160) ----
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
  %w4  = fsub float %w4a, %mm4
  %w5a = fmul float %dd5, %v5f
  %w5  = fsub float %w5a, %mm5

  %p0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %p0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %p1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %p1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %p2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %p2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %p3_4 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 128
  %p3_5 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 160
  %p4_4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 128
  %p4_5 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 160
  %x0_4 = load float, ptr addrspace(1) %p0_4, align 4
  %x0_5 = load float, ptr addrspace(1) %p0_5, align 4
  %x1_4 = load float, ptr addrspace(1) %p1_4, align 4
  %x1_5 = load float, ptr addrspace(1) %p1_5, align 4
  %x2_4 = load float, ptr addrspace(1) %p2_4, align 4
  %x2_5 = load float, ptr addrspace(1) %p2_5, align 4
  %x3_4 = load float, ptr addrspace(1) %p3_4, align 4
  %x3_5 = load float, ptr addrspace(1) %p3_5, align 4
  %x4_4 = load float, ptr addrspace(1) %p4_4, align 4
  %x4_5 = load float, ptr addrspace(1) %p4_5, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %x0_4, float %a0_3)
  %a0_5 = call float @llvm.fma.f32(float %w5, float %x0_5, float %a0_4)
  %a1_4 = call float @llvm.fma.f32(float %w4, float %x1_4, float %a1_3)
  %a1_5 = call float @llvm.fma.f32(float %w5, float %x1_5, float %a1_4)
  %a2_4 = call float @llvm.fma.f32(float %w4, float %x2_4, float %a2_3)
  %a2_5 = call float @llvm.fma.f32(float %w5, float %x2_5, float %a2_4)
  %a3_4 = call float @llvm.fma.f32(float %w4, float %x3_4, float %a3_3)
  %a3_5 = call float @llvm.fma.f32(float %w5, float %x3_5, float %a3_4)
  %a4_4 = call float @llvm.fma.f32(float %w4, float %x4_4, float %a4_3)
  %a4_5 = call float @llvm.fma.f32(float %w5, float %x4_5, float %a4_4)

  ; ---- g = 3 (sub-blocks 6, 7: +192, +224) ----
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
  %w6  = fsub float %w6a, %mm6
  %w7a = fmul float %dd7, %v7f
  %w7  = fsub float %w7a, %mm7

  %p0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %p0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %p1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %p1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %p2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %p2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %p3_6 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 192
  %p3_7 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 224
  %p4_6 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 192
  %p4_7 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 224
  %x0_6 = load float, ptr addrspace(1) %p0_6, align 4
  %x0_7 = load float, ptr addrspace(1) %p0_7, align 4
  %x1_6 = load float, ptr addrspace(1) %p1_6, align 4
  %x1_7 = load float, ptr addrspace(1) %p1_7, align 4
  %x2_6 = load float, ptr addrspace(1) %p2_6, align 4
  %x2_7 = load float, ptr addrspace(1) %p2_7, align 4
  %x3_6 = load float, ptr addrspace(1) %p3_6, align 4
  %x3_7 = load float, ptr addrspace(1) %p3_7, align 4
  %x4_6 = load float, ptr addrspace(1) %p4_6, align 4
  %x4_7 = load float, ptr addrspace(1) %p4_7, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %x0_6, float %a0_5)
  %a0_7 = call float @llvm.fma.f32(float %w7, float %x0_7, float %a0_6)
  %a1_6 = call float @llvm.fma.f32(float %w6, float %x1_6, float %a1_5)
  %a1_7 = call float @llvm.fma.f32(float %w7, float %x1_7, float %a1_6)
  %a2_6 = call float @llvm.fma.f32(float %w6, float %x2_6, float %a2_5)
  %a2_7 = call float @llvm.fma.f32(float %w7, float %x2_7, float %a2_6)
  %a3_6 = call float @llvm.fma.f32(float %w6, float %x3_6, float %a3_5)
  %a3_7 = call float @llvm.fma.f32(float %w7, float %x3_7, float %a3_6)
  %a4_6 = call float @llvm.fma.f32(float %w6, float %x4_6, float %a4_5)
  %a4_7 = call float @llvm.fma.f32(float %w7, float %x4_7, float %a4_6)

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %s0 = call float @p2_wave32_sum(float %a0_7)
  %s1 = call float @p2_wave32_sum(float %a1_7)
  %s2 = call float @p2_wave32_sum(float %a2_7)
  %s3 = call float @p2_wave32_sum(float %a3_7)
  %s4 = call float @p2_wave32_sum(float %a4_7)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %da = icmp ne i32 %add_flag, 0
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit

st3:
  %M3  = add i64 %M2, %M64
  %v3s = fmul float %s3, %scale
  %r3o = add i64 %M3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit

st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %s4, %scale
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 8. ds41_gemm_q8_0_b5_w32 — Batched B=1..5 Q8_0 GEMM (1 weight load -> 5 tokens!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q8_0_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %B,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 34
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lp2    = add i32 %lane, 2
  %lp2_64 = zext i32 %lp2 to i64

  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %b3c = icmp ugt i32 %B, 3
  %b4c = icmp ugt i32 %B, 4
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %b1c, i64 %K64, i64 0
  %o2  = select i1 %b2c, i64 %K2,  i64 0
  %o3  = select i1 %b3c, i64 %K3,  i64 0
  %o4  = select i1 %b4c, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  %nb_even = and i32 %nb, -2
  %has2 = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0b, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1b, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2b, %loop2 ]
  %a3 = phi float [ 0.0, %prep ], [ %a3b, %loop2 ]
  %a4 = phi float [ 0.0, %prep ], [ %a4b, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 34
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 34

  %d0   = call float @p2_load_u16_f16(ptr addrspace(1) %blk0)
  %pq0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lp2_64
  %q0   = load i8, ptr addrspace(1) %pq0, align 1
  %d1   = call float @p2_load_u16_f16(ptr addrspace(1) %blk1)
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lp2_64
  %q1   = load i8, ptr addrspace(1) %pq1, align 1

  %k0   = shl i32 %bi, 5
  %ki0  = add i32 %k0, %lane
  %k0_64 = zext i32 %ki0 to i64
  %p0_0 = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %k0_64
  %p1_0 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %p2_0 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64
  %p3_0 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k0_64
  %p4_0 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k0_64
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %p0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %p1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %p2_0, i64 32
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %p3_0, i64 32
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %p4_0, i64 32
  %v0_0 = load float, ptr addrspace(1) %p0_0, align 4
  %v1_0 = load float, ptr addrspace(1) %p1_0, align 4
  %v2_0 = load float, ptr addrspace(1) %p2_0, align 4
  %v3_0 = load float, ptr addrspace(1) %p3_0, align 4
  %v4_0 = load float, ptr addrspace(1) %p4_0, align 4
  %v0_1 = load float, ptr addrspace(1) %p0_1, align 4
  %v1_1 = load float, ptr addrspace(1) %p1_1, align 4
  %v2_1 = load float, ptr addrspace(1) %p2_1, align 4
  %v3_1 = load float, ptr addrspace(1) %p3_1, align 4
  %v4_1 = load float, ptr addrspace(1) %p4_1, align 4

  %qf0  = sitofp i8 %q0 to float
  %w0v  = fmul float %d0, %qf0
  %qf1  = sitofp i8 %q1 to float
  %w1v  = fmul float %d1, %qf1

  %a0a = call float @llvm.fma.f32(float %w0v, float %v0_0, float %a0)
  %a1a = call float @llvm.fma.f32(float %w0v, float %v1_0, float %a1)
  %a2a = call float @llvm.fma.f32(float %w0v, float %v2_0, float %a2)
  %a3a = call float @llvm.fma.f32(float %w0v, float %v3_0, float %a3)
  %a4a = call float @llvm.fma.f32(float %w0v, float %v4_0, float %a4)
  %a0b = call float @llvm.fma.f32(float %w1v, float %v0_1, float %a0a)
  %a1b = call float @llvm.fma.f32(float %w1v, float %v1_1, float %a1a)
  %a2b = call float @llvm.fma.f32(float %w1v, float %v2_1, float %a2a)
  %a3b = call float @llvm.fma.f32(float %w1v, float %v3_1, float %a3a)
  %a4b = call float @llvm.fma.f32(float %w1v, float %v4_1, float %a4a)

  %bi_n = add i32 %bi, 2
  %bm   = icmp ult i32 %bi_n, %nb_even
  br i1 %bm, label %loop2, label %chk_tail

chk_tail:
  %t0 = phi float [ 0.0, %prep ], [ %a0b, %loop2 ]
  %t1 = phi float [ 0.0, %prep ], [ %a1b, %loop2 ]
  %t2 = phi float [ 0.0, %prep ], [ %a2b, %loop2 ]
  %t3 = phi float [ 0.0, %prep ], [ %a3b, %loop2 ]
  %t4 = phi float [ 0.0, %prep ], [ %a4b, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %red

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 34
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %dt   = call float @p2_load_u16_f16(ptr addrspace(1) %blkt)
  %pqt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lp2_64
  %qt   = load i8, ptr addrspace(1) %pqt, align 1
  %qft  = sitofp i8 %qt to float
  %wt   = fmul float %dt, %qft
  %kt0  = shl i32 %nb_even, 5
  %kti  = add i32 %kt0, %lane
  %kt64 = zext i32 %kti to i64
  %pt0  = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %kt64
  %pt1  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %kt64
  %pt2  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %kt64
  %pt3  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %kt64
  %pt4  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %kt64
  %vt0  = load float, ptr addrspace(1) %pt0, align 4
  %vt1  = load float, ptr addrspace(1) %pt1, align 4
  %vt2  = load float, ptr addrspace(1) %pt2, align 4
  %vt3  = load float, ptr addrspace(1) %pt3, align 4
  %vt4  = load float, ptr addrspace(1) %pt4, align 4
  %f0t  = call float @llvm.fma.f32(float %wt, float %vt0, float %t0)
  %f1t  = call float @llvm.fma.f32(float %wt, float %vt1, float %t1)
  %f2t  = call float @llvm.fma.f32(float %wt, float %vt2, float %t2)
  %f3t  = call float @llvm.fma.f32(float %wt, float %vt3, float %t3)
  %f4t  = call float @llvm.fma.f32(float %wt, float %vt4, float %t4)
  br label %red

red:
  %r0 = phi float [ %t0, %chk_tail ], [ %f0t, %tail ]
  %r1 = phi float [ %t1, %chk_tail ], [ %f1t, %tail ]
  %r2 = phi float [ %t2, %chk_tail ], [ %f2t, %tail ]
  %r3 = phi float [ %t3, %chk_tail ], [ %f3t, %tail ]
  %r4 = phi float [ %t4, %chk_tail ], [ %f4t, %tail ]
  %s0 = call float @p2_wave32_sum(float %r0)
  %s1 = call float @p2_wave32_sum(float %r1)
  %s2 = call float @p2_wave32_sum(float %r2)
  %s3 = call float @p2_wave32_sum(float %r3)
  %s4 = call float @p2_wave32_sum(float %r4)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %da = icmp ne i32 %add_flag, 0
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit

st3:
  %M3  = add i64 %M2, %M64
  %v3s = fmul float %s3, %scale
  %r3o = add i64 %M3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit

st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %s4, %scale
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 9. ds41_gemm_bf16_b5_w32 — Batched B=1..5 BF16 GEMM (DSpark Markov + Router!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_bf16_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %B,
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
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %w_row  = mul i64 %row64, %K64
  %w_base = getelementptr inbounds i16, ptr addrspace(1) %W, i64 %w_row

  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %b3c = icmp ugt i32 %B, 3
  %b4c = icmp ugt i32 %B, 4
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %b1c, i64 %K64, i64 0
  %o2  = select i1 %b2c, i64 %K2,  i64 0
  %o3  = select i1 %b3c, i64 %K3,  i64 0
  %o4  = select i1 %b4c, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  %K128 = and i32 %K, -128
  %has_v = icmp ugt i32 %K128, 0
  %lane4 = shl i32 %lane, 2
  br i1 %has_v, label %vloop, label %chk_tail

vloop:
  %ki = phi i32   [ %lane4, %prep ], [ %ki_n, %vloop ]
  %a0 = phi float [ 0.0, %prep ],    [ %a0_3, %vloop ]
  %a1 = phi float [ 0.0, %prep ],    [ %a1_3, %vloop ]
  %a2 = phi float [ 0.0, %prep ],    [ %a2_3, %vloop ]
  %a3 = phi float [ 0.0, %prep ],    [ %a3_3, %vloop ]
  %a4 = phi float [ 0.0, %prep ],    [ %a4_3, %vloop ]
  %k64 = zext i32 %ki to i64
  %pw  = getelementptr inbounds i16, ptr addrspace(1) %w_base, i64 %k64
  %wv  = load <4 x i16>, ptr addrspace(1) %pw, align 8
  %w32 = zext <4 x i16> %wv to <4 x i32>
  %wsh = shl <4 x i32> %w32, <i32 16, i32 16, i32 16, i32 16>
  %wf  = bitcast <4 x i32> %wsh to <4 x float>
  %w0 = extractelement <4 x float> %wf, i32 0
  %w1 = extractelement <4 x float> %wf, i32 1
  %w2 = extractelement <4 x float> %wf, i32 2
  %w3 = extractelement <4 x float> %wf, i32 3

  %p0  = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %k64
  %p1  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k64
  %p2  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k64
  %p3  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k64
  %p4  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k64
  %x0v = load <4 x float>, ptr addrspace(1) %p0, align 16
  %x1v = load <4 x float>, ptr addrspace(1) %p1, align 16
  %x2v = load <4 x float>, ptr addrspace(1) %p2, align 16
  %x3v = load <4 x float>, ptr addrspace(1) %p3, align 16
  %x4v = load <4 x float>, ptr addrspace(1) %p4, align 16

  %x0_0 = extractelement <4 x float> %x0v, i32 0
  %x0_1 = extractelement <4 x float> %x0v, i32 1
  %x0_2 = extractelement <4 x float> %x0v, i32 2
  %x0_3 = extractelement <4 x float> %x0v, i32 3
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)

  %x1_0 = extractelement <4 x float> %x1v, i32 0
  %x1_1 = extractelement <4 x float> %x1v, i32 1
  %x1_2 = extractelement <4 x float> %x1v, i32 2
  %x1_3 = extractelement <4 x float> %x1v, i32 3
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)

  %x2_0 = extractelement <4 x float> %x2v, i32 0
  %x2_1 = extractelement <4 x float> %x2v, i32 1
  %x2_2 = extractelement <4 x float> %x2v, i32 2
  %x2_3 = extractelement <4 x float> %x2v, i32 3
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)

  %x3_0 = extractelement <4 x float> %x3v, i32 0
  %x3_1 = extractelement <4 x float> %x3v, i32 1
  %x3_2 = extractelement <4 x float> %x3v, i32 2
  %x3_3 = extractelement <4 x float> %x3v, i32 3
  %a3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %a3)
  %a3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %a3_0)
  %a3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %a3_1)
  %a3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %a3_2)

  %x4_0 = extractelement <4 x float> %x4v, i32 0
  %x4_1 = extractelement <4 x float> %x4v, i32 1
  %x4_2 = extractelement <4 x float> %x4v, i32 2
  %x4_3 = extractelement <4 x float> %x4v, i32 3
  %a4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %a4)
  %a4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %a4_0)
  %a4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %a4_1)
  %a4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %a4_2)

  %ki_n = add i32 %ki, 128
  %bm   = icmp ult i32 %ki_n, %K128
  br i1 %bm, label %vloop, label %chk_tail

chk_tail:
  %t0 = phi float [ 0.0, %prep ], [ %a0_3, %vloop ]
  %t1 = phi float [ 0.0, %prep ], [ %a1_3, %vloop ]
  %t2 = phi float [ 0.0, %prep ], [ %a2_3, %vloop ]
  %t3 = phi float [ 0.0, %prep ], [ %a3_3, %vloop ]
  %t4 = phi float [ 0.0, %prep ], [ %a4_3, %vloop ]
  %kt0 = add i32 %K128, %lane
  %has_t = icmp ult i32 %kt0, %K
  br i1 %has_t, label %tloop, label %red

tloop:
  %kt  = phi i32   [ %kt0, %chk_tail ], [ %kt_n, %tloop ]
  %at0 = phi float [ %t0, %chk_tail ],  [ %at0n, %tloop ]
  %at1 = phi float [ %t1, %chk_tail ],  [ %at1n, %tloop ]
  %at2 = phi float [ %t2, %chk_tail ],  [ %at2n, %tloop ]
  %at3 = phi float [ %t3, %chk_tail ],  [ %at3n, %tloop ]
  %at4 = phi float [ %t4, %chk_tail ],  [ %at4n, %tloop ]
  %kt64 = zext i32 %kt to i64
  %pwt  = getelementptr inbounds i16, ptr addrspace(1) %w_base, i64 %kt64
  %b16t = load i16, ptr addrspace(1) %pwt, align 2
  %b32t = zext i16 %b16t to i32
  %f32t = shl i32 %b32t, 16
  %wt   = bitcast i32 %f32t to float
  %pt0  = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %kt64
  %pt1  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %kt64
  %pt2  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %kt64
  %pt3  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %kt64
  %pt4  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %kt64
  %vt0  = load float, ptr addrspace(1) %pt0, align 4
  %vt1  = load float, ptr addrspace(1) %pt1, align 4
  %vt2  = load float, ptr addrspace(1) %pt2, align 4
  %vt3  = load float, ptr addrspace(1) %pt3, align 4
  %vt4  = load float, ptr addrspace(1) %pt4, align 4
  %at0n = call float @llvm.fma.f32(float %wt, float %vt0, float %at0)
  %at1n = call float @llvm.fma.f32(float %wt, float %vt1, float %at1)
  %at2n = call float @llvm.fma.f32(float %wt, float %vt2, float %at2)
  %at3n = call float @llvm.fma.f32(float %wt, float %vt3, float %at3)
  %at4n = call float @llvm.fma.f32(float %wt, float %vt4, float %at4)
  %kt_n = add i32 %kt, 32
  %mt   = icmp ult i32 %kt_n, %K
  br i1 %mt, label %tloop, label %red

red:
  %r0 = phi float [ %t0, %chk_tail ], [ %at0n, %tloop ]
  %r1 = phi float [ %t1, %chk_tail ], [ %at1n, %tloop ]
  %r2 = phi float [ %t2, %chk_tail ], [ %at2n, %tloop ]
  %r3 = phi float [ %t3, %chk_tail ], [ %at3n, %tloop ]
  %r4 = phi float [ %t4, %chk_tail ], [ %at4n, %tloop ]
  %s0 = call float @p2_wave32_sum(float %r0)
  %s1 = call float @p2_wave32_sum(float %r1)
  %s2 = call float @p2_wave32_sum(float %r2)
  %s3 = call float @p2_wave32_sum(float %r3)
  %s4 = call float @p2_wave32_sum(float %r4)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %da = icmp ne i32 %add_flag, 0
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit

st3:
  %M3  = add i64 %M2, %M64
  %v3s = fmul float %s3, %scale
  %r3o = add i64 %M3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit

st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %s4, %scale
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; Dual-chain FMA dot helper for masked B=1..5 expert GEMMs (2x FMA ILP!)
define internal float @p2_dot8_f32(float %w0, float %w1, float %w2, float %w3, float %w4, float %w5, float %w6, float %w7, ptr addrspace(1) %px) alwaysinline {
  %x0 = load <4 x float>, ptr addrspace(1) %px, align 4
  %px4 = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %x1 = load <4 x float>, ptr addrspace(1) %px4, align 4
  %e0 = extractelement <4 x float> %x0, i32 0
  %pa0 = fmul float %w0, %e0
  %e1 = extractelement <4 x float> %x0, i32 1
  %pb0 = fmul float %w1, %e1
  %e2 = extractelement <4 x float> %x0, i32 2
  %pa1 = call float @llvm.fma.f32(float %w2, float %e2, float %pa0)
  %e3 = extractelement <4 x float> %x0, i32 3
  %pb1 = call float @llvm.fma.f32(float %w3, float %e3, float %pb0)
  %e4 = extractelement <4 x float> %x1, i32 0
  %pa2 = call float @llvm.fma.f32(float %w4, float %e4, float %pa1)
  %e5 = extractelement <4 x float> %x1, i32 1
  %pb2 = call float @llvm.fma.f32(float %w5, float %e5, float %pb1)
  %e6 = extractelement <4 x float> %x1, i32 2
  %pa3 = call float @llvm.fma.f32(float %w6, float %e6, float %pa2)
  %e7 = extractelement <4 x float> %x1, i32 3
  %pb3 = call float @llvm.fma.f32(float %w7, float %e7, float %pb2)
  %p7  = fadd float %pa3, %pb3
  ret float %p7
}

; ============================================================================
; 10. ds41_gemm_iq1m_b5_w32 — Masked B=1..5 IQ1_M Expert GEMM (56 B / 256)
;     1 weight read serves all active tokens in 5-bit %mask with per-token %w0..%w4!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M,
    i32 %K,
    i32 %mask,
    float %w0,
    float %w1,
    float %w2,
    float %w3,
    float %w4,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 56
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %iq1_lut = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 6144

  %ib     = lshr i32 %lane, 2
  %l      = and i32 %lane, 3
  %l_hi   = lshr i32 %l, 1
  %l_odd  = and i32 %l, 1
  %ib2    = shl i32 %ib, 1
  %qh_idx = add i32 %ib2, %l_hi
  %qh_off64 = zext i32 %qh_idx to i64
  %lane64 = zext i32 %lane to i64
  %x_lane_off = shl i32 %lane, 3

  %sc_idx = lshr i32 %ib, 1
  %ib_odd = and i32 %ib, 1
  %sh_a   = mul i32 %ib_odd, 6
  %sh_b   = mul i32 %l_hi, 3
  %sc_sh  = add i32 %sh_a, %sh_b
  %is_odd = icmp ne i32 %l_odd, 0
  %qh_shift = select i1 %is_odd, i32 4, i32 8
  %d_mask   = select i1 %is_odd, i32 128, i32 8

  %m0a = and i32 %mask, 1
  %m1a = and i32 %mask, 2
  %m2a = and i32 %mask, 4
  %m3a = and i32 %mask, 8
  %m4a = and i32 %mask, 16
  %c0m = icmp ne i32 %m0a, 0
  %c1m = icmp ne i32 %m1a, 0
  %c2m = icmp ne i32 %m2a, 0
  %c3m = icmp ne i32 %m3a, 0
  %c4m = icmp ne i32 %m4a, 0
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %c1m, i64 %K64, i64 0
  %o2  = select i1 %c2m, i64 %K2,  i64 0
  %o3  = select i1 %c3m, i64 %K3,  i64 0
  %o4  = select i1 %c4m, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  br label %loop

loop:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %tk4_d ]
  %a0 = phi float [ 0.0, %prep ], [ %a0n, %tk4_d ]
  %a1 = phi float [ 0.0, %prep ], [ %a1n, %tk4_d ]
  %a2 = phi float [ 0.0, %prep ], [ %a2n, %tk4_d ]
  %a3 = phi float [ 0.0, %prep ], [ %a3n, %tk4_d ]
  %a4 = phi float [ 0.0, %prep ], [ %a4n, %tk4_d ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %sc_lo = load i32, ptr addrspace(1) %psc0, align 2
  %psc4 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 52
  %sc_hi = load i32, ptr addrspace(1) %psc4, align 2
  %s0 = trunc i32 %sc_lo to i16
  %s1r = lshr i32 %sc_lo, 16
  %s1 = trunc i32 %s1r to i16
  %s2 = trunc i32 %sc_hi to i16
  %s3r = lshr i32 %sc_hi, 16
  %s3 = trunc i32 %s3r to i16
  %u0 = lshr i16 %s0, 12
  %u1a = lshr i16 %s1, 8
  %u1 = and i16 %u1a, 240
  %u2a = lshr i16 %s2, 4
  %u2 = and i16 %u2a, 3840
  %u3 = and i16 %s3, 61440
  %t01 = or i16 %u0, %u1
  %t23 = or i16 %u2, %u3
  %df16i = or i16 %t01, %t23
  %df16  = bitcast i16 %df16i to half
  %d     = fpext half %df16 to float

  %use_hi = icmp uge i32 %sc_idx, 2
  %sc_w32 = select i1 %use_hi, i32 %sc_hi, i32 %sc_lo
  %sc_sub = and i32 %sc_idx, 1
  %sc_wsh = shl i32 %sc_sub, 4
  %sc_val32 = lshr i32 %sc_w32, %sc_wsh
  %sc_r = lshr i32 %sc_val32, %sc_sh
  %sc_3 = and i32 %sc_r, 7
  %sc_2x = shl i32 %sc_3, 1
  %sc_odd = or i32 %sc_2x, 1
  %sc_f = uitofp i32 %sc_odd to float
  %dl   = fmul float %d, %sc_f

  %pqs = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %lane64
  %qs_b = load i8, ptr addrspace(1) %pqs, align 1
  %pqh_base = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %pqh = getelementptr inbounds i8, ptr addrspace(1) %pqh_base, i64 %qh_off64
  %qh_b = load i8, ptr addrspace(1) %pqh, align 1

  %qs32 = zext i8 %qs_b to i32
  %qh32 = zext i8 %qh_b to i32
  %qh_hi = shl i32 %qh32, %qh_shift
  %qh_hi_m = and i32 %qh_hi, 1792
  %gidx = or i32 %qs32, %qh_hi_m
  %gidx64 = zext i32 %gidx to i64
  %pg = getelementptr inbounds i64, ptr addrspace(1) %iq1_lut, i64 %gidx64
  %g64 = load i64, ptr addrspace(1) %pg, align 8

  %dbit = and i32 %qh32, %d_mask
  %dneg = icmp ne i32 %dbit, 0
  %delta = select i1 %dneg, float -1.250000e-01, float 1.250000e-01

  ; Unpack 8 weights ONCE and reuse across all 5 tokens!
  %lo = trunc i64 %g64 to i32
  %hi64 = lshr i64 %g64, 32
  %hi = trunc i64 %hi64 to i32
  %c0b = trunc i32 %lo to i8
  %f0 = sitofp i8 %c0b to float
  %v0 = fadd float %f0, %delta
  %r1 = lshr i32 %lo, 8
  %c1b = trunc i32 %r1 to i8
  %f1 = sitofp i8 %c1b to float
  %v1 = fadd float %f1, %delta
  %r2 = lshr i32 %lo, 16
  %c2b = trunc i32 %r2 to i8
  %f2 = sitofp i8 %c2b to float
  %v2 = fadd float %f2, %delta
  %r3 = lshr i32 %lo, 24
  %c3b = trunc i32 %r3 to i8
  %f3 = sitofp i8 %c3b to float
  %v3 = fadd float %f3, %delta
  %c4b = trunc i32 %hi to i8
  %f4 = sitofp i8 %c4b to float
  %v4 = fadd float %f4, %delta
  %r5 = lshr i32 %hi, 8
  %c5b = trunc i32 %r5 to i8
  %f5 = sitofp i8 %c5b to float
  %v5 = fadd float %f5, %delta
  %r6 = lshr i32 %hi, 16
  %c6b = trunc i32 %r6 to i8
  %f6 = sitofp i8 %c6b to float
  %v6 = fadd float %f6, %delta
  %r7 = lshr i32 %hi, 24
  %c7b = trunc i32 %r7 to i8
  %f7 = sitofp i8 %c7b to float
  %v7 = fadd float %f7, %delta

  %k_base = shl i32 %bi, 8
  %k_idx  = add i32 %k_base, %x_lane_off
  %k64    = zext i32 %k_idx to i64
  br i1 %c0m, label %tk0, label %tk0_d
tk0:
  %px0 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k64
  %d0  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px0)
  %a0c = call float @llvm.fma.f32(float %dl, float %d0, float %a0)
  br label %tk0_d
tk0_d:
  %a0n = phi float [ %a0, %loop ], [ %a0c, %tk0 ]
  br i1 %c1m, label %tk1, label %tk1_d
tk1:
  %px1 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k64
  %d1  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px1)
  %a1c = call float @llvm.fma.f32(float %dl, float %d1, float %a1)
  br label %tk1_d
tk1_d:
  %a1n = phi float [ %a1, %tk0_d ], [ %a1c, %tk1 ]
  br i1 %c2m, label %tk2, label %tk2_d
tk2:
  %px2 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k64
  %d2  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px2)
  %a2c = call float @llvm.fma.f32(float %dl, float %d2, float %a2)
  br label %tk2_d
tk2_d:
  %a2n = phi float [ %a2, %tk1_d ], [ %a2c, %tk2 ]
  br i1 %c3m, label %tk3, label %tk3_d
tk3:
  %px3 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k64
  %d3  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px3)
  %a3c = call float @llvm.fma.f32(float %dl, float %d3, float %a3)
  br label %tk3_d
tk3_d:
  %a3n = phi float [ %a3, %tk2_d ], [ %a3c, %tk3 ]
  br i1 %c4m, label %tk4, label %tk4_d
tk4:
  %px4 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k64
  %d4  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px4)
  %a4c = call float @llvm.fma.f32(float %dl, float %d4, float %a4)
  br label %tk4_d
tk4_d:
  %a4n = phi float [ %a4, %tk3_d ], [ %a4c, %tk4 ]

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %sum0 = call float @p2_wave32_sum(float %a0n)
  %sum1 = call float @p2_wave32_sum(float %a1n)
  %sum2 = call float @p2_wave32_sum(float %a2n)
  %sum3 = call float @p2_wave32_sum(float %a3n)
  %sum4 = call float @p2_wave32_sum(float %a4n)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %chk0, label %exit

chk0:
  %da = icmp ne i32 %add_flag, 0
  br i1 %c0m, label %st0, label %chk1
st0:
  %v0s = fmul float %sum0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br label %chk1

chk1:
  br i1 %c1m, label %st1, label %chk2
st1:
  %v1s = fmul float %sum1, %w1
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br label %chk2

chk2:
  br i1 %c2m, label %st2, label %chk3
st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %sum2, %w2
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br label %chk3

chk3:
  br i1 %c3m, label %st3, label %chk4
st3:
  %M3a = mul i64 %M64, 3
  %v3s = fmul float %sum3, %w3
  %r3o = add i64 %M3a, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br label %chk4

chk4:
  br i1 %c4m, label %st4, label %exit
st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %sum4, %w4
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 11. ds41_gemm_iq2xxs_b5_w32 — Masked B=1..5 IQ2_XXS Expert GEMM (66 B / 256)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M,
    i32 %K,
    i32 %mask,
    float %w0,
    float %w1,
    float %w2,
    float %w3,
    float %w4,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 66
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %ks_lut = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22528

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

  %m0a = and i32 %mask, 1
  %m1a = and i32 %mask, 2
  %m2a = and i32 %mask, 4
  %m3a = and i32 %mask, 8
  %m4a = and i32 %mask, 16
  %c0m = icmp ne i32 %m0a, 0
  %c1m = icmp ne i32 %m1a, 0
  %c2m = icmp ne i32 %m2a, 0
  %c3m = icmp ne i32 %m3a, 0
  %c4m = icmp ne i32 %m4a, 0
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %c1m, i64 %K64, i64 0
  %o2  = select i1 %c2m, i64 %K2,  i64 0
  %o3  = select i1 %c3m, i64 %K3,  i64 0
  %o4  = select i1 %c4m, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  br label %loop

loop:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %tk4_d ]
  %a0 = phi float [ 0.0, %prep ], [ %a0n, %tk4_d ]
  %a1 = phi float [ 0.0, %prep ], [ %a1n, %tk4_d ]
  %a2 = phi float [ 0.0, %prep ], [ %a2n, %tk4_d ]
  %a3 = phi float [ 0.0, %prep ], [ %a3n, %tk4_d ]
  %a4 = phi float [ 0.0, %prep ], [ %a4n, %tk4_d ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_f16(ptr addrspace(1) %blk)
  %p_a0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %ib8_64
  %p_a1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %ib8_s4_64
  %aux0 = load i32, ptr addrspace(1) %p_a0, align 2
  %aux1 = load i32, ptr addrspace(1) %p_a1, align 2

  %sc_i = lshr i32 %aux1, 28
  %sc_f = uitofp i32 %sc_i to float
  %sc_h = fadd float %sc_f, 5.000000e-01
  %db0  = fmul float %d, %sc_h
  %db   = fmul float %db0, 2.500000e-01

  %g_r  = lshr i32 %aux0, %g_sh
  %gidx = and i32 %g_r, 255
  %gidx64 = zext i32 %gidx to i64
  %pg   = getelementptr inbounds i64, ptr addrspace(1) %luts, i64 %gidx64
  %g64  = load i64, ptr addrspace(1) %pg, align 8

  %s_r  = lshr i32 %aux1, %s_sh
  %sidx = and i32 %s_r, 127
  %sidx64 = zext i32 %sidx to i64
  %ps   = getelementptr inbounds i8, ptr addrspace(1) %ks_lut, i64 %sidx64
  %signs = load i8, ptr addrspace(1) %ps, align 1
  %s32  = zext i8 %signs to i32

  %lo = trunc i64 %g64 to i32
  %hi64 = lshr i64 %g64, 32
  %hi = trunc i64 %hi64 to i32
  %u0 = and i32 %lo, 255
  %f0 = uitofp i32 %u0 to float
  %b0 = and i32 %s32, 1
  %n0 = icmp ne i32 %b0, 0
  %nf0 = fneg float %f0
  %v0 = select i1 %n0, float %nf0, float %f0
  %r1 = lshr i32 %lo, 8
  %u1 = and i32 %r1, 255
  %f1 = uitofp i32 %u1 to float
  %b1 = and i32 %s32, 2
  %n1 = icmp ne i32 %b1, 0
  %nf1 = fneg float %f1
  %v1 = select i1 %n1, float %nf1, float %f1
  %r2 = lshr i32 %lo, 16
  %u2 = and i32 %r2, 255
  %f2 = uitofp i32 %u2 to float
  %b2 = and i32 %s32, 4
  %n2 = icmp ne i32 %b2, 0
  %nf2 = fneg float %f2
  %v2 = select i1 %n2, float %nf2, float %f2
  %r3 = lshr i32 %lo, 24
  %u3 = and i32 %r3, 255
  %f3 = uitofp i32 %u3 to float
  %b3 = and i32 %s32, 8
  %n3 = icmp ne i32 %b3, 0
  %nf3 = fneg float %f3
  %v3 = select i1 %n3, float %nf3, float %f3
  %u4 = and i32 %hi, 255
  %f4 = uitofp i32 %u4 to float
  %b4 = and i32 %s32, 16
  %n4 = icmp ne i32 %b4, 0
  %nf4 = fneg float %f4
  %v4 = select i1 %n4, float %nf4, float %f4
  %r5 = lshr i32 %hi, 8
  %u5 = and i32 %r5, 255
  %f5 = uitofp i32 %u5 to float
  %b5 = and i32 %s32, 32
  %n5 = icmp ne i32 %b5, 0
  %nf5 = fneg float %f5
  %v5 = select i1 %n5, float %nf5, float %f5
  %r6 = lshr i32 %hi, 16
  %u6 = and i32 %r6, 255
  %f6 = uitofp i32 %u6 to float
  %b6 = and i32 %s32, 64
  %n6 = icmp ne i32 %b6, 0
  %nf6 = fneg float %f6
  %v6 = select i1 %n6, float %nf6, float %f6
  %r7 = lshr i32 %hi, 24
  %u7 = and i32 %r7, 255
  %f7 = uitofp i32 %u7 to float
  %b7 = and i32 %s32, 128
  %n7 = icmp ne i32 %b7, 0
  %nf7 = fneg float %f7
  %v7 = select i1 %n7, float %nf7, float %f7

  %k_base = shl i32 %bi, 8
  %k_idx  = add i32 %k_base, %x_lane_off
  %k64    = zext i32 %k_idx to i64
  br i1 %c0m, label %tk0, label %tk0_d
tk0:
  %px0 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k64
  %d0  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px0)
  %a0c = call float @llvm.fma.f32(float %db, float %d0, float %a0)
  br label %tk0_d
tk0_d:
  %a0n = phi float [ %a0, %loop ], [ %a0c, %tk0 ]
  br i1 %c1m, label %tk1, label %tk1_d
tk1:
  %px1 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k64
  %d1  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px1)
  %a1c = call float @llvm.fma.f32(float %db, float %d1, float %a1)
  br label %tk1_d
tk1_d:
  %a1n = phi float [ %a1, %tk0_d ], [ %a1c, %tk1 ]
  br i1 %c2m, label %tk2, label %tk2_d
tk2:
  %px2 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k64
  %d2  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px2)
  %a2c = call float @llvm.fma.f32(float %db, float %d2, float %a2)
  br label %tk2_d
tk2_d:
  %a2n = phi float [ %a2, %tk1_d ], [ %a2c, %tk2 ]
  br i1 %c3m, label %tk3, label %tk3_d
tk3:
  %px3 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k64
  %d3  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px3)
  %a3c = call float @llvm.fma.f32(float %db, float %d3, float %a3)
  br label %tk3_d
tk3_d:
  %a3n = phi float [ %a3, %tk2_d ], [ %a3c, %tk3 ]
  br i1 %c4m, label %tk4, label %tk4_d
tk4:
  %px4 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k64
  %d4  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px4)
  %a4c = call float @llvm.fma.f32(float %db, float %d4, float %a4)
  br label %tk4_d
tk4_d:
  %a4n = phi float [ %a4, %tk3_d ], [ %a4c, %tk4 ]

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %sum0 = call float @p2_wave32_sum(float %a0n)
  %sum1 = call float @p2_wave32_sum(float %a1n)
  %sum2 = call float @p2_wave32_sum(float %a2n)
  %sum3 = call float @p2_wave32_sum(float %a3n)
  %sum4 = call float @p2_wave32_sum(float %a4n)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %chk0, label %exit

chk0:
  %da = icmp ne i32 %add_flag, 0
  br i1 %c0m, label %st0, label %chk1
st0:
  %v0s = fmul float %sum0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br label %chk1

chk1:
  br i1 %c1m, label %st1, label %chk2
st1:
  %v1s = fmul float %sum1, %w1
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br label %chk2

chk2:
  br i1 %c2m, label %st2, label %chk3
st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %sum2, %w2
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br label %chk3

chk3:
  br i1 %c3m, label %st3, label %chk4
st3:
  %M3a = mul i64 %M64, 3
  %v3s = fmul float %sum3, %w3
  %r3o = add i64 %M3a, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br label %chk4

chk4:
  br i1 %c4m, label %st4, label %exit
st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %sum4, %w4
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 12. ds41_gemm_iq2xs_b5_w32 — Masked B=1..5 IQ2_XS Expert GEMM (74 B / 256)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M,
    i32 %K,
    i32 %mask,
    float %w0,
    float %w1,
    float %w2,
    float %w3,
    float %w4,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 74
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %iq2xs_lut = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 2048
  %ks_lut    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22528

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

  %m0a = and i32 %mask, 1
  %m1a = and i32 %mask, 2
  %m2a = and i32 %mask, 4
  %m3a = and i32 %mask, 8
  %m4a = and i32 %mask, 16
  %c0m = icmp ne i32 %m0a, 0
  %c1m = icmp ne i32 %m1a, 0
  %c2m = icmp ne i32 %m2a, 0
  %c3m = icmp ne i32 %m3a, 0
  %c4m = icmp ne i32 %m4a, 0
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %c1m, i64 %K64, i64 0
  %o2  = select i1 %c2m, i64 %K2,  i64 0
  %o3  = select i1 %c3m, i64 %K3,  i64 0
  %o4  = select i1 %c4m, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  br label %loop

loop:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %tk4_d ]
  %a0 = phi float [ 0.0, %prep ], [ %a0n, %tk4_d ]
  %a1 = phi float [ 0.0, %prep ], [ %a1n, %tk4_d ]
  %a2 = phi float [ 0.0, %prep ], [ %a2n, %tk4_d ]
  %a3 = phi float [ 0.0, %prep ], [ %a3n, %tk4_d ]
  %a4 = phi float [ 0.0, %prep ], [ %a4n, %tk4_d ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_u16_f16(ptr addrspace(1) %blk)
  %psc  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc_bo64
  %sc_b = load i8, ptr addrspace(1) %psc, align 1
  %sc32 = zext i8 %sc_b to i32
  %sc_r = lshr i32 %sc32, %sc_sh
  %sc_4 = and i32 %sc_r, 15
  %sc_f = uitofp i32 %sc_4 to float
  %sc_h = fadd float %sc_f, 5.000000e-01
  %db0  = fmul float %d, %sc_h
  %db   = fmul float %db0, 2.500000e-01

  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %q16  = load i16, ptr addrspace(1) %pqs, align 2
  %q32  = zext i16 %q16 to i32
  %gidx = and i32 %q32, 511
  %sidx = lshr i32 %q32, 9
  %gidx64 = zext i32 %gidx to i64
  %pg   = getelementptr inbounds i64, ptr addrspace(1) %iq2xs_lut, i64 %gidx64
  %g64  = load i64, ptr addrspace(1) %pg, align 8

  %sidx64 = zext i32 %sidx to i64
  %ps   = getelementptr inbounds i8, ptr addrspace(1) %ks_lut, i64 %sidx64
  %signs = load i8, ptr addrspace(1) %ps, align 1
  %s32  = zext i8 %signs to i32

  %lo = trunc i64 %g64 to i32
  %hi64 = lshr i64 %g64, 32
  %hi = trunc i64 %hi64 to i32
  %u0 = and i32 %lo, 255
  %f0 = uitofp i32 %u0 to float
  %b0 = and i32 %s32, 1
  %n0 = icmp ne i32 %b0, 0
  %nf0 = fneg float %f0
  %v0 = select i1 %n0, float %nf0, float %f0
  %r1 = lshr i32 %lo, 8
  %u1 = and i32 %r1, 255
  %f1 = uitofp i32 %u1 to float
  %b1 = and i32 %s32, 2
  %n1 = icmp ne i32 %b1, 0
  %nf1 = fneg float %f1
  %v1 = select i1 %n1, float %nf1, float %f1
  %r2 = lshr i32 %lo, 16
  %u2 = and i32 %r2, 255
  %f2 = uitofp i32 %u2 to float
  %b2 = and i32 %s32, 4
  %n2 = icmp ne i32 %b2, 0
  %nf2 = fneg float %f2
  %v2 = select i1 %n2, float %nf2, float %f2
  %r3 = lshr i32 %lo, 24
  %u3 = and i32 %r3, 255
  %f3 = uitofp i32 %u3 to float
  %b3 = and i32 %s32, 8
  %n3 = icmp ne i32 %b3, 0
  %nf3 = fneg float %f3
  %v3 = select i1 %n3, float %nf3, float %f3
  %u4 = and i32 %hi, 255
  %f4 = uitofp i32 %u4 to float
  %b4 = and i32 %s32, 16
  %n4 = icmp ne i32 %b4, 0
  %nf4 = fneg float %f4
  %v4 = select i1 %n4, float %nf4, float %f4
  %r5 = lshr i32 %hi, 8
  %u5 = and i32 %r5, 255
  %f5 = uitofp i32 %u5 to float
  %b5 = and i32 %s32, 32
  %n5 = icmp ne i32 %b5, 0
  %nf5 = fneg float %f5
  %v5 = select i1 %n5, float %nf5, float %f5
  %r6 = lshr i32 %hi, 16
  %u6 = and i32 %r6, 255
  %f6 = uitofp i32 %u6 to float
  %b6 = and i32 %s32, 64
  %n6 = icmp ne i32 %b6, 0
  %nf6 = fneg float %f6
  %v6 = select i1 %n6, float %nf6, float %f6
  %r7 = lshr i32 %hi, 24
  %u7 = and i32 %r7, 255
  %f7 = uitofp i32 %u7 to float
  %b7 = and i32 %s32, 128
  %n7 = icmp ne i32 %b7, 0
  %nf7 = fneg float %f7
  %v7 = select i1 %n7, float %nf7, float %f7

  %k_base = shl i32 %bi, 8
  %k_idx  = add i32 %k_base, %x_lane_off
  %k64    = zext i32 %k_idx to i64
  br i1 %c0m, label %tk0, label %tk0_d
tk0:
  %px0 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %k64
  %d0  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px0)
  %a0c = call float @llvm.fma.f32(float %db, float %d0, float %a0)
  br label %tk0_d
tk0_d:
  %a0n = phi float [ %a0, %loop ], [ %a0c, %tk0 ]
  br i1 %c1m, label %tk1, label %tk1_d
tk1:
  %px1 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k64
  %d1  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px1)
  %a1c = call float @llvm.fma.f32(float %db, float %d1, float %a1)
  br label %tk1_d
tk1_d:
  %a1n = phi float [ %a1, %tk0_d ], [ %a1c, %tk1 ]
  br i1 %c2m, label %tk2, label %tk2_d
tk2:
  %px2 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k64
  %d2  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px2)
  %a2c = call float @llvm.fma.f32(float %db, float %d2, float %a2)
  br label %tk2_d
tk2_d:
  %a2n = phi float [ %a2, %tk1_d ], [ %a2c, %tk2 ]
  br i1 %c3m, label %tk3, label %tk3_d
tk3:
  %px3 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k64
  %d3  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px3)
  %a3c = call float @llvm.fma.f32(float %db, float %d3, float %a3)
  br label %tk3_d
tk3_d:
  %a3n = phi float [ %a3, %tk2_d ], [ %a3c, %tk3 ]
  br i1 %c4m, label %tk4, label %tk4_d
tk4:
  %px4 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k64
  %d4  = call float @p2_dot8_f32(float %v0, float %v1, float %v2, float %v3, float %v4, float %v5, float %v6, float %v7, ptr addrspace(1) %px4)
  %a4c = call float @llvm.fma.f32(float %db, float %d4, float %a4)
  br label %tk4_d
tk4_d:
  %a4n = phi float [ %a4, %tk3_d ], [ %a4c, %tk4 ]

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %sum0 = call float @p2_wave32_sum(float %a0n)
  %sum1 = call float @p2_wave32_sum(float %a1n)
  %sum2 = call float @p2_wave32_sum(float %a2n)
  %sum3 = call float @p2_wave32_sum(float %a3n)
  %sum4 = call float @p2_wave32_sum(float %a4n)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %chk0, label %exit

chk0:
  %da = icmp ne i32 %add_flag, 0
  br i1 %c0m, label %st0, label %chk1
st0:
  %v0s = fmul float %sum0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br label %chk1

chk1:
  br i1 %c1m, label %st1, label %chk2
st1:
  %v1s = fmul float %sum1, %w1
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br label %chk2

chk2:
  br i1 %c2m, label %st2, label %chk3
st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %sum2, %w2
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br label %chk3

chk3:
  br i1 %c3m, label %st3, label %chk4
st3:
  %M3a = mul i64 %M64, 3
  %v3s = fmul float %sum3, %w3
  %r3o = add i64 %M3a, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br label %chk4

chk4:
  br i1 %c4m, label %st4, label %exit
st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %sum4, %w4
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 13. ds41_gemm_mxfp4_b5_w32 — Masked B=1..5 MXFP4 DSpark Expert GEMM (17 B / 32)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_mxfp4_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %mask,
    float %w0,
    float %w1,
    float %w2,
    float %w3,
    float %w4,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 17
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row

  %qidx   = and i32 %lane, 15
  %qbo    = add i32 %qidx, 1
  %qbo64  = zext i32 %qbo to i64
  %is_hi  = lshr i32 %lane, 4
  %nsh    = shl i32 %is_hi, 2

  %m0a = and i32 %mask, 1
  %m1a = and i32 %mask, 2
  %m2a = and i32 %mask, 4
  %m3a = and i32 %mask, 8
  %m4a = and i32 %mask, 16
  %c0m = icmp ne i32 %m0a, 0
  %c1m = icmp ne i32 %m1a, 0
  %c2m = icmp ne i32 %m2a, 0
  %c3m = icmp ne i32 %m3a, 0
  %c4m = icmp ne i32 %m4a, 0
  %K2  = shl i64 %K64, 1
  %K3  = add i64 %K2, %K64
  %K4  = shl i64 %K64, 2
  %o1  = select i1 %c1m, i64 %K64, i64 0
  %o2  = select i1 %c2m, i64 %K2,  i64 0
  %o3  = select i1 %c3m, i64 %K3,  i64 0
  %o4  = select i1 %c4m, i64 %K4,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o4
  %nb_even = and i32 %nb, -2
  %has2 = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0b, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1b, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2b, %loop2 ]
  %a3 = phi float [ 0.0, %prep ], [ %a3b, %loop2 ]
  %a4 = phi float [ 0.0, %prep ], [ %a4b, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 17
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 17

  %eb0 = load i8, ptr addrspace(1) %blk0, align 1
  %pq0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qbo64
  %qb0 = load i8, ptr addrspace(1) %pq0, align 1
  %eb1 = load i8, ptr addrspace(1) %blk1, align 1
  %pq1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qbo64
  %qb1 = load i8, ptr addrspace(1) %pq1, align 1

  %k0   = shl i32 %bi, 5
  %ki0  = add i32 %k0, %lane
  %k0_64 = zext i32 %ki0 to i64
  %p0_0 = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %k0_64
  %p1_0 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %p2_0 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64
  %p3_0 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k0_64
  %p4_0 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k0_64
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %p0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %p1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %p2_0, i64 32
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %p3_0, i64 32
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %p4_0, i64 32
  %v0_0 = load float, ptr addrspace(1) %p0_0, align 4
  %v1_0 = load float, ptr addrspace(1) %p1_0, align 4
  %v2_0 = load float, ptr addrspace(1) %p2_0, align 4
  %v3_0 = load float, ptr addrspace(1) %p3_0, align 4
  %v4_0 = load float, ptr addrspace(1) %p4_0, align 4
  %v0_1 = load float, ptr addrspace(1) %p0_1, align 4
  %v1_1 = load float, ptr addrspace(1) %p1_1, align 4
  %v2_1 = load float, ptr addrspace(1) %p2_1, align 4
  %v3_1 = load float, ptr addrspace(1) %p3_1, align 4
  %v4_1 = load float, ptr addrspace(1) %p4_1, align 4

  %d0   = call float @p2_e8m0_to_f32(i8 %eb0)
  %q320 = zext i8 %qb0 to i32
  %qr0  = lshr i32 %q320, %nsh
  %nib0 = and i32 %qr0, 15
  %val0 = call float @p2_fp4_e2m1_to_f32(i32 %nib0)
  %w0v  = fmul float %val0, %d0

  %d1   = call float @p2_e8m0_to_f32(i8 %eb1)
  %q321 = zext i8 %qb1 to i32
  %qr1  = lshr i32 %q321, %nsh
  %nib1 = and i32 %qr1, 15
  %val1 = call float @p2_fp4_e2m1_to_f32(i32 %nib1)
  %w1v  = fmul float %val1, %d1

  %a0a = call float @llvm.fma.f32(float %w0v, float %v0_0, float %a0)
  %a1a = call float @llvm.fma.f32(float %w0v, float %v1_0, float %a1)
  %a2a = call float @llvm.fma.f32(float %w0v, float %v2_0, float %a2)
  %a3a = call float @llvm.fma.f32(float %w0v, float %v3_0, float %a3)
  %a4a = call float @llvm.fma.f32(float %w0v, float %v4_0, float %a4)
  %a0b = call float @llvm.fma.f32(float %w1v, float %v0_1, float %a0a)
  %a1b = call float @llvm.fma.f32(float %w1v, float %v1_1, float %a1a)
  %a2b = call float @llvm.fma.f32(float %w1v, float %v2_1, float %a2a)
  %a3b = call float @llvm.fma.f32(float %w1v, float %v3_1, float %a3a)
  %a4b = call float @llvm.fma.f32(float %w1v, float %v4_1, float %a4a)

  %bi_n = add i32 %bi, 2
  %bm   = icmp ult i32 %bi_n, %nb_even
  br i1 %bm, label %loop2, label %chk_tail

chk_tail:
  %t0 = phi float [ 0.0, %prep ], [ %a0b, %loop2 ]
  %t1 = phi float [ 0.0, %prep ], [ %a1b, %loop2 ]
  %t2 = phi float [ 0.0, %prep ], [ %a2b, %loop2 ]
  %t3 = phi float [ 0.0, %prep ], [ %a3b, %loop2 ]
  %t4 = phi float [ 0.0, %prep ], [ %a4b, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %red

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 17
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %ebt  = load i8, ptr addrspace(1) %blkt, align 1
  %dt   = call float @p2_e8m0_to_f32(i8 %ebt)
  %pqt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qbo64
  %qbt  = load i8, ptr addrspace(1) %pqt, align 1
  %q32t = zext i8 %qbt to i32
  %qrt  = lshr i32 %q32t, %nsh
  %nibt = and i32 %qrt, 15
  %valt = call float @p2_fp4_e2m1_to_f32(i32 %nibt)
  %wt   = fmul float %valt, %dt
  %kt0  = shl i32 %nb_even, 5
  %kti  = add i32 %kt0, %lane
  %kt64 = zext i32 %kti to i64
  %pt0  = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %kt64
  %pt1  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %kt64
  %pt2  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %kt64
  %pt3  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %kt64
  %pt4  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %kt64
  %vt0  = load float, ptr addrspace(1) %pt0, align 4
  %vt1  = load float, ptr addrspace(1) %pt1, align 4
  %vt2  = load float, ptr addrspace(1) %pt2, align 4
  %vt3  = load float, ptr addrspace(1) %pt3, align 4
  %vt4  = load float, ptr addrspace(1) %pt4, align 4
  %f0t  = call float @llvm.fma.f32(float %wt, float %vt0, float %t0)
  %f1t  = call float @llvm.fma.f32(float %wt, float %vt1, float %t1)
  %f2t  = call float @llvm.fma.f32(float %wt, float %vt2, float %t2)
  %f3t  = call float @llvm.fma.f32(float %wt, float %vt3, float %t3)
  %f4t  = call float @llvm.fma.f32(float %wt, float %vt4, float %t4)
  br label %red

red:
  %r0 = phi float [ %t0, %chk_tail ], [ %f0t, %tail ]
  %r1 = phi float [ %t1, %chk_tail ], [ %f1t, %tail ]
  %r2 = phi float [ %t2, %chk_tail ], [ %f2t, %tail ]
  %r3 = phi float [ %t3, %chk_tail ], [ %f3t, %tail ]
  %r4 = phi float [ %t4, %chk_tail ], [ %f4t, %tail ]
  %sum0 = call float @p2_wave32_sum(float %r0)
  %sum1 = call float @p2_wave32_sum(float %r1)
  %sum2 = call float @p2_wave32_sum(float %r2)
  %sum3 = call float @p2_wave32_sum(float %r3)
  %sum4 = call float @p2_wave32_sum(float %r4)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %chk0, label %exit

chk0:
  %da = icmp ne i32 %add_flag, 0
  br i1 %c0m, label %st0, label %chk1
st0:
  %v0s = fmul float %sum0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br label %chk1

chk1:
  br i1 %c1m, label %st1, label %chk2
st1:
  %v1s = fmul float %sum1, %w1
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br label %chk2

chk2:
  br i1 %c2m, label %st2, label %chk3
st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %sum2, %w2
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br label %chk3

chk3:
  br i1 %c3m, label %st3, label %chk4
st3:
  %M3a = mul i64 %M64, 3
  %v3s = fmul float %sum3, %w3
  %r3o = add i64 %M3a, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %v3s
  store float %fin3, ptr addrspace(1) %py3, align 4
  br label %chk4

chk4:
  br i1 %c4m, label %st4, label %exit
st4:
  %M4  = shl i64 %M64, 2
  %v4s = fmul float %sum4, %w4
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %v4s
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 14. ds41_repack_b5_w32 — GPU Transpose [A, B, D] -> [B, A, D] (WG=256)
;     Used for grouped wo_a_b5: [B, 8, 4096] -> [8, B, 4096] and [8, B, 1024] -> [B, 8, 1024]
; ============================================================================
define amdgpu_kernel void @ds41_repack_b5_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %A,
    i32 %B,
    i32 %D) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %idx  = add i32 %base, %tid
  %ab   = mul i32 %A, %B
  %tot  = mul i32 %ab, %D
  %ok   = icmp ult i32 %idx, %tot
  br i1 %ok, label %work, label %exit

work:
  %d   = urem i32 %idx, %D
  %q0  = udiv i32 %idx, %D
  %b   = urem i32 %q0, %B
  %a   = udiv i32 %q0, %B
  %ba  = mul i32 %b, %A
  %ba1 = add i32 %ba, %a
  %do0 = mul i32 %ba1, %D
  %do1 = add i32 %do0, %d
  %i64 = zext i32 %idx to i64
  %o64 = zext i32 %do1 to i64
  %ps  = getelementptr inbounds float, ptr addrspace(1) %src, i64 %i64
  %pd  = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %o64
  %v   = load float, ptr addrspace(1) %ps, align 4
  store float %v, ptr addrspace(1) %pd, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 15. ds41_copy_u32_w32 — Fast 215 GB/s GPU Copy for Tier-1 W-TinyLFU Promotion (WG=256)
;     Replaces CPU-agent SDMA copy with zero-spill GFX copy (~0.03 ms per 8 MiB expert!)
; ============================================================================
define amdgpu_kernel void @ds41_copy_u32_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %n_u32) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %idx  = add i32 %base, %tid
  %ok   = icmp ult i32 %idx, %n_u32
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %idx to i64
  %ps  = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %i64
  %pd  = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %i64
  %v   = load i32, ptr addrspace(1) %ps, align 4
  store i32 %v, ptr addrspace(1) %pd, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 16. ds41_reduce_rows_w32 — Parallel MoE Down-Projection Row Reduction (WG=256)
;     dst[i] = (add_flag ? dst[i] : 0) + sum_{r=0..n_rows-1} src[r * D + i]
;     Allows all 7 expert down GEMVs to run concurrently with barrier=false!
; ============================================================================
define amdgpu_kernel void @ds41_reduce_rows_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %D,
    i32 %n_rows,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %base = shl i32 %gid, 8
  %i    = add i32 %base, %tid
  %ok   = icmp ult i32 %i, %D
  br i1 %ok, label %init, label %exit

init:
  %i64  = zext i32 %i to i64
  %D64  = zext i32 %D to i64
  %pd   = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %i64
  %da   = icmp ne i32 %add_flag, 0
  br i1 %da, label %ld_init, label %z_init

ld_init:
  %old  = load float, ptr addrspace(1) %pd, align 4
  br label %rloop_check

z_init:
  br label %rloop_check

rloop_check:
  %acc0 = phi float [ %old, %ld_init ], [ 0.0, %z_init ]
  %hasr = icmp ugt i32 %n_rows, 0
  br i1 %hasr, label %rloop, label %store

rloop:
  %r    = phi i32   [ 0, %rloop_check ], [ %r_n, %rloop ]
  %acc  = phi float [ %acc0, %rloop_check ], [ %acc_n, %rloop ]
  %r64  = zext i32 %r to i64
  %roff = mul i64 %r64, %D64
  %idx  = add i64 %roff, %i64
  %ps   = getelementptr inbounds float, ptr addrspace(1) %src, i64 %idx
  %v    = load float, ptr addrspace(1) %ps, align 4
  %acc_n = fadd float %acc, %v
  %r_n  = add i32 %r, 1
  %more = icmp ult i32 %r_n, %n_rows
  br i1 %more, label %rloop, label %store

store:
  %fin  = phi float [ %acc0, %rloop_check ], [ %acc_n, %rloop ]
  store float %fin, ptr addrspace(1) %pd, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 17. ds41_gemv_q5k_grp_w32 — Fused Grouped B=1 Q5_K GEMV (wo_a: 8 groups in 1 launch!)
;     W: [G, M_grp, K_grp] Q5_K, x: [G, K_grp] f32, y: [G, M_grp] f32
; ============================================================================
define amdgpu_kernel void @ds41_gemv_q5k_grp_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G,
    i32 %M_grp,
    i32 %K_grp,
    float %scale) #0 {
entry:
  %tid     = call i32 @llvm.amdgcn.workitem.id.x()
  %gid     = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave    = lshr i32 %tid, 5
  %lane    = and i32 %tid, 31
  %row0    = shl i32 %gid, 2
  %row_tot = add i32 %row0, %wave
  %M_tot   = mul i32 %G, %M_grp
  %ok      = icmp ult i32 %row_tot, %M_tot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %row_tot, %M_grp
  %grp64  = zext i32 %grp to i64
  %K64    = zext i32 %K_grp to i64
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row_tot to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %xg_off = mul i64 %grp64, %K64
  %xg     = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xg_off
  %lane64 = zext i32 %lane to i64
  br label %loop

loop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_next, %loop ]
  %acc = phi float [ 0.0, %prep ], [ %acc7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4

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
  %px0    = getelementptr inbounds float, ptr addrspace(1) %xg, i64 %k0_64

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
  %sum = call float @p2_wave32_sum(float %acc7)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %scaled = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %scaled, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 18. ds41_gemm_q5k_grp_b5_w32 — Fused Grouped B=1..5 Q5_K GEMM (ZERO repack_b5!)
;     W: [G, M_grp, K_grp] Q5_K, x: [B, G, K_grp] f32, y: [B, G, M_grp] f32
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G,
    i32 %M_grp,
    i32 %K_grp,
    i32 %B,
    float %scale) #0 {
entry:
  %tid     = call i32 @llvm.amdgcn.workitem.id.x()
  %gid     = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave    = lshr i32 %tid, 5
  %lane    = and i32 %tid, 31
  %row0    = shl i32 %gid, 2
  %row_tot = add i32 %row0, %wave
  %M_tot   = mul i32 %G, %M_grp
  %ok      = icmp ult i32 %row_tot, %M_tot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %row_tot, %M_grp
  %grp64  = zext i32 %grp to i64
  %G64    = zext i32 %G to i64
  %K64    = zext i32 %K_grp to i64
  %Mtot64 = zext i32 %M_tot to i64
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row_tot to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64

  %xg_off = mul i64 %grp64, %K64
  %x0b    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xg_off
  %xst    = mul i64 %G64, %K64
  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %b3c = icmp ugt i32 %B, 3
  %b4c = icmp ugt i32 %B, 4
  %xst2 = shl i64 %xst, 1
  %xst3 = add i64 %xst2, %xst
  %xst4 = shl i64 %xst, 2
  %o1  = select i1 %b1c, i64 %xst,  i64 0
  %o2  = select i1 %b2c, i64 %xst2, i64 0
  %o3  = select i1 %b3c, i64 %xst3, i64 0
  %o4  = select i1 %b4c, i64 %xst4, i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o4
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4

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
  %px0_0  = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k0_64
  %px1_0  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %px2_0  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64
  %px3_0  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k0_64
  %px4_0  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k0_64

  ; g = 0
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
  %w0  = fsub float %w0a, %mm0
  %w1a = fmul float %dd1, %v1f
  %w1  = fsub float %w1a, %mm1
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 32
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 32
  %x0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %x0_1 = load float, ptr addrspace(1) %p0_1,  align 4
  %x1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %x1_1 = load float, ptr addrspace(1) %p1_1,  align 4
  %x2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %x2_1 = load float, ptr addrspace(1) %p2_1,  align 4
  %x3_0 = load float, ptr addrspace(1) %px3_0, align 4
  %x3_1 = load float, ptr addrspace(1) %p3_1,  align 4
  %x4_0 = load float, ptr addrspace(1) %px4_0, align 4
  %x4_1 = load float, ptr addrspace(1) %p4_1,  align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)
  %a3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %a3)
  %a3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %a3_0)
  %a4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %a4)
  %a4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %a4_0)

  ; g = 1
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
  %w2  = fsub float %w2a, %mm2
  %w3a = fmul float %dd3, %v3f
  %w3  = fsub float %w3a, %mm3
  %p0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %p0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %p1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %p1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %p2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %p2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %p3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 64
  %p3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 96
  %p4_2 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 64
  %p4_3 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 96
  %x0_2 = load float, ptr addrspace(1) %p0_2, align 4
  %x0_3 = load float, ptr addrspace(1) %p0_3, align 4
  %x1_2 = load float, ptr addrspace(1) %p1_2, align 4
  %x1_3 = load float, ptr addrspace(1) %p1_3, align 4
  %x2_2 = load float, ptr addrspace(1) %p2_2, align 4
  %x2_3 = load float, ptr addrspace(1) %p2_3, align 4
  %x3_2 = load float, ptr addrspace(1) %p3_2, align 4
  %x3_3 = load float, ptr addrspace(1) %p3_3, align 4
  %x4_2 = load float, ptr addrspace(1) %p4_2, align 4
  %x4_3 = load float, ptr addrspace(1) %p4_3, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)
  %a3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %a3_1)
  %a3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %a3_2)
  %a4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %a4_1)
  %a4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %a4_2)

  ; g = 2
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
  %w4  = fsub float %w4a, %mm4
  %w5a = fmul float %dd5, %v5f
  %w5  = fsub float %w5a, %mm5
  %p0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %p0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %p1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %p1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %p2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %p2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %p3_4 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 128
  %p3_5 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 160
  %p4_4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 128
  %p4_5 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 160
  %x0_4 = load float, ptr addrspace(1) %p0_4, align 4
  %x0_5 = load float, ptr addrspace(1) %p0_5, align 4
  %x1_4 = load float, ptr addrspace(1) %p1_4, align 4
  %x1_5 = load float, ptr addrspace(1) %p1_5, align 4
  %x2_4 = load float, ptr addrspace(1) %p2_4, align 4
  %x2_5 = load float, ptr addrspace(1) %p2_5, align 4
  %x3_4 = load float, ptr addrspace(1) %p3_4, align 4
  %x3_5 = load float, ptr addrspace(1) %p3_5, align 4
  %x4_4 = load float, ptr addrspace(1) %p4_4, align 4
  %x4_5 = load float, ptr addrspace(1) %p4_5, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %x0_4, float %a0_3)
  %a0_5 = call float @llvm.fma.f32(float %w5, float %x0_5, float %a0_4)
  %a1_4 = call float @llvm.fma.f32(float %w4, float %x1_4, float %a1_3)
  %a1_5 = call float @llvm.fma.f32(float %w5, float %x1_5, float %a1_4)
  %a2_4 = call float @llvm.fma.f32(float %w4, float %x2_4, float %a2_3)
  %a2_5 = call float @llvm.fma.f32(float %w5, float %x2_5, float %a2_4)
  %a3_4 = call float @llvm.fma.f32(float %w4, float %x3_4, float %a3_3)
  %a3_5 = call float @llvm.fma.f32(float %w5, float %x3_5, float %a3_4)
  %a4_4 = call float @llvm.fma.f32(float %w4, float %x4_4, float %a4_3)
  %a4_5 = call float @llvm.fma.f32(float %w5, float %x4_5, float %a4_4)

  ; g = 3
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
  %w6  = fsub float %w6a, %mm6
  %w7a = fmul float %dd7, %v7f
  %w7  = fsub float %w7a, %mm7
  %p0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %p0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %p1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %p1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %p2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %p2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %p3_6 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 192
  %p3_7 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 224
  %p4_6 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 192
  %p4_7 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 224
  %x0_6 = load float, ptr addrspace(1) %p0_6, align 4
  %x0_7 = load float, ptr addrspace(1) %p0_7, align 4
  %x1_6 = load float, ptr addrspace(1) %p1_6, align 4
  %x1_7 = load float, ptr addrspace(1) %p1_7, align 4
  %x2_6 = load float, ptr addrspace(1) %p2_6, align 4
  %x2_7 = load float, ptr addrspace(1) %p2_7, align 4
  %x3_6 = load float, ptr addrspace(1) %p3_6, align 4
  %x3_7 = load float, ptr addrspace(1) %p3_7, align 4
  %x4_6 = load float, ptr addrspace(1) %p4_6, align 4
  %x4_7 = load float, ptr addrspace(1) %p4_7, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %x0_6, float %a0_5)
  %a0_7 = call float @llvm.fma.f32(float %w7, float %x0_7, float %a0_6)
  %a1_6 = call float @llvm.fma.f32(float %w6, float %x1_6, float %a1_5)
  %a1_7 = call float @llvm.fma.f32(float %w7, float %x1_7, float %a1_6)
  %a2_6 = call float @llvm.fma.f32(float %w6, float %x2_6, float %a2_5)
  %a2_7 = call float @llvm.fma.f32(float %w7, float %x2_7, float %a2_6)
  %a3_6 = call float @llvm.fma.f32(float %w6, float %x3_6, float %a3_5)
  %a3_7 = call float @llvm.fma.f32(float %w7, float %x3_7, float %a3_6)
  %a4_6 = call float @llvm.fma.f32(float %w6, float %x4_6, float %a4_5)
  %a4_7 = call float @llvm.fma.f32(float %w7, float %x4_7, float %a4_6)

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %s0 = call float @p2_wave32_sum(float %a0_7)
  %s1 = call float @p2_wave32_sum(float %a1_7)
  %s2 = call float @p2_wave32_sum(float %a2_7)
  %s3 = call float @p2_wave32_sum(float %a3_7)
  %s4 = call float @p2_wave32_sum(float %a4_7)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %v0s, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %Mtot64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  store float %v1s, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %Mtot64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  store float %v2s, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit

st3:
  %M3a = shl i64 %Mtot64, 1
  %M3  = add i64 %M3a, %Mtot64
  %v3s = fmul float %s3, %scale
  %r3o = add i64 %M3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  store float %v3s, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit

st4:
  %M4  = shl i64 %Mtot64, 2
  %v4s = fmul float %s4, %scale
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  store float %v4s, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 19. ds41_gemm_q8_0_grp_b5_w32 — Fused Grouped B=1..5 Q8_0 GEMM for DSpark wo_a!
;     W: [G, M_grp, K_grp] Q8_0, x: [B, G, K_grp] f32, y: [B, G, M_grp] f32
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q8_0_grp_b5_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G,
    i32 %M_grp,
    i32 %K_grp,
    i32 %B,
    float %scale) #0 {
entry:
  %tid     = call i32 @llvm.amdgcn.workitem.id.x()
  %gid     = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave    = lshr i32 %tid, 5
  %lane    = and i32 %tid, 31
  %row0    = shl i32 %gid, 2
  %row_tot = add i32 %row0, %wave
  %M_tot   = mul i32 %G, %M_grp
  %ok      = icmp ult i32 %row_tot, %M_tot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %row_tot, %M_grp
  %grp64  = zext i32 %grp to i64
  %G64    = zext i32 %G to i64
  %K64    = zext i32 %K_grp to i64
  %Mtot64 = zext i32 %M_tot to i64
  %nb     = lshr i32 %K_grp, 5
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row_tot to i64
  %row_b  = mul i64 %nb64, 34
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lp2    = add i32 %lane, 2
  %lp2_64 = zext i32 %lp2 to i64

  %xg_off = mul i64 %grp64, %K64
  %x0b    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xg_off
  %xst    = mul i64 %G64, %K64
  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %b3c = icmp ugt i32 %B, 3
  %b4c = icmp ugt i32 %B, 4
  %xst2 = shl i64 %xst, 1
  %xst3 = add i64 %xst2, %xst
  %xst4 = shl i64 %xst, 2
  %o1  = select i1 %b1c, i64 %xst,  i64 0
  %o2  = select i1 %b2c, i64 %xst2, i64 0
  %o3  = select i1 %b3c, i64 %xst3, i64 0
  %o4  = select i1 %b4c, i64 %xst4, i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o2
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o3
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o4
  %nb_even = and i32 %nb, -2
  %has2 = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_tail

loop2:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0b, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1b, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2b, %loop2 ]
  %a3 = phi float [ 0.0, %prep ], [ %a3b, %loop2 ]
  %a4 = phi float [ 0.0, %prep ], [ %a4b, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 34
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 34
  %d0   = call float @p2_load_u16_f16(ptr addrspace(1) %blk0)
  %pq0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lp2_64
  %q0   = load i8, ptr addrspace(1) %pq0, align 1
  %d1   = call float @p2_load_u16_f16(ptr addrspace(1) %blk1)
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lp2_64
  %q1   = load i8, ptr addrspace(1) %pq1, align 1
  %qf0  = sitofp i8 %q0 to float
  %w0v  = fmul float %d0, %qf0
  %qf1  = sitofp i8 %q1 to float
  %w1v  = fmul float %d1, %qf1

  %k0   = shl i32 %bi, 5
  %ki0  = add i32 %k0, %lane
  %k0_64 = zext i32 %ki0 to i64
  %p0_0 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k0_64
  %p1_0 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %p2_0 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64
  %p3_0 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k0_64
  %p4_0 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k0_64
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %p0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %p1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %p2_0, i64 32
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %p3_0, i64 32
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %p4_0, i64 32
  %v0_0 = load float, ptr addrspace(1) %p0_0, align 4
  %v1_0 = load float, ptr addrspace(1) %p1_0, align 4
  %v2_0 = load float, ptr addrspace(1) %p2_0, align 4
  %v3_0 = load float, ptr addrspace(1) %p3_0, align 4
  %v4_0 = load float, ptr addrspace(1) %p4_0, align 4
  %v0_1 = load float, ptr addrspace(1) %p0_1, align 4
  %v1_1 = load float, ptr addrspace(1) %p1_1, align 4
  %v2_1 = load float, ptr addrspace(1) %p2_1, align 4
  %v3_1 = load float, ptr addrspace(1) %p3_1, align 4
  %v4_1 = load float, ptr addrspace(1) %p4_1, align 4

  %a0a = call float @llvm.fma.f32(float %w0v, float %v0_0, float %a0)
  %a1a = call float @llvm.fma.f32(float %w0v, float %v1_0, float %a1)
  %a2a = call float @llvm.fma.f32(float %w0v, float %v2_0, float %a2)
  %a3a = call float @llvm.fma.f32(float %w0v, float %v3_0, float %a3)
  %a4a = call float @llvm.fma.f32(float %w0v, float %v4_0, float %a4)
  %a0b = call float @llvm.fma.f32(float %w1v, float %v0_1, float %a0a)
  %a1b = call float @llvm.fma.f32(float %w1v, float %v1_1, float %a1a)
  %a2b = call float @llvm.fma.f32(float %w1v, float %v2_1, float %a2a)
  %a3b = call float @llvm.fma.f32(float %w1v, float %v3_1, float %a3a)
  %a4b = call float @llvm.fma.f32(float %w1v, float %v4_1, float %a4a)
  %bi_n = add i32 %bi, 2
  %bm   = icmp ult i32 %bi_n, %nb_even
  br i1 %bm, label %loop2, label %chk_tail

chk_tail:
  %t0 = phi float [ 0.0, %prep ], [ %a0b, %loop2 ]
  %t1 = phi float [ 0.0, %prep ], [ %a1b, %loop2 ]
  %t2 = phi float [ 0.0, %prep ], [ %a2b, %loop2 ]
  %t3 = phi float [ 0.0, %prep ], [ %a3b, %loop2 ]
  %t4 = phi float [ 0.0, %prep ], [ %a4b, %loop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %tail, label %red

tail:
  %bt64 = zext i32 %nb_even to i64
  %boft = mul i64 %bt64, 34
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boft
  %dt   = call float @p2_load_u16_f16(ptr addrspace(1) %blkt)
  %pqt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lp2_64
  %qt   = load i8, ptr addrspace(1) %pqt, align 1
  %qft  = sitofp i8 %qt to float
  %wt   = fmul float %dt, %qft
  %kt0  = shl i32 %nb_even, 5
  %kit  = add i32 %kt0, %lane
  %kt64 = zext i32 %kit to i64
  %pt0  = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %kt64
  %pt1  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %kt64
  %pt2  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %kt64
  %pt3  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %kt64
  %pt4  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %kt64
  %vt0  = load float, ptr addrspace(1) %pt0, align 4
  %vt1  = load float, ptr addrspace(1) %pt1, align 4
  %vt2  = load float, ptr addrspace(1) %pt2, align 4
  %vt3  = load float, ptr addrspace(1) %pt3, align 4
  %vt4  = load float, ptr addrspace(1) %pt4, align 4
  %at0  = call float @llvm.fma.f32(float %wt, float %vt0, float %t0)
  %at1  = call float @llvm.fma.f32(float %wt, float %vt1, float %t1)
  %at2  = call float @llvm.fma.f32(float %wt, float %vt2, float %t2)
  %at3  = call float @llvm.fma.f32(float %wt, float %vt3, float %t3)
  %at4  = call float @llvm.fma.f32(float %wt, float %vt4, float %t4)
  br label %red

red:
  %r0 = phi float [ %t0, %chk_tail ], [ %at0, %tail ]
  %r1 = phi float [ %t1, %chk_tail ], [ %at1, %tail ]
  %r2 = phi float [ %t2, %chk_tail ], [ %at2, %tail ]
  %r3 = phi float [ %t3, %chk_tail ], [ %at3, %tail ]
  %r4 = phi float [ %t4, %chk_tail ], [ %at4, %tail ]
  %s0 = call float @p2_wave32_sum(float %r0)
  %s1 = call float @p2_wave32_sum(float %r1)
  %s2 = call float @p2_wave32_sum(float %r2)
  %s3 = call float @p2_wave32_sum(float %r3)
  %s4 = call float @p2_wave32_sum(float %r4)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %v0s, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %Mtot64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  store float %v1s, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %Mtot64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  store float %v2s, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit

st3:
  %M3a = shl i64 %Mtot64, 1
  %M3  = add i64 %M3a, %Mtot64
  %v3s = fmul float %s3, %scale
  %r3o = add i64 %M3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r3o
  store float %v3s, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit

st4:
  %M4  = shl i64 %Mtot64, 2
  %v4s = fmul float %s4, %scale
  %r4o = add i64 %M4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r4o
  store float %v4s, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 20. ds41_argmax_w32 — On-Device GPU Argmax over N floats (1 WG x 256 threads)
;     Replaces 515 KB CPU scan of 128,800 logits with 4-byte GPU write!
; ============================================================================
define amdgpu_kernel void @ds41_argmax_w32(
    ptr addrspace(1) noalias readonly %logits,
    ptr addrspace(1) noalias %out_idx,
    i32 %N) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %has0 = icmp ult i32 %tid, %N
  br i1 %has0, label %loop, label %wred

loop:
  %i   = phi i32   [ %tid, %entry ],      [ %i_n, %loop ]
  %bv  = phi float [ 0xFFF0000000000000, %entry ], [ %bv_n, %loop ]
  %bi  = phi i32   [ 0, %entry ],         [ %bi_n, %loop ]
  %i64 = zext i32 %i to i64
  %p   = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %i64
  %v   = load float, ptr addrspace(1) %p, align 4
  %gt  = fcmp ogt float %v, %bv
  %bv_n = select i1 %gt, float %v, float %bv
  %bi_n = select i1 %gt, i32 %i, i32 %bi
  %i_n = add i32 %i, 256
  %m   = icmp ult i32 %i_n, %N
  br i1 %m, label %loop, label %wred

wred:
  %v0 = phi float [ 0xFFF0000000000000, %entry ], [ %bv_n, %loop ]
  %k0 = phi i32   [ 0, %entry ],                  [ %bi_n, %loop ]
  ; Wave32 butterfly argmax (tie-break: lower index wins, matching CPU loop!)
  %v0b = bitcast float %v0 to i32
  %s1v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v0b, i32 1055)
  %s1k = call i32 @llvm.amdgcn.ds.swizzle(i32 %k0,  i32 1055)
  %f1  = bitcast i32 %s1v to float
  %g1  = fcmp ogt float %f1, %v0
  %e1  = fcmp oeq float %f1, %v0
  %l1  = icmp ult i32 %s1k, %k0
  %t1  = and i1 %e1, %l1
  %w1  = or i1 %g1, %t1
  %v1  = select i1 %w1, float %f1, float %v0
  %k1  = select i1 %w1, i32 %s1k, i32 %k0

  %v1b = bitcast float %v1 to i32
  %s2v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v1b, i32 2079)
  %s2k = call i32 @llvm.amdgcn.ds.swizzle(i32 %k1,  i32 2079)
  %f2  = bitcast i32 %s2v to float
  %g2  = fcmp ogt float %f2, %v1
  %e2  = fcmp oeq float %f2, %v1
  %l2  = icmp ult i32 %s2k, %k1
  %t2  = and i1 %e2, %l2
  %w2  = or i1 %g2, %t2
  %v2  = select i1 %w2, float %f2, float %v1
  %k2  = select i1 %w2, i32 %s2k, i32 %k1

  %v2b = bitcast float %v2 to i32
  %s4v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v2b, i32 4127)
  %s4k = call i32 @llvm.amdgcn.ds.swizzle(i32 %k2,  i32 4127)
  %f4  = bitcast i32 %s4v to float
  %g4  = fcmp ogt float %f4, %v2
  %e4  = fcmp oeq float %f4, %v2
  %l4  = icmp ult i32 %s4k, %k2
  %t4  = and i1 %e4, %l4
  %w4  = or i1 %g4, %t4
  %v4  = select i1 %w4, float %f4, float %v2
  %k4  = select i1 %w4, i32 %s4k, i32 %k2

  %v4b = bitcast float %v4 to i32
  %s8v = call i32 @llvm.amdgcn.ds.swizzle(i32 %v4b, i32 8223)
  %s8k = call i32 @llvm.amdgcn.ds.swizzle(i32 %k4,  i32 8223)
  %f8  = bitcast i32 %s8v to float
  %g8  = fcmp ogt float %f8, %v4
  %e8  = fcmp oeq float %f8, %v4
  %l8  = icmp ult i32 %s8k, %k4
  %t8  = and i1 %e8, %l8
  %w8  = or i1 %g8, %t8
  %v8  = select i1 %w8, float %f8, float %v4
  %k8  = select i1 %w8, i32 %s8k, i32 %k4

  %v8b = bitcast float %v8 to i32
  %p16v = call i32 @llvm.amdgcn.permlanex16(i32 %v8b, i32 %v8b, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %p16k = call i32 @llvm.amdgcn.permlanex16(i32 %k8,  i32 %k8,  i32 1985229328, i32 -19088744, i1 false, i1 false)
  %f16  = bitcast i32 %p16v to float
  %g16  = fcmp ogt float %f16, %v8
  %e16  = fcmp oeq float %f16, %v8
  %l16  = icmp ult i32 %p16k, %k8
  %t16  = and i1 %e16, %l16
  %w16  = or i1 %g16, %t16
  %v16  = select i1 %w16, float %f16, float %v8
  %k16  = select i1 %w16, i32 %p16k, i32 %k8

  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_lds, label %sync

wr_lds:
  %pv_l = getelementptr inbounds [8 x float], ptr addrspace(3) @p2_lds_am_v, i32 0, i32 %wave
  %pk_l = getelementptr inbounds [8 x i32],   ptr addrspace(3) @p2_lds_am_i, i32 0, i32 %wave
  store float %v16, ptr addrspace(3) %pv_l, align 4
  store i32   %k16, ptr addrspace(3) %pk_l, align 4
  br label %sync

sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %fin, label %exit

fin:
  %fv0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_am_v, i32 0, i32 0), align 4
  %fk0 = load i32,   ptr addrspace(3) getelementptr inbounds ([8 x i32],   ptr addrspace(3) @p2_lds_am_i, i32 0, i32 0), align 4
  br label %floop

floop:
  %wi  = phi i32   [ 1, %fin ],   [ %wi_n, %floop ]
  %fbv = phi float [ %fv0, %fin ],[ %fbv_n, %floop ]
  %fbk = phi i32   [ %fk0, %fin ],[ %fbk_n, %floop ]
  %pfv = getelementptr inbounds [8 x float], ptr addrspace(3) @p2_lds_am_v, i32 0, i32 %wi
  %pfk = getelementptr inbounds [8 x i32],   ptr addrspace(3) @p2_lds_am_i, i32 0, i32 %wi
  %cv  = load float, ptr addrspace(3) %pfv, align 4
  %ck  = load i32,   ptr addrspace(3) %pfk, align 4
  %fg  = fcmp ogt float %cv, %fbv
  %fe  = fcmp oeq float %cv, %fbv
  %fl  = icmp ult i32 %ck, %fbk
  %ft  = and i1 %fe, %fl
  %fw  = or i1 %fg, %ft
  %fbv_n = select i1 %fw, float %cv, float %fbv
  %fbk_n = select i1 %fw, i32 %ck, i32 %fbk
  %wi_n = add i32 %wi, 1
  %fm   = icmp ult i32 %wi_n, 8
  br i1 %fm, label %floop, label %store

store:
  store i32 %fbk_n, ptr addrspace(1) %out_idx, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 21-22. Lean B=1..3 Q5_K & Grouped Q5_K GEMM (<64 VGPRs -> higher occupancy!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_b3_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %B,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64

  ; Clamped base pointers for b=0..4 (never OOB even if B < 5!)
  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %K2  = shl i64 %K64, 1
  %o1  = select i1 %b1c, i64 %K64, i64 0
  %o2  = select i1 %b2c, i64 %K2,  i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x, i64 %o2
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4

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
  %px0_0  = getelementptr inbounds float, ptr addrspace(1) %x,   i64 %k0_64
  %px1_0  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %px2_0  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64

  ; ---- g = 0 (sub-blocks 0, 1: +0, +32) ----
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
  %w0  = fsub float %w0a, %mm0
  %w1a = fmul float %dd1, %v1f
  %w1  = fsub float %w1a, %mm1

  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %x0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %x0_1 = load float, ptr addrspace(1) %p0_1,  align 4
  %x1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %x1_1 = load float, ptr addrspace(1) %p1_1,  align 4
  %x2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %x2_1 = load float, ptr addrspace(1) %p2_1,  align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)

  ; ---- g = 1 (sub-blocks 2, 3: +64, +96) ----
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
  %w2  = fsub float %w2a, %mm2
  %w3a = fmul float %dd3, %v3f
  %w3  = fsub float %w3a, %mm3

  %p0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %p0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %p1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %p1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %p2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %p2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %x0_2 = load float, ptr addrspace(1) %p0_2, align 4
  %x0_3 = load float, ptr addrspace(1) %p0_3, align 4
  %x1_2 = load float, ptr addrspace(1) %p1_2, align 4
  %x1_3 = load float, ptr addrspace(1) %p1_3, align 4
  %x2_2 = load float, ptr addrspace(1) %p2_2, align 4
  %x2_3 = load float, ptr addrspace(1) %p2_3, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)

  ; ---- g = 2 (sub-blocks 4, 5: +128, +160) ----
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
  %w4  = fsub float %w4a, %mm4
  %w5a = fmul float %dd5, %v5f
  %w5  = fsub float %w5a, %mm5

  %p0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %p0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %p1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %p1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %p2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %p2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %x0_4 = load float, ptr addrspace(1) %p0_4, align 4
  %x0_5 = load float, ptr addrspace(1) %p0_5, align 4
  %x1_4 = load float, ptr addrspace(1) %p1_4, align 4
  %x1_5 = load float, ptr addrspace(1) %p1_5, align 4
  %x2_4 = load float, ptr addrspace(1) %p2_4, align 4
  %x2_5 = load float, ptr addrspace(1) %p2_5, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %x0_4, float %a0_3)
  %a0_5 = call float @llvm.fma.f32(float %w5, float %x0_5, float %a0_4)
  %a1_4 = call float @llvm.fma.f32(float %w4, float %x1_4, float %a1_3)
  %a1_5 = call float @llvm.fma.f32(float %w5, float %x1_5, float %a1_4)
  %a2_4 = call float @llvm.fma.f32(float %w4, float %x2_4, float %a2_3)
  %a2_5 = call float @llvm.fma.f32(float %w5, float %x2_5, float %a2_4)

  ; ---- g = 3 (sub-blocks 6, 7: +192, +224) ----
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
  %w6  = fsub float %w6a, %mm6
  %w7a = fmul float %dd7, %v7f
  %w7  = fsub float %w7a, %mm7

  %p0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %p0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %p1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %p1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %p2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %p2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %x0_6 = load float, ptr addrspace(1) %p0_6, align 4
  %x0_7 = load float, ptr addrspace(1) %p0_7, align 4
  %x1_6 = load float, ptr addrspace(1) %p1_6, align 4
  %x1_7 = load float, ptr addrspace(1) %p1_7, align 4
  %x2_6 = load float, ptr addrspace(1) %p2_6, align 4
  %x2_7 = load float, ptr addrspace(1) %p2_7, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %x0_6, float %a0_5)
  %a0_7 = call float @llvm.fma.f32(float %w7, float %x0_7, float %a0_6)
  %a1_6 = call float @llvm.fma.f32(float %w6, float %x1_6, float %a1_5)
  %a1_7 = call float @llvm.fma.f32(float %w7, float %x1_7, float %a1_6)
  %a2_6 = call float @llvm.fma.f32(float %w6, float %x2_6, float %a2_5)
  %a2_7 = call float @llvm.fma.f32(float %w7, float %x2_7, float %a2_6)

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %s0 = call float @p2_wave32_sum(float %a0_7)
  %s1 = call float @p2_wave32_sum(float %a1_7)
  %s2 = call float @p2_wave32_sum(float %a2_7)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %da = icmp ne i32 %add_flag, 0
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %v0s
  store float %fin0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %M64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %v1s
  store float %fin1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %M64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %v2s
  store float %fin2, ptr addrspace(1) %py2, align 4
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @ds41_gemm_q5k_grp_b3_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G,
    i32 %M_grp,
    i32 %K_grp,
    i32 %B,
    float %scale) #0 {
entry:
  %tid     = call i32 @llvm.amdgcn.workitem.id.x()
  %gid     = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave    = lshr i32 %tid, 5
  %lane    = and i32 %tid, 31
  %row0    = shl i32 %gid, 2
  %row_tot = add i32 %row0, %wave
  %M_tot   = mul i32 %G, %M_grp
  %ok      = icmp ult i32 %row_tot, %M_tot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %row_tot, %M_grp
  %grp64  = zext i32 %grp to i64
  %G64    = zext i32 %G to i64
  %K64    = zext i32 %K_grp to i64
  %Mtot64 = zext i32 %M_tot to i64
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row_tot to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64

  %xg_off = mul i64 %grp64, %K64
  %x0b    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xg_off
  %xst    = mul i64 %G64, %K64
  %b1c = icmp ugt i32 %B, 1
  %b2c = icmp ugt i32 %B, 2
  %xst2 = shl i64 %xst, 1
  %o1  = select i1 %b1c, i64 %xst,  i64 0
  %o2  = select i1 %b2c, i64 %xst2, i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o1
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o2
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @p2_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4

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
  %px0_0  = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k0_64
  %px1_0  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k0_64
  %px2_0  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k0_64

  ; g = 0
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
  %w0  = fsub float %w0a, %mm0
  %w1a = fmul float %dd1, %v1f
  %w1  = fsub float %w1a, %mm1
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 32
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 32
  %x0_0 = load float, ptr addrspace(1) %px0_0, align 4
  %x0_1 = load float, ptr addrspace(1) %p0_1,  align 4
  %x1_0 = load float, ptr addrspace(1) %px1_0, align 4
  %x1_1 = load float, ptr addrspace(1) %p1_1,  align 4
  %x2_0 = load float, ptr addrspace(1) %px2_0, align 4
  %x2_1 = load float, ptr addrspace(1) %p2_1,  align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)

  ; g = 1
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
  %w2  = fsub float %w2a, %mm2
  %w3a = fmul float %dd3, %v3f
  %w3  = fsub float %w3a, %mm3
  %p0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 64
  %p0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 96
  %p1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 64
  %p1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 96
  %p2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 64
  %p2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 96
  %x0_2 = load float, ptr addrspace(1) %p0_2, align 4
  %x0_3 = load float, ptr addrspace(1) %p0_3, align 4
  %x1_2 = load float, ptr addrspace(1) %p1_2, align 4
  %x1_3 = load float, ptr addrspace(1) %p1_3, align 4
  %x2_2 = load float, ptr addrspace(1) %p2_2, align 4
  %x2_3 = load float, ptr addrspace(1) %p2_3, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)

  ; g = 2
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
  %w4  = fsub float %w4a, %mm4
  %w5a = fmul float %dd5, %v5f
  %w5  = fsub float %w5a, %mm5
  %p0_4 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 128
  %p0_5 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 160
  %p1_4 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 128
  %p1_5 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 160
  %p2_4 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 128
  %p2_5 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 160
  %x0_4 = load float, ptr addrspace(1) %p0_4, align 4
  %x0_5 = load float, ptr addrspace(1) %p0_5, align 4
  %x1_4 = load float, ptr addrspace(1) %p1_4, align 4
  %x1_5 = load float, ptr addrspace(1) %p1_5, align 4
  %x2_4 = load float, ptr addrspace(1) %p2_4, align 4
  %x2_5 = load float, ptr addrspace(1) %p2_5, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %x0_4, float %a0_3)
  %a0_5 = call float @llvm.fma.f32(float %w5, float %x0_5, float %a0_4)
  %a1_4 = call float @llvm.fma.f32(float %w4, float %x1_4, float %a1_3)
  %a1_5 = call float @llvm.fma.f32(float %w5, float %x1_5, float %a1_4)
  %a2_4 = call float @llvm.fma.f32(float %w4, float %x2_4, float %a2_3)
  %a2_5 = call float @llvm.fma.f32(float %w5, float %x2_5, float %a2_4)

  ; g = 3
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
  %w6  = fsub float %w6a, %mm6
  %w7a = fmul float %dd7, %v7f
  %w7  = fsub float %w7a, %mm7
  %p0_6 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 192
  %p0_7 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 224
  %p1_6 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 192
  %p1_7 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 224
  %p2_6 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 192
  %p2_7 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 224
  %x0_6 = load float, ptr addrspace(1) %p0_6, align 4
  %x0_7 = load float, ptr addrspace(1) %p0_7, align 4
  %x1_6 = load float, ptr addrspace(1) %p1_6, align 4
  %x1_7 = load float, ptr addrspace(1) %p1_7, align 4
  %x2_6 = load float, ptr addrspace(1) %p2_6, align 4
  %x2_7 = load float, ptr addrspace(1) %p2_7, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %x0_6, float %a0_5)
  %a0_7 = call float @llvm.fma.f32(float %w7, float %x0_7, float %a0_6)
  %a1_6 = call float @llvm.fma.f32(float %w6, float %x1_6, float %a1_5)
  %a1_7 = call float @llvm.fma.f32(float %w7, float %x1_7, float %a1_6)
  %a2_6 = call float @llvm.fma.f32(float %w6, float %x2_6, float %a2_5)
  %a2_7 = call float @llvm.fma.f32(float %w7, float %x2_7, float %a2_6)

  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %s0 = call float @p2_wave32_sum(float %a0_7)
  %s1 = call float @p2_wave32_sum(float %a1_7)
  %s2 = call float @p2_wave32_sum(float %a2_7)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %v0s = fmul float %s0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %v0s, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit

st1:
  %v1s = fmul float %s1, %scale
  %r1o = add i64 %Mtot64, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r1o
  store float %v1s, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit

st2:
  %M2  = shl i64 %Mtot64, 1
  %v2s = fmul float %s2, %scale
  %r2o = add i64 %M2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %r2o
  store float %v2s, ptr addrspace(1) %py2, align 4
  br label %exit

exit:
  ret void
}


; ============================================================================
; 23. ds41_hc_pre_rmsnorm_w32 — Fused 4-Stream mHC Collapse + RMSNorm (WG=256)
;     Grid: B * 256 threads (1 WG = 8 Wave32s per token b in 0..B-1).
;     Eliminates k_hc_pre launch, GPU barrier, and s_cur memory round-trip!
; ============================================================================
define amdgpu_kernel void @ds41_hc_pre_rmsnorm_w32(
    ptr addrspace(1) noalias readonly %inpL,   ; [B, 4, D] f32
    ptr addrspace(1) noalias readonly %pre,    ; [B, 4] f32 (ignored if has_pre==0)
    ptr addrspace(1) noalias readonly %w,      ; [D] f32
    ptr addrspace(1) noalias %out,             ; [B, D] f32
    i32 %D,
    float %eps,
    i32 %has_pre) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %D64  = zext i32 %D to i64
  %D2   = shl i64 %D64, 1
  %D3   = add i64 %D2, %D64
  %D4   = shl i64 %D64, 2
  %ib_off = mul i64 %b64, %D4
  %s0_base = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %ib_off
  %s1_base = getelementptr inbounds float, ptr addrspace(1) %s0_base, i64 %D64
  %s2_base = getelementptr inbounds float, ptr addrspace(1) %s0_base, i64 %D2
  %s3_base = getelementptr inbounds float, ptr addrspace(1) %s0_base, i64 %D3
  %ob_off  = mul i64 %b64, %D64
  %out_b   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %ob_off

  %use_p = icmp ne i32 %has_pre, 0
  br i1 %use_p, label %ld_pre, label %def_pre

ld_pre:
  %pb_off = shl i64 %b64, 2
  %pp0 = getelementptr inbounds float, ptr addrspace(1) %pre, i64 %pb_off
  %pp1 = getelementptr inbounds float, ptr addrspace(1) %pp0, i64 1
  %pp2 = getelementptr inbounds float, ptr addrspace(1) %pp0, i64 2
  %pp3 = getelementptr inbounds float, ptr addrspace(1) %pp0, i64 3
  %lp0 = load float, ptr addrspace(1) %pp0, align 4
  %lp1 = load float, ptr addrspace(1) %pp1, align 4
  %lp2 = load float, ptr addrspace(1) %pp2, align 4
  %lp3 = load float, ptr addrspace(1) %pp3, align 4
  br label %prep

def_pre:
  br label %prep

prep:
  %p0 = phi float [ %lp0, %ld_pre ], [ 0.25, %def_pre ]
  %p1 = phi float [ %lp1, %ld_pre ], [ 0.25, %def_pre ]
  %p2 = phi float [ %lp2, %ld_pre ], [ 0.25, %def_pre ]
  %p3 = phi float [ %lp3, %ld_pre ], [ 0.25, %def_pre ]
  %p0_0 = insertelement <4 x float> poison, float %p0, i32 0
  %p0_1 = insertelement <4 x float> %p0_0,  float %p0, i32 1
  %p0_2 = insertelement <4 x float> %p0_1,  float %p0, i32 2
  %p0v  = insertelement <4 x float> %p0_2,  float %p0, i32 3
  %p1_0 = insertelement <4 x float> poison, float %p1, i32 0
  %p1_1 = insertelement <4 x float> %p1_0,  float %p1, i32 1
  %p1_2 = insertelement <4 x float> %p1_1,  float %p1, i32 2
  %p1v  = insertelement <4 x float> %p1_2,  float %p1, i32 3
  %p2_0 = insertelement <4 x float> poison, float %p2, i32 0
  %p2_1 = insertelement <4 x float> %p2_0,  float %p2, i32 1
  %p2_2 = insertelement <4 x float> %p2_1,  float %p2, i32 2
  %p2v  = insertelement <4 x float> %p2_2,  float %p2, i32 3
  %p3_0 = insertelement <4 x float> poison, float %p3, i32 0
  %p3_1 = insertelement <4 x float> %p3_0,  float %p3, i32 1
  %p3_2 = insertelement <4 x float> %p3_1,  float %p3, i32 2
  %p3v  = insertelement <4 x float> %p3_2,  float %p3, i32 3
  %tid4 = shl i32 %tid, 2
  %has0 = icmp ult i32 %tid4, %D
  br i1 %has0, label %p1_loop, label %wred

p1_loop:
  %i  = phi i32   [ %tid4, %prep ], [ %i_n, %p1_loop ]
  %ss = phi float [ 0.0, %prep ],   [ %ss3, %p1_loop ]
  %i64 = zext i32 %i to i64
  %q0 = getelementptr inbounds float, ptr addrspace(1) %s0_base, i64 %i64
  %q1 = getelementptr inbounds float, ptr addrspace(1) %s1_base, i64 %i64
  %q2 = getelementptr inbounds float, ptr addrspace(1) %s2_base, i64 %i64
  %q3 = getelementptr inbounds float, ptr addrspace(1) %s3_base, i64 %i64
  %v0 = load <4 x float>, ptr addrspace(1) %q0, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %q1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %q2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %q3, align 16
  %m0 = fmul <4 x float> %v0, %p0v
  %m1 = fmul <4 x float> %v1, %p1v
  %m2 = fmul <4 x float> %v2, %p2v
  %m3 = fmul <4 x float> %v3, %p3v
  %a01 = fadd <4 x float> %m0, %m1
  %a23 = fadd <4 x float> %m2, %m3
  %cv  = fadd <4 x float> %a01, %a23
  %po1 = getelementptr inbounds float, ptr addrspace(1) %out_b, i64 %i64
  store <4 x float> %cv, ptr addrspace(1) %po1, align 16
  %c0 = extractelement <4 x float> %cv, i32 0
  %c1 = extractelement <4 x float> %cv, i32 1
  %c2 = extractelement <4 x float> %cv, i32 2
  %c3 = extractelement <4 x float> %cv, i32 3
  %ss0 = call float @llvm.fma.f32(float %c0, float %c0, float %ss)
  %ss1 = call float @llvm.fma.f32(float %c1, float %c1, float %ss0)
  %ss2 = call float @llvm.fma.f32(float %c2, float %c2, float %ss1)
  %ss3 = call float @llvm.fma.f32(float %c3, float %c3, float %ss2)
  %i_n = add i32 %i, 1024
  %m   = icmp ult i32 %i_n, %D
  br i1 %m, label %p1_loop, label %wred

wred:
  %ss_f = phi float [ 0.0, %prep ], [ %ss3, %p1_loop ]
  %wss  = call float @p2_wave32_sum(float %ss_f)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_lds, label %sync

wr_lds:
  %pl = getelementptr inbounds [8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 %wave
  store float %wss, ptr addrspace(3) %pl, align 4
  br label %sync

sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %s0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 0), align 4
  %s1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 1), align 4
  %s2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 2), align 4
  %s3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 3), align 4
  %s4 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 4), align 4
  %s5 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 5), align 4
  %s6 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 6), align 4
  %s7 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @p2_lds_prn, i32 0, i32 7), align 4
  %sa = fadd float %s0, %s1
  %sb = fadd float %s2, %s3
  %sc = fadd float %s4, %s5
  %sd = fadd float %s6, %s7
  %s03 = fadd float %sa, %sb
  %s47 = fadd float %sc, %sd
  %tot = fadd float %s03, %s47
  %Df   = uitofp i32 %D to float
  %mean = fdiv float %tot, %Df
  %me   = fadd float %mean, %eps
  %rt   = call float @llvm.sqrt.f32(float %me)
  %inv  = fdiv float 1.0, %rt
  %iv0  = insertelement <4 x float> poison, float %inv, i32 0
  %iv1  = insertelement <4 x float> %iv0,   float %inv, i32 1
  %iv2  = insertelement <4 x float> %iv1,   float %inv, i32 2
  %invv = insertelement <4 x float> %iv2,   float %inv, i32 3
  br i1 %has0, label %p2_loop, label %exit

p2_loop:
  %j   = phi i32 [ %tid4, %sync ], [ %j_n, %p2_loop ]
  %j64 = zext i32 %j to i64
  %po2 = getelementptr inbounds float, ptr addrspace(1) %out_b, i64 %j64
  %pw2 = getelementptr inbounds float, ptr addrspace(1) %w,     i64 %j64
  %cv2 = load <4 x float>, ptr addrspace(1) %po2, align 16
  %wv2 = load <4 x float>, ptr addrspace(1) %pw2, align 16
  %scv = fmul <4 x float> %cv2, %invv
  %res = fmul <4 x float> %scv, %wv2
  store <4 x float> %res, ptr addrspace(1) %po2, align 16
  %j_n = add i32 %j, 1024
  %more2 = icmp ult i32 %j_n, %D
  br i1 %more2, label %p2_loop, label %exit

exit:
  ret void
}

; ============================================================================
; 24. ds41_comp_kv_blend_w32 — GPU Ratio-2 Compressed KV Softmax Blend (WG=256)
;     Eliminates 3 full GPU-CPU flush_sync stalls per 2 tokens on L8, L14, L20!
; ============================================================================
define amdgpu_kernel void @ds41_comp_kv_blend_w32(
    ptr addrspace(1) noalias readonly %pend_kv,
    ptr addrspace(1) noalias readonly %pend_sc,
    ptr addrspace(1) noalias readonly %cur_kv,
    ptr addrspace(1) noalias readonly %cur_sc,
    ptr addrspace(1) noalias %out_kv,
    i32 %D) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b   = shl i32 %gid, 8
  %i   = add i32 %b, %tid
  %ok  = icmp ult i32 %i, %D
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %i to i64
  %ppa = getelementptr inbounds float, ptr addrspace(1) %pend_kv, i64 %i64
  %psa = getelementptr inbounds float, ptr addrspace(1) %pend_sc, i64 %i64
  %ppb = getelementptr inbounds float, ptr addrspace(1) %cur_kv,  i64 %i64
  %psb = getelementptr inbounds float, ptr addrspace(1) %cur_sc,  i64 %i64
  %va  = load float, ptr addrspace(1) %ppa, align 4
  %sa  = load float, ptr addrspace(1) %psa, align 4
  %vb  = load float, ptr addrspace(1) %ppb, align 4
  %sb  = load float, ptr addrspace(1) %psb, align 4
  %mx  = call float @llvm.maxnum.f32(float %sa, float %sb)
  %da  = fsub float %sa, %mx
  %db  = fsub float %sb, %mx
  %da2 = fmul float %da, 0x3FF7154760000000
  %db2 = fmul float %db, 0x3FF7154760000000
  %ea  = call float @llvm.exp2.f32(float %da2)
  %eb  = call float @llvm.exp2.f32(float %db2)
  %den = fadd float %ea, %eb
  %wa  = fdiv float %ea, %den
  %wb  = fsub float 1.0, %wa
  %p0  = fmul float %wa, %va
  %out = call float @llvm.fma.f32(float %wb, float %vb, float %p0)
  %po  = getelementptr inbounds float, ptr addrspace(1) %out_kv, i64 %i64
  store float %out, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 25-26. ds41_gather_rows_w32 & ds41_scatter_add_rows_w32 (Chunked Prefill MoE)
;     Grid: ((D/4 + 255)/256)*256 * k_rows (1 WG_strip per row b in 0..k-1).
;     Copies up to 5 indexed rows between [N, D] chunk buffer and [5, D] staging!
; ============================================================================
define amdgpu_kernel void @ds41_gather_rows_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %D,
    i32 %k,
    i32 %i0, i32 %i1, i32 %i2, i32 %i3, i32 %i4) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %D4  = lshr i32 %D, 2
  %wgs_per_row = add i32 %D4, 255
  %wpr = lshr i32 %wgs_per_row, 8
  %b   = udiv i32 %gid, %wpr
  %okb = icmp ult i32 %b, %k
  br i1 %okb, label %work, label %exit

work:
  %wg_in = urem i32 %gid, %wpr
  %wgo   = shl i32 %wg_in, 8
  %vidx  = add i32 %wgo, %tid
  %okv   = icmp ult i32 %vidx, %D4
  br i1 %okv, label %copy, label %exit

copy:
  %c1 = icmp eq i32 %b, 1
  %c2 = icmp eq i32 %b, 2
  %c3 = icmp eq i32 %b, 3
  %c4 = icmp eq i32 %b, 4
  %s1 = select i1 %c1, i32 %i1, i32 %i0
  %s2 = select i1 %c2, i32 %i2, i32 %s1
  %s3 = select i1 %c3, i32 %i3, i32 %s2
  %sr = select i1 %c4, i32 %i4, i32 %s3
  %sr64 = zext i32 %sr to i64
  %b64  = zext i32 %b  to i64
  %D64  = zext i32 %D  to i64
  %el   = shl i32 %vidx, 2
  %el64 = zext i32 %el to i64
  %soff = mul i64 %sr64, %D64
  %doff = mul i64 %b64,  %D64
  %si   = add i64 %soff, %el64
  %di   = add i64 %doff, %el64
  %ps   = getelementptr inbounds float, ptr addrspace(1) %src, i64 %si
  %pd   = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %di
  %val  = load <4 x float>, ptr addrspace(1) %ps, align 16
  store <4 x float> %val, ptr addrspace(1) %pd, align 16
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @ds41_scatter_add_rows_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %D,
    i32 %k,
    i32 %i0, i32 %i1, i32 %i2, i32 %i3, i32 %i4) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %D4  = lshr i32 %D, 2
  %wgs_per_row = add i32 %D4, 255
  %wpr = lshr i32 %wgs_per_row, 8
  %b   = udiv i32 %gid, %wpr
  %okb = icmp ult i32 %b, %k
  br i1 %okb, label %work, label %exit

work:
  %wg_in = urem i32 %gid, %wpr
  %wgo   = shl i32 %wg_in, 8
  %vidx  = add i32 %wgo, %tid
  %okv   = icmp ult i32 %vidx, %D4
  br i1 %okv, label %copy, label %exit

copy:
  %c1 = icmp eq i32 %b, 1
  %c2 = icmp eq i32 %b, 2
  %c3 = icmp eq i32 %b, 3
  %c4 = icmp eq i32 %b, 4
  %s1 = select i1 %c1, i32 %i1, i32 %i0
  %s2 = select i1 %c2, i32 %i2, i32 %s1
  %s3 = select i1 %c3, i32 %i3, i32 %s2
  %dr = select i1 %c4, i32 %i4, i32 %s3
  %dr64 = zext i32 %dr to i64
  %b64  = zext i32 %b  to i64
  %D64  = zext i32 %D  to i64
  %el   = shl i32 %vidx, 2
  %el64 = zext i32 %el to i64
  %soff = mul i64 %b64,  %D64
  %doff = mul i64 %dr64, %D64
  %si   = add i64 %soff, %el64
  %di   = add i64 %doff, %el64
  %ps   = getelementptr inbounds float, ptr addrspace(1) %src, i64 %si
  %pd   = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %di
  %sv   = load <4 x float>, ptr addrspace(1) %ps, align 16
  %dv   = load <4 x float>, ptr addrspace(1) %pd, align 16
  %nv   = fadd <4 x float> %dv, %sv
  store <4 x float> %nv, ptr addrspace(1) %pd, align 16
  br label %exit

exit:
  ret void
}

; ds41_gemm_q5k_b16_w32 — Chunked Prefill B=1..16 Q5_K GEMM (1 weight read -> 16 tokens!)
define amdgpu_kernel void @ds41_gemm_q5k_b16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %B,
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
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64
  %x0b    = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %xst    = add i64 %K64, 0
  %b1c = icmp ugt i32 %B, 1
  %m1o = mul i64 %xst, 1
  %o1  = select i1 %b1c, i64 %m1o, i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o1
  %b2c = icmp ugt i32 %B, 2
  %m2o = mul i64 %xst, 2
  %o2  = select i1 %b2c, i64 %m2o, i64 0
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o2
  %b3c = icmp ugt i32 %B, 3
  %m3o = mul i64 %xst, 3
  %o3  = select i1 %b3c, i64 %m3o, i64 0
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o3
  %b4c = icmp ugt i32 %B, 4
  %m4o = mul i64 %xst, 4
  %o4  = select i1 %b4c, i64 %m4o, i64 0
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o4
  %b5c = icmp ugt i32 %B, 5
  %m5o = mul i64 %xst, 5
  %o5  = select i1 %b5c, i64 %m5o, i64 0
  %x5b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o5
  %b6c = icmp ugt i32 %B, 6
  %m6o = mul i64 %xst, 6
  %o6  = select i1 %b6c, i64 %m6o, i64 0
  %x6b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o6
  %b7c = icmp ugt i32 %B, 7
  %m7o = mul i64 %xst, 7
  %o7  = select i1 %b7c, i64 %m7o, i64 0
  %x7b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o7
  %b8c = icmp ugt i32 %B, 8
  %m8o = mul i64 %xst, 8
  %o8  = select i1 %b8c, i64 %m8o, i64 0
  %x8b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o8
  %b9c = icmp ugt i32 %B, 9
  %m9o = mul i64 %xst, 9
  %o9  = select i1 %b9c, i64 %m9o, i64 0
  %x9b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o9
  %b10c = icmp ugt i32 %B, 10
  %m10o = mul i64 %xst, 10
  %o10  = select i1 %b10c, i64 %m10o, i64 0
  %x10b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o10
  %b11c = icmp ugt i32 %B, 11
  %m11o = mul i64 %xst, 11
  %o11  = select i1 %b11c, i64 %m11o, i64 0
  %x11b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o11
  %b12c = icmp ugt i32 %B, 12
  %m12o = mul i64 %xst, 12
  %o12  = select i1 %b12c, i64 %m12o, i64 0
  %x12b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o12
  %b13c = icmp ugt i32 %B, 13
  %m13o = mul i64 %xst, 13
  %o13  = select i1 %b13c, i64 %m13o, i64 0
  %x13b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o13
  %b14c = icmp ugt i32 %B, 14
  %m14o = mul i64 %xst, 14
  %o14  = select i1 %b14c, i64 %m14o, i64 0
  %x14b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o14
  %b15c = icmp ugt i32 %B, 15
  %m15o = mul i64 %xst, 15
  %o15  = select i1 %b15c, i64 %m15o, i64 0
  %x15b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o15
  br label %loop

loop:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
  %a5 = phi float [ 0.0, %prep ], [ %a5_7, %loop ]
  %a6 = phi float [ 0.0, %prep ], [ %a6_7, %loop ]
  %a7 = phi float [ 0.0, %prep ], [ %a7_7, %loop ]
  %a8 = phi float [ 0.0, %prep ], [ %a8_7, %loop ]
  %a9 = phi float [ 0.0, %prep ], [ %a9_7, %loop ]
  %a10 = phi float [ 0.0, %prep ], [ %a10_7, %loop ]
  %a11 = phi float [ 0.0, %prep ], [ %a11_7, %loop ]
  %a12 = phi float [ 0.0, %prep ], [ %a12_7, %loop ]
  %a13 = phi float [ 0.0, %prep ], [ %a13_7, %loop ]
  %a14 = phi float [ 0.0, %prep ], [ %a14_7, %loop ]
  %a15 = phi float [ 0.0, %prep ], [ %a15_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @p2_load_u16_f16(ptr addrspace(1) %blk)
  %p_dm = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_u16_f16(ptr addrspace(1) %p_dm)
  %p_sc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %p_sc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %p_sc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0 = load i32, ptr addrspace(1) %p_sc0, align 1
  %sw1 = load i32, ptr addrspace(1) %p_sc1, align 1
  %sw2 = load i32, ptr addrspace(1) %p_sc2, align 1
  %p_qh = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %p_qh, i64 %lane64
  %qh8  = load i8, ptr addrspace(1) %pqh, align 1
  %qh32 = zext i8 %qh8 to i32
  %p_ql = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pql0 = getelementptr inbounds i8, ptr addrspace(1) %p_ql, i64 %lane64
  %ql0b = load i8, ptr addrspace(1) %pql0, align 1
  %ql0  = zext i8 %ql0b to i32
  %pql1 = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 32
  %ql1b = load i8, ptr addrspace(1) %pql1, align 1
  %ql1  = zext i8 %ql1b to i32
  %pql2 = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 64
  %ql2b = load i8, ptr addrspace(1) %pql2, align 1
  %ql2  = zext i8 %ql2b to i32
  %pql3 = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 96
  %ql3b = load i8, ptr addrspace(1) %pql3, align 1
  %ql3  = zext i8 %ql3b to i32

  %k_base = shl i32 %bi, 8
  %k_idx  = add i32 %k_base, %lane
  %k64    = zext i32 %k_idx to i64
  %sw0_8  = lshr i32 %sw0, 8
  %sw1_8  = lshr i32 %sw1, 8
  %sw0_16 = lshr i32 %sw0, 16
  %sw1_16 = lshr i32 %sw1, 16
  %sw0_24 = lshr i32 %sw0, 24
  %sw1_24 = lshr i32 %sw1, 24
  %sw2_8  = lshr i32 %sw2, 8
  %sw2_16 = lshr i32 %sw2, 16
  %sw2_24 = lshr i32 %sw2, 24
  %s0i = and i32 %sw0, 63
  %m0i = and i32 %sw1, 63
  %h0  = shl i32 %qh32, 4
  %h0m = and i32 %h0, 16
  %q0l = and i32 %ql0, 15
  %v0  = or i32 %q0l, %h0m
  %s0f = uitofp i32 %s0i to float
  %m0f = uitofp i32 %m0i to float
  %v0f = uitofp i32 %v0 to float
  %dd0 = fmul float %d, %s0f
  %mm0 = fmul float %dmin, %m0f
  %w0a = fmul float %dd0, %v0f
  %w0  = fsub float %w0a, %mm0
  %k_s0 = add i64 %k64, 0
  %p0_0 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s0
  %xv0_0 = load float, ptr addrspace(1) %p0_0, align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %xv0_0, float %a0)
  %p1_0 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s0
  %xv1_0 = load float, ptr addrspace(1) %p1_0, align 4
  %a1_0 = call float @llvm.fma.f32(float %w0, float %xv1_0, float %a1)
  %p2_0 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s0
  %xv2_0 = load float, ptr addrspace(1) %p2_0, align 4
  %a2_0 = call float @llvm.fma.f32(float %w0, float %xv2_0, float %a2)
  %p3_0 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s0
  %xv3_0 = load float, ptr addrspace(1) %p3_0, align 4
  %a3_0 = call float @llvm.fma.f32(float %w0, float %xv3_0, float %a3)
  %p4_0 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s0
  %xv4_0 = load float, ptr addrspace(1) %p4_0, align 4
  %a4_0 = call float @llvm.fma.f32(float %w0, float %xv4_0, float %a4)
  %p5_0 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s0
  %xv5_0 = load float, ptr addrspace(1) %p5_0, align 4
  %a5_0 = call float @llvm.fma.f32(float %w0, float %xv5_0, float %a5)
  %p6_0 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s0
  %xv6_0 = load float, ptr addrspace(1) %p6_0, align 4
  %a6_0 = call float @llvm.fma.f32(float %w0, float %xv6_0, float %a6)
  %p7_0 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s0
  %xv7_0 = load float, ptr addrspace(1) %p7_0, align 4
  %a7_0 = call float @llvm.fma.f32(float %w0, float %xv7_0, float %a7)
  %p8_0 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s0
  %xv8_0 = load float, ptr addrspace(1) %p8_0, align 4
  %a8_0 = call float @llvm.fma.f32(float %w0, float %xv8_0, float %a8)
  %p9_0 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s0
  %xv9_0 = load float, ptr addrspace(1) %p9_0, align 4
  %a9_0 = call float @llvm.fma.f32(float %w0, float %xv9_0, float %a9)
  %p10_0 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s0
  %xv10_0 = load float, ptr addrspace(1) %p10_0, align 4
  %a10_0 = call float @llvm.fma.f32(float %w0, float %xv10_0, float %a10)
  %p11_0 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s0
  %xv11_0 = load float, ptr addrspace(1) %p11_0, align 4
  %a11_0 = call float @llvm.fma.f32(float %w0, float %xv11_0, float %a11)
  %p12_0 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s0
  %xv12_0 = load float, ptr addrspace(1) %p12_0, align 4
  %a12_0 = call float @llvm.fma.f32(float %w0, float %xv12_0, float %a12)
  %p13_0 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s0
  %xv13_0 = load float, ptr addrspace(1) %p13_0, align 4
  %a13_0 = call float @llvm.fma.f32(float %w0, float %xv13_0, float %a13)
  %p14_0 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s0
  %xv14_0 = load float, ptr addrspace(1) %p14_0, align 4
  %a14_0 = call float @llvm.fma.f32(float %w0, float %xv14_0, float %a14)
  %p15_0 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s0
  %xv15_0 = load float, ptr addrspace(1) %p15_0, align 4
  %a15_0 = call float @llvm.fma.f32(float %w0, float %xv15_0, float %a15)
  %s1i = and i32 %sw0_8, 63
  %m1i = and i32 %sw1_8, 63
  %h1  = shl i32 %qh32, 3
  %h1m = and i32 %h1, 16
  %q0h = lshr i32 %ql0, 4
  %v1  = or i32 %q0h, %h1m
  %s1f = uitofp i32 %s1i to float
  %m1f = uitofp i32 %m1i to float
  %v1f = uitofp i32 %v1 to float
  %dd1 = fmul float %d, %s1f
  %mm1 = fmul float %dmin, %m1f
  %w1a = fmul float %dd1, %v1f
  %w1  = fsub float %w1a, %mm1
  %k_s1 = add i64 %k64, 32
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s1
  %xv0_1 = load float, ptr addrspace(1) %p0_1, align 4
  %a0_1 = call float @llvm.fma.f32(float %w1, float %xv0_1, float %a0_0)
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s1
  %xv1_1 = load float, ptr addrspace(1) %p1_1, align 4
  %a1_1 = call float @llvm.fma.f32(float %w1, float %xv1_1, float %a1_0)
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s1
  %xv2_1 = load float, ptr addrspace(1) %p2_1, align 4
  %a2_1 = call float @llvm.fma.f32(float %w1, float %xv2_1, float %a2_0)
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s1
  %xv3_1 = load float, ptr addrspace(1) %p3_1, align 4
  %a3_1 = call float @llvm.fma.f32(float %w1, float %xv3_1, float %a3_0)
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s1
  %xv4_1 = load float, ptr addrspace(1) %p4_1, align 4
  %a4_1 = call float @llvm.fma.f32(float %w1, float %xv4_1, float %a4_0)
  %p5_1 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s1
  %xv5_1 = load float, ptr addrspace(1) %p5_1, align 4
  %a5_1 = call float @llvm.fma.f32(float %w1, float %xv5_1, float %a5_0)
  %p6_1 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s1
  %xv6_1 = load float, ptr addrspace(1) %p6_1, align 4
  %a6_1 = call float @llvm.fma.f32(float %w1, float %xv6_1, float %a6_0)
  %p7_1 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s1
  %xv7_1 = load float, ptr addrspace(1) %p7_1, align 4
  %a7_1 = call float @llvm.fma.f32(float %w1, float %xv7_1, float %a7_0)
  %p8_1 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s1
  %xv8_1 = load float, ptr addrspace(1) %p8_1, align 4
  %a8_1 = call float @llvm.fma.f32(float %w1, float %xv8_1, float %a8_0)
  %p9_1 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s1
  %xv9_1 = load float, ptr addrspace(1) %p9_1, align 4
  %a9_1 = call float @llvm.fma.f32(float %w1, float %xv9_1, float %a9_0)
  %p10_1 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s1
  %xv10_1 = load float, ptr addrspace(1) %p10_1, align 4
  %a10_1 = call float @llvm.fma.f32(float %w1, float %xv10_1, float %a10_0)
  %p11_1 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s1
  %xv11_1 = load float, ptr addrspace(1) %p11_1, align 4
  %a11_1 = call float @llvm.fma.f32(float %w1, float %xv11_1, float %a11_0)
  %p12_1 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s1
  %xv12_1 = load float, ptr addrspace(1) %p12_1, align 4
  %a12_1 = call float @llvm.fma.f32(float %w1, float %xv12_1, float %a12_0)
  %p13_1 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s1
  %xv13_1 = load float, ptr addrspace(1) %p13_1, align 4
  %a13_1 = call float @llvm.fma.f32(float %w1, float %xv13_1, float %a13_0)
  %p14_1 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s1
  %xv14_1 = load float, ptr addrspace(1) %p14_1, align 4
  %a14_1 = call float @llvm.fma.f32(float %w1, float %xv14_1, float %a14_0)
  %p15_1 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s1
  %xv15_1 = load float, ptr addrspace(1) %p15_1, align 4
  %a15_1 = call float @llvm.fma.f32(float %w1, float %xv15_1, float %a15_0)
  %s2i = and i32 %sw0_16, 63
  %m2i = and i32 %sw1_16, 63
  %h2  = shl i32 %qh32, 2
  %h2m = and i32 %h2, 16
  %q1l = and i32 %ql1, 15
  %v2  = or i32 %q1l, %h2m
  %s2f = uitofp i32 %s2i to float
  %m2f = uitofp i32 %m2i to float
  %v2f = uitofp i32 %v2 to float
  %dd2 = fmul float %d, %s2f
  %mm2 = fmul float %dmin, %m2f
  %w2a = fmul float %dd2, %v2f
  %w2  = fsub float %w2a, %mm2
  %k_s2 = add i64 %k64, 64
  %p0_2 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s2
  %xv0_2 = load float, ptr addrspace(1) %p0_2, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %xv0_2, float %a0_1)
  %p1_2 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s2
  %xv1_2 = load float, ptr addrspace(1) %p1_2, align 4
  %a1_2 = call float @llvm.fma.f32(float %w2, float %xv1_2, float %a1_1)
  %p2_2 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s2
  %xv2_2 = load float, ptr addrspace(1) %p2_2, align 4
  %a2_2 = call float @llvm.fma.f32(float %w2, float %xv2_2, float %a2_1)
  %p3_2 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s2
  %xv3_2 = load float, ptr addrspace(1) %p3_2, align 4
  %a3_2 = call float @llvm.fma.f32(float %w2, float %xv3_2, float %a3_1)
  %p4_2 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s2
  %xv4_2 = load float, ptr addrspace(1) %p4_2, align 4
  %a4_2 = call float @llvm.fma.f32(float %w2, float %xv4_2, float %a4_1)
  %p5_2 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s2
  %xv5_2 = load float, ptr addrspace(1) %p5_2, align 4
  %a5_2 = call float @llvm.fma.f32(float %w2, float %xv5_2, float %a5_1)
  %p6_2 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s2
  %xv6_2 = load float, ptr addrspace(1) %p6_2, align 4
  %a6_2 = call float @llvm.fma.f32(float %w2, float %xv6_2, float %a6_1)
  %p7_2 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s2
  %xv7_2 = load float, ptr addrspace(1) %p7_2, align 4
  %a7_2 = call float @llvm.fma.f32(float %w2, float %xv7_2, float %a7_1)
  %p8_2 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s2
  %xv8_2 = load float, ptr addrspace(1) %p8_2, align 4
  %a8_2 = call float @llvm.fma.f32(float %w2, float %xv8_2, float %a8_1)
  %p9_2 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s2
  %xv9_2 = load float, ptr addrspace(1) %p9_2, align 4
  %a9_2 = call float @llvm.fma.f32(float %w2, float %xv9_2, float %a9_1)
  %p10_2 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s2
  %xv10_2 = load float, ptr addrspace(1) %p10_2, align 4
  %a10_2 = call float @llvm.fma.f32(float %w2, float %xv10_2, float %a10_1)
  %p11_2 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s2
  %xv11_2 = load float, ptr addrspace(1) %p11_2, align 4
  %a11_2 = call float @llvm.fma.f32(float %w2, float %xv11_2, float %a11_1)
  %p12_2 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s2
  %xv12_2 = load float, ptr addrspace(1) %p12_2, align 4
  %a12_2 = call float @llvm.fma.f32(float %w2, float %xv12_2, float %a12_1)
  %p13_2 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s2
  %xv13_2 = load float, ptr addrspace(1) %p13_2, align 4
  %a13_2 = call float @llvm.fma.f32(float %w2, float %xv13_2, float %a13_1)
  %p14_2 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s2
  %xv14_2 = load float, ptr addrspace(1) %p14_2, align 4
  %a14_2 = call float @llvm.fma.f32(float %w2, float %xv14_2, float %a14_1)
  %p15_2 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s2
  %xv15_2 = load float, ptr addrspace(1) %p15_2, align 4
  %a15_2 = call float @llvm.fma.f32(float %w2, float %xv15_2, float %a15_1)
  %s3i = and i32 %sw0_24, 63
  %m3i = and i32 %sw1_24, 63
  %h3  = shl i32 %qh32, 1
  %h3m = and i32 %h3, 16
  %q1h = lshr i32 %ql1, 4
  %v3  = or i32 %q1h, %h3m
  %s3f = uitofp i32 %s3i to float
  %m3f = uitofp i32 %m3i to float
  %v3f = uitofp i32 %v3 to float
  %dd3 = fmul float %d, %s3f
  %mm3 = fmul float %dmin, %m3f
  %w3a = fmul float %dd3, %v3f
  %w3  = fsub float %w3a, %mm3
  %k_s3 = add i64 %k64, 96
  %p0_3 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s3
  %xv0_3 = load float, ptr addrspace(1) %p0_3, align 4
  %a0_3 = call float @llvm.fma.f32(float %w3, float %xv0_3, float %a0_2)
  %p1_3 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s3
  %xv1_3 = load float, ptr addrspace(1) %p1_3, align 4
  %a1_3 = call float @llvm.fma.f32(float %w3, float %xv1_3, float %a1_2)
  %p2_3 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s3
  %xv2_3 = load float, ptr addrspace(1) %p2_3, align 4
  %a2_3 = call float @llvm.fma.f32(float %w3, float %xv2_3, float %a2_2)
  %p3_3 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s3
  %xv3_3 = load float, ptr addrspace(1) %p3_3, align 4
  %a3_3 = call float @llvm.fma.f32(float %w3, float %xv3_3, float %a3_2)
  %p4_3 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s3
  %xv4_3 = load float, ptr addrspace(1) %p4_3, align 4
  %a4_3 = call float @llvm.fma.f32(float %w3, float %xv4_3, float %a4_2)
  %p5_3 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s3
  %xv5_3 = load float, ptr addrspace(1) %p5_3, align 4
  %a5_3 = call float @llvm.fma.f32(float %w3, float %xv5_3, float %a5_2)
  %p6_3 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s3
  %xv6_3 = load float, ptr addrspace(1) %p6_3, align 4
  %a6_3 = call float @llvm.fma.f32(float %w3, float %xv6_3, float %a6_2)
  %p7_3 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s3
  %xv7_3 = load float, ptr addrspace(1) %p7_3, align 4
  %a7_3 = call float @llvm.fma.f32(float %w3, float %xv7_3, float %a7_2)
  %p8_3 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s3
  %xv8_3 = load float, ptr addrspace(1) %p8_3, align 4
  %a8_3 = call float @llvm.fma.f32(float %w3, float %xv8_3, float %a8_2)
  %p9_3 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s3
  %xv9_3 = load float, ptr addrspace(1) %p9_3, align 4
  %a9_3 = call float @llvm.fma.f32(float %w3, float %xv9_3, float %a9_2)
  %p10_3 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s3
  %xv10_3 = load float, ptr addrspace(1) %p10_3, align 4
  %a10_3 = call float @llvm.fma.f32(float %w3, float %xv10_3, float %a10_2)
  %p11_3 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s3
  %xv11_3 = load float, ptr addrspace(1) %p11_3, align 4
  %a11_3 = call float @llvm.fma.f32(float %w3, float %xv11_3, float %a11_2)
  %p12_3 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s3
  %xv12_3 = load float, ptr addrspace(1) %p12_3, align 4
  %a12_3 = call float @llvm.fma.f32(float %w3, float %xv12_3, float %a12_2)
  %p13_3 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s3
  %xv13_3 = load float, ptr addrspace(1) %p13_3, align 4
  %a13_3 = call float @llvm.fma.f32(float %w3, float %xv13_3, float %a13_2)
  %p14_3 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s3
  %xv14_3 = load float, ptr addrspace(1) %p14_3, align 4
  %a14_3 = call float @llvm.fma.f32(float %w3, float %xv14_3, float %a14_2)
  %p15_3 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s3
  %xv15_3 = load float, ptr addrspace(1) %p15_3, align 4
  %a15_3 = call float @llvm.fma.f32(float %w3, float %xv15_3, float %a15_2)
  %z4_lo = and i32 %sw2, 15
  %z4_hi = lshr i32 %sw2, 4
  %z4_h4 = and i32 %z4_hi, 15
  %s4_h  = lshr i32 %sw0, 2
  %s4_hm = and i32 %s4_h, 48
  %s4i   = or i32 %z4_lo, %s4_hm
  %m4_h  = lshr i32 %sw1, 2
  %m4_hm = and i32 %m4_h, 48
  %m4i   = or i32 %z4_h4, %m4_hm
  %h4m   = and i32 %qh32, 16
  %q2l   = and i32 %ql2, 15
  %v4    = or i32 %q2l, %h4m
  %s4f = uitofp i32 %s4i to float
  %m4f = uitofp i32 %m4i to float
  %v4f = uitofp i32 %v4 to float
  %dd4 = fmul float %d, %s4f
  %mm4 = fmul float %dmin, %m4f
  %w4a = fmul float %dd4, %v4f
  %w4  = fsub float %w4a, %mm4
  %k_s4 = add i64 %k64, 128
  %p0_4 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s4
  %xv0_4 = load float, ptr addrspace(1) %p0_4, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %xv0_4, float %a0_3)
  %p1_4 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s4
  %xv1_4 = load float, ptr addrspace(1) %p1_4, align 4
  %a1_4 = call float @llvm.fma.f32(float %w4, float %xv1_4, float %a1_3)
  %p2_4 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s4
  %xv2_4 = load float, ptr addrspace(1) %p2_4, align 4
  %a2_4 = call float @llvm.fma.f32(float %w4, float %xv2_4, float %a2_3)
  %p3_4 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s4
  %xv3_4 = load float, ptr addrspace(1) %p3_4, align 4
  %a3_4 = call float @llvm.fma.f32(float %w4, float %xv3_4, float %a3_3)
  %p4_4 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s4
  %xv4_4 = load float, ptr addrspace(1) %p4_4, align 4
  %a4_4 = call float @llvm.fma.f32(float %w4, float %xv4_4, float %a4_3)
  %p5_4 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s4
  %xv5_4 = load float, ptr addrspace(1) %p5_4, align 4
  %a5_4 = call float @llvm.fma.f32(float %w4, float %xv5_4, float %a5_3)
  %p6_4 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s4
  %xv6_4 = load float, ptr addrspace(1) %p6_4, align 4
  %a6_4 = call float @llvm.fma.f32(float %w4, float %xv6_4, float %a6_3)
  %p7_4 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s4
  %xv7_4 = load float, ptr addrspace(1) %p7_4, align 4
  %a7_4 = call float @llvm.fma.f32(float %w4, float %xv7_4, float %a7_3)
  %p8_4 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s4
  %xv8_4 = load float, ptr addrspace(1) %p8_4, align 4
  %a8_4 = call float @llvm.fma.f32(float %w4, float %xv8_4, float %a8_3)
  %p9_4 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s4
  %xv9_4 = load float, ptr addrspace(1) %p9_4, align 4
  %a9_4 = call float @llvm.fma.f32(float %w4, float %xv9_4, float %a9_3)
  %p10_4 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s4
  %xv10_4 = load float, ptr addrspace(1) %p10_4, align 4
  %a10_4 = call float @llvm.fma.f32(float %w4, float %xv10_4, float %a10_3)
  %p11_4 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s4
  %xv11_4 = load float, ptr addrspace(1) %p11_4, align 4
  %a11_4 = call float @llvm.fma.f32(float %w4, float %xv11_4, float %a11_3)
  %p12_4 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s4
  %xv12_4 = load float, ptr addrspace(1) %p12_4, align 4
  %a12_4 = call float @llvm.fma.f32(float %w4, float %xv12_4, float %a12_3)
  %p13_4 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s4
  %xv13_4 = load float, ptr addrspace(1) %p13_4, align 4
  %a13_4 = call float @llvm.fma.f32(float %w4, float %xv13_4, float %a13_3)
  %p14_4 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s4
  %xv14_4 = load float, ptr addrspace(1) %p14_4, align 4
  %a14_4 = call float @llvm.fma.f32(float %w4, float %xv14_4, float %a14_3)
  %p15_4 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s4
  %xv15_4 = load float, ptr addrspace(1) %p15_4, align 4
  %a15_4 = call float @llvm.fma.f32(float %w4, float %xv15_4, float %a15_3)
  %z5_lo = and i32 %sw2_8, 15
  %z5_hi = lshr i32 %sw2_8, 4
  %z5_h4 = and i32 %z5_hi, 15
  %s5_h  = lshr i32 %sw0_8, 2
  %s5_hm = and i32 %s5_h, 48
  %s5i   = or i32 %z5_lo, %s5_hm
  %m5_h  = lshr i32 %sw1_8, 2
  %m5_hm = and i32 %m5_h, 48
  %m5i   = or i32 %z5_h4, %m5_hm
  %h5    = lshr i32 %qh32, 1
  %h5m   = and i32 %h5, 16
  %q2h   = lshr i32 %ql2, 4
  %v5    = or i32 %q2h, %h5m
  %s5f = uitofp i32 %s5i to float
  %m5f = uitofp i32 %m5i to float
  %v5f = uitofp i32 %v5 to float
  %dd5 = fmul float %d, %s5f
  %mm5 = fmul float %dmin, %m5f
  %w5a = fmul float %dd5, %v5f
  %w5  = fsub float %w5a, %mm5
  %k_s5 = add i64 %k64, 160
  %p0_5 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s5
  %xv0_5 = load float, ptr addrspace(1) %p0_5, align 4
  %a0_5 = call float @llvm.fma.f32(float %w5, float %xv0_5, float %a0_4)
  %p1_5 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s5
  %xv1_5 = load float, ptr addrspace(1) %p1_5, align 4
  %a1_5 = call float @llvm.fma.f32(float %w5, float %xv1_5, float %a1_4)
  %p2_5 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s5
  %xv2_5 = load float, ptr addrspace(1) %p2_5, align 4
  %a2_5 = call float @llvm.fma.f32(float %w5, float %xv2_5, float %a2_4)
  %p3_5 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s5
  %xv3_5 = load float, ptr addrspace(1) %p3_5, align 4
  %a3_5 = call float @llvm.fma.f32(float %w5, float %xv3_5, float %a3_4)
  %p4_5 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s5
  %xv4_5 = load float, ptr addrspace(1) %p4_5, align 4
  %a4_5 = call float @llvm.fma.f32(float %w5, float %xv4_5, float %a4_4)
  %p5_5 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s5
  %xv5_5 = load float, ptr addrspace(1) %p5_5, align 4
  %a5_5 = call float @llvm.fma.f32(float %w5, float %xv5_5, float %a5_4)
  %p6_5 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s5
  %xv6_5 = load float, ptr addrspace(1) %p6_5, align 4
  %a6_5 = call float @llvm.fma.f32(float %w5, float %xv6_5, float %a6_4)
  %p7_5 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s5
  %xv7_5 = load float, ptr addrspace(1) %p7_5, align 4
  %a7_5 = call float @llvm.fma.f32(float %w5, float %xv7_5, float %a7_4)
  %p8_5 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s5
  %xv8_5 = load float, ptr addrspace(1) %p8_5, align 4
  %a8_5 = call float @llvm.fma.f32(float %w5, float %xv8_5, float %a8_4)
  %p9_5 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s5
  %xv9_5 = load float, ptr addrspace(1) %p9_5, align 4
  %a9_5 = call float @llvm.fma.f32(float %w5, float %xv9_5, float %a9_4)
  %p10_5 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s5
  %xv10_5 = load float, ptr addrspace(1) %p10_5, align 4
  %a10_5 = call float @llvm.fma.f32(float %w5, float %xv10_5, float %a10_4)
  %p11_5 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s5
  %xv11_5 = load float, ptr addrspace(1) %p11_5, align 4
  %a11_5 = call float @llvm.fma.f32(float %w5, float %xv11_5, float %a11_4)
  %p12_5 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s5
  %xv12_5 = load float, ptr addrspace(1) %p12_5, align 4
  %a12_5 = call float @llvm.fma.f32(float %w5, float %xv12_5, float %a12_4)
  %p13_5 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s5
  %xv13_5 = load float, ptr addrspace(1) %p13_5, align 4
  %a13_5 = call float @llvm.fma.f32(float %w5, float %xv13_5, float %a13_4)
  %p14_5 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s5
  %xv14_5 = load float, ptr addrspace(1) %p14_5, align 4
  %a14_5 = call float @llvm.fma.f32(float %w5, float %xv14_5, float %a14_4)
  %p15_5 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s5
  %xv15_5 = load float, ptr addrspace(1) %p15_5, align 4
  %a15_5 = call float @llvm.fma.f32(float %w5, float %xv15_5, float %a15_4)
  %z6_lo = and i32 %sw2_16, 15
  %z6_hi = lshr i32 %sw2_16, 4
  %z6_h4 = and i32 %z6_hi, 15
  %s6_h  = lshr i32 %sw0_16, 2
  %s6_hm = and i32 %s6_h, 48
  %s6i   = or i32 %z6_lo, %s6_hm
  %m6_h  = lshr i32 %sw1_16, 2
  %m6_hm = and i32 %m6_h, 48
  %m6i   = or i32 %z6_h4, %m6_hm
  %h6    = lshr i32 %qh32, 2
  %h6m   = and i32 %h6, 16
  %q3l   = and i32 %ql3, 15
  %v6    = or i32 %q3l, %h6m
  %s6f = uitofp i32 %s6i to float
  %m6f = uitofp i32 %m6i to float
  %v6f = uitofp i32 %v6 to float
  %dd6 = fmul float %d, %s6f
  %mm6 = fmul float %dmin, %m6f
  %w6a = fmul float %dd6, %v6f
  %w6  = fsub float %w6a, %mm6
  %k_s6 = add i64 %k64, 192
  %p0_6 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s6
  %xv0_6 = load float, ptr addrspace(1) %p0_6, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %xv0_6, float %a0_5)
  %p1_6 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s6
  %xv1_6 = load float, ptr addrspace(1) %p1_6, align 4
  %a1_6 = call float @llvm.fma.f32(float %w6, float %xv1_6, float %a1_5)
  %p2_6 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s6
  %xv2_6 = load float, ptr addrspace(1) %p2_6, align 4
  %a2_6 = call float @llvm.fma.f32(float %w6, float %xv2_6, float %a2_5)
  %p3_6 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s6
  %xv3_6 = load float, ptr addrspace(1) %p3_6, align 4
  %a3_6 = call float @llvm.fma.f32(float %w6, float %xv3_6, float %a3_5)
  %p4_6 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s6
  %xv4_6 = load float, ptr addrspace(1) %p4_6, align 4
  %a4_6 = call float @llvm.fma.f32(float %w6, float %xv4_6, float %a4_5)
  %p5_6 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s6
  %xv5_6 = load float, ptr addrspace(1) %p5_6, align 4
  %a5_6 = call float @llvm.fma.f32(float %w6, float %xv5_6, float %a5_5)
  %p6_6 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s6
  %xv6_6 = load float, ptr addrspace(1) %p6_6, align 4
  %a6_6 = call float @llvm.fma.f32(float %w6, float %xv6_6, float %a6_5)
  %p7_6 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s6
  %xv7_6 = load float, ptr addrspace(1) %p7_6, align 4
  %a7_6 = call float @llvm.fma.f32(float %w6, float %xv7_6, float %a7_5)
  %p8_6 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s6
  %xv8_6 = load float, ptr addrspace(1) %p8_6, align 4
  %a8_6 = call float @llvm.fma.f32(float %w6, float %xv8_6, float %a8_5)
  %p9_6 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s6
  %xv9_6 = load float, ptr addrspace(1) %p9_6, align 4
  %a9_6 = call float @llvm.fma.f32(float %w6, float %xv9_6, float %a9_5)
  %p10_6 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s6
  %xv10_6 = load float, ptr addrspace(1) %p10_6, align 4
  %a10_6 = call float @llvm.fma.f32(float %w6, float %xv10_6, float %a10_5)
  %p11_6 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s6
  %xv11_6 = load float, ptr addrspace(1) %p11_6, align 4
  %a11_6 = call float @llvm.fma.f32(float %w6, float %xv11_6, float %a11_5)
  %p12_6 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s6
  %xv12_6 = load float, ptr addrspace(1) %p12_6, align 4
  %a12_6 = call float @llvm.fma.f32(float %w6, float %xv12_6, float %a12_5)
  %p13_6 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s6
  %xv13_6 = load float, ptr addrspace(1) %p13_6, align 4
  %a13_6 = call float @llvm.fma.f32(float %w6, float %xv13_6, float %a13_5)
  %p14_6 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s6
  %xv14_6 = load float, ptr addrspace(1) %p14_6, align 4
  %a14_6 = call float @llvm.fma.f32(float %w6, float %xv14_6, float %a14_5)
  %p15_6 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s6
  %xv15_6 = load float, ptr addrspace(1) %p15_6, align 4
  %a15_6 = call float @llvm.fma.f32(float %w6, float %xv15_6, float %a15_5)
  %z7_lo = and i32 %sw2_24, 15
  %z7_hi = lshr i32 %sw2_24, 4
  %z7_h4 = and i32 %z7_hi, 15
  %s7_h  = lshr i32 %sw0_24, 2
  %s7_hm = and i32 %s7_h, 48
  %s7i   = or i32 %z7_lo, %s7_hm
  %m7_h  = lshr i32 %sw1_24, 2
  %m7_hm = and i32 %m7_h, 48
  %m7i   = or i32 %z7_h4, %m7_hm
  %h7    = lshr i32 %qh32, 3
  %h7m   = and i32 %h7, 16
  %q3h   = lshr i32 %ql3, 4
  %v7    = or i32 %q3h, %h7m
  %s7f = uitofp i32 %s7i to float
  %m7f = uitofp i32 %m7i to float
  %v7f = uitofp i32 %v7 to float
  %dd7 = fmul float %d, %s7f
  %mm7 = fmul float %dmin, %m7f
  %w7a = fmul float %dd7, %v7f
  %w7  = fsub float %w7a, %mm7
  %k_s7 = add i64 %k64, 224
  %p0_7 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s7
  %xv0_7 = load float, ptr addrspace(1) %p0_7, align 4
  %a0_7 = call float @llvm.fma.f32(float %w7, float %xv0_7, float %a0_6)
  %p1_7 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s7
  %xv1_7 = load float, ptr addrspace(1) %p1_7, align 4
  %a1_7 = call float @llvm.fma.f32(float %w7, float %xv1_7, float %a1_6)
  %p2_7 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s7
  %xv2_7 = load float, ptr addrspace(1) %p2_7, align 4
  %a2_7 = call float @llvm.fma.f32(float %w7, float %xv2_7, float %a2_6)
  %p3_7 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s7
  %xv3_7 = load float, ptr addrspace(1) %p3_7, align 4
  %a3_7 = call float @llvm.fma.f32(float %w7, float %xv3_7, float %a3_6)
  %p4_7 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s7
  %xv4_7 = load float, ptr addrspace(1) %p4_7, align 4
  %a4_7 = call float @llvm.fma.f32(float %w7, float %xv4_7, float %a4_6)
  %p5_7 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s7
  %xv5_7 = load float, ptr addrspace(1) %p5_7, align 4
  %a5_7 = call float @llvm.fma.f32(float %w7, float %xv5_7, float %a5_6)
  %p6_7 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s7
  %xv6_7 = load float, ptr addrspace(1) %p6_7, align 4
  %a6_7 = call float @llvm.fma.f32(float %w7, float %xv6_7, float %a6_6)
  %p7_7 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s7
  %xv7_7 = load float, ptr addrspace(1) %p7_7, align 4
  %a7_7 = call float @llvm.fma.f32(float %w7, float %xv7_7, float %a7_6)
  %p8_7 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s7
  %xv8_7 = load float, ptr addrspace(1) %p8_7, align 4
  %a8_7 = call float @llvm.fma.f32(float %w7, float %xv8_7, float %a8_6)
  %p9_7 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s7
  %xv9_7 = load float, ptr addrspace(1) %p9_7, align 4
  %a9_7 = call float @llvm.fma.f32(float %w7, float %xv9_7, float %a9_6)
  %p10_7 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s7
  %xv10_7 = load float, ptr addrspace(1) %p10_7, align 4
  %a10_7 = call float @llvm.fma.f32(float %w7, float %xv10_7, float %a10_6)
  %p11_7 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s7
  %xv11_7 = load float, ptr addrspace(1) %p11_7, align 4
  %a11_7 = call float @llvm.fma.f32(float %w7, float %xv11_7, float %a11_6)
  %p12_7 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s7
  %xv12_7 = load float, ptr addrspace(1) %p12_7, align 4
  %a12_7 = call float @llvm.fma.f32(float %w7, float %xv12_7, float %a12_6)
  %p13_7 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s7
  %xv13_7 = load float, ptr addrspace(1) %p13_7, align 4
  %a13_7 = call float @llvm.fma.f32(float %w7, float %xv13_7, float %a13_6)
  %p14_7 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s7
  %xv14_7 = load float, ptr addrspace(1) %p14_7, align 4
  %a14_7 = call float @llvm.fma.f32(float %w7, float %xv14_7, float %a14_6)
  %p15_7 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s7
  %xv15_7 = load float, ptr addrspace(1) %p15_7, align 4
  %a15_7 = call float @llvm.fma.f32(float %w7, float %xv15_7, float %a15_6)
  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %sum0 = call float @p2_wave32_sum(float %a0_7)
  %sum1 = call float @p2_wave32_sum(float %a1_7)
  %sum2 = call float @p2_wave32_sum(float %a2_7)
  %sum3 = call float @p2_wave32_sum(float %a3_7)
  %sum4 = call float @p2_wave32_sum(float %a4_7)
  %sum5 = call float @p2_wave32_sum(float %a5_7)
  %sum6 = call float @p2_wave32_sum(float %a6_7)
  %sum7 = call float @p2_wave32_sum(float %a7_7)
  %sum8 = call float @p2_wave32_sum(float %a8_7)
  %sum9 = call float @p2_wave32_sum(float %a9_7)
  %sum10 = call float @p2_wave32_sum(float %a10_7)
  %sum11 = call float @p2_wave32_sum(float %a11_7)
  %sum12 = call float @p2_wave32_sum(float %a12_7)
  %sum13 = call float @p2_wave32_sum(float %a13_7)
  %sum14 = call float @p2_wave32_sum(float %a14_7)
  %sum15 = call float @p2_wave32_sum(float %a15_7)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %da = icmp ne i32 %add_flag, 0
  %vs0 = fmul float %sum0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %vs0
  store float %fin0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit
st1:
  %vs1 = fmul float %sum1, %scale
  %bm1 = mul i64 %M64, 1
  %ro1 = add i64 %bm1, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro1
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %vs1
  store float %fin1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit
st2:
  %vs2 = fmul float %sum2, %scale
  %bm2 = mul i64 %M64, 2
  %ro2 = add i64 %bm2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro2
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %vs2
  store float %fin2, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit
st3:
  %vs3 = fmul float %sum3, %scale
  %bm3 = mul i64 %M64, 3
  %ro3 = add i64 %bm3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro3
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %vs3
  store float %fin3, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit
st4:
  %vs4 = fmul float %sum4, %scale
  %bm4 = mul i64 %M64, 4
  %ro4 = add i64 %bm4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro4
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %vs4
  store float %fin4, ptr addrspace(1) %py4, align 4
  br i1 %b5c, label %st5, label %exit
st5:
  %vs5 = fmul float %sum5, %scale
  %bm5 = mul i64 %M64, 5
  %ro5 = add i64 %bm5, %row64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro5
  %old5 = load float, ptr addrspace(1) %py5, align 4
  %out5 = select i1 %da, float %old5, float 0.0
  %fin5 = fadd float %out5, %vs5
  store float %fin5, ptr addrspace(1) %py5, align 4
  br i1 %b6c, label %st6, label %exit
st6:
  %vs6 = fmul float %sum6, %scale
  %bm6 = mul i64 %M64, 6
  %ro6 = add i64 %bm6, %row64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro6
  %old6 = load float, ptr addrspace(1) %py6, align 4
  %out6 = select i1 %da, float %old6, float 0.0
  %fin6 = fadd float %out6, %vs6
  store float %fin6, ptr addrspace(1) %py6, align 4
  br i1 %b7c, label %st7, label %exit
st7:
  %vs7 = fmul float %sum7, %scale
  %bm7 = mul i64 %M64, 7
  %ro7 = add i64 %bm7, %row64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro7
  %old7 = load float, ptr addrspace(1) %py7, align 4
  %out7 = select i1 %da, float %old7, float 0.0
  %fin7 = fadd float %out7, %vs7
  store float %fin7, ptr addrspace(1) %py7, align 4
  br i1 %b8c, label %st8, label %exit
st8:
  %vs8 = fmul float %sum8, %scale
  %bm8 = mul i64 %M64, 8
  %ro8 = add i64 %bm8, %row64
  %py8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro8
  %old8 = load float, ptr addrspace(1) %py8, align 4
  %out8 = select i1 %da, float %old8, float 0.0
  %fin8 = fadd float %out8, %vs8
  store float %fin8, ptr addrspace(1) %py8, align 4
  br i1 %b9c, label %st9, label %exit
st9:
  %vs9 = fmul float %sum9, %scale
  %bm9 = mul i64 %M64, 9
  %ro9 = add i64 %bm9, %row64
  %py9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro9
  %old9 = load float, ptr addrspace(1) %py9, align 4
  %out9 = select i1 %da, float %old9, float 0.0
  %fin9 = fadd float %out9, %vs9
  store float %fin9, ptr addrspace(1) %py9, align 4
  br i1 %b10c, label %st10, label %exit
st10:
  %vs10 = fmul float %sum10, %scale
  %bm10 = mul i64 %M64, 10
  %ro10 = add i64 %bm10, %row64
  %py10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro10
  %old10 = load float, ptr addrspace(1) %py10, align 4
  %out10 = select i1 %da, float %old10, float 0.0
  %fin10 = fadd float %out10, %vs10
  store float %fin10, ptr addrspace(1) %py10, align 4
  br i1 %b11c, label %st11, label %exit
st11:
  %vs11 = fmul float %sum11, %scale
  %bm11 = mul i64 %M64, 11
  %ro11 = add i64 %bm11, %row64
  %py11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro11
  %old11 = load float, ptr addrspace(1) %py11, align 4
  %out11 = select i1 %da, float %old11, float 0.0
  %fin11 = fadd float %out11, %vs11
  store float %fin11, ptr addrspace(1) %py11, align 4
  br i1 %b12c, label %st12, label %exit
st12:
  %vs12 = fmul float %sum12, %scale
  %bm12 = mul i64 %M64, 12
  %ro12 = add i64 %bm12, %row64
  %py12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro12
  %old12 = load float, ptr addrspace(1) %py12, align 4
  %out12 = select i1 %da, float %old12, float 0.0
  %fin12 = fadd float %out12, %vs12
  store float %fin12, ptr addrspace(1) %py12, align 4
  br i1 %b13c, label %st13, label %exit
st13:
  %vs13 = fmul float %sum13, %scale
  %bm13 = mul i64 %M64, 13
  %ro13 = add i64 %bm13, %row64
  %py13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro13
  %old13 = load float, ptr addrspace(1) %py13, align 4
  %out13 = select i1 %da, float %old13, float 0.0
  %fin13 = fadd float %out13, %vs13
  store float %fin13, ptr addrspace(1) %py13, align 4
  br i1 %b14c, label %st14, label %exit
st14:
  %vs14 = fmul float %sum14, %scale
  %bm14 = mul i64 %M64, 14
  %ro14 = add i64 %bm14, %row64
  %py14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro14
  %old14 = load float, ptr addrspace(1) %py14, align 4
  %out14 = select i1 %da, float %old14, float 0.0
  %fin14 = fadd float %out14, %vs14
  store float %fin14, ptr addrspace(1) %py14, align 4
  br i1 %b15c, label %st15, label %exit
st15:
  %vs15 = fmul float %sum15, %scale
  %bm15 = mul i64 %M64, 15
  %ro15 = add i64 %bm15, %row64
  %py15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro15
  %old15 = load float, ptr addrspace(1) %py15, align 4
  %out15 = select i1 %da, float %old15, float 0.0
  %fin15 = fadd float %out15, %vs15
  store float %fin15, ptr addrspace(1) %py15, align 4
  br label %exit

exit:
  ret void
}

; ds41_gemm_q5k_grp_b16_w32 — Chunked Prefill B=1..16 Q5_K GEMM (1 weight read -> 16 tokens!)
define amdgpu_kernel void @ds41_gemm_q5k_grp_b16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G,
    i32 %M_grp,
    i32 %K_grp,
    i32 %B,
    float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %M_tot = mul i32 %G, %M_grp
  %ok   = icmp ult i32 %row, %M_tot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %row, %M_grp
  %grp64  = zext i32 %grp to i64
  %G64    = zext i32 %G to i64
  %K64    = zext i32 %K_grp to i64
  %M64    = zext i32 %M_tot to i64
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 176
  %w_row  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_row
  %lane64 = zext i32 %lane to i64
  %xg_off = mul i64 %grp64, %K64
  %x0b    = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xg_off
  %xst    = mul i64 %G64, %K64
  %b1c = icmp ugt i32 %B, 1
  %m1o = mul i64 %xst, 1
  %o1  = select i1 %b1c, i64 %m1o, i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o1
  %b2c = icmp ugt i32 %B, 2
  %m2o = mul i64 %xst, 2
  %o2  = select i1 %b2c, i64 %m2o, i64 0
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o2
  %b3c = icmp ugt i32 %B, 3
  %m3o = mul i64 %xst, 3
  %o3  = select i1 %b3c, i64 %m3o, i64 0
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o3
  %b4c = icmp ugt i32 %B, 4
  %m4o = mul i64 %xst, 4
  %o4  = select i1 %b4c, i64 %m4o, i64 0
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o4
  %b5c = icmp ugt i32 %B, 5
  %m5o = mul i64 %xst, 5
  %o5  = select i1 %b5c, i64 %m5o, i64 0
  %x5b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o5
  %b6c = icmp ugt i32 %B, 6
  %m6o = mul i64 %xst, 6
  %o6  = select i1 %b6c, i64 %m6o, i64 0
  %x6b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o6
  %b7c = icmp ugt i32 %B, 7
  %m7o = mul i64 %xst, 7
  %o7  = select i1 %b7c, i64 %m7o, i64 0
  %x7b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o7
  %b8c = icmp ugt i32 %B, 8
  %m8o = mul i64 %xst, 8
  %o8  = select i1 %b8c, i64 %m8o, i64 0
  %x8b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o8
  %b9c = icmp ugt i32 %B, 9
  %m9o = mul i64 %xst, 9
  %o9  = select i1 %b9c, i64 %m9o, i64 0
  %x9b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o9
  %b10c = icmp ugt i32 %B, 10
  %m10o = mul i64 %xst, 10
  %o10  = select i1 %b10c, i64 %m10o, i64 0
  %x10b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o10
  %b11c = icmp ugt i32 %B, 11
  %m11o = mul i64 %xst, 11
  %o11  = select i1 %b11c, i64 %m11o, i64 0
  %x11b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o11
  %b12c = icmp ugt i32 %B, 12
  %m12o = mul i64 %xst, 12
  %o12  = select i1 %b12c, i64 %m12o, i64 0
  %x12b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o12
  %b13c = icmp ugt i32 %B, 13
  %m13o = mul i64 %xst, 13
  %o13  = select i1 %b13c, i64 %m13o, i64 0
  %x13b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o13
  %b14c = icmp ugt i32 %B, 14
  %m14o = mul i64 %xst, 14
  %o14  = select i1 %b14c, i64 %m14o, i64 0
  %x14b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o14
  %b15c = icmp ugt i32 %B, 15
  %m15o = mul i64 %xst, 15
  %o15  = select i1 %b15c, i64 %m15o, i64 0
  %x15b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o15
  br label %loop

loop:
  %bi = phi i32   [ 0, %prep ],   [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_7, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_7, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_7, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_7, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_7, %loop ]
  %a5 = phi float [ 0.0, %prep ], [ %a5_7, %loop ]
  %a6 = phi float [ 0.0, %prep ], [ %a6_7, %loop ]
  %a7 = phi float [ 0.0, %prep ], [ %a7_7, %loop ]
  %a8 = phi float [ 0.0, %prep ], [ %a8_7, %loop ]
  %a9 = phi float [ 0.0, %prep ], [ %a9_7, %loop ]
  %a10 = phi float [ 0.0, %prep ], [ %a10_7, %loop ]
  %a11 = phi float [ 0.0, %prep ], [ %a11_7, %loop ]
  %a12 = phi float [ 0.0, %prep ], [ %a12_7, %loop ]
  %a13 = phi float [ 0.0, %prep ], [ %a13_7, %loop ]
  %a14 = phi float [ 0.0, %prep ], [ %a14_7, %loop ]
  %a15 = phi float [ 0.0, %prep ], [ %a15_7, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @p2_load_u16_f16(ptr addrspace(1) %blk)
  %p_dm = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @p2_load_u16_f16(ptr addrspace(1) %p_dm)
  %p_sc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %p_sc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %p_sc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0 = load i32, ptr addrspace(1) %p_sc0, align 1
  %sw1 = load i32, ptr addrspace(1) %p_sc1, align 1
  %sw2 = load i32, ptr addrspace(1) %p_sc2, align 1
  %p_qh = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %p_qh, i64 %lane64
  %qh8  = load i8, ptr addrspace(1) %pqh, align 1
  %qh32 = zext i8 %qh8 to i32
  %p_ql = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pql0 = getelementptr inbounds i8, ptr addrspace(1) %p_ql, i64 %lane64
  %ql0b = load i8, ptr addrspace(1) %pql0, align 1
  %ql0  = zext i8 %ql0b to i32
  %pql1 = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 32
  %ql1b = load i8, ptr addrspace(1) %pql1, align 1
  %ql1  = zext i8 %ql1b to i32
  %pql2 = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 64
  %ql2b = load i8, ptr addrspace(1) %pql2, align 1
  %ql2  = zext i8 %ql2b to i32
  %pql3 = getelementptr inbounds i8, ptr addrspace(1) %pql0, i64 96
  %ql3b = load i8, ptr addrspace(1) %pql3, align 1
  %ql3  = zext i8 %ql3b to i32

  %k_base = shl i32 %bi, 8
  %k_idx  = add i32 %k_base, %lane
  %k64    = zext i32 %k_idx to i64
  %sw0_8  = lshr i32 %sw0, 8
  %sw1_8  = lshr i32 %sw1, 8
  %sw0_16 = lshr i32 %sw0, 16
  %sw1_16 = lshr i32 %sw1, 16
  %sw0_24 = lshr i32 %sw0, 24
  %sw1_24 = lshr i32 %sw1, 24
  %sw2_8  = lshr i32 %sw2, 8
  %sw2_16 = lshr i32 %sw2, 16
  %sw2_24 = lshr i32 %sw2, 24
  %s0i = and i32 %sw0, 63
  %m0i = and i32 %sw1, 63
  %h0  = shl i32 %qh32, 4
  %h0m = and i32 %h0, 16
  %q0l = and i32 %ql0, 15
  %v0  = or i32 %q0l, %h0m
  %s0f = uitofp i32 %s0i to float
  %m0f = uitofp i32 %m0i to float
  %v0f = uitofp i32 %v0 to float
  %dd0 = fmul float %d, %s0f
  %mm0 = fmul float %dmin, %m0f
  %w0a = fmul float %dd0, %v0f
  %w0  = fsub float %w0a, %mm0
  %k_s0 = add i64 %k64, 0
  %p0_0 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s0
  %xv0_0 = load float, ptr addrspace(1) %p0_0, align 4
  %a0_0 = call float @llvm.fma.f32(float %w0, float %xv0_0, float %a0)
  %p1_0 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s0
  %xv1_0 = load float, ptr addrspace(1) %p1_0, align 4
  %a1_0 = call float @llvm.fma.f32(float %w0, float %xv1_0, float %a1)
  %p2_0 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s0
  %xv2_0 = load float, ptr addrspace(1) %p2_0, align 4
  %a2_0 = call float @llvm.fma.f32(float %w0, float %xv2_0, float %a2)
  %p3_0 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s0
  %xv3_0 = load float, ptr addrspace(1) %p3_0, align 4
  %a3_0 = call float @llvm.fma.f32(float %w0, float %xv3_0, float %a3)
  %p4_0 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s0
  %xv4_0 = load float, ptr addrspace(1) %p4_0, align 4
  %a4_0 = call float @llvm.fma.f32(float %w0, float %xv4_0, float %a4)
  %p5_0 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s0
  %xv5_0 = load float, ptr addrspace(1) %p5_0, align 4
  %a5_0 = call float @llvm.fma.f32(float %w0, float %xv5_0, float %a5)
  %p6_0 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s0
  %xv6_0 = load float, ptr addrspace(1) %p6_0, align 4
  %a6_0 = call float @llvm.fma.f32(float %w0, float %xv6_0, float %a6)
  %p7_0 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s0
  %xv7_0 = load float, ptr addrspace(1) %p7_0, align 4
  %a7_0 = call float @llvm.fma.f32(float %w0, float %xv7_0, float %a7)
  %p8_0 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s0
  %xv8_0 = load float, ptr addrspace(1) %p8_0, align 4
  %a8_0 = call float @llvm.fma.f32(float %w0, float %xv8_0, float %a8)
  %p9_0 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s0
  %xv9_0 = load float, ptr addrspace(1) %p9_0, align 4
  %a9_0 = call float @llvm.fma.f32(float %w0, float %xv9_0, float %a9)
  %p10_0 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s0
  %xv10_0 = load float, ptr addrspace(1) %p10_0, align 4
  %a10_0 = call float @llvm.fma.f32(float %w0, float %xv10_0, float %a10)
  %p11_0 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s0
  %xv11_0 = load float, ptr addrspace(1) %p11_0, align 4
  %a11_0 = call float @llvm.fma.f32(float %w0, float %xv11_0, float %a11)
  %p12_0 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s0
  %xv12_0 = load float, ptr addrspace(1) %p12_0, align 4
  %a12_0 = call float @llvm.fma.f32(float %w0, float %xv12_0, float %a12)
  %p13_0 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s0
  %xv13_0 = load float, ptr addrspace(1) %p13_0, align 4
  %a13_0 = call float @llvm.fma.f32(float %w0, float %xv13_0, float %a13)
  %p14_0 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s0
  %xv14_0 = load float, ptr addrspace(1) %p14_0, align 4
  %a14_0 = call float @llvm.fma.f32(float %w0, float %xv14_0, float %a14)
  %p15_0 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s0
  %xv15_0 = load float, ptr addrspace(1) %p15_0, align 4
  %a15_0 = call float @llvm.fma.f32(float %w0, float %xv15_0, float %a15)
  %s1i = and i32 %sw0_8, 63
  %m1i = and i32 %sw1_8, 63
  %h1  = shl i32 %qh32, 3
  %h1m = and i32 %h1, 16
  %q0h = lshr i32 %ql0, 4
  %v1  = or i32 %q0h, %h1m
  %s1f = uitofp i32 %s1i to float
  %m1f = uitofp i32 %m1i to float
  %v1f = uitofp i32 %v1 to float
  %dd1 = fmul float %d, %s1f
  %mm1 = fmul float %dmin, %m1f
  %w1a = fmul float %dd1, %v1f
  %w1  = fsub float %w1a, %mm1
  %k_s1 = add i64 %k64, 32
  %p0_1 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s1
  %xv0_1 = load float, ptr addrspace(1) %p0_1, align 4
  %a0_1 = call float @llvm.fma.f32(float %w1, float %xv0_1, float %a0_0)
  %p1_1 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s1
  %xv1_1 = load float, ptr addrspace(1) %p1_1, align 4
  %a1_1 = call float @llvm.fma.f32(float %w1, float %xv1_1, float %a1_0)
  %p2_1 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s1
  %xv2_1 = load float, ptr addrspace(1) %p2_1, align 4
  %a2_1 = call float @llvm.fma.f32(float %w1, float %xv2_1, float %a2_0)
  %p3_1 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s1
  %xv3_1 = load float, ptr addrspace(1) %p3_1, align 4
  %a3_1 = call float @llvm.fma.f32(float %w1, float %xv3_1, float %a3_0)
  %p4_1 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s1
  %xv4_1 = load float, ptr addrspace(1) %p4_1, align 4
  %a4_1 = call float @llvm.fma.f32(float %w1, float %xv4_1, float %a4_0)
  %p5_1 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s1
  %xv5_1 = load float, ptr addrspace(1) %p5_1, align 4
  %a5_1 = call float @llvm.fma.f32(float %w1, float %xv5_1, float %a5_0)
  %p6_1 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s1
  %xv6_1 = load float, ptr addrspace(1) %p6_1, align 4
  %a6_1 = call float @llvm.fma.f32(float %w1, float %xv6_1, float %a6_0)
  %p7_1 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s1
  %xv7_1 = load float, ptr addrspace(1) %p7_1, align 4
  %a7_1 = call float @llvm.fma.f32(float %w1, float %xv7_1, float %a7_0)
  %p8_1 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s1
  %xv8_1 = load float, ptr addrspace(1) %p8_1, align 4
  %a8_1 = call float @llvm.fma.f32(float %w1, float %xv8_1, float %a8_0)
  %p9_1 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s1
  %xv9_1 = load float, ptr addrspace(1) %p9_1, align 4
  %a9_1 = call float @llvm.fma.f32(float %w1, float %xv9_1, float %a9_0)
  %p10_1 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s1
  %xv10_1 = load float, ptr addrspace(1) %p10_1, align 4
  %a10_1 = call float @llvm.fma.f32(float %w1, float %xv10_1, float %a10_0)
  %p11_1 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s1
  %xv11_1 = load float, ptr addrspace(1) %p11_1, align 4
  %a11_1 = call float @llvm.fma.f32(float %w1, float %xv11_1, float %a11_0)
  %p12_1 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s1
  %xv12_1 = load float, ptr addrspace(1) %p12_1, align 4
  %a12_1 = call float @llvm.fma.f32(float %w1, float %xv12_1, float %a12_0)
  %p13_1 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s1
  %xv13_1 = load float, ptr addrspace(1) %p13_1, align 4
  %a13_1 = call float @llvm.fma.f32(float %w1, float %xv13_1, float %a13_0)
  %p14_1 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s1
  %xv14_1 = load float, ptr addrspace(1) %p14_1, align 4
  %a14_1 = call float @llvm.fma.f32(float %w1, float %xv14_1, float %a14_0)
  %p15_1 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s1
  %xv15_1 = load float, ptr addrspace(1) %p15_1, align 4
  %a15_1 = call float @llvm.fma.f32(float %w1, float %xv15_1, float %a15_0)
  %s2i = and i32 %sw0_16, 63
  %m2i = and i32 %sw1_16, 63
  %h2  = shl i32 %qh32, 2
  %h2m = and i32 %h2, 16
  %q1l = and i32 %ql1, 15
  %v2  = or i32 %q1l, %h2m
  %s2f = uitofp i32 %s2i to float
  %m2f = uitofp i32 %m2i to float
  %v2f = uitofp i32 %v2 to float
  %dd2 = fmul float %d, %s2f
  %mm2 = fmul float %dmin, %m2f
  %w2a = fmul float %dd2, %v2f
  %w2  = fsub float %w2a, %mm2
  %k_s2 = add i64 %k64, 64
  %p0_2 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s2
  %xv0_2 = load float, ptr addrspace(1) %p0_2, align 4
  %a0_2 = call float @llvm.fma.f32(float %w2, float %xv0_2, float %a0_1)
  %p1_2 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s2
  %xv1_2 = load float, ptr addrspace(1) %p1_2, align 4
  %a1_2 = call float @llvm.fma.f32(float %w2, float %xv1_2, float %a1_1)
  %p2_2 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s2
  %xv2_2 = load float, ptr addrspace(1) %p2_2, align 4
  %a2_2 = call float @llvm.fma.f32(float %w2, float %xv2_2, float %a2_1)
  %p3_2 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s2
  %xv3_2 = load float, ptr addrspace(1) %p3_2, align 4
  %a3_2 = call float @llvm.fma.f32(float %w2, float %xv3_2, float %a3_1)
  %p4_2 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s2
  %xv4_2 = load float, ptr addrspace(1) %p4_2, align 4
  %a4_2 = call float @llvm.fma.f32(float %w2, float %xv4_2, float %a4_1)
  %p5_2 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s2
  %xv5_2 = load float, ptr addrspace(1) %p5_2, align 4
  %a5_2 = call float @llvm.fma.f32(float %w2, float %xv5_2, float %a5_1)
  %p6_2 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s2
  %xv6_2 = load float, ptr addrspace(1) %p6_2, align 4
  %a6_2 = call float @llvm.fma.f32(float %w2, float %xv6_2, float %a6_1)
  %p7_2 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s2
  %xv7_2 = load float, ptr addrspace(1) %p7_2, align 4
  %a7_2 = call float @llvm.fma.f32(float %w2, float %xv7_2, float %a7_1)
  %p8_2 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s2
  %xv8_2 = load float, ptr addrspace(1) %p8_2, align 4
  %a8_2 = call float @llvm.fma.f32(float %w2, float %xv8_2, float %a8_1)
  %p9_2 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s2
  %xv9_2 = load float, ptr addrspace(1) %p9_2, align 4
  %a9_2 = call float @llvm.fma.f32(float %w2, float %xv9_2, float %a9_1)
  %p10_2 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s2
  %xv10_2 = load float, ptr addrspace(1) %p10_2, align 4
  %a10_2 = call float @llvm.fma.f32(float %w2, float %xv10_2, float %a10_1)
  %p11_2 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s2
  %xv11_2 = load float, ptr addrspace(1) %p11_2, align 4
  %a11_2 = call float @llvm.fma.f32(float %w2, float %xv11_2, float %a11_1)
  %p12_2 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s2
  %xv12_2 = load float, ptr addrspace(1) %p12_2, align 4
  %a12_2 = call float @llvm.fma.f32(float %w2, float %xv12_2, float %a12_1)
  %p13_2 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s2
  %xv13_2 = load float, ptr addrspace(1) %p13_2, align 4
  %a13_2 = call float @llvm.fma.f32(float %w2, float %xv13_2, float %a13_1)
  %p14_2 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s2
  %xv14_2 = load float, ptr addrspace(1) %p14_2, align 4
  %a14_2 = call float @llvm.fma.f32(float %w2, float %xv14_2, float %a14_1)
  %p15_2 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s2
  %xv15_2 = load float, ptr addrspace(1) %p15_2, align 4
  %a15_2 = call float @llvm.fma.f32(float %w2, float %xv15_2, float %a15_1)
  %s3i = and i32 %sw0_24, 63
  %m3i = and i32 %sw1_24, 63
  %h3  = shl i32 %qh32, 1
  %h3m = and i32 %h3, 16
  %q1h = lshr i32 %ql1, 4
  %v3  = or i32 %q1h, %h3m
  %s3f = uitofp i32 %s3i to float
  %m3f = uitofp i32 %m3i to float
  %v3f = uitofp i32 %v3 to float
  %dd3 = fmul float %d, %s3f
  %mm3 = fmul float %dmin, %m3f
  %w3a = fmul float %dd3, %v3f
  %w3  = fsub float %w3a, %mm3
  %k_s3 = add i64 %k64, 96
  %p0_3 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s3
  %xv0_3 = load float, ptr addrspace(1) %p0_3, align 4
  %a0_3 = call float @llvm.fma.f32(float %w3, float %xv0_3, float %a0_2)
  %p1_3 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s3
  %xv1_3 = load float, ptr addrspace(1) %p1_3, align 4
  %a1_3 = call float @llvm.fma.f32(float %w3, float %xv1_3, float %a1_2)
  %p2_3 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s3
  %xv2_3 = load float, ptr addrspace(1) %p2_3, align 4
  %a2_3 = call float @llvm.fma.f32(float %w3, float %xv2_3, float %a2_2)
  %p3_3 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s3
  %xv3_3 = load float, ptr addrspace(1) %p3_3, align 4
  %a3_3 = call float @llvm.fma.f32(float %w3, float %xv3_3, float %a3_2)
  %p4_3 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s3
  %xv4_3 = load float, ptr addrspace(1) %p4_3, align 4
  %a4_3 = call float @llvm.fma.f32(float %w3, float %xv4_3, float %a4_2)
  %p5_3 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s3
  %xv5_3 = load float, ptr addrspace(1) %p5_3, align 4
  %a5_3 = call float @llvm.fma.f32(float %w3, float %xv5_3, float %a5_2)
  %p6_3 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s3
  %xv6_3 = load float, ptr addrspace(1) %p6_3, align 4
  %a6_3 = call float @llvm.fma.f32(float %w3, float %xv6_3, float %a6_2)
  %p7_3 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s3
  %xv7_3 = load float, ptr addrspace(1) %p7_3, align 4
  %a7_3 = call float @llvm.fma.f32(float %w3, float %xv7_3, float %a7_2)
  %p8_3 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s3
  %xv8_3 = load float, ptr addrspace(1) %p8_3, align 4
  %a8_3 = call float @llvm.fma.f32(float %w3, float %xv8_3, float %a8_2)
  %p9_3 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s3
  %xv9_3 = load float, ptr addrspace(1) %p9_3, align 4
  %a9_3 = call float @llvm.fma.f32(float %w3, float %xv9_3, float %a9_2)
  %p10_3 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s3
  %xv10_3 = load float, ptr addrspace(1) %p10_3, align 4
  %a10_3 = call float @llvm.fma.f32(float %w3, float %xv10_3, float %a10_2)
  %p11_3 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s3
  %xv11_3 = load float, ptr addrspace(1) %p11_3, align 4
  %a11_3 = call float @llvm.fma.f32(float %w3, float %xv11_3, float %a11_2)
  %p12_3 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s3
  %xv12_3 = load float, ptr addrspace(1) %p12_3, align 4
  %a12_3 = call float @llvm.fma.f32(float %w3, float %xv12_3, float %a12_2)
  %p13_3 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s3
  %xv13_3 = load float, ptr addrspace(1) %p13_3, align 4
  %a13_3 = call float @llvm.fma.f32(float %w3, float %xv13_3, float %a13_2)
  %p14_3 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s3
  %xv14_3 = load float, ptr addrspace(1) %p14_3, align 4
  %a14_3 = call float @llvm.fma.f32(float %w3, float %xv14_3, float %a14_2)
  %p15_3 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s3
  %xv15_3 = load float, ptr addrspace(1) %p15_3, align 4
  %a15_3 = call float @llvm.fma.f32(float %w3, float %xv15_3, float %a15_2)
  %z4_lo = and i32 %sw2, 15
  %z4_hi = lshr i32 %sw2, 4
  %z4_h4 = and i32 %z4_hi, 15
  %s4_h  = lshr i32 %sw0, 2
  %s4_hm = and i32 %s4_h, 48
  %s4i   = or i32 %z4_lo, %s4_hm
  %m4_h  = lshr i32 %sw1, 2
  %m4_hm = and i32 %m4_h, 48
  %m4i   = or i32 %z4_h4, %m4_hm
  %h4m   = and i32 %qh32, 16
  %q2l   = and i32 %ql2, 15
  %v4    = or i32 %q2l, %h4m
  %s4f = uitofp i32 %s4i to float
  %m4f = uitofp i32 %m4i to float
  %v4f = uitofp i32 %v4 to float
  %dd4 = fmul float %d, %s4f
  %mm4 = fmul float %dmin, %m4f
  %w4a = fmul float %dd4, %v4f
  %w4  = fsub float %w4a, %mm4
  %k_s4 = add i64 %k64, 128
  %p0_4 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s4
  %xv0_4 = load float, ptr addrspace(1) %p0_4, align 4
  %a0_4 = call float @llvm.fma.f32(float %w4, float %xv0_4, float %a0_3)
  %p1_4 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s4
  %xv1_4 = load float, ptr addrspace(1) %p1_4, align 4
  %a1_4 = call float @llvm.fma.f32(float %w4, float %xv1_4, float %a1_3)
  %p2_4 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s4
  %xv2_4 = load float, ptr addrspace(1) %p2_4, align 4
  %a2_4 = call float @llvm.fma.f32(float %w4, float %xv2_4, float %a2_3)
  %p3_4 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s4
  %xv3_4 = load float, ptr addrspace(1) %p3_4, align 4
  %a3_4 = call float @llvm.fma.f32(float %w4, float %xv3_4, float %a3_3)
  %p4_4 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s4
  %xv4_4 = load float, ptr addrspace(1) %p4_4, align 4
  %a4_4 = call float @llvm.fma.f32(float %w4, float %xv4_4, float %a4_3)
  %p5_4 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s4
  %xv5_4 = load float, ptr addrspace(1) %p5_4, align 4
  %a5_4 = call float @llvm.fma.f32(float %w4, float %xv5_4, float %a5_3)
  %p6_4 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s4
  %xv6_4 = load float, ptr addrspace(1) %p6_4, align 4
  %a6_4 = call float @llvm.fma.f32(float %w4, float %xv6_4, float %a6_3)
  %p7_4 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s4
  %xv7_4 = load float, ptr addrspace(1) %p7_4, align 4
  %a7_4 = call float @llvm.fma.f32(float %w4, float %xv7_4, float %a7_3)
  %p8_4 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s4
  %xv8_4 = load float, ptr addrspace(1) %p8_4, align 4
  %a8_4 = call float @llvm.fma.f32(float %w4, float %xv8_4, float %a8_3)
  %p9_4 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s4
  %xv9_4 = load float, ptr addrspace(1) %p9_4, align 4
  %a9_4 = call float @llvm.fma.f32(float %w4, float %xv9_4, float %a9_3)
  %p10_4 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s4
  %xv10_4 = load float, ptr addrspace(1) %p10_4, align 4
  %a10_4 = call float @llvm.fma.f32(float %w4, float %xv10_4, float %a10_3)
  %p11_4 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s4
  %xv11_4 = load float, ptr addrspace(1) %p11_4, align 4
  %a11_4 = call float @llvm.fma.f32(float %w4, float %xv11_4, float %a11_3)
  %p12_4 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s4
  %xv12_4 = load float, ptr addrspace(1) %p12_4, align 4
  %a12_4 = call float @llvm.fma.f32(float %w4, float %xv12_4, float %a12_3)
  %p13_4 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s4
  %xv13_4 = load float, ptr addrspace(1) %p13_4, align 4
  %a13_4 = call float @llvm.fma.f32(float %w4, float %xv13_4, float %a13_3)
  %p14_4 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s4
  %xv14_4 = load float, ptr addrspace(1) %p14_4, align 4
  %a14_4 = call float @llvm.fma.f32(float %w4, float %xv14_4, float %a14_3)
  %p15_4 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s4
  %xv15_4 = load float, ptr addrspace(1) %p15_4, align 4
  %a15_4 = call float @llvm.fma.f32(float %w4, float %xv15_4, float %a15_3)
  %z5_lo = and i32 %sw2_8, 15
  %z5_hi = lshr i32 %sw2_8, 4
  %z5_h4 = and i32 %z5_hi, 15
  %s5_h  = lshr i32 %sw0_8, 2
  %s5_hm = and i32 %s5_h, 48
  %s5i   = or i32 %z5_lo, %s5_hm
  %m5_h  = lshr i32 %sw1_8, 2
  %m5_hm = and i32 %m5_h, 48
  %m5i   = or i32 %z5_h4, %m5_hm
  %h5    = lshr i32 %qh32, 1
  %h5m   = and i32 %h5, 16
  %q2h   = lshr i32 %ql2, 4
  %v5    = or i32 %q2h, %h5m
  %s5f = uitofp i32 %s5i to float
  %m5f = uitofp i32 %m5i to float
  %v5f = uitofp i32 %v5 to float
  %dd5 = fmul float %d, %s5f
  %mm5 = fmul float %dmin, %m5f
  %w5a = fmul float %dd5, %v5f
  %w5  = fsub float %w5a, %mm5
  %k_s5 = add i64 %k64, 160
  %p0_5 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s5
  %xv0_5 = load float, ptr addrspace(1) %p0_5, align 4
  %a0_5 = call float @llvm.fma.f32(float %w5, float %xv0_5, float %a0_4)
  %p1_5 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s5
  %xv1_5 = load float, ptr addrspace(1) %p1_5, align 4
  %a1_5 = call float @llvm.fma.f32(float %w5, float %xv1_5, float %a1_4)
  %p2_5 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s5
  %xv2_5 = load float, ptr addrspace(1) %p2_5, align 4
  %a2_5 = call float @llvm.fma.f32(float %w5, float %xv2_5, float %a2_4)
  %p3_5 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s5
  %xv3_5 = load float, ptr addrspace(1) %p3_5, align 4
  %a3_5 = call float @llvm.fma.f32(float %w5, float %xv3_5, float %a3_4)
  %p4_5 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s5
  %xv4_5 = load float, ptr addrspace(1) %p4_5, align 4
  %a4_5 = call float @llvm.fma.f32(float %w5, float %xv4_5, float %a4_4)
  %p5_5 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s5
  %xv5_5 = load float, ptr addrspace(1) %p5_5, align 4
  %a5_5 = call float @llvm.fma.f32(float %w5, float %xv5_5, float %a5_4)
  %p6_5 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s5
  %xv6_5 = load float, ptr addrspace(1) %p6_5, align 4
  %a6_5 = call float @llvm.fma.f32(float %w5, float %xv6_5, float %a6_4)
  %p7_5 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s5
  %xv7_5 = load float, ptr addrspace(1) %p7_5, align 4
  %a7_5 = call float @llvm.fma.f32(float %w5, float %xv7_5, float %a7_4)
  %p8_5 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s5
  %xv8_5 = load float, ptr addrspace(1) %p8_5, align 4
  %a8_5 = call float @llvm.fma.f32(float %w5, float %xv8_5, float %a8_4)
  %p9_5 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s5
  %xv9_5 = load float, ptr addrspace(1) %p9_5, align 4
  %a9_5 = call float @llvm.fma.f32(float %w5, float %xv9_5, float %a9_4)
  %p10_5 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s5
  %xv10_5 = load float, ptr addrspace(1) %p10_5, align 4
  %a10_5 = call float @llvm.fma.f32(float %w5, float %xv10_5, float %a10_4)
  %p11_5 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s5
  %xv11_5 = load float, ptr addrspace(1) %p11_5, align 4
  %a11_5 = call float @llvm.fma.f32(float %w5, float %xv11_5, float %a11_4)
  %p12_5 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s5
  %xv12_5 = load float, ptr addrspace(1) %p12_5, align 4
  %a12_5 = call float @llvm.fma.f32(float %w5, float %xv12_5, float %a12_4)
  %p13_5 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s5
  %xv13_5 = load float, ptr addrspace(1) %p13_5, align 4
  %a13_5 = call float @llvm.fma.f32(float %w5, float %xv13_5, float %a13_4)
  %p14_5 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s5
  %xv14_5 = load float, ptr addrspace(1) %p14_5, align 4
  %a14_5 = call float @llvm.fma.f32(float %w5, float %xv14_5, float %a14_4)
  %p15_5 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s5
  %xv15_5 = load float, ptr addrspace(1) %p15_5, align 4
  %a15_5 = call float @llvm.fma.f32(float %w5, float %xv15_5, float %a15_4)
  %z6_lo = and i32 %sw2_16, 15
  %z6_hi = lshr i32 %sw2_16, 4
  %z6_h4 = and i32 %z6_hi, 15
  %s6_h  = lshr i32 %sw0_16, 2
  %s6_hm = and i32 %s6_h, 48
  %s6i   = or i32 %z6_lo, %s6_hm
  %m6_h  = lshr i32 %sw1_16, 2
  %m6_hm = and i32 %m6_h, 48
  %m6i   = or i32 %z6_h4, %m6_hm
  %h6    = lshr i32 %qh32, 2
  %h6m   = and i32 %h6, 16
  %q3l   = and i32 %ql3, 15
  %v6    = or i32 %q3l, %h6m
  %s6f = uitofp i32 %s6i to float
  %m6f = uitofp i32 %m6i to float
  %v6f = uitofp i32 %v6 to float
  %dd6 = fmul float %d, %s6f
  %mm6 = fmul float %dmin, %m6f
  %w6a = fmul float %dd6, %v6f
  %w6  = fsub float %w6a, %mm6
  %k_s6 = add i64 %k64, 192
  %p0_6 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s6
  %xv0_6 = load float, ptr addrspace(1) %p0_6, align 4
  %a0_6 = call float @llvm.fma.f32(float %w6, float %xv0_6, float %a0_5)
  %p1_6 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s6
  %xv1_6 = load float, ptr addrspace(1) %p1_6, align 4
  %a1_6 = call float @llvm.fma.f32(float %w6, float %xv1_6, float %a1_5)
  %p2_6 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s6
  %xv2_6 = load float, ptr addrspace(1) %p2_6, align 4
  %a2_6 = call float @llvm.fma.f32(float %w6, float %xv2_6, float %a2_5)
  %p3_6 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s6
  %xv3_6 = load float, ptr addrspace(1) %p3_6, align 4
  %a3_6 = call float @llvm.fma.f32(float %w6, float %xv3_6, float %a3_5)
  %p4_6 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s6
  %xv4_6 = load float, ptr addrspace(1) %p4_6, align 4
  %a4_6 = call float @llvm.fma.f32(float %w6, float %xv4_6, float %a4_5)
  %p5_6 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s6
  %xv5_6 = load float, ptr addrspace(1) %p5_6, align 4
  %a5_6 = call float @llvm.fma.f32(float %w6, float %xv5_6, float %a5_5)
  %p6_6 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s6
  %xv6_6 = load float, ptr addrspace(1) %p6_6, align 4
  %a6_6 = call float @llvm.fma.f32(float %w6, float %xv6_6, float %a6_5)
  %p7_6 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s6
  %xv7_6 = load float, ptr addrspace(1) %p7_6, align 4
  %a7_6 = call float @llvm.fma.f32(float %w6, float %xv7_6, float %a7_5)
  %p8_6 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s6
  %xv8_6 = load float, ptr addrspace(1) %p8_6, align 4
  %a8_6 = call float @llvm.fma.f32(float %w6, float %xv8_6, float %a8_5)
  %p9_6 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s6
  %xv9_6 = load float, ptr addrspace(1) %p9_6, align 4
  %a9_6 = call float @llvm.fma.f32(float %w6, float %xv9_6, float %a9_5)
  %p10_6 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s6
  %xv10_6 = load float, ptr addrspace(1) %p10_6, align 4
  %a10_6 = call float @llvm.fma.f32(float %w6, float %xv10_6, float %a10_5)
  %p11_6 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s6
  %xv11_6 = load float, ptr addrspace(1) %p11_6, align 4
  %a11_6 = call float @llvm.fma.f32(float %w6, float %xv11_6, float %a11_5)
  %p12_6 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s6
  %xv12_6 = load float, ptr addrspace(1) %p12_6, align 4
  %a12_6 = call float @llvm.fma.f32(float %w6, float %xv12_6, float %a12_5)
  %p13_6 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s6
  %xv13_6 = load float, ptr addrspace(1) %p13_6, align 4
  %a13_6 = call float @llvm.fma.f32(float %w6, float %xv13_6, float %a13_5)
  %p14_6 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s6
  %xv14_6 = load float, ptr addrspace(1) %p14_6, align 4
  %a14_6 = call float @llvm.fma.f32(float %w6, float %xv14_6, float %a14_5)
  %p15_6 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s6
  %xv15_6 = load float, ptr addrspace(1) %p15_6, align 4
  %a15_6 = call float @llvm.fma.f32(float %w6, float %xv15_6, float %a15_5)
  %z7_lo = and i32 %sw2_24, 15
  %z7_hi = lshr i32 %sw2_24, 4
  %z7_h4 = and i32 %z7_hi, 15
  %s7_h  = lshr i32 %sw0_24, 2
  %s7_hm = and i32 %s7_h, 48
  %s7i   = or i32 %z7_lo, %s7_hm
  %m7_h  = lshr i32 %sw1_24, 2
  %m7_hm = and i32 %m7_h, 48
  %m7i   = or i32 %z7_h4, %m7_hm
  %h7    = lshr i32 %qh32, 3
  %h7m   = and i32 %h7, 16
  %q3h   = lshr i32 %ql3, 4
  %v7    = or i32 %q3h, %h7m
  %s7f = uitofp i32 %s7i to float
  %m7f = uitofp i32 %m7i to float
  %v7f = uitofp i32 %v7 to float
  %dd7 = fmul float %d, %s7f
  %mm7 = fmul float %dmin, %m7f
  %w7a = fmul float %dd7, %v7f
  %w7  = fsub float %w7a, %mm7
  %k_s7 = add i64 %k64, 224
  %p0_7 = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k_s7
  %xv0_7 = load float, ptr addrspace(1) %p0_7, align 4
  %a0_7 = call float @llvm.fma.f32(float %w7, float %xv0_7, float %a0_6)
  %p1_7 = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k_s7
  %xv1_7 = load float, ptr addrspace(1) %p1_7, align 4
  %a1_7 = call float @llvm.fma.f32(float %w7, float %xv1_7, float %a1_6)
  %p2_7 = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k_s7
  %xv2_7 = load float, ptr addrspace(1) %p2_7, align 4
  %a2_7 = call float @llvm.fma.f32(float %w7, float %xv2_7, float %a2_6)
  %p3_7 = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k_s7
  %xv3_7 = load float, ptr addrspace(1) %p3_7, align 4
  %a3_7 = call float @llvm.fma.f32(float %w7, float %xv3_7, float %a3_6)
  %p4_7 = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k_s7
  %xv4_7 = load float, ptr addrspace(1) %p4_7, align 4
  %a4_7 = call float @llvm.fma.f32(float %w7, float %xv4_7, float %a4_6)
  %p5_7 = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k_s7
  %xv5_7 = load float, ptr addrspace(1) %p5_7, align 4
  %a5_7 = call float @llvm.fma.f32(float %w7, float %xv5_7, float %a5_6)
  %p6_7 = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k_s7
  %xv6_7 = load float, ptr addrspace(1) %p6_7, align 4
  %a6_7 = call float @llvm.fma.f32(float %w7, float %xv6_7, float %a6_6)
  %p7_7 = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k_s7
  %xv7_7 = load float, ptr addrspace(1) %p7_7, align 4
  %a7_7 = call float @llvm.fma.f32(float %w7, float %xv7_7, float %a7_6)
  %p8_7 = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k_s7
  %xv8_7 = load float, ptr addrspace(1) %p8_7, align 4
  %a8_7 = call float @llvm.fma.f32(float %w7, float %xv8_7, float %a8_6)
  %p9_7 = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k_s7
  %xv9_7 = load float, ptr addrspace(1) %p9_7, align 4
  %a9_7 = call float @llvm.fma.f32(float %w7, float %xv9_7, float %a9_6)
  %p10_7 = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k_s7
  %xv10_7 = load float, ptr addrspace(1) %p10_7, align 4
  %a10_7 = call float @llvm.fma.f32(float %w7, float %xv10_7, float %a10_6)
  %p11_7 = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k_s7
  %xv11_7 = load float, ptr addrspace(1) %p11_7, align 4
  %a11_7 = call float @llvm.fma.f32(float %w7, float %xv11_7, float %a11_6)
  %p12_7 = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k_s7
  %xv12_7 = load float, ptr addrspace(1) %p12_7, align 4
  %a12_7 = call float @llvm.fma.f32(float %w7, float %xv12_7, float %a12_6)
  %p13_7 = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k_s7
  %xv13_7 = load float, ptr addrspace(1) %p13_7, align 4
  %a13_7 = call float @llvm.fma.f32(float %w7, float %xv13_7, float %a13_6)
  %p14_7 = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k_s7
  %xv14_7 = load float, ptr addrspace(1) %p14_7, align 4
  %a14_7 = call float @llvm.fma.f32(float %w7, float %xv14_7, float %a14_6)
  %p15_7 = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k_s7
  %xv15_7 = load float, ptr addrspace(1) %p15_7, align 4
  %a15_7 = call float @llvm.fma.f32(float %w7, float %xv15_7, float %a15_6)
  %bi_n = add i32 %bi, 1
  %bm   = icmp ult i32 %bi_n, %nb
  br i1 %bm, label %loop, label %red

red:
  %sum0 = call float @p2_wave32_sum(float %a0_7)
  %sum1 = call float @p2_wave32_sum(float %a1_7)
  %sum2 = call float @p2_wave32_sum(float %a2_7)
  %sum3 = call float @p2_wave32_sum(float %a3_7)
  %sum4 = call float @p2_wave32_sum(float %a4_7)
  %sum5 = call float @p2_wave32_sum(float %a5_7)
  %sum6 = call float @p2_wave32_sum(float %a6_7)
  %sum7 = call float @p2_wave32_sum(float %a7_7)
  %sum8 = call float @p2_wave32_sum(float %a8_7)
  %sum9 = call float @p2_wave32_sum(float %a9_7)
  %sum10 = call float @p2_wave32_sum(float %a10_7)
  %sum11 = call float @p2_wave32_sum(float %a11_7)
  %sum12 = call float @p2_wave32_sum(float %a12_7)
  %sum13 = call float @p2_wave32_sum(float %a13_7)
  %sum14 = call float @p2_wave32_sum(float %a14_7)
  %sum15 = call float @p2_wave32_sum(float %a15_7)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %vs0 = fmul float %sum0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %vs0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit
st1:
  %vs1 = fmul float %sum1, %scale
  %bm1 = mul i64 %M64, 1
  %ro1 = add i64 %bm1, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro1
  store float %vs1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit
st2:
  %vs2 = fmul float %sum2, %scale
  %bm2 = mul i64 %M64, 2
  %ro2 = add i64 %bm2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro2
  store float %vs2, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit
st3:
  %vs3 = fmul float %sum3, %scale
  %bm3 = mul i64 %M64, 3
  %ro3 = add i64 %bm3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro3
  store float %vs3, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit
st4:
  %vs4 = fmul float %sum4, %scale
  %bm4 = mul i64 %M64, 4
  %ro4 = add i64 %bm4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro4
  store float %vs4, ptr addrspace(1) %py4, align 4
  br i1 %b5c, label %st5, label %exit
st5:
  %vs5 = fmul float %sum5, %scale
  %bm5 = mul i64 %M64, 5
  %ro5 = add i64 %bm5, %row64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro5
  store float %vs5, ptr addrspace(1) %py5, align 4
  br i1 %b6c, label %st6, label %exit
st6:
  %vs6 = fmul float %sum6, %scale
  %bm6 = mul i64 %M64, 6
  %ro6 = add i64 %bm6, %row64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro6
  store float %vs6, ptr addrspace(1) %py6, align 4
  br i1 %b7c, label %st7, label %exit
st7:
  %vs7 = fmul float %sum7, %scale
  %bm7 = mul i64 %M64, 7
  %ro7 = add i64 %bm7, %row64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro7
  store float %vs7, ptr addrspace(1) %py7, align 4
  br i1 %b8c, label %st8, label %exit
st8:
  %vs8 = fmul float %sum8, %scale
  %bm8 = mul i64 %M64, 8
  %ro8 = add i64 %bm8, %row64
  %py8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro8
  store float %vs8, ptr addrspace(1) %py8, align 4
  br i1 %b9c, label %st9, label %exit
st9:
  %vs9 = fmul float %sum9, %scale
  %bm9 = mul i64 %M64, 9
  %ro9 = add i64 %bm9, %row64
  %py9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro9
  store float %vs9, ptr addrspace(1) %py9, align 4
  br i1 %b10c, label %st10, label %exit
st10:
  %vs10 = fmul float %sum10, %scale
  %bm10 = mul i64 %M64, 10
  %ro10 = add i64 %bm10, %row64
  %py10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro10
  store float %vs10, ptr addrspace(1) %py10, align 4
  br i1 %b11c, label %st11, label %exit
st11:
  %vs11 = fmul float %sum11, %scale
  %bm11 = mul i64 %M64, 11
  %ro11 = add i64 %bm11, %row64
  %py11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro11
  store float %vs11, ptr addrspace(1) %py11, align 4
  br i1 %b12c, label %st12, label %exit
st12:
  %vs12 = fmul float %sum12, %scale
  %bm12 = mul i64 %M64, 12
  %ro12 = add i64 %bm12, %row64
  %py12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro12
  store float %vs12, ptr addrspace(1) %py12, align 4
  br i1 %b13c, label %st13, label %exit
st13:
  %vs13 = fmul float %sum13, %scale
  %bm13 = mul i64 %M64, 13
  %ro13 = add i64 %bm13, %row64
  %py13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro13
  store float %vs13, ptr addrspace(1) %py13, align 4
  br i1 %b14c, label %st14, label %exit
st14:
  %vs14 = fmul float %sum14, %scale
  %bm14 = mul i64 %M64, 14
  %ro14 = add i64 %bm14, %row64
  %py14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro14
  store float %vs14, ptr addrspace(1) %py14, align 4
  br i1 %b15c, label %st15, label %exit
st15:
  %vs15 = fmul float %sum15, %scale
  %bm15 = mul i64 %M64, 15
  %ro15 = add i64 %bm15, %row64
  %py15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro15
  store float %vs15, ptr addrspace(1) %py15, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; 29. ds41_gemm_bf16_b16_w32 — Chunked Prefill B=1..16 Vectorized BF16 GEMM
;     1 weight read (<4 x i16>) serves all B <= 16 tokens (router + Engram)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_bf16_b16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %B,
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
  %row64  = zext i32 %row to i64
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %w_row  = mul i64 %row64, %K64
  %w_base = getelementptr inbounds i16, ptr addrspace(1) %W, i64 %w_row
  %x0b    = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %b1c = icmp ugt i32 %B, 1
  %m1o = mul i64 %K64, 1
  %o1  = select i1 %b1c, i64 %m1o, i64 0
  %x1b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o1
  %b2c = icmp ugt i32 %B, 2
  %m2o = mul i64 %K64, 2
  %o2  = select i1 %b2c, i64 %m2o, i64 0
  %x2b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o2
  %b3c = icmp ugt i32 %B, 3
  %m3o = mul i64 %K64, 3
  %o3  = select i1 %b3c, i64 %m3o, i64 0
  %x3b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o3
  %b4c = icmp ugt i32 %B, 4
  %m4o = mul i64 %K64, 4
  %o4  = select i1 %b4c, i64 %m4o, i64 0
  %x4b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o4
  %b5c = icmp ugt i32 %B, 5
  %m5o = mul i64 %K64, 5
  %o5  = select i1 %b5c, i64 %m5o, i64 0
  %x5b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o5
  %b6c = icmp ugt i32 %B, 6
  %m6o = mul i64 %K64, 6
  %o6  = select i1 %b6c, i64 %m6o, i64 0
  %x6b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o6
  %b7c = icmp ugt i32 %B, 7
  %m7o = mul i64 %K64, 7
  %o7  = select i1 %b7c, i64 %m7o, i64 0
  %x7b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o7
  %b8c = icmp ugt i32 %B, 8
  %m8o = mul i64 %K64, 8
  %o8  = select i1 %b8c, i64 %m8o, i64 0
  %x8b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o8
  %b9c = icmp ugt i32 %B, 9
  %m9o = mul i64 %K64, 9
  %o9  = select i1 %b9c, i64 %m9o, i64 0
  %x9b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o9
  %b10c = icmp ugt i32 %B, 10
  %m10o = mul i64 %K64, 10
  %o10  = select i1 %b10c, i64 %m10o, i64 0
  %x10b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o10
  %b11c = icmp ugt i32 %B, 11
  %m11o = mul i64 %K64, 11
  %o11  = select i1 %b11c, i64 %m11o, i64 0
  %x11b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o11
  %b12c = icmp ugt i32 %B, 12
  %m12o = mul i64 %K64, 12
  %o12  = select i1 %b12c, i64 %m12o, i64 0
  %x12b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o12
  %b13c = icmp ugt i32 %B, 13
  %m13o = mul i64 %K64, 13
  %o13  = select i1 %b13c, i64 %m13o, i64 0
  %x13b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o13
  %b14c = icmp ugt i32 %B, 14
  %m14o = mul i64 %K64, 14
  %o14  = select i1 %b14c, i64 %m14o, i64 0
  %x14b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o14
  %b15c = icmp ugt i32 %B, 15
  %m15o = mul i64 %K64, 15
  %o15  = select i1 %b15c, i64 %m15o, i64 0
  %x15b = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %o15
  %lane4 = shl i32 %lane, 2
  br label %vloop

vloop:
  %ki = phi i32   [ %lane4, %prep ], [ %ki_n, %vloop ]
  %a0 = phi float [ 0.0, %prep ],    [ %a0_3, %vloop ]
  %a1 = phi float [ 0.0, %prep ],    [ %a1_3, %vloop ]
  %a2 = phi float [ 0.0, %prep ],    [ %a2_3, %vloop ]
  %a3 = phi float [ 0.0, %prep ],    [ %a3_3, %vloop ]
  %a4 = phi float [ 0.0, %prep ],    [ %a4_3, %vloop ]
  %a5 = phi float [ 0.0, %prep ],    [ %a5_3, %vloop ]
  %a6 = phi float [ 0.0, %prep ],    [ %a6_3, %vloop ]
  %a7 = phi float [ 0.0, %prep ],    [ %a7_3, %vloop ]
  %a8 = phi float [ 0.0, %prep ],    [ %a8_3, %vloop ]
  %a9 = phi float [ 0.0, %prep ],    [ %a9_3, %vloop ]
  %a10 = phi float [ 0.0, %prep ],    [ %a10_3, %vloop ]
  %a11 = phi float [ 0.0, %prep ],    [ %a11_3, %vloop ]
  %a12 = phi float [ 0.0, %prep ],    [ %a12_3, %vloop ]
  %a13 = phi float [ 0.0, %prep ],    [ %a13_3, %vloop ]
  %a14 = phi float [ 0.0, %prep ],    [ %a14_3, %vloop ]
  %a15 = phi float [ 0.0, %prep ],    [ %a15_3, %vloop ]
  %k64 = zext i32 %ki to i64
  %pw  = getelementptr inbounds i16, ptr addrspace(1) %w_base, i64 %k64
  %wv  = load <4 x i16>, ptr addrspace(1) %pw, align 8
  %w32 = zext <4 x i16> %wv to <4 x i32>
  %wsh = shl <4 x i32> %w32, <i32 16, i32 16, i32 16, i32 16>
  %wf  = bitcast <4 x i32> %wsh to <4 x float>
  %w0 = extractelement <4 x float> %wf, i32 0
  %w1 = extractelement <4 x float> %wf, i32 1
  %w2 = extractelement <4 x float> %wf, i32 2
  %w3 = extractelement <4 x float> %wf, i32 3
  %p0  = getelementptr inbounds float, ptr addrspace(1) %x0b, i64 %k64
  %xv0 = load <4 x float>, ptr addrspace(1) %p0, align 16
  %x0_0 = extractelement <4 x float> %xv0, i32 0
  %x0_1 = extractelement <4 x float> %xv0, i32 1
  %x0_2 = extractelement <4 x float> %xv0, i32 2
  %x0_3 = extractelement <4 x float> %xv0, i32 3
  %a0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %a0)
  %a0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %a0_0)
  %a0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %a0_1)
  %a0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %a0_2)
  %p1  = getelementptr inbounds float, ptr addrspace(1) %x1b, i64 %k64
  %xv1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %x1_0 = extractelement <4 x float> %xv1, i32 0
  %x1_1 = extractelement <4 x float> %xv1, i32 1
  %x1_2 = extractelement <4 x float> %xv1, i32 2
  %x1_3 = extractelement <4 x float> %xv1, i32 3
  %a1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %a1)
  %a1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %a1_0)
  %a1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %a1_1)
  %a1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %a1_2)
  %p2  = getelementptr inbounds float, ptr addrspace(1) %x2b, i64 %k64
  %xv2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %x2_0 = extractelement <4 x float> %xv2, i32 0
  %x2_1 = extractelement <4 x float> %xv2, i32 1
  %x2_2 = extractelement <4 x float> %xv2, i32 2
  %x2_3 = extractelement <4 x float> %xv2, i32 3
  %a2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %a2)
  %a2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %a2_0)
  %a2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %a2_1)
  %a2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %a2_2)
  %p3  = getelementptr inbounds float, ptr addrspace(1) %x3b, i64 %k64
  %xv3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %x3_0 = extractelement <4 x float> %xv3, i32 0
  %x3_1 = extractelement <4 x float> %xv3, i32 1
  %x3_2 = extractelement <4 x float> %xv3, i32 2
  %x3_3 = extractelement <4 x float> %xv3, i32 3
  %a3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %a3)
  %a3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %a3_0)
  %a3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %a3_1)
  %a3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %a3_2)
  %p4  = getelementptr inbounds float, ptr addrspace(1) %x4b, i64 %k64
  %xv4 = load <4 x float>, ptr addrspace(1) %p4, align 16
  %x4_0 = extractelement <4 x float> %xv4, i32 0
  %x4_1 = extractelement <4 x float> %xv4, i32 1
  %x4_2 = extractelement <4 x float> %xv4, i32 2
  %x4_3 = extractelement <4 x float> %xv4, i32 3
  %a4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %a4)
  %a4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %a4_0)
  %a4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %a4_1)
  %a4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %a4_2)
  %p5  = getelementptr inbounds float, ptr addrspace(1) %x5b, i64 %k64
  %xv5 = load <4 x float>, ptr addrspace(1) %p5, align 16
  %x5_0 = extractelement <4 x float> %xv5, i32 0
  %x5_1 = extractelement <4 x float> %xv5, i32 1
  %x5_2 = extractelement <4 x float> %xv5, i32 2
  %x5_3 = extractelement <4 x float> %xv5, i32 3
  %a5_0 = call float @llvm.fma.f32(float %w0, float %x5_0, float %a5)
  %a5_1 = call float @llvm.fma.f32(float %w1, float %x5_1, float %a5_0)
  %a5_2 = call float @llvm.fma.f32(float %w2, float %x5_2, float %a5_1)
  %a5_3 = call float @llvm.fma.f32(float %w3, float %x5_3, float %a5_2)
  %p6  = getelementptr inbounds float, ptr addrspace(1) %x6b, i64 %k64
  %xv6 = load <4 x float>, ptr addrspace(1) %p6, align 16
  %x6_0 = extractelement <4 x float> %xv6, i32 0
  %x6_1 = extractelement <4 x float> %xv6, i32 1
  %x6_2 = extractelement <4 x float> %xv6, i32 2
  %x6_3 = extractelement <4 x float> %xv6, i32 3
  %a6_0 = call float @llvm.fma.f32(float %w0, float %x6_0, float %a6)
  %a6_1 = call float @llvm.fma.f32(float %w1, float %x6_1, float %a6_0)
  %a6_2 = call float @llvm.fma.f32(float %w2, float %x6_2, float %a6_1)
  %a6_3 = call float @llvm.fma.f32(float %w3, float %x6_3, float %a6_2)
  %p7  = getelementptr inbounds float, ptr addrspace(1) %x7b, i64 %k64
  %xv7 = load <4 x float>, ptr addrspace(1) %p7, align 16
  %x7_0 = extractelement <4 x float> %xv7, i32 0
  %x7_1 = extractelement <4 x float> %xv7, i32 1
  %x7_2 = extractelement <4 x float> %xv7, i32 2
  %x7_3 = extractelement <4 x float> %xv7, i32 3
  %a7_0 = call float @llvm.fma.f32(float %w0, float %x7_0, float %a7)
  %a7_1 = call float @llvm.fma.f32(float %w1, float %x7_1, float %a7_0)
  %a7_2 = call float @llvm.fma.f32(float %w2, float %x7_2, float %a7_1)
  %a7_3 = call float @llvm.fma.f32(float %w3, float %x7_3, float %a7_2)
  %p8  = getelementptr inbounds float, ptr addrspace(1) %x8b, i64 %k64
  %xv8 = load <4 x float>, ptr addrspace(1) %p8, align 16
  %x8_0 = extractelement <4 x float> %xv8, i32 0
  %x8_1 = extractelement <4 x float> %xv8, i32 1
  %x8_2 = extractelement <4 x float> %xv8, i32 2
  %x8_3 = extractelement <4 x float> %xv8, i32 3
  %a8_0 = call float @llvm.fma.f32(float %w0, float %x8_0, float %a8)
  %a8_1 = call float @llvm.fma.f32(float %w1, float %x8_1, float %a8_0)
  %a8_2 = call float @llvm.fma.f32(float %w2, float %x8_2, float %a8_1)
  %a8_3 = call float @llvm.fma.f32(float %w3, float %x8_3, float %a8_2)
  %p9  = getelementptr inbounds float, ptr addrspace(1) %x9b, i64 %k64
  %xv9 = load <4 x float>, ptr addrspace(1) %p9, align 16
  %x9_0 = extractelement <4 x float> %xv9, i32 0
  %x9_1 = extractelement <4 x float> %xv9, i32 1
  %x9_2 = extractelement <4 x float> %xv9, i32 2
  %x9_3 = extractelement <4 x float> %xv9, i32 3
  %a9_0 = call float @llvm.fma.f32(float %w0, float %x9_0, float %a9)
  %a9_1 = call float @llvm.fma.f32(float %w1, float %x9_1, float %a9_0)
  %a9_2 = call float @llvm.fma.f32(float %w2, float %x9_2, float %a9_1)
  %a9_3 = call float @llvm.fma.f32(float %w3, float %x9_3, float %a9_2)
  %p10  = getelementptr inbounds float, ptr addrspace(1) %x10b, i64 %k64
  %xv10 = load <4 x float>, ptr addrspace(1) %p10, align 16
  %x10_0 = extractelement <4 x float> %xv10, i32 0
  %x10_1 = extractelement <4 x float> %xv10, i32 1
  %x10_2 = extractelement <4 x float> %xv10, i32 2
  %x10_3 = extractelement <4 x float> %xv10, i32 3
  %a10_0 = call float @llvm.fma.f32(float %w0, float %x10_0, float %a10)
  %a10_1 = call float @llvm.fma.f32(float %w1, float %x10_1, float %a10_0)
  %a10_2 = call float @llvm.fma.f32(float %w2, float %x10_2, float %a10_1)
  %a10_3 = call float @llvm.fma.f32(float %w3, float %x10_3, float %a10_2)
  %p11  = getelementptr inbounds float, ptr addrspace(1) %x11b, i64 %k64
  %xv11 = load <4 x float>, ptr addrspace(1) %p11, align 16
  %x11_0 = extractelement <4 x float> %xv11, i32 0
  %x11_1 = extractelement <4 x float> %xv11, i32 1
  %x11_2 = extractelement <4 x float> %xv11, i32 2
  %x11_3 = extractelement <4 x float> %xv11, i32 3
  %a11_0 = call float @llvm.fma.f32(float %w0, float %x11_0, float %a11)
  %a11_1 = call float @llvm.fma.f32(float %w1, float %x11_1, float %a11_0)
  %a11_2 = call float @llvm.fma.f32(float %w2, float %x11_2, float %a11_1)
  %a11_3 = call float @llvm.fma.f32(float %w3, float %x11_3, float %a11_2)
  %p12  = getelementptr inbounds float, ptr addrspace(1) %x12b, i64 %k64
  %xv12 = load <4 x float>, ptr addrspace(1) %p12, align 16
  %x12_0 = extractelement <4 x float> %xv12, i32 0
  %x12_1 = extractelement <4 x float> %xv12, i32 1
  %x12_2 = extractelement <4 x float> %xv12, i32 2
  %x12_3 = extractelement <4 x float> %xv12, i32 3
  %a12_0 = call float @llvm.fma.f32(float %w0, float %x12_0, float %a12)
  %a12_1 = call float @llvm.fma.f32(float %w1, float %x12_1, float %a12_0)
  %a12_2 = call float @llvm.fma.f32(float %w2, float %x12_2, float %a12_1)
  %a12_3 = call float @llvm.fma.f32(float %w3, float %x12_3, float %a12_2)
  %p13  = getelementptr inbounds float, ptr addrspace(1) %x13b, i64 %k64
  %xv13 = load <4 x float>, ptr addrspace(1) %p13, align 16
  %x13_0 = extractelement <4 x float> %xv13, i32 0
  %x13_1 = extractelement <4 x float> %xv13, i32 1
  %x13_2 = extractelement <4 x float> %xv13, i32 2
  %x13_3 = extractelement <4 x float> %xv13, i32 3
  %a13_0 = call float @llvm.fma.f32(float %w0, float %x13_0, float %a13)
  %a13_1 = call float @llvm.fma.f32(float %w1, float %x13_1, float %a13_0)
  %a13_2 = call float @llvm.fma.f32(float %w2, float %x13_2, float %a13_1)
  %a13_3 = call float @llvm.fma.f32(float %w3, float %x13_3, float %a13_2)
  %p14  = getelementptr inbounds float, ptr addrspace(1) %x14b, i64 %k64
  %xv14 = load <4 x float>, ptr addrspace(1) %p14, align 16
  %x14_0 = extractelement <4 x float> %xv14, i32 0
  %x14_1 = extractelement <4 x float> %xv14, i32 1
  %x14_2 = extractelement <4 x float> %xv14, i32 2
  %x14_3 = extractelement <4 x float> %xv14, i32 3
  %a14_0 = call float @llvm.fma.f32(float %w0, float %x14_0, float %a14)
  %a14_1 = call float @llvm.fma.f32(float %w1, float %x14_1, float %a14_0)
  %a14_2 = call float @llvm.fma.f32(float %w2, float %x14_2, float %a14_1)
  %a14_3 = call float @llvm.fma.f32(float %w3, float %x14_3, float %a14_2)
  %p15  = getelementptr inbounds float, ptr addrspace(1) %x15b, i64 %k64
  %xv15 = load <4 x float>, ptr addrspace(1) %p15, align 16
  %x15_0 = extractelement <4 x float> %xv15, i32 0
  %x15_1 = extractelement <4 x float> %xv15, i32 1
  %x15_2 = extractelement <4 x float> %xv15, i32 2
  %x15_3 = extractelement <4 x float> %xv15, i32 3
  %a15_0 = call float @llvm.fma.f32(float %w0, float %x15_0, float %a15)
  %a15_1 = call float @llvm.fma.f32(float %w1, float %x15_1, float %a15_0)
  %a15_2 = call float @llvm.fma.f32(float %w2, float %x15_2, float %a15_1)
  %a15_3 = call float @llvm.fma.f32(float %w3, float %x15_3, float %a15_2)
  %ki_n = add i32 %ki, 128
  %bm   = icmp ult i32 %ki_n, %K
  br i1 %bm, label %vloop, label %red

red:
  %sum0 = call float @p2_wave32_sum(float %a0_3)
  %sum1 = call float @p2_wave32_sum(float %a1_3)
  %sum2 = call float @p2_wave32_sum(float %a2_3)
  %sum3 = call float @p2_wave32_sum(float %a3_3)
  %sum4 = call float @p2_wave32_sum(float %a4_3)
  %sum5 = call float @p2_wave32_sum(float %a5_3)
  %sum6 = call float @p2_wave32_sum(float %a6_3)
  %sum7 = call float @p2_wave32_sum(float %a7_3)
  %sum8 = call float @p2_wave32_sum(float %a8_3)
  %sum9 = call float @p2_wave32_sum(float %a9_3)
  %sum10 = call float @p2_wave32_sum(float %a10_3)
  %sum11 = call float @p2_wave32_sum(float %a11_3)
  %sum12 = call float @p2_wave32_sum(float %a12_3)
  %sum13 = call float @p2_wave32_sum(float %a13_3)
  %sum14 = call float @p2_wave32_sum(float %a14_3)
  %sum15 = call float @p2_wave32_sum(float %a15_3)
  %is0_l = icmp eq i32 %lane, 0
  br i1 %is0_l, label %st0, label %exit

st0:
  %da = icmp ne i32 %add_flag, 0
  %vs0 = fmul float %sum0, %scale
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %out0 = select i1 %da, float %old0, float 0.0
  %fin0 = fadd float %out0, %vs0
  store float %fin0, ptr addrspace(1) %py0, align 4
  br i1 %b1c, label %st1, label %exit
st1:
  %vs1 = fmul float %sum1, %scale
  %bm1 = mul i64 %M64, 1
  %ro1 = add i64 %bm1, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro1
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %out1 = select i1 %da, float %old1, float 0.0
  %fin1 = fadd float %out1, %vs1
  store float %fin1, ptr addrspace(1) %py1, align 4
  br i1 %b2c, label %st2, label %exit
st2:
  %vs2 = fmul float %sum2, %scale
  %bm2 = mul i64 %M64, 2
  %ro2 = add i64 %bm2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro2
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %out2 = select i1 %da, float %old2, float 0.0
  %fin2 = fadd float %out2, %vs2
  store float %fin2, ptr addrspace(1) %py2, align 4
  br i1 %b3c, label %st3, label %exit
st3:
  %vs3 = fmul float %sum3, %scale
  %bm3 = mul i64 %M64, 3
  %ro3 = add i64 %bm3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro3
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %out3 = select i1 %da, float %old3, float 0.0
  %fin3 = fadd float %out3, %vs3
  store float %fin3, ptr addrspace(1) %py3, align 4
  br i1 %b4c, label %st4, label %exit
st4:
  %vs4 = fmul float %sum4, %scale
  %bm4 = mul i64 %M64, 4
  %ro4 = add i64 %bm4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro4
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %out4 = select i1 %da, float %old4, float 0.0
  %fin4 = fadd float %out4, %vs4
  store float %fin4, ptr addrspace(1) %py4, align 4
  br i1 %b5c, label %st5, label %exit
st5:
  %vs5 = fmul float %sum5, %scale
  %bm5 = mul i64 %M64, 5
  %ro5 = add i64 %bm5, %row64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro5
  %old5 = load float, ptr addrspace(1) %py5, align 4
  %out5 = select i1 %da, float %old5, float 0.0
  %fin5 = fadd float %out5, %vs5
  store float %fin5, ptr addrspace(1) %py5, align 4
  br i1 %b6c, label %st6, label %exit
st6:
  %vs6 = fmul float %sum6, %scale
  %bm6 = mul i64 %M64, 6
  %ro6 = add i64 %bm6, %row64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro6
  %old6 = load float, ptr addrspace(1) %py6, align 4
  %out6 = select i1 %da, float %old6, float 0.0
  %fin6 = fadd float %out6, %vs6
  store float %fin6, ptr addrspace(1) %py6, align 4
  br i1 %b7c, label %st7, label %exit
st7:
  %vs7 = fmul float %sum7, %scale
  %bm7 = mul i64 %M64, 7
  %ro7 = add i64 %bm7, %row64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro7
  %old7 = load float, ptr addrspace(1) %py7, align 4
  %out7 = select i1 %da, float %old7, float 0.0
  %fin7 = fadd float %out7, %vs7
  store float %fin7, ptr addrspace(1) %py7, align 4
  br i1 %b8c, label %st8, label %exit
st8:
  %vs8 = fmul float %sum8, %scale
  %bm8 = mul i64 %M64, 8
  %ro8 = add i64 %bm8, %row64
  %py8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro8
  %old8 = load float, ptr addrspace(1) %py8, align 4
  %out8 = select i1 %da, float %old8, float 0.0
  %fin8 = fadd float %out8, %vs8
  store float %fin8, ptr addrspace(1) %py8, align 4
  br i1 %b9c, label %st9, label %exit
st9:
  %vs9 = fmul float %sum9, %scale
  %bm9 = mul i64 %M64, 9
  %ro9 = add i64 %bm9, %row64
  %py9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro9
  %old9 = load float, ptr addrspace(1) %py9, align 4
  %out9 = select i1 %da, float %old9, float 0.0
  %fin9 = fadd float %out9, %vs9
  store float %fin9, ptr addrspace(1) %py9, align 4
  br i1 %b10c, label %st10, label %exit
st10:
  %vs10 = fmul float %sum10, %scale
  %bm10 = mul i64 %M64, 10
  %ro10 = add i64 %bm10, %row64
  %py10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro10
  %old10 = load float, ptr addrspace(1) %py10, align 4
  %out10 = select i1 %da, float %old10, float 0.0
  %fin10 = fadd float %out10, %vs10
  store float %fin10, ptr addrspace(1) %py10, align 4
  br i1 %b11c, label %st11, label %exit
st11:
  %vs11 = fmul float %sum11, %scale
  %bm11 = mul i64 %M64, 11
  %ro11 = add i64 %bm11, %row64
  %py11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro11
  %old11 = load float, ptr addrspace(1) %py11, align 4
  %out11 = select i1 %da, float %old11, float 0.0
  %fin11 = fadd float %out11, %vs11
  store float %fin11, ptr addrspace(1) %py11, align 4
  br i1 %b12c, label %st12, label %exit
st12:
  %vs12 = fmul float %sum12, %scale
  %bm12 = mul i64 %M64, 12
  %ro12 = add i64 %bm12, %row64
  %py12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro12
  %old12 = load float, ptr addrspace(1) %py12, align 4
  %out12 = select i1 %da, float %old12, float 0.0
  %fin12 = fadd float %out12, %vs12
  store float %fin12, ptr addrspace(1) %py12, align 4
  br i1 %b13c, label %st13, label %exit
st13:
  %vs13 = fmul float %sum13, %scale
  %bm13 = mul i64 %M64, 13
  %ro13 = add i64 %bm13, %row64
  %py13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro13
  %old13 = load float, ptr addrspace(1) %py13, align 4
  %out13 = select i1 %da, float %old13, float 0.0
  %fin13 = fadd float %out13, %vs13
  store float %fin13, ptr addrspace(1) %py13, align 4
  br i1 %b14c, label %st14, label %exit
st14:
  %vs14 = fmul float %sum14, %scale
  %bm14 = mul i64 %M64, 14
  %ro14 = add i64 %bm14, %row64
  %py14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro14
  %old14 = load float, ptr addrspace(1) %py14, align 4
  %out14 = select i1 %da, float %old14, float 0.0
  %fin14 = fadd float %out14, %vs14
  store float %fin14, ptr addrspace(1) %py14, align 4
  br i1 %b15c, label %st15, label %exit
st15:
  %vs15 = fmul float %sum15, %scale
  %bm15 = mul i64 %M64, 15
  %ro15 = add i64 %bm15, %row64
  %py15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %ro15
  %old15 = load float, ptr addrspace(1) %py15, align 4
  %out15 = select i1 %da, float %old15, float 0.0
  %fin15 = fadd float %out15, %vs15
  store float %fin15, ptr addrspace(1) %py15, align 4
  br label %exit

exit:
  ret void
}

; ---------- Intrinsics & Attributes ----------
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare void @llvm.amdgcn.s.barrier() #1
declare i32 @llvm.amdgcn.ds.swizzle(i32, i32)
declare i32 @llvm.amdgcn.permlanex16(i32, i32, i32, i32, i1, i1)
declare i32 @llvm.amdgcn.perm(i32, i32, i32)
declare float @llvm.fma.f32(float, float, float)
declare float @llvm.sqrt.f32(float)
declare float @llvm.exp2.f32(float)
declare float @llvm.log2.f32(float)
declare float @llvm.cos.f32(float)
declare float @llvm.sin.f32(float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.minnum.f32(float, float)
declare double @llvm.floor.f64(double)

attributes #0 = { "amdgpu-flat-work-group-size"="32,256" "target-cpu"="gfx1151" "target-features"="+wavefrontsize32,-wavefrontsize64" }
attributes #1 = { convergent nounwind }
