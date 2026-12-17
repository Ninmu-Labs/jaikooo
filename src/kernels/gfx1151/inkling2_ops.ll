; jaikooo — Native gfx1151 (RDNA 3.5) Wave32 Zero-Spill Kernel Suite for Inkling 2 Mini (inkling2_loop)
; Ninmu Labs (London, UK) — Merged with qwen4_ops.ll into qwen4_ops.hsaco (0 extra assets!)

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

; ---------- Inkling 2 Mini Internal Math Helpers ----------

define internal float @ink_tanh_f32(float %x) alwaysinline {
  %c0 = call float @llvm.maxnum.f32(float %x, float -10.0)
  %c1 = call float @llvm.minnum.f32(float %c0, float 10.0)
  %x2 = fmul float %c1, 2.0
  %sg = call float @sigmoid_f32(float %x2)
  %r  = call float @llvm.fma.f32(float %sg, float 2.0, float -1.0)
  ret float %r
}

; Exact ggml_ue4m3_to_fp32(u): includes the *0.5f factor matching kvalues_fp4 (2x E2M1 integers)
define internal float @ink_ue4m3_to_f32(i32 %u) alwaysinline {
  %u7 = and i32 %u, 127
  %z0 = icmp eq i32 %u7, 0
  %zn = icmp eq i32 %u7, 127
  %is_zero = or i1 %z0, %zn
  %exp = lshr i32 %u7, 3
  %man = and i32 %u7, 7
  %is_sub = icmp eq i32 %exp, 0
  %man_f = uitofp i32 %man to float
  %sub_v = fmul float %man_f, 0x3F50000000000000 ; 2^-10 = 1/1024
  %ep = add i32 %exp, 119
  %e_sh = shl i32 %ep, 23
  %m_sh = shl i32 %man, 20
  %nbits = or i32 %e_sh, %m_sh
  %norm_v = bitcast i32 %nbits to float
  %v1 = select i1 %is_sub, float %sub_v, float %norm_v
  %res = select i1 %is_zero, float 0.0, float %v1
  ret float %res
}

declare i32 @llvm.amdgcn.perm(i32, i32, i32) #3
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #3
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #3

; 7-instruction RDNA 3.5 v_perm_b32 hardware NVFP4 unpacker (12x faster than scalar LUT!)
; Unpacks 4 low (or 4 high) NVFP4 nibbles from 4 packed bytes into <4 x i8> packed in i32
define internal i32 @ink_nvfp4_word_to_i8x4(i32 %w, i1 %hi) alwaysinline {
  %ws   = select i1 %hi, i32 4, i32 0
  %w0   = lshr i32 %w, %ws
  %msel = and i32 %w0, 117901063 ; 0x07070707
  %mags = call i32 @llvm.amdgcn.perm(i32 201852420, i32 50462976, i32 %msel)    ; hi=0x0C080604, lo=0x03020100
  %negs = call i32 @llvm.amdgcn.perm(i32 -185009412, i32 -33620224, i32 %msel)  ; hi=0xF4F8FAFC, lo=0xFDFEFF00
  %_s0  = lshr i32 %w0, 3
  %s1   = and i32 %_s0, 16843009 ; 0x01010101
  %mask = mul i32 %s1, 255
  %_a   = and i32 %negs, %mask
  %_nm  = xor i32 %mask, -1
  %_b   = and i32 %mags, %_nm
  %out  = or i32 %_a, %_b
  ret i32 %out
}

; ---------- Shared LDS scratch for Inkling 256T reductions ----------
@lds_ink_red  = internal addrspace(3) global [16 x float] undef, align 16
@lds_ink_gate = internal addrspace(3) global [64 x float] undef, align 16
@lds_ink_mix  = internal addrspace(3) global [64 x float] undef, align 16
@lds_ink_mix_r = internal addrspace(3) global [5 x [5 x [8 x float]]] undef, align 16

; ============================================================================
; 1. ink_embd_norm_w32: Q8_0 token_embd gather + RMSNorm(2304, 1e-6)
;    Grid: B * 256 (#2 = 256T = 8 waves, 9 Q8_0 blocks per wave = 72 blocks = 2304)
; ============================================================================
define amdgpu_kernel void @ink_embd_norm_w32(
    ptr addrspace(1) noalias readonly %embd_q8, ptr addrspace(1) noalias readonly %norm_w, ptr addrspace(1) noalias readonly %tok_ids, ptr addrspace(1) noalias %out, i32 %B) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %out_f16 = icmp slt i32 %B, 0
  %B_cnt   = and i32 %B, 2147483647
  %ok   = icmp ult i32 %wg, %B_cnt
  br i1 %ok, label %work, label %done

work:
  %wg64 = zext i32 %wg to i64
  %tp   = getelementptr inbounds i32, ptr addrspace(1) %tok_ids, i64 %wg64
  %tk   = load i32, ptr addrspace(1) %tp, align 4
  %tk64 = zext i32 %tk to i64
  ; Each row is 72 Q8_0 blocks * 34 bytes = 2448 bytes
  %row_off = mul nuw i64 %tk64, 2448
  %row_ptr = getelementptr inbounds i8, ptr addrspace(1) %embd_q8, i64 %row_off
  %lane64  = zext i32 %lane to i64
  %w_base  = mul nuw i32 %wave, 9
  br label %p1

p1:
  %k   = phi i32 [0, %work], [%kn, %p1]
  %ssq = phi float [0.0, %work], [%ssqn, %p1]
  %blk = add nuw i32 %w_base, %k
  %blk64 = zext i32 %blk to i64
  %boff = mul nuw i64 %blk64, 34
  %bp   = getelementptr inbounds i8, ptr addrspace(1) %row_ptr, i64 %boff
  %dh   = load half, ptr addrspace(1) %bp, align 2
  %df   = fpext half %dh to float
  %_t1 = add nuw i64 2, %lane64
  %qp   = getelementptr inbounds i8, ptr addrspace(1) %bp, i64 %_t1
  %qi8  = load i8, ptr addrspace(1) %qp, align 1
  %qf   = sitofp i8 %qi8 to float
  %val  = fmul float %qf, %df
  %ssqn = call float @llvm.fma.f32(float %val, float %val, float %ssq)
  %kn   = add nuw i32 %k, 1
  %c1   = icmp ult i32 %kn, 9
  br i1 %c1, label %p1, label %red1

red1:
  %ws = call float @w32_sum(float %ssqn)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st_w, label %bar1

st_w:
  %w64 = zext i32 %wave to i64
  %lp  = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %lp, align 4
  br label %bar1

bar1:
  call void @wg_barrier()
  %s0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 0), align 4
  %s1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 1), align 4
  %s2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 2), align 4
  %s3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 3), align 4
  %s4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 4), align 4
  %s5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 5), align 4
  %s6 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 6), align 4
  %s7 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 7), align 4
  %t01 = fadd float %s0, %s1
  %t23 = fadd float %s2, %s3
  %t45 = fadd float %s4, %s5
  %t67 = fadd float %s6, %s7
  %t03 = fadd float %t01, %t23
  %t47 = fadd float %t45, %t67
  %tot = fadd float %t03, %t47
  %mean = fmul float %tot, 0x3F3C71C720000000 ; 1 / 2304.0
  %meps = fadd float %mean, 0x3EB0C6F7A0000000 ; 1e-6
  %sq   = call float @llvm.sqrt.f32(float %meps)
  %inv  = call float @llvm.amdgcn.rcp.f32(float %sq)
  %out_base = mul nuw i64 %wg64, 2304
  br label %p2

p2:
  %k2   = phi i32 [0, %bar1], [%k2n, %p2_nx]
  %blk2 = add nuw i32 %w_base, %k2
  %blk2_64 = zext i32 %blk2 to i64
  %boff2 = mul nuw i64 %blk2_64, 34
  %bp2   = getelementptr inbounds i8, ptr addrspace(1) %row_ptr, i64 %boff2
  %dh2   = load half, ptr addrspace(1) %bp2, align 2
  %df2   = fpext half %dh2 to float
  %_t2 = add nuw i64 2, %lane64
  %qp2   = getelementptr inbounds i8, ptr addrspace(1) %bp2, i64 %_t2
  %qi8_2 = load i8, ptr addrspace(1) %qp2, align 1
  %qf2   = sitofp i8 %qi8_2 to float
  %v2    = fmul float %qf2, %df2
  %_t3 = shl nuw i64 %blk2_64, 5
  %didx  = add nuw i64 %_t3, %lane64
  %nwp   = getelementptr inbounds float, ptr addrspace(1) %norm_w, i64 %didx
  %nw    = load float, ptr addrspace(1) %nwp, align 4
  %vnorm = fmul float %v2, %inv
  %vout  = fmul float %vnorm, %nw
  %oidx  = add nuw i64 %out_base, %didx
  br i1 %out_f16, label %p2_h, label %p2_f
p2_h:
  %vh    = fptrunc float %vout to half
  %oph   = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oidx
  store half %vh, ptr addrspace(1) %oph, align 2
  br label %p2_nx
p2_f:
  %op    = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oidx
  store float %vout, ptr addrspace(1) %op, align 4
  br label %p2_nx
p2_nx:
  %k2n   = add nuw i32 %k2, 1
  %c2    = icmp ult i32 %k2n, 9
  br i1 %c2, label %p2, label %done

done:
  ret void
}

; ============================================================================
; 2. ink_attnres_mix_w32: Fused Block-Attention Residual Depth Mixer (X3a b128!)
;    states[0..n_blocks-1] from block_ptrs, states[n_blocks] = cur
;    queries: [n_q, 2304] F32 (n_q in 1..4), out: [n_q, B, 2304] F32
;    Grid: B * 192 (#9 = 192T = 6 waves x 3 float4 = 576 float4 = 2304 floats)
; ============================================================================
%f4x3_t = type { <4 x float>, <4 x float>, <4 x float> }

define internal fastcc float @ink_f4_dot(<4 x float> %a, <4 x float> %b) alwaysinline {
  %m  = fmul <4 x float> %a, %b
  %e0 = extractelement <4 x float> %m, i32 0
  %e1 = extractelement <4 x float> %m, i32 1
  %e2 = extractelement <4 x float> %m, i32 2
  %e3 = extractelement <4 x float> %m, i32 3
  %s0 = fadd float %e0, %e1
  %s1 = fadd float %e2, %e3
  %s  = fadd float %s0, %s1
  ret float %s
}

define internal fastcc <4 x float> @ink_ld_bf16x4(ptr addrspace(1) %p) alwaysinline {
  %h4 = load <4 x half>, ptr addrspace(1) %p, align 8
  %f4 = fpext <4 x half> %h4 to <4 x float>
  ret <4 x float> %f4
}

define internal fastcc %f4x3_t @ink_ar_load_m(
    ptr addrspace(1) %block_ptrs, ptr addrspace(1) %cur, ptr addrspace(1) %queries,
    i64 %tok_off, i32 %tid, i32 %wave, i32 %lane, i32 %m, i32 %n_blocks, i32 %n_q, i1 %cur_bf16) alwaysinline {
entry:
  %t64    = zext i32 %tid to i64
  %t4     = shl nuw i64 %t64, 2
  %is_cur = icmp eq i32 %m, %n_blocks
  br i1 %is_cur, label %use_c, label %use_b
use_c:
  br i1 %cur_bf16, label %ld_bf_c, label %ld_f32
ld_bf_c:
  br label %ld_bf
use_b:
  %m64 = zext i32 %m to i64
  %bpp = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %block_ptrs, i64 %m64
  %bp  = load ptr addrspace(1), ptr addrspace(1) %bpp, align 8
  br label %ld_bf
ld_bf:
  %sb_b = phi ptr addrspace(1) [%cur, %ld_bf_c], [%bp, %use_b]
  %bp_t = getelementptr inbounds i16, ptr addrspace(1) %sb_b, i64 %tok_off
  %bp0  = getelementptr inbounds i16, ptr addrspace(1) %bp_t, i64 %t4
  %bp1  = getelementptr inbounds i16, ptr addrspace(1) %bp0, i64 768
  %bp2  = getelementptr inbounds i16, ptr addrspace(1) %bp0, i64 1536
  %bv0  = call fastcc <4 x float> @ink_ld_bf16x4(ptr addrspace(1) %bp0)
  %bv1  = call fastcc <4 x float> @ink_ld_bf16x4(ptr addrspace(1) %bp1)
  %bv2  = call fastcc <4 x float> @ink_ld_bf16x4(ptr addrspace(1) %bp2)
  br label %go
ld_f32:
  %sptr = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %tok_off
  %p0   = getelementptr inbounds float, ptr addrspace(1) %sptr, i64 %t4
  %p1   = getelementptr inbounds float, ptr addrspace(1) %p0, i64 768
  %p2   = getelementptr inbounds float, ptr addrspace(1) %p0, i64 1536
  %fv0  = load <4 x float>, ptr addrspace(1) %p0, align 16
  %fv1  = load <4 x float>, ptr addrspace(1) %p1, align 16
  %fv2  = load <4 x float>, ptr addrspace(1) %p2, align 16
  br label %go
go:
  %v0 = phi <4 x float> [%bv0, %ld_bf], [%fv0, %ld_f32]
  %v1 = phi <4 x float> [%bv1, %ld_bf], [%fv1, %ld_f32]
  %v2 = phi <4 x float> [%bv2, %ld_bf], [%fv2, %ld_f32]

  %sq0 = fmul <4 x float> %v0, %v0
  %sq1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %v1, <4 x float> %v1, <4 x float> %sq0)
  %sq2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %v2, <4 x float> %v2, <4 x float> %sq1)
  %se0 = extractelement <4 x float> %sq2, i32 0
  %se1 = extractelement <4 x float> %sq2, i32 1
  %se2 = extractelement <4 x float> %sq2, i32 2
  %se3 = extractelement <4 x float> %sq2, i32 3
  %ss0 = fadd float %se0, %se1
  %ss1 = fadd float %se2, %se3
  %ss  = fadd float %ss0, %ss1
  %ws  = call float @w32_sum(float %ss)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %st_s, label %ql_pre
st_s:
  %sp = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 0, i32 %wave
  store float %ws, ptr addrspace(3) %sp, align 4
  br label %ql_pre
ql_pre:
  br label %ql
ql:
  %q    = phi i32 [0, %ql_pre], [%qn, %ql_next]
  %q64  = zext i32 %q to i64
  %qoff = mul nuw i64 %q64, 2304
  %qbo  = add nuw i64 %qoff, %t4
  %qp0  = getelementptr inbounds float, ptr addrspace(1) %queries, i64 %qbo
  %qp1  = getelementptr inbounds float, ptr addrspace(1) %qp0, i64 768
  %qp2  = getelementptr inbounds float, ptr addrspace(1) %qp0, i64 1536
  %q0v  = load <4 x float>, ptr addrspace(1) %qp0, align 16
  %q1v  = load <4 x float>, ptr addrspace(1) %qp1, align 16
  %q2v  = load <4 x float>, ptr addrspace(1) %qp2, align 16
  %dv0  = fmul <4 x float> %v0, %q0v
  %dv1  = call <4 x float> @llvm.fma.v4f32(<4 x float> %v1, <4 x float> %q1v, <4 x float> %dv0)
  %dv2  = call <4 x float> @llvm.fma.v4f32(<4 x float> %v2, <4 x float> %q2v, <4 x float> %dv1)
  %de0  = extractelement <4 x float> %dv2, i32 0
  %de1  = extractelement <4 x float> %dv2, i32 1
  %de2  = extractelement <4 x float> %dv2, i32 2
  %de3  = extractelement <4 x float> %dv2, i32 3
  %ds0  = fadd float %de0, %de1
  %ds1  = fadd float %de2, %de3
  %ds   = fadd float %ds0, %ds1
  %dw   = call float @w32_sum(float %ds)
  br i1 %l0, label %st_d, label %ql_next
st_d:
  %q1p = add nuw i32 %q, 1
  %dp  = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %q1p, i32 %wave
  store float %dw, ptr addrspace(3) %dp, align 4
  br label %ql_next
ql_next:
  %qn = add nuw i32 %q, 1
  %cq = icmp ult i32 %qn, %n_q
  br i1 %cq, label %ql, label %ret_v
ret_v:
  %r0 = insertvalue %f4x3_t undef, <4 x float> %v0, 0
  %r1 = insertvalue %f4x3_t %r0,   <4 x float> %v1, 1
  %r2 = insertvalue %f4x3_t %r1,   <4 x float> %v2, 2
  ret %f4x3_t %r2
}

define internal fastcc float @ink_ar_sum6(i32 %m, i32 %s) alwaysinline {
  %p0 = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %s, i32 0
  %p1 = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %s, i32 1
  %p2 = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %s, i32 2
  %p3 = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %s, i32 3
  %p4 = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %s, i32 4
  %p5 = getelementptr inbounds [5 x [5 x [8 x float]]], ptr addrspace(3) @lds_ink_mix_r, i32 0, i32 %m, i32 %s, i32 5
  %v0 = load float, ptr addrspace(3) %p0, align 4
  %v1 = load float, ptr addrspace(3) %p1, align 4
  %v2 = load float, ptr addrspace(3) %p2, align 4
  %v3 = load float, ptr addrspace(3) %p3, align 4
  %v4 = load float, ptr addrspace(3) %p4, align 4
  %v5 = load float, ptr addrspace(3) %p5, align 4
  %a0 = fadd float %v0, %v1
  %a1 = fadd float %v2, %v3
  %a2 = fadd float %v4, %v5
  %b0 = fadd float %a0, %a1
  %rt = fadd float %b0, %a2
  ret float %rt
}

define internal fastcc void @ink_ar_write3(
    ptr addrspace(1) %out_q, i32 %tid,
    %f4x3_t %b0, %f4x3_t %b1, %f4x3_t %b2, %f4x3_t %b3, %f4x3_t %b4,
    float %w0, float %w1, float %w2, float %w3, float %w4, i1 %out_f16) alwaysinline {
  %t64 = zext i32 %tid to i64
  %t4  = shl nuw i64 %t64, 2
  %op0 = getelementptr inbounds float, ptr addrspace(1) %out_q, i64 %t4
  %w0s = insertelement <4 x float> undef, float %w0, i32 0
  %w0v = shufflevector <4 x float> %w0s, <4 x float> undef, <4 x i32> zeroinitializer
  %w1s = insertelement <4 x float> undef, float %w1, i32 0
  %w1v = shufflevector <4 x float> %w1s, <4 x float> undef, <4 x i32> zeroinitializer
  %w2s = insertelement <4 x float> undef, float %w2, i32 0
  %w2v = shufflevector <4 x float> %w2s, <4 x float> undef, <4 x i32> zeroinitializer
  %w3s = insertelement <4 x float> undef, float %w3, i32 0
  %w3v = shufflevector <4 x float> %w3s, <4 x float> undef, <4 x i32> zeroinitializer
  %w4s = insertelement <4 x float> undef, float %w4, i32 0
  %w4v = shufflevector <4 x float> %w4s, <4 x float> undef, <4 x i32> zeroinitializer

  %a00 = extractvalue %f4x3_t %b0, 0
  %a10 = extractvalue %f4x3_t %b1, 0
  %a20 = extractvalue %f4x3_t %b2, 0
  %a30 = extractvalue %f4x3_t %b3, 0
  %a40 = extractvalue %f4x3_t %b4, 0
  %y00 = fmul <4 x float> %a00, %w0v
  %y10 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a10, <4 x float> %w1v, <4 x float> %y00)
  %y20 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a20, <4 x float> %w2v, <4 x float> %y10)
  %y30 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a30, <4 x float> %w3v, <4 x float> %y20)
  %y40 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a40, <4 x float> %w4v, <4 x float> %y30)
  %a01 = extractvalue %f4x3_t %b0, 1
  %a11 = extractvalue %f4x3_t %b1, 1
  %a21 = extractvalue %f4x3_t %b2, 1
  %a31 = extractvalue %f4x3_t %b3, 1
  %a41 = extractvalue %f4x3_t %b4, 1
  %y01 = fmul <4 x float> %a01, %w0v
  %y11 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a11, <4 x float> %w1v, <4 x float> %y01)
  %y21 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a21, <4 x float> %w2v, <4 x float> %y11)
  %y31 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a31, <4 x float> %w3v, <4 x float> %y21)
  %y41 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a41, <4 x float> %w4v, <4 x float> %y31)
  %a02 = extractvalue %f4x3_t %b0, 2
  %a12 = extractvalue %f4x3_t %b1, 2
  %a22 = extractvalue %f4x3_t %b2, 2
  %a32 = extractvalue %f4x3_t %b3, 2
  %a42 = extractvalue %f4x3_t %b4, 2
  %y02 = fmul <4 x float> %a02, %w0v
  %y12 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a12, <4 x float> %w1v, <4 x float> %y02)
  %y22 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a22, <4 x float> %w2v, <4 x float> %y12)
  %y32 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a32, <4 x float> %w3v, <4 x float> %y22)
  %y42 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a42, <4 x float> %w4v, <4 x float> %y32)
  br i1 %out_f16, label %wr_h, label %wr_f
wr_h:
  %oh0 = getelementptr inbounds half, ptr addrspace(1) %out_q, i64 %t4
  %oh1 = getelementptr inbounds half, ptr addrspace(1) %oh0, i64 768
  %oh2 = getelementptr inbounds half, ptr addrspace(1) %oh0, i64 1536
  %h40 = fptrunc <4 x float> %y40 to <4 x half>
  %h41 = fptrunc <4 x float> %y41 to <4 x half>
  %h42 = fptrunc <4 x float> %y42 to <4 x half>
  store <4 x half> %h40, ptr addrspace(1) %oh0, align 8
  store <4 x half> %h41, ptr addrspace(1) %oh1, align 8
  store <4 x half> %h42, ptr addrspace(1) %oh2, align 8
  ret void
wr_f:
  %op1 = getelementptr inbounds float, ptr addrspace(1) %op0, i64 768
  %op2 = getelementptr inbounds float, ptr addrspace(1) %op0, i64 1536
  store <4 x float> %y40, ptr addrspace(1) %op0, align 16
  store <4 x float> %y41, ptr addrspace(1) %op1, align 16
  store <4 x float> %y42, ptr addrspace(1) %op2, align 16
  ret void
}

; 1-Pass Register-Cached AttnRes Mix (M <= 5, n_q <= 4):
; Reads EVERY history block EXACTLY ONCE via b128 (3x fewer loads/stores) & uses ONLY 2 barriers!
define amdgpu_kernel void @ink_attnres_rmsnorm_f16_w32(
    ptr addrspace(1) noalias readonly %block_ptrs, ptr addrspace(1) noalias readonly %cur,
    ptr addrspace(1) noalias readonly %queries, ptr addrspace(1) noalias readonly %norm_w,
    ptr addrspace(1) noalias %out, i32 %n_blocks, i32 %n_q, i32 %B) #9 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done

work:
  %wg64    = zext i32 %wg to i64
  %tok_off = mul nuw i64 %wg64, 2304
  %nb_cnt  = and i32 %n_blocks, 255
  %cb_bit  = and i32 %n_blocks, 256
  %cur_bf  = icmp ne i32 %cb_bit, 0
  %of_bit  = and i32 %n_blocks, 512
  %ar_of16 = icmp ne i32 %of_bit, 0
  %M       = add nuw i32 %nb_cnt, 1

  %b0 = call fastcc %f4x3_t @ink_ar_load_m(ptr addrspace(1) %block_ptrs, ptr addrspace(1) %cur, ptr addrspace(1) %queries, i64 %tok_off, i32 %tid, i32 %wave, i32 %lane, i32 0, i32 %nb_cnt, i32 %n_q, i1 %cur_bf)
  %has1 = icmp ugt i32 %M, 1
  br i1 %has1, label %ld1, label %ld1_j
ld1:
  %b1_v = call fastcc %f4x3_t @ink_ar_load_m(ptr addrspace(1) %block_ptrs, ptr addrspace(1) %cur, ptr addrspace(1) %queries, i64 %tok_off, i32 %tid, i32 %wave, i32 %lane, i32 1, i32 %nb_cnt, i32 %n_q, i1 %cur_bf)
  br label %ld1_j
ld1_j:
  %b1 = phi %f4x3_t [zeroinitializer, %work], [%b1_v, %ld1]
  %has2 = icmp ugt i32 %M, 2
  br i1 %has2, label %ld2, label %ld2_j
ld2:
  %b2_v = call fastcc %f4x3_t @ink_ar_load_m(ptr addrspace(1) %block_ptrs, ptr addrspace(1) %cur, ptr addrspace(1) %queries, i64 %tok_off, i32 %tid, i32 %wave, i32 %lane, i32 2, i32 %nb_cnt, i32 %n_q, i1 %cur_bf)
  br label %ld2_j
ld2_j:
  %b2 = phi %f4x3_t [zeroinitializer, %ld1_j], [%b2_v, %ld2]
  %has3 = icmp ugt i32 %M, 3
  br i1 %has3, label %ld3, label %ld3_j
ld3:
  %b3_v = call fastcc %f4x3_t @ink_ar_load_m(ptr addrspace(1) %block_ptrs, ptr addrspace(1) %cur, ptr addrspace(1) %queries, i64 %tok_off, i32 %tid, i32 %wave, i32 %lane, i32 3, i32 %nb_cnt, i32 %n_q, i1 %cur_bf)
  br label %ld3_j
ld3_j:
  %b3 = phi %f4x3_t [zeroinitializer, %ld2_j], [%b3_v, %ld3]
  %has4 = icmp ugt i32 %M, 4
  br i1 %has4, label %ld4, label %ld4_j
ld4:
  %b4_v = call fastcc %f4x3_t @ink_ar_load_m(ptr addrspace(1) %block_ptrs, ptr addrspace(1) %cur, ptr addrspace(1) %queries, i64 %tok_off, i32 %tid, i32 %wave, i32 %lane, i32 4, i32 %nb_cnt, i32 %n_q, i1 %cur_bf)
  br label %ld4_j
ld4_j:
  %b4 = phi %f4x3_t [zeroinitializer, %ld3_j], [%b4_v, %ld4]

  ; Barrier #1: all wave reductions ready in @lds_ink_mix_r
  call void @wg_barrier()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %t0_inv, label %sm_bar

t0_inv:
  br label %inv_l
inv_l:
  %mi   = phi i32 [0, %t0_inv], [%min, %inv_l]
  %ssq  = call fastcc float @ink_ar_sum6(i32 %mi, i32 0)
  %rmn  = fmul float %ssq, 0x3F3C71C720000000
  %rmep = fadd float %rmn, 0x3EB0C6F7A0000000
  %rsq  = call float @llvm.sqrt.f32(float %rmep)
  %invm = call float @llvm.amdgcn.rcp.f32(float %rsq)
  %mi64 = zext i32 %mi to i64
  %ip   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %mi64
  store float %invm, ptr addrspace(3) %ip, align 4
  %min  = add nuw i32 %mi, 1
  %cmi  = icmp ult i32 %min, %M
  br i1 %cmi, label %inv_l, label %sm_q_pre

sm_q_pre:
  br label %sm_q_loop

sm_q_loop:
  %sq_i  = phi i32 [0, %sm_q_pre], [%sq_in, %sm_q_next]
  %sq_s  = add nuw i32 %sq_i, 1
  %_t17  = shl nuw i32 %sq_i, 3
  %qbase = add nuw i32 16, %_t17
  br label %sm_sc

sm_sc:
  %km  = phi i32 [0, %sm_q_loop], [%kmn, %sm_sc]
  %mx  = phi float [-1.0e30, %sm_q_loop], [%mxn, %sm_sc]
  %dt  = call fastcc float @ink_ar_sum6(i32 %km, i32 %sq_s)
  %km64 = zext i32 %km to i64
  %imp0 = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %km64
  %imv0 = load float, ptr addrspace(3) %imp0, align 4
  %sc0  = fmul float %dt, %imv0
  %sc1  = fmul float %sc0, 0x3F95555560000000 ; 1/48.0
  %_t18 = add nuw i32 %qbase, %km
  %sidx = zext i32 %_t18 to i64
  %scp  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %sidx
  store float %sc1, ptr addrspace(3) %scp, align 4
  %mxn  = call float @llvm.maxnum.f32(float %mx, float %sc1)
  %kmn  = add nuw i32 %km, 1
  %ckm  = icmp ult i32 %kmn, %M
  br i1 %ckm, label %sm_sc, label %sm_exp

sm_exp:
  %ke  = phi i32 [0, %sm_sc], [%ken, %sm_exp]
  %se  = phi float [0.0, %sm_sc], [%sen, %sm_exp]
  %_t19 = add nuw i32 %qbase, %ke
  %eidx = zext i32 %_t19 to i64
  %ep  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %eidx
  %ev0 = load float, ptr addrspace(3) %ep, align 4
  %ed  = fsub float %ev0, %mxn
  %ex  = call float @fast_exp(float %ed)
  store float %ex, ptr addrspace(3) %ep, align 4
  %sen = fadd float %se, %ex
  %ken = add nuw i32 %ke, 1
  %cke = icmp ult i32 %ken, %M
  br i1 %cke, label %sm_exp, label %sm_norm

sm_norm:
  %inv_se = call float @llvm.amdgcn.rcp.f32(float %sen)
  br label %sm_nloop

sm_nloop:
  %kn2  = phi i32 [0, %sm_norm], [%kn2n, %sm_nloop]
  %_t20 = add nuw i32 %qbase, %kn2
  %nidx = zext i32 %_t20 to i64
  %np   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %nidx
  %nv0  = load float, ptr addrspace(3) %np, align 4
  %kn64 = zext i32 %kn2 to i64
  %im_p = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %kn64
  %im_v = load float, ptr addrspace(3) %im_p, align 4
  %_t22 = fmul float %nv0, %inv_se
  %wt   = fmul float %_t22, %im_v
  store float %wt, ptr addrspace(3) %np, align 4
  %kn2n = add nuw i32 %kn2, 1
  %ckn2 = icmp ult i32 %kn2n, %M
  br i1 %ckn2, label %sm_nloop, label %sm_zero_rest

sm_zero_rest:
  %kz  = phi i32 [%M, %sm_nloop], [%kzn, %sm_zero_b]
  %ckz = icmp ult i32 %kz, 5
  br i1 %ckz, label %sm_zero_b, label %sm_q_next
sm_zero_b:
  %_tz = add nuw i32 %qbase, %kz
  %zidx = zext i32 %_tz to i64
  %zp  = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 %zidx
  store float 0.0, ptr addrspace(3) %zp, align 4
  %kzn = add nuw i32 %kz, 1
  br label %sm_zero_rest

sm_q_next:
  %sq_in = add nuw i32 %sq_i, 1
  %csq = icmp ult i32 %sq_in, %n_q
  br i1 %csq, label %sm_q_loop, label %sm_bar

sm_bar:
  ; Barrier #2: all softmax*inv_rms weights ready in @lds_ink_mix
  call void @wg_barrier()
  %do_rn = icmp ne ptr addrspace(1) %norm_w, null
  br i1 %do_rn, label %rn_path, label %out_q_pre

out_q_pre:
  %B64 = zext i32 %B to i64
  %q_stride = mul nuw i64 %B64, 2304
  br label %out_q

out_q:
  %oq    = phi i32 [0, %out_q_pre], [%oqn, %out_q]
  %oq64  = zext i32 %oq to i64
  %_t23  = mul nuw i64 %oq64, %q_stride
  %ob_q  = add nuw i64 %_t23, %tok_off
  %optrf = getelementptr inbounds float, ptr addrspace(1) %out, i64 %ob_q
  %optrh = getelementptr inbounds half,  ptr addrspace(1) %out, i64 %ob_q
  %optr  = select i1 %ar_of16, ptr addrspace(1) %optrh, ptr addrspace(1) %optrf
  %_t24  = shl nuw i32 %oq, 3
  %wb0   = add nuw i32 16, %_t24
  %wb1   = add nuw i32 %wb0, 1
  %wb2   = add nuw i32 %wb0, 2
  %wb3   = add nuw i32 %wb0, 3
  %wb4   = add nuw i32 %wb0, 4
  %wp0   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i32 0, i32 %wb0
  %wp1   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i32 0, i32 %wb1
  %wp2   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i32 0, i32 %wb2
  %wp3   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i32 0, i32 %wb3
  %wp4   = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i32 0, i32 %wb4
  %w0m   = load float, ptr addrspace(3) %wp0, align 4
  %w1m   = load float, ptr addrspace(3) %wp1, align 4
  %w2m   = load float, ptr addrspace(3) %wp2, align 4
  %w3m   = load float, ptr addrspace(3) %wp3, align 4
  %w4m   = load float, ptr addrspace(3) %wp4, align 4
  call fastcc void @ink_ar_write3(ptr addrspace(1) %optr, i32 %tid, %f4x3_t %b0, %f4x3_t %b1, %f4x3_t %b2, %f4x3_t %b3, %f4x3_t %b4, float %w0m, float %w1m, float %w2m, float %w3m, float %w4m, i1 %ar_of16)
  %oqn   = add nuw i32 %oq, 1
  %coq   = icmp ult i32 %oqn, %n_q
  br i1 %coq, label %out_q, label %done

rn_path:
  %w0 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 16), align 4
  %w1 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 17), align 4
  %w2 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 18), align 4
  %w3 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 19), align 4
  %w4 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 20), align 4
  %w0s = insertelement <4 x float> undef, float %w0, i32 0
  %w0v = shufflevector <4 x float> %w0s, <4 x float> undef, <4 x i32> zeroinitializer
  %w1s = insertelement <4 x float> undef, float %w1, i32 0
  %w1v = shufflevector <4 x float> %w1s, <4 x float> undef, <4 x i32> zeroinitializer
  %w2s = insertelement <4 x float> undef, float %w2, i32 0
  %w2v = shufflevector <4 x float> %w2s, <4 x float> undef, <4 x i32> zeroinitializer
  %w3s = insertelement <4 x float> undef, float %w3, i32 0
  %w3v = shufflevector <4 x float> %w3s, <4 x float> undef, <4 x i32> zeroinitializer
  %w4s = insertelement <4 x float> undef, float %w4, i32 0
  %w4v = shufflevector <4 x float> %w4s, <4 x float> undef, <4 x i32> zeroinitializer

  %a00 = extractvalue %f4x3_t %b0, 0
  %a10 = extractvalue %f4x3_t %b1, 0
  %a20 = extractvalue %f4x3_t %b2, 0
  %a30 = extractvalue %f4x3_t %b3, 0
  %a40 = extractvalue %f4x3_t %b4, 0
  %y00 = fmul <4 x float> %a00, %w0v
  %y10 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a10, <4 x float> %w1v, <4 x float> %y00)
  %y20 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a20, <4 x float> %w2v, <4 x float> %y10)
  %y30 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a30, <4 x float> %w3v, <4 x float> %y20)
  %y40 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a40, <4 x float> %w4v, <4 x float> %y30)

  %a01 = extractvalue %f4x3_t %b0, 1
  %a11 = extractvalue %f4x3_t %b1, 1
  %a21 = extractvalue %f4x3_t %b2, 1
  %a31 = extractvalue %f4x3_t %b3, 1
  %a41 = extractvalue %f4x3_t %b4, 1
  %y01 = fmul <4 x float> %a01, %w0v
  %y11 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a11, <4 x float> %w1v, <4 x float> %y01)
  %y21 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a21, <4 x float> %w2v, <4 x float> %y11)
  %y31 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a31, <4 x float> %w3v, <4 x float> %y21)
  %y41 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a41, <4 x float> %w4v, <4 x float> %y31)

  %a02 = extractvalue %f4x3_t %b0, 2
  %a12 = extractvalue %f4x3_t %b1, 2
  %a22 = extractvalue %f4x3_t %b2, 2
  %a32 = extractvalue %f4x3_t %b3, 2
  %a42 = extractvalue %f4x3_t %b4, 2
  %y02 = fmul <4 x float> %a02, %w0v
  %y12 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a12, <4 x float> %w1v, <4 x float> %y02)
  %y22 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a22, <4 x float> %w2v, <4 x float> %y12)
  %y32 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a32, <4 x float> %w3v, <4 x float> %y22)
  %y42 = call <4 x float> @llvm.fma.v4f32(<4 x float> %a42, <4 x float> %w4v, <4 x float> %y32)

  ; Fused RMSNorm in FP32 registers!
  %q0 = fmul <4 x float> %y40, %y40
  %q1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %y41, <4 x float> %y41, <4 x float> %q0)
  %q2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %y42, <4 x float> %y42, <4 x float> %q1)
  %qe0 = extractelement <4 x float> %q2, i32 0
  %qe1 = extractelement <4 x float> %q2, i32 1
  %qe2 = extractelement <4 x float> %q2, i32 2
  %qe3 = extractelement <4 x float> %q2, i32 3
  %qs0 = fadd float %qe0, %qe1
  %qs1 = fadd float %qe2, %qe3
  %qss = fadd float %qs0, %qs1
  %qws = call float @w32_sum(float %qss)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %st_rq, label %rq_bar
st_rq:
  %rq_p = getelementptr inbounds [64 x float], ptr addrspace(3) @lds_ink_mix, i32 0, i32 %wave
  store float %qws, ptr addrspace(3) %rq_p, align 4
  br label %rq_bar
rq_bar:
  call void @wg_barrier()
  %rw0 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 0), align 4
  %rw1 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 1), align 4
  %rw2 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 2), align 4
  %rw3 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 3), align 4
  %rw4 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 4), align 4
  %rw5 = load float, ptr addrspace(3) getelementptr inbounds ([64 x float], ptr addrspace(3) @lds_ink_mix, i64 0, i64 5), align 4
  %rs0 = fadd float %rw0, %rw1
  %rs1 = fadd float %rw2, %rw3
  %rs2 = fadd float %rw4, %rw5
  %rs3 = fadd float %rs0, %rs1
  %rtot = fadd float %rs3, %rs2
  %rm0 = fmul float %rtot, 0x3F3C71C720000000
  %re0 = fadd float %rm0, 0x3EB0C6F7A0000000
  %rq0 = call float @llvm.sqrt.f32(float %re0)
  %invr = call float @llvm.amdgcn.rcp.f32(float %rq0)
  %ir0 = insertelement <4 x float> undef, float %invr, i32 0
  %irv = shufflevector <4 x float> %ir0, <4 x float> undef, <4 x i32> zeroinitializer

  %t64 = zext i32 %tid to i64
  %t4  = shl nuw i64 %t64, 2
  %np0 = getelementptr inbounds float, ptr addrspace(1) %norm_w, i64 %t4
  %np1 = getelementptr inbounds float, ptr addrspace(1) %np0, i64 768
  %np2 = getelementptr inbounds float, ptr addrspace(1) %np0, i64 1536
  %nw0 = load <4 x float>, ptr addrspace(1) %np0, align 16
  %nw1 = load <4 x float>, ptr addrspace(1) %np1, align 16
  %nw2 = load <4 x float>, ptr addrspace(1) %np2, align 16
  %s0  = fmul <4 x float> %nw0, %irv
  %s1  = fmul <4 x float> %nw1, %irv
  %s2  = fmul <4 x float> %nw2, %irv
  %o0  = fmul <4 x float> %y40, %s0
  %o1  = fmul <4 x float> %y41, %s1
  %o2  = fmul <4 x float> %y42, %s2
  %h0  = fptrunc <4 x float> %o0 to <4 x half>
  %h1  = fptrunc <4 x float> %o1 to <4 x half>
  %h2  = fptrunc <4 x float> %o2 to <4 x half>
  %ob  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %tok_off
  %op0 = getelementptr inbounds half, ptr addrspace(1) %ob, i64 %t4
  %op1 = getelementptr inbounds half, ptr addrspace(1) %op0, i64 768
  %op2 = getelementptr inbounds half, ptr addrspace(1) %op0, i64 1536
  store <4 x half> %h0, ptr addrspace(1) %op0, align 8
  store <4 x half> %h1, ptr addrspace(1) %op1, align 8
  store <4 x half> %h2, ptr addrspace(1) %op2, align 8
  br label %done

done:
  ret void
}

; ============================================================================
; 3. ink_loop_ctrl_norm_w32: 1-Pass Register-Cached [norm(cur); norm(msg)] -> gate_in[B, 4608]
;    Grid: B * 192 (#9 = 192T = 6 waves x 3 float4 = b128!)
; ============================================================================
define amdgpu_kernel void @ink_loop_ctrl_norm_w32(
    ptr addrspace(1) noalias readonly %cur, ptr addrspace(1) noalias readonly %msg, ptr addrspace(1) noalias %gate_in, i32 %B) #9 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done

work:
  %wg64    = zext i32 %wg to i64
  %t64     = zext i32 %tid to i64
  %t4      = shl nuw i64 %t64, 2
  %in_off  = mul nuw i64 %wg64, 2304
  %out_off = mul nuw i64 %wg64, 4608
  %cptr0   = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %in_off
  %mptr0   = getelementptr inbounds float, ptr addrspace(1) %msg, i64 %in_off
  %gptr0   = getelementptr inbounds float, ptr addrspace(1) %gate_in, i64 %out_off
  %cptr    = getelementptr inbounds float, ptr addrspace(1) %cptr0, i64 %t4
  %mptr    = getelementptr inbounds float, ptr addrspace(1) %mptr0, i64 %t4
  %gptr    = getelementptr inbounds float, ptr addrspace(1) %gptr0, i64 %t4
  %cv0 = load <4 x float>, ptr addrspace(1) %cptr, align 16
  %mv0 = load <4 x float>, ptr addrspace(1) %mptr, align 16
  %cp1 = getelementptr inbounds float, ptr addrspace(1) %cptr, i64 768
  %cv1 = load <4 x float>, ptr addrspace(1) %cp1, align 16
  %mp1 = getelementptr inbounds float, ptr addrspace(1) %mptr, i64 768
  %mv1 = load <4 x float>, ptr addrspace(1) %mp1, align 16
  %cp2 = getelementptr inbounds float, ptr addrspace(1) %cptr, i64 1536
  %cv2 = load <4 x float>, ptr addrspace(1) %cp2, align 16
  %mp2 = getelementptr inbounds float, ptr addrspace(1) %mptr, i64 1536
  %mv2 = load <4 x float>, ptr addrspace(1) %mp2, align 16

  %sc0 = fmul <4 x float> %cv0, %cv0
  %sm0 = fmul <4 x float> %mv0, %mv0
  %sc1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %cv1, <4 x float> %cv1, <4 x float> %sc0)
  %sm1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %mv1, <4 x float> %mv1, <4 x float> %sm0)
  %sc2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %cv2, <4 x float> %cv2, <4 x float> %sc1)
  %sm2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %mv2, <4 x float> %mv2, <4 x float> %sm1)
  %ce0 = extractelement <4 x float> %sc2, i32 0
  %ce1 = extractelement <4 x float> %sc2, i32 1
  %ce2 = extractelement <4 x float> %sc2, i32 2
  %ce3 = extractelement <4 x float> %sc2, i32 3
  %cs0 = fadd float %ce0, %ce1
  %cs1 = fadd float %ce2, %ce3
  %cs  = fadd float %cs0, %cs1
  %me0 = extractelement <4 x float> %sm2, i32 0
  %me1 = extractelement <4 x float> %sm2, i32 1
  %me2 = extractelement <4 x float> %sm2, i32 2
  %me3 = extractelement <4 x float> %sm2, i32 3
  %ms0 = fadd float %me0, %me1
  %ms1 = fadd float %me2, %me3
  %ms  = fadd float %ms0, %ms1
  %wsc = call float @w32_sum(float %cs)
  %wsm = call float @w32_sum(float %ms)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %st, label %bar
st:
  %w64 = zext i32 %wave to i64
  %rcp = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w64
  store float %wsc, ptr addrspace(3) %rcp, align 4
  %w8  = add nuw i64 %w64, 8
  %rmp = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w8
  store float %wsm, ptr addrspace(3) %rmp, align 4
  br label %bar
bar:
  call void @wg_barrier()
  %c0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 0), align 4
  %c1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 1), align 4
  %c2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 2), align 4
  %c3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 3), align 4
  %c4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 4), align 4
  %c5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 5), align 4
  %ca0 = fadd float %c0, %c1
  %ca1 = fadd float %c2, %c3
  %ca2 = fadd float %c4, %c5
  %ca3 = fadd float %ca0, %ca1
  %ctot = fadd float %ca3, %ca2
  %cmn = fmul float %ctot, 0x3F3C71C720000000
  %cep = fadd float %cmn, 0x3EB0C6F7A0000000
  %csq = call float @llvm.sqrt.f32(float %cep)
  %invc = call float @llvm.amdgcn.rcp.f32(float %csq)
  %m0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 8), align 4
  %m1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 9), align 4
  %m2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 10), align 4
  %m3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 11), align 4
  %m4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 12), align 4
  %m5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 13), align 4
  %ma0 = fadd float %m0, %m1
  %ma1 = fadd float %m2, %m3
  %ma2 = fadd float %m4, %m5
  %ma3 = fadd float %ma0, %ma1
  %mtot = fadd float %ma3, %ma2
  %mmn = fmul float %mtot, 0x3F3C71C720000000
  %mep = fadd float %mmn, 0x3EB0C6F7A0000000
  %msq = call float @llvm.sqrt.f32(float %mep)
  %invm = call float @llvm.amdgcn.rcp.f32(float %msq)
  %ics = insertelement <4 x float> undef, float %invc, i32 0
  %icv = shufflevector <4 x float> %ics, <4 x float> undef, <4 x i32> zeroinitializer
  %ims = insertelement <4 x float> undef, float %invm, i32 0
  %imv = shufflevector <4 x float> %ims, <4 x float> undef, <4 x i32> zeroinitializer
  %oc0 = fmul <4 x float> %cv0, %icv
  store <4 x float> %oc0, ptr addrspace(1) %gptr, align 16
  %om0 = fmul <4 x float> %mv0, %imv
  %gm0 = getelementptr inbounds float, ptr addrspace(1) %gptr, i64 2304
  store <4 x float> %om0, ptr addrspace(1) %gm0, align 16
  %oc1 = fmul <4 x float> %cv1, %icv
  %gp1 = getelementptr inbounds float, ptr addrspace(1) %gptr, i64 768
  store <4 x float> %oc1, ptr addrspace(1) %gp1, align 16
  %om1 = fmul <4 x float> %mv1, %imv
  %gm1 = getelementptr inbounds float, ptr addrspace(1) %gptr, i64 3072
  store <4 x float> %om1, ptr addrspace(1) %gm1, align 16
  %oc2 = fmul <4 x float> %cv2, %icv
  %gp2 = getelementptr inbounds float, ptr addrspace(1) %gptr, i64 1536
  store <4 x float> %oc2, ptr addrspace(1) %gp2, align 16
  %om2 = fmul <4 x float> %mv2, %imv
  %gm2 = getelementptr inbounds float, ptr addrspace(1) %gptr, i64 3840
  store <4 x float> %om2, ptr addrspace(1) %gm2, align 16
  br label %done
done:
  ret void
}

; ============================================================================
; 3b. X6-Ink: ink_loop_ctrl_down_wmma_w32 — Fused RMSNorm(cur,msg) + FP16-WMMA ctrl_down [B,64]!
;     Eliminates 37.7 MB d_ctrl_in write + 37.7 MB read (-9.7 GB/chunk = -130 GB on Cold 27K!)
;     AND unlocks 100%-concurrent 3-way Q/K/V loop controllers even at B = 2048!
;     Grid: ((B + 31) / 32) * 128, WG = 128 (4 waves = 2M x 2N = 32M x 64N, 4.6 KB LDS = 4 WGs/CU!)
; ============================================================================
@lds_cd2_x = internal addrspace(3) global [2 x [32 x [4 x <8 x half>]]] undef, align 16
@lds_cd2_w = internal addrspace(3) global [2 x [64 x [4 x <8 x half>]]] undef, align 16

define internal fastcc <16 x half> @cd2_ld_x(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_x, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_x, i32 0, i32 %buf, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @cd2_ld_w(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 %buf, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

@lds_cd2_inv = internal addrspace(3) global [32 x float] undef, align 4

define internal fastcc float @cd2_ssq8(<8 x half> %h) alwaysinline {
  %a0 = shufflevector <8 x half> %h, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %a1 = shufflevector <8 x half> %h, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %a2 = shufflevector <8 x half> %h, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %a3 = shufflevector <8 x half> %h, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %d0 = call float @llvm.amdgcn.fdot2(<2 x half> %a0, <2 x half> %a0, float 0.0, i1 false)
  %d1 = call float @llvm.amdgcn.fdot2(<2 x half> %a1, <2 x half> %a1, float %d0, i1 false)
  %d2 = call float @llvm.amdgcn.fdot2(<2 x half> %a2, <2 x half> %a2, float %d1, i1 false)
  %d3 = call float @llvm.amdgcn.fdot2(<2 x half> %a3, <2 x half> %a3, float %d2, i1 false)
  ret float %d3
}

define internal fastcc <8 x float> @cd2_ld_inv8(i32 %wm16, i32 %half) alwaysinline {
  %r0 = add nuw i32 %wm16, 0
  %m0 = add nuw i32 %r0, %half
  %p0 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m0
  %s0 = load float, ptr addrspace(3) %p0, align 4
  %v0 = insertelement <8 x float> undef, float %s0, i32 0
  %r1 = add nuw i32 %wm16, 2
  %m1 = add nuw i32 %r1, %half
  %p1 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m1
  %s1 = load float, ptr addrspace(3) %p1, align 4
  %v1 = insertelement <8 x float> %v0, float %s1, i32 1
  %r2 = add nuw i32 %wm16, 4
  %m2 = add nuw i32 %r2, %half
  %p2 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m2
  %s2 = load float, ptr addrspace(3) %p2, align 4
  %v2 = insertelement <8 x float> %v1, float %s2, i32 2
  %r3 = add nuw i32 %wm16, 6
  %m3 = add nuw i32 %r3, %half
  %p3 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m3
  %s3 = load float, ptr addrspace(3) %p3, align 4
  %v3 = insertelement <8 x float> %v2, float %s3, i32 3
  %r4 = add nuw i32 %wm16, 8
  %m4 = add nuw i32 %r4, %half
  %p4 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m4
  %s4 = load float, ptr addrspace(3) %p4, align 4
  %v4 = insertelement <8 x float> %v3, float %s4, i32 4
  %r5 = add nuw i32 %wm16, 10
  %m5 = add nuw i32 %r5, %half
  %p5 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m5
  %s5 = load float, ptr addrspace(3) %p5, align 4
  %v5 = insertelement <8 x float> %v4, float %s5, i32 5
  %r6 = add nuw i32 %wm16, 12
  %m6 = add nuw i32 %r6, %half
  %p6 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m6
  %s6 = load float, ptr addrspace(3) %p6, align 4
  %v6 = insertelement <8 x float> %v5, float %s6, i32 6
  %r7 = add nuw i32 %wm16, 14
  %m7 = add nuw i32 %r7, %half
  %p7 = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %m7
  %s7 = load float, ptr addrspace(3) %p7, align 4
  %v7 = insertelement <8 x float> %v6, float %s7, i32 7
  ret <8 x float> %v7
}

define amdgpu_kernel void @ink_loop_ctrl_down_wmma_w32(
    ptr addrspace(1) noalias readonly %cur,
    ptr addrspace(1) noalias readonly %msg,
    ptr addrspace(1) noalias readonly %w_f16,
    ptr addrspace(1) noalias writeonly %out,
    i32 %B) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %m_wg = shl nuw i32 %wg, 5
  %Bm1  = sub nuw i32 %B, 1

  %r_x   = lshr i32 %tid, 2 ; 0..31
  %t4    = and i32 %tid, 3  ; 0..3
  %xc8   = shl nuw i32 %t4, 3
  %xc64  = zext i32 %xc8 to i64
  %xm_r  = add nuw i32 %m_wg, %r_x
  %xm_ok = icmp ult i32 %xm_r, %B
  %xm_c  = select i1 %xm_ok, i32 %xm_r, i32 %Bm1
  %xm64  = zext i32 %xm_c to i64
  %xb    = mul nuw i64 %xm64, 2304
  %xa    = add nuw i64 %xb, %xc64
  %cp0   = getelementptr inbounds half, ptr addrspace(1) %cur, i64 %xa
  %mp0   = getelementptr inbounds half, ptr addrspace(1) %msg, i64 %xa

  %rx_s  = lshr i32 %r_x, 1
  %x_sw  = and i32 %rx_s, 3
  %xsc   = xor i32 %t4, %x_sw

  %wr0   = add nuw i32 %r_x, 0
  %wr1   = add nuw i32 %r_x, 32
  %wr0_6 = zext i32 %wr0 to i64
  %wr1_6 = zext i32 %wr1 to i64
  %wb0   = mul nuw i64 %wr0_6, 4608
  %wb1   = mul nuw i64 %wr1_6, 4608
  %wa0   = add nuw i64 %wb0, %xc64
  %wa1   = add nuw i64 %wb1, %xc64
  %wp0   = getelementptr inbounds half, ptr addrspace(1) %w_f16, i64 %wa0
  %wp1   = getelementptr inbounds half, ptr addrspace(1) %w_f16, i64 %wa1

  %wm    = lshr i32 %wave, 1
  %wn    = and i32 %wave, 1
  %wm16  = shl nuw i32 %wm, 4
  %mla   = add nuw i32 %wm16, %col
  %wn32  = shl nuw i32 %wn, 5
  %nla   = add nuw i32 %wn32, %col
  %nlb   = add nuw i32 %nla, 16
  %col_s = lshr i32 %col, 1
  %c_sw  = and i32 %col_s, 3
  %rc0   = xor i32 0, %c_sw
  %rc1   = xor i32 1, %c_sw
  %rc2   = xor i32 2, %c_sw
  %rc3   = xor i32 3, %c_sw
  %is_t0 = icmp eq i32 %t4, 0

  ; === PASS A: cur[0..2303] @ W[0..2303] + online sum_sq(cur) in ONE pass! ===
  %px_c0 = load <8 x half>, ptr addrspace(1) %cp0, align 16
  %pw0_0 = load <8 x half>, ptr addrspace(1) %wp0, align 16
  %pw1_0 = load <8 x half>, ptr addrspace(1) %wp1, align 16
  %sc_p0 = call fastcc float @cd2_ssq8(<8 x half> %px_c0)
  %lx0   = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_x, i32 0, i32 0, i32 %r_x, i32 %xsc
  %lw0   = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 0, i32 %wr0, i32 %xsc
  %lw1   = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 0, i32 %wr1, i32 %xsc
  store <8 x half> %px_c0, ptr addrspace(3) %lx0, align 16
  store <8 x half> %pw0_0, ptr addrspace(3) %lw0, align 16
  store <8 x half> %pw1_0, ptr addrspace(3) %lw1, align 16
  call fastcc void @ink_wg_bar_lds()
  br label %kc_loop

kc_loop:
  %ki_c = phi i32 [0, %entry], [%kin_c, %kc_loop]
  %c0   = phi <8 x float> [zeroinitializer, %entry], [%c0_2, %kc_loop]
  %c1   = phi <8 x float> [zeroinitializer, %entry], [%c1_2, %kc_loop]
  %sc   = phi float [%sc_p0, %entry], [%sc_n, %kc_loop]
  %bc_c = and i32 %ki_c, 1
  %bn_c = xor i32 %bc_c, 1
  %kin_c = add nuw i32 %ki_c, 1
  %k64_c = zext i32 %kin_c to i64
  %ko_c  = shl nuw i64 %k64_c, 5
  %pxc_n = getelementptr inbounds half, ptr addrspace(1) %cp0, i64 %ko_c
  %gxc   = load <8 x half>, ptr addrspace(1) %pxc_n, align 16
  %pw0_c = getelementptr inbounds half, ptr addrspace(1) %wp0, i64 %ko_c
  %pw1_c = getelementptr inbounds half, ptr addrspace(1) %wp1, i64 %ko_c
  %gw0_c = load <8 x half>, ptr addrspace(1) %pw0_c, align 16
  %gw1_c = load <8 x half>, ptr addrspace(1) %pw1_c, align 16

  %xc0  = call fastcc <16 x half> @cd2_ld_x(i32 %bc_c, i32 %mla, i32 %rc0, i32 %rc1)
  %wc0a = call fastcc <16 x half> @cd2_ld_w(i32 %bc_c, i32 %nla, i32 %rc0, i32 %rc1)
  %wc0b = call fastcc <16 x half> @cd2_ld_w(i32 %bc_c, i32 %nlb, i32 %rc0, i32 %rc1)
  %c0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xc0, <16 x half> %wc0a, <8 x float> %c0)
  %c1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xc0, <16 x half> %wc0b, <8 x float> %c1)
  %xc1  = call fastcc <16 x half> @cd2_ld_x(i32 %bc_c, i32 %mla, i32 %rc2, i32 %rc3)
  %wc1a = call fastcc <16 x half> @cd2_ld_w(i32 %bc_c, i32 %nla, i32 %rc2, i32 %rc3)
  %wc1b = call fastcc <16 x half> @cd2_ld_w(i32 %bc_c, i32 %nlb, i32 %rc2, i32 %rc3)
  %c0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xc1, <16 x half> %wc1a, <8 x float> %c0_1)
  %c1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xc1, <16 x half> %wc1b, <8 x float> %c1_1)

  %sc_d = call fastcc float @cd2_ssq8(<8 x half> %gxc)
  %sc_n = fadd float %sc, %sc_d
  %lxc  = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_x, i32 0, i32 %bn_c, i32 %r_x, i32 %xsc
  %lwc0 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 %bn_c, i32 %wr0, i32 %xsc
  %lwc1 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 %bn_c, i32 %wr1, i32 %xsc
  store <8 x half> %gxc,   ptr addrspace(3) %lxc,  align 16
  store <8 x half> %gw0_c, ptr addrspace(3) %lwc0, align 16
  store <8 x half> %gw1_c, ptr addrspace(3) %lwc1, align 16
  call fastcc void @ink_wg_bar_lds()
  %mc_ok = icmp ult i32 %kin_c, 71
  br i1 %mc_ok, label %kc_loop, label %kc_done

kc_done:
  ; Final ki_c = 71 WMMA on buf=%bn_c (1), simultaneously preload msg[0] into buf=0!
  %px_m0 = load <8 x half>, ptr addrspace(1) %mp0, align 16
  %wpm0  = getelementptr inbounds half, ptr addrspace(1) %wp0, i64 2304
  %wpm1  = getelementptr inbounds half, ptr addrspace(1) %wp1, i64 2304
  %pwm0  = load <8 x half>, ptr addrspace(1) %wpm0, align 16
  %pwm1  = load <8 x half>, ptr addrspace(1) %wpm1, align 16

  %xlc0  = call fastcc <16 x half> @cd2_ld_x(i32 1, i32 %mla, i32 %rc0, i32 %rc1)
  %wlc0a = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nla, i32 %rc0, i32 %rc1)
  %wlc0b = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nlb, i32 %rc0, i32 %rc1)
  %lc0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xlc0, <16 x half> %wlc0a, <8 x float> %c0_2)
  %lc1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xlc0, <16 x half> %wlc0b, <8 x float> %c1_2)
  %xlc1  = call fastcc <16 x half> @cd2_ld_x(i32 1, i32 %mla, i32 %rc2, i32 %rc3)
  %wlc1a = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nla, i32 %rc2, i32 %rc3)
  %wlc1b = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nlb, i32 %rc2, i32 %rc3)
  %cc0   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xlc1, <16 x half> %wlc1a, <8 x float> %lc0_1)
  %cc1   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xlc1, <16 x half> %wlc1b, <8 x float> %lc1_1)

  ; Reduce sc across 4 lanes -> inv_rms(cur) -> store to @lds_cd2_inv[r_x] AND store msg[0] into buf=0!
  %cs1  = call float @w32_xor(float %sc_n, i32 1055)
  %cs2  = fadd float %sc_n, %cs1
  %cs3  = call float @w32_xor(float %cs2, i32 2079)
  %ctot = fadd float %cs2, %cs3
  %cmn  = fmul float %ctot, 0x3F3C71C720000000
  %cep  = fadd float %cmn, 0x3EB0C6F7A0000000
  %csq  = call float @llvm.sqrt.f32(float %cep)
  %invc = call float @llvm.amdgcn.rcp.f32(float %csq)
  br i1 %is_t0, label %st_ic, label %st_m0
st_ic:
  %pic = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %r_x
  store float %invc, ptr addrspace(3) %pic, align 4
  br label %st_m0
st_m0:
  %sm_p0 = call fastcc float @cd2_ssq8(<8 x half> %px_m0)
  store <8 x half> %px_m0, ptr addrspace(3) %lx0, align 16
  store <8 x half> %pwm0,  ptr addrspace(3) %lw0, align 16
  store <8 x half> %pwm1,  ptr addrspace(3) %lw1, align 16
  call fastcc void @ink_wg_bar_lds()

  %ic8  = call fastcc <8 x float> @cd2_ld_inv8(i32 %wm16, i32 %half)
  %cs0f = fmul <8 x float> %cc0, %ic8
  %cs1f = fmul <8 x float> %cc1, %ic8
  br label %km_loop

  ; === PASS B: msg[0..2303] @ W[2304..4607] + online sum_sq(msg) in ONE pass! ===
km_loop:
  %ki_m = phi i32 [0, %st_m0], [%kin_m, %km_loop]
  %m0   = phi <8 x float> [zeroinitializer, %st_m0], [%m0_2, %km_loop]
  %m1   = phi <8 x float> [zeroinitializer, %st_m0], [%m1_2, %km_loop]
  %sm   = phi float [%sm_p0, %st_m0], [%sm_n, %km_loop]
  %bc_m = and i32 %ki_m, 1
  %bn_m = xor i32 %bc_m, 1
  %kin_m = add nuw i32 %ki_m, 1
  %k64_m = zext i32 %kin_m to i64
  %ko_m  = shl nuw i64 %k64_m, 5
  %pxm_n = getelementptr inbounds half, ptr addrspace(1) %mp0, i64 %ko_m
  %gxm   = load <8 x half>, ptr addrspace(1) %pxm_n, align 16
  %pw0_m = getelementptr inbounds half, ptr addrspace(1) %wpm0, i64 %ko_m
  %pw1_m = getelementptr inbounds half, ptr addrspace(1) %wpm1, i64 %ko_m
  %gw0_m = load <8 x half>, ptr addrspace(1) %pw0_m, align 16
  %gw1_m = load <8 x half>, ptr addrspace(1) %pw1_m, align 16

  %xm0  = call fastcc <16 x half> @cd2_ld_x(i32 %bc_m, i32 %mla, i32 %rc0, i32 %rc1)
  %wm0a = call fastcc <16 x half> @cd2_ld_w(i32 %bc_m, i32 %nla, i32 %rc0, i32 %rc1)
  %wm0b = call fastcc <16 x half> @cd2_ld_w(i32 %bc_m, i32 %nlb, i32 %rc0, i32 %rc1)
  %m0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xm0, <16 x half> %wm0a, <8 x float> %m0)
  %m1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xm0, <16 x half> %wm0b, <8 x float> %m1)
  %xm1  = call fastcc <16 x half> @cd2_ld_x(i32 %bc_m, i32 %mla, i32 %rc2, i32 %rc3)
  %wm1a = call fastcc <16 x half> @cd2_ld_w(i32 %bc_m, i32 %nla, i32 %rc2, i32 %rc3)
  %wm1b = call fastcc <16 x half> @cd2_ld_w(i32 %bc_m, i32 %nlb, i32 %rc2, i32 %rc3)
  %m0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xm1, <16 x half> %wm1a, <8 x float> %m0_1)
  %m1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xm1, <16 x half> %wm1b, <8 x float> %m1_1)

  %sm_d = call fastcc float @cd2_ssq8(<8 x half> %gxm)
  %sm_n = fadd float %sm, %sm_d
  %lxm  = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_x, i32 0, i32 %bn_m, i32 %r_x, i32 %xsc
  %lwm0 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 %bn_m, i32 %wr0, i32 %xsc
  %lwm1 = getelementptr inbounds [2 x [64 x [4 x <8 x half>]]], ptr addrspace(3) @lds_cd2_w, i32 0, i32 %bn_m, i32 %wr1, i32 %xsc
  store <8 x half> %gxm,   ptr addrspace(3) %lxm,  align 16
  store <8 x half> %gw0_m, ptr addrspace(3) %lwm0, align 16
  store <8 x half> %gw1_m, ptr addrspace(3) %lwm1, align 16
  call fastcc void @ink_wg_bar_lds()
  %mm_ok = icmp ult i32 %kin_m, 71
  br i1 %mm_ok, label %km_loop, label %k_last

k_last:
  %kx0   = call fastcc <16 x half> @cd2_ld_x(i32 1, i32 %mla, i32 %rc0, i32 %rc1)
  %kwa0  = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nla, i32 %rc0, i32 %rc1)
  %kwb0  = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nlb, i32 %rc0, i32 %rc1)
  %lm0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kx0, <16 x half> %kwa0, <8 x float> %m0_2)
  %lm1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kx0, <16 x half> %kwb0, <8 x float> %m1_2)
  %kx1   = call fastcc <16 x half> @cd2_ld_x(i32 1, i32 %mla, i32 %rc2, i32 %rc3)
  %kwa1  = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nla, i32 %rc2, i32 %rc3)
  %kwb1  = call fastcc <16 x half> @cd2_ld_w(i32 1, i32 %nlb, i32 %rc2, i32 %rc3)
  %cm0   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kx1, <16 x half> %kwa1, <8 x float> %lm0_1)
  %cm1   = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kx1, <16 x half> %kwb1, <8 x float> %lm1_1)

  %ms1  = call float @w32_xor(float %sm_n, i32 1055)
  %ms2  = fadd float %sm_n, %ms1
  %ms3  = call float @w32_xor(float %ms2, i32 2079)
  %mtot = fadd float %ms2, %ms3
  %mmn  = fmul float %mtot, 0x3F3C71C720000000
  %mep  = fadd float %mmn, 0x3EB0C6F7A0000000
  %msq  = call float @llvm.sqrt.f32(float %mep)
  %invm = call float @llvm.amdgcn.rcp.f32(float %msq)
  br i1 %is_t0, label %st_im, label %st_im_j
st_im:
  %pim = getelementptr inbounds [32 x float], ptr addrspace(3) @lds_cd2_inv, i32 0, i32 %r_x
  store float %invm, ptr addrspace(3) %pim, align 4
  br label %st_im_j
st_im_j:
  call fastcc void @ink_wg_bar_lds()
  %im8 = call fastcc <8 x float> @cd2_ld_inv8(i32 %wm16, i32 %half)
  %fc0 = call <8 x float> @llvm.fma.v8f32(<8 x float> %cm0, <8 x float> %im8, <8 x float> %cs0f)
  %fc1 = call <8 x float> @llvm.fma.v8f32(<8 x float> %cm1, <8 x float> %im8, <8 x float> %cs1f)

  %m_b0  = add nuw i32 %m_wg, %wm16
  %na64  = zext i32 %nla to i64
  %nb64  = zext i32 %nlb to i64
  br label %st_loop
st_loop:
  %ei   = phi i32 [0, %st_im_j], [%ein, %st_next]
  %e2   = shl nuw i32 %ei, 1
  %em0  = add nuw i32 %m_b0, %e2
  %em   = add nuw i32 %em0, %half
  %eok  = icmp ult i32 %em, %B
  br i1 %eok, label %st_do, label %st_next
st_do:
  %em64 = zext i32 %em to i64
  %eb   = shl nuw i64 %em64, 6
  %ea   = add nuw i64 %eb, %na64
  %eb2  = add nuw i64 %eb, %nb64
  %va   = extractelement <8 x float> %fc0, i32 %ei
  %vb   = extractelement <8 x float> %fc1, i32 %ei
  %pa   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %ea
  %pb   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %eb2
  store float %va, ptr addrspace(1) %pa, align 4
  store float %vb, ptr addrspace(1) %pb, align 4
  br label %st_next
st_next:
  %ein  = add nuw i32 %ei, 1
  %ec   = icmp ult i32 %ein, 8
  br i1 %ec, label %st_loop, label %done
done:
  ret void
}

; ============================================================================
; 4. ink_loop_ctrl_apply_wmma_w32: Fused FP16-WMMA (64x64, K=64) gain+forget+tanh+mix!
;    Eliminates d_ctrl_gain (18 MiB), d_ctrl_forget (18 MiB), and k_ctrl_mix (-12.1 GB/chunk!)
;    Grid: ((B + 63) / 64) * (2304 / 64) * 128 (#0 = 128T = 4 waves, 16.9 KB LDS)
; ============================================================================
@lds_ctrl_g = internal addrspace(3) global [64 x [72 x half]] undef, align 16
@lds_ctrl_w = internal addrspace(3) global [64 x [72 x half]] undef, align 16

define internal fastcc <16 x half> @ctrl_ld16_g(i32 %row, i32 %col) alwaysinline {
  %p0 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %row, i32 %col
  %p1 = getelementptr inbounds half, ptr addrspace(3) %p0, i32 8
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %h16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %h16
}

define internal fastcc <16 x half> @ctrl_ld16_w(i32 %row, i32 %col) alwaysinline {
  %p0 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %row, i32 %col
  %p1 = getelementptr inbounds half, ptr addrspace(3) %p0, i32 8
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %h16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %h16
}

define internal fastcc void @ctrl_st_lds_gf(
    <8 x float> %gv, <8 x float> %fv, i32 %lm, i32 %ln, i32 %half) alwaysinline {
entry:
  %rm0 = add nuw i32 %lm, %half
  br label %lp
lp:
  %i  = phi i32 [0, %entry], [%in, %lp]
  %i2 = shl nuw i32 %i, 1
  %r  = add nuw i32 %rm0, %i2
  %gr = extractelement <8 x float> %gv, i32 %i
  %fr = extractelement <8 x float> %fv, i32 %i
  %tg = call float @ink_tanh_f32(float %gr)
  %tf = call float @ink_tanh_f32(float %fr)
  %om = fsub float 1.0, %tf
  %tgh = fptrunc float %tg to half
  %omh = fptrunc float %om to half
  %pg = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %r, i32 %ln
  %pw = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %r, i32 %ln
  store half %tgh, ptr addrspace(3) %pg, align 2
  store half %omh, ptr addrspace(3) %pw, align 2
  %in = add nuw i32 %i, 1
  %cc = icmp ult i32 %in, 8
  br i1 %cc, label %lp, label %ret
ret:
  ret void
}

define internal fastcc void @ctrl_coal_row(
    ptr addrspace(1) %cur, ptr addrspace(1) %msg, ptr addrspace(1) %out,
    i32 %m0, i32 %r0, i32 %B, i32 %gm, i32 %lc8, i1 %io_f16) alwaysinline {
entry:
  %m  = add nuw i32 %m0, %gm
  %ok = icmp ult i32 %m, %B
  br i1 %ok, label %do, label %ret
do:
  %m64 = zext i32 %m to i64
  %mb  = mul nuw i64 %m64, 2304
  %cn  = add nuw i32 %r0, %lc8
  %c64 = zext i32 %cn to i64
  %idx = add nuw i64 %mb, %c64
  %pg  = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %gm, i32 %lc8
  %pw  = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %gm, i32 %lc8
  %tgh = load <8 x half>, ptr addrspace(3) %pg, align 16
  %omh = load <8 x half>, ptr addrspace(3) %pw, align 16
  %tgf = fpext <8 x half> %tgh to <8 x float>
  %omf = fpext <8 x half> %omh to <8 x float>
  br i1 %io_f16, label %do_h, label %do_f
do_h:
  %pc  = getelementptr inbounds half, ptr addrspace(1) %cur, i64 %idx
  %pm  = getelementptr inbounds half, ptr addrspace(1) %msg, i64 %idx
  %po  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %idx
  %ch  = load <8 x half>, ptr addrspace(1) %pc, align 16
  %mh  = load <8 x half>, ptr addrspace(1) %pm, align 16
  %cf  = fpext <8 x half> %ch to <8 x float>
  %mf  = fpext <8 x half> %mh to <8 x float>
  %t1  = fmul <8 x float> %cf, %omf
  %t2  = fmul <8 x float> %tgf, %mf
  %res = fadd <8 x float> %t1, %t2
  %rh  = fptrunc <8 x float> %res to <8 x half>
  store <8 x half> %rh, ptr addrspace(1) %po, align 16
  br label %ret
do_f:
  %pcf = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %idx
  %pmf = getelementptr inbounds float, ptr addrspace(1) %msg, i64 %idx
  %pof = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx
  %cf0 = load <4 x float>, ptr addrspace(1) %pcf, align 16
  %mf0 = load <4 x float>, ptr addrspace(1) %pmf, align 16
  %pcf1 = getelementptr inbounds float, ptr addrspace(1) %pcf, i64 4
  %pmf1 = getelementptr inbounds float, ptr addrspace(1) %pmf, i64 4
  %cf1 = load <4 x float>, ptr addrspace(1) %pcf1, align 16
  %mf1 = load <4 x float>, ptr addrspace(1) %pmf1, align 16
  %cf8 = shufflevector <4 x float> %cf0, <4 x float> %cf1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %mf8 = shufflevector <4 x float> %mf0, <4 x float> %mf1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %tf1 = fmul <8 x float> %cf8, %omf
  %tf2 = fmul <8 x float> %tgf, %mf8
  %rf8 = fadd <8 x float> %tf1, %tf2
  %rf0 = shufflevector <8 x float> %rf8, <8 x float> undef, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %rf1 = shufflevector <8 x float> %rf8, <8 x float> undef, <4 x i32> <i32 4,i32 5,i32 6,i32 7>
  %pof1 = getelementptr inbounds float, ptr addrspace(1) %pof, i64 4
  store <4 x float> %rf0, ptr addrspace(1) %pof, align 16
  store <4 x float> %rf1, ptr addrspace(1) %pof1, align 16
  br label %ret
ret:
  ret void
}

define amdgpu_kernel void @ink_loop_ctrl_apply_wmma_w32(
    ptr addrspace(1) noalias readonly %cur, ptr addrspace(1) noalias readonly %msg,
    ptr addrspace(1) noalias readonly %gate_f32,
    ptr addrspace(1) noalias readonly %w_gain_f16, ptr addrspace(1) noalias readonly %w_forget_f16,
    ptr addrspace(1) noalias writeonly %out, i32 %B_in) #0 {
entry:
  %io_f16 = icmp slt i32 %B_in, 0
  %B      = and i32 %B_in, 2147483647
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  ; N = 2304 -> 36 tiles of 64 rows
  %mt   = udiv i32 %wg, 36
  %nt   = urem i32 %wg, 36
  %m0   = shl nuw i32 %mt, 6
  %r0   = shl nuw i32 %nt, 6
  %Bm1  = sub nuw i32 %B, 1

  ; 1. Cooperatively load gate[64, 64] (F32->FP16) and w_gain[64, 64] (FP16) into LDS!
  ;    128T: each thread loads 4 rows (tid>>3 = 0..15, +0,16,32,48) x 8 elems ((tid&7)*8)
  %lr0  = lshr i32 %tid, 3 ; 0..15
  %lc0  = and i32 %tid, 7  ; 0..7
  %lc8  = shl nuw i32 %lc0, 3 ; 0, 8, ..., 56
  %lc8_64 = zext i32 %lc8 to i64
  %gm_0  = add nuw i32 %lr0, 0
  %gmr_0 = add nuw i32 %m0, %gm_0
  %gok_0 = icmp ult i32 %gmr_0, %B
  %gmc_0 = select i1 %gok_0, i32 %gmr_0, i32 %Bm1
  %g64_0 = zext i32 %gmc_0 to i64
  %go0_0 = shl nuw i64 %g64_0, 6
  %go1_0 = add nuw i64 %go0_0, %lc8_64
  %pg0_0 = getelementptr inbounds float, ptr addrspace(1) %gate_f32, i64 %go1_0
  %pg1_0 = getelementptr inbounds float, ptr addrspace(1) %pg0_0, i64 4
  %gf0_0 = load <4 x float>, ptr addrspace(1) %pg0_0, align 16
  %gf1_0 = load <4 x float>, ptr addrspace(1) %pg1_0, align 16
  %gh0_0 = fptrunc <4 x float> %gf0_0 to <4 x half>
  %gh1_0 = fptrunc <4 x float> %gf1_0 to <4 x half>
  %gh_0   = shufflevector <4 x half> %gh0_0, <4 x half> %gh1_0, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %plg0_0 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %gm_0, i32 %lc8
  store <8 x half> %gh_0, ptr addrspace(3) %plg0_0, align 16
  %wr_0  = add nuw i32 %r0, %gm_0
  %wr64_0 = zext i32 %wr_0 to i64
  %wo0_0 = shl nuw i64 %wr64_0, 6
  %wo1_0 = add nuw i64 %wo0_0, %lc8_64
  %pwg_0 = getelementptr inbounds half, ptr addrspace(1) %w_gain_f16, i64 %wo1_0
  %wgv_0 = load <8 x half>, ptr addrspace(1) %pwg_0, align 16
  %plw_0 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %gm_0, i32 %lc8
  store <8 x half> %wgv_0, ptr addrspace(3) %plw_0, align 16
  %gm_1  = add nuw i32 %lr0, 16
  %gmr_1 = add nuw i32 %m0, %gm_1
  %gok_1 = icmp ult i32 %gmr_1, %B
  %gmc_1 = select i1 %gok_1, i32 %gmr_1, i32 %Bm1
  %g64_1 = zext i32 %gmc_1 to i64
  %go0_1 = shl nuw i64 %g64_1, 6
  %go1_1 = add nuw i64 %go0_1, %lc8_64
  %pg0_1 = getelementptr inbounds float, ptr addrspace(1) %gate_f32, i64 %go1_1
  %pg1_1 = getelementptr inbounds float, ptr addrspace(1) %pg0_1, i64 4
  %gf0_1 = load <4 x float>, ptr addrspace(1) %pg0_1, align 16
  %gf1_1 = load <4 x float>, ptr addrspace(1) %pg1_1, align 16
  %gh0_1 = fptrunc <4 x float> %gf0_1 to <4 x half>
  %gh1_1 = fptrunc <4 x float> %gf1_1 to <4 x half>
  %gh_1   = shufflevector <4 x half> %gh0_1, <4 x half> %gh1_1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %plg0_1 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %gm_1, i32 %lc8
  store <8 x half> %gh_1, ptr addrspace(3) %plg0_1, align 16
  %wr_1  = add nuw i32 %r0, %gm_1
  %wr64_1 = zext i32 %wr_1 to i64
  %wo0_1 = shl nuw i64 %wr64_1, 6
  %wo1_1 = add nuw i64 %wo0_1, %lc8_64
  %pwg_1 = getelementptr inbounds half, ptr addrspace(1) %w_gain_f16, i64 %wo1_1
  %wgv_1 = load <8 x half>, ptr addrspace(1) %pwg_1, align 16
  %plw_1 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %gm_1, i32 %lc8
  store <8 x half> %wgv_1, ptr addrspace(3) %plw_1, align 16
  %gm_2  = add nuw i32 %lr0, 32
  %gmr_2 = add nuw i32 %m0, %gm_2
  %gok_2 = icmp ult i32 %gmr_2, %B
  %gmc_2 = select i1 %gok_2, i32 %gmr_2, i32 %Bm1
  %g64_2 = zext i32 %gmc_2 to i64
  %go0_2 = shl nuw i64 %g64_2, 6
  %go1_2 = add nuw i64 %go0_2, %lc8_64
  %pg0_2 = getelementptr inbounds float, ptr addrspace(1) %gate_f32, i64 %go1_2
  %pg1_2 = getelementptr inbounds float, ptr addrspace(1) %pg0_2, i64 4
  %gf0_2 = load <4 x float>, ptr addrspace(1) %pg0_2, align 16
  %gf1_2 = load <4 x float>, ptr addrspace(1) %pg1_2, align 16
  %gh0_2 = fptrunc <4 x float> %gf0_2 to <4 x half>
  %gh1_2 = fptrunc <4 x float> %gf1_2 to <4 x half>
  %gh_2   = shufflevector <4 x half> %gh0_2, <4 x half> %gh1_2, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %plg0_2 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %gm_2, i32 %lc8
  store <8 x half> %gh_2, ptr addrspace(3) %plg0_2, align 16
  %wr_2  = add nuw i32 %r0, %gm_2
  %wr64_2 = zext i32 %wr_2 to i64
  %wo0_2 = shl nuw i64 %wr64_2, 6
  %wo1_2 = add nuw i64 %wo0_2, %lc8_64
  %pwg_2 = getelementptr inbounds half, ptr addrspace(1) %w_gain_f16, i64 %wo1_2
  %wgv_2 = load <8 x half>, ptr addrspace(1) %pwg_2, align 16
  %plw_2 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %gm_2, i32 %lc8
  store <8 x half> %wgv_2, ptr addrspace(3) %plw_2, align 16
  %gm_3  = add nuw i32 %lr0, 48
  %gmr_3 = add nuw i32 %m0, %gm_3
  %gok_3 = icmp ult i32 %gmr_3, %B
  %gmc_3 = select i1 %gok_3, i32 %gmr_3, i32 %Bm1
  %g64_3 = zext i32 %gmc_3 to i64
  %go0_3 = shl nuw i64 %g64_3, 6
  %go1_3 = add nuw i64 %go0_3, %lc8_64
  %pg0_3 = getelementptr inbounds float, ptr addrspace(1) %gate_f32, i64 %go1_3
  %pg1_3 = getelementptr inbounds float, ptr addrspace(1) %pg0_3, i64 4
  %gf0_3 = load <4 x float>, ptr addrspace(1) %pg0_3, align 16
  %gf1_3 = load <4 x float>, ptr addrspace(1) %pg1_3, align 16
  %gh0_3 = fptrunc <4 x float> %gf0_3 to <4 x half>
  %gh1_3 = fptrunc <4 x float> %gf1_3 to <4 x half>
  %gh_3   = shufflevector <4 x half> %gh0_3, <4 x half> %gh1_3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %plg0_3 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_g, i32 0, i32 %gm_3, i32 %lc8
  store <8 x half> %gh_3, ptr addrspace(3) %plg0_3, align 16
  %wr_3  = add nuw i32 %r0, %gm_3
  %wr64_3 = zext i32 %wr_3 to i64
  %wo0_3 = shl nuw i64 %wr64_3, 6
  %wo1_3 = add nuw i64 %wo0_3, %lc8_64
  %pwg_3 = getelementptr inbounds half, ptr addrspace(1) %w_gain_f16, i64 %wo1_3
  %wgv_3 = load <8 x half>, ptr addrspace(1) %pwg_3, align 16
  %plw_3 = getelementptr inbounds [64 x [72 x half]], ptr addrspace(3) @lds_ctrl_w, i32 0, i32 %gm_3, i32 %lc8
  store <8 x half> %wgv_3, ptr addrspace(3) %plw_3, align 16
  call void @wg_barrier()

  ; Wave tile: 2 tok-groups (32 toks) x 2 row-groups (32 rows) = 64x64!
  %wave_n = and i32 %wave, 1
  %wave_m = lshr i32 %wave, 1
  %lm0    = shl nuw i32 %wave_m, 5 ; 0 or 32
  %ln0    = shl nuw i32 %wave_n, 5 ; 0 or 32
  %xm0    = add nuw i32 %lm0, %col
  %xm1    = add nuw i32 %xm0, 16
  %wn0    = add nuw i32 %ln0, %col
  %wn1    = add nuw i32 %wn0, 16

  ; 2. Compute graw[32, 32] across K=0,16,32,48 (rolled 4-step WMMA loop)
  br label %gk_lp
gk_lp:
  %gk_i  = phi i32 [ 0, %entry ], [ %gk_n, %gk_lp ]
  %ga00  = phi <8 x float> [ zeroinitializer, %entry ], [ %ga00_n, %gk_lp ]
  %ga01  = phi <8 x float> [ zeroinitializer, %entry ], [ %ga01_n, %gk_lp ]
  %ga10  = phi <8 x float> [ zeroinitializer, %entry ], [ %ga10_n, %gk_lp ]
  %ga11  = phi <8 x float> [ zeroinitializer, %entry ], [ %ga11_n, %gk_lp ]
  %gk_k  = shl nuw i32 %gk_i, 4
  %gx0_k = call fastcc <16 x half> @ctrl_ld16_g(i32 %xm0, i32 %gk_k)
  %gx1_k = call fastcc <16 x half> @ctrl_ld16_g(i32 %xm1, i32 %gk_k)
  %gw0_k = call fastcc <16 x half> @ctrl_ld16_w(i32 %wn0, i32 %gk_k)
  %gw1_k = call fastcc <16 x half> @ctrl_ld16_w(i32 %wn1, i32 %gk_k)
  %ga00_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %gx0_k, <16 x half> %gw0_k, <8 x float> %ga00)
  %ga01_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %gx0_k, <16 x half> %gw1_k, <8 x float> %ga01)
  %ga10_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %gx1_k, <16 x half> %gw0_k, <8 x float> %ga10)
  %ga11_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %gx1_k, <16 x half> %gw1_k, <8 x float> %ga11)
  %gk_n  = add nuw i32 %gk_i, 1
  %gk_c  = icmp ult i32 %gk_n, 4
  br i1 %gk_c, label %gk_lp, label %gk_dn, !llvm.loop !0
gk_dn:
  call void @wg_barrier()

  ; 3. Load w_forget[64, 64] into @lds_ctrl_w (reusing @lds_ctrl_g already in LDS!)
  %pwf_0 = getelementptr inbounds half, ptr addrspace(1) %w_forget_f16, i64 %wo1_0
  %wfv_0 = load <8 x half>, ptr addrspace(1) %pwf_0, align 16
  store <8 x half> %wfv_0, ptr addrspace(3) %plw_0, align 16
  %pwf_1 = getelementptr inbounds half, ptr addrspace(1) %w_forget_f16, i64 %wo1_1
  %wfv_1 = load <8 x half>, ptr addrspace(1) %pwf_1, align 16
  store <8 x half> %wfv_1, ptr addrspace(3) %plw_1, align 16
  %pwf_2 = getelementptr inbounds half, ptr addrspace(1) %w_forget_f16, i64 %wo1_2
  %wfv_2 = load <8 x half>, ptr addrspace(1) %pwf_2, align 16
  store <8 x half> %wfv_2, ptr addrspace(3) %plw_2, align 16
  %pwf_3 = getelementptr inbounds half, ptr addrspace(1) %w_forget_f16, i64 %wo1_3
  %wfv_3 = load <8 x half>, ptr addrspace(1) %pwf_3, align 16
  store <8 x half> %wfv_3, ptr addrspace(3) %plw_3, align 16
  call void @wg_barrier()

  ; 4. Compute fraw[32, 32] across K=0,16,32,48 (rolled 4-step WMMA loop)
  br label %fk_lp
fk_lp:
  %fk_i  = phi i32 [ 0, %gk_dn ], [ %fk_n, %fk_lp ]
  %fa00  = phi <8 x float> [ zeroinitializer, %gk_dn ], [ %fa00_n, %fk_lp ]
  %fa01  = phi <8 x float> [ zeroinitializer, %gk_dn ], [ %fa01_n, %fk_lp ]
  %fa10  = phi <8 x float> [ zeroinitializer, %gk_dn ], [ %fa10_n, %fk_lp ]
  %fa11  = phi <8 x float> [ zeroinitializer, %gk_dn ], [ %fa11_n, %fk_lp ]
  %fk_k  = shl nuw i32 %fk_i, 4
  %fx0_k = call fastcc <16 x half> @ctrl_ld16_g(i32 %xm0, i32 %fk_k)
  %fx1_k = call fastcc <16 x half> @ctrl_ld16_g(i32 %xm1, i32 %fk_k)
  %fw0_k = call fastcc <16 x half> @ctrl_ld16_w(i32 %wn0, i32 %fk_k)
  %fw1_k = call fastcc <16 x half> @ctrl_ld16_w(i32 %wn1, i32 %fk_k)
  %fa00_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fx0_k, <16 x half> %fw0_k, <8 x float> %fa00)
  %fa01_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fx0_k, <16 x half> %fw1_k, <8 x float> %fa01)
  %fa10_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fx1_k, <16 x half> %fw0_k, <8 x float> %fa10)
  %fa11_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %fx1_k, <16 x half> %fw1_k, <8 x float> %fa11)
  %fk_n  = add nuw i32 %fk_i, 1
  %fk_c  = icmp ult i32 %fk_n, 4
  br i1 %fk_c, label %fk_lp, label %ep_all, !llvm.loop !0
ep_all:
  ; 5. Unified LDS-staged coalesced FP16/FP32 epilogue
  call void @wg_barrier()
  %lm1 = add nuw i32 %lm0, 16
  call fastcc void @ctrl_st_lds_gf(<8 x float> %ga00_n, <8 x float> %fa00_n, i32 %lm0, i32 %wn0, i32 %half)
  call fastcc void @ctrl_st_lds_gf(<8 x float> %ga01_n, <8 x float> %fa01_n, i32 %lm0, i32 %wn1, i32 %half)
  call fastcc void @ctrl_st_lds_gf(<8 x float> %ga10_n, <8 x float> %fa10_n, i32 %lm1, i32 %wn0, i32 %half)
  call fastcc void @ctrl_st_lds_gf(<8 x float> %ga11_n, <8 x float> %fa11_n, i32 %lm1, i32 %wn1, i32 %half)
  call void @wg_barrier()
  br label %ep_r
ep_r:
  %ri  = phi i32 [ 0, %ep_all ], [ %ri_n, %ep_r ]
  %r16 = shl nuw i32 %ri, 4
  %gmc = add nuw i32 %gm_0, %r16
  call fastcc void @ctrl_coal_row(ptr addrspace(1) %cur, ptr addrspace(1) %msg, ptr addrspace(1) %out, i32 %m0, i32 %r0, i32 %B, i32 %gmc, i32 %lc8, i1 %io_f16)
  %ri_n = add nuw i32 %ri, 1
  %ri_c = icmp ult i32 %ri_n, 4
  br i1 %ri_c, label %ep_r, label %ep_done, !llvm.loop !0
ep_done:
  ret void
}

; ============================================================================
; 5. ink_rmsnorm_q8_w32: 1-Pass Register-Cached RMSNorm(2304, 1e-6) + Q8_0 quant!
;    Reads x[B, 2304] ONCE from DRAM (halves RMSNorm DRAM traffic across 144 calls!)
;    Grid: B * 256 (#2 = 256T = 8 waves, 9 Q8_0 blocks/wave = 72 blocks = 2304)
; ============================================================================
define internal fastcc void @ink_rn_q8_blk(
    float %xv, float %inv, i64 %idx, i64 %blk64, i1 %l0, i1 %do_f32, i1 %do_q8,
    ptr addrspace(1) %w, ptr addrspace(1) %f32_p, ptr addrspace(1) %i8_p, ptr addrspace(1) %sc_p) alwaysinline {
entry:
  %wp  = getelementptr inbounds float, ptr addrspace(1) %w, i64 %idx
  %wv  = load float, ptr addrspace(1) %wp, align 4
  %t1  = fmul float %xv, %inv
  %nv  = fmul float %t1, %wv
  br i1 %do_f32, label %wr_f32, label %chk_q8
wr_f32:
  %fp  = getelementptr inbounds float, ptr addrspace(1) %f32_p, i64 %idx
  store float %nv, ptr addrspace(1) %fp, align 4
  br label %chk_q8
chk_q8:
  br i1 %do_q8, label %wr_q8, label %wr_f16
wr_q8:
  %av  = call float @llvm.fabs.f32(float %nv)
  %amx = call float @w32_max(float %av)
  %sc  = fdiv float %amx, 127.0
  %nz  = fcmp ogt float %amx, 0.0
  %r1  = fdiv float 127.0, %amx
  %isc = select i1 %nz, float %r1, float 0.0
  %q8  = call i8 @f32_to_q8_elem(float %nv, float %isc)
  %ip  = getelementptr inbounds i8, ptr addrspace(1) %i8_p, i64 %idx
  store i8 %q8, ptr addrspace(1) %ip, align 1
  br i1 %l0, label %st_sc, label %ret_b
st_sc:
  %sp  = getelementptr inbounds float, ptr addrspace(1) %sc_p, i64 %blk64
  store float %sc, ptr addrspace(1) %sp, align 4
  br label %ret_b
wr_f16:
  %nh  = fptrunc float %nv to half
  %hp  = getelementptr inbounds half, ptr addrspace(1) %sc_p, i64 %idx
  store half %nh, ptr addrspace(1) %hp, align 2
  br label %ret_b
ret_b:
  ret void
}


define amdgpu_kernel void @ink_rmsnorm_f16_fast_w32(
    ptr addrspace(1) noalias readonly %x_f16, ptr addrspace(1) noalias readonly %w,
    ptr addrspace(1) noalias writeonly %out_f16, i32 %B) #9 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done
work:
  %wg64 = zext i32 %wg to i64
  %t64  = zext i32 %tid to i64
  %t4   = shl nuw i64 %t64, 2
  %off  = mul nuw i64 %wg64, 2304
  %xb   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %off
  %xp0  = getelementptr inbounds half, ptr addrspace(1) %xb, i64 %t4
  %xp1  = getelementptr inbounds half, ptr addrspace(1) %xp0, i64 768
  %xp2  = getelementptr inbounds half, ptr addrspace(1) %xp0, i64 1536
  %h0   = load <4 x half>, ptr addrspace(1) %xp0, align 8
  %h1   = load <4 x half>, ptr addrspace(1) %xp1, align 8
  %h2   = load <4 x half>, ptr addrspace(1) %xp2, align 8
  %f0   = fpext <4 x half> %h0 to <4 x float>
  %f1   = fpext <4 x half> %h1 to <4 x float>
  %f2   = fpext <4 x half> %h2 to <4 x float>
  %q0   = fmul <4 x float> %f0, %f0
  %q1   = call <4 x float> @llvm.fma.v4f32(<4 x float> %f1, <4 x float> %f1, <4 x float> %q0)
  %q2   = call <4 x float> @llvm.fma.v4f32(<4 x float> %f2, <4 x float> %f2, <4 x float> %q1)
  %e0   = extractelement <4 x float> %q2, i32 0
  %e1   = extractelement <4 x float> %q2, i32 1
  %e2   = extractelement <4 x float> %q2, i32 2
  %e3   = extractelement <4 x float> %q2, i32 3
  %s01  = fadd float %e0, %e1
  %s23  = fadd float %e2, %e3
  %ss   = fadd float %s01, %s23
  %ws   = call float @w32_sum(float %ss)
  %l0   = icmp eq i32 %lane, 0
  br i1 %l0, label %st, label %bar
st:
  %w64  = zext i32 %wave to i64
  %rp   = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %rp, align 4
  br label %bar
bar:
  call void @wg_barrier()
  %r0   = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 0), align 4
  %r1   = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 1), align 4
  %r2   = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 2), align 4
  %r3   = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 3), align 4
  %r4   = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 4), align 4
  %r5   = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 5), align 4
  %a0   = fadd float %r0, %r1
  %a1   = fadd float %r2, %r3
  %a2   = fadd float %r4, %r5
  %a3   = fadd float %a0, %a1
  %tot  = fadd float %a3, %a2
  %mn   = fmul float %tot, 0x3F3C71C720000000
  %ep   = fadd float %mn, 0x3EB0C6F7A0000000
  %sq   = call float @llvm.sqrt.f32(float %ep)
  %inv  = call float @llvm.amdgcn.rcp.f32(float %sq)
  %i0   = insertelement <4 x float> undef, float %inv, i32 0
  %iv   = shufflevector <4 x float> %i0, <4 x float> undef, <4 x i32> zeroinitializer
  %wp0  = getelementptr inbounds float, ptr addrspace(1) %w, i64 %t4
  %wp1  = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 768
  %wp2  = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 1536
  %wv0  = load <4 x float>, ptr addrspace(1) %wp0, align 16
  %wv1  = load <4 x float>, ptr addrspace(1) %wp1, align 16
  %wv2  = load <4 x float>, ptr addrspace(1) %wp2, align 16
  %n0   = fmul <4 x float> %f0, %iv
  %n1   = fmul <4 x float> %f1, %iv
  %n2   = fmul <4 x float> %f2, %iv
  %y0   = fmul <4 x float> %n0, %wv0
  %y1   = fmul <4 x float> %n1, %wv1
  %y2   = fmul <4 x float> %n2, %wv2
  %yh0  = fptrunc <4 x float> %y0 to <4 x half>
  %yh1  = fptrunc <4 x float> %y1 to <4 x half>
  %yh2  = fptrunc <4 x float> %y2 to <4 x half>
  %ob   = getelementptr inbounds half, ptr addrspace(1) %out_f16, i64 %off
  %op0  = getelementptr inbounds half, ptr addrspace(1) %ob, i64 %t4
  %op1  = getelementptr inbounds half, ptr addrspace(1) %op0, i64 768
  %op2  = getelementptr inbounds half, ptr addrspace(1) %op0, i64 1536
  store <4 x half> %yh0, ptr addrspace(1) %op0, align 8
  store <4 x half> %yh1, ptr addrspace(1) %op1, align 8
  store <4 x half> %yh2, ptr addrspace(1) %op2, align 8
  br label %done
done:
  ret void
}

define amdgpu_kernel void @ink_rmsnorm_q8_w32(
    ptr addrspace(1) noalias readonly %x, ptr addrspace(1) noalias readonly %w, ptr addrspace(1) noalias %out_f32, ptr addrspace(1) noalias %out_i8, ptr addrspace(1) noalias %out_sc, i32 %D, i32 %B) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done

work:
  %wg64  = zext i32 %wg to i64
  %t64   = zext i32 %tid to i64
  %w64   = zext i32 %wave to i64
  %l0    = icmp eq i32 %lane, 0
  %do_f32 = icmp ne ptr addrspace(1) %out_f32, null
  %do_q8  = icmp ne ptr addrspace(1) %out_i8, null
  %in_f16 = icmp slt i32 %D, 0
  %off   = mul nuw i64 %wg64, 2304
  %f32_p = getelementptr inbounds float, ptr addrspace(1) %out_f32, i64 %off
  %i8_p  = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %off
  %sc_o  = mul nuw i64 %wg64, 72
  %sc_q8 = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %sc_o
  %sc_h  = getelementptr inbounds half,  ptr addrspace(1) %out_sc, i64 %off
  %sc_p  = select i1 %do_q8, ptr addrspace(1) %sc_q8, ptr addrspace(1) %sc_h
  %xhp   = getelementptr inbounds half,  ptr addrspace(1) %x, i64 %off
  %xptr  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %off
  br label %sum_l

sum_l:
  %k    = phi i32 [0, %work], [%kn, %sum_n]
  %ss   = phi float [0.0, %work], [%ssn, %sum_n]
  %k64  = zext i32 %k to i64
  %k256 = shl nuw i64 %k64, 8
  %idx  = add nuw i64 %k256, %t64
  br i1 %in_f16, label %s_h, label %s_f
s_h:
  %ph   = getelementptr inbounds half, ptr addrspace(1) %xhp, i64 %idx
  %vh   = load half, ptr addrspace(1) %ph, align 2
  %vfh  = fpext half %vh to float
  br label %sum_n
s_f:
  %pf   = getelementptr inbounds float, ptr addrspace(1) %xptr, i64 %idx
  %vff  = load float, ptr addrspace(1) %pf, align 4
  br label %sum_n
sum_n:
  %xv   = phi float [%vfh, %s_h], [%vff, %s_f]
  %ssn  = call float @llvm.fma.f32(float %xv, float %xv, float %ss)
  %kn   = add nuw i32 %k, 1
  %ck   = icmp ult i32 %kn, 9
  br i1 %ck, label %sum_l, label %sum_d, !llvm.loop !0

sum_d:
  %ws = call float @w32_sum(float %ssn)
  br i1 %l0, label %st, label %bar
st:
  %rp = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %rp, align 4
  br label %bar
bar:
  call void @wg_barrier()
  %r0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 0), align 4
  %r1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 1), align 4
  %r2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 2), align 4
  %r3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 3), align 4
  %r4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 4), align 4
  %r5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 5), align 4
  %r6 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 6), align 4
  %r7 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 7), align 4
  %a0 = fadd float %r0, %r1
  %a1 = fadd float %r2, %r3
  %a2 = fadd float %a0, %a1
  %a3 = fadd float %r4, %r5
  %a4 = fadd float %r6, %r7
  %a5 = fadd float %a3, %a4
  %tot = fadd float %a2, %a5
  %mn  = fmul float %tot, 0x3F3C71C720000000
  %ep  = fadd float %mn, 0x3EB0C6F7A0000000
  %sq  = call float @llvm.sqrt.f32(float %ep)
  %inv = call float @llvm.amdgcn.rcp.f32(float %sq)
  br label %wr_l

wr_l:
  %j    = phi i32 [0, %bar], [%jn, %wr_n]
  %j64  = zext i32 %j to i64
  %j256 = shl nuw i64 %j64, 8
  %jidx = add nuw i64 %j256, %t64
  %j8   = shl nuw i64 %j64, 3
  %jblk = add nuw i64 %j8, %w64
  br i1 %in_f16, label %w_h, label %w_f
w_h:
  %wph  = getelementptr inbounds half, ptr addrspace(1) %xhp, i64 %jidx
  %wvh  = load half, ptr addrspace(1) %wph, align 2
  %wfh  = fpext half %wvh to float
  br label %wr_n
w_f:
  %wpf  = getelementptr inbounds float, ptr addrspace(1) %xptr, i64 %jidx
  %wff  = load float, ptr addrspace(1) %wpf, align 4
  br label %wr_n
wr_n:
  %wxv  = phi float [%wfh, %w_h], [%wff, %w_f]
  call fastcc void @ink_rn_q8_blk(float %wxv, float %inv, i64 %jidx, i64 %jblk, i1 %l0, i1 %do_f32, i1 %do_q8, ptr addrspace(1) %w, ptr addrspace(1) %f32_p, ptr addrspace(1) %i8_p, ptr addrspace(1) %sc_p)
  %jn   = add nuw i32 %j, 1
  %cj   = icmp ult i32 %jn, 9
  br i1 %cj, label %wr_l, label %done, !llvm.loop !0
done:
  ret void
}

; ============================================================================
; 6. ink_bf16_gemv_w32: Compact BF16 GEMV/GEMM [N, K] * [B, K] -> [B, N]
;    Used for attn_sink_proj (N=24) & attn_{k,v}_conv_proj (N=32)
;    Grid: B * N * 32 (#1 = 32T)
; ============================================================================

; ============================================================================
; 7. ink_sconv_w32: Causal Short Depthwise Conv (L=4) + optional dynamic head taps
;    + residual + scale (1/sqrt(9)=1/3 if dyn else 1/sqrt(5)) + 9-slot rollback ring!
;    state_ring layout: [9, 3, C] F32 (slot * 3*C + {0:t-3, 1:t-2, 2:t-1}*C + c)
;    w_conv: [C, 4] F32 (c*4 + {0:t-3, 1:t-2, 2:t-1, 3:t})
;    dyn_taps: [B, 8, 4] F32 (lag 0=t, 1=t-1, 2=t-2, 3=t-3) when has_dyn != 0
;    save_mode: 1 = save every step to ring[(base+b+1)%9] (decode/spec B<=8), ;               2 = save final 3 to ring[(base+B)%9] (prefill)
;    Grid: ((C + 127) / 128) * 128 (#0 = 128T)
; ============================================================================
define amdgpu_kernel void @ink_sconv_w32(
    ptr addrspace(1) noalias readonly %x, ptr addrspace(1) noalias readonly %w_conv, ptr addrspace(1) noalias readonly %dyn_taps, ptr addrspace(1) noalias %state_ring_in, ptr addrspace(1) noalias %out, ptr addrspace(1) noalias readonly %cb_meta, i64 %cb_off, i32 %C, i32 %B, i32 %base_slot_in, i32 %has_dyn, i32 %save_mode) #0 {
entry:
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %cb_i = ptrtoint ptr addrspace(1) %cb_meta to i64
  %is_cb = icmp ne i64 %cb_i, 0
  %Cp127 = add nuw i32 %C, 127
  %n_cwg = lshr i32 %Cp127, 7
  %b_cb  = udiv i32 %wg, %n_cwg
  %c_wg  = urem i32 %wg, %n_cwg
  %wg_eff = select i1 %is_cb, i32 %c_wg, i32 %wg
  %_t1 = shl nuw i32 %wg_eff, 7
  %c   = add nuw i32 %_t1, %tid
  %c_ok = icmp ult i32 %c, %C
  %b_ok = icmp ult i32 %b_cb, %B
  %b_ok_eff = select i1 %is_cb, i1 %b_ok, i1 true
  %ok  = and i1 %c_ok, %b_ok_eff
  br i1 %ok, label %work_pre, label %done

work_pre:
  br i1 %is_cb, label %cb_load, label %work

cb_load:
  %k_gt0 = icmp ugt i32 %base_slot_in, 0
  %cb_k  = select i1 %k_gt0, i32 %base_slot_in, i32 1
  %b_st  = mul nuw i32 %b_cb, %cb_k
  %bcb64 = zext i32 %b_st to i64
  %mb0   = mul nuw i64 %bcb64, 6
  %p_cv  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb0
  %cv_i  = load i64, ptr addrspace(1) %p_cv, align 8
  %cv_o  = add i64 %cv_i, %cb_off
  %ring_cb = inttoptr i64 %cv_o to ptr addrspace(1)
  %mb5   = add nuw i64 %mb0, 5
  %p_cs  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb5
  %cs64  = load i64, ptr addrspace(1) %p_cs, align 8
  %cs_cb = trunc i64 %cs64 to i32
  %bend_cb = add nuw i32 %b_st, %cb_k
  br label %work

work:
  %state_ring = phi ptr addrspace(1) [%state_ring_in, %work_pre], [%ring_cb, %cb_load]
  %base_slot  = phi i32 [%base_slot_in, %work_pre], [%cs_cb, %cb_load]
  %b_init     = phi i32 [0, %work_pre], [%b_st, %cb_load]
  %b_end_eff  = phi i32 [%B, %work_pre], [%bend_cb, %cb_load]
  %b_cnt_eff  = phi i32 [%B, %work_pre], [%cb_k, %cb_load]
  %c64 = zext i32 %c to i64
  %C64 = zext i32 %C to i64
  %stride_slot = mul nuw i64 %C64, 3
  %bs64 = zext i32 %base_slot to i64
  %sb0  = mul nuw i64 %bs64, %stride_slot
  %_t2 = add nuw i64 %sb0, %c64
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t2
  %h0_init = load float, ptr addrspace(1) %_t1001, align 4
  %_t3 = add nuw i64 %sb0, %C64
  %_t4 = add nuw i64 %_t3, %c64
  %_t1002 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t4
  %h1_init = load float, ptr addrspace(1) %_t1002, align 4
  %_t5 = shl nuw i64 %C64, 1
  %_t6 = add nuw i64 %sb0, %_t5
  %_t7 = add nuw i64 %_t6, %c64
  %_t1003 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t7
  %h2_init = load float, ptr addrspace(1) %_t1003, align 4

  %wc_base = shl nuw i64 %c64, 2
  %_t1004 = getelementptr inbounds float, ptr addrspace(1) %w_conv, i64 %wc_base
  %wc0 = load float, ptr addrspace(1) %_t1004, align 4
  %_t8 = add nuw i64 %wc_base, 1
  %_t1005 = getelementptr inbounds float, ptr addrspace(1) %w_conv, i64 %_t8
  %wc1 = load float, ptr addrspace(1) %_t1005, align 4
  %_t9 = add nuw i64 %wc_base, 2
  %_t1006 = getelementptr inbounds float, ptr addrspace(1) %w_conv, i64 %_t9
  %wc2 = load float, ptr addrspace(1) %_t1006, align 4
  %_t10 = add nuw i64 %wc_base, 3
  %_t1007 = getelementptr inbounds float, ptr addrspace(1) %w_conv, i64 %_t10
  %wc3 = load float, ptr addrspace(1) %_t1007, align 4

  %dyn_on = icmp ne i32 %has_dyn, 0
  %head   = lshr i32 %c, 7 ; head_dim = 128
  %head64 = zext i32 %head to i64
  %scale  = select i1 %dyn_on, float 0x3FD5555560000000, float 0x3FDC9F25C0000000 ; 1/3 vs 1/sqrt(5)
  %save_each = icmp eq i32 %save_mode, 1
  br label %bloop

bloop:
  %b  = phi i32 [%b_init, %work], [%bn, %bnext]
  %h0 = phi float [%h0_init, %work], [%h1, %bnext]
  %h1 = phi float [%h1_init, %work], [%h2, %bnext]
  %h2 = phi float [%h2_init, %work], [%xv, %bnext]
  %b64 = zext i32 %b to i64
  %_t11 = mul nuw i64 %b64, %C64
  %xidx = add nuw i64 %_t11, %c64
  %_t1008 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xidx
  %xv   = load float, ptr addrspace(1) %_t1008, align 4

  %c0 = fmul float %h0, %wc0
  %c1 = call float @llvm.fma.f32(float %h1, float %wc1, float %c0)
  %c2 = call float @llvm.fma.f32(float %h2, float %wc2, float %c1)
  %c3 = call float @llvm.fma.f32(float %xv, float %wc3, float %c2)
  br i1 %dyn_on, label %do_dyn, label %no_dyn

do_dyn:
  %_t12 = shl nuw i64 %b64, 5
  %_t13 = shl nuw i64 %head64, 2
  %dbase = add nuw i64 %_t12, %_t13 ; b*32 + head*4
  %_t1009 = getelementptr inbounds float, ptr addrspace(1) %dyn_taps, i64 %dbase
  %d0 = load float, ptr addrspace(1) %_t1009, align 4
  %_t14 = add nuw i64 %dbase, 1
  %_t1010 = getelementptr inbounds float, ptr addrspace(1) %dyn_taps, i64 %_t14
  %d1 = load float, ptr addrspace(1) %_t1010, align 4
  %_t15 = add nuw i64 %dbase, 2
  %_t1011 = getelementptr inbounds float, ptr addrspace(1) %dyn_taps, i64 %_t15
  %d2 = load float, ptr addrspace(1) %_t1011, align 4
  %_t16 = add nuw i64 %dbase, 3
  %_t1012 = getelementptr inbounds float, ptr addrspace(1) %dyn_taps, i64 %_t16
  %d3 = load float, ptr addrspace(1) %_t1012, align 4
  %t0 = call float @llvm.fma.f32(float %xv, float %d0, float %c3)
  %t1 = call float @llvm.fma.f32(float %h2, float %d1, float %t0)
  %t2 = call float @llvm.fma.f32(float %h1, float %d2, float %t1)
  %t3 = call float @llvm.fma.f32(float %h0, float %d3, float %t2)
  br label %store_y

no_dyn:
  br label %store_y

store_y:
  %conv_tot = phi float [%t3, %do_dyn], [%c3, %no_dyn]
  %_t17 = fadd float %xv, %conv_tot
  %yv = fmul float %_t17, %scale
  %_t1013 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %xidx
  store float %yv, ptr addrspace(1) %_t1013, align 4
  br i1 %save_each, label %st_ring_b, label %bnext

st_ring_b:
  %_t18 = add nuw i32 %base_slot, %b
  %_t19 = add nuw i32 %_t18, 1
  %ns_b = urem i32 %_t19, 9
  %ns64 = zext i32 %ns_b to i64
  %sbb  = mul nuw i64 %ns64, %stride_slot
  %_t20 = add nuw i64 %sbb, %c64
  %_t1014 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t20
  store float %h1, ptr addrspace(1) %_t1014, align 4
  %_t21 = add nuw i64 %sbb, %C64
  %_t22 = add nuw i64 %_t21, %c64
  %_t1015 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t22
  store float %h2, ptr addrspace(1) %_t1015, align 4
  %_t23 = shl nuw i64 %C64, 1
  %_t24 = add nuw i64 %sbb, %_t23
  %_t25 = add nuw i64 %_t24, %c64
  %_t1016 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t25
  store float %xv, ptr addrspace(1) %_t1016, align 4
  br label %bnext

bnext:
  %bn = add nuw i32 %b, 1
  %cb = icmp ult i32 %bn, %b_end_eff
  br i1 %cb, label %bloop, label %after_b

after_b:
  %save_end = icmp eq i32 %save_mode, 2
  br i1 %save_end, label %st_ring_end, label %done

st_ring_end:
  %_t26 = add nuw i32 %base_slot, %b_cnt_eff
  %ns_e = urem i32 %_t26, 9
  %nse64 = zext i32 %ns_e to i64
  %sbe  = mul nuw i64 %nse64, %stride_slot
  %_t27 = add nuw i64 %sbe, %c64
  %_t1017 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t27
  store float %h1, ptr addrspace(1) %_t1017, align 4
  %_t28 = add nuw i64 %sbe, %C64
  %_t29 = add nuw i64 %_t28, %c64
  %_t1018 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t29
  store float %h2, ptr addrspace(1) %_t1018, align 4
  %_t30 = shl nuw i64 %C64, 1
  %_t31 = add nuw i64 %sbe, %_t30
  %_t32 = add nuw i64 %_t31, %c64
  %_t1019 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_t32
  store float %xv, ptr addrspace(1) %_t1019, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 8. ink_qkvr_prep_store_w32: Fused Q/R clip+tau, K clip + V RMSNorm + FP16 KV store
;    Grid: B * 32 * 32 (#1 = 32T; 32 WGs/tok: WGs 0..23 -> Q+R head h, WGs 24..31 -> K+V kv_h)
;    is_swa == 1: KV stored in circular ring [1024, 8, 128] FP16 (slot = pos & 1023)
;    is_swa == 0: KV stored in Paged KV [num_pages*64, 8, 128] FP16 (slot = pt[pos>>6]*64 + (pos&63))
; ============================================================================

define internal fastcc <4 x float> @ink_ld4_f16_or_f32(ptr addrspace(1) %p, i64 %idx, i1 %is_f16) alwaysinline {
  br i1 %is_f16, label %h, label %f
h:
  %ph = getelementptr inbounds half, ptr addrspace(1) %p, i64 %idx
  %vh = load <4 x half>, ptr addrspace(1) %ph, align 8
  %vf = fpext <4 x half> %vh to <4 x float>
  ret <4 x float> %vf
f:
  %pf = getelementptr inbounds float, ptr addrspace(1) %p, i64 %idx
  %v  = load <4 x float>, ptr addrspace(1) %pf, align 16
  ret <4 x float> %v
}
define internal fastcc void @ink_st4_f16_or_f32(ptr addrspace(1) %p, i64 %idx, <4 x float> %v, i1 %is_f16) alwaysinline {
  br i1 %is_f16, label %h, label %f
h:
  %ph = getelementptr inbounds half, ptr addrspace(1) %p, i64 %idx
  %vh = fptrunc <4 x float> %v to <4 x half>
  store <4 x half> %vh, ptr addrspace(1) %ph, align 8
  ret void
f:
  %pf = getelementptr inbounds float, ptr addrspace(1) %p, i64 %idx
  store <4 x float> %v, ptr addrspace(1) %pf, align 16
  ret void
}

define amdgpu_kernel void @ink_qkvr_prep_store_w32(
    ptr addrspace(1) noalias %Q, ptr addrspace(1) noalias readonly %K, ptr addrspace(1) noalias readonly %V, ptr addrspace(1) noalias %R, ptr addrspace(1) noalias readonly %q_clip, ptr addrspace(1) noalias readonly %r_clip, ptr addrspace(1) noalias %k_cache_in, ptr addrspace(1) noalias %v_cache_in, ptr addrspace(1) noalias readonly %page_table_in, ptr addrspace(1) noalias readonly %cb_meta, i64 %cb_off, i32 %base_pos, i32 %is_swa, i32 %B) #1 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = lshr i32 %wg, 5
  %sub  = and i32 %wg, 31
  %qkv_f16 = icmp slt i32 %B, 0
  %B_cnt   = and i32 %B, 2147483647
  %ok   = icmp ult i32 %b, %B_cnt
  br i1 %ok, label %work_pre, label %done

work_pre:
  %b64  = zext i32 %b to i64
  %pos_s = add nuw i32 %base_pos, %b
  %cb_i = ptrtoint ptr addrspace(1) %cb_meta to i64
  %is_cb = icmp ne i64 %cb_i, 0
  br i1 %is_cb, label %cb_ld, label %work

cb_ld:
  %mb0  = mul nuw i64 %b64, 6
  %mb1  = add nuw i64 %mb0, 1
  %mb2  = add nuw i64 %mb0, 2
  %mb3  = add nuw i64 %mb0, 3
  %mb4  = add nuw i64 %mb0, 4
  %p_sk = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb1
  %p_sv = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb2
  %p_pt = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb3
  %p_ps = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb4
  %sk_i = load i64, ptr addrspace(1) %p_sk, align 8
  %sv_i = load i64, ptr addrspace(1) %p_sv, align 8
  %pt_i = load i64, ptr addrspace(1) %p_pt, align 8
  %ps_i = load i64, ptr addrspace(1) %p_ps, align 8
  %sk_o = add i64 %sk_i, %cb_off
  %sv_o = add i64 %sv_i, %cb_off
  %kc_sw = inttoptr i64 %sk_o to ptr addrspace(1)
  %vc_sw = inttoptr i64 %sv_o to ptr addrspace(1)
  %pt_cb = inttoptr i64 %pt_i to ptr addrspace(1)
  %swa_c = icmp ne i32 %is_swa, 0
  %kc_cb = select i1 %swa_c, ptr addrspace(1) %kc_sw, ptr addrspace(1) %k_cache_in
  %vc_cb = select i1 %swa_c, ptr addrspace(1) %vc_sw, ptr addrspace(1) %v_cache_in
  %pos_cb = trunc i64 %ps_i to i32
  br label %work

work:
  %k_cache    = phi ptr addrspace(1) [%k_cache_in, %work_pre], [%kc_cb, %cb_ld]
  %v_cache    = phi ptr addrspace(1) [%v_cache_in, %work_pre], [%vc_cb, %cb_ld]
  %page_table = phi ptr addrspace(1) [%page_table_in, %work_pre], [%pt_cb, %cb_ld]
  %pos        = phi i32 [%pos_s, %work_pre], [%pos_cb, %cb_ld]
  %is_qr = icmp ult i32 %sub, 24
  %is_cp = icmp eq i32 %is_swa, 3
  br i1 %is_cp, label %do_cp_chk, label %do_norm_br
do_cp_chk:
  br i1 %is_qr, label %done, label %do_cp
do_cp:
  %ckh   = sub nuw i32 %sub, 24
  %ckh64 = zext i32 %ckh to i64
  %cl64  = zext i32 %lane to i64
  %cl4   = shl nuw i64 %cl64, 2
  %cb0   = shl nuw i64 %b64, 10
  %cb1   = shl nuw i64 %ckh64, 7
  %cba   = add nuw i64 %cb0, %cb1
  %csa   = add nuw i64 %cba, %cl4
  %cpk   = getelementptr inbounds half, ptr addrspace(1) %K, i64 %csa
  %cpv   = getelementptr inbounds half, ptr addrspace(1) %V, i64 %csa
  %ckv   = load <4 x half>, ptr addrspace(1) %cpk, align 8
  %cvv   = load <4 x half>, ptr addrspace(1) %cpv, align 8
  %csl   = and i32 %pos, 1023
  %csl64 = zext i32 %csl to i64
  %cd0   = shl nuw i64 %csl64, 10
  %cd1   = add nuw i64 %cd0, %cb1
  %cda   = add nuw i64 %cd1, %cl4
  %cdpk  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %cda
  %cdpv  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %cda
  store <4 x half> %ckv, ptr addrspace(1) %cdpk, align 8
  store <4 x half> %cvv, ptr addrspace(1) %cdpv, align 8
  br label %done
do_norm_br:
  br i1 %is_qr, label %do_qr, label %do_kv

do_qr:
  %h64 = zext i32 %sub to i64
  ; Global log-scaling tau = 1 + 0.1 * log(max(1, (pos+1)/8192))
  %gl  = icmp eq i32 %is_swa, 0
  %_t1 = add nuw i32 %pos, 1
  %p1f = uitofp i32 %_t1 to float
  %rat = fmul float %p1f, 0x3F20000000000000 ; 1/8192.0
  %clm = call float @llvm.maxnum.f32(float %rat, float 1.0)
  %lg  = call float @fast_log(float %clm)
  %tau_g = call float @llvm.fma.f32(float %lg, float 0x3FB99999A0000000, float 1.0) ; 0.1
  %tau = select i1 %gl, float %tau_g, float 1.0

  ; Q: [B, 24, 128] -> 4 contiguous elems per lane (lane*4..lane*4+3 -> single b64/b128 load+store!)
  %_t2 = mul nuw i64 %b64, 3072
  %_t3 = shl nuw i64 %h64, 7
  %qbase = add nuw i64 %_t2, %_t3
  %cbase = shl nuw i64 %h64, 7
  %l64   = zext i32 %lane to i64
  %l4_64 = shl nuw i64 %l64, 2
  %qa    = add nuw i64 %qbase, %l4_64
  %ca    = add nuw i64 %cbase, %l4_64
  %qv0   = call fastcc <4 x float> @ink_ld4_f16_or_f32(ptr addrspace(1) %Q, i64 %qa, i1 %qkv_f16)
  %cp0   = getelementptr inbounds float, ptr addrspace(1) %q_clip, i64 %ca
  %cv0   = load <4 x float>, ptr addrspace(1) %cp0, align 16
  %qm    = fmul <4 x float> %qv0, %cv0
  %qsq   = fmul <4 x float> %qm, %qm
  %qe0   = extractelement <4 x float> %qsq, i32 0
  %qe1   = extractelement <4 x float> %qsq, i32 1
  %qe2   = extractelement <4 x float> %qsq, i32 2
  %qe3   = extractelement <4 x float> %qsq, i32 3
  %qs01  = fadd float %qe0, %qe1
  %qs23  = fadd float %qe2, %qe3
  %qs3   = fadd float %qs01, %qs23
  %qtot  = call float @w32_sum(float %qs3)
  %qnrm  = call float @llvm.sqrt.f32(float %qtot)
  %qden  = call float @llvm.maxnum.f32(float %qnrm, float 0x4036A09E60000000)
  %_t18  = fdiv float 0x4036A09E60000000, %qden
  %qsc   = fmul float %_t18, %tau
  %qsc0  = insertelement <4 x float> undef, float %qsc, i32 0
  %qsc4  = shufflevector <4 x float> %qsc0, <4 x float> undef, <4 x i32> zeroinitializer
  %qout  = fmul <4 x float> %qm, %qsc4
  call fastcc void @ink_st4_f16_or_f32(ptr addrspace(1) %Q, i64 %qa, <4 x float> %qout, i1 %qkv_f16)

  ; R: [B, 24, 16] -> lanes 0..15 hold the 16 relative dims
  %_t30 = mul nuw i64 %b64, 384
  %_t31 = shl nuw i64 %h64, 4
  %rbase = add nuw i64 %_t30, %_t31
  %rcb   = shl nuw i64 %h64, 4
  %r_act = icmp ult i32 %lane, 16
  %r_l   = select i1 %r_act, i64 %l64, i64 0
  %_t32 = add nuw i64 %rbase, %r_l
  %_t1021 = getelementptr inbounds float, ptr addrspace(1) %R, i64 %_t32
  %rv0   = load float, ptr addrspace(1) %_t1021, align 4
  %_t33 = add nuw i64 %rcb, %r_l
  %_t1022 = getelementptr inbounds float, ptr addrspace(1) %r_clip, i64 %_t33
  %rc0   = load float, ptr addrspace(1) %_t1022, align 4
  %_t34 = fmul float %rv0, %rc0
  %rv    = select i1 %r_act, float %_t34, float 0.0
  %_t35 = fmul float %rv, %rv
  %rtot  = call float @w32_sum(float %_t35)
  %rnrm  = call float @llvm.sqrt.f32(float %rtot)
  %rden  = call float @llvm.maxnum.f32(float %rnrm, float 8.0)
  %_t36 = fdiv float 8.0, %rden
  %rsc   = fmul float %_t36, %tau
  br i1 %r_act, label %st_r, label %done

st_r:
  %_t37 = fmul float %rv, %rsc
  %_t38 = add nuw i64 %rbase, %l64
  %_t1023 = getelementptr inbounds float, ptr addrspace(1) %R, i64 %_t38
  store float %_t37, ptr addrspace(1) %_t1023, align 4
  br label %done

do_kv:
  %kh   = sub nuw i32 %sub, 24
  %kh64 = zext i32 %kh to i64
  %l64k = zext i32 %lane to i64
  %l4k  = shl nuw i64 %l64k, 2
  %_t39 = shl nuw i64 %b64, 10
  %_t40 = shl nuw i64 %kh64, 7
  %kbase = add nuw i64 %_t39, %_t40
  %ka    = add nuw i64 %kbase, %l4k
  %kv    = call fastcc <4 x float> @ink_ld4_f16_or_f32(ptr addrspace(1) %K, i64 %ka, i1 %qkv_f16)
  %ksq   = fmul <4 x float> %kv, %kv
  %ke0   = extractelement <4 x float> %ksq, i32 0
  %ke1   = extractelement <4 x float> %ksq, i32 1
  %ke2   = extractelement <4 x float> %ksq, i32 2
  %ke3   = extractelement <4 x float> %ksq, i32 3
  %ks01  = fadd float %ke0, %ke1
  %ks23  = fadd float %ke2, %ke3
  %ks3   = fadd float %ks01, %ks23
  %ktot  = call float @w32_sum(float %ks3)
  %knrm  = call float @llvm.sqrt.f32(float %ktot)
  %kden  = call float @llvm.maxnum.f32(float %knrm, float 0x4036A09E60000000)
  %ksc   = fdiv float 0x4036A09E60000000, %kden
  %ksc0  = insertelement <4 x float> undef, float %ksc, i32 0
  %ksc4  = shufflevector <4 x float> %ksc0, <4 x float> undef, <4 x i32> zeroinitializer
  %ko    = fmul <4 x float> %kv, %ksc4
  %kh4   = fptrunc <4 x float> %ko to <4 x half>

  %vv    = call fastcc <4 x float> @ink_ld4_f16_or_f32(ptr addrspace(1) %V, i64 %ka, i1 %qkv_f16)
  %vsq   = fmul <4 x float> %vv, %vv
  %ve0   = extractelement <4 x float> %vsq, i32 0
  %ve1   = extractelement <4 x float> %vsq, i32 1
  %ve2   = extractelement <4 x float> %vsq, i32 2
  %ve3   = extractelement <4 x float> %vsq, i32 3
  %vs01  = fadd float %ve0, %ve1
  %vs23  = fadd float %ve2, %ve3
  %vs3   = fadd float %vs01, %vs23
  %vtot  = call float @w32_sum(float %vs3)
  %vmn   = fmul float %vtot, 0x3F80000000000000 ; 1/128
  %vep   = fadd float %vmn, 0x3EB0C6F7A0000000
  %vsqt  = call float @llvm.sqrt.f32(float %vep)
  %vsc   = call float @llvm.amdgcn.rcp.f32(float %vsqt)
  %vsc0  = insertelement <4 x float> undef, float %vsc, i32 0
  %vsc4  = shufflevector <4 x float> %vsc0, <4 x float> undef, <4 x i32> zeroinitializer
  %vo    = fmul <4 x float> %vv, %vsc4
  %vh4   = fptrunc <4 x float> %vo to <4 x half>

  %swa_f = icmp ne i32 %is_swa, 0
  br i1 %swa_f, label %kv_swa, label %kv_gl
kv_swa:
  %sl_rg = and i32 %pos, 1023
  %is_ln = icmp eq i32 %is_swa, 2
  %sl_sw = select i1 %is_ln, i32 %b, i32 %sl_rg
  br label %kv_st
kv_gl:
  %pg_i  = lshr i32 %pos, 6
  %pg_o  = and i32 %pos, 63
  %pg64  = zext i32 %pg_i to i64
  %ptp   = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64
  %ppg   = load i32, ptr addrspace(1) %ptp, align 4
  %pp64  = shl nuw i32 %ppg, 6
  %sl_gl = add nuw i32 %pp64, %pg_o
  br label %kv_st
kv_st:
  %slot  = phi i32 [%sl_sw, %kv_swa], [%sl_gl, %kv_gl]
  %sl64  = zext i32 %slot to i64
  %sb0   = shl nuw i64 %sl64, 10
  %sb1   = add nuw i64 %sb0, %_t40
  %sa    = add nuw i64 %sb1, %l4k
  %pkc   = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %sa
  %pvc   = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %sa
  store <4 x half> %kh4, ptr addrspace(1) %pkc, align 8
  store <4 x half> %vh4, ptr addrspace(1) %pvc, align 8
  br label %done
done:
  ret void
}

; ============================================================================
; 9. ink_attn_splitk_w32 + ink_attn_reduce_w32:
;    On-the-fly Relative-Bias + Zero-Sink GQA-3 Split-K Flash-Decoding & Prefill!
;    Grid: B * 24 * n_splits * 32 (#1 = 32T; 4 head dims/lane = 128 exact!)
;    When n_splits == 1, writes directly to out[B, 24, 128] (skips reduce launch!)
; ============================================================================
@lds_ink_ck  = internal addrspace(3) global [16 x [128 x half]] undef, align 16
@lds_ink_cv  = internal addrspace(3) global [16 x [128 x half]] undef, align 16
@lds_ink_crb = internal addrspace(3) global [16 x [16 x float]] undef, align 4
@lds_ink_csc = internal addrspace(3) global [3 x [16 x float]] undef, align 4

; 3-Wave GQA-3 Tile-16 fdot2 + Parallel-16 fast_exp + LDS rel_bias Split-K Attention (cb_active + short ctx, 0 spills!)
; Grid: (B * 8 * n_splits) * 128 (#0 = 128T = 4 waves, 3 active GQA-3 Q-heads share 1 KV head = 3x less DRAM!)
define amdgpu_kernel void @ink_attn_splitk_w32(
    ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %R, ptr addrspace(1) noalias readonly %sinks, ptr addrspace(1) noalias readonly %rel_bias, ptr addrspace(1) noalias readonly %k_cache_in, ptr addrspace(1) noalias readonly %v_cache_in, ptr addrspace(1) noalias readonly %page_table_in, ptr addrspace(1) noalias %pm, ptr addrspace(1) noalias %pl, ptr addrspace(1) noalias %po, ptr addrspace(1) noalias %out_direct, ptr addrspace(1) noalias readonly %cb_meta, i64 %cb_off, i32 %base_pos, i32 %is_swa, i32 %n_splits, i32 %B) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %is_h0 = icmp eq i32 %half, 0
  %is_l0 = icmp eq i32 %lane, 0
  %act_w = icmp ult i32 %wave, 3
  %sp   = urem i32 %wg, %n_splits
  %bkh  = udiv i32 %wg, %n_splits
  %b    = lshr i32 %bkh, 3
  %kh   = and i32 %bkh, 7
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work_pre, label %done

work_pre:
  %b64   = zext i32 %b to i64
  %pos_s = add nuw i32 %base_pos, %b
  %cb_i  = ptrtoint ptr addrspace(1) %cb_meta to i64
  %is_cb = icmp ne i64 %cb_i, 0
  br i1 %is_cb, label %cb_ld, label %work

cb_ld:
  %mb0   = mul nuw i64 %b64, 6
  %mb1   = add nuw i64 %mb0, 1
  %mb2   = add nuw i64 %mb0, 2
  %mb3   = add nuw i64 %mb0, 3
  %mb4   = add nuw i64 %mb0, 4
  %p_sk  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb1
  %p_sv  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb2
  %p_pt  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb3
  %p_ps  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb4
  %sk_i  = load i64, ptr addrspace(1) %p_sk, align 8
  %sv_i  = load i64, ptr addrspace(1) %p_sv, align 8
  %pt_i  = load i64, ptr addrspace(1) %p_pt, align 8
  %ps_i  = load i64, ptr addrspace(1) %p_ps, align 8
  %sk_o  = add i64 %sk_i, %cb_off
  %sv_o  = add i64 %sv_i, %cb_off
  %kc_sw = inttoptr i64 %sk_o to ptr addrspace(1)
  %vc_sw = inttoptr i64 %sv_o to ptr addrspace(1)
  %pt_cb = inttoptr i64 %pt_i to ptr addrspace(1)
  %swa_c = icmp ne i32 %is_swa, 0
  %kc_cb = select i1 %swa_c, ptr addrspace(1) %kc_sw, ptr addrspace(1) %k_cache_in
  %vc_cb = select i1 %swa_c, ptr addrspace(1) %vc_sw, ptr addrspace(1) %v_cache_in
  %pos_cb = trunc i64 %ps_i to i32
  br label %work

work:
  %k_cache    = phi ptr addrspace(1) [%k_cache_in, %work_pre], [%kc_cb, %cb_ld]
  %v_cache    = phi ptr addrspace(1) [%v_cache_in, %work_pre], [%vc_cb, %cb_ld]
  %page_table = phi ptr addrspace(1) [%page_table_in, %work_pre], [%pt_cb, %cb_ld]
  %pos_q      = phi i32 [%pos_s, %work_pre], [%pos_cb, %cb_ld]
  %w_cl   = select i1 %act_w, i32 %wave, i32 0
  %kh3    = mul nuw i32 %kh, 3
  %qh     = add nuw i32 %kh3, %w_cl
  %qh64   = zext i32 %qh to i64
  %kh64   = zext i32 %kh to i64
  %kh128  = shl nuw i64 %kh64, 7
  %qh128  = shl nuw i64 %qh64, 7
  %qh16   = shl nuw i64 %qh64, 4
  %l64    = zext i32 %lane to i64
  %d4     = shl nuw i32 %lane, 2
  %d4_64  = zext i32 %d4 to i64
  %seq_len = add nuw i32 %pos_q, 1
  %swa_on = icmp ne i32 %is_swa, 0
  %swa_gt = icmp ugt i32 %seq_len, 1024
  %_t1    = and i1 %swa_on, %swa_gt
  %_t2    = sub nuw i32 %seq_len, 1024
  %k_min  = select i1 %_t1, i32 %_t2, i32 0
  %k_cnt  = sub nuw i32 %seq_len, %k_min
  %nsm1   = sub nuw i32 %n_splits, 1
  %kn1    = add nuw i32 %k_cnt, %nsm1
  %chunk  = udiv i32 %kn1, %n_splits
  %sp_c   = mul nuw i32 %sp, %chunk
  %tbeg0  = add nuw i32 %k_min, %sp_c
  %tend0  = add nuw i32 %tbeg0, %chunk
  %tb_ov  = icmp ugt i32 %tbeg0, %seq_len
  %t_beg  = select i1 %tb_ov, i32 %seq_len, i32 %tbeg0
  %te_ov  = icmp ugt i32 %tend0, %seq_len
  %t_end  = select i1 %te_ov, i32 %seq_len, i32 %tend0

  ; Load Q[4] as <2 x half> x 2, R[16], sink
  %qb0    = mul nuw i64 %b64, 3072
  %qbase  = add nuw i64 %qb0, %qh128
  %qa     = add nuw i64 %qbase, %d4_64
  %qp     = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %qa
  %qv     = load <4 x float>, ptr addrspace(1) %qp, align 16
  %qs     = fmul <4 x float> %qv, <float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000>
  %qh4    = fptrunc <4 x float> %qs to <4 x half>
  %ql     = shufflevector <4 x half> %qh4, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %qhi    = shufflevector <4 x half> %qh4, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %r_act  = icmp ult i32 %lane, 16
  %r_l    = select i1 %r_act, i64 %l64, i64 0
  %rb0    = mul nuw i64 %b64, 384
  %rb1    = add nuw i64 %rb0, %qh16
  %ra     = add nuw i64 %rb1, %r_l
  %rp     = getelementptr inbounds float, ptr addrspace(1) %R, i64 %ra
  %rv0    = load float, ptr addrspace(1) %rp, align 4
  %rv     = select i1 %r_act, float %rv0, float 0.0
  %sb0    = mul nuw i64 %b64, 24
  %sa     = add nuw i64 %sb0, %qh64
  %sp_g   = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %sa
  %sink   = load float, ptr addrspace(1) %sp_g, align 4

  %is_sp0 = icmp eq i32 %sp, 0
  %m_init = select i1 %is_sp0, float 0.0, float -1.0e30
  %l_init = select i1 %is_sp0, float 1.0, float 0.0
  %ld_tk0 = lshr i32 %tid, 4
  %ld_tk1 = add nuw i32 %ld_tk0, 8
  %ld_d8  = and i32 %tid, 15
  %ld_d   = shl nuw i32 %ld_d8, 3
  %ld_d64 = zext i32 %ld_d to i64
  %rb_r0  = lshr i32 %tid, 4
  %rb_r1  = add nuw i32 %rb_r0, 8
  %rb_c0  = and i32 %tid, 15
  %rb_c64 = zext i32 %rb_c0 to i64
  %has_k  = icmp ult i32 %t_beg, %t_end
  br i1 %has_k, label %tloop, label %finish

tloop:
  %tb = phi i32 [%t_beg, %work], [%tbn, %tnext]
  %m  = phi float [%m_init, %work], [%m_n, %tnext]
  %l  = phi float [%l_init, %work], [%l_n, %tnext]
  %o  = phi <4 x float> [zeroinitializer, %work], [%o_n, %tnext]
  %tl0_0  = add nuw i32 %tb, %ld_tk0
  %tok_0  = icmp ult i32 %tl0_0, %t_end
  %tld_0  = select i1 %tok_0, i32 %tl0_0, i32 %pos_q
  br i1 %swa_on, label %lswa_0, label %lgl_0
lswa_0:
  %kss_0  = and i32 %tld_0, 1023
  br label %ldo_0
lgl_0:
  %pgi_0  = lshr i32 %tld_0, 6
  %pgo_0  = and i32 %tld_0, 63
  %pg64_0 = zext i32 %pgi_0 to i64
  %ppg_0  = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64_0
  %phy_0  = load i32, ptr addrspace(1) %ppg_0, align 4
  %ph6_0  = shl nuw i32 %phy_0, 6
  %ksg_0  = add nuw i32 %ph6_0, %pgo_0
  br label %ldo_0
ldo_0:
  %ksl_0  = phi i32 [%kss_0, %lswa_0], [%ksg_0, %lgl_0]
  %ks64_0 = zext i32 %ksl_0 to i64
  %ko0_0  = shl nuw i64 %ks64_0, 10
  %ko1_0  = add nuw i64 %ko0_0, %kh128
  %kof_0  = add nuw i64 %ko1_0, %ld_d64
  %pkg_0  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %kof_0
  %pvg_0  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %kof_0
  %kvv_0  = load <8 x half>, ptr addrspace(1) %pkg_0, align 16
  %vvv_0  = load <8 x half>, ptr addrspace(1) %pvg_0, align 16
  %lkp_0  = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_ck, i32 0, i32 %ld_tk0, i32 %ld_d
  %lvp_0  = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_cv, i32 0, i32 %ld_tk0, i32 %ld_d
  store <8 x half> %kvv_0, ptr addrspace(3) %lkp_0, align 16
  store <8 x half> %vvv_0, ptr addrspace(3) %lvp_0, align 16
  %tl0_1  = add nuw i32 %tb, %ld_tk1
  %tok_1  = icmp ult i32 %tl0_1, %t_end
  %tld_1  = select i1 %tok_1, i32 %tl0_1, i32 %pos_q
  br i1 %swa_on, label %lswa_1, label %lgl_1
lswa_1:
  %kss_1  = and i32 %tld_1, 1023
  br label %ldo_1
lgl_1:
  %pgi_1  = lshr i32 %tld_1, 6
  %pgo_1  = and i32 %tld_1, 63
  %pg64_1 = zext i32 %pgi_1 to i64
  %ppg_1  = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64_1
  %phy_1  = load i32, ptr addrspace(1) %ppg_1, align 4
  %ph6_1  = shl nuw i32 %phy_1, 6
  %ksg_1  = add nuw i32 %ph6_1, %pgo_1
  br label %ldo_1
ldo_1:
  %ksl_1  = phi i32 [%kss_1, %lswa_1], [%ksg_1, %lgl_1]
  %ks64_1 = zext i32 %ksl_1 to i64
  %ko0_1  = shl nuw i64 %ks64_1, 10
  %ko1_1  = add nuw i64 %ko0_1, %kh128
  %kof_1  = add nuw i64 %ko1_1, %ld_d64
  %pkg_1  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %kof_1
  %pvg_1  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %kof_1
  %kvv_1  = load <8 x half>, ptr addrspace(1) %pkg_1, align 16
  %vvv_1  = load <8 x half>, ptr addrspace(1) %pvg_1, align 16
  %lkp_1  = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_ck, i32 0, i32 %ld_tk1, i32 %ld_d
  %lvp_1  = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_cv, i32 0, i32 %ld_tk1, i32 %ld_d
  store <8 x half> %kvv_1, ptr addrspace(3) %lkp_1, align 16
  store <8 x half> %vvv_1, ptr addrspace(3) %lvp_1, align 16
  %tb_p15   = add nuw i32 %tb, 15
  %d_base   = sub i32 %pos_q, %tb_p15
  %need_rel = icmp slt i32 %d_base, 1024
  br i1 %need_rel, label %rb_ld_0, label %ld_bar
rb_ld_0:
  %rbd_0  = add i32 %d_base, %rb_r0
  %rbok_0 = icmp ult i32 %rbd_0, 1024
  br i1 %rbok_0, label %rbg_0, label %rbz_0
rbg_0:
  %rbd64_0 = zext i32 %rbd_0 to i64
  %rbo0_0  = shl nuw i64 %rbd64_0, 4
  %rbo1_0  = add nuw i64 %rbo0_0, %rb_c64
  %rbp_0   = getelementptr inbounds float, ptr addrspace(1) %rel_bias, i64 %rbo1_0
  %rbvg_0  = load float, ptr addrspace(1) %rbp_0, align 4
  br label %rbs_0
rbz_0:
  br label %rbs_0
rbs_0:
  %rbv_0  = phi float [%rbvg_0, %rbg_0], [0.0, %rbz_0]
  %rblp_0 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_ink_crb, i32 0, i32 %rb_r0, i32 %rb_c0
  store float %rbv_0, ptr addrspace(3) %rblp_0, align 4
  br label %rb_ld_1
rb_ld_1:
  %rbd_1  = add i32 %d_base, %rb_r1
  %rbok_1 = icmp ult i32 %rbd_1, 1024
  br i1 %rbok_1, label %rbg_1, label %rbz_1
rbg_1:
  %rbd64_1 = zext i32 %rbd_1 to i64
  %rbo0_1  = shl nuw i64 %rbd64_1, 4
  %rbo1_1  = add nuw i64 %rbo0_1, %rb_c64
  %rbp_1   = getelementptr inbounds float, ptr addrspace(1) %rel_bias, i64 %rbo1_1
  %rbvg_1  = load float, ptr addrspace(1) %rbp_1, align 4
  br label %rbs_1
rbz_1:
  br label %rbs_1
rbs_1:
  %rbv_1  = phi float [%rbvg_1, %rbg_1], [0.0, %rbz_1]
  %rblp_1 = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_ink_crb, i32 0, i32 %rb_r1, i32 %rb_c0
  store float %rbv_1, ptr addrspace(3) %rblp_1, align 4
  br label %ld_bar

ld_bar:
  call void @wg_barrier()
  br i1 %act_w, label %qk_loop, label %tile_end

qk_loop:
  %tk    = phi i32 [0, %ld_bar], [%tkn, %qk_next]
  %t_cur = add nuw i32 %tb, %tk
  %t_in  = icmp ult i32 %t_cur, %t_end
  %lkp   = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_ck, i32 0, i32 %tk, i32 %d4
  %lk4   = load <4 x half>, ptr addrspace(3) %lkp, align 8
  %lk_lo = shufflevector <4 x half> %lk4, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %lk_hi = shufflevector <4 x half> %lk4, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %d0    = call float @llvm.amdgcn.fdot2(<2 x half> %ql,  <2 x half> %lk_lo, float 0.0, i1 false)
  %dp    = call float @llvm.amdgcn.fdot2(<2 x half> %qhi, <2 x half> %lk_hi, float %d0, i1 false)
  br i1 %need_rel, label %qk_rb, label %qk_red
qk_rb:
  %rbi   = sub nuw i32 15, %tk
  %rbl   = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @lds_ink_crb, i32 0, i32 %rbi, i32 %l16
  %rbv   = load float, ptr addrspace(3) %rbl, align 4
  %rbm   = fmul float %rv, %rbv
  %dpr   = fadd float %dp, %rbm
  br label %qk_red
qk_red:
  %dt    = phi float [%dp, %qk_loop], [%dpr, %qk_rb]
  %sum   = call float @w32_sum(float %dt)
  %sc0   = fsub float %sum, %sink
  %sv    = select i1 %t_in, float %sc0, float -1.0e30
  br i1 %is_l0, label %qk_st, label %qk_next
qk_st:
  %csp   = getelementptr inbounds [3 x [16 x float]], ptr addrspace(3) @lds_ink_csc, i32 0, i32 %wave, i32 %tk
  store float %sv, ptr addrspace(3) %csp, align 4
  br label %qk_next
qk_next:
  %tkn   = add nuw i32 %tk, 1
  %ctk   = icmp ult i32 %tkn, 16
  br i1 %ctk, label %qk_loop, label %sm_tile

sm_tile:
  call void @llvm.amdgcn.wave.barrier()
  %sp_w  = getelementptr inbounds [3 x [16 x float]], ptr addrspace(3) @lds_ink_csc, i32 0, i32 %wave, i32 %l16
  %ss    = load float, ptr addrspace(3) %sp_w, align 4
  %mt    = call fastcc float @w16_max(float %ss)
  %mn    = call float @llvm.maxnum.f32(float %m, float %mt)
  %mo_v  = fcmp ogt float %m, -1.0e20
  %dm    = fsub float %m, %mn
  %ae    = call float @fast_exp(float %dm)
  %alp   = select i1 %mo_v, float %ae, float 0.0
  %sv_ok = fcmp ogt float %ss, -1.0e20
  %ds    = fsub float %ss, %mn
  %we    = call float @fast_exp(float %ds)
  %wt    = select i1 %sv_ok, float %we, float 0.0
  %ls    = call fastcc float @w16_sum(float %wt)
  %ln    = call float @llvm.fma.f32(float %l, float %alp, float %ls)
  %av0   = insertelement <4 x float> undef, float %alp, i32 0
  %av4   = shufflevector <4 x float> %av0, <4 x float> undef, <4 x i32> zeroinitializer
  %os    = fmul <4 x float> %o, %av4
  br i1 %is_h0, label %sm_wst, label %pv_prep
sm_wst:
  store float %wt, ptr addrspace(3) %sp_w, align 4
  br label %pv_prep
pv_prep:
  call void @llvm.amdgcn.wave.barrier()
  br label %pv_loop
pv_loop:
  %vk    = phi i32 [0, %pv_prep], [%vkn, %pv_loop]
  %vo    = phi <4 x float> [%os, %pv_prep], [%von, %pv_loop]
  %lvp   = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_cv, i32 0, i32 %vk, i32 %d4
  %lv4   = load <4 x half>, ptr addrspace(3) %lvp, align 8
  %vf4   = fpext <4 x half> %lv4 to <4 x float>
  %wp    = getelementptr inbounds [3 x [16 x float]], ptr addrspace(3) @lds_ink_csc, i32 0, i32 %wave, i32 %vk
  %wv    = load float, ptr addrspace(3) %wp, align 4
  %wv0   = insertelement <4 x float> undef, float %wv, i32 0
  %wv4   = shufflevector <4 x float> %wv0, <4 x float> undef, <4 x i32> zeroinitializer
  %von   = call <4 x float> @llvm.fma.v4f32(<4 x float> %wv4, <4 x float> %vf4, <4 x float> %vo)
  %vkn   = add nuw i32 %vk, 1
  %cvk   = icmp ult i32 %vkn, 16
  br i1 %cvk, label %pv_loop, label %tile_end

tile_end:
  %m_n   = phi float [%m, %ld_bar], [%mn, %pv_loop]
  %l_n   = phi float [%l, %ld_bar], [%ln, %pv_loop]
  %o_n   = phi <4 x float> [%o, %ld_bar], [%von, %pv_loop]
  call void @wg_barrier()
  br label %tnext
tnext:
  %tbn   = add nuw i32 %tb, 16
  %ctb   = icmp ult i32 %tbn, %t_end
  br i1 %ctb, label %tloop, label %finish

finish:
  %mf    = phi float [%m_init, %work], [%m_n, %tnext]
  %lf    = phi float [%l_init, %work], [%l_n, %tnext]
  %of    = phi <4 x float> [zeroinitializer, %work], [%o_n, %tnext]
  br i1 %act_w, label %st_entry, label %done
st_entry:
  %is_dir = icmp eq i32 %n_splits, 1
  br i1 %is_dir, label %st_dir, label %st_sp
st_dir:
  %invl  = call float @llvm.amdgcn.rcp.f32(float %lf)
  %iv0   = insertelement <4 x float> undef, float %invl, i32 0
  %iv4   = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer
  %fv4   = fmul <4 x float> %of, %iv4
  %fa    = add nuw i64 %qbase, %d4_64
  %fp    = getelementptr inbounds float, ptr addrspace(1) %out_direct, i64 %fa
  store <4 x float> %fv4, ptr addrspace(1) %fp, align 16
  br label %done
st_sp:
  %ns64  = zext i32 %n_splits to i64
  %sp64  = zext i32 %sp to i64
  %bh0   = mul nuw i64 %b64, 24
  %bh1   = add nuw i64 %bh0, %qh64
  %sw0   = mul nuw i64 %bh1, %ns64
  %swg   = add nuw i64 %sw0, %sp64
  %pob   = shl nuw i64 %swg, 7
  %pa    = add nuw i64 %pob, %d4_64
  %pp    = getelementptr inbounds float, ptr addrspace(1) %po, i64 %pa
  store <4 x float> %of, ptr addrspace(1) %pp, align 16
  br i1 %is_l0, label %st_ml, label %done
st_ml:
  %pmp   = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %swg
  %plp   = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %swg
  store float %mf, ptr addrspace(1) %pmp, align 4
  store float %lf, ptr addrspace(1) %plp, align 4
  br label %done
done:
  ret void
}

; Reduce Split-K partial outputs -> out[B, 24, 128]
; Grid: B * 24 * 32 (#1 = 32T)
define amdgpu_kernel void @ink_attn_reduce_w32(
    ptr addrspace(1) noalias readonly %pm, ptr addrspace(1) noalias readonly %pl, ptr addrspace(1) noalias readonly %po, ptr addrspace(1) noalias %out, i32 %n_splits, i32 %B) #1 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = udiv i32 %wg, 24
  %qh   = urem i32 %wg, 24
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %done

work:
  %wg64 = zext i32 %wg to i64
  %ns64 = zext i32 %n_splits to i64
  %l64  = zext i32 %lane to i64
  %sbase = mul nuw i64 %wg64, %ns64
  br label %mloop

mloop:
  %s  = phi i32 [0, %work], [%sn, %mloop]
  %mx = phi float [-1.0e30, %work], [%mxn, %mloop]
  %_t1 = zext i32 %s to i64
  %_t2 = add nuw i64 %sbase, %_t1
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %_t2
  %mv = load float, ptr addrspace(1) %_t1001, align 4
  %mxn = call float @llvm.maxnum.f32(float %mx, float %mv)
  %sn = add nuw i32 %s, 1
  %cs = icmp ult i32 %sn, %n_splits
  br i1 %cs, label %mloop, label %rloop

rloop:
  %sr = phi i32 [0, %mloop], [%srn, %rloop]
  %ls = phi float [0.0, %mloop], [%lsn, %rloop]
  %a0 = phi float [0.0, %mloop], [%a0n, %rloop]
  %a1 = phi float [0.0, %mloop], [%a1n, %rloop]
  %a2 = phi float [0.0, %mloop], [%a2n, %rloop]
  %a3 = phi float [0.0, %mloop], [%a3n, %rloop]
  %_t3 = zext i32 %sr to i64
  %sidx = add nuw i64 %sbase, %_t3
  %_t1002 = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %sidx
  %ms = load float, ptr addrspace(1) %_t1002, align 4
  %_t1003 = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %sidx
  %lv = load float, ptr addrspace(1) %_t1003, align 4
  %_t4 = fsub float %ms, %mxn
  %sc = call float @fast_exp(float %_t4)
  %lsn = call float @llvm.fma.f32(float %lv, float %sc, float %ls)
  %pob = shl nuw i64 %sidx, 7
  %_t5 = add nuw i64 %pob, %l64
  %_t1004 = getelementptr inbounds float, ptr addrspace(1) %po, i64 %_t5
  %p0 = load float, ptr addrspace(1) %_t1004, align 4
  %_t6 = add nuw i64 %l64, 32
  %_t7 = add nuw i64 %pob, %_t6
  %_t1005 = getelementptr inbounds float, ptr addrspace(1) %po, i64 %_t7
  %p1 = load float, ptr addrspace(1) %_t1005, align 4
  %_t8 = add nuw i64 %l64, 64
  %_t9 = add nuw i64 %pob, %_t8
  %_t1006 = getelementptr inbounds float, ptr addrspace(1) %po, i64 %_t9
  %p2 = load float, ptr addrspace(1) %_t1006, align 4
  %_t10 = add nuw i64 %l64, 96
  %_t11 = add nuw i64 %pob, %_t10
  %_t1007 = getelementptr inbounds float, ptr addrspace(1) %po, i64 %_t11
  %p3 = load float, ptr addrspace(1) %_t1007, align 4
  %a0n = call float @llvm.fma.f32(float %p0, float %sc, float %a0)
  %a1n = call float @llvm.fma.f32(float %p1, float %sc, float %a1)
  %a2n = call float @llvm.fma.f32(float %p2, float %sc, float %a2)
  %a3n = call float @llvm.fma.f32(float %p3, float %sc, float %a3)
  %srn = add nuw i32 %sr, 1
  %csr = icmp ult i32 %srn, %n_splits
  br i1 %csr, label %rloop, label %store

store:
  %inv = call float @llvm.amdgcn.rcp.f32(float %lsn)
  %ob  = shl nuw i64 %wg64, 7
  %_t12 = fmul float %a0n, %inv
  %_t13 = add nuw i64 %ob, %l64
  %_t1008 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_t13
  store float %_t12, ptr addrspace(1) %_t1008, align 4
  %_t14 = fmul float %a1n, %inv
  %_t15 = add nuw i64 %l64, 32
  %_t16 = add nuw i64 %ob, %_t15
  %_t1009 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_t16
  store float %_t14, ptr addrspace(1) %_t1009, align 4
  %_t17 = fmul float %a2n, %inv
  %_t18 = add nuw i64 %l64, 64
  %_t19 = add nuw i64 %ob, %_t18
  %_t1010 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_t19
  store float %_t17, ptr addrspace(1) %_t1010, align 4
  %_t20 = fmul float %a3n, %inv
  %_t21 = add nuw i64 %l64, 96
  %_t22 = add nuw i64 %ob, %_t21
  %_t1011 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_t22
  store float %_t20, ptr addrspace(1) %_t1011, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 10. ink_gate_mul_q8_w32: attn_out * sigmoid(gate) -> Q8_0 (D=3072 -> 96 blocks)
;     Grid: B * 256 (#2 = 256T = 8 waves, 12 blocks/wave)
; ============================================================================
define amdgpu_kernel void @ink_gate_mul_q8_w32(
    ptr addrspace(1) noalias readonly %attn_out, ptr addrspace(1) noalias readonly %gate, ptr addrspace(1) noalias %out_f32, ptr addrspace(1) noalias %out_i8, ptr addrspace(1) noalias %out_sc, i32 %B) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done

work:
  %wg64   = zext i32 %wg to i64
  %base   = mul nuw i64 %wg64, 3072
  %scbase = mul nuw i64 %wg64, 96
  %l64    = zext i32 %lane to i64
  %l0     = icmp eq i32 %lane, 0
  %do_q8  = icmp ne ptr addrspace(1) %out_i8, null
  br label %loop

loop:
  %blk = phi i32 [%wave, %work], [%blkn, %next]
  %bok = icmp ult i32 %blk, 96
  br i1 %bok, label %body, label %done

body:
  %blk64 = zext i32 %blk to i64
  %_t1 = shl nuw i64 %blk64, 5
  %_t2 = add nuw i64 %_t1, %l64
  %idx = add nuw i64 %base, %_t2
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %attn_out, i64 %idx
  %av = load float, ptr addrspace(1) %_t1001, align 4
  %_t1002 = getelementptr inbounds float, ptr addrspace(1) %gate, i64 %idx
  %gv = load float, ptr addrspace(1) %_t1002, align 4
  %sg = call float @sigmoid_f32(float %gv)
  %yv = fmul float %av, %sg
  br i1 %do_q8, label %do_q8_st, label %do_f16_st

do_f16_st:
  %yh = fptrunc float %yv to half
  %hp = getelementptr inbounds half, ptr addrspace(1) %out_sc, i64 %idx
  store half %yh, ptr addrspace(1) %hp, align 2
  br label %next

do_q8_st:
  %_t1006 = getelementptr inbounds float, ptr addrspace(1) %out_f32, i64 %idx
  store float %yv, ptr addrspace(1) %_t1006, align 4
  %_t1003 = call float @llvm.fabs.f32(float %yv)
  %am = call float @w32_max(float %_t1003)
  %sc = fdiv float %am, 127.0
  %nz = fcmp ogt float %am, 0.0
  %_t3 = fdiv float 127.0, %am
  %isc = select i1 %nz, float %_t3, float 0.0
  %q8 = call i8 @f32_to_q8_elem(float %yv, float %isc)
  %_t1004 = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %idx
  store i8 %q8, ptr addrspace(1) %_t1004, align 1
  br i1 %l0, label %st_sc, label %next

st_sc:
  %_t4 = add nuw i64 %scbase, %blk64
  %_t1005 = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %_t4
  store float %sc, ptr addrspace(1) %_t1005, align 4
  br label %next

next:
  %blkn = add nuw i32 %blk, 8
  br label %loop

done:
  ret void
}

; ============================================================================
; 11. ink_add_f32_w32: out[i] = a[i] + b[i]
;     Grid: ((N + 127) / 128) * 128 (#0 = 128T)
; ============================================================================
define amdgpu_kernel void @ink_add_f32_w32(
    ptr addrspace(1) noalias readonly %a, ptr addrspace(1) noalias readonly %b, ptr addrspace(1) noalias %out, i32 %N) #0 {
entry:
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %_t1 = shl nuw i32 %wg, 7
  %i   = add nuw i32 %_t1, %tid
  %ok  = icmp ult i32 %i, %N
  br i1 %ok, label %work, label %done
work:
  %i64 = zext i32 %i to i64
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %a, i64 %i64
  %va = load float, ptr addrspace(1) %_t1001, align 4
  %_t1002 = getelementptr inbounds float, ptr addrspace(1) %b, i64 %i64
  %vb = load float, ptr addrspace(1) %_t1002, align 4
  %_t2 = fadd float %va, %vb
  %_t1003 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i64
  store float %_t2, ptr addrspace(1) %_t1003, align 4
  br label %done
done:
  ret void
}

; ============================================================================
; 12. ink_moe_topk8_128_w32: Sigmoid + optional exp_probs_b top-8 across 128 experts
;     weights = unbiased_sigmoid[e] / (sum + 1e-20) * 8.0
;     Grid: B * 32 (#1 = 32T; 4 experts/lane)
; ============================================================================
define amdgpu_kernel void @ink_moe_topk8_128_w32(
    ptr addrspace(1) noalias readonly %logits, ptr addrspace(1) noalias readonly %bias, ptr addrspace(1) noalias %exp_ids, ptr addrspace(1) noalias %exp_w, i32 %has_bias, i32 %B) #1 {
entry:
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %done

work:
  %b64 = zext i32 %b to i64
  %lbase = shl nuw i64 %b64, 7
  %l64 = zext i32 %lane to i64
  %hb  = icmp ne i32 %has_bias, 0

  %_t1 = add nuw i64 %lbase, %l64
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %_t1
  %_t1002 = load float, ptr addrspace(1) %_t1001, align 4
  %p0 = call float @sigmoid_f32(float %_t1002)
  %_t2 = add nuw i64 %l64, 32
  %_t3 = add nuw i64 %lbase, %_t2
  %_t1003 = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %_t3
  %_t1004 = load float, ptr addrspace(1) %_t1003, align 4
  %p1 = call float @sigmoid_f32(float %_t1004)
  %_t4 = add nuw i64 %l64, 64
  %_t5 = add nuw i64 %lbase, %_t4
  %_t1005 = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %_t5
  %_t1006 = load float, ptr addrspace(1) %_t1005, align 4
  %p2 = call float @sigmoid_f32(float %_t1006)
  %_t6 = add nuw i64 %l64, 96
  %_t7 = add nuw i64 %lbase, %_t6
  %_t1007 = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %_t7
  %_t1008 = load float, ptr addrspace(1) %_t1007, align 4
  %p3 = call float @sigmoid_f32(float %_t1008)

  %_t1009 = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %l64
  %_t1010 = load float, ptr addrspace(1) %_t1009, align 4
  %b0 = select i1 %hb, float %_t1010, float 0.0
  %_t8 = add nuw i64 %l64, 32
  %_t1011 = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %_t8
  %_t1012 = load float, ptr addrspace(1) %_t1011, align 4
  %b1 = select i1 %hb, float %_t1012, float 0.0
  %_t9 = add nuw i64 %l64, 64
  %_t1013 = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %_t9
  %_t1014 = load float, ptr addrspace(1) %_t1013, align 4
  %b2 = select i1 %hb, float %_t1014, float 0.0
  %_t10 = add nuw i64 %l64, 96
  %_t1015 = getelementptr inbounds float, ptr addrspace(1) %bias, i64 %_t10
  %_t1016 = load float, ptr addrspace(1) %_t1015, align 4
  %b3 = select i1 %hb, float %_t1016, float 0.0

  %s0_init = fadd float %p0, %b0
  %s1_init = fadd float %p1, %b1
  %s2_init = fadd float %p2, %b2
  %s3_init = fadd float %p3, %b3
  %ebase   = shl nuw i64 %b64, 3
  %l0      = icmp eq i32 %lane, 0
  br label %kloop

kloop:
  %k  = phi i32 [0, %work], [%kn, %knext]
  %s0 = phi float [%s0_init, %work], [%s0n, %knext]
  %s1 = phi float [%s1_init, %work], [%s1n, %knext]
  %s2 = phi float [%s2_init, %work], [%s2n, %knext]
  %s3 = phi float [%s3_init, %work], [%s3n, %knext]
  %wsum = phi float [0.0, %work], [%wsumn, %knext]

  ; Local max across 4 slots in this lane
  %c01 = fcmp oge float %s0, %s1
  %m01 = select i1 %c01, float %s0, float %s1
  %_t11 = add nuw i32 %lane, 32
  %i01 = select i1 %c01, i32 %lane, i32 %_t11
  %u01 = select i1 %c01, float %p0, float %p1

  %c23 = fcmp oge float %s2, %s3
  %m23 = select i1 %c23, float %s2, float %s3
  %_t12 = add nuw i32 %lane, 64
  %_t13 = add nuw i32 %lane, 96
  %i23 = select i1 %c23, i32 %_t12, i32 %_t13
  %u23 = select i1 %c23, float %p2, float %p3

  %c03 = fcmp oge float %m01, %m23
  %lmx = select i1 %c03, float %m01, float %m23
  %lid = select i1 %c03, i32 %i01, i32 %i23
  %lun = select i1 %c03, float %u01, float %u23

  %gmx = call float @w32_max(float %lmx)
  %hit = fcmp oeq float %lmx, %gmx
  %msk = call i32 @llvm.amdgcn.ballot.i32(i1 %hit)
  %win_lane = call i32 @llvm.cttz.i32(i32 %msk, i1 true)
  %is_win = icmp eq i32 %lane, %win_lane
  ; Broadcast winner id & unbiased prob via w32_sum (only winner contributes)
  %_t14 = uitofp i32 %lid to float
  %wid_f = select i1 %is_win, float %_t14, float 0.0
  %wid_s = call float @w32_sum(float %wid_f)
  %_t15 = fadd float %wid_s, 0.25
  %wid   = fptoui float %_t15 to i32
  %wpr_v = select i1 %is_win, float %lun, float 0.0
  %wpr   = call float @w32_sum(float %wpr_v)

  %wsumn = fadd float %wsum, %wpr
  br i1 %l0, label %st_k, label %mask_k

st_k:
  %k64 = zext i32 %k to i64
  %_t16 = add nuw i64 %ebase, %k64
  %_t1017 = getelementptr inbounds i32, ptr addrspace(1) %exp_ids, i64 %_t16
  store i32 %wid, ptr addrspace(1) %_t1017, align 4
  %_t17 = add nuw i64 %ebase, %k64
  %_t1018 = getelementptr inbounds float, ptr addrspace(1) %exp_w, i64 %_t17
  store float %wpr, ptr addrspace(1) %_t1018, align 4
  br label %mask_k

mask_k:
  %_t18 = icmp eq i32 %wid, %lane
  %s0n = select i1 %_t18, float -1.0e30, float %s0
  %_t19 = add nuw i32 %lane, 32
  %_t20 = icmp eq i32 %wid, %_t19
  %s1n = select i1 %_t20, float -1.0e30, float %s1
  %_t21 = add nuw i32 %lane, 64
  %_t22 = icmp eq i32 %wid, %_t21
  %s2n = select i1 %_t22, float -1.0e30, float %s2
  %_t23 = add nuw i32 %lane, 96
  %_t24 = icmp eq i32 %wid, %_t23
  %s3n = select i1 %_t24, float -1.0e30, float %s3
  br label %knext

knext:
  %kn = add nuw i32 %k, 1
  %ck = icmp ult i32 %kn, 8
  br i1 %ck, label %kloop, label %norm_w

norm_w:
  ; Lanes 0..7 normalize exp_w[b, 0..7] *= 8.0 / (wsum + 1e-20)
  %lt8 = icmp ult i32 %lane, 8
  br i1 %lt8, label %do_nw, label %done

do_nw:
  %den = fadd float %wsumn, 0x3BC79CA100000000 ; 1e-20
  %fac = fdiv float 8.0, %den
  %_t25 = add nuw i64 %ebase, %l64
  %wp  = getelementptr inbounds float, ptr addrspace(1) %exp_w, i64 %_t25
  %wv0 = load float, ptr addrspace(1) %wp, align 4
  %_t26 = fmul float %wv0, %fac
  store float %_t26, ptr addrspace(1) %wp, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 13. ink_moe_nvfp4_sdot4_w32: Native 100% Bit-Exact NVFP4 x Q8_0 MoE GEMV/Batch
;     nibbles: [128, N, K/2] u8 (16B coalesced), ue4m3: [128, N, K/16] u8, exp_sc: [128] f32
;     x_i8: [B, K] (gate_up, x_is_per_exp=0) or [B, 8, K] (down, x_is_per_exp=1)
;     out: [B, 8, N] F32
;     Grid: B * 8 * ((N + 3) / 4) * 128 (#0 = 128T = 4 waves, 1 row/wave)
; ============================================================================

; ============================================================================
; 14. ink_moe_q8_sdot4_w32: Native Q8_0 x Q8_0 MoE for blk.20..23
;     W_q8: [128, N, K/32] Q8_0 (34B/block)
;     Grid: B * 8 * ((N + 3) / 4) * 128 (#0 = 128T = 4 waves, 1 row/wave)
; ============================================================================

; ============================================================================
; 15. ink_situ_q8_w32: Fused SITU(gate, up) + Q8_0 quantize
;     gate_up: [B*8, 2304] (gate=0..1151, up=1152..2303)
;     situ(g, u) = 4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)
;     out_i8: [B*8, 1152], out_sc: [B*8, 36]
;     Grid: (B * 8) * 256 (#2 = 256T = 8 waves, 36 blocks of 32)
; ============================================================================
define amdgpu_kernel void @ink_situ_q8_w32(
    ptr addrspace(1) noalias readonly %gate_up, ptr addrspace(1) noalias %out_i8, ptr addrspace(1) noalias %out_sc, i32 %B8) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B8
  br i1 %ok, label %work, label %done

work:
  %wg64   = zext i32 %wg to i64
  %gu_b   = mul nuw i64 %wg64, 2304
  %o_b    = mul nuw i64 %wg64, 1152
  %sc_b   = mul nuw i64 %wg64, 36
  %l64    = zext i32 %lane to i64
  %l0     = icmp eq i32 %lane, 0
  br label %loop

loop:
  %blk = phi i32 [%wave, %work], [%blkn, %next]
  %bok = icmp ult i32 %blk, 36
  br i1 %bok, label %body, label %done

body:
  %blk64 = zext i32 %blk to i64
  %_t1 = shl nuw i64 %blk64, 5
  %d = add nuw i64 %_t1, %l64
  %_t2 = add nuw i64 %gu_b, %d
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %gate_up, i64 %_t2
  %g = load float, ptr addrspace(1) %_t1001, align 4
  %_t3 = add nuw i64 %d, 1152
  %_t4 = add nuw i64 %gu_b, %_t3
  %_t1002 = getelementptr inbounds float, ptr addrspace(1) %gate_up, i64 %_t4
  %u = load float, ptr addrspace(1) %_t1002, align 4
  %_t5 = fmul float %g, 0.25
  %tg = call float @ink_tanh_f32(float %_t5)
  %sg = call float @sigmoid_f32(float %g)
  %_t6 = fmul float %u, 0x3FA47AE140000000
  %tu = call float @ink_tanh_f32(float %_t6) ; 1/25 = 0.04
  %_t7 = fmul float %tg, 4.0
  %_t8 = fmul float %_t7, %sg
  %_t9 = fmul float %tu, 25.0
  %act = fmul float %_t8, %_t9
  %_t1003 = call float @llvm.fabs.f32(float %act)
  %am = call float @w32_max(float %_t1003)
  %sc = fdiv float %am, 127.0
  %nz = fcmp ogt float %am, 0.0
  %_t10 = fdiv float 127.0, %am
  %isc = select i1 %nz, float %_t10, float 0.0
  %q8 = call i8 @f32_to_q8_elem(float %act, float %isc)
  %_t11 = add nuw i64 %o_b, %d
  %_t1004 = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %_t11
  store i8 %q8, ptr addrspace(1) %_t1004, align 1
  br i1 %l0, label %st_sc, label %next

st_sc:
  %_t12 = add nuw i64 %sc_b, %blk64
  %_t1005 = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %_t12
  store float %sc, ptr addrspace(1) %_t1005, align 4
  br label %next

next:
  %blkn = add nuw i32 %blk, 8
  br label %loop

done:
  ret void
}

; ============================================================================
; 16. ink_moe_reduce_w32: Weighted sum of 8 routed experts [B, 8, 2304] -> [B, 2304]
;     Grid: B * 18 * 128 (#0 = 128T)
; ============================================================================
define amdgpu_kernel void @ink_moe_reduce_w32(
    ptr addrspace(1) noalias readonly %exp_down, ptr addrspace(1) noalias readonly %exp_w, ptr addrspace(1) noalias %out, i32 %B) #0 {
entry:
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = udiv i32 %wg, 18
  %blk = urem i32 %wg, 18
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %done

work:
  %b64 = zext i32 %b to i64
  %_t1 = shl nuw i32 %blk, 7
  %_t2 = add nuw i32 %_t1, %tid
  %d64 = zext i32 %_t2 to i64
  %ebase = shl nuw i64 %b64, 3
  %_t3 = mul nuw i64 %ebase, 2304
  %dbase = add nuw i64 %_t3, %d64
  br label %loop

loop:
  %e   = phi i32 [0, %work], [%en, %loop]
  %acc = phi float [0.0, %work], [%accn, %loop]
  %e64 = zext i32 %e to i64
  %_t4 = add nuw i64 %ebase, %e64
  %_t1001 = getelementptr inbounds float, ptr addrspace(1) %exp_w, i64 %_t4
  %w   = load float, ptr addrspace(1) %_t1001, align 4
  %_t5 = mul nuw i64 %e64, 2304
  %_t6 = add nuw i64 %dbase, %_t5
  %_t1002 = getelementptr inbounds float, ptr addrspace(1) %exp_down, i64 %_t6
  %v   = load float, ptr addrspace(1) %_t1002, align 4
  %accn = call float @llvm.fma.f32(float %w, float %v, float %acc)
  %en  = add nuw i32 %e, 1
  %ce  = icmp ult i32 %en, 8
  br i1 %ce, label %loop, label %st

st:
  %_t7 = mul nuw i64 %b64, 2304
  %_t8 = add nuw i64 %_t7, %d64
  %_t1003 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_t8
  store float %accn, ptr addrspace(1) %_t1003, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 17. ink_softcap_mask_w32: 30 * tanh(x / 30) for v < V_unpad, -1e30 for v >= V_unpad
;     Grid: ((B * V_pad + 127) / 128) * 128 (#0 = 128T)
; ============================================================================
define internal fastcc void @ink_red4_do(
    ptr addrspace(1) %exp_down_f16, ptr addrspace(1) %out, i64 %e_off, i64 %o_base, i64 %d64,
    <4 x float> %wv0, <4 x float> %wv1, i1 %out_f16) alwaysinline {
  %dbase = add nuw i64 %e_off, %d64
  %w_0  = extractelement <4 x float> %wv0, i32 0
  %ws_0 = insertelement <4 x float> undef, float %w_0, i32 0
  %w4_0 = shufflevector <4 x float> %ws_0, <4 x float> undef, <4 x i32> zeroinitializer
  %di_0 = add nuw i64 %dbase, 0
  %pd_0 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_0
  %vh_0 = load <4 x half>, ptr addrspace(1) %pd_0, align 8
  %vf_0 = fpext <4 x half> %vh_0 to <4 x float>
  %acc_0 = fmul <4 x float> %w4_0, %vf_0
  %w_1  = extractelement <4 x float> %wv0, i32 1
  %ws_1 = insertelement <4 x float> undef, float %w_1, i32 0
  %w4_1 = shufflevector <4 x float> %ws_1, <4 x float> undef, <4 x i32> zeroinitializer
  %di_1 = add nuw i64 %dbase, 2304
  %pd_1 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_1
  %vh_1 = load <4 x half>, ptr addrspace(1) %pd_1, align 8
  %vf_1 = fpext <4 x half> %vh_1 to <4 x float>
  %acc_1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_1, <4 x float> %vf_1, <4 x float> %acc_0)
  %w_2  = extractelement <4 x float> %wv0, i32 2
  %ws_2 = insertelement <4 x float> undef, float %w_2, i32 0
  %w4_2 = shufflevector <4 x float> %ws_2, <4 x float> undef, <4 x i32> zeroinitializer
  %di_2 = add nuw i64 %dbase, 4608
  %pd_2 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_2
  %vh_2 = load <4 x half>, ptr addrspace(1) %pd_2, align 8
  %vf_2 = fpext <4 x half> %vh_2 to <4 x float>
  %acc_2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_2, <4 x float> %vf_2, <4 x float> %acc_1)
  %w_3  = extractelement <4 x float> %wv0, i32 3
  %ws_3 = insertelement <4 x float> undef, float %w_3, i32 0
  %w4_3 = shufflevector <4 x float> %ws_3, <4 x float> undef, <4 x i32> zeroinitializer
  %di_3 = add nuw i64 %dbase, 6912
  %pd_3 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_3
  %vh_3 = load <4 x half>, ptr addrspace(1) %pd_3, align 8
  %vf_3 = fpext <4 x half> %vh_3 to <4 x float>
  %acc_3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_3, <4 x float> %vf_3, <4 x float> %acc_2)
  %w_4  = extractelement <4 x float> %wv1, i32 0
  %ws_4 = insertelement <4 x float> undef, float %w_4, i32 0
  %w4_4 = shufflevector <4 x float> %ws_4, <4 x float> undef, <4 x i32> zeroinitializer
  %di_4 = add nuw i64 %dbase, 9216
  %pd_4 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_4
  %vh_4 = load <4 x half>, ptr addrspace(1) %pd_4, align 8
  %vf_4 = fpext <4 x half> %vh_4 to <4 x float>
  %acc_4 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_4, <4 x float> %vf_4, <4 x float> %acc_3)
  %w_5  = extractelement <4 x float> %wv1, i32 1
  %ws_5 = insertelement <4 x float> undef, float %w_5, i32 0
  %w4_5 = shufflevector <4 x float> %ws_5, <4 x float> undef, <4 x i32> zeroinitializer
  %di_5 = add nuw i64 %dbase, 11520
  %pd_5 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_5
  %vh_5 = load <4 x half>, ptr addrspace(1) %pd_5, align 8
  %vf_5 = fpext <4 x half> %vh_5 to <4 x float>
  %acc_5 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_5, <4 x float> %vf_5, <4 x float> %acc_4)
  %w_6  = extractelement <4 x float> %wv1, i32 2
  %ws_6 = insertelement <4 x float> undef, float %w_6, i32 0
  %w4_6 = shufflevector <4 x float> %ws_6, <4 x float> undef, <4 x i32> zeroinitializer
  %di_6 = add nuw i64 %dbase, 13824
  %pd_6 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_6
  %vh_6 = load <4 x half>, ptr addrspace(1) %pd_6, align 8
  %vf_6 = fpext <4 x half> %vh_6 to <4 x float>
  %acc_6 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_6, <4 x float> %vf_6, <4 x float> %acc_5)
  %w_7  = extractelement <4 x float> %wv1, i32 3
  %ws_7 = insertelement <4 x float> undef, float %w_7, i32 0
  %w4_7 = shufflevector <4 x float> %ws_7, <4 x float> undef, <4 x i32> zeroinitializer
  %di_7 = add nuw i64 %dbase, 16128
  %pd_7 = getelementptr inbounds half, ptr addrspace(1) %exp_down_f16, i64 %di_7
  %vh_7 = load <4 x half>, ptr addrspace(1) %pd_7, align 8
  %vf_7 = fpext <4 x half> %vh_7 to <4 x float>
  %acc_7 = call <4 x float> @llvm.fma.v4f32(<4 x float> %w4_7, <4 x float> %vf_7, <4 x float> %acc_6)
  %oo = add nuw i64 %o_base, %d64
  br i1 %out_f16, label %st_h, label %st_f
st_h:
  %oh  = fptrunc <4 x float> %acc_7 to <4 x half>
  %poh = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oo
  store <4 x half> %oh, ptr addrspace(1) %poh, align 8
  ret void
st_f:
  %pof = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oo
  store <4 x float> %acc_7, ptr addrspace(1) %pof, align 16
  ret void
}

define amdgpu_kernel void @ink_moe_reduce_f16_w32(
    ptr addrspace(1) noalias readonly %exp_down_f16, ptr addrspace(1) noalias readonly %exp_w, ptr addrspace(1) noalias %out, i32 %B) #9 {
entry:
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %out_f16 = icmp slt i32 %B, 0
  %B_cnt   = and i32 %B, 2147483647
  %okb = icmp ult i32 %b, %B_cnt
  br i1 %okb, label %work, label %done
work:
  %b64    = zext i32 %b to i64
  %ebase  = shl nuw i64 %b64, 3
  %e_off  = mul nuw i64 %ebase, 2304
  %o_base = mul nuw i64 %b64, 2304
  %pw0    = getelementptr inbounds float, ptr addrspace(1) %exp_w, i64 %ebase
  %pw4    = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 4
  %wv0    = load <4 x float>, ptr addrspace(1) %pw0, align 16
  %wv1    = load <4 x float>, ptr addrspace(1) %pw4, align 16
  %t64    = zext i32 %tid to i64
  %d0     = shl nuw i64 %t64, 2
  %d1     = add nuw i64 %d0, 768
  %d2     = add nuw i64 %d0, 1536
  call fastcc void @ink_red4_do(ptr addrspace(1) %exp_down_f16, ptr addrspace(1) %out, i64 %e_off, i64 %o_base, i64 %d0, <4 x float> %wv0, <4 x float> %wv1, i1 %out_f16)
  call fastcc void @ink_red4_do(ptr addrspace(1) %exp_down_f16, ptr addrspace(1) %out, i64 %e_off, i64 %o_base, i64 %d1, <4 x float> %wv0, <4 x float> %wv1, i1 %out_f16)
  call fastcc void @ink_red4_do(ptr addrspace(1) %exp_down_f16, ptr addrspace(1) %out, i64 %e_off, i64 %o_base, i64 %d2, <4 x float> %wv0, <4 x float> %wv1, i1 %out_f16)
  br label %done
done:
  ret void
}

define amdgpu_kernel void @ink_softcap_mask_w32(
    ptr addrspace(1) noalias %logits, i32 %V_pad, i32 %V_unpad, i32 %B) #0 {
entry:
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %_t1 = shl nuw i32 %wg, 7
  %idx = add nuw i32 %_t1, %tid
  %tot = mul nuw i32 %B, %V_pad
  %ok  = icmp ult i32 %idx, %tot
  br i1 %ok, label %work, label %done

work:
  %v = urem i32 %idx, %V_pad
  %idx64 = zext i32 %idx to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %idx64
  %in_u = icmp ult i32 %v, %V_unpad
  br i1 %in_u, label %cap, label %mask

cap:
  %x  = load float, ptr addrspace(1) %p, align 4
  %_t2 = fmul float %x, 0x3FA1111120000000
  %tx = call float @ink_tanh_f32(float %_t2) ; 1/30.0
  %_t3 = fmul float %tx, 30.0
  store float %_t3, ptr addrspace(1) %p, align 4
  br label %done

mask:
  store float -1.0e30, ptr addrspace(1) %p, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 18. Grouped Compact MoE (GROUP_SZ=4): 128-expert zero-atomic GPU grouper
;     + NVFP4 & Q8_0 Grouped-4 sdot4 kernels (3.5-4x faster prefill + 1.6x faster B=8 verify!)
; ============================================================================
@lds_ink_gcnt = internal addrspace(3) global [128 x i32] undef, align 16
@lds_ink_gpos = internal addrspace(3) global [128 x i32] undef, align 16

; Grid: 1 * 128 (#0 = 128T, 1 thread per expert e = 0..127)
; (ink_moe_group_128_w32 merged into unified kernel)

@lds_pg_w = internal addrspace(3) global [8 x i32] undef, align 16
@lds_pg_n = internal addrspace(3) global [132 x i32] undef, align 16

define internal void @ink_wg_bar_lds() alwaysinline {
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)\0As_barrier", "~{memory}"()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

; Pass 1: Grid = 128 * 256, WG = 256. Writes exp_cnt[e] to grp_total[1 + e].
define amdgpu_kernel void @ink_moe_grp_cnt_w32(
    ptr addrspace(1) noalias readonly %exp_ids,
    ptr addrspace(1) noalias %grp_total,
    i32 %B) #2 {
entry:
  %e    = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %tot  = shl nuw i32 %B, 3
  br label %loop

loop:
  %i   = phi i32 [ %tid, %entry ], [ %in, %loop ]
  %cnt = phi i32 [ 0, %entry ], [ %cntn, %loop ]
  %ok  = icmp ult i32 %i, %tot
  %ic  = select i1 %ok, i32 %i, i32 0
  %i64 = zext i32 %ic to i64
  %p   = getelementptr inbounds i32, ptr addrspace(1) %exp_ids, i64 %i64
  %v   = load i32, ptr addrspace(1) %p, align 4
  %eq  = icmp eq i32 %v, %e
  %hit = and i1 %ok, %eq
  %bm  = call i32 @llvm.amdgcn.ballot.i32(i1 %hit)
  %wc  = call i32 @llvm.ctpop.i32(i32 %bm)
  %cntn = add nuw i32 %cnt, %wc
  %in  = add nuw i32 %i, 256
  %more = icmp ult i32 %in, %tot
  br i1 %more, label %loop, label %red

red:
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_w, label %bar
st_w:
  %pw = getelementptr inbounds [8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 %wave
  store i32 %cntn, ptr addrspace(3) %pw, align 4
  br label %bar
bar:
  call void @ink_wg_bar_lds()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %sum8, label %done
sum8:
  %w0 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 0), align 4
  %w1 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 1), align 4
  %w2 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 2), align 4
  %w3 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 3), align 4
  %w4 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 4), align 4
  %w5 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 5), align 4
  %w6 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 6), align 4
  %w7 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 7), align 4
  %s01 = add nuw i32 %w0, %w1
  %s23 = add nuw i32 %w2, %w3
  %s45 = add nuw i32 %w4, %w5
  %s67 = add nuw i32 %w6, %w7
  %s03 = add nuw i32 %s01, %s23
  %s47 = add nuw i32 %s45, %s67
  %st  = add nuw i32 %s03, %s47
  %ep1 = add nuw i32 %e, 1
  %ep64 = zext i32 %ep1 to i64
  %po  = getelementptr inbounds i32, ptr addrspace(1) %grp_total, i64 %ep64
  store i32 %st, ptr addrspace(1) %po, align 4
  br label %done
done:
  ret void
}

; Pass 2: Grid = 128 * 256, WG = 256. Reads exp_cnt from grp_total[1..128], writes grp_total[0] & emits all groups!
define amdgpu_kernel void @ink_moe_grp_emit_w32(
    ptr addrspace(1) noalias readonly %exp_ids,
    ptr addrspace(1) noalias %grp_exp,
    ptr addrspace(1) noalias %grp_cnt,
    ptr addrspace(1) noalias %grp_tok,
    ptr addrspace(1) noalias %grp_out,
    ptr addrspace(1) noalias %grp_total,
    i32 %B,
    i32 %gshift) #2 {
entry:
  %e     = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %tot   = shl nuw i32 %B, 3
  %gsz   = shl nuw i32 1, %gshift
  %gmsk  = sub nuw i32 %gsz, 1
  %gs64  = zext i32 %gshift to i64

  %lt128 = icmp ult i32 %tid, 128
  br i1 %lt128, label %ld_c, label %c_bar
ld_c:
  %tp1  = add nuw i32 %tid, 1
  %tp64 = zext i32 %tp1 to i64
  %pc   = getelementptr inbounds i32, ptr addrspace(1) %grp_total, i64 %tp64
  %cv   = load i32, ptr addrspace(1) %pc, align 4
  %ca   = add nuw i32 %cv, %gmsk
  %ngv  = lshr i32 %ca, %gshift
  %pln  = getelementptr inbounds [132 x i32], ptr addrspace(3) @lds_pg_n, i32 0, i32 %tid
  store i32 %ngv, ptr addrspace(3) %pln, align 4
  %is_e = icmp eq i32 %tid, %e
  br i1 %is_e, label %st_ce, label %c_bar
st_ce:
  store i32 %cv, ptr addrspace(3) getelementptr inbounds ([132 x i32], ptr addrspace(3) @lds_pg_n, i32 0, i32 129), align 4
  br label %c_bar
c_bar:
  call void @ink_wg_bar_lds()
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %scan, label %s_bar
scan:
  br label %sloop
sloop:
  %k    = phi i32 [ 0, %scan ], [ %kn, %s_add ]
  %acc  = phi i32 [ 0, %scan ], [ %accn, %s_add ]
  %keq  = icmp eq i32 %k, %e
  br i1 %keq, label %rec_b, label %s_add
rec_b:
  store i32 %acc, ptr addrspace(3) getelementptr inbounds ([132 x i32], ptr addrspace(3) @lds_pg_n, i32 0, i32 128), align 4
  br label %s_add
s_add:
  %pk   = getelementptr inbounds [132 x i32], ptr addrspace(3) @lds_pg_n, i32 0, i32 %k
  %gk   = load i32, ptr addrspace(3) %pk, align 4
  %accn = add nuw i32 %acc, %gk
  %kn   = add nuw i32 %k, 1
  %cm   = icmp ult i32 %kn, 128
  br i1 %cm, label %sloop, label %sdone
sdone:
  %is_e0 = icmp eq i32 %e, 0
  br i1 %is_e0, label %st_tot, label %s_bar
st_tot:
  store i32 %accn, ptr addrspace(1) %grp_total, align 4
  br label %s_bar

s_bar:
  call void @ink_wg_bar_lds()
  %cnt_e  = load i32, ptr addrspace(3) getelementptr inbounds ([132 x i32], ptr addrspace(3) @lds_pg_n, i32 0, i32 129), align 4
  %has_e  = icmp ugt i32 %cnt_e, 0
  br i1 %has_e, label %emit_pre, label %done

emit_pre:
  %base_g = load i32, ptr addrspace(3) getelementptr inbounds ([132 x i32], ptr addrspace(3) @lds_pg_n, i32 0, i32 128), align 4
  %lbit   = shl nuw i32 1, %lane
  %lmask  = sub nuw i32 %lbit, 1
  %is_l0  = icmp eq i32 %lane, 0
  %pw_me  = getelementptr inbounds [8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 %wave
  br label %eloop

eloop:
  %base_i = phi i32 [ 0, %emit_pre ], [ %base_n, %enext ]
  %seen   = phi i32 [ 0, %emit_pre ], [ %seen_n, %enext ]
  %idx_i  = add nuw i32 %base_i, %tid
  %ok_i   = icmp ult i32 %idx_i, %tot
  %ic_i   = select i1 %ok_i, i32 %idx_i, i32 0
  %ic64   = zext i32 %ic_i to i64
  %pe     = getelementptr inbounds i32, ptr addrspace(1) %exp_ids, i64 %ic64
  %ev     = load i32, ptr addrspace(1) %pe, align 4
  %eq     = icmp eq i32 %ev, %e
  %hit    = and i1 %ok_i, %eq
  %bm     = call i32 @llvm.amdgcn.ballot.i32(i1 %hit)
  %w_cnt  = call i32 @llvm.ctpop.i32(i32 %bm)
  %bm_lo  = and i32 %bm, %lmask
  %in_w   = call i32 @llvm.ctpop.i32(i32 %bm_lo)
  br i1 %is_l0, label %st_wc, label %w_bar
st_wc:
  store i32 %w_cnt, ptr addrspace(3) %pw_me, align 4
  br label %w_bar
w_bar:
  call void @ink_wg_bar_lds()
  %c0 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 0), align 4
  %c1 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 1), align 4
  %c2 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 2), align 4
  %c3 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 3), align 4
  %c4 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 4), align 4
  %c5 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 5), align 4
  %c6 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 6), align 4
  %c7 = load i32, ptr addrspace(3) getelementptr inbounds ([8 x i32], ptr addrspace(3) @lds_pg_w, i32 0, i32 7), align 4
  %p1 = add nuw i32 %c0, %c1
  %p2 = add nuw i32 %p1, %c2
  %p3 = add nuw i32 %p2, %c3
  %p4 = add nuw i32 %p3, %c4
  %p5 = add nuw i32 %p4, %c5
  %p6 = add nuw i32 %p5, %c6
  %ctot = add nuw i32 %p6, %c7
  %f0 = icmp ugt i32 %wave, 0
  %f1 = icmp ugt i32 %wave, 1
  %f2 = icmp ugt i32 %wave, 2
  %f3 = icmp ugt i32 %wave, 3
  %f4 = icmp ugt i32 %wave, 4
  %f5 = icmp ugt i32 %wave, 5
  %f6 = icmp ugt i32 %wave, 6
  %wo0 = select i1 %f0, i32 %c0, i32 0
  %wo1 = select i1 %f1, i32 %p1, i32 %wo0
  %wo2 = select i1 %f2, i32 %p2, i32 %wo1
  %wo3 = select i1 %f3, i32 %p3, i32 %wo2
  %wo4 = select i1 %f4, i32 %p4, i32 %wo3
  %wo5 = select i1 %f5, i32 %p5, i32 %wo4
  %wo6 = select i1 %f6, i32 %p6, i32 %wo5
  br i1 %hit, label %do_wr, label %enext
do_wr:
  %pos0 = add nuw i32 %seen, %wo6
  %pos  = add nuw i32 %pos0, %in_w
  %goff = lshr i32 %pos, %gshift
  %slot = and i32 %pos, %gmsk
  %g    = add nuw i32 %base_g, %goff
  %g64  = zext i32 %g to i64
  %sl64 = zext i32 %slot to i64
  %gsh  = shl nuw i64 %g64, %gs64
  %oidx = add nuw i64 %gsh, %sl64
  %tok  = lshr i32 %idx_i, 3
  %pt   = getelementptr inbounds i32, ptr addrspace(1) %grp_tok, i64 %oidx
  store i32 %tok, ptr addrspace(1) %pt, align 4
  %po   = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %oidx
  store i32 %idx_i, ptr addrspace(1) %po, align 4
  %is_f = icmp eq i32 %slot, 0
  br i1 %is_f, label %do_hdr, label %enext
do_hdr:
  %pge = getelementptr inbounds i32, ptr addrspace(1) %grp_exp, i64 %g64
  store i32 %e, ptr addrspace(1) %pge, align 4
  %rem = sub nuw i32 %cnt_e, %pos
  %gt  = icmp ugt i32 %rem, %gsz
  %gc  = select i1 %gt, i32 %gsz, i32 %rem
  %pgc = getelementptr inbounds i32, ptr addrspace(1) %grp_cnt, i64 %g64
  store i32 %gc, ptr addrspace(1) %pgc, align 4
  br label %enext
enext:
  call void @ink_wg_bar_lds()
  %seen_n = add nuw i32 %seen, %ctot
  %base_n = add nuw i32 %base_i, 256
  %more   = icmp ult i32 %base_n, %tot
  br i1 %more, label %eloop, label %done
done:
  ret void
}


; ============================================================================
; 19. ink_moe_nvfp4_grouped_w32: Grouped-4 NVFP4 x Q8_0 MoE GEMM (reads W ONCE for 1..4 tokens!)
;     Grid: max_G * ((N + 3) / 4) * 128 (#0 = 128T = 4 waves, 1 row/wave)
; ============================================================================
define amdgpu_kernel void @ink_moe_nvfp4_grouped_w32(
    ptr addrspace(1) noalias readonly %nibbles, ptr addrspace(1) noalias readonly %ue4m3, ptr addrspace(1) noalias readonly %exp_sc, ptr addrspace(1) noalias readonly %grp_exp, ptr addrspace(1) noalias readonly %grp_cnt, ptr addrspace(1) noalias readonly %grp_tok, ptr addrspace(1) noalias readonly %grp_out, ptr addrspace(1) noalias readonly %grp_total, ptr addrspace(1) noalias readonly %x_i8, ptr addrspace(1) noalias readonly %x_sc, ptr addrspace(1) noalias %out, i32 %N, i32 %K, i32 %x_is_per_exp) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %_t1  = add nuw i32 %N, 3
  %n_wg = lshr i32 %_t1, 2
  %g    = udiv i32 %wg, %n_wg
  %nw   = urem i32 %wg, %n_wg
  %_t2  = shl nuw i32 %nw, 2
  %row  = add nuw i32 %_t2, %wave
  %gtot = load i32, ptr addrspace(1) %grp_total, align 4
  %ok_g = icmp ult i32 %g, %gtot
  %ok_r = icmp ult i32 %row, %N
  %ok   = and i1 %ok_g, %ok_r
  br i1 %ok, label %work, label %done

work:
  %g64   = zext i32 %g to i64
  %row64 = zext i32 %row to i64
  %N64   = zext i32 %N to i64
  %K64   = zext i32 %K to i64
  %nblk64 = lshr i64 %K64, 5
  %_pe   = getelementptr inbounds i32, ptr addrspace(1) %grp_exp, i64 %g64
  %eid   = load i32, ptr addrspace(1) %_pe, align 4
  %eid64 = zext i32 %eid to i64
  %_pc   = getelementptr inbounds i32, ptr addrspace(1) %grp_cnt, i64 %g64
  %cnt   = load i32, ptr addrspace(1) %_pc, align 4
  %_ps   = getelementptr inbounds float, ptr addrspace(1) %exp_sc, i64 %eid64
  %esc   = load float, ptr addrspace(1) %_ps, align 4

  %per_e = icmp ne i32 %x_is_per_exp, 0
  %x_src = select i1 %per_e, ptr addrspace(1) %grp_out, ptr addrspace(1) %grp_tok
  %g4    = shl nuw i64 %g64, 2
  %_px0  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %g4
  %t0    = load i32, ptr addrspace(1) %_px0, align 4
  %c1    = icmp ugt i32 %cnt, 1
  %c2    = icmp ugt i32 %cnt, 2
  %c3    = icmp ugt i32 %cnt, 3
  %_g4_1 = add nuw i64 %g4, 1
  %_g4_2 = add nuw i64 %g4, 2
  %_g4_3 = add nuw i64 %g4, 3
  %_px1  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %_g4_1
  %_t1_l = load i32, ptr addrspace(1) %_px1, align 4
  %t1    = select i1 %c1, i32 %_t1_l, i32 %t0
  %_px2  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %_g4_2
  %_t2_l = load i32, ptr addrspace(1) %_px2, align 4
  %t2    = select i1 %c2, i32 %_t2_l, i32 %t0
  %_px3  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %_g4_3
  %_t3_l = load i32, ptr addrspace(1) %_px3, align 4
  %t3    = select i1 %c3, i32 %_t3_l, i32 %t0

  %t0_64 = zext i32 %t0 to i64
  %t1_64 = zext i32 %t1 to i64
  %t2_64 = zext i32 %t2 to i64
  %t3_64 = zext i32 %t3 to i64
  %K4    = lshr i64 %K64, 2
  %xi0   = mul nuw i64 %t0_64, %K4
  %xi1   = mul nuw i64 %t1_64, %K4
  %xi2   = mul nuw i64 %t2_64, %K4
  %xi3   = mul nuw i64 %t3_64, %K4
  %xs0   = mul nuw i64 %t0_64, %nblk64
  %xs1   = mul nuw i64 %t1_64, %nblk64
  %xs2   = mul nuw i64 %t2_64, %nblk64
  %xs3   = mul nuw i64 %t3_64, %nblk64

  %_gr0  = mul nuw i64 %eid64, %N64
  %g_row = add nuw i64 %_gr0, %row64
  %_kh   = lshr i64 %K64, 1
  %_no   = mul nuw i64 %g_row, %_kh
  %nib_r = getelementptr inbounds i8, ptr addrspace(1) %nibbles, i64 %_no
  %_kq   = lshr i64 %K64, 4
  %_uo   = mul nuw i64 %g_row, %_kq
  %ue_r  = getelementptr inbounds i8, ptr addrspace(1) %ue4m3, i64 %_uo
  %n_sub = lshr i32 %K, 4
  %is_cnt1 = icmp eq i32 %cnt, 1
  br i1 %is_cnt1, label %sloop1, label %chk_cnt2

chk_cnt2:
  %is_cnt2 = icmp eq i32 %cnt, 2
  br i1 %is_cnt2, label %sloop2, label %sloop

sloop1:
  %s1  = phi i32 [%lane, %work], [%s1n, %sloop1]
  %b0  = phi float [0.0, %work], [%b0n, %sloop1]
  %s164 = zext i32 %s1 to i64
  %_s12 = shl nuw i64 %s164, 1
  %np10 = getelementptr inbounds i32, ptr addrspace(1) %nib_r, i64 %_s12
  %nwv1 = load <2 x i32>, ptr addrspace(1) %np10, align 8
  %nw10 = extractelement <2 x i32> %nwv1, i32 0
  %nw11 = extractelement <2 x i32> %nwv1, i32 1
  %w10 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw10, i1 false)
  %w11 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw11, i1 false)
  %w12 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw10, i1 true)
  %w13 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw11, i1 true)
  %_pu1 = getelementptr inbounds i8, ptr addrspace(1) %ue_r, i64 %s164
  %ub1 = load i8, ptr addrspace(1) %_pu1, align 1
  %u321 = zext i8 %ub1 to i32
  %ds1 = call float @ink_ue4m3_to_f32(i32 %u321)
  %s14 = shl nuw i64 %s164, 2
  %s1h = lshr i64 %s164, 1
  %_o10 = add nuw i64 %xi0, %s14
  %_q10 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o10
  %yv0  = load <4 x i32>, ptr addrspace(1) %_q10, align 16
  %y00  = extractelement <4 x i32> %yv0, i32 0
  %y01  = extractelement <4 x i32> %yv0, i32 1
  %y02  = extractelement <4 x i32> %yv0, i32 2
  %y03  = extractelement <4 x i32> %yv0, i32 3
  %e00 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w10, i1 true, i32 %y00, i32 0, i1 false)
  %e01 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w11, i1 true, i32 %y01, i32 %e00, i1 false)
  %e02 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w12, i1 true, i32 %y02, i32 %e01, i1 false)
  %e03 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w13, i1 true, i32 %y03, i32 %e02, i1 false)
  %_sc10 = add nuw i64 %xs0, %s1h
  %_ps10 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc10
  %f10 = load float, ptr addrspace(1) %_ps10, align 4
  %m10 = fmul float %ds1, %f10
  %df10 = sitofp i32 %e03 to float
  %b0n = call float @llvm.fma.f32(float %df10, float %m10, float %b0)
  %s1n = add nuw i32 %s1, 32
  %cs1 = icmp ult i32 %s1n, %n_sub
  br i1 %cs1, label %sloop1, label %red1

red1:
  %r10 = call float @w32_sum(float %b0n)
  %l01 = icmp eq i32 %lane, 0
  br i1 %l01, label %st10, label %done

st10:
  %yy0 = fmul float %r10, %esc
  %_po10 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g4
  %os10 = load i32, ptr addrspace(1) %_po10, align 4
  %os1064 = zext i32 %os10 to i64
  %_wo10 = mul nuw i64 %os1064, %N64
  %_wi10 = add nuw i64 %_wo10, %row64
  %_wp10 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi10
  store float %yy0, ptr addrspace(1) %_wp10, align 4
  br label %done

sloop2:
  %s2  = phi i32 [%lane, %chk_cnt2], [%s2n, %sloop2]
  %p0  = phi float [0.0, %chk_cnt2], [%p0n, %sloop2]
  %p1  = phi float [0.0, %chk_cnt2], [%p1n, %sloop2]
  %s264 = zext i32 %s2 to i64
  %_s22 = shl nuw i64 %s264, 1
  %np20 = getelementptr inbounds i32, ptr addrspace(1) %nib_r, i64 %_s22
  %nwv2 = load <2 x i32>, ptr addrspace(1) %np20, align 8
  %nw20 = extractelement <2 x i32> %nwv2, i32 0
  %nw21 = extractelement <2 x i32> %nwv2, i32 1
  %w20 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw20, i1 false)
  %w21 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw21, i1 false)
  %w22 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw20, i1 true)
  %w23 = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw21, i1 true)
  %_pu2 = getelementptr inbounds i8, ptr addrspace(1) %ue_r, i64 %s264
  %ub2 = load i8, ptr addrspace(1) %_pu2, align 1
  %u322 = zext i8 %ub2 to i32
  %ds2 = call float @ink_ue4m3_to_f32(i32 %u322)
  %s24 = shl nuw i64 %s264, 2
  %s2h = lshr i64 %s264, 1
  %_o20 = add nuw i64 %xi0, %s24
  %_q20 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o20
  %zv0  = load <4 x i32>, ptr addrspace(1) %_q20, align 16
  %z00  = extractelement <4 x i32> %zv0, i32 0
  %z01  = extractelement <4 x i32> %zv0, i32 1
  %z02  = extractelement <4 x i32> %zv0, i32 2
  %z03  = extractelement <4 x i32> %zv0, i32 3
  %f00 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w20, i1 true, i32 %z00, i32 0, i1 false)
  %f01 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w21, i1 true, i32 %z01, i32 %f00, i1 false)
  %f02 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w22, i1 true, i32 %z02, i32 %f01, i1 false)
  %f03 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w23, i1 true, i32 %z03, i32 %f02, i1 false)
  %_sc20 = add nuw i64 %xs0, %s2h
  %_ps20 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc20
  %g20 = load float, ptr addrspace(1) %_ps20, align 4
  %m20 = fmul float %ds2, %g20
  %df20 = sitofp i32 %f03 to float
  %p0n = call float @llvm.fma.f32(float %df20, float %m20, float %p0)
  %_o21 = add nuw i64 %xi1, %s24
  %_q21 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o21
  %zv1  = load <4 x i32>, ptr addrspace(1) %_q21, align 16
  %z10  = extractelement <4 x i32> %zv1, i32 0
  %z11  = extractelement <4 x i32> %zv1, i32 1
  %z12  = extractelement <4 x i32> %zv1, i32 2
  %z13  = extractelement <4 x i32> %zv1, i32 3
  %f10_2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w20, i1 true, i32 %z10, i32 0, i1 false)
  %f11_2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w21, i1 true, i32 %z11, i32 %f10_2, i1 false)
  %f12_2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w22, i1 true, i32 %z12, i32 %f11_2, i1 false)
  %f13_2 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w23, i1 true, i32 %z13, i32 %f12_2, i1 false)
  %_sc21 = add nuw i64 %xs1, %s2h
  %_ps21 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc21
  %g21 = load float, ptr addrspace(1) %_ps21, align 4
  %m21 = fmul float %ds2, %g21
  %df21 = sitofp i32 %f13_2 to float
  %p1n = call float @llvm.fma.f32(float %df21, float %m21, float %p1)
  %s2n = add nuw i32 %s2, 32
  %cs2 = icmp ult i32 %s2n, %n_sub
  br i1 %cs2, label %sloop2, label %red2

red2:
  %r20 = call float @w32_sum(float %p0n)
  %r21 = call float @w32_sum(float %p1n)
  %l02 = icmp eq i32 %lane, 0
  br i1 %l02, label %st20, label %done

st20:
  %yy20 = fmul float %r20, %esc
  %_po20 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g4
  %os20 = load i32, ptr addrspace(1) %_po20, align 4
  %os2064 = zext i32 %os20 to i64
  %_wo20 = mul nuw i64 %os2064, %N64
  %_wi20 = add nuw i64 %_wo20, %row64
  %_wp20 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi20
  store float %yy20, ptr addrspace(1) %_wp20, align 4
  %yy21 = fmul float %r21, %esc
  %_po21 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_1
  %os21 = load i32, ptr addrspace(1) %_po21, align 4
  %os2164 = zext i32 %os21 to i64
  %_wo21 = mul nuw i64 %os2164, %N64
  %_wi21 = add nuw i64 %_wo21, %row64
  %_wp21 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi21
  store float %yy21, ptr addrspace(1) %_wp21, align 4
  br label %done

sloop:
  %s   = phi i32 [%lane, %chk_cnt2], [%sn, %sloop]
  %a0  = phi float [0.0, %chk_cnt2], [%a0n, %sloop]
  %a1  = phi float [0.0, %chk_cnt2], [%a1n, %sloop]
  %a2  = phi float [0.0, %chk_cnt2], [%a2n, %sloop]
  %a3  = phi float [0.0, %chk_cnt2], [%a3n, %sloop]
  %s64 = zext i32 %s to i64
  %_s2 = shl nuw i64 %s64, 1
  %np0 = getelementptr inbounds i32, ptr addrspace(1) %nib_r, i64 %_s2
  %nwv = load <2 x i32>, ptr addrspace(1) %np0, align 8
  %nw0 = extractelement <2 x i32> %nwv, i32 0
  %nw1 = extractelement <2 x i32> %nwv, i32 1
  %v0  = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw0, i1 false)
  %v1  = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw1, i1 false)
  %v2  = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw0, i1 true)
  %v3  = call i32 @ink_nvfp4_word_to_i8x4(i32 %nw1, i1 true)
  %_pu = getelementptr inbounds i8, ptr addrspace(1) %ue_r, i64 %s64
  %ub  = load i8, ptr addrspace(1) %_pu, align 1
  %u32 = zext i8 %ub to i32
  %ds  = call float @ink_ue4m3_to_f32(i32 %u32)
  %s4  = shl nuw i64 %s64, 2
  %sh  = lshr i64 %s64, 1

  ; Slot 0 (128-bit coalesced load!)
  %_o0 = add nuw i64 %xi0, %s4
  %_q0 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o0
  %xv0 = load <4 x i32>, ptr addrspace(1) %_q0, align 16
  %x00 = extractelement <4 x i32> %xv0, i32 0
  %x01 = extractelement <4 x i32> %xv0, i32 1
  %x02 = extractelement <4 x i32> %xv0, i32 2
  %x03 = extractelement <4 x i32> %xv0, i32 3
  %d00 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v0, i1 true, i32 %x00, i32 0, i1 false)
  %d01 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v1, i1 true, i32 %x01, i32 %d00, i1 false)
  %d02 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v2, i1 true, i32 %x02, i32 %d01, i1 false)
  %d03 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v3, i1 true, i32 %x03, i32 %d02, i1 false)
  %_sc0 = add nuw i64 %xs0, %sh
  %_ps0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc0
  %f0  = load float, ptr addrspace(1) %_ps0, align 4
  %m0  = fmul float %ds, %f0
  %df0 = sitofp i32 %d03 to float
  %a0n = call float @llvm.fma.f32(float %df0, float %m0, float %a0)

  ; Slot 1
  %_o1 = add nuw i64 %xi1, %s4
  %_q1 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o1
  %xv1 = load <4 x i32>, ptr addrspace(1) %_q1, align 16
  %x10 = extractelement <4 x i32> %xv1, i32 0
  %x11 = extractelement <4 x i32> %xv1, i32 1
  %x12 = extractelement <4 x i32> %xv1, i32 2
  %x13 = extractelement <4 x i32> %xv1, i32 3
  %d10 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v0, i1 true, i32 %x10, i32 0, i1 false)
  %d11 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v1, i1 true, i32 %x11, i32 %d10, i1 false)
  %d12 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v2, i1 true, i32 %x12, i32 %d11, i1 false)
  %d13 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v3, i1 true, i32 %x13, i32 %d12, i1 false)
  %_sc1 = add nuw i64 %xs1, %sh
  %_ps1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc1
  %f1  = load float, ptr addrspace(1) %_ps1, align 4
  %m1  = fmul float %ds, %f1
  %df1 = sitofp i32 %d13 to float
  %a1n = call float @llvm.fma.f32(float %df1, float %m1, float %a1)

  ; Slot 2
  %_o2 = add nuw i64 %xi2, %s4
  %_q2 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o2
  %xv2 = load <4 x i32>, ptr addrspace(1) %_q2, align 16
  %x20 = extractelement <4 x i32> %xv2, i32 0
  %x21 = extractelement <4 x i32> %xv2, i32 1
  %x22 = extractelement <4 x i32> %xv2, i32 2
  %x23 = extractelement <4 x i32> %xv2, i32 3
  %d20 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v0, i1 true, i32 %x20, i32 0, i1 false)
  %d21 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v1, i1 true, i32 %x21, i32 %d20, i1 false)
  %d22 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v2, i1 true, i32 %x22, i32 %d21, i1 false)
  %d23 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v3, i1 true, i32 %x23, i32 %d22, i1 false)
  %_sc2 = add nuw i64 %xs2, %sh
  %_ps2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc2
  %f2  = load float, ptr addrspace(1) %_ps2, align 4
  %m2  = fmul float %ds, %f2
  %df2 = sitofp i32 %d23 to float
  %a2n = call float @llvm.fma.f32(float %df2, float %m2, float %a2)

  ; Slot 3
  %_o3 = add nuw i64 %xi3, %s4
  %_q3 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o3
  %xv3 = load <4 x i32>, ptr addrspace(1) %_q3, align 16
  %x30 = extractelement <4 x i32> %xv3, i32 0
  %x31 = extractelement <4 x i32> %xv3, i32 1
  %x32 = extractelement <4 x i32> %xv3, i32 2
  %x33 = extractelement <4 x i32> %xv3, i32 3
  %d30 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v0, i1 true, i32 %x30, i32 0, i1 false)
  %d31 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v1, i1 true, i32 %x31, i32 %d30, i1 false)
  %d32 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v2, i1 true, i32 %x32, i32 %d31, i1 false)
  %d33 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %v3, i1 true, i32 %x33, i32 %d32, i1 false)
  %_sc3 = add nuw i64 %xs3, %sh
  %_ps3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc3
  %f3  = load float, ptr addrspace(1) %_ps3, align 4
  %m3  = fmul float %ds, %f3
  %df3 = sitofp i32 %d33 to float
  %a3n = call float @llvm.fma.f32(float %df3, float %m3, float %a3)

  %sn  = add nuw i32 %s, 32
  %cs  = icmp ult i32 %sn, %n_sub
  br i1 %cs, label %sloop, label %red

red:
  %r0 = call float @w32_sum(float %a0n)
  %r1 = call float @w32_sum(float %a1n)
  %r2 = call float @w32_sum(float %a2n)
  %r3 = call float @w32_sum(float %a3n)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %st0, label %done

st0:
  %y0 = fmul float %r0, %esc
  %_po0 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g4
  %os0  = load i32, ptr addrspace(1) %_po0, align 4
  %os064 = zext i32 %os0 to i64
  %_wo0 = mul nuw i64 %os064, %N64
  %_wi0 = add nuw i64 %_wo0, %row64
  %_wp0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi0
  store float %y0, ptr addrspace(1) %_wp0, align 4
  br i1 %c1, label %st1, label %done

st1:
  %y1 = fmul float %r1, %esc
  %_po1 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_1
  %os1  = load i32, ptr addrspace(1) %_po1, align 4
  %os164 = zext i32 %os1 to i64
  %_wo1 = mul nuw i64 %os164, %N64
  %_wi1 = add nuw i64 %_wo1, %row64
  %_wp1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi1
  store float %y1, ptr addrspace(1) %_wp1, align 4
  br i1 %c2, label %st2, label %done

st2:
  %y2 = fmul float %r2, %esc
  %_po2 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_2
  %os2  = load i32, ptr addrspace(1) %_po2, align 4
  %os264 = zext i32 %os2 to i64
  %_wo2 = mul nuw i64 %os264, %N64
  %_wi2 = add nuw i64 %_wo2, %row64
  %_wp2 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi2
  store float %y2, ptr addrspace(1) %_wp2, align 4
  br i1 %c3, label %st3, label %done

st3:
  %y3 = fmul float %r3, %esc
  %_po3 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_3
  %os3  = load i32, ptr addrspace(1) %_po3, align 4
  %os364 = zext i32 %os3 to i64
  %_wo3 = mul nuw i64 %os364, %N64
  %_wi3 = add nuw i64 %_wo3, %row64
  %_wp3 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi3
  store float %y3, ptr addrspace(1) %_wp3, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 20. ink_moe_q8_grouped_w32: Grouped-4 Q8_0 x Q8_0 MoE GEMM for blk.20..23
; ============================================================================
define amdgpu_kernel void @ink_moe_q8_grouped_w32(
    ptr addrspace(1) noalias readonly %W_q8, ptr addrspace(1) noalias readonly %grp_exp, ptr addrspace(1) noalias readonly %grp_cnt, ptr addrspace(1) noalias readonly %grp_tok, ptr addrspace(1) noalias readonly %grp_out, ptr addrspace(1) noalias readonly %grp_total, ptr addrspace(1) noalias readonly %x_i8, ptr addrspace(1) noalias readonly %x_sc, ptr addrspace(1) noalias %out, i32 %N, i32 %K, i32 %x_is_per_exp) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %_t1  = add nuw i32 %N, 3
  %n_wg = lshr i32 %_t1, 2
  %g    = udiv i32 %wg, %n_wg
  %nw   = urem i32 %wg, %n_wg
  %_t2  = shl nuw i32 %nw, 2
  %row  = add nuw i32 %_t2, %wave
  %gtot = load i32, ptr addrspace(1) %grp_total, align 4
  %ok_g = icmp ult i32 %g, %gtot
  %ok_r = icmp ult i32 %row, %N
  %ok   = and i1 %ok_g, %ok_r
  br i1 %ok, label %work, label %done

work:
  %g64   = zext i32 %g to i64
  %row64 = zext i32 %row to i64
  %N64   = zext i32 %N to i64
  %K64   = zext i32 %K to i64
  %nblk  = lshr i32 %K, 5
  %nblk64 = zext i32 %nblk to i64
  %_pe   = getelementptr inbounds i32, ptr addrspace(1) %grp_exp, i64 %g64
  %eid   = load i32, ptr addrspace(1) %_pe, align 4
  %eid64 = zext i32 %eid to i64
  %_pc   = getelementptr inbounds i32, ptr addrspace(1) %grp_cnt, i64 %g64
  %cnt   = load i32, ptr addrspace(1) %_pc, align 4
  %per_e = icmp ne i32 %x_is_per_exp, 0
  %x_src = select i1 %per_e, ptr addrspace(1) %grp_out, ptr addrspace(1) %grp_tok
  %g4    = shl nuw i64 %g64, 2
  %_px0  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %g4
  %t0    = load i32, ptr addrspace(1) %_px0, align 4
  %c1    = icmp ugt i32 %cnt, 1
  %c2    = icmp ugt i32 %cnt, 2
  %c3    = icmp ugt i32 %cnt, 3
  %_g4_1 = add nuw i64 %g4, 1
  %_g4_2 = add nuw i64 %g4, 2
  %_g4_3 = add nuw i64 %g4, 3
  %_px1  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %_g4_1
  %_t1_l = load i32, ptr addrspace(1) %_px1, align 4
  %t1    = select i1 %c1, i32 %_t1_l, i32 %t0
  %_px2  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %_g4_2
  %_t2_l = load i32, ptr addrspace(1) %_px2, align 4
  %t2    = select i1 %c2, i32 %_t2_l, i32 %t0
  %_px3  = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %_g4_3
  %_t3_l = load i32, ptr addrspace(1) %_px3, align 4
  %t3    = select i1 %c3, i32 %_t3_l, i32 %t0

  %t0_64 = zext i32 %t0 to i64
  %t1_64 = zext i32 %t1 to i64
  %t2_64 = zext i32 %t2 to i64
  %t3_64 = zext i32 %t3 to i64
  %K4    = lshr i64 %K64, 2
  %xi0   = mul nuw i64 %t0_64, %K4
  %xi1   = mul nuw i64 %t1_64, %K4
  %xi2   = mul nuw i64 %t2_64, %K4
  %xi3   = mul nuw i64 %t3_64, %K4
  %xs0   = mul nuw i64 %t0_64, %nblk64
  %xs1   = mul nuw i64 %t1_64, %nblk64
  %xs2   = mul nuw i64 %t2_64, %nblk64
  %xs3   = mul nuw i64 %t3_64, %nblk64

  %_gr0  = mul nuw i64 %eid64, %N64
  %g_row = add nuw i64 %_gr0, %row64
  %_rb   = mul nuw i64 %nblk64, 34
  %_ro   = mul nuw i64 %g_row, %_rb
  %wrow  = getelementptr inbounds i8, ptr addrspace(1) %W_q8, i64 %_ro
  %is1   = icmp eq i32 %cnt, 1
  br i1 %is1, label %bloop1, label %bloop

bloop1:
  %blk1 = phi i32 [%lane, %work], [%blk1n, %bloop1]
  %b0   = phi float [0.0, %work], [%b0n, %bloop1]
  %b164 = zext i32 %blk1 to i64
  %_bo1 = mul nuw i64 %b164, 34
  %bp1  = getelementptr inbounds i8, ptr addrspace(1) %wrow, i64 %_bo1
  %_dh1 = load half, ptr addrspace(1) %bp1, align 2
  %wd1  = fpext half %_dh1 to float
  %wp1  = getelementptr inbounds i8, ptr addrspace(1) %bp1, i64 2
  %w10  = load i32, ptr addrspace(1) %wp1, align 2
  %_w11 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 4
  %w11  = load i32, ptr addrspace(1) %_w11, align 2
  %_w12 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 8
  %w12  = load i32, ptr addrspace(1) %_w12, align 2
  %_w13 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 12
  %w13  = load i32, ptr addrspace(1) %_w13, align 2
  %_w14 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 16
  %w14  = load i32, ptr addrspace(1) %_w14, align 2
  %_w15 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 20
  %w15  = load i32, ptr addrspace(1) %_w15, align 2
  %_w16 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 24
  %w16  = load i32, ptr addrspace(1) %_w16, align 2
  %_w17 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 28
  %w17  = load i32, ptr addrspace(1) %_w17, align 2
  %b18  = shl nuw i64 %b164, 3
  %_o10 = add nuw i64 %xi0, %b18
  %_q10 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o10
  %y00  = load i32, ptr addrspace(1) %_q10, align 4
  %_q101 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 1
  %y01  = load i32, ptr addrspace(1) %_q101, align 4
  %_q102 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 2
  %y02  = load i32, ptr addrspace(1) %_q102, align 4
  %_q103 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 3
  %y03  = load i32, ptr addrspace(1) %_q103, align 4
  %_q104 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 4
  %y04  = load i32, ptr addrspace(1) %_q104, align 4
  %_q105 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 5
  %y05  = load i32, ptr addrspace(1) %_q105, align 4
  %_q106 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 6
  %y06  = load i32, ptr addrspace(1) %_q106, align 4
  %_q107 = getelementptr inbounds i32, ptr addrspace(1) %_q10, i64 7
  %y07  = load i32, ptr addrspace(1) %_q107, align 4
  %e00  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w10, i1 true, i32 %y00, i32 0, i1 false)
  %e01  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w11, i1 true, i32 %y01, i32 %e00, i1 false)
  %e02  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w12, i1 true, i32 %y02, i32 %e01, i1 false)
  %e03  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w13, i1 true, i32 %y03, i32 %e02, i1 false)
  %e04  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w14, i1 true, i32 %y04, i32 %e03, i1 false)
  %e05  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w15, i1 true, i32 %y05, i32 %e04, i1 false)
  %e06  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w16, i1 true, i32 %y06, i32 %e05, i1 false)
  %e07  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w17, i1 true, i32 %y07, i32 %e06, i1 false)
  %_sc10 = add nuw i64 %xs0, %b164
  %_ps10 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc10
  %f10   = load float, ptr addrspace(1) %_ps10, align 4
  %m10   = fmul float %wd1, %f10
  %df10  = sitofp i32 %e07 to float
  %b0n   = call float @llvm.fma.f32(float %df10, float %m10, float %b0)
  %blk1n = add nuw i32 %blk1, 32
  %cb1   = icmp ult i32 %blk1n, %nblk
  br i1 %cb1, label %bloop1, label %red1

red1:
  %r10 = call float @w32_sum(float %b0n)
  %l01 = icmp eq i32 %lane, 0
  br i1 %l01, label %st10, label %done

st10:
  %_po10 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g4
  %os10  = load i32, ptr addrspace(1) %_po10, align 4
  %os1064 = zext i32 %os10 to i64
  %_wo10 = mul nuw i64 %os1064, %N64
  %_wi10 = add nuw i64 %_wo10, %row64
  %_wp10 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi10
  store float %r10, ptr addrspace(1) %_wp10, align 4
  br label %done

bloop:
  %blk = phi i32 [%lane, %work], [%blkn, %bloop]
  %a0  = phi float [0.0, %work], [%a0n, %bloop]
  %a1  = phi float [0.0, %work], [%a1n, %bloop]
  %a2  = phi float [0.0, %work], [%a2n, %bloop]
  %a3  = phi float [0.0, %work], [%a3n, %bloop]
  %b64 = zext i32 %blk to i64
  %_bo = mul nuw i64 %b64, 34
  %bp  = getelementptr inbounds i8, ptr addrspace(1) %wrow, i64 %_bo
  %_dh = load half, ptr addrspace(1) %bp, align 2
  %wd  = fpext half %_dh to float
  %wp  = getelementptr inbounds i8, ptr addrspace(1) %bp, i64 2
  %w0  = load i32, ptr addrspace(1) %wp, align 2
  %_w1 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 4
  %w1  = load i32, ptr addrspace(1) %_w1, align 2
  %_w2 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 8
  %w2  = load i32, ptr addrspace(1) %_w2, align 2
  %_w3 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 12
  %w3  = load i32, ptr addrspace(1) %_w3, align 2
  %_w4 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 16
  %w4  = load i32, ptr addrspace(1) %_w4, align 2
  %_w5 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 20
  %w5  = load i32, ptr addrspace(1) %_w5, align 2
  %_w6 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 24
  %w6  = load i32, ptr addrspace(1) %_w6, align 2
  %_w7 = getelementptr inbounds i8, ptr addrspace(1) %wp, i64 28
  %w7  = load i32, ptr addrspace(1) %_w7, align 2
  %b8  = shl nuw i64 %b64, 3

  ; Slot 0
  %_o0 = add nuw i64 %xi0, %b8
  %_q0 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o0
  %x00 = load i32, ptr addrspace(1) %_q0, align 4
  %_q01 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 1
  %x01 = load i32, ptr addrspace(1) %_q01, align 4
  %_q02 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 2
  %x02 = load i32, ptr addrspace(1) %_q02, align 4
  %_q03 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 3
  %x03 = load i32, ptr addrspace(1) %_q03, align 4
  %_q04 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 4
  %x04 = load i32, ptr addrspace(1) %_q04, align 4
  %_q05 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 5
  %x05 = load i32, ptr addrspace(1) %_q05, align 4
  %_q06 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 6
  %x06 = load i32, ptr addrspace(1) %_q06, align 4
  %_q07 = getelementptr inbounds i32, ptr addrspace(1) %_q0, i64 7
  %x07 = load i32, ptr addrspace(1) %_q07, align 4
  %d00 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x00, i32 0, i1 false)
  %d01 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x01, i32 %d00, i1 false)
  %d02 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x02, i32 %d01, i1 false)
  %d03 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x03, i32 %d02, i1 false)
  %d04 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w4, i1 true, i32 %x04, i32 %d03, i1 false)
  %d05 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w5, i1 true, i32 %x05, i32 %d04, i1 false)
  %d06 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w6, i1 true, i32 %x06, i32 %d05, i1 false)
  %d07 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w7, i1 true, i32 %x07, i32 %d06, i1 false)
  %_sc0 = add nuw i64 %xs0, %b64
  %_ps0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc0
  %f0  = load float, ptr addrspace(1) %_ps0, align 4
  %m0  = fmul float %wd, %f0
  %df0 = sitofp i32 %d07 to float
  %a0n = call float @llvm.fma.f32(float %df0, float %m0, float %a0)

  ; Slot 1
  %_o1 = add nuw i64 %xi1, %b8
  %_q1 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o1
  %x10 = load i32, ptr addrspace(1) %_q1, align 4
  %_q11 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 1
  %x11 = load i32, ptr addrspace(1) %_q11, align 4
  %_q12 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 2
  %x12 = load i32, ptr addrspace(1) %_q12, align 4
  %_q13 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 3
  %x13 = load i32, ptr addrspace(1) %_q13, align 4
  %_q14 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 4
  %x14 = load i32, ptr addrspace(1) %_q14, align 4
  %_q15 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 5
  %x15 = load i32, ptr addrspace(1) %_q15, align 4
  %_q16 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 6
  %x16 = load i32, ptr addrspace(1) %_q16, align 4
  %_q17 = getelementptr inbounds i32, ptr addrspace(1) %_q1, i64 7
  %x17 = load i32, ptr addrspace(1) %_q17, align 4
  %d10 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x10, i32 0, i1 false)
  %d11 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x11, i32 %d10, i1 false)
  %d12 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x12, i32 %d11, i1 false)
  %d13 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x13, i32 %d12, i1 false)
  %d14 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w4, i1 true, i32 %x14, i32 %d13, i1 false)
  %d15 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w5, i1 true, i32 %x15, i32 %d14, i1 false)
  %d16 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w6, i1 true, i32 %x16, i32 %d15, i1 false)
  %d17 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w7, i1 true, i32 %x17, i32 %d16, i1 false)
  %_sc1 = add nuw i64 %xs1, %b64
  %_ps1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc1
  %f1  = load float, ptr addrspace(1) %_ps1, align 4
  %m1  = fmul float %wd, %f1
  %df1 = sitofp i32 %d17 to float
  %a1n = call float @llvm.fma.f32(float %df1, float %m1, float %a1)

  ; Slot 2
  %_o2 = add nuw i64 %xi2, %b8
  %_q2 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o2
  %x20 = load i32, ptr addrspace(1) %_q2, align 4
  %_q21 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 1
  %x21 = load i32, ptr addrspace(1) %_q21, align 4
  %_q22 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 2
  %x22 = load i32, ptr addrspace(1) %_q22, align 4
  %_q23 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 3
  %x23 = load i32, ptr addrspace(1) %_q23, align 4
  %_q24 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 4
  %x24 = load i32, ptr addrspace(1) %_q24, align 4
  %_q25 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 5
  %x25 = load i32, ptr addrspace(1) %_q25, align 4
  %_q26 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 6
  %x26 = load i32, ptr addrspace(1) %_q26, align 4
  %_q27 = getelementptr inbounds i32, ptr addrspace(1) %_q2, i64 7
  %x27 = load i32, ptr addrspace(1) %_q27, align 4
  %d20 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x20, i32 0, i1 false)
  %d21 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x21, i32 %d20, i1 false)
  %d22 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x22, i32 %d21, i1 false)
  %d23 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x23, i32 %d22, i1 false)
  %d24 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w4, i1 true, i32 %x24, i32 %d23, i1 false)
  %d25 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w5, i1 true, i32 %x25, i32 %d24, i1 false)
  %d26 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w6, i1 true, i32 %x26, i32 %d25, i1 false)
  %d27 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w7, i1 true, i32 %x27, i32 %d26, i1 false)
  %_sc2 = add nuw i64 %xs2, %b64
  %_ps2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc2
  %f2  = load float, ptr addrspace(1) %_ps2, align 4
  %m2  = fmul float %wd, %f2
  %df2 = sitofp i32 %d27 to float
  %a2n = call float @llvm.fma.f32(float %df2, float %m2, float %a2)

  ; Slot 3
  %_o3 = add nuw i64 %xi3, %b8
  %_q3 = getelementptr inbounds i32, ptr addrspace(1) %x_i8, i64 %_o3
  %x30 = load i32, ptr addrspace(1) %_q3, align 4
  %_q31 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 1
  %x31 = load i32, ptr addrspace(1) %_q31, align 4
  %_q32 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 2
  %x32 = load i32, ptr addrspace(1) %_q32, align 4
  %_q33 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 3
  %x33 = load i32, ptr addrspace(1) %_q33, align 4
  %_q34 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 4
  %x34 = load i32, ptr addrspace(1) %_q34, align 4
  %_q35 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 5
  %x35 = load i32, ptr addrspace(1) %_q35, align 4
  %_q36 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 6
  %x36 = load i32, ptr addrspace(1) %_q36, align 4
  %_q37 = getelementptr inbounds i32, ptr addrspace(1) %_q3, i64 7
  %x37 = load i32, ptr addrspace(1) %_q37, align 4
  %d30 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w0, i1 true, i32 %x30, i32 0, i1 false)
  %d31 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w1, i1 true, i32 %x31, i32 %d30, i1 false)
  %d32 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w2, i1 true, i32 %x32, i32 %d31, i1 false)
  %d33 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w3, i1 true, i32 %x33, i32 %d32, i1 false)
  %d34 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w4, i1 true, i32 %x34, i32 %d33, i1 false)
  %d35 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w5, i1 true, i32 %x35, i32 %d34, i1 false)
  %d36 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w6, i1 true, i32 %x36, i32 %d35, i1 false)
  %d37 = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %w7, i1 true, i32 %x37, i32 %d36, i1 false)
  %_sc3 = add nuw i64 %xs3, %b64
  %_ps3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %_sc3
  %f3  = load float, ptr addrspace(1) %_ps3, align 4
  %m3  = fmul float %wd, %f3
  %df3 = sitofp i32 %d37 to float
  %a3n = call float @llvm.fma.f32(float %df3, float %m3, float %a3)

  %blkn = add nuw i32 %blk, 32
  %cb   = icmp ult i32 %blkn, %nblk
  br i1 %cb, label %bloop, label %red

red:
  %r0 = call float @w32_sum(float %a0n)
  %r1 = call float @w32_sum(float %a1n)
  %r2 = call float @w32_sum(float %a2n)
  %r3 = call float @w32_sum(float %a3n)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %st0, label %done

st0:
  %_po0 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g4
  %os0  = load i32, ptr addrspace(1) %_po0, align 4
  %os064 = zext i32 %os0 to i64
  %_wo0 = mul nuw i64 %os064, %N64
  %_wi0 = add nuw i64 %_wo0, %row64
  %_wp0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi0
  store float %r0, ptr addrspace(1) %_wp0, align 4
  br i1 %c1, label %st1, label %done

st1:
  %_po1 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_1
  %os1  = load i32, ptr addrspace(1) %_po1, align 4
  %os164 = zext i32 %os1 to i64
  %_wo1 = mul nuw i64 %os164, %N64
  %_wi1 = add nuw i64 %_wo1, %row64
  %_wp1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi1
  store float %r1, ptr addrspace(1) %_wp1, align 4
  br i1 %c2, label %st2, label %done

st2:
  %_po2 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_2
  %os2  = load i32, ptr addrspace(1) %_po2, align 4
  %os264 = zext i32 %os2 to i64
  %_wo2 = mul nuw i64 %os264, %N64
  %_wi2 = add nuw i64 %_wo2, %row64
  %_wp2 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi2
  store float %r2, ptr addrspace(1) %_wp2, align 4
  br i1 %c3, label %st3, label %done

st3:
  %_po3 = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %_g4_3
  %os3  = load i32, ptr addrspace(1) %_po3, align 4
  %os364 = zext i32 %os3 to i64
  %_wo3 = mul nuw i64 %os364, %N64
  %_wi3 = add nuw i64 %_wo3, %row64
  %_wp3 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_wi3
  store float %r3, ptr addrspace(1) %_wp3, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; 21. DSpark 3-Layer Speculative Drafter Kernels (Inkling 2 Mini, block_size=8)
; ============================================================================

; 21a. ink_dspark_ctx_mix_norm_w32: RMSNorm(sum_k mix_w[k] * tap_k) * norm_w -> F32 + Q8_0
;      Grid: B * 256 (#2 = 256T, D = 2304 = 9 * 256)
define amdgpu_kernel void @ink_dspark_ctx_mix_norm_w32(
    ptr addrspace(1) noalias readonly %t0, ptr addrspace(1) noalias readonly %t1, ptr addrspace(1) noalias readonly %t2, ptr addrspace(1) noalias readonly %t3, ptr addrspace(1) noalias readonly %mix_w, ptr addrspace(1) noalias readonly %norm_w, ptr addrspace(1) noalias %out_f32, ptr addrspace(1) noalias %out_i8, ptr addrspace(1) noalias %out_sc, i32 %B) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done

work:
  %wg64  = zext i32 %wg to i64
  %base  = mul nuw i64 %wg64, 2304
  %m0    = load float, ptr addrspace(1) %mix_w, align 4
  %_mp1  = getelementptr inbounds float, ptr addrspace(1) %mix_w, i64 1
  %m1    = load float, ptr addrspace(1) %_mp1, align 4
  %_mp2  = getelementptr inbounds float, ptr addrspace(1) %mix_w, i64 2
  %m2    = load float, ptr addrspace(1) %_mp2, align 4
  %_mp3  = getelementptr inbounds float, ptr addrspace(1) %mix_w, i64 3
  %m3    = load float, ptr addrspace(1) %_mp3, align 4
  br label %p1

p1:
  %i   = phi i32 [0, %work], [%in, %p1]
  %ssq = phi float [0.0, %work], [%ssqn, %p1]
  %_i1 = mul nuw i32 %i, 256
  %_d0 = add nuw i32 %tid, %_i1
  %d64 = zext i32 %_d0 to i64
  %idx = add nuw i64 %base, %d64
  %_p0 = getelementptr inbounds float, ptr addrspace(1) %t0, i64 %idx
  %v0  = load float, ptr addrspace(1) %_p0, align 4
  %_p1 = getelementptr inbounds float, ptr addrspace(1) %t1, i64 %idx
  %v1  = load float, ptr addrspace(1) %_p1, align 4
  %_p2 = getelementptr inbounds float, ptr addrspace(1) %t2, i64 %idx
  %v2  = load float, ptr addrspace(1) %_p2, align 4
  %_p3 = getelementptr inbounds float, ptr addrspace(1) %t3, i64 %idx
  %v3  = load float, ptr addrspace(1) %_p3, align 4
  %s0  = fmul float %v0, %m0
  %s1  = call float @llvm.fma.f32(float %v1, float %m1, float %s0)
  %s2  = call float @llvm.fma.f32(float %v2, float %m2, float %s1)
  %s3  = call float @llvm.fma.f32(float %v3, float %m3, float %s2)
  %ssqn = call float @llvm.fma.f32(float %s3, float %s3, float %ssq)
  %in  = add nuw i32 %i, 1
  %ci  = icmp ult i32 %in, 9
  br i1 %ci, label %p1, label %red

red:
  %ws = call float @w32_sum(float %ssqn)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %st, label %bar

st:
  %w64 = zext i32 %wave to i64
  %_lp = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %_lp, align 4
  br label %bar

bar:
  call void @wg_barrier()
  %r0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 0), align 4
  %r1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 1), align 4
  %r2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 2), align 4
  %r3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 3), align 4
  %r4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 4), align 4
  %r5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 5), align 4
  %r6 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 6), align 4
  %r7 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 7), align 4
  %_a0 = fadd float %r0, %r1
  %_a1 = fadd float %r2, %r3
  %_a2 = fadd float %_a0, %_a1
  %_a3 = fadd float %r4, %r5
  %_a4 = fadd float %r6, %r7
  %_a5 = fadd float %_a3, %_a4
  %tot = fadd float %_a2, %_a5
  %_mn = fmul float %tot, 0x3F3C71C720000000
  %_me = fadd float %_mn, 0x3EB0C6F7A0000000
  %_sq = call float @llvm.sqrt.f32(float %_me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %_sq)
  %sc_b = mul nuw i64 %wg64, 72
  %l64  = zext i32 %lane to i64
  br label %qloop

qloop:
  %blk = phi i32 [%wave, %bar], [%blkn, %qnext]
  %bok = icmp ult i32 %blk, 72
  br i1 %bok, label %qbody, label %done

qbody:
  %b64 = zext i32 %blk to i64
  %_sh = shl nuw i64 %b64, 5
  %d2  = add nuw i64 %_sh, %l64
  %idx2 = add nuw i64 %base, %d2
  %_q0 = getelementptr inbounds float, ptr addrspace(1) %t0, i64 %idx2
  %u0  = load float, ptr addrspace(1) %_q0, align 4
  %_q1 = getelementptr inbounds float, ptr addrspace(1) %t1, i64 %idx2
  %u1  = load float, ptr addrspace(1) %_q1, align 4
  %_q2 = getelementptr inbounds float, ptr addrspace(1) %t2, i64 %idx2
  %u2  = load float, ptr addrspace(1) %_q2, align 4
  %_q3 = getelementptr inbounds float, ptr addrspace(1) %t3, i64 %idx2
  %u3  = load float, ptr addrspace(1) %_q3, align 4
  %c0  = fmul float %u0, %m0
  %c1  = call float @llvm.fma.f32(float %u1, float %m1, float %c0)
  %c2  = call float @llvm.fma.f32(float %u2, float %m2, float %c1)
  %c3  = call float @llvm.fma.f32(float %u3, float %m3, float %c2)
  %_nw = getelementptr inbounds float, ptr addrspace(1) %norm_w, i64 %d2
  %nw  = load float, ptr addrspace(1) %_nw, align 4
  %_n0 = fmul float %c3, %inv
  %nv  = fmul float %_n0, %nw
  %_of = getelementptr inbounds float, ptr addrspace(1) %out_f32, i64 %idx2
  store float %nv, ptr addrspace(1) %_of, align 4
  %av  = call float @llvm.fabs.f32(float %nv)
  %amx = call float @w32_max(float %av)
  %sc  = fdiv float %amx, 127.0
  %nz  = fcmp ogt float %amx, 0.0
  %_is = fdiv float 127.0, %amx
  %isc = select i1 %nz, float %_is, float 0.0
  %q8  = call i8 @f32_to_q8_elem(float %nv, float %isc)
  %_oi = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %idx2
  store i8 %q8, ptr addrspace(1) %_oi, align 1
  br i1 %l0, label %st_sc, label %qnext

st_sc:
  %_so = add nuw i64 %sc_b, %b64
  %_os = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %_so
  store float %sc, ptr addrspace(1) %_os, align 4
  br label %qnext

qnext:
  %blkn = add nuw i32 %blk, 8
  br label %qloop

done:
  ret void
}

; 21b. ink_dspark_build_inp_w32: Row 0 = RMSNorm(tok_embd[anchor])*tok_norm, Rows 1..7 = mask_embd[0..6]
;      Grid: 8 * 256 (#2 = 256T)
define amdgpu_kernel void @ink_dspark_build_inp_w32(
    ptr addrspace(1) noalias readonly %embd_q8, ptr addrspace(1) noalias readonly %tok_norm, ptr addrspace(1) noalias readonly %mask_embd, ptr addrspace(1) noalias readonly %anchor_ptr, ptr addrspace(1) noalias %out) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %is0  = icmp eq i32 %wg, 0
  br i1 %is0, label %do_anchor, label %do_mask

do_anchor:
  %tk   = load i32, ptr addrspace(1) %anchor_ptr, align 4
  %tk64 = zext i32 %tk to i64
  %roff = mul nuw i64 %tk64, 2448
  %rptr = getelementptr inbounds i8, ptr addrspace(1) %embd_q8, i64 %roff
  %l64  = zext i32 %lane to i64
  %wb   = mul nuw i32 %wave, 9
  br label %p1

p1:
  %k   = phi i32 [0, %do_anchor], [%kn, %p1]
  %ssq = phi float [0.0, %do_anchor], [%ssqn, %p1]
  %blk = add nuw i32 %wb, %k
  %b64 = zext i32 %blk to i64
  %bo  = mul nuw i64 %b64, 34
  %bp  = getelementptr inbounds i8, ptr addrspace(1) %rptr, i64 %bo
  %dh  = load half, ptr addrspace(1) %bp, align 2
  %df  = fpext half %dh to float
  %_q0 = add nuw i64 2, %l64
  %qp  = getelementptr inbounds i8, ptr addrspace(1) %bp, i64 %_q0
  %qi  = load i8, ptr addrspace(1) %qp, align 1
  %qf  = sitofp i8 %qi to float
  %val = fmul float %qf, %df
  %ssqn = call float @llvm.fma.f32(float %val, float %val, float %ssq)
  %kn  = add nuw i32 %k, 1
  %c1  = icmp ult i32 %kn, 9
  br i1 %c1, label %p1, label %red

red:
  %ws = call float @w32_sum(float %ssqn)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %st, label %bar

st:
  %w64 = zext i32 %wave to i64
  %_lp = getelementptr inbounds [16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %_lp, align 4
  br label %bar

bar:
  call void @wg_barrier()
  %s0 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 0), align 4
  %s1 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 1), align 4
  %s2 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 2), align 4
  %s3 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 3), align 4
  %s4 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 4), align 4
  %s5 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 5), align 4
  %s6 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 6), align 4
  %s7 = load float, ptr addrspace(3) getelementptr inbounds ([16 x float], ptr addrspace(3) @lds_ink_red, i64 0, i64 7), align 4
  %_t0 = fadd float %s0, %s1
  %_t1 = fadd float %s2, %s3
  %_t2 = fadd float %_t0, %_t1
  %_t3 = fadd float %s4, %s5
  %_t4 = fadd float %s6, %s7
  %_t5 = fadd float %_t3, %_t4
  %tot = fadd float %_t2, %_t5
  %_mn = fmul float %tot, 0x3F3C71C720000000
  %_me = fadd float %_mn, 0x3EB0C6F7A0000000
  %_sq = call float @llvm.sqrt.f32(float %_me)
  %inv = call float @llvm.amdgcn.rcp.f32(float %_sq)
  br label %p2

p2:
  %k2   = phi i32 [0, %bar], [%k2n, %p2]
  %blk2 = add nuw i32 %wb, %k2
  %b264 = zext i32 %blk2 to i64
  %bo2  = mul nuw i64 %b264, 34
  %bp2  = getelementptr inbounds i8, ptr addrspace(1) %rptr, i64 %bo2
  %dh2  = load half, ptr addrspace(1) %bp2, align 2
  %df2  = fpext half %dh2 to float
  %_q2  = add nuw i64 2, %l64
  %qp2  = getelementptr inbounds i8, ptr addrspace(1) %bp2, i64 %_q2
  %qi2  = load i8, ptr addrspace(1) %qp2, align 1
  %qf2  = sitofp i8 %qi2 to float
  %v2   = fmul float %qf2, %df2
  %_sh  = shl nuw i64 %b264, 5
  %didx = add nuw i64 %_sh, %l64
  %_nw  = getelementptr inbounds float, ptr addrspace(1) %tok_norm, i64 %didx
  %nw   = load float, ptr addrspace(1) %_nw, align 4
  %_vn  = fmul float %v2, %inv
  %vout = fmul float %_vn, %nw
  %_op  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %didx
  store float %vout, ptr addrspace(1) %_op, align 4
  %k2n  = add nuw i32 %k2, 1
  %c2   = icmp ult i32 %k2n, 9
  br i1 %c2, label %p2, label %done

do_mask:
  %m_row = sub nuw i32 %wg, 1
  %mr64  = zext i32 %m_row to i64
  %wg64  = zext i32 %wg to i64
  %src_b = mul nuw i64 %mr64, 2304
  %dst_b = mul nuw i64 %wg64, 2304
  br label %mloop

mloop:
  %j   = phi i32 [0, %do_mask], [%jn, %mloop]
  %_j1 = mul nuw i32 %j, 256
  %_d  = add nuw i32 %tid, %_j1
  %d64 = zext i32 %_d to i64
  %_si = add nuw i64 %src_b, %d64
  %_di = add nuw i64 %dst_b, %d64
  %_sp = getelementptr inbounds float, ptr addrspace(1) %mask_embd, i64 %_si
  %mv  = load float, ptr addrspace(1) %_sp, align 4
  %_dp = getelementptr inbounds float, ptr addrspace(1) %out, i64 %_di
  store float %mv, ptr addrspace(1) %_dp, align 4
  %jn  = add nuw i32 %j, 1
  %cj  = icmp ult i32 %jn, 9
  br i1 %cj, label %mloop, label %done

done:
  ret void
}

; 21c. ink_dspark_qknorm_rope_w32: Head RMSNorm(128, 1e-6) + NeoX RoPE (theta=1e6) + optional SWA-1025 FP16 KV store
;      Grid: B * 32 * 32 (#1 = 32T; WGs 0..23 -> Q, WGs 24..31 -> K & V)
define amdgpu_kernel void @ink_dspark_qknorm_rope_w32(
    ptr addrspace(1) noalias %Q, ptr addrspace(1) noalias %K, ptr addrspace(1) noalias readonly %V, ptr addrspace(1) noalias readonly %q_norm, ptr addrspace(1) noalias readonly %k_norm, ptr addrspace(1) noalias %k_swa, ptr addrspace(1) noalias %v_swa, i32 %base_pos, i32 %is_inject, i32 %B) #1 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = lshr i32 %wg, 5
  %sub  = and i32 %wg, 31
  %ok   = icmp ult i32 %b, %B
  br i1 %ok, label %work, label %done

work:
  %inj  = icmp ne i32 %is_inject, 0
  %is_q = icmp ult i32 %sub, 24
  %skip = and i1 %inj, %is_q
  br i1 %skip, label %done, label %run

run:
  %b64  = zext i32 %b to i64
  %l64  = zext i32 %lane to i64
  %pos  = add nuw i32 %base_pos, %b
  %posf = uitofp i32 %pos to float
  ; NeoX pair frequencies: lane l -> pair0 = l (0..31), pair1 = l+32 (32..63)
  ; freq(p) = 1e6^(-p / 64) = 2^(-log2(1e6) * p / 64), log2(1e6)/64 = 0.311430758895874
  %p0f  = uitofp i32 %lane to float
  %e0   = fmul float %p0f, 0xBFD3EE5C20000000 ; -0.311430758895874
  %f0   = call float @llvm.exp2.f32(float %e0)
  %ang0 = fmul float %posf, %f0
  %c0   = call float @llvm.cos.f32(float %ang0)
  %s0   = call float @llvm.sin.f32(float %ang0)
  %l32  = add nuw i32 %lane, 32
  %p1f  = uitofp i32 %l32 to float
  %e1   = fmul float %p1f, 0xBFD3EE5C20000000
  %f1   = call float @llvm.exp2.f32(float %e1)
  %ang1 = fmul float %posf, %f1
  %c1   = call float @llvm.cos.f32(float %ang1)
  %s1   = call float @llvm.sin.f32(float %ang1)

  %h    = select i1 %is_q, i32 %sub, i32 0
  %kh   = sub i32 %sub, 24
  %hidx = select i1 %is_q, i32 %h, i32 %kh
  %h64  = zext i32 %hidx to i64
  %bstr = select i1 %is_q, i64 3072, i64 1024
  %_bo  = mul nuw i64 %b64, %bstr
  %_ho  = shl nuw i64 %h64, 7
  %base = add nuw i64 %_bo, %_ho
  %arr  = select i1 %is_q, ptr addrspace(1) %Q, ptr addrspace(1) %K
  %nw   = select i1 %is_q, ptr addrspace(1) %q_norm, ptr addrspace(1) %k_norm

  %l64_32 = add nuw i64 %l64, 32
  %l64_64 = add nuw i64 %l64, 64
  %l64_96 = add nuw i64 %l64, 96
  %_a0 = add nuw i64 %base, %l64
  %_a1 = add nuw i64 %base, %l64_32
  %_a2 = add nuw i64 %base, %l64_64
  %_a3 = add nuw i64 %base, %l64_96
  %_p0 = getelementptr inbounds float, ptr addrspace(1) %arr, i64 %_a0
  %_p1 = getelementptr inbounds float, ptr addrspace(1) %arr, i64 %_a1
  %_p2 = getelementptr inbounds float, ptr addrspace(1) %arr, i64 %_a2
  %_p3 = getelementptr inbounds float, ptr addrspace(1) %arr, i64 %_a3
  %x0  = load float, ptr addrspace(1) %_p0, align 4
  %x1  = load float, ptr addrspace(1) %_p1, align 4
  %x2  = load float, ptr addrspace(1) %_p2, align 4
  %x3  = load float, ptr addrspace(1) %_p3, align 4
  %_ss0 = fmul float %x0, %x0
  %_ss1 = call float @llvm.fma.f32(float %x1, float %x1, float %_ss0)
  %_ss2 = call float @llvm.fma.f32(float %x2, float %x2, float %_ss1)
  %_ss3 = call float @llvm.fma.f32(float %x3, float %x3, float %_ss2)
  %tot  = call float @w32_sum(float %_ss3)
  %_mn  = fmul float %tot, 0x3F80000000000000 ; 1/128
  %_me  = fadd float %_mn, 0x3EB0C6F7A0000000 ; 1e-6
  %_sq  = call float @llvm.sqrt.f32(float %_me)
  %inv  = call float @llvm.amdgcn.rcp.f32(float %_sq)

  %_w0p = getelementptr inbounds float, ptr addrspace(1) %nw, i64 %l64
  %_w1p = getelementptr inbounds float, ptr addrspace(1) %nw, i64 %l64_32
  %_w2p = getelementptr inbounds float, ptr addrspace(1) %nw, i64 %l64_64
  %_w3p = getelementptr inbounds float, ptr addrspace(1) %nw, i64 %l64_96
  %w0   = load float, ptr addrspace(1) %_w0p, align 4
  %w1   = load float, ptr addrspace(1) %_w1p, align 4
  %w2   = load float, ptr addrspace(1) %_w2p, align 4
  %w3   = load float, ptr addrspace(1) %_w3p, align 4
  %_n0  = fmul float %x0, %inv
  %n0   = fmul float %_n0, %w0
  %_n1  = fmul float %x1, %inv
  %n1   = fmul float %_n1, %w1
  %_n2  = fmul float %x2, %inv
  %n2   = fmul float %_n2, %w2
  %_n3  = fmul float %x3, %inv
  %n3   = fmul float %_n3, %w3

  ; NeoX rotation: pair0 = (n0, n2), pair1 = (n1, n3)
  %_r0a = fmul float %n0, %c0
  %_r0b = fmul float %n2, %s0
  %r0   = fsub float %_r0a, %_r0b
  %_r2a = fmul float %n0, %s0
  %r2   = call float @llvm.fma.f32(float %n2, float %c0, float %_r2a)
  %_r1a = fmul float %n1, %c1
  %_r1b = fmul float %n3, %s1
  %r1   = fsub float %_r1a, %_r1b
  %_r3a = fmul float %n1, %s1
  %r3   = call float @llvm.fma.f32(float %n3, float %c1, float %_r3a)

  br i1 %inj, label %st_swa, label %st_inplace

st_inplace:
  store float %r0, ptr addrspace(1) %_p0, align 4
  store float %r1, ptr addrspace(1) %_p1, align 4
  store float %r2, ptr addrspace(1) %_p2, align 4
  store float %r3, ptr addrspace(1) %_p3, align 4
  br label %done

st_swa:
  %slot = urem i32 %pos, 1025
  %sl64 = zext i32 %slot to i64
  %_cb0 = shl nuw i64 %sl64, 10
  %coff = add nuw i64 %_cb0, %_ho
  %_k0h = fptrunc float %r0 to half
  %_k1h = fptrunc float %r1 to half
  %_k2h = fptrunc float %r2 to half
  %_k3h = fptrunc float %r3 to half
  %_kc0 = add nuw i64 %coff, %l64
  %_kc1 = add nuw i64 %coff, %l64_32
  %_kc2 = add nuw i64 %coff, %l64_64
  %_kc3 = add nuw i64 %coff, %l64_96
  %_kp0 = getelementptr inbounds half, ptr addrspace(1) %k_swa, i64 %_kc0
  %_kp1 = getelementptr inbounds half, ptr addrspace(1) %k_swa, i64 %_kc1
  %_kp2 = getelementptr inbounds half, ptr addrspace(1) %k_swa, i64 %_kc2
  %_kp3 = getelementptr inbounds half, ptr addrspace(1) %k_swa, i64 %_kc3
  store half %_k0h, ptr addrspace(1) %_kp0, align 2
  store half %_k1h, ptr addrspace(1) %_kp1, align 2
  store half %_k2h, ptr addrspace(1) %_kp2, align 2
  store half %_k3h, ptr addrspace(1) %_kp3, align 2

  %_vp0 = getelementptr inbounds float, ptr addrspace(1) %V, i64 %_a0
  %_vp1 = getelementptr inbounds float, ptr addrspace(1) %V, i64 %_a1
  %_vp2 = getelementptr inbounds float, ptr addrspace(1) %V, i64 %_a2
  %_vp3 = getelementptr inbounds float, ptr addrspace(1) %V, i64 %_a3
  %_v0  = load float, ptr addrspace(1) %_vp0, align 4
  %_v1  = load float, ptr addrspace(1) %_vp1, align 4
  %_v2  = load float, ptr addrspace(1) %_vp2, align 4
  %_v3  = load float, ptr addrspace(1) %_vp3, align 4
  %_v0h = fptrunc float %_v0 to half
  %_v1h = fptrunc float %_v1 to half
  %_v2h = fptrunc float %_v2 to half
  %_v3h = fptrunc float %_v3 to half
  %_vc0 = getelementptr inbounds half, ptr addrspace(1) %v_swa, i64 %_kc0
  %_vc1 = getelementptr inbounds half, ptr addrspace(1) %v_swa, i64 %_kc1
  %_vc2 = getelementptr inbounds half, ptr addrspace(1) %v_swa, i64 %_kc2
  %_vc3 = getelementptr inbounds half, ptr addrspace(1) %v_swa, i64 %_kc3
  store half %_v0h, ptr addrspace(1) %_vc0, align 2
  store half %_v1h, ptr addrspace(1) %_vc1, align 2
  store half %_v2h, ptr addrspace(1) %_vc2, align 2
  store half %_v3h, ptr addrspace(1) %_vc3, align 2
  br label %done

done:
  ret void
}

; 21d. ink_dspark_swa_attn_w32: Non-causal GQA-3 SWA-1025 attention over [ctx_kv, 8 self tokens]
;      Grid: 8 * 24 * 32 (#1 = 32T)
define amdgpu_kernel void @ink_dspark_swa_attn_w32(
    ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %K_self, ptr addrspace(1) noalias readonly %V_self, ptr addrspace(1) noalias readonly %k_swa, ptr addrspace(1) noalias readonly %v_swa, ptr addrspace(1) noalias %out, i32 %anchor_pos, i32 %ctx_len) #1 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = udiv i32 %wg, 24
  %qh   = urem i32 %wg, 24
  %ok   = icmp ult i32 %b, 8
  br i1 %ok, label %work, label %done

work:
  %b64  = zext i32 %b to i64
  %qh64 = zext i32 %qh to i64
  %kh   = udiv i32 %qh, 3
  %kh64 = zext i32 %kh to i64
  %l64  = zext i32 %lane to i64
  %l32  = add nuw i64 %l64, 32
  %l64b = add nuw i64 %l64, 64
  %l96  = add nuw i64 %l64, 96

  %_qb0 = mul nuw i64 %b64, 3072
  %_qb1 = shl nuw i64 %qh64, 7
  %qbase = add nuw i64 %_qb0, %_qb1
  %_qp0 = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %qbase
  %_p0  = getelementptr inbounds float, ptr addrspace(1) %_qp0, i64 %l64
  %_p1  = getelementptr inbounds float, ptr addrspace(1) %_qp0, i64 %l32
  %_p2  = getelementptr inbounds float, ptr addrspace(1) %_qp0, i64 %l64b
  %_p3  = getelementptr inbounds float, ptr addrspace(1) %_qp0, i64 %l96
  %_v0  = load float, ptr addrspace(1) %_p0, align 4
  %_v1  = load float, ptr addrspace(1) %_p1, align 4
  %_v2  = load float, ptr addrspace(1) %_p2, align 4
  %_v3  = load float, ptr addrspace(1) %_p3, align 4
  %q0   = fmul float %_v0, 0x3FB6A09E60000000
  %q1   = fmul float %_v1, 0x3FB6A09E60000000
  %q2   = fmul float %_v2, 0x3FB6A09E60000000
  %q3   = fmul float %_v3, 0x3FB6A09E60000000

  %t_beg = sub nuw i32 %anchor_pos, %ctx_len
  %has_c = icmp ugt i32 %ctx_len, 0
  br i1 %has_c, label %cloop, label %self_init

cloop:
  %t  = phi i32 [0, %work], [%tn, %cloop]
  %m  = phi float [-1.0e30, %work], [%mn, %cloop]
  %l  = phi float [0.0, %work], [%ln, %cloop]
  %o0 = phi float [0.0, %work], [%o0n, %cloop]
  %o1 = phi float [0.0, %work], [%o1n, %cloop]
  %o2 = phi float [0.0, %work], [%o2n, %cloop]
  %o3 = phi float [0.0, %work], [%o3n, %cloop]
  %cp   = add nuw i32 %t_beg, %t
  %slot = urem i32 %cp, 1025
  %sl64 = zext i32 %slot to i64
  %_k0  = shl nuw i64 %sl64, 10
  %_k1  = shl nuw i64 %kh64, 7
  %koff = add nuw i64 %_k0, %_k1
  %kptr = getelementptr inbounds half, ptr addrspace(1) %k_swa, i64 %koff
  %_kp0 = getelementptr inbounds half, ptr addrspace(1) %kptr, i64 %l64
  %_kp1 = getelementptr inbounds half, ptr addrspace(1) %kptr, i64 %l32
  %_kp2 = getelementptr inbounds half, ptr addrspace(1) %kptr, i64 %l64b
  %_kp3 = getelementptr inbounds half, ptr addrspace(1) %kptr, i64 %l96
  %_h0  = load half, ptr addrspace(1) %_kp0, align 2
  %_h1  = load half, ptr addrspace(1) %_kp1, align 2
  %_h2  = load half, ptr addrspace(1) %_kp2, align 2
  %_h3  = load half, ptr addrspace(1) %_kp3, align 2
  %k0   = fpext half %_h0 to float
  %k1   = fpext half %_h1 to float
  %k2   = fpext half %_h2 to float
  %k3   = fpext half %_h3 to float
  %_d0  = fmul float %q0, %k0
  %_d1  = call float @llvm.fma.f32(float %q1, float %k1, float %_d0)
  %_d2  = call float @llvm.fma.f32(float %q2, float %k2, float %_d1)
  %dp   = call float @llvm.fma.f32(float %q3, float %k3, float %_d2)
  %sc   = call float @w32_sum(float %dp)
  %mn   = call float @llvm.maxnum.f32(float %m, float %sc)
  %_al  = fsub float %m, %mn
  %alp  = call float @fast_exp(float %_al)
  %_pv  = fsub float %sc, %mn
  %pv   = call float @fast_exp(float %_pv)
  %ln   = call float @llvm.fma.f32(float %l, float %alp, float %pv)
  %vptr = getelementptr inbounds half, ptr addrspace(1) %v_swa, i64 %koff
  %_vp0 = getelementptr inbounds half, ptr addrspace(1) %vptr, i64 %l64
  %_vp1 = getelementptr inbounds half, ptr addrspace(1) %vptr, i64 %l32
  %_vp2 = getelementptr inbounds half, ptr addrspace(1) %vptr, i64 %l64b
  %_vp3 = getelementptr inbounds half, ptr addrspace(1) %vptr, i64 %l96
  %_vh0 = load half, ptr addrspace(1) %_vp0, align 2
  %_vh1 = load half, ptr addrspace(1) %_vp1, align 2
  %_vh2 = load half, ptr addrspace(1) %_vp2, align 2
  %_vh3 = load half, ptr addrspace(1) %_vp3, align 2
  %v0   = fpext half %_vh0 to float
  %v1   = fpext half %_vh1 to float
  %v2   = fpext half %_vh2 to float
  %v3   = fpext half %_vh3 to float
  %_o0a = fmul float %o0, %alp
  %o0n  = call float @llvm.fma.f32(float %pv, float %v0, float %_o0a)
  %_o1a = fmul float %o1, %alp
  %o1n  = call float @llvm.fma.f32(float %pv, float %v1, float %_o1a)
  %_o2a = fmul float %o2, %alp
  %o2n  = call float @llvm.fma.f32(float %pv, float %v2, float %_o2a)
  %_o3a = fmul float %o3, %alp
  %o3n  = call float @llvm.fma.f32(float %pv, float %v3, float %_o3a)
  %tn   = add nuw i32 %t, 1
  %ct   = icmp ult i32 %tn, %ctx_len
  br i1 %ct, label %cloop, label %self_init

self_init:
  %ms0  = phi float [-1.0e30, %work], [%mn, %cloop]
  %ls0  = phi float [0.0, %work], [%ln, %cloop]
  %os0  = phi float [0.0, %work], [%o0n, %cloop]
  %os1  = phi float [0.0, %work], [%o1n, %cloop]
  %os2  = phi float [0.0, %work], [%o2n, %cloop]
  %os3  = phi float [0.0, %work], [%o3n, %cloop]
  br label %sloop

sloop:
  %s   = phi i32 [0, %self_init], [%sn, %sloop]
  %ms  = phi float [%ms0, %self_init], [%msn, %sloop]
  %ls  = phi float [%ls0, %self_init], [%lsn, %sloop]
  %so0 = phi float [%os0, %self_init], [%so0n, %sloop]
  %so1 = phi float [%os1, %self_init], [%so1n, %sloop]
  %so2 = phi float [%os2, %self_init], [%so2n, %sloop]
  %so3 = phi float [%os3, %self_init], [%so3n, %sloop]
  %s64 = zext i32 %s to i64
  %_s0 = shl nuw i64 %s64, 10
  %_s1 = shl nuw i64 %kh64, 7
  %soff = add nuw i64 %_s0, %_s1
  %skp = getelementptr inbounds float, ptr addrspace(1) %K_self, i64 %soff
  %_sk0 = getelementptr inbounds float, ptr addrspace(1) %skp, i64 %l64
  %_sk1 = getelementptr inbounds float, ptr addrspace(1) %skp, i64 %l32
  %_sk2 = getelementptr inbounds float, ptr addrspace(1) %skp, i64 %l64b
  %_sk3 = getelementptr inbounds float, ptr addrspace(1) %skp, i64 %l96
  %sk0 = load float, ptr addrspace(1) %_sk0, align 4
  %sk1 = load float, ptr addrspace(1) %_sk1, align 4
  %sk2 = load float, ptr addrspace(1) %_sk2, align 4
  %sk3 = load float, ptr addrspace(1) %_sk3, align 4
  %_sd0 = fmul float %q0, %sk0
  %_sd1 = call float @llvm.fma.f32(float %q1, float %sk1, float %_sd0)
  %_sd2 = call float @llvm.fma.f32(float %q2, float %sk2, float %_sd1)
  %sdp  = call float @llvm.fma.f32(float %q3, float %sk3, float %_sd2)
  %ssc  = call float @w32_sum(float %sdp)
  %msn  = call float @llvm.maxnum.f32(float %ms, float %ssc)
  %_sal = fsub float %ms, %msn
  %salp = call float @fast_exp(float %_sal)
  %_spv = fsub float %ssc, %msn
  %spv  = call float @fast_exp(float %_spv)
  %lsn  = call float @llvm.fma.f32(float %ls, float %salp, float %spv)
  %svp  = getelementptr inbounds float, ptr addrspace(1) %V_self, i64 %soff
  %_sv0 = getelementptr inbounds float, ptr addrspace(1) %svp, i64 %l64
  %_sv1 = getelementptr inbounds float, ptr addrspace(1) %svp, i64 %l32
  %_sv2 = getelementptr inbounds float, ptr addrspace(1) %svp, i64 %l64b
  %_sv3 = getelementptr inbounds float, ptr addrspace(1) %svp, i64 %l96
  %sv0 = load float, ptr addrspace(1) %_sv0, align 4
  %sv1 = load float, ptr addrspace(1) %_sv1, align 4
  %sv2 = load float, ptr addrspace(1) %_sv2, align 4
  %sv3 = load float, ptr addrspace(1) %_sv3, align 4
  %_so0a = fmul float %so0, %salp
  %so0n  = call float @llvm.fma.f32(float %spv, float %sv0, float %_so0a)
  %_so1a = fmul float %so1, %salp
  %so1n  = call float @llvm.fma.f32(float %spv, float %sv1, float %_so1a)
  %_so2a = fmul float %so2, %salp
  %so2n  = call float @llvm.fma.f32(float %spv, float %sv2, float %_so2a)
  %_so3a = fmul float %so3, %salp
  %so3n  = call float @llvm.fma.f32(float %spv, float %sv3, float %_so3a)
  %sn  = add nuw i32 %s, 1
  %cs  = icmp ult i32 %sn, 8
  br i1 %cs, label %sloop, label %store

store:
  %inv = call float @llvm.amdgcn.rcp.f32(float %lsn)
  %op  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %qbase
  %_op0 = getelementptr inbounds float, ptr addrspace(1) %op, i64 %l64
  %_op1 = getelementptr inbounds float, ptr addrspace(1) %op, i64 %l32
  %_op2 = getelementptr inbounds float, ptr addrspace(1) %op, i64 %l64b
  %_op3 = getelementptr inbounds float, ptr addrspace(1) %op, i64 %l96
  %_f0 = fmul float %so0n, %inv
  %_f1 = fmul float %so1n, %inv
  %_f2 = fmul float %so2n, %inv
  %_f3 = fmul float %so3n, %inv
  store float %_f0, ptr addrspace(1) %_op0, align 4
  store float %_f1, ptr addrspace(1) %_op1, align 4
  store float %_f2, ptr addrspace(1) %_op2, align 4
  store float %_f3, ptr addrspace(1) %_op3, align 4
  br label %done

done:
  ret void
}

; 21e. ink_dspark_swiglu_q8_w32: silu(gate) * up -> Q8_0 (D % 32 == 0, e.g., D=9216)
;      Grid: B * 256 (#2 = 256T)
define amdgpu_kernel void @ink_dspark_swiglu_q8_w32(
    ptr addrspace(1) noalias readonly %gate, ptr addrspace(1) noalias readonly %up, ptr addrspace(1) noalias %out_i8, ptr addrspace(1) noalias %out_sc, i32 %D, i32 %B) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %ok   = icmp ult i32 %wg, %B
  br i1 %ok, label %work, label %done

work:
  %wg64  = zext i32 %wg to i64
  %D64   = zext i32 %D to i64
  %nblk  = lshr i32 %D, 5
  %nb64  = zext i32 %nblk to i64
  %base  = mul nuw i64 %wg64, %D64
  %scb   = mul nuw i64 %wg64, %nb64
  %l64   = zext i32 %lane to i64
  %l0    = icmp eq i32 %lane, 0
  br label %loop

loop:
  %blk = phi i32 [%wave, %work], [%blkn, %next]
  %bok = icmp ult i32 %blk, %nblk
  br i1 %bok, label %body, label %done

body:
  %b64 = zext i32 %blk to i64
  %_sh = shl nuw i64 %b64, 5
  %_d  = add nuw i64 %_sh, %l64
  %idx = add nuw i64 %base, %_d
  %_gp = getelementptr inbounds float, ptr addrspace(1) %gate, i64 %idx
  %_up = getelementptr inbounds float, ptr addrspace(1) %up, i64 %idx
  %gv  = load float, ptr addrspace(1) %_gp, align 4
  %uv  = load float, ptr addrspace(1) %_up, align 4
  %sg  = call float @silu_f32(float %gv)
  %yv  = fmul float %sg, %uv
  %av  = call float @llvm.fabs.f32(float %yv)
  %am  = call float @w32_max(float %av)
  %sc  = fdiv float %am, 127.0
  %nz  = fcmp ogt float %am, 0.0
  %_is = fdiv float 127.0, %am
  %isc = select i1 %nz, float %_is, float 0.0
  %q8  = call i8 @f32_to_q8_elem(float %yv, float %isc)
  %_oi = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %idx
  store i8 %q8, ptr addrspace(1) %_oi, align 1
  br i1 %l0, label %st_sc, label %next

st_sc:
  %_so = add nuw i64 %scb, %b64
  %_os = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %_so
  store float %sc, ptr addrspace(1) %_os, align 4
  br label %next

next:
  %blkn = add nuw i32 %blk, 8
  br label %loop

done:
  ret void
}

; 21f. ink_dspark_rnn_prep_w32: Build joint_in[5120] = [state(256), w1[prev_tok](256), hidden_i(2304), f_rnn(2304)]
;      Grid: 1 * 256 (#2 = 256T)
define amdgpu_kernel void @ink_dspark_rnn_prep_w32(
    ptr addrspace(1) noalias readonly %state, ptr addrspace(1) noalias readonly %w1_bf16, ptr addrspace(1) noalias readonly %prev_tok_ptr, ptr addrspace(1) noalias readonly %hidden_i, ptr addrspace(1) noalias readonly %f_rnn, ptr addrspace(1) noalias %joint_in, i32 %zero_state) #2 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %t64  = zext i32 %tid to i64
  %zst  = icmp ne i32 %zero_state, 0
  %_sp  = getelementptr inbounds float, ptr addrspace(1) %state, i64 %t64
  %sv0  = load float, ptr addrspace(1) %_sp, align 4
  %sv   = select i1 %zst, float 0.0, float %sv0
  %_j0  = getelementptr inbounds float, ptr addrspace(1) %joint_in, i64 %t64
  store float %sv, ptr addrspace(1) %_j0, align 4

  %tok  = load i32, ptr addrspace(1) %prev_tok_ptr, align 4
  %tk64 = zext i32 %tok to i64
  %_w0  = shl nuw i64 %tk64, 8
  %_w1  = add nuw i64 %_w0, %t64
  %_wp  = getelementptr inbounds i16, ptr addrspace(1) %w1_bf16, i64 %_w1
  %wh   = load i16, ptr addrspace(1) %_wp, align 2
  %_wz  = zext i16 %wh to i32
  %_ws  = shl i32 %_wz, 16
  %wf   = bitcast i32 %_ws to float
  %_j1i = add nuw i64 %t64, 256
  %_j1  = getelementptr inbounds float, ptr addrspace(1) %joint_in, i64 %_j1i
  store float %wf, ptr addrspace(1) %_j1, align 4
  br label %cloop

cloop:
  %i   = phi i32 [0, %entry], [%in, %cloop]
  %_i1 = mul nuw i32 %i, 256
  %_d  = add nuw i32 %tid, %_i1
  %d64 = zext i32 %_d to i64
  %_hp = getelementptr inbounds float, ptr addrspace(1) %hidden_i, i64 %d64
  %hv  = load float, ptr addrspace(1) %_hp, align 4
  %_hi = add nuw i64 %d64, 512
  %_jh = getelementptr inbounds float, ptr addrspace(1) %joint_in, i64 %_hi
  store float %hv, ptr addrspace(1) %_jh, align 4
  %_fp = getelementptr inbounds float, ptr addrspace(1) %f_rnn, i64 %d64
  %fv  = load float, ptr addrspace(1) %_fp, align 4
  %_fi = add nuw i64 %d64, 2816
  %_jf = getelementptr inbounds float, ptr addrspace(1) %joint_in, i64 %_fi
  store float %fv, ptr addrspace(1) %_jf, align 4
  %in  = add nuw i32 %i, 1
  %ci  = icmp ult i32 %in, 9
  br i1 %ci, label %cloop, label %done

done:
  ret void
}

; 21g. ink_dspark_rnn_gate_w32: Update state[256] & emit markov[256] from joint[768] + bias[768]
;      Grid: 1 * 256 (#2 = 256T)
define amdgpu_kernel void @ink_dspark_rnn_gate_w32(
    ptr addrspace(1) noalias readonly %joint, ptr addrspace(1) noalias readonly %bias, ptr addrspace(1) noalias %state, ptr addrspace(1) noalias %markov, i32 %zero_state) #2 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %t64 = zext i32 %tid to i64
  %zst = icmp ne i32 %zero_state, 0
  %_sp = getelementptr inbounds float, ptr addrspace(1) %state, i64 %t64
  %st0 = load float, ptr addrspace(1) %_sp, align 4
  %st  = select i1 %zst, float 0.0, float %st0

  %_j0p = getelementptr inbounds float, ptr addrspace(1) %joint, i64 %t64
  %_b0p = getelementptr inbounds float, ptr addrspace(1) %bias,  i64 %t64
  %_j0  = load float, ptr addrspace(1) %_j0p, align 4
  %_b0  = load float, ptr addrspace(1) %_b0p, align 4
  %_s0  = fadd float %_j0, %_b0
  %gate = call float @sigmoid_f32(float %_s0)

  %t256 = add nuw i64 %t64, 256
  %_j1p = getelementptr inbounds float, ptr addrspace(1) %joint, i64 %t256
  %_b1p = getelementptr inbounds float, ptr addrspace(1) %bias,  i64 %t256
  %_j1  = load float, ptr addrspace(1) %_j1p, align 4
  %_b1  = load float, ptr addrspace(1) %_b1p, align 4
  %_s1  = fadd float %_j1, %_b1
  %cand = call float @ink_tanh_f32(float %_s1)

  ; state = cand + gate * (st - cand)
  %_df  = fsub float %st, %cand
  %stn  = call float @llvm.fma.f32(float %gate, float %_df, float %cand)
  store float %stn, ptr addrspace(1) %_sp, align 4

  %t512 = add nuw i64 %t64, 512
  %_j2p = getelementptr inbounds float, ptr addrspace(1) %joint, i64 %t512
  %_b2p = getelementptr inbounds float, ptr addrspace(1) %bias,  i64 %t512
  %_j2  = load float, ptr addrspace(1) %_j2p, align 4
  %_b2  = load float, ptr addrspace(1) %_b2p, align 4
  %_s2  = fadd float %_j2, %_b2
  %mk   = call float @ink_tanh_f32(float %_s2)
  %_mp  = getelementptr inbounds float, ptr addrspace(1) %markov, i64 %t64
  store float %mk, ptr addrspace(1) %_mp, align 4
  ret void
}

; 21h. ink_dspark_markov_bias_w32: batched over n_sess=1..4 sessions (reads 102MB w2_bf16 ONCE across all S=4 sessions!)
;      out[s*out_stride + v] = base[s*base_stride + v] + dot(w2_bf16[v, 0..255], markov[s*256 + 0..255]) + w2_b[v]
;      Grid: ((V_unpad + 3) / 4) * 128 (#0 = 128T = 4 waves, 1 row/wave, 8 elems/lane -> 100% BW!)
define amdgpu_kernel void @ink_dspark_markov_bias_w32(
    ptr addrspace(1) noalias readonly %base, ptr addrspace(1) noalias readonly %w2_bf16, ptr addrspace(1) noalias readonly %w2_b, ptr addrspace(1) noalias readonly %markov, ptr addrspace(1) noalias %out, i32 %V_unpad, i32 %n_sess, i32 %base_stride, i32 %out_stride) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %_r0  = shl nuw i32 %wg, 2
  %row  = add nuw i32 %_r0, %wave
  %ok   = icmp ult i32 %row, %V_unpad
  br i1 %ok, label %work, label %done

work:
  %r64  = zext i32 %row to i64
  %l64  = zext i32 %lane to i64
  %k0   = shl nuw i64 %l64, 3 ; lane * 8
  %_rb  = shl nuw i64 %r64, 8 ; row * 256
  %wpos = add nuw i64 %_rb, %k0
  %wp   = getelementptr inbounds i16, ptr addrspace(1) %w2_bf16, i64 %wpos
  %wv   = load <4 x i32>, ptr addrspace(1) %wp, align 16
  %p0 = extractelement <4 x i32> %wv, i32 0
  %p1 = extractelement <4 x i32> %wv, i32 1
  %p2 = extractelement <4 x i32> %wv, i32 2
  %p3 = extractelement <4 x i32> %wv, i32 3
  %_w0s = shl i32 %p0, 16
  %_w1s = and i32 %p0, -65536
  %_w2s = shl i32 %p1, 16
  %_w3s = and i32 %p1, -65536
  %_w4s = shl i32 %p2, 16
  %_w5s = and i32 %p2, -65536
  %_w6s = shl i32 %p3, 16
  %_w7s = and i32 %p3, -65536
  %wf0 = bitcast i32 %_w0s to float
  %wf1 = bitcast i32 %_w1s to float
  %wf2 = bitcast i32 %_w2s to float
  %wf3 = bitcast i32 %_w3s to float
  %wf4 = bitcast i32 %_w4s to float
  %wf5 = bitcast i32 %_w5s to float
  %wf6 = bitcast i32 %_w6s to float
  %wf7 = bitcast i32 %_w7s to float
  %l0  = icmp eq i32 %lane, 0
  %bs64 = zext i32 %base_stride to i64
  %os64 = zext i32 %out_stride to i64
  br i1 %l0, label %ld_bb, label %sloop_pre
ld_bb:
  %_wb = getelementptr inbounds float, ptr addrspace(1) %w2_b, i64 %r64
  %bb_l = load float, ptr addrspace(1) %_wb, align 4
  br label %sloop_pre
sloop_pre:
  %bb = phi float [0.0, %work], [%bb_l, %ld_bb]
  br label %sloop

sloop:
  %si  = phi i32 [0, %sloop_pre], [%sin, %snext]
  %s64 = zext i32 %si to i64
  %ms0 = shl nuw i64 %s64, 8
  %mo  = add nuw i64 %ms0, %k0
  %mp  = getelementptr inbounds float, ptr addrspace(1) %markov, i64 %mo
  %mv0 = load <4 x float>, ptr addrspace(1) %mp, align 16
  %_mp1 = getelementptr inbounds float, ptr addrspace(1) %mp, i64 4
  %mv1 = load <4 x float>, ptr addrspace(1) %_mp1, align 16
  %m0 = extractelement <4 x float> %mv0, i32 0
  %m1 = extractelement <4 x float> %mv0, i32 1
  %m2 = extractelement <4 x float> %mv0, i32 2
  %m3 = extractelement <4 x float> %mv0, i32 3
  %m4 = extractelement <4 x float> %mv1, i32 0
  %m5 = extractelement <4 x float> %mv1, i32 1
  %m6 = extractelement <4 x float> %mv1, i32 2
  %m7 = extractelement <4 x float> %mv1, i32 3
  %a0 = fmul float %wf0, %m0
  %a1 = call float @llvm.fma.f32(float %wf1, float %m1, float %a0)
  %a2 = call float @llvm.fma.f32(float %wf2, float %m2, float %a1)
  %a3 = call float @llvm.fma.f32(float %wf3, float %m3, float %a2)
  %a4 = call float @llvm.fma.f32(float %wf4, float %m4, float %a3)
  %a5 = call float @llvm.fma.f32(float %wf5, float %m5, float %a4)
  %a6 = call float @llvm.fma.f32(float %wf6, float %m6, float %a5)
  %a7 = call float @llvm.fma.f32(float %wf7, float %m7, float %a6)
  %sum = call float @w32_sum(float %a7)
  br i1 %l0, label %st, label %snext

st:
  %bo0 = mul nuw i64 %s64, %bs64
  %bo  = add nuw i64 %bo0, %r64
  %_bp = getelementptr inbounds float, ptr addrspace(1) %base, i64 %bo
  %bv  = load float, ptr addrspace(1) %_bp, align 4
  %_t0 = fadd float %bv, %bb
  %tot = fadd float %_t0, %sum
  %oo0 = mul nuw i64 %s64, %os64
  %oo  = add nuw i64 %oo0, %r64
  %_op = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oo
  store float %tot, ptr addrspace(1) %_op, align 4
  br label %snext

snext:
  %sin = add nuw i32 %si, 1
  %cs  = icmp ult i32 %sin, %n_sess
  br i1 %cs, label %sloop, label %done

done:
  ret void
}

; ============================================================================
; 22. 128x128 (gshift=7) Direct-FP16-Permute Bank-Conflict-Free WMMA MoE Prefill!
;     - 17.4 KB LDS ([128 x [34 x half]] W + [128 x [34 x half]] X -> 0 bank conflicts, 3 WGs/CU!)
;     - Direct 5-inst v_perm_b32 NVFP4 -> IEEE FP16 + direct ue4m3 -> FP16 + v_pk_mul_f16 (0 sitofp/fptrunc!)
;     - 18 row-tiles (N/128), 128 tokens/group (gshift=7 -> ~1.05x weight reads!), 16 WMMAs/barrier!
; ============================================================================

define amdgpu_kernel void @ink_f32_to_bf16_w32(
    ptr addrspace(1) noalias readonly %src, ptr addrspace(1) noalias writeonly %dst, i32 %N_in) #2 {
entry:
  %wg  = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %h2f = icmp slt i32 %N_in, 0
  %N   = and i32 %N_in, 2147483647
  %g0  = shl nuw i32 %wg, 8
  %i0  = add nuw i32 %g0, %tid
  %idx = shl nuw i32 %i0, 2
  %ok  = icmp ult i32 %idx, %N
  br i1 %ok, label %do, label %done
do:
  %i64 = zext i32 %idx to i64
  br i1 %h2f, label %do_h2f, label %do_f2h
do_h2f:
  %psh = getelementptr inbounds half,  ptr addrspace(1) %src, i64 %i64
  %pdf = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %i64
  %hv0 = load <4 x half>, ptr addrspace(1) %psh, align 8
  %fv0 = fpext <4 x half> %hv0 to <4 x float>
  store <4 x float> %fv0, ptr addrspace(1) %pdf, align 16
  br label %done
do_f2h:
  %ps  = getelementptr inbounds float, ptr addrspace(1) %src, i64 %i64
  %pd  = getelementptr inbounds half,  ptr addrspace(1) %dst, i64 %i64
  %fv  = load <4 x float>, ptr addrspace(1) %ps, align 16
  %hv  = fptrunc <4 x float> %fv to <4 x half>
  store <4 x half> %hv, ptr addrspace(1) %pd, align 8
  br label %done
done:
  ret void
}

; Direct 0.0-ULP bit-exact ue4m3 (bias 7) -> IEEE FP16 (bias 15) in 4 integer ops!
define internal fastcc half @ink_ue4m3_to_f16(i32 %u) alwaysinline {
  %u7     = and i32 %u, 127
  %z0     = icmp eq i32 %u7, 0
  %zn     = icmp eq i32 %u7, 127
  %is_z   = or i1 %z0, %zn
  %exp    = lshr i32 %u7, 3
  %is_sub = icmp eq i32 %exp, 0
  %man    = and i32 %u7, 7
  %mf     = uitofp i32 %man to half
  %sub_h  = fmul half %mf, 0xH1800 ; 2^-9
  %u_sh   = shl nuw i32 %u7, 7
  %n_i32  = add nuw i32 %u_sh, 8192 ; + (8 << 10)
  %n_i16  = trunc i32 %n_i32 to i16
  %norm_h = bitcast i16 %n_i16 to half
  %h1     = select i1 %is_sub, half %sub_h, half %norm_h
  %res    = select i1 %is_z, half 0xH0000, half %h1
  ret half %res
}

; Direct 5-instruction v_perm_b32 NVFP4 (4 nibbles) -> scaled <4 x half> (ZERO sitofp/fptrunc!)
define internal fastcc <4 x half> @ink_nvfp4_word_to_f16x4(i32 %w, i1 %hi, <4 x half> %ds4) alwaysinline {
  %ws   = select i1 %hi, i32 4, i32 0
  %w0   = lshr i32 %w, %ws
  %msel = and i32 %w0, 117901063 ; 0x07070707
  %hib  = call i32 @llvm.amdgcn.perm(i32 1178878528, i32 1044133888, i32 %msel) ; 0x46444240, 0x3E3C3800
  %sb0  = shl i32 %w0, 4
  %sbit = and i32 %sb0, -2139062144 ; 0x80808080
  %shib = or i32 %hib, %sbit
  ; Expand 4 high bytes [b3,b2,b1,b0] -> two <2 x half> (low bytes = 0x00 via perm selector 0x0C!)
  %p01  = call i32 @llvm.amdgcn.perm(i32 0, i32 %shib, i32 17563660) ; 0x010C000C -> [b1,0,b0,0]
  %p23  = call i32 @llvm.amdgcn.perm(i32 0, i32 %shib, i32 51118604) ; 0x030C020C -> [b3,0,b2,0]
  %h01  = bitcast i32 %p01 to <2 x half>
  %h23  = bitcast i32 %p23 to <2 x half>
  %h4   = shufflevector <2 x half> %h01, <2 x half> %h23, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %out  = fmul <4 x half> %h4, %ds4
  ret <4 x half> %out
}

define internal fastcc <4 x half> @ink_i8x4_scaled_to_f16(i32 %w, <4 x float> %sc4) alwaysinline {
  %s0  = extractelement <4 x float> %sc4, i32 0
  %sh  = fptrunc float %s0 to half
  %sh0 = insertelement <2 x half> undef, half %sh, i32 0
  %sc2 = shufflevector <2 x half> %sh0, <2 x half> undef, <2 x i32> zeroinitializer
  %x0  = xor i32 %w, -2139062144
  %p0  = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x0, i32 83952896)
  %p1  = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x0, i32 84083970)
  %h0  = bitcast i32 %p0 to <2 x half>
  %h1  = bitcast i32 %p1 to <2 x half>
  %d0  = fadd <2 x half> %h0, <half -1152.0, half -1152.0>
  %d1  = fadd <2 x half> %h1, <half -1152.0, half -1152.0>
  %m0  = fmul <2 x half> %d0, %sc2
  %m1  = fmul <2 x half> %d1, %sc2
  %r4  = shufflevector <2 x half> %m0, <2 x half> %m1, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x half> %r4
}

define internal void @ink_wmma_store_tile(
    <8 x float> %v, ptr addrspace(1) %out, ptr addrspace(1) %grp_out_g,
    i32 %m_base, i32 %half, i32 %cnt, i64 %N64, i64 %row64) alwaysinline {
entry:
  br label %sloop
sloop:
  %i = phi i32 [0, %entry], [%in, %snext]
  %c = icmp ult i32 %i, 8
  br i1 %c, label %sbody, label %sret
sbody:
  %i2 = shl nuw i32 %i, 1
  %m0 = add nuw i32 %m_base, %i2
  %m  = add nuw i32 %m0, %half
  %ok = icmp ult i32 %m, %cnt
  br i1 %ok, label %do_st, label %snext
do_st:
  %m64 = zext i32 %m to i64
  %po_i = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64
  %oid  = load i32, ptr addrspace(1) %po_i, align 4
  %o64  = zext i32 %oid to i64
  %ob   = mul nuw i64 %o64, %N64
  %oi   = add nuw i64 %ob, %row64
  %val  = extractelement <8 x float> %v, i32 %i
  %valh = fptrunc float %val to half
  %pout = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oi
  store half %valh, ptr addrspace(1) %pout, align 2
  br label %snext
snext:
  %in = add nuw i32 %i, 1
  br label %sloop
sret:
  ret void
}


; v2.9.0 Wave 2C: 16 KB Conflict-Free XOR-Swizzled + XOR-2 Zero-Divergence + ZERO-LDS Register-Fused SiTU NVFP4 MoE!
@lds_ink_fw32 = internal addrspace(3) global [128 x [4 x <8 x half>]] undef, align 16
@lds_ink_fx32 = internal addrspace(3) global [128 x [4 x <8 x half>]] undef, align 16

%h8x2_t = type { <8 x half>, <8 x half> }

define internal fastcc %h8x2_t @ink_nvfp4_deq16_regs(i32 %nw0, i32 %nw1, i32 %ui) alwaysinline {
  %dsh  = call fastcc half @ink_ue4m3_to_f16(i32 %ui)
  %ds0  = insertelement <4 x half> undef, half %dsh, i32 0
  %ds4  = shufflevector <4 x half> %ds0, <4 x half> undef, <4 x i32> zeroinitializer
  %hlo0 = call fastcc <4 x half> @ink_nvfp4_word_to_f16x4(i32 %nw0, i1 false, <4 x half> %ds4)
  %hlo1 = call fastcc <4 x half> @ink_nvfp4_word_to_f16x4(i32 %nw1, i1 false, <4 x half> %ds4)
  %hhi0 = call fastcc <4 x half> @ink_nvfp4_word_to_f16x4(i32 %nw0, i1 true,  <4 x half> %ds4)
  %hhi1 = call fastcc <4 x half> @ink_nvfp4_word_to_f16x4(i32 %nw1, i1 true,  <4 x half> %ds4)
  %hlo  = shufflevector <4 x half> %hlo0, <4 x half> %hlo1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %hhi  = shufflevector <4 x half> %hhi0, <4 x half> %hhi1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %r0   = insertvalue %h8x2_t undef, <8 x half> %hlo, 0
  %r1   = insertvalue %h8x2_t %r0,   <8 x half> %hhi, 1
  ret %h8x2_t %r1
}

define internal fastcc void @ink_nvfp4_deq16_xor(i32 %nw0, i32 %nw1, i32 %ui, i32 %r_lds, i32 %c0, i32 %c1) alwaysinline {
  %r    = call fastcc %h8x2_t @ink_nvfp4_deq16_regs(i32 %nw0, i32 %nw1, i32 %ui)
  %hlo  = extractvalue %h8x2_t %r, 0
  %hhi  = extractvalue %h8x2_t %r, 1
  %p0   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r_lds, i32 %c0
  %p1   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r_lds, i32 %c1
  store <8 x half> %hlo, ptr addrspace(3) %p0, align 16
  store <8 x half> %hhi, ptr addrspace(3) %p1, align 16
  ret void
}

define internal fastcc <16 x half> @ink_lds_ld_w_xor(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @ink_lds_ld_x_xor(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

%ink_acc8_t = type { <8 x float>, <8 x float>, <8 x float>, <8 x float>, <8 x float>, <8 x float>, <8 x float>, <8 x float> }

define internal fastcc %ink_acc8_t @ink_wmma_k32_xor_step(
    i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1,
    i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, i1 %act_m0, i1 %act_m1, %ink_acc8_t %in) alwaysinline {
entry:
  %ia0 = extractvalue %ink_acc8_t %in, 0
  %ib0 = extractvalue %ink_acc8_t %in, 1
  %ic0 = extractvalue %ink_acc8_t %in, 2
  %id0 = extractvalue %ink_acc8_t %in, 3
  %ia1 = extractvalue %ink_acc8_t %in, 4
  %ib1 = extractvalue %ink_acc8_t %in, 5
  %ic1 = extractvalue %ink_acc8_t %in, 6
  %id1 = extractvalue %ink_acc8_t %in, 7
  br i1 %act_m0, label %do_k, label %ret_skip
do_k:
  %wa0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_a, i32 %rc0, i32 %rc1)
  %wb0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_b, i32 %rc0, i32 %rc1)
  %wc0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_c, i32 %rc0, i32 %rc1)
  %wd0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_d, i32 %rc0, i32 %rc1)
  %x00 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_0, i32 %rc0, i32 %rc1)
  %a01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wa0, <8 x float> %ia0)
  %b01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wb0, <8 x float> %ib0)
  %c01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wc0, <8 x float> %ic0)
  %d01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wd0, <8 x float> %id0)
  br i1 %act_m1, label %do_both, label %do_m0_only
do_both:
  %x10 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_1, i32 %rc0, i32 %rc1)
  %a11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wa0, <8 x float> %ia1)
  %b11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wb0, <8 x float> %ib1)
  %c11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wc0, <8 x float> %ic1)
  %d11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wd0, <8 x float> %id1)
  %wa1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_a, i32 %rc2, i32 %rc3)
  %wb1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_b, i32 %rc2, i32 %rc3)
  %wc1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_c, i32 %rc2, i32 %rc3)
  %wd1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_d, i32 %rc2, i32 %rc3)
  %x01 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_0, i32 %rc2, i32 %rc3)
  %a02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wa1, <8 x float> %a01)
  %b02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wb1, <8 x float> %b01)
  %c02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wc1, <8 x float> %c01)
  %d02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wd1, <8 x float> %d01)
  %x11 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_1, i32 %rc2, i32 %rc3)
  %a12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wa1, <8 x float> %a11)
  %b12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wb1, <8 x float> %b11)
  %c12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wc1, <8 x float> %c11)
  %d12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wd1, <8 x float> %d11)
  br label %ret_j
do_m0_only:
  %wa1s = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_a, i32 %rc2, i32 %rc3)
  %wb1s = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_b, i32 %rc2, i32 %rc3)
  %wc1s = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_c, i32 %rc2, i32 %rc3)
  %wd1s = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_d, i32 %rc2, i32 %rc3)
  %x01s = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_0, i32 %rc2, i32 %rc3)
  %a02s = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01s, <16 x half> %wa1s, <8 x float> %a01)
  %b02s = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01s, <16 x half> %wb1s, <8 x float> %b01)
  %c02s = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01s, <16 x half> %wc1s, <8 x float> %c01)
  %d02s = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01s, <16 x half> %wd1s, <8 x float> %d01)
  br label %ret_j
ret_j:
  %fa0 = phi <8 x float> [%a02, %do_both], [%a02s, %do_m0_only]
  %fb0 = phi <8 x float> [%b02, %do_both], [%b02s, %do_m0_only]
  %fc0 = phi <8 x float> [%c02, %do_both], [%c02s, %do_m0_only]
  %fd0 = phi <8 x float> [%d02, %do_both], [%d02s, %do_m0_only]
  %fa1 = phi <8 x float> [%a12, %do_both], [%ia1,  %do_m0_only]
  %fb1 = phi <8 x float> [%b12, %do_both], [%ib1,  %do_m0_only]
  %fc1 = phi <8 x float> [%c12, %do_both], [%ic1,  %do_m0_only]
  %fd1 = phi <8 x float> [%d12, %do_both], [%id1,  %do_m0_only]
  %r0 = insertvalue %ink_acc8_t undef, <8 x float> %fa0, 0
  %r1 = insertvalue %ink_acc8_t %r0,   <8 x float> %fb0, 1
  %r2 = insertvalue %ink_acc8_t %r1,   <8 x float> %fc0, 2
  %r3 = insertvalue %ink_acc8_t %r2,   <8 x float> %fd0, 3
  %r4 = insertvalue %ink_acc8_t %r3,   <8 x float> %fa1, 4
  %r5 = insertvalue %ink_acc8_t %r4,   <8 x float> %fb1, 5
  %r6 = insertvalue %ink_acc8_t %r5,   <8 x float> %fc1, 6
  %r7 = insertvalue %ink_acc8_t %r6,   <8 x float> %fd1, 7
  ret %ink_acc8_t %r7
ret_skip:
  ret %ink_acc8_t %in
}


define internal fastcc %ink_acc8_t @ink_wmma_k32_xor_full(
    i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1,
    i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, %ink_acc8_t %in) alwaysinline {
  %ia0 = extractvalue %ink_acc8_t %in, 0
  %ib0 = extractvalue %ink_acc8_t %in, 1
  %ic0 = extractvalue %ink_acc8_t %in, 2
  %id0 = extractvalue %ink_acc8_t %in, 3
  %ia1 = extractvalue %ink_acc8_t %in, 4
  %ib1 = extractvalue %ink_acc8_t %in, 5
  %ic1 = extractvalue %ink_acc8_t %in, 6
  %id1 = extractvalue %ink_acc8_t %in, 7
  %wa0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_a, i32 %rc0, i32 %rc1)
  %wb0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_b, i32 %rc0, i32 %rc1)
  %wc0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_c, i32 %rc0, i32 %rc1)
  %wd0 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_d, i32 %rc0, i32 %rc1)
  %x00 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_0, i32 %rc0, i32 %rc1)
  %x10 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_1, i32 %rc0, i32 %rc1)
  %a01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wa0, <8 x float> %ia0)
  %b01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wb0, <8 x float> %ib0)
  %c01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wc0, <8 x float> %ic0)
  %d01 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x00, <16 x half> %wd0, <8 x float> %id0)
  %a11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wa0, <8 x float> %ia1)
  %b11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wb0, <8 x float> %ib1)
  %c11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wc0, <8 x float> %ic1)
  %d11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x10, <16 x half> %wd0, <8 x float> %id1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %wa1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_a, i32 %rc2, i32 %rc3)
  %wb1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_b, i32 %rc2, i32 %rc3)
  %wc1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_c, i32 %rc2, i32 %rc3)
  %wd1 = call fastcc <16 x half> @ink_lds_ld_w_xor(i32 %lr_d, i32 %rc2, i32 %rc3)
  %x01 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_0, i32 %rc2, i32 %rc3)
  %x11 = call fastcc <16 x half> @ink_lds_ld_x_xor(i32 %xm_1, i32 %rc2, i32 %rc3)
  %a02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wa1, <8 x float> %a01)
  %b02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wb1, <8 x float> %b01)
  %c02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wc1, <8 x float> %c01)
  %d02 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x01, <16 x half> %wd1, <8 x float> %d01)
  %a12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wa1, <8 x float> %a11)
  %b12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wb1, <8 x float> %b11)
  %c12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wc1, <8 x float> %c11)
  %d12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %x11, <16 x half> %wd1, <8 x float> %d11)
  %r0 = insertvalue %ink_acc8_t undef, <8 x float> %a02, 0
  %r1 = insertvalue %ink_acc8_t %r0,   <8 x float> %b02, 1
  %r2 = insertvalue %ink_acc8_t %r1,   <8 x float> %c02, 2
  %r3 = insertvalue %ink_acc8_t %r2,   <8 x float> %d02, 3
  %r4 = insertvalue %ink_acc8_t %r3,   <8 x float> %a12, 4
  %r5 = insertvalue %ink_acc8_t %r4,   <8 x float> %b12, 5
  %r6 = insertvalue %ink_acc8_t %r5,   <8 x float> %c12, 6
  %r7 = insertvalue %ink_acc8_t %r6,   <8 x float> %d12, 7
  ret %ink_acc8_t %r7
}

; ZERO-LDS register-fused SiTU epilogue helper (for pe==2 in 8-wave NVFP4 MoE!)
define internal fastcc void @ink_st_situ_reg(
    <8 x float> %vg, <8 x float> %vu, ptr addrspace(1) %out, ptr addrspace(1) %grp_out_g,
    i32 %m_base, i32 %half, i32 %cnt, i64 %hN64, i64 %row64) alwaysinline {
entry:
  %rm0 = add nuw i32 %m_base, %half
  br label %lp
lp:
  %i  = phi i32 [0, %entry], [%in, %nx]
  %i2 = shl nuw i32 %i, 1
  %m  = add nuw i32 %rm0, %i2
  %ok = icmp ult i32 %m, %cnt
  br i1 %ok, label %do, label %nx
do:
  %g   = extractelement <8 x float> %vg, i32 %i
  %u   = extractelement <8 x float> %vu, i32 %i
  %g4  = fmul float %g, 0.25
  %tg  = call float @ink_tanh_f32(float %g4)
  %sg  = call float @sigmoid_f32(float %g)
  %u25 = fmul float %u, 0x3FA47AE140000000
  %tu  = call float @ink_tanh_f32(float %u25)
  %t1  = fmul float %tg, 4.0
  %t2  = fmul float %t1, %sg
  %t3  = fmul float %tu, 25.0
  %act = fmul float %t2, %t3
  %ah  = fptrunc float %act to half
  %m64 = zext i32 %m to i64
  %pi  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64
  %oi  = load i32, ptr addrspace(1) %pi, align 4
  %o64 = zext i32 %oi to i64
  %ob  = mul nuw i64 %o64, %hN64
  %oo  = add nuw i64 %ob, %row64
  %po  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oo
  store half %ah, ptr addrspace(1) %po, align 2
  br label %nx
nx:
  %in = add nuw i32 %i, 1
  %cc = icmp ult i32 %in, 8
  br i1 %cc, label %lp, label %ret
ret:
  ret void
}

define internal fastcc <8 x half> @ink_q8_deq8_h(i32 %w0, i32 %w1, <8 x half> %dh8) alwaysinline {
  %v0 = bitcast i32 %w0 to <4 x i8>
  %v1 = bitcast i32 %w1 to <4 x i8>
  %v8 = shufflevector <4 x i8> %v0, <4 x i8> %v1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %h8 = sitofp <8 x i8> %v8 to <8 x half>
  %s8 = fmul <8 x half> %h8, %dh8
  ret <8 x half> %s8
}

define amdgpu_kernel void @ink_moe_nvfp4_wmma128x64_w32(
    ptr addrspace(1) noalias readonly %nibbles, ptr addrspace(1) noalias readonly %ue4m3, ptr addrspace(1) noalias readonly %exp_sc, ptr addrspace(1) noalias readonly %grp_exp, ptr addrspace(1) noalias readonly %grp_cnt, ptr addrspace(1) noalias readonly %grp_tok, ptr addrspace(1) noalias readonly %grp_out, ptr addrspace(1) noalias readonly %grp_total, ptr addrspace(1) noalias readonly %x_f16, ptr addrspace(1) noalias readonly %_unused_sc, ptr addrspace(1) noalias %out, i32 %N, i32 %K, i32 %x_is_per_exp) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %_t1  = add nuw i32 %N, 127
  %n_wg = lshr i32 %_t1, 7
  %g    = udiv i32 %wg, %n_wg
  %nw   = urem i32 %wg, %n_wg
  %pe_m  = and i32 %x_is_per_exp, 3
  %sk_f  = icmp uge i32 %x_is_per_exp, 4
  %is_fu = icmp eq i32 %pe_m, 2
  %halfN = lshr i32 %N, 1
  %row0_128 = shl nuw i32 %nw, 7
  %row0_64  = shl nuw i32 %nw, 6
  %row0 = select i1 %is_fu, i32 %row0_64, i32 %row0_128
  %gtot = load i32, ptr addrspace(1) %grp_total, align 4
  %ok_g = icmp ult i32 %g, %gtot
  %rlim = select i1 %is_fu, i32 %halfN, i32 %N
  %ok_r = icmp ult i32 %row0, %rlim
  %ok   = and i1 %ok_g, %ok_r
  br i1 %ok, label %work, label %done

work:
  %g64   = zext i32 %g to i64
  %N64   = zext i32 %N to i64
  %hN64  = zext i32 %halfN to i64
  %K64   = zext i32 %K to i64
  %nblk  = lshr i32 %K, 6
  %nblkm1 = sub nuw i32 %nblk, 1
  %_pe   = getelementptr inbounds i32, ptr addrspace(1) %grp_exp, i64 %g64
  %eid   = load i32, ptr addrspace(1) %_pe, align 4
  %eid64 = zext i32 %eid to i64
  %_pc   = getelementptr inbounds i32, ptr addrspace(1) %grp_cnt, i64 %g64
  %cnt   = load i32, ptr addrspace(1) %_pc, align 4
  %gt112 = icmp ugt i32 %cnt, 112
  %do_sk = and i1 %sk_f, %gt112
  br i1 %do_sk, label %done, label %work_go
work_go:
  %is_q8   = icmp eq ptr addrspace(1) %ue4m3, null
  br i1 %is_q8, label %esc_j, label %esc_ld
esc_ld:
  %_ps     = getelementptr inbounds float, ptr addrspace(1) %exp_sc, i64 %eid64
  %esc_nv  = load float, ptr addrspace(1) %_ps, align 4
  br label %esc_j
esc_j:
  %esc     = phi float [ 1.0, %work_go ], [ %esc_nv, %esc_ld ]
  %ld_rA   = lshr i32 %tid, 2 ; 0..63
  %ld_rB   = add nuw i32 %ld_rA, 64 ; 64..127
  %ld_sub  = and i32 %tid, 3
  %ld_sub64 = zext i32 %ld_sub to i64
  %is_lo2  = icmp ult i32 %ld_sub, 2
  %sub_m2  = and i32 %ld_sub, 1
  %r_deq   = select i1 %is_lo2, i32 %ld_rA, i32 %ld_rB
  %r_ds    = lshr i32 %r_deq, 1
  %w_sw    = and i32 %r_ds, 3
  %c_b0    = shl nuw i32 %sub_m2, 1
  %c_b1    = or i32 %c_b0, 1
  %wc0     = xor i32 %c_b0, %w_sw
  %wc1     = xor i32 %c_b1, %w_sw
  %Nm1     = sub nuw i32 %N, 1
  ; For pe==2 (ZERO-LDS register-fused SiTU!):
  ;   rA (0..63):  0..31 = Gate(row0 + 0..31),  32..63 = Up(row0 + 0..31)   -> wave_n=0 gets Gate in a,b & Up in c,d!
  ;   rB (64..127): 0..31 = Gate(row0 + 32..63), 32..63 = Up(row0 + 32..63) -> wave_n=1 gets Gate in a,b & Up in c,d!
  %ra_in32 = and i32 %ld_rA, 31
  %ra_isup = icmp uge i32 %ld_rA, 32
  %rA_fg   = add nuw i32 %row0, %ra_in32
  %rA_fu   = add nuw i32 %rA_fg, %halfN
  %rA_f    = select i1 %ra_isup, i32 %rA_fu, i32 %rA_fg
  %rB_fg   = add nuw i32 %rA_fg, 32
  %rB_fu   = add nuw i32 %rB_fg, %halfN
  %rB_f    = select i1 %ra_isup, i32 %rB_fu, i32 %rB_fg
  %rA_nm   = add nuw i32 %row0, %ld_rA
  %rB_nm   = add nuw i32 %row0, %ld_rB
  %rA_raw  = select i1 %is_fu, i32 %rA_f, i32 %rA_nm
  %rB_raw  = select i1 %is_fu, i32 %rB_f, i32 %rB_nm
  %rA_ok   = icmp ult i32 %rA_raw, %N
  %rB_ok   = icmp ult i32 %rB_raw, %N
  %rA_cl   = select i1 %rA_ok, i32 %rA_raw, i32 %Nm1
  %rB_cl   = select i1 %rB_ok, i32 %rB_raw, i32 %Nm1
  %rA64    = zext i32 %rA_cl to i64
  %rB64    = zext i32 %rB_cl to i64
  %_gr0    = mul nuw i64 %eid64, %N64
  %g_rowA  = add nuw i64 %_gr0, %rA64
  %g_rowB  = add nuw i64 %_gr0, %rB64
  %_kh     = lshr i64 %K64, 1
  %_noA    = mul nuw i64 %g_rowA, %_kh
  %_noB    = mul nuw i64 %g_rowB, %_kh
  %nib_rA  = getelementptr inbounds i8, ptr addrspace(1) %nibbles, i64 %_noA
  %nib_rB  = getelementptr inbounds i8, ptr addrspace(1) %nibbles, i64 %_noB
  %_kq     = lshr i64 %K64, 4
  %_uoA    = mul nuw i64 %g_rowA, %_kq
  %_uoB    = mul nuw i64 %g_rowB, %_kq
  %ue_rA   = getelementptr inbounds i8, ptr addrspace(1) %ue4m3, i64 %_uoA
  %ue_rB   = getelementptr inbounds i8, ptr addrspace(1) %ue4m3, i64 %_uoB

  %per_e   = icmp eq i32 %pe_m, 1
  %x_src   = select i1 %per_e, ptr addrspace(1) %grp_out, ptr addrspace(1) %grp_tok
  %g64_sh  = shl nuw i64 %g64, 7
  %_pt0    = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %g64_sh
  %grp_out_g = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g64_sh
  %t0_def  = load i32, ptr addrspace(1) %_pt0, align 4
  %lx_m    = lshr i32 %tid, 1
  %lx_h    = and i32 %tid, 1
  %lx_ok   = icmp ult i32 %lx_m, %cnt
  %lx_m64  = zext i32 %lx_m to i64
  %_ptx    = getelementptr inbounds i32, ptr addrspace(1) %_pt0, i64 %lx_m64
  %tx_raw  = load i32, ptr addrspace(1) %_ptx, align 4
  %tx      = select i1 %lx_ok, i32 %tx_raw, i32 %t0_def
  %tx64    = zext i32 %tx to i64
  %_xo     = mul nuw i64 %tx64, %K64
  %lx_row  = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %_xo
  %lx_c16  = shl nuw i32 %lx_h, 4
  %lx_c16_64 = zext i32 %lx_c16 to i64
  %lxm_s   = lshr i32 %lx_m, 1
  %x_sw    = and i32 %lxm_s, 3
  %xc_b0   = shl nuw i32 %lx_h, 1
  %xc_b1   = or i32 %xc_b0, 1
  %xc0     = xor i32 %xc_b0, %x_sw
  %xc1     = xor i32 %xc_b1, %x_sw
  %lx_p0   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %lx_m, i32 %xc0
  %lx_p1   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %lx_m, i32 %xc1

  %wave_n  = and i32 %wave, 1
  %wave_m  = lshr i32 %wave, 1
  %wn_r0   = shl nuw i32 %wave_n, 6
  %m_base0 = shl nuw i32 %wave_m, 5
  %m_base1 = add nuw i32 %m_base0, 16
  %act_m0  = icmp ult i32 %m_base0, %cnt
  %act_m1  = icmp ult i32 %m_base1, %cnt
  %lr_a    = add nuw i32 %wn_r0, %col
  %lr_b    = add nuw i32 %lr_a, 16
  %lr_c    = add nuw i32 %lr_a, 32
  %lr_d    = add nuw i32 %lr_a, 48
  %xm_0    = add nuw i32 %m_base0, %col
  %xm_1    = add nuw i32 %m_base1, %col
  %col_s   = lshr i32 %col, 1
  %c_sw    = and i32 %col_s, 3
  %rc0     = xor i32 0, %c_sw
  %rc1     = xor i32 1, %c_sw
  %rc2     = xor i32 2, %c_sw
  %rc3     = xor i32 3, %c_sw
  br i1 %is_q8, label %q8_pre, label %nv_pre

q8_pre:
  %qr_i32 = and i32 %lx_m, 31
  %qr_up  = and i32 %lx_m, 32
  %qr_isu = icmp ne i32 %qr_up, 0
  %qr_h64 = and i32 %lx_m, 64
  %qr_h32 = lshr i32 %qr_h64, 1
  %qr_fg0 = add nuw i32 %row0, %qr_h32
  %qr_fg  = add nuw i32 %qr_fg0, %qr_i32
  %qr_fu  = add nuw i32 %qr_fg, %halfN
  %qr_f   = select i1 %qr_isu, i32 %qr_fu, i32 %qr_fg
  %qr_nm  = add nuw i32 %row0, %lx_m
  %qr_raw = select i1 %is_fu, i32 %qr_f, i32 %qr_nm
  %qr_ok  = icmp ult i32 %qr_raw, %N
  %qr_cl  = select i1 %qr_ok, i32 %qr_raw, i32 %Nm1
  %qr_64  = zext i32 %qr_cl to i64
  %qr_g   = add nuw i64 %_gr0, %qr_64
  %nb32   = lshr i32 %K, 5
  %nb32_6 = zext i32 %nb32 to i64
  %q8_rb  = mul nuw i64 %nb32_6, 34
  %q8_ro  = mul nuw i64 %qr_g, %q8_rb
  %q8_row = getelementptr inbounds i8, ptr addrspace(1) %nibbles, i64 %q8_ro
  %q8_lw0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lx_m, i32 %xc0
  %q8_lw1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lx_m, i32 %xc1
  %q8_qs0 = shl nuw i32 %lx_h, 4
  %q8_qs2 = add nuw i32 %q8_qs0, 2
  %q8_qs6 = zext i32 %q8_qs2 to i64
  %qdh_0  = load half, ptr addrspace(1) %q8_row, align 2
  %pqq_0  = getelementptr inbounds i8, ptr addrspace(1) %q8_row, i64 %q8_qs6
  %qq4_0  = load <4 x i32>, ptr addrspace(1) %pqq_0, align 2
  %qpx0_0 = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %lx_c16_64
  %qpx1_0 = getelementptr inbounds half, ptr addrspace(1) %qpx0_0, i64 8
  %qxh0_0 = load <8 x half>, ptr addrspace(1) %qpx0_0, align 16
  %qxh1_0 = load <8 x half>, ptr addrspace(1) %qpx1_0, align 16
  br label %q8_loop

q8_loop:
  %qb    = phi i32 [ 0, %q8_pre ], [ %qbn, %q8_next ]
  %qacc  = phi %ink_acc8_t [ zeroinitializer, %q8_pre ], [ %qacc1, %q8_next ]
  %qdh   = phi half        [ %qdh_0, %q8_pre ], [ %qdh_n, %q8_next ]
  %qq4   = phi <4 x i32>   [ %qq4_0, %q8_pre ], [ %qq4_n, %q8_next ]
  %qxh0  = phi <8 x half>  [ %qxh0_0, %q8_pre ], [ %qxh0_n, %q8_next ]
  %qxh1  = phi <8 x half>  [ %qxh1_0, %q8_pre ], [ %qxh1_n, %q8_next ]
  %qd0   = insertelement <8 x half> undef, half %qdh, i32 0
  %qd8   = shufflevector <8 x half> %qd0, <8 x half> undef, <8 x i32> zeroinitializer
  %qw0   = extractelement <4 x i32> %qq4, i32 0
  %qw1   = extractelement <4 x i32> %qq4, i32 1
  %qw2   = extractelement <4 x i32> %qq4, i32 2
  %qw3   = extractelement <4 x i32> %qq4, i32 3
  %qh0   = call fastcc <8 x half> @ink_q8_deq8_h(i32 %qw0, i32 %qw1, <8 x half> %qd8)
  %qh1   = call fastcc <8 x half> @ink_q8_deq8_h(i32 %qw2, i32 %qw3, <8 x half> %qd8)
  store <8 x half> %qh0,  ptr addrspace(3) %q8_lw0, align 16
  store <8 x half> %qh1,  ptr addrspace(3) %q8_lw1, align 16
  store <8 x half> %qxh0, ptr addrspace(3) %lx_p0,  align 16
  store <8 x half> %qxh1, ptr addrspace(3) %lx_p1,  align 16
  call void @ink_wg_bar_lds()
  %qbn   = add nuw i32 %qb, 1
  %qmore = icmp ult i32 %qbn, %nb32
  br i1 %qmore, label %q8_pf, label %q8_wmma
q8_pf:
  %qbn64 = zext i32 %qbn to i64
  %qbo   = mul nuw i64 %qbn64, 34
  %pqd   = getelementptr inbounds i8, ptr addrspace(1) %q8_row, i64 %qbo
  %qdh_p = load half, ptr addrspace(1) %pqd, align 2
  %pqq   = getelementptr inbounds i8, ptr addrspace(1) %pqd, i64 %q8_qs6
  %qq4_p = load <4 x i32>, ptr addrspace(1) %pqq, align 2
  %qk32  = shl nuw i64 %qbn64, 5
  %qxo   = add nuw i64 %qk32, %lx_c16_64
  %qpx0  = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %qxo
  %qpx1  = getelementptr inbounds half, ptr addrspace(1) %qpx0, i64 8
  %qxh0_p = load <8 x half>, ptr addrspace(1) %qpx0, align 16
  %qxh1_p = load <8 x half>, ptr addrspace(1) %qpx1, align 16
  br label %q8_wmma
q8_wmma:
  %qdh_n  = phi half       [ undef, %q8_loop ], [ %qdh_p, %q8_pf ]
  %qq4_n  = phi <4 x i32>  [ undef, %q8_loop ], [ %qq4_p, %q8_pf ]
  %qxh0_n = phi <8 x half> [ undef, %q8_loop ], [ %qxh0_p, %q8_pf ]
  %qxh1_n = phi <8 x half> [ undef, %q8_loop ], [ %qxh1_p, %q8_pf ]
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %qacc1 = call fastcc %ink_acc8_t @ink_wmma_k32_xor_step(i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1, i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, i1 %act_m0, i1 %act_m1, %ink_acc8_t %qacc)
  br i1 %qmore, label %q8_next, label %epilogue
q8_next:
  call void @ink_wg_bar_lds()
  br label %q8_loop

nv_pre:
  %_nw_p0  = shl nuw i64 %ld_sub64, 1
  %_npA_p0 = getelementptr inbounds i32, ptr addrspace(1) %nib_rA, i64 %_nw_p0
  %nwvA_p0 = load <2 x i32>, ptr addrspace(1) %_npA_p0, align 8
  %_upA_p0 = getelementptr inbounds i8, ptr addrspace(1) %ue_rA, i64 %ld_sub64
  %ubA_p0  = load i8, ptr addrspace(1) %_upA_p0, align 1
  %_npB_p0 = getelementptr inbounds i32, ptr addrspace(1) %nib_rB, i64 %_nw_p0
  %nwvB_p0 = load <2 x i32>, ptr addrspace(1) %_npB_p0, align 8
  %_upB_p0 = getelementptr inbounds i8, ptr addrspace(1) %ue_rB, i64 %ld_sub64
  %ubB_p0  = load i8, ptr addrspace(1) %_upB_p0, align 1
  %px_p0_0 = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %lx_c16_64
  %px_p0_1 = getelementptr inbounds half, ptr addrspace(1) %px_p0_0, i64 8
  %xh_p0_0 = load <8 x half>, ptr addrspace(1) %px_p0_0, align 16
  %xh_p0_1 = load <8 x half>, ptr addrspace(1) %px_p0_1, align 16
  br label %kloop

kloop:
  %blk  = phi i32 [0, %nv_pre], [%blkn, %kloop]
  %acc  = phi %ink_acc8_t [zeroinitializer, %nv_pre], [%acc2, %kloop]
  %nwvA = phi <2 x i32> [%nwvA_p0, %nv_pre], [%pf_nwA, %kloop]
  %ubA  = phi i8        [%ubA_p0,  %nv_pre], [%pf_ubA, %kloop]
  %nwvB = phi <2 x i32> [%nwvB_p0, %nv_pre], [%pf_nwB, %kloop]
  %ubB  = phi i8        [%ubB_p0,  %nv_pre], [%pf_ubB, %kloop]
  %xh0  = phi <8 x half> [%xh_p0_0, %nv_pre], [%xh0_nx, %kloop]
  %xh1  = phi <8 x half> [%xh_p0_1, %nv_pre], [%xh1_nx, %kloop]

  %nwA0 = extractelement <2 x i32> %nwvA, i32 0
  %nwA1 = extractelement <2 x i32> %nwvA, i32 1
  %nwB0 = extractelement <2 x i32> %nwvB, i32 0
  %nwB1 = extractelement <2 x i32> %nwvB, i32 1
  %uAi  = zext i8 %ubA to i32
  %uBi  = zext i8 %ubB to i32
  %swB0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwB0, i32 2079)
  %swB1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwB1, i32 2079)
  %swBu = call i32 @llvm.amdgcn.ds.swizzle(i32 %uBi,  i32 2079)
  %p0_w0 = select i1 %is_lo2, i32 %nwA0, i32 %swB0
  %p0_w1 = select i1 %is_lo2, i32 %nwA1, i32 %swB1
  %p0_u  = select i1 %is_lo2, i32 %uAi,  i32 %swBu
  call fastcc void @ink_nvfp4_deq16_xor(i32 %p0_w0, i32 %p0_w1, i32 %p0_u, i32 %r_deq, i32 %wc0, i32 %wc1)
  store <8 x half> %xh0, ptr addrspace(3) %lx_p0, align 16
  store <8 x half> %xh1, ptr addrspace(3) %lx_p1, align 16
  call void @ink_wg_bar_lds()

  %b64    = zext i32 %blk to i64
  %koff0  = shl nuw i64 %b64, 6
  %xoff1a = add nuw i64 %koff0, %lx_c16_64
  %xoff1  = add nuw i64 %xoff1a, 32
  %px1_0  = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %xoff1
  %px1_1  = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 8
  %xh1_0  = load <8 x half>, ptr addrspace(1) %px1_0, align 16
  %xh1_1  = load <8 x half>, ptr addrspace(1) %px1_1, align 16

  %blkn   = add nuw i32 %blk, 1
  %has_nx = icmp ult i32 %blkn, %nblk
  %blk_cl = select i1 %has_nx, i32 %blkn, i32 %nblkm1
  %bn64   = zext i32 %blk_cl to i64
  %_sn0   = shl nuw i64 %bn64, 2
  %_sni   = add nuw i64 %_sn0, %ld_sub64
  %_nwn   = shl nuw i64 %_sni, 1
  %_npAn  = getelementptr inbounds i32, ptr addrspace(1) %nib_rA, i64 %_nwn
  %pf_nwA = load <2 x i32>, ptr addrspace(1) %_npAn, align 8
  %_upAn  = getelementptr inbounds i8, ptr addrspace(1) %ue_rA, i64 %_sni
  %pf_ubA = load i8, ptr addrspace(1) %_upAn, align 1
  %_npBn  = getelementptr inbounds i32, ptr addrspace(1) %nib_rB, i64 %_nwn
  %pf_nwB = load <2 x i32>, ptr addrspace(1) %_npBn, align 8
  %_upBn  = getelementptr inbounds i8, ptr addrspace(1) %ue_rB, i64 %_sni
  %pf_ubB = load i8, ptr addrspace(1) %_upBn, align 1

  %acc1   = call fastcc %ink_acc8_t @ink_wmma_k32_xor_step(i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1, i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, i1 %act_m0, i1 %act_m1, %ink_acc8_t %acc)
  call void @ink_wg_bar_lds()

  %swA0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwA0, i32 2079)
  %swA1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwA1, i32 2079)
  %swAu = call i32 @llvm.amdgcn.ds.swizzle(i32 %uAi,  i32 2079)
  %p1_w0 = select i1 %is_lo2, i32 %swA0, i32 %nwB0
  %p1_w1 = select i1 %is_lo2, i32 %swA1, i32 %nwB1
  %p1_u  = select i1 %is_lo2, i32 %swAu, i32 %uBi
  call fastcc void @ink_nvfp4_deq16_xor(i32 %p1_w0, i32 %p1_w1, i32 %p1_u, i32 %r_deq, i32 %wc0, i32 %wc1)
  store <8 x half> %xh1_0, ptr addrspace(3) %lx_p0, align 16
  store <8 x half> %xh1_1, ptr addrspace(3) %lx_p1, align 16
  call void @ink_wg_bar_lds()

  %koff_n = shl nuw i64 %bn64, 6
  %xoff_n = add nuw i64 %koff_n, %lx_c16_64
  %pxn_0  = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %xoff_n
  %pxn_1  = getelementptr inbounds half, ptr addrspace(1) %pxn_0, i64 8
  %xh0_nx = load <8 x half>, ptr addrspace(1) %pxn_0, align 16
  %xh1_nx = load <8 x half>, ptr addrspace(1) %pxn_1, align 16

  %acc2   = call fastcc %ink_acc8_t @ink_wmma_k32_xor_step(i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1, i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, i1 %act_m0, i1 %act_m1, %ink_acc8_t %acc1)
  call void @ink_wg_bar_lds()
  br i1 %has_nx, label %kloop, label %epilogue

epilogue:
  %acc_f = phi %ink_acc8_t [ %acc2, %kloop ], [ %qacc1, %q8_wmma ]
  br i1 %act_m0, label %ep_go, label %done
ep_go:
  %es0  = insertelement <8 x float> undef, float %esc, i32 0
  %es8  = shufflevector <8 x float> %es0, <8 x float> undef, <8 x i32> zeroinitializer
  %ea0  = extractvalue %ink_acc8_t %acc_f, 0
  %eb0  = extractvalue %ink_acc8_t %acc_f, 1
  %ec0  = extractvalue %ink_acc8_t %acc_f, 2
  %ed0  = extractvalue %ink_acc8_t %acc_f, 3
  %ea1  = extractvalue %ink_acc8_t %acc_f, 4
  %eb1  = extractvalue %ink_acc8_t %acc_f, 5
  %ec1  = extractvalue %ink_acc8_t %acc_f, 6
  %ed1  = extractvalue %ink_acc8_t %acc_f, 7
  %oa0  = fmul <8 x float> %ea0, %es8
  %ob0  = fmul <8 x float> %eb0, %es8
  %oc0  = fmul <8 x float> %ec0, %es8
  %od0  = fmul <8 x float> %ed0, %es8
  %oa1  = fmul <8 x float> %ea1, %es8
  %ob1  = fmul <8 x float> %eb1, %es8
  %oc1  = fmul <8 x float> %ec1, %es8
  %od1  = fmul <8 x float> %ed1, %es8
  br i1 %is_fu, label %ep_fu, label %ep_nm

ep_fu:
  call void @ink_wg_bar_lds()
  %fn_w0 = shl nuw i32 %wave_n, 5
  %fn_a  = add nuw i32 %fn_w0, %col
  %fg_a  = add nuw i32 %row0, %fn_a
  %elds_g = getelementptr inbounds [256 x <4 x float>], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %tid
  %tid_u  = add nuw i32 %tid, 256
  %elds_u = getelementptr inbounds [256 x <4 x float>], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %tid_u
  %t4_f   = shl nuw i32 %tid, 2
  %tu4_f  = shl nuw i32 %tid_u, 2
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %fu_c
fu_c:
  %fc   = phi i32 [ 0, %ep_fu ], [ %fc_n, %fu_cn ]
  %fm1  = icmp uge i32 %fc, 2
  %fsk  = and i1 %fm1, %act_m1
  %fgo_m = select i1 %fm1, i1 %fsk, i1 true
  %fb_i = and i32 %fc, 1
  %f16  = shl nuw i32 %fb_i, 4
  %fgc  = add nuw i32 %fg_a, %f16
  %fokn = icmp ult i32 %fgc, %halfN
  %fok  = and i1 %fgo_m, %fokn
  br i1 %fok, label %fu_do, label %fu_cn
fu_do:
  %fc1 = icmp eq i32 %fc, 1
  %fg1 = select i1 %fc1, <8 x float> %ob0, <8 x float> %oa0
  %fu1 = select i1 %fc1, <8 x float> %od0, <8 x float> %oc0
  %fc2 = icmp eq i32 %fc, 2
  %fg2 = select i1 %fc2, <8 x float> %oa1, <8 x float> %fg1
  %fu2 = select i1 %fc2, <8 x float> %oc1, <8 x float> %fu1
  %fc3 = icmp eq i32 %fc, 3
  %fgg = select i1 %fc3, <8 x float> %ob1, <8 x float> %fg2
  %fuu = select i1 %fc3, <8 x float> %od1, <8 x float> %fu2
  %fmb = select i1 %fm1, i32 %m_base1, i32 %m_base0
  %frm = add nuw i32 %fmb, %half
  %fg6 = zext i32 %fgc to i64
  %fg_lo = shufflevector <8 x float> %fgg, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %fg_hi = shufflevector <8 x float> %fgg, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %fu_lo = shufflevector <8 x float> %fuu, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %fu_hi = shufflevector <8 x float> %fuu, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  br label %fu_p
fu_p:
  %fp  = phi i32 [ 0, %fu_do ], [ 1, %fu_pn ]
  %fp1 = icmp ne i32 %fp, 0
  %g4p = select i1 %fp1, <4 x float> %fg_hi, <4 x float> %fg_lo
  %u4p = select i1 %fp1, <4 x float> %fu_hi, <4 x float> %fu_lo
  store <4 x float> %g4p, ptr addrspace(3) %elds_g, align 16
  store <4 x float> %u4p, ptr addrspace(3) %elds_u, align 16
  %fp4 = shl nuw i32 %fp, 2
  br label %fu_i
fu_i:
  %fi  = phi i32 [ 0, %fu_p ], [ %fi_n, %fu_in ]
  %fi8 = add nuw i32 %fp4, %fi
  %fi2 = shl nuw i32 %fi8, 1
  %fmm = add nuw i32 %frm, %fi2
  %fmk = icmp ult i32 %fmm, %cnt
  br i1 %fmk, label %fu_wr, label %fu_in
fu_wr:
  %lgi = add nuw i32 %t4_f, %fi
  %lui = add nuw i32 %tu4_f, %fi
  %pgi = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lgi
  %pui = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lui
  %gv  = load float, ptr addrspace(3) %pgi, align 4
  %uv  = load float, ptr addrspace(3) %pui, align 4
  %fm6 = zext i32 %fmm to i64
  %poi = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %fm6
  %oid = load i32, ptr addrspace(1) %poi, align 4
  %g4  = fmul float %gv, 0.25
  %tg  = call float @ink_tanh_f32(float %g4)
  %sg  = call float @sigmoid_f32(float %gv)
  %u25 = fmul float %uv, 0x3FA47AE140000000
  %tu  = call float @ink_tanh_f32(float %u25)
  %t1  = fmul float %tg, 4.0
  %t2  = fmul float %t1, %sg
  %t3  = fmul float %tu, 25.0
  %act = fmul float %t2, %t3
  %ah  = fptrunc float %act to half
  %o64 = zext i32 %oid to i64
  %ob  = mul nuw i64 %o64, %hN64
  %oo  = add nuw i64 %ob, %fg6
  %po  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oo
  store half %ah, ptr addrspace(1) %po, align 2
  br label %fu_in
fu_in:
  %fi_n = add nuw i32 %fi, 1
  %cfi  = icmp ult i32 %fi_n, 4
  br i1 %cfi, label %fu_i, label %fu_pn, !llvm.loop !0
fu_pn:
  br i1 %fp1, label %fu_cn, label %fu_p, !llvm.loop !0
fu_cn:
  %fc_n = add nuw i32 %fc, 1
  %cfc  = icmp ult i32 %fc_n, 4
  br i1 %cfc, label %fu_c, label %done, !llvm.loop !0

ep_nm:
  call void @ink_wg_bar_lds()
  %elds_v = getelementptr inbounds [256 x <8 x float>], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %tid
  %t8_n   = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %nm_c
nm_c:
  %nc  = phi i32 [ 0, %ep_nm ], [ %nc_n, %nm_cn ]
  %nm1 = icmp uge i32 %nc, 4
  %nsk = and i1 %nm1, %act_m1
  %ngo = select i1 %nm1, i1 %nsk, i1 true
  %ns  = and i32 %nc, 3
  %ns16 = shl nuw i32 %ns, 4
  %lrc = add nuw i32 %lr_a, %ns16
  %rgc = add nuw i32 %row0, %lrc
  %rokn = icmp ult i32 %rgc, %N
  %nok = and i1 %ngo, %rokn
  br i1 %nok, label %nm_do, label %nm_cn
nm_do:
  %n1 = icmp eq i32 %nc, 1
  %v1 = select i1 %n1, <8 x float> %ob0, <8 x float> %oa0
  %n2 = icmp eq i32 %nc, 2
  %v2 = select i1 %n2, <8 x float> %oc0, <8 x float> %v1
  %n3 = icmp eq i32 %nc, 3
  %v3 = select i1 %n3, <8 x float> %od0, <8 x float> %v2
  %n4 = icmp eq i32 %nc, 4
  %v4 = select i1 %n4, <8 x float> %oa1, <8 x float> %v3
  %n5 = icmp eq i32 %nc, 5
  %v5 = select i1 %n5, <8 x float> %ob1, <8 x float> %v4
  %n6 = icmp eq i32 %nc, 6
  %v6 = select i1 %n6, <8 x float> %oc1, <8 x float> %v5
  %n7 = icmp eq i32 %nc, 7
  %nv = select i1 %n7, <8 x float> %od1, <8 x float> %v6
  store <8 x float> %nv, ptr addrspace(3) %elds_v, align 16
  %nmb = select i1 %nm1, i32 %m_base1, i32 %m_base0
  %nrm = add nuw i32 %nmb, %half
  %rg6 = zext i32 %rgc to i64
  br label %nm_i
nm_i:
  %ni  = phi i32 [ 0, %nm_do ], [ %ni_n, %nm_in ]
  %ni2 = shl nuw i32 %ni, 1
  %nmm = add nuw i32 %nrm, %ni2
  %nmk = icmp ult i32 %nmm, %cnt
  br i1 %nmk, label %nm_wr, label %nm_in
nm_wr:
  %lvi = add nuw i32 %t8_n, %ni
  %pvi = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lvi
  %nvv = load float, ptr addrspace(3) %pvi, align 4
  %nm6 = zext i32 %nmm to i64
  %pni = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %nm6
  %noi = load i32, ptr addrspace(1) %pni, align 4
  %nvh = fptrunc float %nvv to half
  %n64 = zext i32 %noi to i64
  %nob = mul nuw i64 %n64, %N64
  %noo = add nuw i64 %nob, %rg6
  %npo = getelementptr inbounds half, ptr addrspace(1) %out, i64 %noo
  store half %nvh, ptr addrspace(1) %npo, align 2
  br label %nm_in
nm_in:
  %ni_n = add nuw i32 %ni, 1
  %cni  = icmp ult i32 %ni_n, 8
  br i1 %cni, label %nm_i, label %nm_cn, !llvm.loop !0
nm_cn:
  %nc_n = add nuw i32 %nc, 1
  %cnc  = icmp ult i32 %nc_n, 8
  br i1 %cnc, label %nm_c, label %done, !llvm.loop !0
done:
  ret void
}
; === Wave 2M: Concurrent Full-Group (cnt>112, ~175 VGPRs, pure VALU) NVFP4 MoE ===

define internal fastcc <8 x i32> @ink_ld_oid8(ptr addrspace(1) %grp_out_g, i32 %m_base, i32 %half, i32 %cnt) alwaysinline {
  %rm0 = add nuw i32 %m_base, %half
  %cm1 = sub nuw i32 %cnt, 1
  %m_0  = add nuw i32 %rm0, 0
  %ok_0 = icmp ult i32 %m_0, %cnt
  %mc_0 = select i1 %ok_0, i32 %m_0, i32 %cm1
  %m64_0 = zext i32 %mc_0 to i64
  %p_0  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_0
  %id_0 = load i32, ptr addrspace(1) %p_0, align 4
  %v_0  = insertelement <8 x i32> undef, i32 %id_0, i32 0
  %m_1  = add nuw i32 %rm0, 2
  %ok_1 = icmp ult i32 %m_1, %cnt
  %mc_1 = select i1 %ok_1, i32 %m_1, i32 %cm1
  %m64_1 = zext i32 %mc_1 to i64
  %p_1  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_1
  %id_1 = load i32, ptr addrspace(1) %p_1, align 4
  %v_1  = insertelement <8 x i32> %v_0, i32 %id_1, i32 1
  %m_2  = add nuw i32 %rm0, 4
  %ok_2 = icmp ult i32 %m_2, %cnt
  %mc_2 = select i1 %ok_2, i32 %m_2, i32 %cm1
  %m64_2 = zext i32 %mc_2 to i64
  %p_2  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_2
  %id_2 = load i32, ptr addrspace(1) %p_2, align 4
  %v_2  = insertelement <8 x i32> %v_1, i32 %id_2, i32 2
  %m_3  = add nuw i32 %rm0, 6
  %ok_3 = icmp ult i32 %m_3, %cnt
  %mc_3 = select i1 %ok_3, i32 %m_3, i32 %cm1
  %m64_3 = zext i32 %mc_3 to i64
  %p_3  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_3
  %id_3 = load i32, ptr addrspace(1) %p_3, align 4
  %v_3  = insertelement <8 x i32> %v_2, i32 %id_3, i32 3
  %m_4  = add nuw i32 %rm0, 8
  %ok_4 = icmp ult i32 %m_4, %cnt
  %mc_4 = select i1 %ok_4, i32 %m_4, i32 %cm1
  %m64_4 = zext i32 %mc_4 to i64
  %p_4  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_4
  %id_4 = load i32, ptr addrspace(1) %p_4, align 4
  %v_4  = insertelement <8 x i32> %v_3, i32 %id_4, i32 4
  %m_5  = add nuw i32 %rm0, 10
  %ok_5 = icmp ult i32 %m_5, %cnt
  %mc_5 = select i1 %ok_5, i32 %m_5, i32 %cm1
  %m64_5 = zext i32 %mc_5 to i64
  %p_5  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_5
  %id_5 = load i32, ptr addrspace(1) %p_5, align 4
  %v_5  = insertelement <8 x i32> %v_4, i32 %id_5, i32 5
  %m_6  = add nuw i32 %rm0, 12
  %ok_6 = icmp ult i32 %m_6, %cnt
  %mc_6 = select i1 %ok_6, i32 %m_6, i32 %cm1
  %m64_6 = zext i32 %mc_6 to i64
  %p_6  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_6
  %id_6 = load i32, ptr addrspace(1) %p_6, align 4
  %v_6  = insertelement <8 x i32> %v_5, i32 %id_6, i32 6
  %m_7  = add nuw i32 %rm0, 14
  %ok_7 = icmp ult i32 %m_7, %cnt
  %mc_7 = select i1 %ok_7, i32 %m_7, i32 %cm1
  %m64_7 = zext i32 %mc_7 to i64
  %p_7  = getelementptr inbounds i32, ptr addrspace(1) %grp_out_g, i64 %m64_7
  %id_7 = load i32, ptr addrspace(1) %p_7, align 4
  %v_7  = insertelement <8 x i32> %v_6, i32 %id_7, i32 7
  ret <8 x i32> %v_7
}

define internal fastcc void @ink_st_tile_oid8(
    <8 x float> %v, <8 x i32> %oids, ptr addrspace(1) %out,
    i32 %m_base, i32 %half, i32 %cnt, i64 %N64, i64 %row64) alwaysinline {
entry:
  %rm0 = add nuw i32 %m_base, %half
  br label %sloop
sloop:
  %i = phi i32 [0, %entry], [%in, %snext]
  %i2 = shl nuw i32 %i, 1
  %m  = add nuw i32 %rm0, %i2
  %ok = icmp ult i32 %m, %cnt
  br i1 %ok, label %do_st, label %snext
do_st:
  %oid = extractelement <8 x i32> %oids, i32 %i
  %o64 = zext i32 %oid to i64
  %ob  = mul nuw i64 %o64, %N64
  %oi  = add nuw i64 %ob, %row64
  %val = extractelement <8 x float> %v, i32 %i
  %vh  = fptrunc float %val to half
  %po  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oi
  store half %vh, ptr addrspace(1) %po, align 2
  br label %snext
snext:
  %in = add nuw i32 %i, 1
  %cc = icmp ult i32 %in, 8
  br i1 %cc, label %sloop, label %sret
sret:
  ret void
}

define internal fastcc void @ink_st_situ_oid8(
    <8 x float> %vg, <8 x float> %vu, <8 x i32> %oids, ptr addrspace(1) %out,
    i32 %m_base, i32 %half, i32 %cnt, i64 %hN64, i64 %row64) alwaysinline {
entry:
  %rm0 = add nuw i32 %m_base, %half
  br label %lp
lp:
  %i  = phi i32 [0, %entry], [%in, %nx]
  %i2 = shl nuw i32 %i, 1
  %m  = add nuw i32 %rm0, %i2
  %ok = icmp ult i32 %m, %cnt
  br i1 %ok, label %do, label %nx
do:
  %g   = extractelement <8 x float> %vg, i32 %i
  %u   = extractelement <8 x float> %vu, i32 %i
  %g4  = fmul float %g, 0.25
  %tg  = call float @ink_tanh_f32(float %g4)
  %sg  = call float @sigmoid_f32(float %g)
  %u25 = fmul float %u, 0x3FA47AE140000000
  %tu  = call float @ink_tanh_f32(float %u25)
  %t1  = fmul float %tg, 4.0
  %t2  = fmul float %t1, %sg
  %t3  = fmul float %tu, 25.0
  %act = fmul float %t2, %t3
  %ah  = fptrunc float %act to half
  %oi  = extractelement <8 x i32> %oids, i32 %i
  %o64 = zext i32 %oi to i64
  %ob  = mul nuw i64 %o64, %hN64
  %oo  = add nuw i64 %ob, %row64
  %po  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oo
  store half %ah, ptr addrspace(1) %po, align 2
  br label %nx
nx:
  %in = add nuw i32 %i, 1
  %cc = icmp ult i32 %in, 8
  br i1 %cc, label %lp, label %ret
ret:
  ret void
}

define amdgpu_kernel void @ink_moe_nvfp4_full_w32(
    ptr addrspace(1) noalias readonly %nibbles, ptr addrspace(1) noalias readonly %ue4m3, ptr addrspace(1) noalias readonly %exp_sc, ptr addrspace(1) noalias readonly %grp_exp, ptr addrspace(1) noalias readonly %grp_cnt, ptr addrspace(1) noalias readonly %grp_tok, ptr addrspace(1) noalias readonly %grp_out, ptr addrspace(1) noalias readonly %grp_total, ptr addrspace(1) noalias readonly %x_f16, ptr addrspace(1) noalias readonly %_unused_sc, ptr addrspace(1) noalias %out, i32 %N, i32 %K, i32 %x_is_per_exp) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %_t1  = add nuw i32 %N, 127
  %n_wg = lshr i32 %_t1, 7
  %g    = udiv i32 %wg, %n_wg
  %nw   = urem i32 %wg, %n_wg
  %is_fu = icmp eq i32 %x_is_per_exp, 2
  %halfN = lshr i32 %N, 1
  %row0_128 = shl nuw i32 %nw, 7
  %row0_64  = shl nuw i32 %nw, 6
  %row0 = select i1 %is_fu, i32 %row0_64, i32 %row0_128
  %gtot = load i32, ptr addrspace(1) %grp_total, align 4
  %ok_g = icmp ult i32 %g, %gtot
  %rlim = select i1 %is_fu, i32 %halfN, i32 %N
  %ok_r = icmp ult i32 %row0, %rlim
  %ok   = and i1 %ok_g, %ok_r
  br i1 %ok, label %work, label %done

work:
  %g64   = zext i32 %g to i64
  %N64   = zext i32 %N to i64
  %hN64  = zext i32 %halfN to i64
  %K64   = zext i32 %K to i64
  %nblk  = lshr i32 %K, 6
  %nblkm1 = sub nuw i32 %nblk, 1
  %_pe   = getelementptr inbounds i32, ptr addrspace(1) %grp_exp, i64 %g64
  %eid   = load i32, ptr addrspace(1) %_pe, align 4
  %eid64 = zext i32 %eid to i64
  %_pc   = getelementptr inbounds i32, ptr addrspace(1) %grp_cnt, i64 %g64
  %cnt   = load i32, ptr addrspace(1) %_pc, align 4
  %is_f  = icmp ugt i32 %cnt, 112
  br i1 %is_f, label %work_go, label %done
work_go:
  %_ps   = getelementptr inbounds float, ptr addrspace(1) %exp_sc, i64 %eid64
  %esc   = load float, ptr addrspace(1) %_ps, align 4
  %ld_rA   = lshr i32 %tid, 2 ; 0..63
  %ld_rB   = add nuw i32 %ld_rA, 64 ; 64..127
  %ld_sub  = and i32 %tid, 3
  %ld_sub64 = zext i32 %ld_sub to i64
  %is_lo2  = icmp ult i32 %ld_sub, 2
  %sub_m2  = and i32 %ld_sub, 1
  %r_deq   = select i1 %is_lo2, i32 %ld_rA, i32 %ld_rB
  %r_ds    = lshr i32 %r_deq, 1
  %w_sw    = and i32 %r_ds, 3
  %c_b0    = shl nuw i32 %sub_m2, 1
  %c_b1    = or i32 %c_b0, 1
  %wc0     = xor i32 %c_b0, %w_sw
  %wc1     = xor i32 %c_b1, %w_sw
  %Nm1     = sub nuw i32 %N, 1
  ; For pe==2 (ZERO-LDS register-fused SiTU!):
  ;   rA (0..63):  0..31 = Gate(row0 + 0..31),  32..63 = Up(row0 + 0..31)   -> wave_n=0 gets Gate in a,b & Up in c,d!
  ;   rB (64..127): 0..31 = Gate(row0 + 32..63), 32..63 = Up(row0 + 32..63) -> wave_n=1 gets Gate in a,b & Up in c,d!
  %ra_in32 = and i32 %ld_rA, 31
  %ra_isup = icmp uge i32 %ld_rA, 32
  %rA_fg   = add nuw i32 %row0, %ra_in32
  %rA_fu   = add nuw i32 %rA_fg, %halfN
  %rA_f    = select i1 %ra_isup, i32 %rA_fu, i32 %rA_fg
  %rB_fg   = add nuw i32 %rA_fg, 32
  %rB_fu   = add nuw i32 %rB_fg, %halfN
  %rB_f    = select i1 %ra_isup, i32 %rB_fu, i32 %rB_fg
  %rA_nm   = add nuw i32 %row0, %ld_rA
  %rB_nm   = add nuw i32 %row0, %ld_rB
  %rA_raw  = select i1 %is_fu, i32 %rA_f, i32 %rA_nm
  %rB_raw  = select i1 %is_fu, i32 %rB_f, i32 %rB_nm
  %rA_ok   = icmp ult i32 %rA_raw, %N
  %rB_ok   = icmp ult i32 %rB_raw, %N
  %rA_cl   = select i1 %rA_ok, i32 %rA_raw, i32 %Nm1
  %rB_cl   = select i1 %rB_ok, i32 %rB_raw, i32 %Nm1
  %rA64    = zext i32 %rA_cl to i64
  %rB64    = zext i32 %rB_cl to i64
  %_gr0    = mul nuw i64 %eid64, %N64
  %g_rowA  = add nuw i64 %_gr0, %rA64
  %g_rowB  = add nuw i64 %_gr0, %rB64
  %_kh     = lshr i64 %K64, 1
  %_noA    = mul nuw i64 %g_rowA, %_kh
  %_noB    = mul nuw i64 %g_rowB, %_kh
  %nib_rA  = getelementptr inbounds i8, ptr addrspace(1) %nibbles, i64 %_noA
  %nib_rB  = getelementptr inbounds i8, ptr addrspace(1) %nibbles, i64 %_noB
  %_kq     = lshr i64 %K64, 4
  %_uoA    = mul nuw i64 %g_rowA, %_kq
  %_uoB    = mul nuw i64 %g_rowB, %_kq
  %ue_rA   = getelementptr inbounds i8, ptr addrspace(1) %ue4m3, i64 %_uoA
  %ue_rB   = getelementptr inbounds i8, ptr addrspace(1) %ue4m3, i64 %_uoB

  %per_e   = icmp eq i32 %x_is_per_exp, 1
  %x_src   = select i1 %per_e, ptr addrspace(1) %grp_out, ptr addrspace(1) %grp_tok
  %g64_sh  = shl nuw i64 %g64, 7
  %_pt0    = getelementptr inbounds i32, ptr addrspace(1) %x_src, i64 %g64_sh
  %grp_out_g = getelementptr inbounds i32, ptr addrspace(1) %grp_out, i64 %g64_sh
  %t0_def  = load i32, ptr addrspace(1) %_pt0, align 4
  %lx_m    = lshr i32 %tid, 1
  %lx_h    = and i32 %tid, 1
  %lx_ok   = icmp ult i32 %lx_m, %cnt
  %lx_m64  = zext i32 %lx_m to i64
  %_ptx    = getelementptr inbounds i32, ptr addrspace(1) %_pt0, i64 %lx_m64
  %tx_raw  = load i32, ptr addrspace(1) %_ptx, align 4
  %tx      = select i1 %lx_ok, i32 %tx_raw, i32 %t0_def
  %tx64    = zext i32 %tx to i64
  %_xo     = mul nuw i64 %tx64, %K64
  %lx_row  = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %_xo
  %lx_c16  = shl nuw i32 %lx_h, 4
  %lx_c16_64 = zext i32 %lx_c16 to i64
  %lxm_s   = lshr i32 %lx_m, 1
  %x_sw    = and i32 %lxm_s, 3
  %xc_b0   = shl nuw i32 %lx_h, 1
  %xc_b1   = or i32 %xc_b0, 1
  %xc0     = xor i32 %xc_b0, %x_sw
  %xc1     = xor i32 %xc_b1, %x_sw
  %lx_p0   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %lx_m, i32 %xc0
  %lx_p1   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %lx_m, i32 %xc1

  %wave_n  = and i32 %wave, 1
  %wave_m  = lshr i32 %wave, 1
  %wn_r0   = shl nuw i32 %wave_n, 6
  %m_base0 = shl nuw i32 %wave_m, 5
  %m_base1 = add nuw i32 %m_base0, 16
  %act_m0  = icmp ult i32 %m_base0, %cnt
  %act_m1  = icmp ult i32 %m_base1, %cnt
  %lr_a    = add nuw i32 %wn_r0, %col
  %lr_b    = add nuw i32 %lr_a, 16
  %lr_c    = add nuw i32 %lr_a, 32
  %lr_d    = add nuw i32 %lr_a, 48
  %xm_0    = add nuw i32 %m_base0, %col
  %xm_1    = add nuw i32 %m_base1, %col
  %col_s   = lshr i32 %col, 1
  %c_sw    = and i32 %col_s, 3
  %rc0     = xor i32 0, %c_sw
  %rc1     = xor i32 1, %c_sw
  %rc2     = xor i32 2, %c_sw
  %rc3     = xor i32 3, %c_sw

  %lw_p0   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r_deq, i32 %wc0
  %lw_p1   = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r_deq, i32 %wc1
  %_nw_p0  = shl nuw i64 %ld_sub64, 1
  %_npA_p0 = getelementptr inbounds i32, ptr addrspace(1) %nib_rA, i64 %_nw_p0
  %nwvA_p0 = load <2 x i32>, ptr addrspace(1) %_npA_p0, align 8
  %_upA_p0 = getelementptr inbounds i8, ptr addrspace(1) %ue_rA, i64 %ld_sub64
  %ubA_p0  = load i8, ptr addrspace(1) %_upA_p0, align 1
  %_npB_p0 = getelementptr inbounds i32, ptr addrspace(1) %nib_rB, i64 %_nw_p0
  %nwvB_p0 = load <2 x i32>, ptr addrspace(1) %_npB_p0, align 8
  %_upB_p0 = getelementptr inbounds i8, ptr addrspace(1) %ue_rB, i64 %ld_sub64
  %ubB_p0  = load i8, ptr addrspace(1) %_upB_p0, align 1
  %px_p0_0 = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %lx_c16_64
  %px_p0_1 = getelementptr inbounds half, ptr addrspace(1) %px_p0_0, i64 8
  %xh_p0_0 = load <8 x half>, ptr addrspace(1) %px_p0_0, align 16
  %xh_p0_1 = load <8 x half>, ptr addrspace(1) %px_p0_1, align 16
  %nwA0_i  = extractelement <2 x i32> %nwvA_p0, i32 0
  %nwA1_i  = extractelement <2 x i32> %nwvA_p0, i32 1
  %nwB0_i  = extractelement <2 x i32> %nwvB_p0, i32 0
  %nwB1_i  = extractelement <2 x i32> %nwvB_p0, i32 1
  %uAi_i   = zext i8 %ubA_p0 to i32
  %uBi_i   = zext i8 %ubB_p0 to i32
  %swB0_i  = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwB0_i, i32 2079)
  %swB1_i  = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwB1_i, i32 2079)
  %swBu_i  = call i32 @llvm.amdgcn.ds.swizzle(i32 %uBi_i,  i32 2079)
  %p0w0_i  = select i1 %is_lo2, i32 %nwA0_i, i32 %swB0_i
  %p0w1_i  = select i1 %is_lo2, i32 %nwA1_i, i32 %swB1_i
  %p0u_i   = select i1 %is_lo2, i32 %uAi_i,  i32 %swBu_i
  %dq0_i   = call fastcc %h8x2_t @ink_nvfp4_deq16_regs(i32 %p0w0_i, i32 %p0w1_i, i32 %p0u_i)
  %w0lo_i  = extractvalue %h8x2_t %dq0_i, 0
  %w0hi_i  = extractvalue %h8x2_t %dq0_i, 1
  br label %kloop

kloop:
  %blk   = phi i32 [0, %work_go], [%blkn, %kloop]
  %acc   = phi %ink_acc8_t [zeroinitializer, %work_go], [%acc2, %kloop]
  %nwA0  = phi i32 [%nwA0_i, %work_go], [%nwA0_n, %kloop]
  %nwA1  = phi i32 [%nwA1_i, %work_go], [%nwA1_n, %kloop]
  %uAi   = phi i32 [%uAi_i,  %work_go], [%uAi_n,  %kloop]
  %nwB0  = phi i32 [%nwB0_i, %work_go], [%nwB0_n, %kloop]
  %nwB1  = phi i32 [%nwB1_i, %work_go], [%nwB1_n, %kloop]
  %uBi   = phi i32 [%uBi_i,  %work_go], [%uBi_n,  %kloop]
  %w0lo  = phi <8 x half> [%w0lo_i, %work_go], [%w0lo_n, %kloop]
  %w0hi  = phi <8 x half> [%w0hi_i, %work_go], [%w0hi_n, %kloop]
  %xh0   = phi <8 x half> [%xh_p0_0, %work_go], [%xh0_nx, %kloop]
  %xh1   = phi <8 x half> [%xh_p0_1, %work_go], [%xh1_nx, %kloop]

  ; ZERO VALU between barriers! Pure 4 x ds_store_b128 for K=0..31!
  store <8 x half> %w0lo, ptr addrspace(3) %lw_p0, align 16
  store <8 x half> %w0hi, ptr addrspace(3) %lw_p1, align 16
  store <8 x half> %xh0,  ptr addrspace(3) %lx_p0, align 16
  store <8 x half> %xh1,  ptr addrspace(3) %lx_p1, align 16
  call void @ink_wg_bar_lds()

  %b64    = zext i32 %blk to i64
  %koff0  = shl nuw i64 %b64, 6
  %xoff1a = add nuw i64 %koff0, %lx_c16_64
  %xoff1  = add nuw i64 %xoff1a, 32
  %px1_0  = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %xoff1
  %px1_1  = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 8
  %xh1_0  = load <8 x half>, ptr addrspace(1) %px1_0, align 16
  %xh1_1  = load <8 x half>, ptr addrspace(1) %px1_1, align 16

  %blkn   = add nuw i32 %blk, 1
  %has_nx = icmp ult i32 %blkn, %nblk
  %blk_cl = select i1 %has_nx, i32 %blkn, i32 %nblkm1
  %bn64   = zext i32 %blk_cl to i64
  %_sn0   = shl nuw i64 %bn64, 2
  %_sni   = add nuw i64 %_sn0, %ld_sub64
  %_nwn   = shl nuw i64 %_sni, 1
  %_npAn  = getelementptr inbounds i32, ptr addrspace(1) %nib_rA, i64 %_nwn
  %pf_nwA = load <2 x i32>, ptr addrspace(1) %_npAn, align 8
  %_upAn  = getelementptr inbounds i8, ptr addrspace(1) %ue_rA, i64 %_sni
  %pf_ubA = load i8, ptr addrspace(1) %_upAn, align 1
  %_npBn  = getelementptr inbounds i32, ptr addrspace(1) %nib_rB, i64 %_nwn
  %pf_nwB = load <2 x i32>, ptr addrspace(1) %_npBn, align 8
  %_upBn  = getelementptr inbounds i8, ptr addrspace(1) %ue_rB, i64 %_sni
  %pf_ubB = load i8, ptr addrspace(1) %_upBn, align 1

  %acc1   = call fastcc %ink_acc8_t @ink_wmma_k32_xor_full(i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1, i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, %ink_acc8_t %acc)
  ; Dequant K=32..63 BEFORE barrier #2 (overlapped with xh1_0/1 DRAM loads & tail of K=0..31 WMMAs!)
  %swA0   = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwA0, i32 2079)
  %swA1   = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwA1, i32 2079)
  %swAu   = call i32 @llvm.amdgcn.ds.swizzle(i32 %uAi,  i32 2079)
  %p1_w0  = select i1 %is_lo2, i32 %swA0, i32 %nwB0
  %p1_w1  = select i1 %is_lo2, i32 %swA1, i32 %nwB1
  %p1_u   = select i1 %is_lo2, i32 %swAu, i32 %uBi
  %dq1    = call fastcc %h8x2_t @ink_nvfp4_deq16_regs(i32 %p1_w0, i32 %p1_w1, i32 %p1_u)
  %w1lo   = extractvalue %h8x2_t %dq1, 0
  %w1hi   = extractvalue %h8x2_t %dq1, 1
  call void @ink_wg_bar_lds()

  ; ZERO VALU between barriers! Pure 4 x ds_store_b128 for K=32..63!
  store <8 x half> %w1lo,  ptr addrspace(3) %lw_p0, align 16
  store <8 x half> %w1hi,  ptr addrspace(3) %lw_p1, align 16
  store <8 x half> %xh1_0, ptr addrspace(3) %lx_p0, align 16
  store <8 x half> %xh1_1, ptr addrspace(3) %lx_p1, align 16
  call void @ink_wg_bar_lds()

  %koff_n = shl nuw i64 %bn64, 6
  %xoff_n = add nuw i64 %koff_n, %lx_c16_64
  %pxn_0  = getelementptr inbounds half, ptr addrspace(1) %lx_row, i64 %xoff_n
  %pxn_1  = getelementptr inbounds half, ptr addrspace(1) %pxn_0, i64 8
  %xh0_nx = load <8 x half>, ptr addrspace(1) %pxn_0, align 16
  %xh1_nx = load <8 x half>, ptr addrspace(1) %pxn_1, align 16

  %acc2   = call fastcc %ink_acc8_t @ink_wmma_k32_xor_full(i32 %lr_a, i32 %lr_b, i32 %lr_c, i32 %lr_d, i32 %xm_0, i32 %xm_1, i32 %rc0, i32 %rc1, i32 %rc2, i32 %rc3, %ink_acc8_t %acc1)
  ; Dequant NEXT blk's K=0..31 BEFORE barrier #4 (overlapped with xh0_nx/xh1_nx DRAM loads — NO vmcnt(0) stall!)
  %nwA0_n = extractelement <2 x i32> %pf_nwA, i32 0
  %nwA1_n = extractelement <2 x i32> %pf_nwA, i32 1
  %nwB0_n = extractelement <2 x i32> %pf_nwB, i32 0
  %nwB1_n = extractelement <2 x i32> %pf_nwB, i32 1
  %uAi_n  = zext i8 %pf_ubA to i32
  %uBi_n  = zext i8 %pf_ubB to i32
  %swB0_n = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwB0_n, i32 2079)
  %swB1_n = call i32 @llvm.amdgcn.ds.swizzle(i32 %nwB1_n, i32 2079)
  %swBu_n = call i32 @llvm.amdgcn.ds.swizzle(i32 %uBi_n,  i32 2079)
  %p0w0_n = select i1 %is_lo2, i32 %nwA0_n, i32 %swB0_n
  %p0w1_n = select i1 %is_lo2, i32 %nwA1_n, i32 %swB1_n
  %p0u_n  = select i1 %is_lo2, i32 %uAi_n,  i32 %swBu_n
  %dq0_n  = call fastcc %h8x2_t @ink_nvfp4_deq16_regs(i32 %p0w0_n, i32 %p0w1_n, i32 %p0u_n)
  %w0lo_n = extractvalue %h8x2_t %dq0_n, 0
  %w0hi_n = extractvalue %h8x2_t %dq0_n, 1
  call void @ink_wg_bar_lds()
  br i1 %has_nx, label %kloop, label %epilogue

epilogue:
  br i1 %act_m0, label %ep_go, label %done
ep_go:
  %oids0 = call fastcc <8 x i32> @ink_ld_oid8(ptr addrspace(1) %grp_out_g, i32 %m_base0, i32 %half, i32 %cnt)
  %oids1 = call fastcc <8 x i32> @ink_ld_oid8(ptr addrspace(1) %grp_out_g, i32 %m_base1, i32 %half, i32 %cnt)
  %es0  = insertelement <8 x float> undef, float %esc, i32 0
  %es8  = shufflevector <8 x float> %es0, <8 x float> undef, <8 x i32> zeroinitializer
  %ea0  = extractvalue %ink_acc8_t %acc2, 0
  %eb0  = extractvalue %ink_acc8_t %acc2, 1
  %ec0  = extractvalue %ink_acc8_t %acc2, 2
  %ed0  = extractvalue %ink_acc8_t %acc2, 3
  %ea1  = extractvalue %ink_acc8_t %acc2, 4
  %eb1  = extractvalue %ink_acc8_t %acc2, 5
  %ec1  = extractvalue %ink_acc8_t %acc2, 6
  %ed1  = extractvalue %ink_acc8_t %acc2, 7
  %oa0  = fmul <8 x float> %ea0, %es8
  %ob0  = fmul <8 x float> %eb0, %es8
  %oc0  = fmul <8 x float> %ec0, %es8
  %od0  = fmul <8 x float> %ed0, %es8
  %oa1  = fmul <8 x float> %ea1, %es8
  %ob1  = fmul <8 x float> %eb1, %es8
  %oc1  = fmul <8 x float> %ec1, %es8
  %od1  = fmul <8 x float> %ed1, %es8
  br i1 %is_fu, label %ep_fu, label %ep_nm

ep_fu:
  call void @wg_barrier()
  %fn_w0 = shl nuw i32 %wave_n, 5
  %fn_a  = add nuw i32 %fn_w0, %col
  %fg_a  = add nuw i32 %row0, %fn_a
  %elds_o = getelementptr inbounds [256 x <8 x i32>],   ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %tid
  %elds_g = getelementptr inbounds [256 x <4 x float>], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %tid
  %tid_u  = add nuw i32 %tid, 256
  %elds_u = getelementptr inbounds [256 x <4 x float>], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %tid_u
  %t8_f   = shl nuw i32 %tid, 3
  %t4_f   = shl nuw i32 %tid, 2
  %tu4_f  = shl nuw i32 %tid_u, 2
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %fu_c
fu_c:
  %fc   = phi i32 [ 0, %ep_fu ], [ %fc_n, %fu_cn ]
  %fm1  = icmp uge i32 %fc, 2
  %fsk  = and i1 %fm1, %act_m1
  %fgo_m = select i1 %fm1, i1 %fsk, i1 true
  %fb_i = and i32 %fc, 1
  %f16  = shl nuw i32 %fb_i, 4
  %fgc  = add nuw i32 %fg_a, %f16
  %fokn = icmp ult i32 %fgc, %halfN
  %fok  = and i1 %fgo_m, %fokn
  br i1 %fok, label %fu_do, label %fu_cn
fu_do:
  %fc1 = icmp eq i32 %fc, 1
  %fg1 = select i1 %fc1, <8 x float> %ob0, <8 x float> %oa0
  %fu1 = select i1 %fc1, <8 x float> %od0, <8 x float> %oc0
  %fc2 = icmp eq i32 %fc, 2
  %fg2 = select i1 %fc2, <8 x float> %oa1, <8 x float> %fg1
  %fu2 = select i1 %fc2, <8 x float> %oc1, <8 x float> %fu1
  %fc3 = icmp eq i32 %fc, 3
  %fgg = select i1 %fc3, <8 x float> %ob1, <8 x float> %fg2
  %fuu = select i1 %fc3, <8 x float> %od1, <8 x float> %fu2
  %foo = select i1 %fm1, <8 x i32> %oids1, <8 x i32> %oids0
  store <8 x i32> %foo, ptr addrspace(3) %elds_o, align 16
  %fmb = select i1 %fm1, i32 %m_base1, i32 %m_base0
  %frm = add nuw i32 %fmb, %half
  %fg6 = zext i32 %fgc to i64
  %fg_lo = shufflevector <8 x float> %fgg, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %fg_hi = shufflevector <8 x float> %fgg, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %fu_lo = shufflevector <8 x float> %fuu, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %fu_hi = shufflevector <8 x float> %fuu, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  br label %fu_p
fu_p:
  %fp  = phi i32 [ 0, %fu_do ], [ 1, %fu_pn ]
  %fp1 = icmp ne i32 %fp, 0
  %g4p = select i1 %fp1, <4 x float> %fg_hi, <4 x float> %fg_lo
  %u4p = select i1 %fp1, <4 x float> %fu_hi, <4 x float> %fu_lo
  store <4 x float> %g4p, ptr addrspace(3) %elds_g, align 16
  store <4 x float> %u4p, ptr addrspace(3) %elds_u, align 16
  %fp4 = shl nuw i32 %fp, 2
  br label %fu_i
fu_i:
  %fi  = phi i32 [ 0, %fu_p ], [ %fi_n, %fu_in ]
  %fi8 = add nuw i32 %fp4, %fi
  %fi2 = shl nuw i32 %fi8, 1
  %fmm = add nuw i32 %frm, %fi2
  %fmk = icmp ult i32 %fmm, %cnt
  br i1 %fmk, label %fu_wr, label %fu_in
fu_wr:
  %lgi = add nuw i32 %t4_f, %fi
  %lui = add nuw i32 %tu4_f, %fi
  %loi = add nuw i32 %t8_f, %fi8
  %pgi = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lgi
  %pui = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lui
  %poi = getelementptr inbounds [2048 x i32],   ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %loi
  %gv  = load float, ptr addrspace(3) %pgi, align 4
  %uv  = load float, ptr addrspace(3) %pui, align 4
  %oid = load i32,   ptr addrspace(3) %poi, align 4
  %g4  = fmul float %gv, 0.25
  %tg  = call float @ink_tanh_f32(float %g4)
  %sg  = call float @sigmoid_f32(float %gv)
  %u25 = fmul float %uv, 0x3FA47AE140000000
  %tu  = call float @ink_tanh_f32(float %u25)
  %t1  = fmul float %tg, 4.0
  %t2  = fmul float %t1, %sg
  %t3  = fmul float %tu, 25.0
  %act = fmul float %t2, %t3
  %ah  = fptrunc float %act to half
  %o64 = zext i32 %oid to i64
  %ob  = mul nuw i64 %o64, %hN64
  %oo  = add nuw i64 %ob, %fg6
  %po  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %oo
  store half %ah, ptr addrspace(1) %po, align 2
  br label %fu_in
fu_in:
  %fi_n = add nuw i32 %fi, 1
  %cfi  = icmp ult i32 %fi_n, 4
  br i1 %cfi, label %fu_i, label %fu_pn, !llvm.loop !0
fu_pn:
  br i1 %fp1, label %fu_cn, label %fu_p, !llvm.loop !0
fu_cn:
  %fc_n = add nuw i32 %fc, 1
  %cfc  = icmp ult i32 %fc_n, 4
  br i1 %cfc, label %fu_c, label %done, !llvm.loop !0

ep_nm:
  call void @wg_barrier()
  %elds_v = getelementptr inbounds [256 x <8 x float>], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %tid
  %elds_n = getelementptr inbounds [256 x <8 x i32>],   ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %tid
  %t8_n   = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %nm_c
nm_c:
  %nc  = phi i32 [ 0, %ep_nm ], [ %nc_n, %nm_cn ]
  %nm1 = icmp uge i32 %nc, 4
  %nsk = and i1 %nm1, %act_m1
  %ngo = select i1 %nm1, i1 %nsk, i1 true
  %ns  = and i32 %nc, 3
  %ns16 = shl nuw i32 %ns, 4
  %lrc = add nuw i32 %lr_a, %ns16
  %rgc = add nuw i32 %row0, %lrc
  %rokn = icmp ult i32 %rgc, %N
  %nok = and i1 %ngo, %rokn
  br i1 %nok, label %nm_do, label %nm_cn
nm_do:
  %n1 = icmp eq i32 %nc, 1
  %v1 = select i1 %n1, <8 x float> %ob0, <8 x float> %oa0
  %n2 = icmp eq i32 %nc, 2
  %v2 = select i1 %n2, <8 x float> %oc0, <8 x float> %v1
  %n3 = icmp eq i32 %nc, 3
  %v3 = select i1 %n3, <8 x float> %od0, <8 x float> %v2
  %n4 = icmp eq i32 %nc, 4
  %v4 = select i1 %n4, <8 x float> %oa1, <8 x float> %v3
  %n5 = icmp eq i32 %nc, 5
  %v5 = select i1 %n5, <8 x float> %ob1, <8 x float> %v4
  %n6 = icmp eq i32 %nc, 6
  %v6 = select i1 %n6, <8 x float> %oc1, <8 x float> %v5
  %n7 = icmp eq i32 %nc, 7
  %nv = select i1 %n7, <8 x float> %od1, <8 x float> %v6
  %no = select i1 %nm1, <8 x i32> %oids1, <8 x i32> %oids0
  store <8 x float> %nv, ptr addrspace(3) %elds_v, align 16
  store <8 x i32>   %no, ptr addrspace(3) %elds_n, align 16
  %nmb = select i1 %nm1, i32 %m_base1, i32 %m_base0
  %nrm = add nuw i32 %nmb, %half
  %rg6 = zext i32 %rgc to i64
  br label %nm_i
nm_i:
  %ni  = phi i32 [ 0, %nm_do ], [ %ni_n, %nm_in ]
  %ni2 = shl nuw i32 %ni, 1
  %nmm = add nuw i32 %nrm, %ni2
  %nmk = icmp ult i32 %nmm, %cnt
  br i1 %nmk, label %nm_wr, label %nm_in
nm_wr:
  %lni = add nuw i32 %t8_n, %ni
  %pvi = getelementptr inbounds [2048 x float], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %lni
  %pni = getelementptr inbounds [2048 x i32],   ptr addrspace(3) @lds_ink_fx32, i32 0, i32 %lni
  %nvv = load float, ptr addrspace(3) %pvi, align 4
  %nid = load i32,   ptr addrspace(3) %pni, align 4
  %nvh = fptrunc float %nvv to half
  %n64 = zext i32 %nid to i64
  %nob = mul nuw i64 %n64, %N64
  %noo = add nuw i64 %nob, %rg6
  %npo = getelementptr inbounds half, ptr addrspace(1) %out, i64 %noo
  store half %nvh, ptr addrspace(1) %npo, align 2
  br label %nm_in
nm_in:
  %ni_n = add nuw i32 %ni, 1
  %cni  = icmp ult i32 %ni_n, 8
  br i1 %cni, label %nm_i, label %nm_cn, !llvm.loop !0
nm_cn:
  %nc_n = add nuw i32 %nc, 1
  %cnc  = icmp ult i32 %nc_n, 8
  br i1 %cnc, label %nm_c, label %done, !llvm.loop !0
done:
  ret void
}

define internal fastcc void @ink_q8_deq16_xor(
    <4 x i32> %qw, float %sc, i32 %r_lds, i32 %c0, i32 %c1) alwaysinline {
  %sh  = fptrunc float %sc to half
  %s0  = insertelement <2 x half> undef, half %sh, i32 0
  %sc2 = shufflevector <2 x half> %s0, <2 x half> undef, <2 x i32> zeroinitializer
  %w0  = extractelement <4 x i32> %qw, i32 0
  %w1  = extractelement <4 x i32> %qw, i32 1
  %w2  = extractelement <4 x i32> %qw, i32 2
  %w3  = extractelement <4 x i32> %qw, i32 3
  %x0  = xor i32 %w0, -2139062144
  %p0a = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x0, i32 83952896)
  %p0b = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x0, i32 84083970)
  %h0a = bitcast i32 %p0a to <2 x half>
  %h0b = bitcast i32 %p0b to <2 x half>
  %d0a = fadd <2 x half> %h0a, <half -1152.0, half -1152.0>
  %d0b = fadd <2 x half> %h0b, <half -1152.0, half -1152.0>
  %m0a = fmul <2 x half> %d0a, %sc2
  %m0b = fmul <2 x half> %d0b, %sc2
  %v0  = shufflevector <2 x half> %m0a, <2 x half> %m0b, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %x1  = xor i32 %w1, -2139062144
  %p1a = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x1, i32 83952896)
  %p1b = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x1, i32 84083970)
  %h1a = bitcast i32 %p1a to <2 x half>
  %h1b = bitcast i32 %p1b to <2 x half>
  %d1a = fadd <2 x half> %h1a, <half -1152.0, half -1152.0>
  %d1b = fadd <2 x half> %h1b, <half -1152.0, half -1152.0>
  %m1a = fmul <2 x half> %d1a, %sc2
  %m1b = fmul <2 x half> %d1b, %sc2
  %v1  = shufflevector <2 x half> %m1a, <2 x half> %m1b, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %x2  = xor i32 %w2, -2139062144
  %p2a = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x2, i32 83952896)
  %p2b = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x2, i32 84083970)
  %h2a = bitcast i32 %p2a to <2 x half>
  %h2b = bitcast i32 %p2b to <2 x half>
  %d2a = fadd <2 x half> %h2a, <half -1152.0, half -1152.0>
  %d2b = fadd <2 x half> %h2b, <half -1152.0, half -1152.0>
  %m2a = fmul <2 x half> %d2a, %sc2
  %m2b = fmul <2 x half> %d2b, %sc2
  %v2  = shufflevector <2 x half> %m2a, <2 x half> %m2b, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %x3  = xor i32 %w3, -2139062144
  %p3a = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x3, i32 83952896)
  %p3b = call i32 @llvm.amdgcn.perm(i32 1677747200, i32 %x3, i32 84083970)
  %h3a = bitcast i32 %p3a to <2 x half>
  %h3b = bitcast i32 %p3b to <2 x half>
  %d3a = fadd <2 x half> %h3a, <half -1152.0, half -1152.0>
  %d3b = fadd <2 x half> %h3b, <half -1152.0, half -1152.0>
  %m3a = fmul <2 x half> %d3a, %sc2
  %m3b = fmul <2 x half> %d3b, %sc2
  %v3  = shufflevector <2 x half> %m3a, <2 x half> %m3b, <4 x i32> <i32 0,i32 1,i32 2,i32 3>
  %hlo = shufflevector <4 x half> %v0, <4 x half> %v1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %hhi = shufflevector <4 x half> %v2, <4 x half> %v3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %lp0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r_lds, i32 %c0
  %lp1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @lds_ink_fw32, i32 0, i32 %r_lds, i32 %c1
  store <8 x half> %hlo, ptr addrspace(3) %lp0, align 16
  store <8 x half> %hhi, ptr addrspace(3) %lp1, align 16
  ret void
}


@lds_ink_gk  = internal addrspace(3) global [16 x [128 x half]] undef, align 16
@lds_ink_gv  = internal addrspace(3) global [16 x [128 x half]] undef, align 16
@lds_ink_grb = internal addrspace(3) global [24 x [16 x float]] undef, align 4
@lds_ink_gsc = internal addrspace(3) global [6 x [4 x [16 x float]]] undef, align 4

; Tile-16 fdot2 + Parallel-16 fast_exp + LDS rel_bias GQA-3 Split-K Decode Attention (single & cb_spec, 0 spills!)
define amdgpu_kernel void @ink_attn_gqa3_splitk_w32(
    ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %R, ptr addrspace(1) noalias readonly %sinks, ptr addrspace(1) noalias readonly %rel_bias, ptr addrspace(1) noalias readonly %k_cache_in, ptr addrspace(1) noalias readonly %v_cache_in, ptr addrspace(1) noalias readonly %page_table_in, ptr addrspace(1) noalias %pm, ptr addrspace(1) noalias %pl, ptr addrspace(1) noalias %po, ptr addrspace(1) noalias %out_direct, ptr addrspace(1) noalias readonly %cb_meta, i64 %cb_off, i32 %base_pos_in, i32 %is_swa, i32 %n_splits, i32 %B_in, i32 %cb_k) #2 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %is_h0 = icmp eq i32 %half, 0
  %is_l0 = icmp eq i32 %lane, 0
  %l64  = zext i32 %lane to i64
  %d4   = shl nuw i32 %lane, 2
  %d4_64 = zext i32 %d4 to i64
  %bkh  = udiv i32 %wg, %n_splits
  %sp   = urem i32 %wg, %n_splits
  %swa_on = icmp ne i32 %is_swa, 0
  %is_cb  = icmp ne i32 %cb_k, 0
  %sess_i = lshr i32 %bkh, 3
  %kh_cb  = and i32 %bkh, 7
  %kh     = select i1 %is_cb, i32 %kh_cb, i32 %bkh
  %kh64   = zext i32 %kh to i64
  %bs0_cb = mul nuw i32 %sess_i, %cb_k
  %b_s0   = select i1 %is_cb, i32 %bs0_cb, i32 0
  br i1 %is_cb, label %cb_ld, label %work

cb_ld:
  %bs0_64 = zext i32 %bs0_cb to i64
  %mb0   = mul nuw i64 %bs0_64, 6
  %mb1   = add nuw i64 %mb0, 1
  %mb2   = add nuw i64 %mb0, 2
  %mb3   = add nuw i64 %mb0, 3
  %mb4   = add nuw i64 %mb0, 4
  %p_sk  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb1
  %p_sv  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb2
  %p_pt  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb3
  %p_ps  = getelementptr inbounds i64, ptr addrspace(1) %cb_meta, i64 %mb4
  %sk_i  = load i64, ptr addrspace(1) %p_sk, align 8
  %sv_i  = load i64, ptr addrspace(1) %p_sv, align 8
  %pt_i  = load i64, ptr addrspace(1) %p_pt, align 8
  %ps_i  = load i64, ptr addrspace(1) %p_ps, align 8
  %sk_o  = add i64 %sk_i, %cb_off
  %sv_o  = add i64 %sv_i, %cb_off
  %kc_sw = inttoptr i64 %sk_o to ptr addrspace(1)
  %vc_sw = inttoptr i64 %sv_o to ptr addrspace(1)
  %pt_cb = inttoptr i64 %pt_i to ptr addrspace(1)
  %kc_cb = select i1 %swa_on, ptr addrspace(1) %kc_sw, ptr addrspace(1) %k_cache_in
  %vc_cb = select i1 %swa_on, ptr addrspace(1) %vc_sw, ptr addrspace(1) %v_cache_in
  %bp_cb = trunc i64 %ps_i to i32
  br label %work

work:
  %k_cache    = phi ptr addrspace(1) [%k_cache_in, %entry], [%kc_cb, %cb_ld]
  %v_cache    = phi ptr addrspace(1) [%v_cache_in, %entry], [%vc_cb, %cb_ld]
  %page_table = phi ptr addrspace(1) [%page_table_in, %entry], [%pt_cb, %cb_ld]
  %base_pos   = phi i32 [%base_pos_in, %entry], [%bp_cb, %cb_ld]
  %B          = phi i32 [%B_in, %entry], [%cb_k, %cb_ld]

  %bg    = icmp uge i32 %wave, 3
  %b0    = select i1 %bg, i32 4, i32 0
  %has4  = icmp ugt i32 %B, 4
  %n_aw  = select i1 %has4, i32 6, i32 3
  %act_w = icmp ult i32 %wave, %n_aw
  %q_loc = select i1 %bg, i32 -3, i32 0
  %q_l0  = add i32 %wave, %q_loc
  %q_lc  = select i1 %act_w, i32 %q_l0, i32 0
  %kh3   = mul nuw i32 %kh, 3
  %qh    = add nuw i32 %kh3, %q_lc
  %qh64  = zext i32 %qh to i64

  %seq_max = add nuw i32 %base_pos, %B
  %p0_seq  = add nuw i32 %base_pos, 1
  %swa_gt0 = icmp ugt i32 %p0_seq, 1024
  %_s0     = and i1 %swa_on, %swa_gt0
  %_km0    = sub nuw i32 %p0_seq, 1024
  %k_min_all = select i1 %_s0, i32 %_km0, i32 0
  %k_cnt   = sub nuw i32 %seq_max, %k_min_all
  %_nsm1   = sub nuw i32 %n_splits, 1
  %_kn1    = add nuw i32 %k_cnt, %_nsm1
  %chunk   = udiv i32 %_kn1, %n_splits
  %_sp_c   = mul nuw i32 %sp, %chunk
  %t_beg0  = add nuw i32 %k_min_all, %_sp_c
  %t_end0  = add nuw i32 %t_beg0, %chunk
  %_tb_ov  = icmp ugt i32 %t_beg0, %seq_max
  %t_beg   = select i1 %_tb_ov, i32 %seq_max, i32 %t_beg0
  %_te_ov  = icmp ugt i32 %t_end0, %seq_max
  %t_end   = select i1 %_te_ov, i32 %seq_max, i32 %t_end0
  %seq_m1  = sub nuw i32 %seq_max, 1

  %Bm1   = sub nuw i32 %B, 1
  %r_act = icmp ult i32 %lane, 16
  %r_l   = select i1 %r_act, i64 %l64, i64 0
  %qh128 = shl nuw i64 %qh64, 7
  %qh16  = shl nuw i64 %qh64, 4
  %bj_0   = add nuw i32 %b0, 0
  %okj_0  = icmp ult i32 %bj_0, %B
  %bcj_0  = select i1 %okj_0, i32 %bj_0, i32 %Bm1
  %posj_0 = add nuw i32 %base_pos, %bcj_0
  %gij_0  = add nuw i32 %b_s0, %bcj_0
  %_psq_0 = add nuw i32 %posj_0, 1
  %_sgt_0 = icmp ugt i32 %_psq_0, 1024
  %_son_0 = and i1 %swa_on, %_sgt_0
  %_kmv_0 = sub nuw i32 %_psq_0, 1024
  %kmin_0 = select i1 %_son_0, i32 %_kmv_0, i32 0
  %bc64_0 = zext i32 %gij_0 to i64
  %_qb_0  = mul nuw i64 %bc64_0, 3072
  %qbase_0= add nuw i64 %_qb_0, %qh128
  %_qa_0  = add nuw i64 %qbase_0, %d4_64
  %_qp_0  = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %_qa_0
  %_qv_0  = load <4 x float>, ptr addrspace(1) %_qp_0, align 16
  %_qs_0  = fmul <4 x float> %_qv_0, <float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000>
  %_qh_0  = fptrunc <4 x float> %_qs_0 to <4 x half>
  %ql_0   = shufflevector <4 x half> %_qh_0, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %qhi_0  = shufflevector <4 x half> %_qh_0, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %_rb_0  = mul nuw i64 %bc64_0, 384
  %_rb2_0 = add nuw i64 %_rb_0, %qh16
  %_ra_0  = add nuw i64 %_rb2_0, %r_l
  %_rp_0  = getelementptr inbounds float, ptr addrspace(1) %R, i64 %_ra_0
  %_rv0_0 = load float, ptr addrspace(1) %_rp_0, align 4
  %rv_0   = select i1 %r_act, float %_rv0_0, float 0.0
  %_sb_0  = mul nuw i64 %bc64_0, 24
  %_sa_0  = add nuw i64 %_sb_0, %qh64
  %_sp_0  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sa_0
  %sink_0 = load float, ptr addrspace(1) %_sp_0, align 4
  %bj_1   = add nuw i32 %b0, 1
  %okj_1  = icmp ult i32 %bj_1, %B
  %bcj_1  = select i1 %okj_1, i32 %bj_1, i32 %Bm1
  %posj_1 = add nuw i32 %base_pos, %bcj_1
  %gij_1  = add nuw i32 %b_s0, %bcj_1
  %_psq_1 = add nuw i32 %posj_1, 1
  %_sgt_1 = icmp ugt i32 %_psq_1, 1024
  %_son_1 = and i1 %swa_on, %_sgt_1
  %_kmv_1 = sub nuw i32 %_psq_1, 1024
  %kmin_1 = select i1 %_son_1, i32 %_kmv_1, i32 0
  %bc64_1 = zext i32 %gij_1 to i64
  %_qb_1  = mul nuw i64 %bc64_1, 3072
  %qbase_1= add nuw i64 %_qb_1, %qh128
  %_qa_1  = add nuw i64 %qbase_1, %d4_64
  %_qp_1  = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %_qa_1
  %_qv_1  = load <4 x float>, ptr addrspace(1) %_qp_1, align 16
  %_qs_1  = fmul <4 x float> %_qv_1, <float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000>
  %_qh_1  = fptrunc <4 x float> %_qs_1 to <4 x half>
  %ql_1   = shufflevector <4 x half> %_qh_1, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %qhi_1  = shufflevector <4 x half> %_qh_1, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %_rb_1  = mul nuw i64 %bc64_1, 384
  %_rb2_1 = add nuw i64 %_rb_1, %qh16
  %_ra_1  = add nuw i64 %_rb2_1, %r_l
  %_rp_1  = getelementptr inbounds float, ptr addrspace(1) %R, i64 %_ra_1
  %_rv0_1 = load float, ptr addrspace(1) %_rp_1, align 4
  %rv_1   = select i1 %r_act, float %_rv0_1, float 0.0
  %_sb_1  = mul nuw i64 %bc64_1, 24
  %_sa_1  = add nuw i64 %_sb_1, %qh64
  %_sp_1  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sa_1
  %sink_1 = load float, ptr addrspace(1) %_sp_1, align 4
  %bj_2   = add nuw i32 %b0, 2
  %okj_2  = icmp ult i32 %bj_2, %B
  %bcj_2  = select i1 %okj_2, i32 %bj_2, i32 %Bm1
  %posj_2 = add nuw i32 %base_pos, %bcj_2
  %gij_2  = add nuw i32 %b_s0, %bcj_2
  %_psq_2 = add nuw i32 %posj_2, 1
  %_sgt_2 = icmp ugt i32 %_psq_2, 1024
  %_son_2 = and i1 %swa_on, %_sgt_2
  %_kmv_2 = sub nuw i32 %_psq_2, 1024
  %kmin_2 = select i1 %_son_2, i32 %_kmv_2, i32 0
  %bc64_2 = zext i32 %gij_2 to i64
  %_qb_2  = mul nuw i64 %bc64_2, 3072
  %qbase_2= add nuw i64 %_qb_2, %qh128
  %_qa_2  = add nuw i64 %qbase_2, %d4_64
  %_qp_2  = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %_qa_2
  %_qv_2  = load <4 x float>, ptr addrspace(1) %_qp_2, align 16
  %_qs_2  = fmul <4 x float> %_qv_2, <float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000>
  %_qh_2  = fptrunc <4 x float> %_qs_2 to <4 x half>
  %ql_2   = shufflevector <4 x half> %_qh_2, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %qhi_2  = shufflevector <4 x half> %_qh_2, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %_rb_2  = mul nuw i64 %bc64_2, 384
  %_rb2_2 = add nuw i64 %_rb_2, %qh16
  %_ra_2  = add nuw i64 %_rb2_2, %r_l
  %_rp_2  = getelementptr inbounds float, ptr addrspace(1) %R, i64 %_ra_2
  %_rv0_2 = load float, ptr addrspace(1) %_rp_2, align 4
  %rv_2   = select i1 %r_act, float %_rv0_2, float 0.0
  %_sb_2  = mul nuw i64 %bc64_2, 24
  %_sa_2  = add nuw i64 %_sb_2, %qh64
  %_sp_2  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sa_2
  %sink_2 = load float, ptr addrspace(1) %_sp_2, align 4
  %bj_3   = add nuw i32 %b0, 3
  %okj_3  = icmp ult i32 %bj_3, %B
  %bcj_3  = select i1 %okj_3, i32 %bj_3, i32 %Bm1
  %posj_3 = add nuw i32 %base_pos, %bcj_3
  %gij_3  = add nuw i32 %b_s0, %bcj_3
  %_psq_3 = add nuw i32 %posj_3, 1
  %_sgt_3 = icmp ugt i32 %_psq_3, 1024
  %_son_3 = and i1 %swa_on, %_sgt_3
  %_kmv_3 = sub nuw i32 %_psq_3, 1024
  %kmin_3 = select i1 %_son_3, i32 %_kmv_3, i32 0
  %bc64_3 = zext i32 %gij_3 to i64
  %_qb_3  = mul nuw i64 %bc64_3, 3072
  %qbase_3= add nuw i64 %_qb_3, %qh128
  %_qa_3  = add nuw i64 %qbase_3, %d4_64
  %_qp_3  = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %_qa_3
  %_qv_3  = load <4 x float>, ptr addrspace(1) %_qp_3, align 16
  %_qs_3  = fmul <4 x float> %_qv_3, <float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000, float 0x3FB6A09E60000000>
  %_qh_3  = fptrunc <4 x float> %_qs_3 to <4 x half>
  %ql_3   = shufflevector <4 x half> %_qh_3, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %qhi_3  = shufflevector <4 x half> %_qh_3, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %_rb_3  = mul nuw i64 %bc64_3, 384
  %_rb2_3 = add nuw i64 %_rb_3, %qh16
  %_ra_3  = add nuw i64 %_rb2_3, %r_l
  %_rp_3  = getelementptr inbounds float, ptr addrspace(1) %R, i64 %_ra_3
  %_rv0_3 = load float, ptr addrspace(1) %_rp_3, align 4
  %rv_3   = select i1 %r_act, float %_rv0_3, float 0.0
  %_sb_3  = mul nuw i64 %bc64_3, 24
  %_sa_3  = add nuw i64 %_sb_3, %qh64
  %_sp_3  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sa_3
  %sink_3 = load float, ptr addrspace(1) %_sp_3, align 4
  %is_sp0 = icmp eq i32 %sp, 0
  %m_init = select i1 %is_sp0, float 0.0, float -1.0e30
  %l_init = select i1 %is_sp0, float 1.0, float 0.0
  %ld_tk  = lshr i32 %tid, 4
  %ld_d8  = and i32 %tid, 15
  %ld_d   = shl nuw i32 %ld_d8, 3
  %ld_d64 = zext i32 %ld_d to i64
  %kh128  = shl nuw i64 %kh64, 7
  %ld_k_p = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_gk, i32 0, i32 %ld_tk, i32 %ld_d
  %ld_v_p = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_gv, i32 0, i32 %ld_tk, i32 %ld_d
  %rb_r0  = lshr i32 %tid, 4
  %rb_c0  = and i32 %tid, 15
  %rb_c64 = zext i32 %rb_c0 to i64
  %rb_r1  = add nuw i32 %rb_r0, 16
  %has_r1 = icmp ult i32 %tid, 128
  %has_k  = icmp ult i32 %t_beg, %t_end
  br i1 %has_k, label %tloop, label %finish

tloop:
  %tb = phi i32 [%t_beg, %work], [%tbn, %tnext]
  %m_0 = phi float [%m_init, %work], [%m_0_n, %tnext]
  %l_0 = phi float [%l_init, %work], [%l_0_n, %tnext]
  %o_0 = phi <4 x float> [zeroinitializer, %work], [%o_0_n, %tnext]
  %m_1 = phi float [%m_init, %work], [%m_1_n, %tnext]
  %l_1 = phi float [%l_init, %work], [%l_1_n, %tnext]
  %o_1 = phi <4 x float> [zeroinitializer, %work], [%o_1_n, %tnext]
  %m_2 = phi float [%m_init, %work], [%m_2_n, %tnext]
  %l_2 = phi float [%l_init, %work], [%l_2_n, %tnext]
  %o_2 = phi <4 x float> [zeroinitializer, %work], [%o_2_n, %tnext]
  %m_3 = phi float [%m_init, %work], [%m_3_n, %tnext]
  %l_3 = phi float [%l_init, %work], [%l_3_n, %tnext]
  %o_3 = phi <4 x float> [zeroinitializer, %work], [%o_3_n, %tnext]
  %t_ld0   = add nuw i32 %tb, %ld_tk
  %t_ld_ok = icmp ult i32 %t_ld0, %t_end
  %t_ld    = select i1 %t_ld_ok, i32 %t_ld0, i32 %seq_m1
  br i1 %swa_on, label %ld_swa, label %ld_gl
ld_swa:
  %ks_swa = and i32 %t_ld, 1023
  br label %ld_do
ld_gl:
  %pg_i  = lshr i32 %t_ld, 6
  %pg_o  = and i32 %t_ld, 63
  %pg64  = zext i32 %pg_i to i64
  %_pp   = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %pg64
  %phys  = load i32, ptr addrspace(1) %_pp, align 4
  %_ph6  = shl nuw i32 %phys, 6
  %ks_gl = add nuw i32 %_ph6, %pg_o
  br label %ld_do
ld_do:
  %kslot = phi i32 [%ks_swa, %ld_swa], [%ks_gl, %ld_gl]
  %ks64  = zext i32 %kslot to i64
  %_ko0  = shl nuw i64 %ks64, 10
  %_ko1  = add nuw i64 %_ko0, %kh128
  %koff  = add nuw i64 %_ko1, %ld_d64
  %_pk   = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %koff
  %_pv   = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %koff
  %kv_v  = load <8 x half>, ptr addrspace(1) %_pk, align 16
  %vv_v  = load <8 x half>, ptr addrspace(1) %_pv, align 16
  store <8 x half> %kv_v, ptr addrspace(3) %ld_k_p, align 16
  store <8 x half> %vv_v, ptr addrspace(3) %ld_v_p, align 16
  %tb_p15   = add nuw i32 %tb, 15
  %d_base   = sub i32 %base_pos, %tb_p15
  %need_rel = icmp slt i32 %d_base, 1024
  br i1 %need_rel, label %rb_ld, label %ld_bar
rb_ld:
  %rbd0  = add i32 %d_base, %rb_r0
  %rbok0 = icmp ult i32 %rbd0, 1024
  br i1 %rbok0, label %rbg0, label %rbz0
rbg0:
  %rbd0_64 = zext i32 %rbd0 to i64
  %rbo0a   = shl nuw i64 %rbd0_64, 4
  %rbo0    = add nuw i64 %rbo0a, %rb_c64
  %rbp0    = getelementptr inbounds float, ptr addrspace(1) %rel_bias, i64 %rbo0
  %rbv0_g  = load float, ptr addrspace(1) %rbp0, align 4
  br label %rbs0
rbz0:
  br label %rbs0
rbs0:
  %rbv0  = phi float [%rbv0_g, %rbg0], [0.0, %rbz0]
  %rblp0 = getelementptr inbounds [24 x [16 x float]], ptr addrspace(3) @lds_ink_grb, i32 0, i32 %rb_r0, i32 %rb_c0
  store float %rbv0, ptr addrspace(3) %rblp0, align 4
  br i1 %has_r1, label %rb_ld1, label %ld_bar
rb_ld1:
  %rbd1  = add i32 %d_base, %rb_r1
  %rbok1 = icmp ult i32 %rbd1, 1024
  br i1 %rbok1, label %rbg1, label %rbz1
rbg1:
  %rbd1_64 = zext i32 %rbd1 to i64
  %rbo1a   = shl nuw i64 %rbd1_64, 4
  %rbo1    = add nuw i64 %rbo1a, %rb_c64
  %rbp1    = getelementptr inbounds float, ptr addrspace(1) %rel_bias, i64 %rbo1
  %rbv1_g  = load float, ptr addrspace(1) %rbp1, align 4
  br label %rbs1
rbz1:
  br label %rbs1
rbs1:
  %rbv1  = phi float [%rbv1_g, %rbg1], [0.0, %rbz1]
  %rblp1 = getelementptr inbounds [24 x [16 x float]], ptr addrspace(3) @lds_ink_grb, i32 0, i32 %rb_r1, i32 %rb_c0
  store float %rbv1, ptr addrspace(3) %rblp1, align 4
  br label %ld_bar

ld_bar:
  call void @wg_barrier()
  br i1 %act_w, label %qk_loop, label %tile_end

qk_loop:
  %tk = phi i32 [0, %ld_bar], [%tkn, %qk_next]
  %t_cur = add nuw i32 %tb, %tk
  %t_in  = icmp ult i32 %t_cur, %t_end
  %lkp   = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_gk, i32 0, i32 %tk, i32 %d4
  %lk4   = load <4 x half>, ptr addrspace(3) %lkp, align 8
  %lk_lo = shufflevector <4 x half> %lk4, <4 x half> undef, <2 x i32> <i32 0, i32 1>
  %lk_hi = shufflevector <4 x half> %lk4, <4 x half> undef, <2 x i32> <i32 2, i32 3>
  %d0_0 = call float @llvm.amdgcn.fdot2(<2 x half> %ql_0, <2 x half> %lk_lo, float 0.0, i1 false)
  %dp_0 = call float @llvm.amdgcn.fdot2(<2 x half> %qhi_0, <2 x half> %lk_hi, float %d0_0, i1 false)
  %d0_1 = call float @llvm.amdgcn.fdot2(<2 x half> %ql_1, <2 x half> %lk_lo, float 0.0, i1 false)
  %dp_1 = call float @llvm.amdgcn.fdot2(<2 x half> %qhi_1, <2 x half> %lk_hi, float %d0_1, i1 false)
  %d0_2 = call float @llvm.amdgcn.fdot2(<2 x half> %ql_2, <2 x half> %lk_lo, float 0.0, i1 false)
  %dp_2 = call float @llvm.amdgcn.fdot2(<2 x half> %qhi_2, <2 x half> %lk_hi, float %d0_2, i1 false)
  %d0_3 = call float @llvm.amdgcn.fdot2(<2 x half> %ql_3, <2 x half> %lk_lo, float 0.0, i1 false)
  %dp_3 = call float @llvm.amdgcn.fdot2(<2 x half> %qhi_3, <2 x half> %lk_hi, float %d0_3, i1 false)
  br i1 %need_rel, label %qk_rb, label %qk_red
qk_rb:
  %dist_0 = sub i32 %posj_0, %t_cur
  %rbi_0  = sub i32 %dist_0, %d_base
  %rbi_ok_0 = icmp ult i32 %rbi_0, 24
  %rbi_c_0  = select i1 %rbi_ok_0, i32 %rbi_0, i32 0
  %rbl_0  = getelementptr inbounds [24 x [16 x float]], ptr addrspace(3) @lds_ink_grb, i32 0, i32 %rbi_c_0, i32 %l16
  %rbv_0  = load float, ptr addrspace(3) %rbl_0, align 4
  %rbm_0  = fmul float %rv_0, %rbv_0
  %rbsel_0 = select i1 %rbi_ok_0, float %rbm_0, float 0.0
  %dpr_0  = fadd float %dp_0, %rbsel_0
  %dist_1 = sub i32 %posj_1, %t_cur
  %rbi_1  = sub i32 %dist_1, %d_base
  %rbi_ok_1 = icmp ult i32 %rbi_1, 24
  %rbi_c_1  = select i1 %rbi_ok_1, i32 %rbi_1, i32 0
  %rbl_1  = getelementptr inbounds [24 x [16 x float]], ptr addrspace(3) @lds_ink_grb, i32 0, i32 %rbi_c_1, i32 %l16
  %rbv_1  = load float, ptr addrspace(3) %rbl_1, align 4
  %rbm_1  = fmul float %rv_1, %rbv_1
  %rbsel_1 = select i1 %rbi_ok_1, float %rbm_1, float 0.0
  %dpr_1  = fadd float %dp_1, %rbsel_1
  %dist_2 = sub i32 %posj_2, %t_cur
  %rbi_2  = sub i32 %dist_2, %d_base
  %rbi_ok_2 = icmp ult i32 %rbi_2, 24
  %rbi_c_2  = select i1 %rbi_ok_2, i32 %rbi_2, i32 0
  %rbl_2  = getelementptr inbounds [24 x [16 x float]], ptr addrspace(3) @lds_ink_grb, i32 0, i32 %rbi_c_2, i32 %l16
  %rbv_2  = load float, ptr addrspace(3) %rbl_2, align 4
  %rbm_2  = fmul float %rv_2, %rbv_2
  %rbsel_2 = select i1 %rbi_ok_2, float %rbm_2, float 0.0
  %dpr_2  = fadd float %dp_2, %rbsel_2
  %dist_3 = sub i32 %posj_3, %t_cur
  %rbi_3  = sub i32 %dist_3, %d_base
  %rbi_ok_3 = icmp ult i32 %rbi_3, 24
  %rbi_c_3  = select i1 %rbi_ok_3, i32 %rbi_3, i32 0
  %rbl_3  = getelementptr inbounds [24 x [16 x float]], ptr addrspace(3) @lds_ink_grb, i32 0, i32 %rbi_c_3, i32 %l16
  %rbv_3  = load float, ptr addrspace(3) %rbl_3, align 4
  %rbm_3  = fmul float %rv_3, %rbv_3
  %rbsel_3 = select i1 %rbi_ok_3, float %rbm_3, float 0.0
  %dpr_3  = fadd float %dp_3, %rbsel_3
  br label %qk_red
qk_red:
  %dt_0  = phi float [%dp_0, %qk_loop], [%dpr_0, %qk_rb]
  %dt_1  = phi float [%dp_1, %qk_loop], [%dpr_1, %qk_rb]
  %dt_2  = phi float [%dp_2, %qk_loop], [%dpr_2, %qk_rb]
  %dt_3  = phi float [%dp_3, %qk_loop], [%dpr_3, %qk_rb]
  %sum_0 = call float @w32_sum(float %dt_0)
  %sc0_0 = fsub float %sum_0, %sink_0
  %c1_0  = icmp uge i32 %t_cur, %kmin_0
  %c2_0  = icmp ule i32 %t_cur, %posj_0
  %c3_0  = and i1 %t_in, %c1_0
  %val_0 = and i1 %c3_0, %c2_0
  %sv_0  = select i1 %val_0, float %sc0_0, float -1.0e30
  %sum_1 = call float @w32_sum(float %dt_1)
  %sc0_1 = fsub float %sum_1, %sink_1
  %c1_1  = icmp uge i32 %t_cur, %kmin_1
  %c2_1  = icmp ule i32 %t_cur, %posj_1
  %c3_1  = and i1 %t_in, %c1_1
  %val_1 = and i1 %c3_1, %c2_1
  %sv_1  = select i1 %val_1, float %sc0_1, float -1.0e30
  %sum_2 = call float @w32_sum(float %dt_2)
  %sc0_2 = fsub float %sum_2, %sink_2
  %c1_2  = icmp uge i32 %t_cur, %kmin_2
  %c2_2  = icmp ule i32 %t_cur, %posj_2
  %c3_2  = and i1 %t_in, %c1_2
  %val_2 = and i1 %c3_2, %c2_2
  %sv_2  = select i1 %val_2, float %sc0_2, float -1.0e30
  %sum_3 = call float @w32_sum(float %dt_3)
  %sc0_3 = fsub float %sum_3, %sink_3
  %c1_3  = icmp uge i32 %t_cur, %kmin_3
  %c2_3  = icmp ule i32 %t_cur, %posj_3
  %c3_3  = and i1 %t_in, %c1_3
  %val_3 = and i1 %c3_3, %c2_3
  %sv_3  = select i1 %val_3, float %sc0_3, float -1.0e30
  br i1 %is_l0, label %qk_st, label %qk_next
qk_st:
  %gsp_0 = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 0, i32 %tk
  store float %sv_0, ptr addrspace(3) %gsp_0, align 4
  %gsp_1 = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 1, i32 %tk
  store float %sv_1, ptr addrspace(3) %gsp_1, align 4
  %gsp_2 = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 2, i32 %tk
  store float %sv_2, ptr addrspace(3) %gsp_2, align 4
  %gsp_3 = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 3, i32 %tk
  store float %sv_3, ptr addrspace(3) %gsp_3, align 4
  br label %qk_next
qk_next:
  %tkn = add nuw i32 %tk, 1
  %ctk = icmp ult i32 %tkn, 16
  br i1 %ctk, label %qk_loop, label %sm_tile

; Pass 1.5: Parallel 16-lane softmax & SINGLE o-rescale per 16 KV tokens!
sm_tile:
  call void @llvm.amdgcn.wave.barrier()
  %sp_0   = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 0, i32 %l16
  %ss_0   = load float, ptr addrspace(3) %sp_0, align 4
  %mt_0   = call fastcc float @w16_max(float %ss_0)
  %mn_0   = call float @llvm.maxnum.f32(float %m_0, float %mt_0)
  %mo_v_0 = fcmp ogt float %m_0, -1.0e20
  %dm_0   = fsub float %m_0, %mn_0
  %ae_0   = call float @fast_exp(float %dm_0)
  %alp_0  = select i1 %mo_v_0, float %ae_0, float 0.0
  %sv_ok_0= fcmp ogt float %ss_0, -1.0e20
  %ds_0   = fsub float %ss_0, %mn_0
  %we_0   = call float @fast_exp(float %ds_0)
  %wt_0   = select i1 %sv_ok_0, float %we_0, float 0.0
  %ls_0   = call fastcc float @w16_sum(float %wt_0)
  %ln_0   = call float @llvm.fma.f32(float %l_0, float %alp_0, float %ls_0)
  %av0_0  = insertelement <4 x float> undef, float %alp_0, i32 0
  %av4_0  = shufflevector <4 x float> %av0_0, <4 x float> undef, <4 x i32> zeroinitializer
  %os_0   = fmul <4 x float> %o_0, %av4_0
  %sp_1   = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 1, i32 %l16
  %ss_1   = load float, ptr addrspace(3) %sp_1, align 4
  %mt_1   = call fastcc float @w16_max(float %ss_1)
  %mn_1   = call float @llvm.maxnum.f32(float %m_1, float %mt_1)
  %mo_v_1 = fcmp ogt float %m_1, -1.0e20
  %dm_1   = fsub float %m_1, %mn_1
  %ae_1   = call float @fast_exp(float %dm_1)
  %alp_1  = select i1 %mo_v_1, float %ae_1, float 0.0
  %sv_ok_1= fcmp ogt float %ss_1, -1.0e20
  %ds_1   = fsub float %ss_1, %mn_1
  %we_1   = call float @fast_exp(float %ds_1)
  %wt_1   = select i1 %sv_ok_1, float %we_1, float 0.0
  %ls_1   = call fastcc float @w16_sum(float %wt_1)
  %ln_1   = call float @llvm.fma.f32(float %l_1, float %alp_1, float %ls_1)
  %av0_1  = insertelement <4 x float> undef, float %alp_1, i32 0
  %av4_1  = shufflevector <4 x float> %av0_1, <4 x float> undef, <4 x i32> zeroinitializer
  %os_1   = fmul <4 x float> %o_1, %av4_1
  %sp_2   = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 2, i32 %l16
  %ss_2   = load float, ptr addrspace(3) %sp_2, align 4
  %mt_2   = call fastcc float @w16_max(float %ss_2)
  %mn_2   = call float @llvm.maxnum.f32(float %m_2, float %mt_2)
  %mo_v_2 = fcmp ogt float %m_2, -1.0e20
  %dm_2   = fsub float %m_2, %mn_2
  %ae_2   = call float @fast_exp(float %dm_2)
  %alp_2  = select i1 %mo_v_2, float %ae_2, float 0.0
  %sv_ok_2= fcmp ogt float %ss_2, -1.0e20
  %ds_2   = fsub float %ss_2, %mn_2
  %we_2   = call float @fast_exp(float %ds_2)
  %wt_2   = select i1 %sv_ok_2, float %we_2, float 0.0
  %ls_2   = call fastcc float @w16_sum(float %wt_2)
  %ln_2   = call float @llvm.fma.f32(float %l_2, float %alp_2, float %ls_2)
  %av0_2  = insertelement <4 x float> undef, float %alp_2, i32 0
  %av4_2  = shufflevector <4 x float> %av0_2, <4 x float> undef, <4 x i32> zeroinitializer
  %os_2   = fmul <4 x float> %o_2, %av4_2
  %sp_3   = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 3, i32 %l16
  %ss_3   = load float, ptr addrspace(3) %sp_3, align 4
  %mt_3   = call fastcc float @w16_max(float %ss_3)
  %mn_3   = call float @llvm.maxnum.f32(float %m_3, float %mt_3)
  %mo_v_3 = fcmp ogt float %m_3, -1.0e20
  %dm_3   = fsub float %m_3, %mn_3
  %ae_3   = call float @fast_exp(float %dm_3)
  %alp_3  = select i1 %mo_v_3, float %ae_3, float 0.0
  %sv_ok_3= fcmp ogt float %ss_3, -1.0e20
  %ds_3   = fsub float %ss_3, %mn_3
  %we_3   = call float @fast_exp(float %ds_3)
  %wt_3   = select i1 %sv_ok_3, float %we_3, float 0.0
  %ls_3   = call fastcc float @w16_sum(float %wt_3)
  %ln_3   = call float @llvm.fma.f32(float %l_3, float %alp_3, float %ls_3)
  %av0_3  = insertelement <4 x float> undef, float %alp_3, i32 0
  %av4_3  = shufflevector <4 x float> %av0_3, <4 x float> undef, <4 x i32> zeroinitializer
  %os_3   = fmul <4 x float> %o_3, %av4_3
  br i1 %is_h0, label %sm_wst, label %pv_prep
sm_wst:
  store float %wt_0, ptr addrspace(3) %sp_0, align 4
  store float %wt_1, ptr addrspace(3) %sp_1, align 4
  store float %wt_2, ptr addrspace(3) %sp_2, align 4
  store float %wt_3, ptr addrspace(3) %sp_3, align 4
  br label %pv_prep
pv_prep:
  call void @llvm.amdgcn.wave.barrier()
  br label %pv_loop
pv_loop:
  %vk = phi i32 [0, %pv_prep], [%vkn, %pv_loop]
  %vo_0 = phi <4 x float> [%os_0, %pv_prep], [%von_0, %pv_loop]
  %vo_1 = phi <4 x float> [%os_1, %pv_prep], [%von_1, %pv_loop]
  %vo_2 = phi <4 x float> [%os_2, %pv_prep], [%von_2, %pv_loop]
  %vo_3 = phi <4 x float> [%os_3, %pv_prep], [%von_3, %pv_loop]
  %lvp = getelementptr inbounds [16 x [128 x half]], ptr addrspace(3) @lds_ink_gv, i32 0, i32 %vk, i32 %d4
  %lv4 = load <4 x half>, ptr addrspace(3) %lvp, align 8
  %vf4 = fpext <4 x half> %lv4 to <4 x float>
  %wp_0  = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 0, i32 %vk
  %wv_0  = load float, ptr addrspace(3) %wp_0, align 4
  %wv0_0 = insertelement <4 x float> undef, float %wv_0, i32 0
  %wv4_0 = shufflevector <4 x float> %wv0_0, <4 x float> undef, <4 x i32> zeroinitializer
  %von_0 = call <4 x float> @llvm.fma.v4f32(<4 x float> %wv4_0, <4 x float> %vf4, <4 x float> %vo_0)
  %wp_1  = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 1, i32 %vk
  %wv_1  = load float, ptr addrspace(3) %wp_1, align 4
  %wv0_1 = insertelement <4 x float> undef, float %wv_1, i32 0
  %wv4_1 = shufflevector <4 x float> %wv0_1, <4 x float> undef, <4 x i32> zeroinitializer
  %von_1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %wv4_1, <4 x float> %vf4, <4 x float> %vo_1)
  %wp_2  = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 2, i32 %vk
  %wv_2  = load float, ptr addrspace(3) %wp_2, align 4
  %wv0_2 = insertelement <4 x float> undef, float %wv_2, i32 0
  %wv4_2 = shufflevector <4 x float> %wv0_2, <4 x float> undef, <4 x i32> zeroinitializer
  %von_2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %wv4_2, <4 x float> %vf4, <4 x float> %vo_2)
  %wp_3  = getelementptr inbounds [6 x [4 x [16 x float]]], ptr addrspace(3) @lds_ink_gsc, i32 0, i32 %wave, i32 3, i32 %vk
  %wv_3  = load float, ptr addrspace(3) %wp_3, align 4
  %wv0_3 = insertelement <4 x float> undef, float %wv_3, i32 0
  %wv4_3 = shufflevector <4 x float> %wv0_3, <4 x float> undef, <4 x i32> zeroinitializer
  %von_3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %wv4_3, <4 x float> %vf4, <4 x float> %vo_3)
  %vkn = add nuw i32 %vk, 1
  %cvk = icmp ult i32 %vkn, 16
  br i1 %cvk, label %pv_loop, label %tile_end

tile_end:
  %m_0_n = phi float [%m_0, %ld_bar], [%mn_0, %pv_loop]
  %l_0_n = phi float [%l_0, %ld_bar], [%ln_0, %pv_loop]
  %o_0_n = phi <4 x float> [%o_0, %ld_bar], [%von_0, %pv_loop]
  %m_1_n = phi float [%m_1, %ld_bar], [%mn_1, %pv_loop]
  %l_1_n = phi float [%l_1, %ld_bar], [%ln_1, %pv_loop]
  %o_1_n = phi <4 x float> [%o_1, %ld_bar], [%von_1, %pv_loop]
  %m_2_n = phi float [%m_2, %ld_bar], [%mn_2, %pv_loop]
  %l_2_n = phi float [%l_2, %ld_bar], [%ln_2, %pv_loop]
  %o_2_n = phi <4 x float> [%o_2, %ld_bar], [%von_2, %pv_loop]
  %m_3_n = phi float [%m_3, %ld_bar], [%mn_3, %pv_loop]
  %l_3_n = phi float [%l_3, %ld_bar], [%ln_3, %pv_loop]
  %o_3_n = phi <4 x float> [%o_3, %ld_bar], [%von_3, %pv_loop]
  call void @wg_barrier()
  br label %tnext
tnext:
  %tbn = add nuw i32 %tb, 16
  %ctb = icmp ult i32 %tbn, %t_end
  br i1 %ctb, label %tloop, label %finish

finish:
  %mf_0 = phi float [%m_init, %work], [%m_0_n, %tnext]
  %lf_0 = phi float [%l_init, %work], [%l_0_n, %tnext]
  %of_0 = phi <4 x float> [zeroinitializer, %work], [%o_0_n, %tnext]
  %mf_1 = phi float [%m_init, %work], [%m_1_n, %tnext]
  %lf_1 = phi float [%l_init, %work], [%l_1_n, %tnext]
  %of_1 = phi <4 x float> [zeroinitializer, %work], [%o_1_n, %tnext]
  %mf_2 = phi float [%m_init, %work], [%m_2_n, %tnext]
  %lf_2 = phi float [%l_init, %work], [%l_2_n, %tnext]
  %of_2 = phi <4 x float> [zeroinitializer, %work], [%o_2_n, %tnext]
  %mf_3 = phi float [%m_init, %work], [%m_3_n, %tnext]
  %lf_3 = phi float [%l_init, %work], [%l_3_n, %tnext]
  %of_3 = phi <4 x float> [zeroinitializer, %work], [%o_3_n, %tnext]
  br i1 %act_w, label %store_entry, label %done
store_entry:
  %is_direct = icmp eq i32 %n_splits, 1
  %ns64      = zext i32 %n_splits to i64
  %sp64      = zext i32 %sp to i64
  br label %st_0
st_0:
  br i1 %okj_0, label %st_go_0, label %st_1
st_go_0:
  br i1 %is_direct, label %st_dir_0, label %st_sp_0
st_dir_0:
  %invl_0  = call float @llvm.amdgcn.rcp.f32(float %lf_0)
  %iv0_0   = insertelement <4 x float> undef, float %invl_0, i32 0
  %iv4_0   = shufflevector <4 x float> %iv0_0, <4 x float> undef, <4 x i32> zeroinitializer
  %fv4_0   = fmul <4 x float> %of_0, %iv4_0
  %fa_0    = add nuw i64 %qbase_0, %d4_64
  %fp_0    = getelementptr inbounds float, ptr addrspace(1) %out_direct, i64 %fa_0
  store <4 x float> %fv4_0, ptr addrspace(1) %fp_0, align 16
  br label %st_1
st_sp_0:
  %_bh_0   = mul nuw i64 %bc64_0, 24
  %_bh2_0  = add nuw i64 %_bh_0, %qh64
  %_sw0_0  = mul nuw i64 %_bh2_0, %ns64
  %swg_0   = add nuw i64 %_sw0_0, %sp64
  %pob_0   = shl nuw i64 %swg_0, 7
  %pa_0    = add nuw i64 %pob_0, %d4_64
  %pp_0    = getelementptr inbounds float, ptr addrspace(1) %po, i64 %pa_0
  store <4 x float> %of_0, ptr addrspace(1) %pp_0, align 16
  br i1 %is_l0, label %st_ml_0, label %st_1
st_ml_0:
  %pmp_0   = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %swg_0
  %plp_0   = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %swg_0
  store float %mf_0, ptr addrspace(1) %pmp_0, align 4
  store float %lf_0, ptr addrspace(1) %plp_0, align 4
  br label %st_1
st_1:
  br i1 %okj_1, label %st_go_1, label %st_2
st_go_1:
  br i1 %is_direct, label %st_dir_1, label %st_sp_1
st_dir_1:
  %invl_1  = call float @llvm.amdgcn.rcp.f32(float %lf_1)
  %iv0_1   = insertelement <4 x float> undef, float %invl_1, i32 0
  %iv4_1   = shufflevector <4 x float> %iv0_1, <4 x float> undef, <4 x i32> zeroinitializer
  %fv4_1   = fmul <4 x float> %of_1, %iv4_1
  %fa_1    = add nuw i64 %qbase_1, %d4_64
  %fp_1    = getelementptr inbounds float, ptr addrspace(1) %out_direct, i64 %fa_1
  store <4 x float> %fv4_1, ptr addrspace(1) %fp_1, align 16
  br label %st_2
st_sp_1:
  %_bh_1   = mul nuw i64 %bc64_1, 24
  %_bh2_1  = add nuw i64 %_bh_1, %qh64
  %_sw0_1  = mul nuw i64 %_bh2_1, %ns64
  %swg_1   = add nuw i64 %_sw0_1, %sp64
  %pob_1   = shl nuw i64 %swg_1, 7
  %pa_1    = add nuw i64 %pob_1, %d4_64
  %pp_1    = getelementptr inbounds float, ptr addrspace(1) %po, i64 %pa_1
  store <4 x float> %of_1, ptr addrspace(1) %pp_1, align 16
  br i1 %is_l0, label %st_ml_1, label %st_2
st_ml_1:
  %pmp_1   = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %swg_1
  %plp_1   = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %swg_1
  store float %mf_1, ptr addrspace(1) %pmp_1, align 4
  store float %lf_1, ptr addrspace(1) %plp_1, align 4
  br label %st_2
st_2:
  br i1 %okj_2, label %st_go_2, label %st_3
st_go_2:
  br i1 %is_direct, label %st_dir_2, label %st_sp_2
st_dir_2:
  %invl_2  = call float @llvm.amdgcn.rcp.f32(float %lf_2)
  %iv0_2   = insertelement <4 x float> undef, float %invl_2, i32 0
  %iv4_2   = shufflevector <4 x float> %iv0_2, <4 x float> undef, <4 x i32> zeroinitializer
  %fv4_2   = fmul <4 x float> %of_2, %iv4_2
  %fa_2    = add nuw i64 %qbase_2, %d4_64
  %fp_2    = getelementptr inbounds float, ptr addrspace(1) %out_direct, i64 %fa_2
  store <4 x float> %fv4_2, ptr addrspace(1) %fp_2, align 16
  br label %st_3
st_sp_2:
  %_bh_2   = mul nuw i64 %bc64_2, 24
  %_bh2_2  = add nuw i64 %_bh_2, %qh64
  %_sw0_2  = mul nuw i64 %_bh2_2, %ns64
  %swg_2   = add nuw i64 %_sw0_2, %sp64
  %pob_2   = shl nuw i64 %swg_2, 7
  %pa_2    = add nuw i64 %pob_2, %d4_64
  %pp_2    = getelementptr inbounds float, ptr addrspace(1) %po, i64 %pa_2
  store <4 x float> %of_2, ptr addrspace(1) %pp_2, align 16
  br i1 %is_l0, label %st_ml_2, label %st_3
st_ml_2:
  %pmp_2   = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %swg_2
  %plp_2   = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %swg_2
  store float %mf_2, ptr addrspace(1) %pmp_2, align 4
  store float %lf_2, ptr addrspace(1) %plp_2, align 4
  br label %st_3
st_3:
  br i1 %okj_3, label %st_go_3, label %done
st_go_3:
  br i1 %is_direct, label %st_dir_3, label %st_sp_3
st_dir_3:
  %invl_3  = call float @llvm.amdgcn.rcp.f32(float %lf_3)
  %iv0_3   = insertelement <4 x float> undef, float %invl_3, i32 0
  %iv4_3   = shufflevector <4 x float> %iv0_3, <4 x float> undef, <4 x i32> zeroinitializer
  %fv4_3   = fmul <4 x float> %of_3, %iv4_3
  %fa_3    = add nuw i64 %qbase_3, %d4_64
  %fp_3    = getelementptr inbounds float, ptr addrspace(1) %out_direct, i64 %fa_3
  store <4 x float> %fv4_3, ptr addrspace(1) %fp_3, align 16
  br label %done
st_sp_3:
  %_bh_3   = mul nuw i64 %bc64_3, 24
  %_bh2_3  = add nuw i64 %_bh_3, %qh64
  %_sw0_3  = mul nuw i64 %_bh2_3, %ns64
  %swg_3   = add nuw i64 %_sw0_3, %sp64
  %pob_3   = shl nuw i64 %swg_3, 7
  %pa_3    = add nuw i64 %pob_3, %d4_64
  %pp_3    = getelementptr inbounds float, ptr addrspace(1) %po, i64 %pa_3
  store <4 x float> %of_3, ptr addrspace(1) %pp_3, align 16
  br i1 %is_l0, label %st_ml_3, label %done
st_ml_3:
  %pmp_3   = getelementptr inbounds float, ptr addrspace(1) %pm, i64 %swg_3
  %plp_3   = getelementptr inbounds float, ptr addrspace(1) %pl, i64 %swg_3
  store float %mf_3, ptr addrspace(1) %pmp_3, align 4
  store float %lf_3, ptr addrspace(1) %plp_3, align 4
  br label %done
done:
  ret void
}

declare void @llvm.amdgcn.wave.barrier() #4

@ink2_fk  = internal addrspace(3) global [33 x [136 x half]] undef, align 16
@ink2_fvt = internal addrspace(3) global [129 x [40 x half]] undef, align 16
@ink2_frb = internal addrspace(3) global [96 x [18 x half]] undef, align 16

define internal fastcc void @inkfa2_wg_bar() alwaysinline {
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void asm sideeffect "s_waitcnt lgkmcnt(0)\0As_barrier", "~{memory}"()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

define internal fastcc float @inkfa2_swap16_f32(float %v, i32 %p16_a) alwaysinline {
  %vi = bitcast float %v to i32
  %ri = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %vi)
  %rf = bitcast i32 %ri to float
  ret float %rf
}

define internal fastcc <16 x half> @inkfa2_pack_p16(<8 x half> %mine, i32 %p16_a, i32 %half) alwaysinline {
  %v4 = bitcast <8 x half> %mine to <4 x i32>
  %e0 = extractelement <4 x i32> %v4, i32 0
  %e1 = extractelement <4 x i32> %v4, i32 1
  %e2 = extractelement <4 x i32> %v4, i32 2
  %e3 = extractelement <4 x i32> %v4, i32 3
  %r0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %e0)
  %r1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %e1)
  %r2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %e2)
  %r3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %e3)
  %w0 = insertelement <4 x i32> undef, i32 %r0, i32 0
  %w1 = insertelement <4 x i32> %w0,   i32 %r1, i32 1
  %w2 = insertelement <4 x i32> %w1,   i32 %r2, i32 2
  %w3 = insertelement <4 x i32> %w2,   i32 %r3, i32 3
  %oth = bitcast <4 x i32> %w3 to <8 x half>
  %ish = icmp eq i32 %half, 0
  %ev  = select i1 %ish, <8 x half> %mine, <8 x half> %oth
  %od  = select i1 %ish, <8 x half> %oth,  <8 x half> %mine
  %p16 = shufflevector <8 x half> %ev, <8 x half> %od, <16 x i32> <
      i32 0, i32 8, i32 1, i32 9, i32 2, i32 10, i32 3, i32 11,
      i32 4, i32 12, i32 5, i32 13, i32 6, i32 14, i32 7, i32 15>
  ret <16 x half> %p16
}

; Load 16 Q floats, prescale by (1/sqrt(128)) * log2(e) = 0x3FC0527DC0000000
define internal fastcc <16 x half> @inkfa2_ld_q16(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p, i64 8
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p, i64 12
  %v0 = load <4 x float>, ptr addrspace(1) %p,  align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %s0 = fmul <4 x float> %v0, <float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000>
  %s1 = fmul <4 x float> %v1, <float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000>
  %s2 = fmul <4 x float> %v2, <float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000>
  %s3 = fmul <4 x float> %v3, <float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000, float 0x3FC0527DC0000000>
  %h0 = fptrunc <4 x float> %s0 to <4 x half>
  %h1 = fptrunc <4 x float> %s1 to <4 x half>
  %h2 = fptrunc <4 x float> %s2 to <4 x half>
  %h3 = fptrunc <4 x float> %s3 to <4 x half>
  %a  = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %b  = shufflevector <4 x half> %h2, <4 x half> %h3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %r  = shufflevector <8 x half> %a, <8 x half> %b, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r
}

define internal fastcc <16 x half> @inkfa2_ld_k16_b(ptr addrspace(3) %pb, i32 %off) alwaysinline {
  %p0 = getelementptr inbounds half, ptr addrspace(3) %pb, i32 %off
  %p1 = getelementptr inbounds half, ptr addrspace(3) %p0, i32 8
  %v0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r  = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r
}

define internal fastcc { <8 x float>, <8 x float> } @inkfa2_qk_s(
    <8 x float> %s0, <8 x float> %s1, <16 x half> %qv,
    ptr addrspace(3) %pk0, ptr addrspace(3) %pk1, i32 %off) alwaysinline {
  %k0 = call fastcc <16 x half> @inkfa2_ld_k16_b(ptr addrspace(3) %pk0, i32 %off)
  %k1 = call fastcc <16 x half> @inkfa2_ld_k16_b(ptr addrspace(3) %pk1, i32 %off)
  %n0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0, <16 x half> %qv, <8 x float> %s0)
  %n1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1, <16 x half> %qv, <8 x float> %s1)
  %r0 = insertvalue { <8 x float>, <8 x float> } undef, <8 x float> %n0, 0
  %r1 = insertvalue { <8 x float>, <8 x float> } %r0,   <8 x float> %n1, 1
  ret { <8 x float>, <8 x float> } %r1
}

define internal fastcc <8 x float> @inkfa2_pv_s(
    <8 x float> %o, <8 x float> %a8, <16 x half> %p0, <16 x half> %p1,
    ptr addrspace(3) %pvt0, i32 %d_off) alwaysinline {
  %os = fmul <8 x float> %o, %a8
  %pv0 = getelementptr inbounds half, ptr addrspace(3) %pvt0, i32 %d_off
  %pv1 = getelementptr inbounds half, ptr addrspace(3) %pv0, i32 16
  %v0  = call fastcc <16 x half> @inkfa2_ld_k16_b(ptr addrspace(3) %pv0, i32 0)
  %o1  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0, <16 x half> %p0, <8 x float> %os)
  %v1  = call fastcc <16 x half> @inkfa2_ld_k16_b(ptr addrspace(3) %pv1, i32 0)
  %o2  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1, <16 x half> %p1, <8 x float> %o1)
  ret <8 x float> %o2
}

; Direct in-register dot16(R[q_row], @ink2_frb[idx]) using fdot2 -> ZERO @lds_ink_fp!
define internal fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %idx) alwaysinline {
  %p0 = getelementptr inbounds [96 x [18 x half]], ptr addrspace(3) @ink2_frb, i32 0, i32 %idx, i32 0
  %p1 = getelementptr inbounds half, ptr addrspace(3) %p0, i32 8
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 4
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 4
  %r0 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 0, i32 1>
  %r1 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 2, i32 3>
  %r2 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 4, i32 5>
  %r3 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 6, i32 7>
  %r4 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 8, i32 9>
  %r5 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 10, i32 11>
  %r6 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 12, i32 13>
  %r7 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 14, i32 15>
  %b0 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %b1 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %b2 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %b3 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %b4 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %b5 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %b6 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %b7 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %a0 = call float @llvm.amdgcn.fdot2(<2 x half> %r0, <2 x half> %b0, float 0.0, i1 false)
  %a1 = call float @llvm.amdgcn.fdot2(<2 x half> %r1, <2 x half> %b1, float %a0, i1 false)
  %a2 = call float @llvm.amdgcn.fdot2(<2 x half> %r2, <2 x half> %b2, float %a1, i1 false)
  %a3 = call float @llvm.amdgcn.fdot2(<2 x half> %r3, <2 x half> %b3, float %a2, i1 false)
  %a4 = call float @llvm.amdgcn.fdot2(<2 x half> %r4, <2 x half> %b4, float %a3, i1 false)
  %a5 = call float @llvm.amdgcn.fdot2(<2 x half> %r5, <2 x half> %b5, float %a4, i1 false)
  %a6 = call float @llvm.amdgcn.fdot2(<2 x half> %r6, <2 x half> %b6, float %a5, i1 false)
  %a7 = call float @llvm.amdgcn.fdot2(<2 x half> %r7, <2 x half> %b7, float %a6, i1 false)
  ret float %a7
}

define internal fastcc <8 x float> @inkfa2_add_rb8(<8 x float> %s, <16 x half> %r16, i32 %idx_base) alwaysinline {
  %idx_0 = sub i32 %idx_base, 0
  %ok_0  = icmp ult i32 %idx_0, 96
  %ic_0  = select i1 %ok_0, i32 %idx_0, i32 0
  %d_0   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_0)
  %dm_0  = select i1 %ok_0, float %d_0, float 0.0
  %e_0   = extractelement <8 x float> %s, i32 0
  %su_0  = fadd float %e_0, %dm_0
  %v_0   = insertelement <8 x float> %s, float %su_0, i32 0
  %idx_1 = sub i32 %idx_base, 2
  %ok_1  = icmp ult i32 %idx_1, 96
  %ic_1  = select i1 %ok_1, i32 %idx_1, i32 0
  %d_1   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_1)
  %dm_1  = select i1 %ok_1, float %d_1, float 0.0
  %e_1   = extractelement <8 x float> %v_0, i32 1
  %su_1  = fadd float %e_1, %dm_1
  %v_1   = insertelement <8 x float> %v_0, float %su_1, i32 1
  %idx_2 = sub i32 %idx_base, 4
  %ok_2  = icmp ult i32 %idx_2, 96
  %ic_2  = select i1 %ok_2, i32 %idx_2, i32 0
  %d_2   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_2)
  %dm_2  = select i1 %ok_2, float %d_2, float 0.0
  %e_2   = extractelement <8 x float> %v_1, i32 2
  %su_2  = fadd float %e_2, %dm_2
  %v_2   = insertelement <8 x float> %v_1, float %su_2, i32 2
  %idx_3 = sub i32 %idx_base, 6
  %ok_3  = icmp ult i32 %idx_3, 96
  %ic_3  = select i1 %ok_3, i32 %idx_3, i32 0
  %d_3   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_3)
  %dm_3  = select i1 %ok_3, float %d_3, float 0.0
  %e_3   = extractelement <8 x float> %v_2, i32 3
  %su_3  = fadd float %e_3, %dm_3
  %v_3   = insertelement <8 x float> %v_2, float %su_3, i32 3
  %idx_4 = sub i32 %idx_base, 8
  %ok_4  = icmp ult i32 %idx_4, 96
  %ic_4  = select i1 %ok_4, i32 %idx_4, i32 0
  %d_4   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_4)
  %dm_4  = select i1 %ok_4, float %d_4, float 0.0
  %e_4   = extractelement <8 x float> %v_3, i32 4
  %su_4  = fadd float %e_4, %dm_4
  %v_4   = insertelement <8 x float> %v_3, float %su_4, i32 4
  %idx_5 = sub i32 %idx_base, 10
  %ok_5  = icmp ult i32 %idx_5, 96
  %ic_5  = select i1 %ok_5, i32 %idx_5, i32 0
  %d_5   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_5)
  %dm_5  = select i1 %ok_5, float %d_5, float 0.0
  %e_5   = extractelement <8 x float> %v_4, i32 5
  %su_5  = fadd float %e_5, %dm_5
  %v_5   = insertelement <8 x float> %v_4, float %su_5, i32 5
  %idx_6 = sub i32 %idx_base, 12
  %ok_6  = icmp ult i32 %idx_6, 96
  %ic_6  = select i1 %ok_6, i32 %idx_6, i32 0
  %d_6   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_6)
  %dm_6  = select i1 %ok_6, float %d_6, float 0.0
  %e_6   = extractelement <8 x float> %v_5, i32 6
  %su_6  = fadd float %e_6, %dm_6
  %v_6   = insertelement <8 x float> %v_5, float %su_6, i32 6
  %idx_7 = sub i32 %idx_base, 14
  %ok_7  = icmp ult i32 %idx_7, 96
  %ic_7  = select i1 %ok_7, i32 %idx_7, i32 0
  %d_7   = call fastcc float @inkfa2_rb_dot16(<16 x half> %r16, i32 %ic_7)
  %dm_7  = select i1 %ok_7, float %d_7, float 0.0
  %e_7   = extractelement <8 x float> %v_6, i32 7
  %su_7  = fadd float %e_7, %dm_7
  %v_7   = insertelement <8 x float> %v_6, float %su_7, i32 7
  ret <8 x float> %v_7
}

define internal fastcc <8 x float> @mask_sink8(<8 x float> %s, float %sink, i32 %t0, i32 %qpos, i1 %is_fast, i1 %not_swa) alwaysinline {
  %sk0 = insertelement <8 x float> undef, float %sink, i32 0
  %sk8 = shufflevector <8 x float> %sk0, <8 x float> undef, <8 x i32> zeroinitializer
  %ss  = fsub <8 x float> %s, %sk8
  br i1 %is_fast, label %fast, label %slow
fast:
  ret <8 x float> %ss
slow:
  %tk_0 = add nuw i32 %t0, 0
  %c0_0 = icmp ule i32 %tk_0, %qpos
  %dt_0 = sub i32 %qpos, %tk_0
  %w0_0 = icmp ult i32 %dt_0, 1024
  %sw_0 = or i1 %not_swa, %w0_0
  %ok_0 = and i1 %c0_0, %sw_0
  %e_0  = extractelement <8 x float> %ss, i32 0
  %em_0 = select i1 %ok_0, float %e_0, float 0xFFF0000000000000
  %v_0  = insertelement <8 x float> %ss, float %em_0, i32 0
  %tk_1 = add nuw i32 %t0, 2
  %c0_1 = icmp ule i32 %tk_1, %qpos
  %dt_1 = sub i32 %qpos, %tk_1
  %w0_1 = icmp ult i32 %dt_1, 1024
  %sw_1 = or i1 %not_swa, %w0_1
  %ok_1 = and i1 %c0_1, %sw_1
  %e_1  = extractelement <8 x float> %v_0, i32 1
  %em_1 = select i1 %ok_1, float %e_1, float 0xFFF0000000000000
  %v_1  = insertelement <8 x float> %v_0, float %em_1, i32 1
  %tk_2 = add nuw i32 %t0, 4
  %c0_2 = icmp ule i32 %tk_2, %qpos
  %dt_2 = sub i32 %qpos, %tk_2
  %w0_2 = icmp ult i32 %dt_2, 1024
  %sw_2 = or i1 %not_swa, %w0_2
  %ok_2 = and i1 %c0_2, %sw_2
  %e_2  = extractelement <8 x float> %v_1, i32 2
  %em_2 = select i1 %ok_2, float %e_2, float 0xFFF0000000000000
  %v_2  = insertelement <8 x float> %v_1, float %em_2, i32 2
  %tk_3 = add nuw i32 %t0, 6
  %c0_3 = icmp ule i32 %tk_3, %qpos
  %dt_3 = sub i32 %qpos, %tk_3
  %w0_3 = icmp ult i32 %dt_3, 1024
  %sw_3 = or i1 %not_swa, %w0_3
  %ok_3 = and i1 %c0_3, %sw_3
  %e_3  = extractelement <8 x float> %v_2, i32 3
  %em_3 = select i1 %ok_3, float %e_3, float 0xFFF0000000000000
  %v_3  = insertelement <8 x float> %v_2, float %em_3, i32 3
  %tk_4 = add nuw i32 %t0, 8
  %c0_4 = icmp ule i32 %tk_4, %qpos
  %dt_4 = sub i32 %qpos, %tk_4
  %w0_4 = icmp ult i32 %dt_4, 1024
  %sw_4 = or i1 %not_swa, %w0_4
  %ok_4 = and i1 %c0_4, %sw_4
  %e_4  = extractelement <8 x float> %v_3, i32 4
  %em_4 = select i1 %ok_4, float %e_4, float 0xFFF0000000000000
  %v_4  = insertelement <8 x float> %v_3, float %em_4, i32 4
  %tk_5 = add nuw i32 %t0, 10
  %c0_5 = icmp ule i32 %tk_5, %qpos
  %dt_5 = sub i32 %qpos, %tk_5
  %w0_5 = icmp ult i32 %dt_5, 1024
  %sw_5 = or i1 %not_swa, %w0_5
  %ok_5 = and i1 %c0_5, %sw_5
  %e_5  = extractelement <8 x float> %v_4, i32 5
  %em_5 = select i1 %ok_5, float %e_5, float 0xFFF0000000000000
  %v_5  = insertelement <8 x float> %v_4, float %em_5, i32 5
  %tk_6 = add nuw i32 %t0, 12
  %c0_6 = icmp ule i32 %tk_6, %qpos
  %dt_6 = sub i32 %qpos, %tk_6
  %w0_6 = icmp ult i32 %dt_6, 1024
  %sw_6 = or i1 %not_swa, %w0_6
  %ok_6 = and i1 %c0_6, %sw_6
  %e_6  = extractelement <8 x float> %v_5, i32 6
  %em_6 = select i1 %ok_6, float %e_6, float 0xFFF0000000000000
  %v_6  = insertelement <8 x float> %v_5, float %em_6, i32 6
  %tk_7 = add nuw i32 %t0, 14
  %c0_7 = icmp ule i32 %tk_7, %qpos
  %dt_7 = sub i32 %qpos, %tk_7
  %w0_7 = icmp ult i32 %dt_7, 1024
  %sw_7 = or i1 %not_swa, %w0_7
  %ok_7 = and i1 %c0_7, %sw_7
  %e_7  = extractelement <8 x float> %v_6, i32 7
  %em_7 = select i1 %ok_7, float %e_7, float 0xFFF0000000000000
  %v_7  = insertelement <8 x float> %v_6, float %em_7, i32 7
  ret <8 x float> %v_7
}

define internal fastcc float @inkfa2_max8(<8 x float> %v) alwaysinline {
  %e0 = extractelement <8 x float> %v, i32 0
  %e1 = extractelement <8 x float> %v, i32 1
  %e2 = extractelement <8 x float> %v, i32 2
  %e3 = extractelement <8 x float> %v, i32 3
  %e4 = extractelement <8 x float> %v, i32 4
  %e5 = extractelement <8 x float> %v, i32 5
  %e6 = extractelement <8 x float> %v, i32 6
  %e7 = extractelement <8 x float> %v, i32 7
  %m0 = call float @llvm.maxnum.f32(float %e0, float %e1)
  %m1 = call float @llvm.maxnum.f32(float %e2, float %e3)
  %m2 = call float @llvm.maxnum.f32(float %e4, float %e5)
  %m3 = call float @llvm.maxnum.f32(float %e6, float %e7)
  %m4 = call float @llvm.maxnum.f32(float %m0, float %m1)
  %m5 = call float @llvm.maxnum.f32(float %m2, float %m3)
  %m6 = call float @llvm.maxnum.f32(float %m4, float %m5)
  ret float %m6
}

define internal fastcc { <8 x half>, float } @inkfa2_exp8_f16(<8 x float> %v, float %m) alwaysinline {
  %m0 = insertelement <8 x float> undef, float %m, i32 0
  %m8 = shufflevector <8 x float> %m0, <8 x float> undef, <8 x i32> zeroinitializer
  %d8 = fsub <8 x float> %v, %m8
  %d_0  = extractelement <8 x float> %d8, i32 0
  %ex_0 = call float @llvm.exp2.f32(float %d_0)
  %eh_0 = fptrunc float %ex_0 to half
  %h_0  = insertelement <8 x half> undef, half %eh_0, i32 0
  %d_1  = extractelement <8 x float> %d8, i32 1
  %ex_1 = call float @llvm.exp2.f32(float %d_1)
  %eh_1 = fptrunc float %ex_1 to half
  %h_1  = insertelement <8 x half> %h_0, half %eh_1, i32 1
  %d_2  = extractelement <8 x float> %d8, i32 2
  %ex_2 = call float @llvm.exp2.f32(float %d_2)
  %eh_2 = fptrunc float %ex_2 to half
  %h_2  = insertelement <8 x half> %h_1, half %eh_2, i32 2
  %d_3  = extractelement <8 x float> %d8, i32 3
  %ex_3 = call float @llvm.exp2.f32(float %d_3)
  %eh_3 = fptrunc float %ex_3 to half
  %h_3  = insertelement <8 x half> %h_2, half %eh_3, i32 3
  %d_4  = extractelement <8 x float> %d8, i32 4
  %ex_4 = call float @llvm.exp2.f32(float %d_4)
  %eh_4 = fptrunc float %ex_4 to half
  %h_4  = insertelement <8 x half> %h_3, half %eh_4, i32 4
  %d_5  = extractelement <8 x float> %d8, i32 5
  %ex_5 = call float @llvm.exp2.f32(float %d_5)
  %eh_5 = fptrunc float %ex_5 to half
  %h_5  = insertelement <8 x half> %h_4, half %eh_5, i32 5
  %d_6  = extractelement <8 x float> %d8, i32 6
  %ex_6 = call float @llvm.exp2.f32(float %d_6)
  %eh_6 = fptrunc float %ex_6 to half
  %h_6  = insertelement <8 x half> %h_5, half %eh_6, i32 6
  %d_7  = extractelement <8 x float> %d8, i32 7
  %ex_7 = call float @llvm.exp2.f32(float %d_7)
  %eh_7 = fptrunc float %ex_7 to half
  %h_7  = insertelement <8 x half> %h_6, half %eh_7, i32 7
  %s01 = fadd float %ex_0, %ex_1
  %s23 = fadd float %ex_2, %ex_3
  %s45 = fadd float %ex_4, %ex_5
  %s67 = fadd float %ex_6, %ex_7
  %s03 = fadd float %s01, %s23
  %s47 = fadd float %s45, %s67
  %sum = fadd float %s03, %s47
  %r0  = insertvalue { <8 x half>, float } undef, <8 x half> %h_7, 0
  %r1  = insertvalue { <8 x half>, float } %r0,   float %sum, 1
  ret { <8 x half>, float } %r1
}

define internal fastcc void @inkfa2_load_kv_pair(
    ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, i32 %phys_base,
    i64 %kh128, i64 %ld_d64, i32 %ld_d, i32 %tb, i32 %tloc0, i32 %max_t, i32 %max_t1, i1 %swa_on) alwaysinline {
  %tloc1 = add nuw i32 %tloc0, 1
  %g0    = add nuw i32 %tb, %tloc0
  %g1    = add nuw i32 %tb, %tloc1
  %ok0   = icmp ult i32 %g0, %max_t1
  %ok1   = icmp ult i32 %g1, %max_t1
  %c0    = select i1 %ok0, i32 %g0, i32 %max_t
  %c1    = select i1 %ok1, i32 %g1, i32 %max_t
  %s0_s  = and i32 %c0, 1023
  %s1_s  = and i32 %c1, 1023
  %po0   = and i32 %c0, 63
  %po1   = and i32 %c1, 63
  %s0_g  = add nuw i32 %phys_base, %po0
  %s1_g  = add nuw i32 %phys_base, %po1
  %ks0   = select i1 %swa_on, i32 %s0_s, i32 %s0_g
  %ks1   = select i1 %swa_on, i32 %s1_s, i32 %s1_g
  %ks0_64 = zext i32 %ks0 to i64
  %ks1_64 = zext i32 %ks1 to i64
  %ko0a = shl nuw i64 %ks0_64, 10
  %ko0b = add nuw i64 %ko0a, %kh128
  %ko0  = add nuw i64 %ko0b, %ld_d64
  %ko1a = shl nuw i64 %ks1_64, 10
  %ko1b = add nuw i64 %ko1a, %kh128
  %ko1  = add nuw i64 %ko1b, %ld_d64
  %pk0  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %ko0
  %pk1  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %ko1
  %pv0  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %ko0
  %pv1  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %ko1
  %kv0  = load <8 x half>, ptr addrspace(1) %pk0, align 16
  %kv1  = load <8 x half>, ptr addrspace(1) %pk1, align 16
  %vv0  = load <8 x half>, ptr addrspace(1) %pv0, align 16
  %vv1  = load <8 x half>, ptr addrspace(1) %pv1, align 16
  %lk0  = getelementptr inbounds [33 x [136 x half]], ptr addrspace(3) @ink2_fk, i32 0, i32 %tloc0, i32 %ld_d
  %lk1  = getelementptr inbounds [33 x [136 x half]], ptr addrspace(3) @ink2_fk, i32 0, i32 %tloc1, i32 %ld_d
  store <8 x half> %kv0, ptr addrspace(3) %lk0, align 16
  store <8 x half> %kv1, ptr addrspace(3) %lk1, align 16
  %lp_b = getelementptr inbounds [129 x [40 x half]], ptr addrspace(3) @ink2_fvt, i32 0, i32 %ld_d, i32 %tloc0
  %ve0_0 = extractelement <8 x half> %vv0, i32 0
  %ve1_0 = extractelement <8 x half> %vv1, i32 0
  %vp0_0 = insertelement <2 x half> undef, half %ve0_0, i32 0
  %vp1_0 = insertelement <2 x half> %vp0_0, half %ve1_0, i32 1
  %lp_0  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 0
  store <2 x half> %vp1_0, ptr addrspace(3) %lp_0, align 4
  %ve0_1 = extractelement <8 x half> %vv0, i32 1
  %ve1_1 = extractelement <8 x half> %vv1, i32 1
  %vp0_1 = insertelement <2 x half> undef, half %ve0_1, i32 0
  %vp1_1 = insertelement <2 x half> %vp0_1, half %ve1_1, i32 1
  %lp_1  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 40
  store <2 x half> %vp1_1, ptr addrspace(3) %lp_1, align 4
  %ve0_2 = extractelement <8 x half> %vv0, i32 2
  %ve1_2 = extractelement <8 x half> %vv1, i32 2
  %vp0_2 = insertelement <2 x half> undef, half %ve0_2, i32 0
  %vp1_2 = insertelement <2 x half> %vp0_2, half %ve1_2, i32 1
  %lp_2  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 80
  store <2 x half> %vp1_2, ptr addrspace(3) %lp_2, align 4
  %ve0_3 = extractelement <8 x half> %vv0, i32 3
  %ve1_3 = extractelement <8 x half> %vv1, i32 3
  %vp0_3 = insertelement <2 x half> undef, half %ve0_3, i32 0
  %vp1_3 = insertelement <2 x half> %vp0_3, half %ve1_3, i32 1
  %lp_3  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 120
  store <2 x half> %vp1_3, ptr addrspace(3) %lp_3, align 4
  %ve0_4 = extractelement <8 x half> %vv0, i32 4
  %ve1_4 = extractelement <8 x half> %vv1, i32 4
  %vp0_4 = insertelement <2 x half> undef, half %ve0_4, i32 0
  %vp1_4 = insertelement <2 x half> %vp0_4, half %ve1_4, i32 1
  %lp_4  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 160
  store <2 x half> %vp1_4, ptr addrspace(3) %lp_4, align 4
  %ve0_5 = extractelement <8 x half> %vv0, i32 5
  %ve1_5 = extractelement <8 x half> %vv1, i32 5
  %vp0_5 = insertelement <2 x half> undef, half %ve0_5, i32 0
  %vp1_5 = insertelement <2 x half> %vp0_5, half %ve1_5, i32 1
  %lp_5  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 200
  store <2 x half> %vp1_5, ptr addrspace(3) %lp_5, align 4
  %ve0_6 = extractelement <8 x half> %vv0, i32 6
  %ve1_6 = extractelement <8 x half> %vv1, i32 6
  %vp0_6 = insertelement <2 x half> undef, half %ve0_6, i32 0
  %vp1_6 = insertelement <2 x half> %vp0_6, half %ve1_6, i32 1
  %lp_6  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 240
  store <2 x half> %vp1_6, ptr addrspace(3) %lp_6, align 4
  %ve0_7 = extractelement <8 x half> %vv0, i32 7
  %ve1_7 = extractelement <8 x half> %vv1, i32 7
  %vp0_7 = insertelement <2 x half> undef, half %ve0_7, i32 0
  %vp1_7 = insertelement <2 x half> %vp0_7, half %ve1_7, i32 1
  %lp_7  = getelementptr inbounds half, ptr addrspace(3) %lp_b, i32 280
  store <2 x half> %vp1_7, ptr addrspace(3) %lp_7, align 4
  ret void
}

define internal fastcc void @inkfa2_st_o16(ptr addrspace(1) %out, i64 %q_off, <8 x float> %o, float %inv_l, i32 %d0, i32 %half) alwaysinline {
  %i0 = insertelement <8 x float> undef, float %inv_l, i32 0
  %i8 = shufflevector <8 x float> %i0, <8 x float> undef, <8 x i32> zeroinitializer
  %ov = fmul <8 x float> %o, %i8
  %d_base = add nuw i32 %d0, %half
  %db64 = zext i32 %d_base to i64
  %off0 = add nuw i64 %q_off, %db64
  %p0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %off0
  %e0 = extractelement <8 x float> %ov, i32 0
  store float %e0, ptr addrspace(1) %p0, align 4
  %e1 = extractelement <8 x float> %ov, i32 1
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 2
  store float %e1, ptr addrspace(1) %p1, align 4
  %e2 = extractelement <8 x float> %ov, i32 2
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 4
  store float %e2, ptr addrspace(1) %p2, align 4
  %e3 = extractelement <8 x float> %ov, i32 3
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 6
  store float %e3, ptr addrspace(1) %p3, align 4
  %e4 = extractelement <8 x float> %ov, i32 4
  %p4 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 8
  store float %e4, ptr addrspace(1) %p4, align 4
  %e5 = extractelement <8 x float> %ov, i32 5
  %p5 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 10
  store float %e5, ptr addrspace(1) %p5, align 4
  %e6 = extractelement <8 x float> %ov, i32 6
  %p6 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 12
  store float %e6, ptr addrspace(1) %p6, align 4
  %e7 = extractelement <8 x float> %ov, i32 7
  %p7 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 14
  store float %e7, ptr addrspace(1) %p7, align 4
  ret void
}

; Drop-in replacement for @ink_attn_flash_wmma_w32!
; Grid = (n_qt * 8) * 192, WG = 192 (6 waves = 2 Q-tiles x 3 GQA heads!)
; kh-OUTER swizzle (14 MB/kh = 100% MALL hit!), S^T = K @ Q^T / O^T = V^T @ P^T (ZERO softmax LDS!), 20.5 KB LDS = 3 WGs/CU!



define internal fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 %d0, i32 %half) alwaysinline {
  %d_base = add nuw i32 %d0, %half
  %db64   = zext i32 %d_base to i64
  %off0   = add nuw i64 %q_off, %db64
  %pb     = getelementptr inbounds float, ptr addrspace(1) %out, i64 %off0
  %p0 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 0
  %e0 = load float, ptr addrspace(1) %p0, align 4
  %v0 = insertelement <8 x float> undef, float %e0, i32 0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 2
  %e1 = load float, ptr addrspace(1) %p1, align 4
  %v1 = insertelement <8 x float> %v0, float %e1, i32 1
  %p2 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 4
  %e2 = load float, ptr addrspace(1) %p2, align 4
  %v2 = insertelement <8 x float> %v1, float %e2, i32 2
  %p3 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 6
  %e3 = load float, ptr addrspace(1) %p3, align 4
  %v3 = insertelement <8 x float> %v2, float %e3, i32 3
  %p4 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 8
  %e4 = load float, ptr addrspace(1) %p4, align 4
  %v4 = insertelement <8 x float> %v3, float %e4, i32 4
  %p5 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 10
  %e5 = load float, ptr addrspace(1) %p5, align 4
  %v5 = insertelement <8 x float> %v4, float %e5, i32 5
  %p6 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 12
  %e6 = load float, ptr addrspace(1) %p6, align 4
  %v6 = insertelement <8 x float> %v5, float %e6, i32 6
  %p7 = getelementptr inbounds float, ptr addrspace(1) %pb, i64 14
  %e7 = load float, ptr addrspace(1) %p7, align 4
  %v7 = insertelement <8 x float> %v6, float %e7, i32 7
  ret <8 x float> %v7
}

@inkfa2_db_k = internal addrspace(3) global [2 x [32 x [16 x <8 x half>]]] undef, align 16
@inkfa2_db_v = internal addrspace(3) global [2 x [128 x [4 x <8 x half>]]] undef, align 16

define internal fastcc <16 x half> @inkfa2_db_ld_k16(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [32 x [16 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_k, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [32 x [16 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_k, i32 0, i32 %buf, i32 %r, i32 %c1
  %v0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @inkfa2_db_ld_v16(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %r, i32 %c1
  %v0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

%kv4_t = type { <8 x half>, <8 x half>, <8 x half>, <8 x half> }

define internal fastcc %kv4_t @inkfa2_db_fetch_kv(
    ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, ptr addrspace(1) %page_table,
    i32 %tb, i64 %kh128, i64 %ld_d64, i32 %ld_t_cl) alwaysinline {
  %pgi  = lshr i32 %tb, 6
  %p64  = zext i32 %pgi to i64
  %ptp  = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %p64
  %php  = load i32, ptr addrspace(1) %ptp, align 4
  %pb   = shl nuw i32 %php, 6
  %t0_p = add nuw i32 %tb, %ld_t_cl
  %t1_p = add nuw i32 %t0_p, 1
  %k0_i = and i32 %t0_p, 63
  %k1_i = and i32 %t1_p, 63
  %kp0  = or i32 %pb, %k0_i
  %kp1  = or i32 %pb, %k1_i
  %kp06 = zext i32 %kp0 to i64
  %kp16 = zext i32 %kp1 to i64
  %kr0  = shl nuw i64 %kp06, 10
  %kr1  = shl nuw i64 %kp16, 10
  %b0   = add nuw i64 %kr0, %kh128
  %b1   = add nuw i64 %kr1, %kh128
  %o0   = add nuw i64 %b0, %ld_d64
  %o1   = add nuw i64 %b1, %ld_d64
  %pk0  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %o0
  %pk1  = getelementptr inbounds half, ptr addrspace(1) %k_cache, i64 %o1
  %pv0  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %o0
  %pv1  = getelementptr inbounds half, ptr addrspace(1) %v_cache, i64 %o1
  %k0   = load <8 x half>, ptr addrspace(1) %pk0, align 16
  %k1   = load <8 x half>, ptr addrspace(1) %pk1, align 16
  %v0   = load <8 x half>, ptr addrspace(1) %pv0, align 16
  %v1   = load <8 x half>, ptr addrspace(1) %pv1, align 16
  %r0   = insertvalue %kv4_t undef, <8 x half> %k0, 0
  %r1   = insertvalue %kv4_t %r0,   <8 x half> %k1, 1
  %r2   = insertvalue %kv4_t %r1,   <8 x half> %v0, 2
  %r3   = insertvalue %kv4_t %r2,   <8 x half> %v1, 3
  ret %kv4_t %r3
}

define internal fastcc void @inkfa2_db_store_kv(
    %kv4_t %kv, i32 %buf, i1 %has_kv, i32 %ld_t0, i32 %ld_d8, i32 %ld_d) alwaysinline {
  br i1 %has_kv, label %do, label %ret
do:
  %k0   = extractvalue %kv4_t %kv, 0
  %k1   = extractvalue %kv4_t %kv, 1
  %v0   = extractvalue %kv4_t %kv, 2
  %v1   = extractvalue %kv4_t %kv, 3
  %ld_t1 = add nuw i32 %ld_t0, 1
  %lt0_s = lshr i32 %ld_t0, 1
  %k_sw = and i32 %lt0_s, 3
  %kc   = xor i32 %ld_d8, %k_sw
  %lk0  = getelementptr inbounds [2 x [32 x [16 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_k, i32 0, i32 %buf, i32 %ld_t0, i32 %kc
  %lk1  = getelementptr inbounds [2 x [32 x [16 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_k, i32 0, i32 %buf, i32 %ld_t1, i32 %kc
  store <8 x half> %k0, ptr addrspace(3) %lk0, align 16
  store <8 x half> %k1, ptr addrspace(3) %lk1, align 16

  %tc   = lshr i32 %ld_t0, 3    ; 0..3 (which 8-half chunk of 32)
  %ti   = and i32 %ld_t0, 7     ; 0, 2, 4, 6 (offset within 8-half chunk)
  %d_hi = and i32 %ld_d8, 3     ; (ld_d >> 3) & 3
  %ve0_0 = extractelement <8 x half> %v0, i32 0
  %ve1_0 = extractelement <8 x half> %v1, i32 0
  %vp0_0 = insertelement <2 x half> undef, half %ve0_0, i32 0
  %vp1_0 = insertelement <2 x half> %vp0_0, half %ve1_0, i32 1
  %vd_0  = add nuw i32 %ld_d, 0
  %vsw_0 = xor i32 %d_hi, 0
  %vch_0 = xor i32 %tc, %vsw_0
  %lp_0  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_0, i32 %vch_0
  %lph_0 = getelementptr inbounds half, ptr addrspace(3) %lp_0, i32 %ti
  store <2 x half> %vp1_0, ptr addrspace(3) %lph_0, align 4
  %ve0_1 = extractelement <8 x half> %v0, i32 1
  %ve1_1 = extractelement <8 x half> %v1, i32 1
  %vp0_1 = insertelement <2 x half> undef, half %ve0_1, i32 0
  %vp1_1 = insertelement <2 x half> %vp0_1, half %ve1_1, i32 1
  %vd_1  = add nuw i32 %ld_d, 1
  %vsw_1 = xor i32 %d_hi, 0
  %vch_1 = xor i32 %tc, %vsw_1
  %lp_1  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_1, i32 %vch_1
  %lph_1 = getelementptr inbounds half, ptr addrspace(3) %lp_1, i32 %ti
  store <2 x half> %vp1_1, ptr addrspace(3) %lph_1, align 4
  %ve0_2 = extractelement <8 x half> %v0, i32 2
  %ve1_2 = extractelement <8 x half> %v1, i32 2
  %vp0_2 = insertelement <2 x half> undef, half %ve0_2, i32 0
  %vp1_2 = insertelement <2 x half> %vp0_2, half %ve1_2, i32 1
  %vd_2  = add nuw i32 %ld_d, 2
  %vsw_2 = xor i32 %d_hi, 1
  %vch_2 = xor i32 %tc, %vsw_2
  %lp_2  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_2, i32 %vch_2
  %lph_2 = getelementptr inbounds half, ptr addrspace(3) %lp_2, i32 %ti
  store <2 x half> %vp1_2, ptr addrspace(3) %lph_2, align 4
  %ve0_3 = extractelement <8 x half> %v0, i32 3
  %ve1_3 = extractelement <8 x half> %v1, i32 3
  %vp0_3 = insertelement <2 x half> undef, half %ve0_3, i32 0
  %vp1_3 = insertelement <2 x half> %vp0_3, half %ve1_3, i32 1
  %vd_3  = add nuw i32 %ld_d, 3
  %vsw_3 = xor i32 %d_hi, 1
  %vch_3 = xor i32 %tc, %vsw_3
  %lp_3  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_3, i32 %vch_3
  %lph_3 = getelementptr inbounds half, ptr addrspace(3) %lp_3, i32 %ti
  store <2 x half> %vp1_3, ptr addrspace(3) %lph_3, align 4
  %ve0_4 = extractelement <8 x half> %v0, i32 4
  %ve1_4 = extractelement <8 x half> %v1, i32 4
  %vp0_4 = insertelement <2 x half> undef, half %ve0_4, i32 0
  %vp1_4 = insertelement <2 x half> %vp0_4, half %ve1_4, i32 1
  %vd_4  = add nuw i32 %ld_d, 4
  %vsw_4 = xor i32 %d_hi, 2
  %vch_4 = xor i32 %tc, %vsw_4
  %lp_4  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_4, i32 %vch_4
  %lph_4 = getelementptr inbounds half, ptr addrspace(3) %lp_4, i32 %ti
  store <2 x half> %vp1_4, ptr addrspace(3) %lph_4, align 4
  %ve0_5 = extractelement <8 x half> %v0, i32 5
  %ve1_5 = extractelement <8 x half> %v1, i32 5
  %vp0_5 = insertelement <2 x half> undef, half %ve0_5, i32 0
  %vp1_5 = insertelement <2 x half> %vp0_5, half %ve1_5, i32 1
  %vd_5  = add nuw i32 %ld_d, 5
  %vsw_5 = xor i32 %d_hi, 2
  %vch_5 = xor i32 %tc, %vsw_5
  %lp_5  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_5, i32 %vch_5
  %lph_5 = getelementptr inbounds half, ptr addrspace(3) %lp_5, i32 %ti
  store <2 x half> %vp1_5, ptr addrspace(3) %lph_5, align 4
  %ve0_6 = extractelement <8 x half> %v0, i32 6
  %ve1_6 = extractelement <8 x half> %v1, i32 6
  %vp0_6 = insertelement <2 x half> undef, half %ve0_6, i32 0
  %vp1_6 = insertelement <2 x half> %vp0_6, half %ve1_6, i32 1
  %vd_6  = add nuw i32 %ld_d, 6
  %vsw_6 = xor i32 %d_hi, 3
  %vch_6 = xor i32 %tc, %vsw_6
  %lp_6  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_6, i32 %vch_6
  %lph_6 = getelementptr inbounds half, ptr addrspace(3) %lp_6, i32 %ti
  store <2 x half> %vp1_6, ptr addrspace(3) %lph_6, align 4
  %ve0_7 = extractelement <8 x half> %v0, i32 7
  %ve1_7 = extractelement <8 x half> %v1, i32 7
  %vp0_7 = insertelement <2 x half> undef, half %ve0_7, i32 0
  %vp1_7 = insertelement <2 x half> %vp0_7, half %ve1_7, i32 1
  %vd_7  = add nuw i32 %ld_d, 7
  %vsw_7 = xor i32 %d_hi, 3
  %vch_7 = xor i32 %tc, %vsw_7
  %lp_7  = getelementptr inbounds [2 x [128 x [4 x <8 x half>]]], ptr addrspace(3) @inkfa2_db_v, i32 0, i32 %buf, i32 %vd_7, i32 %vch_7
  %lph_7 = getelementptr inbounds half, ptr addrspace(3) %lp_7, i32 %ti
  store <2 x half> %vp1_7, ptr addrspace(3) %lph_7, align 4
  br label %ret
ret:
  ret void
}



define internal fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p, i64 8
  %h0 = load <8 x half>, ptr addrspace(1) %p, align 16
  %h1 = load <8 x half>, ptr addrspace(1) %p1, align 16
  %k0 = fmul <8 x half> %h0, <half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028>
  %k1 = fmul <8 x half> %h1, <half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028>
  %r16 = shufflevector <8 x half> %k0, <8 x half> %k1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define amdgpu_kernel void @ink_attn_flash_gl_fast_w32(
    ptr addrspace(1) noalias readonly %Q,
    ptr addrspace(1) noalias readonly %sinks,
    ptr addrspace(1) noalias readonly %k_cache,
    ptr addrspace(1) noalias readonly %v_cache,
    ptr addrspace(1) noalias readonly %page_table,
    ptr addrspace(1) noalias writeonly %out,
    ptr addrspace(1) noalias writeonly %pm_out,
    ptr addrspace(1) noalias writeonly %pl_out,
    i32 %base_pos, i32 %B) #10 {
entry:
  %wg    = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %p16_x = xor i32 %lane, 16
  %p16_a = shl nuw i32 %p16_x, 2
  %nqt0  = add nuw i32 %B, 63
  %nqt   = lshr i32 %nqt0, 6
  %nqt1  = sub nuw i32 %nqt, 1
  %qt_r  = lshr i32 %wg, 3
  %qt    = sub nuw i32 %nqt1, %qt_r
  %kh    = and i32 %wg, 7
  %w_tok = udiv i32 %wave, 3
  %sub_h = urem i32 %wave, 3
  %kh3   = mul nuw i32 %kh, 3
  %qh    = add nuw i32 %kh3, %sub_h
  %q_wg0 = shl nuw i32 %qt, 6
  %w16   = shl nuw i32 %w_tok, 4
  %q_b0  = add nuw i32 %q_wg0, %w16
  %Bm1   = sub nuw i32 %B, 1
  %qh64  = zext i32 %qh to i64
  %qh128 = shl nuw i64 %qh64, 7
  %kh64  = zext i32 %kh to i64
  %kh128 = shl nuw i64 %kh64, 7
  %q_row = add nuw i32 %q_b0, %l16
  %q_ok  = icmp ult i32 %q_row, %B
  %q_cl  = select i1 %q_ok, i32 %q_row, i32 %Bm1
  %q_cl64 = zext i32 %q_cl to i64

  %_qo0  = mul nuw i64 %q_cl64, 3072
  %q_off = add nuw i64 %_qo0, %qh128
  %pq0   = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %q_off
  %pq_0 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 0
  %q0   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_0)
  %pq_1 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 16
  %q1   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_1)
  %pq_2 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 32
  %q2   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_2)
  %pq_3 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 48
  %q3   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_3)
  %pq_4 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 64
  %q4   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_4)
  %pq_5 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 80
  %q5   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_5)
  %pq_6 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 96
  %q6   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_6)
  %pq_7 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 112
  %q7   = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq_7)
  %_sk0  = mul nuw i64 %q_cl64, 24
  %_sk1  = add nuw i64 %_sk0, %qh64
  %_skp  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sk1
  %sk_r  = load float, ptr addrspace(1) %_skp, align 4
  %sink  = fmul float %sk_r, 0x3FF7154760000000

  %p_wg0    = add nuw i32 %base_pos, %q_wg0
  %has_far  = icmp uge i32 %p_wg0, 1056
  %fe_raw   = sub i32 %p_wg0, 1024
  %fe_a     = and i32 %fe_raw, -32
  %fast_end = select i1 %has_far, i32 %fe_a, i32 0
  %has_work = icmp ugt i32 %fast_end, 0
  br i1 %has_work, label %do_pre, label %early_zero
early_zero:
  br i1 %q_ok, label %ez_w, label %done_gl
ez_w:
  %ez_m = getelementptr inbounds float, ptr addrspace(1) %pm_out, i64 %_sk1
  %ez_l = getelementptr inbounds float, ptr addrspace(1) %pl_out, i64 %_sk1
  store float 0.0, ptr addrspace(1) %ez_m, align 4
  store float 1.0, ptr addrspace(1) %ez_l, align 4
  br label %z_lp
z_lp:
  %zi  = phi i32 [ 0, %ez_w ], [ %zi_n, %z_lp ]
  %z2  = shl nuw i32 %zi, 1
  %zd  = add nuw i32 %z2, %half
  %z64 = zext i32 %zd to i64
  %zof = add nuw i64 %q_off, %z64
  %pz  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %zof
  store float 0.0, ptr addrspace(1) %pz, align 4
  %zi_n = add nuw i32 %zi, 1
  %zc   = icmp ult i32 %zi_n, 64
  br i1 %zc, label %z_lp, label %z_done, !llvm.loop !0
z_done:
  br label %done_gl
do_pre:

  %has_kv  = icmp ult i32 %tid, 256
  %ld_tg   = lshr i32 %tid, 4
  %ld_t0   = shl nuw i32 %ld_tg, 1
  %ld_t_cl = select i1 %has_kv, i32 %ld_t0, i32 0
  %ld_d8   = and i32 %tid, 15
  %ld_d    = shl nuw i32 %ld_d8, 3
  %ld_d64  = zext i32 %ld_d to i64
  %l16_hi  = add nuw i32 %l16, 16
  %l16_s = lshr i32 %l16, 1
  %k_rsw = and i32 %l16_s, 3

  ; Prologue: fetch & store tb=0 into buf=0!
  %kv_p0 = call fastcc %kv4_t @inkfa2_db_fetch_kv(ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, ptr addrspace(1) %page_table, i32 0, i64 %kh128, i64 %ld_d64, i32 %ld_t_cl)
  call fastcc void @inkfa2_db_store_kv(%kv4_t %kv_p0, i32 0, i1 %has_kv, i32 %ld_t0, i32 %ld_d8, i32 %ld_d)
  call fastcc void @inkfa2_wg_bar()
  br label %t_fast

t_fast:
  %ftb  = phi i32 [0, %do_pre], [%ftb_n, %gl_pv_go]
  %bufc = phi i32 [0, %do_pre], [%bufn, %gl_pv_go]
  %fm   = phi float [0.0, %do_pre], [%fm_n, %gl_pv_go]
  %fl   = phi float [1.0, %do_pre], [%fl_n, %gl_pv_go]
  %fo0 = phi <8 x float> [zeroinitializer, %do_pre], [%fo0_n, %gl_pv_go]
  %fo1 = phi <8 x float> [zeroinitializer, %do_pre], [%fo1_n, %gl_pv_go]
  %fo2 = phi <8 x float> [zeroinitializer, %do_pre], [%fo2_n, %gl_pv_go]
  %fo3 = phi <8 x float> [zeroinitializer, %do_pre], [%fo3_n, %gl_pv_go]
  %fo4 = phi <8 x float> [zeroinitializer, %do_pre], [%fo4_n, %gl_pv_go]
  %fo5 = phi <8 x float> [zeroinitializer, %do_pre], [%fo5_n, %gl_pv_go]
  %fo6 = phi <8 x float> [zeroinitializer, %do_pre], [%fo6_n, %gl_pv_go]
  %fo7 = phi <8 x float> [zeroinitializer, %do_pre], [%fo7_n, %gl_pv_go]
  %bufn  = xor i32 %bufc, 1
  %ftb_n = add nuw i32 %ftb, 32
  ; PREFETCH next K/V tile BEFORE the 32 WMMAs (100% DRAM/WMMA OVERLAP!!)
  %fmore = icmp ult i32 %ftb_n, %fast_end
  %tb_pf = select i1 %fmore, i32 %ftb_n, i32 %ftb
  %kv_nx = call fastcc %kv4_t @inkfa2_db_fetch_kv(ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, ptr addrspace(1) %page_table, i32 %tb_pf, i64 %kh128, i64 %ld_d64, i32 %ld_t_cl)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %kc0_0 = xor i32 0, %k_rsw
  %kc1_0 = xor i32 1, %k_rsw
  %kc0_1 = xor i32 2, %k_rsw
  %kc1_1 = xor i32 3, %k_rsw
  %kc0_2 = xor i32 4, %k_rsw
  %kc1_2 = xor i32 5, %k_rsw
  %kc0_3 = xor i32 6, %k_rsw
  %kc1_3 = xor i32 7, %k_rsw
  %kc0_4 = xor i32 8, %k_rsw
  %kc1_4 = xor i32 9, %k_rsw
  %kc0_5 = xor i32 10, %k_rsw
  %kc1_5 = xor i32 11, %k_rsw
  %kc0_6 = xor i32 12, %k_rsw
  %kc1_6 = xor i32 13, %k_rsw
  %kc0_7 = xor i32 14, %k_rsw
  %kc1_7 = xor i32 15, %k_rsw
  %k0_0 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_0, i32 %kc1_0)
  %k1_0 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_0, i32 %kc1_0)
  %k0_1 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_1, i32 %kc1_1)
  %k1_1 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_1, i32 %kc1_1)
  %fs0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_0, <16 x half> %q0, <8 x float> zeroinitializer)
  %fs1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_0, <16 x half> %q0, <8 x float> zeroinitializer)
  %k0_2 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_2, i32 %kc1_2)
  %k1_2 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_2, i32 %kc1_2)
  %fs0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_1, <16 x half> %q1, <8 x float> %fs0_0)
  %fs1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_1, <16 x half> %q1, <8 x float> %fs1_0)
  %k0_3 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_3, i32 %kc1_3)
  %k1_3 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_3, i32 %kc1_3)
  %fs0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_2, <16 x half> %q2, <8 x float> %fs0_1)
  %fs1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_2, <16 x half> %q2, <8 x float> %fs1_1)
  %k0_4 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_4, i32 %kc1_4)
  %k1_4 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_4, i32 %kc1_4)
  %fs0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_3, <16 x half> %q3, <8 x float> %fs0_2)
  %fs1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_3, <16 x half> %q3, <8 x float> %fs1_2)
  %k0_5 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_5, i32 %kc1_5)
  %k1_5 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_5, i32 %kc1_5)
  %fs0_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_4, <16 x half> %q4, <8 x float> %fs0_3)
  %fs1_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_4, <16 x half> %q4, <8 x float> %fs1_3)
  %k0_6 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_6, i32 %kc1_6)
  %k1_6 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_6, i32 %kc1_6)
  %fs0_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_5, <16 x half> %q5, <8 x float> %fs0_4)
  %fs1_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_5, <16 x half> %q5, <8 x float> %fs1_4)
  %k0_7 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16,    i32 %kc0_7, i32 %kc1_7)
  %k1_7 = call fastcc <16 x half> @inkfa2_db_ld_k16(i32 %bufc, i32 %l16_hi, i32 %kc0_7, i32 %kc1_7)
  %fs0_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_6, <16 x half> %q6, <8 x float> %fs0_5)
  %fs1_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_6, <16 x half> %q6, <8 x float> %fs1_5)
  %fs0_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k0_7, <16 x half> %q7, <8 x float> %fs0_6)
  %fs1_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %k1_7, <16 x half> %q7, <8 x float> %fs1_6)
  %fsk0  = insertelement <8 x float> undef, float %sink, i32 0
  %fsk8  = shufflevector <8 x float> %fsk0, <8 x float> undef, <8 x i32> zeroinitializer
  %fsc0  = fsub <8 x float> %fs0_7, %fsk8
  %fsc1  = fsub <8 x float> %fs1_7, %fsk8
  %flm0  = call fastcc float @inkfa2_max8(<8 x float> %fsc0)
  %flm1  = call fastcc float @inkfa2_max8(<8 x float> %fsc1)
  %flm01 = call float @llvm.maxnum.f32(float %flm0, float %flm1)
  %flm_o = call fastcc float @inkfa2_swap16_f32(float %flm01, i32 %p16_a)
  %ftm_b = call float @llvm.maxnum.f32(float %flm01, float %flm_o)
  %fm_n  = call float @llvm.maxnum.f32(float %fm, float %ftm_b)
  %fdm   = fsub float %fm, %fm_n
  %fal   = call float @llvm.exp2.f32(float %fdm)
  %fep0  = call fastcc { <8 x half>, float } @inkfa2_exp8_f16(<8 x float> %fsc0, float %fm_n)
  %fep1  = call fastcc { <8 x half>, float } @inkfa2_exp8_f16(<8 x float> %fsc1, float %fm_n)
  %fp0h  = extractvalue { <8 x half>, float } %fep0, 0
  %fls0  = extractvalue { <8 x half>, float } %fep0, 1
  %fp1h  = extractvalue { <8 x half>, float } %fep1, 0
  %fls1  = extractvalue { <8 x half>, float } %fep1, 1
  %fls01 = fadd float %fls0, %fls1
  %fls_o = call fastcc float @inkfa2_swap16_f32(float %fls01, i32 %p16_a)
  %fls_t = fadd float %fls01, %fls_o
  %fl_n  = call float @llvm.fma.f32(float %fl, float %fal, float %fls_t)
  %fp0   = call fastcc <16 x half> @inkfa2_pack_p16(<8 x half> %fp0h, i32 %p16_a, i32 %half)
  %fp1   = call fastcc <16 x half> @inkfa2_pack_p16(<8 x half> %fp1h, i32 %p16_a, i32 %half)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %fneed_sc = fcmp one float %fm_n, %fm
  br i1 %fneed_sc, label %gl_pv_sc, label %gl_pv_go
gl_pv_sc:
  %fa0   = insertelement <8 x float> undef, float %fal, i32 0
  %fa8   = shufflevector <8 x float> %fa0, <8 x float> undef, <8 x i32> zeroinitializer
  %fsc_0 = fmul <8 x float> %fo0, %fa8
  %fsc_1 = fmul <8 x float> %fo1, %fa8
  %fsc_2 = fmul <8 x float> %fo2, %fa8
  %fsc_3 = fmul <8 x float> %fo3, %fa8
  %fsc_4 = fmul <8 x float> %fo4, %fa8
  %fsc_5 = fmul <8 x float> %fo5, %fa8
  %fsc_6 = fmul <8 x float> %fo6, %fa8
  %fsc_7 = fmul <8 x float> %fo7, %fa8
  br label %gl_pv_go
gl_pv_go:
  %os_0  = phi <8 x float> [ %fo0, %t_fast ], [ %fsc_0, %gl_pv_sc ]
  %os_1  = phi <8 x float> [ %fo1, %t_fast ], [ %fsc_1, %gl_pv_sc ]
  %os_2  = phi <8 x float> [ %fo2, %t_fast ], [ %fsc_2, %gl_pv_sc ]
  %os_3  = phi <8 x float> [ %fo3, %t_fast ], [ %fsc_3, %gl_pv_sc ]
  %os_4  = phi <8 x float> [ %fo4, %t_fast ], [ %fsc_4, %gl_pv_sc ]
  %os_5  = phi <8 x float> [ %fo5, %t_fast ], [ %fsc_5, %gl_pv_sc ]
  %os_6  = phi <8 x float> [ %fo6, %t_fast ], [ %fsc_6, %gl_pv_sc ]
  %os_7  = phi <8 x float> [ %fo7, %t_fast ], [ %fsc_7, %gl_pv_sc ]
  %vsh_e = lshr i32 %l16, 3
  %vhm_e = and i32 %vsh_e, 3
  %vsw_e = xor i32 %vhm_e, %k_rsw
  %vc_0  = xor i32 0, %vsw_e
  %vc_1  = xor i32 1, %vsw_e
  %vc_2  = xor i32 2, %vsw_e
  %vc_3  = xor i32 3, %vsw_e
  ; Phase 1: ALL 8 fp0 WMMAs (0 back-to-back RAW accumulator hazards!)
  %vr_0 = add nuw i32 %l16, 0
  %vr_1 = add nuw i32 %l16, 16
  %vr_2 = add nuw i32 %l16, 32
  %vr_3 = add nuw i32 %l16, 48
  %vr_4 = add nuw i32 %l16, 64
  %vr_5 = add nuw i32 %l16, 80
  %vr_6 = add nuw i32 %l16, 96
  %vr_7 = add nuw i32 %l16, 112
  %v0_0 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_0, i32 %vc_0, i32 %vc_1)
  %o1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_0, <16 x half> %fp0, <8 x float> %os_0)
  %v0_1 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_1, i32 %vc_2, i32 %vc_3)
  %o1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_1, <16 x half> %fp0, <8 x float> %os_1)
  %v0_2 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_2, i32 %vc_0, i32 %vc_1)
  %o1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_2, <16 x half> %fp0, <8 x float> %os_2)
  %v0_3 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_3, i32 %vc_2, i32 %vc_3)
  %o1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_3, <16 x half> %fp0, <8 x float> %os_3)
  %v0_4 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_4, i32 %vc_0, i32 %vc_1)
  %o1_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_4, <16 x half> %fp0, <8 x float> %os_4)
  %v0_5 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_5, i32 %vc_2, i32 %vc_3)
  %o1_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_5, <16 x half> %fp0, <8 x float> %os_5)
  %v0_6 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_6, i32 %vc_0, i32 %vc_1)
  %o1_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_6, <16 x half> %fp0, <8 x float> %os_6)
  %v0_7 = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_7, i32 %vc_2, i32 %vc_3)
  %o1_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_7, <16 x half> %fp0, <8 x float> %os_7)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ; Phase 2: ALL 8 fp1 WMMAs (o1_0..o1_7 already retired -> 0 RAW stalls!)
  %v1_0  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_0, i32 %vc_2, i32 %vc_3)
  %fo0_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_0, <16 x half> %fp1, <8 x float> %o1_0)
  %v1_1  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_1, i32 %vc_0, i32 %vc_1)
  %fo1_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_1, <16 x half> %fp1, <8 x float> %o1_1)
  %v1_2  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_2, i32 %vc_2, i32 %vc_3)
  %fo2_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_2, <16 x half> %fp1, <8 x float> %o1_2)
  %v1_3  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_3, i32 %vc_0, i32 %vc_1)
  %fo3_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_3, <16 x half> %fp1, <8 x float> %o1_3)
  %v1_4  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_4, i32 %vc_2, i32 %vc_3)
  %fo4_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_4, <16 x half> %fp1, <8 x float> %o1_4)
  %v1_5  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_5, i32 %vc_0, i32 %vc_1)
  %fo5_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_5, <16 x half> %fp1, <8 x float> %o1_5)
  %v1_6  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_6, i32 %vc_2, i32 %vc_3)
  %fo6_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_6, <16 x half> %fp1, <8 x float> %o1_6)
  %v1_7  = call fastcc <16 x half> @inkfa2_db_ld_v16(i32 %bufc, i32 %vr_7, i32 %vc_0, i32 %vc_1)
  %fo7_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_7, <16 x half> %fp1, <8 x float> %o1_7)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ; Store ALREADY-ARRIVED prefetched K/V into bufn, ONLY 1 BARRIER PER Bc=32!!
  call fastcc void @inkfa2_db_store_kv(%kv4_t %kv_nx, i32 %bufn, i1 %has_kv, i32 %ld_t0, i32 %ld_d8, i32 %ld_d)
  call fastcc void @inkfa2_wg_bar()
  br i1 %fmore, label %t_fast, label %epilogue

epilogue:
  br i1 %q_ok, label %ep_w, label %done_gl
ep_w:
  %is_h0 = icmp eq i32 %half, 0
  br i1 %is_h0, label %st_ml, label %st_o
st_ml:
  %pmp = getelementptr inbounds float, ptr addrspace(1) %pm_out, i64 %_sk1
  %plp = getelementptr inbounds float, ptr addrspace(1) %pl_out, i64 %_sk1
  store float %fm_n, ptr addrspace(1) %pmp, align 4
  store float %fl_n, ptr addrspace(1) %plp, align 4
  br label %st_o
st_o:
  %elds8 = getelementptr inbounds [384 x <8 x float>], ptr addrspace(3) @inkfa2_db_k, i32 0, i32 %tid
  %t8    = shl nuw i32 %tid, 3
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %ep_d
ep_d:
  %d   = phi i32 [ 0, %st_o ], [ %d_n, %ep_dn ]
  %c1  = icmp eq i32 %d, 1
  %v1  = select i1 %c1, <8 x float> %fo1_n, <8 x float> %fo0_n
  %c2  = icmp eq i32 %d, 2
  %v2  = select i1 %c2, <8 x float> %fo2_n, <8 x float> %v1
  %c3  = icmp eq i32 %d, 3
  %v3  = select i1 %c3, <8 x float> %fo3_n, <8 x float> %v2
  %c4  = icmp eq i32 %d, 4
  %v4  = select i1 %c4, <8 x float> %fo4_n, <8 x float> %v3
  %c5  = icmp eq i32 %d, 5
  %v5  = select i1 %c5, <8 x float> %fo5_n, <8 x float> %v4
  %c6  = icmp eq i32 %d, 6
  %v6  = select i1 %c6, <8 x float> %fo6_n, <8 x float> %v5
  %c7  = icmp eq i32 %d, 7
  %ov8 = select i1 %c7, <8 x float> %fo7_n, <8 x float> %v6
  store <8 x float> %ov8, ptr addrspace(3) %elds8, align 16
  %db  = shl nuw i32 %d, 4
  %d0  = add nuw i32 %db, %half
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_d ], [ %ei_n, %ep_in ]
  %li  = add nuw i32 %t8, %ei
  %pe  = getelementptr inbounds [3072 x float], ptr addrspace(3) @inkfa2_db_k, i32 0, i32 %li
  %ov  = load float, ptr addrspace(3) %pe, align 4
  %i2  = shl nuw i32 %ei, 1
  %di  = add nuw i32 %d0, %i2
  %d64 = zext i32 %di to i64
  %off = add nuw i64 %q_off, %d64
  %pof = getelementptr inbounds float, ptr addrspace(1) %out, i64 %off
  store float %ov, ptr addrspace(1) %pof, align 4
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %eic  = icmp ult i32 %ei_n, 8
  br i1 %eic, label %ep_i, label %ep_dn, !llvm.loop !0
ep_dn:
  %d_n = add nuw i32 %d, 1
  %dc  = icmp ult i32 %d_n, 8
  br i1 %dc, label %ep_d, label %done_gl, !llvm.loop !0
done_gl:
  ret void
}


define amdgpu_kernel void @ink_attn_flash_wmma_w32(
    ptr addrspace(1) noalias readonly %Q,
    ptr addrspace(1) noalias readonly %R,
    ptr addrspace(1) noalias readonly %sinks,
    ptr addrspace(1) noalias readonly %rel_bias,
    ptr addrspace(1) noalias readonly %k_cache,
    ptr addrspace(1) noalias readonly %v_cache,
    ptr addrspace(1) noalias readonly %page_table,
    ptr addrspace(1) noalias %out,
    ptr addrspace(1) noalias readonly %pm_in,
    ptr addrspace(1) noalias readonly %pl_in,
    ptr addrspace(1) noalias readonly %gate_f16,
    ptr addrspace(1) noalias writeonly %out_f16,
    i32 %base_pos, i32 %is_swa, i32 %B, i32 %init_part) #10 {
entry:
  %wg    = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %p16_x = xor i32 %lane, 16
  %p16_a = shl nuw i32 %p16_x, 2

  ; qt-OUTER swizzle: balanced causal length across 8 KV heads!
  %qt    = lshr i32 %wg, 3
  %kh    = and i32 %wg, 7

  %w_tok = udiv i32 %wave, 3
  %sub_h = urem i32 %wave, 3
  %kh3   = mul nuw i32 %kh, 3
  %qh    = add nuw i32 %kh3, %sub_h
  %q_wg0 = shl nuw i32 %qt, 6
  %w16   = shl nuw i32 %w_tok, 4
  %q_b0  = add nuw i32 %q_wg0, %w16
  %Bm1   = sub nuw i32 %B, 1
  %qh64  = zext i32 %qh to i64
  %qh128 = shl nuw i64 %qh64, 7
  %kh64  = zext i32 %kh to i64
  %kh128 = shl nuw i64 %kh64, 7
  %w_has = icmp ult i32 %q_b0, %B
  %q_row = add nuw i32 %q_b0, %l16
  %q_ok  = icmp ult i32 %q_row, %B
  %q_cl  = select i1 %q_ok, i32 %q_row, i32 %Bm1
  %q_cl64 = zext i32 %q_cl to i64
  %q_pos = add nuw i32 %base_pos, %q_cl

  ; Load Q[q_row, 0..127] ONCE into 8 x <16 x half> VGPRs (pre-scaled by inv_sqrt128 * log2(e)!)
  %_qo0  = mul nuw i64 %q_cl64, 3072
  %q_off = add nuw i64 %_qo0, %qh128
  %pq0   = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %q_off
  %q0    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq0)
  %pq1   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 16
  %q1    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq1)
  %pq2   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 32
  %q2    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq2)
  %pq3   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 48
  %q3    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq3)
  %pq4   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 64
  %q4    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq4)
  %pq5   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 80
  %q5    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq5)
  %pq6   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 96
  %q6    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq6)
  %pq7   = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 112
  %q7    = call fastcc <16 x half> @inkfa2_ld_q16_f16(ptr addrspace(1) %pq7)
  br label %ldq_j
ldq_j:

  ; Load sink[q_row, qh] into 1 VGPR (pre-scaled by log2(e)!) -> ZERO @lds_ink_fsink!
  %_sk0  = mul nuw i64 %q_cl64, 24
  %_sk1  = add nuw i64 %_sk0, %qh64
  %_skp  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sk1
  %sk_r  = load float, ptr addrspace(1) %_skp, align 4
  %sink  = fmul float %sk_r, 0x3FF7154760000000

  %q_end0 = add nuw i32 %q_wg0, 63
  %q_oke  = icmp ult i32 %q_end0, %B
  %q_max  = select i1 %q_oke, i32 %q_end0, i32 %Bm1
  %max_t  = add nuw i32 %base_pos, %q_max
  %max_t1 = add nuw i32 %max_t, 1
  %swa_on = icmp ne i32 %is_swa, 0
  %not_swa = xor i1 %swa_on, true
  %p_wg0  = add nuw i32 %base_pos, %q_wg0
  %p_w0   = add nuw i32 %base_pos, %q_b0
  %p_w15  = add nuw i32 %p_w0, 15
  %p_wg1  = add nuw i32 %p_wg0, 1
  %swa_gt = icmp ugt i32 %p_wg1, 1024
  %_sw_c  = and i1 %swa_on, %swa_gt
  %_km_r  = sub nuw i32 %p_wg1, 1024
  %_km_a  = and i32 %_km_r, -32
  %k_min_tile = select i1 %_sw_c, i32 %_km_a, i32 0

  %ld_tg  = lshr i32 %tid, 4
  %ld_t0  = shl nuw i32 %ld_tg, 1
  %has_kv = icmp ult i32 %tid, 256
  %ld_d8  = and i32 %tid, 15
  %ld_d   = shl nuw i32 %ld_d8, 3
  %rb_r0  = lshr i32 %tid, 2
  %rb_c0  = and i32 %tid, 3
  %rb_c   = shl nuw i32 %rb_c0, 2
  %l16_hi = add nuw i32 %l16, 16

  ; Constant-offset base pointers (ONLY 3 VGPRs!)
  %pk_lo  = getelementptr inbounds [33 x [136 x half]], ptr addrspace(3) @ink2_fk,  i32 0, i32 %l16,    i32 0
  %pk_hi  = getelementptr inbounds [33 x [136 x half]], ptr addrspace(3) @ink2_fk,  i32 0, i32 %l16_hi, i32 0
  %pvt_0  = getelementptr inbounds [129 x [40 x half]], ptr addrspace(3) @ink2_fvt, i32 0, i32 %l16,    i32 0
  %do_init_b = and i32 %init_part, 1
  %do_init = icmp ne i32 %do_init_b, 0
  %rb_f16_b = and i32 %init_part, 2
  %rb_is_f16 = icmp ne i32 %rb_f16_b, 0
  %has_far = icmp uge i32 %p_wg0, 1056
  %fe_raw  = sub i32 %p_wg0, 1024
  %fe_a    = and i32 %fe_raw, -32
  %fe_val  = select i1 %has_far, i32 %fe_a, i32 0
  %use_pt  = and i1 %do_init, %has_far
  br i1 %use_pt, label %load_part, label %t_loop

load_part:
  %pmp_i  = getelementptr inbounds float, ptr addrspace(1) %pm_in, i64 %_sk1
  %plp_i  = getelementptr inbounds float, ptr addrspace(1) %pl_in, i64 %_sk1
  %pm_v   = load float, ptr addrspace(1) %pmp_i, align 4
  %pl_v   = load float, ptr addrspace(1) %plp_i, align 4
  %po0_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 0,   i32 %half)
  %po1_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 16,  i32 %half)
  %po2_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 32,  i32 %half)
  %po3_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 48,  i32 %half)
  %po4_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 64,  i32 %half)
  %po5_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 80,  i32 %half)
  %po6_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 96,  i32 %half)
  %po7_v  = call fastcc <8 x float> @inkfa2_ld_o16(ptr addrspace(1) %out, i64 %q_off, i32 112, i32 %half)
  br label %t_loop

t_loop:
  %tb = phi i32 [%k_min_tile, %ldq_j], [%fe_val, %load_part], [%tb_n, %t_next]
  %m  = phi float [0.0, %ldq_j], [%pm_v, %load_part], [%m_n, %t_next]
  %l  = phi float [1.0, %ldq_j], [%pl_v, %load_part], [%l_n, %t_next]
  %o0 = phi <8 x float> [zeroinitializer, %ldq_j], [%po0_v, %load_part], [%o0_n, %t_next]
  %o1 = phi <8 x float> [zeroinitializer, %ldq_j], [%po1_v, %load_part], [%o1_n, %t_next]
  %o2 = phi <8 x float> [zeroinitializer, %ldq_j], [%po2_v, %load_part], [%o2_n, %t_next]
  %o3 = phi <8 x float> [zeroinitializer, %ldq_j], [%po3_v, %load_part], [%o3_n, %t_next]
  %o4 = phi <8 x float> [zeroinitializer, %ldq_j], [%po4_v, %load_part], [%o4_n, %t_next]
  %o5 = phi <8 x float> [zeroinitializer, %ldq_j], [%po5_v, %load_part], [%o5_n, %t_next]
  %o6 = phi <8 x float> [zeroinitializer, %ldq_j], [%po6_v, %load_part], [%o6_n, %t_next]
  %o7 = phi <8 x float> [zeroinitializer, %ldq_j], [%po7_v, %load_part], [%o7_n, %t_next]
  %ct = icmp ult i32 %tb, %max_t1
  br i1 %ct, label %t_body, label %epilogue

t_body:
  br i1 %swa_on, label %tb_go, label %tb_pg
tb_pg:
  %tb_pgi = lshr i32 %tb, 6
  %tb_p64 = zext i32 %tb_pgi to i64
  %tb_ptp = getelementptr inbounds i32, ptr addrspace(1) %page_table, i64 %tb_p64
  %tb_php = load i32, ptr addrspace(1) %tb_ptp, align 4
  %tb_pb  = shl nuw i32 %tb_php, 6
  br label %tb_go
tb_go:
  %phys_base = phi i32 [0, %t_body], [%tb_pb, %tb_pg]
  br i1 %has_kv, label %kv_p1, label %kv_p2_done
kv_p1:
  %ld_d64 = zext i32 %ld_d to i64
  call fastcc void @inkfa2_load_kv_pair(ptr addrspace(1) %k_cache, ptr addrspace(1) %v_cache, i32 %phys_base, i64 %kh128, i64 %ld_d64, i32 %ld_d, i32 %tb, i32 %ld_t0, i32 %max_t, i32 %max_t1, i1 %swa_on)
  br label %kv_p2_done
kv_p2_done:
  %tb_p31   = add nuw i32 %tb, 31
  %d_min    = sub i32 %p_wg0, %tb_p31
  %need_rel = icmp slt i32 %d_min, 1024
  br i1 %need_rel, label %rb_ld_loop, label %kv_bar
rb_ld_loop:
  %rbd  = add i32 %d_min, %rb_r0
  %rbok = icmp ult i32 %rbd, 1024
  br i1 %rbok, label %rb_ld_g, label %rb_ld_st
rb_ld_g:
  %rbd64 = zext i32 %rbd to i64
  %rbo0  = shl nuw i64 %rbd64, 4
  %rb_c64 = zext i32 %rb_c to i64
  %rbo1  = add nuw i64 %rbo0, %rb_c64
  br i1 %rb_is_f16, label %rb_ld_f16, label %rb_ld_f32
rb_ld_f16:
  %rbph  = getelementptr inbounds half, ptr addrspace(1) %rel_bias, i64 %rbo1
  %rbh0  = load <4 x half>, ptr addrspace(1) %rbph, align 8
  br label %rb_ld_st
rb_ld_f32:
  %rbp   = getelementptr inbounds float, ptr addrspace(1) %rel_bias, i64 %rbo1
  %rbf   = load <4 x float>, ptr addrspace(1) %rbp, align 16
  %rbf_l = fmul <4 x float> %rbf, <float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000>
  %rbh1  = fptrunc <4 x float> %rbf_l to <4 x half>
  br label %rb_ld_st
rb_ld_st:
  %rbv   = phi <4 x half> [%rbh0, %rb_ld_f16], [%rbh1, %rb_ld_f32], [zeroinitializer, %rb_ld_loop]
  %rblp  = getelementptr inbounds [96 x [18 x half]], ptr addrspace(3) @ink2_frb, i32 0, i32 %rb_r0, i32 %rb_c
  store <4 x half> %rbv, ptr addrspace(3) %rblp, align 4
  br label %kv_bar

kv_bar:
  call fastcc void @inkfa2_wg_bar()
  %w_caus = icmp ule i32 %tb, %p_w15
  %w_act  = and i1 %w_has, %w_caus
  br i1 %w_act, label %do_qk, label %t_end_bar

do_qk:
  %q0i = bitcast <16 x half> %q0 to <8 x i32>
  %q1i = bitcast <16 x half> %q1 to <8 x i32>
  %q2i = bitcast <16 x half> %q2 to <8 x i32>
  %q3i = bitcast <16 x half> %q3 to <8 x i32>
  %q4i = bitcast <16 x half> %q4 to <8 x i32>
  %q5i = bitcast <16 x half> %q5 to <8 x i32>
  %q6i = bitcast <16 x half> %q6 to <8 x i32>
  %q7i = bitcast <16 x half> %q7 to <8 x i32>
  br label %qk_lp
qk_lp:
  %qki = phi i32 [ 0, %do_qk ], [ %qki_n, %qk_lp ]
  %qs0 = phi <8 x float> [ zeroinitializer, %do_qk ], [ %qs0_n, %qk_lp ]
  %qs1 = phi <8 x float> [ zeroinitializer, %do_qk ], [ %qs1_n, %qk_lp ]
  %qc1 = icmp eq i32 %qki, 1
  %qv1 = select i1 %qc1, <8 x i32> %q1i, <8 x i32> %q0i
  %qc2 = icmp eq i32 %qki, 2
  %qv2 = select i1 %qc2, <8 x i32> %q2i, <8 x i32> %qv1
  %qc3 = icmp eq i32 %qki, 3
  %qv3 = select i1 %qc3, <8 x i32> %q3i, <8 x i32> %qv2
  %qc4 = icmp eq i32 %qki, 4
  %qv4 = select i1 %qc4, <8 x i32> %q4i, <8 x i32> %qv3
  %qc5 = icmp eq i32 %qki, 5
  %qv5 = select i1 %qc5, <8 x i32> %q5i, <8 x i32> %qv4
  %qc6 = icmp eq i32 %qki, 6
  %qv6 = select i1 %qc6, <8 x i32> %q6i, <8 x i32> %qv5
  %qc7 = icmp eq i32 %qki, 7
  %qv7 = select i1 %qc7, <8 x i32> %q7i, <8 x i32> %qv6
  %qkh = bitcast <8 x i32> %qv7 to <16 x half>
  %qkd = shl nuw i32 %qki, 4
  %qkr = call fastcc { <8 x float>, <8 x float> } @inkfa2_qk_s(<8 x float> %qs0, <8 x float> %qs1, <16 x half> %qkh, ptr addrspace(3) %pk_lo, ptr addrspace(3) %pk_hi, i32 %qkd)
  %qs0_n = extractvalue { <8 x float>, <8 x float> } %qkr, 0
  %qs1_n = extractvalue { <8 x float>, <8 x float> } %qkr, 1
  %qki_n = add nuw i32 %qki, 1
  %qkc   = icmp ult i32 %qki_n, 8
  br i1 %qkc, label %qk_lp, label %qk_dn, !llvm.loop !0
qk_dn:
  %slo = select i1 true, <8 x float> %qs0_n, <8 x float> %qs0_n
  %shi = select i1 true, <8 x float> %qs1_n, <8 x float> %qs1_n
  br i1 %need_rel, label %do_rb, label %rb_done

do_rb:
  %qh16 = shl nuw i64 %qh64, 4
  %_rb0 = mul nuw i64 %q_cl64, 384
  %r_off = add nuw i64 %_rb0, %qh16
  %pr0 = getelementptr inbounds float, ptr addrspace(1) %R, i64 %r_off
  %rv0 = load <4 x float>, ptr addrspace(1) %pr0, align 16
  %rh0 = fptrunc <4 x float> %rv0 to <4 x half>
  %pr1 = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 4
  %rv1 = load <4 x float>, ptr addrspace(1) %pr1, align 16
  %rh1 = fptrunc <4 x float> %rv1 to <4 x half>
  %ra0 = shufflevector <4 x half> %rh0, <4 x half> %rh1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %pr2 = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 8
  %rv2 = load <4 x float>, ptr addrspace(1) %pr2, align 16
  %rh2 = fptrunc <4 x float> %rv2 to <4 x half>
  %pr3 = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 12
  %rv3 = load <4 x float>, ptr addrspace(1) %pr3, align 16
  %rh3 = fptrunc <4 x float> %rv3 to <4 x half>
  %ra1 = shufflevector <4 x half> %rh2, <4 x half> %rh3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %r16 = shufflevector <8 x half> %ra0, <8 x half> %ra1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %rb_t0 = add nuw i32 %tb, %half
  %rb_d0 = sub i32 %q_pos, %rb_t0
  %rb_blo = sub i32 %rb_d0, %d_min
  %rb_bhi = sub i32 %rb_blo, 16
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %slo_r = call fastcc <8 x float> @inkfa2_add_rb8(<8 x float> %slo, <16 x half> %r16, i32 %rb_blo)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %shi_r = call fastcc <8 x float> @inkfa2_add_rb8(<8 x float> %shi, <16 x half> %r16, i32 %rb_bhi)
  br label %rb_done

rb_done:
  %sc_lo0 = phi <8 x float> [%slo, %qk_dn], [%slo_r, %do_rb]
  %sc_hi0 = phi <8 x float> [%shi, %qk_dn], [%shi_r, %do_rb]

  ; 100% IN-REGISTER ONLINE SOFTMAX (ZERO LDS, ZERO BARRIERS, ONLY 2 ds_bpermute!)
  %full_c = icmp ule i32 %tb_p31, %p_w0
  %w_dmax = sub i32 %p_w15, %tb
  %all_sw = icmp ult i32 %w_dmax, 1024
  %sw_ok  = or i1 %not_swa, %all_sw
  %is_fst = and i1 %full_c, %sw_ok
  %t0_b   = add nuw i32 %tb, %half
  %t1_b   = add nuw i32 %t0_b, 16
  %sc_lo  = call fastcc <8 x float> @mask_sink8(<8 x float> %sc_lo0, float %sink, i32 %t0_b, i32 %q_pos, i1 %is_fst, i1 %not_swa)
  %sc_hi  = call fastcc <8 x float> @mask_sink8(<8 x float> %sc_hi0, float %sink, i32 %t1_b, i32 %q_pos, i1 %is_fst, i1 %not_swa)

  %lm0   = call fastcc float @inkfa2_max8(<8 x float> %sc_lo)
  %lm1   = call fastcc float @inkfa2_max8(<8 x float> %sc_hi)
  %lm01  = call float @llvm.maxnum.f32(float %lm0, float %lm1)
  %lm_o  = call fastcc float @inkfa2_swap16_f32(float %lm01, i32 %p16_a)
  %tm_b  = call float @llvm.maxnum.f32(float %lm01, float %lm_o)
  %m_new = call float @llvm.maxnum.f32(float %m, float %tm_b)
  %dm    = fsub float %m, %m_new
  %alpha = call float @llvm.exp2.f32(float %dm)

  %ep0   = call fastcc { <8 x half>, float } @inkfa2_exp8_f16(<8 x float> %sc_lo, float %m_new)
  %ep1   = call fastcc { <8 x half>, float } @inkfa2_exp8_f16(<8 x float> %sc_hi, float %m_new)
  %p0h8  = extractvalue { <8 x half>, float } %ep0, 0
  %ls0   = extractvalue { <8 x half>, float } %ep0, 1
  %p1h8  = extractvalue { <8 x half>, float } %ep1, 0
  %ls1   = extractvalue { <8 x half>, float } %ep1, 1
  %ls01  = fadd float %ls0, %ls1
  %ls_o  = call fastcc float @inkfa2_swap16_f32(float %ls01, i32 %p16_a)
  %ls_t  = fadd float %ls01, %ls_o
  %l_new = call float @llvm.fma.f32(float %l, float %alpha, float %ls_t)

  %p0_16 = call fastcc <16 x half> @inkfa2_pack_p16(<8 x half> %p0h8, i32 %p16_a, i32 %half)
  %p1_16 = call fastcc <16 x half> @inkfa2_pack_p16(<8 x half> %p1h8, i32 %p16_a, i32 %half)

  call void @llvm.amdgcn.sched.barrier(i32 0)
  ; 16 back-to-back FP16 WMMAs for O^T = alpha * O^T + V^T @ P^T (P ALREADY IN VGPRs!)
  %a0   = insertelement <8 x float> undef, float %alpha, i32 0
  %a8   = shufflevector <8 x float> %a0, <8 x float> undef, <8 x i32> zeroinitializer
  %ob_0 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o0, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 0)
  %ob_1 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o1, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 640)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %ob_2 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o2, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 1280)
  %ob_3 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o3, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 1920)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %ob_4 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o4, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 2560)
  %ob_5 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o5, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 3200)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %ob_6 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o6, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 3840)
  %ob_7 = call fastcc <8 x float> @inkfa2_pv_s(<8 x float> %o7, <8 x float> %a8, <16 x half> %p0_16, <16 x half> %p1_16, ptr addrspace(3) %pvt_0, i32 4480)
  br label %t_end_bar

t_end_bar:
  %m_n  = phi float [%m, %kv_bar], [%m_new, %rb_done]
  %l_n  = phi float [%l, %kv_bar], [%l_new, %rb_done]
  %o0_n = phi <8 x float> [%o0, %kv_bar], [%ob_0, %rb_done]
  %o1_n = phi <8 x float> [%o1, %kv_bar], [%ob_1, %rb_done]
  %o2_n = phi <8 x float> [%o2, %kv_bar], [%ob_2, %rb_done]
  %o3_n = phi <8 x float> [%o3, %kv_bar], [%ob_3, %rb_done]
  %o4_n = phi <8 x float> [%o4, %kv_bar], [%ob_4, %rb_done]
  %o5_n = phi <8 x float> [%o5, %kv_bar], [%ob_5, %rb_done]
  %o6_n = phi <8 x float> [%o6, %kv_bar], [%ob_6, %rb_done]
  %o7_n = phi <8 x float> [%o7, %kv_bar], [%ob_7, %rb_done]
  call fastcc void @inkfa2_wg_bar()
  br label %t_next

t_next:
  %tb_n = add nuw i32 %tb, 32
  br label %t_loop

epilogue:
  br i1 %q_ok, label %ep_out, label %done
ep_out:
  %inv_l = call float @llvm.amdgcn.rcp.f32(float %l)
  %iv0   = insertelement <8 x float> undef, float %inv_l, i32 0
  %iv8   = shufflevector <8 x float> %iv0, <8 x float> undef, <8 x i32> zeroinitializer
  %do_gf = icmp ne ptr addrspace(1) %gate_f16, null
  %elds4 = getelementptr inbounds [384 x <4 x float>], ptr addrspace(3) @ink2_fvt, i32 0, i32 %tid
  %t4    = shl nuw i32 %tid, 2
  br label %ep_d
ep_d:
  %d   = phi i32 [ 0, %ep_out ], [ %d_n, %ep_dn ]
  %c1  = icmp eq i32 %d, 1
  %v1  = select i1 %c1, <8 x float> %o1, <8 x float> %o0
  %c2  = icmp eq i32 %d, 2
  %v2  = select i1 %c2, <8 x float> %o2, <8 x float> %v1
  %c3  = icmp eq i32 %d, 3
  %v3  = select i1 %c3, <8 x float> %o3, <8 x float> %v2
  %c4  = icmp eq i32 %d, 4
  %v4  = select i1 %c4, <8 x float> %o4, <8 x float> %v3
  %c5  = icmp eq i32 %d, 5
  %v5  = select i1 %c5, <8 x float> %o5, <8 x float> %v4
  %c6  = icmp eq i32 %d, 6
  %v6  = select i1 %c6, <8 x float> %o6, <8 x float> %v5
  %c7  = icmp eq i32 %d, 7
  %ov8 = select i1 %c7, <8 x float> %o7, <8 x float> %v6
  %fo  = fmul <8 x float> %ov8, %iv8
  %fo_lo = shufflevector <8 x float> %fo, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %fo_hi = shufflevector <8 x float> %fo, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %db  = shl nuw i32 %d, 4
  %d0  = add nuw i32 %db, %half
  br label %ep_p
ep_p:
  %ep  = phi i32 [ 0, %ep_d ], [ 1, %ep_pn ]
  %is1 = icmp ne i32 %ep, 0
  %v4p = select i1 %is1, <4 x float> %fo_hi, <4 x float> %fo_lo
  store <4 x float> %v4p, ptr addrspace(3) %elds4, align 16
  %p8  = shl nuw i32 %ep, 3
  %dp  = add nuw i32 %d0, %p8
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_p ], [ %ei_n, %ep_in ]
  %li  = add nuw i32 %t4, %ei
  %pe  = getelementptr inbounds [1536 x float], ptr addrspace(3) @ink2_fvt, i32 0, i32 %li
  %ov  = load float, ptr addrspace(3) %pe, align 4
  %i2  = shl nuw i32 %ei, 1
  %di  = add nuw i32 %dp, %i2
  %d64 = zext i32 %di to i64
  %off = add nuw i64 %q_off, %d64
  br i1 %do_gf, label %st_gf, label %st_f32
st_gf:
  %pg  = getelementptr inbounds half, ptr addrspace(1) %gate_f16, i64 %off
  %gh  = load half, ptr addrspace(1) %pg, align 2
  %gf  = fpext half %gh to float
  %sg  = call float @sigmoid_f32(float %gf)
  %yo  = fmul float %ov, %sg
  %yh  = fptrunc float %yo to half
  %poh = getelementptr inbounds half, ptr addrspace(1) %out_f16, i64 %off
  store half %yh, ptr addrspace(1) %poh, align 2
  br label %ep_in
st_f32:
  %pof = getelementptr inbounds float, ptr addrspace(1) %out, i64 %off
  store float %ov, ptr addrspace(1) %pof, align 4
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %eic  = icmp ult i32 %ei_n, 4
  br i1 %eic, label %ep_i, label %ep_pn, !llvm.loop !0
ep_pn:
  br i1 %is1, label %ep_dn, label %ep_p, !llvm.loop !0
ep_dn:
  %d_n = add nuw i32 %d, 1
  %dc  = icmp ult i32 %d_n, 8
  br i1 %dc, label %ep_d, label %done, !llvm.loop !0
done:
  ret void
}


define amdgpu_kernel void @ink_bf16_gemm_w32(
    ptr addrspace(1) noalias readonly %W_bf16, ptr addrspace(1) noalias readonly %X, ptr addrspace(1) noalias %Y, i32 %N, i32 %K, i32 %B) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %_n3  = add nuw i32 %N, 3
  %n_wg = lshr i32 %_n3, 2
  %bt   = udiv i32 %wg, %n_wg
  %nw   = urem i32 %wg, %n_wg
  %b0   = shl nuw i32 %bt, 3
  %_r0  = shl nuw i32 %nw, 2
  %row  = add nuw i32 %_r0, %wave
  %ok_r = icmp ult i32 %row, %N
  %ok_b = icmp ult i32 %b0, %B
  %ok   = and i1 %ok_r, %ok_b
  br i1 %ok, label %work, label %done

work:
  %N64  = zext i32 %N to i64
  %K64  = zext i32 %K to i64
  %r64  = zext i32 %row to i64
  %Bm1  = sub nuw i32 %B, 1
  %_wo  = mul nuw i64 %r64, %K64
  %wrow = getelementptr inbounds i16, ptr addrspace(1) %W_bf16, i64 %_wo

  %b_0   = add nuw i32 %b0, 0
  %ok_0  = icmp ult i32 %b_0, %B
  %bc_0  = select i1 %ok_0, i32 %b_0, i32 %Bm1
  %bc64_0= zext i32 %bc_0 to i64
  %_xo_0 = mul nuw i64 %bc64_0, %K64
  %xr_0  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_0
  %b_1   = add nuw i32 %b0, 1
  %ok_1  = icmp ult i32 %b_1, %B
  %bc_1  = select i1 %ok_1, i32 %b_1, i32 %Bm1
  %bc64_1= zext i32 %bc_1 to i64
  %_xo_1 = mul nuw i64 %bc64_1, %K64
  %xr_1  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_1
  %b_2   = add nuw i32 %b0, 2
  %ok_2  = icmp ult i32 %b_2, %B
  %bc_2  = select i1 %ok_2, i32 %b_2, i32 %Bm1
  %bc64_2= zext i32 %bc_2 to i64
  %_xo_2 = mul nuw i64 %bc64_2, %K64
  %xr_2  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_2
  %b_3   = add nuw i32 %b0, 3
  %ok_3  = icmp ult i32 %b_3, %B
  %bc_3  = select i1 %ok_3, i32 %b_3, i32 %Bm1
  %bc64_3= zext i32 %bc_3 to i64
  %_xo_3 = mul nuw i64 %bc64_3, %K64
  %xr_3  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_3
  %b_4   = add nuw i32 %b0, 4
  %ok_4  = icmp ult i32 %b_4, %B
  %bc_4  = select i1 %ok_4, i32 %b_4, i32 %Bm1
  %bc64_4= zext i32 %bc_4 to i64
  %_xo_4 = mul nuw i64 %bc64_4, %K64
  %xr_4  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_4
  %b_5   = add nuw i32 %b0, 5
  %ok_5  = icmp ult i32 %b_5, %B
  %bc_5  = select i1 %ok_5, i32 %b_5, i32 %Bm1
  %bc64_5= zext i32 %bc_5 to i64
  %_xo_5 = mul nuw i64 %bc64_5, %K64
  %xr_5  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_5
  %b_6   = add nuw i32 %b0, 6
  %ok_6  = icmp ult i32 %b_6, %B
  %bc_6  = select i1 %ok_6, i32 %b_6, i32 %Bm1
  %bc64_6= zext i32 %bc_6 to i64
  %_xo_6 = mul nuw i64 %bc64_6, %K64
  %xr_6  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_6
  %b_7   = add nuw i32 %b0, 7
  %ok_7  = icmp ult i32 %b_7, %B
  %bc_7  = select i1 %ok_7, i32 %b_7, i32 %Bm1
  %bc64_7= zext i32 %bc_7 to i64
  %_xo_7 = mul nuw i64 %bc64_7, %K64
  %xr_7  = getelementptr inbounds float, ptr addrspace(1) %X, i64 %_xo_7
  br label %kloop

kloop:
  %k = phi i32 [%lane, %work], [%kn, %kloop]
  %a_0 = phi float [0.0, %work], [%a_0n, %kloop]
  %a_1 = phi float [0.0, %work], [%a_1n, %kloop]
  %a_2 = phi float [0.0, %work], [%a_2n, %kloop]
  %a_3 = phi float [0.0, %work], [%a_3n, %kloop]
  %a_4 = phi float [0.0, %work], [%a_4n, %kloop]
  %a_5 = phi float [0.0, %work], [%a_5n, %kloop]
  %a_6 = phi float [0.0, %work], [%a_6n, %kloop]
  %a_7 = phi float [0.0, %work], [%a_7n, %kloop]
  %k64 = zext i32 %k to i64
  %_wp = getelementptr inbounds i16, ptr addrspace(1) %wrow, i64 %k64
  %wh  = load i16, ptr addrspace(1) %_wp, align 2
  %_wz = zext i16 %wh to i32
  %_ws = shl i32 %_wz, 16
  %wf  = bitcast i32 %_ws to float

  %_xp_0 = getelementptr inbounds float, ptr addrspace(1) %xr_0, i64 %k64
  %_xv_0 = load float, ptr addrspace(1) %_xp_0, align 4
  %a_0n  = call float @llvm.fma.f32(float %wf, float %_xv_0, float %a_0)
  %_xp_1 = getelementptr inbounds float, ptr addrspace(1) %xr_1, i64 %k64
  %_xv_1 = load float, ptr addrspace(1) %_xp_1, align 4
  %a_1n  = call float @llvm.fma.f32(float %wf, float %_xv_1, float %a_1)
  %_xp_2 = getelementptr inbounds float, ptr addrspace(1) %xr_2, i64 %k64
  %_xv_2 = load float, ptr addrspace(1) %_xp_2, align 4
  %a_2n  = call float @llvm.fma.f32(float %wf, float %_xv_2, float %a_2)
  %_xp_3 = getelementptr inbounds float, ptr addrspace(1) %xr_3, i64 %k64
  %_xv_3 = load float, ptr addrspace(1) %_xp_3, align 4
  %a_3n  = call float @llvm.fma.f32(float %wf, float %_xv_3, float %a_3)
  %_xp_4 = getelementptr inbounds float, ptr addrspace(1) %xr_4, i64 %k64
  %_xv_4 = load float, ptr addrspace(1) %_xp_4, align 4
  %a_4n  = call float @llvm.fma.f32(float %wf, float %_xv_4, float %a_4)
  %_xp_5 = getelementptr inbounds float, ptr addrspace(1) %xr_5, i64 %k64
  %_xv_5 = load float, ptr addrspace(1) %_xp_5, align 4
  %a_5n  = call float @llvm.fma.f32(float %wf, float %_xv_5, float %a_5)
  %_xp_6 = getelementptr inbounds float, ptr addrspace(1) %xr_6, i64 %k64
  %_xv_6 = load float, ptr addrspace(1) %_xp_6, align 4
  %a_6n  = call float @llvm.fma.f32(float %wf, float %_xv_6, float %a_6)
  %_xp_7 = getelementptr inbounds float, ptr addrspace(1) %xr_7, i64 %k64
  %_xv_7 = load float, ptr addrspace(1) %_xp_7, align 4
  %a_7n  = call float @llvm.fma.f32(float %wf, float %_xv_7, float %a_7)
  %kn = add nuw i32 %k, 32
  %ck = icmp ult i32 %kn, %K
  br i1 %ck, label %kloop, label %red

red:

  %s_0 = call float @w32_sum(float %a_0n)
  %s_1 = call float @w32_sum(float %a_1n)
  %s_2 = call float @w32_sum(float %a_2n)
  %s_3 = call float @w32_sum(float %a_3n)
  %s_4 = call float @w32_sum(float %a_4n)
  %s_5 = call float @w32_sum(float %a_5n)
  %s_6 = call float @w32_sum(float %a_6n)
  %s_7 = call float @w32_sum(float %a_7n)
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %st_0, label %done
st_0:
  br i1 %ok_0, label %sw_0, label %st_1
sw_0:
  %_yo_0 = mul nuw i64 %bc64_0, %N64
  %_yi_0 = add nuw i64 %_yo_0, %r64
  %_yp_0 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_0
  store float %s_0, ptr addrspace(1) %_yp_0, align 4
  br label %st_1
st_1:
  br i1 %ok_1, label %sw_1, label %st_2
sw_1:
  %_yo_1 = mul nuw i64 %bc64_1, %N64
  %_yi_1 = add nuw i64 %_yo_1, %r64
  %_yp_1 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_1
  store float %s_1, ptr addrspace(1) %_yp_1, align 4
  br label %st_2
st_2:
  br i1 %ok_2, label %sw_2, label %st_3
sw_2:
  %_yo_2 = mul nuw i64 %bc64_2, %N64
  %_yi_2 = add nuw i64 %_yo_2, %r64
  %_yp_2 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_2
  store float %s_2, ptr addrspace(1) %_yp_2, align 4
  br label %st_3
st_3:
  br i1 %ok_3, label %sw_3, label %st_4
sw_3:
  %_yo_3 = mul nuw i64 %bc64_3, %N64
  %_yi_3 = add nuw i64 %_yo_3, %r64
  %_yp_3 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_3
  store float %s_3, ptr addrspace(1) %_yp_3, align 4
  br label %st_4
st_4:
  br i1 %ok_4, label %sw_4, label %st_5
sw_4:
  %_yo_4 = mul nuw i64 %bc64_4, %N64
  %_yi_4 = add nuw i64 %_yo_4, %r64
  %_yp_4 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_4
  store float %s_4, ptr addrspace(1) %_yp_4, align 4
  br label %st_5
st_5:
  br i1 %ok_5, label %sw_5, label %st_6
sw_5:
  %_yo_5 = mul nuw i64 %bc64_5, %N64
  %_yi_5 = add nuw i64 %_yo_5, %r64
  %_yp_5 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_5
  store float %s_5, ptr addrspace(1) %_yp_5, align 4
  br label %st_6
st_6:
  br i1 %ok_6, label %sw_6, label %st_7
sw_6:
  %_yo_6 = mul nuw i64 %bc64_6, %N64
  %_yi_6 = add nuw i64 %_yo_6, %r64
  %_yp_6 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_6
  store float %s_6, ptr addrspace(1) %_yp_6, align 4
  br label %st_7
st_7:
  br i1 %ok_7, label %sw_7, label %done
sw_7:
  %_yo_7 = mul nuw i64 %bc64_7, %N64
  %_yi_7 = add nuw i64 %_yo_7, %r64
  %_yp_7 = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %_yi_7
  store float %s_7, ptr addrspace(1) %_yp_7, align 4
  br label %done
done:
  ret void
}


@lds_bf_x = internal addrspace(3) global [2 x [32 x [4 x <8 x half>]]] undef, align 16
@lds_bf_w = internal addrspace(3) global [2 x [32 x [4 x <8 x half>]]] undef, align 16

define internal fastcc <8 x half> @bf16x8_to_f16x8(<8 x i16> %v) alwaysinline {
  %z  = zext <8 x i16> %v to <8 x i32>
  %s  = shl <8 x i32> %z, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
  %f  = bitcast <8 x i32> %s to <8 x float>
  %h  = fptrunc <8 x float> %f to <8 x half>
  ret <8 x half> %h
}

define internal fastcc <16 x half> @bf_ld_x(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_bf_x, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_bf_x, i32 0, i32 %buf, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @bf_ld_w(i32 %buf, i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_bf_w, i32 0, i32 %buf, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [2 x [32 x [4 x <8 x half>]]], ptr addrspace(3) @lds_bf_w, i32 0, i32 %buf, i32 %r, i32 %c1
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

; (ink_bf16_gemm_wmma_w32 merged into unified kernel)


; ============================================================================
; 26. ink_loop_ctrl_apply_f16_w32: Fused ctrl_gain + ctrl_forget + mix in FP16 (B <= 8)!
;     Reads gate[B, 64] ONCE into 2 KB LDS; reads FP16 W_gain & W_forget ONCE across all B tokens!
;     Eliminates 192 kernel launches + 2x intermediate [B, 2304] VRAM buffers per step!
;     Grid: ((2304 + 3) / 4) * 128 = 576 * 128 (#0 = 128T = 4 waves, 1 row/wave, 2 K-elems/lane!)
; ============================================================================
@lds_ink_cg = internal addrspace(3) global [8 x [64 x float]] undef, align 16

define amdgpu_kernel void @ink_loop_ctrl_apply_f16_w32(
    ptr addrspace(1) noalias readonly %cur, ptr addrspace(1) noalias readonly %msg, ptr addrspace(1) noalias readonly %gate, ptr addrspace(1) noalias readonly %W_gain, ptr addrspace(1) noalias readonly %W_forget, ptr addrspace(1) noalias %out, i32 %B) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %_r0  = shl nuw i32 %wg, 2
  %row  = add nuw i32 %_r0, %wave

  ; Cooperatively load gate[0..B-1, 0..63] into LDS (128T x 4 floats = 512 floats!)
  %gtot = shl nuw i32 %B, 6
  br label %gld

gld:
  %idx = phi i32 [%tid, %entry], [%idxn, %gld_body]
  %gok = icmp ult i32 %idx, %gtot
  br i1 %gok, label %gld_body, label %gld_done

gld_body:
  %i64  = zext i32 %idx to i64
  %_gp  = getelementptr inbounds float, ptr addrspace(1) %gate, i64 %i64
  %gv   = load float, ptr addrspace(1) %_gp, align 4
  %gb   = lshr i32 %idx, 6
  %gk   = and i32 %idx, 63
  %_glp = getelementptr inbounds [8 x [64 x float]], ptr addrspace(3) @lds_ink_cg, i32 0, i32 %gb, i32 %gk
  store float %gv, ptr addrspace(3) %_glp, align 4
  %idxn = add nuw i32 %idx, 128
  br label %gld

gld_done:
  call void @wg_barrier()
  %rok = icmp ult i32 %row, 2304
  br i1 %rok, label %work, label %done

work:
  %r64  = zext i32 %row to i64
  %l2   = shl nuw i32 %lane, 1
  %l2_1 = add nuw i32 %l2, 1
  %l264 = zext i32 %l2 to i64
  %wbase = shl nuw i64 %r64, 6 ; row * 64
  %woff  = add nuw i64 %wbase, %l264
  ; Load 2 FP16 gain + 2 FP16 forget ONCE for ALL B tokens!
  %_wgp = getelementptr inbounds half, ptr addrspace(1) %W_gain, i64 %woff
  %wg2  = load <2 x half>, ptr addrspace(1) %_wgp, align 4
  %wgf  = fpext <2 x half> %wg2 to <2 x float>
  %wg0  = extractelement <2 x float> %wgf, i32 0
  %wg1  = extractelement <2 x float> %wgf, i32 1
  %_wfp = getelementptr inbounds half, ptr addrspace(1) %W_forget, i64 %woff
  %wf2  = load <2 x half>, ptr addrspace(1) %_wfp, align 4
  %wff  = fpext <2 x half> %wf2 to <2 x float>
  %wf0  = extractelement <2 x float> %wff, i32 0
  %wf1  = extractelement <2 x float> %wff, i32 1
  %l0   = icmp eq i32 %lane, 0
  br label %bloop

bloop:
  %b   = phi i32 [0, %work], [%bn, %bnext]
  %_p0 = getelementptr inbounds [8 x [64 x float]], ptr addrspace(3) @lds_ink_cg, i32 0, i32 %b, i32 %l2
  %_p1 = getelementptr inbounds [8 x [64 x float]], ptr addrspace(3) @lds_ink_cg, i32 0, i32 %b, i32 %l2_1
  %g0  = load float, ptr addrspace(3) %_p0, align 4
  %g1  = load float, ptr addrspace(3) %_p1, align 4
  %_gd0 = fmul float %wg0, %g0
  %gd   = call float @llvm.fma.f32(float %wg1, float %g1, float %_gd0)
  %_fd0 = fmul float %wf0, %g0
  %fd   = call float @llvm.fma.f32(float %wf1, float %g1, float %_fd0)
  %gsum = call float @w32_sum(float %gd)
  %fsum = call float @w32_sum(float %fd)
  br i1 %l0, label %st, label %bnext

st:
  %b64  = zext i32 %b to i64
  %_bo  = mul nuw i64 %b64, 2304
  %ooff = add nuw i64 %_bo, %r64
  %_cp  = getelementptr inbounds float, ptr addrspace(1) %cur, i64 %ooff
  %_mp  = getelementptr inbounds float, ptr addrspace(1) %msg, i64 %ooff
  %cv   = load float, ptr addrspace(1) %_cp, align 4
  %mv   = load float, ptr addrspace(1) %_mp, align 4
  %gn   = call float @sigmoid_f32(float %gsum)
  %_fs  = call float @sigmoid_f32(float %fsum)
  %kp   = fsub float 1.0, %_fs
  %_t0  = fmul float %cv, %kp
  %yv   = call float @llvm.fma.f32(float %mv, float %gn, float %_t0)
  %_op  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %ooff
  store float %yv, ptr addrspace(1) %_op, align 4
  br label %bnext

bnext:
  %bn = add nuw i32 %b, 1
  %cb = icmp ult i32 %bn, %B
  br i1 %cb, label %bloop, label %done

done:
  ret void
}

; ============================================================================
; 27. ink_sconv_par_w32: Parallel-over-B (32 tokens/WG) Causal Length-4 Short Conv!
;     Eliminates serial-over-B starvation (18 WGs -> 576 WGs @ B=1024 -> 15x faster!)
;     Only for prefill (save_mode == 2, B >= 16); last B-tile saves final 3 states to ring!
;     Grid: ((B + 31) / 32) * ((C + 127) / 128) * 128 (#0 = 128T)
; ============================================================================
define amdgpu_kernel void @ink_sconv_par_w32(
    ptr addrspace(1) noalias readonly %x, ptr addrspace(1) noalias readonly %w_conv, ptr addrspace(1) noalias readonly %dyn_taps, ptr addrspace(1) noalias %state_ring, ptr addrspace(1) noalias %out, ptr addrspace(1) noalias readonly %add_src, i32 %C, i32 %B, i32 %base_slot, i32 %has_dyn) #0 {
entry:
  %wg   = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  ; 4 channels per thread (C is always 1024 or 2304, both divisible by 4!) -> 512 ch/WG, b64 loads/stores!
  %C4   = lshr i32 %C, 2
  %_c7  = add nuw i32 %C4, 127
  %c_wg = lshr i32 %_c7, 7
  %bt   = udiv i32 %wg, %c_wg
  %cw   = urem i32 %wg, %c_wg
  %_c0  = shl nuw i32 %cw, 7
  %c4_i = add nuw i32 %_c0, %tid
  %c    = shl nuw i32 %c4_i, 2
  %b_beg = shl nuw i32 %bt, 5
  %ok_c = icmp ult i32 %c, %C
  %ok_b = icmp ult i32 %b_beg, %B
  %ok   = and i1 %ok_c, %ok_b
  br i1 %ok, label %work, label %done

work:
  %c64 = zext i32 %c to i64
  %C64 = zext i32 %C to i64
  %b_end0 = add nuw i32 %b_beg, 32
  %b_ov   = icmp ugt i32 %b_end0, %B
  %b_end  = select i1 %b_ov, i32 %B, i32 %b_end0

  %is_bt0 = icmp eq i32 %bt, 0
  br i1 %is_bt0, label %init_ring, label %init_x

init_ring:
  %stride_slot = mul nuw i64 %C64, 3
  %bs64 = zext i32 %base_slot to i64
  %sb0  = mul nuw i64 %bs64, %stride_slot
  %_r0  = add nuw i64 %sb0, %c64
  %_rp0 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_r0
  %rh0  = load <4 x float>, ptr addrspace(1) %_rp0, align 16
  %_r1a = add nuw i64 %sb0, %C64
  %_r1  = add nuw i64 %_r1a, %c64
  %_rp1 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_r1
  %rh1  = load <4 x float>, ptr addrspace(1) %_rp1, align 16
  %_c2  = shl nuw i64 %C64, 1
  %_r2a = add nuw i64 %sb0, %_c2
  %_r2  = add nuw i64 %_r2a, %c64
  %_rp2 = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_r2
  %rh2  = load <4 x float>, ptr addrspace(1) %_rp2, align 16
  br label %init_done

init_x:
  %bm3  = sub nuw i32 %b_beg, 3
  %bm2  = sub nuw i32 %b_beg, 2
  %bm1  = sub nuw i32 %b_beg, 1
  %bm3_64 = zext i32 %bm3 to i64
  %bm2_64 = zext i32 %bm2 to i64
  %bm1_64 = zext i32 %bm1 to i64
  %_x0a = mul nuw i64 %bm3_64, %C64
  %_x0i = add nuw i64 %_x0a, %c64
  %_x0p = getelementptr inbounds half, ptr addrspace(1) %x, i64 %_x0i
  %xh0_h = load <4 x half>, ptr addrspace(1) %_x0p, align 8
  %xh0  = fpext <4 x half> %xh0_h to <4 x float>
  %_x1a = mul nuw i64 %bm2_64, %C64
  %_x1i = add nuw i64 %_x1a, %c64
  %_x1p = getelementptr inbounds half, ptr addrspace(1) %x, i64 %_x1i
  %xh1_h = load <4 x half>, ptr addrspace(1) %_x1p, align 8
  %xh1  = fpext <4 x half> %xh1_h to <4 x float>
  %_x2a = mul nuw i64 %bm1_64, %C64
  %_x2i = add nuw i64 %_x2a, %c64
  %_x2p = getelementptr inbounds half, ptr addrspace(1) %x, i64 %_x2i
  %xh2_h = load <4 x half>, ptr addrspace(1) %_x2p, align 8
  %xh2  = fpext <4 x half> %xh2_h to <4 x float>
  br label %init_done

init_done:
  %h0_init = phi <4 x float> [%rh0, %init_ring], [%xh0, %init_x]
  %h1_init = phi <4 x float> [%rh1, %init_ring], [%xh1, %init_x]
  %h2_init = phi <4 x float> [%rh2, %init_ring], [%xh2, %init_x]

  ; Load 4x4 static conv weights for channels c..c+3 and transpose to wc0,wc1,wc2,wc3 (<4 x float>)!
  %wc_base = shl nuw i64 %c64, 2
  %_wp0 = getelementptr inbounds float, ptr addrspace(1) %w_conv, i64 %wc_base
  %_wp1 = getelementptr inbounds float, ptr addrspace(1) %_wp0, i64 4
  %_wp2 = getelementptr inbounds float, ptr addrspace(1) %_wp0, i64 8
  %_wp3 = getelementptr inbounds float, ptr addrspace(1) %_wp0, i64 12
  %wr0  = load <4 x float>, ptr addrspace(1) %_wp0, align 16
  %wr1  = load <4 x float>, ptr addrspace(1) %_wp1, align 16
  %wr2  = load <4 x float>, ptr addrspace(1) %_wp2, align 16
  %wr3  = load <4 x float>, ptr addrspace(1) %_wp3, align 16
  %w01_a = shufflevector <4 x float> %wr0, <4 x float> %wr1, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
  %w23_a = shufflevector <4 x float> %wr2, <4 x float> %wr3, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
  %w01_b = shufflevector <4 x float> %wr0, <4 x float> %wr1, <4 x i32> <i32 2, i32 6, i32 3, i32 7>
  %w23_b = shufflevector <4 x float> %wr2, <4 x float> %wr3, <4 x i32> <i32 2, i32 6, i32 3, i32 7>
  %wc0   = shufflevector <4 x float> %w01_a, <4 x float> %w23_a, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %wc1   = shufflevector <4 x float> %w01_a, <4 x float> %w23_a, <4 x i32> <i32 2, i32 3, i32 6, i32 7>
  %wc2   = shufflevector <4 x float> %w01_b, <4 x float> %w23_b, <4 x i32> <i32 0, i32 1, i32 4, i32 5>
  %wc3   = shufflevector <4 x float> %w01_b, <4 x float> %w23_b, <4 x i32> <i32 2, i32 3, i32 6, i32 7>

  %dyn_on = icmp ne i32 %has_dyn, 0
  %add_on = icmp ne ptr addrspace(1) %add_src, null
  %head   = lshr i32 %c, 7
  %head64 = zext i32 %head to i64
  %sc_s   = select i1 %dyn_on, float 0x3FD5555560000000, float 0x3FDC9F25C0000000
  %sc0    = insertelement <4 x float> undef, float %sc_s, i32 0
  %scale  = shufflevector <4 x float> %sc0, <4 x float> undef, <4 x i32> zeroinitializer
  br label %bloop

bloop:
  %b   = phi i32 [%b_beg, %init_done], [%bn, %bnext]
  %h0  = phi <4 x float> [%h0_init, %init_done], [%h1, %bnext]
  %h1  = phi <4 x float> [%h1_init, %init_done], [%h2, %bnext]
  %h2  = phi <4 x float> [%h2_init, %init_done], [%xv, %bnext]
  %b64 = zext i32 %b to i64
  %_xi0 = mul nuw i64 %b64, %C64
  %xidx = add nuw i64 %_xi0, %c64
  %_xp  = getelementptr inbounds half, ptr addrspace(1) %x, i64 %xidx
  %xv_h = load <4 x half>, ptr addrspace(1) %_xp, align 8
  %xv   = fpext <4 x half> %xv_h to <4 x float>
  %c0   = fmul <4 x float> %h0, %wc0
  %c1   = call <4 x float> @llvm.fma.v4f32(<4 x float> %h1, <4 x float> %wc1, <4 x float> %c0)
  %c2   = call <4 x float> @llvm.fma.v4f32(<4 x float> %h2, <4 x float> %wc2, <4 x float> %c1)
  %c3   = call <4 x float> @llvm.fma.v4f32(<4 x float> %xv, <4 x float> %wc3, <4 x float> %c2)
  br i1 %dyn_on, label %do_dyn, label %store_y

do_dyn:
  %_db0 = shl nuw i64 %b64, 5
  %_db1 = shl nuw i64 %head64, 2
  %dbase = add nuw i64 %_db0, %_db1
  %_dp0 = getelementptr inbounds float, ptr addrspace(1) %dyn_taps, i64 %dbase
  %dv   = load <4 x float>, ptr addrspace(1) %_dp0, align 16
  %d0   = shufflevector <4 x float> %dv, <4 x float> undef, <4 x i32> <i32 0,i32 0,i32 0,i32 0>
  %d1   = shufflevector <4 x float> %dv, <4 x float> undef, <4 x i32> <i32 1,i32 1,i32 1,i32 1>
  %d2   = shufflevector <4 x float> %dv, <4 x float> undef, <4 x i32> <i32 2,i32 2,i32 2,i32 2>
  %d3   = shufflevector <4 x float> %dv, <4 x float> undef, <4 x i32> <i32 3,i32 3,i32 3,i32 3>
  %t0   = call <4 x float> @llvm.fma.v4f32(<4 x float> %xv, <4 x float> %d0, <4 x float> %c3)
  %t1   = call <4 x float> @llvm.fma.v4f32(<4 x float> %h2, <4 x float> %d1, <4 x float> %t0)
  %t2   = call <4 x float> @llvm.fma.v4f32(<4 x float> %h1, <4 x float> %d2, <4 x float> %t1)
  %t3   = call <4 x float> @llvm.fma.v4f32(<4 x float> %h0, <4 x float> %d3, <4 x float> %t2)
  br label %store_y

store_y:
  %ctot = phi <4 x float> [%t3, %do_dyn], [%c3, %bloop]
  %_yt  = fadd <4 x float> %xv, %ctot
  %yv   = fmul <4 x float> %_yt, %scale
  br i1 %add_on, label %do_add, label %do_st_y

do_add:
  %_ap  = getelementptr inbounds half, ptr addrspace(1) %add_src, i64 %xidx
  %av_h = load <4 x half>, ptr addrspace(1) %_ap, align 8
  %av_s = fpext <4 x half> %av_h to <4 x float>
  %yva  = fadd <4 x float> %yv, %av_s
  br label %do_st_y

do_st_y:
  %yvf  = phi <4 x float> [%yv, %store_y], [%yva, %do_add]
  %yvh  = fptrunc <4 x float> %yvf to <4 x half>
  %_op  = getelementptr inbounds half, ptr addrspace(1) %out, i64 %xidx
  store <4 x half> %yvh, ptr addrspace(1) %_op, align 8
  br label %bnext

bnext:
  %bn = add nuw i32 %b, 1
  %cb = icmp ult i32 %bn, %b_end
  br i1 %cb, label %bloop, label %after_b

after_b:
  %is_last = icmp eq i32 %b_end, %B
  br i1 %is_last, label %st_ring, label %done

st_ring:
  %str_s = mul nuw i64 %C64, 3
  %_ns0  = add nuw i32 %base_slot, %B
  %ns_e  = urem i32 %_ns0, 9
  %nse64 = zext i32 %ns_e to i64
  %sbe   = mul nuw i64 %nse64, %str_s
  %_sr0  = add nuw i64 %sbe, %c64
  %_sp0  = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_sr0
  store <4 x float> %h1, ptr addrspace(1) %_sp0, align 16
  %_sr1a = add nuw i64 %sbe, %C64
  %_sr1  = add nuw i64 %_sr1a, %c64
  %_sp1  = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_sr1
  store <4 x float> %h2, ptr addrspace(1) %_sp1, align 16
  %_c2e  = shl nuw i64 %C64, 1
  %_sr2a = add nuw i64 %sbe, %_c2e
  %_sr2  = add nuw i64 %_sr2a, %c64
  %_sp2  = getelementptr inbounds float, ptr addrspace(1) %state_ring, i64 %_sr2
  store <4 x float> %xv, ptr addrspace(1) %_sp2, align 16
  br label %done

done:
  ret void
}

; === Wave 2H: Dual-KV 1x8192 SWA FA2 (kh-OUTER, 0 spills, 19.8KB LDS) ===
@swac_k  = internal addrspace(3) global [32 x [16 x <8 x half>]] undef, align 16
@swac_vt = internal addrspace(3) global [128 x [4 x <8 x half>]] undef, align 16
@swac_rb = internal addrspace(3) global [96 x [18 x half]] undef, align 4

%swa8k_kv_t = type { <8 x half>, <8 x half>, <8 x half>, <8 x half> }

define internal fastcc void @swa8k_wg_bar() alwaysinline {
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ret void
}

define internal fastcc float @swa8k_sigmoid_f32(float %x) alwaysinline {
  %nx = fneg float %x
  %nl = fmul float %nx, 0x3FF7154760000000
  %e  = call float @llvm.exp2.f32(float %nl)
  %d  = fadd float 1.0, %e
  %r  = call float @llvm.amdgcn.rcp.f32(float %d)
  ret float %r
}

define internal fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p, i64 8
  %h0 = load <8 x half>, ptr addrspace(1) %p, align 16
  %h1 = load <8 x half>, ptr addrspace(1) %p1, align 16
  %k0 = fmul <8 x half> %h0, <half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028>
  %k1 = fmul <8 x half> %h1, <half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028, half 0xH3028>
  %r16 = shufflevector <8 x half> %k0, <8 x half> %k1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @swa8k_ld_k16(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [32 x [16 x <8 x half>]], ptr addrspace(3) @swac_k, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [32 x [16 x <8 x half>]], ptr addrspace(3) @swac_k, i32 0, i32 %r, i32 %c1
  %v0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

define internal fastcc <16 x half> @swa8k_ld_v16(i32 %r, i32 %c0, i32 %c1) alwaysinline {
  %p0 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %r, i32 %c0
  %p1 = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %r, i32 %c1
  %v0 = load <8 x half>, ptr addrspace(3) %p0, align 16
  %v1 = load <8 x half>, ptr addrspace(3) %p1, align 16
  %r16 = shufflevector <8 x half> %v0, <8 x half> %v1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r16
}

; Reads t < base_pos from ring (k_prev/v_prev[t & 1023]), t >= base_pos from contiguous k_cur/v_cur[t - base_pos]!
define internal fastcc %swa8k_kv_t @swa8k_fetch_kv_dual(
    ptr addrspace(1) %kp, ptr addrspace(1) %vp, ptr addrspace(1) %kc, ptr addrspace(1) %vc,
    i64 %kh128, i64 %ld_d64, i32 %base_pos, i32 %tb, i32 %ld_t0, i32 %max_t, i32 %max_t1, i1 %has_kv) alwaysinline {
  br i1 %has_kv, label %do, label %sk
do:
  %t0  = add nuw i32 %tb, %ld_t0
  %t1  = add nuw i32 %t0, 1
  %ok0 = icmp ult i32 %t0, %max_t1
  %ok1 = icmp ult i32 %t1, %max_t1
  %c0  = select i1 %ok0, i32 %t0, i32 %max_t
  %c1  = select i1 %ok1, i32 %t1, i32 %max_t
  %in0 = icmp uge i32 %c0, %base_pos
  %in1 = icmp uge i32 %c1, %base_pos
  %s0_p = and i32 %c0, 1023
  %s0_c = sub i32 %c0, %base_pos
  %s0   = select i1 %in0, i32 %s0_c, i32 %s0_p
  %s1_p = and i32 %c1, 1023
  %s1_c = sub i32 %c1, %base_pos
  %s1   = select i1 %in1, i32 %s1_c, i32 %s1_p
  %kb0  = select i1 %in0, ptr addrspace(1) %kc, ptr addrspace(1) %kp
  %vb0  = select i1 %in0, ptr addrspace(1) %vc, ptr addrspace(1) %vp
  %kb1  = select i1 %in1, ptr addrspace(1) %kc, ptr addrspace(1) %kp
  %vb1  = select i1 %in1, ptr addrspace(1) %vc, ptr addrspace(1) %vp
  %s0_64 = zext i32 %s0 to i64
  %s1_64 = zext i32 %s1 to i64
  %o0a = shl nuw i64 %s0_64, 10
  %o0b = add nuw i64 %o0a, %kh128
  %o0  = add nuw i64 %o0b, %ld_d64
  %o1a = shl nuw i64 %s1_64, 10
  %o1b = add nuw i64 %o1a, %kh128
  %o1  = add nuw i64 %o1b, %ld_d64
  %pk0 = getelementptr inbounds half, ptr addrspace(1) %kb0, i64 %o0
  %pk1 = getelementptr inbounds half, ptr addrspace(1) %kb1, i64 %o1
  %pv0 = getelementptr inbounds half, ptr addrspace(1) %vb0, i64 %o0
  %pv1 = getelementptr inbounds half, ptr addrspace(1) %vb1, i64 %o1
  %k0  = load <8 x half>, ptr addrspace(1) %pk0, align 16
  %k1  = load <8 x half>, ptr addrspace(1) %pk1, align 16
  %v0  = load <8 x half>, ptr addrspace(1) %pv0, align 16
  %v1  = load <8 x half>, ptr addrspace(1) %pv1, align 16
  %r0  = insertvalue %swa8k_kv_t undef, <8 x half> %k0, 0
  %r1  = insertvalue %swa8k_kv_t %r0,   <8 x half> %k1, 1
  %r2  = insertvalue %swa8k_kv_t %r1,   <8 x half> %v0, 2
  %r3  = insertvalue %swa8k_kv_t %r2,   <8 x half> %v1, 3
  ret %swa8k_kv_t %r3
sk:
  ret %swa8k_kv_t zeroinitializer
}

define internal fastcc <8 x half> @swa8k_fetch_rb(
    ptr addrspace(1) %rb_f16, i32 %d_min, i32 %rb_r, i32 %rb_c, i1 %has_rb) alwaysinline {
  br i1 %has_rb, label %do, label %sk
do:
  %d   = add i32 %d_min, %rb_r
  %ok  = icmp ult i32 %d, 1024
  %dc  = select i1 %ok, i32 %d, i32 0
  %d64 = zext i32 %dc to i64
  %o0  = shl nuw i64 %d64, 4
  %c64 = zext i32 %rb_c to i64
  %o1  = add nuw i64 %o0, %c64
  %p   = getelementptr inbounds half, ptr addrspace(1) %rb_f16, i64 %o1
  %v   = load <8 x half>, ptr addrspace(1) %p, align 16
  %r   = select i1 %ok, <8 x half> %v, <8 x half> zeroinitializer
  ret <8 x half> %r
sk:
  ret <8 x half> zeroinitializer
}

define internal fastcc void @swa8k_store_kv_rb(
    %swa8k_kv_t %kv, <8 x half> %rbv, i1 %has_kv, i1 %has_rb,
    i32 %ld_t0, i32 %ld_d8, i32 %ld_d, i32 %rb_r, i32 %rb_c) alwaysinline {
  br i1 %has_kv, label %do_kv, label %chk_rb
do_kv:
  %k0   = extractvalue %swa8k_kv_t %kv, 0
  %k1   = extractvalue %swa8k_kv_t %kv, 1
  %v0   = extractvalue %swa8k_kv_t %kv, 2
  %v1   = extractvalue %swa8k_kv_t %kv, 3
  %lt1  = add nuw i32 %ld_t0, 1
  %lts  = lshr i32 %ld_t0, 1
  %ksw  = and i32 %lts, 3
  %kc   = xor i32 %ld_d8, %ksw
  %lk0  = getelementptr inbounds [32 x [16 x <8 x half>]], ptr addrspace(3) @swac_k, i32 0, i32 %ld_t0, i32 %kc
  %lk1  = getelementptr inbounds [32 x [16 x <8 x half>]], ptr addrspace(3) @swac_k, i32 0, i32 %lt1,   i32 %kc
  store <8 x half> %k0, ptr addrspace(3) %lk0, align 16
  store <8 x half> %k1, ptr addrspace(3) %lk1, align 16
  %tc   = lshr i32 %ld_t0, 3
  %ti   = and i32 %ld_t0, 7
  %dhi  = and i32 %ld_d8, 3
  %ve0_0 = extractelement <8 x half> %v0, i32 0
  %ve1_0 = extractelement <8 x half> %v1, i32 0
  %vp0_0 = insertelement <2 x half> undef, half %ve0_0, i32 0
  %vp1_0 = insertelement <2 x half> %vp0_0, half %ve1_0, i32 1
  %vd_0  = add nuw i32 %ld_d, 0
  %vsw_0 = xor i32 %dhi, 0
  %vch_0 = xor i32 %tc, %vsw_0
  %lp_0  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_0, i32 %vch_0
  %lph_0 = getelementptr inbounds half, ptr addrspace(3) %lp_0, i32 %ti
  store <2 x half> %vp1_0, ptr addrspace(3) %lph_0, align 4
  %ve0_1 = extractelement <8 x half> %v0, i32 1
  %ve1_1 = extractelement <8 x half> %v1, i32 1
  %vp0_1 = insertelement <2 x half> undef, half %ve0_1, i32 0
  %vp1_1 = insertelement <2 x half> %vp0_1, half %ve1_1, i32 1
  %vd_1  = add nuw i32 %ld_d, 1
  %vsw_1 = xor i32 %dhi, 0
  %vch_1 = xor i32 %tc, %vsw_1
  %lp_1  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_1, i32 %vch_1
  %lph_1 = getelementptr inbounds half, ptr addrspace(3) %lp_1, i32 %ti
  store <2 x half> %vp1_1, ptr addrspace(3) %lph_1, align 4
  %ve0_2 = extractelement <8 x half> %v0, i32 2
  %ve1_2 = extractelement <8 x half> %v1, i32 2
  %vp0_2 = insertelement <2 x half> undef, half %ve0_2, i32 0
  %vp1_2 = insertelement <2 x half> %vp0_2, half %ve1_2, i32 1
  %vd_2  = add nuw i32 %ld_d, 2
  %vsw_2 = xor i32 %dhi, 1
  %vch_2 = xor i32 %tc, %vsw_2
  %lp_2  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_2, i32 %vch_2
  %lph_2 = getelementptr inbounds half, ptr addrspace(3) %lp_2, i32 %ti
  store <2 x half> %vp1_2, ptr addrspace(3) %lph_2, align 4
  %ve0_3 = extractelement <8 x half> %v0, i32 3
  %ve1_3 = extractelement <8 x half> %v1, i32 3
  %vp0_3 = insertelement <2 x half> undef, half %ve0_3, i32 0
  %vp1_3 = insertelement <2 x half> %vp0_3, half %ve1_3, i32 1
  %vd_3  = add nuw i32 %ld_d, 3
  %vsw_3 = xor i32 %dhi, 1
  %vch_3 = xor i32 %tc, %vsw_3
  %lp_3  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_3, i32 %vch_3
  %lph_3 = getelementptr inbounds half, ptr addrspace(3) %lp_3, i32 %ti
  store <2 x half> %vp1_3, ptr addrspace(3) %lph_3, align 4
  %ve0_4 = extractelement <8 x half> %v0, i32 4
  %ve1_4 = extractelement <8 x half> %v1, i32 4
  %vp0_4 = insertelement <2 x half> undef, half %ve0_4, i32 0
  %vp1_4 = insertelement <2 x half> %vp0_4, half %ve1_4, i32 1
  %vd_4  = add nuw i32 %ld_d, 4
  %vsw_4 = xor i32 %dhi, 2
  %vch_4 = xor i32 %tc, %vsw_4
  %lp_4  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_4, i32 %vch_4
  %lph_4 = getelementptr inbounds half, ptr addrspace(3) %lp_4, i32 %ti
  store <2 x half> %vp1_4, ptr addrspace(3) %lph_4, align 4
  %ve0_5 = extractelement <8 x half> %v0, i32 5
  %ve1_5 = extractelement <8 x half> %v1, i32 5
  %vp0_5 = insertelement <2 x half> undef, half %ve0_5, i32 0
  %vp1_5 = insertelement <2 x half> %vp0_5, half %ve1_5, i32 1
  %vd_5  = add nuw i32 %ld_d, 5
  %vsw_5 = xor i32 %dhi, 2
  %vch_5 = xor i32 %tc, %vsw_5
  %lp_5  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_5, i32 %vch_5
  %lph_5 = getelementptr inbounds half, ptr addrspace(3) %lp_5, i32 %ti
  store <2 x half> %vp1_5, ptr addrspace(3) %lph_5, align 4
  %ve0_6 = extractelement <8 x half> %v0, i32 6
  %ve1_6 = extractelement <8 x half> %v1, i32 6
  %vp0_6 = insertelement <2 x half> undef, half %ve0_6, i32 0
  %vp1_6 = insertelement <2 x half> %vp0_6, half %ve1_6, i32 1
  %vd_6  = add nuw i32 %ld_d, 6
  %vsw_6 = xor i32 %dhi, 3
  %vch_6 = xor i32 %tc, %vsw_6
  %lp_6  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_6, i32 %vch_6
  %lph_6 = getelementptr inbounds half, ptr addrspace(3) %lp_6, i32 %ti
  store <2 x half> %vp1_6, ptr addrspace(3) %lph_6, align 4
  %ve0_7 = extractelement <8 x half> %v0, i32 7
  %ve1_7 = extractelement <8 x half> %v1, i32 7
  %vp0_7 = insertelement <2 x half> undef, half %ve0_7, i32 0
  %vp1_7 = insertelement <2 x half> %vp0_7, half %ve1_7, i32 1
  %vd_7  = add nuw i32 %ld_d, 7
  %vsw_7 = xor i32 %dhi, 3
  %vch_7 = xor i32 %tc, %vsw_7
  %lp_7  = getelementptr inbounds [128 x [4 x <8 x half>]], ptr addrspace(3) @swac_vt, i32 0, i32 %vd_7, i32 %vch_7
  %lph_7 = getelementptr inbounds half, ptr addrspace(3) %lp_7, i32 %ti
  store <2 x half> %vp1_7, ptr addrspace(3) %lph_7, align 4
  br label %chk_rb
chk_rb:
  br i1 %has_rb, label %do_rb, label %ret
do_rb:
  %lrb = getelementptr inbounds [96 x [18 x half]], ptr addrspace(3) @swac_rb, i32 0, i32 %rb_r, i32 %rb_c
  store <8 x half> %rbv, ptr addrspace(3) %lrb, align 4
  br label %ret
ret:
  ret void
}

define internal fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %idx) alwaysinline {
  %p0 = getelementptr inbounds [96 x [18 x half]], ptr addrspace(3) @swac_rb, i32 0, i32 %idx, i32 0
  %p1 = getelementptr inbounds half, ptr addrspace(3) %p0, i32 8
  %h0 = load <8 x half>, ptr addrspace(3) %p0, align 4
  %h1 = load <8 x half>, ptr addrspace(3) %p1, align 4
  %r0 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 0, i32 1>
  %b0 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %a0 = call float @llvm.amdgcn.fdot2(<2 x half> %r0, <2 x half> %b0, float 0.0, i1 false)
  %r1 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 2, i32 3>
  %b1 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %a1 = call float @llvm.amdgcn.fdot2(<2 x half> %r1, <2 x half> %b1, float %a0, i1 false)
  %r2 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 4, i32 5>
  %b2 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %a2 = call float @llvm.amdgcn.fdot2(<2 x half> %r2, <2 x half> %b2, float %a1, i1 false)
  %r3 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 6, i32 7>
  %b3 = shufflevector <8 x half> %h0, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %a3 = call float @llvm.amdgcn.fdot2(<2 x half> %r3, <2 x half> %b3, float %a2, i1 false)
  %r4 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 8, i32 9>
  %b4 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %a4 = call float @llvm.amdgcn.fdot2(<2 x half> %r4, <2 x half> %b4, float %a3, i1 false)
  %r5 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 10, i32 11>
  %b5 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %a5 = call float @llvm.amdgcn.fdot2(<2 x half> %r5, <2 x half> %b5, float %a4, i1 false)
  %r6 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 12, i32 13>
  %b6 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %a6 = call float @llvm.amdgcn.fdot2(<2 x half> %r6, <2 x half> %b6, float %a5, i1 false)
  %r7 = shufflevector <16 x half> %r16, <16 x half> undef, <2 x i32> <i32 14, i32 15>
  %b7 = shufflevector <8 x half> %h1, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %a7 = call float @llvm.amdgcn.fdot2(<2 x half> %r7, <2 x half> %b7, float %a6, i1 false)
  ret float %a7
}

define internal fastcc <8 x float> @swa8k_rb_mask_sink8(
    <8 x float> %s, <16 x half> %r16, float %sink, i32 %t0, i32 %q_pos, i32 %d_min) alwaysinline {
  %tk_0 = add nuw i32 %t0, 0
  %dt_0 = sub i32 %q_pos, %tk_0
  %ok_0 = icmp ult i32 %dt_0, 1024
  %ri_0 = sub i32 %dt_0, %d_min
  %rc_0 = select i1 %ok_0, i32 %ri_0, i32 0
  %rb_0 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_0)
  %e_0  = extractelement <8 x float> %s, i32 0
  %su_0 = fadd float %e_0, %rb_0
  %ss_0 = fsub float %su_0, %sink
  %em_0 = select i1 %ok_0, float %ss_0, float 0xFFF0000000000000
  %v_0  = insertelement <8 x float> %s, float %em_0, i32 0
  %tk_1 = add nuw i32 %t0, 2
  %dt_1 = sub i32 %q_pos, %tk_1
  %ok_1 = icmp ult i32 %dt_1, 1024
  %ri_1 = sub i32 %dt_1, %d_min
  %rc_1 = select i1 %ok_1, i32 %ri_1, i32 0
  %rb_1 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_1)
  %e_1  = extractelement <8 x float> %v_0, i32 1
  %su_1 = fadd float %e_1, %rb_1
  %ss_1 = fsub float %su_1, %sink
  %em_1 = select i1 %ok_1, float %ss_1, float 0xFFF0000000000000
  %v_1  = insertelement <8 x float> %v_0, float %em_1, i32 1
  %tk_2 = add nuw i32 %t0, 4
  %dt_2 = sub i32 %q_pos, %tk_2
  %ok_2 = icmp ult i32 %dt_2, 1024
  %ri_2 = sub i32 %dt_2, %d_min
  %rc_2 = select i1 %ok_2, i32 %ri_2, i32 0
  %rb_2 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_2)
  %e_2  = extractelement <8 x float> %v_1, i32 2
  %su_2 = fadd float %e_2, %rb_2
  %ss_2 = fsub float %su_2, %sink
  %em_2 = select i1 %ok_2, float %ss_2, float 0xFFF0000000000000
  %v_2  = insertelement <8 x float> %v_1, float %em_2, i32 2
  %tk_3 = add nuw i32 %t0, 6
  %dt_3 = sub i32 %q_pos, %tk_3
  %ok_3 = icmp ult i32 %dt_3, 1024
  %ri_3 = sub i32 %dt_3, %d_min
  %rc_3 = select i1 %ok_3, i32 %ri_3, i32 0
  %rb_3 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_3)
  %e_3  = extractelement <8 x float> %v_2, i32 3
  %su_3 = fadd float %e_3, %rb_3
  %ss_3 = fsub float %su_3, %sink
  %em_3 = select i1 %ok_3, float %ss_3, float 0xFFF0000000000000
  %v_3  = insertelement <8 x float> %v_2, float %em_3, i32 3
  %tk_4 = add nuw i32 %t0, 8
  %dt_4 = sub i32 %q_pos, %tk_4
  %ok_4 = icmp ult i32 %dt_4, 1024
  %ri_4 = sub i32 %dt_4, %d_min
  %rc_4 = select i1 %ok_4, i32 %ri_4, i32 0
  %rb_4 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_4)
  %e_4  = extractelement <8 x float> %v_3, i32 4
  %su_4 = fadd float %e_4, %rb_4
  %ss_4 = fsub float %su_4, %sink
  %em_4 = select i1 %ok_4, float %ss_4, float 0xFFF0000000000000
  %v_4  = insertelement <8 x float> %v_3, float %em_4, i32 4
  %tk_5 = add nuw i32 %t0, 10
  %dt_5 = sub i32 %q_pos, %tk_5
  %ok_5 = icmp ult i32 %dt_5, 1024
  %ri_5 = sub i32 %dt_5, %d_min
  %rc_5 = select i1 %ok_5, i32 %ri_5, i32 0
  %rb_5 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_5)
  %e_5  = extractelement <8 x float> %v_4, i32 5
  %su_5 = fadd float %e_5, %rb_5
  %ss_5 = fsub float %su_5, %sink
  %em_5 = select i1 %ok_5, float %ss_5, float 0xFFF0000000000000
  %v_5  = insertelement <8 x float> %v_4, float %em_5, i32 5
  %tk_6 = add nuw i32 %t0, 12
  %dt_6 = sub i32 %q_pos, %tk_6
  %ok_6 = icmp ult i32 %dt_6, 1024
  %ri_6 = sub i32 %dt_6, %d_min
  %rc_6 = select i1 %ok_6, i32 %ri_6, i32 0
  %rb_6 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_6)
  %e_6  = extractelement <8 x float> %v_5, i32 6
  %su_6 = fadd float %e_6, %rb_6
  %ss_6 = fsub float %su_6, %sink
  %em_6 = select i1 %ok_6, float %ss_6, float 0xFFF0000000000000
  %v_6  = insertelement <8 x float> %v_5, float %em_6, i32 6
  %tk_7 = add nuw i32 %t0, 14
  %dt_7 = sub i32 %q_pos, %tk_7
  %ok_7 = icmp ult i32 %dt_7, 1024
  %ri_7 = sub i32 %dt_7, %d_min
  %rc_7 = select i1 %ok_7, i32 %ri_7, i32 0
  %rb_7 = call fastcc float @swa8k_rb_dot16(<16 x half> %r16, i32 %rc_7)
  %e_7  = extractelement <8 x float> %v_6, i32 7
  %su_7 = fadd float %e_7, %rb_7
  %ss_7 = fsub float %su_7, %sink
  %em_7 = select i1 %ok_7, float %ss_7, float 0xFFF0000000000000
  %v_7  = insertelement <8 x float> %v_6, float %em_7, i32 7
  ret <8 x float> %v_7
}

define internal fastcc float @swa8k_max8(<8 x float> %v) alwaysinline {
  %e0 = extractelement <8 x float> %v, i32 0
  %e1 = extractelement <8 x float> %v, i32 1
  %e2 = extractelement <8 x float> %v, i32 2
  %e3 = extractelement <8 x float> %v, i32 3
  %e4 = extractelement <8 x float> %v, i32 4
  %e5 = extractelement <8 x float> %v, i32 5
  %e6 = extractelement <8 x float> %v, i32 6
  %e7 = extractelement <8 x float> %v, i32 7
  %m0 = call float @llvm.maxnum.f32(float %e0, float %e1)
  %m1 = call float @llvm.maxnum.f32(float %e2, float %e3)
  %m2 = call float @llvm.maxnum.f32(float %e4, float %e5)
  %m3 = call float @llvm.maxnum.f32(float %e6, float %e7)
  %m4 = call float @llvm.maxnum.f32(float %m0, float %m1)
  %m5 = call float @llvm.maxnum.f32(float %m2, float %m3)
  %m6 = call float @llvm.maxnum.f32(float %m4, float %m5)
  ret float %m6
}

define internal fastcc float @swa8k_swap16_f32(float %v, i32 %addr) alwaysinline {
  %vi = bitcast float %v to i32
  %ri = call i32 @llvm.amdgcn.ds.bpermute(i32 %addr, i32 %vi)
  %rf = bitcast i32 %ri to float
  ret float %rf
}

define internal fastcc { <8 x half>, float } @swa8k_exp8_f16(<8 x float> %v, float %m) alwaysinline {
  %m0 = insertelement <8 x float> undef, float %m, i32 0
  %m8 = shufflevector <8 x float> %m0, <8 x float> undef, <8 x i32> zeroinitializer
  %d8 = fsub <8 x float> %v, %m8
  %d_0 = extractelement <8 x float> %d8, i32 0
  %ex_0 = call float @llvm.exp2.f32(float %d_0)
  %eh_0 = fptrunc float %ex_0 to half
  %h_0 = insertelement <8 x half> undef, half %eh_0, i32 0
  %d_1 = extractelement <8 x float> %d8, i32 1
  %ex_1 = call float @llvm.exp2.f32(float %d_1)
  %eh_1 = fptrunc float %ex_1 to half
  %h_1 = insertelement <8 x half> %h_0, half %eh_1, i32 1
  %d_2 = extractelement <8 x float> %d8, i32 2
  %ex_2 = call float @llvm.exp2.f32(float %d_2)
  %eh_2 = fptrunc float %ex_2 to half
  %h_2 = insertelement <8 x half> %h_1, half %eh_2, i32 2
  %d_3 = extractelement <8 x float> %d8, i32 3
  %ex_3 = call float @llvm.exp2.f32(float %d_3)
  %eh_3 = fptrunc float %ex_3 to half
  %h_3 = insertelement <8 x half> %h_2, half %eh_3, i32 3
  %d_4 = extractelement <8 x float> %d8, i32 4
  %ex_4 = call float @llvm.exp2.f32(float %d_4)
  %eh_4 = fptrunc float %ex_4 to half
  %h_4 = insertelement <8 x half> %h_3, half %eh_4, i32 4
  %d_5 = extractelement <8 x float> %d8, i32 5
  %ex_5 = call float @llvm.exp2.f32(float %d_5)
  %eh_5 = fptrunc float %ex_5 to half
  %h_5 = insertelement <8 x half> %h_4, half %eh_5, i32 5
  %d_6 = extractelement <8 x float> %d8, i32 6
  %ex_6 = call float @llvm.exp2.f32(float %d_6)
  %eh_6 = fptrunc float %ex_6 to half
  %h_6 = insertelement <8 x half> %h_5, half %eh_6, i32 6
  %d_7 = extractelement <8 x float> %d8, i32 7
  %ex_7 = call float @llvm.exp2.f32(float %d_7)
  %eh_7 = fptrunc float %ex_7 to half
  %h_7 = insertelement <8 x half> %h_6, half %eh_7, i32 7
  %s01 = fadd float %ex_0, %ex_1
  %s23 = fadd float %ex_2, %ex_3
  %s45 = fadd float %ex_4, %ex_5
  %s67 = fadd float %ex_6, %ex_7
  %s03 = fadd float %s01, %s23
  %s47 = fadd float %s45, %s67
  %sum = fadd float %s03, %s47
  %r0  = insertvalue { <8 x half>, float } undef, <8 x half> %h_7, 0
  %r1  = insertvalue { <8 x half>, float } %r0,   float %sum, 1
  ret { <8 x half>, float } %r1
}

define internal fastcc <16 x half> @swa8k_pack_p16(<8 x half> %ph, i32 %p16_a, i32 %half) alwaysinline {
  %v4 = bitcast <8 x half> %ph to <4 x i32>
  %w0 = extractelement <4 x i32> %v4, i32 0
  %w1 = extractelement <4 x i32> %v4, i32 1
  %w2 = extractelement <4 x i32> %v4, i32 2
  %w3 = extractelement <4 x i32> %v4, i32 3
  %o0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %w0)
  %o1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %w1)
  %o2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %w2)
  %o3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %p16_a, i32 %w3)
  %h1 = icmp ne i32 %half, 0
  %e0 = select i1 %h1, i32 %o0, i32 %w0
  %e1 = select i1 %h1, i32 %o1, i32 %w1
  %e2 = select i1 %h1, i32 %o2, i32 %w2
  %e3 = select i1 %h1, i32 %o3, i32 %w3
  %d0 = select i1 %h1, i32 %w0, i32 %o0
  %d1 = select i1 %h1, i32 %w1, i32 %o1
  %d2 = select i1 %h1, i32 %w2, i32 %o2
  %d3 = select i1 %h1, i32 %w3, i32 %o3
  %a0 = bitcast i32 %e0 to <2 x half>
  %a1 = bitcast i32 %e1 to <2 x half>
  %a2 = bitcast i32 %e2 to <2 x half>
  %a3 = bitcast i32 %e3 to <2 x half>
  %b0 = bitcast i32 %d0 to <2 x half>
  %b1 = bitcast i32 %d1 to <2 x half>
  %b2 = bitcast i32 %d2 to <2 x half>
  %b3 = bitcast i32 %d3 to <2 x half>
  %q0 = shufflevector <2 x half> %a0, <2 x half> %b0, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %q1 = shufflevector <2 x half> %a1, <2 x half> %b1, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %q2 = shufflevector <2 x half> %a2, <2 x half> %b2, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %q3 = shufflevector <2 x half> %a3, <2 x half> %b3, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  %lo = shufflevector <4 x half> %q0, <4 x half> %q1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %hi = shufflevector <4 x half> %q2, <4 x half> %q3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %p16 = shufflevector <8 x half> %lo, <8 x half> %hi, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %p16
}


define amdgpu_kernel void @ink_attn_flash_swa_8k_w32(
    ptr addrspace(1) noalias readonly %Q,
    ptr addrspace(1) noalias readonly %R,
    ptr addrspace(1) noalias readonly %sinks,
    ptr addrspace(1) noalias readonly %rb_f16,
    ptr addrspace(1) noalias readonly %kp,
    ptr addrspace(1) noalias readonly %vp,
    ptr addrspace(1) noalias readonly %kc,
    ptr addrspace(1) noalias readonly %vc,
    ptr addrspace(1) noalias readonly %gate_f16,
    ptr addrspace(1) noalias writeonly %out_f16,
    i32 %base_pos, i32 %B) #10 {
entry:
  %wg    = call i32 @llvm.amdgcn.workgroup.id.x()
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %p16_x = xor i32 %lane, 16
  %p16_a = shl nuw i32 %p16_x, 2
  ; kh-OUTER: all n_qt WGs of kh=0 run consecutively for 100% MALL hit!
  %nqt0  = add nuw i32 %B, 63
  %nqt   = lshr i32 %nqt0, 6
  %kh    = udiv i32 %wg, %nqt
  %qt    = urem i32 %wg, %nqt
  %w_tok = udiv i32 %wave, 3
  %sub_h = urem i32 %wave, 3
  %kh3   = mul nuw i32 %kh, 3
  %qh    = add nuw i32 %kh3, %sub_h
  %q_wg0 = shl nuw i32 %qt, 6
  %w16   = shl nuw i32 %w_tok, 4
  %q_b0  = add nuw i32 %q_wg0, %w16
  %Bm1   = sub nuw i32 %B, 1
  %qh64  = zext i32 %qh to i64
  %qh128_32 = shl nuw i32 %qh, 7
  %kh64  = zext i32 %kh to i64
  %kh128 = shl nuw i64 %kh64, 7
  %q_row = add nuw i32 %q_b0, %l16
  %q_ok  = icmp ult i32 %q_row, %B
  %q_cl  = select i1 %q_ok, i32 %q_row, i32 %Bm1
  %q_cl64 = zext i32 %q_cl to i64
  %q_pos = add nuw i32 %base_pos, %q_cl

  %_qo32 = mul nuw i32 %q_cl, 3072
  %q_off32 = add nuw i32 %_qo32, %qh128_32
  %q_off = zext i32 %q_off32 to i64
  %pq0   = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %q_off
  %pq_0 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 0
  %q0 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_0)
  %pq_1 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 16
  %q1 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_1)
  %pq_2 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 32
  %q2 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_2)
  %pq_3 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 48
  %q3 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_3)
  %pq_4 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 64
  %q4 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_4)
  %pq_5 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 80
  %q5 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_5)
  %pq_6 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 96
  %q6 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_6)
  %pq_7 = getelementptr inbounds half, ptr addrspace(1) %pq0, i64 112
  %q7 = call fastcc <16 x half> @swa8k_ld_q16(ptr addrspace(1) %pq_7)

  %qh16  = shl nuw i64 %qh64, 4
  %_ro0  = mul nuw i64 %q_cl64, 384
  %r_off = add nuw i64 %_ro0, %qh16
  %pr0   = getelementptr inbounds float, ptr addrspace(1) %R, i64 %r_off
  %rv0   = load <4 x float>, ptr addrspace(1) %pr0, align 16
  %pr1   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 4
  %rv1   = load <4 x float>, ptr addrspace(1) %pr1, align 16
  %pr2   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 8
  %rv2   = load <4 x float>, ptr addrspace(1) %pr2, align 16
  %pr3   = getelementptr inbounds float, ptr addrspace(1) %pr0, i64 12
  %rv3   = load <4 x float>, ptr addrspace(1) %pr3, align 16
  %rh0   = fptrunc <4 x float> %rv0 to <4 x half>
  %rh1   = fptrunc <4 x float> %rv1 to <4 x half>
  %rh2   = fptrunc <4 x float> %rv2 to <4 x half>
  %rh3   = fptrunc <4 x float> %rv3 to <4 x half>
  %ra0   = shufflevector <4 x half> %rh0, <4 x half> %rh1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %ra1   = shufflevector <4 x half> %rh2, <4 x half> %rh3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %r16   = shufflevector <8 x half> %ra0, <8 x half> %ra1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>

  %_sk0  = mul nuw i64 %q_cl64, 24
  %_sk1  = add nuw i64 %_sk0, %qh64
  %_skp  = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %_sk1
  %sk_r  = load float, ptr addrspace(1) %_skp, align 4
  %sink  = fmul float %sk_r, 0x3FF7154760000000

  %q_end0 = add nuw i32 %q_wg0, 63
  %q_oke  = icmp ult i32 %q_end0, %B
  %q_max  = select i1 %q_oke, i32 %q_end0, i32 %Bm1
  %max_t  = add nuw i32 %base_pos, %q_max
  %max_t1 = add nuw i32 %max_t, 1
  %p_wg0  = add nuw i32 %base_pos, %q_wg0
  %p_wg1  = add nuw i32 %p_wg0, 1
  %swa_gt = icmp ugt i32 %p_wg1, 1024
  %_km_r  = sub nuw i32 %p_wg1, 1024
  %_km_a  = and i32 %_km_r, -32
  %k_min  = select i1 %swa_gt, i32 %_km_a, i32 0

  %has_kv = icmp ult i32 %tid, 256
  %ld_tg  = lshr i32 %tid, 4
  %ld_t0  = shl nuw i32 %ld_tg, 1
  %ld_d8  = and i32 %tid, 15
  %ld_d   = shl nuw i32 %ld_d8, 3
  %ld_d64 = zext i32 %ld_d to i64
  %has_rb = icmp uge i32 %tid, 192
  %rb_t   = sub i32 %tid, 192
  %rb_r   = lshr i32 %rb_t, 1
  %rb_ch  = and i32 %rb_t, 1
  %rb_c   = shl nuw i32 %rb_ch, 3

  %l16_hi = add nuw i32 %l16, 16
  %k_rs   = lshr i32 %l16, 1
  %k_rsw  = and i32 %k_rs, 3

  %tb0_p31 = add nuw i32 %k_min, 31
  %dm0     = sub i32 %p_wg0, %tb0_p31
  %kv_p0   = call fastcc %swa8k_kv_t @swa8k_fetch_kv_dual(ptr addrspace(1) %kp, ptr addrspace(1) %vp, ptr addrspace(1) %kc, ptr addrspace(1) %vc, i64 %kh128, i64 %ld_d64, i32 %base_pos, i32 %k_min, i32 %ld_t0, i32 %max_t, i32 %max_t1, i1 %has_kv)
  %rb_p0   = call fastcc <8 x half> @swa8k_fetch_rb(ptr addrspace(1) %rb_f16, i32 %dm0, i32 %rb_r, i32 %rb_c, i1 %has_rb)
  br label %t_loop

t_loop:
  %tb  = phi i32 [%k_min, %entry], [%tb_n, %t_loop]
  %kv  = phi %swa8k_kv_t [%kv_p0, %entry], [%kv_nx, %t_loop]
  %rbv = phi <8 x half> [%rb_p0, %entry], [%rb_nx, %t_loop]
  %m   = phi float [0.0, %entry], [%m_n, %t_loop]
  %l   = phi float [1.0, %entry], [%l_n, %t_loop]
  %o0  = phi <8 x float> [zeroinitializer, %entry], [%o0_n, %t_loop]
  %o1  = phi <8 x float> [zeroinitializer, %entry], [%o1_n, %t_loop]
  %o2  = phi <8 x float> [zeroinitializer, %entry], [%o2_n, %t_loop]
  %o3  = phi <8 x float> [zeroinitializer, %entry], [%o3_n, %t_loop]
  %o4  = phi <8 x float> [zeroinitializer, %entry], [%o4_n, %t_loop]
  %o5  = phi <8 x float> [zeroinitializer, %entry], [%o5_n, %t_loop]
  %o6  = phi <8 x float> [zeroinitializer, %entry], [%o6_n, %t_loop]
  %o7  = phi <8 x float> [zeroinitializer, %entry], [%o7_n, %t_loop]

  call fastcc void @swa8k_store_kv_rb(%swa8k_kv_t %kv, <8 x half> %rbv, i1 %has_kv, i1 %has_rb, i32 %ld_t0, i32 %ld_d8, i32 %ld_d, i32 %rb_r, i32 %rb_c)
  call fastcc void @swa8k_wg_bar()

  %tb_n  = add nuw i32 %tb, 32
  %more  = icmp ult i32 %tb_n, %max_t1
  %tb_cl = select i1 %more, i32 %tb_n, i32 %tb
  %tbn31 = add nuw i32 %tb_cl, 31
  %dmn   = sub i32 %p_wg0, %tbn31
  %kv_nx = call fastcc %swa8k_kv_t @swa8k_fetch_kv_dual(ptr addrspace(1) %kp, ptr addrspace(1) %vp, ptr addrspace(1) %kc, ptr addrspace(1) %vc, i64 %kh128, i64 %ld_d64, i32 %base_pos, i32 %tb_cl, i32 %ld_t0, i32 %max_t, i32 %max_t1, i1 %has_kv)
  %rb_nx = call fastcc <8 x half> @swa8k_fetch_rb(ptr addrspace(1) %rb_f16, i32 %dmn, i32 %rb_r, i32 %rb_c, i1 %has_rb)
  %kc0_0 = xor i32 0, %k_rsw
  %kc1_0 = xor i32 1, %k_rsw
  %kl_0  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_0, i32 %kc1_0)
  %kh_0  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_0, i32 %kc1_0)
  %slo_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_0, <16 x half> %q0, <8 x float> zeroinitializer)
  %shi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_0, <16 x half> %q0, <8 x float> zeroinitializer)
  %kc0_1 = xor i32 2, %k_rsw
  %kc1_1 = xor i32 3, %k_rsw
  %kl_1  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_1, i32 %kc1_1)
  %kh_1  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_1, i32 %kc1_1)
  %slo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_1, <16 x half> %q1, <8 x float> %slo_0)
  %shi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_1, <16 x half> %q1, <8 x float> %shi_0)
  %kc0_2 = xor i32 4, %k_rsw
  %kc1_2 = xor i32 5, %k_rsw
  %kl_2  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_2, i32 %kc1_2)
  %kh_2  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_2, i32 %kc1_2)
  %slo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_2, <16 x half> %q2, <8 x float> %slo_1)
  %shi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_2, <16 x half> %q2, <8 x float> %shi_1)
  %kc0_3 = xor i32 6, %k_rsw
  %kc1_3 = xor i32 7, %k_rsw
  %kl_3  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_3, i32 %kc1_3)
  %kh_3  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_3, i32 %kc1_3)
  %slo_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_3, <16 x half> %q3, <8 x float> %slo_2)
  %shi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_3, <16 x half> %q3, <8 x float> %shi_2)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %kc0_4 = xor i32 8, %k_rsw
  %kc1_4 = xor i32 9, %k_rsw
  %kl_4  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_4, i32 %kc1_4)
  %kh_4  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_4, i32 %kc1_4)
  %slo_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_4, <16 x half> %q4, <8 x float> %slo_3)
  %shi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_4, <16 x half> %q4, <8 x float> %shi_3)
  %kc0_5 = xor i32 10, %k_rsw
  %kc1_5 = xor i32 11, %k_rsw
  %kl_5  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_5, i32 %kc1_5)
  %kh_5  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_5, i32 %kc1_5)
  %slo_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_5, <16 x half> %q5, <8 x float> %slo_4)
  %shi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_5, <16 x half> %q5, <8 x float> %shi_4)
  %kc0_6 = xor i32 12, %k_rsw
  %kc1_6 = xor i32 13, %k_rsw
  %kl_6  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_6, i32 %kc1_6)
  %kh_6  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_6, i32 %kc1_6)
  %slo_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_6, <16 x half> %q6, <8 x float> %slo_5)
  %shi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_6, <16 x half> %q6, <8 x float> %shi_5)
  %kc0_7 = xor i32 14, %k_rsw
  %kc1_7 = xor i32 15, %k_rsw
  %kl_7  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16, i32 %kc0_7, i32 %kc1_7)
  %kh_7  = call fastcc <16 x half> @swa8k_ld_k16(i32 %l16_hi, i32 %kc0_7, i32 %kc1_7)
  %slo_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kl_7, <16 x half> %q7, <8 x float> %slo_6)
  %shi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %kh_7, <16 x half> %q7, <8 x float> %shi_6)
  %tb_p31 = add nuw i32 %tb, 31
  %d_min  = sub i32 %p_wg0, %tb_p31
  %t0_b   = add nuw i32 %tb, %half
  %t1_b   = add nuw i32 %t0_b, 16
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sc_lo  = call fastcc <8 x float> @swa8k_rb_mask_sink8(<8 x float> %slo_7, <16 x half> %r16, float %sink, i32 %t0_b, i32 %q_pos, i32 %d_min)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %sc_hi  = call fastcc <8 x float> @swa8k_rb_mask_sink8(<8 x float> %shi_7, <16 x half> %r16, float %sink, i32 %t1_b, i32 %q_pos, i32 %d_min)

  %lm0    = call fastcc float @swa8k_max8(<8 x float> %sc_lo)
  %lm1    = call fastcc float @swa8k_max8(<8 x float> %sc_hi)
  %lm01   = call float @llvm.maxnum.f32(float %lm0, float %lm1)
  %lm_o   = call fastcc float @swa8k_swap16_f32(float %lm01, i32 %p16_a)
  %tm_b   = call float @llvm.maxnum.f32(float %lm01, float %lm_o)
  %m_n    = call float @llvm.maxnum.f32(float %m, float %tm_b)
  %dm     = fsub float %m, %m_n
  %al     = call float @llvm.exp2.f32(float %dm)
  %ep0    = call fastcc { <8 x half>, float } @swa8k_exp8_f16(<8 x float> %sc_lo, float %m_n)
  %ep1    = call fastcc { <8 x half>, float } @swa8k_exp8_f16(<8 x float> %sc_hi, float %m_n)
  %p0h    = extractvalue { <8 x half>, float } %ep0, 0
  %ls0    = extractvalue { <8 x half>, float } %ep0, 1
  %p1h    = extractvalue { <8 x half>, float } %ep1, 0
  %ls1    = extractvalue { <8 x half>, float } %ep1, 1
  %ls01   = fadd float %ls0, %ls1
  %ls_o   = call fastcc float @swa8k_swap16_f32(float %ls01, i32 %p16_a)
  %ls_t   = fadd float %ls01, %ls_o
  %l_n    = call float @llvm.fma.f32(float %l, float %al, float %ls_t)
  %fp0    = call fastcc <16 x half> @swa8k_pack_p16(<8 x half> %p0h, i32 %p16_a, i32 %half)
  %fp1    = call fastcc <16 x half> @swa8k_pack_p16(<8 x half> %p1h, i32 %p16_a, i32 %half)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %a0    = insertelement <8 x float> undef, float %al, i32 0
  %a8    = shufflevector <8 x float> %a0, <8 x float> undef, <8 x i32> zeroinitializer
  %vsh_e = lshr i32 %l16, 3
  %vhm_e = and i32 %vsh_e, 3
  %vsw_e = xor i32 %vhm_e, %k_rsw
  %vc0_0 = xor i32 0, %vsw_e
  %vc1_0 = xor i32 1, %vsw_e
  %vc2_0 = xor i32 2, %vsw_e
  %vc3_0 = xor i32 3, %vsw_e
  ; Group 0..3: 4 independent fp0 WMMAs -> 4 independent fp1 WMMAs (128 cyc gap >> 32 cyc WMMA latency, 0 spills!)
  %vr_0  = add nuw i32 %l16, 0
  %vr_1  = add nuw i32 %l16, 16
  %vr_2  = add nuw i32 %l16, 32
  %vr_3  = add nuw i32 %l16, 48
  %os_0  = fmul <8 x float> %o0, %a8
  %v0_0  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_0, i32 %vc0_0, i32 %vc1_0)
  %o1_0  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_0, <16 x half> %fp0, <8 x float> %os_0)
  %os_1  = fmul <8 x float> %o1, %a8
  %v0_1  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_1, i32 %vc2_0, i32 %vc3_0)
  %o1_1  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_1, <16 x half> %fp0, <8 x float> %os_1)
  %os_2  = fmul <8 x float> %o2, %a8
  %v0_2  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_2, i32 %vc0_0, i32 %vc1_0)
  %o1_2  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_2, <16 x half> %fp0, <8 x float> %os_2)
  %os_3  = fmul <8 x float> %o3, %a8
  %v0_3  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_3, i32 %vc2_0, i32 %vc3_0)
  %o1_3  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_3, <16 x half> %fp0, <8 x float> %os_3)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %v1_0  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_0, i32 %vc2_0, i32 %vc3_0)
  %o0_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_0, <16 x half> %fp1, <8 x float> %o1_0)
  %v1_1  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_1, i32 %vc0_0, i32 %vc1_0)
  %o1_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_1, <16 x half> %fp1, <8 x float> %o1_1)
  %v1_2  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_2, i32 %vc2_0, i32 %vc3_0)
  %o2_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_2, <16 x half> %fp1, <8 x float> %o1_2)
  %v1_3  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_3, i32 %vc0_0, i32 %vc1_0)
  %o3_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_3, <16 x half> %fp1, <8 x float> %o1_3)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  ; Group 4..7: 4 independent fp0 WMMAs -> 4 independent fp1 WMMAs
  %vr_4  = add nuw i32 %l16, 64
  %vr_5  = add nuw i32 %l16, 80
  %vr_6  = add nuw i32 %l16, 96
  %vr_7  = add nuw i32 %l16, 112
  %os_4  = fmul <8 x float> %o4, %a8
  %v0_4  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_4, i32 %vc0_0, i32 %vc1_0)
  %o1_4  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_4, <16 x half> %fp0, <8 x float> %os_4)
  %os_5  = fmul <8 x float> %o5, %a8
  %v0_5  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_5, i32 %vc2_0, i32 %vc3_0)
  %o1_5  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_5, <16 x half> %fp0, <8 x float> %os_5)
  %os_6  = fmul <8 x float> %o6, %a8
  %v0_6  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_6, i32 %vc0_0, i32 %vc1_0)
  %o1_6  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_6, <16 x half> %fp0, <8 x float> %os_6)
  %os_7  = fmul <8 x float> %o7, %a8
  %v0_7  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_7, i32 %vc2_0, i32 %vc3_0)
  %o1_7  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v0_7, <16 x half> %fp0, <8 x float> %os_7)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %v1_4  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_4, i32 %vc2_0, i32 %vc3_0)
  %o4_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_4, <16 x half> %fp1, <8 x float> %o1_4)
  %v1_5  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_5, i32 %vc0_0, i32 %vc1_0)
  %o5_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_5, <16 x half> %fp1, <8 x float> %o1_5)
  %v1_6  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_6, i32 %vc2_0, i32 %vc3_0)
  %o6_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_6, <16 x half> %fp1, <8 x float> %o1_6)
  %v1_7  = call fastcc <16 x half> @swa8k_ld_v16(i32 %vr_7, i32 %vc0_0, i32 %vc1_0)
  %o7_n  = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v1_7, <16 x half> %fp1, <8 x float> %o1_7)
  call fastcc void @swa8k_wg_bar()
  br i1 %more, label %t_loop, label %epilogue
epilogue:
  %tid_ep  = call i32 asm "", "=v,0"(i32 %tid)
  %w_ep    = lshr i32 %tid_ep, 5
  %wt_ep   = udiv i32 %w_ep, 3
  %sh_ep   = urem i32 %w_ep, 3
  %qh_ep   = add nuw i32 %kh3, %sh_ep
  %l16_ep  = and i32 %tid_ep, 15
  %w16_ep  = shl nuw i32 %wt_ep, 4
  %qb0_ep  = add nuw i32 %q_wg0, %w16_ep
  %qr_ep   = add nuw i32 %qb0_ep, %l16_ep
  %qok_ep  = icmp ult i32 %qr_ep, %B
  br i1 %qok_ep, label %ep_w, label %done
ep_w:
  %inv_l   = call float @llvm.amdgcn.rcp.f32(float %l_n)
  %_qo_e0  = mul nuw i32 %qr_ep, 3072
  %qh128_e = shl nuw i32 %qh_ep, 7
  %qoff_e  = add nuw i32 %_qo_e0, %qh128_e
  %qo_ep   = zext i32 %qoff_e to i64
  %elds4 = getelementptr inbounds [384 x <4 x float>], ptr addrspace(3) @swac_k, i32 0, i32 %tid
  %t4    = shl nuw i32 %tid, 2
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %ep_d
ep_d:
  %d   = phi i32 [ 0, %ep_w ], [ %d_n, %ep_dn ]
  %c1  = icmp eq i32 %d, 1
  %v1  = select i1 %c1, <8 x float> %o1_n, <8 x float> %o0_n
  %c2  = icmp eq i32 %d, 2
  %v2  = select i1 %c2, <8 x float> %o2_n, <8 x float> %v1
  %c3  = icmp eq i32 %d, 3
  %v3  = select i1 %c3, <8 x float> %o3_n, <8 x float> %v2
  %c4  = icmp eq i32 %d, 4
  %v4  = select i1 %c4, <8 x float> %o4_n, <8 x float> %v3
  %c5  = icmp eq i32 %d, 5
  %v5  = select i1 %c5, <8 x float> %o5_n, <8 x float> %v4
  %c6  = icmp eq i32 %d, 6
  %v6  = select i1 %c6, <8 x float> %o6_n, <8 x float> %v5
  %c7  = icmp eq i32 %d, 7
  %ov8 = select i1 %c7, <8 x float> %o7_n, <8 x float> %v6
  %fo_lo = shufflevector <8 x float> %ov8, <8 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %fo_hi = shufflevector <8 x float> %ov8, <8 x float> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %db  = shl nuw i32 %d, 4
  %d0  = add nuw i32 %db, %half
  br label %ep_p
ep_p:
  %ep  = phi i32 [ 0, %ep_d ], [ 1, %ep_pn ]
  %is1 = icmp ne i32 %ep, 0
  %v4p = select i1 %is1, <4 x float> %fo_hi, <4 x float> %fo_lo
  store <4 x float> %v4p, ptr addrspace(3) %elds4, align 16
  %p8  = shl nuw i32 %ep, 3
  %dp  = add nuw i32 %d0, %p8
  br label %ep_i
ep_i:
  %ei  = phi i32 [ 0, %ep_p ], [ %ei_n, %ep_in ]
  %li  = add nuw i32 %t4, %ei
  %pe  = getelementptr inbounds [1536 x float], ptr addrspace(3) @swac_k, i32 0, i32 %li
  %ov  = load float, ptr addrspace(3) %pe, align 4
  %i2  = shl nuw i32 %ei, 1
  %di  = add nuw i32 %dp, %i2
  %d64 = zext i32 %di to i64
  %off = add nuw i64 %qo_ep, %d64
  %pg  = getelementptr inbounds half, ptr addrspace(1) %gate_f16, i64 %off
  %gh  = load half, ptr addrspace(1) %pg, align 2
  %gf  = fpext half %gh to float
  %sg  = call fastcc float @swa8k_sigmoid_f32(float %gf)
  %ovn = fmul float %ov, %inv_l
  %yo  = fmul float %ovn, %sg
  %yh  = fptrunc float %yo to half
  %poh = getelementptr inbounds half, ptr addrspace(1) %out_f16, i64 %off
  store half %yh, ptr addrspace(1) %poh, align 2
  br label %ep_in
ep_in:
  %ei_n = add nuw i32 %ei, 1
  %eic  = icmp ult i32 %ei_n, 4
  br i1 %eic, label %ep_i, label %ep_pn, !llvm.loop !0
ep_pn:
  br i1 %is1, label %ep_dn, label %ep_p, !llvm.loop !0
ep_dn:
  %d_n = add nuw i32 %d, 1
  %dc  = icmp ult i32 %d_n, 8
  br i1 %dc, label %ep_d, label %done, !llvm.loop !0
done:
  ret void
}



