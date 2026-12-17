; Wave 12 Zero-Spill gfx1151 AMDGCN Kernels (Ninmu Labs)
; - Wave 12A: Zero-LDS GPU-side Q8_128 TP AllReduce pack & symmetric unpack+sum

; ============================================================================
; Wave 12A: ds41_tp_pack_q8_w32 — Pack [n_blocks * 128] FP32 -> Q8_128 (132 B/blk)
; Layout per 128-elem block: [4B float scale][128B int8 quants]
; 1 Wave32 (32 threads) per 128-elem block (4 floats/lane), 0 LDS, 0 spills!
; ============================================================================
define amdgpu_kernel void @ds41_tp_pack_q8_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %n_blocks) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %blk0 = shl i32 %gid, 2
  %blk  = add i32 %blk0, %wave
  %oob  = icmp uge i32 %blk, %n_blocks
  br i1 %oob, label %done, label %body

body:
  %blk64  = zext i32 %blk to i64
  %lane64 = zext i32 %lane to i64
  %base_f = shl i64 %blk64, 7
  %off_f  = shl i64 %lane64, 2
  %idx0   = add i64 %base_f, %off_f
  %p_v4   = getelementptr inbounds float, ptr addrspace(1) %src, i64 %idx0
  %v4     = load <4 x float>, ptr addrspace(1) %p_v4, align 16

  %f0 = extractelement <4 x float> %v4, i32 0
  %f1 = extractelement <4 x float> %v4, i32 1
  %f2 = extractelement <4 x float> %v4, i32 2
  %f3 = extractelement <4 x float> %v4, i32 3

  %a0 = call float @llvm.fabs.f32(float %f0)
  %a1 = call float @llvm.fabs.f32(float %f1)
  %a2 = call float @llvm.fabs.f32(float %f2)
  %a3 = call float @llvm.fabs.f32(float %f3)
  %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)
  %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)
  %lm  = call float @llvm.maxnum.f32(float %m01, float %m23)

  ; 5-step Wave32 butterfly max-reduce via ds_bpermute (0 LDS!)
  %x16 = xor i32 %lane, 16
  %s16 = shl i32 %x16, 2
  %b0  = bitcast float %lm to i32
  %r16 = call i32 @llvm.amdgcn.ds.bpermute(i32 %s16, i32 %b0)
  %f16 = bitcast i32 %r16 to float
  %mx1 = call float @llvm.maxnum.f32(float %lm, float %f16)

  %x8  = xor i32 %lane, 8
  %s8  = shl i32 %x8, 2
  %b1  = bitcast float %mx1 to i32
  %r8  = call i32 @llvm.amdgcn.ds.bpermute(i32 %s8, i32 %b1)
  %f8  = bitcast i32 %r8 to float
  %mx2 = call float @llvm.maxnum.f32(float %mx1, float %f8)

  %x4  = xor i32 %lane, 4
  %s4  = shl i32 %x4, 2
  %b2  = bitcast float %mx2 to i32
  %r4  = call i32 @llvm.amdgcn.ds.bpermute(i32 %s4, i32 %b2)
  %f4  = bitcast i32 %r4 to float
  %mx3 = call float @llvm.maxnum.f32(float %mx2, float %f4)

  %x2  = xor i32 %lane, 2
  %s2  = shl i32 %x2, 2
  %b3  = bitcast float %mx3 to i32
  %r2  = call i32 @llvm.amdgcn.ds.bpermute(i32 %s2, i32 %b3)
  %f2r = bitcast i32 %r2 to float
  %mx4 = call float @llvm.maxnum.f32(float %mx3, float %f2r)

  %x1  = xor i32 %lane, 1
  %s1  = shl i32 %x1, 2
  %b4  = bitcast float %mx4 to i32
  %r1  = call i32 @llvm.amdgcn.ds.bpermute(i32 %s1, i32 %b4)
  %f1r = bitcast i32 %r1 to float
  %mx  = call float @llvm.maxnum.f32(float %mx4, float %f1r)

  %sc_ex  = fdiv float %mx, 127.0
  %pos    = fcmp ogt float %mx, 0.0
  %inv_r  = fdiv float 127.0, %mx
  %inv    = select i1 %pos, float %inv_r, float 0.0

  %dbase  = mul i64 %blk64, 132
  %is_l0  = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_sc, label %pack_q

st_sc:
  %p_sc = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 %dbase
  store float %sc_ex, ptr addrspace(1) %p_sc, align 4
  br label %pack_q

pack_q:
  %q0f = fmul float %f0, %inv
  %q1f = fmul float %f1, %inv
  %q2f = fmul float %f2, %inv
  %q3f = fmul float %f3, %inv
  %r0f = call float @llvm.rint.f32(float %q0f)
  %r1f = call float @llvm.rint.f32(float %q1f)
  %r2f = call float @llvm.rint.f32(float %q2f)
  %r3f = call float @llvm.rint.f32(float %q3f)

  %c0a = call float @llvm.maxnum.f32(float %r0f, float -127.0)
  %c0b = call float @llvm.minnum.f32(float %c0a, float 127.0)
  %c1a = call float @llvm.maxnum.f32(float %r1f, float -127.0)
  %c1b = call float @llvm.minnum.f32(float %c1a, float 127.0)
  %c2a = call float @llvm.maxnum.f32(float %r2f, float -127.0)
  %c2b = call float @llvm.minnum.f32(float %c2a, float 127.0)
  %c3a = call float @llvm.maxnum.f32(float %r3f, float -127.0)
  %c3b = call float @llvm.minnum.f32(float %c3a, float 127.0)

  %i0 = fptosi float %c0b to i32
  %i1 = fptosi float %c1b to i32
  %i2 = fptosi float %c2b to i32
  %i3 = fptosi float %c3b to i32

  %u0  = and i32 %i0, 255
  %u1a = and i32 %i1, 255
  %u1  = shl i32 %u1a, 8
  %u2a = and i32 %i2, 255
  %u2  = shl i32 %u2a, 16
  %u3  = shl i32 %i3, 24
  %p01 = or i32 %u0, %u1
  %p23 = or i32 %u2, %u3
  %pk  = or i32 %p01, %p23

  %qoff0 = add i64 %dbase, 4
  %qoff  = add i64 %qoff0, %off_f
  %p_q   = getelementptr inbounds i8, ptr addrspace(1) %dst, i64 %qoff
  store i32 %pk, ptr addrspace(1) %p_q, align 4
  br label %done

done:
  ret void
}

; ============================================================================
; Wave 12A: ds41_tp_unpack_sum_q8_w32 — Symmetric (tx_q8 + rx_q8) -> FP32
; 1 Wave32 per 128-elem block (4 floats/lane), 0 LDS, 0 spills!
; ============================================================================
define amdgpu_kernel void @ds41_tp_unpack_sum_q8_w32(
    ptr addrspace(1) noalias readonly %tx_q8,
    ptr addrspace(1) noalias readonly %rx_q8,
    ptr addrspace(1) noalias %dst_f32,
    i32 %n_blocks) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %blk0 = shl i32 %gid, 2
  %blk  = add i32 %blk0, %wave
  %oob  = icmp uge i32 %blk, %n_blocks
  br i1 %oob, label %done, label %body

body:
  %blk64  = zext i32 %blk to i64
  %lane64 = zext i32 %lane to i64
  %dbase  = mul i64 %blk64, 132
  %off4   = shl i64 %lane64, 2
  %qoff0  = add i64 %dbase, 4
  %qoff   = add i64 %qoff0, %off4

  %p_sca  = getelementptr inbounds i8, ptr addrspace(1) %tx_q8, i64 %dbase
  %p_scb  = getelementptr inbounds i8, ptr addrspace(1) %rx_q8, i64 %dbase
  %sca    = load float, ptr addrspace(1) %p_sca, align 4
  %scb    = load float, ptr addrspace(1) %p_scb, align 4

  %p_qa   = getelementptr inbounds i8, ptr addrspace(1) %tx_q8, i64 %qoff
  %p_qb   = getelementptr inbounds i8, ptr addrspace(1) %rx_q8, i64 %qoff
  %qa     = load <4 x i8>, ptr addrspace(1) %p_qa, align 4
  %qb     = load <4 x i8>, ptr addrspace(1) %p_qb, align 4

  %fa     = sitofp <4 x i8> %qa to <4 x float>
  %fb     = sitofp <4 x i8> %qb to <4 x float>

  %vsa0   = insertelement <4 x float> poison, float %sca, i32 0
  %vsa    = shufflevector <4 x float> %vsa0, <4 x float> poison, <4 x i32> zeroinitializer
  %vsb0   = insertelement <4 x float> poison, float %scb, i32 0
  %vsb    = shufflevector <4 x float> %vsb0, <4 x float> poison, <4 x i32> zeroinitializer

  %ma     = fmul <4 x float> %fa, %vsa
  %res    = call <4 x float> @llvm.fma.v4f32(<4 x float> %fb, <4 x float> %vsb, <4 x float> %ma)

  %base_f = shl i64 %blk64, 7
  %idx0   = add i64 %base_f, %off4
  %p_dst  = getelementptr inbounds float, ptr addrspace(1) %dst_f32, i64 %idx0
  store <4 x float> %res, ptr addrspace(1) %p_dst, align 16
  br label %done

done:
  ret void
}

declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)

; === WAVE 12C INT8 WMMA PREFILL KERNELS ===
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #1
declare i32 @llvm.amdgcn.mul.i24(i32, i32) #1

@w12_gu_iq2_lds    = internal unnamed_addr addrspace(3) global [384 x <2 x i32>] undef, align 16
@w12_gu_iq2xs_lds  = internal unnamed_addr addrspace(3) global [640 x <2 x i32>] undef, align 16
@w12_gu_iq1m_lds   = internal unnamed_addr addrspace(3) global [128 x float] undef, align 16
@w12_dn_iq2_lds    = internal unnamed_addr addrspace(3) global [384 x <2 x i32>] undef, align 16
@w12_dn_iq2xs_lds  = internal unnamed_addr addrspace(3) global [640 x <2 x i32>] undef, align 16

define internal <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %pqs, ptr addrspace(1) %pqh, i32 %qs_sh, i32 %qh_bit) alwaysinline {
  %qv  = load <4 x i32>, ptr addrspace(1) %pqs, align 4
  %hv  = load <4 x i32>, ptr addrspace(1) %pqh, align 4
  %vs0 = insertelement <4 x i32> poison, i32 %qs_sh, i32 0
  %vqs = shufflevector <4 x i32> %vs0, <4 x i32> poison, <4 x i32> zeroinitializer
  %vb0 = insertelement <4 x i32> poison, i32 %qh_bit, i32 0
  %vqb = shufflevector <4 x i32> %vb0, <4 x i32> poison, <4 x i32> zeroinitializer
  %qs  = lshr <4 x i32> %qv, %vqs
  %ql  = and  <4 x i32> %qs, <i32 252645135, i32 252645135, i32 252645135, i32 252645135>
  %hs  = lshr <4 x i32> %hv, %vqb
  %ha  = and  <4 x i32> %hs, <i32 16843009, i32 16843009, i32 16843009, i32 16843009>
  %hh  = shl  <4 x i32> %ha, <i32 4, i32 4, i32 4, i32 4>
  %wb  = or   <4 x i32> %ql, %hh
  ret <4 x i32> %wb
}

define internal <2 x i32> @w12_sign_i8_8(<2 x i32> %gr, <2 x i32> %sm) alwaysinline {
  %x = xor <2 x i32> %gr, %sm
  %a = and <2 x i32> %sm, <i32 16843009, i32 16843009>
  %w = add <2 x i32> %x, %a
  ret <2 x i32> %w
}

define internal <2 x i32> @w12_iq1m_i8_8(<2 x i32> %gr, i1 %neg) alwaysinline {
  %s3  = shl <2 x i32> %gr, <i32 3, i32 3>
  %y   = and <2 x i32> %s3, <i32 -117901064, i32 -117901064>
  %wp  = or  <2 x i32> %y, <i32 16843009, i32 16843009>
  %yf  = xor <2 x i32> %y, <i32 -2139062144, i32 -2139062144>
  %ym  = sub <2 x i32> %yf, <i32 16843009, i32 16843009>
  %wn  = xor <2 x i32> %ym, <i32 -2139062144, i32 -2139062144>
  %w   = select i1 %neg, <2 x i32> %wn, <2 x i32> %wp
  ret <2 x i32> %w
}

define internal float @w12_iq1m_d(i32 %sc_lo, i32 %sc_hi) alwaysinline {
  %a0 = lshr i32 %sc_lo, 12
  %b0 = and  i32 %a0, 15
  %a1 = lshr i32 %sc_lo, 24
  %b1 = and  i32 %a1, 240
  %a2 = lshr i32 %sc_hi, 4
  %b2 = and  i32 %a2, 3840
  %a3 = lshr i32 %sc_hi, 16
  %b3 = and  i32 %a3, 61440
  %o0 = or i32 %b0, %b1
  %o1 = or i32 %b2, %b3
  %h32 = or i32 %o0, %o1
  %h16 = trunc i32 %h32 to i16
  %hf  = bitcast i16 %h16 to half
  %f   = fpext half %hf to float
  %fe  = fmul float %f, 1.250000e-01
  ret float %fe
}

define internal <4 x i32> @w12_pack2_i8(<2 x i32> %lo, <2 x i32> %hi) alwaysinline {
  %r = shufflevector <2 x i32> %lo, <2 x i32> %hi, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x i32> %r
}

define internal <8 x i32> @w12_mad_v8i32(<8 x i32> %acc, <8 x i32> %x, i32 %s) alwaysinline {
  %a0 = extractelement <8 x i32> %acc, i32 0
  %x0 = extractelement <8 x i32> %x,   i32 0
  %p0 = call i32 @llvm.amdgcn.mul.i24(i32 %x0, i32 %s)
  %r0 = add i32 %a0, %p0
  %v0 = insertelement <8 x i32> poison, i32 %r0, i32 0
  %a1 = extractelement <8 x i32> %acc, i32 1
  %x1 = extractelement <8 x i32> %x,   i32 1
  %p1 = call i32 @llvm.amdgcn.mul.i24(i32 %x1, i32 %s)
  %r1 = add i32 %a1, %p1
  %v1 = insertelement <8 x i32> %v0, i32 %r1, i32 1
  %a2 = extractelement <8 x i32> %acc, i32 2
  %x2 = extractelement <8 x i32> %x,   i32 2
  %p2 = call i32 @llvm.amdgcn.mul.i24(i32 %x2, i32 %s)
  %r2 = add i32 %a2, %p2
  %v2 = insertelement <8 x i32> %v1, i32 %r2, i32 2
  %a3 = extractelement <8 x i32> %acc, i32 3
  %x3 = extractelement <8 x i32> %x,   i32 3
  %p3 = call i32 @llvm.amdgcn.mul.i24(i32 %x3, i32 %s)
  %r3 = add i32 %a3, %p3
  %v3 = insertelement <8 x i32> %v2, i32 %r3, i32 3
  %a4 = extractelement <8 x i32> %acc, i32 4
  %x4 = extractelement <8 x i32> %x,   i32 4
  %p4 = call i32 @llvm.amdgcn.mul.i24(i32 %x4, i32 %s)
  %r4 = add i32 %a4, %p4
  %v4 = insertelement <8 x i32> %v3, i32 %r4, i32 4
  %a5 = extractelement <8 x i32> %acc, i32 5
  %x5 = extractelement <8 x i32> %x,   i32 5
  %p5 = call i32 @llvm.amdgcn.mul.i24(i32 %x5, i32 %s)
  %r5 = add i32 %a5, %p5
  %v5 = insertelement <8 x i32> %v4, i32 %r5, i32 5
  %a6 = extractelement <8 x i32> %acc, i32 6
  %x6 = extractelement <8 x i32> %x,   i32 6
  %p6 = call i32 @llvm.amdgcn.mul.i24(i32 %x6, i32 %s)
  %r6 = add i32 %a6, %p6
  %v6 = insertelement <8 x i32> %v5, i32 %r6, i32 6
  %a7 = extractelement <8 x i32> %acc, i32 7
  %x7 = extractelement <8 x i32> %x,   i32 7
  %p7 = call i32 @llvm.amdgcn.mul.i24(i32 %x7, i32 %s)
  %r7 = add i32 %a7, %p7
  %v7 = insertelement <8 x i32> %v6, i32 %r7, i32 7
  ret <8 x i32> %v7
}

define internal float @w12_swiglu_clamp_f32(float %g, float %u, float %lim) alwaysinline {
  %nlim = fneg float %lim
  %g1   = call float @llvm.maxnum.f32(float %g, float %nlim)
  %gc   = call float @llvm.minnum.f32(float %g1, float %lim)
  %u1   = call float @llvm.maxnum.f32(float %u, float %nlim)
  %uc   = call float @llvm.minnum.f32(float %u1, float %lim)
  %ng   = fneg float %gc
  %ngl2 = fmul float %ng, 0x3FF7154760000000
  %ex   = call float @llvm.exp2.f32(float %ngl2)
  %den  = fadd float %ex, 1.000000e+00
  %sig  = fdiv float 1.000000e+00, %den
  %silu = fmul float %gc, %sig
  %out  = fmul float %silu, %uc
  ret float %out
}

; ============================================================================
; Wave 12C-1: ds41_quant_q8_256_w32
; FP32[B, K] -> x_i8[B, K] + x_sc[K/256, B] + optional x_sum_f16[B, K/32]
; ============================================================================
define amdgpu_kernel void @ds41_quant_q8_256_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst_i8,
    ptr addrspace(1) noalias %dst_sc,
    ptr addrspace(1) noalias %dst_sum_f16,
    i32 %B, i32 %K, i32 %write_sum) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %nb    = lshr i32 %K, 8
  %tot   = mul i32 %B, %nb
  %blk0  = shl i32 %gid, 2
  %blk   = add i32 %blk0, %wave
  %oob   = icmp uge i32 %blk, %tot
  br i1 %oob, label %done, label %body

body:
  %b     = udiv i32 %blk, %nb
  %bi    = urem i32 %blk, %nb
  %blk64 = zext i32 %blk to i64
  %l64   = zext i32 %lane to i64
  %off0  = shl i64 %blk64, 8
  %base  = add i64 %off0, %l64
  %v1 = xor i32 %lane, 16
  %bp16 = shl i32 %v1, 2
  %v2 = xor i32 %lane, 8
  %bp8 = shl i32 %v2, 2
  %v3 = xor i32 %lane, 4
  %bp4 = shl i32 %v3, 2
  %v4 = xor i32 %lane, 2
  %bp2 = shl i32 %v4, 2
  %v5 = xor i32 %lane, 1
  %bp1 = shl i32 %v5, 2
  %v6 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %base
  %v7 = load float, ptr addrspace(1) %v6, align 4
  %v8 = call float @llvm.fabs.f32(float %v7)
  %v9 = add i64 %base, 32
  %v10 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v9
  %v11 = load float, ptr addrspace(1) %v10, align 4
  %v12 = call float @llvm.fabs.f32(float %v11)
  %v13 = call float @llvm.maxnum.f32(float %v8, float %v12)
  %v14 = add i64 %base, 64
  %v15 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v14
  %v16 = load float, ptr addrspace(1) %v15, align 4
  %v17 = call float @llvm.fabs.f32(float %v16)
  %v18 = call float @llvm.maxnum.f32(float %v13, float %v17)
  %v19 = add i64 %base, 96
  %v20 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v19
  %v21 = load float, ptr addrspace(1) %v20, align 4
  %v22 = call float @llvm.fabs.f32(float %v21)
  %v23 = call float @llvm.maxnum.f32(float %v18, float %v22)
  %v24 = add i64 %base, 128
  %v25 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v24
  %v26 = load float, ptr addrspace(1) %v25, align 4
  %v27 = call float @llvm.fabs.f32(float %v26)
  %v28 = call float @llvm.maxnum.f32(float %v23, float %v27)
  %v29 = add i64 %base, 160
  %v30 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v29
  %v31 = load float, ptr addrspace(1) %v30, align 4
  %v32 = call float @llvm.fabs.f32(float %v31)
  %v33 = call float @llvm.maxnum.f32(float %v28, float %v32)
  %v34 = add i64 %base, 192
  %v35 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v34
  %v36 = load float, ptr addrspace(1) %v35, align 4
  %v37 = call float @llvm.fabs.f32(float %v36)
  %v38 = call float @llvm.maxnum.f32(float %v33, float %v37)
  %v39 = add i64 %base, 224
  %v40 = getelementptr inbounds float, ptr addrspace(1) %src, i64 %v39
  %v41 = load float, ptr addrspace(1) %v40, align 4
  %v42 = call float @llvm.fabs.f32(float %v41)
  %v43 = call float @llvm.maxnum.f32(float %v38, float %v42)
  %v44 = bitcast float %v43 to i32
  %v45 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v44)
  %v46 = bitcast i32 %v45 to float
  %v47 = call float @llvm.maxnum.f32(float %v43, float %v46)
  %v48 = bitcast float %v47 to i32
  %v49 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v48)
  %v50 = bitcast i32 %v49 to float
  %v51 = call float @llvm.maxnum.f32(float %v47, float %v50)
  %v52 = bitcast float %v51 to i32
  %v53 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v52)
  %v54 = bitcast i32 %v53 to float
  %v55 = call float @llvm.maxnum.f32(float %v51, float %v54)
  %v56 = bitcast float %v55 to i32
  %v57 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v56)
  %v58 = bitcast i32 %v57 to float
  %v59 = call float @llvm.maxnum.f32(float %v55, float %v58)
  %v60 = bitcast float %v59 to i32
  %v61 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v60)
  %v62 = bitcast i32 %v61 to float
  %v63 = call float @llvm.maxnum.f32(float %v59, float %v62)
  %sc  = fdiv float %v63, 127.0
  %pos = fcmp ogt float %v63, 0.0
  %irv = fdiv float 127.0, %v63
  %inv = select i1 %pos, float %irv, float 0.0
  %v64 = fmul float %v7, %inv
  %v65 = call float @llvm.rint.f32(float %v64)
  %v66 = call float @llvm.maxnum.f32(float %v65, float -127.0)
  %v67 = call float @llvm.minnum.f32(float %v66, float 127.0)
  %v68 = fptosi float %v67 to i8
  %v69 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %base
  store i8 %v68, ptr addrspace(1) %v69, align 1
  %v70 = fmul float %v11, %inv
  %v71 = call float @llvm.rint.f32(float %v70)
  %v72 = call float @llvm.maxnum.f32(float %v71, float -127.0)
  %v73 = call float @llvm.minnum.f32(float %v72, float 127.0)
  %v74 = fptosi float %v73 to i8
  %v75 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v9
  store i8 %v74, ptr addrspace(1) %v75, align 1
  %v76 = fmul float %v16, %inv
  %v77 = call float @llvm.rint.f32(float %v76)
  %v78 = call float @llvm.maxnum.f32(float %v77, float -127.0)
  %v79 = call float @llvm.minnum.f32(float %v78, float 127.0)
  %v80 = fptosi float %v79 to i8
  %v81 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v14
  store i8 %v80, ptr addrspace(1) %v81, align 1
  %v82 = fmul float %v21, %inv
  %v83 = call float @llvm.rint.f32(float %v82)
  %v84 = call float @llvm.maxnum.f32(float %v83, float -127.0)
  %v85 = call float @llvm.minnum.f32(float %v84, float 127.0)
  %v86 = fptosi float %v85 to i8
  %v87 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v19
  store i8 %v86, ptr addrspace(1) %v87, align 1
  %v88 = fmul float %v26, %inv
  %v89 = call float @llvm.rint.f32(float %v88)
  %v90 = call float @llvm.maxnum.f32(float %v89, float -127.0)
  %v91 = call float @llvm.minnum.f32(float %v90, float 127.0)
  %v92 = fptosi float %v91 to i8
  %v93 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v24
  store i8 %v92, ptr addrspace(1) %v93, align 1
  %v94 = fmul float %v31, %inv
  %v95 = call float @llvm.rint.f32(float %v94)
  %v96 = call float @llvm.maxnum.f32(float %v95, float -127.0)
  %v97 = call float @llvm.minnum.f32(float %v96, float 127.0)
  %v98 = fptosi float %v97 to i8
  %v99 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v29
  store i8 %v98, ptr addrspace(1) %v99, align 1
  %v100 = fmul float %v36, %inv
  %v101 = call float @llvm.rint.f32(float %v100)
  %v102 = call float @llvm.maxnum.f32(float %v101, float -127.0)
  %v103 = call float @llvm.minnum.f32(float %v102, float 127.0)
  %v104 = fptosi float %v103 to i8
  %v105 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v34
  store i8 %v104, ptr addrspace(1) %v105, align 1
  %v106 = fmul float %v41, %inv
  %v107 = call float @llvm.rint.f32(float %v106)
  %v108 = call float @llvm.maxnum.f32(float %v107, float -127.0)
  %v109 = call float @llvm.minnum.f32(float %v108, float 127.0)
  %v110 = fptosi float %v109 to i8
  %v111 = getelementptr inbounds i8, ptr addrspace(1) %dst_i8, i64 %v39
  store i8 %v110, ptr addrspace(1) %v111, align 1
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st_sc, label %chk_sum

st_sc:
  %bi64 = zext i32 %bi to i64
  %B64  = zext i32 %B to i64
  %b64  = zext i32 %b to i64
  %biB  = mul i64 %bi64, %B64
  %soff = add i64 %biB, %b64
  %psc  = getelementptr inbounds float, ptr addrspace(1) %dst_sc, i64 %soff
  store float %sc, ptr addrspace(1) %psc, align 4
  br label %chk_sum

chk_sum:
  %ws = icmp ne i32 %write_sum, 0
  br i1 %ws, label %do_sum, label %done

do_sum:
  %v112 = bitcast float %v7 to i32
  %v113 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v112)
  %v114 = bitcast i32 %v113 to float
  %v115 = fadd float %v7, %v114
  %v116 = bitcast float %v115 to i32
  %v117 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v116)
  %v118 = bitcast i32 %v117 to float
  %v119 = fadd float %v115, %v118
  %v120 = bitcast float %v119 to i32
  %v121 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v120)
  %v122 = bitcast i32 %v121 to float
  %v123 = fadd float %v119, %v122
  %v124 = bitcast float %v123 to i32
  %v125 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v124)
  %v126 = bitcast i32 %v125 to float
  %v127 = fadd float %v123, %v126
  %v128 = bitcast float %v127 to i32
  %v129 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v128)
  %v130 = bitcast i32 %v129 to float
  %v131 = fadd float %v127, %v130
  %v132 = fptrunc float %v131 to half
  %v133 = insertelement <8 x half> undef, half %v132, i32 0
  %v134 = bitcast float %v11 to i32
  %v135 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v134)
  %v136 = bitcast i32 %v135 to float
  %v137 = fadd float %v11, %v136
  %v138 = bitcast float %v137 to i32
  %v139 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v138)
  %v140 = bitcast i32 %v139 to float
  %v141 = fadd float %v137, %v140
  %v142 = bitcast float %v141 to i32
  %v143 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v142)
  %v144 = bitcast i32 %v143 to float
  %v145 = fadd float %v141, %v144
  %v146 = bitcast float %v145 to i32
  %v147 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v146)
  %v148 = bitcast i32 %v147 to float
  %v149 = fadd float %v145, %v148
  %v150 = bitcast float %v149 to i32
  %v151 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v150)
  %v152 = bitcast i32 %v151 to float
  %v153 = fadd float %v149, %v152
  %v154 = fptrunc float %v153 to half
  %v155 = insertelement <8 x half> %v133, half %v154, i32 1
  %v156 = bitcast float %v16 to i32
  %v157 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v156)
  %v158 = bitcast i32 %v157 to float
  %v159 = fadd float %v16, %v158
  %v160 = bitcast float %v159 to i32
  %v161 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v160)
  %v162 = bitcast i32 %v161 to float
  %v163 = fadd float %v159, %v162
  %v164 = bitcast float %v163 to i32
  %v165 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v164)
  %v166 = bitcast i32 %v165 to float
  %v167 = fadd float %v163, %v166
  %v168 = bitcast float %v167 to i32
  %v169 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v168)
  %v170 = bitcast i32 %v169 to float
  %v171 = fadd float %v167, %v170
  %v172 = bitcast float %v171 to i32
  %v173 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v172)
  %v174 = bitcast i32 %v173 to float
  %v175 = fadd float %v171, %v174
  %v176 = fptrunc float %v175 to half
  %v177 = insertelement <8 x half> %v155, half %v176, i32 2
  %v178 = bitcast float %v21 to i32
  %v179 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v178)
  %v180 = bitcast i32 %v179 to float
  %v181 = fadd float %v21, %v180
  %v182 = bitcast float %v181 to i32
  %v183 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v182)
  %v184 = bitcast i32 %v183 to float
  %v185 = fadd float %v181, %v184
  %v186 = bitcast float %v185 to i32
  %v187 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v186)
  %v188 = bitcast i32 %v187 to float
  %v189 = fadd float %v185, %v188
  %v190 = bitcast float %v189 to i32
  %v191 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v190)
  %v192 = bitcast i32 %v191 to float
  %v193 = fadd float %v189, %v192
  %v194 = bitcast float %v193 to i32
  %v195 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v194)
  %v196 = bitcast i32 %v195 to float
  %v197 = fadd float %v193, %v196
  %v198 = fptrunc float %v197 to half
  %v199 = insertelement <8 x half> %v177, half %v198, i32 3
  %v200 = bitcast float %v26 to i32
  %v201 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v200)
  %v202 = bitcast i32 %v201 to float
  %v203 = fadd float %v26, %v202
  %v204 = bitcast float %v203 to i32
  %v205 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v204)
  %v206 = bitcast i32 %v205 to float
  %v207 = fadd float %v203, %v206
  %v208 = bitcast float %v207 to i32
  %v209 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v208)
  %v210 = bitcast i32 %v209 to float
  %v211 = fadd float %v207, %v210
  %v212 = bitcast float %v211 to i32
  %v213 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v212)
  %v214 = bitcast i32 %v213 to float
  %v215 = fadd float %v211, %v214
  %v216 = bitcast float %v215 to i32
  %v217 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v216)
  %v218 = bitcast i32 %v217 to float
  %v219 = fadd float %v215, %v218
  %v220 = fptrunc float %v219 to half
  %v221 = insertelement <8 x half> %v199, half %v220, i32 4
  %v222 = bitcast float %v31 to i32
  %v223 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v222)
  %v224 = bitcast i32 %v223 to float
  %v225 = fadd float %v31, %v224
  %v226 = bitcast float %v225 to i32
  %v227 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v226)
  %v228 = bitcast i32 %v227 to float
  %v229 = fadd float %v225, %v228
  %v230 = bitcast float %v229 to i32
  %v231 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v230)
  %v232 = bitcast i32 %v231 to float
  %v233 = fadd float %v229, %v232
  %v234 = bitcast float %v233 to i32
  %v235 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v234)
  %v236 = bitcast i32 %v235 to float
  %v237 = fadd float %v233, %v236
  %v238 = bitcast float %v237 to i32
  %v239 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v238)
  %v240 = bitcast i32 %v239 to float
  %v241 = fadd float %v237, %v240
  %v242 = fptrunc float %v241 to half
  %v243 = insertelement <8 x half> %v221, half %v242, i32 5
  %v244 = bitcast float %v36 to i32
  %v245 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v244)
  %v246 = bitcast i32 %v245 to float
  %v247 = fadd float %v36, %v246
  %v248 = bitcast float %v247 to i32
  %v249 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v248)
  %v250 = bitcast i32 %v249 to float
  %v251 = fadd float %v247, %v250
  %v252 = bitcast float %v251 to i32
  %v253 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v252)
  %v254 = bitcast i32 %v253 to float
  %v255 = fadd float %v251, %v254
  %v256 = bitcast float %v255 to i32
  %v257 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v256)
  %v258 = bitcast i32 %v257 to float
  %v259 = fadd float %v255, %v258
  %v260 = bitcast float %v259 to i32
  %v261 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v260)
  %v262 = bitcast i32 %v261 to float
  %v263 = fadd float %v259, %v262
  %v264 = fptrunc float %v263 to half
  %v265 = insertelement <8 x half> %v243, half %v264, i32 6
  %v266 = bitcast float %v41 to i32
  %v267 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v266)
  %v268 = bitcast i32 %v267 to float
  %v269 = fadd float %v41, %v268
  %v270 = bitcast float %v269 to i32
  %v271 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v270)
  %v272 = bitcast i32 %v271 to float
  %v273 = fadd float %v269, %v272
  %v274 = bitcast float %v273 to i32
  %v275 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v274)
  %v276 = bitcast i32 %v275 to float
  %v277 = fadd float %v273, %v276
  %v278 = bitcast float %v277 to i32
  %v279 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v278)
  %v280 = bitcast i32 %v279 to float
  %v281 = fadd float %v277, %v280
  %v282 = bitcast float %v281 to i32
  %v283 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v282)
  %v284 = bitcast i32 %v283 to float
  %v285 = fadd float %v281, %v284
  %v286 = fptrunc float %v285 to half
  %v287 = insertelement <8 x half> %v265, half %v286, i32 7
  br i1 %is0, label %st_sum, label %done

st_sum:
  %svec_i = bitcast <8 x half> %v287 to <4 x i32>
  %ps_f16 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %dst_sum_f16, i64 %blk64
  store <4 x i32> %svec_i, ptr addrspace(1) %ps_f16, align 16
  br label %done

done:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_gemm_q5k_wmma32_i8_w32 — 64 rows x 32 tokens INT8 WMMA + WMMA-FP16 dmin
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum_f16,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %Mp63  = add i32 %M, 63
  %n_mb  = lshr i32 %Mp63, 6
  %b_wg  = udiv i32 %gid, %n_mb
  %m_wg  = urem i32 %gid, %n_mb
  %b_base = shl i32 %b_wg, 5
  %wgm0  = shl i32 %m_wg, 6
  %wm0   = shl i32 %wave, 4
  %m0    = add i32 %wgm0, %wm0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %B64     = zext i32 %B to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x0_o    = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_o
  %x1_o    = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_o
  %g_nboff = add i64 0, 0
  %s0_o    = mul i64 %b0_64, %nb64
  %s0_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s0_o
  %s1_o    = mul i64 %b1_64, %nb64
  %s1_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s1_o
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br label %blk_loop

blk_loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %blk_done ]
  %f0 = phi <8 x float> [ zeroinitializer, %prep ], [ %f0_n, %blk_done ]
  %f1 = phi <8 x float> [ zeroinitializer, %prep ], [ %f1_n, %blk_done ]
  %cbi = icmp ult i32 %bi, %nb
  br i1 %cbi, label %blk_body, label %store_out

blk_body:
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %df   = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmf  = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %ndmf = fneg float %dmf
  %ps0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %ps1  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %ps2  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %scw0 = load i32, ptr addrspace(1) %ps0, align 4
  %scw1 = load i32, ptr addrspace(1) %ps1, align 4
  %scw2 = load i32, ptr addrspace(1) %ps2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %kb64 = shl i64 %bi64, 8
  %v1 = and i32 %scw0, 63
  %v2 = and i32 %scw1, 63
  %v3 = uitofp i32 %v2 to half
  %v4 = insertelement <16 x half> zeroinitializer, half %v3, i32 0
  %v5 = lshr i32 %scw0, 8
  %v6 = lshr i32 %scw1, 8
  %v7 = and i32 %v5, 63
  %v8 = and i32 %v6, 63
  %v9 = uitofp i32 %v8 to half
  %v10 = insertelement <16 x half> %v4, half %v9, i32 1
  %v11 = lshr i32 %scw0, 16
  %v12 = lshr i32 %scw1, 16
  %v13 = and i32 %v11, 63
  %v14 = and i32 %v12, 63
  %v15 = uitofp i32 %v14 to half
  %v16 = insertelement <16 x half> %v10, half %v15, i32 2
  %v17 = lshr i32 %scw0, 24
  %v18 = lshr i32 %scw1, 24
  %v19 = and i32 %v17, 63
  %v20 = and i32 %v18, 63
  %v21 = uitofp i32 %v20 to half
  %v22 = insertelement <16 x half> %v16, half %v21, i32 3
  %v23 = and i32 %scw2, 15
  %v24 = and i32 %scw0, 192
  %v25 = lshr i32 %v24, 2
  %v26 = or i32 %v23, %v25
  %v27 = lshr i32 %scw2, 4
  %v28 = and i32 %v27, 15
  %v29 = and i32 %scw1, 192
  %v30 = lshr i32 %v29, 2
  %v31 = or i32 %v28, %v30
  %v32 = uitofp i32 %v31 to half
  %v33 = insertelement <16 x half> %v22, half %v32, i32 4
  %v34 = lshr i32 %scw0, 8
  %v35 = lshr i32 %scw1, 8
  %v36 = lshr i32 %scw2, 8
  %v37 = and i32 %v36, 15
  %v38 = and i32 %v34, 192
  %v39 = lshr i32 %v38, 2
  %v40 = or i32 %v37, %v39
  %v41 = lshr i32 %v36, 4
  %v42 = and i32 %v41, 15
  %v43 = and i32 %v35, 192
  %v44 = lshr i32 %v43, 2
  %v45 = or i32 %v42, %v44
  %v46 = uitofp i32 %v45 to half
  %v47 = insertelement <16 x half> %v33, half %v46, i32 5
  %v48 = lshr i32 %scw0, 16
  %v49 = lshr i32 %scw1, 16
  %v50 = lshr i32 %scw2, 16
  %v51 = and i32 %v50, 15
  %v52 = and i32 %v48, 192
  %v53 = lshr i32 %v52, 2
  %v54 = or i32 %v51, %v53
  %v55 = lshr i32 %v50, 4
  %v56 = and i32 %v55, 15
  %v57 = and i32 %v49, 192
  %v58 = lshr i32 %v57, 2
  %v59 = or i32 %v56, %v58
  %v60 = uitofp i32 %v59 to half
  %v61 = insertelement <16 x half> %v47, half %v60, i32 6
  %v62 = lshr i32 %scw0, 24
  %v63 = lshr i32 %scw1, 24
  %v64 = lshr i32 %scw2, 24
  %v65 = and i32 %v64, 15
  %v66 = and i32 %v62, 192
  %v67 = lshr i32 %v66, 2
  %v68 = or i32 %v65, %v67
  %v69 = lshr i32 %v64, 4
  %v70 = and i32 %v69, 15
  %v71 = and i32 %v63, 192
  %v72 = lshr i32 %v71, 2
  %v73 = or i32 %v70, %v72
  %v74 = uitofp i32 %v73 to half
  %v75 = insertelement <16 x half> %v61, half %v74, i32 7
  %mnv = bitcast <16 x half> %v75 to <16 x half>
  %v76 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %v77 = getelementptr inbounds i8, ptr addrspace(1) %v76, i64 16
  %v78 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v76, ptr addrspace(1) %pqh0, i32 0, i32 0)
  %v79 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v77, ptr addrspace(1) %pqh1, i32 0, i32 0)
  %v80 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64
  %v81 = getelementptr inbounds i8, ptr addrspace(1) %v80, i64 16
  %v82 = load <4 x i32>, ptr addrspace(1) %v80, align 16
  %v83 = load <4 x i32>, ptr addrspace(1) %v81, align 16
  %v84 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v82, i1 false, <4 x i32> %v78, <8 x i32> zeroinitializer, i1 false)
  %v85 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v83, i1 false, <4 x i32> %v79, <8 x i32> %v84, i1 false)
  %v86 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v85, i32 %v1)
  %v87 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64
  %v88 = getelementptr inbounds i8, ptr addrspace(1) %v87, i64 16
  %v89 = load <4 x i32>, ptr addrspace(1) %v87, align 16
  %v90 = load <4 x i32>, ptr addrspace(1) %v88, align 16
  %v91 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v89, i1 false, <4 x i32> %v78, <8 x i32> zeroinitializer, i1 false)
  %v92 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v90, i1 false, <4 x i32> %v79, <8 x i32> %v91, i1 false)
  %v93 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v92, i32 %v1)
  %v94 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %v95 = getelementptr inbounds i8, ptr addrspace(1) %v94, i64 16
  %v96 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v94, ptr addrspace(1) %pqh0, i32 4, i32 1)
  %v97 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v95, ptr addrspace(1) %pqh1, i32 4, i32 1)
  %v98 = add i64 %kb64, 32
  %v99 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v98
  %v100 = getelementptr inbounds i8, ptr addrspace(1) %v99, i64 16
  %v101 = load <4 x i32>, ptr addrspace(1) %v99, align 16
  %v102 = load <4 x i32>, ptr addrspace(1) %v100, align 16
  %v103 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v101, i1 false, <4 x i32> %v96, <8 x i32> zeroinitializer, i1 false)
  %v104 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v102, i1 false, <4 x i32> %v97, <8 x i32> %v103, i1 false)
  %v105 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v86, <8 x i32> %v104, i32 %v7)
  %v106 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v98
  %v107 = getelementptr inbounds i8, ptr addrspace(1) %v106, i64 16
  %v108 = load <4 x i32>, ptr addrspace(1) %v106, align 16
  %v109 = load <4 x i32>, ptr addrspace(1) %v107, align 16
  %v110 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v108, i1 false, <4 x i32> %v96, <8 x i32> zeroinitializer, i1 false)
  %v111 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v109, i1 false, <4 x i32> %v97, <8 x i32> %v110, i1 false)
  %v112 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v93, <8 x i32> %v111, i32 %v7)
  %v113 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %v114 = getelementptr inbounds i8, ptr addrspace(1) %v113, i64 16
  %v115 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v113, ptr addrspace(1) %pqh0, i32 0, i32 2)
  %v116 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v114, ptr addrspace(1) %pqh1, i32 0, i32 2)
  %v117 = add i64 %kb64, 64
  %v118 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v117
  %v119 = getelementptr inbounds i8, ptr addrspace(1) %v118, i64 16
  %v120 = load <4 x i32>, ptr addrspace(1) %v118, align 16
  %v121 = load <4 x i32>, ptr addrspace(1) %v119, align 16
  %v122 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v120, i1 false, <4 x i32> %v115, <8 x i32> zeroinitializer, i1 false)
  %v123 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v121, i1 false, <4 x i32> %v116, <8 x i32> %v122, i1 false)
  %v124 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v105, <8 x i32> %v123, i32 %v13)
  %v125 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v117
  %v126 = getelementptr inbounds i8, ptr addrspace(1) %v125, i64 16
  %v127 = load <4 x i32>, ptr addrspace(1) %v125, align 16
  %v128 = load <4 x i32>, ptr addrspace(1) %v126, align 16
  %v129 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v127, i1 false, <4 x i32> %v115, <8 x i32> zeroinitializer, i1 false)
  %v130 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v128, i1 false, <4 x i32> %v116, <8 x i32> %v129, i1 false)
  %v131 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v112, <8 x i32> %v130, i32 %v13)
  %v132 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %v133 = getelementptr inbounds i8, ptr addrspace(1) %v132, i64 16
  %v134 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v132, ptr addrspace(1) %pqh0, i32 4, i32 3)
  %v135 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v133, ptr addrspace(1) %pqh1, i32 4, i32 3)
  %v136 = add i64 %kb64, 96
  %v137 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v136
  %v138 = getelementptr inbounds i8, ptr addrspace(1) %v137, i64 16
  %v139 = load <4 x i32>, ptr addrspace(1) %v137, align 16
  %v140 = load <4 x i32>, ptr addrspace(1) %v138, align 16
  %v141 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v139, i1 false, <4 x i32> %v134, <8 x i32> zeroinitializer, i1 false)
  %v142 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v140, i1 false, <4 x i32> %v135, <8 x i32> %v141, i1 false)
  %v143 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v124, <8 x i32> %v142, i32 %v19)
  %v144 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v136
  %v145 = getelementptr inbounds i8, ptr addrspace(1) %v144, i64 16
  %v146 = load <4 x i32>, ptr addrspace(1) %v144, align 16
  %v147 = load <4 x i32>, ptr addrspace(1) %v145, align 16
  %v148 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v146, i1 false, <4 x i32> %v134, <8 x i32> zeroinitializer, i1 false)
  %v149 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v147, i1 false, <4 x i32> %v135, <8 x i32> %v148, i1 false)
  %v150 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v131, <8 x i32> %v149, i32 %v19)
  %v151 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %v152 = getelementptr inbounds i8, ptr addrspace(1) %v151, i64 16
  %v153 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v151, ptr addrspace(1) %pqh0, i32 0, i32 4)
  %v154 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v152, ptr addrspace(1) %pqh1, i32 0, i32 4)
  %v155 = add i64 %kb64, 128
  %v156 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v155
  %v157 = getelementptr inbounds i8, ptr addrspace(1) %v156, i64 16
  %v158 = load <4 x i32>, ptr addrspace(1) %v156, align 16
  %v159 = load <4 x i32>, ptr addrspace(1) %v157, align 16
  %v160 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v158, i1 false, <4 x i32> %v153, <8 x i32> zeroinitializer, i1 false)
  %v161 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v159, i1 false, <4 x i32> %v154, <8 x i32> %v160, i1 false)
  %v162 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v143, <8 x i32> %v161, i32 %v26)
  %v163 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v155
  %v164 = getelementptr inbounds i8, ptr addrspace(1) %v163, i64 16
  %v165 = load <4 x i32>, ptr addrspace(1) %v163, align 16
  %v166 = load <4 x i32>, ptr addrspace(1) %v164, align 16
  %v167 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v165, i1 false, <4 x i32> %v153, <8 x i32> zeroinitializer, i1 false)
  %v168 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v166, i1 false, <4 x i32> %v154, <8 x i32> %v167, i1 false)
  %v169 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v150, <8 x i32> %v168, i32 %v26)
  %v170 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %v171 = getelementptr inbounds i8, ptr addrspace(1) %v170, i64 16
  %v172 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v170, ptr addrspace(1) %pqh0, i32 4, i32 5)
  %v173 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v171, ptr addrspace(1) %pqh1, i32 4, i32 5)
  %v174 = add i64 %kb64, 160
  %v175 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v174
  %v176 = getelementptr inbounds i8, ptr addrspace(1) %v175, i64 16
  %v177 = load <4 x i32>, ptr addrspace(1) %v175, align 16
  %v178 = load <4 x i32>, ptr addrspace(1) %v176, align 16
  %v179 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v177, i1 false, <4 x i32> %v172, <8 x i32> zeroinitializer, i1 false)
  %v180 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v178, i1 false, <4 x i32> %v173, <8 x i32> %v179, i1 false)
  %v181 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v162, <8 x i32> %v180, i32 %v40)
  %v182 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v174
  %v183 = getelementptr inbounds i8, ptr addrspace(1) %v182, i64 16
  %v184 = load <4 x i32>, ptr addrspace(1) %v182, align 16
  %v185 = load <4 x i32>, ptr addrspace(1) %v183, align 16
  %v186 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v184, i1 false, <4 x i32> %v172, <8 x i32> zeroinitializer, i1 false)
  %v187 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v185, i1 false, <4 x i32> %v173, <8 x i32> %v186, i1 false)
  %v188 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v169, <8 x i32> %v187, i32 %v40)
  %v189 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %v190 = getelementptr inbounds i8, ptr addrspace(1) %v189, i64 16
  %v191 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v189, ptr addrspace(1) %pqh0, i32 0, i32 6)
  %v192 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v190, ptr addrspace(1) %pqh1, i32 0, i32 6)
  %v193 = add i64 %kb64, 192
  %v194 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v193
  %v195 = getelementptr inbounds i8, ptr addrspace(1) %v194, i64 16
  %v196 = load <4 x i32>, ptr addrspace(1) %v194, align 16
  %v197 = load <4 x i32>, ptr addrspace(1) %v195, align 16
  %v198 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v196, i1 false, <4 x i32> %v191, <8 x i32> zeroinitializer, i1 false)
  %v199 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v197, i1 false, <4 x i32> %v192, <8 x i32> %v198, i1 false)
  %v200 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v181, <8 x i32> %v199, i32 %v54)
  %v201 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v193
  %v202 = getelementptr inbounds i8, ptr addrspace(1) %v201, i64 16
  %v203 = load <4 x i32>, ptr addrspace(1) %v201, align 16
  %v204 = load <4 x i32>, ptr addrspace(1) %v202, align 16
  %v205 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v203, i1 false, <4 x i32> %v191, <8 x i32> zeroinitializer, i1 false)
  %v206 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v204, i1 false, <4 x i32> %v192, <8 x i32> %v205, i1 false)
  %v207 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v188, <8 x i32> %v206, i32 %v54)
  %v208 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %v209 = getelementptr inbounds i8, ptr addrspace(1) %v208, i64 16
  %v210 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v208, ptr addrspace(1) %pqh0, i32 4, i32 7)
  %v211 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v209, ptr addrspace(1) %pqh1, i32 4, i32 7)
  %v212 = add i64 %kb64, 224
  %v213 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v212
  %v214 = getelementptr inbounds i8, ptr addrspace(1) %v213, i64 16
  %v215 = load <4 x i32>, ptr addrspace(1) %v213, align 16
  %v216 = load <4 x i32>, ptr addrspace(1) %v214, align 16
  %v217 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v215, i1 false, <4 x i32> %v210, <8 x i32> zeroinitializer, i1 false)
  %v218 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v216, i1 false, <4 x i32> %v211, <8 x i32> %v217, i1 false)
  %v219 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v200, <8 x i32> %v218, i32 %v68)
  %v220 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v212
  %v221 = getelementptr inbounds i8, ptr addrspace(1) %v220, i64 16
  %v222 = load <4 x i32>, ptr addrspace(1) %v220, align 16
  %v223 = load <4 x i32>, ptr addrspace(1) %v221, align 16
  %v224 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v222, i1 false, <4 x i32> %v210, <8 x i32> zeroinitializer, i1 false)
  %v225 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v223, i1 false, <4 x i32> %v211, <8 x i32> %v224, i1 false)
  %v226 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v207, <8 x i32> %v225, i32 %v68)
  %q0 = bitcast <8 x i32> %v219 to <8 x i32>
  %q1 = bitcast <8 x i32> %v226 to <8 x i32>
  br label %blk_done

blk_done:
  %bi_g = add i64 %g_nboff, %bi64
  %bi_r = mul i64 %bi_g, %B64
  %v227 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %s0_base, i64 %bi64
  %v228 = load <4 x i32>, ptr addrspace(1) %v227, align 16
  %v229 = bitcast <4 x i32> %v228 to <8 x half>
  %v230 = shufflevector <8 x half> %v229, <8 x half> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %v231 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v230, <16 x half> %mnv, <8 x float> zeroinitializer)
  %v232 = add i64 %bi_r, %b0_64
  %v233 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v232
  %v234 = load float, ptr addrspace(1) %v233, align 4
  %v235 = bitcast float %v234 to i32
  %v236 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v235)
  %v237 = bitcast i32 %v236 to float
  %v238 = extractelement <8 x i32> %q0, i32 0
  %v239 = sitofp i32 %v238 to float
  %v240 = fmul float %v237, %df
  %v241 = extractelement <8 x float> %f0, i32 0
  %v242 = call float @llvm.fma.f32(float %v240, float %v239, float %v241)
  %v243 = extractelement <8 x float> %v231, i32 0
  %v244 = call float @llvm.fma.f32(float %ndmf, float %v243, float %v242)
  %v245 = insertelement <8 x float> %f0, float %v244, i32 0
  %v246 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v235)
  %v247 = bitcast i32 %v246 to float
  %v248 = extractelement <8 x i32> %q0, i32 1
  %v249 = sitofp i32 %v248 to float
  %v250 = fmul float %v247, %df
  %v251 = extractelement <8 x float> %v245, i32 1
  %v252 = call float @llvm.fma.f32(float %v250, float %v249, float %v251)
  %v253 = extractelement <8 x float> %v231, i32 1
  %v254 = call float @llvm.fma.f32(float %ndmf, float %v253, float %v252)
  %v255 = insertelement <8 x float> %v245, float %v254, i32 1
  %v256 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v235)
  %v257 = bitcast i32 %v256 to float
  %v258 = extractelement <8 x i32> %q0, i32 2
  %v259 = sitofp i32 %v258 to float
  %v260 = fmul float %v257, %df
  %v261 = extractelement <8 x float> %v255, i32 2
  %v262 = call float @llvm.fma.f32(float %v260, float %v259, float %v261)
  %v263 = extractelement <8 x float> %v231, i32 2
  %v264 = call float @llvm.fma.f32(float %ndmf, float %v263, float %v262)
  %v265 = insertelement <8 x float> %v255, float %v264, i32 2
  %v266 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v235)
  %v267 = bitcast i32 %v266 to float
  %v268 = extractelement <8 x i32> %q0, i32 3
  %v269 = sitofp i32 %v268 to float
  %v270 = fmul float %v267, %df
  %v271 = extractelement <8 x float> %v265, i32 3
  %v272 = call float @llvm.fma.f32(float %v270, float %v269, float %v271)
  %v273 = extractelement <8 x float> %v231, i32 3
  %v274 = call float @llvm.fma.f32(float %ndmf, float %v273, float %v272)
  %v275 = insertelement <8 x float> %v265, float %v274, i32 3
  %v276 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v235)
  %v277 = bitcast i32 %v276 to float
  %v278 = extractelement <8 x i32> %q0, i32 4
  %v279 = sitofp i32 %v278 to float
  %v280 = fmul float %v277, %df
  %v281 = extractelement <8 x float> %v275, i32 4
  %v282 = call float @llvm.fma.f32(float %v280, float %v279, float %v281)
  %v283 = extractelement <8 x float> %v231, i32 4
  %v284 = call float @llvm.fma.f32(float %ndmf, float %v283, float %v282)
  %v285 = insertelement <8 x float> %v275, float %v284, i32 4
  %v286 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v235)
  %v287 = bitcast i32 %v286 to float
  %v288 = extractelement <8 x i32> %q0, i32 5
  %v289 = sitofp i32 %v288 to float
  %v290 = fmul float %v287, %df
  %v291 = extractelement <8 x float> %v285, i32 5
  %v292 = call float @llvm.fma.f32(float %v290, float %v289, float %v291)
  %v293 = extractelement <8 x float> %v231, i32 5
  %v294 = call float @llvm.fma.f32(float %ndmf, float %v293, float %v292)
  %v295 = insertelement <8 x float> %v285, float %v294, i32 5
  %v296 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v235)
  %v297 = bitcast i32 %v296 to float
  %v298 = extractelement <8 x i32> %q0, i32 6
  %v299 = sitofp i32 %v298 to float
  %v300 = fmul float %v297, %df
  %v301 = extractelement <8 x float> %v295, i32 6
  %v302 = call float @llvm.fma.f32(float %v300, float %v299, float %v301)
  %v303 = extractelement <8 x float> %v231, i32 6
  %v304 = call float @llvm.fma.f32(float %ndmf, float %v303, float %v302)
  %v305 = insertelement <8 x float> %v295, float %v304, i32 6
  %v306 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v235)
  %v307 = bitcast i32 %v306 to float
  %v308 = extractelement <8 x i32> %q0, i32 7
  %v309 = sitofp i32 %v308 to float
  %v310 = fmul float %v307, %df
  %v311 = extractelement <8 x float> %v305, i32 7
  %v312 = call float @llvm.fma.f32(float %v310, float %v309, float %v311)
  %v313 = extractelement <8 x float> %v231, i32 7
  %v314 = call float @llvm.fma.f32(float %ndmf, float %v313, float %v312)
  %v315 = insertelement <8 x float> %v305, float %v314, i32 7
  %f0_n = bitcast <8 x float> %v315 to <8 x float>
  %v316 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %s1_base, i64 %bi64
  %v317 = load <4 x i32>, ptr addrspace(1) %v316, align 16
  %v318 = bitcast <4 x i32> %v317 to <8 x half>
  %v319 = shufflevector <8 x half> %v318, <8 x half> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %v320 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v319, <16 x half> %mnv, <8 x float> zeroinitializer)
  %v321 = add i64 %bi_r, %b1_64
  %v322 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v321
  %v323 = load float, ptr addrspace(1) %v322, align 4
  %v324 = bitcast float %v323 to i32
  %v325 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v324)
  %v326 = bitcast i32 %v325 to float
  %v327 = extractelement <8 x i32> %q1, i32 0
  %v328 = sitofp i32 %v327 to float
  %v329 = fmul float %v326, %df
  %v330 = extractelement <8 x float> %f1, i32 0
  %v331 = call float @llvm.fma.f32(float %v329, float %v328, float %v330)
  %v332 = extractelement <8 x float> %v320, i32 0
  %v333 = call float @llvm.fma.f32(float %ndmf, float %v332, float %v331)
  %v334 = insertelement <8 x float> %f1, float %v333, i32 0
  %v335 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v324)
  %v336 = bitcast i32 %v335 to float
  %v337 = extractelement <8 x i32> %q1, i32 1
  %v338 = sitofp i32 %v337 to float
  %v339 = fmul float %v336, %df
  %v340 = extractelement <8 x float> %v334, i32 1
  %v341 = call float @llvm.fma.f32(float %v339, float %v338, float %v340)
  %v342 = extractelement <8 x float> %v320, i32 1
  %v343 = call float @llvm.fma.f32(float %ndmf, float %v342, float %v341)
  %v344 = insertelement <8 x float> %v334, float %v343, i32 1
  %v345 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v324)
  %v346 = bitcast i32 %v345 to float
  %v347 = extractelement <8 x i32> %q1, i32 2
  %v348 = sitofp i32 %v347 to float
  %v349 = fmul float %v346, %df
  %v350 = extractelement <8 x float> %v344, i32 2
  %v351 = call float @llvm.fma.f32(float %v349, float %v348, float %v350)
  %v352 = extractelement <8 x float> %v320, i32 2
  %v353 = call float @llvm.fma.f32(float %ndmf, float %v352, float %v351)
  %v354 = insertelement <8 x float> %v344, float %v353, i32 2
  %v355 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v324)
  %v356 = bitcast i32 %v355 to float
  %v357 = extractelement <8 x i32> %q1, i32 3
  %v358 = sitofp i32 %v357 to float
  %v359 = fmul float %v356, %df
  %v360 = extractelement <8 x float> %v354, i32 3
  %v361 = call float @llvm.fma.f32(float %v359, float %v358, float %v360)
  %v362 = extractelement <8 x float> %v320, i32 3
  %v363 = call float @llvm.fma.f32(float %ndmf, float %v362, float %v361)
  %v364 = insertelement <8 x float> %v354, float %v363, i32 3
  %v365 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v324)
  %v366 = bitcast i32 %v365 to float
  %v367 = extractelement <8 x i32> %q1, i32 4
  %v368 = sitofp i32 %v367 to float
  %v369 = fmul float %v366, %df
  %v370 = extractelement <8 x float> %v364, i32 4
  %v371 = call float @llvm.fma.f32(float %v369, float %v368, float %v370)
  %v372 = extractelement <8 x float> %v320, i32 4
  %v373 = call float @llvm.fma.f32(float %ndmf, float %v372, float %v371)
  %v374 = insertelement <8 x float> %v364, float %v373, i32 4
  %v375 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v324)
  %v376 = bitcast i32 %v375 to float
  %v377 = extractelement <8 x i32> %q1, i32 5
  %v378 = sitofp i32 %v377 to float
  %v379 = fmul float %v376, %df
  %v380 = extractelement <8 x float> %v374, i32 5
  %v381 = call float @llvm.fma.f32(float %v379, float %v378, float %v380)
  %v382 = extractelement <8 x float> %v320, i32 5
  %v383 = call float @llvm.fma.f32(float %ndmf, float %v382, float %v381)
  %v384 = insertelement <8 x float> %v374, float %v383, i32 5
  %v385 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v324)
  %v386 = bitcast i32 %v385 to float
  %v387 = extractelement <8 x i32> %q1, i32 6
  %v388 = sitofp i32 %v387 to float
  %v389 = fmul float %v386, %df
  %v390 = extractelement <8 x float> %v384, i32 6
  %v391 = call float @llvm.fma.f32(float %v389, float %v388, float %v390)
  %v392 = extractelement <8 x float> %v320, i32 6
  %v393 = call float @llvm.fma.f32(float %ndmf, float %v392, float %v391)
  %v394 = insertelement <8 x float> %v384, float %v393, i32 6
  %v395 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v324)
  %v396 = bitcast i32 %v395 to float
  %v397 = extractelement <8 x i32> %q1, i32 7
  %v398 = sitofp i32 %v397 to float
  %v399 = fmul float %v396, %df
  %v400 = extractelement <8 x float> %v394, i32 7
  %v401 = call float @llvm.fma.f32(float %v399, float %v398, float %v400)
  %v402 = extractelement <8 x float> %v320, i32 7
  %v403 = call float @llvm.fma.f32(float %ndmf, float %v402, float %v401)
  %v404 = insertelement <8 x float> %v394, float %v403, i32 7
  %f1_n = bitcast <8 x float> %v404 to <8 x float>
  %bi_n = add i32 %bi, 1
  br label %blk_loop

store_out:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %do_add = icmp ne i32 %add_flag, 0
  %b_h0 = add i32 %b_base, %half
  %b_h1 = add i32 %b_h0, 16
  %yb0 = add i32 %b_h0, 0
  %ok0 = icmp ult i32 %yb0, %B
  br i1 %ok0, label %st0, label %nx0
st0:
  %fe0 = extractelement <8 x float> %f0, i32 0
  %yv0 = fmul float %fe0, %scale
  %yb64_0 = zext i32 %yb0 to i64
  %ym_0 = mul i64 %yb64_0, %M64
  %yi_0 = add i64 %ym_0, %row64
  %yp0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %do_add, label %st0_a, label %st0_w
st0_a:
  %yo0 = load float, ptr addrspace(1) %yp0, align 4
  %ys0 = fadd float %yo0, %yv0
  store float %ys0, ptr addrspace(1) %yp0, align 4
  br label %nx0
st0_w:
  store float %yv0, ptr addrspace(1) %yp0, align 4
  br label %nx0
nx0:
  %yb1 = add i32 %b_h0, 2
  %ok1 = icmp ult i32 %yb1, %B
  br i1 %ok1, label %st1, label %nx1
st1:
  %fe1 = extractelement <8 x float> %f0, i32 1
  %yv1 = fmul float %fe1, %scale
  %yb64_1 = zext i32 %yb1 to i64
  %ym_1 = mul i64 %yb64_1, %M64
  %yi_1 = add i64 %ym_1, %row64
  %yp1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %do_add, label %st1_a, label %st1_w
st1_a:
  %yo1 = load float, ptr addrspace(1) %yp1, align 4
  %ys1 = fadd float %yo1, %yv1
  store float %ys1, ptr addrspace(1) %yp1, align 4
  br label %nx1
st1_w:
  store float %yv1, ptr addrspace(1) %yp1, align 4
  br label %nx1
nx1:
  %yb2 = add i32 %b_h0, 4
  %ok2 = icmp ult i32 %yb2, %B
  br i1 %ok2, label %st2, label %nx2
st2:
  %fe2 = extractelement <8 x float> %f0, i32 2
  %yv2 = fmul float %fe2, %scale
  %yb64_2 = zext i32 %yb2 to i64
  %ym_2 = mul i64 %yb64_2, %M64
  %yi_2 = add i64 %ym_2, %row64
  %yp2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %do_add, label %st2_a, label %st2_w
st2_a:
  %yo2 = load float, ptr addrspace(1) %yp2, align 4
  %ys2 = fadd float %yo2, %yv2
  store float %ys2, ptr addrspace(1) %yp2, align 4
  br label %nx2
st2_w:
  store float %yv2, ptr addrspace(1) %yp2, align 4
  br label %nx2
nx2:
  %yb3 = add i32 %b_h0, 6
  %ok3 = icmp ult i32 %yb3, %B
  br i1 %ok3, label %st3, label %nx3
st3:
  %fe3 = extractelement <8 x float> %f0, i32 3
  %yv3 = fmul float %fe3, %scale
  %yb64_3 = zext i32 %yb3 to i64
  %ym_3 = mul i64 %yb64_3, %M64
  %yi_3 = add i64 %ym_3, %row64
  %yp3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %do_add, label %st3_a, label %st3_w
st3_a:
  %yo3 = load float, ptr addrspace(1) %yp3, align 4
  %ys3 = fadd float %yo3, %yv3
  store float %ys3, ptr addrspace(1) %yp3, align 4
  br label %nx3
st3_w:
  store float %yv3, ptr addrspace(1) %yp3, align 4
  br label %nx3
nx3:
  %yb4 = add i32 %b_h0, 8
  %ok4 = icmp ult i32 %yb4, %B
  br i1 %ok4, label %st4, label %nx4
st4:
  %fe4 = extractelement <8 x float> %f0, i32 4
  %yv4 = fmul float %fe4, %scale
  %yb64_4 = zext i32 %yb4 to i64
  %ym_4 = mul i64 %yb64_4, %M64
  %yi_4 = add i64 %ym_4, %row64
  %yp4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %do_add, label %st4_a, label %st4_w
st4_a:
  %yo4 = load float, ptr addrspace(1) %yp4, align 4
  %ys4 = fadd float %yo4, %yv4
  store float %ys4, ptr addrspace(1) %yp4, align 4
  br label %nx4
st4_w:
  store float %yv4, ptr addrspace(1) %yp4, align 4
  br label %nx4
nx4:
  %yb5 = add i32 %b_h0, 10
  %ok5 = icmp ult i32 %yb5, %B
  br i1 %ok5, label %st5, label %nx5
st5:
  %fe5 = extractelement <8 x float> %f0, i32 5
  %yv5 = fmul float %fe5, %scale
  %yb64_5 = zext i32 %yb5 to i64
  %ym_5 = mul i64 %yb64_5, %M64
  %yi_5 = add i64 %ym_5, %row64
  %yp5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %do_add, label %st5_a, label %st5_w
st5_a:
  %yo5 = load float, ptr addrspace(1) %yp5, align 4
  %ys5 = fadd float %yo5, %yv5
  store float %ys5, ptr addrspace(1) %yp5, align 4
  br label %nx5
st5_w:
  store float %yv5, ptr addrspace(1) %yp5, align 4
  br label %nx5
nx5:
  %yb6 = add i32 %b_h0, 12
  %ok6 = icmp ult i32 %yb6, %B
  br i1 %ok6, label %st6, label %nx6
st6:
  %fe6 = extractelement <8 x float> %f0, i32 6
  %yv6 = fmul float %fe6, %scale
  %yb64_6 = zext i32 %yb6 to i64
  %ym_6 = mul i64 %yb64_6, %M64
  %yi_6 = add i64 %ym_6, %row64
  %yp6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %do_add, label %st6_a, label %st6_w
st6_a:
  %yo6 = load float, ptr addrspace(1) %yp6, align 4
  %ys6 = fadd float %yo6, %yv6
  store float %ys6, ptr addrspace(1) %yp6, align 4
  br label %nx6
st6_w:
  store float %yv6, ptr addrspace(1) %yp6, align 4
  br label %nx6
nx6:
  %yb7 = add i32 %b_h0, 14
  %ok7 = icmp ult i32 %yb7, %B
  br i1 %ok7, label %st7, label %nx7
st7:
  %fe7 = extractelement <8 x float> %f0, i32 7
  %yv7 = fmul float %fe7, %scale
  %yb64_7 = zext i32 %yb7 to i64
  %ym_7 = mul i64 %yb64_7, %M64
  %yi_7 = add i64 %ym_7, %row64
  %yp7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %do_add, label %st7_a, label %st7_w
st7_a:
  %yo7 = load float, ptr addrspace(1) %yp7, align 4
  %ys7 = fadd float %yo7, %yv7
  store float %ys7, ptr addrspace(1) %yp7, align 4
  br label %nx7
st7_w:
  store float %yv7, ptr addrspace(1) %yp7, align 4
  br label %nx7
nx7:
  %yb8 = add i32 %b_h1, 0
  %ok8 = icmp ult i32 %yb8, %B
  br i1 %ok8, label %st8, label %nx8
st8:
  %fe8 = extractelement <8 x float> %f1, i32 0
  %yv8 = fmul float %fe8, %scale
  %yb64_8 = zext i32 %yb8 to i64
  %ym_8 = mul i64 %yb64_8, %M64
  %yi_8 = add i64 %ym_8, %row64
  %yp8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  br i1 %do_add, label %st8_a, label %st8_w
st8_a:
  %yo8 = load float, ptr addrspace(1) %yp8, align 4
  %ys8 = fadd float %yo8, %yv8
  store float %ys8, ptr addrspace(1) %yp8, align 4
  br label %nx8
st8_w:
  store float %yv8, ptr addrspace(1) %yp8, align 4
  br label %nx8
nx8:
  %yb9 = add i32 %b_h1, 2
  %ok9 = icmp ult i32 %yb9, %B
  br i1 %ok9, label %st9, label %nx9
st9:
  %fe9 = extractelement <8 x float> %f1, i32 1
  %yv9 = fmul float %fe9, %scale
  %yb64_9 = zext i32 %yb9 to i64
  %ym_9 = mul i64 %yb64_9, %M64
  %yi_9 = add i64 %ym_9, %row64
  %yp9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  br i1 %do_add, label %st9_a, label %st9_w
st9_a:
  %yo9 = load float, ptr addrspace(1) %yp9, align 4
  %ys9 = fadd float %yo9, %yv9
  store float %ys9, ptr addrspace(1) %yp9, align 4
  br label %nx9
st9_w:
  store float %yv9, ptr addrspace(1) %yp9, align 4
  br label %nx9
nx9:
  %yb10 = add i32 %b_h1, 4
  %ok10 = icmp ult i32 %yb10, %B
  br i1 %ok10, label %st10, label %nx10
st10:
  %fe10 = extractelement <8 x float> %f1, i32 2
  %yv10 = fmul float %fe10, %scale
  %yb64_10 = zext i32 %yb10 to i64
  %ym_10 = mul i64 %yb64_10, %M64
  %yi_10 = add i64 %ym_10, %row64
  %yp10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  br i1 %do_add, label %st10_a, label %st10_w
st10_a:
  %yo10 = load float, ptr addrspace(1) %yp10, align 4
  %ys10 = fadd float %yo10, %yv10
  store float %ys10, ptr addrspace(1) %yp10, align 4
  br label %nx10
st10_w:
  store float %yv10, ptr addrspace(1) %yp10, align 4
  br label %nx10
nx10:
  %yb11 = add i32 %b_h1, 6
  %ok11 = icmp ult i32 %yb11, %B
  br i1 %ok11, label %st11, label %nx11
st11:
  %fe11 = extractelement <8 x float> %f1, i32 3
  %yv11 = fmul float %fe11, %scale
  %yb64_11 = zext i32 %yb11 to i64
  %ym_11 = mul i64 %yb64_11, %M64
  %yi_11 = add i64 %ym_11, %row64
  %yp11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  br i1 %do_add, label %st11_a, label %st11_w
st11_a:
  %yo11 = load float, ptr addrspace(1) %yp11, align 4
  %ys11 = fadd float %yo11, %yv11
  store float %ys11, ptr addrspace(1) %yp11, align 4
  br label %nx11
st11_w:
  store float %yv11, ptr addrspace(1) %yp11, align 4
  br label %nx11
nx11:
  %yb12 = add i32 %b_h1, 8
  %ok12 = icmp ult i32 %yb12, %B
  br i1 %ok12, label %st12, label %nx12
st12:
  %fe12 = extractelement <8 x float> %f1, i32 4
  %yv12 = fmul float %fe12, %scale
  %yb64_12 = zext i32 %yb12 to i64
  %ym_12 = mul i64 %yb64_12, %M64
  %yi_12 = add i64 %ym_12, %row64
  %yp12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  br i1 %do_add, label %st12_a, label %st12_w
st12_a:
  %yo12 = load float, ptr addrspace(1) %yp12, align 4
  %ys12 = fadd float %yo12, %yv12
  store float %ys12, ptr addrspace(1) %yp12, align 4
  br label %nx12
st12_w:
  store float %yv12, ptr addrspace(1) %yp12, align 4
  br label %nx12
nx12:
  %yb13 = add i32 %b_h1, 10
  %ok13 = icmp ult i32 %yb13, %B
  br i1 %ok13, label %st13, label %nx13
st13:
  %fe13 = extractelement <8 x float> %f1, i32 5
  %yv13 = fmul float %fe13, %scale
  %yb64_13 = zext i32 %yb13 to i64
  %ym_13 = mul i64 %yb64_13, %M64
  %yi_13 = add i64 %ym_13, %row64
  %yp13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  br i1 %do_add, label %st13_a, label %st13_w
st13_a:
  %yo13 = load float, ptr addrspace(1) %yp13, align 4
  %ys13 = fadd float %yo13, %yv13
  store float %ys13, ptr addrspace(1) %yp13, align 4
  br label %nx13
st13_w:
  store float %yv13, ptr addrspace(1) %yp13, align 4
  br label %nx13
nx13:
  %yb14 = add i32 %b_h1, 12
  %ok14 = icmp ult i32 %yb14, %B
  br i1 %ok14, label %st14, label %nx14
st14:
  %fe14 = extractelement <8 x float> %f1, i32 6
  %yv14 = fmul float %fe14, %scale
  %yb64_14 = zext i32 %yb14 to i64
  %ym_14 = mul i64 %yb64_14, %M64
  %yi_14 = add i64 %ym_14, %row64
  %yp14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  br i1 %do_add, label %st14_a, label %st14_w
st14_a:
  %yo14 = load float, ptr addrspace(1) %yp14, align 4
  %ys14 = fadd float %yo14, %yv14
  store float %ys14, ptr addrspace(1) %yp14, align 4
  br label %nx14
st14_w:
  store float %yv14, ptr addrspace(1) %yp14, align 4
  br label %nx14
nx14:
  %yb15 = add i32 %b_h1, 14
  %ok15 = icmp ult i32 %yb15, %B
  br i1 %ok15, label %st15, label %nx15
st15:
  %fe15 = extractelement <8 x float> %f1, i32 7
  %yv15 = fmul float %fe15, %scale
  %yb64_15 = zext i32 %yb15 to i64
  %ym_15 = mul i64 %yb64_15, %M64
  %yi_15 = add i64 %ym_15, %row64
  %yp15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  br i1 %do_add, label %st15_a, label %st15_w
st15_a:
  %yo15 = load float, ptr addrspace(1) %yp15, align 4
  %ys15 = fadd float %yo15, %yv15
  store float %ys15, ptr addrspace(1) %yp15, align 4
  br label %nx15
st15_w:
  store float %yv15, ptr addrspace(1) %yp15, align 4
  br label %nx15
nx15:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_gemm_q5k_grp_wmma32_i8_w32 — 64 rows x 32 tokens INT8 WMMA + WMMA-FP16 dmin
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum_f16,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %M     = mul i32 %G, %M_grp
  %K     = add i32 %K_grp, 0
  %Mp63  = add i32 %M, 63
  %n_mb  = lshr i32 %Mp63, 6
  %b_wg  = udiv i32 %gid, %n_mb
  %m_wg  = urem i32 %gid, %n_mb
  %b_base = shl i32 %b_wg, 5
  %wgm0  = shl i32 %m_wg, 6
  %wm0   = shl i32 %wave, 4
  %m0    = add i32 %wgm0, %wm0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %B64     = zext i32 %B to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id    = udiv i32 %row, %M_grp
  %g64     = zext i32 %g_id to i64
  %G64     = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %x0_m    = mul i64 %b0_64, %x_row_s
  %x0_o    = add i64 %x0_m, %g_xoff
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_o
  %x1_m    = mul i64 %b1_64, %x_row_s
  %x1_o    = add i64 %x1_m, %g_xoff
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_o
  %nb_tot  = mul i64 %G64, %nb64
  %g_nboff = mul i64 %g64, %nb64
  %s0_m    = mul i64 %b0_64, %nb_tot
  %s0_o    = add i64 %s0_m, %g_nboff
  %s0_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s0_o
  %s1_m    = mul i64 %b1_64, %nb_tot
  %s1_o    = add i64 %s1_m, %g_nboff
  %s1_base = getelementptr inbounds <4 x i32>, ptr addrspace(1) %x_sum_f16, i64 %s1_o
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br label %blk_loop

blk_loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %blk_done ]
  %f0 = phi <8 x float> [ zeroinitializer, %prep ], [ %f0_n, %blk_done ]
  %f1 = phi <8 x float> [ zeroinitializer, %prep ], [ %f1_n, %blk_done ]
  %cbi = icmp ult i32 %bi, %nb
  br i1 %cbi, label %blk_body, label %store_out

blk_body:
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %df   = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmf  = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %ndmf = fneg float %dmf
  %ps0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %ps1  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %ps2  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %scw0 = load i32, ptr addrspace(1) %ps0, align 4
  %scw1 = load i32, ptr addrspace(1) %ps1, align 4
  %scw2 = load i32, ptr addrspace(1) %ps2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %kb64 = shl i64 %bi64, 8
  %v1 = and i32 %scw0, 63
  %v2 = and i32 %scw1, 63
  %v3 = uitofp i32 %v2 to half
  %v4 = insertelement <16 x half> zeroinitializer, half %v3, i32 0
  %v5 = lshr i32 %scw0, 8
  %v6 = lshr i32 %scw1, 8
  %v7 = and i32 %v5, 63
  %v8 = and i32 %v6, 63
  %v9 = uitofp i32 %v8 to half
  %v10 = insertelement <16 x half> %v4, half %v9, i32 1
  %v11 = lshr i32 %scw0, 16
  %v12 = lshr i32 %scw1, 16
  %v13 = and i32 %v11, 63
  %v14 = and i32 %v12, 63
  %v15 = uitofp i32 %v14 to half
  %v16 = insertelement <16 x half> %v10, half %v15, i32 2
  %v17 = lshr i32 %scw0, 24
  %v18 = lshr i32 %scw1, 24
  %v19 = and i32 %v17, 63
  %v20 = and i32 %v18, 63
  %v21 = uitofp i32 %v20 to half
  %v22 = insertelement <16 x half> %v16, half %v21, i32 3
  %v23 = and i32 %scw2, 15
  %v24 = and i32 %scw0, 192
  %v25 = lshr i32 %v24, 2
  %v26 = or i32 %v23, %v25
  %v27 = lshr i32 %scw2, 4
  %v28 = and i32 %v27, 15
  %v29 = and i32 %scw1, 192
  %v30 = lshr i32 %v29, 2
  %v31 = or i32 %v28, %v30
  %v32 = uitofp i32 %v31 to half
  %v33 = insertelement <16 x half> %v22, half %v32, i32 4
  %v34 = lshr i32 %scw0, 8
  %v35 = lshr i32 %scw1, 8
  %v36 = lshr i32 %scw2, 8
  %v37 = and i32 %v36, 15
  %v38 = and i32 %v34, 192
  %v39 = lshr i32 %v38, 2
  %v40 = or i32 %v37, %v39
  %v41 = lshr i32 %v36, 4
  %v42 = and i32 %v41, 15
  %v43 = and i32 %v35, 192
  %v44 = lshr i32 %v43, 2
  %v45 = or i32 %v42, %v44
  %v46 = uitofp i32 %v45 to half
  %v47 = insertelement <16 x half> %v33, half %v46, i32 5
  %v48 = lshr i32 %scw0, 16
  %v49 = lshr i32 %scw1, 16
  %v50 = lshr i32 %scw2, 16
  %v51 = and i32 %v50, 15
  %v52 = and i32 %v48, 192
  %v53 = lshr i32 %v52, 2
  %v54 = or i32 %v51, %v53
  %v55 = lshr i32 %v50, 4
  %v56 = and i32 %v55, 15
  %v57 = and i32 %v49, 192
  %v58 = lshr i32 %v57, 2
  %v59 = or i32 %v56, %v58
  %v60 = uitofp i32 %v59 to half
  %v61 = insertelement <16 x half> %v47, half %v60, i32 6
  %v62 = lshr i32 %scw0, 24
  %v63 = lshr i32 %scw1, 24
  %v64 = lshr i32 %scw2, 24
  %v65 = and i32 %v64, 15
  %v66 = and i32 %v62, 192
  %v67 = lshr i32 %v66, 2
  %v68 = or i32 %v65, %v67
  %v69 = lshr i32 %v64, 4
  %v70 = and i32 %v69, 15
  %v71 = and i32 %v63, 192
  %v72 = lshr i32 %v71, 2
  %v73 = or i32 %v70, %v72
  %v74 = uitofp i32 %v73 to half
  %v75 = insertelement <16 x half> %v61, half %v74, i32 7
  %mnv = bitcast <16 x half> %v75 to <16 x half>
  %v76 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %v77 = getelementptr inbounds i8, ptr addrspace(1) %v76, i64 16
  %v78 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v76, ptr addrspace(1) %pqh0, i32 0, i32 0)
  %v79 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v77, ptr addrspace(1) %pqh1, i32 0, i32 0)
  %v80 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64
  %v81 = getelementptr inbounds i8, ptr addrspace(1) %v80, i64 16
  %v82 = load <4 x i32>, ptr addrspace(1) %v80, align 16
  %v83 = load <4 x i32>, ptr addrspace(1) %v81, align 16
  %v84 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v82, i1 false, <4 x i32> %v78, <8 x i32> zeroinitializer, i1 false)
  %v85 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v83, i1 false, <4 x i32> %v79, <8 x i32> %v84, i1 false)
  %v86 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v85, i32 %v1)
  %v87 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64
  %v88 = getelementptr inbounds i8, ptr addrspace(1) %v87, i64 16
  %v89 = load <4 x i32>, ptr addrspace(1) %v87, align 16
  %v90 = load <4 x i32>, ptr addrspace(1) %v88, align 16
  %v91 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v89, i1 false, <4 x i32> %v78, <8 x i32> zeroinitializer, i1 false)
  %v92 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v90, i1 false, <4 x i32> %v79, <8 x i32> %v91, i1 false)
  %v93 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v92, i32 %v1)
  %v94 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %v95 = getelementptr inbounds i8, ptr addrspace(1) %v94, i64 16
  %v96 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v94, ptr addrspace(1) %pqh0, i32 4, i32 1)
  %v97 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v95, ptr addrspace(1) %pqh1, i32 4, i32 1)
  %v98 = add i64 %kb64, 32
  %v99 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v98
  %v100 = getelementptr inbounds i8, ptr addrspace(1) %v99, i64 16
  %v101 = load <4 x i32>, ptr addrspace(1) %v99, align 16
  %v102 = load <4 x i32>, ptr addrspace(1) %v100, align 16
  %v103 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v101, i1 false, <4 x i32> %v96, <8 x i32> zeroinitializer, i1 false)
  %v104 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v102, i1 false, <4 x i32> %v97, <8 x i32> %v103, i1 false)
  %v105 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v86, <8 x i32> %v104, i32 %v7)
  %v106 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v98
  %v107 = getelementptr inbounds i8, ptr addrspace(1) %v106, i64 16
  %v108 = load <4 x i32>, ptr addrspace(1) %v106, align 16
  %v109 = load <4 x i32>, ptr addrspace(1) %v107, align 16
  %v110 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v108, i1 false, <4 x i32> %v96, <8 x i32> zeroinitializer, i1 false)
  %v111 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v109, i1 false, <4 x i32> %v97, <8 x i32> %v110, i1 false)
  %v112 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v93, <8 x i32> %v111, i32 %v7)
  %v113 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %v114 = getelementptr inbounds i8, ptr addrspace(1) %v113, i64 16
  %v115 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v113, ptr addrspace(1) %pqh0, i32 0, i32 2)
  %v116 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v114, ptr addrspace(1) %pqh1, i32 0, i32 2)
  %v117 = add i64 %kb64, 64
  %v118 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v117
  %v119 = getelementptr inbounds i8, ptr addrspace(1) %v118, i64 16
  %v120 = load <4 x i32>, ptr addrspace(1) %v118, align 16
  %v121 = load <4 x i32>, ptr addrspace(1) %v119, align 16
  %v122 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v120, i1 false, <4 x i32> %v115, <8 x i32> zeroinitializer, i1 false)
  %v123 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v121, i1 false, <4 x i32> %v116, <8 x i32> %v122, i1 false)
  %v124 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v105, <8 x i32> %v123, i32 %v13)
  %v125 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v117
  %v126 = getelementptr inbounds i8, ptr addrspace(1) %v125, i64 16
  %v127 = load <4 x i32>, ptr addrspace(1) %v125, align 16
  %v128 = load <4 x i32>, ptr addrspace(1) %v126, align 16
  %v129 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v127, i1 false, <4 x i32> %v115, <8 x i32> zeroinitializer, i1 false)
  %v130 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v128, i1 false, <4 x i32> %v116, <8 x i32> %v129, i1 false)
  %v131 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v112, <8 x i32> %v130, i32 %v13)
  %v132 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %v133 = getelementptr inbounds i8, ptr addrspace(1) %v132, i64 16
  %v134 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v132, ptr addrspace(1) %pqh0, i32 4, i32 3)
  %v135 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v133, ptr addrspace(1) %pqh1, i32 4, i32 3)
  %v136 = add i64 %kb64, 96
  %v137 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v136
  %v138 = getelementptr inbounds i8, ptr addrspace(1) %v137, i64 16
  %v139 = load <4 x i32>, ptr addrspace(1) %v137, align 16
  %v140 = load <4 x i32>, ptr addrspace(1) %v138, align 16
  %v141 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v139, i1 false, <4 x i32> %v134, <8 x i32> zeroinitializer, i1 false)
  %v142 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v140, i1 false, <4 x i32> %v135, <8 x i32> %v141, i1 false)
  %v143 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v124, <8 x i32> %v142, i32 %v19)
  %v144 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v136
  %v145 = getelementptr inbounds i8, ptr addrspace(1) %v144, i64 16
  %v146 = load <4 x i32>, ptr addrspace(1) %v144, align 16
  %v147 = load <4 x i32>, ptr addrspace(1) %v145, align 16
  %v148 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v146, i1 false, <4 x i32> %v134, <8 x i32> zeroinitializer, i1 false)
  %v149 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v147, i1 false, <4 x i32> %v135, <8 x i32> %v148, i1 false)
  %v150 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v131, <8 x i32> %v149, i32 %v19)
  %v151 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %v152 = getelementptr inbounds i8, ptr addrspace(1) %v151, i64 16
  %v153 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v151, ptr addrspace(1) %pqh0, i32 0, i32 4)
  %v154 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v152, ptr addrspace(1) %pqh1, i32 0, i32 4)
  %v155 = add i64 %kb64, 128
  %v156 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v155
  %v157 = getelementptr inbounds i8, ptr addrspace(1) %v156, i64 16
  %v158 = load <4 x i32>, ptr addrspace(1) %v156, align 16
  %v159 = load <4 x i32>, ptr addrspace(1) %v157, align 16
  %v160 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v158, i1 false, <4 x i32> %v153, <8 x i32> zeroinitializer, i1 false)
  %v161 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v159, i1 false, <4 x i32> %v154, <8 x i32> %v160, i1 false)
  %v162 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v143, <8 x i32> %v161, i32 %v26)
  %v163 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v155
  %v164 = getelementptr inbounds i8, ptr addrspace(1) %v163, i64 16
  %v165 = load <4 x i32>, ptr addrspace(1) %v163, align 16
  %v166 = load <4 x i32>, ptr addrspace(1) %v164, align 16
  %v167 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v165, i1 false, <4 x i32> %v153, <8 x i32> zeroinitializer, i1 false)
  %v168 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v166, i1 false, <4 x i32> %v154, <8 x i32> %v167, i1 false)
  %v169 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v150, <8 x i32> %v168, i32 %v26)
  %v170 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %v171 = getelementptr inbounds i8, ptr addrspace(1) %v170, i64 16
  %v172 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v170, ptr addrspace(1) %pqh0, i32 4, i32 5)
  %v173 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v171, ptr addrspace(1) %pqh1, i32 4, i32 5)
  %v174 = add i64 %kb64, 160
  %v175 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v174
  %v176 = getelementptr inbounds i8, ptr addrspace(1) %v175, i64 16
  %v177 = load <4 x i32>, ptr addrspace(1) %v175, align 16
  %v178 = load <4 x i32>, ptr addrspace(1) %v176, align 16
  %v179 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v177, i1 false, <4 x i32> %v172, <8 x i32> zeroinitializer, i1 false)
  %v180 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v178, i1 false, <4 x i32> %v173, <8 x i32> %v179, i1 false)
  %v181 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v162, <8 x i32> %v180, i32 %v40)
  %v182 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v174
  %v183 = getelementptr inbounds i8, ptr addrspace(1) %v182, i64 16
  %v184 = load <4 x i32>, ptr addrspace(1) %v182, align 16
  %v185 = load <4 x i32>, ptr addrspace(1) %v183, align 16
  %v186 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v184, i1 false, <4 x i32> %v172, <8 x i32> zeroinitializer, i1 false)
  %v187 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v185, i1 false, <4 x i32> %v173, <8 x i32> %v186, i1 false)
  %v188 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v169, <8 x i32> %v187, i32 %v40)
  %v189 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %v190 = getelementptr inbounds i8, ptr addrspace(1) %v189, i64 16
  %v191 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v189, ptr addrspace(1) %pqh0, i32 0, i32 6)
  %v192 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v190, ptr addrspace(1) %pqh1, i32 0, i32 6)
  %v193 = add i64 %kb64, 192
  %v194 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v193
  %v195 = getelementptr inbounds i8, ptr addrspace(1) %v194, i64 16
  %v196 = load <4 x i32>, ptr addrspace(1) %v194, align 16
  %v197 = load <4 x i32>, ptr addrspace(1) %v195, align 16
  %v198 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v196, i1 false, <4 x i32> %v191, <8 x i32> zeroinitializer, i1 false)
  %v199 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v197, i1 false, <4 x i32> %v192, <8 x i32> %v198, i1 false)
  %v200 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v181, <8 x i32> %v199, i32 %v54)
  %v201 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v193
  %v202 = getelementptr inbounds i8, ptr addrspace(1) %v201, i64 16
  %v203 = load <4 x i32>, ptr addrspace(1) %v201, align 16
  %v204 = load <4 x i32>, ptr addrspace(1) %v202, align 16
  %v205 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v203, i1 false, <4 x i32> %v191, <8 x i32> zeroinitializer, i1 false)
  %v206 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v204, i1 false, <4 x i32> %v192, <8 x i32> %v205, i1 false)
  %v207 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v188, <8 x i32> %v206, i32 %v54)
  %v208 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %v209 = getelementptr inbounds i8, ptr addrspace(1) %v208, i64 16
  %v210 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v208, ptr addrspace(1) %pqh0, i32 4, i32 7)
  %v211 = call <4 x i32> @w12_unpack16_q5k_u8(ptr addrspace(1) %v209, ptr addrspace(1) %pqh1, i32 4, i32 7)
  %v212 = add i64 %kb64, 224
  %v213 = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %v212
  %v214 = getelementptr inbounds i8, ptr addrspace(1) %v213, i64 16
  %v215 = load <4 x i32>, ptr addrspace(1) %v213, align 16
  %v216 = load <4 x i32>, ptr addrspace(1) %v214, align 16
  %v217 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v215, i1 false, <4 x i32> %v210, <8 x i32> zeroinitializer, i1 false)
  %v218 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v216, i1 false, <4 x i32> %v211, <8 x i32> %v217, i1 false)
  %v219 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v200, <8 x i32> %v218, i32 %v68)
  %v220 = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %v212
  %v221 = getelementptr inbounds i8, ptr addrspace(1) %v220, i64 16
  %v222 = load <4 x i32>, ptr addrspace(1) %v220, align 16
  %v223 = load <4 x i32>, ptr addrspace(1) %v221, align 16
  %v224 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v222, i1 false, <4 x i32> %v210, <8 x i32> zeroinitializer, i1 false)
  %v225 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v223, i1 false, <4 x i32> %v211, <8 x i32> %v224, i1 false)
  %v226 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v207, <8 x i32> %v225, i32 %v68)
  %q0 = bitcast <8 x i32> %v219 to <8 x i32>
  %q1 = bitcast <8 x i32> %v226 to <8 x i32>
  br label %blk_done

blk_done:
  %bi_g = add i64 %g_nboff, %bi64
  %bi_r = mul i64 %bi_g, %B64
  %v227 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %s0_base, i64 %bi64
  %v228 = load <4 x i32>, ptr addrspace(1) %v227, align 16
  %v229 = bitcast <4 x i32> %v228 to <8 x half>
  %v230 = shufflevector <8 x half> %v229, <8 x half> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %v231 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v230, <16 x half> %mnv, <8 x float> zeroinitializer)
  %v232 = add i64 %bi_r, %b0_64
  %v233 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v232
  %v234 = load float, ptr addrspace(1) %v233, align 4
  %v235 = bitcast float %v234 to i32
  %v236 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v235)
  %v237 = bitcast i32 %v236 to float
  %v238 = extractelement <8 x i32> %q0, i32 0
  %v239 = sitofp i32 %v238 to float
  %v240 = fmul float %v237, %df
  %v241 = extractelement <8 x float> %f0, i32 0
  %v242 = call float @llvm.fma.f32(float %v240, float %v239, float %v241)
  %v243 = extractelement <8 x float> %v231, i32 0
  %v244 = call float @llvm.fma.f32(float %ndmf, float %v243, float %v242)
  %v245 = insertelement <8 x float> %f0, float %v244, i32 0
  %v246 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v235)
  %v247 = bitcast i32 %v246 to float
  %v248 = extractelement <8 x i32> %q0, i32 1
  %v249 = sitofp i32 %v248 to float
  %v250 = fmul float %v247, %df
  %v251 = extractelement <8 x float> %v245, i32 1
  %v252 = call float @llvm.fma.f32(float %v250, float %v249, float %v251)
  %v253 = extractelement <8 x float> %v231, i32 1
  %v254 = call float @llvm.fma.f32(float %ndmf, float %v253, float %v252)
  %v255 = insertelement <8 x float> %v245, float %v254, i32 1
  %v256 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v235)
  %v257 = bitcast i32 %v256 to float
  %v258 = extractelement <8 x i32> %q0, i32 2
  %v259 = sitofp i32 %v258 to float
  %v260 = fmul float %v257, %df
  %v261 = extractelement <8 x float> %v255, i32 2
  %v262 = call float @llvm.fma.f32(float %v260, float %v259, float %v261)
  %v263 = extractelement <8 x float> %v231, i32 2
  %v264 = call float @llvm.fma.f32(float %ndmf, float %v263, float %v262)
  %v265 = insertelement <8 x float> %v255, float %v264, i32 2
  %v266 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v235)
  %v267 = bitcast i32 %v266 to float
  %v268 = extractelement <8 x i32> %q0, i32 3
  %v269 = sitofp i32 %v268 to float
  %v270 = fmul float %v267, %df
  %v271 = extractelement <8 x float> %v265, i32 3
  %v272 = call float @llvm.fma.f32(float %v270, float %v269, float %v271)
  %v273 = extractelement <8 x float> %v231, i32 3
  %v274 = call float @llvm.fma.f32(float %ndmf, float %v273, float %v272)
  %v275 = insertelement <8 x float> %v265, float %v274, i32 3
  %v276 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v235)
  %v277 = bitcast i32 %v276 to float
  %v278 = extractelement <8 x i32> %q0, i32 4
  %v279 = sitofp i32 %v278 to float
  %v280 = fmul float %v277, %df
  %v281 = extractelement <8 x float> %v275, i32 4
  %v282 = call float @llvm.fma.f32(float %v280, float %v279, float %v281)
  %v283 = extractelement <8 x float> %v231, i32 4
  %v284 = call float @llvm.fma.f32(float %ndmf, float %v283, float %v282)
  %v285 = insertelement <8 x float> %v275, float %v284, i32 4
  %v286 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v235)
  %v287 = bitcast i32 %v286 to float
  %v288 = extractelement <8 x i32> %q0, i32 5
  %v289 = sitofp i32 %v288 to float
  %v290 = fmul float %v287, %df
  %v291 = extractelement <8 x float> %v285, i32 5
  %v292 = call float @llvm.fma.f32(float %v290, float %v289, float %v291)
  %v293 = extractelement <8 x float> %v231, i32 5
  %v294 = call float @llvm.fma.f32(float %ndmf, float %v293, float %v292)
  %v295 = insertelement <8 x float> %v285, float %v294, i32 5
  %v296 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v235)
  %v297 = bitcast i32 %v296 to float
  %v298 = extractelement <8 x i32> %q0, i32 6
  %v299 = sitofp i32 %v298 to float
  %v300 = fmul float %v297, %df
  %v301 = extractelement <8 x float> %v295, i32 6
  %v302 = call float @llvm.fma.f32(float %v300, float %v299, float %v301)
  %v303 = extractelement <8 x float> %v231, i32 6
  %v304 = call float @llvm.fma.f32(float %ndmf, float %v303, float %v302)
  %v305 = insertelement <8 x float> %v295, float %v304, i32 6
  %v306 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v235)
  %v307 = bitcast i32 %v306 to float
  %v308 = extractelement <8 x i32> %q0, i32 7
  %v309 = sitofp i32 %v308 to float
  %v310 = fmul float %v307, %df
  %v311 = extractelement <8 x float> %v305, i32 7
  %v312 = call float @llvm.fma.f32(float %v310, float %v309, float %v311)
  %v313 = extractelement <8 x float> %v231, i32 7
  %v314 = call float @llvm.fma.f32(float %ndmf, float %v313, float %v312)
  %v315 = insertelement <8 x float> %v305, float %v314, i32 7
  %f0_n = bitcast <8 x float> %v315 to <8 x float>
  %v316 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %s1_base, i64 %bi64
  %v317 = load <4 x i32>, ptr addrspace(1) %v316, align 16
  %v318 = bitcast <4 x i32> %v317 to <8 x half>
  %v319 = shufflevector <8 x half> %v318, <8 x half> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %v320 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v319, <16 x half> %mnv, <8 x float> zeroinitializer)
  %v321 = add i64 %bi_r, %b1_64
  %v322 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v321
  %v323 = load float, ptr addrspace(1) %v322, align 4
  %v324 = bitcast float %v323 to i32
  %v325 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v324)
  %v326 = bitcast i32 %v325 to float
  %v327 = extractelement <8 x i32> %q1, i32 0
  %v328 = sitofp i32 %v327 to float
  %v329 = fmul float %v326, %df
  %v330 = extractelement <8 x float> %f1, i32 0
  %v331 = call float @llvm.fma.f32(float %v329, float %v328, float %v330)
  %v332 = extractelement <8 x float> %v320, i32 0
  %v333 = call float @llvm.fma.f32(float %ndmf, float %v332, float %v331)
  %v334 = insertelement <8 x float> %f1, float %v333, i32 0
  %v335 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v324)
  %v336 = bitcast i32 %v335 to float
  %v337 = extractelement <8 x i32> %q1, i32 1
  %v338 = sitofp i32 %v337 to float
  %v339 = fmul float %v336, %df
  %v340 = extractelement <8 x float> %v334, i32 1
  %v341 = call float @llvm.fma.f32(float %v339, float %v338, float %v340)
  %v342 = extractelement <8 x float> %v320, i32 1
  %v343 = call float @llvm.fma.f32(float %ndmf, float %v342, float %v341)
  %v344 = insertelement <8 x float> %v334, float %v343, i32 1
  %v345 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v324)
  %v346 = bitcast i32 %v345 to float
  %v347 = extractelement <8 x i32> %q1, i32 2
  %v348 = sitofp i32 %v347 to float
  %v349 = fmul float %v346, %df
  %v350 = extractelement <8 x float> %v344, i32 2
  %v351 = call float @llvm.fma.f32(float %v349, float %v348, float %v350)
  %v352 = extractelement <8 x float> %v320, i32 2
  %v353 = call float @llvm.fma.f32(float %ndmf, float %v352, float %v351)
  %v354 = insertelement <8 x float> %v344, float %v353, i32 2
  %v355 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v324)
  %v356 = bitcast i32 %v355 to float
  %v357 = extractelement <8 x i32> %q1, i32 3
  %v358 = sitofp i32 %v357 to float
  %v359 = fmul float %v356, %df
  %v360 = extractelement <8 x float> %v354, i32 3
  %v361 = call float @llvm.fma.f32(float %v359, float %v358, float %v360)
  %v362 = extractelement <8 x float> %v320, i32 3
  %v363 = call float @llvm.fma.f32(float %ndmf, float %v362, float %v361)
  %v364 = insertelement <8 x float> %v354, float %v363, i32 3
  %v365 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v324)
  %v366 = bitcast i32 %v365 to float
  %v367 = extractelement <8 x i32> %q1, i32 4
  %v368 = sitofp i32 %v367 to float
  %v369 = fmul float %v366, %df
  %v370 = extractelement <8 x float> %v364, i32 4
  %v371 = call float @llvm.fma.f32(float %v369, float %v368, float %v370)
  %v372 = extractelement <8 x float> %v320, i32 4
  %v373 = call float @llvm.fma.f32(float %ndmf, float %v372, float %v371)
  %v374 = insertelement <8 x float> %v364, float %v373, i32 4
  %v375 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v324)
  %v376 = bitcast i32 %v375 to float
  %v377 = extractelement <8 x i32> %q1, i32 5
  %v378 = sitofp i32 %v377 to float
  %v379 = fmul float %v376, %df
  %v380 = extractelement <8 x float> %v374, i32 5
  %v381 = call float @llvm.fma.f32(float %v379, float %v378, float %v380)
  %v382 = extractelement <8 x float> %v320, i32 5
  %v383 = call float @llvm.fma.f32(float %ndmf, float %v382, float %v381)
  %v384 = insertelement <8 x float> %v374, float %v383, i32 5
  %v385 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v324)
  %v386 = bitcast i32 %v385 to float
  %v387 = extractelement <8 x i32> %q1, i32 6
  %v388 = sitofp i32 %v387 to float
  %v389 = fmul float %v386, %df
  %v390 = extractelement <8 x float> %v384, i32 6
  %v391 = call float @llvm.fma.f32(float %v389, float %v388, float %v390)
  %v392 = extractelement <8 x float> %v320, i32 6
  %v393 = call float @llvm.fma.f32(float %ndmf, float %v392, float %v391)
  %v394 = insertelement <8 x float> %v384, float %v393, i32 6
  %v395 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v324)
  %v396 = bitcast i32 %v395 to float
  %v397 = extractelement <8 x i32> %q1, i32 7
  %v398 = sitofp i32 %v397 to float
  %v399 = fmul float %v396, %df
  %v400 = extractelement <8 x float> %v394, i32 7
  %v401 = call float @llvm.fma.f32(float %v399, float %v398, float %v400)
  %v402 = extractelement <8 x float> %v320, i32 7
  %v403 = call float @llvm.fma.f32(float %ndmf, float %v402, float %v401)
  %v404 = insertelement <8 x float> %v394, float %v403, i32 7
  %f1_n = bitcast <8 x float> %v404 to <8 x float>
  %bi_n = add i32 %bi, 1
  br label %blk_loop

store_out:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %b_h0 = add i32 %b_base, %half
  %b_h1 = add i32 %b_h0, 16
  %yb0 = add i32 %b_h0, 0
  %ok0 = icmp ult i32 %yb0, %B
  br i1 %ok0, label %st0, label %nx0
st0:
  %fe0 = extractelement <8 x float> %f0, i32 0
  %yv0 = fmul float %fe0, %scale
  %yb64_0 = zext i32 %yb0 to i64
  %ym_0 = mul i64 %yb64_0, %M64
  %yi_0 = add i64 %ym_0, %row64
  %yp0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  store float %yv0, ptr addrspace(1) %yp0, align 4
  br label %nx0
nx0:
  %yb1 = add i32 %b_h0, 2
  %ok1 = icmp ult i32 %yb1, %B
  br i1 %ok1, label %st1, label %nx1
st1:
  %fe1 = extractelement <8 x float> %f0, i32 1
  %yv1 = fmul float %fe1, %scale
  %yb64_1 = zext i32 %yb1 to i64
  %ym_1 = mul i64 %yb64_1, %M64
  %yi_1 = add i64 %ym_1, %row64
  %yp1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %yv1, ptr addrspace(1) %yp1, align 4
  br label %nx1
nx1:
  %yb2 = add i32 %b_h0, 4
  %ok2 = icmp ult i32 %yb2, %B
  br i1 %ok2, label %st2, label %nx2
st2:
  %fe2 = extractelement <8 x float> %f0, i32 2
  %yv2 = fmul float %fe2, %scale
  %yb64_2 = zext i32 %yb2 to i64
  %ym_2 = mul i64 %yb64_2, %M64
  %yi_2 = add i64 %ym_2, %row64
  %yp2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %yv2, ptr addrspace(1) %yp2, align 4
  br label %nx2
nx2:
  %yb3 = add i32 %b_h0, 6
  %ok3 = icmp ult i32 %yb3, %B
  br i1 %ok3, label %st3, label %nx3
st3:
  %fe3 = extractelement <8 x float> %f0, i32 3
  %yv3 = fmul float %fe3, %scale
  %yb64_3 = zext i32 %yb3 to i64
  %ym_3 = mul i64 %yb64_3, %M64
  %yi_3 = add i64 %ym_3, %row64
  %yp3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %yv3, ptr addrspace(1) %yp3, align 4
  br label %nx3
nx3:
  %yb4 = add i32 %b_h0, 8
  %ok4 = icmp ult i32 %yb4, %B
  br i1 %ok4, label %st4, label %nx4
st4:
  %fe4 = extractelement <8 x float> %f0, i32 4
  %yv4 = fmul float %fe4, %scale
  %yb64_4 = zext i32 %yb4 to i64
  %ym_4 = mul i64 %yb64_4, %M64
  %yi_4 = add i64 %ym_4, %row64
  %yp4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %yv4, ptr addrspace(1) %yp4, align 4
  br label %nx4
nx4:
  %yb5 = add i32 %b_h0, 10
  %ok5 = icmp ult i32 %yb5, %B
  br i1 %ok5, label %st5, label %nx5
st5:
  %fe5 = extractelement <8 x float> %f0, i32 5
  %yv5 = fmul float %fe5, %scale
  %yb64_5 = zext i32 %yb5 to i64
  %ym_5 = mul i64 %yb64_5, %M64
  %yi_5 = add i64 %ym_5, %row64
  %yp5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  store float %yv5, ptr addrspace(1) %yp5, align 4
  br label %nx5
nx5:
  %yb6 = add i32 %b_h0, 12
  %ok6 = icmp ult i32 %yb6, %B
  br i1 %ok6, label %st6, label %nx6
st6:
  %fe6 = extractelement <8 x float> %f0, i32 6
  %yv6 = fmul float %fe6, %scale
  %yb64_6 = zext i32 %yb6 to i64
  %ym_6 = mul i64 %yb64_6, %M64
  %yi_6 = add i64 %ym_6, %row64
  %yp6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  store float %yv6, ptr addrspace(1) %yp6, align 4
  br label %nx6
nx6:
  %yb7 = add i32 %b_h0, 14
  %ok7 = icmp ult i32 %yb7, %B
  br i1 %ok7, label %st7, label %nx7
st7:
  %fe7 = extractelement <8 x float> %f0, i32 7
  %yv7 = fmul float %fe7, %scale
  %yb64_7 = zext i32 %yb7 to i64
  %ym_7 = mul i64 %yb64_7, %M64
  %yi_7 = add i64 %ym_7, %row64
  %yp7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  store float %yv7, ptr addrspace(1) %yp7, align 4
  br label %nx7
nx7:
  %yb8 = add i32 %b_h1, 0
  %ok8 = icmp ult i32 %yb8, %B
  br i1 %ok8, label %st8, label %nx8
st8:
  %fe8 = extractelement <8 x float> %f1, i32 0
  %yv8 = fmul float %fe8, %scale
  %yb64_8 = zext i32 %yb8 to i64
  %ym_8 = mul i64 %yb64_8, %M64
  %yi_8 = add i64 %ym_8, %row64
  %yp8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  store float %yv8, ptr addrspace(1) %yp8, align 4
  br label %nx8
nx8:
  %yb9 = add i32 %b_h1, 2
  %ok9 = icmp ult i32 %yb9, %B
  br i1 %ok9, label %st9, label %nx9
st9:
  %fe9 = extractelement <8 x float> %f1, i32 1
  %yv9 = fmul float %fe9, %scale
  %yb64_9 = zext i32 %yb9 to i64
  %ym_9 = mul i64 %yb64_9, %M64
  %yi_9 = add i64 %ym_9, %row64
  %yp9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  store float %yv9, ptr addrspace(1) %yp9, align 4
  br label %nx9
nx9:
  %yb10 = add i32 %b_h1, 4
  %ok10 = icmp ult i32 %yb10, %B
  br i1 %ok10, label %st10, label %nx10
st10:
  %fe10 = extractelement <8 x float> %f1, i32 2
  %yv10 = fmul float %fe10, %scale
  %yb64_10 = zext i32 %yb10 to i64
  %ym_10 = mul i64 %yb64_10, %M64
  %yi_10 = add i64 %ym_10, %row64
  %yp10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  store float %yv10, ptr addrspace(1) %yp10, align 4
  br label %nx10
nx10:
  %yb11 = add i32 %b_h1, 6
  %ok11 = icmp ult i32 %yb11, %B
  br i1 %ok11, label %st11, label %nx11
st11:
  %fe11 = extractelement <8 x float> %f1, i32 3
  %yv11 = fmul float %fe11, %scale
  %yb64_11 = zext i32 %yb11 to i64
  %ym_11 = mul i64 %yb64_11, %M64
  %yi_11 = add i64 %ym_11, %row64
  %yp11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  store float %yv11, ptr addrspace(1) %yp11, align 4
  br label %nx11
nx11:
  %yb12 = add i32 %b_h1, 8
  %ok12 = icmp ult i32 %yb12, %B
  br i1 %ok12, label %st12, label %nx12
st12:
  %fe12 = extractelement <8 x float> %f1, i32 4
  %yv12 = fmul float %fe12, %scale
  %yb64_12 = zext i32 %yb12 to i64
  %ym_12 = mul i64 %yb64_12, %M64
  %yi_12 = add i64 %ym_12, %row64
  %yp12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  store float %yv12, ptr addrspace(1) %yp12, align 4
  br label %nx12
nx12:
  %yb13 = add i32 %b_h1, 10
  %ok13 = icmp ult i32 %yb13, %B
  br i1 %ok13, label %st13, label %nx13
st13:
  %fe13 = extractelement <8 x float> %f1, i32 5
  %yv13 = fmul float %fe13, %scale
  %yb64_13 = zext i32 %yb13 to i64
  %ym_13 = mul i64 %yb64_13, %M64
  %yi_13 = add i64 %ym_13, %row64
  %yp13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  store float %yv13, ptr addrspace(1) %yp13, align 4
  br label %nx13
nx13:
  %yb14 = add i32 %b_h1, 12
  %ok14 = icmp ult i32 %yb14, %B
  br i1 %ok14, label %st14, label %nx14
st14:
  %fe14 = extractelement <8 x float> %f1, i32 6
  %yv14 = fmul float %fe14, %scale
  %yb64_14 = zext i32 %yb14 to i64
  %ym_14 = mul i64 %yb64_14, %M64
  %yi_14 = add i64 %ym_14, %row64
  %yp14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  store float %yv14, ptr addrspace(1) %yp14, align 4
  br label %nx14
nx14:
  %yb15 = add i32 %b_h1, 14
  %ok15 = icmp ult i32 %yb15, %B
  br i1 %ok15, label %st15, label %nx15
st15:
  %fe15 = extractelement <8 x float> %f1, i32 7
  %yv15 = fmul float %fe15, %scale
  %yb64_15 = zext i32 %yb15 to i64
  %ym_15 = mul i64 %yb64_15, %M64
  %yi_15 = add i64 %ym_15, %row64
  %yp15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  store float %yv15, ptr addrspace(1) %yp15, align 4
  br label %nx15
nx15:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C: ds41_gemm_f32_wmma32_tiled_w32 — 64 rows x 32 tokens FP32->FP16 WMMA
; ============================================================================
define amdgpu_kernel void @ds41_gemm_f32_wmma32_tiled_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %B_p31 = add i32 %B, 31
  %n_bt  = lshr i32 %B_p31, 5
  %m_wg  = udiv i32 %gid, %n_bt
  %b_wg  = urem i32 %gid, %n_bt
  %b_base = shl i32 %b_wg, 5
  %wg_m0 = shl i32 %m_wg, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %nb      = lshr i32 %K, 5
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %w_off   = mul i64 %row64, %K64
  %w_base  = getelementptr inbounds float, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_1, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_1, %bloop ]
  %bi64 = zext i32 %bi to i64
  %kb64 = shl i64 %bi64, 5
  %pw0  = getelementptr inbounds float, ptr addrspace(1) %w_base, i64 %kb64
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 16
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 16
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 16
  %wb0   = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %pw0)
  %xa0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_0)
  %acc0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_0, <16 x half> %wb0, <8 x float> %acc0)
  %xa1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_0)
  %acc1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_0, <16 x half> %wb0, <8 x float> %acc1)
  %wb1   = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %pw1)
  %xa0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_1)
  %acc0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_1, <16 x half> %wb1, <8 x float> %acc0_0)
  %xa1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_1)
  %acc1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_1, <16 x half> %wb1, <8 x float> %acc1_0)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done

done:
  br i1 %row_ok, label %do_st, label %exit
do_st:
  %do_add = icmp ne i32 %add_flag, 0
  %b_h0 = add i32 %b_base, %half
  %b_h1 = add i32 %b_h0, 16
  %yb0 = add i32 %b_h0, 0
  %ok0 = icmp ult i32 %yb0, %B
  br i1 %ok0, label %st0, label %nx0
st0:
  %fe0 = extractelement <8 x float> %acc0_1, i32 0
  %yv0 = fmul float %fe0, %scale
  %yb64_0 = zext i32 %yb0 to i64
  %ym_0 = mul i64 %yb64_0, %M64
  %yi_0 = add i64 %ym_0, %row64
  %yp0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %do_add, label %st0_a, label %st0_w
st0_a:
  %yo0 = load float, ptr addrspace(1) %yp0, align 4
  %ys0 = fadd float %yo0, %yv0
  store float %ys0, ptr addrspace(1) %yp0, align 4
  br label %nx0
st0_w:
  store float %yv0, ptr addrspace(1) %yp0, align 4
  br label %nx0
nx0:
  %yb1 = add i32 %b_h0, 2
  %ok1 = icmp ult i32 %yb1, %B
  br i1 %ok1, label %st1, label %nx1
st1:
  %fe1 = extractelement <8 x float> %acc0_1, i32 1
  %yv1 = fmul float %fe1, %scale
  %yb64_1 = zext i32 %yb1 to i64
  %ym_1 = mul i64 %yb64_1, %M64
  %yi_1 = add i64 %ym_1, %row64
  %yp1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %do_add, label %st1_a, label %st1_w
st1_a:
  %yo1 = load float, ptr addrspace(1) %yp1, align 4
  %ys1 = fadd float %yo1, %yv1
  store float %ys1, ptr addrspace(1) %yp1, align 4
  br label %nx1
st1_w:
  store float %yv1, ptr addrspace(1) %yp1, align 4
  br label %nx1
nx1:
  %yb2 = add i32 %b_h0, 4
  %ok2 = icmp ult i32 %yb2, %B
  br i1 %ok2, label %st2, label %nx2
st2:
  %fe2 = extractelement <8 x float> %acc0_1, i32 2
  %yv2 = fmul float %fe2, %scale
  %yb64_2 = zext i32 %yb2 to i64
  %ym_2 = mul i64 %yb64_2, %M64
  %yi_2 = add i64 %ym_2, %row64
  %yp2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %do_add, label %st2_a, label %st2_w
st2_a:
  %yo2 = load float, ptr addrspace(1) %yp2, align 4
  %ys2 = fadd float %yo2, %yv2
  store float %ys2, ptr addrspace(1) %yp2, align 4
  br label %nx2
st2_w:
  store float %yv2, ptr addrspace(1) %yp2, align 4
  br label %nx2
nx2:
  %yb3 = add i32 %b_h0, 6
  %ok3 = icmp ult i32 %yb3, %B
  br i1 %ok3, label %st3, label %nx3
st3:
  %fe3 = extractelement <8 x float> %acc0_1, i32 3
  %yv3 = fmul float %fe3, %scale
  %yb64_3 = zext i32 %yb3 to i64
  %ym_3 = mul i64 %yb64_3, %M64
  %yi_3 = add i64 %ym_3, %row64
  %yp3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %do_add, label %st3_a, label %st3_w
st3_a:
  %yo3 = load float, ptr addrspace(1) %yp3, align 4
  %ys3 = fadd float %yo3, %yv3
  store float %ys3, ptr addrspace(1) %yp3, align 4
  br label %nx3
st3_w:
  store float %yv3, ptr addrspace(1) %yp3, align 4
  br label %nx3
nx3:
  %yb4 = add i32 %b_h0, 8
  %ok4 = icmp ult i32 %yb4, %B
  br i1 %ok4, label %st4, label %nx4
st4:
  %fe4 = extractelement <8 x float> %acc0_1, i32 4
  %yv4 = fmul float %fe4, %scale
  %yb64_4 = zext i32 %yb4 to i64
  %ym_4 = mul i64 %yb64_4, %M64
  %yi_4 = add i64 %ym_4, %row64
  %yp4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %do_add, label %st4_a, label %st4_w
st4_a:
  %yo4 = load float, ptr addrspace(1) %yp4, align 4
  %ys4 = fadd float %yo4, %yv4
  store float %ys4, ptr addrspace(1) %yp4, align 4
  br label %nx4
st4_w:
  store float %yv4, ptr addrspace(1) %yp4, align 4
  br label %nx4
nx4:
  %yb5 = add i32 %b_h0, 10
  %ok5 = icmp ult i32 %yb5, %B
  br i1 %ok5, label %st5, label %nx5
st5:
  %fe5 = extractelement <8 x float> %acc0_1, i32 5
  %yv5 = fmul float %fe5, %scale
  %yb64_5 = zext i32 %yb5 to i64
  %ym_5 = mul i64 %yb64_5, %M64
  %yi_5 = add i64 %ym_5, %row64
  %yp5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %do_add, label %st5_a, label %st5_w
st5_a:
  %yo5 = load float, ptr addrspace(1) %yp5, align 4
  %ys5 = fadd float %yo5, %yv5
  store float %ys5, ptr addrspace(1) %yp5, align 4
  br label %nx5
st5_w:
  store float %yv5, ptr addrspace(1) %yp5, align 4
  br label %nx5
nx5:
  %yb6 = add i32 %b_h0, 12
  %ok6 = icmp ult i32 %yb6, %B
  br i1 %ok6, label %st6, label %nx6
st6:
  %fe6 = extractelement <8 x float> %acc0_1, i32 6
  %yv6 = fmul float %fe6, %scale
  %yb64_6 = zext i32 %yb6 to i64
  %ym_6 = mul i64 %yb64_6, %M64
  %yi_6 = add i64 %ym_6, %row64
  %yp6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %do_add, label %st6_a, label %st6_w
st6_a:
  %yo6 = load float, ptr addrspace(1) %yp6, align 4
  %ys6 = fadd float %yo6, %yv6
  store float %ys6, ptr addrspace(1) %yp6, align 4
  br label %nx6
st6_w:
  store float %yv6, ptr addrspace(1) %yp6, align 4
  br label %nx6
nx6:
  %yb7 = add i32 %b_h0, 14
  %ok7 = icmp ult i32 %yb7, %B
  br i1 %ok7, label %st7, label %nx7
st7:
  %fe7 = extractelement <8 x float> %acc0_1, i32 7
  %yv7 = fmul float %fe7, %scale
  %yb64_7 = zext i32 %yb7 to i64
  %ym_7 = mul i64 %yb64_7, %M64
  %yi_7 = add i64 %ym_7, %row64
  %yp7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %do_add, label %st7_a, label %st7_w
st7_a:
  %yo7 = load float, ptr addrspace(1) %yp7, align 4
  %ys7 = fadd float %yo7, %yv7
  store float %ys7, ptr addrspace(1) %yp7, align 4
  br label %nx7
st7_w:
  store float %yv7, ptr addrspace(1) %yp7, align 4
  br label %nx7
nx7:
  %yb8 = add i32 %b_h1, 0
  %ok8 = icmp ult i32 %yb8, %B
  br i1 %ok8, label %st8, label %nx8
st8:
  %fe8 = extractelement <8 x float> %acc1_1, i32 0
  %yv8 = fmul float %fe8, %scale
  %yb64_8 = zext i32 %yb8 to i64
  %ym_8 = mul i64 %yb64_8, %M64
  %yi_8 = add i64 %ym_8, %row64
  %yp8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  br i1 %do_add, label %st8_a, label %st8_w
st8_a:
  %yo8 = load float, ptr addrspace(1) %yp8, align 4
  %ys8 = fadd float %yo8, %yv8
  store float %ys8, ptr addrspace(1) %yp8, align 4
  br label %nx8
st8_w:
  store float %yv8, ptr addrspace(1) %yp8, align 4
  br label %nx8
nx8:
  %yb9 = add i32 %b_h1, 2
  %ok9 = icmp ult i32 %yb9, %B
  br i1 %ok9, label %st9, label %nx9
st9:
  %fe9 = extractelement <8 x float> %acc1_1, i32 1
  %yv9 = fmul float %fe9, %scale
  %yb64_9 = zext i32 %yb9 to i64
  %ym_9 = mul i64 %yb64_9, %M64
  %yi_9 = add i64 %ym_9, %row64
  %yp9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  br i1 %do_add, label %st9_a, label %st9_w
st9_a:
  %yo9 = load float, ptr addrspace(1) %yp9, align 4
  %ys9 = fadd float %yo9, %yv9
  store float %ys9, ptr addrspace(1) %yp9, align 4
  br label %nx9
st9_w:
  store float %yv9, ptr addrspace(1) %yp9, align 4
  br label %nx9
nx9:
  %yb10 = add i32 %b_h1, 4
  %ok10 = icmp ult i32 %yb10, %B
  br i1 %ok10, label %st10, label %nx10
st10:
  %fe10 = extractelement <8 x float> %acc1_1, i32 2
  %yv10 = fmul float %fe10, %scale
  %yb64_10 = zext i32 %yb10 to i64
  %ym_10 = mul i64 %yb64_10, %M64
  %yi_10 = add i64 %ym_10, %row64
  %yp10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  br i1 %do_add, label %st10_a, label %st10_w
st10_a:
  %yo10 = load float, ptr addrspace(1) %yp10, align 4
  %ys10 = fadd float %yo10, %yv10
  store float %ys10, ptr addrspace(1) %yp10, align 4
  br label %nx10
st10_w:
  store float %yv10, ptr addrspace(1) %yp10, align 4
  br label %nx10
nx10:
  %yb11 = add i32 %b_h1, 6
  %ok11 = icmp ult i32 %yb11, %B
  br i1 %ok11, label %st11, label %nx11
st11:
  %fe11 = extractelement <8 x float> %acc1_1, i32 3
  %yv11 = fmul float %fe11, %scale
  %yb64_11 = zext i32 %yb11 to i64
  %ym_11 = mul i64 %yb64_11, %M64
  %yi_11 = add i64 %ym_11, %row64
  %yp11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  br i1 %do_add, label %st11_a, label %st11_w
st11_a:
  %yo11 = load float, ptr addrspace(1) %yp11, align 4
  %ys11 = fadd float %yo11, %yv11
  store float %ys11, ptr addrspace(1) %yp11, align 4
  br label %nx11
st11_w:
  store float %yv11, ptr addrspace(1) %yp11, align 4
  br label %nx11
nx11:
  %yb12 = add i32 %b_h1, 8
  %ok12 = icmp ult i32 %yb12, %B
  br i1 %ok12, label %st12, label %nx12
st12:
  %fe12 = extractelement <8 x float> %acc1_1, i32 4
  %yv12 = fmul float %fe12, %scale
  %yb64_12 = zext i32 %yb12 to i64
  %ym_12 = mul i64 %yb64_12, %M64
  %yi_12 = add i64 %ym_12, %row64
  %yp12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  br i1 %do_add, label %st12_a, label %st12_w
st12_a:
  %yo12 = load float, ptr addrspace(1) %yp12, align 4
  %ys12 = fadd float %yo12, %yv12
  store float %ys12, ptr addrspace(1) %yp12, align 4
  br label %nx12
st12_w:
  store float %yv12, ptr addrspace(1) %yp12, align 4
  br label %nx12
nx12:
  %yb13 = add i32 %b_h1, 10
  %ok13 = icmp ult i32 %yb13, %B
  br i1 %ok13, label %st13, label %nx13
st13:
  %fe13 = extractelement <8 x float> %acc1_1, i32 5
  %yv13 = fmul float %fe13, %scale
  %yb64_13 = zext i32 %yb13 to i64
  %ym_13 = mul i64 %yb64_13, %M64
  %yi_13 = add i64 %ym_13, %row64
  %yp13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  br i1 %do_add, label %st13_a, label %st13_w
st13_a:
  %yo13 = load float, ptr addrspace(1) %yp13, align 4
  %ys13 = fadd float %yo13, %yv13
  store float %ys13, ptr addrspace(1) %yp13, align 4
  br label %nx13
st13_w:
  store float %yv13, ptr addrspace(1) %yp13, align 4
  br label %nx13
nx13:
  %yb14 = add i32 %b_h1, 12
  %ok14 = icmp ult i32 %yb14, %B
  br i1 %ok14, label %st14, label %nx14
st14:
  %fe14 = extractelement <8 x float> %acc1_1, i32 6
  %yv14 = fmul float %fe14, %scale
  %yb64_14 = zext i32 %yb14 to i64
  %ym_14 = mul i64 %yb64_14, %M64
  %yi_14 = add i64 %ym_14, %row64
  %yp14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  br i1 %do_add, label %st14_a, label %st14_w
st14_a:
  %yo14 = load float, ptr addrspace(1) %yp14, align 4
  %ys14 = fadd float %yo14, %yv14
  store float %ys14, ptr addrspace(1) %yp14, align 4
  br label %nx14
st14_w:
  store float %yv14, ptr addrspace(1) %yp14, align 4
  br label %nx14
nx14:
  %yb15 = add i32 %b_h1, 14
  %ok15 = icmp ult i32 %yb15, %B
  br i1 %ok15, label %st15, label %nx15
st15:
  %fe15 = extractelement <8 x float> %acc1_1, i32 7
  %yv15 = fmul float %fe15, %scale
  %yb64_15 = zext i32 %yb15 to i64
  %ym_15 = mul i64 %yb64_15, %M64
  %yi_15 = add i64 %ym_15, %row64
  %yp15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  br i1 %do_add, label %st15_a, label %st15_w
st15_a:
  %yo15 = load float, ptr addrspace(1) %yp15, align 4
  %ys15 = fadd float %yo15, %yv15
  store float %ys15, ptr addrspace(1) %yp15, align 4
  br label %nx15
st15_w:
  store float %yv15, ptr addrspace(1) %yp15, align 4
  br label %nx15
nx15:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_moe_gu_swiglu_iq1m_wmma32_i8_w32 — Mega-MoE IQ1M GU+SwiGLU (Q8_256 -> Q8_64)
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq1m_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, i32 %B_tot, float %clamp_lim) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %grid_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 6144
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wg_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_u    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %wu_u64  = load i64, ptr addrspace(1) %dp_u, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %mid_u64 = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wg      = inttoptr i64 %wg_u64 to ptr addrspace(1)
  %Wu      = inttoptr i64 %wu_u64 to ptr addrspace(1)
  %mid_out = inttoptr i64 %mid_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %has_hi  = icmp ugt i32 %B, 16
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64c  = zext i32 %b0_cl to i64
  %b1_64c  = zext i32 %b1_cl to i64
  %pt0     = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b0_64c
  %t0_32   = load i32, ptr addrspace(1) %pt0, align 4
  %pt1     = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b1_64c
  %t1_32   = load i32, ptr addrspace(1) %pt1, align 4
  %t0_64   = zext i32 %t0_32 to i64
  %t1_64   = zext i32 %t1_32 to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %B_tot64 = zext i32 %B_tot to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 56
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off
  %m32_off = shl i64 %M64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %m32_off
  %mblk64  = zext i32 %mblk to i64
  %m64_sc_off = shl i64 %mblk64, 5
  %is_c0   = icmp eq i32 %l16, 0
  %is_w0   = icmp eq i32 %wave, 0
  %is_w0c0 = and i1 %is_w0, %is_c0
  %w32     = shl i32 %wave, 5
  %hx8     = xor i32 %lane, 8
  %hp_x8   = shl i32 %hx8, 2
  %hx4     = xor i32 %lane, 4
  %hp_x4   = shl i32 %hx4, 2
  %hx2     = xor i32 %lane, 2
  %hp_x2   = shl i32 %hx2, 2
  %hx1     = xor i32 %lane, 1
  %hp_x1   = shl i32 %hx1, 2
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi = phi i32 [ 0, %entry ], [ %bi_hi_n, %bloop_hi_end ]
  %fg0_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fg0_hi_n, %bloop_hi_end ]
  %fu0_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fu0_hi_n, %bloop_hi_end ]
  %fg1_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fg1_hi_n, %bloop_hi_end ]
  %fu1_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fu1_hi_n, %bloop_hi_end ]
  %cbi_hi = icmp ult i32 %bi_hi, %nb
  br i1 %cbi_hi, label %bbody_hi, label %store_hi

bbody_hi:
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 56
  %blkg_hi = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_hi
  %blku_hi = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %pgsc_hi = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 48
  %gscv_hi = load <2 x i32>, ptr addrspace(1) %pgsc_hi, align 2
  %gscl_hi = extractelement <2 x i32> %gscv_hi, i32 0
  %gsch_hi = extractelement <2 x i32> %gscv_hi, i32 1
  %gd_hi   = call float @w12_iq1m_d(i32 %gscl_hi, i32 %gsch_hi)
  %pusc_hi = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 48
  %uscv_hi = load <2 x i32>, ptr addrspace(1) %pusc_hi, align 2
  %uscl_hi = extractelement <2 x i32> %uscv_hi, i32 0
  %usch_hi = extractelement <2 x i32> %uscv_hi, i32 1
  %ud_hi   = call float @w12_iq1m_d(i32 %uscl_hi, i32 %usch_hi)
  br label %sloop_hi

sloop_hi:
  %ib_hi = phi i32 [ 0, %bbody_hi ], [ %ib_hi_n, %sloop_hi ]
  %ig0_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %ig0_hi_n, %sloop_hi ]
  %iu0_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %iu0_hi_n, %sloop_hi ]
  %ig1_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %ig1_hi_n, %sloop_hi ]
  %iu1_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %iu1_hi_n, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %v1 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %v2 = getelementptr inbounds i8, ptr addrspace(1) %v1, i64 16
  %v3 = load <4 x i32>, ptr addrspace(1) %v1, align 16
  %v4 = load <4 x i32>, ptr addrspace(1) %v2, align 16
  %v5 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %v6 = getelementptr inbounds i8, ptr addrspace(1) %v5, i64 16
  %v7 = load <4 x i32>, ptr addrspace(1) %v5, align 16
  %v8 = load <4 x i32>, ptr addrspace(1) %v6, align 16
  %v9 = trunc i64 %ib64_hi to i32
  %v10 = shl i64 %ib64_hi, 2
  %v11 = shl i64 %ib64_hi, 1
  %v12 = add i64 %v11, 32
  %v13 = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %v10
  %v14 = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %v12
  %v15 = load i32, ptr addrspace(1) %v13, align 2
  %v16 = load i16, ptr addrspace(1) %v14, align 2
  %v17 = zext i16 %v16 to i32
  %v18 = icmp uge i32 %v9, 4
  %v19 = select i1 %v18, i32 %gsch_hi, i32 %gscl_hi
  %v20 = and i32 %v9, 2
  %v21 = shl i32 %v20, 3
  %v22 = lshr i32 %v19, %v21
  %v23 = and i32 %v9, 1
  %v24 = mul i32 %v23, 6
  %v25 = lshr i32 %v22, %v24
  %v26 = and i32 %v25, 7
  %v27 = shl i32 %v26, 1
  %v28 = or i32 %v27, 1
  %v29 = lshr i32 %v25, 3
  %v30 = and i32 %v29, 7
  %v31 = shl i32 %v30, 1
  %v32 = or i32 %v31, 1
  %v33 = and i32 %v15, 255
  %v34 = and i32 %v17, 7
  %v35 = shl i32 %v34, 8
  %v36 = or i32 %v33, %v35
  %v37 = and i32 %v17, 8
  %v38 = icmp ne i32 %v37, 0
  %v39 = lshr i32 %v15, 8
  %v40 = and i32 %v39, 255
  %v41 = and i32 %v17, 112
  %v42 = shl i32 %v41, 4
  %v43 = or i32 %v40, %v42
  %v44 = and i32 %v17, 128
  %v45 = icmp ne i32 %v44, 0
  %v46 = lshr i32 %v15, 16
  %v47 = and i32 %v46, 255
  %v48 = and i32 %v17, 1792
  %v49 = or i32 %v47, %v48
  %v50 = and i32 %v17, 2048
  %v51 = icmp ne i32 %v50, 0
  %v52 = lshr i32 %v15, 24
  %v53 = lshr i32 %v17, 4
  %v54 = and i32 %v53, 1792
  %v55 = or i32 %v52, %v54
  %v56 = and i32 %v17, 32768
  %v57 = icmp ne i32 %v56, 0
  %v58 = zext i32 %v36 to i64
  %v59 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v58
  %v60 = load <2 x i32>, ptr addrspace(1) %v59, align 8
  %v61 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v60, i1 %v38)
  %v62 = zext i32 %v43 to i64
  %v63 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v62
  %v64 = load <2 x i32>, ptr addrspace(1) %v63, align 8
  %v65 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v64, i1 %v45)
  %v66 = zext i32 %v49 to i64
  %v67 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v66
  %v68 = load <2 x i32>, ptr addrspace(1) %v67, align 8
  %v69 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v68, i1 %v51)
  %v70 = zext i32 %v55 to i64
  %v71 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v70
  %v72 = load <2 x i32>, ptr addrspace(1) %v71, align 8
  %v73 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v72, i1 %v57)
  %v74 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v61, <2 x i32> %v65)
  %v75 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v69, <2 x i32> %v73)
  %v76 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v3, i1 true, <4 x i32> %v74, <8 x i32> zeroinitializer, i1 false)
  %v77 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v4, i1 true, <4 x i32> %v75, <8 x i32> zeroinitializer, i1 false)
  %v78 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig0_hi, <8 x i32> %v76, i32 %v28)
  %ig0_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v78, <8 x i32> %v77, i32 %v32)
  %v79 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v7, i1 true, <4 x i32> %v74, <8 x i32> zeroinitializer, i1 false)
  %v80 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v8, i1 true, <4 x i32> %v75, <8 x i32> zeroinitializer, i1 false)
  %v81 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig1_hi, <8 x i32> %v79, i32 %v28)
  %ig1_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v81, <8 x i32> %v80, i32 %v32)
  %v82 = trunc i64 %ib64_hi to i32
  %v83 = shl i64 %ib64_hi, 2
  %v84 = shl i64 %ib64_hi, 1
  %v85 = add i64 %v84, 32
  %v86 = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %v83
  %v87 = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %v85
  %v88 = load i32, ptr addrspace(1) %v86, align 2
  %v89 = load i16, ptr addrspace(1) %v87, align 2
  %v90 = zext i16 %v89 to i32
  %v91 = icmp uge i32 %v82, 4
  %v92 = select i1 %v91, i32 %usch_hi, i32 %uscl_hi
  %v93 = and i32 %v82, 2
  %v94 = shl i32 %v93, 3
  %v95 = lshr i32 %v92, %v94
  %v96 = and i32 %v82, 1
  %v97 = mul i32 %v96, 6
  %v98 = lshr i32 %v95, %v97
  %v99 = and i32 %v98, 7
  %v100 = shl i32 %v99, 1
  %v101 = or i32 %v100, 1
  %v102 = lshr i32 %v98, 3
  %v103 = and i32 %v102, 7
  %v104 = shl i32 %v103, 1
  %v105 = or i32 %v104, 1
  %v106 = and i32 %v88, 255
  %v107 = and i32 %v90, 7
  %v108 = shl i32 %v107, 8
  %v109 = or i32 %v106, %v108
  %v110 = and i32 %v90, 8
  %v111 = icmp ne i32 %v110, 0
  %v112 = lshr i32 %v88, 8
  %v113 = and i32 %v112, 255
  %v114 = and i32 %v90, 112
  %v115 = shl i32 %v114, 4
  %v116 = or i32 %v113, %v115
  %v117 = and i32 %v90, 128
  %v118 = icmp ne i32 %v117, 0
  %v119 = lshr i32 %v88, 16
  %v120 = and i32 %v119, 255
  %v121 = and i32 %v90, 1792
  %v122 = or i32 %v120, %v121
  %v123 = and i32 %v90, 2048
  %v124 = icmp ne i32 %v123, 0
  %v125 = lshr i32 %v88, 24
  %v126 = lshr i32 %v90, 4
  %v127 = and i32 %v126, 1792
  %v128 = or i32 %v125, %v127
  %v129 = and i32 %v90, 32768
  %v130 = icmp ne i32 %v129, 0
  %v131 = zext i32 %v109 to i64
  %v132 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v131
  %v133 = load <2 x i32>, ptr addrspace(1) %v132, align 8
  %v134 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v133, i1 %v111)
  %v135 = zext i32 %v116 to i64
  %v136 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v135
  %v137 = load <2 x i32>, ptr addrspace(1) %v136, align 8
  %v138 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v137, i1 %v118)
  %v139 = zext i32 %v122 to i64
  %v140 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v139
  %v141 = load <2 x i32>, ptr addrspace(1) %v140, align 8
  %v142 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v141, i1 %v124)
  %v143 = zext i32 %v128 to i64
  %v144 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v143
  %v145 = load <2 x i32>, ptr addrspace(1) %v144, align 8
  %v146 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v145, i1 %v130)
  %v147 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v134, <2 x i32> %v138)
  %v148 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v142, <2 x i32> %v146)
  %v149 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v3, i1 true, <4 x i32> %v147, <8 x i32> zeroinitializer, i1 false)
  %v150 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v4, i1 true, <4 x i32> %v148, <8 x i32> zeroinitializer, i1 false)
  %v151 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu0_hi, <8 x i32> %v149, i32 %v101)
  %iu0_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v151, <8 x i32> %v150, i32 %v105)
  %v152 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v7, i1 true, <4 x i32> %v147, <8 x i32> zeroinitializer, i1 false)
  %v153 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v8, i1 true, <4 x i32> %v148, <8 x i32> zeroinitializer, i1 false)
  %v154 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu1_hi, <8 x i32> %v152, i32 %v101)
  %iu1_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v154, <8 x i32> %v153, i32 %v105)
  %ib_hi_n = add i32 %ib_hi, 1
  %ib_hi_c = icmp ult i32 %ib_hi_n, 8
  br i1 %ib_hi_c, label %sloop_hi, label %bloop_hi_end

bloop_hi_end:
  %bi_r_hi = mul i64 %bi64_hi, %B_tot64
  %v155 = add i64 %bi_r_hi, %t0_64
  %v156 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v155
  %v157 = load float, ptr addrspace(1) %v156, align 4
  %v158 = bitcast float %v157 to i32
  %v159 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v158)
  %v160 = bitcast i32 %v159 to float
  %v161 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v158)
  %v162 = bitcast i32 %v161 to float
  %v163 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v158)
  %v164 = bitcast i32 %v163 to float
  %v165 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v158)
  %v166 = bitcast i32 %v165 to float
  %v167 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v158)
  %v168 = bitcast i32 %v167 to float
  %v169 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v158)
  %v170 = bitcast i32 %v169 to float
  %v171 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v158)
  %v172 = bitcast i32 %v171 to float
  %v173 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v158)
  %v174 = bitcast i32 %v173 to float
  %v175 = extractelement <8 x i32> %ig0_hi_n, i32 0
  %v176 = sitofp i32 %v175 to float
  %v177 = fmul float %v160, %gd_hi
  %v178 = extractelement <8 x float> %fg0_hi, i32 0
  %v179 = call float @llvm.fma.f32(float %v177, float %v176, float %v178)
  %v180 = insertelement <8 x float> %fg0_hi, float %v179, i32 0
  %v181 = extractelement <8 x i32> %ig0_hi_n, i32 1
  %v182 = sitofp i32 %v181 to float
  %v183 = fmul float %v162, %gd_hi
  %v184 = extractelement <8 x float> %v180, i32 1
  %v185 = call float @llvm.fma.f32(float %v183, float %v182, float %v184)
  %v186 = insertelement <8 x float> %v180, float %v185, i32 1
  %v187 = extractelement <8 x i32> %ig0_hi_n, i32 2
  %v188 = sitofp i32 %v187 to float
  %v189 = fmul float %v164, %gd_hi
  %v190 = extractelement <8 x float> %v186, i32 2
  %v191 = call float @llvm.fma.f32(float %v189, float %v188, float %v190)
  %v192 = insertelement <8 x float> %v186, float %v191, i32 2
  %v193 = extractelement <8 x i32> %ig0_hi_n, i32 3
  %v194 = sitofp i32 %v193 to float
  %v195 = fmul float %v166, %gd_hi
  %v196 = extractelement <8 x float> %v192, i32 3
  %v197 = call float @llvm.fma.f32(float %v195, float %v194, float %v196)
  %v198 = insertelement <8 x float> %v192, float %v197, i32 3
  %v199 = extractelement <8 x i32> %ig0_hi_n, i32 4
  %v200 = sitofp i32 %v199 to float
  %v201 = fmul float %v168, %gd_hi
  %v202 = extractelement <8 x float> %v198, i32 4
  %v203 = call float @llvm.fma.f32(float %v201, float %v200, float %v202)
  %v204 = insertelement <8 x float> %v198, float %v203, i32 4
  %v205 = extractelement <8 x i32> %ig0_hi_n, i32 5
  %v206 = sitofp i32 %v205 to float
  %v207 = fmul float %v170, %gd_hi
  %v208 = extractelement <8 x float> %v204, i32 5
  %v209 = call float @llvm.fma.f32(float %v207, float %v206, float %v208)
  %v210 = insertelement <8 x float> %v204, float %v209, i32 5
  %v211 = extractelement <8 x i32> %ig0_hi_n, i32 6
  %v212 = sitofp i32 %v211 to float
  %v213 = fmul float %v172, %gd_hi
  %v214 = extractelement <8 x float> %v210, i32 6
  %v215 = call float @llvm.fma.f32(float %v213, float %v212, float %v214)
  %v216 = insertelement <8 x float> %v210, float %v215, i32 6
  %v217 = extractelement <8 x i32> %ig0_hi_n, i32 7
  %v218 = sitofp i32 %v217 to float
  %v219 = fmul float %v174, %gd_hi
  %v220 = extractelement <8 x float> %v216, i32 7
  %v221 = call float @llvm.fma.f32(float %v219, float %v218, float %v220)
  %v222 = insertelement <8 x float> %v216, float %v221, i32 7
  %fg0_hi_n = bitcast <8 x float> %v222 to <8 x float>
  %v223 = extractelement <8 x i32> %iu0_hi_n, i32 0
  %v224 = sitofp i32 %v223 to float
  %v225 = fmul float %v160, %ud_hi
  %v226 = extractelement <8 x float> %fu0_hi, i32 0
  %v227 = call float @llvm.fma.f32(float %v225, float %v224, float %v226)
  %v228 = insertelement <8 x float> %fu0_hi, float %v227, i32 0
  %v229 = extractelement <8 x i32> %iu0_hi_n, i32 1
  %v230 = sitofp i32 %v229 to float
  %v231 = fmul float %v162, %ud_hi
  %v232 = extractelement <8 x float> %v228, i32 1
  %v233 = call float @llvm.fma.f32(float %v231, float %v230, float %v232)
  %v234 = insertelement <8 x float> %v228, float %v233, i32 1
  %v235 = extractelement <8 x i32> %iu0_hi_n, i32 2
  %v236 = sitofp i32 %v235 to float
  %v237 = fmul float %v164, %ud_hi
  %v238 = extractelement <8 x float> %v234, i32 2
  %v239 = call float @llvm.fma.f32(float %v237, float %v236, float %v238)
  %v240 = insertelement <8 x float> %v234, float %v239, i32 2
  %v241 = extractelement <8 x i32> %iu0_hi_n, i32 3
  %v242 = sitofp i32 %v241 to float
  %v243 = fmul float %v166, %ud_hi
  %v244 = extractelement <8 x float> %v240, i32 3
  %v245 = call float @llvm.fma.f32(float %v243, float %v242, float %v244)
  %v246 = insertelement <8 x float> %v240, float %v245, i32 3
  %v247 = extractelement <8 x i32> %iu0_hi_n, i32 4
  %v248 = sitofp i32 %v247 to float
  %v249 = fmul float %v168, %ud_hi
  %v250 = extractelement <8 x float> %v246, i32 4
  %v251 = call float @llvm.fma.f32(float %v249, float %v248, float %v250)
  %v252 = insertelement <8 x float> %v246, float %v251, i32 4
  %v253 = extractelement <8 x i32> %iu0_hi_n, i32 5
  %v254 = sitofp i32 %v253 to float
  %v255 = fmul float %v170, %ud_hi
  %v256 = extractelement <8 x float> %v252, i32 5
  %v257 = call float @llvm.fma.f32(float %v255, float %v254, float %v256)
  %v258 = insertelement <8 x float> %v252, float %v257, i32 5
  %v259 = extractelement <8 x i32> %iu0_hi_n, i32 6
  %v260 = sitofp i32 %v259 to float
  %v261 = fmul float %v172, %ud_hi
  %v262 = extractelement <8 x float> %v258, i32 6
  %v263 = call float @llvm.fma.f32(float %v261, float %v260, float %v262)
  %v264 = insertelement <8 x float> %v258, float %v263, i32 6
  %v265 = extractelement <8 x i32> %iu0_hi_n, i32 7
  %v266 = sitofp i32 %v265 to float
  %v267 = fmul float %v174, %ud_hi
  %v268 = extractelement <8 x float> %v264, i32 7
  %v269 = call float @llvm.fma.f32(float %v267, float %v266, float %v268)
  %v270 = insertelement <8 x float> %v264, float %v269, i32 7
  %fu0_hi_n = bitcast <8 x float> %v270 to <8 x float>
  %v271 = add i64 %bi_r_hi, %t1_64
  %v272 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v271
  %v273 = load float, ptr addrspace(1) %v272, align 4
  %v274 = bitcast float %v273 to i32
  %v275 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v274)
  %v276 = bitcast i32 %v275 to float
  %v277 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v274)
  %v278 = bitcast i32 %v277 to float
  %v279 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v274)
  %v280 = bitcast i32 %v279 to float
  %v281 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v274)
  %v282 = bitcast i32 %v281 to float
  %v283 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v274)
  %v284 = bitcast i32 %v283 to float
  %v285 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v274)
  %v286 = bitcast i32 %v285 to float
  %v287 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v274)
  %v288 = bitcast i32 %v287 to float
  %v289 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v274)
  %v290 = bitcast i32 %v289 to float
  %v291 = extractelement <8 x i32> %ig1_hi_n, i32 0
  %v292 = sitofp i32 %v291 to float
  %v293 = fmul float %v276, %gd_hi
  %v294 = extractelement <8 x float> %fg1_hi, i32 0
  %v295 = call float @llvm.fma.f32(float %v293, float %v292, float %v294)
  %v296 = insertelement <8 x float> %fg1_hi, float %v295, i32 0
  %v297 = extractelement <8 x i32> %ig1_hi_n, i32 1
  %v298 = sitofp i32 %v297 to float
  %v299 = fmul float %v278, %gd_hi
  %v300 = extractelement <8 x float> %v296, i32 1
  %v301 = call float @llvm.fma.f32(float %v299, float %v298, float %v300)
  %v302 = insertelement <8 x float> %v296, float %v301, i32 1
  %v303 = extractelement <8 x i32> %ig1_hi_n, i32 2
  %v304 = sitofp i32 %v303 to float
  %v305 = fmul float %v280, %gd_hi
  %v306 = extractelement <8 x float> %v302, i32 2
  %v307 = call float @llvm.fma.f32(float %v305, float %v304, float %v306)
  %v308 = insertelement <8 x float> %v302, float %v307, i32 2
  %v309 = extractelement <8 x i32> %ig1_hi_n, i32 3
  %v310 = sitofp i32 %v309 to float
  %v311 = fmul float %v282, %gd_hi
  %v312 = extractelement <8 x float> %v308, i32 3
  %v313 = call float @llvm.fma.f32(float %v311, float %v310, float %v312)
  %v314 = insertelement <8 x float> %v308, float %v313, i32 3
  %v315 = extractelement <8 x i32> %ig1_hi_n, i32 4
  %v316 = sitofp i32 %v315 to float
  %v317 = fmul float %v284, %gd_hi
  %v318 = extractelement <8 x float> %v314, i32 4
  %v319 = call float @llvm.fma.f32(float %v317, float %v316, float %v318)
  %v320 = insertelement <8 x float> %v314, float %v319, i32 4
  %v321 = extractelement <8 x i32> %ig1_hi_n, i32 5
  %v322 = sitofp i32 %v321 to float
  %v323 = fmul float %v286, %gd_hi
  %v324 = extractelement <8 x float> %v320, i32 5
  %v325 = call float @llvm.fma.f32(float %v323, float %v322, float %v324)
  %v326 = insertelement <8 x float> %v320, float %v325, i32 5
  %v327 = extractelement <8 x i32> %ig1_hi_n, i32 6
  %v328 = sitofp i32 %v327 to float
  %v329 = fmul float %v288, %gd_hi
  %v330 = extractelement <8 x float> %v326, i32 6
  %v331 = call float @llvm.fma.f32(float %v329, float %v328, float %v330)
  %v332 = insertelement <8 x float> %v326, float %v331, i32 6
  %v333 = extractelement <8 x i32> %ig1_hi_n, i32 7
  %v334 = sitofp i32 %v333 to float
  %v335 = fmul float %v290, %gd_hi
  %v336 = extractelement <8 x float> %v332, i32 7
  %v337 = call float @llvm.fma.f32(float %v335, float %v334, float %v336)
  %v338 = insertelement <8 x float> %v332, float %v337, i32 7
  %fg1_hi_n = bitcast <8 x float> %v338 to <8 x float>
  %v339 = extractelement <8 x i32> %iu1_hi_n, i32 0
  %v340 = sitofp i32 %v339 to float
  %v341 = fmul float %v276, %ud_hi
  %v342 = extractelement <8 x float> %fu1_hi, i32 0
  %v343 = call float @llvm.fma.f32(float %v341, float %v340, float %v342)
  %v344 = insertelement <8 x float> %fu1_hi, float %v343, i32 0
  %v345 = extractelement <8 x i32> %iu1_hi_n, i32 1
  %v346 = sitofp i32 %v345 to float
  %v347 = fmul float %v278, %ud_hi
  %v348 = extractelement <8 x float> %v344, i32 1
  %v349 = call float @llvm.fma.f32(float %v347, float %v346, float %v348)
  %v350 = insertelement <8 x float> %v344, float %v349, i32 1
  %v351 = extractelement <8 x i32> %iu1_hi_n, i32 2
  %v352 = sitofp i32 %v351 to float
  %v353 = fmul float %v280, %ud_hi
  %v354 = extractelement <8 x float> %v350, i32 2
  %v355 = call float @llvm.fma.f32(float %v353, float %v352, float %v354)
  %v356 = insertelement <8 x float> %v350, float %v355, i32 2
  %v357 = extractelement <8 x i32> %iu1_hi_n, i32 3
  %v358 = sitofp i32 %v357 to float
  %v359 = fmul float %v282, %ud_hi
  %v360 = extractelement <8 x float> %v356, i32 3
  %v361 = call float @llvm.fma.f32(float %v359, float %v358, float %v360)
  %v362 = insertelement <8 x float> %v356, float %v361, i32 3
  %v363 = extractelement <8 x i32> %iu1_hi_n, i32 4
  %v364 = sitofp i32 %v363 to float
  %v365 = fmul float %v284, %ud_hi
  %v366 = extractelement <8 x float> %v362, i32 4
  %v367 = call float @llvm.fma.f32(float %v365, float %v364, float %v366)
  %v368 = insertelement <8 x float> %v362, float %v367, i32 4
  %v369 = extractelement <8 x i32> %iu1_hi_n, i32 5
  %v370 = sitofp i32 %v369 to float
  %v371 = fmul float %v286, %ud_hi
  %v372 = extractelement <8 x float> %v368, i32 5
  %v373 = call float @llvm.fma.f32(float %v371, float %v370, float %v372)
  %v374 = insertelement <8 x float> %v368, float %v373, i32 5
  %v375 = extractelement <8 x i32> %iu1_hi_n, i32 6
  %v376 = sitofp i32 %v375 to float
  %v377 = fmul float %v288, %ud_hi
  %v378 = extractelement <8 x float> %v374, i32 6
  %v379 = call float @llvm.fma.f32(float %v377, float %v376, float %v378)
  %v380 = insertelement <8 x float> %v374, float %v379, i32 6
  %v381 = extractelement <8 x i32> %iu1_hi_n, i32 7
  %v382 = sitofp i32 %v381 to float
  %v383 = fmul float %v290, %ud_hi
  %v384 = extractelement <8 x float> %v380, i32 7
  %v385 = call float @llvm.fma.f32(float %v383, float %v382, float %v384)
  %v386 = insertelement <8 x float> %v380, float %v385, i32 7
  %fu1_hi_n = bitcast <8 x float> %v386 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  br label %bloop_hi

store_hi:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()
  %v387 = extractelement <8 x float> %fg0_hi, i32 0
  %v388 = extractelement <8 x float> %fu0_hi, i32 0
  %v389 = call float @w12_swiglu_clamp_f32(float %v387, float %v388, float %clamp_lim)
  %v390 = call float @llvm.fabs.f32(float %v389)
  %v391 = bitcast float %v390 to i32
  %v392 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v391)
  %v393 = bitcast i32 %v392 to float
  %v394 = call float @llvm.maxnum.f32(float %v390, float %v393)
  %v395 = bitcast float %v394 to i32
  %v396 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v395)
  %v397 = bitcast i32 %v396 to float
  %v398 = call float @llvm.maxnum.f32(float %v394, float %v397)
  %v399 = bitcast float %v398 to i32
  %v400 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v399)
  %v401 = bitcast i32 %v400 to float
  %v402 = call float @llvm.maxnum.f32(float %v398, float %v401)
  %v403 = bitcast float %v402 to i32
  %v404 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v403)
  %v405 = bitcast i32 %v404 to float
  %v406 = call float @llvm.maxnum.f32(float %v402, float %v405)
  %v407 = add i32 %half, 0
  br i1 %is_c0, label %wmx_0_0_hi, label %wmx_n_0_0_hi
wmx_0_0_hi:
  %v408 = add i32 %w32, %v407
  %v409 = zext i32 %v408 to i64
  %v410 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v409
  store float %v406, ptr addrspace(3) %v410, align 4
  br label %wmx_n_0_0_hi
wmx_n_0_0_hi:
  %v411 = extractelement <8 x float> %fg0_hi, i32 1
  %v412 = extractelement <8 x float> %fu0_hi, i32 1
  %v413 = call float @w12_swiglu_clamp_f32(float %v411, float %v412, float %clamp_lim)
  %v414 = call float @llvm.fabs.f32(float %v413)
  %v415 = bitcast float %v414 to i32
  %v416 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v415)
  %v417 = bitcast i32 %v416 to float
  %v418 = call float @llvm.maxnum.f32(float %v414, float %v417)
  %v419 = bitcast float %v418 to i32
  %v420 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v419)
  %v421 = bitcast i32 %v420 to float
  %v422 = call float @llvm.maxnum.f32(float %v418, float %v421)
  %v423 = bitcast float %v422 to i32
  %v424 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v423)
  %v425 = bitcast i32 %v424 to float
  %v426 = call float @llvm.maxnum.f32(float %v422, float %v425)
  %v427 = bitcast float %v426 to i32
  %v428 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v427)
  %v429 = bitcast i32 %v428 to float
  %v430 = call float @llvm.maxnum.f32(float %v426, float %v429)
  %v431 = add i32 %half, 2
  br i1 %is_c0, label %wmx_0_1_hi, label %wmx_n_0_1_hi
wmx_0_1_hi:
  %v432 = add i32 %w32, %v431
  %v433 = zext i32 %v432 to i64
  %v434 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v433
  store float %v430, ptr addrspace(3) %v434, align 4
  br label %wmx_n_0_1_hi
wmx_n_0_1_hi:
  %v435 = extractelement <8 x float> %fg0_hi, i32 2
  %v436 = extractelement <8 x float> %fu0_hi, i32 2
  %v437 = call float @w12_swiglu_clamp_f32(float %v435, float %v436, float %clamp_lim)
  %v438 = call float @llvm.fabs.f32(float %v437)
  %v439 = bitcast float %v438 to i32
  %v440 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v439)
  %v441 = bitcast i32 %v440 to float
  %v442 = call float @llvm.maxnum.f32(float %v438, float %v441)
  %v443 = bitcast float %v442 to i32
  %v444 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v443)
  %v445 = bitcast i32 %v444 to float
  %v446 = call float @llvm.maxnum.f32(float %v442, float %v445)
  %v447 = bitcast float %v446 to i32
  %v448 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v447)
  %v449 = bitcast i32 %v448 to float
  %v450 = call float @llvm.maxnum.f32(float %v446, float %v449)
  %v451 = bitcast float %v450 to i32
  %v452 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v451)
  %v453 = bitcast i32 %v452 to float
  %v454 = call float @llvm.maxnum.f32(float %v450, float %v453)
  %v455 = add i32 %half, 4
  br i1 %is_c0, label %wmx_0_2_hi, label %wmx_n_0_2_hi
wmx_0_2_hi:
  %v456 = add i32 %w32, %v455
  %v457 = zext i32 %v456 to i64
  %v458 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v457
  store float %v454, ptr addrspace(3) %v458, align 4
  br label %wmx_n_0_2_hi
wmx_n_0_2_hi:
  %v459 = extractelement <8 x float> %fg0_hi, i32 3
  %v460 = extractelement <8 x float> %fu0_hi, i32 3
  %v461 = call float @w12_swiglu_clamp_f32(float %v459, float %v460, float %clamp_lim)
  %v462 = call float @llvm.fabs.f32(float %v461)
  %v463 = bitcast float %v462 to i32
  %v464 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v463)
  %v465 = bitcast i32 %v464 to float
  %v466 = call float @llvm.maxnum.f32(float %v462, float %v465)
  %v467 = bitcast float %v466 to i32
  %v468 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v467)
  %v469 = bitcast i32 %v468 to float
  %v470 = call float @llvm.maxnum.f32(float %v466, float %v469)
  %v471 = bitcast float %v470 to i32
  %v472 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v471)
  %v473 = bitcast i32 %v472 to float
  %v474 = call float @llvm.maxnum.f32(float %v470, float %v473)
  %v475 = bitcast float %v474 to i32
  %v476 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v475)
  %v477 = bitcast i32 %v476 to float
  %v478 = call float @llvm.maxnum.f32(float %v474, float %v477)
  %v479 = add i32 %half, 6
  br i1 %is_c0, label %wmx_0_3_hi, label %wmx_n_0_3_hi
wmx_0_3_hi:
  %v480 = add i32 %w32, %v479
  %v481 = zext i32 %v480 to i64
  %v482 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v481
  store float %v478, ptr addrspace(3) %v482, align 4
  br label %wmx_n_0_3_hi
wmx_n_0_3_hi:
  %v483 = extractelement <8 x float> %fg0_hi, i32 4
  %v484 = extractelement <8 x float> %fu0_hi, i32 4
  %v485 = call float @w12_swiglu_clamp_f32(float %v483, float %v484, float %clamp_lim)
  %v486 = call float @llvm.fabs.f32(float %v485)
  %v487 = bitcast float %v486 to i32
  %v488 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v487)
  %v489 = bitcast i32 %v488 to float
  %v490 = call float @llvm.maxnum.f32(float %v486, float %v489)
  %v491 = bitcast float %v490 to i32
  %v492 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v491)
  %v493 = bitcast i32 %v492 to float
  %v494 = call float @llvm.maxnum.f32(float %v490, float %v493)
  %v495 = bitcast float %v494 to i32
  %v496 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v495)
  %v497 = bitcast i32 %v496 to float
  %v498 = call float @llvm.maxnum.f32(float %v494, float %v497)
  %v499 = bitcast float %v498 to i32
  %v500 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v499)
  %v501 = bitcast i32 %v500 to float
  %v502 = call float @llvm.maxnum.f32(float %v498, float %v501)
  %v503 = add i32 %half, 8
  br i1 %is_c0, label %wmx_0_4_hi, label %wmx_n_0_4_hi
wmx_0_4_hi:
  %v504 = add i32 %w32, %v503
  %v505 = zext i32 %v504 to i64
  %v506 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v505
  store float %v502, ptr addrspace(3) %v506, align 4
  br label %wmx_n_0_4_hi
wmx_n_0_4_hi:
  %v507 = extractelement <8 x float> %fg0_hi, i32 5
  %v508 = extractelement <8 x float> %fu0_hi, i32 5
  %v509 = call float @w12_swiglu_clamp_f32(float %v507, float %v508, float %clamp_lim)
  %v510 = call float @llvm.fabs.f32(float %v509)
  %v511 = bitcast float %v510 to i32
  %v512 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v511)
  %v513 = bitcast i32 %v512 to float
  %v514 = call float @llvm.maxnum.f32(float %v510, float %v513)
  %v515 = bitcast float %v514 to i32
  %v516 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v515)
  %v517 = bitcast i32 %v516 to float
  %v518 = call float @llvm.maxnum.f32(float %v514, float %v517)
  %v519 = bitcast float %v518 to i32
  %v520 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v519)
  %v521 = bitcast i32 %v520 to float
  %v522 = call float @llvm.maxnum.f32(float %v518, float %v521)
  %v523 = bitcast float %v522 to i32
  %v524 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v523)
  %v525 = bitcast i32 %v524 to float
  %v526 = call float @llvm.maxnum.f32(float %v522, float %v525)
  %v527 = add i32 %half, 10
  br i1 %is_c0, label %wmx_0_5_hi, label %wmx_n_0_5_hi
wmx_0_5_hi:
  %v528 = add i32 %w32, %v527
  %v529 = zext i32 %v528 to i64
  %v530 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v529
  store float %v526, ptr addrspace(3) %v530, align 4
  br label %wmx_n_0_5_hi
wmx_n_0_5_hi:
  %v531 = extractelement <8 x float> %fg0_hi, i32 6
  %v532 = extractelement <8 x float> %fu0_hi, i32 6
  %v533 = call float @w12_swiglu_clamp_f32(float %v531, float %v532, float %clamp_lim)
  %v534 = call float @llvm.fabs.f32(float %v533)
  %v535 = bitcast float %v534 to i32
  %v536 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v535)
  %v537 = bitcast i32 %v536 to float
  %v538 = call float @llvm.maxnum.f32(float %v534, float %v537)
  %v539 = bitcast float %v538 to i32
  %v540 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v539)
  %v541 = bitcast i32 %v540 to float
  %v542 = call float @llvm.maxnum.f32(float %v538, float %v541)
  %v543 = bitcast float %v542 to i32
  %v544 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v543)
  %v545 = bitcast i32 %v544 to float
  %v546 = call float @llvm.maxnum.f32(float %v542, float %v545)
  %v547 = bitcast float %v546 to i32
  %v548 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v547)
  %v549 = bitcast i32 %v548 to float
  %v550 = call float @llvm.maxnum.f32(float %v546, float %v549)
  %v551 = add i32 %half, 12
  br i1 %is_c0, label %wmx_0_6_hi, label %wmx_n_0_6_hi
wmx_0_6_hi:
  %v552 = add i32 %w32, %v551
  %v553 = zext i32 %v552 to i64
  %v554 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v553
  store float %v550, ptr addrspace(3) %v554, align 4
  br label %wmx_n_0_6_hi
wmx_n_0_6_hi:
  %v555 = extractelement <8 x float> %fg0_hi, i32 7
  %v556 = extractelement <8 x float> %fu0_hi, i32 7
  %v557 = call float @w12_swiglu_clamp_f32(float %v555, float %v556, float %clamp_lim)
  %v558 = call float @llvm.fabs.f32(float %v557)
  %v559 = bitcast float %v558 to i32
  %v560 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v559)
  %v561 = bitcast i32 %v560 to float
  %v562 = call float @llvm.maxnum.f32(float %v558, float %v561)
  %v563 = bitcast float %v562 to i32
  %v564 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v563)
  %v565 = bitcast i32 %v564 to float
  %v566 = call float @llvm.maxnum.f32(float %v562, float %v565)
  %v567 = bitcast float %v566 to i32
  %v568 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v567)
  %v569 = bitcast i32 %v568 to float
  %v570 = call float @llvm.maxnum.f32(float %v566, float %v569)
  %v571 = bitcast float %v570 to i32
  %v572 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v571)
  %v573 = bitcast i32 %v572 to float
  %v574 = call float @llvm.maxnum.f32(float %v570, float %v573)
  %v575 = add i32 %half, 14
  br i1 %is_c0, label %wmx_0_7_hi, label %wmx_n_0_7_hi
wmx_0_7_hi:
  %v576 = add i32 %w32, %v575
  %v577 = zext i32 %v576 to i64
  %v578 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v577
  store float %v574, ptr addrspace(3) %v578, align 4
  br label %wmx_n_0_7_hi
wmx_n_0_7_hi:
  %v579 = extractelement <8 x float> %fg1_hi, i32 0
  %v580 = extractelement <8 x float> %fu1_hi, i32 0
  %v581 = call float @w12_swiglu_clamp_f32(float %v579, float %v580, float %clamp_lim)
  %v582 = call float @llvm.fabs.f32(float %v581)
  %v583 = bitcast float %v582 to i32
  %v584 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v583)
  %v585 = bitcast i32 %v584 to float
  %v586 = call float @llvm.maxnum.f32(float %v582, float %v585)
  %v587 = bitcast float %v586 to i32
  %v588 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v587)
  %v589 = bitcast i32 %v588 to float
  %v590 = call float @llvm.maxnum.f32(float %v586, float %v589)
  %v591 = bitcast float %v590 to i32
  %v592 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v591)
  %v593 = bitcast i32 %v592 to float
  %v594 = call float @llvm.maxnum.f32(float %v590, float %v593)
  %v595 = bitcast float %v594 to i32
  %v596 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v595)
  %v597 = bitcast i32 %v596 to float
  %v598 = call float @llvm.maxnum.f32(float %v594, float %v597)
  %v599 = add i32 %half, 16
  br i1 %is_c0, label %wmx_1_0_hi, label %wmx_n_1_0_hi
wmx_1_0_hi:
  %v600 = add i32 %w32, %v599
  %v601 = zext i32 %v600 to i64
  %v602 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v601
  store float %v598, ptr addrspace(3) %v602, align 4
  br label %wmx_n_1_0_hi
wmx_n_1_0_hi:
  %v603 = extractelement <8 x float> %fg1_hi, i32 1
  %v604 = extractelement <8 x float> %fu1_hi, i32 1
  %v605 = call float @w12_swiglu_clamp_f32(float %v603, float %v604, float %clamp_lim)
  %v606 = call float @llvm.fabs.f32(float %v605)
  %v607 = bitcast float %v606 to i32
  %v608 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v607)
  %v609 = bitcast i32 %v608 to float
  %v610 = call float @llvm.maxnum.f32(float %v606, float %v609)
  %v611 = bitcast float %v610 to i32
  %v612 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v611)
  %v613 = bitcast i32 %v612 to float
  %v614 = call float @llvm.maxnum.f32(float %v610, float %v613)
  %v615 = bitcast float %v614 to i32
  %v616 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v615)
  %v617 = bitcast i32 %v616 to float
  %v618 = call float @llvm.maxnum.f32(float %v614, float %v617)
  %v619 = bitcast float %v618 to i32
  %v620 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v619)
  %v621 = bitcast i32 %v620 to float
  %v622 = call float @llvm.maxnum.f32(float %v618, float %v621)
  %v623 = add i32 %half, 18
  br i1 %is_c0, label %wmx_1_1_hi, label %wmx_n_1_1_hi
wmx_1_1_hi:
  %v624 = add i32 %w32, %v623
  %v625 = zext i32 %v624 to i64
  %v626 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v625
  store float %v622, ptr addrspace(3) %v626, align 4
  br label %wmx_n_1_1_hi
wmx_n_1_1_hi:
  %v627 = extractelement <8 x float> %fg1_hi, i32 2
  %v628 = extractelement <8 x float> %fu1_hi, i32 2
  %v629 = call float @w12_swiglu_clamp_f32(float %v627, float %v628, float %clamp_lim)
  %v630 = call float @llvm.fabs.f32(float %v629)
  %v631 = bitcast float %v630 to i32
  %v632 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v631)
  %v633 = bitcast i32 %v632 to float
  %v634 = call float @llvm.maxnum.f32(float %v630, float %v633)
  %v635 = bitcast float %v634 to i32
  %v636 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v635)
  %v637 = bitcast i32 %v636 to float
  %v638 = call float @llvm.maxnum.f32(float %v634, float %v637)
  %v639 = bitcast float %v638 to i32
  %v640 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v639)
  %v641 = bitcast i32 %v640 to float
  %v642 = call float @llvm.maxnum.f32(float %v638, float %v641)
  %v643 = bitcast float %v642 to i32
  %v644 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v643)
  %v645 = bitcast i32 %v644 to float
  %v646 = call float @llvm.maxnum.f32(float %v642, float %v645)
  %v647 = add i32 %half, 20
  br i1 %is_c0, label %wmx_1_2_hi, label %wmx_n_1_2_hi
wmx_1_2_hi:
  %v648 = add i32 %w32, %v647
  %v649 = zext i32 %v648 to i64
  %v650 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v649
  store float %v646, ptr addrspace(3) %v650, align 4
  br label %wmx_n_1_2_hi
wmx_n_1_2_hi:
  %v651 = extractelement <8 x float> %fg1_hi, i32 3
  %v652 = extractelement <8 x float> %fu1_hi, i32 3
  %v653 = call float @w12_swiglu_clamp_f32(float %v651, float %v652, float %clamp_lim)
  %v654 = call float @llvm.fabs.f32(float %v653)
  %v655 = bitcast float %v654 to i32
  %v656 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v655)
  %v657 = bitcast i32 %v656 to float
  %v658 = call float @llvm.maxnum.f32(float %v654, float %v657)
  %v659 = bitcast float %v658 to i32
  %v660 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v659)
  %v661 = bitcast i32 %v660 to float
  %v662 = call float @llvm.maxnum.f32(float %v658, float %v661)
  %v663 = bitcast float %v662 to i32
  %v664 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v663)
  %v665 = bitcast i32 %v664 to float
  %v666 = call float @llvm.maxnum.f32(float %v662, float %v665)
  %v667 = bitcast float %v666 to i32
  %v668 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v667)
  %v669 = bitcast i32 %v668 to float
  %v670 = call float @llvm.maxnum.f32(float %v666, float %v669)
  %v671 = add i32 %half, 22
  br i1 %is_c0, label %wmx_1_3_hi, label %wmx_n_1_3_hi
wmx_1_3_hi:
  %v672 = add i32 %w32, %v671
  %v673 = zext i32 %v672 to i64
  %v674 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v673
  store float %v670, ptr addrspace(3) %v674, align 4
  br label %wmx_n_1_3_hi
wmx_n_1_3_hi:
  %v675 = extractelement <8 x float> %fg1_hi, i32 4
  %v676 = extractelement <8 x float> %fu1_hi, i32 4
  %v677 = call float @w12_swiglu_clamp_f32(float %v675, float %v676, float %clamp_lim)
  %v678 = call float @llvm.fabs.f32(float %v677)
  %v679 = bitcast float %v678 to i32
  %v680 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v679)
  %v681 = bitcast i32 %v680 to float
  %v682 = call float @llvm.maxnum.f32(float %v678, float %v681)
  %v683 = bitcast float %v682 to i32
  %v684 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v683)
  %v685 = bitcast i32 %v684 to float
  %v686 = call float @llvm.maxnum.f32(float %v682, float %v685)
  %v687 = bitcast float %v686 to i32
  %v688 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v687)
  %v689 = bitcast i32 %v688 to float
  %v690 = call float @llvm.maxnum.f32(float %v686, float %v689)
  %v691 = bitcast float %v690 to i32
  %v692 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v691)
  %v693 = bitcast i32 %v692 to float
  %v694 = call float @llvm.maxnum.f32(float %v690, float %v693)
  %v695 = add i32 %half, 24
  br i1 %is_c0, label %wmx_1_4_hi, label %wmx_n_1_4_hi
wmx_1_4_hi:
  %v696 = add i32 %w32, %v695
  %v697 = zext i32 %v696 to i64
  %v698 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v697
  store float %v694, ptr addrspace(3) %v698, align 4
  br label %wmx_n_1_4_hi
wmx_n_1_4_hi:
  %v699 = extractelement <8 x float> %fg1_hi, i32 5
  %v700 = extractelement <8 x float> %fu1_hi, i32 5
  %v701 = call float @w12_swiglu_clamp_f32(float %v699, float %v700, float %clamp_lim)
  %v702 = call float @llvm.fabs.f32(float %v701)
  %v703 = bitcast float %v702 to i32
  %v704 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v703)
  %v705 = bitcast i32 %v704 to float
  %v706 = call float @llvm.maxnum.f32(float %v702, float %v705)
  %v707 = bitcast float %v706 to i32
  %v708 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v707)
  %v709 = bitcast i32 %v708 to float
  %v710 = call float @llvm.maxnum.f32(float %v706, float %v709)
  %v711 = bitcast float %v710 to i32
  %v712 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v711)
  %v713 = bitcast i32 %v712 to float
  %v714 = call float @llvm.maxnum.f32(float %v710, float %v713)
  %v715 = bitcast float %v714 to i32
  %v716 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v715)
  %v717 = bitcast i32 %v716 to float
  %v718 = call float @llvm.maxnum.f32(float %v714, float %v717)
  %v719 = add i32 %half, 26
  br i1 %is_c0, label %wmx_1_5_hi, label %wmx_n_1_5_hi
wmx_1_5_hi:
  %v720 = add i32 %w32, %v719
  %v721 = zext i32 %v720 to i64
  %v722 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v721
  store float %v718, ptr addrspace(3) %v722, align 4
  br label %wmx_n_1_5_hi
wmx_n_1_5_hi:
  %v723 = extractelement <8 x float> %fg1_hi, i32 6
  %v724 = extractelement <8 x float> %fu1_hi, i32 6
  %v725 = call float @w12_swiglu_clamp_f32(float %v723, float %v724, float %clamp_lim)
  %v726 = call float @llvm.fabs.f32(float %v725)
  %v727 = bitcast float %v726 to i32
  %v728 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v727)
  %v729 = bitcast i32 %v728 to float
  %v730 = call float @llvm.maxnum.f32(float %v726, float %v729)
  %v731 = bitcast float %v730 to i32
  %v732 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v731)
  %v733 = bitcast i32 %v732 to float
  %v734 = call float @llvm.maxnum.f32(float %v730, float %v733)
  %v735 = bitcast float %v734 to i32
  %v736 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v735)
  %v737 = bitcast i32 %v736 to float
  %v738 = call float @llvm.maxnum.f32(float %v734, float %v737)
  %v739 = bitcast float %v738 to i32
  %v740 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v739)
  %v741 = bitcast i32 %v740 to float
  %v742 = call float @llvm.maxnum.f32(float %v738, float %v741)
  %v743 = add i32 %half, 28
  br i1 %is_c0, label %wmx_1_6_hi, label %wmx_n_1_6_hi
wmx_1_6_hi:
  %v744 = add i32 %w32, %v743
  %v745 = zext i32 %v744 to i64
  %v746 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v745
  store float %v742, ptr addrspace(3) %v746, align 4
  br label %wmx_n_1_6_hi
wmx_n_1_6_hi:
  %v747 = extractelement <8 x float> %fg1_hi, i32 7
  %v748 = extractelement <8 x float> %fu1_hi, i32 7
  %v749 = call float @w12_swiglu_clamp_f32(float %v747, float %v748, float %clamp_lim)
  %v750 = call float @llvm.fabs.f32(float %v749)
  %v751 = bitcast float %v750 to i32
  %v752 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v751)
  %v753 = bitcast i32 %v752 to float
  %v754 = call float @llvm.maxnum.f32(float %v750, float %v753)
  %v755 = bitcast float %v754 to i32
  %v756 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v755)
  %v757 = bitcast i32 %v756 to float
  %v758 = call float @llvm.maxnum.f32(float %v754, float %v757)
  %v759 = bitcast float %v758 to i32
  %v760 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v759)
  %v761 = bitcast i32 %v760 to float
  %v762 = call float @llvm.maxnum.f32(float %v758, float %v761)
  %v763 = bitcast float %v762 to i32
  %v764 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v763)
  %v765 = bitcast i32 %v764 to float
  %v766 = call float @llvm.maxnum.f32(float %v762, float %v765)
  %v767 = add i32 %half, 30
  br i1 %is_c0, label %wmx_1_7_hi, label %wmx_n_1_7_hi
wmx_1_7_hi:
  %v768 = add i32 %w32, %v767
  %v769 = zext i32 %v768 to i64
  %v770 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v769
  store float %v766, ptr addrspace(3) %v770, align 4
  br label %wmx_n_1_7_hi
wmx_n_1_7_hi:
  call void @llvm.amdgcn.s.barrier()
  %ok_0_0_hi = icmp ult i32 %v407, %B
  br i1 %ok_0_0_hi, label %st_0_0_hi, label %nx_0_0_hi
st_0_0_hi:
  %v771 = zext i32 %v407 to i64
  %v772 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v771
  %v773 = load float, ptr addrspace(3) %v772, align 4
  %v774 = add i64 %v771, 32
  %v775 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v774
  %v776 = load float, ptr addrspace(3) %v775, align 4
  %v777 = call float @llvm.maxnum.f32(float %v773, float %v776)
  %v778 = add i64 %v771, 64
  %v779 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v778
  %v780 = load float, ptr addrspace(3) %v779, align 4
  %v781 = call float @llvm.maxnum.f32(float %v777, float %v780)
  %v782 = add i64 %v771, 96
  %v783 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v782
  %v784 = load float, ptr addrspace(3) %v783, align 4
  %v785 = call float @llvm.maxnum.f32(float %v781, float %v784)
  %v786 = fdiv float %v785, 127.0
  %v787 = fcmp ogt float %v785, 0.0
  %v788 = fdiv float 127.0, %v785
  %v789 = select i1 %v787, float %v788, float 0.0
  %v790 = fmul float %v389, %v789
  %v791 = call float @llvm.rint.f32(float %v790)
  %v792 = call float @llvm.maxnum.f32(float %v791, float -127.0)
  %v793 = call float @llvm.minnum.f32(float %v792, float 127.0)
  %v794 = fptosi float %v793 to i8
  br i1 %row_ok, label %sq_0_0_hi, label %scchk_0_0_hi
sq_0_0_hi:
  %v795 = mul i64 %v771, %M64
  %v796 = add i64 %v795, %row64
  %v797 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v796
  store i8 %v794, ptr addrspace(1) %v797, align 1
  br label %scchk_0_0_hi
scchk_0_0_hi:
  br i1 %is_w0c0, label %sm_0_0_hi, label %nx_0_0_hi
sm_0_0_hi:
  %v798 = add i64 %m64_sc_off, %v771
  %v799 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v798
  store float %v786, ptr addrspace(1) %v799, align 4
  br label %nx_0_0_hi
nx_0_0_hi:
  %ok_0_1_hi = icmp ult i32 %v431, %B
  br i1 %ok_0_1_hi, label %st_0_1_hi, label %nx_0_1_hi
st_0_1_hi:
  %v800 = zext i32 %v431 to i64
  %v801 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v800
  %v802 = load float, ptr addrspace(3) %v801, align 4
  %v803 = add i64 %v800, 32
  %v804 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v803
  %v805 = load float, ptr addrspace(3) %v804, align 4
  %v806 = call float @llvm.maxnum.f32(float %v802, float %v805)
  %v807 = add i64 %v800, 64
  %v808 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v807
  %v809 = load float, ptr addrspace(3) %v808, align 4
  %v810 = call float @llvm.maxnum.f32(float %v806, float %v809)
  %v811 = add i64 %v800, 96
  %v812 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v811
  %v813 = load float, ptr addrspace(3) %v812, align 4
  %v814 = call float @llvm.maxnum.f32(float %v810, float %v813)
  %v815 = fdiv float %v814, 127.0
  %v816 = fcmp ogt float %v814, 0.0
  %v817 = fdiv float 127.0, %v814
  %v818 = select i1 %v816, float %v817, float 0.0
  %v819 = fmul float %v413, %v818
  %v820 = call float @llvm.rint.f32(float %v819)
  %v821 = call float @llvm.maxnum.f32(float %v820, float -127.0)
  %v822 = call float @llvm.minnum.f32(float %v821, float 127.0)
  %v823 = fptosi float %v822 to i8
  br i1 %row_ok, label %sq_0_1_hi, label %scchk_0_1_hi
sq_0_1_hi:
  %v824 = mul i64 %v800, %M64
  %v825 = add i64 %v824, %row64
  %v826 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v825
  store i8 %v823, ptr addrspace(1) %v826, align 1
  br label %scchk_0_1_hi
scchk_0_1_hi:
  br i1 %is_w0c0, label %sm_0_1_hi, label %nx_0_1_hi
sm_0_1_hi:
  %v827 = add i64 %m64_sc_off, %v800
  %v828 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v827
  store float %v815, ptr addrspace(1) %v828, align 4
  br label %nx_0_1_hi
nx_0_1_hi:
  %ok_0_2_hi = icmp ult i32 %v455, %B
  br i1 %ok_0_2_hi, label %st_0_2_hi, label %nx_0_2_hi
st_0_2_hi:
  %v829 = zext i32 %v455 to i64
  %v830 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v829
  %v831 = load float, ptr addrspace(3) %v830, align 4
  %v832 = add i64 %v829, 32
  %v833 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v832
  %v834 = load float, ptr addrspace(3) %v833, align 4
  %v835 = call float @llvm.maxnum.f32(float %v831, float %v834)
  %v836 = add i64 %v829, 64
  %v837 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v836
  %v838 = load float, ptr addrspace(3) %v837, align 4
  %v839 = call float @llvm.maxnum.f32(float %v835, float %v838)
  %v840 = add i64 %v829, 96
  %v841 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v840
  %v842 = load float, ptr addrspace(3) %v841, align 4
  %v843 = call float @llvm.maxnum.f32(float %v839, float %v842)
  %v844 = fdiv float %v843, 127.0
  %v845 = fcmp ogt float %v843, 0.0
  %v846 = fdiv float 127.0, %v843
  %v847 = select i1 %v845, float %v846, float 0.0
  %v848 = fmul float %v437, %v847
  %v849 = call float @llvm.rint.f32(float %v848)
  %v850 = call float @llvm.maxnum.f32(float %v849, float -127.0)
  %v851 = call float @llvm.minnum.f32(float %v850, float 127.0)
  %v852 = fptosi float %v851 to i8
  br i1 %row_ok, label %sq_0_2_hi, label %scchk_0_2_hi
sq_0_2_hi:
  %v853 = mul i64 %v829, %M64
  %v854 = add i64 %v853, %row64
  %v855 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v854
  store i8 %v852, ptr addrspace(1) %v855, align 1
  br label %scchk_0_2_hi
scchk_0_2_hi:
  br i1 %is_w0c0, label %sm_0_2_hi, label %nx_0_2_hi
sm_0_2_hi:
  %v856 = add i64 %m64_sc_off, %v829
  %v857 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v856
  store float %v844, ptr addrspace(1) %v857, align 4
  br label %nx_0_2_hi
nx_0_2_hi:
  %ok_0_3_hi = icmp ult i32 %v479, %B
  br i1 %ok_0_3_hi, label %st_0_3_hi, label %nx_0_3_hi
st_0_3_hi:
  %v858 = zext i32 %v479 to i64
  %v859 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v858
  %v860 = load float, ptr addrspace(3) %v859, align 4
  %v861 = add i64 %v858, 32
  %v862 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v861
  %v863 = load float, ptr addrspace(3) %v862, align 4
  %v864 = call float @llvm.maxnum.f32(float %v860, float %v863)
  %v865 = add i64 %v858, 64
  %v866 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v865
  %v867 = load float, ptr addrspace(3) %v866, align 4
  %v868 = call float @llvm.maxnum.f32(float %v864, float %v867)
  %v869 = add i64 %v858, 96
  %v870 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v869
  %v871 = load float, ptr addrspace(3) %v870, align 4
  %v872 = call float @llvm.maxnum.f32(float %v868, float %v871)
  %v873 = fdiv float %v872, 127.0
  %v874 = fcmp ogt float %v872, 0.0
  %v875 = fdiv float 127.0, %v872
  %v876 = select i1 %v874, float %v875, float 0.0
  %v877 = fmul float %v461, %v876
  %v878 = call float @llvm.rint.f32(float %v877)
  %v879 = call float @llvm.maxnum.f32(float %v878, float -127.0)
  %v880 = call float @llvm.minnum.f32(float %v879, float 127.0)
  %v881 = fptosi float %v880 to i8
  br i1 %row_ok, label %sq_0_3_hi, label %scchk_0_3_hi
sq_0_3_hi:
  %v882 = mul i64 %v858, %M64
  %v883 = add i64 %v882, %row64
  %v884 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v883
  store i8 %v881, ptr addrspace(1) %v884, align 1
  br label %scchk_0_3_hi
scchk_0_3_hi:
  br i1 %is_w0c0, label %sm_0_3_hi, label %nx_0_3_hi
sm_0_3_hi:
  %v885 = add i64 %m64_sc_off, %v858
  %v886 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v885
  store float %v873, ptr addrspace(1) %v886, align 4
  br label %nx_0_3_hi
nx_0_3_hi:
  %ok_0_4_hi = icmp ult i32 %v503, %B
  br i1 %ok_0_4_hi, label %st_0_4_hi, label %nx_0_4_hi
st_0_4_hi:
  %v887 = zext i32 %v503 to i64
  %v888 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v887
  %v889 = load float, ptr addrspace(3) %v888, align 4
  %v890 = add i64 %v887, 32
  %v891 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v890
  %v892 = load float, ptr addrspace(3) %v891, align 4
  %v893 = call float @llvm.maxnum.f32(float %v889, float %v892)
  %v894 = add i64 %v887, 64
  %v895 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v894
  %v896 = load float, ptr addrspace(3) %v895, align 4
  %v897 = call float @llvm.maxnum.f32(float %v893, float %v896)
  %v898 = add i64 %v887, 96
  %v899 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v898
  %v900 = load float, ptr addrspace(3) %v899, align 4
  %v901 = call float @llvm.maxnum.f32(float %v897, float %v900)
  %v902 = fdiv float %v901, 127.0
  %v903 = fcmp ogt float %v901, 0.0
  %v904 = fdiv float 127.0, %v901
  %v905 = select i1 %v903, float %v904, float 0.0
  %v906 = fmul float %v485, %v905
  %v907 = call float @llvm.rint.f32(float %v906)
  %v908 = call float @llvm.maxnum.f32(float %v907, float -127.0)
  %v909 = call float @llvm.minnum.f32(float %v908, float 127.0)
  %v910 = fptosi float %v909 to i8
  br i1 %row_ok, label %sq_0_4_hi, label %scchk_0_4_hi
sq_0_4_hi:
  %v911 = mul i64 %v887, %M64
  %v912 = add i64 %v911, %row64
  %v913 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v912
  store i8 %v910, ptr addrspace(1) %v913, align 1
  br label %scchk_0_4_hi
scchk_0_4_hi:
  br i1 %is_w0c0, label %sm_0_4_hi, label %nx_0_4_hi
sm_0_4_hi:
  %v914 = add i64 %m64_sc_off, %v887
  %v915 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v914
  store float %v902, ptr addrspace(1) %v915, align 4
  br label %nx_0_4_hi
nx_0_4_hi:
  %ok_0_5_hi = icmp ult i32 %v527, %B
  br i1 %ok_0_5_hi, label %st_0_5_hi, label %nx_0_5_hi
st_0_5_hi:
  %v916 = zext i32 %v527 to i64
  %v917 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v916
  %v918 = load float, ptr addrspace(3) %v917, align 4
  %v919 = add i64 %v916, 32
  %v920 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v919
  %v921 = load float, ptr addrspace(3) %v920, align 4
  %v922 = call float @llvm.maxnum.f32(float %v918, float %v921)
  %v923 = add i64 %v916, 64
  %v924 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v923
  %v925 = load float, ptr addrspace(3) %v924, align 4
  %v926 = call float @llvm.maxnum.f32(float %v922, float %v925)
  %v927 = add i64 %v916, 96
  %v928 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v927
  %v929 = load float, ptr addrspace(3) %v928, align 4
  %v930 = call float @llvm.maxnum.f32(float %v926, float %v929)
  %v931 = fdiv float %v930, 127.0
  %v932 = fcmp ogt float %v930, 0.0
  %v933 = fdiv float 127.0, %v930
  %v934 = select i1 %v932, float %v933, float 0.0
  %v935 = fmul float %v509, %v934
  %v936 = call float @llvm.rint.f32(float %v935)
  %v937 = call float @llvm.maxnum.f32(float %v936, float -127.0)
  %v938 = call float @llvm.minnum.f32(float %v937, float 127.0)
  %v939 = fptosi float %v938 to i8
  br i1 %row_ok, label %sq_0_5_hi, label %scchk_0_5_hi
sq_0_5_hi:
  %v940 = mul i64 %v916, %M64
  %v941 = add i64 %v940, %row64
  %v942 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v941
  store i8 %v939, ptr addrspace(1) %v942, align 1
  br label %scchk_0_5_hi
scchk_0_5_hi:
  br i1 %is_w0c0, label %sm_0_5_hi, label %nx_0_5_hi
sm_0_5_hi:
  %v943 = add i64 %m64_sc_off, %v916
  %v944 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v943
  store float %v931, ptr addrspace(1) %v944, align 4
  br label %nx_0_5_hi
nx_0_5_hi:
  %ok_0_6_hi = icmp ult i32 %v551, %B
  br i1 %ok_0_6_hi, label %st_0_6_hi, label %nx_0_6_hi
st_0_6_hi:
  %v945 = zext i32 %v551 to i64
  %v946 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v945
  %v947 = load float, ptr addrspace(3) %v946, align 4
  %v948 = add i64 %v945, 32
  %v949 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v948
  %v950 = load float, ptr addrspace(3) %v949, align 4
  %v951 = call float @llvm.maxnum.f32(float %v947, float %v950)
  %v952 = add i64 %v945, 64
  %v953 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v952
  %v954 = load float, ptr addrspace(3) %v953, align 4
  %v955 = call float @llvm.maxnum.f32(float %v951, float %v954)
  %v956 = add i64 %v945, 96
  %v957 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v956
  %v958 = load float, ptr addrspace(3) %v957, align 4
  %v959 = call float @llvm.maxnum.f32(float %v955, float %v958)
  %v960 = fdiv float %v959, 127.0
  %v961 = fcmp ogt float %v959, 0.0
  %v962 = fdiv float 127.0, %v959
  %v963 = select i1 %v961, float %v962, float 0.0
  %v964 = fmul float %v533, %v963
  %v965 = call float @llvm.rint.f32(float %v964)
  %v966 = call float @llvm.maxnum.f32(float %v965, float -127.0)
  %v967 = call float @llvm.minnum.f32(float %v966, float 127.0)
  %v968 = fptosi float %v967 to i8
  br i1 %row_ok, label %sq_0_6_hi, label %scchk_0_6_hi
sq_0_6_hi:
  %v969 = mul i64 %v945, %M64
  %v970 = add i64 %v969, %row64
  %v971 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v970
  store i8 %v968, ptr addrspace(1) %v971, align 1
  br label %scchk_0_6_hi
scchk_0_6_hi:
  br i1 %is_w0c0, label %sm_0_6_hi, label %nx_0_6_hi
sm_0_6_hi:
  %v972 = add i64 %m64_sc_off, %v945
  %v973 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v972
  store float %v960, ptr addrspace(1) %v973, align 4
  br label %nx_0_6_hi
nx_0_6_hi:
  %ok_0_7_hi = icmp ult i32 %v575, %B
  br i1 %ok_0_7_hi, label %st_0_7_hi, label %nx_0_7_hi
st_0_7_hi:
  %v974 = zext i32 %v575 to i64
  %v975 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v974
  %v976 = load float, ptr addrspace(3) %v975, align 4
  %v977 = add i64 %v974, 32
  %v978 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v977
  %v979 = load float, ptr addrspace(3) %v978, align 4
  %v980 = call float @llvm.maxnum.f32(float %v976, float %v979)
  %v981 = add i64 %v974, 64
  %v982 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v981
  %v983 = load float, ptr addrspace(3) %v982, align 4
  %v984 = call float @llvm.maxnum.f32(float %v980, float %v983)
  %v985 = add i64 %v974, 96
  %v986 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v985
  %v987 = load float, ptr addrspace(3) %v986, align 4
  %v988 = call float @llvm.maxnum.f32(float %v984, float %v987)
  %v989 = fdiv float %v988, 127.0
  %v990 = fcmp ogt float %v988, 0.0
  %v991 = fdiv float 127.0, %v988
  %v992 = select i1 %v990, float %v991, float 0.0
  %v993 = fmul float %v557, %v992
  %v994 = call float @llvm.rint.f32(float %v993)
  %v995 = call float @llvm.maxnum.f32(float %v994, float -127.0)
  %v996 = call float @llvm.minnum.f32(float %v995, float 127.0)
  %v997 = fptosi float %v996 to i8
  br i1 %row_ok, label %sq_0_7_hi, label %scchk_0_7_hi
sq_0_7_hi:
  %v998 = mul i64 %v974, %M64
  %v999 = add i64 %v998, %row64
  %v1000 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v999
  store i8 %v997, ptr addrspace(1) %v1000, align 1
  br label %scchk_0_7_hi
scchk_0_7_hi:
  br i1 %is_w0c0, label %sm_0_7_hi, label %nx_0_7_hi
sm_0_7_hi:
  %v1001 = add i64 %m64_sc_off, %v974
  %v1002 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1001
  store float %v989, ptr addrspace(1) %v1002, align 4
  br label %nx_0_7_hi
nx_0_7_hi:
  %ok_1_0_hi = icmp ult i32 %v599, %B
  br i1 %ok_1_0_hi, label %st_1_0_hi, label %nx_1_0_hi
st_1_0_hi:
  %v1003 = zext i32 %v599 to i64
  %v1004 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1003
  %v1005 = load float, ptr addrspace(3) %v1004, align 4
  %v1006 = add i64 %v1003, 32
  %v1007 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1006
  %v1008 = load float, ptr addrspace(3) %v1007, align 4
  %v1009 = call float @llvm.maxnum.f32(float %v1005, float %v1008)
  %v1010 = add i64 %v1003, 64
  %v1011 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1010
  %v1012 = load float, ptr addrspace(3) %v1011, align 4
  %v1013 = call float @llvm.maxnum.f32(float %v1009, float %v1012)
  %v1014 = add i64 %v1003, 96
  %v1015 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1014
  %v1016 = load float, ptr addrspace(3) %v1015, align 4
  %v1017 = call float @llvm.maxnum.f32(float %v1013, float %v1016)
  %v1018 = fdiv float %v1017, 127.0
  %v1019 = fcmp ogt float %v1017, 0.0
  %v1020 = fdiv float 127.0, %v1017
  %v1021 = select i1 %v1019, float %v1020, float 0.0
  %v1022 = fmul float %v581, %v1021
  %v1023 = call float @llvm.rint.f32(float %v1022)
  %v1024 = call float @llvm.maxnum.f32(float %v1023, float -127.0)
  %v1025 = call float @llvm.minnum.f32(float %v1024, float 127.0)
  %v1026 = fptosi float %v1025 to i8
  br i1 %row_ok, label %sq_1_0_hi, label %scchk_1_0_hi
sq_1_0_hi:
  %v1027 = mul i64 %v1003, %M64
  %v1028 = add i64 %v1027, %row64
  %v1029 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1028
  store i8 %v1026, ptr addrspace(1) %v1029, align 1
  br label %scchk_1_0_hi
scchk_1_0_hi:
  br i1 %is_w0c0, label %sm_1_0_hi, label %nx_1_0_hi
sm_1_0_hi:
  %v1030 = add i64 %m64_sc_off, %v1003
  %v1031 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1030
  store float %v1018, ptr addrspace(1) %v1031, align 4
  br label %nx_1_0_hi
nx_1_0_hi:
  %ok_1_1_hi = icmp ult i32 %v623, %B
  br i1 %ok_1_1_hi, label %st_1_1_hi, label %nx_1_1_hi
st_1_1_hi:
  %v1032 = zext i32 %v623 to i64
  %v1033 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1032
  %v1034 = load float, ptr addrspace(3) %v1033, align 4
  %v1035 = add i64 %v1032, 32
  %v1036 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1035
  %v1037 = load float, ptr addrspace(3) %v1036, align 4
  %v1038 = call float @llvm.maxnum.f32(float %v1034, float %v1037)
  %v1039 = add i64 %v1032, 64
  %v1040 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1039
  %v1041 = load float, ptr addrspace(3) %v1040, align 4
  %v1042 = call float @llvm.maxnum.f32(float %v1038, float %v1041)
  %v1043 = add i64 %v1032, 96
  %v1044 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1043
  %v1045 = load float, ptr addrspace(3) %v1044, align 4
  %v1046 = call float @llvm.maxnum.f32(float %v1042, float %v1045)
  %v1047 = fdiv float %v1046, 127.0
  %v1048 = fcmp ogt float %v1046, 0.0
  %v1049 = fdiv float 127.0, %v1046
  %v1050 = select i1 %v1048, float %v1049, float 0.0
  %v1051 = fmul float %v605, %v1050
  %v1052 = call float @llvm.rint.f32(float %v1051)
  %v1053 = call float @llvm.maxnum.f32(float %v1052, float -127.0)
  %v1054 = call float @llvm.minnum.f32(float %v1053, float 127.0)
  %v1055 = fptosi float %v1054 to i8
  br i1 %row_ok, label %sq_1_1_hi, label %scchk_1_1_hi
sq_1_1_hi:
  %v1056 = mul i64 %v1032, %M64
  %v1057 = add i64 %v1056, %row64
  %v1058 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1057
  store i8 %v1055, ptr addrspace(1) %v1058, align 1
  br label %scchk_1_1_hi
scchk_1_1_hi:
  br i1 %is_w0c0, label %sm_1_1_hi, label %nx_1_1_hi
sm_1_1_hi:
  %v1059 = add i64 %m64_sc_off, %v1032
  %v1060 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1059
  store float %v1047, ptr addrspace(1) %v1060, align 4
  br label %nx_1_1_hi
nx_1_1_hi:
  %ok_1_2_hi = icmp ult i32 %v647, %B
  br i1 %ok_1_2_hi, label %st_1_2_hi, label %nx_1_2_hi
st_1_2_hi:
  %v1061 = zext i32 %v647 to i64
  %v1062 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1061
  %v1063 = load float, ptr addrspace(3) %v1062, align 4
  %v1064 = add i64 %v1061, 32
  %v1065 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1064
  %v1066 = load float, ptr addrspace(3) %v1065, align 4
  %v1067 = call float @llvm.maxnum.f32(float %v1063, float %v1066)
  %v1068 = add i64 %v1061, 64
  %v1069 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1068
  %v1070 = load float, ptr addrspace(3) %v1069, align 4
  %v1071 = call float @llvm.maxnum.f32(float %v1067, float %v1070)
  %v1072 = add i64 %v1061, 96
  %v1073 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1072
  %v1074 = load float, ptr addrspace(3) %v1073, align 4
  %v1075 = call float @llvm.maxnum.f32(float %v1071, float %v1074)
  %v1076 = fdiv float %v1075, 127.0
  %v1077 = fcmp ogt float %v1075, 0.0
  %v1078 = fdiv float 127.0, %v1075
  %v1079 = select i1 %v1077, float %v1078, float 0.0
  %v1080 = fmul float %v629, %v1079
  %v1081 = call float @llvm.rint.f32(float %v1080)
  %v1082 = call float @llvm.maxnum.f32(float %v1081, float -127.0)
  %v1083 = call float @llvm.minnum.f32(float %v1082, float 127.0)
  %v1084 = fptosi float %v1083 to i8
  br i1 %row_ok, label %sq_1_2_hi, label %scchk_1_2_hi
sq_1_2_hi:
  %v1085 = mul i64 %v1061, %M64
  %v1086 = add i64 %v1085, %row64
  %v1087 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1086
  store i8 %v1084, ptr addrspace(1) %v1087, align 1
  br label %scchk_1_2_hi
scchk_1_2_hi:
  br i1 %is_w0c0, label %sm_1_2_hi, label %nx_1_2_hi
sm_1_2_hi:
  %v1088 = add i64 %m64_sc_off, %v1061
  %v1089 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1088
  store float %v1076, ptr addrspace(1) %v1089, align 4
  br label %nx_1_2_hi
nx_1_2_hi:
  %ok_1_3_hi = icmp ult i32 %v671, %B
  br i1 %ok_1_3_hi, label %st_1_3_hi, label %nx_1_3_hi
st_1_3_hi:
  %v1090 = zext i32 %v671 to i64
  %v1091 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1090
  %v1092 = load float, ptr addrspace(3) %v1091, align 4
  %v1093 = add i64 %v1090, 32
  %v1094 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1093
  %v1095 = load float, ptr addrspace(3) %v1094, align 4
  %v1096 = call float @llvm.maxnum.f32(float %v1092, float %v1095)
  %v1097 = add i64 %v1090, 64
  %v1098 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1097
  %v1099 = load float, ptr addrspace(3) %v1098, align 4
  %v1100 = call float @llvm.maxnum.f32(float %v1096, float %v1099)
  %v1101 = add i64 %v1090, 96
  %v1102 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1101
  %v1103 = load float, ptr addrspace(3) %v1102, align 4
  %v1104 = call float @llvm.maxnum.f32(float %v1100, float %v1103)
  %v1105 = fdiv float %v1104, 127.0
  %v1106 = fcmp ogt float %v1104, 0.0
  %v1107 = fdiv float 127.0, %v1104
  %v1108 = select i1 %v1106, float %v1107, float 0.0
  %v1109 = fmul float %v653, %v1108
  %v1110 = call float @llvm.rint.f32(float %v1109)
  %v1111 = call float @llvm.maxnum.f32(float %v1110, float -127.0)
  %v1112 = call float @llvm.minnum.f32(float %v1111, float 127.0)
  %v1113 = fptosi float %v1112 to i8
  br i1 %row_ok, label %sq_1_3_hi, label %scchk_1_3_hi
sq_1_3_hi:
  %v1114 = mul i64 %v1090, %M64
  %v1115 = add i64 %v1114, %row64
  %v1116 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1115
  store i8 %v1113, ptr addrspace(1) %v1116, align 1
  br label %scchk_1_3_hi
scchk_1_3_hi:
  br i1 %is_w0c0, label %sm_1_3_hi, label %nx_1_3_hi
sm_1_3_hi:
  %v1117 = add i64 %m64_sc_off, %v1090
  %v1118 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1117
  store float %v1105, ptr addrspace(1) %v1118, align 4
  br label %nx_1_3_hi
nx_1_3_hi:
  %ok_1_4_hi = icmp ult i32 %v695, %B
  br i1 %ok_1_4_hi, label %st_1_4_hi, label %nx_1_4_hi
st_1_4_hi:
  %v1119 = zext i32 %v695 to i64
  %v1120 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1119
  %v1121 = load float, ptr addrspace(3) %v1120, align 4
  %v1122 = add i64 %v1119, 32
  %v1123 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1122
  %v1124 = load float, ptr addrspace(3) %v1123, align 4
  %v1125 = call float @llvm.maxnum.f32(float %v1121, float %v1124)
  %v1126 = add i64 %v1119, 64
  %v1127 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1126
  %v1128 = load float, ptr addrspace(3) %v1127, align 4
  %v1129 = call float @llvm.maxnum.f32(float %v1125, float %v1128)
  %v1130 = add i64 %v1119, 96
  %v1131 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1130
  %v1132 = load float, ptr addrspace(3) %v1131, align 4
  %v1133 = call float @llvm.maxnum.f32(float %v1129, float %v1132)
  %v1134 = fdiv float %v1133, 127.0
  %v1135 = fcmp ogt float %v1133, 0.0
  %v1136 = fdiv float 127.0, %v1133
  %v1137 = select i1 %v1135, float %v1136, float 0.0
  %v1138 = fmul float %v677, %v1137
  %v1139 = call float @llvm.rint.f32(float %v1138)
  %v1140 = call float @llvm.maxnum.f32(float %v1139, float -127.0)
  %v1141 = call float @llvm.minnum.f32(float %v1140, float 127.0)
  %v1142 = fptosi float %v1141 to i8
  br i1 %row_ok, label %sq_1_4_hi, label %scchk_1_4_hi
sq_1_4_hi:
  %v1143 = mul i64 %v1119, %M64
  %v1144 = add i64 %v1143, %row64
  %v1145 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1144
  store i8 %v1142, ptr addrspace(1) %v1145, align 1
  br label %scchk_1_4_hi
scchk_1_4_hi:
  br i1 %is_w0c0, label %sm_1_4_hi, label %nx_1_4_hi
sm_1_4_hi:
  %v1146 = add i64 %m64_sc_off, %v1119
  %v1147 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1146
  store float %v1134, ptr addrspace(1) %v1147, align 4
  br label %nx_1_4_hi
nx_1_4_hi:
  %ok_1_5_hi = icmp ult i32 %v719, %B
  br i1 %ok_1_5_hi, label %st_1_5_hi, label %nx_1_5_hi
st_1_5_hi:
  %v1148 = zext i32 %v719 to i64
  %v1149 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1148
  %v1150 = load float, ptr addrspace(3) %v1149, align 4
  %v1151 = add i64 %v1148, 32
  %v1152 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1151
  %v1153 = load float, ptr addrspace(3) %v1152, align 4
  %v1154 = call float @llvm.maxnum.f32(float %v1150, float %v1153)
  %v1155 = add i64 %v1148, 64
  %v1156 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1155
  %v1157 = load float, ptr addrspace(3) %v1156, align 4
  %v1158 = call float @llvm.maxnum.f32(float %v1154, float %v1157)
  %v1159 = add i64 %v1148, 96
  %v1160 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1159
  %v1161 = load float, ptr addrspace(3) %v1160, align 4
  %v1162 = call float @llvm.maxnum.f32(float %v1158, float %v1161)
  %v1163 = fdiv float %v1162, 127.0
  %v1164 = fcmp ogt float %v1162, 0.0
  %v1165 = fdiv float 127.0, %v1162
  %v1166 = select i1 %v1164, float %v1165, float 0.0
  %v1167 = fmul float %v701, %v1166
  %v1168 = call float @llvm.rint.f32(float %v1167)
  %v1169 = call float @llvm.maxnum.f32(float %v1168, float -127.0)
  %v1170 = call float @llvm.minnum.f32(float %v1169, float 127.0)
  %v1171 = fptosi float %v1170 to i8
  br i1 %row_ok, label %sq_1_5_hi, label %scchk_1_5_hi
sq_1_5_hi:
  %v1172 = mul i64 %v1148, %M64
  %v1173 = add i64 %v1172, %row64
  %v1174 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1173
  store i8 %v1171, ptr addrspace(1) %v1174, align 1
  br label %scchk_1_5_hi
scchk_1_5_hi:
  br i1 %is_w0c0, label %sm_1_5_hi, label %nx_1_5_hi
sm_1_5_hi:
  %v1175 = add i64 %m64_sc_off, %v1148
  %v1176 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1175
  store float %v1163, ptr addrspace(1) %v1176, align 4
  br label %nx_1_5_hi
nx_1_5_hi:
  %ok_1_6_hi = icmp ult i32 %v743, %B
  br i1 %ok_1_6_hi, label %st_1_6_hi, label %nx_1_6_hi
st_1_6_hi:
  %v1177 = zext i32 %v743 to i64
  %v1178 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1177
  %v1179 = load float, ptr addrspace(3) %v1178, align 4
  %v1180 = add i64 %v1177, 32
  %v1181 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1180
  %v1182 = load float, ptr addrspace(3) %v1181, align 4
  %v1183 = call float @llvm.maxnum.f32(float %v1179, float %v1182)
  %v1184 = add i64 %v1177, 64
  %v1185 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1184
  %v1186 = load float, ptr addrspace(3) %v1185, align 4
  %v1187 = call float @llvm.maxnum.f32(float %v1183, float %v1186)
  %v1188 = add i64 %v1177, 96
  %v1189 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1188
  %v1190 = load float, ptr addrspace(3) %v1189, align 4
  %v1191 = call float @llvm.maxnum.f32(float %v1187, float %v1190)
  %v1192 = fdiv float %v1191, 127.0
  %v1193 = fcmp ogt float %v1191, 0.0
  %v1194 = fdiv float 127.0, %v1191
  %v1195 = select i1 %v1193, float %v1194, float 0.0
  %v1196 = fmul float %v725, %v1195
  %v1197 = call float @llvm.rint.f32(float %v1196)
  %v1198 = call float @llvm.maxnum.f32(float %v1197, float -127.0)
  %v1199 = call float @llvm.minnum.f32(float %v1198, float 127.0)
  %v1200 = fptosi float %v1199 to i8
  br i1 %row_ok, label %sq_1_6_hi, label %scchk_1_6_hi
sq_1_6_hi:
  %v1201 = mul i64 %v1177, %M64
  %v1202 = add i64 %v1201, %row64
  %v1203 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1202
  store i8 %v1200, ptr addrspace(1) %v1203, align 1
  br label %scchk_1_6_hi
scchk_1_6_hi:
  br i1 %is_w0c0, label %sm_1_6_hi, label %nx_1_6_hi
sm_1_6_hi:
  %v1204 = add i64 %m64_sc_off, %v1177
  %v1205 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1204
  store float %v1192, ptr addrspace(1) %v1205, align 4
  br label %nx_1_6_hi
nx_1_6_hi:
  %ok_1_7_hi = icmp ult i32 %v767, %B
  br i1 %ok_1_7_hi, label %st_1_7_hi, label %nx_1_7_hi
st_1_7_hi:
  %v1206 = zext i32 %v767 to i64
  %v1207 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1206
  %v1208 = load float, ptr addrspace(3) %v1207, align 4
  %v1209 = add i64 %v1206, 32
  %v1210 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1209
  %v1211 = load float, ptr addrspace(3) %v1210, align 4
  %v1212 = call float @llvm.maxnum.f32(float %v1208, float %v1211)
  %v1213 = add i64 %v1206, 64
  %v1214 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1213
  %v1215 = load float, ptr addrspace(3) %v1214, align 4
  %v1216 = call float @llvm.maxnum.f32(float %v1212, float %v1215)
  %v1217 = add i64 %v1206, 96
  %v1218 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1217
  %v1219 = load float, ptr addrspace(3) %v1218, align 4
  %v1220 = call float @llvm.maxnum.f32(float %v1216, float %v1219)
  %v1221 = fdiv float %v1220, 127.0
  %v1222 = fcmp ogt float %v1220, 0.0
  %v1223 = fdiv float 127.0, %v1220
  %v1224 = select i1 %v1222, float %v1223, float 0.0
  %v1225 = fmul float %v749, %v1224
  %v1226 = call float @llvm.rint.f32(float %v1225)
  %v1227 = call float @llvm.maxnum.f32(float %v1226, float -127.0)
  %v1228 = call float @llvm.minnum.f32(float %v1227, float 127.0)
  %v1229 = fptosi float %v1228 to i8
  br i1 %row_ok, label %sq_1_7_hi, label %scchk_1_7_hi
sq_1_7_hi:
  %v1230 = mul i64 %v1206, %M64
  %v1231 = add i64 %v1230, %row64
  %v1232 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1231
  store i8 %v1229, ptr addrspace(1) %v1232, align 1
  br label %scchk_1_7_hi
scchk_1_7_hi:
  br i1 %is_w0c0, label %sm_1_7_hi, label %nx_1_7_hi
sm_1_7_hi:
  %v1233 = add i64 %m64_sc_off, %v1206
  %v1234 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1233
  store float %v1221, ptr addrspace(1) %v1234, align 4
  br label %nx_1_7_hi
nx_1_7_hi:
  br label %exit

bloop_lo:
  %bi_lo = phi i32 [ 0, %entry ], [ %bi_lo_n, %bloop_lo_end ]
  %fg0_lo = phi <8 x float> [ zeroinitializer, %entry ], [ %fg0_lo_n, %bloop_lo_end ]
  %fu0_lo = phi <8 x float> [ zeroinitializer, %entry ], [ %fu0_lo_n, %bloop_lo_end ]
  %cbi_lo = icmp ult i32 %bi_lo, %nb
  br i1 %cbi_lo, label %bbody_lo, label %store_lo

bbody_lo:
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 56
  %blkg_lo = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_lo
  %blku_lo = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %pgsc_lo = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 48
  %gscv_lo = load <2 x i32>, ptr addrspace(1) %pgsc_lo, align 2
  %gscl_lo = extractelement <2 x i32> %gscv_lo, i32 0
  %gsch_lo = extractelement <2 x i32> %gscv_lo, i32 1
  %gd_lo   = call float @w12_iq1m_d(i32 %gscl_lo, i32 %gsch_lo)
  %pusc_lo = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 48
  %uscv_lo = load <2 x i32>, ptr addrspace(1) %pusc_lo, align 2
  %uscl_lo = extractelement <2 x i32> %uscv_lo, i32 0
  %usch_lo = extractelement <2 x i32> %uscv_lo, i32 1
  %ud_lo   = call float @w12_iq1m_d(i32 %uscl_lo, i32 %usch_lo)
  br label %sloop_lo

sloop_lo:
  %ib_lo = phi i32 [ 0, %bbody_lo ], [ %ib_lo_n, %sloop_lo ]
  %ig0_lo = phi <8 x i32> [ zeroinitializer, %bbody_lo ], [ %ig0_lo_n, %sloop_lo ]
  %iu0_lo = phi <8 x i32> [ zeroinitializer, %bbody_lo ], [ %iu0_lo_n, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %v1235 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %v1236 = getelementptr inbounds i8, ptr addrspace(1) %v1235, i64 16
  %v1237 = load <4 x i32>, ptr addrspace(1) %v1235, align 16
  %v1238 = load <4 x i32>, ptr addrspace(1) %v1236, align 16
  %v1239 = trunc i64 %ib64_lo to i32
  %v1240 = shl i64 %ib64_lo, 2
  %v1241 = shl i64 %ib64_lo, 1
  %v1242 = add i64 %v1241, 32
  %v1243 = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %v1240
  %v1244 = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %v1242
  %v1245 = load i32, ptr addrspace(1) %v1243, align 2
  %v1246 = load i16, ptr addrspace(1) %v1244, align 2
  %v1247 = zext i16 %v1246 to i32
  %v1248 = icmp uge i32 %v1239, 4
  %v1249 = select i1 %v1248, i32 %gsch_lo, i32 %gscl_lo
  %v1250 = and i32 %v1239, 2
  %v1251 = shl i32 %v1250, 3
  %v1252 = lshr i32 %v1249, %v1251
  %v1253 = and i32 %v1239, 1
  %v1254 = mul i32 %v1253, 6
  %v1255 = lshr i32 %v1252, %v1254
  %v1256 = and i32 %v1255, 7
  %v1257 = shl i32 %v1256, 1
  %v1258 = or i32 %v1257, 1
  %v1259 = lshr i32 %v1255, 3
  %v1260 = and i32 %v1259, 7
  %v1261 = shl i32 %v1260, 1
  %v1262 = or i32 %v1261, 1
  %v1263 = and i32 %v1245, 255
  %v1264 = and i32 %v1247, 7
  %v1265 = shl i32 %v1264, 8
  %v1266 = or i32 %v1263, %v1265
  %v1267 = and i32 %v1247, 8
  %v1268 = icmp ne i32 %v1267, 0
  %v1269 = lshr i32 %v1245, 8
  %v1270 = and i32 %v1269, 255
  %v1271 = and i32 %v1247, 112
  %v1272 = shl i32 %v1271, 4
  %v1273 = or i32 %v1270, %v1272
  %v1274 = and i32 %v1247, 128
  %v1275 = icmp ne i32 %v1274, 0
  %v1276 = lshr i32 %v1245, 16
  %v1277 = and i32 %v1276, 255
  %v1278 = and i32 %v1247, 1792
  %v1279 = or i32 %v1277, %v1278
  %v1280 = and i32 %v1247, 2048
  %v1281 = icmp ne i32 %v1280, 0
  %v1282 = lshr i32 %v1245, 24
  %v1283 = lshr i32 %v1247, 4
  %v1284 = and i32 %v1283, 1792
  %v1285 = or i32 %v1282, %v1284
  %v1286 = and i32 %v1247, 32768
  %v1287 = icmp ne i32 %v1286, 0
  %v1288 = zext i32 %v1266 to i64
  %v1289 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1288
  %v1290 = load <2 x i32>, ptr addrspace(1) %v1289, align 8
  %v1291 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1290, i1 %v1268)
  %v1292 = zext i32 %v1273 to i64
  %v1293 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1292
  %v1294 = load <2 x i32>, ptr addrspace(1) %v1293, align 8
  %v1295 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1294, i1 %v1275)
  %v1296 = zext i32 %v1279 to i64
  %v1297 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1296
  %v1298 = load <2 x i32>, ptr addrspace(1) %v1297, align 8
  %v1299 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1298, i1 %v1281)
  %v1300 = zext i32 %v1285 to i64
  %v1301 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1300
  %v1302 = load <2 x i32>, ptr addrspace(1) %v1301, align 8
  %v1303 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1302, i1 %v1287)
  %v1304 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1291, <2 x i32> %v1295)
  %v1305 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1299, <2 x i32> %v1303)
  %v1306 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1237, i1 true, <4 x i32> %v1304, <8 x i32> zeroinitializer, i1 false)
  %v1307 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1238, i1 true, <4 x i32> %v1305, <8 x i32> zeroinitializer, i1 false)
  %v1308 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig0_lo, <8 x i32> %v1306, i32 %v1258)
  %ig0_lo_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v1308, <8 x i32> %v1307, i32 %v1262)
  %v1309 = trunc i64 %ib64_lo to i32
  %v1310 = shl i64 %ib64_lo, 2
  %v1311 = shl i64 %ib64_lo, 1
  %v1312 = add i64 %v1311, 32
  %v1313 = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %v1310
  %v1314 = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %v1312
  %v1315 = load i32, ptr addrspace(1) %v1313, align 2
  %v1316 = load i16, ptr addrspace(1) %v1314, align 2
  %v1317 = zext i16 %v1316 to i32
  %v1318 = icmp uge i32 %v1309, 4
  %v1319 = select i1 %v1318, i32 %usch_lo, i32 %uscl_lo
  %v1320 = and i32 %v1309, 2
  %v1321 = shl i32 %v1320, 3
  %v1322 = lshr i32 %v1319, %v1321
  %v1323 = and i32 %v1309, 1
  %v1324 = mul i32 %v1323, 6
  %v1325 = lshr i32 %v1322, %v1324
  %v1326 = and i32 %v1325, 7
  %v1327 = shl i32 %v1326, 1
  %v1328 = or i32 %v1327, 1
  %v1329 = lshr i32 %v1325, 3
  %v1330 = and i32 %v1329, 7
  %v1331 = shl i32 %v1330, 1
  %v1332 = or i32 %v1331, 1
  %v1333 = and i32 %v1315, 255
  %v1334 = and i32 %v1317, 7
  %v1335 = shl i32 %v1334, 8
  %v1336 = or i32 %v1333, %v1335
  %v1337 = and i32 %v1317, 8
  %v1338 = icmp ne i32 %v1337, 0
  %v1339 = lshr i32 %v1315, 8
  %v1340 = and i32 %v1339, 255
  %v1341 = and i32 %v1317, 112
  %v1342 = shl i32 %v1341, 4
  %v1343 = or i32 %v1340, %v1342
  %v1344 = and i32 %v1317, 128
  %v1345 = icmp ne i32 %v1344, 0
  %v1346 = lshr i32 %v1315, 16
  %v1347 = and i32 %v1346, 255
  %v1348 = and i32 %v1317, 1792
  %v1349 = or i32 %v1347, %v1348
  %v1350 = and i32 %v1317, 2048
  %v1351 = icmp ne i32 %v1350, 0
  %v1352 = lshr i32 %v1315, 24
  %v1353 = lshr i32 %v1317, 4
  %v1354 = and i32 %v1353, 1792
  %v1355 = or i32 %v1352, %v1354
  %v1356 = and i32 %v1317, 32768
  %v1357 = icmp ne i32 %v1356, 0
  %v1358 = zext i32 %v1336 to i64
  %v1359 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1358
  %v1360 = load <2 x i32>, ptr addrspace(1) %v1359, align 8
  %v1361 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1360, i1 %v1338)
  %v1362 = zext i32 %v1343 to i64
  %v1363 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1362
  %v1364 = load <2 x i32>, ptr addrspace(1) %v1363, align 8
  %v1365 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1364, i1 %v1345)
  %v1366 = zext i32 %v1349 to i64
  %v1367 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1366
  %v1368 = load <2 x i32>, ptr addrspace(1) %v1367, align 8
  %v1369 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1368, i1 %v1351)
  %v1370 = zext i32 %v1355 to i64
  %v1371 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v1370
  %v1372 = load <2 x i32>, ptr addrspace(1) %v1371, align 8
  %v1373 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v1372, i1 %v1357)
  %v1374 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1361, <2 x i32> %v1365)
  %v1375 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1369, <2 x i32> %v1373)
  %v1376 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1237, i1 true, <4 x i32> %v1374, <8 x i32> zeroinitializer, i1 false)
  %v1377 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1238, i1 true, <4 x i32> %v1375, <8 x i32> zeroinitializer, i1 false)
  %v1378 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu0_lo, <8 x i32> %v1376, i32 %v1328)
  %iu0_lo_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v1378, <8 x i32> %v1377, i32 %v1332)
  %ib_lo_n = add i32 %ib_lo, 1
  %ib_lo_c = icmp ult i32 %ib_lo_n, 8
  br i1 %ib_lo_c, label %sloop_lo, label %bloop_lo_end

bloop_lo_end:
  %bi_r_lo = mul i64 %bi64_lo, %B_tot64
  %v1379 = add i64 %bi_r_lo, %t0_64
  %v1380 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v1379
  %v1381 = load float, ptr addrspace(1) %v1380, align 4
  %v1382 = bitcast float %v1381 to i32
  %v1383 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v1382)
  %v1384 = bitcast i32 %v1383 to float
  %v1385 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v1382)
  %v1386 = bitcast i32 %v1385 to float
  %v1387 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v1382)
  %v1388 = bitcast i32 %v1387 to float
  %v1389 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v1382)
  %v1390 = bitcast i32 %v1389 to float
  %v1391 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v1382)
  %v1392 = bitcast i32 %v1391 to float
  %v1393 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v1382)
  %v1394 = bitcast i32 %v1393 to float
  %v1395 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v1382)
  %v1396 = bitcast i32 %v1395 to float
  %v1397 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v1382)
  %v1398 = bitcast i32 %v1397 to float
  %v1399 = extractelement <8 x i32> %ig0_lo_n, i32 0
  %v1400 = sitofp i32 %v1399 to float
  %v1401 = fmul float %v1384, %gd_lo
  %v1402 = extractelement <8 x float> %fg0_lo, i32 0
  %v1403 = call float @llvm.fma.f32(float %v1401, float %v1400, float %v1402)
  %v1404 = insertelement <8 x float> %fg0_lo, float %v1403, i32 0
  %v1405 = extractelement <8 x i32> %ig0_lo_n, i32 1
  %v1406 = sitofp i32 %v1405 to float
  %v1407 = fmul float %v1386, %gd_lo
  %v1408 = extractelement <8 x float> %v1404, i32 1
  %v1409 = call float @llvm.fma.f32(float %v1407, float %v1406, float %v1408)
  %v1410 = insertelement <8 x float> %v1404, float %v1409, i32 1
  %v1411 = extractelement <8 x i32> %ig0_lo_n, i32 2
  %v1412 = sitofp i32 %v1411 to float
  %v1413 = fmul float %v1388, %gd_lo
  %v1414 = extractelement <8 x float> %v1410, i32 2
  %v1415 = call float @llvm.fma.f32(float %v1413, float %v1412, float %v1414)
  %v1416 = insertelement <8 x float> %v1410, float %v1415, i32 2
  %v1417 = extractelement <8 x i32> %ig0_lo_n, i32 3
  %v1418 = sitofp i32 %v1417 to float
  %v1419 = fmul float %v1390, %gd_lo
  %v1420 = extractelement <8 x float> %v1416, i32 3
  %v1421 = call float @llvm.fma.f32(float %v1419, float %v1418, float %v1420)
  %v1422 = insertelement <8 x float> %v1416, float %v1421, i32 3
  %v1423 = extractelement <8 x i32> %ig0_lo_n, i32 4
  %v1424 = sitofp i32 %v1423 to float
  %v1425 = fmul float %v1392, %gd_lo
  %v1426 = extractelement <8 x float> %v1422, i32 4
  %v1427 = call float @llvm.fma.f32(float %v1425, float %v1424, float %v1426)
  %v1428 = insertelement <8 x float> %v1422, float %v1427, i32 4
  %v1429 = extractelement <8 x i32> %ig0_lo_n, i32 5
  %v1430 = sitofp i32 %v1429 to float
  %v1431 = fmul float %v1394, %gd_lo
  %v1432 = extractelement <8 x float> %v1428, i32 5
  %v1433 = call float @llvm.fma.f32(float %v1431, float %v1430, float %v1432)
  %v1434 = insertelement <8 x float> %v1428, float %v1433, i32 5
  %v1435 = extractelement <8 x i32> %ig0_lo_n, i32 6
  %v1436 = sitofp i32 %v1435 to float
  %v1437 = fmul float %v1396, %gd_lo
  %v1438 = extractelement <8 x float> %v1434, i32 6
  %v1439 = call float @llvm.fma.f32(float %v1437, float %v1436, float %v1438)
  %v1440 = insertelement <8 x float> %v1434, float %v1439, i32 6
  %v1441 = extractelement <8 x i32> %ig0_lo_n, i32 7
  %v1442 = sitofp i32 %v1441 to float
  %v1443 = fmul float %v1398, %gd_lo
  %v1444 = extractelement <8 x float> %v1440, i32 7
  %v1445 = call float @llvm.fma.f32(float %v1443, float %v1442, float %v1444)
  %v1446 = insertelement <8 x float> %v1440, float %v1445, i32 7
  %fg0_lo_n = bitcast <8 x float> %v1446 to <8 x float>
  %v1447 = extractelement <8 x i32> %iu0_lo_n, i32 0
  %v1448 = sitofp i32 %v1447 to float
  %v1449 = fmul float %v1384, %ud_lo
  %v1450 = extractelement <8 x float> %fu0_lo, i32 0
  %v1451 = call float @llvm.fma.f32(float %v1449, float %v1448, float %v1450)
  %v1452 = insertelement <8 x float> %fu0_lo, float %v1451, i32 0
  %v1453 = extractelement <8 x i32> %iu0_lo_n, i32 1
  %v1454 = sitofp i32 %v1453 to float
  %v1455 = fmul float %v1386, %ud_lo
  %v1456 = extractelement <8 x float> %v1452, i32 1
  %v1457 = call float @llvm.fma.f32(float %v1455, float %v1454, float %v1456)
  %v1458 = insertelement <8 x float> %v1452, float %v1457, i32 1
  %v1459 = extractelement <8 x i32> %iu0_lo_n, i32 2
  %v1460 = sitofp i32 %v1459 to float
  %v1461 = fmul float %v1388, %ud_lo
  %v1462 = extractelement <8 x float> %v1458, i32 2
  %v1463 = call float @llvm.fma.f32(float %v1461, float %v1460, float %v1462)
  %v1464 = insertelement <8 x float> %v1458, float %v1463, i32 2
  %v1465 = extractelement <8 x i32> %iu0_lo_n, i32 3
  %v1466 = sitofp i32 %v1465 to float
  %v1467 = fmul float %v1390, %ud_lo
  %v1468 = extractelement <8 x float> %v1464, i32 3
  %v1469 = call float @llvm.fma.f32(float %v1467, float %v1466, float %v1468)
  %v1470 = insertelement <8 x float> %v1464, float %v1469, i32 3
  %v1471 = extractelement <8 x i32> %iu0_lo_n, i32 4
  %v1472 = sitofp i32 %v1471 to float
  %v1473 = fmul float %v1392, %ud_lo
  %v1474 = extractelement <8 x float> %v1470, i32 4
  %v1475 = call float @llvm.fma.f32(float %v1473, float %v1472, float %v1474)
  %v1476 = insertelement <8 x float> %v1470, float %v1475, i32 4
  %v1477 = extractelement <8 x i32> %iu0_lo_n, i32 5
  %v1478 = sitofp i32 %v1477 to float
  %v1479 = fmul float %v1394, %ud_lo
  %v1480 = extractelement <8 x float> %v1476, i32 5
  %v1481 = call float @llvm.fma.f32(float %v1479, float %v1478, float %v1480)
  %v1482 = insertelement <8 x float> %v1476, float %v1481, i32 5
  %v1483 = extractelement <8 x i32> %iu0_lo_n, i32 6
  %v1484 = sitofp i32 %v1483 to float
  %v1485 = fmul float %v1396, %ud_lo
  %v1486 = extractelement <8 x float> %v1482, i32 6
  %v1487 = call float @llvm.fma.f32(float %v1485, float %v1484, float %v1486)
  %v1488 = insertelement <8 x float> %v1482, float %v1487, i32 6
  %v1489 = extractelement <8 x i32> %iu0_lo_n, i32 7
  %v1490 = sitofp i32 %v1489 to float
  %v1491 = fmul float %v1398, %ud_lo
  %v1492 = extractelement <8 x float> %v1488, i32 7
  %v1493 = call float @llvm.fma.f32(float %v1491, float %v1490, float %v1492)
  %v1494 = insertelement <8 x float> %v1488, float %v1493, i32 7
  %fu0_lo_n = bitcast <8 x float> %v1494 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  br label %bloop_lo

store_lo:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()
  %v1495 = extractelement <8 x float> %fg0_lo, i32 0
  %v1496 = extractelement <8 x float> %fu0_lo, i32 0
  %v1497 = call float @w12_swiglu_clamp_f32(float %v1495, float %v1496, float %clamp_lim)
  %v1498 = call float @llvm.fabs.f32(float %v1497)
  %v1499 = bitcast float %v1498 to i32
  %v1500 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1499)
  %v1501 = bitcast i32 %v1500 to float
  %v1502 = call float @llvm.maxnum.f32(float %v1498, float %v1501)
  %v1503 = bitcast float %v1502 to i32
  %v1504 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1503)
  %v1505 = bitcast i32 %v1504 to float
  %v1506 = call float @llvm.maxnum.f32(float %v1502, float %v1505)
  %v1507 = bitcast float %v1506 to i32
  %v1508 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1507)
  %v1509 = bitcast i32 %v1508 to float
  %v1510 = call float @llvm.maxnum.f32(float %v1506, float %v1509)
  %v1511 = bitcast float %v1510 to i32
  %v1512 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1511)
  %v1513 = bitcast i32 %v1512 to float
  %v1514 = call float @llvm.maxnum.f32(float %v1510, float %v1513)
  %v1515 = add i32 %half, 0
  br i1 %is_c0, label %wmx_0_0_lo, label %wmx_n_0_0_lo
wmx_0_0_lo:
  %v1516 = add i32 %w32, %v1515
  %v1517 = zext i32 %v1516 to i64
  %v1518 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1517
  store float %v1514, ptr addrspace(3) %v1518, align 4
  br label %wmx_n_0_0_lo
wmx_n_0_0_lo:
  %v1519 = extractelement <8 x float> %fg0_lo, i32 1
  %v1520 = extractelement <8 x float> %fu0_lo, i32 1
  %v1521 = call float @w12_swiglu_clamp_f32(float %v1519, float %v1520, float %clamp_lim)
  %v1522 = call float @llvm.fabs.f32(float %v1521)
  %v1523 = bitcast float %v1522 to i32
  %v1524 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1523)
  %v1525 = bitcast i32 %v1524 to float
  %v1526 = call float @llvm.maxnum.f32(float %v1522, float %v1525)
  %v1527 = bitcast float %v1526 to i32
  %v1528 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1527)
  %v1529 = bitcast i32 %v1528 to float
  %v1530 = call float @llvm.maxnum.f32(float %v1526, float %v1529)
  %v1531 = bitcast float %v1530 to i32
  %v1532 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1531)
  %v1533 = bitcast i32 %v1532 to float
  %v1534 = call float @llvm.maxnum.f32(float %v1530, float %v1533)
  %v1535 = bitcast float %v1534 to i32
  %v1536 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1535)
  %v1537 = bitcast i32 %v1536 to float
  %v1538 = call float @llvm.maxnum.f32(float %v1534, float %v1537)
  %v1539 = add i32 %half, 2
  br i1 %is_c0, label %wmx_0_1_lo, label %wmx_n_0_1_lo
wmx_0_1_lo:
  %v1540 = add i32 %w32, %v1539
  %v1541 = zext i32 %v1540 to i64
  %v1542 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1541
  store float %v1538, ptr addrspace(3) %v1542, align 4
  br label %wmx_n_0_1_lo
wmx_n_0_1_lo:
  %v1543 = extractelement <8 x float> %fg0_lo, i32 2
  %v1544 = extractelement <8 x float> %fu0_lo, i32 2
  %v1545 = call float @w12_swiglu_clamp_f32(float %v1543, float %v1544, float %clamp_lim)
  %v1546 = call float @llvm.fabs.f32(float %v1545)
  %v1547 = bitcast float %v1546 to i32
  %v1548 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1547)
  %v1549 = bitcast i32 %v1548 to float
  %v1550 = call float @llvm.maxnum.f32(float %v1546, float %v1549)
  %v1551 = bitcast float %v1550 to i32
  %v1552 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1551)
  %v1553 = bitcast i32 %v1552 to float
  %v1554 = call float @llvm.maxnum.f32(float %v1550, float %v1553)
  %v1555 = bitcast float %v1554 to i32
  %v1556 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1555)
  %v1557 = bitcast i32 %v1556 to float
  %v1558 = call float @llvm.maxnum.f32(float %v1554, float %v1557)
  %v1559 = bitcast float %v1558 to i32
  %v1560 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1559)
  %v1561 = bitcast i32 %v1560 to float
  %v1562 = call float @llvm.maxnum.f32(float %v1558, float %v1561)
  %v1563 = add i32 %half, 4
  br i1 %is_c0, label %wmx_0_2_lo, label %wmx_n_0_2_lo
wmx_0_2_lo:
  %v1564 = add i32 %w32, %v1563
  %v1565 = zext i32 %v1564 to i64
  %v1566 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1565
  store float %v1562, ptr addrspace(3) %v1566, align 4
  br label %wmx_n_0_2_lo
wmx_n_0_2_lo:
  %v1567 = extractelement <8 x float> %fg0_lo, i32 3
  %v1568 = extractelement <8 x float> %fu0_lo, i32 3
  %v1569 = call float @w12_swiglu_clamp_f32(float %v1567, float %v1568, float %clamp_lim)
  %v1570 = call float @llvm.fabs.f32(float %v1569)
  %v1571 = bitcast float %v1570 to i32
  %v1572 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1571)
  %v1573 = bitcast i32 %v1572 to float
  %v1574 = call float @llvm.maxnum.f32(float %v1570, float %v1573)
  %v1575 = bitcast float %v1574 to i32
  %v1576 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1575)
  %v1577 = bitcast i32 %v1576 to float
  %v1578 = call float @llvm.maxnum.f32(float %v1574, float %v1577)
  %v1579 = bitcast float %v1578 to i32
  %v1580 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1579)
  %v1581 = bitcast i32 %v1580 to float
  %v1582 = call float @llvm.maxnum.f32(float %v1578, float %v1581)
  %v1583 = bitcast float %v1582 to i32
  %v1584 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1583)
  %v1585 = bitcast i32 %v1584 to float
  %v1586 = call float @llvm.maxnum.f32(float %v1582, float %v1585)
  %v1587 = add i32 %half, 6
  br i1 %is_c0, label %wmx_0_3_lo, label %wmx_n_0_3_lo
wmx_0_3_lo:
  %v1588 = add i32 %w32, %v1587
  %v1589 = zext i32 %v1588 to i64
  %v1590 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1589
  store float %v1586, ptr addrspace(3) %v1590, align 4
  br label %wmx_n_0_3_lo
wmx_n_0_3_lo:
  %v1591 = extractelement <8 x float> %fg0_lo, i32 4
  %v1592 = extractelement <8 x float> %fu0_lo, i32 4
  %v1593 = call float @w12_swiglu_clamp_f32(float %v1591, float %v1592, float %clamp_lim)
  %v1594 = call float @llvm.fabs.f32(float %v1593)
  %v1595 = bitcast float %v1594 to i32
  %v1596 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1595)
  %v1597 = bitcast i32 %v1596 to float
  %v1598 = call float @llvm.maxnum.f32(float %v1594, float %v1597)
  %v1599 = bitcast float %v1598 to i32
  %v1600 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1599)
  %v1601 = bitcast i32 %v1600 to float
  %v1602 = call float @llvm.maxnum.f32(float %v1598, float %v1601)
  %v1603 = bitcast float %v1602 to i32
  %v1604 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1603)
  %v1605 = bitcast i32 %v1604 to float
  %v1606 = call float @llvm.maxnum.f32(float %v1602, float %v1605)
  %v1607 = bitcast float %v1606 to i32
  %v1608 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1607)
  %v1609 = bitcast i32 %v1608 to float
  %v1610 = call float @llvm.maxnum.f32(float %v1606, float %v1609)
  %v1611 = add i32 %half, 8
  br i1 %is_c0, label %wmx_0_4_lo, label %wmx_n_0_4_lo
wmx_0_4_lo:
  %v1612 = add i32 %w32, %v1611
  %v1613 = zext i32 %v1612 to i64
  %v1614 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1613
  store float %v1610, ptr addrspace(3) %v1614, align 4
  br label %wmx_n_0_4_lo
wmx_n_0_4_lo:
  %v1615 = extractelement <8 x float> %fg0_lo, i32 5
  %v1616 = extractelement <8 x float> %fu0_lo, i32 5
  %v1617 = call float @w12_swiglu_clamp_f32(float %v1615, float %v1616, float %clamp_lim)
  %v1618 = call float @llvm.fabs.f32(float %v1617)
  %v1619 = bitcast float %v1618 to i32
  %v1620 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1619)
  %v1621 = bitcast i32 %v1620 to float
  %v1622 = call float @llvm.maxnum.f32(float %v1618, float %v1621)
  %v1623 = bitcast float %v1622 to i32
  %v1624 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1623)
  %v1625 = bitcast i32 %v1624 to float
  %v1626 = call float @llvm.maxnum.f32(float %v1622, float %v1625)
  %v1627 = bitcast float %v1626 to i32
  %v1628 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1627)
  %v1629 = bitcast i32 %v1628 to float
  %v1630 = call float @llvm.maxnum.f32(float %v1626, float %v1629)
  %v1631 = bitcast float %v1630 to i32
  %v1632 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1631)
  %v1633 = bitcast i32 %v1632 to float
  %v1634 = call float @llvm.maxnum.f32(float %v1630, float %v1633)
  %v1635 = add i32 %half, 10
  br i1 %is_c0, label %wmx_0_5_lo, label %wmx_n_0_5_lo
wmx_0_5_lo:
  %v1636 = add i32 %w32, %v1635
  %v1637 = zext i32 %v1636 to i64
  %v1638 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1637
  store float %v1634, ptr addrspace(3) %v1638, align 4
  br label %wmx_n_0_5_lo
wmx_n_0_5_lo:
  %v1639 = extractelement <8 x float> %fg0_lo, i32 6
  %v1640 = extractelement <8 x float> %fu0_lo, i32 6
  %v1641 = call float @w12_swiglu_clamp_f32(float %v1639, float %v1640, float %clamp_lim)
  %v1642 = call float @llvm.fabs.f32(float %v1641)
  %v1643 = bitcast float %v1642 to i32
  %v1644 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1643)
  %v1645 = bitcast i32 %v1644 to float
  %v1646 = call float @llvm.maxnum.f32(float %v1642, float %v1645)
  %v1647 = bitcast float %v1646 to i32
  %v1648 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1647)
  %v1649 = bitcast i32 %v1648 to float
  %v1650 = call float @llvm.maxnum.f32(float %v1646, float %v1649)
  %v1651 = bitcast float %v1650 to i32
  %v1652 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1651)
  %v1653 = bitcast i32 %v1652 to float
  %v1654 = call float @llvm.maxnum.f32(float %v1650, float %v1653)
  %v1655 = bitcast float %v1654 to i32
  %v1656 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1655)
  %v1657 = bitcast i32 %v1656 to float
  %v1658 = call float @llvm.maxnum.f32(float %v1654, float %v1657)
  %v1659 = add i32 %half, 12
  br i1 %is_c0, label %wmx_0_6_lo, label %wmx_n_0_6_lo
wmx_0_6_lo:
  %v1660 = add i32 %w32, %v1659
  %v1661 = zext i32 %v1660 to i64
  %v1662 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1661
  store float %v1658, ptr addrspace(3) %v1662, align 4
  br label %wmx_n_0_6_lo
wmx_n_0_6_lo:
  %v1663 = extractelement <8 x float> %fg0_lo, i32 7
  %v1664 = extractelement <8 x float> %fu0_lo, i32 7
  %v1665 = call float @w12_swiglu_clamp_f32(float %v1663, float %v1664, float %clamp_lim)
  %v1666 = call float @llvm.fabs.f32(float %v1665)
  %v1667 = bitcast float %v1666 to i32
  %v1668 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1667)
  %v1669 = bitcast i32 %v1668 to float
  %v1670 = call float @llvm.maxnum.f32(float %v1666, float %v1669)
  %v1671 = bitcast float %v1670 to i32
  %v1672 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1671)
  %v1673 = bitcast i32 %v1672 to float
  %v1674 = call float @llvm.maxnum.f32(float %v1670, float %v1673)
  %v1675 = bitcast float %v1674 to i32
  %v1676 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1675)
  %v1677 = bitcast i32 %v1676 to float
  %v1678 = call float @llvm.maxnum.f32(float %v1674, float %v1677)
  %v1679 = bitcast float %v1678 to i32
  %v1680 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1679)
  %v1681 = bitcast i32 %v1680 to float
  %v1682 = call float @llvm.maxnum.f32(float %v1678, float %v1681)
  %v1683 = add i32 %half, 14
  br i1 %is_c0, label %wmx_0_7_lo, label %wmx_n_0_7_lo
wmx_0_7_lo:
  %v1684 = add i32 %w32, %v1683
  %v1685 = zext i32 %v1684 to i64
  %v1686 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1685
  store float %v1682, ptr addrspace(3) %v1686, align 4
  br label %wmx_n_0_7_lo
wmx_n_0_7_lo:
  call void @llvm.amdgcn.s.barrier()
  %ok_0_0_lo = icmp ult i32 %v1515, %B
  br i1 %ok_0_0_lo, label %st_0_0_lo, label %nx_0_0_lo
st_0_0_lo:
  %v1687 = zext i32 %v1515 to i64
  %v1688 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1687
  %v1689 = load float, ptr addrspace(3) %v1688, align 4
  %v1690 = add i64 %v1687, 32
  %v1691 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1690
  %v1692 = load float, ptr addrspace(3) %v1691, align 4
  %v1693 = call float @llvm.maxnum.f32(float %v1689, float %v1692)
  %v1694 = add i64 %v1687, 64
  %v1695 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1694
  %v1696 = load float, ptr addrspace(3) %v1695, align 4
  %v1697 = call float @llvm.maxnum.f32(float %v1693, float %v1696)
  %v1698 = add i64 %v1687, 96
  %v1699 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1698
  %v1700 = load float, ptr addrspace(3) %v1699, align 4
  %v1701 = call float @llvm.maxnum.f32(float %v1697, float %v1700)
  %v1702 = fdiv float %v1701, 127.0
  %v1703 = fcmp ogt float %v1701, 0.0
  %v1704 = fdiv float 127.0, %v1701
  %v1705 = select i1 %v1703, float %v1704, float 0.0
  %v1706 = fmul float %v1497, %v1705
  %v1707 = call float @llvm.rint.f32(float %v1706)
  %v1708 = call float @llvm.maxnum.f32(float %v1707, float -127.0)
  %v1709 = call float @llvm.minnum.f32(float %v1708, float 127.0)
  %v1710 = fptosi float %v1709 to i8
  br i1 %row_ok, label %sq_0_0_lo, label %scchk_0_0_lo
sq_0_0_lo:
  %v1711 = mul i64 %v1687, %M64
  %v1712 = add i64 %v1711, %row64
  %v1713 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1712
  store i8 %v1710, ptr addrspace(1) %v1713, align 1
  br label %scchk_0_0_lo
scchk_0_0_lo:
  br i1 %is_w0c0, label %sm_0_0_lo, label %nx_0_0_lo
sm_0_0_lo:
  %v1714 = add i64 %m64_sc_off, %v1687
  %v1715 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1714
  store float %v1702, ptr addrspace(1) %v1715, align 4
  br label %nx_0_0_lo
nx_0_0_lo:
  %ok_0_1_lo = icmp ult i32 %v1539, %B
  br i1 %ok_0_1_lo, label %st_0_1_lo, label %nx_0_1_lo
st_0_1_lo:
  %v1716 = zext i32 %v1539 to i64
  %v1717 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1716
  %v1718 = load float, ptr addrspace(3) %v1717, align 4
  %v1719 = add i64 %v1716, 32
  %v1720 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1719
  %v1721 = load float, ptr addrspace(3) %v1720, align 4
  %v1722 = call float @llvm.maxnum.f32(float %v1718, float %v1721)
  %v1723 = add i64 %v1716, 64
  %v1724 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1723
  %v1725 = load float, ptr addrspace(3) %v1724, align 4
  %v1726 = call float @llvm.maxnum.f32(float %v1722, float %v1725)
  %v1727 = add i64 %v1716, 96
  %v1728 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1727
  %v1729 = load float, ptr addrspace(3) %v1728, align 4
  %v1730 = call float @llvm.maxnum.f32(float %v1726, float %v1729)
  %v1731 = fdiv float %v1730, 127.0
  %v1732 = fcmp ogt float %v1730, 0.0
  %v1733 = fdiv float 127.0, %v1730
  %v1734 = select i1 %v1732, float %v1733, float 0.0
  %v1735 = fmul float %v1521, %v1734
  %v1736 = call float @llvm.rint.f32(float %v1735)
  %v1737 = call float @llvm.maxnum.f32(float %v1736, float -127.0)
  %v1738 = call float @llvm.minnum.f32(float %v1737, float 127.0)
  %v1739 = fptosi float %v1738 to i8
  br i1 %row_ok, label %sq_0_1_lo, label %scchk_0_1_lo
sq_0_1_lo:
  %v1740 = mul i64 %v1716, %M64
  %v1741 = add i64 %v1740, %row64
  %v1742 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1741
  store i8 %v1739, ptr addrspace(1) %v1742, align 1
  br label %scchk_0_1_lo
scchk_0_1_lo:
  br i1 %is_w0c0, label %sm_0_1_lo, label %nx_0_1_lo
sm_0_1_lo:
  %v1743 = add i64 %m64_sc_off, %v1716
  %v1744 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1743
  store float %v1731, ptr addrspace(1) %v1744, align 4
  br label %nx_0_1_lo
nx_0_1_lo:
  %ok_0_2_lo = icmp ult i32 %v1563, %B
  br i1 %ok_0_2_lo, label %st_0_2_lo, label %nx_0_2_lo
st_0_2_lo:
  %v1745 = zext i32 %v1563 to i64
  %v1746 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1745
  %v1747 = load float, ptr addrspace(3) %v1746, align 4
  %v1748 = add i64 %v1745, 32
  %v1749 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1748
  %v1750 = load float, ptr addrspace(3) %v1749, align 4
  %v1751 = call float @llvm.maxnum.f32(float %v1747, float %v1750)
  %v1752 = add i64 %v1745, 64
  %v1753 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1752
  %v1754 = load float, ptr addrspace(3) %v1753, align 4
  %v1755 = call float @llvm.maxnum.f32(float %v1751, float %v1754)
  %v1756 = add i64 %v1745, 96
  %v1757 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1756
  %v1758 = load float, ptr addrspace(3) %v1757, align 4
  %v1759 = call float @llvm.maxnum.f32(float %v1755, float %v1758)
  %v1760 = fdiv float %v1759, 127.0
  %v1761 = fcmp ogt float %v1759, 0.0
  %v1762 = fdiv float 127.0, %v1759
  %v1763 = select i1 %v1761, float %v1762, float 0.0
  %v1764 = fmul float %v1545, %v1763
  %v1765 = call float @llvm.rint.f32(float %v1764)
  %v1766 = call float @llvm.maxnum.f32(float %v1765, float -127.0)
  %v1767 = call float @llvm.minnum.f32(float %v1766, float 127.0)
  %v1768 = fptosi float %v1767 to i8
  br i1 %row_ok, label %sq_0_2_lo, label %scchk_0_2_lo
sq_0_2_lo:
  %v1769 = mul i64 %v1745, %M64
  %v1770 = add i64 %v1769, %row64
  %v1771 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1770
  store i8 %v1768, ptr addrspace(1) %v1771, align 1
  br label %scchk_0_2_lo
scchk_0_2_lo:
  br i1 %is_w0c0, label %sm_0_2_lo, label %nx_0_2_lo
sm_0_2_lo:
  %v1772 = add i64 %m64_sc_off, %v1745
  %v1773 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1772
  store float %v1760, ptr addrspace(1) %v1773, align 4
  br label %nx_0_2_lo
nx_0_2_lo:
  %ok_0_3_lo = icmp ult i32 %v1587, %B
  br i1 %ok_0_3_lo, label %st_0_3_lo, label %nx_0_3_lo
st_0_3_lo:
  %v1774 = zext i32 %v1587 to i64
  %v1775 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1774
  %v1776 = load float, ptr addrspace(3) %v1775, align 4
  %v1777 = add i64 %v1774, 32
  %v1778 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1777
  %v1779 = load float, ptr addrspace(3) %v1778, align 4
  %v1780 = call float @llvm.maxnum.f32(float %v1776, float %v1779)
  %v1781 = add i64 %v1774, 64
  %v1782 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1781
  %v1783 = load float, ptr addrspace(3) %v1782, align 4
  %v1784 = call float @llvm.maxnum.f32(float %v1780, float %v1783)
  %v1785 = add i64 %v1774, 96
  %v1786 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1785
  %v1787 = load float, ptr addrspace(3) %v1786, align 4
  %v1788 = call float @llvm.maxnum.f32(float %v1784, float %v1787)
  %v1789 = fdiv float %v1788, 127.0
  %v1790 = fcmp ogt float %v1788, 0.0
  %v1791 = fdiv float 127.0, %v1788
  %v1792 = select i1 %v1790, float %v1791, float 0.0
  %v1793 = fmul float %v1569, %v1792
  %v1794 = call float @llvm.rint.f32(float %v1793)
  %v1795 = call float @llvm.maxnum.f32(float %v1794, float -127.0)
  %v1796 = call float @llvm.minnum.f32(float %v1795, float 127.0)
  %v1797 = fptosi float %v1796 to i8
  br i1 %row_ok, label %sq_0_3_lo, label %scchk_0_3_lo
sq_0_3_lo:
  %v1798 = mul i64 %v1774, %M64
  %v1799 = add i64 %v1798, %row64
  %v1800 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1799
  store i8 %v1797, ptr addrspace(1) %v1800, align 1
  br label %scchk_0_3_lo
scchk_0_3_lo:
  br i1 %is_w0c0, label %sm_0_3_lo, label %nx_0_3_lo
sm_0_3_lo:
  %v1801 = add i64 %m64_sc_off, %v1774
  %v1802 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1801
  store float %v1789, ptr addrspace(1) %v1802, align 4
  br label %nx_0_3_lo
nx_0_3_lo:
  %ok_0_4_lo = icmp ult i32 %v1611, %B
  br i1 %ok_0_4_lo, label %st_0_4_lo, label %nx_0_4_lo
st_0_4_lo:
  %v1803 = zext i32 %v1611 to i64
  %v1804 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1803
  %v1805 = load float, ptr addrspace(3) %v1804, align 4
  %v1806 = add i64 %v1803, 32
  %v1807 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1806
  %v1808 = load float, ptr addrspace(3) %v1807, align 4
  %v1809 = call float @llvm.maxnum.f32(float %v1805, float %v1808)
  %v1810 = add i64 %v1803, 64
  %v1811 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1810
  %v1812 = load float, ptr addrspace(3) %v1811, align 4
  %v1813 = call float @llvm.maxnum.f32(float %v1809, float %v1812)
  %v1814 = add i64 %v1803, 96
  %v1815 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1814
  %v1816 = load float, ptr addrspace(3) %v1815, align 4
  %v1817 = call float @llvm.maxnum.f32(float %v1813, float %v1816)
  %v1818 = fdiv float %v1817, 127.0
  %v1819 = fcmp ogt float %v1817, 0.0
  %v1820 = fdiv float 127.0, %v1817
  %v1821 = select i1 %v1819, float %v1820, float 0.0
  %v1822 = fmul float %v1593, %v1821
  %v1823 = call float @llvm.rint.f32(float %v1822)
  %v1824 = call float @llvm.maxnum.f32(float %v1823, float -127.0)
  %v1825 = call float @llvm.minnum.f32(float %v1824, float 127.0)
  %v1826 = fptosi float %v1825 to i8
  br i1 %row_ok, label %sq_0_4_lo, label %scchk_0_4_lo
sq_0_4_lo:
  %v1827 = mul i64 %v1803, %M64
  %v1828 = add i64 %v1827, %row64
  %v1829 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1828
  store i8 %v1826, ptr addrspace(1) %v1829, align 1
  br label %scchk_0_4_lo
scchk_0_4_lo:
  br i1 %is_w0c0, label %sm_0_4_lo, label %nx_0_4_lo
sm_0_4_lo:
  %v1830 = add i64 %m64_sc_off, %v1803
  %v1831 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1830
  store float %v1818, ptr addrspace(1) %v1831, align 4
  br label %nx_0_4_lo
nx_0_4_lo:
  %ok_0_5_lo = icmp ult i32 %v1635, %B
  br i1 %ok_0_5_lo, label %st_0_5_lo, label %nx_0_5_lo
st_0_5_lo:
  %v1832 = zext i32 %v1635 to i64
  %v1833 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1832
  %v1834 = load float, ptr addrspace(3) %v1833, align 4
  %v1835 = add i64 %v1832, 32
  %v1836 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1835
  %v1837 = load float, ptr addrspace(3) %v1836, align 4
  %v1838 = call float @llvm.maxnum.f32(float %v1834, float %v1837)
  %v1839 = add i64 %v1832, 64
  %v1840 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1839
  %v1841 = load float, ptr addrspace(3) %v1840, align 4
  %v1842 = call float @llvm.maxnum.f32(float %v1838, float %v1841)
  %v1843 = add i64 %v1832, 96
  %v1844 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1843
  %v1845 = load float, ptr addrspace(3) %v1844, align 4
  %v1846 = call float @llvm.maxnum.f32(float %v1842, float %v1845)
  %v1847 = fdiv float %v1846, 127.0
  %v1848 = fcmp ogt float %v1846, 0.0
  %v1849 = fdiv float 127.0, %v1846
  %v1850 = select i1 %v1848, float %v1849, float 0.0
  %v1851 = fmul float %v1617, %v1850
  %v1852 = call float @llvm.rint.f32(float %v1851)
  %v1853 = call float @llvm.maxnum.f32(float %v1852, float -127.0)
  %v1854 = call float @llvm.minnum.f32(float %v1853, float 127.0)
  %v1855 = fptosi float %v1854 to i8
  br i1 %row_ok, label %sq_0_5_lo, label %scchk_0_5_lo
sq_0_5_lo:
  %v1856 = mul i64 %v1832, %M64
  %v1857 = add i64 %v1856, %row64
  %v1858 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1857
  store i8 %v1855, ptr addrspace(1) %v1858, align 1
  br label %scchk_0_5_lo
scchk_0_5_lo:
  br i1 %is_w0c0, label %sm_0_5_lo, label %nx_0_5_lo
sm_0_5_lo:
  %v1859 = add i64 %m64_sc_off, %v1832
  %v1860 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1859
  store float %v1847, ptr addrspace(1) %v1860, align 4
  br label %nx_0_5_lo
nx_0_5_lo:
  %ok_0_6_lo = icmp ult i32 %v1659, %B
  br i1 %ok_0_6_lo, label %st_0_6_lo, label %nx_0_6_lo
st_0_6_lo:
  %v1861 = zext i32 %v1659 to i64
  %v1862 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1861
  %v1863 = load float, ptr addrspace(3) %v1862, align 4
  %v1864 = add i64 %v1861, 32
  %v1865 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1864
  %v1866 = load float, ptr addrspace(3) %v1865, align 4
  %v1867 = call float @llvm.maxnum.f32(float %v1863, float %v1866)
  %v1868 = add i64 %v1861, 64
  %v1869 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1868
  %v1870 = load float, ptr addrspace(3) %v1869, align 4
  %v1871 = call float @llvm.maxnum.f32(float %v1867, float %v1870)
  %v1872 = add i64 %v1861, 96
  %v1873 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1872
  %v1874 = load float, ptr addrspace(3) %v1873, align 4
  %v1875 = call float @llvm.maxnum.f32(float %v1871, float %v1874)
  %v1876 = fdiv float %v1875, 127.0
  %v1877 = fcmp ogt float %v1875, 0.0
  %v1878 = fdiv float 127.0, %v1875
  %v1879 = select i1 %v1877, float %v1878, float 0.0
  %v1880 = fmul float %v1641, %v1879
  %v1881 = call float @llvm.rint.f32(float %v1880)
  %v1882 = call float @llvm.maxnum.f32(float %v1881, float -127.0)
  %v1883 = call float @llvm.minnum.f32(float %v1882, float 127.0)
  %v1884 = fptosi float %v1883 to i8
  br i1 %row_ok, label %sq_0_6_lo, label %scchk_0_6_lo
sq_0_6_lo:
  %v1885 = mul i64 %v1861, %M64
  %v1886 = add i64 %v1885, %row64
  %v1887 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1886
  store i8 %v1884, ptr addrspace(1) %v1887, align 1
  br label %scchk_0_6_lo
scchk_0_6_lo:
  br i1 %is_w0c0, label %sm_0_6_lo, label %nx_0_6_lo
sm_0_6_lo:
  %v1888 = add i64 %m64_sc_off, %v1861
  %v1889 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1888
  store float %v1876, ptr addrspace(1) %v1889, align 4
  br label %nx_0_6_lo
nx_0_6_lo:
  %ok_0_7_lo = icmp ult i32 %v1683, %B
  br i1 %ok_0_7_lo, label %st_0_7_lo, label %nx_0_7_lo
st_0_7_lo:
  %v1890 = zext i32 %v1683 to i64
  %v1891 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1890
  %v1892 = load float, ptr addrspace(3) %v1891, align 4
  %v1893 = add i64 %v1890, 32
  %v1894 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1893
  %v1895 = load float, ptr addrspace(3) %v1894, align 4
  %v1896 = call float @llvm.maxnum.f32(float %v1892, float %v1895)
  %v1897 = add i64 %v1890, 64
  %v1898 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1897
  %v1899 = load float, ptr addrspace(3) %v1898, align 4
  %v1900 = call float @llvm.maxnum.f32(float %v1896, float %v1899)
  %v1901 = add i64 %v1890, 96
  %v1902 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq1m_lds, i64 %v1901
  %v1903 = load float, ptr addrspace(3) %v1902, align 4
  %v1904 = call float @llvm.maxnum.f32(float %v1900, float %v1903)
  %v1905 = fdiv float %v1904, 127.0
  %v1906 = fcmp ogt float %v1904, 0.0
  %v1907 = fdiv float 127.0, %v1904
  %v1908 = select i1 %v1906, float %v1907, float 0.0
  %v1909 = fmul float %v1665, %v1908
  %v1910 = call float @llvm.rint.f32(float %v1909)
  %v1911 = call float @llvm.maxnum.f32(float %v1910, float -127.0)
  %v1912 = call float @llvm.minnum.f32(float %v1911, float 127.0)
  %v1913 = fptosi float %v1912 to i8
  br i1 %row_ok, label %sq_0_7_lo, label %scchk_0_7_lo
sq_0_7_lo:
  %v1914 = mul i64 %v1890, %M64
  %v1915 = add i64 %v1914, %row64
  %v1916 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1915
  store i8 %v1913, ptr addrspace(1) %v1916, align 1
  br label %scchk_0_7_lo
scchk_0_7_lo:
  br i1 %is_w0c0, label %sm_0_7_lo, label %nx_0_7_lo
sm_0_7_lo:
  %v1917 = add i64 %m64_sc_off, %v1890
  %v1918 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1917
  store float %v1905, ptr addrspace(1) %v1918, align 4
  br label %nx_0_7_lo
nx_0_7_lo:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_moe_gu_swiglu_iq2xxs_wmma32_i8_w32 — Mega-MoE IQ2XXS GU+SwiGLU (Q8_256 -> Q8_64)
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xxs_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, i32 %B_tot, float %clamp_lim) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %ks_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 69824
  %tid64  = zext i32 %tid to i64
  %t128   = add i64 %tid64, 128
  %t256   = add i64 %tid64, 256
  %pg0    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %luts, i64 %tid64
  %pg1    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %luts, i64 %t128
  %pk0    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %vg0    = load <2 x i32>, ptr addrspace(1) %pg0, align 8
  %vg1    = load <2 x i32>, ptr addrspace(1) %pg1, align 8
  %vk0    = load <2 x i32>, ptr addrspace(1) %pk0, align 8
  %dg0    = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %tid64
  %dg1    = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %t128
  %dk0    = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %t256
  store <2 x i32> %vg0, ptr addrspace(3) %dg0, align 8
  store <2 x i32> %vg1, ptr addrspace(3) %dg1, align 8
  store <2 x i32> %vk0, ptr addrspace(3) %dk0, align 8
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wg_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_u    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %wu_u64  = load i64, ptr addrspace(1) %dp_u, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %mid_u64 = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wg      = inttoptr i64 %wg_u64 to ptr addrspace(1)
  %Wu      = inttoptr i64 %wu_u64 to ptr addrspace(1)
  %mid_out = inttoptr i64 %mid_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %has_hi  = icmp ugt i32 %B, 16
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64c  = zext i32 %b0_cl to i64
  %b1_64c  = zext i32 %b1_cl to i64
  %pt0     = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b0_64c
  %t0_32   = load i32, ptr addrspace(1) %pt0, align 4
  %pt1     = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b1_64c
  %t1_32   = load i32, ptr addrspace(1) %pt1, align 4
  %t0_64   = zext i32 %t0_32 to i64
  %t1_64   = zext i32 %t1_32 to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %B_tot64 = zext i32 %B_tot to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 66
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off
  %m32_off = shl i64 %M64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %m32_off
  %mblk64  = zext i32 %mblk to i64
  %m64_sc_off = shl i64 %mblk64, 5
  %is_c0   = icmp eq i32 %l16, 0
  %is_w0   = icmp eq i32 %wave, 0
  %is_w0c0 = and i1 %is_w0, %is_c0
  %w32     = shl i32 %wave, 5
  %hx8     = xor i32 %lane, 8
  %hp_x8   = shl i32 %hx8, 2
  %hx4     = xor i32 %lane, 4
  %hp_x4   = shl i32 %hx4, 2
  %hx2     = xor i32 %lane, 2
  %hp_x2   = shl i32 %hx2, 2
  %hx1     = xor i32 %lane, 1
  %hp_x1   = shl i32 %hx1, 2
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi = phi i32 [ 0, %entry ], [ %bi_hi_n, %bloop_hi_end ]
  %fg0_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fg0_hi_n, %bloop_hi_end ]
  %fu0_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fu0_hi_n, %bloop_hi_end ]
  %fg1_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fg1_hi_n, %bloop_hi_end ]
  %fu1_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fu1_hi_n, %bloop_hi_end ]
  %cbi_hi = icmp ult i32 %bi_hi, %nb
  br i1 %cbi_hi, label %bbody_hi, label %store_hi

bbody_hi:
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 66
  %blkg_hi = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_hi
  %blku_hi = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %gd0_hi = call float @w4_load_f16(ptr addrspace(1) %blkg_hi)
  %ud0_hi = call float @w4_load_f16(ptr addrspace(1) %blku_hi)
  %gd_hi  = fmul float %gd0_hi, 1.250000e-01
  %ud_hi  = fmul float %ud0_hi, 1.250000e-01
  br label %sloop_hi

sloop_hi:
  %ib_hi = phi i32 [ 0, %bbody_hi ], [ %ib_hi_n, %sloop_hi ]
  %ig0_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %ig0_hi_n, %sloop_hi ]
  %iu0_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %iu0_hi_n, %sloop_hi ]
  %ig1_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %ig1_hi_n, %sloop_hi ]
  %iu1_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %iu1_hi_n, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %v1 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %v2 = getelementptr inbounds i8, ptr addrspace(1) %v1, i64 16
  %v3 = load <4 x i32>, ptr addrspace(1) %v1, align 16
  %v4 = load <4 x i32>, ptr addrspace(1) %v2, align 16
  %v5 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %v6 = getelementptr inbounds i8, ptr addrspace(1) %v5, i64 16
  %v7 = load <4 x i32>, ptr addrspace(1) %v5, align 16
  %v8 = load <4 x i32>, ptr addrspace(1) %v6, align 16
  %v9 = shl i64 %ib64_hi, 3
  %v10 = add i64 %v9, 2
  %v11 = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %v10
  %v12 = load <2 x i32>, ptr addrspace(1) %v11, align 2
  %v13 = extractelement <2 x i32> %v12, i32 0
  %v14 = extractelement <2 x i32> %v12, i32 1
  %v15 = lshr i32 %v14, 28
  %v16 = shl i32 %v15, 1
  %v17 = or i32 %v16, 1
  %v18 = and i32 %v13, 255
  %v19 = and i32 %v14, 127
  %v20 = zext i32 %v18 to i64
  %v21 = zext i32 %v19 to i64
  %v22 = add i64 %v21, 256
  %v23 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v20
  %v24 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v22
  %v25 = load <2 x i32>, ptr addrspace(3) %v23, align 8
  %v26 = load <2 x i32>, ptr addrspace(3) %v24, align 8
  %v27 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v25, <2 x i32> %v26)
  %v28 = lshr i32 %v13, 8
  %v29 = and i32 %v28, 255
  %v30 = lshr i32 %v14, 7
  %v31 = and i32 %v30, 127
  %v32 = zext i32 %v29 to i64
  %v33 = zext i32 %v31 to i64
  %v34 = add i64 %v33, 256
  %v35 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v32
  %v36 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v34
  %v37 = load <2 x i32>, ptr addrspace(3) %v35, align 8
  %v38 = load <2 x i32>, ptr addrspace(3) %v36, align 8
  %v39 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v37, <2 x i32> %v38)
  %v40 = lshr i32 %v13, 16
  %v41 = and i32 %v40, 255
  %v42 = lshr i32 %v14, 14
  %v43 = and i32 %v42, 127
  %v44 = zext i32 %v41 to i64
  %v45 = zext i32 %v43 to i64
  %v46 = add i64 %v45, 256
  %v47 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v44
  %v48 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v46
  %v49 = load <2 x i32>, ptr addrspace(3) %v47, align 8
  %v50 = load <2 x i32>, ptr addrspace(3) %v48, align 8
  %v51 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v49, <2 x i32> %v50)
  %v52 = lshr i32 %v13, 24
  %v53 = lshr i32 %v14, 21
  %v54 = and i32 %v53, 127
  %v55 = zext i32 %v52 to i64
  %v56 = zext i32 %v54 to i64
  %v57 = add i64 %v56, 256
  %v58 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v55
  %v59 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v57
  %v60 = load <2 x i32>, ptr addrspace(3) %v58, align 8
  %v61 = load <2 x i32>, ptr addrspace(3) %v59, align 8
  %v62 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v60, <2 x i32> %v61)
  %v63 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v27, <2 x i32> %v39)
  %v64 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v51, <2 x i32> %v62)
  %v65 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v3, i1 true, <4 x i32> %v63, <8 x i32> zeroinitializer, i1 false)
  %v66 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v4, i1 true, <4 x i32> %v64, <8 x i32> %v65, i1 false)
  %ig0_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig0_hi, <8 x i32> %v66, i32 %v17)
  %v67 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v7, i1 true, <4 x i32> %v63, <8 x i32> zeroinitializer, i1 false)
  %v68 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v8, i1 true, <4 x i32> %v64, <8 x i32> %v67, i1 false)
  %ig1_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig1_hi, <8 x i32> %v68, i32 %v17)
  %v69 = shl i64 %ib64_hi, 3
  %v70 = add i64 %v69, 2
  %v71 = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %v70
  %v72 = load <2 x i32>, ptr addrspace(1) %v71, align 2
  %v73 = extractelement <2 x i32> %v72, i32 0
  %v74 = extractelement <2 x i32> %v72, i32 1
  %v75 = lshr i32 %v74, 28
  %v76 = shl i32 %v75, 1
  %v77 = or i32 %v76, 1
  %v78 = and i32 %v73, 255
  %v79 = and i32 %v74, 127
  %v80 = zext i32 %v78 to i64
  %v81 = zext i32 %v79 to i64
  %v82 = add i64 %v81, 256
  %v83 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v80
  %v84 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v82
  %v85 = load <2 x i32>, ptr addrspace(3) %v83, align 8
  %v86 = load <2 x i32>, ptr addrspace(3) %v84, align 8
  %v87 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v85, <2 x i32> %v86)
  %v88 = lshr i32 %v73, 8
  %v89 = and i32 %v88, 255
  %v90 = lshr i32 %v74, 7
  %v91 = and i32 %v90, 127
  %v92 = zext i32 %v89 to i64
  %v93 = zext i32 %v91 to i64
  %v94 = add i64 %v93, 256
  %v95 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v92
  %v96 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v94
  %v97 = load <2 x i32>, ptr addrspace(3) %v95, align 8
  %v98 = load <2 x i32>, ptr addrspace(3) %v96, align 8
  %v99 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v97, <2 x i32> %v98)
  %v100 = lshr i32 %v73, 16
  %v101 = and i32 %v100, 255
  %v102 = lshr i32 %v74, 14
  %v103 = and i32 %v102, 127
  %v104 = zext i32 %v101 to i64
  %v105 = zext i32 %v103 to i64
  %v106 = add i64 %v105, 256
  %v107 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v104
  %v108 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v106
  %v109 = load <2 x i32>, ptr addrspace(3) %v107, align 8
  %v110 = load <2 x i32>, ptr addrspace(3) %v108, align 8
  %v111 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v109, <2 x i32> %v110)
  %v112 = lshr i32 %v73, 24
  %v113 = lshr i32 %v74, 21
  %v114 = and i32 %v113, 127
  %v115 = zext i32 %v112 to i64
  %v116 = zext i32 %v114 to i64
  %v117 = add i64 %v116, 256
  %v118 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v115
  %v119 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v117
  %v120 = load <2 x i32>, ptr addrspace(3) %v118, align 8
  %v121 = load <2 x i32>, ptr addrspace(3) %v119, align 8
  %v122 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v120, <2 x i32> %v121)
  %v123 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v87, <2 x i32> %v99)
  %v124 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v111, <2 x i32> %v122)
  %v125 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v3, i1 true, <4 x i32> %v123, <8 x i32> zeroinitializer, i1 false)
  %v126 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v4, i1 true, <4 x i32> %v124, <8 x i32> %v125, i1 false)
  %iu0_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu0_hi, <8 x i32> %v126, i32 %v77)
  %v127 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v7, i1 true, <4 x i32> %v123, <8 x i32> zeroinitializer, i1 false)
  %v128 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v8, i1 true, <4 x i32> %v124, <8 x i32> %v127, i1 false)
  %iu1_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu1_hi, <8 x i32> %v128, i32 %v77)
  %ib_hi_n = add i32 %ib_hi, 1
  %ib_hi_c = icmp ult i32 %ib_hi_n, 8
  br i1 %ib_hi_c, label %sloop_hi, label %bloop_hi_end

bloop_hi_end:
  %bi_r_hi = mul i64 %bi64_hi, %B_tot64
  %v129 = add i64 %bi_r_hi, %t0_64
  %v130 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v129
  %v131 = load float, ptr addrspace(1) %v130, align 4
  %v132 = bitcast float %v131 to i32
  %v133 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v132)
  %v134 = bitcast i32 %v133 to float
  %v135 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v132)
  %v136 = bitcast i32 %v135 to float
  %v137 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v132)
  %v138 = bitcast i32 %v137 to float
  %v139 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v132)
  %v140 = bitcast i32 %v139 to float
  %v141 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v132)
  %v142 = bitcast i32 %v141 to float
  %v143 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v132)
  %v144 = bitcast i32 %v143 to float
  %v145 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v132)
  %v146 = bitcast i32 %v145 to float
  %v147 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v132)
  %v148 = bitcast i32 %v147 to float
  %v149 = extractelement <8 x i32> %ig0_hi_n, i32 0
  %v150 = sitofp i32 %v149 to float
  %v151 = fmul float %v134, %gd_hi
  %v152 = extractelement <8 x float> %fg0_hi, i32 0
  %v153 = call float @llvm.fma.f32(float %v151, float %v150, float %v152)
  %v154 = insertelement <8 x float> %fg0_hi, float %v153, i32 0
  %v155 = extractelement <8 x i32> %ig0_hi_n, i32 1
  %v156 = sitofp i32 %v155 to float
  %v157 = fmul float %v136, %gd_hi
  %v158 = extractelement <8 x float> %v154, i32 1
  %v159 = call float @llvm.fma.f32(float %v157, float %v156, float %v158)
  %v160 = insertelement <8 x float> %v154, float %v159, i32 1
  %v161 = extractelement <8 x i32> %ig0_hi_n, i32 2
  %v162 = sitofp i32 %v161 to float
  %v163 = fmul float %v138, %gd_hi
  %v164 = extractelement <8 x float> %v160, i32 2
  %v165 = call float @llvm.fma.f32(float %v163, float %v162, float %v164)
  %v166 = insertelement <8 x float> %v160, float %v165, i32 2
  %v167 = extractelement <8 x i32> %ig0_hi_n, i32 3
  %v168 = sitofp i32 %v167 to float
  %v169 = fmul float %v140, %gd_hi
  %v170 = extractelement <8 x float> %v166, i32 3
  %v171 = call float @llvm.fma.f32(float %v169, float %v168, float %v170)
  %v172 = insertelement <8 x float> %v166, float %v171, i32 3
  %v173 = extractelement <8 x i32> %ig0_hi_n, i32 4
  %v174 = sitofp i32 %v173 to float
  %v175 = fmul float %v142, %gd_hi
  %v176 = extractelement <8 x float> %v172, i32 4
  %v177 = call float @llvm.fma.f32(float %v175, float %v174, float %v176)
  %v178 = insertelement <8 x float> %v172, float %v177, i32 4
  %v179 = extractelement <8 x i32> %ig0_hi_n, i32 5
  %v180 = sitofp i32 %v179 to float
  %v181 = fmul float %v144, %gd_hi
  %v182 = extractelement <8 x float> %v178, i32 5
  %v183 = call float @llvm.fma.f32(float %v181, float %v180, float %v182)
  %v184 = insertelement <8 x float> %v178, float %v183, i32 5
  %v185 = extractelement <8 x i32> %ig0_hi_n, i32 6
  %v186 = sitofp i32 %v185 to float
  %v187 = fmul float %v146, %gd_hi
  %v188 = extractelement <8 x float> %v184, i32 6
  %v189 = call float @llvm.fma.f32(float %v187, float %v186, float %v188)
  %v190 = insertelement <8 x float> %v184, float %v189, i32 6
  %v191 = extractelement <8 x i32> %ig0_hi_n, i32 7
  %v192 = sitofp i32 %v191 to float
  %v193 = fmul float %v148, %gd_hi
  %v194 = extractelement <8 x float> %v190, i32 7
  %v195 = call float @llvm.fma.f32(float %v193, float %v192, float %v194)
  %v196 = insertelement <8 x float> %v190, float %v195, i32 7
  %fg0_hi_n = bitcast <8 x float> %v196 to <8 x float>
  %v197 = extractelement <8 x i32> %iu0_hi_n, i32 0
  %v198 = sitofp i32 %v197 to float
  %v199 = fmul float %v134, %ud_hi
  %v200 = extractelement <8 x float> %fu0_hi, i32 0
  %v201 = call float @llvm.fma.f32(float %v199, float %v198, float %v200)
  %v202 = insertelement <8 x float> %fu0_hi, float %v201, i32 0
  %v203 = extractelement <8 x i32> %iu0_hi_n, i32 1
  %v204 = sitofp i32 %v203 to float
  %v205 = fmul float %v136, %ud_hi
  %v206 = extractelement <8 x float> %v202, i32 1
  %v207 = call float @llvm.fma.f32(float %v205, float %v204, float %v206)
  %v208 = insertelement <8 x float> %v202, float %v207, i32 1
  %v209 = extractelement <8 x i32> %iu0_hi_n, i32 2
  %v210 = sitofp i32 %v209 to float
  %v211 = fmul float %v138, %ud_hi
  %v212 = extractelement <8 x float> %v208, i32 2
  %v213 = call float @llvm.fma.f32(float %v211, float %v210, float %v212)
  %v214 = insertelement <8 x float> %v208, float %v213, i32 2
  %v215 = extractelement <8 x i32> %iu0_hi_n, i32 3
  %v216 = sitofp i32 %v215 to float
  %v217 = fmul float %v140, %ud_hi
  %v218 = extractelement <8 x float> %v214, i32 3
  %v219 = call float @llvm.fma.f32(float %v217, float %v216, float %v218)
  %v220 = insertelement <8 x float> %v214, float %v219, i32 3
  %v221 = extractelement <8 x i32> %iu0_hi_n, i32 4
  %v222 = sitofp i32 %v221 to float
  %v223 = fmul float %v142, %ud_hi
  %v224 = extractelement <8 x float> %v220, i32 4
  %v225 = call float @llvm.fma.f32(float %v223, float %v222, float %v224)
  %v226 = insertelement <8 x float> %v220, float %v225, i32 4
  %v227 = extractelement <8 x i32> %iu0_hi_n, i32 5
  %v228 = sitofp i32 %v227 to float
  %v229 = fmul float %v144, %ud_hi
  %v230 = extractelement <8 x float> %v226, i32 5
  %v231 = call float @llvm.fma.f32(float %v229, float %v228, float %v230)
  %v232 = insertelement <8 x float> %v226, float %v231, i32 5
  %v233 = extractelement <8 x i32> %iu0_hi_n, i32 6
  %v234 = sitofp i32 %v233 to float
  %v235 = fmul float %v146, %ud_hi
  %v236 = extractelement <8 x float> %v232, i32 6
  %v237 = call float @llvm.fma.f32(float %v235, float %v234, float %v236)
  %v238 = insertelement <8 x float> %v232, float %v237, i32 6
  %v239 = extractelement <8 x i32> %iu0_hi_n, i32 7
  %v240 = sitofp i32 %v239 to float
  %v241 = fmul float %v148, %ud_hi
  %v242 = extractelement <8 x float> %v238, i32 7
  %v243 = call float @llvm.fma.f32(float %v241, float %v240, float %v242)
  %v244 = insertelement <8 x float> %v238, float %v243, i32 7
  %fu0_hi_n = bitcast <8 x float> %v244 to <8 x float>
  %v245 = add i64 %bi_r_hi, %t1_64
  %v246 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v245
  %v247 = load float, ptr addrspace(1) %v246, align 4
  %v248 = bitcast float %v247 to i32
  %v249 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v248)
  %v250 = bitcast i32 %v249 to float
  %v251 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v248)
  %v252 = bitcast i32 %v251 to float
  %v253 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v248)
  %v254 = bitcast i32 %v253 to float
  %v255 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v248)
  %v256 = bitcast i32 %v255 to float
  %v257 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v248)
  %v258 = bitcast i32 %v257 to float
  %v259 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v248)
  %v260 = bitcast i32 %v259 to float
  %v261 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v248)
  %v262 = bitcast i32 %v261 to float
  %v263 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v248)
  %v264 = bitcast i32 %v263 to float
  %v265 = extractelement <8 x i32> %ig1_hi_n, i32 0
  %v266 = sitofp i32 %v265 to float
  %v267 = fmul float %v250, %gd_hi
  %v268 = extractelement <8 x float> %fg1_hi, i32 0
  %v269 = call float @llvm.fma.f32(float %v267, float %v266, float %v268)
  %v270 = insertelement <8 x float> %fg1_hi, float %v269, i32 0
  %v271 = extractelement <8 x i32> %ig1_hi_n, i32 1
  %v272 = sitofp i32 %v271 to float
  %v273 = fmul float %v252, %gd_hi
  %v274 = extractelement <8 x float> %v270, i32 1
  %v275 = call float @llvm.fma.f32(float %v273, float %v272, float %v274)
  %v276 = insertelement <8 x float> %v270, float %v275, i32 1
  %v277 = extractelement <8 x i32> %ig1_hi_n, i32 2
  %v278 = sitofp i32 %v277 to float
  %v279 = fmul float %v254, %gd_hi
  %v280 = extractelement <8 x float> %v276, i32 2
  %v281 = call float @llvm.fma.f32(float %v279, float %v278, float %v280)
  %v282 = insertelement <8 x float> %v276, float %v281, i32 2
  %v283 = extractelement <8 x i32> %ig1_hi_n, i32 3
  %v284 = sitofp i32 %v283 to float
  %v285 = fmul float %v256, %gd_hi
  %v286 = extractelement <8 x float> %v282, i32 3
  %v287 = call float @llvm.fma.f32(float %v285, float %v284, float %v286)
  %v288 = insertelement <8 x float> %v282, float %v287, i32 3
  %v289 = extractelement <8 x i32> %ig1_hi_n, i32 4
  %v290 = sitofp i32 %v289 to float
  %v291 = fmul float %v258, %gd_hi
  %v292 = extractelement <8 x float> %v288, i32 4
  %v293 = call float @llvm.fma.f32(float %v291, float %v290, float %v292)
  %v294 = insertelement <8 x float> %v288, float %v293, i32 4
  %v295 = extractelement <8 x i32> %ig1_hi_n, i32 5
  %v296 = sitofp i32 %v295 to float
  %v297 = fmul float %v260, %gd_hi
  %v298 = extractelement <8 x float> %v294, i32 5
  %v299 = call float @llvm.fma.f32(float %v297, float %v296, float %v298)
  %v300 = insertelement <8 x float> %v294, float %v299, i32 5
  %v301 = extractelement <8 x i32> %ig1_hi_n, i32 6
  %v302 = sitofp i32 %v301 to float
  %v303 = fmul float %v262, %gd_hi
  %v304 = extractelement <8 x float> %v300, i32 6
  %v305 = call float @llvm.fma.f32(float %v303, float %v302, float %v304)
  %v306 = insertelement <8 x float> %v300, float %v305, i32 6
  %v307 = extractelement <8 x i32> %ig1_hi_n, i32 7
  %v308 = sitofp i32 %v307 to float
  %v309 = fmul float %v264, %gd_hi
  %v310 = extractelement <8 x float> %v306, i32 7
  %v311 = call float @llvm.fma.f32(float %v309, float %v308, float %v310)
  %v312 = insertelement <8 x float> %v306, float %v311, i32 7
  %fg1_hi_n = bitcast <8 x float> %v312 to <8 x float>
  %v313 = extractelement <8 x i32> %iu1_hi_n, i32 0
  %v314 = sitofp i32 %v313 to float
  %v315 = fmul float %v250, %ud_hi
  %v316 = extractelement <8 x float> %fu1_hi, i32 0
  %v317 = call float @llvm.fma.f32(float %v315, float %v314, float %v316)
  %v318 = insertelement <8 x float> %fu1_hi, float %v317, i32 0
  %v319 = extractelement <8 x i32> %iu1_hi_n, i32 1
  %v320 = sitofp i32 %v319 to float
  %v321 = fmul float %v252, %ud_hi
  %v322 = extractelement <8 x float> %v318, i32 1
  %v323 = call float @llvm.fma.f32(float %v321, float %v320, float %v322)
  %v324 = insertelement <8 x float> %v318, float %v323, i32 1
  %v325 = extractelement <8 x i32> %iu1_hi_n, i32 2
  %v326 = sitofp i32 %v325 to float
  %v327 = fmul float %v254, %ud_hi
  %v328 = extractelement <8 x float> %v324, i32 2
  %v329 = call float @llvm.fma.f32(float %v327, float %v326, float %v328)
  %v330 = insertelement <8 x float> %v324, float %v329, i32 2
  %v331 = extractelement <8 x i32> %iu1_hi_n, i32 3
  %v332 = sitofp i32 %v331 to float
  %v333 = fmul float %v256, %ud_hi
  %v334 = extractelement <8 x float> %v330, i32 3
  %v335 = call float @llvm.fma.f32(float %v333, float %v332, float %v334)
  %v336 = insertelement <8 x float> %v330, float %v335, i32 3
  %v337 = extractelement <8 x i32> %iu1_hi_n, i32 4
  %v338 = sitofp i32 %v337 to float
  %v339 = fmul float %v258, %ud_hi
  %v340 = extractelement <8 x float> %v336, i32 4
  %v341 = call float @llvm.fma.f32(float %v339, float %v338, float %v340)
  %v342 = insertelement <8 x float> %v336, float %v341, i32 4
  %v343 = extractelement <8 x i32> %iu1_hi_n, i32 5
  %v344 = sitofp i32 %v343 to float
  %v345 = fmul float %v260, %ud_hi
  %v346 = extractelement <8 x float> %v342, i32 5
  %v347 = call float @llvm.fma.f32(float %v345, float %v344, float %v346)
  %v348 = insertelement <8 x float> %v342, float %v347, i32 5
  %v349 = extractelement <8 x i32> %iu1_hi_n, i32 6
  %v350 = sitofp i32 %v349 to float
  %v351 = fmul float %v262, %ud_hi
  %v352 = extractelement <8 x float> %v348, i32 6
  %v353 = call float @llvm.fma.f32(float %v351, float %v350, float %v352)
  %v354 = insertelement <8 x float> %v348, float %v353, i32 6
  %v355 = extractelement <8 x i32> %iu1_hi_n, i32 7
  %v356 = sitofp i32 %v355 to float
  %v357 = fmul float %v264, %ud_hi
  %v358 = extractelement <8 x float> %v354, i32 7
  %v359 = call float @llvm.fma.f32(float %v357, float %v356, float %v358)
  %v360 = insertelement <8 x float> %v354, float %v359, i32 7
  %fu1_hi_n = bitcast <8 x float> %v360 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  br label %bloop_hi

store_hi:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()
  %v361 = extractelement <8 x float> %fg0_hi, i32 0
  %v362 = extractelement <8 x float> %fu0_hi, i32 0
  %v363 = call float @w12_swiglu_clamp_f32(float %v361, float %v362, float %clamp_lim)
  %v364 = call float @llvm.fabs.f32(float %v363)
  %v365 = bitcast float %v364 to i32
  %v366 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v365)
  %v367 = bitcast i32 %v366 to float
  %v368 = call float @llvm.maxnum.f32(float %v364, float %v367)
  %v369 = bitcast float %v368 to i32
  %v370 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v369)
  %v371 = bitcast i32 %v370 to float
  %v372 = call float @llvm.maxnum.f32(float %v368, float %v371)
  %v373 = bitcast float %v372 to i32
  %v374 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v373)
  %v375 = bitcast i32 %v374 to float
  %v376 = call float @llvm.maxnum.f32(float %v372, float %v375)
  %v377 = bitcast float %v376 to i32
  %v378 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v377)
  %v379 = bitcast i32 %v378 to float
  %v380 = call float @llvm.maxnum.f32(float %v376, float %v379)
  %v381 = add i32 %half, 0
  br i1 %is_c0, label %wmx_0_0_hi, label %wmx_n_0_0_hi
wmx_0_0_hi:
  %v382 = add i32 %w32, %v381
  %v383 = zext i32 %v382 to i64
  %v384 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v383
  store float %v380, ptr addrspace(3) %v384, align 4
  br label %wmx_n_0_0_hi
wmx_n_0_0_hi:
  %v385 = extractelement <8 x float> %fg0_hi, i32 1
  %v386 = extractelement <8 x float> %fu0_hi, i32 1
  %v387 = call float @w12_swiglu_clamp_f32(float %v385, float %v386, float %clamp_lim)
  %v388 = call float @llvm.fabs.f32(float %v387)
  %v389 = bitcast float %v388 to i32
  %v390 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v389)
  %v391 = bitcast i32 %v390 to float
  %v392 = call float @llvm.maxnum.f32(float %v388, float %v391)
  %v393 = bitcast float %v392 to i32
  %v394 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v393)
  %v395 = bitcast i32 %v394 to float
  %v396 = call float @llvm.maxnum.f32(float %v392, float %v395)
  %v397 = bitcast float %v396 to i32
  %v398 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v397)
  %v399 = bitcast i32 %v398 to float
  %v400 = call float @llvm.maxnum.f32(float %v396, float %v399)
  %v401 = bitcast float %v400 to i32
  %v402 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v401)
  %v403 = bitcast i32 %v402 to float
  %v404 = call float @llvm.maxnum.f32(float %v400, float %v403)
  %v405 = add i32 %half, 2
  br i1 %is_c0, label %wmx_0_1_hi, label %wmx_n_0_1_hi
wmx_0_1_hi:
  %v406 = add i32 %w32, %v405
  %v407 = zext i32 %v406 to i64
  %v408 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v407
  store float %v404, ptr addrspace(3) %v408, align 4
  br label %wmx_n_0_1_hi
wmx_n_0_1_hi:
  %v409 = extractelement <8 x float> %fg0_hi, i32 2
  %v410 = extractelement <8 x float> %fu0_hi, i32 2
  %v411 = call float @w12_swiglu_clamp_f32(float %v409, float %v410, float %clamp_lim)
  %v412 = call float @llvm.fabs.f32(float %v411)
  %v413 = bitcast float %v412 to i32
  %v414 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v413)
  %v415 = bitcast i32 %v414 to float
  %v416 = call float @llvm.maxnum.f32(float %v412, float %v415)
  %v417 = bitcast float %v416 to i32
  %v418 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v417)
  %v419 = bitcast i32 %v418 to float
  %v420 = call float @llvm.maxnum.f32(float %v416, float %v419)
  %v421 = bitcast float %v420 to i32
  %v422 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v421)
  %v423 = bitcast i32 %v422 to float
  %v424 = call float @llvm.maxnum.f32(float %v420, float %v423)
  %v425 = bitcast float %v424 to i32
  %v426 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v425)
  %v427 = bitcast i32 %v426 to float
  %v428 = call float @llvm.maxnum.f32(float %v424, float %v427)
  %v429 = add i32 %half, 4
  br i1 %is_c0, label %wmx_0_2_hi, label %wmx_n_0_2_hi
wmx_0_2_hi:
  %v430 = add i32 %w32, %v429
  %v431 = zext i32 %v430 to i64
  %v432 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v431
  store float %v428, ptr addrspace(3) %v432, align 4
  br label %wmx_n_0_2_hi
wmx_n_0_2_hi:
  %v433 = extractelement <8 x float> %fg0_hi, i32 3
  %v434 = extractelement <8 x float> %fu0_hi, i32 3
  %v435 = call float @w12_swiglu_clamp_f32(float %v433, float %v434, float %clamp_lim)
  %v436 = call float @llvm.fabs.f32(float %v435)
  %v437 = bitcast float %v436 to i32
  %v438 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v437)
  %v439 = bitcast i32 %v438 to float
  %v440 = call float @llvm.maxnum.f32(float %v436, float %v439)
  %v441 = bitcast float %v440 to i32
  %v442 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v441)
  %v443 = bitcast i32 %v442 to float
  %v444 = call float @llvm.maxnum.f32(float %v440, float %v443)
  %v445 = bitcast float %v444 to i32
  %v446 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v445)
  %v447 = bitcast i32 %v446 to float
  %v448 = call float @llvm.maxnum.f32(float %v444, float %v447)
  %v449 = bitcast float %v448 to i32
  %v450 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v449)
  %v451 = bitcast i32 %v450 to float
  %v452 = call float @llvm.maxnum.f32(float %v448, float %v451)
  %v453 = add i32 %half, 6
  br i1 %is_c0, label %wmx_0_3_hi, label %wmx_n_0_3_hi
wmx_0_3_hi:
  %v454 = add i32 %w32, %v453
  %v455 = zext i32 %v454 to i64
  %v456 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v455
  store float %v452, ptr addrspace(3) %v456, align 4
  br label %wmx_n_0_3_hi
wmx_n_0_3_hi:
  %v457 = extractelement <8 x float> %fg0_hi, i32 4
  %v458 = extractelement <8 x float> %fu0_hi, i32 4
  %v459 = call float @w12_swiglu_clamp_f32(float %v457, float %v458, float %clamp_lim)
  %v460 = call float @llvm.fabs.f32(float %v459)
  %v461 = bitcast float %v460 to i32
  %v462 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v461)
  %v463 = bitcast i32 %v462 to float
  %v464 = call float @llvm.maxnum.f32(float %v460, float %v463)
  %v465 = bitcast float %v464 to i32
  %v466 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v465)
  %v467 = bitcast i32 %v466 to float
  %v468 = call float @llvm.maxnum.f32(float %v464, float %v467)
  %v469 = bitcast float %v468 to i32
  %v470 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v469)
  %v471 = bitcast i32 %v470 to float
  %v472 = call float @llvm.maxnum.f32(float %v468, float %v471)
  %v473 = bitcast float %v472 to i32
  %v474 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v473)
  %v475 = bitcast i32 %v474 to float
  %v476 = call float @llvm.maxnum.f32(float %v472, float %v475)
  %v477 = add i32 %half, 8
  br i1 %is_c0, label %wmx_0_4_hi, label %wmx_n_0_4_hi
wmx_0_4_hi:
  %v478 = add i32 %w32, %v477
  %v479 = zext i32 %v478 to i64
  %v480 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v479
  store float %v476, ptr addrspace(3) %v480, align 4
  br label %wmx_n_0_4_hi
wmx_n_0_4_hi:
  %v481 = extractelement <8 x float> %fg0_hi, i32 5
  %v482 = extractelement <8 x float> %fu0_hi, i32 5
  %v483 = call float @w12_swiglu_clamp_f32(float %v481, float %v482, float %clamp_lim)
  %v484 = call float @llvm.fabs.f32(float %v483)
  %v485 = bitcast float %v484 to i32
  %v486 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v485)
  %v487 = bitcast i32 %v486 to float
  %v488 = call float @llvm.maxnum.f32(float %v484, float %v487)
  %v489 = bitcast float %v488 to i32
  %v490 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v489)
  %v491 = bitcast i32 %v490 to float
  %v492 = call float @llvm.maxnum.f32(float %v488, float %v491)
  %v493 = bitcast float %v492 to i32
  %v494 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v493)
  %v495 = bitcast i32 %v494 to float
  %v496 = call float @llvm.maxnum.f32(float %v492, float %v495)
  %v497 = bitcast float %v496 to i32
  %v498 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v497)
  %v499 = bitcast i32 %v498 to float
  %v500 = call float @llvm.maxnum.f32(float %v496, float %v499)
  %v501 = add i32 %half, 10
  br i1 %is_c0, label %wmx_0_5_hi, label %wmx_n_0_5_hi
wmx_0_5_hi:
  %v502 = add i32 %w32, %v501
  %v503 = zext i32 %v502 to i64
  %v504 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v503
  store float %v500, ptr addrspace(3) %v504, align 4
  br label %wmx_n_0_5_hi
wmx_n_0_5_hi:
  %v505 = extractelement <8 x float> %fg0_hi, i32 6
  %v506 = extractelement <8 x float> %fu0_hi, i32 6
  %v507 = call float @w12_swiglu_clamp_f32(float %v505, float %v506, float %clamp_lim)
  %v508 = call float @llvm.fabs.f32(float %v507)
  %v509 = bitcast float %v508 to i32
  %v510 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v509)
  %v511 = bitcast i32 %v510 to float
  %v512 = call float @llvm.maxnum.f32(float %v508, float %v511)
  %v513 = bitcast float %v512 to i32
  %v514 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v513)
  %v515 = bitcast i32 %v514 to float
  %v516 = call float @llvm.maxnum.f32(float %v512, float %v515)
  %v517 = bitcast float %v516 to i32
  %v518 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v517)
  %v519 = bitcast i32 %v518 to float
  %v520 = call float @llvm.maxnum.f32(float %v516, float %v519)
  %v521 = bitcast float %v520 to i32
  %v522 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v521)
  %v523 = bitcast i32 %v522 to float
  %v524 = call float @llvm.maxnum.f32(float %v520, float %v523)
  %v525 = add i32 %half, 12
  br i1 %is_c0, label %wmx_0_6_hi, label %wmx_n_0_6_hi
wmx_0_6_hi:
  %v526 = add i32 %w32, %v525
  %v527 = zext i32 %v526 to i64
  %v528 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v527
  store float %v524, ptr addrspace(3) %v528, align 4
  br label %wmx_n_0_6_hi
wmx_n_0_6_hi:
  %v529 = extractelement <8 x float> %fg0_hi, i32 7
  %v530 = extractelement <8 x float> %fu0_hi, i32 7
  %v531 = call float @w12_swiglu_clamp_f32(float %v529, float %v530, float %clamp_lim)
  %v532 = call float @llvm.fabs.f32(float %v531)
  %v533 = bitcast float %v532 to i32
  %v534 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v533)
  %v535 = bitcast i32 %v534 to float
  %v536 = call float @llvm.maxnum.f32(float %v532, float %v535)
  %v537 = bitcast float %v536 to i32
  %v538 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v537)
  %v539 = bitcast i32 %v538 to float
  %v540 = call float @llvm.maxnum.f32(float %v536, float %v539)
  %v541 = bitcast float %v540 to i32
  %v542 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v541)
  %v543 = bitcast i32 %v542 to float
  %v544 = call float @llvm.maxnum.f32(float %v540, float %v543)
  %v545 = bitcast float %v544 to i32
  %v546 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v545)
  %v547 = bitcast i32 %v546 to float
  %v548 = call float @llvm.maxnum.f32(float %v544, float %v547)
  %v549 = add i32 %half, 14
  br i1 %is_c0, label %wmx_0_7_hi, label %wmx_n_0_7_hi
wmx_0_7_hi:
  %v550 = add i32 %w32, %v549
  %v551 = zext i32 %v550 to i64
  %v552 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v551
  store float %v548, ptr addrspace(3) %v552, align 4
  br label %wmx_n_0_7_hi
wmx_n_0_7_hi:
  %v553 = extractelement <8 x float> %fg1_hi, i32 0
  %v554 = extractelement <8 x float> %fu1_hi, i32 0
  %v555 = call float @w12_swiglu_clamp_f32(float %v553, float %v554, float %clamp_lim)
  %v556 = call float @llvm.fabs.f32(float %v555)
  %v557 = bitcast float %v556 to i32
  %v558 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v557)
  %v559 = bitcast i32 %v558 to float
  %v560 = call float @llvm.maxnum.f32(float %v556, float %v559)
  %v561 = bitcast float %v560 to i32
  %v562 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v561)
  %v563 = bitcast i32 %v562 to float
  %v564 = call float @llvm.maxnum.f32(float %v560, float %v563)
  %v565 = bitcast float %v564 to i32
  %v566 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v565)
  %v567 = bitcast i32 %v566 to float
  %v568 = call float @llvm.maxnum.f32(float %v564, float %v567)
  %v569 = bitcast float %v568 to i32
  %v570 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v569)
  %v571 = bitcast i32 %v570 to float
  %v572 = call float @llvm.maxnum.f32(float %v568, float %v571)
  %v573 = add i32 %half, 16
  br i1 %is_c0, label %wmx_1_0_hi, label %wmx_n_1_0_hi
wmx_1_0_hi:
  %v574 = add i32 %w32, %v573
  %v575 = zext i32 %v574 to i64
  %v576 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v575
  store float %v572, ptr addrspace(3) %v576, align 4
  br label %wmx_n_1_0_hi
wmx_n_1_0_hi:
  %v577 = extractelement <8 x float> %fg1_hi, i32 1
  %v578 = extractelement <8 x float> %fu1_hi, i32 1
  %v579 = call float @w12_swiglu_clamp_f32(float %v577, float %v578, float %clamp_lim)
  %v580 = call float @llvm.fabs.f32(float %v579)
  %v581 = bitcast float %v580 to i32
  %v582 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v581)
  %v583 = bitcast i32 %v582 to float
  %v584 = call float @llvm.maxnum.f32(float %v580, float %v583)
  %v585 = bitcast float %v584 to i32
  %v586 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v585)
  %v587 = bitcast i32 %v586 to float
  %v588 = call float @llvm.maxnum.f32(float %v584, float %v587)
  %v589 = bitcast float %v588 to i32
  %v590 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v589)
  %v591 = bitcast i32 %v590 to float
  %v592 = call float @llvm.maxnum.f32(float %v588, float %v591)
  %v593 = bitcast float %v592 to i32
  %v594 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v593)
  %v595 = bitcast i32 %v594 to float
  %v596 = call float @llvm.maxnum.f32(float %v592, float %v595)
  %v597 = add i32 %half, 18
  br i1 %is_c0, label %wmx_1_1_hi, label %wmx_n_1_1_hi
wmx_1_1_hi:
  %v598 = add i32 %w32, %v597
  %v599 = zext i32 %v598 to i64
  %v600 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v599
  store float %v596, ptr addrspace(3) %v600, align 4
  br label %wmx_n_1_1_hi
wmx_n_1_1_hi:
  %v601 = extractelement <8 x float> %fg1_hi, i32 2
  %v602 = extractelement <8 x float> %fu1_hi, i32 2
  %v603 = call float @w12_swiglu_clamp_f32(float %v601, float %v602, float %clamp_lim)
  %v604 = call float @llvm.fabs.f32(float %v603)
  %v605 = bitcast float %v604 to i32
  %v606 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v605)
  %v607 = bitcast i32 %v606 to float
  %v608 = call float @llvm.maxnum.f32(float %v604, float %v607)
  %v609 = bitcast float %v608 to i32
  %v610 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v609)
  %v611 = bitcast i32 %v610 to float
  %v612 = call float @llvm.maxnum.f32(float %v608, float %v611)
  %v613 = bitcast float %v612 to i32
  %v614 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v613)
  %v615 = bitcast i32 %v614 to float
  %v616 = call float @llvm.maxnum.f32(float %v612, float %v615)
  %v617 = bitcast float %v616 to i32
  %v618 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v617)
  %v619 = bitcast i32 %v618 to float
  %v620 = call float @llvm.maxnum.f32(float %v616, float %v619)
  %v621 = add i32 %half, 20
  br i1 %is_c0, label %wmx_1_2_hi, label %wmx_n_1_2_hi
wmx_1_2_hi:
  %v622 = add i32 %w32, %v621
  %v623 = zext i32 %v622 to i64
  %v624 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v623
  store float %v620, ptr addrspace(3) %v624, align 4
  br label %wmx_n_1_2_hi
wmx_n_1_2_hi:
  %v625 = extractelement <8 x float> %fg1_hi, i32 3
  %v626 = extractelement <8 x float> %fu1_hi, i32 3
  %v627 = call float @w12_swiglu_clamp_f32(float %v625, float %v626, float %clamp_lim)
  %v628 = call float @llvm.fabs.f32(float %v627)
  %v629 = bitcast float %v628 to i32
  %v630 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v629)
  %v631 = bitcast i32 %v630 to float
  %v632 = call float @llvm.maxnum.f32(float %v628, float %v631)
  %v633 = bitcast float %v632 to i32
  %v634 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v633)
  %v635 = bitcast i32 %v634 to float
  %v636 = call float @llvm.maxnum.f32(float %v632, float %v635)
  %v637 = bitcast float %v636 to i32
  %v638 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v637)
  %v639 = bitcast i32 %v638 to float
  %v640 = call float @llvm.maxnum.f32(float %v636, float %v639)
  %v641 = bitcast float %v640 to i32
  %v642 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v641)
  %v643 = bitcast i32 %v642 to float
  %v644 = call float @llvm.maxnum.f32(float %v640, float %v643)
  %v645 = add i32 %half, 22
  br i1 %is_c0, label %wmx_1_3_hi, label %wmx_n_1_3_hi
wmx_1_3_hi:
  %v646 = add i32 %w32, %v645
  %v647 = zext i32 %v646 to i64
  %v648 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v647
  store float %v644, ptr addrspace(3) %v648, align 4
  br label %wmx_n_1_3_hi
wmx_n_1_3_hi:
  %v649 = extractelement <8 x float> %fg1_hi, i32 4
  %v650 = extractelement <8 x float> %fu1_hi, i32 4
  %v651 = call float @w12_swiglu_clamp_f32(float %v649, float %v650, float %clamp_lim)
  %v652 = call float @llvm.fabs.f32(float %v651)
  %v653 = bitcast float %v652 to i32
  %v654 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v653)
  %v655 = bitcast i32 %v654 to float
  %v656 = call float @llvm.maxnum.f32(float %v652, float %v655)
  %v657 = bitcast float %v656 to i32
  %v658 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v657)
  %v659 = bitcast i32 %v658 to float
  %v660 = call float @llvm.maxnum.f32(float %v656, float %v659)
  %v661 = bitcast float %v660 to i32
  %v662 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v661)
  %v663 = bitcast i32 %v662 to float
  %v664 = call float @llvm.maxnum.f32(float %v660, float %v663)
  %v665 = bitcast float %v664 to i32
  %v666 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v665)
  %v667 = bitcast i32 %v666 to float
  %v668 = call float @llvm.maxnum.f32(float %v664, float %v667)
  %v669 = add i32 %half, 24
  br i1 %is_c0, label %wmx_1_4_hi, label %wmx_n_1_4_hi
wmx_1_4_hi:
  %v670 = add i32 %w32, %v669
  %v671 = zext i32 %v670 to i64
  %v672 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v671
  store float %v668, ptr addrspace(3) %v672, align 4
  br label %wmx_n_1_4_hi
wmx_n_1_4_hi:
  %v673 = extractelement <8 x float> %fg1_hi, i32 5
  %v674 = extractelement <8 x float> %fu1_hi, i32 5
  %v675 = call float @w12_swiglu_clamp_f32(float %v673, float %v674, float %clamp_lim)
  %v676 = call float @llvm.fabs.f32(float %v675)
  %v677 = bitcast float %v676 to i32
  %v678 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v677)
  %v679 = bitcast i32 %v678 to float
  %v680 = call float @llvm.maxnum.f32(float %v676, float %v679)
  %v681 = bitcast float %v680 to i32
  %v682 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v681)
  %v683 = bitcast i32 %v682 to float
  %v684 = call float @llvm.maxnum.f32(float %v680, float %v683)
  %v685 = bitcast float %v684 to i32
  %v686 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v685)
  %v687 = bitcast i32 %v686 to float
  %v688 = call float @llvm.maxnum.f32(float %v684, float %v687)
  %v689 = bitcast float %v688 to i32
  %v690 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v689)
  %v691 = bitcast i32 %v690 to float
  %v692 = call float @llvm.maxnum.f32(float %v688, float %v691)
  %v693 = add i32 %half, 26
  br i1 %is_c0, label %wmx_1_5_hi, label %wmx_n_1_5_hi
wmx_1_5_hi:
  %v694 = add i32 %w32, %v693
  %v695 = zext i32 %v694 to i64
  %v696 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v695
  store float %v692, ptr addrspace(3) %v696, align 4
  br label %wmx_n_1_5_hi
wmx_n_1_5_hi:
  %v697 = extractelement <8 x float> %fg1_hi, i32 6
  %v698 = extractelement <8 x float> %fu1_hi, i32 6
  %v699 = call float @w12_swiglu_clamp_f32(float %v697, float %v698, float %clamp_lim)
  %v700 = call float @llvm.fabs.f32(float %v699)
  %v701 = bitcast float %v700 to i32
  %v702 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v701)
  %v703 = bitcast i32 %v702 to float
  %v704 = call float @llvm.maxnum.f32(float %v700, float %v703)
  %v705 = bitcast float %v704 to i32
  %v706 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v705)
  %v707 = bitcast i32 %v706 to float
  %v708 = call float @llvm.maxnum.f32(float %v704, float %v707)
  %v709 = bitcast float %v708 to i32
  %v710 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v709)
  %v711 = bitcast i32 %v710 to float
  %v712 = call float @llvm.maxnum.f32(float %v708, float %v711)
  %v713 = bitcast float %v712 to i32
  %v714 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v713)
  %v715 = bitcast i32 %v714 to float
  %v716 = call float @llvm.maxnum.f32(float %v712, float %v715)
  %v717 = add i32 %half, 28
  br i1 %is_c0, label %wmx_1_6_hi, label %wmx_n_1_6_hi
wmx_1_6_hi:
  %v718 = add i32 %w32, %v717
  %v719 = zext i32 %v718 to i64
  %v720 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v719
  store float %v716, ptr addrspace(3) %v720, align 4
  br label %wmx_n_1_6_hi
wmx_n_1_6_hi:
  %v721 = extractelement <8 x float> %fg1_hi, i32 7
  %v722 = extractelement <8 x float> %fu1_hi, i32 7
  %v723 = call float @w12_swiglu_clamp_f32(float %v721, float %v722, float %clamp_lim)
  %v724 = call float @llvm.fabs.f32(float %v723)
  %v725 = bitcast float %v724 to i32
  %v726 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v725)
  %v727 = bitcast i32 %v726 to float
  %v728 = call float @llvm.maxnum.f32(float %v724, float %v727)
  %v729 = bitcast float %v728 to i32
  %v730 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v729)
  %v731 = bitcast i32 %v730 to float
  %v732 = call float @llvm.maxnum.f32(float %v728, float %v731)
  %v733 = bitcast float %v732 to i32
  %v734 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v733)
  %v735 = bitcast i32 %v734 to float
  %v736 = call float @llvm.maxnum.f32(float %v732, float %v735)
  %v737 = bitcast float %v736 to i32
  %v738 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v737)
  %v739 = bitcast i32 %v738 to float
  %v740 = call float @llvm.maxnum.f32(float %v736, float %v739)
  %v741 = add i32 %half, 30
  br i1 %is_c0, label %wmx_1_7_hi, label %wmx_n_1_7_hi
wmx_1_7_hi:
  %v742 = add i32 %w32, %v741
  %v743 = zext i32 %v742 to i64
  %v744 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v743
  store float %v740, ptr addrspace(3) %v744, align 4
  br label %wmx_n_1_7_hi
wmx_n_1_7_hi:
  call void @llvm.amdgcn.s.barrier()
  %ok_0_0_hi = icmp ult i32 %v381, %B
  br i1 %ok_0_0_hi, label %st_0_0_hi, label %nx_0_0_hi
st_0_0_hi:
  %v745 = zext i32 %v381 to i64
  %v746 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v745
  %v747 = load float, ptr addrspace(3) %v746, align 4
  %v748 = add i64 %v745, 32
  %v749 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v748
  %v750 = load float, ptr addrspace(3) %v749, align 4
  %v751 = call float @llvm.maxnum.f32(float %v747, float %v750)
  %v752 = add i64 %v745, 64
  %v753 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v752
  %v754 = load float, ptr addrspace(3) %v753, align 4
  %v755 = call float @llvm.maxnum.f32(float %v751, float %v754)
  %v756 = add i64 %v745, 96
  %v757 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v756
  %v758 = load float, ptr addrspace(3) %v757, align 4
  %v759 = call float @llvm.maxnum.f32(float %v755, float %v758)
  %v760 = fdiv float %v759, 127.0
  %v761 = fcmp ogt float %v759, 0.0
  %v762 = fdiv float 127.0, %v759
  %v763 = select i1 %v761, float %v762, float 0.0
  %v764 = fmul float %v363, %v763
  %v765 = call float @llvm.rint.f32(float %v764)
  %v766 = call float @llvm.maxnum.f32(float %v765, float -127.0)
  %v767 = call float @llvm.minnum.f32(float %v766, float 127.0)
  %v768 = fptosi float %v767 to i8
  br i1 %row_ok, label %sq_0_0_hi, label %scchk_0_0_hi
sq_0_0_hi:
  %v769 = mul i64 %v745, %M64
  %v770 = add i64 %v769, %row64
  %v771 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v770
  store i8 %v768, ptr addrspace(1) %v771, align 1
  br label %scchk_0_0_hi
scchk_0_0_hi:
  br i1 %is_w0c0, label %sm_0_0_hi, label %nx_0_0_hi
sm_0_0_hi:
  %v772 = add i64 %m64_sc_off, %v745
  %v773 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v772
  store float %v760, ptr addrspace(1) %v773, align 4
  br label %nx_0_0_hi
nx_0_0_hi:
  %ok_0_1_hi = icmp ult i32 %v405, %B
  br i1 %ok_0_1_hi, label %st_0_1_hi, label %nx_0_1_hi
st_0_1_hi:
  %v774 = zext i32 %v405 to i64
  %v775 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v774
  %v776 = load float, ptr addrspace(3) %v775, align 4
  %v777 = add i64 %v774, 32
  %v778 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v777
  %v779 = load float, ptr addrspace(3) %v778, align 4
  %v780 = call float @llvm.maxnum.f32(float %v776, float %v779)
  %v781 = add i64 %v774, 64
  %v782 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v781
  %v783 = load float, ptr addrspace(3) %v782, align 4
  %v784 = call float @llvm.maxnum.f32(float %v780, float %v783)
  %v785 = add i64 %v774, 96
  %v786 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v785
  %v787 = load float, ptr addrspace(3) %v786, align 4
  %v788 = call float @llvm.maxnum.f32(float %v784, float %v787)
  %v789 = fdiv float %v788, 127.0
  %v790 = fcmp ogt float %v788, 0.0
  %v791 = fdiv float 127.0, %v788
  %v792 = select i1 %v790, float %v791, float 0.0
  %v793 = fmul float %v387, %v792
  %v794 = call float @llvm.rint.f32(float %v793)
  %v795 = call float @llvm.maxnum.f32(float %v794, float -127.0)
  %v796 = call float @llvm.minnum.f32(float %v795, float 127.0)
  %v797 = fptosi float %v796 to i8
  br i1 %row_ok, label %sq_0_1_hi, label %scchk_0_1_hi
sq_0_1_hi:
  %v798 = mul i64 %v774, %M64
  %v799 = add i64 %v798, %row64
  %v800 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v799
  store i8 %v797, ptr addrspace(1) %v800, align 1
  br label %scchk_0_1_hi
scchk_0_1_hi:
  br i1 %is_w0c0, label %sm_0_1_hi, label %nx_0_1_hi
sm_0_1_hi:
  %v801 = add i64 %m64_sc_off, %v774
  %v802 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v801
  store float %v789, ptr addrspace(1) %v802, align 4
  br label %nx_0_1_hi
nx_0_1_hi:
  %ok_0_2_hi = icmp ult i32 %v429, %B
  br i1 %ok_0_2_hi, label %st_0_2_hi, label %nx_0_2_hi
st_0_2_hi:
  %v803 = zext i32 %v429 to i64
  %v804 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v803
  %v805 = load float, ptr addrspace(3) %v804, align 4
  %v806 = add i64 %v803, 32
  %v807 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v806
  %v808 = load float, ptr addrspace(3) %v807, align 4
  %v809 = call float @llvm.maxnum.f32(float %v805, float %v808)
  %v810 = add i64 %v803, 64
  %v811 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v810
  %v812 = load float, ptr addrspace(3) %v811, align 4
  %v813 = call float @llvm.maxnum.f32(float %v809, float %v812)
  %v814 = add i64 %v803, 96
  %v815 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v814
  %v816 = load float, ptr addrspace(3) %v815, align 4
  %v817 = call float @llvm.maxnum.f32(float %v813, float %v816)
  %v818 = fdiv float %v817, 127.0
  %v819 = fcmp ogt float %v817, 0.0
  %v820 = fdiv float 127.0, %v817
  %v821 = select i1 %v819, float %v820, float 0.0
  %v822 = fmul float %v411, %v821
  %v823 = call float @llvm.rint.f32(float %v822)
  %v824 = call float @llvm.maxnum.f32(float %v823, float -127.0)
  %v825 = call float @llvm.minnum.f32(float %v824, float 127.0)
  %v826 = fptosi float %v825 to i8
  br i1 %row_ok, label %sq_0_2_hi, label %scchk_0_2_hi
sq_0_2_hi:
  %v827 = mul i64 %v803, %M64
  %v828 = add i64 %v827, %row64
  %v829 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v828
  store i8 %v826, ptr addrspace(1) %v829, align 1
  br label %scchk_0_2_hi
scchk_0_2_hi:
  br i1 %is_w0c0, label %sm_0_2_hi, label %nx_0_2_hi
sm_0_2_hi:
  %v830 = add i64 %m64_sc_off, %v803
  %v831 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v830
  store float %v818, ptr addrspace(1) %v831, align 4
  br label %nx_0_2_hi
nx_0_2_hi:
  %ok_0_3_hi = icmp ult i32 %v453, %B
  br i1 %ok_0_3_hi, label %st_0_3_hi, label %nx_0_3_hi
st_0_3_hi:
  %v832 = zext i32 %v453 to i64
  %v833 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v832
  %v834 = load float, ptr addrspace(3) %v833, align 4
  %v835 = add i64 %v832, 32
  %v836 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v835
  %v837 = load float, ptr addrspace(3) %v836, align 4
  %v838 = call float @llvm.maxnum.f32(float %v834, float %v837)
  %v839 = add i64 %v832, 64
  %v840 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v839
  %v841 = load float, ptr addrspace(3) %v840, align 4
  %v842 = call float @llvm.maxnum.f32(float %v838, float %v841)
  %v843 = add i64 %v832, 96
  %v844 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v843
  %v845 = load float, ptr addrspace(3) %v844, align 4
  %v846 = call float @llvm.maxnum.f32(float %v842, float %v845)
  %v847 = fdiv float %v846, 127.0
  %v848 = fcmp ogt float %v846, 0.0
  %v849 = fdiv float 127.0, %v846
  %v850 = select i1 %v848, float %v849, float 0.0
  %v851 = fmul float %v435, %v850
  %v852 = call float @llvm.rint.f32(float %v851)
  %v853 = call float @llvm.maxnum.f32(float %v852, float -127.0)
  %v854 = call float @llvm.minnum.f32(float %v853, float 127.0)
  %v855 = fptosi float %v854 to i8
  br i1 %row_ok, label %sq_0_3_hi, label %scchk_0_3_hi
sq_0_3_hi:
  %v856 = mul i64 %v832, %M64
  %v857 = add i64 %v856, %row64
  %v858 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v857
  store i8 %v855, ptr addrspace(1) %v858, align 1
  br label %scchk_0_3_hi
scchk_0_3_hi:
  br i1 %is_w0c0, label %sm_0_3_hi, label %nx_0_3_hi
sm_0_3_hi:
  %v859 = add i64 %m64_sc_off, %v832
  %v860 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v859
  store float %v847, ptr addrspace(1) %v860, align 4
  br label %nx_0_3_hi
nx_0_3_hi:
  %ok_0_4_hi = icmp ult i32 %v477, %B
  br i1 %ok_0_4_hi, label %st_0_4_hi, label %nx_0_4_hi
st_0_4_hi:
  %v861 = zext i32 %v477 to i64
  %v862 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v861
  %v863 = load float, ptr addrspace(3) %v862, align 4
  %v864 = add i64 %v861, 32
  %v865 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v864
  %v866 = load float, ptr addrspace(3) %v865, align 4
  %v867 = call float @llvm.maxnum.f32(float %v863, float %v866)
  %v868 = add i64 %v861, 64
  %v869 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v868
  %v870 = load float, ptr addrspace(3) %v869, align 4
  %v871 = call float @llvm.maxnum.f32(float %v867, float %v870)
  %v872 = add i64 %v861, 96
  %v873 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v872
  %v874 = load float, ptr addrspace(3) %v873, align 4
  %v875 = call float @llvm.maxnum.f32(float %v871, float %v874)
  %v876 = fdiv float %v875, 127.0
  %v877 = fcmp ogt float %v875, 0.0
  %v878 = fdiv float 127.0, %v875
  %v879 = select i1 %v877, float %v878, float 0.0
  %v880 = fmul float %v459, %v879
  %v881 = call float @llvm.rint.f32(float %v880)
  %v882 = call float @llvm.maxnum.f32(float %v881, float -127.0)
  %v883 = call float @llvm.minnum.f32(float %v882, float 127.0)
  %v884 = fptosi float %v883 to i8
  br i1 %row_ok, label %sq_0_4_hi, label %scchk_0_4_hi
sq_0_4_hi:
  %v885 = mul i64 %v861, %M64
  %v886 = add i64 %v885, %row64
  %v887 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v886
  store i8 %v884, ptr addrspace(1) %v887, align 1
  br label %scchk_0_4_hi
scchk_0_4_hi:
  br i1 %is_w0c0, label %sm_0_4_hi, label %nx_0_4_hi
sm_0_4_hi:
  %v888 = add i64 %m64_sc_off, %v861
  %v889 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v888
  store float %v876, ptr addrspace(1) %v889, align 4
  br label %nx_0_4_hi
nx_0_4_hi:
  %ok_0_5_hi = icmp ult i32 %v501, %B
  br i1 %ok_0_5_hi, label %st_0_5_hi, label %nx_0_5_hi
st_0_5_hi:
  %v890 = zext i32 %v501 to i64
  %v891 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v890
  %v892 = load float, ptr addrspace(3) %v891, align 4
  %v893 = add i64 %v890, 32
  %v894 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v893
  %v895 = load float, ptr addrspace(3) %v894, align 4
  %v896 = call float @llvm.maxnum.f32(float %v892, float %v895)
  %v897 = add i64 %v890, 64
  %v898 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v897
  %v899 = load float, ptr addrspace(3) %v898, align 4
  %v900 = call float @llvm.maxnum.f32(float %v896, float %v899)
  %v901 = add i64 %v890, 96
  %v902 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v901
  %v903 = load float, ptr addrspace(3) %v902, align 4
  %v904 = call float @llvm.maxnum.f32(float %v900, float %v903)
  %v905 = fdiv float %v904, 127.0
  %v906 = fcmp ogt float %v904, 0.0
  %v907 = fdiv float 127.0, %v904
  %v908 = select i1 %v906, float %v907, float 0.0
  %v909 = fmul float %v483, %v908
  %v910 = call float @llvm.rint.f32(float %v909)
  %v911 = call float @llvm.maxnum.f32(float %v910, float -127.0)
  %v912 = call float @llvm.minnum.f32(float %v911, float 127.0)
  %v913 = fptosi float %v912 to i8
  br i1 %row_ok, label %sq_0_5_hi, label %scchk_0_5_hi
sq_0_5_hi:
  %v914 = mul i64 %v890, %M64
  %v915 = add i64 %v914, %row64
  %v916 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v915
  store i8 %v913, ptr addrspace(1) %v916, align 1
  br label %scchk_0_5_hi
scchk_0_5_hi:
  br i1 %is_w0c0, label %sm_0_5_hi, label %nx_0_5_hi
sm_0_5_hi:
  %v917 = add i64 %m64_sc_off, %v890
  %v918 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v917
  store float %v905, ptr addrspace(1) %v918, align 4
  br label %nx_0_5_hi
nx_0_5_hi:
  %ok_0_6_hi = icmp ult i32 %v525, %B
  br i1 %ok_0_6_hi, label %st_0_6_hi, label %nx_0_6_hi
st_0_6_hi:
  %v919 = zext i32 %v525 to i64
  %v920 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v919
  %v921 = load float, ptr addrspace(3) %v920, align 4
  %v922 = add i64 %v919, 32
  %v923 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v922
  %v924 = load float, ptr addrspace(3) %v923, align 4
  %v925 = call float @llvm.maxnum.f32(float %v921, float %v924)
  %v926 = add i64 %v919, 64
  %v927 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v926
  %v928 = load float, ptr addrspace(3) %v927, align 4
  %v929 = call float @llvm.maxnum.f32(float %v925, float %v928)
  %v930 = add i64 %v919, 96
  %v931 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v930
  %v932 = load float, ptr addrspace(3) %v931, align 4
  %v933 = call float @llvm.maxnum.f32(float %v929, float %v932)
  %v934 = fdiv float %v933, 127.0
  %v935 = fcmp ogt float %v933, 0.0
  %v936 = fdiv float 127.0, %v933
  %v937 = select i1 %v935, float %v936, float 0.0
  %v938 = fmul float %v507, %v937
  %v939 = call float @llvm.rint.f32(float %v938)
  %v940 = call float @llvm.maxnum.f32(float %v939, float -127.0)
  %v941 = call float @llvm.minnum.f32(float %v940, float 127.0)
  %v942 = fptosi float %v941 to i8
  br i1 %row_ok, label %sq_0_6_hi, label %scchk_0_6_hi
sq_0_6_hi:
  %v943 = mul i64 %v919, %M64
  %v944 = add i64 %v943, %row64
  %v945 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v944
  store i8 %v942, ptr addrspace(1) %v945, align 1
  br label %scchk_0_6_hi
scchk_0_6_hi:
  br i1 %is_w0c0, label %sm_0_6_hi, label %nx_0_6_hi
sm_0_6_hi:
  %v946 = add i64 %m64_sc_off, %v919
  %v947 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v946
  store float %v934, ptr addrspace(1) %v947, align 4
  br label %nx_0_6_hi
nx_0_6_hi:
  %ok_0_7_hi = icmp ult i32 %v549, %B
  br i1 %ok_0_7_hi, label %st_0_7_hi, label %nx_0_7_hi
st_0_7_hi:
  %v948 = zext i32 %v549 to i64
  %v949 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v948
  %v950 = load float, ptr addrspace(3) %v949, align 4
  %v951 = add i64 %v948, 32
  %v952 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v951
  %v953 = load float, ptr addrspace(3) %v952, align 4
  %v954 = call float @llvm.maxnum.f32(float %v950, float %v953)
  %v955 = add i64 %v948, 64
  %v956 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v955
  %v957 = load float, ptr addrspace(3) %v956, align 4
  %v958 = call float @llvm.maxnum.f32(float %v954, float %v957)
  %v959 = add i64 %v948, 96
  %v960 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v959
  %v961 = load float, ptr addrspace(3) %v960, align 4
  %v962 = call float @llvm.maxnum.f32(float %v958, float %v961)
  %v963 = fdiv float %v962, 127.0
  %v964 = fcmp ogt float %v962, 0.0
  %v965 = fdiv float 127.0, %v962
  %v966 = select i1 %v964, float %v965, float 0.0
  %v967 = fmul float %v531, %v966
  %v968 = call float @llvm.rint.f32(float %v967)
  %v969 = call float @llvm.maxnum.f32(float %v968, float -127.0)
  %v970 = call float @llvm.minnum.f32(float %v969, float 127.0)
  %v971 = fptosi float %v970 to i8
  br i1 %row_ok, label %sq_0_7_hi, label %scchk_0_7_hi
sq_0_7_hi:
  %v972 = mul i64 %v948, %M64
  %v973 = add i64 %v972, %row64
  %v974 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v973
  store i8 %v971, ptr addrspace(1) %v974, align 1
  br label %scchk_0_7_hi
scchk_0_7_hi:
  br i1 %is_w0c0, label %sm_0_7_hi, label %nx_0_7_hi
sm_0_7_hi:
  %v975 = add i64 %m64_sc_off, %v948
  %v976 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v975
  store float %v963, ptr addrspace(1) %v976, align 4
  br label %nx_0_7_hi
nx_0_7_hi:
  %ok_1_0_hi = icmp ult i32 %v573, %B
  br i1 %ok_1_0_hi, label %st_1_0_hi, label %nx_1_0_hi
st_1_0_hi:
  %v977 = zext i32 %v573 to i64
  %v978 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v977
  %v979 = load float, ptr addrspace(3) %v978, align 4
  %v980 = add i64 %v977, 32
  %v981 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v980
  %v982 = load float, ptr addrspace(3) %v981, align 4
  %v983 = call float @llvm.maxnum.f32(float %v979, float %v982)
  %v984 = add i64 %v977, 64
  %v985 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v984
  %v986 = load float, ptr addrspace(3) %v985, align 4
  %v987 = call float @llvm.maxnum.f32(float %v983, float %v986)
  %v988 = add i64 %v977, 96
  %v989 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v988
  %v990 = load float, ptr addrspace(3) %v989, align 4
  %v991 = call float @llvm.maxnum.f32(float %v987, float %v990)
  %v992 = fdiv float %v991, 127.0
  %v993 = fcmp ogt float %v991, 0.0
  %v994 = fdiv float 127.0, %v991
  %v995 = select i1 %v993, float %v994, float 0.0
  %v996 = fmul float %v555, %v995
  %v997 = call float @llvm.rint.f32(float %v996)
  %v998 = call float @llvm.maxnum.f32(float %v997, float -127.0)
  %v999 = call float @llvm.minnum.f32(float %v998, float 127.0)
  %v1000 = fptosi float %v999 to i8
  br i1 %row_ok, label %sq_1_0_hi, label %scchk_1_0_hi
sq_1_0_hi:
  %v1001 = mul i64 %v977, %M64
  %v1002 = add i64 %v1001, %row64
  %v1003 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1002
  store i8 %v1000, ptr addrspace(1) %v1003, align 1
  br label %scchk_1_0_hi
scchk_1_0_hi:
  br i1 %is_w0c0, label %sm_1_0_hi, label %nx_1_0_hi
sm_1_0_hi:
  %v1004 = add i64 %m64_sc_off, %v977
  %v1005 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1004
  store float %v992, ptr addrspace(1) %v1005, align 4
  br label %nx_1_0_hi
nx_1_0_hi:
  %ok_1_1_hi = icmp ult i32 %v597, %B
  br i1 %ok_1_1_hi, label %st_1_1_hi, label %nx_1_1_hi
st_1_1_hi:
  %v1006 = zext i32 %v597 to i64
  %v1007 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1006
  %v1008 = load float, ptr addrspace(3) %v1007, align 4
  %v1009 = add i64 %v1006, 32
  %v1010 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1009
  %v1011 = load float, ptr addrspace(3) %v1010, align 4
  %v1012 = call float @llvm.maxnum.f32(float %v1008, float %v1011)
  %v1013 = add i64 %v1006, 64
  %v1014 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1013
  %v1015 = load float, ptr addrspace(3) %v1014, align 4
  %v1016 = call float @llvm.maxnum.f32(float %v1012, float %v1015)
  %v1017 = add i64 %v1006, 96
  %v1018 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1017
  %v1019 = load float, ptr addrspace(3) %v1018, align 4
  %v1020 = call float @llvm.maxnum.f32(float %v1016, float %v1019)
  %v1021 = fdiv float %v1020, 127.0
  %v1022 = fcmp ogt float %v1020, 0.0
  %v1023 = fdiv float 127.0, %v1020
  %v1024 = select i1 %v1022, float %v1023, float 0.0
  %v1025 = fmul float %v579, %v1024
  %v1026 = call float @llvm.rint.f32(float %v1025)
  %v1027 = call float @llvm.maxnum.f32(float %v1026, float -127.0)
  %v1028 = call float @llvm.minnum.f32(float %v1027, float 127.0)
  %v1029 = fptosi float %v1028 to i8
  br i1 %row_ok, label %sq_1_1_hi, label %scchk_1_1_hi
sq_1_1_hi:
  %v1030 = mul i64 %v1006, %M64
  %v1031 = add i64 %v1030, %row64
  %v1032 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1031
  store i8 %v1029, ptr addrspace(1) %v1032, align 1
  br label %scchk_1_1_hi
scchk_1_1_hi:
  br i1 %is_w0c0, label %sm_1_1_hi, label %nx_1_1_hi
sm_1_1_hi:
  %v1033 = add i64 %m64_sc_off, %v1006
  %v1034 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1033
  store float %v1021, ptr addrspace(1) %v1034, align 4
  br label %nx_1_1_hi
nx_1_1_hi:
  %ok_1_2_hi = icmp ult i32 %v621, %B
  br i1 %ok_1_2_hi, label %st_1_2_hi, label %nx_1_2_hi
st_1_2_hi:
  %v1035 = zext i32 %v621 to i64
  %v1036 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1035
  %v1037 = load float, ptr addrspace(3) %v1036, align 4
  %v1038 = add i64 %v1035, 32
  %v1039 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1038
  %v1040 = load float, ptr addrspace(3) %v1039, align 4
  %v1041 = call float @llvm.maxnum.f32(float %v1037, float %v1040)
  %v1042 = add i64 %v1035, 64
  %v1043 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1042
  %v1044 = load float, ptr addrspace(3) %v1043, align 4
  %v1045 = call float @llvm.maxnum.f32(float %v1041, float %v1044)
  %v1046 = add i64 %v1035, 96
  %v1047 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1046
  %v1048 = load float, ptr addrspace(3) %v1047, align 4
  %v1049 = call float @llvm.maxnum.f32(float %v1045, float %v1048)
  %v1050 = fdiv float %v1049, 127.0
  %v1051 = fcmp ogt float %v1049, 0.0
  %v1052 = fdiv float 127.0, %v1049
  %v1053 = select i1 %v1051, float %v1052, float 0.0
  %v1054 = fmul float %v603, %v1053
  %v1055 = call float @llvm.rint.f32(float %v1054)
  %v1056 = call float @llvm.maxnum.f32(float %v1055, float -127.0)
  %v1057 = call float @llvm.minnum.f32(float %v1056, float 127.0)
  %v1058 = fptosi float %v1057 to i8
  br i1 %row_ok, label %sq_1_2_hi, label %scchk_1_2_hi
sq_1_2_hi:
  %v1059 = mul i64 %v1035, %M64
  %v1060 = add i64 %v1059, %row64
  %v1061 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1060
  store i8 %v1058, ptr addrspace(1) %v1061, align 1
  br label %scchk_1_2_hi
scchk_1_2_hi:
  br i1 %is_w0c0, label %sm_1_2_hi, label %nx_1_2_hi
sm_1_2_hi:
  %v1062 = add i64 %m64_sc_off, %v1035
  %v1063 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1062
  store float %v1050, ptr addrspace(1) %v1063, align 4
  br label %nx_1_2_hi
nx_1_2_hi:
  %ok_1_3_hi = icmp ult i32 %v645, %B
  br i1 %ok_1_3_hi, label %st_1_3_hi, label %nx_1_3_hi
st_1_3_hi:
  %v1064 = zext i32 %v645 to i64
  %v1065 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1064
  %v1066 = load float, ptr addrspace(3) %v1065, align 4
  %v1067 = add i64 %v1064, 32
  %v1068 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1067
  %v1069 = load float, ptr addrspace(3) %v1068, align 4
  %v1070 = call float @llvm.maxnum.f32(float %v1066, float %v1069)
  %v1071 = add i64 %v1064, 64
  %v1072 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1071
  %v1073 = load float, ptr addrspace(3) %v1072, align 4
  %v1074 = call float @llvm.maxnum.f32(float %v1070, float %v1073)
  %v1075 = add i64 %v1064, 96
  %v1076 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1075
  %v1077 = load float, ptr addrspace(3) %v1076, align 4
  %v1078 = call float @llvm.maxnum.f32(float %v1074, float %v1077)
  %v1079 = fdiv float %v1078, 127.0
  %v1080 = fcmp ogt float %v1078, 0.0
  %v1081 = fdiv float 127.0, %v1078
  %v1082 = select i1 %v1080, float %v1081, float 0.0
  %v1083 = fmul float %v627, %v1082
  %v1084 = call float @llvm.rint.f32(float %v1083)
  %v1085 = call float @llvm.maxnum.f32(float %v1084, float -127.0)
  %v1086 = call float @llvm.minnum.f32(float %v1085, float 127.0)
  %v1087 = fptosi float %v1086 to i8
  br i1 %row_ok, label %sq_1_3_hi, label %scchk_1_3_hi
sq_1_3_hi:
  %v1088 = mul i64 %v1064, %M64
  %v1089 = add i64 %v1088, %row64
  %v1090 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1089
  store i8 %v1087, ptr addrspace(1) %v1090, align 1
  br label %scchk_1_3_hi
scchk_1_3_hi:
  br i1 %is_w0c0, label %sm_1_3_hi, label %nx_1_3_hi
sm_1_3_hi:
  %v1091 = add i64 %m64_sc_off, %v1064
  %v1092 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1091
  store float %v1079, ptr addrspace(1) %v1092, align 4
  br label %nx_1_3_hi
nx_1_3_hi:
  %ok_1_4_hi = icmp ult i32 %v669, %B
  br i1 %ok_1_4_hi, label %st_1_4_hi, label %nx_1_4_hi
st_1_4_hi:
  %v1093 = zext i32 %v669 to i64
  %v1094 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1093
  %v1095 = load float, ptr addrspace(3) %v1094, align 4
  %v1096 = add i64 %v1093, 32
  %v1097 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1096
  %v1098 = load float, ptr addrspace(3) %v1097, align 4
  %v1099 = call float @llvm.maxnum.f32(float %v1095, float %v1098)
  %v1100 = add i64 %v1093, 64
  %v1101 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1100
  %v1102 = load float, ptr addrspace(3) %v1101, align 4
  %v1103 = call float @llvm.maxnum.f32(float %v1099, float %v1102)
  %v1104 = add i64 %v1093, 96
  %v1105 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1104
  %v1106 = load float, ptr addrspace(3) %v1105, align 4
  %v1107 = call float @llvm.maxnum.f32(float %v1103, float %v1106)
  %v1108 = fdiv float %v1107, 127.0
  %v1109 = fcmp ogt float %v1107, 0.0
  %v1110 = fdiv float 127.0, %v1107
  %v1111 = select i1 %v1109, float %v1110, float 0.0
  %v1112 = fmul float %v651, %v1111
  %v1113 = call float @llvm.rint.f32(float %v1112)
  %v1114 = call float @llvm.maxnum.f32(float %v1113, float -127.0)
  %v1115 = call float @llvm.minnum.f32(float %v1114, float 127.0)
  %v1116 = fptosi float %v1115 to i8
  br i1 %row_ok, label %sq_1_4_hi, label %scchk_1_4_hi
sq_1_4_hi:
  %v1117 = mul i64 %v1093, %M64
  %v1118 = add i64 %v1117, %row64
  %v1119 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1118
  store i8 %v1116, ptr addrspace(1) %v1119, align 1
  br label %scchk_1_4_hi
scchk_1_4_hi:
  br i1 %is_w0c0, label %sm_1_4_hi, label %nx_1_4_hi
sm_1_4_hi:
  %v1120 = add i64 %m64_sc_off, %v1093
  %v1121 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1120
  store float %v1108, ptr addrspace(1) %v1121, align 4
  br label %nx_1_4_hi
nx_1_4_hi:
  %ok_1_5_hi = icmp ult i32 %v693, %B
  br i1 %ok_1_5_hi, label %st_1_5_hi, label %nx_1_5_hi
st_1_5_hi:
  %v1122 = zext i32 %v693 to i64
  %v1123 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1122
  %v1124 = load float, ptr addrspace(3) %v1123, align 4
  %v1125 = add i64 %v1122, 32
  %v1126 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1125
  %v1127 = load float, ptr addrspace(3) %v1126, align 4
  %v1128 = call float @llvm.maxnum.f32(float %v1124, float %v1127)
  %v1129 = add i64 %v1122, 64
  %v1130 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1129
  %v1131 = load float, ptr addrspace(3) %v1130, align 4
  %v1132 = call float @llvm.maxnum.f32(float %v1128, float %v1131)
  %v1133 = add i64 %v1122, 96
  %v1134 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1133
  %v1135 = load float, ptr addrspace(3) %v1134, align 4
  %v1136 = call float @llvm.maxnum.f32(float %v1132, float %v1135)
  %v1137 = fdiv float %v1136, 127.0
  %v1138 = fcmp ogt float %v1136, 0.0
  %v1139 = fdiv float 127.0, %v1136
  %v1140 = select i1 %v1138, float %v1139, float 0.0
  %v1141 = fmul float %v675, %v1140
  %v1142 = call float @llvm.rint.f32(float %v1141)
  %v1143 = call float @llvm.maxnum.f32(float %v1142, float -127.0)
  %v1144 = call float @llvm.minnum.f32(float %v1143, float 127.0)
  %v1145 = fptosi float %v1144 to i8
  br i1 %row_ok, label %sq_1_5_hi, label %scchk_1_5_hi
sq_1_5_hi:
  %v1146 = mul i64 %v1122, %M64
  %v1147 = add i64 %v1146, %row64
  %v1148 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1147
  store i8 %v1145, ptr addrspace(1) %v1148, align 1
  br label %scchk_1_5_hi
scchk_1_5_hi:
  br i1 %is_w0c0, label %sm_1_5_hi, label %nx_1_5_hi
sm_1_5_hi:
  %v1149 = add i64 %m64_sc_off, %v1122
  %v1150 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1149
  store float %v1137, ptr addrspace(1) %v1150, align 4
  br label %nx_1_5_hi
nx_1_5_hi:
  %ok_1_6_hi = icmp ult i32 %v717, %B
  br i1 %ok_1_6_hi, label %st_1_6_hi, label %nx_1_6_hi
st_1_6_hi:
  %v1151 = zext i32 %v717 to i64
  %v1152 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1151
  %v1153 = load float, ptr addrspace(3) %v1152, align 4
  %v1154 = add i64 %v1151, 32
  %v1155 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1154
  %v1156 = load float, ptr addrspace(3) %v1155, align 4
  %v1157 = call float @llvm.maxnum.f32(float %v1153, float %v1156)
  %v1158 = add i64 %v1151, 64
  %v1159 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1158
  %v1160 = load float, ptr addrspace(3) %v1159, align 4
  %v1161 = call float @llvm.maxnum.f32(float %v1157, float %v1160)
  %v1162 = add i64 %v1151, 96
  %v1163 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1162
  %v1164 = load float, ptr addrspace(3) %v1163, align 4
  %v1165 = call float @llvm.maxnum.f32(float %v1161, float %v1164)
  %v1166 = fdiv float %v1165, 127.0
  %v1167 = fcmp ogt float %v1165, 0.0
  %v1168 = fdiv float 127.0, %v1165
  %v1169 = select i1 %v1167, float %v1168, float 0.0
  %v1170 = fmul float %v699, %v1169
  %v1171 = call float @llvm.rint.f32(float %v1170)
  %v1172 = call float @llvm.maxnum.f32(float %v1171, float -127.0)
  %v1173 = call float @llvm.minnum.f32(float %v1172, float 127.0)
  %v1174 = fptosi float %v1173 to i8
  br i1 %row_ok, label %sq_1_6_hi, label %scchk_1_6_hi
sq_1_6_hi:
  %v1175 = mul i64 %v1151, %M64
  %v1176 = add i64 %v1175, %row64
  %v1177 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1176
  store i8 %v1174, ptr addrspace(1) %v1177, align 1
  br label %scchk_1_6_hi
scchk_1_6_hi:
  br i1 %is_w0c0, label %sm_1_6_hi, label %nx_1_6_hi
sm_1_6_hi:
  %v1178 = add i64 %m64_sc_off, %v1151
  %v1179 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1178
  store float %v1166, ptr addrspace(1) %v1179, align 4
  br label %nx_1_6_hi
nx_1_6_hi:
  %ok_1_7_hi = icmp ult i32 %v741, %B
  br i1 %ok_1_7_hi, label %st_1_7_hi, label %nx_1_7_hi
st_1_7_hi:
  %v1180 = zext i32 %v741 to i64
  %v1181 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1180
  %v1182 = load float, ptr addrspace(3) %v1181, align 4
  %v1183 = add i64 %v1180, 32
  %v1184 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1183
  %v1185 = load float, ptr addrspace(3) %v1184, align 4
  %v1186 = call float @llvm.maxnum.f32(float %v1182, float %v1185)
  %v1187 = add i64 %v1180, 64
  %v1188 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1187
  %v1189 = load float, ptr addrspace(3) %v1188, align 4
  %v1190 = call float @llvm.maxnum.f32(float %v1186, float %v1189)
  %v1191 = add i64 %v1180, 96
  %v1192 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1191
  %v1193 = load float, ptr addrspace(3) %v1192, align 4
  %v1194 = call float @llvm.maxnum.f32(float %v1190, float %v1193)
  %v1195 = fdiv float %v1194, 127.0
  %v1196 = fcmp ogt float %v1194, 0.0
  %v1197 = fdiv float 127.0, %v1194
  %v1198 = select i1 %v1196, float %v1197, float 0.0
  %v1199 = fmul float %v723, %v1198
  %v1200 = call float @llvm.rint.f32(float %v1199)
  %v1201 = call float @llvm.maxnum.f32(float %v1200, float -127.0)
  %v1202 = call float @llvm.minnum.f32(float %v1201, float 127.0)
  %v1203 = fptosi float %v1202 to i8
  br i1 %row_ok, label %sq_1_7_hi, label %scchk_1_7_hi
sq_1_7_hi:
  %v1204 = mul i64 %v1180, %M64
  %v1205 = add i64 %v1204, %row64
  %v1206 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1205
  store i8 %v1203, ptr addrspace(1) %v1206, align 1
  br label %scchk_1_7_hi
scchk_1_7_hi:
  br i1 %is_w0c0, label %sm_1_7_hi, label %nx_1_7_hi
sm_1_7_hi:
  %v1207 = add i64 %m64_sc_off, %v1180
  %v1208 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1207
  store float %v1195, ptr addrspace(1) %v1208, align 4
  br label %nx_1_7_hi
nx_1_7_hi:
  br label %exit

bloop_lo:
  %bi_lo = phi i32 [ 0, %entry ], [ %bi_lo_n, %bloop_lo_end ]
  %fg0_lo = phi <8 x float> [ zeroinitializer, %entry ], [ %fg0_lo_n, %bloop_lo_end ]
  %fu0_lo = phi <8 x float> [ zeroinitializer, %entry ], [ %fu0_lo_n, %bloop_lo_end ]
  %cbi_lo = icmp ult i32 %bi_lo, %nb
  br i1 %cbi_lo, label %bbody_lo, label %store_lo

bbody_lo:
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 66
  %blkg_lo = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_lo
  %blku_lo = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %gd0_lo = call float @w4_load_f16(ptr addrspace(1) %blkg_lo)
  %ud0_lo = call float @w4_load_f16(ptr addrspace(1) %blku_lo)
  %gd_lo  = fmul float %gd0_lo, 1.250000e-01
  %ud_lo  = fmul float %ud0_lo, 1.250000e-01
  br label %sloop_lo

sloop_lo:
  %ib_lo = phi i32 [ 0, %bbody_lo ], [ %ib_lo_n, %sloop_lo ]
  %ig0_lo = phi <8 x i32> [ zeroinitializer, %bbody_lo ], [ %ig0_lo_n, %sloop_lo ]
  %iu0_lo = phi <8 x i32> [ zeroinitializer, %bbody_lo ], [ %iu0_lo_n, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %v1209 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %v1210 = getelementptr inbounds i8, ptr addrspace(1) %v1209, i64 16
  %v1211 = load <4 x i32>, ptr addrspace(1) %v1209, align 16
  %v1212 = load <4 x i32>, ptr addrspace(1) %v1210, align 16
  %v1213 = shl i64 %ib64_lo, 3
  %v1214 = add i64 %v1213, 2
  %v1215 = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %v1214
  %v1216 = load <2 x i32>, ptr addrspace(1) %v1215, align 2
  %v1217 = extractelement <2 x i32> %v1216, i32 0
  %v1218 = extractelement <2 x i32> %v1216, i32 1
  %v1219 = lshr i32 %v1218, 28
  %v1220 = shl i32 %v1219, 1
  %v1221 = or i32 %v1220, 1
  %v1222 = and i32 %v1217, 255
  %v1223 = and i32 %v1218, 127
  %v1224 = zext i32 %v1222 to i64
  %v1225 = zext i32 %v1223 to i64
  %v1226 = add i64 %v1225, 256
  %v1227 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1224
  %v1228 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1226
  %v1229 = load <2 x i32>, ptr addrspace(3) %v1227, align 8
  %v1230 = load <2 x i32>, ptr addrspace(3) %v1228, align 8
  %v1231 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1229, <2 x i32> %v1230)
  %v1232 = lshr i32 %v1217, 8
  %v1233 = and i32 %v1232, 255
  %v1234 = lshr i32 %v1218, 7
  %v1235 = and i32 %v1234, 127
  %v1236 = zext i32 %v1233 to i64
  %v1237 = zext i32 %v1235 to i64
  %v1238 = add i64 %v1237, 256
  %v1239 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1236
  %v1240 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1238
  %v1241 = load <2 x i32>, ptr addrspace(3) %v1239, align 8
  %v1242 = load <2 x i32>, ptr addrspace(3) %v1240, align 8
  %v1243 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1241, <2 x i32> %v1242)
  %v1244 = lshr i32 %v1217, 16
  %v1245 = and i32 %v1244, 255
  %v1246 = lshr i32 %v1218, 14
  %v1247 = and i32 %v1246, 127
  %v1248 = zext i32 %v1245 to i64
  %v1249 = zext i32 %v1247 to i64
  %v1250 = add i64 %v1249, 256
  %v1251 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1248
  %v1252 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1250
  %v1253 = load <2 x i32>, ptr addrspace(3) %v1251, align 8
  %v1254 = load <2 x i32>, ptr addrspace(3) %v1252, align 8
  %v1255 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1253, <2 x i32> %v1254)
  %v1256 = lshr i32 %v1217, 24
  %v1257 = lshr i32 %v1218, 21
  %v1258 = and i32 %v1257, 127
  %v1259 = zext i32 %v1256 to i64
  %v1260 = zext i32 %v1258 to i64
  %v1261 = add i64 %v1260, 256
  %v1262 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1259
  %v1263 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1261
  %v1264 = load <2 x i32>, ptr addrspace(3) %v1262, align 8
  %v1265 = load <2 x i32>, ptr addrspace(3) %v1263, align 8
  %v1266 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1264, <2 x i32> %v1265)
  %v1267 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1231, <2 x i32> %v1243)
  %v1268 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1255, <2 x i32> %v1266)
  %v1269 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1211, i1 true, <4 x i32> %v1267, <8 x i32> zeroinitializer, i1 false)
  %v1270 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1212, i1 true, <4 x i32> %v1268, <8 x i32> %v1269, i1 false)
  %ig0_lo_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig0_lo, <8 x i32> %v1270, i32 %v1221)
  %v1271 = shl i64 %ib64_lo, 3
  %v1272 = add i64 %v1271, 2
  %v1273 = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %v1272
  %v1274 = load <2 x i32>, ptr addrspace(1) %v1273, align 2
  %v1275 = extractelement <2 x i32> %v1274, i32 0
  %v1276 = extractelement <2 x i32> %v1274, i32 1
  %v1277 = lshr i32 %v1276, 28
  %v1278 = shl i32 %v1277, 1
  %v1279 = or i32 %v1278, 1
  %v1280 = and i32 %v1275, 255
  %v1281 = and i32 %v1276, 127
  %v1282 = zext i32 %v1280 to i64
  %v1283 = zext i32 %v1281 to i64
  %v1284 = add i64 %v1283, 256
  %v1285 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1282
  %v1286 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1284
  %v1287 = load <2 x i32>, ptr addrspace(3) %v1285, align 8
  %v1288 = load <2 x i32>, ptr addrspace(3) %v1286, align 8
  %v1289 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1287, <2 x i32> %v1288)
  %v1290 = lshr i32 %v1275, 8
  %v1291 = and i32 %v1290, 255
  %v1292 = lshr i32 %v1276, 7
  %v1293 = and i32 %v1292, 127
  %v1294 = zext i32 %v1291 to i64
  %v1295 = zext i32 %v1293 to i64
  %v1296 = add i64 %v1295, 256
  %v1297 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1294
  %v1298 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1296
  %v1299 = load <2 x i32>, ptr addrspace(3) %v1297, align 8
  %v1300 = load <2 x i32>, ptr addrspace(3) %v1298, align 8
  %v1301 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1299, <2 x i32> %v1300)
  %v1302 = lshr i32 %v1275, 16
  %v1303 = and i32 %v1302, 255
  %v1304 = lshr i32 %v1276, 14
  %v1305 = and i32 %v1304, 127
  %v1306 = zext i32 %v1303 to i64
  %v1307 = zext i32 %v1305 to i64
  %v1308 = add i64 %v1307, 256
  %v1309 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1306
  %v1310 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1308
  %v1311 = load <2 x i32>, ptr addrspace(3) %v1309, align 8
  %v1312 = load <2 x i32>, ptr addrspace(3) %v1310, align 8
  %v1313 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1311, <2 x i32> %v1312)
  %v1314 = lshr i32 %v1275, 24
  %v1315 = lshr i32 %v1276, 21
  %v1316 = and i32 %v1315, 127
  %v1317 = zext i32 %v1314 to i64
  %v1318 = zext i32 %v1316 to i64
  %v1319 = add i64 %v1318, 256
  %v1320 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1317
  %v1321 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2_lds, i64 0, i64 %v1319
  %v1322 = load <2 x i32>, ptr addrspace(3) %v1320, align 8
  %v1323 = load <2 x i32>, ptr addrspace(3) %v1321, align 8
  %v1324 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1322, <2 x i32> %v1323)
  %v1325 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1289, <2 x i32> %v1301)
  %v1326 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1313, <2 x i32> %v1324)
  %v1327 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1211, i1 true, <4 x i32> %v1325, <8 x i32> zeroinitializer, i1 false)
  %v1328 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1212, i1 true, <4 x i32> %v1326, <8 x i32> %v1327, i1 false)
  %iu0_lo_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu0_lo, <8 x i32> %v1328, i32 %v1279)
  %ib_lo_n = add i32 %ib_lo, 1
  %ib_lo_c = icmp ult i32 %ib_lo_n, 8
  br i1 %ib_lo_c, label %sloop_lo, label %bloop_lo_end

bloop_lo_end:
  %bi_r_lo = mul i64 %bi64_lo, %B_tot64
  %v1329 = add i64 %bi_r_lo, %t0_64
  %v1330 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v1329
  %v1331 = load float, ptr addrspace(1) %v1330, align 4
  %v1332 = bitcast float %v1331 to i32
  %v1333 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v1332)
  %v1334 = bitcast i32 %v1333 to float
  %v1335 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v1332)
  %v1336 = bitcast i32 %v1335 to float
  %v1337 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v1332)
  %v1338 = bitcast i32 %v1337 to float
  %v1339 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v1332)
  %v1340 = bitcast i32 %v1339 to float
  %v1341 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v1332)
  %v1342 = bitcast i32 %v1341 to float
  %v1343 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v1332)
  %v1344 = bitcast i32 %v1343 to float
  %v1345 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v1332)
  %v1346 = bitcast i32 %v1345 to float
  %v1347 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v1332)
  %v1348 = bitcast i32 %v1347 to float
  %v1349 = extractelement <8 x i32> %ig0_lo_n, i32 0
  %v1350 = sitofp i32 %v1349 to float
  %v1351 = fmul float %v1334, %gd_lo
  %v1352 = extractelement <8 x float> %fg0_lo, i32 0
  %v1353 = call float @llvm.fma.f32(float %v1351, float %v1350, float %v1352)
  %v1354 = insertelement <8 x float> %fg0_lo, float %v1353, i32 0
  %v1355 = extractelement <8 x i32> %ig0_lo_n, i32 1
  %v1356 = sitofp i32 %v1355 to float
  %v1357 = fmul float %v1336, %gd_lo
  %v1358 = extractelement <8 x float> %v1354, i32 1
  %v1359 = call float @llvm.fma.f32(float %v1357, float %v1356, float %v1358)
  %v1360 = insertelement <8 x float> %v1354, float %v1359, i32 1
  %v1361 = extractelement <8 x i32> %ig0_lo_n, i32 2
  %v1362 = sitofp i32 %v1361 to float
  %v1363 = fmul float %v1338, %gd_lo
  %v1364 = extractelement <8 x float> %v1360, i32 2
  %v1365 = call float @llvm.fma.f32(float %v1363, float %v1362, float %v1364)
  %v1366 = insertelement <8 x float> %v1360, float %v1365, i32 2
  %v1367 = extractelement <8 x i32> %ig0_lo_n, i32 3
  %v1368 = sitofp i32 %v1367 to float
  %v1369 = fmul float %v1340, %gd_lo
  %v1370 = extractelement <8 x float> %v1366, i32 3
  %v1371 = call float @llvm.fma.f32(float %v1369, float %v1368, float %v1370)
  %v1372 = insertelement <8 x float> %v1366, float %v1371, i32 3
  %v1373 = extractelement <8 x i32> %ig0_lo_n, i32 4
  %v1374 = sitofp i32 %v1373 to float
  %v1375 = fmul float %v1342, %gd_lo
  %v1376 = extractelement <8 x float> %v1372, i32 4
  %v1377 = call float @llvm.fma.f32(float %v1375, float %v1374, float %v1376)
  %v1378 = insertelement <8 x float> %v1372, float %v1377, i32 4
  %v1379 = extractelement <8 x i32> %ig0_lo_n, i32 5
  %v1380 = sitofp i32 %v1379 to float
  %v1381 = fmul float %v1344, %gd_lo
  %v1382 = extractelement <8 x float> %v1378, i32 5
  %v1383 = call float @llvm.fma.f32(float %v1381, float %v1380, float %v1382)
  %v1384 = insertelement <8 x float> %v1378, float %v1383, i32 5
  %v1385 = extractelement <8 x i32> %ig0_lo_n, i32 6
  %v1386 = sitofp i32 %v1385 to float
  %v1387 = fmul float %v1346, %gd_lo
  %v1388 = extractelement <8 x float> %v1384, i32 6
  %v1389 = call float @llvm.fma.f32(float %v1387, float %v1386, float %v1388)
  %v1390 = insertelement <8 x float> %v1384, float %v1389, i32 6
  %v1391 = extractelement <8 x i32> %ig0_lo_n, i32 7
  %v1392 = sitofp i32 %v1391 to float
  %v1393 = fmul float %v1348, %gd_lo
  %v1394 = extractelement <8 x float> %v1390, i32 7
  %v1395 = call float @llvm.fma.f32(float %v1393, float %v1392, float %v1394)
  %v1396 = insertelement <8 x float> %v1390, float %v1395, i32 7
  %fg0_lo_n = bitcast <8 x float> %v1396 to <8 x float>
  %v1397 = extractelement <8 x i32> %iu0_lo_n, i32 0
  %v1398 = sitofp i32 %v1397 to float
  %v1399 = fmul float %v1334, %ud_lo
  %v1400 = extractelement <8 x float> %fu0_lo, i32 0
  %v1401 = call float @llvm.fma.f32(float %v1399, float %v1398, float %v1400)
  %v1402 = insertelement <8 x float> %fu0_lo, float %v1401, i32 0
  %v1403 = extractelement <8 x i32> %iu0_lo_n, i32 1
  %v1404 = sitofp i32 %v1403 to float
  %v1405 = fmul float %v1336, %ud_lo
  %v1406 = extractelement <8 x float> %v1402, i32 1
  %v1407 = call float @llvm.fma.f32(float %v1405, float %v1404, float %v1406)
  %v1408 = insertelement <8 x float> %v1402, float %v1407, i32 1
  %v1409 = extractelement <8 x i32> %iu0_lo_n, i32 2
  %v1410 = sitofp i32 %v1409 to float
  %v1411 = fmul float %v1338, %ud_lo
  %v1412 = extractelement <8 x float> %v1408, i32 2
  %v1413 = call float @llvm.fma.f32(float %v1411, float %v1410, float %v1412)
  %v1414 = insertelement <8 x float> %v1408, float %v1413, i32 2
  %v1415 = extractelement <8 x i32> %iu0_lo_n, i32 3
  %v1416 = sitofp i32 %v1415 to float
  %v1417 = fmul float %v1340, %ud_lo
  %v1418 = extractelement <8 x float> %v1414, i32 3
  %v1419 = call float @llvm.fma.f32(float %v1417, float %v1416, float %v1418)
  %v1420 = insertelement <8 x float> %v1414, float %v1419, i32 3
  %v1421 = extractelement <8 x i32> %iu0_lo_n, i32 4
  %v1422 = sitofp i32 %v1421 to float
  %v1423 = fmul float %v1342, %ud_lo
  %v1424 = extractelement <8 x float> %v1420, i32 4
  %v1425 = call float @llvm.fma.f32(float %v1423, float %v1422, float %v1424)
  %v1426 = insertelement <8 x float> %v1420, float %v1425, i32 4
  %v1427 = extractelement <8 x i32> %iu0_lo_n, i32 5
  %v1428 = sitofp i32 %v1427 to float
  %v1429 = fmul float %v1344, %ud_lo
  %v1430 = extractelement <8 x float> %v1426, i32 5
  %v1431 = call float @llvm.fma.f32(float %v1429, float %v1428, float %v1430)
  %v1432 = insertelement <8 x float> %v1426, float %v1431, i32 5
  %v1433 = extractelement <8 x i32> %iu0_lo_n, i32 6
  %v1434 = sitofp i32 %v1433 to float
  %v1435 = fmul float %v1346, %ud_lo
  %v1436 = extractelement <8 x float> %v1432, i32 6
  %v1437 = call float @llvm.fma.f32(float %v1435, float %v1434, float %v1436)
  %v1438 = insertelement <8 x float> %v1432, float %v1437, i32 6
  %v1439 = extractelement <8 x i32> %iu0_lo_n, i32 7
  %v1440 = sitofp i32 %v1439 to float
  %v1441 = fmul float %v1348, %ud_lo
  %v1442 = extractelement <8 x float> %v1438, i32 7
  %v1443 = call float @llvm.fma.f32(float %v1441, float %v1440, float %v1442)
  %v1444 = insertelement <8 x float> %v1438, float %v1443, i32 7
  %fu0_lo_n = bitcast <8 x float> %v1444 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  br label %bloop_lo

store_lo:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()
  %v1445 = extractelement <8 x float> %fg0_lo, i32 0
  %v1446 = extractelement <8 x float> %fu0_lo, i32 0
  %v1447 = call float @w12_swiglu_clamp_f32(float %v1445, float %v1446, float %clamp_lim)
  %v1448 = call float @llvm.fabs.f32(float %v1447)
  %v1449 = bitcast float %v1448 to i32
  %v1450 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1449)
  %v1451 = bitcast i32 %v1450 to float
  %v1452 = call float @llvm.maxnum.f32(float %v1448, float %v1451)
  %v1453 = bitcast float %v1452 to i32
  %v1454 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1453)
  %v1455 = bitcast i32 %v1454 to float
  %v1456 = call float @llvm.maxnum.f32(float %v1452, float %v1455)
  %v1457 = bitcast float %v1456 to i32
  %v1458 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1457)
  %v1459 = bitcast i32 %v1458 to float
  %v1460 = call float @llvm.maxnum.f32(float %v1456, float %v1459)
  %v1461 = bitcast float %v1460 to i32
  %v1462 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1461)
  %v1463 = bitcast i32 %v1462 to float
  %v1464 = call float @llvm.maxnum.f32(float %v1460, float %v1463)
  %v1465 = add i32 %half, 0
  br i1 %is_c0, label %wmx_0_0_lo, label %wmx_n_0_0_lo
wmx_0_0_lo:
  %v1466 = add i32 %w32, %v1465
  %v1467 = zext i32 %v1466 to i64
  %v1468 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1467
  store float %v1464, ptr addrspace(3) %v1468, align 4
  br label %wmx_n_0_0_lo
wmx_n_0_0_lo:
  %v1469 = extractelement <8 x float> %fg0_lo, i32 1
  %v1470 = extractelement <8 x float> %fu0_lo, i32 1
  %v1471 = call float @w12_swiglu_clamp_f32(float %v1469, float %v1470, float %clamp_lim)
  %v1472 = call float @llvm.fabs.f32(float %v1471)
  %v1473 = bitcast float %v1472 to i32
  %v1474 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1473)
  %v1475 = bitcast i32 %v1474 to float
  %v1476 = call float @llvm.maxnum.f32(float %v1472, float %v1475)
  %v1477 = bitcast float %v1476 to i32
  %v1478 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1477)
  %v1479 = bitcast i32 %v1478 to float
  %v1480 = call float @llvm.maxnum.f32(float %v1476, float %v1479)
  %v1481 = bitcast float %v1480 to i32
  %v1482 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1481)
  %v1483 = bitcast i32 %v1482 to float
  %v1484 = call float @llvm.maxnum.f32(float %v1480, float %v1483)
  %v1485 = bitcast float %v1484 to i32
  %v1486 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1485)
  %v1487 = bitcast i32 %v1486 to float
  %v1488 = call float @llvm.maxnum.f32(float %v1484, float %v1487)
  %v1489 = add i32 %half, 2
  br i1 %is_c0, label %wmx_0_1_lo, label %wmx_n_0_1_lo
wmx_0_1_lo:
  %v1490 = add i32 %w32, %v1489
  %v1491 = zext i32 %v1490 to i64
  %v1492 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1491
  store float %v1488, ptr addrspace(3) %v1492, align 4
  br label %wmx_n_0_1_lo
wmx_n_0_1_lo:
  %v1493 = extractelement <8 x float> %fg0_lo, i32 2
  %v1494 = extractelement <8 x float> %fu0_lo, i32 2
  %v1495 = call float @w12_swiglu_clamp_f32(float %v1493, float %v1494, float %clamp_lim)
  %v1496 = call float @llvm.fabs.f32(float %v1495)
  %v1497 = bitcast float %v1496 to i32
  %v1498 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1497)
  %v1499 = bitcast i32 %v1498 to float
  %v1500 = call float @llvm.maxnum.f32(float %v1496, float %v1499)
  %v1501 = bitcast float %v1500 to i32
  %v1502 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1501)
  %v1503 = bitcast i32 %v1502 to float
  %v1504 = call float @llvm.maxnum.f32(float %v1500, float %v1503)
  %v1505 = bitcast float %v1504 to i32
  %v1506 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1505)
  %v1507 = bitcast i32 %v1506 to float
  %v1508 = call float @llvm.maxnum.f32(float %v1504, float %v1507)
  %v1509 = bitcast float %v1508 to i32
  %v1510 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1509)
  %v1511 = bitcast i32 %v1510 to float
  %v1512 = call float @llvm.maxnum.f32(float %v1508, float %v1511)
  %v1513 = add i32 %half, 4
  br i1 %is_c0, label %wmx_0_2_lo, label %wmx_n_0_2_lo
wmx_0_2_lo:
  %v1514 = add i32 %w32, %v1513
  %v1515 = zext i32 %v1514 to i64
  %v1516 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1515
  store float %v1512, ptr addrspace(3) %v1516, align 4
  br label %wmx_n_0_2_lo
wmx_n_0_2_lo:
  %v1517 = extractelement <8 x float> %fg0_lo, i32 3
  %v1518 = extractelement <8 x float> %fu0_lo, i32 3
  %v1519 = call float @w12_swiglu_clamp_f32(float %v1517, float %v1518, float %clamp_lim)
  %v1520 = call float @llvm.fabs.f32(float %v1519)
  %v1521 = bitcast float %v1520 to i32
  %v1522 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1521)
  %v1523 = bitcast i32 %v1522 to float
  %v1524 = call float @llvm.maxnum.f32(float %v1520, float %v1523)
  %v1525 = bitcast float %v1524 to i32
  %v1526 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1525)
  %v1527 = bitcast i32 %v1526 to float
  %v1528 = call float @llvm.maxnum.f32(float %v1524, float %v1527)
  %v1529 = bitcast float %v1528 to i32
  %v1530 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1529)
  %v1531 = bitcast i32 %v1530 to float
  %v1532 = call float @llvm.maxnum.f32(float %v1528, float %v1531)
  %v1533 = bitcast float %v1532 to i32
  %v1534 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1533)
  %v1535 = bitcast i32 %v1534 to float
  %v1536 = call float @llvm.maxnum.f32(float %v1532, float %v1535)
  %v1537 = add i32 %half, 6
  br i1 %is_c0, label %wmx_0_3_lo, label %wmx_n_0_3_lo
wmx_0_3_lo:
  %v1538 = add i32 %w32, %v1537
  %v1539 = zext i32 %v1538 to i64
  %v1540 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1539
  store float %v1536, ptr addrspace(3) %v1540, align 4
  br label %wmx_n_0_3_lo
wmx_n_0_3_lo:
  %v1541 = extractelement <8 x float> %fg0_lo, i32 4
  %v1542 = extractelement <8 x float> %fu0_lo, i32 4
  %v1543 = call float @w12_swiglu_clamp_f32(float %v1541, float %v1542, float %clamp_lim)
  %v1544 = call float @llvm.fabs.f32(float %v1543)
  %v1545 = bitcast float %v1544 to i32
  %v1546 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1545)
  %v1547 = bitcast i32 %v1546 to float
  %v1548 = call float @llvm.maxnum.f32(float %v1544, float %v1547)
  %v1549 = bitcast float %v1548 to i32
  %v1550 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1549)
  %v1551 = bitcast i32 %v1550 to float
  %v1552 = call float @llvm.maxnum.f32(float %v1548, float %v1551)
  %v1553 = bitcast float %v1552 to i32
  %v1554 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1553)
  %v1555 = bitcast i32 %v1554 to float
  %v1556 = call float @llvm.maxnum.f32(float %v1552, float %v1555)
  %v1557 = bitcast float %v1556 to i32
  %v1558 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1557)
  %v1559 = bitcast i32 %v1558 to float
  %v1560 = call float @llvm.maxnum.f32(float %v1556, float %v1559)
  %v1561 = add i32 %half, 8
  br i1 %is_c0, label %wmx_0_4_lo, label %wmx_n_0_4_lo
wmx_0_4_lo:
  %v1562 = add i32 %w32, %v1561
  %v1563 = zext i32 %v1562 to i64
  %v1564 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1563
  store float %v1560, ptr addrspace(3) %v1564, align 4
  br label %wmx_n_0_4_lo
wmx_n_0_4_lo:
  %v1565 = extractelement <8 x float> %fg0_lo, i32 5
  %v1566 = extractelement <8 x float> %fu0_lo, i32 5
  %v1567 = call float @w12_swiglu_clamp_f32(float %v1565, float %v1566, float %clamp_lim)
  %v1568 = call float @llvm.fabs.f32(float %v1567)
  %v1569 = bitcast float %v1568 to i32
  %v1570 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1569)
  %v1571 = bitcast i32 %v1570 to float
  %v1572 = call float @llvm.maxnum.f32(float %v1568, float %v1571)
  %v1573 = bitcast float %v1572 to i32
  %v1574 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1573)
  %v1575 = bitcast i32 %v1574 to float
  %v1576 = call float @llvm.maxnum.f32(float %v1572, float %v1575)
  %v1577 = bitcast float %v1576 to i32
  %v1578 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1577)
  %v1579 = bitcast i32 %v1578 to float
  %v1580 = call float @llvm.maxnum.f32(float %v1576, float %v1579)
  %v1581 = bitcast float %v1580 to i32
  %v1582 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1581)
  %v1583 = bitcast i32 %v1582 to float
  %v1584 = call float @llvm.maxnum.f32(float %v1580, float %v1583)
  %v1585 = add i32 %half, 10
  br i1 %is_c0, label %wmx_0_5_lo, label %wmx_n_0_5_lo
wmx_0_5_lo:
  %v1586 = add i32 %w32, %v1585
  %v1587 = zext i32 %v1586 to i64
  %v1588 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1587
  store float %v1584, ptr addrspace(3) %v1588, align 4
  br label %wmx_n_0_5_lo
wmx_n_0_5_lo:
  %v1589 = extractelement <8 x float> %fg0_lo, i32 6
  %v1590 = extractelement <8 x float> %fu0_lo, i32 6
  %v1591 = call float @w12_swiglu_clamp_f32(float %v1589, float %v1590, float %clamp_lim)
  %v1592 = call float @llvm.fabs.f32(float %v1591)
  %v1593 = bitcast float %v1592 to i32
  %v1594 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1593)
  %v1595 = bitcast i32 %v1594 to float
  %v1596 = call float @llvm.maxnum.f32(float %v1592, float %v1595)
  %v1597 = bitcast float %v1596 to i32
  %v1598 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1597)
  %v1599 = bitcast i32 %v1598 to float
  %v1600 = call float @llvm.maxnum.f32(float %v1596, float %v1599)
  %v1601 = bitcast float %v1600 to i32
  %v1602 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1601)
  %v1603 = bitcast i32 %v1602 to float
  %v1604 = call float @llvm.maxnum.f32(float %v1600, float %v1603)
  %v1605 = bitcast float %v1604 to i32
  %v1606 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1605)
  %v1607 = bitcast i32 %v1606 to float
  %v1608 = call float @llvm.maxnum.f32(float %v1604, float %v1607)
  %v1609 = add i32 %half, 12
  br i1 %is_c0, label %wmx_0_6_lo, label %wmx_n_0_6_lo
wmx_0_6_lo:
  %v1610 = add i32 %w32, %v1609
  %v1611 = zext i32 %v1610 to i64
  %v1612 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1611
  store float %v1608, ptr addrspace(3) %v1612, align 4
  br label %wmx_n_0_6_lo
wmx_n_0_6_lo:
  %v1613 = extractelement <8 x float> %fg0_lo, i32 7
  %v1614 = extractelement <8 x float> %fu0_lo, i32 7
  %v1615 = call float @w12_swiglu_clamp_f32(float %v1613, float %v1614, float %clamp_lim)
  %v1616 = call float @llvm.fabs.f32(float %v1615)
  %v1617 = bitcast float %v1616 to i32
  %v1618 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1617)
  %v1619 = bitcast i32 %v1618 to float
  %v1620 = call float @llvm.maxnum.f32(float %v1616, float %v1619)
  %v1621 = bitcast float %v1620 to i32
  %v1622 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1621)
  %v1623 = bitcast i32 %v1622 to float
  %v1624 = call float @llvm.maxnum.f32(float %v1620, float %v1623)
  %v1625 = bitcast float %v1624 to i32
  %v1626 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1625)
  %v1627 = bitcast i32 %v1626 to float
  %v1628 = call float @llvm.maxnum.f32(float %v1624, float %v1627)
  %v1629 = bitcast float %v1628 to i32
  %v1630 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1629)
  %v1631 = bitcast i32 %v1630 to float
  %v1632 = call float @llvm.maxnum.f32(float %v1628, float %v1631)
  %v1633 = add i32 %half, 14
  br i1 %is_c0, label %wmx_0_7_lo, label %wmx_n_0_7_lo
wmx_0_7_lo:
  %v1634 = add i32 %w32, %v1633
  %v1635 = zext i32 %v1634 to i64
  %v1636 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1635
  store float %v1632, ptr addrspace(3) %v1636, align 4
  br label %wmx_n_0_7_lo
wmx_n_0_7_lo:
  call void @llvm.amdgcn.s.barrier()
  %ok_0_0_lo = icmp ult i32 %v1465, %B
  br i1 %ok_0_0_lo, label %st_0_0_lo, label %nx_0_0_lo
st_0_0_lo:
  %v1637 = zext i32 %v1465 to i64
  %v1638 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1637
  %v1639 = load float, ptr addrspace(3) %v1638, align 4
  %v1640 = add i64 %v1637, 32
  %v1641 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1640
  %v1642 = load float, ptr addrspace(3) %v1641, align 4
  %v1643 = call float @llvm.maxnum.f32(float %v1639, float %v1642)
  %v1644 = add i64 %v1637, 64
  %v1645 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1644
  %v1646 = load float, ptr addrspace(3) %v1645, align 4
  %v1647 = call float @llvm.maxnum.f32(float %v1643, float %v1646)
  %v1648 = add i64 %v1637, 96
  %v1649 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1648
  %v1650 = load float, ptr addrspace(3) %v1649, align 4
  %v1651 = call float @llvm.maxnum.f32(float %v1647, float %v1650)
  %v1652 = fdiv float %v1651, 127.0
  %v1653 = fcmp ogt float %v1651, 0.0
  %v1654 = fdiv float 127.0, %v1651
  %v1655 = select i1 %v1653, float %v1654, float 0.0
  %v1656 = fmul float %v1447, %v1655
  %v1657 = call float @llvm.rint.f32(float %v1656)
  %v1658 = call float @llvm.maxnum.f32(float %v1657, float -127.0)
  %v1659 = call float @llvm.minnum.f32(float %v1658, float 127.0)
  %v1660 = fptosi float %v1659 to i8
  br i1 %row_ok, label %sq_0_0_lo, label %scchk_0_0_lo
sq_0_0_lo:
  %v1661 = mul i64 %v1637, %M64
  %v1662 = add i64 %v1661, %row64
  %v1663 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1662
  store i8 %v1660, ptr addrspace(1) %v1663, align 1
  br label %scchk_0_0_lo
scchk_0_0_lo:
  br i1 %is_w0c0, label %sm_0_0_lo, label %nx_0_0_lo
sm_0_0_lo:
  %v1664 = add i64 %m64_sc_off, %v1637
  %v1665 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1664
  store float %v1652, ptr addrspace(1) %v1665, align 4
  br label %nx_0_0_lo
nx_0_0_lo:
  %ok_0_1_lo = icmp ult i32 %v1489, %B
  br i1 %ok_0_1_lo, label %st_0_1_lo, label %nx_0_1_lo
st_0_1_lo:
  %v1666 = zext i32 %v1489 to i64
  %v1667 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1666
  %v1668 = load float, ptr addrspace(3) %v1667, align 4
  %v1669 = add i64 %v1666, 32
  %v1670 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1669
  %v1671 = load float, ptr addrspace(3) %v1670, align 4
  %v1672 = call float @llvm.maxnum.f32(float %v1668, float %v1671)
  %v1673 = add i64 %v1666, 64
  %v1674 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1673
  %v1675 = load float, ptr addrspace(3) %v1674, align 4
  %v1676 = call float @llvm.maxnum.f32(float %v1672, float %v1675)
  %v1677 = add i64 %v1666, 96
  %v1678 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1677
  %v1679 = load float, ptr addrspace(3) %v1678, align 4
  %v1680 = call float @llvm.maxnum.f32(float %v1676, float %v1679)
  %v1681 = fdiv float %v1680, 127.0
  %v1682 = fcmp ogt float %v1680, 0.0
  %v1683 = fdiv float 127.0, %v1680
  %v1684 = select i1 %v1682, float %v1683, float 0.0
  %v1685 = fmul float %v1471, %v1684
  %v1686 = call float @llvm.rint.f32(float %v1685)
  %v1687 = call float @llvm.maxnum.f32(float %v1686, float -127.0)
  %v1688 = call float @llvm.minnum.f32(float %v1687, float 127.0)
  %v1689 = fptosi float %v1688 to i8
  br i1 %row_ok, label %sq_0_1_lo, label %scchk_0_1_lo
sq_0_1_lo:
  %v1690 = mul i64 %v1666, %M64
  %v1691 = add i64 %v1690, %row64
  %v1692 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1691
  store i8 %v1689, ptr addrspace(1) %v1692, align 1
  br label %scchk_0_1_lo
scchk_0_1_lo:
  br i1 %is_w0c0, label %sm_0_1_lo, label %nx_0_1_lo
sm_0_1_lo:
  %v1693 = add i64 %m64_sc_off, %v1666
  %v1694 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1693
  store float %v1681, ptr addrspace(1) %v1694, align 4
  br label %nx_0_1_lo
nx_0_1_lo:
  %ok_0_2_lo = icmp ult i32 %v1513, %B
  br i1 %ok_0_2_lo, label %st_0_2_lo, label %nx_0_2_lo
st_0_2_lo:
  %v1695 = zext i32 %v1513 to i64
  %v1696 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1695
  %v1697 = load float, ptr addrspace(3) %v1696, align 4
  %v1698 = add i64 %v1695, 32
  %v1699 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1698
  %v1700 = load float, ptr addrspace(3) %v1699, align 4
  %v1701 = call float @llvm.maxnum.f32(float %v1697, float %v1700)
  %v1702 = add i64 %v1695, 64
  %v1703 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1702
  %v1704 = load float, ptr addrspace(3) %v1703, align 4
  %v1705 = call float @llvm.maxnum.f32(float %v1701, float %v1704)
  %v1706 = add i64 %v1695, 96
  %v1707 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1706
  %v1708 = load float, ptr addrspace(3) %v1707, align 4
  %v1709 = call float @llvm.maxnum.f32(float %v1705, float %v1708)
  %v1710 = fdiv float %v1709, 127.0
  %v1711 = fcmp ogt float %v1709, 0.0
  %v1712 = fdiv float 127.0, %v1709
  %v1713 = select i1 %v1711, float %v1712, float 0.0
  %v1714 = fmul float %v1495, %v1713
  %v1715 = call float @llvm.rint.f32(float %v1714)
  %v1716 = call float @llvm.maxnum.f32(float %v1715, float -127.0)
  %v1717 = call float @llvm.minnum.f32(float %v1716, float 127.0)
  %v1718 = fptosi float %v1717 to i8
  br i1 %row_ok, label %sq_0_2_lo, label %scchk_0_2_lo
sq_0_2_lo:
  %v1719 = mul i64 %v1695, %M64
  %v1720 = add i64 %v1719, %row64
  %v1721 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1720
  store i8 %v1718, ptr addrspace(1) %v1721, align 1
  br label %scchk_0_2_lo
scchk_0_2_lo:
  br i1 %is_w0c0, label %sm_0_2_lo, label %nx_0_2_lo
sm_0_2_lo:
  %v1722 = add i64 %m64_sc_off, %v1695
  %v1723 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1722
  store float %v1710, ptr addrspace(1) %v1723, align 4
  br label %nx_0_2_lo
nx_0_2_lo:
  %ok_0_3_lo = icmp ult i32 %v1537, %B
  br i1 %ok_0_3_lo, label %st_0_3_lo, label %nx_0_3_lo
st_0_3_lo:
  %v1724 = zext i32 %v1537 to i64
  %v1725 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1724
  %v1726 = load float, ptr addrspace(3) %v1725, align 4
  %v1727 = add i64 %v1724, 32
  %v1728 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1727
  %v1729 = load float, ptr addrspace(3) %v1728, align 4
  %v1730 = call float @llvm.maxnum.f32(float %v1726, float %v1729)
  %v1731 = add i64 %v1724, 64
  %v1732 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1731
  %v1733 = load float, ptr addrspace(3) %v1732, align 4
  %v1734 = call float @llvm.maxnum.f32(float %v1730, float %v1733)
  %v1735 = add i64 %v1724, 96
  %v1736 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1735
  %v1737 = load float, ptr addrspace(3) %v1736, align 4
  %v1738 = call float @llvm.maxnum.f32(float %v1734, float %v1737)
  %v1739 = fdiv float %v1738, 127.0
  %v1740 = fcmp ogt float %v1738, 0.0
  %v1741 = fdiv float 127.0, %v1738
  %v1742 = select i1 %v1740, float %v1741, float 0.0
  %v1743 = fmul float %v1519, %v1742
  %v1744 = call float @llvm.rint.f32(float %v1743)
  %v1745 = call float @llvm.maxnum.f32(float %v1744, float -127.0)
  %v1746 = call float @llvm.minnum.f32(float %v1745, float 127.0)
  %v1747 = fptosi float %v1746 to i8
  br i1 %row_ok, label %sq_0_3_lo, label %scchk_0_3_lo
sq_0_3_lo:
  %v1748 = mul i64 %v1724, %M64
  %v1749 = add i64 %v1748, %row64
  %v1750 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1749
  store i8 %v1747, ptr addrspace(1) %v1750, align 1
  br label %scchk_0_3_lo
scchk_0_3_lo:
  br i1 %is_w0c0, label %sm_0_3_lo, label %nx_0_3_lo
sm_0_3_lo:
  %v1751 = add i64 %m64_sc_off, %v1724
  %v1752 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1751
  store float %v1739, ptr addrspace(1) %v1752, align 4
  br label %nx_0_3_lo
nx_0_3_lo:
  %ok_0_4_lo = icmp ult i32 %v1561, %B
  br i1 %ok_0_4_lo, label %st_0_4_lo, label %nx_0_4_lo
st_0_4_lo:
  %v1753 = zext i32 %v1561 to i64
  %v1754 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1753
  %v1755 = load float, ptr addrspace(3) %v1754, align 4
  %v1756 = add i64 %v1753, 32
  %v1757 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1756
  %v1758 = load float, ptr addrspace(3) %v1757, align 4
  %v1759 = call float @llvm.maxnum.f32(float %v1755, float %v1758)
  %v1760 = add i64 %v1753, 64
  %v1761 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1760
  %v1762 = load float, ptr addrspace(3) %v1761, align 4
  %v1763 = call float @llvm.maxnum.f32(float %v1759, float %v1762)
  %v1764 = add i64 %v1753, 96
  %v1765 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1764
  %v1766 = load float, ptr addrspace(3) %v1765, align 4
  %v1767 = call float @llvm.maxnum.f32(float %v1763, float %v1766)
  %v1768 = fdiv float %v1767, 127.0
  %v1769 = fcmp ogt float %v1767, 0.0
  %v1770 = fdiv float 127.0, %v1767
  %v1771 = select i1 %v1769, float %v1770, float 0.0
  %v1772 = fmul float %v1543, %v1771
  %v1773 = call float @llvm.rint.f32(float %v1772)
  %v1774 = call float @llvm.maxnum.f32(float %v1773, float -127.0)
  %v1775 = call float @llvm.minnum.f32(float %v1774, float 127.0)
  %v1776 = fptosi float %v1775 to i8
  br i1 %row_ok, label %sq_0_4_lo, label %scchk_0_4_lo
sq_0_4_lo:
  %v1777 = mul i64 %v1753, %M64
  %v1778 = add i64 %v1777, %row64
  %v1779 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1778
  store i8 %v1776, ptr addrspace(1) %v1779, align 1
  br label %scchk_0_4_lo
scchk_0_4_lo:
  br i1 %is_w0c0, label %sm_0_4_lo, label %nx_0_4_lo
sm_0_4_lo:
  %v1780 = add i64 %m64_sc_off, %v1753
  %v1781 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1780
  store float %v1768, ptr addrspace(1) %v1781, align 4
  br label %nx_0_4_lo
nx_0_4_lo:
  %ok_0_5_lo = icmp ult i32 %v1585, %B
  br i1 %ok_0_5_lo, label %st_0_5_lo, label %nx_0_5_lo
st_0_5_lo:
  %v1782 = zext i32 %v1585 to i64
  %v1783 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1782
  %v1784 = load float, ptr addrspace(3) %v1783, align 4
  %v1785 = add i64 %v1782, 32
  %v1786 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1785
  %v1787 = load float, ptr addrspace(3) %v1786, align 4
  %v1788 = call float @llvm.maxnum.f32(float %v1784, float %v1787)
  %v1789 = add i64 %v1782, 64
  %v1790 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1789
  %v1791 = load float, ptr addrspace(3) %v1790, align 4
  %v1792 = call float @llvm.maxnum.f32(float %v1788, float %v1791)
  %v1793 = add i64 %v1782, 96
  %v1794 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1793
  %v1795 = load float, ptr addrspace(3) %v1794, align 4
  %v1796 = call float @llvm.maxnum.f32(float %v1792, float %v1795)
  %v1797 = fdiv float %v1796, 127.0
  %v1798 = fcmp ogt float %v1796, 0.0
  %v1799 = fdiv float 127.0, %v1796
  %v1800 = select i1 %v1798, float %v1799, float 0.0
  %v1801 = fmul float %v1567, %v1800
  %v1802 = call float @llvm.rint.f32(float %v1801)
  %v1803 = call float @llvm.maxnum.f32(float %v1802, float -127.0)
  %v1804 = call float @llvm.minnum.f32(float %v1803, float 127.0)
  %v1805 = fptosi float %v1804 to i8
  br i1 %row_ok, label %sq_0_5_lo, label %scchk_0_5_lo
sq_0_5_lo:
  %v1806 = mul i64 %v1782, %M64
  %v1807 = add i64 %v1806, %row64
  %v1808 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1807
  store i8 %v1805, ptr addrspace(1) %v1808, align 1
  br label %scchk_0_5_lo
scchk_0_5_lo:
  br i1 %is_w0c0, label %sm_0_5_lo, label %nx_0_5_lo
sm_0_5_lo:
  %v1809 = add i64 %m64_sc_off, %v1782
  %v1810 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1809
  store float %v1797, ptr addrspace(1) %v1810, align 4
  br label %nx_0_5_lo
nx_0_5_lo:
  %ok_0_6_lo = icmp ult i32 %v1609, %B
  br i1 %ok_0_6_lo, label %st_0_6_lo, label %nx_0_6_lo
st_0_6_lo:
  %v1811 = zext i32 %v1609 to i64
  %v1812 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1811
  %v1813 = load float, ptr addrspace(3) %v1812, align 4
  %v1814 = add i64 %v1811, 32
  %v1815 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1814
  %v1816 = load float, ptr addrspace(3) %v1815, align 4
  %v1817 = call float @llvm.maxnum.f32(float %v1813, float %v1816)
  %v1818 = add i64 %v1811, 64
  %v1819 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1818
  %v1820 = load float, ptr addrspace(3) %v1819, align 4
  %v1821 = call float @llvm.maxnum.f32(float %v1817, float %v1820)
  %v1822 = add i64 %v1811, 96
  %v1823 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1822
  %v1824 = load float, ptr addrspace(3) %v1823, align 4
  %v1825 = call float @llvm.maxnum.f32(float %v1821, float %v1824)
  %v1826 = fdiv float %v1825, 127.0
  %v1827 = fcmp ogt float %v1825, 0.0
  %v1828 = fdiv float 127.0, %v1825
  %v1829 = select i1 %v1827, float %v1828, float 0.0
  %v1830 = fmul float %v1591, %v1829
  %v1831 = call float @llvm.rint.f32(float %v1830)
  %v1832 = call float @llvm.maxnum.f32(float %v1831, float -127.0)
  %v1833 = call float @llvm.minnum.f32(float %v1832, float 127.0)
  %v1834 = fptosi float %v1833 to i8
  br i1 %row_ok, label %sq_0_6_lo, label %scchk_0_6_lo
sq_0_6_lo:
  %v1835 = mul i64 %v1811, %M64
  %v1836 = add i64 %v1835, %row64
  %v1837 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1836
  store i8 %v1834, ptr addrspace(1) %v1837, align 1
  br label %scchk_0_6_lo
scchk_0_6_lo:
  br i1 %is_w0c0, label %sm_0_6_lo, label %nx_0_6_lo
sm_0_6_lo:
  %v1838 = add i64 %m64_sc_off, %v1811
  %v1839 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1838
  store float %v1826, ptr addrspace(1) %v1839, align 4
  br label %nx_0_6_lo
nx_0_6_lo:
  %ok_0_7_lo = icmp ult i32 %v1633, %B
  br i1 %ok_0_7_lo, label %st_0_7_lo, label %nx_0_7_lo
st_0_7_lo:
  %v1840 = zext i32 %v1633 to i64
  %v1841 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1840
  %v1842 = load float, ptr addrspace(3) %v1841, align 4
  %v1843 = add i64 %v1840, 32
  %v1844 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1843
  %v1845 = load float, ptr addrspace(3) %v1844, align 4
  %v1846 = call float @llvm.maxnum.f32(float %v1842, float %v1845)
  %v1847 = add i64 %v1840, 64
  %v1848 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1847
  %v1849 = load float, ptr addrspace(3) %v1848, align 4
  %v1850 = call float @llvm.maxnum.f32(float %v1846, float %v1849)
  %v1851 = add i64 %v1840, 96
  %v1852 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2_lds, i64 %v1851
  %v1853 = load float, ptr addrspace(3) %v1852, align 4
  %v1854 = call float @llvm.maxnum.f32(float %v1850, float %v1853)
  %v1855 = fdiv float %v1854, 127.0
  %v1856 = fcmp ogt float %v1854, 0.0
  %v1857 = fdiv float 127.0, %v1854
  %v1858 = select i1 %v1856, float %v1857, float 0.0
  %v1859 = fmul float %v1615, %v1858
  %v1860 = call float @llvm.rint.f32(float %v1859)
  %v1861 = call float @llvm.maxnum.f32(float %v1860, float -127.0)
  %v1862 = call float @llvm.minnum.f32(float %v1861, float 127.0)
  %v1863 = fptosi float %v1862 to i8
  br i1 %row_ok, label %sq_0_7_lo, label %scchk_0_7_lo
sq_0_7_lo:
  %v1864 = mul i64 %v1840, %M64
  %v1865 = add i64 %v1864, %row64
  %v1866 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1865
  store i8 %v1863, ptr addrspace(1) %v1866, align 1
  br label %scchk_0_7_lo
scchk_0_7_lo:
  br i1 %is_w0c0, label %sm_0_7_lo, label %nx_0_7_lo
sm_0_7_lo:
  %v1867 = add i64 %m64_sc_off, %v1840
  %v1868 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1867
  store float %v1855, ptr addrspace(1) %v1868, align 4
  br label %nx_0_7_lo
nx_0_7_lo:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_moe_gu_swiglu_iq2xs_wmma32_i8_w32 — Mega-MoE IQ2XS GU+SwiGLU (Q8_256 -> Q8_64)
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xs_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, i32 %B_tot, float %clamp_lim) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %grid_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 2048
  %ks_glb   = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 69824
  %tid64    = zext i32 %tid to i64
  %v1 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %tid64
  %v2 = load <2 x i32>, ptr addrspace(1) %v1, align 8
  %v3 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %tid64
  store <2 x i32> %v2, ptr addrspace(3) %v3, align 8
  %v4 = add i64 %tid64, 128
  %v5 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v4
  %v6 = load <2 x i32>, ptr addrspace(1) %v5, align 8
  %v7 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v4
  store <2 x i32> %v6, ptr addrspace(3) %v7, align 8
  %v8 = add i64 %tid64, 256
  %v9 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v8
  %v10 = load <2 x i32>, ptr addrspace(1) %v9, align 8
  %v11 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v8
  store <2 x i32> %v10, ptr addrspace(3) %v11, align 8
  %v12 = add i64 %tid64, 384
  %v13 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v12
  %v14 = load <2 x i32>, ptr addrspace(1) %v13, align 8
  %v15 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v12
  store <2 x i32> %v14, ptr addrspace(3) %v15, align 8
  %v16 = add i64 %tid64, 512
  %v17 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %v18 = load <2 x i32>, ptr addrspace(1) %v17, align 8
  %v19 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v16
  store <2 x i32> %v18, ptr addrspace(3) %v19, align 8
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wg_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_u    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %wu_u64  = load i64, ptr addrspace(1) %dp_u, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %mid_u64 = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wg      = inttoptr i64 %wg_u64 to ptr addrspace(1)
  %Wu      = inttoptr i64 %wu_u64 to ptr addrspace(1)
  %mid_out = inttoptr i64 %mid_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %has_hi  = icmp ugt i32 %B, 16
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64c  = zext i32 %b0_cl to i64
  %b1_64c  = zext i32 %b1_cl to i64
  %pt0     = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b0_64c
  %t0_32   = load i32, ptr addrspace(1) %pt0, align 4
  %pt1     = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b1_64c
  %t1_32   = load i32, ptr addrspace(1) %pt1, align 4
  %t0_64   = zext i32 %t0_32 to i64
  %t1_64   = zext i32 %t1_32 to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %B_tot64 = zext i32 %B_tot to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 74
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off
  %m32_off = shl i64 %M64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %m32_off
  %mblk64  = zext i32 %mblk to i64
  %m64_sc_off = shl i64 %mblk64, 5
  %is_c0   = icmp eq i32 %l16, 0
  %is_w0   = icmp eq i32 %wave, 0
  %is_w0c0 = and i1 %is_w0, %is_c0
  %w32     = shl i32 %wave, 5
  %hx8     = xor i32 %lane, 8
  %hp_x8   = shl i32 %hx8, 2
  %hx4     = xor i32 %lane, 4
  %hp_x4   = shl i32 %hx4, 2
  %hx2     = xor i32 %lane, 2
  %hp_x2   = shl i32 %hx2, 2
  %hx1     = xor i32 %lane, 1
  %hp_x1   = shl i32 %hx1, 2
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi = phi i32 [ 0, %entry ], [ %bi_hi_n, %bloop_hi_end ]
  %fg0_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fg0_hi_n, %bloop_hi_end ]
  %fu0_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fu0_hi_n, %bloop_hi_end ]
  %fg1_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fg1_hi_n, %bloop_hi_end ]
  %fu1_hi = phi <8 x float> [ zeroinitializer, %entry ], [ %fu1_hi_n, %bloop_hi_end ]
  %cbi_hi = icmp ult i32 %bi_hi, %nb
  br i1 %cbi_hi, label %bbody_hi, label %store_hi

bbody_hi:
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 74
  %blkg_hi = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_hi
  %blku_hi = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %gd0_hi = call float @w4_load_f16(ptr addrspace(1) %blkg_hi)
  %ud0_hi = call float @w4_load_f16(ptr addrspace(1) %blku_hi)
  %gd_hi  = fmul float %gd0_hi, 1.250000e-01
  %ud_hi  = fmul float %ud0_hi, 1.250000e-01
  br label %sloop_hi

sloop_hi:
  %ib_hi = phi i32 [ 0, %bbody_hi ], [ %ib_hi_n, %sloop_hi ]
  %ig0_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %ig0_hi_n, %sloop_hi ]
  %iu0_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %iu0_hi_n, %sloop_hi ]
  %ig1_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %ig1_hi_n, %sloop_hi ]
  %iu1_hi = phi <8 x i32> [ zeroinitializer, %bbody_hi ], [ %iu1_hi_n, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %v20 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %v21 = getelementptr inbounds i8, ptr addrspace(1) %v20, i64 16
  %v22 = load <4 x i32>, ptr addrspace(1) %v20, align 16
  %v23 = load <4 x i32>, ptr addrspace(1) %v21, align 16
  %v24 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %v25 = getelementptr inbounds i8, ptr addrspace(1) %v24, i64 16
  %v26 = load <4 x i32>, ptr addrspace(1) %v24, align 16
  %v27 = load <4 x i32>, ptr addrspace(1) %v25, align 16
  %v28 = shl i64 %ib64_hi, 3
  %v29 = add i64 %v28, 2
  %v30 = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %v29
  %v31 = load <2 x i32>, ptr addrspace(1) %v30, align 2
  %v32 = extractelement <2 x i32> %v31, i32 0
  %v33 = extractelement <2 x i32> %v31, i32 1
  %v34 = add i64 %ib64_hi, 66
  %v35 = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %v34
  %v36 = load i8, ptr addrspace(1) %v35, align 1
  %v37 = zext i8 %v36 to i32
  %v38 = and i32 %v37, 15
  %v39 = lshr i32 %v37, 4
  %v40 = shl i32 %v38, 1
  %v41 = shl i32 %v39, 1
  %v42 = or i32 %v40, 1
  %v43 = or i32 %v41, 1
  %v44 = and i32 %v32, 65535
  %v45 = lshr i32 %v32, 16
  %v46 = and i32 %v33, 65535
  %v47 = lshr i32 %v33, 16
  %v48 = and i32 %v44, 511
  %v49 = lshr i32 %v44, 9
  %v50 = zext i32 %v48 to i64
  %v51 = zext i32 %v49 to i64
  %v52 = add i64 %v51, 512
  %v53 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v50
  %v54 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v52
  %v55 = load <2 x i32>, ptr addrspace(3) %v53, align 8
  %v56 = load <2 x i32>, ptr addrspace(3) %v54, align 8
  %v57 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v55, <2 x i32> %v56)
  %v58 = and i32 %v45, 511
  %v59 = lshr i32 %v45, 9
  %v60 = zext i32 %v58 to i64
  %v61 = zext i32 %v59 to i64
  %v62 = add i64 %v61, 512
  %v63 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v60
  %v64 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v62
  %v65 = load <2 x i32>, ptr addrspace(3) %v63, align 8
  %v66 = load <2 x i32>, ptr addrspace(3) %v64, align 8
  %v67 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v65, <2 x i32> %v66)
  %v68 = and i32 %v46, 511
  %v69 = lshr i32 %v46, 9
  %v70 = zext i32 %v68 to i64
  %v71 = zext i32 %v69 to i64
  %v72 = add i64 %v71, 512
  %v73 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v70
  %v74 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v72
  %v75 = load <2 x i32>, ptr addrspace(3) %v73, align 8
  %v76 = load <2 x i32>, ptr addrspace(3) %v74, align 8
  %v77 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v75, <2 x i32> %v76)
  %v78 = and i32 %v47, 511
  %v79 = lshr i32 %v47, 9
  %v80 = zext i32 %v78 to i64
  %v81 = zext i32 %v79 to i64
  %v82 = add i64 %v81, 512
  %v83 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v80
  %v84 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v82
  %v85 = load <2 x i32>, ptr addrspace(3) %v83, align 8
  %v86 = load <2 x i32>, ptr addrspace(3) %v84, align 8
  %v87 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v85, <2 x i32> %v86)
  %v88 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v57, <2 x i32> %v67)
  %v89 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v77, <2 x i32> %v87)
  %v90 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v22, i1 true, <4 x i32> %v88, <8 x i32> zeroinitializer, i1 false)
  %v91 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v23, i1 true, <4 x i32> %v89, <8 x i32> zeroinitializer, i1 false)
  %v92 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig0_hi, <8 x i32> %v90, i32 %v42)
  %ig0_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v92, <8 x i32> %v91, i32 %v43)
  %v93 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v26, i1 true, <4 x i32> %v88, <8 x i32> zeroinitializer, i1 false)
  %v94 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v27, i1 true, <4 x i32> %v89, <8 x i32> zeroinitializer, i1 false)
  %v95 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig1_hi, <8 x i32> %v93, i32 %v42)
  %ig1_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v95, <8 x i32> %v94, i32 %v43)
  %v96 = shl i64 %ib64_hi, 3
  %v97 = add i64 %v96, 2
  %v98 = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %v97
  %v99 = load <2 x i32>, ptr addrspace(1) %v98, align 2
  %v100 = extractelement <2 x i32> %v99, i32 0
  %v101 = extractelement <2 x i32> %v99, i32 1
  %v102 = add i64 %ib64_hi, 66
  %v103 = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %v102
  %v104 = load i8, ptr addrspace(1) %v103, align 1
  %v105 = zext i8 %v104 to i32
  %v106 = and i32 %v105, 15
  %v107 = lshr i32 %v105, 4
  %v108 = shl i32 %v106, 1
  %v109 = shl i32 %v107, 1
  %v110 = or i32 %v108, 1
  %v111 = or i32 %v109, 1
  %v112 = and i32 %v100, 65535
  %v113 = lshr i32 %v100, 16
  %v114 = and i32 %v101, 65535
  %v115 = lshr i32 %v101, 16
  %v116 = and i32 %v112, 511
  %v117 = lshr i32 %v112, 9
  %v118 = zext i32 %v116 to i64
  %v119 = zext i32 %v117 to i64
  %v120 = add i64 %v119, 512
  %v121 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v118
  %v122 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v120
  %v123 = load <2 x i32>, ptr addrspace(3) %v121, align 8
  %v124 = load <2 x i32>, ptr addrspace(3) %v122, align 8
  %v125 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v123, <2 x i32> %v124)
  %v126 = and i32 %v113, 511
  %v127 = lshr i32 %v113, 9
  %v128 = zext i32 %v126 to i64
  %v129 = zext i32 %v127 to i64
  %v130 = add i64 %v129, 512
  %v131 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v128
  %v132 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v130
  %v133 = load <2 x i32>, ptr addrspace(3) %v131, align 8
  %v134 = load <2 x i32>, ptr addrspace(3) %v132, align 8
  %v135 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v133, <2 x i32> %v134)
  %v136 = and i32 %v114, 511
  %v137 = lshr i32 %v114, 9
  %v138 = zext i32 %v136 to i64
  %v139 = zext i32 %v137 to i64
  %v140 = add i64 %v139, 512
  %v141 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v138
  %v142 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v140
  %v143 = load <2 x i32>, ptr addrspace(3) %v141, align 8
  %v144 = load <2 x i32>, ptr addrspace(3) %v142, align 8
  %v145 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v143, <2 x i32> %v144)
  %v146 = and i32 %v115, 511
  %v147 = lshr i32 %v115, 9
  %v148 = zext i32 %v146 to i64
  %v149 = zext i32 %v147 to i64
  %v150 = add i64 %v149, 512
  %v151 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v148
  %v152 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v150
  %v153 = load <2 x i32>, ptr addrspace(3) %v151, align 8
  %v154 = load <2 x i32>, ptr addrspace(3) %v152, align 8
  %v155 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v153, <2 x i32> %v154)
  %v156 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v125, <2 x i32> %v135)
  %v157 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v145, <2 x i32> %v155)
  %v158 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v22, i1 true, <4 x i32> %v156, <8 x i32> zeroinitializer, i1 false)
  %v159 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v23, i1 true, <4 x i32> %v157, <8 x i32> zeroinitializer, i1 false)
  %v160 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu0_hi, <8 x i32> %v158, i32 %v110)
  %iu0_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v160, <8 x i32> %v159, i32 %v111)
  %v161 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v26, i1 true, <4 x i32> %v156, <8 x i32> zeroinitializer, i1 false)
  %v162 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v27, i1 true, <4 x i32> %v157, <8 x i32> zeroinitializer, i1 false)
  %v163 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu1_hi, <8 x i32> %v161, i32 %v110)
  %iu1_hi_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v163, <8 x i32> %v162, i32 %v111)
  %ib_hi_n = add i32 %ib_hi, 1
  %ib_hi_c = icmp ult i32 %ib_hi_n, 8
  br i1 %ib_hi_c, label %sloop_hi, label %bloop_hi_end

bloop_hi_end:
  %bi_r_hi = mul i64 %bi64_hi, %B_tot64
  %v164 = add i64 %bi_r_hi, %t0_64
  %v165 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v164
  %v166 = load float, ptr addrspace(1) %v165, align 4
  %v167 = bitcast float %v166 to i32
  %v168 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v167)
  %v169 = bitcast i32 %v168 to float
  %v170 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v167)
  %v171 = bitcast i32 %v170 to float
  %v172 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v167)
  %v173 = bitcast i32 %v172 to float
  %v174 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v167)
  %v175 = bitcast i32 %v174 to float
  %v176 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v167)
  %v177 = bitcast i32 %v176 to float
  %v178 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v167)
  %v179 = bitcast i32 %v178 to float
  %v180 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v167)
  %v181 = bitcast i32 %v180 to float
  %v182 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v167)
  %v183 = bitcast i32 %v182 to float
  %v184 = extractelement <8 x i32> %ig0_hi_n, i32 0
  %v185 = sitofp i32 %v184 to float
  %v186 = fmul float %v169, %gd_hi
  %v187 = extractelement <8 x float> %fg0_hi, i32 0
  %v188 = call float @llvm.fma.f32(float %v186, float %v185, float %v187)
  %v189 = insertelement <8 x float> %fg0_hi, float %v188, i32 0
  %v190 = extractelement <8 x i32> %ig0_hi_n, i32 1
  %v191 = sitofp i32 %v190 to float
  %v192 = fmul float %v171, %gd_hi
  %v193 = extractelement <8 x float> %v189, i32 1
  %v194 = call float @llvm.fma.f32(float %v192, float %v191, float %v193)
  %v195 = insertelement <8 x float> %v189, float %v194, i32 1
  %v196 = extractelement <8 x i32> %ig0_hi_n, i32 2
  %v197 = sitofp i32 %v196 to float
  %v198 = fmul float %v173, %gd_hi
  %v199 = extractelement <8 x float> %v195, i32 2
  %v200 = call float @llvm.fma.f32(float %v198, float %v197, float %v199)
  %v201 = insertelement <8 x float> %v195, float %v200, i32 2
  %v202 = extractelement <8 x i32> %ig0_hi_n, i32 3
  %v203 = sitofp i32 %v202 to float
  %v204 = fmul float %v175, %gd_hi
  %v205 = extractelement <8 x float> %v201, i32 3
  %v206 = call float @llvm.fma.f32(float %v204, float %v203, float %v205)
  %v207 = insertelement <8 x float> %v201, float %v206, i32 3
  %v208 = extractelement <8 x i32> %ig0_hi_n, i32 4
  %v209 = sitofp i32 %v208 to float
  %v210 = fmul float %v177, %gd_hi
  %v211 = extractelement <8 x float> %v207, i32 4
  %v212 = call float @llvm.fma.f32(float %v210, float %v209, float %v211)
  %v213 = insertelement <8 x float> %v207, float %v212, i32 4
  %v214 = extractelement <8 x i32> %ig0_hi_n, i32 5
  %v215 = sitofp i32 %v214 to float
  %v216 = fmul float %v179, %gd_hi
  %v217 = extractelement <8 x float> %v213, i32 5
  %v218 = call float @llvm.fma.f32(float %v216, float %v215, float %v217)
  %v219 = insertelement <8 x float> %v213, float %v218, i32 5
  %v220 = extractelement <8 x i32> %ig0_hi_n, i32 6
  %v221 = sitofp i32 %v220 to float
  %v222 = fmul float %v181, %gd_hi
  %v223 = extractelement <8 x float> %v219, i32 6
  %v224 = call float @llvm.fma.f32(float %v222, float %v221, float %v223)
  %v225 = insertelement <8 x float> %v219, float %v224, i32 6
  %v226 = extractelement <8 x i32> %ig0_hi_n, i32 7
  %v227 = sitofp i32 %v226 to float
  %v228 = fmul float %v183, %gd_hi
  %v229 = extractelement <8 x float> %v225, i32 7
  %v230 = call float @llvm.fma.f32(float %v228, float %v227, float %v229)
  %v231 = insertelement <8 x float> %v225, float %v230, i32 7
  %fg0_hi_n = bitcast <8 x float> %v231 to <8 x float>
  %v232 = extractelement <8 x i32> %iu0_hi_n, i32 0
  %v233 = sitofp i32 %v232 to float
  %v234 = fmul float %v169, %ud_hi
  %v235 = extractelement <8 x float> %fu0_hi, i32 0
  %v236 = call float @llvm.fma.f32(float %v234, float %v233, float %v235)
  %v237 = insertelement <8 x float> %fu0_hi, float %v236, i32 0
  %v238 = extractelement <8 x i32> %iu0_hi_n, i32 1
  %v239 = sitofp i32 %v238 to float
  %v240 = fmul float %v171, %ud_hi
  %v241 = extractelement <8 x float> %v237, i32 1
  %v242 = call float @llvm.fma.f32(float %v240, float %v239, float %v241)
  %v243 = insertelement <8 x float> %v237, float %v242, i32 1
  %v244 = extractelement <8 x i32> %iu0_hi_n, i32 2
  %v245 = sitofp i32 %v244 to float
  %v246 = fmul float %v173, %ud_hi
  %v247 = extractelement <8 x float> %v243, i32 2
  %v248 = call float @llvm.fma.f32(float %v246, float %v245, float %v247)
  %v249 = insertelement <8 x float> %v243, float %v248, i32 2
  %v250 = extractelement <8 x i32> %iu0_hi_n, i32 3
  %v251 = sitofp i32 %v250 to float
  %v252 = fmul float %v175, %ud_hi
  %v253 = extractelement <8 x float> %v249, i32 3
  %v254 = call float @llvm.fma.f32(float %v252, float %v251, float %v253)
  %v255 = insertelement <8 x float> %v249, float %v254, i32 3
  %v256 = extractelement <8 x i32> %iu0_hi_n, i32 4
  %v257 = sitofp i32 %v256 to float
  %v258 = fmul float %v177, %ud_hi
  %v259 = extractelement <8 x float> %v255, i32 4
  %v260 = call float @llvm.fma.f32(float %v258, float %v257, float %v259)
  %v261 = insertelement <8 x float> %v255, float %v260, i32 4
  %v262 = extractelement <8 x i32> %iu0_hi_n, i32 5
  %v263 = sitofp i32 %v262 to float
  %v264 = fmul float %v179, %ud_hi
  %v265 = extractelement <8 x float> %v261, i32 5
  %v266 = call float @llvm.fma.f32(float %v264, float %v263, float %v265)
  %v267 = insertelement <8 x float> %v261, float %v266, i32 5
  %v268 = extractelement <8 x i32> %iu0_hi_n, i32 6
  %v269 = sitofp i32 %v268 to float
  %v270 = fmul float %v181, %ud_hi
  %v271 = extractelement <8 x float> %v267, i32 6
  %v272 = call float @llvm.fma.f32(float %v270, float %v269, float %v271)
  %v273 = insertelement <8 x float> %v267, float %v272, i32 6
  %v274 = extractelement <8 x i32> %iu0_hi_n, i32 7
  %v275 = sitofp i32 %v274 to float
  %v276 = fmul float %v183, %ud_hi
  %v277 = extractelement <8 x float> %v273, i32 7
  %v278 = call float @llvm.fma.f32(float %v276, float %v275, float %v277)
  %v279 = insertelement <8 x float> %v273, float %v278, i32 7
  %fu0_hi_n = bitcast <8 x float> %v279 to <8 x float>
  %v280 = add i64 %bi_r_hi, %t1_64
  %v281 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v280
  %v282 = load float, ptr addrspace(1) %v281, align 4
  %v283 = bitcast float %v282 to i32
  %v284 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v283)
  %v285 = bitcast i32 %v284 to float
  %v286 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v283)
  %v287 = bitcast i32 %v286 to float
  %v288 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v283)
  %v289 = bitcast i32 %v288 to float
  %v290 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v283)
  %v291 = bitcast i32 %v290 to float
  %v292 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v283)
  %v293 = bitcast i32 %v292 to float
  %v294 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v283)
  %v295 = bitcast i32 %v294 to float
  %v296 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v283)
  %v297 = bitcast i32 %v296 to float
  %v298 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v283)
  %v299 = bitcast i32 %v298 to float
  %v300 = extractelement <8 x i32> %ig1_hi_n, i32 0
  %v301 = sitofp i32 %v300 to float
  %v302 = fmul float %v285, %gd_hi
  %v303 = extractelement <8 x float> %fg1_hi, i32 0
  %v304 = call float @llvm.fma.f32(float %v302, float %v301, float %v303)
  %v305 = insertelement <8 x float> %fg1_hi, float %v304, i32 0
  %v306 = extractelement <8 x i32> %ig1_hi_n, i32 1
  %v307 = sitofp i32 %v306 to float
  %v308 = fmul float %v287, %gd_hi
  %v309 = extractelement <8 x float> %v305, i32 1
  %v310 = call float @llvm.fma.f32(float %v308, float %v307, float %v309)
  %v311 = insertelement <8 x float> %v305, float %v310, i32 1
  %v312 = extractelement <8 x i32> %ig1_hi_n, i32 2
  %v313 = sitofp i32 %v312 to float
  %v314 = fmul float %v289, %gd_hi
  %v315 = extractelement <8 x float> %v311, i32 2
  %v316 = call float @llvm.fma.f32(float %v314, float %v313, float %v315)
  %v317 = insertelement <8 x float> %v311, float %v316, i32 2
  %v318 = extractelement <8 x i32> %ig1_hi_n, i32 3
  %v319 = sitofp i32 %v318 to float
  %v320 = fmul float %v291, %gd_hi
  %v321 = extractelement <8 x float> %v317, i32 3
  %v322 = call float @llvm.fma.f32(float %v320, float %v319, float %v321)
  %v323 = insertelement <8 x float> %v317, float %v322, i32 3
  %v324 = extractelement <8 x i32> %ig1_hi_n, i32 4
  %v325 = sitofp i32 %v324 to float
  %v326 = fmul float %v293, %gd_hi
  %v327 = extractelement <8 x float> %v323, i32 4
  %v328 = call float @llvm.fma.f32(float %v326, float %v325, float %v327)
  %v329 = insertelement <8 x float> %v323, float %v328, i32 4
  %v330 = extractelement <8 x i32> %ig1_hi_n, i32 5
  %v331 = sitofp i32 %v330 to float
  %v332 = fmul float %v295, %gd_hi
  %v333 = extractelement <8 x float> %v329, i32 5
  %v334 = call float @llvm.fma.f32(float %v332, float %v331, float %v333)
  %v335 = insertelement <8 x float> %v329, float %v334, i32 5
  %v336 = extractelement <8 x i32> %ig1_hi_n, i32 6
  %v337 = sitofp i32 %v336 to float
  %v338 = fmul float %v297, %gd_hi
  %v339 = extractelement <8 x float> %v335, i32 6
  %v340 = call float @llvm.fma.f32(float %v338, float %v337, float %v339)
  %v341 = insertelement <8 x float> %v335, float %v340, i32 6
  %v342 = extractelement <8 x i32> %ig1_hi_n, i32 7
  %v343 = sitofp i32 %v342 to float
  %v344 = fmul float %v299, %gd_hi
  %v345 = extractelement <8 x float> %v341, i32 7
  %v346 = call float @llvm.fma.f32(float %v344, float %v343, float %v345)
  %v347 = insertelement <8 x float> %v341, float %v346, i32 7
  %fg1_hi_n = bitcast <8 x float> %v347 to <8 x float>
  %v348 = extractelement <8 x i32> %iu1_hi_n, i32 0
  %v349 = sitofp i32 %v348 to float
  %v350 = fmul float %v285, %ud_hi
  %v351 = extractelement <8 x float> %fu1_hi, i32 0
  %v352 = call float @llvm.fma.f32(float %v350, float %v349, float %v351)
  %v353 = insertelement <8 x float> %fu1_hi, float %v352, i32 0
  %v354 = extractelement <8 x i32> %iu1_hi_n, i32 1
  %v355 = sitofp i32 %v354 to float
  %v356 = fmul float %v287, %ud_hi
  %v357 = extractelement <8 x float> %v353, i32 1
  %v358 = call float @llvm.fma.f32(float %v356, float %v355, float %v357)
  %v359 = insertelement <8 x float> %v353, float %v358, i32 1
  %v360 = extractelement <8 x i32> %iu1_hi_n, i32 2
  %v361 = sitofp i32 %v360 to float
  %v362 = fmul float %v289, %ud_hi
  %v363 = extractelement <8 x float> %v359, i32 2
  %v364 = call float @llvm.fma.f32(float %v362, float %v361, float %v363)
  %v365 = insertelement <8 x float> %v359, float %v364, i32 2
  %v366 = extractelement <8 x i32> %iu1_hi_n, i32 3
  %v367 = sitofp i32 %v366 to float
  %v368 = fmul float %v291, %ud_hi
  %v369 = extractelement <8 x float> %v365, i32 3
  %v370 = call float @llvm.fma.f32(float %v368, float %v367, float %v369)
  %v371 = insertelement <8 x float> %v365, float %v370, i32 3
  %v372 = extractelement <8 x i32> %iu1_hi_n, i32 4
  %v373 = sitofp i32 %v372 to float
  %v374 = fmul float %v293, %ud_hi
  %v375 = extractelement <8 x float> %v371, i32 4
  %v376 = call float @llvm.fma.f32(float %v374, float %v373, float %v375)
  %v377 = insertelement <8 x float> %v371, float %v376, i32 4
  %v378 = extractelement <8 x i32> %iu1_hi_n, i32 5
  %v379 = sitofp i32 %v378 to float
  %v380 = fmul float %v295, %ud_hi
  %v381 = extractelement <8 x float> %v377, i32 5
  %v382 = call float @llvm.fma.f32(float %v380, float %v379, float %v381)
  %v383 = insertelement <8 x float> %v377, float %v382, i32 5
  %v384 = extractelement <8 x i32> %iu1_hi_n, i32 6
  %v385 = sitofp i32 %v384 to float
  %v386 = fmul float %v297, %ud_hi
  %v387 = extractelement <8 x float> %v383, i32 6
  %v388 = call float @llvm.fma.f32(float %v386, float %v385, float %v387)
  %v389 = insertelement <8 x float> %v383, float %v388, i32 6
  %v390 = extractelement <8 x i32> %iu1_hi_n, i32 7
  %v391 = sitofp i32 %v390 to float
  %v392 = fmul float %v299, %ud_hi
  %v393 = extractelement <8 x float> %v389, i32 7
  %v394 = call float @llvm.fma.f32(float %v392, float %v391, float %v393)
  %v395 = insertelement <8 x float> %v389, float %v394, i32 7
  %fu1_hi_n = bitcast <8 x float> %v395 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  br label %bloop_hi

store_hi:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()
  %v396 = extractelement <8 x float> %fg0_hi, i32 0
  %v397 = extractelement <8 x float> %fu0_hi, i32 0
  %v398 = call float @w12_swiglu_clamp_f32(float %v396, float %v397, float %clamp_lim)
  %v399 = call float @llvm.fabs.f32(float %v398)
  %v400 = bitcast float %v399 to i32
  %v401 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v400)
  %v402 = bitcast i32 %v401 to float
  %v403 = call float @llvm.maxnum.f32(float %v399, float %v402)
  %v404 = bitcast float %v403 to i32
  %v405 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v404)
  %v406 = bitcast i32 %v405 to float
  %v407 = call float @llvm.maxnum.f32(float %v403, float %v406)
  %v408 = bitcast float %v407 to i32
  %v409 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v408)
  %v410 = bitcast i32 %v409 to float
  %v411 = call float @llvm.maxnum.f32(float %v407, float %v410)
  %v412 = bitcast float %v411 to i32
  %v413 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v412)
  %v414 = bitcast i32 %v413 to float
  %v415 = call float @llvm.maxnum.f32(float %v411, float %v414)
  %v416 = add i32 %half, 0
  br i1 %is_c0, label %wmx_0_0_hi, label %wmx_n_0_0_hi
wmx_0_0_hi:
  %v417 = add i32 %w32, %v416
  %v418 = zext i32 %v417 to i64
  %v419 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v418
  store float %v415, ptr addrspace(3) %v419, align 4
  br label %wmx_n_0_0_hi
wmx_n_0_0_hi:
  %v420 = extractelement <8 x float> %fg0_hi, i32 1
  %v421 = extractelement <8 x float> %fu0_hi, i32 1
  %v422 = call float @w12_swiglu_clamp_f32(float %v420, float %v421, float %clamp_lim)
  %v423 = call float @llvm.fabs.f32(float %v422)
  %v424 = bitcast float %v423 to i32
  %v425 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v424)
  %v426 = bitcast i32 %v425 to float
  %v427 = call float @llvm.maxnum.f32(float %v423, float %v426)
  %v428 = bitcast float %v427 to i32
  %v429 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v428)
  %v430 = bitcast i32 %v429 to float
  %v431 = call float @llvm.maxnum.f32(float %v427, float %v430)
  %v432 = bitcast float %v431 to i32
  %v433 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v432)
  %v434 = bitcast i32 %v433 to float
  %v435 = call float @llvm.maxnum.f32(float %v431, float %v434)
  %v436 = bitcast float %v435 to i32
  %v437 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v436)
  %v438 = bitcast i32 %v437 to float
  %v439 = call float @llvm.maxnum.f32(float %v435, float %v438)
  %v440 = add i32 %half, 2
  br i1 %is_c0, label %wmx_0_1_hi, label %wmx_n_0_1_hi
wmx_0_1_hi:
  %v441 = add i32 %w32, %v440
  %v442 = zext i32 %v441 to i64
  %v443 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v442
  store float %v439, ptr addrspace(3) %v443, align 4
  br label %wmx_n_0_1_hi
wmx_n_0_1_hi:
  %v444 = extractelement <8 x float> %fg0_hi, i32 2
  %v445 = extractelement <8 x float> %fu0_hi, i32 2
  %v446 = call float @w12_swiglu_clamp_f32(float %v444, float %v445, float %clamp_lim)
  %v447 = call float @llvm.fabs.f32(float %v446)
  %v448 = bitcast float %v447 to i32
  %v449 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v448)
  %v450 = bitcast i32 %v449 to float
  %v451 = call float @llvm.maxnum.f32(float %v447, float %v450)
  %v452 = bitcast float %v451 to i32
  %v453 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v452)
  %v454 = bitcast i32 %v453 to float
  %v455 = call float @llvm.maxnum.f32(float %v451, float %v454)
  %v456 = bitcast float %v455 to i32
  %v457 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v456)
  %v458 = bitcast i32 %v457 to float
  %v459 = call float @llvm.maxnum.f32(float %v455, float %v458)
  %v460 = bitcast float %v459 to i32
  %v461 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v460)
  %v462 = bitcast i32 %v461 to float
  %v463 = call float @llvm.maxnum.f32(float %v459, float %v462)
  %v464 = add i32 %half, 4
  br i1 %is_c0, label %wmx_0_2_hi, label %wmx_n_0_2_hi
wmx_0_2_hi:
  %v465 = add i32 %w32, %v464
  %v466 = zext i32 %v465 to i64
  %v467 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v466
  store float %v463, ptr addrspace(3) %v467, align 4
  br label %wmx_n_0_2_hi
wmx_n_0_2_hi:
  %v468 = extractelement <8 x float> %fg0_hi, i32 3
  %v469 = extractelement <8 x float> %fu0_hi, i32 3
  %v470 = call float @w12_swiglu_clamp_f32(float %v468, float %v469, float %clamp_lim)
  %v471 = call float @llvm.fabs.f32(float %v470)
  %v472 = bitcast float %v471 to i32
  %v473 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v472)
  %v474 = bitcast i32 %v473 to float
  %v475 = call float @llvm.maxnum.f32(float %v471, float %v474)
  %v476 = bitcast float %v475 to i32
  %v477 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v476)
  %v478 = bitcast i32 %v477 to float
  %v479 = call float @llvm.maxnum.f32(float %v475, float %v478)
  %v480 = bitcast float %v479 to i32
  %v481 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v480)
  %v482 = bitcast i32 %v481 to float
  %v483 = call float @llvm.maxnum.f32(float %v479, float %v482)
  %v484 = bitcast float %v483 to i32
  %v485 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v484)
  %v486 = bitcast i32 %v485 to float
  %v487 = call float @llvm.maxnum.f32(float %v483, float %v486)
  %v488 = add i32 %half, 6
  br i1 %is_c0, label %wmx_0_3_hi, label %wmx_n_0_3_hi
wmx_0_3_hi:
  %v489 = add i32 %w32, %v488
  %v490 = zext i32 %v489 to i64
  %v491 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v490
  store float %v487, ptr addrspace(3) %v491, align 4
  br label %wmx_n_0_3_hi
wmx_n_0_3_hi:
  %v492 = extractelement <8 x float> %fg0_hi, i32 4
  %v493 = extractelement <8 x float> %fu0_hi, i32 4
  %v494 = call float @w12_swiglu_clamp_f32(float %v492, float %v493, float %clamp_lim)
  %v495 = call float @llvm.fabs.f32(float %v494)
  %v496 = bitcast float %v495 to i32
  %v497 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v496)
  %v498 = bitcast i32 %v497 to float
  %v499 = call float @llvm.maxnum.f32(float %v495, float %v498)
  %v500 = bitcast float %v499 to i32
  %v501 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v500)
  %v502 = bitcast i32 %v501 to float
  %v503 = call float @llvm.maxnum.f32(float %v499, float %v502)
  %v504 = bitcast float %v503 to i32
  %v505 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v504)
  %v506 = bitcast i32 %v505 to float
  %v507 = call float @llvm.maxnum.f32(float %v503, float %v506)
  %v508 = bitcast float %v507 to i32
  %v509 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v508)
  %v510 = bitcast i32 %v509 to float
  %v511 = call float @llvm.maxnum.f32(float %v507, float %v510)
  %v512 = add i32 %half, 8
  br i1 %is_c0, label %wmx_0_4_hi, label %wmx_n_0_4_hi
wmx_0_4_hi:
  %v513 = add i32 %w32, %v512
  %v514 = zext i32 %v513 to i64
  %v515 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v514
  store float %v511, ptr addrspace(3) %v515, align 4
  br label %wmx_n_0_4_hi
wmx_n_0_4_hi:
  %v516 = extractelement <8 x float> %fg0_hi, i32 5
  %v517 = extractelement <8 x float> %fu0_hi, i32 5
  %v518 = call float @w12_swiglu_clamp_f32(float %v516, float %v517, float %clamp_lim)
  %v519 = call float @llvm.fabs.f32(float %v518)
  %v520 = bitcast float %v519 to i32
  %v521 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v520)
  %v522 = bitcast i32 %v521 to float
  %v523 = call float @llvm.maxnum.f32(float %v519, float %v522)
  %v524 = bitcast float %v523 to i32
  %v525 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v524)
  %v526 = bitcast i32 %v525 to float
  %v527 = call float @llvm.maxnum.f32(float %v523, float %v526)
  %v528 = bitcast float %v527 to i32
  %v529 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v528)
  %v530 = bitcast i32 %v529 to float
  %v531 = call float @llvm.maxnum.f32(float %v527, float %v530)
  %v532 = bitcast float %v531 to i32
  %v533 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v532)
  %v534 = bitcast i32 %v533 to float
  %v535 = call float @llvm.maxnum.f32(float %v531, float %v534)
  %v536 = add i32 %half, 10
  br i1 %is_c0, label %wmx_0_5_hi, label %wmx_n_0_5_hi
wmx_0_5_hi:
  %v537 = add i32 %w32, %v536
  %v538 = zext i32 %v537 to i64
  %v539 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v538
  store float %v535, ptr addrspace(3) %v539, align 4
  br label %wmx_n_0_5_hi
wmx_n_0_5_hi:
  %v540 = extractelement <8 x float> %fg0_hi, i32 6
  %v541 = extractelement <8 x float> %fu0_hi, i32 6
  %v542 = call float @w12_swiglu_clamp_f32(float %v540, float %v541, float %clamp_lim)
  %v543 = call float @llvm.fabs.f32(float %v542)
  %v544 = bitcast float %v543 to i32
  %v545 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v544)
  %v546 = bitcast i32 %v545 to float
  %v547 = call float @llvm.maxnum.f32(float %v543, float %v546)
  %v548 = bitcast float %v547 to i32
  %v549 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v548)
  %v550 = bitcast i32 %v549 to float
  %v551 = call float @llvm.maxnum.f32(float %v547, float %v550)
  %v552 = bitcast float %v551 to i32
  %v553 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v552)
  %v554 = bitcast i32 %v553 to float
  %v555 = call float @llvm.maxnum.f32(float %v551, float %v554)
  %v556 = bitcast float %v555 to i32
  %v557 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v556)
  %v558 = bitcast i32 %v557 to float
  %v559 = call float @llvm.maxnum.f32(float %v555, float %v558)
  %v560 = add i32 %half, 12
  br i1 %is_c0, label %wmx_0_6_hi, label %wmx_n_0_6_hi
wmx_0_6_hi:
  %v561 = add i32 %w32, %v560
  %v562 = zext i32 %v561 to i64
  %v563 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v562
  store float %v559, ptr addrspace(3) %v563, align 4
  br label %wmx_n_0_6_hi
wmx_n_0_6_hi:
  %v564 = extractelement <8 x float> %fg0_hi, i32 7
  %v565 = extractelement <8 x float> %fu0_hi, i32 7
  %v566 = call float @w12_swiglu_clamp_f32(float %v564, float %v565, float %clamp_lim)
  %v567 = call float @llvm.fabs.f32(float %v566)
  %v568 = bitcast float %v567 to i32
  %v569 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v568)
  %v570 = bitcast i32 %v569 to float
  %v571 = call float @llvm.maxnum.f32(float %v567, float %v570)
  %v572 = bitcast float %v571 to i32
  %v573 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v572)
  %v574 = bitcast i32 %v573 to float
  %v575 = call float @llvm.maxnum.f32(float %v571, float %v574)
  %v576 = bitcast float %v575 to i32
  %v577 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v576)
  %v578 = bitcast i32 %v577 to float
  %v579 = call float @llvm.maxnum.f32(float %v575, float %v578)
  %v580 = bitcast float %v579 to i32
  %v581 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v580)
  %v582 = bitcast i32 %v581 to float
  %v583 = call float @llvm.maxnum.f32(float %v579, float %v582)
  %v584 = add i32 %half, 14
  br i1 %is_c0, label %wmx_0_7_hi, label %wmx_n_0_7_hi
wmx_0_7_hi:
  %v585 = add i32 %w32, %v584
  %v586 = zext i32 %v585 to i64
  %v587 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v586
  store float %v583, ptr addrspace(3) %v587, align 4
  br label %wmx_n_0_7_hi
wmx_n_0_7_hi:
  %v588 = extractelement <8 x float> %fg1_hi, i32 0
  %v589 = extractelement <8 x float> %fu1_hi, i32 0
  %v590 = call float @w12_swiglu_clamp_f32(float %v588, float %v589, float %clamp_lim)
  %v591 = call float @llvm.fabs.f32(float %v590)
  %v592 = bitcast float %v591 to i32
  %v593 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v592)
  %v594 = bitcast i32 %v593 to float
  %v595 = call float @llvm.maxnum.f32(float %v591, float %v594)
  %v596 = bitcast float %v595 to i32
  %v597 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v596)
  %v598 = bitcast i32 %v597 to float
  %v599 = call float @llvm.maxnum.f32(float %v595, float %v598)
  %v600 = bitcast float %v599 to i32
  %v601 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v600)
  %v602 = bitcast i32 %v601 to float
  %v603 = call float @llvm.maxnum.f32(float %v599, float %v602)
  %v604 = bitcast float %v603 to i32
  %v605 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v604)
  %v606 = bitcast i32 %v605 to float
  %v607 = call float @llvm.maxnum.f32(float %v603, float %v606)
  %v608 = add i32 %half, 16
  br i1 %is_c0, label %wmx_1_0_hi, label %wmx_n_1_0_hi
wmx_1_0_hi:
  %v609 = add i32 %w32, %v608
  %v610 = zext i32 %v609 to i64
  %v611 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v610
  store float %v607, ptr addrspace(3) %v611, align 4
  br label %wmx_n_1_0_hi
wmx_n_1_0_hi:
  %v612 = extractelement <8 x float> %fg1_hi, i32 1
  %v613 = extractelement <8 x float> %fu1_hi, i32 1
  %v614 = call float @w12_swiglu_clamp_f32(float %v612, float %v613, float %clamp_lim)
  %v615 = call float @llvm.fabs.f32(float %v614)
  %v616 = bitcast float %v615 to i32
  %v617 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v616)
  %v618 = bitcast i32 %v617 to float
  %v619 = call float @llvm.maxnum.f32(float %v615, float %v618)
  %v620 = bitcast float %v619 to i32
  %v621 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v620)
  %v622 = bitcast i32 %v621 to float
  %v623 = call float @llvm.maxnum.f32(float %v619, float %v622)
  %v624 = bitcast float %v623 to i32
  %v625 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v624)
  %v626 = bitcast i32 %v625 to float
  %v627 = call float @llvm.maxnum.f32(float %v623, float %v626)
  %v628 = bitcast float %v627 to i32
  %v629 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v628)
  %v630 = bitcast i32 %v629 to float
  %v631 = call float @llvm.maxnum.f32(float %v627, float %v630)
  %v632 = add i32 %half, 18
  br i1 %is_c0, label %wmx_1_1_hi, label %wmx_n_1_1_hi
wmx_1_1_hi:
  %v633 = add i32 %w32, %v632
  %v634 = zext i32 %v633 to i64
  %v635 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v634
  store float %v631, ptr addrspace(3) %v635, align 4
  br label %wmx_n_1_1_hi
wmx_n_1_1_hi:
  %v636 = extractelement <8 x float> %fg1_hi, i32 2
  %v637 = extractelement <8 x float> %fu1_hi, i32 2
  %v638 = call float @w12_swiglu_clamp_f32(float %v636, float %v637, float %clamp_lim)
  %v639 = call float @llvm.fabs.f32(float %v638)
  %v640 = bitcast float %v639 to i32
  %v641 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v640)
  %v642 = bitcast i32 %v641 to float
  %v643 = call float @llvm.maxnum.f32(float %v639, float %v642)
  %v644 = bitcast float %v643 to i32
  %v645 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v644)
  %v646 = bitcast i32 %v645 to float
  %v647 = call float @llvm.maxnum.f32(float %v643, float %v646)
  %v648 = bitcast float %v647 to i32
  %v649 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v648)
  %v650 = bitcast i32 %v649 to float
  %v651 = call float @llvm.maxnum.f32(float %v647, float %v650)
  %v652 = bitcast float %v651 to i32
  %v653 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v652)
  %v654 = bitcast i32 %v653 to float
  %v655 = call float @llvm.maxnum.f32(float %v651, float %v654)
  %v656 = add i32 %half, 20
  br i1 %is_c0, label %wmx_1_2_hi, label %wmx_n_1_2_hi
wmx_1_2_hi:
  %v657 = add i32 %w32, %v656
  %v658 = zext i32 %v657 to i64
  %v659 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v658
  store float %v655, ptr addrspace(3) %v659, align 4
  br label %wmx_n_1_2_hi
wmx_n_1_2_hi:
  %v660 = extractelement <8 x float> %fg1_hi, i32 3
  %v661 = extractelement <8 x float> %fu1_hi, i32 3
  %v662 = call float @w12_swiglu_clamp_f32(float %v660, float %v661, float %clamp_lim)
  %v663 = call float @llvm.fabs.f32(float %v662)
  %v664 = bitcast float %v663 to i32
  %v665 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v664)
  %v666 = bitcast i32 %v665 to float
  %v667 = call float @llvm.maxnum.f32(float %v663, float %v666)
  %v668 = bitcast float %v667 to i32
  %v669 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v668)
  %v670 = bitcast i32 %v669 to float
  %v671 = call float @llvm.maxnum.f32(float %v667, float %v670)
  %v672 = bitcast float %v671 to i32
  %v673 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v672)
  %v674 = bitcast i32 %v673 to float
  %v675 = call float @llvm.maxnum.f32(float %v671, float %v674)
  %v676 = bitcast float %v675 to i32
  %v677 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v676)
  %v678 = bitcast i32 %v677 to float
  %v679 = call float @llvm.maxnum.f32(float %v675, float %v678)
  %v680 = add i32 %half, 22
  br i1 %is_c0, label %wmx_1_3_hi, label %wmx_n_1_3_hi
wmx_1_3_hi:
  %v681 = add i32 %w32, %v680
  %v682 = zext i32 %v681 to i64
  %v683 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v682
  store float %v679, ptr addrspace(3) %v683, align 4
  br label %wmx_n_1_3_hi
wmx_n_1_3_hi:
  %v684 = extractelement <8 x float> %fg1_hi, i32 4
  %v685 = extractelement <8 x float> %fu1_hi, i32 4
  %v686 = call float @w12_swiglu_clamp_f32(float %v684, float %v685, float %clamp_lim)
  %v687 = call float @llvm.fabs.f32(float %v686)
  %v688 = bitcast float %v687 to i32
  %v689 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v688)
  %v690 = bitcast i32 %v689 to float
  %v691 = call float @llvm.maxnum.f32(float %v687, float %v690)
  %v692 = bitcast float %v691 to i32
  %v693 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v692)
  %v694 = bitcast i32 %v693 to float
  %v695 = call float @llvm.maxnum.f32(float %v691, float %v694)
  %v696 = bitcast float %v695 to i32
  %v697 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v696)
  %v698 = bitcast i32 %v697 to float
  %v699 = call float @llvm.maxnum.f32(float %v695, float %v698)
  %v700 = bitcast float %v699 to i32
  %v701 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v700)
  %v702 = bitcast i32 %v701 to float
  %v703 = call float @llvm.maxnum.f32(float %v699, float %v702)
  %v704 = add i32 %half, 24
  br i1 %is_c0, label %wmx_1_4_hi, label %wmx_n_1_4_hi
wmx_1_4_hi:
  %v705 = add i32 %w32, %v704
  %v706 = zext i32 %v705 to i64
  %v707 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v706
  store float %v703, ptr addrspace(3) %v707, align 4
  br label %wmx_n_1_4_hi
wmx_n_1_4_hi:
  %v708 = extractelement <8 x float> %fg1_hi, i32 5
  %v709 = extractelement <8 x float> %fu1_hi, i32 5
  %v710 = call float @w12_swiglu_clamp_f32(float %v708, float %v709, float %clamp_lim)
  %v711 = call float @llvm.fabs.f32(float %v710)
  %v712 = bitcast float %v711 to i32
  %v713 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v712)
  %v714 = bitcast i32 %v713 to float
  %v715 = call float @llvm.maxnum.f32(float %v711, float %v714)
  %v716 = bitcast float %v715 to i32
  %v717 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v716)
  %v718 = bitcast i32 %v717 to float
  %v719 = call float @llvm.maxnum.f32(float %v715, float %v718)
  %v720 = bitcast float %v719 to i32
  %v721 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v720)
  %v722 = bitcast i32 %v721 to float
  %v723 = call float @llvm.maxnum.f32(float %v719, float %v722)
  %v724 = bitcast float %v723 to i32
  %v725 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v724)
  %v726 = bitcast i32 %v725 to float
  %v727 = call float @llvm.maxnum.f32(float %v723, float %v726)
  %v728 = add i32 %half, 26
  br i1 %is_c0, label %wmx_1_5_hi, label %wmx_n_1_5_hi
wmx_1_5_hi:
  %v729 = add i32 %w32, %v728
  %v730 = zext i32 %v729 to i64
  %v731 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v730
  store float %v727, ptr addrspace(3) %v731, align 4
  br label %wmx_n_1_5_hi
wmx_n_1_5_hi:
  %v732 = extractelement <8 x float> %fg1_hi, i32 6
  %v733 = extractelement <8 x float> %fu1_hi, i32 6
  %v734 = call float @w12_swiglu_clamp_f32(float %v732, float %v733, float %clamp_lim)
  %v735 = call float @llvm.fabs.f32(float %v734)
  %v736 = bitcast float %v735 to i32
  %v737 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v736)
  %v738 = bitcast i32 %v737 to float
  %v739 = call float @llvm.maxnum.f32(float %v735, float %v738)
  %v740 = bitcast float %v739 to i32
  %v741 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v740)
  %v742 = bitcast i32 %v741 to float
  %v743 = call float @llvm.maxnum.f32(float %v739, float %v742)
  %v744 = bitcast float %v743 to i32
  %v745 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v744)
  %v746 = bitcast i32 %v745 to float
  %v747 = call float @llvm.maxnum.f32(float %v743, float %v746)
  %v748 = bitcast float %v747 to i32
  %v749 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v748)
  %v750 = bitcast i32 %v749 to float
  %v751 = call float @llvm.maxnum.f32(float %v747, float %v750)
  %v752 = add i32 %half, 28
  br i1 %is_c0, label %wmx_1_6_hi, label %wmx_n_1_6_hi
wmx_1_6_hi:
  %v753 = add i32 %w32, %v752
  %v754 = zext i32 %v753 to i64
  %v755 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v754
  store float %v751, ptr addrspace(3) %v755, align 4
  br label %wmx_n_1_6_hi
wmx_n_1_6_hi:
  %v756 = extractelement <8 x float> %fg1_hi, i32 7
  %v757 = extractelement <8 x float> %fu1_hi, i32 7
  %v758 = call float @w12_swiglu_clamp_f32(float %v756, float %v757, float %clamp_lim)
  %v759 = call float @llvm.fabs.f32(float %v758)
  %v760 = bitcast float %v759 to i32
  %v761 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v760)
  %v762 = bitcast i32 %v761 to float
  %v763 = call float @llvm.maxnum.f32(float %v759, float %v762)
  %v764 = bitcast float %v763 to i32
  %v765 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v764)
  %v766 = bitcast i32 %v765 to float
  %v767 = call float @llvm.maxnum.f32(float %v763, float %v766)
  %v768 = bitcast float %v767 to i32
  %v769 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v768)
  %v770 = bitcast i32 %v769 to float
  %v771 = call float @llvm.maxnum.f32(float %v767, float %v770)
  %v772 = bitcast float %v771 to i32
  %v773 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v772)
  %v774 = bitcast i32 %v773 to float
  %v775 = call float @llvm.maxnum.f32(float %v771, float %v774)
  %v776 = add i32 %half, 30
  br i1 %is_c0, label %wmx_1_7_hi, label %wmx_n_1_7_hi
wmx_1_7_hi:
  %v777 = add i32 %w32, %v776
  %v778 = zext i32 %v777 to i64
  %v779 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v778
  store float %v775, ptr addrspace(3) %v779, align 4
  br label %wmx_n_1_7_hi
wmx_n_1_7_hi:
  call void @llvm.amdgcn.s.barrier()
  %ok_0_0_hi = icmp ult i32 %v416, %B
  br i1 %ok_0_0_hi, label %st_0_0_hi, label %nx_0_0_hi
st_0_0_hi:
  %v780 = zext i32 %v416 to i64
  %v781 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v780
  %v782 = load float, ptr addrspace(3) %v781, align 4
  %v783 = add i64 %v780, 32
  %v784 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v783
  %v785 = load float, ptr addrspace(3) %v784, align 4
  %v786 = call float @llvm.maxnum.f32(float %v782, float %v785)
  %v787 = add i64 %v780, 64
  %v788 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v787
  %v789 = load float, ptr addrspace(3) %v788, align 4
  %v790 = call float @llvm.maxnum.f32(float %v786, float %v789)
  %v791 = add i64 %v780, 96
  %v792 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v791
  %v793 = load float, ptr addrspace(3) %v792, align 4
  %v794 = call float @llvm.maxnum.f32(float %v790, float %v793)
  %v795 = fdiv float %v794, 127.0
  %v796 = fcmp ogt float %v794, 0.0
  %v797 = fdiv float 127.0, %v794
  %v798 = select i1 %v796, float %v797, float 0.0
  %v799 = fmul float %v398, %v798
  %v800 = call float @llvm.rint.f32(float %v799)
  %v801 = call float @llvm.maxnum.f32(float %v800, float -127.0)
  %v802 = call float @llvm.minnum.f32(float %v801, float 127.0)
  %v803 = fptosi float %v802 to i8
  br i1 %row_ok, label %sq_0_0_hi, label %scchk_0_0_hi
sq_0_0_hi:
  %v804 = mul i64 %v780, %M64
  %v805 = add i64 %v804, %row64
  %v806 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v805
  store i8 %v803, ptr addrspace(1) %v806, align 1
  br label %scchk_0_0_hi
scchk_0_0_hi:
  br i1 %is_w0c0, label %sm_0_0_hi, label %nx_0_0_hi
sm_0_0_hi:
  %v807 = add i64 %m64_sc_off, %v780
  %v808 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v807
  store float %v795, ptr addrspace(1) %v808, align 4
  br label %nx_0_0_hi
nx_0_0_hi:
  %ok_0_1_hi = icmp ult i32 %v440, %B
  br i1 %ok_0_1_hi, label %st_0_1_hi, label %nx_0_1_hi
st_0_1_hi:
  %v809 = zext i32 %v440 to i64
  %v810 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v809
  %v811 = load float, ptr addrspace(3) %v810, align 4
  %v812 = add i64 %v809, 32
  %v813 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v812
  %v814 = load float, ptr addrspace(3) %v813, align 4
  %v815 = call float @llvm.maxnum.f32(float %v811, float %v814)
  %v816 = add i64 %v809, 64
  %v817 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v816
  %v818 = load float, ptr addrspace(3) %v817, align 4
  %v819 = call float @llvm.maxnum.f32(float %v815, float %v818)
  %v820 = add i64 %v809, 96
  %v821 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v820
  %v822 = load float, ptr addrspace(3) %v821, align 4
  %v823 = call float @llvm.maxnum.f32(float %v819, float %v822)
  %v824 = fdiv float %v823, 127.0
  %v825 = fcmp ogt float %v823, 0.0
  %v826 = fdiv float 127.0, %v823
  %v827 = select i1 %v825, float %v826, float 0.0
  %v828 = fmul float %v422, %v827
  %v829 = call float @llvm.rint.f32(float %v828)
  %v830 = call float @llvm.maxnum.f32(float %v829, float -127.0)
  %v831 = call float @llvm.minnum.f32(float %v830, float 127.0)
  %v832 = fptosi float %v831 to i8
  br i1 %row_ok, label %sq_0_1_hi, label %scchk_0_1_hi
sq_0_1_hi:
  %v833 = mul i64 %v809, %M64
  %v834 = add i64 %v833, %row64
  %v835 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v834
  store i8 %v832, ptr addrspace(1) %v835, align 1
  br label %scchk_0_1_hi
scchk_0_1_hi:
  br i1 %is_w0c0, label %sm_0_1_hi, label %nx_0_1_hi
sm_0_1_hi:
  %v836 = add i64 %m64_sc_off, %v809
  %v837 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v836
  store float %v824, ptr addrspace(1) %v837, align 4
  br label %nx_0_1_hi
nx_0_1_hi:
  %ok_0_2_hi = icmp ult i32 %v464, %B
  br i1 %ok_0_2_hi, label %st_0_2_hi, label %nx_0_2_hi
st_0_2_hi:
  %v838 = zext i32 %v464 to i64
  %v839 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v838
  %v840 = load float, ptr addrspace(3) %v839, align 4
  %v841 = add i64 %v838, 32
  %v842 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v841
  %v843 = load float, ptr addrspace(3) %v842, align 4
  %v844 = call float @llvm.maxnum.f32(float %v840, float %v843)
  %v845 = add i64 %v838, 64
  %v846 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v845
  %v847 = load float, ptr addrspace(3) %v846, align 4
  %v848 = call float @llvm.maxnum.f32(float %v844, float %v847)
  %v849 = add i64 %v838, 96
  %v850 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v849
  %v851 = load float, ptr addrspace(3) %v850, align 4
  %v852 = call float @llvm.maxnum.f32(float %v848, float %v851)
  %v853 = fdiv float %v852, 127.0
  %v854 = fcmp ogt float %v852, 0.0
  %v855 = fdiv float 127.0, %v852
  %v856 = select i1 %v854, float %v855, float 0.0
  %v857 = fmul float %v446, %v856
  %v858 = call float @llvm.rint.f32(float %v857)
  %v859 = call float @llvm.maxnum.f32(float %v858, float -127.0)
  %v860 = call float @llvm.minnum.f32(float %v859, float 127.0)
  %v861 = fptosi float %v860 to i8
  br i1 %row_ok, label %sq_0_2_hi, label %scchk_0_2_hi
sq_0_2_hi:
  %v862 = mul i64 %v838, %M64
  %v863 = add i64 %v862, %row64
  %v864 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v863
  store i8 %v861, ptr addrspace(1) %v864, align 1
  br label %scchk_0_2_hi
scchk_0_2_hi:
  br i1 %is_w0c0, label %sm_0_2_hi, label %nx_0_2_hi
sm_0_2_hi:
  %v865 = add i64 %m64_sc_off, %v838
  %v866 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v865
  store float %v853, ptr addrspace(1) %v866, align 4
  br label %nx_0_2_hi
nx_0_2_hi:
  %ok_0_3_hi = icmp ult i32 %v488, %B
  br i1 %ok_0_3_hi, label %st_0_3_hi, label %nx_0_3_hi
st_0_3_hi:
  %v867 = zext i32 %v488 to i64
  %v868 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v867
  %v869 = load float, ptr addrspace(3) %v868, align 4
  %v870 = add i64 %v867, 32
  %v871 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v870
  %v872 = load float, ptr addrspace(3) %v871, align 4
  %v873 = call float @llvm.maxnum.f32(float %v869, float %v872)
  %v874 = add i64 %v867, 64
  %v875 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v874
  %v876 = load float, ptr addrspace(3) %v875, align 4
  %v877 = call float @llvm.maxnum.f32(float %v873, float %v876)
  %v878 = add i64 %v867, 96
  %v879 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v878
  %v880 = load float, ptr addrspace(3) %v879, align 4
  %v881 = call float @llvm.maxnum.f32(float %v877, float %v880)
  %v882 = fdiv float %v881, 127.0
  %v883 = fcmp ogt float %v881, 0.0
  %v884 = fdiv float 127.0, %v881
  %v885 = select i1 %v883, float %v884, float 0.0
  %v886 = fmul float %v470, %v885
  %v887 = call float @llvm.rint.f32(float %v886)
  %v888 = call float @llvm.maxnum.f32(float %v887, float -127.0)
  %v889 = call float @llvm.minnum.f32(float %v888, float 127.0)
  %v890 = fptosi float %v889 to i8
  br i1 %row_ok, label %sq_0_3_hi, label %scchk_0_3_hi
sq_0_3_hi:
  %v891 = mul i64 %v867, %M64
  %v892 = add i64 %v891, %row64
  %v893 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v892
  store i8 %v890, ptr addrspace(1) %v893, align 1
  br label %scchk_0_3_hi
scchk_0_3_hi:
  br i1 %is_w0c0, label %sm_0_3_hi, label %nx_0_3_hi
sm_0_3_hi:
  %v894 = add i64 %m64_sc_off, %v867
  %v895 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v894
  store float %v882, ptr addrspace(1) %v895, align 4
  br label %nx_0_3_hi
nx_0_3_hi:
  %ok_0_4_hi = icmp ult i32 %v512, %B
  br i1 %ok_0_4_hi, label %st_0_4_hi, label %nx_0_4_hi
st_0_4_hi:
  %v896 = zext i32 %v512 to i64
  %v897 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v896
  %v898 = load float, ptr addrspace(3) %v897, align 4
  %v899 = add i64 %v896, 32
  %v900 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v899
  %v901 = load float, ptr addrspace(3) %v900, align 4
  %v902 = call float @llvm.maxnum.f32(float %v898, float %v901)
  %v903 = add i64 %v896, 64
  %v904 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v903
  %v905 = load float, ptr addrspace(3) %v904, align 4
  %v906 = call float @llvm.maxnum.f32(float %v902, float %v905)
  %v907 = add i64 %v896, 96
  %v908 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v907
  %v909 = load float, ptr addrspace(3) %v908, align 4
  %v910 = call float @llvm.maxnum.f32(float %v906, float %v909)
  %v911 = fdiv float %v910, 127.0
  %v912 = fcmp ogt float %v910, 0.0
  %v913 = fdiv float 127.0, %v910
  %v914 = select i1 %v912, float %v913, float 0.0
  %v915 = fmul float %v494, %v914
  %v916 = call float @llvm.rint.f32(float %v915)
  %v917 = call float @llvm.maxnum.f32(float %v916, float -127.0)
  %v918 = call float @llvm.minnum.f32(float %v917, float 127.0)
  %v919 = fptosi float %v918 to i8
  br i1 %row_ok, label %sq_0_4_hi, label %scchk_0_4_hi
sq_0_4_hi:
  %v920 = mul i64 %v896, %M64
  %v921 = add i64 %v920, %row64
  %v922 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v921
  store i8 %v919, ptr addrspace(1) %v922, align 1
  br label %scchk_0_4_hi
scchk_0_4_hi:
  br i1 %is_w0c0, label %sm_0_4_hi, label %nx_0_4_hi
sm_0_4_hi:
  %v923 = add i64 %m64_sc_off, %v896
  %v924 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v923
  store float %v911, ptr addrspace(1) %v924, align 4
  br label %nx_0_4_hi
nx_0_4_hi:
  %ok_0_5_hi = icmp ult i32 %v536, %B
  br i1 %ok_0_5_hi, label %st_0_5_hi, label %nx_0_5_hi
st_0_5_hi:
  %v925 = zext i32 %v536 to i64
  %v926 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v925
  %v927 = load float, ptr addrspace(3) %v926, align 4
  %v928 = add i64 %v925, 32
  %v929 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v928
  %v930 = load float, ptr addrspace(3) %v929, align 4
  %v931 = call float @llvm.maxnum.f32(float %v927, float %v930)
  %v932 = add i64 %v925, 64
  %v933 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v932
  %v934 = load float, ptr addrspace(3) %v933, align 4
  %v935 = call float @llvm.maxnum.f32(float %v931, float %v934)
  %v936 = add i64 %v925, 96
  %v937 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v936
  %v938 = load float, ptr addrspace(3) %v937, align 4
  %v939 = call float @llvm.maxnum.f32(float %v935, float %v938)
  %v940 = fdiv float %v939, 127.0
  %v941 = fcmp ogt float %v939, 0.0
  %v942 = fdiv float 127.0, %v939
  %v943 = select i1 %v941, float %v942, float 0.0
  %v944 = fmul float %v518, %v943
  %v945 = call float @llvm.rint.f32(float %v944)
  %v946 = call float @llvm.maxnum.f32(float %v945, float -127.0)
  %v947 = call float @llvm.minnum.f32(float %v946, float 127.0)
  %v948 = fptosi float %v947 to i8
  br i1 %row_ok, label %sq_0_5_hi, label %scchk_0_5_hi
sq_0_5_hi:
  %v949 = mul i64 %v925, %M64
  %v950 = add i64 %v949, %row64
  %v951 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v950
  store i8 %v948, ptr addrspace(1) %v951, align 1
  br label %scchk_0_5_hi
scchk_0_5_hi:
  br i1 %is_w0c0, label %sm_0_5_hi, label %nx_0_5_hi
sm_0_5_hi:
  %v952 = add i64 %m64_sc_off, %v925
  %v953 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v952
  store float %v940, ptr addrspace(1) %v953, align 4
  br label %nx_0_5_hi
nx_0_5_hi:
  %ok_0_6_hi = icmp ult i32 %v560, %B
  br i1 %ok_0_6_hi, label %st_0_6_hi, label %nx_0_6_hi
st_0_6_hi:
  %v954 = zext i32 %v560 to i64
  %v955 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v954
  %v956 = load float, ptr addrspace(3) %v955, align 4
  %v957 = add i64 %v954, 32
  %v958 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v957
  %v959 = load float, ptr addrspace(3) %v958, align 4
  %v960 = call float @llvm.maxnum.f32(float %v956, float %v959)
  %v961 = add i64 %v954, 64
  %v962 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v961
  %v963 = load float, ptr addrspace(3) %v962, align 4
  %v964 = call float @llvm.maxnum.f32(float %v960, float %v963)
  %v965 = add i64 %v954, 96
  %v966 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v965
  %v967 = load float, ptr addrspace(3) %v966, align 4
  %v968 = call float @llvm.maxnum.f32(float %v964, float %v967)
  %v969 = fdiv float %v968, 127.0
  %v970 = fcmp ogt float %v968, 0.0
  %v971 = fdiv float 127.0, %v968
  %v972 = select i1 %v970, float %v971, float 0.0
  %v973 = fmul float %v542, %v972
  %v974 = call float @llvm.rint.f32(float %v973)
  %v975 = call float @llvm.maxnum.f32(float %v974, float -127.0)
  %v976 = call float @llvm.minnum.f32(float %v975, float 127.0)
  %v977 = fptosi float %v976 to i8
  br i1 %row_ok, label %sq_0_6_hi, label %scchk_0_6_hi
sq_0_6_hi:
  %v978 = mul i64 %v954, %M64
  %v979 = add i64 %v978, %row64
  %v980 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v979
  store i8 %v977, ptr addrspace(1) %v980, align 1
  br label %scchk_0_6_hi
scchk_0_6_hi:
  br i1 %is_w0c0, label %sm_0_6_hi, label %nx_0_6_hi
sm_0_6_hi:
  %v981 = add i64 %m64_sc_off, %v954
  %v982 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v981
  store float %v969, ptr addrspace(1) %v982, align 4
  br label %nx_0_6_hi
nx_0_6_hi:
  %ok_0_7_hi = icmp ult i32 %v584, %B
  br i1 %ok_0_7_hi, label %st_0_7_hi, label %nx_0_7_hi
st_0_7_hi:
  %v983 = zext i32 %v584 to i64
  %v984 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v983
  %v985 = load float, ptr addrspace(3) %v984, align 4
  %v986 = add i64 %v983, 32
  %v987 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v986
  %v988 = load float, ptr addrspace(3) %v987, align 4
  %v989 = call float @llvm.maxnum.f32(float %v985, float %v988)
  %v990 = add i64 %v983, 64
  %v991 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v990
  %v992 = load float, ptr addrspace(3) %v991, align 4
  %v993 = call float @llvm.maxnum.f32(float %v989, float %v992)
  %v994 = add i64 %v983, 96
  %v995 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v994
  %v996 = load float, ptr addrspace(3) %v995, align 4
  %v997 = call float @llvm.maxnum.f32(float %v993, float %v996)
  %v998 = fdiv float %v997, 127.0
  %v999 = fcmp ogt float %v997, 0.0
  %v1000 = fdiv float 127.0, %v997
  %v1001 = select i1 %v999, float %v1000, float 0.0
  %v1002 = fmul float %v566, %v1001
  %v1003 = call float @llvm.rint.f32(float %v1002)
  %v1004 = call float @llvm.maxnum.f32(float %v1003, float -127.0)
  %v1005 = call float @llvm.minnum.f32(float %v1004, float 127.0)
  %v1006 = fptosi float %v1005 to i8
  br i1 %row_ok, label %sq_0_7_hi, label %scchk_0_7_hi
sq_0_7_hi:
  %v1007 = mul i64 %v983, %M64
  %v1008 = add i64 %v1007, %row64
  %v1009 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1008
  store i8 %v1006, ptr addrspace(1) %v1009, align 1
  br label %scchk_0_7_hi
scchk_0_7_hi:
  br i1 %is_w0c0, label %sm_0_7_hi, label %nx_0_7_hi
sm_0_7_hi:
  %v1010 = add i64 %m64_sc_off, %v983
  %v1011 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1010
  store float %v998, ptr addrspace(1) %v1011, align 4
  br label %nx_0_7_hi
nx_0_7_hi:
  %ok_1_0_hi = icmp ult i32 %v608, %B
  br i1 %ok_1_0_hi, label %st_1_0_hi, label %nx_1_0_hi
st_1_0_hi:
  %v1012 = zext i32 %v608 to i64
  %v1013 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1012
  %v1014 = load float, ptr addrspace(3) %v1013, align 4
  %v1015 = add i64 %v1012, 32
  %v1016 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1015
  %v1017 = load float, ptr addrspace(3) %v1016, align 4
  %v1018 = call float @llvm.maxnum.f32(float %v1014, float %v1017)
  %v1019 = add i64 %v1012, 64
  %v1020 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1019
  %v1021 = load float, ptr addrspace(3) %v1020, align 4
  %v1022 = call float @llvm.maxnum.f32(float %v1018, float %v1021)
  %v1023 = add i64 %v1012, 96
  %v1024 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1023
  %v1025 = load float, ptr addrspace(3) %v1024, align 4
  %v1026 = call float @llvm.maxnum.f32(float %v1022, float %v1025)
  %v1027 = fdiv float %v1026, 127.0
  %v1028 = fcmp ogt float %v1026, 0.0
  %v1029 = fdiv float 127.0, %v1026
  %v1030 = select i1 %v1028, float %v1029, float 0.0
  %v1031 = fmul float %v590, %v1030
  %v1032 = call float @llvm.rint.f32(float %v1031)
  %v1033 = call float @llvm.maxnum.f32(float %v1032, float -127.0)
  %v1034 = call float @llvm.minnum.f32(float %v1033, float 127.0)
  %v1035 = fptosi float %v1034 to i8
  br i1 %row_ok, label %sq_1_0_hi, label %scchk_1_0_hi
sq_1_0_hi:
  %v1036 = mul i64 %v1012, %M64
  %v1037 = add i64 %v1036, %row64
  %v1038 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1037
  store i8 %v1035, ptr addrspace(1) %v1038, align 1
  br label %scchk_1_0_hi
scchk_1_0_hi:
  br i1 %is_w0c0, label %sm_1_0_hi, label %nx_1_0_hi
sm_1_0_hi:
  %v1039 = add i64 %m64_sc_off, %v1012
  %v1040 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1039
  store float %v1027, ptr addrspace(1) %v1040, align 4
  br label %nx_1_0_hi
nx_1_0_hi:
  %ok_1_1_hi = icmp ult i32 %v632, %B
  br i1 %ok_1_1_hi, label %st_1_1_hi, label %nx_1_1_hi
st_1_1_hi:
  %v1041 = zext i32 %v632 to i64
  %v1042 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1041
  %v1043 = load float, ptr addrspace(3) %v1042, align 4
  %v1044 = add i64 %v1041, 32
  %v1045 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1044
  %v1046 = load float, ptr addrspace(3) %v1045, align 4
  %v1047 = call float @llvm.maxnum.f32(float %v1043, float %v1046)
  %v1048 = add i64 %v1041, 64
  %v1049 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1048
  %v1050 = load float, ptr addrspace(3) %v1049, align 4
  %v1051 = call float @llvm.maxnum.f32(float %v1047, float %v1050)
  %v1052 = add i64 %v1041, 96
  %v1053 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1052
  %v1054 = load float, ptr addrspace(3) %v1053, align 4
  %v1055 = call float @llvm.maxnum.f32(float %v1051, float %v1054)
  %v1056 = fdiv float %v1055, 127.0
  %v1057 = fcmp ogt float %v1055, 0.0
  %v1058 = fdiv float 127.0, %v1055
  %v1059 = select i1 %v1057, float %v1058, float 0.0
  %v1060 = fmul float %v614, %v1059
  %v1061 = call float @llvm.rint.f32(float %v1060)
  %v1062 = call float @llvm.maxnum.f32(float %v1061, float -127.0)
  %v1063 = call float @llvm.minnum.f32(float %v1062, float 127.0)
  %v1064 = fptosi float %v1063 to i8
  br i1 %row_ok, label %sq_1_1_hi, label %scchk_1_1_hi
sq_1_1_hi:
  %v1065 = mul i64 %v1041, %M64
  %v1066 = add i64 %v1065, %row64
  %v1067 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1066
  store i8 %v1064, ptr addrspace(1) %v1067, align 1
  br label %scchk_1_1_hi
scchk_1_1_hi:
  br i1 %is_w0c0, label %sm_1_1_hi, label %nx_1_1_hi
sm_1_1_hi:
  %v1068 = add i64 %m64_sc_off, %v1041
  %v1069 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1068
  store float %v1056, ptr addrspace(1) %v1069, align 4
  br label %nx_1_1_hi
nx_1_1_hi:
  %ok_1_2_hi = icmp ult i32 %v656, %B
  br i1 %ok_1_2_hi, label %st_1_2_hi, label %nx_1_2_hi
st_1_2_hi:
  %v1070 = zext i32 %v656 to i64
  %v1071 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1070
  %v1072 = load float, ptr addrspace(3) %v1071, align 4
  %v1073 = add i64 %v1070, 32
  %v1074 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1073
  %v1075 = load float, ptr addrspace(3) %v1074, align 4
  %v1076 = call float @llvm.maxnum.f32(float %v1072, float %v1075)
  %v1077 = add i64 %v1070, 64
  %v1078 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1077
  %v1079 = load float, ptr addrspace(3) %v1078, align 4
  %v1080 = call float @llvm.maxnum.f32(float %v1076, float %v1079)
  %v1081 = add i64 %v1070, 96
  %v1082 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1081
  %v1083 = load float, ptr addrspace(3) %v1082, align 4
  %v1084 = call float @llvm.maxnum.f32(float %v1080, float %v1083)
  %v1085 = fdiv float %v1084, 127.0
  %v1086 = fcmp ogt float %v1084, 0.0
  %v1087 = fdiv float 127.0, %v1084
  %v1088 = select i1 %v1086, float %v1087, float 0.0
  %v1089 = fmul float %v638, %v1088
  %v1090 = call float @llvm.rint.f32(float %v1089)
  %v1091 = call float @llvm.maxnum.f32(float %v1090, float -127.0)
  %v1092 = call float @llvm.minnum.f32(float %v1091, float 127.0)
  %v1093 = fptosi float %v1092 to i8
  br i1 %row_ok, label %sq_1_2_hi, label %scchk_1_2_hi
sq_1_2_hi:
  %v1094 = mul i64 %v1070, %M64
  %v1095 = add i64 %v1094, %row64
  %v1096 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1095
  store i8 %v1093, ptr addrspace(1) %v1096, align 1
  br label %scchk_1_2_hi
scchk_1_2_hi:
  br i1 %is_w0c0, label %sm_1_2_hi, label %nx_1_2_hi
sm_1_2_hi:
  %v1097 = add i64 %m64_sc_off, %v1070
  %v1098 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1097
  store float %v1085, ptr addrspace(1) %v1098, align 4
  br label %nx_1_2_hi
nx_1_2_hi:
  %ok_1_3_hi = icmp ult i32 %v680, %B
  br i1 %ok_1_3_hi, label %st_1_3_hi, label %nx_1_3_hi
st_1_3_hi:
  %v1099 = zext i32 %v680 to i64
  %v1100 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1099
  %v1101 = load float, ptr addrspace(3) %v1100, align 4
  %v1102 = add i64 %v1099, 32
  %v1103 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1102
  %v1104 = load float, ptr addrspace(3) %v1103, align 4
  %v1105 = call float @llvm.maxnum.f32(float %v1101, float %v1104)
  %v1106 = add i64 %v1099, 64
  %v1107 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1106
  %v1108 = load float, ptr addrspace(3) %v1107, align 4
  %v1109 = call float @llvm.maxnum.f32(float %v1105, float %v1108)
  %v1110 = add i64 %v1099, 96
  %v1111 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1110
  %v1112 = load float, ptr addrspace(3) %v1111, align 4
  %v1113 = call float @llvm.maxnum.f32(float %v1109, float %v1112)
  %v1114 = fdiv float %v1113, 127.0
  %v1115 = fcmp ogt float %v1113, 0.0
  %v1116 = fdiv float 127.0, %v1113
  %v1117 = select i1 %v1115, float %v1116, float 0.0
  %v1118 = fmul float %v662, %v1117
  %v1119 = call float @llvm.rint.f32(float %v1118)
  %v1120 = call float @llvm.maxnum.f32(float %v1119, float -127.0)
  %v1121 = call float @llvm.minnum.f32(float %v1120, float 127.0)
  %v1122 = fptosi float %v1121 to i8
  br i1 %row_ok, label %sq_1_3_hi, label %scchk_1_3_hi
sq_1_3_hi:
  %v1123 = mul i64 %v1099, %M64
  %v1124 = add i64 %v1123, %row64
  %v1125 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1124
  store i8 %v1122, ptr addrspace(1) %v1125, align 1
  br label %scchk_1_3_hi
scchk_1_3_hi:
  br i1 %is_w0c0, label %sm_1_3_hi, label %nx_1_3_hi
sm_1_3_hi:
  %v1126 = add i64 %m64_sc_off, %v1099
  %v1127 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1126
  store float %v1114, ptr addrspace(1) %v1127, align 4
  br label %nx_1_3_hi
nx_1_3_hi:
  %ok_1_4_hi = icmp ult i32 %v704, %B
  br i1 %ok_1_4_hi, label %st_1_4_hi, label %nx_1_4_hi
st_1_4_hi:
  %v1128 = zext i32 %v704 to i64
  %v1129 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1128
  %v1130 = load float, ptr addrspace(3) %v1129, align 4
  %v1131 = add i64 %v1128, 32
  %v1132 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1131
  %v1133 = load float, ptr addrspace(3) %v1132, align 4
  %v1134 = call float @llvm.maxnum.f32(float %v1130, float %v1133)
  %v1135 = add i64 %v1128, 64
  %v1136 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1135
  %v1137 = load float, ptr addrspace(3) %v1136, align 4
  %v1138 = call float @llvm.maxnum.f32(float %v1134, float %v1137)
  %v1139 = add i64 %v1128, 96
  %v1140 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1139
  %v1141 = load float, ptr addrspace(3) %v1140, align 4
  %v1142 = call float @llvm.maxnum.f32(float %v1138, float %v1141)
  %v1143 = fdiv float %v1142, 127.0
  %v1144 = fcmp ogt float %v1142, 0.0
  %v1145 = fdiv float 127.0, %v1142
  %v1146 = select i1 %v1144, float %v1145, float 0.0
  %v1147 = fmul float %v686, %v1146
  %v1148 = call float @llvm.rint.f32(float %v1147)
  %v1149 = call float @llvm.maxnum.f32(float %v1148, float -127.0)
  %v1150 = call float @llvm.minnum.f32(float %v1149, float 127.0)
  %v1151 = fptosi float %v1150 to i8
  br i1 %row_ok, label %sq_1_4_hi, label %scchk_1_4_hi
sq_1_4_hi:
  %v1152 = mul i64 %v1128, %M64
  %v1153 = add i64 %v1152, %row64
  %v1154 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1153
  store i8 %v1151, ptr addrspace(1) %v1154, align 1
  br label %scchk_1_4_hi
scchk_1_4_hi:
  br i1 %is_w0c0, label %sm_1_4_hi, label %nx_1_4_hi
sm_1_4_hi:
  %v1155 = add i64 %m64_sc_off, %v1128
  %v1156 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1155
  store float %v1143, ptr addrspace(1) %v1156, align 4
  br label %nx_1_4_hi
nx_1_4_hi:
  %ok_1_5_hi = icmp ult i32 %v728, %B
  br i1 %ok_1_5_hi, label %st_1_5_hi, label %nx_1_5_hi
st_1_5_hi:
  %v1157 = zext i32 %v728 to i64
  %v1158 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1157
  %v1159 = load float, ptr addrspace(3) %v1158, align 4
  %v1160 = add i64 %v1157, 32
  %v1161 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1160
  %v1162 = load float, ptr addrspace(3) %v1161, align 4
  %v1163 = call float @llvm.maxnum.f32(float %v1159, float %v1162)
  %v1164 = add i64 %v1157, 64
  %v1165 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1164
  %v1166 = load float, ptr addrspace(3) %v1165, align 4
  %v1167 = call float @llvm.maxnum.f32(float %v1163, float %v1166)
  %v1168 = add i64 %v1157, 96
  %v1169 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1168
  %v1170 = load float, ptr addrspace(3) %v1169, align 4
  %v1171 = call float @llvm.maxnum.f32(float %v1167, float %v1170)
  %v1172 = fdiv float %v1171, 127.0
  %v1173 = fcmp ogt float %v1171, 0.0
  %v1174 = fdiv float 127.0, %v1171
  %v1175 = select i1 %v1173, float %v1174, float 0.0
  %v1176 = fmul float %v710, %v1175
  %v1177 = call float @llvm.rint.f32(float %v1176)
  %v1178 = call float @llvm.maxnum.f32(float %v1177, float -127.0)
  %v1179 = call float @llvm.minnum.f32(float %v1178, float 127.0)
  %v1180 = fptosi float %v1179 to i8
  br i1 %row_ok, label %sq_1_5_hi, label %scchk_1_5_hi
sq_1_5_hi:
  %v1181 = mul i64 %v1157, %M64
  %v1182 = add i64 %v1181, %row64
  %v1183 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1182
  store i8 %v1180, ptr addrspace(1) %v1183, align 1
  br label %scchk_1_5_hi
scchk_1_5_hi:
  br i1 %is_w0c0, label %sm_1_5_hi, label %nx_1_5_hi
sm_1_5_hi:
  %v1184 = add i64 %m64_sc_off, %v1157
  %v1185 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1184
  store float %v1172, ptr addrspace(1) %v1185, align 4
  br label %nx_1_5_hi
nx_1_5_hi:
  %ok_1_6_hi = icmp ult i32 %v752, %B
  br i1 %ok_1_6_hi, label %st_1_6_hi, label %nx_1_6_hi
st_1_6_hi:
  %v1186 = zext i32 %v752 to i64
  %v1187 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1186
  %v1188 = load float, ptr addrspace(3) %v1187, align 4
  %v1189 = add i64 %v1186, 32
  %v1190 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1189
  %v1191 = load float, ptr addrspace(3) %v1190, align 4
  %v1192 = call float @llvm.maxnum.f32(float %v1188, float %v1191)
  %v1193 = add i64 %v1186, 64
  %v1194 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1193
  %v1195 = load float, ptr addrspace(3) %v1194, align 4
  %v1196 = call float @llvm.maxnum.f32(float %v1192, float %v1195)
  %v1197 = add i64 %v1186, 96
  %v1198 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1197
  %v1199 = load float, ptr addrspace(3) %v1198, align 4
  %v1200 = call float @llvm.maxnum.f32(float %v1196, float %v1199)
  %v1201 = fdiv float %v1200, 127.0
  %v1202 = fcmp ogt float %v1200, 0.0
  %v1203 = fdiv float 127.0, %v1200
  %v1204 = select i1 %v1202, float %v1203, float 0.0
  %v1205 = fmul float %v734, %v1204
  %v1206 = call float @llvm.rint.f32(float %v1205)
  %v1207 = call float @llvm.maxnum.f32(float %v1206, float -127.0)
  %v1208 = call float @llvm.minnum.f32(float %v1207, float 127.0)
  %v1209 = fptosi float %v1208 to i8
  br i1 %row_ok, label %sq_1_6_hi, label %scchk_1_6_hi
sq_1_6_hi:
  %v1210 = mul i64 %v1186, %M64
  %v1211 = add i64 %v1210, %row64
  %v1212 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1211
  store i8 %v1209, ptr addrspace(1) %v1212, align 1
  br label %scchk_1_6_hi
scchk_1_6_hi:
  br i1 %is_w0c0, label %sm_1_6_hi, label %nx_1_6_hi
sm_1_6_hi:
  %v1213 = add i64 %m64_sc_off, %v1186
  %v1214 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1213
  store float %v1201, ptr addrspace(1) %v1214, align 4
  br label %nx_1_6_hi
nx_1_6_hi:
  %ok_1_7_hi = icmp ult i32 %v776, %B
  br i1 %ok_1_7_hi, label %st_1_7_hi, label %nx_1_7_hi
st_1_7_hi:
  %v1215 = zext i32 %v776 to i64
  %v1216 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1215
  %v1217 = load float, ptr addrspace(3) %v1216, align 4
  %v1218 = add i64 %v1215, 32
  %v1219 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1218
  %v1220 = load float, ptr addrspace(3) %v1219, align 4
  %v1221 = call float @llvm.maxnum.f32(float %v1217, float %v1220)
  %v1222 = add i64 %v1215, 64
  %v1223 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1222
  %v1224 = load float, ptr addrspace(3) %v1223, align 4
  %v1225 = call float @llvm.maxnum.f32(float %v1221, float %v1224)
  %v1226 = add i64 %v1215, 96
  %v1227 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1226
  %v1228 = load float, ptr addrspace(3) %v1227, align 4
  %v1229 = call float @llvm.maxnum.f32(float %v1225, float %v1228)
  %v1230 = fdiv float %v1229, 127.0
  %v1231 = fcmp ogt float %v1229, 0.0
  %v1232 = fdiv float 127.0, %v1229
  %v1233 = select i1 %v1231, float %v1232, float 0.0
  %v1234 = fmul float %v758, %v1233
  %v1235 = call float @llvm.rint.f32(float %v1234)
  %v1236 = call float @llvm.maxnum.f32(float %v1235, float -127.0)
  %v1237 = call float @llvm.minnum.f32(float %v1236, float 127.0)
  %v1238 = fptosi float %v1237 to i8
  br i1 %row_ok, label %sq_1_7_hi, label %scchk_1_7_hi
sq_1_7_hi:
  %v1239 = mul i64 %v1215, %M64
  %v1240 = add i64 %v1239, %row64
  %v1241 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1240
  store i8 %v1238, ptr addrspace(1) %v1241, align 1
  br label %scchk_1_7_hi
scchk_1_7_hi:
  br i1 %is_w0c0, label %sm_1_7_hi, label %nx_1_7_hi
sm_1_7_hi:
  %v1242 = add i64 %m64_sc_off, %v1215
  %v1243 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1242
  store float %v1230, ptr addrspace(1) %v1243, align 4
  br label %nx_1_7_hi
nx_1_7_hi:
  br label %exit

bloop_lo:
  %bi_lo = phi i32 [ 0, %entry ], [ %bi_lo_n, %bloop_lo_end ]
  %fg0_lo = phi <8 x float> [ zeroinitializer, %entry ], [ %fg0_lo_n, %bloop_lo_end ]
  %fu0_lo = phi <8 x float> [ zeroinitializer, %entry ], [ %fu0_lo_n, %bloop_lo_end ]
  %cbi_lo = icmp ult i32 %bi_lo, %nb
  br i1 %cbi_lo, label %bbody_lo, label %store_lo

bbody_lo:
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 74
  %blkg_lo = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_lo
  %blku_lo = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %gd0_lo = call float @w4_load_f16(ptr addrspace(1) %blkg_lo)
  %ud0_lo = call float @w4_load_f16(ptr addrspace(1) %blku_lo)
  %gd_lo  = fmul float %gd0_lo, 1.250000e-01
  %ud_lo  = fmul float %ud0_lo, 1.250000e-01
  br label %sloop_lo

sloop_lo:
  %ib_lo = phi i32 [ 0, %bbody_lo ], [ %ib_lo_n, %sloop_lo ]
  %ig0_lo = phi <8 x i32> [ zeroinitializer, %bbody_lo ], [ %ig0_lo_n, %sloop_lo ]
  %iu0_lo = phi <8 x i32> [ zeroinitializer, %bbody_lo ], [ %iu0_lo_n, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %v1244 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %v1245 = getelementptr inbounds i8, ptr addrspace(1) %v1244, i64 16
  %v1246 = load <4 x i32>, ptr addrspace(1) %v1244, align 16
  %v1247 = load <4 x i32>, ptr addrspace(1) %v1245, align 16
  %v1248 = shl i64 %ib64_lo, 3
  %v1249 = add i64 %v1248, 2
  %v1250 = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %v1249
  %v1251 = load <2 x i32>, ptr addrspace(1) %v1250, align 2
  %v1252 = extractelement <2 x i32> %v1251, i32 0
  %v1253 = extractelement <2 x i32> %v1251, i32 1
  %v1254 = add i64 %ib64_lo, 66
  %v1255 = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %v1254
  %v1256 = load i8, ptr addrspace(1) %v1255, align 1
  %v1257 = zext i8 %v1256 to i32
  %v1258 = and i32 %v1257, 15
  %v1259 = lshr i32 %v1257, 4
  %v1260 = shl i32 %v1258, 1
  %v1261 = shl i32 %v1259, 1
  %v1262 = or i32 %v1260, 1
  %v1263 = or i32 %v1261, 1
  %v1264 = and i32 %v1252, 65535
  %v1265 = lshr i32 %v1252, 16
  %v1266 = and i32 %v1253, 65535
  %v1267 = lshr i32 %v1253, 16
  %v1268 = and i32 %v1264, 511
  %v1269 = lshr i32 %v1264, 9
  %v1270 = zext i32 %v1268 to i64
  %v1271 = zext i32 %v1269 to i64
  %v1272 = add i64 %v1271, 512
  %v1273 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1270
  %v1274 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1272
  %v1275 = load <2 x i32>, ptr addrspace(3) %v1273, align 8
  %v1276 = load <2 x i32>, ptr addrspace(3) %v1274, align 8
  %v1277 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1275, <2 x i32> %v1276)
  %v1278 = and i32 %v1265, 511
  %v1279 = lshr i32 %v1265, 9
  %v1280 = zext i32 %v1278 to i64
  %v1281 = zext i32 %v1279 to i64
  %v1282 = add i64 %v1281, 512
  %v1283 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1280
  %v1284 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1282
  %v1285 = load <2 x i32>, ptr addrspace(3) %v1283, align 8
  %v1286 = load <2 x i32>, ptr addrspace(3) %v1284, align 8
  %v1287 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1285, <2 x i32> %v1286)
  %v1288 = and i32 %v1266, 511
  %v1289 = lshr i32 %v1266, 9
  %v1290 = zext i32 %v1288 to i64
  %v1291 = zext i32 %v1289 to i64
  %v1292 = add i64 %v1291, 512
  %v1293 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1290
  %v1294 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1292
  %v1295 = load <2 x i32>, ptr addrspace(3) %v1293, align 8
  %v1296 = load <2 x i32>, ptr addrspace(3) %v1294, align 8
  %v1297 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1295, <2 x i32> %v1296)
  %v1298 = and i32 %v1267, 511
  %v1299 = lshr i32 %v1267, 9
  %v1300 = zext i32 %v1298 to i64
  %v1301 = zext i32 %v1299 to i64
  %v1302 = add i64 %v1301, 512
  %v1303 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1300
  %v1304 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1302
  %v1305 = load <2 x i32>, ptr addrspace(3) %v1303, align 8
  %v1306 = load <2 x i32>, ptr addrspace(3) %v1304, align 8
  %v1307 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1305, <2 x i32> %v1306)
  %v1308 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1277, <2 x i32> %v1287)
  %v1309 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1297, <2 x i32> %v1307)
  %v1310 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1246, i1 true, <4 x i32> %v1308, <8 x i32> zeroinitializer, i1 false)
  %v1311 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1247, i1 true, <4 x i32> %v1309, <8 x i32> zeroinitializer, i1 false)
  %v1312 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %ig0_lo, <8 x i32> %v1310, i32 %v1262)
  %ig0_lo_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v1312, <8 x i32> %v1311, i32 %v1263)
  %v1313 = shl i64 %ib64_lo, 3
  %v1314 = add i64 %v1313, 2
  %v1315 = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %v1314
  %v1316 = load <2 x i32>, ptr addrspace(1) %v1315, align 2
  %v1317 = extractelement <2 x i32> %v1316, i32 0
  %v1318 = extractelement <2 x i32> %v1316, i32 1
  %v1319 = add i64 %ib64_lo, 66
  %v1320 = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %v1319
  %v1321 = load i8, ptr addrspace(1) %v1320, align 1
  %v1322 = zext i8 %v1321 to i32
  %v1323 = and i32 %v1322, 15
  %v1324 = lshr i32 %v1322, 4
  %v1325 = shl i32 %v1323, 1
  %v1326 = shl i32 %v1324, 1
  %v1327 = or i32 %v1325, 1
  %v1328 = or i32 %v1326, 1
  %v1329 = and i32 %v1317, 65535
  %v1330 = lshr i32 %v1317, 16
  %v1331 = and i32 %v1318, 65535
  %v1332 = lshr i32 %v1318, 16
  %v1333 = and i32 %v1329, 511
  %v1334 = lshr i32 %v1329, 9
  %v1335 = zext i32 %v1333 to i64
  %v1336 = zext i32 %v1334 to i64
  %v1337 = add i64 %v1336, 512
  %v1338 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1335
  %v1339 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1337
  %v1340 = load <2 x i32>, ptr addrspace(3) %v1338, align 8
  %v1341 = load <2 x i32>, ptr addrspace(3) %v1339, align 8
  %v1342 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1340, <2 x i32> %v1341)
  %v1343 = and i32 %v1330, 511
  %v1344 = lshr i32 %v1330, 9
  %v1345 = zext i32 %v1343 to i64
  %v1346 = zext i32 %v1344 to i64
  %v1347 = add i64 %v1346, 512
  %v1348 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1345
  %v1349 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1347
  %v1350 = load <2 x i32>, ptr addrspace(3) %v1348, align 8
  %v1351 = load <2 x i32>, ptr addrspace(3) %v1349, align 8
  %v1352 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1350, <2 x i32> %v1351)
  %v1353 = and i32 %v1331, 511
  %v1354 = lshr i32 %v1331, 9
  %v1355 = zext i32 %v1353 to i64
  %v1356 = zext i32 %v1354 to i64
  %v1357 = add i64 %v1356, 512
  %v1358 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1355
  %v1359 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1357
  %v1360 = load <2 x i32>, ptr addrspace(3) %v1358, align 8
  %v1361 = load <2 x i32>, ptr addrspace(3) %v1359, align 8
  %v1362 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1360, <2 x i32> %v1361)
  %v1363 = and i32 %v1332, 511
  %v1364 = lshr i32 %v1332, 9
  %v1365 = zext i32 %v1363 to i64
  %v1366 = zext i32 %v1364 to i64
  %v1367 = add i64 %v1366, 512
  %v1368 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1365
  %v1369 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_gu_iq2xs_lds, i64 0, i64 %v1367
  %v1370 = load <2 x i32>, ptr addrspace(3) %v1368, align 8
  %v1371 = load <2 x i32>, ptr addrspace(3) %v1369, align 8
  %v1372 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v1370, <2 x i32> %v1371)
  %v1373 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1342, <2 x i32> %v1352)
  %v1374 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v1362, <2 x i32> %v1372)
  %v1375 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1246, i1 true, <4 x i32> %v1373, <8 x i32> zeroinitializer, i1 false)
  %v1376 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v1247, i1 true, <4 x i32> %v1374, <8 x i32> zeroinitializer, i1 false)
  %v1377 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %iu0_lo, <8 x i32> %v1375, i32 %v1327)
  %iu0_lo_n = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v1377, <8 x i32> %v1376, i32 %v1328)
  %ib_lo_n = add i32 %ib_lo, 1
  %ib_lo_c = icmp ult i32 %ib_lo_n, 8
  br i1 %ib_lo_c, label %sloop_lo, label %bloop_lo_end

bloop_lo_end:
  %bi_r_lo = mul i64 %bi64_lo, %B_tot64
  %v1378 = add i64 %bi_r_lo, %t0_64
  %v1379 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %v1378
  %v1380 = load float, ptr addrspace(1) %v1379, align 4
  %v1381 = bitcast float %v1380 to i32
  %v1382 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v1381)
  %v1383 = bitcast i32 %v1382 to float
  %v1384 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v1381)
  %v1385 = bitcast i32 %v1384 to float
  %v1386 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v1381)
  %v1387 = bitcast i32 %v1386 to float
  %v1388 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v1381)
  %v1389 = bitcast i32 %v1388 to float
  %v1390 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v1381)
  %v1391 = bitcast i32 %v1390 to float
  %v1392 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v1381)
  %v1393 = bitcast i32 %v1392 to float
  %v1394 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v1381)
  %v1395 = bitcast i32 %v1394 to float
  %v1396 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v1381)
  %v1397 = bitcast i32 %v1396 to float
  %v1398 = extractelement <8 x i32> %ig0_lo_n, i32 0
  %v1399 = sitofp i32 %v1398 to float
  %v1400 = fmul float %v1383, %gd_lo
  %v1401 = extractelement <8 x float> %fg0_lo, i32 0
  %v1402 = call float @llvm.fma.f32(float %v1400, float %v1399, float %v1401)
  %v1403 = insertelement <8 x float> %fg0_lo, float %v1402, i32 0
  %v1404 = extractelement <8 x i32> %ig0_lo_n, i32 1
  %v1405 = sitofp i32 %v1404 to float
  %v1406 = fmul float %v1385, %gd_lo
  %v1407 = extractelement <8 x float> %v1403, i32 1
  %v1408 = call float @llvm.fma.f32(float %v1406, float %v1405, float %v1407)
  %v1409 = insertelement <8 x float> %v1403, float %v1408, i32 1
  %v1410 = extractelement <8 x i32> %ig0_lo_n, i32 2
  %v1411 = sitofp i32 %v1410 to float
  %v1412 = fmul float %v1387, %gd_lo
  %v1413 = extractelement <8 x float> %v1409, i32 2
  %v1414 = call float @llvm.fma.f32(float %v1412, float %v1411, float %v1413)
  %v1415 = insertelement <8 x float> %v1409, float %v1414, i32 2
  %v1416 = extractelement <8 x i32> %ig0_lo_n, i32 3
  %v1417 = sitofp i32 %v1416 to float
  %v1418 = fmul float %v1389, %gd_lo
  %v1419 = extractelement <8 x float> %v1415, i32 3
  %v1420 = call float @llvm.fma.f32(float %v1418, float %v1417, float %v1419)
  %v1421 = insertelement <8 x float> %v1415, float %v1420, i32 3
  %v1422 = extractelement <8 x i32> %ig0_lo_n, i32 4
  %v1423 = sitofp i32 %v1422 to float
  %v1424 = fmul float %v1391, %gd_lo
  %v1425 = extractelement <8 x float> %v1421, i32 4
  %v1426 = call float @llvm.fma.f32(float %v1424, float %v1423, float %v1425)
  %v1427 = insertelement <8 x float> %v1421, float %v1426, i32 4
  %v1428 = extractelement <8 x i32> %ig0_lo_n, i32 5
  %v1429 = sitofp i32 %v1428 to float
  %v1430 = fmul float %v1393, %gd_lo
  %v1431 = extractelement <8 x float> %v1427, i32 5
  %v1432 = call float @llvm.fma.f32(float %v1430, float %v1429, float %v1431)
  %v1433 = insertelement <8 x float> %v1427, float %v1432, i32 5
  %v1434 = extractelement <8 x i32> %ig0_lo_n, i32 6
  %v1435 = sitofp i32 %v1434 to float
  %v1436 = fmul float %v1395, %gd_lo
  %v1437 = extractelement <8 x float> %v1433, i32 6
  %v1438 = call float @llvm.fma.f32(float %v1436, float %v1435, float %v1437)
  %v1439 = insertelement <8 x float> %v1433, float %v1438, i32 6
  %v1440 = extractelement <8 x i32> %ig0_lo_n, i32 7
  %v1441 = sitofp i32 %v1440 to float
  %v1442 = fmul float %v1397, %gd_lo
  %v1443 = extractelement <8 x float> %v1439, i32 7
  %v1444 = call float @llvm.fma.f32(float %v1442, float %v1441, float %v1443)
  %v1445 = insertelement <8 x float> %v1439, float %v1444, i32 7
  %fg0_lo_n = bitcast <8 x float> %v1445 to <8 x float>
  %v1446 = extractelement <8 x i32> %iu0_lo_n, i32 0
  %v1447 = sitofp i32 %v1446 to float
  %v1448 = fmul float %v1383, %ud_lo
  %v1449 = extractelement <8 x float> %fu0_lo, i32 0
  %v1450 = call float @llvm.fma.f32(float %v1448, float %v1447, float %v1449)
  %v1451 = insertelement <8 x float> %fu0_lo, float %v1450, i32 0
  %v1452 = extractelement <8 x i32> %iu0_lo_n, i32 1
  %v1453 = sitofp i32 %v1452 to float
  %v1454 = fmul float %v1385, %ud_lo
  %v1455 = extractelement <8 x float> %v1451, i32 1
  %v1456 = call float @llvm.fma.f32(float %v1454, float %v1453, float %v1455)
  %v1457 = insertelement <8 x float> %v1451, float %v1456, i32 1
  %v1458 = extractelement <8 x i32> %iu0_lo_n, i32 2
  %v1459 = sitofp i32 %v1458 to float
  %v1460 = fmul float %v1387, %ud_lo
  %v1461 = extractelement <8 x float> %v1457, i32 2
  %v1462 = call float @llvm.fma.f32(float %v1460, float %v1459, float %v1461)
  %v1463 = insertelement <8 x float> %v1457, float %v1462, i32 2
  %v1464 = extractelement <8 x i32> %iu0_lo_n, i32 3
  %v1465 = sitofp i32 %v1464 to float
  %v1466 = fmul float %v1389, %ud_lo
  %v1467 = extractelement <8 x float> %v1463, i32 3
  %v1468 = call float @llvm.fma.f32(float %v1466, float %v1465, float %v1467)
  %v1469 = insertelement <8 x float> %v1463, float %v1468, i32 3
  %v1470 = extractelement <8 x i32> %iu0_lo_n, i32 4
  %v1471 = sitofp i32 %v1470 to float
  %v1472 = fmul float %v1391, %ud_lo
  %v1473 = extractelement <8 x float> %v1469, i32 4
  %v1474 = call float @llvm.fma.f32(float %v1472, float %v1471, float %v1473)
  %v1475 = insertelement <8 x float> %v1469, float %v1474, i32 4
  %v1476 = extractelement <8 x i32> %iu0_lo_n, i32 5
  %v1477 = sitofp i32 %v1476 to float
  %v1478 = fmul float %v1393, %ud_lo
  %v1479 = extractelement <8 x float> %v1475, i32 5
  %v1480 = call float @llvm.fma.f32(float %v1478, float %v1477, float %v1479)
  %v1481 = insertelement <8 x float> %v1475, float %v1480, i32 5
  %v1482 = extractelement <8 x i32> %iu0_lo_n, i32 6
  %v1483 = sitofp i32 %v1482 to float
  %v1484 = fmul float %v1395, %ud_lo
  %v1485 = extractelement <8 x float> %v1481, i32 6
  %v1486 = call float @llvm.fma.f32(float %v1484, float %v1483, float %v1485)
  %v1487 = insertelement <8 x float> %v1481, float %v1486, i32 6
  %v1488 = extractelement <8 x i32> %iu0_lo_n, i32 7
  %v1489 = sitofp i32 %v1488 to float
  %v1490 = fmul float %v1397, %ud_lo
  %v1491 = extractelement <8 x float> %v1487, i32 7
  %v1492 = call float @llvm.fma.f32(float %v1490, float %v1489, float %v1491)
  %v1493 = insertelement <8 x float> %v1487, float %v1492, i32 7
  %fu0_lo_n = bitcast <8 x float> %v1493 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  br label %bloop_lo

store_lo:
  ; Barrier before reusing LUT LDS as 4x32 float max-reduction scratch!
  call void @llvm.amdgcn.s.barrier()
  %v1494 = extractelement <8 x float> %fg0_lo, i32 0
  %v1495 = extractelement <8 x float> %fu0_lo, i32 0
  %v1496 = call float @w12_swiglu_clamp_f32(float %v1494, float %v1495, float %clamp_lim)
  %v1497 = call float @llvm.fabs.f32(float %v1496)
  %v1498 = bitcast float %v1497 to i32
  %v1499 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1498)
  %v1500 = bitcast i32 %v1499 to float
  %v1501 = call float @llvm.maxnum.f32(float %v1497, float %v1500)
  %v1502 = bitcast float %v1501 to i32
  %v1503 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1502)
  %v1504 = bitcast i32 %v1503 to float
  %v1505 = call float @llvm.maxnum.f32(float %v1501, float %v1504)
  %v1506 = bitcast float %v1505 to i32
  %v1507 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1506)
  %v1508 = bitcast i32 %v1507 to float
  %v1509 = call float @llvm.maxnum.f32(float %v1505, float %v1508)
  %v1510 = bitcast float %v1509 to i32
  %v1511 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1510)
  %v1512 = bitcast i32 %v1511 to float
  %v1513 = call float @llvm.maxnum.f32(float %v1509, float %v1512)
  %v1514 = add i32 %half, 0
  br i1 %is_c0, label %wmx_0_0_lo, label %wmx_n_0_0_lo
wmx_0_0_lo:
  %v1515 = add i32 %w32, %v1514
  %v1516 = zext i32 %v1515 to i64
  %v1517 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1516
  store float %v1513, ptr addrspace(3) %v1517, align 4
  br label %wmx_n_0_0_lo
wmx_n_0_0_lo:
  %v1518 = extractelement <8 x float> %fg0_lo, i32 1
  %v1519 = extractelement <8 x float> %fu0_lo, i32 1
  %v1520 = call float @w12_swiglu_clamp_f32(float %v1518, float %v1519, float %clamp_lim)
  %v1521 = call float @llvm.fabs.f32(float %v1520)
  %v1522 = bitcast float %v1521 to i32
  %v1523 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1522)
  %v1524 = bitcast i32 %v1523 to float
  %v1525 = call float @llvm.maxnum.f32(float %v1521, float %v1524)
  %v1526 = bitcast float %v1525 to i32
  %v1527 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1526)
  %v1528 = bitcast i32 %v1527 to float
  %v1529 = call float @llvm.maxnum.f32(float %v1525, float %v1528)
  %v1530 = bitcast float %v1529 to i32
  %v1531 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1530)
  %v1532 = bitcast i32 %v1531 to float
  %v1533 = call float @llvm.maxnum.f32(float %v1529, float %v1532)
  %v1534 = bitcast float %v1533 to i32
  %v1535 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1534)
  %v1536 = bitcast i32 %v1535 to float
  %v1537 = call float @llvm.maxnum.f32(float %v1533, float %v1536)
  %v1538 = add i32 %half, 2
  br i1 %is_c0, label %wmx_0_1_lo, label %wmx_n_0_1_lo
wmx_0_1_lo:
  %v1539 = add i32 %w32, %v1538
  %v1540 = zext i32 %v1539 to i64
  %v1541 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1540
  store float %v1537, ptr addrspace(3) %v1541, align 4
  br label %wmx_n_0_1_lo
wmx_n_0_1_lo:
  %v1542 = extractelement <8 x float> %fg0_lo, i32 2
  %v1543 = extractelement <8 x float> %fu0_lo, i32 2
  %v1544 = call float @w12_swiglu_clamp_f32(float %v1542, float %v1543, float %clamp_lim)
  %v1545 = call float @llvm.fabs.f32(float %v1544)
  %v1546 = bitcast float %v1545 to i32
  %v1547 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1546)
  %v1548 = bitcast i32 %v1547 to float
  %v1549 = call float @llvm.maxnum.f32(float %v1545, float %v1548)
  %v1550 = bitcast float %v1549 to i32
  %v1551 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1550)
  %v1552 = bitcast i32 %v1551 to float
  %v1553 = call float @llvm.maxnum.f32(float %v1549, float %v1552)
  %v1554 = bitcast float %v1553 to i32
  %v1555 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1554)
  %v1556 = bitcast i32 %v1555 to float
  %v1557 = call float @llvm.maxnum.f32(float %v1553, float %v1556)
  %v1558 = bitcast float %v1557 to i32
  %v1559 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1558)
  %v1560 = bitcast i32 %v1559 to float
  %v1561 = call float @llvm.maxnum.f32(float %v1557, float %v1560)
  %v1562 = add i32 %half, 4
  br i1 %is_c0, label %wmx_0_2_lo, label %wmx_n_0_2_lo
wmx_0_2_lo:
  %v1563 = add i32 %w32, %v1562
  %v1564 = zext i32 %v1563 to i64
  %v1565 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1564
  store float %v1561, ptr addrspace(3) %v1565, align 4
  br label %wmx_n_0_2_lo
wmx_n_0_2_lo:
  %v1566 = extractelement <8 x float> %fg0_lo, i32 3
  %v1567 = extractelement <8 x float> %fu0_lo, i32 3
  %v1568 = call float @w12_swiglu_clamp_f32(float %v1566, float %v1567, float %clamp_lim)
  %v1569 = call float @llvm.fabs.f32(float %v1568)
  %v1570 = bitcast float %v1569 to i32
  %v1571 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1570)
  %v1572 = bitcast i32 %v1571 to float
  %v1573 = call float @llvm.maxnum.f32(float %v1569, float %v1572)
  %v1574 = bitcast float %v1573 to i32
  %v1575 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1574)
  %v1576 = bitcast i32 %v1575 to float
  %v1577 = call float @llvm.maxnum.f32(float %v1573, float %v1576)
  %v1578 = bitcast float %v1577 to i32
  %v1579 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1578)
  %v1580 = bitcast i32 %v1579 to float
  %v1581 = call float @llvm.maxnum.f32(float %v1577, float %v1580)
  %v1582 = bitcast float %v1581 to i32
  %v1583 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1582)
  %v1584 = bitcast i32 %v1583 to float
  %v1585 = call float @llvm.maxnum.f32(float %v1581, float %v1584)
  %v1586 = add i32 %half, 6
  br i1 %is_c0, label %wmx_0_3_lo, label %wmx_n_0_3_lo
wmx_0_3_lo:
  %v1587 = add i32 %w32, %v1586
  %v1588 = zext i32 %v1587 to i64
  %v1589 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1588
  store float %v1585, ptr addrspace(3) %v1589, align 4
  br label %wmx_n_0_3_lo
wmx_n_0_3_lo:
  %v1590 = extractelement <8 x float> %fg0_lo, i32 4
  %v1591 = extractelement <8 x float> %fu0_lo, i32 4
  %v1592 = call float @w12_swiglu_clamp_f32(float %v1590, float %v1591, float %clamp_lim)
  %v1593 = call float @llvm.fabs.f32(float %v1592)
  %v1594 = bitcast float %v1593 to i32
  %v1595 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1594)
  %v1596 = bitcast i32 %v1595 to float
  %v1597 = call float @llvm.maxnum.f32(float %v1593, float %v1596)
  %v1598 = bitcast float %v1597 to i32
  %v1599 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1598)
  %v1600 = bitcast i32 %v1599 to float
  %v1601 = call float @llvm.maxnum.f32(float %v1597, float %v1600)
  %v1602 = bitcast float %v1601 to i32
  %v1603 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1602)
  %v1604 = bitcast i32 %v1603 to float
  %v1605 = call float @llvm.maxnum.f32(float %v1601, float %v1604)
  %v1606 = bitcast float %v1605 to i32
  %v1607 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1606)
  %v1608 = bitcast i32 %v1607 to float
  %v1609 = call float @llvm.maxnum.f32(float %v1605, float %v1608)
  %v1610 = add i32 %half, 8
  br i1 %is_c0, label %wmx_0_4_lo, label %wmx_n_0_4_lo
wmx_0_4_lo:
  %v1611 = add i32 %w32, %v1610
  %v1612 = zext i32 %v1611 to i64
  %v1613 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1612
  store float %v1609, ptr addrspace(3) %v1613, align 4
  br label %wmx_n_0_4_lo
wmx_n_0_4_lo:
  %v1614 = extractelement <8 x float> %fg0_lo, i32 5
  %v1615 = extractelement <8 x float> %fu0_lo, i32 5
  %v1616 = call float @w12_swiglu_clamp_f32(float %v1614, float %v1615, float %clamp_lim)
  %v1617 = call float @llvm.fabs.f32(float %v1616)
  %v1618 = bitcast float %v1617 to i32
  %v1619 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1618)
  %v1620 = bitcast i32 %v1619 to float
  %v1621 = call float @llvm.maxnum.f32(float %v1617, float %v1620)
  %v1622 = bitcast float %v1621 to i32
  %v1623 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1622)
  %v1624 = bitcast i32 %v1623 to float
  %v1625 = call float @llvm.maxnum.f32(float %v1621, float %v1624)
  %v1626 = bitcast float %v1625 to i32
  %v1627 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1626)
  %v1628 = bitcast i32 %v1627 to float
  %v1629 = call float @llvm.maxnum.f32(float %v1625, float %v1628)
  %v1630 = bitcast float %v1629 to i32
  %v1631 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1630)
  %v1632 = bitcast i32 %v1631 to float
  %v1633 = call float @llvm.maxnum.f32(float %v1629, float %v1632)
  %v1634 = add i32 %half, 10
  br i1 %is_c0, label %wmx_0_5_lo, label %wmx_n_0_5_lo
wmx_0_5_lo:
  %v1635 = add i32 %w32, %v1634
  %v1636 = zext i32 %v1635 to i64
  %v1637 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1636
  store float %v1633, ptr addrspace(3) %v1637, align 4
  br label %wmx_n_0_5_lo
wmx_n_0_5_lo:
  %v1638 = extractelement <8 x float> %fg0_lo, i32 6
  %v1639 = extractelement <8 x float> %fu0_lo, i32 6
  %v1640 = call float @w12_swiglu_clamp_f32(float %v1638, float %v1639, float %clamp_lim)
  %v1641 = call float @llvm.fabs.f32(float %v1640)
  %v1642 = bitcast float %v1641 to i32
  %v1643 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1642)
  %v1644 = bitcast i32 %v1643 to float
  %v1645 = call float @llvm.maxnum.f32(float %v1641, float %v1644)
  %v1646 = bitcast float %v1645 to i32
  %v1647 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1646)
  %v1648 = bitcast i32 %v1647 to float
  %v1649 = call float @llvm.maxnum.f32(float %v1645, float %v1648)
  %v1650 = bitcast float %v1649 to i32
  %v1651 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1650)
  %v1652 = bitcast i32 %v1651 to float
  %v1653 = call float @llvm.maxnum.f32(float %v1649, float %v1652)
  %v1654 = bitcast float %v1653 to i32
  %v1655 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1654)
  %v1656 = bitcast i32 %v1655 to float
  %v1657 = call float @llvm.maxnum.f32(float %v1653, float %v1656)
  %v1658 = add i32 %half, 12
  br i1 %is_c0, label %wmx_0_6_lo, label %wmx_n_0_6_lo
wmx_0_6_lo:
  %v1659 = add i32 %w32, %v1658
  %v1660 = zext i32 %v1659 to i64
  %v1661 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1660
  store float %v1657, ptr addrspace(3) %v1661, align 4
  br label %wmx_n_0_6_lo
wmx_n_0_6_lo:
  %v1662 = extractelement <8 x float> %fg0_lo, i32 7
  %v1663 = extractelement <8 x float> %fu0_lo, i32 7
  %v1664 = call float @w12_swiglu_clamp_f32(float %v1662, float %v1663, float %clamp_lim)
  %v1665 = call float @llvm.fabs.f32(float %v1664)
  %v1666 = bitcast float %v1665 to i32
  %v1667 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x8, i32 %v1666)
  %v1668 = bitcast i32 %v1667 to float
  %v1669 = call float @llvm.maxnum.f32(float %v1665, float %v1668)
  %v1670 = bitcast float %v1669 to i32
  %v1671 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x4, i32 %v1670)
  %v1672 = bitcast i32 %v1671 to float
  %v1673 = call float @llvm.maxnum.f32(float %v1669, float %v1672)
  %v1674 = bitcast float %v1673 to i32
  %v1675 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x2, i32 %v1674)
  %v1676 = bitcast i32 %v1675 to float
  %v1677 = call float @llvm.maxnum.f32(float %v1673, float %v1676)
  %v1678 = bitcast float %v1677 to i32
  %v1679 = call i32 @llvm.amdgcn.ds.bpermute(i32 %hp_x1, i32 %v1678)
  %v1680 = bitcast i32 %v1679 to float
  %v1681 = call float @llvm.maxnum.f32(float %v1677, float %v1680)
  %v1682 = add i32 %half, 14
  br i1 %is_c0, label %wmx_0_7_lo, label %wmx_n_0_7_lo
wmx_0_7_lo:
  %v1683 = add i32 %w32, %v1682
  %v1684 = zext i32 %v1683 to i64
  %v1685 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1684
  store float %v1681, ptr addrspace(3) %v1685, align 4
  br label %wmx_n_0_7_lo
wmx_n_0_7_lo:
  call void @llvm.amdgcn.s.barrier()
  %ok_0_0_lo = icmp ult i32 %v1514, %B
  br i1 %ok_0_0_lo, label %st_0_0_lo, label %nx_0_0_lo
st_0_0_lo:
  %v1686 = zext i32 %v1514 to i64
  %v1687 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1686
  %v1688 = load float, ptr addrspace(3) %v1687, align 4
  %v1689 = add i64 %v1686, 32
  %v1690 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1689
  %v1691 = load float, ptr addrspace(3) %v1690, align 4
  %v1692 = call float @llvm.maxnum.f32(float %v1688, float %v1691)
  %v1693 = add i64 %v1686, 64
  %v1694 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1693
  %v1695 = load float, ptr addrspace(3) %v1694, align 4
  %v1696 = call float @llvm.maxnum.f32(float %v1692, float %v1695)
  %v1697 = add i64 %v1686, 96
  %v1698 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1697
  %v1699 = load float, ptr addrspace(3) %v1698, align 4
  %v1700 = call float @llvm.maxnum.f32(float %v1696, float %v1699)
  %v1701 = fdiv float %v1700, 127.0
  %v1702 = fcmp ogt float %v1700, 0.0
  %v1703 = fdiv float 127.0, %v1700
  %v1704 = select i1 %v1702, float %v1703, float 0.0
  %v1705 = fmul float %v1496, %v1704
  %v1706 = call float @llvm.rint.f32(float %v1705)
  %v1707 = call float @llvm.maxnum.f32(float %v1706, float -127.0)
  %v1708 = call float @llvm.minnum.f32(float %v1707, float 127.0)
  %v1709 = fptosi float %v1708 to i8
  br i1 %row_ok, label %sq_0_0_lo, label %scchk_0_0_lo
sq_0_0_lo:
  %v1710 = mul i64 %v1686, %M64
  %v1711 = add i64 %v1710, %row64
  %v1712 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1711
  store i8 %v1709, ptr addrspace(1) %v1712, align 1
  br label %scchk_0_0_lo
scchk_0_0_lo:
  br i1 %is_w0c0, label %sm_0_0_lo, label %nx_0_0_lo
sm_0_0_lo:
  %v1713 = add i64 %m64_sc_off, %v1686
  %v1714 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1713
  store float %v1701, ptr addrspace(1) %v1714, align 4
  br label %nx_0_0_lo
nx_0_0_lo:
  %ok_0_1_lo = icmp ult i32 %v1538, %B
  br i1 %ok_0_1_lo, label %st_0_1_lo, label %nx_0_1_lo
st_0_1_lo:
  %v1715 = zext i32 %v1538 to i64
  %v1716 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1715
  %v1717 = load float, ptr addrspace(3) %v1716, align 4
  %v1718 = add i64 %v1715, 32
  %v1719 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1718
  %v1720 = load float, ptr addrspace(3) %v1719, align 4
  %v1721 = call float @llvm.maxnum.f32(float %v1717, float %v1720)
  %v1722 = add i64 %v1715, 64
  %v1723 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1722
  %v1724 = load float, ptr addrspace(3) %v1723, align 4
  %v1725 = call float @llvm.maxnum.f32(float %v1721, float %v1724)
  %v1726 = add i64 %v1715, 96
  %v1727 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1726
  %v1728 = load float, ptr addrspace(3) %v1727, align 4
  %v1729 = call float @llvm.maxnum.f32(float %v1725, float %v1728)
  %v1730 = fdiv float %v1729, 127.0
  %v1731 = fcmp ogt float %v1729, 0.0
  %v1732 = fdiv float 127.0, %v1729
  %v1733 = select i1 %v1731, float %v1732, float 0.0
  %v1734 = fmul float %v1520, %v1733
  %v1735 = call float @llvm.rint.f32(float %v1734)
  %v1736 = call float @llvm.maxnum.f32(float %v1735, float -127.0)
  %v1737 = call float @llvm.minnum.f32(float %v1736, float 127.0)
  %v1738 = fptosi float %v1737 to i8
  br i1 %row_ok, label %sq_0_1_lo, label %scchk_0_1_lo
sq_0_1_lo:
  %v1739 = mul i64 %v1715, %M64
  %v1740 = add i64 %v1739, %row64
  %v1741 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1740
  store i8 %v1738, ptr addrspace(1) %v1741, align 1
  br label %scchk_0_1_lo
scchk_0_1_lo:
  br i1 %is_w0c0, label %sm_0_1_lo, label %nx_0_1_lo
sm_0_1_lo:
  %v1742 = add i64 %m64_sc_off, %v1715
  %v1743 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1742
  store float %v1730, ptr addrspace(1) %v1743, align 4
  br label %nx_0_1_lo
nx_0_1_lo:
  %ok_0_2_lo = icmp ult i32 %v1562, %B
  br i1 %ok_0_2_lo, label %st_0_2_lo, label %nx_0_2_lo
st_0_2_lo:
  %v1744 = zext i32 %v1562 to i64
  %v1745 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1744
  %v1746 = load float, ptr addrspace(3) %v1745, align 4
  %v1747 = add i64 %v1744, 32
  %v1748 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1747
  %v1749 = load float, ptr addrspace(3) %v1748, align 4
  %v1750 = call float @llvm.maxnum.f32(float %v1746, float %v1749)
  %v1751 = add i64 %v1744, 64
  %v1752 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1751
  %v1753 = load float, ptr addrspace(3) %v1752, align 4
  %v1754 = call float @llvm.maxnum.f32(float %v1750, float %v1753)
  %v1755 = add i64 %v1744, 96
  %v1756 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1755
  %v1757 = load float, ptr addrspace(3) %v1756, align 4
  %v1758 = call float @llvm.maxnum.f32(float %v1754, float %v1757)
  %v1759 = fdiv float %v1758, 127.0
  %v1760 = fcmp ogt float %v1758, 0.0
  %v1761 = fdiv float 127.0, %v1758
  %v1762 = select i1 %v1760, float %v1761, float 0.0
  %v1763 = fmul float %v1544, %v1762
  %v1764 = call float @llvm.rint.f32(float %v1763)
  %v1765 = call float @llvm.maxnum.f32(float %v1764, float -127.0)
  %v1766 = call float @llvm.minnum.f32(float %v1765, float 127.0)
  %v1767 = fptosi float %v1766 to i8
  br i1 %row_ok, label %sq_0_2_lo, label %scchk_0_2_lo
sq_0_2_lo:
  %v1768 = mul i64 %v1744, %M64
  %v1769 = add i64 %v1768, %row64
  %v1770 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1769
  store i8 %v1767, ptr addrspace(1) %v1770, align 1
  br label %scchk_0_2_lo
scchk_0_2_lo:
  br i1 %is_w0c0, label %sm_0_2_lo, label %nx_0_2_lo
sm_0_2_lo:
  %v1771 = add i64 %m64_sc_off, %v1744
  %v1772 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1771
  store float %v1759, ptr addrspace(1) %v1772, align 4
  br label %nx_0_2_lo
nx_0_2_lo:
  %ok_0_3_lo = icmp ult i32 %v1586, %B
  br i1 %ok_0_3_lo, label %st_0_3_lo, label %nx_0_3_lo
st_0_3_lo:
  %v1773 = zext i32 %v1586 to i64
  %v1774 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1773
  %v1775 = load float, ptr addrspace(3) %v1774, align 4
  %v1776 = add i64 %v1773, 32
  %v1777 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1776
  %v1778 = load float, ptr addrspace(3) %v1777, align 4
  %v1779 = call float @llvm.maxnum.f32(float %v1775, float %v1778)
  %v1780 = add i64 %v1773, 64
  %v1781 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1780
  %v1782 = load float, ptr addrspace(3) %v1781, align 4
  %v1783 = call float @llvm.maxnum.f32(float %v1779, float %v1782)
  %v1784 = add i64 %v1773, 96
  %v1785 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1784
  %v1786 = load float, ptr addrspace(3) %v1785, align 4
  %v1787 = call float @llvm.maxnum.f32(float %v1783, float %v1786)
  %v1788 = fdiv float %v1787, 127.0
  %v1789 = fcmp ogt float %v1787, 0.0
  %v1790 = fdiv float 127.0, %v1787
  %v1791 = select i1 %v1789, float %v1790, float 0.0
  %v1792 = fmul float %v1568, %v1791
  %v1793 = call float @llvm.rint.f32(float %v1792)
  %v1794 = call float @llvm.maxnum.f32(float %v1793, float -127.0)
  %v1795 = call float @llvm.minnum.f32(float %v1794, float 127.0)
  %v1796 = fptosi float %v1795 to i8
  br i1 %row_ok, label %sq_0_3_lo, label %scchk_0_3_lo
sq_0_3_lo:
  %v1797 = mul i64 %v1773, %M64
  %v1798 = add i64 %v1797, %row64
  %v1799 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1798
  store i8 %v1796, ptr addrspace(1) %v1799, align 1
  br label %scchk_0_3_lo
scchk_0_3_lo:
  br i1 %is_w0c0, label %sm_0_3_lo, label %nx_0_3_lo
sm_0_3_lo:
  %v1800 = add i64 %m64_sc_off, %v1773
  %v1801 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1800
  store float %v1788, ptr addrspace(1) %v1801, align 4
  br label %nx_0_3_lo
nx_0_3_lo:
  %ok_0_4_lo = icmp ult i32 %v1610, %B
  br i1 %ok_0_4_lo, label %st_0_4_lo, label %nx_0_4_lo
st_0_4_lo:
  %v1802 = zext i32 %v1610 to i64
  %v1803 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1802
  %v1804 = load float, ptr addrspace(3) %v1803, align 4
  %v1805 = add i64 %v1802, 32
  %v1806 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1805
  %v1807 = load float, ptr addrspace(3) %v1806, align 4
  %v1808 = call float @llvm.maxnum.f32(float %v1804, float %v1807)
  %v1809 = add i64 %v1802, 64
  %v1810 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1809
  %v1811 = load float, ptr addrspace(3) %v1810, align 4
  %v1812 = call float @llvm.maxnum.f32(float %v1808, float %v1811)
  %v1813 = add i64 %v1802, 96
  %v1814 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1813
  %v1815 = load float, ptr addrspace(3) %v1814, align 4
  %v1816 = call float @llvm.maxnum.f32(float %v1812, float %v1815)
  %v1817 = fdiv float %v1816, 127.0
  %v1818 = fcmp ogt float %v1816, 0.0
  %v1819 = fdiv float 127.0, %v1816
  %v1820 = select i1 %v1818, float %v1819, float 0.0
  %v1821 = fmul float %v1592, %v1820
  %v1822 = call float @llvm.rint.f32(float %v1821)
  %v1823 = call float @llvm.maxnum.f32(float %v1822, float -127.0)
  %v1824 = call float @llvm.minnum.f32(float %v1823, float 127.0)
  %v1825 = fptosi float %v1824 to i8
  br i1 %row_ok, label %sq_0_4_lo, label %scchk_0_4_lo
sq_0_4_lo:
  %v1826 = mul i64 %v1802, %M64
  %v1827 = add i64 %v1826, %row64
  %v1828 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1827
  store i8 %v1825, ptr addrspace(1) %v1828, align 1
  br label %scchk_0_4_lo
scchk_0_4_lo:
  br i1 %is_w0c0, label %sm_0_4_lo, label %nx_0_4_lo
sm_0_4_lo:
  %v1829 = add i64 %m64_sc_off, %v1802
  %v1830 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1829
  store float %v1817, ptr addrspace(1) %v1830, align 4
  br label %nx_0_4_lo
nx_0_4_lo:
  %ok_0_5_lo = icmp ult i32 %v1634, %B
  br i1 %ok_0_5_lo, label %st_0_5_lo, label %nx_0_5_lo
st_0_5_lo:
  %v1831 = zext i32 %v1634 to i64
  %v1832 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1831
  %v1833 = load float, ptr addrspace(3) %v1832, align 4
  %v1834 = add i64 %v1831, 32
  %v1835 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1834
  %v1836 = load float, ptr addrspace(3) %v1835, align 4
  %v1837 = call float @llvm.maxnum.f32(float %v1833, float %v1836)
  %v1838 = add i64 %v1831, 64
  %v1839 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1838
  %v1840 = load float, ptr addrspace(3) %v1839, align 4
  %v1841 = call float @llvm.maxnum.f32(float %v1837, float %v1840)
  %v1842 = add i64 %v1831, 96
  %v1843 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1842
  %v1844 = load float, ptr addrspace(3) %v1843, align 4
  %v1845 = call float @llvm.maxnum.f32(float %v1841, float %v1844)
  %v1846 = fdiv float %v1845, 127.0
  %v1847 = fcmp ogt float %v1845, 0.0
  %v1848 = fdiv float 127.0, %v1845
  %v1849 = select i1 %v1847, float %v1848, float 0.0
  %v1850 = fmul float %v1616, %v1849
  %v1851 = call float @llvm.rint.f32(float %v1850)
  %v1852 = call float @llvm.maxnum.f32(float %v1851, float -127.0)
  %v1853 = call float @llvm.minnum.f32(float %v1852, float 127.0)
  %v1854 = fptosi float %v1853 to i8
  br i1 %row_ok, label %sq_0_5_lo, label %scchk_0_5_lo
sq_0_5_lo:
  %v1855 = mul i64 %v1831, %M64
  %v1856 = add i64 %v1855, %row64
  %v1857 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1856
  store i8 %v1854, ptr addrspace(1) %v1857, align 1
  br label %scchk_0_5_lo
scchk_0_5_lo:
  br i1 %is_w0c0, label %sm_0_5_lo, label %nx_0_5_lo
sm_0_5_lo:
  %v1858 = add i64 %m64_sc_off, %v1831
  %v1859 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1858
  store float %v1846, ptr addrspace(1) %v1859, align 4
  br label %nx_0_5_lo
nx_0_5_lo:
  %ok_0_6_lo = icmp ult i32 %v1658, %B
  br i1 %ok_0_6_lo, label %st_0_6_lo, label %nx_0_6_lo
st_0_6_lo:
  %v1860 = zext i32 %v1658 to i64
  %v1861 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1860
  %v1862 = load float, ptr addrspace(3) %v1861, align 4
  %v1863 = add i64 %v1860, 32
  %v1864 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1863
  %v1865 = load float, ptr addrspace(3) %v1864, align 4
  %v1866 = call float @llvm.maxnum.f32(float %v1862, float %v1865)
  %v1867 = add i64 %v1860, 64
  %v1868 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1867
  %v1869 = load float, ptr addrspace(3) %v1868, align 4
  %v1870 = call float @llvm.maxnum.f32(float %v1866, float %v1869)
  %v1871 = add i64 %v1860, 96
  %v1872 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1871
  %v1873 = load float, ptr addrspace(3) %v1872, align 4
  %v1874 = call float @llvm.maxnum.f32(float %v1870, float %v1873)
  %v1875 = fdiv float %v1874, 127.0
  %v1876 = fcmp ogt float %v1874, 0.0
  %v1877 = fdiv float 127.0, %v1874
  %v1878 = select i1 %v1876, float %v1877, float 0.0
  %v1879 = fmul float %v1640, %v1878
  %v1880 = call float @llvm.rint.f32(float %v1879)
  %v1881 = call float @llvm.maxnum.f32(float %v1880, float -127.0)
  %v1882 = call float @llvm.minnum.f32(float %v1881, float 127.0)
  %v1883 = fptosi float %v1882 to i8
  br i1 %row_ok, label %sq_0_6_lo, label %scchk_0_6_lo
sq_0_6_lo:
  %v1884 = mul i64 %v1860, %M64
  %v1885 = add i64 %v1884, %row64
  %v1886 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1885
  store i8 %v1883, ptr addrspace(1) %v1886, align 1
  br label %scchk_0_6_lo
scchk_0_6_lo:
  br i1 %is_w0c0, label %sm_0_6_lo, label %nx_0_6_lo
sm_0_6_lo:
  %v1887 = add i64 %m64_sc_off, %v1860
  %v1888 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1887
  store float %v1875, ptr addrspace(1) %v1888, align 4
  br label %nx_0_6_lo
nx_0_6_lo:
  %ok_0_7_lo = icmp ult i32 %v1682, %B
  br i1 %ok_0_7_lo, label %st_0_7_lo, label %nx_0_7_lo
st_0_7_lo:
  %v1889 = zext i32 %v1682 to i64
  %v1890 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1889
  %v1891 = load float, ptr addrspace(3) %v1890, align 4
  %v1892 = add i64 %v1889, 32
  %v1893 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1892
  %v1894 = load float, ptr addrspace(3) %v1893, align 4
  %v1895 = call float @llvm.maxnum.f32(float %v1891, float %v1894)
  %v1896 = add i64 %v1889, 64
  %v1897 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1896
  %v1898 = load float, ptr addrspace(3) %v1897, align 4
  %v1899 = call float @llvm.maxnum.f32(float %v1895, float %v1898)
  %v1900 = add i64 %v1889, 96
  %v1901 = getelementptr inbounds float, ptr addrspace(3) @w12_gu_iq2xs_lds, i64 %v1900
  %v1902 = load float, ptr addrspace(3) %v1901, align 4
  %v1903 = call float @llvm.maxnum.f32(float %v1899, float %v1902)
  %v1904 = fdiv float %v1903, 127.0
  %v1905 = fcmp ogt float %v1903, 0.0
  %v1906 = fdiv float 127.0, %v1903
  %v1907 = select i1 %v1905, float %v1906, float 0.0
  %v1908 = fmul float %v1664, %v1907
  %v1909 = call float @llvm.rint.f32(float %v1908)
  %v1910 = call float @llvm.maxnum.f32(float %v1909, float -127.0)
  %v1911 = call float @llvm.minnum.f32(float %v1910, float 127.0)
  %v1912 = fptosi float %v1911 to i8
  br i1 %row_ok, label %sq_0_7_lo, label %scchk_0_7_lo
sq_0_7_lo:
  %v1913 = mul i64 %v1889, %M64
  %v1914 = add i64 %v1913, %row64
  %v1915 = getelementptr inbounds i8, ptr addrspace(1) %mid_out, i64 %v1914
  store i8 %v1912, ptr addrspace(1) %v1915, align 1
  br label %scchk_0_7_lo
scchk_0_7_lo:
  br i1 %is_w0c0, label %sm_0_7_lo, label %nx_0_7_lo
sm_0_7_lo:
  %v1916 = add i64 %m64_sc_off, %v1889
  %v1917 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v1916
  store float %v1904, ptr addrspace(1) %v1917, align 4
  br label %nx_0_7_lo
nx_0_7_lo:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_moe_dn_scatter_iq1m_wmma32_i8_w32 — Mega-MoE IQ1M Down+Scatter (Q8_64 -> FP32)
; ============================================================================
define amdgpu_kernel void @ds41_moe_dn_scatter_iq1m_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %grid_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 6144
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mi_u64  = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wt_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mi_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %wt_ptr  = inttoptr i64 %wt_u64 to ptr addrspace(1)
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %has_hi  = icmp ugt i32 %B, 16
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 56
  %w_off   = mul i64 %row64, %row_b
  %wd_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x1_off
  %k32_off = shl i64 %K64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %k32_off
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %fa0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %fa0_hi_e, %bloop_hi_end ]
  %fa1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %fa1_hi_e, %bloop_hi_end ]
  %cbi_hi = icmp ult i32 %bi_hi, %nb
  br i1 %cbi_hi, label %bbody_hi, label %store_hi

bbody_hi:
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 56
  %blkd_hi = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %pdsc_hi = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 48
  %dscv_hi = load <2 x i32>, ptr addrspace(1) %pdsc_hi, align 2
  %dscl_hi = extractelement <2 x i32> %dscv_hi, i32 0
  %dsch_hi = extractelement <2 x i32> %dscv_hi, i32 1
  %dd_hi   = call float @w12_iq1m_d(i32 %dscl_hi, i32 %dsch_hi)
  %k64_b0_hi = shl i64 %bi64_hi, 2
  br label %gloop_hi

gloop_hi:
  %gr_hi = phi i32 [ 0, %bbody_hi ], [ %gr_hi_n, %gloop_hi ]
  %sg0_hi = phi <8 x float> [ %fa0_hi, %bbody_hi ], [ %sg0_hi_n, %gloop_hi ]
  %sg1_hi = phi <8 x float> [ %fa1_hi, %bbody_hi ], [ %sg1_hi_n, %gloop_hi ]
  %gr64_hi  = zext i32 %gr_hi to i64
  %ib0_hi   = shl i64 %gr64_hi, 1
  %ib1_hi   = or i64 %ib0_hi, 1
  %k64_i_hi = add i64 %k64_b0_hi, %gr64_hi
  %k64_o_hi = shl i64 %k64_i_hi, 5
  %v1 = shl i64 %ib0_hi, 5
  %v2 = trunc i64 %ib0_hi to i32
  %v3 = shl i64 %ib0_hi, 2
  %v4 = shl i64 %ib0_hi, 1
  %v5 = add i64 %v4, 32
  %v6 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v3
  %v7 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v5
  %v8 = load i32, ptr addrspace(1) %v6, align 2
  %v9 = load i16, ptr addrspace(1) %v7, align 2
  %v10 = zext i16 %v9 to i32
  %v11 = icmp uge i32 %v2, 4
  %v12 = select i1 %v11, i32 %dsch_hi, i32 %dscl_hi
  %v13 = and i32 %v2, 2
  %v14 = shl i32 %v13, 3
  %v15 = lshr i32 %v12, %v14
  %v16 = and i32 %v2, 1
  %v17 = mul i32 %v16, 6
  %v18 = lshr i32 %v15, %v17
  %v19 = and i32 %v18, 7
  %v20 = shl i32 %v19, 1
  %v21 = or i32 %v20, 1
  %v22 = lshr i32 %v18, 3
  %v23 = and i32 %v22, 7
  %v24 = shl i32 %v23, 1
  %v25 = or i32 %v24, 1
  %v26 = and i32 %v8, 255
  %v27 = and i32 %v10, 7
  %v28 = shl i32 %v27, 8
  %v29 = or i32 %v26, %v28
  %v30 = and i32 %v10, 8
  %v31 = icmp ne i32 %v30, 0
  %v32 = lshr i32 %v8, 8
  %v33 = and i32 %v32, 255
  %v34 = and i32 %v10, 112
  %v35 = shl i32 %v34, 4
  %v36 = or i32 %v33, %v35
  %v37 = and i32 %v10, 128
  %v38 = icmp ne i32 %v37, 0
  %v39 = lshr i32 %v8, 16
  %v40 = and i32 %v39, 255
  %v41 = and i32 %v10, 1792
  %v42 = or i32 %v40, %v41
  %v43 = and i32 %v10, 2048
  %v44 = icmp ne i32 %v43, 0
  %v45 = lshr i32 %v8, 24
  %v46 = lshr i32 %v10, 4
  %v47 = and i32 %v46, 1792
  %v48 = or i32 %v45, %v47
  %v49 = and i32 %v10, 32768
  %v50 = icmp ne i32 %v49, 0
  %v51 = zext i32 %v29 to i64
  %v52 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v51
  %v53 = load <2 x i32>, ptr addrspace(1) %v52, align 8
  %v54 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v53, i1 %v31)
  %v55 = zext i32 %v36 to i64
  %v56 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v55
  %v57 = load <2 x i32>, ptr addrspace(1) %v56, align 8
  %v58 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v57, i1 %v38)
  %v59 = zext i32 %v42 to i64
  %v60 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v59
  %v61 = load <2 x i32>, ptr addrspace(1) %v60, align 8
  %v62 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v61, i1 %v44)
  %v63 = zext i32 %v48 to i64
  %v64 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v63
  %v65 = load <2 x i32>, ptr addrspace(1) %v64, align 8
  %v66 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v65, i1 %v50)
  %v67 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v54, <2 x i32> %v58)
  %v68 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v62, <2 x i32> %v66)
  %v69 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %v1
  %v70 = getelementptr inbounds i8, ptr addrspace(1) %v69, i64 16
  %v71 = load <4 x i32>, ptr addrspace(1) %v69, align 16
  %v72 = load <4 x i32>, ptr addrspace(1) %v70, align 16
  %v73 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v71, i1 true, <4 x i32> %v67, <8 x i32> zeroinitializer, i1 false)
  %v74 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v72, i1 true, <4 x i32> %v68, <8 x i32> zeroinitializer, i1 false)
  %v75 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v73, i32 %v21)
  %v76 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v75, <8 x i32> %v74, i32 %v25)
  %v77 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %v1
  %v78 = getelementptr inbounds i8, ptr addrspace(1) %v77, i64 16
  %v79 = load <4 x i32>, ptr addrspace(1) %v77, align 16
  %v80 = load <4 x i32>, ptr addrspace(1) %v78, align 16
  %v81 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v79, i1 true, <4 x i32> %v67, <8 x i32> zeroinitializer, i1 false)
  %v82 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v80, i1 true, <4 x i32> %v68, <8 x i32> zeroinitializer, i1 false)
  %v83 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v81, i32 %v21)
  %v84 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v83, <8 x i32> %v82, i32 %v25)
  %v85 = shl i64 %ib1_hi, 5
  %v86 = trunc i64 %ib1_hi to i32
  %v87 = shl i64 %ib1_hi, 2
  %v88 = shl i64 %ib1_hi, 1
  %v89 = add i64 %v88, 32
  %v90 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v87
  %v91 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v89
  %v92 = load i32, ptr addrspace(1) %v90, align 2
  %v93 = load i16, ptr addrspace(1) %v91, align 2
  %v94 = zext i16 %v93 to i32
  %v95 = icmp uge i32 %v86, 4
  %v96 = select i1 %v95, i32 %dsch_hi, i32 %dscl_hi
  %v97 = and i32 %v86, 2
  %v98 = shl i32 %v97, 3
  %v99 = lshr i32 %v96, %v98
  %v100 = and i32 %v86, 1
  %v101 = mul i32 %v100, 6
  %v102 = lshr i32 %v99, %v101
  %v103 = and i32 %v102, 7
  %v104 = shl i32 %v103, 1
  %v105 = or i32 %v104, 1
  %v106 = lshr i32 %v102, 3
  %v107 = and i32 %v106, 7
  %v108 = shl i32 %v107, 1
  %v109 = or i32 %v108, 1
  %v110 = and i32 %v92, 255
  %v111 = and i32 %v94, 7
  %v112 = shl i32 %v111, 8
  %v113 = or i32 %v110, %v112
  %v114 = and i32 %v94, 8
  %v115 = icmp ne i32 %v114, 0
  %v116 = lshr i32 %v92, 8
  %v117 = and i32 %v116, 255
  %v118 = and i32 %v94, 112
  %v119 = shl i32 %v118, 4
  %v120 = or i32 %v117, %v119
  %v121 = and i32 %v94, 128
  %v122 = icmp ne i32 %v121, 0
  %v123 = lshr i32 %v92, 16
  %v124 = and i32 %v123, 255
  %v125 = and i32 %v94, 1792
  %v126 = or i32 %v124, %v125
  %v127 = and i32 %v94, 2048
  %v128 = icmp ne i32 %v127, 0
  %v129 = lshr i32 %v92, 24
  %v130 = lshr i32 %v94, 4
  %v131 = and i32 %v130, 1792
  %v132 = or i32 %v129, %v131
  %v133 = and i32 %v94, 32768
  %v134 = icmp ne i32 %v133, 0
  %v135 = zext i32 %v113 to i64
  %v136 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v135
  %v137 = load <2 x i32>, ptr addrspace(1) %v136, align 8
  %v138 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v137, i1 %v115)
  %v139 = zext i32 %v120 to i64
  %v140 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v139
  %v141 = load <2 x i32>, ptr addrspace(1) %v140, align 8
  %v142 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v141, i1 %v122)
  %v143 = zext i32 %v126 to i64
  %v144 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v143
  %v145 = load <2 x i32>, ptr addrspace(1) %v144, align 8
  %v146 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v145, i1 %v128)
  %v147 = zext i32 %v132 to i64
  %v148 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v147
  %v149 = load <2 x i32>, ptr addrspace(1) %v148, align 8
  %v150 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v149, i1 %v134)
  %v151 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v138, <2 x i32> %v142)
  %v152 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v146, <2 x i32> %v150)
  %v153 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %v85
  %v154 = getelementptr inbounds i8, ptr addrspace(1) %v153, i64 16
  %v155 = load <4 x i32>, ptr addrspace(1) %v153, align 16
  %v156 = load <4 x i32>, ptr addrspace(1) %v154, align 16
  %v157 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v155, i1 true, <4 x i32> %v151, <8 x i32> zeroinitializer, i1 false)
  %v158 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v156, i1 true, <4 x i32> %v152, <8 x i32> zeroinitializer, i1 false)
  %v159 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v76, <8 x i32> %v157, i32 %v105)
  %v160 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v159, <8 x i32> %v158, i32 %v109)
  %v161 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %v85
  %v162 = getelementptr inbounds i8, ptr addrspace(1) %v161, i64 16
  %v163 = load <4 x i32>, ptr addrspace(1) %v161, align 16
  %v164 = load <4 x i32>, ptr addrspace(1) %v162, align 16
  %v165 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v163, i1 true, <4 x i32> %v151, <8 x i32> zeroinitializer, i1 false)
  %v166 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v164, i1 true, <4 x i32> %v152, <8 x i32> zeroinitializer, i1 false)
  %v167 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v84, <8 x i32> %v165, i32 %v105)
  %v168 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v167, <8 x i32> %v166, i32 %v109)
  %v169 = add i64 %k64_o_hi, %b0_64
  %v170 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v169
  %v171 = load float, ptr addrspace(1) %v170, align 4
  %v172 = bitcast float %v171 to i32
  %v173 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v172)
  %v174 = bitcast i32 %v173 to float
  %v175 = extractelement <8 x i32> %v160, i32 0
  %v176 = sitofp i32 %v175 to float
  %v177 = fmul float %v174, %dd_hi
  %v178 = extractelement <8 x float> %sg0_hi, i32 0
  %v179 = call float @llvm.fma.f32(float %v177, float %v176, float %v178)
  %v180 = insertelement <8 x float> %sg0_hi, float %v179, i32 0
  %v181 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v172)
  %v182 = bitcast i32 %v181 to float
  %v183 = extractelement <8 x i32> %v160, i32 1
  %v184 = sitofp i32 %v183 to float
  %v185 = fmul float %v182, %dd_hi
  %v186 = extractelement <8 x float> %v180, i32 1
  %v187 = call float @llvm.fma.f32(float %v185, float %v184, float %v186)
  %v188 = insertelement <8 x float> %v180, float %v187, i32 1
  %v189 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v172)
  %v190 = bitcast i32 %v189 to float
  %v191 = extractelement <8 x i32> %v160, i32 2
  %v192 = sitofp i32 %v191 to float
  %v193 = fmul float %v190, %dd_hi
  %v194 = extractelement <8 x float> %v188, i32 2
  %v195 = call float @llvm.fma.f32(float %v193, float %v192, float %v194)
  %v196 = insertelement <8 x float> %v188, float %v195, i32 2
  %v197 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v172)
  %v198 = bitcast i32 %v197 to float
  %v199 = extractelement <8 x i32> %v160, i32 3
  %v200 = sitofp i32 %v199 to float
  %v201 = fmul float %v198, %dd_hi
  %v202 = extractelement <8 x float> %v196, i32 3
  %v203 = call float @llvm.fma.f32(float %v201, float %v200, float %v202)
  %v204 = insertelement <8 x float> %v196, float %v203, i32 3
  %v205 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v172)
  %v206 = bitcast i32 %v205 to float
  %v207 = extractelement <8 x i32> %v160, i32 4
  %v208 = sitofp i32 %v207 to float
  %v209 = fmul float %v206, %dd_hi
  %v210 = extractelement <8 x float> %v204, i32 4
  %v211 = call float @llvm.fma.f32(float %v209, float %v208, float %v210)
  %v212 = insertelement <8 x float> %v204, float %v211, i32 4
  %v213 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v172)
  %v214 = bitcast i32 %v213 to float
  %v215 = extractelement <8 x i32> %v160, i32 5
  %v216 = sitofp i32 %v215 to float
  %v217 = fmul float %v214, %dd_hi
  %v218 = extractelement <8 x float> %v212, i32 5
  %v219 = call float @llvm.fma.f32(float %v217, float %v216, float %v218)
  %v220 = insertelement <8 x float> %v212, float %v219, i32 5
  %v221 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v172)
  %v222 = bitcast i32 %v221 to float
  %v223 = extractelement <8 x i32> %v160, i32 6
  %v224 = sitofp i32 %v223 to float
  %v225 = fmul float %v222, %dd_hi
  %v226 = extractelement <8 x float> %v220, i32 6
  %v227 = call float @llvm.fma.f32(float %v225, float %v224, float %v226)
  %v228 = insertelement <8 x float> %v220, float %v227, i32 6
  %v229 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v172)
  %v230 = bitcast i32 %v229 to float
  %v231 = extractelement <8 x i32> %v160, i32 7
  %v232 = sitofp i32 %v231 to float
  %v233 = fmul float %v230, %dd_hi
  %v234 = extractelement <8 x float> %v228, i32 7
  %v235 = call float @llvm.fma.f32(float %v233, float %v232, float %v234)
  %v236 = insertelement <8 x float> %v228, float %v235, i32 7
  %sg0_hi_n = bitcast <8 x float> %v236 to <8 x float>
  %v237 = add i64 %k64_o_hi, %b1_64
  %v238 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v237
  %v239 = load float, ptr addrspace(1) %v238, align 4
  %v240 = bitcast float %v239 to i32
  %v241 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v240)
  %v242 = bitcast i32 %v241 to float
  %v243 = extractelement <8 x i32> %v168, i32 0
  %v244 = sitofp i32 %v243 to float
  %v245 = fmul float %v242, %dd_hi
  %v246 = extractelement <8 x float> %sg1_hi, i32 0
  %v247 = call float @llvm.fma.f32(float %v245, float %v244, float %v246)
  %v248 = insertelement <8 x float> %sg1_hi, float %v247, i32 0
  %v249 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v240)
  %v250 = bitcast i32 %v249 to float
  %v251 = extractelement <8 x i32> %v168, i32 1
  %v252 = sitofp i32 %v251 to float
  %v253 = fmul float %v250, %dd_hi
  %v254 = extractelement <8 x float> %v248, i32 1
  %v255 = call float @llvm.fma.f32(float %v253, float %v252, float %v254)
  %v256 = insertelement <8 x float> %v248, float %v255, i32 1
  %v257 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v240)
  %v258 = bitcast i32 %v257 to float
  %v259 = extractelement <8 x i32> %v168, i32 2
  %v260 = sitofp i32 %v259 to float
  %v261 = fmul float %v258, %dd_hi
  %v262 = extractelement <8 x float> %v256, i32 2
  %v263 = call float @llvm.fma.f32(float %v261, float %v260, float %v262)
  %v264 = insertelement <8 x float> %v256, float %v263, i32 2
  %v265 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v240)
  %v266 = bitcast i32 %v265 to float
  %v267 = extractelement <8 x i32> %v168, i32 3
  %v268 = sitofp i32 %v267 to float
  %v269 = fmul float %v266, %dd_hi
  %v270 = extractelement <8 x float> %v264, i32 3
  %v271 = call float @llvm.fma.f32(float %v269, float %v268, float %v270)
  %v272 = insertelement <8 x float> %v264, float %v271, i32 3
  %v273 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v240)
  %v274 = bitcast i32 %v273 to float
  %v275 = extractelement <8 x i32> %v168, i32 4
  %v276 = sitofp i32 %v275 to float
  %v277 = fmul float %v274, %dd_hi
  %v278 = extractelement <8 x float> %v272, i32 4
  %v279 = call float @llvm.fma.f32(float %v277, float %v276, float %v278)
  %v280 = insertelement <8 x float> %v272, float %v279, i32 4
  %v281 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v240)
  %v282 = bitcast i32 %v281 to float
  %v283 = extractelement <8 x i32> %v168, i32 5
  %v284 = sitofp i32 %v283 to float
  %v285 = fmul float %v282, %dd_hi
  %v286 = extractelement <8 x float> %v280, i32 5
  %v287 = call float @llvm.fma.f32(float %v285, float %v284, float %v286)
  %v288 = insertelement <8 x float> %v280, float %v287, i32 5
  %v289 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v240)
  %v290 = bitcast i32 %v289 to float
  %v291 = extractelement <8 x i32> %v168, i32 6
  %v292 = sitofp i32 %v291 to float
  %v293 = fmul float %v290, %dd_hi
  %v294 = extractelement <8 x float> %v288, i32 6
  %v295 = call float @llvm.fma.f32(float %v293, float %v292, float %v294)
  %v296 = insertelement <8 x float> %v288, float %v295, i32 6
  %v297 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v240)
  %v298 = bitcast i32 %v297 to float
  %v299 = extractelement <8 x i32> %v168, i32 7
  %v300 = sitofp i32 %v299 to float
  %v301 = fmul float %v298, %dd_hi
  %v302 = extractelement <8 x float> %v296, i32 7
  %v303 = call float @llvm.fma.f32(float %v301, float %v300, float %v302)
  %v304 = insertelement <8 x float> %v296, float %v303, i32 7
  %sg1_hi_n = bitcast <8 x float> %v304 to <8 x float>
  %gr_hi_n = add i32 %gr_hi, 1
  %gr_hi_c = icmp ult i32 %gr_hi_n, 4
  br i1 %gr_hi_c, label %gloop_hi, label %bloop_hi_end

bloop_hi_end:
  %fa0_hi_e = phi <8 x float> [ %sg0_hi_n, %gloop_hi ]
  %fa1_hi_e = phi <8 x float> [ %sg1_hi_n, %gloop_hi ]
  %bi_hi_n = add i32 %bi_hi, 1
  br label %bloop_hi

store_hi:
  br i1 %row_ok, label %do_st_hi, label %exit
do_st_hi:
  %ob0_0_hi = add i32 %half, 0
  %ok0_0_hi = icmp ult i32 %ob0_0_hi, %B
  br i1 %ok0_0_hi, label %st0_0_hi, label %nx0_0_hi
st0_0_hi:
  %v305 = extractelement <8 x float> %fa0_hi, i32 0
  %v306 = zext i32 %ob0_0_hi to i64
  %v307 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v306
  %v308 = load float, ptr addrspace(1) %v307, align 4
  %v309 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v306
  %v310 = load i32, ptr addrspace(1) %v309, align 4
  %v311 = zext i32 %v310 to i64
  %v312 = mul i64 %v311, %M64
  %v313 = add i64 %v312, %row64
  %v314 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v313
  %v315 = fmul float %v305, %v308
  %_at0_0_hi = atomicrmw fadd ptr addrspace(1) %v314, float %v315 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_0_hi
nx0_0_hi:
  %ob0_1_hi = add i32 %half, 2
  %ok0_1_hi = icmp ult i32 %ob0_1_hi, %B
  br i1 %ok0_1_hi, label %st0_1_hi, label %nx0_1_hi
st0_1_hi:
  %v316 = extractelement <8 x float> %fa0_hi, i32 1
  %v317 = zext i32 %ob0_1_hi to i64
  %v318 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v317
  %v319 = load float, ptr addrspace(1) %v318, align 4
  %v320 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v317
  %v321 = load i32, ptr addrspace(1) %v320, align 4
  %v322 = zext i32 %v321 to i64
  %v323 = mul i64 %v322, %M64
  %v324 = add i64 %v323, %row64
  %v325 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v324
  %v326 = fmul float %v316, %v319
  %_at0_1_hi = atomicrmw fadd ptr addrspace(1) %v325, float %v326 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_1_hi
nx0_1_hi:
  %ob0_2_hi = add i32 %half, 4
  %ok0_2_hi = icmp ult i32 %ob0_2_hi, %B
  br i1 %ok0_2_hi, label %st0_2_hi, label %nx0_2_hi
st0_2_hi:
  %v327 = extractelement <8 x float> %fa0_hi, i32 2
  %v328 = zext i32 %ob0_2_hi to i64
  %v329 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v328
  %v330 = load float, ptr addrspace(1) %v329, align 4
  %v331 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v328
  %v332 = load i32, ptr addrspace(1) %v331, align 4
  %v333 = zext i32 %v332 to i64
  %v334 = mul i64 %v333, %M64
  %v335 = add i64 %v334, %row64
  %v336 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v335
  %v337 = fmul float %v327, %v330
  %_at0_2_hi = atomicrmw fadd ptr addrspace(1) %v336, float %v337 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_2_hi
nx0_2_hi:
  %ob0_3_hi = add i32 %half, 6
  %ok0_3_hi = icmp ult i32 %ob0_3_hi, %B
  br i1 %ok0_3_hi, label %st0_3_hi, label %nx0_3_hi
st0_3_hi:
  %v338 = extractelement <8 x float> %fa0_hi, i32 3
  %v339 = zext i32 %ob0_3_hi to i64
  %v340 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v339
  %v341 = load float, ptr addrspace(1) %v340, align 4
  %v342 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v339
  %v343 = load i32, ptr addrspace(1) %v342, align 4
  %v344 = zext i32 %v343 to i64
  %v345 = mul i64 %v344, %M64
  %v346 = add i64 %v345, %row64
  %v347 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v346
  %v348 = fmul float %v338, %v341
  %_at0_3_hi = atomicrmw fadd ptr addrspace(1) %v347, float %v348 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_3_hi
nx0_3_hi:
  %ob0_4_hi = add i32 %half, 8
  %ok0_4_hi = icmp ult i32 %ob0_4_hi, %B
  br i1 %ok0_4_hi, label %st0_4_hi, label %nx0_4_hi
st0_4_hi:
  %v349 = extractelement <8 x float> %fa0_hi, i32 4
  %v350 = zext i32 %ob0_4_hi to i64
  %v351 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v350
  %v352 = load float, ptr addrspace(1) %v351, align 4
  %v353 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v350
  %v354 = load i32, ptr addrspace(1) %v353, align 4
  %v355 = zext i32 %v354 to i64
  %v356 = mul i64 %v355, %M64
  %v357 = add i64 %v356, %row64
  %v358 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v357
  %v359 = fmul float %v349, %v352
  %_at0_4_hi = atomicrmw fadd ptr addrspace(1) %v358, float %v359 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_4_hi
nx0_4_hi:
  %ob0_5_hi = add i32 %half, 10
  %ok0_5_hi = icmp ult i32 %ob0_5_hi, %B
  br i1 %ok0_5_hi, label %st0_5_hi, label %nx0_5_hi
st0_5_hi:
  %v360 = extractelement <8 x float> %fa0_hi, i32 5
  %v361 = zext i32 %ob0_5_hi to i64
  %v362 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v361
  %v363 = load float, ptr addrspace(1) %v362, align 4
  %v364 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v361
  %v365 = load i32, ptr addrspace(1) %v364, align 4
  %v366 = zext i32 %v365 to i64
  %v367 = mul i64 %v366, %M64
  %v368 = add i64 %v367, %row64
  %v369 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v368
  %v370 = fmul float %v360, %v363
  %_at0_5_hi = atomicrmw fadd ptr addrspace(1) %v369, float %v370 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_5_hi
nx0_5_hi:
  %ob0_6_hi = add i32 %half, 12
  %ok0_6_hi = icmp ult i32 %ob0_6_hi, %B
  br i1 %ok0_6_hi, label %st0_6_hi, label %nx0_6_hi
st0_6_hi:
  %v371 = extractelement <8 x float> %fa0_hi, i32 6
  %v372 = zext i32 %ob0_6_hi to i64
  %v373 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v372
  %v374 = load float, ptr addrspace(1) %v373, align 4
  %v375 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v372
  %v376 = load i32, ptr addrspace(1) %v375, align 4
  %v377 = zext i32 %v376 to i64
  %v378 = mul i64 %v377, %M64
  %v379 = add i64 %v378, %row64
  %v380 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v379
  %v381 = fmul float %v371, %v374
  %_at0_6_hi = atomicrmw fadd ptr addrspace(1) %v380, float %v381 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_6_hi
nx0_6_hi:
  %ob0_7_hi = add i32 %half, 14
  %ok0_7_hi = icmp ult i32 %ob0_7_hi, %B
  br i1 %ok0_7_hi, label %st0_7_hi, label %nx0_7_hi
st0_7_hi:
  %v382 = extractelement <8 x float> %fa0_hi, i32 7
  %v383 = zext i32 %ob0_7_hi to i64
  %v384 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v383
  %v385 = load float, ptr addrspace(1) %v384, align 4
  %v386 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v383
  %v387 = load i32, ptr addrspace(1) %v386, align 4
  %v388 = zext i32 %v387 to i64
  %v389 = mul i64 %v388, %M64
  %v390 = add i64 %v389, %row64
  %v391 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v390
  %v392 = fmul float %v382, %v385
  %_at0_7_hi = atomicrmw fadd ptr addrspace(1) %v391, float %v392 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_7_hi
nx0_7_hi:
  %ob1_0_hi = add i32 %half, 16
  %ok1_0_hi = icmp ult i32 %ob1_0_hi, %B
  br i1 %ok1_0_hi, label %st1_0_hi, label %nx1_0_hi
st1_0_hi:
  %v393 = extractelement <8 x float> %fa1_hi, i32 0
  %v394 = zext i32 %ob1_0_hi to i64
  %v395 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v394
  %v396 = load float, ptr addrspace(1) %v395, align 4
  %v397 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v394
  %v398 = load i32, ptr addrspace(1) %v397, align 4
  %v399 = zext i32 %v398 to i64
  %v400 = mul i64 %v399, %M64
  %v401 = add i64 %v400, %row64
  %v402 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v401
  %v403 = fmul float %v393, %v396
  %_at1_0_hi = atomicrmw fadd ptr addrspace(1) %v402, float %v403 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_0_hi
nx1_0_hi:
  %ob1_1_hi = add i32 %half, 18
  %ok1_1_hi = icmp ult i32 %ob1_1_hi, %B
  br i1 %ok1_1_hi, label %st1_1_hi, label %nx1_1_hi
st1_1_hi:
  %v404 = extractelement <8 x float> %fa1_hi, i32 1
  %v405 = zext i32 %ob1_1_hi to i64
  %v406 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v405
  %v407 = load float, ptr addrspace(1) %v406, align 4
  %v408 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v405
  %v409 = load i32, ptr addrspace(1) %v408, align 4
  %v410 = zext i32 %v409 to i64
  %v411 = mul i64 %v410, %M64
  %v412 = add i64 %v411, %row64
  %v413 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v412
  %v414 = fmul float %v404, %v407
  %_at1_1_hi = atomicrmw fadd ptr addrspace(1) %v413, float %v414 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_1_hi
nx1_1_hi:
  %ob1_2_hi = add i32 %half, 20
  %ok1_2_hi = icmp ult i32 %ob1_2_hi, %B
  br i1 %ok1_2_hi, label %st1_2_hi, label %nx1_2_hi
st1_2_hi:
  %v415 = extractelement <8 x float> %fa1_hi, i32 2
  %v416 = zext i32 %ob1_2_hi to i64
  %v417 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v416
  %v418 = load float, ptr addrspace(1) %v417, align 4
  %v419 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v416
  %v420 = load i32, ptr addrspace(1) %v419, align 4
  %v421 = zext i32 %v420 to i64
  %v422 = mul i64 %v421, %M64
  %v423 = add i64 %v422, %row64
  %v424 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v423
  %v425 = fmul float %v415, %v418
  %_at1_2_hi = atomicrmw fadd ptr addrspace(1) %v424, float %v425 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_2_hi
nx1_2_hi:
  %ob1_3_hi = add i32 %half, 22
  %ok1_3_hi = icmp ult i32 %ob1_3_hi, %B
  br i1 %ok1_3_hi, label %st1_3_hi, label %nx1_3_hi
st1_3_hi:
  %v426 = extractelement <8 x float> %fa1_hi, i32 3
  %v427 = zext i32 %ob1_3_hi to i64
  %v428 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v427
  %v429 = load float, ptr addrspace(1) %v428, align 4
  %v430 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v427
  %v431 = load i32, ptr addrspace(1) %v430, align 4
  %v432 = zext i32 %v431 to i64
  %v433 = mul i64 %v432, %M64
  %v434 = add i64 %v433, %row64
  %v435 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v434
  %v436 = fmul float %v426, %v429
  %_at1_3_hi = atomicrmw fadd ptr addrspace(1) %v435, float %v436 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_3_hi
nx1_3_hi:
  %ob1_4_hi = add i32 %half, 24
  %ok1_4_hi = icmp ult i32 %ob1_4_hi, %B
  br i1 %ok1_4_hi, label %st1_4_hi, label %nx1_4_hi
st1_4_hi:
  %v437 = extractelement <8 x float> %fa1_hi, i32 4
  %v438 = zext i32 %ob1_4_hi to i64
  %v439 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v438
  %v440 = load float, ptr addrspace(1) %v439, align 4
  %v441 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v438
  %v442 = load i32, ptr addrspace(1) %v441, align 4
  %v443 = zext i32 %v442 to i64
  %v444 = mul i64 %v443, %M64
  %v445 = add i64 %v444, %row64
  %v446 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v445
  %v447 = fmul float %v437, %v440
  %_at1_4_hi = atomicrmw fadd ptr addrspace(1) %v446, float %v447 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_4_hi
nx1_4_hi:
  %ob1_5_hi = add i32 %half, 26
  %ok1_5_hi = icmp ult i32 %ob1_5_hi, %B
  br i1 %ok1_5_hi, label %st1_5_hi, label %nx1_5_hi
st1_5_hi:
  %v448 = extractelement <8 x float> %fa1_hi, i32 5
  %v449 = zext i32 %ob1_5_hi to i64
  %v450 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v449
  %v451 = load float, ptr addrspace(1) %v450, align 4
  %v452 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v449
  %v453 = load i32, ptr addrspace(1) %v452, align 4
  %v454 = zext i32 %v453 to i64
  %v455 = mul i64 %v454, %M64
  %v456 = add i64 %v455, %row64
  %v457 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v456
  %v458 = fmul float %v448, %v451
  %_at1_5_hi = atomicrmw fadd ptr addrspace(1) %v457, float %v458 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_5_hi
nx1_5_hi:
  %ob1_6_hi = add i32 %half, 28
  %ok1_6_hi = icmp ult i32 %ob1_6_hi, %B
  br i1 %ok1_6_hi, label %st1_6_hi, label %nx1_6_hi
st1_6_hi:
  %v459 = extractelement <8 x float> %fa1_hi, i32 6
  %v460 = zext i32 %ob1_6_hi to i64
  %v461 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v460
  %v462 = load float, ptr addrspace(1) %v461, align 4
  %v463 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v460
  %v464 = load i32, ptr addrspace(1) %v463, align 4
  %v465 = zext i32 %v464 to i64
  %v466 = mul i64 %v465, %M64
  %v467 = add i64 %v466, %row64
  %v468 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v467
  %v469 = fmul float %v459, %v462
  %_at1_6_hi = atomicrmw fadd ptr addrspace(1) %v468, float %v469 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_6_hi
nx1_6_hi:
  %ob1_7_hi = add i32 %half, 30
  %ok1_7_hi = icmp ult i32 %ob1_7_hi, %B
  br i1 %ok1_7_hi, label %st1_7_hi, label %nx1_7_hi
st1_7_hi:
  %v470 = extractelement <8 x float> %fa1_hi, i32 7
  %v471 = zext i32 %ob1_7_hi to i64
  %v472 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v471
  %v473 = load float, ptr addrspace(1) %v472, align 4
  %v474 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v471
  %v475 = load i32, ptr addrspace(1) %v474, align 4
  %v476 = zext i32 %v475 to i64
  %v477 = mul i64 %v476, %M64
  %v478 = add i64 %v477, %row64
  %v479 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v478
  %v480 = fmul float %v470, %v473
  %_at1_7_hi = atomicrmw fadd ptr addrspace(1) %v479, float %v480 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_7_hi
nx1_7_hi:
  br label %exit

bloop_lo:
  %bi_lo = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %fa0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %fa0_lo_e, %bloop_lo_end ]
  %cbi_lo = icmp ult i32 %bi_lo, %nb
  br i1 %cbi_lo, label %bbody_lo, label %store_lo

bbody_lo:
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 56
  %blkd_lo = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %pdsc_lo = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 48
  %dscv_lo = load <2 x i32>, ptr addrspace(1) %pdsc_lo, align 2
  %dscl_lo = extractelement <2 x i32> %dscv_lo, i32 0
  %dsch_lo = extractelement <2 x i32> %dscv_lo, i32 1
  %dd_lo   = call float @w12_iq1m_d(i32 %dscl_lo, i32 %dsch_lo)
  %k64_b0_lo = shl i64 %bi64_lo, 2
  br label %gloop_lo

gloop_lo:
  %gr_lo = phi i32 [ 0, %bbody_lo ], [ %gr_lo_n, %gloop_lo ]
  %sg0_lo = phi <8 x float> [ %fa0_lo, %bbody_lo ], [ %sg0_lo_n, %gloop_lo ]
  %gr64_lo  = zext i32 %gr_lo to i64
  %ib0_lo   = shl i64 %gr64_lo, 1
  %ib1_lo   = or i64 %ib0_lo, 1
  %k64_i_lo = add i64 %k64_b0_lo, %gr64_lo
  %k64_o_lo = shl i64 %k64_i_lo, 5
  %v481 = shl i64 %ib0_lo, 5
  %v482 = trunc i64 %ib0_lo to i32
  %v483 = shl i64 %ib0_lo, 2
  %v484 = shl i64 %ib0_lo, 1
  %v485 = add i64 %v484, 32
  %v486 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v483
  %v487 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v485
  %v488 = load i32, ptr addrspace(1) %v486, align 2
  %v489 = load i16, ptr addrspace(1) %v487, align 2
  %v490 = zext i16 %v489 to i32
  %v491 = icmp uge i32 %v482, 4
  %v492 = select i1 %v491, i32 %dsch_lo, i32 %dscl_lo
  %v493 = and i32 %v482, 2
  %v494 = shl i32 %v493, 3
  %v495 = lshr i32 %v492, %v494
  %v496 = and i32 %v482, 1
  %v497 = mul i32 %v496, 6
  %v498 = lshr i32 %v495, %v497
  %v499 = and i32 %v498, 7
  %v500 = shl i32 %v499, 1
  %v501 = or i32 %v500, 1
  %v502 = lshr i32 %v498, 3
  %v503 = and i32 %v502, 7
  %v504 = shl i32 %v503, 1
  %v505 = or i32 %v504, 1
  %v506 = and i32 %v488, 255
  %v507 = and i32 %v490, 7
  %v508 = shl i32 %v507, 8
  %v509 = or i32 %v506, %v508
  %v510 = and i32 %v490, 8
  %v511 = icmp ne i32 %v510, 0
  %v512 = lshr i32 %v488, 8
  %v513 = and i32 %v512, 255
  %v514 = and i32 %v490, 112
  %v515 = shl i32 %v514, 4
  %v516 = or i32 %v513, %v515
  %v517 = and i32 %v490, 128
  %v518 = icmp ne i32 %v517, 0
  %v519 = lshr i32 %v488, 16
  %v520 = and i32 %v519, 255
  %v521 = and i32 %v490, 1792
  %v522 = or i32 %v520, %v521
  %v523 = and i32 %v490, 2048
  %v524 = icmp ne i32 %v523, 0
  %v525 = lshr i32 %v488, 24
  %v526 = lshr i32 %v490, 4
  %v527 = and i32 %v526, 1792
  %v528 = or i32 %v525, %v527
  %v529 = and i32 %v490, 32768
  %v530 = icmp ne i32 %v529, 0
  %v531 = zext i32 %v509 to i64
  %v532 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v531
  %v533 = load <2 x i32>, ptr addrspace(1) %v532, align 8
  %v534 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v533, i1 %v511)
  %v535 = zext i32 %v516 to i64
  %v536 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v535
  %v537 = load <2 x i32>, ptr addrspace(1) %v536, align 8
  %v538 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v537, i1 %v518)
  %v539 = zext i32 %v522 to i64
  %v540 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v539
  %v541 = load <2 x i32>, ptr addrspace(1) %v540, align 8
  %v542 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v541, i1 %v524)
  %v543 = zext i32 %v528 to i64
  %v544 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v543
  %v545 = load <2 x i32>, ptr addrspace(1) %v544, align 8
  %v546 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v545, i1 %v530)
  %v547 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v534, <2 x i32> %v538)
  %v548 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v542, <2 x i32> %v546)
  %v549 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %v481
  %v550 = getelementptr inbounds i8, ptr addrspace(1) %v549, i64 16
  %v551 = load <4 x i32>, ptr addrspace(1) %v549, align 16
  %v552 = load <4 x i32>, ptr addrspace(1) %v550, align 16
  %v553 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v551, i1 true, <4 x i32> %v547, <8 x i32> zeroinitializer, i1 false)
  %v554 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v552, i1 true, <4 x i32> %v548, <8 x i32> zeroinitializer, i1 false)
  %v555 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v553, i32 %v501)
  %v556 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v555, <8 x i32> %v554, i32 %v505)
  %v557 = shl i64 %ib1_lo, 5
  %v558 = trunc i64 %ib1_lo to i32
  %v559 = shl i64 %ib1_lo, 2
  %v560 = shl i64 %ib1_lo, 1
  %v561 = add i64 %v560, 32
  %v562 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v559
  %v563 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v561
  %v564 = load i32, ptr addrspace(1) %v562, align 2
  %v565 = load i16, ptr addrspace(1) %v563, align 2
  %v566 = zext i16 %v565 to i32
  %v567 = icmp uge i32 %v558, 4
  %v568 = select i1 %v567, i32 %dsch_lo, i32 %dscl_lo
  %v569 = and i32 %v558, 2
  %v570 = shl i32 %v569, 3
  %v571 = lshr i32 %v568, %v570
  %v572 = and i32 %v558, 1
  %v573 = mul i32 %v572, 6
  %v574 = lshr i32 %v571, %v573
  %v575 = and i32 %v574, 7
  %v576 = shl i32 %v575, 1
  %v577 = or i32 %v576, 1
  %v578 = lshr i32 %v574, 3
  %v579 = and i32 %v578, 7
  %v580 = shl i32 %v579, 1
  %v581 = or i32 %v580, 1
  %v582 = and i32 %v564, 255
  %v583 = and i32 %v566, 7
  %v584 = shl i32 %v583, 8
  %v585 = or i32 %v582, %v584
  %v586 = and i32 %v566, 8
  %v587 = icmp ne i32 %v586, 0
  %v588 = lshr i32 %v564, 8
  %v589 = and i32 %v588, 255
  %v590 = and i32 %v566, 112
  %v591 = shl i32 %v590, 4
  %v592 = or i32 %v589, %v591
  %v593 = and i32 %v566, 128
  %v594 = icmp ne i32 %v593, 0
  %v595 = lshr i32 %v564, 16
  %v596 = and i32 %v595, 255
  %v597 = and i32 %v566, 1792
  %v598 = or i32 %v596, %v597
  %v599 = and i32 %v566, 2048
  %v600 = icmp ne i32 %v599, 0
  %v601 = lshr i32 %v564, 24
  %v602 = lshr i32 %v566, 4
  %v603 = and i32 %v602, 1792
  %v604 = or i32 %v601, %v603
  %v605 = and i32 %v566, 32768
  %v606 = icmp ne i32 %v605, 0
  %v607 = zext i32 %v585 to i64
  %v608 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v607
  %v609 = load <2 x i32>, ptr addrspace(1) %v608, align 8
  %v610 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v609, i1 %v587)
  %v611 = zext i32 %v592 to i64
  %v612 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v611
  %v613 = load <2 x i32>, ptr addrspace(1) %v612, align 8
  %v614 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v613, i1 %v594)
  %v615 = zext i32 %v598 to i64
  %v616 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v615
  %v617 = load <2 x i32>, ptr addrspace(1) %v616, align 8
  %v618 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v617, i1 %v600)
  %v619 = zext i32 %v604 to i64
  %v620 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v619
  %v621 = load <2 x i32>, ptr addrspace(1) %v620, align 8
  %v622 = call <2 x i32> @w12_iq1m_i8_8(<2 x i32> %v621, i1 %v606)
  %v623 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v610, <2 x i32> %v614)
  %v624 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v618, <2 x i32> %v622)
  %v625 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %v557
  %v626 = getelementptr inbounds i8, ptr addrspace(1) %v625, i64 16
  %v627 = load <4 x i32>, ptr addrspace(1) %v625, align 16
  %v628 = load <4 x i32>, ptr addrspace(1) %v626, align 16
  %v629 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v627, i1 true, <4 x i32> %v623, <8 x i32> zeroinitializer, i1 false)
  %v630 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v628, i1 true, <4 x i32> %v624, <8 x i32> zeroinitializer, i1 false)
  %v631 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v556, <8 x i32> %v629, i32 %v577)
  %v632 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v631, <8 x i32> %v630, i32 %v581)
  %v633 = add i64 %k64_o_lo, %b0_64
  %v634 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v633
  %v635 = load float, ptr addrspace(1) %v634, align 4
  %v636 = bitcast float %v635 to i32
  %v637 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v636)
  %v638 = bitcast i32 %v637 to float
  %v639 = extractelement <8 x i32> %v632, i32 0
  %v640 = sitofp i32 %v639 to float
  %v641 = fmul float %v638, %dd_lo
  %v642 = extractelement <8 x float> %sg0_lo, i32 0
  %v643 = call float @llvm.fma.f32(float %v641, float %v640, float %v642)
  %v644 = insertelement <8 x float> %sg0_lo, float %v643, i32 0
  %v645 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v636)
  %v646 = bitcast i32 %v645 to float
  %v647 = extractelement <8 x i32> %v632, i32 1
  %v648 = sitofp i32 %v647 to float
  %v649 = fmul float %v646, %dd_lo
  %v650 = extractelement <8 x float> %v644, i32 1
  %v651 = call float @llvm.fma.f32(float %v649, float %v648, float %v650)
  %v652 = insertelement <8 x float> %v644, float %v651, i32 1
  %v653 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v636)
  %v654 = bitcast i32 %v653 to float
  %v655 = extractelement <8 x i32> %v632, i32 2
  %v656 = sitofp i32 %v655 to float
  %v657 = fmul float %v654, %dd_lo
  %v658 = extractelement <8 x float> %v652, i32 2
  %v659 = call float @llvm.fma.f32(float %v657, float %v656, float %v658)
  %v660 = insertelement <8 x float> %v652, float %v659, i32 2
  %v661 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v636)
  %v662 = bitcast i32 %v661 to float
  %v663 = extractelement <8 x i32> %v632, i32 3
  %v664 = sitofp i32 %v663 to float
  %v665 = fmul float %v662, %dd_lo
  %v666 = extractelement <8 x float> %v660, i32 3
  %v667 = call float @llvm.fma.f32(float %v665, float %v664, float %v666)
  %v668 = insertelement <8 x float> %v660, float %v667, i32 3
  %v669 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v636)
  %v670 = bitcast i32 %v669 to float
  %v671 = extractelement <8 x i32> %v632, i32 4
  %v672 = sitofp i32 %v671 to float
  %v673 = fmul float %v670, %dd_lo
  %v674 = extractelement <8 x float> %v668, i32 4
  %v675 = call float @llvm.fma.f32(float %v673, float %v672, float %v674)
  %v676 = insertelement <8 x float> %v668, float %v675, i32 4
  %v677 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v636)
  %v678 = bitcast i32 %v677 to float
  %v679 = extractelement <8 x i32> %v632, i32 5
  %v680 = sitofp i32 %v679 to float
  %v681 = fmul float %v678, %dd_lo
  %v682 = extractelement <8 x float> %v676, i32 5
  %v683 = call float @llvm.fma.f32(float %v681, float %v680, float %v682)
  %v684 = insertelement <8 x float> %v676, float %v683, i32 5
  %v685 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v636)
  %v686 = bitcast i32 %v685 to float
  %v687 = extractelement <8 x i32> %v632, i32 6
  %v688 = sitofp i32 %v687 to float
  %v689 = fmul float %v686, %dd_lo
  %v690 = extractelement <8 x float> %v684, i32 6
  %v691 = call float @llvm.fma.f32(float %v689, float %v688, float %v690)
  %v692 = insertelement <8 x float> %v684, float %v691, i32 6
  %v693 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v636)
  %v694 = bitcast i32 %v693 to float
  %v695 = extractelement <8 x i32> %v632, i32 7
  %v696 = sitofp i32 %v695 to float
  %v697 = fmul float %v694, %dd_lo
  %v698 = extractelement <8 x float> %v692, i32 7
  %v699 = call float @llvm.fma.f32(float %v697, float %v696, float %v698)
  %v700 = insertelement <8 x float> %v692, float %v699, i32 7
  %sg0_lo_n = bitcast <8 x float> %v700 to <8 x float>
  %gr_lo_n = add i32 %gr_lo, 1
  %gr_lo_c = icmp ult i32 %gr_lo_n, 4
  br i1 %gr_lo_c, label %gloop_lo, label %bloop_lo_end

bloop_lo_end:
  %fa0_lo_e = phi <8 x float> [ %sg0_lo_n, %gloop_lo ]
  %bi_lo_n = add i32 %bi_lo, 1
  br label %bloop_lo

store_lo:
  br i1 %row_ok, label %do_st_lo, label %exit
do_st_lo:
  %ob0_0_lo = add i32 %half, 0
  %ok0_0_lo = icmp ult i32 %ob0_0_lo, %B
  br i1 %ok0_0_lo, label %st0_0_lo, label %nx0_0_lo
st0_0_lo:
  %v701 = extractelement <8 x float> %fa0_lo, i32 0
  %v702 = zext i32 %ob0_0_lo to i64
  %v703 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v702
  %v704 = load float, ptr addrspace(1) %v703, align 4
  %v705 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v702
  %v706 = load i32, ptr addrspace(1) %v705, align 4
  %v707 = zext i32 %v706 to i64
  %v708 = mul i64 %v707, %M64
  %v709 = add i64 %v708, %row64
  %v710 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v709
  %v711 = fmul float %v701, %v704
  %_at0_0_lo = atomicrmw fadd ptr addrspace(1) %v710, float %v711 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_0_lo
nx0_0_lo:
  %ob0_1_lo = add i32 %half, 2
  %ok0_1_lo = icmp ult i32 %ob0_1_lo, %B
  br i1 %ok0_1_lo, label %st0_1_lo, label %nx0_1_lo
st0_1_lo:
  %v712 = extractelement <8 x float> %fa0_lo, i32 1
  %v713 = zext i32 %ob0_1_lo to i64
  %v714 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v713
  %v715 = load float, ptr addrspace(1) %v714, align 4
  %v716 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v713
  %v717 = load i32, ptr addrspace(1) %v716, align 4
  %v718 = zext i32 %v717 to i64
  %v719 = mul i64 %v718, %M64
  %v720 = add i64 %v719, %row64
  %v721 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v720
  %v722 = fmul float %v712, %v715
  %_at0_1_lo = atomicrmw fadd ptr addrspace(1) %v721, float %v722 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_1_lo
nx0_1_lo:
  %ob0_2_lo = add i32 %half, 4
  %ok0_2_lo = icmp ult i32 %ob0_2_lo, %B
  br i1 %ok0_2_lo, label %st0_2_lo, label %nx0_2_lo
st0_2_lo:
  %v723 = extractelement <8 x float> %fa0_lo, i32 2
  %v724 = zext i32 %ob0_2_lo to i64
  %v725 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v724
  %v726 = load float, ptr addrspace(1) %v725, align 4
  %v727 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v724
  %v728 = load i32, ptr addrspace(1) %v727, align 4
  %v729 = zext i32 %v728 to i64
  %v730 = mul i64 %v729, %M64
  %v731 = add i64 %v730, %row64
  %v732 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v731
  %v733 = fmul float %v723, %v726
  %_at0_2_lo = atomicrmw fadd ptr addrspace(1) %v732, float %v733 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_2_lo
nx0_2_lo:
  %ob0_3_lo = add i32 %half, 6
  %ok0_3_lo = icmp ult i32 %ob0_3_lo, %B
  br i1 %ok0_3_lo, label %st0_3_lo, label %nx0_3_lo
st0_3_lo:
  %v734 = extractelement <8 x float> %fa0_lo, i32 3
  %v735 = zext i32 %ob0_3_lo to i64
  %v736 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v735
  %v737 = load float, ptr addrspace(1) %v736, align 4
  %v738 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v735
  %v739 = load i32, ptr addrspace(1) %v738, align 4
  %v740 = zext i32 %v739 to i64
  %v741 = mul i64 %v740, %M64
  %v742 = add i64 %v741, %row64
  %v743 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v742
  %v744 = fmul float %v734, %v737
  %_at0_3_lo = atomicrmw fadd ptr addrspace(1) %v743, float %v744 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_3_lo
nx0_3_lo:
  %ob0_4_lo = add i32 %half, 8
  %ok0_4_lo = icmp ult i32 %ob0_4_lo, %B
  br i1 %ok0_4_lo, label %st0_4_lo, label %nx0_4_lo
st0_4_lo:
  %v745 = extractelement <8 x float> %fa0_lo, i32 4
  %v746 = zext i32 %ob0_4_lo to i64
  %v747 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v746
  %v748 = load float, ptr addrspace(1) %v747, align 4
  %v749 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v746
  %v750 = load i32, ptr addrspace(1) %v749, align 4
  %v751 = zext i32 %v750 to i64
  %v752 = mul i64 %v751, %M64
  %v753 = add i64 %v752, %row64
  %v754 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v753
  %v755 = fmul float %v745, %v748
  %_at0_4_lo = atomicrmw fadd ptr addrspace(1) %v754, float %v755 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_4_lo
nx0_4_lo:
  %ob0_5_lo = add i32 %half, 10
  %ok0_5_lo = icmp ult i32 %ob0_5_lo, %B
  br i1 %ok0_5_lo, label %st0_5_lo, label %nx0_5_lo
st0_5_lo:
  %v756 = extractelement <8 x float> %fa0_lo, i32 5
  %v757 = zext i32 %ob0_5_lo to i64
  %v758 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v757
  %v759 = load float, ptr addrspace(1) %v758, align 4
  %v760 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v757
  %v761 = load i32, ptr addrspace(1) %v760, align 4
  %v762 = zext i32 %v761 to i64
  %v763 = mul i64 %v762, %M64
  %v764 = add i64 %v763, %row64
  %v765 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v764
  %v766 = fmul float %v756, %v759
  %_at0_5_lo = atomicrmw fadd ptr addrspace(1) %v765, float %v766 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_5_lo
nx0_5_lo:
  %ob0_6_lo = add i32 %half, 12
  %ok0_6_lo = icmp ult i32 %ob0_6_lo, %B
  br i1 %ok0_6_lo, label %st0_6_lo, label %nx0_6_lo
st0_6_lo:
  %v767 = extractelement <8 x float> %fa0_lo, i32 6
  %v768 = zext i32 %ob0_6_lo to i64
  %v769 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v768
  %v770 = load float, ptr addrspace(1) %v769, align 4
  %v771 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v768
  %v772 = load i32, ptr addrspace(1) %v771, align 4
  %v773 = zext i32 %v772 to i64
  %v774 = mul i64 %v773, %M64
  %v775 = add i64 %v774, %row64
  %v776 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v775
  %v777 = fmul float %v767, %v770
  %_at0_6_lo = atomicrmw fadd ptr addrspace(1) %v776, float %v777 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_6_lo
nx0_6_lo:
  %ob0_7_lo = add i32 %half, 14
  %ok0_7_lo = icmp ult i32 %ob0_7_lo, %B
  br i1 %ok0_7_lo, label %st0_7_lo, label %nx0_7_lo
st0_7_lo:
  %v778 = extractelement <8 x float> %fa0_lo, i32 7
  %v779 = zext i32 %ob0_7_lo to i64
  %v780 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v779
  %v781 = load float, ptr addrspace(1) %v780, align 4
  %v782 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v779
  %v783 = load i32, ptr addrspace(1) %v782, align 4
  %v784 = zext i32 %v783 to i64
  %v785 = mul i64 %v784, %M64
  %v786 = add i64 %v785, %row64
  %v787 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v786
  %v788 = fmul float %v778, %v781
  %_at0_7_lo = atomicrmw fadd ptr addrspace(1) %v787, float %v788 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_7_lo
nx0_7_lo:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_moe_dn_scatter_iq2xxs_wmma32_i8_w32 — Mega-MoE IQ2XXS Down+Scatter (Q8_64 -> FP32)
; ============================================================================
define amdgpu_kernel void @ds41_moe_dn_scatter_iq2xxs_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %ks_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 69824
  %tid64  = zext i32 %tid to i64
  %t128   = add i64 %tid64, 128
  %t256   = add i64 %tid64, 256
  %pg0    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %luts, i64 %tid64
  %pg1    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %luts, i64 %t128
  %pk0    = getelementptr inbounds <2 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %vg0    = load <2 x i32>, ptr addrspace(1) %pg0, align 8
  %vg1    = load <2 x i32>, ptr addrspace(1) %pg1, align 8
  %vk0    = load <2 x i32>, ptr addrspace(1) %pk0, align 8
  %dg0    = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %tid64
  %dg1    = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %t128
  %dk0    = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %t256
  store <2 x i32> %vg0, ptr addrspace(3) %dg0, align 8
  store <2 x i32> %vg1, ptr addrspace(3) %dg1, align 8
  store <2 x i32> %vk0, ptr addrspace(3) %dk0, align 8
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mi_u64  = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wt_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mi_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %wt_ptr  = inttoptr i64 %wt_u64 to ptr addrspace(1)
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %has_hi  = icmp ugt i32 %B, 16
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 66
  %w_off   = mul i64 %row64, %row_b
  %wd_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x1_off
  %k32_off = shl i64 %K64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %k32_off
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %fa0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %fa0_hi_e, %bloop_hi_end ]
  %fa1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %fa1_hi_e, %bloop_hi_end ]
  %cbi_hi = icmp ult i32 %bi_hi, %nb
  br i1 %cbi_hi, label %bbody_hi, label %store_hi

bbody_hi:
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 66
  %blkd_hi = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %dd0_hi  = call float @w4_load_f16(ptr addrspace(1) %blkd_hi)
  %dd_hi   = fmul float %dd0_hi, 1.250000e-01
  %k64_b0_hi = shl i64 %bi64_hi, 2
  br label %gloop_hi

gloop_hi:
  %gr_hi = phi i32 [ 0, %bbody_hi ], [ %gr_hi_n, %gloop_hi ]
  %sg0_hi = phi <8 x float> [ %fa0_hi, %bbody_hi ], [ %sg0_hi_n, %gloop_hi ]
  %sg1_hi = phi <8 x float> [ %fa1_hi, %bbody_hi ], [ %sg1_hi_n, %gloop_hi ]
  %gr64_hi  = zext i32 %gr_hi to i64
  %ib0_hi   = shl i64 %gr64_hi, 1
  %ib1_hi   = or i64 %ib0_hi, 1
  %k64_i_hi = add i64 %k64_b0_hi, %gr64_hi
  %k64_o_hi = shl i64 %k64_i_hi, 5
  %v1 = shl i64 %ib0_hi, 5
  %v2 = shl i64 %ib0_hi, 3
  %v3 = add i64 %v2, 2
  %v4 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v3
  %v5 = load <2 x i32>, ptr addrspace(1) %v4, align 2
  %v6 = extractelement <2 x i32> %v5, i32 0
  %v7 = extractelement <2 x i32> %v5, i32 1
  %v8 = lshr i32 %v7, 28
  %v9 = shl i32 %v8, 1
  %v10 = or i32 %v9, 1
  %v11 = and i32 %v6, 255
  %v12 = and i32 %v7, 127
  %v13 = zext i32 %v11 to i64
  %v14 = zext i32 %v12 to i64
  %v15 = add i64 %v14, 256
  %v16 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v13
  %v17 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v15
  %v18 = load <2 x i32>, ptr addrspace(3) %v16, align 8
  %v19 = load <2 x i32>, ptr addrspace(3) %v17, align 8
  %v20 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v18, <2 x i32> %v19)
  %v21 = lshr i32 %v6, 8
  %v22 = and i32 %v21, 255
  %v23 = lshr i32 %v7, 7
  %v24 = and i32 %v23, 127
  %v25 = zext i32 %v22 to i64
  %v26 = zext i32 %v24 to i64
  %v27 = add i64 %v26, 256
  %v28 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v25
  %v29 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v27
  %v30 = load <2 x i32>, ptr addrspace(3) %v28, align 8
  %v31 = load <2 x i32>, ptr addrspace(3) %v29, align 8
  %v32 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v30, <2 x i32> %v31)
  %v33 = lshr i32 %v6, 16
  %v34 = and i32 %v33, 255
  %v35 = lshr i32 %v7, 14
  %v36 = and i32 %v35, 127
  %v37 = zext i32 %v34 to i64
  %v38 = zext i32 %v36 to i64
  %v39 = add i64 %v38, 256
  %v40 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v37
  %v41 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v39
  %v42 = load <2 x i32>, ptr addrspace(3) %v40, align 8
  %v43 = load <2 x i32>, ptr addrspace(3) %v41, align 8
  %v44 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v42, <2 x i32> %v43)
  %v45 = lshr i32 %v6, 24
  %v46 = lshr i32 %v7, 21
  %v47 = and i32 %v46, 127
  %v48 = zext i32 %v45 to i64
  %v49 = zext i32 %v47 to i64
  %v50 = add i64 %v49, 256
  %v51 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v48
  %v52 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v50
  %v53 = load <2 x i32>, ptr addrspace(3) %v51, align 8
  %v54 = load <2 x i32>, ptr addrspace(3) %v52, align 8
  %v55 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v53, <2 x i32> %v54)
  %v56 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v20, <2 x i32> %v32)
  %v57 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v44, <2 x i32> %v55)
  %v58 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %v1
  %v59 = getelementptr inbounds i8, ptr addrspace(1) %v58, i64 16
  %v60 = load <4 x i32>, ptr addrspace(1) %v58, align 16
  %v61 = load <4 x i32>, ptr addrspace(1) %v59, align 16
  %v62 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v60, i1 true, <4 x i32> %v56, <8 x i32> zeroinitializer, i1 false)
  %v63 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v61, i1 true, <4 x i32> %v57, <8 x i32> %v62, i1 false)
  %v64 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v63, i32 %v10)
  %v65 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %v1
  %v66 = getelementptr inbounds i8, ptr addrspace(1) %v65, i64 16
  %v67 = load <4 x i32>, ptr addrspace(1) %v65, align 16
  %v68 = load <4 x i32>, ptr addrspace(1) %v66, align 16
  %v69 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v67, i1 true, <4 x i32> %v56, <8 x i32> zeroinitializer, i1 false)
  %v70 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v68, i1 true, <4 x i32> %v57, <8 x i32> %v69, i1 false)
  %v71 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v70, i32 %v10)
  %v72 = shl i64 %ib1_hi, 5
  %v73 = shl i64 %ib1_hi, 3
  %v74 = add i64 %v73, 2
  %v75 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v74
  %v76 = load <2 x i32>, ptr addrspace(1) %v75, align 2
  %v77 = extractelement <2 x i32> %v76, i32 0
  %v78 = extractelement <2 x i32> %v76, i32 1
  %v79 = lshr i32 %v78, 28
  %v80 = shl i32 %v79, 1
  %v81 = or i32 %v80, 1
  %v82 = and i32 %v77, 255
  %v83 = and i32 %v78, 127
  %v84 = zext i32 %v82 to i64
  %v85 = zext i32 %v83 to i64
  %v86 = add i64 %v85, 256
  %v87 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v84
  %v88 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v86
  %v89 = load <2 x i32>, ptr addrspace(3) %v87, align 8
  %v90 = load <2 x i32>, ptr addrspace(3) %v88, align 8
  %v91 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v89, <2 x i32> %v90)
  %v92 = lshr i32 %v77, 8
  %v93 = and i32 %v92, 255
  %v94 = lshr i32 %v78, 7
  %v95 = and i32 %v94, 127
  %v96 = zext i32 %v93 to i64
  %v97 = zext i32 %v95 to i64
  %v98 = add i64 %v97, 256
  %v99 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v96
  %v100 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v98
  %v101 = load <2 x i32>, ptr addrspace(3) %v99, align 8
  %v102 = load <2 x i32>, ptr addrspace(3) %v100, align 8
  %v103 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v101, <2 x i32> %v102)
  %v104 = lshr i32 %v77, 16
  %v105 = and i32 %v104, 255
  %v106 = lshr i32 %v78, 14
  %v107 = and i32 %v106, 127
  %v108 = zext i32 %v105 to i64
  %v109 = zext i32 %v107 to i64
  %v110 = add i64 %v109, 256
  %v111 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v108
  %v112 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v110
  %v113 = load <2 x i32>, ptr addrspace(3) %v111, align 8
  %v114 = load <2 x i32>, ptr addrspace(3) %v112, align 8
  %v115 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v113, <2 x i32> %v114)
  %v116 = lshr i32 %v77, 24
  %v117 = lshr i32 %v78, 21
  %v118 = and i32 %v117, 127
  %v119 = zext i32 %v116 to i64
  %v120 = zext i32 %v118 to i64
  %v121 = add i64 %v120, 256
  %v122 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v119
  %v123 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v121
  %v124 = load <2 x i32>, ptr addrspace(3) %v122, align 8
  %v125 = load <2 x i32>, ptr addrspace(3) %v123, align 8
  %v126 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v124, <2 x i32> %v125)
  %v127 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v91, <2 x i32> %v103)
  %v128 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v115, <2 x i32> %v126)
  %v129 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %v72
  %v130 = getelementptr inbounds i8, ptr addrspace(1) %v129, i64 16
  %v131 = load <4 x i32>, ptr addrspace(1) %v129, align 16
  %v132 = load <4 x i32>, ptr addrspace(1) %v130, align 16
  %v133 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v131, i1 true, <4 x i32> %v127, <8 x i32> zeroinitializer, i1 false)
  %v134 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v132, i1 true, <4 x i32> %v128, <8 x i32> %v133, i1 false)
  %v135 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v64, <8 x i32> %v134, i32 %v81)
  %v136 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %v72
  %v137 = getelementptr inbounds i8, ptr addrspace(1) %v136, i64 16
  %v138 = load <4 x i32>, ptr addrspace(1) %v136, align 16
  %v139 = load <4 x i32>, ptr addrspace(1) %v137, align 16
  %v140 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v138, i1 true, <4 x i32> %v127, <8 x i32> zeroinitializer, i1 false)
  %v141 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v139, i1 true, <4 x i32> %v128, <8 x i32> %v140, i1 false)
  %v142 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v71, <8 x i32> %v141, i32 %v81)
  %v143 = add i64 %k64_o_hi, %b0_64
  %v144 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v143
  %v145 = load float, ptr addrspace(1) %v144, align 4
  %v146 = bitcast float %v145 to i32
  %v147 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v146)
  %v148 = bitcast i32 %v147 to float
  %v149 = extractelement <8 x i32> %v135, i32 0
  %v150 = sitofp i32 %v149 to float
  %v151 = fmul float %v148, %dd_hi
  %v152 = extractelement <8 x float> %sg0_hi, i32 0
  %v153 = call float @llvm.fma.f32(float %v151, float %v150, float %v152)
  %v154 = insertelement <8 x float> %sg0_hi, float %v153, i32 0
  %v155 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v146)
  %v156 = bitcast i32 %v155 to float
  %v157 = extractelement <8 x i32> %v135, i32 1
  %v158 = sitofp i32 %v157 to float
  %v159 = fmul float %v156, %dd_hi
  %v160 = extractelement <8 x float> %v154, i32 1
  %v161 = call float @llvm.fma.f32(float %v159, float %v158, float %v160)
  %v162 = insertelement <8 x float> %v154, float %v161, i32 1
  %v163 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v146)
  %v164 = bitcast i32 %v163 to float
  %v165 = extractelement <8 x i32> %v135, i32 2
  %v166 = sitofp i32 %v165 to float
  %v167 = fmul float %v164, %dd_hi
  %v168 = extractelement <8 x float> %v162, i32 2
  %v169 = call float @llvm.fma.f32(float %v167, float %v166, float %v168)
  %v170 = insertelement <8 x float> %v162, float %v169, i32 2
  %v171 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v146)
  %v172 = bitcast i32 %v171 to float
  %v173 = extractelement <8 x i32> %v135, i32 3
  %v174 = sitofp i32 %v173 to float
  %v175 = fmul float %v172, %dd_hi
  %v176 = extractelement <8 x float> %v170, i32 3
  %v177 = call float @llvm.fma.f32(float %v175, float %v174, float %v176)
  %v178 = insertelement <8 x float> %v170, float %v177, i32 3
  %v179 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v146)
  %v180 = bitcast i32 %v179 to float
  %v181 = extractelement <8 x i32> %v135, i32 4
  %v182 = sitofp i32 %v181 to float
  %v183 = fmul float %v180, %dd_hi
  %v184 = extractelement <8 x float> %v178, i32 4
  %v185 = call float @llvm.fma.f32(float %v183, float %v182, float %v184)
  %v186 = insertelement <8 x float> %v178, float %v185, i32 4
  %v187 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v146)
  %v188 = bitcast i32 %v187 to float
  %v189 = extractelement <8 x i32> %v135, i32 5
  %v190 = sitofp i32 %v189 to float
  %v191 = fmul float %v188, %dd_hi
  %v192 = extractelement <8 x float> %v186, i32 5
  %v193 = call float @llvm.fma.f32(float %v191, float %v190, float %v192)
  %v194 = insertelement <8 x float> %v186, float %v193, i32 5
  %v195 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v146)
  %v196 = bitcast i32 %v195 to float
  %v197 = extractelement <8 x i32> %v135, i32 6
  %v198 = sitofp i32 %v197 to float
  %v199 = fmul float %v196, %dd_hi
  %v200 = extractelement <8 x float> %v194, i32 6
  %v201 = call float @llvm.fma.f32(float %v199, float %v198, float %v200)
  %v202 = insertelement <8 x float> %v194, float %v201, i32 6
  %v203 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v146)
  %v204 = bitcast i32 %v203 to float
  %v205 = extractelement <8 x i32> %v135, i32 7
  %v206 = sitofp i32 %v205 to float
  %v207 = fmul float %v204, %dd_hi
  %v208 = extractelement <8 x float> %v202, i32 7
  %v209 = call float @llvm.fma.f32(float %v207, float %v206, float %v208)
  %v210 = insertelement <8 x float> %v202, float %v209, i32 7
  %sg0_hi_n = bitcast <8 x float> %v210 to <8 x float>
  %v211 = add i64 %k64_o_hi, %b1_64
  %v212 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v211
  %v213 = load float, ptr addrspace(1) %v212, align 4
  %v214 = bitcast float %v213 to i32
  %v215 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v214)
  %v216 = bitcast i32 %v215 to float
  %v217 = extractelement <8 x i32> %v142, i32 0
  %v218 = sitofp i32 %v217 to float
  %v219 = fmul float %v216, %dd_hi
  %v220 = extractelement <8 x float> %sg1_hi, i32 0
  %v221 = call float @llvm.fma.f32(float %v219, float %v218, float %v220)
  %v222 = insertelement <8 x float> %sg1_hi, float %v221, i32 0
  %v223 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v214)
  %v224 = bitcast i32 %v223 to float
  %v225 = extractelement <8 x i32> %v142, i32 1
  %v226 = sitofp i32 %v225 to float
  %v227 = fmul float %v224, %dd_hi
  %v228 = extractelement <8 x float> %v222, i32 1
  %v229 = call float @llvm.fma.f32(float %v227, float %v226, float %v228)
  %v230 = insertelement <8 x float> %v222, float %v229, i32 1
  %v231 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v214)
  %v232 = bitcast i32 %v231 to float
  %v233 = extractelement <8 x i32> %v142, i32 2
  %v234 = sitofp i32 %v233 to float
  %v235 = fmul float %v232, %dd_hi
  %v236 = extractelement <8 x float> %v230, i32 2
  %v237 = call float @llvm.fma.f32(float %v235, float %v234, float %v236)
  %v238 = insertelement <8 x float> %v230, float %v237, i32 2
  %v239 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v214)
  %v240 = bitcast i32 %v239 to float
  %v241 = extractelement <8 x i32> %v142, i32 3
  %v242 = sitofp i32 %v241 to float
  %v243 = fmul float %v240, %dd_hi
  %v244 = extractelement <8 x float> %v238, i32 3
  %v245 = call float @llvm.fma.f32(float %v243, float %v242, float %v244)
  %v246 = insertelement <8 x float> %v238, float %v245, i32 3
  %v247 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v214)
  %v248 = bitcast i32 %v247 to float
  %v249 = extractelement <8 x i32> %v142, i32 4
  %v250 = sitofp i32 %v249 to float
  %v251 = fmul float %v248, %dd_hi
  %v252 = extractelement <8 x float> %v246, i32 4
  %v253 = call float @llvm.fma.f32(float %v251, float %v250, float %v252)
  %v254 = insertelement <8 x float> %v246, float %v253, i32 4
  %v255 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v214)
  %v256 = bitcast i32 %v255 to float
  %v257 = extractelement <8 x i32> %v142, i32 5
  %v258 = sitofp i32 %v257 to float
  %v259 = fmul float %v256, %dd_hi
  %v260 = extractelement <8 x float> %v254, i32 5
  %v261 = call float @llvm.fma.f32(float %v259, float %v258, float %v260)
  %v262 = insertelement <8 x float> %v254, float %v261, i32 5
  %v263 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v214)
  %v264 = bitcast i32 %v263 to float
  %v265 = extractelement <8 x i32> %v142, i32 6
  %v266 = sitofp i32 %v265 to float
  %v267 = fmul float %v264, %dd_hi
  %v268 = extractelement <8 x float> %v262, i32 6
  %v269 = call float @llvm.fma.f32(float %v267, float %v266, float %v268)
  %v270 = insertelement <8 x float> %v262, float %v269, i32 6
  %v271 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v214)
  %v272 = bitcast i32 %v271 to float
  %v273 = extractelement <8 x i32> %v142, i32 7
  %v274 = sitofp i32 %v273 to float
  %v275 = fmul float %v272, %dd_hi
  %v276 = extractelement <8 x float> %v270, i32 7
  %v277 = call float @llvm.fma.f32(float %v275, float %v274, float %v276)
  %v278 = insertelement <8 x float> %v270, float %v277, i32 7
  %sg1_hi_n = bitcast <8 x float> %v278 to <8 x float>
  %gr_hi_n = add i32 %gr_hi, 1
  %gr_hi_c = icmp ult i32 %gr_hi_n, 4
  br i1 %gr_hi_c, label %gloop_hi, label %bloop_hi_end

bloop_hi_end:
  %fa0_hi_e = phi <8 x float> [ %sg0_hi_n, %gloop_hi ]
  %fa1_hi_e = phi <8 x float> [ %sg1_hi_n, %gloop_hi ]
  %bi_hi_n = add i32 %bi_hi, 1
  br label %bloop_hi

store_hi:
  br i1 %row_ok, label %do_st_hi, label %exit
do_st_hi:
  %ob0_0_hi = add i32 %half, 0
  %ok0_0_hi = icmp ult i32 %ob0_0_hi, %B
  br i1 %ok0_0_hi, label %st0_0_hi, label %nx0_0_hi
st0_0_hi:
  %v279 = extractelement <8 x float> %fa0_hi, i32 0
  %v280 = zext i32 %ob0_0_hi to i64
  %v281 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v280
  %v282 = load float, ptr addrspace(1) %v281, align 4
  %v283 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v280
  %v284 = load i32, ptr addrspace(1) %v283, align 4
  %v285 = zext i32 %v284 to i64
  %v286 = mul i64 %v285, %M64
  %v287 = add i64 %v286, %row64
  %v288 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v287
  %v289 = fmul float %v279, %v282
  %_at0_0_hi = atomicrmw fadd ptr addrspace(1) %v288, float %v289 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_0_hi
nx0_0_hi:
  %ob0_1_hi = add i32 %half, 2
  %ok0_1_hi = icmp ult i32 %ob0_1_hi, %B
  br i1 %ok0_1_hi, label %st0_1_hi, label %nx0_1_hi
st0_1_hi:
  %v290 = extractelement <8 x float> %fa0_hi, i32 1
  %v291 = zext i32 %ob0_1_hi to i64
  %v292 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v291
  %v293 = load float, ptr addrspace(1) %v292, align 4
  %v294 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v291
  %v295 = load i32, ptr addrspace(1) %v294, align 4
  %v296 = zext i32 %v295 to i64
  %v297 = mul i64 %v296, %M64
  %v298 = add i64 %v297, %row64
  %v299 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v298
  %v300 = fmul float %v290, %v293
  %_at0_1_hi = atomicrmw fadd ptr addrspace(1) %v299, float %v300 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_1_hi
nx0_1_hi:
  %ob0_2_hi = add i32 %half, 4
  %ok0_2_hi = icmp ult i32 %ob0_2_hi, %B
  br i1 %ok0_2_hi, label %st0_2_hi, label %nx0_2_hi
st0_2_hi:
  %v301 = extractelement <8 x float> %fa0_hi, i32 2
  %v302 = zext i32 %ob0_2_hi to i64
  %v303 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v302
  %v304 = load float, ptr addrspace(1) %v303, align 4
  %v305 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v302
  %v306 = load i32, ptr addrspace(1) %v305, align 4
  %v307 = zext i32 %v306 to i64
  %v308 = mul i64 %v307, %M64
  %v309 = add i64 %v308, %row64
  %v310 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v309
  %v311 = fmul float %v301, %v304
  %_at0_2_hi = atomicrmw fadd ptr addrspace(1) %v310, float %v311 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_2_hi
nx0_2_hi:
  %ob0_3_hi = add i32 %half, 6
  %ok0_3_hi = icmp ult i32 %ob0_3_hi, %B
  br i1 %ok0_3_hi, label %st0_3_hi, label %nx0_3_hi
st0_3_hi:
  %v312 = extractelement <8 x float> %fa0_hi, i32 3
  %v313 = zext i32 %ob0_3_hi to i64
  %v314 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v313
  %v315 = load float, ptr addrspace(1) %v314, align 4
  %v316 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v313
  %v317 = load i32, ptr addrspace(1) %v316, align 4
  %v318 = zext i32 %v317 to i64
  %v319 = mul i64 %v318, %M64
  %v320 = add i64 %v319, %row64
  %v321 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v320
  %v322 = fmul float %v312, %v315
  %_at0_3_hi = atomicrmw fadd ptr addrspace(1) %v321, float %v322 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_3_hi
nx0_3_hi:
  %ob0_4_hi = add i32 %half, 8
  %ok0_4_hi = icmp ult i32 %ob0_4_hi, %B
  br i1 %ok0_4_hi, label %st0_4_hi, label %nx0_4_hi
st0_4_hi:
  %v323 = extractelement <8 x float> %fa0_hi, i32 4
  %v324 = zext i32 %ob0_4_hi to i64
  %v325 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v324
  %v326 = load float, ptr addrspace(1) %v325, align 4
  %v327 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v324
  %v328 = load i32, ptr addrspace(1) %v327, align 4
  %v329 = zext i32 %v328 to i64
  %v330 = mul i64 %v329, %M64
  %v331 = add i64 %v330, %row64
  %v332 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v331
  %v333 = fmul float %v323, %v326
  %_at0_4_hi = atomicrmw fadd ptr addrspace(1) %v332, float %v333 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_4_hi
nx0_4_hi:
  %ob0_5_hi = add i32 %half, 10
  %ok0_5_hi = icmp ult i32 %ob0_5_hi, %B
  br i1 %ok0_5_hi, label %st0_5_hi, label %nx0_5_hi
st0_5_hi:
  %v334 = extractelement <8 x float> %fa0_hi, i32 5
  %v335 = zext i32 %ob0_5_hi to i64
  %v336 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v335
  %v337 = load float, ptr addrspace(1) %v336, align 4
  %v338 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v335
  %v339 = load i32, ptr addrspace(1) %v338, align 4
  %v340 = zext i32 %v339 to i64
  %v341 = mul i64 %v340, %M64
  %v342 = add i64 %v341, %row64
  %v343 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v342
  %v344 = fmul float %v334, %v337
  %_at0_5_hi = atomicrmw fadd ptr addrspace(1) %v343, float %v344 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_5_hi
nx0_5_hi:
  %ob0_6_hi = add i32 %half, 12
  %ok0_6_hi = icmp ult i32 %ob0_6_hi, %B
  br i1 %ok0_6_hi, label %st0_6_hi, label %nx0_6_hi
st0_6_hi:
  %v345 = extractelement <8 x float> %fa0_hi, i32 6
  %v346 = zext i32 %ob0_6_hi to i64
  %v347 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v346
  %v348 = load float, ptr addrspace(1) %v347, align 4
  %v349 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v346
  %v350 = load i32, ptr addrspace(1) %v349, align 4
  %v351 = zext i32 %v350 to i64
  %v352 = mul i64 %v351, %M64
  %v353 = add i64 %v352, %row64
  %v354 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v353
  %v355 = fmul float %v345, %v348
  %_at0_6_hi = atomicrmw fadd ptr addrspace(1) %v354, float %v355 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_6_hi
nx0_6_hi:
  %ob0_7_hi = add i32 %half, 14
  %ok0_7_hi = icmp ult i32 %ob0_7_hi, %B
  br i1 %ok0_7_hi, label %st0_7_hi, label %nx0_7_hi
st0_7_hi:
  %v356 = extractelement <8 x float> %fa0_hi, i32 7
  %v357 = zext i32 %ob0_7_hi to i64
  %v358 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v357
  %v359 = load float, ptr addrspace(1) %v358, align 4
  %v360 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v357
  %v361 = load i32, ptr addrspace(1) %v360, align 4
  %v362 = zext i32 %v361 to i64
  %v363 = mul i64 %v362, %M64
  %v364 = add i64 %v363, %row64
  %v365 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v364
  %v366 = fmul float %v356, %v359
  %_at0_7_hi = atomicrmw fadd ptr addrspace(1) %v365, float %v366 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_7_hi
nx0_7_hi:
  %ob1_0_hi = add i32 %half, 16
  %ok1_0_hi = icmp ult i32 %ob1_0_hi, %B
  br i1 %ok1_0_hi, label %st1_0_hi, label %nx1_0_hi
st1_0_hi:
  %v367 = extractelement <8 x float> %fa1_hi, i32 0
  %v368 = zext i32 %ob1_0_hi to i64
  %v369 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v368
  %v370 = load float, ptr addrspace(1) %v369, align 4
  %v371 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v368
  %v372 = load i32, ptr addrspace(1) %v371, align 4
  %v373 = zext i32 %v372 to i64
  %v374 = mul i64 %v373, %M64
  %v375 = add i64 %v374, %row64
  %v376 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v375
  %v377 = fmul float %v367, %v370
  %_at1_0_hi = atomicrmw fadd ptr addrspace(1) %v376, float %v377 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_0_hi
nx1_0_hi:
  %ob1_1_hi = add i32 %half, 18
  %ok1_1_hi = icmp ult i32 %ob1_1_hi, %B
  br i1 %ok1_1_hi, label %st1_1_hi, label %nx1_1_hi
st1_1_hi:
  %v378 = extractelement <8 x float> %fa1_hi, i32 1
  %v379 = zext i32 %ob1_1_hi to i64
  %v380 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v379
  %v381 = load float, ptr addrspace(1) %v380, align 4
  %v382 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v379
  %v383 = load i32, ptr addrspace(1) %v382, align 4
  %v384 = zext i32 %v383 to i64
  %v385 = mul i64 %v384, %M64
  %v386 = add i64 %v385, %row64
  %v387 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v386
  %v388 = fmul float %v378, %v381
  %_at1_1_hi = atomicrmw fadd ptr addrspace(1) %v387, float %v388 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_1_hi
nx1_1_hi:
  %ob1_2_hi = add i32 %half, 20
  %ok1_2_hi = icmp ult i32 %ob1_2_hi, %B
  br i1 %ok1_2_hi, label %st1_2_hi, label %nx1_2_hi
st1_2_hi:
  %v389 = extractelement <8 x float> %fa1_hi, i32 2
  %v390 = zext i32 %ob1_2_hi to i64
  %v391 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v390
  %v392 = load float, ptr addrspace(1) %v391, align 4
  %v393 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v390
  %v394 = load i32, ptr addrspace(1) %v393, align 4
  %v395 = zext i32 %v394 to i64
  %v396 = mul i64 %v395, %M64
  %v397 = add i64 %v396, %row64
  %v398 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v397
  %v399 = fmul float %v389, %v392
  %_at1_2_hi = atomicrmw fadd ptr addrspace(1) %v398, float %v399 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_2_hi
nx1_2_hi:
  %ob1_3_hi = add i32 %half, 22
  %ok1_3_hi = icmp ult i32 %ob1_3_hi, %B
  br i1 %ok1_3_hi, label %st1_3_hi, label %nx1_3_hi
st1_3_hi:
  %v400 = extractelement <8 x float> %fa1_hi, i32 3
  %v401 = zext i32 %ob1_3_hi to i64
  %v402 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v401
  %v403 = load float, ptr addrspace(1) %v402, align 4
  %v404 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v401
  %v405 = load i32, ptr addrspace(1) %v404, align 4
  %v406 = zext i32 %v405 to i64
  %v407 = mul i64 %v406, %M64
  %v408 = add i64 %v407, %row64
  %v409 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v408
  %v410 = fmul float %v400, %v403
  %_at1_3_hi = atomicrmw fadd ptr addrspace(1) %v409, float %v410 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_3_hi
nx1_3_hi:
  %ob1_4_hi = add i32 %half, 24
  %ok1_4_hi = icmp ult i32 %ob1_4_hi, %B
  br i1 %ok1_4_hi, label %st1_4_hi, label %nx1_4_hi
st1_4_hi:
  %v411 = extractelement <8 x float> %fa1_hi, i32 4
  %v412 = zext i32 %ob1_4_hi to i64
  %v413 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v412
  %v414 = load float, ptr addrspace(1) %v413, align 4
  %v415 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v412
  %v416 = load i32, ptr addrspace(1) %v415, align 4
  %v417 = zext i32 %v416 to i64
  %v418 = mul i64 %v417, %M64
  %v419 = add i64 %v418, %row64
  %v420 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v419
  %v421 = fmul float %v411, %v414
  %_at1_4_hi = atomicrmw fadd ptr addrspace(1) %v420, float %v421 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_4_hi
nx1_4_hi:
  %ob1_5_hi = add i32 %half, 26
  %ok1_5_hi = icmp ult i32 %ob1_5_hi, %B
  br i1 %ok1_5_hi, label %st1_5_hi, label %nx1_5_hi
st1_5_hi:
  %v422 = extractelement <8 x float> %fa1_hi, i32 5
  %v423 = zext i32 %ob1_5_hi to i64
  %v424 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v423
  %v425 = load float, ptr addrspace(1) %v424, align 4
  %v426 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v423
  %v427 = load i32, ptr addrspace(1) %v426, align 4
  %v428 = zext i32 %v427 to i64
  %v429 = mul i64 %v428, %M64
  %v430 = add i64 %v429, %row64
  %v431 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v430
  %v432 = fmul float %v422, %v425
  %_at1_5_hi = atomicrmw fadd ptr addrspace(1) %v431, float %v432 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_5_hi
nx1_5_hi:
  %ob1_6_hi = add i32 %half, 28
  %ok1_6_hi = icmp ult i32 %ob1_6_hi, %B
  br i1 %ok1_6_hi, label %st1_6_hi, label %nx1_6_hi
st1_6_hi:
  %v433 = extractelement <8 x float> %fa1_hi, i32 6
  %v434 = zext i32 %ob1_6_hi to i64
  %v435 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v434
  %v436 = load float, ptr addrspace(1) %v435, align 4
  %v437 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v434
  %v438 = load i32, ptr addrspace(1) %v437, align 4
  %v439 = zext i32 %v438 to i64
  %v440 = mul i64 %v439, %M64
  %v441 = add i64 %v440, %row64
  %v442 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v441
  %v443 = fmul float %v433, %v436
  %_at1_6_hi = atomicrmw fadd ptr addrspace(1) %v442, float %v443 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_6_hi
nx1_6_hi:
  %ob1_7_hi = add i32 %half, 30
  %ok1_7_hi = icmp ult i32 %ob1_7_hi, %B
  br i1 %ok1_7_hi, label %st1_7_hi, label %nx1_7_hi
st1_7_hi:
  %v444 = extractelement <8 x float> %fa1_hi, i32 7
  %v445 = zext i32 %ob1_7_hi to i64
  %v446 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v445
  %v447 = load float, ptr addrspace(1) %v446, align 4
  %v448 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v445
  %v449 = load i32, ptr addrspace(1) %v448, align 4
  %v450 = zext i32 %v449 to i64
  %v451 = mul i64 %v450, %M64
  %v452 = add i64 %v451, %row64
  %v453 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v452
  %v454 = fmul float %v444, %v447
  %_at1_7_hi = atomicrmw fadd ptr addrspace(1) %v453, float %v454 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_7_hi
nx1_7_hi:
  br label %exit

bloop_lo:
  %bi_lo = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %fa0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %fa0_lo_e, %bloop_lo_end ]
  %cbi_lo = icmp ult i32 %bi_lo, %nb
  br i1 %cbi_lo, label %bbody_lo, label %store_lo

bbody_lo:
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 66
  %blkd_lo = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %dd0_lo  = call float @w4_load_f16(ptr addrspace(1) %blkd_lo)
  %dd_lo   = fmul float %dd0_lo, 1.250000e-01
  %k64_b0_lo = shl i64 %bi64_lo, 2
  br label %gloop_lo

gloop_lo:
  %gr_lo = phi i32 [ 0, %bbody_lo ], [ %gr_lo_n, %gloop_lo ]
  %sg0_lo = phi <8 x float> [ %fa0_lo, %bbody_lo ], [ %sg0_lo_n, %gloop_lo ]
  %gr64_lo  = zext i32 %gr_lo to i64
  %ib0_lo   = shl i64 %gr64_lo, 1
  %ib1_lo   = or i64 %ib0_lo, 1
  %k64_i_lo = add i64 %k64_b0_lo, %gr64_lo
  %k64_o_lo = shl i64 %k64_i_lo, 5
  %v455 = shl i64 %ib0_lo, 5
  %v456 = shl i64 %ib0_lo, 3
  %v457 = add i64 %v456, 2
  %v458 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v457
  %v459 = load <2 x i32>, ptr addrspace(1) %v458, align 2
  %v460 = extractelement <2 x i32> %v459, i32 0
  %v461 = extractelement <2 x i32> %v459, i32 1
  %v462 = lshr i32 %v461, 28
  %v463 = shl i32 %v462, 1
  %v464 = or i32 %v463, 1
  %v465 = and i32 %v460, 255
  %v466 = and i32 %v461, 127
  %v467 = zext i32 %v465 to i64
  %v468 = zext i32 %v466 to i64
  %v469 = add i64 %v468, 256
  %v470 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v467
  %v471 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v469
  %v472 = load <2 x i32>, ptr addrspace(3) %v470, align 8
  %v473 = load <2 x i32>, ptr addrspace(3) %v471, align 8
  %v474 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v472, <2 x i32> %v473)
  %v475 = lshr i32 %v460, 8
  %v476 = and i32 %v475, 255
  %v477 = lshr i32 %v461, 7
  %v478 = and i32 %v477, 127
  %v479 = zext i32 %v476 to i64
  %v480 = zext i32 %v478 to i64
  %v481 = add i64 %v480, 256
  %v482 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v479
  %v483 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v481
  %v484 = load <2 x i32>, ptr addrspace(3) %v482, align 8
  %v485 = load <2 x i32>, ptr addrspace(3) %v483, align 8
  %v486 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v484, <2 x i32> %v485)
  %v487 = lshr i32 %v460, 16
  %v488 = and i32 %v487, 255
  %v489 = lshr i32 %v461, 14
  %v490 = and i32 %v489, 127
  %v491 = zext i32 %v488 to i64
  %v492 = zext i32 %v490 to i64
  %v493 = add i64 %v492, 256
  %v494 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v491
  %v495 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v493
  %v496 = load <2 x i32>, ptr addrspace(3) %v494, align 8
  %v497 = load <2 x i32>, ptr addrspace(3) %v495, align 8
  %v498 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v496, <2 x i32> %v497)
  %v499 = lshr i32 %v460, 24
  %v500 = lshr i32 %v461, 21
  %v501 = and i32 %v500, 127
  %v502 = zext i32 %v499 to i64
  %v503 = zext i32 %v501 to i64
  %v504 = add i64 %v503, 256
  %v505 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v502
  %v506 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v504
  %v507 = load <2 x i32>, ptr addrspace(3) %v505, align 8
  %v508 = load <2 x i32>, ptr addrspace(3) %v506, align 8
  %v509 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v507, <2 x i32> %v508)
  %v510 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v474, <2 x i32> %v486)
  %v511 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v498, <2 x i32> %v509)
  %v512 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %v455
  %v513 = getelementptr inbounds i8, ptr addrspace(1) %v512, i64 16
  %v514 = load <4 x i32>, ptr addrspace(1) %v512, align 16
  %v515 = load <4 x i32>, ptr addrspace(1) %v513, align 16
  %v516 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v514, i1 true, <4 x i32> %v510, <8 x i32> zeroinitializer, i1 false)
  %v517 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v515, i1 true, <4 x i32> %v511, <8 x i32> %v516, i1 false)
  %v518 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v517, i32 %v464)
  %v519 = shl i64 %ib1_lo, 5
  %v520 = shl i64 %ib1_lo, 3
  %v521 = add i64 %v520, 2
  %v522 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v521
  %v523 = load <2 x i32>, ptr addrspace(1) %v522, align 2
  %v524 = extractelement <2 x i32> %v523, i32 0
  %v525 = extractelement <2 x i32> %v523, i32 1
  %v526 = lshr i32 %v525, 28
  %v527 = shl i32 %v526, 1
  %v528 = or i32 %v527, 1
  %v529 = and i32 %v524, 255
  %v530 = and i32 %v525, 127
  %v531 = zext i32 %v529 to i64
  %v532 = zext i32 %v530 to i64
  %v533 = add i64 %v532, 256
  %v534 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v531
  %v535 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v533
  %v536 = load <2 x i32>, ptr addrspace(3) %v534, align 8
  %v537 = load <2 x i32>, ptr addrspace(3) %v535, align 8
  %v538 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v536, <2 x i32> %v537)
  %v539 = lshr i32 %v524, 8
  %v540 = and i32 %v539, 255
  %v541 = lshr i32 %v525, 7
  %v542 = and i32 %v541, 127
  %v543 = zext i32 %v540 to i64
  %v544 = zext i32 %v542 to i64
  %v545 = add i64 %v544, 256
  %v546 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v543
  %v547 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v545
  %v548 = load <2 x i32>, ptr addrspace(3) %v546, align 8
  %v549 = load <2 x i32>, ptr addrspace(3) %v547, align 8
  %v550 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v548, <2 x i32> %v549)
  %v551 = lshr i32 %v524, 16
  %v552 = and i32 %v551, 255
  %v553 = lshr i32 %v525, 14
  %v554 = and i32 %v553, 127
  %v555 = zext i32 %v552 to i64
  %v556 = zext i32 %v554 to i64
  %v557 = add i64 %v556, 256
  %v558 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v555
  %v559 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v557
  %v560 = load <2 x i32>, ptr addrspace(3) %v558, align 8
  %v561 = load <2 x i32>, ptr addrspace(3) %v559, align 8
  %v562 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v560, <2 x i32> %v561)
  %v563 = lshr i32 %v524, 24
  %v564 = lshr i32 %v525, 21
  %v565 = and i32 %v564, 127
  %v566 = zext i32 %v563 to i64
  %v567 = zext i32 %v565 to i64
  %v568 = add i64 %v567, 256
  %v569 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v566
  %v570 = getelementptr inbounds [384 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2_lds, i64 0, i64 %v568
  %v571 = load <2 x i32>, ptr addrspace(3) %v569, align 8
  %v572 = load <2 x i32>, ptr addrspace(3) %v570, align 8
  %v573 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v571, <2 x i32> %v572)
  %v574 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v538, <2 x i32> %v550)
  %v575 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v562, <2 x i32> %v573)
  %v576 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %v519
  %v577 = getelementptr inbounds i8, ptr addrspace(1) %v576, i64 16
  %v578 = load <4 x i32>, ptr addrspace(1) %v576, align 16
  %v579 = load <4 x i32>, ptr addrspace(1) %v577, align 16
  %v580 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v578, i1 true, <4 x i32> %v574, <8 x i32> zeroinitializer, i1 false)
  %v581 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v579, i1 true, <4 x i32> %v575, <8 x i32> %v580, i1 false)
  %v582 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v518, <8 x i32> %v581, i32 %v528)
  %v583 = add i64 %k64_o_lo, %b0_64
  %v584 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v583
  %v585 = load float, ptr addrspace(1) %v584, align 4
  %v586 = bitcast float %v585 to i32
  %v587 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v586)
  %v588 = bitcast i32 %v587 to float
  %v589 = extractelement <8 x i32> %v582, i32 0
  %v590 = sitofp i32 %v589 to float
  %v591 = fmul float %v588, %dd_lo
  %v592 = extractelement <8 x float> %sg0_lo, i32 0
  %v593 = call float @llvm.fma.f32(float %v591, float %v590, float %v592)
  %v594 = insertelement <8 x float> %sg0_lo, float %v593, i32 0
  %v595 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v586)
  %v596 = bitcast i32 %v595 to float
  %v597 = extractelement <8 x i32> %v582, i32 1
  %v598 = sitofp i32 %v597 to float
  %v599 = fmul float %v596, %dd_lo
  %v600 = extractelement <8 x float> %v594, i32 1
  %v601 = call float @llvm.fma.f32(float %v599, float %v598, float %v600)
  %v602 = insertelement <8 x float> %v594, float %v601, i32 1
  %v603 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v586)
  %v604 = bitcast i32 %v603 to float
  %v605 = extractelement <8 x i32> %v582, i32 2
  %v606 = sitofp i32 %v605 to float
  %v607 = fmul float %v604, %dd_lo
  %v608 = extractelement <8 x float> %v602, i32 2
  %v609 = call float @llvm.fma.f32(float %v607, float %v606, float %v608)
  %v610 = insertelement <8 x float> %v602, float %v609, i32 2
  %v611 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v586)
  %v612 = bitcast i32 %v611 to float
  %v613 = extractelement <8 x i32> %v582, i32 3
  %v614 = sitofp i32 %v613 to float
  %v615 = fmul float %v612, %dd_lo
  %v616 = extractelement <8 x float> %v610, i32 3
  %v617 = call float @llvm.fma.f32(float %v615, float %v614, float %v616)
  %v618 = insertelement <8 x float> %v610, float %v617, i32 3
  %v619 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v586)
  %v620 = bitcast i32 %v619 to float
  %v621 = extractelement <8 x i32> %v582, i32 4
  %v622 = sitofp i32 %v621 to float
  %v623 = fmul float %v620, %dd_lo
  %v624 = extractelement <8 x float> %v618, i32 4
  %v625 = call float @llvm.fma.f32(float %v623, float %v622, float %v624)
  %v626 = insertelement <8 x float> %v618, float %v625, i32 4
  %v627 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v586)
  %v628 = bitcast i32 %v627 to float
  %v629 = extractelement <8 x i32> %v582, i32 5
  %v630 = sitofp i32 %v629 to float
  %v631 = fmul float %v628, %dd_lo
  %v632 = extractelement <8 x float> %v626, i32 5
  %v633 = call float @llvm.fma.f32(float %v631, float %v630, float %v632)
  %v634 = insertelement <8 x float> %v626, float %v633, i32 5
  %v635 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v586)
  %v636 = bitcast i32 %v635 to float
  %v637 = extractelement <8 x i32> %v582, i32 6
  %v638 = sitofp i32 %v637 to float
  %v639 = fmul float %v636, %dd_lo
  %v640 = extractelement <8 x float> %v634, i32 6
  %v641 = call float @llvm.fma.f32(float %v639, float %v638, float %v640)
  %v642 = insertelement <8 x float> %v634, float %v641, i32 6
  %v643 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v586)
  %v644 = bitcast i32 %v643 to float
  %v645 = extractelement <8 x i32> %v582, i32 7
  %v646 = sitofp i32 %v645 to float
  %v647 = fmul float %v644, %dd_lo
  %v648 = extractelement <8 x float> %v642, i32 7
  %v649 = call float @llvm.fma.f32(float %v647, float %v646, float %v648)
  %v650 = insertelement <8 x float> %v642, float %v649, i32 7
  %sg0_lo_n = bitcast <8 x float> %v650 to <8 x float>
  %gr_lo_n = add i32 %gr_lo, 1
  %gr_lo_c = icmp ult i32 %gr_lo_n, 4
  br i1 %gr_lo_c, label %gloop_lo, label %bloop_lo_end

bloop_lo_end:
  %fa0_lo_e = phi <8 x float> [ %sg0_lo_n, %gloop_lo ]
  %bi_lo_n = add i32 %bi_lo, 1
  br label %bloop_lo

store_lo:
  br i1 %row_ok, label %do_st_lo, label %exit
do_st_lo:
  %ob0_0_lo = add i32 %half, 0
  %ok0_0_lo = icmp ult i32 %ob0_0_lo, %B
  br i1 %ok0_0_lo, label %st0_0_lo, label %nx0_0_lo
st0_0_lo:
  %v651 = extractelement <8 x float> %fa0_lo, i32 0
  %v652 = zext i32 %ob0_0_lo to i64
  %v653 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v652
  %v654 = load float, ptr addrspace(1) %v653, align 4
  %v655 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v652
  %v656 = load i32, ptr addrspace(1) %v655, align 4
  %v657 = zext i32 %v656 to i64
  %v658 = mul i64 %v657, %M64
  %v659 = add i64 %v658, %row64
  %v660 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v659
  %v661 = fmul float %v651, %v654
  %_at0_0_lo = atomicrmw fadd ptr addrspace(1) %v660, float %v661 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_0_lo
nx0_0_lo:
  %ob0_1_lo = add i32 %half, 2
  %ok0_1_lo = icmp ult i32 %ob0_1_lo, %B
  br i1 %ok0_1_lo, label %st0_1_lo, label %nx0_1_lo
st0_1_lo:
  %v662 = extractelement <8 x float> %fa0_lo, i32 1
  %v663 = zext i32 %ob0_1_lo to i64
  %v664 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v663
  %v665 = load float, ptr addrspace(1) %v664, align 4
  %v666 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v663
  %v667 = load i32, ptr addrspace(1) %v666, align 4
  %v668 = zext i32 %v667 to i64
  %v669 = mul i64 %v668, %M64
  %v670 = add i64 %v669, %row64
  %v671 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v670
  %v672 = fmul float %v662, %v665
  %_at0_1_lo = atomicrmw fadd ptr addrspace(1) %v671, float %v672 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_1_lo
nx0_1_lo:
  %ob0_2_lo = add i32 %half, 4
  %ok0_2_lo = icmp ult i32 %ob0_2_lo, %B
  br i1 %ok0_2_lo, label %st0_2_lo, label %nx0_2_lo
st0_2_lo:
  %v673 = extractelement <8 x float> %fa0_lo, i32 2
  %v674 = zext i32 %ob0_2_lo to i64
  %v675 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v674
  %v676 = load float, ptr addrspace(1) %v675, align 4
  %v677 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v674
  %v678 = load i32, ptr addrspace(1) %v677, align 4
  %v679 = zext i32 %v678 to i64
  %v680 = mul i64 %v679, %M64
  %v681 = add i64 %v680, %row64
  %v682 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v681
  %v683 = fmul float %v673, %v676
  %_at0_2_lo = atomicrmw fadd ptr addrspace(1) %v682, float %v683 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_2_lo
nx0_2_lo:
  %ob0_3_lo = add i32 %half, 6
  %ok0_3_lo = icmp ult i32 %ob0_3_lo, %B
  br i1 %ok0_3_lo, label %st0_3_lo, label %nx0_3_lo
st0_3_lo:
  %v684 = extractelement <8 x float> %fa0_lo, i32 3
  %v685 = zext i32 %ob0_3_lo to i64
  %v686 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v685
  %v687 = load float, ptr addrspace(1) %v686, align 4
  %v688 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v685
  %v689 = load i32, ptr addrspace(1) %v688, align 4
  %v690 = zext i32 %v689 to i64
  %v691 = mul i64 %v690, %M64
  %v692 = add i64 %v691, %row64
  %v693 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v692
  %v694 = fmul float %v684, %v687
  %_at0_3_lo = atomicrmw fadd ptr addrspace(1) %v693, float %v694 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_3_lo
nx0_3_lo:
  %ob0_4_lo = add i32 %half, 8
  %ok0_4_lo = icmp ult i32 %ob0_4_lo, %B
  br i1 %ok0_4_lo, label %st0_4_lo, label %nx0_4_lo
st0_4_lo:
  %v695 = extractelement <8 x float> %fa0_lo, i32 4
  %v696 = zext i32 %ob0_4_lo to i64
  %v697 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v696
  %v698 = load float, ptr addrspace(1) %v697, align 4
  %v699 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v696
  %v700 = load i32, ptr addrspace(1) %v699, align 4
  %v701 = zext i32 %v700 to i64
  %v702 = mul i64 %v701, %M64
  %v703 = add i64 %v702, %row64
  %v704 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v703
  %v705 = fmul float %v695, %v698
  %_at0_4_lo = atomicrmw fadd ptr addrspace(1) %v704, float %v705 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_4_lo
nx0_4_lo:
  %ob0_5_lo = add i32 %half, 10
  %ok0_5_lo = icmp ult i32 %ob0_5_lo, %B
  br i1 %ok0_5_lo, label %st0_5_lo, label %nx0_5_lo
st0_5_lo:
  %v706 = extractelement <8 x float> %fa0_lo, i32 5
  %v707 = zext i32 %ob0_5_lo to i64
  %v708 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v707
  %v709 = load float, ptr addrspace(1) %v708, align 4
  %v710 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v707
  %v711 = load i32, ptr addrspace(1) %v710, align 4
  %v712 = zext i32 %v711 to i64
  %v713 = mul i64 %v712, %M64
  %v714 = add i64 %v713, %row64
  %v715 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v714
  %v716 = fmul float %v706, %v709
  %_at0_5_lo = atomicrmw fadd ptr addrspace(1) %v715, float %v716 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_5_lo
nx0_5_lo:
  %ob0_6_lo = add i32 %half, 12
  %ok0_6_lo = icmp ult i32 %ob0_6_lo, %B
  br i1 %ok0_6_lo, label %st0_6_lo, label %nx0_6_lo
st0_6_lo:
  %v717 = extractelement <8 x float> %fa0_lo, i32 6
  %v718 = zext i32 %ob0_6_lo to i64
  %v719 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v718
  %v720 = load float, ptr addrspace(1) %v719, align 4
  %v721 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v718
  %v722 = load i32, ptr addrspace(1) %v721, align 4
  %v723 = zext i32 %v722 to i64
  %v724 = mul i64 %v723, %M64
  %v725 = add i64 %v724, %row64
  %v726 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v725
  %v727 = fmul float %v717, %v720
  %_at0_6_lo = atomicrmw fadd ptr addrspace(1) %v726, float %v727 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_6_lo
nx0_6_lo:
  %ob0_7_lo = add i32 %half, 14
  %ok0_7_lo = icmp ult i32 %ob0_7_lo, %B
  br i1 %ok0_7_lo, label %st0_7_lo, label %nx0_7_lo
st0_7_lo:
  %v728 = extractelement <8 x float> %fa0_lo, i32 7
  %v729 = zext i32 %ob0_7_lo to i64
  %v730 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v729
  %v731 = load float, ptr addrspace(1) %v730, align 4
  %v732 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v729
  %v733 = load i32, ptr addrspace(1) %v732, align 4
  %v734 = zext i32 %v733 to i64
  %v735 = mul i64 %v734, %M64
  %v736 = add i64 %v735, %row64
  %v737 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v736
  %v738 = fmul float %v728, %v731
  %_at0_7_lo = atomicrmw fadd ptr addrspace(1) %v737, float %v738 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_7_lo
nx0_7_lo:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 12C v2: ds41_moe_dn_scatter_iq2xs_wmma32_i8_w32 — Mega-MoE IQ2XS Down+Scatter (Q8_64 -> FP32)
; ============================================================================
define amdgpu_kernel void @ds41_moe_dn_scatter_iq2xs_wmma32_i8_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %grid_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 2048
  %ks_glb   = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 69824
  %tid64    = zext i32 %tid to i64
  %v1 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %tid64
  %v2 = load <2 x i32>, ptr addrspace(1) %v1, align 8
  %v3 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %tid64
  store <2 x i32> %v2, ptr addrspace(3) %v3, align 8
  %v4 = add i64 %tid64, 128
  %v5 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v4
  %v6 = load <2 x i32>, ptr addrspace(1) %v5, align 8
  %v7 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v4
  store <2 x i32> %v6, ptr addrspace(3) %v7, align 8
  %v8 = add i64 %tid64, 256
  %v9 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v8
  %v10 = load <2 x i32>, ptr addrspace(1) %v9, align 8
  %v11 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v8
  store <2 x i32> %v10, ptr addrspace(3) %v11, align 8
  %v12 = add i64 %tid64, 384
  %v13 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %grid_glb, i64 %v12
  %v14 = load <2 x i32>, ptr addrspace(1) %v13, align 8
  %v15 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v12
  store <2 x i32> %v14, ptr addrspace(3) %v15, align 8
  %v16 = add i64 %tid64, 512
  %v17 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %v18 = load <2 x i32>, ptr addrspace(1) %v17, align 8
  %v19 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v16
  store <2 x i32> %v18, ptr addrspace(3) %v19, align 8
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wgm0 = shl i32 %mblk, 6
  %wm0  = shl i32 %wave, 4
  %m0   = add i32 %wgm0, %wm0
  %ok_w = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mi_u64  = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wt_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mi_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %wt_ptr  = inttoptr i64 %wt_u64 to ptr addrspace(1)
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %M, 1
  %row_ok  = icmp ult i32 %row_raw, %M
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %has_hi  = icmp ugt i32 %B, 16
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 74
  %w_off   = mul i64 %row64, %row_b
  %wd_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %x1_off
  %k32_off = shl i64 %K64, 5
  %mid_sc  = getelementptr inbounds i8, ptr addrspace(1) %mid_in, i64 %k32_off
  %bp_t0 = add i32 %half, 0
  %bp_a0 = shl i32 %bp_t0, 2
  %bp_t1 = add i32 %half, 2
  %bp_a1 = shl i32 %bp_t1, 2
  %bp_t2 = add i32 %half, 4
  %bp_a2 = shl i32 %bp_t2, 2
  %bp_t3 = add i32 %half, 6
  %bp_a3 = shl i32 %bp_t3, 2
  %bp_t4 = add i32 %half, 8
  %bp_a4 = shl i32 %bp_t4, 2
  %bp_t5 = add i32 %half, 10
  %bp_a5 = shl i32 %bp_t5, 2
  %bp_t6 = add i32 %half, 12
  %bp_a6 = shl i32 %bp_t6, 2
  %bp_t7 = add i32 %half, 14
  %bp_a7 = shl i32 %bp_t7, 2
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %fa0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %fa0_hi_e, %bloop_hi_end ]
  %fa1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %fa1_hi_e, %bloop_hi_end ]
  %cbi_hi = icmp ult i32 %bi_hi, %nb
  br i1 %cbi_hi, label %bbody_hi, label %store_hi

bbody_hi:
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 74
  %blkd_hi = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds i8, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %dd0_hi  = call float @w4_load_f16(ptr addrspace(1) %blkd_hi)
  %dd_hi   = fmul float %dd0_hi, 1.250000e-01
  %k64_b0_hi = shl i64 %bi64_hi, 2
  br label %gloop_hi

gloop_hi:
  %gr_hi = phi i32 [ 0, %bbody_hi ], [ %gr_hi_n, %gloop_hi ]
  %sg0_hi = phi <8 x float> [ %fa0_hi, %bbody_hi ], [ %sg0_hi_n, %gloop_hi ]
  %sg1_hi = phi <8 x float> [ %fa1_hi, %bbody_hi ], [ %sg1_hi_n, %gloop_hi ]
  %gr64_hi  = zext i32 %gr_hi to i64
  %ib0_hi   = shl i64 %gr64_hi, 1
  %ib1_hi   = or i64 %ib0_hi, 1
  %k64_i_hi = add i64 %k64_b0_hi, %gr64_hi
  %k64_o_hi = shl i64 %k64_i_hi, 5
  %v20 = shl i64 %ib0_hi, 5
  %v21 = shl i64 %ib0_hi, 3
  %v22 = add i64 %v21, 2
  %v23 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v22
  %v24 = load <2 x i32>, ptr addrspace(1) %v23, align 2
  %v25 = extractelement <2 x i32> %v24, i32 0
  %v26 = extractelement <2 x i32> %v24, i32 1
  %v27 = add i64 %ib0_hi, 66
  %v28 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v27
  %v29 = load i8, ptr addrspace(1) %v28, align 1
  %v30 = zext i8 %v29 to i32
  %v31 = and i32 %v30, 15
  %v32 = lshr i32 %v30, 4
  %v33 = shl i32 %v31, 1
  %v34 = shl i32 %v32, 1
  %v35 = or i32 %v33, 1
  %v36 = or i32 %v34, 1
  %v37 = and i32 %v25, 65535
  %v38 = lshr i32 %v25, 16
  %v39 = and i32 %v26, 65535
  %v40 = lshr i32 %v26, 16
  %v41 = and i32 %v37, 511
  %v42 = lshr i32 %v37, 9
  %v43 = zext i32 %v41 to i64
  %v44 = zext i32 %v42 to i64
  %v45 = add i64 %v44, 512
  %v46 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v43
  %v47 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v45
  %v48 = load <2 x i32>, ptr addrspace(3) %v46, align 8
  %v49 = load <2 x i32>, ptr addrspace(3) %v47, align 8
  %v50 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v48, <2 x i32> %v49)
  %v51 = and i32 %v38, 511
  %v52 = lshr i32 %v38, 9
  %v53 = zext i32 %v51 to i64
  %v54 = zext i32 %v52 to i64
  %v55 = add i64 %v54, 512
  %v56 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v53
  %v57 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v55
  %v58 = load <2 x i32>, ptr addrspace(3) %v56, align 8
  %v59 = load <2 x i32>, ptr addrspace(3) %v57, align 8
  %v60 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v58, <2 x i32> %v59)
  %v61 = and i32 %v39, 511
  %v62 = lshr i32 %v39, 9
  %v63 = zext i32 %v61 to i64
  %v64 = zext i32 %v62 to i64
  %v65 = add i64 %v64, 512
  %v66 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v63
  %v67 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v65
  %v68 = load <2 x i32>, ptr addrspace(3) %v66, align 8
  %v69 = load <2 x i32>, ptr addrspace(3) %v67, align 8
  %v70 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v68, <2 x i32> %v69)
  %v71 = and i32 %v40, 511
  %v72 = lshr i32 %v40, 9
  %v73 = zext i32 %v71 to i64
  %v74 = zext i32 %v72 to i64
  %v75 = add i64 %v74, 512
  %v76 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v73
  %v77 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v75
  %v78 = load <2 x i32>, ptr addrspace(3) %v76, align 8
  %v79 = load <2 x i32>, ptr addrspace(3) %v77, align 8
  %v80 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v78, <2 x i32> %v79)
  %v81 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v50, <2 x i32> %v60)
  %v82 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v70, <2 x i32> %v80)
  %v83 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %v20
  %v84 = getelementptr inbounds i8, ptr addrspace(1) %v83, i64 16
  %v85 = load <4 x i32>, ptr addrspace(1) %v83, align 16
  %v86 = load <4 x i32>, ptr addrspace(1) %v84, align 16
  %v87 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v85, i1 true, <4 x i32> %v81, <8 x i32> zeroinitializer, i1 false)
  %v88 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v86, i1 true, <4 x i32> %v82, <8 x i32> zeroinitializer, i1 false)
  %v89 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v87, i32 %v35)
  %v90 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v89, <8 x i32> %v88, i32 %v36)
  %v91 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %v20
  %v92 = getelementptr inbounds i8, ptr addrspace(1) %v91, i64 16
  %v93 = load <4 x i32>, ptr addrspace(1) %v91, align 16
  %v94 = load <4 x i32>, ptr addrspace(1) %v92, align 16
  %v95 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v93, i1 true, <4 x i32> %v81, <8 x i32> zeroinitializer, i1 false)
  %v96 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v94, i1 true, <4 x i32> %v82, <8 x i32> zeroinitializer, i1 false)
  %v97 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v95, i32 %v35)
  %v98 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v97, <8 x i32> %v96, i32 %v36)
  %v99 = shl i64 %ib1_hi, 5
  %v100 = shl i64 %ib1_hi, 3
  %v101 = add i64 %v100, 2
  %v102 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v101
  %v103 = load <2 x i32>, ptr addrspace(1) %v102, align 2
  %v104 = extractelement <2 x i32> %v103, i32 0
  %v105 = extractelement <2 x i32> %v103, i32 1
  %v106 = add i64 %ib1_hi, 66
  %v107 = getelementptr inbounds i8, ptr addrspace(1) %blkd_hi, i64 %v106
  %v108 = load i8, ptr addrspace(1) %v107, align 1
  %v109 = zext i8 %v108 to i32
  %v110 = and i32 %v109, 15
  %v111 = lshr i32 %v109, 4
  %v112 = shl i32 %v110, 1
  %v113 = shl i32 %v111, 1
  %v114 = or i32 %v112, 1
  %v115 = or i32 %v113, 1
  %v116 = and i32 %v104, 65535
  %v117 = lshr i32 %v104, 16
  %v118 = and i32 %v105, 65535
  %v119 = lshr i32 %v105, 16
  %v120 = and i32 %v116, 511
  %v121 = lshr i32 %v116, 9
  %v122 = zext i32 %v120 to i64
  %v123 = zext i32 %v121 to i64
  %v124 = add i64 %v123, 512
  %v125 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v122
  %v126 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v124
  %v127 = load <2 x i32>, ptr addrspace(3) %v125, align 8
  %v128 = load <2 x i32>, ptr addrspace(3) %v126, align 8
  %v129 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v127, <2 x i32> %v128)
  %v130 = and i32 %v117, 511
  %v131 = lshr i32 %v117, 9
  %v132 = zext i32 %v130 to i64
  %v133 = zext i32 %v131 to i64
  %v134 = add i64 %v133, 512
  %v135 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v132
  %v136 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v134
  %v137 = load <2 x i32>, ptr addrspace(3) %v135, align 8
  %v138 = load <2 x i32>, ptr addrspace(3) %v136, align 8
  %v139 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v137, <2 x i32> %v138)
  %v140 = and i32 %v118, 511
  %v141 = lshr i32 %v118, 9
  %v142 = zext i32 %v140 to i64
  %v143 = zext i32 %v141 to i64
  %v144 = add i64 %v143, 512
  %v145 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v142
  %v146 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v144
  %v147 = load <2 x i32>, ptr addrspace(3) %v145, align 8
  %v148 = load <2 x i32>, ptr addrspace(3) %v146, align 8
  %v149 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v147, <2 x i32> %v148)
  %v150 = and i32 %v119, 511
  %v151 = lshr i32 %v119, 9
  %v152 = zext i32 %v150 to i64
  %v153 = zext i32 %v151 to i64
  %v154 = add i64 %v153, 512
  %v155 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v152
  %v156 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v154
  %v157 = load <2 x i32>, ptr addrspace(3) %v155, align 8
  %v158 = load <2 x i32>, ptr addrspace(3) %v156, align 8
  %v159 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v157, <2 x i32> %v158)
  %v160 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v129, <2 x i32> %v139)
  %v161 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v149, <2 x i32> %v159)
  %v162 = getelementptr inbounds i8, ptr addrspace(1) %px0b_hi, i64 %v99
  %v163 = getelementptr inbounds i8, ptr addrspace(1) %v162, i64 16
  %v164 = load <4 x i32>, ptr addrspace(1) %v162, align 16
  %v165 = load <4 x i32>, ptr addrspace(1) %v163, align 16
  %v166 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v164, i1 true, <4 x i32> %v160, <8 x i32> zeroinitializer, i1 false)
  %v167 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v165, i1 true, <4 x i32> %v161, <8 x i32> zeroinitializer, i1 false)
  %v168 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v90, <8 x i32> %v166, i32 %v114)
  %v169 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v168, <8 x i32> %v167, i32 %v115)
  %v170 = getelementptr inbounds i8, ptr addrspace(1) %px1b_hi, i64 %v99
  %v171 = getelementptr inbounds i8, ptr addrspace(1) %v170, i64 16
  %v172 = load <4 x i32>, ptr addrspace(1) %v170, align 16
  %v173 = load <4 x i32>, ptr addrspace(1) %v171, align 16
  %v174 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v172, i1 true, <4 x i32> %v160, <8 x i32> zeroinitializer, i1 false)
  %v175 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v173, i1 true, <4 x i32> %v161, <8 x i32> zeroinitializer, i1 false)
  %v176 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v98, <8 x i32> %v174, i32 %v114)
  %v177 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v176, <8 x i32> %v175, i32 %v115)
  %v178 = add i64 %k64_o_hi, %b0_64
  %v179 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v178
  %v180 = load float, ptr addrspace(1) %v179, align 4
  %v181 = bitcast float %v180 to i32
  %v182 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v181)
  %v183 = bitcast i32 %v182 to float
  %v184 = extractelement <8 x i32> %v169, i32 0
  %v185 = sitofp i32 %v184 to float
  %v186 = fmul float %v183, %dd_hi
  %v187 = extractelement <8 x float> %sg0_hi, i32 0
  %v188 = call float @llvm.fma.f32(float %v186, float %v185, float %v187)
  %v189 = insertelement <8 x float> %sg0_hi, float %v188, i32 0
  %v190 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v181)
  %v191 = bitcast i32 %v190 to float
  %v192 = extractelement <8 x i32> %v169, i32 1
  %v193 = sitofp i32 %v192 to float
  %v194 = fmul float %v191, %dd_hi
  %v195 = extractelement <8 x float> %v189, i32 1
  %v196 = call float @llvm.fma.f32(float %v194, float %v193, float %v195)
  %v197 = insertelement <8 x float> %v189, float %v196, i32 1
  %v198 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v181)
  %v199 = bitcast i32 %v198 to float
  %v200 = extractelement <8 x i32> %v169, i32 2
  %v201 = sitofp i32 %v200 to float
  %v202 = fmul float %v199, %dd_hi
  %v203 = extractelement <8 x float> %v197, i32 2
  %v204 = call float @llvm.fma.f32(float %v202, float %v201, float %v203)
  %v205 = insertelement <8 x float> %v197, float %v204, i32 2
  %v206 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v181)
  %v207 = bitcast i32 %v206 to float
  %v208 = extractelement <8 x i32> %v169, i32 3
  %v209 = sitofp i32 %v208 to float
  %v210 = fmul float %v207, %dd_hi
  %v211 = extractelement <8 x float> %v205, i32 3
  %v212 = call float @llvm.fma.f32(float %v210, float %v209, float %v211)
  %v213 = insertelement <8 x float> %v205, float %v212, i32 3
  %v214 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v181)
  %v215 = bitcast i32 %v214 to float
  %v216 = extractelement <8 x i32> %v169, i32 4
  %v217 = sitofp i32 %v216 to float
  %v218 = fmul float %v215, %dd_hi
  %v219 = extractelement <8 x float> %v213, i32 4
  %v220 = call float @llvm.fma.f32(float %v218, float %v217, float %v219)
  %v221 = insertelement <8 x float> %v213, float %v220, i32 4
  %v222 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v181)
  %v223 = bitcast i32 %v222 to float
  %v224 = extractelement <8 x i32> %v169, i32 5
  %v225 = sitofp i32 %v224 to float
  %v226 = fmul float %v223, %dd_hi
  %v227 = extractelement <8 x float> %v221, i32 5
  %v228 = call float @llvm.fma.f32(float %v226, float %v225, float %v227)
  %v229 = insertelement <8 x float> %v221, float %v228, i32 5
  %v230 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v181)
  %v231 = bitcast i32 %v230 to float
  %v232 = extractelement <8 x i32> %v169, i32 6
  %v233 = sitofp i32 %v232 to float
  %v234 = fmul float %v231, %dd_hi
  %v235 = extractelement <8 x float> %v229, i32 6
  %v236 = call float @llvm.fma.f32(float %v234, float %v233, float %v235)
  %v237 = insertelement <8 x float> %v229, float %v236, i32 6
  %v238 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v181)
  %v239 = bitcast i32 %v238 to float
  %v240 = extractelement <8 x i32> %v169, i32 7
  %v241 = sitofp i32 %v240 to float
  %v242 = fmul float %v239, %dd_hi
  %v243 = extractelement <8 x float> %v237, i32 7
  %v244 = call float @llvm.fma.f32(float %v242, float %v241, float %v243)
  %v245 = insertelement <8 x float> %v237, float %v244, i32 7
  %sg0_hi_n = bitcast <8 x float> %v245 to <8 x float>
  %v246 = add i64 %k64_o_hi, %b1_64
  %v247 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v246
  %v248 = load float, ptr addrspace(1) %v247, align 4
  %v249 = bitcast float %v248 to i32
  %v250 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v249)
  %v251 = bitcast i32 %v250 to float
  %v252 = extractelement <8 x i32> %v177, i32 0
  %v253 = sitofp i32 %v252 to float
  %v254 = fmul float %v251, %dd_hi
  %v255 = extractelement <8 x float> %sg1_hi, i32 0
  %v256 = call float @llvm.fma.f32(float %v254, float %v253, float %v255)
  %v257 = insertelement <8 x float> %sg1_hi, float %v256, i32 0
  %v258 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v249)
  %v259 = bitcast i32 %v258 to float
  %v260 = extractelement <8 x i32> %v177, i32 1
  %v261 = sitofp i32 %v260 to float
  %v262 = fmul float %v259, %dd_hi
  %v263 = extractelement <8 x float> %v257, i32 1
  %v264 = call float @llvm.fma.f32(float %v262, float %v261, float %v263)
  %v265 = insertelement <8 x float> %v257, float %v264, i32 1
  %v266 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v249)
  %v267 = bitcast i32 %v266 to float
  %v268 = extractelement <8 x i32> %v177, i32 2
  %v269 = sitofp i32 %v268 to float
  %v270 = fmul float %v267, %dd_hi
  %v271 = extractelement <8 x float> %v265, i32 2
  %v272 = call float @llvm.fma.f32(float %v270, float %v269, float %v271)
  %v273 = insertelement <8 x float> %v265, float %v272, i32 2
  %v274 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v249)
  %v275 = bitcast i32 %v274 to float
  %v276 = extractelement <8 x i32> %v177, i32 3
  %v277 = sitofp i32 %v276 to float
  %v278 = fmul float %v275, %dd_hi
  %v279 = extractelement <8 x float> %v273, i32 3
  %v280 = call float @llvm.fma.f32(float %v278, float %v277, float %v279)
  %v281 = insertelement <8 x float> %v273, float %v280, i32 3
  %v282 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v249)
  %v283 = bitcast i32 %v282 to float
  %v284 = extractelement <8 x i32> %v177, i32 4
  %v285 = sitofp i32 %v284 to float
  %v286 = fmul float %v283, %dd_hi
  %v287 = extractelement <8 x float> %v281, i32 4
  %v288 = call float @llvm.fma.f32(float %v286, float %v285, float %v287)
  %v289 = insertelement <8 x float> %v281, float %v288, i32 4
  %v290 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v249)
  %v291 = bitcast i32 %v290 to float
  %v292 = extractelement <8 x i32> %v177, i32 5
  %v293 = sitofp i32 %v292 to float
  %v294 = fmul float %v291, %dd_hi
  %v295 = extractelement <8 x float> %v289, i32 5
  %v296 = call float @llvm.fma.f32(float %v294, float %v293, float %v295)
  %v297 = insertelement <8 x float> %v289, float %v296, i32 5
  %v298 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v249)
  %v299 = bitcast i32 %v298 to float
  %v300 = extractelement <8 x i32> %v177, i32 6
  %v301 = sitofp i32 %v300 to float
  %v302 = fmul float %v299, %dd_hi
  %v303 = extractelement <8 x float> %v297, i32 6
  %v304 = call float @llvm.fma.f32(float %v302, float %v301, float %v303)
  %v305 = insertelement <8 x float> %v297, float %v304, i32 6
  %v306 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v249)
  %v307 = bitcast i32 %v306 to float
  %v308 = extractelement <8 x i32> %v177, i32 7
  %v309 = sitofp i32 %v308 to float
  %v310 = fmul float %v307, %dd_hi
  %v311 = extractelement <8 x float> %v305, i32 7
  %v312 = call float @llvm.fma.f32(float %v310, float %v309, float %v311)
  %v313 = insertelement <8 x float> %v305, float %v312, i32 7
  %sg1_hi_n = bitcast <8 x float> %v313 to <8 x float>
  %gr_hi_n = add i32 %gr_hi, 1
  %gr_hi_c = icmp ult i32 %gr_hi_n, 4
  br i1 %gr_hi_c, label %gloop_hi, label %bloop_hi_end

bloop_hi_end:
  %fa0_hi_e = phi <8 x float> [ %sg0_hi_n, %gloop_hi ]
  %fa1_hi_e = phi <8 x float> [ %sg1_hi_n, %gloop_hi ]
  %bi_hi_n = add i32 %bi_hi, 1
  br label %bloop_hi

store_hi:
  br i1 %row_ok, label %do_st_hi, label %exit
do_st_hi:
  %ob0_0_hi = add i32 %half, 0
  %ok0_0_hi = icmp ult i32 %ob0_0_hi, %B
  br i1 %ok0_0_hi, label %st0_0_hi, label %nx0_0_hi
st0_0_hi:
  %v314 = extractelement <8 x float> %fa0_hi, i32 0
  %v315 = zext i32 %ob0_0_hi to i64
  %v316 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v315
  %v317 = load float, ptr addrspace(1) %v316, align 4
  %v318 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v315
  %v319 = load i32, ptr addrspace(1) %v318, align 4
  %v320 = zext i32 %v319 to i64
  %v321 = mul i64 %v320, %M64
  %v322 = add i64 %v321, %row64
  %v323 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v322
  %v324 = fmul float %v314, %v317
  %_at0_0_hi = atomicrmw fadd ptr addrspace(1) %v323, float %v324 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_0_hi
nx0_0_hi:
  %ob0_1_hi = add i32 %half, 2
  %ok0_1_hi = icmp ult i32 %ob0_1_hi, %B
  br i1 %ok0_1_hi, label %st0_1_hi, label %nx0_1_hi
st0_1_hi:
  %v325 = extractelement <8 x float> %fa0_hi, i32 1
  %v326 = zext i32 %ob0_1_hi to i64
  %v327 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v326
  %v328 = load float, ptr addrspace(1) %v327, align 4
  %v329 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v326
  %v330 = load i32, ptr addrspace(1) %v329, align 4
  %v331 = zext i32 %v330 to i64
  %v332 = mul i64 %v331, %M64
  %v333 = add i64 %v332, %row64
  %v334 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v333
  %v335 = fmul float %v325, %v328
  %_at0_1_hi = atomicrmw fadd ptr addrspace(1) %v334, float %v335 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_1_hi
nx0_1_hi:
  %ob0_2_hi = add i32 %half, 4
  %ok0_2_hi = icmp ult i32 %ob0_2_hi, %B
  br i1 %ok0_2_hi, label %st0_2_hi, label %nx0_2_hi
st0_2_hi:
  %v336 = extractelement <8 x float> %fa0_hi, i32 2
  %v337 = zext i32 %ob0_2_hi to i64
  %v338 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v337
  %v339 = load float, ptr addrspace(1) %v338, align 4
  %v340 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v337
  %v341 = load i32, ptr addrspace(1) %v340, align 4
  %v342 = zext i32 %v341 to i64
  %v343 = mul i64 %v342, %M64
  %v344 = add i64 %v343, %row64
  %v345 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v344
  %v346 = fmul float %v336, %v339
  %_at0_2_hi = atomicrmw fadd ptr addrspace(1) %v345, float %v346 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_2_hi
nx0_2_hi:
  %ob0_3_hi = add i32 %half, 6
  %ok0_3_hi = icmp ult i32 %ob0_3_hi, %B
  br i1 %ok0_3_hi, label %st0_3_hi, label %nx0_3_hi
st0_3_hi:
  %v347 = extractelement <8 x float> %fa0_hi, i32 3
  %v348 = zext i32 %ob0_3_hi to i64
  %v349 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v348
  %v350 = load float, ptr addrspace(1) %v349, align 4
  %v351 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v348
  %v352 = load i32, ptr addrspace(1) %v351, align 4
  %v353 = zext i32 %v352 to i64
  %v354 = mul i64 %v353, %M64
  %v355 = add i64 %v354, %row64
  %v356 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v355
  %v357 = fmul float %v347, %v350
  %_at0_3_hi = atomicrmw fadd ptr addrspace(1) %v356, float %v357 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_3_hi
nx0_3_hi:
  %ob0_4_hi = add i32 %half, 8
  %ok0_4_hi = icmp ult i32 %ob0_4_hi, %B
  br i1 %ok0_4_hi, label %st0_4_hi, label %nx0_4_hi
st0_4_hi:
  %v358 = extractelement <8 x float> %fa0_hi, i32 4
  %v359 = zext i32 %ob0_4_hi to i64
  %v360 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v359
  %v361 = load float, ptr addrspace(1) %v360, align 4
  %v362 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v359
  %v363 = load i32, ptr addrspace(1) %v362, align 4
  %v364 = zext i32 %v363 to i64
  %v365 = mul i64 %v364, %M64
  %v366 = add i64 %v365, %row64
  %v367 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v366
  %v368 = fmul float %v358, %v361
  %_at0_4_hi = atomicrmw fadd ptr addrspace(1) %v367, float %v368 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_4_hi
nx0_4_hi:
  %ob0_5_hi = add i32 %half, 10
  %ok0_5_hi = icmp ult i32 %ob0_5_hi, %B
  br i1 %ok0_5_hi, label %st0_5_hi, label %nx0_5_hi
st0_5_hi:
  %v369 = extractelement <8 x float> %fa0_hi, i32 5
  %v370 = zext i32 %ob0_5_hi to i64
  %v371 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v370
  %v372 = load float, ptr addrspace(1) %v371, align 4
  %v373 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v370
  %v374 = load i32, ptr addrspace(1) %v373, align 4
  %v375 = zext i32 %v374 to i64
  %v376 = mul i64 %v375, %M64
  %v377 = add i64 %v376, %row64
  %v378 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v377
  %v379 = fmul float %v369, %v372
  %_at0_5_hi = atomicrmw fadd ptr addrspace(1) %v378, float %v379 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_5_hi
nx0_5_hi:
  %ob0_6_hi = add i32 %half, 12
  %ok0_6_hi = icmp ult i32 %ob0_6_hi, %B
  br i1 %ok0_6_hi, label %st0_6_hi, label %nx0_6_hi
st0_6_hi:
  %v380 = extractelement <8 x float> %fa0_hi, i32 6
  %v381 = zext i32 %ob0_6_hi to i64
  %v382 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v381
  %v383 = load float, ptr addrspace(1) %v382, align 4
  %v384 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v381
  %v385 = load i32, ptr addrspace(1) %v384, align 4
  %v386 = zext i32 %v385 to i64
  %v387 = mul i64 %v386, %M64
  %v388 = add i64 %v387, %row64
  %v389 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v388
  %v390 = fmul float %v380, %v383
  %_at0_6_hi = atomicrmw fadd ptr addrspace(1) %v389, float %v390 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_6_hi
nx0_6_hi:
  %ob0_7_hi = add i32 %half, 14
  %ok0_7_hi = icmp ult i32 %ob0_7_hi, %B
  br i1 %ok0_7_hi, label %st0_7_hi, label %nx0_7_hi
st0_7_hi:
  %v391 = extractelement <8 x float> %fa0_hi, i32 7
  %v392 = zext i32 %ob0_7_hi to i64
  %v393 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v392
  %v394 = load float, ptr addrspace(1) %v393, align 4
  %v395 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v392
  %v396 = load i32, ptr addrspace(1) %v395, align 4
  %v397 = zext i32 %v396 to i64
  %v398 = mul i64 %v397, %M64
  %v399 = add i64 %v398, %row64
  %v400 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v399
  %v401 = fmul float %v391, %v394
  %_at0_7_hi = atomicrmw fadd ptr addrspace(1) %v400, float %v401 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_7_hi
nx0_7_hi:
  %ob1_0_hi = add i32 %half, 16
  %ok1_0_hi = icmp ult i32 %ob1_0_hi, %B
  br i1 %ok1_0_hi, label %st1_0_hi, label %nx1_0_hi
st1_0_hi:
  %v402 = extractelement <8 x float> %fa1_hi, i32 0
  %v403 = zext i32 %ob1_0_hi to i64
  %v404 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v403
  %v405 = load float, ptr addrspace(1) %v404, align 4
  %v406 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v403
  %v407 = load i32, ptr addrspace(1) %v406, align 4
  %v408 = zext i32 %v407 to i64
  %v409 = mul i64 %v408, %M64
  %v410 = add i64 %v409, %row64
  %v411 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v410
  %v412 = fmul float %v402, %v405
  %_at1_0_hi = atomicrmw fadd ptr addrspace(1) %v411, float %v412 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_0_hi
nx1_0_hi:
  %ob1_1_hi = add i32 %half, 18
  %ok1_1_hi = icmp ult i32 %ob1_1_hi, %B
  br i1 %ok1_1_hi, label %st1_1_hi, label %nx1_1_hi
st1_1_hi:
  %v413 = extractelement <8 x float> %fa1_hi, i32 1
  %v414 = zext i32 %ob1_1_hi to i64
  %v415 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v414
  %v416 = load float, ptr addrspace(1) %v415, align 4
  %v417 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v414
  %v418 = load i32, ptr addrspace(1) %v417, align 4
  %v419 = zext i32 %v418 to i64
  %v420 = mul i64 %v419, %M64
  %v421 = add i64 %v420, %row64
  %v422 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v421
  %v423 = fmul float %v413, %v416
  %_at1_1_hi = atomicrmw fadd ptr addrspace(1) %v422, float %v423 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_1_hi
nx1_1_hi:
  %ob1_2_hi = add i32 %half, 20
  %ok1_2_hi = icmp ult i32 %ob1_2_hi, %B
  br i1 %ok1_2_hi, label %st1_2_hi, label %nx1_2_hi
st1_2_hi:
  %v424 = extractelement <8 x float> %fa1_hi, i32 2
  %v425 = zext i32 %ob1_2_hi to i64
  %v426 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v425
  %v427 = load float, ptr addrspace(1) %v426, align 4
  %v428 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v425
  %v429 = load i32, ptr addrspace(1) %v428, align 4
  %v430 = zext i32 %v429 to i64
  %v431 = mul i64 %v430, %M64
  %v432 = add i64 %v431, %row64
  %v433 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v432
  %v434 = fmul float %v424, %v427
  %_at1_2_hi = atomicrmw fadd ptr addrspace(1) %v433, float %v434 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_2_hi
nx1_2_hi:
  %ob1_3_hi = add i32 %half, 22
  %ok1_3_hi = icmp ult i32 %ob1_3_hi, %B
  br i1 %ok1_3_hi, label %st1_3_hi, label %nx1_3_hi
st1_3_hi:
  %v435 = extractelement <8 x float> %fa1_hi, i32 3
  %v436 = zext i32 %ob1_3_hi to i64
  %v437 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v436
  %v438 = load float, ptr addrspace(1) %v437, align 4
  %v439 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v436
  %v440 = load i32, ptr addrspace(1) %v439, align 4
  %v441 = zext i32 %v440 to i64
  %v442 = mul i64 %v441, %M64
  %v443 = add i64 %v442, %row64
  %v444 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v443
  %v445 = fmul float %v435, %v438
  %_at1_3_hi = atomicrmw fadd ptr addrspace(1) %v444, float %v445 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_3_hi
nx1_3_hi:
  %ob1_4_hi = add i32 %half, 24
  %ok1_4_hi = icmp ult i32 %ob1_4_hi, %B
  br i1 %ok1_4_hi, label %st1_4_hi, label %nx1_4_hi
st1_4_hi:
  %v446 = extractelement <8 x float> %fa1_hi, i32 4
  %v447 = zext i32 %ob1_4_hi to i64
  %v448 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v447
  %v449 = load float, ptr addrspace(1) %v448, align 4
  %v450 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v447
  %v451 = load i32, ptr addrspace(1) %v450, align 4
  %v452 = zext i32 %v451 to i64
  %v453 = mul i64 %v452, %M64
  %v454 = add i64 %v453, %row64
  %v455 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v454
  %v456 = fmul float %v446, %v449
  %_at1_4_hi = atomicrmw fadd ptr addrspace(1) %v455, float %v456 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_4_hi
nx1_4_hi:
  %ob1_5_hi = add i32 %half, 26
  %ok1_5_hi = icmp ult i32 %ob1_5_hi, %B
  br i1 %ok1_5_hi, label %st1_5_hi, label %nx1_5_hi
st1_5_hi:
  %v457 = extractelement <8 x float> %fa1_hi, i32 5
  %v458 = zext i32 %ob1_5_hi to i64
  %v459 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v458
  %v460 = load float, ptr addrspace(1) %v459, align 4
  %v461 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v458
  %v462 = load i32, ptr addrspace(1) %v461, align 4
  %v463 = zext i32 %v462 to i64
  %v464 = mul i64 %v463, %M64
  %v465 = add i64 %v464, %row64
  %v466 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v465
  %v467 = fmul float %v457, %v460
  %_at1_5_hi = atomicrmw fadd ptr addrspace(1) %v466, float %v467 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_5_hi
nx1_5_hi:
  %ob1_6_hi = add i32 %half, 28
  %ok1_6_hi = icmp ult i32 %ob1_6_hi, %B
  br i1 %ok1_6_hi, label %st1_6_hi, label %nx1_6_hi
st1_6_hi:
  %v468 = extractelement <8 x float> %fa1_hi, i32 6
  %v469 = zext i32 %ob1_6_hi to i64
  %v470 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v469
  %v471 = load float, ptr addrspace(1) %v470, align 4
  %v472 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v469
  %v473 = load i32, ptr addrspace(1) %v472, align 4
  %v474 = zext i32 %v473 to i64
  %v475 = mul i64 %v474, %M64
  %v476 = add i64 %v475, %row64
  %v477 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v476
  %v478 = fmul float %v468, %v471
  %_at1_6_hi = atomicrmw fadd ptr addrspace(1) %v477, float %v478 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_6_hi
nx1_6_hi:
  %ob1_7_hi = add i32 %half, 30
  %ok1_7_hi = icmp ult i32 %ob1_7_hi, %B
  br i1 %ok1_7_hi, label %st1_7_hi, label %nx1_7_hi
st1_7_hi:
  %v479 = extractelement <8 x float> %fa1_hi, i32 7
  %v480 = zext i32 %ob1_7_hi to i64
  %v481 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v480
  %v482 = load float, ptr addrspace(1) %v481, align 4
  %v483 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v480
  %v484 = load i32, ptr addrspace(1) %v483, align 4
  %v485 = zext i32 %v484 to i64
  %v486 = mul i64 %v485, %M64
  %v487 = add i64 %v486, %row64
  %v488 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v487
  %v489 = fmul float %v479, %v482
  %_at1_7_hi = atomicrmw fadd ptr addrspace(1) %v488, float %v489 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx1_7_hi
nx1_7_hi:
  br label %exit

bloop_lo:
  %bi_lo = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %fa0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %fa0_lo_e, %bloop_lo_end ]
  %cbi_lo = icmp ult i32 %bi_lo, %nb
  br i1 %cbi_lo, label %bbody_lo, label %store_lo

bbody_lo:
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 74
  %blkd_lo = getelementptr inbounds i8, ptr addrspace(1) %wd_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds i8, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %dd0_lo  = call float @w4_load_f16(ptr addrspace(1) %blkd_lo)
  %dd_lo   = fmul float %dd0_lo, 1.250000e-01
  %k64_b0_lo = shl i64 %bi64_lo, 2
  br label %gloop_lo

gloop_lo:
  %gr_lo = phi i32 [ 0, %bbody_lo ], [ %gr_lo_n, %gloop_lo ]
  %sg0_lo = phi <8 x float> [ %fa0_lo, %bbody_lo ], [ %sg0_lo_n, %gloop_lo ]
  %gr64_lo  = zext i32 %gr_lo to i64
  %ib0_lo   = shl i64 %gr64_lo, 1
  %ib1_lo   = or i64 %ib0_lo, 1
  %k64_i_lo = add i64 %k64_b0_lo, %gr64_lo
  %k64_o_lo = shl i64 %k64_i_lo, 5
  %v490 = shl i64 %ib0_lo, 5
  %v491 = shl i64 %ib0_lo, 3
  %v492 = add i64 %v491, 2
  %v493 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v492
  %v494 = load <2 x i32>, ptr addrspace(1) %v493, align 2
  %v495 = extractelement <2 x i32> %v494, i32 0
  %v496 = extractelement <2 x i32> %v494, i32 1
  %v497 = add i64 %ib0_lo, 66
  %v498 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v497
  %v499 = load i8, ptr addrspace(1) %v498, align 1
  %v500 = zext i8 %v499 to i32
  %v501 = and i32 %v500, 15
  %v502 = lshr i32 %v500, 4
  %v503 = shl i32 %v501, 1
  %v504 = shl i32 %v502, 1
  %v505 = or i32 %v503, 1
  %v506 = or i32 %v504, 1
  %v507 = and i32 %v495, 65535
  %v508 = lshr i32 %v495, 16
  %v509 = and i32 %v496, 65535
  %v510 = lshr i32 %v496, 16
  %v511 = and i32 %v507, 511
  %v512 = lshr i32 %v507, 9
  %v513 = zext i32 %v511 to i64
  %v514 = zext i32 %v512 to i64
  %v515 = add i64 %v514, 512
  %v516 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v513
  %v517 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v515
  %v518 = load <2 x i32>, ptr addrspace(3) %v516, align 8
  %v519 = load <2 x i32>, ptr addrspace(3) %v517, align 8
  %v520 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v518, <2 x i32> %v519)
  %v521 = and i32 %v508, 511
  %v522 = lshr i32 %v508, 9
  %v523 = zext i32 %v521 to i64
  %v524 = zext i32 %v522 to i64
  %v525 = add i64 %v524, 512
  %v526 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v523
  %v527 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v525
  %v528 = load <2 x i32>, ptr addrspace(3) %v526, align 8
  %v529 = load <2 x i32>, ptr addrspace(3) %v527, align 8
  %v530 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v528, <2 x i32> %v529)
  %v531 = and i32 %v509, 511
  %v532 = lshr i32 %v509, 9
  %v533 = zext i32 %v531 to i64
  %v534 = zext i32 %v532 to i64
  %v535 = add i64 %v534, 512
  %v536 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v533
  %v537 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v535
  %v538 = load <2 x i32>, ptr addrspace(3) %v536, align 8
  %v539 = load <2 x i32>, ptr addrspace(3) %v537, align 8
  %v540 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v538, <2 x i32> %v539)
  %v541 = and i32 %v510, 511
  %v542 = lshr i32 %v510, 9
  %v543 = zext i32 %v541 to i64
  %v544 = zext i32 %v542 to i64
  %v545 = add i64 %v544, 512
  %v546 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v543
  %v547 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v545
  %v548 = load <2 x i32>, ptr addrspace(3) %v546, align 8
  %v549 = load <2 x i32>, ptr addrspace(3) %v547, align 8
  %v550 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v548, <2 x i32> %v549)
  %v551 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v520, <2 x i32> %v530)
  %v552 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v540, <2 x i32> %v550)
  %v553 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %v490
  %v554 = getelementptr inbounds i8, ptr addrspace(1) %v553, i64 16
  %v555 = load <4 x i32>, ptr addrspace(1) %v553, align 16
  %v556 = load <4 x i32>, ptr addrspace(1) %v554, align 16
  %v557 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v555, i1 true, <4 x i32> %v551, <8 x i32> zeroinitializer, i1 false)
  %v558 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v556, i1 true, <4 x i32> %v552, <8 x i32> zeroinitializer, i1 false)
  %v559 = call <8 x i32> @w12_mad_v8i32(<8 x i32> zeroinitializer, <8 x i32> %v557, i32 %v505)
  %v560 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v559, <8 x i32> %v558, i32 %v506)
  %v561 = shl i64 %ib1_lo, 5
  %v562 = shl i64 %ib1_lo, 3
  %v563 = add i64 %v562, 2
  %v564 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v563
  %v565 = load <2 x i32>, ptr addrspace(1) %v564, align 2
  %v566 = extractelement <2 x i32> %v565, i32 0
  %v567 = extractelement <2 x i32> %v565, i32 1
  %v568 = add i64 %ib1_lo, 66
  %v569 = getelementptr inbounds i8, ptr addrspace(1) %blkd_lo, i64 %v568
  %v570 = load i8, ptr addrspace(1) %v569, align 1
  %v571 = zext i8 %v570 to i32
  %v572 = and i32 %v571, 15
  %v573 = lshr i32 %v571, 4
  %v574 = shl i32 %v572, 1
  %v575 = shl i32 %v573, 1
  %v576 = or i32 %v574, 1
  %v577 = or i32 %v575, 1
  %v578 = and i32 %v566, 65535
  %v579 = lshr i32 %v566, 16
  %v580 = and i32 %v567, 65535
  %v581 = lshr i32 %v567, 16
  %v582 = and i32 %v578, 511
  %v583 = lshr i32 %v578, 9
  %v584 = zext i32 %v582 to i64
  %v585 = zext i32 %v583 to i64
  %v586 = add i64 %v585, 512
  %v587 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v584
  %v588 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v586
  %v589 = load <2 x i32>, ptr addrspace(3) %v587, align 8
  %v590 = load <2 x i32>, ptr addrspace(3) %v588, align 8
  %v591 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v589, <2 x i32> %v590)
  %v592 = and i32 %v579, 511
  %v593 = lshr i32 %v579, 9
  %v594 = zext i32 %v592 to i64
  %v595 = zext i32 %v593 to i64
  %v596 = add i64 %v595, 512
  %v597 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v594
  %v598 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v596
  %v599 = load <2 x i32>, ptr addrspace(3) %v597, align 8
  %v600 = load <2 x i32>, ptr addrspace(3) %v598, align 8
  %v601 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v599, <2 x i32> %v600)
  %v602 = and i32 %v580, 511
  %v603 = lshr i32 %v580, 9
  %v604 = zext i32 %v602 to i64
  %v605 = zext i32 %v603 to i64
  %v606 = add i64 %v605, 512
  %v607 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v604
  %v608 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v606
  %v609 = load <2 x i32>, ptr addrspace(3) %v607, align 8
  %v610 = load <2 x i32>, ptr addrspace(3) %v608, align 8
  %v611 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v609, <2 x i32> %v610)
  %v612 = and i32 %v581, 511
  %v613 = lshr i32 %v581, 9
  %v614 = zext i32 %v612 to i64
  %v615 = zext i32 %v613 to i64
  %v616 = add i64 %v615, 512
  %v617 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v614
  %v618 = getelementptr inbounds [640 x <2 x i32>], ptr addrspace(3) @w12_dn_iq2xs_lds, i64 0, i64 %v616
  %v619 = load <2 x i32>, ptr addrspace(3) %v617, align 8
  %v620 = load <2 x i32>, ptr addrspace(3) %v618, align 8
  %v621 = call <2 x i32> @w12_sign_i8_8(<2 x i32> %v619, <2 x i32> %v620)
  %v622 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v591, <2 x i32> %v601)
  %v623 = call <4 x i32> @w12_pack2_i8(<2 x i32> %v611, <2 x i32> %v621)
  %v624 = getelementptr inbounds i8, ptr addrspace(1) %px0b_lo, i64 %v561
  %v625 = getelementptr inbounds i8, ptr addrspace(1) %v624, i64 16
  %v626 = load <4 x i32>, ptr addrspace(1) %v624, align 16
  %v627 = load <4 x i32>, ptr addrspace(1) %v625, align 16
  %v628 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v626, i1 true, <4 x i32> %v622, <8 x i32> zeroinitializer, i1 false)
  %v629 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %v627, i1 true, <4 x i32> %v623, <8 x i32> zeroinitializer, i1 false)
  %v630 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v560, <8 x i32> %v628, i32 %v576)
  %v631 = call <8 x i32> @w12_mad_v8i32(<8 x i32> %v630, <8 x i32> %v629, i32 %v577)
  %v632 = add i64 %k64_o_lo, %b0_64
  %v633 = getelementptr inbounds float, ptr addrspace(1) %mid_sc, i64 %v632
  %v634 = load float, ptr addrspace(1) %v633, align 4
  %v635 = bitcast float %v634 to i32
  %v636 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a0, i32 %v635)
  %v637 = bitcast i32 %v636 to float
  %v638 = extractelement <8 x i32> %v631, i32 0
  %v639 = sitofp i32 %v638 to float
  %v640 = fmul float %v637, %dd_lo
  %v641 = extractelement <8 x float> %sg0_lo, i32 0
  %v642 = call float @llvm.fma.f32(float %v640, float %v639, float %v641)
  %v643 = insertelement <8 x float> %sg0_lo, float %v642, i32 0
  %v644 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a1, i32 %v635)
  %v645 = bitcast i32 %v644 to float
  %v646 = extractelement <8 x i32> %v631, i32 1
  %v647 = sitofp i32 %v646 to float
  %v648 = fmul float %v645, %dd_lo
  %v649 = extractelement <8 x float> %v643, i32 1
  %v650 = call float @llvm.fma.f32(float %v648, float %v647, float %v649)
  %v651 = insertelement <8 x float> %v643, float %v650, i32 1
  %v652 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a2, i32 %v635)
  %v653 = bitcast i32 %v652 to float
  %v654 = extractelement <8 x i32> %v631, i32 2
  %v655 = sitofp i32 %v654 to float
  %v656 = fmul float %v653, %dd_lo
  %v657 = extractelement <8 x float> %v651, i32 2
  %v658 = call float @llvm.fma.f32(float %v656, float %v655, float %v657)
  %v659 = insertelement <8 x float> %v651, float %v658, i32 2
  %v660 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a3, i32 %v635)
  %v661 = bitcast i32 %v660 to float
  %v662 = extractelement <8 x i32> %v631, i32 3
  %v663 = sitofp i32 %v662 to float
  %v664 = fmul float %v661, %dd_lo
  %v665 = extractelement <8 x float> %v659, i32 3
  %v666 = call float @llvm.fma.f32(float %v664, float %v663, float %v665)
  %v667 = insertelement <8 x float> %v659, float %v666, i32 3
  %v668 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a4, i32 %v635)
  %v669 = bitcast i32 %v668 to float
  %v670 = extractelement <8 x i32> %v631, i32 4
  %v671 = sitofp i32 %v670 to float
  %v672 = fmul float %v669, %dd_lo
  %v673 = extractelement <8 x float> %v667, i32 4
  %v674 = call float @llvm.fma.f32(float %v672, float %v671, float %v673)
  %v675 = insertelement <8 x float> %v667, float %v674, i32 4
  %v676 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a5, i32 %v635)
  %v677 = bitcast i32 %v676 to float
  %v678 = extractelement <8 x i32> %v631, i32 5
  %v679 = sitofp i32 %v678 to float
  %v680 = fmul float %v677, %dd_lo
  %v681 = extractelement <8 x float> %v675, i32 5
  %v682 = call float @llvm.fma.f32(float %v680, float %v679, float %v681)
  %v683 = insertelement <8 x float> %v675, float %v682, i32 5
  %v684 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a6, i32 %v635)
  %v685 = bitcast i32 %v684 to float
  %v686 = extractelement <8 x i32> %v631, i32 6
  %v687 = sitofp i32 %v686 to float
  %v688 = fmul float %v685, %dd_lo
  %v689 = extractelement <8 x float> %v683, i32 6
  %v690 = call float @llvm.fma.f32(float %v688, float %v687, float %v689)
  %v691 = insertelement <8 x float> %v683, float %v690, i32 6
  %v692 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp_a7, i32 %v635)
  %v693 = bitcast i32 %v692 to float
  %v694 = extractelement <8 x i32> %v631, i32 7
  %v695 = sitofp i32 %v694 to float
  %v696 = fmul float %v693, %dd_lo
  %v697 = extractelement <8 x float> %v691, i32 7
  %v698 = call float @llvm.fma.f32(float %v696, float %v695, float %v697)
  %v699 = insertelement <8 x float> %v691, float %v698, i32 7
  %sg0_lo_n = bitcast <8 x float> %v699 to <8 x float>
  %gr_lo_n = add i32 %gr_lo, 1
  %gr_lo_c = icmp ult i32 %gr_lo_n, 4
  br i1 %gr_lo_c, label %gloop_lo, label %bloop_lo_end

bloop_lo_end:
  %fa0_lo_e = phi <8 x float> [ %sg0_lo_n, %gloop_lo ]
  %bi_lo_n = add i32 %bi_lo, 1
  br label %bloop_lo

store_lo:
  br i1 %row_ok, label %do_st_lo, label %exit
do_st_lo:
  %ob0_0_lo = add i32 %half, 0
  %ok0_0_lo = icmp ult i32 %ob0_0_lo, %B
  br i1 %ok0_0_lo, label %st0_0_lo, label %nx0_0_lo
st0_0_lo:
  %v700 = extractelement <8 x float> %fa0_lo, i32 0
  %v701 = zext i32 %ob0_0_lo to i64
  %v702 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v701
  %v703 = load float, ptr addrspace(1) %v702, align 4
  %v704 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v701
  %v705 = load i32, ptr addrspace(1) %v704, align 4
  %v706 = zext i32 %v705 to i64
  %v707 = mul i64 %v706, %M64
  %v708 = add i64 %v707, %row64
  %v709 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v708
  %v710 = fmul float %v700, %v703
  %_at0_0_lo = atomicrmw fadd ptr addrspace(1) %v709, float %v710 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_0_lo
nx0_0_lo:
  %ob0_1_lo = add i32 %half, 2
  %ok0_1_lo = icmp ult i32 %ob0_1_lo, %B
  br i1 %ok0_1_lo, label %st0_1_lo, label %nx0_1_lo
st0_1_lo:
  %v711 = extractelement <8 x float> %fa0_lo, i32 1
  %v712 = zext i32 %ob0_1_lo to i64
  %v713 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v712
  %v714 = load float, ptr addrspace(1) %v713, align 4
  %v715 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v712
  %v716 = load i32, ptr addrspace(1) %v715, align 4
  %v717 = zext i32 %v716 to i64
  %v718 = mul i64 %v717, %M64
  %v719 = add i64 %v718, %row64
  %v720 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v719
  %v721 = fmul float %v711, %v714
  %_at0_1_lo = atomicrmw fadd ptr addrspace(1) %v720, float %v721 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_1_lo
nx0_1_lo:
  %ob0_2_lo = add i32 %half, 4
  %ok0_2_lo = icmp ult i32 %ob0_2_lo, %B
  br i1 %ok0_2_lo, label %st0_2_lo, label %nx0_2_lo
st0_2_lo:
  %v722 = extractelement <8 x float> %fa0_lo, i32 2
  %v723 = zext i32 %ob0_2_lo to i64
  %v724 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v723
  %v725 = load float, ptr addrspace(1) %v724, align 4
  %v726 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v723
  %v727 = load i32, ptr addrspace(1) %v726, align 4
  %v728 = zext i32 %v727 to i64
  %v729 = mul i64 %v728, %M64
  %v730 = add i64 %v729, %row64
  %v731 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v730
  %v732 = fmul float %v722, %v725
  %_at0_2_lo = atomicrmw fadd ptr addrspace(1) %v731, float %v732 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_2_lo
nx0_2_lo:
  %ob0_3_lo = add i32 %half, 6
  %ok0_3_lo = icmp ult i32 %ob0_3_lo, %B
  br i1 %ok0_3_lo, label %st0_3_lo, label %nx0_3_lo
st0_3_lo:
  %v733 = extractelement <8 x float> %fa0_lo, i32 3
  %v734 = zext i32 %ob0_3_lo to i64
  %v735 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v734
  %v736 = load float, ptr addrspace(1) %v735, align 4
  %v737 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v734
  %v738 = load i32, ptr addrspace(1) %v737, align 4
  %v739 = zext i32 %v738 to i64
  %v740 = mul i64 %v739, %M64
  %v741 = add i64 %v740, %row64
  %v742 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v741
  %v743 = fmul float %v733, %v736
  %_at0_3_lo = atomicrmw fadd ptr addrspace(1) %v742, float %v743 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_3_lo
nx0_3_lo:
  %ob0_4_lo = add i32 %half, 8
  %ok0_4_lo = icmp ult i32 %ob0_4_lo, %B
  br i1 %ok0_4_lo, label %st0_4_lo, label %nx0_4_lo
st0_4_lo:
  %v744 = extractelement <8 x float> %fa0_lo, i32 4
  %v745 = zext i32 %ob0_4_lo to i64
  %v746 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v745
  %v747 = load float, ptr addrspace(1) %v746, align 4
  %v748 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v745
  %v749 = load i32, ptr addrspace(1) %v748, align 4
  %v750 = zext i32 %v749 to i64
  %v751 = mul i64 %v750, %M64
  %v752 = add i64 %v751, %row64
  %v753 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v752
  %v754 = fmul float %v744, %v747
  %_at0_4_lo = atomicrmw fadd ptr addrspace(1) %v753, float %v754 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_4_lo
nx0_4_lo:
  %ob0_5_lo = add i32 %half, 10
  %ok0_5_lo = icmp ult i32 %ob0_5_lo, %B
  br i1 %ok0_5_lo, label %st0_5_lo, label %nx0_5_lo
st0_5_lo:
  %v755 = extractelement <8 x float> %fa0_lo, i32 5
  %v756 = zext i32 %ob0_5_lo to i64
  %v757 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v756
  %v758 = load float, ptr addrspace(1) %v757, align 4
  %v759 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v756
  %v760 = load i32, ptr addrspace(1) %v759, align 4
  %v761 = zext i32 %v760 to i64
  %v762 = mul i64 %v761, %M64
  %v763 = add i64 %v762, %row64
  %v764 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v763
  %v765 = fmul float %v755, %v758
  %_at0_5_lo = atomicrmw fadd ptr addrspace(1) %v764, float %v765 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_5_lo
nx0_5_lo:
  %ob0_6_lo = add i32 %half, 12
  %ok0_6_lo = icmp ult i32 %ob0_6_lo, %B
  br i1 %ok0_6_lo, label %st0_6_lo, label %nx0_6_lo
st0_6_lo:
  %v766 = extractelement <8 x float> %fa0_lo, i32 6
  %v767 = zext i32 %ob0_6_lo to i64
  %v768 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v767
  %v769 = load float, ptr addrspace(1) %v768, align 4
  %v770 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v767
  %v771 = load i32, ptr addrspace(1) %v770, align 4
  %v772 = zext i32 %v771 to i64
  %v773 = mul i64 %v772, %M64
  %v774 = add i64 %v773, %row64
  %v775 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v774
  %v776 = fmul float %v766, %v769
  %_at0_6_lo = atomicrmw fadd ptr addrspace(1) %v775, float %v776 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_6_lo
nx0_6_lo:
  %ob0_7_lo = add i32 %half, 14
  %ok0_7_lo = icmp ult i32 %ob0_7_lo, %B
  br i1 %ok0_7_lo, label %st0_7_lo, label %nx0_7_lo
st0_7_lo:
  %v777 = extractelement <8 x float> %fa0_lo, i32 7
  %v778 = zext i32 %ob0_7_lo to i64
  %v779 = getelementptr inbounds float, ptr addrspace(1) %wt_ptr, i64 %v778
  %v780 = load float, ptr addrspace(1) %v779, align 4
  %v781 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %v778
  %v782 = load i32, ptr addrspace(1) %v781, align 4
  %v783 = zext i32 %v782 to i64
  %v784 = mul i64 %v783, %M64
  %v785 = add i64 %v784, %row64
  %v786 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %v785
  %v787 = fmul float %v777, %v780
  %_at0_7_lo = atomicrmw fadd ptr addrspace(1) %v786, float %v787 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %nx0_7_lo
nx0_7_lo:
  br label %exit

exit:
  ret void
}

; ============================================================================
; Wave 13E: ds41_hc_mixes_wmma16_w32 — 24 rows x 16 tokens/WG FP16-WMMA + FP32 RMS
; Grid: ((B + 15) / 16) * 64 (wg_size = 64 = 2 waves: wave0=r0..15, wave1=r16..23)
; ============================================================================
define amdgpu_kernel void @ds41_hc_mixes_wmma16_w32(
    ptr addrspace(1) noalias readonly %inpL_b,
    ptr addrspace(1) noalias readonly %hc_fn,
    ptr addrspace(1) noalias %mixes_out_b,
    i32 %D4, i32 %B, float %norm_eps) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %w_m0  = shl i32 %wave, 4
  %m_raw = add i32 %w_m0, %l16
  %row_ok = icmp ult i32 %m_raw, 24
  %row   = select i1 %row_ok, i32 %m_raw, i32 23
  %b_base = shl i32 %gid, 4
  %b_raw = add i32 %b_base, %l16
  %B_m1  = sub i32 %B, 1
  %b_ok  = icmp ult i32 %b_raw, %B
  %b_cl  = select i1 %b_ok, i32 %b_raw, i32 %B_m1
  %nb    = lshr i32 %D4, 5
  %D64   = zext i32 %D4 to i64
  %row64 = zext i32 %row to i64
  %b64   = zext i32 %b_cl to i64
  %w_off = mul i64 %row64, %D64
  %w_base = getelementptr inbounds float, ptr addrspace(1) %hc_fn, i64 %w_off
  %x_off = mul i64 %b64, %D64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %x_off
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %entry ], [ %bi_n, %bloop ]
  %acc  = phi <8 x float> [ zeroinitializer, %entry ], [ %acc_1, %bloop ]
  %ss   = phi float [ 0.0, %entry ], [ %ss_1, %bloop ]
  %bi64 = zext i32 %bi to i64
  %kb64 = shl i64 %bi64, 5
  %pw0  = getelementptr inbounds float, ptr addrspace(1) %w_base, i64 %kb64
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %pw0, i64 16
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 16
  %v1 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %v2 = extractelement <4 x float> %v1, i32 0
  %v3 = call float @llvm.fma.f32(float %v2, float %v2, float %ss)
  %v4 = fptrunc float %v2 to half
  %v5 = insertelement <16 x half> undef, half %v4, i32 0
  %v6 = extractelement <4 x float> %v1, i32 1
  %v7 = call float @llvm.fma.f32(float %v6, float %v6, float %v3)
  %v8 = fptrunc float %v6 to half
  %v9 = insertelement <16 x half> %v5, half %v8, i32 1
  %v10 = extractelement <4 x float> %v1, i32 2
  %v11 = call float @llvm.fma.f32(float %v10, float %v10, float %v7)
  %v12 = fptrunc float %v10 to half
  %v13 = insertelement <16 x half> %v9, half %v12, i32 2
  %v14 = extractelement <4 x float> %v1, i32 3
  %v15 = call float @llvm.fma.f32(float %v14, float %v14, float %v11)
  %v16 = fptrunc float %v14 to half
  %v17 = insertelement <16 x half> %v13, half %v16, i32 3
  %v18 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %v19 = load <4 x float>, ptr addrspace(1) %v18, align 16
  %v20 = extractelement <4 x float> %v19, i32 0
  %v21 = call float @llvm.fma.f32(float %v20, float %v20, float %v15)
  %v22 = fptrunc float %v20 to half
  %v23 = insertelement <16 x half> %v17, half %v22, i32 4
  %v24 = extractelement <4 x float> %v19, i32 1
  %v25 = call float @llvm.fma.f32(float %v24, float %v24, float %v21)
  %v26 = fptrunc float %v24 to half
  %v27 = insertelement <16 x half> %v23, half %v26, i32 5
  %v28 = extractelement <4 x float> %v19, i32 2
  %v29 = call float @llvm.fma.f32(float %v28, float %v28, float %v25)
  %v30 = fptrunc float %v28 to half
  %v31 = insertelement <16 x half> %v27, half %v30, i32 6
  %v32 = extractelement <4 x float> %v19, i32 3
  %v33 = call float @llvm.fma.f32(float %v32, float %v32, float %v29)
  %v34 = fptrunc float %v32 to half
  %v35 = insertelement <16 x half> %v31, half %v34, i32 7
  %v36 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 8
  %v37 = load <4 x float>, ptr addrspace(1) %v36, align 16
  %v38 = extractelement <4 x float> %v37, i32 0
  %v39 = call float @llvm.fma.f32(float %v38, float %v38, float %v33)
  %v40 = fptrunc float %v38 to half
  %v41 = insertelement <16 x half> %v35, half %v40, i32 8
  %v42 = extractelement <4 x float> %v37, i32 1
  %v43 = call float @llvm.fma.f32(float %v42, float %v42, float %v39)
  %v44 = fptrunc float %v42 to half
  %v45 = insertelement <16 x half> %v41, half %v44, i32 9
  %v46 = extractelement <4 x float> %v37, i32 2
  %v47 = call float @llvm.fma.f32(float %v46, float %v46, float %v43)
  %v48 = fptrunc float %v46 to half
  %v49 = insertelement <16 x half> %v45, half %v48, i32 10
  %v50 = extractelement <4 x float> %v37, i32 3
  %v51 = call float @llvm.fma.f32(float %v50, float %v50, float %v47)
  %v52 = fptrunc float %v50 to half
  %v53 = insertelement <16 x half> %v49, half %v52, i32 11
  %v54 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 12
  %v55 = load <4 x float>, ptr addrspace(1) %v54, align 16
  %v56 = extractelement <4 x float> %v55, i32 0
  %v57 = call float @llvm.fma.f32(float %v56, float %v56, float %v51)
  %v58 = fptrunc float %v56 to half
  %v59 = insertelement <16 x half> %v53, half %v58, i32 12
  %v60 = extractelement <4 x float> %v55, i32 1
  %v61 = call float @llvm.fma.f32(float %v60, float %v60, float %v57)
  %v62 = fptrunc float %v60 to half
  %v63 = insertelement <16 x half> %v59, half %v62, i32 13
  %v64 = extractelement <4 x float> %v55, i32 2
  %v65 = call float @llvm.fma.f32(float %v64, float %v64, float %v61)
  %v66 = fptrunc float %v64 to half
  %v67 = insertelement <16 x half> %v63, half %v66, i32 14
  %v68 = extractelement <4 x float> %v55, i32 3
  %v69 = call float @llvm.fma.f32(float %v68, float %v68, float %v65)
  %v70 = fptrunc float %v68 to half
  %v71 = insertelement <16 x half> %v67, half %v70, i32 15
  %v72 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %pw0)
  %acc_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v71, <16 x half> %v72, <8 x float> %acc)
  %v73 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %v74 = extractelement <4 x float> %v73, i32 0
  %v75 = call float @llvm.fma.f32(float %v74, float %v74, float %v69)
  %v76 = fptrunc float %v74 to half
  %v77 = insertelement <16 x half> undef, half %v76, i32 0
  %v78 = extractelement <4 x float> %v73, i32 1
  %v79 = call float @llvm.fma.f32(float %v78, float %v78, float %v75)
  %v80 = fptrunc float %v78 to half
  %v81 = insertelement <16 x half> %v77, half %v80, i32 1
  %v82 = extractelement <4 x float> %v73, i32 2
  %v83 = call float @llvm.fma.f32(float %v82, float %v82, float %v79)
  %v84 = fptrunc float %v82 to half
  %v85 = insertelement <16 x half> %v81, half %v84, i32 2
  %v86 = extractelement <4 x float> %v73, i32 3
  %v87 = call float @llvm.fma.f32(float %v86, float %v86, float %v83)
  %v88 = fptrunc float %v86 to half
  %v89 = insertelement <16 x half> %v85, half %v88, i32 3
  %v90 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %v91 = load <4 x float>, ptr addrspace(1) %v90, align 16
  %v92 = extractelement <4 x float> %v91, i32 0
  %v93 = call float @llvm.fma.f32(float %v92, float %v92, float %v87)
  %v94 = fptrunc float %v92 to half
  %v95 = insertelement <16 x half> %v89, half %v94, i32 4
  %v96 = extractelement <4 x float> %v91, i32 1
  %v97 = call float @llvm.fma.f32(float %v96, float %v96, float %v93)
  %v98 = fptrunc float %v96 to half
  %v99 = insertelement <16 x half> %v95, half %v98, i32 5
  %v100 = extractelement <4 x float> %v91, i32 2
  %v101 = call float @llvm.fma.f32(float %v100, float %v100, float %v97)
  %v102 = fptrunc float %v100 to half
  %v103 = insertelement <16 x half> %v99, half %v102, i32 6
  %v104 = extractelement <4 x float> %v91, i32 3
  %v105 = call float @llvm.fma.f32(float %v104, float %v104, float %v101)
  %v106 = fptrunc float %v104 to half
  %v107 = insertelement <16 x half> %v103, half %v106, i32 7
  %v108 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 8
  %v109 = load <4 x float>, ptr addrspace(1) %v108, align 16
  %v110 = extractelement <4 x float> %v109, i32 0
  %v111 = call float @llvm.fma.f32(float %v110, float %v110, float %v105)
  %v112 = fptrunc float %v110 to half
  %v113 = insertelement <16 x half> %v107, half %v112, i32 8
  %v114 = extractelement <4 x float> %v109, i32 1
  %v115 = call float @llvm.fma.f32(float %v114, float %v114, float %v111)
  %v116 = fptrunc float %v114 to half
  %v117 = insertelement <16 x half> %v113, half %v116, i32 9
  %v118 = extractelement <4 x float> %v109, i32 2
  %v119 = call float @llvm.fma.f32(float %v118, float %v118, float %v115)
  %v120 = fptrunc float %v118 to half
  %v121 = insertelement <16 x half> %v117, half %v120, i32 10
  %v122 = extractelement <4 x float> %v109, i32 3
  %v123 = call float @llvm.fma.f32(float %v122, float %v122, float %v119)
  %v124 = fptrunc float %v122 to half
  %v125 = insertelement <16 x half> %v121, half %v124, i32 11
  %v126 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 12
  %v127 = load <4 x float>, ptr addrspace(1) %v126, align 16
  %v128 = extractelement <4 x float> %v127, i32 0
  %v129 = call float @llvm.fma.f32(float %v128, float %v128, float %v123)
  %v130 = fptrunc float %v128 to half
  %v131 = insertelement <16 x half> %v125, half %v130, i32 12
  %v132 = extractelement <4 x float> %v127, i32 1
  %v133 = call float @llvm.fma.f32(float %v132, float %v132, float %v129)
  %v134 = fptrunc float %v132 to half
  %v135 = insertelement <16 x half> %v131, half %v134, i32 13
  %v136 = extractelement <4 x float> %v127, i32 2
  %v137 = call float @llvm.fma.f32(float %v136, float %v136, float %v133)
  %v138 = fptrunc float %v136 to half
  %v139 = insertelement <16 x half> %v135, half %v138, i32 14
  %v140 = extractelement <4 x float> %v127, i32 3
  %v141 = call float @llvm.fma.f32(float %v140, float %v140, float %v137)
  %v142 = fptrunc float %v140 to half
  %v143 = insertelement <16 x half> %v139, half %v142, i32 15
  %v144 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %pw1)
  %acc_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %v143, <16 x half> %v144, <8 x float> %acc_0)
  %ss_1 = fadd float %v141, 0.0
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done

done:
  %D4_f = uitofp i32 %D4 to float
  %mean = fdiv float %ss_1, %D4_f
  %var  = fadd float %mean, %norm_eps
  %sd   = call float @llvm.sqrt.f32(float %var)
  %ir_f = fdiv float 1.0, %sd
  %ir_i = bitcast float %ir_f to i32
  %ln0 = add i32 %half, 0
  %bp0 = shl i32 %ln0, 2
  %ri0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp0, i32 %ir_i)
  %rf0 = bitcast i32 %ri0 to float
  %ln1 = add i32 %half, 2
  %bp1 = shl i32 %ln1, 2
  %ri1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %ir_i)
  %rf1 = bitcast i32 %ri1 to float
  %ln2 = add i32 %half, 4
  %bp2 = shl i32 %ln2, 2
  %ri2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %ir_i)
  %rf2 = bitcast i32 %ri2 to float
  %ln3 = add i32 %half, 6
  %bp3 = shl i32 %ln3, 2
  %ri3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp3, i32 %ir_i)
  %rf3 = bitcast i32 %ri3 to float
  %ln4 = add i32 %half, 8
  %bp4 = shl i32 %ln4, 2
  %ri4 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %ir_i)
  %rf4 = bitcast i32 %ri4 to float
  %ln5 = add i32 %half, 10
  %bp5 = shl i32 %ln5, 2
  %ri5 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp5, i32 %ir_i)
  %rf5 = bitcast i32 %ri5 to float
  %ln6 = add i32 %half, 12
  %bp6 = shl i32 %ln6, 2
  %ri6 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp6, i32 %ir_i)
  %rf6 = bitcast i32 %ri6 to float
  %ln7 = add i32 %half, 14
  %bp7 = shl i32 %ln7, 2
  %ri7 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp7, i32 %ir_i)
  %rf7 = bitcast i32 %ri7 to float
  br i1 %row_ok, label %do_st, label %exit

do_st:
  %ob0 = add i32 %b_base, %ln0
  %ok0 = icmp ult i32 %ob0, %B
  br i1 %ok0, label %st0, label %nx0
st0:
  %ae0 = extractelement <8 x float> %acc_1, i32 0
  %yv0 = fmul float %ae0, %rf0
  %ob64_0 = zext i32 %ob0 to i64
  %ym0 = mul i64 %ob64_0, 24
  %yi0 = add i64 %ym0, %row64
  %yp0 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi0
  store float %yv0, ptr addrspace(1) %yp0, align 4
  br label %nx0
nx0:
  %ob1 = add i32 %b_base, %ln1
  %ok1 = icmp ult i32 %ob1, %B
  br i1 %ok1, label %st1, label %nx1
st1:
  %ae1 = extractelement <8 x float> %acc_1, i32 1
  %yv1 = fmul float %ae1, %rf1
  %ob64_1 = zext i32 %ob1 to i64
  %ym1 = mul i64 %ob64_1, 24
  %yi1 = add i64 %ym1, %row64
  %yp1 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi1
  store float %yv1, ptr addrspace(1) %yp1, align 4
  br label %nx1
nx1:
  %ob2 = add i32 %b_base, %ln2
  %ok2 = icmp ult i32 %ob2, %B
  br i1 %ok2, label %st2, label %nx2
st2:
  %ae2 = extractelement <8 x float> %acc_1, i32 2
  %yv2 = fmul float %ae2, %rf2
  %ob64_2 = zext i32 %ob2 to i64
  %ym2 = mul i64 %ob64_2, 24
  %yi2 = add i64 %ym2, %row64
  %yp2 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi2
  store float %yv2, ptr addrspace(1) %yp2, align 4
  br label %nx2
nx2:
  %ob3 = add i32 %b_base, %ln3
  %ok3 = icmp ult i32 %ob3, %B
  br i1 %ok3, label %st3, label %nx3
st3:
  %ae3 = extractelement <8 x float> %acc_1, i32 3
  %yv3 = fmul float %ae3, %rf3
  %ob64_3 = zext i32 %ob3 to i64
  %ym3 = mul i64 %ob64_3, 24
  %yi3 = add i64 %ym3, %row64
  %yp3 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi3
  store float %yv3, ptr addrspace(1) %yp3, align 4
  br label %nx3
nx3:
  %ob4 = add i32 %b_base, %ln4
  %ok4 = icmp ult i32 %ob4, %B
  br i1 %ok4, label %st4, label %nx4
st4:
  %ae4 = extractelement <8 x float> %acc_1, i32 4
  %yv4 = fmul float %ae4, %rf4
  %ob64_4 = zext i32 %ob4 to i64
  %ym4 = mul i64 %ob64_4, 24
  %yi4 = add i64 %ym4, %row64
  %yp4 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi4
  store float %yv4, ptr addrspace(1) %yp4, align 4
  br label %nx4
nx4:
  %ob5 = add i32 %b_base, %ln5
  %ok5 = icmp ult i32 %ob5, %B
  br i1 %ok5, label %st5, label %nx5
st5:
  %ae5 = extractelement <8 x float> %acc_1, i32 5
  %yv5 = fmul float %ae5, %rf5
  %ob64_5 = zext i32 %ob5 to i64
  %ym5 = mul i64 %ob64_5, 24
  %yi5 = add i64 %ym5, %row64
  %yp5 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi5
  store float %yv5, ptr addrspace(1) %yp5, align 4
  br label %nx5
nx5:
  %ob6 = add i32 %b_base, %ln6
  %ok6 = icmp ult i32 %ob6, %B
  br i1 %ok6, label %st6, label %nx6
st6:
  %ae6 = extractelement <8 x float> %acc_1, i32 6
  %yv6 = fmul float %ae6, %rf6
  %ob64_6 = zext i32 %ob6 to i64
  %ym6 = mul i64 %ob64_6, 24
  %yi6 = add i64 %ym6, %row64
  %yp6 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi6
  store float %yv6, ptr addrspace(1) %yp6, align 4
  br label %nx6
nx6:
  %ob7 = add i32 %b_base, %ln7
  %ok7 = icmp ult i32 %ob7, %B
  br i1 %ok7, label %st7, label %nx7
st7:
  %ae7 = extractelement <8 x float> %acc_1, i32 7
  %yv7 = fmul float %ae7, %rf7
  %ob64_7 = zext i32 %ob7 to i64
  %ym7 = mul i64 %ob64_7, 24
  %yi7 = add i64 %ym7, %row64
  %yp7 = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %yi7
  store float %yv7, ptr addrspace(1) %yp7, align 4
  br label %nx7
nx7:
  br label %exit

exit:
  ret void
}

@w13_hc_lds = internal unnamed_addr addrspace(3) global [128 x float] undef, align 16

define amdgpu_kernel void @ds41_hc_mixes_proj_b8_w32(
    ptr addrspace(1) noalias readonly %inpL_b,
    ptr addrspace(1) noalias readonly %hc_fn,
    ptr addrspace(1) noalias %mixes_out_b,
    i32 %D4, i32 %B, float %norm_eps) #0 {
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
  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %D64
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %inpL_b
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %D64
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %inpL_b
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %D64
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %inpL_b
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %D64
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %inpL_b
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %D64
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %inpL_b
  %cb5 = icmp ult i32 5, %B
  %xb5_off = mul i64 5, %D64
  %xb5_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb5_off
  %xb5 = select i1 %cb5, ptr addrspace(1) %xb5_raw, ptr addrspace(1) %inpL_b
  %cb6 = icmp ult i32 6, %B
  %xb6_off = mul i64 6, %D64
  %xb6_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb6_off
  %xb6 = select i1 %cb6, ptr addrspace(1) %xb6_raw, ptr addrspace(1) %inpL_b
  %cb7 = icmp ult i32 7, %B
  %xb7_off = mul i64 7, %D64
  %xb7_raw = getelementptr inbounds float, ptr addrspace(1) %inpL_b, i64 %xb7_off
  %xb7 = select i1 %cb7, ptr addrspace(1) %xb7_raw, ptr addrspace(1) %inpL_b
  %has0 = icmp ult i32 %tid4, %D4
  br i1 %has0, label %loop, label %wred

loop:
  %i = phi i32 [ %tid4, %entry ], [ %i_n, %loop ]
  %ss0  = phi float [ 0.0, %entry ], [ %ss0_3, %loop ]
  %dot0 = phi float [ 0.0, %entry ], [ %dot0_3, %loop ]
  %ss1  = phi float [ 0.0, %entry ], [ %ss1_3, %loop ]
  %dot1 = phi float [ 0.0, %entry ], [ %dot1_3, %loop ]
  %ss2  = phi float [ 0.0, %entry ], [ %ss2_3, %loop ]
  %dot2 = phi float [ 0.0, %entry ], [ %dot2_3, %loop ]
  %ss3  = phi float [ 0.0, %entry ], [ %ss3_3, %loop ]
  %dot3 = phi float [ 0.0, %entry ], [ %dot3_3, %loop ]
  %ss4  = phi float [ 0.0, %entry ], [ %ss4_3, %loop ]
  %dot4 = phi float [ 0.0, %entry ], [ %dot4_3, %loop ]
  %ss5  = phi float [ 0.0, %entry ], [ %ss5_3, %loop ]
  %dot5 = phi float [ 0.0, %entry ], [ %dot5_3, %loop ]
  %ss6  = phi float [ 0.0, %entry ], [ %ss6_3, %loop ]
  %dot6 = phi float [ 0.0, %entry ], [ %dot6_3, %loop ]
  %ss7  = phi float [ 0.0, %entry ], [ %ss7_3, %loop ]
  %dot7 = phi float [ 0.0, %entry ], [ %dot7_3, %loop ]
  %i64 = zext i32 %i to i64
  %pw  = getelementptr inbounds float, ptr addrspace(1) %wr, i64 %i64
  %wv  = load <4 x float>, ptr addrspace(1) %pw, align 16
  %w0  = extractelement <4 x float> %wv, i32 0
  %w1  = extractelement <4 x float> %wv, i32 1
  %w2  = extractelement <4 x float> %wv, i32 2
  %w3  = extractelement <4 x float> %wv, i32 3
  %px0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %i64
  %xv0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %x0_0 = extractelement <4 x float> %xv0, i32 0
  %x0_1 = extractelement <4 x float> %xv0, i32 1
  %x0_2 = extractelement <4 x float> %xv0, i32 2
  %x0_3 = extractelement <4 x float> %xv0, i32 3
  %ss0_0 = call float @llvm.fma.f32(float %x0_0, float %x0_0, float %ss0)
  %ss0_1 = call float @llvm.fma.f32(float %x0_1, float %x0_1, float %ss0_0)
  %ss0_2 = call float @llvm.fma.f32(float %x0_2, float %x0_2, float %ss0_1)
  %ss0_3 = call float @llvm.fma.f32(float %x0_3, float %x0_3, float %ss0_2)
  %dot0_0 = call float @llvm.fma.f32(float %x0_0, float %w0, float %dot0)
  %dot0_1 = call float @llvm.fma.f32(float %x0_1, float %w1, float %dot0_0)
  %dot0_2 = call float @llvm.fma.f32(float %x0_2, float %w2, float %dot0_1)
  %dot0_3 = call float @llvm.fma.f32(float %x0_3, float %w3, float %dot0_2)
  %px1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %i64
  %xv1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %x1_0 = extractelement <4 x float> %xv1, i32 0
  %x1_1 = extractelement <4 x float> %xv1, i32 1
  %x1_2 = extractelement <4 x float> %xv1, i32 2
  %x1_3 = extractelement <4 x float> %xv1, i32 3
  %ss1_0 = call float @llvm.fma.f32(float %x1_0, float %x1_0, float %ss1)
  %ss1_1 = call float @llvm.fma.f32(float %x1_1, float %x1_1, float %ss1_0)
  %ss1_2 = call float @llvm.fma.f32(float %x1_2, float %x1_2, float %ss1_1)
  %ss1_3 = call float @llvm.fma.f32(float %x1_3, float %x1_3, float %ss1_2)
  %dot1_0 = call float @llvm.fma.f32(float %x1_0, float %w0, float %dot1)
  %dot1_1 = call float @llvm.fma.f32(float %x1_1, float %w1, float %dot1_0)
  %dot1_2 = call float @llvm.fma.f32(float %x1_2, float %w2, float %dot1_1)
  %dot1_3 = call float @llvm.fma.f32(float %x1_3, float %w3, float %dot1_2)
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %i64
  %xv2 = load <4 x float>, ptr addrspace(1) %px2, align 16
  %x2_0 = extractelement <4 x float> %xv2, i32 0
  %x2_1 = extractelement <4 x float> %xv2, i32 1
  %x2_2 = extractelement <4 x float> %xv2, i32 2
  %x2_3 = extractelement <4 x float> %xv2, i32 3
  %ss2_0 = call float @llvm.fma.f32(float %x2_0, float %x2_0, float %ss2)
  %ss2_1 = call float @llvm.fma.f32(float %x2_1, float %x2_1, float %ss2_0)
  %ss2_2 = call float @llvm.fma.f32(float %x2_2, float %x2_2, float %ss2_1)
  %ss2_3 = call float @llvm.fma.f32(float %x2_3, float %x2_3, float %ss2_2)
  %dot2_0 = call float @llvm.fma.f32(float %x2_0, float %w0, float %dot2)
  %dot2_1 = call float @llvm.fma.f32(float %x2_1, float %w1, float %dot2_0)
  %dot2_2 = call float @llvm.fma.f32(float %x2_2, float %w2, float %dot2_1)
  %dot2_3 = call float @llvm.fma.f32(float %x2_3, float %w3, float %dot2_2)
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %i64
  %xv3 = load <4 x float>, ptr addrspace(1) %px3, align 16
  %x3_0 = extractelement <4 x float> %xv3, i32 0
  %x3_1 = extractelement <4 x float> %xv3, i32 1
  %x3_2 = extractelement <4 x float> %xv3, i32 2
  %x3_3 = extractelement <4 x float> %xv3, i32 3
  %ss3_0 = call float @llvm.fma.f32(float %x3_0, float %x3_0, float %ss3)
  %ss3_1 = call float @llvm.fma.f32(float %x3_1, float %x3_1, float %ss3_0)
  %ss3_2 = call float @llvm.fma.f32(float %x3_2, float %x3_2, float %ss3_1)
  %ss3_3 = call float @llvm.fma.f32(float %x3_3, float %x3_3, float %ss3_2)
  %dot3_0 = call float @llvm.fma.f32(float %x3_0, float %w0, float %dot3)
  %dot3_1 = call float @llvm.fma.f32(float %x3_1, float %w1, float %dot3_0)
  %dot3_2 = call float @llvm.fma.f32(float %x3_2, float %w2, float %dot3_1)
  %dot3_3 = call float @llvm.fma.f32(float %x3_3, float %w3, float %dot3_2)
  %px4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %i64
  %xv4 = load <4 x float>, ptr addrspace(1) %px4, align 16
  %x4_0 = extractelement <4 x float> %xv4, i32 0
  %x4_1 = extractelement <4 x float> %xv4, i32 1
  %x4_2 = extractelement <4 x float> %xv4, i32 2
  %x4_3 = extractelement <4 x float> %xv4, i32 3
  %ss4_0 = call float @llvm.fma.f32(float %x4_0, float %x4_0, float %ss4)
  %ss4_1 = call float @llvm.fma.f32(float %x4_1, float %x4_1, float %ss4_0)
  %ss4_2 = call float @llvm.fma.f32(float %x4_2, float %x4_2, float %ss4_1)
  %ss4_3 = call float @llvm.fma.f32(float %x4_3, float %x4_3, float %ss4_2)
  %dot4_0 = call float @llvm.fma.f32(float %x4_0, float %w0, float %dot4)
  %dot4_1 = call float @llvm.fma.f32(float %x4_1, float %w1, float %dot4_0)
  %dot4_2 = call float @llvm.fma.f32(float %x4_2, float %w2, float %dot4_1)
  %dot4_3 = call float @llvm.fma.f32(float %x4_3, float %w3, float %dot4_2)
  %px5 = getelementptr inbounds float, ptr addrspace(1) %xb5, i64 %i64
  %xv5 = load <4 x float>, ptr addrspace(1) %px5, align 16
  %x5_0 = extractelement <4 x float> %xv5, i32 0
  %x5_1 = extractelement <4 x float> %xv5, i32 1
  %x5_2 = extractelement <4 x float> %xv5, i32 2
  %x5_3 = extractelement <4 x float> %xv5, i32 3
  %ss5_0 = call float @llvm.fma.f32(float %x5_0, float %x5_0, float %ss5)
  %ss5_1 = call float @llvm.fma.f32(float %x5_1, float %x5_1, float %ss5_0)
  %ss5_2 = call float @llvm.fma.f32(float %x5_2, float %x5_2, float %ss5_1)
  %ss5_3 = call float @llvm.fma.f32(float %x5_3, float %x5_3, float %ss5_2)
  %dot5_0 = call float @llvm.fma.f32(float %x5_0, float %w0, float %dot5)
  %dot5_1 = call float @llvm.fma.f32(float %x5_1, float %w1, float %dot5_0)
  %dot5_2 = call float @llvm.fma.f32(float %x5_2, float %w2, float %dot5_1)
  %dot5_3 = call float @llvm.fma.f32(float %x5_3, float %w3, float %dot5_2)
  %px6 = getelementptr inbounds float, ptr addrspace(1) %xb6, i64 %i64
  %xv6 = load <4 x float>, ptr addrspace(1) %px6, align 16
  %x6_0 = extractelement <4 x float> %xv6, i32 0
  %x6_1 = extractelement <4 x float> %xv6, i32 1
  %x6_2 = extractelement <4 x float> %xv6, i32 2
  %x6_3 = extractelement <4 x float> %xv6, i32 3
  %ss6_0 = call float @llvm.fma.f32(float %x6_0, float %x6_0, float %ss6)
  %ss6_1 = call float @llvm.fma.f32(float %x6_1, float %x6_1, float %ss6_0)
  %ss6_2 = call float @llvm.fma.f32(float %x6_2, float %x6_2, float %ss6_1)
  %ss6_3 = call float @llvm.fma.f32(float %x6_3, float %x6_3, float %ss6_2)
  %dot6_0 = call float @llvm.fma.f32(float %x6_0, float %w0, float %dot6)
  %dot6_1 = call float @llvm.fma.f32(float %x6_1, float %w1, float %dot6_0)
  %dot6_2 = call float @llvm.fma.f32(float %x6_2, float %w2, float %dot6_1)
  %dot6_3 = call float @llvm.fma.f32(float %x6_3, float %w3, float %dot6_2)
  %px7 = getelementptr inbounds float, ptr addrspace(1) %xb7, i64 %i64
  %xv7 = load <4 x float>, ptr addrspace(1) %px7, align 16
  %x7_0 = extractelement <4 x float> %xv7, i32 0
  %x7_1 = extractelement <4 x float> %xv7, i32 1
  %x7_2 = extractelement <4 x float> %xv7, i32 2
  %x7_3 = extractelement <4 x float> %xv7, i32 3
  %ss7_0 = call float @llvm.fma.f32(float %x7_0, float %x7_0, float %ss7)
  %ss7_1 = call float @llvm.fma.f32(float %x7_1, float %x7_1, float %ss7_0)
  %ss7_2 = call float @llvm.fma.f32(float %x7_2, float %x7_2, float %ss7_1)
  %ss7_3 = call float @llvm.fma.f32(float %x7_3, float %x7_3, float %ss7_2)
  %dot7_0 = call float @llvm.fma.f32(float %x7_0, float %w0, float %dot7)
  %dot7_1 = call float @llvm.fma.f32(float %x7_1, float %w1, float %dot7_0)
  %dot7_2 = call float @llvm.fma.f32(float %x7_2, float %w2, float %dot7_1)
  %dot7_3 = call float @llvm.fma.f32(float %x7_3, float %w3, float %dot7_2)
  %i_n = add i32 %i, 1024
  %more = icmp ult i32 %i_n, %D4
  br i1 %more, label %loop, label %wred

wred:
  %fs0 = phi float [ 0.0, %entry ], [ %ss0_3, %loop ]
  %fd0 = phi float [ 0.0, %entry ], [ %dot0_3, %loop ]
  %fs1 = phi float [ 0.0, %entry ], [ %ss1_3, %loop ]
  %fd1 = phi float [ 0.0, %entry ], [ %dot1_3, %loop ]
  %fs2 = phi float [ 0.0, %entry ], [ %ss2_3, %loop ]
  %fd2 = phi float [ 0.0, %entry ], [ %dot2_3, %loop ]
  %fs3 = phi float [ 0.0, %entry ], [ %ss3_3, %loop ]
  %fd3 = phi float [ 0.0, %entry ], [ %dot3_3, %loop ]
  %fs4 = phi float [ 0.0, %entry ], [ %ss4_3, %loop ]
  %fd4 = phi float [ 0.0, %entry ], [ %dot4_3, %loop ]
  %fs5 = phi float [ 0.0, %entry ], [ %ss5_3, %loop ]
  %fd5 = phi float [ 0.0, %entry ], [ %dot5_3, %loop ]
  %fs6 = phi float [ 0.0, %entry ], [ %ss6_3, %loop ]
  %fd6 = phi float [ 0.0, %entry ], [ %dot6_3, %loop ]
  %fs7 = phi float [ 0.0, %entry ], [ %ss7_3, %loop ]
  %fd7 = phi float [ 0.0, %entry ], [ %dot7_3, %loop ]
  %lx16 = xor i32 %lane, 16
  %bp16 = shl i32 %lx16, 2
  %lx8 = xor i32 %lane, 8
  %bp8 = shl i32 %lx8, 2
  %lx4 = xor i32 %lane, 4
  %bp4 = shl i32 %lx4, 2
  %lx2 = xor i32 %lane, 2
  %bp2 = shl i32 %lx2, 2
  %lx1 = xor i32 %lane, 1
  %bp1 = shl i32 %lx1, 2
  %v1 = bitcast float %fs0 to i32
  %v2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v1)
  %v3 = bitcast i32 %v2 to float
  %v4 = fadd float %fs0, %v3
  %v5 = bitcast float %fd0 to i32
  %v6 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v5)
  %v7 = bitcast i32 %v6 to float
  %v8 = fadd float %fd0, %v7
  %v9 = bitcast float %v4 to i32
  %v10 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v9)
  %v11 = bitcast i32 %v10 to float
  %v12 = fadd float %v4, %v11
  %v13 = bitcast float %v8 to i32
  %v14 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v13)
  %v15 = bitcast i32 %v14 to float
  %v16 = fadd float %v8, %v15
  %v17 = bitcast float %v12 to i32
  %v18 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v17)
  %v19 = bitcast i32 %v18 to float
  %v20 = fadd float %v12, %v19
  %v21 = bitcast float %v16 to i32
  %v22 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v21)
  %v23 = bitcast i32 %v22 to float
  %v24 = fadd float %v16, %v23
  %v25 = bitcast float %v20 to i32
  %v26 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v25)
  %v27 = bitcast i32 %v26 to float
  %v28 = fadd float %v20, %v27
  %v29 = bitcast float %v24 to i32
  %v30 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v29)
  %v31 = bitcast i32 %v30 to float
  %v32 = fadd float %v24, %v31
  %v33 = bitcast float %v28 to i32
  %v34 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v33)
  %v35 = bitcast i32 %v34 to float
  %v36 = fadd float %v28, %v35
  %v37 = bitcast float %v32 to i32
  %v38 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v37)
  %v39 = bitcast i32 %v38 to float
  %v40 = fadd float %v32, %v39
  %ws0 = fadd float %v36, 0.0
  %wd0 = fadd float %v40, 0.0
  %v41 = bitcast float %fs1 to i32
  %v42 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v41)
  %v43 = bitcast i32 %v42 to float
  %v44 = fadd float %fs1, %v43
  %v45 = bitcast float %fd1 to i32
  %v46 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v45)
  %v47 = bitcast i32 %v46 to float
  %v48 = fadd float %fd1, %v47
  %v49 = bitcast float %v44 to i32
  %v50 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v49)
  %v51 = bitcast i32 %v50 to float
  %v52 = fadd float %v44, %v51
  %v53 = bitcast float %v48 to i32
  %v54 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v53)
  %v55 = bitcast i32 %v54 to float
  %v56 = fadd float %v48, %v55
  %v57 = bitcast float %v52 to i32
  %v58 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v57)
  %v59 = bitcast i32 %v58 to float
  %v60 = fadd float %v52, %v59
  %v61 = bitcast float %v56 to i32
  %v62 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v61)
  %v63 = bitcast i32 %v62 to float
  %v64 = fadd float %v56, %v63
  %v65 = bitcast float %v60 to i32
  %v66 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v65)
  %v67 = bitcast i32 %v66 to float
  %v68 = fadd float %v60, %v67
  %v69 = bitcast float %v64 to i32
  %v70 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v69)
  %v71 = bitcast i32 %v70 to float
  %v72 = fadd float %v64, %v71
  %v73 = bitcast float %v68 to i32
  %v74 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v73)
  %v75 = bitcast i32 %v74 to float
  %v76 = fadd float %v68, %v75
  %v77 = bitcast float %v72 to i32
  %v78 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v77)
  %v79 = bitcast i32 %v78 to float
  %v80 = fadd float %v72, %v79
  %ws1 = fadd float %v76, 0.0
  %wd1 = fadd float %v80, 0.0
  %v81 = bitcast float %fs2 to i32
  %v82 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v81)
  %v83 = bitcast i32 %v82 to float
  %v84 = fadd float %fs2, %v83
  %v85 = bitcast float %fd2 to i32
  %v86 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v85)
  %v87 = bitcast i32 %v86 to float
  %v88 = fadd float %fd2, %v87
  %v89 = bitcast float %v84 to i32
  %v90 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v89)
  %v91 = bitcast i32 %v90 to float
  %v92 = fadd float %v84, %v91
  %v93 = bitcast float %v88 to i32
  %v94 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v93)
  %v95 = bitcast i32 %v94 to float
  %v96 = fadd float %v88, %v95
  %v97 = bitcast float %v92 to i32
  %v98 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v97)
  %v99 = bitcast i32 %v98 to float
  %v100 = fadd float %v92, %v99
  %v101 = bitcast float %v96 to i32
  %v102 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v101)
  %v103 = bitcast i32 %v102 to float
  %v104 = fadd float %v96, %v103
  %v105 = bitcast float %v100 to i32
  %v106 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v105)
  %v107 = bitcast i32 %v106 to float
  %v108 = fadd float %v100, %v107
  %v109 = bitcast float %v104 to i32
  %v110 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v109)
  %v111 = bitcast i32 %v110 to float
  %v112 = fadd float %v104, %v111
  %v113 = bitcast float %v108 to i32
  %v114 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v113)
  %v115 = bitcast i32 %v114 to float
  %v116 = fadd float %v108, %v115
  %v117 = bitcast float %v112 to i32
  %v118 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v117)
  %v119 = bitcast i32 %v118 to float
  %v120 = fadd float %v112, %v119
  %ws2 = fadd float %v116, 0.0
  %wd2 = fadd float %v120, 0.0
  %v121 = bitcast float %fs3 to i32
  %v122 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v121)
  %v123 = bitcast i32 %v122 to float
  %v124 = fadd float %fs3, %v123
  %v125 = bitcast float %fd3 to i32
  %v126 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v125)
  %v127 = bitcast i32 %v126 to float
  %v128 = fadd float %fd3, %v127
  %v129 = bitcast float %v124 to i32
  %v130 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v129)
  %v131 = bitcast i32 %v130 to float
  %v132 = fadd float %v124, %v131
  %v133 = bitcast float %v128 to i32
  %v134 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v133)
  %v135 = bitcast i32 %v134 to float
  %v136 = fadd float %v128, %v135
  %v137 = bitcast float %v132 to i32
  %v138 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v137)
  %v139 = bitcast i32 %v138 to float
  %v140 = fadd float %v132, %v139
  %v141 = bitcast float %v136 to i32
  %v142 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v141)
  %v143 = bitcast i32 %v142 to float
  %v144 = fadd float %v136, %v143
  %v145 = bitcast float %v140 to i32
  %v146 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v145)
  %v147 = bitcast i32 %v146 to float
  %v148 = fadd float %v140, %v147
  %v149 = bitcast float %v144 to i32
  %v150 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v149)
  %v151 = bitcast i32 %v150 to float
  %v152 = fadd float %v144, %v151
  %v153 = bitcast float %v148 to i32
  %v154 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v153)
  %v155 = bitcast i32 %v154 to float
  %v156 = fadd float %v148, %v155
  %v157 = bitcast float %v152 to i32
  %v158 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v157)
  %v159 = bitcast i32 %v158 to float
  %v160 = fadd float %v152, %v159
  %ws3 = fadd float %v156, 0.0
  %wd3 = fadd float %v160, 0.0
  %v161 = bitcast float %fs4 to i32
  %v162 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v161)
  %v163 = bitcast i32 %v162 to float
  %v164 = fadd float %fs4, %v163
  %v165 = bitcast float %fd4 to i32
  %v166 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v165)
  %v167 = bitcast i32 %v166 to float
  %v168 = fadd float %fd4, %v167
  %v169 = bitcast float %v164 to i32
  %v170 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v169)
  %v171 = bitcast i32 %v170 to float
  %v172 = fadd float %v164, %v171
  %v173 = bitcast float %v168 to i32
  %v174 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v173)
  %v175 = bitcast i32 %v174 to float
  %v176 = fadd float %v168, %v175
  %v177 = bitcast float %v172 to i32
  %v178 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v177)
  %v179 = bitcast i32 %v178 to float
  %v180 = fadd float %v172, %v179
  %v181 = bitcast float %v176 to i32
  %v182 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v181)
  %v183 = bitcast i32 %v182 to float
  %v184 = fadd float %v176, %v183
  %v185 = bitcast float %v180 to i32
  %v186 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v185)
  %v187 = bitcast i32 %v186 to float
  %v188 = fadd float %v180, %v187
  %v189 = bitcast float %v184 to i32
  %v190 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v189)
  %v191 = bitcast i32 %v190 to float
  %v192 = fadd float %v184, %v191
  %v193 = bitcast float %v188 to i32
  %v194 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v193)
  %v195 = bitcast i32 %v194 to float
  %v196 = fadd float %v188, %v195
  %v197 = bitcast float %v192 to i32
  %v198 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v197)
  %v199 = bitcast i32 %v198 to float
  %v200 = fadd float %v192, %v199
  %ws4 = fadd float %v196, 0.0
  %wd4 = fadd float %v200, 0.0
  %v201 = bitcast float %fs5 to i32
  %v202 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v201)
  %v203 = bitcast i32 %v202 to float
  %v204 = fadd float %fs5, %v203
  %v205 = bitcast float %fd5 to i32
  %v206 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v205)
  %v207 = bitcast i32 %v206 to float
  %v208 = fadd float %fd5, %v207
  %v209 = bitcast float %v204 to i32
  %v210 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v209)
  %v211 = bitcast i32 %v210 to float
  %v212 = fadd float %v204, %v211
  %v213 = bitcast float %v208 to i32
  %v214 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v213)
  %v215 = bitcast i32 %v214 to float
  %v216 = fadd float %v208, %v215
  %v217 = bitcast float %v212 to i32
  %v218 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v217)
  %v219 = bitcast i32 %v218 to float
  %v220 = fadd float %v212, %v219
  %v221 = bitcast float %v216 to i32
  %v222 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v221)
  %v223 = bitcast i32 %v222 to float
  %v224 = fadd float %v216, %v223
  %v225 = bitcast float %v220 to i32
  %v226 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v225)
  %v227 = bitcast i32 %v226 to float
  %v228 = fadd float %v220, %v227
  %v229 = bitcast float %v224 to i32
  %v230 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v229)
  %v231 = bitcast i32 %v230 to float
  %v232 = fadd float %v224, %v231
  %v233 = bitcast float %v228 to i32
  %v234 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v233)
  %v235 = bitcast i32 %v234 to float
  %v236 = fadd float %v228, %v235
  %v237 = bitcast float %v232 to i32
  %v238 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v237)
  %v239 = bitcast i32 %v238 to float
  %v240 = fadd float %v232, %v239
  %ws5 = fadd float %v236, 0.0
  %wd5 = fadd float %v240, 0.0
  %v241 = bitcast float %fs6 to i32
  %v242 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v241)
  %v243 = bitcast i32 %v242 to float
  %v244 = fadd float %fs6, %v243
  %v245 = bitcast float %fd6 to i32
  %v246 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v245)
  %v247 = bitcast i32 %v246 to float
  %v248 = fadd float %fd6, %v247
  %v249 = bitcast float %v244 to i32
  %v250 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v249)
  %v251 = bitcast i32 %v250 to float
  %v252 = fadd float %v244, %v251
  %v253 = bitcast float %v248 to i32
  %v254 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v253)
  %v255 = bitcast i32 %v254 to float
  %v256 = fadd float %v248, %v255
  %v257 = bitcast float %v252 to i32
  %v258 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v257)
  %v259 = bitcast i32 %v258 to float
  %v260 = fadd float %v252, %v259
  %v261 = bitcast float %v256 to i32
  %v262 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v261)
  %v263 = bitcast i32 %v262 to float
  %v264 = fadd float %v256, %v263
  %v265 = bitcast float %v260 to i32
  %v266 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v265)
  %v267 = bitcast i32 %v266 to float
  %v268 = fadd float %v260, %v267
  %v269 = bitcast float %v264 to i32
  %v270 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v269)
  %v271 = bitcast i32 %v270 to float
  %v272 = fadd float %v264, %v271
  %v273 = bitcast float %v268 to i32
  %v274 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v273)
  %v275 = bitcast i32 %v274 to float
  %v276 = fadd float %v268, %v275
  %v277 = bitcast float %v272 to i32
  %v278 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v277)
  %v279 = bitcast i32 %v278 to float
  %v280 = fadd float %v272, %v279
  %ws6 = fadd float %v276, 0.0
  %wd6 = fadd float %v280, 0.0
  %v281 = bitcast float %fs7 to i32
  %v282 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v281)
  %v283 = bitcast i32 %v282 to float
  %v284 = fadd float %fs7, %v283
  %v285 = bitcast float %fd7 to i32
  %v286 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp16, i32 %v285)
  %v287 = bitcast i32 %v286 to float
  %v288 = fadd float %fd7, %v287
  %v289 = bitcast float %v284 to i32
  %v290 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v289)
  %v291 = bitcast i32 %v290 to float
  %v292 = fadd float %v284, %v291
  %v293 = bitcast float %v288 to i32
  %v294 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp8, i32 %v293)
  %v295 = bitcast i32 %v294 to float
  %v296 = fadd float %v288, %v295
  %v297 = bitcast float %v292 to i32
  %v298 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v297)
  %v299 = bitcast i32 %v298 to float
  %v300 = fadd float %v292, %v299
  %v301 = bitcast float %v296 to i32
  %v302 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp4, i32 %v301)
  %v303 = bitcast i32 %v302 to float
  %v304 = fadd float %v296, %v303
  %v305 = bitcast float %v300 to i32
  %v306 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v305)
  %v307 = bitcast i32 %v306 to float
  %v308 = fadd float %v300, %v307
  %v309 = bitcast float %v304 to i32
  %v310 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp2, i32 %v309)
  %v311 = bitcast i32 %v310 to float
  %v312 = fadd float %v304, %v311
  %v313 = bitcast float %v308 to i32
  %v314 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v313)
  %v315 = bitcast i32 %v314 to float
  %v316 = fadd float %v308, %v315
  %v317 = bitcast float %v312 to i32
  %v318 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bp1, i32 %v317)
  %v319 = bitcast i32 %v318 to float
  %v320 = fadd float %v312, %v319
  %ws7 = fadd float %v316, 0.0
  %wd7 = fadd float %v320, 0.0
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_lds, label %sync_lds
st_lds:
  %wbase = shl i32 %wave, 4
  %ls_i0 = add i32 %wbase, 0
  %ls_p0 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i0
  store float %ws0, ptr addrspace(3) %ls_p0, align 4
  %ld_i0 = add i32 %wbase, 1
  %ld_p0 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i0
  store float %wd0, ptr addrspace(3) %ld_p0, align 4
  %ls_i1 = add i32 %wbase, 2
  %ls_p1 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i1
  store float %ws1, ptr addrspace(3) %ls_p1, align 4
  %ld_i1 = add i32 %wbase, 3
  %ld_p1 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i1
  store float %wd1, ptr addrspace(3) %ld_p1, align 4
  %ls_i2 = add i32 %wbase, 4
  %ls_p2 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i2
  store float %ws2, ptr addrspace(3) %ls_p2, align 4
  %ld_i2 = add i32 %wbase, 5
  %ld_p2 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i2
  store float %wd2, ptr addrspace(3) %ld_p2, align 4
  %ls_i3 = add i32 %wbase, 6
  %ls_p3 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i3
  store float %ws3, ptr addrspace(3) %ls_p3, align 4
  %ld_i3 = add i32 %wbase, 7
  %ld_p3 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i3
  store float %wd3, ptr addrspace(3) %ld_p3, align 4
  %ls_i4 = add i32 %wbase, 8
  %ls_p4 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i4
  store float %ws4, ptr addrspace(3) %ls_p4, align 4
  %ld_i4 = add i32 %wbase, 9
  %ld_p4 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i4
  store float %wd4, ptr addrspace(3) %ld_p4, align 4
  %ls_i5 = add i32 %wbase, 10
  %ls_p5 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i5
  store float %ws5, ptr addrspace(3) %ls_p5, align 4
  %ld_i5 = add i32 %wbase, 11
  %ld_p5 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i5
  store float %wd5, ptr addrspace(3) %ld_p5, align 4
  %ls_i6 = add i32 %wbase, 12
  %ls_p6 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i6
  store float %ws6, ptr addrspace(3) %ls_p6, align 4
  %ld_i6 = add i32 %wbase, 13
  %ld_p6 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i6
  store float %wd6, ptr addrspace(3) %ld_p6, align 4
  %ls_i7 = add i32 %wbase, 14
  %ls_p7 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ls_i7
  store float %ws7, ptr addrspace(3) %ls_p7, align 4
  %ld_i7 = add i32 %wbase, 15
  %ld_p7 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %ld_i7
  store float %wd7, ptr addrspace(3) %ld_p7, align 4
  br label %sync_lds
sync_lds:
  call void @llvm.amdgcn.s.barrier()
  %is_t8 = icmp ult i32 %tid, %B
  br i1 %is_t8, label %fin, label %exit
fin:
  %t_ss0 = shl i32 %tid, 1
  %t_dd0 = add i32 %t_ss0, 1
  %v321 = add i32 %t_ss0, 0
  %v322 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v321
  %v323 = load float, ptr addrspace(3) %v322, align 4
  %v324 = add i32 %t_dd0, 0
  %v325 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v324
  %v326 = load float, ptr addrspace(3) %v325, align 4
  %v327 = add i32 %t_ss0, 16
  %v328 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v327
  %v329 = load float, ptr addrspace(3) %v328, align 4
  %v330 = fadd float %v323, %v329
  %v331 = add i32 %t_dd0, 16
  %v332 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v331
  %v333 = load float, ptr addrspace(3) %v332, align 4
  %v334 = fadd float %v326, %v333
  %v335 = add i32 %t_ss0, 32
  %v336 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v335
  %v337 = load float, ptr addrspace(3) %v336, align 4
  %v338 = fadd float %v330, %v337
  %v339 = add i32 %t_dd0, 32
  %v340 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v339
  %v341 = load float, ptr addrspace(3) %v340, align 4
  %v342 = fadd float %v334, %v341
  %v343 = add i32 %t_ss0, 48
  %v344 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v343
  %v345 = load float, ptr addrspace(3) %v344, align 4
  %v346 = fadd float %v338, %v345
  %v347 = add i32 %t_dd0, 48
  %v348 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v347
  %v349 = load float, ptr addrspace(3) %v348, align 4
  %v350 = fadd float %v342, %v349
  %v351 = add i32 %t_ss0, 64
  %v352 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v351
  %v353 = load float, ptr addrspace(3) %v352, align 4
  %v354 = fadd float %v346, %v353
  %v355 = add i32 %t_dd0, 64
  %v356 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v355
  %v357 = load float, ptr addrspace(3) %v356, align 4
  %v358 = fadd float %v350, %v357
  %v359 = add i32 %t_ss0, 80
  %v360 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v359
  %v361 = load float, ptr addrspace(3) %v360, align 4
  %v362 = fadd float %v354, %v361
  %v363 = add i32 %t_dd0, 80
  %v364 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v363
  %v365 = load float, ptr addrspace(3) %v364, align 4
  %v366 = fadd float %v358, %v365
  %v367 = add i32 %t_ss0, 96
  %v368 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v367
  %v369 = load float, ptr addrspace(3) %v368, align 4
  %v370 = fadd float %v362, %v369
  %v371 = add i32 %t_dd0, 96
  %v372 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v371
  %v373 = load float, ptr addrspace(3) %v372, align 4
  %v374 = fadd float %v366, %v373
  %v375 = add i32 %t_ss0, 112
  %v376 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v375
  %v377 = load float, ptr addrspace(3) %v376, align 4
  %v378 = fadd float %v370, %v377
  %v379 = add i32 %t_dd0, 112
  %v380 = getelementptr inbounds [128 x float], ptr addrspace(3) @w13_hc_lds, i32 0, i32 %v379
  %v381 = load float, ptr addrspace(3) %v380, align 4
  %v382 = fadd float %v374, %v381
  %D4_f = uitofp i32 %D4 to float
  %mean = fdiv float %v378, %D4_f
  %var  = fadd float %mean, %norm_eps
  %sd   = call float @llvm.sqrt.f32(float %var)
  %outv = fdiv float %v382, %sd
  %t64  = zext i32 %tid to i64
  %o_b  = mul i64 %t64, 24
  %o_i  = add i64 %o_b, %r64
  %po   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %o_i
  store float %outv, ptr addrspace(1) %po, align 4
  br label %exit
exit:
  ret void
}
