; jaikooo-nano Turbo Kernels — FWHT-128 I4R128 sdot4 & WMMA, Q8_0 WMMA Prefill,
; Deduplicated Grouped MXFP4 MoE (Raw + Split-Stream 128-bit), Zero-Re-Forward GDP Snapshots.
; Ninmu Labs — MIT License

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

define internal float @w32_xor(float %v, i32 %pat) alwaysinline {
  %iv = bitcast float %v to i32
  %sv = call i32 @llvm.amdgcn.ds.swizzle(i32 %iv, i32 %pat)
  %fv = bitcast i32 %sv to float
  ret float %fv
}

define internal float @w32_xor16(float %v) alwaysinline {
  %iv = bitcast float %v to i32
  %sv = call i32 @llvm.amdgcn.permlanex16(i32 %iv, i32 %iv, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %fv = bitcast i32 %sv to float
  ret float %fv
}

define internal i32 @w32_sum_i32(i32 %v) alwaysinline {
  %s1  = call i32 @llvm.amdgcn.ds.swizzle(i32 %v, i32 1055)
  %v1  = add i32 %v, %s1
  %s2  = call i32 @llvm.amdgcn.ds.swizzle(i32 %v1, i32 2079)
  %v2  = add i32 %v1, %s2
  %s4  = call i32 @llvm.amdgcn.ds.swizzle(i32 %v2, i32 4127)
  %v4  = add i32 %v2, %s4
  %s8  = call i32 @llvm.amdgcn.ds.swizzle(i32 %v4, i32 8223)
  %v8  = add i32 %v4, %s8
  %s16 = call i32 @llvm.amdgcn.permlanex16(i32 %v8, i32 %v8, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %v16 = add i32 %v8, %s16
  ret i32 %v16
}

; ============================================================================
; T1. nano_fwht128_q8_w32 — Fused Wave32 Register-Only FWHT-128 + su + Q8_128!
;     Outputs: out_i8[total_blks * 128] (int8), out_sc[total_blks] (f32),
;              out_sum8[total_blks] (f32 = 8.0 * sum_i(x_i8)). ZERO LDS!
;     Grid: total_blks * 32, WG: 32 (4 floats/lane = 128 elems/Wave32)
; ============================================================================
define amdgpu_kernel void @nano_fwht128_q8_w32(
    ptr addrspace(1) noalias readonly %in_x,
    ptr addrspace(1) noalias readonly %su_f16,
    ptr addrspace(1) noalias writeonly %out_i8,
    ptr addrspace(1) noalias writeonly %out_sc,
    ptr addrspace(1) noalias writeonly %out_sum8,
    i32 %blks_per_tok,
    i32 %total_blks) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gblk = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %gblk, %total_blks
  br i1 %ok, label %work, label %exit

work:
  %b_in_tok = urem i32 %gblk, %blks_per_tok
  %gblk64   = zext i32 %gblk to i64
  %bt64     = zext i32 %b_in_tok to i64
  %l4       = shl i32 %lane, 2
  %l4_64    = zext i32 %l4 to i64

  %xoff0 = shl i64 %gblk64, 7
  %xoff  = add i64 %xoff0, %l4_64
  %px    = getelementptr inbounds float, ptr addrspace(1) %in_x, i64 %xoff
  %xv    = load <4 x float>, ptr addrspace(1) %px, align 16

  %soff0 = shl i64 %bt64, 7
  %soff  = add i64 %soff0, %l4_64
  %ps    = getelementptr inbounds half, ptr addrspace(1) %su_f16, i64 %soff
  %sh4   = load <4 x half>, ptr addrspace(1) %ps, align 8
  %sf4   = fpext <4 x half> %sh4 to <4 x float>
  %sv    = fmul <4 x float> %xv, %sf4

  %a0 = extractelement <4 x float> %sv, i32 0
  %a1 = extractelement <4 x float> %sv, i32 1
  %a2 = extractelement <4 x float> %sv, i32 2
  %a3 = extractelement <4 x float> %sv, i32 3

  ; Step 1 & 2 (intra-lane)
  %b0 = fadd float %a0, %a1
  %b1 = fsub float %a0, %a1
  %b2 = fadd float %a2, %a3
  %b3 = fsub float %a2, %a3
  %c0 = fadd float %b0, %b2
  %c1 = fadd float %b1, %b3
  %c2 = fsub float %b0, %b2
  %c3 = fsub float %b1, %b3

  ; Step 4 (XOR 1)
  %t0 = and i32 %lane, 1
  %n0 = icmp ne i32 %t0, 0
  %p00 = call float @w32_xor(float %c0, i32 1055)
  %p01 = call float @w32_xor(float %c1, i32 1055)
  %p02 = call float @w32_xor(float %c2, i32 1055)
  %p03 = call float @w32_xor(float %c3, i32 1055)
  %d0a = fadd float %c0, %p00
  %d0s = fsub float %p00, %c0
  %d0  = select i1 %n0, float %d0s, float %d0a
  %d1a = fadd float %c1, %p01
  %d1s = fsub float %p01, %c1
  %d1  = select i1 %n0, float %d1s, float %d1a
  %d2a = fadd float %c2, %p02
  %d2s = fsub float %p02, %c2
  %d2  = select i1 %n0, float %d2s, float %d2a
  %d3a = fadd float %c3, %p03
  %d3s = fsub float %p03, %c3
  %d3  = select i1 %n0, float %d3s, float %d3a

  ; Step 8 (XOR 2)
  %t1 = and i32 %lane, 2
  %n1 = icmp ne i32 %t1, 0
  %p10 = call float @w32_xor(float %d0, i32 2079)
  %p11 = call float @w32_xor(float %d1, i32 2079)
  %p12 = call float @w32_xor(float %d2, i32 2079)
  %p13 = call float @w32_xor(float %d3, i32 2079)
  %e0a = fadd float %d0, %p10
  %e0s = fsub float %p10, %d0
  %e0  = select i1 %n1, float %e0s, float %e0a
  %e1a = fadd float %d1, %p11
  %e1s = fsub float %p11, %d1
  %e1  = select i1 %n1, float %e1s, float %e1a
  %e2a = fadd float %d2, %p12
  %e2s = fsub float %p12, %d2
  %e2  = select i1 %n1, float %e2s, float %e2a
  %e3a = fadd float %d3, %p13
  %e3s = fsub float %p13, %d3
  %e3  = select i1 %n1, float %e3s, float %e3a

  ; Step 16 (XOR 4)
  %t2 = and i32 %lane, 4
  %n2 = icmp ne i32 %t2, 0
  %p20 = call float @w32_xor(float %e0, i32 4127)
  %p21 = call float @w32_xor(float %e1, i32 4127)
  %p22 = call float @w32_xor(float %e2, i32 4127)
  %p23 = call float @w32_xor(float %e3, i32 4127)
  %f0a = fadd float %e0, %p20
  %f0s = fsub float %p20, %e0
  %f0  = select i1 %n2, float %f0s, float %f0a
  %f1a = fadd float %e1, %p21
  %f1s = fsub float %p21, %e1
  %f1  = select i1 %n2, float %f1s, float %f1a
  %f2a = fadd float %e2, %p22
  %f2s = fsub float %p22, %e2
  %f2  = select i1 %n2, float %f2s, float %f2a
  %f3a = fadd float %e3, %p23
  %f3s = fsub float %p23, %e3
  %f3  = select i1 %n2, float %f3s, float %f3a

  ; Step 32 (XOR 8)
  %t3 = and i32 %lane, 8
  %n3 = icmp ne i32 %t3, 0
  %p30 = call float @w32_xor(float %f0, i32 8223)
  %p31 = call float @w32_xor(float %f1, i32 8223)
  %p32 = call float @w32_xor(float %f2, i32 8223)
  %p33 = call float @w32_xor(float %f3, i32 8223)
  %g0a = fadd float %f0, %p30
  %g0s = fsub float %p30, %f0
  %g0  = select i1 %n3, float %g0s, float %g0a
  %g1a = fadd float %f1, %p31
  %g1s = fsub float %p31, %f1
  %g1  = select i1 %n3, float %g1s, float %g1a
  %g2a = fadd float %f2, %p32
  %g2s = fsub float %p32, %f2
  %g2  = select i1 %n3, float %g2s, float %g2a
  %g3a = fadd float %f3, %p33
  %g3s = fsub float %p33, %f3
  %g3  = select i1 %n3, float %g3s, float %g3a

  ; Step 64 (XOR 16) + scale by 1/sqrt(128) = 0.08838834764831845
  %t4 = and i32 %lane, 16
  %n4 = icmp ne i32 %t4, 0
  %p40 = call float @w32_xor16(float %g0)
  %p41 = call float @w32_xor16(float %g1)
  %p42 = call float @w32_xor16(float %g2)
  %p43 = call float @w32_xor16(float %g3)
  %h0a = fadd float %g0, %p40
  %h0s = fsub float %p40, %g0
  %h0r = select i1 %n4, float %h0s, float %h0a
  %h1a = fadd float %g1, %p41
  %h1s = fsub float %p41, %g1
  %h1r = select i1 %n4, float %h1s, float %h1a
  %h2a = fadd float %g2, %p42
  %h2s = fsub float %p42, %g2
  %h2r = select i1 %n4, float %h2s, float %h2a
  %h3a = fadd float %g3, %p43
  %h3s = fsub float %p43, %g3
  %h3r = select i1 %n4, float %h3s, float %h3a

  %y0 = fmul float %h0r, 0x3FB6A09E60000000
  %y1 = fmul float %h1r, 0x3FB6A09E60000000
  %y2 = fmul float %h2r, 0x3FB6A09E60000000
  %y3 = fmul float %h3r, 0x3FB6A09E60000000

  ; Quantize 128-elem block to int8 + scale + sum8 (for unsigned u4 sudot4!)
  %ay0 = call float @llvm.fabs.f32(float %y0)
  %ay1 = call float @llvm.fabs.f32(float %y1)
  %ay2 = call float @llvm.fabs.f32(float %y2)
  %ay3 = call float @llvm.fabs.f32(float %y3)
  %m01 = call float @llvm.maxnum.f32(float %ay0, float %ay1)
  %m23 = call float @llvm.maxnum.f32(float %ay2, float %ay3)
  %ml  = call float @llvm.maxnum.f32(float %m01, float %m23)
  %amax = call float @w32_max(float %ml)

  %sc   = fmul float %amax, 0x3F80204080000000 ; amax / 127.0
  %nz   = fcmp ogt float %amax, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amax)
  %inv0 = fmul float 127.0, %rcp
  %inv  = select i1 %nz, float %inv0, float 0.0

  %yf0 = fmul float %y0, %inv
  %yf1 = fmul float %y1, %inv
  %yf2 = fmul float %y2, %inv
  %yf3 = fmul float %y3, %inv
  %qr0 = call float @llvm.rint.f32(float %yf0)
  %qr1 = call float @llvm.rint.f32(float %yf1)
  %qr2 = call float @llvm.rint.f32(float %yf2)
  %qr3 = call float @llvm.rint.f32(float %yf3)
  %qc0a = call float @llvm.maxnum.f32(float %qr0, float -127.0)
  %qc0  = call float @llvm.minnum.f32(float %qc0a, float 127.0)
  %qc1a = call float @llvm.maxnum.f32(float %qr1, float -127.0)
  %qc1  = call float @llvm.minnum.f32(float %qc1a, float 127.0)
  %qc2a = call float @llvm.maxnum.f32(float %qr2, float -127.0)
  %qc2  = call float @llvm.minnum.f32(float %qc2a, float 127.0)
  %qc3a = call float @llvm.maxnum.f32(float %qr3, float -127.0)
  %qc3  = call float @llvm.minnum.f32(float %qc3a, float 127.0)
  %qi0 = fptosi float %qc0 to i32
  %qi1 = fptosi float %qc1 to i32
  %qi2 = fptosi float %qc2 to i32
  %qi3 = fptosi float %qc3 to i32

  ; Pack 4 int8s into 1 i32 and store 4-byte aligned!
  %b0m = and i32 %qi0, 255
  %b1m = and i32 %qi1, 255
  %b2m = and i32 %qi2, 255
  %b3m = and i32 %qi3, 255
  %b1s = shl i32 %b1m, 8
  %b2s = shl i32 %b2m, 16
  %b3s = shl i32 %b3m, 24
  %pk01 = or i32 %b0m, %b1s
  %pk23 = or i32 %b2s, %b3s
  %pk   = or i32 %pk01, %pk23
  %pi8 = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %xoff
  store i32 %pk, ptr addrspace(1) %pi8, align 4

  ; Sum all 128 int8s for unsigned u4 bias correction: sum8 = 8 * sum(x_i8)
  %s01 = add i32 %qi0, %qi1
  %s23 = add i32 %qi2, %qi3
  %sl  = add i32 %s01, %s23
  %sg  = call i32 @w32_sum_i32(i32 %sl)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st_meta, label %exit

st_meta:
  %psc = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %gblk64
  store float %sc, ptr addrspace(1) %psc, align 4
  %sgf = sitofp i32 %sg to float
  %sm8 = fmul float %sgf, 8.0
  %psm = getelementptr inbounds float, ptr addrspace(1) %out_sum8, i64 %gblk64
  store float %sm8, ptr addrspace(1) %psm, align 4
  br label %exit

exit:
  ret void
}

; Helper for I4R128 unsigned u4 x signed Q8_128 via 8x v_dot4_i32_iu8 (0 nibble-sub overhead!)
define internal float @i4_sdot4_one(
    i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3,
    i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3,
    float %wd, ptr addrspace(1) %xi_base, ptr addrspace(1) %xs_base, ptr addrspace(1) %xsm_base,
    i64 %k_lo, i64 %b64, i1 %is_sub0, float %acc) alwaysinline {
  %pxl = getelementptr inbounds i8, ptr addrspace(1) %xi_base, i64 %k_lo
  %pxh = getelementptr inbounds i8, ptr addrspace(1) %pxl, i64 64
  %xl  = load <4 x i32>, ptr addrspace(1) %pxl, align 16
  %xh  = load <4 x i32>, ptr addrspace(1) %pxh, align 16
  %xl0 = extractelement <4 x i32> %xl, i32 0
  %xl1 = extractelement <4 x i32> %xl, i32 1
  %xl2 = extractelement <4 x i32> %xl, i32 2
  %xl3 = extractelement <4 x i32> %xl, i32 3
  %xh0 = extractelement <4 x i32> %xh, i32 0
  %xh1 = extractelement <4 x i32> %xh, i32 1
  %xh2 = extractelement <4 x i32> %xh, i32 2
  %xh3 = extractelement <4 x i32> %xh, i32 3

  %d0 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl0, i1 true, i32 %xl0, i32 0,   i1 false)
  %d1 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl1, i1 true, i32 %xl1, i32 %d0, i1 false)
  %d2 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl2, i1 true, i32 %xl2, i32 %d1, i1 false)
  %d3 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wl3, i1 true, i32 %xl3, i32 %d2, i1 false)
  %d4 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh0, i1 true, i32 %xh0, i32 %d3, i1 false)
  %d5 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh1, i1 true, i32 %xh1, i32 %d4, i1 false)
  %d6 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh2, i1 true, i32 %xh2, i32 %d5, i1 false)
  %d7 = call i32 @llvm.amdgcn.sudot4(i1 false, i32 %wh3, i1 true, i32 %xh3, i32 %d6, i1 false)

  %df0 = sitofp i32 %d7 to float
  %psm = getelementptr inbounds float, ptr addrspace(1) %xsm_base, i64 %b64
  %sm8 = load float, ptr addrspace(1) %psm, align 4
  %dfm = fsub float %df0, %sm8
  %df  = select i1 %is_sub0, float %dfm, float %df0

  %ps  = getelementptr inbounds float, ptr addrspace(1) %xs_base, i64 %b64
  %xs  = load float, ptr addrspace(1) %ps, align 4
  %sc  = fmul float %wd, %xs
  %r   = call float @llvm.fma.f32(float %sc, float %df, float %acc)
  ret float %r
}

; ============================================================================
; T2. nano_gemm_i4r128_sdot4_w32 — 128-bit Split-Stream I4R128 GEMM (B >= 1!)
;     4 rows/WG, 4 lanes/128-elem block = 8 blocks (1024 weights) per Wave32 iter!
;     Grid: ((M + 3) / 4) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gemm_i4r128_sdot4_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_sc,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum8,
    ptr addrspace(1) noalias %y_batch,
    i32 %M,
    i32 %K,
    i32 %B,
    i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %in_m = icmp ult i32 %row, %M
  br i1 %in_m, label %setup, label %exit

setup:
  %nblk    = lshr i32 %K, 7
  %nblk64  = zext i32 %nblk to i64
  %row64   = zext i32 %row to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %halfK64 = lshr i64 %K64, 1
  %wn_off  = mul i64 %row64, %halfK64
  %ws_off  = mul i64 %row64, %nblk64
  %wn_row  = getelementptr inbounds i8,   ptr addrspace(1) %w_nib, i64 %wn_off
  %ws_row  = getelementptr inbounds half, ptr addrspace(1) %w_sc,  i64 %ws_off

  %sub_blk = lshr i32 %lane, 2
  %sub_ln  = and i32 %lane, 3
  %sub_o16 = shl i32 %sub_ln, 4
  %sub_o64 = zext i32 %sub_o16 to i64
  %is_sub0 = icmp eq i32 %sub_ln, 0
  %is_l0   = icmp eq i32 %lane, 0
  %do_add  = icmp ne i32 %add_flag, 0
  br label %b_outer

b_outer:
  %boff = phi i32 [ 0, %setup ], [ %boff_n, %b_next ]
  %brem = sub i32 %B, %boff
  %bok  = icmp ult i32 %boff, %B
  br i1 %bok, label %b_prep, label %exit

b_prep:
  %bc   = icmp ult i32 %brem, 8
  %bn   = select i1 %bc, i32 %brem, i32 8
  %bo64 = zext i32 %boff to i64
  %xi_b = mul i64 %bo64, %K64
  %xs_b = mul i64 %bo64, %nblk64
  %y_b  = mul i64 %bo64, %M64
  %xi0  = getelementptr inbounds i8,    ptr addrspace(1) %x_i8,   i64 %xi_b
  %xs0  = getelementptr inbounds float, ptr addrspace(1) %x_sc,   i64 %xs_b
  %xm0  = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %xs_b
  %y0   = getelementptr inbounds float, ptr addrspace(1) %y_batch, i64 %y_b

  %is_b1 = icmp eq i32 %bn, 1
  br i1 %is_b1, label %l1_cond, label %chk_b4

chk_b4:
  %is_b4 = icmp ule i32 %bn, 4
  br i1 %is_b4, label %l4_prep, label %l8_prep

l4_prep:
  %bnm1_4 = sub i32 %bn, 1
  %c1_4   = icmp ult i32 1, %bn
  %b1i_4  = select i1 %c1_4, i32 1, i32 %bnm1_4
  %b1_4   = zext i32 %b1i_4 to i64
  %c2_4   = icmp ult i32 2, %bn
  %b2i_4  = select i1 %c2_4, i32 2, i32 %bnm1_4
  %b2_4   = zext i32 %b2i_4 to i64
  %c3_4   = icmp ult i32 3, %bn
  %b3i_4  = select i1 %c3_4, i32 3, i32 %bnm1_4
  %b3_4   = zext i32 %b3i_4 to i64
  %oi1_4  = mul i64 %b1_4, %K64
  %xi1_4  = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi1_4
  %os1_4  = mul i64 %b1_4, %nblk64
  %xs1_4  = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os1_4
  %xm1_4  = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os1_4
  %oi2_4  = mul i64 %b2_4, %K64
  %xi2_4  = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi2_4
  %os2_4  = mul i64 %b2_4, %nblk64
  %xs2_4  = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os2_4
  %xm2_4  = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os2_4
  %oi3_4  = mul i64 %b3_4, %K64
  %xi3_4  = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi3_4
  %os3_4  = mul i64 %b3_4, %nblk64
  %xs3_4  = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os3_4
  %xm3_4  = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os3_4
  br label %l4_cond

l4_cond:
  %b4k   = phi i32   [ %sub_blk, %l4_prep ], [ %b4k_n, %l4_body ]
  %a0_4  = phi float [ 0.0, %l4_prep ],      [ %a0_4n, %l4_body ]
  %a1_4  = phi float [ 0.0, %l4_prep ],      [ %a1_4n, %l4_body ]
  %a2_4  = phi float [ 0.0, %l4_prep ],      [ %a2_4n, %l4_body ]
  %a3_4  = phi float [ 0.0, %l4_prep ],      [ %a3_4n, %l4_body ]
  %cm4   = icmp ult i32 %b4k, %nblk
  br i1 %cm4, label %l4_body, label %l4_red

l4_body:
  %b4k64 = zext i32 %b4k to i64
  %no4a  = shl i64 %b4k64, 6
  %no4   = add i64 %no4a, %sub_o64
  %pn4   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %no4
  %w16_4 = load <4 x i32>, ptr addrspace(1) %pn4, align 16
  %ps4   = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %b4k64
  %dh4   = load half, ptr addrspace(1) %ps4, align 2
  %wd4   = fpext half %dh4 to float
  %w0_4  = extractelement <4 x i32> %w16_4, i32 0
  %w1_4  = extractelement <4 x i32> %w16_4, i32 1
  %w2_4  = extractelement <4 x i32> %w16_4, i32 2
  %w3_4  = extractelement <4 x i32> %w16_4, i32 3
  %wl0_4 = and i32 %w0_4, 252645135
  %wl1_4 = and i32 %w1_4, 252645135
  %wl2_4 = and i32 %w2_4, 252645135
  %wl3_4 = and i32 %w3_4, 252645135
  %wh0c  = lshr i32 %w0_4, 4
  %wh1c  = lshr i32 %w1_4, 4
  %wh2c  = lshr i32 %w2_4, 4
  %wh3c  = lshr i32 %w3_4, 4
  %wh0_4 = and i32 %wh0c, 252645135
  %wh1_4 = and i32 %wh1c, 252645135
  %wh2_4 = and i32 %wh2c, 252645135
  %wh3_4 = and i32 %wh3c, 252645135
  %k0_4  = shl i64 %b4k64, 7
  %klo4  = add i64 %k0_4, %sub_o64
  %a0_4n = call float @i4_sdot4_one(i32 %wl0_4, i32 %wl1_4, i32 %wl2_4, i32 %wl3_4, i32 %wh0_4, i32 %wh1_4, i32 %wh2_4, i32 %wh3_4, float %wd4, ptr addrspace(1) %xi0,   ptr addrspace(1) %xs0,   ptr addrspace(1) %xm0,   i64 %klo4, i64 %b4k64, i1 %is_sub0, float %a0_4)
  %a1_4n = call float @i4_sdot4_one(i32 %wl0_4, i32 %wl1_4, i32 %wl2_4, i32 %wl3_4, i32 %wh0_4, i32 %wh1_4, i32 %wh2_4, i32 %wh3_4, float %wd4, ptr addrspace(1) %xi1_4, ptr addrspace(1) %xs1_4, ptr addrspace(1) %xm1_4, i64 %klo4, i64 %b4k64, i1 %is_sub0, float %a1_4)
  %a2_4n = call float @i4_sdot4_one(i32 %wl0_4, i32 %wl1_4, i32 %wl2_4, i32 %wl3_4, i32 %wh0_4, i32 %wh1_4, i32 %wh2_4, i32 %wh3_4, float %wd4, ptr addrspace(1) %xi2_4, ptr addrspace(1) %xs2_4, ptr addrspace(1) %xm2_4, i64 %klo4, i64 %b4k64, i1 %is_sub0, float %a2_4)
  %a3_4n = call float @i4_sdot4_one(i32 %wl0_4, i32 %wl1_4, i32 %wl2_4, i32 %wl3_4, i32 %wh0_4, i32 %wh1_4, i32 %wh2_4, i32 %wh3_4, float %wd4, ptr addrspace(1) %xi3_4, ptr addrspace(1) %xs3_4, ptr addrspace(1) %xm3_4, i64 %klo4, i64 %b4k64, i1 %is_sub0, float %a3_4)
  %b4k_n = add i32 %b4k, 8
  br label %l4_cond

l4_red:
  %t0_4 = call float @w32_sum(float %a0_4)
  %t1_4 = call float @w32_sum(float %a1_4)
  %t2_4 = call float @w32_sum(float %a2_4)
  %t3_4 = call float @w32_sum(float %a3_4)
  br i1 %is_l0, label %w4loop, label %b_next

w4loop:
  %w4i = phi i32 [ 0, %l4_red ], [ %w4i_n, %w4body ]
  %w4c = icmp ult i32 %w4i, %bn
  br i1 %w4c, label %w4body, label %b_next

w4body:
  %e1_4  = icmp eq i32 %w4i, 1
  %v01_4 = select i1 %e1_4, float %t1_4, float %t0_4
  %e2_4  = icmp eq i32 %w4i, 2
  %v02_4 = select i1 %e2_4, float %t2_4, float %v01_4
  %e3_4  = icmp eq i32 %w4i, 3
  %wv_4  = select i1 %e3_4, float %t3_4, float %v02_4
  %w4i64 = zext i32 %w4i to i64
  %wm_4  = mul i64 %w4i64, %M64
  %wy_4  = add i64 %wm_4, %row64
  %pyw4  = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %wy_4
  %oldw4 = load float, ptr addrspace(1) %pyw4, align 4
  %addw4 = fadd float %oldw4, %wv_4
  %finw4 = select i1 %do_add, float %addw4, float %wv_4
  store float %finw4, ptr addrspace(1) %pyw4, align 4
  %w4i_n = add i32 %w4i, 1
  br label %w4loop

l1_cond:
  %b1k = phi i32   [ %sub_blk, %b_prep ], [ %b1k_n, %l1_body ]
  %s0  = phi float [ 0.0, %b_prep ],      [ %s0_n, %l1_body ]
  %cm1 = icmp ult i32 %b1k, %nblk
  br i1 %cm1, label %l1_body, label %l1_red

l1_body:
  %b1k64 = zext i32 %b1k to i64
  %no1a  = shl i64 %b1k64, 6
  %no1   = add i64 %no1a, %sub_o64
  %pn1   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %no1
  %w16   = load <4 x i32>, ptr addrspace(1) %pn1, align 16
  %ps1   = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %b1k64
  %dh1   = load half, ptr addrspace(1) %ps1, align 2
  %wd1   = fpext half %dh1 to float
  %w0_1  = extractelement <4 x i32> %w16, i32 0
  %w1_1  = extractelement <4 x i32> %w16, i32 1
  %w2_1  = extractelement <4 x i32> %w16, i32 2
  %w3_1  = extractelement <4 x i32> %w16, i32 3
  %wl0_1 = and i32 %w0_1, 252645135 ; 0x0F0F0F0F
  %wl1_1 = and i32 %w1_1, 252645135
  %wl2_1 = and i32 %w2_1, 252645135
  %wl3_1 = and i32 %w3_1, 252645135
  %wh0a  = lshr i32 %w0_1, 4
  %wh1a  = lshr i32 %w1_1, 4
  %wh2a  = lshr i32 %w2_1, 4
  %wh3a  = lshr i32 %w3_1, 4
  %wh0_1 = and i32 %wh0a, 252645135
  %wh1_1 = and i32 %wh1a, 252645135
  %wh2_1 = and i32 %wh2a, 252645135
  %wh3_1 = and i32 %wh3a, 252645135
  %k0_1  = shl i64 %b1k64, 7
  %klo1  = add i64 %k0_1, %sub_o64
  %s0_n  = call float @i4_sdot4_one(i32 %wl0_1, i32 %wl1_1, i32 %wl2_1, i32 %wl3_1,
                                    i32 %wh0_1, i32 %wh1_1, i32 %wh2_1, i32 %wh3_1,
                                    float %wd1, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, ptr addrspace(1) %xm0,
                                    i64 %klo1, i64 %b1k64, i1 %is_sub0, float %s0)
  %b1k_n = add i32 %b1k, 8
  br label %l1_cond

l1_red:
  %ts0 = call float @w32_sum(float %s0)
  br i1 %is_l0, label %l1_st, label %b_next

l1_st:
  %py_s0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  %ov_s0 = load float, ptr addrspace(1) %py_s0, align 4
  %av_s0 = fadd float %ov_s0, %ts0
  %fv_s0 = select i1 %do_add, float %av_s0, float %ts0
  store float %fv_s0, ptr addrspace(1) %py_s0, align 4
  br label %b_next

l8_prep:
  %bnm1 = sub i32 %bn, 1
  %c1  = icmp ult i32 1, %bn
  %b1i = select i1 %c1, i32 1, i32 %bnm1
  %b1  = zext i32 %b1i to i64
  %c2  = icmp ult i32 2, %bn
  %b2i = select i1 %c2, i32 2, i32 %bnm1
  %b2  = zext i32 %b2i to i64
  %c3  = icmp ult i32 3, %bn
  %b3i = select i1 %c3, i32 3, i32 %bnm1
  %b3  = zext i32 %b3i to i64
  %c4  = icmp ult i32 4, %bn
  %b4i = select i1 %c4, i32 4, i32 %bnm1
  %b4  = zext i32 %b4i to i64
  %c5  = icmp ult i32 5, %bn
  %b5i = select i1 %c5, i32 5, i32 %bnm1
  %b5  = zext i32 %b5i to i64
  %c6  = icmp ult i32 6, %bn
  %b6i = select i1 %c6, i32 6, i32 %bnm1
  %b6  = zext i32 %b6i to i64
  %c7  = icmp ult i32 7, %bn
  %b7i = select i1 %c7, i32 7, i32 %bnm1
  %b7  = zext i32 %b7i to i64

  %oi1 = mul i64 %b1, %K64
  %xi1 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi1
  %os1 = mul i64 %b1, %nblk64
  %xs1 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os1
  %xm1 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os1
  %oi2 = mul i64 %b2, %K64
  %xi2 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi2
  %os2 = mul i64 %b2, %nblk64
  %xs2 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os2
  %xm2 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os2
  %oi3 = mul i64 %b3, %K64
  %xi3 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi3
  %os3 = mul i64 %b3, %nblk64
  %xs3 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os3
  %xm3 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os3
  %oi4 = mul i64 %b4, %K64
  %xi4 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi4
  %os4 = mul i64 %b4, %nblk64
  %xs4 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os4
  %xm4 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os4
  %oi5 = mul i64 %b5, %K64
  %xi5 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi5
  %os5 = mul i64 %b5, %nblk64
  %xs5 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os5
  %xm5 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os5
  %oi6 = mul i64 %b6, %K64
  %xi6 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi6
  %os6 = mul i64 %b6, %nblk64
  %xs6 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os6
  %xm6 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os6
  %oi7 = mul i64 %b7, %K64
  %xi7 = getelementptr inbounds i8,    ptr addrspace(1) %xi0, i64 %oi7
  %os7 = mul i64 %b7, %nblk64
  %xs7 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %os7
  %xm7 = getelementptr inbounds float, ptr addrspace(1) %xm0, i64 %os7
  br label %l8_cond

l8_cond:
  %b8k = phi i32   [ %sub_blk, %l8_prep ], [ %b8k_n, %l8_body ]
  %a0  = phi float [ 0.0, %l8_prep ],      [ %a0_n, %l8_body ]
  %a1  = phi float [ 0.0, %l8_prep ],      [ %a1_n, %l8_body ]
  %a2  = phi float [ 0.0, %l8_prep ],      [ %a2_n, %l8_body ]
  %a3  = phi float [ 0.0, %l8_prep ],      [ %a3_n, %l8_body ]
  %a4  = phi float [ 0.0, %l8_prep ],      [ %a4_n, %l8_body ]
  %a5  = phi float [ 0.0, %l8_prep ],      [ %a5_n, %l8_body ]
  %a6  = phi float [ 0.0, %l8_prep ],      [ %a6_n, %l8_body ]
  %a7  = phi float [ 0.0, %l8_prep ],      [ %a7_n, %l8_body ]
  %cm8 = icmp ult i32 %b8k, %nblk
  br i1 %cm8, label %l8_body, label %l8_red

l8_body:
  %b8k64 = zext i32 %b8k to i64
  %no8a  = shl i64 %b8k64, 6
  %no8   = add i64 %no8a, %sub_o64
  %pn8   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %no8
  %w16_8 = load <4 x i32>, ptr addrspace(1) %pn8, align 16
  %ps8   = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %b8k64
  %dh8   = load half, ptr addrspace(1) %ps8, align 2
  %wd8   = fpext half %dh8 to float
  %w0_8  = extractelement <4 x i32> %w16_8, i32 0
  %w1_8  = extractelement <4 x i32> %w16_8, i32 1
  %w2_8  = extractelement <4 x i32> %w16_8, i32 2
  %w3_8  = extractelement <4 x i32> %w16_8, i32 3
  %wl0_8 = and i32 %w0_8, 252645135
  %wl1_8 = and i32 %w1_8, 252645135
  %wl2_8 = and i32 %w2_8, 252645135
  %wl3_8 = and i32 %w3_8, 252645135
  %wh0b  = lshr i32 %w0_8, 4
  %wh1b  = lshr i32 %w1_8, 4
  %wh2b  = lshr i32 %w2_8, 4
  %wh3b  = lshr i32 %w3_8, 4
  %wh0_8 = and i32 %wh0b, 252645135
  %wh1_8 = and i32 %wh1b, 252645135
  %wh2_8 = and i32 %wh2b, 252645135
  %wh3_8 = and i32 %wh3b, 252645135
  %k0_8  = shl i64 %b8k64, 7
  %klo8  = add i64 %k0_8, %sub_o64

  %a0_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, ptr addrspace(1) %xm0, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a0)
  %a1_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi1, ptr addrspace(1) %xs1, ptr addrspace(1) %xm1, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a1)
  %a2_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi2, ptr addrspace(1) %xs2, ptr addrspace(1) %xm2, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a2)
  %a3_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi3, ptr addrspace(1) %xs3, ptr addrspace(1) %xm3, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a3)
  %a4_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi4, ptr addrspace(1) %xs4, ptr addrspace(1) %xm4, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a4)
  %a5_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi5, ptr addrspace(1) %xs5, ptr addrspace(1) %xm5, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a5)
  %a6_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi6, ptr addrspace(1) %xs6, ptr addrspace(1) %xm6, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a6)
  %a7_n = call float @i4_sdot4_one(i32 %wl0_8, i32 %wl1_8, i32 %wl2_8, i32 %wl3_8, i32 %wh0_8, i32 %wh1_8, i32 %wh2_8, i32 %wh3_8, float %wd8, ptr addrspace(1) %xi7, ptr addrspace(1) %xs7, ptr addrspace(1) %xm7, i64 %klo8, i64 %b8k64, i1 %is_sub0, float %a7)
  %b8k_n = add i32 %b8k, 8
  br label %l8_cond

l8_red:
  %t0 = call float @w32_sum(float %a0)
  %t1 = call float @w32_sum(float %a1)
  %t2 = call float @w32_sum(float %a2)
  %t3 = call float @w32_sum(float %a3)
  %t4 = call float @w32_sum(float %a4)
  %t5 = call float @w32_sum(float %a5)
  %t6 = call float @w32_sum(float %a6)
  %t7 = call float @w32_sum(float %a7)
  br i1 %is_l0, label %wloop, label %b_next

wloop:
  %wi = phi i32 [ 0, %l8_red ], [ %wi_n, %wloop_body ]
  %wcond = icmp ult i32 %wi, %bn
  br i1 %wcond, label %wloop_body, label %b_next

wloop_body:
  %e1  = icmp eq i32 %wi, 1
  %v01 = select i1 %e1, float %t1, float %t0
  %e2  = icmp eq i32 %wi, 2
  %v02 = select i1 %e2, float %t2, float %v01
  %e3  = icmp eq i32 %wi, 3
  %v03 = select i1 %e3, float %t3, float %v02
  %e4  = icmp eq i32 %wi, 4
  %v04 = select i1 %e4, float %t4, float %v03
  %e5  = icmp eq i32 %wi, 5
  %v05 = select i1 %e5, float %t5, float %v04
  %e6  = icmp eq i32 %wi, 6
  %v06 = select i1 %e6, float %t6, float %v05
  %e7  = icmp eq i32 %wi, 7
  %wv  = select i1 %e7, float %t7, float %v06
  %wi64 = zext i32 %wi to i64
  %wm   = mul i64 %wi64, %M64
  %wy   = add i64 %wm, %row64
  %pyw  = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %wy
  %oldw = load float, ptr addrspace(1) %pyw, align 4
  %addw = fadd float %oldw, %wv
  %finw = select i1 %do_add, float %addw, float %wv
  store float %finw, ptr addrspace(1) %pyw, align 4
  %wi_n = add i32 %wi, 1
  br label %wloop

b_next:
  %boff_n = add i32 %boff, 8
  br label %b_outer

exit:
  ret void
}

; ============================================================================
; T3. nano_gemm_q8_wmma_w32 — RDNA 3.5 INT8 WMMA 16x16x16 Q8_0 Prefill GEMM!
;     Y[B, M] = X[B, K] @ W[M, K]^T (+ optional add_flag).
;     Grid: (ceil(B/16) * ceil(M/64)) * 128, WG: 128 (4 waves = 16B x 64M tile!)
; ============================================================================
define amdgpu_kernel void @nano_gemm_q8_wmma_w32(
    ptr addrspace(1) noalias readonly %w_q8,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias %y_f32,
    i32 %M_out,
    i32 %K,
    i32 %B_in,
    i32 %add_flag) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Mt64  = add i32 %M_out, 63
  %n_wgx = lshr i32 %Mt64, 6
  %m_tile = udiv i32 %gid, %n_wgx
  %n_wg   = urem i32 %gid, %n_wgx
  %m_base = shl i32 %m_tile, 4
  %n_wg64 = shl i32 %n_wg, 6
  %w16    = shl i32 %wave, 4
  %n_base = add i32 %n_wg64, %w16
  %ok_n   = icmp ult i32 %n_base, %M_out
  %ok_m   = icmp ult i32 %m_base, %B_in
  %ok     = and i1 %ok_n, %ok_m
  br i1 %ok, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 5
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %N64    = zext i32 %M_out to i64
  %row_b  = mul i64 %nblk64, 34

  %Nm1    = sub i32 %M_out, 1
  %n_raw  = add i32 %n_base, %col
  %n_ok   = icmp ult i32 %n_raw, %M_out
  %n_clmp = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %n_c64  = zext i32 %n_clmp to i64
  %w_off  = mul i64 %n_c64, %row_b
  %w_row  = getelementptr inbounds i8, ptr addrspace(1) %w_q8, i64 %w_off

  %Mm1    = sub i32 %B_in, 1
  %m_raw  = add i32 %m_base, %col
  %m_ok   = icmp ult i32 %m_raw, %B_in
  %m_clmp = select i1 %m_ok, i32 %m_raw, i32 %Mm1
  %m_c64  = zext i32 %m_clmp to i64
  %x_off  = mul i64 %m_c64, %K64
  %x_row  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x_off

  %m0_r = add i32 %m_base, %half
  %m0_v = icmp ult i32 %m0_r, %B_in
  %m0_c = select i1 %m0_v, i32 %m0_r, i32 %Mm1
  %m0_64 = zext i32 %m0_c to i64
  %xo0   = mul i64 %m0_64, %nblk64
  %pxs0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo0

  %m1_r = add i32 %m0_r, 2
  %m1_v = icmp ult i32 %m1_r, %B_in
  %m1_c = select i1 %m1_v, i32 %m1_r, i32 %Mm1
  %m1_64 = zext i32 %m1_c to i64
  %xo1   = mul i64 %m1_64, %nblk64
  %pxs1  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo1

  %m2_r = add i32 %m0_r, 4
  %m2_v = icmp ult i32 %m2_r, %B_in
  %m2_c = select i1 %m2_v, i32 %m2_r, i32 %Mm1
  %m2_64 = zext i32 %m2_c to i64
  %xo2   = mul i64 %m2_64, %nblk64
  %pxs2  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo2

  %m3_r = add i32 %m0_r, 6
  %m3_v = icmp ult i32 %m3_r, %B_in
  %m3_c = select i1 %m3_v, i32 %m3_r, i32 %Mm1
  %m3_64 = zext i32 %m3_c to i64
  %xo3   = mul i64 %m3_64, %nblk64
  %pxs3  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo3

  %m4_r = add i32 %m0_r, 8
  %m4_v = icmp ult i32 %m4_r, %B_in
  %m4_c = select i1 %m4_v, i32 %m4_r, i32 %Mm1
  %m4_64 = zext i32 %m4_c to i64
  %xo4   = mul i64 %m4_64, %nblk64
  %pxs4  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo4

  %m5_r = add i32 %m0_r, 10
  %m5_v = icmp ult i32 %m5_r, %B_in
  %m5_c = select i1 %m5_v, i32 %m5_r, i32 %Mm1
  %m5_64 = zext i32 %m5_c to i64
  %xo5   = mul i64 %m5_64, %nblk64
  %pxs5  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo5

  %m6_r = add i32 %m0_r, 12
  %m6_v = icmp ult i32 %m6_r, %B_in
  %m6_c = select i1 %m6_v, i32 %m6_r, i32 %Mm1
  %m6_64 = zext i32 %m6_c to i64
  %xo6   = mul i64 %m6_64, %nblk64
  %pxs6  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo6

  %m7_r = add i32 %m0_r, 14
  %m7_v = icmp ult i32 %m7_r, %B_in
  %m7_c = select i1 %m7_v, i32 %m7_r, i32 %Mm1
  %m7_64 = zext i32 %m7_c to i64
  %xo7   = mul i64 %m7_64, %nblk64
  %pxs7  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xo7
  br label %k_loop

k_loop:
  %b  = phi i32   [ 0, %setup ], [ %b_n, %k_body ]
  %f0 = phi float [ 0.0, %setup ], [ %f0_n, %k_body ]
  %f1 = phi float [ 0.0, %setup ], [ %f1_n, %k_body ]
  %f2 = phi float [ 0.0, %setup ], [ %f2_n, %k_body ]
  %f3 = phi float [ 0.0, %setup ], [ %f3_n, %k_body ]
  %f4 = phi float [ 0.0, %setup ], [ %f4_n, %k_body ]
  %f5 = phi float [ 0.0, %setup ], [ %f5_n, %k_body ]
  %f6 = phi float [ 0.0, %setup ], [ %f6_n, %k_body ]
  %f7 = phi float [ 0.0, %setup ], [ %f7_n, %k_body ]
  %ck = icmp ult i32 %b, %nblk
  br i1 %ck, label %k_body, label %store_out

k_body:
  %b64  = zext i32 %b to i64
  %boff = mul i64 %b64, 34
  %pw   = getelementptr inbounds i8, ptr addrspace(1) %w_row, i64 %boff
  %dh   = load half, ptr addrspace(1) %pw, align 2
  %wd   = fpext half %dh to float
  %pw0  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 2
  %pw1  = getelementptr inbounds i8, ptr addrspace(1) %pw, i64 18
  %wb0  = load <4 x i32>, ptr addrspace(1) %pw0, align 2
  %wb1  = load <4 x i32>, ptr addrspace(1) %pw1, align 2

  %koff = shl i64 %b64, 5
  %px0  = getelementptr inbounds i8, ptr addrspace(1) %x_row, i64 %koff
  %px1  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 16
  %xa0  = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xa1  = load <4 x i32>, ptr addrspace(1) %px1, align 16

  %acc0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %acc1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wb1, <8 x i32> %acc0, i1 false)

  %i0 = extractelement <8 x i32> %acc1, i32 0
  %i1 = extractelement <8 x i32> %acc1, i32 1
  %i2 = extractelement <8 x i32> %acc1, i32 2
  %i3 = extractelement <8 x i32> %acc1, i32 3
  %i4 = extractelement <8 x i32> %acc1, i32 4
  %i5 = extractelement <8 x i32> %acc1, i32 5
  %i6 = extractelement <8 x i32> %acc1, i32 6
  %i7 = extractelement <8 x i32> %acc1, i32 7
  %d0 = sitofp i32 %i0 to float
  %d1 = sitofp i32 %i1 to float
  %d2 = sitofp i32 %i2 to float
  %d3 = sitofp i32 %i3 to float
  %d4 = sitofp i32 %i4 to float
  %d5 = sitofp i32 %i5 to float
  %d6 = sitofp i32 %i6 to float
  %d7 = sitofp i32 %i7 to float

  %ps0 = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %b64
  %s0  = load float, ptr addrspace(1) %ps0, align 4
  %sc0 = fmul float %wd, %s0
  %f0_n = call float @llvm.fma.f32(float %d0, float %sc0, float %f0)
  %ps1 = getelementptr inbounds float, ptr addrspace(1) %pxs1, i64 %b64
  %s1  = load float, ptr addrspace(1) %ps1, align 4
  %sc1 = fmul float %wd, %s1
  %f1_n = call float @llvm.fma.f32(float %d1, float %sc1, float %f1)
  %ps2 = getelementptr inbounds float, ptr addrspace(1) %pxs2, i64 %b64
  %s2  = load float, ptr addrspace(1) %ps2, align 4
  %sc2 = fmul float %wd, %s2
  %f2_n = call float @llvm.fma.f32(float %d2, float %sc2, float %f2)
  %ps3 = getelementptr inbounds float, ptr addrspace(1) %pxs3, i64 %b64
  %s3  = load float, ptr addrspace(1) %ps3, align 4
  %sc3 = fmul float %wd, %s3
  %f3_n = call float @llvm.fma.f32(float %d3, float %sc3, float %f3)
  %ps4 = getelementptr inbounds float, ptr addrspace(1) %pxs4, i64 %b64
  %s4  = load float, ptr addrspace(1) %ps4, align 4
  %sc4 = fmul float %wd, %s4
  %f4_n = call float @llvm.fma.f32(float %d4, float %sc4, float %f4)
  %ps5 = getelementptr inbounds float, ptr addrspace(1) %pxs5, i64 %b64
  %s5  = load float, ptr addrspace(1) %ps5, align 4
  %sc5 = fmul float %wd, %s5
  %f5_n = call float @llvm.fma.f32(float %d5, float %sc5, float %f5)
  %ps6 = getelementptr inbounds float, ptr addrspace(1) %pxs6, i64 %b64
  %s6  = load float, ptr addrspace(1) %ps6, align 4
  %sc6 = fmul float %wd, %s6
  %f6_n = call float @llvm.fma.f32(float %d6, float %sc6, float %f6)
  %ps7 = getelementptr inbounds float, ptr addrspace(1) %pxs7, i64 %b64
  %s7  = load float, ptr addrspace(1) %ps7, align 4
  %sc7 = fmul float %wd, %s7
  %f7_n = call float @llvm.fma.f32(float %d7, float %sc7, float %f7)
  %b_n = add i32 %b, 1
  br label %k_loop

store_out:
  %do_add = icmp ne i32 %add_flag, 0
  br i1 %n_ok, label %w0, label %exit

w0:
  br i1 %m0_v, label %w0s, label %w1
w0s:
  %ym0 = mul i64 %m0_64, %N64
  %yo0 = add i64 %ym0, %n_c64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0
  %ov0 = load float, ptr addrspace(1) %py0, align 4
  %av0 = fadd float %ov0, %f0
  %fv0 = select i1 %do_add, float %av0, float %f0
  store float %fv0, ptr addrspace(1) %py0, align 4
  br label %w1
w1:
  br i1 %m1_v, label %w1s, label %w2
w1s:
  %ym1 = mul i64 %m1_64, %N64
  %yo1 = add i64 %ym1, %n_c64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1
  %ov1 = load float, ptr addrspace(1) %py1, align 4
  %av1 = fadd float %ov1, %f1
  %fv1 = select i1 %do_add, float %av1, float %f1
  store float %fv1, ptr addrspace(1) %py1, align 4
  br label %w2
w2:
  br i1 %m2_v, label %w2s, label %w3
w2s:
  %ym2 = mul i64 %m2_64, %N64
  %yo2 = add i64 %ym2, %n_c64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo2
  %ov2 = load float, ptr addrspace(1) %py2, align 4
  %av2 = fadd float %ov2, %f2
  %fv2 = select i1 %do_add, float %av2, float %f2
  store float %fv2, ptr addrspace(1) %py2, align 4
  br label %w3
w3:
  br i1 %m3_v, label %w3s, label %w4
w3s:
  %ym3 = mul i64 %m3_64, %N64
  %yo3 = add i64 %ym3, %n_c64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo3
  %ov3 = load float, ptr addrspace(1) %py3, align 4
  %av3 = fadd float %ov3, %f3
  %fv3 = select i1 %do_add, float %av3, float %f3
  store float %fv3, ptr addrspace(1) %py3, align 4
  br label %w4
w4:
  br i1 %m4_v, label %w4s, label %w5
w4s:
  %ym4 = mul i64 %m4_64, %N64
  %yo4 = add i64 %ym4, %n_c64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo4
  %ov4 = load float, ptr addrspace(1) %py4, align 4
  %av4 = fadd float %ov4, %f4
  %fv4 = select i1 %do_add, float %av4, float %f4
  store float %fv4, ptr addrspace(1) %py4, align 4
  br label %w5
w5:
  br i1 %m5_v, label %w5s, label %w6
w5s:
  %ym5 = mul i64 %m5_64, %N64
  %yo5 = add i64 %ym5, %n_c64
  %py5 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo5
  %ov5 = load float, ptr addrspace(1) %py5, align 4
  %av5 = fadd float %ov5, %f5
  %fv5 = select i1 %do_add, float %av5, float %f5
  store float %fv5, ptr addrspace(1) %py5, align 4
  br label %w6
w6:
  br i1 %m6_v, label %w6s, label %w7
w6s:
  %ym6 = mul i64 %m6_64, %N64
  %yo6 = add i64 %ym6, %n_c64
  %py6 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo6
  %ov6 = load float, ptr addrspace(1) %py6, align 4
  %av6 = fadd float %ov6, %f6
  %fv6 = select i1 %do_add, float %av6, float %f6
  store float %fv6, ptr addrspace(1) %py6, align 4
  br label %w7
w7:
  br i1 %m7_v, label %w7s, label %exit
w7s:
  %ym7 = mul i64 %m7_64, %N64
  %yo7 = add i64 %ym7, %n_c64
  %py7 = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo7
  %ov7 = load float, ptr addrspace(1) %py7, align 4
  %av7 = fadd float %ov7, %f7
  %fv7 = select i1 %do_add, float %av7, float %f7
  store float %fv7, ptr addrspace(1) %py7, align 4
  br label %exit

exit:
  ret void
}


@i4w_nib = internal addrspace(3) global [2 x [16 x [4 x <4 x i32>]]] undef, align 16
@i4w_sc  = internal addrspace(3) global [2 x [16 x float]] undef, align 4

; ============================================================================
; T4. nano_gemm_i4r128_wmma_w32 — 64-Token x 32-Row LDS-Coalesced RDNA 3.5 INT8 WMMA I4R128!
;     1 coalesced 64B/row DRAM load serves 64 tokens (4x less DRAM traffic, 0 L1 set conflicts!).
;     Unpacks u4 nibbles ONCE per wave and executes 16x WMMA across 2x 16-token tiles (65,536 MACs!).
;     Grid: (ceil(B/64) * ceil(M/32)) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gemm_i4r128_wmma_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_sc,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum8,
    ptr addrspace(1) noalias %y_f32,
    i32 %M_out,
    i32 %K,
    i32 %B_in,
    i32 %add_flag) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %col   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4

  %Mt32  = add i32 %M_out, 31
  %n_wgx = lshr i32 %Mt32, 5
  %m_tile = udiv i32 %gid, %n_wgx
  %n_wg   = urem i32 %gid, %n_wgx
  %m_wg0  = shl i32 %m_tile, 6
  %n_wg32 = shl i32 %n_wg, 5

  %wrow   = lshr i32 %wave, 1
  %wtok   = and i32 %wave, 1
  %wr16   = shl i32 %wrow, 4
  %wt32   = shl i32 %wtok, 5
  %n_base = add i32 %n_wg32, %wr16
  %m0_base = add i32 %m_wg0, %wt32
  %m1_base = add i32 %m0_base, 16

  %ok_n   = icmp ult i32 %n_wg32, %M_out
  %ok_m   = icmp ult i32 %m_wg0, %B_in
  %ok     = and i1 %ok_n, %ok_m
  br i1 %ok, label %setup, label %exit

setup:
  %nblk   = lshr i32 %K, 7
  %nblk64 = zext i32 %nblk to i64
  %K64    = zext i32 %K to i64
  %N64    = zext i32 %M_out to i64
  %hK64   = lshr i64 %K64, 1
  %wr64   = zext i32 %wrow to i64
  %col64  = zext i32 %col to i64

  %Nm1    = sub i32 %M_out, 1
  %n_raw  = add i32 %n_base, %col
  %n_ok   = icmp ult i32 %n_raw, %M_out
  %n_clmp = select i1 %n_ok, i32 %n_raw, i32 %Nm1
  %n_c64  = zext i32 %n_clmp to i64

  ; Cooperative 64B-coalesced loader (64 lanes = 16 rows x 4 chunks of 16B = 1 full 128-elem I4 block!)
  %tid64  = and i32 %tid, 63
  %lr     = lshr i32 %tid64, 2
  %lc     = and i32 %tid64, 3
  %lr64   = zext i32 %lr to i64
  %lc64   = zext i32 %lc to i64
  %lc16   = shl i64 %lc64, 4
  %is_lc0 = icmp eq i32 %lc, 0

  %rl_raw = add i32 %n_base, %lr
  %rl_ok  = icmp ult i32 %rl_raw, %M_out
  %rl_c   = select i1 %rl_ok, i32 %rl_raw, i32 %Nm1
  %rl_64  = zext i32 %rl_c to i64
  %wn_o0  = mul i64 %rl_64, %hK64
  %wn_off = add i64 %wn_o0, %lc16
  %ws_off = mul i64 %rl_64, %nblk64
  %wn_row = getelementptr inbounds i8,   ptr addrspace(1) %w_nib, i64 %wn_off
  %ws_row = getelementptr inbounds half, ptr addrspace(1) %w_sc,  i64 %ws_off

  %plw    = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @i4w_nib, i64 0, i64 %wr64, i64 %lr64, i64 %lc64
  %pls    = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @i4w_sc, i64 0, i64 %wr64, i64 %lr64
  %pls_c  = getelementptr inbounds [2 x [16 x float]], ptr addrspace(3) @i4w_sc, i64 0, i64 %wr64, i64 %col64
  %plw_c0 = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @i4w_nib, i64 0, i64 %wr64, i64 %col64, i64 0
  %plw_c1 = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @i4w_nib, i64 0, i64 %wr64, i64 %col64, i64 1
  %plw_c2 = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @i4w_nib, i64 0, i64 %wr64, i64 %col64, i64 2
  %plw_c3 = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @i4w_nib, i64 0, i64 %wr64, i64 %col64, i64 3

  %Mm1    = sub i32 %B_in, 1
  %has_t0 = icmp ult i32 %m0_base, %B_in
  %has_t1 = icmp ult i32 %m1_base, %B_in

  ; Tile 0 (m0_base..m0_base+15) A-row pointer
  %m0c_r  = add i32 %m0_base, %col
  %m0c_ok = icmp ult i32 %m0c_r, %B_in
  %m0c_c  = select i1 %m0c_ok, i32 %m0c_r, i32 %Mm1
  %m0c_64 = zext i32 %m0c_c to i64
  %x0_off = mul i64 %m0c_64, %K64
  %x0_row = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x0_off

  ; Tile 1 (m1_base..m1_base+15) A-row pointer
  %m1c_r  = add i32 %m1_base, %col
  %m1c_ok = icmp ult i32 %m1c_r, %B_in
  %m1c_c  = select i1 %m1c_ok, i32 %m1c_r, i32 %Mm1
  %m1c_64 = zext i32 %m1c_c to i64
  %x1_off = mul i64 %m1c_64, %K64
  %x1_row = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %x1_off

  ; Base offsets for x_sc / x_sum8 rows (2 * nblk64 stride between consecutive j!)
  %m0_h   = add i32 %m0_base, %half
  %m1_h   = add i32 %m1_base, %half
  br label %k_loop

k_loop:
  %b  = phi i32   [ 0, %setup ], [ %b_n, %k_end ]
  %f0 = phi float [ 0.0, %setup ], [ %f0_e, %k_end ]
  %f1 = phi float [ 0.0, %setup ], [ %f1_e, %k_end ]
  %f2 = phi float [ 0.0, %setup ], [ %f2_e, %k_end ]
  %f3 = phi float [ 0.0, %setup ], [ %f3_e, %k_end ]
  %f4 = phi float [ 0.0, %setup ], [ %f4_e, %k_end ]
  %f5 = phi float [ 0.0, %setup ], [ %f5_e, %k_end ]
  %f6 = phi float [ 0.0, %setup ], [ %f6_e, %k_end ]
  %f7 = phi float [ 0.0, %setup ], [ %f7_e, %k_end ]
  %g0 = phi float [ 0.0, %setup ], [ %g0_e, %k_end ]
  %g1 = phi float [ 0.0, %setup ], [ %g1_e, %k_end ]
  %g2 = phi float [ 0.0, %setup ], [ %g2_e, %k_end ]
  %g3 = phi float [ 0.0, %setup ], [ %g3_e, %k_end ]
  %g4 = phi float [ 0.0, %setup ], [ %g4_e, %k_end ]
  %g5 = phi float [ 0.0, %setup ], [ %g5_e, %k_end ]
  %g6 = phi float [ 0.0, %setup ], [ %g6_e, %k_end ]
  %g7 = phi float [ 0.0, %setup ], [ %g7_e, %k_end ]
  %ck = icmp ult i32 %b, %nblk
  br i1 %ck, label %k_load, label %store_out

k_load:
  %b64  = zext i32 %b to i64
  %noff = shl i64 %b64, 6
  %pg   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %noff
  %wv   = load <4 x i32>, ptr addrspace(1) %pg, align 16
  store <4 x i32> %wv, ptr addrspace(3) %plw, align 16
  br i1 %is_lc0, label %ld_sc, label %ld_sync

ld_sc:
  %pws = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %b64
  %dh  = load half, ptr addrspace(1) %pws, align 2
  %wdf = fpext half %dh to float
  store float %wdf, ptr addrspace(3) %pls, align 4
  br label %ld_sync

ld_sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %has_t0, label %do_t0, label %k_end

do_t0:
  %wd  = load float, ptr addrspace(3) %pls_c, align 4
  %wn0 = load <4 x i32>, ptr addrspace(3) %plw_c0, align 16
  %wn1 = load <4 x i32>, ptr addrspace(3) %plw_c1, align 16
  %wn2 = load <4 x i32>, ptr addrspace(3) %plw_c2, align 16
  %wn3 = load <4 x i32>, ptr addrspace(3) %plw_c3, align 16

  %mask = insertelement <4 x i32> <i32 252645135, i32 252645135, i32 252645135, i32 252645135>, i32 252645135, i32 0
  %sh4  = insertelement <4 x i32> <i32 4, i32 4, i32 4, i32 4>, i32 4, i32 0
  %wl0  = and <4 x i32> %wn0, %mask
  %wl1  = and <4 x i32> %wn1, %mask
  %wl2  = and <4 x i32> %wn2, %mask
  %wl3  = and <4 x i32> %wn3, %mask
  %wh0a = lshr <4 x i32> %wn0, %sh4
  %wh1a = lshr <4 x i32> %wn1, %sh4
  %wh2a = lshr <4 x i32> %wn2, %sh4
  %wh3a = lshr <4 x i32> %wn3, %sh4
  %wh0  = and <4 x i32> %wh0a, %mask
  %wh1  = and <4 x i32> %wh1a, %mask
  %wh2  = and <4 x i32> %wh2a, %mask
  %wh3  = and <4 x i32> %wh3a, %mask

  %koff = shl i64 %b64, 7
  %px0  = getelementptr inbounds i8, ptr addrspace(1) %x0_row, i64 %koff
  %xa0  = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %acc0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 false, <4 x i32> %wl0, <8 x i32> zeroinitializer, i1 false)
  %px1  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 16
  %xa1  = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %acc1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 false, <4 x i32> %wl1, <8 x i32> %acc0, i1 false)
  %px2  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 32
  %xa2  = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %acc2 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa2, i1 false, <4 x i32> %wl2, <8 x i32> %acc1, i1 false)
  %px3  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 48
  %xa3  = load <4 x i32>, ptr addrspace(1) %px3, align 16
  %acc3 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa3, i1 false, <4 x i32> %wl3, <8 x i32> %acc2, i1 false)
  %px4  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 64
  %xa4  = load <4 x i32>, ptr addrspace(1) %px4, align 16
  %acc4 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa4, i1 false, <4 x i32> %wh0, <8 x i32> %acc3, i1 false)
  %px5  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 80
  %xa5  = load <4 x i32>, ptr addrspace(1) %px5, align 16
  %acc5 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa5, i1 false, <4 x i32> %wh1, <8 x i32> %acc4, i1 false)
  %px6  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 96
  %xa6  = load <4 x i32>, ptr addrspace(1) %px6, align 16
  %acc6 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa6, i1 false, <4 x i32> %wh2, <8 x i32> %acc5, i1 false)
  %px7  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 112
  %xa7  = load <4 x i32>, ptr addrspace(1) %px7, align 16
  %acc7 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa7, i1 false, <4 x i32> %wh3, <8 x i32> %acc6, i1 false)

  %r0_0  = add i32 %m0_h, 0
  %v0_0  = icmp ult i32 %r0_0, %B_in
  %c0_0  = select i1 %v0_0, i32 %r0_0, i32 %Mm1
  %c0_06 = zext i32 %c0_0 to i64
  %o0_0a = mul i64 %c0_06, %nblk64
  %o0_0  = add i64 %o0_0a, %b64
  %i0_0  = extractelement <8 x i32> %acc7, i32 0
  %da0_0 = sitofp i32 %i0_0 to float
  %pm0_0 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_0
  %sm0_0 = load float, ptr addrspace(1) %pm0_0, align 4
  %d0_0  = fsub float %da0_0, %sm0_0
  %ps0_0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_0
  %s0_0  = load float, ptr addrspace(1) %ps0_0, align 4
  %sc0_0 = fmul float %wd, %s0_0
  %f0_n  = call float @llvm.fma.f32(float %d0_0, float %sc0_0, float %f0)

  %r0_1  = add i32 %m0_h, 2
  %v0_1  = icmp ult i32 %r0_1, %B_in
  %c0_1  = select i1 %v0_1, i32 %r0_1, i32 %Mm1
  %c0_16 = zext i32 %c0_1 to i64
  %o0_1a = mul i64 %c0_16, %nblk64
  %o0_1  = add i64 %o0_1a, %b64
  %i0_1  = extractelement <8 x i32> %acc7, i32 1
  %da0_1 = sitofp i32 %i0_1 to float
  %pm0_1 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_1
  %sm0_1 = load float, ptr addrspace(1) %pm0_1, align 4
  %d0_1  = fsub float %da0_1, %sm0_1
  %ps0_1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_1
  %s0_1  = load float, ptr addrspace(1) %ps0_1, align 4
  %sc0_1 = fmul float %wd, %s0_1
  %f1_n  = call float @llvm.fma.f32(float %d0_1, float %sc0_1, float %f1)

  %r0_2  = add i32 %m0_h, 4
  %v0_2  = icmp ult i32 %r0_2, %B_in
  %c0_2  = select i1 %v0_2, i32 %r0_2, i32 %Mm1
  %c0_26 = zext i32 %c0_2 to i64
  %o0_2a = mul i64 %c0_26, %nblk64
  %o0_2  = add i64 %o0_2a, %b64
  %i0_2  = extractelement <8 x i32> %acc7, i32 2
  %da0_2 = sitofp i32 %i0_2 to float
  %pm0_2 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_2
  %sm0_2 = load float, ptr addrspace(1) %pm0_2, align 4
  %d0_2  = fsub float %da0_2, %sm0_2
  %ps0_2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_2
  %s0_2  = load float, ptr addrspace(1) %ps0_2, align 4
  %sc0_2 = fmul float %wd, %s0_2
  %f2_n  = call float @llvm.fma.f32(float %d0_2, float %sc0_2, float %f2)

  %r0_3  = add i32 %m0_h, 6
  %v0_3  = icmp ult i32 %r0_3, %B_in
  %c0_3  = select i1 %v0_3, i32 %r0_3, i32 %Mm1
  %c0_36 = zext i32 %c0_3 to i64
  %o0_3a = mul i64 %c0_36, %nblk64
  %o0_3  = add i64 %o0_3a, %b64
  %i0_3  = extractelement <8 x i32> %acc7, i32 3
  %da0_3 = sitofp i32 %i0_3 to float
  %pm0_3 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_3
  %sm0_3 = load float, ptr addrspace(1) %pm0_3, align 4
  %d0_3  = fsub float %da0_3, %sm0_3
  %ps0_3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_3
  %s0_3  = load float, ptr addrspace(1) %ps0_3, align 4
  %sc0_3 = fmul float %wd, %s0_3
  %f3_n  = call float @llvm.fma.f32(float %d0_3, float %sc0_3, float %f3)

  %r0_4  = add i32 %m0_h, 8
  %v0_4  = icmp ult i32 %r0_4, %B_in
  %c0_4  = select i1 %v0_4, i32 %r0_4, i32 %Mm1
  %c0_46 = zext i32 %c0_4 to i64
  %o0_4a = mul i64 %c0_46, %nblk64
  %o0_4  = add i64 %o0_4a, %b64
  %i0_4  = extractelement <8 x i32> %acc7, i32 4
  %da0_4 = sitofp i32 %i0_4 to float
  %pm0_4 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_4
  %sm0_4 = load float, ptr addrspace(1) %pm0_4, align 4
  %d0_4  = fsub float %da0_4, %sm0_4
  %ps0_4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_4
  %s0_4  = load float, ptr addrspace(1) %ps0_4, align 4
  %sc0_4 = fmul float %wd, %s0_4
  %f4_n  = call float @llvm.fma.f32(float %d0_4, float %sc0_4, float %f4)

  %r0_5  = add i32 %m0_h, 10
  %v0_5  = icmp ult i32 %r0_5, %B_in
  %c0_5  = select i1 %v0_5, i32 %r0_5, i32 %Mm1
  %c0_56 = zext i32 %c0_5 to i64
  %o0_5a = mul i64 %c0_56, %nblk64
  %o0_5  = add i64 %o0_5a, %b64
  %i0_5  = extractelement <8 x i32> %acc7, i32 5
  %da0_5 = sitofp i32 %i0_5 to float
  %pm0_5 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_5
  %sm0_5 = load float, ptr addrspace(1) %pm0_5, align 4
  %d0_5  = fsub float %da0_5, %sm0_5
  %ps0_5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_5
  %s0_5  = load float, ptr addrspace(1) %ps0_5, align 4
  %sc0_5 = fmul float %wd, %s0_5
  %f5_n  = call float @llvm.fma.f32(float %d0_5, float %sc0_5, float %f5)

  %r0_6  = add i32 %m0_h, 12
  %v0_6  = icmp ult i32 %r0_6, %B_in
  %c0_6  = select i1 %v0_6, i32 %r0_6, i32 %Mm1
  %c0_66 = zext i32 %c0_6 to i64
  %o0_6a = mul i64 %c0_66, %nblk64
  %o0_6  = add i64 %o0_6a, %b64
  %i0_6  = extractelement <8 x i32> %acc7, i32 6
  %da0_6 = sitofp i32 %i0_6 to float
  %pm0_6 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_6
  %sm0_6 = load float, ptr addrspace(1) %pm0_6, align 4
  %d0_6  = fsub float %da0_6, %sm0_6
  %ps0_6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_6
  %s0_6  = load float, ptr addrspace(1) %ps0_6, align 4
  %sc0_6 = fmul float %wd, %s0_6
  %f6_n  = call float @llvm.fma.f32(float %d0_6, float %sc0_6, float %f6)

  %r0_7  = add i32 %m0_h, 14
  %v0_7  = icmp ult i32 %r0_7, %B_in
  %c0_7  = select i1 %v0_7, i32 %r0_7, i32 %Mm1
  %c0_76 = zext i32 %c0_7 to i64
  %o0_7a = mul i64 %c0_76, %nblk64
  %o0_7  = add i64 %o0_7a, %b64
  %i0_7  = extractelement <8 x i32> %acc7, i32 7
  %da0_7 = sitofp i32 %i0_7 to float
  %pm0_7 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o0_7
  %sm0_7 = load float, ptr addrspace(1) %pm0_7, align 4
  %d0_7  = fsub float %da0_7, %sm0_7
  %ps0_7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o0_7
  %s0_7  = load float, ptr addrspace(1) %ps0_7, align 4
  %sc0_7 = fmul float %wd, %s0_7
  %f7_n  = call float @llvm.fma.f32(float %d0_7, float %sc0_7, float %f7)

  br i1 %has_t1, label %do_t1, label %k_end

do_t1:
  %qx0  = getelementptr inbounds i8, ptr addrspace(1) %x1_row, i64 %koff
  %xb0  = load <4 x i32>, ptr addrspace(1) %qx0, align 16
  %bcc0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb0, i1 false, <4 x i32> %wl0, <8 x i32> zeroinitializer, i1 false)
  %qx1  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 16
  %xb1  = load <4 x i32>, ptr addrspace(1) %qx1, align 16
  %bcc1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb1, i1 false, <4 x i32> %wl1, <8 x i32> %bcc0, i1 false)
  %qx2  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 32
  %xb2  = load <4 x i32>, ptr addrspace(1) %qx2, align 16
  %bcc2 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb2, i1 false, <4 x i32> %wl2, <8 x i32> %bcc1, i1 false)
  %qx3  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 48
  %xb3  = load <4 x i32>, ptr addrspace(1) %qx3, align 16
  %bcc3 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb3, i1 false, <4 x i32> %wl3, <8 x i32> %bcc2, i1 false)
  %qx4  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 64
  %xb4  = load <4 x i32>, ptr addrspace(1) %qx4, align 16
  %bcc4 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb4, i1 false, <4 x i32> %wh0, <8 x i32> %bcc3, i1 false)
  %qx5  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 80
  %xb5  = load <4 x i32>, ptr addrspace(1) %qx5, align 16
  %bcc5 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb5, i1 false, <4 x i32> %wh1, <8 x i32> %bcc4, i1 false)
  %qx6  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 96
  %xb6  = load <4 x i32>, ptr addrspace(1) %qx6, align 16
  %bcc6 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb6, i1 false, <4 x i32> %wh2, <8 x i32> %bcc5, i1 false)
  %qx7  = getelementptr inbounds i8, ptr addrspace(1) %qx0, i64 112
  %xb7  = load <4 x i32>, ptr addrspace(1) %qx7, align 16
  %bcc7 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xb7, i1 false, <4 x i32> %wh3, <8 x i32> %bcc6, i1 false)

  %r1_0  = add i32 %m1_h, 0
  %v1_0  = icmp ult i32 %r1_0, %B_in
  %c1_0  = select i1 %v1_0, i32 %r1_0, i32 %Mm1
  %c1_06 = zext i32 %c1_0 to i64
  %o1_0a = mul i64 %c1_06, %nblk64
  %o1_0  = add i64 %o1_0a, %b64
  %i1_0  = extractelement <8 x i32> %bcc7, i32 0
  %da1_0 = sitofp i32 %i1_0 to float
  %pm1_0 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_0
  %sm1_0 = load float, ptr addrspace(1) %pm1_0, align 4
  %d1_0  = fsub float %da1_0, %sm1_0
  %ps1_0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_0
  %s1_0  = load float, ptr addrspace(1) %ps1_0, align 4
  %sc1_0 = fmul float %wd, %s1_0
  %g0_n  = call float @llvm.fma.f32(float %d1_0, float %sc1_0, float %g0)

  %r1_1  = add i32 %m1_h, 2
  %v1_1  = icmp ult i32 %r1_1, %B_in
  %c1_1  = select i1 %v1_1, i32 %r1_1, i32 %Mm1
  %c1_16 = zext i32 %c1_1 to i64
  %o1_1a = mul i64 %c1_16, %nblk64
  %o1_1  = add i64 %o1_1a, %b64
  %i1_1  = extractelement <8 x i32> %bcc7, i32 1
  %da1_1 = sitofp i32 %i1_1 to float
  %pm1_1 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_1
  %sm1_1 = load float, ptr addrspace(1) %pm1_1, align 4
  %d1_1  = fsub float %da1_1, %sm1_1
  %ps1_1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_1
  %s1_1  = load float, ptr addrspace(1) %ps1_1, align 4
  %sc1_1 = fmul float %wd, %s1_1
  %g1_n  = call float @llvm.fma.f32(float %d1_1, float %sc1_1, float %g1)

  %r1_2  = add i32 %m1_h, 4
  %v1_2  = icmp ult i32 %r1_2, %B_in
  %c1_2  = select i1 %v1_2, i32 %r1_2, i32 %Mm1
  %c1_26 = zext i32 %c1_2 to i64
  %o1_2a = mul i64 %c1_26, %nblk64
  %o1_2  = add i64 %o1_2a, %b64
  %i1_2  = extractelement <8 x i32> %bcc7, i32 2
  %da1_2 = sitofp i32 %i1_2 to float
  %pm1_2 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_2
  %sm1_2 = load float, ptr addrspace(1) %pm1_2, align 4
  %d1_2  = fsub float %da1_2, %sm1_2
  %ps1_2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_2
  %s1_2  = load float, ptr addrspace(1) %ps1_2, align 4
  %sc1_2 = fmul float %wd, %s1_2
  %g2_n  = call float @llvm.fma.f32(float %d1_2, float %sc1_2, float %g2)

  %r1_3  = add i32 %m1_h, 6
  %v1_3  = icmp ult i32 %r1_3, %B_in
  %c1_3  = select i1 %v1_3, i32 %r1_3, i32 %Mm1
  %c1_36 = zext i32 %c1_3 to i64
  %o1_3a = mul i64 %c1_36, %nblk64
  %o1_3  = add i64 %o1_3a, %b64
  %i1_3  = extractelement <8 x i32> %bcc7, i32 3
  %da1_3 = sitofp i32 %i1_3 to float
  %pm1_3 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_3
  %sm1_3 = load float, ptr addrspace(1) %pm1_3, align 4
  %d1_3  = fsub float %da1_3, %sm1_3
  %ps1_3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_3
  %s1_3  = load float, ptr addrspace(1) %ps1_3, align 4
  %sc1_3 = fmul float %wd, %s1_3
  %g3_n  = call float @llvm.fma.f32(float %d1_3, float %sc1_3, float %g3)

  %r1_4  = add i32 %m1_h, 8
  %v1_4  = icmp ult i32 %r1_4, %B_in
  %c1_4  = select i1 %v1_4, i32 %r1_4, i32 %Mm1
  %c1_46 = zext i32 %c1_4 to i64
  %o1_4a = mul i64 %c1_46, %nblk64
  %o1_4  = add i64 %o1_4a, %b64
  %i1_4  = extractelement <8 x i32> %bcc7, i32 4
  %da1_4 = sitofp i32 %i1_4 to float
  %pm1_4 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_4
  %sm1_4 = load float, ptr addrspace(1) %pm1_4, align 4
  %d1_4  = fsub float %da1_4, %sm1_4
  %ps1_4 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_4
  %s1_4  = load float, ptr addrspace(1) %ps1_4, align 4
  %sc1_4 = fmul float %wd, %s1_4
  %g4_n  = call float @llvm.fma.f32(float %d1_4, float %sc1_4, float %g4)

  %r1_5  = add i32 %m1_h, 10
  %v1_5  = icmp ult i32 %r1_5, %B_in
  %c1_5  = select i1 %v1_5, i32 %r1_5, i32 %Mm1
  %c1_56 = zext i32 %c1_5 to i64
  %o1_5a = mul i64 %c1_56, %nblk64
  %o1_5  = add i64 %o1_5a, %b64
  %i1_5  = extractelement <8 x i32> %bcc7, i32 5
  %da1_5 = sitofp i32 %i1_5 to float
  %pm1_5 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_5
  %sm1_5 = load float, ptr addrspace(1) %pm1_5, align 4
  %d1_5  = fsub float %da1_5, %sm1_5
  %ps1_5 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_5
  %s1_5  = load float, ptr addrspace(1) %ps1_5, align 4
  %sc1_5 = fmul float %wd, %s1_5
  %g5_n  = call float @llvm.fma.f32(float %d1_5, float %sc1_5, float %g5)

  %r1_6  = add i32 %m1_h, 12
  %v1_6  = icmp ult i32 %r1_6, %B_in
  %c1_6  = select i1 %v1_6, i32 %r1_6, i32 %Mm1
  %c1_66 = zext i32 %c1_6 to i64
  %o1_6a = mul i64 %c1_66, %nblk64
  %o1_6  = add i64 %o1_6a, %b64
  %i1_6  = extractelement <8 x i32> %bcc7, i32 6
  %da1_6 = sitofp i32 %i1_6 to float
  %pm1_6 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_6
  %sm1_6 = load float, ptr addrspace(1) %pm1_6, align 4
  %d1_6  = fsub float %da1_6, %sm1_6
  %ps1_6 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_6
  %s1_6  = load float, ptr addrspace(1) %ps1_6, align 4
  %sc1_6 = fmul float %wd, %s1_6
  %g6_n  = call float @llvm.fma.f32(float %d1_6, float %sc1_6, float %g6)

  %r1_7  = add i32 %m1_h, 14
  %v1_7  = icmp ult i32 %r1_7, %B_in
  %c1_7  = select i1 %v1_7, i32 %r1_7, i32 %Mm1
  %c1_76 = zext i32 %c1_7 to i64
  %o1_7a = mul i64 %c1_76, %nblk64
  %o1_7  = add i64 %o1_7a, %b64
  %i1_7  = extractelement <8 x i32> %bcc7, i32 7
  %da1_7 = sitofp i32 %i1_7 to float
  %pm1_7 = getelementptr inbounds float, ptr addrspace(1) %x_sum8, i64 %o1_7
  %sm1_7 = load float, ptr addrspace(1) %pm1_7, align 4
  %d1_7  = fsub float %da1_7, %sm1_7
  %ps1_7 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %o1_7
  %s1_7  = load float, ptr addrspace(1) %ps1_7, align 4
  %sc1_7 = fmul float %wd, %s1_7
  %g7_n  = call float @llvm.fma.f32(float %d1_7, float %sc1_7, float %g7)

  br label %k_end

k_end:
  %f0_e = phi float [ %f0, %ld_sync ], [ %f0_n, %do_t0 ], [ %f0_n, %do_t1 ]
  %f1_e = phi float [ %f1, %ld_sync ], [ %f1_n, %do_t0 ], [ %f1_n, %do_t1 ]
  %f2_e = phi float [ %f2, %ld_sync ], [ %f2_n, %do_t0 ], [ %f2_n, %do_t1 ]
  %f3_e = phi float [ %f3, %ld_sync ], [ %f3_n, %do_t0 ], [ %f3_n, %do_t1 ]
  %f4_e = phi float [ %f4, %ld_sync ], [ %f4_n, %do_t0 ], [ %f4_n, %do_t1 ]
  %f5_e = phi float [ %f5, %ld_sync ], [ %f5_n, %do_t0 ], [ %f5_n, %do_t1 ]
  %f6_e = phi float [ %f6, %ld_sync ], [ %f6_n, %do_t0 ], [ %f6_n, %do_t1 ]
  %f7_e = phi float [ %f7, %ld_sync ], [ %f7_n, %do_t0 ], [ %f7_n, %do_t1 ]
  %g0_e = phi float [ %g0, %ld_sync ], [ %g0,   %do_t0 ], [ %g0_n, %do_t1 ]
  %g1_e = phi float [ %g1, %ld_sync ], [ %g1,   %do_t0 ], [ %g1_n, %do_t1 ]
  %g2_e = phi float [ %g2, %ld_sync ], [ %g2,   %do_t0 ], [ %g2_n, %do_t1 ]
  %g3_e = phi float [ %g3, %ld_sync ], [ %g3,   %do_t0 ], [ %g3_n, %do_t1 ]
  %g4_e = phi float [ %g4, %ld_sync ], [ %g4,   %do_t0 ], [ %g4_n, %do_t1 ]
  %g5_e = phi float [ %g5, %ld_sync ], [ %g5,   %do_t0 ], [ %g5_n, %do_t1 ]
  %g6_e = phi float [ %g6, %ld_sync ], [ %g6,   %do_t0 ], [ %g6_n, %do_t1 ]
  %g7_e = phi float [ %g7, %ld_sync ], [ %g7,   %do_t0 ], [ %g7_n, %do_t1 ]
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %b_n = add i32 %b, 1
  br label %k_loop

store_out:
  %do_add = icmp ne i32 %add_flag, 0
  %ok_st0 = and i1 %n_ok, %has_t0
  br i1 %ok_st0, label %w0, label %exit

w0:
  %wr0_0 = add i32 %m0_h, 0
  %wv0_0 = icmp ult i32 %wr0_0, %B_in
  br i1 %wv0_0, label %w0s, label %w1
w0s:
  %wr0_06 = zext i32 %wr0_0 to i64
  %ym0_0  = mul i64 %wr0_06, %N64
  %yo0_0  = add i64 %ym0_0, %n_c64
  %py0_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_0
  %ov0_0  = load float, ptr addrspace(1) %py0_0, align 4
  %av0_0  = fadd float %ov0_0, %f0
  %fv0_0  = select i1 %do_add, float %av0_0, float %f0
  store float %fv0_0, ptr addrspace(1) %py0_0, align 4
  br label %w1

w1:
  %wr0_1 = add i32 %m0_h, 2
  %wv0_1 = icmp ult i32 %wr0_1, %B_in
  br i1 %wv0_1, label %w1s, label %w2
w1s:
  %wr0_16 = zext i32 %wr0_1 to i64
  %ym0_1  = mul i64 %wr0_16, %N64
  %yo0_1  = add i64 %ym0_1, %n_c64
  %py0_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_1
  %ov0_1  = load float, ptr addrspace(1) %py0_1, align 4
  %av0_1  = fadd float %ov0_1, %f1
  %fv0_1  = select i1 %do_add, float %av0_1, float %f1
  store float %fv0_1, ptr addrspace(1) %py0_1, align 4
  br label %w2

w2:
  %wr0_2 = add i32 %m0_h, 4
  %wv0_2 = icmp ult i32 %wr0_2, %B_in
  br i1 %wv0_2, label %w2s, label %w3
w2s:
  %wr0_26 = zext i32 %wr0_2 to i64
  %ym0_2  = mul i64 %wr0_26, %N64
  %yo0_2  = add i64 %ym0_2, %n_c64
  %py0_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_2
  %ov0_2  = load float, ptr addrspace(1) %py0_2, align 4
  %av0_2  = fadd float %ov0_2, %f2
  %fv0_2  = select i1 %do_add, float %av0_2, float %f2
  store float %fv0_2, ptr addrspace(1) %py0_2, align 4
  br label %w3

w3:
  %wr0_3 = add i32 %m0_h, 6
  %wv0_3 = icmp ult i32 %wr0_3, %B_in
  br i1 %wv0_3, label %w3s, label %w4
w3s:
  %wr0_36 = zext i32 %wr0_3 to i64
  %ym0_3  = mul i64 %wr0_36, %N64
  %yo0_3  = add i64 %ym0_3, %n_c64
  %py0_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_3
  %ov0_3  = load float, ptr addrspace(1) %py0_3, align 4
  %av0_3  = fadd float %ov0_3, %f3
  %fv0_3  = select i1 %do_add, float %av0_3, float %f3
  store float %fv0_3, ptr addrspace(1) %py0_3, align 4
  br label %w4

w4:
  %wr0_4 = add i32 %m0_h, 8
  %wv0_4 = icmp ult i32 %wr0_4, %B_in
  br i1 %wv0_4, label %w4s, label %w5
w4s:
  %wr0_46 = zext i32 %wr0_4 to i64
  %ym0_4  = mul i64 %wr0_46, %N64
  %yo0_4  = add i64 %ym0_4, %n_c64
  %py0_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_4
  %ov0_4  = load float, ptr addrspace(1) %py0_4, align 4
  %av0_4  = fadd float %ov0_4, %f4
  %fv0_4  = select i1 %do_add, float %av0_4, float %f4
  store float %fv0_4, ptr addrspace(1) %py0_4, align 4
  br label %w5

w5:
  %wr0_5 = add i32 %m0_h, 10
  %wv0_5 = icmp ult i32 %wr0_5, %B_in
  br i1 %wv0_5, label %w5s, label %w6
w5s:
  %wr0_56 = zext i32 %wr0_5 to i64
  %ym0_5  = mul i64 %wr0_56, %N64
  %yo0_5  = add i64 %ym0_5, %n_c64
  %py0_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_5
  %ov0_5  = load float, ptr addrspace(1) %py0_5, align 4
  %av0_5  = fadd float %ov0_5, %f5
  %fv0_5  = select i1 %do_add, float %av0_5, float %f5
  store float %fv0_5, ptr addrspace(1) %py0_5, align 4
  br label %w6

w6:
  %wr0_6 = add i32 %m0_h, 12
  %wv0_6 = icmp ult i32 %wr0_6, %B_in
  br i1 %wv0_6, label %w6s, label %w7
w6s:
  %wr0_66 = zext i32 %wr0_6 to i64
  %ym0_6  = mul i64 %wr0_66, %N64
  %yo0_6  = add i64 %ym0_6, %n_c64
  %py0_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_6
  %ov0_6  = load float, ptr addrspace(1) %py0_6, align 4
  %av0_6  = fadd float %ov0_6, %f6
  %fv0_6  = select i1 %do_add, float %av0_6, float %f6
  store float %fv0_6, ptr addrspace(1) %py0_6, align 4
  br label %w7

w7:
  %wr0_7 = add i32 %m0_h, 14
  %wv0_7 = icmp ult i32 %wr0_7, %B_in
  br i1 %wv0_7, label %w7s, label %chk_st1
w7s:
  %wr0_76 = zext i32 %wr0_7 to i64
  %ym0_7  = mul i64 %wr0_76, %N64
  %yo0_7  = add i64 %ym0_7, %n_c64
  %py0_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo0_7
  %ov0_7  = load float, ptr addrspace(1) %py0_7, align 4
  %av0_7  = fadd float %ov0_7, %f7
  %fv0_7  = select i1 %do_add, float %av0_7, float %f7
  store float %fv0_7, ptr addrspace(1) %py0_7, align 4
  br label %chk_st1

chk_st1:
  br i1 %has_t1, label %u0, label %exit

u0:
  %wr1_0 = add i32 %m1_h, 0
  %wv1_0 = icmp ult i32 %wr1_0, %B_in
  br i1 %wv1_0, label %u0s, label %u1
u0s:
  %wr1_06 = zext i32 %wr1_0 to i64
  %ym1_0  = mul i64 %wr1_06, %N64
  %yo1_0  = add i64 %ym1_0, %n_c64
  %py1_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_0
  %ov1_0  = load float, ptr addrspace(1) %py1_0, align 4
  %av1_0  = fadd float %ov1_0, %g0
  %fv1_0  = select i1 %do_add, float %av1_0, float %g0
  store float %fv1_0, ptr addrspace(1) %py1_0, align 4
  br label %u1

u1:
  %wr1_1 = add i32 %m1_h, 2
  %wv1_1 = icmp ult i32 %wr1_1, %B_in
  br i1 %wv1_1, label %u1s, label %u2
u1s:
  %wr1_16 = zext i32 %wr1_1 to i64
  %ym1_1  = mul i64 %wr1_16, %N64
  %yo1_1  = add i64 %ym1_1, %n_c64
  %py1_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_1
  %ov1_1  = load float, ptr addrspace(1) %py1_1, align 4
  %av1_1  = fadd float %ov1_1, %g1
  %fv1_1  = select i1 %do_add, float %av1_1, float %g1
  store float %fv1_1, ptr addrspace(1) %py1_1, align 4
  br label %u2

u2:
  %wr1_2 = add i32 %m1_h, 4
  %wv1_2 = icmp ult i32 %wr1_2, %B_in
  br i1 %wv1_2, label %u2s, label %u3
u2s:
  %wr1_26 = zext i32 %wr1_2 to i64
  %ym1_2  = mul i64 %wr1_26, %N64
  %yo1_2  = add i64 %ym1_2, %n_c64
  %py1_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_2
  %ov1_2  = load float, ptr addrspace(1) %py1_2, align 4
  %av1_2  = fadd float %ov1_2, %g2
  %fv1_2  = select i1 %do_add, float %av1_2, float %g2
  store float %fv1_2, ptr addrspace(1) %py1_2, align 4
  br label %u3

u3:
  %wr1_3 = add i32 %m1_h, 6
  %wv1_3 = icmp ult i32 %wr1_3, %B_in
  br i1 %wv1_3, label %u3s, label %u4
u3s:
  %wr1_36 = zext i32 %wr1_3 to i64
  %ym1_3  = mul i64 %wr1_36, %N64
  %yo1_3  = add i64 %ym1_3, %n_c64
  %py1_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_3
  %ov1_3  = load float, ptr addrspace(1) %py1_3, align 4
  %av1_3  = fadd float %ov1_3, %g3
  %fv1_3  = select i1 %do_add, float %av1_3, float %g3
  store float %fv1_3, ptr addrspace(1) %py1_3, align 4
  br label %u4

u4:
  %wr1_4 = add i32 %m1_h, 8
  %wv1_4 = icmp ult i32 %wr1_4, %B_in
  br i1 %wv1_4, label %u4s, label %u5
u4s:
  %wr1_46 = zext i32 %wr1_4 to i64
  %ym1_4  = mul i64 %wr1_46, %N64
  %yo1_4  = add i64 %ym1_4, %n_c64
  %py1_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_4
  %ov1_4  = load float, ptr addrspace(1) %py1_4, align 4
  %av1_4  = fadd float %ov1_4, %g4
  %fv1_4  = select i1 %do_add, float %av1_4, float %g4
  store float %fv1_4, ptr addrspace(1) %py1_4, align 4
  br label %u5

u5:
  %wr1_5 = add i32 %m1_h, 10
  %wv1_5 = icmp ult i32 %wr1_5, %B_in
  br i1 %wv1_5, label %u5s, label %u6
u5s:
  %wr1_56 = zext i32 %wr1_5 to i64
  %ym1_5  = mul i64 %wr1_56, %N64
  %yo1_5  = add i64 %ym1_5, %n_c64
  %py1_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_5
  %ov1_5  = load float, ptr addrspace(1) %py1_5, align 4
  %av1_5  = fadd float %ov1_5, %g5
  %fv1_5  = select i1 %do_add, float %av1_5, float %g5
  store float %fv1_5, ptr addrspace(1) %py1_5, align 4
  br label %u6

u6:
  %wr1_6 = add i32 %m1_h, 12
  %wv1_6 = icmp ult i32 %wr1_6, %B_in
  br i1 %wv1_6, label %u6s, label %u7
u6s:
  %wr1_66 = zext i32 %wr1_6 to i64
  %ym1_6  = mul i64 %wr1_66, %N64
  %yo1_6  = add i64 %ym1_6, %n_c64
  %py1_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_6
  %ov1_6  = load float, ptr addrspace(1) %py1_6, align 4
  %av1_6  = fadd float %ov1_6, %g6
  %fv1_6  = select i1 %do_add, float %av1_6, float %g6
  store float %fv1_6, ptr addrspace(1) %py1_6, align 4
  br label %u7

u7:
  %wr1_7 = add i32 %m1_h, 14
  %wv1_7 = icmp ult i32 %wr1_7, %B_in
  br i1 %wv1_7, label %u7s, label %exit
u7s:
  %wr1_76 = zext i32 %wr1_7 to i64
  %ym1_7  = mul i64 %wr1_76, %N64
  %yo1_7  = add i64 %ym1_7, %n_c64
  %py1_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yo1_7
  %ov1_7  = load float, ptr addrspace(1) %py1_7, align 4
  %av1_7  = fadd float %ov1_7, %g7
  %fv1_7  = select i1 %do_add, float %av1_7, float %g7
  store float %fv1_7, ptr addrspace(1) %py1_7, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T6. nano_moe_reduce_10_w32 — Deterministic atomic-free sum of lat_tmp[B, 10, 768] -> lat_acc[B, 768]
;     Grid: ((B * 768 + 127) / 128) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_reduce_10_w32(
    ptr addrspace(1) noalias readonly %lat_tmp,
    ptr addrspace(1) noalias writeonly %lat_acc,
    i32 %B) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g0  = shl i32 %gid, 7
  %idx = add i32 %g0, %tid
  %tot = mul i32 %B, 768
  %ok  = icmp ult i32 %idx, %tot
  br i1 %ok, label %work, label %exit

work:
  %b   = udiv i32 %idx, 768
  %d   = urem i32 %idx, 768
  %b64 = zext i32 %b to i64
  %d64 = zext i32 %d to i64
  %base = mul i64 %b64, 7680 ; b * 10 * 768
  %o0  = add i64 %base, %d64
  br label %loop

loop:
  %k   = phi i32   [ 0, %work ],   [ %kn, %loop ]
  %sum = phi float [ 0.0, %work ], [ %sn, %loop ]
  %k64 = zext i32 %k to i64
  %ko  = mul i64 %k64, 768
  %off = add i64 %o0, %ko
  %p   = getelementptr inbounds float, ptr addrspace(1) %lat_tmp, i64 %off
  %v   = load float, ptr addrspace(1) %p, align 4
  %sn  = fadd float %sum, %v
  %kn  = add i32 %k, 1
  %mc  = icmp ult i32 %kn, 10
  br i1 %mc, label %loop, label %st

st:
  %i64 = zext i32 %idx to i64
  %po  = getelementptr inbounds float, ptr addrspace(1) %lat_acc, i64 %i64
  store float %sn, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T7. nano_copy_f32_w32 — Fast GPU vector copy (used for 0.1 ms GDP snapshot rollback!)
;     Grid: ((N + 255) / 256) * 256, WG: 256
; ============================================================================
define amdgpu_kernel void @nano_copy_f32_w32(
    ptr addrspace(1) noalias writeonly %dst,
    ptr addrspace(1) noalias readonly %src,
    i32 %N) #4 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g0  = shl i32 %gid, 8
  %i   = add i32 %g0, %tid
  %ok  = icmp ult i32 %i, %N
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %i to i64
  %ps  = getelementptr inbounds float, ptr addrspace(1) %src, i64 %i64
  %pd  = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %i64
  %v   = load float, ptr addrspace(1) %ps, align 4
  store float %v, ptr addrspace(1) %pd, align 4
  br label %exit

exit:
  ret void
}

declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1, <4 x i32>, i1, <4 x i32>, <8 x i32>, i1) #2

; ============================================================================
; T8. nano_gemv_i4r128_b1_w32 — Dedicated Low-VGPR B=1 I4R128 GEMV (Max Occupancy!)
;     4 rows/WG, 4 lanes/128-elem block = 512B/wave coalesced 128-bit loads!
;     Grid: ((M + 3) / 4) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_gemv_i4r128_b1_w32(
    ptr addrspace(1) noalias readonly %w_nib,
    ptr addrspace(1) noalias readonly %w_sc,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %x_sum8,
    ptr addrspace(1) noalias %y,
    i32 %M,
    i32 %K,
    i32 %add_flag) #3 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %in_m = icmp ult i32 %row, %M
  br i1 %in_m, label %prep, label %exit

prep:
  %nblk    = lshr i32 %K, 7
  %nblk64  = zext i32 %nblk to i64
  %row64   = zext i32 %row to i64
  %K64     = zext i32 %K to i64
  %hK64    = lshr i64 %K64, 1
  %wn_off  = mul i64 %row64, %hK64
  %ws_off  = mul i64 %row64, %nblk64
  %wn_row  = getelementptr inbounds i8,   ptr addrspace(1) %w_nib, i64 %wn_off
  %ws_row  = getelementptr inbounds half, ptr addrspace(1) %w_sc,  i64 %ws_off
  %sub_blk = lshr i32 %lane, 2
  %sub_ln  = and i32 %lane, 3
  %sub_o16 = shl i32 %sub_ln, 4
  %sub_o64 = zext i32 %sub_o16 to i64
  %is_sub0 = icmp eq i32 %sub_ln, 0
  br label %loop

loop:
  %bk  = phi i32   [ %sub_blk, %prep ], [ %bk_n, %body ]
  %acc = phi float [ 0.0, %prep ],      [ %acc_n, %body ]
  %cm  = icmp ult i32 %bk, %nblk
  br i1 %cm, label %body, label %red

body:
  %bk64 = zext i32 %bk to i64
  %no0  = shl i64 %bk64, 6
  %no   = add i64 %no0, %sub_o64
  %pn   = getelementptr inbounds i8, ptr addrspace(1) %wn_row, i64 %no
  %w16  = load <4 x i32>, ptr addrspace(1) %pn, align 16
  %ps   = getelementptr inbounds half, ptr addrspace(1) %ws_row, i64 %bk64
  %dh   = load half, ptr addrspace(1) %ps, align 2
  %wd   = fpext half %dh to float
  %w0   = extractelement <4 x i32> %w16, i32 0
  %w1   = extractelement <4 x i32> %w16, i32 1
  %w2   = extractelement <4 x i32> %w16, i32 2
  %w3   = extractelement <4 x i32> %w16, i32 3
  %wl0  = and i32 %w0, 252645135
  %wl1  = and i32 %w1, 252645135
  %wl2  = and i32 %w2, 252645135
  %wl3  = and i32 %w3, 252645135
  %wh0a = lshr i32 %w0, 4
  %wh1a = lshr i32 %w1, 4
  %wh2a = lshr i32 %w2, 4
  %wh3a = lshr i32 %w3, 4
  %wh0  = and i32 %wh0a, 252645135
  %wh1  = and i32 %wh1a, 252645135
  %wh2  = and i32 %wh2a, 252645135
  %wh3  = and i32 %wh3a, 252645135
  %k0   = shl i64 %bk64, 7
  %klo  = add i64 %k0, %sub_o64
  %acc_n = call float @i4_sdot4_one(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3,
                                    i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3,
                                    float %wd, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, ptr addrspace(1) %x_sum8,
                                    i64 %klo, i64 %bk64, i1 %is_sub0, float %acc)
  %bk_n = add i32 %bk, 8
  br label %loop

red:
  %tot = call float @w32_sum(float %acc)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  %ov  = load float, ptr addrspace(1) %py, align 4
  %av  = fadd float %ov, %tot
  %fv  = select i1 %da, float %av, float %tot
  store float %fv, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}



; ============================================================================
; MXFP4 Exact 2*E2M1 -> int8 4-at-a-time v_perm_b32 Unpacker + sdot4/WMMA Suite
; 2 * {0, 0.5, 1, 1.5, 2, 3, 4, 6} = {0, 1, 2, 3, 4, 6, 8, 12} (EXACT int8!)
; ============================================================================
@grp_cnt = internal addrspace(3) global [512 x i32] undef, align 4
@grp_off = internal addrspace(3) global [512 x i32] undef, align 4

define internal i32 @mxfp4_unpack4_i8(i32 %nib4) alwaysinline {
  %mag = and i32 %nib4, 117901063          ; 0x07070707
  %pos = call i32 @llvm.amdgcn.perm(i32 201852420, i32 50462976, i32 %mag)
  %neg = call i32 @llvm.amdgcn.perm(i32 -185009412, i32 -33620224, i32 %mag)
  %s8  = and i32 %nib4, 134744072          ; 0x08080808
  %s1  = lshr i32 %s8, 3
  %msk = mul i32 %s1, 255                  ; carry-free per-byte 0xFF / 0x00 mask
  %nmk = xor i32 %msk, -1
  %an  = and i32 %neg, %msk
  %ap  = and i32 %pos, %nmk
  %res = or i32 %an, %ap
  ret i32 %res
}

define internal float @mxfp4_sdot4_one(
    i32 %wlo, i32 %whi, float %dh,
    ptr addrspace(1) %xi_row, ptr addrspace(1) %xs_row,
    i64 %klo, i64 %bi64, float %acc) alwaysinline {
  %pxl = getelementptr inbounds i8, ptr addrspace(1) %xi_row, i64 %klo
  %pxh = getelementptr inbounds i8, ptr addrspace(1) %pxl, i64 16
  %xl  = load i32, ptr addrspace(1) %pxl, align 4
  %xh  = load i32, ptr addrspace(1) %pxh, align 4
  %d0  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wlo, i1 true, i32 %xl, i32 0,   i1 false)
  %d1  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %whi, i1 true, i32 %xh, i32 %d0, i1 false)
  %df  = sitofp i32 %d1 to float
  %ps  = getelementptr inbounds float, ptr addrspace(1) %xs_row, i64 %bi64
  %xs  = load float, ptr addrspace(1) %ps, align 4
  %sc  = fmul float %dh, %xs
  %r   = call float @llvm.fma.f32(float %df, float %sc, float %acc)
  ret float %r
}

; ============================================================================
; T9. nano_moe_group_gpu_w32 — 1-WG 256-Thread On-GPU Expert Grouping (~2 us, ZERO CPU sync!)
;     Builds plan_eids[u], plan_off[u], plan_cnt[u], plan_bks[B*10], plan_meta[0]=n_uniq!
;     Grid: 256, WG: 256
; ============================================================================
define amdgpu_kernel void @nano_moe_group_gpu_w32(
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias writeonly %plan_eids,
    ptr addrspace(1) noalias writeonly %plan_off,
    ptr addrspace(1) noalias writeonly %plan_cnt,
    ptr addrspace(1) noalias writeonly %plan_bks,
    ptr addrspace(1) noalias writeonly %plan_meta,
    i32 %B) #4 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %t0  = zext i32 %tid to i64
  %t1  = add i64 %t0, 256
  %pc0 = getelementptr inbounds [512 x i32], ptr addrspace(3) @grp_cnt, i64 0, i64 %t0
  %pc1 = getelementptr inbounds [512 x i32], ptr addrspace(3) @grp_cnt, i64 0, i64 %t1
  store i32 0, ptr addrspace(3) %pc0, align 4
  store i32 0, ptr addrspace(3) %pc1, align 4
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)

  %tot = mul i32 %B, 10
  br label %cnt_loop

cnt_loop:
  %bk = phi i32 [ %tid, %entry ], [ %bk_n, %cnt_body ]
  %ok = icmp ult i32 %bk, %tot
  br i1 %ok, label %cnt_body, label %cnt_done

cnt_body:
  %bk64 = zext i32 %bk to i64
  %pe   = getelementptr inbounds i32, ptr addrspace(1) %eids, i64 %bk64
  %er   = load i32, ptr addrspace(1) %pe, align 4
  %eok  = icmp ult i32 %er, 512
  %eid  = select i1 %eok, i32 %er, i32 0
  %e64  = zext i32 %eid to i64
  %plc  = getelementptr inbounds [512 x i32], ptr addrspace(3) @grp_cnt, i64 0, i64 %e64
  %oldc = atomicrmw add ptr addrspace(3) %plc, i32 1 monotonic
  %bk_n = add i32 %bk, 256
  br label %cnt_loop

cnt_done:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %scan_loop, label %scan_wait

scan_loop:
  %e   = phi i32 [ 0, %cnt_done ], [ %e_n, %scan_next ]
  %u   = phi i32 [ 0, %cnt_done ], [ %u_n, %scan_next ]
  %off = phi i32 [ 0, %cnt_done ], [ %off_n, %scan_next ]
  %em  = icmp ult i32 %e, 512
  br i1 %em, label %scan_body, label %scan_end

scan_body:
  %es64 = zext i32 %e to i64
  %pce  = getelementptr inbounds [512 x i32], ptr addrspace(3) @grp_cnt, i64 0, i64 %es64
  %cv   = load i32, ptr addrspace(3) %pce, align 4
  %nz   = icmp ne i32 %cv, 0
  br i1 %nz, label %scan_emit, label %scan_next

scan_emit:
  %u64  = zext i32 %u to i64
  %ppe  = getelementptr inbounds i32, ptr addrspace(1) %plan_eids, i64 %u64
  %ppo  = getelementptr inbounds i32, ptr addrspace(1) %plan_off,  i64 %u64
  %ppc  = getelementptr inbounds i32, ptr addrspace(1) %plan_cnt,  i64 %u64
  store i32 %e,   ptr addrspace(1) %ppe, align 4
  store i32 %off, ptr addrspace(1) %ppo, align 4
  store i32 %cv,  ptr addrspace(1) %ppc, align 4
  %plo  = getelementptr inbounds [512 x i32], ptr addrspace(3) @grp_off, i64 0, i64 %es64
  store i32 %off, ptr addrspace(3) %plo, align 4
  %u1   = add i32 %u, 1
  %off1 = add i32 %off, %cv
  br label %scan_next

scan_next:
  %u_n   = phi i32 [ %u, %scan_body ],   [ %u1, %scan_emit ]
  %off_n = phi i32 [ %off, %scan_body ], [ %off1, %scan_emit ]
  %e_n   = add i32 %e, 1
  br label %scan_loop

scan_end:
  store i32 %u, ptr addrspace(1) %plan_meta, align 4
  br label %scan_wait

scan_wait:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br label %scat_loop

scat_loop:
  %sbk = phi i32 [ %tid, %scan_wait ], [ %sbk_n, %scat_body ]
  %sok = icmp ult i32 %sbk, %tot
  br i1 %sok, label %scat_body, label %exit

scat_body:
  %sb64 = zext i32 %sbk to i64
  %pse  = getelementptr inbounds i32, ptr addrspace(1) %eids, i64 %sb64
  %ser  = load i32, ptr addrspace(1) %pse, align 4
  %seok = icmp ult i32 %ser, 512
  %seid = select i1 %seok, i32 %ser, i32 0
  %se64 = zext i32 %seid to i64
  %plof = getelementptr inbounds [512 x i32], ptr addrspace(3) @grp_off, i64 0, i64 %se64
  %slot = atomicrmw add ptr addrspace(3) %plof, i32 1 monotonic
  %sl64 = zext i32 %slot to i64
  %ppb  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %sl64
  store i32 %sbk, ptr addrspace(1) %ppb, align 4
  %sbk_n = add i32 %sbk, 256
  br label %scat_loop

exit:
  ret void
}

; ============================================================================
; T10. nano_moe_mxfp4_sdot4_b1_up_w32 — B=1 128B-Coalesced sdot4 MXFP4 up_exps + softcap_relu_sqr!
;      Grid: (10 * 1024) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_sdot4_b1_up_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias writeonly %moe_h) #3 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %rg    = and i32 %gid, 1023
  %ks    = lshr i32 %gid, 10
  %ok    = icmp ult i32 %ks, 10
  br i1 %ok, label %prep, label %exit

prep:
  %row0  = shl i32 %rg, 2
  %row   = add i32 %row0, %wave
  %ks64  = zext i32 %ks to i64
  %row64 = zext i32 %row to i64
  %peid  = getelementptr inbounds i32, ptr addrspace(1) %eids, i64 %ks64
  %eid   = load i32, ptr addrspace(1) %peid, align 4
  %eid64 = zext i32 %eid to i64
  %qeoff = mul i64 %eid64, 1572864
  %qroff = mul i64 %row64, 384
  %qoff  = add i64 %qeoff, %qroff
  %wq_r  = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff = mul i64 %eid64, 98304
  %eroff = mul i64 %row64, 24
  %eoff  = add i64 %eeoff, %eroff
  %we_r  = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff
  %lblk  = lshr i32 %lane, 2
  %lsub  = and i32 %lane, 3
  %lsub4 = shl i32 %lsub, 2
  %lsub64 = zext i32 %lsub4 to i64
  br label %loop

loop:
  %bi  = phi i32   [ %lblk, %prep ], [ %bi_n, %loop ]
  %acc = phi float [ 0.0, %prep ],   [ %acc_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %dh   = fmul float %d0, 0.5
  %bo16 = shl i64 %bi64, 4
  %qo   = add i64 %bo16, %lsub64
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %qo
  %q32  = load i32, ptr addrspace(1) %pq, align 4
  %lo4  = and i32 %q32, 252645135
  %hi4s = lshr i32 %q32, 4
  %hi4  = and i32 %hi4s, 252645135
  %wlo  = call i32 @mxfp4_unpack4_i8(i32 %lo4)
  %whi  = call i32 @mxfp4_unpack4_i8(i32 %hi4)
  %k0   = shl i64 %bi64, 5
  %klo  = add i64 %k0, %lsub64
  %acc_n = call float @mxfp4_sdot4_one(i32 %wlo, i32 %whi, float %dh, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc, i64 %klo, i64 %bi64, float %acc)
  %bi_n = add i32 %bi, 8
  %more = icmp ult i32 %bi_n, 24
  br i1 %more, label %loop, label %red

red:
  %sum = call float @w32_sum(float %acc_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %act = call float @softcap_relu_sqr(float %sum)
  %ho0 = shl i64 %ks64, 12
  %ho  = add i64 %ho0, %row64
  %ph  = getelementptr inbounds float, ptr addrspace(1) %moe_h, i64 %ho
  store float %act, ptr addrspace(1) %ph, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T11. nano_moe_mxfp4_sdot4_b1_down_w32 — B=1 128B-Coalesced sdot4 MXFP4 down_exps + 10-exp sum!
;      Grid: 192 * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_sdot4_b1_down_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %h_i8,
    ptr addrspace(1) noalias readonly %h_sc,
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias readonly %ews,
    ptr addrspace(1) noalias writeonly %lat_acc) #3 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %ok    = icmp ult i32 %row, 768
  br i1 %ok, label %prep, label %exit

prep:
  %row64  = zext i32 %row to i64
  %qroff  = shl i64 %row64, 11
  %eroff  = shl i64 %row64, 7
  %lblk   = lshr i32 %lane, 2
  %lsub   = and i32 %lane, 3
  %lsub4  = shl i32 %lsub, 2
  %lsub64 = zext i32 %lsub4 to i64
  br label %kloop

kloop:
  %ks  = phi i32   [ 0, %prep ], [ %ks_n, %knext ]
  %tot = phi float [ 0.0, %prep ], [ %tot_n, %knext ]
  %kc  = icmp ult i32 %ks, 10
  br i1 %kc, label %kprep, label %done

kprep:
  %ks64  = zext i32 %ks to i64
  %peid  = getelementptr inbounds i32,   ptr addrspace(1) %eids, i64 %ks64
  %pew   = getelementptr inbounds float, ptr addrspace(1) %ews,  i64 %ks64
  %eid   = load i32,   ptr addrspace(1) %peid, align 4
  %ew    = load float, ptr addrspace(1) %pew,  align 4
  %eid64 = zext i32 %eid to i64
  %qeoff = mul i64 %eid64, 1572864
  %qoff  = add i64 %qeoff, %qroff
  %wq_r  = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff = mul i64 %eid64, 98304
  %eoff  = add i64 %eeoff, %eroff
  %we_r  = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff
  %hoff  = shl i64 %ks64, 12
  %hso   = shl i64 %ks64, 7
  %hi_r  = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %hoff
  %hs_r  = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %hso
  br label %bloop

bloop:
  %bi  = phi i32   [ %lblk, %kprep ], [ %bi_n, %bloop ]
  %acc = phi float [ 0.0, %kprep ],   [ %acc_n, %bloop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %dh   = fmul float %d0, 0.5
  %bo16 = shl i64 %bi64, 4
  %qo   = add i64 %bo16, %lsub64
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %qo
  %q32  = load i32, ptr addrspace(1) %pq, align 4
  %lo4  = and i32 %q32, 252645135
  %hi4s = lshr i32 %q32, 4
  %hi4  = and i32 %hi4s, 252645135
  %wlo  = call i32 @mxfp4_unpack4_i8(i32 %lo4)
  %whi  = call i32 @mxfp4_unpack4_i8(i32 %hi4)
  %k0   = shl i64 %bi64, 5
  %klo  = add i64 %k0, %lsub64
  %acc_n = call float @mxfp4_sdot4_one(i32 %wlo, i32 %whi, float %dh, ptr addrspace(1) %hi_r, ptr addrspace(1) %hs_r, i64 %klo, i64 %bi64, float %acc)
  %bi_n = add i32 %bi, 8
  %more = icmp ult i32 %bi_n, 128
  br i1 %more, label %bloop, label %knext

knext:
  %sum   = call float @w32_sum(float %acc_n)
  %wsum  = fmul float %ew, %sum
  %tot_n = fadd float %tot, %wsum
  %ks_n  = add i32 %ks, 1
  br label %kloop

done:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %py  = getelementptr inbounds float, ptr addrspace(1) %lat_acc, i64 %row64
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T12. nano_moe_mxfp4_sdot4_grp_w32 — On-GPU Deduplicated Grouped sdot4 MXFP4 (B = 2..15!)
;      Reads n_uniq from plan_meta[0] (ZERO CPU sync!). Unpacks MXFP4 ONCE per block,
;      dots 1, 2..4, or 5..8 tokens in registers via sdot4!
;      Grid: (max_u * (M / 4)) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_sdot4_grp_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %ews,
    ptr addrspace(1) noalias readonly %plan_eids,
    ptr addrspace(1) noalias readonly %plan_off,
    ptr addrspace(1) noalias readonly %plan_cnt,
    ptr addrspace(1) noalias readonly %plan_bks,
    ptr addrspace(1) noalias readonly %plan_meta,
    ptr addrspace(1) noalias writeonly %y_buf,
    i32 %M,
    i32 %K,
    i32 %mode) #0 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x()
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %mwg    = lshr i32 %M, 2
  %u      = udiv i32 %gid, %mwg
  %rg     = urem i32 %gid, %mwg
  %n_uniq = load i32, ptr addrspace(1) %plan_meta, align 4
  %ok     = icmp ult i32 %u, %n_uniq
  br i1 %ok, label %prep, label %exit

prep:
  %row0   = shl i32 %rg, 2
  %row    = add i32 %row0, %wave
  %u64    = zext i32 %u to i64
  %row64  = zext i32 %row to i64
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %nb     = lshr i32 %K, 5
  %nb64   = zext i32 %nb to i64
  %qrowb  = shl i64 %nb64, 4
  %qexpb  = mul i64 %M64, %qrowb
  %eexpb  = mul i64 %M64, %nb64

  %peid   = getelementptr inbounds i32, ptr addrspace(1) %plan_eids, i64 %u64
  %eid    = load i32, ptr addrspace(1) %peid, align 4
  %poff   = getelementptr inbounds i32, ptr addrspace(1) %plan_off, i64 %u64
  %p0     = load i32, ptr addrspace(1) %poff, align 4
  %pcnt   = getelementptr inbounds i32, ptr addrspace(1) %plan_cnt, i64 %u64
  %cnt    = load i32, ptr addrspace(1) %pcnt, align 4
  %eid64  = zext i32 %eid to i64

  %qeoff  = mul i64 %eid64, %qexpb
  %qroff  = mul i64 %row64, %qrowb
  %qoff   = add i64 %qeoff, %qroff
  %wq_r   = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff  = mul i64 %eid64, %eexpb
  %eroff  = mul i64 %row64, %nb64
  %eoff   = add i64 %eeoff, %eroff
  %we_r   = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff

  %lblk   = lshr i32 %lane, 2
  %lsub   = and i32 %lane, 3
  %lsub4  = shl i32 %lsub, 2
  %lsub64 = zext i32 %lsub4 to i64
  %is_dn  = icmp ne i32 %mode, 0
  %is_l0  = icmp eq i32 %lane, 0
  br label %g_outer

g_outer:
  %goff = phi i32 [ 0, %prep ], [ %goff_n, %g_next ]
  %gok  = icmp ult i32 %goff, %cnt
  br i1 %gok, label %g_prep, label %exit

g_prep:
  %grem = sub i32 %cnt, %goff
  %gc   = icmp ult i32 %grem, 4
  %gn   = select i1 %gc, i32 %grem, i32 4
  %base = add i32 %p0, %goff
  %is1  = icmp eq i32 %gn, 1
  br i1 %is1, label %k1_prep, label %k4_prep

k1_prep:
  %a0_1  = zext i32 %base to i64
  %pb0_1 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a0_1
  %bk0_1 = load i32, ptr addrspace(1) %pb0_1, align 4
  %t0_1  = udiv i32 %bk0_1, 10
  %x0_1  = select i1 %is_dn, i32 %bk0_1, i32 %t0_1
  %x064  = zext i32 %x0_1 to i64
  %xio0  = mul i64 %x064, %K64
  %xso0  = mul i64 %x064, %nb64
  %xi0_1 = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xio0
  %xs0_1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso0
  br label %k1_loop

k1_loop:
  %bi1  = phi i32   [ %lblk, %k1_prep ], [ %bi1_n, %k1_loop ]
  %ac1  = phi float [ 0.0, %k1_prep ],   [ %ac1_n, %k1_loop ]
  %b164 = zext i32 %bi1 to i64
  %pe1  = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %b164
  %eb1  = load i8, ptr addrspace(1) %pe1, align 1
  %d1a  = call float @e8m0_to_f32(i8 %eb1)
  %dh1  = fmul float %d1a, 0.5
  %q1a  = shl i64 %b164, 4
  %q1o  = add i64 %q1a, %lsub64
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %q1o
  %q1   = load i32, ptr addrspace(1) %pq1, align 4
  %lo1  = and i32 %q1, 252645135
  %hi1s = lshr i32 %q1, 4
  %hi1  = and i32 %hi1s, 252645135
  %wlo1 = call i32 @mxfp4_unpack4_i8(i32 %lo1)
  %whi1 = call i32 @mxfp4_unpack4_i8(i32 %hi1)
  %k1a  = shl i64 %b164, 5
  %kl1  = add i64 %k1a, %lsub64
  %ac1_n = call float @mxfp4_sdot4_one(i32 %wlo1, i32 %whi1, float %dh1, ptr addrspace(1) %xi0_1, ptr addrspace(1) %xs0_1, i64 %kl1, i64 %b164, float %ac1)
  %bi1_n = add i32 %bi1, 8
  %m1    = icmp ult i32 %bi1_n, %nb
  br i1 %m1, label %k1_loop, label %k1_red

k1_red:
  %ts1 = call float @w32_sum(float %ac1_n)
  br i1 %is_l0, label %k1_st, label %g_next

k1_st:
  %bk164 = zext i32 %bk0_1 to i64
  %act1  = call float @softcap_relu_sqr(float %ts1)
  %pew1  = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk164
  %ew1   = load float, ptr addrspace(1) %pew1, align 4
  %dn1   = fmul float %ts1, %ew1
  %fin1  = select i1 %is_dn, float %dn1, float %act1
  %y1a   = mul i64 %bk164, %M64
  %y1o   = add i64 %y1a, %row64
  %py1   = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %y1o
  store float %fin1, ptr addrspace(1) %py1, align 4
  br label %g_next

k4_prep:
  %gnm1 = sub i32 %gn, 1
  %c1  = icmp ult i32 1, %gn
  %i1  = select i1 %c1, i32 1, i32 %gnm1
  %c2  = icmp ult i32 2, %gn
  %i2  = select i1 %c2, i32 2, i32 %gnm1
  %c3  = icmp ult i32 3, %gn
  %i3  = select i1 %c3, i32 3, i32 %gnm1

  %a0i = zext i32 %base to i64
  %pb0 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a0i
  %bk0 = load i32, ptr addrspace(1) %pb0, align 4
  %a1r = add i32 %base, %i1
  %a1i = zext i32 %a1r to i64
  %pb1 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a1i
  %bk1 = load i32, ptr addrspace(1) %pb1, align 4
  %a2r = add i32 %base, %i2
  %a2i = zext i32 %a2r to i64
  %pb2 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a2i
  %bk2 = load i32, ptr addrspace(1) %pb2, align 4
  %a3r = add i32 %base, %i3
  %a3i = zext i32 %a3r to i64
  %pb3 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a3i
  %bk3 = load i32, ptr addrspace(1) %pb3, align 4

  %t0d = udiv i32 %bk0, 10
  %x0i = select i1 %is_dn, i32 %bk0, i32 %t0d
  %x0_64 = zext i32 %x0i to i64
  %xi0_o = mul i64 %x0_64, %K64
  %xs0_o = mul i64 %x0_64, %nb64
  %xi0 = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi0_o
  %xs0 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs0_o

  %t1d = udiv i32 %bk1, 10
  %x1i = select i1 %is_dn, i32 %bk1, i32 %t1d
  %x1_64 = zext i32 %x1i to i64
  %xi1_o = mul i64 %x1_64, %K64
  %xs1_o = mul i64 %x1_64, %nb64
  %xi1 = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi1_o
  %xs1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs1_o

  %t2d = udiv i32 %bk2, 10
  %x2i = select i1 %is_dn, i32 %bk2, i32 %t2d
  %x2_64 = zext i32 %x2i to i64
  %xi2_o = mul i64 %x2_64, %K64
  %xs2_o = mul i64 %x2_64, %nb64
  %xi2 = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi2_o
  %xs2 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs2_o

  %t3d = udiv i32 %bk3, 10
  %x3i = select i1 %is_dn, i32 %bk3, i32 %t3d
  %x3_64 = zext i32 %x3i to i64
  %xi3_o = mul i64 %x3_64, %K64
  %xs3_o = mul i64 %x3_64, %nb64
  %xi3 = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi3_o
  %xs3 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs3_o
  br label %k4_loop

k4_loop:
  %bi = phi i32   [ %lblk, %k4_prep ], [ %bi_n, %k4_loop ]
  %a0 = phi float [ 0.0, %k4_prep ],   [ %a0_n, %k4_loop ]
  %a1 = phi float [ 0.0, %k4_prep ],   [ %a1_n, %k4_loop ]
  %a2 = phi float [ 0.0, %k4_prep ],   [ %a2_n, %k4_loop ]
  %a3 = phi float [ 0.0, %k4_prep ],   [ %a3_n, %k4_loop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %dh   = fmul float %d0, 0.5
  %bo16 = shl i64 %bi64, 4
  %qo   = add i64 %bo16, %lsub64
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %qo
  %q32  = load i32, ptr addrspace(1) %pq, align 4
  %lo4  = and i32 %q32, 252645135
  %hi4s = lshr i32 %q32, 4
  %hi4  = and i32 %hi4s, 252645135
  %wlo  = call i32 @mxfp4_unpack4_i8(i32 %lo4)
  %whi  = call i32 @mxfp4_unpack4_i8(i32 %hi4)
  %k0   = shl i64 %bi64, 5
  %klo  = add i64 %k0, %lsub64
  %a0_n = call float @mxfp4_sdot4_one(i32 %wlo, i32 %whi, float %dh, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, i64 %klo, i64 %bi64, float %a0)
  %a1_n = call float @mxfp4_sdot4_one(i32 %wlo, i32 %whi, float %dh, ptr addrspace(1) %xi1, ptr addrspace(1) %xs1, i64 %klo, i64 %bi64, float %a1)
  %a2_n = call float @mxfp4_sdot4_one(i32 %wlo, i32 %whi, float %dh, ptr addrspace(1) %xi2, ptr addrspace(1) %xs2, i64 %klo, i64 %bi64, float %a2)
  %a3_n = call float @mxfp4_sdot4_one(i32 %wlo, i32 %whi, float %dh, ptr addrspace(1) %xi3, ptr addrspace(1) %xs3, i64 %klo, i64 %bi64, float %a3)
  %bi_n = add i32 %bi, 8
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %k4_loop, label %k4_red

k4_red:
  %t0 = call float @w32_sum(float %a0_n)
  %t1 = call float @w32_sum(float %a1_n)
  %t2 = call float @w32_sum(float %a2_n)
  %t3 = call float @w32_sum(float %a3_n)
  br i1 %is_l0, label %wloop, label %g_next

wloop:
  %wi = phi i32 [ 0, %k4_red ], [ %wi_n, %wbody ]
  %wc = icmp ult i32 %wi, %gn
  br i1 %wc, label %wbody, label %g_next

wbody:
  %e1  = icmp eq i32 %wi, 1
  %v01 = select i1 %e1, float %t1, float %t0
  %k01 = select i1 %e1, i32 %bk1, i32 %bk0
  %e2  = icmp eq i32 %wi, 2
  %v02 = select i1 %e2, float %t2, float %v01
  %k02 = select i1 %e2, i32 %bk2, i32 %k01
  %e3  = icmp eq i32 %wi, 3
  %wv  = select i1 %e3, float %t3, float %v02
  %wbk = select i1 %e3, i32 %bk3, i32 %k02
  %wbk64 = zext i32 %wbk to i64
  %actw  = call float @softcap_relu_sqr(float %wv)
  %peww  = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %wbk64
  %eww   = load float, ptr addrspace(1) %peww, align 4
  %dnw   = fmul float %wv, %eww
  %finw  = select i1 %is_dn, float %dnw, float %actw
  %ywa   = mul i64 %wbk64, %M64
  %yw    = add i64 %ywa, %row64
  %pyw   = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yw
  store float %finw, ptr addrspace(1) %pyw, align 4
  %wi_n  = add i32 %wi, 1
  br label %wloop

g_next:
  %goff_n = add i32 %goff, 4
  br label %g_outer

exit:
  ret void
}


@wmma_wqs = internal addrspace(3) global [2 x [16 x [4 x <4 x i32>]]] undef, align 16
@wmma_we  = internal addrspace(3) global [2 x [16 x i32]] undef, align 4

; ============================================================================
; T13. nano_moe_mxfp4_wmma_grp_w32 — 32-Token/Load LDS-Coalesced RDNA 3.5 INT8 WMMA Grouped MXFP4!
;      4 waves/WG = 2 row-stripes (32 rows) x 2 token-tiles (32 tokens per 1 DRAM weight load!).
;      Cooperatively loads 16 rows x 64B coalesced ONCE into LDS (2 KiB/WG!) for BOTH token tiles!
;      Grid: (max_u * (M / 32)) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_wmma_grp_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %ews,
    ptr addrspace(1) noalias readonly %plan_eids,
    ptr addrspace(1) noalias readonly %plan_off,
    ptr addrspace(1) noalias readonly %plan_cnt,
    ptr addrspace(1) noalias readonly %plan_bks,
    ptr addrspace(1) noalias readonly %plan_meta,
    ptr addrspace(1) noalias writeonly %y_buf,
    i32 %M,
    i32 %K,
    i32 %mode) #0 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x()
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %col    = and i32 %lane, 15
  %half   = lshr i32 %lane, 4
  %mwg    = lshr i32 %M, 5
  %u      = udiv i32 %gid, %mwg
  %rg     = urem i32 %gid, %mwg
  %n_uniq = load i32, ptr addrspace(1) %plan_meta, align 4
  %ok     = icmp ult i32 %u, %n_uniq
  br i1 %ok, label %prep, label %exit

prep:
  %wrow   = lshr i32 %wave, 1
  %wtok   = and i32 %wave, 1
  %wt16   = shl i32 %wtok, 4
  %rg32   = shl i32 %rg, 5
  %wr16   = shl i32 %wrow, 4
  %n_base = add i32 %rg32, %wr16
  %n_raw  = add i32 %n_base, %col
  %n64    = zext i32 %n_raw to i64
  %wr64   = zext i32 %wrow to i64
  %col64  = zext i32 %col to i64
  %u64    = zext i32 %u to i64
  %M64    = zext i32 %M to i64
  %K64    = zext i32 %K to i64
  %nb     = lshr i32 %K, 5
  %nb64   = zext i32 %nb to i64
  %qrowb  = shl i64 %nb64, 4
  %qexpb  = mul i64 %M64, %qrowb
  %eexpb  = mul i64 %M64, %nb64

  %peid   = getelementptr inbounds i32, ptr addrspace(1) %plan_eids, i64 %u64
  %eid    = load i32, ptr addrspace(1) %peid, align 4
  %poff   = getelementptr inbounds i32, ptr addrspace(1) %plan_off, i64 %u64
  %p0     = load i32, ptr addrspace(1) %poff, align 4
  %pcnt   = getelementptr inbounds i32, ptr addrspace(1) %plan_cnt, i64 %u64
  %cnt    = load i32, ptr addrspace(1) %pcnt, align 4
  %eid64  = zext i32 %eid to i64

  ; 64 lanes (2 waves per row-stripe) load 16 rows x 4 chunks (64B/row) in 1 SINGLE coalesced load!
  %tid64  = and i32 %tid, 63
  %lr     = lshr i32 %tid64, 2
  %lc     = and i32 %tid64, 3
  %lr64   = zext i32 %lr to i64
  %lc64   = zext i32 %lc to i64
  %lc16   = shl i64 %lc64, 4
  %is_lc0 = icmp eq i32 %lc, 0

  %r0_i   = add i32 %n_base, %lr
  %r0_64  = zext i32 %r0_i to i64
  %qeoff  = mul i64 %eid64, %qexpb
  %qr0    = mul i64 %r0_64, %qrowb
  %qo0a   = add i64 %qeoff, %qr0
  %qo0    = add i64 %qo0a, %lc16
  %wq_r0  = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qo0

  %eeoff  = mul i64 %eid64, %eexpb
  %er0    = mul i64 %r0_64, %nb64
  %eo0    = add i64 %eeoff, %er0
  %we_r0  = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eo0

  %plw0   = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @wmma_wqs, i64 0, i64 %wr64, i64 %lr64, i64 %lc64
  %ple0   = getelementptr inbounds [2 x [16 x i32]], ptr addrspace(3) @wmma_we, i64 0, i64 %wr64, i64 %lr64
  %ple_c  = getelementptr inbounds [2 x [16 x i32]], ptr addrspace(3) @wmma_we, i64 0, i64 %wr64, i64 %col64

  %is_dn  = icmp ne i32 %mode, 0
  br label %g_outer

g_outer:
  %goff = phi i32 [ 0, %prep ], [ %goff_n, %g_next ]
  %gok  = icmp ult i32 %goff, %cnt
  br i1 %gok, label %g_prep, label %exit

g_prep:
  %my_goff = add i32 %goff, %wt16
  %my_ok   = icmp ult i32 %my_goff, %cnt
  %grem0   = sub i32 %cnt, %my_goff
  %grem    = select i1 %my_ok, i32 %grem0, i32 0
  %gc      = icmp ult i32 %grem, 16
  %gn      = select i1 %gc, i32 %grem, i32 16
  %gn_nz   = icmp ne i32 %gn, 0
  %gn_s    = select i1 %gn_nz, i32 %gn, i32 1
  %gnm1    = sub i32 %gn_s, 1
  %base_r  = add i32 %p0, %my_goff
  %base    = select i1 %my_ok, i32 %base_r, i32 %p0

  %col_ok = icmp ult i32 %col, %gn_s
  %col_c  = select i1 %col_ok, i32 %col, i32 %gnm1
  %pb_col_i = add i32 %base, %col_c
  %pb_col_64 = zext i32 %pb_col_i to i64
  %pb_col = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pb_col_64
  %bk_col = load i32, ptr addrspace(1) %pb_col, align 4
  %tc_d   = udiv i32 %bk_col, 10
  %xc_i   = select i1 %is_dn, i32 %bk_col, i32 %tc_d
  %xc_64  = zext i32 %xc_i to i64
  %xc_o   = mul i64 %xc_64, %K64
  %x_row  = getelementptr inbounds i8, ptr addrspace(1) %x_i8, i64 %xc_o

  %m0_r  = add i32 %half, 0
  %m0_v  = icmp ult i32 %m0_r, %gn
  %m0_c  = select i1 %m0_v, i32 %m0_r, i32 %gnm1
  %pbm0i = add i32 %base, %m0_c
  %pbm06 = zext i32 %pbm0i to i64
  %pbm0  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm06
  %bk0   = load i32, ptr addrspace(1) %pbm0, align 4
  %td0   = udiv i32 %bk0, 10
  %xi0   = select i1 %is_dn, i32 %bk0, i32 %td0
  %xi064 = zext i32 %xi0 to i64
  %xso0  = mul i64 %xi064, %nb64
  %pxs0  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso0

  %m1_r  = add i32 %half, 2
  %m1_v  = icmp ult i32 %m1_r, %gn
  %m1_c  = select i1 %m1_v, i32 %m1_r, i32 %gnm1
  %pbm1i = add i32 %base, %m1_c
  %pbm16 = zext i32 %pbm1i to i64
  %pbm1  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm16
  %bk1   = load i32, ptr addrspace(1) %pbm1, align 4
  %td1   = udiv i32 %bk1, 10
  %xi1   = select i1 %is_dn, i32 %bk1, i32 %td1
  %xi164 = zext i32 %xi1 to i64
  %xso1  = mul i64 %xi164, %nb64
  %pxs1  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso1

  %m2_r  = add i32 %half, 4
  %m2_v  = icmp ult i32 %m2_r, %gn
  %m2_c  = select i1 %m2_v, i32 %m2_r, i32 %gnm1
  %pbm2i = add i32 %base, %m2_c
  %pbm26 = zext i32 %pbm2i to i64
  %pbm2  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm26
  %bk2   = load i32, ptr addrspace(1) %pbm2, align 4
  %td2   = udiv i32 %bk2, 10
  %xi2   = select i1 %is_dn, i32 %bk2, i32 %td2
  %xi264 = zext i32 %xi2 to i64
  %xso2  = mul i64 %xi264, %nb64
  %pxs2  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso2

  %m3_r  = add i32 %half, 6
  %m3_v  = icmp ult i32 %m3_r, %gn
  %m3_c  = select i1 %m3_v, i32 %m3_r, i32 %gnm1
  %pbm3i = add i32 %base, %m3_c
  %pbm36 = zext i32 %pbm3i to i64
  %pbm3  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm36
  %bk3   = load i32, ptr addrspace(1) %pbm3, align 4
  %td3   = udiv i32 %bk3, 10
  %xi3   = select i1 %is_dn, i32 %bk3, i32 %td3
  %xi364 = zext i32 %xi3 to i64
  %xso3  = mul i64 %xi364, %nb64
  %pxs3  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso3

  %m4_r  = add i32 %half, 8
  %m4_v  = icmp ult i32 %m4_r, %gn
  %m4_c  = select i1 %m4_v, i32 %m4_r, i32 %gnm1
  %pbm4i = add i32 %base, %m4_c
  %pbm46 = zext i32 %pbm4i to i64
  %pbm4  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm46
  %bk4   = load i32, ptr addrspace(1) %pbm4, align 4
  %td4   = udiv i32 %bk4, 10
  %xi4   = select i1 %is_dn, i32 %bk4, i32 %td4
  %xi464 = zext i32 %xi4 to i64
  %xso4  = mul i64 %xi464, %nb64
  %pxs4  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso4

  %m5_r  = add i32 %half, 10
  %m5_v  = icmp ult i32 %m5_r, %gn
  %m5_c  = select i1 %m5_v, i32 %m5_r, i32 %gnm1
  %pbm5i = add i32 %base, %m5_c
  %pbm56 = zext i32 %pbm5i to i64
  %pbm5  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm56
  %bk5   = load i32, ptr addrspace(1) %pbm5, align 4
  %td5   = udiv i32 %bk5, 10
  %xi5   = select i1 %is_dn, i32 %bk5, i32 %td5
  %xi564 = zext i32 %xi5 to i64
  %xso5  = mul i64 %xi564, %nb64
  %pxs5  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso5

  %m6_r  = add i32 %half, 12
  %m6_v  = icmp ult i32 %m6_r, %gn
  %m6_c  = select i1 %m6_v, i32 %m6_r, i32 %gnm1
  %pbm6i = add i32 %base, %m6_c
  %pbm66 = zext i32 %pbm6i to i64
  %pbm6  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm66
  %bk6   = load i32, ptr addrspace(1) %pbm6, align 4
  %td6   = udiv i32 %bk6, 10
  %xi6   = select i1 %is_dn, i32 %bk6, i32 %td6
  %xi664 = zext i32 %xi6 to i64
  %xso6  = mul i64 %xi664, %nb64
  %pxs6  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso6

  %m7_r  = add i32 %half, 14
  %m7_v  = icmp ult i32 %m7_r, %gn
  %m7_c  = select i1 %m7_v, i32 %m7_r, i32 %gnm1
  %pbm7i = add i32 %base, %m7_c
  %pbm76 = zext i32 %pbm7i to i64
  %pbm7  = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %pbm76
  %bk7   = load i32, ptr addrspace(1) %pbm7, align 4
  %td7   = udiv i32 %bk7, 10
  %xi7   = select i1 %is_dn, i32 %bk7, i32 %td7
  %xi764 = zext i32 %xi7 to i64
  %xso7  = mul i64 %xi764, %nb64
  %pxs7  = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso7

  br label %k_loop

k_loop:
  %bi = phi i32   [ 0, %g_prep ], [ %bi_n, %sub_end ]
  %f0 = phi float [ 0.0, %g_prep ], [ %f0_s, %sub_end ]
  %f1 = phi float [ 0.0, %g_prep ], [ %f1_s, %sub_end ]
  %f2 = phi float [ 0.0, %g_prep ], [ %f2_s, %sub_end ]
  %f3 = phi float [ 0.0, %g_prep ], [ %f3_s, %sub_end ]
  %f4 = phi float [ 0.0, %g_prep ], [ %f4_s, %sub_end ]
  %f5 = phi float [ 0.0, %g_prep ], [ %f5_s, %sub_end ]
  %f6 = phi float [ 0.0, %g_prep ], [ %f6_s, %sub_end ]
  %f7 = phi float [ 0.0, %g_prep ], [ %f7_s, %sub_end ]
  %ck = icmp ult i32 %bi, %nb
  br i1 %ck, label %k_load, label %store_out

k_load:
  %bi64 = zext i32 %bi to i64
  %qb   = shl i64 %bi64, 4
  %pg0  = getelementptr inbounds i8, ptr addrspace(1) %wq_r0, i64 %qb
  %v0   = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  store <4 x i32> %v0, ptr addrspace(3) %plw0, align 16
  br i1 %is_lc0, label %ld_e, label %ld_sync

ld_e:
  %pge0 = getelementptr inbounds i8, ptr addrspace(1) %we_r0, i64 %bi64
  %e32_0 = load i32, ptr addrspace(1) %pge0, align 4
  store i32 %e32_0, ptr addrspace(3) %ple0, align 4
  br label %ld_sync

ld_sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %my_ok, label %sub_prep, label %sub_skip

sub_prep:
  %e4_c = load i32, ptr addrspace(3) %ple_c, align 4
  br label %sub_loop

sub_loop:
  %sb   = phi i32   [ 0, %sub_prep ], [ %sb_n, %sub_body ]
  %sf0  = phi float [ %f0, %sub_prep ], [ %sf0_n, %sub_body ]
  %sf1  = phi float [ %f1, %sub_prep ], [ %sf1_n, %sub_body ]
  %sf2  = phi float [ %f2, %sub_prep ], [ %sf2_n, %sub_body ]
  %sf3  = phi float [ %f3, %sub_prep ], [ %sf3_n, %sub_body ]
  %sf4  = phi float [ %f4, %sub_prep ], [ %sf4_n, %sub_body ]
  %sf5  = phi float [ %f5, %sub_prep ], [ %sf5_n, %sub_body ]
  %sf6  = phi float [ %f6, %sub_prep ], [ %sf6_n, %sub_body ]
  %sf7  = phi float [ %f7, %sub_prep ], [ %sf7_n, %sub_body ]
  %sc_k = icmp ult i32 %sb, 4
  br i1 %sc_k, label %sub_body, label %sub_end

sub_body:
  %sb64 = zext i32 %sb to i64
  %sh8  = shl i32 %sb, 3
  %es   = lshr i32 %e4_c, %sh8
  %eb   = trunc i32 %es to i8
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %dh   = fmul float %d0, 0.5

  %pq   = getelementptr inbounds [2 x [16 x [4 x <4 x i32>]]], ptr addrspace(3) @wmma_wqs, i64 0, i64 %wr64, i64 %col64, i64 %sb64
  %q128 = load <4 x i32>, ptr addrspace(3) %pq, align 16
  %q0   = extractelement <4 x i32> %q128, i32 0
  %q1   = extractelement <4 x i32> %q128, i32 1
  %q2   = extractelement <4 x i32> %q128, i32 2
  %q3   = extractelement <4 x i32> %q128, i32 3

  %l0   = and i32 %q0, 252645135
  %l1   = and i32 %q1, 252645135
  %l2   = and i32 %q2, 252645135
  %l3   = and i32 %q3, 252645135
  %h0s  = lshr i32 %q0, 4
  %h1s  = lshr i32 %q1, 4
  %h2s  = lshr i32 %q2, 4
  %h3s  = lshr i32 %q3, 4
  %h0   = and i32 %h0s, 252645135
  %h1   = and i32 %h1s, 252645135
  %h2   = and i32 %h2s, 252645135
  %h3   = and i32 %h3s, 252645135

  %wl0  = call i32 @mxfp4_unpack4_i8(i32 %l0)
  %wl1  = call i32 @mxfp4_unpack4_i8(i32 %l1)
  %wl2  = call i32 @mxfp4_unpack4_i8(i32 %l2)
  %wl3  = call i32 @mxfp4_unpack4_i8(i32 %l3)
  %wh0  = call i32 @mxfp4_unpack4_i8(i32 %h0)
  %wh1  = call i32 @mxfp4_unpack4_i8(i32 %h1)
  %wh2  = call i32 @mxfp4_unpack4_i8(i32 %h2)
  %wh3  = call i32 @mxfp4_unpack4_i8(i32 %h3)

  %wb0a = insertelement <4 x i32> undef, i32 %wl0, i32 0
  %wb0b = insertelement <4 x i32> %wb0a, i32 %wl1, i32 1
  %wb0c = insertelement <4 x i32> %wb0b, i32 %wl2, i32 2
  %wb0  = insertelement <4 x i32> %wb0c, i32 %wl3, i32 3

  %wb1a = insertelement <4 x i32> undef, i32 %wh0, i32 0
  %wb1b = insertelement <4 x i32> %wb1a, i32 %wh1, i32 1
  %wb1c = insertelement <4 x i32> %wb1b, i32 %wh2, i32 2
  %wb1  = insertelement <4 x i32> %wb1c, i32 %wh3, i32 3

  %bcur = add i64 %bi64, %sb64
  %koff = shl i64 %bcur, 5
  %px0  = getelementptr inbounds i8, ptr addrspace(1) %x_row, i64 %koff
  %px1  = getelementptr inbounds i8, ptr addrspace(1) %px0, i64 16
  %xa0  = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xa1  = load <4 x i32>, ptr addrspace(1) %px1, align 16

  %acc0 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa0, i1 true, <4 x i32> %wb0, <8 x i32> zeroinitializer, i1 false)
  %acc1 = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32(i1 true, <4 x i32> %xa1, i1 true, <4 x i32> %wb1, <8 x i32> %acc0, i1 false)

  %ei0  = extractelement <8 x i32> %acc1, i32 0
  %ef0  = sitofp i32 %ei0 to float
  %ps0  = getelementptr inbounds float, ptr addrspace(1) %pxs0, i64 %bcur
  %xs0  = load float, ptr addrspace(1) %ps0, align 4
  %sc0  = fmul float %dh, %xs0
  %sf0_n = call float @llvm.fma.f32(float %ef0, float %sc0, float %sf0)

  %ei1  = extractelement <8 x i32> %acc1, i32 1
  %ef1  = sitofp i32 %ei1 to float
  %ps1  = getelementptr inbounds float, ptr addrspace(1) %pxs1, i64 %bcur
  %xs1  = load float, ptr addrspace(1) %ps1, align 4
  %sc1  = fmul float %dh, %xs1
  %sf1_n = call float @llvm.fma.f32(float %ef1, float %sc1, float %sf1)

  %ei2  = extractelement <8 x i32> %acc1, i32 2
  %ef2  = sitofp i32 %ei2 to float
  %ps2  = getelementptr inbounds float, ptr addrspace(1) %pxs2, i64 %bcur
  %xs2  = load float, ptr addrspace(1) %ps2, align 4
  %sc2  = fmul float %dh, %xs2
  %sf2_n = call float @llvm.fma.f32(float %ef2, float %sc2, float %sf2)

  %ei3  = extractelement <8 x i32> %acc1, i32 3
  %ef3  = sitofp i32 %ei3 to float
  %ps3  = getelementptr inbounds float, ptr addrspace(1) %pxs3, i64 %bcur
  %xs3  = load float, ptr addrspace(1) %ps3, align 4
  %sc3  = fmul float %dh, %xs3
  %sf3_n = call float @llvm.fma.f32(float %ef3, float %sc3, float %sf3)

  %ei4  = extractelement <8 x i32> %acc1, i32 4
  %ef4  = sitofp i32 %ei4 to float
  %ps4  = getelementptr inbounds float, ptr addrspace(1) %pxs4, i64 %bcur
  %xs4  = load float, ptr addrspace(1) %ps4, align 4
  %sc4  = fmul float %dh, %xs4
  %sf4_n = call float @llvm.fma.f32(float %ef4, float %sc4, float %sf4)

  %ei5  = extractelement <8 x i32> %acc1, i32 5
  %ef5  = sitofp i32 %ei5 to float
  %ps5  = getelementptr inbounds float, ptr addrspace(1) %pxs5, i64 %bcur
  %xs5  = load float, ptr addrspace(1) %ps5, align 4
  %sc5  = fmul float %dh, %xs5
  %sf5_n = call float @llvm.fma.f32(float %ef5, float %sc5, float %sf5)

  %ei6  = extractelement <8 x i32> %acc1, i32 6
  %ef6  = sitofp i32 %ei6 to float
  %ps6  = getelementptr inbounds float, ptr addrspace(1) %pxs6, i64 %bcur
  %xs6  = load float, ptr addrspace(1) %ps6, align 4
  %sc6  = fmul float %dh, %xs6
  %sf6_n = call float @llvm.fma.f32(float %ef6, float %sc6, float %sf6)

  %ei7  = extractelement <8 x i32> %acc1, i32 7
  %ef7  = sitofp i32 %ei7 to float
  %ps7  = getelementptr inbounds float, ptr addrspace(1) %pxs7, i64 %bcur
  %xs7  = load float, ptr addrspace(1) %ps7, align 4
  %sc7  = fmul float %dh, %xs7
  %sf7_n = call float @llvm.fma.f32(float %ef7, float %sc7, float %sf7)

  %sb_n = add i32 %sb, 1
  br label %sub_loop

sub_skip:
  br label %sub_end

sub_end:
  %f0_s = phi float [ %sf0, %sub_loop ], [ %f0, %sub_skip ]
  %f1_s = phi float [ %sf1, %sub_loop ], [ %f1, %sub_skip ]
  %f2_s = phi float [ %sf2, %sub_loop ], [ %f2, %sub_skip ]
  %f3_s = phi float [ %sf3, %sub_loop ], [ %f3, %sub_skip ]
  %f4_s = phi float [ %sf4, %sub_loop ], [ %f4, %sub_skip ]
  %f5_s = phi float [ %sf5, %sub_loop ], [ %f5, %sub_skip ]
  %f6_s = phi float [ %sf6, %sub_loop ], [ %f6, %sub_skip ]
  %f7_s = phi float [ %sf7, %sub_loop ], [ %f7, %sub_skip ]
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %bi_n = add i32 %bi, 4
  br label %k_loop

store_out:
  br i1 %my_ok, label %w0, label %g_next

w0:
  br i1 %m0_v, label %w0s, label %w1
w0s:
  %bk06 = zext i32 %bk0 to i64
  %act0 = call float @softcap_relu_sqr(float %f0)
  %pew0 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk06
  %ew0  = load float, ptr addrspace(1) %pew0, align 4
  %dn0  = fmul float %f0, %ew0
  %fin0 = select i1 %is_dn, float %dn0, float %act0
  %ym0  = mul i64 %bk06, %M64
  %yo0  = add i64 %ym0, %n64
  %py0  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo0
  store float %fin0, ptr addrspace(1) %py0, align 4
  br label %w1

w1:
  br i1 %m1_v, label %w1s, label %w2
w1s:
  %bk16 = zext i32 %bk1 to i64
  %act1 = call float @softcap_relu_sqr(float %f1)
  %pew1 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk16
  %ew1  = load float, ptr addrspace(1) %pew1, align 4
  %dn1  = fmul float %f1, %ew1
  %fin1 = select i1 %is_dn, float %dn1, float %act1
  %ym1  = mul i64 %bk16, %M64
  %yo1  = add i64 %ym1, %n64
  %py1  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo1
  store float %fin1, ptr addrspace(1) %py1, align 4
  br label %w2

w2:
  br i1 %m2_v, label %w2s, label %w3
w2s:
  %bk26 = zext i32 %bk2 to i64
  %act2 = call float @softcap_relu_sqr(float %f2)
  %pew2 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk26
  %ew2  = load float, ptr addrspace(1) %pew2, align 4
  %dn2  = fmul float %f2, %ew2
  %fin2 = select i1 %is_dn, float %dn2, float %act2
  %ym2  = mul i64 %bk26, %M64
  %yo2  = add i64 %ym2, %n64
  %py2  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo2
  store float %fin2, ptr addrspace(1) %py2, align 4
  br label %w3

w3:
  br i1 %m3_v, label %w3s, label %w4
w3s:
  %bk36 = zext i32 %bk3 to i64
  %act3 = call float @softcap_relu_sqr(float %f3)
  %pew3 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk36
  %ew3  = load float, ptr addrspace(1) %pew3, align 4
  %dn3  = fmul float %f3, %ew3
  %fin3 = select i1 %is_dn, float %dn3, float %act3
  %ym3  = mul i64 %bk36, %M64
  %yo3  = add i64 %ym3, %n64
  %py3  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo3
  store float %fin3, ptr addrspace(1) %py3, align 4
  br label %w4

w4:
  br i1 %m4_v, label %w4s, label %w5
w4s:
  %bk46 = zext i32 %bk4 to i64
  %act4 = call float @softcap_relu_sqr(float %f4)
  %pew4 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk46
  %ew4  = load float, ptr addrspace(1) %pew4, align 4
  %dn4  = fmul float %f4, %ew4
  %fin4 = select i1 %is_dn, float %dn4, float %act4
  %ym4  = mul i64 %bk46, %M64
  %yo4  = add i64 %ym4, %n64
  %py4  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo4
  store float %fin4, ptr addrspace(1) %py4, align 4
  br label %w5

w5:
  br i1 %m5_v, label %w5s, label %w6
w5s:
  %bk56 = zext i32 %bk5 to i64
  %act5 = call float @softcap_relu_sqr(float %f5)
  %pew5 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk56
  %ew5  = load float, ptr addrspace(1) %pew5, align 4
  %dn5  = fmul float %f5, %ew5
  %fin5 = select i1 %is_dn, float %dn5, float %act5
  %ym5  = mul i64 %bk56, %M64
  %yo5  = add i64 %ym5, %n64
  %py5  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo5
  store float %fin5, ptr addrspace(1) %py5, align 4
  br label %w6

w6:
  br i1 %m6_v, label %w6s, label %w7
w6s:
  %bk66 = zext i32 %bk6 to i64
  %act6 = call float @softcap_relu_sqr(float %f6)
  %pew6 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk66
  %ew6  = load float, ptr addrspace(1) %pew6, align 4
  %dn6  = fmul float %f6, %ew6
  %fin6 = select i1 %is_dn, float %dn6, float %act6
  %ym6  = mul i64 %bk66, %M64
  %yo6  = add i64 %ym6, %n64
  %py6  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo6
  store float %fin6, ptr addrspace(1) %py6, align 4
  br label %w7

w7:
  br i1 %m7_v, label %w7s, label %g_next
w7s:
  %bk76 = zext i32 %bk7 to i64
  %act7 = call float @softcap_relu_sqr(float %f7)
  %pew7 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk76
  %ew7  = load float, ptr addrspace(1) %pew7, align 4
  %dn7  = fmul float %f7, %ew7
  %fin7 = select i1 %is_dn, float %dn7, float %act7
  %ym7  = mul i64 %bk76, %M64
  %yo7  = add i64 %ym7, %n64
  %py7  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yo7
  store float %fin7, ptr addrspace(1) %py7, align 4
  br label %g_next

g_next:
  %goff_n = add i32 %goff, 32
  br label %g_outer

exit:
  ret void
}

; ============================================================================
; T14. nano_relu_sqr_fwht128_q8_w32 — Fused relu_sqr(x) + FWHT-128 + Q8_128!
;      Eliminates 32 k_relu dispatches + 11.4 MB d_ff_h R/W at B=8!
;      Grid: total_blks * 32, WG: 32
; ============================================================================
define amdgpu_kernel void @nano_relu_sqr_fwht128_q8_w32(
    ptr addrspace(1) noalias readonly %in_x,
    ptr addrspace(1) noalias readonly %su_f16,
    ptr addrspace(1) noalias writeonly %out_i8,
    ptr addrspace(1) noalias writeonly %out_sc,
    ptr addrspace(1) noalias writeonly %out_sum8,
    i32 %blks_per_tok,
    i32 %total_blks) #1 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gblk = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok   = icmp ult i32 %gblk, %total_blks
  br i1 %ok, label %work, label %exit

work:
  %b_in_tok = urem i32 %gblk, %blks_per_tok
  %gblk64   = zext i32 %gblk to i64
  %bt64     = zext i32 %b_in_tok to i64
  %l4       = shl i32 %lane, 2
  %l4_64    = zext i32 %l4 to i64

  %xoff0 = shl i64 %gblk64, 7
  %xoff  = add i64 %xoff0, %l4_64
  %px    = getelementptr inbounds float, ptr addrspace(1) %in_x, i64 %xoff
  %xv    = load <4 x float>, ptr addrspace(1) %px, align 16
  %x0r   = extractelement <4 x float> %xv, i32 0
  %x1r   = extractelement <4 x float> %xv, i32 1
  %x2r   = extractelement <4 x float> %xv, i32 2
  %x3r   = extractelement <4 x float> %xv, i32 3
  %r0    = call float @softcap_relu_sqr(float %x0r)
  %r1    = call float @softcap_relu_sqr(float %x1r)
  %r2    = call float @softcap_relu_sqr(float %x2r)
  %r3    = call float @softcap_relu_sqr(float %x3r)

  %soff0 = shl i64 %bt64, 7
  %soff  = add i64 %soff0, %l4_64
  %ps    = getelementptr inbounds half, ptr addrspace(1) %su_f16, i64 %soff
  %sh4   = load <4 x half>, ptr addrspace(1) %ps, align 8
  %sf4   = fpext <4 x half> %sh4 to <4 x float>
  %s0f   = extractelement <4 x float> %sf4, i32 0
  %s1f   = extractelement <4 x float> %sf4, i32 1
  %s2f   = extractelement <4 x float> %sf4, i32 2
  %s3f   = extractelement <4 x float> %sf4, i32 3
  %a0    = fmul float %r0, %s0f
  %a1    = fmul float %r1, %s1f
  %a2    = fmul float %r2, %s2f
  %a3    = fmul float %r3, %s3f

  %b0 = fadd float %a0, %a1
  %b1 = fsub float %a0, %a1
  %b2 = fadd float %a2, %a3
  %b3 = fsub float %a2, %a3
  %c0 = fadd float %b0, %b2
  %c1 = fadd float %b1, %b3
  %c2 = fsub float %b0, %b2
  %c3 = fsub float %b1, %b3

  %t0 = and i32 %lane, 1
  %n0 = icmp ne i32 %t0, 0
  %p00 = call float @w32_xor(float %c0, i32 1055)
  %p01 = call float @w32_xor(float %c1, i32 1055)
  %p02 = call float @w32_xor(float %c2, i32 1055)
  %p03 = call float @w32_xor(float %c3, i32 1055)
  %d0a = fadd float %c0, %p00
  %d0s = fsub float %p00, %c0
  %d0  = select i1 %n0, float %d0s, float %d0a
  %d1a = fadd float %c1, %p01
  %d1s = fsub float %p01, %c1
  %d1  = select i1 %n0, float %d1s, float %d1a
  %d2a = fadd float %c2, %p02
  %d2s = fsub float %p02, %c2
  %d2  = select i1 %n0, float %d2s, float %d2a
  %d3a = fadd float %c3, %p03
  %d3s = fsub float %p03, %c3
  %d3  = select i1 %n0, float %d3s, float %d3a

  %t1 = and i32 %lane, 2
  %n1 = icmp ne i32 %t1, 0
  %p10 = call float @w32_xor(float %d0, i32 2079)
  %p11 = call float @w32_xor(float %d1, i32 2079)
  %p12 = call float @w32_xor(float %d2, i32 2079)
  %p13 = call float @w32_xor(float %d3, i32 2079)
  %e0a = fadd float %d0, %p10
  %e0s = fsub float %p10, %d0
  %e0  = select i1 %n1, float %e0s, float %e0a
  %e1a = fadd float %d1, %p11
  %e1s = fsub float %p11, %d1
  %e1  = select i1 %n1, float %e1s, float %e1a
  %e2a = fadd float %d2, %p12
  %e2s = fsub float %p12, %d2
  %e2  = select i1 %n1, float %e2s, float %e2a
  %e3a = fadd float %d3, %p13
  %e3s = fsub float %p13, %d3
  %e3  = select i1 %n1, float %e3s, float %e3a

  %t2 = and i32 %lane, 4
  %n2 = icmp ne i32 %t2, 0
  %p20 = call float @w32_xor(float %e0, i32 4127)
  %p21 = call float @w32_xor(float %e1, i32 4127)
  %p22 = call float @w32_xor(float %e2, i32 4127)
  %p23 = call float @w32_xor(float %e3, i32 4127)
  %f0a = fadd float %e0, %p20
  %f0s = fsub float %p20, %e0
  %f0  = select i1 %n2, float %f0s, float %f0a
  %f1a = fadd float %e1, %p21
  %f1s = fsub float %p21, %e1
  %f1  = select i1 %n2, float %f1s, float %f1a
  %f2a = fadd float %e2, %p22
  %f2s = fsub float %p22, %e2
  %f2  = select i1 %n2, float %f2s, float %f2a
  %f3a = fadd float %e3, %p23
  %f3s = fsub float %p23, %e3
  %f3  = select i1 %n2, float %f3s, float %f3a

  %t3 = and i32 %lane, 8
  %n3 = icmp ne i32 %t3, 0
  %p30 = call float @w32_xor(float %f0, i32 8223)
  %p31 = call float @w32_xor(float %f1, i32 8223)
  %p32 = call float @w32_xor(float %f2, i32 8223)
  %p33 = call float @w32_xor(float %f3, i32 8223)
  %g0a = fadd float %f0, %p30
  %g0s = fsub float %p30, %f0
  %g0  = select i1 %n3, float %g0s, float %g0a
  %g1a = fadd float %f1, %p31
  %g1s = fsub float %p31, %f1
  %g1  = select i1 %n3, float %g1s, float %g1a
  %g2a = fadd float %f2, %p32
  %g2s = fsub float %p32, %f2
  %g2  = select i1 %n3, float %g2s, float %g2a
  %g3a = fadd float %f3, %p33
  %g3s = fsub float %p33, %f3
  %g3  = select i1 %n3, float %g3s, float %g3a

  %t4 = and i32 %lane, 16
  %n4 = icmp ne i32 %t4, 0
  %p40 = call float @w32_xor16(float %g0)
  %p41 = call float @w32_xor16(float %g1)
  %p42 = call float @w32_xor16(float %g2)
  %p43 = call float @w32_xor16(float %g3)
  %h0a = fadd float %g0, %p40
  %h0s = fsub float %p40, %g0
  %h0r = select i1 %n4, float %h0s, float %h0a
  %h1a = fadd float %g1, %p41
  %h1s = fsub float %p41, %g1
  %h1r = select i1 %n4, float %h1s, float %h1a
  %h2a = fadd float %g2, %p42
  %h2s = fsub float %p42, %g2
  %h2r = select i1 %n4, float %h2s, float %h2a
  %h3a = fadd float %g3, %p43
  %h3s = fsub float %p43, %g3
  %h3r = select i1 %n4, float %h3s, float %h3a

  %y0 = fmul float %h0r, 0x3FB6A09E60000000
  %y1 = fmul float %h1r, 0x3FB6A09E60000000
  %y2 = fmul float %h2r, 0x3FB6A09E60000000
  %y3 = fmul float %h3r, 0x3FB6A09E60000000

  %ay0 = call float @llvm.fabs.f32(float %y0)
  %ay1 = call float @llvm.fabs.f32(float %y1)
  %ay2 = call float @llvm.fabs.f32(float %y2)
  %ay3 = call float @llvm.fabs.f32(float %y3)
  %m01 = call float @llvm.maxnum.f32(float %ay0, float %ay1)
  %m23 = call float @llvm.maxnum.f32(float %ay2, float %ay3)
  %ml  = call float @llvm.maxnum.f32(float %m01, float %m23)
  %amax = call float @w32_max(float %ml)

  %sc   = fmul float %amax, 0x3F80204080000000
  %nz   = fcmp ogt float %amax, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amax)
  %inv0 = fmul float 127.0, %rcp
  %inv  = select i1 %nz, float %inv0, float 0.0

  %yf0 = fmul float %y0, %inv
  %yf1 = fmul float %y1, %inv
  %yf2 = fmul float %y2, %inv
  %yf3 = fmul float %y3, %inv
  %qr0 = call float @llvm.rint.f32(float %yf0)
  %qr1 = call float @llvm.rint.f32(float %yf1)
  %qr2 = call float @llvm.rint.f32(float %yf2)
  %qr3 = call float @llvm.rint.f32(float %yf3)
  %qc0a = call float @llvm.maxnum.f32(float %qr0, float -127.0)
  %qc0  = call float @llvm.minnum.f32(float %qc0a, float 127.0)
  %qc1a = call float @llvm.maxnum.f32(float %qr1, float -127.0)
  %qc1  = call float @llvm.minnum.f32(float %qc1a, float 127.0)
  %qc2a = call float @llvm.maxnum.f32(float %qr2, float -127.0)
  %qc2  = call float @llvm.minnum.f32(float %qc2a, float 127.0)
  %qc3a = call float @llvm.maxnum.f32(float %qr3, float -127.0)
  %qc3  = call float @llvm.minnum.f32(float %qc3a, float 127.0)
  %qi0 = fptosi float %qc0 to i32
  %qi1 = fptosi float %qc1 to i32
  %qi2 = fptosi float %qc2 to i32
  %qi3 = fptosi float %qc3 to i32

  %b0m = and i32 %qi0, 255
  %b1m = and i32 %qi1, 255
  %b2m = and i32 %qi2, 255
  %b3m = and i32 %qi3, 255
  %b1s = shl i32 %b1m, 8
  %b2s = shl i32 %b2m, 16
  %b3s = shl i32 %b3m, 24
  %pk01 = or i32 %b0m, %b1s
  %pk23 = or i32 %b2s, %b3s
  %pk   = or i32 %pk01, %pk23
  %pi8 = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %xoff
  store i32 %pk, ptr addrspace(1) %pi8, align 4

  %s01 = add i32 %qi0, %qi1
  %s23 = add i32 %qi2, %qi3
  %sl  = add i32 %s01, %s23
  %sg  = call i32 @w32_sum_i32(i32 %sl)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st_meta, label %exit

st_meta:
  %psc = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %gblk64
  store float %sc, ptr addrspace(1) %psc, align 4
  %sgf = sitofp i32 %sg to float
  %sm8 = fmul float %sgf, 8.0
  %psm = getelementptr inbounds float, ptr addrspace(1) %out_sum8, i64 %gblk64
  store float %sm8, ptr addrspace(1) %psm, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T15. 128-bit MXFP4 Block-32 Helper + Fused up_exps->Q8_32 + 128-bit down_exps!
;      1x global_load_b128 (W_qs) + 1x i8 (W_e) + 2x global_load_b128 (x_i8) +
;      8x chained v_dot4_i32_i8 into 1 i32 -> 4x fewer scale loads & FP ops!
; ============================================================================
@lds_up_q32 = internal addrspace(3) global [4 x [32 x float]] undef, align 16

define internal float @mxfp4_dot_blk32(
    i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3,
    i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3,
    float %d0, ptr addrspace(1) %xi_row, ptr addrspace(1) %xs_row,
    i64 %bi64, float %acc) alwaysinline {
  %k0  = shl i64 %bi64, 5
  %pxl = getelementptr inbounds i8, ptr addrspace(1) %xi_row, i64 %k0
  %pxh = getelementptr inbounds i8, ptr addrspace(1) %pxl, i64 16
  %xl  = load <4 x i32>, ptr addrspace(1) %pxl, align 16
  %xh  = load <4 x i32>, ptr addrspace(1) %pxh, align 16
  %xl0 = extractelement <4 x i32> %xl, i32 0
  %xl1 = extractelement <4 x i32> %xl, i32 1
  %xl2 = extractelement <4 x i32> %xl, i32 2
  %xl3 = extractelement <4 x i32> %xl, i32 3
  %xh0 = extractelement <4 x i32> %xh, i32 0
  %xh1 = extractelement <4 x i32> %xh, i32 1
  %xh2 = extractelement <4 x i32> %xh, i32 2
  %xh3 = extractelement <4 x i32> %xh, i32 3

  %s0  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wl0, i1 true, i32 %xl0, i32 0,   i1 false)
  %s1  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wl1, i1 true, i32 %xl1, i32 %s0, i1 false)
  %s2  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wl2, i1 true, i32 %xl2, i32 %s1, i1 false)
  %s3  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wl3, i1 true, i32 %xl3, i32 %s2, i1 false)
  %s4  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wh0, i1 true, i32 %xh0, i32 %s3, i1 false)
  %s5  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wh1, i1 true, i32 %xh1, i32 %s4, i1 false)
  %s6  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wh2, i1 true, i32 %xh2, i32 %s5, i1 false)
  %s7  = call i32 @llvm.amdgcn.sudot4(i1 true, i32 %wh3, i1 true, i32 %xh3, i32 %s6, i1 false)

  %df  = sitofp i32 %s7 to float
  %ps  = getelementptr inbounds float, ptr addrspace(1) %xs_row, i64 %bi64
  %xs  = load float, ptr addrspace(1) %ps, align 4
  %sc  = fmul float %d0, %xs
  %r   = call float @llvm.fma.f32(float %df, float %sc, float %acc)
  ret float %r
}

define internal float @sub4_sum(float %v) alwaysinline {
  %s1 = call float @w32_xor(float %v, i32 1055)
  %v1 = fadd float %v, %s1
  %s2 = call float @w32_xor(float %v1, i32 2079)
  %v2 = fadd float %v1, %s2
  ret float %v2
}

; ============================================================================
; T16. nano_moe_mxfp4_b1_up_q8_w32 — B=1 128-bit MXFP4 up_exps + Fused Q8_32!
;      32 rows/WG (4 waves x 8 rows/wave, 4 lanes/row x 6 blocks of 16B = 384B).
;      Fuses softcap_relu_sqr + Q8_32 quant directly into h_i8/h_sc (0 d_moe_h traffic!).
;      Grid: (10 * 128) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_b1_up_q8_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias writeonly %out_hi8,
    ptr addrspace(1) noalias writeonly %out_hsc,
    i32 %nrg) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %rg    = urem i32 %gid, %nrg
  %ks    = udiv i32 %gid, %nrg
  %ok    = icmp ult i32 %ks, 10
  br i1 %ok, label %prep, label %exit

prep:
  %rw_in = lshr i32 %lane, 2
  %sub   = and i32 %lane, 3
  %w8    = shl i32 %wave, 3
  %r32   = add i32 %w8, %rw_in
  %rg32  = shl i32 %rg, 5
  %row   = add i32 %rg32, %r32
  %ks64  = zext i32 %ks to i64
  %row64 = zext i32 %row to i64
  %rg64  = zext i32 %rg to i64
  %nrg64 = zext i32 %nrg to i64
  %ff64  = shl i64 %nrg64, 5
  %qes   = mul i64 %nrg64, 12288
  %ees   = mul i64 %nrg64, 768
  %peid  = getelementptr inbounds i32, ptr addrspace(1) %eids, i64 %ks64
  %eid   = load i32, ptr addrspace(1) %peid, align 4
  %eid64 = zext i32 %eid to i64
  %qeoff = mul i64 %eid64, %qes
  %qroff = mul i64 %row64, 384
  %qoff  = add i64 %qeoff, %qroff
  %wq_r  = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff = mul i64 %eid64, %ees
  %eroff = mul i64 %row64, 24
  %eoff  = add i64 %eeoff, %eroff
  %we_r  = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff
  br label %loop

loop:
  %bi  = phi i32   [ %sub, %prep ], [ %bi_n, %loop ]
  %acc = phi float [ 0.0, %prep ],  [ %acc_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %bo16 = shl i64 %bi64, 4
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %bo16
  %qv   = load <4 x i32>, ptr addrspace(1) %pq, align 16
  %q0   = extractelement <4 x i32> %qv, i32 0
  %q1   = extractelement <4 x i32> %qv, i32 1
  %q2   = extractelement <4 x i32> %qv, i32 2
  %q3   = extractelement <4 x i32> %qv, i32 3
  %l0   = and i32 %q0, 252645135
  %l1   = and i32 %q1, 252645135
  %l2   = and i32 %q2, 252645135
  %l3   = and i32 %q3, 252645135
  %h0s  = lshr i32 %q0, 4
  %h1s  = lshr i32 %q1, 4
  %h2s  = lshr i32 %q2, 4
  %h3s  = lshr i32 %q3, 4
  %h0   = and i32 %h0s, 252645135
  %h1   = and i32 %h1s, 252645135
  %h2   = and i32 %h2s, 252645135
  %h3   = and i32 %h3s, 252645135
  %wl0  = call i32 @mxfp4_unpack4_i8(i32 %l0)
  %wl1  = call i32 @mxfp4_unpack4_i8(i32 %l1)
  %wl2  = call i32 @mxfp4_unpack4_i8(i32 %l2)
  %wl3  = call i32 @mxfp4_unpack4_i8(i32 %l3)
  %wh0  = call i32 @mxfp4_unpack4_i8(i32 %h0)
  %wh1  = call i32 @mxfp4_unpack4_i8(i32 %h1)
  %wh2  = call i32 @mxfp4_unpack4_i8(i32 %h2)
  %wh3  = call i32 @mxfp4_unpack4_i8(i32 %h3)
  %acc_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3,
                                       i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3,
                                       float %d0, ptr addrspace(1) %x_i8, ptr addrspace(1) %x_sc,
                                       i64 %bi64, float %acc)
  %bi_n = add i32 %bi, 4
  %more = icmp ult i32 %bi_n, 24
  br i1 %more, label %loop, label %red

red:
  %sum  = call float @sub4_sum(float %acc_n)
  %is0  = icmp eq i32 %sub, 0
  br i1 %is0, label %st_lds, label %sync_q

st_lds:
  %shlf = fmul float %sum, 0.5
  %act  = call float @softcap_relu_sqr(float %shlf)
  %r32_64 = zext i32 %r32 to i64
  %pl   = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 0, i64 %r32_64
  store float %act, ptr addrspace(3) %pl, align 4
  br label %sync_q

sync_q:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %isw0 = icmp eq i32 %wave, 0
  br i1 %isw0, label %quant, label %exit

quant:
  %l64  = zext i32 %lane to i64
  %plq  = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 0, i64 %l64
  %xv   = load float, ptr addrspace(3) %plq, align 4
  %amax = call float @w32_max(float %xv)
  %sc   = fmul float %amax, 0x3F80204080000000
  %nz   = fcmp ogt float %amax, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amax)
  %inv0 = fmul float 127.0, %rcp
  %inv  = select i1 %nz, float %inv0, float 0.0
  %xf   = fmul float %xv, %inv
  %qr   = call float @llvm.rint.f32(float %xf)
  %qc   = call float @llvm.minnum.f32(float %qr, float 127.0)
  %qi   = fptosi float %qc to i32
  %qb   = trunc i32 %qi to i8
  %io0  = mul i64 %ks64, %ff64
  %io1  = shl i64 %rg64, 5
  %io2  = add i64 %io0, %io1
  %io   = add i64 %io2, %l64
  %pi8  = getelementptr inbounds i8, ptr addrspace(1) %out_hi8, i64 %io
  store i8 %qb, ptr addrspace(1) %pi8, align 1
  %il0  = icmp eq i32 %lane, 0
  br i1 %il0, label %st_sc, label %exit

st_sc:
  %so0  = mul i64 %ks64, %nrg64
  %so   = add i64 %so0, %rg64
  %psc  = getelementptr inbounds float, ptr addrspace(1) %out_hsc, i64 %so
  store float %sc, ptr addrspace(1) %psc, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T17. nano_moe_mxfp4_grp_up_q8_w32 — B=2..15 Grouped 128-bit up_exps + Fused Q8_32!
;      EXACT same 4-lane block order as b1_up_q8 -> 100% bit-exact B=1 vs B=2..15!
;      Grid: (max_u * 128) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_grp_up_q8_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %x_i8,
    ptr addrspace(1) noalias readonly %x_sc,
    ptr addrspace(1) noalias readonly %plan_eids,
    ptr addrspace(1) noalias readonly %plan_off,
    ptr addrspace(1) noalias readonly %plan_cnt,
    ptr addrspace(1) noalias readonly %plan_bks,
    ptr addrspace(1) noalias readonly %plan_meta,
    ptr addrspace(1) noalias writeonly %out_hi8,
    ptr addrspace(1) noalias writeonly %out_hsc,
    i32 %nrg) #0 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x()
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %rg     = urem i32 %gid, %nrg
  %u      = udiv i32 %gid, %nrg
  %n_uniq = load i32, ptr addrspace(1) %plan_meta, align 4
  %ok     = icmp ult i32 %u, %n_uniq
  br i1 %ok, label %prep, label %exit

prep:
  %rw_in  = lshr i32 %lane, 2
  %sub    = and i32 %lane, 3
  %w8     = shl i32 %wave, 3
  %r32    = add i32 %w8, %rw_in
  %r32_64 = zext i32 %r32 to i64
  %rg32   = shl i32 %rg, 5
  %row    = add i32 %rg32, %r32
  %u64    = zext i32 %u to i64
  %row64  = zext i32 %row to i64
  %rg64   = zext i32 %rg to i64
  %nrg64  = zext i32 %nrg to i64
  %ff64   = shl i64 %nrg64, 5
  %qes    = mul i64 %nrg64, 12288
  %ees    = mul i64 %nrg64, 768
  %l64    = zext i32 %lane to i64
  %is_s0  = icmp eq i32 %sub, 0
  %is_w0  = icmp eq i32 %wave, 0
  %is_l0  = icmp eq i32 %lane, 0

  %peid   = getelementptr inbounds i32, ptr addrspace(1) %plan_eids, i64 %u64
  %eid    = load i32, ptr addrspace(1) %peid, align 4
  %poff   = getelementptr inbounds i32, ptr addrspace(1) %plan_off, i64 %u64
  %p0     = load i32, ptr addrspace(1) %poff, align 4
  %pcnt   = getelementptr inbounds i32, ptr addrspace(1) %plan_cnt, i64 %u64
  %cnt    = load i32, ptr addrspace(1) %pcnt, align 4
  %eid64  = zext i32 %eid to i64

  %qeoff  = mul i64 %eid64, %qes
  %qroff  = mul i64 %row64, 384
  %qoff   = add i64 %qeoff, %qroff
  %wq_r   = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff  = mul i64 %eid64, %ees
  %eroff  = mul i64 %row64, 24
  %eoff   = add i64 %eeoff, %eroff
  %we_r   = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff
  br label %g_outer

g_outer:
  %goff = phi i32 [ 0, %prep ], [ %goff_n, %g_next ]
  %gok  = icmp ult i32 %goff, %cnt
  br i1 %gok, label %g_prep, label %exit

g_prep:
  %grem = sub i32 %cnt, %goff
  %gc   = icmp ult i32 %grem, 4
  %gn   = select i1 %gc, i32 %grem, i32 4
  %base = add i32 %p0, %goff
  %is1  = icmp eq i32 %gn, 1
  br i1 %is1, label %k1_prep, label %k4_prep

k1_prep:
  %a0_1  = zext i32 %base to i64
  %pb0_1 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a0_1
  %bk0_1 = load i32, ptr addrspace(1) %pb0_1, align 4
  %t0_1  = udiv i32 %bk0_1, 10
  %x064  = zext i32 %t0_1 to i64
  %xio0  = mul i64 %x064, 768
  %xso0  = mul i64 %x064, 24
  %xi0_1 = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xio0
  %xs0_1 = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xso0
  br label %k1_loop

k1_loop:
  %bi1  = phi i32   [ %sub, %k1_prep ], [ %bi1_n, %k1_loop ]
  %ac1  = phi float [ 0.0, %k1_prep ],  [ %ac1_n, %k1_loop ]
  %b164 = zext i32 %bi1 to i64
  %pe1  = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %b164
  %eb1  = load i8, ptr addrspace(1) %pe1, align 1
  %d1   = call float @e8m0_to_f32(i8 %eb1)
  %q1o  = shl i64 %b164, 4
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %q1o
  %qv1  = load <4 x i32>, ptr addrspace(1) %pq1, align 16
  %q10  = extractelement <4 x i32> %qv1, i32 0
  %q11  = extractelement <4 x i32> %qv1, i32 1
  %q12  = extractelement <4 x i32> %qv1, i32 2
  %q13  = extractelement <4 x i32> %qv1, i32 3
  %l10  = and i32 %q10, 252645135
  %l11  = and i32 %q11, 252645135
  %l12  = and i32 %q12, 252645135
  %l13  = and i32 %q13, 252645135
  %h10s = lshr i32 %q10, 4
  %h11s = lshr i32 %q11, 4
  %h12s = lshr i32 %q12, 4
  %h13s = lshr i32 %q13, 4
  %h10  = and i32 %h10s, 252645135
  %h11  = and i32 %h11s, 252645135
  %h12  = and i32 %h12s, 252645135
  %h13  = and i32 %h13s, 252645135
  %wl10 = call i32 @mxfp4_unpack4_i8(i32 %l10)
  %wl11 = call i32 @mxfp4_unpack4_i8(i32 %l11)
  %wl12 = call i32 @mxfp4_unpack4_i8(i32 %l12)
  %wl13 = call i32 @mxfp4_unpack4_i8(i32 %l13)
  %wh10 = call i32 @mxfp4_unpack4_i8(i32 %h10)
  %wh11 = call i32 @mxfp4_unpack4_i8(i32 %h11)
  %wh12 = call i32 @mxfp4_unpack4_i8(i32 %h12)
  %wh13 = call i32 @mxfp4_unpack4_i8(i32 %h13)
  %ac1_n = call float @mxfp4_dot_blk32(i32 %wl10, i32 %wl11, i32 %wl12, i32 %wl13,
                                       i32 %wh10, i32 %wh11, i32 %wh12, i32 %wh13,
                                       float %d1, ptr addrspace(1) %xi0_1, ptr addrspace(1) %xs0_1,
                                       i64 %b164, float %ac1)
  %bi1_n = add i32 %bi1, 4
  %m1    = icmp ult i32 %bi1_n, 24
  br i1 %m1, label %k1_loop, label %k1_red

k1_red:
  %ts1  = call float @sub4_sum(float %ac1_n)
  br i1 %is_s0, label %k1_lds, label %k1_sync

k1_lds:
  %ts1h = fmul float %ts1, 0.5
  %act1 = call float @softcap_relu_sqr(float %ts1h)
  %pl1  = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 0, i64 %r32_64
  store float %act1, ptr addrspace(3) %pl1, align 4
  br label %k1_sync

k1_sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %is_w0, label %k1_q, label %g_next

k1_q:
  %pl1q  = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 0, i64 %l64
  %xv1   = load float, ptr addrspace(3) %pl1q, align 4
  %am1   = call float @w32_max(float %xv1)
  %sc1   = fmul float %am1, 0x3F80204080000000
  %nz1   = fcmp ogt float %am1, 0.0
  %rc1   = call float @llvm.amdgcn.rcp.f32(float %am1)
  %iv1a  = fmul float 127.0, %rc1
  %iv1   = select i1 %nz1, float %iv1a, float 0.0
  %xf1   = fmul float %xv1, %iv1
  %qr1   = call float @llvm.rint.f32(float %xf1)
  %qc1   = call float @llvm.minnum.f32(float %qr1, float 127.0)
  %qi1   = fptosi float %qc1 to i32
  %qb1   = trunc i32 %qi1 to i8
  %bk164 = zext i32 %bk0_1 to i64
  %io1a  = mul i64 %bk164, %ff64
  %io1b  = shl i64 %rg64, 5
  %io1c  = add i64 %io1a, %io1b
  %io1   = add i64 %io1c, %l64
  %pi8_1 = getelementptr inbounds i8, ptr addrspace(1) %out_hi8, i64 %io1
  store i8 %qb1, ptr addrspace(1) %pi8_1, align 1
  br i1 %is_l0, label %k1_sc, label %g_next

k1_sc:
  %so1a  = mul i64 %bk164, %nrg64
  %so1   = add i64 %so1a, %rg64
  %psc1  = getelementptr inbounds float, ptr addrspace(1) %out_hsc, i64 %so1
  store float %sc1, ptr addrspace(1) %psc1, align 4
  br label %g_next

k4_prep:
  %gnm1 = sub i32 %gn, 1
  %c1  = icmp ult i32 1, %gn
  %i1  = select i1 %c1, i32 1, i32 %gnm1
  %c2  = icmp ult i32 2, %gn
  %i2  = select i1 %c2, i32 2, i32 %gnm1
  %c3  = icmp ult i32 3, %gn
  %i3  = select i1 %c3, i32 3, i32 %gnm1

  %a0i = zext i32 %base to i64
  %pb0 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a0i
  %bk0 = load i32, ptr addrspace(1) %pb0, align 4
  %a1r = add i32 %base, %i1
  %a1i = zext i32 %a1r to i64
  %pb1 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a1i
  %bk1 = load i32, ptr addrspace(1) %pb1, align 4
  %a2r = add i32 %base, %i2
  %a2i = zext i32 %a2r to i64
  %pb2 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a2i
  %bk2 = load i32, ptr addrspace(1) %pb2, align 4
  %a3r = add i32 %base, %i3
  %a3i = zext i32 %a3r to i64
  %pb3 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a3i
  %bk3 = load i32, ptr addrspace(1) %pb3, align 4

  %t0d   = udiv i32 %bk0, 10
  %x0_64 = zext i32 %t0d to i64
  %xi0_o = mul i64 %x0_64, 768
  %xs0_o = mul i64 %x0_64, 24
  %xi0   = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi0_o
  %xs0   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs0_o

  %t1d   = udiv i32 %bk1, 10
  %x1_64 = zext i32 %t1d to i64
  %xi1_o = mul i64 %x1_64, 768
  %xs1_o = mul i64 %x1_64, 24
  %xi1   = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi1_o
  %xs1   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs1_o

  %t2d   = udiv i32 %bk2, 10
  %x2_64 = zext i32 %t2d to i64
  %xi2_o = mul i64 %x2_64, 768
  %xs2_o = mul i64 %x2_64, 24
  %xi2   = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi2_o
  %xs2   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs2_o

  %t3d   = udiv i32 %bk3, 10
  %x3_64 = zext i32 %t3d to i64
  %xi3_o = mul i64 %x3_64, 768
  %xs3_o = mul i64 %x3_64, 24
  %xi3   = getelementptr inbounds i8,    ptr addrspace(1) %x_i8, i64 %xi3_o
  %xs3   = getelementptr inbounds float, ptr addrspace(1) %x_sc, i64 %xs3_o
  br label %k4_loop

k4_loop:
  %bi = phi i32   [ %sub, %k4_prep ], [ %bi_n, %k4_loop ]
  %a0 = phi float [ 0.0, %k4_prep ],  [ %a0_n, %k4_loop ]
  %a1 = phi float [ 0.0, %k4_prep ],  [ %a1_n, %k4_loop ]
  %a2 = phi float [ 0.0, %k4_prep ],  [ %a2_n, %k4_loop ]
  %a3 = phi float [ 0.0, %k4_prep ],  [ %a3_n, %k4_loop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %bo16 = shl i64 %bi64, 4
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %bo16
  %qv   = load <4 x i32>, ptr addrspace(1) %pq, align 16
  %q0   = extractelement <4 x i32> %qv, i32 0
  %q1   = extractelement <4 x i32> %qv, i32 1
  %q2   = extractelement <4 x i32> %qv, i32 2
  %q3   = extractelement <4 x i32> %qv, i32 3
  %l0   = and i32 %q0, 252645135
  %l1   = and i32 %q1, 252645135
  %l2   = and i32 %q2, 252645135
  %l3   = and i32 %q3, 252645135
  %h0s  = lshr i32 %q0, 4
  %h1s  = lshr i32 %q1, 4
  %h2s  = lshr i32 %q2, 4
  %h3s  = lshr i32 %q3, 4
  %h0   = and i32 %h0s, 252645135
  %h1   = and i32 %h1s, 252645135
  %h2   = and i32 %h2s, 252645135
  %h3   = and i32 %h3s, 252645135
  %wl0  = call i32 @mxfp4_unpack4_i8(i32 %l0)
  %wl1  = call i32 @mxfp4_unpack4_i8(i32 %l1)
  %wl2  = call i32 @mxfp4_unpack4_i8(i32 %l2)
  %wl3  = call i32 @mxfp4_unpack4_i8(i32 %l3)
  %wh0  = call i32 @mxfp4_unpack4_i8(i32 %h0)
  %wh1  = call i32 @mxfp4_unpack4_i8(i32 %h1)
  %wh2  = call i32 @mxfp4_unpack4_i8(i32 %h2)
  %wh3  = call i32 @mxfp4_unpack4_i8(i32 %h3)
  %a0_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, i64 %bi64, float %a0)
  %a1_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi1, ptr addrspace(1) %xs1, i64 %bi64, float %a1)
  %a2_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi2, ptr addrspace(1) %xs2, i64 %bi64, float %a2)
  %a3_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi3, ptr addrspace(1) %xs3, i64 %bi64, float %a3)
  %bi_n = add i32 %bi, 4
  %more = icmp ult i32 %bi_n, 24
  br i1 %more, label %k4_loop, label %k4_red

k4_red:
  %t0 = call float @sub4_sum(float %a0_n)
  %t1 = call float @sub4_sum(float %a1_n)
  %t2 = call float @sub4_sum(float %a2_n)
  %t3 = call float @sub4_sum(float %a3_n)
  br i1 %is_s0, label %k4_lds, label %k4_sync

k4_lds:
  %t0h = fmul float %t0, 0.5
  %t1h = fmul float %t1, 0.5
  %t2h = fmul float %t2, 0.5
  %t3h = fmul float %t3, 0.5
  %ac0 = call float @softcap_relu_sqr(float %t0h)
  %ac1v = call float @softcap_relu_sqr(float %t1h)
  %ac2 = call float @softcap_relu_sqr(float %t2h)
  %ac3 = call float @softcap_relu_sqr(float %t3h)
  %p40 = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 0, i64 %r32_64
  %p41 = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 1, i64 %r32_64
  %p42 = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 2, i64 %r32_64
  %p43 = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 3, i64 %r32_64
  store float %ac0,  ptr addrspace(3) %p40, align 4
  store float %ac1v, ptr addrspace(3) %p41, align 4
  store float %ac2,  ptr addrspace(3) %p42, align 4
  store float %ac3,  ptr addrspace(3) %p43, align 4
  br label %k4_sync

k4_sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  br i1 %is_w0, label %q4_loop, label %g_next

q4_loop:
  %wi = phi i32 [ 0, %k4_sync ], [ %wi_n, %q4_next ]
  %wc = icmp ult i32 %wi, %gn
  br i1 %wc, label %q4_body, label %g_next

q4_body:
  %wi64  = zext i32 %wi to i64
  %plq4  = getelementptr inbounds [4 x [32 x float]], ptr addrspace(3) @lds_up_q32, i64 0, i64 %wi64, i64 %l64
  %xv4   = load float, ptr addrspace(3) %plq4, align 4
  %am4   = call float @w32_max(float %xv4)
  %sc4   = fmul float %am4, 0x3F80204080000000
  %nz4   = fcmp ogt float %am4, 0.0
  %rc4   = call float @llvm.amdgcn.rcp.f32(float %am4)
  %iv4a  = fmul float 127.0, %rc4
  %iv4   = select i1 %nz4, float %iv4a, float 0.0
  %xf4   = fmul float %xv4, %iv4
  %qr4   = call float @llvm.rint.f32(float %xf4)
  %qc4   = call float @llvm.minnum.f32(float %qr4, float 127.0)
  %qi4   = fptosi float %qc4 to i32
  %qb4   = trunc i32 %qi4 to i8
  %e1    = icmp eq i32 %wi, 1
  %k01   = select i1 %e1, i32 %bk1, i32 %bk0
  %e2    = icmp eq i32 %wi, 2
  %k02   = select i1 %e2, i32 %bk2, i32 %k01
  %e3    = icmp eq i32 %wi, 3
  %wbk   = select i1 %e3, i32 %bk3, i32 %k02
  %wbk64 = zext i32 %wbk to i64
  %io4a  = mul i64 %wbk64, %ff64
  %io4b  = shl i64 %rg64, 5
  %io4c  = add i64 %io4a, %io4b
  %io4   = add i64 %io4c, %l64
  %pi8_4 = getelementptr inbounds i8, ptr addrspace(1) %out_hi8, i64 %io4
  store i8 %qb4, ptr addrspace(1) %pi8_4, align 1
  br i1 %is_l0, label %q4_sc, label %q4_next

q4_sc:
  %so4a  = mul i64 %wbk64, %nrg64
  %so4   = add i64 %so4a, %rg64
  %psc4  = getelementptr inbounds float, ptr addrspace(1) %out_hsc, i64 %so4
  store float %sc4, ptr addrspace(1) %psc4, align 4
  br label %q4_next

q4_next:
  %wi_n  = add i32 %wi, 1
  br label %q4_loop

g_next:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %goff_n = add i32 %goff, 4
  br label %g_outer

exit:
  ret void
}

; ============================================================================
; T18. nano_moe_mxfp4_b1_dn128_w32 — B=1 128-bit MXFP4 down_exps + 10-exp sum!
;      4 rows/WG, 32 lanes/row x 4 blocks of 16B = 512B/wave coalesced b128!
;      Grid: 192 * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_b1_dn128_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %h_i8,
    ptr addrspace(1) noalias readonly %h_sc,
    ptr addrspace(1) noalias readonly %eids,
    ptr addrspace(1) noalias readonly %ews,
    ptr addrspace(1) noalias writeonly %lat_acc,
    i32 %nrg) #3 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %row0  = shl i32 %gid, 2
  %row   = add i32 %row0, %wave
  %ok    = icmp ult i32 %row, 768
  br i1 %ok, label %prep, label %exit

prep:
  %row64 = zext i32 %row to i64
  %nrg64 = zext i32 %nrg to i64
  %ff64  = shl i64 %nrg64, 5
  %qrs   = shl i64 %nrg64, 4
  %qes   = mul i64 %nrg64, 12288
  %ees   = mul i64 %nrg64, 768
  %qroff = mul i64 %row64, %qrs
  %eroff = mul i64 %row64, %nrg64
  br label %kloop

kloop:
  %ks  = phi i32   [ 0, %prep ], [ %ks_n, %knext ]
  %tot = phi float [ 0.0, %prep ], [ %tot_n, %knext ]
  %kc  = icmp ult i32 %ks, 10
  br i1 %kc, label %kprep, label %done

kprep:
  %ks64  = zext i32 %ks to i64
  %peid  = getelementptr inbounds i32,   ptr addrspace(1) %eids, i64 %ks64
  %pew   = getelementptr inbounds float, ptr addrspace(1) %ews,  i64 %ks64
  %eid   = load i32,   ptr addrspace(1) %peid, align 4
  %ew    = load float, ptr addrspace(1) %pew,  align 4
  %eid64 = zext i32 %eid to i64
  %qeoff = mul i64 %eid64, %qes
  %qoff  = add i64 %qeoff, %qroff
  %wq_r  = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff = mul i64 %eid64, %ees
  %eoff  = add i64 %eeoff, %eroff
  %we_r  = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff
  %hoff  = mul i64 %ks64, %ff64
  %hso   = mul i64 %ks64, %nrg64
  %hi_r  = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %hoff
  %hs_r  = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %hso
  br label %bloop

bloop:
  %bi  = phi i32   [ %lane, %kprep ], [ %bi_n, %bloop ]
  %acc = phi float [ 0.0, %kprep ],   [ %acc_n, %bloop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %bo16 = shl i64 %bi64, 4
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %bo16
  %qv   = load <4 x i32>, ptr addrspace(1) %pq, align 16
  %q0   = extractelement <4 x i32> %qv, i32 0
  %q1   = extractelement <4 x i32> %qv, i32 1
  %q2   = extractelement <4 x i32> %qv, i32 2
  %q3   = extractelement <4 x i32> %qv, i32 3
  %l0   = and i32 %q0, 252645135
  %l1   = and i32 %q1, 252645135
  %l2   = and i32 %q2, 252645135
  %l3   = and i32 %q3, 252645135
  %h0s  = lshr i32 %q0, 4
  %h1s  = lshr i32 %q1, 4
  %h2s  = lshr i32 %q2, 4
  %h3s  = lshr i32 %q3, 4
  %h0   = and i32 %h0s, 252645135
  %h1   = and i32 %h1s, 252645135
  %h2   = and i32 %h2s, 252645135
  %h3   = and i32 %h3s, 252645135
  %wl0  = call i32 @mxfp4_unpack4_i8(i32 %l0)
  %wl1  = call i32 @mxfp4_unpack4_i8(i32 %l1)
  %wl2  = call i32 @mxfp4_unpack4_i8(i32 %l2)
  %wl3  = call i32 @mxfp4_unpack4_i8(i32 %l3)
  %wh0  = call i32 @mxfp4_unpack4_i8(i32 %h0)
  %wh1  = call i32 @mxfp4_unpack4_i8(i32 %h1)
  %wh2  = call i32 @mxfp4_unpack4_i8(i32 %h2)
  %wh3  = call i32 @mxfp4_unpack4_i8(i32 %h3)
  %acc_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3,
                                       i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3,
                                       float %d0, ptr addrspace(1) %hi_r, ptr addrspace(1) %hs_r,
                                       i64 %bi64, float %acc)
  %bi_n = add i32 %bi, 32
  %more = icmp ult i32 %bi_n, %nrg
  br i1 %more, label %bloop, label %knext

knext:
  %sum   = call float @w32_sum(float %acc_n)
  %shlf  = fmul float %sum, 0.5
  %wsum  = fmul float %shlf, %ew
  %tot_n = fadd float %tot, %wsum
  %ks_n  = add i32 %ks, 1
  br label %kloop

done:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit

st:
  %py  = getelementptr inbounds float, ptr addrspace(1) %lat_acc, i64 %row64
  store float %tot, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; T19. nano_moe_mxfp4_grp_dn128_w32 — B=2..15 Grouped 128-bit MXFP4 down_exps!
;      EXACT same 32-lane block order as b1_dn128 -> 100% bit-exact parity!
;      Grid: (max_u * 192) * 128, WG: 128
; ============================================================================
define amdgpu_kernel void @nano_moe_mxfp4_grp_dn128_w32(
    ptr addrspace(1) noalias readonly %W_qs,
    ptr addrspace(1) noalias readonly %W_e,
    ptr addrspace(1) noalias readonly %h_i8,
    ptr addrspace(1) noalias readonly %h_sc,
    ptr addrspace(1) noalias readonly %ews,
    ptr addrspace(1) noalias readonly %plan_eids,
    ptr addrspace(1) noalias readonly %plan_off,
    ptr addrspace(1) noalias readonly %plan_cnt,
    ptr addrspace(1) noalias readonly %plan_bks,
    ptr addrspace(1) noalias readonly %plan_meta,
    ptr addrspace(1) noalias writeonly %y_buf,
    i32 %nrg) #0 {
entry:
  %tid    = call i32 @llvm.amdgcn.workitem.id.x()
  %gid    = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave   = lshr i32 %tid, 5
  %lane   = and i32 %tid, 31
  %u      = udiv i32 %gid, 192
  %rg     = urem i32 %gid, 192
  %n_uniq = load i32, ptr addrspace(1) %plan_meta, align 4
  %ok     = icmp ult i32 %u, %n_uniq
  br i1 %ok, label %prep, label %exit

prep:
  %row0   = shl i32 %rg, 2
  %row    = add i32 %row0, %wave
  %u64    = zext i32 %u to i64
  %row64  = zext i32 %row to i64
  %nrg64  = zext i32 %nrg to i64
  %ff64   = shl i64 %nrg64, 5
  %qrs    = shl i64 %nrg64, 4
  %qes    = mul i64 %nrg64, 12288
  %ees    = mul i64 %nrg64, 768
  %is_l0  = icmp eq i32 %lane, 0

  %peid   = getelementptr inbounds i32, ptr addrspace(1) %plan_eids, i64 %u64
  %eid    = load i32, ptr addrspace(1) %peid, align 4
  %poff   = getelementptr inbounds i32, ptr addrspace(1) %plan_off, i64 %u64
  %p0     = load i32, ptr addrspace(1) %poff, align 4
  %pcnt   = getelementptr inbounds i32, ptr addrspace(1) %plan_cnt, i64 %u64
  %cnt    = load i32, ptr addrspace(1) %pcnt, align 4
  %eid64  = zext i32 %eid to i64

  %qeoff  = mul i64 %eid64, %qes
  %qroff  = mul i64 %row64, %qrs
  %qoff   = add i64 %qeoff, %qroff
  %wq_r   = getelementptr inbounds i8, ptr addrspace(1) %W_qs, i64 %qoff
  %eeoff  = mul i64 %eid64, %ees
  %eroff  = mul i64 %row64, %nrg64
  %eoff   = add i64 %eeoff, %eroff
  %we_r   = getelementptr inbounds i8, ptr addrspace(1) %W_e, i64 %eoff
  br label %g_outer

g_outer:
  %goff = phi i32 [ 0, %prep ], [ %goff_n, %g_next ]
  %gok  = icmp ult i32 %goff, %cnt
  br i1 %gok, label %g_prep, label %exit

g_prep:
  %grem = sub i32 %cnt, %goff
  %gc   = icmp ult i32 %grem, 4
  %gn   = select i1 %gc, i32 %grem, i32 4
  %base = add i32 %p0, %goff
  %is1  = icmp eq i32 %gn, 1
  br i1 %is1, label %k1_prep, label %k4_prep

k1_prep:
  %a0_1  = zext i32 %base to i64
  %pb0_1 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a0_1
  %bk0_1 = load i32, ptr addrspace(1) %pb0_1, align 4
  %bk164 = zext i32 %bk0_1 to i64
  %xio0  = mul i64 %bk164, %ff64
  %xso0  = mul i64 %bk164, %nrg64
  %xi0_1 = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %xio0
  %xs0_1 = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %xso0
  br label %k1_loop

k1_loop:
  %bi1  = phi i32   [ %lane, %k1_prep ], [ %bi1_n, %k1_loop ]
  %ac1  = phi float [ 0.0, %k1_prep ],   [ %ac1_n, %k1_loop ]
  %b164 = zext i32 %bi1 to i64
  %pe1  = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %b164
  %eb1  = load i8, ptr addrspace(1) %pe1, align 1
  %d1   = call float @e8m0_to_f32(i8 %eb1)
  %q1o  = shl i64 %b164, 4
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %q1o
  %qv1  = load <4 x i32>, ptr addrspace(1) %pq1, align 16
  %q10  = extractelement <4 x i32> %qv1, i32 0
  %q11  = extractelement <4 x i32> %qv1, i32 1
  %q12  = extractelement <4 x i32> %qv1, i32 2
  %q13  = extractelement <4 x i32> %qv1, i32 3
  %l10  = and i32 %q10, 252645135
  %l11  = and i32 %q11, 252645135
  %l12  = and i32 %q12, 252645135
  %l13  = and i32 %q13, 252645135
  %h10s = lshr i32 %q10, 4
  %h11s = lshr i32 %q11, 4
  %h12s = lshr i32 %q12, 4
  %h13s = lshr i32 %q13, 4
  %h10  = and i32 %h10s, 252645135
  %h11  = and i32 %h11s, 252645135
  %h12  = and i32 %h12s, 252645135
  %h13  = and i32 %h13s, 252645135
  %wl10 = call i32 @mxfp4_unpack4_i8(i32 %l10)
  %wl11 = call i32 @mxfp4_unpack4_i8(i32 %l11)
  %wl12 = call i32 @mxfp4_unpack4_i8(i32 %l12)
  %wl13 = call i32 @mxfp4_unpack4_i8(i32 %l13)
  %wh10 = call i32 @mxfp4_unpack4_i8(i32 %h10)
  %wh11 = call i32 @mxfp4_unpack4_i8(i32 %h11)
  %wh12 = call i32 @mxfp4_unpack4_i8(i32 %h12)
  %wh13 = call i32 @mxfp4_unpack4_i8(i32 %h13)
  %ac1_n = call float @mxfp4_dot_blk32(i32 %wl10, i32 %wl11, i32 %wl12, i32 %wl13,
                                       i32 %wh10, i32 %wh11, i32 %wh12, i32 %wh13,
                                       float %d1, ptr addrspace(1) %xi0_1, ptr addrspace(1) %xs0_1,
                                       i64 %b164, float %ac1)
  %bi1_n = add i32 %bi1, 32
  %m1    = icmp ult i32 %bi1_n, %nrg
  br i1 %m1, label %k1_loop, label %k1_red

k1_red:
  %ts1  = call float @w32_sum(float %ac1_n)
  br i1 %is_l0, label %k1_st, label %g_next

k1_st:
  %ts1h = fmul float %ts1, 0.5
  %pew1 = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %bk164
  %ew1  = load float, ptr addrspace(1) %pew1, align 4
  %dn1  = fmul float %ts1h, %ew1
  %y1a  = mul i64 %bk164, 768
  %y1o  = add i64 %y1a, %row64
  %py1  = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %y1o
  store float %dn1, ptr addrspace(1) %py1, align 4
  br label %g_next

k4_prep:
  %gnm1 = sub i32 %gn, 1
  %c1  = icmp ult i32 1, %gn
  %i1  = select i1 %c1, i32 1, i32 %gnm1
  %c2  = icmp ult i32 2, %gn
  %i2  = select i1 %c2, i32 2, i32 %gnm1
  %c3  = icmp ult i32 3, %gn
  %i3  = select i1 %c3, i32 3, i32 %gnm1

  %a0i = zext i32 %base to i64
  %pb0 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a0i
  %bk0 = load i32, ptr addrspace(1) %pb0, align 4
  %a1r = add i32 %base, %i1
  %a1i = zext i32 %a1r to i64
  %pb1 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a1i
  %bk1 = load i32, ptr addrspace(1) %pb1, align 4
  %a2r = add i32 %base, %i2
  %a2i = zext i32 %a2r to i64
  %pb2 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a2i
  %bk2 = load i32, ptr addrspace(1) %pb2, align 4
  %a3r = add i32 %base, %i3
  %a3i = zext i32 %a3r to i64
  %pb3 = getelementptr inbounds i32, ptr addrspace(1) %plan_bks, i64 %a3i
  %bk3 = load i32, ptr addrspace(1) %pb3, align 4

  %x0_64 = zext i32 %bk0 to i64
  %xi0_o = mul i64 %x0_64, %ff64
  %xs0_o = mul i64 %x0_64, %nrg64
  %xi0   = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %xi0_o
  %xs0   = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %xs0_o

  %x1_64 = zext i32 %bk1 to i64
  %xi1_o = mul i64 %x1_64, %ff64
  %xs1_o = mul i64 %x1_64, %nrg64
  %xi1   = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %xi1_o
  %xs1   = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %xs1_o

  %x2_64 = zext i32 %bk2 to i64
  %xi2_o = mul i64 %x2_64, %ff64
  %xs2_o = mul i64 %x2_64, %nrg64
  %xi2   = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %xi2_o
  %xs2   = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %xs2_o

  %x3_64 = zext i32 %bk3 to i64
  %xi3_o = mul i64 %x3_64, %ff64
  %xs3_o = mul i64 %x3_64, %nrg64
  %xi3   = getelementptr inbounds i8,    ptr addrspace(1) %h_i8, i64 %xi3_o
  %xs3   = getelementptr inbounds float, ptr addrspace(1) %h_sc, i64 %xs3_o
  br label %k4_loop

k4_loop:
  %bi = phi i32   [ %lane, %k4_prep ], [ %bi_n, %k4_loop ]
  %a0 = phi float [ 0.0, %k4_prep ],   [ %a0_n, %k4_loop ]
  %a1 = phi float [ 0.0, %k4_prep ],   [ %a1_n, %k4_loop ]
  %a2 = phi float [ 0.0, %k4_prep ],   [ %a2_n, %k4_loop ]
  %a3 = phi float [ 0.0, %k4_prep ],   [ %a3_n, %k4_loop ]
  %bi64 = zext i32 %bi to i64
  %pe   = getelementptr inbounds i8, ptr addrspace(1) %we_r, i64 %bi64
  %eb   = load i8, ptr addrspace(1) %pe, align 1
  %d0   = call float @e8m0_to_f32(i8 %eb)
  %bo16 = shl i64 %bi64, 4
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %wq_r, i64 %bo16
  %qv   = load <4 x i32>, ptr addrspace(1) %pq, align 16
  %q0   = extractelement <4 x i32> %qv, i32 0
  %q1   = extractelement <4 x i32> %qv, i32 1
  %q2   = extractelement <4 x i32> %qv, i32 2
  %q3   = extractelement <4 x i32> %qv, i32 3
  %l0   = and i32 %q0, 252645135
  %l1   = and i32 %q1, 252645135
  %l2   = and i32 %q2, 252645135
  %l3   = and i32 %q3, 252645135
  %h0s  = lshr i32 %q0, 4
  %h1s  = lshr i32 %q1, 4
  %h2s  = lshr i32 %q2, 4
  %h3s  = lshr i32 %q3, 4
  %h0   = and i32 %h0s, 252645135
  %h1   = and i32 %h1s, 252645135
  %h2   = and i32 %h2s, 252645135
  %h3   = and i32 %h3s, 252645135
  %wl0  = call i32 @mxfp4_unpack4_i8(i32 %l0)
  %wl1  = call i32 @mxfp4_unpack4_i8(i32 %l1)
  %wl2  = call i32 @mxfp4_unpack4_i8(i32 %l2)
  %wl3  = call i32 @mxfp4_unpack4_i8(i32 %l3)
  %wh0  = call i32 @mxfp4_unpack4_i8(i32 %h0)
  %wh1  = call i32 @mxfp4_unpack4_i8(i32 %h1)
  %wh2  = call i32 @mxfp4_unpack4_i8(i32 %h2)
  %wh3  = call i32 @mxfp4_unpack4_i8(i32 %h3)
  %a0_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi0, ptr addrspace(1) %xs0, i64 %bi64, float %a0)
  %a1_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi1, ptr addrspace(1) %xs1, i64 %bi64, float %a1)
  %a2_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi2, ptr addrspace(1) %xs2, i64 %bi64, float %a2)
  %a3_n = call float @mxfp4_dot_blk32(i32 %wl0, i32 %wl1, i32 %wl2, i32 %wl3, i32 %wh0, i32 %wh1, i32 %wh2, i32 %wh3, float %d0, ptr addrspace(1) %xi3, ptr addrspace(1) %xs3, i64 %bi64, float %a3)
  %bi_n = add i32 %bi, 32
  %more = icmp ult i32 %bi_n, %nrg
  br i1 %more, label %k4_loop, label %k4_red

k4_red:
  %t0 = call float @w32_sum(float %a0_n)
  %t1 = call float @w32_sum(float %a1_n)
  %t2 = call float @w32_sum(float %a2_n)
  %t3 = call float @w32_sum(float %a3_n)
  br i1 %is_l0, label %wloop, label %g_next

wloop:
  %wi = phi i32 [ 0, %k4_red ], [ %wi_n, %wbody ]
  %wc = icmp ult i32 %wi, %gn
  br i1 %wc, label %wbody, label %g_next

wbody:
  %e1  = icmp eq i32 %wi, 1
  %v01 = select i1 %e1, float %t1, float %t0
  %k01 = select i1 %e1, i32 %bk1, i32 %bk0
  %e2  = icmp eq i32 %wi, 2
  %v02 = select i1 %e2, float %t2, float %v01
  %k02 = select i1 %e2, i32 %bk2, i32 %k01
  %e3  = icmp eq i32 %wi, 3
  %wv  = select i1 %e3, float %t3, float %v02
  %wbk_ok = select i1 %e3, i32 %bk3, i32 %k02
  %wbk64 = zext i32 %wbk_ok to i64
  %wvh   = fmul float %wv, 0.5
  %peww  = getelementptr inbounds float, ptr addrspace(1) %ews, i64 %wbk64
  %eww   = load float, ptr addrspace(1) %peww, align 4
  %dnw   = fmul float %wvh, %eww
  %ywa   = mul i64 %wbk64, 768
  %yw    = add i64 %ywa, %row64
  %pyw   = getelementptr inbounds float, ptr addrspace(1) %y_buf, i64 %yw
  store float %dnw, ptr addrspace(1) %pyw, align 4
  %wi_n  = add i32 %wi, 1
  br label %wloop

g_next:
  %goff_n = add i32 %goff, 4
  br label %g_outer

exit:
  ret void
}

; ============================================================================
; T20. nano_hc_read_rms_fwht128_q8_w32 — Fused 3-stream HC Read + RMSNorm + FWHT-128 + Q8_128!
;      D = 3072 (24 blocks of 128). 4 waves/WG x 6 blocks/wave. 16B LDS, 0 spills!
;      Eliminates 73 k_fwht dispatches + d_cur DRAM round-trips per forward pass!
;      Grid: B * 128, WG: 128
; ============================================================================
@lds_hcf_red4 = internal addrspace(3) global [4 x float] undef, align 4

define amdgpu_kernel void @nano_hc_read_rms_fwht128_q8_w32(
    ptr addrspace(1) noalias readonly %streams,
    ptr addrspace(1) noalias readonly %hc_w,
    ptr addrspace(1) noalias readonly %norm_w,
    ptr addrspace(1) noalias readonly %su_f16,
    ptr addrspace(1) noalias %out_f32,
    ptr addrspace(1) noalias writeonly %out_i8,
    ptr addrspace(1) noalias writeonly %out_sc,
    ptr addrspace(1) noalias writeonly %out_sum8,
    i32 %B,
    float %eps,
    i32 %save_f32) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %b   = call i32 @llvm.amdgcn.workgroup.id.x()
  %ok  = icmp ult i32 %b, %B
  br i1 %ok, label %prep, label %exit

prep:
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %b64  = zext i32 %b to i64
  %s0_o = mul i64 %b64, 9216 ; b * 3 * 3072
  %s1_o = add i64 %s0_o, 3072
  %s2_o = add i64 %s1_o, 3072
  %sp0  = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %s0_o
  %sp1  = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %s1_o
  %sp2  = getelementptr inbounds float, ptr addrspace(1) %streams, i64 %s2_o
  %bo   = mul i64 %b64, 3072
  %op   = getelementptr inbounds float, ptr addrspace(1) %out_f32, i64 %bo

  %w0   = load float, ptr addrspace(1) %hc_w, align 4
  %pw1  = getelementptr inbounds float, ptr addrspace(1) %hc_w, i64 1
  %w1   = load float, ptr addrspace(1) %pw1, align 4
  %pw2  = getelementptr inbounds float, ptr addrspace(1) %hc_w, i64 2
  %w2   = load float, ptr addrspace(1) %pw2, align 4
  br label %p1

p1:
  %i  = phi i32   [ %tid, %prep ], [ %in, %p1_body ]
  %ss = phi float [ 0.0, %prep ],  [ %ssn, %p1_body ]
  %c1 = icmp ult i32 %i, 3072
  br i1 %c1, label %p1_body, label %red

p1_body:
  %i64 = zext i32 %i to i64
  %p0  = getelementptr inbounds float, ptr addrspace(1) %sp0, i64 %i64
  %p1p = getelementptr inbounds float, ptr addrspace(1) %sp1, i64 %i64
  %p2p = getelementptr inbounds float, ptr addrspace(1) %sp2, i64 %i64
  %v0  = load float, ptr addrspace(1) %p0,  align 4
  %v1  = load float, ptr addrspace(1) %p1p, align 4
  %v2  = load float, ptr addrspace(1) %p2p, align 4
  %m0  = fmul float %w0, %v0
  %m1  = call float @llvm.fma.f32(float %w1, float %v1, float %m0)
  %m2  = call float @llvm.fma.f32(float %w2, float %v2, float %m1)
  %po  = getelementptr inbounds float, ptr addrspace(1) %op, i64 %i64
  store float %m2, ptr addrspace(1) %po, align 4
  %ssn = call float @llvm.fma.f32(float %m2, float %m2, float %ss)
  %in  = add i32 %i, 128
  br label %p1

red:
  %ws  = call float @w32_sum(float %ss)
  %l0  = icmp eq i32 %lane, 0
  br i1 %l0, label %st_lds, label %sync1

st_lds:
  %w64 = zext i32 %wave to i64
  %pl  = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_hcf_red4, i64 0, i64 %w64
  store float %ws, ptr addrspace(3) %pl, align 4
  br label %sync1

sync1:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %r0  = load float, ptr addrspace(3) @lds_hcf_red4, align 4
  %pr1 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_hcf_red4, i64 0, i64 1
  %r1  = load float, ptr addrspace(3) %pr1, align 4
  %pr2 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_hcf_red4, i64 0, i64 2
  %r2  = load float, ptr addrspace(3) %pr2, align 4
  %pr3 = getelementptr inbounds [4 x float], ptr addrspace(3) @lds_hcf_red4, i64 0, i64 3
  %r3  = load float, ptr addrspace(3) %pr3, align 4
  %t01 = fadd float %r0, %r1
  %t23 = fadd float %r2, %r3
  %tot = fadd float %t01, %t23
  %ms  = fdiv float %tot, 3072.0
  %mse = fadd float %ms, %eps
  %sq  = call float @llvm.sqrt.f32(float %mse)
  %inv = fdiv float 1.0, %sq

  %l4     = shl i32 %lane, 2
  %l4_64  = zext i32 %l4 to i64
  %wb0    = mul i32 %wave, 6
  %gb_b   = mul i64 %b64, 24
  %do_sf  = icmp ne i32 %save_f32, 0
  %t0b    = and i32 %lane, 1
  %n0     = icmp ne i32 %t0b, 0
  %t1b    = and i32 %lane, 2
  %n1     = icmp ne i32 %t1b, 0
  %t2b    = and i32 %lane, 4
  %n2     = icmp ne i32 %t2b, 0
  %t3b    = and i32 %lane, 8
  %n3     = icmp ne i32 %t3b, 0
  %t4b    = and i32 %lane, 16
  %n4     = icmp ne i32 %t4b, 0
  br label %bloop

bloop:
  %j   = phi i32 [ 0, %sync1 ], [ %j_n, %bnext ]
  %jc  = icmp ult i32 %j, 6
  br i1 %jc, label %bbody, label %exit

bbody:
  %blk    = add i32 %wb0, %j
  %blk64  = zext i32 %blk to i64
  %gblk64 = add i64 %gb_b, %blk64
  %off0   = shl i64 %blk64, 7
  %off    = add i64 %off0, %l4_64

  %pmv = getelementptr inbounds float, ptr addrspace(1) %op, i64 %off
  %mv  = load <4 x float>, ptr addrspace(1) %pmv, align 16
  %pnw = getelementptr inbounds float, ptr addrspace(1) %norm_w, i64 %off
  %nw  = load <4 x float>, ptr addrspace(1) %pnw, align 16

  %mv0 = extractelement <4 x float> %mv, i32 0
  %mv1 = extractelement <4 x float> %mv, i32 1
  %mv2 = extractelement <4 x float> %mv, i32 2
  %mv3 = extractelement <4 x float> %mv, i32 3
  %nw0 = extractelement <4 x float> %nw, i32 0
  %nw1 = extractelement <4 x float> %nw, i32 1
  %nw2 = extractelement <4 x float> %nw, i32 2
  %nw3 = extractelement <4 x float> %nw, i32 3

  %x0a = fmul float %mv0, %inv
  %x0  = fmul float %x0a, %nw0
  %x1a = fmul float %mv1, %inv
  %x1  = fmul float %x1a, %nw1
  %x2a = fmul float %mv2, %inv
  %x2  = fmul float %x2a, %nw2
  %x3a = fmul float %mv3, %inv
  %x3  = fmul float %x3a, %nw3

  br i1 %do_sf, label %st_f32, label %do_fwht

st_f32:
  %fv0 = insertelement <4 x float> undef, float %x0, i32 0
  %fv1 = insertelement <4 x float> %fv0,  float %x1, i32 1
  %fv2 = insertelement <4 x float> %fv1,  float %x2, i32 2
  %fv3 = insertelement <4 x float> %fv2,  float %x3, i32 3
  store <4 x float> %fv3, ptr addrspace(1) %pmv, align 16
  br label %do_fwht

do_fwht:
  %ps  = getelementptr inbounds half, ptr addrspace(1) %su_f16, i64 %off
  %sh4 = load <4 x half>, ptr addrspace(1) %ps, align 8
  %sf4 = fpext <4 x half> %sh4 to <4 x float>
  %s0f = extractelement <4 x float> %sf4, i32 0
  %s1f = extractelement <4 x float> %sf4, i32 1
  %s2f = extractelement <4 x float> %sf4, i32 2
  %s3f = extractelement <4 x float> %sf4, i32 3
  %a0  = fmul float %x0, %s0f
  %a1  = fmul float %x1, %s1f
  %a2  = fmul float %x2, %s2f
  %a3  = fmul float %x3, %s3f

  %b0 = fadd float %a0, %a1
  %b1 = fsub float %a0, %a1
  %b2 = fadd float %a2, %a3
  %b3 = fsub float %a2, %a3
  %c0 = fadd float %b0, %b2
  %c1f = fadd float %b1, %b3
  %c2 = fsub float %b0, %b2
  %c3 = fsub float %b1, %b3

  %p00 = call float @w32_xor(float %c0, i32 1055)
  %p01 = call float @w32_xor(float %c1f, i32 1055)
  %p02 = call float @w32_xor(float %c2, i32 1055)
  %p03 = call float @w32_xor(float %c3, i32 1055)
  %d0a = fadd float %c0, %p00
  %d0s = fsub float %p00, %c0
  %d0  = select i1 %n0, float %d0s, float %d0a
  %d1a = fadd float %c1f, %p01
  %d1s = fsub float %p01, %c1f
  %d1  = select i1 %n0, float %d1s, float %d1a
  %d2a = fadd float %c2, %p02
  %d2s = fsub float %p02, %c2
  %d2  = select i1 %n0, float %d2s, float %d2a
  %d3a = fadd float %c3, %p03
  %d3s = fsub float %p03, %c3
  %d3  = select i1 %n0, float %d3s, float %d3a

  %p10 = call float @w32_xor(float %d0, i32 2079)
  %p11 = call float @w32_xor(float %d1, i32 2079)
  %p12 = call float @w32_xor(float %d2, i32 2079)
  %p13 = call float @w32_xor(float %d3, i32 2079)
  %e0a = fadd float %d0, %p10
  %e0s = fsub float %p10, %d0
  %e0  = select i1 %n1, float %e0s, float %e0a
  %e1a = fadd float %d1, %p11
  %e1s = fsub float %p11, %d1
  %e1  = select i1 %n1, float %e1s, float %e1a
  %e2a = fadd float %d2, %p12
  %e2s = fsub float %p12, %d2
  %e2  = select i1 %n1, float %e2s, float %e2a
  %e3a = fadd float %d3, %p13
  %e3s = fsub float %p13, %d3
  %e3  = select i1 %n1, float %e3s, float %e3a

  %p20 = call float @w32_xor(float %e0, i32 4127)
  %p21 = call float @w32_xor(float %e1, i32 4127)
  %p22 = call float @w32_xor(float %e2, i32 4127)
  %p23 = call float @w32_xor(float %e3, i32 4127)
  %f0a = fadd float %e0, %p20
  %f0s = fsub float %p20, %e0
  %f0  = select i1 %n2, float %f0s, float %f0a
  %f1a = fadd float %e1, %p21
  %f1s = fsub float %p21, %e1
  %f1  = select i1 %n2, float %f1s, float %f1a
  %f2a = fadd float %e2, %p22
  %f2s = fsub float %p22, %e2
  %f2  = select i1 %n2, float %f2s, float %f2a
  %f3a = fadd float %e3, %p23
  %f3s = fsub float %p23, %e3
  %f3  = select i1 %n2, float %f3s, float %f3a

  %p30 = call float @w32_xor(float %f0, i32 8223)
  %p31 = call float @w32_xor(float %f1, i32 8223)
  %p32 = call float @w32_xor(float %f2, i32 8223)
  %p33 = call float @w32_xor(float %f3, i32 8223)
  %g0a = fadd float %f0, %p30
  %g0s = fsub float %p30, %f0
  %g0  = select i1 %n3, float %g0s, float %g0a
  %g1a = fadd float %f1, %p31
  %g1s = fsub float %p31, %f1
  %g1  = select i1 %n3, float %g1s, float %g1a
  %g2a = fadd float %f2, %p32
  %g2s = fsub float %p32, %f2
  %g2  = select i1 %n3, float %g2s, float %g2a
  %g3a = fadd float %f3, %p33
  %g3s = fsub float %p33, %f3
  %g3  = select i1 %n3, float %g3s, float %g3a

  %p40 = call float @w32_xor16(float %g0)
  %p41 = call float @w32_xor16(float %g1)
  %p42 = call float @w32_xor16(float %g2)
  %p43 = call float @w32_xor16(float %g3)
  %h0a = fadd float %g0, %p40
  %h0s = fsub float %p40, %g0
  %h0r = select i1 %n4, float %h0s, float %h0a
  %h1a = fadd float %g1, %p41
  %h1s = fsub float %p41, %g1
  %h1r = select i1 %n4, float %h1s, float %h1a
  %h2a = fadd float %g2, %p42
  %h2s = fsub float %p42, %g2
  %h2r = select i1 %n4, float %h2s, float %h2a
  %h3a = fadd float %g3, %p43
  %h3s = fsub float %p43, %g3
  %h3r = select i1 %n4, float %h3s, float %h3a

  %y0 = fmul float %h0r, 0x3FB6A09E60000000
  %y1 = fmul float %h1r, 0x3FB6A09E60000000
  %y2 = fmul float %h2r, 0x3FB6A09E60000000
  %y3 = fmul float %h3r, 0x3FB6A09E60000000

  %ay0 = call float @llvm.fabs.f32(float %y0)
  %ay1 = call float @llvm.fabs.f32(float %y1)
  %ay2 = call float @llvm.fabs.f32(float %y2)
  %ay3 = call float @llvm.fabs.f32(float %y3)
  %m01 = call float @llvm.maxnum.f32(float %ay0, float %ay1)
  %m23 = call float @llvm.maxnum.f32(float %ay2, float %ay3)
  %ml  = call float @llvm.maxnum.f32(float %m01, float %m23)
  %amax = call float @w32_max(float %ml)

  %sc   = fmul float %amax, 0x3F80204080000000
  %nz   = fcmp ogt float %amax, 0.0
  %rcp  = call float @llvm.amdgcn.rcp.f32(float %amax)
  %inv0 = fmul float 127.0, %rcp
  %invq = select i1 %nz, float %inv0, float 0.0

  %yf0 = fmul float %y0, %invq
  %yf1 = fmul float %y1, %invq
  %yf2 = fmul float %y2, %invq
  %yf3 = fmul float %y3, %invq
  %qr0 = call float @llvm.rint.f32(float %yf0)
  %qr1 = call float @llvm.rint.f32(float %yf1)
  %qr2 = call float @llvm.rint.f32(float %yf2)
  %qr3 = call float @llvm.rint.f32(float %yf3)
  %qc0a = call float @llvm.maxnum.f32(float %qr0, float -127.0)
  %qc0  = call float @llvm.minnum.f32(float %qc0a, float 127.0)
  %qc1a = call float @llvm.maxnum.f32(float %qr1, float -127.0)
  %qc1  = call float @llvm.minnum.f32(float %qc1a, float 127.0)
  %qc2a = call float @llvm.maxnum.f32(float %qr2, float -127.0)
  %qc2  = call float @llvm.minnum.f32(float %qc2a, float 127.0)
  %qc3a = call float @llvm.maxnum.f32(float %qr3, float -127.0)
  %qc3  = call float @llvm.minnum.f32(float %qc3a, float 127.0)
  %qi0 = fptosi float %qc0 to i32
  %qi1 = fptosi float %qc1 to i32
  %qi2 = fptosi float %qc2 to i32
  %qi3 = fptosi float %qc3 to i32

  %b0m = and i32 %qi0, 255
  %b1m = and i32 %qi1, 255
  %b2m = and i32 %qi2, 255
  %b3m = and i32 %qi3, 255
  %b1s = shl i32 %b1m, 8
  %b2s = shl i32 %b2m, 16
  %b3s = shl i32 %b3m, 24
  %pk01 = or i32 %b0m, %b1s
  %pk23 = or i32 %b2s, %b3s
  %pk   = or i32 %pk01, %pk23
  %xoff0 = shl i64 %gblk64, 7
  %xoff  = add i64 %xoff0, %l4_64
  %pi8   = getelementptr inbounds i8, ptr addrspace(1) %out_i8, i64 %xoff
  store i32 %pk, ptr addrspace(1) %pi8, align 4

  %s01 = add i32 %qi0, %qi1
  %s23 = add i32 %qi2, %qi3
  %sl  = add i32 %s01, %s23
  %sg  = call i32 @w32_sum_i32(i32 %sl)
  br i1 %l0, label %st_meta, label %bnext

st_meta:
  %psc = getelementptr inbounds float, ptr addrspace(1) %out_sc, i64 %gblk64
  store float %sc, ptr addrspace(1) %psc, align 4
  %sgf = sitofp i32 %sg to float
  %sm8 = fmul float %sgf, 8.0
  %psm = getelementptr inbounds float, ptr addrspace(1) %out_sum8, i64 %gblk64
  store float %sm8, ptr addrspace(1) %psm, align 4
  br label %bnext

bnext:
  %j_n = add i32 %j, 1
  br label %bloop

exit:
  ret void
}

attributes #3 = { "amdgpu-flat-work-group-size"="128,128" "amdgpu-waves-per-eu"="8,16" }
