; jaikooo-braid — Wave 5 Zero-LDS FP16-WMMA B=16 + Vectorized 8x4 Batched Q5_K/Q4_K Kernels
; Ninmu Labs (London, UK) — MIT License

declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>) #1

; Helper: load 16 consecutive floats and fptrunc to <16 x half>
define internal <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %p) alwaysinline {
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p, i64 8
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p, i64 12
  %v0 = load <4 x float>, ptr addrspace(1) %p, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %h0 = fptrunc <4 x float> %v0 to <4 x half>
  %h1 = fptrunc <4 x float> %v1 to <4 x half>
  %h2 = fptrunc <4 x float> %v2 to <4 x half>
  %h3 = fptrunc <4 x float> %v3 to <4 x half>
  %h01 = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %h23 = shufflevector <4 x half> %h2, <4 x half> %h3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %h16 = shufflevector <8 x half> %h01, <8 x half> %h23, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %h16
}

; Helper: unpack 16 Q5_K elements in FULL FP32 (fma(dd, q, -mm)) then single fptrunc -> <16 x half>!
define internal <16 x half> @w5_dequant16_q5k(
    ptr addrspace(1) %pqs, ptr addrspace(1) %pqh,
    i32 %nib_sh, i32 %qh_sh, float %dd, float %mm) alwaysinline {
  %qsv = load <4 x i32>, ptr addrspace(1) %pqs, align 4
  %qhv = load <4 x i32>, ptr addrspace(1) %pqh, align 4
  %neg_mm = fneg float %mm

  %qw0 = extractelement <4 x i32> %qsv, i32 0
  %hw0 = extractelement <4 x i32> %qhv, i32 0
  %qb0 = add i32 %qw0, 0
  %hb0 = add i32 %hw0, 0
  %qn0 = lshr i32 %qb0, %nib_sh
  %ql0 = and i32 %qn0, 15
  %hs0 = lshr i32 %hb0, %qh_sh
  %hm0 = and i32 %hs0, 1
  %h4_0 = shl i32 %hm0, 4
  %qv0 = or i32 %ql0, %h4_0
  %qf0 = uitofp i32 %qv0 to float
  %wf0 = call float @llvm.fma.f32(float %dd, float %qf0, float %neg_mm)
  %wh0 = fptrunc float %wf0 to half
  %res0 = insertelement <16 x half> undef, half %wh0, i32 0
  %qb1 = lshr i32 %qw0, 8
  %hb1 = lshr i32 %hw0, 8
  %qn1 = lshr i32 %qb1, %nib_sh
  %ql1 = and i32 %qn1, 15
  %hs1 = lshr i32 %hb1, %qh_sh
  %hm1 = and i32 %hs1, 1
  %h4_1 = shl i32 %hm1, 4
  %qv1 = or i32 %ql1, %h4_1
  %qf1 = uitofp i32 %qv1 to float
  %wf1 = call float @llvm.fma.f32(float %dd, float %qf1, float %neg_mm)
  %wh1 = fptrunc float %wf1 to half
  %res1 = insertelement <16 x half> %res0, half %wh1, i32 1
  %qb2 = lshr i32 %qw0, 16
  %hb2 = lshr i32 %hw0, 16
  %qn2 = lshr i32 %qb2, %nib_sh
  %ql2 = and i32 %qn2, 15
  %hs2 = lshr i32 %hb2, %qh_sh
  %hm2 = and i32 %hs2, 1
  %h4_2 = shl i32 %hm2, 4
  %qv2 = or i32 %ql2, %h4_2
  %qf2 = uitofp i32 %qv2 to float
  %wf2 = call float @llvm.fma.f32(float %dd, float %qf2, float %neg_mm)
  %wh2 = fptrunc float %wf2 to half
  %res2 = insertelement <16 x half> %res1, half %wh2, i32 2
  %qb3 = lshr i32 %qw0, 24
  %hb3 = lshr i32 %hw0, 24
  %qn3 = lshr i32 %qb3, %nib_sh
  %ql3 = and i32 %qn3, 15
  %hs3 = lshr i32 %hb3, %qh_sh
  %hm3 = and i32 %hs3, 1
  %h4_3 = shl i32 %hm3, 4
  %qv3 = or i32 %ql3, %h4_3
  %qf3 = uitofp i32 %qv3 to float
  %wf3 = call float @llvm.fma.f32(float %dd, float %qf3, float %neg_mm)
  %wh3 = fptrunc float %wf3 to half
  %res3 = insertelement <16 x half> %res2, half %wh3, i32 3
  %qw1 = extractelement <4 x i32> %qsv, i32 1
  %hw1 = extractelement <4 x i32> %qhv, i32 1
  %qb4 = add i32 %qw1, 0
  %hb4 = add i32 %hw1, 0
  %qn4 = lshr i32 %qb4, %nib_sh
  %ql4 = and i32 %qn4, 15
  %hs4 = lshr i32 %hb4, %qh_sh
  %hm4 = and i32 %hs4, 1
  %h4_4 = shl i32 %hm4, 4
  %qv4 = or i32 %ql4, %h4_4
  %qf4 = uitofp i32 %qv4 to float
  %wf4 = call float @llvm.fma.f32(float %dd, float %qf4, float %neg_mm)
  %wh4 = fptrunc float %wf4 to half
  %res4 = insertelement <16 x half> %res3, half %wh4, i32 4
  %qb5 = lshr i32 %qw1, 8
  %hb5 = lshr i32 %hw1, 8
  %qn5 = lshr i32 %qb5, %nib_sh
  %ql5 = and i32 %qn5, 15
  %hs5 = lshr i32 %hb5, %qh_sh
  %hm5 = and i32 %hs5, 1
  %h4_5 = shl i32 %hm5, 4
  %qv5 = or i32 %ql5, %h4_5
  %qf5 = uitofp i32 %qv5 to float
  %wf5 = call float @llvm.fma.f32(float %dd, float %qf5, float %neg_mm)
  %wh5 = fptrunc float %wf5 to half
  %res5 = insertelement <16 x half> %res4, half %wh5, i32 5
  %qb6 = lshr i32 %qw1, 16
  %hb6 = lshr i32 %hw1, 16
  %qn6 = lshr i32 %qb6, %nib_sh
  %ql6 = and i32 %qn6, 15
  %hs6 = lshr i32 %hb6, %qh_sh
  %hm6 = and i32 %hs6, 1
  %h4_6 = shl i32 %hm6, 4
  %qv6 = or i32 %ql6, %h4_6
  %qf6 = uitofp i32 %qv6 to float
  %wf6 = call float @llvm.fma.f32(float %dd, float %qf6, float %neg_mm)
  %wh6 = fptrunc float %wf6 to half
  %res6 = insertelement <16 x half> %res5, half %wh6, i32 6
  %qb7 = lshr i32 %qw1, 24
  %hb7 = lshr i32 %hw1, 24
  %qn7 = lshr i32 %qb7, %nib_sh
  %ql7 = and i32 %qn7, 15
  %hs7 = lshr i32 %hb7, %qh_sh
  %hm7 = and i32 %hs7, 1
  %h4_7 = shl i32 %hm7, 4
  %qv7 = or i32 %ql7, %h4_7
  %qf7 = uitofp i32 %qv7 to float
  %wf7 = call float @llvm.fma.f32(float %dd, float %qf7, float %neg_mm)
  %wh7 = fptrunc float %wf7 to half
  %res7 = insertelement <16 x half> %res6, half %wh7, i32 7
  %qw2 = extractelement <4 x i32> %qsv, i32 2
  %hw2 = extractelement <4 x i32> %qhv, i32 2
  %qb8 = add i32 %qw2, 0
  %hb8 = add i32 %hw2, 0
  %qn8 = lshr i32 %qb8, %nib_sh
  %ql8 = and i32 %qn8, 15
  %hs8 = lshr i32 %hb8, %qh_sh
  %hm8 = and i32 %hs8, 1
  %h4_8 = shl i32 %hm8, 4
  %qv8 = or i32 %ql8, %h4_8
  %qf8 = uitofp i32 %qv8 to float
  %wf8 = call float @llvm.fma.f32(float %dd, float %qf8, float %neg_mm)
  %wh8 = fptrunc float %wf8 to half
  %res8 = insertelement <16 x half> %res7, half %wh8, i32 8
  %qb9 = lshr i32 %qw2, 8
  %hb9 = lshr i32 %hw2, 8
  %qn9 = lshr i32 %qb9, %nib_sh
  %ql9 = and i32 %qn9, 15
  %hs9 = lshr i32 %hb9, %qh_sh
  %hm9 = and i32 %hs9, 1
  %h4_9 = shl i32 %hm9, 4
  %qv9 = or i32 %ql9, %h4_9
  %qf9 = uitofp i32 %qv9 to float
  %wf9 = call float @llvm.fma.f32(float %dd, float %qf9, float %neg_mm)
  %wh9 = fptrunc float %wf9 to half
  %res9 = insertelement <16 x half> %res8, half %wh9, i32 9
  %qb10 = lshr i32 %qw2, 16
  %hb10 = lshr i32 %hw2, 16
  %qn10 = lshr i32 %qb10, %nib_sh
  %ql10 = and i32 %qn10, 15
  %hs10 = lshr i32 %hb10, %qh_sh
  %hm10 = and i32 %hs10, 1
  %h4_10 = shl i32 %hm10, 4
  %qv10 = or i32 %ql10, %h4_10
  %qf10 = uitofp i32 %qv10 to float
  %wf10 = call float @llvm.fma.f32(float %dd, float %qf10, float %neg_mm)
  %wh10 = fptrunc float %wf10 to half
  %res10 = insertelement <16 x half> %res9, half %wh10, i32 10
  %qb11 = lshr i32 %qw2, 24
  %hb11 = lshr i32 %hw2, 24
  %qn11 = lshr i32 %qb11, %nib_sh
  %ql11 = and i32 %qn11, 15
  %hs11 = lshr i32 %hb11, %qh_sh
  %hm11 = and i32 %hs11, 1
  %h4_11 = shl i32 %hm11, 4
  %qv11 = or i32 %ql11, %h4_11
  %qf11 = uitofp i32 %qv11 to float
  %wf11 = call float @llvm.fma.f32(float %dd, float %qf11, float %neg_mm)
  %wh11 = fptrunc float %wf11 to half
  %res11 = insertelement <16 x half> %res10, half %wh11, i32 11
  %qw3 = extractelement <4 x i32> %qsv, i32 3
  %hw3 = extractelement <4 x i32> %qhv, i32 3
  %qb12 = add i32 %qw3, 0
  %hb12 = add i32 %hw3, 0
  %qn12 = lshr i32 %qb12, %nib_sh
  %ql12 = and i32 %qn12, 15
  %hs12 = lshr i32 %hb12, %qh_sh
  %hm12 = and i32 %hs12, 1
  %h4_12 = shl i32 %hm12, 4
  %qv12 = or i32 %ql12, %h4_12
  %qf12 = uitofp i32 %qv12 to float
  %wf12 = call float @llvm.fma.f32(float %dd, float %qf12, float %neg_mm)
  %wh12 = fptrunc float %wf12 to half
  %res12 = insertelement <16 x half> %res11, half %wh12, i32 12
  %qb13 = lshr i32 %qw3, 8
  %hb13 = lshr i32 %hw3, 8
  %qn13 = lshr i32 %qb13, %nib_sh
  %ql13 = and i32 %qn13, 15
  %hs13 = lshr i32 %hb13, %qh_sh
  %hm13 = and i32 %hs13, 1
  %h4_13 = shl i32 %hm13, 4
  %qv13 = or i32 %ql13, %h4_13
  %qf13 = uitofp i32 %qv13 to float
  %wf13 = call float @llvm.fma.f32(float %dd, float %qf13, float %neg_mm)
  %wh13 = fptrunc float %wf13 to half
  %res13 = insertelement <16 x half> %res12, half %wh13, i32 13
  %qb14 = lshr i32 %qw3, 16
  %hb14 = lshr i32 %hw3, 16
  %qn14 = lshr i32 %qb14, %nib_sh
  %ql14 = and i32 %qn14, 15
  %hs14 = lshr i32 %hb14, %qh_sh
  %hm14 = and i32 %hs14, 1
  %h4_14 = shl i32 %hm14, 4
  %qv14 = or i32 %ql14, %h4_14
  %qf14 = uitofp i32 %qv14 to float
  %wf14 = call float @llvm.fma.f32(float %dd, float %qf14, float %neg_mm)
  %wh14 = fptrunc float %wf14 to half
  %res14 = insertelement <16 x half> %res13, half %wh14, i32 14
  %qb15 = lshr i32 %qw3, 24
  %hb15 = lshr i32 %hw3, 24
  %qn15 = lshr i32 %qb15, %nib_sh
  %ql15 = and i32 %qn15, 15
  %hs15 = lshr i32 %hb15, %qh_sh
  %hm15 = and i32 %hs15, 1
  %h4_15 = shl i32 %hm15, 4
  %qv15 = or i32 %ql15, %h4_15
  %qf15 = uitofp i32 %qv15 to float
  %wf15 = call float @llvm.fma.f32(float %dd, float %qf15, float %neg_mm)
  %wh15 = fptrunc float %wf15 to half
  %res15 = insertelement <16 x half> %res14, half %wh15, i32 15
  ret <16 x half> %res15
}

; ============================================================================
; ds41_gemm_q5k_wmma16_w32 — Zero-LDS gfx1151 FP16-WMMA 16x16x16 Q5_K GEMM (64 rows x 16 tok/WG!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_wmma16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  ; 4 waves/WG x 16 rows/wave = 64 rows/WG!
  %wg_m0 = shl i32 %gid, 6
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
  %b_ok    = icmp ult i32 %l16, %B
  %b_cl    = select i1 %b_ok, i32 %l16, i32 %B_m1
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %b64     = zext i32 %b_cl to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_off   = mul i64 %b64, %K64
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  %y_stride = add i64 %M64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %acc_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32

  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64

  ; Unpack 8 (dd, mm) pairs
  %sw0_8  = lshr i32 %sw0, 8
  %sw0_16 = lshr i32 %sw0, 16
  %sw0_24 = lshr i32 %sw0, 24
  %sw1_8  = lshr i32 %sw1, 8
  %sw1_16 = lshr i32 %sw1, 16
  %sw1_24 = lshr i32 %sw1, 24
  %sw2_8  = lshr i32 %sw2, 8
  %sw2_16 = lshr i32 %sw2, 16
  %sw2_24 = lshr i32 %sw2, 24
  %s0i = and i32 %sw0, 63
  %m0i = and i32 %sw1, 63
  %s1i = and i32 %sw0_8, 63
  %m1i = and i32 %sw1_8, 63
  %s2i = and i32 %sw0_16, 63
  %m2i = and i32 %sw1_16, 63
  %s3i = and i32 %sw0_24, 63
  %m3i = and i32 %sw1_24, 63
  %a4l = and i32 %sw2, 15
  %a4h = lshr i32 %sw2, 4
  %a4m = and i32 %a4h, 15
  %s4h = lshr i32 %sw0, 2
  %s4m = and i32 %s4h, 48
  %s4i = or i32 %a4l, %s4m
  %m4h = lshr i32 %sw1, 2
  %m4m = and i32 %m4h, 48
  %m4i = or i32 %a4m, %m4m
  %a5l = and i32 %sw2_8, 15
  %a5h = lshr i32 %sw2_8, 4
  %a5m = and i32 %a5h, 15
  %s5h = lshr i32 %sw0_8, 2
  %s5m = and i32 %s5h, 48
  %s5i = or i32 %a5l, %s5m
  %m5h = lshr i32 %sw1_8, 2
  %m5m = and i32 %m5h, 48
  %m5i = or i32 %a5m, %m5m
  %a6l = and i32 %sw2_16, 15
  %a6h = lshr i32 %sw2_16, 4
  %a6m = and i32 %a6h, 15
  %s6h = lshr i32 %sw0_16, 2
  %s6m = and i32 %s6h, 48
  %s6i = or i32 %a6l, %s6m
  %m6h = lshr i32 %sw1_16, 2
  %m6m = and i32 %m6h, 48
  %m6i = or i32 %a6m, %m6m
  %a7l = and i32 %sw2_24, 15
  %a7h = lshr i32 %sw2_24, 4
  %a7m = and i32 %a7h, 15
  %s7h = lshr i32 %sw0_24, 2
  %s7m = and i32 %s7h, 48
  %s7i = or i32 %a7l, %s7m
  %m7h = lshr i32 %sw1_24, 2
  %m7m = and i32 %m7h, 48
  %m7i = or i32 %a7m, %m7m

  %sf0 = uitofp i32 %s0i to float
  %mf0 = uitofp i32 %m0i to float
  %dd0 = fmul float %d, %sf0
  %mm0 = fmul float %dmin, %mf0
  %sf1 = uitofp i32 %s1i to float
  %mf1 = uitofp i32 %m1i to float
  %dd1 = fmul float %d, %sf1
  %mm1 = fmul float %dmin, %mf1
  %sf2 = uitofp i32 %s2i to float
  %mf2 = uitofp i32 %m2i to float
  %dd2 = fmul float %d, %sf2
  %mm2 = fmul float %dmin, %mf2
  %sf3 = uitofp i32 %s3i to float
  %mf3 = uitofp i32 %m3i to float
  %dd3 = fmul float %d, %sf3
  %mm3 = fmul float %dmin, %mf3
  %sf4 = uitofp i32 %s4i to float
  %mf4 = uitofp i32 %m4i to float
  %dd4 = fmul float %d, %sf4
  %mm4 = fmul float %dmin, %mf4
  %sf5 = uitofp i32 %s5i to float
  %mf5 = uitofp i32 %m5i to float
  %dd5 = fmul float %d, %sf5
  %mm5 = fmul float %dmin, %mf5
  %sf6 = uitofp i32 %s6i to float
  %mf6 = uitofp i32 %m6i to float
  %dd6 = fmul float %d, %sf6
  %mm6 = fmul float %dmin, %mf6
  %sf7 = uitofp i32 %s7i to float
  %mf7 = uitofp i32 %m7i to float
  %dd7 = fmul float %d, %sf7
  %mm7 = fmul float %dmin, %mf7
  %pqs_g0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pqs_g0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 64
  %px_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 0
  %xa_g0_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_0)
  %wb_g0_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %acc_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc)
  %px_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 16
  %xa_g0_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_1)
  %wb_g0_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %acc_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc_g0_0)
  %px_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 32
  %xa_g0_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_2)
  %wb_g0_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %acc_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc_g0_1)
  %px_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 48
  %xa_g0_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_3)
  %wb_g0_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %acc_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %px_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 64
  %xa_g1_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_0)
  %wb_g1_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %acc_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc_g0_3)
  %px_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 80
  %xa_g1_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_1)
  %wb_g1_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %acc_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc_g1_0)
  %px_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 96
  %xa_g1_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_2)
  %wb_g1_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %acc_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc_g1_1)
  %px_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 112
  %xa_g1_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_3)
  %wb_g1_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %acc_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %px_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 128
  %xa_g2_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_0)
  %wb_g2_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %acc_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc_g1_3)
  %px_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 144
  %xa_g2_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_1)
  %wb_g2_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %acc_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc_g2_0)
  %px_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 160
  %xa_g2_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_2)
  %wb_g2_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %acc_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc_g2_1)
  %px_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 176
  %xa_g2_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_3)
  %wb_g2_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %acc_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %px_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 192
  %xa_g3_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_0)
  %wb_g3_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %acc_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc_g2_3)
  %px_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 208
  %xa_g3_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_1)
  %wb_g3_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %acc_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc_g3_0)
  %px_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 224
  %xa_g3_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_2)
  %wb_g3_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %acc_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc_g3_1)
  %px_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 240
  %xa_g3_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_3)
  %wb_g3_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %acc_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %da = icmp ne i32 %add_flag, 0
  %b_0 = add i32 %half, 0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc_g3_3, i32 0
  %sc_0 = fmul float %v_0, %scale
  %b64_0 = zext i32 %b_0 to i64
  %yo_0 = mul i64 %b64_0, %y_stride
  %yi_0 = add i64 %yo_0, %y_col
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %da, label %sta_0, label %sts_0
sta_0:
  %old_0 = load float, ptr addrspace(1) %py_0, align 4
  %nw_0 = fadd float %old_0, %sc_0
  store float %nw_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
sts_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
st_n0:
  %b_1 = add i32 %half, 2
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc_g3_3, i32 1
  %sc_1 = fmul float %v_1, %scale
  %b64_1 = zext i32 %b_1 to i64
  %yo_1 = mul i64 %b64_1, %y_stride
  %yi_1 = add i64 %yo_1, %y_col
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sta_1, label %sts_1
sta_1:
  %old_1 = load float, ptr addrspace(1) %py_1, align 4
  %nw_1 = fadd float %old_1, %sc_1
  store float %nw_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
sts_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
st_n1:
  %b_2 = add i32 %half, 4
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc_g3_3, i32 2
  %sc_2 = fmul float %v_2, %scale
  %b64_2 = zext i32 %b_2 to i64
  %yo_2 = mul i64 %b64_2, %y_stride
  %yi_2 = add i64 %yo_2, %y_col
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sta_2, label %sts_2
sta_2:
  %old_2 = load float, ptr addrspace(1) %py_2, align 4
  %nw_2 = fadd float %old_2, %sc_2
  store float %nw_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
sts_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
st_n2:
  %b_3 = add i32 %half, 6
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc_g3_3, i32 3
  %sc_3 = fmul float %v_3, %scale
  %b64_3 = zext i32 %b_3 to i64
  %yo_3 = mul i64 %b64_3, %y_stride
  %yi_3 = add i64 %yo_3, %y_col
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sta_3, label %sts_3
sta_3:
  %old_3 = load float, ptr addrspace(1) %py_3, align 4
  %nw_3 = fadd float %old_3, %sc_3
  store float %nw_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
sts_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
st_n3:
  %b_4 = add i32 %half, 8
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc_g3_3, i32 4
  %sc_4 = fmul float %v_4, %scale
  %b64_4 = zext i32 %b_4 to i64
  %yo_4 = mul i64 %b64_4, %y_stride
  %yi_4 = add i64 %yo_4, %y_col
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sta_4, label %sts_4
sta_4:
  %old_4 = load float, ptr addrspace(1) %py_4, align 4
  %nw_4 = fadd float %old_4, %sc_4
  store float %nw_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
sts_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
st_n4:
  %b_5 = add i32 %half, 10
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc_g3_3, i32 5
  %sc_5 = fmul float %v_5, %scale
  %b64_5 = zext i32 %b_5 to i64
  %yo_5 = mul i64 %b64_5, %y_stride
  %yi_5 = add i64 %yo_5, %y_col
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %da, label %sta_5, label %sts_5
sta_5:
  %old_5 = load float, ptr addrspace(1) %py_5, align 4
  %nw_5 = fadd float %old_5, %sc_5
  store float %nw_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
sts_5:
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
st_n5:
  %b_6 = add i32 %half, 12
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc_g3_3, i32 6
  %sc_6 = fmul float %v_6, %scale
  %b64_6 = zext i32 %b_6 to i64
  %yo_6 = mul i64 %b64_6, %y_stride
  %yi_6 = add i64 %yo_6, %y_col
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %da, label %sta_6, label %sts_6
sta_6:
  %old_6 = load float, ptr addrspace(1) %py_6, align 4
  %nw_6 = fadd float %old_6, %sc_6
  store float %nw_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
sts_6:
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
st_n6:
  %b_7 = add i32 %half, 14
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc_g3_3, i32 7
  %sc_7 = fmul float %v_7, %scale
  %b64_7 = zext i32 %b_7 to i64
  %yo_7 = mul i64 %b64_7, %y_stride
  %yi_7 = add i64 %yo_7, %y_col
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %da, label %sta_7, label %sts_7
sta_7:
  %old_7 = load float, ptr addrspace(1) %py_7, align 4
  %nw_7 = fadd float %old_7, %sc_7
  store float %nw_7, ptr addrspace(1) %py_7, align 4
  br label %st_n7
sts_7:
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %st_n7
st_n7:
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_wmma16_w32 — Zero-LDS gfx1151 FP16-WMMA 16x16x16 Q5_K GEMM (64 rows x 16 tok/WG!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_wmma16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %Mtot = mul i32 %G, %M_grp
  %wg_m0 = shl i32 %gid, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %Mtot
  br i1 %ok_w, label %prep, label %exit

prep:
  ; M_grp is a multiple of 16 (1024), so all 16 rows in this wave belong to the SAME group!
  %grp     = udiv i32 %m0, %M_grp
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %Mtot, 1
  %row_ok  = icmp ult i32 %row_raw, %Mtot
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b_ok    = icmp ult i32 %l16, %B
  %b_cl    = select i1 %b_ok, i32 %l16, i32 %B_m1
  %nb      = lshr i32 %K_grp, 8
  %nb64    = zext i32 %nb to i64
  %Kg64    = zext i32 %K_grp to i64
  %G64     = zext i32 %G to i64
  %Mtot64  = zext i32 %Mtot to i64
  %row64   = zext i32 %row to i64
  %grp64   = zext i32 %grp to i64
  %b64     = zext i32 %b_cl to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_str   = mul i64 %G64, %Kg64
  %x_b_off = mul i64 %b64, %x_str
  %x_g_off = mul i64 %grp64, %Kg64
  %x_off   = add i64 %x_b_off, %x_g_off
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  %y_stride = add i64 %Mtot64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %acc_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32

  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64

  ; Unpack 8 (dd, mm) pairs
  %sw0_8  = lshr i32 %sw0, 8
  %sw0_16 = lshr i32 %sw0, 16
  %sw0_24 = lshr i32 %sw0, 24
  %sw1_8  = lshr i32 %sw1, 8
  %sw1_16 = lshr i32 %sw1, 16
  %sw1_24 = lshr i32 %sw1, 24
  %sw2_8  = lshr i32 %sw2, 8
  %sw2_16 = lshr i32 %sw2, 16
  %sw2_24 = lshr i32 %sw2, 24
  %s0i = and i32 %sw0, 63
  %m0i = and i32 %sw1, 63
  %s1i = and i32 %sw0_8, 63
  %m1i = and i32 %sw1_8, 63
  %s2i = and i32 %sw0_16, 63
  %m2i = and i32 %sw1_16, 63
  %s3i = and i32 %sw0_24, 63
  %m3i = and i32 %sw1_24, 63
  %a4l = and i32 %sw2, 15
  %a4h = lshr i32 %sw2, 4
  %a4m = and i32 %a4h, 15
  %s4h = lshr i32 %sw0, 2
  %s4m = and i32 %s4h, 48
  %s4i = or i32 %a4l, %s4m
  %m4h = lshr i32 %sw1, 2
  %m4m = and i32 %m4h, 48
  %m4i = or i32 %a4m, %m4m
  %a5l = and i32 %sw2_8, 15
  %a5h = lshr i32 %sw2_8, 4
  %a5m = and i32 %a5h, 15
  %s5h = lshr i32 %sw0_8, 2
  %s5m = and i32 %s5h, 48
  %s5i = or i32 %a5l, %s5m
  %m5h = lshr i32 %sw1_8, 2
  %m5m = and i32 %m5h, 48
  %m5i = or i32 %a5m, %m5m
  %a6l = and i32 %sw2_16, 15
  %a6h = lshr i32 %sw2_16, 4
  %a6m = and i32 %a6h, 15
  %s6h = lshr i32 %sw0_16, 2
  %s6m = and i32 %s6h, 48
  %s6i = or i32 %a6l, %s6m
  %m6h = lshr i32 %sw1_16, 2
  %m6m = and i32 %m6h, 48
  %m6i = or i32 %a6m, %m6m
  %a7l = and i32 %sw2_24, 15
  %a7h = lshr i32 %sw2_24, 4
  %a7m = and i32 %a7h, 15
  %s7h = lshr i32 %sw0_24, 2
  %s7m = and i32 %s7h, 48
  %s7i = or i32 %a7l, %s7m
  %m7h = lshr i32 %sw1_24, 2
  %m7m = and i32 %m7h, 48
  %m7i = or i32 %a7m, %m7m

  %sf0 = uitofp i32 %s0i to float
  %mf0 = uitofp i32 %m0i to float
  %dd0 = fmul float %d, %sf0
  %mm0 = fmul float %dmin, %mf0
  %sf1 = uitofp i32 %s1i to float
  %mf1 = uitofp i32 %m1i to float
  %dd1 = fmul float %d, %sf1
  %mm1 = fmul float %dmin, %mf1
  %sf2 = uitofp i32 %s2i to float
  %mf2 = uitofp i32 %m2i to float
  %dd2 = fmul float %d, %sf2
  %mm2 = fmul float %dmin, %mf2
  %sf3 = uitofp i32 %s3i to float
  %mf3 = uitofp i32 %m3i to float
  %dd3 = fmul float %d, %sf3
  %mm3 = fmul float %dmin, %mf3
  %sf4 = uitofp i32 %s4i to float
  %mf4 = uitofp i32 %m4i to float
  %dd4 = fmul float %d, %sf4
  %mm4 = fmul float %dmin, %mf4
  %sf5 = uitofp i32 %s5i to float
  %mf5 = uitofp i32 %m5i to float
  %dd5 = fmul float %d, %sf5
  %mm5 = fmul float %dmin, %mf5
  %sf6 = uitofp i32 %s6i to float
  %mf6 = uitofp i32 %m6i to float
  %dd6 = fmul float %d, %sf6
  %mm6 = fmul float %dmin, %mf6
  %sf7 = uitofp i32 %s7i to float
  %mf7 = uitofp i32 %m7i to float
  %dd7 = fmul float %d, %sf7
  %mm7 = fmul float %dmin, %mf7
  %pqs_g0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pqs_g0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 64
  %px_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 0
  %xa_g0_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_0)
  %wb_g0_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %acc_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc)
  %px_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 16
  %xa_g0_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_1)
  %wb_g0_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %acc_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc_g0_0)
  %px_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 32
  %xa_g0_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_2)
  %wb_g0_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %acc_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc_g0_1)
  %px_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 48
  %xa_g0_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g0_3)
  %wb_g0_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %acc_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %px_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 64
  %xa_g1_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_0)
  %wb_g1_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %acc_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc_g0_3)
  %px_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 80
  %xa_g1_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_1)
  %wb_g1_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %acc_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc_g1_0)
  %px_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 96
  %xa_g1_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_2)
  %wb_g1_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %acc_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc_g1_1)
  %px_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 112
  %xa_g1_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g1_3)
  %wb_g1_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %acc_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %px_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 128
  %xa_g2_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_0)
  %wb_g2_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %acc_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc_g1_3)
  %px_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 144
  %xa_g2_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_1)
  %wb_g2_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %acc_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc_g2_0)
  %px_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 160
  %xa_g2_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_2)
  %wb_g2_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %acc_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc_g2_1)
  %px_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 176
  %xa_g2_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g2_3)
  %wb_g2_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %acc_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %px_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 192
  %xa_g3_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_0)
  %wb_g3_0 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %acc_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc_g2_3)
  %px_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 208
  %xa_g3_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_1)
  %wb_g3_1 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %acc_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc_g3_0)
  %px_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 224
  %xa_g3_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_2)
  %wb_g3_2 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %acc_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc_g3_1)
  %px_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 240
  %xa_g3_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px_g3_3)
  %wb_g3_3 = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %acc_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %b_0 = add i32 %half, 0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc_g3_3, i32 0
  %sc_0 = fmul float %v_0, %scale
  %b64_0 = zext i32 %b_0 to i64
  %yo_0 = mul i64 %b64_0, %y_stride
  %yi_0 = add i64 %yo_0, %y_col
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
st_n0:
  %b_1 = add i32 %half, 2
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc_g3_3, i32 1
  %sc_1 = fmul float %v_1, %scale
  %b64_1 = zext i32 %b_1 to i64
  %yo_1 = mul i64 %b64_1, %y_stride
  %yi_1 = add i64 %yo_1, %y_col
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
st_n1:
  %b_2 = add i32 %half, 4
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc_g3_3, i32 2
  %sc_2 = fmul float %v_2, %scale
  %b64_2 = zext i32 %b_2 to i64
  %yo_2 = mul i64 %b64_2, %y_stride
  %yi_2 = add i64 %yo_2, %y_col
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
st_n2:
  %b_3 = add i32 %half, 6
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc_g3_3, i32 3
  %sc_3 = fmul float %v_3, %scale
  %b64_3 = zext i32 %b_3 to i64
  %yo_3 = mul i64 %b64_3, %y_stride
  %yi_3 = add i64 %yo_3, %y_col
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
st_n3:
  %b_4 = add i32 %half, 8
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc_g3_3, i32 4
  %sc_4 = fmul float %v_4, %scale
  %b64_4 = zext i32 %b_4 to i64
  %yo_4 = mul i64 %b64_4, %y_stride
  %yi_4 = add i64 %yo_4, %y_col
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
st_n4:
  %b_5 = add i32 %half, 10
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc_g3_3, i32 5
  %sc_5 = fmul float %v_5, %scale
  %b64_5 = zext i32 %b_5 to i64
  %yo_5 = mul i64 %b64_5, %y_stride
  %yi_5 = add i64 %yo_5, %y_col
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
st_n5:
  %b_6 = add i32 %half, 12
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc_g3_3, i32 6
  %sc_6 = fmul float %v_6, %scale
  %b64_6 = zext i32 %b_6 to i64
  %yo_6 = mul i64 %b64_6, %y_stride
  %yi_6 = add i64 %yo_6, %y_col
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
st_n6:
  %b_7 = add i32 %half, 14
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc_g3_3, i32 7
  %sc_7 = fmul float %v_7, %scale
  %b64_7 = zext i32 %b_7 to i64
  %yo_7 = mul i64 %b64_7, %y_stride
  %yi_7 = add i64 %yo_7, %y_col
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %st_n7
st_n7:
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_b3_v2_w32 — Vectorized 8x4 Q5K Batched B=1..3 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_b3_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 176
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %x_stride = add i64 %K64, 0
  %y_stride = add i64 %M64, 0
  %y_off  = add i64 %row64, 0
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %l4_4   = shl i32 %l4, 2
  %qs_bo  = add i32 48, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo  = add i32 16, %l4_4
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo  = and i32 %sg, 1
  %sc_sh  = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh  = shl i32 %sg, 1
  %sg64k  = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0_sel = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %xb0     = getelementptr inbounds float, ptr addrspace(1) %xb0_sel, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1_sel = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %xb1     = getelementptr inbounds float, ptr addrspace(1) %xb1_sel, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2_sel = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %xb2     = getelementptr inbounds float, ptr addrspace(1) %xb2_sel, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qsw  = load i32, ptr addrspace(1) %pqs, align 4

  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qh_bo64
  %qhw  = load i32, ptr addrspace(1) %pqh, align 4
  %qhs  = lshr i32 %qhw, %qh_sh
  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*sg, is1=2*sg+1)
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_n  = lshr i32 %w2_s, 8
  %b0l   = and i32 %w2_s, 15
  %b0h   = lshr i32 %w2_s, 4
  %b0hm  = and i32 %b0h, 15
  %b1l   = and i32 %w2_n, 15
  %b1h   = lshr i32 %w2_n, 4
  %b1hm  = and i32 %b1h, 15
  %s0_h2 = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h2, 48
  %s0_b  = or i32 %b0l, %s0_hm
  %m0_h2 = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h2, 48
  %m0_b  = or i32 %b0hm, %m0_hm
  %s1_h2 = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h2, 48
  %s1_b  = or i32 %b1l, %s1_hm
  %m1_h2 = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h2, 48
  %m1_b  = or i32 %b1hm, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_b, i32 %s0_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_b, i32 %m0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_b, i32 %s1_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_b, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %mn0f  = uitofp i32 %mn0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn1f  = uitofp i32 %mn1i to float
  %dd0   = fmul float %d, %sc0f
  %mm0   = fmul float %dmin, %mn0f
  %dd1   = fmul float %d, %sc1f
  %mm1   = fmul float %dmin, %mn1f
  %neg_mm0 = fneg float %mm0
  %neg_mm1 = fneg float %mm1

  %qsw_0 = add i32 %qsw, 0
  %qhs_0 = add i32 %qhs, 0
  %ql_0 = and i32 %qsw_0, 15
  %qhr_0 = lshr i32 %qsw_0, 4
  %qh_0 = and i32 %qhr_0, 15
  %hl_0 = shl i32 %qhs_0, 4
  %hlm_0 = and i32 %hl_0, 16
  %vl_0 = or i32 %ql_0, %hlm_0
  %hh_0 = shl i32 %qhs_0, 3
  %hhm_0 = and i32 %hh_0, 16
  %vh_0 = or i32 %qh_0, %hhm_0
  %fl_0 = uitofp i32 %vl_0 to float
  %fh_0 = uitofp i32 %vh_0 to float
  %qsw_1 = lshr i32 %qsw, 8
  %qhs_1 = lshr i32 %qhs, 8
  %ql_1 = and i32 %qsw_1, 15
  %qhr_1 = lshr i32 %qsw_1, 4
  %qh_1 = and i32 %qhr_1, 15
  %hl_1 = shl i32 %qhs_1, 4
  %hlm_1 = and i32 %hl_1, 16
  %vl_1 = or i32 %ql_1, %hlm_1
  %hh_1 = shl i32 %qhs_1, 3
  %hhm_1 = and i32 %hh_1, 16
  %vh_1 = or i32 %qh_1, %hhm_1
  %fl_1 = uitofp i32 %vl_1 to float
  %fh_1 = uitofp i32 %vh_1 to float
  %qsw_2 = lshr i32 %qsw, 16
  %qhs_2 = lshr i32 %qhs, 16
  %ql_2 = and i32 %qsw_2, 15
  %qhr_2 = lshr i32 %qsw_2, 4
  %qh_2 = and i32 %qhr_2, 15
  %hl_2 = shl i32 %qhs_2, 4
  %hlm_2 = and i32 %hl_2, 16
  %vl_2 = or i32 %ql_2, %hlm_2
  %hh_2 = shl i32 %qhs_2, 3
  %hhm_2 = and i32 %hh_2, 16
  %vh_2 = or i32 %qh_2, %hhm_2
  %fl_2 = uitofp i32 %vl_2 to float
  %fh_2 = uitofp i32 %vh_2 to float
  %qsw_3 = lshr i32 %qsw, 24
  %qhs_3 = lshr i32 %qhs, 24
  %ql_3 = and i32 %qsw_3, 15
  %qhr_3 = lshr i32 %qsw_3, 4
  %qh_3 = and i32 %qhr_3, 15
  %hl_3 = shl i32 %qhs_3, 4
  %hlm_3 = and i32 %hl_3, 16
  %vl_3 = or i32 %ql_3, %hlm_3
  %hh_3 = shl i32 %qhs_3, 3
  %hhm_3 = and i32 %hh_3, 16
  %vh_3 = or i32 %qh_3, %hhm_3
  %fl_3 = uitofp i32 %vl_3 to float
  %fh_3 = uitofp i32 %vh_3 to float
  %kb64 = shl i64 %bi64, 8
  %pxl_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %pxh_0 = getelementptr inbounds float, ptr addrspace(1) %pxl_0, i64 32
  %xvl_0 = load <4 x float>, ptr addrspace(1) %pxl_0, align 16
  %xvh_0 = load <4 x float>, ptr addrspace(1) %pxh_0, align 16
  %xl_0_0 = extractelement <4 x float> %xvl_0, i32 0
  %xh_0_0 = extractelement <4 x float> %xvh_0, i32 0
  %xl_0_1 = extractelement <4 x float> %xvl_0, i32 1
  %xh_0_1 = extractelement <4 x float> %xvh_0, i32 1
  %xl_0_2 = extractelement <4 x float> %xvl_0, i32 2
  %xh_0_2 = extractelement <4 x float> %xvh_0, i32 2
  %xl_0_3 = extractelement <4 x float> %xvl_0, i32 3
  %xh_0_3 = extractelement <4 x float> %xvh_0, i32 3
  %sxl01_0 = fadd float %xl_0_0, %xl_0_1
  %sxl23_0 = fadd float %xl_0_2, %xl_0_3
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh_0_0, %xh_0_1
  %sxh23_0 = fadd float %xh_0_2, %xh_0_3
  %sxh_0   = fadd float %sxh01_0, %sxh23_0
  %dl0_0 = fmul float %fl_0, %xl_0_0
  %dl1_0 = call float @llvm.fma.f32(float %fl_1, float %xl_0_1, float %dl0_0)
  %dl2_0 = call float @llvm.fma.f32(float %fl_2, float %xl_0_2, float %dl1_0)
  %dl3_0 = call float @llvm.fma.f32(float %fl_3, float %xl_0_3, float %dl2_0)
  %dh0_0 = fmul float %fh_0, %xh_0_0
  %dh1_0 = call float @llvm.fma.f32(float %fh_1, float %xh_0_1, float %dh0_0)
  %dh2_0 = call float @llvm.fma.f32(float %fh_2, float %xh_0_2, float %dh1_0)
  %dh3_0 = call float @llvm.fma.f32(float %fh_3, float %xh_0_3, float %dh2_0)
  %t0_0  = call float @llvm.fma.f32(float %dd0, float %dl3_0, float %a0)
  %t1_0  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_0, float %t0_0)
  %t2_0  = call float @llvm.fma.f32(float %dd1, float %dh3_0, float %t1_0)
  %a0_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_0, float %t2_0)
  %pxl_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %pxh_1 = getelementptr inbounds float, ptr addrspace(1) %pxl_1, i64 32
  %xvl_1 = load <4 x float>, ptr addrspace(1) %pxl_1, align 16
  %xvh_1 = load <4 x float>, ptr addrspace(1) %pxh_1, align 16
  %xl_1_0 = extractelement <4 x float> %xvl_1, i32 0
  %xh_1_0 = extractelement <4 x float> %xvh_1, i32 0
  %xl_1_1 = extractelement <4 x float> %xvl_1, i32 1
  %xh_1_1 = extractelement <4 x float> %xvh_1, i32 1
  %xl_1_2 = extractelement <4 x float> %xvl_1, i32 2
  %xh_1_2 = extractelement <4 x float> %xvh_1, i32 2
  %xl_1_3 = extractelement <4 x float> %xvl_1, i32 3
  %xh_1_3 = extractelement <4 x float> %xvh_1, i32 3
  %sxl01_1 = fadd float %xl_1_0, %xl_1_1
  %sxl23_1 = fadd float %xl_1_2, %xl_1_3
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh_1_0, %xh_1_1
  %sxh23_1 = fadd float %xh_1_2, %xh_1_3
  %sxh_1   = fadd float %sxh01_1, %sxh23_1
  %dl0_1 = fmul float %fl_0, %xl_1_0
  %dl1_1 = call float @llvm.fma.f32(float %fl_1, float %xl_1_1, float %dl0_1)
  %dl2_1 = call float @llvm.fma.f32(float %fl_2, float %xl_1_2, float %dl1_1)
  %dl3_1 = call float @llvm.fma.f32(float %fl_3, float %xl_1_3, float %dl2_1)
  %dh0_1 = fmul float %fh_0, %xh_1_0
  %dh1_1 = call float @llvm.fma.f32(float %fh_1, float %xh_1_1, float %dh0_1)
  %dh2_1 = call float @llvm.fma.f32(float %fh_2, float %xh_1_2, float %dh1_1)
  %dh3_1 = call float @llvm.fma.f32(float %fh_3, float %xh_1_3, float %dh2_1)
  %t0_1  = call float @llvm.fma.f32(float %dd0, float %dl3_1, float %a1)
  %t1_1  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_1, float %t0_1)
  %t2_1  = call float @llvm.fma.f32(float %dd1, float %dh3_1, float %t1_1)
  %a1_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_1, float %t2_1)
  %pxl_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %pxh_2 = getelementptr inbounds float, ptr addrspace(1) %pxl_2, i64 32
  %xvl_2 = load <4 x float>, ptr addrspace(1) %pxl_2, align 16
  %xvh_2 = load <4 x float>, ptr addrspace(1) %pxh_2, align 16
  %xl_2_0 = extractelement <4 x float> %xvl_2, i32 0
  %xh_2_0 = extractelement <4 x float> %xvh_2, i32 0
  %xl_2_1 = extractelement <4 x float> %xvl_2, i32 1
  %xh_2_1 = extractelement <4 x float> %xvh_2, i32 1
  %xl_2_2 = extractelement <4 x float> %xvl_2, i32 2
  %xh_2_2 = extractelement <4 x float> %xvh_2, i32 2
  %xl_2_3 = extractelement <4 x float> %xvl_2, i32 3
  %xh_2_3 = extractelement <4 x float> %xvh_2, i32 3
  %sxl01_2 = fadd float %xl_2_0, %xl_2_1
  %sxl23_2 = fadd float %xl_2_2, %xl_2_3
  %sxl_2   = fadd float %sxl01_2, %sxl23_2
  %sxh01_2 = fadd float %xh_2_0, %xh_2_1
  %sxh23_2 = fadd float %xh_2_2, %xh_2_3
  %sxh_2   = fadd float %sxh01_2, %sxh23_2
  %dl0_2 = fmul float %fl_0, %xl_2_0
  %dl1_2 = call float @llvm.fma.f32(float %fl_1, float %xl_2_1, float %dl0_2)
  %dl2_2 = call float @llvm.fma.f32(float %fl_2, float %xl_2_2, float %dl1_2)
  %dl3_2 = call float @llvm.fma.f32(float %fl_3, float %xl_2_3, float %dl2_2)
  %dh0_2 = fmul float %fh_0, %xh_2_0
  %dh1_2 = call float @llvm.fma.f32(float %fh_1, float %xh_2_1, float %dh0_2)
  %dh2_2 = call float @llvm.fma.f32(float %fh_2, float %xh_2_2, float %dh1_2)
  %dh3_2 = call float @llvm.fma.f32(float %fh_3, float %xh_2_3, float %dh2_2)
  %t0_2  = call float @llvm.fma.f32(float %dd0, float %dl3_2, float %a2)
  %t1_2  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_2, float %t0_2)
  %t2_2  = call float @llvm.fma.f32(float %dd1, float %dh3_2, float %t1_2)
  %a2_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_2, float %t2_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %r0, %scale
  %yb0_off = mul i64 0, %y_stride
  %y0_idx = add i64 %yb0_off, %y_off
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y0_idx
  br i1 %da, label %sta0, label %sts0
sta0:
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %nw0 = fadd float %old0, %sc0
  store float %nw0, ptr addrspace(1) %py0, align 4
  br label %stn0
sts0:
  store float %sc0, ptr addrspace(1) %py0, align 4
  br label %stn0
stn0:
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %r1, %scale
  %yb1_off = mul i64 1, %y_stride
  %y1_idx = add i64 %yb1_off, %y_off
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y1_idx
  br i1 %da, label %sta1, label %sts1
sta1:
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %nw1 = fadd float %old1, %sc1
  store float %nw1, ptr addrspace(1) %py1, align 4
  br label %stn1
sts1:
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %stn1
stn1:
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %r2, %scale
  %yb2_off = mul i64 2, %y_stride
  %y2_idx = add i64 %yb2_off, %y_off
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y2_idx
  br i1 %da, label %sta2, label %sts2
sta2:
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %nw2 = fadd float %old2, %sc2
  store float %nw2, ptr addrspace(1) %py2, align 4
  br label %stn2
sts2:
  store float %sc2, ptr addrspace(1) %py2, align 4
  br label %stn2
stn2:
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_b5_v2_w32 — Vectorized 8x4 Q5K Batched B=1..5 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 176
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %x_stride = add i64 %K64, 0
  %y_stride = add i64 %M64, 0
  %y_off  = add i64 %row64, 0
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %l4_4   = shl i32 %l4, 2
  %qs_bo  = add i32 48, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo  = add i32 16, %l4_4
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo  = and i32 %sg, 1
  %sc_sh  = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh  = shl i32 %sg, 1
  %sg64k  = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0_sel = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %xb0     = getelementptr inbounds float, ptr addrspace(1) %xb0_sel, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1_sel = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %xb1     = getelementptr inbounds float, ptr addrspace(1) %xb1_sel, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2_sel = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %xb2     = getelementptr inbounds float, ptr addrspace(1) %xb2_sel, i64 %x_l_off64
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %x_stride
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3_sel = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %xb3     = getelementptr inbounds float, ptr addrspace(1) %xb3_sel, i64 %x_l_off64
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %x_stride
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4_sel = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  %xb4     = getelementptr inbounds float, ptr addrspace(1) %xb4_sel, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qsw  = load i32, ptr addrspace(1) %pqs, align 4

  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qh_bo64
  %qhw  = load i32, ptr addrspace(1) %pqh, align 4
  %qhs  = lshr i32 %qhw, %qh_sh
  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*sg, is1=2*sg+1)
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_n  = lshr i32 %w2_s, 8
  %b0l   = and i32 %w2_s, 15
  %b0h   = lshr i32 %w2_s, 4
  %b0hm  = and i32 %b0h, 15
  %b1l   = and i32 %w2_n, 15
  %b1h   = lshr i32 %w2_n, 4
  %b1hm  = and i32 %b1h, 15
  %s0_h2 = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h2, 48
  %s0_b  = or i32 %b0l, %s0_hm
  %m0_h2 = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h2, 48
  %m0_b  = or i32 %b0hm, %m0_hm
  %s1_h2 = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h2, 48
  %s1_b  = or i32 %b1l, %s1_hm
  %m1_h2 = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h2, 48
  %m1_b  = or i32 %b1hm, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_b, i32 %s0_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_b, i32 %m0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_b, i32 %s1_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_b, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %mn0f  = uitofp i32 %mn0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn1f  = uitofp i32 %mn1i to float
  %dd0   = fmul float %d, %sc0f
  %mm0   = fmul float %dmin, %mn0f
  %dd1   = fmul float %d, %sc1f
  %mm1   = fmul float %dmin, %mn1f
  %neg_mm0 = fneg float %mm0
  %neg_mm1 = fneg float %mm1

  %qsw_0 = add i32 %qsw, 0
  %qhs_0 = add i32 %qhs, 0
  %ql_0 = and i32 %qsw_0, 15
  %qhr_0 = lshr i32 %qsw_0, 4
  %qh_0 = and i32 %qhr_0, 15
  %hl_0 = shl i32 %qhs_0, 4
  %hlm_0 = and i32 %hl_0, 16
  %vl_0 = or i32 %ql_0, %hlm_0
  %hh_0 = shl i32 %qhs_0, 3
  %hhm_0 = and i32 %hh_0, 16
  %vh_0 = or i32 %qh_0, %hhm_0
  %fl_0 = uitofp i32 %vl_0 to float
  %fh_0 = uitofp i32 %vh_0 to float
  %qsw_1 = lshr i32 %qsw, 8
  %qhs_1 = lshr i32 %qhs, 8
  %ql_1 = and i32 %qsw_1, 15
  %qhr_1 = lshr i32 %qsw_1, 4
  %qh_1 = and i32 %qhr_1, 15
  %hl_1 = shl i32 %qhs_1, 4
  %hlm_1 = and i32 %hl_1, 16
  %vl_1 = or i32 %ql_1, %hlm_1
  %hh_1 = shl i32 %qhs_1, 3
  %hhm_1 = and i32 %hh_1, 16
  %vh_1 = or i32 %qh_1, %hhm_1
  %fl_1 = uitofp i32 %vl_1 to float
  %fh_1 = uitofp i32 %vh_1 to float
  %qsw_2 = lshr i32 %qsw, 16
  %qhs_2 = lshr i32 %qhs, 16
  %ql_2 = and i32 %qsw_2, 15
  %qhr_2 = lshr i32 %qsw_2, 4
  %qh_2 = and i32 %qhr_2, 15
  %hl_2 = shl i32 %qhs_2, 4
  %hlm_2 = and i32 %hl_2, 16
  %vl_2 = or i32 %ql_2, %hlm_2
  %hh_2 = shl i32 %qhs_2, 3
  %hhm_2 = and i32 %hh_2, 16
  %vh_2 = or i32 %qh_2, %hhm_2
  %fl_2 = uitofp i32 %vl_2 to float
  %fh_2 = uitofp i32 %vh_2 to float
  %qsw_3 = lshr i32 %qsw, 24
  %qhs_3 = lshr i32 %qhs, 24
  %ql_3 = and i32 %qsw_3, 15
  %qhr_3 = lshr i32 %qsw_3, 4
  %qh_3 = and i32 %qhr_3, 15
  %hl_3 = shl i32 %qhs_3, 4
  %hlm_3 = and i32 %hl_3, 16
  %vl_3 = or i32 %ql_3, %hlm_3
  %hh_3 = shl i32 %qhs_3, 3
  %hhm_3 = and i32 %hh_3, 16
  %vh_3 = or i32 %qh_3, %hhm_3
  %fl_3 = uitofp i32 %vl_3 to float
  %fh_3 = uitofp i32 %vh_3 to float
  %kb64 = shl i64 %bi64, 8
  %pxl_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %pxh_0 = getelementptr inbounds float, ptr addrspace(1) %pxl_0, i64 32
  %xvl_0 = load <4 x float>, ptr addrspace(1) %pxl_0, align 16
  %xvh_0 = load <4 x float>, ptr addrspace(1) %pxh_0, align 16
  %xl_0_0 = extractelement <4 x float> %xvl_0, i32 0
  %xh_0_0 = extractelement <4 x float> %xvh_0, i32 0
  %xl_0_1 = extractelement <4 x float> %xvl_0, i32 1
  %xh_0_1 = extractelement <4 x float> %xvh_0, i32 1
  %xl_0_2 = extractelement <4 x float> %xvl_0, i32 2
  %xh_0_2 = extractelement <4 x float> %xvh_0, i32 2
  %xl_0_3 = extractelement <4 x float> %xvl_0, i32 3
  %xh_0_3 = extractelement <4 x float> %xvh_0, i32 3
  %sxl01_0 = fadd float %xl_0_0, %xl_0_1
  %sxl23_0 = fadd float %xl_0_2, %xl_0_3
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh_0_0, %xh_0_1
  %sxh23_0 = fadd float %xh_0_2, %xh_0_3
  %sxh_0   = fadd float %sxh01_0, %sxh23_0
  %dl0_0 = fmul float %fl_0, %xl_0_0
  %dl1_0 = call float @llvm.fma.f32(float %fl_1, float %xl_0_1, float %dl0_0)
  %dl2_0 = call float @llvm.fma.f32(float %fl_2, float %xl_0_2, float %dl1_0)
  %dl3_0 = call float @llvm.fma.f32(float %fl_3, float %xl_0_3, float %dl2_0)
  %dh0_0 = fmul float %fh_0, %xh_0_0
  %dh1_0 = call float @llvm.fma.f32(float %fh_1, float %xh_0_1, float %dh0_0)
  %dh2_0 = call float @llvm.fma.f32(float %fh_2, float %xh_0_2, float %dh1_0)
  %dh3_0 = call float @llvm.fma.f32(float %fh_3, float %xh_0_3, float %dh2_0)
  %t0_0  = call float @llvm.fma.f32(float %dd0, float %dl3_0, float %a0)
  %t1_0  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_0, float %t0_0)
  %t2_0  = call float @llvm.fma.f32(float %dd1, float %dh3_0, float %t1_0)
  %a0_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_0, float %t2_0)
  %pxl_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %pxh_1 = getelementptr inbounds float, ptr addrspace(1) %pxl_1, i64 32
  %xvl_1 = load <4 x float>, ptr addrspace(1) %pxl_1, align 16
  %xvh_1 = load <4 x float>, ptr addrspace(1) %pxh_1, align 16
  %xl_1_0 = extractelement <4 x float> %xvl_1, i32 0
  %xh_1_0 = extractelement <4 x float> %xvh_1, i32 0
  %xl_1_1 = extractelement <4 x float> %xvl_1, i32 1
  %xh_1_1 = extractelement <4 x float> %xvh_1, i32 1
  %xl_1_2 = extractelement <4 x float> %xvl_1, i32 2
  %xh_1_2 = extractelement <4 x float> %xvh_1, i32 2
  %xl_1_3 = extractelement <4 x float> %xvl_1, i32 3
  %xh_1_3 = extractelement <4 x float> %xvh_1, i32 3
  %sxl01_1 = fadd float %xl_1_0, %xl_1_1
  %sxl23_1 = fadd float %xl_1_2, %xl_1_3
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh_1_0, %xh_1_1
  %sxh23_1 = fadd float %xh_1_2, %xh_1_3
  %sxh_1   = fadd float %sxh01_1, %sxh23_1
  %dl0_1 = fmul float %fl_0, %xl_1_0
  %dl1_1 = call float @llvm.fma.f32(float %fl_1, float %xl_1_1, float %dl0_1)
  %dl2_1 = call float @llvm.fma.f32(float %fl_2, float %xl_1_2, float %dl1_1)
  %dl3_1 = call float @llvm.fma.f32(float %fl_3, float %xl_1_3, float %dl2_1)
  %dh0_1 = fmul float %fh_0, %xh_1_0
  %dh1_1 = call float @llvm.fma.f32(float %fh_1, float %xh_1_1, float %dh0_1)
  %dh2_1 = call float @llvm.fma.f32(float %fh_2, float %xh_1_2, float %dh1_1)
  %dh3_1 = call float @llvm.fma.f32(float %fh_3, float %xh_1_3, float %dh2_1)
  %t0_1  = call float @llvm.fma.f32(float %dd0, float %dl3_1, float %a1)
  %t1_1  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_1, float %t0_1)
  %t2_1  = call float @llvm.fma.f32(float %dd1, float %dh3_1, float %t1_1)
  %a1_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_1, float %t2_1)
  %pxl_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %pxh_2 = getelementptr inbounds float, ptr addrspace(1) %pxl_2, i64 32
  %xvl_2 = load <4 x float>, ptr addrspace(1) %pxl_2, align 16
  %xvh_2 = load <4 x float>, ptr addrspace(1) %pxh_2, align 16
  %xl_2_0 = extractelement <4 x float> %xvl_2, i32 0
  %xh_2_0 = extractelement <4 x float> %xvh_2, i32 0
  %xl_2_1 = extractelement <4 x float> %xvl_2, i32 1
  %xh_2_1 = extractelement <4 x float> %xvh_2, i32 1
  %xl_2_2 = extractelement <4 x float> %xvl_2, i32 2
  %xh_2_2 = extractelement <4 x float> %xvh_2, i32 2
  %xl_2_3 = extractelement <4 x float> %xvl_2, i32 3
  %xh_2_3 = extractelement <4 x float> %xvh_2, i32 3
  %sxl01_2 = fadd float %xl_2_0, %xl_2_1
  %sxl23_2 = fadd float %xl_2_2, %xl_2_3
  %sxl_2   = fadd float %sxl01_2, %sxl23_2
  %sxh01_2 = fadd float %xh_2_0, %xh_2_1
  %sxh23_2 = fadd float %xh_2_2, %xh_2_3
  %sxh_2   = fadd float %sxh01_2, %sxh23_2
  %dl0_2 = fmul float %fl_0, %xl_2_0
  %dl1_2 = call float @llvm.fma.f32(float %fl_1, float %xl_2_1, float %dl0_2)
  %dl2_2 = call float @llvm.fma.f32(float %fl_2, float %xl_2_2, float %dl1_2)
  %dl3_2 = call float @llvm.fma.f32(float %fl_3, float %xl_2_3, float %dl2_2)
  %dh0_2 = fmul float %fh_0, %xh_2_0
  %dh1_2 = call float @llvm.fma.f32(float %fh_1, float %xh_2_1, float %dh0_2)
  %dh2_2 = call float @llvm.fma.f32(float %fh_2, float %xh_2_2, float %dh1_2)
  %dh3_2 = call float @llvm.fma.f32(float %fh_3, float %xh_2_3, float %dh2_2)
  %t0_2  = call float @llvm.fma.f32(float %dd0, float %dl3_2, float %a2)
  %t1_2  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_2, float %t0_2)
  %t2_2  = call float @llvm.fma.f32(float %dd1, float %dh3_2, float %t1_2)
  %a2_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_2, float %t2_2)
  %pxl_3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb64
  %pxh_3 = getelementptr inbounds float, ptr addrspace(1) %pxl_3, i64 32
  %xvl_3 = load <4 x float>, ptr addrspace(1) %pxl_3, align 16
  %xvh_3 = load <4 x float>, ptr addrspace(1) %pxh_3, align 16
  %xl_3_0 = extractelement <4 x float> %xvl_3, i32 0
  %xh_3_0 = extractelement <4 x float> %xvh_3, i32 0
  %xl_3_1 = extractelement <4 x float> %xvl_3, i32 1
  %xh_3_1 = extractelement <4 x float> %xvh_3, i32 1
  %xl_3_2 = extractelement <4 x float> %xvl_3, i32 2
  %xh_3_2 = extractelement <4 x float> %xvh_3, i32 2
  %xl_3_3 = extractelement <4 x float> %xvl_3, i32 3
  %xh_3_3 = extractelement <4 x float> %xvh_3, i32 3
  %sxl01_3 = fadd float %xl_3_0, %xl_3_1
  %sxl23_3 = fadd float %xl_3_2, %xl_3_3
  %sxl_3   = fadd float %sxl01_3, %sxl23_3
  %sxh01_3 = fadd float %xh_3_0, %xh_3_1
  %sxh23_3 = fadd float %xh_3_2, %xh_3_3
  %sxh_3   = fadd float %sxh01_3, %sxh23_3
  %dl0_3 = fmul float %fl_0, %xl_3_0
  %dl1_3 = call float @llvm.fma.f32(float %fl_1, float %xl_3_1, float %dl0_3)
  %dl2_3 = call float @llvm.fma.f32(float %fl_2, float %xl_3_2, float %dl1_3)
  %dl3_3 = call float @llvm.fma.f32(float %fl_3, float %xl_3_3, float %dl2_3)
  %dh0_3 = fmul float %fh_0, %xh_3_0
  %dh1_3 = call float @llvm.fma.f32(float %fh_1, float %xh_3_1, float %dh0_3)
  %dh2_3 = call float @llvm.fma.f32(float %fh_2, float %xh_3_2, float %dh1_3)
  %dh3_3 = call float @llvm.fma.f32(float %fh_3, float %xh_3_3, float %dh2_3)
  %t0_3  = call float @llvm.fma.f32(float %dd0, float %dl3_3, float %a3)
  %t1_3  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_3, float %t0_3)
  %t2_3  = call float @llvm.fma.f32(float %dd1, float %dh3_3, float %t1_3)
  %a3_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_3, float %t2_3)
  %pxl_4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb64
  %pxh_4 = getelementptr inbounds float, ptr addrspace(1) %pxl_4, i64 32
  %xvl_4 = load <4 x float>, ptr addrspace(1) %pxl_4, align 16
  %xvh_4 = load <4 x float>, ptr addrspace(1) %pxh_4, align 16
  %xl_4_0 = extractelement <4 x float> %xvl_4, i32 0
  %xh_4_0 = extractelement <4 x float> %xvh_4, i32 0
  %xl_4_1 = extractelement <4 x float> %xvl_4, i32 1
  %xh_4_1 = extractelement <4 x float> %xvh_4, i32 1
  %xl_4_2 = extractelement <4 x float> %xvl_4, i32 2
  %xh_4_2 = extractelement <4 x float> %xvh_4, i32 2
  %xl_4_3 = extractelement <4 x float> %xvl_4, i32 3
  %xh_4_3 = extractelement <4 x float> %xvh_4, i32 3
  %sxl01_4 = fadd float %xl_4_0, %xl_4_1
  %sxl23_4 = fadd float %xl_4_2, %xl_4_3
  %sxl_4   = fadd float %sxl01_4, %sxl23_4
  %sxh01_4 = fadd float %xh_4_0, %xh_4_1
  %sxh23_4 = fadd float %xh_4_2, %xh_4_3
  %sxh_4   = fadd float %sxh01_4, %sxh23_4
  %dl0_4 = fmul float %fl_0, %xl_4_0
  %dl1_4 = call float @llvm.fma.f32(float %fl_1, float %xl_4_1, float %dl0_4)
  %dl2_4 = call float @llvm.fma.f32(float %fl_2, float %xl_4_2, float %dl1_4)
  %dl3_4 = call float @llvm.fma.f32(float %fl_3, float %xl_4_3, float %dl2_4)
  %dh0_4 = fmul float %fh_0, %xh_4_0
  %dh1_4 = call float @llvm.fma.f32(float %fh_1, float %xh_4_1, float %dh0_4)
  %dh2_4 = call float @llvm.fma.f32(float %fh_2, float %xh_4_2, float %dh1_4)
  %dh3_4 = call float @llvm.fma.f32(float %fh_3, float %xh_4_3, float %dh2_4)
  %t0_4  = call float @llvm.fma.f32(float %dd0, float %dl3_4, float %a4)
  %t1_4  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_4, float %t0_4)
  %t2_4  = call float @llvm.fma.f32(float %dd1, float %dh3_4, float %t1_4)
  %a4_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_4, float %t2_4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %r3 = call float @w4_wave32_sum(float %a3_n)
  %r4 = call float @w4_wave32_sum(float %a4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %r0, %scale
  %yb0_off = mul i64 0, %y_stride
  %y0_idx = add i64 %yb0_off, %y_off
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y0_idx
  br i1 %da, label %sta0, label %sts0
sta0:
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %nw0 = fadd float %old0, %sc0
  store float %nw0, ptr addrspace(1) %py0, align 4
  br label %stn0
sts0:
  store float %sc0, ptr addrspace(1) %py0, align 4
  br label %stn0
stn0:
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %r1, %scale
  %yb1_off = mul i64 1, %y_stride
  %y1_idx = add i64 %yb1_off, %y_off
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y1_idx
  br i1 %da, label %sta1, label %sts1
sta1:
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %nw1 = fadd float %old1, %sc1
  store float %nw1, ptr addrspace(1) %py1, align 4
  br label %stn1
sts1:
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %stn1
stn1:
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %r2, %scale
  %yb2_off = mul i64 2, %y_stride
  %y2_idx = add i64 %yb2_off, %y_off
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y2_idx
  br i1 %da, label %sta2, label %sts2
sta2:
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %nw2 = fadd float %old2, %sc2
  store float %nw2, ptr addrspace(1) %py2, align 4
  br label %stn2
sts2:
  store float %sc2, ptr addrspace(1) %py2, align 4
  br label %stn2
stn2:
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %r3, %scale
  %yb3_off = mul i64 3, %y_stride
  %y3_idx = add i64 %yb3_off, %y_off
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y3_idx
  br i1 %da, label %sta3, label %sts3
sta3:
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %nw3 = fadd float %old3, %sc3
  store float %nw3, ptr addrspace(1) %py3, align 4
  br label %stn3
sts3:
  store float %sc3, ptr addrspace(1) %py3, align 4
  br label %stn3
stn3:
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %r4, %scale
  %yb4_off = mul i64 4, %y_stride
  %y4_idx = add i64 %yb4_off, %y_off
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y4_idx
  br i1 %da, label %sta4, label %sts4
sta4:
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %nw4 = fadd float %old4, %sc4
  store float %nw4, ptr addrspace(1) %py4, align 4
  br label %stn4
sts4:
  store float %sc4, ptr addrspace(1) %py4, align 4
  br label %stn4
stn4:
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_b3_v2_w32 — Vectorized 8x4 Q5K Batched B=1..3 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_b3_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %grow = add i32 %row0, %wave
  %Mtot = mul i32 %G, %M_grp
  %ok   = icmp ult i32 %grow, %Mtot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %grow, %M_grp
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %Kg64   = zext i32 %K_grp to i64
  %G64    = zext i32 %G to i64
  %Mtot64 = zext i32 %Mtot to i64
  %grow64 = zext i32 %grow to i64
  %grp64  = zext i32 %grp to i64
  %row_b  = mul i64 %nb64, 176
  %w_off  = mul i64 %grow64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_g_off = mul i64 %grp64, %Kg64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_g_off
  %x_stride = mul i64 %G64, %Kg64
  %y_stride = add i64 %Mtot64, 0
  %y_off  = add i64 %grow64, 0
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %l4_4   = shl i32 %l4, 2
  %qs_bo  = add i32 48, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo  = add i32 16, %l4_4
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo  = and i32 %sg, 1
  %sc_sh  = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh  = shl i32 %sg, 1
  %sg64k  = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0_sel = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %xb0     = getelementptr inbounds float, ptr addrspace(1) %xb0_sel, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1_sel = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %xb1     = getelementptr inbounds float, ptr addrspace(1) %xb1_sel, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2_sel = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %xb2     = getelementptr inbounds float, ptr addrspace(1) %xb2_sel, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qsw  = load i32, ptr addrspace(1) %pqs, align 4

  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qh_bo64
  %qhw  = load i32, ptr addrspace(1) %pqh, align 4
  %qhs  = lshr i32 %qhw, %qh_sh
  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*sg, is1=2*sg+1)
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_n  = lshr i32 %w2_s, 8
  %b0l   = and i32 %w2_s, 15
  %b0h   = lshr i32 %w2_s, 4
  %b0hm  = and i32 %b0h, 15
  %b1l   = and i32 %w2_n, 15
  %b1h   = lshr i32 %w2_n, 4
  %b1hm  = and i32 %b1h, 15
  %s0_h2 = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h2, 48
  %s0_b  = or i32 %b0l, %s0_hm
  %m0_h2 = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h2, 48
  %m0_b  = or i32 %b0hm, %m0_hm
  %s1_h2 = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h2, 48
  %s1_b  = or i32 %b1l, %s1_hm
  %m1_h2 = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h2, 48
  %m1_b  = or i32 %b1hm, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_b, i32 %s0_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_b, i32 %m0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_b, i32 %s1_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_b, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %mn0f  = uitofp i32 %mn0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn1f  = uitofp i32 %mn1i to float
  %dd0   = fmul float %d, %sc0f
  %mm0   = fmul float %dmin, %mn0f
  %dd1   = fmul float %d, %sc1f
  %mm1   = fmul float %dmin, %mn1f
  %neg_mm0 = fneg float %mm0
  %neg_mm1 = fneg float %mm1

  %qsw_0 = add i32 %qsw, 0
  %qhs_0 = add i32 %qhs, 0
  %ql_0 = and i32 %qsw_0, 15
  %qhr_0 = lshr i32 %qsw_0, 4
  %qh_0 = and i32 %qhr_0, 15
  %hl_0 = shl i32 %qhs_0, 4
  %hlm_0 = and i32 %hl_0, 16
  %vl_0 = or i32 %ql_0, %hlm_0
  %hh_0 = shl i32 %qhs_0, 3
  %hhm_0 = and i32 %hh_0, 16
  %vh_0 = or i32 %qh_0, %hhm_0
  %fl_0 = uitofp i32 %vl_0 to float
  %fh_0 = uitofp i32 %vh_0 to float
  %qsw_1 = lshr i32 %qsw, 8
  %qhs_1 = lshr i32 %qhs, 8
  %ql_1 = and i32 %qsw_1, 15
  %qhr_1 = lshr i32 %qsw_1, 4
  %qh_1 = and i32 %qhr_1, 15
  %hl_1 = shl i32 %qhs_1, 4
  %hlm_1 = and i32 %hl_1, 16
  %vl_1 = or i32 %ql_1, %hlm_1
  %hh_1 = shl i32 %qhs_1, 3
  %hhm_1 = and i32 %hh_1, 16
  %vh_1 = or i32 %qh_1, %hhm_1
  %fl_1 = uitofp i32 %vl_1 to float
  %fh_1 = uitofp i32 %vh_1 to float
  %qsw_2 = lshr i32 %qsw, 16
  %qhs_2 = lshr i32 %qhs, 16
  %ql_2 = and i32 %qsw_2, 15
  %qhr_2 = lshr i32 %qsw_2, 4
  %qh_2 = and i32 %qhr_2, 15
  %hl_2 = shl i32 %qhs_2, 4
  %hlm_2 = and i32 %hl_2, 16
  %vl_2 = or i32 %ql_2, %hlm_2
  %hh_2 = shl i32 %qhs_2, 3
  %hhm_2 = and i32 %hh_2, 16
  %vh_2 = or i32 %qh_2, %hhm_2
  %fl_2 = uitofp i32 %vl_2 to float
  %fh_2 = uitofp i32 %vh_2 to float
  %qsw_3 = lshr i32 %qsw, 24
  %qhs_3 = lshr i32 %qhs, 24
  %ql_3 = and i32 %qsw_3, 15
  %qhr_3 = lshr i32 %qsw_3, 4
  %qh_3 = and i32 %qhr_3, 15
  %hl_3 = shl i32 %qhs_3, 4
  %hlm_3 = and i32 %hl_3, 16
  %vl_3 = or i32 %ql_3, %hlm_3
  %hh_3 = shl i32 %qhs_3, 3
  %hhm_3 = and i32 %hh_3, 16
  %vh_3 = or i32 %qh_3, %hhm_3
  %fl_3 = uitofp i32 %vl_3 to float
  %fh_3 = uitofp i32 %vh_3 to float
  %kb64 = shl i64 %bi64, 8
  %pxl_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %pxh_0 = getelementptr inbounds float, ptr addrspace(1) %pxl_0, i64 32
  %xvl_0 = load <4 x float>, ptr addrspace(1) %pxl_0, align 16
  %xvh_0 = load <4 x float>, ptr addrspace(1) %pxh_0, align 16
  %xl_0_0 = extractelement <4 x float> %xvl_0, i32 0
  %xh_0_0 = extractelement <4 x float> %xvh_0, i32 0
  %xl_0_1 = extractelement <4 x float> %xvl_0, i32 1
  %xh_0_1 = extractelement <4 x float> %xvh_0, i32 1
  %xl_0_2 = extractelement <4 x float> %xvl_0, i32 2
  %xh_0_2 = extractelement <4 x float> %xvh_0, i32 2
  %xl_0_3 = extractelement <4 x float> %xvl_0, i32 3
  %xh_0_3 = extractelement <4 x float> %xvh_0, i32 3
  %sxl01_0 = fadd float %xl_0_0, %xl_0_1
  %sxl23_0 = fadd float %xl_0_2, %xl_0_3
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh_0_0, %xh_0_1
  %sxh23_0 = fadd float %xh_0_2, %xh_0_3
  %sxh_0   = fadd float %sxh01_0, %sxh23_0
  %dl0_0 = fmul float %fl_0, %xl_0_0
  %dl1_0 = call float @llvm.fma.f32(float %fl_1, float %xl_0_1, float %dl0_0)
  %dl2_0 = call float @llvm.fma.f32(float %fl_2, float %xl_0_2, float %dl1_0)
  %dl3_0 = call float @llvm.fma.f32(float %fl_3, float %xl_0_3, float %dl2_0)
  %dh0_0 = fmul float %fh_0, %xh_0_0
  %dh1_0 = call float @llvm.fma.f32(float %fh_1, float %xh_0_1, float %dh0_0)
  %dh2_0 = call float @llvm.fma.f32(float %fh_2, float %xh_0_2, float %dh1_0)
  %dh3_0 = call float @llvm.fma.f32(float %fh_3, float %xh_0_3, float %dh2_0)
  %t0_0  = call float @llvm.fma.f32(float %dd0, float %dl3_0, float %a0)
  %t1_0  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_0, float %t0_0)
  %t2_0  = call float @llvm.fma.f32(float %dd1, float %dh3_0, float %t1_0)
  %a0_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_0, float %t2_0)
  %pxl_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %pxh_1 = getelementptr inbounds float, ptr addrspace(1) %pxl_1, i64 32
  %xvl_1 = load <4 x float>, ptr addrspace(1) %pxl_1, align 16
  %xvh_1 = load <4 x float>, ptr addrspace(1) %pxh_1, align 16
  %xl_1_0 = extractelement <4 x float> %xvl_1, i32 0
  %xh_1_0 = extractelement <4 x float> %xvh_1, i32 0
  %xl_1_1 = extractelement <4 x float> %xvl_1, i32 1
  %xh_1_1 = extractelement <4 x float> %xvh_1, i32 1
  %xl_1_2 = extractelement <4 x float> %xvl_1, i32 2
  %xh_1_2 = extractelement <4 x float> %xvh_1, i32 2
  %xl_1_3 = extractelement <4 x float> %xvl_1, i32 3
  %xh_1_3 = extractelement <4 x float> %xvh_1, i32 3
  %sxl01_1 = fadd float %xl_1_0, %xl_1_1
  %sxl23_1 = fadd float %xl_1_2, %xl_1_3
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh_1_0, %xh_1_1
  %sxh23_1 = fadd float %xh_1_2, %xh_1_3
  %sxh_1   = fadd float %sxh01_1, %sxh23_1
  %dl0_1 = fmul float %fl_0, %xl_1_0
  %dl1_1 = call float @llvm.fma.f32(float %fl_1, float %xl_1_1, float %dl0_1)
  %dl2_1 = call float @llvm.fma.f32(float %fl_2, float %xl_1_2, float %dl1_1)
  %dl3_1 = call float @llvm.fma.f32(float %fl_3, float %xl_1_3, float %dl2_1)
  %dh0_1 = fmul float %fh_0, %xh_1_0
  %dh1_1 = call float @llvm.fma.f32(float %fh_1, float %xh_1_1, float %dh0_1)
  %dh2_1 = call float @llvm.fma.f32(float %fh_2, float %xh_1_2, float %dh1_1)
  %dh3_1 = call float @llvm.fma.f32(float %fh_3, float %xh_1_3, float %dh2_1)
  %t0_1  = call float @llvm.fma.f32(float %dd0, float %dl3_1, float %a1)
  %t1_1  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_1, float %t0_1)
  %t2_1  = call float @llvm.fma.f32(float %dd1, float %dh3_1, float %t1_1)
  %a1_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_1, float %t2_1)
  %pxl_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %pxh_2 = getelementptr inbounds float, ptr addrspace(1) %pxl_2, i64 32
  %xvl_2 = load <4 x float>, ptr addrspace(1) %pxl_2, align 16
  %xvh_2 = load <4 x float>, ptr addrspace(1) %pxh_2, align 16
  %xl_2_0 = extractelement <4 x float> %xvl_2, i32 0
  %xh_2_0 = extractelement <4 x float> %xvh_2, i32 0
  %xl_2_1 = extractelement <4 x float> %xvl_2, i32 1
  %xh_2_1 = extractelement <4 x float> %xvh_2, i32 1
  %xl_2_2 = extractelement <4 x float> %xvl_2, i32 2
  %xh_2_2 = extractelement <4 x float> %xvh_2, i32 2
  %xl_2_3 = extractelement <4 x float> %xvl_2, i32 3
  %xh_2_3 = extractelement <4 x float> %xvh_2, i32 3
  %sxl01_2 = fadd float %xl_2_0, %xl_2_1
  %sxl23_2 = fadd float %xl_2_2, %xl_2_3
  %sxl_2   = fadd float %sxl01_2, %sxl23_2
  %sxh01_2 = fadd float %xh_2_0, %xh_2_1
  %sxh23_2 = fadd float %xh_2_2, %xh_2_3
  %sxh_2   = fadd float %sxh01_2, %sxh23_2
  %dl0_2 = fmul float %fl_0, %xl_2_0
  %dl1_2 = call float @llvm.fma.f32(float %fl_1, float %xl_2_1, float %dl0_2)
  %dl2_2 = call float @llvm.fma.f32(float %fl_2, float %xl_2_2, float %dl1_2)
  %dl3_2 = call float @llvm.fma.f32(float %fl_3, float %xl_2_3, float %dl2_2)
  %dh0_2 = fmul float %fh_0, %xh_2_0
  %dh1_2 = call float @llvm.fma.f32(float %fh_1, float %xh_2_1, float %dh0_2)
  %dh2_2 = call float @llvm.fma.f32(float %fh_2, float %xh_2_2, float %dh1_2)
  %dh3_2 = call float @llvm.fma.f32(float %fh_3, float %xh_2_3, float %dh2_2)
  %t0_2  = call float @llvm.fma.f32(float %dd0, float %dl3_2, float %a2)
  %t1_2  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_2, float %t0_2)
  %t2_2  = call float @llvm.fma.f32(float %dd1, float %dh3_2, float %t1_2)
  %a2_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_2, float %t2_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %r0, %scale
  %yb0_off = mul i64 0, %y_stride
  %y0_idx = add i64 %yb0_off, %y_off
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y0_idx
  store float %sc0, ptr addrspace(1) %py0, align 4
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %r1, %scale
  %yb1_off = mul i64 1, %y_stride
  %y1_idx = add i64 %yb1_off, %y_off
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y1_idx
  store float %sc1, ptr addrspace(1) %py1, align 4
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %r2, %scale
  %yb2_off = mul i64 2, %y_stride
  %y2_idx = add i64 %yb2_off, %y_off
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y2_idx
  store float %sc2, ptr addrspace(1) %py2, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_b5_v2_w32 — Vectorized 8x4 Q5K Batched B=1..5 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %grow = add i32 %row0, %wave
  %Mtot = mul i32 %G, %M_grp
  %ok   = icmp ult i32 %grow, %Mtot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %grow, %M_grp
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %Kg64   = zext i32 %K_grp to i64
  %G64    = zext i32 %G to i64
  %Mtot64 = zext i32 %Mtot to i64
  %grow64 = zext i32 %grow to i64
  %grp64  = zext i32 %grp to i64
  %row_b  = mul i64 %nb64, 176
  %w_off  = mul i64 %grow64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_g_off = mul i64 %grp64, %Kg64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_g_off
  %x_stride = mul i64 %G64, %Kg64
  %y_stride = add i64 %Mtot64, 0
  %y_off  = add i64 %grow64, 0
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %l4_4   = shl i32 %l4, 2
  %qs_bo  = add i32 48, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo  = add i32 16, %l4_4
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo  = and i32 %sg, 1
  %sc_sh  = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh  = shl i32 %sg, 1
  %sg64k  = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0_sel = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %xb0     = getelementptr inbounds float, ptr addrspace(1) %xb0_sel, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1_sel = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %xb1     = getelementptr inbounds float, ptr addrspace(1) %xb1_sel, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2_sel = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %xb2     = getelementptr inbounds float, ptr addrspace(1) %xb2_sel, i64 %x_l_off64
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %x_stride
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3_sel = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %xb3     = getelementptr inbounds float, ptr addrspace(1) %xb3_sel, i64 %x_l_off64
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %x_stride
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4_sel = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  %xb4     = getelementptr inbounds float, ptr addrspace(1) %xb4_sel, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qsw  = load i32, ptr addrspace(1) %pqs, align 4

  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qh_bo64
  %qhw  = load i32, ptr addrspace(1) %pqh, align 4
  %qhs  = lshr i32 %qhw, %qh_sh
  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*sg, is1=2*sg+1)
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_n  = lshr i32 %w2_s, 8
  %b0l   = and i32 %w2_s, 15
  %b0h   = lshr i32 %w2_s, 4
  %b0hm  = and i32 %b0h, 15
  %b1l   = and i32 %w2_n, 15
  %b1h   = lshr i32 %w2_n, 4
  %b1hm  = and i32 %b1h, 15
  %s0_h2 = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h2, 48
  %s0_b  = or i32 %b0l, %s0_hm
  %m0_h2 = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h2, 48
  %m0_b  = or i32 %b0hm, %m0_hm
  %s1_h2 = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h2, 48
  %s1_b  = or i32 %b1l, %s1_hm
  %m1_h2 = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h2, 48
  %m1_b  = or i32 %b1hm, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_b, i32 %s0_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_b, i32 %m0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_b, i32 %s1_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_b, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %mn0f  = uitofp i32 %mn0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn1f  = uitofp i32 %mn1i to float
  %dd0   = fmul float %d, %sc0f
  %mm0   = fmul float %dmin, %mn0f
  %dd1   = fmul float %d, %sc1f
  %mm1   = fmul float %dmin, %mn1f
  %neg_mm0 = fneg float %mm0
  %neg_mm1 = fneg float %mm1

  %qsw_0 = add i32 %qsw, 0
  %qhs_0 = add i32 %qhs, 0
  %ql_0 = and i32 %qsw_0, 15
  %qhr_0 = lshr i32 %qsw_0, 4
  %qh_0 = and i32 %qhr_0, 15
  %hl_0 = shl i32 %qhs_0, 4
  %hlm_0 = and i32 %hl_0, 16
  %vl_0 = or i32 %ql_0, %hlm_0
  %hh_0 = shl i32 %qhs_0, 3
  %hhm_0 = and i32 %hh_0, 16
  %vh_0 = or i32 %qh_0, %hhm_0
  %fl_0 = uitofp i32 %vl_0 to float
  %fh_0 = uitofp i32 %vh_0 to float
  %qsw_1 = lshr i32 %qsw, 8
  %qhs_1 = lshr i32 %qhs, 8
  %ql_1 = and i32 %qsw_1, 15
  %qhr_1 = lshr i32 %qsw_1, 4
  %qh_1 = and i32 %qhr_1, 15
  %hl_1 = shl i32 %qhs_1, 4
  %hlm_1 = and i32 %hl_1, 16
  %vl_1 = or i32 %ql_1, %hlm_1
  %hh_1 = shl i32 %qhs_1, 3
  %hhm_1 = and i32 %hh_1, 16
  %vh_1 = or i32 %qh_1, %hhm_1
  %fl_1 = uitofp i32 %vl_1 to float
  %fh_1 = uitofp i32 %vh_1 to float
  %qsw_2 = lshr i32 %qsw, 16
  %qhs_2 = lshr i32 %qhs, 16
  %ql_2 = and i32 %qsw_2, 15
  %qhr_2 = lshr i32 %qsw_2, 4
  %qh_2 = and i32 %qhr_2, 15
  %hl_2 = shl i32 %qhs_2, 4
  %hlm_2 = and i32 %hl_2, 16
  %vl_2 = or i32 %ql_2, %hlm_2
  %hh_2 = shl i32 %qhs_2, 3
  %hhm_2 = and i32 %hh_2, 16
  %vh_2 = or i32 %qh_2, %hhm_2
  %fl_2 = uitofp i32 %vl_2 to float
  %fh_2 = uitofp i32 %vh_2 to float
  %qsw_3 = lshr i32 %qsw, 24
  %qhs_3 = lshr i32 %qhs, 24
  %ql_3 = and i32 %qsw_3, 15
  %qhr_3 = lshr i32 %qsw_3, 4
  %qh_3 = and i32 %qhr_3, 15
  %hl_3 = shl i32 %qhs_3, 4
  %hlm_3 = and i32 %hl_3, 16
  %vl_3 = or i32 %ql_3, %hlm_3
  %hh_3 = shl i32 %qhs_3, 3
  %hhm_3 = and i32 %hh_3, 16
  %vh_3 = or i32 %qh_3, %hhm_3
  %fl_3 = uitofp i32 %vl_3 to float
  %fh_3 = uitofp i32 %vh_3 to float
  %kb64 = shl i64 %bi64, 8
  %pxl_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %pxh_0 = getelementptr inbounds float, ptr addrspace(1) %pxl_0, i64 32
  %xvl_0 = load <4 x float>, ptr addrspace(1) %pxl_0, align 16
  %xvh_0 = load <4 x float>, ptr addrspace(1) %pxh_0, align 16
  %xl_0_0 = extractelement <4 x float> %xvl_0, i32 0
  %xh_0_0 = extractelement <4 x float> %xvh_0, i32 0
  %xl_0_1 = extractelement <4 x float> %xvl_0, i32 1
  %xh_0_1 = extractelement <4 x float> %xvh_0, i32 1
  %xl_0_2 = extractelement <4 x float> %xvl_0, i32 2
  %xh_0_2 = extractelement <4 x float> %xvh_0, i32 2
  %xl_0_3 = extractelement <4 x float> %xvl_0, i32 3
  %xh_0_3 = extractelement <4 x float> %xvh_0, i32 3
  %sxl01_0 = fadd float %xl_0_0, %xl_0_1
  %sxl23_0 = fadd float %xl_0_2, %xl_0_3
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh_0_0, %xh_0_1
  %sxh23_0 = fadd float %xh_0_2, %xh_0_3
  %sxh_0   = fadd float %sxh01_0, %sxh23_0
  %dl0_0 = fmul float %fl_0, %xl_0_0
  %dl1_0 = call float @llvm.fma.f32(float %fl_1, float %xl_0_1, float %dl0_0)
  %dl2_0 = call float @llvm.fma.f32(float %fl_2, float %xl_0_2, float %dl1_0)
  %dl3_0 = call float @llvm.fma.f32(float %fl_3, float %xl_0_3, float %dl2_0)
  %dh0_0 = fmul float %fh_0, %xh_0_0
  %dh1_0 = call float @llvm.fma.f32(float %fh_1, float %xh_0_1, float %dh0_0)
  %dh2_0 = call float @llvm.fma.f32(float %fh_2, float %xh_0_2, float %dh1_0)
  %dh3_0 = call float @llvm.fma.f32(float %fh_3, float %xh_0_3, float %dh2_0)
  %t0_0  = call float @llvm.fma.f32(float %dd0, float %dl3_0, float %a0)
  %t1_0  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_0, float %t0_0)
  %t2_0  = call float @llvm.fma.f32(float %dd1, float %dh3_0, float %t1_0)
  %a0_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_0, float %t2_0)
  %pxl_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %pxh_1 = getelementptr inbounds float, ptr addrspace(1) %pxl_1, i64 32
  %xvl_1 = load <4 x float>, ptr addrspace(1) %pxl_1, align 16
  %xvh_1 = load <4 x float>, ptr addrspace(1) %pxh_1, align 16
  %xl_1_0 = extractelement <4 x float> %xvl_1, i32 0
  %xh_1_0 = extractelement <4 x float> %xvh_1, i32 0
  %xl_1_1 = extractelement <4 x float> %xvl_1, i32 1
  %xh_1_1 = extractelement <4 x float> %xvh_1, i32 1
  %xl_1_2 = extractelement <4 x float> %xvl_1, i32 2
  %xh_1_2 = extractelement <4 x float> %xvh_1, i32 2
  %xl_1_3 = extractelement <4 x float> %xvl_1, i32 3
  %xh_1_3 = extractelement <4 x float> %xvh_1, i32 3
  %sxl01_1 = fadd float %xl_1_0, %xl_1_1
  %sxl23_1 = fadd float %xl_1_2, %xl_1_3
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh_1_0, %xh_1_1
  %sxh23_1 = fadd float %xh_1_2, %xh_1_3
  %sxh_1   = fadd float %sxh01_1, %sxh23_1
  %dl0_1 = fmul float %fl_0, %xl_1_0
  %dl1_1 = call float @llvm.fma.f32(float %fl_1, float %xl_1_1, float %dl0_1)
  %dl2_1 = call float @llvm.fma.f32(float %fl_2, float %xl_1_2, float %dl1_1)
  %dl3_1 = call float @llvm.fma.f32(float %fl_3, float %xl_1_3, float %dl2_1)
  %dh0_1 = fmul float %fh_0, %xh_1_0
  %dh1_1 = call float @llvm.fma.f32(float %fh_1, float %xh_1_1, float %dh0_1)
  %dh2_1 = call float @llvm.fma.f32(float %fh_2, float %xh_1_2, float %dh1_1)
  %dh3_1 = call float @llvm.fma.f32(float %fh_3, float %xh_1_3, float %dh2_1)
  %t0_1  = call float @llvm.fma.f32(float %dd0, float %dl3_1, float %a1)
  %t1_1  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_1, float %t0_1)
  %t2_1  = call float @llvm.fma.f32(float %dd1, float %dh3_1, float %t1_1)
  %a1_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_1, float %t2_1)
  %pxl_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %pxh_2 = getelementptr inbounds float, ptr addrspace(1) %pxl_2, i64 32
  %xvl_2 = load <4 x float>, ptr addrspace(1) %pxl_2, align 16
  %xvh_2 = load <4 x float>, ptr addrspace(1) %pxh_2, align 16
  %xl_2_0 = extractelement <4 x float> %xvl_2, i32 0
  %xh_2_0 = extractelement <4 x float> %xvh_2, i32 0
  %xl_2_1 = extractelement <4 x float> %xvl_2, i32 1
  %xh_2_1 = extractelement <4 x float> %xvh_2, i32 1
  %xl_2_2 = extractelement <4 x float> %xvl_2, i32 2
  %xh_2_2 = extractelement <4 x float> %xvh_2, i32 2
  %xl_2_3 = extractelement <4 x float> %xvl_2, i32 3
  %xh_2_3 = extractelement <4 x float> %xvh_2, i32 3
  %sxl01_2 = fadd float %xl_2_0, %xl_2_1
  %sxl23_2 = fadd float %xl_2_2, %xl_2_3
  %sxl_2   = fadd float %sxl01_2, %sxl23_2
  %sxh01_2 = fadd float %xh_2_0, %xh_2_1
  %sxh23_2 = fadd float %xh_2_2, %xh_2_3
  %sxh_2   = fadd float %sxh01_2, %sxh23_2
  %dl0_2 = fmul float %fl_0, %xl_2_0
  %dl1_2 = call float @llvm.fma.f32(float %fl_1, float %xl_2_1, float %dl0_2)
  %dl2_2 = call float @llvm.fma.f32(float %fl_2, float %xl_2_2, float %dl1_2)
  %dl3_2 = call float @llvm.fma.f32(float %fl_3, float %xl_2_3, float %dl2_2)
  %dh0_2 = fmul float %fh_0, %xh_2_0
  %dh1_2 = call float @llvm.fma.f32(float %fh_1, float %xh_2_1, float %dh0_2)
  %dh2_2 = call float @llvm.fma.f32(float %fh_2, float %xh_2_2, float %dh1_2)
  %dh3_2 = call float @llvm.fma.f32(float %fh_3, float %xh_2_3, float %dh2_2)
  %t0_2  = call float @llvm.fma.f32(float %dd0, float %dl3_2, float %a2)
  %t1_2  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_2, float %t0_2)
  %t2_2  = call float @llvm.fma.f32(float %dd1, float %dh3_2, float %t1_2)
  %a2_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_2, float %t2_2)
  %pxl_3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb64
  %pxh_3 = getelementptr inbounds float, ptr addrspace(1) %pxl_3, i64 32
  %xvl_3 = load <4 x float>, ptr addrspace(1) %pxl_3, align 16
  %xvh_3 = load <4 x float>, ptr addrspace(1) %pxh_3, align 16
  %xl_3_0 = extractelement <4 x float> %xvl_3, i32 0
  %xh_3_0 = extractelement <4 x float> %xvh_3, i32 0
  %xl_3_1 = extractelement <4 x float> %xvl_3, i32 1
  %xh_3_1 = extractelement <4 x float> %xvh_3, i32 1
  %xl_3_2 = extractelement <4 x float> %xvl_3, i32 2
  %xh_3_2 = extractelement <4 x float> %xvh_3, i32 2
  %xl_3_3 = extractelement <4 x float> %xvl_3, i32 3
  %xh_3_3 = extractelement <4 x float> %xvh_3, i32 3
  %sxl01_3 = fadd float %xl_3_0, %xl_3_1
  %sxl23_3 = fadd float %xl_3_2, %xl_3_3
  %sxl_3   = fadd float %sxl01_3, %sxl23_3
  %sxh01_3 = fadd float %xh_3_0, %xh_3_1
  %sxh23_3 = fadd float %xh_3_2, %xh_3_3
  %sxh_3   = fadd float %sxh01_3, %sxh23_3
  %dl0_3 = fmul float %fl_0, %xl_3_0
  %dl1_3 = call float @llvm.fma.f32(float %fl_1, float %xl_3_1, float %dl0_3)
  %dl2_3 = call float @llvm.fma.f32(float %fl_2, float %xl_3_2, float %dl1_3)
  %dl3_3 = call float @llvm.fma.f32(float %fl_3, float %xl_3_3, float %dl2_3)
  %dh0_3 = fmul float %fh_0, %xh_3_0
  %dh1_3 = call float @llvm.fma.f32(float %fh_1, float %xh_3_1, float %dh0_3)
  %dh2_3 = call float @llvm.fma.f32(float %fh_2, float %xh_3_2, float %dh1_3)
  %dh3_3 = call float @llvm.fma.f32(float %fh_3, float %xh_3_3, float %dh2_3)
  %t0_3  = call float @llvm.fma.f32(float %dd0, float %dl3_3, float %a3)
  %t1_3  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_3, float %t0_3)
  %t2_3  = call float @llvm.fma.f32(float %dd1, float %dh3_3, float %t1_3)
  %a3_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_3, float %t2_3)
  %pxl_4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb64
  %pxh_4 = getelementptr inbounds float, ptr addrspace(1) %pxl_4, i64 32
  %xvl_4 = load <4 x float>, ptr addrspace(1) %pxl_4, align 16
  %xvh_4 = load <4 x float>, ptr addrspace(1) %pxh_4, align 16
  %xl_4_0 = extractelement <4 x float> %xvl_4, i32 0
  %xh_4_0 = extractelement <4 x float> %xvh_4, i32 0
  %xl_4_1 = extractelement <4 x float> %xvl_4, i32 1
  %xh_4_1 = extractelement <4 x float> %xvh_4, i32 1
  %xl_4_2 = extractelement <4 x float> %xvl_4, i32 2
  %xh_4_2 = extractelement <4 x float> %xvh_4, i32 2
  %xl_4_3 = extractelement <4 x float> %xvl_4, i32 3
  %xh_4_3 = extractelement <4 x float> %xvh_4, i32 3
  %sxl01_4 = fadd float %xl_4_0, %xl_4_1
  %sxl23_4 = fadd float %xl_4_2, %xl_4_3
  %sxl_4   = fadd float %sxl01_4, %sxl23_4
  %sxh01_4 = fadd float %xh_4_0, %xh_4_1
  %sxh23_4 = fadd float %xh_4_2, %xh_4_3
  %sxh_4   = fadd float %sxh01_4, %sxh23_4
  %dl0_4 = fmul float %fl_0, %xl_4_0
  %dl1_4 = call float @llvm.fma.f32(float %fl_1, float %xl_4_1, float %dl0_4)
  %dl2_4 = call float @llvm.fma.f32(float %fl_2, float %xl_4_2, float %dl1_4)
  %dl3_4 = call float @llvm.fma.f32(float %fl_3, float %xl_4_3, float %dl2_4)
  %dh0_4 = fmul float %fh_0, %xh_4_0
  %dh1_4 = call float @llvm.fma.f32(float %fh_1, float %xh_4_1, float %dh0_4)
  %dh2_4 = call float @llvm.fma.f32(float %fh_2, float %xh_4_2, float %dh1_4)
  %dh3_4 = call float @llvm.fma.f32(float %fh_3, float %xh_4_3, float %dh2_4)
  %t0_4  = call float @llvm.fma.f32(float %dd0, float %dl3_4, float %a4)
  %t1_4  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_4, float %t0_4)
  %t2_4  = call float @llvm.fma.f32(float %dd1, float %dh3_4, float %t1_4)
  %a4_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_4, float %t2_4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %r3 = call float @w4_wave32_sum(float %a3_n)
  %r4 = call float @w4_wave32_sum(float %a4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %r0, %scale
  %yb0_off = mul i64 0, %y_stride
  %y0_idx = add i64 %yb0_off, %y_off
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y0_idx
  store float %sc0, ptr addrspace(1) %py0, align 4
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %r1, %scale
  %yb1_off = mul i64 1, %y_stride
  %y1_idx = add i64 %yb1_off, %y_off
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y1_idx
  store float %sc1, ptr addrspace(1) %py1, align 4
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %r2, %scale
  %yb2_off = mul i64 2, %y_stride
  %y2_idx = add i64 %yb2_off, %y_off
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y2_idx
  store float %sc2, ptr addrspace(1) %py2, align 4
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %r3, %scale
  %yb3_off = mul i64 3, %y_stride
  %y3_idx = add i64 %yb3_off, %y_off
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y3_idx
  store float %sc3, ptr addrspace(1) %py3, align 4
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %r4, %scale
  %yb4_off = mul i64 4, %y_stride
  %y4_idx = add i64 %yb4_off, %y_off
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y4_idx
  store float %sc4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q4k_b5_v2_w32 — Vectorized 8x4 Q4K Batched B=1..5 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q4k_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 144
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  %x_stride = add i64 %K64, 0
  %y_stride = add i64 %M64, 0
  %y_off  = add i64 %row64, 0
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %l4_4   = shl i32 %l4, 2
  %qs_bo  = add i32 16, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo  = add i32 16, %l4_4
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo  = and i32 %sg, 1
  %sc_sh  = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh  = shl i32 %sg, 1
  %sg64k  = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0_sel = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %xb0     = getelementptr inbounds float, ptr addrspace(1) %xb0_sel, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1_sel = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %xb1     = getelementptr inbounds float, ptr addrspace(1) %xb1_sel, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2_sel = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %xb2     = getelementptr inbounds float, ptr addrspace(1) %xb2_sel, i64 %x_l_off64
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %x_stride
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3_sel = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %xb3     = getelementptr inbounds float, ptr addrspace(1) %xb3_sel, i64 %x_l_off64
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %x_stride
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4_sel = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  %xb4     = getelementptr inbounds float, ptr addrspace(1) %xb4_sel, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qsw  = load i32, ptr addrspace(1) %pqs, align 4

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*sg, is1=2*sg+1)
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_n  = lshr i32 %w2_s, 8
  %b0l   = and i32 %w2_s, 15
  %b0h   = lshr i32 %w2_s, 4
  %b0hm  = and i32 %b0h, 15
  %b1l   = and i32 %w2_n, 15
  %b1h   = lshr i32 %w2_n, 4
  %b1hm  = and i32 %b1h, 15
  %s0_h2 = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h2, 48
  %s0_b  = or i32 %b0l, %s0_hm
  %m0_h2 = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h2, 48
  %m0_b  = or i32 %b0hm, %m0_hm
  %s1_h2 = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h2, 48
  %s1_b  = or i32 %b1l, %s1_hm
  %m1_h2 = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h2, 48
  %m1_b  = or i32 %b1hm, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_b, i32 %s0_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_b, i32 %m0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_b, i32 %s1_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_b, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %mn0f  = uitofp i32 %mn0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn1f  = uitofp i32 %mn1i to float
  %dd0   = fmul float %d, %sc0f
  %mm0   = fmul float %dmin, %mn0f
  %dd1   = fmul float %d, %sc1f
  %mm1   = fmul float %dmin, %mn1f
  %neg_mm0 = fneg float %mm0
  %neg_mm1 = fneg float %mm1

  %qsw_0 = add i32 %qsw, 0
  %ql_0 = and i32 %qsw_0, 15
  %qhr_0 = lshr i32 %qsw_0, 4
  %qh_0 = and i32 %qhr_0, 15
  %vl_0 = add i32 %ql_0, 0
  %vh_0 = add i32 %qh_0, 0
  %fl_0 = uitofp i32 %vl_0 to float
  %fh_0 = uitofp i32 %vh_0 to float
  %qsw_1 = lshr i32 %qsw, 8
  %ql_1 = and i32 %qsw_1, 15
  %qhr_1 = lshr i32 %qsw_1, 4
  %qh_1 = and i32 %qhr_1, 15
  %vl_1 = add i32 %ql_1, 0
  %vh_1 = add i32 %qh_1, 0
  %fl_1 = uitofp i32 %vl_1 to float
  %fh_1 = uitofp i32 %vh_1 to float
  %qsw_2 = lshr i32 %qsw, 16
  %ql_2 = and i32 %qsw_2, 15
  %qhr_2 = lshr i32 %qsw_2, 4
  %qh_2 = and i32 %qhr_2, 15
  %vl_2 = add i32 %ql_2, 0
  %vh_2 = add i32 %qh_2, 0
  %fl_2 = uitofp i32 %vl_2 to float
  %fh_2 = uitofp i32 %vh_2 to float
  %qsw_3 = lshr i32 %qsw, 24
  %ql_3 = and i32 %qsw_3, 15
  %qhr_3 = lshr i32 %qsw_3, 4
  %qh_3 = and i32 %qhr_3, 15
  %vl_3 = add i32 %ql_3, 0
  %vh_3 = add i32 %qh_3, 0
  %fl_3 = uitofp i32 %vl_3 to float
  %fh_3 = uitofp i32 %vh_3 to float
  %kb64 = shl i64 %bi64, 8
  %pxl_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %pxh_0 = getelementptr inbounds float, ptr addrspace(1) %pxl_0, i64 32
  %xvl_0 = load <4 x float>, ptr addrspace(1) %pxl_0, align 16
  %xvh_0 = load <4 x float>, ptr addrspace(1) %pxh_0, align 16
  %xl_0_0 = extractelement <4 x float> %xvl_0, i32 0
  %xh_0_0 = extractelement <4 x float> %xvh_0, i32 0
  %xl_0_1 = extractelement <4 x float> %xvl_0, i32 1
  %xh_0_1 = extractelement <4 x float> %xvh_0, i32 1
  %xl_0_2 = extractelement <4 x float> %xvl_0, i32 2
  %xh_0_2 = extractelement <4 x float> %xvh_0, i32 2
  %xl_0_3 = extractelement <4 x float> %xvl_0, i32 3
  %xh_0_3 = extractelement <4 x float> %xvh_0, i32 3
  %sxl01_0 = fadd float %xl_0_0, %xl_0_1
  %sxl23_0 = fadd float %xl_0_2, %xl_0_3
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh_0_0, %xh_0_1
  %sxh23_0 = fadd float %xh_0_2, %xh_0_3
  %sxh_0   = fadd float %sxh01_0, %sxh23_0
  %dl0_0 = fmul float %fl_0, %xl_0_0
  %dl1_0 = call float @llvm.fma.f32(float %fl_1, float %xl_0_1, float %dl0_0)
  %dl2_0 = call float @llvm.fma.f32(float %fl_2, float %xl_0_2, float %dl1_0)
  %dl3_0 = call float @llvm.fma.f32(float %fl_3, float %xl_0_3, float %dl2_0)
  %dh0_0 = fmul float %fh_0, %xh_0_0
  %dh1_0 = call float @llvm.fma.f32(float %fh_1, float %xh_0_1, float %dh0_0)
  %dh2_0 = call float @llvm.fma.f32(float %fh_2, float %xh_0_2, float %dh1_0)
  %dh3_0 = call float @llvm.fma.f32(float %fh_3, float %xh_0_3, float %dh2_0)
  %t0_0  = call float @llvm.fma.f32(float %dd0, float %dl3_0, float %a0)
  %t1_0  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_0, float %t0_0)
  %t2_0  = call float @llvm.fma.f32(float %dd1, float %dh3_0, float %t1_0)
  %a0_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_0, float %t2_0)
  %pxl_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %pxh_1 = getelementptr inbounds float, ptr addrspace(1) %pxl_1, i64 32
  %xvl_1 = load <4 x float>, ptr addrspace(1) %pxl_1, align 16
  %xvh_1 = load <4 x float>, ptr addrspace(1) %pxh_1, align 16
  %xl_1_0 = extractelement <4 x float> %xvl_1, i32 0
  %xh_1_0 = extractelement <4 x float> %xvh_1, i32 0
  %xl_1_1 = extractelement <4 x float> %xvl_1, i32 1
  %xh_1_1 = extractelement <4 x float> %xvh_1, i32 1
  %xl_1_2 = extractelement <4 x float> %xvl_1, i32 2
  %xh_1_2 = extractelement <4 x float> %xvh_1, i32 2
  %xl_1_3 = extractelement <4 x float> %xvl_1, i32 3
  %xh_1_3 = extractelement <4 x float> %xvh_1, i32 3
  %sxl01_1 = fadd float %xl_1_0, %xl_1_1
  %sxl23_1 = fadd float %xl_1_2, %xl_1_3
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh_1_0, %xh_1_1
  %sxh23_1 = fadd float %xh_1_2, %xh_1_3
  %sxh_1   = fadd float %sxh01_1, %sxh23_1
  %dl0_1 = fmul float %fl_0, %xl_1_0
  %dl1_1 = call float @llvm.fma.f32(float %fl_1, float %xl_1_1, float %dl0_1)
  %dl2_1 = call float @llvm.fma.f32(float %fl_2, float %xl_1_2, float %dl1_1)
  %dl3_1 = call float @llvm.fma.f32(float %fl_3, float %xl_1_3, float %dl2_1)
  %dh0_1 = fmul float %fh_0, %xh_1_0
  %dh1_1 = call float @llvm.fma.f32(float %fh_1, float %xh_1_1, float %dh0_1)
  %dh2_1 = call float @llvm.fma.f32(float %fh_2, float %xh_1_2, float %dh1_1)
  %dh3_1 = call float @llvm.fma.f32(float %fh_3, float %xh_1_3, float %dh2_1)
  %t0_1  = call float @llvm.fma.f32(float %dd0, float %dl3_1, float %a1)
  %t1_1  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_1, float %t0_1)
  %t2_1  = call float @llvm.fma.f32(float %dd1, float %dh3_1, float %t1_1)
  %a1_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_1, float %t2_1)
  %pxl_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %pxh_2 = getelementptr inbounds float, ptr addrspace(1) %pxl_2, i64 32
  %xvl_2 = load <4 x float>, ptr addrspace(1) %pxl_2, align 16
  %xvh_2 = load <4 x float>, ptr addrspace(1) %pxh_2, align 16
  %xl_2_0 = extractelement <4 x float> %xvl_2, i32 0
  %xh_2_0 = extractelement <4 x float> %xvh_2, i32 0
  %xl_2_1 = extractelement <4 x float> %xvl_2, i32 1
  %xh_2_1 = extractelement <4 x float> %xvh_2, i32 1
  %xl_2_2 = extractelement <4 x float> %xvl_2, i32 2
  %xh_2_2 = extractelement <4 x float> %xvh_2, i32 2
  %xl_2_3 = extractelement <4 x float> %xvl_2, i32 3
  %xh_2_3 = extractelement <4 x float> %xvh_2, i32 3
  %sxl01_2 = fadd float %xl_2_0, %xl_2_1
  %sxl23_2 = fadd float %xl_2_2, %xl_2_3
  %sxl_2   = fadd float %sxl01_2, %sxl23_2
  %sxh01_2 = fadd float %xh_2_0, %xh_2_1
  %sxh23_2 = fadd float %xh_2_2, %xh_2_3
  %sxh_2   = fadd float %sxh01_2, %sxh23_2
  %dl0_2 = fmul float %fl_0, %xl_2_0
  %dl1_2 = call float @llvm.fma.f32(float %fl_1, float %xl_2_1, float %dl0_2)
  %dl2_2 = call float @llvm.fma.f32(float %fl_2, float %xl_2_2, float %dl1_2)
  %dl3_2 = call float @llvm.fma.f32(float %fl_3, float %xl_2_3, float %dl2_2)
  %dh0_2 = fmul float %fh_0, %xh_2_0
  %dh1_2 = call float @llvm.fma.f32(float %fh_1, float %xh_2_1, float %dh0_2)
  %dh2_2 = call float @llvm.fma.f32(float %fh_2, float %xh_2_2, float %dh1_2)
  %dh3_2 = call float @llvm.fma.f32(float %fh_3, float %xh_2_3, float %dh2_2)
  %t0_2  = call float @llvm.fma.f32(float %dd0, float %dl3_2, float %a2)
  %t1_2  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_2, float %t0_2)
  %t2_2  = call float @llvm.fma.f32(float %dd1, float %dh3_2, float %t1_2)
  %a2_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_2, float %t2_2)
  %pxl_3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb64
  %pxh_3 = getelementptr inbounds float, ptr addrspace(1) %pxl_3, i64 32
  %xvl_3 = load <4 x float>, ptr addrspace(1) %pxl_3, align 16
  %xvh_3 = load <4 x float>, ptr addrspace(1) %pxh_3, align 16
  %xl_3_0 = extractelement <4 x float> %xvl_3, i32 0
  %xh_3_0 = extractelement <4 x float> %xvh_3, i32 0
  %xl_3_1 = extractelement <4 x float> %xvl_3, i32 1
  %xh_3_1 = extractelement <4 x float> %xvh_3, i32 1
  %xl_3_2 = extractelement <4 x float> %xvl_3, i32 2
  %xh_3_2 = extractelement <4 x float> %xvh_3, i32 2
  %xl_3_3 = extractelement <4 x float> %xvl_3, i32 3
  %xh_3_3 = extractelement <4 x float> %xvh_3, i32 3
  %sxl01_3 = fadd float %xl_3_0, %xl_3_1
  %sxl23_3 = fadd float %xl_3_2, %xl_3_3
  %sxl_3   = fadd float %sxl01_3, %sxl23_3
  %sxh01_3 = fadd float %xh_3_0, %xh_3_1
  %sxh23_3 = fadd float %xh_3_2, %xh_3_3
  %sxh_3   = fadd float %sxh01_3, %sxh23_3
  %dl0_3 = fmul float %fl_0, %xl_3_0
  %dl1_3 = call float @llvm.fma.f32(float %fl_1, float %xl_3_1, float %dl0_3)
  %dl2_3 = call float @llvm.fma.f32(float %fl_2, float %xl_3_2, float %dl1_3)
  %dl3_3 = call float @llvm.fma.f32(float %fl_3, float %xl_3_3, float %dl2_3)
  %dh0_3 = fmul float %fh_0, %xh_3_0
  %dh1_3 = call float @llvm.fma.f32(float %fh_1, float %xh_3_1, float %dh0_3)
  %dh2_3 = call float @llvm.fma.f32(float %fh_2, float %xh_3_2, float %dh1_3)
  %dh3_3 = call float @llvm.fma.f32(float %fh_3, float %xh_3_3, float %dh2_3)
  %t0_3  = call float @llvm.fma.f32(float %dd0, float %dl3_3, float %a3)
  %t1_3  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_3, float %t0_3)
  %t2_3  = call float @llvm.fma.f32(float %dd1, float %dh3_3, float %t1_3)
  %a3_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_3, float %t2_3)
  %pxl_4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb64
  %pxh_4 = getelementptr inbounds float, ptr addrspace(1) %pxl_4, i64 32
  %xvl_4 = load <4 x float>, ptr addrspace(1) %pxl_4, align 16
  %xvh_4 = load <4 x float>, ptr addrspace(1) %pxh_4, align 16
  %xl_4_0 = extractelement <4 x float> %xvl_4, i32 0
  %xh_4_0 = extractelement <4 x float> %xvh_4, i32 0
  %xl_4_1 = extractelement <4 x float> %xvl_4, i32 1
  %xh_4_1 = extractelement <4 x float> %xvh_4, i32 1
  %xl_4_2 = extractelement <4 x float> %xvl_4, i32 2
  %xh_4_2 = extractelement <4 x float> %xvh_4, i32 2
  %xl_4_3 = extractelement <4 x float> %xvl_4, i32 3
  %xh_4_3 = extractelement <4 x float> %xvh_4, i32 3
  %sxl01_4 = fadd float %xl_4_0, %xl_4_1
  %sxl23_4 = fadd float %xl_4_2, %xl_4_3
  %sxl_4   = fadd float %sxl01_4, %sxl23_4
  %sxh01_4 = fadd float %xh_4_0, %xh_4_1
  %sxh23_4 = fadd float %xh_4_2, %xh_4_3
  %sxh_4   = fadd float %sxh01_4, %sxh23_4
  %dl0_4 = fmul float %fl_0, %xl_4_0
  %dl1_4 = call float @llvm.fma.f32(float %fl_1, float %xl_4_1, float %dl0_4)
  %dl2_4 = call float @llvm.fma.f32(float %fl_2, float %xl_4_2, float %dl1_4)
  %dl3_4 = call float @llvm.fma.f32(float %fl_3, float %xl_4_3, float %dl2_4)
  %dh0_4 = fmul float %fh_0, %xh_4_0
  %dh1_4 = call float @llvm.fma.f32(float %fh_1, float %xh_4_1, float %dh0_4)
  %dh2_4 = call float @llvm.fma.f32(float %fh_2, float %xh_4_2, float %dh1_4)
  %dh3_4 = call float @llvm.fma.f32(float %fh_3, float %xh_4_3, float %dh2_4)
  %t0_4  = call float @llvm.fma.f32(float %dd0, float %dl3_4, float %a4)
  %t1_4  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_4, float %t0_4)
  %t2_4  = call float @llvm.fma.f32(float %dd1, float %dh3_4, float %t1_4)
  %a4_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_4, float %t2_4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %r3 = call float @w4_wave32_sum(float %a3_n)
  %r4 = call float @w4_wave32_sum(float %a4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %r0, %scale
  %yb0_off = mul i64 0, %y_stride
  %y0_idx = add i64 %yb0_off, %y_off
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y0_idx
  br i1 %da, label %sta0, label %sts0
sta0:
  %old0 = load float, ptr addrspace(1) %py0, align 4
  %nw0 = fadd float %old0, %sc0
  store float %nw0, ptr addrspace(1) %py0, align 4
  br label %stn0
sts0:
  store float %sc0, ptr addrspace(1) %py0, align 4
  br label %stn0
stn0:
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %r1, %scale
  %yb1_off = mul i64 1, %y_stride
  %y1_idx = add i64 %yb1_off, %y_off
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y1_idx
  br i1 %da, label %sta1, label %sts1
sta1:
  %old1 = load float, ptr addrspace(1) %py1, align 4
  %nw1 = fadd float %old1, %sc1
  store float %nw1, ptr addrspace(1) %py1, align 4
  br label %stn1
sts1:
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %stn1
stn1:
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %r2, %scale
  %yb2_off = mul i64 2, %y_stride
  %y2_idx = add i64 %yb2_off, %y_off
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y2_idx
  br i1 %da, label %sta2, label %sts2
sta2:
  %old2 = load float, ptr addrspace(1) %py2, align 4
  %nw2 = fadd float %old2, %sc2
  store float %nw2, ptr addrspace(1) %py2, align 4
  br label %stn2
sts2:
  store float %sc2, ptr addrspace(1) %py2, align 4
  br label %stn2
stn2:
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %r3, %scale
  %yb3_off = mul i64 3, %y_stride
  %y3_idx = add i64 %yb3_off, %y_off
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y3_idx
  br i1 %da, label %sta3, label %sts3
sta3:
  %old3 = load float, ptr addrspace(1) %py3, align 4
  %nw3 = fadd float %old3, %sc3
  store float %nw3, ptr addrspace(1) %py3, align 4
  br label %stn3
sts3:
  store float %sc3, ptr addrspace(1) %py3, align 4
  br label %stn3
stn3:
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %r4, %scale
  %yb4_off = mul i64 4, %y_stride
  %y4_idx = add i64 %yb4_off, %y_off
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y4_idx
  br i1 %da, label %sta4, label %sts4
sta4:
  %old4 = load float, ptr addrspace(1) %py4, align 4
  %nw4 = fadd float %old4, %sc4
  store float %nw4, ptr addrspace(1) %py4, align 4
  br label %stn4
sts4:
  store float %sc4, ptr addrspace(1) %py4, align 4
  br label %stn4
stn4:
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q4k_grp_b5_v2_w32 — Vectorized 8x4 Q4K Batched B=1..5 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q4k_grp_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %grow = add i32 %row0, %wave
  %Mtot = mul i32 %G, %M_grp
  %ok   = icmp ult i32 %grow, %Mtot
  br i1 %ok, label %prep, label %exit

prep:
  %grp    = udiv i32 %grow, %M_grp
  %nb     = lshr i32 %K_grp, 8
  %nb64   = zext i32 %nb to i64
  %Kg64   = zext i32 %K_grp to i64
  %G64    = zext i32 %G to i64
  %Mtot64 = zext i32 %Mtot to i64
  %grow64 = zext i32 %grow to i64
  %grp64  = zext i32 %grp to i64
  %row_b  = mul i64 %nb64, 144
  %w_off  = mul i64 %grow64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_g_off = mul i64 %grp64, %Kg64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_g_off
  %x_stride = mul i64 %G64, %Kg64
  %y_stride = add i64 %Mtot64, 0
  %y_off  = add i64 %grow64, 0
  %sg     = lshr i32 %lane, 3
  %l4     = and i32 %lane, 7
  %lane4  = shl i32 %lane, 2
  %l4_4   = shl i32 %l4, 2
  %qs_bo  = add i32 16, %lane4
  %qs_bo64 = zext i32 %qs_bo to i64
  %qh_bo  = add i32 16, %l4_4
  %qh_bo64 = zext i32 %qh_bo to i64
  %sg_lo  = and i32 %sg, 1
  %sc_sh  = shl i32 %sg_lo, 4
  %is_hi_grp = icmp uge i32 %sg, 2
  %qh_sh  = shl i32 %sg, 1
  %sg64k  = shl i32 %sg, 6
  %x_l_off = add i32 %sg64k, %l4_4
  %x_l_off64 = zext i32 %x_l_off to i64

  %cb0 = icmp ult i32 0, %B
  %xb0_off = mul i64 0, %x_stride
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0_sel = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %xb0     = getelementptr inbounds float, ptr addrspace(1) %xb0_sel, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xb1_off = mul i64 1, %x_stride
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1_sel = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %xb1     = getelementptr inbounds float, ptr addrspace(1) %xb1_sel, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xb2_off = mul i64 2, %x_stride
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2_sel = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %xb2     = getelementptr inbounds float, ptr addrspace(1) %xb2_sel, i64 %x_l_off64
  %cb3 = icmp ult i32 3, %B
  %xb3_off = mul i64 3, %x_stride
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3_sel = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %xb3     = getelementptr inbounds float, ptr addrspace(1) %xb3_sel, i64 %x_l_off64
  %cb4 = icmp ult i32 4, %B
  %xb4_off = mul i64 4, %x_stride
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4_sel = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  %xb4     = getelementptr inbounds float, ptr addrspace(1) %xb4_sel, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w4_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qsw  = load i32, ptr addrspace(1) %pqs, align 4

  ; Unpack ONLY this lane's 2 sub-block scales (is0=2*sg, is1=2*sg+1)
  %s0_lo = lshr i32 %sw0, %sc_sh
  %s1_lo = lshr i32 %s0_lo, 8
  %m0_lo = lshr i32 %sw1, %sc_sh
  %m1_lo = lshr i32 %m0_lo, 8
  %s0_a  = and i32 %s0_lo, 63
  %s1_a  = and i32 %s1_lo, 63
  %m0_a  = and i32 %m0_lo, 63
  %m1_a  = and i32 %m1_lo, 63
  %w2_s  = lshr i32 %sw2, %sc_sh
  %w2_n  = lshr i32 %w2_s, 8
  %b0l   = and i32 %w2_s, 15
  %b0h   = lshr i32 %w2_s, 4
  %b0hm  = and i32 %b0h, 15
  %b1l   = and i32 %w2_n, 15
  %b1h   = lshr i32 %w2_n, 4
  %b1hm  = and i32 %b1h, 15
  %s0_h2 = lshr i32 %s0_lo, 2
  %s0_hm = and i32 %s0_h2, 48
  %s0_b  = or i32 %b0l, %s0_hm
  %m0_h2 = lshr i32 %m0_lo, 2
  %m0_hm = and i32 %m0_h2, 48
  %m0_b  = or i32 %b0hm, %m0_hm
  %s1_h2 = lshr i32 %s1_lo, 2
  %s1_hm = and i32 %s1_h2, 48
  %s1_b  = or i32 %b1l, %s1_hm
  %m1_h2 = lshr i32 %m1_lo, 2
  %m1_hm = and i32 %m1_h2, 48
  %m1_b  = or i32 %b1hm, %m1_hm
  %sc0i  = select i1 %is_hi_grp, i32 %s0_b, i32 %s0_a
  %mn0i  = select i1 %is_hi_grp, i32 %m0_b, i32 %m0_a
  %sc1i  = select i1 %is_hi_grp, i32 %s1_b, i32 %s1_a
  %mn1i  = select i1 %is_hi_grp, i32 %m1_b, i32 %m1_a
  %sc0f  = uitofp i32 %sc0i to float
  %mn0f  = uitofp i32 %mn0i to float
  %sc1f  = uitofp i32 %sc1i to float
  %mn1f  = uitofp i32 %mn1i to float
  %dd0   = fmul float %d, %sc0f
  %mm0   = fmul float %dmin, %mn0f
  %dd1   = fmul float %d, %sc1f
  %mm1   = fmul float %dmin, %mn1f
  %neg_mm0 = fneg float %mm0
  %neg_mm1 = fneg float %mm1

  %qsw_0 = add i32 %qsw, 0
  %ql_0 = and i32 %qsw_0, 15
  %qhr_0 = lshr i32 %qsw_0, 4
  %qh_0 = and i32 %qhr_0, 15
  %vl_0 = add i32 %ql_0, 0
  %vh_0 = add i32 %qh_0, 0
  %fl_0 = uitofp i32 %vl_0 to float
  %fh_0 = uitofp i32 %vh_0 to float
  %qsw_1 = lshr i32 %qsw, 8
  %ql_1 = and i32 %qsw_1, 15
  %qhr_1 = lshr i32 %qsw_1, 4
  %qh_1 = and i32 %qhr_1, 15
  %vl_1 = add i32 %ql_1, 0
  %vh_1 = add i32 %qh_1, 0
  %fl_1 = uitofp i32 %vl_1 to float
  %fh_1 = uitofp i32 %vh_1 to float
  %qsw_2 = lshr i32 %qsw, 16
  %ql_2 = and i32 %qsw_2, 15
  %qhr_2 = lshr i32 %qsw_2, 4
  %qh_2 = and i32 %qhr_2, 15
  %vl_2 = add i32 %ql_2, 0
  %vh_2 = add i32 %qh_2, 0
  %fl_2 = uitofp i32 %vl_2 to float
  %fh_2 = uitofp i32 %vh_2 to float
  %qsw_3 = lshr i32 %qsw, 24
  %ql_3 = and i32 %qsw_3, 15
  %qhr_3 = lshr i32 %qsw_3, 4
  %qh_3 = and i32 %qhr_3, 15
  %vl_3 = add i32 %ql_3, 0
  %vh_3 = add i32 %qh_3, 0
  %fl_3 = uitofp i32 %vl_3 to float
  %fh_3 = uitofp i32 %vh_3 to float
  %kb64 = shl i64 %bi64, 8
  %pxl_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %pxh_0 = getelementptr inbounds float, ptr addrspace(1) %pxl_0, i64 32
  %xvl_0 = load <4 x float>, ptr addrspace(1) %pxl_0, align 16
  %xvh_0 = load <4 x float>, ptr addrspace(1) %pxh_0, align 16
  %xl_0_0 = extractelement <4 x float> %xvl_0, i32 0
  %xh_0_0 = extractelement <4 x float> %xvh_0, i32 0
  %xl_0_1 = extractelement <4 x float> %xvl_0, i32 1
  %xh_0_1 = extractelement <4 x float> %xvh_0, i32 1
  %xl_0_2 = extractelement <4 x float> %xvl_0, i32 2
  %xh_0_2 = extractelement <4 x float> %xvh_0, i32 2
  %xl_0_3 = extractelement <4 x float> %xvl_0, i32 3
  %xh_0_3 = extractelement <4 x float> %xvh_0, i32 3
  %sxl01_0 = fadd float %xl_0_0, %xl_0_1
  %sxl23_0 = fadd float %xl_0_2, %xl_0_3
  %sxl_0   = fadd float %sxl01_0, %sxl23_0
  %sxh01_0 = fadd float %xh_0_0, %xh_0_1
  %sxh23_0 = fadd float %xh_0_2, %xh_0_3
  %sxh_0   = fadd float %sxh01_0, %sxh23_0
  %dl0_0 = fmul float %fl_0, %xl_0_0
  %dl1_0 = call float @llvm.fma.f32(float %fl_1, float %xl_0_1, float %dl0_0)
  %dl2_0 = call float @llvm.fma.f32(float %fl_2, float %xl_0_2, float %dl1_0)
  %dl3_0 = call float @llvm.fma.f32(float %fl_3, float %xl_0_3, float %dl2_0)
  %dh0_0 = fmul float %fh_0, %xh_0_0
  %dh1_0 = call float @llvm.fma.f32(float %fh_1, float %xh_0_1, float %dh0_0)
  %dh2_0 = call float @llvm.fma.f32(float %fh_2, float %xh_0_2, float %dh1_0)
  %dh3_0 = call float @llvm.fma.f32(float %fh_3, float %xh_0_3, float %dh2_0)
  %t0_0  = call float @llvm.fma.f32(float %dd0, float %dl3_0, float %a0)
  %t1_0  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_0, float %t0_0)
  %t2_0  = call float @llvm.fma.f32(float %dd1, float %dh3_0, float %t1_0)
  %a0_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_0, float %t2_0)
  %pxl_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %pxh_1 = getelementptr inbounds float, ptr addrspace(1) %pxl_1, i64 32
  %xvl_1 = load <4 x float>, ptr addrspace(1) %pxl_1, align 16
  %xvh_1 = load <4 x float>, ptr addrspace(1) %pxh_1, align 16
  %xl_1_0 = extractelement <4 x float> %xvl_1, i32 0
  %xh_1_0 = extractelement <4 x float> %xvh_1, i32 0
  %xl_1_1 = extractelement <4 x float> %xvl_1, i32 1
  %xh_1_1 = extractelement <4 x float> %xvh_1, i32 1
  %xl_1_2 = extractelement <4 x float> %xvl_1, i32 2
  %xh_1_2 = extractelement <4 x float> %xvh_1, i32 2
  %xl_1_3 = extractelement <4 x float> %xvl_1, i32 3
  %xh_1_3 = extractelement <4 x float> %xvh_1, i32 3
  %sxl01_1 = fadd float %xl_1_0, %xl_1_1
  %sxl23_1 = fadd float %xl_1_2, %xl_1_3
  %sxl_1   = fadd float %sxl01_1, %sxl23_1
  %sxh01_1 = fadd float %xh_1_0, %xh_1_1
  %sxh23_1 = fadd float %xh_1_2, %xh_1_3
  %sxh_1   = fadd float %sxh01_1, %sxh23_1
  %dl0_1 = fmul float %fl_0, %xl_1_0
  %dl1_1 = call float @llvm.fma.f32(float %fl_1, float %xl_1_1, float %dl0_1)
  %dl2_1 = call float @llvm.fma.f32(float %fl_2, float %xl_1_2, float %dl1_1)
  %dl3_1 = call float @llvm.fma.f32(float %fl_3, float %xl_1_3, float %dl2_1)
  %dh0_1 = fmul float %fh_0, %xh_1_0
  %dh1_1 = call float @llvm.fma.f32(float %fh_1, float %xh_1_1, float %dh0_1)
  %dh2_1 = call float @llvm.fma.f32(float %fh_2, float %xh_1_2, float %dh1_1)
  %dh3_1 = call float @llvm.fma.f32(float %fh_3, float %xh_1_3, float %dh2_1)
  %t0_1  = call float @llvm.fma.f32(float %dd0, float %dl3_1, float %a1)
  %t1_1  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_1, float %t0_1)
  %t2_1  = call float @llvm.fma.f32(float %dd1, float %dh3_1, float %t1_1)
  %a1_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_1, float %t2_1)
  %pxl_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %pxh_2 = getelementptr inbounds float, ptr addrspace(1) %pxl_2, i64 32
  %xvl_2 = load <4 x float>, ptr addrspace(1) %pxl_2, align 16
  %xvh_2 = load <4 x float>, ptr addrspace(1) %pxh_2, align 16
  %xl_2_0 = extractelement <4 x float> %xvl_2, i32 0
  %xh_2_0 = extractelement <4 x float> %xvh_2, i32 0
  %xl_2_1 = extractelement <4 x float> %xvl_2, i32 1
  %xh_2_1 = extractelement <4 x float> %xvh_2, i32 1
  %xl_2_2 = extractelement <4 x float> %xvl_2, i32 2
  %xh_2_2 = extractelement <4 x float> %xvh_2, i32 2
  %xl_2_3 = extractelement <4 x float> %xvl_2, i32 3
  %xh_2_3 = extractelement <4 x float> %xvh_2, i32 3
  %sxl01_2 = fadd float %xl_2_0, %xl_2_1
  %sxl23_2 = fadd float %xl_2_2, %xl_2_3
  %sxl_2   = fadd float %sxl01_2, %sxl23_2
  %sxh01_2 = fadd float %xh_2_0, %xh_2_1
  %sxh23_2 = fadd float %xh_2_2, %xh_2_3
  %sxh_2   = fadd float %sxh01_2, %sxh23_2
  %dl0_2 = fmul float %fl_0, %xl_2_0
  %dl1_2 = call float @llvm.fma.f32(float %fl_1, float %xl_2_1, float %dl0_2)
  %dl2_2 = call float @llvm.fma.f32(float %fl_2, float %xl_2_2, float %dl1_2)
  %dl3_2 = call float @llvm.fma.f32(float %fl_3, float %xl_2_3, float %dl2_2)
  %dh0_2 = fmul float %fh_0, %xh_2_0
  %dh1_2 = call float @llvm.fma.f32(float %fh_1, float %xh_2_1, float %dh0_2)
  %dh2_2 = call float @llvm.fma.f32(float %fh_2, float %xh_2_2, float %dh1_2)
  %dh3_2 = call float @llvm.fma.f32(float %fh_3, float %xh_2_3, float %dh2_2)
  %t0_2  = call float @llvm.fma.f32(float %dd0, float %dl3_2, float %a2)
  %t1_2  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_2, float %t0_2)
  %t2_2  = call float @llvm.fma.f32(float %dd1, float %dh3_2, float %t1_2)
  %a2_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_2, float %t2_2)
  %pxl_3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb64
  %pxh_3 = getelementptr inbounds float, ptr addrspace(1) %pxl_3, i64 32
  %xvl_3 = load <4 x float>, ptr addrspace(1) %pxl_3, align 16
  %xvh_3 = load <4 x float>, ptr addrspace(1) %pxh_3, align 16
  %xl_3_0 = extractelement <4 x float> %xvl_3, i32 0
  %xh_3_0 = extractelement <4 x float> %xvh_3, i32 0
  %xl_3_1 = extractelement <4 x float> %xvl_3, i32 1
  %xh_3_1 = extractelement <4 x float> %xvh_3, i32 1
  %xl_3_2 = extractelement <4 x float> %xvl_3, i32 2
  %xh_3_2 = extractelement <4 x float> %xvh_3, i32 2
  %xl_3_3 = extractelement <4 x float> %xvl_3, i32 3
  %xh_3_3 = extractelement <4 x float> %xvh_3, i32 3
  %sxl01_3 = fadd float %xl_3_0, %xl_3_1
  %sxl23_3 = fadd float %xl_3_2, %xl_3_3
  %sxl_3   = fadd float %sxl01_3, %sxl23_3
  %sxh01_3 = fadd float %xh_3_0, %xh_3_1
  %sxh23_3 = fadd float %xh_3_2, %xh_3_3
  %sxh_3   = fadd float %sxh01_3, %sxh23_3
  %dl0_3 = fmul float %fl_0, %xl_3_0
  %dl1_3 = call float @llvm.fma.f32(float %fl_1, float %xl_3_1, float %dl0_3)
  %dl2_3 = call float @llvm.fma.f32(float %fl_2, float %xl_3_2, float %dl1_3)
  %dl3_3 = call float @llvm.fma.f32(float %fl_3, float %xl_3_3, float %dl2_3)
  %dh0_3 = fmul float %fh_0, %xh_3_0
  %dh1_3 = call float @llvm.fma.f32(float %fh_1, float %xh_3_1, float %dh0_3)
  %dh2_3 = call float @llvm.fma.f32(float %fh_2, float %xh_3_2, float %dh1_3)
  %dh3_3 = call float @llvm.fma.f32(float %fh_3, float %xh_3_3, float %dh2_3)
  %t0_3  = call float @llvm.fma.f32(float %dd0, float %dl3_3, float %a3)
  %t1_3  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_3, float %t0_3)
  %t2_3  = call float @llvm.fma.f32(float %dd1, float %dh3_3, float %t1_3)
  %a3_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_3, float %t2_3)
  %pxl_4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb64
  %pxh_4 = getelementptr inbounds float, ptr addrspace(1) %pxl_4, i64 32
  %xvl_4 = load <4 x float>, ptr addrspace(1) %pxl_4, align 16
  %xvh_4 = load <4 x float>, ptr addrspace(1) %pxh_4, align 16
  %xl_4_0 = extractelement <4 x float> %xvl_4, i32 0
  %xh_4_0 = extractelement <4 x float> %xvh_4, i32 0
  %xl_4_1 = extractelement <4 x float> %xvl_4, i32 1
  %xh_4_1 = extractelement <4 x float> %xvh_4, i32 1
  %xl_4_2 = extractelement <4 x float> %xvl_4, i32 2
  %xh_4_2 = extractelement <4 x float> %xvh_4, i32 2
  %xl_4_3 = extractelement <4 x float> %xvl_4, i32 3
  %xh_4_3 = extractelement <4 x float> %xvh_4, i32 3
  %sxl01_4 = fadd float %xl_4_0, %xl_4_1
  %sxl23_4 = fadd float %xl_4_2, %xl_4_3
  %sxl_4   = fadd float %sxl01_4, %sxl23_4
  %sxh01_4 = fadd float %xh_4_0, %xh_4_1
  %sxh23_4 = fadd float %xh_4_2, %xh_4_3
  %sxh_4   = fadd float %sxh01_4, %sxh23_4
  %dl0_4 = fmul float %fl_0, %xl_4_0
  %dl1_4 = call float @llvm.fma.f32(float %fl_1, float %xl_4_1, float %dl0_4)
  %dl2_4 = call float @llvm.fma.f32(float %fl_2, float %xl_4_2, float %dl1_4)
  %dl3_4 = call float @llvm.fma.f32(float %fl_3, float %xl_4_3, float %dl2_4)
  %dh0_4 = fmul float %fh_0, %xh_4_0
  %dh1_4 = call float @llvm.fma.f32(float %fh_1, float %xh_4_1, float %dh0_4)
  %dh2_4 = call float @llvm.fma.f32(float %fh_2, float %xh_4_2, float %dh1_4)
  %dh3_4 = call float @llvm.fma.f32(float %fh_3, float %xh_4_3, float %dh2_4)
  %t0_4  = call float @llvm.fma.f32(float %dd0, float %dl3_4, float %a4)
  %t1_4  = call float @llvm.fma.f32(float %neg_mm0, float %sxl_4, float %t0_4)
  %t2_4  = call float @llvm.fma.f32(float %dd1, float %dh3_4, float %t1_4)
  %a4_n  = call float @llvm.fma.f32(float %neg_mm1, float %sxh_4, float %t2_4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %r3 = call float @w4_wave32_sum(float %a3_n)
  %r4 = call float @w4_wave32_sum(float %a4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %sc0 = fmul float %r0, %scale
  %yb0_off = mul i64 0, %y_stride
  %y0_idx = add i64 %yb0_off, %y_off
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y0_idx
  store float %sc0, ptr addrspace(1) %py0, align 4
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %sc1 = fmul float %r1, %scale
  %yb1_off = mul i64 1, %y_stride
  %y1_idx = add i64 %yb1_off, %y_off
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y1_idx
  store float %sc1, ptr addrspace(1) %py1, align 4
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %sc2 = fmul float %r2, %scale
  %yb2_off = mul i64 2, %y_stride
  %y2_idx = add i64 %yb2_off, %y_off
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y2_idx
  store float %sc2, ptr addrspace(1) %py2, align 4
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %sc3 = fmul float %r3, %scale
  %yb3_off = mul i64 3, %y_stride
  %y3_idx = add i64 %yb3_off, %y_off
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y3_idx
  store float %sc3, ptr addrspace(1) %py3, align 4
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %sc4 = fmul float %r4, %scale
  %yb4_off = mul i64 4, %y_stride
  %y4_idx = add i64 %yb4_off, %y_off
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %y4_idx
  store float %sc4, ptr addrspace(1) %py4, align 4
  br label %exit

exit:
  ret void
}

; End of Wave 5 DS41 kernels


; ============================================================================
; Wave 5C — Fused 6-Expert MoE (gate+up+SwiGLU + down_reduce) & Fast B=2 IQ*
; ============================================================================

; Shared 1-block IQ1_M helper: given blk ptr & x[0..7] already in registers, returns block contribution!
define internal float @w5_iq1m_blk(
    ptr addrspace(1) %blk, ptr addrspace(1) %iq1_f16,
    i64 %lane64, i64 %qh_off64, i32 %qh_shift, i32 %d_mask,
    i1 %use_hi, i32 %sc_wsh, i32 %sc_sh,
    <4 x float> %x0, <4 x float> %x1, float %sx) alwaysinline {
  %psc0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %sc_lo = load i32, ptr addrspace(1) %psc0, align 4
  %psc4  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 52
  %sc_hi = load i32, ptr addrspace(1) %psc4, align 4
  %pqs   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %lane64
  %qs    = load i8, ptr addrspace(1) %pqs, align 1
  %pqh   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qh_off64
  %qh    = load i8, ptr addrspace(1) %pqh, align 1

  %qs32  = zext i8 %qs to i32
  %qh32  = zext i8 %qh to i32
  %qh_h  = shl i32 %qh32, %qh_shift
  %qh_m  = and i32 %qh_h, 1792
  %gi    = or i32 %qs32, %qh_m
  %gi64  = zext i32 %gi to i64
  %pg    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64
  %graw  = load <4 x i32>, ptr addrspace(1) %pg, align 16
  %gh    = bitcast <4 x i32> %graw to <8 x half>

  %s0    = trunc i32 %sc_lo to i16
  %s1r   = lshr i32 %sc_lo, 16
  %s1    = trunc i32 %s1r to i16
  %s2    = trunc i32 %sc_hi to i16
  %s3r   = lshr i32 %sc_hi, 16
  %s3    = trunc i32 %s3r to i16
  %u0    = lshr i16 %s0, 12
  %u1a   = lshr i16 %s1, 8
  %u1    = and i16 %u1a, 240
  %u2a   = lshr i16 %s2, 4
  %u2    = and i16 %u2a, 3840
  %u3    = and i16 %s3, 61440
  %t01   = or i16 %u0, %u1
  %t23   = or i16 %u2, %u3
  %dfi   = or i16 %t01, %t23
  %dfh   = bitcast i16 %dfi to half
  %d     = fpext half %dfh to float
  %scw   = select i1 %use_hi, i32 %sc_hi, i32 %sc_lo
  %scv   = lshr i32 %scw, %sc_wsh
  %scr   = lshr i32 %scv, %sc_sh
  %sc3   = and i32 %scr, 7
  %sc2   = shl i32 %sc3, 1
  %sco   = or i32 %sc2, 1
  %scf   = uitofp i32 %sco to float
  %dl    = fmul float %d, %scf
  %db    = and i32 %qh32, %d_mask
  %dn    = icmp ne i32 %db, 0
  %del   = select i1 %dn, float -1.250000e-01, float 1.250000e-01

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
  %dq  = fadd float %pa3, %pb3
  %dot = call float @llvm.fma.f32(float %del, float %sx, float %dq)
  %out = fmul float %dl, %dot
  ret float %out
}

; Shared 1-block IQ2_XXS helper: given blk ptr & x[0..7] in registers, returns block contribution!
define internal float @w5_iq2xxs_blk(
    ptr addrspace(1) %blk, ptr addrspace(1) %iq2_f16, ptr addrspace(1) %ks_f16,
    i64 %qs_bo64, i64 %sg_bo64, i32 %sig_sh,
    <4 x float> %x0, <4 x float> %x1) alwaysinline {
  %d     = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pqs   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qi    = load i8, ptr addrspace(1) %pqs, align 1
  %psg   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sg_bo64
  %s32   = load i32, ptr addrspace(1) %psg, align 2
  %qi64  = zext i8 %qi to i64
  %pg    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64
  %graw  = load <4 x i32>, ptr addrspace(1) %pg, align 16
  %si_r  = lshr i32 %s32, %sig_sh
  %si    = and i32 %si_r, 127
  %si64  = zext i32 %si to i64
  %ps    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64
  %sm    = load <4 x i32>, ptr addrspace(1) %ps, align 16
  %gs    = xor <4 x i32> %graw, %sm
  %gh    = bitcast <4 x i32> %gs to <8 x half>

  %sc_r  = lshr i32 %s32, 28
  %sc_f  = uitofp i32 %sc_r to float
  %sc_h  = fadd float %sc_f, 5.000000e-01
  %dba   = fmul float %d, %sc_h
  %db    = fmul float %dba, 2.500000e-01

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
  %dot = fadd float %pa3, %pb3
  %out = fmul float %db, %dot
  ret float %out
}

; Shared 1-block IQ2_XS helper
define internal float @w5_iq2xs_blk(
    ptr addrspace(1) %blk, ptr addrspace(1) %iq2xs_f16, ptr addrspace(1) %ks_f16,
    i64 %qs_bo64, i64 %sc_bo64, i32 %sc_sh,
    <4 x float> %x0, <4 x float> %x1) alwaysinline {
  %d     = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pqs   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %q16   = load i16, ptr addrspace(1) %pqs, align 2
  %psc   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc_bo64
  %scb   = load i8, ptr addrspace(1) %psc, align 1
  %q32   = zext i16 %q16 to i32
  %gi    = and i32 %q32, 511
  %si    = lshr i32 %q32, 9
  %gi64  = zext i32 %gi to i64
  %pg    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64
  %graw  = load <4 x i32>, ptr addrspace(1) %pg, align 16
  %si64  = zext i32 %si to i64
  %ps    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64
  %sm    = load <4 x i32>, ptr addrspace(1) %ps, align 16
  %gs    = xor <4 x i32> %graw, %sm
  %gh    = bitcast <4 x i32> %gs to <8 x half>

  %sc32  = zext i8 %scb to i32
  %scr   = lshr i32 %sc32, %sc_sh
  %sc4   = and i32 %scr, 15
  %scf   = uitofp i32 %sc4 to float
  %sch   = fadd float %scf, 5.000000e-01
  %dba   = fmul float %d, %sch
  %db    = fmul float %dba, 2.500000e-01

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
  %dot = fadd float %pa3, %pb3
  %out = fmul float %db, %dot
  ret float %out
}


; Fused Multi-Expert Gate+Up+SwiGLU (IQ1M) — reads x ONCE for gate & up, 0 s_gate/s_up writes!
; ptrs layout: gate_p[8] @0, up_p[8] @64, down_p[8] @128, w[8] @192
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq1m_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %mid,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_exp, float %limit) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %m3   = add i32 %M, 3
  %wg_e = lshr i32 %m3, 2
  %ei   = udiv i32 %gid, %wg_e
  %lgid = urem i32 %gid, %wg_e
  %row0 = shl i32 %lgid, 2
  %row  = add i32 %row0, %wave
  %ok_e = icmp ult i32 %ei, %n_exp
  %ok_r = icmp ult i32 %row, %M
  %ok   = and i1 %ok_e, %ok_r
  br i1 %ok, label %prep, label %exit

prep:
  %ei64  = zext i32 %ei to i64
  %pg_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %ei64
  %Wg    = load ptr addrspace(1), ptr addrspace(1) %pg_ptr, align 8
  %up_i  = add i64 %ei64, 8
  %pu_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %up_i
  %Wu    = load ptr addrspace(1), ptr addrspace(1) %pu_ptr, align 8

  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %M64    = zext i32 %M to i64
  %row_b  = mul i64 %nb64, 56
  %w_row  = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_row
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_row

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
  %x_off64 = zext i32 %x_lane_off to i64
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off64
  br label %loop

loop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %accg = phi float [ 0.0, %prep ], [ %accg_n, %loop ]
  %accu = phi float [ 0.0, %prep ], [ %accu_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %blkg = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %blku = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px   = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb64
  %x0_a  = load <4 x float>, ptr addrspace(1) %px, align 16
  %px4_a = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %x1_a  = load <4 x float>, ptr addrspace(1) %px4_a, align 16
  %xv0_a = extractelement <4 x float> %x0_a, i32 0
  %xv1_a = extractelement <4 x float> %x0_a, i32 1
  %xv2_a = extractelement <4 x float> %x0_a, i32 2
  %xv3_a = extractelement <4 x float> %x0_a, i32 3
  %xv4_a = extractelement <4 x float> %x1_a, i32 0
  %xv5_a = extractelement <4 x float> %x1_a, i32 1
  %xv6_a = extractelement <4 x float> %x1_a, i32 2
  %xv7_a = extractelement <4 x float> %x1_a, i32 3
  %s01_a = fadd float %xv0_a, %xv1_a
  %s23_a = fadd float %xv2_a, %xv3_a
  %s45_a = fadd float %xv4_a, %xv5_a
  %s67_a = fadd float %xv6_a, %xv7_a
  %s03_a = fadd float %s01_a, %s23_a
  %s47_a = fadd float %s45_a, %s67_a
  %sx_a  = fadd float %s03_a, %s47_a
  %dg   = call float @w5_iq1m_blk(ptr addrspace(1) %blkg, ptr addrspace(1) %iq1_f16, i64 %lane64, i64 %qh_off64, i32 %qh_shift, i32 %d_mask, i1 %use_hi, i32 %sc_wsh, i32 %sc_sh, <4 x float> %x0_a, <4 x float> %x1_a, float %sx_a)
  %du   = call float @w5_iq1m_blk(ptr addrspace(1) %blku, ptr addrspace(1) %iq1_f16, i64 %lane64, i64 %qh_off64, i32 %qh_shift, i32 %d_mask, i1 %use_hi, i32 %sc_wsh, i32 %sc_sh, <4 x float> %x0_a, <4 x float> %x1_a, float %sx_a)
  %accg_n = fadd float %accg, %dg
  %accu_n = fadd float %accu, %du
  %bi_n   = add i32 %bi, 1
  %more   = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %g0   = call float @w4_wave32_sum(float %accg_n)
  %u0   = call float @w4_wave32_sum(float %accu_n)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %gc   = call float @llvm.minnum.f32(float %g0, float %limit)
  %nlim = fneg float %limit
  %u1   = call float @llvm.maxnum.f32(float %u0, float %nlim)
  %uc   = call float @llvm.minnum.f32(float %u1, float %limit)
  %ng   = fneg float %gc
  %ngl2 = fmul float %ng, 0x3FF7154760000000
  %ex   = call float @llvm.exp2.f32(float %ngl2)
  %den  = fadd float 1.0, %ex
  %silu = fdiv float %gc, %den
  %res  = fmul float %silu, %uc
  %em   = mul i64 %ei64, %M64
  %oidx = add i64 %em, %row64
  %po   = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %oidx
  store float %res, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}


; Fused Multi-Expert Down + Weighted Reduce (IQ1M) — 0 s_ffn_slots, 0 k_reduce_rows!
define amdgpu_kernel void @ds41_moe_down_iq1m_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %mid,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_exp, i32 %add_flag) #0 {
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
  %K64    = zext i32 %K to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 56
  %w_row  = mul i64 %row64, %row_b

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
  %x_off64 = zext i32 %x_lane_off to i64
  %has_e  = icmp ugt i32 %n_exp, 0
  br i1 %has_e, label %eloop, label %reduce

eloop:
  %ei   = phi i32 [ 0, %prep ], [ %ei_n, %e_done ]
  %tot  = phi float [ 0.0, %prep ], [ %tot_n, %e_done ]
  %ei64 = zext i32 %ei to i64
  %dp_i = add i64 %ei64, 16
  %pdp  = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %dp_i
  %Wd   = load ptr addrspace(1), ptr addrspace(1) %pdp, align 8
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_row
  %wp_b = getelementptr inbounds i8, ptr addrspace(1) %ptrs, i64 192
  %wp_f = getelementptr inbounds float, ptr addrspace(1) %wp_b, i64 %ei64
  %we   = load float, ptr addrspace(1) %wp_f, align 4
  %moff = mul i64 %ei64, %K64
  %m0   = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %moff
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %m0, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %kloop2, label %kchk_t

kloop2:
  %bi2  = phi i32 [ 0, %eloop ], [ %bi2_n, %kloop2 ]
  %acc2 = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0  = mul i64 %bi2_64, 56
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 56
  %kb0  = shl i64 %bi2_64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb0
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  %x0_0  = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %x1_0  = load <4 x float>, ptr addrspace(1) %px4_0, align 16
  %xv0_0 = extractelement <4 x float> %x0_0, i32 0
  %xv1_0 = extractelement <4 x float> %x0_0, i32 1
  %xv2_0 = extractelement <4 x float> %x0_0, i32 2
  %xv3_0 = extractelement <4 x float> %x0_0, i32 3
  %xv4_0 = extractelement <4 x float> %x1_0, i32 0
  %xv5_0 = extractelement <4 x float> %x1_0, i32 1
  %xv6_0 = extractelement <4 x float> %x1_0, i32 2
  %xv7_0 = extractelement <4 x float> %x1_0, i32 3
  %s01_0 = fadd float %xv0_0, %xv1_0
  %s23_0 = fadd float %xv2_0, %xv3_0
  %s45_0 = fadd float %xv4_0, %xv5_0
  %s67_0 = fadd float %xv6_0, %xv7_0
  %s03_0 = fadd float %s01_0, %s23_0
  %s47_0 = fadd float %s45_0, %s67_0
  %sx_0  = fadd float %s03_0, %s47_0
  %x0_1  = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %x1_1  = load <4 x float>, ptr addrspace(1) %px4_1, align 16
  %xv0_1 = extractelement <4 x float> %x0_1, i32 0
  %xv1_1 = extractelement <4 x float> %x0_1, i32 1
  %xv2_1 = extractelement <4 x float> %x0_1, i32 2
  %xv3_1 = extractelement <4 x float> %x0_1, i32 3
  %xv4_1 = extractelement <4 x float> %x1_1, i32 0
  %xv5_1 = extractelement <4 x float> %x1_1, i32 1
  %xv6_1 = extractelement <4 x float> %x1_1, i32 2
  %xv7_1 = extractelement <4 x float> %x1_1, i32 3
  %s01_1 = fadd float %xv0_1, %xv1_1
  %s23_1 = fadd float %xv2_1, %xv3_1
  %s45_1 = fadd float %xv4_1, %xv5_1
  %s67_1 = fadd float %xv6_1, %xv7_1
  %s03_1 = fadd float %s01_1, %s23_1
  %s47_1 = fadd float %s45_1, %s67_1
  %sx_1  = fadd float %s03_1, %s47_1
  %dv0  = call float @w5_iq1m_blk(ptr addrspace(1) %blk0, ptr addrspace(1) %iq1_f16, i64 %lane64, i64 %qh_off64, i32 %qh_shift, i32 %d_mask, i1 %use_hi, i32 %sc_wsh, i32 %sc_sh, <4 x float> %x0_0, <4 x float> %x1_0, float %sx_0)
  %dv1  = call float @w5_iq1m_blk(ptr addrspace(1) %blk1, ptr addrspace(1) %iq1_f16, i64 %lane64, i64 %qh_off64, i32 %qh_shift, i32 %d_mask, i1 %use_hi, i32 %sc_wsh, i32 %sc_sh, <4 x float> %x0_1, <4 x float> %x1_1, float %sx_1)
  %am0  = fadd float %acc2, %dv0
  %acc2_n = fadd float %am0, %dv1
  %bi2_n  = add i32 %bi2, 2
  %more2  = icmp ult i32 %bi2_n, %nb_even
  br i1 %more2, label %kloop2, label %kchk_t

kchk_t:
  %acc_t = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %ktail, label %e_done

ktail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 56
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kbt
  %x0_t  = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %x1_t  = load <4 x float>, ptr addrspace(1) %px4_t, align 16
  %xv0_t = extractelement <4 x float> %x0_t, i32 0
  %xv1_t = extractelement <4 x float> %x0_t, i32 1
  %xv2_t = extractelement <4 x float> %x0_t, i32 2
  %xv3_t = extractelement <4 x float> %x0_t, i32 3
  %xv4_t = extractelement <4 x float> %x1_t, i32 0
  %xv5_t = extractelement <4 x float> %x1_t, i32 1
  %xv6_t = extractelement <4 x float> %x1_t, i32 2
  %xv7_t = extractelement <4 x float> %x1_t, i32 3
  %s01_t = fadd float %xv0_t, %xv1_t
  %s23_t = fadd float %xv2_t, %xv3_t
  %s45_t = fadd float %xv4_t, %xv5_t
  %s67_t = fadd float %xv6_t, %xv7_t
  %s03_t = fadd float %s01_t, %s23_t
  %s47_t = fadd float %s45_t, %s67_t
  %sx_t  = fadd float %s03_t, %s47_t
  %dvt  = call float @w5_iq1m_blk(ptr addrspace(1) %blkt, ptr addrspace(1) %iq1_f16, i64 %lane64, i64 %qh_off64, i32 %qh_shift, i32 %d_mask, i1 %use_hi, i32 %sc_wsh, i32 %sc_sh, <4 x float> %x0_t, <4 x float> %x1_t, float %sx_t)
  %acc_tf = fadd float %acc_t, %dvt
  br label %e_done

e_done:
  %acc_e = phi float [ %acc_t, %kchk_t ], [ %acc_tf, %ktail ]
  %tot_n = call float @llvm.fma.f32(float %we, float %acc_e, float %tot)
  %ei_n  = add i32 %ei, 1
  %moree = icmp ult i32 %ei_n, %n_exp
  br i1 %moree, label %eloop, label %reduce

reduce:
  %fin = phi float [ 0.0, %prep ], [ %tot_n, %e_done ]
  %sum = call float @w4_wave32_sum(float %fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sum
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; Fast 2-Token Shared Expert GEMM (IQ1M) — 2.5x faster than b5 for 2-token hits!
define amdgpu_kernel void @ds41_gemm_iq1m_b2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0,
    ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0,
    ptr addrspace(1) noalias %y1,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %w0, float %w1, i32 %add_flag) #0 {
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
  %x_off64 = zext i32 %x_lane_off to i64
  %x0_b = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %x1_b = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x0_b, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %x1_b, i64 %kb64

  %psc0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %sc_lo = load i32, ptr addrspace(1) %psc0, align 4
  %psc4  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 52
  %sc_hi = load i32, ptr addrspace(1) %psc4, align 4
  %pqs   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %lane64
  %qs    = load i8, ptr addrspace(1) %pqs, align 1
  %pqh   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qh_off64
  %qh    = load i8, ptr addrspace(1) %pqh, align 1
  %qs32  = zext i8 %qs to i32
  %qh32  = zext i8 %qh to i32
  %qh_h  = shl i32 %qh32, %qh_shift
  %qh_m  = and i32 %qh_h, 1792
  %gi    = or i32 %qs32, %qh_m
  %gi64  = zext i32 %gi to i64
  %pg    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64
  %graw  = load <4 x i32>, ptr addrspace(1) %pg, align 16
  %s0    = trunc i32 %sc_lo to i16
  %s1r   = lshr i32 %sc_lo, 16
  %s1    = trunc i32 %s1r to i16
  %s2    = trunc i32 %sc_hi to i16
  %s3r   = lshr i32 %sc_hi, 16
  %s3    = trunc i32 %s3r to i16
  %u0    = lshr i16 %s0, 12
  %u1a   = lshr i16 %s1, 8
  %u1    = and i16 %u1a, 240
  %u2a   = lshr i16 %s2, 4
  %u2    = and i16 %u2a, 3840
  %u3    = and i16 %s3, 61440
  %t01   = or i16 %u0, %u1
  %t23   = or i16 %u2, %u3
  %dfi   = or i16 %t01, %t23
  %dfh   = bitcast i16 %dfi to half
  %d     = fpext half %dfh to float
  %scw   = select i1 %use_hi, i32 %sc_hi, i32 %sc_lo
  %scv   = lshr i32 %scw, %sc_wsh
  %scr   = lshr i32 %scv, %sc_sh
  %sc3   = and i32 %scr, 7
  %sc2   = shl i32 %sc3, 1
  %sco   = or i32 %sc2, 1
  %scf   = uitofp i32 %sco to float
  %dl    = fmul float %d, %scf
  %db    = and i32 %qh32, %d_mask
  %dn    = icmp ne i32 %db, 0
  %del   = select i1 %dn, float -1.250000e-01, float 1.250000e-01
  %dot0  = call float @dot8_f16_delta(<4 x i32> %graw, float %del, ptr addrspace(1) %px0)
  %dot1  = call float @dot8_f16_delta(<4 x i32> %graw, float %del, ptr addrspace(1) %px1)
  %a0_n  = call float @llvm.fma.f32(float %dl, float %dot0, float %a0)
  %a1_n  = call float @llvm.fma.f32(float %dl, float %dot1, float %a1)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0  = call float @w4_wave32_sum(float %a0_n)
  %r1  = call float @w4_wave32_sum(float %a1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc0 = fmul float %r0, %w0
  %sc1 = fmul float %r1, %w1
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %o0 = load float, ptr addrspace(1) %py0, align 4
  %n0 = fadd float %o0, %sc0
  store float %n0, ptr addrspace(1) %py0, align 4
  %o1 = load float, ptr addrspace(1) %py1, align 4
  %n1 = fadd float %o1, %sc1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %exit

st_set:
  store float %sc0, ptr addrspace(1) %py0, align 4
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %exit

exit:
  ret void
}


; Fused Multi-Expert Gate+Up+SwiGLU (IQ2XXS) — reads x ONCE for gate & up, 0 s_gate/s_up writes!
; ptrs layout: gate_p[8] @0, up_p[8] @64, down_p[8] @128, w[8] @192
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xxs_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %mid,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_exp, float %limit) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %m3   = add i32 %M, 3
  %wg_e = lshr i32 %m3, 2
  %ei   = udiv i32 %gid, %wg_e
  %lgid = urem i32 %gid, %wg_e
  %row0 = shl i32 %lgid, 2
  %row  = add i32 %row0, %wave
  %ok_e = icmp ult i32 %ei, %n_exp
  %ok_r = icmp ult i32 %row, %M
  %ok   = and i1 %ok_e, %ok_r
  br i1 %ok, label %prep, label %exit

prep:
  %ei64  = zext i32 %ei to i64
  %pg_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %ei64
  %Wg    = load ptr addrspace(1), ptr addrspace(1) %pg_ptr, align 8
  %up_i  = add i64 %ei64, 8
  %pu_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %up_i
  %Wu    = load ptr addrspace(1), ptr addrspace(1) %pu_ptr, align 8

  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %M64    = zext i32 %M to i64
  %row_b  = mul i64 %nb64, 66
  %w_row  = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_row
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_row

  %iq2_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_f16  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ib      = lshr i32 %lane, 2
  %l       = and i32 %lane, 3
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l
  %qs_bo64 = zext i32 %qs_bo to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off64
  br label %loop

loop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %accg = phi float [ 0.0, %prep ], [ %accg_n, %loop ]
  %accu = phi float [ 0.0, %prep ], [ %accu_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %blkg = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %blku = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px   = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb64
  %x0_a  = load <4 x float>, ptr addrspace(1) %px, align 16
  %px4_a = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %x1_a  = load <4 x float>, ptr addrspace(1) %px4_a, align 16
  %dg   = call float @w5_iq2xxs_blk(ptr addrspace(1) %blkg, ptr addrspace(1) %iq2_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sg_bo64, i32 %sig_sh, <4 x float> %x0_a, <4 x float> %x1_a)
  %du   = call float @w5_iq2xxs_blk(ptr addrspace(1) %blku, ptr addrspace(1) %iq2_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sg_bo64, i32 %sig_sh, <4 x float> %x0_a, <4 x float> %x1_a)
  %accg_n = fadd float %accg, %dg
  %accu_n = fadd float %accu, %du
  %bi_n   = add i32 %bi, 1
  %more   = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %g0   = call float @w4_wave32_sum(float %accg_n)
  %u0   = call float @w4_wave32_sum(float %accu_n)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %gc   = call float @llvm.minnum.f32(float %g0, float %limit)
  %nlim = fneg float %limit
  %u1   = call float @llvm.maxnum.f32(float %u0, float %nlim)
  %uc   = call float @llvm.minnum.f32(float %u1, float %limit)
  %ng   = fneg float %gc
  %ngl2 = fmul float %ng, 0x3FF7154760000000
  %ex   = call float @llvm.exp2.f32(float %ngl2)
  %den  = fadd float 1.0, %ex
  %silu = fdiv float %gc, %den
  %res  = fmul float %silu, %uc
  %em   = mul i64 %ei64, %M64
  %oidx = add i64 %em, %row64
  %po   = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %oidx
  store float %res, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}


; Fused Multi-Expert Down + Weighted Reduce (IQ2XXS) — 0 s_ffn_slots, 0 k_reduce_rows!
define amdgpu_kernel void @ds41_moe_down_iq2xxs_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %mid,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_exp, i32 %add_flag) #0 {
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
  %K64    = zext i32 %K to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 66
  %w_row  = mul i64 %row64, %row_b

  %iq2_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_f16  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ib      = lshr i32 %lane, 2
  %l       = and i32 %lane, 3
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l
  %qs_bo64 = zext i32 %qs_bo to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %has_e  = icmp ugt i32 %n_exp, 0
  br i1 %has_e, label %eloop, label %reduce

eloop:
  %ei   = phi i32 [ 0, %prep ], [ %ei_n, %e_done ]
  %tot  = phi float [ 0.0, %prep ], [ %tot_n, %e_done ]
  %ei64 = zext i32 %ei to i64
  %dp_i = add i64 %ei64, 16
  %pdp  = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %dp_i
  %Wd   = load ptr addrspace(1), ptr addrspace(1) %pdp, align 8
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_row
  %wp_b = getelementptr inbounds i8, ptr addrspace(1) %ptrs, i64 192
  %wp_f = getelementptr inbounds float, ptr addrspace(1) %wp_b, i64 %ei64
  %we   = load float, ptr addrspace(1) %wp_f, align 4
  %moff = mul i64 %ei64, %K64
  %m0   = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %moff
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %m0, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %kloop2, label %kchk_t

kloop2:
  %bi2  = phi i32 [ 0, %eloop ], [ %bi2_n, %kloop2 ]
  %acc2 = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0  = mul i64 %bi2_64, 66
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 66
  %kb0  = shl i64 %bi2_64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb0
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  %x0_0  = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %x1_0  = load <4 x float>, ptr addrspace(1) %px4_0, align 16
  %x0_1  = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %x1_1  = load <4 x float>, ptr addrspace(1) %px4_1, align 16
  %dv0  = call float @w5_iq2xxs_blk(ptr addrspace(1) %blk0, ptr addrspace(1) %iq2_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sg_bo64, i32 %sig_sh, <4 x float> %x0_0, <4 x float> %x1_0)
  %dv1  = call float @w5_iq2xxs_blk(ptr addrspace(1) %blk1, ptr addrspace(1) %iq2_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sg_bo64, i32 %sig_sh, <4 x float> %x0_1, <4 x float> %x1_1)
  %am0  = fadd float %acc2, %dv0
  %acc2_n = fadd float %am0, %dv1
  %bi2_n  = add i32 %bi2, 2
  %more2  = icmp ult i32 %bi2_n, %nb_even
  br i1 %more2, label %kloop2, label %kchk_t

kchk_t:
  %acc_t = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %ktail, label %e_done

ktail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 66
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kbt
  %x0_t  = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %x1_t  = load <4 x float>, ptr addrspace(1) %px4_t, align 16
  %dvt  = call float @w5_iq2xxs_blk(ptr addrspace(1) %blkt, ptr addrspace(1) %iq2_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sg_bo64, i32 %sig_sh, <4 x float> %x0_t, <4 x float> %x1_t)
  %acc_tf = fadd float %acc_t, %dvt
  br label %e_done

e_done:
  %acc_e = phi float [ %acc_t, %kchk_t ], [ %acc_tf, %ktail ]
  %tot_n = call float @llvm.fma.f32(float %we, float %acc_e, float %tot)
  %ei_n  = add i32 %ei, 1
  %moree = icmp ult i32 %ei_n, %n_exp
  br i1 %moree, label %eloop, label %reduce

reduce:
  %fin = phi float [ 0.0, %prep ], [ %tot_n, %e_done ]
  %sum = call float @w4_wave32_sum(float %fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sum
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; Fast 2-Token Shared Expert GEMM (IQ2XXS) — 2.5x faster than b5 for 2-token hits!
define amdgpu_kernel void @ds41_gemm_iq2xxs_b2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0,
    ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0,
    ptr addrspace(1) noalias %y1,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %w0, float %w1, i32 %add_flag) #0 {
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

  %iq2_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_f16  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ib      = lshr i32 %lane, 2
  %l       = and i32 %lane, 3
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l
  %qs_bo64 = zext i32 %qs_bo to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %x0_b = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %x1_b = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x0_b, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %x1_b, i64 %kb64

  %d     = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pqs   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %qi    = load i8, ptr addrspace(1) %pqs, align 1
  %psg   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sg_bo64
  %s32   = load i32, ptr addrspace(1) %psg, align 2
  %qi64  = zext i8 %qi to i64
  %pg    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64
  %graw  = load <4 x i32>, ptr addrspace(1) %pg, align 16
  %si_r  = lshr i32 %s32, %sig_sh
  %si    = and i32 %si_r, 127
  %si64  = zext i32 %si to i64
  %ps    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64
  %sm    = load <4 x i32>, ptr addrspace(1) %ps, align 16
  %sc_r  = lshr i32 %s32, 28
  %sc_f  = uitofp i32 %sc_r to float
  %sc_h  = fadd float %sc_f, 5.000000e-01
  %dba   = fmul float %d, %sc_h
  %db    = fmul float %dba, 2.500000e-01
  %dot0  = call float @dot8_f16_signed(<4 x i32> %graw, <4 x i32> %sm, ptr addrspace(1) %px0)
  %dot1  = call float @dot8_f16_signed(<4 x i32> %graw, <4 x i32> %sm, ptr addrspace(1) %px1)
  %a0_n  = call float @llvm.fma.f32(float %db, float %dot0, float %a0)
  %a1_n  = call float @llvm.fma.f32(float %db, float %dot1, float %a1)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0  = call float @w4_wave32_sum(float %a0_n)
  %r1  = call float @w4_wave32_sum(float %a1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc0 = fmul float %r0, %w0
  %sc1 = fmul float %r1, %w1
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %o0 = load float, ptr addrspace(1) %py0, align 4
  %n0 = fadd float %o0, %sc0
  store float %n0, ptr addrspace(1) %py0, align 4
  %o1 = load float, ptr addrspace(1) %py1, align 4
  %n1 = fadd float %o1, %sc1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %exit

st_set:
  store float %sc0, ptr addrspace(1) %py0, align 4
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %exit

exit:
  ret void
}


; Fused Multi-Expert Gate+Up+SwiGLU (IQ2XS) — reads x ONCE for gate & up, 0 s_gate/s_up writes!
; ptrs layout: gate_p[8] @0, up_p[8] @64, down_p[8] @128, w[8] @192
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xs_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %mid,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_exp, float %limit) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %m3   = add i32 %M, 3
  %wg_e = lshr i32 %m3, 2
  %ei   = udiv i32 %gid, %wg_e
  %lgid = urem i32 %gid, %wg_e
  %row0 = shl i32 %lgid, 2
  %row  = add i32 %row0, %wave
  %ok_e = icmp ult i32 %ei, %n_exp
  %ok_r = icmp ult i32 %row, %M
  %ok   = and i1 %ok_e, %ok_r
  br i1 %ok, label %prep, label %exit

prep:
  %ei64  = zext i32 %ei to i64
  %pg_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %ei64
  %Wg    = load ptr addrspace(1), ptr addrspace(1) %pg_ptr, align 8
  %up_i  = add i64 %ei64, 8
  %pu_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %up_i
  %Wu    = load ptr addrspace(1), ptr addrspace(1) %pu_ptr, align 8

  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %M64    = zext i32 %M to i64
  %row_b  = mul i64 %nb64, 74
  %w_row  = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_row
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_row

  %iq2xs_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_f16    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ib      = lshr i32 %lane, 2
  %l       = and i32 %lane, 3
  %l2      = shl i32 %l, 1
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l2
  %qs_bo64 = zext i32 %qs_bo to i64
  %sc_bo   = add i32 66, %ib
  %sc_bo64 = zext i32 %sc_bo to i64
  %l_hi    = lshr i32 %l, 1
  %sc_sh   = shl i32 %l_hi, 2
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off64
  br label %loop

loop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %accg = phi float [ 0.0, %prep ], [ %accg_n, %loop ]
  %accu = phi float [ 0.0, %prep ], [ %accu_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %blkg = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %blku = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px   = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb64
  %x0_a  = load <4 x float>, ptr addrspace(1) %px, align 16
  %px4_a = getelementptr inbounds float, ptr addrspace(1) %px, i64 4
  %x1_a  = load <4 x float>, ptr addrspace(1) %px4_a, align 16
  %dg   = call float @w5_iq2xs_blk(ptr addrspace(1) %blkg, ptr addrspace(1) %iq2xs_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sc_bo64, i32 %sc_sh, <4 x float> %x0_a, <4 x float> %x1_a)
  %du   = call float @w5_iq2xs_blk(ptr addrspace(1) %blku, ptr addrspace(1) %iq2xs_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sc_bo64, i32 %sc_sh, <4 x float> %x0_a, <4 x float> %x1_a)
  %accg_n = fadd float %accg, %dg
  %accu_n = fadd float %accu, %du
  %bi_n   = add i32 %bi, 1
  %more   = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %g0   = call float @w4_wave32_sum(float %accg_n)
  %u0   = call float @w4_wave32_sum(float %accu_n)
  %is0  = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %gc   = call float @llvm.minnum.f32(float %g0, float %limit)
  %nlim = fneg float %limit
  %u1   = call float @llvm.maxnum.f32(float %u0, float %nlim)
  %uc   = call float @llvm.minnum.f32(float %u1, float %limit)
  %ng   = fneg float %gc
  %ngl2 = fmul float %ng, 0x3FF7154760000000
  %ex   = call float @llvm.exp2.f32(float %ngl2)
  %den  = fadd float 1.0, %ex
  %silu = fdiv float %gc, %den
  %res  = fmul float %silu, %uc
  %em   = mul i64 %ei64, %M64
  %oidx = add i64 %em, %row64
  %po   = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %oidx
  store float %res, ptr addrspace(1) %po, align 4
  br label %exit

exit:
  ret void
}


; Fused Multi-Expert Down + Weighted Reduce (IQ2XS) — 0 s_ffn_slots, 0 k_reduce_rows!
define amdgpu_kernel void @ds41_moe_down_iq2xs_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %mid,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_exp, i32 %add_flag) #0 {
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
  %K64    = zext i32 %K to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 74
  %w_row  = mul i64 %row64, %row_b

  %iq2xs_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_f16    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ib      = lshr i32 %lane, 2
  %l       = and i32 %lane, 3
  %l2      = shl i32 %l, 1
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l2
  %qs_bo64 = zext i32 %qs_bo to i64
  %sc_bo   = add i32 66, %ib
  %sc_bo64 = zext i32 %sc_bo to i64
  %l_hi    = lshr i32 %l, 1
  %sc_sh   = shl i32 %l_hi, 2
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %has_e  = icmp ugt i32 %n_exp, 0
  br i1 %has_e, label %eloop, label %reduce

eloop:
  %ei   = phi i32 [ 0, %prep ], [ %ei_n, %e_done ]
  %tot  = phi float [ 0.0, %prep ], [ %tot_n, %e_done ]
  %ei64 = zext i32 %ei to i64
  %dp_i = add i64 %ei64, 16
  %pdp  = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %dp_i
  %Wd   = load ptr addrspace(1), ptr addrspace(1) %pdp, align 8
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_row
  %wp_b = getelementptr inbounds i8, ptr addrspace(1) %ptrs, i64 192
  %wp_f = getelementptr inbounds float, ptr addrspace(1) %wp_b, i64 %ei64
  %we   = load float, ptr addrspace(1) %wp_f, align 4
  %moff = mul i64 %ei64, %K64
  %m0   = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %moff
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %m0, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %kloop2, label %kchk_t

kloop2:
  %bi2  = phi i32 [ 0, %eloop ], [ %bi2_n, %kloop2 ]
  %acc2 = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
  %bi2_64 = zext i32 %bi2 to i64
  %bo0  = mul i64 %bi2_64, 74
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 74
  %kb0  = shl i64 %bi2_64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb0
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  %x0_0  = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %x1_0  = load <4 x float>, ptr addrspace(1) %px4_0, align 16
  %x0_1  = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %x1_1  = load <4 x float>, ptr addrspace(1) %px4_1, align 16
  %dv0  = call float @w5_iq2xs_blk(ptr addrspace(1) %blk0, ptr addrspace(1) %iq2xs_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sc_bo64, i32 %sc_sh, <4 x float> %x0_0, <4 x float> %x1_0)
  %dv1  = call float @w5_iq2xs_blk(ptr addrspace(1) %blk1, ptr addrspace(1) %iq2xs_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sc_bo64, i32 %sc_sh, <4 x float> %x0_1, <4 x float> %x1_1)
  %am0  = fadd float %acc2, %dv0
  %acc2_n = fadd float %am0, %dv1
  %bi2_n  = add i32 %bi2, 2
  %more2  = icmp ult i32 %bi2_n, %nb_even
  br i1 %more2, label %kloop2, label %kchk_t

kchk_t:
  %acc_t = phi float [ 0.0, %eloop ], [ %acc2_n, %kloop2 ]
  %has_t = icmp ult i32 %nb_even, %nb
  br i1 %has_t, label %ktail, label %e_done

ktail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 74
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kbt
  %x0_t  = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_t = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %x1_t  = load <4 x float>, ptr addrspace(1) %px4_t, align 16
  %dvt  = call float @w5_iq2xs_blk(ptr addrspace(1) %blkt, ptr addrspace(1) %iq2xs_f16, ptr addrspace(1) %ks_f16, i64 %qs_bo64, i64 %sc_bo64, i32 %sc_sh, <4 x float> %x0_t, <4 x float> %x1_t)
  %acc_tf = fadd float %acc_t, %dvt
  br label %e_done

e_done:
  %acc_e = phi float [ %acc_t, %kchk_t ], [ %acc_tf, %ktail ]
  %tot_n = call float @llvm.fma.f32(float %we, float %acc_e, float %tot)
  %ei_n  = add i32 %ei, 1
  %moree = icmp ult i32 %ei_n, %n_exp
  br i1 %moree, label %eloop, label %reduce

reduce:
  %fin = phi float [ 0.0, %prep ], [ %tot_n, %e_done ]
  %sum = call float @w4_wave32_sum(float %fin)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %py  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sum
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit

st_set:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit

exit:
  ret void
}


; Fast 2-Token Shared Expert GEMM (IQ2XS) — 2.5x faster than b5 for 2-token hits!
define amdgpu_kernel void @ds41_gemm_iq2xs_b2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0,
    ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0,
    ptr addrspace(1) noalias %y1,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %w0, float %w1, i32 %add_flag) #0 {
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

  %iq2xs_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_f16    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %ib      = lshr i32 %lane, 2
  %l       = and i32 %lane, 3
  %l2      = shl i32 %l, 1
  %ib8     = shl i32 %ib, 3
  %qs_bo0  = add i32 2, %ib8
  %qs_bo   = add i32 %qs_bo0, %l2
  %qs_bo64 = zext i32 %qs_bo to i64
  %sc_bo   = add i32 66, %ib
  %sc_bo64 = zext i32 %sc_bo to i64
  %l_hi    = lshr i32 %l, 1
  %sc_sh   = shl i32 %l_hi, 2
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %x0_b = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %x1_b = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x0_b, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %x1_b, i64 %kb64

  %d     = call float @w4_load_f16(ptr addrspace(1) %blk)
  %pqs   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs_bo64
  %q16   = load i16, ptr addrspace(1) %pqs, align 2
  %psc   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc_bo64
  %scb   = load i8, ptr addrspace(1) %psc, align 1
  %q32   = zext i16 %q16 to i32
  %gi    = and i32 %q32, 511
  %si    = lshr i32 %q32, 9
  %gi64  = zext i32 %gi to i64
  %pg    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64
  %graw  = load <4 x i32>, ptr addrspace(1) %pg, align 16
  %si64  = zext i32 %si to i64
  %ps    = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64
  %sm    = load <4 x i32>, ptr addrspace(1) %ps, align 16
  %sc32  = zext i8 %scb to i32
  %scr   = lshr i32 %sc32, %sc_sh
  %sc4   = and i32 %scr, 15
  %scf   = uitofp i32 %sc4 to float
  %sch   = fadd float %scf, 5.000000e-01
  %dba   = fmul float %d, %sch
  %db    = fmul float %dba, 2.500000e-01
  %dot0  = call float @dot8_f16_signed(<4 x i32> %graw, <4 x i32> %sm, ptr addrspace(1) %px0)
  %dot1  = call float @dot8_f16_signed(<4 x i32> %graw, <4 x i32> %sm, ptr addrspace(1) %px1)
  %a0_n  = call float @llvm.fma.f32(float %db, float %dot0, float %a0)
  %a1_n  = call float @llvm.fma.f32(float %db, float %dot1, float %a1)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0  = call float @w4_wave32_sum(float %a0_n)
  %r1  = call float @w4_wave32_sum(float %a1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc0 = fmul float %r0, %w0
  %sc1 = fmul float %r1, %w1
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %st_add, label %st_set

st_add:
  %o0 = load float, ptr addrspace(1) %py0, align 4
  %n0 = fadd float %o0, %sc0
  store float %n0, ptr addrspace(1) %py0, align 4
  %o1 = load float, ptr addrspace(1) %py1, align 4
  %n1 = fadd float %o1, %sc1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %exit

st_set:
  store float %sc0, ptr addrspace(1) %py0, align 4
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %exit

exit:
  ret void
}
