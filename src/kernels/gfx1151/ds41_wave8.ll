; ============================================================================
; jaikooo-braid — Wave 8 Zero-Spill gfx1151 Prefill & CED-140 Kernels
; Ninmu Labs (London, UK) — MIT License
; ============================================================================
declare float @llvm.fabs.f32(float) #1

define internal float @w8_wave32_sum_f32(float %v) alwaysinline {
  %r = call float @wave32_sum_f32(float %v)
  ret float %r
}

define internal float @w8_load_f16(ptr addrspace(1) %p) alwaysinline {
  %h = load half, ptr addrspace(1) %p, align 2
  %f = fpext half %h to float
  ret float %f
}

define internal <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %p) alwaysinline {
  %p0 = getelementptr inbounds float, ptr addrspace(1) %p, i64 0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p, i64 8
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p, i64 12
  %v0 = load <4 x float>, ptr addrspace(1) %p0, align 16
  %v1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %v2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %v3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %h0 = fptrunc <4 x float> %v0 to <4 x half>
  %h1 = fptrunc <4 x float> %v1 to <4 x half>
  %h2 = fptrunc <4 x float> %v2 to <4 x half>
  %h3 = fptrunc <4 x float> %v3 to <4 x half>
  %h01 = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %h23 = shufflevector <4 x half> %h2, <4 x half> %h3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %res = shufflevector <8 x half> %h01, <8 x half> %h23, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x half> %res
}

define internal <16 x half> @w8_dequant16_q5k(
    ptr addrspace(1) %pqs, ptr addrspace(1) %pqh, i32 %nsh, i32 %qhsh, float %dd, float %mm) alwaysinline {
  %q0 = load i32, ptr addrspace(1) %pqs, align 4
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %pqs, i64 4
  %q1 = load i32, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr inbounds i8, ptr addrspace(1) %pqs, i64 8
  %q2 = load i32, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr inbounds i8, ptr addrspace(1) %pqs, i64 12
  %q3 = load i32, ptr addrspace(1) %p3, align 4
  %h0 = load i32, ptr addrspace(1) %pqh, align 4
  %ph1 = getelementptr inbounds i8, ptr addrspace(1) %pqh, i64 4
  %h1 = load i32, ptr addrspace(1) %ph1, align 4
  %ph2 = getelementptr inbounds i8, ptr addrspace(1) %pqh, i64 8
  %h2 = load i32, ptr addrspace(1) %ph2, align 4
  %ph3 = getelementptr inbounds i8, ptr addrspace(1) %pqh, i64 12
  %h3 = load i32, ptr addrspace(1) %ph3, align 4

  %qb_0 = lshr i32 %q0, 0
  %qs_0 = lshr i32 %qb_0, %nsh
  %ql_0 = and i32 %qs_0, 15
  %hb_0 = lshr i32 %h0, 0
  %hs_0 = lshr i32 %hb_0, %qhsh
  %hm_0 = and i32 %hs_0, 1
  %hi_0 = shl i32 %hm_0, 4
  %qv_0 = or i32 %ql_0, %hi_0
  %qf_0 = uitofp i32 %qv_0 to float
  %neg_mm_0 = fneg float %mm
  %wf_0 = call float @llvm.fma.f32(float %dd, float %qf_0, float %neg_mm_0)
  %wh_0 = fptrunc float %wf_0 to half
  %vec_0 = insertelement <16 x half> poison, half %wh_0, i32 0
  %qb_1 = lshr i32 %q0, 8
  %qs_1 = lshr i32 %qb_1, %nsh
  %ql_1 = and i32 %qs_1, 15
  %hb_1 = lshr i32 %h0, 8
  %hs_1 = lshr i32 %hb_1, %qhsh
  %hm_1 = and i32 %hs_1, 1
  %hi_1 = shl i32 %hm_1, 4
  %qv_1 = or i32 %ql_1, %hi_1
  %qf_1 = uitofp i32 %qv_1 to float
  %neg_mm_1 = fneg float %mm
  %wf_1 = call float @llvm.fma.f32(float %dd, float %qf_1, float %neg_mm_1)
  %wh_1 = fptrunc float %wf_1 to half
  %vec_1 = insertelement <16 x half> %vec_0, half %wh_1, i32 1
  %qb_2 = lshr i32 %q0, 16
  %qs_2 = lshr i32 %qb_2, %nsh
  %ql_2 = and i32 %qs_2, 15
  %hb_2 = lshr i32 %h0, 16
  %hs_2 = lshr i32 %hb_2, %qhsh
  %hm_2 = and i32 %hs_2, 1
  %hi_2 = shl i32 %hm_2, 4
  %qv_2 = or i32 %ql_2, %hi_2
  %qf_2 = uitofp i32 %qv_2 to float
  %neg_mm_2 = fneg float %mm
  %wf_2 = call float @llvm.fma.f32(float %dd, float %qf_2, float %neg_mm_2)
  %wh_2 = fptrunc float %wf_2 to half
  %vec_2 = insertelement <16 x half> %vec_1, half %wh_2, i32 2
  %qb_3 = lshr i32 %q0, 24
  %qs_3 = lshr i32 %qb_3, %nsh
  %ql_3 = and i32 %qs_3, 15
  %hb_3 = lshr i32 %h0, 24
  %hs_3 = lshr i32 %hb_3, %qhsh
  %hm_3 = and i32 %hs_3, 1
  %hi_3 = shl i32 %hm_3, 4
  %qv_3 = or i32 %ql_3, %hi_3
  %qf_3 = uitofp i32 %qv_3 to float
  %neg_mm_3 = fneg float %mm
  %wf_3 = call float @llvm.fma.f32(float %dd, float %qf_3, float %neg_mm_3)
  %wh_3 = fptrunc float %wf_3 to half
  %vec_3 = insertelement <16 x half> %vec_2, half %wh_3, i32 3
  %qb_4 = lshr i32 %q1, 0
  %qs_4 = lshr i32 %qb_4, %nsh
  %ql_4 = and i32 %qs_4, 15
  %hb_4 = lshr i32 %h1, 0
  %hs_4 = lshr i32 %hb_4, %qhsh
  %hm_4 = and i32 %hs_4, 1
  %hi_4 = shl i32 %hm_4, 4
  %qv_4 = or i32 %ql_4, %hi_4
  %qf_4 = uitofp i32 %qv_4 to float
  %neg_mm_4 = fneg float %mm
  %wf_4 = call float @llvm.fma.f32(float %dd, float %qf_4, float %neg_mm_4)
  %wh_4 = fptrunc float %wf_4 to half
  %vec_4 = insertelement <16 x half> %vec_3, half %wh_4, i32 4
  %qb_5 = lshr i32 %q1, 8
  %qs_5 = lshr i32 %qb_5, %nsh
  %ql_5 = and i32 %qs_5, 15
  %hb_5 = lshr i32 %h1, 8
  %hs_5 = lshr i32 %hb_5, %qhsh
  %hm_5 = and i32 %hs_5, 1
  %hi_5 = shl i32 %hm_5, 4
  %qv_5 = or i32 %ql_5, %hi_5
  %qf_5 = uitofp i32 %qv_5 to float
  %neg_mm_5 = fneg float %mm
  %wf_5 = call float @llvm.fma.f32(float %dd, float %qf_5, float %neg_mm_5)
  %wh_5 = fptrunc float %wf_5 to half
  %vec_5 = insertelement <16 x half> %vec_4, half %wh_5, i32 5
  %qb_6 = lshr i32 %q1, 16
  %qs_6 = lshr i32 %qb_6, %nsh
  %ql_6 = and i32 %qs_6, 15
  %hb_6 = lshr i32 %h1, 16
  %hs_6 = lshr i32 %hb_6, %qhsh
  %hm_6 = and i32 %hs_6, 1
  %hi_6 = shl i32 %hm_6, 4
  %qv_6 = or i32 %ql_6, %hi_6
  %qf_6 = uitofp i32 %qv_6 to float
  %neg_mm_6 = fneg float %mm
  %wf_6 = call float @llvm.fma.f32(float %dd, float %qf_6, float %neg_mm_6)
  %wh_6 = fptrunc float %wf_6 to half
  %vec_6 = insertelement <16 x half> %vec_5, half %wh_6, i32 6
  %qb_7 = lshr i32 %q1, 24
  %qs_7 = lshr i32 %qb_7, %nsh
  %ql_7 = and i32 %qs_7, 15
  %hb_7 = lshr i32 %h1, 24
  %hs_7 = lshr i32 %hb_7, %qhsh
  %hm_7 = and i32 %hs_7, 1
  %hi_7 = shl i32 %hm_7, 4
  %qv_7 = or i32 %ql_7, %hi_7
  %qf_7 = uitofp i32 %qv_7 to float
  %neg_mm_7 = fneg float %mm
  %wf_7 = call float @llvm.fma.f32(float %dd, float %qf_7, float %neg_mm_7)
  %wh_7 = fptrunc float %wf_7 to half
  %vec_7 = insertelement <16 x half> %vec_6, half %wh_7, i32 7
  %qb_8 = lshr i32 %q2, 0
  %qs_8 = lshr i32 %qb_8, %nsh
  %ql_8 = and i32 %qs_8, 15
  %hb_8 = lshr i32 %h2, 0
  %hs_8 = lshr i32 %hb_8, %qhsh
  %hm_8 = and i32 %hs_8, 1
  %hi_8 = shl i32 %hm_8, 4
  %qv_8 = or i32 %ql_8, %hi_8
  %qf_8 = uitofp i32 %qv_8 to float
  %neg_mm_8 = fneg float %mm
  %wf_8 = call float @llvm.fma.f32(float %dd, float %qf_8, float %neg_mm_8)
  %wh_8 = fptrunc float %wf_8 to half
  %vec_8 = insertelement <16 x half> %vec_7, half %wh_8, i32 8
  %qb_9 = lshr i32 %q2, 8
  %qs_9 = lshr i32 %qb_9, %nsh
  %ql_9 = and i32 %qs_9, 15
  %hb_9 = lshr i32 %h2, 8
  %hs_9 = lshr i32 %hb_9, %qhsh
  %hm_9 = and i32 %hs_9, 1
  %hi_9 = shl i32 %hm_9, 4
  %qv_9 = or i32 %ql_9, %hi_9
  %qf_9 = uitofp i32 %qv_9 to float
  %neg_mm_9 = fneg float %mm
  %wf_9 = call float @llvm.fma.f32(float %dd, float %qf_9, float %neg_mm_9)
  %wh_9 = fptrunc float %wf_9 to half
  %vec_9 = insertelement <16 x half> %vec_8, half %wh_9, i32 9
  %qb_10 = lshr i32 %q2, 16
  %qs_10 = lshr i32 %qb_10, %nsh
  %ql_10 = and i32 %qs_10, 15
  %hb_10 = lshr i32 %h2, 16
  %hs_10 = lshr i32 %hb_10, %qhsh
  %hm_10 = and i32 %hs_10, 1
  %hi_10 = shl i32 %hm_10, 4
  %qv_10 = or i32 %ql_10, %hi_10
  %qf_10 = uitofp i32 %qv_10 to float
  %neg_mm_10 = fneg float %mm
  %wf_10 = call float @llvm.fma.f32(float %dd, float %qf_10, float %neg_mm_10)
  %wh_10 = fptrunc float %wf_10 to half
  %vec_10 = insertelement <16 x half> %vec_9, half %wh_10, i32 10
  %qb_11 = lshr i32 %q2, 24
  %qs_11 = lshr i32 %qb_11, %nsh
  %ql_11 = and i32 %qs_11, 15
  %hb_11 = lshr i32 %h2, 24
  %hs_11 = lshr i32 %hb_11, %qhsh
  %hm_11 = and i32 %hs_11, 1
  %hi_11 = shl i32 %hm_11, 4
  %qv_11 = or i32 %ql_11, %hi_11
  %qf_11 = uitofp i32 %qv_11 to float
  %neg_mm_11 = fneg float %mm
  %wf_11 = call float @llvm.fma.f32(float %dd, float %qf_11, float %neg_mm_11)
  %wh_11 = fptrunc float %wf_11 to half
  %vec_11 = insertelement <16 x half> %vec_10, half %wh_11, i32 11
  %qb_12 = lshr i32 %q3, 0
  %qs_12 = lshr i32 %qb_12, %nsh
  %ql_12 = and i32 %qs_12, 15
  %hb_12 = lshr i32 %h3, 0
  %hs_12 = lshr i32 %hb_12, %qhsh
  %hm_12 = and i32 %hs_12, 1
  %hi_12 = shl i32 %hm_12, 4
  %qv_12 = or i32 %ql_12, %hi_12
  %qf_12 = uitofp i32 %qv_12 to float
  %neg_mm_12 = fneg float %mm
  %wf_12 = call float @llvm.fma.f32(float %dd, float %qf_12, float %neg_mm_12)
  %wh_12 = fptrunc float %wf_12 to half
  %vec_12 = insertelement <16 x half> %vec_11, half %wh_12, i32 12
  %qb_13 = lshr i32 %q3, 8
  %qs_13 = lshr i32 %qb_13, %nsh
  %ql_13 = and i32 %qs_13, 15
  %hb_13 = lshr i32 %h3, 8
  %hs_13 = lshr i32 %hb_13, %qhsh
  %hm_13 = and i32 %hs_13, 1
  %hi_13 = shl i32 %hm_13, 4
  %qv_13 = or i32 %ql_13, %hi_13
  %qf_13 = uitofp i32 %qv_13 to float
  %neg_mm_13 = fneg float %mm
  %wf_13 = call float @llvm.fma.f32(float %dd, float %qf_13, float %neg_mm_13)
  %wh_13 = fptrunc float %wf_13 to half
  %vec_13 = insertelement <16 x half> %vec_12, half %wh_13, i32 13
  %qb_14 = lshr i32 %q3, 16
  %qs_14 = lshr i32 %qb_14, %nsh
  %ql_14 = and i32 %qs_14, 15
  %hb_14 = lshr i32 %h3, 16
  %hs_14 = lshr i32 %hb_14, %qhsh
  %hm_14 = and i32 %hs_14, 1
  %hi_14 = shl i32 %hm_14, 4
  %qv_14 = or i32 %ql_14, %hi_14
  %qf_14 = uitofp i32 %qv_14 to float
  %neg_mm_14 = fneg float %mm
  %wf_14 = call float @llvm.fma.f32(float %dd, float %qf_14, float %neg_mm_14)
  %wh_14 = fptrunc float %wf_14 to half
  %vec_14 = insertelement <16 x half> %vec_13, half %wh_14, i32 14
  %qb_15 = lshr i32 %q3, 24
  %qs_15 = lshr i32 %qb_15, %nsh
  %ql_15 = and i32 %qs_15, 15
  %hb_15 = lshr i32 %h3, 24
  %hs_15 = lshr i32 %hb_15, %qhsh
  %hm_15 = and i32 %hs_15, 1
  %hi_15 = shl i32 %hm_15, 4
  %qv_15 = or i32 %ql_15, %hi_15
  %qf_15 = uitofp i32 %qv_15 to float
  %neg_mm_15 = fneg float %mm
  %wf_15 = call float @llvm.fma.f32(float %dd, float %qf_15, float %neg_mm_15)
  %wh_15 = fptrunc float %wf_15 to half
  %vec_15 = insertelement <16 x half> %vec_14, half %wh_15, i32 15
  ret <16 x half> %vec_15
}


define internal <16 x half> @w8_dequant16_q8_0(ptr addrspace(1) %pqs, float %d) alwaysinline {
  %v16 = load <16 x i8>, ptr addrspace(1) %pqs, align 2
  %vf  = sitofp <16 x i8> %v16 to <16 x float>
  %di  = insertelement <16 x float> poison, float %d, i32 0
  %dv  = shufflevector <16 x float> %di, <16 x float> poison, <16 x i32> zeroinitializer
  %wv  = fmul <16 x float> %vf, %dv
  %wh  = fptrunc <16 x float> %wv to <16 x half>
  ret <16 x half> %wh
}


define internal <16 x half> @w8_load16_bf16_to_f16(ptr addrspace(1) %pw) alwaysinline {
  %v16 = load <16 x i16>, ptr addrspace(1) %pw, align 4
  %z32 = zext <16 x i16> %v16 to <16 x i32>
  %s32 = shl <16 x i32> %z32, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
  %vf  = bitcast <16 x i32> %s32 to <16 x float>
  %wh  = fptrunc <16 x float> %vf to <16 x half>
  ret <16 x half> %wh
}


; ============================================================================
; ds41_gemm_q5k_wmma32_tiled_w32 — 2D M-outer/B-inner Zero-LDS FP16-WMMA32 Q5_K (Arbitrary B!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_wmma32_tiled_w32(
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
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %y_stride = add i64 %M64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_g3_3, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32

  %kb64 = shl i64 %bi64, 8
  %px0_blk = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64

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
  %wb_g0_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %wb_g0_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %wb_g0_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %wb_g0_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %wb_g1_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %wb_g1_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %wb_g1_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %wb_g2_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %wb_g2_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %wb_g2_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %wb_g3_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %wb_g3_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %wb_g3_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done
done:
  %da = icmp ne i32 %add_flag, 0
  br i1 %row_ok, label %st_begin, label %exit
st_begin:
  %bh_0 = add i32 %half, 0
  %b_0  = add i32 %b_base, %bh_0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc0_g3_3, i32 0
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
  %bh_1 = add i32 %half, 2
  %b_1  = add i32 %b_base, %bh_1
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc0_g3_3, i32 1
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
  %bh_2 = add i32 %half, 4
  %b_2  = add i32 %b_base, %bh_2
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc0_g3_3, i32 2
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
  %bh_3 = add i32 %half, 6
  %b_3  = add i32 %b_base, %bh_3
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc0_g3_3, i32 3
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
  %bh_4 = add i32 %half, 8
  %b_4  = add i32 %b_base, %bh_4
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc0_g3_3, i32 4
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
  %bh_5 = add i32 %half, 10
  %b_5  = add i32 %b_base, %bh_5
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc0_g3_3, i32 5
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
  %bh_6 = add i32 %half, 12
  %b_6  = add i32 %b_base, %bh_6
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc0_g3_3, i32 6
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
  %bh_7 = add i32 %half, 14
  %b_7  = add i32 %b_base, %bh_7
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc0_g3_3, i32 7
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
  %bh_8 = add i32 %half, 16
  %b_8  = add i32 %b_base, %bh_8
  %bok_8 = icmp ult i32 %b_8, %B
  br i1 %bok_8, label %st_8, label %st_n8
st_8:
  %v_8 = extractelement <8 x float> %acc1_g3_3, i32 0
  %sc_8 = fmul float %v_8, %scale
  %b64_8 = zext i32 %b_8 to i64
  %yo_8 = mul i64 %b64_8, %y_stride
  %yi_8 = add i64 %yo_8, %y_col
  %py_8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  br i1 %da, label %sta_8, label %sts_8
sta_8:
  %old_8 = load float, ptr addrspace(1) %py_8, align 4
  %nw_8 = fadd float %old_8, %sc_8
  store float %nw_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
sts_8:
  store float %sc_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
st_n8:
  %bh_9 = add i32 %half, 18
  %b_9  = add i32 %b_base, %bh_9
  %bok_9 = icmp ult i32 %b_9, %B
  br i1 %bok_9, label %st_9, label %st_n9
st_9:
  %v_9 = extractelement <8 x float> %acc1_g3_3, i32 1
  %sc_9 = fmul float %v_9, %scale
  %b64_9 = zext i32 %b_9 to i64
  %yo_9 = mul i64 %b64_9, %y_stride
  %yi_9 = add i64 %yo_9, %y_col
  %py_9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  br i1 %da, label %sta_9, label %sts_9
sta_9:
  %old_9 = load float, ptr addrspace(1) %py_9, align 4
  %nw_9 = fadd float %old_9, %sc_9
  store float %nw_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
sts_9:
  store float %sc_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
st_n9:
  %bh_10 = add i32 %half, 20
  %b_10  = add i32 %b_base, %bh_10
  %bok_10 = icmp ult i32 %b_10, %B
  br i1 %bok_10, label %st_10, label %st_n10
st_10:
  %v_10 = extractelement <8 x float> %acc1_g3_3, i32 2
  %sc_10 = fmul float %v_10, %scale
  %b64_10 = zext i32 %b_10 to i64
  %yo_10 = mul i64 %b64_10, %y_stride
  %yi_10 = add i64 %yo_10, %y_col
  %py_10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  br i1 %da, label %sta_10, label %sts_10
sta_10:
  %old_10 = load float, ptr addrspace(1) %py_10, align 4
  %nw_10 = fadd float %old_10, %sc_10
  store float %nw_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
sts_10:
  store float %sc_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
st_n10:
  %bh_11 = add i32 %half, 22
  %b_11  = add i32 %b_base, %bh_11
  %bok_11 = icmp ult i32 %b_11, %B
  br i1 %bok_11, label %st_11, label %st_n11
st_11:
  %v_11 = extractelement <8 x float> %acc1_g3_3, i32 3
  %sc_11 = fmul float %v_11, %scale
  %b64_11 = zext i32 %b_11 to i64
  %yo_11 = mul i64 %b64_11, %y_stride
  %yi_11 = add i64 %yo_11, %y_col
  %py_11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  br i1 %da, label %sta_11, label %sts_11
sta_11:
  %old_11 = load float, ptr addrspace(1) %py_11, align 4
  %nw_11 = fadd float %old_11, %sc_11
  store float %nw_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
sts_11:
  store float %sc_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
st_n11:
  %bh_12 = add i32 %half, 24
  %b_12  = add i32 %b_base, %bh_12
  %bok_12 = icmp ult i32 %b_12, %B
  br i1 %bok_12, label %st_12, label %st_n12
st_12:
  %v_12 = extractelement <8 x float> %acc1_g3_3, i32 4
  %sc_12 = fmul float %v_12, %scale
  %b64_12 = zext i32 %b_12 to i64
  %yo_12 = mul i64 %b64_12, %y_stride
  %yi_12 = add i64 %yo_12, %y_col
  %py_12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  br i1 %da, label %sta_12, label %sts_12
sta_12:
  %old_12 = load float, ptr addrspace(1) %py_12, align 4
  %nw_12 = fadd float %old_12, %sc_12
  store float %nw_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
sts_12:
  store float %sc_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
st_n12:
  %bh_13 = add i32 %half, 26
  %b_13  = add i32 %b_base, %bh_13
  %bok_13 = icmp ult i32 %b_13, %B
  br i1 %bok_13, label %st_13, label %st_n13
st_13:
  %v_13 = extractelement <8 x float> %acc1_g3_3, i32 5
  %sc_13 = fmul float %v_13, %scale
  %b64_13 = zext i32 %b_13 to i64
  %yo_13 = mul i64 %b64_13, %y_stride
  %yi_13 = add i64 %yo_13, %y_col
  %py_13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  br i1 %da, label %sta_13, label %sts_13
sta_13:
  %old_13 = load float, ptr addrspace(1) %py_13, align 4
  %nw_13 = fadd float %old_13, %sc_13
  store float %nw_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
sts_13:
  store float %sc_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
st_n13:
  %bh_14 = add i32 %half, 28
  %b_14  = add i32 %b_base, %bh_14
  %bok_14 = icmp ult i32 %b_14, %B
  br i1 %bok_14, label %st_14, label %st_n14
st_14:
  %v_14 = extractelement <8 x float> %acc1_g3_3, i32 6
  %sc_14 = fmul float %v_14, %scale
  %b64_14 = zext i32 %b_14 to i64
  %yo_14 = mul i64 %b64_14, %y_stride
  %yi_14 = add i64 %yo_14, %y_col
  %py_14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  br i1 %da, label %sta_14, label %sts_14
sta_14:
  %old_14 = load float, ptr addrspace(1) %py_14, align 4
  %nw_14 = fadd float %old_14, %sc_14
  store float %nw_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
sts_14:
  store float %sc_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
st_n14:
  %bh_15 = add i32 %half, 30
  %b_15  = add i32 %b_base, %bh_15
  %bok_15 = icmp ult i32 %b_15, %B
  br i1 %bok_15, label %st_15, label %st_n15
st_15:
  %v_15 = extractelement <8 x float> %acc1_g3_3, i32 7
  %sc_15 = fmul float %v_15, %scale
  %b64_15 = zext i32 %b_15 to i64
  %yo_15 = mul i64 %b64_15, %y_stride
  %yi_15 = add i64 %yo_15, %y_col
  %py_15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  br i1 %da, label %sta_15, label %sts_15
sta_15:
  %old_15 = load float, ptr addrspace(1) %py_15, align 4
  %nw_15 = fadd float %old_15, %sc_15
  store float %nw_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
sts_15:
  store float %sc_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
st_n15:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_wmma32_tiled_w32 — 2D M-outer/B-inner Zero-LDS FP16-WMMA32 Q5_K (Arbitrary B!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_wmma32_tiled_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %Mtot  = mul i32 %G, %M_grp
  %B_p31 = add i32 %B, 31
  %n_bt  = lshr i32 %B_p31, 5
  %m_wg  = udiv i32 %gid, %n_bt
  %b_wg  = urem i32 %gid, %n_bt
  %b_base = shl i32 %b_wg, 5
  %wg_m0 = shl i32 %m_wg, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %Mtot
  br i1 %ok_w, label %prep, label %exit

prep:
  %grp     = udiv i32 %m0, %M_grp
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %Mtot, 1
  %row_ok  = icmp ult i32 %row_raw, %Mtot
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %nb      = lshr i32 %K_grp, 8
  %nb64    = zext i32 %nb to i64
  %Kg64    = zext i32 %K_grp to i64
  %G64     = zext i32 %G to i64
  %Mtot64  = zext i32 %Mtot to i64
  %row64   = zext i32 %row to i64
  %grp64   = zext i32 %grp to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_str   = mul i64 %G64, %Kg64
  %x_g_off = mul i64 %grp64, %Kg64
  %x0_boff = mul i64 %b0_64, %x_str
  %x0_off  = add i64 %x0_boff, %x_g_off
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_boff = mul i64 %b1_64, %x_str
  %x1_off  = add i64 %x1_boff, %x_g_off
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %y_stride = add i64 %Mtot64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_g3_3, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32

  %kb64 = shl i64 %bi64, 8
  %px0_blk = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64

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
  %wb_g0_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %wb_g0_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %wb_g0_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %wb_g0_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %wb_g1_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %wb_g1_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %wb_g1_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %wb_g2_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %wb_g2_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %wb_g2_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %wb_g3_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %wb_g3_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %wb_g3_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done
done:
  br i1 %row_ok, label %st_begin, label %exit
st_begin:
  %bh_0 = add i32 %half, 0
  %b_0  = add i32 %b_base, %bh_0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc0_g3_3, i32 0
  %sc_0 = fmul float %v_0, %scale
  %b64_0 = zext i32 %b_0 to i64
  %yo_0 = mul i64 %b64_0, %y_stride
  %yi_0 = add i64 %yo_0, %y_col
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
st_n0:
  %bh_1 = add i32 %half, 2
  %b_1  = add i32 %b_base, %bh_1
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc0_g3_3, i32 1
  %sc_1 = fmul float %v_1, %scale
  %b64_1 = zext i32 %b_1 to i64
  %yo_1 = mul i64 %b64_1, %y_stride
  %yi_1 = add i64 %yo_1, %y_col
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
st_n1:
  %bh_2 = add i32 %half, 4
  %b_2  = add i32 %b_base, %bh_2
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc0_g3_3, i32 2
  %sc_2 = fmul float %v_2, %scale
  %b64_2 = zext i32 %b_2 to i64
  %yo_2 = mul i64 %b64_2, %y_stride
  %yi_2 = add i64 %yo_2, %y_col
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
st_n2:
  %bh_3 = add i32 %half, 6
  %b_3  = add i32 %b_base, %bh_3
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc0_g3_3, i32 3
  %sc_3 = fmul float %v_3, %scale
  %b64_3 = zext i32 %b_3 to i64
  %yo_3 = mul i64 %b64_3, %y_stride
  %yi_3 = add i64 %yo_3, %y_col
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
st_n3:
  %bh_4 = add i32 %half, 8
  %b_4  = add i32 %b_base, %bh_4
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc0_g3_3, i32 4
  %sc_4 = fmul float %v_4, %scale
  %b64_4 = zext i32 %b_4 to i64
  %yo_4 = mul i64 %b64_4, %y_stride
  %yi_4 = add i64 %yo_4, %y_col
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
st_n4:
  %bh_5 = add i32 %half, 10
  %b_5  = add i32 %b_base, %bh_5
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc0_g3_3, i32 5
  %sc_5 = fmul float %v_5, %scale
  %b64_5 = zext i32 %b_5 to i64
  %yo_5 = mul i64 %b64_5, %y_stride
  %yi_5 = add i64 %yo_5, %y_col
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
st_n5:
  %bh_6 = add i32 %half, 12
  %b_6  = add i32 %b_base, %bh_6
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc0_g3_3, i32 6
  %sc_6 = fmul float %v_6, %scale
  %b64_6 = zext i32 %b_6 to i64
  %yo_6 = mul i64 %b64_6, %y_stride
  %yi_6 = add i64 %yo_6, %y_col
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
st_n6:
  %bh_7 = add i32 %half, 14
  %b_7  = add i32 %b_base, %bh_7
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc0_g3_3, i32 7
  %sc_7 = fmul float %v_7, %scale
  %b64_7 = zext i32 %b_7 to i64
  %yo_7 = mul i64 %b64_7, %y_stride
  %yi_7 = add i64 %yo_7, %y_col
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %st_n7
st_n7:
  %bh_8 = add i32 %half, 16
  %b_8  = add i32 %b_base, %bh_8
  %bok_8 = icmp ult i32 %b_8, %B
  br i1 %bok_8, label %st_8, label %st_n8
st_8:
  %v_8 = extractelement <8 x float> %acc1_g3_3, i32 0
  %sc_8 = fmul float %v_8, %scale
  %b64_8 = zext i32 %b_8 to i64
  %yo_8 = mul i64 %b64_8, %y_stride
  %yi_8 = add i64 %yo_8, %y_col
  %py_8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  store float %sc_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
st_n8:
  %bh_9 = add i32 %half, 18
  %b_9  = add i32 %b_base, %bh_9
  %bok_9 = icmp ult i32 %b_9, %B
  br i1 %bok_9, label %st_9, label %st_n9
st_9:
  %v_9 = extractelement <8 x float> %acc1_g3_3, i32 1
  %sc_9 = fmul float %v_9, %scale
  %b64_9 = zext i32 %b_9 to i64
  %yo_9 = mul i64 %b64_9, %y_stride
  %yi_9 = add i64 %yo_9, %y_col
  %py_9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  store float %sc_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
st_n9:
  %bh_10 = add i32 %half, 20
  %b_10  = add i32 %b_base, %bh_10
  %bok_10 = icmp ult i32 %b_10, %B
  br i1 %bok_10, label %st_10, label %st_n10
st_10:
  %v_10 = extractelement <8 x float> %acc1_g3_3, i32 2
  %sc_10 = fmul float %v_10, %scale
  %b64_10 = zext i32 %b_10 to i64
  %yo_10 = mul i64 %b64_10, %y_stride
  %yi_10 = add i64 %yo_10, %y_col
  %py_10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  store float %sc_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
st_n10:
  %bh_11 = add i32 %half, 22
  %b_11  = add i32 %b_base, %bh_11
  %bok_11 = icmp ult i32 %b_11, %B
  br i1 %bok_11, label %st_11, label %st_n11
st_11:
  %v_11 = extractelement <8 x float> %acc1_g3_3, i32 3
  %sc_11 = fmul float %v_11, %scale
  %b64_11 = zext i32 %b_11 to i64
  %yo_11 = mul i64 %b64_11, %y_stride
  %yi_11 = add i64 %yo_11, %y_col
  %py_11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  store float %sc_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
st_n11:
  %bh_12 = add i32 %half, 24
  %b_12  = add i32 %b_base, %bh_12
  %bok_12 = icmp ult i32 %b_12, %B
  br i1 %bok_12, label %st_12, label %st_n12
st_12:
  %v_12 = extractelement <8 x float> %acc1_g3_3, i32 4
  %sc_12 = fmul float %v_12, %scale
  %b64_12 = zext i32 %b_12 to i64
  %yo_12 = mul i64 %b64_12, %y_stride
  %yi_12 = add i64 %yo_12, %y_col
  %py_12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  store float %sc_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
st_n12:
  %bh_13 = add i32 %half, 26
  %b_13  = add i32 %b_base, %bh_13
  %bok_13 = icmp ult i32 %b_13, %B
  br i1 %bok_13, label %st_13, label %st_n13
st_13:
  %v_13 = extractelement <8 x float> %acc1_g3_3, i32 5
  %sc_13 = fmul float %v_13, %scale
  %b64_13 = zext i32 %b_13 to i64
  %yo_13 = mul i64 %b64_13, %y_stride
  %yi_13 = add i64 %yo_13, %y_col
  %py_13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  store float %sc_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
st_n13:
  %bh_14 = add i32 %half, 28
  %b_14  = add i32 %b_base, %bh_14
  %bok_14 = icmp ult i32 %b_14, %B
  br i1 %bok_14, label %st_14, label %st_n14
st_14:
  %v_14 = extractelement <8 x float> %acc1_g3_3, i32 6
  %sc_14 = fmul float %v_14, %scale
  %b64_14 = zext i32 %b_14 to i64
  %yo_14 = mul i64 %b64_14, %y_stride
  %yi_14 = add i64 %yo_14, %y_col
  %py_14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  store float %sc_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
st_n14:
  %bh_15 = add i32 %half, 30
  %b_15  = add i32 %b_base, %bh_15
  %bok_15 = icmp ult i32 %b_15, %B
  br i1 %bok_15, label %st_15, label %st_n15
st_15:
  %v_15 = extractelement <8 x float> %acc1_g3_3, i32 7
  %sc_15 = fmul float %v_15, %scale
  %b64_15 = zext i32 %b_15 to i64
  %yo_15 = mul i64 %b64_15, %y_stride
  %yi_15 = add i64 %yo_15, %y_col
  %py_15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  store float %sc_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
st_n15:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_wmma64_tiled_w32 — 2D M-outer/B-inner Zero-LDS FP16-WMMA64 Q5_K (64 tokens / dequant!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_wmma64_tiled_w32(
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
  %B_p63 = add i32 %B, 63
  %n_bt  = lshr i32 %B_p63, 6
  %m_wg  = udiv i32 %gid, %n_bt
  %b_wg  = urem i32 %gid, %n_bt
  %b_base = shl i32 %b_wg, 6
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
  %b2_raw  = add i32 %b0_raw, 32
  %b2_ok   = icmp ult i32 %b2_raw, %B
  %b2_cl   = select i1 %b2_ok, i32 %b2_raw, i32 %B_m1
  %b3_raw  = add i32 %b0_raw, 48
  %b3_ok   = icmp ult i32 %b3_raw, %B
  %b3_cl   = select i1 %b3_ok, i32 %b3_raw, i32 %B_m1
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %b2_64   = zext i32 %b2_cl to i64
  %b3_64   = zext i32 %b3_cl to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %x2_off  = mul i64 %b2_64, %K64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  %x3_off  = mul i64 %b3_64, %K64
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_off
  %y_stride = add i64 %M64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_g3_3, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_g3_3, %bloop ]
  %acc2 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc2_g3_3, %bloop ]
  %acc3 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc3_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32

  %kb64 = shl i64 %bi64, 8
  %px0_blk = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %px2_blk = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %kb64
  %px3_blk = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %kb64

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
  %wb_g0_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %px2_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 0
  %xa2_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_0)
  %acc2_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc2)
  %px3_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 0
  %xa3_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_0)
  %acc3_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc3)
  %wb_g0_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %px2_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 16
  %xa2_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_1)
  %acc2_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc2_g0_0)
  %px3_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 16
  %xa3_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_1)
  %acc3_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc3_g0_0)
  %wb_g0_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %px2_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 32
  %xa2_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_2)
  %acc2_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc2_g0_1)
  %px3_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 32
  %xa3_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_2)
  %acc3_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc3_g0_1)
  %wb_g0_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %px2_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 48
  %xa2_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_3)
  %acc2_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc2_g0_2)
  %px3_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 48
  %xa3_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_3)
  %acc3_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc3_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %px2_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 64
  %xa2_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_0)
  %acc2_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc2_g0_3)
  %px3_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 64
  %xa3_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_0)
  %acc3_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc3_g0_3)
  %wb_g1_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %px2_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 80
  %xa2_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_1)
  %acc2_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc2_g1_0)
  %px3_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 80
  %xa3_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_1)
  %acc3_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc3_g1_0)
  %wb_g1_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %px2_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 96
  %xa2_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_2)
  %acc2_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc2_g1_1)
  %px3_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 96
  %xa3_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_2)
  %acc3_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc3_g1_1)
  %wb_g1_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %px2_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 112
  %xa2_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_3)
  %acc2_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc2_g1_2)
  %px3_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 112
  %xa3_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_3)
  %acc3_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc3_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %px2_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 128
  %xa2_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_0)
  %acc2_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc2_g1_3)
  %px3_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 128
  %xa3_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_0)
  %acc3_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc3_g1_3)
  %wb_g2_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %px2_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 144
  %xa2_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_1)
  %acc2_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc2_g2_0)
  %px3_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 144
  %xa3_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_1)
  %acc3_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc3_g2_0)
  %wb_g2_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %px2_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 160
  %xa2_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_2)
  %acc2_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc2_g2_1)
  %px3_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 160
  %xa3_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_2)
  %acc3_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc3_g2_1)
  %wb_g2_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %px2_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 176
  %xa2_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_3)
  %acc2_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc2_g2_2)
  %px3_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 176
  %xa3_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_3)
  %acc3_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc3_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %px2_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 192
  %xa2_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_0)
  %acc2_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc2_g2_3)
  %px3_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 192
  %xa3_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_0)
  %acc3_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc3_g2_3)
  %wb_g3_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %px2_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 208
  %xa2_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_1)
  %acc2_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc2_g3_0)
  %px3_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 208
  %xa3_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_1)
  %acc3_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc3_g3_0)
  %wb_g3_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %px2_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 224
  %xa2_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_2)
  %acc2_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc2_g3_1)
  %px3_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 224
  %xa3_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_2)
  %acc3_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc3_g3_1)
  %wb_g3_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
  %px2_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 240
  %xa2_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_3)
  %acc2_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc2_g3_2)
  %px3_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 240
  %xa3_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_3)
  %acc3_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc3_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done
done:
  %da = icmp ne i32 %add_flag, 0
  br i1 %row_ok, label %st_begin, label %exit
st_begin:
  %bh_0 = add i32 %half, 0
  %b_0  = add i32 %b_base, %bh_0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc0_g3_3, i32 0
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
  %bh_1 = add i32 %half, 2
  %b_1  = add i32 %b_base, %bh_1
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc0_g3_3, i32 1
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
  %bh_2 = add i32 %half, 4
  %b_2  = add i32 %b_base, %bh_2
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc0_g3_3, i32 2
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
  %bh_3 = add i32 %half, 6
  %b_3  = add i32 %b_base, %bh_3
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc0_g3_3, i32 3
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
  %bh_4 = add i32 %half, 8
  %b_4  = add i32 %b_base, %bh_4
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc0_g3_3, i32 4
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
  %bh_5 = add i32 %half, 10
  %b_5  = add i32 %b_base, %bh_5
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc0_g3_3, i32 5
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
  %bh_6 = add i32 %half, 12
  %b_6  = add i32 %b_base, %bh_6
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc0_g3_3, i32 6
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
  %bh_7 = add i32 %half, 14
  %b_7  = add i32 %b_base, %bh_7
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc0_g3_3, i32 7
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
  %bh_8 = add i32 %half, 16
  %b_8  = add i32 %b_base, %bh_8
  %bok_8 = icmp ult i32 %b_8, %B
  br i1 %bok_8, label %st_8, label %st_n8
st_8:
  %v_8 = extractelement <8 x float> %acc1_g3_3, i32 0
  %sc_8 = fmul float %v_8, %scale
  %b64_8 = zext i32 %b_8 to i64
  %yo_8 = mul i64 %b64_8, %y_stride
  %yi_8 = add i64 %yo_8, %y_col
  %py_8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  br i1 %da, label %sta_8, label %sts_8
sta_8:
  %old_8 = load float, ptr addrspace(1) %py_8, align 4
  %nw_8 = fadd float %old_8, %sc_8
  store float %nw_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
sts_8:
  store float %sc_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
st_n8:
  %bh_9 = add i32 %half, 18
  %b_9  = add i32 %b_base, %bh_9
  %bok_9 = icmp ult i32 %b_9, %B
  br i1 %bok_9, label %st_9, label %st_n9
st_9:
  %v_9 = extractelement <8 x float> %acc1_g3_3, i32 1
  %sc_9 = fmul float %v_9, %scale
  %b64_9 = zext i32 %b_9 to i64
  %yo_9 = mul i64 %b64_9, %y_stride
  %yi_9 = add i64 %yo_9, %y_col
  %py_9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  br i1 %da, label %sta_9, label %sts_9
sta_9:
  %old_9 = load float, ptr addrspace(1) %py_9, align 4
  %nw_9 = fadd float %old_9, %sc_9
  store float %nw_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
sts_9:
  store float %sc_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
st_n9:
  %bh_10 = add i32 %half, 20
  %b_10  = add i32 %b_base, %bh_10
  %bok_10 = icmp ult i32 %b_10, %B
  br i1 %bok_10, label %st_10, label %st_n10
st_10:
  %v_10 = extractelement <8 x float> %acc1_g3_3, i32 2
  %sc_10 = fmul float %v_10, %scale
  %b64_10 = zext i32 %b_10 to i64
  %yo_10 = mul i64 %b64_10, %y_stride
  %yi_10 = add i64 %yo_10, %y_col
  %py_10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  br i1 %da, label %sta_10, label %sts_10
sta_10:
  %old_10 = load float, ptr addrspace(1) %py_10, align 4
  %nw_10 = fadd float %old_10, %sc_10
  store float %nw_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
sts_10:
  store float %sc_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
st_n10:
  %bh_11 = add i32 %half, 22
  %b_11  = add i32 %b_base, %bh_11
  %bok_11 = icmp ult i32 %b_11, %B
  br i1 %bok_11, label %st_11, label %st_n11
st_11:
  %v_11 = extractelement <8 x float> %acc1_g3_3, i32 3
  %sc_11 = fmul float %v_11, %scale
  %b64_11 = zext i32 %b_11 to i64
  %yo_11 = mul i64 %b64_11, %y_stride
  %yi_11 = add i64 %yo_11, %y_col
  %py_11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  br i1 %da, label %sta_11, label %sts_11
sta_11:
  %old_11 = load float, ptr addrspace(1) %py_11, align 4
  %nw_11 = fadd float %old_11, %sc_11
  store float %nw_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
sts_11:
  store float %sc_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
st_n11:
  %bh_12 = add i32 %half, 24
  %b_12  = add i32 %b_base, %bh_12
  %bok_12 = icmp ult i32 %b_12, %B
  br i1 %bok_12, label %st_12, label %st_n12
st_12:
  %v_12 = extractelement <8 x float> %acc1_g3_3, i32 4
  %sc_12 = fmul float %v_12, %scale
  %b64_12 = zext i32 %b_12 to i64
  %yo_12 = mul i64 %b64_12, %y_stride
  %yi_12 = add i64 %yo_12, %y_col
  %py_12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  br i1 %da, label %sta_12, label %sts_12
sta_12:
  %old_12 = load float, ptr addrspace(1) %py_12, align 4
  %nw_12 = fadd float %old_12, %sc_12
  store float %nw_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
sts_12:
  store float %sc_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
st_n12:
  %bh_13 = add i32 %half, 26
  %b_13  = add i32 %b_base, %bh_13
  %bok_13 = icmp ult i32 %b_13, %B
  br i1 %bok_13, label %st_13, label %st_n13
st_13:
  %v_13 = extractelement <8 x float> %acc1_g3_3, i32 5
  %sc_13 = fmul float %v_13, %scale
  %b64_13 = zext i32 %b_13 to i64
  %yo_13 = mul i64 %b64_13, %y_stride
  %yi_13 = add i64 %yo_13, %y_col
  %py_13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  br i1 %da, label %sta_13, label %sts_13
sta_13:
  %old_13 = load float, ptr addrspace(1) %py_13, align 4
  %nw_13 = fadd float %old_13, %sc_13
  store float %nw_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
sts_13:
  store float %sc_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
st_n13:
  %bh_14 = add i32 %half, 28
  %b_14  = add i32 %b_base, %bh_14
  %bok_14 = icmp ult i32 %b_14, %B
  br i1 %bok_14, label %st_14, label %st_n14
st_14:
  %v_14 = extractelement <8 x float> %acc1_g3_3, i32 6
  %sc_14 = fmul float %v_14, %scale
  %b64_14 = zext i32 %b_14 to i64
  %yo_14 = mul i64 %b64_14, %y_stride
  %yi_14 = add i64 %yo_14, %y_col
  %py_14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  br i1 %da, label %sta_14, label %sts_14
sta_14:
  %old_14 = load float, ptr addrspace(1) %py_14, align 4
  %nw_14 = fadd float %old_14, %sc_14
  store float %nw_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
sts_14:
  store float %sc_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
st_n14:
  %bh_15 = add i32 %half, 30
  %b_15  = add i32 %b_base, %bh_15
  %bok_15 = icmp ult i32 %b_15, %B
  br i1 %bok_15, label %st_15, label %st_n15
st_15:
  %v_15 = extractelement <8 x float> %acc1_g3_3, i32 7
  %sc_15 = fmul float %v_15, %scale
  %b64_15 = zext i32 %b_15 to i64
  %yo_15 = mul i64 %b64_15, %y_stride
  %yi_15 = add i64 %yo_15, %y_col
  %py_15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  br i1 %da, label %sta_15, label %sts_15
sta_15:
  %old_15 = load float, ptr addrspace(1) %py_15, align 4
  %nw_15 = fadd float %old_15, %sc_15
  store float %nw_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
sts_15:
  store float %sc_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
st_n15:
  %bh_16 = add i32 %half, 32
  %b_16  = add i32 %b_base, %bh_16
  %bok_16 = icmp ult i32 %b_16, %B
  br i1 %bok_16, label %st_16, label %st_n16
st_16:
  %v_16 = extractelement <8 x float> %acc2_g3_3, i32 0
  %sc_16 = fmul float %v_16, %scale
  %b64_16 = zext i32 %b_16 to i64
  %yo_16 = mul i64 %b64_16, %y_stride
  %yi_16 = add i64 %yo_16, %y_col
  %py_16 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_16
  br i1 %da, label %sta_16, label %sts_16
sta_16:
  %old_16 = load float, ptr addrspace(1) %py_16, align 4
  %nw_16 = fadd float %old_16, %sc_16
  store float %nw_16, ptr addrspace(1) %py_16, align 4
  br label %st_n16
sts_16:
  store float %sc_16, ptr addrspace(1) %py_16, align 4
  br label %st_n16
st_n16:
  %bh_17 = add i32 %half, 34
  %b_17  = add i32 %b_base, %bh_17
  %bok_17 = icmp ult i32 %b_17, %B
  br i1 %bok_17, label %st_17, label %st_n17
st_17:
  %v_17 = extractelement <8 x float> %acc2_g3_3, i32 1
  %sc_17 = fmul float %v_17, %scale
  %b64_17 = zext i32 %b_17 to i64
  %yo_17 = mul i64 %b64_17, %y_stride
  %yi_17 = add i64 %yo_17, %y_col
  %py_17 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_17
  br i1 %da, label %sta_17, label %sts_17
sta_17:
  %old_17 = load float, ptr addrspace(1) %py_17, align 4
  %nw_17 = fadd float %old_17, %sc_17
  store float %nw_17, ptr addrspace(1) %py_17, align 4
  br label %st_n17
sts_17:
  store float %sc_17, ptr addrspace(1) %py_17, align 4
  br label %st_n17
st_n17:
  %bh_18 = add i32 %half, 36
  %b_18  = add i32 %b_base, %bh_18
  %bok_18 = icmp ult i32 %b_18, %B
  br i1 %bok_18, label %st_18, label %st_n18
st_18:
  %v_18 = extractelement <8 x float> %acc2_g3_3, i32 2
  %sc_18 = fmul float %v_18, %scale
  %b64_18 = zext i32 %b_18 to i64
  %yo_18 = mul i64 %b64_18, %y_stride
  %yi_18 = add i64 %yo_18, %y_col
  %py_18 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_18
  br i1 %da, label %sta_18, label %sts_18
sta_18:
  %old_18 = load float, ptr addrspace(1) %py_18, align 4
  %nw_18 = fadd float %old_18, %sc_18
  store float %nw_18, ptr addrspace(1) %py_18, align 4
  br label %st_n18
sts_18:
  store float %sc_18, ptr addrspace(1) %py_18, align 4
  br label %st_n18
st_n18:
  %bh_19 = add i32 %half, 38
  %b_19  = add i32 %b_base, %bh_19
  %bok_19 = icmp ult i32 %b_19, %B
  br i1 %bok_19, label %st_19, label %st_n19
st_19:
  %v_19 = extractelement <8 x float> %acc2_g3_3, i32 3
  %sc_19 = fmul float %v_19, %scale
  %b64_19 = zext i32 %b_19 to i64
  %yo_19 = mul i64 %b64_19, %y_stride
  %yi_19 = add i64 %yo_19, %y_col
  %py_19 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_19
  br i1 %da, label %sta_19, label %sts_19
sta_19:
  %old_19 = load float, ptr addrspace(1) %py_19, align 4
  %nw_19 = fadd float %old_19, %sc_19
  store float %nw_19, ptr addrspace(1) %py_19, align 4
  br label %st_n19
sts_19:
  store float %sc_19, ptr addrspace(1) %py_19, align 4
  br label %st_n19
st_n19:
  %bh_20 = add i32 %half, 40
  %b_20  = add i32 %b_base, %bh_20
  %bok_20 = icmp ult i32 %b_20, %B
  br i1 %bok_20, label %st_20, label %st_n20
st_20:
  %v_20 = extractelement <8 x float> %acc2_g3_3, i32 4
  %sc_20 = fmul float %v_20, %scale
  %b64_20 = zext i32 %b_20 to i64
  %yo_20 = mul i64 %b64_20, %y_stride
  %yi_20 = add i64 %yo_20, %y_col
  %py_20 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_20
  br i1 %da, label %sta_20, label %sts_20
sta_20:
  %old_20 = load float, ptr addrspace(1) %py_20, align 4
  %nw_20 = fadd float %old_20, %sc_20
  store float %nw_20, ptr addrspace(1) %py_20, align 4
  br label %st_n20
sts_20:
  store float %sc_20, ptr addrspace(1) %py_20, align 4
  br label %st_n20
st_n20:
  %bh_21 = add i32 %half, 42
  %b_21  = add i32 %b_base, %bh_21
  %bok_21 = icmp ult i32 %b_21, %B
  br i1 %bok_21, label %st_21, label %st_n21
st_21:
  %v_21 = extractelement <8 x float> %acc2_g3_3, i32 5
  %sc_21 = fmul float %v_21, %scale
  %b64_21 = zext i32 %b_21 to i64
  %yo_21 = mul i64 %b64_21, %y_stride
  %yi_21 = add i64 %yo_21, %y_col
  %py_21 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_21
  br i1 %da, label %sta_21, label %sts_21
sta_21:
  %old_21 = load float, ptr addrspace(1) %py_21, align 4
  %nw_21 = fadd float %old_21, %sc_21
  store float %nw_21, ptr addrspace(1) %py_21, align 4
  br label %st_n21
sts_21:
  store float %sc_21, ptr addrspace(1) %py_21, align 4
  br label %st_n21
st_n21:
  %bh_22 = add i32 %half, 44
  %b_22  = add i32 %b_base, %bh_22
  %bok_22 = icmp ult i32 %b_22, %B
  br i1 %bok_22, label %st_22, label %st_n22
st_22:
  %v_22 = extractelement <8 x float> %acc2_g3_3, i32 6
  %sc_22 = fmul float %v_22, %scale
  %b64_22 = zext i32 %b_22 to i64
  %yo_22 = mul i64 %b64_22, %y_stride
  %yi_22 = add i64 %yo_22, %y_col
  %py_22 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_22
  br i1 %da, label %sta_22, label %sts_22
sta_22:
  %old_22 = load float, ptr addrspace(1) %py_22, align 4
  %nw_22 = fadd float %old_22, %sc_22
  store float %nw_22, ptr addrspace(1) %py_22, align 4
  br label %st_n22
sts_22:
  store float %sc_22, ptr addrspace(1) %py_22, align 4
  br label %st_n22
st_n22:
  %bh_23 = add i32 %half, 46
  %b_23  = add i32 %b_base, %bh_23
  %bok_23 = icmp ult i32 %b_23, %B
  br i1 %bok_23, label %st_23, label %st_n23
st_23:
  %v_23 = extractelement <8 x float> %acc2_g3_3, i32 7
  %sc_23 = fmul float %v_23, %scale
  %b64_23 = zext i32 %b_23 to i64
  %yo_23 = mul i64 %b64_23, %y_stride
  %yi_23 = add i64 %yo_23, %y_col
  %py_23 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_23
  br i1 %da, label %sta_23, label %sts_23
sta_23:
  %old_23 = load float, ptr addrspace(1) %py_23, align 4
  %nw_23 = fadd float %old_23, %sc_23
  store float %nw_23, ptr addrspace(1) %py_23, align 4
  br label %st_n23
sts_23:
  store float %sc_23, ptr addrspace(1) %py_23, align 4
  br label %st_n23
st_n23:
  %bh_24 = add i32 %half, 48
  %b_24  = add i32 %b_base, %bh_24
  %bok_24 = icmp ult i32 %b_24, %B
  br i1 %bok_24, label %st_24, label %st_n24
st_24:
  %v_24 = extractelement <8 x float> %acc3_g3_3, i32 0
  %sc_24 = fmul float %v_24, %scale
  %b64_24 = zext i32 %b_24 to i64
  %yo_24 = mul i64 %b64_24, %y_stride
  %yi_24 = add i64 %yo_24, %y_col
  %py_24 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_24
  br i1 %da, label %sta_24, label %sts_24
sta_24:
  %old_24 = load float, ptr addrspace(1) %py_24, align 4
  %nw_24 = fadd float %old_24, %sc_24
  store float %nw_24, ptr addrspace(1) %py_24, align 4
  br label %st_n24
sts_24:
  store float %sc_24, ptr addrspace(1) %py_24, align 4
  br label %st_n24
st_n24:
  %bh_25 = add i32 %half, 50
  %b_25  = add i32 %b_base, %bh_25
  %bok_25 = icmp ult i32 %b_25, %B
  br i1 %bok_25, label %st_25, label %st_n25
st_25:
  %v_25 = extractelement <8 x float> %acc3_g3_3, i32 1
  %sc_25 = fmul float %v_25, %scale
  %b64_25 = zext i32 %b_25 to i64
  %yo_25 = mul i64 %b64_25, %y_stride
  %yi_25 = add i64 %yo_25, %y_col
  %py_25 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_25
  br i1 %da, label %sta_25, label %sts_25
sta_25:
  %old_25 = load float, ptr addrspace(1) %py_25, align 4
  %nw_25 = fadd float %old_25, %sc_25
  store float %nw_25, ptr addrspace(1) %py_25, align 4
  br label %st_n25
sts_25:
  store float %sc_25, ptr addrspace(1) %py_25, align 4
  br label %st_n25
st_n25:
  %bh_26 = add i32 %half, 52
  %b_26  = add i32 %b_base, %bh_26
  %bok_26 = icmp ult i32 %b_26, %B
  br i1 %bok_26, label %st_26, label %st_n26
st_26:
  %v_26 = extractelement <8 x float> %acc3_g3_3, i32 2
  %sc_26 = fmul float %v_26, %scale
  %b64_26 = zext i32 %b_26 to i64
  %yo_26 = mul i64 %b64_26, %y_stride
  %yi_26 = add i64 %yo_26, %y_col
  %py_26 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_26
  br i1 %da, label %sta_26, label %sts_26
sta_26:
  %old_26 = load float, ptr addrspace(1) %py_26, align 4
  %nw_26 = fadd float %old_26, %sc_26
  store float %nw_26, ptr addrspace(1) %py_26, align 4
  br label %st_n26
sts_26:
  store float %sc_26, ptr addrspace(1) %py_26, align 4
  br label %st_n26
st_n26:
  %bh_27 = add i32 %half, 54
  %b_27  = add i32 %b_base, %bh_27
  %bok_27 = icmp ult i32 %b_27, %B
  br i1 %bok_27, label %st_27, label %st_n27
st_27:
  %v_27 = extractelement <8 x float> %acc3_g3_3, i32 3
  %sc_27 = fmul float %v_27, %scale
  %b64_27 = zext i32 %b_27 to i64
  %yo_27 = mul i64 %b64_27, %y_stride
  %yi_27 = add i64 %yo_27, %y_col
  %py_27 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_27
  br i1 %da, label %sta_27, label %sts_27
sta_27:
  %old_27 = load float, ptr addrspace(1) %py_27, align 4
  %nw_27 = fadd float %old_27, %sc_27
  store float %nw_27, ptr addrspace(1) %py_27, align 4
  br label %st_n27
sts_27:
  store float %sc_27, ptr addrspace(1) %py_27, align 4
  br label %st_n27
st_n27:
  %bh_28 = add i32 %half, 56
  %b_28  = add i32 %b_base, %bh_28
  %bok_28 = icmp ult i32 %b_28, %B
  br i1 %bok_28, label %st_28, label %st_n28
st_28:
  %v_28 = extractelement <8 x float> %acc3_g3_3, i32 4
  %sc_28 = fmul float %v_28, %scale
  %b64_28 = zext i32 %b_28 to i64
  %yo_28 = mul i64 %b64_28, %y_stride
  %yi_28 = add i64 %yo_28, %y_col
  %py_28 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_28
  br i1 %da, label %sta_28, label %sts_28
sta_28:
  %old_28 = load float, ptr addrspace(1) %py_28, align 4
  %nw_28 = fadd float %old_28, %sc_28
  store float %nw_28, ptr addrspace(1) %py_28, align 4
  br label %st_n28
sts_28:
  store float %sc_28, ptr addrspace(1) %py_28, align 4
  br label %st_n28
st_n28:
  %bh_29 = add i32 %half, 58
  %b_29  = add i32 %b_base, %bh_29
  %bok_29 = icmp ult i32 %b_29, %B
  br i1 %bok_29, label %st_29, label %st_n29
st_29:
  %v_29 = extractelement <8 x float> %acc3_g3_3, i32 5
  %sc_29 = fmul float %v_29, %scale
  %b64_29 = zext i32 %b_29 to i64
  %yo_29 = mul i64 %b64_29, %y_stride
  %yi_29 = add i64 %yo_29, %y_col
  %py_29 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_29
  br i1 %da, label %sta_29, label %sts_29
sta_29:
  %old_29 = load float, ptr addrspace(1) %py_29, align 4
  %nw_29 = fadd float %old_29, %sc_29
  store float %nw_29, ptr addrspace(1) %py_29, align 4
  br label %st_n29
sts_29:
  store float %sc_29, ptr addrspace(1) %py_29, align 4
  br label %st_n29
st_n29:
  %bh_30 = add i32 %half, 60
  %b_30  = add i32 %b_base, %bh_30
  %bok_30 = icmp ult i32 %b_30, %B
  br i1 %bok_30, label %st_30, label %st_n30
st_30:
  %v_30 = extractelement <8 x float> %acc3_g3_3, i32 6
  %sc_30 = fmul float %v_30, %scale
  %b64_30 = zext i32 %b_30 to i64
  %yo_30 = mul i64 %b64_30, %y_stride
  %yi_30 = add i64 %yo_30, %y_col
  %py_30 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_30
  br i1 %da, label %sta_30, label %sts_30
sta_30:
  %old_30 = load float, ptr addrspace(1) %py_30, align 4
  %nw_30 = fadd float %old_30, %sc_30
  store float %nw_30, ptr addrspace(1) %py_30, align 4
  br label %st_n30
sts_30:
  store float %sc_30, ptr addrspace(1) %py_30, align 4
  br label %st_n30
st_n30:
  %bh_31 = add i32 %half, 62
  %b_31  = add i32 %b_base, %bh_31
  %bok_31 = icmp ult i32 %b_31, %B
  br i1 %bok_31, label %st_31, label %st_n31
st_31:
  %v_31 = extractelement <8 x float> %acc3_g3_3, i32 7
  %sc_31 = fmul float %v_31, %scale
  %b64_31 = zext i32 %b_31 to i64
  %yo_31 = mul i64 %b64_31, %y_stride
  %yi_31 = add i64 %yo_31, %y_col
  %py_31 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_31
  br i1 %da, label %sta_31, label %sts_31
sta_31:
  %old_31 = load float, ptr addrspace(1) %py_31, align 4
  %nw_31 = fadd float %old_31, %sc_31
  store float %nw_31, ptr addrspace(1) %py_31, align 4
  br label %st_n31
sts_31:
  store float %sc_31, ptr addrspace(1) %py_31, align 4
  br label %st_n31
st_n31:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_wmma64_tiled_w32 — 2D M-outer/B-inner Zero-LDS FP16-WMMA64 Q5_K (64 tokens / dequant!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_wmma64_tiled_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid   = call i32 @llvm.amdgcn.workitem.id.x()
  %gid   = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave  = lshr i32 %tid, 5
  %lane  = and i32 %tid, 31
  %l16   = and i32 %lane, 15
  %half  = lshr i32 %lane, 4
  %Mtot  = mul i32 %G, %M_grp
  %B_p63 = add i32 %B, 63
  %n_bt  = lshr i32 %B_p63, 6
  %m_wg  = udiv i32 %gid, %n_bt
  %b_wg  = urem i32 %gid, %n_bt
  %b_base = shl i32 %b_wg, 6
  %wg_m0 = shl i32 %m_wg, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %Mtot
  br i1 %ok_w, label %prep, label %exit

prep:
  %grp     = udiv i32 %m0, %M_grp
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %Mtot, 1
  %row_ok  = icmp ult i32 %row_raw, %Mtot
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_raw  = add i32 %b_base, %l16
  %b0_ok   = icmp ult i32 %b0_raw, %B
  %b0_cl   = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b1_raw  = add i32 %b0_raw, 16
  %b1_ok   = icmp ult i32 %b1_raw, %B
  %b1_cl   = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b2_raw  = add i32 %b0_raw, 32
  %b2_ok   = icmp ult i32 %b2_raw, %B
  %b2_cl   = select i1 %b2_ok, i32 %b2_raw, i32 %B_m1
  %b3_raw  = add i32 %b0_raw, 48
  %b3_ok   = icmp ult i32 %b3_raw, %B
  %b3_cl   = select i1 %b3_ok, i32 %b3_raw, i32 %B_m1
  %nb      = lshr i32 %K_grp, 8
  %nb64    = zext i32 %nb to i64
  %Kg64    = zext i32 %K_grp to i64
  %G64     = zext i32 %G to i64
  %Mtot64  = zext i32 %Mtot to i64
  %row64   = zext i32 %row to i64
  %grp64   = zext i32 %grp to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %b2_64   = zext i32 %b2_cl to i64
  %b3_64   = zext i32 %b3_cl to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_str   = mul i64 %G64, %Kg64
  %x_g_off = mul i64 %grp64, %Kg64
  %x0_boff = mul i64 %b0_64, %x_str
  %x0_off  = add i64 %x0_boff, %x_g_off
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_boff = mul i64 %b1_64, %x_str
  %x1_off  = add i64 %x1_boff, %x_g_off
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %x2_boff = mul i64 %b2_64, %x_str
  %x2_off  = add i64 %x2_boff, %x_g_off
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  %x3_boff = mul i64 %b3_64, %x_str
  %x3_off  = add i64 %x3_boff, %x_g_off
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_off
  %y_stride = add i64 %Mtot64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_g3_3, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_g3_3, %bloop ]
  %acc2 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc2_g3_3, %bloop ]
  %acc3 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc3_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff

  %d    = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %dmin = call float @w8_load_f16(ptr addrspace(1) %pdm)
  %psc0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 4
  %psc1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 8
  %psc2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 12
  %sw0  = load i32, ptr addrspace(1) %psc0, align 4
  %sw1  = load i32, ptr addrspace(1) %psc1, align 4
  %sw2  = load i32, ptr addrspace(1) %psc2, align 4
  %pqh0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32

  %kb64 = shl i64 %bi64, 8
  %px0_blk = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %px2_blk = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %kb64
  %px3_blk = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %kb64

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
  %wb_g0_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %px2_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 0
  %xa2_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_0)
  %acc2_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc2)
  %px3_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 0
  %xa3_g0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_0)
  %acc3_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc3)
  %wb_g0_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %px2_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 16
  %xa2_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_1)
  %acc2_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc2_g0_0)
  %px3_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 16
  %xa3_g0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_1)
  %acc3_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc3_g0_0)
  %wb_g0_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %px2_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 32
  %xa2_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_2)
  %acc2_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc2_g0_1)
  %px3_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 32
  %xa3_g0_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_2)
  %acc3_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc3_g0_1)
  %wb_g0_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %px2_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 48
  %xa2_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g0_3)
  %acc2_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc2_g0_2)
  %px3_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 48
  %xa3_g0_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g0_3)
  %acc3_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc3_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %px2_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 64
  %xa2_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_0)
  %acc2_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc2_g0_3)
  %px3_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 64
  %xa3_g1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_0)
  %acc3_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc3_g0_3)
  %wb_g1_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %px2_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 80
  %xa2_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_1)
  %acc2_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc2_g1_0)
  %px3_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 80
  %xa3_g1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_1)
  %acc3_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc3_g1_0)
  %wb_g1_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %px2_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 96
  %xa2_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_2)
  %acc2_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc2_g1_1)
  %px3_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 96
  %xa3_g1_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_2)
  %acc3_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc3_g1_1)
  %wb_g1_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %px2_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 112
  %xa2_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g1_3)
  %acc2_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc2_g1_2)
  %px3_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 112
  %xa3_g1_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g1_3)
  %acc3_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc3_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %px2_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 128
  %xa2_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_0)
  %acc2_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc2_g1_3)
  %px3_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 128
  %xa3_g2_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_0)
  %acc3_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc3_g1_3)
  %wb_g2_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %px2_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 144
  %xa2_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_1)
  %acc2_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc2_g2_0)
  %px3_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 144
  %xa3_g2_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_1)
  %acc3_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc3_g2_0)
  %wb_g2_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %px2_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 160
  %xa2_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_2)
  %acc2_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc2_g2_1)
  %px3_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 160
  %xa3_g2_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_2)
  %acc3_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc3_g2_1)
  %wb_g2_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %px2_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 176
  %xa2_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g2_3)
  %acc2_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc2_g2_2)
  %px3_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 176
  %xa3_g2_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g2_3)
  %acc3_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc3_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %px2_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 192
  %xa2_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_0)
  %acc2_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc2_g2_3)
  %px3_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 192
  %xa3_g3_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_0)
  %acc3_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc3_g2_3)
  %wb_g3_1  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %px2_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 208
  %xa2_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_1)
  %acc2_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc2_g3_0)
  %px3_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 208
  %xa3_g3_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_1)
  %acc3_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc3_g3_0)
  %wb_g3_2  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %px2_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 224
  %xa2_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_2)
  %acc2_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc2_g3_1)
  %px3_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 224
  %xa3_g3_2 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_2)
  %acc3_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc3_g3_1)
  %wb_g3_3  = call <16 x half> @w8_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
  %px2_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px2_blk, i64 240
  %xa2_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px2_g3_3)
  %acc2_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc2_g3_2)
  %px3_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px3_blk, i64 240
  %xa3_g3_3 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px3_g3_3)
  %acc3_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc3_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done
done:
  br i1 %row_ok, label %st_begin, label %exit
st_begin:
  %bh_0 = add i32 %half, 0
  %b_0  = add i32 %b_base, %bh_0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc0_g3_3, i32 0
  %sc_0 = fmul float %v_0, %scale
  %b64_0 = zext i32 %b_0 to i64
  %yo_0 = mul i64 %b64_0, %y_stride
  %yi_0 = add i64 %yo_0, %y_col
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
st_n0:
  %bh_1 = add i32 %half, 2
  %b_1  = add i32 %b_base, %bh_1
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc0_g3_3, i32 1
  %sc_1 = fmul float %v_1, %scale
  %b64_1 = zext i32 %b_1 to i64
  %yo_1 = mul i64 %b64_1, %y_stride
  %yi_1 = add i64 %yo_1, %y_col
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
st_n1:
  %bh_2 = add i32 %half, 4
  %b_2  = add i32 %b_base, %bh_2
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc0_g3_3, i32 2
  %sc_2 = fmul float %v_2, %scale
  %b64_2 = zext i32 %b_2 to i64
  %yo_2 = mul i64 %b64_2, %y_stride
  %yi_2 = add i64 %yo_2, %y_col
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
st_n2:
  %bh_3 = add i32 %half, 6
  %b_3  = add i32 %b_base, %bh_3
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc0_g3_3, i32 3
  %sc_3 = fmul float %v_3, %scale
  %b64_3 = zext i32 %b_3 to i64
  %yo_3 = mul i64 %b64_3, %y_stride
  %yi_3 = add i64 %yo_3, %y_col
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
st_n3:
  %bh_4 = add i32 %half, 8
  %b_4  = add i32 %b_base, %bh_4
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc0_g3_3, i32 4
  %sc_4 = fmul float %v_4, %scale
  %b64_4 = zext i32 %b_4 to i64
  %yo_4 = mul i64 %b64_4, %y_stride
  %yi_4 = add i64 %yo_4, %y_col
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
st_n4:
  %bh_5 = add i32 %half, 10
  %b_5  = add i32 %b_base, %bh_5
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc0_g3_3, i32 5
  %sc_5 = fmul float %v_5, %scale
  %b64_5 = zext i32 %b_5 to i64
  %yo_5 = mul i64 %b64_5, %y_stride
  %yi_5 = add i64 %yo_5, %y_col
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
st_n5:
  %bh_6 = add i32 %half, 12
  %b_6  = add i32 %b_base, %bh_6
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc0_g3_3, i32 6
  %sc_6 = fmul float %v_6, %scale
  %b64_6 = zext i32 %b_6 to i64
  %yo_6 = mul i64 %b64_6, %y_stride
  %yi_6 = add i64 %yo_6, %y_col
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
st_n6:
  %bh_7 = add i32 %half, 14
  %b_7  = add i32 %b_base, %bh_7
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc0_g3_3, i32 7
  %sc_7 = fmul float %v_7, %scale
  %b64_7 = zext i32 %b_7 to i64
  %yo_7 = mul i64 %b64_7, %y_stride
  %yi_7 = add i64 %yo_7, %y_col
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %st_n7
st_n7:
  %bh_8 = add i32 %half, 16
  %b_8  = add i32 %b_base, %bh_8
  %bok_8 = icmp ult i32 %b_8, %B
  br i1 %bok_8, label %st_8, label %st_n8
st_8:
  %v_8 = extractelement <8 x float> %acc1_g3_3, i32 0
  %sc_8 = fmul float %v_8, %scale
  %b64_8 = zext i32 %b_8 to i64
  %yo_8 = mul i64 %b64_8, %y_stride
  %yi_8 = add i64 %yo_8, %y_col
  %py_8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  store float %sc_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
st_n8:
  %bh_9 = add i32 %half, 18
  %b_9  = add i32 %b_base, %bh_9
  %bok_9 = icmp ult i32 %b_9, %B
  br i1 %bok_9, label %st_9, label %st_n9
st_9:
  %v_9 = extractelement <8 x float> %acc1_g3_3, i32 1
  %sc_9 = fmul float %v_9, %scale
  %b64_9 = zext i32 %b_9 to i64
  %yo_9 = mul i64 %b64_9, %y_stride
  %yi_9 = add i64 %yo_9, %y_col
  %py_9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  store float %sc_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
st_n9:
  %bh_10 = add i32 %half, 20
  %b_10  = add i32 %b_base, %bh_10
  %bok_10 = icmp ult i32 %b_10, %B
  br i1 %bok_10, label %st_10, label %st_n10
st_10:
  %v_10 = extractelement <8 x float> %acc1_g3_3, i32 2
  %sc_10 = fmul float %v_10, %scale
  %b64_10 = zext i32 %b_10 to i64
  %yo_10 = mul i64 %b64_10, %y_stride
  %yi_10 = add i64 %yo_10, %y_col
  %py_10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  store float %sc_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
st_n10:
  %bh_11 = add i32 %half, 22
  %b_11  = add i32 %b_base, %bh_11
  %bok_11 = icmp ult i32 %b_11, %B
  br i1 %bok_11, label %st_11, label %st_n11
st_11:
  %v_11 = extractelement <8 x float> %acc1_g3_3, i32 3
  %sc_11 = fmul float %v_11, %scale
  %b64_11 = zext i32 %b_11 to i64
  %yo_11 = mul i64 %b64_11, %y_stride
  %yi_11 = add i64 %yo_11, %y_col
  %py_11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  store float %sc_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
st_n11:
  %bh_12 = add i32 %half, 24
  %b_12  = add i32 %b_base, %bh_12
  %bok_12 = icmp ult i32 %b_12, %B
  br i1 %bok_12, label %st_12, label %st_n12
st_12:
  %v_12 = extractelement <8 x float> %acc1_g3_3, i32 4
  %sc_12 = fmul float %v_12, %scale
  %b64_12 = zext i32 %b_12 to i64
  %yo_12 = mul i64 %b64_12, %y_stride
  %yi_12 = add i64 %yo_12, %y_col
  %py_12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  store float %sc_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
st_n12:
  %bh_13 = add i32 %half, 26
  %b_13  = add i32 %b_base, %bh_13
  %bok_13 = icmp ult i32 %b_13, %B
  br i1 %bok_13, label %st_13, label %st_n13
st_13:
  %v_13 = extractelement <8 x float> %acc1_g3_3, i32 5
  %sc_13 = fmul float %v_13, %scale
  %b64_13 = zext i32 %b_13 to i64
  %yo_13 = mul i64 %b64_13, %y_stride
  %yi_13 = add i64 %yo_13, %y_col
  %py_13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  store float %sc_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
st_n13:
  %bh_14 = add i32 %half, 28
  %b_14  = add i32 %b_base, %bh_14
  %bok_14 = icmp ult i32 %b_14, %B
  br i1 %bok_14, label %st_14, label %st_n14
st_14:
  %v_14 = extractelement <8 x float> %acc1_g3_3, i32 6
  %sc_14 = fmul float %v_14, %scale
  %b64_14 = zext i32 %b_14 to i64
  %yo_14 = mul i64 %b64_14, %y_stride
  %yi_14 = add i64 %yo_14, %y_col
  %py_14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  store float %sc_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
st_n14:
  %bh_15 = add i32 %half, 30
  %b_15  = add i32 %b_base, %bh_15
  %bok_15 = icmp ult i32 %b_15, %B
  br i1 %bok_15, label %st_15, label %st_n15
st_15:
  %v_15 = extractelement <8 x float> %acc1_g3_3, i32 7
  %sc_15 = fmul float %v_15, %scale
  %b64_15 = zext i32 %b_15 to i64
  %yo_15 = mul i64 %b64_15, %y_stride
  %yi_15 = add i64 %yo_15, %y_col
  %py_15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  store float %sc_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
st_n15:
  %bh_16 = add i32 %half, 32
  %b_16  = add i32 %b_base, %bh_16
  %bok_16 = icmp ult i32 %b_16, %B
  br i1 %bok_16, label %st_16, label %st_n16
st_16:
  %v_16 = extractelement <8 x float> %acc2_g3_3, i32 0
  %sc_16 = fmul float %v_16, %scale
  %b64_16 = zext i32 %b_16 to i64
  %yo_16 = mul i64 %b64_16, %y_stride
  %yi_16 = add i64 %yo_16, %y_col
  %py_16 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_16
  store float %sc_16, ptr addrspace(1) %py_16, align 4
  br label %st_n16
st_n16:
  %bh_17 = add i32 %half, 34
  %b_17  = add i32 %b_base, %bh_17
  %bok_17 = icmp ult i32 %b_17, %B
  br i1 %bok_17, label %st_17, label %st_n17
st_17:
  %v_17 = extractelement <8 x float> %acc2_g3_3, i32 1
  %sc_17 = fmul float %v_17, %scale
  %b64_17 = zext i32 %b_17 to i64
  %yo_17 = mul i64 %b64_17, %y_stride
  %yi_17 = add i64 %yo_17, %y_col
  %py_17 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_17
  store float %sc_17, ptr addrspace(1) %py_17, align 4
  br label %st_n17
st_n17:
  %bh_18 = add i32 %half, 36
  %b_18  = add i32 %b_base, %bh_18
  %bok_18 = icmp ult i32 %b_18, %B
  br i1 %bok_18, label %st_18, label %st_n18
st_18:
  %v_18 = extractelement <8 x float> %acc2_g3_3, i32 2
  %sc_18 = fmul float %v_18, %scale
  %b64_18 = zext i32 %b_18 to i64
  %yo_18 = mul i64 %b64_18, %y_stride
  %yi_18 = add i64 %yo_18, %y_col
  %py_18 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_18
  store float %sc_18, ptr addrspace(1) %py_18, align 4
  br label %st_n18
st_n18:
  %bh_19 = add i32 %half, 38
  %b_19  = add i32 %b_base, %bh_19
  %bok_19 = icmp ult i32 %b_19, %B
  br i1 %bok_19, label %st_19, label %st_n19
st_19:
  %v_19 = extractelement <8 x float> %acc2_g3_3, i32 3
  %sc_19 = fmul float %v_19, %scale
  %b64_19 = zext i32 %b_19 to i64
  %yo_19 = mul i64 %b64_19, %y_stride
  %yi_19 = add i64 %yo_19, %y_col
  %py_19 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_19
  store float %sc_19, ptr addrspace(1) %py_19, align 4
  br label %st_n19
st_n19:
  %bh_20 = add i32 %half, 40
  %b_20  = add i32 %b_base, %bh_20
  %bok_20 = icmp ult i32 %b_20, %B
  br i1 %bok_20, label %st_20, label %st_n20
st_20:
  %v_20 = extractelement <8 x float> %acc2_g3_3, i32 4
  %sc_20 = fmul float %v_20, %scale
  %b64_20 = zext i32 %b_20 to i64
  %yo_20 = mul i64 %b64_20, %y_stride
  %yi_20 = add i64 %yo_20, %y_col
  %py_20 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_20
  store float %sc_20, ptr addrspace(1) %py_20, align 4
  br label %st_n20
st_n20:
  %bh_21 = add i32 %half, 42
  %b_21  = add i32 %b_base, %bh_21
  %bok_21 = icmp ult i32 %b_21, %B
  br i1 %bok_21, label %st_21, label %st_n21
st_21:
  %v_21 = extractelement <8 x float> %acc2_g3_3, i32 5
  %sc_21 = fmul float %v_21, %scale
  %b64_21 = zext i32 %b_21 to i64
  %yo_21 = mul i64 %b64_21, %y_stride
  %yi_21 = add i64 %yo_21, %y_col
  %py_21 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_21
  store float %sc_21, ptr addrspace(1) %py_21, align 4
  br label %st_n21
st_n21:
  %bh_22 = add i32 %half, 44
  %b_22  = add i32 %b_base, %bh_22
  %bok_22 = icmp ult i32 %b_22, %B
  br i1 %bok_22, label %st_22, label %st_n22
st_22:
  %v_22 = extractelement <8 x float> %acc2_g3_3, i32 6
  %sc_22 = fmul float %v_22, %scale
  %b64_22 = zext i32 %b_22 to i64
  %yo_22 = mul i64 %b64_22, %y_stride
  %yi_22 = add i64 %yo_22, %y_col
  %py_22 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_22
  store float %sc_22, ptr addrspace(1) %py_22, align 4
  br label %st_n22
st_n22:
  %bh_23 = add i32 %half, 46
  %b_23  = add i32 %b_base, %bh_23
  %bok_23 = icmp ult i32 %b_23, %B
  br i1 %bok_23, label %st_23, label %st_n23
st_23:
  %v_23 = extractelement <8 x float> %acc2_g3_3, i32 7
  %sc_23 = fmul float %v_23, %scale
  %b64_23 = zext i32 %b_23 to i64
  %yo_23 = mul i64 %b64_23, %y_stride
  %yi_23 = add i64 %yo_23, %y_col
  %py_23 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_23
  store float %sc_23, ptr addrspace(1) %py_23, align 4
  br label %st_n23
st_n23:
  %bh_24 = add i32 %half, 48
  %b_24  = add i32 %b_base, %bh_24
  %bok_24 = icmp ult i32 %b_24, %B
  br i1 %bok_24, label %st_24, label %st_n24
st_24:
  %v_24 = extractelement <8 x float> %acc3_g3_3, i32 0
  %sc_24 = fmul float %v_24, %scale
  %b64_24 = zext i32 %b_24 to i64
  %yo_24 = mul i64 %b64_24, %y_stride
  %yi_24 = add i64 %yo_24, %y_col
  %py_24 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_24
  store float %sc_24, ptr addrspace(1) %py_24, align 4
  br label %st_n24
st_n24:
  %bh_25 = add i32 %half, 50
  %b_25  = add i32 %b_base, %bh_25
  %bok_25 = icmp ult i32 %b_25, %B
  br i1 %bok_25, label %st_25, label %st_n25
st_25:
  %v_25 = extractelement <8 x float> %acc3_g3_3, i32 1
  %sc_25 = fmul float %v_25, %scale
  %b64_25 = zext i32 %b_25 to i64
  %yo_25 = mul i64 %b64_25, %y_stride
  %yi_25 = add i64 %yo_25, %y_col
  %py_25 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_25
  store float %sc_25, ptr addrspace(1) %py_25, align 4
  br label %st_n25
st_n25:
  %bh_26 = add i32 %half, 52
  %b_26  = add i32 %b_base, %bh_26
  %bok_26 = icmp ult i32 %b_26, %B
  br i1 %bok_26, label %st_26, label %st_n26
st_26:
  %v_26 = extractelement <8 x float> %acc3_g3_3, i32 2
  %sc_26 = fmul float %v_26, %scale
  %b64_26 = zext i32 %b_26 to i64
  %yo_26 = mul i64 %b64_26, %y_stride
  %yi_26 = add i64 %yo_26, %y_col
  %py_26 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_26
  store float %sc_26, ptr addrspace(1) %py_26, align 4
  br label %st_n26
st_n26:
  %bh_27 = add i32 %half, 54
  %b_27  = add i32 %b_base, %bh_27
  %bok_27 = icmp ult i32 %b_27, %B
  br i1 %bok_27, label %st_27, label %st_n27
st_27:
  %v_27 = extractelement <8 x float> %acc3_g3_3, i32 3
  %sc_27 = fmul float %v_27, %scale
  %b64_27 = zext i32 %b_27 to i64
  %yo_27 = mul i64 %b64_27, %y_stride
  %yi_27 = add i64 %yo_27, %y_col
  %py_27 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_27
  store float %sc_27, ptr addrspace(1) %py_27, align 4
  br label %st_n27
st_n27:
  %bh_28 = add i32 %half, 56
  %b_28  = add i32 %b_base, %bh_28
  %bok_28 = icmp ult i32 %b_28, %B
  br i1 %bok_28, label %st_28, label %st_n28
st_28:
  %v_28 = extractelement <8 x float> %acc3_g3_3, i32 4
  %sc_28 = fmul float %v_28, %scale
  %b64_28 = zext i32 %b_28 to i64
  %yo_28 = mul i64 %b64_28, %y_stride
  %yi_28 = add i64 %yo_28, %y_col
  %py_28 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_28
  store float %sc_28, ptr addrspace(1) %py_28, align 4
  br label %st_n28
st_n28:
  %bh_29 = add i32 %half, 58
  %b_29  = add i32 %b_base, %bh_29
  %bok_29 = icmp ult i32 %b_29, %B
  br i1 %bok_29, label %st_29, label %st_n29
st_29:
  %v_29 = extractelement <8 x float> %acc3_g3_3, i32 5
  %sc_29 = fmul float %v_29, %scale
  %b64_29 = zext i32 %b_29 to i64
  %yo_29 = mul i64 %b64_29, %y_stride
  %yi_29 = add i64 %yo_29, %y_col
  %py_29 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_29
  store float %sc_29, ptr addrspace(1) %py_29, align 4
  br label %st_n29
st_n29:
  %bh_30 = add i32 %half, 60
  %b_30  = add i32 %b_base, %bh_30
  %bok_30 = icmp ult i32 %b_30, %B
  br i1 %bok_30, label %st_30, label %st_n30
st_30:
  %v_30 = extractelement <8 x float> %acc3_g3_3, i32 6
  %sc_30 = fmul float %v_30, %scale
  %b64_30 = zext i32 %b_30 to i64
  %yo_30 = mul i64 %b64_30, %y_stride
  %yi_30 = add i64 %yo_30, %y_col
  %py_30 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_30
  store float %sc_30, ptr addrspace(1) %py_30, align 4
  br label %st_n30
st_n30:
  %bh_31 = add i32 %half, 62
  %b_31  = add i32 %b_base, %bh_31
  %bok_31 = icmp ult i32 %b_31, %B
  br i1 %bok_31, label %st_31, label %st_n31
st_31:
  %v_31 = extractelement <8 x float> %acc3_g3_3, i32 7
  %sc_31 = fmul float %v_31, %scale
  %b64_31 = zext i32 %b_31 to i64
  %yo_31 = mul i64 %b64_31, %y_stride
  %yi_31 = add i64 %yo_31, %y_col
  %py_31 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_31
  store float %sc_31, ptr addrspace(1) %py_31, align 4
  br label %st_n31
st_n31:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_q8_0_wmma32_tiled_w32 — 2D M-outer/B-inner Zero-LDS FP16-WMMA32 Q8_0
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q8_0_wmma32_tiled_w32(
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
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %b0_64   = zext i32 %b0_cl to i64
  %b1_64   = zext i32 %b1_cl to i64
  %row_b   = mul i64 %nb64, 34
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %y_stride = add i64 %M64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_1, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_1, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 34
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %d    = call float @w8_load_f16(ptr addrspace(1) %blk)
  %pq0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 2
  %pq1  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 18
  %kb64 = shl i64 %bi64, 5
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 16
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 16

  %wb0   = call <16 x half> @w8_dequant16_q8_0(ptr addrspace(1) %pq0, float %d)
  %xa0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_0)
  %acc0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_0, <16 x half> %wb0, <8 x float> %acc0)
  %xa1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_0)
  %acc1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_0, <16 x half> %wb0, <8 x float> %acc1)

  %wb1   = call <16 x half> @w8_dequant16_q8_0(ptr addrspace(1) %pq1, float %d)
  %xa0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_1)
  %acc0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_1, <16 x half> %wb1, <8 x float> %acc0_0)
  %xa1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_1)
  %acc1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_1, <16 x half> %wb1, <8 x float> %acc1_0)

  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done

done:
  %da = icmp ne i32 %add_flag, 0
  br i1 %row_ok, label %st_begin, label %exit
st_begin:
  %bh_0 = add i32 %half, 0
  %b_0  = add i32 %b_base, %bh_0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc0_1, i32 0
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
  %bh_1 = add i32 %half, 2
  %b_1  = add i32 %b_base, %bh_1
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc0_1, i32 1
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
  %bh_2 = add i32 %half, 4
  %b_2  = add i32 %b_base, %bh_2
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc0_1, i32 2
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
  %bh_3 = add i32 %half, 6
  %b_3  = add i32 %b_base, %bh_3
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc0_1, i32 3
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
  %bh_4 = add i32 %half, 8
  %b_4  = add i32 %b_base, %bh_4
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc0_1, i32 4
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
  %bh_5 = add i32 %half, 10
  %b_5  = add i32 %b_base, %bh_5
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc0_1, i32 5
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
  %bh_6 = add i32 %half, 12
  %b_6  = add i32 %b_base, %bh_6
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc0_1, i32 6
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
  %bh_7 = add i32 %half, 14
  %b_7  = add i32 %b_base, %bh_7
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc0_1, i32 7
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
  %bh_8 = add i32 %half, 16
  %b_8  = add i32 %b_base, %bh_8
  %bok_8 = icmp ult i32 %b_8, %B
  br i1 %bok_8, label %st_8, label %st_n8
st_8:
  %v_8 = extractelement <8 x float> %acc1_1, i32 0
  %sc_8 = fmul float %v_8, %scale
  %b64_8 = zext i32 %b_8 to i64
  %yo_8 = mul i64 %b64_8, %y_stride
  %yi_8 = add i64 %yo_8, %y_col
  %py_8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  br i1 %da, label %sta_8, label %sts_8
sta_8:
  %old_8 = load float, ptr addrspace(1) %py_8, align 4
  %nw_8 = fadd float %old_8, %sc_8
  store float %nw_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
sts_8:
  store float %sc_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
st_n8:
  %bh_9 = add i32 %half, 18
  %b_9  = add i32 %b_base, %bh_9
  %bok_9 = icmp ult i32 %b_9, %B
  br i1 %bok_9, label %st_9, label %st_n9
st_9:
  %v_9 = extractelement <8 x float> %acc1_1, i32 1
  %sc_9 = fmul float %v_9, %scale
  %b64_9 = zext i32 %b_9 to i64
  %yo_9 = mul i64 %b64_9, %y_stride
  %yi_9 = add i64 %yo_9, %y_col
  %py_9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  br i1 %da, label %sta_9, label %sts_9
sta_9:
  %old_9 = load float, ptr addrspace(1) %py_9, align 4
  %nw_9 = fadd float %old_9, %sc_9
  store float %nw_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
sts_9:
  store float %sc_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
st_n9:
  %bh_10 = add i32 %half, 20
  %b_10  = add i32 %b_base, %bh_10
  %bok_10 = icmp ult i32 %b_10, %B
  br i1 %bok_10, label %st_10, label %st_n10
st_10:
  %v_10 = extractelement <8 x float> %acc1_1, i32 2
  %sc_10 = fmul float %v_10, %scale
  %b64_10 = zext i32 %b_10 to i64
  %yo_10 = mul i64 %b64_10, %y_stride
  %yi_10 = add i64 %yo_10, %y_col
  %py_10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  br i1 %da, label %sta_10, label %sts_10
sta_10:
  %old_10 = load float, ptr addrspace(1) %py_10, align 4
  %nw_10 = fadd float %old_10, %sc_10
  store float %nw_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
sts_10:
  store float %sc_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
st_n10:
  %bh_11 = add i32 %half, 22
  %b_11  = add i32 %b_base, %bh_11
  %bok_11 = icmp ult i32 %b_11, %B
  br i1 %bok_11, label %st_11, label %st_n11
st_11:
  %v_11 = extractelement <8 x float> %acc1_1, i32 3
  %sc_11 = fmul float %v_11, %scale
  %b64_11 = zext i32 %b_11 to i64
  %yo_11 = mul i64 %b64_11, %y_stride
  %yi_11 = add i64 %yo_11, %y_col
  %py_11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  br i1 %da, label %sta_11, label %sts_11
sta_11:
  %old_11 = load float, ptr addrspace(1) %py_11, align 4
  %nw_11 = fadd float %old_11, %sc_11
  store float %nw_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
sts_11:
  store float %sc_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
st_n11:
  %bh_12 = add i32 %half, 24
  %b_12  = add i32 %b_base, %bh_12
  %bok_12 = icmp ult i32 %b_12, %B
  br i1 %bok_12, label %st_12, label %st_n12
st_12:
  %v_12 = extractelement <8 x float> %acc1_1, i32 4
  %sc_12 = fmul float %v_12, %scale
  %b64_12 = zext i32 %b_12 to i64
  %yo_12 = mul i64 %b64_12, %y_stride
  %yi_12 = add i64 %yo_12, %y_col
  %py_12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  br i1 %da, label %sta_12, label %sts_12
sta_12:
  %old_12 = load float, ptr addrspace(1) %py_12, align 4
  %nw_12 = fadd float %old_12, %sc_12
  store float %nw_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
sts_12:
  store float %sc_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
st_n12:
  %bh_13 = add i32 %half, 26
  %b_13  = add i32 %b_base, %bh_13
  %bok_13 = icmp ult i32 %b_13, %B
  br i1 %bok_13, label %st_13, label %st_n13
st_13:
  %v_13 = extractelement <8 x float> %acc1_1, i32 5
  %sc_13 = fmul float %v_13, %scale
  %b64_13 = zext i32 %b_13 to i64
  %yo_13 = mul i64 %b64_13, %y_stride
  %yi_13 = add i64 %yo_13, %y_col
  %py_13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  br i1 %da, label %sta_13, label %sts_13
sta_13:
  %old_13 = load float, ptr addrspace(1) %py_13, align 4
  %nw_13 = fadd float %old_13, %sc_13
  store float %nw_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
sts_13:
  store float %sc_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
st_n13:
  %bh_14 = add i32 %half, 28
  %b_14  = add i32 %b_base, %bh_14
  %bok_14 = icmp ult i32 %b_14, %B
  br i1 %bok_14, label %st_14, label %st_n14
st_14:
  %v_14 = extractelement <8 x float> %acc1_1, i32 6
  %sc_14 = fmul float %v_14, %scale
  %b64_14 = zext i32 %b_14 to i64
  %yo_14 = mul i64 %b64_14, %y_stride
  %yi_14 = add i64 %yo_14, %y_col
  %py_14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  br i1 %da, label %sta_14, label %sts_14
sta_14:
  %old_14 = load float, ptr addrspace(1) %py_14, align 4
  %nw_14 = fadd float %old_14, %sc_14
  store float %nw_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
sts_14:
  store float %sc_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
st_n14:
  %bh_15 = add i32 %half, 30
  %b_15  = add i32 %b_base, %bh_15
  %bok_15 = icmp ult i32 %b_15, %B
  br i1 %bok_15, label %st_15, label %st_n15
st_15:
  %v_15 = extractelement <8 x float> %acc1_1, i32 7
  %sc_15 = fmul float %v_15, %scale
  %b64_15 = zext i32 %b_15 to i64
  %yo_15 = mul i64 %b64_15, %y_stride
  %yi_15 = add i64 %yo_15, %y_col
  %py_15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  br i1 %da, label %sta_15, label %sts_15
sta_15:
  %old_15 = load float, ptr addrspace(1) %py_15, align 4
  %nw_15 = fadd float %old_15, %sc_15
  store float %nw_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
sts_15:
  store float %sc_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
st_n15:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_bf16_wmma32_tiled_w32 — 2D M-outer/B-inner Zero-LDS FP16-WMMA32 BF16
; ============================================================================
define amdgpu_kernel void @ds41_gemm_bf16_wmma32_tiled_w32(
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
  %w_base  = getelementptr inbounds i16, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %y_stride = add i64 %M64, 0
  %y_col   = add i64 %row64, 0
  br label %bloop

bloop:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc0_1, %bloop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %prep ], [ %acc1_1, %bloop ]
  %bi64 = zext i32 %bi to i64
  %kb64 = shl i64 %bi64, 5
  %pw0  = getelementptr inbounds i16, ptr addrspace(1) %w_base, i64 %kb64
  %pw1  = getelementptr inbounds i16, ptr addrspace(1) %pw0, i64 16
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %kb64
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 16
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 16

  %wb0   = call <16 x half> @w8_load16_bf16_to_f16(ptr addrspace(1) %pw0)
  %xa0_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_0)
  %acc0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_0, <16 x half> %wb0, <8 x float> %acc0)
  %xa1_0 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_0)
  %acc1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_0, <16 x half> %wb0, <8 x float> %acc1)

  %wb1   = call <16 x half> @w8_load16_bf16_to_f16(ptr addrspace(1) %pw1)
  %xa0_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px0_1)
  %acc0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_1, <16 x half> %wb1, <8 x float> %acc0_0)
  %xa1_1 = call <16 x half> @w8_load16_f32_to_f16(ptr addrspace(1) %px1_1)
  %acc1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_1, <16 x half> %wb1, <8 x float> %acc1_0)

  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %done

done:
  %da = icmp ne i32 %add_flag, 0
  br i1 %row_ok, label %st_begin, label %exit
st_begin:
  %bh_0 = add i32 %half, 0
  %b_0  = add i32 %b_base, %bh_0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %acc0_1, i32 0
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
  %bh_1 = add i32 %half, 2
  %b_1  = add i32 %b_base, %bh_1
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %acc0_1, i32 1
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
  %bh_2 = add i32 %half, 4
  %b_2  = add i32 %b_base, %bh_2
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %acc0_1, i32 2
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
  %bh_3 = add i32 %half, 6
  %b_3  = add i32 %b_base, %bh_3
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %acc0_1, i32 3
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
  %bh_4 = add i32 %half, 8
  %b_4  = add i32 %b_base, %bh_4
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %acc0_1, i32 4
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
  %bh_5 = add i32 %half, 10
  %b_5  = add i32 %b_base, %bh_5
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %acc0_1, i32 5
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
  %bh_6 = add i32 %half, 12
  %b_6  = add i32 %b_base, %bh_6
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %acc0_1, i32 6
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
  %bh_7 = add i32 %half, 14
  %b_7  = add i32 %b_base, %bh_7
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %acc0_1, i32 7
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
  %bh_8 = add i32 %half, 16
  %b_8  = add i32 %b_base, %bh_8
  %bok_8 = icmp ult i32 %b_8, %B
  br i1 %bok_8, label %st_8, label %st_n8
st_8:
  %v_8 = extractelement <8 x float> %acc1_1, i32 0
  %sc_8 = fmul float %v_8, %scale
  %b64_8 = zext i32 %b_8 to i64
  %yo_8 = mul i64 %b64_8, %y_stride
  %yi_8 = add i64 %yo_8, %y_col
  %py_8 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_8
  br i1 %da, label %sta_8, label %sts_8
sta_8:
  %old_8 = load float, ptr addrspace(1) %py_8, align 4
  %nw_8 = fadd float %old_8, %sc_8
  store float %nw_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
sts_8:
  store float %sc_8, ptr addrspace(1) %py_8, align 4
  br label %st_n8
st_n8:
  %bh_9 = add i32 %half, 18
  %b_9  = add i32 %b_base, %bh_9
  %bok_9 = icmp ult i32 %b_9, %B
  br i1 %bok_9, label %st_9, label %st_n9
st_9:
  %v_9 = extractelement <8 x float> %acc1_1, i32 1
  %sc_9 = fmul float %v_9, %scale
  %b64_9 = zext i32 %b_9 to i64
  %yo_9 = mul i64 %b64_9, %y_stride
  %yi_9 = add i64 %yo_9, %y_col
  %py_9 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_9
  br i1 %da, label %sta_9, label %sts_9
sta_9:
  %old_9 = load float, ptr addrspace(1) %py_9, align 4
  %nw_9 = fadd float %old_9, %sc_9
  store float %nw_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
sts_9:
  store float %sc_9, ptr addrspace(1) %py_9, align 4
  br label %st_n9
st_n9:
  %bh_10 = add i32 %half, 20
  %b_10  = add i32 %b_base, %bh_10
  %bok_10 = icmp ult i32 %b_10, %B
  br i1 %bok_10, label %st_10, label %st_n10
st_10:
  %v_10 = extractelement <8 x float> %acc1_1, i32 2
  %sc_10 = fmul float %v_10, %scale
  %b64_10 = zext i32 %b_10 to i64
  %yo_10 = mul i64 %b64_10, %y_stride
  %yi_10 = add i64 %yo_10, %y_col
  %py_10 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_10
  br i1 %da, label %sta_10, label %sts_10
sta_10:
  %old_10 = load float, ptr addrspace(1) %py_10, align 4
  %nw_10 = fadd float %old_10, %sc_10
  store float %nw_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
sts_10:
  store float %sc_10, ptr addrspace(1) %py_10, align 4
  br label %st_n10
st_n10:
  %bh_11 = add i32 %half, 22
  %b_11  = add i32 %b_base, %bh_11
  %bok_11 = icmp ult i32 %b_11, %B
  br i1 %bok_11, label %st_11, label %st_n11
st_11:
  %v_11 = extractelement <8 x float> %acc1_1, i32 3
  %sc_11 = fmul float %v_11, %scale
  %b64_11 = zext i32 %b_11 to i64
  %yo_11 = mul i64 %b64_11, %y_stride
  %yi_11 = add i64 %yo_11, %y_col
  %py_11 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_11
  br i1 %da, label %sta_11, label %sts_11
sta_11:
  %old_11 = load float, ptr addrspace(1) %py_11, align 4
  %nw_11 = fadd float %old_11, %sc_11
  store float %nw_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
sts_11:
  store float %sc_11, ptr addrspace(1) %py_11, align 4
  br label %st_n11
st_n11:
  %bh_12 = add i32 %half, 24
  %b_12  = add i32 %b_base, %bh_12
  %bok_12 = icmp ult i32 %b_12, %B
  br i1 %bok_12, label %st_12, label %st_n12
st_12:
  %v_12 = extractelement <8 x float> %acc1_1, i32 4
  %sc_12 = fmul float %v_12, %scale
  %b64_12 = zext i32 %b_12 to i64
  %yo_12 = mul i64 %b64_12, %y_stride
  %yi_12 = add i64 %yo_12, %y_col
  %py_12 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_12
  br i1 %da, label %sta_12, label %sts_12
sta_12:
  %old_12 = load float, ptr addrspace(1) %py_12, align 4
  %nw_12 = fadd float %old_12, %sc_12
  store float %nw_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
sts_12:
  store float %sc_12, ptr addrspace(1) %py_12, align 4
  br label %st_n12
st_n12:
  %bh_13 = add i32 %half, 26
  %b_13  = add i32 %b_base, %bh_13
  %bok_13 = icmp ult i32 %b_13, %B
  br i1 %bok_13, label %st_13, label %st_n13
st_13:
  %v_13 = extractelement <8 x float> %acc1_1, i32 5
  %sc_13 = fmul float %v_13, %scale
  %b64_13 = zext i32 %b_13 to i64
  %yo_13 = mul i64 %b64_13, %y_stride
  %yi_13 = add i64 %yo_13, %y_col
  %py_13 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_13
  br i1 %da, label %sta_13, label %sts_13
sta_13:
  %old_13 = load float, ptr addrspace(1) %py_13, align 4
  %nw_13 = fadd float %old_13, %sc_13
  store float %nw_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
sts_13:
  store float %sc_13, ptr addrspace(1) %py_13, align 4
  br label %st_n13
st_n13:
  %bh_14 = add i32 %half, 28
  %b_14  = add i32 %b_base, %bh_14
  %bok_14 = icmp ult i32 %b_14, %B
  br i1 %bok_14, label %st_14, label %st_n14
st_14:
  %v_14 = extractelement <8 x float> %acc1_1, i32 6
  %sc_14 = fmul float %v_14, %scale
  %b64_14 = zext i32 %b_14 to i64
  %yo_14 = mul i64 %b64_14, %y_stride
  %yi_14 = add i64 %yo_14, %y_col
  %py_14 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_14
  br i1 %da, label %sta_14, label %sts_14
sta_14:
  %old_14 = load float, ptr addrspace(1) %py_14, align 4
  %nw_14 = fadd float %old_14, %sc_14
  store float %nw_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
sts_14:
  store float %sc_14, ptr addrspace(1) %py_14, align 4
  br label %st_n14
st_n14:
  %bh_15 = add i32 %half, 30
  %b_15  = add i32 %b_base, %bh_15
  %bok_15 = icmp ult i32 %b_15, %B
  br i1 %bok_15, label %st_15, label %st_n15
st_15:
  %v_15 = extractelement <8 x float> %acc1_1, i32 7
  %sc_15 = fmul float %v_15, %scale
  %b64_15 = zext i32 %b_15 to i64
  %yo_15 = mul i64 %b64_15, %y_stride
  %yi_15 = add i64 %yo_15, %y_col
  %py_15 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_15
  br i1 %da, label %sta_15, label %sts_15
sta_15:
  %old_15 = load float, ptr addrspace(1) %py_15, align 4
  %nw_15 = fadd float %old_15, %sc_15
  store float %nw_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
sts_15:
  store float %sc_15, ptr addrspace(1) %py_15, align 4
  br label %st_n15
st_n15:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_iq1m_wmma16_w32 — Zero-LDS FP16-WMMA IQ1M B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_wmma16_scatter_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    ptr addrspace(1) noalias readonly %tok_idx,
    i32 %M, i32 %K, i32 %B) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %gid, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %iq1_f16   = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 35008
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
  %row_b   = mul i64 %nb64, 56
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_off   = mul i64 %b64, %K64
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop_end ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %sacc_n, %bloop_end ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %psc0  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %sc_lo = load i32, ptr addrspace(1) %psc0, align 4
  %psc4  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 52
  %sc_hi = load i32, ptr addrspace(1) %psc4, align 4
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
  br label %sloop

sloop:
  %p    = phi i32 [ 0, %bloop ], [ %p_n, %sloop ]
  %sacc = phi <8 x float> [ %acc, %bloop ], [ %sacc_n, %sloop ]
  %p64  = zext i32 %p to i64
  %p2   = shl i64 %p64, 1
  %pqs  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %p2
  %q16  = load i16, ptr addrspace(1) %pqs, align 2
  %pqho = add i64 %p64, 32
  %pqh  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %pqho
  %qhb  = load i8, ptr addrspace(1) %pqh, align 1
  %q32  = zext i16 %q16 to i32
  %qh32 = zext i8 %qhb to i32

  %qs0  = and i32 %q32, 255
  %qh0s = shl i32 %qh32, 8
  %qh0m = and i32 %qh0s, 1792
  %gi0  = or i32 %qs0, %qh0m
  %gi0_64 = zext i32 %gi0 to i64
  %pg0  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi0_64
  %gr0  = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %gh0  = bitcast <4 x i32> %gr0 to <8 x half>

  %qs1  = lshr i32 %q32, 8
  %qh1s = shl i32 %qh32, 4
  %qh1m = and i32 %qh1s, 1792
  %gi1  = or i32 %qs1, %qh1m
  %gi1_64 = zext i32 %gi1 to i64
  %pg1  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi1_64
  %gr1  = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %gh1  = bitcast <4 x i32> %gr1 to <8 x half>

  %ib     = lshr i32 %p, 1
  %l_hi   = and i32 %p, 1
  %sc_idx = lshr i32 %ib, 1
  %use_hi = icmp uge i32 %sc_idx, 2
  %scw    = select i1 %use_hi, i32 %sc_hi, i32 %sc_lo
  %sc_sub = and i32 %sc_idx, 1
  %sc_wsh = shl i32 %sc_sub, 4
  %ib_odd = and i32 %ib, 1
  %sh_a   = mul i32 %ib_odd, 6
  %sh_b   = mul i32 %l_hi, 3
  %sc_sh  = add i32 %sh_a, %sh_b
  %sc_tot = add i32 %sc_wsh, %sc_sh
  %scr    = lshr i32 %scw, %sc_tot
  %sc3    = and i32 %scr, 7
  %sc2    = shl i32 %sc3, 1
  %sco    = or i32 %sc2, 1
  %scf    = uitofp i32 %sco to float
  %dl     = fmul float %d, %scf

  %db0  = and i32 %qh32, 8
  %dn0  = icmp ne i32 %db0, 0
  %del0 = select i1 %dn0, float -1.250000e-01, float 1.250000e-01
  %bs0  = fmul float %dl, %del0
  %db1  = and i32 %qh32, 128
  %dn1  = icmp ne i32 %db1, 0
  %del1 = select i1 %dn1, float -1.250000e-01, float 1.250000e-01
  %bs1  = fmul float %dl, %del1

  %w0   = call <8 x half> @w6_scale8_f16(<8 x half> %gh0, float %dl, float %bs0)
  %w1   = call <8 x half> @w6_scale8_f16(<8 x half> %gh1, float %dl, float %bs1)
  %wb   = shufflevector <8 x half> %w0, <8 x half> %w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>

  %ksub = shl i64 %p64, 4
  %px   = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 %ksub
  %xa   = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px)
  %sacc_n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa, <16 x half> %wb, <8 x float> %sacc)
  %p_n  = add i32 %p, 1
  %smore = icmp ult i32 %p_n, 16
  br i1 %smore, label %sloop, label %bloop_end

bloop_end:
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %has_wa  = icmp ne ptr addrspace(1) %w_arr, null
  %b_0 = add i32 %half, 0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %sacc_n, i32 0
  %b64_0 = zext i32 %b_0 to i64
  br i1 %has_wa, label %lw_0, label %nw_0
lw_0:
  %pw_0 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_0
  %wv_0 = load float, ptr addrspace(1) %pw_0, align 4
  br label %nw_0
nw_0:
  %w_0  = phi float [ %wv_0, %lw_0 ], [ 1.0, %st_0 ]
  %sc_0 = fmul float %v_0, %w_0
  %pti_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_0
  %di_0  = load i32, ptr addrspace(1) %pti_0, align 4
  %di64_0 = zext i32 %di_0 to i64
  %yo_0  = mul i64 %di64_0, %M64
  %yi_0  = add i64 %yo_0, %row64
  %py_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  %_at_0 = atomicrmw fadd ptr addrspace(1) %py_0, float %sc_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n0
st_n0:
  %b_1 = add i32 %half, 2
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %sacc_n, i32 1
  %b64_1 = zext i32 %b_1 to i64
  br i1 %has_wa, label %lw_1, label %nw_1
lw_1:
  %pw_1 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_1
  %wv_1 = load float, ptr addrspace(1) %pw_1, align 4
  br label %nw_1
nw_1:
  %w_1  = phi float [ %wv_1, %lw_1 ], [ 1.0, %st_1 ]
  %sc_1 = fmul float %v_1, %w_1
  %pti_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_1
  %di_1  = load i32, ptr addrspace(1) %pti_1, align 4
  %di64_1 = zext i32 %di_1 to i64
  %yo_1  = mul i64 %di64_1, %M64
  %yi_1  = add i64 %yo_1, %row64
  %py_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  %_at_1 = atomicrmw fadd ptr addrspace(1) %py_1, float %sc_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n1
st_n1:
  %b_2 = add i32 %half, 4
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %sacc_n, i32 2
  %b64_2 = zext i32 %b_2 to i64
  br i1 %has_wa, label %lw_2, label %nw_2
lw_2:
  %pw_2 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_2
  %wv_2 = load float, ptr addrspace(1) %pw_2, align 4
  br label %nw_2
nw_2:
  %w_2  = phi float [ %wv_2, %lw_2 ], [ 1.0, %st_2 ]
  %sc_2 = fmul float %v_2, %w_2
  %pti_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_2
  %di_2  = load i32, ptr addrspace(1) %pti_2, align 4
  %di64_2 = zext i32 %di_2 to i64
  %yo_2  = mul i64 %di64_2, %M64
  %yi_2  = add i64 %yo_2, %row64
  %py_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  %_at_2 = atomicrmw fadd ptr addrspace(1) %py_2, float %sc_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n2
st_n2:
  %b_3 = add i32 %half, 6
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %sacc_n, i32 3
  %b64_3 = zext i32 %b_3 to i64
  br i1 %has_wa, label %lw_3, label %nw_3
lw_3:
  %pw_3 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_3
  %wv_3 = load float, ptr addrspace(1) %pw_3, align 4
  br label %nw_3
nw_3:
  %w_3  = phi float [ %wv_3, %lw_3 ], [ 1.0, %st_3 ]
  %sc_3 = fmul float %v_3, %w_3
  %pti_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_3
  %di_3  = load i32, ptr addrspace(1) %pti_3, align 4
  %di64_3 = zext i32 %di_3 to i64
  %yo_3  = mul i64 %di64_3, %M64
  %yi_3  = add i64 %yo_3, %row64
  %py_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  %_at_3 = atomicrmw fadd ptr addrspace(1) %py_3, float %sc_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n3
st_n3:
  %b_4 = add i32 %half, 8
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %sacc_n, i32 4
  %b64_4 = zext i32 %b_4 to i64
  br i1 %has_wa, label %lw_4, label %nw_4
lw_4:
  %pw_4 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_4
  %wv_4 = load float, ptr addrspace(1) %pw_4, align 4
  br label %nw_4
nw_4:
  %w_4  = phi float [ %wv_4, %lw_4 ], [ 1.0, %st_4 ]
  %sc_4 = fmul float %v_4, %w_4
  %pti_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_4
  %di_4  = load i32, ptr addrspace(1) %pti_4, align 4
  %di64_4 = zext i32 %di_4 to i64
  %yo_4  = mul i64 %di64_4, %M64
  %yi_4  = add i64 %yo_4, %row64
  %py_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  %_at_4 = atomicrmw fadd ptr addrspace(1) %py_4, float %sc_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n4
st_n4:
  %b_5 = add i32 %half, 10
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %sacc_n, i32 5
  %b64_5 = zext i32 %b_5 to i64
  br i1 %has_wa, label %lw_5, label %nw_5
lw_5:
  %pw_5 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_5
  %wv_5 = load float, ptr addrspace(1) %pw_5, align 4
  br label %nw_5
nw_5:
  %w_5  = phi float [ %wv_5, %lw_5 ], [ 1.0, %st_5 ]
  %sc_5 = fmul float %v_5, %w_5
  %pti_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_5
  %di_5  = load i32, ptr addrspace(1) %pti_5, align 4
  %di64_5 = zext i32 %di_5 to i64
  %yo_5  = mul i64 %di64_5, %M64
  %yi_5  = add i64 %yo_5, %row64
  %py_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  %_at_5 = atomicrmw fadd ptr addrspace(1) %py_5, float %sc_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n5
st_n5:
  %b_6 = add i32 %half, 12
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %sacc_n, i32 6
  %b64_6 = zext i32 %b_6 to i64
  br i1 %has_wa, label %lw_6, label %nw_6
lw_6:
  %pw_6 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_6
  %wv_6 = load float, ptr addrspace(1) %pw_6, align 4
  br label %nw_6
nw_6:
  %w_6  = phi float [ %wv_6, %lw_6 ], [ 1.0, %st_6 ]
  %sc_6 = fmul float %v_6, %w_6
  %pti_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_6
  %di_6  = load i32, ptr addrspace(1) %pti_6, align 4
  %di64_6 = zext i32 %di_6 to i64
  %yo_6  = mul i64 %di64_6, %M64
  %yi_6  = add i64 %yo_6, %row64
  %py_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  %_at_6 = atomicrmw fadd ptr addrspace(1) %py_6, float %sc_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n6
st_n6:
  %b_7 = add i32 %half, 14
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %sacc_n, i32 7
  %b64_7 = zext i32 %b_7 to i64
  br i1 %has_wa, label %lw_7, label %nw_7
lw_7:
  %pw_7 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_7
  %wv_7 = load float, ptr addrspace(1) %pw_7, align 4
  br label %nw_7
nw_7:
  %w_7  = phi float [ %wv_7, %lw_7 ], [ 1.0, %st_7 ]
  %sc_7 = fmul float %v_7, %w_7
  %pti_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_7
  %di_7  = load i32, ptr addrspace(1) %pti_7, align 4
  %di64_7 = zext i32 %di_7 to i64
  %yo_7  = mul i64 %di64_7, %M64
  %yi_7  = add i64 %yo_7, %row64
  %py_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  %_at_7 = atomicrmw fadd ptr addrspace(1) %py_7, float %sc_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n7
st_n7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_iq2xxs_wmma16_w32 — Zero-LDS FP16-WMMA IQ2XXS B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_wmma16_scatter_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    ptr addrspace(1) noalias readonly %tok_idx,
    i32 %M, i32 %K, i32 %B) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %gid, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %iq2_f16   = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_f16    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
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
  %row_b   = mul i64 %nb64, 66
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_off   = mul i64 %b64, %K64
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop_end ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %sacc_2, %bloop_end ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %d = call float @w4_load_f16(ptr addrspace(1) %blk)
  br label %sloop

sloop:
  %ib   = phi i32 [ 0, %bloop ], [ %ib_n, %sloop ]
  %sacc = phi <8 x float> [ %acc, %bloop ], [ %sacc_2, %sloop ]
  %ib64 = zext i32 %ib to i64
  %ib8  = shl i64 %ib64, 3
  %qo   = add i64 %ib8, 2
  %so   = add i64 %ib8, 6
  %pq4  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qo
  %ps4  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %so
  %q32  = load i32, ptr addrspace(1) %pq4, align 2
  %s32  = load i32, ptr addrspace(1) %ps4, align 2

  %scr  = lshr i32 %s32, 28
  %scf  = uitofp i32 %scr to float
  %sch  = fadd float %scf, 5.000000e-01
  %dba  = fmul float %d, %sch
  %db   = fmul float %dba, 2.500000e-01

  ; Pair 0: l=0,1
  %g0i  = and i32 %q32, 255
  %g0_64 = zext i32 %g0i to i64
  %pg0  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %g0_64
  %gr0  = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %si0  = and i32 %s32, 127
  %si0_64 = zext i32 %si0 to i64
  %ps0  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si0_64
  %sm0  = load <4 x i32>, ptr addrspace(1) %ps0, align 16
  %gs0  = xor <4 x i32> %gr0, %sm0
  %gh0  = bitcast <4 x i32> %gs0 to <8 x half>
  %w0   = call <8 x half> @w6_scale8_f16(<8 x half> %gh0, float %db, float 0.0)

  %q1r  = lshr i32 %q32, 8
  %g1i  = and i32 %q1r, 255
  %g1_64 = zext i32 %g1i to i64
  %pg1  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %g1_64
  %gr1  = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %s1r  = lshr i32 %s32, 7
  %si1  = and i32 %s1r, 127
  %si1_64 = zext i32 %si1 to i64
  %ps1  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si1_64
  %sm1  = load <4 x i32>, ptr addrspace(1) %ps1, align 16
  %gs1  = xor <4 x i32> %gr1, %sm1
  %gh1  = bitcast <4 x i32> %gs1 to <8 x half>
  %w1   = call <8 x half> @w6_scale8_f16(<8 x half> %gh1, float %db, float 0.0)

  %wb0  = shufflevector <8 x half> %w0, <8 x half> %w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %k0   = shl i64 %ib64, 5
  %px0  = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 %k0
  %xa0  = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0)
  %sacc_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb0, <8 x float> %sacc)

  ; Pair 1: l=2,3
  %q2r  = lshr i32 %q32, 16
  %g2i  = and i32 %q2r, 255
  %g2_64 = zext i32 %g2i to i64
  %pg2  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %g2_64
  %gr2  = load <4 x i32>, ptr addrspace(1) %pg2, align 16
  %s2r  = lshr i32 %s32, 14
  %si2  = and i32 %s2r, 127
  %si2_64 = zext i32 %si2 to i64
  %ps2  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si2_64
  %sm2  = load <4 x i32>, ptr addrspace(1) %ps2, align 16
  %gs2  = xor <4 x i32> %gr2, %sm2
  %gh2  = bitcast <4 x i32> %gs2 to <8 x half>
  %w2   = call <8 x half> @w6_scale8_f16(<8 x half> %gh2, float %db, float 0.0)

  %g3i  = lshr i32 %q32, 24
  %g3_64 = zext i32 %g3i to i64
  %pg3  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %g3_64
  %gr3  = load <4 x i32>, ptr addrspace(1) %pg3, align 16
  %s3r  = lshr i32 %s32, 21
  %si3  = and i32 %s3r, 127
  %si3_64 = zext i32 %si3 to i64
  %ps3  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si3_64
  %sm3  = load <4 x i32>, ptr addrspace(1) %ps3, align 16
  %gs3  = xor <4 x i32> %gr3, %sm3
  %gh3  = bitcast <4 x i32> %gs3 to <8 x half>
  %w3   = call <8 x half> @w6_scale8_f16(<8 x half> %gh3, float %db, float 0.0)

  %wb1  = shufflevector <8 x half> %w2, <8 x half> %w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 16
  %xa1  = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1)
  %sacc_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb1, <8 x float> %sacc_1)
  %ib_n  = add i32 %ib, 1
  %smore = icmp ult i32 %ib_n, 8
  br i1 %smore, label %sloop, label %bloop_end

bloop_end:
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %has_wa  = icmp ne ptr addrspace(1) %w_arr, null
  %b_0 = add i32 %half, 0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %sacc_2, i32 0
  %b64_0 = zext i32 %b_0 to i64
  br i1 %has_wa, label %lw_0, label %nw_0
lw_0:
  %pw_0 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_0
  %wv_0 = load float, ptr addrspace(1) %pw_0, align 4
  br label %nw_0
nw_0:
  %w_0  = phi float [ %wv_0, %lw_0 ], [ 1.0, %st_0 ]
  %sc_0 = fmul float %v_0, %w_0
  %pti_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_0
  %di_0  = load i32, ptr addrspace(1) %pti_0, align 4
  %di64_0 = zext i32 %di_0 to i64
  %yo_0  = mul i64 %di64_0, %M64
  %yi_0  = add i64 %yo_0, %row64
  %py_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  %_at_0 = atomicrmw fadd ptr addrspace(1) %py_0, float %sc_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n0
st_n0:
  %b_1 = add i32 %half, 2
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %sacc_2, i32 1
  %b64_1 = zext i32 %b_1 to i64
  br i1 %has_wa, label %lw_1, label %nw_1
lw_1:
  %pw_1 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_1
  %wv_1 = load float, ptr addrspace(1) %pw_1, align 4
  br label %nw_1
nw_1:
  %w_1  = phi float [ %wv_1, %lw_1 ], [ 1.0, %st_1 ]
  %sc_1 = fmul float %v_1, %w_1
  %pti_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_1
  %di_1  = load i32, ptr addrspace(1) %pti_1, align 4
  %di64_1 = zext i32 %di_1 to i64
  %yo_1  = mul i64 %di64_1, %M64
  %yi_1  = add i64 %yo_1, %row64
  %py_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  %_at_1 = atomicrmw fadd ptr addrspace(1) %py_1, float %sc_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n1
st_n1:
  %b_2 = add i32 %half, 4
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %sacc_2, i32 2
  %b64_2 = zext i32 %b_2 to i64
  br i1 %has_wa, label %lw_2, label %nw_2
lw_2:
  %pw_2 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_2
  %wv_2 = load float, ptr addrspace(1) %pw_2, align 4
  br label %nw_2
nw_2:
  %w_2  = phi float [ %wv_2, %lw_2 ], [ 1.0, %st_2 ]
  %sc_2 = fmul float %v_2, %w_2
  %pti_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_2
  %di_2  = load i32, ptr addrspace(1) %pti_2, align 4
  %di64_2 = zext i32 %di_2 to i64
  %yo_2  = mul i64 %di64_2, %M64
  %yi_2  = add i64 %yo_2, %row64
  %py_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  %_at_2 = atomicrmw fadd ptr addrspace(1) %py_2, float %sc_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n2
st_n2:
  %b_3 = add i32 %half, 6
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %sacc_2, i32 3
  %b64_3 = zext i32 %b_3 to i64
  br i1 %has_wa, label %lw_3, label %nw_3
lw_3:
  %pw_3 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_3
  %wv_3 = load float, ptr addrspace(1) %pw_3, align 4
  br label %nw_3
nw_3:
  %w_3  = phi float [ %wv_3, %lw_3 ], [ 1.0, %st_3 ]
  %sc_3 = fmul float %v_3, %w_3
  %pti_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_3
  %di_3  = load i32, ptr addrspace(1) %pti_3, align 4
  %di64_3 = zext i32 %di_3 to i64
  %yo_3  = mul i64 %di64_3, %M64
  %yi_3  = add i64 %yo_3, %row64
  %py_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  %_at_3 = atomicrmw fadd ptr addrspace(1) %py_3, float %sc_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n3
st_n3:
  %b_4 = add i32 %half, 8
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %sacc_2, i32 4
  %b64_4 = zext i32 %b_4 to i64
  br i1 %has_wa, label %lw_4, label %nw_4
lw_4:
  %pw_4 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_4
  %wv_4 = load float, ptr addrspace(1) %pw_4, align 4
  br label %nw_4
nw_4:
  %w_4  = phi float [ %wv_4, %lw_4 ], [ 1.0, %st_4 ]
  %sc_4 = fmul float %v_4, %w_4
  %pti_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_4
  %di_4  = load i32, ptr addrspace(1) %pti_4, align 4
  %di64_4 = zext i32 %di_4 to i64
  %yo_4  = mul i64 %di64_4, %M64
  %yi_4  = add i64 %yo_4, %row64
  %py_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  %_at_4 = atomicrmw fadd ptr addrspace(1) %py_4, float %sc_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n4
st_n4:
  %b_5 = add i32 %half, 10
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %sacc_2, i32 5
  %b64_5 = zext i32 %b_5 to i64
  br i1 %has_wa, label %lw_5, label %nw_5
lw_5:
  %pw_5 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_5
  %wv_5 = load float, ptr addrspace(1) %pw_5, align 4
  br label %nw_5
nw_5:
  %w_5  = phi float [ %wv_5, %lw_5 ], [ 1.0, %st_5 ]
  %sc_5 = fmul float %v_5, %w_5
  %pti_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_5
  %di_5  = load i32, ptr addrspace(1) %pti_5, align 4
  %di64_5 = zext i32 %di_5 to i64
  %yo_5  = mul i64 %di64_5, %M64
  %yi_5  = add i64 %yo_5, %row64
  %py_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  %_at_5 = atomicrmw fadd ptr addrspace(1) %py_5, float %sc_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n5
st_n5:
  %b_6 = add i32 %half, 12
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %sacc_2, i32 6
  %b64_6 = zext i32 %b_6 to i64
  br i1 %has_wa, label %lw_6, label %nw_6
lw_6:
  %pw_6 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_6
  %wv_6 = load float, ptr addrspace(1) %pw_6, align 4
  br label %nw_6
nw_6:
  %w_6  = phi float [ %wv_6, %lw_6 ], [ 1.0, %st_6 ]
  %sc_6 = fmul float %v_6, %w_6
  %pti_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_6
  %di_6  = load i32, ptr addrspace(1) %pti_6, align 4
  %di64_6 = zext i32 %di_6 to i64
  %yo_6  = mul i64 %di64_6, %M64
  %yi_6  = add i64 %yo_6, %row64
  %py_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  %_at_6 = atomicrmw fadd ptr addrspace(1) %py_6, float %sc_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n6
st_n6:
  %b_7 = add i32 %half, 14
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %sacc_2, i32 7
  %b64_7 = zext i32 %b_7 to i64
  br i1 %has_wa, label %lw_7, label %nw_7
lw_7:
  %pw_7 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_7
  %wv_7 = load float, ptr addrspace(1) %pw_7, align 4
  br label %nw_7
nw_7:
  %w_7  = phi float [ %wv_7, %lw_7 ], [ 1.0, %st_7 ]
  %sc_7 = fmul float %v_7, %w_7
  %pti_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_7
  %di_7  = load i32, ptr addrspace(1) %pti_7, align 4
  %di64_7 = zext i32 %di_7 to i64
  %yo_7  = mul i64 %di64_7, %M64
  %yi_7  = add i64 %yo_7, %row64
  %py_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  %_at_7 = atomicrmw fadd ptr addrspace(1) %py_7, float %sc_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n7
st_n7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_iq2xs_wmma16_w32 — Zero-LDS FP16-WMMA IQ2XS B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_wmma16_scatter_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    ptr addrspace(1) noalias readonly %tok_idx,
    i32 %M, i32 %K, i32 %B) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %gid, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %iq2xs_f16 = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_f16    = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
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
  %row_b   = mul i64 %nb64, 74
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_off   = mul i64 %b64, %K64
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop_end ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %sacc_2, %bloop_end ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %d = call float @w4_load_f16(ptr addrspace(1) %blk)
  br label %sloop

sloop:
  %ib   = phi i32 [ 0, %bloop ], [ %ib_n, %sloop ]
  %sacc = phi <8 x float> [ %acc, %bloop ], [ %sacc_2, %sloop ]
  %ib64 = zext i32 %ib to i64
  %ib8  = shl i64 %ib64, 3
  %qo0  = add i64 %ib8, 2
  %qo1  = add i64 %ib8, 6
  %sco  = add i64 %ib64, 66
  %pq01 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qo0
  %pq23 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qo1
  %psc  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sco
  %q01  = load i32, ptr addrspace(1) %pq01, align 2
  %q23  = load i32, ptr addrspace(1) %pq23, align 2
  %scb  = load i8, ptr addrspace(1) %psc, align 1
  %sc32 = zext i8 %scb to i32

  %scl_i = and i32 %sc32, 15
  %scl_f = uitofp i32 %scl_i to float
  %scl_h = fadd float %scl_f, 5.000000e-01
  %dbl_a = fmul float %d, %scl_h
  %db_lo = fmul float %dbl_a, 2.500000e-01

  %sch_i = lshr i32 %sc32, 4
  %sch_f = uitofp i32 %sch_i to float
  %sch_h = fadd float %sch_f, 5.000000e-01
  %dbh_a = fmul float %d, %sch_h
  %db_hi = fmul float %dbh_a, 2.500000e-01

  ; Pair 0: q0, q1
  %q0   = and i32 %q01, 65535
  %g0i  = and i32 %q0, 511
  %si0  = lshr i32 %q0, 9
  %g0_64 = zext i32 %g0i to i64
  %si0_64 = zext i32 %si0 to i64
  %pg0  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %g0_64
  %gr0  = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %ps0  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si0_64
  %sm0  = load <4 x i32>, ptr addrspace(1) %ps0, align 16
  %gs0  = xor <4 x i32> %gr0, %sm0
  %gh0  = bitcast <4 x i32> %gs0 to <8 x half>
  %w0   = call <8 x half> @w6_scale8_f16(<8 x half> %gh0, float %db_lo, float 0.0)

  %q1   = lshr i32 %q01, 16
  %g1i  = and i32 %q1, 511
  %si1  = lshr i32 %q1, 9
  %g1_64 = zext i32 %g1i to i64
  %si1_64 = zext i32 %si1 to i64
  %pg1  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %g1_64
  %gr1  = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %ps1  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si1_64
  %sm1  = load <4 x i32>, ptr addrspace(1) %ps1, align 16
  %gs1  = xor <4 x i32> %gr1, %sm1
  %gh1  = bitcast <4 x i32> %gs1 to <8 x half>
  %w1   = call <8 x half> @w6_scale8_f16(<8 x half> %gh1, float %db_lo, float 0.0)

  %wb0  = shufflevector <8 x half> %w0, <8 x half> %w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %k0   = shl i64 %ib64, 5
  %px0  = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 %k0
  %xa0  = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0)
  %sacc_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0, <16 x half> %wb0, <8 x float> %sacc)

  ; Pair 1: q2, q3
  %q2   = and i32 %q23, 65535
  %g2i  = and i32 %q2, 511
  %si2  = lshr i32 %q2, 9
  %g2_64 = zext i32 %g2i to i64
  %si2_64 = zext i32 %si2 to i64
  %pg2  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %g2_64
  %gr2  = load <4 x i32>, ptr addrspace(1) %pg2, align 16
  %ps2  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si2_64
  %sm2  = load <4 x i32>, ptr addrspace(1) %ps2, align 16
  %gs2  = xor <4 x i32> %gr2, %sm2
  %gh2  = bitcast <4 x i32> %gs2 to <8 x half>
  %w2   = call <8 x half> @w6_scale8_f16(<8 x half> %gh2, float %db_hi, float 0.0)

  %q3   = lshr i32 %q23, 16
  %g3i  = and i32 %q3, 511
  %si3  = lshr i32 %q3, 9
  %g3_64 = zext i32 %g3i to i64
  %si3_64 = zext i32 %si3 to i64
  %pg3  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %g3_64
  %gr3  = load <4 x i32>, ptr addrspace(1) %pg3, align 16
  %ps3  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si3_64
  %sm3  = load <4 x i32>, ptr addrspace(1) %ps3, align 16
  %gs3  = xor <4 x i32> %gr3, %sm3
  %gh3  = bitcast <4 x i32> %gs3 to <8 x half>
  %w3   = call <8 x half> @w6_scale8_f16(<8 x half> %gh3, float %db_hi, float 0.0)

  %wb1  = shufflevector <8 x half> %w2, <8 x half> %w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 16
  %xa1  = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1)
  %sacc_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1, <16 x half> %wb1, <8 x float> %sacc_1)
  %ib_n  = add i32 %ib, 1
  %smore = icmp ult i32 %ib_n, 8
  br i1 %smore, label %sloop, label %bloop_end

bloop_end:
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit

do_store:
  %has_wa  = icmp ne ptr addrspace(1) %w_arr, null
  %b_0 = add i32 %half, 0
  %bok_0 = icmp ult i32 %b_0, %B
  br i1 %bok_0, label %st_0, label %st_n0
st_0:
  %v_0 = extractelement <8 x float> %sacc_2, i32 0
  %b64_0 = zext i32 %b_0 to i64
  br i1 %has_wa, label %lw_0, label %nw_0
lw_0:
  %pw_0 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_0
  %wv_0 = load float, ptr addrspace(1) %pw_0, align 4
  br label %nw_0
nw_0:
  %w_0  = phi float [ %wv_0, %lw_0 ], [ 1.0, %st_0 ]
  %sc_0 = fmul float %v_0, %w_0
  %pti_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_0
  %di_0  = load i32, ptr addrspace(1) %pti_0, align 4
  %di64_0 = zext i32 %di_0 to i64
  %yo_0  = mul i64 %di64_0, %M64
  %yi_0  = add i64 %yo_0, %row64
  %py_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  %_at_0 = atomicrmw fadd ptr addrspace(1) %py_0, float %sc_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n0
st_n0:
  %b_1 = add i32 %half, 2
  %bok_1 = icmp ult i32 %b_1, %B
  br i1 %bok_1, label %st_1, label %st_n1
st_1:
  %v_1 = extractelement <8 x float> %sacc_2, i32 1
  %b64_1 = zext i32 %b_1 to i64
  br i1 %has_wa, label %lw_1, label %nw_1
lw_1:
  %pw_1 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_1
  %wv_1 = load float, ptr addrspace(1) %pw_1, align 4
  br label %nw_1
nw_1:
  %w_1  = phi float [ %wv_1, %lw_1 ], [ 1.0, %st_1 ]
  %sc_1 = fmul float %v_1, %w_1
  %pti_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_1
  %di_1  = load i32, ptr addrspace(1) %pti_1, align 4
  %di64_1 = zext i32 %di_1 to i64
  %yo_1  = mul i64 %di64_1, %M64
  %yi_1  = add i64 %yo_1, %row64
  %py_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  %_at_1 = atomicrmw fadd ptr addrspace(1) %py_1, float %sc_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n1
st_n1:
  %b_2 = add i32 %half, 4
  %bok_2 = icmp ult i32 %b_2, %B
  br i1 %bok_2, label %st_2, label %st_n2
st_2:
  %v_2 = extractelement <8 x float> %sacc_2, i32 2
  %b64_2 = zext i32 %b_2 to i64
  br i1 %has_wa, label %lw_2, label %nw_2
lw_2:
  %pw_2 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_2
  %wv_2 = load float, ptr addrspace(1) %pw_2, align 4
  br label %nw_2
nw_2:
  %w_2  = phi float [ %wv_2, %lw_2 ], [ 1.0, %st_2 ]
  %sc_2 = fmul float %v_2, %w_2
  %pti_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_2
  %di_2  = load i32, ptr addrspace(1) %pti_2, align 4
  %di64_2 = zext i32 %di_2 to i64
  %yo_2  = mul i64 %di64_2, %M64
  %yi_2  = add i64 %yo_2, %row64
  %py_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  %_at_2 = atomicrmw fadd ptr addrspace(1) %py_2, float %sc_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n2
st_n2:
  %b_3 = add i32 %half, 6
  %bok_3 = icmp ult i32 %b_3, %B
  br i1 %bok_3, label %st_3, label %st_n3
st_3:
  %v_3 = extractelement <8 x float> %sacc_2, i32 3
  %b64_3 = zext i32 %b_3 to i64
  br i1 %has_wa, label %lw_3, label %nw_3
lw_3:
  %pw_3 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_3
  %wv_3 = load float, ptr addrspace(1) %pw_3, align 4
  br label %nw_3
nw_3:
  %w_3  = phi float [ %wv_3, %lw_3 ], [ 1.0, %st_3 ]
  %sc_3 = fmul float %v_3, %w_3
  %pti_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_3
  %di_3  = load i32, ptr addrspace(1) %pti_3, align 4
  %di64_3 = zext i32 %di_3 to i64
  %yo_3  = mul i64 %di64_3, %M64
  %yi_3  = add i64 %yo_3, %row64
  %py_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  %_at_3 = atomicrmw fadd ptr addrspace(1) %py_3, float %sc_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n3
st_n3:
  %b_4 = add i32 %half, 8
  %bok_4 = icmp ult i32 %b_4, %B
  br i1 %bok_4, label %st_4, label %st_n4
st_4:
  %v_4 = extractelement <8 x float> %sacc_2, i32 4
  %b64_4 = zext i32 %b_4 to i64
  br i1 %has_wa, label %lw_4, label %nw_4
lw_4:
  %pw_4 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_4
  %wv_4 = load float, ptr addrspace(1) %pw_4, align 4
  br label %nw_4
nw_4:
  %w_4  = phi float [ %wv_4, %lw_4 ], [ 1.0, %st_4 ]
  %sc_4 = fmul float %v_4, %w_4
  %pti_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_4
  %di_4  = load i32, ptr addrspace(1) %pti_4, align 4
  %di64_4 = zext i32 %di_4 to i64
  %yo_4  = mul i64 %di64_4, %M64
  %yi_4  = add i64 %yo_4, %row64
  %py_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  %_at_4 = atomicrmw fadd ptr addrspace(1) %py_4, float %sc_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n4
st_n4:
  %b_5 = add i32 %half, 10
  %bok_5 = icmp ult i32 %b_5, %B
  br i1 %bok_5, label %st_5, label %st_n5
st_5:
  %v_5 = extractelement <8 x float> %sacc_2, i32 5
  %b64_5 = zext i32 %b_5 to i64
  br i1 %has_wa, label %lw_5, label %nw_5
lw_5:
  %pw_5 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_5
  %wv_5 = load float, ptr addrspace(1) %pw_5, align 4
  br label %nw_5
nw_5:
  %w_5  = phi float [ %wv_5, %lw_5 ], [ 1.0, %st_5 ]
  %sc_5 = fmul float %v_5, %w_5
  %pti_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_5
  %di_5  = load i32, ptr addrspace(1) %pti_5, align 4
  %di64_5 = zext i32 %di_5 to i64
  %yo_5  = mul i64 %di64_5, %M64
  %yi_5  = add i64 %yo_5, %row64
  %py_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  %_at_5 = atomicrmw fadd ptr addrspace(1) %py_5, float %sc_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n5
st_n5:
  %b_6 = add i32 %half, 12
  %bok_6 = icmp ult i32 %b_6, %B
  br i1 %bok_6, label %st_6, label %st_n6
st_6:
  %v_6 = extractelement <8 x float> %sacc_2, i32 6
  %b64_6 = zext i32 %b_6 to i64
  br i1 %has_wa, label %lw_6, label %nw_6
lw_6:
  %pw_6 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_6
  %wv_6 = load float, ptr addrspace(1) %pw_6, align 4
  br label %nw_6
nw_6:
  %w_6  = phi float [ %wv_6, %lw_6 ], [ 1.0, %st_6 ]
  %sc_6 = fmul float %v_6, %w_6
  %pti_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_6
  %di_6  = load i32, ptr addrspace(1) %pti_6, align 4
  %di64_6 = zext i32 %di_6 to i64
  %yo_6  = mul i64 %di64_6, %M64
  %yi_6  = add i64 %yo_6, %row64
  %py_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  %_at_6 = atomicrmw fadd ptr addrspace(1) %py_6, float %sc_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n6
st_n6:
  %b_7 = add i32 %half, 14
  %bok_7 = icmp ult i32 %b_7, %B
  br i1 %bok_7, label %st_7, label %st_n7
st_7:
  %v_7 = extractelement <8 x float> %sacc_2, i32 7
  %b64_7 = zext i32 %b_7 to i64
  br i1 %has_wa, label %lw_7, label %nw_7
lw_7:
  %pw_7 = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b64_7
  %wv_7 = load float, ptr addrspace(1) %pw_7, align 4
  br label %nw_7
nw_7:
  %w_7  = phi float [ %wv_7, %lw_7 ], [ 1.0, %st_7 ]
  %sc_7 = fmul float %v_7, %w_7
  %pti_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b64_7
  %di_7  = load i32, ptr addrspace(1) %pti_7, align 4
  %di64_7 = zext i32 %di_7 to i64
  %yo_7  = mul i64 %di64_7, %M64
  %yi_7  = add i64 %yo_7, %row64
  %py_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  %_at_7 = atomicrmw fadd ptr addrspace(1) %py_7, float %sc_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %st_n7
st_n7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_engram_apply_w32 — 1-launch GPU Engram RMSNorm + Gated Residual
; Grid: B * 4 * 32 threads, WG = 32 (1 Wave32 per (token b, stream s))
; ============================================================================
define amdgpu_kernel void @ds41_engram_apply_w32(
    ptr addrspace(1) noalias %inpL,            ; [B, 4, D] f32 (in-place)
    ptr addrspace(1) noalias readonly %ekv,    ; [B, 5, D] f32
    ptr addrspace(1) noalias readonly %egate,  ; [4, D] f32
    i32 %D, float %eps) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = lshr i32 %gid, 2
  %s    = and i32 %gid, 3
  %b64  = zext i32 %b to i64
  %s64  = zext i32 %s to i64
  %D64  = zext i32 %D to i64
  %D4   = shl i64 %D64, 2
  %D5   = mul i64 %D64, 5
  %xs_b = mul i64 %b64, %D4
  %xs_s = mul i64 %s64, %D64
  %xs_o = add i64 %xs_b, %xs_s
  %xs   = getelementptr inbounds float, ptr addrspace(1) %inpL, i64 %xs_o
  %ek_b = mul i64 %b64, %D5
  %ks_o = add i64 %ek_b, %xs_s
  %ks   = getelementptr inbounds float, ptr addrspace(1) %ekv, i64 %ks_o
  %vl_o = add i64 %ek_b, %D4
  %val  = getelementptr inbounds float, ptr addrspace(1) %ekv, i64 %vl_o
  %eg   = getelementptr inbounds float, ptr addrspace(1) %egate, i64 %xs_s
  %nvec = lshr i32 %D, 2
  br label %pass1

pass1:
  %vi  = phi i32 [ %lane, %entry ], [ %vi_n, %pass1 ]
  %sx  = phi float [ 0.0, %entry ], [ %sx_n, %pass1 ]
  %sk  = phi float [ 0.0, %entry ], [ %sk_n, %pass1 ]
  %dot = phi float [ 0.0, %entry ], [ %dot_n, %pass1 ]
  %vi64 = zext i32 %vi to i64
  %off4 = shl i64 %vi64, 2
  %px = getelementptr inbounds float, ptr addrspace(1) %xs, i64 %off4
  %pk = getelementptr inbounds float, ptr addrspace(1) %ks, i64 %off4
  %pg = getelementptr inbounds float, ptr addrspace(1) %eg, i64 %off4
  %xv = load <4 x float>, ptr addrspace(1) %px, align 16
  %kv = load <4 x float>, ptr addrspace(1) %pk, align 16
  %gv = load <4 x float>, ptr addrspace(1) %pg, align 16
  %x2 = fmul <4 x float> %xv, %xv
  %k2 = fmul <4 x float> %kv, %kv
  %xk = fmul <4 x float> %xv, %kv
  %xkg = fmul <4 x float> %xk, %gv
  %x2_0 = extractelement <4 x float> %x2, i32 0
  %x2_1 = extractelement <4 x float> %x2, i32 1
  %x2_2 = extractelement <4 x float> %x2, i32 2
  %x2_3 = extractelement <4 x float> %x2, i32 3
  %x2_01 = fadd float %x2_0, %x2_1
  %x2_23 = fadd float %x2_2, %x2_3
  %x2_s  = fadd float %x2_01, %x2_23
  %sx_n  = fadd float %sx, %x2_s
  %k2_0 = extractelement <4 x float> %k2, i32 0
  %k2_1 = extractelement <4 x float> %k2, i32 1
  %k2_2 = extractelement <4 x float> %k2, i32 2
  %k2_3 = extractelement <4 x float> %k2, i32 3
  %k2_01 = fadd float %k2_0, %k2_1
  %k2_23 = fadd float %k2_2, %k2_3
  %k2_s  = fadd float %k2_01, %k2_23
  %sk_n  = fadd float %sk, %k2_s
  %d0 = extractelement <4 x float> %xkg, i32 0
  %d1 = extractelement <4 x float> %xkg, i32 1
  %d2 = extractelement <4 x float> %xkg, i32 2
  %d3 = extractelement <4 x float> %xkg, i32 3
  %d01 = fadd float %d0, %d1
  %d23 = fadd float %d2, %d3
  %ds  = fadd float %d01, %d23
  %dot_n = fadd float %dot, %ds
  %vi_n = add i32 %vi, 32
  %m1   = icmp ult i32 %vi_n, %nvec
  br i1 %m1, label %pass1, label %calc_g

calc_g:
  %sx_t  = call float @w8_wave32_sum_f32(float %sx_n)
  %sk_t  = call float @w8_wave32_sum_f32(float %sk_n)
  %dt_t  = call float @w8_wave32_sum_f32(float %dot_n)
  %Df    = uitofp i32 %D to float
  %invD  = fdiv float 1.0, %Df
  %mx    = call float @llvm.fma.f32(float %sx_t, float %invD, float %eps)
  %mk    = call float @llvm.fma.f32(float %sk_t, float %invD, float %eps)
  %rx    = call float @llvm.sqrt.f32(float %mx)
  %rk    = call float @llvm.sqrt.f32(float %mk)
  %ix    = fdiv float 1.0, %rx
  %ik    = fdiv float 1.0, %rk
  %sqD   = call float @llvm.sqrt.f32(float %Df)
  %isqD  = fdiv float 1.0, %sqD
  %ixk   = fmul float %ix, %ik
  %sc_d  = fmul float %ixk, %isqD
  %df    = fmul float %dt_t, %sc_d
  %adf   = call float @llvm.fabs.f32(float %df)
  %adf_c = call float @llvm.maxnum.f32(float %adf, float 0x3EB0C6F7A0000000) ; 1e-6
  %mag   = call float @llvm.sqrt.f32(float %adf_c)
  %isneg = fcmp olt float %df, 0.0
  %nmag  = fneg float %mag
  %smag  = select i1 %isneg, float %nmag, float %mag
  %nsm   = fneg float %smag
  %nsm2  = fmul float %nsm, 0x3FF7154760000000
  %ex    = call float @llvm.exp2.f32(float %nsm2)
  %den   = fadd float 1.0, %ex
  %g     = fdiv float 1.0, %den
  %gi0   = insertelement <4 x float> poison, float %g, i32 0
  %gv4   = shufflevector <4 x float> %gi0, <4 x float> poison, <4 x i32> zeroinitializer
  br label %pass2

pass2:
  %wi   = phi i32 [ %lane, %calc_g ], [ %wi_n, %pass2 ]
  %wi64 = zext i32 %wi to i64
  %wo4  = shl i64 %wi64, 2
  %px2  = getelementptr inbounds float, ptr addrspace(1) %xs,  i64 %wo4
  %pv2  = getelementptr inbounds float, ptr addrspace(1) %val, i64 %wo4
  %xv2  = load <4 x float>, ptr addrspace(1) %px2, align 16
  %vv2  = load <4 x float>, ptr addrspace(1) %pv2, align 16
  %res2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %gv4, <4 x float> %vv2, <4 x float> %xv2)
  store <4 x float> %res2, ptr addrspace(1) %px2, align 16
  %wi_n = add i32 %wi, 32
  %m2   = icmp ult i32 %wi_n, %nvec
  br i1 %m2, label %pass2, label %exit

exit:
  ret void
}


; ============================================================================
; ds41_comp_kv_blend_batch_w32 — 1-launch GPU Ratio-2 Softmax Blend for n_pairs
; Grid: n_pairs * 256 threads, WG = 256 (handles d_head <= 512 via 2 elems/lane)
; ============================================================================
define amdgpu_kernel void @ds41_comp_kv_blend_batch_w32(
    ptr addrspace(1) noalias readonly %pend_kv,
    ptr addrspace(1) noalias readonly %pend_sc,
    ptr addrspace(1) noalias readonly %cur_kv,   ; [B, d_head]
    ptr addrspace(1) noalias readonly %cur_sc,   ; [B, d_head]
    ptr addrspace(1) noalias %out_kv,            ; [n_pairs, d_head] contiguous
    i32 %has_pend, i32 %d_head) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %p   = call i32 @llvm.amdgcn.workgroup.id.x()
  %p64 = zext i32 %p to i64
  %D64 = zext i32 %d_head to i64
  %is_p0 = icmp eq i32 %p, 0
  %hp    = icmp ne i32 %has_pend, 0
  %use_p = and i1 %is_p0, %hp
  br i1 %use_p, label %from_pend, label %from_cur

from_pend:
  br label %blend_prep

from_cur:
  %p2   = shl i32 %p, 1
  %ia   = sub i32 %p2, %has_pend
  %ib   = add i32 %ia, 1
  %ia64 = zext i32 %ia to i64
  %ib64 = zext i32 %ib to i64
  %oa   = mul i64 %ia64, %D64
  %ob   = mul i64 %ib64, %D64
  %cka  = getelementptr inbounds float, ptr addrspace(1) %cur_kv, i64 %oa
  %csa  = getelementptr inbounds float, ptr addrspace(1) %cur_sc, i64 %oa
  %ckb  = getelementptr inbounds float, ptr addrspace(1) %cur_kv, i64 %ob
  %csb  = getelementptr inbounds float, ptr addrspace(1) %cur_sc, i64 %ob
  br label %blend_prep

blend_prep:
  %pa = phi ptr addrspace(1) [ %pend_kv, %from_pend ], [ %cka, %from_cur ]
  %sa = phi ptr addrspace(1) [ %pend_sc, %from_pend ], [ %csa, %from_cur ]
  %pb = phi ptr addrspace(1) [ %cur_kv,  %from_pend ], [ %ckb, %from_cur ]
  %sb = phi ptr addrspace(1) [ %cur_sc,  %from_pend ], [ %csb, %from_cur ]
  %oo = mul i64 %p64, %D64
  %po = getelementptr inbounds float, ptr addrspace(1) %out_kv, i64 %oo
  br label %loop

loop:
  %i = phi i32 [ %tid, %blend_prep ], [ %i_n, %work ]
  %ok = icmp ult i32 %i, %d_head
  br i1 %ok, label %work, label %exit

work:
  %i64 = zext i32 %i to i64
  %ppa = getelementptr inbounds float, ptr addrspace(1) %pa, i64 %i64
  %psa = getelementptr inbounds float, ptr addrspace(1) %sa, i64 %i64
  %ppb = getelementptr inbounds float, ptr addrspace(1) %pb, i64 %i64
  %psb = getelementptr inbounds float, ptr addrspace(1) %sb, i64 %i64
  %va  = load float, ptr addrspace(1) %ppa, align 4
  %vsa = load float, ptr addrspace(1) %psa, align 4
  %vb  = load float, ptr addrspace(1) %ppb, align 4
  %vsb = load float, ptr addrspace(1) %psb, align 4
  %mx  = call float @llvm.maxnum.f32(float %vsa, float %vsb)
  %da  = fsub float %vsa, %mx
  %db  = fsub float %vsb, %mx
  %da2 = fmul float %da, 0x3FF7154760000000
  %db2 = fmul float %db, 0x3FF7154760000000
  %ea  = call float @llvm.exp2.f32(float %da2)
  %eb  = call float @llvm.exp2.f32(float %db2)
  %den = fadd float %ea, %eb
  %wa  = fdiv float %ea, %den
  %wb  = fsub float 1.0, %wa
  %p0  = fmul float %wa, %va
  %out = call float @llvm.fma.f32(float %wb, float %vb, float %p0)
  %pdo = getelementptr inbounds float, ptr addrspace(1) %po, i64 %i64
  store float %out, ptr addrspace(1) %pdo, align 4
  %i_n = add i32 %i, 256
  br label %loop

exit:
  ret void
}


; ============================================================================
; ds41_comp_kv_pack_rope_w32 — 1-launch YaRN RoPE + Pack into kv_comp[640]
; Grid: n_emit * 2 * 32 threads, WG = 32
;   wave 2*p   -> copies kv_in[p, 0..511] to kv_comp[(base+p)*640 + 0..511], YaRN RoPE on 448..511
;   wave 2*p+1 -> copies ik_in[p, 0..127] to kv_comp[(base+p)*640 + 512..639], YaRN RoPE on 64..127
;   pos(p) = emit_pos0 + p * ratio
; ============================================================================
define amdgpu_kernel void @ds41_comp_kv_pack_rope_w32(
    ptr addrspace(1) noalias readonly %kv_in,    ; [n_emit, 512] f32
    ptr addrspace(1) noalias readonly %ik_in,    ; [n_emit, 128] f32
    ptr addrspace(1) noalias %kv_comp,           ; [max_ctx, 640] f32
    i32 %base_len, i32 %emit_pos0, i32 %ratio,
    float %freq_base, i32 %use_yarn, float %yarn_factor,
    float %yarn_low, float %yarn_high, float %yarn_mscale) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %p    = lshr i32 %gid, 1
  %is_ik = and i32 %gid, 1
  %p64  = zext i32 %p to i64
  %row_idx = add i32 %base_len, %p
  %r64  = zext i32 %row_idx to i64
  %coff = mul i64 %r64, 640
  %pr   = mul i32 %p, %ratio
  %pos  = add i32 %emit_pos0, %pr
  %posf = uitofp i32 %pos to float

  ; Compute YaRN RoPE cos/sin for pair = lane (0..31 -> 64 dims)
  %l2   = shl i32 %lane, 1
  %l2f  = uitofp i32 %l2 to float
  %exp_arg = fdiv float %l2f, 64.0
  %log2_fb = call float @llvm.log2.f32(float %freq_base)
  %neg_el  = fmul float %exp_arg, %log2_fb
  %neg_e   = fneg float %neg_el
  %freq0   = call float @llvm.exp2.f32(float %neg_e)
  %uy      = icmp ne i32 %use_yarn, 0
  br i1 %uy, label %do_yarn, label %no_yarn

do_yarn:
  %f_ext = fdiv float %freq0, %yarn_factor
  %lf    = uitofp i32 %lane to float
  %num   = fsub float %lf, %yarn_low
  %den0  = fsub float %yarn_high, %yarn_low
  %den   = call float @llvm.maxnum.f32(float %den0, float 0x3F50624DE0000000) ; 1e-3
  %r0    = fdiv float %num, %den
  %r1    = call float @llvm.maxnum.f32(float %r0, float 0.0)
  %r2    = fcmp olt float %r1, 1.0
  %ramp  = select i1 %r2, float %r1, float 1.0
  %one_m = fsub float 1.0, %ramp
  %fa    = fmul float %f_ext, %ramp
  %fy    = call float @llvm.fma.f32(float %freq0, float %one_m, float %fa)
  br label %got_freq

no_yarn:
  br label %got_freq

got_freq:
  %freq   = phi float [ %fy, %do_yarn ], [ %freq0, %no_yarn ]
  %mscale = phi float [ %yarn_mscale, %do_yarn ], [ 1.0, %no_yarn ]
  %ang    = fmul float %posf, %freq
  %cv0    = call float @llvm.cos.f32(float %ang)
  %sv0    = call float @llvm.sin.f32(float %ang)
  %cv     = fmul float %cv0, %mscale
  %sv     = fmul float %sv0, %mscale

  %ik_flag = icmp ne i32 %is_ik, 0
  br i1 %ik_flag, label %do_ik, label %do_kv

do_kv:
  %kvo   = shl i64 %p64, 9
  %src_k = getelementptr inbounds float, ptr addrspace(1) %kv_in, i64 %kvo
  %dst_k = getelementptr inbounds float, ptr addrspace(1) %kv_comp, i64 %coff
  ; Copy nope 0..447 (14 * 32)
  br label %kv_copy

kv_copy:
  %ci = phi i32 [ %lane, %do_kv ], [ %ci_n, %kv_copy ]
  %ci64 = zext i32 %ci to i64
  %ps_c = getelementptr inbounds float, ptr addrspace(1) %src_k, i64 %ci64
  %pd_c = getelementptr inbounds float, ptr addrspace(1) %dst_k, i64 %ci64
  %vc   = load float, ptr addrspace(1) %ps_c, align 4
  store float %vc, ptr addrspace(1) %pd_c, align 4
  %ci_n = add i32 %ci, 32
  %cm   = icmp ult i32 %ci_n, 448
  br i1 %cm, label %kv_copy, label %kv_rope

kv_rope:
  %i0_k  = add i32 448, %l2
  %i1_k  = add i32 %i0_k, 1
  %i0k64 = zext i32 %i0_k to i64
  %i1k64 = zext i32 %i1_k to i64
  %ps0_k = getelementptr inbounds float, ptr addrspace(1) %src_k, i64 %i0k64
  %ps1_k = getelementptr inbounds float, ptr addrspace(1) %src_k, i64 %i1k64
  %x0_k  = load float, ptr addrspace(1) %ps0_k, align 4
  %x1_k  = load float, ptr addrspace(1) %ps1_k, align 4
  %nsv_k = fneg float %sv
  %t0_k  = fmul float %x0_k, %cv
  %y0_k  = call float @llvm.fma.f32(float %x1_k, float %nsv_k, float %t0_k)
  %t1_k  = fmul float %x0_k, %sv
  %y1_k  = call float @llvm.fma.f32(float %x1_k, float %cv, float %t1_k)
  %pd0_k = getelementptr inbounds float, ptr addrspace(1) %dst_k, i64 %i0k64
  %pd1_k = getelementptr inbounds float, ptr addrspace(1) %dst_k, i64 %i1k64
  store float %y0_k, ptr addrspace(1) %pd0_k, align 4
  store float %y1_k, ptr addrspace(1) %pd1_k, align 4
  br label %exit

do_ik:
  %iko   = shl i64 %p64, 7
  %src_i = getelementptr inbounds float, ptr addrspace(1) %ik_in, i64 %iko
  %dio   = add i64 %coff, 512
  %dst_i = getelementptr inbounds float, ptr addrspace(1) %kv_comp, i64 %dio
  ; Copy nope 0..63 (2 * 32)
  %l64   = zext i32 %lane to i64
  %l32   = add i64 %l64, 32
  %psi0  = getelementptr inbounds float, ptr addrspace(1) %src_i, i64 %l64
  %psi1  = getelementptr inbounds float, ptr addrspace(1) %src_i, i64 %l32
  %vi0   = load float, ptr addrspace(1) %psi0, align 4
  %vi1   = load float, ptr addrspace(1) %psi1, align 4
  %pdi0  = getelementptr inbounds float, ptr addrspace(1) %dst_i, i64 %l64
  %pdi1  = getelementptr inbounds float, ptr addrspace(1) %dst_i, i64 %l32
  store float %vi0, ptr addrspace(1) %pdi0, align 4
  store float %vi1, ptr addrspace(1) %pdi1, align 4
  ; RoPE 64..127
  %i0_i  = add i32 64, %l2
  %i1_i  = add i32 %i0_i, 1
  %i0i64 = zext i32 %i0_i to i64
  %i1i64 = zext i32 %i1_i to i64
  %ps0_i = getelementptr inbounds float, ptr addrspace(1) %src_i, i64 %i0i64
  %ps1_i = getelementptr inbounds float, ptr addrspace(1) %src_i, i64 %i1i64
  %x0_i  = load float, ptr addrspace(1) %ps0_i, align 4
  %x1_i  = load float, ptr addrspace(1) %ps1_i, align 4
  %nsv_i = fneg float %sv
  %t0_i  = fmul float %x0_i, %cv
  %y0_i  = call float @llvm.fma.f32(float %x1_i, float %nsv_i, float %t0_i)
  %t1_i  = fmul float %x0_i, %sv
  %y1_i  = call float @llvm.fma.f32(float %x1_i, float %cv, float %t1_i)
  %pd0_i = getelementptr inbounds float, ptr addrspace(1) %dst_i, i64 %i0i64
  %pd1_i = getelementptr inbounds float, ptr addrspace(1) %dst_i, i64 %i1i64
  store float %y0_i, ptr addrspace(1) %pd0_i, align 4
  store float %y1_i, ptr addrspace(1) %pd1_i, align 4
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_mla_prefill_w32 — 1-launch Causal MLA for ALL B tokens x H heads!
; Grid: B * local_n_head * 32 threads, WG = 32
;   gid = b * local_n_head + h
;   Raw SWA-128 window in swa_lin[0 .. n_prev+B-1]:
;     total_pos = n_prev + b + 1
;     n_raw     = min(total_pos, 128)
;     raw_start = max(0, total_pos - 128)
;   Compressed KV (when use_comp != 0):
;     n_comp_b  = base_ncomp + (has_pend + b + 1) / ratio
;     if n_comp_b <= topk_k: attend directly to kv_comp[0 .. n_comp_b - 1]
;     else: attend to kv_comp[topk_arr[b * topk_k + tc]] for tc = 0 .. topk_k - 1
; ============================================================================
define amdgpu_kernel void @ds41_mla_prefill_w32(
    ptr addrspace(1) noalias readonly %q,        ; [B, local_n_head, 512] f32
    ptr addrspace(1) noalias readonly %swa_lin,  ; [n_prev + B, 512] f32
    ptr addrspace(1) noalias readonly %k_comp,   ; [max_ctx, 640] f32
    ptr addrspace(1) noalias readonly %topk_arr, ; [B, topk_k] i32 (only read when n_comp_b > topk_k)
    ptr addrspace(1) noalias readonly %sinks,    ; [local_n_head] f32
    ptr addrspace(1) noalias %out,               ; [B, local_n_head, 512] f32
    i32 %local_n_head, i32 %n_prev,
    i32 %use_comp, i32 %base_ncomp, i32 %has_pend, i32 %ratio, i32 %topk_k,
    float %kq_scale) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = udiv i32 %gid, %local_n_head
  %h    = urem i32 %gid, %local_n_head
  %gid64 = zext i32 %gid to i64
  %h64  = zext i32 %h to i64
  %qoff = shl i64 %gid64, 9
  %qh   = getelementptr inbounds float, ptr addrspace(1) %q, i64 %qoff
  %oh   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %qoff

  %psink = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %h64
  %sink  = load float, ptr addrspace(1) %psink, align 4

  ; Exact causal raw SWA-128 slice inside swa_lin
  %np_b = add i32 %n_prev, %b
  %tpos = add i32 %np_b, 1
  %gt128 = icmp ugt i32 %tpos, 128
  %n_raw = select i1 %gt128, i32 128, i32 %tpos
  %rs_sub = sub i32 %tpos, 128
  %raw_start = select i1 %gt128, i32 %rs_sub, i32 0
  %rs64 = zext i32 %raw_start to i64
  %rsoff = shl i64 %rs64, 9
  %k_raw = getelementptr inbounds float, ptr addrspace(1) %swa_lin, i64 %rsoff

  ; Exact causal compressed KV count for token b
  %uc_flag = icmp ne i32 %use_comp, 0
  br i1 %uc_flag, label %calc_comp, label %no_comp

calc_comp:
  %hb1  = add i32 %has_pend, %b
  %hb2  = add i32 %hb1, 1
  %inc  = udiv i32 %hb2, %ratio
  %ncb  = add i32 %base_ncomp, %inc
  %need_tk = icmp ugt i32 %ncb, %topk_k
  %ns_c = select i1 %need_tk, i32 %topk_k, i32 %ncb
  %b64  = zext i32 %b to i64
  %tk64 = zext i32 %topk_k to i64
  %tk_o = mul i64 %b64, %tk64
  %tk_p = getelementptr inbounds i32, ptr addrspace(1) %topk_arr, i64 %tk_o
  br label %load_q

no_comp:
  br label %load_q

load_q:
  %n_sel  = phi i32 [ %ns_c, %calc_comp ], [ 0, %no_comp ]
  %use_tk = phi i1  [ %need_tk, %calc_comp ], [ false, %no_comp ]
  %tk_row = phi ptr addrspace(1) [ %tk_p, %calc_comp ], [ %topk_arr, %no_comp ]

  %lane4    = shl i32 %lane, 2
  %lane4_64 = zext i32 %lane4 to i64
  %pq0 = getelementptr inbounds float, ptr addrspace(1) %qh, i64 %lane4_64
  %pq1 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 128
  %pq2 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 256
  %pq3 = getelementptr inbounds float, ptr addrspace(1) %pq0, i64 384
  %qv0 = load <4 x float>, ptr addrspace(1) %pq0, align 16
  %qv1 = load <4 x float>, ptr addrspace(1) %pq1, align 16
  %qv2 = load <4 x float>, ptr addrspace(1) %pq2, align 16
  %qv3 = load <4 x float>, ptr addrspace(1) %pq3, align 16

  %tot_kv = add i32 %n_raw, %n_sel
  %has_kv = icmp ugt i32 %tot_kv, 0
  br i1 %has_kv, label %kv_loop, label %finalize

kv_loop:
  %t  = phi i32        [ 0, %load_q ],           [ %t_next, %kv_loop_end ]
  %m  = phi float      [ %sink, %load_q ],       [ %m_new,  %kv_loop_end ]
  %l  = phi float      [ 1.0, %load_q ],         [ %l_new,  %kv_loop_end ]
  %o0 = phi <4 x float> [ zeroinitializer, %load_q ], [ %o0_n, %kv_loop_end ]
  %o1 = phi <4 x float> [ zeroinitializer, %load_q ], [ %o1_n, %kv_loop_end ]
  %o2 = phi <4 x float> [ zeroinitializer, %load_q ], [ %o2_n, %kv_loop_end ]
  %o3 = phi <4 x float> [ zeroinitializer, %load_q ], [ %o3_n, %kv_loop_end ]

  %is_raw = icmp ult i32 %t, %n_raw
  br i1 %is_raw, label %ptr_raw, label %ptr_comp

ptr_raw:
  %tr64 = zext i32 %t to i64
  %roff = shl i64 %tr64, 9
  %kr   = getelementptr inbounds float, ptr addrspace(1) %k_raw, i64 %roff
  br label %kv_loop_end

ptr_comp:
  %tc = sub i32 %t, %n_raw
  br i1 %use_tk, label %comp_tk, label %comp_dir

comp_tk:
  %tc64 = zext i32 %tc to i64
  %ptk  = getelementptr inbounds i32, ptr addrspace(1) %tk_row, i64 %tc64
  %cid_t = load i32, ptr addrspace(1) %ptk, align 4
  br label %comp_addr

comp_dir:
  br label %comp_addr

comp_addr:
  %cid   = phi i32 [ %cid_t, %comp_tk ], [ %tc, %comp_dir ]
  %cid64 = zext i32 %cid to i64
  %coff  = mul i64 %cid64, 640
  %kc    = getelementptr inbounds float, ptr addrspace(1) %k_comp, i64 %coff
  br label %kv_loop_end

kv_loop_end:
  %kptr = phi ptr addrspace(1) [ %kr, %ptr_raw ], [ %kc, %comp_addr ]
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

  %s_sum = call float @w8_wave32_sum_f32(float %dot)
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

  %o0a  = fmul <4 x float> %o0, %av
  %o0_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv0, <4 x float> %o0a)
  %o1a  = fmul <4 x float> %o1, %av
  %o1_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv1, <4 x float> %o1a)
  %o2a  = fmul <4 x float> %o2, %av
  %o2_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv2, <4 x float> %o2a)
  %o3a  = fmul <4 x float> %o3, %av
  %o3_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %pv, <4 x float> %kv3, <4 x float> %o3a)

  %t_next = add i32 %t, 1
  %t_more = icmp ult i32 %t_next, %tot_kv
  br i1 %t_more, label %kv_loop, label %finalize

finalize:
  %l_fin  = phi float       [ 1.0, %load_q ],            [ %l_new, %kv_loop_end ]
  %o0_fin = phi <4 x float> [ zeroinitializer, %load_q ], [ %o0_n, %kv_loop_end ]
  %o1_fin = phi <4 x float> [ zeroinitializer, %load_q ], [ %o1_n, %kv_loop_end ]
  %o2_fin = phi <4 x float> [ zeroinitializer, %load_q ], [ %o2_n, %kv_loop_end ]
  %o3_fin = phi <4 x float> [ zeroinitializer, %load_q ], [ %o3_n, %kv_loop_end ]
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
; ds41_indexer_score_batch_w32 — 1-launch Batched 32-Head Lightning Indexer
; Grid: B * max_ncomp * 32 threads, WG = 32 (gid = b * max_ncomp + c)
; ============================================================================
define amdgpu_kernel void @ds41_indexer_score_batch_w32(
    ptr addrspace(1) noalias readonly %iq_b,     ; [B, 32, 128] f32
    ptr addrspace(1) noalias readonly %k_comp,   ; [max_ncomp, 640] f32 (ik at +512)
    ptr addrspace(1) noalias readonly %iw_b,     ; [B, 32] f32
    ptr addrspace(1) noalias %scores_b,          ; [B, max_ncomp] f32
    i32 %max_ncomp, i32 %base_ncomp, i32 %has_pend, i32 %ratio) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = udiv i32 %gid, %max_ncomp
  %c    = urem i32 %gid, %max_ncomp
  %hb1  = add i32 %has_pend, %b
  %hb2  = add i32 %hb1, 1
  %inc  = udiv i32 %hb2, %ratio
  %ncb  = add i32 %base_ncomp, %inc
  %valid = icmp ult i32 %c, %ncb
  %gid64 = zext i32 %gid to i64
  %pout  = getelementptr inbounds float, ptr addrspace(1) %scores_b, i64 %gid64
  br i1 %valid, label %prep, label %masked

masked:
  %is0m = icmp eq i32 %lane, 0
  br i1 %is0m, label %st_m, label %exit
st_m:
  store float 0xC6293E5940000000, ptr addrspace(1) %pout, align 4 ; -1e30f
  br label %exit

prep:
  %b64   = zext i32 %b to i64
  %c64   = zext i32 %c to i64
  %iq_o  = shl i64 %b64, 12         ; b * 4096
  %iq_p  = getelementptr inbounds float, ptr addrspace(1) %iq_b, i64 %iq_o
  %iw_o  = shl i64 %b64, 5          ; b * 32
  %iw_p  = getelementptr inbounds float, ptr addrspace(1) %iw_b, i64 %iw_o
  %coff  = mul i64 %c64, 640
  %ikoff = add i64 %coff, 512
  %ik    = getelementptr inbounds float, ptr addrspace(1) %k_comp, i64 %ikoff
  %l4    = shl i32 %lane, 2
  %l4_64 = zext i32 %l4 to i64
  %pik   = getelementptr inbounds float, ptr addrspace(1) %ik, i64 %l4_64
  %ikv   = load <4 x float>, ptr addrspace(1) %pik, align 16
  br label %hloop

hloop:
  %h    = phi i32 [ 0, %prep ], [ %h_next, %hloop ]
  %stot = phi float [ 0.0, %prep ], [ %stot_n, %hloop ]
  %h64  = zext i32 %h to i64
  %hoff = shl i64 %h64, 7
  %qoff = add i64 %hoff, %l4_64
  %piq  = getelementptr inbounds float, ptr addrspace(1) %iq_p, i64 %qoff
  %iqv  = load <4 x float>, ptr addrspace(1) %piq, align 16
  %prod = fmul <4 x float> %iqv, %ikv
  %p0   = extractelement <4 x float> %prod, i32 0
  %p1   = extractelement <4 x float> %prod, i32 1
  %p2   = extractelement <4 x float> %prod, i32 2
  %p3   = extractelement <4 x float> %prod, i32 3
  %p01  = fadd float %p0, %p1
  %p23  = fadd float %p2, %p3
  %dot  = fadd float %p01, %p23
  %dsum = call float @w8_wave32_sum_f32(float %dot)
  %relu = call float @llvm.maxnum.f32(float %dsum, float 0.0)
  %piw  = getelementptr inbounds float, ptr addrspace(1) %iw_p, i64 %h64
  %w    = load float, ptr addrspace(1) %piw, align 4
  %stot_n = call float @llvm.fma.f32(float %relu, float %w, float %stot)
  %h_next = add i32 %h, 1
  %h_more = icmp ult i32 %h_next, 32
  br i1 %h_more, label %hloop, label %done

done:
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %st, label %exit
st:
  store float %stot_n, ptr addrspace(1) %pout, align 4
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_scatter_add_idx_w32 — 1-launch Indexed Scatter-Add (k contiguous rows!)
; Grid: k * wpr * 256 threads, WG = 256 (wpr = ceil((D/4)/256))
;   dst[tok_idx[j], 0..D-1] += src[j, 0..D-1]
; ============================================================================
define amdgpu_kernel void @ds41_scatter_add_idx_w32(
    ptr addrspace(1) noalias readonly %src,      ; [k, D] f32
    ptr addrspace(1) noalias %dst,               ; [B, D] f32
    ptr addrspace(1) noalias readonly %tok_idx,  ; [k] i32
    i32 %D, i32 %k) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %dv4 = lshr i32 %D, 2
  %dp  = add i32 %dv4, 255
  %wpr = lshr i32 %dp, 8
  %j   = udiv i32 %gid, %wpr
  %wg  = urem i32 %gid, %wpr
  %jok = icmp ult i32 %j, %k
  br i1 %jok, label %chk_i, label %exit

chk_i:
  %wgb = shl i32 %wg, 8
  %vi  = add i32 %wgb, %tid
  %iok = icmp ult i32 %vi, %dv4
  br i1 %iok, label %work, label %exit

work:
  %j64   = zext i32 %j to i64
  %ptidx = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %j64
  %di32  = load i32, ptr addrspace(1) %ptidx, align 4
  %di64  = zext i32 %di32 to i64
  %D64   = zext i32 %D to i64
  %vi64  = zext i32 %vi to i64
  %o4    = shl i64 %vi64, 2
  %sr_o  = mul i64 %j64, %D64
  %s_o   = add i64 %sr_o, %o4
  %dr_o  = mul i64 %di64, %D64
  %d_o   = add i64 %dr_o, %o4
  %ps    = getelementptr inbounds float, ptr addrspace(1) %src, i64 %s_o
  %pd    = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %d_o
  %vs    = load <4 x float>, ptr addrspace(1) %ps, align 16
  %vd    = load <4 x float>, ptr addrspace(1) %pd, align 16
  %sum   = fadd <4 x float> %vd, %vs
  store <4 x float> %sum, ptr addrspace(1) %pd, align 16
  br label %exit

exit:
  ret void
}


!99 = !{}
