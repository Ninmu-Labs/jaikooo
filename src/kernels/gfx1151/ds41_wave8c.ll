; ============================================================================
; Wave 8C v2 gfx1151 Kernels — LDS-LUT Vectorized Mega-MoE WMMA32-F16,
;                              MQA-64 WMMA Flash-MLA, L2-Swizzled Q5_K WMMA64-F16
; ============================================================================
declare <8 x half> @llvm.fma.v8f16(<8 x half>, <8 x half>, <8 x half>) #1

define internal <8 x half> @w8c_scale8_pk_f16(<8 x half> %gh, float %sc, float %bias) alwaysinline {
  %sch  = fptrunc float %sc to half
  %bsh  = fptrunc float %bias to half
  %sv0  = insertelement <8 x half> poison, half %sch, i32 0
  %sv   = shufflevector <8 x half> %sv0, <8 x half> poison, <8 x i32> zeroinitializer
  %bv0  = insertelement <8 x half> poison, half %bsh, i32 0
  %bv   = shufflevector <8 x half> %bv0, <8 x half> poison, <8 x i32> zeroinitializer
  %res  = call <8 x half> @llvm.fma.v8f16(<8 x half> %gh, <8 x half> %sv, <8 x half> %bv)
  ret <8 x half> %res
}

define internal <8 x half> @w8c_mul8_pk_f16(<8 x half> %gh, float %sc) alwaysinline {
  %sch  = fptrunc float %sc to half
  %sv0  = insertelement <8 x half> poison, half %sch, i32 0
  %sv   = shufflevector <8 x half> %sv0, <8 x half> poison, <8 x i32> zeroinitializer
  %res  = fmul <8 x half> %gh, %sv
  ret <8 x half> %res
}

define internal <16 x half> @w8c_load16_f16(ptr addrspace(1) %p) alwaysinline {
  %v0 = load <4 x i32>, ptr addrspace(1) %p, align 16
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 16
  %v1 = load <4 x i32>, ptr addrspace(1) %p1, align 16
  %h0 = bitcast <4 x i32> %v0 to <8 x half>
  %h1 = bitcast <4 x i32> %v1 to <8 x half>
  %r  = shufflevector <8 x half> %h0, <8 x half> %h1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %r
}

define internal half @w8c_swiglu_clamp_f16(float %g, float %u, float %lim) alwaysinline {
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
  %oh   = fptrunc float %out to half
  ret half %oh
}

define internal float @w8c_half16_max_f32(float %v) alwaysinline {
  %b0 = bitcast float %v to i32
  %s0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b0, i32 1055)
  %f0 = bitcast i32 %s0 to float
  %m0 = call float @llvm.maxnum.f32(float %v, float %f0)
  %b1 = bitcast float %m0 to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b1, i32 2079)
  %f1 = bitcast i32 %s1 to float
  %m1 = call float @llvm.maxnum.f32(float %m0, float %f1)
  %b2 = bitcast float %m1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b2, i32 4127)
  %f2 = bitcast i32 %s2 to float
  %m2 = call float @llvm.maxnum.f32(float %m1, float %f2)
  %b3 = bitcast float %m2 to i32
  %s3 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b3, i32 8223)
  %f3 = bitcast i32 %s3 to float
  %m3 = call float @llvm.maxnum.f32(float %m2, float %f3)
  ret float %m3
}

define internal float @w8c_half16_sum_f32(float %v) alwaysinline {
  %b0 = bitcast float %v to i32
  %s0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b0, i32 1055)
  %f0 = bitcast i32 %s0 to float
  %m0 = fadd float %v, %f0
  %b1 = bitcast float %m0 to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b1, i32 2079)
  %f1 = bitcast i32 %s1 to float
  %m1 = fadd float %m0, %f1
  %b2 = bitcast float %m1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b2, i32 4127)
  %f2 = bitcast i32 %s2 to float
  %m2 = fadd float %m1, %f2
  %b3 = bitcast float %m2 to i32
  %s3 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b3, i32 8223)
  %f3 = bitcast i32 %s3 to float
  %m3 = fadd float %m2, %f3
  ret float %m3
}

define internal <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs, ptr addrspace(1) %pqh, i32 %qs_sh, i32 %qh_bit, float %dd, float %mm) alwaysinline {
  %q0 = load i32, ptr addrspace(1) %pqs, align 4
  %pqs1 = getelementptr inbounds i8, ptr addrspace(1) %pqs, i64 4
  %q1 = load i32, ptr addrspace(1) %pqs1, align 4
  %pqs2 = getelementptr inbounds i8, ptr addrspace(1) %pqs, i64 8
  %q2 = load i32, ptr addrspace(1) %pqs2, align 4
  %pqs3 = getelementptr inbounds i8, ptr addrspace(1) %pqs, i64 12
  %q3 = load i32, ptr addrspace(1) %pqs3, align 4
  %h0 = load i32, ptr addrspace(1) %pqh, align 4
  %pqh1 = getelementptr inbounds i8, ptr addrspace(1) %pqh, i64 4
  %h1 = load i32, ptr addrspace(1) %pqh1, align 4
  %pqh2 = getelementptr inbounds i8, ptr addrspace(1) %pqh, i64 8
  %h2 = load i32, ptr addrspace(1) %pqh2, align 4
  %pqh3 = getelementptr inbounds i8, ptr addrspace(1) %pqh, i64 12
  %h3 = load i32, ptr addrspace(1) %pqh3, align 4
  %ddh = fptrunc float %dd to half
  %nmm = fneg float %mm
  %nmh = fptrunc float %nmm to half
  %dv0 = insertelement <8 x half> poison, half %ddh, i32 0
  %dv  = shufflevector <8 x half> %dv0, <8 x half> poison, <8 x i32> zeroinitializer
  %mv0 = insertelement <8 x half> poison, half %nmh, i32 0
  %mv  = shufflevector <8 x half> %mv0, <8 x half> poison, <8 x i32> zeroinitializer
  %qb_0 = and i32 %q0, 255
  %hb_0 = and i32 %h0, 255
  %qs_0 = lshr i32 %qb_0, %qs_sh
  %ql_0 = and i32 %qs_0, 15
  %hs_0 = lshr i32 %hb_0, %qh_bit
  %ha_0 = and i32 %hs_0, 1
  %hh_0 = shl i32 %ha_0, 4
  %qv_0 = or i32 %ql_0, %hh_0
  %qf_0 = uitofp i32 %qv_0 to half
  %qr_1 = lshr i32 %q0, 8
  %qb_1 = and i32 %qr_1, 255
  %hr_1 = lshr i32 %h0, 8
  %hb_1 = and i32 %hr_1, 255
  %qs_1 = lshr i32 %qb_1, %qs_sh
  %ql_1 = and i32 %qs_1, 15
  %hs_1 = lshr i32 %hb_1, %qh_bit
  %ha_1 = and i32 %hs_1, 1
  %hh_1 = shl i32 %ha_1, 4
  %qv_1 = or i32 %ql_1, %hh_1
  %qf_1 = uitofp i32 %qv_1 to half
  %qr_2 = lshr i32 %q0, 16
  %qb_2 = and i32 %qr_2, 255
  %hr_2 = lshr i32 %h0, 16
  %hb_2 = and i32 %hr_2, 255
  %qs_2 = lshr i32 %qb_2, %qs_sh
  %ql_2 = and i32 %qs_2, 15
  %hs_2 = lshr i32 %hb_2, %qh_bit
  %ha_2 = and i32 %hs_2, 1
  %hh_2 = shl i32 %ha_2, 4
  %qv_2 = or i32 %ql_2, %hh_2
  %qf_2 = uitofp i32 %qv_2 to half
  %qr_3 = lshr i32 %q0, 24
  %qb_3 = and i32 %qr_3, 255
  %hr_3 = lshr i32 %h0, 24
  %hb_3 = and i32 %hr_3, 255
  %qs_3 = lshr i32 %qb_3, %qs_sh
  %ql_3 = and i32 %qs_3, 15
  %hs_3 = lshr i32 %hb_3, %qh_bit
  %ha_3 = and i32 %hs_3, 1
  %hh_3 = shl i32 %ha_3, 4
  %qv_3 = or i32 %ql_3, %hh_3
  %qf_3 = uitofp i32 %qv_3 to half
  %qb_4 = and i32 %q1, 255
  %hb_4 = and i32 %h1, 255
  %qs_4 = lshr i32 %qb_4, %qs_sh
  %ql_4 = and i32 %qs_4, 15
  %hs_4 = lshr i32 %hb_4, %qh_bit
  %ha_4 = and i32 %hs_4, 1
  %hh_4 = shl i32 %ha_4, 4
  %qv_4 = or i32 %ql_4, %hh_4
  %qf_4 = uitofp i32 %qv_4 to half
  %qr_5 = lshr i32 %q1, 8
  %qb_5 = and i32 %qr_5, 255
  %hr_5 = lshr i32 %h1, 8
  %hb_5 = and i32 %hr_5, 255
  %qs_5 = lshr i32 %qb_5, %qs_sh
  %ql_5 = and i32 %qs_5, 15
  %hs_5 = lshr i32 %hb_5, %qh_bit
  %ha_5 = and i32 %hs_5, 1
  %hh_5 = shl i32 %ha_5, 4
  %qv_5 = or i32 %ql_5, %hh_5
  %qf_5 = uitofp i32 %qv_5 to half
  %qr_6 = lshr i32 %q1, 16
  %qb_6 = and i32 %qr_6, 255
  %hr_6 = lshr i32 %h1, 16
  %hb_6 = and i32 %hr_6, 255
  %qs_6 = lshr i32 %qb_6, %qs_sh
  %ql_6 = and i32 %qs_6, 15
  %hs_6 = lshr i32 %hb_6, %qh_bit
  %ha_6 = and i32 %hs_6, 1
  %hh_6 = shl i32 %ha_6, 4
  %qv_6 = or i32 %ql_6, %hh_6
  %qf_6 = uitofp i32 %qv_6 to half
  %qr_7 = lshr i32 %q1, 24
  %qb_7 = and i32 %qr_7, 255
  %hr_7 = lshr i32 %h1, 24
  %hb_7 = and i32 %hr_7, 255
  %qs_7 = lshr i32 %qb_7, %qs_sh
  %ql_7 = and i32 %qs_7, 15
  %hs_7 = lshr i32 %hb_7, %qh_bit
  %ha_7 = and i32 %hs_7, 1
  %hh_7 = shl i32 %ha_7, 4
  %qv_7 = or i32 %ql_7, %hh_7
  %qf_7 = uitofp i32 %qv_7 to half
  %qb_8 = and i32 %q2, 255
  %hb_8 = and i32 %h2, 255
  %qs_8 = lshr i32 %qb_8, %qs_sh
  %ql_8 = and i32 %qs_8, 15
  %hs_8 = lshr i32 %hb_8, %qh_bit
  %ha_8 = and i32 %hs_8, 1
  %hh_8 = shl i32 %ha_8, 4
  %qv_8 = or i32 %ql_8, %hh_8
  %qf_8 = uitofp i32 %qv_8 to half
  %qr_9 = lshr i32 %q2, 8
  %qb_9 = and i32 %qr_9, 255
  %hr_9 = lshr i32 %h2, 8
  %hb_9 = and i32 %hr_9, 255
  %qs_9 = lshr i32 %qb_9, %qs_sh
  %ql_9 = and i32 %qs_9, 15
  %hs_9 = lshr i32 %hb_9, %qh_bit
  %ha_9 = and i32 %hs_9, 1
  %hh_9 = shl i32 %ha_9, 4
  %qv_9 = or i32 %ql_9, %hh_9
  %qf_9 = uitofp i32 %qv_9 to half
  %qr_10 = lshr i32 %q2, 16
  %qb_10 = and i32 %qr_10, 255
  %hr_10 = lshr i32 %h2, 16
  %hb_10 = and i32 %hr_10, 255
  %qs_10 = lshr i32 %qb_10, %qs_sh
  %ql_10 = and i32 %qs_10, 15
  %hs_10 = lshr i32 %hb_10, %qh_bit
  %ha_10 = and i32 %hs_10, 1
  %hh_10 = shl i32 %ha_10, 4
  %qv_10 = or i32 %ql_10, %hh_10
  %qf_10 = uitofp i32 %qv_10 to half
  %qr_11 = lshr i32 %q2, 24
  %qb_11 = and i32 %qr_11, 255
  %hr_11 = lshr i32 %h2, 24
  %hb_11 = and i32 %hr_11, 255
  %qs_11 = lshr i32 %qb_11, %qs_sh
  %ql_11 = and i32 %qs_11, 15
  %hs_11 = lshr i32 %hb_11, %qh_bit
  %ha_11 = and i32 %hs_11, 1
  %hh_11 = shl i32 %ha_11, 4
  %qv_11 = or i32 %ql_11, %hh_11
  %qf_11 = uitofp i32 %qv_11 to half
  %qb_12 = and i32 %q3, 255
  %hb_12 = and i32 %h3, 255
  %qs_12 = lshr i32 %qb_12, %qs_sh
  %ql_12 = and i32 %qs_12, 15
  %hs_12 = lshr i32 %hb_12, %qh_bit
  %ha_12 = and i32 %hs_12, 1
  %hh_12 = shl i32 %ha_12, 4
  %qv_12 = or i32 %ql_12, %hh_12
  %qf_12 = uitofp i32 %qv_12 to half
  %qr_13 = lshr i32 %q3, 8
  %qb_13 = and i32 %qr_13, 255
  %hr_13 = lshr i32 %h3, 8
  %hb_13 = and i32 %hr_13, 255
  %qs_13 = lshr i32 %qb_13, %qs_sh
  %ql_13 = and i32 %qs_13, 15
  %hs_13 = lshr i32 %hb_13, %qh_bit
  %ha_13 = and i32 %hs_13, 1
  %hh_13 = shl i32 %ha_13, 4
  %qv_13 = or i32 %ql_13, %hh_13
  %qf_13 = uitofp i32 %qv_13 to half
  %qr_14 = lshr i32 %q3, 16
  %qb_14 = and i32 %qr_14, 255
  %hr_14 = lshr i32 %h3, 16
  %hb_14 = and i32 %hr_14, 255
  %qs_14 = lshr i32 %qb_14, %qs_sh
  %ql_14 = and i32 %qs_14, 15
  %hs_14 = lshr i32 %hb_14, %qh_bit
  %ha_14 = and i32 %hs_14, 1
  %hh_14 = shl i32 %ha_14, 4
  %qv_14 = or i32 %ql_14, %hh_14
  %qf_14 = uitofp i32 %qv_14 to half
  %qr_15 = lshr i32 %q3, 24
  %qb_15 = and i32 %qr_15, 255
  %hr_15 = lshr i32 %h3, 24
  %hb_15 = and i32 %hr_15, 255
  %qs_15 = lshr i32 %qb_15, %qs_sh
  %ql_15 = and i32 %qs_15, 15
  %hs_15 = lshr i32 %hb_15, %qh_bit
  %ha_15 = and i32 %hs_15, 1
  %hh_15 = shl i32 %ha_15, 4
  %qv_15 = or i32 %ql_15, %hh_15
  %qf_15 = uitofp i32 %qv_15 to half
  %va0 = insertelement <8 x half> poison, half %qf_0, i32 0
  %va1 = insertelement <8 x half> %va0, half %qf_1, i32 1
  %va2 = insertelement <8 x half> %va1, half %qf_2, i32 2
  %va3 = insertelement <8 x half> %va2, half %qf_3, i32 3
  %va4 = insertelement <8 x half> %va3, half %qf_4, i32 4
  %va5 = insertelement <8 x half> %va4, half %qf_5, i32 5
  %va6 = insertelement <8 x half> %va5, half %qf_6, i32 6
  %va7 = insertelement <8 x half> %va6, half %qf_7, i32 7
  %vb0 = insertelement <8 x half> poison, half %qf_8, i32 0
  %vb1 = insertelement <8 x half> %vb0, half %qf_9, i32 1
  %vb2 = insertelement <8 x half> %vb1, half %qf_10, i32 2
  %vb3 = insertelement <8 x half> %vb2, half %qf_11, i32 3
  %vb4 = insertelement <8 x half> %vb3, half %qf_12, i32 4
  %vb5 = insertelement <8 x half> %vb4, half %qf_13, i32 5
  %vb6 = insertelement <8 x half> %vb5, half %qf_14, i32 6
  %vb7 = insertelement <8 x half> %vb6, half %qf_15, i32 7
  %ra  = call <8 x half> @llvm.fma.v8f16(<8 x half> %va7, <8 x half> %dv, <8 x half> %mv)
  %rb  = call <8 x half> @llvm.fma.v8f16(<8 x half> %vb7, <8 x half> %dv, <8 x half> %mv)
  %res = shufflevector <8 x half> %ra, <8 x half> %rb, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %res
}

@w8c_gu_iq1_lds   = internal addrspace(3) global [2048 x <4 x i32>] undef, align 16
@w8c_dn_iq1_lds   = internal addrspace(3) global [2048 x <4 x i32>] undef, align 16
@w8c_gu_iq2_lds   = internal addrspace(3) global [384 x <4 x i32>] undef, align 16
@w8c_dn_iq2_lds   = internal addrspace(3) global [384 x <4 x i32>] undef, align 16
@w8c_gu_iq2xs_lds = internal addrspace(3) global [640 x <4 x i32>] undef, align 16
@w8c_dn_iq2xs_lds = internal addrspace(3) global [640 x <4 x i32>] undef, align 16

; ============================================================================
; ds41_moe_gu_swiglu_iq1m_wmma32_f16_w32 — LDS-LUT Vectorized Mega-MoE GU
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq1m_wmma32_f16_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, float %clamp_lim) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %iq1_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 35008
  %tid64   = zext i32 %tid to i64
  br label %lut_ld
lut_ld:
  %li   = phi i32 [ 0, %entry ], [ %li_n, %lut_ld ]
  %li64 = zext i32 %li to i64
  %lsh  = shl i64 %li64, 7
  %lidx = add i64 %lsh, %tid64
  %pls  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_glb, i64 %lidx
  %lv   = load <4 x i32>, ptr addrspace(1) %pls, align 16
  %pld  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %lidx
  store <4 x i32> %lv, ptr addrspace(3) %pld, align 16
  %li_n = add i32 %li, 1
  %lmo  = icmp ult i32 %li_n, 16
  br i1 %lmo, label %lut_ld, label %lut_done
lut_done:
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %mblk, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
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
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 56
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x1_off
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi  = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %ga0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ga0_hi_e, %bloop_hi_end ]
  %ua0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ua0_hi_e, %bloop_hi_end ]
  %ga1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ga1_hi_e, %bloop_hi_end ]
  %ua1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ua1_hi_e, %bloop_hi_end ]
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 56
  %blkg_hi = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_hi
  %blku_hi = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %ghi_qs_v0 = load <4 x i32>, ptr addrspace(1) %blkg_hi, align 4
  %ghi_p16   = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 16
  %ghi_qs_v1 = load <4 x i32>, ptr addrspace(1) %ghi_p16, align 4
  %ghi_p32   = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 32
  %ghi_qh_v  = load <4 x i32>, ptr addrspace(1) %ghi_p32, align 4
  %ghi_p48   = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 48
  %ghi_sc_v  = load <2 x i32>, ptr addrspace(1) %ghi_p48, align 4
  %ghi_sclo  = extractelement <2 x i32> %ghi_sc_v, i32 0
  %ghi_schi  = extractelement <2 x i32> %ghi_sc_v, i32 1
  %ghi_s0   = trunc i32 %ghi_sclo to i16
  %ghi_s1r  = lshr i32 %ghi_sclo, 16
  %ghi_s1   = trunc i32 %ghi_s1r to i16
  %ghi_s2   = trunc i32 %ghi_schi to i16
  %ghi_s3r  = lshr i32 %ghi_schi, 16
  %ghi_s3   = trunc i32 %ghi_s3r to i16
  %ghi_u0   = lshr i16 %ghi_s0, 12
  %ghi_u1a  = lshr i16 %ghi_s1, 8
  %ghi_u1   = and i16 %ghi_u1a, 240
  %ghi_u2a  = lshr i16 %ghi_s2, 4
  %ghi_u2   = and i16 %ghi_u2a, 3840
  %ghi_u3   = and i16 %ghi_s3, 61440
  %ghi_t01  = or i16 %ghi_u0, %ghi_u1
  %ghi_t23  = or i16 %ghi_u2, %ghi_u3
  %ghi_dfi  = or i16 %ghi_t01, %ghi_t23
  %ghi_dfh  = bitcast i16 %ghi_dfi to half
  %ghi_d    = fpext half %ghi_dfh to float
  %uhi_qs_v0 = load <4 x i32>, ptr addrspace(1) %blku_hi, align 4
  %uhi_p16   = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 16
  %uhi_qs_v1 = load <4 x i32>, ptr addrspace(1) %uhi_p16, align 4
  %uhi_p32   = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 32
  %uhi_qh_v  = load <4 x i32>, ptr addrspace(1) %uhi_p32, align 4
  %uhi_p48   = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 48
  %uhi_sc_v  = load <2 x i32>, ptr addrspace(1) %uhi_p48, align 4
  %uhi_sclo  = extractelement <2 x i32> %uhi_sc_v, i32 0
  %uhi_schi  = extractelement <2 x i32> %uhi_sc_v, i32 1
  %uhi_s0   = trunc i32 %uhi_sclo to i16
  %uhi_s1r  = lshr i32 %uhi_sclo, 16
  %uhi_s1   = trunc i32 %uhi_s1r to i16
  %uhi_s2   = trunc i32 %uhi_schi to i16
  %uhi_s3r  = lshr i32 %uhi_schi, 16
  %uhi_s3   = trunc i32 %uhi_s3r to i16
  %uhi_u0   = lshr i16 %uhi_s0, 12
  %uhi_u1a  = lshr i16 %uhi_s1, 8
  %uhi_u1   = and i16 %uhi_u1a, 240
  %uhi_u2a  = lshr i16 %uhi_s2, 4
  %uhi_u2   = and i16 %uhi_u2a, 3840
  %uhi_u3   = and i16 %uhi_s3, 61440
  %uhi_t01  = or i16 %uhi_u0, %uhi_u1
  %uhi_t23  = or i16 %uhi_u2, %uhi_u3
  %uhi_dfi  = or i16 %uhi_t01, %uhi_t23
  %uhi_dfh  = bitcast i16 %uhi_dfi to half
  %uhi_d    = fpext half %uhi_dfh to float
  %px0_hi_0 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 0
  %xa0_hi_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_0)
  %px1_hi_0 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 0
  %xa1_hi_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_0)
  %ghi_0_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 0
  %ghi_0_q32  = and i32 %ghi_0_qw, 65535
  %ghi_0_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 0
  %ghi_0_qh32 = and i32 %ghi_0_qhw, 255
  %ghi_0_qs0  = and i32 %ghi_0_q32, 255
  %ghi_0_qh0s = shl i32 %ghi_0_qh32, 8
  %ghi_0_qh0m = and i32 %ghi_0_qh0s, 1792
  %ghi_0_gi0  = or i32 %ghi_0_qs0, %ghi_0_qh0m
  %ghi_0_gi0_64 = zext i32 %ghi_0_gi0 to i64
  %ghi_0_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_0_gi0_64
  %ghi_0_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_0_pg0, align 16
  %ghi_0_gh0  = bitcast <4 x i32> %ghi_0_gr0 to <8 x half>
  %ghi_0_qs1  = lshr i32 %ghi_0_q32, 8
  %ghi_0_qh1s = shl i32 %ghi_0_qh32, 4
  %ghi_0_qh1m = and i32 %ghi_0_qh1s, 1792
  %ghi_0_gi1  = or i32 %ghi_0_qs1, %ghi_0_qh1m
  %ghi_0_gi1_64 = zext i32 %ghi_0_gi1 to i64
  %ghi_0_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_0_gi1_64
  %ghi_0_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_0_pg1, align 16
  %ghi_0_gh1  = bitcast <4 x i32> %ghi_0_gr1 to <8 x half>
  %ghi_0_sc3  = and i32 %ghi_sclo, 7
  %ghi_0_sc2  = shl i32 %ghi_0_sc3, 1
  %ghi_0_sco  = or i32 %ghi_0_sc2, 1
  %ghi_0_scf  = uitofp i32 %ghi_0_sco to float
  %ghi_0_dl   = fmul float %ghi_d, %ghi_0_scf
  %ghi_0_db0  = and i32 %ghi_0_qh32, 8
  %ghi_0_dn0  = icmp ne i32 %ghi_0_db0, 0
  %ghi_0_del0 = select i1 %ghi_0_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_0_bs0  = fmul float %ghi_0_dl, %ghi_0_del0
  %ghi_0_db1  = and i32 %ghi_0_qh32, 128
  %ghi_0_dn1  = icmp ne i32 %ghi_0_db1, 0
  %ghi_0_del1 = select i1 %ghi_0_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_0_bs1  = fmul float %ghi_0_dl, %ghi_0_del1
  %ghi_0_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_0_gh0, float %ghi_0_dl, float %ghi_0_bs0)
  %ghi_0_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_0_gh1, float %ghi_0_dl, float %ghi_0_bs1)
  %wbg_hi_0  = shufflevector <8 x half> %ghi_0_w0, <8 x half> %ghi_0_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_0_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 0
  %uhi_0_q32  = and i32 %uhi_0_qw, 65535
  %uhi_0_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 0
  %uhi_0_qh32 = and i32 %uhi_0_qhw, 255
  %uhi_0_qs0  = and i32 %uhi_0_q32, 255
  %uhi_0_qh0s = shl i32 %uhi_0_qh32, 8
  %uhi_0_qh0m = and i32 %uhi_0_qh0s, 1792
  %uhi_0_gi0  = or i32 %uhi_0_qs0, %uhi_0_qh0m
  %uhi_0_gi0_64 = zext i32 %uhi_0_gi0 to i64
  %uhi_0_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_0_gi0_64
  %uhi_0_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_0_pg0, align 16
  %uhi_0_gh0  = bitcast <4 x i32> %uhi_0_gr0 to <8 x half>
  %uhi_0_qs1  = lshr i32 %uhi_0_q32, 8
  %uhi_0_qh1s = shl i32 %uhi_0_qh32, 4
  %uhi_0_qh1m = and i32 %uhi_0_qh1s, 1792
  %uhi_0_gi1  = or i32 %uhi_0_qs1, %uhi_0_qh1m
  %uhi_0_gi1_64 = zext i32 %uhi_0_gi1 to i64
  %uhi_0_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_0_gi1_64
  %uhi_0_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_0_pg1, align 16
  %uhi_0_gh1  = bitcast <4 x i32> %uhi_0_gr1 to <8 x half>
  %uhi_0_sc3  = and i32 %uhi_sclo, 7
  %uhi_0_sc2  = shl i32 %uhi_0_sc3, 1
  %uhi_0_sco  = or i32 %uhi_0_sc2, 1
  %uhi_0_scf  = uitofp i32 %uhi_0_sco to float
  %uhi_0_dl   = fmul float %uhi_d, %uhi_0_scf
  %uhi_0_db0  = and i32 %uhi_0_qh32, 8
  %uhi_0_dn0  = icmp ne i32 %uhi_0_db0, 0
  %uhi_0_del0 = select i1 %uhi_0_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_0_bs0  = fmul float %uhi_0_dl, %uhi_0_del0
  %uhi_0_db1  = and i32 %uhi_0_qh32, 128
  %uhi_0_dn1  = icmp ne i32 %uhi_0_db1, 0
  %uhi_0_del1 = select i1 %uhi_0_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_0_bs1  = fmul float %uhi_0_dl, %uhi_0_del1
  %uhi_0_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_0_gh0, float %uhi_0_dl, float %uhi_0_bs0)
  %uhi_0_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_0_gh1, float %uhi_0_dl, float %uhi_0_bs1)
  %wbu_hi_0  = shufflevector <8 x half> %uhi_0_w0, <8 x half> %uhi_0_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_0, <16 x half> %wbg_hi_0, <8 x float> %ga0_hi)
  %ua0_hi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_0, <16 x half> %wbu_hi_0, <8 x float> %ua0_hi)
  %ga1_hi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_0, <16 x half> %wbg_hi_0, <8 x float> %ga1_hi)
  %ua1_hi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_0, <16 x half> %wbu_hi_0, <8 x float> %ua1_hi)
  %px0_hi_1 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 16
  %xa0_hi_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_1)
  %px1_hi_1 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 16
  %xa1_hi_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_1)
  %ghi_1_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 0
  %ghi_1_q32  = lshr i32 %ghi_1_qw, 16
  %ghi_1_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 0
  %ghi_1_qhr  = lshr i32 %ghi_1_qhw, 8
  %ghi_1_qh32 = and i32 %ghi_1_qhr, 255
  %ghi_1_qs0  = and i32 %ghi_1_q32, 255
  %ghi_1_qh0s = shl i32 %ghi_1_qh32, 8
  %ghi_1_qh0m = and i32 %ghi_1_qh0s, 1792
  %ghi_1_gi0  = or i32 %ghi_1_qs0, %ghi_1_qh0m
  %ghi_1_gi0_64 = zext i32 %ghi_1_gi0 to i64
  %ghi_1_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_1_gi0_64
  %ghi_1_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_1_pg0, align 16
  %ghi_1_gh0  = bitcast <4 x i32> %ghi_1_gr0 to <8 x half>
  %ghi_1_qs1  = lshr i32 %ghi_1_q32, 8
  %ghi_1_qh1s = shl i32 %ghi_1_qh32, 4
  %ghi_1_qh1m = and i32 %ghi_1_qh1s, 1792
  %ghi_1_gi1  = or i32 %ghi_1_qs1, %ghi_1_qh1m
  %ghi_1_gi1_64 = zext i32 %ghi_1_gi1 to i64
  %ghi_1_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_1_gi1_64
  %ghi_1_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_1_pg1, align 16
  %ghi_1_gh1  = bitcast <4 x i32> %ghi_1_gr1 to <8 x half>
  %ghi_1_scr  = lshr i32 %ghi_sclo, 3
  %ghi_1_sc3  = and i32 %ghi_1_scr, 7
  %ghi_1_sc2  = shl i32 %ghi_1_sc3, 1
  %ghi_1_sco  = or i32 %ghi_1_sc2, 1
  %ghi_1_scf  = uitofp i32 %ghi_1_sco to float
  %ghi_1_dl   = fmul float %ghi_d, %ghi_1_scf
  %ghi_1_db0  = and i32 %ghi_1_qh32, 8
  %ghi_1_dn0  = icmp ne i32 %ghi_1_db0, 0
  %ghi_1_del0 = select i1 %ghi_1_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_1_bs0  = fmul float %ghi_1_dl, %ghi_1_del0
  %ghi_1_db1  = and i32 %ghi_1_qh32, 128
  %ghi_1_dn1  = icmp ne i32 %ghi_1_db1, 0
  %ghi_1_del1 = select i1 %ghi_1_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_1_bs1  = fmul float %ghi_1_dl, %ghi_1_del1
  %ghi_1_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_1_gh0, float %ghi_1_dl, float %ghi_1_bs0)
  %ghi_1_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_1_gh1, float %ghi_1_dl, float %ghi_1_bs1)
  %wbg_hi_1  = shufflevector <8 x half> %ghi_1_w0, <8 x half> %ghi_1_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_1_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 0
  %uhi_1_q32  = lshr i32 %uhi_1_qw, 16
  %uhi_1_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 0
  %uhi_1_qhr  = lshr i32 %uhi_1_qhw, 8
  %uhi_1_qh32 = and i32 %uhi_1_qhr, 255
  %uhi_1_qs0  = and i32 %uhi_1_q32, 255
  %uhi_1_qh0s = shl i32 %uhi_1_qh32, 8
  %uhi_1_qh0m = and i32 %uhi_1_qh0s, 1792
  %uhi_1_gi0  = or i32 %uhi_1_qs0, %uhi_1_qh0m
  %uhi_1_gi0_64 = zext i32 %uhi_1_gi0 to i64
  %uhi_1_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_1_gi0_64
  %uhi_1_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_1_pg0, align 16
  %uhi_1_gh0  = bitcast <4 x i32> %uhi_1_gr0 to <8 x half>
  %uhi_1_qs1  = lshr i32 %uhi_1_q32, 8
  %uhi_1_qh1s = shl i32 %uhi_1_qh32, 4
  %uhi_1_qh1m = and i32 %uhi_1_qh1s, 1792
  %uhi_1_gi1  = or i32 %uhi_1_qs1, %uhi_1_qh1m
  %uhi_1_gi1_64 = zext i32 %uhi_1_gi1 to i64
  %uhi_1_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_1_gi1_64
  %uhi_1_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_1_pg1, align 16
  %uhi_1_gh1  = bitcast <4 x i32> %uhi_1_gr1 to <8 x half>
  %uhi_1_scr  = lshr i32 %uhi_sclo, 3
  %uhi_1_sc3  = and i32 %uhi_1_scr, 7
  %uhi_1_sc2  = shl i32 %uhi_1_sc3, 1
  %uhi_1_sco  = or i32 %uhi_1_sc2, 1
  %uhi_1_scf  = uitofp i32 %uhi_1_sco to float
  %uhi_1_dl   = fmul float %uhi_d, %uhi_1_scf
  %uhi_1_db0  = and i32 %uhi_1_qh32, 8
  %uhi_1_dn0  = icmp ne i32 %uhi_1_db0, 0
  %uhi_1_del0 = select i1 %uhi_1_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_1_bs0  = fmul float %uhi_1_dl, %uhi_1_del0
  %uhi_1_db1  = and i32 %uhi_1_qh32, 128
  %uhi_1_dn1  = icmp ne i32 %uhi_1_db1, 0
  %uhi_1_del1 = select i1 %uhi_1_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_1_bs1  = fmul float %uhi_1_dl, %uhi_1_del1
  %uhi_1_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_1_gh0, float %uhi_1_dl, float %uhi_1_bs0)
  %uhi_1_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_1_gh1, float %uhi_1_dl, float %uhi_1_bs1)
  %wbu_hi_1  = shufflevector <8 x half> %uhi_1_w0, <8 x half> %uhi_1_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_1, <16 x half> %wbg_hi_1, <8 x float> %ga0_hi_0)
  %ua0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_1, <16 x half> %wbu_hi_1, <8 x float> %ua0_hi_0)
  %ga1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_1, <16 x half> %wbg_hi_1, <8 x float> %ga1_hi_0)
  %ua1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_1, <16 x half> %wbu_hi_1, <8 x float> %ua1_hi_0)
  %px0_hi_2 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 32
  %xa0_hi_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_2)
  %px1_hi_2 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 32
  %xa1_hi_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_2)
  %ghi_2_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 1
  %ghi_2_q32  = and i32 %ghi_2_qw, 65535
  %ghi_2_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 0
  %ghi_2_qhr  = lshr i32 %ghi_2_qhw, 16
  %ghi_2_qh32 = and i32 %ghi_2_qhr, 255
  %ghi_2_qs0  = and i32 %ghi_2_q32, 255
  %ghi_2_qh0s = shl i32 %ghi_2_qh32, 8
  %ghi_2_qh0m = and i32 %ghi_2_qh0s, 1792
  %ghi_2_gi0  = or i32 %ghi_2_qs0, %ghi_2_qh0m
  %ghi_2_gi0_64 = zext i32 %ghi_2_gi0 to i64
  %ghi_2_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_2_gi0_64
  %ghi_2_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_2_pg0, align 16
  %ghi_2_gh0  = bitcast <4 x i32> %ghi_2_gr0 to <8 x half>
  %ghi_2_qs1  = lshr i32 %ghi_2_q32, 8
  %ghi_2_qh1s = shl i32 %ghi_2_qh32, 4
  %ghi_2_qh1m = and i32 %ghi_2_qh1s, 1792
  %ghi_2_gi1  = or i32 %ghi_2_qs1, %ghi_2_qh1m
  %ghi_2_gi1_64 = zext i32 %ghi_2_gi1 to i64
  %ghi_2_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_2_gi1_64
  %ghi_2_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_2_pg1, align 16
  %ghi_2_gh1  = bitcast <4 x i32> %ghi_2_gr1 to <8 x half>
  %ghi_2_scr  = lshr i32 %ghi_sclo, 6
  %ghi_2_sc3  = and i32 %ghi_2_scr, 7
  %ghi_2_sc2  = shl i32 %ghi_2_sc3, 1
  %ghi_2_sco  = or i32 %ghi_2_sc2, 1
  %ghi_2_scf  = uitofp i32 %ghi_2_sco to float
  %ghi_2_dl   = fmul float %ghi_d, %ghi_2_scf
  %ghi_2_db0  = and i32 %ghi_2_qh32, 8
  %ghi_2_dn0  = icmp ne i32 %ghi_2_db0, 0
  %ghi_2_del0 = select i1 %ghi_2_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_2_bs0  = fmul float %ghi_2_dl, %ghi_2_del0
  %ghi_2_db1  = and i32 %ghi_2_qh32, 128
  %ghi_2_dn1  = icmp ne i32 %ghi_2_db1, 0
  %ghi_2_del1 = select i1 %ghi_2_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_2_bs1  = fmul float %ghi_2_dl, %ghi_2_del1
  %ghi_2_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_2_gh0, float %ghi_2_dl, float %ghi_2_bs0)
  %ghi_2_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_2_gh1, float %ghi_2_dl, float %ghi_2_bs1)
  %wbg_hi_2  = shufflevector <8 x half> %ghi_2_w0, <8 x half> %ghi_2_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_2_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 1
  %uhi_2_q32  = and i32 %uhi_2_qw, 65535
  %uhi_2_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 0
  %uhi_2_qhr  = lshr i32 %uhi_2_qhw, 16
  %uhi_2_qh32 = and i32 %uhi_2_qhr, 255
  %uhi_2_qs0  = and i32 %uhi_2_q32, 255
  %uhi_2_qh0s = shl i32 %uhi_2_qh32, 8
  %uhi_2_qh0m = and i32 %uhi_2_qh0s, 1792
  %uhi_2_gi0  = or i32 %uhi_2_qs0, %uhi_2_qh0m
  %uhi_2_gi0_64 = zext i32 %uhi_2_gi0 to i64
  %uhi_2_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_2_gi0_64
  %uhi_2_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_2_pg0, align 16
  %uhi_2_gh0  = bitcast <4 x i32> %uhi_2_gr0 to <8 x half>
  %uhi_2_qs1  = lshr i32 %uhi_2_q32, 8
  %uhi_2_qh1s = shl i32 %uhi_2_qh32, 4
  %uhi_2_qh1m = and i32 %uhi_2_qh1s, 1792
  %uhi_2_gi1  = or i32 %uhi_2_qs1, %uhi_2_qh1m
  %uhi_2_gi1_64 = zext i32 %uhi_2_gi1 to i64
  %uhi_2_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_2_gi1_64
  %uhi_2_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_2_pg1, align 16
  %uhi_2_gh1  = bitcast <4 x i32> %uhi_2_gr1 to <8 x half>
  %uhi_2_scr  = lshr i32 %uhi_sclo, 6
  %uhi_2_sc3  = and i32 %uhi_2_scr, 7
  %uhi_2_sc2  = shl i32 %uhi_2_sc3, 1
  %uhi_2_sco  = or i32 %uhi_2_sc2, 1
  %uhi_2_scf  = uitofp i32 %uhi_2_sco to float
  %uhi_2_dl   = fmul float %uhi_d, %uhi_2_scf
  %uhi_2_db0  = and i32 %uhi_2_qh32, 8
  %uhi_2_dn0  = icmp ne i32 %uhi_2_db0, 0
  %uhi_2_del0 = select i1 %uhi_2_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_2_bs0  = fmul float %uhi_2_dl, %uhi_2_del0
  %uhi_2_db1  = and i32 %uhi_2_qh32, 128
  %uhi_2_dn1  = icmp ne i32 %uhi_2_db1, 0
  %uhi_2_del1 = select i1 %uhi_2_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_2_bs1  = fmul float %uhi_2_dl, %uhi_2_del1
  %uhi_2_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_2_gh0, float %uhi_2_dl, float %uhi_2_bs0)
  %uhi_2_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_2_gh1, float %uhi_2_dl, float %uhi_2_bs1)
  %wbu_hi_2  = shufflevector <8 x half> %uhi_2_w0, <8 x half> %uhi_2_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_2, <16 x half> %wbg_hi_2, <8 x float> %ga0_hi_1)
  %ua0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_2, <16 x half> %wbu_hi_2, <8 x float> %ua0_hi_1)
  %ga1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_2, <16 x half> %wbg_hi_2, <8 x float> %ga1_hi_1)
  %ua1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_2, <16 x half> %wbu_hi_2, <8 x float> %ua1_hi_1)
  %px0_hi_3 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 48
  %xa0_hi_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_3)
  %px1_hi_3 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 48
  %xa1_hi_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_3)
  %ghi_3_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 1
  %ghi_3_q32  = lshr i32 %ghi_3_qw, 16
  %ghi_3_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 0
  %ghi_3_qhr  = lshr i32 %ghi_3_qhw, 24
  %ghi_3_qh32 = and i32 %ghi_3_qhr, 255
  %ghi_3_qs0  = and i32 %ghi_3_q32, 255
  %ghi_3_qh0s = shl i32 %ghi_3_qh32, 8
  %ghi_3_qh0m = and i32 %ghi_3_qh0s, 1792
  %ghi_3_gi0  = or i32 %ghi_3_qs0, %ghi_3_qh0m
  %ghi_3_gi0_64 = zext i32 %ghi_3_gi0 to i64
  %ghi_3_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_3_gi0_64
  %ghi_3_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_3_pg0, align 16
  %ghi_3_gh0  = bitcast <4 x i32> %ghi_3_gr0 to <8 x half>
  %ghi_3_qs1  = lshr i32 %ghi_3_q32, 8
  %ghi_3_qh1s = shl i32 %ghi_3_qh32, 4
  %ghi_3_qh1m = and i32 %ghi_3_qh1s, 1792
  %ghi_3_gi1  = or i32 %ghi_3_qs1, %ghi_3_qh1m
  %ghi_3_gi1_64 = zext i32 %ghi_3_gi1 to i64
  %ghi_3_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_3_gi1_64
  %ghi_3_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_3_pg1, align 16
  %ghi_3_gh1  = bitcast <4 x i32> %ghi_3_gr1 to <8 x half>
  %ghi_3_scr  = lshr i32 %ghi_sclo, 9
  %ghi_3_sc3  = and i32 %ghi_3_scr, 7
  %ghi_3_sc2  = shl i32 %ghi_3_sc3, 1
  %ghi_3_sco  = or i32 %ghi_3_sc2, 1
  %ghi_3_scf  = uitofp i32 %ghi_3_sco to float
  %ghi_3_dl   = fmul float %ghi_d, %ghi_3_scf
  %ghi_3_db0  = and i32 %ghi_3_qh32, 8
  %ghi_3_dn0  = icmp ne i32 %ghi_3_db0, 0
  %ghi_3_del0 = select i1 %ghi_3_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_3_bs0  = fmul float %ghi_3_dl, %ghi_3_del0
  %ghi_3_db1  = and i32 %ghi_3_qh32, 128
  %ghi_3_dn1  = icmp ne i32 %ghi_3_db1, 0
  %ghi_3_del1 = select i1 %ghi_3_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_3_bs1  = fmul float %ghi_3_dl, %ghi_3_del1
  %ghi_3_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_3_gh0, float %ghi_3_dl, float %ghi_3_bs0)
  %ghi_3_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_3_gh1, float %ghi_3_dl, float %ghi_3_bs1)
  %wbg_hi_3  = shufflevector <8 x half> %ghi_3_w0, <8 x half> %ghi_3_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_3_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 1
  %uhi_3_q32  = lshr i32 %uhi_3_qw, 16
  %uhi_3_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 0
  %uhi_3_qhr  = lshr i32 %uhi_3_qhw, 24
  %uhi_3_qh32 = and i32 %uhi_3_qhr, 255
  %uhi_3_qs0  = and i32 %uhi_3_q32, 255
  %uhi_3_qh0s = shl i32 %uhi_3_qh32, 8
  %uhi_3_qh0m = and i32 %uhi_3_qh0s, 1792
  %uhi_3_gi0  = or i32 %uhi_3_qs0, %uhi_3_qh0m
  %uhi_3_gi0_64 = zext i32 %uhi_3_gi0 to i64
  %uhi_3_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_3_gi0_64
  %uhi_3_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_3_pg0, align 16
  %uhi_3_gh0  = bitcast <4 x i32> %uhi_3_gr0 to <8 x half>
  %uhi_3_qs1  = lshr i32 %uhi_3_q32, 8
  %uhi_3_qh1s = shl i32 %uhi_3_qh32, 4
  %uhi_3_qh1m = and i32 %uhi_3_qh1s, 1792
  %uhi_3_gi1  = or i32 %uhi_3_qs1, %uhi_3_qh1m
  %uhi_3_gi1_64 = zext i32 %uhi_3_gi1 to i64
  %uhi_3_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_3_gi1_64
  %uhi_3_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_3_pg1, align 16
  %uhi_3_gh1  = bitcast <4 x i32> %uhi_3_gr1 to <8 x half>
  %uhi_3_scr  = lshr i32 %uhi_sclo, 9
  %uhi_3_sc3  = and i32 %uhi_3_scr, 7
  %uhi_3_sc2  = shl i32 %uhi_3_sc3, 1
  %uhi_3_sco  = or i32 %uhi_3_sc2, 1
  %uhi_3_scf  = uitofp i32 %uhi_3_sco to float
  %uhi_3_dl   = fmul float %uhi_d, %uhi_3_scf
  %uhi_3_db0  = and i32 %uhi_3_qh32, 8
  %uhi_3_dn0  = icmp ne i32 %uhi_3_db0, 0
  %uhi_3_del0 = select i1 %uhi_3_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_3_bs0  = fmul float %uhi_3_dl, %uhi_3_del0
  %uhi_3_db1  = and i32 %uhi_3_qh32, 128
  %uhi_3_dn1  = icmp ne i32 %uhi_3_db1, 0
  %uhi_3_del1 = select i1 %uhi_3_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_3_bs1  = fmul float %uhi_3_dl, %uhi_3_del1
  %uhi_3_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_3_gh0, float %uhi_3_dl, float %uhi_3_bs0)
  %uhi_3_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_3_gh1, float %uhi_3_dl, float %uhi_3_bs1)
  %wbu_hi_3  = shufflevector <8 x half> %uhi_3_w0, <8 x half> %uhi_3_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_3, <16 x half> %wbg_hi_3, <8 x float> %ga0_hi_2)
  %ua0_hi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_3, <16 x half> %wbu_hi_3, <8 x float> %ua0_hi_2)
  %ga1_hi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_3, <16 x half> %wbg_hi_3, <8 x float> %ga1_hi_2)
  %ua1_hi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_3, <16 x half> %wbu_hi_3, <8 x float> %ua1_hi_2)
  %px0_hi_4 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 64
  %xa0_hi_4 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_4)
  %px1_hi_4 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 64
  %xa1_hi_4 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_4)
  %ghi_4_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 2
  %ghi_4_q32  = and i32 %ghi_4_qw, 65535
  %ghi_4_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 1
  %ghi_4_qh32 = and i32 %ghi_4_qhw, 255
  %ghi_4_qs0  = and i32 %ghi_4_q32, 255
  %ghi_4_qh0s = shl i32 %ghi_4_qh32, 8
  %ghi_4_qh0m = and i32 %ghi_4_qh0s, 1792
  %ghi_4_gi0  = or i32 %ghi_4_qs0, %ghi_4_qh0m
  %ghi_4_gi0_64 = zext i32 %ghi_4_gi0 to i64
  %ghi_4_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_4_gi0_64
  %ghi_4_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_4_pg0, align 16
  %ghi_4_gh0  = bitcast <4 x i32> %ghi_4_gr0 to <8 x half>
  %ghi_4_qs1  = lshr i32 %ghi_4_q32, 8
  %ghi_4_qh1s = shl i32 %ghi_4_qh32, 4
  %ghi_4_qh1m = and i32 %ghi_4_qh1s, 1792
  %ghi_4_gi1  = or i32 %ghi_4_qs1, %ghi_4_qh1m
  %ghi_4_gi1_64 = zext i32 %ghi_4_gi1 to i64
  %ghi_4_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_4_gi1_64
  %ghi_4_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_4_pg1, align 16
  %ghi_4_gh1  = bitcast <4 x i32> %ghi_4_gr1 to <8 x half>
  %ghi_4_scr  = lshr i32 %ghi_sclo, 16
  %ghi_4_sc3  = and i32 %ghi_4_scr, 7
  %ghi_4_sc2  = shl i32 %ghi_4_sc3, 1
  %ghi_4_sco  = or i32 %ghi_4_sc2, 1
  %ghi_4_scf  = uitofp i32 %ghi_4_sco to float
  %ghi_4_dl   = fmul float %ghi_d, %ghi_4_scf
  %ghi_4_db0  = and i32 %ghi_4_qh32, 8
  %ghi_4_dn0  = icmp ne i32 %ghi_4_db0, 0
  %ghi_4_del0 = select i1 %ghi_4_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_4_bs0  = fmul float %ghi_4_dl, %ghi_4_del0
  %ghi_4_db1  = and i32 %ghi_4_qh32, 128
  %ghi_4_dn1  = icmp ne i32 %ghi_4_db1, 0
  %ghi_4_del1 = select i1 %ghi_4_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_4_bs1  = fmul float %ghi_4_dl, %ghi_4_del1
  %ghi_4_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_4_gh0, float %ghi_4_dl, float %ghi_4_bs0)
  %ghi_4_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_4_gh1, float %ghi_4_dl, float %ghi_4_bs1)
  %wbg_hi_4  = shufflevector <8 x half> %ghi_4_w0, <8 x half> %ghi_4_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_4_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 2
  %uhi_4_q32  = and i32 %uhi_4_qw, 65535
  %uhi_4_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 1
  %uhi_4_qh32 = and i32 %uhi_4_qhw, 255
  %uhi_4_qs0  = and i32 %uhi_4_q32, 255
  %uhi_4_qh0s = shl i32 %uhi_4_qh32, 8
  %uhi_4_qh0m = and i32 %uhi_4_qh0s, 1792
  %uhi_4_gi0  = or i32 %uhi_4_qs0, %uhi_4_qh0m
  %uhi_4_gi0_64 = zext i32 %uhi_4_gi0 to i64
  %uhi_4_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_4_gi0_64
  %uhi_4_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_4_pg0, align 16
  %uhi_4_gh0  = bitcast <4 x i32> %uhi_4_gr0 to <8 x half>
  %uhi_4_qs1  = lshr i32 %uhi_4_q32, 8
  %uhi_4_qh1s = shl i32 %uhi_4_qh32, 4
  %uhi_4_qh1m = and i32 %uhi_4_qh1s, 1792
  %uhi_4_gi1  = or i32 %uhi_4_qs1, %uhi_4_qh1m
  %uhi_4_gi1_64 = zext i32 %uhi_4_gi1 to i64
  %uhi_4_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_4_gi1_64
  %uhi_4_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_4_pg1, align 16
  %uhi_4_gh1  = bitcast <4 x i32> %uhi_4_gr1 to <8 x half>
  %uhi_4_scr  = lshr i32 %uhi_sclo, 16
  %uhi_4_sc3  = and i32 %uhi_4_scr, 7
  %uhi_4_sc2  = shl i32 %uhi_4_sc3, 1
  %uhi_4_sco  = or i32 %uhi_4_sc2, 1
  %uhi_4_scf  = uitofp i32 %uhi_4_sco to float
  %uhi_4_dl   = fmul float %uhi_d, %uhi_4_scf
  %uhi_4_db0  = and i32 %uhi_4_qh32, 8
  %uhi_4_dn0  = icmp ne i32 %uhi_4_db0, 0
  %uhi_4_del0 = select i1 %uhi_4_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_4_bs0  = fmul float %uhi_4_dl, %uhi_4_del0
  %uhi_4_db1  = and i32 %uhi_4_qh32, 128
  %uhi_4_dn1  = icmp ne i32 %uhi_4_db1, 0
  %uhi_4_del1 = select i1 %uhi_4_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_4_bs1  = fmul float %uhi_4_dl, %uhi_4_del1
  %uhi_4_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_4_gh0, float %uhi_4_dl, float %uhi_4_bs0)
  %uhi_4_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_4_gh1, float %uhi_4_dl, float %uhi_4_bs1)
  %wbu_hi_4  = shufflevector <8 x half> %uhi_4_w0, <8 x half> %uhi_4_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_4, <16 x half> %wbg_hi_4, <8 x float> %ga0_hi_3)
  %ua0_hi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_4, <16 x half> %wbu_hi_4, <8 x float> %ua0_hi_3)
  %ga1_hi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_4, <16 x half> %wbg_hi_4, <8 x float> %ga1_hi_3)
  %ua1_hi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_4, <16 x half> %wbu_hi_4, <8 x float> %ua1_hi_3)
  %px0_hi_5 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 80
  %xa0_hi_5 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_5)
  %px1_hi_5 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 80
  %xa1_hi_5 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_5)
  %ghi_5_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 2
  %ghi_5_q32  = lshr i32 %ghi_5_qw, 16
  %ghi_5_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 1
  %ghi_5_qhr  = lshr i32 %ghi_5_qhw, 8
  %ghi_5_qh32 = and i32 %ghi_5_qhr, 255
  %ghi_5_qs0  = and i32 %ghi_5_q32, 255
  %ghi_5_qh0s = shl i32 %ghi_5_qh32, 8
  %ghi_5_qh0m = and i32 %ghi_5_qh0s, 1792
  %ghi_5_gi0  = or i32 %ghi_5_qs0, %ghi_5_qh0m
  %ghi_5_gi0_64 = zext i32 %ghi_5_gi0 to i64
  %ghi_5_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_5_gi0_64
  %ghi_5_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_5_pg0, align 16
  %ghi_5_gh0  = bitcast <4 x i32> %ghi_5_gr0 to <8 x half>
  %ghi_5_qs1  = lshr i32 %ghi_5_q32, 8
  %ghi_5_qh1s = shl i32 %ghi_5_qh32, 4
  %ghi_5_qh1m = and i32 %ghi_5_qh1s, 1792
  %ghi_5_gi1  = or i32 %ghi_5_qs1, %ghi_5_qh1m
  %ghi_5_gi1_64 = zext i32 %ghi_5_gi1 to i64
  %ghi_5_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_5_gi1_64
  %ghi_5_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_5_pg1, align 16
  %ghi_5_gh1  = bitcast <4 x i32> %ghi_5_gr1 to <8 x half>
  %ghi_5_scr  = lshr i32 %ghi_sclo, 19
  %ghi_5_sc3  = and i32 %ghi_5_scr, 7
  %ghi_5_sc2  = shl i32 %ghi_5_sc3, 1
  %ghi_5_sco  = or i32 %ghi_5_sc2, 1
  %ghi_5_scf  = uitofp i32 %ghi_5_sco to float
  %ghi_5_dl   = fmul float %ghi_d, %ghi_5_scf
  %ghi_5_db0  = and i32 %ghi_5_qh32, 8
  %ghi_5_dn0  = icmp ne i32 %ghi_5_db0, 0
  %ghi_5_del0 = select i1 %ghi_5_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_5_bs0  = fmul float %ghi_5_dl, %ghi_5_del0
  %ghi_5_db1  = and i32 %ghi_5_qh32, 128
  %ghi_5_dn1  = icmp ne i32 %ghi_5_db1, 0
  %ghi_5_del1 = select i1 %ghi_5_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_5_bs1  = fmul float %ghi_5_dl, %ghi_5_del1
  %ghi_5_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_5_gh0, float %ghi_5_dl, float %ghi_5_bs0)
  %ghi_5_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_5_gh1, float %ghi_5_dl, float %ghi_5_bs1)
  %wbg_hi_5  = shufflevector <8 x half> %ghi_5_w0, <8 x half> %ghi_5_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_5_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 2
  %uhi_5_q32  = lshr i32 %uhi_5_qw, 16
  %uhi_5_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 1
  %uhi_5_qhr  = lshr i32 %uhi_5_qhw, 8
  %uhi_5_qh32 = and i32 %uhi_5_qhr, 255
  %uhi_5_qs0  = and i32 %uhi_5_q32, 255
  %uhi_5_qh0s = shl i32 %uhi_5_qh32, 8
  %uhi_5_qh0m = and i32 %uhi_5_qh0s, 1792
  %uhi_5_gi0  = or i32 %uhi_5_qs0, %uhi_5_qh0m
  %uhi_5_gi0_64 = zext i32 %uhi_5_gi0 to i64
  %uhi_5_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_5_gi0_64
  %uhi_5_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_5_pg0, align 16
  %uhi_5_gh0  = bitcast <4 x i32> %uhi_5_gr0 to <8 x half>
  %uhi_5_qs1  = lshr i32 %uhi_5_q32, 8
  %uhi_5_qh1s = shl i32 %uhi_5_qh32, 4
  %uhi_5_qh1m = and i32 %uhi_5_qh1s, 1792
  %uhi_5_gi1  = or i32 %uhi_5_qs1, %uhi_5_qh1m
  %uhi_5_gi1_64 = zext i32 %uhi_5_gi1 to i64
  %uhi_5_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_5_gi1_64
  %uhi_5_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_5_pg1, align 16
  %uhi_5_gh1  = bitcast <4 x i32> %uhi_5_gr1 to <8 x half>
  %uhi_5_scr  = lshr i32 %uhi_sclo, 19
  %uhi_5_sc3  = and i32 %uhi_5_scr, 7
  %uhi_5_sc2  = shl i32 %uhi_5_sc3, 1
  %uhi_5_sco  = or i32 %uhi_5_sc2, 1
  %uhi_5_scf  = uitofp i32 %uhi_5_sco to float
  %uhi_5_dl   = fmul float %uhi_d, %uhi_5_scf
  %uhi_5_db0  = and i32 %uhi_5_qh32, 8
  %uhi_5_dn0  = icmp ne i32 %uhi_5_db0, 0
  %uhi_5_del0 = select i1 %uhi_5_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_5_bs0  = fmul float %uhi_5_dl, %uhi_5_del0
  %uhi_5_db1  = and i32 %uhi_5_qh32, 128
  %uhi_5_dn1  = icmp ne i32 %uhi_5_db1, 0
  %uhi_5_del1 = select i1 %uhi_5_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_5_bs1  = fmul float %uhi_5_dl, %uhi_5_del1
  %uhi_5_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_5_gh0, float %uhi_5_dl, float %uhi_5_bs0)
  %uhi_5_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_5_gh1, float %uhi_5_dl, float %uhi_5_bs1)
  %wbu_hi_5  = shufflevector <8 x half> %uhi_5_w0, <8 x half> %uhi_5_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_5, <16 x half> %wbg_hi_5, <8 x float> %ga0_hi_4)
  %ua0_hi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_5, <16 x half> %wbu_hi_5, <8 x float> %ua0_hi_4)
  %ga1_hi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_5, <16 x half> %wbg_hi_5, <8 x float> %ga1_hi_4)
  %ua1_hi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_5, <16 x half> %wbu_hi_5, <8 x float> %ua1_hi_4)
  %px0_hi_6 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 96
  %xa0_hi_6 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_6)
  %px1_hi_6 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 96
  %xa1_hi_6 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_6)
  %ghi_6_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 3
  %ghi_6_q32  = and i32 %ghi_6_qw, 65535
  %ghi_6_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 1
  %ghi_6_qhr  = lshr i32 %ghi_6_qhw, 16
  %ghi_6_qh32 = and i32 %ghi_6_qhr, 255
  %ghi_6_qs0  = and i32 %ghi_6_q32, 255
  %ghi_6_qh0s = shl i32 %ghi_6_qh32, 8
  %ghi_6_qh0m = and i32 %ghi_6_qh0s, 1792
  %ghi_6_gi0  = or i32 %ghi_6_qs0, %ghi_6_qh0m
  %ghi_6_gi0_64 = zext i32 %ghi_6_gi0 to i64
  %ghi_6_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_6_gi0_64
  %ghi_6_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_6_pg0, align 16
  %ghi_6_gh0  = bitcast <4 x i32> %ghi_6_gr0 to <8 x half>
  %ghi_6_qs1  = lshr i32 %ghi_6_q32, 8
  %ghi_6_qh1s = shl i32 %ghi_6_qh32, 4
  %ghi_6_qh1m = and i32 %ghi_6_qh1s, 1792
  %ghi_6_gi1  = or i32 %ghi_6_qs1, %ghi_6_qh1m
  %ghi_6_gi1_64 = zext i32 %ghi_6_gi1 to i64
  %ghi_6_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_6_gi1_64
  %ghi_6_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_6_pg1, align 16
  %ghi_6_gh1  = bitcast <4 x i32> %ghi_6_gr1 to <8 x half>
  %ghi_6_scr  = lshr i32 %ghi_sclo, 22
  %ghi_6_sc3  = and i32 %ghi_6_scr, 7
  %ghi_6_sc2  = shl i32 %ghi_6_sc3, 1
  %ghi_6_sco  = or i32 %ghi_6_sc2, 1
  %ghi_6_scf  = uitofp i32 %ghi_6_sco to float
  %ghi_6_dl   = fmul float %ghi_d, %ghi_6_scf
  %ghi_6_db0  = and i32 %ghi_6_qh32, 8
  %ghi_6_dn0  = icmp ne i32 %ghi_6_db0, 0
  %ghi_6_del0 = select i1 %ghi_6_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_6_bs0  = fmul float %ghi_6_dl, %ghi_6_del0
  %ghi_6_db1  = and i32 %ghi_6_qh32, 128
  %ghi_6_dn1  = icmp ne i32 %ghi_6_db1, 0
  %ghi_6_del1 = select i1 %ghi_6_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_6_bs1  = fmul float %ghi_6_dl, %ghi_6_del1
  %ghi_6_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_6_gh0, float %ghi_6_dl, float %ghi_6_bs0)
  %ghi_6_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_6_gh1, float %ghi_6_dl, float %ghi_6_bs1)
  %wbg_hi_6  = shufflevector <8 x half> %ghi_6_w0, <8 x half> %ghi_6_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_6_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 3
  %uhi_6_q32  = and i32 %uhi_6_qw, 65535
  %uhi_6_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 1
  %uhi_6_qhr  = lshr i32 %uhi_6_qhw, 16
  %uhi_6_qh32 = and i32 %uhi_6_qhr, 255
  %uhi_6_qs0  = and i32 %uhi_6_q32, 255
  %uhi_6_qh0s = shl i32 %uhi_6_qh32, 8
  %uhi_6_qh0m = and i32 %uhi_6_qh0s, 1792
  %uhi_6_gi0  = or i32 %uhi_6_qs0, %uhi_6_qh0m
  %uhi_6_gi0_64 = zext i32 %uhi_6_gi0 to i64
  %uhi_6_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_6_gi0_64
  %uhi_6_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_6_pg0, align 16
  %uhi_6_gh0  = bitcast <4 x i32> %uhi_6_gr0 to <8 x half>
  %uhi_6_qs1  = lshr i32 %uhi_6_q32, 8
  %uhi_6_qh1s = shl i32 %uhi_6_qh32, 4
  %uhi_6_qh1m = and i32 %uhi_6_qh1s, 1792
  %uhi_6_gi1  = or i32 %uhi_6_qs1, %uhi_6_qh1m
  %uhi_6_gi1_64 = zext i32 %uhi_6_gi1 to i64
  %uhi_6_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_6_gi1_64
  %uhi_6_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_6_pg1, align 16
  %uhi_6_gh1  = bitcast <4 x i32> %uhi_6_gr1 to <8 x half>
  %uhi_6_scr  = lshr i32 %uhi_sclo, 22
  %uhi_6_sc3  = and i32 %uhi_6_scr, 7
  %uhi_6_sc2  = shl i32 %uhi_6_sc3, 1
  %uhi_6_sco  = or i32 %uhi_6_sc2, 1
  %uhi_6_scf  = uitofp i32 %uhi_6_sco to float
  %uhi_6_dl   = fmul float %uhi_d, %uhi_6_scf
  %uhi_6_db0  = and i32 %uhi_6_qh32, 8
  %uhi_6_dn0  = icmp ne i32 %uhi_6_db0, 0
  %uhi_6_del0 = select i1 %uhi_6_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_6_bs0  = fmul float %uhi_6_dl, %uhi_6_del0
  %uhi_6_db1  = and i32 %uhi_6_qh32, 128
  %uhi_6_dn1  = icmp ne i32 %uhi_6_db1, 0
  %uhi_6_del1 = select i1 %uhi_6_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_6_bs1  = fmul float %uhi_6_dl, %uhi_6_del1
  %uhi_6_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_6_gh0, float %uhi_6_dl, float %uhi_6_bs0)
  %uhi_6_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_6_gh1, float %uhi_6_dl, float %uhi_6_bs1)
  %wbu_hi_6  = shufflevector <8 x half> %uhi_6_w0, <8 x half> %uhi_6_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_6, <16 x half> %wbg_hi_6, <8 x float> %ga0_hi_5)
  %ua0_hi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_6, <16 x half> %wbu_hi_6, <8 x float> %ua0_hi_5)
  %ga1_hi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_6, <16 x half> %wbg_hi_6, <8 x float> %ga1_hi_5)
  %ua1_hi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_6, <16 x half> %wbu_hi_6, <8 x float> %ua1_hi_5)
  %px0_hi_7 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 112
  %xa0_hi_7 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_7)
  %px1_hi_7 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 112
  %xa1_hi_7 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_7)
  %ghi_7_qw   = extractelement <4 x i32> %ghi_qs_v0, i32 3
  %ghi_7_q32  = lshr i32 %ghi_7_qw, 16
  %ghi_7_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 1
  %ghi_7_qhr  = lshr i32 %ghi_7_qhw, 24
  %ghi_7_qh32 = and i32 %ghi_7_qhr, 255
  %ghi_7_qs0  = and i32 %ghi_7_q32, 255
  %ghi_7_qh0s = shl i32 %ghi_7_qh32, 8
  %ghi_7_qh0m = and i32 %ghi_7_qh0s, 1792
  %ghi_7_gi0  = or i32 %ghi_7_qs0, %ghi_7_qh0m
  %ghi_7_gi0_64 = zext i32 %ghi_7_gi0 to i64
  %ghi_7_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_7_gi0_64
  %ghi_7_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_7_pg0, align 16
  %ghi_7_gh0  = bitcast <4 x i32> %ghi_7_gr0 to <8 x half>
  %ghi_7_qs1  = lshr i32 %ghi_7_q32, 8
  %ghi_7_qh1s = shl i32 %ghi_7_qh32, 4
  %ghi_7_qh1m = and i32 %ghi_7_qh1s, 1792
  %ghi_7_gi1  = or i32 %ghi_7_qs1, %ghi_7_qh1m
  %ghi_7_gi1_64 = zext i32 %ghi_7_gi1 to i64
  %ghi_7_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_7_gi1_64
  %ghi_7_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_7_pg1, align 16
  %ghi_7_gh1  = bitcast <4 x i32> %ghi_7_gr1 to <8 x half>
  %ghi_7_scr  = lshr i32 %ghi_sclo, 25
  %ghi_7_sc3  = and i32 %ghi_7_scr, 7
  %ghi_7_sc2  = shl i32 %ghi_7_sc3, 1
  %ghi_7_sco  = or i32 %ghi_7_sc2, 1
  %ghi_7_scf  = uitofp i32 %ghi_7_sco to float
  %ghi_7_dl   = fmul float %ghi_d, %ghi_7_scf
  %ghi_7_db0  = and i32 %ghi_7_qh32, 8
  %ghi_7_dn0  = icmp ne i32 %ghi_7_db0, 0
  %ghi_7_del0 = select i1 %ghi_7_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_7_bs0  = fmul float %ghi_7_dl, %ghi_7_del0
  %ghi_7_db1  = and i32 %ghi_7_qh32, 128
  %ghi_7_dn1  = icmp ne i32 %ghi_7_db1, 0
  %ghi_7_del1 = select i1 %ghi_7_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_7_bs1  = fmul float %ghi_7_dl, %ghi_7_del1
  %ghi_7_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_7_gh0, float %ghi_7_dl, float %ghi_7_bs0)
  %ghi_7_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_7_gh1, float %ghi_7_dl, float %ghi_7_bs1)
  %wbg_hi_7  = shufflevector <8 x half> %ghi_7_w0, <8 x half> %ghi_7_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_7_qw   = extractelement <4 x i32> %uhi_qs_v0, i32 3
  %uhi_7_q32  = lshr i32 %uhi_7_qw, 16
  %uhi_7_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 1
  %uhi_7_qhr  = lshr i32 %uhi_7_qhw, 24
  %uhi_7_qh32 = and i32 %uhi_7_qhr, 255
  %uhi_7_qs0  = and i32 %uhi_7_q32, 255
  %uhi_7_qh0s = shl i32 %uhi_7_qh32, 8
  %uhi_7_qh0m = and i32 %uhi_7_qh0s, 1792
  %uhi_7_gi0  = or i32 %uhi_7_qs0, %uhi_7_qh0m
  %uhi_7_gi0_64 = zext i32 %uhi_7_gi0 to i64
  %uhi_7_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_7_gi0_64
  %uhi_7_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_7_pg0, align 16
  %uhi_7_gh0  = bitcast <4 x i32> %uhi_7_gr0 to <8 x half>
  %uhi_7_qs1  = lshr i32 %uhi_7_q32, 8
  %uhi_7_qh1s = shl i32 %uhi_7_qh32, 4
  %uhi_7_qh1m = and i32 %uhi_7_qh1s, 1792
  %uhi_7_gi1  = or i32 %uhi_7_qs1, %uhi_7_qh1m
  %uhi_7_gi1_64 = zext i32 %uhi_7_gi1 to i64
  %uhi_7_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_7_gi1_64
  %uhi_7_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_7_pg1, align 16
  %uhi_7_gh1  = bitcast <4 x i32> %uhi_7_gr1 to <8 x half>
  %uhi_7_scr  = lshr i32 %uhi_sclo, 25
  %uhi_7_sc3  = and i32 %uhi_7_scr, 7
  %uhi_7_sc2  = shl i32 %uhi_7_sc3, 1
  %uhi_7_sco  = or i32 %uhi_7_sc2, 1
  %uhi_7_scf  = uitofp i32 %uhi_7_sco to float
  %uhi_7_dl   = fmul float %uhi_d, %uhi_7_scf
  %uhi_7_db0  = and i32 %uhi_7_qh32, 8
  %uhi_7_dn0  = icmp ne i32 %uhi_7_db0, 0
  %uhi_7_del0 = select i1 %uhi_7_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_7_bs0  = fmul float %uhi_7_dl, %uhi_7_del0
  %uhi_7_db1  = and i32 %uhi_7_qh32, 128
  %uhi_7_dn1  = icmp ne i32 %uhi_7_db1, 0
  %uhi_7_del1 = select i1 %uhi_7_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_7_bs1  = fmul float %uhi_7_dl, %uhi_7_del1
  %uhi_7_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_7_gh0, float %uhi_7_dl, float %uhi_7_bs0)
  %uhi_7_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_7_gh1, float %uhi_7_dl, float %uhi_7_bs1)
  %wbu_hi_7  = shufflevector <8 x half> %uhi_7_w0, <8 x half> %uhi_7_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_7, <16 x half> %wbg_hi_7, <8 x float> %ga0_hi_6)
  %ua0_hi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_7, <16 x half> %wbu_hi_7, <8 x float> %ua0_hi_6)
  %ga1_hi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_7, <16 x half> %wbg_hi_7, <8 x float> %ga1_hi_6)
  %ua1_hi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_7, <16 x half> %wbu_hi_7, <8 x float> %ua1_hi_6)
  %px0_hi_8 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 128
  %xa0_hi_8 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_8)
  %px1_hi_8 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 128
  %xa1_hi_8 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_8)
  %ghi_8_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 0
  %ghi_8_q32  = and i32 %ghi_8_qw, 65535
  %ghi_8_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 2
  %ghi_8_qh32 = and i32 %ghi_8_qhw, 255
  %ghi_8_qs0  = and i32 %ghi_8_q32, 255
  %ghi_8_qh0s = shl i32 %ghi_8_qh32, 8
  %ghi_8_qh0m = and i32 %ghi_8_qh0s, 1792
  %ghi_8_gi0  = or i32 %ghi_8_qs0, %ghi_8_qh0m
  %ghi_8_gi0_64 = zext i32 %ghi_8_gi0 to i64
  %ghi_8_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_8_gi0_64
  %ghi_8_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_8_pg0, align 16
  %ghi_8_gh0  = bitcast <4 x i32> %ghi_8_gr0 to <8 x half>
  %ghi_8_qs1  = lshr i32 %ghi_8_q32, 8
  %ghi_8_qh1s = shl i32 %ghi_8_qh32, 4
  %ghi_8_qh1m = and i32 %ghi_8_qh1s, 1792
  %ghi_8_gi1  = or i32 %ghi_8_qs1, %ghi_8_qh1m
  %ghi_8_gi1_64 = zext i32 %ghi_8_gi1 to i64
  %ghi_8_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_8_gi1_64
  %ghi_8_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_8_pg1, align 16
  %ghi_8_gh1  = bitcast <4 x i32> %ghi_8_gr1 to <8 x half>
  %ghi_8_sc3  = and i32 %ghi_schi, 7
  %ghi_8_sc2  = shl i32 %ghi_8_sc3, 1
  %ghi_8_sco  = or i32 %ghi_8_sc2, 1
  %ghi_8_scf  = uitofp i32 %ghi_8_sco to float
  %ghi_8_dl   = fmul float %ghi_d, %ghi_8_scf
  %ghi_8_db0  = and i32 %ghi_8_qh32, 8
  %ghi_8_dn0  = icmp ne i32 %ghi_8_db0, 0
  %ghi_8_del0 = select i1 %ghi_8_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_8_bs0  = fmul float %ghi_8_dl, %ghi_8_del0
  %ghi_8_db1  = and i32 %ghi_8_qh32, 128
  %ghi_8_dn1  = icmp ne i32 %ghi_8_db1, 0
  %ghi_8_del1 = select i1 %ghi_8_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_8_bs1  = fmul float %ghi_8_dl, %ghi_8_del1
  %ghi_8_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_8_gh0, float %ghi_8_dl, float %ghi_8_bs0)
  %ghi_8_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_8_gh1, float %ghi_8_dl, float %ghi_8_bs1)
  %wbg_hi_8  = shufflevector <8 x half> %ghi_8_w0, <8 x half> %ghi_8_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_8_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 0
  %uhi_8_q32  = and i32 %uhi_8_qw, 65535
  %uhi_8_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 2
  %uhi_8_qh32 = and i32 %uhi_8_qhw, 255
  %uhi_8_qs0  = and i32 %uhi_8_q32, 255
  %uhi_8_qh0s = shl i32 %uhi_8_qh32, 8
  %uhi_8_qh0m = and i32 %uhi_8_qh0s, 1792
  %uhi_8_gi0  = or i32 %uhi_8_qs0, %uhi_8_qh0m
  %uhi_8_gi0_64 = zext i32 %uhi_8_gi0 to i64
  %uhi_8_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_8_gi0_64
  %uhi_8_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_8_pg0, align 16
  %uhi_8_gh0  = bitcast <4 x i32> %uhi_8_gr0 to <8 x half>
  %uhi_8_qs1  = lshr i32 %uhi_8_q32, 8
  %uhi_8_qh1s = shl i32 %uhi_8_qh32, 4
  %uhi_8_qh1m = and i32 %uhi_8_qh1s, 1792
  %uhi_8_gi1  = or i32 %uhi_8_qs1, %uhi_8_qh1m
  %uhi_8_gi1_64 = zext i32 %uhi_8_gi1 to i64
  %uhi_8_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_8_gi1_64
  %uhi_8_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_8_pg1, align 16
  %uhi_8_gh1  = bitcast <4 x i32> %uhi_8_gr1 to <8 x half>
  %uhi_8_sc3  = and i32 %uhi_schi, 7
  %uhi_8_sc2  = shl i32 %uhi_8_sc3, 1
  %uhi_8_sco  = or i32 %uhi_8_sc2, 1
  %uhi_8_scf  = uitofp i32 %uhi_8_sco to float
  %uhi_8_dl   = fmul float %uhi_d, %uhi_8_scf
  %uhi_8_db0  = and i32 %uhi_8_qh32, 8
  %uhi_8_dn0  = icmp ne i32 %uhi_8_db0, 0
  %uhi_8_del0 = select i1 %uhi_8_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_8_bs0  = fmul float %uhi_8_dl, %uhi_8_del0
  %uhi_8_db1  = and i32 %uhi_8_qh32, 128
  %uhi_8_dn1  = icmp ne i32 %uhi_8_db1, 0
  %uhi_8_del1 = select i1 %uhi_8_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_8_bs1  = fmul float %uhi_8_dl, %uhi_8_del1
  %uhi_8_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_8_gh0, float %uhi_8_dl, float %uhi_8_bs0)
  %uhi_8_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_8_gh1, float %uhi_8_dl, float %uhi_8_bs1)
  %wbu_hi_8  = shufflevector <8 x half> %uhi_8_w0, <8 x half> %uhi_8_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_8, <16 x half> %wbg_hi_8, <8 x float> %ga0_hi_7)
  %ua0_hi_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_8, <16 x half> %wbu_hi_8, <8 x float> %ua0_hi_7)
  %ga1_hi_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_8, <16 x half> %wbg_hi_8, <8 x float> %ga1_hi_7)
  %ua1_hi_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_8, <16 x half> %wbu_hi_8, <8 x float> %ua1_hi_7)
  %px0_hi_9 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 144
  %xa0_hi_9 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_9)
  %px1_hi_9 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 144
  %xa1_hi_9 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_9)
  %ghi_9_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 0
  %ghi_9_q32  = lshr i32 %ghi_9_qw, 16
  %ghi_9_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 2
  %ghi_9_qhr  = lshr i32 %ghi_9_qhw, 8
  %ghi_9_qh32 = and i32 %ghi_9_qhr, 255
  %ghi_9_qs0  = and i32 %ghi_9_q32, 255
  %ghi_9_qh0s = shl i32 %ghi_9_qh32, 8
  %ghi_9_qh0m = and i32 %ghi_9_qh0s, 1792
  %ghi_9_gi0  = or i32 %ghi_9_qs0, %ghi_9_qh0m
  %ghi_9_gi0_64 = zext i32 %ghi_9_gi0 to i64
  %ghi_9_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_9_gi0_64
  %ghi_9_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_9_pg0, align 16
  %ghi_9_gh0  = bitcast <4 x i32> %ghi_9_gr0 to <8 x half>
  %ghi_9_qs1  = lshr i32 %ghi_9_q32, 8
  %ghi_9_qh1s = shl i32 %ghi_9_qh32, 4
  %ghi_9_qh1m = and i32 %ghi_9_qh1s, 1792
  %ghi_9_gi1  = or i32 %ghi_9_qs1, %ghi_9_qh1m
  %ghi_9_gi1_64 = zext i32 %ghi_9_gi1 to i64
  %ghi_9_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_9_gi1_64
  %ghi_9_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_9_pg1, align 16
  %ghi_9_gh1  = bitcast <4 x i32> %ghi_9_gr1 to <8 x half>
  %ghi_9_scr  = lshr i32 %ghi_schi, 3
  %ghi_9_sc3  = and i32 %ghi_9_scr, 7
  %ghi_9_sc2  = shl i32 %ghi_9_sc3, 1
  %ghi_9_sco  = or i32 %ghi_9_sc2, 1
  %ghi_9_scf  = uitofp i32 %ghi_9_sco to float
  %ghi_9_dl   = fmul float %ghi_d, %ghi_9_scf
  %ghi_9_db0  = and i32 %ghi_9_qh32, 8
  %ghi_9_dn0  = icmp ne i32 %ghi_9_db0, 0
  %ghi_9_del0 = select i1 %ghi_9_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_9_bs0  = fmul float %ghi_9_dl, %ghi_9_del0
  %ghi_9_db1  = and i32 %ghi_9_qh32, 128
  %ghi_9_dn1  = icmp ne i32 %ghi_9_db1, 0
  %ghi_9_del1 = select i1 %ghi_9_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_9_bs1  = fmul float %ghi_9_dl, %ghi_9_del1
  %ghi_9_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_9_gh0, float %ghi_9_dl, float %ghi_9_bs0)
  %ghi_9_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_9_gh1, float %ghi_9_dl, float %ghi_9_bs1)
  %wbg_hi_9  = shufflevector <8 x half> %ghi_9_w0, <8 x half> %ghi_9_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_9_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 0
  %uhi_9_q32  = lshr i32 %uhi_9_qw, 16
  %uhi_9_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 2
  %uhi_9_qhr  = lshr i32 %uhi_9_qhw, 8
  %uhi_9_qh32 = and i32 %uhi_9_qhr, 255
  %uhi_9_qs0  = and i32 %uhi_9_q32, 255
  %uhi_9_qh0s = shl i32 %uhi_9_qh32, 8
  %uhi_9_qh0m = and i32 %uhi_9_qh0s, 1792
  %uhi_9_gi0  = or i32 %uhi_9_qs0, %uhi_9_qh0m
  %uhi_9_gi0_64 = zext i32 %uhi_9_gi0 to i64
  %uhi_9_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_9_gi0_64
  %uhi_9_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_9_pg0, align 16
  %uhi_9_gh0  = bitcast <4 x i32> %uhi_9_gr0 to <8 x half>
  %uhi_9_qs1  = lshr i32 %uhi_9_q32, 8
  %uhi_9_qh1s = shl i32 %uhi_9_qh32, 4
  %uhi_9_qh1m = and i32 %uhi_9_qh1s, 1792
  %uhi_9_gi1  = or i32 %uhi_9_qs1, %uhi_9_qh1m
  %uhi_9_gi1_64 = zext i32 %uhi_9_gi1 to i64
  %uhi_9_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_9_gi1_64
  %uhi_9_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_9_pg1, align 16
  %uhi_9_gh1  = bitcast <4 x i32> %uhi_9_gr1 to <8 x half>
  %uhi_9_scr  = lshr i32 %uhi_schi, 3
  %uhi_9_sc3  = and i32 %uhi_9_scr, 7
  %uhi_9_sc2  = shl i32 %uhi_9_sc3, 1
  %uhi_9_sco  = or i32 %uhi_9_sc2, 1
  %uhi_9_scf  = uitofp i32 %uhi_9_sco to float
  %uhi_9_dl   = fmul float %uhi_d, %uhi_9_scf
  %uhi_9_db0  = and i32 %uhi_9_qh32, 8
  %uhi_9_dn0  = icmp ne i32 %uhi_9_db0, 0
  %uhi_9_del0 = select i1 %uhi_9_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_9_bs0  = fmul float %uhi_9_dl, %uhi_9_del0
  %uhi_9_db1  = and i32 %uhi_9_qh32, 128
  %uhi_9_dn1  = icmp ne i32 %uhi_9_db1, 0
  %uhi_9_del1 = select i1 %uhi_9_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_9_bs1  = fmul float %uhi_9_dl, %uhi_9_del1
  %uhi_9_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_9_gh0, float %uhi_9_dl, float %uhi_9_bs0)
  %uhi_9_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_9_gh1, float %uhi_9_dl, float %uhi_9_bs1)
  %wbu_hi_9  = shufflevector <8 x half> %uhi_9_w0, <8 x half> %uhi_9_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_9, <16 x half> %wbg_hi_9, <8 x float> %ga0_hi_8)
  %ua0_hi_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_9, <16 x half> %wbu_hi_9, <8 x float> %ua0_hi_8)
  %ga1_hi_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_9, <16 x half> %wbg_hi_9, <8 x float> %ga1_hi_8)
  %ua1_hi_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_9, <16 x half> %wbu_hi_9, <8 x float> %ua1_hi_8)
  %px0_hi_10 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 160
  %xa0_hi_10 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_10)
  %px1_hi_10 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 160
  %xa1_hi_10 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_10)
  %ghi_10_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 1
  %ghi_10_q32  = and i32 %ghi_10_qw, 65535
  %ghi_10_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 2
  %ghi_10_qhr  = lshr i32 %ghi_10_qhw, 16
  %ghi_10_qh32 = and i32 %ghi_10_qhr, 255
  %ghi_10_qs0  = and i32 %ghi_10_q32, 255
  %ghi_10_qh0s = shl i32 %ghi_10_qh32, 8
  %ghi_10_qh0m = and i32 %ghi_10_qh0s, 1792
  %ghi_10_gi0  = or i32 %ghi_10_qs0, %ghi_10_qh0m
  %ghi_10_gi0_64 = zext i32 %ghi_10_gi0 to i64
  %ghi_10_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_10_gi0_64
  %ghi_10_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_10_pg0, align 16
  %ghi_10_gh0  = bitcast <4 x i32> %ghi_10_gr0 to <8 x half>
  %ghi_10_qs1  = lshr i32 %ghi_10_q32, 8
  %ghi_10_qh1s = shl i32 %ghi_10_qh32, 4
  %ghi_10_qh1m = and i32 %ghi_10_qh1s, 1792
  %ghi_10_gi1  = or i32 %ghi_10_qs1, %ghi_10_qh1m
  %ghi_10_gi1_64 = zext i32 %ghi_10_gi1 to i64
  %ghi_10_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_10_gi1_64
  %ghi_10_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_10_pg1, align 16
  %ghi_10_gh1  = bitcast <4 x i32> %ghi_10_gr1 to <8 x half>
  %ghi_10_scr  = lshr i32 %ghi_schi, 6
  %ghi_10_sc3  = and i32 %ghi_10_scr, 7
  %ghi_10_sc2  = shl i32 %ghi_10_sc3, 1
  %ghi_10_sco  = or i32 %ghi_10_sc2, 1
  %ghi_10_scf  = uitofp i32 %ghi_10_sco to float
  %ghi_10_dl   = fmul float %ghi_d, %ghi_10_scf
  %ghi_10_db0  = and i32 %ghi_10_qh32, 8
  %ghi_10_dn0  = icmp ne i32 %ghi_10_db0, 0
  %ghi_10_del0 = select i1 %ghi_10_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_10_bs0  = fmul float %ghi_10_dl, %ghi_10_del0
  %ghi_10_db1  = and i32 %ghi_10_qh32, 128
  %ghi_10_dn1  = icmp ne i32 %ghi_10_db1, 0
  %ghi_10_del1 = select i1 %ghi_10_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_10_bs1  = fmul float %ghi_10_dl, %ghi_10_del1
  %ghi_10_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_10_gh0, float %ghi_10_dl, float %ghi_10_bs0)
  %ghi_10_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_10_gh1, float %ghi_10_dl, float %ghi_10_bs1)
  %wbg_hi_10  = shufflevector <8 x half> %ghi_10_w0, <8 x half> %ghi_10_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_10_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 1
  %uhi_10_q32  = and i32 %uhi_10_qw, 65535
  %uhi_10_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 2
  %uhi_10_qhr  = lshr i32 %uhi_10_qhw, 16
  %uhi_10_qh32 = and i32 %uhi_10_qhr, 255
  %uhi_10_qs0  = and i32 %uhi_10_q32, 255
  %uhi_10_qh0s = shl i32 %uhi_10_qh32, 8
  %uhi_10_qh0m = and i32 %uhi_10_qh0s, 1792
  %uhi_10_gi0  = or i32 %uhi_10_qs0, %uhi_10_qh0m
  %uhi_10_gi0_64 = zext i32 %uhi_10_gi0 to i64
  %uhi_10_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_10_gi0_64
  %uhi_10_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_10_pg0, align 16
  %uhi_10_gh0  = bitcast <4 x i32> %uhi_10_gr0 to <8 x half>
  %uhi_10_qs1  = lshr i32 %uhi_10_q32, 8
  %uhi_10_qh1s = shl i32 %uhi_10_qh32, 4
  %uhi_10_qh1m = and i32 %uhi_10_qh1s, 1792
  %uhi_10_gi1  = or i32 %uhi_10_qs1, %uhi_10_qh1m
  %uhi_10_gi1_64 = zext i32 %uhi_10_gi1 to i64
  %uhi_10_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_10_gi1_64
  %uhi_10_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_10_pg1, align 16
  %uhi_10_gh1  = bitcast <4 x i32> %uhi_10_gr1 to <8 x half>
  %uhi_10_scr  = lshr i32 %uhi_schi, 6
  %uhi_10_sc3  = and i32 %uhi_10_scr, 7
  %uhi_10_sc2  = shl i32 %uhi_10_sc3, 1
  %uhi_10_sco  = or i32 %uhi_10_sc2, 1
  %uhi_10_scf  = uitofp i32 %uhi_10_sco to float
  %uhi_10_dl   = fmul float %uhi_d, %uhi_10_scf
  %uhi_10_db0  = and i32 %uhi_10_qh32, 8
  %uhi_10_dn0  = icmp ne i32 %uhi_10_db0, 0
  %uhi_10_del0 = select i1 %uhi_10_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_10_bs0  = fmul float %uhi_10_dl, %uhi_10_del0
  %uhi_10_db1  = and i32 %uhi_10_qh32, 128
  %uhi_10_dn1  = icmp ne i32 %uhi_10_db1, 0
  %uhi_10_del1 = select i1 %uhi_10_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_10_bs1  = fmul float %uhi_10_dl, %uhi_10_del1
  %uhi_10_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_10_gh0, float %uhi_10_dl, float %uhi_10_bs0)
  %uhi_10_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_10_gh1, float %uhi_10_dl, float %uhi_10_bs1)
  %wbu_hi_10  = shufflevector <8 x half> %uhi_10_w0, <8 x half> %uhi_10_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_10, <16 x half> %wbg_hi_10, <8 x float> %ga0_hi_9)
  %ua0_hi_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_10, <16 x half> %wbu_hi_10, <8 x float> %ua0_hi_9)
  %ga1_hi_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_10, <16 x half> %wbg_hi_10, <8 x float> %ga1_hi_9)
  %ua1_hi_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_10, <16 x half> %wbu_hi_10, <8 x float> %ua1_hi_9)
  %px0_hi_11 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 176
  %xa0_hi_11 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_11)
  %px1_hi_11 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 176
  %xa1_hi_11 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_11)
  %ghi_11_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 1
  %ghi_11_q32  = lshr i32 %ghi_11_qw, 16
  %ghi_11_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 2
  %ghi_11_qhr  = lshr i32 %ghi_11_qhw, 24
  %ghi_11_qh32 = and i32 %ghi_11_qhr, 255
  %ghi_11_qs0  = and i32 %ghi_11_q32, 255
  %ghi_11_qh0s = shl i32 %ghi_11_qh32, 8
  %ghi_11_qh0m = and i32 %ghi_11_qh0s, 1792
  %ghi_11_gi0  = or i32 %ghi_11_qs0, %ghi_11_qh0m
  %ghi_11_gi0_64 = zext i32 %ghi_11_gi0 to i64
  %ghi_11_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_11_gi0_64
  %ghi_11_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_11_pg0, align 16
  %ghi_11_gh0  = bitcast <4 x i32> %ghi_11_gr0 to <8 x half>
  %ghi_11_qs1  = lshr i32 %ghi_11_q32, 8
  %ghi_11_qh1s = shl i32 %ghi_11_qh32, 4
  %ghi_11_qh1m = and i32 %ghi_11_qh1s, 1792
  %ghi_11_gi1  = or i32 %ghi_11_qs1, %ghi_11_qh1m
  %ghi_11_gi1_64 = zext i32 %ghi_11_gi1 to i64
  %ghi_11_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_11_gi1_64
  %ghi_11_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_11_pg1, align 16
  %ghi_11_gh1  = bitcast <4 x i32> %ghi_11_gr1 to <8 x half>
  %ghi_11_scr  = lshr i32 %ghi_schi, 9
  %ghi_11_sc3  = and i32 %ghi_11_scr, 7
  %ghi_11_sc2  = shl i32 %ghi_11_sc3, 1
  %ghi_11_sco  = or i32 %ghi_11_sc2, 1
  %ghi_11_scf  = uitofp i32 %ghi_11_sco to float
  %ghi_11_dl   = fmul float %ghi_d, %ghi_11_scf
  %ghi_11_db0  = and i32 %ghi_11_qh32, 8
  %ghi_11_dn0  = icmp ne i32 %ghi_11_db0, 0
  %ghi_11_del0 = select i1 %ghi_11_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_11_bs0  = fmul float %ghi_11_dl, %ghi_11_del0
  %ghi_11_db1  = and i32 %ghi_11_qh32, 128
  %ghi_11_dn1  = icmp ne i32 %ghi_11_db1, 0
  %ghi_11_del1 = select i1 %ghi_11_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_11_bs1  = fmul float %ghi_11_dl, %ghi_11_del1
  %ghi_11_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_11_gh0, float %ghi_11_dl, float %ghi_11_bs0)
  %ghi_11_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_11_gh1, float %ghi_11_dl, float %ghi_11_bs1)
  %wbg_hi_11  = shufflevector <8 x half> %ghi_11_w0, <8 x half> %ghi_11_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_11_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 1
  %uhi_11_q32  = lshr i32 %uhi_11_qw, 16
  %uhi_11_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 2
  %uhi_11_qhr  = lshr i32 %uhi_11_qhw, 24
  %uhi_11_qh32 = and i32 %uhi_11_qhr, 255
  %uhi_11_qs0  = and i32 %uhi_11_q32, 255
  %uhi_11_qh0s = shl i32 %uhi_11_qh32, 8
  %uhi_11_qh0m = and i32 %uhi_11_qh0s, 1792
  %uhi_11_gi0  = or i32 %uhi_11_qs0, %uhi_11_qh0m
  %uhi_11_gi0_64 = zext i32 %uhi_11_gi0 to i64
  %uhi_11_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_11_gi0_64
  %uhi_11_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_11_pg0, align 16
  %uhi_11_gh0  = bitcast <4 x i32> %uhi_11_gr0 to <8 x half>
  %uhi_11_qs1  = lshr i32 %uhi_11_q32, 8
  %uhi_11_qh1s = shl i32 %uhi_11_qh32, 4
  %uhi_11_qh1m = and i32 %uhi_11_qh1s, 1792
  %uhi_11_gi1  = or i32 %uhi_11_qs1, %uhi_11_qh1m
  %uhi_11_gi1_64 = zext i32 %uhi_11_gi1 to i64
  %uhi_11_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_11_gi1_64
  %uhi_11_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_11_pg1, align 16
  %uhi_11_gh1  = bitcast <4 x i32> %uhi_11_gr1 to <8 x half>
  %uhi_11_scr  = lshr i32 %uhi_schi, 9
  %uhi_11_sc3  = and i32 %uhi_11_scr, 7
  %uhi_11_sc2  = shl i32 %uhi_11_sc3, 1
  %uhi_11_sco  = or i32 %uhi_11_sc2, 1
  %uhi_11_scf  = uitofp i32 %uhi_11_sco to float
  %uhi_11_dl   = fmul float %uhi_d, %uhi_11_scf
  %uhi_11_db0  = and i32 %uhi_11_qh32, 8
  %uhi_11_dn0  = icmp ne i32 %uhi_11_db0, 0
  %uhi_11_del0 = select i1 %uhi_11_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_11_bs0  = fmul float %uhi_11_dl, %uhi_11_del0
  %uhi_11_db1  = and i32 %uhi_11_qh32, 128
  %uhi_11_dn1  = icmp ne i32 %uhi_11_db1, 0
  %uhi_11_del1 = select i1 %uhi_11_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_11_bs1  = fmul float %uhi_11_dl, %uhi_11_del1
  %uhi_11_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_11_gh0, float %uhi_11_dl, float %uhi_11_bs0)
  %uhi_11_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_11_gh1, float %uhi_11_dl, float %uhi_11_bs1)
  %wbu_hi_11  = shufflevector <8 x half> %uhi_11_w0, <8 x half> %uhi_11_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_11, <16 x half> %wbg_hi_11, <8 x float> %ga0_hi_10)
  %ua0_hi_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_11, <16 x half> %wbu_hi_11, <8 x float> %ua0_hi_10)
  %ga1_hi_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_11, <16 x half> %wbg_hi_11, <8 x float> %ga1_hi_10)
  %ua1_hi_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_11, <16 x half> %wbu_hi_11, <8 x float> %ua1_hi_10)
  %px0_hi_12 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 192
  %xa0_hi_12 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_12)
  %px1_hi_12 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 192
  %xa1_hi_12 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_12)
  %ghi_12_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 2
  %ghi_12_q32  = and i32 %ghi_12_qw, 65535
  %ghi_12_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 3
  %ghi_12_qh32 = and i32 %ghi_12_qhw, 255
  %ghi_12_qs0  = and i32 %ghi_12_q32, 255
  %ghi_12_qh0s = shl i32 %ghi_12_qh32, 8
  %ghi_12_qh0m = and i32 %ghi_12_qh0s, 1792
  %ghi_12_gi0  = or i32 %ghi_12_qs0, %ghi_12_qh0m
  %ghi_12_gi0_64 = zext i32 %ghi_12_gi0 to i64
  %ghi_12_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_12_gi0_64
  %ghi_12_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_12_pg0, align 16
  %ghi_12_gh0  = bitcast <4 x i32> %ghi_12_gr0 to <8 x half>
  %ghi_12_qs1  = lshr i32 %ghi_12_q32, 8
  %ghi_12_qh1s = shl i32 %ghi_12_qh32, 4
  %ghi_12_qh1m = and i32 %ghi_12_qh1s, 1792
  %ghi_12_gi1  = or i32 %ghi_12_qs1, %ghi_12_qh1m
  %ghi_12_gi1_64 = zext i32 %ghi_12_gi1 to i64
  %ghi_12_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_12_gi1_64
  %ghi_12_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_12_pg1, align 16
  %ghi_12_gh1  = bitcast <4 x i32> %ghi_12_gr1 to <8 x half>
  %ghi_12_scr  = lshr i32 %ghi_schi, 16
  %ghi_12_sc3  = and i32 %ghi_12_scr, 7
  %ghi_12_sc2  = shl i32 %ghi_12_sc3, 1
  %ghi_12_sco  = or i32 %ghi_12_sc2, 1
  %ghi_12_scf  = uitofp i32 %ghi_12_sco to float
  %ghi_12_dl   = fmul float %ghi_d, %ghi_12_scf
  %ghi_12_db0  = and i32 %ghi_12_qh32, 8
  %ghi_12_dn0  = icmp ne i32 %ghi_12_db0, 0
  %ghi_12_del0 = select i1 %ghi_12_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_12_bs0  = fmul float %ghi_12_dl, %ghi_12_del0
  %ghi_12_db1  = and i32 %ghi_12_qh32, 128
  %ghi_12_dn1  = icmp ne i32 %ghi_12_db1, 0
  %ghi_12_del1 = select i1 %ghi_12_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_12_bs1  = fmul float %ghi_12_dl, %ghi_12_del1
  %ghi_12_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_12_gh0, float %ghi_12_dl, float %ghi_12_bs0)
  %ghi_12_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_12_gh1, float %ghi_12_dl, float %ghi_12_bs1)
  %wbg_hi_12  = shufflevector <8 x half> %ghi_12_w0, <8 x half> %ghi_12_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_12_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 2
  %uhi_12_q32  = and i32 %uhi_12_qw, 65535
  %uhi_12_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 3
  %uhi_12_qh32 = and i32 %uhi_12_qhw, 255
  %uhi_12_qs0  = and i32 %uhi_12_q32, 255
  %uhi_12_qh0s = shl i32 %uhi_12_qh32, 8
  %uhi_12_qh0m = and i32 %uhi_12_qh0s, 1792
  %uhi_12_gi0  = or i32 %uhi_12_qs0, %uhi_12_qh0m
  %uhi_12_gi0_64 = zext i32 %uhi_12_gi0 to i64
  %uhi_12_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_12_gi0_64
  %uhi_12_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_12_pg0, align 16
  %uhi_12_gh0  = bitcast <4 x i32> %uhi_12_gr0 to <8 x half>
  %uhi_12_qs1  = lshr i32 %uhi_12_q32, 8
  %uhi_12_qh1s = shl i32 %uhi_12_qh32, 4
  %uhi_12_qh1m = and i32 %uhi_12_qh1s, 1792
  %uhi_12_gi1  = or i32 %uhi_12_qs1, %uhi_12_qh1m
  %uhi_12_gi1_64 = zext i32 %uhi_12_gi1 to i64
  %uhi_12_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_12_gi1_64
  %uhi_12_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_12_pg1, align 16
  %uhi_12_gh1  = bitcast <4 x i32> %uhi_12_gr1 to <8 x half>
  %uhi_12_scr  = lshr i32 %uhi_schi, 16
  %uhi_12_sc3  = and i32 %uhi_12_scr, 7
  %uhi_12_sc2  = shl i32 %uhi_12_sc3, 1
  %uhi_12_sco  = or i32 %uhi_12_sc2, 1
  %uhi_12_scf  = uitofp i32 %uhi_12_sco to float
  %uhi_12_dl   = fmul float %uhi_d, %uhi_12_scf
  %uhi_12_db0  = and i32 %uhi_12_qh32, 8
  %uhi_12_dn0  = icmp ne i32 %uhi_12_db0, 0
  %uhi_12_del0 = select i1 %uhi_12_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_12_bs0  = fmul float %uhi_12_dl, %uhi_12_del0
  %uhi_12_db1  = and i32 %uhi_12_qh32, 128
  %uhi_12_dn1  = icmp ne i32 %uhi_12_db1, 0
  %uhi_12_del1 = select i1 %uhi_12_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_12_bs1  = fmul float %uhi_12_dl, %uhi_12_del1
  %uhi_12_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_12_gh0, float %uhi_12_dl, float %uhi_12_bs0)
  %uhi_12_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_12_gh1, float %uhi_12_dl, float %uhi_12_bs1)
  %wbu_hi_12  = shufflevector <8 x half> %uhi_12_w0, <8 x half> %uhi_12_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_12, <16 x half> %wbg_hi_12, <8 x float> %ga0_hi_11)
  %ua0_hi_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_12, <16 x half> %wbu_hi_12, <8 x float> %ua0_hi_11)
  %ga1_hi_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_12, <16 x half> %wbg_hi_12, <8 x float> %ga1_hi_11)
  %ua1_hi_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_12, <16 x half> %wbu_hi_12, <8 x float> %ua1_hi_11)
  %px0_hi_13 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 208
  %xa0_hi_13 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_13)
  %px1_hi_13 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 208
  %xa1_hi_13 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_13)
  %ghi_13_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 2
  %ghi_13_q32  = lshr i32 %ghi_13_qw, 16
  %ghi_13_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 3
  %ghi_13_qhr  = lshr i32 %ghi_13_qhw, 8
  %ghi_13_qh32 = and i32 %ghi_13_qhr, 255
  %ghi_13_qs0  = and i32 %ghi_13_q32, 255
  %ghi_13_qh0s = shl i32 %ghi_13_qh32, 8
  %ghi_13_qh0m = and i32 %ghi_13_qh0s, 1792
  %ghi_13_gi0  = or i32 %ghi_13_qs0, %ghi_13_qh0m
  %ghi_13_gi0_64 = zext i32 %ghi_13_gi0 to i64
  %ghi_13_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_13_gi0_64
  %ghi_13_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_13_pg0, align 16
  %ghi_13_gh0  = bitcast <4 x i32> %ghi_13_gr0 to <8 x half>
  %ghi_13_qs1  = lshr i32 %ghi_13_q32, 8
  %ghi_13_qh1s = shl i32 %ghi_13_qh32, 4
  %ghi_13_qh1m = and i32 %ghi_13_qh1s, 1792
  %ghi_13_gi1  = or i32 %ghi_13_qs1, %ghi_13_qh1m
  %ghi_13_gi1_64 = zext i32 %ghi_13_gi1 to i64
  %ghi_13_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_13_gi1_64
  %ghi_13_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_13_pg1, align 16
  %ghi_13_gh1  = bitcast <4 x i32> %ghi_13_gr1 to <8 x half>
  %ghi_13_scr  = lshr i32 %ghi_schi, 19
  %ghi_13_sc3  = and i32 %ghi_13_scr, 7
  %ghi_13_sc2  = shl i32 %ghi_13_sc3, 1
  %ghi_13_sco  = or i32 %ghi_13_sc2, 1
  %ghi_13_scf  = uitofp i32 %ghi_13_sco to float
  %ghi_13_dl   = fmul float %ghi_d, %ghi_13_scf
  %ghi_13_db0  = and i32 %ghi_13_qh32, 8
  %ghi_13_dn0  = icmp ne i32 %ghi_13_db0, 0
  %ghi_13_del0 = select i1 %ghi_13_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_13_bs0  = fmul float %ghi_13_dl, %ghi_13_del0
  %ghi_13_db1  = and i32 %ghi_13_qh32, 128
  %ghi_13_dn1  = icmp ne i32 %ghi_13_db1, 0
  %ghi_13_del1 = select i1 %ghi_13_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_13_bs1  = fmul float %ghi_13_dl, %ghi_13_del1
  %ghi_13_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_13_gh0, float %ghi_13_dl, float %ghi_13_bs0)
  %ghi_13_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_13_gh1, float %ghi_13_dl, float %ghi_13_bs1)
  %wbg_hi_13  = shufflevector <8 x half> %ghi_13_w0, <8 x half> %ghi_13_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_13_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 2
  %uhi_13_q32  = lshr i32 %uhi_13_qw, 16
  %uhi_13_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 3
  %uhi_13_qhr  = lshr i32 %uhi_13_qhw, 8
  %uhi_13_qh32 = and i32 %uhi_13_qhr, 255
  %uhi_13_qs0  = and i32 %uhi_13_q32, 255
  %uhi_13_qh0s = shl i32 %uhi_13_qh32, 8
  %uhi_13_qh0m = and i32 %uhi_13_qh0s, 1792
  %uhi_13_gi0  = or i32 %uhi_13_qs0, %uhi_13_qh0m
  %uhi_13_gi0_64 = zext i32 %uhi_13_gi0 to i64
  %uhi_13_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_13_gi0_64
  %uhi_13_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_13_pg0, align 16
  %uhi_13_gh0  = bitcast <4 x i32> %uhi_13_gr0 to <8 x half>
  %uhi_13_qs1  = lshr i32 %uhi_13_q32, 8
  %uhi_13_qh1s = shl i32 %uhi_13_qh32, 4
  %uhi_13_qh1m = and i32 %uhi_13_qh1s, 1792
  %uhi_13_gi1  = or i32 %uhi_13_qs1, %uhi_13_qh1m
  %uhi_13_gi1_64 = zext i32 %uhi_13_gi1 to i64
  %uhi_13_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_13_gi1_64
  %uhi_13_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_13_pg1, align 16
  %uhi_13_gh1  = bitcast <4 x i32> %uhi_13_gr1 to <8 x half>
  %uhi_13_scr  = lshr i32 %uhi_schi, 19
  %uhi_13_sc3  = and i32 %uhi_13_scr, 7
  %uhi_13_sc2  = shl i32 %uhi_13_sc3, 1
  %uhi_13_sco  = or i32 %uhi_13_sc2, 1
  %uhi_13_scf  = uitofp i32 %uhi_13_sco to float
  %uhi_13_dl   = fmul float %uhi_d, %uhi_13_scf
  %uhi_13_db0  = and i32 %uhi_13_qh32, 8
  %uhi_13_dn0  = icmp ne i32 %uhi_13_db0, 0
  %uhi_13_del0 = select i1 %uhi_13_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_13_bs0  = fmul float %uhi_13_dl, %uhi_13_del0
  %uhi_13_db1  = and i32 %uhi_13_qh32, 128
  %uhi_13_dn1  = icmp ne i32 %uhi_13_db1, 0
  %uhi_13_del1 = select i1 %uhi_13_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_13_bs1  = fmul float %uhi_13_dl, %uhi_13_del1
  %uhi_13_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_13_gh0, float %uhi_13_dl, float %uhi_13_bs0)
  %uhi_13_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_13_gh1, float %uhi_13_dl, float %uhi_13_bs1)
  %wbu_hi_13  = shufflevector <8 x half> %uhi_13_w0, <8 x half> %uhi_13_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_13, <16 x half> %wbg_hi_13, <8 x float> %ga0_hi_12)
  %ua0_hi_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_13, <16 x half> %wbu_hi_13, <8 x float> %ua0_hi_12)
  %ga1_hi_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_13, <16 x half> %wbg_hi_13, <8 x float> %ga1_hi_12)
  %ua1_hi_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_13, <16 x half> %wbu_hi_13, <8 x float> %ua1_hi_12)
  %px0_hi_14 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 224
  %xa0_hi_14 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_14)
  %px1_hi_14 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 224
  %xa1_hi_14 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_14)
  %ghi_14_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 3
  %ghi_14_q32  = and i32 %ghi_14_qw, 65535
  %ghi_14_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 3
  %ghi_14_qhr  = lshr i32 %ghi_14_qhw, 16
  %ghi_14_qh32 = and i32 %ghi_14_qhr, 255
  %ghi_14_qs0  = and i32 %ghi_14_q32, 255
  %ghi_14_qh0s = shl i32 %ghi_14_qh32, 8
  %ghi_14_qh0m = and i32 %ghi_14_qh0s, 1792
  %ghi_14_gi0  = or i32 %ghi_14_qs0, %ghi_14_qh0m
  %ghi_14_gi0_64 = zext i32 %ghi_14_gi0 to i64
  %ghi_14_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_14_gi0_64
  %ghi_14_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_14_pg0, align 16
  %ghi_14_gh0  = bitcast <4 x i32> %ghi_14_gr0 to <8 x half>
  %ghi_14_qs1  = lshr i32 %ghi_14_q32, 8
  %ghi_14_qh1s = shl i32 %ghi_14_qh32, 4
  %ghi_14_qh1m = and i32 %ghi_14_qh1s, 1792
  %ghi_14_gi1  = or i32 %ghi_14_qs1, %ghi_14_qh1m
  %ghi_14_gi1_64 = zext i32 %ghi_14_gi1 to i64
  %ghi_14_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_14_gi1_64
  %ghi_14_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_14_pg1, align 16
  %ghi_14_gh1  = bitcast <4 x i32> %ghi_14_gr1 to <8 x half>
  %ghi_14_scr  = lshr i32 %ghi_schi, 22
  %ghi_14_sc3  = and i32 %ghi_14_scr, 7
  %ghi_14_sc2  = shl i32 %ghi_14_sc3, 1
  %ghi_14_sco  = or i32 %ghi_14_sc2, 1
  %ghi_14_scf  = uitofp i32 %ghi_14_sco to float
  %ghi_14_dl   = fmul float %ghi_d, %ghi_14_scf
  %ghi_14_db0  = and i32 %ghi_14_qh32, 8
  %ghi_14_dn0  = icmp ne i32 %ghi_14_db0, 0
  %ghi_14_del0 = select i1 %ghi_14_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_14_bs0  = fmul float %ghi_14_dl, %ghi_14_del0
  %ghi_14_db1  = and i32 %ghi_14_qh32, 128
  %ghi_14_dn1  = icmp ne i32 %ghi_14_db1, 0
  %ghi_14_del1 = select i1 %ghi_14_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_14_bs1  = fmul float %ghi_14_dl, %ghi_14_del1
  %ghi_14_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_14_gh0, float %ghi_14_dl, float %ghi_14_bs0)
  %ghi_14_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_14_gh1, float %ghi_14_dl, float %ghi_14_bs1)
  %wbg_hi_14  = shufflevector <8 x half> %ghi_14_w0, <8 x half> %ghi_14_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_14_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 3
  %uhi_14_q32  = and i32 %uhi_14_qw, 65535
  %uhi_14_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 3
  %uhi_14_qhr  = lshr i32 %uhi_14_qhw, 16
  %uhi_14_qh32 = and i32 %uhi_14_qhr, 255
  %uhi_14_qs0  = and i32 %uhi_14_q32, 255
  %uhi_14_qh0s = shl i32 %uhi_14_qh32, 8
  %uhi_14_qh0m = and i32 %uhi_14_qh0s, 1792
  %uhi_14_gi0  = or i32 %uhi_14_qs0, %uhi_14_qh0m
  %uhi_14_gi0_64 = zext i32 %uhi_14_gi0 to i64
  %uhi_14_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_14_gi0_64
  %uhi_14_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_14_pg0, align 16
  %uhi_14_gh0  = bitcast <4 x i32> %uhi_14_gr0 to <8 x half>
  %uhi_14_qs1  = lshr i32 %uhi_14_q32, 8
  %uhi_14_qh1s = shl i32 %uhi_14_qh32, 4
  %uhi_14_qh1m = and i32 %uhi_14_qh1s, 1792
  %uhi_14_gi1  = or i32 %uhi_14_qs1, %uhi_14_qh1m
  %uhi_14_gi1_64 = zext i32 %uhi_14_gi1 to i64
  %uhi_14_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_14_gi1_64
  %uhi_14_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_14_pg1, align 16
  %uhi_14_gh1  = bitcast <4 x i32> %uhi_14_gr1 to <8 x half>
  %uhi_14_scr  = lshr i32 %uhi_schi, 22
  %uhi_14_sc3  = and i32 %uhi_14_scr, 7
  %uhi_14_sc2  = shl i32 %uhi_14_sc3, 1
  %uhi_14_sco  = or i32 %uhi_14_sc2, 1
  %uhi_14_scf  = uitofp i32 %uhi_14_sco to float
  %uhi_14_dl   = fmul float %uhi_d, %uhi_14_scf
  %uhi_14_db0  = and i32 %uhi_14_qh32, 8
  %uhi_14_dn0  = icmp ne i32 %uhi_14_db0, 0
  %uhi_14_del0 = select i1 %uhi_14_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_14_bs0  = fmul float %uhi_14_dl, %uhi_14_del0
  %uhi_14_db1  = and i32 %uhi_14_qh32, 128
  %uhi_14_dn1  = icmp ne i32 %uhi_14_db1, 0
  %uhi_14_del1 = select i1 %uhi_14_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_14_bs1  = fmul float %uhi_14_dl, %uhi_14_del1
  %uhi_14_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_14_gh0, float %uhi_14_dl, float %uhi_14_bs0)
  %uhi_14_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_14_gh1, float %uhi_14_dl, float %uhi_14_bs1)
  %wbu_hi_14  = shufflevector <8 x half> %uhi_14_w0, <8 x half> %uhi_14_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_14, <16 x half> %wbg_hi_14, <8 x float> %ga0_hi_13)
  %ua0_hi_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_14, <16 x half> %wbu_hi_14, <8 x float> %ua0_hi_13)
  %ga1_hi_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_14, <16 x half> %wbg_hi_14, <8 x float> %ga1_hi_13)
  %ua1_hi_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_14, <16 x half> %wbu_hi_14, <8 x float> %ua1_hi_13)
  %px0_hi_15 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 240
  %xa0_hi_15 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_15)
  %px1_hi_15 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 240
  %xa1_hi_15 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_15)
  %ghi_15_qw   = extractelement <4 x i32> %ghi_qs_v1, i32 3
  %ghi_15_q32  = lshr i32 %ghi_15_qw, 16
  %ghi_15_qhw  = extractelement <4 x i32> %ghi_qh_v, i32 3
  %ghi_15_qhr  = lshr i32 %ghi_15_qhw, 24
  %ghi_15_qh32 = and i32 %ghi_15_qhr, 255
  %ghi_15_qs0  = and i32 %ghi_15_q32, 255
  %ghi_15_qh0s = shl i32 %ghi_15_qh32, 8
  %ghi_15_qh0m = and i32 %ghi_15_qh0s, 1792
  %ghi_15_gi0  = or i32 %ghi_15_qs0, %ghi_15_qh0m
  %ghi_15_gi0_64 = zext i32 %ghi_15_gi0 to i64
  %ghi_15_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_15_gi0_64
  %ghi_15_gr0  = load <4 x i32>, ptr addrspace(3) %ghi_15_pg0, align 16
  %ghi_15_gh0  = bitcast <4 x i32> %ghi_15_gr0 to <8 x half>
  %ghi_15_qs1  = lshr i32 %ghi_15_q32, 8
  %ghi_15_qh1s = shl i32 %ghi_15_qh32, 4
  %ghi_15_qh1m = and i32 %ghi_15_qh1s, 1792
  %ghi_15_gi1  = or i32 %ghi_15_qs1, %ghi_15_qh1m
  %ghi_15_gi1_64 = zext i32 %ghi_15_gi1 to i64
  %ghi_15_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ghi_15_gi1_64
  %ghi_15_gr1  = load <4 x i32>, ptr addrspace(3) %ghi_15_pg1, align 16
  %ghi_15_gh1  = bitcast <4 x i32> %ghi_15_gr1 to <8 x half>
  %ghi_15_scr  = lshr i32 %ghi_schi, 25
  %ghi_15_sc3  = and i32 %ghi_15_scr, 7
  %ghi_15_sc2  = shl i32 %ghi_15_sc3, 1
  %ghi_15_sco  = or i32 %ghi_15_sc2, 1
  %ghi_15_scf  = uitofp i32 %ghi_15_sco to float
  %ghi_15_dl   = fmul float %ghi_d, %ghi_15_scf
  %ghi_15_db0  = and i32 %ghi_15_qh32, 8
  %ghi_15_dn0  = icmp ne i32 %ghi_15_db0, 0
  %ghi_15_del0 = select i1 %ghi_15_dn0, float -1.250000e-01, float 1.250000e-01
  %ghi_15_bs0  = fmul float %ghi_15_dl, %ghi_15_del0
  %ghi_15_db1  = and i32 %ghi_15_qh32, 128
  %ghi_15_dn1  = icmp ne i32 %ghi_15_db1, 0
  %ghi_15_del1 = select i1 %ghi_15_dn1, float -1.250000e-01, float 1.250000e-01
  %ghi_15_bs1  = fmul float %ghi_15_dl, %ghi_15_del1
  %ghi_15_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_15_gh0, float %ghi_15_dl, float %ghi_15_bs0)
  %ghi_15_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ghi_15_gh1, float %ghi_15_dl, float %ghi_15_bs1)
  %wbg_hi_15  = shufflevector <8 x half> %ghi_15_w0, <8 x half> %ghi_15_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_15_qw   = extractelement <4 x i32> %uhi_qs_v1, i32 3
  %uhi_15_q32  = lshr i32 %uhi_15_qw, 16
  %uhi_15_qhw  = extractelement <4 x i32> %uhi_qh_v, i32 3
  %uhi_15_qhr  = lshr i32 %uhi_15_qhw, 24
  %uhi_15_qh32 = and i32 %uhi_15_qhr, 255
  %uhi_15_qs0  = and i32 %uhi_15_q32, 255
  %uhi_15_qh0s = shl i32 %uhi_15_qh32, 8
  %uhi_15_qh0m = and i32 %uhi_15_qh0s, 1792
  %uhi_15_gi0  = or i32 %uhi_15_qs0, %uhi_15_qh0m
  %uhi_15_gi0_64 = zext i32 %uhi_15_gi0 to i64
  %uhi_15_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_15_gi0_64
  %uhi_15_gr0  = load <4 x i32>, ptr addrspace(3) %uhi_15_pg0, align 16
  %uhi_15_gh0  = bitcast <4 x i32> %uhi_15_gr0 to <8 x half>
  %uhi_15_qs1  = lshr i32 %uhi_15_q32, 8
  %uhi_15_qh1s = shl i32 %uhi_15_qh32, 4
  %uhi_15_qh1m = and i32 %uhi_15_qh1s, 1792
  %uhi_15_gi1  = or i32 %uhi_15_qs1, %uhi_15_qh1m
  %uhi_15_gi1_64 = zext i32 %uhi_15_gi1 to i64
  %uhi_15_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %uhi_15_gi1_64
  %uhi_15_gr1  = load <4 x i32>, ptr addrspace(3) %uhi_15_pg1, align 16
  %uhi_15_gh1  = bitcast <4 x i32> %uhi_15_gr1 to <8 x half>
  %uhi_15_scr  = lshr i32 %uhi_schi, 25
  %uhi_15_sc3  = and i32 %uhi_15_scr, 7
  %uhi_15_sc2  = shl i32 %uhi_15_sc3, 1
  %uhi_15_sco  = or i32 %uhi_15_sc2, 1
  %uhi_15_scf  = uitofp i32 %uhi_15_sco to float
  %uhi_15_dl   = fmul float %uhi_d, %uhi_15_scf
  %uhi_15_db0  = and i32 %uhi_15_qh32, 8
  %uhi_15_dn0  = icmp ne i32 %uhi_15_db0, 0
  %uhi_15_del0 = select i1 %uhi_15_dn0, float -1.250000e-01, float 1.250000e-01
  %uhi_15_bs0  = fmul float %uhi_15_dl, %uhi_15_del0
  %uhi_15_db1  = and i32 %uhi_15_qh32, 128
  %uhi_15_dn1  = icmp ne i32 %uhi_15_db1, 0
  %uhi_15_del1 = select i1 %uhi_15_dn1, float -1.250000e-01, float 1.250000e-01
  %uhi_15_bs1  = fmul float %uhi_15_dl, %uhi_15_del1
  %uhi_15_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_15_gh0, float %uhi_15_dl, float %uhi_15_bs0)
  %uhi_15_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %uhi_15_gh1, float %uhi_15_dl, float %uhi_15_bs1)
  %wbu_hi_15  = shufflevector <8 x half> %uhi_15_w0, <8 x half> %uhi_15_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_hi_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_15, <16 x half> %wbg_hi_15, <8 x float> %ga0_hi_14)
  %ua0_hi_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_15, <16 x half> %wbu_hi_15, <8 x float> %ua0_hi_14)
  %ga1_hi_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_15, <16 x half> %wbg_hi_15, <8 x float> %ga1_hi_14)
  %ua1_hi_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_15, <16 x half> %wbu_hi_15, <8 x float> %ua1_hi_14)
  br label %bloop_hi_end
bloop_hi_end:
  %ga0_hi_e = bitcast <8 x float> %ga0_hi_15 to <8 x float>
  %ua0_hi_e = bitcast <8 x float> %ua0_hi_15 to <8 x float>
  %ga1_hi_e = bitcast <8 x float> %ga1_hi_15 to <8 x float>
  %ua1_hi_e = bitcast <8 x float> %ua1_hi_15 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  %mo_hi   = icmp ult i32 %bi_hi_n, %nb
  br i1 %mo_hi, label %bloop_hi, label %epilogue

bloop_lo:
  %bi_lo  = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %ga0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %ga0_lo_e, %bloop_lo_end ]
  %ua0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %ua0_lo_e, %bloop_lo_end ]
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 56
  %blkg_lo = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_lo
  %blku_lo = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %glo_qs_v0 = load <4 x i32>, ptr addrspace(1) %blkg_lo, align 4
  %glo_p16   = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 16
  %glo_qs_v1 = load <4 x i32>, ptr addrspace(1) %glo_p16, align 4
  %glo_p32   = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 32
  %glo_qh_v  = load <4 x i32>, ptr addrspace(1) %glo_p32, align 4
  %glo_p48   = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 48
  %glo_sc_v  = load <2 x i32>, ptr addrspace(1) %glo_p48, align 4
  %glo_sclo  = extractelement <2 x i32> %glo_sc_v, i32 0
  %glo_schi  = extractelement <2 x i32> %glo_sc_v, i32 1
  %glo_s0   = trunc i32 %glo_sclo to i16
  %glo_s1r  = lshr i32 %glo_sclo, 16
  %glo_s1   = trunc i32 %glo_s1r to i16
  %glo_s2   = trunc i32 %glo_schi to i16
  %glo_s3r  = lshr i32 %glo_schi, 16
  %glo_s3   = trunc i32 %glo_s3r to i16
  %glo_u0   = lshr i16 %glo_s0, 12
  %glo_u1a  = lshr i16 %glo_s1, 8
  %glo_u1   = and i16 %glo_u1a, 240
  %glo_u2a  = lshr i16 %glo_s2, 4
  %glo_u2   = and i16 %glo_u2a, 3840
  %glo_u3   = and i16 %glo_s3, 61440
  %glo_t01  = or i16 %glo_u0, %glo_u1
  %glo_t23  = or i16 %glo_u2, %glo_u3
  %glo_dfi  = or i16 %glo_t01, %glo_t23
  %glo_dfh  = bitcast i16 %glo_dfi to half
  %glo_d    = fpext half %glo_dfh to float
  %ulo_qs_v0 = load <4 x i32>, ptr addrspace(1) %blku_lo, align 4
  %ulo_p16   = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 16
  %ulo_qs_v1 = load <4 x i32>, ptr addrspace(1) %ulo_p16, align 4
  %ulo_p32   = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 32
  %ulo_qh_v  = load <4 x i32>, ptr addrspace(1) %ulo_p32, align 4
  %ulo_p48   = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 48
  %ulo_sc_v  = load <2 x i32>, ptr addrspace(1) %ulo_p48, align 4
  %ulo_sclo  = extractelement <2 x i32> %ulo_sc_v, i32 0
  %ulo_schi  = extractelement <2 x i32> %ulo_sc_v, i32 1
  %ulo_s0   = trunc i32 %ulo_sclo to i16
  %ulo_s1r  = lshr i32 %ulo_sclo, 16
  %ulo_s1   = trunc i32 %ulo_s1r to i16
  %ulo_s2   = trunc i32 %ulo_schi to i16
  %ulo_s3r  = lshr i32 %ulo_schi, 16
  %ulo_s3   = trunc i32 %ulo_s3r to i16
  %ulo_u0   = lshr i16 %ulo_s0, 12
  %ulo_u1a  = lshr i16 %ulo_s1, 8
  %ulo_u1   = and i16 %ulo_u1a, 240
  %ulo_u2a  = lshr i16 %ulo_s2, 4
  %ulo_u2   = and i16 %ulo_u2a, 3840
  %ulo_u3   = and i16 %ulo_s3, 61440
  %ulo_t01  = or i16 %ulo_u0, %ulo_u1
  %ulo_t23  = or i16 %ulo_u2, %ulo_u3
  %ulo_dfi  = or i16 %ulo_t01, %ulo_t23
  %ulo_dfh  = bitcast i16 %ulo_dfi to half
  %ulo_d    = fpext half %ulo_dfh to float
  %px0_lo_0 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 0
  %xa0_lo_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_0)
  %glo_0_qw   = extractelement <4 x i32> %glo_qs_v0, i32 0
  %glo_0_q32  = and i32 %glo_0_qw, 65535
  %glo_0_qhw  = extractelement <4 x i32> %glo_qh_v, i32 0
  %glo_0_qh32 = and i32 %glo_0_qhw, 255
  %glo_0_qs0  = and i32 %glo_0_q32, 255
  %glo_0_qh0s = shl i32 %glo_0_qh32, 8
  %glo_0_qh0m = and i32 %glo_0_qh0s, 1792
  %glo_0_gi0  = or i32 %glo_0_qs0, %glo_0_qh0m
  %glo_0_gi0_64 = zext i32 %glo_0_gi0 to i64
  %glo_0_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_0_gi0_64
  %glo_0_gr0  = load <4 x i32>, ptr addrspace(3) %glo_0_pg0, align 16
  %glo_0_gh0  = bitcast <4 x i32> %glo_0_gr0 to <8 x half>
  %glo_0_qs1  = lshr i32 %glo_0_q32, 8
  %glo_0_qh1s = shl i32 %glo_0_qh32, 4
  %glo_0_qh1m = and i32 %glo_0_qh1s, 1792
  %glo_0_gi1  = or i32 %glo_0_qs1, %glo_0_qh1m
  %glo_0_gi1_64 = zext i32 %glo_0_gi1 to i64
  %glo_0_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_0_gi1_64
  %glo_0_gr1  = load <4 x i32>, ptr addrspace(3) %glo_0_pg1, align 16
  %glo_0_gh1  = bitcast <4 x i32> %glo_0_gr1 to <8 x half>
  %glo_0_sc3  = and i32 %glo_sclo, 7
  %glo_0_sc2  = shl i32 %glo_0_sc3, 1
  %glo_0_sco  = or i32 %glo_0_sc2, 1
  %glo_0_scf  = uitofp i32 %glo_0_sco to float
  %glo_0_dl   = fmul float %glo_d, %glo_0_scf
  %glo_0_db0  = and i32 %glo_0_qh32, 8
  %glo_0_dn0  = icmp ne i32 %glo_0_db0, 0
  %glo_0_del0 = select i1 %glo_0_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_0_bs0  = fmul float %glo_0_dl, %glo_0_del0
  %glo_0_db1  = and i32 %glo_0_qh32, 128
  %glo_0_dn1  = icmp ne i32 %glo_0_db1, 0
  %glo_0_del1 = select i1 %glo_0_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_0_bs1  = fmul float %glo_0_dl, %glo_0_del1
  %glo_0_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_0_gh0, float %glo_0_dl, float %glo_0_bs0)
  %glo_0_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_0_gh1, float %glo_0_dl, float %glo_0_bs1)
  %wbg_lo_0  = shufflevector <8 x half> %glo_0_w0, <8 x half> %glo_0_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_0_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 0
  %ulo_0_q32  = and i32 %ulo_0_qw, 65535
  %ulo_0_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 0
  %ulo_0_qh32 = and i32 %ulo_0_qhw, 255
  %ulo_0_qs0  = and i32 %ulo_0_q32, 255
  %ulo_0_qh0s = shl i32 %ulo_0_qh32, 8
  %ulo_0_qh0m = and i32 %ulo_0_qh0s, 1792
  %ulo_0_gi0  = or i32 %ulo_0_qs0, %ulo_0_qh0m
  %ulo_0_gi0_64 = zext i32 %ulo_0_gi0 to i64
  %ulo_0_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_0_gi0_64
  %ulo_0_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_0_pg0, align 16
  %ulo_0_gh0  = bitcast <4 x i32> %ulo_0_gr0 to <8 x half>
  %ulo_0_qs1  = lshr i32 %ulo_0_q32, 8
  %ulo_0_qh1s = shl i32 %ulo_0_qh32, 4
  %ulo_0_qh1m = and i32 %ulo_0_qh1s, 1792
  %ulo_0_gi1  = or i32 %ulo_0_qs1, %ulo_0_qh1m
  %ulo_0_gi1_64 = zext i32 %ulo_0_gi1 to i64
  %ulo_0_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_0_gi1_64
  %ulo_0_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_0_pg1, align 16
  %ulo_0_gh1  = bitcast <4 x i32> %ulo_0_gr1 to <8 x half>
  %ulo_0_sc3  = and i32 %ulo_sclo, 7
  %ulo_0_sc2  = shl i32 %ulo_0_sc3, 1
  %ulo_0_sco  = or i32 %ulo_0_sc2, 1
  %ulo_0_scf  = uitofp i32 %ulo_0_sco to float
  %ulo_0_dl   = fmul float %ulo_d, %ulo_0_scf
  %ulo_0_db0  = and i32 %ulo_0_qh32, 8
  %ulo_0_dn0  = icmp ne i32 %ulo_0_db0, 0
  %ulo_0_del0 = select i1 %ulo_0_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_0_bs0  = fmul float %ulo_0_dl, %ulo_0_del0
  %ulo_0_db1  = and i32 %ulo_0_qh32, 128
  %ulo_0_dn1  = icmp ne i32 %ulo_0_db1, 0
  %ulo_0_del1 = select i1 %ulo_0_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_0_bs1  = fmul float %ulo_0_dl, %ulo_0_del1
  %ulo_0_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_0_gh0, float %ulo_0_dl, float %ulo_0_bs0)
  %ulo_0_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_0_gh1, float %ulo_0_dl, float %ulo_0_bs1)
  %wbu_lo_0  = shufflevector <8 x half> %ulo_0_w0, <8 x half> %ulo_0_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_0, <16 x half> %wbg_lo_0, <8 x float> %ga0_lo)
  %ua0_lo_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_0, <16 x half> %wbu_lo_0, <8 x float> %ua0_lo)
  %px0_lo_1 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 16
  %xa0_lo_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_1)
  %glo_1_qw   = extractelement <4 x i32> %glo_qs_v0, i32 0
  %glo_1_q32  = lshr i32 %glo_1_qw, 16
  %glo_1_qhw  = extractelement <4 x i32> %glo_qh_v, i32 0
  %glo_1_qhr  = lshr i32 %glo_1_qhw, 8
  %glo_1_qh32 = and i32 %glo_1_qhr, 255
  %glo_1_qs0  = and i32 %glo_1_q32, 255
  %glo_1_qh0s = shl i32 %glo_1_qh32, 8
  %glo_1_qh0m = and i32 %glo_1_qh0s, 1792
  %glo_1_gi0  = or i32 %glo_1_qs0, %glo_1_qh0m
  %glo_1_gi0_64 = zext i32 %glo_1_gi0 to i64
  %glo_1_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_1_gi0_64
  %glo_1_gr0  = load <4 x i32>, ptr addrspace(3) %glo_1_pg0, align 16
  %glo_1_gh0  = bitcast <4 x i32> %glo_1_gr0 to <8 x half>
  %glo_1_qs1  = lshr i32 %glo_1_q32, 8
  %glo_1_qh1s = shl i32 %glo_1_qh32, 4
  %glo_1_qh1m = and i32 %glo_1_qh1s, 1792
  %glo_1_gi1  = or i32 %glo_1_qs1, %glo_1_qh1m
  %glo_1_gi1_64 = zext i32 %glo_1_gi1 to i64
  %glo_1_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_1_gi1_64
  %glo_1_gr1  = load <4 x i32>, ptr addrspace(3) %glo_1_pg1, align 16
  %glo_1_gh1  = bitcast <4 x i32> %glo_1_gr1 to <8 x half>
  %glo_1_scr  = lshr i32 %glo_sclo, 3
  %glo_1_sc3  = and i32 %glo_1_scr, 7
  %glo_1_sc2  = shl i32 %glo_1_sc3, 1
  %glo_1_sco  = or i32 %glo_1_sc2, 1
  %glo_1_scf  = uitofp i32 %glo_1_sco to float
  %glo_1_dl   = fmul float %glo_d, %glo_1_scf
  %glo_1_db0  = and i32 %glo_1_qh32, 8
  %glo_1_dn0  = icmp ne i32 %glo_1_db0, 0
  %glo_1_del0 = select i1 %glo_1_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_1_bs0  = fmul float %glo_1_dl, %glo_1_del0
  %glo_1_db1  = and i32 %glo_1_qh32, 128
  %glo_1_dn1  = icmp ne i32 %glo_1_db1, 0
  %glo_1_del1 = select i1 %glo_1_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_1_bs1  = fmul float %glo_1_dl, %glo_1_del1
  %glo_1_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_1_gh0, float %glo_1_dl, float %glo_1_bs0)
  %glo_1_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_1_gh1, float %glo_1_dl, float %glo_1_bs1)
  %wbg_lo_1  = shufflevector <8 x half> %glo_1_w0, <8 x half> %glo_1_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_1_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 0
  %ulo_1_q32  = lshr i32 %ulo_1_qw, 16
  %ulo_1_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 0
  %ulo_1_qhr  = lshr i32 %ulo_1_qhw, 8
  %ulo_1_qh32 = and i32 %ulo_1_qhr, 255
  %ulo_1_qs0  = and i32 %ulo_1_q32, 255
  %ulo_1_qh0s = shl i32 %ulo_1_qh32, 8
  %ulo_1_qh0m = and i32 %ulo_1_qh0s, 1792
  %ulo_1_gi0  = or i32 %ulo_1_qs0, %ulo_1_qh0m
  %ulo_1_gi0_64 = zext i32 %ulo_1_gi0 to i64
  %ulo_1_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_1_gi0_64
  %ulo_1_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_1_pg0, align 16
  %ulo_1_gh0  = bitcast <4 x i32> %ulo_1_gr0 to <8 x half>
  %ulo_1_qs1  = lshr i32 %ulo_1_q32, 8
  %ulo_1_qh1s = shl i32 %ulo_1_qh32, 4
  %ulo_1_qh1m = and i32 %ulo_1_qh1s, 1792
  %ulo_1_gi1  = or i32 %ulo_1_qs1, %ulo_1_qh1m
  %ulo_1_gi1_64 = zext i32 %ulo_1_gi1 to i64
  %ulo_1_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_1_gi1_64
  %ulo_1_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_1_pg1, align 16
  %ulo_1_gh1  = bitcast <4 x i32> %ulo_1_gr1 to <8 x half>
  %ulo_1_scr  = lshr i32 %ulo_sclo, 3
  %ulo_1_sc3  = and i32 %ulo_1_scr, 7
  %ulo_1_sc2  = shl i32 %ulo_1_sc3, 1
  %ulo_1_sco  = or i32 %ulo_1_sc2, 1
  %ulo_1_scf  = uitofp i32 %ulo_1_sco to float
  %ulo_1_dl   = fmul float %ulo_d, %ulo_1_scf
  %ulo_1_db0  = and i32 %ulo_1_qh32, 8
  %ulo_1_dn0  = icmp ne i32 %ulo_1_db0, 0
  %ulo_1_del0 = select i1 %ulo_1_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_1_bs0  = fmul float %ulo_1_dl, %ulo_1_del0
  %ulo_1_db1  = and i32 %ulo_1_qh32, 128
  %ulo_1_dn1  = icmp ne i32 %ulo_1_db1, 0
  %ulo_1_del1 = select i1 %ulo_1_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_1_bs1  = fmul float %ulo_1_dl, %ulo_1_del1
  %ulo_1_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_1_gh0, float %ulo_1_dl, float %ulo_1_bs0)
  %ulo_1_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_1_gh1, float %ulo_1_dl, float %ulo_1_bs1)
  %wbu_lo_1  = shufflevector <8 x half> %ulo_1_w0, <8 x half> %ulo_1_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_1, <16 x half> %wbg_lo_1, <8 x float> %ga0_lo_0)
  %ua0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_1, <16 x half> %wbu_lo_1, <8 x float> %ua0_lo_0)
  %px0_lo_2 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 32
  %xa0_lo_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_2)
  %glo_2_qw   = extractelement <4 x i32> %glo_qs_v0, i32 1
  %glo_2_q32  = and i32 %glo_2_qw, 65535
  %glo_2_qhw  = extractelement <4 x i32> %glo_qh_v, i32 0
  %glo_2_qhr  = lshr i32 %glo_2_qhw, 16
  %glo_2_qh32 = and i32 %glo_2_qhr, 255
  %glo_2_qs0  = and i32 %glo_2_q32, 255
  %glo_2_qh0s = shl i32 %glo_2_qh32, 8
  %glo_2_qh0m = and i32 %glo_2_qh0s, 1792
  %glo_2_gi0  = or i32 %glo_2_qs0, %glo_2_qh0m
  %glo_2_gi0_64 = zext i32 %glo_2_gi0 to i64
  %glo_2_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_2_gi0_64
  %glo_2_gr0  = load <4 x i32>, ptr addrspace(3) %glo_2_pg0, align 16
  %glo_2_gh0  = bitcast <4 x i32> %glo_2_gr0 to <8 x half>
  %glo_2_qs1  = lshr i32 %glo_2_q32, 8
  %glo_2_qh1s = shl i32 %glo_2_qh32, 4
  %glo_2_qh1m = and i32 %glo_2_qh1s, 1792
  %glo_2_gi1  = or i32 %glo_2_qs1, %glo_2_qh1m
  %glo_2_gi1_64 = zext i32 %glo_2_gi1 to i64
  %glo_2_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_2_gi1_64
  %glo_2_gr1  = load <4 x i32>, ptr addrspace(3) %glo_2_pg1, align 16
  %glo_2_gh1  = bitcast <4 x i32> %glo_2_gr1 to <8 x half>
  %glo_2_scr  = lshr i32 %glo_sclo, 6
  %glo_2_sc3  = and i32 %glo_2_scr, 7
  %glo_2_sc2  = shl i32 %glo_2_sc3, 1
  %glo_2_sco  = or i32 %glo_2_sc2, 1
  %glo_2_scf  = uitofp i32 %glo_2_sco to float
  %glo_2_dl   = fmul float %glo_d, %glo_2_scf
  %glo_2_db0  = and i32 %glo_2_qh32, 8
  %glo_2_dn0  = icmp ne i32 %glo_2_db0, 0
  %glo_2_del0 = select i1 %glo_2_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_2_bs0  = fmul float %glo_2_dl, %glo_2_del0
  %glo_2_db1  = and i32 %glo_2_qh32, 128
  %glo_2_dn1  = icmp ne i32 %glo_2_db1, 0
  %glo_2_del1 = select i1 %glo_2_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_2_bs1  = fmul float %glo_2_dl, %glo_2_del1
  %glo_2_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_2_gh0, float %glo_2_dl, float %glo_2_bs0)
  %glo_2_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_2_gh1, float %glo_2_dl, float %glo_2_bs1)
  %wbg_lo_2  = shufflevector <8 x half> %glo_2_w0, <8 x half> %glo_2_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_2_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 1
  %ulo_2_q32  = and i32 %ulo_2_qw, 65535
  %ulo_2_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 0
  %ulo_2_qhr  = lshr i32 %ulo_2_qhw, 16
  %ulo_2_qh32 = and i32 %ulo_2_qhr, 255
  %ulo_2_qs0  = and i32 %ulo_2_q32, 255
  %ulo_2_qh0s = shl i32 %ulo_2_qh32, 8
  %ulo_2_qh0m = and i32 %ulo_2_qh0s, 1792
  %ulo_2_gi0  = or i32 %ulo_2_qs0, %ulo_2_qh0m
  %ulo_2_gi0_64 = zext i32 %ulo_2_gi0 to i64
  %ulo_2_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_2_gi0_64
  %ulo_2_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_2_pg0, align 16
  %ulo_2_gh0  = bitcast <4 x i32> %ulo_2_gr0 to <8 x half>
  %ulo_2_qs1  = lshr i32 %ulo_2_q32, 8
  %ulo_2_qh1s = shl i32 %ulo_2_qh32, 4
  %ulo_2_qh1m = and i32 %ulo_2_qh1s, 1792
  %ulo_2_gi1  = or i32 %ulo_2_qs1, %ulo_2_qh1m
  %ulo_2_gi1_64 = zext i32 %ulo_2_gi1 to i64
  %ulo_2_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_2_gi1_64
  %ulo_2_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_2_pg1, align 16
  %ulo_2_gh1  = bitcast <4 x i32> %ulo_2_gr1 to <8 x half>
  %ulo_2_scr  = lshr i32 %ulo_sclo, 6
  %ulo_2_sc3  = and i32 %ulo_2_scr, 7
  %ulo_2_sc2  = shl i32 %ulo_2_sc3, 1
  %ulo_2_sco  = or i32 %ulo_2_sc2, 1
  %ulo_2_scf  = uitofp i32 %ulo_2_sco to float
  %ulo_2_dl   = fmul float %ulo_d, %ulo_2_scf
  %ulo_2_db0  = and i32 %ulo_2_qh32, 8
  %ulo_2_dn0  = icmp ne i32 %ulo_2_db0, 0
  %ulo_2_del0 = select i1 %ulo_2_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_2_bs0  = fmul float %ulo_2_dl, %ulo_2_del0
  %ulo_2_db1  = and i32 %ulo_2_qh32, 128
  %ulo_2_dn1  = icmp ne i32 %ulo_2_db1, 0
  %ulo_2_del1 = select i1 %ulo_2_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_2_bs1  = fmul float %ulo_2_dl, %ulo_2_del1
  %ulo_2_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_2_gh0, float %ulo_2_dl, float %ulo_2_bs0)
  %ulo_2_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_2_gh1, float %ulo_2_dl, float %ulo_2_bs1)
  %wbu_lo_2  = shufflevector <8 x half> %ulo_2_w0, <8 x half> %ulo_2_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_2, <16 x half> %wbg_lo_2, <8 x float> %ga0_lo_1)
  %ua0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_2, <16 x half> %wbu_lo_2, <8 x float> %ua0_lo_1)
  %px0_lo_3 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 48
  %xa0_lo_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_3)
  %glo_3_qw   = extractelement <4 x i32> %glo_qs_v0, i32 1
  %glo_3_q32  = lshr i32 %glo_3_qw, 16
  %glo_3_qhw  = extractelement <4 x i32> %glo_qh_v, i32 0
  %glo_3_qhr  = lshr i32 %glo_3_qhw, 24
  %glo_3_qh32 = and i32 %glo_3_qhr, 255
  %glo_3_qs0  = and i32 %glo_3_q32, 255
  %glo_3_qh0s = shl i32 %glo_3_qh32, 8
  %glo_3_qh0m = and i32 %glo_3_qh0s, 1792
  %glo_3_gi0  = or i32 %glo_3_qs0, %glo_3_qh0m
  %glo_3_gi0_64 = zext i32 %glo_3_gi0 to i64
  %glo_3_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_3_gi0_64
  %glo_3_gr0  = load <4 x i32>, ptr addrspace(3) %glo_3_pg0, align 16
  %glo_3_gh0  = bitcast <4 x i32> %glo_3_gr0 to <8 x half>
  %glo_3_qs1  = lshr i32 %glo_3_q32, 8
  %glo_3_qh1s = shl i32 %glo_3_qh32, 4
  %glo_3_qh1m = and i32 %glo_3_qh1s, 1792
  %glo_3_gi1  = or i32 %glo_3_qs1, %glo_3_qh1m
  %glo_3_gi1_64 = zext i32 %glo_3_gi1 to i64
  %glo_3_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_3_gi1_64
  %glo_3_gr1  = load <4 x i32>, ptr addrspace(3) %glo_3_pg1, align 16
  %glo_3_gh1  = bitcast <4 x i32> %glo_3_gr1 to <8 x half>
  %glo_3_scr  = lshr i32 %glo_sclo, 9
  %glo_3_sc3  = and i32 %glo_3_scr, 7
  %glo_3_sc2  = shl i32 %glo_3_sc3, 1
  %glo_3_sco  = or i32 %glo_3_sc2, 1
  %glo_3_scf  = uitofp i32 %glo_3_sco to float
  %glo_3_dl   = fmul float %glo_d, %glo_3_scf
  %glo_3_db0  = and i32 %glo_3_qh32, 8
  %glo_3_dn0  = icmp ne i32 %glo_3_db0, 0
  %glo_3_del0 = select i1 %glo_3_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_3_bs0  = fmul float %glo_3_dl, %glo_3_del0
  %glo_3_db1  = and i32 %glo_3_qh32, 128
  %glo_3_dn1  = icmp ne i32 %glo_3_db1, 0
  %glo_3_del1 = select i1 %glo_3_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_3_bs1  = fmul float %glo_3_dl, %glo_3_del1
  %glo_3_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_3_gh0, float %glo_3_dl, float %glo_3_bs0)
  %glo_3_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_3_gh1, float %glo_3_dl, float %glo_3_bs1)
  %wbg_lo_3  = shufflevector <8 x half> %glo_3_w0, <8 x half> %glo_3_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_3_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 1
  %ulo_3_q32  = lshr i32 %ulo_3_qw, 16
  %ulo_3_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 0
  %ulo_3_qhr  = lshr i32 %ulo_3_qhw, 24
  %ulo_3_qh32 = and i32 %ulo_3_qhr, 255
  %ulo_3_qs0  = and i32 %ulo_3_q32, 255
  %ulo_3_qh0s = shl i32 %ulo_3_qh32, 8
  %ulo_3_qh0m = and i32 %ulo_3_qh0s, 1792
  %ulo_3_gi0  = or i32 %ulo_3_qs0, %ulo_3_qh0m
  %ulo_3_gi0_64 = zext i32 %ulo_3_gi0 to i64
  %ulo_3_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_3_gi0_64
  %ulo_3_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_3_pg0, align 16
  %ulo_3_gh0  = bitcast <4 x i32> %ulo_3_gr0 to <8 x half>
  %ulo_3_qs1  = lshr i32 %ulo_3_q32, 8
  %ulo_3_qh1s = shl i32 %ulo_3_qh32, 4
  %ulo_3_qh1m = and i32 %ulo_3_qh1s, 1792
  %ulo_3_gi1  = or i32 %ulo_3_qs1, %ulo_3_qh1m
  %ulo_3_gi1_64 = zext i32 %ulo_3_gi1 to i64
  %ulo_3_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_3_gi1_64
  %ulo_3_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_3_pg1, align 16
  %ulo_3_gh1  = bitcast <4 x i32> %ulo_3_gr1 to <8 x half>
  %ulo_3_scr  = lshr i32 %ulo_sclo, 9
  %ulo_3_sc3  = and i32 %ulo_3_scr, 7
  %ulo_3_sc2  = shl i32 %ulo_3_sc3, 1
  %ulo_3_sco  = or i32 %ulo_3_sc2, 1
  %ulo_3_scf  = uitofp i32 %ulo_3_sco to float
  %ulo_3_dl   = fmul float %ulo_d, %ulo_3_scf
  %ulo_3_db0  = and i32 %ulo_3_qh32, 8
  %ulo_3_dn0  = icmp ne i32 %ulo_3_db0, 0
  %ulo_3_del0 = select i1 %ulo_3_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_3_bs0  = fmul float %ulo_3_dl, %ulo_3_del0
  %ulo_3_db1  = and i32 %ulo_3_qh32, 128
  %ulo_3_dn1  = icmp ne i32 %ulo_3_db1, 0
  %ulo_3_del1 = select i1 %ulo_3_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_3_bs1  = fmul float %ulo_3_dl, %ulo_3_del1
  %ulo_3_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_3_gh0, float %ulo_3_dl, float %ulo_3_bs0)
  %ulo_3_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_3_gh1, float %ulo_3_dl, float %ulo_3_bs1)
  %wbu_lo_3  = shufflevector <8 x half> %ulo_3_w0, <8 x half> %ulo_3_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_3, <16 x half> %wbg_lo_3, <8 x float> %ga0_lo_2)
  %ua0_lo_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_3, <16 x half> %wbu_lo_3, <8 x float> %ua0_lo_2)
  %px0_lo_4 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 64
  %xa0_lo_4 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_4)
  %glo_4_qw   = extractelement <4 x i32> %glo_qs_v0, i32 2
  %glo_4_q32  = and i32 %glo_4_qw, 65535
  %glo_4_qhw  = extractelement <4 x i32> %glo_qh_v, i32 1
  %glo_4_qh32 = and i32 %glo_4_qhw, 255
  %glo_4_qs0  = and i32 %glo_4_q32, 255
  %glo_4_qh0s = shl i32 %glo_4_qh32, 8
  %glo_4_qh0m = and i32 %glo_4_qh0s, 1792
  %glo_4_gi0  = or i32 %glo_4_qs0, %glo_4_qh0m
  %glo_4_gi0_64 = zext i32 %glo_4_gi0 to i64
  %glo_4_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_4_gi0_64
  %glo_4_gr0  = load <4 x i32>, ptr addrspace(3) %glo_4_pg0, align 16
  %glo_4_gh0  = bitcast <4 x i32> %glo_4_gr0 to <8 x half>
  %glo_4_qs1  = lshr i32 %glo_4_q32, 8
  %glo_4_qh1s = shl i32 %glo_4_qh32, 4
  %glo_4_qh1m = and i32 %glo_4_qh1s, 1792
  %glo_4_gi1  = or i32 %glo_4_qs1, %glo_4_qh1m
  %glo_4_gi1_64 = zext i32 %glo_4_gi1 to i64
  %glo_4_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_4_gi1_64
  %glo_4_gr1  = load <4 x i32>, ptr addrspace(3) %glo_4_pg1, align 16
  %glo_4_gh1  = bitcast <4 x i32> %glo_4_gr1 to <8 x half>
  %glo_4_scr  = lshr i32 %glo_sclo, 16
  %glo_4_sc3  = and i32 %glo_4_scr, 7
  %glo_4_sc2  = shl i32 %glo_4_sc3, 1
  %glo_4_sco  = or i32 %glo_4_sc2, 1
  %glo_4_scf  = uitofp i32 %glo_4_sco to float
  %glo_4_dl   = fmul float %glo_d, %glo_4_scf
  %glo_4_db0  = and i32 %glo_4_qh32, 8
  %glo_4_dn0  = icmp ne i32 %glo_4_db0, 0
  %glo_4_del0 = select i1 %glo_4_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_4_bs0  = fmul float %glo_4_dl, %glo_4_del0
  %glo_4_db1  = and i32 %glo_4_qh32, 128
  %glo_4_dn1  = icmp ne i32 %glo_4_db1, 0
  %glo_4_del1 = select i1 %glo_4_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_4_bs1  = fmul float %glo_4_dl, %glo_4_del1
  %glo_4_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_4_gh0, float %glo_4_dl, float %glo_4_bs0)
  %glo_4_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_4_gh1, float %glo_4_dl, float %glo_4_bs1)
  %wbg_lo_4  = shufflevector <8 x half> %glo_4_w0, <8 x half> %glo_4_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_4_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 2
  %ulo_4_q32  = and i32 %ulo_4_qw, 65535
  %ulo_4_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 1
  %ulo_4_qh32 = and i32 %ulo_4_qhw, 255
  %ulo_4_qs0  = and i32 %ulo_4_q32, 255
  %ulo_4_qh0s = shl i32 %ulo_4_qh32, 8
  %ulo_4_qh0m = and i32 %ulo_4_qh0s, 1792
  %ulo_4_gi0  = or i32 %ulo_4_qs0, %ulo_4_qh0m
  %ulo_4_gi0_64 = zext i32 %ulo_4_gi0 to i64
  %ulo_4_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_4_gi0_64
  %ulo_4_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_4_pg0, align 16
  %ulo_4_gh0  = bitcast <4 x i32> %ulo_4_gr0 to <8 x half>
  %ulo_4_qs1  = lshr i32 %ulo_4_q32, 8
  %ulo_4_qh1s = shl i32 %ulo_4_qh32, 4
  %ulo_4_qh1m = and i32 %ulo_4_qh1s, 1792
  %ulo_4_gi1  = or i32 %ulo_4_qs1, %ulo_4_qh1m
  %ulo_4_gi1_64 = zext i32 %ulo_4_gi1 to i64
  %ulo_4_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_4_gi1_64
  %ulo_4_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_4_pg1, align 16
  %ulo_4_gh1  = bitcast <4 x i32> %ulo_4_gr1 to <8 x half>
  %ulo_4_scr  = lshr i32 %ulo_sclo, 16
  %ulo_4_sc3  = and i32 %ulo_4_scr, 7
  %ulo_4_sc2  = shl i32 %ulo_4_sc3, 1
  %ulo_4_sco  = or i32 %ulo_4_sc2, 1
  %ulo_4_scf  = uitofp i32 %ulo_4_sco to float
  %ulo_4_dl   = fmul float %ulo_d, %ulo_4_scf
  %ulo_4_db0  = and i32 %ulo_4_qh32, 8
  %ulo_4_dn0  = icmp ne i32 %ulo_4_db0, 0
  %ulo_4_del0 = select i1 %ulo_4_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_4_bs0  = fmul float %ulo_4_dl, %ulo_4_del0
  %ulo_4_db1  = and i32 %ulo_4_qh32, 128
  %ulo_4_dn1  = icmp ne i32 %ulo_4_db1, 0
  %ulo_4_del1 = select i1 %ulo_4_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_4_bs1  = fmul float %ulo_4_dl, %ulo_4_del1
  %ulo_4_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_4_gh0, float %ulo_4_dl, float %ulo_4_bs0)
  %ulo_4_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_4_gh1, float %ulo_4_dl, float %ulo_4_bs1)
  %wbu_lo_4  = shufflevector <8 x half> %ulo_4_w0, <8 x half> %ulo_4_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_4, <16 x half> %wbg_lo_4, <8 x float> %ga0_lo_3)
  %ua0_lo_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_4, <16 x half> %wbu_lo_4, <8 x float> %ua0_lo_3)
  %px0_lo_5 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 80
  %xa0_lo_5 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_5)
  %glo_5_qw   = extractelement <4 x i32> %glo_qs_v0, i32 2
  %glo_5_q32  = lshr i32 %glo_5_qw, 16
  %glo_5_qhw  = extractelement <4 x i32> %glo_qh_v, i32 1
  %glo_5_qhr  = lshr i32 %glo_5_qhw, 8
  %glo_5_qh32 = and i32 %glo_5_qhr, 255
  %glo_5_qs0  = and i32 %glo_5_q32, 255
  %glo_5_qh0s = shl i32 %glo_5_qh32, 8
  %glo_5_qh0m = and i32 %glo_5_qh0s, 1792
  %glo_5_gi0  = or i32 %glo_5_qs0, %glo_5_qh0m
  %glo_5_gi0_64 = zext i32 %glo_5_gi0 to i64
  %glo_5_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_5_gi0_64
  %glo_5_gr0  = load <4 x i32>, ptr addrspace(3) %glo_5_pg0, align 16
  %glo_5_gh0  = bitcast <4 x i32> %glo_5_gr0 to <8 x half>
  %glo_5_qs1  = lshr i32 %glo_5_q32, 8
  %glo_5_qh1s = shl i32 %glo_5_qh32, 4
  %glo_5_qh1m = and i32 %glo_5_qh1s, 1792
  %glo_5_gi1  = or i32 %glo_5_qs1, %glo_5_qh1m
  %glo_5_gi1_64 = zext i32 %glo_5_gi1 to i64
  %glo_5_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_5_gi1_64
  %glo_5_gr1  = load <4 x i32>, ptr addrspace(3) %glo_5_pg1, align 16
  %glo_5_gh1  = bitcast <4 x i32> %glo_5_gr1 to <8 x half>
  %glo_5_scr  = lshr i32 %glo_sclo, 19
  %glo_5_sc3  = and i32 %glo_5_scr, 7
  %glo_5_sc2  = shl i32 %glo_5_sc3, 1
  %glo_5_sco  = or i32 %glo_5_sc2, 1
  %glo_5_scf  = uitofp i32 %glo_5_sco to float
  %glo_5_dl   = fmul float %glo_d, %glo_5_scf
  %glo_5_db0  = and i32 %glo_5_qh32, 8
  %glo_5_dn0  = icmp ne i32 %glo_5_db0, 0
  %glo_5_del0 = select i1 %glo_5_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_5_bs0  = fmul float %glo_5_dl, %glo_5_del0
  %glo_5_db1  = and i32 %glo_5_qh32, 128
  %glo_5_dn1  = icmp ne i32 %glo_5_db1, 0
  %glo_5_del1 = select i1 %glo_5_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_5_bs1  = fmul float %glo_5_dl, %glo_5_del1
  %glo_5_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_5_gh0, float %glo_5_dl, float %glo_5_bs0)
  %glo_5_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_5_gh1, float %glo_5_dl, float %glo_5_bs1)
  %wbg_lo_5  = shufflevector <8 x half> %glo_5_w0, <8 x half> %glo_5_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_5_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 2
  %ulo_5_q32  = lshr i32 %ulo_5_qw, 16
  %ulo_5_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 1
  %ulo_5_qhr  = lshr i32 %ulo_5_qhw, 8
  %ulo_5_qh32 = and i32 %ulo_5_qhr, 255
  %ulo_5_qs0  = and i32 %ulo_5_q32, 255
  %ulo_5_qh0s = shl i32 %ulo_5_qh32, 8
  %ulo_5_qh0m = and i32 %ulo_5_qh0s, 1792
  %ulo_5_gi0  = or i32 %ulo_5_qs0, %ulo_5_qh0m
  %ulo_5_gi0_64 = zext i32 %ulo_5_gi0 to i64
  %ulo_5_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_5_gi0_64
  %ulo_5_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_5_pg0, align 16
  %ulo_5_gh0  = bitcast <4 x i32> %ulo_5_gr0 to <8 x half>
  %ulo_5_qs1  = lshr i32 %ulo_5_q32, 8
  %ulo_5_qh1s = shl i32 %ulo_5_qh32, 4
  %ulo_5_qh1m = and i32 %ulo_5_qh1s, 1792
  %ulo_5_gi1  = or i32 %ulo_5_qs1, %ulo_5_qh1m
  %ulo_5_gi1_64 = zext i32 %ulo_5_gi1 to i64
  %ulo_5_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_5_gi1_64
  %ulo_5_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_5_pg1, align 16
  %ulo_5_gh1  = bitcast <4 x i32> %ulo_5_gr1 to <8 x half>
  %ulo_5_scr  = lshr i32 %ulo_sclo, 19
  %ulo_5_sc3  = and i32 %ulo_5_scr, 7
  %ulo_5_sc2  = shl i32 %ulo_5_sc3, 1
  %ulo_5_sco  = or i32 %ulo_5_sc2, 1
  %ulo_5_scf  = uitofp i32 %ulo_5_sco to float
  %ulo_5_dl   = fmul float %ulo_d, %ulo_5_scf
  %ulo_5_db0  = and i32 %ulo_5_qh32, 8
  %ulo_5_dn0  = icmp ne i32 %ulo_5_db0, 0
  %ulo_5_del0 = select i1 %ulo_5_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_5_bs0  = fmul float %ulo_5_dl, %ulo_5_del0
  %ulo_5_db1  = and i32 %ulo_5_qh32, 128
  %ulo_5_dn1  = icmp ne i32 %ulo_5_db1, 0
  %ulo_5_del1 = select i1 %ulo_5_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_5_bs1  = fmul float %ulo_5_dl, %ulo_5_del1
  %ulo_5_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_5_gh0, float %ulo_5_dl, float %ulo_5_bs0)
  %ulo_5_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_5_gh1, float %ulo_5_dl, float %ulo_5_bs1)
  %wbu_lo_5  = shufflevector <8 x half> %ulo_5_w0, <8 x half> %ulo_5_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_5, <16 x half> %wbg_lo_5, <8 x float> %ga0_lo_4)
  %ua0_lo_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_5, <16 x half> %wbu_lo_5, <8 x float> %ua0_lo_4)
  %px0_lo_6 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 96
  %xa0_lo_6 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_6)
  %glo_6_qw   = extractelement <4 x i32> %glo_qs_v0, i32 3
  %glo_6_q32  = and i32 %glo_6_qw, 65535
  %glo_6_qhw  = extractelement <4 x i32> %glo_qh_v, i32 1
  %glo_6_qhr  = lshr i32 %glo_6_qhw, 16
  %glo_6_qh32 = and i32 %glo_6_qhr, 255
  %glo_6_qs0  = and i32 %glo_6_q32, 255
  %glo_6_qh0s = shl i32 %glo_6_qh32, 8
  %glo_6_qh0m = and i32 %glo_6_qh0s, 1792
  %glo_6_gi0  = or i32 %glo_6_qs0, %glo_6_qh0m
  %glo_6_gi0_64 = zext i32 %glo_6_gi0 to i64
  %glo_6_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_6_gi0_64
  %glo_6_gr0  = load <4 x i32>, ptr addrspace(3) %glo_6_pg0, align 16
  %glo_6_gh0  = bitcast <4 x i32> %glo_6_gr0 to <8 x half>
  %glo_6_qs1  = lshr i32 %glo_6_q32, 8
  %glo_6_qh1s = shl i32 %glo_6_qh32, 4
  %glo_6_qh1m = and i32 %glo_6_qh1s, 1792
  %glo_6_gi1  = or i32 %glo_6_qs1, %glo_6_qh1m
  %glo_6_gi1_64 = zext i32 %glo_6_gi1 to i64
  %glo_6_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_6_gi1_64
  %glo_6_gr1  = load <4 x i32>, ptr addrspace(3) %glo_6_pg1, align 16
  %glo_6_gh1  = bitcast <4 x i32> %glo_6_gr1 to <8 x half>
  %glo_6_scr  = lshr i32 %glo_sclo, 22
  %glo_6_sc3  = and i32 %glo_6_scr, 7
  %glo_6_sc2  = shl i32 %glo_6_sc3, 1
  %glo_6_sco  = or i32 %glo_6_sc2, 1
  %glo_6_scf  = uitofp i32 %glo_6_sco to float
  %glo_6_dl   = fmul float %glo_d, %glo_6_scf
  %glo_6_db0  = and i32 %glo_6_qh32, 8
  %glo_6_dn0  = icmp ne i32 %glo_6_db0, 0
  %glo_6_del0 = select i1 %glo_6_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_6_bs0  = fmul float %glo_6_dl, %glo_6_del0
  %glo_6_db1  = and i32 %glo_6_qh32, 128
  %glo_6_dn1  = icmp ne i32 %glo_6_db1, 0
  %glo_6_del1 = select i1 %glo_6_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_6_bs1  = fmul float %glo_6_dl, %glo_6_del1
  %glo_6_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_6_gh0, float %glo_6_dl, float %glo_6_bs0)
  %glo_6_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_6_gh1, float %glo_6_dl, float %glo_6_bs1)
  %wbg_lo_6  = shufflevector <8 x half> %glo_6_w0, <8 x half> %glo_6_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_6_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 3
  %ulo_6_q32  = and i32 %ulo_6_qw, 65535
  %ulo_6_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 1
  %ulo_6_qhr  = lshr i32 %ulo_6_qhw, 16
  %ulo_6_qh32 = and i32 %ulo_6_qhr, 255
  %ulo_6_qs0  = and i32 %ulo_6_q32, 255
  %ulo_6_qh0s = shl i32 %ulo_6_qh32, 8
  %ulo_6_qh0m = and i32 %ulo_6_qh0s, 1792
  %ulo_6_gi0  = or i32 %ulo_6_qs0, %ulo_6_qh0m
  %ulo_6_gi0_64 = zext i32 %ulo_6_gi0 to i64
  %ulo_6_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_6_gi0_64
  %ulo_6_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_6_pg0, align 16
  %ulo_6_gh0  = bitcast <4 x i32> %ulo_6_gr0 to <8 x half>
  %ulo_6_qs1  = lshr i32 %ulo_6_q32, 8
  %ulo_6_qh1s = shl i32 %ulo_6_qh32, 4
  %ulo_6_qh1m = and i32 %ulo_6_qh1s, 1792
  %ulo_6_gi1  = or i32 %ulo_6_qs1, %ulo_6_qh1m
  %ulo_6_gi1_64 = zext i32 %ulo_6_gi1 to i64
  %ulo_6_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_6_gi1_64
  %ulo_6_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_6_pg1, align 16
  %ulo_6_gh1  = bitcast <4 x i32> %ulo_6_gr1 to <8 x half>
  %ulo_6_scr  = lshr i32 %ulo_sclo, 22
  %ulo_6_sc3  = and i32 %ulo_6_scr, 7
  %ulo_6_sc2  = shl i32 %ulo_6_sc3, 1
  %ulo_6_sco  = or i32 %ulo_6_sc2, 1
  %ulo_6_scf  = uitofp i32 %ulo_6_sco to float
  %ulo_6_dl   = fmul float %ulo_d, %ulo_6_scf
  %ulo_6_db0  = and i32 %ulo_6_qh32, 8
  %ulo_6_dn0  = icmp ne i32 %ulo_6_db0, 0
  %ulo_6_del0 = select i1 %ulo_6_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_6_bs0  = fmul float %ulo_6_dl, %ulo_6_del0
  %ulo_6_db1  = and i32 %ulo_6_qh32, 128
  %ulo_6_dn1  = icmp ne i32 %ulo_6_db1, 0
  %ulo_6_del1 = select i1 %ulo_6_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_6_bs1  = fmul float %ulo_6_dl, %ulo_6_del1
  %ulo_6_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_6_gh0, float %ulo_6_dl, float %ulo_6_bs0)
  %ulo_6_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_6_gh1, float %ulo_6_dl, float %ulo_6_bs1)
  %wbu_lo_6  = shufflevector <8 x half> %ulo_6_w0, <8 x half> %ulo_6_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_6, <16 x half> %wbg_lo_6, <8 x float> %ga0_lo_5)
  %ua0_lo_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_6, <16 x half> %wbu_lo_6, <8 x float> %ua0_lo_5)
  %px0_lo_7 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 112
  %xa0_lo_7 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_7)
  %glo_7_qw   = extractelement <4 x i32> %glo_qs_v0, i32 3
  %glo_7_q32  = lshr i32 %glo_7_qw, 16
  %glo_7_qhw  = extractelement <4 x i32> %glo_qh_v, i32 1
  %glo_7_qhr  = lshr i32 %glo_7_qhw, 24
  %glo_7_qh32 = and i32 %glo_7_qhr, 255
  %glo_7_qs0  = and i32 %glo_7_q32, 255
  %glo_7_qh0s = shl i32 %glo_7_qh32, 8
  %glo_7_qh0m = and i32 %glo_7_qh0s, 1792
  %glo_7_gi0  = or i32 %glo_7_qs0, %glo_7_qh0m
  %glo_7_gi0_64 = zext i32 %glo_7_gi0 to i64
  %glo_7_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_7_gi0_64
  %glo_7_gr0  = load <4 x i32>, ptr addrspace(3) %glo_7_pg0, align 16
  %glo_7_gh0  = bitcast <4 x i32> %glo_7_gr0 to <8 x half>
  %glo_7_qs1  = lshr i32 %glo_7_q32, 8
  %glo_7_qh1s = shl i32 %glo_7_qh32, 4
  %glo_7_qh1m = and i32 %glo_7_qh1s, 1792
  %glo_7_gi1  = or i32 %glo_7_qs1, %glo_7_qh1m
  %glo_7_gi1_64 = zext i32 %glo_7_gi1 to i64
  %glo_7_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_7_gi1_64
  %glo_7_gr1  = load <4 x i32>, ptr addrspace(3) %glo_7_pg1, align 16
  %glo_7_gh1  = bitcast <4 x i32> %glo_7_gr1 to <8 x half>
  %glo_7_scr  = lshr i32 %glo_sclo, 25
  %glo_7_sc3  = and i32 %glo_7_scr, 7
  %glo_7_sc2  = shl i32 %glo_7_sc3, 1
  %glo_7_sco  = or i32 %glo_7_sc2, 1
  %glo_7_scf  = uitofp i32 %glo_7_sco to float
  %glo_7_dl   = fmul float %glo_d, %glo_7_scf
  %glo_7_db0  = and i32 %glo_7_qh32, 8
  %glo_7_dn0  = icmp ne i32 %glo_7_db0, 0
  %glo_7_del0 = select i1 %glo_7_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_7_bs0  = fmul float %glo_7_dl, %glo_7_del0
  %glo_7_db1  = and i32 %glo_7_qh32, 128
  %glo_7_dn1  = icmp ne i32 %glo_7_db1, 0
  %glo_7_del1 = select i1 %glo_7_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_7_bs1  = fmul float %glo_7_dl, %glo_7_del1
  %glo_7_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_7_gh0, float %glo_7_dl, float %glo_7_bs0)
  %glo_7_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_7_gh1, float %glo_7_dl, float %glo_7_bs1)
  %wbg_lo_7  = shufflevector <8 x half> %glo_7_w0, <8 x half> %glo_7_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_7_qw   = extractelement <4 x i32> %ulo_qs_v0, i32 3
  %ulo_7_q32  = lshr i32 %ulo_7_qw, 16
  %ulo_7_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 1
  %ulo_7_qhr  = lshr i32 %ulo_7_qhw, 24
  %ulo_7_qh32 = and i32 %ulo_7_qhr, 255
  %ulo_7_qs0  = and i32 %ulo_7_q32, 255
  %ulo_7_qh0s = shl i32 %ulo_7_qh32, 8
  %ulo_7_qh0m = and i32 %ulo_7_qh0s, 1792
  %ulo_7_gi0  = or i32 %ulo_7_qs0, %ulo_7_qh0m
  %ulo_7_gi0_64 = zext i32 %ulo_7_gi0 to i64
  %ulo_7_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_7_gi0_64
  %ulo_7_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_7_pg0, align 16
  %ulo_7_gh0  = bitcast <4 x i32> %ulo_7_gr0 to <8 x half>
  %ulo_7_qs1  = lshr i32 %ulo_7_q32, 8
  %ulo_7_qh1s = shl i32 %ulo_7_qh32, 4
  %ulo_7_qh1m = and i32 %ulo_7_qh1s, 1792
  %ulo_7_gi1  = or i32 %ulo_7_qs1, %ulo_7_qh1m
  %ulo_7_gi1_64 = zext i32 %ulo_7_gi1 to i64
  %ulo_7_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_7_gi1_64
  %ulo_7_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_7_pg1, align 16
  %ulo_7_gh1  = bitcast <4 x i32> %ulo_7_gr1 to <8 x half>
  %ulo_7_scr  = lshr i32 %ulo_sclo, 25
  %ulo_7_sc3  = and i32 %ulo_7_scr, 7
  %ulo_7_sc2  = shl i32 %ulo_7_sc3, 1
  %ulo_7_sco  = or i32 %ulo_7_sc2, 1
  %ulo_7_scf  = uitofp i32 %ulo_7_sco to float
  %ulo_7_dl   = fmul float %ulo_d, %ulo_7_scf
  %ulo_7_db0  = and i32 %ulo_7_qh32, 8
  %ulo_7_dn0  = icmp ne i32 %ulo_7_db0, 0
  %ulo_7_del0 = select i1 %ulo_7_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_7_bs0  = fmul float %ulo_7_dl, %ulo_7_del0
  %ulo_7_db1  = and i32 %ulo_7_qh32, 128
  %ulo_7_dn1  = icmp ne i32 %ulo_7_db1, 0
  %ulo_7_del1 = select i1 %ulo_7_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_7_bs1  = fmul float %ulo_7_dl, %ulo_7_del1
  %ulo_7_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_7_gh0, float %ulo_7_dl, float %ulo_7_bs0)
  %ulo_7_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_7_gh1, float %ulo_7_dl, float %ulo_7_bs1)
  %wbu_lo_7  = shufflevector <8 x half> %ulo_7_w0, <8 x half> %ulo_7_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_7, <16 x half> %wbg_lo_7, <8 x float> %ga0_lo_6)
  %ua0_lo_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_7, <16 x half> %wbu_lo_7, <8 x float> %ua0_lo_6)
  %px0_lo_8 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 128
  %xa0_lo_8 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_8)
  %glo_8_qw   = extractelement <4 x i32> %glo_qs_v1, i32 0
  %glo_8_q32  = and i32 %glo_8_qw, 65535
  %glo_8_qhw  = extractelement <4 x i32> %glo_qh_v, i32 2
  %glo_8_qh32 = and i32 %glo_8_qhw, 255
  %glo_8_qs0  = and i32 %glo_8_q32, 255
  %glo_8_qh0s = shl i32 %glo_8_qh32, 8
  %glo_8_qh0m = and i32 %glo_8_qh0s, 1792
  %glo_8_gi0  = or i32 %glo_8_qs0, %glo_8_qh0m
  %glo_8_gi0_64 = zext i32 %glo_8_gi0 to i64
  %glo_8_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_8_gi0_64
  %glo_8_gr0  = load <4 x i32>, ptr addrspace(3) %glo_8_pg0, align 16
  %glo_8_gh0  = bitcast <4 x i32> %glo_8_gr0 to <8 x half>
  %glo_8_qs1  = lshr i32 %glo_8_q32, 8
  %glo_8_qh1s = shl i32 %glo_8_qh32, 4
  %glo_8_qh1m = and i32 %glo_8_qh1s, 1792
  %glo_8_gi1  = or i32 %glo_8_qs1, %glo_8_qh1m
  %glo_8_gi1_64 = zext i32 %glo_8_gi1 to i64
  %glo_8_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_8_gi1_64
  %glo_8_gr1  = load <4 x i32>, ptr addrspace(3) %glo_8_pg1, align 16
  %glo_8_gh1  = bitcast <4 x i32> %glo_8_gr1 to <8 x half>
  %glo_8_sc3  = and i32 %glo_schi, 7
  %glo_8_sc2  = shl i32 %glo_8_sc3, 1
  %glo_8_sco  = or i32 %glo_8_sc2, 1
  %glo_8_scf  = uitofp i32 %glo_8_sco to float
  %glo_8_dl   = fmul float %glo_d, %glo_8_scf
  %glo_8_db0  = and i32 %glo_8_qh32, 8
  %glo_8_dn0  = icmp ne i32 %glo_8_db0, 0
  %glo_8_del0 = select i1 %glo_8_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_8_bs0  = fmul float %glo_8_dl, %glo_8_del0
  %glo_8_db1  = and i32 %glo_8_qh32, 128
  %glo_8_dn1  = icmp ne i32 %glo_8_db1, 0
  %glo_8_del1 = select i1 %glo_8_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_8_bs1  = fmul float %glo_8_dl, %glo_8_del1
  %glo_8_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_8_gh0, float %glo_8_dl, float %glo_8_bs0)
  %glo_8_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_8_gh1, float %glo_8_dl, float %glo_8_bs1)
  %wbg_lo_8  = shufflevector <8 x half> %glo_8_w0, <8 x half> %glo_8_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_8_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 0
  %ulo_8_q32  = and i32 %ulo_8_qw, 65535
  %ulo_8_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 2
  %ulo_8_qh32 = and i32 %ulo_8_qhw, 255
  %ulo_8_qs0  = and i32 %ulo_8_q32, 255
  %ulo_8_qh0s = shl i32 %ulo_8_qh32, 8
  %ulo_8_qh0m = and i32 %ulo_8_qh0s, 1792
  %ulo_8_gi0  = or i32 %ulo_8_qs0, %ulo_8_qh0m
  %ulo_8_gi0_64 = zext i32 %ulo_8_gi0 to i64
  %ulo_8_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_8_gi0_64
  %ulo_8_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_8_pg0, align 16
  %ulo_8_gh0  = bitcast <4 x i32> %ulo_8_gr0 to <8 x half>
  %ulo_8_qs1  = lshr i32 %ulo_8_q32, 8
  %ulo_8_qh1s = shl i32 %ulo_8_qh32, 4
  %ulo_8_qh1m = and i32 %ulo_8_qh1s, 1792
  %ulo_8_gi1  = or i32 %ulo_8_qs1, %ulo_8_qh1m
  %ulo_8_gi1_64 = zext i32 %ulo_8_gi1 to i64
  %ulo_8_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_8_gi1_64
  %ulo_8_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_8_pg1, align 16
  %ulo_8_gh1  = bitcast <4 x i32> %ulo_8_gr1 to <8 x half>
  %ulo_8_sc3  = and i32 %ulo_schi, 7
  %ulo_8_sc2  = shl i32 %ulo_8_sc3, 1
  %ulo_8_sco  = or i32 %ulo_8_sc2, 1
  %ulo_8_scf  = uitofp i32 %ulo_8_sco to float
  %ulo_8_dl   = fmul float %ulo_d, %ulo_8_scf
  %ulo_8_db0  = and i32 %ulo_8_qh32, 8
  %ulo_8_dn0  = icmp ne i32 %ulo_8_db0, 0
  %ulo_8_del0 = select i1 %ulo_8_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_8_bs0  = fmul float %ulo_8_dl, %ulo_8_del0
  %ulo_8_db1  = and i32 %ulo_8_qh32, 128
  %ulo_8_dn1  = icmp ne i32 %ulo_8_db1, 0
  %ulo_8_del1 = select i1 %ulo_8_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_8_bs1  = fmul float %ulo_8_dl, %ulo_8_del1
  %ulo_8_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_8_gh0, float %ulo_8_dl, float %ulo_8_bs0)
  %ulo_8_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_8_gh1, float %ulo_8_dl, float %ulo_8_bs1)
  %wbu_lo_8  = shufflevector <8 x half> %ulo_8_w0, <8 x half> %ulo_8_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_8, <16 x half> %wbg_lo_8, <8 x float> %ga0_lo_7)
  %ua0_lo_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_8, <16 x half> %wbu_lo_8, <8 x float> %ua0_lo_7)
  %px0_lo_9 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 144
  %xa0_lo_9 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_9)
  %glo_9_qw   = extractelement <4 x i32> %glo_qs_v1, i32 0
  %glo_9_q32  = lshr i32 %glo_9_qw, 16
  %glo_9_qhw  = extractelement <4 x i32> %glo_qh_v, i32 2
  %glo_9_qhr  = lshr i32 %glo_9_qhw, 8
  %glo_9_qh32 = and i32 %glo_9_qhr, 255
  %glo_9_qs0  = and i32 %glo_9_q32, 255
  %glo_9_qh0s = shl i32 %glo_9_qh32, 8
  %glo_9_qh0m = and i32 %glo_9_qh0s, 1792
  %glo_9_gi0  = or i32 %glo_9_qs0, %glo_9_qh0m
  %glo_9_gi0_64 = zext i32 %glo_9_gi0 to i64
  %glo_9_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_9_gi0_64
  %glo_9_gr0  = load <4 x i32>, ptr addrspace(3) %glo_9_pg0, align 16
  %glo_9_gh0  = bitcast <4 x i32> %glo_9_gr0 to <8 x half>
  %glo_9_qs1  = lshr i32 %glo_9_q32, 8
  %glo_9_qh1s = shl i32 %glo_9_qh32, 4
  %glo_9_qh1m = and i32 %glo_9_qh1s, 1792
  %glo_9_gi1  = or i32 %glo_9_qs1, %glo_9_qh1m
  %glo_9_gi1_64 = zext i32 %glo_9_gi1 to i64
  %glo_9_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_9_gi1_64
  %glo_9_gr1  = load <4 x i32>, ptr addrspace(3) %glo_9_pg1, align 16
  %glo_9_gh1  = bitcast <4 x i32> %glo_9_gr1 to <8 x half>
  %glo_9_scr  = lshr i32 %glo_schi, 3
  %glo_9_sc3  = and i32 %glo_9_scr, 7
  %glo_9_sc2  = shl i32 %glo_9_sc3, 1
  %glo_9_sco  = or i32 %glo_9_sc2, 1
  %glo_9_scf  = uitofp i32 %glo_9_sco to float
  %glo_9_dl   = fmul float %glo_d, %glo_9_scf
  %glo_9_db0  = and i32 %glo_9_qh32, 8
  %glo_9_dn0  = icmp ne i32 %glo_9_db0, 0
  %glo_9_del0 = select i1 %glo_9_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_9_bs0  = fmul float %glo_9_dl, %glo_9_del0
  %glo_9_db1  = and i32 %glo_9_qh32, 128
  %glo_9_dn1  = icmp ne i32 %glo_9_db1, 0
  %glo_9_del1 = select i1 %glo_9_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_9_bs1  = fmul float %glo_9_dl, %glo_9_del1
  %glo_9_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_9_gh0, float %glo_9_dl, float %glo_9_bs0)
  %glo_9_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_9_gh1, float %glo_9_dl, float %glo_9_bs1)
  %wbg_lo_9  = shufflevector <8 x half> %glo_9_w0, <8 x half> %glo_9_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_9_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 0
  %ulo_9_q32  = lshr i32 %ulo_9_qw, 16
  %ulo_9_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 2
  %ulo_9_qhr  = lshr i32 %ulo_9_qhw, 8
  %ulo_9_qh32 = and i32 %ulo_9_qhr, 255
  %ulo_9_qs0  = and i32 %ulo_9_q32, 255
  %ulo_9_qh0s = shl i32 %ulo_9_qh32, 8
  %ulo_9_qh0m = and i32 %ulo_9_qh0s, 1792
  %ulo_9_gi0  = or i32 %ulo_9_qs0, %ulo_9_qh0m
  %ulo_9_gi0_64 = zext i32 %ulo_9_gi0 to i64
  %ulo_9_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_9_gi0_64
  %ulo_9_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_9_pg0, align 16
  %ulo_9_gh0  = bitcast <4 x i32> %ulo_9_gr0 to <8 x half>
  %ulo_9_qs1  = lshr i32 %ulo_9_q32, 8
  %ulo_9_qh1s = shl i32 %ulo_9_qh32, 4
  %ulo_9_qh1m = and i32 %ulo_9_qh1s, 1792
  %ulo_9_gi1  = or i32 %ulo_9_qs1, %ulo_9_qh1m
  %ulo_9_gi1_64 = zext i32 %ulo_9_gi1 to i64
  %ulo_9_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_9_gi1_64
  %ulo_9_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_9_pg1, align 16
  %ulo_9_gh1  = bitcast <4 x i32> %ulo_9_gr1 to <8 x half>
  %ulo_9_scr  = lshr i32 %ulo_schi, 3
  %ulo_9_sc3  = and i32 %ulo_9_scr, 7
  %ulo_9_sc2  = shl i32 %ulo_9_sc3, 1
  %ulo_9_sco  = or i32 %ulo_9_sc2, 1
  %ulo_9_scf  = uitofp i32 %ulo_9_sco to float
  %ulo_9_dl   = fmul float %ulo_d, %ulo_9_scf
  %ulo_9_db0  = and i32 %ulo_9_qh32, 8
  %ulo_9_dn0  = icmp ne i32 %ulo_9_db0, 0
  %ulo_9_del0 = select i1 %ulo_9_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_9_bs0  = fmul float %ulo_9_dl, %ulo_9_del0
  %ulo_9_db1  = and i32 %ulo_9_qh32, 128
  %ulo_9_dn1  = icmp ne i32 %ulo_9_db1, 0
  %ulo_9_del1 = select i1 %ulo_9_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_9_bs1  = fmul float %ulo_9_dl, %ulo_9_del1
  %ulo_9_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_9_gh0, float %ulo_9_dl, float %ulo_9_bs0)
  %ulo_9_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_9_gh1, float %ulo_9_dl, float %ulo_9_bs1)
  %wbu_lo_9  = shufflevector <8 x half> %ulo_9_w0, <8 x half> %ulo_9_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_9, <16 x half> %wbg_lo_9, <8 x float> %ga0_lo_8)
  %ua0_lo_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_9, <16 x half> %wbu_lo_9, <8 x float> %ua0_lo_8)
  %px0_lo_10 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 160
  %xa0_lo_10 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_10)
  %glo_10_qw   = extractelement <4 x i32> %glo_qs_v1, i32 1
  %glo_10_q32  = and i32 %glo_10_qw, 65535
  %glo_10_qhw  = extractelement <4 x i32> %glo_qh_v, i32 2
  %glo_10_qhr  = lshr i32 %glo_10_qhw, 16
  %glo_10_qh32 = and i32 %glo_10_qhr, 255
  %glo_10_qs0  = and i32 %glo_10_q32, 255
  %glo_10_qh0s = shl i32 %glo_10_qh32, 8
  %glo_10_qh0m = and i32 %glo_10_qh0s, 1792
  %glo_10_gi0  = or i32 %glo_10_qs0, %glo_10_qh0m
  %glo_10_gi0_64 = zext i32 %glo_10_gi0 to i64
  %glo_10_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_10_gi0_64
  %glo_10_gr0  = load <4 x i32>, ptr addrspace(3) %glo_10_pg0, align 16
  %glo_10_gh0  = bitcast <4 x i32> %glo_10_gr0 to <8 x half>
  %glo_10_qs1  = lshr i32 %glo_10_q32, 8
  %glo_10_qh1s = shl i32 %glo_10_qh32, 4
  %glo_10_qh1m = and i32 %glo_10_qh1s, 1792
  %glo_10_gi1  = or i32 %glo_10_qs1, %glo_10_qh1m
  %glo_10_gi1_64 = zext i32 %glo_10_gi1 to i64
  %glo_10_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_10_gi1_64
  %glo_10_gr1  = load <4 x i32>, ptr addrspace(3) %glo_10_pg1, align 16
  %glo_10_gh1  = bitcast <4 x i32> %glo_10_gr1 to <8 x half>
  %glo_10_scr  = lshr i32 %glo_schi, 6
  %glo_10_sc3  = and i32 %glo_10_scr, 7
  %glo_10_sc2  = shl i32 %glo_10_sc3, 1
  %glo_10_sco  = or i32 %glo_10_sc2, 1
  %glo_10_scf  = uitofp i32 %glo_10_sco to float
  %glo_10_dl   = fmul float %glo_d, %glo_10_scf
  %glo_10_db0  = and i32 %glo_10_qh32, 8
  %glo_10_dn0  = icmp ne i32 %glo_10_db0, 0
  %glo_10_del0 = select i1 %glo_10_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_10_bs0  = fmul float %glo_10_dl, %glo_10_del0
  %glo_10_db1  = and i32 %glo_10_qh32, 128
  %glo_10_dn1  = icmp ne i32 %glo_10_db1, 0
  %glo_10_del1 = select i1 %glo_10_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_10_bs1  = fmul float %glo_10_dl, %glo_10_del1
  %glo_10_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_10_gh0, float %glo_10_dl, float %glo_10_bs0)
  %glo_10_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_10_gh1, float %glo_10_dl, float %glo_10_bs1)
  %wbg_lo_10  = shufflevector <8 x half> %glo_10_w0, <8 x half> %glo_10_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_10_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 1
  %ulo_10_q32  = and i32 %ulo_10_qw, 65535
  %ulo_10_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 2
  %ulo_10_qhr  = lshr i32 %ulo_10_qhw, 16
  %ulo_10_qh32 = and i32 %ulo_10_qhr, 255
  %ulo_10_qs0  = and i32 %ulo_10_q32, 255
  %ulo_10_qh0s = shl i32 %ulo_10_qh32, 8
  %ulo_10_qh0m = and i32 %ulo_10_qh0s, 1792
  %ulo_10_gi0  = or i32 %ulo_10_qs0, %ulo_10_qh0m
  %ulo_10_gi0_64 = zext i32 %ulo_10_gi0 to i64
  %ulo_10_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_10_gi0_64
  %ulo_10_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_10_pg0, align 16
  %ulo_10_gh0  = bitcast <4 x i32> %ulo_10_gr0 to <8 x half>
  %ulo_10_qs1  = lshr i32 %ulo_10_q32, 8
  %ulo_10_qh1s = shl i32 %ulo_10_qh32, 4
  %ulo_10_qh1m = and i32 %ulo_10_qh1s, 1792
  %ulo_10_gi1  = or i32 %ulo_10_qs1, %ulo_10_qh1m
  %ulo_10_gi1_64 = zext i32 %ulo_10_gi1 to i64
  %ulo_10_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_10_gi1_64
  %ulo_10_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_10_pg1, align 16
  %ulo_10_gh1  = bitcast <4 x i32> %ulo_10_gr1 to <8 x half>
  %ulo_10_scr  = lshr i32 %ulo_schi, 6
  %ulo_10_sc3  = and i32 %ulo_10_scr, 7
  %ulo_10_sc2  = shl i32 %ulo_10_sc3, 1
  %ulo_10_sco  = or i32 %ulo_10_sc2, 1
  %ulo_10_scf  = uitofp i32 %ulo_10_sco to float
  %ulo_10_dl   = fmul float %ulo_d, %ulo_10_scf
  %ulo_10_db0  = and i32 %ulo_10_qh32, 8
  %ulo_10_dn0  = icmp ne i32 %ulo_10_db0, 0
  %ulo_10_del0 = select i1 %ulo_10_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_10_bs0  = fmul float %ulo_10_dl, %ulo_10_del0
  %ulo_10_db1  = and i32 %ulo_10_qh32, 128
  %ulo_10_dn1  = icmp ne i32 %ulo_10_db1, 0
  %ulo_10_del1 = select i1 %ulo_10_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_10_bs1  = fmul float %ulo_10_dl, %ulo_10_del1
  %ulo_10_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_10_gh0, float %ulo_10_dl, float %ulo_10_bs0)
  %ulo_10_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_10_gh1, float %ulo_10_dl, float %ulo_10_bs1)
  %wbu_lo_10  = shufflevector <8 x half> %ulo_10_w0, <8 x half> %ulo_10_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_10, <16 x half> %wbg_lo_10, <8 x float> %ga0_lo_9)
  %ua0_lo_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_10, <16 x half> %wbu_lo_10, <8 x float> %ua0_lo_9)
  %px0_lo_11 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 176
  %xa0_lo_11 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_11)
  %glo_11_qw   = extractelement <4 x i32> %glo_qs_v1, i32 1
  %glo_11_q32  = lshr i32 %glo_11_qw, 16
  %glo_11_qhw  = extractelement <4 x i32> %glo_qh_v, i32 2
  %glo_11_qhr  = lshr i32 %glo_11_qhw, 24
  %glo_11_qh32 = and i32 %glo_11_qhr, 255
  %glo_11_qs0  = and i32 %glo_11_q32, 255
  %glo_11_qh0s = shl i32 %glo_11_qh32, 8
  %glo_11_qh0m = and i32 %glo_11_qh0s, 1792
  %glo_11_gi0  = or i32 %glo_11_qs0, %glo_11_qh0m
  %glo_11_gi0_64 = zext i32 %glo_11_gi0 to i64
  %glo_11_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_11_gi0_64
  %glo_11_gr0  = load <4 x i32>, ptr addrspace(3) %glo_11_pg0, align 16
  %glo_11_gh0  = bitcast <4 x i32> %glo_11_gr0 to <8 x half>
  %glo_11_qs1  = lshr i32 %glo_11_q32, 8
  %glo_11_qh1s = shl i32 %glo_11_qh32, 4
  %glo_11_qh1m = and i32 %glo_11_qh1s, 1792
  %glo_11_gi1  = or i32 %glo_11_qs1, %glo_11_qh1m
  %glo_11_gi1_64 = zext i32 %glo_11_gi1 to i64
  %glo_11_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_11_gi1_64
  %glo_11_gr1  = load <4 x i32>, ptr addrspace(3) %glo_11_pg1, align 16
  %glo_11_gh1  = bitcast <4 x i32> %glo_11_gr1 to <8 x half>
  %glo_11_scr  = lshr i32 %glo_schi, 9
  %glo_11_sc3  = and i32 %glo_11_scr, 7
  %glo_11_sc2  = shl i32 %glo_11_sc3, 1
  %glo_11_sco  = or i32 %glo_11_sc2, 1
  %glo_11_scf  = uitofp i32 %glo_11_sco to float
  %glo_11_dl   = fmul float %glo_d, %glo_11_scf
  %glo_11_db0  = and i32 %glo_11_qh32, 8
  %glo_11_dn0  = icmp ne i32 %glo_11_db0, 0
  %glo_11_del0 = select i1 %glo_11_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_11_bs0  = fmul float %glo_11_dl, %glo_11_del0
  %glo_11_db1  = and i32 %glo_11_qh32, 128
  %glo_11_dn1  = icmp ne i32 %glo_11_db1, 0
  %glo_11_del1 = select i1 %glo_11_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_11_bs1  = fmul float %glo_11_dl, %glo_11_del1
  %glo_11_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_11_gh0, float %glo_11_dl, float %glo_11_bs0)
  %glo_11_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_11_gh1, float %glo_11_dl, float %glo_11_bs1)
  %wbg_lo_11  = shufflevector <8 x half> %glo_11_w0, <8 x half> %glo_11_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_11_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 1
  %ulo_11_q32  = lshr i32 %ulo_11_qw, 16
  %ulo_11_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 2
  %ulo_11_qhr  = lshr i32 %ulo_11_qhw, 24
  %ulo_11_qh32 = and i32 %ulo_11_qhr, 255
  %ulo_11_qs0  = and i32 %ulo_11_q32, 255
  %ulo_11_qh0s = shl i32 %ulo_11_qh32, 8
  %ulo_11_qh0m = and i32 %ulo_11_qh0s, 1792
  %ulo_11_gi0  = or i32 %ulo_11_qs0, %ulo_11_qh0m
  %ulo_11_gi0_64 = zext i32 %ulo_11_gi0 to i64
  %ulo_11_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_11_gi0_64
  %ulo_11_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_11_pg0, align 16
  %ulo_11_gh0  = bitcast <4 x i32> %ulo_11_gr0 to <8 x half>
  %ulo_11_qs1  = lshr i32 %ulo_11_q32, 8
  %ulo_11_qh1s = shl i32 %ulo_11_qh32, 4
  %ulo_11_qh1m = and i32 %ulo_11_qh1s, 1792
  %ulo_11_gi1  = or i32 %ulo_11_qs1, %ulo_11_qh1m
  %ulo_11_gi1_64 = zext i32 %ulo_11_gi1 to i64
  %ulo_11_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_11_gi1_64
  %ulo_11_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_11_pg1, align 16
  %ulo_11_gh1  = bitcast <4 x i32> %ulo_11_gr1 to <8 x half>
  %ulo_11_scr  = lshr i32 %ulo_schi, 9
  %ulo_11_sc3  = and i32 %ulo_11_scr, 7
  %ulo_11_sc2  = shl i32 %ulo_11_sc3, 1
  %ulo_11_sco  = or i32 %ulo_11_sc2, 1
  %ulo_11_scf  = uitofp i32 %ulo_11_sco to float
  %ulo_11_dl   = fmul float %ulo_d, %ulo_11_scf
  %ulo_11_db0  = and i32 %ulo_11_qh32, 8
  %ulo_11_dn0  = icmp ne i32 %ulo_11_db0, 0
  %ulo_11_del0 = select i1 %ulo_11_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_11_bs0  = fmul float %ulo_11_dl, %ulo_11_del0
  %ulo_11_db1  = and i32 %ulo_11_qh32, 128
  %ulo_11_dn1  = icmp ne i32 %ulo_11_db1, 0
  %ulo_11_del1 = select i1 %ulo_11_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_11_bs1  = fmul float %ulo_11_dl, %ulo_11_del1
  %ulo_11_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_11_gh0, float %ulo_11_dl, float %ulo_11_bs0)
  %ulo_11_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_11_gh1, float %ulo_11_dl, float %ulo_11_bs1)
  %wbu_lo_11  = shufflevector <8 x half> %ulo_11_w0, <8 x half> %ulo_11_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_11, <16 x half> %wbg_lo_11, <8 x float> %ga0_lo_10)
  %ua0_lo_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_11, <16 x half> %wbu_lo_11, <8 x float> %ua0_lo_10)
  %px0_lo_12 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 192
  %xa0_lo_12 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_12)
  %glo_12_qw   = extractelement <4 x i32> %glo_qs_v1, i32 2
  %glo_12_q32  = and i32 %glo_12_qw, 65535
  %glo_12_qhw  = extractelement <4 x i32> %glo_qh_v, i32 3
  %glo_12_qh32 = and i32 %glo_12_qhw, 255
  %glo_12_qs0  = and i32 %glo_12_q32, 255
  %glo_12_qh0s = shl i32 %glo_12_qh32, 8
  %glo_12_qh0m = and i32 %glo_12_qh0s, 1792
  %glo_12_gi0  = or i32 %glo_12_qs0, %glo_12_qh0m
  %glo_12_gi0_64 = zext i32 %glo_12_gi0 to i64
  %glo_12_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_12_gi0_64
  %glo_12_gr0  = load <4 x i32>, ptr addrspace(3) %glo_12_pg0, align 16
  %glo_12_gh0  = bitcast <4 x i32> %glo_12_gr0 to <8 x half>
  %glo_12_qs1  = lshr i32 %glo_12_q32, 8
  %glo_12_qh1s = shl i32 %glo_12_qh32, 4
  %glo_12_qh1m = and i32 %glo_12_qh1s, 1792
  %glo_12_gi1  = or i32 %glo_12_qs1, %glo_12_qh1m
  %glo_12_gi1_64 = zext i32 %glo_12_gi1 to i64
  %glo_12_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_12_gi1_64
  %glo_12_gr1  = load <4 x i32>, ptr addrspace(3) %glo_12_pg1, align 16
  %glo_12_gh1  = bitcast <4 x i32> %glo_12_gr1 to <8 x half>
  %glo_12_scr  = lshr i32 %glo_schi, 16
  %glo_12_sc3  = and i32 %glo_12_scr, 7
  %glo_12_sc2  = shl i32 %glo_12_sc3, 1
  %glo_12_sco  = or i32 %glo_12_sc2, 1
  %glo_12_scf  = uitofp i32 %glo_12_sco to float
  %glo_12_dl   = fmul float %glo_d, %glo_12_scf
  %glo_12_db0  = and i32 %glo_12_qh32, 8
  %glo_12_dn0  = icmp ne i32 %glo_12_db0, 0
  %glo_12_del0 = select i1 %glo_12_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_12_bs0  = fmul float %glo_12_dl, %glo_12_del0
  %glo_12_db1  = and i32 %glo_12_qh32, 128
  %glo_12_dn1  = icmp ne i32 %glo_12_db1, 0
  %glo_12_del1 = select i1 %glo_12_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_12_bs1  = fmul float %glo_12_dl, %glo_12_del1
  %glo_12_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_12_gh0, float %glo_12_dl, float %glo_12_bs0)
  %glo_12_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_12_gh1, float %glo_12_dl, float %glo_12_bs1)
  %wbg_lo_12  = shufflevector <8 x half> %glo_12_w0, <8 x half> %glo_12_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_12_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 2
  %ulo_12_q32  = and i32 %ulo_12_qw, 65535
  %ulo_12_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 3
  %ulo_12_qh32 = and i32 %ulo_12_qhw, 255
  %ulo_12_qs0  = and i32 %ulo_12_q32, 255
  %ulo_12_qh0s = shl i32 %ulo_12_qh32, 8
  %ulo_12_qh0m = and i32 %ulo_12_qh0s, 1792
  %ulo_12_gi0  = or i32 %ulo_12_qs0, %ulo_12_qh0m
  %ulo_12_gi0_64 = zext i32 %ulo_12_gi0 to i64
  %ulo_12_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_12_gi0_64
  %ulo_12_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_12_pg0, align 16
  %ulo_12_gh0  = bitcast <4 x i32> %ulo_12_gr0 to <8 x half>
  %ulo_12_qs1  = lshr i32 %ulo_12_q32, 8
  %ulo_12_qh1s = shl i32 %ulo_12_qh32, 4
  %ulo_12_qh1m = and i32 %ulo_12_qh1s, 1792
  %ulo_12_gi1  = or i32 %ulo_12_qs1, %ulo_12_qh1m
  %ulo_12_gi1_64 = zext i32 %ulo_12_gi1 to i64
  %ulo_12_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_12_gi1_64
  %ulo_12_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_12_pg1, align 16
  %ulo_12_gh1  = bitcast <4 x i32> %ulo_12_gr1 to <8 x half>
  %ulo_12_scr  = lshr i32 %ulo_schi, 16
  %ulo_12_sc3  = and i32 %ulo_12_scr, 7
  %ulo_12_sc2  = shl i32 %ulo_12_sc3, 1
  %ulo_12_sco  = or i32 %ulo_12_sc2, 1
  %ulo_12_scf  = uitofp i32 %ulo_12_sco to float
  %ulo_12_dl   = fmul float %ulo_d, %ulo_12_scf
  %ulo_12_db0  = and i32 %ulo_12_qh32, 8
  %ulo_12_dn0  = icmp ne i32 %ulo_12_db0, 0
  %ulo_12_del0 = select i1 %ulo_12_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_12_bs0  = fmul float %ulo_12_dl, %ulo_12_del0
  %ulo_12_db1  = and i32 %ulo_12_qh32, 128
  %ulo_12_dn1  = icmp ne i32 %ulo_12_db1, 0
  %ulo_12_del1 = select i1 %ulo_12_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_12_bs1  = fmul float %ulo_12_dl, %ulo_12_del1
  %ulo_12_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_12_gh0, float %ulo_12_dl, float %ulo_12_bs0)
  %ulo_12_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_12_gh1, float %ulo_12_dl, float %ulo_12_bs1)
  %wbu_lo_12  = shufflevector <8 x half> %ulo_12_w0, <8 x half> %ulo_12_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_12, <16 x half> %wbg_lo_12, <8 x float> %ga0_lo_11)
  %ua0_lo_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_12, <16 x half> %wbu_lo_12, <8 x float> %ua0_lo_11)
  %px0_lo_13 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 208
  %xa0_lo_13 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_13)
  %glo_13_qw   = extractelement <4 x i32> %glo_qs_v1, i32 2
  %glo_13_q32  = lshr i32 %glo_13_qw, 16
  %glo_13_qhw  = extractelement <4 x i32> %glo_qh_v, i32 3
  %glo_13_qhr  = lshr i32 %glo_13_qhw, 8
  %glo_13_qh32 = and i32 %glo_13_qhr, 255
  %glo_13_qs0  = and i32 %glo_13_q32, 255
  %glo_13_qh0s = shl i32 %glo_13_qh32, 8
  %glo_13_qh0m = and i32 %glo_13_qh0s, 1792
  %glo_13_gi0  = or i32 %glo_13_qs0, %glo_13_qh0m
  %glo_13_gi0_64 = zext i32 %glo_13_gi0 to i64
  %glo_13_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_13_gi0_64
  %glo_13_gr0  = load <4 x i32>, ptr addrspace(3) %glo_13_pg0, align 16
  %glo_13_gh0  = bitcast <4 x i32> %glo_13_gr0 to <8 x half>
  %glo_13_qs1  = lshr i32 %glo_13_q32, 8
  %glo_13_qh1s = shl i32 %glo_13_qh32, 4
  %glo_13_qh1m = and i32 %glo_13_qh1s, 1792
  %glo_13_gi1  = or i32 %glo_13_qs1, %glo_13_qh1m
  %glo_13_gi1_64 = zext i32 %glo_13_gi1 to i64
  %glo_13_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_13_gi1_64
  %glo_13_gr1  = load <4 x i32>, ptr addrspace(3) %glo_13_pg1, align 16
  %glo_13_gh1  = bitcast <4 x i32> %glo_13_gr1 to <8 x half>
  %glo_13_scr  = lshr i32 %glo_schi, 19
  %glo_13_sc3  = and i32 %glo_13_scr, 7
  %glo_13_sc2  = shl i32 %glo_13_sc3, 1
  %glo_13_sco  = or i32 %glo_13_sc2, 1
  %glo_13_scf  = uitofp i32 %glo_13_sco to float
  %glo_13_dl   = fmul float %glo_d, %glo_13_scf
  %glo_13_db0  = and i32 %glo_13_qh32, 8
  %glo_13_dn0  = icmp ne i32 %glo_13_db0, 0
  %glo_13_del0 = select i1 %glo_13_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_13_bs0  = fmul float %glo_13_dl, %glo_13_del0
  %glo_13_db1  = and i32 %glo_13_qh32, 128
  %glo_13_dn1  = icmp ne i32 %glo_13_db1, 0
  %glo_13_del1 = select i1 %glo_13_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_13_bs1  = fmul float %glo_13_dl, %glo_13_del1
  %glo_13_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_13_gh0, float %glo_13_dl, float %glo_13_bs0)
  %glo_13_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_13_gh1, float %glo_13_dl, float %glo_13_bs1)
  %wbg_lo_13  = shufflevector <8 x half> %glo_13_w0, <8 x half> %glo_13_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_13_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 2
  %ulo_13_q32  = lshr i32 %ulo_13_qw, 16
  %ulo_13_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 3
  %ulo_13_qhr  = lshr i32 %ulo_13_qhw, 8
  %ulo_13_qh32 = and i32 %ulo_13_qhr, 255
  %ulo_13_qs0  = and i32 %ulo_13_q32, 255
  %ulo_13_qh0s = shl i32 %ulo_13_qh32, 8
  %ulo_13_qh0m = and i32 %ulo_13_qh0s, 1792
  %ulo_13_gi0  = or i32 %ulo_13_qs0, %ulo_13_qh0m
  %ulo_13_gi0_64 = zext i32 %ulo_13_gi0 to i64
  %ulo_13_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_13_gi0_64
  %ulo_13_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_13_pg0, align 16
  %ulo_13_gh0  = bitcast <4 x i32> %ulo_13_gr0 to <8 x half>
  %ulo_13_qs1  = lshr i32 %ulo_13_q32, 8
  %ulo_13_qh1s = shl i32 %ulo_13_qh32, 4
  %ulo_13_qh1m = and i32 %ulo_13_qh1s, 1792
  %ulo_13_gi1  = or i32 %ulo_13_qs1, %ulo_13_qh1m
  %ulo_13_gi1_64 = zext i32 %ulo_13_gi1 to i64
  %ulo_13_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_13_gi1_64
  %ulo_13_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_13_pg1, align 16
  %ulo_13_gh1  = bitcast <4 x i32> %ulo_13_gr1 to <8 x half>
  %ulo_13_scr  = lshr i32 %ulo_schi, 19
  %ulo_13_sc3  = and i32 %ulo_13_scr, 7
  %ulo_13_sc2  = shl i32 %ulo_13_sc3, 1
  %ulo_13_sco  = or i32 %ulo_13_sc2, 1
  %ulo_13_scf  = uitofp i32 %ulo_13_sco to float
  %ulo_13_dl   = fmul float %ulo_d, %ulo_13_scf
  %ulo_13_db0  = and i32 %ulo_13_qh32, 8
  %ulo_13_dn0  = icmp ne i32 %ulo_13_db0, 0
  %ulo_13_del0 = select i1 %ulo_13_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_13_bs0  = fmul float %ulo_13_dl, %ulo_13_del0
  %ulo_13_db1  = and i32 %ulo_13_qh32, 128
  %ulo_13_dn1  = icmp ne i32 %ulo_13_db1, 0
  %ulo_13_del1 = select i1 %ulo_13_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_13_bs1  = fmul float %ulo_13_dl, %ulo_13_del1
  %ulo_13_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_13_gh0, float %ulo_13_dl, float %ulo_13_bs0)
  %ulo_13_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_13_gh1, float %ulo_13_dl, float %ulo_13_bs1)
  %wbu_lo_13  = shufflevector <8 x half> %ulo_13_w0, <8 x half> %ulo_13_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_13, <16 x half> %wbg_lo_13, <8 x float> %ga0_lo_12)
  %ua0_lo_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_13, <16 x half> %wbu_lo_13, <8 x float> %ua0_lo_12)
  %px0_lo_14 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 224
  %xa0_lo_14 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_14)
  %glo_14_qw   = extractelement <4 x i32> %glo_qs_v1, i32 3
  %glo_14_q32  = and i32 %glo_14_qw, 65535
  %glo_14_qhw  = extractelement <4 x i32> %glo_qh_v, i32 3
  %glo_14_qhr  = lshr i32 %glo_14_qhw, 16
  %glo_14_qh32 = and i32 %glo_14_qhr, 255
  %glo_14_qs0  = and i32 %glo_14_q32, 255
  %glo_14_qh0s = shl i32 %glo_14_qh32, 8
  %glo_14_qh0m = and i32 %glo_14_qh0s, 1792
  %glo_14_gi0  = or i32 %glo_14_qs0, %glo_14_qh0m
  %glo_14_gi0_64 = zext i32 %glo_14_gi0 to i64
  %glo_14_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_14_gi0_64
  %glo_14_gr0  = load <4 x i32>, ptr addrspace(3) %glo_14_pg0, align 16
  %glo_14_gh0  = bitcast <4 x i32> %glo_14_gr0 to <8 x half>
  %glo_14_qs1  = lshr i32 %glo_14_q32, 8
  %glo_14_qh1s = shl i32 %glo_14_qh32, 4
  %glo_14_qh1m = and i32 %glo_14_qh1s, 1792
  %glo_14_gi1  = or i32 %glo_14_qs1, %glo_14_qh1m
  %glo_14_gi1_64 = zext i32 %glo_14_gi1 to i64
  %glo_14_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_14_gi1_64
  %glo_14_gr1  = load <4 x i32>, ptr addrspace(3) %glo_14_pg1, align 16
  %glo_14_gh1  = bitcast <4 x i32> %glo_14_gr1 to <8 x half>
  %glo_14_scr  = lshr i32 %glo_schi, 22
  %glo_14_sc3  = and i32 %glo_14_scr, 7
  %glo_14_sc2  = shl i32 %glo_14_sc3, 1
  %glo_14_sco  = or i32 %glo_14_sc2, 1
  %glo_14_scf  = uitofp i32 %glo_14_sco to float
  %glo_14_dl   = fmul float %glo_d, %glo_14_scf
  %glo_14_db0  = and i32 %glo_14_qh32, 8
  %glo_14_dn0  = icmp ne i32 %glo_14_db0, 0
  %glo_14_del0 = select i1 %glo_14_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_14_bs0  = fmul float %glo_14_dl, %glo_14_del0
  %glo_14_db1  = and i32 %glo_14_qh32, 128
  %glo_14_dn1  = icmp ne i32 %glo_14_db1, 0
  %glo_14_del1 = select i1 %glo_14_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_14_bs1  = fmul float %glo_14_dl, %glo_14_del1
  %glo_14_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_14_gh0, float %glo_14_dl, float %glo_14_bs0)
  %glo_14_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_14_gh1, float %glo_14_dl, float %glo_14_bs1)
  %wbg_lo_14  = shufflevector <8 x half> %glo_14_w0, <8 x half> %glo_14_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_14_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 3
  %ulo_14_q32  = and i32 %ulo_14_qw, 65535
  %ulo_14_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 3
  %ulo_14_qhr  = lshr i32 %ulo_14_qhw, 16
  %ulo_14_qh32 = and i32 %ulo_14_qhr, 255
  %ulo_14_qs0  = and i32 %ulo_14_q32, 255
  %ulo_14_qh0s = shl i32 %ulo_14_qh32, 8
  %ulo_14_qh0m = and i32 %ulo_14_qh0s, 1792
  %ulo_14_gi0  = or i32 %ulo_14_qs0, %ulo_14_qh0m
  %ulo_14_gi0_64 = zext i32 %ulo_14_gi0 to i64
  %ulo_14_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_14_gi0_64
  %ulo_14_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_14_pg0, align 16
  %ulo_14_gh0  = bitcast <4 x i32> %ulo_14_gr0 to <8 x half>
  %ulo_14_qs1  = lshr i32 %ulo_14_q32, 8
  %ulo_14_qh1s = shl i32 %ulo_14_qh32, 4
  %ulo_14_qh1m = and i32 %ulo_14_qh1s, 1792
  %ulo_14_gi1  = or i32 %ulo_14_qs1, %ulo_14_qh1m
  %ulo_14_gi1_64 = zext i32 %ulo_14_gi1 to i64
  %ulo_14_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_14_gi1_64
  %ulo_14_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_14_pg1, align 16
  %ulo_14_gh1  = bitcast <4 x i32> %ulo_14_gr1 to <8 x half>
  %ulo_14_scr  = lshr i32 %ulo_schi, 22
  %ulo_14_sc3  = and i32 %ulo_14_scr, 7
  %ulo_14_sc2  = shl i32 %ulo_14_sc3, 1
  %ulo_14_sco  = or i32 %ulo_14_sc2, 1
  %ulo_14_scf  = uitofp i32 %ulo_14_sco to float
  %ulo_14_dl   = fmul float %ulo_d, %ulo_14_scf
  %ulo_14_db0  = and i32 %ulo_14_qh32, 8
  %ulo_14_dn0  = icmp ne i32 %ulo_14_db0, 0
  %ulo_14_del0 = select i1 %ulo_14_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_14_bs0  = fmul float %ulo_14_dl, %ulo_14_del0
  %ulo_14_db1  = and i32 %ulo_14_qh32, 128
  %ulo_14_dn1  = icmp ne i32 %ulo_14_db1, 0
  %ulo_14_del1 = select i1 %ulo_14_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_14_bs1  = fmul float %ulo_14_dl, %ulo_14_del1
  %ulo_14_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_14_gh0, float %ulo_14_dl, float %ulo_14_bs0)
  %ulo_14_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_14_gh1, float %ulo_14_dl, float %ulo_14_bs1)
  %wbu_lo_14  = shufflevector <8 x half> %ulo_14_w0, <8 x half> %ulo_14_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_14, <16 x half> %wbg_lo_14, <8 x float> %ga0_lo_13)
  %ua0_lo_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_14, <16 x half> %wbu_lo_14, <8 x float> %ua0_lo_13)
  %px0_lo_15 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 240
  %xa0_lo_15 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_15)
  %glo_15_qw   = extractelement <4 x i32> %glo_qs_v1, i32 3
  %glo_15_q32  = lshr i32 %glo_15_qw, 16
  %glo_15_qhw  = extractelement <4 x i32> %glo_qh_v, i32 3
  %glo_15_qhr  = lshr i32 %glo_15_qhw, 24
  %glo_15_qh32 = and i32 %glo_15_qhr, 255
  %glo_15_qs0  = and i32 %glo_15_q32, 255
  %glo_15_qh0s = shl i32 %glo_15_qh32, 8
  %glo_15_qh0m = and i32 %glo_15_qh0s, 1792
  %glo_15_gi0  = or i32 %glo_15_qs0, %glo_15_qh0m
  %glo_15_gi0_64 = zext i32 %glo_15_gi0 to i64
  %glo_15_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_15_gi0_64
  %glo_15_gr0  = load <4 x i32>, ptr addrspace(3) %glo_15_pg0, align 16
  %glo_15_gh0  = bitcast <4 x i32> %glo_15_gr0 to <8 x half>
  %glo_15_qs1  = lshr i32 %glo_15_q32, 8
  %glo_15_qh1s = shl i32 %glo_15_qh32, 4
  %glo_15_qh1m = and i32 %glo_15_qh1s, 1792
  %glo_15_gi1  = or i32 %glo_15_qs1, %glo_15_qh1m
  %glo_15_gi1_64 = zext i32 %glo_15_gi1 to i64
  %glo_15_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %glo_15_gi1_64
  %glo_15_gr1  = load <4 x i32>, ptr addrspace(3) %glo_15_pg1, align 16
  %glo_15_gh1  = bitcast <4 x i32> %glo_15_gr1 to <8 x half>
  %glo_15_scr  = lshr i32 %glo_schi, 25
  %glo_15_sc3  = and i32 %glo_15_scr, 7
  %glo_15_sc2  = shl i32 %glo_15_sc3, 1
  %glo_15_sco  = or i32 %glo_15_sc2, 1
  %glo_15_scf  = uitofp i32 %glo_15_sco to float
  %glo_15_dl   = fmul float %glo_d, %glo_15_scf
  %glo_15_db0  = and i32 %glo_15_qh32, 8
  %glo_15_dn0  = icmp ne i32 %glo_15_db0, 0
  %glo_15_del0 = select i1 %glo_15_dn0, float -1.250000e-01, float 1.250000e-01
  %glo_15_bs0  = fmul float %glo_15_dl, %glo_15_del0
  %glo_15_db1  = and i32 %glo_15_qh32, 128
  %glo_15_dn1  = icmp ne i32 %glo_15_db1, 0
  %glo_15_del1 = select i1 %glo_15_dn1, float -1.250000e-01, float 1.250000e-01
  %glo_15_bs1  = fmul float %glo_15_dl, %glo_15_del1
  %glo_15_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_15_gh0, float %glo_15_dl, float %glo_15_bs0)
  %glo_15_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %glo_15_gh1, float %glo_15_dl, float %glo_15_bs1)
  %wbg_lo_15  = shufflevector <8 x half> %glo_15_w0, <8 x half> %glo_15_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_15_qw   = extractelement <4 x i32> %ulo_qs_v1, i32 3
  %ulo_15_q32  = lshr i32 %ulo_15_qw, 16
  %ulo_15_qhw  = extractelement <4 x i32> %ulo_qh_v, i32 3
  %ulo_15_qhr  = lshr i32 %ulo_15_qhw, 24
  %ulo_15_qh32 = and i32 %ulo_15_qhr, 255
  %ulo_15_qs0  = and i32 %ulo_15_q32, 255
  %ulo_15_qh0s = shl i32 %ulo_15_qh32, 8
  %ulo_15_qh0m = and i32 %ulo_15_qh0s, 1792
  %ulo_15_gi0  = or i32 %ulo_15_qs0, %ulo_15_qh0m
  %ulo_15_gi0_64 = zext i32 %ulo_15_gi0 to i64
  %ulo_15_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_15_gi0_64
  %ulo_15_gr0  = load <4 x i32>, ptr addrspace(3) %ulo_15_pg0, align 16
  %ulo_15_gh0  = bitcast <4 x i32> %ulo_15_gr0 to <8 x half>
  %ulo_15_qs1  = lshr i32 %ulo_15_q32, 8
  %ulo_15_qh1s = shl i32 %ulo_15_qh32, 4
  %ulo_15_qh1m = and i32 %ulo_15_qh1s, 1792
  %ulo_15_gi1  = or i32 %ulo_15_qs1, %ulo_15_qh1m
  %ulo_15_gi1_64 = zext i32 %ulo_15_gi1 to i64
  %ulo_15_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq1_lds, i64 0, i64 %ulo_15_gi1_64
  %ulo_15_gr1  = load <4 x i32>, ptr addrspace(3) %ulo_15_pg1, align 16
  %ulo_15_gh1  = bitcast <4 x i32> %ulo_15_gr1 to <8 x half>
  %ulo_15_scr  = lshr i32 %ulo_schi, 25
  %ulo_15_sc3  = and i32 %ulo_15_scr, 7
  %ulo_15_sc2  = shl i32 %ulo_15_sc3, 1
  %ulo_15_sco  = or i32 %ulo_15_sc2, 1
  %ulo_15_scf  = uitofp i32 %ulo_15_sco to float
  %ulo_15_dl   = fmul float %ulo_d, %ulo_15_scf
  %ulo_15_db0  = and i32 %ulo_15_qh32, 8
  %ulo_15_dn0  = icmp ne i32 %ulo_15_db0, 0
  %ulo_15_del0 = select i1 %ulo_15_dn0, float -1.250000e-01, float 1.250000e-01
  %ulo_15_bs0  = fmul float %ulo_15_dl, %ulo_15_del0
  %ulo_15_db1  = and i32 %ulo_15_qh32, 128
  %ulo_15_dn1  = icmp ne i32 %ulo_15_db1, 0
  %ulo_15_del1 = select i1 %ulo_15_dn1, float -1.250000e-01, float 1.250000e-01
  %ulo_15_bs1  = fmul float %ulo_15_dl, %ulo_15_del1
  %ulo_15_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_15_gh0, float %ulo_15_dl, float %ulo_15_bs0)
  %ulo_15_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %ulo_15_gh1, float %ulo_15_dl, float %ulo_15_bs1)
  %wbu_lo_15  = shufflevector <8 x half> %ulo_15_w0, <8 x half> %ulo_15_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ga0_lo_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_15, <16 x half> %wbg_lo_15, <8 x float> %ga0_lo_14)
  %ua0_lo_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_15, <16 x half> %wbu_lo_15, <8 x float> %ua0_lo_14)
  br label %bloop_lo_end
bloop_lo_end:
  %ga0_lo_e = bitcast <8 x float> %ga0_lo_15 to <8 x float>
  %ua0_lo_e = bitcast <8 x float> %ua0_lo_15 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  %mo_lo   = icmp ult i32 %bi_lo_n, %nb
  br i1 %mo_lo, label %bloop_lo, label %epilogue

epilogue:
  %ga0_out = phi <8 x float> [ %ga0_hi_e, %bloop_hi_end ], [ %ga0_lo_e, %bloop_lo_end ]
  %ua0_out = phi <8 x float> [ %ua0_hi_e, %bloop_hi_end ], [ %ua0_lo_e, %bloop_lo_end ]
  %ga1_out = phi <8 x float> [ %ga1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  %ua1_out = phi <8 x float> [ %ua1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  br i1 %row_ok, label %do_st0, label %exit
do_st0:
  %b0_0  = add i32 %half, 0
  %ok0_0 = icmp ult i32 %b0_0, %B
  br i1 %ok0_0, label %st0_0, label %sn0_0
st0_0:
  %gv0_0 = extractelement <8 x float> %ga0_out, i32 0
  %uv0_0 = extractelement <8 x float> %ua0_out, i32 0
  %mv0_0 = call half @w8c_swiglu_clamp_f16(float %gv0_0, float %uv0_0, float %clamp_lim)
  %bi0_0 = zext i32 %b0_0 to i64
  %yo0_0 = mul i64 %bi0_0, %M64
  %yi0_0 = add i64 %yo0_0, %row64
  %py0_0 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_0
  store half %mv0_0, ptr addrspace(1) %py0_0, align 2
  br label %sn0_0
sn0_0:
  %b0_1  = add i32 %half, 2
  %ok0_1 = icmp ult i32 %b0_1, %B
  br i1 %ok0_1, label %st0_1, label %sn0_1
st0_1:
  %gv0_1 = extractelement <8 x float> %ga0_out, i32 1
  %uv0_1 = extractelement <8 x float> %ua0_out, i32 1
  %mv0_1 = call half @w8c_swiglu_clamp_f16(float %gv0_1, float %uv0_1, float %clamp_lim)
  %bi0_1 = zext i32 %b0_1 to i64
  %yo0_1 = mul i64 %bi0_1, %M64
  %yi0_1 = add i64 %yo0_1, %row64
  %py0_1 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_1
  store half %mv0_1, ptr addrspace(1) %py0_1, align 2
  br label %sn0_1
sn0_1:
  %b0_2  = add i32 %half, 4
  %ok0_2 = icmp ult i32 %b0_2, %B
  br i1 %ok0_2, label %st0_2, label %sn0_2
st0_2:
  %gv0_2 = extractelement <8 x float> %ga0_out, i32 2
  %uv0_2 = extractelement <8 x float> %ua0_out, i32 2
  %mv0_2 = call half @w8c_swiglu_clamp_f16(float %gv0_2, float %uv0_2, float %clamp_lim)
  %bi0_2 = zext i32 %b0_2 to i64
  %yo0_2 = mul i64 %bi0_2, %M64
  %yi0_2 = add i64 %yo0_2, %row64
  %py0_2 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_2
  store half %mv0_2, ptr addrspace(1) %py0_2, align 2
  br label %sn0_2
sn0_2:
  %b0_3  = add i32 %half, 6
  %ok0_3 = icmp ult i32 %b0_3, %B
  br i1 %ok0_3, label %st0_3, label %sn0_3
st0_3:
  %gv0_3 = extractelement <8 x float> %ga0_out, i32 3
  %uv0_3 = extractelement <8 x float> %ua0_out, i32 3
  %mv0_3 = call half @w8c_swiglu_clamp_f16(float %gv0_3, float %uv0_3, float %clamp_lim)
  %bi0_3 = zext i32 %b0_3 to i64
  %yo0_3 = mul i64 %bi0_3, %M64
  %yi0_3 = add i64 %yo0_3, %row64
  %py0_3 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_3
  store half %mv0_3, ptr addrspace(1) %py0_3, align 2
  br label %sn0_3
sn0_3:
  %b0_4  = add i32 %half, 8
  %ok0_4 = icmp ult i32 %b0_4, %B
  br i1 %ok0_4, label %st0_4, label %sn0_4
st0_4:
  %gv0_4 = extractelement <8 x float> %ga0_out, i32 4
  %uv0_4 = extractelement <8 x float> %ua0_out, i32 4
  %mv0_4 = call half @w8c_swiglu_clamp_f16(float %gv0_4, float %uv0_4, float %clamp_lim)
  %bi0_4 = zext i32 %b0_4 to i64
  %yo0_4 = mul i64 %bi0_4, %M64
  %yi0_4 = add i64 %yo0_4, %row64
  %py0_4 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_4
  store half %mv0_4, ptr addrspace(1) %py0_4, align 2
  br label %sn0_4
sn0_4:
  %b0_5  = add i32 %half, 10
  %ok0_5 = icmp ult i32 %b0_5, %B
  br i1 %ok0_5, label %st0_5, label %sn0_5
st0_5:
  %gv0_5 = extractelement <8 x float> %ga0_out, i32 5
  %uv0_5 = extractelement <8 x float> %ua0_out, i32 5
  %mv0_5 = call half @w8c_swiglu_clamp_f16(float %gv0_5, float %uv0_5, float %clamp_lim)
  %bi0_5 = zext i32 %b0_5 to i64
  %yo0_5 = mul i64 %bi0_5, %M64
  %yi0_5 = add i64 %yo0_5, %row64
  %py0_5 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_5
  store half %mv0_5, ptr addrspace(1) %py0_5, align 2
  br label %sn0_5
sn0_5:
  %b0_6  = add i32 %half, 12
  %ok0_6 = icmp ult i32 %b0_6, %B
  br i1 %ok0_6, label %st0_6, label %sn0_6
st0_6:
  %gv0_6 = extractelement <8 x float> %ga0_out, i32 6
  %uv0_6 = extractelement <8 x float> %ua0_out, i32 6
  %mv0_6 = call half @w8c_swiglu_clamp_f16(float %gv0_6, float %uv0_6, float %clamp_lim)
  %bi0_6 = zext i32 %b0_6 to i64
  %yo0_6 = mul i64 %bi0_6, %M64
  %yi0_6 = add i64 %yo0_6, %row64
  %py0_6 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_6
  store half %mv0_6, ptr addrspace(1) %py0_6, align 2
  br label %sn0_6
sn0_6:
  %b0_7  = add i32 %half, 14
  %ok0_7 = icmp ult i32 %b0_7, %B
  br i1 %ok0_7, label %st0_7, label %sn0_7
st0_7:
  %gv0_7 = extractelement <8 x float> %ga0_out, i32 7
  %uv0_7 = extractelement <8 x float> %ua0_out, i32 7
  %mv0_7 = call half @w8c_swiglu_clamp_f16(float %gv0_7, float %uv0_7, float %clamp_lim)
  %bi0_7 = zext i32 %b0_7 to i64
  %yo0_7 = mul i64 %bi0_7, %M64
  %yi0_7 = add i64 %yo0_7, %row64
  %py0_7 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_7
  store half %mv0_7, ptr addrspace(1) %py0_7, align 2
  br label %sn0_7
sn0_7:
  br i1 %has_hi, label %do_st1, label %exit
do_st1:
  %b1_0  = add i32 %half, 16
  %ok1_0 = icmp ult i32 %b1_0, %B
  br i1 %ok1_0, label %st1_0, label %sn1_0
st1_0:
  %gv1_0 = extractelement <8 x float> %ga1_out, i32 0
  %uv1_0 = extractelement <8 x float> %ua1_out, i32 0
  %mv1_0 = call half @w8c_swiglu_clamp_f16(float %gv1_0, float %uv1_0, float %clamp_lim)
  %bi1_0 = zext i32 %b1_0 to i64
  %yo1_0 = mul i64 %bi1_0, %M64
  %yi1_0 = add i64 %yo1_0, %row64
  %py1_0 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_0
  store half %mv1_0, ptr addrspace(1) %py1_0, align 2
  br label %sn1_0
sn1_0:
  %b1_1  = add i32 %half, 18
  %ok1_1 = icmp ult i32 %b1_1, %B
  br i1 %ok1_1, label %st1_1, label %sn1_1
st1_1:
  %gv1_1 = extractelement <8 x float> %ga1_out, i32 1
  %uv1_1 = extractelement <8 x float> %ua1_out, i32 1
  %mv1_1 = call half @w8c_swiglu_clamp_f16(float %gv1_1, float %uv1_1, float %clamp_lim)
  %bi1_1 = zext i32 %b1_1 to i64
  %yo1_1 = mul i64 %bi1_1, %M64
  %yi1_1 = add i64 %yo1_1, %row64
  %py1_1 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_1
  store half %mv1_1, ptr addrspace(1) %py1_1, align 2
  br label %sn1_1
sn1_1:
  %b1_2  = add i32 %half, 20
  %ok1_2 = icmp ult i32 %b1_2, %B
  br i1 %ok1_2, label %st1_2, label %sn1_2
st1_2:
  %gv1_2 = extractelement <8 x float> %ga1_out, i32 2
  %uv1_2 = extractelement <8 x float> %ua1_out, i32 2
  %mv1_2 = call half @w8c_swiglu_clamp_f16(float %gv1_2, float %uv1_2, float %clamp_lim)
  %bi1_2 = zext i32 %b1_2 to i64
  %yo1_2 = mul i64 %bi1_2, %M64
  %yi1_2 = add i64 %yo1_2, %row64
  %py1_2 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_2
  store half %mv1_2, ptr addrspace(1) %py1_2, align 2
  br label %sn1_2
sn1_2:
  %b1_3  = add i32 %half, 22
  %ok1_3 = icmp ult i32 %b1_3, %B
  br i1 %ok1_3, label %st1_3, label %sn1_3
st1_3:
  %gv1_3 = extractelement <8 x float> %ga1_out, i32 3
  %uv1_3 = extractelement <8 x float> %ua1_out, i32 3
  %mv1_3 = call half @w8c_swiglu_clamp_f16(float %gv1_3, float %uv1_3, float %clamp_lim)
  %bi1_3 = zext i32 %b1_3 to i64
  %yo1_3 = mul i64 %bi1_3, %M64
  %yi1_3 = add i64 %yo1_3, %row64
  %py1_3 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_3
  store half %mv1_3, ptr addrspace(1) %py1_3, align 2
  br label %sn1_3
sn1_3:
  %b1_4  = add i32 %half, 24
  %ok1_4 = icmp ult i32 %b1_4, %B
  br i1 %ok1_4, label %st1_4, label %sn1_4
st1_4:
  %gv1_4 = extractelement <8 x float> %ga1_out, i32 4
  %uv1_4 = extractelement <8 x float> %ua1_out, i32 4
  %mv1_4 = call half @w8c_swiglu_clamp_f16(float %gv1_4, float %uv1_4, float %clamp_lim)
  %bi1_4 = zext i32 %b1_4 to i64
  %yo1_4 = mul i64 %bi1_4, %M64
  %yi1_4 = add i64 %yo1_4, %row64
  %py1_4 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_4
  store half %mv1_4, ptr addrspace(1) %py1_4, align 2
  br label %sn1_4
sn1_4:
  %b1_5  = add i32 %half, 26
  %ok1_5 = icmp ult i32 %b1_5, %B
  br i1 %ok1_5, label %st1_5, label %sn1_5
st1_5:
  %gv1_5 = extractelement <8 x float> %ga1_out, i32 5
  %uv1_5 = extractelement <8 x float> %ua1_out, i32 5
  %mv1_5 = call half @w8c_swiglu_clamp_f16(float %gv1_5, float %uv1_5, float %clamp_lim)
  %bi1_5 = zext i32 %b1_5 to i64
  %yo1_5 = mul i64 %bi1_5, %M64
  %yi1_5 = add i64 %yo1_5, %row64
  %py1_5 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_5
  store half %mv1_5, ptr addrspace(1) %py1_5, align 2
  br label %sn1_5
sn1_5:
  %b1_6  = add i32 %half, 28
  %ok1_6 = icmp ult i32 %b1_6, %B
  br i1 %ok1_6, label %st1_6, label %sn1_6
st1_6:
  %gv1_6 = extractelement <8 x float> %ga1_out, i32 6
  %uv1_6 = extractelement <8 x float> %ua1_out, i32 6
  %mv1_6 = call half @w8c_swiglu_clamp_f16(float %gv1_6, float %uv1_6, float %clamp_lim)
  %bi1_6 = zext i32 %b1_6 to i64
  %yo1_6 = mul i64 %bi1_6, %M64
  %yi1_6 = add i64 %yo1_6, %row64
  %py1_6 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_6
  store half %mv1_6, ptr addrspace(1) %py1_6, align 2
  br label %sn1_6
sn1_6:
  %b1_7  = add i32 %half, 30
  %ok1_7 = icmp ult i32 %b1_7, %B
  br i1 %ok1_7, label %st1_7, label %sn1_7
st1_7:
  %gv1_7 = extractelement <8 x float> %ga1_out, i32 7
  %uv1_7 = extractelement <8 x float> %ua1_out, i32 7
  %mv1_7 = call half @w8c_swiglu_clamp_f16(float %gv1_7, float %uv1_7, float %clamp_lim)
  %bi1_7 = zext i32 %b1_7 to i64
  %yo1_7 = mul i64 %bi1_7, %M64
  %yi1_7 = add i64 %yo1_7, %row64
  %py1_7 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_7
  store half %mv1_7, ptr addrspace(1) %py1_7, align 2
  br label %sn1_7
sn1_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_moe_gu_swiglu_iq2xxs_wmma32_f16_w32 — LDS-LUT Vectorized Mega-MoE GU
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xxs_wmma32_f16_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, float %clamp_lim) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %iq2_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_glb  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %tid64   = zext i32 %tid to i64
  %t128    = add i64 %tid64, 128
  %t256    = add i64 %tid64, 256
  %pg0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tid64
  %pg1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %t128
  %pk0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %v0  = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %v1  = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %vk  = load <4 x i32>, ptr addrspace(1) %pk0, align 16
  %d0  = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %tid64
  %d1  = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %t128
  %dk  = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %t256
  store <4 x i32> %v0, ptr addrspace(3) %d0, align 16
  store <4 x i32> %v1, ptr addrspace(3) %d1, align 16
  store <4 x i32> %vk, ptr addrspace(3) %dk, align 16
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %mblk, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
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
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 66
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x1_off
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi  = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %ga0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ga0_hi_e, %bloop_hi_end ]
  %ua0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ua0_hi_e, %bloop_hi_end ]
  %ga1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ga1_hi_e, %bloop_hi_end ]
  %ua1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ua1_hi_e, %bloop_hi_end ]
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 66
  %blkg_hi = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_hi
  %blku_hi = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %gd_hi = call float @w4_load_f16(ptr addrspace(1) %blkg_hi)
  %ud_hi = call float @w4_load_f16(ptr addrspace(1) %blku_hi)
  br label %sloop_hi
sloop_hi:
  %ib_hi   = phi i32 [ 0, %bloop_hi ], [ %ib_hi_n, %sloop_hi ]
  %sga0_hi = phi <8 x float> [ %ga0_hi, %bloop_hi ], [ %sga0_hi_2, %sloop_hi ]
  %sua0_hi = phi <8 x float> [ %ua0_hi, %bloop_hi ], [ %sua0_hi_2, %sloop_hi ]
  %sga1_hi = phi <8 x float> [ %ga1_hi, %bloop_hi ], [ %sga1_hi_2, %sloop_hi ]
  %sua1_hi = phi <8 x float> [ %ua1_hi, %bloop_hi ], [ %sua1_hi_2, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %px0a_hi = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %px0b2_hi = getelementptr inbounds half, ptr addrspace(1) %px0a_hi, i64 16
  %xa0a_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_hi)
  %xa0b_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_hi)
  %px1a_hi = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %px1b2_hi = getelementptr inbounds half, ptr addrspace(1) %px1a_hi, i64 16
  %xa1a_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1a_hi)
  %xa1b_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1b2_hi)
  %ghi_ib8  = shl i64 %ib64_hi, 3
  %ghi_qo   = add i64 %ghi_ib8, 2
  %ghi_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %ghi_qo
  %ghi_qs   = load <2 x i32>, ptr addrspace(1) %ghi_pq8, align 2
  %ghi_q32  = extractelement <2 x i32> %ghi_qs, i32 0
  %ghi_s32  = extractelement <2 x i32> %ghi_qs, i32 1
  %ghi_scr  = lshr i32 %ghi_s32, 28
  %ghi_scf  = uitofp i32 %ghi_scr to float
  %ghi_sch  = fadd float %ghi_scf, 5.000000e-01
  %ghi_dba  = fmul float %gd_hi, %ghi_sch
  %ghi_db   = fmul float %ghi_dba, 2.500000e-01
  %ghi_g0i = and i32 %ghi_q32, 255
  %ghi_si0 = and i32 %ghi_s32, 127
  %ghi_g0_64 = zext i32 %ghi_g0i to i64
  %ghi_pg0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_g0_64
  %ghi_gr0 = load <4 x i32>, ptr addrspace(3) %ghi_pg0, align 16
  %ghi_si0_64 = zext i32 %ghi_si0 to i64
  %ghi_sk0 = add i64 %ghi_si0_64, 256
  %ghi_ps0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_sk0
  %ghi_sm0 = load <4 x i32>, ptr addrspace(3) %ghi_ps0, align 16
  %ghi_gs0 = xor <4 x i32> %ghi_gr0, %ghi_sm0
  %ghi_gh0 = bitcast <4 x i32> %ghi_gs0 to <8 x half>
  %ghi_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh0, float %ghi_db)
  %ghi_q1r = lshr i32 %ghi_q32, 8
  %ghi_g1i = and i32 %ghi_q1r, 255
  %ghi_s1r = lshr i32 %ghi_s32, 7
  %ghi_si1 = and i32 %ghi_s1r, 127
  %ghi_g1_64 = zext i32 %ghi_g1i to i64
  %ghi_pg1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_g1_64
  %ghi_gr1 = load <4 x i32>, ptr addrspace(3) %ghi_pg1, align 16
  %ghi_si1_64 = zext i32 %ghi_si1 to i64
  %ghi_sk1 = add i64 %ghi_si1_64, 256
  %ghi_ps1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_sk1
  %ghi_sm1 = load <4 x i32>, ptr addrspace(3) %ghi_ps1, align 16
  %ghi_gs1 = xor <4 x i32> %ghi_gr1, %ghi_sm1
  %ghi_gh1 = bitcast <4 x i32> %ghi_gs1 to <8 x half>
  %ghi_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh1, float %ghi_db)
  %ghi_q2r = lshr i32 %ghi_q32, 16
  %ghi_g2i = and i32 %ghi_q2r, 255
  %ghi_s2r = lshr i32 %ghi_s32, 14
  %ghi_si2 = and i32 %ghi_s2r, 127
  %ghi_g2_64 = zext i32 %ghi_g2i to i64
  %ghi_pg2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_g2_64
  %ghi_gr2 = load <4 x i32>, ptr addrspace(3) %ghi_pg2, align 16
  %ghi_si2_64 = zext i32 %ghi_si2 to i64
  %ghi_sk2 = add i64 %ghi_si2_64, 256
  %ghi_ps2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_sk2
  %ghi_sm2 = load <4 x i32>, ptr addrspace(3) %ghi_ps2, align 16
  %ghi_gs2 = xor <4 x i32> %ghi_gr2, %ghi_sm2
  %ghi_gh2 = bitcast <4 x i32> %ghi_gs2 to <8 x half>
  %ghi_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh2, float %ghi_db)
  %ghi_q3r = lshr i32 %ghi_q32, 24
  %ghi_g3i = add i32 %ghi_q3r, 0
  %ghi_s3r = lshr i32 %ghi_s32, 21
  %ghi_si3 = and i32 %ghi_s3r, 127
  %ghi_g3_64 = zext i32 %ghi_g3i to i64
  %ghi_pg3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_g3_64
  %ghi_gr3 = load <4 x i32>, ptr addrspace(3) %ghi_pg3, align 16
  %ghi_si3_64 = zext i32 %ghi_si3 to i64
  %ghi_sk3 = add i64 %ghi_si3_64, 256
  %ghi_ps3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ghi_sk3
  %ghi_sm3 = load <4 x i32>, ptr addrspace(3) %ghi_ps3, align 16
  %ghi_gs3 = xor <4 x i32> %ghi_gr3, %ghi_sm3
  %ghi_gh3 = bitcast <4 x i32> %ghi_gs3 to <8 x half>
  %ghi_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh3, float %ghi_db)
  %wbg0_hi = shufflevector <8 x half> %ghi_w0, <8 x half> %ghi_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbg1_hi = shufflevector <8 x half> %ghi_w2, <8 x half> %ghi_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_ib8  = shl i64 %ib64_hi, 3
  %uhi_qo   = add i64 %uhi_ib8, 2
  %uhi_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %uhi_qo
  %uhi_qs   = load <2 x i32>, ptr addrspace(1) %uhi_pq8, align 2
  %uhi_q32  = extractelement <2 x i32> %uhi_qs, i32 0
  %uhi_s32  = extractelement <2 x i32> %uhi_qs, i32 1
  %uhi_scr  = lshr i32 %uhi_s32, 28
  %uhi_scf  = uitofp i32 %uhi_scr to float
  %uhi_sch  = fadd float %uhi_scf, 5.000000e-01
  %uhi_dba  = fmul float %ud_hi, %uhi_sch
  %uhi_db   = fmul float %uhi_dba, 2.500000e-01
  %uhi_g0i = and i32 %uhi_q32, 255
  %uhi_si0 = and i32 %uhi_s32, 127
  %uhi_g0_64 = zext i32 %uhi_g0i to i64
  %uhi_pg0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_g0_64
  %uhi_gr0 = load <4 x i32>, ptr addrspace(3) %uhi_pg0, align 16
  %uhi_si0_64 = zext i32 %uhi_si0 to i64
  %uhi_sk0 = add i64 %uhi_si0_64, 256
  %uhi_ps0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_sk0
  %uhi_sm0 = load <4 x i32>, ptr addrspace(3) %uhi_ps0, align 16
  %uhi_gs0 = xor <4 x i32> %uhi_gr0, %uhi_sm0
  %uhi_gh0 = bitcast <4 x i32> %uhi_gs0 to <8 x half>
  %uhi_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh0, float %uhi_db)
  %uhi_q1r = lshr i32 %uhi_q32, 8
  %uhi_g1i = and i32 %uhi_q1r, 255
  %uhi_s1r = lshr i32 %uhi_s32, 7
  %uhi_si1 = and i32 %uhi_s1r, 127
  %uhi_g1_64 = zext i32 %uhi_g1i to i64
  %uhi_pg1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_g1_64
  %uhi_gr1 = load <4 x i32>, ptr addrspace(3) %uhi_pg1, align 16
  %uhi_si1_64 = zext i32 %uhi_si1 to i64
  %uhi_sk1 = add i64 %uhi_si1_64, 256
  %uhi_ps1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_sk1
  %uhi_sm1 = load <4 x i32>, ptr addrspace(3) %uhi_ps1, align 16
  %uhi_gs1 = xor <4 x i32> %uhi_gr1, %uhi_sm1
  %uhi_gh1 = bitcast <4 x i32> %uhi_gs1 to <8 x half>
  %uhi_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh1, float %uhi_db)
  %uhi_q2r = lshr i32 %uhi_q32, 16
  %uhi_g2i = and i32 %uhi_q2r, 255
  %uhi_s2r = lshr i32 %uhi_s32, 14
  %uhi_si2 = and i32 %uhi_s2r, 127
  %uhi_g2_64 = zext i32 %uhi_g2i to i64
  %uhi_pg2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_g2_64
  %uhi_gr2 = load <4 x i32>, ptr addrspace(3) %uhi_pg2, align 16
  %uhi_si2_64 = zext i32 %uhi_si2 to i64
  %uhi_sk2 = add i64 %uhi_si2_64, 256
  %uhi_ps2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_sk2
  %uhi_sm2 = load <4 x i32>, ptr addrspace(3) %uhi_ps2, align 16
  %uhi_gs2 = xor <4 x i32> %uhi_gr2, %uhi_sm2
  %uhi_gh2 = bitcast <4 x i32> %uhi_gs2 to <8 x half>
  %uhi_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh2, float %uhi_db)
  %uhi_q3r = lshr i32 %uhi_q32, 24
  %uhi_g3i = add i32 %uhi_q3r, 0
  %uhi_s3r = lshr i32 %uhi_s32, 21
  %uhi_si3 = and i32 %uhi_s3r, 127
  %uhi_g3_64 = zext i32 %uhi_g3i to i64
  %uhi_pg3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_g3_64
  %uhi_gr3 = load <4 x i32>, ptr addrspace(3) %uhi_pg3, align 16
  %uhi_si3_64 = zext i32 %uhi_si3 to i64
  %uhi_sk3 = add i64 %uhi_si3_64, 256
  %uhi_ps3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %uhi_sk3
  %uhi_sm3 = load <4 x i32>, ptr addrspace(3) %uhi_ps3, align 16
  %uhi_gs3 = xor <4 x i32> %uhi_gr3, %uhi_sm3
  %uhi_gh3 = bitcast <4 x i32> %uhi_gs3 to <8 x half>
  %uhi_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh3, float %uhi_db)
  %wbu0_hi = shufflevector <8 x half> %uhi_w0, <8 x half> %uhi_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbu1_hi = shufflevector <8 x half> %uhi_w2, <8 x half> %uhi_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sga0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_hi, <16 x half> %wbg0_hi, <8 x float> %sga0_hi)
  %sga0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_hi, <16 x half> %wbg1_hi, <8 x float> %sga0_hi_1)
  %sua0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_hi, <16 x half> %wbu0_hi, <8 x float> %sua0_hi)
  %sua0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_hi, <16 x half> %wbu1_hi, <8 x float> %sua0_hi_1)
  %sga1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1a_hi, <16 x half> %wbg0_hi, <8 x float> %sga1_hi)
  %sga1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1b_hi, <16 x half> %wbg1_hi, <8 x float> %sga1_hi_1)
  %sua1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1a_hi, <16 x half> %wbu0_hi, <8 x float> %sua1_hi)
  %sua1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1b_hi, <16 x half> %wbu1_hi, <8 x float> %sua1_hi_1)
  %ib_hi_n = add i32 %ib_hi, 1
  %sm_hi   = icmp ult i32 %ib_hi_n, 8
  br i1 %sm_hi, label %sloop_hi, label %bloop_hi_end
bloop_hi_end:
  %ga0_hi_e = bitcast <8 x float> %sga0_hi_2 to <8 x float>
  %ua0_hi_e = bitcast <8 x float> %sua0_hi_2 to <8 x float>
  %ga1_hi_e = bitcast <8 x float> %sga1_hi_2 to <8 x float>
  %ua1_hi_e = bitcast <8 x float> %sua1_hi_2 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  %mo_hi   = icmp ult i32 %bi_hi_n, %nb
  br i1 %mo_hi, label %bloop_hi, label %epilogue

bloop_lo:
  %bi_lo  = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %ga0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %ga0_lo_e, %bloop_lo_end ]
  %ua0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %ua0_lo_e, %bloop_lo_end ]
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 66
  %blkg_lo = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_lo
  %blku_lo = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %gd_lo = call float @w4_load_f16(ptr addrspace(1) %blkg_lo)
  %ud_lo = call float @w4_load_f16(ptr addrspace(1) %blku_lo)
  br label %sloop_lo
sloop_lo:
  %ib_lo   = phi i32 [ 0, %bloop_lo ], [ %ib_lo_n, %sloop_lo ]
  %sga0_lo = phi <8 x float> [ %ga0_lo, %bloop_lo ], [ %sga0_lo_2, %sloop_lo ]
  %sua0_lo = phi <8 x float> [ %ua0_lo, %bloop_lo ], [ %sua0_lo_2, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %px0a_lo = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %px0b2_lo = getelementptr inbounds half, ptr addrspace(1) %px0a_lo, i64 16
  %xa0a_lo = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_lo)
  %xa0b_lo = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_lo)
  %glo_ib8  = shl i64 %ib64_lo, 3
  %glo_qo   = add i64 %glo_ib8, 2
  %glo_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %glo_qo
  %glo_qs   = load <2 x i32>, ptr addrspace(1) %glo_pq8, align 2
  %glo_q32  = extractelement <2 x i32> %glo_qs, i32 0
  %glo_s32  = extractelement <2 x i32> %glo_qs, i32 1
  %glo_scr  = lshr i32 %glo_s32, 28
  %glo_scf  = uitofp i32 %glo_scr to float
  %glo_sch  = fadd float %glo_scf, 5.000000e-01
  %glo_dba  = fmul float %gd_lo, %glo_sch
  %glo_db   = fmul float %glo_dba, 2.500000e-01
  %glo_g0i = and i32 %glo_q32, 255
  %glo_si0 = and i32 %glo_s32, 127
  %glo_g0_64 = zext i32 %glo_g0i to i64
  %glo_pg0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_g0_64
  %glo_gr0 = load <4 x i32>, ptr addrspace(3) %glo_pg0, align 16
  %glo_si0_64 = zext i32 %glo_si0 to i64
  %glo_sk0 = add i64 %glo_si0_64, 256
  %glo_ps0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_sk0
  %glo_sm0 = load <4 x i32>, ptr addrspace(3) %glo_ps0, align 16
  %glo_gs0 = xor <4 x i32> %glo_gr0, %glo_sm0
  %glo_gh0 = bitcast <4 x i32> %glo_gs0 to <8 x half>
  %glo_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh0, float %glo_db)
  %glo_q1r = lshr i32 %glo_q32, 8
  %glo_g1i = and i32 %glo_q1r, 255
  %glo_s1r = lshr i32 %glo_s32, 7
  %glo_si1 = and i32 %glo_s1r, 127
  %glo_g1_64 = zext i32 %glo_g1i to i64
  %glo_pg1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_g1_64
  %glo_gr1 = load <4 x i32>, ptr addrspace(3) %glo_pg1, align 16
  %glo_si1_64 = zext i32 %glo_si1 to i64
  %glo_sk1 = add i64 %glo_si1_64, 256
  %glo_ps1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_sk1
  %glo_sm1 = load <4 x i32>, ptr addrspace(3) %glo_ps1, align 16
  %glo_gs1 = xor <4 x i32> %glo_gr1, %glo_sm1
  %glo_gh1 = bitcast <4 x i32> %glo_gs1 to <8 x half>
  %glo_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh1, float %glo_db)
  %glo_q2r = lshr i32 %glo_q32, 16
  %glo_g2i = and i32 %glo_q2r, 255
  %glo_s2r = lshr i32 %glo_s32, 14
  %glo_si2 = and i32 %glo_s2r, 127
  %glo_g2_64 = zext i32 %glo_g2i to i64
  %glo_pg2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_g2_64
  %glo_gr2 = load <4 x i32>, ptr addrspace(3) %glo_pg2, align 16
  %glo_si2_64 = zext i32 %glo_si2 to i64
  %glo_sk2 = add i64 %glo_si2_64, 256
  %glo_ps2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_sk2
  %glo_sm2 = load <4 x i32>, ptr addrspace(3) %glo_ps2, align 16
  %glo_gs2 = xor <4 x i32> %glo_gr2, %glo_sm2
  %glo_gh2 = bitcast <4 x i32> %glo_gs2 to <8 x half>
  %glo_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh2, float %glo_db)
  %glo_q3r = lshr i32 %glo_q32, 24
  %glo_g3i = add i32 %glo_q3r, 0
  %glo_s3r = lshr i32 %glo_s32, 21
  %glo_si3 = and i32 %glo_s3r, 127
  %glo_g3_64 = zext i32 %glo_g3i to i64
  %glo_pg3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_g3_64
  %glo_gr3 = load <4 x i32>, ptr addrspace(3) %glo_pg3, align 16
  %glo_si3_64 = zext i32 %glo_si3 to i64
  %glo_sk3 = add i64 %glo_si3_64, 256
  %glo_ps3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %glo_sk3
  %glo_sm3 = load <4 x i32>, ptr addrspace(3) %glo_ps3, align 16
  %glo_gs3 = xor <4 x i32> %glo_gr3, %glo_sm3
  %glo_gh3 = bitcast <4 x i32> %glo_gs3 to <8 x half>
  %glo_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh3, float %glo_db)
  %wbg0_lo = shufflevector <8 x half> %glo_w0, <8 x half> %glo_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbg1_lo = shufflevector <8 x half> %glo_w2, <8 x half> %glo_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_ib8  = shl i64 %ib64_lo, 3
  %ulo_qo   = add i64 %ulo_ib8, 2
  %ulo_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %ulo_qo
  %ulo_qs   = load <2 x i32>, ptr addrspace(1) %ulo_pq8, align 2
  %ulo_q32  = extractelement <2 x i32> %ulo_qs, i32 0
  %ulo_s32  = extractelement <2 x i32> %ulo_qs, i32 1
  %ulo_scr  = lshr i32 %ulo_s32, 28
  %ulo_scf  = uitofp i32 %ulo_scr to float
  %ulo_sch  = fadd float %ulo_scf, 5.000000e-01
  %ulo_dba  = fmul float %ud_lo, %ulo_sch
  %ulo_db   = fmul float %ulo_dba, 2.500000e-01
  %ulo_g0i = and i32 %ulo_q32, 255
  %ulo_si0 = and i32 %ulo_s32, 127
  %ulo_g0_64 = zext i32 %ulo_g0i to i64
  %ulo_pg0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_g0_64
  %ulo_gr0 = load <4 x i32>, ptr addrspace(3) %ulo_pg0, align 16
  %ulo_si0_64 = zext i32 %ulo_si0 to i64
  %ulo_sk0 = add i64 %ulo_si0_64, 256
  %ulo_ps0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_sk0
  %ulo_sm0 = load <4 x i32>, ptr addrspace(3) %ulo_ps0, align 16
  %ulo_gs0 = xor <4 x i32> %ulo_gr0, %ulo_sm0
  %ulo_gh0 = bitcast <4 x i32> %ulo_gs0 to <8 x half>
  %ulo_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh0, float %ulo_db)
  %ulo_q1r = lshr i32 %ulo_q32, 8
  %ulo_g1i = and i32 %ulo_q1r, 255
  %ulo_s1r = lshr i32 %ulo_s32, 7
  %ulo_si1 = and i32 %ulo_s1r, 127
  %ulo_g1_64 = zext i32 %ulo_g1i to i64
  %ulo_pg1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_g1_64
  %ulo_gr1 = load <4 x i32>, ptr addrspace(3) %ulo_pg1, align 16
  %ulo_si1_64 = zext i32 %ulo_si1 to i64
  %ulo_sk1 = add i64 %ulo_si1_64, 256
  %ulo_ps1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_sk1
  %ulo_sm1 = load <4 x i32>, ptr addrspace(3) %ulo_ps1, align 16
  %ulo_gs1 = xor <4 x i32> %ulo_gr1, %ulo_sm1
  %ulo_gh1 = bitcast <4 x i32> %ulo_gs1 to <8 x half>
  %ulo_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh1, float %ulo_db)
  %ulo_q2r = lshr i32 %ulo_q32, 16
  %ulo_g2i = and i32 %ulo_q2r, 255
  %ulo_s2r = lshr i32 %ulo_s32, 14
  %ulo_si2 = and i32 %ulo_s2r, 127
  %ulo_g2_64 = zext i32 %ulo_g2i to i64
  %ulo_pg2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_g2_64
  %ulo_gr2 = load <4 x i32>, ptr addrspace(3) %ulo_pg2, align 16
  %ulo_si2_64 = zext i32 %ulo_si2 to i64
  %ulo_sk2 = add i64 %ulo_si2_64, 256
  %ulo_ps2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_sk2
  %ulo_sm2 = load <4 x i32>, ptr addrspace(3) %ulo_ps2, align 16
  %ulo_gs2 = xor <4 x i32> %ulo_gr2, %ulo_sm2
  %ulo_gh2 = bitcast <4 x i32> %ulo_gs2 to <8 x half>
  %ulo_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh2, float %ulo_db)
  %ulo_q3r = lshr i32 %ulo_q32, 24
  %ulo_g3i = add i32 %ulo_q3r, 0
  %ulo_s3r = lshr i32 %ulo_s32, 21
  %ulo_si3 = and i32 %ulo_s3r, 127
  %ulo_g3_64 = zext i32 %ulo_g3i to i64
  %ulo_pg3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_g3_64
  %ulo_gr3 = load <4 x i32>, ptr addrspace(3) %ulo_pg3, align 16
  %ulo_si3_64 = zext i32 %ulo_si3 to i64
  %ulo_sk3 = add i64 %ulo_si3_64, 256
  %ulo_ps3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2_lds, i64 0, i64 %ulo_sk3
  %ulo_sm3 = load <4 x i32>, ptr addrspace(3) %ulo_ps3, align 16
  %ulo_gs3 = xor <4 x i32> %ulo_gr3, %ulo_sm3
  %ulo_gh3 = bitcast <4 x i32> %ulo_gs3 to <8 x half>
  %ulo_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh3, float %ulo_db)
  %wbu0_lo = shufflevector <8 x half> %ulo_w0, <8 x half> %ulo_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbu1_lo = shufflevector <8 x half> %ulo_w2, <8 x half> %ulo_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sga0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_lo, <16 x half> %wbg0_lo, <8 x float> %sga0_lo)
  %sga0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_lo, <16 x half> %wbg1_lo, <8 x float> %sga0_lo_1)
  %sua0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_lo, <16 x half> %wbu0_lo, <8 x float> %sua0_lo)
  %sua0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_lo, <16 x half> %wbu1_lo, <8 x float> %sua0_lo_1)
  %ib_lo_n = add i32 %ib_lo, 1
  %sm_lo   = icmp ult i32 %ib_lo_n, 8
  br i1 %sm_lo, label %sloop_lo, label %bloop_lo_end
bloop_lo_end:
  %ga0_lo_e = bitcast <8 x float> %sga0_lo_2 to <8 x float>
  %ua0_lo_e = bitcast <8 x float> %sua0_lo_2 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  %mo_lo   = icmp ult i32 %bi_lo_n, %nb
  br i1 %mo_lo, label %bloop_lo, label %epilogue

epilogue:
  %ga0_out = phi <8 x float> [ %ga0_hi_e, %bloop_hi_end ], [ %ga0_lo_e, %bloop_lo_end ]
  %ua0_out = phi <8 x float> [ %ua0_hi_e, %bloop_hi_end ], [ %ua0_lo_e, %bloop_lo_end ]
  %ga1_out = phi <8 x float> [ %ga1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  %ua1_out = phi <8 x float> [ %ua1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  br i1 %row_ok, label %do_st0, label %exit
do_st0:
  %b0_0  = add i32 %half, 0
  %ok0_0 = icmp ult i32 %b0_0, %B
  br i1 %ok0_0, label %st0_0, label %sn0_0
st0_0:
  %gv0_0 = extractelement <8 x float> %ga0_out, i32 0
  %uv0_0 = extractelement <8 x float> %ua0_out, i32 0
  %mv0_0 = call half @w8c_swiglu_clamp_f16(float %gv0_0, float %uv0_0, float %clamp_lim)
  %bi0_0 = zext i32 %b0_0 to i64
  %yo0_0 = mul i64 %bi0_0, %M64
  %yi0_0 = add i64 %yo0_0, %row64
  %py0_0 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_0
  store half %mv0_0, ptr addrspace(1) %py0_0, align 2
  br label %sn0_0
sn0_0:
  %b0_1  = add i32 %half, 2
  %ok0_1 = icmp ult i32 %b0_1, %B
  br i1 %ok0_1, label %st0_1, label %sn0_1
st0_1:
  %gv0_1 = extractelement <8 x float> %ga0_out, i32 1
  %uv0_1 = extractelement <8 x float> %ua0_out, i32 1
  %mv0_1 = call half @w8c_swiglu_clamp_f16(float %gv0_1, float %uv0_1, float %clamp_lim)
  %bi0_1 = zext i32 %b0_1 to i64
  %yo0_1 = mul i64 %bi0_1, %M64
  %yi0_1 = add i64 %yo0_1, %row64
  %py0_1 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_1
  store half %mv0_1, ptr addrspace(1) %py0_1, align 2
  br label %sn0_1
sn0_1:
  %b0_2  = add i32 %half, 4
  %ok0_2 = icmp ult i32 %b0_2, %B
  br i1 %ok0_2, label %st0_2, label %sn0_2
st0_2:
  %gv0_2 = extractelement <8 x float> %ga0_out, i32 2
  %uv0_2 = extractelement <8 x float> %ua0_out, i32 2
  %mv0_2 = call half @w8c_swiglu_clamp_f16(float %gv0_2, float %uv0_2, float %clamp_lim)
  %bi0_2 = zext i32 %b0_2 to i64
  %yo0_2 = mul i64 %bi0_2, %M64
  %yi0_2 = add i64 %yo0_2, %row64
  %py0_2 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_2
  store half %mv0_2, ptr addrspace(1) %py0_2, align 2
  br label %sn0_2
sn0_2:
  %b0_3  = add i32 %half, 6
  %ok0_3 = icmp ult i32 %b0_3, %B
  br i1 %ok0_3, label %st0_3, label %sn0_3
st0_3:
  %gv0_3 = extractelement <8 x float> %ga0_out, i32 3
  %uv0_3 = extractelement <8 x float> %ua0_out, i32 3
  %mv0_3 = call half @w8c_swiglu_clamp_f16(float %gv0_3, float %uv0_3, float %clamp_lim)
  %bi0_3 = zext i32 %b0_3 to i64
  %yo0_3 = mul i64 %bi0_3, %M64
  %yi0_3 = add i64 %yo0_3, %row64
  %py0_3 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_3
  store half %mv0_3, ptr addrspace(1) %py0_3, align 2
  br label %sn0_3
sn0_3:
  %b0_4  = add i32 %half, 8
  %ok0_4 = icmp ult i32 %b0_4, %B
  br i1 %ok0_4, label %st0_4, label %sn0_4
st0_4:
  %gv0_4 = extractelement <8 x float> %ga0_out, i32 4
  %uv0_4 = extractelement <8 x float> %ua0_out, i32 4
  %mv0_4 = call half @w8c_swiglu_clamp_f16(float %gv0_4, float %uv0_4, float %clamp_lim)
  %bi0_4 = zext i32 %b0_4 to i64
  %yo0_4 = mul i64 %bi0_4, %M64
  %yi0_4 = add i64 %yo0_4, %row64
  %py0_4 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_4
  store half %mv0_4, ptr addrspace(1) %py0_4, align 2
  br label %sn0_4
sn0_4:
  %b0_5  = add i32 %half, 10
  %ok0_5 = icmp ult i32 %b0_5, %B
  br i1 %ok0_5, label %st0_5, label %sn0_5
st0_5:
  %gv0_5 = extractelement <8 x float> %ga0_out, i32 5
  %uv0_5 = extractelement <8 x float> %ua0_out, i32 5
  %mv0_5 = call half @w8c_swiglu_clamp_f16(float %gv0_5, float %uv0_5, float %clamp_lim)
  %bi0_5 = zext i32 %b0_5 to i64
  %yo0_5 = mul i64 %bi0_5, %M64
  %yi0_5 = add i64 %yo0_5, %row64
  %py0_5 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_5
  store half %mv0_5, ptr addrspace(1) %py0_5, align 2
  br label %sn0_5
sn0_5:
  %b0_6  = add i32 %half, 12
  %ok0_6 = icmp ult i32 %b0_6, %B
  br i1 %ok0_6, label %st0_6, label %sn0_6
st0_6:
  %gv0_6 = extractelement <8 x float> %ga0_out, i32 6
  %uv0_6 = extractelement <8 x float> %ua0_out, i32 6
  %mv0_6 = call half @w8c_swiglu_clamp_f16(float %gv0_6, float %uv0_6, float %clamp_lim)
  %bi0_6 = zext i32 %b0_6 to i64
  %yo0_6 = mul i64 %bi0_6, %M64
  %yi0_6 = add i64 %yo0_6, %row64
  %py0_6 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_6
  store half %mv0_6, ptr addrspace(1) %py0_6, align 2
  br label %sn0_6
sn0_6:
  %b0_7  = add i32 %half, 14
  %ok0_7 = icmp ult i32 %b0_7, %B
  br i1 %ok0_7, label %st0_7, label %sn0_7
st0_7:
  %gv0_7 = extractelement <8 x float> %ga0_out, i32 7
  %uv0_7 = extractelement <8 x float> %ua0_out, i32 7
  %mv0_7 = call half @w8c_swiglu_clamp_f16(float %gv0_7, float %uv0_7, float %clamp_lim)
  %bi0_7 = zext i32 %b0_7 to i64
  %yo0_7 = mul i64 %bi0_7, %M64
  %yi0_7 = add i64 %yo0_7, %row64
  %py0_7 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_7
  store half %mv0_7, ptr addrspace(1) %py0_7, align 2
  br label %sn0_7
sn0_7:
  br i1 %has_hi, label %do_st1, label %exit
do_st1:
  %b1_0  = add i32 %half, 16
  %ok1_0 = icmp ult i32 %b1_0, %B
  br i1 %ok1_0, label %st1_0, label %sn1_0
st1_0:
  %gv1_0 = extractelement <8 x float> %ga1_out, i32 0
  %uv1_0 = extractelement <8 x float> %ua1_out, i32 0
  %mv1_0 = call half @w8c_swiglu_clamp_f16(float %gv1_0, float %uv1_0, float %clamp_lim)
  %bi1_0 = zext i32 %b1_0 to i64
  %yo1_0 = mul i64 %bi1_0, %M64
  %yi1_0 = add i64 %yo1_0, %row64
  %py1_0 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_0
  store half %mv1_0, ptr addrspace(1) %py1_0, align 2
  br label %sn1_0
sn1_0:
  %b1_1  = add i32 %half, 18
  %ok1_1 = icmp ult i32 %b1_1, %B
  br i1 %ok1_1, label %st1_1, label %sn1_1
st1_1:
  %gv1_1 = extractelement <8 x float> %ga1_out, i32 1
  %uv1_1 = extractelement <8 x float> %ua1_out, i32 1
  %mv1_1 = call half @w8c_swiglu_clamp_f16(float %gv1_1, float %uv1_1, float %clamp_lim)
  %bi1_1 = zext i32 %b1_1 to i64
  %yo1_1 = mul i64 %bi1_1, %M64
  %yi1_1 = add i64 %yo1_1, %row64
  %py1_1 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_1
  store half %mv1_1, ptr addrspace(1) %py1_1, align 2
  br label %sn1_1
sn1_1:
  %b1_2  = add i32 %half, 20
  %ok1_2 = icmp ult i32 %b1_2, %B
  br i1 %ok1_2, label %st1_2, label %sn1_2
st1_2:
  %gv1_2 = extractelement <8 x float> %ga1_out, i32 2
  %uv1_2 = extractelement <8 x float> %ua1_out, i32 2
  %mv1_2 = call half @w8c_swiglu_clamp_f16(float %gv1_2, float %uv1_2, float %clamp_lim)
  %bi1_2 = zext i32 %b1_2 to i64
  %yo1_2 = mul i64 %bi1_2, %M64
  %yi1_2 = add i64 %yo1_2, %row64
  %py1_2 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_2
  store half %mv1_2, ptr addrspace(1) %py1_2, align 2
  br label %sn1_2
sn1_2:
  %b1_3  = add i32 %half, 22
  %ok1_3 = icmp ult i32 %b1_3, %B
  br i1 %ok1_3, label %st1_3, label %sn1_3
st1_3:
  %gv1_3 = extractelement <8 x float> %ga1_out, i32 3
  %uv1_3 = extractelement <8 x float> %ua1_out, i32 3
  %mv1_3 = call half @w8c_swiglu_clamp_f16(float %gv1_3, float %uv1_3, float %clamp_lim)
  %bi1_3 = zext i32 %b1_3 to i64
  %yo1_3 = mul i64 %bi1_3, %M64
  %yi1_3 = add i64 %yo1_3, %row64
  %py1_3 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_3
  store half %mv1_3, ptr addrspace(1) %py1_3, align 2
  br label %sn1_3
sn1_3:
  %b1_4  = add i32 %half, 24
  %ok1_4 = icmp ult i32 %b1_4, %B
  br i1 %ok1_4, label %st1_4, label %sn1_4
st1_4:
  %gv1_4 = extractelement <8 x float> %ga1_out, i32 4
  %uv1_4 = extractelement <8 x float> %ua1_out, i32 4
  %mv1_4 = call half @w8c_swiglu_clamp_f16(float %gv1_4, float %uv1_4, float %clamp_lim)
  %bi1_4 = zext i32 %b1_4 to i64
  %yo1_4 = mul i64 %bi1_4, %M64
  %yi1_4 = add i64 %yo1_4, %row64
  %py1_4 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_4
  store half %mv1_4, ptr addrspace(1) %py1_4, align 2
  br label %sn1_4
sn1_4:
  %b1_5  = add i32 %half, 26
  %ok1_5 = icmp ult i32 %b1_5, %B
  br i1 %ok1_5, label %st1_5, label %sn1_5
st1_5:
  %gv1_5 = extractelement <8 x float> %ga1_out, i32 5
  %uv1_5 = extractelement <8 x float> %ua1_out, i32 5
  %mv1_5 = call half @w8c_swiglu_clamp_f16(float %gv1_5, float %uv1_5, float %clamp_lim)
  %bi1_5 = zext i32 %b1_5 to i64
  %yo1_5 = mul i64 %bi1_5, %M64
  %yi1_5 = add i64 %yo1_5, %row64
  %py1_5 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_5
  store half %mv1_5, ptr addrspace(1) %py1_5, align 2
  br label %sn1_5
sn1_5:
  %b1_6  = add i32 %half, 28
  %ok1_6 = icmp ult i32 %b1_6, %B
  br i1 %ok1_6, label %st1_6, label %sn1_6
st1_6:
  %gv1_6 = extractelement <8 x float> %ga1_out, i32 6
  %uv1_6 = extractelement <8 x float> %ua1_out, i32 6
  %mv1_6 = call half @w8c_swiglu_clamp_f16(float %gv1_6, float %uv1_6, float %clamp_lim)
  %bi1_6 = zext i32 %b1_6 to i64
  %yo1_6 = mul i64 %bi1_6, %M64
  %yi1_6 = add i64 %yo1_6, %row64
  %py1_6 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_6
  store half %mv1_6, ptr addrspace(1) %py1_6, align 2
  br label %sn1_6
sn1_6:
  %b1_7  = add i32 %half, 30
  %ok1_7 = icmp ult i32 %b1_7, %B
  br i1 %ok1_7, label %st1_7, label %sn1_7
st1_7:
  %gv1_7 = extractelement <8 x float> %ga1_out, i32 7
  %uv1_7 = extractelement <8 x float> %ua1_out, i32 7
  %mv1_7 = call half @w8c_swiglu_clamp_f16(float %gv1_7, float %uv1_7, float %clamp_lim)
  %bi1_7 = zext i32 %b1_7 to i64
  %yo1_7 = mul i64 %bi1_7, %M64
  %yi1_7 = add i64 %yo1_7, %row64
  %py1_7 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_7
  store half %mv1_7, ptr addrspace(1) %py1_7, align 2
  br label %sn1_7
sn1_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_moe_gu_swiglu_iq2xs_wmma32_f16_w32 — LDS-LUT Vectorized Mega-MoE GU
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xs_wmma32_f16_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks, float %clamp_lim) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %iq2_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_glb  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %tid64   = zext i32 %tid to i64
  %pg0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tid64
  %vg0 = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %dg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %tid64
  store <4 x i32> %vg0, ptr addrspace(3) %dg0, align 16
  %tg1 = add i64 %tid64, 128
  %pg1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tg1
  %vg1 = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %dg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %tg1
  store <4 x i32> %vg1, ptr addrspace(3) %dg1, align 16
  %tg2 = add i64 %tid64, 256
  %pg2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tg2
  %vg2 = load <4 x i32>, ptr addrspace(1) %pg2, align 16
  %dg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %tg2
  store <4 x i32> %vg2, ptr addrspace(3) %dg2, align 16
  %tg3 = add i64 %tid64, 384
  %pg3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tg3
  %vg3 = load <4 x i32>, ptr addrspace(1) %pg3, align 16
  %dg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %tg3
  store <4 x i32> %vg3, ptr addrspace(3) %dg3, align 16
  %tk0 = add i64 %tid64, 512
  %pk0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %vk  = load <4 x i32>, ptr addrspace(1) %pk0, align 16
  %dk  = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %tk0
  store <4 x i32> %vk, ptr addrspace(3) %dk, align 16
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %mblk, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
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
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 74
  %w_off   = mul i64 %row64, %row_b
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
  %x0_off  = mul i64 %t0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x0_off
  %x1_off  = mul i64 %t1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x1_off
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi  = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %ga0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ga0_hi_e, %bloop_hi_end ]
  %ua0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ua0_hi_e, %bloop_hi_end ]
  %ga1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ga1_hi_e, %bloop_hi_end ]
  %ua1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %ua1_hi_e, %bloop_hi_end ]
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 74
  %blkg_hi = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_hi
  %blku_hi = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %gd_hi = call float @w4_load_f16(ptr addrspace(1) %blkg_hi)
  %ud_hi = call float @w4_load_f16(ptr addrspace(1) %blku_hi)
  br label %sloop_hi
sloop_hi:
  %ib_hi   = phi i32 [ 0, %bloop_hi ], [ %ib_hi_n, %sloop_hi ]
  %sga0_hi = phi <8 x float> [ %ga0_hi, %bloop_hi ], [ %sga0_hi_2, %sloop_hi ]
  %sua0_hi = phi <8 x float> [ %ua0_hi, %bloop_hi ], [ %sua0_hi_2, %sloop_hi ]
  %sga1_hi = phi <8 x float> [ %ga1_hi, %bloop_hi ], [ %sga1_hi_2, %sloop_hi ]
  %sua1_hi = phi <8 x float> [ %ua1_hi, %bloop_hi ], [ %sua1_hi_2, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %px0a_hi = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %px0b2_hi = getelementptr inbounds half, ptr addrspace(1) %px0a_hi, i64 16
  %xa0a_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_hi)
  %xa0b_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_hi)
  %px1a_hi = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %px1b2_hi = getelementptr inbounds half, ptr addrspace(1) %px1a_hi, i64 16
  %xa1a_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1a_hi)
  %xa1b_hi = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1b2_hi)
  %ghi_ib8  = shl i64 %ib64_hi, 3
  %ghi_qo0  = add i64 %ghi_ib8, 2
  %ghi_sco  = add i64 %ib64_hi, 66
  %ghi_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %ghi_qo0
  %ghi_psc  = getelementptr inbounds i8, ptr addrspace(1) %blkg_hi, i64 %ghi_sco
  %ghi_qv   = load <2 x i32>, ptr addrspace(1) %ghi_pq8, align 2
  %ghi_q01  = extractelement <2 x i32> %ghi_qv, i32 0
  %ghi_q23  = extractelement <2 x i32> %ghi_qv, i32 1
  %ghi_scb  = load i8, ptr addrspace(1) %ghi_psc, align 1
  %ghi_sc32 = zext i8 %ghi_scb to i32
  %ghi_scl_i = and i32 %ghi_sc32, 15
  %ghi_scl_f = uitofp i32 %ghi_scl_i to float
  %ghi_scl_h = fadd float %ghi_scl_f, 5.000000e-01
  %ghi_dbl_a = fmul float %gd_hi, %ghi_scl_h
  %ghi_db_lo = fmul float %ghi_dbl_a, 2.500000e-01
  %ghi_sch_i = lshr i32 %ghi_sc32, 4
  %ghi_sch_f = uitofp i32 %ghi_sch_i to float
  %ghi_sch_h = fadd float %ghi_sch_f, 5.000000e-01
  %ghi_dbh_a = fmul float %gd_hi, %ghi_sch_h
  %ghi_db_hi = fmul float %ghi_dbh_a, 2.500000e-01
  %ghi_q0 = and i32 %ghi_q01, 65535
  %ghi_g0i = and i32 %ghi_q0, 511
  %ghi_si0 = lshr i32 %ghi_q0, 9
  %ghi_g0_64 = zext i32 %ghi_g0i to i64
  %ghi_pg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_g0_64
  %ghi_gr0 = load <4 x i32>, ptr addrspace(3) %ghi_pg0, align 16
  %ghi_si0_64 = zext i32 %ghi_si0 to i64
  %ghi_sk0 = add i64 %ghi_si0_64, 512
  %ghi_ps0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_sk0
  %ghi_sm0 = load <4 x i32>, ptr addrspace(3) %ghi_ps0, align 16
  %ghi_gs0 = xor <4 x i32> %ghi_gr0, %ghi_sm0
  %ghi_gh0 = bitcast <4 x i32> %ghi_gs0 to <8 x half>
  %ghi_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh0, float %ghi_db_lo)
  %ghi_q1 = lshr i32 %ghi_q01, 16
  %ghi_g1i = and i32 %ghi_q1, 511
  %ghi_si1 = lshr i32 %ghi_q1, 9
  %ghi_g1_64 = zext i32 %ghi_g1i to i64
  %ghi_pg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_g1_64
  %ghi_gr1 = load <4 x i32>, ptr addrspace(3) %ghi_pg1, align 16
  %ghi_si1_64 = zext i32 %ghi_si1 to i64
  %ghi_sk1 = add i64 %ghi_si1_64, 512
  %ghi_ps1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_sk1
  %ghi_sm1 = load <4 x i32>, ptr addrspace(3) %ghi_ps1, align 16
  %ghi_gs1 = xor <4 x i32> %ghi_gr1, %ghi_sm1
  %ghi_gh1 = bitcast <4 x i32> %ghi_gs1 to <8 x half>
  %ghi_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh1, float %ghi_db_lo)
  %ghi_q2 = and i32 %ghi_q23, 65535
  %ghi_g2i = and i32 %ghi_q2, 511
  %ghi_si2 = lshr i32 %ghi_q2, 9
  %ghi_g2_64 = zext i32 %ghi_g2i to i64
  %ghi_pg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_g2_64
  %ghi_gr2 = load <4 x i32>, ptr addrspace(3) %ghi_pg2, align 16
  %ghi_si2_64 = zext i32 %ghi_si2 to i64
  %ghi_sk2 = add i64 %ghi_si2_64, 512
  %ghi_ps2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_sk2
  %ghi_sm2 = load <4 x i32>, ptr addrspace(3) %ghi_ps2, align 16
  %ghi_gs2 = xor <4 x i32> %ghi_gr2, %ghi_sm2
  %ghi_gh2 = bitcast <4 x i32> %ghi_gs2 to <8 x half>
  %ghi_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh2, float %ghi_db_hi)
  %ghi_q3 = lshr i32 %ghi_q23, 16
  %ghi_g3i = and i32 %ghi_q3, 511
  %ghi_si3 = lshr i32 %ghi_q3, 9
  %ghi_g3_64 = zext i32 %ghi_g3i to i64
  %ghi_pg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_g3_64
  %ghi_gr3 = load <4 x i32>, ptr addrspace(3) %ghi_pg3, align 16
  %ghi_si3_64 = zext i32 %ghi_si3 to i64
  %ghi_sk3 = add i64 %ghi_si3_64, 512
  %ghi_ps3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ghi_sk3
  %ghi_sm3 = load <4 x i32>, ptr addrspace(3) %ghi_ps3, align 16
  %ghi_gs3 = xor <4 x i32> %ghi_gr3, %ghi_sm3
  %ghi_gh3 = bitcast <4 x i32> %ghi_gs3 to <8 x half>
  %ghi_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ghi_gh3, float %ghi_db_hi)
  %wbg0_hi = shufflevector <8 x half> %ghi_w0, <8 x half> %ghi_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbg1_hi = shufflevector <8 x half> %ghi_w2, <8 x half> %ghi_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %uhi_ib8  = shl i64 %ib64_hi, 3
  %uhi_qo0  = add i64 %uhi_ib8, 2
  %uhi_sco  = add i64 %ib64_hi, 66
  %uhi_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %uhi_qo0
  %uhi_psc  = getelementptr inbounds i8, ptr addrspace(1) %blku_hi, i64 %uhi_sco
  %uhi_qv   = load <2 x i32>, ptr addrspace(1) %uhi_pq8, align 2
  %uhi_q01  = extractelement <2 x i32> %uhi_qv, i32 0
  %uhi_q23  = extractelement <2 x i32> %uhi_qv, i32 1
  %uhi_scb  = load i8, ptr addrspace(1) %uhi_psc, align 1
  %uhi_sc32 = zext i8 %uhi_scb to i32
  %uhi_scl_i = and i32 %uhi_sc32, 15
  %uhi_scl_f = uitofp i32 %uhi_scl_i to float
  %uhi_scl_h = fadd float %uhi_scl_f, 5.000000e-01
  %uhi_dbl_a = fmul float %ud_hi, %uhi_scl_h
  %uhi_db_lo = fmul float %uhi_dbl_a, 2.500000e-01
  %uhi_sch_i = lshr i32 %uhi_sc32, 4
  %uhi_sch_f = uitofp i32 %uhi_sch_i to float
  %uhi_sch_h = fadd float %uhi_sch_f, 5.000000e-01
  %uhi_dbh_a = fmul float %ud_hi, %uhi_sch_h
  %uhi_db_hi = fmul float %uhi_dbh_a, 2.500000e-01
  %uhi_q0 = and i32 %uhi_q01, 65535
  %uhi_g0i = and i32 %uhi_q0, 511
  %uhi_si0 = lshr i32 %uhi_q0, 9
  %uhi_g0_64 = zext i32 %uhi_g0i to i64
  %uhi_pg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_g0_64
  %uhi_gr0 = load <4 x i32>, ptr addrspace(3) %uhi_pg0, align 16
  %uhi_si0_64 = zext i32 %uhi_si0 to i64
  %uhi_sk0 = add i64 %uhi_si0_64, 512
  %uhi_ps0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_sk0
  %uhi_sm0 = load <4 x i32>, ptr addrspace(3) %uhi_ps0, align 16
  %uhi_gs0 = xor <4 x i32> %uhi_gr0, %uhi_sm0
  %uhi_gh0 = bitcast <4 x i32> %uhi_gs0 to <8 x half>
  %uhi_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh0, float %uhi_db_lo)
  %uhi_q1 = lshr i32 %uhi_q01, 16
  %uhi_g1i = and i32 %uhi_q1, 511
  %uhi_si1 = lshr i32 %uhi_q1, 9
  %uhi_g1_64 = zext i32 %uhi_g1i to i64
  %uhi_pg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_g1_64
  %uhi_gr1 = load <4 x i32>, ptr addrspace(3) %uhi_pg1, align 16
  %uhi_si1_64 = zext i32 %uhi_si1 to i64
  %uhi_sk1 = add i64 %uhi_si1_64, 512
  %uhi_ps1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_sk1
  %uhi_sm1 = load <4 x i32>, ptr addrspace(3) %uhi_ps1, align 16
  %uhi_gs1 = xor <4 x i32> %uhi_gr1, %uhi_sm1
  %uhi_gh1 = bitcast <4 x i32> %uhi_gs1 to <8 x half>
  %uhi_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh1, float %uhi_db_lo)
  %uhi_q2 = and i32 %uhi_q23, 65535
  %uhi_g2i = and i32 %uhi_q2, 511
  %uhi_si2 = lshr i32 %uhi_q2, 9
  %uhi_g2_64 = zext i32 %uhi_g2i to i64
  %uhi_pg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_g2_64
  %uhi_gr2 = load <4 x i32>, ptr addrspace(3) %uhi_pg2, align 16
  %uhi_si2_64 = zext i32 %uhi_si2 to i64
  %uhi_sk2 = add i64 %uhi_si2_64, 512
  %uhi_ps2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_sk2
  %uhi_sm2 = load <4 x i32>, ptr addrspace(3) %uhi_ps2, align 16
  %uhi_gs2 = xor <4 x i32> %uhi_gr2, %uhi_sm2
  %uhi_gh2 = bitcast <4 x i32> %uhi_gs2 to <8 x half>
  %uhi_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh2, float %uhi_db_hi)
  %uhi_q3 = lshr i32 %uhi_q23, 16
  %uhi_g3i = and i32 %uhi_q3, 511
  %uhi_si3 = lshr i32 %uhi_q3, 9
  %uhi_g3_64 = zext i32 %uhi_g3i to i64
  %uhi_pg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_g3_64
  %uhi_gr3 = load <4 x i32>, ptr addrspace(3) %uhi_pg3, align 16
  %uhi_si3_64 = zext i32 %uhi_si3 to i64
  %uhi_sk3 = add i64 %uhi_si3_64, 512
  %uhi_ps3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %uhi_sk3
  %uhi_sm3 = load <4 x i32>, ptr addrspace(3) %uhi_ps3, align 16
  %uhi_gs3 = xor <4 x i32> %uhi_gr3, %uhi_sm3
  %uhi_gh3 = bitcast <4 x i32> %uhi_gs3 to <8 x half>
  %uhi_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %uhi_gh3, float %uhi_db_hi)
  %wbu0_hi = shufflevector <8 x half> %uhi_w0, <8 x half> %uhi_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbu1_hi = shufflevector <8 x half> %uhi_w2, <8 x half> %uhi_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sga0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_hi, <16 x half> %wbg0_hi, <8 x float> %sga0_hi)
  %sga0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_hi, <16 x half> %wbg1_hi, <8 x float> %sga0_hi_1)
  %sua0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_hi, <16 x half> %wbu0_hi, <8 x float> %sua0_hi)
  %sua0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_hi, <16 x half> %wbu1_hi, <8 x float> %sua0_hi_1)
  %sga1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1a_hi, <16 x half> %wbg0_hi, <8 x float> %sga1_hi)
  %sga1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1b_hi, <16 x half> %wbg1_hi, <8 x float> %sga1_hi_1)
  %sua1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1a_hi, <16 x half> %wbu0_hi, <8 x float> %sua1_hi)
  %sua1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1b_hi, <16 x half> %wbu1_hi, <8 x float> %sua1_hi_1)
  %ib_hi_n = add i32 %ib_hi, 1
  %sm_hi   = icmp ult i32 %ib_hi_n, 8
  br i1 %sm_hi, label %sloop_hi, label %bloop_hi_end
bloop_hi_end:
  %ga0_hi_e = bitcast <8 x float> %sga0_hi_2 to <8 x float>
  %ua0_hi_e = bitcast <8 x float> %sua0_hi_2 to <8 x float>
  %ga1_hi_e = bitcast <8 x float> %sga1_hi_2 to <8 x float>
  %ua1_hi_e = bitcast <8 x float> %sua1_hi_2 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  %mo_hi   = icmp ult i32 %bi_hi_n, %nb
  br i1 %mo_hi, label %bloop_hi, label %epilogue

bloop_lo:
  %bi_lo  = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %ga0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %ga0_lo_e, %bloop_lo_end ]
  %ua0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %ua0_lo_e, %bloop_lo_end ]
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 74
  %blkg_lo = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff_lo
  %blku_lo = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %gd_lo = call float @w4_load_f16(ptr addrspace(1) %blkg_lo)
  %ud_lo = call float @w4_load_f16(ptr addrspace(1) %blku_lo)
  br label %sloop_lo
sloop_lo:
  %ib_lo   = phi i32 [ 0, %bloop_lo ], [ %ib_lo_n, %sloop_lo ]
  %sga0_lo = phi <8 x float> [ %ga0_lo, %bloop_lo ], [ %sga0_lo_2, %sloop_lo ]
  %sua0_lo = phi <8 x float> [ %ua0_lo, %bloop_lo ], [ %sua0_lo_2, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %px0a_lo = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %px0b2_lo = getelementptr inbounds half, ptr addrspace(1) %px0a_lo, i64 16
  %xa0a_lo = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_lo)
  %xa0b_lo = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_lo)
  %glo_ib8  = shl i64 %ib64_lo, 3
  %glo_qo0  = add i64 %glo_ib8, 2
  %glo_sco  = add i64 %ib64_lo, 66
  %glo_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %glo_qo0
  %glo_psc  = getelementptr inbounds i8, ptr addrspace(1) %blkg_lo, i64 %glo_sco
  %glo_qv   = load <2 x i32>, ptr addrspace(1) %glo_pq8, align 2
  %glo_q01  = extractelement <2 x i32> %glo_qv, i32 0
  %glo_q23  = extractelement <2 x i32> %glo_qv, i32 1
  %glo_scb  = load i8, ptr addrspace(1) %glo_psc, align 1
  %glo_sc32 = zext i8 %glo_scb to i32
  %glo_scl_i = and i32 %glo_sc32, 15
  %glo_scl_f = uitofp i32 %glo_scl_i to float
  %glo_scl_h = fadd float %glo_scl_f, 5.000000e-01
  %glo_dbl_a = fmul float %gd_lo, %glo_scl_h
  %glo_db_lo = fmul float %glo_dbl_a, 2.500000e-01
  %glo_sch_i = lshr i32 %glo_sc32, 4
  %glo_sch_f = uitofp i32 %glo_sch_i to float
  %glo_sch_h = fadd float %glo_sch_f, 5.000000e-01
  %glo_dbh_a = fmul float %gd_lo, %glo_sch_h
  %glo_db_hi = fmul float %glo_dbh_a, 2.500000e-01
  %glo_q0 = and i32 %glo_q01, 65535
  %glo_g0i = and i32 %glo_q0, 511
  %glo_si0 = lshr i32 %glo_q0, 9
  %glo_g0_64 = zext i32 %glo_g0i to i64
  %glo_pg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_g0_64
  %glo_gr0 = load <4 x i32>, ptr addrspace(3) %glo_pg0, align 16
  %glo_si0_64 = zext i32 %glo_si0 to i64
  %glo_sk0 = add i64 %glo_si0_64, 512
  %glo_ps0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_sk0
  %glo_sm0 = load <4 x i32>, ptr addrspace(3) %glo_ps0, align 16
  %glo_gs0 = xor <4 x i32> %glo_gr0, %glo_sm0
  %glo_gh0 = bitcast <4 x i32> %glo_gs0 to <8 x half>
  %glo_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh0, float %glo_db_lo)
  %glo_q1 = lshr i32 %glo_q01, 16
  %glo_g1i = and i32 %glo_q1, 511
  %glo_si1 = lshr i32 %glo_q1, 9
  %glo_g1_64 = zext i32 %glo_g1i to i64
  %glo_pg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_g1_64
  %glo_gr1 = load <4 x i32>, ptr addrspace(3) %glo_pg1, align 16
  %glo_si1_64 = zext i32 %glo_si1 to i64
  %glo_sk1 = add i64 %glo_si1_64, 512
  %glo_ps1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_sk1
  %glo_sm1 = load <4 x i32>, ptr addrspace(3) %glo_ps1, align 16
  %glo_gs1 = xor <4 x i32> %glo_gr1, %glo_sm1
  %glo_gh1 = bitcast <4 x i32> %glo_gs1 to <8 x half>
  %glo_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh1, float %glo_db_lo)
  %glo_q2 = and i32 %glo_q23, 65535
  %glo_g2i = and i32 %glo_q2, 511
  %glo_si2 = lshr i32 %glo_q2, 9
  %glo_g2_64 = zext i32 %glo_g2i to i64
  %glo_pg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_g2_64
  %glo_gr2 = load <4 x i32>, ptr addrspace(3) %glo_pg2, align 16
  %glo_si2_64 = zext i32 %glo_si2 to i64
  %glo_sk2 = add i64 %glo_si2_64, 512
  %glo_ps2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_sk2
  %glo_sm2 = load <4 x i32>, ptr addrspace(3) %glo_ps2, align 16
  %glo_gs2 = xor <4 x i32> %glo_gr2, %glo_sm2
  %glo_gh2 = bitcast <4 x i32> %glo_gs2 to <8 x half>
  %glo_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh2, float %glo_db_hi)
  %glo_q3 = lshr i32 %glo_q23, 16
  %glo_g3i = and i32 %glo_q3, 511
  %glo_si3 = lshr i32 %glo_q3, 9
  %glo_g3_64 = zext i32 %glo_g3i to i64
  %glo_pg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_g3_64
  %glo_gr3 = load <4 x i32>, ptr addrspace(3) %glo_pg3, align 16
  %glo_si3_64 = zext i32 %glo_si3 to i64
  %glo_sk3 = add i64 %glo_si3_64, 512
  %glo_ps3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %glo_sk3
  %glo_sm3 = load <4 x i32>, ptr addrspace(3) %glo_ps3, align 16
  %glo_gs3 = xor <4 x i32> %glo_gr3, %glo_sm3
  %glo_gh3 = bitcast <4 x i32> %glo_gs3 to <8 x half>
  %glo_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %glo_gh3, float %glo_db_hi)
  %wbg0_lo = shufflevector <8 x half> %glo_w0, <8 x half> %glo_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbg1_lo = shufflevector <8 x half> %glo_w2, <8 x half> %glo_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %ulo_ib8  = shl i64 %ib64_lo, 3
  %ulo_qo0  = add i64 %ulo_ib8, 2
  %ulo_sco  = add i64 %ib64_lo, 66
  %ulo_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %ulo_qo0
  %ulo_psc  = getelementptr inbounds i8, ptr addrspace(1) %blku_lo, i64 %ulo_sco
  %ulo_qv   = load <2 x i32>, ptr addrspace(1) %ulo_pq8, align 2
  %ulo_q01  = extractelement <2 x i32> %ulo_qv, i32 0
  %ulo_q23  = extractelement <2 x i32> %ulo_qv, i32 1
  %ulo_scb  = load i8, ptr addrspace(1) %ulo_psc, align 1
  %ulo_sc32 = zext i8 %ulo_scb to i32
  %ulo_scl_i = and i32 %ulo_sc32, 15
  %ulo_scl_f = uitofp i32 %ulo_scl_i to float
  %ulo_scl_h = fadd float %ulo_scl_f, 5.000000e-01
  %ulo_dbl_a = fmul float %ud_lo, %ulo_scl_h
  %ulo_db_lo = fmul float %ulo_dbl_a, 2.500000e-01
  %ulo_sch_i = lshr i32 %ulo_sc32, 4
  %ulo_sch_f = uitofp i32 %ulo_sch_i to float
  %ulo_sch_h = fadd float %ulo_sch_f, 5.000000e-01
  %ulo_dbh_a = fmul float %ud_lo, %ulo_sch_h
  %ulo_db_hi = fmul float %ulo_dbh_a, 2.500000e-01
  %ulo_q0 = and i32 %ulo_q01, 65535
  %ulo_g0i = and i32 %ulo_q0, 511
  %ulo_si0 = lshr i32 %ulo_q0, 9
  %ulo_g0_64 = zext i32 %ulo_g0i to i64
  %ulo_pg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_g0_64
  %ulo_gr0 = load <4 x i32>, ptr addrspace(3) %ulo_pg0, align 16
  %ulo_si0_64 = zext i32 %ulo_si0 to i64
  %ulo_sk0 = add i64 %ulo_si0_64, 512
  %ulo_ps0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_sk0
  %ulo_sm0 = load <4 x i32>, ptr addrspace(3) %ulo_ps0, align 16
  %ulo_gs0 = xor <4 x i32> %ulo_gr0, %ulo_sm0
  %ulo_gh0 = bitcast <4 x i32> %ulo_gs0 to <8 x half>
  %ulo_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh0, float %ulo_db_lo)
  %ulo_q1 = lshr i32 %ulo_q01, 16
  %ulo_g1i = and i32 %ulo_q1, 511
  %ulo_si1 = lshr i32 %ulo_q1, 9
  %ulo_g1_64 = zext i32 %ulo_g1i to i64
  %ulo_pg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_g1_64
  %ulo_gr1 = load <4 x i32>, ptr addrspace(3) %ulo_pg1, align 16
  %ulo_si1_64 = zext i32 %ulo_si1 to i64
  %ulo_sk1 = add i64 %ulo_si1_64, 512
  %ulo_ps1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_sk1
  %ulo_sm1 = load <4 x i32>, ptr addrspace(3) %ulo_ps1, align 16
  %ulo_gs1 = xor <4 x i32> %ulo_gr1, %ulo_sm1
  %ulo_gh1 = bitcast <4 x i32> %ulo_gs1 to <8 x half>
  %ulo_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh1, float %ulo_db_lo)
  %ulo_q2 = and i32 %ulo_q23, 65535
  %ulo_g2i = and i32 %ulo_q2, 511
  %ulo_si2 = lshr i32 %ulo_q2, 9
  %ulo_g2_64 = zext i32 %ulo_g2i to i64
  %ulo_pg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_g2_64
  %ulo_gr2 = load <4 x i32>, ptr addrspace(3) %ulo_pg2, align 16
  %ulo_si2_64 = zext i32 %ulo_si2 to i64
  %ulo_sk2 = add i64 %ulo_si2_64, 512
  %ulo_ps2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_sk2
  %ulo_sm2 = load <4 x i32>, ptr addrspace(3) %ulo_ps2, align 16
  %ulo_gs2 = xor <4 x i32> %ulo_gr2, %ulo_sm2
  %ulo_gh2 = bitcast <4 x i32> %ulo_gs2 to <8 x half>
  %ulo_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh2, float %ulo_db_hi)
  %ulo_q3 = lshr i32 %ulo_q23, 16
  %ulo_g3i = and i32 %ulo_q3, 511
  %ulo_si3 = lshr i32 %ulo_q3, 9
  %ulo_g3_64 = zext i32 %ulo_g3i to i64
  %ulo_pg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_g3_64
  %ulo_gr3 = load <4 x i32>, ptr addrspace(3) %ulo_pg3, align 16
  %ulo_si3_64 = zext i32 %ulo_si3 to i64
  %ulo_sk3 = add i64 %ulo_si3_64, 512
  %ulo_ps3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_gu_iq2xs_lds, i64 0, i64 %ulo_sk3
  %ulo_sm3 = load <4 x i32>, ptr addrspace(3) %ulo_ps3, align 16
  %ulo_gs3 = xor <4 x i32> %ulo_gr3, %ulo_sm3
  %ulo_gh3 = bitcast <4 x i32> %ulo_gs3 to <8 x half>
  %ulo_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %ulo_gh3, float %ulo_db_hi)
  %wbu0_lo = shufflevector <8 x half> %ulo_w0, <8 x half> %ulo_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wbu1_lo = shufflevector <8 x half> %ulo_w2, <8 x half> %ulo_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sga0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_lo, <16 x half> %wbg0_lo, <8 x float> %sga0_lo)
  %sga0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_lo, <16 x half> %wbg1_lo, <8 x float> %sga0_lo_1)
  %sua0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_lo, <16 x half> %wbu0_lo, <8 x float> %sua0_lo)
  %sua0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_lo, <16 x half> %wbu1_lo, <8 x float> %sua0_lo_1)
  %ib_lo_n = add i32 %ib_lo, 1
  %sm_lo   = icmp ult i32 %ib_lo_n, 8
  br i1 %sm_lo, label %sloop_lo, label %bloop_lo_end
bloop_lo_end:
  %ga0_lo_e = bitcast <8 x float> %sga0_lo_2 to <8 x float>
  %ua0_lo_e = bitcast <8 x float> %sua0_lo_2 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  %mo_lo   = icmp ult i32 %bi_lo_n, %nb
  br i1 %mo_lo, label %bloop_lo, label %epilogue

epilogue:
  %ga0_out = phi <8 x float> [ %ga0_hi_e, %bloop_hi_end ], [ %ga0_lo_e, %bloop_lo_end ]
  %ua0_out = phi <8 x float> [ %ua0_hi_e, %bloop_hi_end ], [ %ua0_lo_e, %bloop_lo_end ]
  %ga1_out = phi <8 x float> [ %ga1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  %ua1_out = phi <8 x float> [ %ua1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  br i1 %row_ok, label %do_st0, label %exit
do_st0:
  %b0_0  = add i32 %half, 0
  %ok0_0 = icmp ult i32 %b0_0, %B
  br i1 %ok0_0, label %st0_0, label %sn0_0
st0_0:
  %gv0_0 = extractelement <8 x float> %ga0_out, i32 0
  %uv0_0 = extractelement <8 x float> %ua0_out, i32 0
  %mv0_0 = call half @w8c_swiglu_clamp_f16(float %gv0_0, float %uv0_0, float %clamp_lim)
  %bi0_0 = zext i32 %b0_0 to i64
  %yo0_0 = mul i64 %bi0_0, %M64
  %yi0_0 = add i64 %yo0_0, %row64
  %py0_0 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_0
  store half %mv0_0, ptr addrspace(1) %py0_0, align 2
  br label %sn0_0
sn0_0:
  %b0_1  = add i32 %half, 2
  %ok0_1 = icmp ult i32 %b0_1, %B
  br i1 %ok0_1, label %st0_1, label %sn0_1
st0_1:
  %gv0_1 = extractelement <8 x float> %ga0_out, i32 1
  %uv0_1 = extractelement <8 x float> %ua0_out, i32 1
  %mv0_1 = call half @w8c_swiglu_clamp_f16(float %gv0_1, float %uv0_1, float %clamp_lim)
  %bi0_1 = zext i32 %b0_1 to i64
  %yo0_1 = mul i64 %bi0_1, %M64
  %yi0_1 = add i64 %yo0_1, %row64
  %py0_1 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_1
  store half %mv0_1, ptr addrspace(1) %py0_1, align 2
  br label %sn0_1
sn0_1:
  %b0_2  = add i32 %half, 4
  %ok0_2 = icmp ult i32 %b0_2, %B
  br i1 %ok0_2, label %st0_2, label %sn0_2
st0_2:
  %gv0_2 = extractelement <8 x float> %ga0_out, i32 2
  %uv0_2 = extractelement <8 x float> %ua0_out, i32 2
  %mv0_2 = call half @w8c_swiglu_clamp_f16(float %gv0_2, float %uv0_2, float %clamp_lim)
  %bi0_2 = zext i32 %b0_2 to i64
  %yo0_2 = mul i64 %bi0_2, %M64
  %yi0_2 = add i64 %yo0_2, %row64
  %py0_2 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_2
  store half %mv0_2, ptr addrspace(1) %py0_2, align 2
  br label %sn0_2
sn0_2:
  %b0_3  = add i32 %half, 6
  %ok0_3 = icmp ult i32 %b0_3, %B
  br i1 %ok0_3, label %st0_3, label %sn0_3
st0_3:
  %gv0_3 = extractelement <8 x float> %ga0_out, i32 3
  %uv0_3 = extractelement <8 x float> %ua0_out, i32 3
  %mv0_3 = call half @w8c_swiglu_clamp_f16(float %gv0_3, float %uv0_3, float %clamp_lim)
  %bi0_3 = zext i32 %b0_3 to i64
  %yo0_3 = mul i64 %bi0_3, %M64
  %yi0_3 = add i64 %yo0_3, %row64
  %py0_3 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_3
  store half %mv0_3, ptr addrspace(1) %py0_3, align 2
  br label %sn0_3
sn0_3:
  %b0_4  = add i32 %half, 8
  %ok0_4 = icmp ult i32 %b0_4, %B
  br i1 %ok0_4, label %st0_4, label %sn0_4
st0_4:
  %gv0_4 = extractelement <8 x float> %ga0_out, i32 4
  %uv0_4 = extractelement <8 x float> %ua0_out, i32 4
  %mv0_4 = call half @w8c_swiglu_clamp_f16(float %gv0_4, float %uv0_4, float %clamp_lim)
  %bi0_4 = zext i32 %b0_4 to i64
  %yo0_4 = mul i64 %bi0_4, %M64
  %yi0_4 = add i64 %yo0_4, %row64
  %py0_4 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_4
  store half %mv0_4, ptr addrspace(1) %py0_4, align 2
  br label %sn0_4
sn0_4:
  %b0_5  = add i32 %half, 10
  %ok0_5 = icmp ult i32 %b0_5, %B
  br i1 %ok0_5, label %st0_5, label %sn0_5
st0_5:
  %gv0_5 = extractelement <8 x float> %ga0_out, i32 5
  %uv0_5 = extractelement <8 x float> %ua0_out, i32 5
  %mv0_5 = call half @w8c_swiglu_clamp_f16(float %gv0_5, float %uv0_5, float %clamp_lim)
  %bi0_5 = zext i32 %b0_5 to i64
  %yo0_5 = mul i64 %bi0_5, %M64
  %yi0_5 = add i64 %yo0_5, %row64
  %py0_5 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_5
  store half %mv0_5, ptr addrspace(1) %py0_5, align 2
  br label %sn0_5
sn0_5:
  %b0_6  = add i32 %half, 12
  %ok0_6 = icmp ult i32 %b0_6, %B
  br i1 %ok0_6, label %st0_6, label %sn0_6
st0_6:
  %gv0_6 = extractelement <8 x float> %ga0_out, i32 6
  %uv0_6 = extractelement <8 x float> %ua0_out, i32 6
  %mv0_6 = call half @w8c_swiglu_clamp_f16(float %gv0_6, float %uv0_6, float %clamp_lim)
  %bi0_6 = zext i32 %b0_6 to i64
  %yo0_6 = mul i64 %bi0_6, %M64
  %yi0_6 = add i64 %yo0_6, %row64
  %py0_6 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_6
  store half %mv0_6, ptr addrspace(1) %py0_6, align 2
  br label %sn0_6
sn0_6:
  %b0_7  = add i32 %half, 14
  %ok0_7 = icmp ult i32 %b0_7, %B
  br i1 %ok0_7, label %st0_7, label %sn0_7
st0_7:
  %gv0_7 = extractelement <8 x float> %ga0_out, i32 7
  %uv0_7 = extractelement <8 x float> %ua0_out, i32 7
  %mv0_7 = call half @w8c_swiglu_clamp_f16(float %gv0_7, float %uv0_7, float %clamp_lim)
  %bi0_7 = zext i32 %b0_7 to i64
  %yo0_7 = mul i64 %bi0_7, %M64
  %yi0_7 = add i64 %yo0_7, %row64
  %py0_7 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi0_7
  store half %mv0_7, ptr addrspace(1) %py0_7, align 2
  br label %sn0_7
sn0_7:
  br i1 %has_hi, label %do_st1, label %exit
do_st1:
  %b1_0  = add i32 %half, 16
  %ok1_0 = icmp ult i32 %b1_0, %B
  br i1 %ok1_0, label %st1_0, label %sn1_0
st1_0:
  %gv1_0 = extractelement <8 x float> %ga1_out, i32 0
  %uv1_0 = extractelement <8 x float> %ua1_out, i32 0
  %mv1_0 = call half @w8c_swiglu_clamp_f16(float %gv1_0, float %uv1_0, float %clamp_lim)
  %bi1_0 = zext i32 %b1_0 to i64
  %yo1_0 = mul i64 %bi1_0, %M64
  %yi1_0 = add i64 %yo1_0, %row64
  %py1_0 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_0
  store half %mv1_0, ptr addrspace(1) %py1_0, align 2
  br label %sn1_0
sn1_0:
  %b1_1  = add i32 %half, 18
  %ok1_1 = icmp ult i32 %b1_1, %B
  br i1 %ok1_1, label %st1_1, label %sn1_1
st1_1:
  %gv1_1 = extractelement <8 x float> %ga1_out, i32 1
  %uv1_1 = extractelement <8 x float> %ua1_out, i32 1
  %mv1_1 = call half @w8c_swiglu_clamp_f16(float %gv1_1, float %uv1_1, float %clamp_lim)
  %bi1_1 = zext i32 %b1_1 to i64
  %yo1_1 = mul i64 %bi1_1, %M64
  %yi1_1 = add i64 %yo1_1, %row64
  %py1_1 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_1
  store half %mv1_1, ptr addrspace(1) %py1_1, align 2
  br label %sn1_1
sn1_1:
  %b1_2  = add i32 %half, 20
  %ok1_2 = icmp ult i32 %b1_2, %B
  br i1 %ok1_2, label %st1_2, label %sn1_2
st1_2:
  %gv1_2 = extractelement <8 x float> %ga1_out, i32 2
  %uv1_2 = extractelement <8 x float> %ua1_out, i32 2
  %mv1_2 = call half @w8c_swiglu_clamp_f16(float %gv1_2, float %uv1_2, float %clamp_lim)
  %bi1_2 = zext i32 %b1_2 to i64
  %yo1_2 = mul i64 %bi1_2, %M64
  %yi1_2 = add i64 %yo1_2, %row64
  %py1_2 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_2
  store half %mv1_2, ptr addrspace(1) %py1_2, align 2
  br label %sn1_2
sn1_2:
  %b1_3  = add i32 %half, 22
  %ok1_3 = icmp ult i32 %b1_3, %B
  br i1 %ok1_3, label %st1_3, label %sn1_3
st1_3:
  %gv1_3 = extractelement <8 x float> %ga1_out, i32 3
  %uv1_3 = extractelement <8 x float> %ua1_out, i32 3
  %mv1_3 = call half @w8c_swiglu_clamp_f16(float %gv1_3, float %uv1_3, float %clamp_lim)
  %bi1_3 = zext i32 %b1_3 to i64
  %yo1_3 = mul i64 %bi1_3, %M64
  %yi1_3 = add i64 %yo1_3, %row64
  %py1_3 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_3
  store half %mv1_3, ptr addrspace(1) %py1_3, align 2
  br label %sn1_3
sn1_3:
  %b1_4  = add i32 %half, 24
  %ok1_4 = icmp ult i32 %b1_4, %B
  br i1 %ok1_4, label %st1_4, label %sn1_4
st1_4:
  %gv1_4 = extractelement <8 x float> %ga1_out, i32 4
  %uv1_4 = extractelement <8 x float> %ua1_out, i32 4
  %mv1_4 = call half @w8c_swiglu_clamp_f16(float %gv1_4, float %uv1_4, float %clamp_lim)
  %bi1_4 = zext i32 %b1_4 to i64
  %yo1_4 = mul i64 %bi1_4, %M64
  %yi1_4 = add i64 %yo1_4, %row64
  %py1_4 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_4
  store half %mv1_4, ptr addrspace(1) %py1_4, align 2
  br label %sn1_4
sn1_4:
  %b1_5  = add i32 %half, 26
  %ok1_5 = icmp ult i32 %b1_5, %B
  br i1 %ok1_5, label %st1_5, label %sn1_5
st1_5:
  %gv1_5 = extractelement <8 x float> %ga1_out, i32 5
  %uv1_5 = extractelement <8 x float> %ua1_out, i32 5
  %mv1_5 = call half @w8c_swiglu_clamp_f16(float %gv1_5, float %uv1_5, float %clamp_lim)
  %bi1_5 = zext i32 %b1_5 to i64
  %yo1_5 = mul i64 %bi1_5, %M64
  %yi1_5 = add i64 %yo1_5, %row64
  %py1_5 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_5
  store half %mv1_5, ptr addrspace(1) %py1_5, align 2
  br label %sn1_5
sn1_5:
  %b1_6  = add i32 %half, 28
  %ok1_6 = icmp ult i32 %b1_6, %B
  br i1 %ok1_6, label %st1_6, label %sn1_6
st1_6:
  %gv1_6 = extractelement <8 x float> %ga1_out, i32 6
  %uv1_6 = extractelement <8 x float> %ua1_out, i32 6
  %mv1_6 = call half @w8c_swiglu_clamp_f16(float %gv1_6, float %uv1_6, float %clamp_lim)
  %bi1_6 = zext i32 %b1_6 to i64
  %yo1_6 = mul i64 %bi1_6, %M64
  %yi1_6 = add i64 %yo1_6, %row64
  %py1_6 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_6
  store half %mv1_6, ptr addrspace(1) %py1_6, align 2
  br label %sn1_6
sn1_6:
  %b1_7  = add i32 %half, 30
  %ok1_7 = icmp ult i32 %b1_7, %B
  br i1 %ok1_7, label %st1_7, label %sn1_7
st1_7:
  %gv1_7 = extractelement <8 x float> %ga1_out, i32 7
  %uv1_7 = extractelement <8 x float> %ua1_out, i32 7
  %mv1_7 = call half @w8c_swiglu_clamp_f16(float %gv1_7, float %uv1_7, float %clamp_lim)
  %bi1_7 = zext i32 %b1_7 to i64
  %yo1_7 = mul i64 %bi1_7, %M64
  %yi1_7 = add i64 %yo1_7, %row64
  %py1_7 = getelementptr inbounds half, ptr addrspace(1) %mid_out, i64 %yi1_7
  store half %mv1_7, ptr addrspace(1) %py1_7, align 2
  br label %sn1_7
sn1_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_moe_dn_scatter_iq1m_wmma32_f16_w32 — LDS-LUT Vectorized Mega-MoE Dn
; ============================================================================
define amdgpu_kernel void @ds41_moe_dn_scatter_iq1m_wmma32_f16_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y_f32,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %iq1_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 35008
  %tid64   = zext i32 %tid to i64
  br label %lut_ld
lut_ld:
  %li   = phi i32 [ 0, %entry ], [ %li_n, %lut_ld ]
  %li64 = zext i32 %li to i64
  %lsh  = shl i64 %li64, 7
  %lidx = add i64 %lsh, %tid64
  %pls  = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_glb, i64 %lidx
  %lv   = load <4 x i32>, ptr addrspace(1) %pls, align 16
  %pld  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %lidx
  store <4 x i32> %lv, ptr addrspace(3) %pld, align 16
  %li_n = add i32 %li, 1
  %lmo  = icmp ult i32 %li_n, 16
  br i1 %lmo, label %lut_ld, label %lut_done
lut_done:
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %mblk, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mid_u64 = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wa_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mid_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %w_arr   = inttoptr i64 %wa_u64 to ptr addrspace(1)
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
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %mid_in, i64 %x1_off
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi   = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %acc0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %a0_hi_e, %bloop_hi_end ]
  %acc1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %a1_hi_e, %bloop_hi_end ]
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 56
  %blk_hi  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %dhi_qs_v0 = load <4 x i32>, ptr addrspace(1) %blk_hi, align 4
  %dhi_p16   = getelementptr inbounds i8, ptr addrspace(1) %blk_hi, i64 16
  %dhi_qs_v1 = load <4 x i32>, ptr addrspace(1) %dhi_p16, align 4
  %dhi_p32   = getelementptr inbounds i8, ptr addrspace(1) %blk_hi, i64 32
  %dhi_qh_v  = load <4 x i32>, ptr addrspace(1) %dhi_p32, align 4
  %dhi_p48   = getelementptr inbounds i8, ptr addrspace(1) %blk_hi, i64 48
  %dhi_sc_v  = load <2 x i32>, ptr addrspace(1) %dhi_p48, align 4
  %dhi_sclo  = extractelement <2 x i32> %dhi_sc_v, i32 0
  %dhi_schi  = extractelement <2 x i32> %dhi_sc_v, i32 1
  %dhi_s0   = trunc i32 %dhi_sclo to i16
  %dhi_s1r  = lshr i32 %dhi_sclo, 16
  %dhi_s1   = trunc i32 %dhi_s1r to i16
  %dhi_s2   = trunc i32 %dhi_schi to i16
  %dhi_s3r  = lshr i32 %dhi_schi, 16
  %dhi_s3   = trunc i32 %dhi_s3r to i16
  %dhi_u0   = lshr i16 %dhi_s0, 12
  %dhi_u1a  = lshr i16 %dhi_s1, 8
  %dhi_u1   = and i16 %dhi_u1a, 240
  %dhi_u2a  = lshr i16 %dhi_s2, 4
  %dhi_u2   = and i16 %dhi_u2a, 3840
  %dhi_u3   = and i16 %dhi_s3, 61440
  %dhi_t01  = or i16 %dhi_u0, %dhi_u1
  %dhi_t23  = or i16 %dhi_u2, %dhi_u3
  %dhi_dfi  = or i16 %dhi_t01, %dhi_t23
  %dhi_dfh  = bitcast i16 %dhi_dfi to half
  %dhi_d    = fpext half %dhi_dfh to float
  %px0_hi_0 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 0
  %xa0_hi_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_0)
  %px1_hi_0 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 0
  %xa1_hi_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_0)
  %dhi_0_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 0
  %dhi_0_q32  = and i32 %dhi_0_qw, 65535
  %dhi_0_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 0
  %dhi_0_qh32 = and i32 %dhi_0_qhw, 255
  %dhi_0_qs0  = and i32 %dhi_0_q32, 255
  %dhi_0_qh0s = shl i32 %dhi_0_qh32, 8
  %dhi_0_qh0m = and i32 %dhi_0_qh0s, 1792
  %dhi_0_gi0  = or i32 %dhi_0_qs0, %dhi_0_qh0m
  %dhi_0_gi0_64 = zext i32 %dhi_0_gi0 to i64
  %dhi_0_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_0_gi0_64
  %dhi_0_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_0_pg0, align 16
  %dhi_0_gh0  = bitcast <4 x i32> %dhi_0_gr0 to <8 x half>
  %dhi_0_qs1  = lshr i32 %dhi_0_q32, 8
  %dhi_0_qh1s = shl i32 %dhi_0_qh32, 4
  %dhi_0_qh1m = and i32 %dhi_0_qh1s, 1792
  %dhi_0_gi1  = or i32 %dhi_0_qs1, %dhi_0_qh1m
  %dhi_0_gi1_64 = zext i32 %dhi_0_gi1 to i64
  %dhi_0_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_0_gi1_64
  %dhi_0_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_0_pg1, align 16
  %dhi_0_gh1  = bitcast <4 x i32> %dhi_0_gr1 to <8 x half>
  %dhi_0_sc3  = and i32 %dhi_sclo, 7
  %dhi_0_sc2  = shl i32 %dhi_0_sc3, 1
  %dhi_0_sco  = or i32 %dhi_0_sc2, 1
  %dhi_0_scf  = uitofp i32 %dhi_0_sco to float
  %dhi_0_dl   = fmul float %dhi_d, %dhi_0_scf
  %dhi_0_db0  = and i32 %dhi_0_qh32, 8
  %dhi_0_dn0  = icmp ne i32 %dhi_0_db0, 0
  %dhi_0_del0 = select i1 %dhi_0_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_0_bs0  = fmul float %dhi_0_dl, %dhi_0_del0
  %dhi_0_db1  = and i32 %dhi_0_qh32, 128
  %dhi_0_dn1  = icmp ne i32 %dhi_0_db1, 0
  %dhi_0_del1 = select i1 %dhi_0_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_0_bs1  = fmul float %dhi_0_dl, %dhi_0_del1
  %dhi_0_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_0_gh0, float %dhi_0_dl, float %dhi_0_bs0)
  %dhi_0_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_0_gh1, float %dhi_0_dl, float %dhi_0_bs1)
  %wb_hi_0  = shufflevector <8 x half> %dhi_0_w0, <8 x half> %dhi_0_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_0, <16 x half> %wb_hi_0, <8 x float> %acc0_hi)
  %a1_hi_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_0, <16 x half> %wb_hi_0, <8 x float> %acc1_hi)
  %px0_hi_1 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 16
  %xa0_hi_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_1)
  %px1_hi_1 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 16
  %xa1_hi_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_1)
  %dhi_1_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 0
  %dhi_1_q32  = lshr i32 %dhi_1_qw, 16
  %dhi_1_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 0
  %dhi_1_qhr  = lshr i32 %dhi_1_qhw, 8
  %dhi_1_qh32 = and i32 %dhi_1_qhr, 255
  %dhi_1_qs0  = and i32 %dhi_1_q32, 255
  %dhi_1_qh0s = shl i32 %dhi_1_qh32, 8
  %dhi_1_qh0m = and i32 %dhi_1_qh0s, 1792
  %dhi_1_gi0  = or i32 %dhi_1_qs0, %dhi_1_qh0m
  %dhi_1_gi0_64 = zext i32 %dhi_1_gi0 to i64
  %dhi_1_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_1_gi0_64
  %dhi_1_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_1_pg0, align 16
  %dhi_1_gh0  = bitcast <4 x i32> %dhi_1_gr0 to <8 x half>
  %dhi_1_qs1  = lshr i32 %dhi_1_q32, 8
  %dhi_1_qh1s = shl i32 %dhi_1_qh32, 4
  %dhi_1_qh1m = and i32 %dhi_1_qh1s, 1792
  %dhi_1_gi1  = or i32 %dhi_1_qs1, %dhi_1_qh1m
  %dhi_1_gi1_64 = zext i32 %dhi_1_gi1 to i64
  %dhi_1_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_1_gi1_64
  %dhi_1_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_1_pg1, align 16
  %dhi_1_gh1  = bitcast <4 x i32> %dhi_1_gr1 to <8 x half>
  %dhi_1_scr  = lshr i32 %dhi_sclo, 3
  %dhi_1_sc3  = and i32 %dhi_1_scr, 7
  %dhi_1_sc2  = shl i32 %dhi_1_sc3, 1
  %dhi_1_sco  = or i32 %dhi_1_sc2, 1
  %dhi_1_scf  = uitofp i32 %dhi_1_sco to float
  %dhi_1_dl   = fmul float %dhi_d, %dhi_1_scf
  %dhi_1_db0  = and i32 %dhi_1_qh32, 8
  %dhi_1_dn0  = icmp ne i32 %dhi_1_db0, 0
  %dhi_1_del0 = select i1 %dhi_1_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_1_bs0  = fmul float %dhi_1_dl, %dhi_1_del0
  %dhi_1_db1  = and i32 %dhi_1_qh32, 128
  %dhi_1_dn1  = icmp ne i32 %dhi_1_db1, 0
  %dhi_1_del1 = select i1 %dhi_1_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_1_bs1  = fmul float %dhi_1_dl, %dhi_1_del1
  %dhi_1_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_1_gh0, float %dhi_1_dl, float %dhi_1_bs0)
  %dhi_1_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_1_gh1, float %dhi_1_dl, float %dhi_1_bs1)
  %wb_hi_1  = shufflevector <8 x half> %dhi_1_w0, <8 x half> %dhi_1_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_1, <16 x half> %wb_hi_1, <8 x float> %a0_hi_0)
  %a1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_1, <16 x half> %wb_hi_1, <8 x float> %a1_hi_0)
  %px0_hi_2 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 32
  %xa0_hi_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_2)
  %px1_hi_2 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 32
  %xa1_hi_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_2)
  %dhi_2_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 1
  %dhi_2_q32  = and i32 %dhi_2_qw, 65535
  %dhi_2_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 0
  %dhi_2_qhr  = lshr i32 %dhi_2_qhw, 16
  %dhi_2_qh32 = and i32 %dhi_2_qhr, 255
  %dhi_2_qs0  = and i32 %dhi_2_q32, 255
  %dhi_2_qh0s = shl i32 %dhi_2_qh32, 8
  %dhi_2_qh0m = and i32 %dhi_2_qh0s, 1792
  %dhi_2_gi0  = or i32 %dhi_2_qs0, %dhi_2_qh0m
  %dhi_2_gi0_64 = zext i32 %dhi_2_gi0 to i64
  %dhi_2_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_2_gi0_64
  %dhi_2_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_2_pg0, align 16
  %dhi_2_gh0  = bitcast <4 x i32> %dhi_2_gr0 to <8 x half>
  %dhi_2_qs1  = lshr i32 %dhi_2_q32, 8
  %dhi_2_qh1s = shl i32 %dhi_2_qh32, 4
  %dhi_2_qh1m = and i32 %dhi_2_qh1s, 1792
  %dhi_2_gi1  = or i32 %dhi_2_qs1, %dhi_2_qh1m
  %dhi_2_gi1_64 = zext i32 %dhi_2_gi1 to i64
  %dhi_2_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_2_gi1_64
  %dhi_2_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_2_pg1, align 16
  %dhi_2_gh1  = bitcast <4 x i32> %dhi_2_gr1 to <8 x half>
  %dhi_2_scr  = lshr i32 %dhi_sclo, 6
  %dhi_2_sc3  = and i32 %dhi_2_scr, 7
  %dhi_2_sc2  = shl i32 %dhi_2_sc3, 1
  %dhi_2_sco  = or i32 %dhi_2_sc2, 1
  %dhi_2_scf  = uitofp i32 %dhi_2_sco to float
  %dhi_2_dl   = fmul float %dhi_d, %dhi_2_scf
  %dhi_2_db0  = and i32 %dhi_2_qh32, 8
  %dhi_2_dn0  = icmp ne i32 %dhi_2_db0, 0
  %dhi_2_del0 = select i1 %dhi_2_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_2_bs0  = fmul float %dhi_2_dl, %dhi_2_del0
  %dhi_2_db1  = and i32 %dhi_2_qh32, 128
  %dhi_2_dn1  = icmp ne i32 %dhi_2_db1, 0
  %dhi_2_del1 = select i1 %dhi_2_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_2_bs1  = fmul float %dhi_2_dl, %dhi_2_del1
  %dhi_2_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_2_gh0, float %dhi_2_dl, float %dhi_2_bs0)
  %dhi_2_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_2_gh1, float %dhi_2_dl, float %dhi_2_bs1)
  %wb_hi_2  = shufflevector <8 x half> %dhi_2_w0, <8 x half> %dhi_2_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_2, <16 x half> %wb_hi_2, <8 x float> %a0_hi_1)
  %a1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_2, <16 x half> %wb_hi_2, <8 x float> %a1_hi_1)
  %px0_hi_3 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 48
  %xa0_hi_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_3)
  %px1_hi_3 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 48
  %xa1_hi_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_3)
  %dhi_3_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 1
  %dhi_3_q32  = lshr i32 %dhi_3_qw, 16
  %dhi_3_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 0
  %dhi_3_qhr  = lshr i32 %dhi_3_qhw, 24
  %dhi_3_qh32 = and i32 %dhi_3_qhr, 255
  %dhi_3_qs0  = and i32 %dhi_3_q32, 255
  %dhi_3_qh0s = shl i32 %dhi_3_qh32, 8
  %dhi_3_qh0m = and i32 %dhi_3_qh0s, 1792
  %dhi_3_gi0  = or i32 %dhi_3_qs0, %dhi_3_qh0m
  %dhi_3_gi0_64 = zext i32 %dhi_3_gi0 to i64
  %dhi_3_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_3_gi0_64
  %dhi_3_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_3_pg0, align 16
  %dhi_3_gh0  = bitcast <4 x i32> %dhi_3_gr0 to <8 x half>
  %dhi_3_qs1  = lshr i32 %dhi_3_q32, 8
  %dhi_3_qh1s = shl i32 %dhi_3_qh32, 4
  %dhi_3_qh1m = and i32 %dhi_3_qh1s, 1792
  %dhi_3_gi1  = or i32 %dhi_3_qs1, %dhi_3_qh1m
  %dhi_3_gi1_64 = zext i32 %dhi_3_gi1 to i64
  %dhi_3_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_3_gi1_64
  %dhi_3_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_3_pg1, align 16
  %dhi_3_gh1  = bitcast <4 x i32> %dhi_3_gr1 to <8 x half>
  %dhi_3_scr  = lshr i32 %dhi_sclo, 9
  %dhi_3_sc3  = and i32 %dhi_3_scr, 7
  %dhi_3_sc2  = shl i32 %dhi_3_sc3, 1
  %dhi_3_sco  = or i32 %dhi_3_sc2, 1
  %dhi_3_scf  = uitofp i32 %dhi_3_sco to float
  %dhi_3_dl   = fmul float %dhi_d, %dhi_3_scf
  %dhi_3_db0  = and i32 %dhi_3_qh32, 8
  %dhi_3_dn0  = icmp ne i32 %dhi_3_db0, 0
  %dhi_3_del0 = select i1 %dhi_3_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_3_bs0  = fmul float %dhi_3_dl, %dhi_3_del0
  %dhi_3_db1  = and i32 %dhi_3_qh32, 128
  %dhi_3_dn1  = icmp ne i32 %dhi_3_db1, 0
  %dhi_3_del1 = select i1 %dhi_3_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_3_bs1  = fmul float %dhi_3_dl, %dhi_3_del1
  %dhi_3_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_3_gh0, float %dhi_3_dl, float %dhi_3_bs0)
  %dhi_3_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_3_gh1, float %dhi_3_dl, float %dhi_3_bs1)
  %wb_hi_3  = shufflevector <8 x half> %dhi_3_w0, <8 x half> %dhi_3_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_3, <16 x half> %wb_hi_3, <8 x float> %a0_hi_2)
  %a1_hi_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_3, <16 x half> %wb_hi_3, <8 x float> %a1_hi_2)
  %px0_hi_4 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 64
  %xa0_hi_4 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_4)
  %px1_hi_4 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 64
  %xa1_hi_4 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_4)
  %dhi_4_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 2
  %dhi_4_q32  = and i32 %dhi_4_qw, 65535
  %dhi_4_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 1
  %dhi_4_qh32 = and i32 %dhi_4_qhw, 255
  %dhi_4_qs0  = and i32 %dhi_4_q32, 255
  %dhi_4_qh0s = shl i32 %dhi_4_qh32, 8
  %dhi_4_qh0m = and i32 %dhi_4_qh0s, 1792
  %dhi_4_gi0  = or i32 %dhi_4_qs0, %dhi_4_qh0m
  %dhi_4_gi0_64 = zext i32 %dhi_4_gi0 to i64
  %dhi_4_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_4_gi0_64
  %dhi_4_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_4_pg0, align 16
  %dhi_4_gh0  = bitcast <4 x i32> %dhi_4_gr0 to <8 x half>
  %dhi_4_qs1  = lshr i32 %dhi_4_q32, 8
  %dhi_4_qh1s = shl i32 %dhi_4_qh32, 4
  %dhi_4_qh1m = and i32 %dhi_4_qh1s, 1792
  %dhi_4_gi1  = or i32 %dhi_4_qs1, %dhi_4_qh1m
  %dhi_4_gi1_64 = zext i32 %dhi_4_gi1 to i64
  %dhi_4_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_4_gi1_64
  %dhi_4_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_4_pg1, align 16
  %dhi_4_gh1  = bitcast <4 x i32> %dhi_4_gr1 to <8 x half>
  %dhi_4_scr  = lshr i32 %dhi_sclo, 16
  %dhi_4_sc3  = and i32 %dhi_4_scr, 7
  %dhi_4_sc2  = shl i32 %dhi_4_sc3, 1
  %dhi_4_sco  = or i32 %dhi_4_sc2, 1
  %dhi_4_scf  = uitofp i32 %dhi_4_sco to float
  %dhi_4_dl   = fmul float %dhi_d, %dhi_4_scf
  %dhi_4_db0  = and i32 %dhi_4_qh32, 8
  %dhi_4_dn0  = icmp ne i32 %dhi_4_db0, 0
  %dhi_4_del0 = select i1 %dhi_4_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_4_bs0  = fmul float %dhi_4_dl, %dhi_4_del0
  %dhi_4_db1  = and i32 %dhi_4_qh32, 128
  %dhi_4_dn1  = icmp ne i32 %dhi_4_db1, 0
  %dhi_4_del1 = select i1 %dhi_4_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_4_bs1  = fmul float %dhi_4_dl, %dhi_4_del1
  %dhi_4_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_4_gh0, float %dhi_4_dl, float %dhi_4_bs0)
  %dhi_4_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_4_gh1, float %dhi_4_dl, float %dhi_4_bs1)
  %wb_hi_4  = shufflevector <8 x half> %dhi_4_w0, <8 x half> %dhi_4_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_4, <16 x half> %wb_hi_4, <8 x float> %a0_hi_3)
  %a1_hi_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_4, <16 x half> %wb_hi_4, <8 x float> %a1_hi_3)
  %px0_hi_5 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 80
  %xa0_hi_5 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_5)
  %px1_hi_5 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 80
  %xa1_hi_5 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_5)
  %dhi_5_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 2
  %dhi_5_q32  = lshr i32 %dhi_5_qw, 16
  %dhi_5_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 1
  %dhi_5_qhr  = lshr i32 %dhi_5_qhw, 8
  %dhi_5_qh32 = and i32 %dhi_5_qhr, 255
  %dhi_5_qs0  = and i32 %dhi_5_q32, 255
  %dhi_5_qh0s = shl i32 %dhi_5_qh32, 8
  %dhi_5_qh0m = and i32 %dhi_5_qh0s, 1792
  %dhi_5_gi0  = or i32 %dhi_5_qs0, %dhi_5_qh0m
  %dhi_5_gi0_64 = zext i32 %dhi_5_gi0 to i64
  %dhi_5_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_5_gi0_64
  %dhi_5_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_5_pg0, align 16
  %dhi_5_gh0  = bitcast <4 x i32> %dhi_5_gr0 to <8 x half>
  %dhi_5_qs1  = lshr i32 %dhi_5_q32, 8
  %dhi_5_qh1s = shl i32 %dhi_5_qh32, 4
  %dhi_5_qh1m = and i32 %dhi_5_qh1s, 1792
  %dhi_5_gi1  = or i32 %dhi_5_qs1, %dhi_5_qh1m
  %dhi_5_gi1_64 = zext i32 %dhi_5_gi1 to i64
  %dhi_5_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_5_gi1_64
  %dhi_5_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_5_pg1, align 16
  %dhi_5_gh1  = bitcast <4 x i32> %dhi_5_gr1 to <8 x half>
  %dhi_5_scr  = lshr i32 %dhi_sclo, 19
  %dhi_5_sc3  = and i32 %dhi_5_scr, 7
  %dhi_5_sc2  = shl i32 %dhi_5_sc3, 1
  %dhi_5_sco  = or i32 %dhi_5_sc2, 1
  %dhi_5_scf  = uitofp i32 %dhi_5_sco to float
  %dhi_5_dl   = fmul float %dhi_d, %dhi_5_scf
  %dhi_5_db0  = and i32 %dhi_5_qh32, 8
  %dhi_5_dn0  = icmp ne i32 %dhi_5_db0, 0
  %dhi_5_del0 = select i1 %dhi_5_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_5_bs0  = fmul float %dhi_5_dl, %dhi_5_del0
  %dhi_5_db1  = and i32 %dhi_5_qh32, 128
  %dhi_5_dn1  = icmp ne i32 %dhi_5_db1, 0
  %dhi_5_del1 = select i1 %dhi_5_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_5_bs1  = fmul float %dhi_5_dl, %dhi_5_del1
  %dhi_5_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_5_gh0, float %dhi_5_dl, float %dhi_5_bs0)
  %dhi_5_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_5_gh1, float %dhi_5_dl, float %dhi_5_bs1)
  %wb_hi_5  = shufflevector <8 x half> %dhi_5_w0, <8 x half> %dhi_5_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_5, <16 x half> %wb_hi_5, <8 x float> %a0_hi_4)
  %a1_hi_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_5, <16 x half> %wb_hi_5, <8 x float> %a1_hi_4)
  %px0_hi_6 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 96
  %xa0_hi_6 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_6)
  %px1_hi_6 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 96
  %xa1_hi_6 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_6)
  %dhi_6_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 3
  %dhi_6_q32  = and i32 %dhi_6_qw, 65535
  %dhi_6_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 1
  %dhi_6_qhr  = lshr i32 %dhi_6_qhw, 16
  %dhi_6_qh32 = and i32 %dhi_6_qhr, 255
  %dhi_6_qs0  = and i32 %dhi_6_q32, 255
  %dhi_6_qh0s = shl i32 %dhi_6_qh32, 8
  %dhi_6_qh0m = and i32 %dhi_6_qh0s, 1792
  %dhi_6_gi0  = or i32 %dhi_6_qs0, %dhi_6_qh0m
  %dhi_6_gi0_64 = zext i32 %dhi_6_gi0 to i64
  %dhi_6_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_6_gi0_64
  %dhi_6_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_6_pg0, align 16
  %dhi_6_gh0  = bitcast <4 x i32> %dhi_6_gr0 to <8 x half>
  %dhi_6_qs1  = lshr i32 %dhi_6_q32, 8
  %dhi_6_qh1s = shl i32 %dhi_6_qh32, 4
  %dhi_6_qh1m = and i32 %dhi_6_qh1s, 1792
  %dhi_6_gi1  = or i32 %dhi_6_qs1, %dhi_6_qh1m
  %dhi_6_gi1_64 = zext i32 %dhi_6_gi1 to i64
  %dhi_6_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_6_gi1_64
  %dhi_6_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_6_pg1, align 16
  %dhi_6_gh1  = bitcast <4 x i32> %dhi_6_gr1 to <8 x half>
  %dhi_6_scr  = lshr i32 %dhi_sclo, 22
  %dhi_6_sc3  = and i32 %dhi_6_scr, 7
  %dhi_6_sc2  = shl i32 %dhi_6_sc3, 1
  %dhi_6_sco  = or i32 %dhi_6_sc2, 1
  %dhi_6_scf  = uitofp i32 %dhi_6_sco to float
  %dhi_6_dl   = fmul float %dhi_d, %dhi_6_scf
  %dhi_6_db0  = and i32 %dhi_6_qh32, 8
  %dhi_6_dn0  = icmp ne i32 %dhi_6_db0, 0
  %dhi_6_del0 = select i1 %dhi_6_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_6_bs0  = fmul float %dhi_6_dl, %dhi_6_del0
  %dhi_6_db1  = and i32 %dhi_6_qh32, 128
  %dhi_6_dn1  = icmp ne i32 %dhi_6_db1, 0
  %dhi_6_del1 = select i1 %dhi_6_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_6_bs1  = fmul float %dhi_6_dl, %dhi_6_del1
  %dhi_6_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_6_gh0, float %dhi_6_dl, float %dhi_6_bs0)
  %dhi_6_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_6_gh1, float %dhi_6_dl, float %dhi_6_bs1)
  %wb_hi_6  = shufflevector <8 x half> %dhi_6_w0, <8 x half> %dhi_6_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_6, <16 x half> %wb_hi_6, <8 x float> %a0_hi_5)
  %a1_hi_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_6, <16 x half> %wb_hi_6, <8 x float> %a1_hi_5)
  %px0_hi_7 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 112
  %xa0_hi_7 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_7)
  %px1_hi_7 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 112
  %xa1_hi_7 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_7)
  %dhi_7_qw   = extractelement <4 x i32> %dhi_qs_v0, i32 3
  %dhi_7_q32  = lshr i32 %dhi_7_qw, 16
  %dhi_7_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 1
  %dhi_7_qhr  = lshr i32 %dhi_7_qhw, 24
  %dhi_7_qh32 = and i32 %dhi_7_qhr, 255
  %dhi_7_qs0  = and i32 %dhi_7_q32, 255
  %dhi_7_qh0s = shl i32 %dhi_7_qh32, 8
  %dhi_7_qh0m = and i32 %dhi_7_qh0s, 1792
  %dhi_7_gi0  = or i32 %dhi_7_qs0, %dhi_7_qh0m
  %dhi_7_gi0_64 = zext i32 %dhi_7_gi0 to i64
  %dhi_7_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_7_gi0_64
  %dhi_7_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_7_pg0, align 16
  %dhi_7_gh0  = bitcast <4 x i32> %dhi_7_gr0 to <8 x half>
  %dhi_7_qs1  = lshr i32 %dhi_7_q32, 8
  %dhi_7_qh1s = shl i32 %dhi_7_qh32, 4
  %dhi_7_qh1m = and i32 %dhi_7_qh1s, 1792
  %dhi_7_gi1  = or i32 %dhi_7_qs1, %dhi_7_qh1m
  %dhi_7_gi1_64 = zext i32 %dhi_7_gi1 to i64
  %dhi_7_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_7_gi1_64
  %dhi_7_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_7_pg1, align 16
  %dhi_7_gh1  = bitcast <4 x i32> %dhi_7_gr1 to <8 x half>
  %dhi_7_scr  = lshr i32 %dhi_sclo, 25
  %dhi_7_sc3  = and i32 %dhi_7_scr, 7
  %dhi_7_sc2  = shl i32 %dhi_7_sc3, 1
  %dhi_7_sco  = or i32 %dhi_7_sc2, 1
  %dhi_7_scf  = uitofp i32 %dhi_7_sco to float
  %dhi_7_dl   = fmul float %dhi_d, %dhi_7_scf
  %dhi_7_db0  = and i32 %dhi_7_qh32, 8
  %dhi_7_dn0  = icmp ne i32 %dhi_7_db0, 0
  %dhi_7_del0 = select i1 %dhi_7_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_7_bs0  = fmul float %dhi_7_dl, %dhi_7_del0
  %dhi_7_db1  = and i32 %dhi_7_qh32, 128
  %dhi_7_dn1  = icmp ne i32 %dhi_7_db1, 0
  %dhi_7_del1 = select i1 %dhi_7_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_7_bs1  = fmul float %dhi_7_dl, %dhi_7_del1
  %dhi_7_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_7_gh0, float %dhi_7_dl, float %dhi_7_bs0)
  %dhi_7_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_7_gh1, float %dhi_7_dl, float %dhi_7_bs1)
  %wb_hi_7  = shufflevector <8 x half> %dhi_7_w0, <8 x half> %dhi_7_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_7, <16 x half> %wb_hi_7, <8 x float> %a0_hi_6)
  %a1_hi_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_7, <16 x half> %wb_hi_7, <8 x float> %a1_hi_6)
  %px0_hi_8 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 128
  %xa0_hi_8 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_8)
  %px1_hi_8 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 128
  %xa1_hi_8 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_8)
  %dhi_8_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 0
  %dhi_8_q32  = and i32 %dhi_8_qw, 65535
  %dhi_8_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 2
  %dhi_8_qh32 = and i32 %dhi_8_qhw, 255
  %dhi_8_qs0  = and i32 %dhi_8_q32, 255
  %dhi_8_qh0s = shl i32 %dhi_8_qh32, 8
  %dhi_8_qh0m = and i32 %dhi_8_qh0s, 1792
  %dhi_8_gi0  = or i32 %dhi_8_qs0, %dhi_8_qh0m
  %dhi_8_gi0_64 = zext i32 %dhi_8_gi0 to i64
  %dhi_8_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_8_gi0_64
  %dhi_8_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_8_pg0, align 16
  %dhi_8_gh0  = bitcast <4 x i32> %dhi_8_gr0 to <8 x half>
  %dhi_8_qs1  = lshr i32 %dhi_8_q32, 8
  %dhi_8_qh1s = shl i32 %dhi_8_qh32, 4
  %dhi_8_qh1m = and i32 %dhi_8_qh1s, 1792
  %dhi_8_gi1  = or i32 %dhi_8_qs1, %dhi_8_qh1m
  %dhi_8_gi1_64 = zext i32 %dhi_8_gi1 to i64
  %dhi_8_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_8_gi1_64
  %dhi_8_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_8_pg1, align 16
  %dhi_8_gh1  = bitcast <4 x i32> %dhi_8_gr1 to <8 x half>
  %dhi_8_sc3  = and i32 %dhi_schi, 7
  %dhi_8_sc2  = shl i32 %dhi_8_sc3, 1
  %dhi_8_sco  = or i32 %dhi_8_sc2, 1
  %dhi_8_scf  = uitofp i32 %dhi_8_sco to float
  %dhi_8_dl   = fmul float %dhi_d, %dhi_8_scf
  %dhi_8_db0  = and i32 %dhi_8_qh32, 8
  %dhi_8_dn0  = icmp ne i32 %dhi_8_db0, 0
  %dhi_8_del0 = select i1 %dhi_8_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_8_bs0  = fmul float %dhi_8_dl, %dhi_8_del0
  %dhi_8_db1  = and i32 %dhi_8_qh32, 128
  %dhi_8_dn1  = icmp ne i32 %dhi_8_db1, 0
  %dhi_8_del1 = select i1 %dhi_8_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_8_bs1  = fmul float %dhi_8_dl, %dhi_8_del1
  %dhi_8_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_8_gh0, float %dhi_8_dl, float %dhi_8_bs0)
  %dhi_8_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_8_gh1, float %dhi_8_dl, float %dhi_8_bs1)
  %wb_hi_8  = shufflevector <8 x half> %dhi_8_w0, <8 x half> %dhi_8_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_8, <16 x half> %wb_hi_8, <8 x float> %a0_hi_7)
  %a1_hi_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_8, <16 x half> %wb_hi_8, <8 x float> %a1_hi_7)
  %px0_hi_9 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 144
  %xa0_hi_9 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_9)
  %px1_hi_9 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 144
  %xa1_hi_9 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_9)
  %dhi_9_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 0
  %dhi_9_q32  = lshr i32 %dhi_9_qw, 16
  %dhi_9_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 2
  %dhi_9_qhr  = lshr i32 %dhi_9_qhw, 8
  %dhi_9_qh32 = and i32 %dhi_9_qhr, 255
  %dhi_9_qs0  = and i32 %dhi_9_q32, 255
  %dhi_9_qh0s = shl i32 %dhi_9_qh32, 8
  %dhi_9_qh0m = and i32 %dhi_9_qh0s, 1792
  %dhi_9_gi0  = or i32 %dhi_9_qs0, %dhi_9_qh0m
  %dhi_9_gi0_64 = zext i32 %dhi_9_gi0 to i64
  %dhi_9_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_9_gi0_64
  %dhi_9_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_9_pg0, align 16
  %dhi_9_gh0  = bitcast <4 x i32> %dhi_9_gr0 to <8 x half>
  %dhi_9_qs1  = lshr i32 %dhi_9_q32, 8
  %dhi_9_qh1s = shl i32 %dhi_9_qh32, 4
  %dhi_9_qh1m = and i32 %dhi_9_qh1s, 1792
  %dhi_9_gi1  = or i32 %dhi_9_qs1, %dhi_9_qh1m
  %dhi_9_gi1_64 = zext i32 %dhi_9_gi1 to i64
  %dhi_9_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_9_gi1_64
  %dhi_9_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_9_pg1, align 16
  %dhi_9_gh1  = bitcast <4 x i32> %dhi_9_gr1 to <8 x half>
  %dhi_9_scr  = lshr i32 %dhi_schi, 3
  %dhi_9_sc3  = and i32 %dhi_9_scr, 7
  %dhi_9_sc2  = shl i32 %dhi_9_sc3, 1
  %dhi_9_sco  = or i32 %dhi_9_sc2, 1
  %dhi_9_scf  = uitofp i32 %dhi_9_sco to float
  %dhi_9_dl   = fmul float %dhi_d, %dhi_9_scf
  %dhi_9_db0  = and i32 %dhi_9_qh32, 8
  %dhi_9_dn0  = icmp ne i32 %dhi_9_db0, 0
  %dhi_9_del0 = select i1 %dhi_9_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_9_bs0  = fmul float %dhi_9_dl, %dhi_9_del0
  %dhi_9_db1  = and i32 %dhi_9_qh32, 128
  %dhi_9_dn1  = icmp ne i32 %dhi_9_db1, 0
  %dhi_9_del1 = select i1 %dhi_9_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_9_bs1  = fmul float %dhi_9_dl, %dhi_9_del1
  %dhi_9_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_9_gh0, float %dhi_9_dl, float %dhi_9_bs0)
  %dhi_9_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_9_gh1, float %dhi_9_dl, float %dhi_9_bs1)
  %wb_hi_9  = shufflevector <8 x half> %dhi_9_w0, <8 x half> %dhi_9_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_9, <16 x half> %wb_hi_9, <8 x float> %a0_hi_8)
  %a1_hi_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_9, <16 x half> %wb_hi_9, <8 x float> %a1_hi_8)
  %px0_hi_10 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 160
  %xa0_hi_10 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_10)
  %px1_hi_10 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 160
  %xa1_hi_10 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_10)
  %dhi_10_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 1
  %dhi_10_q32  = and i32 %dhi_10_qw, 65535
  %dhi_10_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 2
  %dhi_10_qhr  = lshr i32 %dhi_10_qhw, 16
  %dhi_10_qh32 = and i32 %dhi_10_qhr, 255
  %dhi_10_qs0  = and i32 %dhi_10_q32, 255
  %dhi_10_qh0s = shl i32 %dhi_10_qh32, 8
  %dhi_10_qh0m = and i32 %dhi_10_qh0s, 1792
  %dhi_10_gi0  = or i32 %dhi_10_qs0, %dhi_10_qh0m
  %dhi_10_gi0_64 = zext i32 %dhi_10_gi0 to i64
  %dhi_10_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_10_gi0_64
  %dhi_10_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_10_pg0, align 16
  %dhi_10_gh0  = bitcast <4 x i32> %dhi_10_gr0 to <8 x half>
  %dhi_10_qs1  = lshr i32 %dhi_10_q32, 8
  %dhi_10_qh1s = shl i32 %dhi_10_qh32, 4
  %dhi_10_qh1m = and i32 %dhi_10_qh1s, 1792
  %dhi_10_gi1  = or i32 %dhi_10_qs1, %dhi_10_qh1m
  %dhi_10_gi1_64 = zext i32 %dhi_10_gi1 to i64
  %dhi_10_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_10_gi1_64
  %dhi_10_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_10_pg1, align 16
  %dhi_10_gh1  = bitcast <4 x i32> %dhi_10_gr1 to <8 x half>
  %dhi_10_scr  = lshr i32 %dhi_schi, 6
  %dhi_10_sc3  = and i32 %dhi_10_scr, 7
  %dhi_10_sc2  = shl i32 %dhi_10_sc3, 1
  %dhi_10_sco  = or i32 %dhi_10_sc2, 1
  %dhi_10_scf  = uitofp i32 %dhi_10_sco to float
  %dhi_10_dl   = fmul float %dhi_d, %dhi_10_scf
  %dhi_10_db0  = and i32 %dhi_10_qh32, 8
  %dhi_10_dn0  = icmp ne i32 %dhi_10_db0, 0
  %dhi_10_del0 = select i1 %dhi_10_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_10_bs0  = fmul float %dhi_10_dl, %dhi_10_del0
  %dhi_10_db1  = and i32 %dhi_10_qh32, 128
  %dhi_10_dn1  = icmp ne i32 %dhi_10_db1, 0
  %dhi_10_del1 = select i1 %dhi_10_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_10_bs1  = fmul float %dhi_10_dl, %dhi_10_del1
  %dhi_10_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_10_gh0, float %dhi_10_dl, float %dhi_10_bs0)
  %dhi_10_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_10_gh1, float %dhi_10_dl, float %dhi_10_bs1)
  %wb_hi_10  = shufflevector <8 x half> %dhi_10_w0, <8 x half> %dhi_10_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_10, <16 x half> %wb_hi_10, <8 x float> %a0_hi_9)
  %a1_hi_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_10, <16 x half> %wb_hi_10, <8 x float> %a1_hi_9)
  %px0_hi_11 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 176
  %xa0_hi_11 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_11)
  %px1_hi_11 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 176
  %xa1_hi_11 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_11)
  %dhi_11_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 1
  %dhi_11_q32  = lshr i32 %dhi_11_qw, 16
  %dhi_11_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 2
  %dhi_11_qhr  = lshr i32 %dhi_11_qhw, 24
  %dhi_11_qh32 = and i32 %dhi_11_qhr, 255
  %dhi_11_qs0  = and i32 %dhi_11_q32, 255
  %dhi_11_qh0s = shl i32 %dhi_11_qh32, 8
  %dhi_11_qh0m = and i32 %dhi_11_qh0s, 1792
  %dhi_11_gi0  = or i32 %dhi_11_qs0, %dhi_11_qh0m
  %dhi_11_gi0_64 = zext i32 %dhi_11_gi0 to i64
  %dhi_11_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_11_gi0_64
  %dhi_11_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_11_pg0, align 16
  %dhi_11_gh0  = bitcast <4 x i32> %dhi_11_gr0 to <8 x half>
  %dhi_11_qs1  = lshr i32 %dhi_11_q32, 8
  %dhi_11_qh1s = shl i32 %dhi_11_qh32, 4
  %dhi_11_qh1m = and i32 %dhi_11_qh1s, 1792
  %dhi_11_gi1  = or i32 %dhi_11_qs1, %dhi_11_qh1m
  %dhi_11_gi1_64 = zext i32 %dhi_11_gi1 to i64
  %dhi_11_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_11_gi1_64
  %dhi_11_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_11_pg1, align 16
  %dhi_11_gh1  = bitcast <4 x i32> %dhi_11_gr1 to <8 x half>
  %dhi_11_scr  = lshr i32 %dhi_schi, 9
  %dhi_11_sc3  = and i32 %dhi_11_scr, 7
  %dhi_11_sc2  = shl i32 %dhi_11_sc3, 1
  %dhi_11_sco  = or i32 %dhi_11_sc2, 1
  %dhi_11_scf  = uitofp i32 %dhi_11_sco to float
  %dhi_11_dl   = fmul float %dhi_d, %dhi_11_scf
  %dhi_11_db0  = and i32 %dhi_11_qh32, 8
  %dhi_11_dn0  = icmp ne i32 %dhi_11_db0, 0
  %dhi_11_del0 = select i1 %dhi_11_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_11_bs0  = fmul float %dhi_11_dl, %dhi_11_del0
  %dhi_11_db1  = and i32 %dhi_11_qh32, 128
  %dhi_11_dn1  = icmp ne i32 %dhi_11_db1, 0
  %dhi_11_del1 = select i1 %dhi_11_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_11_bs1  = fmul float %dhi_11_dl, %dhi_11_del1
  %dhi_11_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_11_gh0, float %dhi_11_dl, float %dhi_11_bs0)
  %dhi_11_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_11_gh1, float %dhi_11_dl, float %dhi_11_bs1)
  %wb_hi_11  = shufflevector <8 x half> %dhi_11_w0, <8 x half> %dhi_11_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_11, <16 x half> %wb_hi_11, <8 x float> %a0_hi_10)
  %a1_hi_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_11, <16 x half> %wb_hi_11, <8 x float> %a1_hi_10)
  %px0_hi_12 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 192
  %xa0_hi_12 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_12)
  %px1_hi_12 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 192
  %xa1_hi_12 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_12)
  %dhi_12_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 2
  %dhi_12_q32  = and i32 %dhi_12_qw, 65535
  %dhi_12_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 3
  %dhi_12_qh32 = and i32 %dhi_12_qhw, 255
  %dhi_12_qs0  = and i32 %dhi_12_q32, 255
  %dhi_12_qh0s = shl i32 %dhi_12_qh32, 8
  %dhi_12_qh0m = and i32 %dhi_12_qh0s, 1792
  %dhi_12_gi0  = or i32 %dhi_12_qs0, %dhi_12_qh0m
  %dhi_12_gi0_64 = zext i32 %dhi_12_gi0 to i64
  %dhi_12_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_12_gi0_64
  %dhi_12_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_12_pg0, align 16
  %dhi_12_gh0  = bitcast <4 x i32> %dhi_12_gr0 to <8 x half>
  %dhi_12_qs1  = lshr i32 %dhi_12_q32, 8
  %dhi_12_qh1s = shl i32 %dhi_12_qh32, 4
  %dhi_12_qh1m = and i32 %dhi_12_qh1s, 1792
  %dhi_12_gi1  = or i32 %dhi_12_qs1, %dhi_12_qh1m
  %dhi_12_gi1_64 = zext i32 %dhi_12_gi1 to i64
  %dhi_12_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_12_gi1_64
  %dhi_12_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_12_pg1, align 16
  %dhi_12_gh1  = bitcast <4 x i32> %dhi_12_gr1 to <8 x half>
  %dhi_12_scr  = lshr i32 %dhi_schi, 16
  %dhi_12_sc3  = and i32 %dhi_12_scr, 7
  %dhi_12_sc2  = shl i32 %dhi_12_sc3, 1
  %dhi_12_sco  = or i32 %dhi_12_sc2, 1
  %dhi_12_scf  = uitofp i32 %dhi_12_sco to float
  %dhi_12_dl   = fmul float %dhi_d, %dhi_12_scf
  %dhi_12_db0  = and i32 %dhi_12_qh32, 8
  %dhi_12_dn0  = icmp ne i32 %dhi_12_db0, 0
  %dhi_12_del0 = select i1 %dhi_12_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_12_bs0  = fmul float %dhi_12_dl, %dhi_12_del0
  %dhi_12_db1  = and i32 %dhi_12_qh32, 128
  %dhi_12_dn1  = icmp ne i32 %dhi_12_db1, 0
  %dhi_12_del1 = select i1 %dhi_12_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_12_bs1  = fmul float %dhi_12_dl, %dhi_12_del1
  %dhi_12_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_12_gh0, float %dhi_12_dl, float %dhi_12_bs0)
  %dhi_12_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_12_gh1, float %dhi_12_dl, float %dhi_12_bs1)
  %wb_hi_12  = shufflevector <8 x half> %dhi_12_w0, <8 x half> %dhi_12_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_12, <16 x half> %wb_hi_12, <8 x float> %a0_hi_11)
  %a1_hi_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_12, <16 x half> %wb_hi_12, <8 x float> %a1_hi_11)
  %px0_hi_13 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 208
  %xa0_hi_13 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_13)
  %px1_hi_13 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 208
  %xa1_hi_13 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_13)
  %dhi_13_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 2
  %dhi_13_q32  = lshr i32 %dhi_13_qw, 16
  %dhi_13_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 3
  %dhi_13_qhr  = lshr i32 %dhi_13_qhw, 8
  %dhi_13_qh32 = and i32 %dhi_13_qhr, 255
  %dhi_13_qs0  = and i32 %dhi_13_q32, 255
  %dhi_13_qh0s = shl i32 %dhi_13_qh32, 8
  %dhi_13_qh0m = and i32 %dhi_13_qh0s, 1792
  %dhi_13_gi0  = or i32 %dhi_13_qs0, %dhi_13_qh0m
  %dhi_13_gi0_64 = zext i32 %dhi_13_gi0 to i64
  %dhi_13_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_13_gi0_64
  %dhi_13_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_13_pg0, align 16
  %dhi_13_gh0  = bitcast <4 x i32> %dhi_13_gr0 to <8 x half>
  %dhi_13_qs1  = lshr i32 %dhi_13_q32, 8
  %dhi_13_qh1s = shl i32 %dhi_13_qh32, 4
  %dhi_13_qh1m = and i32 %dhi_13_qh1s, 1792
  %dhi_13_gi1  = or i32 %dhi_13_qs1, %dhi_13_qh1m
  %dhi_13_gi1_64 = zext i32 %dhi_13_gi1 to i64
  %dhi_13_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_13_gi1_64
  %dhi_13_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_13_pg1, align 16
  %dhi_13_gh1  = bitcast <4 x i32> %dhi_13_gr1 to <8 x half>
  %dhi_13_scr  = lshr i32 %dhi_schi, 19
  %dhi_13_sc3  = and i32 %dhi_13_scr, 7
  %dhi_13_sc2  = shl i32 %dhi_13_sc3, 1
  %dhi_13_sco  = or i32 %dhi_13_sc2, 1
  %dhi_13_scf  = uitofp i32 %dhi_13_sco to float
  %dhi_13_dl   = fmul float %dhi_d, %dhi_13_scf
  %dhi_13_db0  = and i32 %dhi_13_qh32, 8
  %dhi_13_dn0  = icmp ne i32 %dhi_13_db0, 0
  %dhi_13_del0 = select i1 %dhi_13_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_13_bs0  = fmul float %dhi_13_dl, %dhi_13_del0
  %dhi_13_db1  = and i32 %dhi_13_qh32, 128
  %dhi_13_dn1  = icmp ne i32 %dhi_13_db1, 0
  %dhi_13_del1 = select i1 %dhi_13_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_13_bs1  = fmul float %dhi_13_dl, %dhi_13_del1
  %dhi_13_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_13_gh0, float %dhi_13_dl, float %dhi_13_bs0)
  %dhi_13_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_13_gh1, float %dhi_13_dl, float %dhi_13_bs1)
  %wb_hi_13  = shufflevector <8 x half> %dhi_13_w0, <8 x half> %dhi_13_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_13, <16 x half> %wb_hi_13, <8 x float> %a0_hi_12)
  %a1_hi_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_13, <16 x half> %wb_hi_13, <8 x float> %a1_hi_12)
  %px0_hi_14 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 224
  %xa0_hi_14 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_14)
  %px1_hi_14 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 224
  %xa1_hi_14 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_14)
  %dhi_14_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 3
  %dhi_14_q32  = and i32 %dhi_14_qw, 65535
  %dhi_14_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 3
  %dhi_14_qhr  = lshr i32 %dhi_14_qhw, 16
  %dhi_14_qh32 = and i32 %dhi_14_qhr, 255
  %dhi_14_qs0  = and i32 %dhi_14_q32, 255
  %dhi_14_qh0s = shl i32 %dhi_14_qh32, 8
  %dhi_14_qh0m = and i32 %dhi_14_qh0s, 1792
  %dhi_14_gi0  = or i32 %dhi_14_qs0, %dhi_14_qh0m
  %dhi_14_gi0_64 = zext i32 %dhi_14_gi0 to i64
  %dhi_14_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_14_gi0_64
  %dhi_14_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_14_pg0, align 16
  %dhi_14_gh0  = bitcast <4 x i32> %dhi_14_gr0 to <8 x half>
  %dhi_14_qs1  = lshr i32 %dhi_14_q32, 8
  %dhi_14_qh1s = shl i32 %dhi_14_qh32, 4
  %dhi_14_qh1m = and i32 %dhi_14_qh1s, 1792
  %dhi_14_gi1  = or i32 %dhi_14_qs1, %dhi_14_qh1m
  %dhi_14_gi1_64 = zext i32 %dhi_14_gi1 to i64
  %dhi_14_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_14_gi1_64
  %dhi_14_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_14_pg1, align 16
  %dhi_14_gh1  = bitcast <4 x i32> %dhi_14_gr1 to <8 x half>
  %dhi_14_scr  = lshr i32 %dhi_schi, 22
  %dhi_14_sc3  = and i32 %dhi_14_scr, 7
  %dhi_14_sc2  = shl i32 %dhi_14_sc3, 1
  %dhi_14_sco  = or i32 %dhi_14_sc2, 1
  %dhi_14_scf  = uitofp i32 %dhi_14_sco to float
  %dhi_14_dl   = fmul float %dhi_d, %dhi_14_scf
  %dhi_14_db0  = and i32 %dhi_14_qh32, 8
  %dhi_14_dn0  = icmp ne i32 %dhi_14_db0, 0
  %dhi_14_del0 = select i1 %dhi_14_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_14_bs0  = fmul float %dhi_14_dl, %dhi_14_del0
  %dhi_14_db1  = and i32 %dhi_14_qh32, 128
  %dhi_14_dn1  = icmp ne i32 %dhi_14_db1, 0
  %dhi_14_del1 = select i1 %dhi_14_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_14_bs1  = fmul float %dhi_14_dl, %dhi_14_del1
  %dhi_14_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_14_gh0, float %dhi_14_dl, float %dhi_14_bs0)
  %dhi_14_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_14_gh1, float %dhi_14_dl, float %dhi_14_bs1)
  %wb_hi_14  = shufflevector <8 x half> %dhi_14_w0, <8 x half> %dhi_14_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_14, <16 x half> %wb_hi_14, <8 x float> %a0_hi_13)
  %a1_hi_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_14, <16 x half> %wb_hi_14, <8 x float> %a1_hi_13)
  %px0_hi_15 = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 240
  %xa0_hi_15 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_hi_15)
  %px1_hi_15 = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 240
  %xa1_hi_15 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_hi_15)
  %dhi_15_qw   = extractelement <4 x i32> %dhi_qs_v1, i32 3
  %dhi_15_q32  = lshr i32 %dhi_15_qw, 16
  %dhi_15_qhw  = extractelement <4 x i32> %dhi_qh_v, i32 3
  %dhi_15_qhr  = lshr i32 %dhi_15_qhw, 24
  %dhi_15_qh32 = and i32 %dhi_15_qhr, 255
  %dhi_15_qs0  = and i32 %dhi_15_q32, 255
  %dhi_15_qh0s = shl i32 %dhi_15_qh32, 8
  %dhi_15_qh0m = and i32 %dhi_15_qh0s, 1792
  %dhi_15_gi0  = or i32 %dhi_15_qs0, %dhi_15_qh0m
  %dhi_15_gi0_64 = zext i32 %dhi_15_gi0 to i64
  %dhi_15_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_15_gi0_64
  %dhi_15_gr0  = load <4 x i32>, ptr addrspace(3) %dhi_15_pg0, align 16
  %dhi_15_gh0  = bitcast <4 x i32> %dhi_15_gr0 to <8 x half>
  %dhi_15_qs1  = lshr i32 %dhi_15_q32, 8
  %dhi_15_qh1s = shl i32 %dhi_15_qh32, 4
  %dhi_15_qh1m = and i32 %dhi_15_qh1s, 1792
  %dhi_15_gi1  = or i32 %dhi_15_qs1, %dhi_15_qh1m
  %dhi_15_gi1_64 = zext i32 %dhi_15_gi1 to i64
  %dhi_15_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dhi_15_gi1_64
  %dhi_15_gr1  = load <4 x i32>, ptr addrspace(3) %dhi_15_pg1, align 16
  %dhi_15_gh1  = bitcast <4 x i32> %dhi_15_gr1 to <8 x half>
  %dhi_15_scr  = lshr i32 %dhi_schi, 25
  %dhi_15_sc3  = and i32 %dhi_15_scr, 7
  %dhi_15_sc2  = shl i32 %dhi_15_sc3, 1
  %dhi_15_sco  = or i32 %dhi_15_sc2, 1
  %dhi_15_scf  = uitofp i32 %dhi_15_sco to float
  %dhi_15_dl   = fmul float %dhi_d, %dhi_15_scf
  %dhi_15_db0  = and i32 %dhi_15_qh32, 8
  %dhi_15_dn0  = icmp ne i32 %dhi_15_db0, 0
  %dhi_15_del0 = select i1 %dhi_15_dn0, float -1.250000e-01, float 1.250000e-01
  %dhi_15_bs0  = fmul float %dhi_15_dl, %dhi_15_del0
  %dhi_15_db1  = and i32 %dhi_15_qh32, 128
  %dhi_15_dn1  = icmp ne i32 %dhi_15_db1, 0
  %dhi_15_del1 = select i1 %dhi_15_dn1, float -1.250000e-01, float 1.250000e-01
  %dhi_15_bs1  = fmul float %dhi_15_dl, %dhi_15_del1
  %dhi_15_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_15_gh0, float %dhi_15_dl, float %dhi_15_bs0)
  %dhi_15_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dhi_15_gh1, float %dhi_15_dl, float %dhi_15_bs1)
  %wb_hi_15  = shufflevector <8 x half> %dhi_15_w0, <8 x half> %dhi_15_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_hi_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_hi_15, <16 x half> %wb_hi_15, <8 x float> %a0_hi_14)
  %a1_hi_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_hi_15, <16 x half> %wb_hi_15, <8 x float> %a1_hi_14)
  br label %bloop_hi_end
bloop_hi_end:
  %a0_hi_e = bitcast <8 x float> %a0_hi_15 to <8 x float>
  %a1_hi_e = bitcast <8 x float> %a1_hi_15 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  %mo_hi   = icmp ult i32 %bi_hi_n, %nb
  br i1 %mo_hi, label %bloop_hi, label %epilogue

bloop_lo:
  %bi_lo   = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %acc0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %a0_lo_e, %bloop_lo_end ]
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 56
  %blk_lo  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %dlo_qs_v0 = load <4 x i32>, ptr addrspace(1) %blk_lo, align 4
  %dlo_p16   = getelementptr inbounds i8, ptr addrspace(1) %blk_lo, i64 16
  %dlo_qs_v1 = load <4 x i32>, ptr addrspace(1) %dlo_p16, align 4
  %dlo_p32   = getelementptr inbounds i8, ptr addrspace(1) %blk_lo, i64 32
  %dlo_qh_v  = load <4 x i32>, ptr addrspace(1) %dlo_p32, align 4
  %dlo_p48   = getelementptr inbounds i8, ptr addrspace(1) %blk_lo, i64 48
  %dlo_sc_v  = load <2 x i32>, ptr addrspace(1) %dlo_p48, align 4
  %dlo_sclo  = extractelement <2 x i32> %dlo_sc_v, i32 0
  %dlo_schi  = extractelement <2 x i32> %dlo_sc_v, i32 1
  %dlo_s0   = trunc i32 %dlo_sclo to i16
  %dlo_s1r  = lshr i32 %dlo_sclo, 16
  %dlo_s1   = trunc i32 %dlo_s1r to i16
  %dlo_s2   = trunc i32 %dlo_schi to i16
  %dlo_s3r  = lshr i32 %dlo_schi, 16
  %dlo_s3   = trunc i32 %dlo_s3r to i16
  %dlo_u0   = lshr i16 %dlo_s0, 12
  %dlo_u1a  = lshr i16 %dlo_s1, 8
  %dlo_u1   = and i16 %dlo_u1a, 240
  %dlo_u2a  = lshr i16 %dlo_s2, 4
  %dlo_u2   = and i16 %dlo_u2a, 3840
  %dlo_u3   = and i16 %dlo_s3, 61440
  %dlo_t01  = or i16 %dlo_u0, %dlo_u1
  %dlo_t23  = or i16 %dlo_u2, %dlo_u3
  %dlo_dfi  = or i16 %dlo_t01, %dlo_t23
  %dlo_dfh  = bitcast i16 %dlo_dfi to half
  %dlo_d    = fpext half %dlo_dfh to float
  %px0_lo_0 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 0
  %xa0_lo_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_0)
  %dlo_0_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 0
  %dlo_0_q32  = and i32 %dlo_0_qw, 65535
  %dlo_0_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 0
  %dlo_0_qh32 = and i32 %dlo_0_qhw, 255
  %dlo_0_qs0  = and i32 %dlo_0_q32, 255
  %dlo_0_qh0s = shl i32 %dlo_0_qh32, 8
  %dlo_0_qh0m = and i32 %dlo_0_qh0s, 1792
  %dlo_0_gi0  = or i32 %dlo_0_qs0, %dlo_0_qh0m
  %dlo_0_gi0_64 = zext i32 %dlo_0_gi0 to i64
  %dlo_0_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_0_gi0_64
  %dlo_0_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_0_pg0, align 16
  %dlo_0_gh0  = bitcast <4 x i32> %dlo_0_gr0 to <8 x half>
  %dlo_0_qs1  = lshr i32 %dlo_0_q32, 8
  %dlo_0_qh1s = shl i32 %dlo_0_qh32, 4
  %dlo_0_qh1m = and i32 %dlo_0_qh1s, 1792
  %dlo_0_gi1  = or i32 %dlo_0_qs1, %dlo_0_qh1m
  %dlo_0_gi1_64 = zext i32 %dlo_0_gi1 to i64
  %dlo_0_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_0_gi1_64
  %dlo_0_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_0_pg1, align 16
  %dlo_0_gh1  = bitcast <4 x i32> %dlo_0_gr1 to <8 x half>
  %dlo_0_sc3  = and i32 %dlo_sclo, 7
  %dlo_0_sc2  = shl i32 %dlo_0_sc3, 1
  %dlo_0_sco  = or i32 %dlo_0_sc2, 1
  %dlo_0_scf  = uitofp i32 %dlo_0_sco to float
  %dlo_0_dl   = fmul float %dlo_d, %dlo_0_scf
  %dlo_0_db0  = and i32 %dlo_0_qh32, 8
  %dlo_0_dn0  = icmp ne i32 %dlo_0_db0, 0
  %dlo_0_del0 = select i1 %dlo_0_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_0_bs0  = fmul float %dlo_0_dl, %dlo_0_del0
  %dlo_0_db1  = and i32 %dlo_0_qh32, 128
  %dlo_0_dn1  = icmp ne i32 %dlo_0_db1, 0
  %dlo_0_del1 = select i1 %dlo_0_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_0_bs1  = fmul float %dlo_0_dl, %dlo_0_del1
  %dlo_0_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_0_gh0, float %dlo_0_dl, float %dlo_0_bs0)
  %dlo_0_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_0_gh1, float %dlo_0_dl, float %dlo_0_bs1)
  %wb_lo_0  = shufflevector <8 x half> %dlo_0_w0, <8 x half> %dlo_0_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_0, <16 x half> %wb_lo_0, <8 x float> %acc0_lo)
  %px0_lo_1 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 16
  %xa0_lo_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_1)
  %dlo_1_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 0
  %dlo_1_q32  = lshr i32 %dlo_1_qw, 16
  %dlo_1_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 0
  %dlo_1_qhr  = lshr i32 %dlo_1_qhw, 8
  %dlo_1_qh32 = and i32 %dlo_1_qhr, 255
  %dlo_1_qs0  = and i32 %dlo_1_q32, 255
  %dlo_1_qh0s = shl i32 %dlo_1_qh32, 8
  %dlo_1_qh0m = and i32 %dlo_1_qh0s, 1792
  %dlo_1_gi0  = or i32 %dlo_1_qs0, %dlo_1_qh0m
  %dlo_1_gi0_64 = zext i32 %dlo_1_gi0 to i64
  %dlo_1_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_1_gi0_64
  %dlo_1_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_1_pg0, align 16
  %dlo_1_gh0  = bitcast <4 x i32> %dlo_1_gr0 to <8 x half>
  %dlo_1_qs1  = lshr i32 %dlo_1_q32, 8
  %dlo_1_qh1s = shl i32 %dlo_1_qh32, 4
  %dlo_1_qh1m = and i32 %dlo_1_qh1s, 1792
  %dlo_1_gi1  = or i32 %dlo_1_qs1, %dlo_1_qh1m
  %dlo_1_gi1_64 = zext i32 %dlo_1_gi1 to i64
  %dlo_1_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_1_gi1_64
  %dlo_1_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_1_pg1, align 16
  %dlo_1_gh1  = bitcast <4 x i32> %dlo_1_gr1 to <8 x half>
  %dlo_1_scr  = lshr i32 %dlo_sclo, 3
  %dlo_1_sc3  = and i32 %dlo_1_scr, 7
  %dlo_1_sc2  = shl i32 %dlo_1_sc3, 1
  %dlo_1_sco  = or i32 %dlo_1_sc2, 1
  %dlo_1_scf  = uitofp i32 %dlo_1_sco to float
  %dlo_1_dl   = fmul float %dlo_d, %dlo_1_scf
  %dlo_1_db0  = and i32 %dlo_1_qh32, 8
  %dlo_1_dn0  = icmp ne i32 %dlo_1_db0, 0
  %dlo_1_del0 = select i1 %dlo_1_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_1_bs0  = fmul float %dlo_1_dl, %dlo_1_del0
  %dlo_1_db1  = and i32 %dlo_1_qh32, 128
  %dlo_1_dn1  = icmp ne i32 %dlo_1_db1, 0
  %dlo_1_del1 = select i1 %dlo_1_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_1_bs1  = fmul float %dlo_1_dl, %dlo_1_del1
  %dlo_1_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_1_gh0, float %dlo_1_dl, float %dlo_1_bs0)
  %dlo_1_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_1_gh1, float %dlo_1_dl, float %dlo_1_bs1)
  %wb_lo_1  = shufflevector <8 x half> %dlo_1_w0, <8 x half> %dlo_1_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_1, <16 x half> %wb_lo_1, <8 x float> %a0_lo_0)
  %px0_lo_2 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 32
  %xa0_lo_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_2)
  %dlo_2_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 1
  %dlo_2_q32  = and i32 %dlo_2_qw, 65535
  %dlo_2_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 0
  %dlo_2_qhr  = lshr i32 %dlo_2_qhw, 16
  %dlo_2_qh32 = and i32 %dlo_2_qhr, 255
  %dlo_2_qs0  = and i32 %dlo_2_q32, 255
  %dlo_2_qh0s = shl i32 %dlo_2_qh32, 8
  %dlo_2_qh0m = and i32 %dlo_2_qh0s, 1792
  %dlo_2_gi0  = or i32 %dlo_2_qs0, %dlo_2_qh0m
  %dlo_2_gi0_64 = zext i32 %dlo_2_gi0 to i64
  %dlo_2_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_2_gi0_64
  %dlo_2_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_2_pg0, align 16
  %dlo_2_gh0  = bitcast <4 x i32> %dlo_2_gr0 to <8 x half>
  %dlo_2_qs1  = lshr i32 %dlo_2_q32, 8
  %dlo_2_qh1s = shl i32 %dlo_2_qh32, 4
  %dlo_2_qh1m = and i32 %dlo_2_qh1s, 1792
  %dlo_2_gi1  = or i32 %dlo_2_qs1, %dlo_2_qh1m
  %dlo_2_gi1_64 = zext i32 %dlo_2_gi1 to i64
  %dlo_2_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_2_gi1_64
  %dlo_2_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_2_pg1, align 16
  %dlo_2_gh1  = bitcast <4 x i32> %dlo_2_gr1 to <8 x half>
  %dlo_2_scr  = lshr i32 %dlo_sclo, 6
  %dlo_2_sc3  = and i32 %dlo_2_scr, 7
  %dlo_2_sc2  = shl i32 %dlo_2_sc3, 1
  %dlo_2_sco  = or i32 %dlo_2_sc2, 1
  %dlo_2_scf  = uitofp i32 %dlo_2_sco to float
  %dlo_2_dl   = fmul float %dlo_d, %dlo_2_scf
  %dlo_2_db0  = and i32 %dlo_2_qh32, 8
  %dlo_2_dn0  = icmp ne i32 %dlo_2_db0, 0
  %dlo_2_del0 = select i1 %dlo_2_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_2_bs0  = fmul float %dlo_2_dl, %dlo_2_del0
  %dlo_2_db1  = and i32 %dlo_2_qh32, 128
  %dlo_2_dn1  = icmp ne i32 %dlo_2_db1, 0
  %dlo_2_del1 = select i1 %dlo_2_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_2_bs1  = fmul float %dlo_2_dl, %dlo_2_del1
  %dlo_2_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_2_gh0, float %dlo_2_dl, float %dlo_2_bs0)
  %dlo_2_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_2_gh1, float %dlo_2_dl, float %dlo_2_bs1)
  %wb_lo_2  = shufflevector <8 x half> %dlo_2_w0, <8 x half> %dlo_2_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_2, <16 x half> %wb_lo_2, <8 x float> %a0_lo_1)
  %px0_lo_3 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 48
  %xa0_lo_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_3)
  %dlo_3_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 1
  %dlo_3_q32  = lshr i32 %dlo_3_qw, 16
  %dlo_3_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 0
  %dlo_3_qhr  = lshr i32 %dlo_3_qhw, 24
  %dlo_3_qh32 = and i32 %dlo_3_qhr, 255
  %dlo_3_qs0  = and i32 %dlo_3_q32, 255
  %dlo_3_qh0s = shl i32 %dlo_3_qh32, 8
  %dlo_3_qh0m = and i32 %dlo_3_qh0s, 1792
  %dlo_3_gi0  = or i32 %dlo_3_qs0, %dlo_3_qh0m
  %dlo_3_gi0_64 = zext i32 %dlo_3_gi0 to i64
  %dlo_3_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_3_gi0_64
  %dlo_3_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_3_pg0, align 16
  %dlo_3_gh0  = bitcast <4 x i32> %dlo_3_gr0 to <8 x half>
  %dlo_3_qs1  = lshr i32 %dlo_3_q32, 8
  %dlo_3_qh1s = shl i32 %dlo_3_qh32, 4
  %dlo_3_qh1m = and i32 %dlo_3_qh1s, 1792
  %dlo_3_gi1  = or i32 %dlo_3_qs1, %dlo_3_qh1m
  %dlo_3_gi1_64 = zext i32 %dlo_3_gi1 to i64
  %dlo_3_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_3_gi1_64
  %dlo_3_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_3_pg1, align 16
  %dlo_3_gh1  = bitcast <4 x i32> %dlo_3_gr1 to <8 x half>
  %dlo_3_scr  = lshr i32 %dlo_sclo, 9
  %dlo_3_sc3  = and i32 %dlo_3_scr, 7
  %dlo_3_sc2  = shl i32 %dlo_3_sc3, 1
  %dlo_3_sco  = or i32 %dlo_3_sc2, 1
  %dlo_3_scf  = uitofp i32 %dlo_3_sco to float
  %dlo_3_dl   = fmul float %dlo_d, %dlo_3_scf
  %dlo_3_db0  = and i32 %dlo_3_qh32, 8
  %dlo_3_dn0  = icmp ne i32 %dlo_3_db0, 0
  %dlo_3_del0 = select i1 %dlo_3_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_3_bs0  = fmul float %dlo_3_dl, %dlo_3_del0
  %dlo_3_db1  = and i32 %dlo_3_qh32, 128
  %dlo_3_dn1  = icmp ne i32 %dlo_3_db1, 0
  %dlo_3_del1 = select i1 %dlo_3_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_3_bs1  = fmul float %dlo_3_dl, %dlo_3_del1
  %dlo_3_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_3_gh0, float %dlo_3_dl, float %dlo_3_bs0)
  %dlo_3_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_3_gh1, float %dlo_3_dl, float %dlo_3_bs1)
  %wb_lo_3  = shufflevector <8 x half> %dlo_3_w0, <8 x half> %dlo_3_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_3, <16 x half> %wb_lo_3, <8 x float> %a0_lo_2)
  %px0_lo_4 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 64
  %xa0_lo_4 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_4)
  %dlo_4_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 2
  %dlo_4_q32  = and i32 %dlo_4_qw, 65535
  %dlo_4_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 1
  %dlo_4_qh32 = and i32 %dlo_4_qhw, 255
  %dlo_4_qs0  = and i32 %dlo_4_q32, 255
  %dlo_4_qh0s = shl i32 %dlo_4_qh32, 8
  %dlo_4_qh0m = and i32 %dlo_4_qh0s, 1792
  %dlo_4_gi0  = or i32 %dlo_4_qs0, %dlo_4_qh0m
  %dlo_4_gi0_64 = zext i32 %dlo_4_gi0 to i64
  %dlo_4_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_4_gi0_64
  %dlo_4_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_4_pg0, align 16
  %dlo_4_gh0  = bitcast <4 x i32> %dlo_4_gr0 to <8 x half>
  %dlo_4_qs1  = lshr i32 %dlo_4_q32, 8
  %dlo_4_qh1s = shl i32 %dlo_4_qh32, 4
  %dlo_4_qh1m = and i32 %dlo_4_qh1s, 1792
  %dlo_4_gi1  = or i32 %dlo_4_qs1, %dlo_4_qh1m
  %dlo_4_gi1_64 = zext i32 %dlo_4_gi1 to i64
  %dlo_4_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_4_gi1_64
  %dlo_4_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_4_pg1, align 16
  %dlo_4_gh1  = bitcast <4 x i32> %dlo_4_gr1 to <8 x half>
  %dlo_4_scr  = lshr i32 %dlo_sclo, 16
  %dlo_4_sc3  = and i32 %dlo_4_scr, 7
  %dlo_4_sc2  = shl i32 %dlo_4_sc3, 1
  %dlo_4_sco  = or i32 %dlo_4_sc2, 1
  %dlo_4_scf  = uitofp i32 %dlo_4_sco to float
  %dlo_4_dl   = fmul float %dlo_d, %dlo_4_scf
  %dlo_4_db0  = and i32 %dlo_4_qh32, 8
  %dlo_4_dn0  = icmp ne i32 %dlo_4_db0, 0
  %dlo_4_del0 = select i1 %dlo_4_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_4_bs0  = fmul float %dlo_4_dl, %dlo_4_del0
  %dlo_4_db1  = and i32 %dlo_4_qh32, 128
  %dlo_4_dn1  = icmp ne i32 %dlo_4_db1, 0
  %dlo_4_del1 = select i1 %dlo_4_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_4_bs1  = fmul float %dlo_4_dl, %dlo_4_del1
  %dlo_4_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_4_gh0, float %dlo_4_dl, float %dlo_4_bs0)
  %dlo_4_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_4_gh1, float %dlo_4_dl, float %dlo_4_bs1)
  %wb_lo_4  = shufflevector <8 x half> %dlo_4_w0, <8 x half> %dlo_4_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_4 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_4, <16 x half> %wb_lo_4, <8 x float> %a0_lo_3)
  %px0_lo_5 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 80
  %xa0_lo_5 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_5)
  %dlo_5_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 2
  %dlo_5_q32  = lshr i32 %dlo_5_qw, 16
  %dlo_5_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 1
  %dlo_5_qhr  = lshr i32 %dlo_5_qhw, 8
  %dlo_5_qh32 = and i32 %dlo_5_qhr, 255
  %dlo_5_qs0  = and i32 %dlo_5_q32, 255
  %dlo_5_qh0s = shl i32 %dlo_5_qh32, 8
  %dlo_5_qh0m = and i32 %dlo_5_qh0s, 1792
  %dlo_5_gi0  = or i32 %dlo_5_qs0, %dlo_5_qh0m
  %dlo_5_gi0_64 = zext i32 %dlo_5_gi0 to i64
  %dlo_5_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_5_gi0_64
  %dlo_5_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_5_pg0, align 16
  %dlo_5_gh0  = bitcast <4 x i32> %dlo_5_gr0 to <8 x half>
  %dlo_5_qs1  = lshr i32 %dlo_5_q32, 8
  %dlo_5_qh1s = shl i32 %dlo_5_qh32, 4
  %dlo_5_qh1m = and i32 %dlo_5_qh1s, 1792
  %dlo_5_gi1  = or i32 %dlo_5_qs1, %dlo_5_qh1m
  %dlo_5_gi1_64 = zext i32 %dlo_5_gi1 to i64
  %dlo_5_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_5_gi1_64
  %dlo_5_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_5_pg1, align 16
  %dlo_5_gh1  = bitcast <4 x i32> %dlo_5_gr1 to <8 x half>
  %dlo_5_scr  = lshr i32 %dlo_sclo, 19
  %dlo_5_sc3  = and i32 %dlo_5_scr, 7
  %dlo_5_sc2  = shl i32 %dlo_5_sc3, 1
  %dlo_5_sco  = or i32 %dlo_5_sc2, 1
  %dlo_5_scf  = uitofp i32 %dlo_5_sco to float
  %dlo_5_dl   = fmul float %dlo_d, %dlo_5_scf
  %dlo_5_db0  = and i32 %dlo_5_qh32, 8
  %dlo_5_dn0  = icmp ne i32 %dlo_5_db0, 0
  %dlo_5_del0 = select i1 %dlo_5_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_5_bs0  = fmul float %dlo_5_dl, %dlo_5_del0
  %dlo_5_db1  = and i32 %dlo_5_qh32, 128
  %dlo_5_dn1  = icmp ne i32 %dlo_5_db1, 0
  %dlo_5_del1 = select i1 %dlo_5_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_5_bs1  = fmul float %dlo_5_dl, %dlo_5_del1
  %dlo_5_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_5_gh0, float %dlo_5_dl, float %dlo_5_bs0)
  %dlo_5_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_5_gh1, float %dlo_5_dl, float %dlo_5_bs1)
  %wb_lo_5  = shufflevector <8 x half> %dlo_5_w0, <8 x half> %dlo_5_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_5 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_5, <16 x half> %wb_lo_5, <8 x float> %a0_lo_4)
  %px0_lo_6 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 96
  %xa0_lo_6 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_6)
  %dlo_6_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 3
  %dlo_6_q32  = and i32 %dlo_6_qw, 65535
  %dlo_6_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 1
  %dlo_6_qhr  = lshr i32 %dlo_6_qhw, 16
  %dlo_6_qh32 = and i32 %dlo_6_qhr, 255
  %dlo_6_qs0  = and i32 %dlo_6_q32, 255
  %dlo_6_qh0s = shl i32 %dlo_6_qh32, 8
  %dlo_6_qh0m = and i32 %dlo_6_qh0s, 1792
  %dlo_6_gi0  = or i32 %dlo_6_qs0, %dlo_6_qh0m
  %dlo_6_gi0_64 = zext i32 %dlo_6_gi0 to i64
  %dlo_6_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_6_gi0_64
  %dlo_6_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_6_pg0, align 16
  %dlo_6_gh0  = bitcast <4 x i32> %dlo_6_gr0 to <8 x half>
  %dlo_6_qs1  = lshr i32 %dlo_6_q32, 8
  %dlo_6_qh1s = shl i32 %dlo_6_qh32, 4
  %dlo_6_qh1m = and i32 %dlo_6_qh1s, 1792
  %dlo_6_gi1  = or i32 %dlo_6_qs1, %dlo_6_qh1m
  %dlo_6_gi1_64 = zext i32 %dlo_6_gi1 to i64
  %dlo_6_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_6_gi1_64
  %dlo_6_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_6_pg1, align 16
  %dlo_6_gh1  = bitcast <4 x i32> %dlo_6_gr1 to <8 x half>
  %dlo_6_scr  = lshr i32 %dlo_sclo, 22
  %dlo_6_sc3  = and i32 %dlo_6_scr, 7
  %dlo_6_sc2  = shl i32 %dlo_6_sc3, 1
  %dlo_6_sco  = or i32 %dlo_6_sc2, 1
  %dlo_6_scf  = uitofp i32 %dlo_6_sco to float
  %dlo_6_dl   = fmul float %dlo_d, %dlo_6_scf
  %dlo_6_db0  = and i32 %dlo_6_qh32, 8
  %dlo_6_dn0  = icmp ne i32 %dlo_6_db0, 0
  %dlo_6_del0 = select i1 %dlo_6_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_6_bs0  = fmul float %dlo_6_dl, %dlo_6_del0
  %dlo_6_db1  = and i32 %dlo_6_qh32, 128
  %dlo_6_dn1  = icmp ne i32 %dlo_6_db1, 0
  %dlo_6_del1 = select i1 %dlo_6_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_6_bs1  = fmul float %dlo_6_dl, %dlo_6_del1
  %dlo_6_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_6_gh0, float %dlo_6_dl, float %dlo_6_bs0)
  %dlo_6_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_6_gh1, float %dlo_6_dl, float %dlo_6_bs1)
  %wb_lo_6  = shufflevector <8 x half> %dlo_6_w0, <8 x half> %dlo_6_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_6 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_6, <16 x half> %wb_lo_6, <8 x float> %a0_lo_5)
  %px0_lo_7 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 112
  %xa0_lo_7 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_7)
  %dlo_7_qw   = extractelement <4 x i32> %dlo_qs_v0, i32 3
  %dlo_7_q32  = lshr i32 %dlo_7_qw, 16
  %dlo_7_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 1
  %dlo_7_qhr  = lshr i32 %dlo_7_qhw, 24
  %dlo_7_qh32 = and i32 %dlo_7_qhr, 255
  %dlo_7_qs0  = and i32 %dlo_7_q32, 255
  %dlo_7_qh0s = shl i32 %dlo_7_qh32, 8
  %dlo_7_qh0m = and i32 %dlo_7_qh0s, 1792
  %dlo_7_gi0  = or i32 %dlo_7_qs0, %dlo_7_qh0m
  %dlo_7_gi0_64 = zext i32 %dlo_7_gi0 to i64
  %dlo_7_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_7_gi0_64
  %dlo_7_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_7_pg0, align 16
  %dlo_7_gh0  = bitcast <4 x i32> %dlo_7_gr0 to <8 x half>
  %dlo_7_qs1  = lshr i32 %dlo_7_q32, 8
  %dlo_7_qh1s = shl i32 %dlo_7_qh32, 4
  %dlo_7_qh1m = and i32 %dlo_7_qh1s, 1792
  %dlo_7_gi1  = or i32 %dlo_7_qs1, %dlo_7_qh1m
  %dlo_7_gi1_64 = zext i32 %dlo_7_gi1 to i64
  %dlo_7_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_7_gi1_64
  %dlo_7_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_7_pg1, align 16
  %dlo_7_gh1  = bitcast <4 x i32> %dlo_7_gr1 to <8 x half>
  %dlo_7_scr  = lshr i32 %dlo_sclo, 25
  %dlo_7_sc3  = and i32 %dlo_7_scr, 7
  %dlo_7_sc2  = shl i32 %dlo_7_sc3, 1
  %dlo_7_sco  = or i32 %dlo_7_sc2, 1
  %dlo_7_scf  = uitofp i32 %dlo_7_sco to float
  %dlo_7_dl   = fmul float %dlo_d, %dlo_7_scf
  %dlo_7_db0  = and i32 %dlo_7_qh32, 8
  %dlo_7_dn0  = icmp ne i32 %dlo_7_db0, 0
  %dlo_7_del0 = select i1 %dlo_7_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_7_bs0  = fmul float %dlo_7_dl, %dlo_7_del0
  %dlo_7_db1  = and i32 %dlo_7_qh32, 128
  %dlo_7_dn1  = icmp ne i32 %dlo_7_db1, 0
  %dlo_7_del1 = select i1 %dlo_7_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_7_bs1  = fmul float %dlo_7_dl, %dlo_7_del1
  %dlo_7_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_7_gh0, float %dlo_7_dl, float %dlo_7_bs0)
  %dlo_7_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_7_gh1, float %dlo_7_dl, float %dlo_7_bs1)
  %wb_lo_7  = shufflevector <8 x half> %dlo_7_w0, <8 x half> %dlo_7_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_7 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_7, <16 x half> %wb_lo_7, <8 x float> %a0_lo_6)
  %px0_lo_8 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 128
  %xa0_lo_8 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_8)
  %dlo_8_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 0
  %dlo_8_q32  = and i32 %dlo_8_qw, 65535
  %dlo_8_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 2
  %dlo_8_qh32 = and i32 %dlo_8_qhw, 255
  %dlo_8_qs0  = and i32 %dlo_8_q32, 255
  %dlo_8_qh0s = shl i32 %dlo_8_qh32, 8
  %dlo_8_qh0m = and i32 %dlo_8_qh0s, 1792
  %dlo_8_gi0  = or i32 %dlo_8_qs0, %dlo_8_qh0m
  %dlo_8_gi0_64 = zext i32 %dlo_8_gi0 to i64
  %dlo_8_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_8_gi0_64
  %dlo_8_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_8_pg0, align 16
  %dlo_8_gh0  = bitcast <4 x i32> %dlo_8_gr0 to <8 x half>
  %dlo_8_qs1  = lshr i32 %dlo_8_q32, 8
  %dlo_8_qh1s = shl i32 %dlo_8_qh32, 4
  %dlo_8_qh1m = and i32 %dlo_8_qh1s, 1792
  %dlo_8_gi1  = or i32 %dlo_8_qs1, %dlo_8_qh1m
  %dlo_8_gi1_64 = zext i32 %dlo_8_gi1 to i64
  %dlo_8_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_8_gi1_64
  %dlo_8_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_8_pg1, align 16
  %dlo_8_gh1  = bitcast <4 x i32> %dlo_8_gr1 to <8 x half>
  %dlo_8_sc3  = and i32 %dlo_schi, 7
  %dlo_8_sc2  = shl i32 %dlo_8_sc3, 1
  %dlo_8_sco  = or i32 %dlo_8_sc2, 1
  %dlo_8_scf  = uitofp i32 %dlo_8_sco to float
  %dlo_8_dl   = fmul float %dlo_d, %dlo_8_scf
  %dlo_8_db0  = and i32 %dlo_8_qh32, 8
  %dlo_8_dn0  = icmp ne i32 %dlo_8_db0, 0
  %dlo_8_del0 = select i1 %dlo_8_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_8_bs0  = fmul float %dlo_8_dl, %dlo_8_del0
  %dlo_8_db1  = and i32 %dlo_8_qh32, 128
  %dlo_8_dn1  = icmp ne i32 %dlo_8_db1, 0
  %dlo_8_del1 = select i1 %dlo_8_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_8_bs1  = fmul float %dlo_8_dl, %dlo_8_del1
  %dlo_8_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_8_gh0, float %dlo_8_dl, float %dlo_8_bs0)
  %dlo_8_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_8_gh1, float %dlo_8_dl, float %dlo_8_bs1)
  %wb_lo_8  = shufflevector <8 x half> %dlo_8_w0, <8 x half> %dlo_8_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_8 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_8, <16 x half> %wb_lo_8, <8 x float> %a0_lo_7)
  %px0_lo_9 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 144
  %xa0_lo_9 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_9)
  %dlo_9_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 0
  %dlo_9_q32  = lshr i32 %dlo_9_qw, 16
  %dlo_9_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 2
  %dlo_9_qhr  = lshr i32 %dlo_9_qhw, 8
  %dlo_9_qh32 = and i32 %dlo_9_qhr, 255
  %dlo_9_qs0  = and i32 %dlo_9_q32, 255
  %dlo_9_qh0s = shl i32 %dlo_9_qh32, 8
  %dlo_9_qh0m = and i32 %dlo_9_qh0s, 1792
  %dlo_9_gi0  = or i32 %dlo_9_qs0, %dlo_9_qh0m
  %dlo_9_gi0_64 = zext i32 %dlo_9_gi0 to i64
  %dlo_9_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_9_gi0_64
  %dlo_9_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_9_pg0, align 16
  %dlo_9_gh0  = bitcast <4 x i32> %dlo_9_gr0 to <8 x half>
  %dlo_9_qs1  = lshr i32 %dlo_9_q32, 8
  %dlo_9_qh1s = shl i32 %dlo_9_qh32, 4
  %dlo_9_qh1m = and i32 %dlo_9_qh1s, 1792
  %dlo_9_gi1  = or i32 %dlo_9_qs1, %dlo_9_qh1m
  %dlo_9_gi1_64 = zext i32 %dlo_9_gi1 to i64
  %dlo_9_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_9_gi1_64
  %dlo_9_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_9_pg1, align 16
  %dlo_9_gh1  = bitcast <4 x i32> %dlo_9_gr1 to <8 x half>
  %dlo_9_scr  = lshr i32 %dlo_schi, 3
  %dlo_9_sc3  = and i32 %dlo_9_scr, 7
  %dlo_9_sc2  = shl i32 %dlo_9_sc3, 1
  %dlo_9_sco  = or i32 %dlo_9_sc2, 1
  %dlo_9_scf  = uitofp i32 %dlo_9_sco to float
  %dlo_9_dl   = fmul float %dlo_d, %dlo_9_scf
  %dlo_9_db0  = and i32 %dlo_9_qh32, 8
  %dlo_9_dn0  = icmp ne i32 %dlo_9_db0, 0
  %dlo_9_del0 = select i1 %dlo_9_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_9_bs0  = fmul float %dlo_9_dl, %dlo_9_del0
  %dlo_9_db1  = and i32 %dlo_9_qh32, 128
  %dlo_9_dn1  = icmp ne i32 %dlo_9_db1, 0
  %dlo_9_del1 = select i1 %dlo_9_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_9_bs1  = fmul float %dlo_9_dl, %dlo_9_del1
  %dlo_9_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_9_gh0, float %dlo_9_dl, float %dlo_9_bs0)
  %dlo_9_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_9_gh1, float %dlo_9_dl, float %dlo_9_bs1)
  %wb_lo_9  = shufflevector <8 x half> %dlo_9_w0, <8 x half> %dlo_9_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_9 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_9, <16 x half> %wb_lo_9, <8 x float> %a0_lo_8)
  %px0_lo_10 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 160
  %xa0_lo_10 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_10)
  %dlo_10_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 1
  %dlo_10_q32  = and i32 %dlo_10_qw, 65535
  %dlo_10_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 2
  %dlo_10_qhr  = lshr i32 %dlo_10_qhw, 16
  %dlo_10_qh32 = and i32 %dlo_10_qhr, 255
  %dlo_10_qs0  = and i32 %dlo_10_q32, 255
  %dlo_10_qh0s = shl i32 %dlo_10_qh32, 8
  %dlo_10_qh0m = and i32 %dlo_10_qh0s, 1792
  %dlo_10_gi0  = or i32 %dlo_10_qs0, %dlo_10_qh0m
  %dlo_10_gi0_64 = zext i32 %dlo_10_gi0 to i64
  %dlo_10_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_10_gi0_64
  %dlo_10_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_10_pg0, align 16
  %dlo_10_gh0  = bitcast <4 x i32> %dlo_10_gr0 to <8 x half>
  %dlo_10_qs1  = lshr i32 %dlo_10_q32, 8
  %dlo_10_qh1s = shl i32 %dlo_10_qh32, 4
  %dlo_10_qh1m = and i32 %dlo_10_qh1s, 1792
  %dlo_10_gi1  = or i32 %dlo_10_qs1, %dlo_10_qh1m
  %dlo_10_gi1_64 = zext i32 %dlo_10_gi1 to i64
  %dlo_10_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_10_gi1_64
  %dlo_10_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_10_pg1, align 16
  %dlo_10_gh1  = bitcast <4 x i32> %dlo_10_gr1 to <8 x half>
  %dlo_10_scr  = lshr i32 %dlo_schi, 6
  %dlo_10_sc3  = and i32 %dlo_10_scr, 7
  %dlo_10_sc2  = shl i32 %dlo_10_sc3, 1
  %dlo_10_sco  = or i32 %dlo_10_sc2, 1
  %dlo_10_scf  = uitofp i32 %dlo_10_sco to float
  %dlo_10_dl   = fmul float %dlo_d, %dlo_10_scf
  %dlo_10_db0  = and i32 %dlo_10_qh32, 8
  %dlo_10_dn0  = icmp ne i32 %dlo_10_db0, 0
  %dlo_10_del0 = select i1 %dlo_10_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_10_bs0  = fmul float %dlo_10_dl, %dlo_10_del0
  %dlo_10_db1  = and i32 %dlo_10_qh32, 128
  %dlo_10_dn1  = icmp ne i32 %dlo_10_db1, 0
  %dlo_10_del1 = select i1 %dlo_10_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_10_bs1  = fmul float %dlo_10_dl, %dlo_10_del1
  %dlo_10_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_10_gh0, float %dlo_10_dl, float %dlo_10_bs0)
  %dlo_10_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_10_gh1, float %dlo_10_dl, float %dlo_10_bs1)
  %wb_lo_10  = shufflevector <8 x half> %dlo_10_w0, <8 x half> %dlo_10_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_10 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_10, <16 x half> %wb_lo_10, <8 x float> %a0_lo_9)
  %px0_lo_11 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 176
  %xa0_lo_11 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_11)
  %dlo_11_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 1
  %dlo_11_q32  = lshr i32 %dlo_11_qw, 16
  %dlo_11_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 2
  %dlo_11_qhr  = lshr i32 %dlo_11_qhw, 24
  %dlo_11_qh32 = and i32 %dlo_11_qhr, 255
  %dlo_11_qs0  = and i32 %dlo_11_q32, 255
  %dlo_11_qh0s = shl i32 %dlo_11_qh32, 8
  %dlo_11_qh0m = and i32 %dlo_11_qh0s, 1792
  %dlo_11_gi0  = or i32 %dlo_11_qs0, %dlo_11_qh0m
  %dlo_11_gi0_64 = zext i32 %dlo_11_gi0 to i64
  %dlo_11_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_11_gi0_64
  %dlo_11_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_11_pg0, align 16
  %dlo_11_gh0  = bitcast <4 x i32> %dlo_11_gr0 to <8 x half>
  %dlo_11_qs1  = lshr i32 %dlo_11_q32, 8
  %dlo_11_qh1s = shl i32 %dlo_11_qh32, 4
  %dlo_11_qh1m = and i32 %dlo_11_qh1s, 1792
  %dlo_11_gi1  = or i32 %dlo_11_qs1, %dlo_11_qh1m
  %dlo_11_gi1_64 = zext i32 %dlo_11_gi1 to i64
  %dlo_11_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_11_gi1_64
  %dlo_11_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_11_pg1, align 16
  %dlo_11_gh1  = bitcast <4 x i32> %dlo_11_gr1 to <8 x half>
  %dlo_11_scr  = lshr i32 %dlo_schi, 9
  %dlo_11_sc3  = and i32 %dlo_11_scr, 7
  %dlo_11_sc2  = shl i32 %dlo_11_sc3, 1
  %dlo_11_sco  = or i32 %dlo_11_sc2, 1
  %dlo_11_scf  = uitofp i32 %dlo_11_sco to float
  %dlo_11_dl   = fmul float %dlo_d, %dlo_11_scf
  %dlo_11_db0  = and i32 %dlo_11_qh32, 8
  %dlo_11_dn0  = icmp ne i32 %dlo_11_db0, 0
  %dlo_11_del0 = select i1 %dlo_11_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_11_bs0  = fmul float %dlo_11_dl, %dlo_11_del0
  %dlo_11_db1  = and i32 %dlo_11_qh32, 128
  %dlo_11_dn1  = icmp ne i32 %dlo_11_db1, 0
  %dlo_11_del1 = select i1 %dlo_11_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_11_bs1  = fmul float %dlo_11_dl, %dlo_11_del1
  %dlo_11_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_11_gh0, float %dlo_11_dl, float %dlo_11_bs0)
  %dlo_11_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_11_gh1, float %dlo_11_dl, float %dlo_11_bs1)
  %wb_lo_11  = shufflevector <8 x half> %dlo_11_w0, <8 x half> %dlo_11_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_11 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_11, <16 x half> %wb_lo_11, <8 x float> %a0_lo_10)
  %px0_lo_12 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 192
  %xa0_lo_12 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_12)
  %dlo_12_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 2
  %dlo_12_q32  = and i32 %dlo_12_qw, 65535
  %dlo_12_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 3
  %dlo_12_qh32 = and i32 %dlo_12_qhw, 255
  %dlo_12_qs0  = and i32 %dlo_12_q32, 255
  %dlo_12_qh0s = shl i32 %dlo_12_qh32, 8
  %dlo_12_qh0m = and i32 %dlo_12_qh0s, 1792
  %dlo_12_gi0  = or i32 %dlo_12_qs0, %dlo_12_qh0m
  %dlo_12_gi0_64 = zext i32 %dlo_12_gi0 to i64
  %dlo_12_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_12_gi0_64
  %dlo_12_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_12_pg0, align 16
  %dlo_12_gh0  = bitcast <4 x i32> %dlo_12_gr0 to <8 x half>
  %dlo_12_qs1  = lshr i32 %dlo_12_q32, 8
  %dlo_12_qh1s = shl i32 %dlo_12_qh32, 4
  %dlo_12_qh1m = and i32 %dlo_12_qh1s, 1792
  %dlo_12_gi1  = or i32 %dlo_12_qs1, %dlo_12_qh1m
  %dlo_12_gi1_64 = zext i32 %dlo_12_gi1 to i64
  %dlo_12_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_12_gi1_64
  %dlo_12_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_12_pg1, align 16
  %dlo_12_gh1  = bitcast <4 x i32> %dlo_12_gr1 to <8 x half>
  %dlo_12_scr  = lshr i32 %dlo_schi, 16
  %dlo_12_sc3  = and i32 %dlo_12_scr, 7
  %dlo_12_sc2  = shl i32 %dlo_12_sc3, 1
  %dlo_12_sco  = or i32 %dlo_12_sc2, 1
  %dlo_12_scf  = uitofp i32 %dlo_12_sco to float
  %dlo_12_dl   = fmul float %dlo_d, %dlo_12_scf
  %dlo_12_db0  = and i32 %dlo_12_qh32, 8
  %dlo_12_dn0  = icmp ne i32 %dlo_12_db0, 0
  %dlo_12_del0 = select i1 %dlo_12_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_12_bs0  = fmul float %dlo_12_dl, %dlo_12_del0
  %dlo_12_db1  = and i32 %dlo_12_qh32, 128
  %dlo_12_dn1  = icmp ne i32 %dlo_12_db1, 0
  %dlo_12_del1 = select i1 %dlo_12_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_12_bs1  = fmul float %dlo_12_dl, %dlo_12_del1
  %dlo_12_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_12_gh0, float %dlo_12_dl, float %dlo_12_bs0)
  %dlo_12_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_12_gh1, float %dlo_12_dl, float %dlo_12_bs1)
  %wb_lo_12  = shufflevector <8 x half> %dlo_12_w0, <8 x half> %dlo_12_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_12 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_12, <16 x half> %wb_lo_12, <8 x float> %a0_lo_11)
  %px0_lo_13 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 208
  %xa0_lo_13 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_13)
  %dlo_13_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 2
  %dlo_13_q32  = lshr i32 %dlo_13_qw, 16
  %dlo_13_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 3
  %dlo_13_qhr  = lshr i32 %dlo_13_qhw, 8
  %dlo_13_qh32 = and i32 %dlo_13_qhr, 255
  %dlo_13_qs0  = and i32 %dlo_13_q32, 255
  %dlo_13_qh0s = shl i32 %dlo_13_qh32, 8
  %dlo_13_qh0m = and i32 %dlo_13_qh0s, 1792
  %dlo_13_gi0  = or i32 %dlo_13_qs0, %dlo_13_qh0m
  %dlo_13_gi0_64 = zext i32 %dlo_13_gi0 to i64
  %dlo_13_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_13_gi0_64
  %dlo_13_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_13_pg0, align 16
  %dlo_13_gh0  = bitcast <4 x i32> %dlo_13_gr0 to <8 x half>
  %dlo_13_qs1  = lshr i32 %dlo_13_q32, 8
  %dlo_13_qh1s = shl i32 %dlo_13_qh32, 4
  %dlo_13_qh1m = and i32 %dlo_13_qh1s, 1792
  %dlo_13_gi1  = or i32 %dlo_13_qs1, %dlo_13_qh1m
  %dlo_13_gi1_64 = zext i32 %dlo_13_gi1 to i64
  %dlo_13_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_13_gi1_64
  %dlo_13_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_13_pg1, align 16
  %dlo_13_gh1  = bitcast <4 x i32> %dlo_13_gr1 to <8 x half>
  %dlo_13_scr  = lshr i32 %dlo_schi, 19
  %dlo_13_sc3  = and i32 %dlo_13_scr, 7
  %dlo_13_sc2  = shl i32 %dlo_13_sc3, 1
  %dlo_13_sco  = or i32 %dlo_13_sc2, 1
  %dlo_13_scf  = uitofp i32 %dlo_13_sco to float
  %dlo_13_dl   = fmul float %dlo_d, %dlo_13_scf
  %dlo_13_db0  = and i32 %dlo_13_qh32, 8
  %dlo_13_dn0  = icmp ne i32 %dlo_13_db0, 0
  %dlo_13_del0 = select i1 %dlo_13_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_13_bs0  = fmul float %dlo_13_dl, %dlo_13_del0
  %dlo_13_db1  = and i32 %dlo_13_qh32, 128
  %dlo_13_dn1  = icmp ne i32 %dlo_13_db1, 0
  %dlo_13_del1 = select i1 %dlo_13_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_13_bs1  = fmul float %dlo_13_dl, %dlo_13_del1
  %dlo_13_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_13_gh0, float %dlo_13_dl, float %dlo_13_bs0)
  %dlo_13_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_13_gh1, float %dlo_13_dl, float %dlo_13_bs1)
  %wb_lo_13  = shufflevector <8 x half> %dlo_13_w0, <8 x half> %dlo_13_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_13 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_13, <16 x half> %wb_lo_13, <8 x float> %a0_lo_12)
  %px0_lo_14 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 224
  %xa0_lo_14 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_14)
  %dlo_14_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 3
  %dlo_14_q32  = and i32 %dlo_14_qw, 65535
  %dlo_14_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 3
  %dlo_14_qhr  = lshr i32 %dlo_14_qhw, 16
  %dlo_14_qh32 = and i32 %dlo_14_qhr, 255
  %dlo_14_qs0  = and i32 %dlo_14_q32, 255
  %dlo_14_qh0s = shl i32 %dlo_14_qh32, 8
  %dlo_14_qh0m = and i32 %dlo_14_qh0s, 1792
  %dlo_14_gi0  = or i32 %dlo_14_qs0, %dlo_14_qh0m
  %dlo_14_gi0_64 = zext i32 %dlo_14_gi0 to i64
  %dlo_14_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_14_gi0_64
  %dlo_14_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_14_pg0, align 16
  %dlo_14_gh0  = bitcast <4 x i32> %dlo_14_gr0 to <8 x half>
  %dlo_14_qs1  = lshr i32 %dlo_14_q32, 8
  %dlo_14_qh1s = shl i32 %dlo_14_qh32, 4
  %dlo_14_qh1m = and i32 %dlo_14_qh1s, 1792
  %dlo_14_gi1  = or i32 %dlo_14_qs1, %dlo_14_qh1m
  %dlo_14_gi1_64 = zext i32 %dlo_14_gi1 to i64
  %dlo_14_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_14_gi1_64
  %dlo_14_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_14_pg1, align 16
  %dlo_14_gh1  = bitcast <4 x i32> %dlo_14_gr1 to <8 x half>
  %dlo_14_scr  = lshr i32 %dlo_schi, 22
  %dlo_14_sc3  = and i32 %dlo_14_scr, 7
  %dlo_14_sc2  = shl i32 %dlo_14_sc3, 1
  %dlo_14_sco  = or i32 %dlo_14_sc2, 1
  %dlo_14_scf  = uitofp i32 %dlo_14_sco to float
  %dlo_14_dl   = fmul float %dlo_d, %dlo_14_scf
  %dlo_14_db0  = and i32 %dlo_14_qh32, 8
  %dlo_14_dn0  = icmp ne i32 %dlo_14_db0, 0
  %dlo_14_del0 = select i1 %dlo_14_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_14_bs0  = fmul float %dlo_14_dl, %dlo_14_del0
  %dlo_14_db1  = and i32 %dlo_14_qh32, 128
  %dlo_14_dn1  = icmp ne i32 %dlo_14_db1, 0
  %dlo_14_del1 = select i1 %dlo_14_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_14_bs1  = fmul float %dlo_14_dl, %dlo_14_del1
  %dlo_14_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_14_gh0, float %dlo_14_dl, float %dlo_14_bs0)
  %dlo_14_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_14_gh1, float %dlo_14_dl, float %dlo_14_bs1)
  %wb_lo_14  = shufflevector <8 x half> %dlo_14_w0, <8 x half> %dlo_14_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_14 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_14, <16 x half> %wb_lo_14, <8 x float> %a0_lo_13)
  %px0_lo_15 = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 240
  %xa0_lo_15 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_lo_15)
  %dlo_15_qw   = extractelement <4 x i32> %dlo_qs_v1, i32 3
  %dlo_15_q32  = lshr i32 %dlo_15_qw, 16
  %dlo_15_qhw  = extractelement <4 x i32> %dlo_qh_v, i32 3
  %dlo_15_qhr  = lshr i32 %dlo_15_qhw, 24
  %dlo_15_qh32 = and i32 %dlo_15_qhr, 255
  %dlo_15_qs0  = and i32 %dlo_15_q32, 255
  %dlo_15_qh0s = shl i32 %dlo_15_qh32, 8
  %dlo_15_qh0m = and i32 %dlo_15_qh0s, 1792
  %dlo_15_gi0  = or i32 %dlo_15_qs0, %dlo_15_qh0m
  %dlo_15_gi0_64 = zext i32 %dlo_15_gi0 to i64
  %dlo_15_pg0  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_15_gi0_64
  %dlo_15_gr0  = load <4 x i32>, ptr addrspace(3) %dlo_15_pg0, align 16
  %dlo_15_gh0  = bitcast <4 x i32> %dlo_15_gr0 to <8 x half>
  %dlo_15_qs1  = lshr i32 %dlo_15_q32, 8
  %dlo_15_qh1s = shl i32 %dlo_15_qh32, 4
  %dlo_15_qh1m = and i32 %dlo_15_qh1s, 1792
  %dlo_15_gi1  = or i32 %dlo_15_qs1, %dlo_15_qh1m
  %dlo_15_gi1_64 = zext i32 %dlo_15_gi1 to i64
  %dlo_15_pg1  = getelementptr inbounds [2048 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq1_lds, i64 0, i64 %dlo_15_gi1_64
  %dlo_15_gr1  = load <4 x i32>, ptr addrspace(3) %dlo_15_pg1, align 16
  %dlo_15_gh1  = bitcast <4 x i32> %dlo_15_gr1 to <8 x half>
  %dlo_15_scr  = lshr i32 %dlo_schi, 25
  %dlo_15_sc3  = and i32 %dlo_15_scr, 7
  %dlo_15_sc2  = shl i32 %dlo_15_sc3, 1
  %dlo_15_sco  = or i32 %dlo_15_sc2, 1
  %dlo_15_scf  = uitofp i32 %dlo_15_sco to float
  %dlo_15_dl   = fmul float %dlo_d, %dlo_15_scf
  %dlo_15_db0  = and i32 %dlo_15_qh32, 8
  %dlo_15_dn0  = icmp ne i32 %dlo_15_db0, 0
  %dlo_15_del0 = select i1 %dlo_15_dn0, float -1.250000e-01, float 1.250000e-01
  %dlo_15_bs0  = fmul float %dlo_15_dl, %dlo_15_del0
  %dlo_15_db1  = and i32 %dlo_15_qh32, 128
  %dlo_15_dn1  = icmp ne i32 %dlo_15_db1, 0
  %dlo_15_del1 = select i1 %dlo_15_dn1, float -1.250000e-01, float 1.250000e-01
  %dlo_15_bs1  = fmul float %dlo_15_dl, %dlo_15_del1
  %dlo_15_w0   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_15_gh0, float %dlo_15_dl, float %dlo_15_bs0)
  %dlo_15_w1   = call <8 x half> @w8c_scale8_pk_f16(<8 x half> %dlo_15_gh1, float %dlo_15_dl, float %dlo_15_bs1)
  %wb_lo_15  = shufflevector <8 x half> %dlo_15_w0, <8 x half> %dlo_15_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %a0_lo_15 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_lo_15, <16 x half> %wb_lo_15, <8 x float> %a0_lo_14)
  br label %bloop_lo_end
bloop_lo_end:
  %a0_lo_e = bitcast <8 x float> %a0_lo_15 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  %mo_lo   = icmp ult i32 %bi_lo_n, %nb
  br i1 %mo_lo, label %bloop_lo, label %epilogue

epilogue:
  %a0_out = phi <8 x float> [ %a0_hi_e, %bloop_hi_end ], [ %a0_lo_e, %bloop_lo_end ]
  %a1_out = phi <8 x float> [ %a1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  br i1 %row_ok, label %do_st0, label %exit
do_st0:
  %b0_0  = add i32 %half, 0
  %ok0_0 = icmp ult i32 %b0_0, %B
  br i1 %ok0_0, label %st0_0, label %sn0_0
st0_0:
  %v0_0   = extractelement <8 x float> %a0_out, i32 0
  %b640_0 = zext i32 %b0_0 to i64
  %pw0_0  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_0
  %w0_0   = load float, ptr addrspace(1) %pw0_0, align 4
  %sc0_0  = fmul float %v0_0, %w0_0
  %pti0_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_0
  %di0_0  = load i32, ptr addrspace(1) %pti0_0, align 4
  %di640_0 = zext i32 %di0_0 to i64
  %yo0_0  = mul i64 %di640_0, %M64
  %yi0_0  = add i64 %yo0_0, %row64
  %py0_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_0
  %_at0_0 = atomicrmw fadd ptr addrspace(1) %py0_0, float %sc0_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_0
sn0_0:
  %b0_1  = add i32 %half, 2
  %ok0_1 = icmp ult i32 %b0_1, %B
  br i1 %ok0_1, label %st0_1, label %sn0_1
st0_1:
  %v0_1   = extractelement <8 x float> %a0_out, i32 1
  %b640_1 = zext i32 %b0_1 to i64
  %pw0_1  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_1
  %w0_1   = load float, ptr addrspace(1) %pw0_1, align 4
  %sc0_1  = fmul float %v0_1, %w0_1
  %pti0_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_1
  %di0_1  = load i32, ptr addrspace(1) %pti0_1, align 4
  %di640_1 = zext i32 %di0_1 to i64
  %yo0_1  = mul i64 %di640_1, %M64
  %yi0_1  = add i64 %yo0_1, %row64
  %py0_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_1
  %_at0_1 = atomicrmw fadd ptr addrspace(1) %py0_1, float %sc0_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_1
sn0_1:
  %b0_2  = add i32 %half, 4
  %ok0_2 = icmp ult i32 %b0_2, %B
  br i1 %ok0_2, label %st0_2, label %sn0_2
st0_2:
  %v0_2   = extractelement <8 x float> %a0_out, i32 2
  %b640_2 = zext i32 %b0_2 to i64
  %pw0_2  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_2
  %w0_2   = load float, ptr addrspace(1) %pw0_2, align 4
  %sc0_2  = fmul float %v0_2, %w0_2
  %pti0_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_2
  %di0_2  = load i32, ptr addrspace(1) %pti0_2, align 4
  %di640_2 = zext i32 %di0_2 to i64
  %yo0_2  = mul i64 %di640_2, %M64
  %yi0_2  = add i64 %yo0_2, %row64
  %py0_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_2
  %_at0_2 = atomicrmw fadd ptr addrspace(1) %py0_2, float %sc0_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_2
sn0_2:
  %b0_3  = add i32 %half, 6
  %ok0_3 = icmp ult i32 %b0_3, %B
  br i1 %ok0_3, label %st0_3, label %sn0_3
st0_3:
  %v0_3   = extractelement <8 x float> %a0_out, i32 3
  %b640_3 = zext i32 %b0_3 to i64
  %pw0_3  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_3
  %w0_3   = load float, ptr addrspace(1) %pw0_3, align 4
  %sc0_3  = fmul float %v0_3, %w0_3
  %pti0_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_3
  %di0_3  = load i32, ptr addrspace(1) %pti0_3, align 4
  %di640_3 = zext i32 %di0_3 to i64
  %yo0_3  = mul i64 %di640_3, %M64
  %yi0_3  = add i64 %yo0_3, %row64
  %py0_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_3
  %_at0_3 = atomicrmw fadd ptr addrspace(1) %py0_3, float %sc0_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_3
sn0_3:
  %b0_4  = add i32 %half, 8
  %ok0_4 = icmp ult i32 %b0_4, %B
  br i1 %ok0_4, label %st0_4, label %sn0_4
st0_4:
  %v0_4   = extractelement <8 x float> %a0_out, i32 4
  %b640_4 = zext i32 %b0_4 to i64
  %pw0_4  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_4
  %w0_4   = load float, ptr addrspace(1) %pw0_4, align 4
  %sc0_4  = fmul float %v0_4, %w0_4
  %pti0_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_4
  %di0_4  = load i32, ptr addrspace(1) %pti0_4, align 4
  %di640_4 = zext i32 %di0_4 to i64
  %yo0_4  = mul i64 %di640_4, %M64
  %yi0_4  = add i64 %yo0_4, %row64
  %py0_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_4
  %_at0_4 = atomicrmw fadd ptr addrspace(1) %py0_4, float %sc0_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_4
sn0_4:
  %b0_5  = add i32 %half, 10
  %ok0_5 = icmp ult i32 %b0_5, %B
  br i1 %ok0_5, label %st0_5, label %sn0_5
st0_5:
  %v0_5   = extractelement <8 x float> %a0_out, i32 5
  %b640_5 = zext i32 %b0_5 to i64
  %pw0_5  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_5
  %w0_5   = load float, ptr addrspace(1) %pw0_5, align 4
  %sc0_5  = fmul float %v0_5, %w0_5
  %pti0_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_5
  %di0_5  = load i32, ptr addrspace(1) %pti0_5, align 4
  %di640_5 = zext i32 %di0_5 to i64
  %yo0_5  = mul i64 %di640_5, %M64
  %yi0_5  = add i64 %yo0_5, %row64
  %py0_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_5
  %_at0_5 = atomicrmw fadd ptr addrspace(1) %py0_5, float %sc0_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_5
sn0_5:
  %b0_6  = add i32 %half, 12
  %ok0_6 = icmp ult i32 %b0_6, %B
  br i1 %ok0_6, label %st0_6, label %sn0_6
st0_6:
  %v0_6   = extractelement <8 x float> %a0_out, i32 6
  %b640_6 = zext i32 %b0_6 to i64
  %pw0_6  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_6
  %w0_6   = load float, ptr addrspace(1) %pw0_6, align 4
  %sc0_6  = fmul float %v0_6, %w0_6
  %pti0_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_6
  %di0_6  = load i32, ptr addrspace(1) %pti0_6, align 4
  %di640_6 = zext i32 %di0_6 to i64
  %yo0_6  = mul i64 %di640_6, %M64
  %yi0_6  = add i64 %yo0_6, %row64
  %py0_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_6
  %_at0_6 = atomicrmw fadd ptr addrspace(1) %py0_6, float %sc0_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_6
sn0_6:
  %b0_7  = add i32 %half, 14
  %ok0_7 = icmp ult i32 %b0_7, %B
  br i1 %ok0_7, label %st0_7, label %sn0_7
st0_7:
  %v0_7   = extractelement <8 x float> %a0_out, i32 7
  %b640_7 = zext i32 %b0_7 to i64
  %pw0_7  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_7
  %w0_7   = load float, ptr addrspace(1) %pw0_7, align 4
  %sc0_7  = fmul float %v0_7, %w0_7
  %pti0_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_7
  %di0_7  = load i32, ptr addrspace(1) %pti0_7, align 4
  %di640_7 = zext i32 %di0_7 to i64
  %yo0_7  = mul i64 %di640_7, %M64
  %yi0_7  = add i64 %yo0_7, %row64
  %py0_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_7
  %_at0_7 = atomicrmw fadd ptr addrspace(1) %py0_7, float %sc0_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_7
sn0_7:
  br i1 %has_hi, label %do_st1, label %exit
do_st1:
  %b1_0  = add i32 %half, 16
  %ok1_0 = icmp ult i32 %b1_0, %B
  br i1 %ok1_0, label %st1_0, label %sn1_0
st1_0:
  %v1_0   = extractelement <8 x float> %a1_out, i32 0
  %b641_0 = zext i32 %b1_0 to i64
  %pw1_0  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_0
  %w1_0   = load float, ptr addrspace(1) %pw1_0, align 4
  %sc1_0  = fmul float %v1_0, %w1_0
  %pti1_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_0
  %di1_0  = load i32, ptr addrspace(1) %pti1_0, align 4
  %di641_0 = zext i32 %di1_0 to i64
  %yo1_0  = mul i64 %di641_0, %M64
  %yi1_0  = add i64 %yo1_0, %row64
  %py1_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_0
  %_at1_0 = atomicrmw fadd ptr addrspace(1) %py1_0, float %sc1_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_0
sn1_0:
  %b1_1  = add i32 %half, 18
  %ok1_1 = icmp ult i32 %b1_1, %B
  br i1 %ok1_1, label %st1_1, label %sn1_1
st1_1:
  %v1_1   = extractelement <8 x float> %a1_out, i32 1
  %b641_1 = zext i32 %b1_1 to i64
  %pw1_1  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_1
  %w1_1   = load float, ptr addrspace(1) %pw1_1, align 4
  %sc1_1  = fmul float %v1_1, %w1_1
  %pti1_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_1
  %di1_1  = load i32, ptr addrspace(1) %pti1_1, align 4
  %di641_1 = zext i32 %di1_1 to i64
  %yo1_1  = mul i64 %di641_1, %M64
  %yi1_1  = add i64 %yo1_1, %row64
  %py1_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_1
  %_at1_1 = atomicrmw fadd ptr addrspace(1) %py1_1, float %sc1_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_1
sn1_1:
  %b1_2  = add i32 %half, 20
  %ok1_2 = icmp ult i32 %b1_2, %B
  br i1 %ok1_2, label %st1_2, label %sn1_2
st1_2:
  %v1_2   = extractelement <8 x float> %a1_out, i32 2
  %b641_2 = zext i32 %b1_2 to i64
  %pw1_2  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_2
  %w1_2   = load float, ptr addrspace(1) %pw1_2, align 4
  %sc1_2  = fmul float %v1_2, %w1_2
  %pti1_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_2
  %di1_2  = load i32, ptr addrspace(1) %pti1_2, align 4
  %di641_2 = zext i32 %di1_2 to i64
  %yo1_2  = mul i64 %di641_2, %M64
  %yi1_2  = add i64 %yo1_2, %row64
  %py1_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_2
  %_at1_2 = atomicrmw fadd ptr addrspace(1) %py1_2, float %sc1_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_2
sn1_2:
  %b1_3  = add i32 %half, 22
  %ok1_3 = icmp ult i32 %b1_3, %B
  br i1 %ok1_3, label %st1_3, label %sn1_3
st1_3:
  %v1_3   = extractelement <8 x float> %a1_out, i32 3
  %b641_3 = zext i32 %b1_3 to i64
  %pw1_3  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_3
  %w1_3   = load float, ptr addrspace(1) %pw1_3, align 4
  %sc1_3  = fmul float %v1_3, %w1_3
  %pti1_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_3
  %di1_3  = load i32, ptr addrspace(1) %pti1_3, align 4
  %di641_3 = zext i32 %di1_3 to i64
  %yo1_3  = mul i64 %di641_3, %M64
  %yi1_3  = add i64 %yo1_3, %row64
  %py1_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_3
  %_at1_3 = atomicrmw fadd ptr addrspace(1) %py1_3, float %sc1_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_3
sn1_3:
  %b1_4  = add i32 %half, 24
  %ok1_4 = icmp ult i32 %b1_4, %B
  br i1 %ok1_4, label %st1_4, label %sn1_4
st1_4:
  %v1_4   = extractelement <8 x float> %a1_out, i32 4
  %b641_4 = zext i32 %b1_4 to i64
  %pw1_4  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_4
  %w1_4   = load float, ptr addrspace(1) %pw1_4, align 4
  %sc1_4  = fmul float %v1_4, %w1_4
  %pti1_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_4
  %di1_4  = load i32, ptr addrspace(1) %pti1_4, align 4
  %di641_4 = zext i32 %di1_4 to i64
  %yo1_4  = mul i64 %di641_4, %M64
  %yi1_4  = add i64 %yo1_4, %row64
  %py1_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_4
  %_at1_4 = atomicrmw fadd ptr addrspace(1) %py1_4, float %sc1_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_4
sn1_4:
  %b1_5  = add i32 %half, 26
  %ok1_5 = icmp ult i32 %b1_5, %B
  br i1 %ok1_5, label %st1_5, label %sn1_5
st1_5:
  %v1_5   = extractelement <8 x float> %a1_out, i32 5
  %b641_5 = zext i32 %b1_5 to i64
  %pw1_5  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_5
  %w1_5   = load float, ptr addrspace(1) %pw1_5, align 4
  %sc1_5  = fmul float %v1_5, %w1_5
  %pti1_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_5
  %di1_5  = load i32, ptr addrspace(1) %pti1_5, align 4
  %di641_5 = zext i32 %di1_5 to i64
  %yo1_5  = mul i64 %di641_5, %M64
  %yi1_5  = add i64 %yo1_5, %row64
  %py1_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_5
  %_at1_5 = atomicrmw fadd ptr addrspace(1) %py1_5, float %sc1_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_5
sn1_5:
  %b1_6  = add i32 %half, 28
  %ok1_6 = icmp ult i32 %b1_6, %B
  br i1 %ok1_6, label %st1_6, label %sn1_6
st1_6:
  %v1_6   = extractelement <8 x float> %a1_out, i32 6
  %b641_6 = zext i32 %b1_6 to i64
  %pw1_6  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_6
  %w1_6   = load float, ptr addrspace(1) %pw1_6, align 4
  %sc1_6  = fmul float %v1_6, %w1_6
  %pti1_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_6
  %di1_6  = load i32, ptr addrspace(1) %pti1_6, align 4
  %di641_6 = zext i32 %di1_6 to i64
  %yo1_6  = mul i64 %di641_6, %M64
  %yi1_6  = add i64 %yo1_6, %row64
  %py1_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_6
  %_at1_6 = atomicrmw fadd ptr addrspace(1) %py1_6, float %sc1_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_6
sn1_6:
  %b1_7  = add i32 %half, 30
  %ok1_7 = icmp ult i32 %b1_7, %B
  br i1 %ok1_7, label %st1_7, label %sn1_7
st1_7:
  %v1_7   = extractelement <8 x float> %a1_out, i32 7
  %b641_7 = zext i32 %b1_7 to i64
  %pw1_7  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_7
  %w1_7   = load float, ptr addrspace(1) %pw1_7, align 4
  %sc1_7  = fmul float %v1_7, %w1_7
  %pti1_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_7
  %di1_7  = load i32, ptr addrspace(1) %pti1_7, align 4
  %di641_7 = zext i32 %di1_7 to i64
  %yo1_7  = mul i64 %di641_7, %M64
  %yi1_7  = add i64 %yo1_7, %row64
  %py1_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_7
  %_at1_7 = atomicrmw fadd ptr addrspace(1) %py1_7, float %sc1_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_7
sn1_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_moe_dn_scatter_iq2xxs_wmma32_f16_w32 — LDS-LUT Vectorized Mega-MoE Dn
; ============================================================================
define amdgpu_kernel void @ds41_moe_dn_scatter_iq2xxs_wmma32_f16_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y_f32,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %iq2_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 22720
  %ks_glb  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %tid64   = zext i32 %tid to i64
  %t128    = add i64 %tid64, 128
  %t256    = add i64 %tid64, 256
  %pg0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tid64
  %pg1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %t128
  %pk0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %v0  = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %v1  = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %vk  = load <4 x i32>, ptr addrspace(1) %pk0, align 16
  %d0  = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %tid64
  %d1  = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %t128
  %dk  = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %t256
  store <4 x i32> %v0, ptr addrspace(3) %d0, align 16
  store <4 x i32> %v1, ptr addrspace(3) %d1, align 16
  store <4 x i32> %vk, ptr addrspace(3) %dk, align 16
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %mblk, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mid_u64 = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wa_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mid_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %w_arr   = inttoptr i64 %wa_u64 to ptr addrspace(1)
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
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %mid_in, i64 %x1_off
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi   = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %acc0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %a0_hi_e, %bloop_hi_end ]
  %acc1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %a1_hi_e, %bloop_hi_end ]
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 66
  %blk_hi  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %d_hi = call float @w4_load_f16(ptr addrspace(1) %blk_hi)
  br label %sloop_hi
sloop_hi:
  %ib_hi  = phi i32 [ 0, %bloop_hi ], [ %ib_hi_n, %sloop_hi ]
  %sa0_hi = phi <8 x float> [ %acc0_hi, %bloop_hi ], [ %sa0_hi_2, %sloop_hi ]
  %sa1_hi = phi <8 x float> [ %acc1_hi, %bloop_hi ], [ %sa1_hi_2, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %px0a_hi  = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %px0b2_hi = getelementptr inbounds half, ptr addrspace(1) %px0a_hi, i64 16
  %xa0a_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_hi)
  %xa0b_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_hi)
  %px1a_hi  = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %px1b2_hi = getelementptr inbounds half, ptr addrspace(1) %px1a_hi, i64 16
  %xa1a_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1a_hi)
  %xa1b_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1b2_hi)
  %dhi_ib8  = shl i64 %ib64_hi, 3
  %dhi_qo   = add i64 %dhi_ib8, 2
  %dhi_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blk_hi, i64 %dhi_qo
  %dhi_qs   = load <2 x i32>, ptr addrspace(1) %dhi_pq8, align 2
  %dhi_q32  = extractelement <2 x i32> %dhi_qs, i32 0
  %dhi_s32  = extractelement <2 x i32> %dhi_qs, i32 1
  %dhi_scr  = lshr i32 %dhi_s32, 28
  %dhi_scf  = uitofp i32 %dhi_scr to float
  %dhi_sch  = fadd float %dhi_scf, 5.000000e-01
  %dhi_dba  = fmul float %d_hi, %dhi_sch
  %dhi_db   = fmul float %dhi_dba, 2.500000e-01
  %dhi_g0i = and i32 %dhi_q32, 255
  %dhi_si0 = and i32 %dhi_s32, 127
  %dhi_g0_64 = zext i32 %dhi_g0i to i64
  %dhi_pg0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_g0_64
  %dhi_gr0 = load <4 x i32>, ptr addrspace(3) %dhi_pg0, align 16
  %dhi_si0_64 = zext i32 %dhi_si0 to i64
  %dhi_sk0 = add i64 %dhi_si0_64, 256
  %dhi_ps0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_sk0
  %dhi_sm0 = load <4 x i32>, ptr addrspace(3) %dhi_ps0, align 16
  %dhi_gs0 = xor <4 x i32> %dhi_gr0, %dhi_sm0
  %dhi_gh0 = bitcast <4 x i32> %dhi_gs0 to <8 x half>
  %dhi_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh0, float %dhi_db)
  %dhi_q1r = lshr i32 %dhi_q32, 8
  %dhi_g1i = and i32 %dhi_q1r, 255
  %dhi_s1r = lshr i32 %dhi_s32, 7
  %dhi_si1 = and i32 %dhi_s1r, 127
  %dhi_g1_64 = zext i32 %dhi_g1i to i64
  %dhi_pg1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_g1_64
  %dhi_gr1 = load <4 x i32>, ptr addrspace(3) %dhi_pg1, align 16
  %dhi_si1_64 = zext i32 %dhi_si1 to i64
  %dhi_sk1 = add i64 %dhi_si1_64, 256
  %dhi_ps1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_sk1
  %dhi_sm1 = load <4 x i32>, ptr addrspace(3) %dhi_ps1, align 16
  %dhi_gs1 = xor <4 x i32> %dhi_gr1, %dhi_sm1
  %dhi_gh1 = bitcast <4 x i32> %dhi_gs1 to <8 x half>
  %dhi_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh1, float %dhi_db)
  %dhi_q2r = lshr i32 %dhi_q32, 16
  %dhi_g2i = and i32 %dhi_q2r, 255
  %dhi_s2r = lshr i32 %dhi_s32, 14
  %dhi_si2 = and i32 %dhi_s2r, 127
  %dhi_g2_64 = zext i32 %dhi_g2i to i64
  %dhi_pg2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_g2_64
  %dhi_gr2 = load <4 x i32>, ptr addrspace(3) %dhi_pg2, align 16
  %dhi_si2_64 = zext i32 %dhi_si2 to i64
  %dhi_sk2 = add i64 %dhi_si2_64, 256
  %dhi_ps2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_sk2
  %dhi_sm2 = load <4 x i32>, ptr addrspace(3) %dhi_ps2, align 16
  %dhi_gs2 = xor <4 x i32> %dhi_gr2, %dhi_sm2
  %dhi_gh2 = bitcast <4 x i32> %dhi_gs2 to <8 x half>
  %dhi_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh2, float %dhi_db)
  %dhi_q3r = lshr i32 %dhi_q32, 24
  %dhi_g3i = add i32 %dhi_q3r, 0
  %dhi_s3r = lshr i32 %dhi_s32, 21
  %dhi_si3 = and i32 %dhi_s3r, 127
  %dhi_g3_64 = zext i32 %dhi_g3i to i64
  %dhi_pg3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_g3_64
  %dhi_gr3 = load <4 x i32>, ptr addrspace(3) %dhi_pg3, align 16
  %dhi_si3_64 = zext i32 %dhi_si3 to i64
  %dhi_sk3 = add i64 %dhi_si3_64, 256
  %dhi_ps3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dhi_sk3
  %dhi_sm3 = load <4 x i32>, ptr addrspace(3) %dhi_ps3, align 16
  %dhi_gs3 = xor <4 x i32> %dhi_gr3, %dhi_sm3
  %dhi_gh3 = bitcast <4 x i32> %dhi_gs3 to <8 x half>
  %dhi_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh3, float %dhi_db)
  %wb0_hi = shufflevector <8 x half> %dhi_w0, <8 x half> %dhi_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wb1_hi = shufflevector <8 x half> %dhi_w2, <8 x half> %dhi_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sa0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_hi, <16 x half> %wb0_hi, <8 x float> %sa0_hi)
  %sa0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_hi, <16 x half> %wb1_hi, <8 x float> %sa0_hi_1)
  %sa1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1a_hi, <16 x half> %wb0_hi, <8 x float> %sa1_hi)
  %sa1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1b_hi, <16 x half> %wb1_hi, <8 x float> %sa1_hi_1)
  %ib_hi_n = add i32 %ib_hi, 1
  %sm_hi   = icmp ult i32 %ib_hi_n, 8
  br i1 %sm_hi, label %sloop_hi, label %bloop_hi_end
bloop_hi_end:
  %a0_hi_e = bitcast <8 x float> %sa0_hi_2 to <8 x float>
  %a1_hi_e = bitcast <8 x float> %sa1_hi_2 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  %mo_hi   = icmp ult i32 %bi_hi_n, %nb
  br i1 %mo_hi, label %bloop_hi, label %epilogue

bloop_lo:
  %bi_lo   = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %acc0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %a0_lo_e, %bloop_lo_end ]
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 66
  %blk_lo  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %d_lo = call float @w4_load_f16(ptr addrspace(1) %blk_lo)
  br label %sloop_lo
sloop_lo:
  %ib_lo  = phi i32 [ 0, %bloop_lo ], [ %ib_lo_n, %sloop_lo ]
  %sa0_lo = phi <8 x float> [ %acc0_lo, %bloop_lo ], [ %sa0_lo_2, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %px0a_lo  = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %px0b2_lo = getelementptr inbounds half, ptr addrspace(1) %px0a_lo, i64 16
  %xa0a_lo  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_lo)
  %xa0b_lo  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_lo)
  %dlo_ib8  = shl i64 %ib64_lo, 3
  %dlo_qo   = add i64 %dlo_ib8, 2
  %dlo_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blk_lo, i64 %dlo_qo
  %dlo_qs   = load <2 x i32>, ptr addrspace(1) %dlo_pq8, align 2
  %dlo_q32  = extractelement <2 x i32> %dlo_qs, i32 0
  %dlo_s32  = extractelement <2 x i32> %dlo_qs, i32 1
  %dlo_scr  = lshr i32 %dlo_s32, 28
  %dlo_scf  = uitofp i32 %dlo_scr to float
  %dlo_sch  = fadd float %dlo_scf, 5.000000e-01
  %dlo_dba  = fmul float %d_lo, %dlo_sch
  %dlo_db   = fmul float %dlo_dba, 2.500000e-01
  %dlo_g0i = and i32 %dlo_q32, 255
  %dlo_si0 = and i32 %dlo_s32, 127
  %dlo_g0_64 = zext i32 %dlo_g0i to i64
  %dlo_pg0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_g0_64
  %dlo_gr0 = load <4 x i32>, ptr addrspace(3) %dlo_pg0, align 16
  %dlo_si0_64 = zext i32 %dlo_si0 to i64
  %dlo_sk0 = add i64 %dlo_si0_64, 256
  %dlo_ps0 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_sk0
  %dlo_sm0 = load <4 x i32>, ptr addrspace(3) %dlo_ps0, align 16
  %dlo_gs0 = xor <4 x i32> %dlo_gr0, %dlo_sm0
  %dlo_gh0 = bitcast <4 x i32> %dlo_gs0 to <8 x half>
  %dlo_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh0, float %dlo_db)
  %dlo_q1r = lshr i32 %dlo_q32, 8
  %dlo_g1i = and i32 %dlo_q1r, 255
  %dlo_s1r = lshr i32 %dlo_s32, 7
  %dlo_si1 = and i32 %dlo_s1r, 127
  %dlo_g1_64 = zext i32 %dlo_g1i to i64
  %dlo_pg1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_g1_64
  %dlo_gr1 = load <4 x i32>, ptr addrspace(3) %dlo_pg1, align 16
  %dlo_si1_64 = zext i32 %dlo_si1 to i64
  %dlo_sk1 = add i64 %dlo_si1_64, 256
  %dlo_ps1 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_sk1
  %dlo_sm1 = load <4 x i32>, ptr addrspace(3) %dlo_ps1, align 16
  %dlo_gs1 = xor <4 x i32> %dlo_gr1, %dlo_sm1
  %dlo_gh1 = bitcast <4 x i32> %dlo_gs1 to <8 x half>
  %dlo_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh1, float %dlo_db)
  %dlo_q2r = lshr i32 %dlo_q32, 16
  %dlo_g2i = and i32 %dlo_q2r, 255
  %dlo_s2r = lshr i32 %dlo_s32, 14
  %dlo_si2 = and i32 %dlo_s2r, 127
  %dlo_g2_64 = zext i32 %dlo_g2i to i64
  %dlo_pg2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_g2_64
  %dlo_gr2 = load <4 x i32>, ptr addrspace(3) %dlo_pg2, align 16
  %dlo_si2_64 = zext i32 %dlo_si2 to i64
  %dlo_sk2 = add i64 %dlo_si2_64, 256
  %dlo_ps2 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_sk2
  %dlo_sm2 = load <4 x i32>, ptr addrspace(3) %dlo_ps2, align 16
  %dlo_gs2 = xor <4 x i32> %dlo_gr2, %dlo_sm2
  %dlo_gh2 = bitcast <4 x i32> %dlo_gs2 to <8 x half>
  %dlo_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh2, float %dlo_db)
  %dlo_q3r = lshr i32 %dlo_q32, 24
  %dlo_g3i = add i32 %dlo_q3r, 0
  %dlo_s3r = lshr i32 %dlo_s32, 21
  %dlo_si3 = and i32 %dlo_s3r, 127
  %dlo_g3_64 = zext i32 %dlo_g3i to i64
  %dlo_pg3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_g3_64
  %dlo_gr3 = load <4 x i32>, ptr addrspace(3) %dlo_pg3, align 16
  %dlo_si3_64 = zext i32 %dlo_si3 to i64
  %dlo_sk3 = add i64 %dlo_si3_64, 256
  %dlo_ps3 = getelementptr inbounds [384 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2_lds, i64 0, i64 %dlo_sk3
  %dlo_sm3 = load <4 x i32>, ptr addrspace(3) %dlo_ps3, align 16
  %dlo_gs3 = xor <4 x i32> %dlo_gr3, %dlo_sm3
  %dlo_gh3 = bitcast <4 x i32> %dlo_gs3 to <8 x half>
  %dlo_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh3, float %dlo_db)
  %wb0_lo = shufflevector <8 x half> %dlo_w0, <8 x half> %dlo_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wb1_lo = shufflevector <8 x half> %dlo_w2, <8 x half> %dlo_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sa0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_lo, <16 x half> %wb0_lo, <8 x float> %sa0_lo)
  %sa0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_lo, <16 x half> %wb1_lo, <8 x float> %sa0_lo_1)
  %ib_lo_n = add i32 %ib_lo, 1
  %sm_lo   = icmp ult i32 %ib_lo_n, 8
  br i1 %sm_lo, label %sloop_lo, label %bloop_lo_end
bloop_lo_end:
  %a0_lo_e = bitcast <8 x float> %sa0_lo_2 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  %mo_lo   = icmp ult i32 %bi_lo_n, %nb
  br i1 %mo_lo, label %bloop_lo, label %epilogue

epilogue:
  %a0_out = phi <8 x float> [ %a0_hi_e, %bloop_hi_end ], [ %a0_lo_e, %bloop_lo_end ]
  %a1_out = phi <8 x float> [ %a1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  br i1 %row_ok, label %do_st0, label %exit
do_st0:
  %b0_0  = add i32 %half, 0
  %ok0_0 = icmp ult i32 %b0_0, %B
  br i1 %ok0_0, label %st0_0, label %sn0_0
st0_0:
  %v0_0   = extractelement <8 x float> %a0_out, i32 0
  %b640_0 = zext i32 %b0_0 to i64
  %pw0_0  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_0
  %w0_0   = load float, ptr addrspace(1) %pw0_0, align 4
  %sc0_0  = fmul float %v0_0, %w0_0
  %pti0_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_0
  %di0_0  = load i32, ptr addrspace(1) %pti0_0, align 4
  %di640_0 = zext i32 %di0_0 to i64
  %yo0_0  = mul i64 %di640_0, %M64
  %yi0_0  = add i64 %yo0_0, %row64
  %py0_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_0
  %_at0_0 = atomicrmw fadd ptr addrspace(1) %py0_0, float %sc0_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_0
sn0_0:
  %b0_1  = add i32 %half, 2
  %ok0_1 = icmp ult i32 %b0_1, %B
  br i1 %ok0_1, label %st0_1, label %sn0_1
st0_1:
  %v0_1   = extractelement <8 x float> %a0_out, i32 1
  %b640_1 = zext i32 %b0_1 to i64
  %pw0_1  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_1
  %w0_1   = load float, ptr addrspace(1) %pw0_1, align 4
  %sc0_1  = fmul float %v0_1, %w0_1
  %pti0_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_1
  %di0_1  = load i32, ptr addrspace(1) %pti0_1, align 4
  %di640_1 = zext i32 %di0_1 to i64
  %yo0_1  = mul i64 %di640_1, %M64
  %yi0_1  = add i64 %yo0_1, %row64
  %py0_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_1
  %_at0_1 = atomicrmw fadd ptr addrspace(1) %py0_1, float %sc0_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_1
sn0_1:
  %b0_2  = add i32 %half, 4
  %ok0_2 = icmp ult i32 %b0_2, %B
  br i1 %ok0_2, label %st0_2, label %sn0_2
st0_2:
  %v0_2   = extractelement <8 x float> %a0_out, i32 2
  %b640_2 = zext i32 %b0_2 to i64
  %pw0_2  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_2
  %w0_2   = load float, ptr addrspace(1) %pw0_2, align 4
  %sc0_2  = fmul float %v0_2, %w0_2
  %pti0_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_2
  %di0_2  = load i32, ptr addrspace(1) %pti0_2, align 4
  %di640_2 = zext i32 %di0_2 to i64
  %yo0_2  = mul i64 %di640_2, %M64
  %yi0_2  = add i64 %yo0_2, %row64
  %py0_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_2
  %_at0_2 = atomicrmw fadd ptr addrspace(1) %py0_2, float %sc0_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_2
sn0_2:
  %b0_3  = add i32 %half, 6
  %ok0_3 = icmp ult i32 %b0_3, %B
  br i1 %ok0_3, label %st0_3, label %sn0_3
st0_3:
  %v0_3   = extractelement <8 x float> %a0_out, i32 3
  %b640_3 = zext i32 %b0_3 to i64
  %pw0_3  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_3
  %w0_3   = load float, ptr addrspace(1) %pw0_3, align 4
  %sc0_3  = fmul float %v0_3, %w0_3
  %pti0_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_3
  %di0_3  = load i32, ptr addrspace(1) %pti0_3, align 4
  %di640_3 = zext i32 %di0_3 to i64
  %yo0_3  = mul i64 %di640_3, %M64
  %yi0_3  = add i64 %yo0_3, %row64
  %py0_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_3
  %_at0_3 = atomicrmw fadd ptr addrspace(1) %py0_3, float %sc0_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_3
sn0_3:
  %b0_4  = add i32 %half, 8
  %ok0_4 = icmp ult i32 %b0_4, %B
  br i1 %ok0_4, label %st0_4, label %sn0_4
st0_4:
  %v0_4   = extractelement <8 x float> %a0_out, i32 4
  %b640_4 = zext i32 %b0_4 to i64
  %pw0_4  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_4
  %w0_4   = load float, ptr addrspace(1) %pw0_4, align 4
  %sc0_4  = fmul float %v0_4, %w0_4
  %pti0_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_4
  %di0_4  = load i32, ptr addrspace(1) %pti0_4, align 4
  %di640_4 = zext i32 %di0_4 to i64
  %yo0_4  = mul i64 %di640_4, %M64
  %yi0_4  = add i64 %yo0_4, %row64
  %py0_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_4
  %_at0_4 = atomicrmw fadd ptr addrspace(1) %py0_4, float %sc0_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_4
sn0_4:
  %b0_5  = add i32 %half, 10
  %ok0_5 = icmp ult i32 %b0_5, %B
  br i1 %ok0_5, label %st0_5, label %sn0_5
st0_5:
  %v0_5   = extractelement <8 x float> %a0_out, i32 5
  %b640_5 = zext i32 %b0_5 to i64
  %pw0_5  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_5
  %w0_5   = load float, ptr addrspace(1) %pw0_5, align 4
  %sc0_5  = fmul float %v0_5, %w0_5
  %pti0_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_5
  %di0_5  = load i32, ptr addrspace(1) %pti0_5, align 4
  %di640_5 = zext i32 %di0_5 to i64
  %yo0_5  = mul i64 %di640_5, %M64
  %yi0_5  = add i64 %yo0_5, %row64
  %py0_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_5
  %_at0_5 = atomicrmw fadd ptr addrspace(1) %py0_5, float %sc0_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_5
sn0_5:
  %b0_6  = add i32 %half, 12
  %ok0_6 = icmp ult i32 %b0_6, %B
  br i1 %ok0_6, label %st0_6, label %sn0_6
st0_6:
  %v0_6   = extractelement <8 x float> %a0_out, i32 6
  %b640_6 = zext i32 %b0_6 to i64
  %pw0_6  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_6
  %w0_6   = load float, ptr addrspace(1) %pw0_6, align 4
  %sc0_6  = fmul float %v0_6, %w0_6
  %pti0_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_6
  %di0_6  = load i32, ptr addrspace(1) %pti0_6, align 4
  %di640_6 = zext i32 %di0_6 to i64
  %yo0_6  = mul i64 %di640_6, %M64
  %yi0_6  = add i64 %yo0_6, %row64
  %py0_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_6
  %_at0_6 = atomicrmw fadd ptr addrspace(1) %py0_6, float %sc0_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_6
sn0_6:
  %b0_7  = add i32 %half, 14
  %ok0_7 = icmp ult i32 %b0_7, %B
  br i1 %ok0_7, label %st0_7, label %sn0_7
st0_7:
  %v0_7   = extractelement <8 x float> %a0_out, i32 7
  %b640_7 = zext i32 %b0_7 to i64
  %pw0_7  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_7
  %w0_7   = load float, ptr addrspace(1) %pw0_7, align 4
  %sc0_7  = fmul float %v0_7, %w0_7
  %pti0_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_7
  %di0_7  = load i32, ptr addrspace(1) %pti0_7, align 4
  %di640_7 = zext i32 %di0_7 to i64
  %yo0_7  = mul i64 %di640_7, %M64
  %yi0_7  = add i64 %yo0_7, %row64
  %py0_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_7
  %_at0_7 = atomicrmw fadd ptr addrspace(1) %py0_7, float %sc0_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_7
sn0_7:
  br i1 %has_hi, label %do_st1, label %exit
do_st1:
  %b1_0  = add i32 %half, 16
  %ok1_0 = icmp ult i32 %b1_0, %B
  br i1 %ok1_0, label %st1_0, label %sn1_0
st1_0:
  %v1_0   = extractelement <8 x float> %a1_out, i32 0
  %b641_0 = zext i32 %b1_0 to i64
  %pw1_0  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_0
  %w1_0   = load float, ptr addrspace(1) %pw1_0, align 4
  %sc1_0  = fmul float %v1_0, %w1_0
  %pti1_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_0
  %di1_0  = load i32, ptr addrspace(1) %pti1_0, align 4
  %di641_0 = zext i32 %di1_0 to i64
  %yo1_0  = mul i64 %di641_0, %M64
  %yi1_0  = add i64 %yo1_0, %row64
  %py1_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_0
  %_at1_0 = atomicrmw fadd ptr addrspace(1) %py1_0, float %sc1_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_0
sn1_0:
  %b1_1  = add i32 %half, 18
  %ok1_1 = icmp ult i32 %b1_1, %B
  br i1 %ok1_1, label %st1_1, label %sn1_1
st1_1:
  %v1_1   = extractelement <8 x float> %a1_out, i32 1
  %b641_1 = zext i32 %b1_1 to i64
  %pw1_1  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_1
  %w1_1   = load float, ptr addrspace(1) %pw1_1, align 4
  %sc1_1  = fmul float %v1_1, %w1_1
  %pti1_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_1
  %di1_1  = load i32, ptr addrspace(1) %pti1_1, align 4
  %di641_1 = zext i32 %di1_1 to i64
  %yo1_1  = mul i64 %di641_1, %M64
  %yi1_1  = add i64 %yo1_1, %row64
  %py1_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_1
  %_at1_1 = atomicrmw fadd ptr addrspace(1) %py1_1, float %sc1_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_1
sn1_1:
  %b1_2  = add i32 %half, 20
  %ok1_2 = icmp ult i32 %b1_2, %B
  br i1 %ok1_2, label %st1_2, label %sn1_2
st1_2:
  %v1_2   = extractelement <8 x float> %a1_out, i32 2
  %b641_2 = zext i32 %b1_2 to i64
  %pw1_2  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_2
  %w1_2   = load float, ptr addrspace(1) %pw1_2, align 4
  %sc1_2  = fmul float %v1_2, %w1_2
  %pti1_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_2
  %di1_2  = load i32, ptr addrspace(1) %pti1_2, align 4
  %di641_2 = zext i32 %di1_2 to i64
  %yo1_2  = mul i64 %di641_2, %M64
  %yi1_2  = add i64 %yo1_2, %row64
  %py1_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_2
  %_at1_2 = atomicrmw fadd ptr addrspace(1) %py1_2, float %sc1_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_2
sn1_2:
  %b1_3  = add i32 %half, 22
  %ok1_3 = icmp ult i32 %b1_3, %B
  br i1 %ok1_3, label %st1_3, label %sn1_3
st1_3:
  %v1_3   = extractelement <8 x float> %a1_out, i32 3
  %b641_3 = zext i32 %b1_3 to i64
  %pw1_3  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_3
  %w1_3   = load float, ptr addrspace(1) %pw1_3, align 4
  %sc1_3  = fmul float %v1_3, %w1_3
  %pti1_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_3
  %di1_3  = load i32, ptr addrspace(1) %pti1_3, align 4
  %di641_3 = zext i32 %di1_3 to i64
  %yo1_3  = mul i64 %di641_3, %M64
  %yi1_3  = add i64 %yo1_3, %row64
  %py1_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_3
  %_at1_3 = atomicrmw fadd ptr addrspace(1) %py1_3, float %sc1_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_3
sn1_3:
  %b1_4  = add i32 %half, 24
  %ok1_4 = icmp ult i32 %b1_4, %B
  br i1 %ok1_4, label %st1_4, label %sn1_4
st1_4:
  %v1_4   = extractelement <8 x float> %a1_out, i32 4
  %b641_4 = zext i32 %b1_4 to i64
  %pw1_4  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_4
  %w1_4   = load float, ptr addrspace(1) %pw1_4, align 4
  %sc1_4  = fmul float %v1_4, %w1_4
  %pti1_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_4
  %di1_4  = load i32, ptr addrspace(1) %pti1_4, align 4
  %di641_4 = zext i32 %di1_4 to i64
  %yo1_4  = mul i64 %di641_4, %M64
  %yi1_4  = add i64 %yo1_4, %row64
  %py1_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_4
  %_at1_4 = atomicrmw fadd ptr addrspace(1) %py1_4, float %sc1_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_4
sn1_4:
  %b1_5  = add i32 %half, 26
  %ok1_5 = icmp ult i32 %b1_5, %B
  br i1 %ok1_5, label %st1_5, label %sn1_5
st1_5:
  %v1_5   = extractelement <8 x float> %a1_out, i32 5
  %b641_5 = zext i32 %b1_5 to i64
  %pw1_5  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_5
  %w1_5   = load float, ptr addrspace(1) %pw1_5, align 4
  %sc1_5  = fmul float %v1_5, %w1_5
  %pti1_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_5
  %di1_5  = load i32, ptr addrspace(1) %pti1_5, align 4
  %di641_5 = zext i32 %di1_5 to i64
  %yo1_5  = mul i64 %di641_5, %M64
  %yi1_5  = add i64 %yo1_5, %row64
  %py1_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_5
  %_at1_5 = atomicrmw fadd ptr addrspace(1) %py1_5, float %sc1_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_5
sn1_5:
  %b1_6  = add i32 %half, 28
  %ok1_6 = icmp ult i32 %b1_6, %B
  br i1 %ok1_6, label %st1_6, label %sn1_6
st1_6:
  %v1_6   = extractelement <8 x float> %a1_out, i32 6
  %b641_6 = zext i32 %b1_6 to i64
  %pw1_6  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_6
  %w1_6   = load float, ptr addrspace(1) %pw1_6, align 4
  %sc1_6  = fmul float %v1_6, %w1_6
  %pti1_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_6
  %di1_6  = load i32, ptr addrspace(1) %pti1_6, align 4
  %di641_6 = zext i32 %di1_6 to i64
  %yo1_6  = mul i64 %di641_6, %M64
  %yi1_6  = add i64 %yo1_6, %row64
  %py1_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_6
  %_at1_6 = atomicrmw fadd ptr addrspace(1) %py1_6, float %sc1_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_6
sn1_6:
  %b1_7  = add i32 %half, 30
  %ok1_7 = icmp ult i32 %b1_7, %B
  br i1 %ok1_7, label %st1_7, label %sn1_7
st1_7:
  %v1_7   = extractelement <8 x float> %a1_out, i32 7
  %b641_7 = zext i32 %b1_7 to i64
  %pw1_7  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_7
  %w1_7   = load float, ptr addrspace(1) %pw1_7, align 4
  %sc1_7  = fmul float %v1_7, %w1_7
  %pti1_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_7
  %di1_7  = load i32, ptr addrspace(1) %pti1_7, align 4
  %di641_7 = zext i32 %di1_7 to i64
  %yo1_7  = mul i64 %di641_7, %M64
  %yi1_7  = add i64 %yo1_7, %row64
  %py1_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_7
  %_at1_7 = atomicrmw fadd ptr addrspace(1) %py1_7, float %sc1_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_7
sn1_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_moe_dn_scatter_iq2xs_wmma32_f16_w32 — LDS-LUT Vectorized Mega-MoE Dn
; ============================================================================
define amdgpu_kernel void @ds41_moe_dn_scatter_iq2xs_wmma32_f16_w32(
    ptr addrspace(1) noalias readonly %descs,
    ptr addrspace(1) noalias %y_f32,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %n_mblocks) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %iq2_glb = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 26816
  %ks_glb  = getelementptr inbounds i8, ptr addrspace(1) %luts, i64 67776
  %tid64   = zext i32 %tid to i64
  %pg0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tid64
  %vg0 = load <4 x i32>, ptr addrspace(1) %pg0, align 16
  %dg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %tid64
  store <4 x i32> %vg0, ptr addrspace(3) %dg0, align 16
  %tg1 = add i64 %tid64, 128
  %pg1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tg1
  %vg1 = load <4 x i32>, ptr addrspace(1) %pg1, align 16
  %dg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %tg1
  store <4 x i32> %vg1, ptr addrspace(3) %dg1, align 16
  %tg2 = add i64 %tid64, 256
  %pg2 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tg2
  %vg2 = load <4 x i32>, ptr addrspace(1) %pg2, align 16
  %dg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %tg2
  store <4 x i32> %vg2, ptr addrspace(3) %dg2, align 16
  %tg3 = add i64 %tid64, 384
  %pg3 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_glb, i64 %tg3
  %vg3 = load <4 x i32>, ptr addrspace(1) %pg3, align 16
  %dg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %tg3
  store <4 x i32> %vg3, ptr addrspace(3) %dg3, align 16
  %tk0 = add i64 %tid64, 512
  %pk0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_glb, i64 %tid64
  %vk  = load <4 x i32>, ptr addrspace(1) %pk0, align 16
  %dk  = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %tk0
  store <4 x i32> %vk, ptr addrspace(3) %dk, align 16
  call void @llvm.amdgcn.s.barrier()
  %tile = udiv i32 %gid, %n_mblocks
  %mblk = urem i32 %gid, %n_mblocks
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %wg_m0 = shl i32 %mblk, 6
  %w_m0  = shl i32 %wave, 4
  %m0    = add i32 %wg_m0, %w_m0
  %ok_w  = icmp ult i32 %m0, %M
  br i1 %ok_w, label %prep, label %exit

prep:
  %tile64  = zext i32 %tile to i64
  %doff    = mul i64 %tile64, 48
  %dp      = getelementptr inbounds i8, ptr addrspace(1) %descs, i64 %doff
  %wd_u64  = load i64, ptr addrspace(1) %dp, align 8
  %dp_m    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 8
  %mid_u64 = load i64, ptr addrspace(1) %dp_m, align 8
  %dp_t    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 16
  %ti_u64  = load i64, ptr addrspace(1) %dp_t, align 8
  %dp_w    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 24
  %wa_u64  = load i64, ptr addrspace(1) %dp_w, align 8
  %dp_b    = getelementptr inbounds i8, ptr addrspace(1) %dp, i64 32
  %B       = load i32, ptr addrspace(1) %dp_b, align 4
  %Wd      = inttoptr i64 %wd_u64 to ptr addrspace(1)
  %mid_in  = inttoptr i64 %mid_u64 to ptr addrspace(1)
  %tok_idx = inttoptr i64 %ti_u64 to ptr addrspace(1)
  %w_arr   = inttoptr i64 %wa_u64 to ptr addrspace(1)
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
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %Wd, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %mid_in, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %mid_in, i64 %x1_off
  br i1 %has_hi, label %bloop_hi, label %bloop_lo

bloop_hi:
  %bi_hi   = phi i32 [ 0, %prep ], [ %bi_hi_n, %bloop_hi_end ]
  %acc0_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %a0_hi_e, %bloop_hi_end ]
  %acc1_hi = phi <8 x float> [ zeroinitializer, %prep ], [ %a1_hi_e, %bloop_hi_end ]
  %bi64_hi = zext i32 %bi_hi to i64
  %boff_hi = mul i64 %bi64_hi, 74
  %blk_hi  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff_hi
  %kb64_hi = shl i64 %bi64_hi, 8
  %px0b_hi = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_hi
  %px1b_hi = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64_hi
  %d_hi = call float @w4_load_f16(ptr addrspace(1) %blk_hi)
  br label %sloop_hi
sloop_hi:
  %ib_hi  = phi i32 [ 0, %bloop_hi ], [ %ib_hi_n, %sloop_hi ]
  %sa0_hi = phi <8 x float> [ %acc0_hi, %bloop_hi ], [ %sa0_hi_2, %sloop_hi ]
  %sa1_hi = phi <8 x float> [ %acc1_hi, %bloop_hi ], [ %sa1_hi_2, %sloop_hi ]
  %ib64_hi = zext i32 %ib_hi to i64
  %k0_hi   = shl i64 %ib64_hi, 5
  %px0a_hi  = getelementptr inbounds half, ptr addrspace(1) %px0b_hi, i64 %k0_hi
  %px0b2_hi = getelementptr inbounds half, ptr addrspace(1) %px0a_hi, i64 16
  %xa0a_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_hi)
  %xa0b_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_hi)
  %px1a_hi  = getelementptr inbounds half, ptr addrspace(1) %px1b_hi, i64 %k0_hi
  %px1b2_hi = getelementptr inbounds half, ptr addrspace(1) %px1a_hi, i64 16
  %xa1a_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1a_hi)
  %xa1b_hi  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1b2_hi)
  %dhi_ib8  = shl i64 %ib64_hi, 3
  %dhi_qo0  = add i64 %dhi_ib8, 2
  %dhi_sco  = add i64 %ib64_hi, 66
  %dhi_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blk_hi, i64 %dhi_qo0
  %dhi_psc  = getelementptr inbounds i8, ptr addrspace(1) %blk_hi, i64 %dhi_sco
  %dhi_qv   = load <2 x i32>, ptr addrspace(1) %dhi_pq8, align 2
  %dhi_q01  = extractelement <2 x i32> %dhi_qv, i32 0
  %dhi_q23  = extractelement <2 x i32> %dhi_qv, i32 1
  %dhi_scb  = load i8, ptr addrspace(1) %dhi_psc, align 1
  %dhi_sc32 = zext i8 %dhi_scb to i32
  %dhi_scl_i = and i32 %dhi_sc32, 15
  %dhi_scl_f = uitofp i32 %dhi_scl_i to float
  %dhi_scl_h = fadd float %dhi_scl_f, 5.000000e-01
  %dhi_dbl_a = fmul float %d_hi, %dhi_scl_h
  %dhi_db_lo = fmul float %dhi_dbl_a, 2.500000e-01
  %dhi_sch_i = lshr i32 %dhi_sc32, 4
  %dhi_sch_f = uitofp i32 %dhi_sch_i to float
  %dhi_sch_h = fadd float %dhi_sch_f, 5.000000e-01
  %dhi_dbh_a = fmul float %d_hi, %dhi_sch_h
  %dhi_db_hi = fmul float %dhi_dbh_a, 2.500000e-01
  %dhi_q0 = and i32 %dhi_q01, 65535
  %dhi_g0i = and i32 %dhi_q0, 511
  %dhi_si0 = lshr i32 %dhi_q0, 9
  %dhi_g0_64 = zext i32 %dhi_g0i to i64
  %dhi_pg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_g0_64
  %dhi_gr0 = load <4 x i32>, ptr addrspace(3) %dhi_pg0, align 16
  %dhi_si0_64 = zext i32 %dhi_si0 to i64
  %dhi_sk0 = add i64 %dhi_si0_64, 512
  %dhi_ps0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_sk0
  %dhi_sm0 = load <4 x i32>, ptr addrspace(3) %dhi_ps0, align 16
  %dhi_gs0 = xor <4 x i32> %dhi_gr0, %dhi_sm0
  %dhi_gh0 = bitcast <4 x i32> %dhi_gs0 to <8 x half>
  %dhi_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh0, float %dhi_db_lo)
  %dhi_q1 = lshr i32 %dhi_q01, 16
  %dhi_g1i = and i32 %dhi_q1, 511
  %dhi_si1 = lshr i32 %dhi_q1, 9
  %dhi_g1_64 = zext i32 %dhi_g1i to i64
  %dhi_pg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_g1_64
  %dhi_gr1 = load <4 x i32>, ptr addrspace(3) %dhi_pg1, align 16
  %dhi_si1_64 = zext i32 %dhi_si1 to i64
  %dhi_sk1 = add i64 %dhi_si1_64, 512
  %dhi_ps1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_sk1
  %dhi_sm1 = load <4 x i32>, ptr addrspace(3) %dhi_ps1, align 16
  %dhi_gs1 = xor <4 x i32> %dhi_gr1, %dhi_sm1
  %dhi_gh1 = bitcast <4 x i32> %dhi_gs1 to <8 x half>
  %dhi_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh1, float %dhi_db_lo)
  %dhi_q2 = and i32 %dhi_q23, 65535
  %dhi_g2i = and i32 %dhi_q2, 511
  %dhi_si2 = lshr i32 %dhi_q2, 9
  %dhi_g2_64 = zext i32 %dhi_g2i to i64
  %dhi_pg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_g2_64
  %dhi_gr2 = load <4 x i32>, ptr addrspace(3) %dhi_pg2, align 16
  %dhi_si2_64 = zext i32 %dhi_si2 to i64
  %dhi_sk2 = add i64 %dhi_si2_64, 512
  %dhi_ps2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_sk2
  %dhi_sm2 = load <4 x i32>, ptr addrspace(3) %dhi_ps2, align 16
  %dhi_gs2 = xor <4 x i32> %dhi_gr2, %dhi_sm2
  %dhi_gh2 = bitcast <4 x i32> %dhi_gs2 to <8 x half>
  %dhi_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh2, float %dhi_db_hi)
  %dhi_q3 = lshr i32 %dhi_q23, 16
  %dhi_g3i = and i32 %dhi_q3, 511
  %dhi_si3 = lshr i32 %dhi_q3, 9
  %dhi_g3_64 = zext i32 %dhi_g3i to i64
  %dhi_pg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_g3_64
  %dhi_gr3 = load <4 x i32>, ptr addrspace(3) %dhi_pg3, align 16
  %dhi_si3_64 = zext i32 %dhi_si3 to i64
  %dhi_sk3 = add i64 %dhi_si3_64, 512
  %dhi_ps3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dhi_sk3
  %dhi_sm3 = load <4 x i32>, ptr addrspace(3) %dhi_ps3, align 16
  %dhi_gs3 = xor <4 x i32> %dhi_gr3, %dhi_sm3
  %dhi_gh3 = bitcast <4 x i32> %dhi_gs3 to <8 x half>
  %dhi_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dhi_gh3, float %dhi_db_hi)
  %wb0_hi = shufflevector <8 x half> %dhi_w0, <8 x half> %dhi_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wb1_hi = shufflevector <8 x half> %dhi_w2, <8 x half> %dhi_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sa0_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_hi, <16 x half> %wb0_hi, <8 x float> %sa0_hi)
  %sa0_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_hi, <16 x half> %wb1_hi, <8 x float> %sa0_hi_1)
  %sa1_hi_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1a_hi, <16 x half> %wb0_hi, <8 x float> %sa1_hi)
  %sa1_hi_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1b_hi, <16 x half> %wb1_hi, <8 x float> %sa1_hi_1)
  %ib_hi_n = add i32 %ib_hi, 1
  %sm_hi   = icmp ult i32 %ib_hi_n, 8
  br i1 %sm_hi, label %sloop_hi, label %bloop_hi_end
bloop_hi_end:
  %a0_hi_e = bitcast <8 x float> %sa0_hi_2 to <8 x float>
  %a1_hi_e = bitcast <8 x float> %sa1_hi_2 to <8 x float>
  %bi_hi_n = add i32 %bi_hi, 1
  %mo_hi   = icmp ult i32 %bi_hi_n, %nb
  br i1 %mo_hi, label %bloop_hi, label %epilogue

bloop_lo:
  %bi_lo   = phi i32 [ 0, %prep ], [ %bi_lo_n, %bloop_lo_end ]
  %acc0_lo = phi <8 x float> [ zeroinitializer, %prep ], [ %a0_lo_e, %bloop_lo_end ]
  %bi64_lo = zext i32 %bi_lo to i64
  %boff_lo = mul i64 %bi64_lo, 74
  %blk_lo  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff_lo
  %kb64_lo = shl i64 %bi64_lo, 8
  %px0b_lo = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64_lo
  %d_lo = call float @w4_load_f16(ptr addrspace(1) %blk_lo)
  br label %sloop_lo
sloop_lo:
  %ib_lo  = phi i32 [ 0, %bloop_lo ], [ %ib_lo_n, %sloop_lo ]
  %sa0_lo = phi <8 x float> [ %acc0_lo, %bloop_lo ], [ %sa0_lo_2, %sloop_lo ]
  %ib64_lo = zext i32 %ib_lo to i64
  %k0_lo   = shl i64 %ib64_lo, 5
  %px0a_lo  = getelementptr inbounds half, ptr addrspace(1) %px0b_lo, i64 %k0_lo
  %px0b2_lo = getelementptr inbounds half, ptr addrspace(1) %px0a_lo, i64 16
  %xa0a_lo  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0a_lo)
  %xa0b_lo  = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0b2_lo)
  %dlo_ib8  = shl i64 %ib64_lo, 3
  %dlo_qo0  = add i64 %dlo_ib8, 2
  %dlo_sco  = add i64 %ib64_lo, 66
  %dlo_pq8  = getelementptr inbounds i8, ptr addrspace(1) %blk_lo, i64 %dlo_qo0
  %dlo_psc  = getelementptr inbounds i8, ptr addrspace(1) %blk_lo, i64 %dlo_sco
  %dlo_qv   = load <2 x i32>, ptr addrspace(1) %dlo_pq8, align 2
  %dlo_q01  = extractelement <2 x i32> %dlo_qv, i32 0
  %dlo_q23  = extractelement <2 x i32> %dlo_qv, i32 1
  %dlo_scb  = load i8, ptr addrspace(1) %dlo_psc, align 1
  %dlo_sc32 = zext i8 %dlo_scb to i32
  %dlo_scl_i = and i32 %dlo_sc32, 15
  %dlo_scl_f = uitofp i32 %dlo_scl_i to float
  %dlo_scl_h = fadd float %dlo_scl_f, 5.000000e-01
  %dlo_dbl_a = fmul float %d_lo, %dlo_scl_h
  %dlo_db_lo = fmul float %dlo_dbl_a, 2.500000e-01
  %dlo_sch_i = lshr i32 %dlo_sc32, 4
  %dlo_sch_f = uitofp i32 %dlo_sch_i to float
  %dlo_sch_h = fadd float %dlo_sch_f, 5.000000e-01
  %dlo_dbh_a = fmul float %d_lo, %dlo_sch_h
  %dlo_db_hi = fmul float %dlo_dbh_a, 2.500000e-01
  %dlo_q0 = and i32 %dlo_q01, 65535
  %dlo_g0i = and i32 %dlo_q0, 511
  %dlo_si0 = lshr i32 %dlo_q0, 9
  %dlo_g0_64 = zext i32 %dlo_g0i to i64
  %dlo_pg0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_g0_64
  %dlo_gr0 = load <4 x i32>, ptr addrspace(3) %dlo_pg0, align 16
  %dlo_si0_64 = zext i32 %dlo_si0 to i64
  %dlo_sk0 = add i64 %dlo_si0_64, 512
  %dlo_ps0 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_sk0
  %dlo_sm0 = load <4 x i32>, ptr addrspace(3) %dlo_ps0, align 16
  %dlo_gs0 = xor <4 x i32> %dlo_gr0, %dlo_sm0
  %dlo_gh0 = bitcast <4 x i32> %dlo_gs0 to <8 x half>
  %dlo_w0  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh0, float %dlo_db_lo)
  %dlo_q1 = lshr i32 %dlo_q01, 16
  %dlo_g1i = and i32 %dlo_q1, 511
  %dlo_si1 = lshr i32 %dlo_q1, 9
  %dlo_g1_64 = zext i32 %dlo_g1i to i64
  %dlo_pg1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_g1_64
  %dlo_gr1 = load <4 x i32>, ptr addrspace(3) %dlo_pg1, align 16
  %dlo_si1_64 = zext i32 %dlo_si1 to i64
  %dlo_sk1 = add i64 %dlo_si1_64, 512
  %dlo_ps1 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_sk1
  %dlo_sm1 = load <4 x i32>, ptr addrspace(3) %dlo_ps1, align 16
  %dlo_gs1 = xor <4 x i32> %dlo_gr1, %dlo_sm1
  %dlo_gh1 = bitcast <4 x i32> %dlo_gs1 to <8 x half>
  %dlo_w1  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh1, float %dlo_db_lo)
  %dlo_q2 = and i32 %dlo_q23, 65535
  %dlo_g2i = and i32 %dlo_q2, 511
  %dlo_si2 = lshr i32 %dlo_q2, 9
  %dlo_g2_64 = zext i32 %dlo_g2i to i64
  %dlo_pg2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_g2_64
  %dlo_gr2 = load <4 x i32>, ptr addrspace(3) %dlo_pg2, align 16
  %dlo_si2_64 = zext i32 %dlo_si2 to i64
  %dlo_sk2 = add i64 %dlo_si2_64, 512
  %dlo_ps2 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_sk2
  %dlo_sm2 = load <4 x i32>, ptr addrspace(3) %dlo_ps2, align 16
  %dlo_gs2 = xor <4 x i32> %dlo_gr2, %dlo_sm2
  %dlo_gh2 = bitcast <4 x i32> %dlo_gs2 to <8 x half>
  %dlo_w2  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh2, float %dlo_db_hi)
  %dlo_q3 = lshr i32 %dlo_q23, 16
  %dlo_g3i = and i32 %dlo_q3, 511
  %dlo_si3 = lshr i32 %dlo_q3, 9
  %dlo_g3_64 = zext i32 %dlo_g3i to i64
  %dlo_pg3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_g3_64
  %dlo_gr3 = load <4 x i32>, ptr addrspace(3) %dlo_pg3, align 16
  %dlo_si3_64 = zext i32 %dlo_si3 to i64
  %dlo_sk3 = add i64 %dlo_si3_64, 512
  %dlo_ps3 = getelementptr inbounds [640 x <4 x i32>], ptr addrspace(3) @w8c_dn_iq2xs_lds, i64 0, i64 %dlo_sk3
  %dlo_sm3 = load <4 x i32>, ptr addrspace(3) %dlo_ps3, align 16
  %dlo_gs3 = xor <4 x i32> %dlo_gr3, %dlo_sm3
  %dlo_gh3 = bitcast <4 x i32> %dlo_gs3 to <8 x half>
  %dlo_w3  = call <8 x half> @w8c_mul8_pk_f16(<8 x half> %dlo_gh3, float %dlo_db_hi)
  %wb0_lo = shufflevector <8 x half> %dlo_w0, <8 x half> %dlo_w1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %wb1_lo = shufflevector <8 x half> %dlo_w2, <8 x half> %dlo_w3, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  %sa0_lo_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0a_lo, <16 x half> %wb0_lo, <8 x float> %sa0_lo)
  %sa0_lo_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0b_lo, <16 x half> %wb1_lo, <8 x float> %sa0_lo_1)
  %ib_lo_n = add i32 %ib_lo, 1
  %sm_lo   = icmp ult i32 %ib_lo_n, 8
  br i1 %sm_lo, label %sloop_lo, label %bloop_lo_end
bloop_lo_end:
  %a0_lo_e = bitcast <8 x float> %sa0_lo_2 to <8 x float>
  %bi_lo_n = add i32 %bi_lo, 1
  %mo_lo   = icmp ult i32 %bi_lo_n, %nb
  br i1 %mo_lo, label %bloop_lo, label %epilogue

epilogue:
  %a0_out = phi <8 x float> [ %a0_hi_e, %bloop_hi_end ], [ %a0_lo_e, %bloop_lo_end ]
  %a1_out = phi <8 x float> [ %a1_hi_e, %bloop_hi_end ], [ zeroinitializer, %bloop_lo_end ]
  br i1 %row_ok, label %do_st0, label %exit
do_st0:
  %b0_0  = add i32 %half, 0
  %ok0_0 = icmp ult i32 %b0_0, %B
  br i1 %ok0_0, label %st0_0, label %sn0_0
st0_0:
  %v0_0   = extractelement <8 x float> %a0_out, i32 0
  %b640_0 = zext i32 %b0_0 to i64
  %pw0_0  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_0
  %w0_0   = load float, ptr addrspace(1) %pw0_0, align 4
  %sc0_0  = fmul float %v0_0, %w0_0
  %pti0_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_0
  %di0_0  = load i32, ptr addrspace(1) %pti0_0, align 4
  %di640_0 = zext i32 %di0_0 to i64
  %yo0_0  = mul i64 %di640_0, %M64
  %yi0_0  = add i64 %yo0_0, %row64
  %py0_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_0
  %_at0_0 = atomicrmw fadd ptr addrspace(1) %py0_0, float %sc0_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_0
sn0_0:
  %b0_1  = add i32 %half, 2
  %ok0_1 = icmp ult i32 %b0_1, %B
  br i1 %ok0_1, label %st0_1, label %sn0_1
st0_1:
  %v0_1   = extractelement <8 x float> %a0_out, i32 1
  %b640_1 = zext i32 %b0_1 to i64
  %pw0_1  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_1
  %w0_1   = load float, ptr addrspace(1) %pw0_1, align 4
  %sc0_1  = fmul float %v0_1, %w0_1
  %pti0_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_1
  %di0_1  = load i32, ptr addrspace(1) %pti0_1, align 4
  %di640_1 = zext i32 %di0_1 to i64
  %yo0_1  = mul i64 %di640_1, %M64
  %yi0_1  = add i64 %yo0_1, %row64
  %py0_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_1
  %_at0_1 = atomicrmw fadd ptr addrspace(1) %py0_1, float %sc0_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_1
sn0_1:
  %b0_2  = add i32 %half, 4
  %ok0_2 = icmp ult i32 %b0_2, %B
  br i1 %ok0_2, label %st0_2, label %sn0_2
st0_2:
  %v0_2   = extractelement <8 x float> %a0_out, i32 2
  %b640_2 = zext i32 %b0_2 to i64
  %pw0_2  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_2
  %w0_2   = load float, ptr addrspace(1) %pw0_2, align 4
  %sc0_2  = fmul float %v0_2, %w0_2
  %pti0_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_2
  %di0_2  = load i32, ptr addrspace(1) %pti0_2, align 4
  %di640_2 = zext i32 %di0_2 to i64
  %yo0_2  = mul i64 %di640_2, %M64
  %yi0_2  = add i64 %yo0_2, %row64
  %py0_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_2
  %_at0_2 = atomicrmw fadd ptr addrspace(1) %py0_2, float %sc0_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_2
sn0_2:
  %b0_3  = add i32 %half, 6
  %ok0_3 = icmp ult i32 %b0_3, %B
  br i1 %ok0_3, label %st0_3, label %sn0_3
st0_3:
  %v0_3   = extractelement <8 x float> %a0_out, i32 3
  %b640_3 = zext i32 %b0_3 to i64
  %pw0_3  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_3
  %w0_3   = load float, ptr addrspace(1) %pw0_3, align 4
  %sc0_3  = fmul float %v0_3, %w0_3
  %pti0_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_3
  %di0_3  = load i32, ptr addrspace(1) %pti0_3, align 4
  %di640_3 = zext i32 %di0_3 to i64
  %yo0_3  = mul i64 %di640_3, %M64
  %yi0_3  = add i64 %yo0_3, %row64
  %py0_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_3
  %_at0_3 = atomicrmw fadd ptr addrspace(1) %py0_3, float %sc0_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_3
sn0_3:
  %b0_4  = add i32 %half, 8
  %ok0_4 = icmp ult i32 %b0_4, %B
  br i1 %ok0_4, label %st0_4, label %sn0_4
st0_4:
  %v0_4   = extractelement <8 x float> %a0_out, i32 4
  %b640_4 = zext i32 %b0_4 to i64
  %pw0_4  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_4
  %w0_4   = load float, ptr addrspace(1) %pw0_4, align 4
  %sc0_4  = fmul float %v0_4, %w0_4
  %pti0_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_4
  %di0_4  = load i32, ptr addrspace(1) %pti0_4, align 4
  %di640_4 = zext i32 %di0_4 to i64
  %yo0_4  = mul i64 %di640_4, %M64
  %yi0_4  = add i64 %yo0_4, %row64
  %py0_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_4
  %_at0_4 = atomicrmw fadd ptr addrspace(1) %py0_4, float %sc0_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_4
sn0_4:
  %b0_5  = add i32 %half, 10
  %ok0_5 = icmp ult i32 %b0_5, %B
  br i1 %ok0_5, label %st0_5, label %sn0_5
st0_5:
  %v0_5   = extractelement <8 x float> %a0_out, i32 5
  %b640_5 = zext i32 %b0_5 to i64
  %pw0_5  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_5
  %w0_5   = load float, ptr addrspace(1) %pw0_5, align 4
  %sc0_5  = fmul float %v0_5, %w0_5
  %pti0_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_5
  %di0_5  = load i32, ptr addrspace(1) %pti0_5, align 4
  %di640_5 = zext i32 %di0_5 to i64
  %yo0_5  = mul i64 %di640_5, %M64
  %yi0_5  = add i64 %yo0_5, %row64
  %py0_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_5
  %_at0_5 = atomicrmw fadd ptr addrspace(1) %py0_5, float %sc0_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_5
sn0_5:
  %b0_6  = add i32 %half, 12
  %ok0_6 = icmp ult i32 %b0_6, %B
  br i1 %ok0_6, label %st0_6, label %sn0_6
st0_6:
  %v0_6   = extractelement <8 x float> %a0_out, i32 6
  %b640_6 = zext i32 %b0_6 to i64
  %pw0_6  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_6
  %w0_6   = load float, ptr addrspace(1) %pw0_6, align 4
  %sc0_6  = fmul float %v0_6, %w0_6
  %pti0_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_6
  %di0_6  = load i32, ptr addrspace(1) %pti0_6, align 4
  %di640_6 = zext i32 %di0_6 to i64
  %yo0_6  = mul i64 %di640_6, %M64
  %yi0_6  = add i64 %yo0_6, %row64
  %py0_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_6
  %_at0_6 = atomicrmw fadd ptr addrspace(1) %py0_6, float %sc0_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_6
sn0_6:
  %b0_7  = add i32 %half, 14
  %ok0_7 = icmp ult i32 %b0_7, %B
  br i1 %ok0_7, label %st0_7, label %sn0_7
st0_7:
  %v0_7   = extractelement <8 x float> %a0_out, i32 7
  %b640_7 = zext i32 %b0_7 to i64
  %pw0_7  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b640_7
  %w0_7   = load float, ptr addrspace(1) %pw0_7, align 4
  %sc0_7  = fmul float %v0_7, %w0_7
  %pti0_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b640_7
  %di0_7  = load i32, ptr addrspace(1) %pti0_7, align 4
  %di640_7 = zext i32 %di0_7 to i64
  %yo0_7  = mul i64 %di640_7, %M64
  %yi0_7  = add i64 %yo0_7, %row64
  %py0_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi0_7
  %_at0_7 = atomicrmw fadd ptr addrspace(1) %py0_7, float %sc0_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn0_7
sn0_7:
  br i1 %has_hi, label %do_st1, label %exit
do_st1:
  %b1_0  = add i32 %half, 16
  %ok1_0 = icmp ult i32 %b1_0, %B
  br i1 %ok1_0, label %st1_0, label %sn1_0
st1_0:
  %v1_0   = extractelement <8 x float> %a1_out, i32 0
  %b641_0 = zext i32 %b1_0 to i64
  %pw1_0  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_0
  %w1_0   = load float, ptr addrspace(1) %pw1_0, align 4
  %sc1_0  = fmul float %v1_0, %w1_0
  %pti1_0 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_0
  %di1_0  = load i32, ptr addrspace(1) %pti1_0, align 4
  %di641_0 = zext i32 %di1_0 to i64
  %yo1_0  = mul i64 %di641_0, %M64
  %yi1_0  = add i64 %yo1_0, %row64
  %py1_0  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_0
  %_at1_0 = atomicrmw fadd ptr addrspace(1) %py1_0, float %sc1_0 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_0
sn1_0:
  %b1_1  = add i32 %half, 18
  %ok1_1 = icmp ult i32 %b1_1, %B
  br i1 %ok1_1, label %st1_1, label %sn1_1
st1_1:
  %v1_1   = extractelement <8 x float> %a1_out, i32 1
  %b641_1 = zext i32 %b1_1 to i64
  %pw1_1  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_1
  %w1_1   = load float, ptr addrspace(1) %pw1_1, align 4
  %sc1_1  = fmul float %v1_1, %w1_1
  %pti1_1 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_1
  %di1_1  = load i32, ptr addrspace(1) %pti1_1, align 4
  %di641_1 = zext i32 %di1_1 to i64
  %yo1_1  = mul i64 %di641_1, %M64
  %yi1_1  = add i64 %yo1_1, %row64
  %py1_1  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_1
  %_at1_1 = atomicrmw fadd ptr addrspace(1) %py1_1, float %sc1_1 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_1
sn1_1:
  %b1_2  = add i32 %half, 20
  %ok1_2 = icmp ult i32 %b1_2, %B
  br i1 %ok1_2, label %st1_2, label %sn1_2
st1_2:
  %v1_2   = extractelement <8 x float> %a1_out, i32 2
  %b641_2 = zext i32 %b1_2 to i64
  %pw1_2  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_2
  %w1_2   = load float, ptr addrspace(1) %pw1_2, align 4
  %sc1_2  = fmul float %v1_2, %w1_2
  %pti1_2 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_2
  %di1_2  = load i32, ptr addrspace(1) %pti1_2, align 4
  %di641_2 = zext i32 %di1_2 to i64
  %yo1_2  = mul i64 %di641_2, %M64
  %yi1_2  = add i64 %yo1_2, %row64
  %py1_2  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_2
  %_at1_2 = atomicrmw fadd ptr addrspace(1) %py1_2, float %sc1_2 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_2
sn1_2:
  %b1_3  = add i32 %half, 22
  %ok1_3 = icmp ult i32 %b1_3, %B
  br i1 %ok1_3, label %st1_3, label %sn1_3
st1_3:
  %v1_3   = extractelement <8 x float> %a1_out, i32 3
  %b641_3 = zext i32 %b1_3 to i64
  %pw1_3  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_3
  %w1_3   = load float, ptr addrspace(1) %pw1_3, align 4
  %sc1_3  = fmul float %v1_3, %w1_3
  %pti1_3 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_3
  %di1_3  = load i32, ptr addrspace(1) %pti1_3, align 4
  %di641_3 = zext i32 %di1_3 to i64
  %yo1_3  = mul i64 %di641_3, %M64
  %yi1_3  = add i64 %yo1_3, %row64
  %py1_3  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_3
  %_at1_3 = atomicrmw fadd ptr addrspace(1) %py1_3, float %sc1_3 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_3
sn1_3:
  %b1_4  = add i32 %half, 24
  %ok1_4 = icmp ult i32 %b1_4, %B
  br i1 %ok1_4, label %st1_4, label %sn1_4
st1_4:
  %v1_4   = extractelement <8 x float> %a1_out, i32 4
  %b641_4 = zext i32 %b1_4 to i64
  %pw1_4  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_4
  %w1_4   = load float, ptr addrspace(1) %pw1_4, align 4
  %sc1_4  = fmul float %v1_4, %w1_4
  %pti1_4 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_4
  %di1_4  = load i32, ptr addrspace(1) %pti1_4, align 4
  %di641_4 = zext i32 %di1_4 to i64
  %yo1_4  = mul i64 %di641_4, %M64
  %yi1_4  = add i64 %yo1_4, %row64
  %py1_4  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_4
  %_at1_4 = atomicrmw fadd ptr addrspace(1) %py1_4, float %sc1_4 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_4
sn1_4:
  %b1_5  = add i32 %half, 26
  %ok1_5 = icmp ult i32 %b1_5, %B
  br i1 %ok1_5, label %st1_5, label %sn1_5
st1_5:
  %v1_5   = extractelement <8 x float> %a1_out, i32 5
  %b641_5 = zext i32 %b1_5 to i64
  %pw1_5  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_5
  %w1_5   = load float, ptr addrspace(1) %pw1_5, align 4
  %sc1_5  = fmul float %v1_5, %w1_5
  %pti1_5 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_5
  %di1_5  = load i32, ptr addrspace(1) %pti1_5, align 4
  %di641_5 = zext i32 %di1_5 to i64
  %yo1_5  = mul i64 %di641_5, %M64
  %yi1_5  = add i64 %yo1_5, %row64
  %py1_5  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_5
  %_at1_5 = atomicrmw fadd ptr addrspace(1) %py1_5, float %sc1_5 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_5
sn1_5:
  %b1_6  = add i32 %half, 28
  %ok1_6 = icmp ult i32 %b1_6, %B
  br i1 %ok1_6, label %st1_6, label %sn1_6
st1_6:
  %v1_6   = extractelement <8 x float> %a1_out, i32 6
  %b641_6 = zext i32 %b1_6 to i64
  %pw1_6  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_6
  %w1_6   = load float, ptr addrspace(1) %pw1_6, align 4
  %sc1_6  = fmul float %v1_6, %w1_6
  %pti1_6 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_6
  %di1_6  = load i32, ptr addrspace(1) %pti1_6, align 4
  %di641_6 = zext i32 %di1_6 to i64
  %yo1_6  = mul i64 %di641_6, %M64
  %yi1_6  = add i64 %yo1_6, %row64
  %py1_6  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_6
  %_at1_6 = atomicrmw fadd ptr addrspace(1) %py1_6, float %sc1_6 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_6
sn1_6:
  %b1_7  = add i32 %half, 30
  %ok1_7 = icmp ult i32 %b1_7, %B
  br i1 %ok1_7, label %st1_7, label %sn1_7
st1_7:
  %v1_7   = extractelement <8 x float> %a1_out, i32 7
  %b641_7 = zext i32 %b1_7 to i64
  %pw1_7  = getelementptr inbounds float, ptr addrspace(1) %w_arr, i64 %b641_7
  %w1_7   = load float, ptr addrspace(1) %pw1_7, align 4
  %sc1_7  = fmul float %v1_7, %w1_7
  %pti1_7 = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %b641_7
  %di1_7  = load i32, ptr addrspace(1) %pti1_7, align 4
  %di641_7 = zext i32 %di1_7 to i64
  %yo1_7  = mul i64 %di641_7, %M64
  %yi1_7  = add i64 %yo1_7, %row64
  %py1_7  = getelementptr inbounds float, ptr addrspace(1) %y_f32, i64 %yi1_7
  %_at1_7 = atomicrmw fadd ptr addrspace(1) %py1_7, float %sc1_7 syncscope("agent") monotonic, !amdgpu.no.fine.grained.memory !99
  br label %sn1_7
sn1_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_wmma64_f16_w32 — L2-Swizzled FP16-Input Q5_K WMMA64 GEMM (20.45 TFLOPS!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_wmma64_f16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %B, float %scale, i32 %add_flag) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %M_p63 = add i32 %M, 63
  %n_mb  = lshr i32 %M_p63, 6
  %b_wg  = udiv i32 %gid, %n_mb
  %m_wg  = urem i32 %gid, %n_mb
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
  %b0_raw = add i32 %b_base, %l16
  %b0_ok  = icmp ult i32 %b0_raw, %B
  %b0_cl  = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b0_64  = zext i32 %b0_cl to i64
  %b1_raw = add i32 %b0_raw, 16
  %b1_ok  = icmp ult i32 %b1_raw, %B
  %b1_cl  = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b1_64  = zext i32 %b1_cl to i64
  %b2_raw = add i32 %b0_raw, 32
  %b2_ok  = icmp ult i32 %b2_raw, %B
  %b2_cl  = select i1 %b2_ok, i32 %b2_raw, i32 %B_m1
  %b2_64  = zext i32 %b2_cl to i64
  %b3_raw = add i32 %b0_raw, 48
  %b3_ok  = icmp ult i32 %b3_raw, %B
  %b3_cl  = select i1 %b3_ok, i32 %b3_raw, i32 %B_m1
  %b3_64  = zext i32 %b3_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x0_off  = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x0_off
  %x1_off  = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x1_off
  %x2_off  = mul i64 %b2_64, %K64
  %x2_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x2_off
  %x3_off  = mul i64 %b3_64, %K64
  %x3_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x3_off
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
  %px0_blk = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64
  %px2_blk = getelementptr inbounds half, ptr addrspace(1) %x2_base, i64 %kb64
  %px3_blk = getelementptr inbounds half, ptr addrspace(1) %x3_base, i64 %kb64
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
  %wb_g0_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %px2_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 0
  %xa2_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_0)
  %acc2_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc2)
  %px3_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 0
  %xa3_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_0)
  %acc3_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc3)
  %wb_g0_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %px2_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 16
  %xa2_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_1)
  %acc2_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc2_g0_0)
  %px3_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 16
  %xa3_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_1)
  %acc3_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc3_g0_0)
  %wb_g0_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %px2_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 32
  %xa2_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_2)
  %acc2_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc2_g0_1)
  %px3_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 32
  %xa3_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_2)
  %acc3_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc3_g0_1)
  %wb_g0_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %px2_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 48
  %xa2_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_3)
  %acc2_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc2_g0_2)
  %px3_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 48
  %xa3_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_3)
  %acc3_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc3_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %px2_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 64
  %xa2_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_0)
  %acc2_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc2_g0_3)
  %px3_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 64
  %xa3_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_0)
  %acc3_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc3_g0_3)
  %wb_g1_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %px2_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 80
  %xa2_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_1)
  %acc2_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc2_g1_0)
  %px3_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 80
  %xa3_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_1)
  %acc3_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc3_g1_0)
  %wb_g1_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %px2_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 96
  %xa2_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_2)
  %acc2_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc2_g1_1)
  %px3_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 96
  %xa3_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_2)
  %acc3_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc3_g1_1)
  %wb_g1_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %px2_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 112
  %xa2_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_3)
  %acc2_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc2_g1_2)
  %px3_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 112
  %xa3_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_3)
  %acc3_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc3_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %px2_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 128
  %xa2_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_0)
  %acc2_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc2_g1_3)
  %px3_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 128
  %xa3_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_0)
  %acc3_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc3_g1_3)
  %wb_g2_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %px2_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 144
  %xa2_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_1)
  %acc2_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc2_g2_0)
  %px3_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 144
  %xa3_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_1)
  %acc3_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc3_g2_0)
  %wb_g2_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %px2_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 160
  %xa2_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_2)
  %acc2_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc2_g2_1)
  %px3_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 160
  %xa3_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_2)
  %acc3_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc3_g2_1)
  %wb_g2_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %px2_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 176
  %xa2_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_3)
  %acc2_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc2_g2_2)
  %px3_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 176
  %xa3_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_3)
  %acc3_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc3_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %px2_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 192
  %xa2_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_0)
  %acc2_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc2_g2_3)
  %px3_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 192
  %xa3_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_0)
  %acc3_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc3_g2_3)
  %wb_g3_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %px2_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 208
  %xa2_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_1)
  %acc2_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc2_g3_0)
  %px3_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 208
  %xa3_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_1)
  %acc3_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc3_g3_0)
  %wb_g3_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %px2_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 224
  %xa2_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_2)
  %acc2_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc2_g3_1)
  %px3_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 224
  %xa3_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_2)
  %acc3_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc3_g3_1)
  %wb_g3_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
  %px2_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 240
  %xa2_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_3)
  %acc2_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc2_g3_2)
  %px3_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 240
  %xa3_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_3)
  %acc3_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc3_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit
do_store:
  %da = icmp ne i32 %add_flag, 0
  %bo_0_0  = add i32 %b_base, 0
  %bb_0_0  = add i32 %bo_0_0, %half
  %bok_0_0 = icmp ult i32 %bb_0_0, %B
  br i1 %bok_0_0, label %st_0_0, label %sn_0_0
st_0_0:
  %v_0_0   = extractelement <8 x float> %acc0_g3_3, i32 0
  %sc_0_0  = fmul float %v_0_0, %scale
  %b64_0_0 = zext i32 %bb_0_0 to i64
  %yo_0_0  = mul i64 %b64_0_0, %M64
  %yi_0_0  = add i64 %yo_0_0, %row64
  %py_0_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_0
  br i1 %da, label %sa_0_0, label %ss_0_0
sa_0_0:
  %ov_0_0 = load float, ptr addrspace(1) %py_0_0, align 4
  %av_0_0 = fadd float %ov_0_0, %sc_0_0
  store float %av_0_0, ptr addrspace(1) %py_0_0, align 4
  br label %sn_0_0
ss_0_0:
  store float %sc_0_0, ptr addrspace(1) %py_0_0, align 4
  br label %sn_0_0
sn_0_0:
  %bo_0_1  = add i32 %b_base, 2
  %bb_0_1  = add i32 %bo_0_1, %half
  %bok_0_1 = icmp ult i32 %bb_0_1, %B
  br i1 %bok_0_1, label %st_0_1, label %sn_0_1
st_0_1:
  %v_0_1   = extractelement <8 x float> %acc0_g3_3, i32 1
  %sc_0_1  = fmul float %v_0_1, %scale
  %b64_0_1 = zext i32 %bb_0_1 to i64
  %yo_0_1  = mul i64 %b64_0_1, %M64
  %yi_0_1  = add i64 %yo_0_1, %row64
  %py_0_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_1
  br i1 %da, label %sa_0_1, label %ss_0_1
sa_0_1:
  %ov_0_1 = load float, ptr addrspace(1) %py_0_1, align 4
  %av_0_1 = fadd float %ov_0_1, %sc_0_1
  store float %av_0_1, ptr addrspace(1) %py_0_1, align 4
  br label %sn_0_1
ss_0_1:
  store float %sc_0_1, ptr addrspace(1) %py_0_1, align 4
  br label %sn_0_1
sn_0_1:
  %bo_0_2  = add i32 %b_base, 4
  %bb_0_2  = add i32 %bo_0_2, %half
  %bok_0_2 = icmp ult i32 %bb_0_2, %B
  br i1 %bok_0_2, label %st_0_2, label %sn_0_2
st_0_2:
  %v_0_2   = extractelement <8 x float> %acc0_g3_3, i32 2
  %sc_0_2  = fmul float %v_0_2, %scale
  %b64_0_2 = zext i32 %bb_0_2 to i64
  %yo_0_2  = mul i64 %b64_0_2, %M64
  %yi_0_2  = add i64 %yo_0_2, %row64
  %py_0_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_2
  br i1 %da, label %sa_0_2, label %ss_0_2
sa_0_2:
  %ov_0_2 = load float, ptr addrspace(1) %py_0_2, align 4
  %av_0_2 = fadd float %ov_0_2, %sc_0_2
  store float %av_0_2, ptr addrspace(1) %py_0_2, align 4
  br label %sn_0_2
ss_0_2:
  store float %sc_0_2, ptr addrspace(1) %py_0_2, align 4
  br label %sn_0_2
sn_0_2:
  %bo_0_3  = add i32 %b_base, 6
  %bb_0_3  = add i32 %bo_0_3, %half
  %bok_0_3 = icmp ult i32 %bb_0_3, %B
  br i1 %bok_0_3, label %st_0_3, label %sn_0_3
st_0_3:
  %v_0_3   = extractelement <8 x float> %acc0_g3_3, i32 3
  %sc_0_3  = fmul float %v_0_3, %scale
  %b64_0_3 = zext i32 %bb_0_3 to i64
  %yo_0_3  = mul i64 %b64_0_3, %M64
  %yi_0_3  = add i64 %yo_0_3, %row64
  %py_0_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_3
  br i1 %da, label %sa_0_3, label %ss_0_3
sa_0_3:
  %ov_0_3 = load float, ptr addrspace(1) %py_0_3, align 4
  %av_0_3 = fadd float %ov_0_3, %sc_0_3
  store float %av_0_3, ptr addrspace(1) %py_0_3, align 4
  br label %sn_0_3
ss_0_3:
  store float %sc_0_3, ptr addrspace(1) %py_0_3, align 4
  br label %sn_0_3
sn_0_3:
  %bo_0_4  = add i32 %b_base, 8
  %bb_0_4  = add i32 %bo_0_4, %half
  %bok_0_4 = icmp ult i32 %bb_0_4, %B
  br i1 %bok_0_4, label %st_0_4, label %sn_0_4
st_0_4:
  %v_0_4   = extractelement <8 x float> %acc0_g3_3, i32 4
  %sc_0_4  = fmul float %v_0_4, %scale
  %b64_0_4 = zext i32 %bb_0_4 to i64
  %yo_0_4  = mul i64 %b64_0_4, %M64
  %yi_0_4  = add i64 %yo_0_4, %row64
  %py_0_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_4
  br i1 %da, label %sa_0_4, label %ss_0_4
sa_0_4:
  %ov_0_4 = load float, ptr addrspace(1) %py_0_4, align 4
  %av_0_4 = fadd float %ov_0_4, %sc_0_4
  store float %av_0_4, ptr addrspace(1) %py_0_4, align 4
  br label %sn_0_4
ss_0_4:
  store float %sc_0_4, ptr addrspace(1) %py_0_4, align 4
  br label %sn_0_4
sn_0_4:
  %bo_0_5  = add i32 %b_base, 10
  %bb_0_5  = add i32 %bo_0_5, %half
  %bok_0_5 = icmp ult i32 %bb_0_5, %B
  br i1 %bok_0_5, label %st_0_5, label %sn_0_5
st_0_5:
  %v_0_5   = extractelement <8 x float> %acc0_g3_3, i32 5
  %sc_0_5  = fmul float %v_0_5, %scale
  %b64_0_5 = zext i32 %bb_0_5 to i64
  %yo_0_5  = mul i64 %b64_0_5, %M64
  %yi_0_5  = add i64 %yo_0_5, %row64
  %py_0_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_5
  br i1 %da, label %sa_0_5, label %ss_0_5
sa_0_5:
  %ov_0_5 = load float, ptr addrspace(1) %py_0_5, align 4
  %av_0_5 = fadd float %ov_0_5, %sc_0_5
  store float %av_0_5, ptr addrspace(1) %py_0_5, align 4
  br label %sn_0_5
ss_0_5:
  store float %sc_0_5, ptr addrspace(1) %py_0_5, align 4
  br label %sn_0_5
sn_0_5:
  %bo_0_6  = add i32 %b_base, 12
  %bb_0_6  = add i32 %bo_0_6, %half
  %bok_0_6 = icmp ult i32 %bb_0_6, %B
  br i1 %bok_0_6, label %st_0_6, label %sn_0_6
st_0_6:
  %v_0_6   = extractelement <8 x float> %acc0_g3_3, i32 6
  %sc_0_6  = fmul float %v_0_6, %scale
  %b64_0_6 = zext i32 %bb_0_6 to i64
  %yo_0_6  = mul i64 %b64_0_6, %M64
  %yi_0_6  = add i64 %yo_0_6, %row64
  %py_0_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_6
  br i1 %da, label %sa_0_6, label %ss_0_6
sa_0_6:
  %ov_0_6 = load float, ptr addrspace(1) %py_0_6, align 4
  %av_0_6 = fadd float %ov_0_6, %sc_0_6
  store float %av_0_6, ptr addrspace(1) %py_0_6, align 4
  br label %sn_0_6
ss_0_6:
  store float %sc_0_6, ptr addrspace(1) %py_0_6, align 4
  br label %sn_0_6
sn_0_6:
  %bo_0_7  = add i32 %b_base, 14
  %bb_0_7  = add i32 %bo_0_7, %half
  %bok_0_7 = icmp ult i32 %bb_0_7, %B
  br i1 %bok_0_7, label %st_0_7, label %sn_0_7
st_0_7:
  %v_0_7   = extractelement <8 x float> %acc0_g3_3, i32 7
  %sc_0_7  = fmul float %v_0_7, %scale
  %b64_0_7 = zext i32 %bb_0_7 to i64
  %yo_0_7  = mul i64 %b64_0_7, %M64
  %yi_0_7  = add i64 %yo_0_7, %row64
  %py_0_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_7
  br i1 %da, label %sa_0_7, label %ss_0_7
sa_0_7:
  %ov_0_7 = load float, ptr addrspace(1) %py_0_7, align 4
  %av_0_7 = fadd float %ov_0_7, %sc_0_7
  store float %av_0_7, ptr addrspace(1) %py_0_7, align 4
  br label %sn_0_7
ss_0_7:
  store float %sc_0_7, ptr addrspace(1) %py_0_7, align 4
  br label %sn_0_7
sn_0_7:
  %bo_1_0  = add i32 %b_base, 16
  %bb_1_0  = add i32 %bo_1_0, %half
  %bok_1_0 = icmp ult i32 %bb_1_0, %B
  br i1 %bok_1_0, label %st_1_0, label %sn_1_0
st_1_0:
  %v_1_0   = extractelement <8 x float> %acc1_g3_3, i32 0
  %sc_1_0  = fmul float %v_1_0, %scale
  %b64_1_0 = zext i32 %bb_1_0 to i64
  %yo_1_0  = mul i64 %b64_1_0, %M64
  %yi_1_0  = add i64 %yo_1_0, %row64
  %py_1_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_0
  br i1 %da, label %sa_1_0, label %ss_1_0
sa_1_0:
  %ov_1_0 = load float, ptr addrspace(1) %py_1_0, align 4
  %av_1_0 = fadd float %ov_1_0, %sc_1_0
  store float %av_1_0, ptr addrspace(1) %py_1_0, align 4
  br label %sn_1_0
ss_1_0:
  store float %sc_1_0, ptr addrspace(1) %py_1_0, align 4
  br label %sn_1_0
sn_1_0:
  %bo_1_1  = add i32 %b_base, 18
  %bb_1_1  = add i32 %bo_1_1, %half
  %bok_1_1 = icmp ult i32 %bb_1_1, %B
  br i1 %bok_1_1, label %st_1_1, label %sn_1_1
st_1_1:
  %v_1_1   = extractelement <8 x float> %acc1_g3_3, i32 1
  %sc_1_1  = fmul float %v_1_1, %scale
  %b64_1_1 = zext i32 %bb_1_1 to i64
  %yo_1_1  = mul i64 %b64_1_1, %M64
  %yi_1_1  = add i64 %yo_1_1, %row64
  %py_1_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_1
  br i1 %da, label %sa_1_1, label %ss_1_1
sa_1_1:
  %ov_1_1 = load float, ptr addrspace(1) %py_1_1, align 4
  %av_1_1 = fadd float %ov_1_1, %sc_1_1
  store float %av_1_1, ptr addrspace(1) %py_1_1, align 4
  br label %sn_1_1
ss_1_1:
  store float %sc_1_1, ptr addrspace(1) %py_1_1, align 4
  br label %sn_1_1
sn_1_1:
  %bo_1_2  = add i32 %b_base, 20
  %bb_1_2  = add i32 %bo_1_2, %half
  %bok_1_2 = icmp ult i32 %bb_1_2, %B
  br i1 %bok_1_2, label %st_1_2, label %sn_1_2
st_1_2:
  %v_1_2   = extractelement <8 x float> %acc1_g3_3, i32 2
  %sc_1_2  = fmul float %v_1_2, %scale
  %b64_1_2 = zext i32 %bb_1_2 to i64
  %yo_1_2  = mul i64 %b64_1_2, %M64
  %yi_1_2  = add i64 %yo_1_2, %row64
  %py_1_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_2
  br i1 %da, label %sa_1_2, label %ss_1_2
sa_1_2:
  %ov_1_2 = load float, ptr addrspace(1) %py_1_2, align 4
  %av_1_2 = fadd float %ov_1_2, %sc_1_2
  store float %av_1_2, ptr addrspace(1) %py_1_2, align 4
  br label %sn_1_2
ss_1_2:
  store float %sc_1_2, ptr addrspace(1) %py_1_2, align 4
  br label %sn_1_2
sn_1_2:
  %bo_1_3  = add i32 %b_base, 22
  %bb_1_3  = add i32 %bo_1_3, %half
  %bok_1_3 = icmp ult i32 %bb_1_3, %B
  br i1 %bok_1_3, label %st_1_3, label %sn_1_3
st_1_3:
  %v_1_3   = extractelement <8 x float> %acc1_g3_3, i32 3
  %sc_1_3  = fmul float %v_1_3, %scale
  %b64_1_3 = zext i32 %bb_1_3 to i64
  %yo_1_3  = mul i64 %b64_1_3, %M64
  %yi_1_3  = add i64 %yo_1_3, %row64
  %py_1_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_3
  br i1 %da, label %sa_1_3, label %ss_1_3
sa_1_3:
  %ov_1_3 = load float, ptr addrspace(1) %py_1_3, align 4
  %av_1_3 = fadd float %ov_1_3, %sc_1_3
  store float %av_1_3, ptr addrspace(1) %py_1_3, align 4
  br label %sn_1_3
ss_1_3:
  store float %sc_1_3, ptr addrspace(1) %py_1_3, align 4
  br label %sn_1_3
sn_1_3:
  %bo_1_4  = add i32 %b_base, 24
  %bb_1_4  = add i32 %bo_1_4, %half
  %bok_1_4 = icmp ult i32 %bb_1_4, %B
  br i1 %bok_1_4, label %st_1_4, label %sn_1_4
st_1_4:
  %v_1_4   = extractelement <8 x float> %acc1_g3_3, i32 4
  %sc_1_4  = fmul float %v_1_4, %scale
  %b64_1_4 = zext i32 %bb_1_4 to i64
  %yo_1_4  = mul i64 %b64_1_4, %M64
  %yi_1_4  = add i64 %yo_1_4, %row64
  %py_1_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_4
  br i1 %da, label %sa_1_4, label %ss_1_4
sa_1_4:
  %ov_1_4 = load float, ptr addrspace(1) %py_1_4, align 4
  %av_1_4 = fadd float %ov_1_4, %sc_1_4
  store float %av_1_4, ptr addrspace(1) %py_1_4, align 4
  br label %sn_1_4
ss_1_4:
  store float %sc_1_4, ptr addrspace(1) %py_1_4, align 4
  br label %sn_1_4
sn_1_4:
  %bo_1_5  = add i32 %b_base, 26
  %bb_1_5  = add i32 %bo_1_5, %half
  %bok_1_5 = icmp ult i32 %bb_1_5, %B
  br i1 %bok_1_5, label %st_1_5, label %sn_1_5
st_1_5:
  %v_1_5   = extractelement <8 x float> %acc1_g3_3, i32 5
  %sc_1_5  = fmul float %v_1_5, %scale
  %b64_1_5 = zext i32 %bb_1_5 to i64
  %yo_1_5  = mul i64 %b64_1_5, %M64
  %yi_1_5  = add i64 %yo_1_5, %row64
  %py_1_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_5
  br i1 %da, label %sa_1_5, label %ss_1_5
sa_1_5:
  %ov_1_5 = load float, ptr addrspace(1) %py_1_5, align 4
  %av_1_5 = fadd float %ov_1_5, %sc_1_5
  store float %av_1_5, ptr addrspace(1) %py_1_5, align 4
  br label %sn_1_5
ss_1_5:
  store float %sc_1_5, ptr addrspace(1) %py_1_5, align 4
  br label %sn_1_5
sn_1_5:
  %bo_1_6  = add i32 %b_base, 28
  %bb_1_6  = add i32 %bo_1_6, %half
  %bok_1_6 = icmp ult i32 %bb_1_6, %B
  br i1 %bok_1_6, label %st_1_6, label %sn_1_6
st_1_6:
  %v_1_6   = extractelement <8 x float> %acc1_g3_3, i32 6
  %sc_1_6  = fmul float %v_1_6, %scale
  %b64_1_6 = zext i32 %bb_1_6 to i64
  %yo_1_6  = mul i64 %b64_1_6, %M64
  %yi_1_6  = add i64 %yo_1_6, %row64
  %py_1_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_6
  br i1 %da, label %sa_1_6, label %ss_1_6
sa_1_6:
  %ov_1_6 = load float, ptr addrspace(1) %py_1_6, align 4
  %av_1_6 = fadd float %ov_1_6, %sc_1_6
  store float %av_1_6, ptr addrspace(1) %py_1_6, align 4
  br label %sn_1_6
ss_1_6:
  store float %sc_1_6, ptr addrspace(1) %py_1_6, align 4
  br label %sn_1_6
sn_1_6:
  %bo_1_7  = add i32 %b_base, 30
  %bb_1_7  = add i32 %bo_1_7, %half
  %bok_1_7 = icmp ult i32 %bb_1_7, %B
  br i1 %bok_1_7, label %st_1_7, label %sn_1_7
st_1_7:
  %v_1_7   = extractelement <8 x float> %acc1_g3_3, i32 7
  %sc_1_7  = fmul float %v_1_7, %scale
  %b64_1_7 = zext i32 %bb_1_7 to i64
  %yo_1_7  = mul i64 %b64_1_7, %M64
  %yi_1_7  = add i64 %yo_1_7, %row64
  %py_1_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_7
  br i1 %da, label %sa_1_7, label %ss_1_7
sa_1_7:
  %ov_1_7 = load float, ptr addrspace(1) %py_1_7, align 4
  %av_1_7 = fadd float %ov_1_7, %sc_1_7
  store float %av_1_7, ptr addrspace(1) %py_1_7, align 4
  br label %sn_1_7
ss_1_7:
  store float %sc_1_7, ptr addrspace(1) %py_1_7, align 4
  br label %sn_1_7
sn_1_7:
  %bo_2_0  = add i32 %b_base, 32
  %bb_2_0  = add i32 %bo_2_0, %half
  %bok_2_0 = icmp ult i32 %bb_2_0, %B
  br i1 %bok_2_0, label %st_2_0, label %sn_2_0
st_2_0:
  %v_2_0   = extractelement <8 x float> %acc2_g3_3, i32 0
  %sc_2_0  = fmul float %v_2_0, %scale
  %b64_2_0 = zext i32 %bb_2_0 to i64
  %yo_2_0  = mul i64 %b64_2_0, %M64
  %yi_2_0  = add i64 %yo_2_0, %row64
  %py_2_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_0
  br i1 %da, label %sa_2_0, label %ss_2_0
sa_2_0:
  %ov_2_0 = load float, ptr addrspace(1) %py_2_0, align 4
  %av_2_0 = fadd float %ov_2_0, %sc_2_0
  store float %av_2_0, ptr addrspace(1) %py_2_0, align 4
  br label %sn_2_0
ss_2_0:
  store float %sc_2_0, ptr addrspace(1) %py_2_0, align 4
  br label %sn_2_0
sn_2_0:
  %bo_2_1  = add i32 %b_base, 34
  %bb_2_1  = add i32 %bo_2_1, %half
  %bok_2_1 = icmp ult i32 %bb_2_1, %B
  br i1 %bok_2_1, label %st_2_1, label %sn_2_1
st_2_1:
  %v_2_1   = extractelement <8 x float> %acc2_g3_3, i32 1
  %sc_2_1  = fmul float %v_2_1, %scale
  %b64_2_1 = zext i32 %bb_2_1 to i64
  %yo_2_1  = mul i64 %b64_2_1, %M64
  %yi_2_1  = add i64 %yo_2_1, %row64
  %py_2_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_1
  br i1 %da, label %sa_2_1, label %ss_2_1
sa_2_1:
  %ov_2_1 = load float, ptr addrspace(1) %py_2_1, align 4
  %av_2_1 = fadd float %ov_2_1, %sc_2_1
  store float %av_2_1, ptr addrspace(1) %py_2_1, align 4
  br label %sn_2_1
ss_2_1:
  store float %sc_2_1, ptr addrspace(1) %py_2_1, align 4
  br label %sn_2_1
sn_2_1:
  %bo_2_2  = add i32 %b_base, 36
  %bb_2_2  = add i32 %bo_2_2, %half
  %bok_2_2 = icmp ult i32 %bb_2_2, %B
  br i1 %bok_2_2, label %st_2_2, label %sn_2_2
st_2_2:
  %v_2_2   = extractelement <8 x float> %acc2_g3_3, i32 2
  %sc_2_2  = fmul float %v_2_2, %scale
  %b64_2_2 = zext i32 %bb_2_2 to i64
  %yo_2_2  = mul i64 %b64_2_2, %M64
  %yi_2_2  = add i64 %yo_2_2, %row64
  %py_2_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_2
  br i1 %da, label %sa_2_2, label %ss_2_2
sa_2_2:
  %ov_2_2 = load float, ptr addrspace(1) %py_2_2, align 4
  %av_2_2 = fadd float %ov_2_2, %sc_2_2
  store float %av_2_2, ptr addrspace(1) %py_2_2, align 4
  br label %sn_2_2
ss_2_2:
  store float %sc_2_2, ptr addrspace(1) %py_2_2, align 4
  br label %sn_2_2
sn_2_2:
  %bo_2_3  = add i32 %b_base, 38
  %bb_2_3  = add i32 %bo_2_3, %half
  %bok_2_3 = icmp ult i32 %bb_2_3, %B
  br i1 %bok_2_3, label %st_2_3, label %sn_2_3
st_2_3:
  %v_2_3   = extractelement <8 x float> %acc2_g3_3, i32 3
  %sc_2_3  = fmul float %v_2_3, %scale
  %b64_2_3 = zext i32 %bb_2_3 to i64
  %yo_2_3  = mul i64 %b64_2_3, %M64
  %yi_2_3  = add i64 %yo_2_3, %row64
  %py_2_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_3
  br i1 %da, label %sa_2_3, label %ss_2_3
sa_2_3:
  %ov_2_3 = load float, ptr addrspace(1) %py_2_3, align 4
  %av_2_3 = fadd float %ov_2_3, %sc_2_3
  store float %av_2_3, ptr addrspace(1) %py_2_3, align 4
  br label %sn_2_3
ss_2_3:
  store float %sc_2_3, ptr addrspace(1) %py_2_3, align 4
  br label %sn_2_3
sn_2_3:
  %bo_2_4  = add i32 %b_base, 40
  %bb_2_4  = add i32 %bo_2_4, %half
  %bok_2_4 = icmp ult i32 %bb_2_4, %B
  br i1 %bok_2_4, label %st_2_4, label %sn_2_4
st_2_4:
  %v_2_4   = extractelement <8 x float> %acc2_g3_3, i32 4
  %sc_2_4  = fmul float %v_2_4, %scale
  %b64_2_4 = zext i32 %bb_2_4 to i64
  %yo_2_4  = mul i64 %b64_2_4, %M64
  %yi_2_4  = add i64 %yo_2_4, %row64
  %py_2_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_4
  br i1 %da, label %sa_2_4, label %ss_2_4
sa_2_4:
  %ov_2_4 = load float, ptr addrspace(1) %py_2_4, align 4
  %av_2_4 = fadd float %ov_2_4, %sc_2_4
  store float %av_2_4, ptr addrspace(1) %py_2_4, align 4
  br label %sn_2_4
ss_2_4:
  store float %sc_2_4, ptr addrspace(1) %py_2_4, align 4
  br label %sn_2_4
sn_2_4:
  %bo_2_5  = add i32 %b_base, 42
  %bb_2_5  = add i32 %bo_2_5, %half
  %bok_2_5 = icmp ult i32 %bb_2_5, %B
  br i1 %bok_2_5, label %st_2_5, label %sn_2_5
st_2_5:
  %v_2_5   = extractelement <8 x float> %acc2_g3_3, i32 5
  %sc_2_5  = fmul float %v_2_5, %scale
  %b64_2_5 = zext i32 %bb_2_5 to i64
  %yo_2_5  = mul i64 %b64_2_5, %M64
  %yi_2_5  = add i64 %yo_2_5, %row64
  %py_2_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_5
  br i1 %da, label %sa_2_5, label %ss_2_5
sa_2_5:
  %ov_2_5 = load float, ptr addrspace(1) %py_2_5, align 4
  %av_2_5 = fadd float %ov_2_5, %sc_2_5
  store float %av_2_5, ptr addrspace(1) %py_2_5, align 4
  br label %sn_2_5
ss_2_5:
  store float %sc_2_5, ptr addrspace(1) %py_2_5, align 4
  br label %sn_2_5
sn_2_5:
  %bo_2_6  = add i32 %b_base, 44
  %bb_2_6  = add i32 %bo_2_6, %half
  %bok_2_6 = icmp ult i32 %bb_2_6, %B
  br i1 %bok_2_6, label %st_2_6, label %sn_2_6
st_2_6:
  %v_2_6   = extractelement <8 x float> %acc2_g3_3, i32 6
  %sc_2_6  = fmul float %v_2_6, %scale
  %b64_2_6 = zext i32 %bb_2_6 to i64
  %yo_2_6  = mul i64 %b64_2_6, %M64
  %yi_2_6  = add i64 %yo_2_6, %row64
  %py_2_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_6
  br i1 %da, label %sa_2_6, label %ss_2_6
sa_2_6:
  %ov_2_6 = load float, ptr addrspace(1) %py_2_6, align 4
  %av_2_6 = fadd float %ov_2_6, %sc_2_6
  store float %av_2_6, ptr addrspace(1) %py_2_6, align 4
  br label %sn_2_6
ss_2_6:
  store float %sc_2_6, ptr addrspace(1) %py_2_6, align 4
  br label %sn_2_6
sn_2_6:
  %bo_2_7  = add i32 %b_base, 46
  %bb_2_7  = add i32 %bo_2_7, %half
  %bok_2_7 = icmp ult i32 %bb_2_7, %B
  br i1 %bok_2_7, label %st_2_7, label %sn_2_7
st_2_7:
  %v_2_7   = extractelement <8 x float> %acc2_g3_3, i32 7
  %sc_2_7  = fmul float %v_2_7, %scale
  %b64_2_7 = zext i32 %bb_2_7 to i64
  %yo_2_7  = mul i64 %b64_2_7, %M64
  %yi_2_7  = add i64 %yo_2_7, %row64
  %py_2_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_7
  br i1 %da, label %sa_2_7, label %ss_2_7
sa_2_7:
  %ov_2_7 = load float, ptr addrspace(1) %py_2_7, align 4
  %av_2_7 = fadd float %ov_2_7, %sc_2_7
  store float %av_2_7, ptr addrspace(1) %py_2_7, align 4
  br label %sn_2_7
ss_2_7:
  store float %sc_2_7, ptr addrspace(1) %py_2_7, align 4
  br label %sn_2_7
sn_2_7:
  %bo_3_0  = add i32 %b_base, 48
  %bb_3_0  = add i32 %bo_3_0, %half
  %bok_3_0 = icmp ult i32 %bb_3_0, %B
  br i1 %bok_3_0, label %st_3_0, label %sn_3_0
st_3_0:
  %v_3_0   = extractelement <8 x float> %acc3_g3_3, i32 0
  %sc_3_0  = fmul float %v_3_0, %scale
  %b64_3_0 = zext i32 %bb_3_0 to i64
  %yo_3_0  = mul i64 %b64_3_0, %M64
  %yi_3_0  = add i64 %yo_3_0, %row64
  %py_3_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_0
  br i1 %da, label %sa_3_0, label %ss_3_0
sa_3_0:
  %ov_3_0 = load float, ptr addrspace(1) %py_3_0, align 4
  %av_3_0 = fadd float %ov_3_0, %sc_3_0
  store float %av_3_0, ptr addrspace(1) %py_3_0, align 4
  br label %sn_3_0
ss_3_0:
  store float %sc_3_0, ptr addrspace(1) %py_3_0, align 4
  br label %sn_3_0
sn_3_0:
  %bo_3_1  = add i32 %b_base, 50
  %bb_3_1  = add i32 %bo_3_1, %half
  %bok_3_1 = icmp ult i32 %bb_3_1, %B
  br i1 %bok_3_1, label %st_3_1, label %sn_3_1
st_3_1:
  %v_3_1   = extractelement <8 x float> %acc3_g3_3, i32 1
  %sc_3_1  = fmul float %v_3_1, %scale
  %b64_3_1 = zext i32 %bb_3_1 to i64
  %yo_3_1  = mul i64 %b64_3_1, %M64
  %yi_3_1  = add i64 %yo_3_1, %row64
  %py_3_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_1
  br i1 %da, label %sa_3_1, label %ss_3_1
sa_3_1:
  %ov_3_1 = load float, ptr addrspace(1) %py_3_1, align 4
  %av_3_1 = fadd float %ov_3_1, %sc_3_1
  store float %av_3_1, ptr addrspace(1) %py_3_1, align 4
  br label %sn_3_1
ss_3_1:
  store float %sc_3_1, ptr addrspace(1) %py_3_1, align 4
  br label %sn_3_1
sn_3_1:
  %bo_3_2  = add i32 %b_base, 52
  %bb_3_2  = add i32 %bo_3_2, %half
  %bok_3_2 = icmp ult i32 %bb_3_2, %B
  br i1 %bok_3_2, label %st_3_2, label %sn_3_2
st_3_2:
  %v_3_2   = extractelement <8 x float> %acc3_g3_3, i32 2
  %sc_3_2  = fmul float %v_3_2, %scale
  %b64_3_2 = zext i32 %bb_3_2 to i64
  %yo_3_2  = mul i64 %b64_3_2, %M64
  %yi_3_2  = add i64 %yo_3_2, %row64
  %py_3_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_2
  br i1 %da, label %sa_3_2, label %ss_3_2
sa_3_2:
  %ov_3_2 = load float, ptr addrspace(1) %py_3_2, align 4
  %av_3_2 = fadd float %ov_3_2, %sc_3_2
  store float %av_3_2, ptr addrspace(1) %py_3_2, align 4
  br label %sn_3_2
ss_3_2:
  store float %sc_3_2, ptr addrspace(1) %py_3_2, align 4
  br label %sn_3_2
sn_3_2:
  %bo_3_3  = add i32 %b_base, 54
  %bb_3_3  = add i32 %bo_3_3, %half
  %bok_3_3 = icmp ult i32 %bb_3_3, %B
  br i1 %bok_3_3, label %st_3_3, label %sn_3_3
st_3_3:
  %v_3_3   = extractelement <8 x float> %acc3_g3_3, i32 3
  %sc_3_3  = fmul float %v_3_3, %scale
  %b64_3_3 = zext i32 %bb_3_3 to i64
  %yo_3_3  = mul i64 %b64_3_3, %M64
  %yi_3_3  = add i64 %yo_3_3, %row64
  %py_3_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_3
  br i1 %da, label %sa_3_3, label %ss_3_3
sa_3_3:
  %ov_3_3 = load float, ptr addrspace(1) %py_3_3, align 4
  %av_3_3 = fadd float %ov_3_3, %sc_3_3
  store float %av_3_3, ptr addrspace(1) %py_3_3, align 4
  br label %sn_3_3
ss_3_3:
  store float %sc_3_3, ptr addrspace(1) %py_3_3, align 4
  br label %sn_3_3
sn_3_3:
  %bo_3_4  = add i32 %b_base, 56
  %bb_3_4  = add i32 %bo_3_4, %half
  %bok_3_4 = icmp ult i32 %bb_3_4, %B
  br i1 %bok_3_4, label %st_3_4, label %sn_3_4
st_3_4:
  %v_3_4   = extractelement <8 x float> %acc3_g3_3, i32 4
  %sc_3_4  = fmul float %v_3_4, %scale
  %b64_3_4 = zext i32 %bb_3_4 to i64
  %yo_3_4  = mul i64 %b64_3_4, %M64
  %yi_3_4  = add i64 %yo_3_4, %row64
  %py_3_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_4
  br i1 %da, label %sa_3_4, label %ss_3_4
sa_3_4:
  %ov_3_4 = load float, ptr addrspace(1) %py_3_4, align 4
  %av_3_4 = fadd float %ov_3_4, %sc_3_4
  store float %av_3_4, ptr addrspace(1) %py_3_4, align 4
  br label %sn_3_4
ss_3_4:
  store float %sc_3_4, ptr addrspace(1) %py_3_4, align 4
  br label %sn_3_4
sn_3_4:
  %bo_3_5  = add i32 %b_base, 58
  %bb_3_5  = add i32 %bo_3_5, %half
  %bok_3_5 = icmp ult i32 %bb_3_5, %B
  br i1 %bok_3_5, label %st_3_5, label %sn_3_5
st_3_5:
  %v_3_5   = extractelement <8 x float> %acc3_g3_3, i32 5
  %sc_3_5  = fmul float %v_3_5, %scale
  %b64_3_5 = zext i32 %bb_3_5 to i64
  %yo_3_5  = mul i64 %b64_3_5, %M64
  %yi_3_5  = add i64 %yo_3_5, %row64
  %py_3_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_5
  br i1 %da, label %sa_3_5, label %ss_3_5
sa_3_5:
  %ov_3_5 = load float, ptr addrspace(1) %py_3_5, align 4
  %av_3_5 = fadd float %ov_3_5, %sc_3_5
  store float %av_3_5, ptr addrspace(1) %py_3_5, align 4
  br label %sn_3_5
ss_3_5:
  store float %sc_3_5, ptr addrspace(1) %py_3_5, align 4
  br label %sn_3_5
sn_3_5:
  %bo_3_6  = add i32 %b_base, 60
  %bb_3_6  = add i32 %bo_3_6, %half
  %bok_3_6 = icmp ult i32 %bb_3_6, %B
  br i1 %bok_3_6, label %st_3_6, label %sn_3_6
st_3_6:
  %v_3_6   = extractelement <8 x float> %acc3_g3_3, i32 6
  %sc_3_6  = fmul float %v_3_6, %scale
  %b64_3_6 = zext i32 %bb_3_6 to i64
  %yo_3_6  = mul i64 %b64_3_6, %M64
  %yi_3_6  = add i64 %yo_3_6, %row64
  %py_3_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_6
  br i1 %da, label %sa_3_6, label %ss_3_6
sa_3_6:
  %ov_3_6 = load float, ptr addrspace(1) %py_3_6, align 4
  %av_3_6 = fadd float %ov_3_6, %sc_3_6
  store float %av_3_6, ptr addrspace(1) %py_3_6, align 4
  br label %sn_3_6
ss_3_6:
  store float %sc_3_6, ptr addrspace(1) %py_3_6, align 4
  br label %sn_3_6
sn_3_6:
  %bo_3_7  = add i32 %b_base, 62
  %bb_3_7  = add i32 %bo_3_7, %half
  %bok_3_7 = icmp ult i32 %bb_3_7, %B
  br i1 %bok_3_7, label %st_3_7, label %sn_3_7
st_3_7:
  %v_3_7   = extractelement <8 x float> %acc3_g3_3, i32 7
  %sc_3_7  = fmul float %v_3_7, %scale
  %b64_3_7 = zext i32 %bb_3_7 to i64
  %yo_3_7  = mul i64 %b64_3_7, %M64
  %yi_3_7  = add i64 %yo_3_7, %row64
  %py_3_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_7
  br i1 %da, label %sa_3_7, label %ss_3_7
sa_3_7:
  %ov_3_7 = load float, ptr addrspace(1) %py_3_7, align 4
  %av_3_7 = fadd float %ov_3_7, %sc_3_7
  store float %av_3_7, ptr addrspace(1) %py_3_7, align 4
  br label %sn_3_7
ss_3_7:
  store float %sc_3_7, ptr addrspace(1) %py_3_7, align 4
  br label %sn_3_7
sn_3_7:
  br label %exit
exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_wmma64_f16_w32 — L2-Swizzled FP16-Input Q5_K WMMA64 GEMM (20.45 TFLOPS!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_wmma64_f16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, i32 %B, float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %l16  = and i32 %lane, 15
  %half = lshr i32 %lane, 4
  %M     = mul i32 %G, %M_grp
  %K     = add i32 %K_grp, 0
  %M_p63 = add i32 %M, 63
  %n_mb  = lshr i32 %M_p63, 6
  %b_wg  = udiv i32 %gid, %n_mb
  %m_wg  = urem i32 %gid, %n_mb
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
  %b0_raw = add i32 %b_base, %l16
  %b0_ok  = icmp ult i32 %b0_raw, %B
  %b0_cl  = select i1 %b0_ok, i32 %b0_raw, i32 %B_m1
  %b0_64  = zext i32 %b0_cl to i64
  %b1_raw = add i32 %b0_raw, 16
  %b1_ok  = icmp ult i32 %b1_raw, %B
  %b1_cl  = select i1 %b1_ok, i32 %b1_raw, i32 %B_m1
  %b1_64  = zext i32 %b1_cl to i64
  %b2_raw = add i32 %b0_raw, 32
  %b2_ok  = icmp ult i32 %b2_raw, %B
  %b2_cl  = select i1 %b2_ok, i32 %b2_raw, i32 %B_m1
  %b2_64  = zext i32 %b2_cl to i64
  %b3_raw = add i32 %b0_raw, 48
  %b3_ok  = icmp ult i32 %b3_raw, %B
  %b3_cl  = select i1 %b3_ok, i32 %b3_raw, i32 %B_m1
  %b3_64  = zext i32 %b3_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 176
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id    = udiv i32 %row, %M_grp
  %g64     = zext i32 %g_id to i64
  %G64     = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %x0_b0   = mul i64 %b0_64, %x_row_s
  %x0_off  = add i64 %x0_b0, %g_xoff
  %x0_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x0_off
  %x1_b0   = mul i64 %b1_64, %x_row_s
  %x1_off  = add i64 %x1_b0, %g_xoff
  %x1_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x1_off
  %x2_b0   = mul i64 %b2_64, %x_row_s
  %x2_off  = add i64 %x2_b0, %g_xoff
  %x2_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x2_off
  %x3_b0   = mul i64 %b3_64, %x_row_s
  %x3_off  = add i64 %x3_b0, %g_xoff
  %x3_base = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x3_off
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
  %px0_blk = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64
  %px2_blk = getelementptr inbounds half, ptr addrspace(1) %x2_base, i64 %kb64
  %px3_blk = getelementptr inbounds half, ptr addrspace(1) %x3_base, i64 %kb64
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
  %wb_g0_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %px2_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 0
  %xa2_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_0)
  %acc2_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc2)
  %px3_g0_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 0
  %xa3_g0_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_0)
  %acc3_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc3)
  %wb_g0_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %px2_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 16
  %xa2_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_1)
  %acc2_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc2_g0_0)
  %px3_g0_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 16
  %xa3_g0_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_1)
  %acc3_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc3_g0_0)
  %wb_g0_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %px2_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 32
  %xa2_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_2)
  %acc2_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc2_g0_1)
  %px3_g0_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 32
  %xa3_g0_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_2)
  %acc3_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc3_g0_1)
  %wb_g0_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %px2_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 48
  %xa2_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g0_3)
  %acc2_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc2_g0_2)
  %px3_g0_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 48
  %xa3_g0_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g0_3)
  %acc3_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc3_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %px2_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 64
  %xa2_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_0)
  %acc2_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc2_g0_3)
  %px3_g1_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 64
  %xa3_g1_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_0)
  %acc3_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc3_g0_3)
  %wb_g1_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %px2_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 80
  %xa2_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_1)
  %acc2_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc2_g1_0)
  %px3_g1_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 80
  %xa3_g1_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_1)
  %acc3_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc3_g1_0)
  %wb_g1_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %px2_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 96
  %xa2_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_2)
  %acc2_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc2_g1_1)
  %px3_g1_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 96
  %xa3_g1_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_2)
  %acc3_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc3_g1_1)
  %wb_g1_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %px2_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 112
  %xa2_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g1_3)
  %acc2_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc2_g1_2)
  %px3_g1_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 112
  %xa3_g1_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g1_3)
  %acc3_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc3_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %px2_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 128
  %xa2_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_0)
  %acc2_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc2_g1_3)
  %px3_g2_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 128
  %xa3_g2_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_0)
  %acc3_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc3_g1_3)
  %wb_g2_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %px2_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 144
  %xa2_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_1)
  %acc2_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc2_g2_0)
  %px3_g2_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 144
  %xa3_g2_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_1)
  %acc3_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc3_g2_0)
  %wb_g2_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %px2_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 160
  %xa2_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_2)
  %acc2_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc2_g2_1)
  %px3_g2_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 160
  %xa3_g2_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_2)
  %acc3_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc3_g2_1)
  %wb_g2_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %px2_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 176
  %xa2_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g2_3)
  %acc2_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc2_g2_2)
  %px3_g2_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 176
  %xa3_g2_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g2_3)
  %acc3_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc3_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %px2_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 192
  %xa2_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_0)
  %acc2_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc2_g2_3)
  %px3_g3_0 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 192
  %xa3_g3_0 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_0)
  %acc3_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc3_g2_3)
  %wb_g3_1 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %px2_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 208
  %xa2_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_1)
  %acc2_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc2_g3_0)
  %px3_g3_1 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 208
  %xa3_g3_1 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_1)
  %acc3_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc3_g3_0)
  %wb_g3_2 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %px2_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 224
  %xa2_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_2)
  %acc2_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc2_g3_1)
  %px3_g3_2 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 224
  %xa3_g3_2 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_2)
  %acc3_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc3_g3_1)
  %wb_g3_3 = call <16 x half> @w8c_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
  %px2_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px2_blk, i64 240
  %xa2_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px2_g3_3)
  %acc2_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa2_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc2_g3_2)
  %px3_g3_3 = getelementptr inbounds half, ptr addrspace(1) %px3_blk, i64 240
  %xa3_g3_3 = call <16 x half> @w8c_load16_f16(ptr addrspace(1) %px3_g3_3)
  %acc3_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa3_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc3_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit
do_store:
  %bo_0_0  = add i32 %b_base, 0
  %bb_0_0  = add i32 %bo_0_0, %half
  %bok_0_0 = icmp ult i32 %bb_0_0, %B
  br i1 %bok_0_0, label %st_0_0, label %sn_0_0
st_0_0:
  %v_0_0   = extractelement <8 x float> %acc0_g3_3, i32 0
  %sc_0_0  = fmul float %v_0_0, %scale
  %b64_0_0 = zext i32 %bb_0_0 to i64
  %yo_0_0  = mul i64 %b64_0_0, %M64
  %yi_0_0  = add i64 %yo_0_0, %row64
  %py_0_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_0
  store float %sc_0_0, ptr addrspace(1) %py_0_0, align 4
  br label %sn_0_0
sn_0_0:
  %bo_0_1  = add i32 %b_base, 2
  %bb_0_1  = add i32 %bo_0_1, %half
  %bok_0_1 = icmp ult i32 %bb_0_1, %B
  br i1 %bok_0_1, label %st_0_1, label %sn_0_1
st_0_1:
  %v_0_1   = extractelement <8 x float> %acc0_g3_3, i32 1
  %sc_0_1  = fmul float %v_0_1, %scale
  %b64_0_1 = zext i32 %bb_0_1 to i64
  %yo_0_1  = mul i64 %b64_0_1, %M64
  %yi_0_1  = add i64 %yo_0_1, %row64
  %py_0_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_1
  store float %sc_0_1, ptr addrspace(1) %py_0_1, align 4
  br label %sn_0_1
sn_0_1:
  %bo_0_2  = add i32 %b_base, 4
  %bb_0_2  = add i32 %bo_0_2, %half
  %bok_0_2 = icmp ult i32 %bb_0_2, %B
  br i1 %bok_0_2, label %st_0_2, label %sn_0_2
st_0_2:
  %v_0_2   = extractelement <8 x float> %acc0_g3_3, i32 2
  %sc_0_2  = fmul float %v_0_2, %scale
  %b64_0_2 = zext i32 %bb_0_2 to i64
  %yo_0_2  = mul i64 %b64_0_2, %M64
  %yi_0_2  = add i64 %yo_0_2, %row64
  %py_0_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_2
  store float %sc_0_2, ptr addrspace(1) %py_0_2, align 4
  br label %sn_0_2
sn_0_2:
  %bo_0_3  = add i32 %b_base, 6
  %bb_0_3  = add i32 %bo_0_3, %half
  %bok_0_3 = icmp ult i32 %bb_0_3, %B
  br i1 %bok_0_3, label %st_0_3, label %sn_0_3
st_0_3:
  %v_0_3   = extractelement <8 x float> %acc0_g3_3, i32 3
  %sc_0_3  = fmul float %v_0_3, %scale
  %b64_0_3 = zext i32 %bb_0_3 to i64
  %yo_0_3  = mul i64 %b64_0_3, %M64
  %yi_0_3  = add i64 %yo_0_3, %row64
  %py_0_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_3
  store float %sc_0_3, ptr addrspace(1) %py_0_3, align 4
  br label %sn_0_3
sn_0_3:
  %bo_0_4  = add i32 %b_base, 8
  %bb_0_4  = add i32 %bo_0_4, %half
  %bok_0_4 = icmp ult i32 %bb_0_4, %B
  br i1 %bok_0_4, label %st_0_4, label %sn_0_4
st_0_4:
  %v_0_4   = extractelement <8 x float> %acc0_g3_3, i32 4
  %sc_0_4  = fmul float %v_0_4, %scale
  %b64_0_4 = zext i32 %bb_0_4 to i64
  %yo_0_4  = mul i64 %b64_0_4, %M64
  %yi_0_4  = add i64 %yo_0_4, %row64
  %py_0_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_4
  store float %sc_0_4, ptr addrspace(1) %py_0_4, align 4
  br label %sn_0_4
sn_0_4:
  %bo_0_5  = add i32 %b_base, 10
  %bb_0_5  = add i32 %bo_0_5, %half
  %bok_0_5 = icmp ult i32 %bb_0_5, %B
  br i1 %bok_0_5, label %st_0_5, label %sn_0_5
st_0_5:
  %v_0_5   = extractelement <8 x float> %acc0_g3_3, i32 5
  %sc_0_5  = fmul float %v_0_5, %scale
  %b64_0_5 = zext i32 %bb_0_5 to i64
  %yo_0_5  = mul i64 %b64_0_5, %M64
  %yi_0_5  = add i64 %yo_0_5, %row64
  %py_0_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_5
  store float %sc_0_5, ptr addrspace(1) %py_0_5, align 4
  br label %sn_0_5
sn_0_5:
  %bo_0_6  = add i32 %b_base, 12
  %bb_0_6  = add i32 %bo_0_6, %half
  %bok_0_6 = icmp ult i32 %bb_0_6, %B
  br i1 %bok_0_6, label %st_0_6, label %sn_0_6
st_0_6:
  %v_0_6   = extractelement <8 x float> %acc0_g3_3, i32 6
  %sc_0_6  = fmul float %v_0_6, %scale
  %b64_0_6 = zext i32 %bb_0_6 to i64
  %yo_0_6  = mul i64 %b64_0_6, %M64
  %yi_0_6  = add i64 %yo_0_6, %row64
  %py_0_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_6
  store float %sc_0_6, ptr addrspace(1) %py_0_6, align 4
  br label %sn_0_6
sn_0_6:
  %bo_0_7  = add i32 %b_base, 14
  %bb_0_7  = add i32 %bo_0_7, %half
  %bok_0_7 = icmp ult i32 %bb_0_7, %B
  br i1 %bok_0_7, label %st_0_7, label %sn_0_7
st_0_7:
  %v_0_7   = extractelement <8 x float> %acc0_g3_3, i32 7
  %sc_0_7  = fmul float %v_0_7, %scale
  %b64_0_7 = zext i32 %bb_0_7 to i64
  %yo_0_7  = mul i64 %b64_0_7, %M64
  %yi_0_7  = add i64 %yo_0_7, %row64
  %py_0_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0_7
  store float %sc_0_7, ptr addrspace(1) %py_0_7, align 4
  br label %sn_0_7
sn_0_7:
  %bo_1_0  = add i32 %b_base, 16
  %bb_1_0  = add i32 %bo_1_0, %half
  %bok_1_0 = icmp ult i32 %bb_1_0, %B
  br i1 %bok_1_0, label %st_1_0, label %sn_1_0
st_1_0:
  %v_1_0   = extractelement <8 x float> %acc1_g3_3, i32 0
  %sc_1_0  = fmul float %v_1_0, %scale
  %b64_1_0 = zext i32 %bb_1_0 to i64
  %yo_1_0  = mul i64 %b64_1_0, %M64
  %yi_1_0  = add i64 %yo_1_0, %row64
  %py_1_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_0
  store float %sc_1_0, ptr addrspace(1) %py_1_0, align 4
  br label %sn_1_0
sn_1_0:
  %bo_1_1  = add i32 %b_base, 18
  %bb_1_1  = add i32 %bo_1_1, %half
  %bok_1_1 = icmp ult i32 %bb_1_1, %B
  br i1 %bok_1_1, label %st_1_1, label %sn_1_1
st_1_1:
  %v_1_1   = extractelement <8 x float> %acc1_g3_3, i32 1
  %sc_1_1  = fmul float %v_1_1, %scale
  %b64_1_1 = zext i32 %bb_1_1 to i64
  %yo_1_1  = mul i64 %b64_1_1, %M64
  %yi_1_1  = add i64 %yo_1_1, %row64
  %py_1_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_1
  store float %sc_1_1, ptr addrspace(1) %py_1_1, align 4
  br label %sn_1_1
sn_1_1:
  %bo_1_2  = add i32 %b_base, 20
  %bb_1_2  = add i32 %bo_1_2, %half
  %bok_1_2 = icmp ult i32 %bb_1_2, %B
  br i1 %bok_1_2, label %st_1_2, label %sn_1_2
st_1_2:
  %v_1_2   = extractelement <8 x float> %acc1_g3_3, i32 2
  %sc_1_2  = fmul float %v_1_2, %scale
  %b64_1_2 = zext i32 %bb_1_2 to i64
  %yo_1_2  = mul i64 %b64_1_2, %M64
  %yi_1_2  = add i64 %yo_1_2, %row64
  %py_1_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_2
  store float %sc_1_2, ptr addrspace(1) %py_1_2, align 4
  br label %sn_1_2
sn_1_2:
  %bo_1_3  = add i32 %b_base, 22
  %bb_1_3  = add i32 %bo_1_3, %half
  %bok_1_3 = icmp ult i32 %bb_1_3, %B
  br i1 %bok_1_3, label %st_1_3, label %sn_1_3
st_1_3:
  %v_1_3   = extractelement <8 x float> %acc1_g3_3, i32 3
  %sc_1_3  = fmul float %v_1_3, %scale
  %b64_1_3 = zext i32 %bb_1_3 to i64
  %yo_1_3  = mul i64 %b64_1_3, %M64
  %yi_1_3  = add i64 %yo_1_3, %row64
  %py_1_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_3
  store float %sc_1_3, ptr addrspace(1) %py_1_3, align 4
  br label %sn_1_3
sn_1_3:
  %bo_1_4  = add i32 %b_base, 24
  %bb_1_4  = add i32 %bo_1_4, %half
  %bok_1_4 = icmp ult i32 %bb_1_4, %B
  br i1 %bok_1_4, label %st_1_4, label %sn_1_4
st_1_4:
  %v_1_4   = extractelement <8 x float> %acc1_g3_3, i32 4
  %sc_1_4  = fmul float %v_1_4, %scale
  %b64_1_4 = zext i32 %bb_1_4 to i64
  %yo_1_4  = mul i64 %b64_1_4, %M64
  %yi_1_4  = add i64 %yo_1_4, %row64
  %py_1_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_4
  store float %sc_1_4, ptr addrspace(1) %py_1_4, align 4
  br label %sn_1_4
sn_1_4:
  %bo_1_5  = add i32 %b_base, 26
  %bb_1_5  = add i32 %bo_1_5, %half
  %bok_1_5 = icmp ult i32 %bb_1_5, %B
  br i1 %bok_1_5, label %st_1_5, label %sn_1_5
st_1_5:
  %v_1_5   = extractelement <8 x float> %acc1_g3_3, i32 5
  %sc_1_5  = fmul float %v_1_5, %scale
  %b64_1_5 = zext i32 %bb_1_5 to i64
  %yo_1_5  = mul i64 %b64_1_5, %M64
  %yi_1_5  = add i64 %yo_1_5, %row64
  %py_1_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_5
  store float %sc_1_5, ptr addrspace(1) %py_1_5, align 4
  br label %sn_1_5
sn_1_5:
  %bo_1_6  = add i32 %b_base, 28
  %bb_1_6  = add i32 %bo_1_6, %half
  %bok_1_6 = icmp ult i32 %bb_1_6, %B
  br i1 %bok_1_6, label %st_1_6, label %sn_1_6
st_1_6:
  %v_1_6   = extractelement <8 x float> %acc1_g3_3, i32 6
  %sc_1_6  = fmul float %v_1_6, %scale
  %b64_1_6 = zext i32 %bb_1_6 to i64
  %yo_1_6  = mul i64 %b64_1_6, %M64
  %yi_1_6  = add i64 %yo_1_6, %row64
  %py_1_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_6
  store float %sc_1_6, ptr addrspace(1) %py_1_6, align 4
  br label %sn_1_6
sn_1_6:
  %bo_1_7  = add i32 %b_base, 30
  %bb_1_7  = add i32 %bo_1_7, %half
  %bok_1_7 = icmp ult i32 %bb_1_7, %B
  br i1 %bok_1_7, label %st_1_7, label %sn_1_7
st_1_7:
  %v_1_7   = extractelement <8 x float> %acc1_g3_3, i32 7
  %sc_1_7  = fmul float %v_1_7, %scale
  %b64_1_7 = zext i32 %bb_1_7 to i64
  %yo_1_7  = mul i64 %b64_1_7, %M64
  %yi_1_7  = add i64 %yo_1_7, %row64
  %py_1_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1_7
  store float %sc_1_7, ptr addrspace(1) %py_1_7, align 4
  br label %sn_1_7
sn_1_7:
  %bo_2_0  = add i32 %b_base, 32
  %bb_2_0  = add i32 %bo_2_0, %half
  %bok_2_0 = icmp ult i32 %bb_2_0, %B
  br i1 %bok_2_0, label %st_2_0, label %sn_2_0
st_2_0:
  %v_2_0   = extractelement <8 x float> %acc2_g3_3, i32 0
  %sc_2_0  = fmul float %v_2_0, %scale
  %b64_2_0 = zext i32 %bb_2_0 to i64
  %yo_2_0  = mul i64 %b64_2_0, %M64
  %yi_2_0  = add i64 %yo_2_0, %row64
  %py_2_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_0
  store float %sc_2_0, ptr addrspace(1) %py_2_0, align 4
  br label %sn_2_0
sn_2_0:
  %bo_2_1  = add i32 %b_base, 34
  %bb_2_1  = add i32 %bo_2_1, %half
  %bok_2_1 = icmp ult i32 %bb_2_1, %B
  br i1 %bok_2_1, label %st_2_1, label %sn_2_1
st_2_1:
  %v_2_1   = extractelement <8 x float> %acc2_g3_3, i32 1
  %sc_2_1  = fmul float %v_2_1, %scale
  %b64_2_1 = zext i32 %bb_2_1 to i64
  %yo_2_1  = mul i64 %b64_2_1, %M64
  %yi_2_1  = add i64 %yo_2_1, %row64
  %py_2_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_1
  store float %sc_2_1, ptr addrspace(1) %py_2_1, align 4
  br label %sn_2_1
sn_2_1:
  %bo_2_2  = add i32 %b_base, 36
  %bb_2_2  = add i32 %bo_2_2, %half
  %bok_2_2 = icmp ult i32 %bb_2_2, %B
  br i1 %bok_2_2, label %st_2_2, label %sn_2_2
st_2_2:
  %v_2_2   = extractelement <8 x float> %acc2_g3_3, i32 2
  %sc_2_2  = fmul float %v_2_2, %scale
  %b64_2_2 = zext i32 %bb_2_2 to i64
  %yo_2_2  = mul i64 %b64_2_2, %M64
  %yi_2_2  = add i64 %yo_2_2, %row64
  %py_2_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_2
  store float %sc_2_2, ptr addrspace(1) %py_2_2, align 4
  br label %sn_2_2
sn_2_2:
  %bo_2_3  = add i32 %b_base, 38
  %bb_2_3  = add i32 %bo_2_3, %half
  %bok_2_3 = icmp ult i32 %bb_2_3, %B
  br i1 %bok_2_3, label %st_2_3, label %sn_2_3
st_2_3:
  %v_2_3   = extractelement <8 x float> %acc2_g3_3, i32 3
  %sc_2_3  = fmul float %v_2_3, %scale
  %b64_2_3 = zext i32 %bb_2_3 to i64
  %yo_2_3  = mul i64 %b64_2_3, %M64
  %yi_2_3  = add i64 %yo_2_3, %row64
  %py_2_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_3
  store float %sc_2_3, ptr addrspace(1) %py_2_3, align 4
  br label %sn_2_3
sn_2_3:
  %bo_2_4  = add i32 %b_base, 40
  %bb_2_4  = add i32 %bo_2_4, %half
  %bok_2_4 = icmp ult i32 %bb_2_4, %B
  br i1 %bok_2_4, label %st_2_4, label %sn_2_4
st_2_4:
  %v_2_4   = extractelement <8 x float> %acc2_g3_3, i32 4
  %sc_2_4  = fmul float %v_2_4, %scale
  %b64_2_4 = zext i32 %bb_2_4 to i64
  %yo_2_4  = mul i64 %b64_2_4, %M64
  %yi_2_4  = add i64 %yo_2_4, %row64
  %py_2_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_4
  store float %sc_2_4, ptr addrspace(1) %py_2_4, align 4
  br label %sn_2_4
sn_2_4:
  %bo_2_5  = add i32 %b_base, 42
  %bb_2_5  = add i32 %bo_2_5, %half
  %bok_2_5 = icmp ult i32 %bb_2_5, %B
  br i1 %bok_2_5, label %st_2_5, label %sn_2_5
st_2_5:
  %v_2_5   = extractelement <8 x float> %acc2_g3_3, i32 5
  %sc_2_5  = fmul float %v_2_5, %scale
  %b64_2_5 = zext i32 %bb_2_5 to i64
  %yo_2_5  = mul i64 %b64_2_5, %M64
  %yi_2_5  = add i64 %yo_2_5, %row64
  %py_2_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_5
  store float %sc_2_5, ptr addrspace(1) %py_2_5, align 4
  br label %sn_2_5
sn_2_5:
  %bo_2_6  = add i32 %b_base, 44
  %bb_2_6  = add i32 %bo_2_6, %half
  %bok_2_6 = icmp ult i32 %bb_2_6, %B
  br i1 %bok_2_6, label %st_2_6, label %sn_2_6
st_2_6:
  %v_2_6   = extractelement <8 x float> %acc2_g3_3, i32 6
  %sc_2_6  = fmul float %v_2_6, %scale
  %b64_2_6 = zext i32 %bb_2_6 to i64
  %yo_2_6  = mul i64 %b64_2_6, %M64
  %yi_2_6  = add i64 %yo_2_6, %row64
  %py_2_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_6
  store float %sc_2_6, ptr addrspace(1) %py_2_6, align 4
  br label %sn_2_6
sn_2_6:
  %bo_2_7  = add i32 %b_base, 46
  %bb_2_7  = add i32 %bo_2_7, %half
  %bok_2_7 = icmp ult i32 %bb_2_7, %B
  br i1 %bok_2_7, label %st_2_7, label %sn_2_7
st_2_7:
  %v_2_7   = extractelement <8 x float> %acc2_g3_3, i32 7
  %sc_2_7  = fmul float %v_2_7, %scale
  %b64_2_7 = zext i32 %bb_2_7 to i64
  %yo_2_7  = mul i64 %b64_2_7, %M64
  %yi_2_7  = add i64 %yo_2_7, %row64
  %py_2_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2_7
  store float %sc_2_7, ptr addrspace(1) %py_2_7, align 4
  br label %sn_2_7
sn_2_7:
  %bo_3_0  = add i32 %b_base, 48
  %bb_3_0  = add i32 %bo_3_0, %half
  %bok_3_0 = icmp ult i32 %bb_3_0, %B
  br i1 %bok_3_0, label %st_3_0, label %sn_3_0
st_3_0:
  %v_3_0   = extractelement <8 x float> %acc3_g3_3, i32 0
  %sc_3_0  = fmul float %v_3_0, %scale
  %b64_3_0 = zext i32 %bb_3_0 to i64
  %yo_3_0  = mul i64 %b64_3_0, %M64
  %yi_3_0  = add i64 %yo_3_0, %row64
  %py_3_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_0
  store float %sc_3_0, ptr addrspace(1) %py_3_0, align 4
  br label %sn_3_0
sn_3_0:
  %bo_3_1  = add i32 %b_base, 50
  %bb_3_1  = add i32 %bo_3_1, %half
  %bok_3_1 = icmp ult i32 %bb_3_1, %B
  br i1 %bok_3_1, label %st_3_1, label %sn_3_1
st_3_1:
  %v_3_1   = extractelement <8 x float> %acc3_g3_3, i32 1
  %sc_3_1  = fmul float %v_3_1, %scale
  %b64_3_1 = zext i32 %bb_3_1 to i64
  %yo_3_1  = mul i64 %b64_3_1, %M64
  %yi_3_1  = add i64 %yo_3_1, %row64
  %py_3_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_1
  store float %sc_3_1, ptr addrspace(1) %py_3_1, align 4
  br label %sn_3_1
sn_3_1:
  %bo_3_2  = add i32 %b_base, 52
  %bb_3_2  = add i32 %bo_3_2, %half
  %bok_3_2 = icmp ult i32 %bb_3_2, %B
  br i1 %bok_3_2, label %st_3_2, label %sn_3_2
st_3_2:
  %v_3_2   = extractelement <8 x float> %acc3_g3_3, i32 2
  %sc_3_2  = fmul float %v_3_2, %scale
  %b64_3_2 = zext i32 %bb_3_2 to i64
  %yo_3_2  = mul i64 %b64_3_2, %M64
  %yi_3_2  = add i64 %yo_3_2, %row64
  %py_3_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_2
  store float %sc_3_2, ptr addrspace(1) %py_3_2, align 4
  br label %sn_3_2
sn_3_2:
  %bo_3_3  = add i32 %b_base, 54
  %bb_3_3  = add i32 %bo_3_3, %half
  %bok_3_3 = icmp ult i32 %bb_3_3, %B
  br i1 %bok_3_3, label %st_3_3, label %sn_3_3
st_3_3:
  %v_3_3   = extractelement <8 x float> %acc3_g3_3, i32 3
  %sc_3_3  = fmul float %v_3_3, %scale
  %b64_3_3 = zext i32 %bb_3_3 to i64
  %yo_3_3  = mul i64 %b64_3_3, %M64
  %yi_3_3  = add i64 %yo_3_3, %row64
  %py_3_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_3
  store float %sc_3_3, ptr addrspace(1) %py_3_3, align 4
  br label %sn_3_3
sn_3_3:
  %bo_3_4  = add i32 %b_base, 56
  %bb_3_4  = add i32 %bo_3_4, %half
  %bok_3_4 = icmp ult i32 %bb_3_4, %B
  br i1 %bok_3_4, label %st_3_4, label %sn_3_4
st_3_4:
  %v_3_4   = extractelement <8 x float> %acc3_g3_3, i32 4
  %sc_3_4  = fmul float %v_3_4, %scale
  %b64_3_4 = zext i32 %bb_3_4 to i64
  %yo_3_4  = mul i64 %b64_3_4, %M64
  %yi_3_4  = add i64 %yo_3_4, %row64
  %py_3_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_4
  store float %sc_3_4, ptr addrspace(1) %py_3_4, align 4
  br label %sn_3_4
sn_3_4:
  %bo_3_5  = add i32 %b_base, 58
  %bb_3_5  = add i32 %bo_3_5, %half
  %bok_3_5 = icmp ult i32 %bb_3_5, %B
  br i1 %bok_3_5, label %st_3_5, label %sn_3_5
st_3_5:
  %v_3_5   = extractelement <8 x float> %acc3_g3_3, i32 5
  %sc_3_5  = fmul float %v_3_5, %scale
  %b64_3_5 = zext i32 %bb_3_5 to i64
  %yo_3_5  = mul i64 %b64_3_5, %M64
  %yi_3_5  = add i64 %yo_3_5, %row64
  %py_3_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_5
  store float %sc_3_5, ptr addrspace(1) %py_3_5, align 4
  br label %sn_3_5
sn_3_5:
  %bo_3_6  = add i32 %b_base, 60
  %bb_3_6  = add i32 %bo_3_6, %half
  %bok_3_6 = icmp ult i32 %bb_3_6, %B
  br i1 %bok_3_6, label %st_3_6, label %sn_3_6
st_3_6:
  %v_3_6   = extractelement <8 x float> %acc3_g3_3, i32 6
  %sc_3_6  = fmul float %v_3_6, %scale
  %b64_3_6 = zext i32 %bb_3_6 to i64
  %yo_3_6  = mul i64 %b64_3_6, %M64
  %yi_3_6  = add i64 %yo_3_6, %row64
  %py_3_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_6
  store float %sc_3_6, ptr addrspace(1) %py_3_6, align 4
  br label %sn_3_6
sn_3_6:
  %bo_3_7  = add i32 %b_base, 62
  %bb_3_7  = add i32 %bo_3_7, %half
  %bok_3_7 = icmp ult i32 %bb_3_7, %B
  br i1 %bok_3_7, label %st_3_7, label %sn_3_7
st_3_7:
  %v_3_7   = extractelement <8 x float> %acc3_g3_3, i32 7
  %sc_3_7  = fmul float %v_3_7, %scale
  %b64_3_7 = zext i32 %bb_3_7 to i64
  %yo_3_7  = mul i64 %b64_3_7, %M64
  %yi_3_7  = add i64 %yo_3_7, %row64
  %py_3_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3_7
  store float %sc_3_7, ptr addrspace(1) %py_3_7, align 4
  br label %sn_3_7
sn_3_7:
  br label %exit
exit:
  ret void
}
