; ============================================================================
; Wave 9C gfx1151 Kernels — Custom JKO_D4 (Q4_A64, 144 B/256, 4.50 bpw)
; Zero-spill GEMV, B=3/5/7 Batched Decode, WMMA16, and L2-Swizzled WMMA64-F16
; ============================================================================

define internal float @w9_wave_sum(float %v) alwaysinline {
  %b0 = bitcast float %v to i32
  %s0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b0, i32 1055)
  %f0 = bitcast i32 %s0 to float
  %a0 = fadd float %v, %f0
  %b1 = bitcast float %a0 to i32
  %s1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b1, i32 2079)
  %f1 = bitcast i32 %s1 to float
  %a1 = fadd float %a0, %f1
  %b2 = bitcast float %a1 to i32
  %s2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b2, i32 4127)
  %f2 = bitcast i32 %s2 to float
  %a2 = fadd float %a1, %f2
  %b3 = bitcast float %a2 to i32
  %s3 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b3, i32 8223)
  %f3 = bitcast i32 %s3 to float
  %a3 = fadd float %a2, %f3
  %b4 = bitcast float %a3 to i32
  %s4 = call i32 @llvm.amdgcn.ds.swizzle(i32 %b4, i32 16415)
  %f4 = bitcast i32 %s4 to float
  %a4 = fadd float %a3, %f4
  ret float %a4
}

define internal <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %p) alwaysinline {
  %p0 = getelementptr inbounds float, ptr addrspace(1) %p, i64 0
  %f0 = load <4 x float>, ptr addrspace(1) %p0, align 16
  %h0 = fptrunc <4 x float> %f0 to <4 x half>
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 4
  %f1 = load <4 x float>, ptr addrspace(1) %p1, align 16
  %h1 = fptrunc <4 x float> %f1 to <4 x half>
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p, i64 8
  %f2 = load <4 x float>, ptr addrspace(1) %p2, align 16
  %h2 = fptrunc <4 x float> %f2 to <4 x half>
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p, i64 12
  %f3 = load <4 x float>, ptr addrspace(1) %p3, align 16
  %h3 = fptrunc <4 x float> %f3 to <4 x half>
  %h01 = shufflevector <4 x half> %h0, <4 x half> %h1, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %h23 = shufflevector <4 x half> %h2, <4 x half> %h3, <8 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7>
  %res = shufflevector <8 x half> %h01, <8 x half> %h23, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %res
}

define internal <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv, half %dh, half %mh) alwaysinline {
  %dv0 = insertelement <8 x half> poison, half %dh, i32 0
  %dv  = shufflevector <8 x half> %dv0, <8 x half> poison, <8 x i32> zeroinitializer
  %mv0 = insertelement <8 x half> poison, half %mh, i32 0
  %mv  = shufflevector <8 x half> %mv0, <8 x half> poison, <8 x i32> zeroinitializer
  %w0 = extractelement <4 x i32> %qv, i32 0
  %w1 = extractelement <4 x i32> %qv, i32 1
  %w2 = extractelement <4 x i32> %qv, i32 2
  %w3 = extractelement <4 x i32> %qv, i32 3
  %n0 = and i32 %w0, 15
  %u0 = trunc i32 %n0 to i16
  %hf0 = uitofp i16 %u0 to half
  %vh0_0 = insertelement <8 x half> poison, half %hf0, i32 0
  %s1 = lshr i32 %w0, 8
  %n1 = and i32 %s1, 15
  %u1 = trunc i32 %n1 to i16
  %hf1 = uitofp i16 %u1 to half
  %vh0_1 = insertelement <8 x half> %vh0_0, half %hf1, i32 1
  %s2 = lshr i32 %w0, 16
  %n2 = and i32 %s2, 15
  %u2 = trunc i32 %n2 to i16
  %hf2 = uitofp i16 %u2 to half
  %vh0_2 = insertelement <8 x half> %vh0_1, half %hf2, i32 2
  %s3 = lshr i32 %w0, 24
  %n3 = and i32 %s3, 15
  %u3 = trunc i32 %n3 to i16
  %hf3 = uitofp i16 %u3 to half
  %vh0_3 = insertelement <8 x half> %vh0_2, half %hf3, i32 3
  %n4 = and i32 %w1, 15
  %u4 = trunc i32 %n4 to i16
  %hf4 = uitofp i16 %u4 to half
  %vh0_4 = insertelement <8 x half> %vh0_3, half %hf4, i32 4
  %s5 = lshr i32 %w1, 8
  %n5 = and i32 %s5, 15
  %u5 = trunc i32 %n5 to i16
  %hf5 = uitofp i16 %u5 to half
  %vh0_5 = insertelement <8 x half> %vh0_4, half %hf5, i32 5
  %s6 = lshr i32 %w1, 16
  %n6 = and i32 %s6, 15
  %u6 = trunc i32 %n6 to i16
  %hf6 = uitofp i16 %u6 to half
  %vh0_6 = insertelement <8 x half> %vh0_5, half %hf6, i32 6
  %s7 = lshr i32 %w1, 24
  %n7 = and i32 %s7, 15
  %u7 = trunc i32 %n7 to i16
  %hf7 = uitofp i16 %u7 to half
  %vh0_7 = insertelement <8 x half> %vh0_6, half %hf7, i32 7
  %out0 = call <8 x half> @llvm.fma.v8f16(<8 x half> %vh0_7, <8 x half> %dv, <8 x half> %mv)
  %n8 = and i32 %w2, 15
  %u8 = trunc i32 %n8 to i16
  %hf8 = uitofp i16 %u8 to half
  %vh1_0 = insertelement <8 x half> poison, half %hf8, i32 0
  %s9 = lshr i32 %w2, 8
  %n9 = and i32 %s9, 15
  %u9 = trunc i32 %n9 to i16
  %hf9 = uitofp i16 %u9 to half
  %vh1_1 = insertelement <8 x half> %vh1_0, half %hf9, i32 1
  %s10 = lshr i32 %w2, 16
  %n10 = and i32 %s10, 15
  %u10 = trunc i32 %n10 to i16
  %hf10 = uitofp i16 %u10 to half
  %vh1_2 = insertelement <8 x half> %vh1_1, half %hf10, i32 2
  %s11 = lshr i32 %w2, 24
  %n11 = and i32 %s11, 15
  %u11 = trunc i32 %n11 to i16
  %hf11 = uitofp i16 %u11 to half
  %vh1_3 = insertelement <8 x half> %vh1_2, half %hf11, i32 3
  %n12 = and i32 %w3, 15
  %u12 = trunc i32 %n12 to i16
  %hf12 = uitofp i16 %u12 to half
  %vh1_4 = insertelement <8 x half> %vh1_3, half %hf12, i32 4
  %s13 = lshr i32 %w3, 8
  %n13 = and i32 %s13, 15
  %u13 = trunc i32 %n13 to i16
  %hf13 = uitofp i16 %u13 to half
  %vh1_5 = insertelement <8 x half> %vh1_4, half %hf13, i32 5
  %s14 = lshr i32 %w3, 16
  %n14 = and i32 %s14, 15
  %u14 = trunc i32 %n14 to i16
  %hf14 = uitofp i16 %u14 to half
  %vh1_6 = insertelement <8 x half> %vh1_5, half %hf14, i32 6
  %s15 = lshr i32 %w3, 24
  %n15 = and i32 %s15, 15
  %u15 = trunc i32 %n15 to i16
  %hf15 = uitofp i16 %u15 to half
  %vh1_7 = insertelement <8 x half> %vh1_6, half %hf15, i32 7
  %out1 = call <8 x half> @llvm.fma.v8f16(<8 x half> %vh1_7, <8 x half> %dv, <8 x half> %mv)
  %res = shufflevector <8 x half> %out0, <8 x half> %out1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %res
}

define internal <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv, half %dh, half %mh) alwaysinline {
  %dv0 = insertelement <8 x half> poison, half %dh, i32 0
  %dv  = shufflevector <8 x half> %dv0, <8 x half> poison, <8 x i32> zeroinitializer
  %mv0 = insertelement <8 x half> poison, half %mh, i32 0
  %mv  = shufflevector <8 x half> %mv0, <8 x half> poison, <8 x i32> zeroinitializer
  %w0 = extractelement <4 x i32> %qv, i32 0
  %w1 = extractelement <4 x i32> %qv, i32 1
  %w2 = extractelement <4 x i32> %qv, i32 2
  %w3 = extractelement <4 x i32> %qv, i32 3
  %s0 = lshr i32 %w0, 4
  %n0 = and i32 %s0, 15
  %u0 = trunc i32 %n0 to i16
  %hf0 = uitofp i16 %u0 to half
  %vh0_0 = insertelement <8 x half> poison, half %hf0, i32 0
  %s1 = lshr i32 %w0, 12
  %n1 = and i32 %s1, 15
  %u1 = trunc i32 %n1 to i16
  %hf1 = uitofp i16 %u1 to half
  %vh0_1 = insertelement <8 x half> %vh0_0, half %hf1, i32 1
  %s2 = lshr i32 %w0, 20
  %n2 = and i32 %s2, 15
  %u2 = trunc i32 %n2 to i16
  %hf2 = uitofp i16 %u2 to half
  %vh0_2 = insertelement <8 x half> %vh0_1, half %hf2, i32 2
  %s3 = lshr i32 %w0, 28
  %n3 = and i32 %s3, 15
  %u3 = trunc i32 %n3 to i16
  %hf3 = uitofp i16 %u3 to half
  %vh0_3 = insertelement <8 x half> %vh0_2, half %hf3, i32 3
  %s4 = lshr i32 %w1, 4
  %n4 = and i32 %s4, 15
  %u4 = trunc i32 %n4 to i16
  %hf4 = uitofp i16 %u4 to half
  %vh0_4 = insertelement <8 x half> %vh0_3, half %hf4, i32 4
  %s5 = lshr i32 %w1, 12
  %n5 = and i32 %s5, 15
  %u5 = trunc i32 %n5 to i16
  %hf5 = uitofp i16 %u5 to half
  %vh0_5 = insertelement <8 x half> %vh0_4, half %hf5, i32 5
  %s6 = lshr i32 %w1, 20
  %n6 = and i32 %s6, 15
  %u6 = trunc i32 %n6 to i16
  %hf6 = uitofp i16 %u6 to half
  %vh0_6 = insertelement <8 x half> %vh0_5, half %hf6, i32 6
  %s7 = lshr i32 %w1, 28
  %n7 = and i32 %s7, 15
  %u7 = trunc i32 %n7 to i16
  %hf7 = uitofp i16 %u7 to half
  %vh0_7 = insertelement <8 x half> %vh0_6, half %hf7, i32 7
  %out0 = call <8 x half> @llvm.fma.v8f16(<8 x half> %vh0_7, <8 x half> %dv, <8 x half> %mv)
  %s8 = lshr i32 %w2, 4
  %n8 = and i32 %s8, 15
  %u8 = trunc i32 %n8 to i16
  %hf8 = uitofp i16 %u8 to half
  %vh1_0 = insertelement <8 x half> poison, half %hf8, i32 0
  %s9 = lshr i32 %w2, 12
  %n9 = and i32 %s9, 15
  %u9 = trunc i32 %n9 to i16
  %hf9 = uitofp i16 %u9 to half
  %vh1_1 = insertelement <8 x half> %vh1_0, half %hf9, i32 1
  %s10 = lshr i32 %w2, 20
  %n10 = and i32 %s10, 15
  %u10 = trunc i32 %n10 to i16
  %hf10 = uitofp i16 %u10 to half
  %vh1_2 = insertelement <8 x half> %vh1_1, half %hf10, i32 2
  %s11 = lshr i32 %w2, 28
  %n11 = and i32 %s11, 15
  %u11 = trunc i32 %n11 to i16
  %hf11 = uitofp i16 %u11 to half
  %vh1_3 = insertelement <8 x half> %vh1_2, half %hf11, i32 3
  %s12 = lshr i32 %w3, 4
  %n12 = and i32 %s12, 15
  %u12 = trunc i32 %n12 to i16
  %hf12 = uitofp i16 %u12 to half
  %vh1_4 = insertelement <8 x half> %vh1_3, half %hf12, i32 4
  %s13 = lshr i32 %w3, 12
  %n13 = and i32 %s13, 15
  %u13 = trunc i32 %n13 to i16
  %hf13 = uitofp i16 %u13 to half
  %vh1_5 = insertelement <8 x half> %vh1_4, half %hf13, i32 5
  %s14 = lshr i32 %w3, 20
  %n14 = and i32 %s14, 15
  %u14 = trunc i32 %n14 to i16
  %hf14 = uitofp i16 %u14 to half
  %vh1_6 = insertelement <8 x half> %vh1_5, half %hf14, i32 6
  %s15 = lshr i32 %w3, 28
  %n15 = and i32 %s15, 15
  %u15 = trunc i32 %n15 to i16
  %hf15 = uitofp i16 %u15 to half
  %vh1_7 = insertelement <8 x half> %vh1_6, half %hf15, i32 7
  %out1 = call <8 x half> @llvm.fma.v8f16(<8 x half> %vh1_7, <8 x half> %dv, <8 x half> %mv)
  %res = shufflevector <8 x half> %out0, <8 x half> %out1, <16 x i32> <i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 6,i32 7,i32 8,i32 9,i32 10,i32 11,i32 12,i32 13,i32 14,i32 15>
  ret <16 x half> %res
}

; ----------------------------------------------------------------------------
; ds41_gemv_d4_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 B<=1
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemv_d4_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, float %scale, i32 %add_flag) #0 {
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
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 0
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  br i1 %da, label %sa_0, label %ss_0
sa_0:
  %ov_0 = load float, ptr addrspace(1) %py_0, align 4
  %av_0 = fadd float %ov_0, %sc_0
  store float %av_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
ss_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemv_d4_grp_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 Grouped B<=1
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemv_d4_grp_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %G, i32 %M_grp, i32 %K_grp, float %scale) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %row0 = shl i32 %gid, 2
  %row  = add i32 %row0, %wave
  %M    = mul i32 %G, %M_grp
  %K    = add i32 %K_grp, 0
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id   = udiv i32 %row, %M_grp
  %g64    = zext i32 %g_id to i64
  %G64    = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %g_xoff
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_b3_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 B<=3
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_b3_w32(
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
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_off = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_off = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_off = mul i64 %b2_64, %K64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %acc1 = phi float [ 0.000000e+00, %prep ], [ %acc1_f, %bloop ]
  %acc2 = phi float [ 0.000000e+00, %prep ], [ %acc2_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %a_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %acc1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %a_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %a_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %a_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %a_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %a_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %a_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %a_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %a_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %a_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %a_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %a_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %a_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %acc1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %a_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %a_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %acc2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %a_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %a_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %a_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %a_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %a_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %a_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %a_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %a_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %a_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %a_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %a_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %a_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %acc2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %a_2_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %sum1 = call float @w9_wave_sum(float %acc1_f)
  %sum2 = call float @w9_wave_sum(float %acc2_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  br i1 %da, label %sa_0, label %ss_0
sa_0:
  %ov_0 = load float, ptr addrspace(1) %py_0, align 4
  %av_0 = fadd float %ov_0, %sc_0
  store float %av_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
ss_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %sc_1 = fmul float %sum1, %scale
  %yo_1 = mul i64 1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sa_1, label %ss_1
sa_1:
  %ov_1 = load float, ptr addrspace(1) %py_1, align 4
  %av_1 = fadd float %ov_1, %sc_1
  store float %av_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
ss_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %sc_2 = fmul float %sum2, %scale
  %yo_2 = mul i64 2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sa_2, label %ss_2
sa_2:
  %ov_2 = load float, ptr addrspace(1) %py_2, align 4
  %av_2 = fadd float %ov_2, %sc_2
  store float %av_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
ss_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_grp_b3_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 Grouped B<=3
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_grp_b3_w32(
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
  %row  = add i32 %row0, %wave
  %M    = mul i32 %G, %M_grp
  %K    = add i32 %K_grp, 0
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id   = udiv i32 %row, %M_grp
  %g64    = zext i32 %g_id to i64
  %G64    = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_s0 = mul i64 %b0_64, %x_row_s
  %x0_off = add i64 %x0_s0, %g_xoff
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_s0 = mul i64 %b1_64, %x_row_s
  %x1_off = add i64 %x1_s0, %g_xoff
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_s0 = mul i64 %b2_64, %x_row_s
  %x2_off = add i64 %x2_s0, %g_xoff
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %acc1 = phi float [ 0.000000e+00, %prep ], [ %acc1_f, %bloop ]
  %acc2 = phi float [ 0.000000e+00, %prep ], [ %acc2_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %a_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %acc1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %a_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %a_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %a_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %a_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %a_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %a_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %a_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %a_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %a_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %a_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %a_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %a_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %acc1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %a_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %a_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %acc2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %a_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %a_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %a_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %a_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %a_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %a_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %a_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %a_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %a_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %a_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %a_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %a_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %acc2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %a_2_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %sum1 = call float @w9_wave_sum(float %acc1_f)
  %sum2 = call float @w9_wave_sum(float %acc2_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %sc_1 = fmul float %sum1, %scale
  %yo_1 = mul i64 1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %sc_2 = fmul float %sum2, %scale
  %yo_2 = mul i64 2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_b5_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 B<=5
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_b5_w32(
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
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_off = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_off = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_off = mul i64 %b2_64, %K64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  %b3_ok = icmp ult i32 3, %B
  %b3_cl = select i1 %b3_ok, i32 3, i32 %B_m1
  %b3_64 = zext i32 %b3_cl to i64
  %x3_off = mul i64 %b3_64, %K64
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_off
  %b4_ok = icmp ult i32 4, %B
  %b4_cl = select i1 %b4_ok, i32 4, i32 %B_m1
  %b4_64 = zext i32 %b4_cl to i64
  %x4_off = mul i64 %b4_64, %K64
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x4_off
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %acc1 = phi float [ 0.000000e+00, %prep ], [ %acc1_f, %bloop ]
  %acc2 = phi float [ 0.000000e+00, %prep ], [ %acc2_f, %bloop ]
  %acc3 = phi float [ 0.000000e+00, %prep ], [ %acc3_f, %bloop ]
  %acc4 = phi float [ 0.000000e+00, %prep ], [ %acc4_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %a_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %acc1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %a_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %a_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %a_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %a_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %a_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %a_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %a_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %a_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %a_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %a_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %a_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %a_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %acc1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %a_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %a_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %acc2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %a_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %a_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %a_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %a_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %a_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %a_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %a_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %a_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %a_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %a_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %a_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %a_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %acc2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %a_2_lo3)
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_lo
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %xlo_3_0 = extractelement <4 x float> %vlo_3, i32 0
  %a_3_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_3_0, float %acc3)
  %xhi_3_0 = extractelement <4 x float> %vhi_3, i32 0
  %a_3_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_3_0, float %a_3_lo0)
  %xlo_3_1 = extractelement <4 x float> %vlo_3, i32 1
  %a_3_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_3_1, float %a_3_hi0)
  %xhi_3_1 = extractelement <4 x float> %vhi_3, i32 1
  %a_3_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_3_1, float %a_3_lo1)
  %xlo_3_2 = extractelement <4 x float> %vlo_3, i32 2
  %a_3_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_3_2, float %a_3_hi1)
  %xhi_3_2 = extractelement <4 x float> %vhi_3, i32 2
  %a_3_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_3_2, float %a_3_lo2)
  %xlo_3_3 = extractelement <4 x float> %vlo_3, i32 3
  %a_3_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_3_3, float %a_3_hi2)
  %xhi_3_3 = extractelement <4 x float> %vhi_3, i32 3
  %acc3_f = call float @llvm.fma.f32(float %whi3, float %xhi_3_3, float %a_3_lo3)
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_lo
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %xlo_4_0 = extractelement <4 x float> %vlo_4, i32 0
  %a_4_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_4_0, float %acc4)
  %xhi_4_0 = extractelement <4 x float> %vhi_4, i32 0
  %a_4_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_4_0, float %a_4_lo0)
  %xlo_4_1 = extractelement <4 x float> %vlo_4, i32 1
  %a_4_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_4_1, float %a_4_hi0)
  %xhi_4_1 = extractelement <4 x float> %vhi_4, i32 1
  %a_4_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_4_1, float %a_4_lo1)
  %xlo_4_2 = extractelement <4 x float> %vlo_4, i32 2
  %a_4_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_4_2, float %a_4_hi1)
  %xhi_4_2 = extractelement <4 x float> %vhi_4, i32 2
  %a_4_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_4_2, float %a_4_lo2)
  %xlo_4_3 = extractelement <4 x float> %vlo_4, i32 3
  %a_4_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_4_3, float %a_4_hi2)
  %xhi_4_3 = extractelement <4 x float> %vhi_4, i32 3
  %acc4_f = call float @llvm.fma.f32(float %whi3, float %xhi_4_3, float %a_4_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %sum1 = call float @w9_wave_sum(float %acc1_f)
  %sum2 = call float @w9_wave_sum(float %acc2_f)
  %sum3 = call float @w9_wave_sum(float %acc3_f)
  %sum4 = call float @w9_wave_sum(float %acc4_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  br i1 %da, label %sa_0, label %ss_0
sa_0:
  %ov_0 = load float, ptr addrspace(1) %py_0, align 4
  %av_0 = fadd float %ov_0, %sc_0
  store float %av_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
ss_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %sc_1 = fmul float %sum1, %scale
  %yo_1 = mul i64 1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sa_1, label %ss_1
sa_1:
  %ov_1 = load float, ptr addrspace(1) %py_1, align 4
  %av_1 = fadd float %ov_1, %sc_1
  store float %av_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
ss_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %sc_2 = fmul float %sum2, %scale
  %yo_2 = mul i64 2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sa_2, label %ss_2
sa_2:
  %ov_2 = load float, ptr addrspace(1) %py_2, align 4
  %av_2 = fadd float %ov_2, %sc_2
  store float %av_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
ss_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  br i1 %b3_ok, label %st_3, label %sn_3
st_3:
  %sc_3 = fmul float %sum3, %scale
  %yo_3 = mul i64 3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sa_3, label %ss_3
sa_3:
  %ov_3 = load float, ptr addrspace(1) %py_3, align 4
  %av_3 = fadd float %ov_3, %sc_3
  store float %av_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
ss_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
sn_3:
  br i1 %b4_ok, label %st_4, label %sn_4
st_4:
  %sc_4 = fmul float %sum4, %scale
  %yo_4 = mul i64 4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sa_4, label %ss_4
sa_4:
  %ov_4 = load float, ptr addrspace(1) %py_4, align 4
  %av_4 = fadd float %ov_4, %sc_4
  store float %av_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
ss_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
sn_4:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_grp_b5_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 Grouped B<=5
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_grp_b5_w32(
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
  %row  = add i32 %row0, %wave
  %M    = mul i32 %G, %M_grp
  %K    = add i32 %K_grp, 0
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id   = udiv i32 %row, %M_grp
  %g64    = zext i32 %g_id to i64
  %G64    = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_s0 = mul i64 %b0_64, %x_row_s
  %x0_off = add i64 %x0_s0, %g_xoff
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_s0 = mul i64 %b1_64, %x_row_s
  %x1_off = add i64 %x1_s0, %g_xoff
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_s0 = mul i64 %b2_64, %x_row_s
  %x2_off = add i64 %x2_s0, %g_xoff
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  %b3_ok = icmp ult i32 3, %B
  %b3_cl = select i1 %b3_ok, i32 3, i32 %B_m1
  %b3_64 = zext i32 %b3_cl to i64
  %x3_s0 = mul i64 %b3_64, %x_row_s
  %x3_off = add i64 %x3_s0, %g_xoff
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_off
  %b4_ok = icmp ult i32 4, %B
  %b4_cl = select i1 %b4_ok, i32 4, i32 %B_m1
  %b4_64 = zext i32 %b4_cl to i64
  %x4_s0 = mul i64 %b4_64, %x_row_s
  %x4_off = add i64 %x4_s0, %g_xoff
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x4_off
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %acc1 = phi float [ 0.000000e+00, %prep ], [ %acc1_f, %bloop ]
  %acc2 = phi float [ 0.000000e+00, %prep ], [ %acc2_f, %bloop ]
  %acc3 = phi float [ 0.000000e+00, %prep ], [ %acc3_f, %bloop ]
  %acc4 = phi float [ 0.000000e+00, %prep ], [ %acc4_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %a_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %acc1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %a_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %a_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %a_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %a_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %a_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %a_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %a_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %a_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %a_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %a_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %a_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %a_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %acc1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %a_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %a_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %acc2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %a_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %a_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %a_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %a_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %a_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %a_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %a_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %a_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %a_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %a_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %a_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %a_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %acc2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %a_2_lo3)
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_lo
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %xlo_3_0 = extractelement <4 x float> %vlo_3, i32 0
  %a_3_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_3_0, float %acc3)
  %xhi_3_0 = extractelement <4 x float> %vhi_3, i32 0
  %a_3_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_3_0, float %a_3_lo0)
  %xlo_3_1 = extractelement <4 x float> %vlo_3, i32 1
  %a_3_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_3_1, float %a_3_hi0)
  %xhi_3_1 = extractelement <4 x float> %vhi_3, i32 1
  %a_3_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_3_1, float %a_3_lo1)
  %xlo_3_2 = extractelement <4 x float> %vlo_3, i32 2
  %a_3_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_3_2, float %a_3_hi1)
  %xhi_3_2 = extractelement <4 x float> %vhi_3, i32 2
  %a_3_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_3_2, float %a_3_lo2)
  %xlo_3_3 = extractelement <4 x float> %vlo_3, i32 3
  %a_3_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_3_3, float %a_3_hi2)
  %xhi_3_3 = extractelement <4 x float> %vhi_3, i32 3
  %acc3_f = call float @llvm.fma.f32(float %whi3, float %xhi_3_3, float %a_3_lo3)
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_lo
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %xlo_4_0 = extractelement <4 x float> %vlo_4, i32 0
  %a_4_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_4_0, float %acc4)
  %xhi_4_0 = extractelement <4 x float> %vhi_4, i32 0
  %a_4_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_4_0, float %a_4_lo0)
  %xlo_4_1 = extractelement <4 x float> %vlo_4, i32 1
  %a_4_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_4_1, float %a_4_hi0)
  %xhi_4_1 = extractelement <4 x float> %vhi_4, i32 1
  %a_4_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_4_1, float %a_4_lo1)
  %xlo_4_2 = extractelement <4 x float> %vlo_4, i32 2
  %a_4_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_4_2, float %a_4_hi1)
  %xhi_4_2 = extractelement <4 x float> %vhi_4, i32 2
  %a_4_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_4_2, float %a_4_lo2)
  %xlo_4_3 = extractelement <4 x float> %vlo_4, i32 3
  %a_4_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_4_3, float %a_4_hi2)
  %xhi_4_3 = extractelement <4 x float> %vhi_4, i32 3
  %acc4_f = call float @llvm.fma.f32(float %whi3, float %xhi_4_3, float %a_4_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %sum1 = call float @w9_wave_sum(float %acc1_f)
  %sum2 = call float @w9_wave_sum(float %acc2_f)
  %sum3 = call float @w9_wave_sum(float %acc3_f)
  %sum4 = call float @w9_wave_sum(float %acc4_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %sc_1 = fmul float %sum1, %scale
  %yo_1 = mul i64 1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %sc_2 = fmul float %sum2, %scale
  %yo_2 = mul i64 2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  br i1 %b3_ok, label %st_3, label %sn_3
st_3:
  %sc_3 = fmul float %sum3, %scale
  %yo_3 = mul i64 3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
sn_3:
  br i1 %b4_ok, label %st_4, label %sn_4
st_4:
  %sc_4 = fmul float %sum4, %scale
  %yo_4 = mul i64 4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
sn_4:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_b7_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 B<=7
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_b7_w32(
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
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_off = mul i64 %b0_64, %K64
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_off = mul i64 %b1_64, %K64
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_off = mul i64 %b2_64, %K64
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  %b3_ok = icmp ult i32 3, %B
  %b3_cl = select i1 %b3_ok, i32 3, i32 %B_m1
  %b3_64 = zext i32 %b3_cl to i64
  %x3_off = mul i64 %b3_64, %K64
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_off
  %b4_ok = icmp ult i32 4, %B
  %b4_cl = select i1 %b4_ok, i32 4, i32 %B_m1
  %b4_64 = zext i32 %b4_cl to i64
  %x4_off = mul i64 %b4_64, %K64
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x4_off
  %b5_ok = icmp ult i32 5, %B
  %b5_cl = select i1 %b5_ok, i32 5, i32 %B_m1
  %b5_64 = zext i32 %b5_cl to i64
  %x5_off = mul i64 %b5_64, %K64
  %x5_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x5_off
  %b6_ok = icmp ult i32 6, %B
  %b6_cl = select i1 %b6_ok, i32 6, i32 %B_m1
  %b6_64 = zext i32 %b6_cl to i64
  %x6_off = mul i64 %b6_64, %K64
  %x6_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x6_off
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %acc1 = phi float [ 0.000000e+00, %prep ], [ %acc1_f, %bloop ]
  %acc2 = phi float [ 0.000000e+00, %prep ], [ %acc2_f, %bloop ]
  %acc3 = phi float [ 0.000000e+00, %prep ], [ %acc3_f, %bloop ]
  %acc4 = phi float [ 0.000000e+00, %prep ], [ %acc4_f, %bloop ]
  %acc5 = phi float [ 0.000000e+00, %prep ], [ %acc5_f, %bloop ]
  %acc6 = phi float [ 0.000000e+00, %prep ], [ %acc6_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %a_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %acc1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %a_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %a_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %a_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %a_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %a_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %a_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %a_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %a_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %a_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %a_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %a_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %a_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %acc1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %a_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %a_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %acc2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %a_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %a_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %a_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %a_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %a_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %a_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %a_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %a_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %a_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %a_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %a_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %a_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %acc2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %a_2_lo3)
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_lo
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %xlo_3_0 = extractelement <4 x float> %vlo_3, i32 0
  %a_3_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_3_0, float %acc3)
  %xhi_3_0 = extractelement <4 x float> %vhi_3, i32 0
  %a_3_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_3_0, float %a_3_lo0)
  %xlo_3_1 = extractelement <4 x float> %vlo_3, i32 1
  %a_3_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_3_1, float %a_3_hi0)
  %xhi_3_1 = extractelement <4 x float> %vhi_3, i32 1
  %a_3_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_3_1, float %a_3_lo1)
  %xlo_3_2 = extractelement <4 x float> %vlo_3, i32 2
  %a_3_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_3_2, float %a_3_hi1)
  %xhi_3_2 = extractelement <4 x float> %vhi_3, i32 2
  %a_3_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_3_2, float %a_3_lo2)
  %xlo_3_3 = extractelement <4 x float> %vlo_3, i32 3
  %a_3_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_3_3, float %a_3_hi2)
  %xhi_3_3 = extractelement <4 x float> %vhi_3, i32 3
  %acc3_f = call float @llvm.fma.f32(float %whi3, float %xhi_3_3, float %a_3_lo3)
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_lo
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %xlo_4_0 = extractelement <4 x float> %vlo_4, i32 0
  %a_4_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_4_0, float %acc4)
  %xhi_4_0 = extractelement <4 x float> %vhi_4, i32 0
  %a_4_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_4_0, float %a_4_lo0)
  %xlo_4_1 = extractelement <4 x float> %vlo_4, i32 1
  %a_4_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_4_1, float %a_4_hi0)
  %xhi_4_1 = extractelement <4 x float> %vhi_4, i32 1
  %a_4_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_4_1, float %a_4_lo1)
  %xlo_4_2 = extractelement <4 x float> %vlo_4, i32 2
  %a_4_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_4_2, float %a_4_hi1)
  %xhi_4_2 = extractelement <4 x float> %vhi_4, i32 2
  %a_4_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_4_2, float %a_4_lo2)
  %xlo_4_3 = extractelement <4 x float> %vlo_4, i32 3
  %a_4_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_4_3, float %a_4_hi2)
  %xhi_4_3 = extractelement <4 x float> %vhi_4, i32 3
  %acc4_f = call float @llvm.fma.f32(float %whi3, float %xhi_4_3, float %a_4_lo3)
  %pxlo_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %idx_lo
  %pxhi_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %idx_hi
  %vlo_5  = load <4 x float>, ptr addrspace(1) %pxlo_5, align 16
  %vhi_5  = load <4 x float>, ptr addrspace(1) %pxhi_5, align 16
  %xlo_5_0 = extractelement <4 x float> %vlo_5, i32 0
  %a_5_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_5_0, float %acc5)
  %xhi_5_0 = extractelement <4 x float> %vhi_5, i32 0
  %a_5_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_5_0, float %a_5_lo0)
  %xlo_5_1 = extractelement <4 x float> %vlo_5, i32 1
  %a_5_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_5_1, float %a_5_hi0)
  %xhi_5_1 = extractelement <4 x float> %vhi_5, i32 1
  %a_5_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_5_1, float %a_5_lo1)
  %xlo_5_2 = extractelement <4 x float> %vlo_5, i32 2
  %a_5_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_5_2, float %a_5_hi1)
  %xhi_5_2 = extractelement <4 x float> %vhi_5, i32 2
  %a_5_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_5_2, float %a_5_lo2)
  %xlo_5_3 = extractelement <4 x float> %vlo_5, i32 3
  %a_5_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_5_3, float %a_5_hi2)
  %xhi_5_3 = extractelement <4 x float> %vhi_5, i32 3
  %acc5_f = call float @llvm.fma.f32(float %whi3, float %xhi_5_3, float %a_5_lo3)
  %pxlo_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %idx_lo
  %pxhi_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %idx_hi
  %vlo_6  = load <4 x float>, ptr addrspace(1) %pxlo_6, align 16
  %vhi_6  = load <4 x float>, ptr addrspace(1) %pxhi_6, align 16
  %xlo_6_0 = extractelement <4 x float> %vlo_6, i32 0
  %a_6_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_6_0, float %acc6)
  %xhi_6_0 = extractelement <4 x float> %vhi_6, i32 0
  %a_6_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_6_0, float %a_6_lo0)
  %xlo_6_1 = extractelement <4 x float> %vlo_6, i32 1
  %a_6_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_6_1, float %a_6_hi0)
  %xhi_6_1 = extractelement <4 x float> %vhi_6, i32 1
  %a_6_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_6_1, float %a_6_lo1)
  %xlo_6_2 = extractelement <4 x float> %vlo_6, i32 2
  %a_6_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_6_2, float %a_6_hi1)
  %xhi_6_2 = extractelement <4 x float> %vhi_6, i32 2
  %a_6_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_6_2, float %a_6_lo2)
  %xlo_6_3 = extractelement <4 x float> %vlo_6, i32 3
  %a_6_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_6_3, float %a_6_hi2)
  %xhi_6_3 = extractelement <4 x float> %vhi_6, i32 3
  %acc6_f = call float @llvm.fma.f32(float %whi3, float %xhi_6_3, float %a_6_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %sum1 = call float @w9_wave_sum(float %acc1_f)
  %sum2 = call float @w9_wave_sum(float %acc2_f)
  %sum3 = call float @w9_wave_sum(float %acc3_f)
  %sum4 = call float @w9_wave_sum(float %acc4_f)
  %sum5 = call float @w9_wave_sum(float %acc5_f)
  %sum6 = call float @w9_wave_sum(float %acc6_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  br i1 %da, label %sa_0, label %ss_0
sa_0:
  %ov_0 = load float, ptr addrspace(1) %py_0, align 4
  %av_0 = fadd float %ov_0, %sc_0
  store float %av_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
ss_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %sc_1 = fmul float %sum1, %scale
  %yo_1 = mul i64 1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sa_1, label %ss_1
sa_1:
  %ov_1 = load float, ptr addrspace(1) %py_1, align 4
  %av_1 = fadd float %ov_1, %sc_1
  store float %av_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
ss_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %sc_2 = fmul float %sum2, %scale
  %yo_2 = mul i64 2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sa_2, label %ss_2
sa_2:
  %ov_2 = load float, ptr addrspace(1) %py_2, align 4
  %av_2 = fadd float %ov_2, %sc_2
  store float %av_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
ss_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  br i1 %b3_ok, label %st_3, label %sn_3
st_3:
  %sc_3 = fmul float %sum3, %scale
  %yo_3 = mul i64 3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sa_3, label %ss_3
sa_3:
  %ov_3 = load float, ptr addrspace(1) %py_3, align 4
  %av_3 = fadd float %ov_3, %sc_3
  store float %av_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
ss_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
sn_3:
  br i1 %b4_ok, label %st_4, label %sn_4
st_4:
  %sc_4 = fmul float %sum4, %scale
  %yo_4 = mul i64 4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sa_4, label %ss_4
sa_4:
  %ov_4 = load float, ptr addrspace(1) %py_4, align 4
  %av_4 = fadd float %ov_4, %sc_4
  store float %av_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
ss_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
sn_4:
  br i1 %b5_ok, label %st_5, label %sn_5
st_5:
  %sc_5 = fmul float %sum5, %scale
  %yo_5 = mul i64 5, %M64
  %yi_5 = add i64 %yo_5, %row64
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %da, label %sa_5, label %ss_5
sa_5:
  %ov_5 = load float, ptr addrspace(1) %py_5, align 4
  %av_5 = fadd float %ov_5, %sc_5
  store float %av_5, ptr addrspace(1) %py_5, align 4
  br label %sn_5
ss_5:
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %sn_5
sn_5:
  br i1 %b6_ok, label %st_6, label %sn_6
st_6:
  %sc_6 = fmul float %sum6, %scale
  %yo_6 = mul i64 6, %M64
  %yi_6 = add i64 %yo_6, %row64
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %da, label %sa_6, label %ss_6
sa_6:
  %ov_6 = load float, ptr addrspace(1) %py_6, align 4
  %av_6 = fadd float %ov_6, %sc_6
  store float %av_6, ptr addrspace(1) %py_6, align 4
  br label %sn_6
ss_6:
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %sn_6
sn_6:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_grp_b7_w32 — JKO_D4 (Q4_A64, 144 B/256) Wave32 Grouped B<=7
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_grp_b7_w32(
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
  %row  = add i32 %row0, %wave
  %M    = mul i32 %G, %M_grp
  %K    = add i32 %K_grp, 0
  %ok   = icmp ult i32 %row, %M
  br i1 %ok, label %prep, label %exit

prep:
  %nb    = lshr i32 %K, 8
  %nb64  = zext i32 %nb to i64
  %K64   = zext i32 %K to i64
  %M64   = zext i32 %M to i64
  %row64 = zext i32 %row to i64
  %g_l   = lshr i32 %lane, 3
  %sub_l = and i32 %lane, 7
  %q_off_l = shl i32 %lane, 2
  %q_off_b = add i32 %q_off_l, 16
  %q_off64 = zext i32 %q_off_b to i64
  %g_x0  = shl i32 %g_l, 6
  %s_x0  = shl i32 %sub_l, 2
  %x_l_lo = add i32 %g_x0, %s_x0
  %x_l_lo64 = zext i32 %x_l_lo to i64
  %dm_off = shl i32 %g_l, 2
  %dm_off64 = zext i32 %dm_off to i64
  %row_b = mul i64 %nb64, 144
  %w_off = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id   = udiv i32 %row, %M_grp
  %g64    = zext i32 %g_id to i64
  %G64    = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %B_m1 = sub i32 %B, 1
  %b0_ok = icmp ult i32 0, %B
  %b0_cl = select i1 %b0_ok, i32 0, i32 %B_m1
  %b0_64 = zext i32 %b0_cl to i64
  %x0_s0 = mul i64 %b0_64, %x_row_s
  %x0_off = add i64 %x0_s0, %g_xoff
  %x0_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x0_off
  %b1_ok = icmp ult i32 1, %B
  %b1_cl = select i1 %b1_ok, i32 1, i32 %B_m1
  %b1_64 = zext i32 %b1_cl to i64
  %x1_s0 = mul i64 %b1_64, %x_row_s
  %x1_off = add i64 %x1_s0, %g_xoff
  %x1_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x1_off
  %b2_ok = icmp ult i32 2, %B
  %b2_cl = select i1 %b2_ok, i32 2, i32 %B_m1
  %b2_64 = zext i32 %b2_cl to i64
  %x2_s0 = mul i64 %b2_64, %x_row_s
  %x2_off = add i64 %x2_s0, %g_xoff
  %x2_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x2_off
  %b3_ok = icmp ult i32 3, %B
  %b3_cl = select i1 %b3_ok, i32 3, i32 %B_m1
  %b3_64 = zext i32 %b3_cl to i64
  %x3_s0 = mul i64 %b3_64, %x_row_s
  %x3_off = add i64 %x3_s0, %g_xoff
  %x3_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x3_off
  %b4_ok = icmp ult i32 4, %B
  %b4_cl = select i1 %b4_ok, i32 4, i32 %B_m1
  %b4_64 = zext i32 %b4_cl to i64
  %x4_s0 = mul i64 %b4_64, %x_row_s
  %x4_off = add i64 %x4_s0, %g_xoff
  %x4_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x4_off
  %b5_ok = icmp ult i32 5, %B
  %b5_cl = select i1 %b5_ok, i32 5, i32 %B_m1
  %b5_64 = zext i32 %b5_cl to i64
  %x5_s0 = mul i64 %b5_64, %x_row_s
  %x5_off = add i64 %x5_s0, %g_xoff
  %x5_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x5_off
  %b6_ok = icmp ult i32 6, %B
  %b6_cl = select i1 %b6_ok, i32 6, i32 %B_m1
  %b6_64 = zext i32 %b6_cl to i64
  %x6_s0 = mul i64 %b6_64, %x_row_s
  %x6_off = add i64 %x6_s0, %g_xoff
  %x6_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x6_off
  br label %bloop

bloop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc0 = phi float [ 0.000000e+00, %prep ], [ %acc0_f, %bloop ]
  %acc1 = phi float [ 0.000000e+00, %prep ], [ %acc1_f, %bloop ]
  %acc2 = phi float [ 0.000000e+00, %prep ], [ %acc2_f, %bloop ]
  %acc3 = phi float [ 0.000000e+00, %prep ], [ %acc3_f, %bloop ]
  %acc4 = phi float [ 0.000000e+00, %prep ], [ %acc4_f, %bloop ]
  %acc5 = phi float [ 0.000000e+00, %prep ], [ %acc5_f, %bloop ]
  %acc6 = phi float [ 0.000000e+00, %prep ], [ %acc6_f, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %pdm  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %dm_off64
  %dm2  = load <2 x half>, ptr addrspace(1) %pdm, align 4
  %dh   = extractelement <2 x half> %dm2, i32 0
  %mh   = extractelement <2 x half> %dm2, i32 1
  %df   = fpext half %dh to float
  %mf   = fpext half %mh to float
  %pq   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %q_off64
  %qw   = load i32, ptr addrspace(1) %pq, align 4
  %kb64 = shl i64 %bi64, 8
  %idx_lo = add i64 %kb64, %x_l_lo64
  %idx_hi = add i64 %idx_lo, 32
  %nlo0 = and i32 %qw, 15
  %shi0 = lshr i32 %qw, 4
  %nhi0 = and i32 %shi0, 15
  %flo0 = uitofp i32 %nlo0 to float
  %fhi0 = uitofp i32 %nhi0 to float
  %wlo0 = call float @llvm.fma.f32(float %flo0, float %df, float %mf)
  %whi0 = call float @llvm.fma.f32(float %fhi0, float %df, float %mf)
  %slo1 = lshr i32 %qw, 8
  %nlo1 = and i32 %slo1, 15
  %shi1 = lshr i32 %qw, 12
  %nhi1 = and i32 %shi1, 15
  %flo1 = uitofp i32 %nlo1 to float
  %fhi1 = uitofp i32 %nhi1 to float
  %wlo1 = call float @llvm.fma.f32(float %flo1, float %df, float %mf)
  %whi1 = call float @llvm.fma.f32(float %fhi1, float %df, float %mf)
  %slo2 = lshr i32 %qw, 16
  %nlo2 = and i32 %slo2, 15
  %shi2 = lshr i32 %qw, 20
  %nhi2 = and i32 %shi2, 15
  %flo2 = uitofp i32 %nlo2 to float
  %fhi2 = uitofp i32 %nhi2 to float
  %wlo2 = call float @llvm.fma.f32(float %flo2, float %df, float %mf)
  %whi2 = call float @llvm.fma.f32(float %fhi2, float %df, float %mf)
  %slo3 = lshr i32 %qw, 24
  %nlo3 = and i32 %slo3, 15
  %shi3 = lshr i32 %qw, 28
  %nhi3 = and i32 %shi3, 15
  %flo3 = uitofp i32 %nlo3 to float
  %fhi3 = uitofp i32 %nhi3 to float
  %wlo3 = call float @llvm.fma.f32(float %flo3, float %df, float %mf)
  %whi3 = call float @llvm.fma.f32(float %fhi3, float %df, float %mf)
  %pxlo_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_lo
  %pxhi_0 = getelementptr inbounds float, ptr addrspace(1) %x0_base, i64 %idx_hi
  %vlo_0  = load <4 x float>, ptr addrspace(1) %pxlo_0, align 16
  %vhi_0  = load <4 x float>, ptr addrspace(1) %pxhi_0, align 16
  %xlo_0_0 = extractelement <4 x float> %vlo_0, i32 0
  %a_0_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_0_0, float %acc0)
  %xhi_0_0 = extractelement <4 x float> %vhi_0, i32 0
  %a_0_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_0_0, float %a_0_lo0)
  %xlo_0_1 = extractelement <4 x float> %vlo_0, i32 1
  %a_0_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_0_1, float %a_0_hi0)
  %xhi_0_1 = extractelement <4 x float> %vhi_0, i32 1
  %a_0_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_0_1, float %a_0_lo1)
  %xlo_0_2 = extractelement <4 x float> %vlo_0, i32 2
  %a_0_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_0_2, float %a_0_hi1)
  %xhi_0_2 = extractelement <4 x float> %vhi_0, i32 2
  %a_0_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_0_2, float %a_0_lo2)
  %xlo_0_3 = extractelement <4 x float> %vlo_0, i32 3
  %a_0_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_0_3, float %a_0_hi2)
  %xhi_0_3 = extractelement <4 x float> %vhi_0, i32 3
  %acc0_f = call float @llvm.fma.f32(float %whi3, float %xhi_0_3, float %a_0_lo3)
  %pxlo_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_lo
  %pxhi_1 = getelementptr inbounds float, ptr addrspace(1) %x1_base, i64 %idx_hi
  %vlo_1  = load <4 x float>, ptr addrspace(1) %pxlo_1, align 16
  %vhi_1  = load <4 x float>, ptr addrspace(1) %pxhi_1, align 16
  %xlo_1_0 = extractelement <4 x float> %vlo_1, i32 0
  %a_1_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_1_0, float %acc1)
  %xhi_1_0 = extractelement <4 x float> %vhi_1, i32 0
  %a_1_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_1_0, float %a_1_lo0)
  %xlo_1_1 = extractelement <4 x float> %vlo_1, i32 1
  %a_1_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_1_1, float %a_1_hi0)
  %xhi_1_1 = extractelement <4 x float> %vhi_1, i32 1
  %a_1_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_1_1, float %a_1_lo1)
  %xlo_1_2 = extractelement <4 x float> %vlo_1, i32 2
  %a_1_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_1_2, float %a_1_hi1)
  %xhi_1_2 = extractelement <4 x float> %vhi_1, i32 2
  %a_1_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_1_2, float %a_1_lo2)
  %xlo_1_3 = extractelement <4 x float> %vlo_1, i32 3
  %a_1_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_1_3, float %a_1_hi2)
  %xhi_1_3 = extractelement <4 x float> %vhi_1, i32 3
  %acc1_f = call float @llvm.fma.f32(float %whi3, float %xhi_1_3, float %a_1_lo3)
  %pxlo_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_lo
  %pxhi_2 = getelementptr inbounds float, ptr addrspace(1) %x2_base, i64 %idx_hi
  %vlo_2  = load <4 x float>, ptr addrspace(1) %pxlo_2, align 16
  %vhi_2  = load <4 x float>, ptr addrspace(1) %pxhi_2, align 16
  %xlo_2_0 = extractelement <4 x float> %vlo_2, i32 0
  %a_2_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_2_0, float %acc2)
  %xhi_2_0 = extractelement <4 x float> %vhi_2, i32 0
  %a_2_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_2_0, float %a_2_lo0)
  %xlo_2_1 = extractelement <4 x float> %vlo_2, i32 1
  %a_2_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_2_1, float %a_2_hi0)
  %xhi_2_1 = extractelement <4 x float> %vhi_2, i32 1
  %a_2_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_2_1, float %a_2_lo1)
  %xlo_2_2 = extractelement <4 x float> %vlo_2, i32 2
  %a_2_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_2_2, float %a_2_hi1)
  %xhi_2_2 = extractelement <4 x float> %vhi_2, i32 2
  %a_2_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_2_2, float %a_2_lo2)
  %xlo_2_3 = extractelement <4 x float> %vlo_2, i32 3
  %a_2_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_2_3, float %a_2_hi2)
  %xhi_2_3 = extractelement <4 x float> %vhi_2, i32 3
  %acc2_f = call float @llvm.fma.f32(float %whi3, float %xhi_2_3, float %a_2_lo3)
  %pxlo_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_lo
  %pxhi_3 = getelementptr inbounds float, ptr addrspace(1) %x3_base, i64 %idx_hi
  %vlo_3  = load <4 x float>, ptr addrspace(1) %pxlo_3, align 16
  %vhi_3  = load <4 x float>, ptr addrspace(1) %pxhi_3, align 16
  %xlo_3_0 = extractelement <4 x float> %vlo_3, i32 0
  %a_3_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_3_0, float %acc3)
  %xhi_3_0 = extractelement <4 x float> %vhi_3, i32 0
  %a_3_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_3_0, float %a_3_lo0)
  %xlo_3_1 = extractelement <4 x float> %vlo_3, i32 1
  %a_3_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_3_1, float %a_3_hi0)
  %xhi_3_1 = extractelement <4 x float> %vhi_3, i32 1
  %a_3_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_3_1, float %a_3_lo1)
  %xlo_3_2 = extractelement <4 x float> %vlo_3, i32 2
  %a_3_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_3_2, float %a_3_hi1)
  %xhi_3_2 = extractelement <4 x float> %vhi_3, i32 2
  %a_3_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_3_2, float %a_3_lo2)
  %xlo_3_3 = extractelement <4 x float> %vlo_3, i32 3
  %a_3_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_3_3, float %a_3_hi2)
  %xhi_3_3 = extractelement <4 x float> %vhi_3, i32 3
  %acc3_f = call float @llvm.fma.f32(float %whi3, float %xhi_3_3, float %a_3_lo3)
  %pxlo_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_lo
  %pxhi_4 = getelementptr inbounds float, ptr addrspace(1) %x4_base, i64 %idx_hi
  %vlo_4  = load <4 x float>, ptr addrspace(1) %pxlo_4, align 16
  %vhi_4  = load <4 x float>, ptr addrspace(1) %pxhi_4, align 16
  %xlo_4_0 = extractelement <4 x float> %vlo_4, i32 0
  %a_4_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_4_0, float %acc4)
  %xhi_4_0 = extractelement <4 x float> %vhi_4, i32 0
  %a_4_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_4_0, float %a_4_lo0)
  %xlo_4_1 = extractelement <4 x float> %vlo_4, i32 1
  %a_4_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_4_1, float %a_4_hi0)
  %xhi_4_1 = extractelement <4 x float> %vhi_4, i32 1
  %a_4_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_4_1, float %a_4_lo1)
  %xlo_4_2 = extractelement <4 x float> %vlo_4, i32 2
  %a_4_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_4_2, float %a_4_hi1)
  %xhi_4_2 = extractelement <4 x float> %vhi_4, i32 2
  %a_4_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_4_2, float %a_4_lo2)
  %xlo_4_3 = extractelement <4 x float> %vlo_4, i32 3
  %a_4_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_4_3, float %a_4_hi2)
  %xhi_4_3 = extractelement <4 x float> %vhi_4, i32 3
  %acc4_f = call float @llvm.fma.f32(float %whi3, float %xhi_4_3, float %a_4_lo3)
  %pxlo_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %idx_lo
  %pxhi_5 = getelementptr inbounds float, ptr addrspace(1) %x5_base, i64 %idx_hi
  %vlo_5  = load <4 x float>, ptr addrspace(1) %pxlo_5, align 16
  %vhi_5  = load <4 x float>, ptr addrspace(1) %pxhi_5, align 16
  %xlo_5_0 = extractelement <4 x float> %vlo_5, i32 0
  %a_5_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_5_0, float %acc5)
  %xhi_5_0 = extractelement <4 x float> %vhi_5, i32 0
  %a_5_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_5_0, float %a_5_lo0)
  %xlo_5_1 = extractelement <4 x float> %vlo_5, i32 1
  %a_5_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_5_1, float %a_5_hi0)
  %xhi_5_1 = extractelement <4 x float> %vhi_5, i32 1
  %a_5_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_5_1, float %a_5_lo1)
  %xlo_5_2 = extractelement <4 x float> %vlo_5, i32 2
  %a_5_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_5_2, float %a_5_hi1)
  %xhi_5_2 = extractelement <4 x float> %vhi_5, i32 2
  %a_5_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_5_2, float %a_5_lo2)
  %xlo_5_3 = extractelement <4 x float> %vlo_5, i32 3
  %a_5_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_5_3, float %a_5_hi2)
  %xhi_5_3 = extractelement <4 x float> %vhi_5, i32 3
  %acc5_f = call float @llvm.fma.f32(float %whi3, float %xhi_5_3, float %a_5_lo3)
  %pxlo_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %idx_lo
  %pxhi_6 = getelementptr inbounds float, ptr addrspace(1) %x6_base, i64 %idx_hi
  %vlo_6  = load <4 x float>, ptr addrspace(1) %pxlo_6, align 16
  %vhi_6  = load <4 x float>, ptr addrspace(1) %pxhi_6, align 16
  %xlo_6_0 = extractelement <4 x float> %vlo_6, i32 0
  %a_6_lo0 = call float @llvm.fma.f32(float %wlo0, float %xlo_6_0, float %acc6)
  %xhi_6_0 = extractelement <4 x float> %vhi_6, i32 0
  %a_6_hi0 = call float @llvm.fma.f32(float %whi0, float %xhi_6_0, float %a_6_lo0)
  %xlo_6_1 = extractelement <4 x float> %vlo_6, i32 1
  %a_6_lo1 = call float @llvm.fma.f32(float %wlo1, float %xlo_6_1, float %a_6_hi0)
  %xhi_6_1 = extractelement <4 x float> %vhi_6, i32 1
  %a_6_hi1 = call float @llvm.fma.f32(float %whi1, float %xhi_6_1, float %a_6_lo1)
  %xlo_6_2 = extractelement <4 x float> %vlo_6, i32 2
  %a_6_lo2 = call float @llvm.fma.f32(float %wlo2, float %xlo_6_2, float %a_6_hi1)
  %xhi_6_2 = extractelement <4 x float> %vhi_6, i32 2
  %a_6_hi2 = call float @llvm.fma.f32(float %whi2, float %xhi_6_2, float %a_6_lo2)
  %xlo_6_3 = extractelement <4 x float> %vlo_6, i32 3
  %a_6_lo3 = call float @llvm.fma.f32(float %wlo3, float %xlo_6_3, float %a_6_hi2)
  %xhi_6_3 = extractelement <4 x float> %vhi_6, i32 3
  %acc6_f = call float @llvm.fma.f32(float %whi3, float %xhi_6_3, float %a_6_lo3)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %reduce

reduce:
  %sum0 = call float @w9_wave_sum(float %acc0_f)
  %sum1 = call float @w9_wave_sum(float %acc1_f)
  %sum2 = call float @w9_wave_sum(float %acc2_f)
  %sum3 = call float @w9_wave_sum(float %acc3_f)
  %sum4 = call float @w9_wave_sum(float %acc4_f)
  %sum5 = call float @w9_wave_sum(float %acc5_f)
  %sum6 = call float @w9_wave_sum(float %acc6_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %b0_ok, label %st_0, label %sn_0
st_0:
  %sc_0 = fmul float %sum0, %scale
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  br i1 %b1_ok, label %st_1, label %sn_1
st_1:
  %sc_1 = fmul float %sum1, %scale
  %yo_1 = mul i64 1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  br i1 %b2_ok, label %st_2, label %sn_2
st_2:
  %sc_2 = fmul float %sum2, %scale
  %yo_2 = mul i64 2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  br i1 %b3_ok, label %st_3, label %sn_3
st_3:
  %sc_3 = fmul float %sum3, %scale
  %yo_3 = mul i64 3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
sn_3:
  br i1 %b4_ok, label %st_4, label %sn_4
st_4:
  %sc_4 = fmul float %sum4, %scale
  %yo_4 = mul i64 4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
sn_4:
  br i1 %b5_ok, label %st_5, label %sn_5
st_5:
  %sc_5 = fmul float %sum5, %scale
  %yo_5 = mul i64 5, %M64
  %yi_5 = add i64 %yo_5, %row64
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %sn_5
sn_5:
  br i1 %b6_ok, label %st_6, label %sn_6
st_6:
  %sc_6 = fmul float %sum6, %scale
  %yo_6 = mul i64 6, %M64
  %yi_6 = add i64 %yo_6, %row64
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %sn_6
sn_6:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_wmma16_w32 — JKO_D4 (Q4_A64) FP32-Input WMMA16 GEMM (B<=16)
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_wmma16_w32(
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
  %b_64    = zext i32 %b_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 144
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %x_off   = mul i64 %b_64, %K64
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %acc_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %dm   = load <8 x half>, ptr addrspace(1) %blk, align 16
  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %dh0 = extractelement <8 x half> %dm, i32 0
  %mh0 = extractelement <8 x half> %dm, i32 1
  %pq0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pq0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %qv0_0 = load <4 x i32>, ptr addrspace(1) %pq0_0, align 16
  %qv0_1 = load <4 x i32>, ptr addrspace(1) %pq0_1, align 16
  %wb_g0_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_0, half %dh0, half %mh0)
  %px_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 0
  %xa_g0_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_0)
  %acc_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc)
  %wb_g0_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_1, half %dh0, half %mh0)
  %px_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 16
  %xa_g0_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_1)
  %acc_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc_g0_0)
  %wb_g0_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_0, half %dh0, half %mh0)
  %px_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 32
  %xa_g0_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_2)
  %acc_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc_g0_1)
  %wb_g0_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_1, half %dh0, half %mh0)
  %px_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 48
  %xa_g0_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_3)
  %acc_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc_g0_2)
  %dh1 = extractelement <8 x half> %dm, i32 2
  %mh1 = extractelement <8 x half> %dm, i32 3
  %pq1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pq1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 64
  %qv1_0 = load <4 x i32>, ptr addrspace(1) %pq1_0, align 16
  %qv1_1 = load <4 x i32>, ptr addrspace(1) %pq1_1, align 16
  %wb_g1_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_0, half %dh1, half %mh1)
  %px_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 64
  %xa_g1_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_0)
  %acc_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc_g0_3)
  %wb_g1_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_1, half %dh1, half %mh1)
  %px_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 80
  %xa_g1_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_1)
  %acc_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc_g1_0)
  %wb_g1_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_0, half %dh1, half %mh1)
  %px_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 96
  %xa_g1_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_2)
  %acc_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc_g1_1)
  %wb_g1_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_1, half %dh1, half %mh1)
  %px_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 112
  %xa_g1_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_3)
  %acc_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc_g1_2)
  %dh2 = extractelement <8 x half> %dm, i32 4
  %mh2 = extractelement <8 x half> %dm, i32 5
  %pq2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pq2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %qv2_0 = load <4 x i32>, ptr addrspace(1) %pq2_0, align 16
  %qv2_1 = load <4 x i32>, ptr addrspace(1) %pq2_1, align 16
  %wb_g2_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_0, half %dh2, half %mh2)
  %px_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 128
  %xa_g2_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_0)
  %acc_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc_g1_3)
  %wb_g2_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_1, half %dh2, half %mh2)
  %px_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 144
  %xa_g2_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_1)
  %acc_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc_g2_0)
  %wb_g2_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_0, half %dh2, half %mh2)
  %px_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 160
  %xa_g2_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_2)
  %acc_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc_g2_1)
  %wb_g2_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_1, half %dh2, half %mh2)
  %px_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 176
  %xa_g2_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_3)
  %acc_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc_g2_2)
  %dh3 = extractelement <8 x half> %dm, i32 6
  %mh3 = extractelement <8 x half> %dm, i32 7
  %pq3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pq3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %qv3_0 = load <4 x i32>, ptr addrspace(1) %pq3_0, align 16
  %qv3_1 = load <4 x i32>, ptr addrspace(1) %pq3_1, align 16
  %wb_g3_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_0, half %dh3, half %mh3)
  %px_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 192
  %xa_g3_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_0)
  %acc_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc_g2_3)
  %wb_g3_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_1, half %dh3, half %mh3)
  %px_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 208
  %xa_g3_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_1)
  %acc_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc_g3_0)
  %wb_g3_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_0, half %dh3, half %mh3)
  %px_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 224
  %xa_g3_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_2)
  %acc_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc_g3_1)
  %wb_g3_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_1, half %dh3, half %mh3)
  %px_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 240
  %xa_g3_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_3)
  %acc_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit
do_store:
  %da = icmp ne i32 %add_flag, 0
  %bb_0  = add i32 0, %half
  %bok_0 = icmp ult i32 %bb_0, %B
  br i1 %bok_0, label %st_0, label %sn_0
st_0:
  %v_0   = extractelement <8 x float> %acc_g3_3, i32 0
  %sc_0  = fmul float %v_0, %scale
  %b64_0 = zext i32 %bb_0 to i64
  %yo_0  = mul i64 %b64_0, %M64
  %yi_0  = add i64 %yo_0, %row64
  %py_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %da, label %sa_0, label %ss_0
sa_0:
  %ov_0 = load float, ptr addrspace(1) %py_0, align 4
  %av_0 = fadd float %ov_0, %sc_0
  store float %av_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
ss_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  %bb_1  = add i32 2, %half
  %bok_1 = icmp ult i32 %bb_1, %B
  br i1 %bok_1, label %st_1, label %sn_1
st_1:
  %v_1   = extractelement <8 x float> %acc_g3_3, i32 1
  %sc_1  = fmul float %v_1, %scale
  %b64_1 = zext i32 %bb_1 to i64
  %yo_1  = mul i64 %b64_1, %M64
  %yi_1  = add i64 %yo_1, %row64
  %py_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sa_1, label %ss_1
sa_1:
  %ov_1 = load float, ptr addrspace(1) %py_1, align 4
  %av_1 = fadd float %ov_1, %sc_1
  store float %av_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
ss_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  %bb_2  = add i32 4, %half
  %bok_2 = icmp ult i32 %bb_2, %B
  br i1 %bok_2, label %st_2, label %sn_2
st_2:
  %v_2   = extractelement <8 x float> %acc_g3_3, i32 2
  %sc_2  = fmul float %v_2, %scale
  %b64_2 = zext i32 %bb_2 to i64
  %yo_2  = mul i64 %b64_2, %M64
  %yi_2  = add i64 %yo_2, %row64
  %py_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sa_2, label %ss_2
sa_2:
  %ov_2 = load float, ptr addrspace(1) %py_2, align 4
  %av_2 = fadd float %ov_2, %sc_2
  store float %av_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
ss_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  %bb_3  = add i32 6, %half
  %bok_3 = icmp ult i32 %bb_3, %B
  br i1 %bok_3, label %st_3, label %sn_3
st_3:
  %v_3   = extractelement <8 x float> %acc_g3_3, i32 3
  %sc_3  = fmul float %v_3, %scale
  %b64_3 = zext i32 %bb_3 to i64
  %yo_3  = mul i64 %b64_3, %M64
  %yi_3  = add i64 %yo_3, %row64
  %py_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sa_3, label %ss_3
sa_3:
  %ov_3 = load float, ptr addrspace(1) %py_3, align 4
  %av_3 = fadd float %ov_3, %sc_3
  store float %av_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
ss_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
sn_3:
  %bb_4  = add i32 8, %half
  %bok_4 = icmp ult i32 %bb_4, %B
  br i1 %bok_4, label %st_4, label %sn_4
st_4:
  %v_4   = extractelement <8 x float> %acc_g3_3, i32 4
  %sc_4  = fmul float %v_4, %scale
  %b64_4 = zext i32 %bb_4 to i64
  %yo_4  = mul i64 %b64_4, %M64
  %yi_4  = add i64 %yo_4, %row64
  %py_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sa_4, label %ss_4
sa_4:
  %ov_4 = load float, ptr addrspace(1) %py_4, align 4
  %av_4 = fadd float %ov_4, %sc_4
  store float %av_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
ss_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
sn_4:
  %bb_5  = add i32 10, %half
  %bok_5 = icmp ult i32 %bb_5, %B
  br i1 %bok_5, label %st_5, label %sn_5
st_5:
  %v_5   = extractelement <8 x float> %acc_g3_3, i32 5
  %sc_5  = fmul float %v_5, %scale
  %b64_5 = zext i32 %bb_5 to i64
  %yo_5  = mul i64 %b64_5, %M64
  %yi_5  = add i64 %yo_5, %row64
  %py_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %da, label %sa_5, label %ss_5
sa_5:
  %ov_5 = load float, ptr addrspace(1) %py_5, align 4
  %av_5 = fadd float %ov_5, %sc_5
  store float %av_5, ptr addrspace(1) %py_5, align 4
  br label %sn_5
ss_5:
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %sn_5
sn_5:
  %bb_6  = add i32 12, %half
  %bok_6 = icmp ult i32 %bb_6, %B
  br i1 %bok_6, label %st_6, label %sn_6
st_6:
  %v_6   = extractelement <8 x float> %acc_g3_3, i32 6
  %sc_6  = fmul float %v_6, %scale
  %b64_6 = zext i32 %bb_6 to i64
  %yo_6  = mul i64 %b64_6, %M64
  %yi_6  = add i64 %yo_6, %row64
  %py_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %da, label %sa_6, label %ss_6
sa_6:
  %ov_6 = load float, ptr addrspace(1) %py_6, align 4
  %av_6 = fadd float %ov_6, %sc_6
  store float %av_6, ptr addrspace(1) %py_6, align 4
  br label %sn_6
ss_6:
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %sn_6
sn_6:
  %bb_7  = add i32 14, %half
  %bok_7 = icmp ult i32 %bb_7, %B
  br i1 %bok_7, label %st_7, label %sn_7
st_7:
  %v_7   = extractelement <8 x float> %acc_g3_3, i32 7
  %sc_7  = fmul float %v_7, %scale
  %b64_7 = zext i32 %bb_7 to i64
  %yo_7  = mul i64 %b64_7, %M64
  %yi_7  = add i64 %yo_7, %row64
  %py_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %da, label %sa_7, label %ss_7
sa_7:
  %ov_7 = load float, ptr addrspace(1) %py_7, align 4
  %av_7 = fadd float %ov_7, %sc_7
  store float %av_7, ptr addrspace(1) %py_7, align 4
  br label %sn_7
ss_7:
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %sn_7
sn_7:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_grp_wmma16_w32 — JKO_D4 (Q4_A64) FP32-Input WMMA16 GEMM (B<=16)
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_grp_wmma16_w32(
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
  %M    = mul i32 %G, %M_grp
  %K    = add i32 %K_grp, 0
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
  %b_64    = zext i32 %b_cl to i64
  %nb      = lshr i32 %K, 8
  %nb64    = zext i32 %nb to i64
  %K64     = zext i32 %K to i64
  %M64     = zext i32 %M to i64
  %row64   = zext i32 %row to i64
  %row_b   = mul i64 %nb64, 144
  %w_off   = mul i64 %row64, %row_b
  %w_base  = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %g_id    = udiv i32 %row, %M_grp
  %g64     = zext i32 %g_id to i64
  %G64     = zext i32 %G to i64
  %x_row_s = mul i64 %G64, %K64
  %g_xoff  = mul i64 %g64, %K64
  %x_b0    = mul i64 %b_64, %x_row_s
  %x_off   = add i64 %x_b0, %g_xoff
  %x_base  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off
  br label %bloop

bloop:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %bloop ]
  %acc = phi <8 x float> [ zeroinitializer, %prep ], [ %acc_g3_3, %bloop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %dm   = load <8 x half>, ptr addrspace(1) %blk, align 16
  %kb64 = shl i64 %bi64, 8
  %px_blk = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %kb64
  %dh0 = extractelement <8 x half> %dm, i32 0
  %mh0 = extractelement <8 x half> %dm, i32 1
  %pq0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pq0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %qv0_0 = load <4 x i32>, ptr addrspace(1) %pq0_0, align 16
  %qv0_1 = load <4 x i32>, ptr addrspace(1) %pq0_1, align 16
  %wb_g0_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_0, half %dh0, half %mh0)
  %px_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 0
  %xa_g0_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_0)
  %acc_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc)
  %wb_g0_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_1, half %dh0, half %mh0)
  %px_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 16
  %xa_g0_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_1)
  %acc_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc_g0_0)
  %wb_g0_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_0, half %dh0, half %mh0)
  %px_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 32
  %xa_g0_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_2)
  %acc_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc_g0_1)
  %wb_g0_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_1, half %dh0, half %mh0)
  %px_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 48
  %xa_g0_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g0_3)
  %acc_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc_g0_2)
  %dh1 = extractelement <8 x half> %dm, i32 2
  %mh1 = extractelement <8 x half> %dm, i32 3
  %pq1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pq1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 64
  %qv1_0 = load <4 x i32>, ptr addrspace(1) %pq1_0, align 16
  %qv1_1 = load <4 x i32>, ptr addrspace(1) %pq1_1, align 16
  %wb_g1_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_0, half %dh1, half %mh1)
  %px_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 64
  %xa_g1_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_0)
  %acc_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc_g0_3)
  %wb_g1_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_1, half %dh1, half %mh1)
  %px_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 80
  %xa_g1_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_1)
  %acc_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc_g1_0)
  %wb_g1_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_0, half %dh1, half %mh1)
  %px_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 96
  %xa_g1_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_2)
  %acc_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc_g1_1)
  %wb_g1_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_1, half %dh1, half %mh1)
  %px_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 112
  %xa_g1_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g1_3)
  %acc_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc_g1_2)
  %dh2 = extractelement <8 x half> %dm, i32 4
  %mh2 = extractelement <8 x half> %dm, i32 5
  %pq2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pq2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %qv2_0 = load <4 x i32>, ptr addrspace(1) %pq2_0, align 16
  %qv2_1 = load <4 x i32>, ptr addrspace(1) %pq2_1, align 16
  %wb_g2_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_0, half %dh2, half %mh2)
  %px_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 128
  %xa_g2_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_0)
  %acc_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc_g1_3)
  %wb_g2_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_1, half %dh2, half %mh2)
  %px_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 144
  %xa_g2_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_1)
  %acc_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc_g2_0)
  %wb_g2_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_0, half %dh2, half %mh2)
  %px_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 160
  %xa_g2_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_2)
  %acc_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc_g2_1)
  %wb_g2_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_1, half %dh2, half %mh2)
  %px_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 176
  %xa_g2_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g2_3)
  %acc_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc_g2_2)
  %dh3 = extractelement <8 x half> %dm, i32 6
  %mh3 = extractelement <8 x half> %dm, i32 7
  %pq3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pq3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %qv3_0 = load <4 x i32>, ptr addrspace(1) %pq3_0, align 16
  %qv3_1 = load <4 x i32>, ptr addrspace(1) %pq3_1, align 16
  %wb_g3_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_0, half %dh3, half %mh3)
  %px_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 192
  %xa_g3_0 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_0)
  %acc_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc_g2_3)
  %wb_g3_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_1, half %dh3, half %mh3)
  %px_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 208
  %xa_g3_1 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_1)
  %acc_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc_g3_0)
  %wb_g3_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_0, half %dh3, half %mh3)
  %px_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 224
  %xa_g3_2 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_2)
  %acc_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc_g3_1)
  %wb_g3_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_1, half %dh3, half %mh3)
  %px_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px_blk, i64 240
  %xa_g3_3 = call <16 x half> @w9_load16_f32_to_f16(ptr addrspace(1) %px_g3_3)
  %acc_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc_g3_2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %bloop, label %epilogue

epilogue:
  br i1 %row_ok, label %do_store, label %exit
do_store:
  %bb_0  = add i32 0, %half
  %bok_0 = icmp ult i32 %bb_0, %B
  br i1 %bok_0, label %st_0, label %sn_0
st_0:
  %v_0   = extractelement <8 x float> %acc_g3_3, i32 0
  %sc_0  = fmul float %v_0, %scale
  %b64_0 = zext i32 %bb_0 to i64
  %yo_0  = mul i64 %b64_0, %M64
  %yi_0  = add i64 %yo_0, %row64
  %py_0  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  store float %sc_0, ptr addrspace(1) %py_0, align 4
  br label %sn_0
sn_0:
  %bb_1  = add i32 2, %half
  %bok_1 = icmp ult i32 %bb_1, %B
  br i1 %bok_1, label %st_1, label %sn_1
st_1:
  %v_1   = extractelement <8 x float> %acc_g3_3, i32 1
  %sc_1  = fmul float %v_1, %scale
  %b64_1 = zext i32 %bb_1 to i64
  %yo_1  = mul i64 %b64_1, %M64
  %yi_1  = add i64 %yo_1, %row64
  %py_1  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  store float %sc_1, ptr addrspace(1) %py_1, align 4
  br label %sn_1
sn_1:
  %bb_2  = add i32 4, %half
  %bok_2 = icmp ult i32 %bb_2, %B
  br i1 %bok_2, label %st_2, label %sn_2
st_2:
  %v_2   = extractelement <8 x float> %acc_g3_3, i32 2
  %sc_2  = fmul float %v_2, %scale
  %b64_2 = zext i32 %bb_2 to i64
  %yo_2  = mul i64 %b64_2, %M64
  %yi_2  = add i64 %yo_2, %row64
  %py_2  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  store float %sc_2, ptr addrspace(1) %py_2, align 4
  br label %sn_2
sn_2:
  %bb_3  = add i32 6, %half
  %bok_3 = icmp ult i32 %bb_3, %B
  br i1 %bok_3, label %st_3, label %sn_3
st_3:
  %v_3   = extractelement <8 x float> %acc_g3_3, i32 3
  %sc_3  = fmul float %v_3, %scale
  %b64_3 = zext i32 %bb_3 to i64
  %yo_3  = mul i64 %b64_3, %M64
  %yi_3  = add i64 %yo_3, %row64
  %py_3  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  store float %sc_3, ptr addrspace(1) %py_3, align 4
  br label %sn_3
sn_3:
  %bb_4  = add i32 8, %half
  %bok_4 = icmp ult i32 %bb_4, %B
  br i1 %bok_4, label %st_4, label %sn_4
st_4:
  %v_4   = extractelement <8 x float> %acc_g3_3, i32 4
  %sc_4  = fmul float %v_4, %scale
  %b64_4 = zext i32 %bb_4 to i64
  %yo_4  = mul i64 %b64_4, %M64
  %yi_4  = add i64 %yo_4, %row64
  %py_4  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  store float %sc_4, ptr addrspace(1) %py_4, align 4
  br label %sn_4
sn_4:
  %bb_5  = add i32 10, %half
  %bok_5 = icmp ult i32 %bb_5, %B
  br i1 %bok_5, label %st_5, label %sn_5
st_5:
  %v_5   = extractelement <8 x float> %acc_g3_3, i32 5
  %sc_5  = fmul float %v_5, %scale
  %b64_5 = zext i32 %bb_5 to i64
  %yo_5  = mul i64 %b64_5, %M64
  %yi_5  = add i64 %yo_5, %row64
  %py_5  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  store float %sc_5, ptr addrspace(1) %py_5, align 4
  br label %sn_5
sn_5:
  %bb_6  = add i32 12, %half
  %bok_6 = icmp ult i32 %bb_6, %B
  br i1 %bok_6, label %st_6, label %sn_6
st_6:
  %v_6   = extractelement <8 x float> %acc_g3_3, i32 6
  %sc_6  = fmul float %v_6, %scale
  %b64_6 = zext i32 %bb_6 to i64
  %yo_6  = mul i64 %b64_6, %M64
  %yi_6  = add i64 %yo_6, %row64
  %py_6  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  store float %sc_6, ptr addrspace(1) %py_6, align 4
  br label %sn_6
sn_6:
  %bb_7  = add i32 14, %half
  %bok_7 = icmp ult i32 %bb_7, %B
  br i1 %bok_7, label %st_7, label %sn_7
st_7:
  %v_7   = extractelement <8 x float> %acc_g3_3, i32 7
  %sc_7  = fmul float %v_7, %scale
  %b64_7 = zext i32 %bb_7 to i64
  %yo_7  = mul i64 %b64_7, %M64
  %yi_7  = add i64 %yo_7, %row64
  %py_7  = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %sn_7
sn_7:
  br label %exit
exit:
  ret void
}

; ----------------------------------------------------------------------------
; ds41_gemm_d4_wmma64_f16_w32 — L2-Swizzled FP16-Input JKO_D4 (Q4_A64) WMMA64 GEMM
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_wmma64_f16_w32(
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
  %row_b   = mul i64 %nb64, 144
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
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %dm   = load <8 x half>, ptr addrspace(1) %blk, align 16
  %kb64 = shl i64 %bi64, 8
  %px0_blk = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64
  %px2_blk = getelementptr inbounds half, ptr addrspace(1) %x2_base, i64 %kb64
  %px3_blk = getelementptr inbounds half, ptr addrspace(1) %x3_base, i64 %kb64
  %dh0 = extractelement <8 x half> %dm, i32 0
  %mh0 = extractelement <8 x half> %dm, i32 1
  %pq0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pq0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %qv0_0 = load <4 x i32>, ptr addrspace(1) %pq0_0, align 16
  %qv0_1 = load <4 x i32>, ptr addrspace(1) %pq0_1, align 16
  %wb_g0_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_0, half %dh0, half %mh0)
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
  %wb_g0_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_1, half %dh0, half %mh0)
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
  %wb_g0_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_0, half %dh0, half %mh0)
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
  %wb_g0_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_1, half %dh0, half %mh0)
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
  %dh1 = extractelement <8 x half> %dm, i32 2
  %mh1 = extractelement <8 x half> %dm, i32 3
  %pq1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pq1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 64
  %qv1_0 = load <4 x i32>, ptr addrspace(1) %pq1_0, align 16
  %qv1_1 = load <4 x i32>, ptr addrspace(1) %pq1_1, align 16
  %wb_g1_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_0, half %dh1, half %mh1)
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
  %wb_g1_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_1, half %dh1, half %mh1)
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
  %wb_g1_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_0, half %dh1, half %mh1)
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
  %wb_g1_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_1, half %dh1, half %mh1)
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
  %dh2 = extractelement <8 x half> %dm, i32 4
  %mh2 = extractelement <8 x half> %dm, i32 5
  %pq2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pq2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %qv2_0 = load <4 x i32>, ptr addrspace(1) %pq2_0, align 16
  %qv2_1 = load <4 x i32>, ptr addrspace(1) %pq2_1, align 16
  %wb_g2_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_0, half %dh2, half %mh2)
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
  %wb_g2_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_1, half %dh2, half %mh2)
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
  %wb_g2_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_0, half %dh2, half %mh2)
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
  %wb_g2_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_1, half %dh2, half %mh2)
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
  %dh3 = extractelement <8 x half> %dm, i32 6
  %mh3 = extractelement <8 x half> %dm, i32 7
  %pq3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pq3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %qv3_0 = load <4 x i32>, ptr addrspace(1) %pq3_0, align 16
  %qv3_1 = load <4 x i32>, ptr addrspace(1) %pq3_1, align 16
  %wb_g3_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_0, half %dh3, half %mh3)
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
  %wb_g3_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_1, half %dh3, half %mh3)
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
  %wb_g3_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_0, half %dh3, half %mh3)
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
  %wb_g3_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_1, half %dh3, half %mh3)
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

; ----------------------------------------------------------------------------
; ds41_gemm_d4_grp_wmma64_f16_w32 — L2-Swizzled FP16-Input JKO_D4 (Q4_A64) WMMA64 GEMM
; ----------------------------------------------------------------------------
define amdgpu_kernel void @ds41_gemm_d4_grp_wmma64_f16_w32(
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
  %row_b   = mul i64 %nb64, 144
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
  %boff = mul i64 %bi64, 144
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %dm   = load <8 x half>, ptr addrspace(1) %blk, align 16
  %kb64 = shl i64 %bi64, 8
  %px0_blk = getelementptr inbounds half, ptr addrspace(1) %x0_base, i64 %kb64
  %px1_blk = getelementptr inbounds half, ptr addrspace(1) %x1_base, i64 %kb64
  %px2_blk = getelementptr inbounds half, ptr addrspace(1) %x2_base, i64 %kb64
  %px3_blk = getelementptr inbounds half, ptr addrspace(1) %x3_base, i64 %kb64
  %dh0 = extractelement <8 x half> %dm, i32 0
  %mh0 = extractelement <8 x half> %dm, i32 1
  %pq0_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 16
  %pq0_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 32
  %qv0_0 = load <4 x i32>, ptr addrspace(1) %pq0_0, align 16
  %qv0_1 = load <4 x i32>, ptr addrspace(1) %pq0_1, align 16
  %wb_g0_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_0, half %dh0, half %mh0)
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
  %wb_g0_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv0_1, half %dh0, half %mh0)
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
  %wb_g0_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_0, half %dh0, half %mh0)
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
  %wb_g0_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv0_1, half %dh0, half %mh0)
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
  %dh1 = extractelement <8 x half> %dm, i32 2
  %mh1 = extractelement <8 x half> %dm, i32 3
  %pq1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 48
  %pq1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 64
  %qv1_0 = load <4 x i32>, ptr addrspace(1) %pq1_0, align 16
  %qv1_1 = load <4 x i32>, ptr addrspace(1) %pq1_1, align 16
  %wb_g1_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_0, half %dh1, half %mh1)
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
  %wb_g1_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv1_1, half %dh1, half %mh1)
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
  %wb_g1_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_0, half %dh1, half %mh1)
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
  %wb_g1_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv1_1, half %dh1, half %mh1)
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
  %dh2 = extractelement <8 x half> %dm, i32 4
  %mh2 = extractelement <8 x half> %dm, i32 5
  %pq2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pq2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %qv2_0 = load <4 x i32>, ptr addrspace(1) %pq2_0, align 16
  %qv2_1 = load <4 x i32>, ptr addrspace(1) %pq2_1, align 16
  %wb_g2_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_0, half %dh2, half %mh2)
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
  %wb_g2_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv2_1, half %dh2, half %mh2)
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
  %wb_g2_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_0, half %dh2, half %mh2)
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
  %wb_g2_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv2_1, half %dh2, half %mh2)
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
  %dh3 = extractelement <8 x half> %dm, i32 6
  %mh3 = extractelement <8 x half> %dm, i32 7
  %pq3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pq3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %qv3_0 = load <4 x i32>, ptr addrspace(1) %pq3_0, align 16
  %qv3_1 = load <4 x i32>, ptr addrspace(1) %pq3_1, align 16
  %wb_g3_0 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_0, half %dh3, half %mh3)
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
  %wb_g3_1 = call <16 x half> @w9_dequant16_d4_lo(<4 x i32> %qv3_1, half %dh3, half %mh3)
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
  %wb_g3_2 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_0, half %dh3, half %mh3)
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
  %wb_g3_3 = call <16 x half> @w9_dequant16_d4_hi(<4 x i32> %qv3_1, half %dh3, half %mh3)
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
