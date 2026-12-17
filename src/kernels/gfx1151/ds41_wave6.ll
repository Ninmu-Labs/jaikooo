; jaikooo-braid — Wave 6 Vectorized Q2_K + Zero-LDS WMMA32 Q5_K + WMMA16 IQ* Kernels
; Ninmu Labs (London, UK) — MIT License

; Shared LDS for batched ds41_hc_mixes_proj_b5_w32 (8 waves x 5 batches x 2 = 80 floats = 320 B)
@w6_lds_hc = internal addrspace(3) global [80 x float] undef, align 16

; Helper: scale <8 x half> by FP32 scale (+ optional FP32 add) in full FP32 then fptrunc -> <8 x half>
define internal <8 x half> @w6_scale8_f16(<8 x half> %gh, float %sc, float %bias) alwaysinline {
  %f0 = fpext <8 x half> %gh to <8 x float>
  %sv0 = insertelement <8 x float> undef, float %sc, i32 0
  %sv  = shufflevector <8 x float> %sv0, <8 x float> undef, <8 x i32> zeroinitializer
  %bv0 = insertelement <8 x float> undef, float %bias, i32 0
  %bv  = shufflevector <8 x float> %bv0, <8 x float> undef, <8 x i32> zeroinitializer
  %m   = call <8 x float> @llvm.fma.v8f32(<8 x float> %f0, <8 x float> %sv, <8 x float> %bv)
  %h   = fptrunc <8 x float> %m to <8 x half>
  ret <8 x half> %h
}

declare <8 x float> @llvm.fma.v8f32(<8 x float>, <8 x float>, <8 x float>) #1


; ============================================================================
; ds41_gemv_q2k_w32 — Vectorized 8x4 Q2_K B=1 GEMV (2x unrolled, 4x less scale VALU!)
; ============================================================================
define amdgpu_kernel void @ds41_gemv_q2k_w32(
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
  %nb     = lshr i32 %K, 8
  %nb64   = zext i32 %nb to i64
  %row64  = zext i32 %row to i64
  %row_b  = mul i64 %nb64, 84
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %j_idx   = lshr i32 %lane, 3
  %p_idx   = and i32 %lane, 7
  %hid     = lshr i32 %p_idx, 2
  %bit_sh  = shl i32 %j_idx, 1
  %j2      = shl i32 %j_idx, 1
  %sc0_off = add i32 %j2, %hid
  %sc1_off = add i32 %sc0_off, 8
  %sc0_off64 = zext i32 %sc0_off to i64
  %sc1_off64 = zext i32 %sc1_off to i64
  %p4      = shl i32 %p_idx, 2
  %qs0_off = add i32 16, %p4
  %qs1_off = add i32 48, %p4
  %qs0_off64 = zext i32 %qs0_off to i64
  %qs1_off64 = zext i32 %qs1_off to i64
  %j32     = shl i32 %j_idx, 5
  %x_lane  = add i32 %j32, %p4
  %x_lane64 = zext i32 %x_lane to i64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_lane64
  %nb_even = and i32 %nb, -2
  %has_pair = icmp ne i32 %nb_even, 0
  br i1 %has_pair, label %loop2, label %after_loop2

loop2:
  %bi  = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0  = phi float [ 0.0, %prep ], [ %a0_n, %loop2 ]
  %a1  = phi float [ 0.0, %prep ], [ %a1_n, %loop2 ]
  %bi64  = zext i32 %bi to i64
  %boff0 = mul i64 %bi64, 84
  %blk0  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff0
  %blk1  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 84
  %koff0 = shl i64 %bi64, 8
  %px0   = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %koff0
  %px1   = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256

  %pd_u0   = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 80
  %pdm_u0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 82
  %d_u0    = call float @w4_load_f16(ptr addrspace(1) %pd_u0)
  %dmin_u0 = call float @w4_load_f16(ptr addrspace(1) %pdm_u0)

  %psc0_u0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc0_off64
  %psc1_u0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc1_off64
  %sb0_u0  = load i8, ptr addrspace(1) %psc0_u0, align 1
  %sb1_u0  = load i8, ptr addrspace(1) %psc1_u0, align 1
  %sc0_u0  = zext i8 %sb0_u0 to i32
  %sc1_u0  = zext i8 %sb1_u0 to i32

  %s0i_u0  = and i32 %sc0_u0, 15
  %m0i_u0  = lshr i32 %sc0_u0, 4
  %s1i_u0  = and i32 %sc1_u0, 15
  %m1i_u0  = lshr i32 %sc1_u0, 4
  %s0f_u0  = uitofp i32 %s0i_u0 to float
  %m0f_u0  = uitofp i32 %m0i_u0 to float
  %s1f_u0  = uitofp i32 %s1i_u0 to float
  %m1f_u0  = uitofp i32 %m1i_u0 to float
  %dd0_u0  = fmul float %d_u0, %s0f_u0
  %mm0_u0  = fmul float %dmin_u0, %m0f_u0
  %dd1_u0  = fmul float %d_u0, %s1f_u0
  %mm1_u0  = fmul float %dmin_u0, %m1f_u0
  %nmm0_u0 = fneg float %mm0_u0
  %nmm1_u0 = fneg float %mm1_u0

  %pq0_u0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs0_off64
  %pq1_u0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs1_off64
  %qw0_u0  = load i32, ptr addrspace(1) %pq0_u0, align 4
  %qw1_u0  = load i32, ptr addrspace(1) %pq1_u0, align 4
  %q0s_u0  = lshr i32 %qw0_u0, %bit_sh
  %q1s_u0  = lshr i32 %qw1_u0, %bit_sh
  %q0_0i_u0 = and i32 %q0s_u0, 3
  %q0_0f_u0 = uitofp i32 %q0_0i_u0 to float
  %q0_1r_u0 = lshr i32 %q0s_u0, 8
  %q0_1i_u0 = and i32 %q0_1r_u0, 3
  %q0_1f_u0 = uitofp i32 %q0_1i_u0 to float
  %q0_2r_u0 = lshr i32 %q0s_u0, 16
  %q0_2i_u0 = and i32 %q0_2r_u0, 3
  %q0_2f_u0 = uitofp i32 %q0_2i_u0 to float
  %q0_3r_u0 = lshr i32 %q0s_u0, 24
  %q0_3i_u0 = and i32 %q0_3r_u0, 3
  %q0_3f_u0 = uitofp i32 %q0_3i_u0 to float
  %q1_0i_u0 = and i32 %q1s_u0, 3
  %q1_0f_u0 = uitofp i32 %q1_0i_u0 to float
  %q1_1r_u0 = lshr i32 %q1s_u0, 8
  %q1_1i_u0 = and i32 %q1_1r_u0, 3
  %q1_1f_u0 = uitofp i32 %q1_1i_u0 to float
  %q1_2r_u0 = lshr i32 %q1s_u0, 16
  %q1_2i_u0 = and i32 %q1_2r_u0, 3
  %q1_2f_u0 = uitofp i32 %q1_2i_u0 to float
  %q1_3r_u0 = lshr i32 %q1s_u0, 24
  %q1_3i_u0 = and i32 %q1_3r_u0, 3
  %q1_3f_u0 = uitofp i32 %q1_3i_u0 to float

  %px0_0_u0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 0
  %px1_0_u0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 128
  %xv0_0_u0 = load <4 x float>, ptr addrspace(1) %px0_0_u0, align 16
  %xv1_0_u0 = load <4 x float>, ptr addrspace(1) %px1_0_u0, align 16
  %x0_0_0_u0 = extractelement <4 x float> %xv0_0_u0, i32 0
  %x0_1_0_u0 = extractelement <4 x float> %xv0_0_u0, i32 1
  %x0_2_0_u0 = extractelement <4 x float> %xv0_0_u0, i32 2
  %x0_3_0_u0 = extractelement <4 x float> %xv0_0_u0, i32 3
  %x1_0_0_u0 = extractelement <4 x float> %xv1_0_u0, i32 0
  %x1_1_0_u0 = extractelement <4 x float> %xv1_0_u0, i32 1
  %x1_2_0_u0 = extractelement <4 x float> %xv1_0_u0, i32 2
  %x1_3_0_u0 = extractelement <4 x float> %xv1_0_u0, i32 3

  %s0a_0_u0 = fadd float %x0_0_0_u0, %x0_1_0_u0
  %s0b_0_u0 = fadd float %x0_2_0_u0, %x0_3_0_u0
  %sx0_0_u0 = fadd float %s0a_0_u0, %s0b_0_u0
  %p0a_0_u0 = fmul float %q0_0f_u0, %x0_0_0_u0
  %p0b_0_u0 = fmul float %q0_1f_u0, %x0_1_0_u0
  %p0c_0_u0 = call float @llvm.fma.f32(float %q0_2f_u0, float %x0_2_0_u0, float %p0a_0_u0)
  %p0d_0_u0 = call float @llvm.fma.f32(float %q0_3f_u0, float %x0_3_0_u0, float %p0b_0_u0)
  %dq0_0_u0 = fadd float %p0c_0_u0, %p0d_0_u0

  %s1a_0_u0 = fadd float %x1_0_0_u0, %x1_1_0_u0
  %s1b_0_u0 = fadd float %x1_2_0_u0, %x1_3_0_u0
  %sx1_0_u0 = fadd float %s1a_0_u0, %s1b_0_u0
  %p1a_0_u0 = fmul float %q1_0f_u0, %x1_0_0_u0
  %p1b_0_u0 = fmul float %q1_1f_u0, %x1_1_0_u0
  %p1c_0_u0 = call float @llvm.fma.f32(float %q1_2f_u0, float %x1_2_0_u0, float %p1a_0_u0)
  %p1d_0_u0 = call float @llvm.fma.f32(float %q1_3f_u0, float %x1_3_0_u0, float %p1b_0_u0)
  %dq1_0_u0 = fadd float %p1c_0_u0, %p1d_0_u0

  %t0_0_u0  = call float @llvm.fma.f32(float %dd0_u0, float %dq0_0_u0, float %a0)
  %t1_0_u0  = call float @llvm.fma.f32(float %nmm0_u0, float %sx0_0_u0, float %t0_0_u0)
  %t2_0_u0  = call float @llvm.fma.f32(float %dd1_u0, float %dq1_0_u0, float %t1_0_u0)
  %a0_n  = call float @llvm.fma.f32(float %nmm1_u0, float %sx1_0_u0, float %t2_0_u0)

  %pd_u1   = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 80
  %pdm_u1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 82
  %d_u1    = call float @w4_load_f16(ptr addrspace(1) %pd_u1)
  %dmin_u1 = call float @w4_load_f16(ptr addrspace(1) %pdm_u1)

  %psc0_u1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc0_off64
  %psc1_u1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc1_off64
  %sb0_u1  = load i8, ptr addrspace(1) %psc0_u1, align 1
  %sb1_u1  = load i8, ptr addrspace(1) %psc1_u1, align 1
  %sc0_u1  = zext i8 %sb0_u1 to i32
  %sc1_u1  = zext i8 %sb1_u1 to i32

  %s0i_u1  = and i32 %sc0_u1, 15
  %m0i_u1  = lshr i32 %sc0_u1, 4
  %s1i_u1  = and i32 %sc1_u1, 15
  %m1i_u1  = lshr i32 %sc1_u1, 4
  %s0f_u1  = uitofp i32 %s0i_u1 to float
  %m0f_u1  = uitofp i32 %m0i_u1 to float
  %s1f_u1  = uitofp i32 %s1i_u1 to float
  %m1f_u1  = uitofp i32 %m1i_u1 to float
  %dd0_u1  = fmul float %d_u1, %s0f_u1
  %mm0_u1  = fmul float %dmin_u1, %m0f_u1
  %dd1_u1  = fmul float %d_u1, %s1f_u1
  %mm1_u1  = fmul float %dmin_u1, %m1f_u1
  %nmm0_u1 = fneg float %mm0_u1
  %nmm1_u1 = fneg float %mm1_u1

  %pq0_u1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs0_off64
  %pq1_u1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs1_off64
  %qw0_u1  = load i32, ptr addrspace(1) %pq0_u1, align 4
  %qw1_u1  = load i32, ptr addrspace(1) %pq1_u1, align 4
  %q0s_u1  = lshr i32 %qw0_u1, %bit_sh
  %q1s_u1  = lshr i32 %qw1_u1, %bit_sh
  %q0_0i_u1 = and i32 %q0s_u1, 3
  %q0_0f_u1 = uitofp i32 %q0_0i_u1 to float
  %q0_1r_u1 = lshr i32 %q0s_u1, 8
  %q0_1i_u1 = and i32 %q0_1r_u1, 3
  %q0_1f_u1 = uitofp i32 %q0_1i_u1 to float
  %q0_2r_u1 = lshr i32 %q0s_u1, 16
  %q0_2i_u1 = and i32 %q0_2r_u1, 3
  %q0_2f_u1 = uitofp i32 %q0_2i_u1 to float
  %q0_3r_u1 = lshr i32 %q0s_u1, 24
  %q0_3i_u1 = and i32 %q0_3r_u1, 3
  %q0_3f_u1 = uitofp i32 %q0_3i_u1 to float
  %q1_0i_u1 = and i32 %q1s_u1, 3
  %q1_0f_u1 = uitofp i32 %q1_0i_u1 to float
  %q1_1r_u1 = lshr i32 %q1s_u1, 8
  %q1_1i_u1 = and i32 %q1_1r_u1, 3
  %q1_1f_u1 = uitofp i32 %q1_1i_u1 to float
  %q1_2r_u1 = lshr i32 %q1s_u1, 16
  %q1_2i_u1 = and i32 %q1_2r_u1, 3
  %q1_2f_u1 = uitofp i32 %q1_2i_u1 to float
  %q1_3r_u1 = lshr i32 %q1s_u1, 24
  %q1_3i_u1 = and i32 %q1_3r_u1, 3
  %q1_3f_u1 = uitofp i32 %q1_3i_u1 to float

  %px0_0_u1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 0
  %px1_0_u1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 128
  %xv0_0_u1 = load <4 x float>, ptr addrspace(1) %px0_0_u1, align 16
  %xv1_0_u1 = load <4 x float>, ptr addrspace(1) %px1_0_u1, align 16
  %x0_0_0_u1 = extractelement <4 x float> %xv0_0_u1, i32 0
  %x0_1_0_u1 = extractelement <4 x float> %xv0_0_u1, i32 1
  %x0_2_0_u1 = extractelement <4 x float> %xv0_0_u1, i32 2
  %x0_3_0_u1 = extractelement <4 x float> %xv0_0_u1, i32 3
  %x1_0_0_u1 = extractelement <4 x float> %xv1_0_u1, i32 0
  %x1_1_0_u1 = extractelement <4 x float> %xv1_0_u1, i32 1
  %x1_2_0_u1 = extractelement <4 x float> %xv1_0_u1, i32 2
  %x1_3_0_u1 = extractelement <4 x float> %xv1_0_u1, i32 3

  %s0a_0_u1 = fadd float %x0_0_0_u1, %x0_1_0_u1
  %s0b_0_u1 = fadd float %x0_2_0_u1, %x0_3_0_u1
  %sx0_0_u1 = fadd float %s0a_0_u1, %s0b_0_u1
  %p0a_0_u1 = fmul float %q0_0f_u1, %x0_0_0_u1
  %p0b_0_u1 = fmul float %q0_1f_u1, %x0_1_0_u1
  %p0c_0_u1 = call float @llvm.fma.f32(float %q0_2f_u1, float %x0_2_0_u1, float %p0a_0_u1)
  %p0d_0_u1 = call float @llvm.fma.f32(float %q0_3f_u1, float %x0_3_0_u1, float %p0b_0_u1)
  %dq0_0_u1 = fadd float %p0c_0_u1, %p0d_0_u1

  %s1a_0_u1 = fadd float %x1_0_0_u1, %x1_1_0_u1
  %s1b_0_u1 = fadd float %x1_2_0_u1, %x1_3_0_u1
  %sx1_0_u1 = fadd float %s1a_0_u1, %s1b_0_u1
  %p1a_0_u1 = fmul float %q1_0f_u1, %x1_0_0_u1
  %p1b_0_u1 = fmul float %q1_1f_u1, %x1_1_0_u1
  %p1c_0_u1 = call float @llvm.fma.f32(float %q1_2f_u1, float %x1_2_0_u1, float %p1a_0_u1)
  %p1d_0_u1 = call float @llvm.fma.f32(float %q1_3f_u1, float %x1_3_0_u1, float %p1b_0_u1)
  %dq1_0_u1 = fadd float %p1c_0_u1, %p1d_0_u1

  %t0_0_u1  = call float @llvm.fma.f32(float %dd0_u1, float %dq0_0_u1, float %a1)
  %t1_0_u1  = call float @llvm.fma.f32(float %nmm0_u1, float %sx0_0_u1, float %t0_0_u1)
  %t2_0_u1  = call float @llvm.fma.f32(float %dd1_u1, float %dq1_0_u1, float %t1_0_u1)
  %a1_n  = call float @llvm.fma.f32(float %nmm1_u1, float %sx1_0_u1, float %t2_0_u1)
  %bi_n  = add i32 %bi, 2
  %more2 = icmp ult i32 %bi_n, %nb_even
  br i1 %more2, label %loop2, label %loop2_done

loop2_done:
  %a01 = fadd float %a0_n, %a1_n
  br label %after_loop2

after_loop2:
  %acc_pre = phi float [ 0.0, %prep ], [ %a01, %loop2_done ]
  %has_tail = icmp ult i32 %nb_even, %nb
  br i1 %has_tail, label %tail_blk, label %reduce

tail_blk:
  %tb64  = zext i32 %nb_even to i64
  %tboff = mul i64 %tb64, 84
  %tblk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %tboff
  %tkoff = shl i64 %tb64, 8
  %tpx   = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %tkoff

  %pd_tl   = getelementptr inbounds i8, ptr addrspace(1) %tblk, i64 80
  %pdm_tl  = getelementptr inbounds i8, ptr addrspace(1) %tblk, i64 82
  %d_tl    = call float @w4_load_f16(ptr addrspace(1) %pd_tl)
  %dmin_tl = call float @w4_load_f16(ptr addrspace(1) %pdm_tl)

  %psc0_tl = getelementptr inbounds i8, ptr addrspace(1) %tblk, i64 %sc0_off64
  %psc1_tl = getelementptr inbounds i8, ptr addrspace(1) %tblk, i64 %sc1_off64
  %sb0_tl  = load i8, ptr addrspace(1) %psc0_tl, align 1
  %sb1_tl  = load i8, ptr addrspace(1) %psc1_tl, align 1
  %sc0_tl  = zext i8 %sb0_tl to i32
  %sc1_tl  = zext i8 %sb1_tl to i32

  %s0i_tl  = and i32 %sc0_tl, 15
  %m0i_tl  = lshr i32 %sc0_tl, 4
  %s1i_tl  = and i32 %sc1_tl, 15
  %m1i_tl  = lshr i32 %sc1_tl, 4
  %s0f_tl  = uitofp i32 %s0i_tl to float
  %m0f_tl  = uitofp i32 %m0i_tl to float
  %s1f_tl  = uitofp i32 %s1i_tl to float
  %m1f_tl  = uitofp i32 %m1i_tl to float
  %dd0_tl  = fmul float %d_tl, %s0f_tl
  %mm0_tl  = fmul float %dmin_tl, %m0f_tl
  %dd1_tl  = fmul float %d_tl, %s1f_tl
  %mm1_tl  = fmul float %dmin_tl, %m1f_tl
  %nmm0_tl = fneg float %mm0_tl
  %nmm1_tl = fneg float %mm1_tl

  %pq0_tl  = getelementptr inbounds i8, ptr addrspace(1) %tblk, i64 %qs0_off64
  %pq1_tl  = getelementptr inbounds i8, ptr addrspace(1) %tblk, i64 %qs1_off64
  %qw0_tl  = load i32, ptr addrspace(1) %pq0_tl, align 4
  %qw1_tl  = load i32, ptr addrspace(1) %pq1_tl, align 4
  %q0s_tl  = lshr i32 %qw0_tl, %bit_sh
  %q1s_tl  = lshr i32 %qw1_tl, %bit_sh
  %q0_0i_tl = and i32 %q0s_tl, 3
  %q0_0f_tl = uitofp i32 %q0_0i_tl to float
  %q0_1r_tl = lshr i32 %q0s_tl, 8
  %q0_1i_tl = and i32 %q0_1r_tl, 3
  %q0_1f_tl = uitofp i32 %q0_1i_tl to float
  %q0_2r_tl = lshr i32 %q0s_tl, 16
  %q0_2i_tl = and i32 %q0_2r_tl, 3
  %q0_2f_tl = uitofp i32 %q0_2i_tl to float
  %q0_3r_tl = lshr i32 %q0s_tl, 24
  %q0_3i_tl = and i32 %q0_3r_tl, 3
  %q0_3f_tl = uitofp i32 %q0_3i_tl to float
  %q1_0i_tl = and i32 %q1s_tl, 3
  %q1_0f_tl = uitofp i32 %q1_0i_tl to float
  %q1_1r_tl = lshr i32 %q1s_tl, 8
  %q1_1i_tl = and i32 %q1_1r_tl, 3
  %q1_1f_tl = uitofp i32 %q1_1i_tl to float
  %q1_2r_tl = lshr i32 %q1s_tl, 16
  %q1_2i_tl = and i32 %q1_2r_tl, 3
  %q1_2f_tl = uitofp i32 %q1_2i_tl to float
  %q1_3r_tl = lshr i32 %q1s_tl, 24
  %q1_3i_tl = and i32 %q1_3r_tl, 3
  %q1_3f_tl = uitofp i32 %q1_3i_tl to float

  %px0_0_tl = getelementptr inbounds float, ptr addrspace(1) %tpx, i64 0
  %px1_0_tl = getelementptr inbounds float, ptr addrspace(1) %tpx, i64 128
  %xv0_0_tl = load <4 x float>, ptr addrspace(1) %px0_0_tl, align 16
  %xv1_0_tl = load <4 x float>, ptr addrspace(1) %px1_0_tl, align 16
  %x0_0_0_tl = extractelement <4 x float> %xv0_0_tl, i32 0
  %x0_1_0_tl = extractelement <4 x float> %xv0_0_tl, i32 1
  %x0_2_0_tl = extractelement <4 x float> %xv0_0_tl, i32 2
  %x0_3_0_tl = extractelement <4 x float> %xv0_0_tl, i32 3
  %x1_0_0_tl = extractelement <4 x float> %xv1_0_tl, i32 0
  %x1_1_0_tl = extractelement <4 x float> %xv1_0_tl, i32 1
  %x1_2_0_tl = extractelement <4 x float> %xv1_0_tl, i32 2
  %x1_3_0_tl = extractelement <4 x float> %xv1_0_tl, i32 3

  %s0a_0_tl = fadd float %x0_0_0_tl, %x0_1_0_tl
  %s0b_0_tl = fadd float %x0_2_0_tl, %x0_3_0_tl
  %sx0_0_tl = fadd float %s0a_0_tl, %s0b_0_tl
  %p0a_0_tl = fmul float %q0_0f_tl, %x0_0_0_tl
  %p0b_0_tl = fmul float %q0_1f_tl, %x0_1_0_tl
  %p0c_0_tl = call float @llvm.fma.f32(float %q0_2f_tl, float %x0_2_0_tl, float %p0a_0_tl)
  %p0d_0_tl = call float @llvm.fma.f32(float %q0_3f_tl, float %x0_3_0_tl, float %p0b_0_tl)
  %dq0_0_tl = fadd float %p0c_0_tl, %p0d_0_tl

  %s1a_0_tl = fadd float %x1_0_0_tl, %x1_1_0_tl
  %s1b_0_tl = fadd float %x1_2_0_tl, %x1_3_0_tl
  %sx1_0_tl = fadd float %s1a_0_tl, %s1b_0_tl
  %p1a_0_tl = fmul float %q1_0f_tl, %x1_0_0_tl
  %p1b_0_tl = fmul float %q1_1f_tl, %x1_1_0_tl
  %p1c_0_tl = call float @llvm.fma.f32(float %q1_2f_tl, float %x1_2_0_tl, float %p1a_0_tl)
  %p1d_0_tl = call float @llvm.fma.f32(float %q1_3f_tl, float %x1_3_0_tl, float %p1b_0_tl)
  %dq1_0_tl = fadd float %p1c_0_tl, %p1d_0_tl

  %t0_0_tl  = call float @llvm.fma.f32(float %dd0_tl, float %dq0_0_tl, float %acc_pre)
  %t1_0_tl  = call float @llvm.fma.f32(float %nmm0_tl, float %sx0_0_tl, float %t0_0_tl)
  %t2_0_tl  = call float @llvm.fma.f32(float %dd1_tl, float %dq1_0_tl, float %t1_0_tl)
  %acc_tl  = call float @llvm.fma.f32(float %nmm1_tl, float %sx1_0_tl, float %t2_0_tl)
  br label %reduce

reduce:
  %acc_f = phi float [ %acc_pre, %after_loop2 ], [ %acc_tl, %tail_blk ]
  %sum = call float @w4_wave32_sum(float %acc_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc = fmul float %sum, %scale
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da = icmp ne i32 %add_flag, 0
  br i1 %da, label %sta, label %sts
sta:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sc
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit
sts:
  store float %sc, ptr addrspace(1) %py, align 4
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_gemm_q2k_b2_w32 — Vectorized 8x4 Q2_K Fast 2-Token GEMM
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q2k_b2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0,
    ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0,
    ptr addrspace(1) noalias %y1,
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
  %row_b  = mul i64 %nb64, 84
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %j_idx   = lshr i32 %lane, 3
  %p_idx   = and i32 %lane, 7
  %hid     = lshr i32 %p_idx, 2
  %bit_sh  = shl i32 %j_idx, 1
  %j2      = shl i32 %j_idx, 1
  %sc0_off = add i32 %j2, %hid
  %sc1_off = add i32 %sc0_off, 8
  %sc0_off64 = zext i32 %sc0_off to i64
  %sc1_off64 = zext i32 %sc1_off to i64
  %p4      = shl i32 %p_idx, 2
  %qs0_off = add i32 16, %p4
  %qs1_off = add i32 48, %p4
  %qs0_off64 = zext i32 %qs0_off to i64
  %qs1_off64 = zext i32 %qs1_off to i64
  %j32     = shl i32 %j_idx, 5
  %x_lane  = add i32 %j32, %p4
  %x_lane64 = zext i32 %x_lane to i64
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_lane64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_lane64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 84
  %blk  = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %koff = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %koff
  %px1  = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %koff

  %pd_b2   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pdm_b2  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 82
  %d_b2    = call float @w4_load_f16(ptr addrspace(1) %pd_b2)
  %dmin_b2 = call float @w4_load_f16(ptr addrspace(1) %pdm_b2)

  %psc0_b2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc0_off64
  %psc1_b2 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc1_off64
  %sb0_b2  = load i8, ptr addrspace(1) %psc0_b2, align 1
  %sb1_b2  = load i8, ptr addrspace(1) %psc1_b2, align 1
  %sc0_b2  = zext i8 %sb0_b2 to i32
  %sc1_b2  = zext i8 %sb1_b2 to i32

  %s0i_b2  = and i32 %sc0_b2, 15
  %m0i_b2  = lshr i32 %sc0_b2, 4
  %s1i_b2  = and i32 %sc1_b2, 15
  %m1i_b2  = lshr i32 %sc1_b2, 4
  %s0f_b2  = uitofp i32 %s0i_b2 to float
  %m0f_b2  = uitofp i32 %m0i_b2 to float
  %s1f_b2  = uitofp i32 %s1i_b2 to float
  %m1f_b2  = uitofp i32 %m1i_b2 to float
  %dd0_b2  = fmul float %d_b2, %s0f_b2
  %mm0_b2  = fmul float %dmin_b2, %m0f_b2
  %dd1_b2  = fmul float %d_b2, %s1f_b2
  %mm1_b2  = fmul float %dmin_b2, %m1f_b2
  %nmm0_b2 = fneg float %mm0_b2
  %nmm1_b2 = fneg float %mm1_b2

  %pq0_b2  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs0_off64
  %pq1_b2  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs1_off64
  %qw0_b2  = load i32, ptr addrspace(1) %pq0_b2, align 4
  %qw1_b2  = load i32, ptr addrspace(1) %pq1_b2, align 4
  %q0s_b2  = lshr i32 %qw0_b2, %bit_sh
  %q1s_b2  = lshr i32 %qw1_b2, %bit_sh
  %q0_0i_b2 = and i32 %q0s_b2, 3
  %q0_0f_b2 = uitofp i32 %q0_0i_b2 to float
  %q0_1r_b2 = lshr i32 %q0s_b2, 8
  %q0_1i_b2 = and i32 %q0_1r_b2, 3
  %q0_1f_b2 = uitofp i32 %q0_1i_b2 to float
  %q0_2r_b2 = lshr i32 %q0s_b2, 16
  %q0_2i_b2 = and i32 %q0_2r_b2, 3
  %q0_2f_b2 = uitofp i32 %q0_2i_b2 to float
  %q0_3r_b2 = lshr i32 %q0s_b2, 24
  %q0_3i_b2 = and i32 %q0_3r_b2, 3
  %q0_3f_b2 = uitofp i32 %q0_3i_b2 to float
  %q1_0i_b2 = and i32 %q1s_b2, 3
  %q1_0f_b2 = uitofp i32 %q1_0i_b2 to float
  %q1_1r_b2 = lshr i32 %q1s_b2, 8
  %q1_1i_b2 = and i32 %q1_1r_b2, 3
  %q1_1f_b2 = uitofp i32 %q1_1i_b2 to float
  %q1_2r_b2 = lshr i32 %q1s_b2, 16
  %q1_2i_b2 = and i32 %q1_2r_b2, 3
  %q1_2f_b2 = uitofp i32 %q1_2i_b2 to float
  %q1_3r_b2 = lshr i32 %q1s_b2, 24
  %q1_3i_b2 = and i32 %q1_3r_b2, 3
  %q1_3f_b2 = uitofp i32 %q1_3i_b2 to float

  %px0_0_b2 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 0
  %px1_0_b2 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 128
  %xv0_0_b2 = load <4 x float>, ptr addrspace(1) %px0_0_b2, align 16
  %xv1_0_b2 = load <4 x float>, ptr addrspace(1) %px1_0_b2, align 16
  %x0_0_0_b2 = extractelement <4 x float> %xv0_0_b2, i32 0
  %x0_1_0_b2 = extractelement <4 x float> %xv0_0_b2, i32 1
  %x0_2_0_b2 = extractelement <4 x float> %xv0_0_b2, i32 2
  %x0_3_0_b2 = extractelement <4 x float> %xv0_0_b2, i32 3
  %x1_0_0_b2 = extractelement <4 x float> %xv1_0_b2, i32 0
  %x1_1_0_b2 = extractelement <4 x float> %xv1_0_b2, i32 1
  %x1_2_0_b2 = extractelement <4 x float> %xv1_0_b2, i32 2
  %x1_3_0_b2 = extractelement <4 x float> %xv1_0_b2, i32 3

  %s0a_0_b2 = fadd float %x0_0_0_b2, %x0_1_0_b2
  %s0b_0_b2 = fadd float %x0_2_0_b2, %x0_3_0_b2
  %sx0_0_b2 = fadd float %s0a_0_b2, %s0b_0_b2
  %p0a_0_b2 = fmul float %q0_0f_b2, %x0_0_0_b2
  %p0b_0_b2 = fmul float %q0_1f_b2, %x0_1_0_b2
  %p0c_0_b2 = call float @llvm.fma.f32(float %q0_2f_b2, float %x0_2_0_b2, float %p0a_0_b2)
  %p0d_0_b2 = call float @llvm.fma.f32(float %q0_3f_b2, float %x0_3_0_b2, float %p0b_0_b2)
  %dq0_0_b2 = fadd float %p0c_0_b2, %p0d_0_b2

  %s1a_0_b2 = fadd float %x1_0_0_b2, %x1_1_0_b2
  %s1b_0_b2 = fadd float %x1_2_0_b2, %x1_3_0_b2
  %sx1_0_b2 = fadd float %s1a_0_b2, %s1b_0_b2
  %p1a_0_b2 = fmul float %q1_0f_b2, %x1_0_0_b2
  %p1b_0_b2 = fmul float %q1_1f_b2, %x1_1_0_b2
  %p1c_0_b2 = call float @llvm.fma.f32(float %q1_2f_b2, float %x1_2_0_b2, float %p1a_0_b2)
  %p1d_0_b2 = call float @llvm.fma.f32(float %q1_3f_b2, float %x1_3_0_b2, float %p1b_0_b2)
  %dq1_0_b2 = fadd float %p1c_0_b2, %p1d_0_b2

  %t0_0_b2  = call float @llvm.fma.f32(float %dd0_b2, float %dq0_0_b2, float %a0)
  %t1_0_b2  = call float @llvm.fma.f32(float %nmm0_b2, float %sx0_0_b2, float %t0_0_b2)
  %t2_0_b2  = call float @llvm.fma.f32(float %dd1_b2, float %dq1_0_b2, float %t1_0_b2)
  %a0_n  = call float @llvm.fma.f32(float %nmm1_b2, float %sx1_0_b2, float %t2_0_b2)

  %px0_1_b2 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 0
  %px1_1_b2 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 128
  %xv0_1_b2 = load <4 x float>, ptr addrspace(1) %px0_1_b2, align 16
  %xv1_1_b2 = load <4 x float>, ptr addrspace(1) %px1_1_b2, align 16
  %x0_0_1_b2 = extractelement <4 x float> %xv0_1_b2, i32 0
  %x0_1_1_b2 = extractelement <4 x float> %xv0_1_b2, i32 1
  %x0_2_1_b2 = extractelement <4 x float> %xv0_1_b2, i32 2
  %x0_3_1_b2 = extractelement <4 x float> %xv0_1_b2, i32 3
  %x1_0_1_b2 = extractelement <4 x float> %xv1_1_b2, i32 0
  %x1_1_1_b2 = extractelement <4 x float> %xv1_1_b2, i32 1
  %x1_2_1_b2 = extractelement <4 x float> %xv1_1_b2, i32 2
  %x1_3_1_b2 = extractelement <4 x float> %xv1_1_b2, i32 3

  %s0a_1_b2 = fadd float %x0_0_1_b2, %x0_1_1_b2
  %s0b_1_b2 = fadd float %x0_2_1_b2, %x0_3_1_b2
  %sx0_1_b2 = fadd float %s0a_1_b2, %s0b_1_b2
  %p0a_1_b2 = fmul float %q0_0f_b2, %x0_0_1_b2
  %p0b_1_b2 = fmul float %q0_1f_b2, %x0_1_1_b2
  %p0c_1_b2 = call float @llvm.fma.f32(float %q0_2f_b2, float %x0_2_1_b2, float %p0a_1_b2)
  %p0d_1_b2 = call float @llvm.fma.f32(float %q0_3f_b2, float %x0_3_1_b2, float %p0b_1_b2)
  %dq0_1_b2 = fadd float %p0c_1_b2, %p0d_1_b2

  %s1a_1_b2 = fadd float %x1_0_1_b2, %x1_1_1_b2
  %s1b_1_b2 = fadd float %x1_2_1_b2, %x1_3_1_b2
  %sx1_1_b2 = fadd float %s1a_1_b2, %s1b_1_b2
  %p1a_1_b2 = fmul float %q1_0f_b2, %x1_0_1_b2
  %p1b_1_b2 = fmul float %q1_1f_b2, %x1_1_1_b2
  %p1c_1_b2 = call float @llvm.fma.f32(float %q1_2f_b2, float %x1_2_1_b2, float %p1a_1_b2)
  %p1d_1_b2 = call float @llvm.fma.f32(float %q1_3f_b2, float %x1_3_1_b2, float %p1b_1_b2)
  %dq1_1_b2 = fadd float %p1c_1_b2, %p1d_1_b2

  %t0_1_b2  = call float @llvm.fma.f32(float %dd0_b2, float %dq0_1_b2, float %a1)
  %t1_1_b2  = call float @llvm.fma.f32(float %nmm0_b2, float %sx0_1_b2, float %t0_1_b2)
  %t2_1_b2  = call float @llvm.fma.f32(float %dd1_b2, float %dq1_1_b2, float %t1_1_b2)
  %a1_n  = call float @llvm.fma.f32(float %nmm1_b2, float %sx1_1_b2, float %t2_1_b2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %sc0 = fmul float %r0, %w0
  %sc1 = fmul float %r1, %w1
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  %da  = icmp ne i32 %add_flag, 0
  br i1 %da, label %sta, label %sts
sta:
  %o0 = load float, ptr addrspace(1) %py0, align 4
  %n0 = fadd float %o0, %sc0
  store float %n0, ptr addrspace(1) %py0, align 4
  %o1 = load float, ptr addrspace(1) %py1, align 4
  %n1 = fadd float %o1, %sc1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %exit
sts:
  store float %sc0, ptr addrspace(1) %py0, align 4
  store float %sc1, ptr addrspace(1) %py1, align 4
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_gemm_q2k_b5_v2_w32 — Vectorized 8x4 Masked Q2_K B=1..5 GEMM
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q2k_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    i32 %M, i32 %K, i32 %mask,
    float %w0, float %w1, float %w2, float %w3, float %w4, i32 %add_flag) #0 {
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
  %row_b  = mul i64 %nb64, 84
  %w_off  = mul i64 %row64, %row_b
  %w_base = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %w_off
  %j_idx   = lshr i32 %lane, 3
  %p_idx   = and i32 %lane, 7
  %hid     = lshr i32 %p_idx, 2
  %bit_sh  = shl i32 %j_idx, 1
  %j2      = shl i32 %j_idx, 1
  %sc0_off = add i32 %j2, %hid
  %sc1_off = add i32 %sc0_off, 8
  %sc0_off64 = zext i32 %sc0_off to i64
  %sc1_off64 = zext i32 %sc1_off to i64
  %p4      = shl i32 %p_idx, 2
  %qs0_off = add i32 16, %p4
  %qs1_off = add i32 48, %p4
  %qs0_off64 = zext i32 %qs0_off to i64
  %qs1_off64 = zext i32 %qs1_off to i64
  %j32     = shl i32 %j_idx, 5
  %x_lane  = add i32 %j32, %p4
  %x_lane64 = zext i32 %x_lane to i64
  %x_base = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_lane64
  %bm0 = and i32 %mask, 1
  %cb0 = icmp ne i32 %bm0, 0
  %xb0_off = mul i64 0, %K64
  %xb0_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb0_off
  %xb0 = select i1 %cb0, ptr addrspace(1) %xb0_raw, ptr addrspace(1) %x_base
  %bm1 = and i32 %mask, 2
  %cb1 = icmp ne i32 %bm1, 0
  %xb1_off = mul i64 1, %K64
  %xb1_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb1_off
  %xb1 = select i1 %cb1, ptr addrspace(1) %xb1_raw, ptr addrspace(1) %x_base
  %bm2 = and i32 %mask, 4
  %cb2 = icmp ne i32 %bm2, 0
  %xb2_off = mul i64 2, %K64
  %xb2_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb2_off
  %xb2 = select i1 %cb2, ptr addrspace(1) %xb2_raw, ptr addrspace(1) %x_base
  %bm3 = and i32 %mask, 8
  %cb3 = icmp ne i32 %bm3, 0
  %xb3_off = mul i64 3, %K64
  %xb3_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb3_off
  %xb3 = select i1 %cb3, ptr addrspace(1) %xb3_raw, ptr addrspace(1) %x_base
  %bm4 = and i32 %mask, 16
  %cb4 = icmp ne i32 %bm4, 0
  %xb4_off = mul i64 4, %K64
  %xb4_raw = getelementptr inbounds float, ptr addrspace(1) %x_base, i64 %xb4_off
  %xb4 = select i1 %cb4, ptr addrspace(1) %xb4_raw, ptr addrspace(1) %x_base
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 84
  %blk = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %boff
  %koff = shl i64 %bi64, 8
  %px0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %koff
  %px1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %koff
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %koff
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %koff
  %px4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %koff

  %pd_b5   = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pdm_b5  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 82
  %d_b5    = call float @w4_load_f16(ptr addrspace(1) %pd_b5)
  %dmin_b5 = call float @w4_load_f16(ptr addrspace(1) %pdm_b5)

  %psc0_b5 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc0_off64
  %psc1_b5 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %sc1_off64
  %sb0_b5  = load i8, ptr addrspace(1) %psc0_b5, align 1
  %sb1_b5  = load i8, ptr addrspace(1) %psc1_b5, align 1
  %sc0_b5  = zext i8 %sb0_b5 to i32
  %sc1_b5  = zext i8 %sb1_b5 to i32

  %s0i_b5  = and i32 %sc0_b5, 15
  %m0i_b5  = lshr i32 %sc0_b5, 4
  %s1i_b5  = and i32 %sc1_b5, 15
  %m1i_b5  = lshr i32 %sc1_b5, 4
  %s0f_b5  = uitofp i32 %s0i_b5 to float
  %m0f_b5  = uitofp i32 %m0i_b5 to float
  %s1f_b5  = uitofp i32 %s1i_b5 to float
  %m1f_b5  = uitofp i32 %m1i_b5 to float
  %dd0_b5  = fmul float %d_b5, %s0f_b5
  %mm0_b5  = fmul float %dmin_b5, %m0f_b5
  %dd1_b5  = fmul float %d_b5, %s1f_b5
  %mm1_b5  = fmul float %dmin_b5, %m1f_b5
  %nmm0_b5 = fneg float %mm0_b5
  %nmm1_b5 = fneg float %mm1_b5

  %pq0_b5  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs0_off64
  %pq1_b5  = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 %qs1_off64
  %qw0_b5  = load i32, ptr addrspace(1) %pq0_b5, align 4
  %qw1_b5  = load i32, ptr addrspace(1) %pq1_b5, align 4
  %q0s_b5  = lshr i32 %qw0_b5, %bit_sh
  %q1s_b5  = lshr i32 %qw1_b5, %bit_sh
  %q0_0i_b5 = and i32 %q0s_b5, 3
  %q0_0f_b5 = uitofp i32 %q0_0i_b5 to float
  %q0_1r_b5 = lshr i32 %q0s_b5, 8
  %q0_1i_b5 = and i32 %q0_1r_b5, 3
  %q0_1f_b5 = uitofp i32 %q0_1i_b5 to float
  %q0_2r_b5 = lshr i32 %q0s_b5, 16
  %q0_2i_b5 = and i32 %q0_2r_b5, 3
  %q0_2f_b5 = uitofp i32 %q0_2i_b5 to float
  %q0_3r_b5 = lshr i32 %q0s_b5, 24
  %q0_3i_b5 = and i32 %q0_3r_b5, 3
  %q0_3f_b5 = uitofp i32 %q0_3i_b5 to float
  %q1_0i_b5 = and i32 %q1s_b5, 3
  %q1_0f_b5 = uitofp i32 %q1_0i_b5 to float
  %q1_1r_b5 = lshr i32 %q1s_b5, 8
  %q1_1i_b5 = and i32 %q1_1r_b5, 3
  %q1_1f_b5 = uitofp i32 %q1_1i_b5 to float
  %q1_2r_b5 = lshr i32 %q1s_b5, 16
  %q1_2i_b5 = and i32 %q1_2r_b5, 3
  %q1_2f_b5 = uitofp i32 %q1_2i_b5 to float
  %q1_3r_b5 = lshr i32 %q1s_b5, 24
  %q1_3i_b5 = and i32 %q1_3r_b5, 3
  %q1_3f_b5 = uitofp i32 %q1_3i_b5 to float

  %px0_0_b5 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 0
  %px1_0_b5 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 128
  %xv0_0_b5 = load <4 x float>, ptr addrspace(1) %px0_0_b5, align 16
  %xv1_0_b5 = load <4 x float>, ptr addrspace(1) %px1_0_b5, align 16
  %x0_0_0_b5 = extractelement <4 x float> %xv0_0_b5, i32 0
  %x0_1_0_b5 = extractelement <4 x float> %xv0_0_b5, i32 1
  %x0_2_0_b5 = extractelement <4 x float> %xv0_0_b5, i32 2
  %x0_3_0_b5 = extractelement <4 x float> %xv0_0_b5, i32 3
  %x1_0_0_b5 = extractelement <4 x float> %xv1_0_b5, i32 0
  %x1_1_0_b5 = extractelement <4 x float> %xv1_0_b5, i32 1
  %x1_2_0_b5 = extractelement <4 x float> %xv1_0_b5, i32 2
  %x1_3_0_b5 = extractelement <4 x float> %xv1_0_b5, i32 3

  %s0a_0_b5 = fadd float %x0_0_0_b5, %x0_1_0_b5
  %s0b_0_b5 = fadd float %x0_2_0_b5, %x0_3_0_b5
  %sx0_0_b5 = fadd float %s0a_0_b5, %s0b_0_b5
  %p0a_0_b5 = fmul float %q0_0f_b5, %x0_0_0_b5
  %p0b_0_b5 = fmul float %q0_1f_b5, %x0_1_0_b5
  %p0c_0_b5 = call float @llvm.fma.f32(float %q0_2f_b5, float %x0_2_0_b5, float %p0a_0_b5)
  %p0d_0_b5 = call float @llvm.fma.f32(float %q0_3f_b5, float %x0_3_0_b5, float %p0b_0_b5)
  %dq0_0_b5 = fadd float %p0c_0_b5, %p0d_0_b5

  %s1a_0_b5 = fadd float %x1_0_0_b5, %x1_1_0_b5
  %s1b_0_b5 = fadd float %x1_2_0_b5, %x1_3_0_b5
  %sx1_0_b5 = fadd float %s1a_0_b5, %s1b_0_b5
  %p1a_0_b5 = fmul float %q1_0f_b5, %x1_0_0_b5
  %p1b_0_b5 = fmul float %q1_1f_b5, %x1_1_0_b5
  %p1c_0_b5 = call float @llvm.fma.f32(float %q1_2f_b5, float %x1_2_0_b5, float %p1a_0_b5)
  %p1d_0_b5 = call float @llvm.fma.f32(float %q1_3f_b5, float %x1_3_0_b5, float %p1b_0_b5)
  %dq1_0_b5 = fadd float %p1c_0_b5, %p1d_0_b5

  %t0_0_b5  = call float @llvm.fma.f32(float %dd0_b5, float %dq0_0_b5, float %a0)
  %t1_0_b5  = call float @llvm.fma.f32(float %nmm0_b5, float %sx0_0_b5, float %t0_0_b5)
  %t2_0_b5  = call float @llvm.fma.f32(float %dd1_b5, float %dq1_0_b5, float %t1_0_b5)
  %a0_n  = call float @llvm.fma.f32(float %nmm1_b5, float %sx1_0_b5, float %t2_0_b5)

  %px0_1_b5 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 0
  %px1_1_b5 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 128
  %xv0_1_b5 = load <4 x float>, ptr addrspace(1) %px0_1_b5, align 16
  %xv1_1_b5 = load <4 x float>, ptr addrspace(1) %px1_1_b5, align 16
  %x0_0_1_b5 = extractelement <4 x float> %xv0_1_b5, i32 0
  %x0_1_1_b5 = extractelement <4 x float> %xv0_1_b5, i32 1
  %x0_2_1_b5 = extractelement <4 x float> %xv0_1_b5, i32 2
  %x0_3_1_b5 = extractelement <4 x float> %xv0_1_b5, i32 3
  %x1_0_1_b5 = extractelement <4 x float> %xv1_1_b5, i32 0
  %x1_1_1_b5 = extractelement <4 x float> %xv1_1_b5, i32 1
  %x1_2_1_b5 = extractelement <4 x float> %xv1_1_b5, i32 2
  %x1_3_1_b5 = extractelement <4 x float> %xv1_1_b5, i32 3

  %s0a_1_b5 = fadd float %x0_0_1_b5, %x0_1_1_b5
  %s0b_1_b5 = fadd float %x0_2_1_b5, %x0_3_1_b5
  %sx0_1_b5 = fadd float %s0a_1_b5, %s0b_1_b5
  %p0a_1_b5 = fmul float %q0_0f_b5, %x0_0_1_b5
  %p0b_1_b5 = fmul float %q0_1f_b5, %x0_1_1_b5
  %p0c_1_b5 = call float @llvm.fma.f32(float %q0_2f_b5, float %x0_2_1_b5, float %p0a_1_b5)
  %p0d_1_b5 = call float @llvm.fma.f32(float %q0_3f_b5, float %x0_3_1_b5, float %p0b_1_b5)
  %dq0_1_b5 = fadd float %p0c_1_b5, %p0d_1_b5

  %s1a_1_b5 = fadd float %x1_0_1_b5, %x1_1_1_b5
  %s1b_1_b5 = fadd float %x1_2_1_b5, %x1_3_1_b5
  %sx1_1_b5 = fadd float %s1a_1_b5, %s1b_1_b5
  %p1a_1_b5 = fmul float %q1_0f_b5, %x1_0_1_b5
  %p1b_1_b5 = fmul float %q1_1f_b5, %x1_1_1_b5
  %p1c_1_b5 = call float @llvm.fma.f32(float %q1_2f_b5, float %x1_2_1_b5, float %p1a_1_b5)
  %p1d_1_b5 = call float @llvm.fma.f32(float %q1_3f_b5, float %x1_3_1_b5, float %p1b_1_b5)
  %dq1_1_b5 = fadd float %p1c_1_b5, %p1d_1_b5

  %t0_1_b5  = call float @llvm.fma.f32(float %dd0_b5, float %dq0_1_b5, float %a1)
  %t1_1_b5  = call float @llvm.fma.f32(float %nmm0_b5, float %sx0_1_b5, float %t0_1_b5)
  %t2_1_b5  = call float @llvm.fma.f32(float %dd1_b5, float %dq1_1_b5, float %t1_1_b5)
  %a1_n  = call float @llvm.fma.f32(float %nmm1_b5, float %sx1_1_b5, float %t2_1_b5)

  %px0_2_b5 = getelementptr inbounds float, ptr addrspace(1) %px2, i64 0
  %px1_2_b5 = getelementptr inbounds float, ptr addrspace(1) %px2, i64 128
  %xv0_2_b5 = load <4 x float>, ptr addrspace(1) %px0_2_b5, align 16
  %xv1_2_b5 = load <4 x float>, ptr addrspace(1) %px1_2_b5, align 16
  %x0_0_2_b5 = extractelement <4 x float> %xv0_2_b5, i32 0
  %x0_1_2_b5 = extractelement <4 x float> %xv0_2_b5, i32 1
  %x0_2_2_b5 = extractelement <4 x float> %xv0_2_b5, i32 2
  %x0_3_2_b5 = extractelement <4 x float> %xv0_2_b5, i32 3
  %x1_0_2_b5 = extractelement <4 x float> %xv1_2_b5, i32 0
  %x1_1_2_b5 = extractelement <4 x float> %xv1_2_b5, i32 1
  %x1_2_2_b5 = extractelement <4 x float> %xv1_2_b5, i32 2
  %x1_3_2_b5 = extractelement <4 x float> %xv1_2_b5, i32 3

  %s0a_2_b5 = fadd float %x0_0_2_b5, %x0_1_2_b5
  %s0b_2_b5 = fadd float %x0_2_2_b5, %x0_3_2_b5
  %sx0_2_b5 = fadd float %s0a_2_b5, %s0b_2_b5
  %p0a_2_b5 = fmul float %q0_0f_b5, %x0_0_2_b5
  %p0b_2_b5 = fmul float %q0_1f_b5, %x0_1_2_b5
  %p0c_2_b5 = call float @llvm.fma.f32(float %q0_2f_b5, float %x0_2_2_b5, float %p0a_2_b5)
  %p0d_2_b5 = call float @llvm.fma.f32(float %q0_3f_b5, float %x0_3_2_b5, float %p0b_2_b5)
  %dq0_2_b5 = fadd float %p0c_2_b5, %p0d_2_b5

  %s1a_2_b5 = fadd float %x1_0_2_b5, %x1_1_2_b5
  %s1b_2_b5 = fadd float %x1_2_2_b5, %x1_3_2_b5
  %sx1_2_b5 = fadd float %s1a_2_b5, %s1b_2_b5
  %p1a_2_b5 = fmul float %q1_0f_b5, %x1_0_2_b5
  %p1b_2_b5 = fmul float %q1_1f_b5, %x1_1_2_b5
  %p1c_2_b5 = call float @llvm.fma.f32(float %q1_2f_b5, float %x1_2_2_b5, float %p1a_2_b5)
  %p1d_2_b5 = call float @llvm.fma.f32(float %q1_3f_b5, float %x1_3_2_b5, float %p1b_2_b5)
  %dq1_2_b5 = fadd float %p1c_2_b5, %p1d_2_b5

  %t0_2_b5  = call float @llvm.fma.f32(float %dd0_b5, float %dq0_2_b5, float %a2)
  %t1_2_b5  = call float @llvm.fma.f32(float %nmm0_b5, float %sx0_2_b5, float %t0_2_b5)
  %t2_2_b5  = call float @llvm.fma.f32(float %dd1_b5, float %dq1_2_b5, float %t1_2_b5)
  %a2_n  = call float @llvm.fma.f32(float %nmm1_b5, float %sx1_2_b5, float %t2_2_b5)

  %px0_3_b5 = getelementptr inbounds float, ptr addrspace(1) %px3, i64 0
  %px1_3_b5 = getelementptr inbounds float, ptr addrspace(1) %px3, i64 128
  %xv0_3_b5 = load <4 x float>, ptr addrspace(1) %px0_3_b5, align 16
  %xv1_3_b5 = load <4 x float>, ptr addrspace(1) %px1_3_b5, align 16
  %x0_0_3_b5 = extractelement <4 x float> %xv0_3_b5, i32 0
  %x0_1_3_b5 = extractelement <4 x float> %xv0_3_b5, i32 1
  %x0_2_3_b5 = extractelement <4 x float> %xv0_3_b5, i32 2
  %x0_3_3_b5 = extractelement <4 x float> %xv0_3_b5, i32 3
  %x1_0_3_b5 = extractelement <4 x float> %xv1_3_b5, i32 0
  %x1_1_3_b5 = extractelement <4 x float> %xv1_3_b5, i32 1
  %x1_2_3_b5 = extractelement <4 x float> %xv1_3_b5, i32 2
  %x1_3_3_b5 = extractelement <4 x float> %xv1_3_b5, i32 3

  %s0a_3_b5 = fadd float %x0_0_3_b5, %x0_1_3_b5
  %s0b_3_b5 = fadd float %x0_2_3_b5, %x0_3_3_b5
  %sx0_3_b5 = fadd float %s0a_3_b5, %s0b_3_b5
  %p0a_3_b5 = fmul float %q0_0f_b5, %x0_0_3_b5
  %p0b_3_b5 = fmul float %q0_1f_b5, %x0_1_3_b5
  %p0c_3_b5 = call float @llvm.fma.f32(float %q0_2f_b5, float %x0_2_3_b5, float %p0a_3_b5)
  %p0d_3_b5 = call float @llvm.fma.f32(float %q0_3f_b5, float %x0_3_3_b5, float %p0b_3_b5)
  %dq0_3_b5 = fadd float %p0c_3_b5, %p0d_3_b5

  %s1a_3_b5 = fadd float %x1_0_3_b5, %x1_1_3_b5
  %s1b_3_b5 = fadd float %x1_2_3_b5, %x1_3_3_b5
  %sx1_3_b5 = fadd float %s1a_3_b5, %s1b_3_b5
  %p1a_3_b5 = fmul float %q1_0f_b5, %x1_0_3_b5
  %p1b_3_b5 = fmul float %q1_1f_b5, %x1_1_3_b5
  %p1c_3_b5 = call float @llvm.fma.f32(float %q1_2f_b5, float %x1_2_3_b5, float %p1a_3_b5)
  %p1d_3_b5 = call float @llvm.fma.f32(float %q1_3f_b5, float %x1_3_3_b5, float %p1b_3_b5)
  %dq1_3_b5 = fadd float %p1c_3_b5, %p1d_3_b5

  %t0_3_b5  = call float @llvm.fma.f32(float %dd0_b5, float %dq0_3_b5, float %a3)
  %t1_3_b5  = call float @llvm.fma.f32(float %nmm0_b5, float %sx0_3_b5, float %t0_3_b5)
  %t2_3_b5  = call float @llvm.fma.f32(float %dd1_b5, float %dq1_3_b5, float %t1_3_b5)
  %a3_n  = call float @llvm.fma.f32(float %nmm1_b5, float %sx1_3_b5, float %t2_3_b5)

  %px0_4_b5 = getelementptr inbounds float, ptr addrspace(1) %px4, i64 0
  %px1_4_b5 = getelementptr inbounds float, ptr addrspace(1) %px4, i64 128
  %xv0_4_b5 = load <4 x float>, ptr addrspace(1) %px0_4_b5, align 16
  %xv1_4_b5 = load <4 x float>, ptr addrspace(1) %px1_4_b5, align 16
  %x0_0_4_b5 = extractelement <4 x float> %xv0_4_b5, i32 0
  %x0_1_4_b5 = extractelement <4 x float> %xv0_4_b5, i32 1
  %x0_2_4_b5 = extractelement <4 x float> %xv0_4_b5, i32 2
  %x0_3_4_b5 = extractelement <4 x float> %xv0_4_b5, i32 3
  %x1_0_4_b5 = extractelement <4 x float> %xv1_4_b5, i32 0
  %x1_1_4_b5 = extractelement <4 x float> %xv1_4_b5, i32 1
  %x1_2_4_b5 = extractelement <4 x float> %xv1_4_b5, i32 2
  %x1_3_4_b5 = extractelement <4 x float> %xv1_4_b5, i32 3

  %s0a_4_b5 = fadd float %x0_0_4_b5, %x0_1_4_b5
  %s0b_4_b5 = fadd float %x0_2_4_b5, %x0_3_4_b5
  %sx0_4_b5 = fadd float %s0a_4_b5, %s0b_4_b5
  %p0a_4_b5 = fmul float %q0_0f_b5, %x0_0_4_b5
  %p0b_4_b5 = fmul float %q0_1f_b5, %x0_1_4_b5
  %p0c_4_b5 = call float @llvm.fma.f32(float %q0_2f_b5, float %x0_2_4_b5, float %p0a_4_b5)
  %p0d_4_b5 = call float @llvm.fma.f32(float %q0_3f_b5, float %x0_3_4_b5, float %p0b_4_b5)
  %dq0_4_b5 = fadd float %p0c_4_b5, %p0d_4_b5

  %s1a_4_b5 = fadd float %x1_0_4_b5, %x1_1_4_b5
  %s1b_4_b5 = fadd float %x1_2_4_b5, %x1_3_4_b5
  %sx1_4_b5 = fadd float %s1a_4_b5, %s1b_4_b5
  %p1a_4_b5 = fmul float %q1_0f_b5, %x1_0_4_b5
  %p1b_4_b5 = fmul float %q1_1f_b5, %x1_1_4_b5
  %p1c_4_b5 = call float @llvm.fma.f32(float %q1_2f_b5, float %x1_2_4_b5, float %p1a_4_b5)
  %p1d_4_b5 = call float @llvm.fma.f32(float %q1_3f_b5, float %x1_3_4_b5, float %p1b_4_b5)
  %dq1_4_b5 = fadd float %p1c_4_b5, %p1d_4_b5

  %t0_4_b5  = call float @llvm.fma.f32(float %dd0_b5, float %dq0_4_b5, float %a4)
  %t1_4_b5  = call float @llvm.fma.f32(float %nmm0_b5, float %sx0_4_b5, float %t0_4_b5)
  %t2_4_b5  = call float @llvm.fma.f32(float %dd1_b5, float %dq1_4_b5, float %t1_4_b5)
  %a4_n  = call float @llvm.fma.f32(float %nmm1_b5, float %sx1_4_b5, float %t2_4_b5)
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
  br i1 %cb0, label %st_b0, label %stn0
st_b0:
  %sc0 = fmul float %r0, %w0
  %yb0_off = mul i64 0, %M64
  %y0_idx = add i64 %yb0_off, %row64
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
  br i1 %cb1, label %st_b1, label %stn1
st_b1:
  %sc1 = fmul float %r1, %w1
  %yb1_off = mul i64 1, %M64
  %y1_idx = add i64 %yb1_off, %row64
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
  br i1 %cb2, label %st_b2, label %stn2
st_b2:
  %sc2 = fmul float %r2, %w2
  %yb2_off = mul i64 2, %M64
  %y2_idx = add i64 %yb2_off, %row64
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
  br i1 %cb3, label %st_b3, label %stn3
st_b3:
  %sc3 = fmul float %r3, %w3
  %yb3_off = mul i64 3, %M64
  %y3_idx = add i64 %yb3_off, %row64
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
  br i1 %cb4, label %st_b4, label %stn4
st_b4:
  %sc4 = fmul float %r4, %w4
  %yb4_off = mul i64 4, %M64
  %y4_idx = add i64 %yb4_off, %row64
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
; ds41_gemm_q5k_wmma32_w32 — Zero-LDS FP16-WMMA Q5_K B=1..32 GEMM (Reads W ONCE for 32 tokens!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_wmma32_w32(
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
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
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
  %wb_g0_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %wb_g0_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %wb_g0_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %wb_g0_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %wb_g1_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %wb_g1_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %wb_g1_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %wb_g2_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %wb_g2_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %wb_g2_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %wb_g3_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %wb_g3_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %wb_g3_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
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
  %b_1 = add i32 %half, 2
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
  %b_2 = add i32 %half, 4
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
  %b_3 = add i32 %half, 6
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
  %b_4 = add i32 %half, 8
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
  %b_5 = add i32 %half, 10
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
  %b_6 = add i32 %half, 12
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
  %b_7 = add i32 %half, 14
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
  %b_8 = add i32 %half, 16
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
  %b_9 = add i32 %half, 18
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
  %b_10 = add i32 %half, 20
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
  %b_11 = add i32 %half, 22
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
  %b_12 = add i32 %half, 24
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
  %b_13 = add i32 %half, 26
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
  %b_14 = add i32 %half, 28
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
  %b_15 = add i32 %half, 30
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
; ds41_gemm_q5k_grp_wmma32_w32 — Zero-LDS FP16-WMMA Q5_K B=1..32 GEMM (Reads W ONCE for 32 tokens!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_wmma32_w32(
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
  %grp     = udiv i32 %m0, %M_grp
  %row_raw = add i32 %m0, %l16
  %M_m1    = sub i32 %Mtot, 1
  %row_ok  = icmp ult i32 %row_raw, %Mtot
  %row     = select i1 %row_ok, i32 %row_raw, i32 %M_m1
  %B_m1    = sub i32 %B, 1
  %b0_ok   = icmp ult i32 %l16, %B
  %b0_cl   = select i1 %b0_ok, i32 %l16, i32 %B_m1
  %b1_raw  = add i32 %l16, 16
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
  %wb_g0_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 0
  %xa0_g0_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_0)
  %acc0_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc0)
  %px1_g0_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 0
  %xa1_g0_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_0)
  %acc1_g0_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_0, <16 x half> %wb_g0_0, <8 x float> %acc1)
  %wb_g0_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 0, i32 0, float %dd0, float %mm0)
  %px0_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 16
  %xa0_g0_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_1)
  %acc0_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc0_g0_0)
  %px1_g0_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 16
  %xa1_g0_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_1)
  %acc1_g0_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_1, <16 x half> %wb_g0_1, <8 x float> %acc1_g0_0)
  %wb_g0_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_0, ptr addrspace(1) %pqh0, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 32
  %xa0_g0_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_2)
  %acc0_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc0_g0_1)
  %px1_g0_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 32
  %xa1_g0_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_2)
  %acc1_g0_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_2, <16 x half> %wb_g0_2, <8 x float> %acc1_g0_1)
  %wb_g0_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g0_1, ptr addrspace(1) %pqh1, i32 4, i32 1, float %dd1, float %mm1)
  %px0_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 48
  %xa0_g0_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g0_3)
  %acc0_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc0_g0_2)
  %px1_g0_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 48
  %xa1_g0_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g0_3)
  %acc1_g0_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g0_3, <16 x half> %wb_g0_3, <8 x float> %acc1_g0_2)
  %pqs_g1_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 80
  %pqs_g1_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 96
  %wb_g1_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 64
  %xa0_g1_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_0)
  %acc0_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc0_g0_3)
  %px1_g1_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 64
  %xa1_g1_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_0)
  %acc1_g1_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_0, <16 x half> %wb_g1_0, <8 x float> %acc1_g0_3)
  %wb_g1_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 0, i32 2, float %dd2, float %mm2)
  %px0_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 80
  %xa0_g1_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_1)
  %acc0_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc0_g1_0)
  %px1_g1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 80
  %xa1_g1_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_1)
  %acc1_g1_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_1, <16 x half> %wb_g1_1, <8 x float> %acc1_g1_0)
  %wb_g1_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_0, ptr addrspace(1) %pqh0, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 96
  %xa0_g1_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_2)
  %acc0_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc0_g1_1)
  %px1_g1_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 96
  %xa1_g1_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_2)
  %acc1_g1_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_2, <16 x half> %wb_g1_2, <8 x float> %acc1_g1_1)
  %wb_g1_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g1_1, ptr addrspace(1) %pqh1, i32 4, i32 3, float %dd3, float %mm3)
  %px0_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 112
  %xa0_g1_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g1_3)
  %acc0_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc0_g1_2)
  %px1_g1_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 112
  %xa1_g1_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g1_3)
  %acc1_g1_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g1_3, <16 x half> %wb_g1_3, <8 x float> %acc1_g1_2)
  %pqs_g2_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 112
  %pqs_g2_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 128
  %wb_g2_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 128
  %xa0_g2_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_0)
  %acc0_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc0_g1_3)
  %px1_g2_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 128
  %xa1_g2_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_0)
  %acc1_g2_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_0, <16 x half> %wb_g2_0, <8 x float> %acc1_g1_3)
  %wb_g2_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 0, i32 4, float %dd4, float %mm4)
  %px0_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 144
  %xa0_g2_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_1)
  %acc0_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc0_g2_0)
  %px1_g2_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 144
  %xa1_g2_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_1)
  %acc1_g2_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_1, <16 x half> %wb_g2_1, <8 x float> %acc1_g2_0)
  %wb_g2_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_0, ptr addrspace(1) %pqh0, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 160
  %xa0_g2_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_2)
  %acc0_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc0_g2_1)
  %px1_g2_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 160
  %xa1_g2_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_2)
  %acc1_g2_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_2, <16 x half> %wb_g2_2, <8 x float> %acc1_g2_1)
  %wb_g2_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g2_1, ptr addrspace(1) %pqh1, i32 4, i32 5, float %dd5, float %mm5)
  %px0_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 176
  %xa0_g2_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g2_3)
  %acc0_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc0_g2_2)
  %px1_g2_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 176
  %xa1_g2_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g2_3)
  %acc1_g2_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g2_3, <16 x half> %wb_g2_3, <8 x float> %acc1_g2_2)
  %pqs_g3_0 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 144
  %pqs_g3_1 = getelementptr inbounds i8, ptr addrspace(1) %blk, i64 160
  %wb_g3_0  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 192
  %xa0_g3_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_0)
  %acc0_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc0_g2_3)
  %px1_g3_0 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 192
  %xa1_g3_0 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_0)
  %acc1_g3_0 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_0, <16 x half> %wb_g3_0, <8 x float> %acc1_g2_3)
  %wb_g3_1  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 0, i32 6, float %dd6, float %mm6)
  %px0_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 208
  %xa0_g3_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_1)
  %acc0_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc0_g3_0)
  %px1_g3_1 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 208
  %xa1_g3_1 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_1)
  %acc1_g3_1 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_1, <16 x half> %wb_g3_1, <8 x float> %acc1_g3_0)
  %wb_g3_2  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_0, ptr addrspace(1) %pqh0, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 224
  %xa0_g3_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_2)
  %acc0_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc0_g3_1)
  %px1_g3_2 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 224
  %xa1_g3_2 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_2)
  %acc1_g3_2 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_2, <16 x half> %wb_g3_2, <8 x float> %acc1_g3_1)
  %wb_g3_3  = call <16 x half> @w5_dequant16_q5k(ptr addrspace(1) %pqs_g3_1, ptr addrspace(1) %pqh1, i32 4, i32 7, float %dd7, float %mm7)
  %px0_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px0_blk, i64 240
  %xa0_g3_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px0_g3_3)
  %acc0_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa0_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc0_g3_2)
  %px1_g3_3 = getelementptr inbounds float, ptr addrspace(1) %px1_blk, i64 240
  %xa1_g3_3 = call <16 x half> @w5_load16_f32_to_f16(ptr addrspace(1) %px1_g3_3)
  %acc1_g3_3 = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half> %xa1_g3_3, <16 x half> %wb_g3_3, <8 x float> %acc1_g3_2)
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
  %v_0 = extractelement <8 x float> %acc0_g3_3, i32 0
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
  %v_1 = extractelement <8 x float> %acc0_g3_3, i32 1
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
  %v_2 = extractelement <8 x float> %acc0_g3_3, i32 2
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
  %v_3 = extractelement <8 x float> %acc0_g3_3, i32 3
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
  %v_4 = extractelement <8 x float> %acc0_g3_3, i32 4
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
  %v_5 = extractelement <8 x float> %acc0_g3_3, i32 5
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
  %v_6 = extractelement <8 x float> %acc0_g3_3, i32 6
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
  %v_7 = extractelement <8 x float> %acc0_g3_3, i32 7
  %sc_7 = fmul float %v_7, %scale
  %b64_7 = zext i32 %b_7 to i64
  %yo_7 = mul i64 %b64_7, %y_stride
  %yi_7 = add i64 %yo_7, %y_col
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  store float %sc_7, ptr addrspace(1) %py_7, align 4
  br label %st_n7
st_n7:
  %b_8 = add i32 %half, 16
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
  %b_9 = add i32 %half, 18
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
  %b_10 = add i32 %half, 20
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
  %b_11 = add i32 %half, 22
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
  %b_12 = add i32 %half, 24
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
  %b_13 = add i32 %half, 26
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
  %b_14 = add i32 %half, 28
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
  %b_15 = add i32 %half, 30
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
; ds41_gemm_iq1m_wmma16_w32 — Zero-LDS FP16-WMMA IQ1M B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_wmma16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    i32 %M, i32 %K, i32 %B, i32 %add_flag) #0 {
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
  %da      = icmp ne i32 %add_flag, 0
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
  %wt_0 = phi float [ 1.0, %st_0 ], [ %wv_0, %lw_0 ]
  %sc_0 = fmul float %v_0, %wt_0
  %yo_0 = mul i64 %b64_0, %M64
  %yi_0 = add i64 %yo_0, %row64
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %da, label %sta_0, label %sts_0
sta_0:
  %old_0 = load float, ptr addrspace(1) %py_0, align 4
  %add_0 = fadd float %old_0, %sc_0
  store float %add_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
sts_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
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
  %wt_1 = phi float [ 1.0, %st_1 ], [ %wv_1, %lw_1 ]
  %sc_1 = fmul float %v_1, %wt_1
  %yo_1 = mul i64 %b64_1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sta_1, label %sts_1
sta_1:
  %old_1 = load float, ptr addrspace(1) %py_1, align 4
  %add_1 = fadd float %old_1, %sc_1
  store float %add_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
sts_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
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
  %wt_2 = phi float [ 1.0, %st_2 ], [ %wv_2, %lw_2 ]
  %sc_2 = fmul float %v_2, %wt_2
  %yo_2 = mul i64 %b64_2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sta_2, label %sts_2
sta_2:
  %old_2 = load float, ptr addrspace(1) %py_2, align 4
  %add_2 = fadd float %old_2, %sc_2
  store float %add_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
sts_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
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
  %wt_3 = phi float [ 1.0, %st_3 ], [ %wv_3, %lw_3 ]
  %sc_3 = fmul float %v_3, %wt_3
  %yo_3 = mul i64 %b64_3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sta_3, label %sts_3
sta_3:
  %old_3 = load float, ptr addrspace(1) %py_3, align 4
  %add_3 = fadd float %old_3, %sc_3
  store float %add_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
sts_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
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
  %wt_4 = phi float [ 1.0, %st_4 ], [ %wv_4, %lw_4 ]
  %sc_4 = fmul float %v_4, %wt_4
  %yo_4 = mul i64 %b64_4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sta_4, label %sts_4
sta_4:
  %old_4 = load float, ptr addrspace(1) %py_4, align 4
  %add_4 = fadd float %old_4, %sc_4
  store float %add_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
sts_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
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
  %wt_5 = phi float [ 1.0, %st_5 ], [ %wv_5, %lw_5 ]
  %sc_5 = fmul float %v_5, %wt_5
  %yo_5 = mul i64 %b64_5, %M64
  %yi_5 = add i64 %yo_5, %row64
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %da, label %sta_5, label %sts_5
sta_5:
  %old_5 = load float, ptr addrspace(1) %py_5, align 4
  %add_5 = fadd float %old_5, %sc_5
  store float %add_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
sts_5:
  store float %sc_5, ptr addrspace(1) %py_5, align 4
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
  %wt_6 = phi float [ 1.0, %st_6 ], [ %wv_6, %lw_6 ]
  %sc_6 = fmul float %v_6, %wt_6
  %yo_6 = mul i64 %b64_6, %M64
  %yi_6 = add i64 %yo_6, %row64
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %da, label %sta_6, label %sts_6
sta_6:
  %old_6 = load float, ptr addrspace(1) %py_6, align 4
  %add_6 = fadd float %old_6, %sc_6
  store float %add_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
sts_6:
  store float %sc_6, ptr addrspace(1) %py_6, align 4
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
  %wt_7 = phi float [ 1.0, %st_7 ], [ %wv_7, %lw_7 ]
  %sc_7 = fmul float %v_7, %wt_7
  %yo_7 = mul i64 %b64_7, %M64
  %yi_7 = add i64 %yo_7, %row64
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %da, label %sta_7, label %sts_7
sta_7:
  %old_7 = load float, ptr addrspace(1) %py_7, align 4
  %add_7 = fadd float %old_7, %sc_7
  store float %add_7, ptr addrspace(1) %py_7, align 4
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
; ds41_gemm_iq2xxs_wmma16_w32 — Zero-LDS FP16-WMMA IQ2XXS B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_wmma16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    i32 %M, i32 %K, i32 %B, i32 %add_flag) #0 {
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
  %da      = icmp ne i32 %add_flag, 0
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
  %wt_0 = phi float [ 1.0, %st_0 ], [ %wv_0, %lw_0 ]
  %sc_0 = fmul float %v_0, %wt_0
  %yo_0 = mul i64 %b64_0, %M64
  %yi_0 = add i64 %yo_0, %row64
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %da, label %sta_0, label %sts_0
sta_0:
  %old_0 = load float, ptr addrspace(1) %py_0, align 4
  %add_0 = fadd float %old_0, %sc_0
  store float %add_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
sts_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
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
  %wt_1 = phi float [ 1.0, %st_1 ], [ %wv_1, %lw_1 ]
  %sc_1 = fmul float %v_1, %wt_1
  %yo_1 = mul i64 %b64_1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sta_1, label %sts_1
sta_1:
  %old_1 = load float, ptr addrspace(1) %py_1, align 4
  %add_1 = fadd float %old_1, %sc_1
  store float %add_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
sts_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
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
  %wt_2 = phi float [ 1.0, %st_2 ], [ %wv_2, %lw_2 ]
  %sc_2 = fmul float %v_2, %wt_2
  %yo_2 = mul i64 %b64_2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sta_2, label %sts_2
sta_2:
  %old_2 = load float, ptr addrspace(1) %py_2, align 4
  %add_2 = fadd float %old_2, %sc_2
  store float %add_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
sts_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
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
  %wt_3 = phi float [ 1.0, %st_3 ], [ %wv_3, %lw_3 ]
  %sc_3 = fmul float %v_3, %wt_3
  %yo_3 = mul i64 %b64_3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sta_3, label %sts_3
sta_3:
  %old_3 = load float, ptr addrspace(1) %py_3, align 4
  %add_3 = fadd float %old_3, %sc_3
  store float %add_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
sts_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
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
  %wt_4 = phi float [ 1.0, %st_4 ], [ %wv_4, %lw_4 ]
  %sc_4 = fmul float %v_4, %wt_4
  %yo_4 = mul i64 %b64_4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sta_4, label %sts_4
sta_4:
  %old_4 = load float, ptr addrspace(1) %py_4, align 4
  %add_4 = fadd float %old_4, %sc_4
  store float %add_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
sts_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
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
  %wt_5 = phi float [ 1.0, %st_5 ], [ %wv_5, %lw_5 ]
  %sc_5 = fmul float %v_5, %wt_5
  %yo_5 = mul i64 %b64_5, %M64
  %yi_5 = add i64 %yo_5, %row64
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %da, label %sta_5, label %sts_5
sta_5:
  %old_5 = load float, ptr addrspace(1) %py_5, align 4
  %add_5 = fadd float %old_5, %sc_5
  store float %add_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
sts_5:
  store float %sc_5, ptr addrspace(1) %py_5, align 4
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
  %wt_6 = phi float [ 1.0, %st_6 ], [ %wv_6, %lw_6 ]
  %sc_6 = fmul float %v_6, %wt_6
  %yo_6 = mul i64 %b64_6, %M64
  %yi_6 = add i64 %yo_6, %row64
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %da, label %sta_6, label %sts_6
sta_6:
  %old_6 = load float, ptr addrspace(1) %py_6, align 4
  %add_6 = fadd float %old_6, %sc_6
  store float %add_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
sts_6:
  store float %sc_6, ptr addrspace(1) %py_6, align 4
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
  %wt_7 = phi float [ 1.0, %st_7 ], [ %wv_7, %lw_7 ]
  %sc_7 = fmul float %v_7, %wt_7
  %yo_7 = mul i64 %b64_7, %M64
  %yi_7 = add i64 %yo_7, %row64
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %da, label %sta_7, label %sts_7
sta_7:
  %old_7 = load float, ptr addrspace(1) %py_7, align 4
  %add_7 = fadd float %old_7, %sc_7
  store float %add_7, ptr addrspace(1) %py_7, align 4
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
; ds41_gemm_iq2xs_wmma16_w32 — Zero-LDS FP16-WMMA IQ2XS B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_wmma16_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    i32 %M, i32 %K, i32 %B, i32 %add_flag) #0 {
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
  %da      = icmp ne i32 %add_flag, 0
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
  %wt_0 = phi float [ 1.0, %st_0 ], [ %wv_0, %lw_0 ]
  %sc_0 = fmul float %v_0, %wt_0
  %yo_0 = mul i64 %b64_0, %M64
  %yi_0 = add i64 %yo_0, %row64
  %py_0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_0
  br i1 %da, label %sta_0, label %sts_0
sta_0:
  %old_0 = load float, ptr addrspace(1) %py_0, align 4
  %add_0 = fadd float %old_0, %sc_0
  store float %add_0, ptr addrspace(1) %py_0, align 4
  br label %st_n0
sts_0:
  store float %sc_0, ptr addrspace(1) %py_0, align 4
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
  %wt_1 = phi float [ 1.0, %st_1 ], [ %wv_1, %lw_1 ]
  %sc_1 = fmul float %v_1, %wt_1
  %yo_1 = mul i64 %b64_1, %M64
  %yi_1 = add i64 %yo_1, %row64
  %py_1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_1
  br i1 %da, label %sta_1, label %sts_1
sta_1:
  %old_1 = load float, ptr addrspace(1) %py_1, align 4
  %add_1 = fadd float %old_1, %sc_1
  store float %add_1, ptr addrspace(1) %py_1, align 4
  br label %st_n1
sts_1:
  store float %sc_1, ptr addrspace(1) %py_1, align 4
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
  %wt_2 = phi float [ 1.0, %st_2 ], [ %wv_2, %lw_2 ]
  %sc_2 = fmul float %v_2, %wt_2
  %yo_2 = mul i64 %b64_2, %M64
  %yi_2 = add i64 %yo_2, %row64
  %py_2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_2
  br i1 %da, label %sta_2, label %sts_2
sta_2:
  %old_2 = load float, ptr addrspace(1) %py_2, align 4
  %add_2 = fadd float %old_2, %sc_2
  store float %add_2, ptr addrspace(1) %py_2, align 4
  br label %st_n2
sts_2:
  store float %sc_2, ptr addrspace(1) %py_2, align 4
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
  %wt_3 = phi float [ 1.0, %st_3 ], [ %wv_3, %lw_3 ]
  %sc_3 = fmul float %v_3, %wt_3
  %yo_3 = mul i64 %b64_3, %M64
  %yi_3 = add i64 %yo_3, %row64
  %py_3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_3
  br i1 %da, label %sta_3, label %sts_3
sta_3:
  %old_3 = load float, ptr addrspace(1) %py_3, align 4
  %add_3 = fadd float %old_3, %sc_3
  store float %add_3, ptr addrspace(1) %py_3, align 4
  br label %st_n3
sts_3:
  store float %sc_3, ptr addrspace(1) %py_3, align 4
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
  %wt_4 = phi float [ 1.0, %st_4 ], [ %wv_4, %lw_4 ]
  %sc_4 = fmul float %v_4, %wt_4
  %yo_4 = mul i64 %b64_4, %M64
  %yi_4 = add i64 %yo_4, %row64
  %py_4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_4
  br i1 %da, label %sta_4, label %sts_4
sta_4:
  %old_4 = load float, ptr addrspace(1) %py_4, align 4
  %add_4 = fadd float %old_4, %sc_4
  store float %add_4, ptr addrspace(1) %py_4, align 4
  br label %st_n4
sts_4:
  store float %sc_4, ptr addrspace(1) %py_4, align 4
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
  %wt_5 = phi float [ 1.0, %st_5 ], [ %wv_5, %lw_5 ]
  %sc_5 = fmul float %v_5, %wt_5
  %yo_5 = mul i64 %b64_5, %M64
  %yi_5 = add i64 %yo_5, %row64
  %py_5 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_5
  br i1 %da, label %sta_5, label %sts_5
sta_5:
  %old_5 = load float, ptr addrspace(1) %py_5, align 4
  %add_5 = fadd float %old_5, %sc_5
  store float %add_5, ptr addrspace(1) %py_5, align 4
  br label %st_n5
sts_5:
  store float %sc_5, ptr addrspace(1) %py_5, align 4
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
  %wt_6 = phi float [ 1.0, %st_6 ], [ %wv_6, %lw_6 ]
  %sc_6 = fmul float %v_6, %wt_6
  %yo_6 = mul i64 %b64_6, %M64
  %yi_6 = add i64 %yo_6, %row64
  %py_6 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_6
  br i1 %da, label %sta_6, label %sts_6
sta_6:
  %old_6 = load float, ptr addrspace(1) %py_6, align 4
  %add_6 = fadd float %old_6, %sc_6
  store float %add_6, ptr addrspace(1) %py_6, align 4
  br label %st_n6
sts_6:
  store float %sc_6, ptr addrspace(1) %py_6, align 4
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
  %wt_7 = phi float [ 1.0, %st_7 ], [ %wv_7, %lw_7 ]
  %sc_7 = fmul float %v_7, %wt_7
  %yo_7 = mul i64 %b64_7, %M64
  %yi_7 = add i64 %yo_7, %row64
  %py_7 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi_7
  br i1 %da, label %sta_7, label %sts_7
sta_7:
  %old_7 = load float, ptr addrspace(1) %py_7, align 4
  %add_7 = fadd float %old_7, %sc_7
  store float %add_7, ptr addrspace(1) %py_7, align 4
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
; ds41_hc_mixes_proj_b5_w32 — Batched B=1..5 mHC Mixes (Reads hc_fn ONCE for 5 tokens!)
; ============================================================================
define amdgpu_kernel void @ds41_hc_mixes_proj_b5_w32(
    ptr addrspace(1) noalias readonly %inpL_b,   ; [B, D4] f32
    ptr addrspace(1) noalias readonly %hc_fn,    ; [24, D4] f32
    ptr addrspace(1) noalias %mixes_out_b,       ; [B, 24] f32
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
  %ss0_0  = call float @llvm.fma.f32(float %x0_0, float %x0_0, float %ss0)
  %ss0_1  = call float @llvm.fma.f32(float %x0_1, float %x0_1, float %ss0_0)
  %ss0_2  = call float @llvm.fma.f32(float %x0_2, float %x0_2, float %ss0_1)
  %ss0_3  = call float @llvm.fma.f32(float %x0_3, float %x0_3, float %ss0_2)
  %dot0_0 = call float @llvm.fma.f32(float %w0, float %x0_0, float %dot0)
  %dot0_1 = call float @llvm.fma.f32(float %w1, float %x0_1, float %dot0_0)
  %dot0_2 = call float @llvm.fma.f32(float %w2, float %x0_2, float %dot0_1)
  %dot0_3 = call float @llvm.fma.f32(float %w3, float %x0_3, float %dot0_2)
  %px1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %i64
  %xv1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %x1_0 = extractelement <4 x float> %xv1, i32 0
  %x1_1 = extractelement <4 x float> %xv1, i32 1
  %x1_2 = extractelement <4 x float> %xv1, i32 2
  %x1_3 = extractelement <4 x float> %xv1, i32 3
  %ss1_0  = call float @llvm.fma.f32(float %x1_0, float %x1_0, float %ss1)
  %ss1_1  = call float @llvm.fma.f32(float %x1_1, float %x1_1, float %ss1_0)
  %ss1_2  = call float @llvm.fma.f32(float %x1_2, float %x1_2, float %ss1_1)
  %ss1_3  = call float @llvm.fma.f32(float %x1_3, float %x1_3, float %ss1_2)
  %dot1_0 = call float @llvm.fma.f32(float %w0, float %x1_0, float %dot1)
  %dot1_1 = call float @llvm.fma.f32(float %w1, float %x1_1, float %dot1_0)
  %dot1_2 = call float @llvm.fma.f32(float %w2, float %x1_2, float %dot1_1)
  %dot1_3 = call float @llvm.fma.f32(float %w3, float %x1_3, float %dot1_2)
  %px2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %i64
  %xv2 = load <4 x float>, ptr addrspace(1) %px2, align 16
  %x2_0 = extractelement <4 x float> %xv2, i32 0
  %x2_1 = extractelement <4 x float> %xv2, i32 1
  %x2_2 = extractelement <4 x float> %xv2, i32 2
  %x2_3 = extractelement <4 x float> %xv2, i32 3
  %ss2_0  = call float @llvm.fma.f32(float %x2_0, float %x2_0, float %ss2)
  %ss2_1  = call float @llvm.fma.f32(float %x2_1, float %x2_1, float %ss2_0)
  %ss2_2  = call float @llvm.fma.f32(float %x2_2, float %x2_2, float %ss2_1)
  %ss2_3  = call float @llvm.fma.f32(float %x2_3, float %x2_3, float %ss2_2)
  %dot2_0 = call float @llvm.fma.f32(float %w0, float %x2_0, float %dot2)
  %dot2_1 = call float @llvm.fma.f32(float %w1, float %x2_1, float %dot2_0)
  %dot2_2 = call float @llvm.fma.f32(float %w2, float %x2_2, float %dot2_1)
  %dot2_3 = call float @llvm.fma.f32(float %w3, float %x2_3, float %dot2_2)
  %px3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %i64
  %xv3 = load <4 x float>, ptr addrspace(1) %px3, align 16
  %x3_0 = extractelement <4 x float> %xv3, i32 0
  %x3_1 = extractelement <4 x float> %xv3, i32 1
  %x3_2 = extractelement <4 x float> %xv3, i32 2
  %x3_3 = extractelement <4 x float> %xv3, i32 3
  %ss3_0  = call float @llvm.fma.f32(float %x3_0, float %x3_0, float %ss3)
  %ss3_1  = call float @llvm.fma.f32(float %x3_1, float %x3_1, float %ss3_0)
  %ss3_2  = call float @llvm.fma.f32(float %x3_2, float %x3_2, float %ss3_1)
  %ss3_3  = call float @llvm.fma.f32(float %x3_3, float %x3_3, float %ss3_2)
  %dot3_0 = call float @llvm.fma.f32(float %w0, float %x3_0, float %dot3)
  %dot3_1 = call float @llvm.fma.f32(float %w1, float %x3_1, float %dot3_0)
  %dot3_2 = call float @llvm.fma.f32(float %w2, float %x3_2, float %dot3_1)
  %dot3_3 = call float @llvm.fma.f32(float %w3, float %x3_3, float %dot3_2)
  %px4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %i64
  %xv4 = load <4 x float>, ptr addrspace(1) %px4, align 16
  %x4_0 = extractelement <4 x float> %xv4, i32 0
  %x4_1 = extractelement <4 x float> %xv4, i32 1
  %x4_2 = extractelement <4 x float> %xv4, i32 2
  %x4_3 = extractelement <4 x float> %xv4, i32 3
  %ss4_0  = call float @llvm.fma.f32(float %x4_0, float %x4_0, float %ss4)
  %ss4_1  = call float @llvm.fma.f32(float %x4_1, float %x4_1, float %ss4_0)
  %ss4_2  = call float @llvm.fma.f32(float %x4_2, float %x4_2, float %ss4_1)
  %ss4_3  = call float @llvm.fma.f32(float %x4_3, float %x4_3, float %ss4_2)
  %dot4_0 = call float @llvm.fma.f32(float %w0, float %x4_0, float %dot4)
  %dot4_1 = call float @llvm.fma.f32(float %w1, float %x4_1, float %dot4_0)
  %dot4_2 = call float @llvm.fma.f32(float %w2, float %x4_2, float %dot4_1)
  %dot4_3 = call float @llvm.fma.f32(float %w3, float %x4_3, float %dot4_2)
  %i_n = add i32 %i, 1024
  %m = icmp ult i32 %i_n, %D4
  br i1 %m, label %loop, label %wred

wred:
  %ss0_f  = phi float [ 0.0, %entry ], [ %ss0_3, %loop ]
  %dot0_f = phi float [ 0.0, %entry ], [ %dot0_3, %loop ]
  %ss1_f  = phi float [ 0.0, %entry ], [ %ss1_3, %loop ]
  %dot1_f = phi float [ 0.0, %entry ], [ %dot1_3, %loop ]
  %ss2_f  = phi float [ 0.0, %entry ], [ %ss2_3, %loop ]
  %dot2_f = phi float [ 0.0, %entry ], [ %dot2_3, %loop ]
  %ss3_f  = phi float [ 0.0, %entry ], [ %ss3_3, %loop ]
  %dot3_f = phi float [ 0.0, %entry ], [ %dot3_3, %loop ]
  %ss4_f  = phi float [ 0.0, %entry ], [ %ss4_3, %loop ]
  %dot4_f = phi float [ 0.0, %entry ], [ %dot4_3, %loop ]
  %wss0   = call float @w4_wave32_sum(float %ss0_f)
  %wdot0  = call float @w4_wave32_sum(float %dot0_f)
  %wss1   = call float @w4_wave32_sum(float %ss1_f)
  %wdot1  = call float @w4_wave32_sum(float %dot1_f)
  %wss2   = call float @w4_wave32_sum(float %ss2_f)
  %wdot2  = call float @w4_wave32_sum(float %dot2_f)
  %wss3   = call float @w4_wave32_sum(float %ss3_f)
  %wdot3  = call float @w4_wave32_sum(float %dot3_f)
  %wss4   = call float @w4_wave32_sum(float %ss4_f)
  %wdot4  = call float @w4_wave32_sum(float %dot4_f)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_lds, label %sync

wr_lds:
  %is_0 = add i32 %wave, 0
  %ps_0 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %is_0
  store float %wss0, ptr addrspace(3) %ps_0, align 4
  %id_0 = add i32 %wave, 8
  %pd_0 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %id_0
  store float %wdot0, ptr addrspace(3) %pd_0, align 4
  %is_1 = add i32 %wave, 16
  %ps_1 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %is_1
  store float %wss1, ptr addrspace(3) %ps_1, align 4
  %id_1 = add i32 %wave, 24
  %pd_1 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %id_1
  store float %wdot1, ptr addrspace(3) %pd_1, align 4
  %is_2 = add i32 %wave, 32
  %ps_2 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %is_2
  store float %wss2, ptr addrspace(3) %ps_2, align 4
  %id_2 = add i32 %wave, 40
  %pd_2 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %id_2
  store float %wdot2, ptr addrspace(3) %pd_2, align 4
  %is_3 = add i32 %wave, 48
  %ps_3 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %is_3
  store float %wss3, ptr addrspace(3) %ps_3, align 4
  %id_3 = add i32 %wave, 56
  %pd_3 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %id_3
  store float %wdot3, ptr addrspace(3) %pd_3, align 4
  %is_4 = add i32 %wave, 64
  %ps_4 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %is_4
  store float %wss4, ptr addrspace(3) %ps_4, align 4
  %id_4 = add i32 %wave, 72
  %pd_4 = getelementptr inbounds [80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 %id_4
  store float %wdot4, ptr addrspace(3) %pd_4, align 4
  br label %sync

sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %st, label %exit

st:
  %Df = uitofp i32 %D4 to float
  br i1 %cb0, label %st_b0, label %exit
st_b0:
  %ls0_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 0), align 4
  %ld0_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 8), align 4
  %ls0_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 1), align 4
  %ld0_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 9), align 4
  %ls0_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 2), align 4
  %ld0_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 10), align 4
  %ls0_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 3), align 4
  %ld0_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 11), align 4
  %ls0_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 4), align 4
  %ld0_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 12), align 4
  %ls0_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 5), align 4
  %ld0_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 13), align 4
  %ls0_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 6), align 4
  %ld0_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 14), align 4
  %ls0_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 7), align 4
  %ld0_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 15), align 4
  %sa0_0 = fadd float %ls0_0, %ls0_1
  %sa0_1 = fadd float %ls0_2, %ls0_3
  %sa0_2 = fadd float %ls0_4, %ls0_5
  %sa0_3 = fadd float %ls0_6, %ls0_7
  %sa0_a = fadd float %sa0_0, %sa0_1
  %sa0_b = fadd float %sa0_2, %sa0_3
  %tss0  = fadd float %sa0_a, %sa0_b
  %da0_0 = fadd float %ld0_0, %ld0_1
  %da0_1 = fadd float %ld0_2, %ld0_3
  %da0_2 = fadd float %ld0_4, %ld0_5
  %da0_3 = fadd float %ld0_6, %ld0_7
  %da0_a = fadd float %da0_0, %da0_1
  %da0_b = fadd float %da0_2, %da0_3
  %tdot0 = fadd float %da0_a, %da0_b
  %mn0   = fdiv float %tss0, %Df
  %me0   = fadd float %mn0, %norm_eps
  %rt0   = call float @llvm.sqrt.f32(float %me0)
  %res0  = fdiv float %tdot0, %rt0
  %oi0   = add i64 0, %r64
  %po0   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %oi0
  store float %res0, ptr addrspace(1) %po0, align 4
  br i1 %cb1, label %st_b1, label %exit
st_b1:
  %ls1_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 16), align 4
  %ld1_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 24), align 4
  %ls1_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 17), align 4
  %ld1_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 25), align 4
  %ls1_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 18), align 4
  %ld1_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 26), align 4
  %ls1_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 19), align 4
  %ld1_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 27), align 4
  %ls1_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 20), align 4
  %ld1_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 28), align 4
  %ls1_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 21), align 4
  %ld1_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 29), align 4
  %ls1_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 22), align 4
  %ld1_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 30), align 4
  %ls1_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 23), align 4
  %ld1_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 31), align 4
  %sa1_0 = fadd float %ls1_0, %ls1_1
  %sa1_1 = fadd float %ls1_2, %ls1_3
  %sa1_2 = fadd float %ls1_4, %ls1_5
  %sa1_3 = fadd float %ls1_6, %ls1_7
  %sa1_a = fadd float %sa1_0, %sa1_1
  %sa1_b = fadd float %sa1_2, %sa1_3
  %tss1  = fadd float %sa1_a, %sa1_b
  %da1_0 = fadd float %ld1_0, %ld1_1
  %da1_1 = fadd float %ld1_2, %ld1_3
  %da1_2 = fadd float %ld1_4, %ld1_5
  %da1_3 = fadd float %ld1_6, %ld1_7
  %da1_a = fadd float %da1_0, %da1_1
  %da1_b = fadd float %da1_2, %da1_3
  %tdot1 = fadd float %da1_a, %da1_b
  %mn1   = fdiv float %tss1, %Df
  %me1   = fadd float %mn1, %norm_eps
  %rt1   = call float @llvm.sqrt.f32(float %me1)
  %res1  = fdiv float %tdot1, %rt1
  %oi1   = add i64 24, %r64
  %po1   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %oi1
  store float %res1, ptr addrspace(1) %po1, align 4
  br i1 %cb2, label %st_b2, label %exit
st_b2:
  %ls2_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 32), align 4
  %ld2_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 40), align 4
  %ls2_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 33), align 4
  %ld2_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 41), align 4
  %ls2_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 34), align 4
  %ld2_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 42), align 4
  %ls2_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 35), align 4
  %ld2_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 43), align 4
  %ls2_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 36), align 4
  %ld2_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 44), align 4
  %ls2_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 37), align 4
  %ld2_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 45), align 4
  %ls2_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 38), align 4
  %ld2_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 46), align 4
  %ls2_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 39), align 4
  %ld2_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 47), align 4
  %sa2_0 = fadd float %ls2_0, %ls2_1
  %sa2_1 = fadd float %ls2_2, %ls2_3
  %sa2_2 = fadd float %ls2_4, %ls2_5
  %sa2_3 = fadd float %ls2_6, %ls2_7
  %sa2_a = fadd float %sa2_0, %sa2_1
  %sa2_b = fadd float %sa2_2, %sa2_3
  %tss2  = fadd float %sa2_a, %sa2_b
  %da2_0 = fadd float %ld2_0, %ld2_1
  %da2_1 = fadd float %ld2_2, %ld2_3
  %da2_2 = fadd float %ld2_4, %ld2_5
  %da2_3 = fadd float %ld2_6, %ld2_7
  %da2_a = fadd float %da2_0, %da2_1
  %da2_b = fadd float %da2_2, %da2_3
  %tdot2 = fadd float %da2_a, %da2_b
  %mn2   = fdiv float %tss2, %Df
  %me2   = fadd float %mn2, %norm_eps
  %rt2   = call float @llvm.sqrt.f32(float %me2)
  %res2  = fdiv float %tdot2, %rt2
  %oi2   = add i64 48, %r64
  %po2   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %oi2
  store float %res2, ptr addrspace(1) %po2, align 4
  br i1 %cb3, label %st_b3, label %exit
st_b3:
  %ls3_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 48), align 4
  %ld3_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 56), align 4
  %ls3_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 49), align 4
  %ld3_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 57), align 4
  %ls3_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 50), align 4
  %ld3_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 58), align 4
  %ls3_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 51), align 4
  %ld3_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 59), align 4
  %ls3_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 52), align 4
  %ld3_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 60), align 4
  %ls3_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 53), align 4
  %ld3_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 61), align 4
  %ls3_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 54), align 4
  %ld3_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 62), align 4
  %ls3_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 55), align 4
  %ld3_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 63), align 4
  %sa3_0 = fadd float %ls3_0, %ls3_1
  %sa3_1 = fadd float %ls3_2, %ls3_3
  %sa3_2 = fadd float %ls3_4, %ls3_5
  %sa3_3 = fadd float %ls3_6, %ls3_7
  %sa3_a = fadd float %sa3_0, %sa3_1
  %sa3_b = fadd float %sa3_2, %sa3_3
  %tss3  = fadd float %sa3_a, %sa3_b
  %da3_0 = fadd float %ld3_0, %ld3_1
  %da3_1 = fadd float %ld3_2, %ld3_3
  %da3_2 = fadd float %ld3_4, %ld3_5
  %da3_3 = fadd float %ld3_6, %ld3_7
  %da3_a = fadd float %da3_0, %da3_1
  %da3_b = fadd float %da3_2, %da3_3
  %tdot3 = fadd float %da3_a, %da3_b
  %mn3   = fdiv float %tss3, %Df
  %me3   = fadd float %mn3, %norm_eps
  %rt3   = call float @llvm.sqrt.f32(float %me3)
  %res3  = fdiv float %tdot3, %rt3
  %oi3   = add i64 72, %r64
  %po3   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %oi3
  store float %res3, ptr addrspace(1) %po3, align 4
  br i1 %cb4, label %st_b4, label %exit
st_b4:
  %ls4_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 64), align 4
  %ld4_0 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 72), align 4
  %ls4_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 65), align 4
  %ld4_1 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 73), align 4
  %ls4_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 66), align 4
  %ld4_2 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 74), align 4
  %ls4_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 67), align 4
  %ld4_3 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 75), align 4
  %ls4_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 68), align 4
  %ld4_4 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 76), align 4
  %ls4_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 69), align 4
  %ld4_5 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 77), align 4
  %ls4_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 70), align 4
  %ld4_6 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 78), align 4
  %ls4_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 71), align 4
  %ld4_7 = load float, ptr addrspace(3) getelementptr inbounds ([80 x float], ptr addrspace(3) @w6_lds_hc, i32 0, i32 79), align 4
  %sa4_0 = fadd float %ls4_0, %ls4_1
  %sa4_1 = fadd float %ls4_2, %ls4_3
  %sa4_2 = fadd float %ls4_4, %ls4_5
  %sa4_3 = fadd float %ls4_6, %ls4_7
  %sa4_a = fadd float %sa4_0, %sa4_1
  %sa4_b = fadd float %sa4_2, %sa4_3
  %tss4  = fadd float %sa4_a, %sa4_b
  %da4_0 = fadd float %ld4_0, %ld4_1
  %da4_1 = fadd float %ld4_2, %ld4_3
  %da4_2 = fadd float %ld4_4, %ld4_5
  %da4_3 = fadd float %ld4_6, %ld4_7
  %da4_a = fadd float %da4_0, %da4_1
  %da4_b = fadd float %da4_2, %da4_3
  %tdot4 = fadd float %da4_a, %da4_b
  %mn4   = fdiv float %tss4, %Df
  %me4   = fadd float %mn4, %norm_eps
  %rt4   = call float @llvm.sqrt.f32(float %me4)
  %res4  = fdiv float %tdot4, %rt4
  %oi4   = add i64 96, %r64
  %po4   = getelementptr inbounds float, ptr addrspace(1) %mixes_out_b, i64 %oi4
  store float %res4, ptr addrspace(1) %po4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_hc_sinkhorn_b_w32 — Batched Sinkhorn-20 for B=1..32 tokens in 1 launch!
; Grid: B WGs x 32 threads (1 WG per token!)
; ============================================================================
define amdgpu_kernel void @ds41_hc_sinkhorn_b_w32(
    ptr addrspace(1) noalias readonly %mixes_b,  ; [B, 24]
    ptr addrspace(1) noalias readonly %scale,    ; [3]
    ptr addrspace(1) noalias readonly %base,     ; [24]
    ptr addrspace(1) noalias %pre_out_b,         ; [B, 4]
    ptr addrspace(1) noalias %post_out_b,        ; [B, 4]
    ptr addrspace(1) noalias %comb_out_b,        ; [B, 16]
    float %hc_eps, i32 %iters) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %b    = call i32 @llvm.amdgcn.workgroup.id.x()
  %b64  = zext i32 %b to i64
  %m_o  = mul i64 %b64, 24
  %p_o  = shl i64 %b64, 2
  %c_o  = shl i64 %b64, 4
  %mixes    = getelementptr inbounds float, ptr addrspace(1) %mixes_b, i64 %m_o
  %pre_out  = getelementptr inbounds float, ptr addrspace(1) %pre_out_b, i64 %p_o
  %post_out = getelementptr inbounds float, ptr addrspace(1) %post_out_b, i64 %p_o
  %comb_out = getelementptr inbounds float, ptr addrspace(1) %comb_out_b, i64 %c_o

  %sc0  = load float, ptr addrspace(1) %scale, align 4
  %psc1 = getelementptr inbounds float, ptr addrspace(1) %scale, i64 1
  %sc1  = load float, ptr addrspace(1) %psc1, align 4
  %psc2 = getelementptr inbounds float, ptr addrspace(1) %scale, i64 2
  %sc2  = load float, ptr addrspace(1) %psc2, align 4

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
  %ppo = getelementptr inbounds float, ptr addrspace(1) %post_out, i64 %l4
  %ppo0 = getelementptr inbounds float, ptr addrspace(1) %post_out, i64 %l64
  store float %po, ptr addrspace(1) %ppo0, align 4
  br label %check_comb

check_comb:
  %k_cl = and i32 %lane, 15
  %k64  = zext i32 %k_cl to i64
  %k8   = add i64 %k64, 8
  %pmc  = getelementptr inbounds float, ptr addrspace(1) %mixes, i64 %k8
  %pbc  = getelementptr inbounds float, ptr addrspace(1) %base, i64 %k8
  %mc   = load float, ptr addrspace(1) %pmc, align 4
  %bc   = load float, ptr addrspace(1) %pbc, align 4
  %cv   = call float @llvm.fma.f32(float %mc, float %sc2, float %bc)

  %ci0  = bitcast float %cv to i32
  %mx1i = call i32 @llvm.amdgcn.ds.swizzle(i32 %ci0, i32 1055)
  %mx1f = bitcast i32 %mx1i to float
  %mx1  = call float @llvm.maxnum.f32(float %cv, float %mx1f)
  %mx1b = bitcast float %mx1 to i32
  %mx2i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mx1b, i32 2079)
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
  %pc = getelementptr inbounds float, ptr addrspace(1) %comb_out, i64 %k64
  store float %c_col, ptr addrspace(1) %pc, align 4
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_hc_post_b_w32 — Batched mHC Post-Mix for B=1..32 tokens in 1 launch!
; Grid: B * wgs_per_tok WGs x 256 threads (where wgs_per_tok = (D+255)/256)
; ============================================================================
define amdgpu_kernel void @ds41_hc_post_b_w32(
    ptr addrspace(1) noalias readonly %x_b,    ; [B, D]
    ptr addrspace(1) noalias readonly %res_b,  ; [B, 4, D]
    ptr addrspace(1) noalias readonly %post_b, ; [B, 4]
    ptr addrspace(1) noalias readonly %comb_b, ; [B, 16]
    ptr addrspace(1) noalias %out_b,           ; [B, 4, D]
    i32 %D, i32 %wgs_per_tok) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %b   = udiv i32 %gid, %wgs_per_tok
  %wg  = urem i32 %gid, %wgs_per_tok
  %base = shl i32 %wg, 8
  %d   = add i32 %base, %tid
  %ok  = icmp ult i32 %d, %D
  br i1 %ok, label %work, label %done

work:
  %b64  = zext i32 %b to i64
  %d64  = zext i32 %d to i64
  %D64  = zext i32 %D to i64
  %D4   = shl i64 %D64, 2
  %D2   = shl i64 %D64, 1
  %D3   = add i64 %D2, %D64
  %x_bo = mul i64 %b64, %D64
  %r_bo = mul i64 %b64, %D4
  %p_bo = shl i64 %b64, 2
  %c_bo = shl i64 %b64, 4

  %x    = getelementptr inbounds float, ptr addrspace(1) %x_b, i64 %x_bo
  %res  = getelementptr inbounds float, ptr addrspace(1) %res_b, i64 %r_bo
  %post = getelementptr inbounds float, ptr addrspace(1) %post_b, i64 %p_bo
  %comb = getelementptr inbounds float, ptr addrspace(1) %comb_b, i64 %c_bo
  %out  = getelementptr inbounds float, ptr addrspace(1) %out_b, i64 %r_bo

  %px  = getelementptr inbounds float, ptr addrspace(1) %x, i64 %d64
  %xv  = load float, ptr addrspace(1) %px, align 4
  %pr0 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %d64
  %o1  = add i64 %D64, %d64
  %pr1 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %o1
  %o2  = add i64 %D2, %d64
  %pr2 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %o2
  %o3  = add i64 %D3, %d64
  %pr3 = getelementptr inbounds float, ptr addrspace(1) %res, i64 %o3
  %r0  = load float, ptr addrspace(1) %pr0, align 4
  %r1  = load float, ptr addrspace(1) %pr1, align 4
  %r2  = load float, ptr addrspace(1) %pr2, align 4
  %r3  = load float, ptr addrspace(1) %pr3, align 4
  br label %dst_loop

dst_loop:
  %dst   = phi i32 [ 0, %work ], [ %dst_next, %dst_loop ]
  %dst64 = zext i32 %dst to i64
  %pp    = getelementptr inbounds float, ptr addrspace(1) %post, i64 %dst64
  %pv    = load float, ptr addrspace(1) %pp, align 4
  %a0    = fmul float %xv, %pv

  %pc0 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %dst64
  %c0  = load float, ptr addrspace(1) %pc0, align 4
  %a1  = call float @llvm.fma.f32(float %c0, float %r0, float %a0)
  %i1  = add i64 %dst64, 4
  %pc1 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %i1
  %c1  = load float, ptr addrspace(1) %pc1, align 4
  %a2  = call float @llvm.fma.f32(float %c1, float %r1, float %a1)
  %i2  = add i64 %dst64, 8
  %pc2 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %i2
  %c2  = load float, ptr addrspace(1) %pc2, align 4
  %a3  = call float @llvm.fma.f32(float %c2, float %r2, float %a2)
  %i3  = add i64 %dst64, 12
  %pc3 = getelementptr inbounds float, ptr addrspace(1) %comb, i64 %i3
  %c3  = load float, ptr addrspace(1) %pc3, align 4
  %a4  = call float @llvm.fma.f32(float %c3, float %r3, float %a3)

  %doff = mul i64 %dst64, %D64
  %oidx = add i64 %doff, %d64
  %po   = getelementptr inbounds float, ptr addrspace(1) %out, i64 %oidx
  store float %a4, ptr addrspace(1) %po, align 4

  %dst_next = add i32 %dst, 1
  %more = icmp ult i32 %dst_next, 4
  br i1 %more, label %dst_loop, label %done

done:
  ret void
}


; ============================================================================
; WAVE 6C — 2x-MLP MoE v2 + B2/B3/B5 v2 + Zero-Barrier Down Reduce + Batched RoPE
; ============================================================================

; ============================================================================
; ds41_moe_gu_swiglu_iq1m_v2_w32 — 2x Upfront MLP Prefetched Fused Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq1m_v2_w32(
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
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %accg = phi float [ 0.0, %prep ], [ %accg_1, %loop2 ]
  %accu = phi float [ 0.0, %prep ], [ %accu_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %bg0  = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bg1  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 56
  %bu0  = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %bu1  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 56
  %kb64 = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  ; Issue ALL 4 weight blocks upfront (4x DRAM MLP!) + x0, x1
  %psc0_g0 = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 48
  %sclo_g0 = load i32, ptr addrspace(1) %psc0_g0, align 4
  %psc4_g0 = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 52
  %schi_g0 = load i32, ptr addrspace(1) %psc4_g0, align 4
  %pqs_g0  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 %lane64
  %qs_g0   = load i8, ptr addrspace(1) %pqs_g0, align 1
  %pqh_g0  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 %qh_off64
  %qh_g0   = load i8, ptr addrspace(1) %pqh_g0, align 1
  %psc0_u0 = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 48
  %sclo_u0 = load i32, ptr addrspace(1) %psc0_u0, align 4
  %psc4_u0 = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 52
  %schi_u0 = load i32, ptr addrspace(1) %psc4_u0, align 4
  %pqs_u0  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 %lane64
  %qs_u0   = load i8, ptr addrspace(1) %pqs_u0, align 1
  %pqh_u0  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 %qh_off64
  %qh_u0   = load i8, ptr addrspace(1) %pqh_u0, align 1
  %psc0_g1 = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 48
  %sclo_g1 = load i32, ptr addrspace(1) %psc0_g1, align 4
  %psc4_g1 = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 52
  %schi_g1 = load i32, ptr addrspace(1) %psc4_g1, align 4
  %pqs_g1  = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 %lane64
  %qs_g1   = load i8, ptr addrspace(1) %pqs_g1, align 1
  %pqh_g1  = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 %qh_off64
  %qh_g1   = load i8, ptr addrspace(1) %pqh_g1, align 1
  %psc0_u1 = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 48
  %sclo_u1 = load i32, ptr addrspace(1) %psc0_u1, align 4
  %psc4_u1 = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 52
  %schi_u1 = load i32, ptr addrspace(1) %psc4_u1, align 4
  %pqs_u1  = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 %lane64
  %qs_u1   = load i8, ptr addrspace(1) %pqs_u1, align 1
  %pqh_u1  = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 %qh_off64
  %qh_u1   = load i8, ptr addrspace(1) %pqh_u1, align 1
  %xv0_x0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_x0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %xv1_x0 = load <4 x float>, ptr addrspace(1) %px4_x0, align 16
  %xe0_x0 = extractelement <4 x float> %xv0_x0, i32 0
  %xe1_x0 = extractelement <4 x float> %xv0_x0, i32 1
  %xe2_x0 = extractelement <4 x float> %xv0_x0, i32 2
  %xe3_x0 = extractelement <4 x float> %xv0_x0, i32 3
  %xe4_x0 = extractelement <4 x float> %xv1_x0, i32 0
  %xe5_x0 = extractelement <4 x float> %xv1_x0, i32 1
  %xe6_x0 = extractelement <4 x float> %xv1_x0, i32 2
  %xe7_x0 = extractelement <4 x float> %xv1_x0, i32 3
  %s01_x0 = fadd float %xe0_x0, %xe1_x0
  %s23_x0 = fadd float %xe2_x0, %xe3_x0
  %s45_x0 = fadd float %xe4_x0, %xe5_x0
  %s67_x0 = fadd float %xe6_x0, %xe7_x0
  %s03_x0 = fadd float %s01_x0, %s23_x0
  %s47_x0 = fadd float %s45_x0, %s67_x0
  %sx_x0  = fadd float %s03_x0, %s47_x0
  %xv0_x1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_x1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %xv1_x1 = load <4 x float>, ptr addrspace(1) %px4_x1, align 16
  %xe0_x1 = extractelement <4 x float> %xv0_x1, i32 0
  %xe1_x1 = extractelement <4 x float> %xv0_x1, i32 1
  %xe2_x1 = extractelement <4 x float> %xv0_x1, i32 2
  %xe3_x1 = extractelement <4 x float> %xv0_x1, i32 3
  %xe4_x1 = extractelement <4 x float> %xv1_x1, i32 0
  %xe5_x1 = extractelement <4 x float> %xv1_x1, i32 1
  %xe6_x1 = extractelement <4 x float> %xv1_x1, i32 2
  %xe7_x1 = extractelement <4 x float> %xv1_x1, i32 3
  %s01_x1 = fadd float %xe0_x1, %xe1_x1
  %s23_x1 = fadd float %xe2_x1, %xe3_x1
  %s45_x1 = fadd float %xe4_x1, %xe5_x1
  %s67_x1 = fadd float %xe6_x1, %xe7_x1
  %s03_x1 = fadd float %s01_x1, %s23_x1
  %s47_x1 = fadd float %s45_x1, %s67_x1
  %sx_x1  = fadd float %s03_x1, %s47_x1
  %qs32_g0 = zext i8 %qs_g0 to i32
  %qh32_g0 = zext i8 %qh_g0 to i32
  %qhh_g0  = shl i32 %qh32_g0, %qh_shift
  %qhm_g0  = and i32 %qhh_g0, 1792
  %gi_g0   = or i32 %qs32_g0, %qhm_g0
  %gi64_g0 = zext i32 %gi_g0 to i64
  %pg_g0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_g0
  %graw_g0 = load <4 x i32>, ptr addrspace(1) %pg_g0, align 16
  %gh_g0   = bitcast <4 x i32> %graw_g0 to <8 x half>
  %s0_g0   = trunc i32 %sclo_g0 to i16
  %s1r_g0  = lshr i32 %sclo_g0, 16
  %s1_g0   = trunc i32 %s1r_g0 to i16
  %s2_g0   = trunc i32 %schi_g0 to i16
  %s3r_g0  = lshr i32 %schi_g0, 16
  %s3_g0   = trunc i32 %s3r_g0 to i16
  %u0_g0   = lshr i16 %s0_g0, 12
  %u1a_g0  = lshr i16 %s1_g0, 8
  %u1_g0   = and i16 %u1a_g0, 240
  %u2a_g0  = lshr i16 %s2_g0, 4
  %u2_g0   = and i16 %u2a_g0, 3840
  %u3_g0   = and i16 %s3_g0, 61440
  %t01_g0  = or i16 %u0_g0, %u1_g0
  %t23_g0  = or i16 %u2_g0, %u3_g0
  %dfi_g0  = or i16 %t01_g0, %t23_g0
  %dfh_g0  = bitcast i16 %dfi_g0 to half
  %df_g0   = fpext half %dfh_g0 to float
  %scw_g0  = select i1 %use_hi, i32 %schi_g0, i32 %sclo_g0
  %scv_g0  = lshr i32 %scw_g0, %sc_wsh
  %scr_g0  = lshr i32 %scv_g0, %sc_sh
  %sc3_g0  = and i32 %scr_g0, 7
  %sc2_g0  = shl i32 %sc3_g0, 1
  %sco_g0  = or i32 %sc2_g0, 1
  %scf_g0  = uitofp i32 %sco_g0 to float
  %sc_g0   = fmul float %df_g0, %scf_g0
  %db_g0   = and i32 %qh32_g0, %d_mask
  %dn_g0   = icmp ne i32 %db_g0, 0
  %del_g0  = select i1 %dn_g0, float -1.250000e-01, float 1.250000e-01
  %wh0_g0 = extractelement <8 x half> %gh_g0, i32 0
  %wf0_g0 = fpext half %wh0_g0 to float
  %wh1_g0 = extractelement <8 x half> %gh_g0, i32 1
  %wf1_g0 = fpext half %wh1_g0 to float
  %wh2_g0 = extractelement <8 x half> %gh_g0, i32 2
  %wf2_g0 = fpext half %wh2_g0 to float
  %wh3_g0 = extractelement <8 x half> %gh_g0, i32 3
  %wf3_g0 = fpext half %wh3_g0 to float
  %wh4_g0 = extractelement <8 x half> %gh_g0, i32 4
  %wf4_g0 = fpext half %wh4_g0 to float
  %wh5_g0 = extractelement <8 x half> %gh_g0, i32 5
  %wf5_g0 = fpext half %wh5_g0 to float
  %wh6_g0 = extractelement <8 x half> %gh_g0, i32 6
  %wf6_g0 = fpext half %wh6_g0 to float
  %wh7_g0 = extractelement <8 x half> %gh_g0, i32 7
  %wf7_g0 = fpext half %wh7_g0 to float
  %pa0_dg0 = fmul float %wf0_g0, %xe0_x0
  %pb0_dg0 = fmul float %wf1_g0, %xe1_x0
  %pa1_dg0 = call float @llvm.fma.f32(float %wf2_g0, float %xe2_x0, float %pa0_dg0)
  %pb1_dg0 = call float @llvm.fma.f32(float %wf3_g0, float %xe3_x0, float %pb0_dg0)
  %pa2_dg0 = call float @llvm.fma.f32(float %wf4_g0, float %xe4_x0, float %pa1_dg0)
  %pb2_dg0 = call float @llvm.fma.f32(float %wf5_g0, float %xe5_x0, float %pb1_dg0)
  %pa3_dg0 = call float @llvm.fma.f32(float %wf6_g0, float %xe6_x0, float %pa2_dg0)
  %pb3_dg0 = call float @llvm.fma.f32(float %wf7_g0, float %xe7_x0, float %pb2_dg0)
  %dq_dg0  = fadd float %pa3_dg0, %pb3_dg0
  %dot_dg0 = call float @llvm.fma.f32(float %del_g0, float %sx_x0, float %dq_dg0)
  %accg_0 = call float @llvm.fma.f32(float %sc_g0, float %dot_dg0, float %accg)
  %qs32_u0 = zext i8 %qs_u0 to i32
  %qh32_u0 = zext i8 %qh_u0 to i32
  %qhh_u0  = shl i32 %qh32_u0, %qh_shift
  %qhm_u0  = and i32 %qhh_u0, 1792
  %gi_u0   = or i32 %qs32_u0, %qhm_u0
  %gi64_u0 = zext i32 %gi_u0 to i64
  %pg_u0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_u0
  %graw_u0 = load <4 x i32>, ptr addrspace(1) %pg_u0, align 16
  %gh_u0   = bitcast <4 x i32> %graw_u0 to <8 x half>
  %s0_u0   = trunc i32 %sclo_u0 to i16
  %s1r_u0  = lshr i32 %sclo_u0, 16
  %s1_u0   = trunc i32 %s1r_u0 to i16
  %s2_u0   = trunc i32 %schi_u0 to i16
  %s3r_u0  = lshr i32 %schi_u0, 16
  %s3_u0   = trunc i32 %s3r_u0 to i16
  %u0_u0   = lshr i16 %s0_u0, 12
  %u1a_u0  = lshr i16 %s1_u0, 8
  %u1_u0   = and i16 %u1a_u0, 240
  %u2a_u0  = lshr i16 %s2_u0, 4
  %u2_u0   = and i16 %u2a_u0, 3840
  %u3_u0   = and i16 %s3_u0, 61440
  %t01_u0  = or i16 %u0_u0, %u1_u0
  %t23_u0  = or i16 %u2_u0, %u3_u0
  %dfi_u0  = or i16 %t01_u0, %t23_u0
  %dfh_u0  = bitcast i16 %dfi_u0 to half
  %df_u0   = fpext half %dfh_u0 to float
  %scw_u0  = select i1 %use_hi, i32 %schi_u0, i32 %sclo_u0
  %scv_u0  = lshr i32 %scw_u0, %sc_wsh
  %scr_u0  = lshr i32 %scv_u0, %sc_sh
  %sc3_u0  = and i32 %scr_u0, 7
  %sc2_u0  = shl i32 %sc3_u0, 1
  %sco_u0  = or i32 %sc2_u0, 1
  %scf_u0  = uitofp i32 %sco_u0 to float
  %sc_u0   = fmul float %df_u0, %scf_u0
  %db_u0   = and i32 %qh32_u0, %d_mask
  %dn_u0   = icmp ne i32 %db_u0, 0
  %del_u0  = select i1 %dn_u0, float -1.250000e-01, float 1.250000e-01
  %wh0_u0 = extractelement <8 x half> %gh_u0, i32 0
  %wf0_u0 = fpext half %wh0_u0 to float
  %wh1_u0 = extractelement <8 x half> %gh_u0, i32 1
  %wf1_u0 = fpext half %wh1_u0 to float
  %wh2_u0 = extractelement <8 x half> %gh_u0, i32 2
  %wf2_u0 = fpext half %wh2_u0 to float
  %wh3_u0 = extractelement <8 x half> %gh_u0, i32 3
  %wf3_u0 = fpext half %wh3_u0 to float
  %wh4_u0 = extractelement <8 x half> %gh_u0, i32 4
  %wf4_u0 = fpext half %wh4_u0 to float
  %wh5_u0 = extractelement <8 x half> %gh_u0, i32 5
  %wf5_u0 = fpext half %wh5_u0 to float
  %wh6_u0 = extractelement <8 x half> %gh_u0, i32 6
  %wf6_u0 = fpext half %wh6_u0 to float
  %wh7_u0 = extractelement <8 x half> %gh_u0, i32 7
  %wf7_u0 = fpext half %wh7_u0 to float
  %pa0_du0 = fmul float %wf0_u0, %xe0_x0
  %pb0_du0 = fmul float %wf1_u0, %xe1_x0
  %pa1_du0 = call float @llvm.fma.f32(float %wf2_u0, float %xe2_x0, float %pa0_du0)
  %pb1_du0 = call float @llvm.fma.f32(float %wf3_u0, float %xe3_x0, float %pb0_du0)
  %pa2_du0 = call float @llvm.fma.f32(float %wf4_u0, float %xe4_x0, float %pa1_du0)
  %pb2_du0 = call float @llvm.fma.f32(float %wf5_u0, float %xe5_x0, float %pb1_du0)
  %pa3_du0 = call float @llvm.fma.f32(float %wf6_u0, float %xe6_x0, float %pa2_du0)
  %pb3_du0 = call float @llvm.fma.f32(float %wf7_u0, float %xe7_x0, float %pb2_du0)
  %dq_du0  = fadd float %pa3_du0, %pb3_du0
  %dot_du0 = call float @llvm.fma.f32(float %del_u0, float %sx_x0, float %dq_du0)
  %accu_0 = call float @llvm.fma.f32(float %sc_u0, float %dot_du0, float %accu)
  %qs32_g1 = zext i8 %qs_g1 to i32
  %qh32_g1 = zext i8 %qh_g1 to i32
  %qhh_g1  = shl i32 %qh32_g1, %qh_shift
  %qhm_g1  = and i32 %qhh_g1, 1792
  %gi_g1   = or i32 %qs32_g1, %qhm_g1
  %gi64_g1 = zext i32 %gi_g1 to i64
  %pg_g1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_g1
  %graw_g1 = load <4 x i32>, ptr addrspace(1) %pg_g1, align 16
  %gh_g1   = bitcast <4 x i32> %graw_g1 to <8 x half>
  %s0_g1   = trunc i32 %sclo_g1 to i16
  %s1r_g1  = lshr i32 %sclo_g1, 16
  %s1_g1   = trunc i32 %s1r_g1 to i16
  %s2_g1   = trunc i32 %schi_g1 to i16
  %s3r_g1  = lshr i32 %schi_g1, 16
  %s3_g1   = trunc i32 %s3r_g1 to i16
  %u0_g1   = lshr i16 %s0_g1, 12
  %u1a_g1  = lshr i16 %s1_g1, 8
  %u1_g1   = and i16 %u1a_g1, 240
  %u2a_g1  = lshr i16 %s2_g1, 4
  %u2_g1   = and i16 %u2a_g1, 3840
  %u3_g1   = and i16 %s3_g1, 61440
  %t01_g1  = or i16 %u0_g1, %u1_g1
  %t23_g1  = or i16 %u2_g1, %u3_g1
  %dfi_g1  = or i16 %t01_g1, %t23_g1
  %dfh_g1  = bitcast i16 %dfi_g1 to half
  %df_g1   = fpext half %dfh_g1 to float
  %scw_g1  = select i1 %use_hi, i32 %schi_g1, i32 %sclo_g1
  %scv_g1  = lshr i32 %scw_g1, %sc_wsh
  %scr_g1  = lshr i32 %scv_g1, %sc_sh
  %sc3_g1  = and i32 %scr_g1, 7
  %sc2_g1  = shl i32 %sc3_g1, 1
  %sco_g1  = or i32 %sc2_g1, 1
  %scf_g1  = uitofp i32 %sco_g1 to float
  %sc_g1   = fmul float %df_g1, %scf_g1
  %db_g1   = and i32 %qh32_g1, %d_mask
  %dn_g1   = icmp ne i32 %db_g1, 0
  %del_g1  = select i1 %dn_g1, float -1.250000e-01, float 1.250000e-01
  %wh0_g1 = extractelement <8 x half> %gh_g1, i32 0
  %wf0_g1 = fpext half %wh0_g1 to float
  %wh1_g1 = extractelement <8 x half> %gh_g1, i32 1
  %wf1_g1 = fpext half %wh1_g1 to float
  %wh2_g1 = extractelement <8 x half> %gh_g1, i32 2
  %wf2_g1 = fpext half %wh2_g1 to float
  %wh3_g1 = extractelement <8 x half> %gh_g1, i32 3
  %wf3_g1 = fpext half %wh3_g1 to float
  %wh4_g1 = extractelement <8 x half> %gh_g1, i32 4
  %wf4_g1 = fpext half %wh4_g1 to float
  %wh5_g1 = extractelement <8 x half> %gh_g1, i32 5
  %wf5_g1 = fpext half %wh5_g1 to float
  %wh6_g1 = extractelement <8 x half> %gh_g1, i32 6
  %wf6_g1 = fpext half %wh6_g1 to float
  %wh7_g1 = extractelement <8 x half> %gh_g1, i32 7
  %wf7_g1 = fpext half %wh7_g1 to float
  %pa0_dg1 = fmul float %wf0_g1, %xe0_x1
  %pb0_dg1 = fmul float %wf1_g1, %xe1_x1
  %pa1_dg1 = call float @llvm.fma.f32(float %wf2_g1, float %xe2_x1, float %pa0_dg1)
  %pb1_dg1 = call float @llvm.fma.f32(float %wf3_g1, float %xe3_x1, float %pb0_dg1)
  %pa2_dg1 = call float @llvm.fma.f32(float %wf4_g1, float %xe4_x1, float %pa1_dg1)
  %pb2_dg1 = call float @llvm.fma.f32(float %wf5_g1, float %xe5_x1, float %pb1_dg1)
  %pa3_dg1 = call float @llvm.fma.f32(float %wf6_g1, float %xe6_x1, float %pa2_dg1)
  %pb3_dg1 = call float @llvm.fma.f32(float %wf7_g1, float %xe7_x1, float %pb2_dg1)
  %dq_dg1  = fadd float %pa3_dg1, %pb3_dg1
  %dot_dg1 = call float @llvm.fma.f32(float %del_g1, float %sx_x1, float %dq_dg1)
  %accg_1 = call float @llvm.fma.f32(float %sc_g1, float %dot_dg1, float %accg_0)
  %qs32_u1 = zext i8 %qs_u1 to i32
  %qh32_u1 = zext i8 %qh_u1 to i32
  %qhh_u1  = shl i32 %qh32_u1, %qh_shift
  %qhm_u1  = and i32 %qhh_u1, 1792
  %gi_u1   = or i32 %qs32_u1, %qhm_u1
  %gi64_u1 = zext i32 %gi_u1 to i64
  %pg_u1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_u1
  %graw_u1 = load <4 x i32>, ptr addrspace(1) %pg_u1, align 16
  %gh_u1   = bitcast <4 x i32> %graw_u1 to <8 x half>
  %s0_u1   = trunc i32 %sclo_u1 to i16
  %s1r_u1  = lshr i32 %sclo_u1, 16
  %s1_u1   = trunc i32 %s1r_u1 to i16
  %s2_u1   = trunc i32 %schi_u1 to i16
  %s3r_u1  = lshr i32 %schi_u1, 16
  %s3_u1   = trunc i32 %s3r_u1 to i16
  %u0_u1   = lshr i16 %s0_u1, 12
  %u1a_u1  = lshr i16 %s1_u1, 8
  %u1_u1   = and i16 %u1a_u1, 240
  %u2a_u1  = lshr i16 %s2_u1, 4
  %u2_u1   = and i16 %u2a_u1, 3840
  %u3_u1   = and i16 %s3_u1, 61440
  %t01_u1  = or i16 %u0_u1, %u1_u1
  %t23_u1  = or i16 %u2_u1, %u3_u1
  %dfi_u1  = or i16 %t01_u1, %t23_u1
  %dfh_u1  = bitcast i16 %dfi_u1 to half
  %df_u1   = fpext half %dfh_u1 to float
  %scw_u1  = select i1 %use_hi, i32 %schi_u1, i32 %sclo_u1
  %scv_u1  = lshr i32 %scw_u1, %sc_wsh
  %scr_u1  = lshr i32 %scv_u1, %sc_sh
  %sc3_u1  = and i32 %scr_u1, 7
  %sc2_u1  = shl i32 %sc3_u1, 1
  %sco_u1  = or i32 %sc2_u1, 1
  %scf_u1  = uitofp i32 %sco_u1 to float
  %sc_u1   = fmul float %df_u1, %scf_u1
  %db_u1   = and i32 %qh32_u1, %d_mask
  %dn_u1   = icmp ne i32 %db_u1, 0
  %del_u1  = select i1 %dn_u1, float -1.250000e-01, float 1.250000e-01
  %wh0_u1 = extractelement <8 x half> %gh_u1, i32 0
  %wf0_u1 = fpext half %wh0_u1 to float
  %wh1_u1 = extractelement <8 x half> %gh_u1, i32 1
  %wf1_u1 = fpext half %wh1_u1 to float
  %wh2_u1 = extractelement <8 x half> %gh_u1, i32 2
  %wf2_u1 = fpext half %wh2_u1 to float
  %wh3_u1 = extractelement <8 x half> %gh_u1, i32 3
  %wf3_u1 = fpext half %wh3_u1 to float
  %wh4_u1 = extractelement <8 x half> %gh_u1, i32 4
  %wf4_u1 = fpext half %wh4_u1 to float
  %wh5_u1 = extractelement <8 x half> %gh_u1, i32 5
  %wf5_u1 = fpext half %wh5_u1 to float
  %wh6_u1 = extractelement <8 x half> %gh_u1, i32 6
  %wf6_u1 = fpext half %wh6_u1 to float
  %wh7_u1 = extractelement <8 x half> %gh_u1, i32 7
  %wf7_u1 = fpext half %wh7_u1 to float
  %pa0_du1 = fmul float %wf0_u1, %xe0_x1
  %pb0_du1 = fmul float %wf1_u1, %xe1_x1
  %pa1_du1 = call float @llvm.fma.f32(float %wf2_u1, float %xe2_x1, float %pa0_du1)
  %pb1_du1 = call float @llvm.fma.f32(float %wf3_u1, float %xe3_x1, float %pb0_du1)
  %pa2_du1 = call float @llvm.fma.f32(float %wf4_u1, float %xe4_x1, float %pa1_du1)
  %pb2_du1 = call float @llvm.fma.f32(float %wf5_u1, float %xe5_x1, float %pb1_du1)
  %pa3_du1 = call float @llvm.fma.f32(float %wf6_u1, float %xe6_x1, float %pa2_du1)
  %pb3_du1 = call float @llvm.fma.f32(float %wf7_u1, float %xe7_x1, float %pb2_du1)
  %dq_du1  = fadd float %pa3_du1, %pb3_du1
  %dot_du1 = call float @llvm.fma.f32(float %del_u1, float %sx_x1, float %dq_du1)
  %accu_1 = call float @llvm.fma.f32(float %sc_u1, float %dot_du1, float %accu_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %ag_t = phi float [ 0.0, %prep ], [ %accg_1, %loop2 ]
  %au_t = phi float [ 0.0, %prep ], [ %accu_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 56
  %bgt  = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %bot
  %but  = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kbt
  %psc0_gt = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 48
  %sclo_gt = load i32, ptr addrspace(1) %psc0_gt, align 4
  %psc4_gt = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 52
  %schi_gt = load i32, ptr addrspace(1) %psc4_gt, align 4
  %pqs_gt  = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 %lane64
  %qs_gt   = load i8, ptr addrspace(1) %pqs_gt, align 1
  %pqh_gt  = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 %qh_off64
  %qh_gt   = load i8, ptr addrspace(1) %pqh_gt, align 1
  %psc0_ut = getelementptr inbounds i8, ptr addrspace(1) %but, i64 48
  %sclo_ut = load i32, ptr addrspace(1) %psc0_ut, align 4
  %psc4_ut = getelementptr inbounds i8, ptr addrspace(1) %but, i64 52
  %schi_ut = load i32, ptr addrspace(1) %psc4_ut, align 4
  %pqs_ut  = getelementptr inbounds i8, ptr addrspace(1) %but, i64 %lane64
  %qs_ut   = load i8, ptr addrspace(1) %pqs_ut, align 1
  %pqh_ut  = getelementptr inbounds i8, ptr addrspace(1) %but, i64 %qh_off64
  %qh_ut   = load i8, ptr addrspace(1) %pqh_ut, align 1
  %xv0_xt = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_xt = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %xv1_xt = load <4 x float>, ptr addrspace(1) %px4_xt, align 16
  %xe0_xt = extractelement <4 x float> %xv0_xt, i32 0
  %xe1_xt = extractelement <4 x float> %xv0_xt, i32 1
  %xe2_xt = extractelement <4 x float> %xv0_xt, i32 2
  %xe3_xt = extractelement <4 x float> %xv0_xt, i32 3
  %xe4_xt = extractelement <4 x float> %xv1_xt, i32 0
  %xe5_xt = extractelement <4 x float> %xv1_xt, i32 1
  %xe6_xt = extractelement <4 x float> %xv1_xt, i32 2
  %xe7_xt = extractelement <4 x float> %xv1_xt, i32 3
  %s01_xt = fadd float %xe0_xt, %xe1_xt
  %s23_xt = fadd float %xe2_xt, %xe3_xt
  %s45_xt = fadd float %xe4_xt, %xe5_xt
  %s67_xt = fadd float %xe6_xt, %xe7_xt
  %s03_xt = fadd float %s01_xt, %s23_xt
  %s47_xt = fadd float %s45_xt, %s67_xt
  %sx_xt  = fadd float %s03_xt, %s47_xt
  %qs32_gt = zext i8 %qs_gt to i32
  %qh32_gt = zext i8 %qh_gt to i32
  %qhh_gt  = shl i32 %qh32_gt, %qh_shift
  %qhm_gt  = and i32 %qhh_gt, 1792
  %gi_gt   = or i32 %qs32_gt, %qhm_gt
  %gi64_gt = zext i32 %gi_gt to i64
  %pg_gt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_gt
  %graw_gt = load <4 x i32>, ptr addrspace(1) %pg_gt, align 16
  %gh_gt   = bitcast <4 x i32> %graw_gt to <8 x half>
  %s0_gt   = trunc i32 %sclo_gt to i16
  %s1r_gt  = lshr i32 %sclo_gt, 16
  %s1_gt   = trunc i32 %s1r_gt to i16
  %s2_gt   = trunc i32 %schi_gt to i16
  %s3r_gt  = lshr i32 %schi_gt, 16
  %s3_gt   = trunc i32 %s3r_gt to i16
  %u0_gt   = lshr i16 %s0_gt, 12
  %u1a_gt  = lshr i16 %s1_gt, 8
  %u1_gt   = and i16 %u1a_gt, 240
  %u2a_gt  = lshr i16 %s2_gt, 4
  %u2_gt   = and i16 %u2a_gt, 3840
  %u3_gt   = and i16 %s3_gt, 61440
  %t01_gt  = or i16 %u0_gt, %u1_gt
  %t23_gt  = or i16 %u2_gt, %u3_gt
  %dfi_gt  = or i16 %t01_gt, %t23_gt
  %dfh_gt  = bitcast i16 %dfi_gt to half
  %df_gt   = fpext half %dfh_gt to float
  %scw_gt  = select i1 %use_hi, i32 %schi_gt, i32 %sclo_gt
  %scv_gt  = lshr i32 %scw_gt, %sc_wsh
  %scr_gt  = lshr i32 %scv_gt, %sc_sh
  %sc3_gt  = and i32 %scr_gt, 7
  %sc2_gt  = shl i32 %sc3_gt, 1
  %sco_gt  = or i32 %sc2_gt, 1
  %scf_gt  = uitofp i32 %sco_gt to float
  %sc_gt   = fmul float %df_gt, %scf_gt
  %db_gt   = and i32 %qh32_gt, %d_mask
  %dn_gt   = icmp ne i32 %db_gt, 0
  %del_gt  = select i1 %dn_gt, float -1.250000e-01, float 1.250000e-01
  %wh0_gt = extractelement <8 x half> %gh_gt, i32 0
  %wf0_gt = fpext half %wh0_gt to float
  %wh1_gt = extractelement <8 x half> %gh_gt, i32 1
  %wf1_gt = fpext half %wh1_gt to float
  %wh2_gt = extractelement <8 x half> %gh_gt, i32 2
  %wf2_gt = fpext half %wh2_gt to float
  %wh3_gt = extractelement <8 x half> %gh_gt, i32 3
  %wf3_gt = fpext half %wh3_gt to float
  %wh4_gt = extractelement <8 x half> %gh_gt, i32 4
  %wf4_gt = fpext half %wh4_gt to float
  %wh5_gt = extractelement <8 x half> %gh_gt, i32 5
  %wf5_gt = fpext half %wh5_gt to float
  %wh6_gt = extractelement <8 x half> %gh_gt, i32 6
  %wf6_gt = fpext half %wh6_gt to float
  %wh7_gt = extractelement <8 x half> %gh_gt, i32 7
  %wf7_gt = fpext half %wh7_gt to float
  %pa0_dgt = fmul float %wf0_gt, %xe0_xt
  %pb0_dgt = fmul float %wf1_gt, %xe1_xt
  %pa1_dgt = call float @llvm.fma.f32(float %wf2_gt, float %xe2_xt, float %pa0_dgt)
  %pb1_dgt = call float @llvm.fma.f32(float %wf3_gt, float %xe3_xt, float %pb0_dgt)
  %pa2_dgt = call float @llvm.fma.f32(float %wf4_gt, float %xe4_xt, float %pa1_dgt)
  %pb2_dgt = call float @llvm.fma.f32(float %wf5_gt, float %xe5_xt, float %pb1_dgt)
  %pa3_dgt = call float @llvm.fma.f32(float %wf6_gt, float %xe6_xt, float %pa2_dgt)
  %pb3_dgt = call float @llvm.fma.f32(float %wf7_gt, float %xe7_xt, float %pb2_dgt)
  %dq_dgt  = fadd float %pa3_dgt, %pb3_dgt
  %dot_dgt = call float @llvm.fma.f32(float %del_gt, float %sx_xt, float %dq_dgt)
  %ag_f = call float @llvm.fma.f32(float %sc_gt, float %dot_dgt, float %ag_t)
  %qs32_ut = zext i8 %qs_ut to i32
  %qh32_ut = zext i8 %qh_ut to i32
  %qhh_ut  = shl i32 %qh32_ut, %qh_shift
  %qhm_ut  = and i32 %qhh_ut, 1792
  %gi_ut   = or i32 %qs32_ut, %qhm_ut
  %gi64_ut = zext i32 %gi_ut to i64
  %pg_ut   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_ut
  %graw_ut = load <4 x i32>, ptr addrspace(1) %pg_ut, align 16
  %gh_ut   = bitcast <4 x i32> %graw_ut to <8 x half>
  %s0_ut   = trunc i32 %sclo_ut to i16
  %s1r_ut  = lshr i32 %sclo_ut, 16
  %s1_ut   = trunc i32 %s1r_ut to i16
  %s2_ut   = trunc i32 %schi_ut to i16
  %s3r_ut  = lshr i32 %schi_ut, 16
  %s3_ut   = trunc i32 %s3r_ut to i16
  %u0_ut   = lshr i16 %s0_ut, 12
  %u1a_ut  = lshr i16 %s1_ut, 8
  %u1_ut   = and i16 %u1a_ut, 240
  %u2a_ut  = lshr i16 %s2_ut, 4
  %u2_ut   = and i16 %u2a_ut, 3840
  %u3_ut   = and i16 %s3_ut, 61440
  %t01_ut  = or i16 %u0_ut, %u1_ut
  %t23_ut  = or i16 %u2_ut, %u3_ut
  %dfi_ut  = or i16 %t01_ut, %t23_ut
  %dfh_ut  = bitcast i16 %dfi_ut to half
  %df_ut   = fpext half %dfh_ut to float
  %scw_ut  = select i1 %use_hi, i32 %schi_ut, i32 %sclo_ut
  %scv_ut  = lshr i32 %scw_ut, %sc_wsh
  %scr_ut  = lshr i32 %scv_ut, %sc_sh
  %sc3_ut  = and i32 %scr_ut, 7
  %sc2_ut  = shl i32 %sc3_ut, 1
  %sco_ut  = or i32 %sc2_ut, 1
  %scf_ut  = uitofp i32 %sco_ut to float
  %sc_ut   = fmul float %df_ut, %scf_ut
  %db_ut   = and i32 %qh32_ut, %d_mask
  %dn_ut   = icmp ne i32 %db_ut, 0
  %del_ut  = select i1 %dn_ut, float -1.250000e-01, float 1.250000e-01
  %wh0_ut = extractelement <8 x half> %gh_ut, i32 0
  %wf0_ut = fpext half %wh0_ut to float
  %wh1_ut = extractelement <8 x half> %gh_ut, i32 1
  %wf1_ut = fpext half %wh1_ut to float
  %wh2_ut = extractelement <8 x half> %gh_ut, i32 2
  %wf2_ut = fpext half %wh2_ut to float
  %wh3_ut = extractelement <8 x half> %gh_ut, i32 3
  %wf3_ut = fpext half %wh3_ut to float
  %wh4_ut = extractelement <8 x half> %gh_ut, i32 4
  %wf4_ut = fpext half %wh4_ut to float
  %wh5_ut = extractelement <8 x half> %gh_ut, i32 5
  %wf5_ut = fpext half %wh5_ut to float
  %wh6_ut = extractelement <8 x half> %gh_ut, i32 6
  %wf6_ut = fpext half %wh6_ut to float
  %wh7_ut = extractelement <8 x half> %gh_ut, i32 7
  %wf7_ut = fpext half %wh7_ut to float
  %pa0_dut = fmul float %wf0_ut, %xe0_xt
  %pb0_dut = fmul float %wf1_ut, %xe1_xt
  %pa1_dut = call float @llvm.fma.f32(float %wf2_ut, float %xe2_xt, float %pa0_dut)
  %pb1_dut = call float @llvm.fma.f32(float %wf3_ut, float %xe3_xt, float %pb0_dut)
  %pa2_dut = call float @llvm.fma.f32(float %wf4_ut, float %xe4_xt, float %pa1_dut)
  %pb2_dut = call float @llvm.fma.f32(float %wf5_ut, float %xe5_xt, float %pb1_dut)
  %pa3_dut = call float @llvm.fma.f32(float %wf6_ut, float %xe6_xt, float %pa2_dut)
  %pb3_dut = call float @llvm.fma.f32(float %wf7_ut, float %xe7_xt, float %pb2_dut)
  %dq_dut  = fadd float %pa3_dut, %pb3_dut
  %dot_dut = call float @llvm.fma.f32(float %del_ut, float %sx_xt, float %dq_dut)
  %au_f = call float @llvm.fma.f32(float %sc_ut, float %dot_dut, float %au_t)
  br label %reduce

reduce:
  %ag_r = phi float [ %ag_t, %chk_t ], [ %ag_f, %tail ]
  %au_r = phi float [ %au_t, %chk_t ], [ %au_f, %tail ]
  %g0   = call float @w4_wave32_sum(float %ag_r)
  %u0   = call float @w4_wave32_sum(float %au_r)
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


; ============================================================================
; ds41_moe_down_iq1m_v2_w32 — True 2x Upfront MLP Prefetched Fused Down+Reduce!
; ============================================================================
define amdgpu_kernel void @ds41_moe_down_iq1m_v2_w32(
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
  ; Issue BOTH blocks' weight loads upfront before dependent LUT loads!
  %psc0_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 48
  %sclo_b0 = load i32, ptr addrspace(1) %psc0_b0, align 4
  %psc4_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 52
  %schi_b0 = load i32, ptr addrspace(1) %psc4_b0, align 4
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lane64
  %qs_b0   = load i8, ptr addrspace(1) %pqs_b0, align 1
  %pqh_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_off64
  %qh_b0   = load i8, ptr addrspace(1) %pqh_b0, align 1
  %psc0_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 48
  %sclo_b1 = load i32, ptr addrspace(1) %psc0_b1, align 4
  %psc4_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 52
  %schi_b1 = load i32, ptr addrspace(1) %psc4_b1, align 4
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lane64
  %qs_b1   = load i8, ptr addrspace(1) %pqs_b1, align 1
  %pqh_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_off64
  %qh_b1   = load i8, ptr addrspace(1) %pqh_b1, align 1
  %xv0_x0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_x0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %xv1_x0 = load <4 x float>, ptr addrspace(1) %px4_x0, align 16
  %xe0_x0 = extractelement <4 x float> %xv0_x0, i32 0
  %xe1_x0 = extractelement <4 x float> %xv0_x0, i32 1
  %xe2_x0 = extractelement <4 x float> %xv0_x0, i32 2
  %xe3_x0 = extractelement <4 x float> %xv0_x0, i32 3
  %xe4_x0 = extractelement <4 x float> %xv1_x0, i32 0
  %xe5_x0 = extractelement <4 x float> %xv1_x0, i32 1
  %xe6_x0 = extractelement <4 x float> %xv1_x0, i32 2
  %xe7_x0 = extractelement <4 x float> %xv1_x0, i32 3
  %s01_x0 = fadd float %xe0_x0, %xe1_x0
  %s23_x0 = fadd float %xe2_x0, %xe3_x0
  %s45_x0 = fadd float %xe4_x0, %xe5_x0
  %s67_x0 = fadd float %xe6_x0, %xe7_x0
  %s03_x0 = fadd float %s01_x0, %s23_x0
  %s47_x0 = fadd float %s45_x0, %s67_x0
  %sx_x0  = fadd float %s03_x0, %s47_x0
  %xv0_x1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_x1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %xv1_x1 = load <4 x float>, ptr addrspace(1) %px4_x1, align 16
  %xe0_x1 = extractelement <4 x float> %xv0_x1, i32 0
  %xe1_x1 = extractelement <4 x float> %xv0_x1, i32 1
  %xe2_x1 = extractelement <4 x float> %xv0_x1, i32 2
  %xe3_x1 = extractelement <4 x float> %xv0_x1, i32 3
  %xe4_x1 = extractelement <4 x float> %xv1_x1, i32 0
  %xe5_x1 = extractelement <4 x float> %xv1_x1, i32 1
  %xe6_x1 = extractelement <4 x float> %xv1_x1, i32 2
  %xe7_x1 = extractelement <4 x float> %xv1_x1, i32 3
  %s01_x1 = fadd float %xe0_x1, %xe1_x1
  %s23_x1 = fadd float %xe2_x1, %xe3_x1
  %s45_x1 = fadd float %xe4_x1, %xe5_x1
  %s67_x1 = fadd float %xe6_x1, %xe7_x1
  %s03_x1 = fadd float %s01_x1, %s23_x1
  %s47_x1 = fadd float %s45_x1, %s67_x1
  %sx_x1  = fadd float %s03_x1, %s47_x1
  %qs32_b0 = zext i8 %qs_b0 to i32
  %qh32_b0 = zext i8 %qh_b0 to i32
  %qhh_b0  = shl i32 %qh32_b0, %qh_shift
  %qhm_b0  = and i32 %qhh_b0, 1792
  %gi_b0   = or i32 %qs32_b0, %qhm_b0
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %gh_b0   = bitcast <4 x i32> %graw_b0 to <8 x half>
  %s0_b0   = trunc i32 %sclo_b0 to i16
  %s1r_b0  = lshr i32 %sclo_b0, 16
  %s1_b0   = trunc i32 %s1r_b0 to i16
  %s2_b0   = trunc i32 %schi_b0 to i16
  %s3r_b0  = lshr i32 %schi_b0, 16
  %s3_b0   = trunc i32 %s3r_b0 to i16
  %u0_b0   = lshr i16 %s0_b0, 12
  %u1a_b0  = lshr i16 %s1_b0, 8
  %u1_b0   = and i16 %u1a_b0, 240
  %u2a_b0  = lshr i16 %s2_b0, 4
  %u2_b0   = and i16 %u2a_b0, 3840
  %u3_b0   = and i16 %s3_b0, 61440
  %t01_b0  = or i16 %u0_b0, %u1_b0
  %t23_b0  = or i16 %u2_b0, %u3_b0
  %dfi_b0  = or i16 %t01_b0, %t23_b0
  %dfh_b0  = bitcast i16 %dfi_b0 to half
  %df_b0   = fpext half %dfh_b0 to float
  %scw_b0  = select i1 %use_hi, i32 %schi_b0, i32 %sclo_b0
  %scv_b0  = lshr i32 %scw_b0, %sc_wsh
  %scr_b0  = lshr i32 %scv_b0, %sc_sh
  %sc3_b0  = and i32 %scr_b0, 7
  %sc2_b0  = shl i32 %sc3_b0, 1
  %sco_b0  = or i32 %sc2_b0, 1
  %scf_b0  = uitofp i32 %sco_b0 to float
  %sc_b0   = fmul float %df_b0, %scf_b0
  %db_b0   = and i32 %qh32_b0, %d_mask
  %dn_b0   = icmp ne i32 %db_b0, 0
  %del_b0  = select i1 %dn_b0, float -1.250000e-01, float 1.250000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %pa0_d0 = fmul float %wf0_b0, %xe0_x0
  %pb0_d0 = fmul float %wf1_b0, %xe1_x0
  %pa1_d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_x0, float %pa0_d0)
  %pb1_d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_x0, float %pb0_d0)
  %pa2_d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_x0, float %pa1_d0)
  %pb2_d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_x0, float %pb1_d0)
  %pa3_d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_x0, float %pa2_d0)
  %pb3_d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_x0, float %pb2_d0)
  %dq_d0  = fadd float %pa3_d0, %pb3_d0
  %dot_d0 = call float @llvm.fma.f32(float %del_b0, float %sx_x0, float %dq_d0)
  %acc2_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_d0, float %acc2)
  %qs32_b1 = zext i8 %qs_b1 to i32
  %qh32_b1 = zext i8 %qh_b1 to i32
  %qhh_b1  = shl i32 %qh32_b1, %qh_shift
  %qhm_b1  = and i32 %qhh_b1, 1792
  %gi_b1   = or i32 %qs32_b1, %qhm_b1
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %gh_b1   = bitcast <4 x i32> %graw_b1 to <8 x half>
  %s0_b1   = trunc i32 %sclo_b1 to i16
  %s1r_b1  = lshr i32 %sclo_b1, 16
  %s1_b1   = trunc i32 %s1r_b1 to i16
  %s2_b1   = trunc i32 %schi_b1 to i16
  %s3r_b1  = lshr i32 %schi_b1, 16
  %s3_b1   = trunc i32 %s3r_b1 to i16
  %u0_b1   = lshr i16 %s0_b1, 12
  %u1a_b1  = lshr i16 %s1_b1, 8
  %u1_b1   = and i16 %u1a_b1, 240
  %u2a_b1  = lshr i16 %s2_b1, 4
  %u2_b1   = and i16 %u2a_b1, 3840
  %u3_b1   = and i16 %s3_b1, 61440
  %t01_b1  = or i16 %u0_b1, %u1_b1
  %t23_b1  = or i16 %u2_b1, %u3_b1
  %dfi_b1  = or i16 %t01_b1, %t23_b1
  %dfh_b1  = bitcast i16 %dfi_b1 to half
  %df_b1   = fpext half %dfh_b1 to float
  %scw_b1  = select i1 %use_hi, i32 %schi_b1, i32 %sclo_b1
  %scv_b1  = lshr i32 %scw_b1, %sc_wsh
  %scr_b1  = lshr i32 %scv_b1, %sc_sh
  %sc3_b1  = and i32 %scr_b1, 7
  %sc2_b1  = shl i32 %sc3_b1, 1
  %sco_b1  = or i32 %sc2_b1, 1
  %scf_b1  = uitofp i32 %sco_b1 to float
  %sc_b1   = fmul float %df_b1, %scf_b1
  %db_b1   = and i32 %qh32_b1, %d_mask
  %dn_b1   = icmp ne i32 %db_b1, 0
  %del_b1  = select i1 %dn_b1, float -1.250000e-01, float 1.250000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %pa0_d1 = fmul float %wf0_b1, %xe0_x1
  %pb0_d1 = fmul float %wf1_b1, %xe1_x1
  %pa1_d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_x1, float %pa0_d1)
  %pb1_d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_x1, float %pb0_d1)
  %pa2_d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_x1, float %pa1_d1)
  %pb2_d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_x1, float %pb1_d1)
  %pa3_d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_x1, float %pa2_d1)
  %pb3_d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_x1, float %pb2_d1)
  %dq_d1  = fadd float %pa3_d1, %pb3_d1
  %dot_d1 = call float @llvm.fma.f32(float %del_b1, float %sx_x1, float %dq_d1)
  %acc2_n = call float @llvm.fma.f32(float %sc_b1, float %dot_d1, float %acc2_0)
  %bi2_n = add i32 %bi2, 2
  %more2 = icmp ult i32 %bi2_n, %nb_even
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
  %psc0_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 48
  %sclo_bt = load i32, ptr addrspace(1) %psc0_bt, align 4
  %psc4_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 52
  %schi_bt = load i32, ptr addrspace(1) %psc4_bt, align 4
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lane64
  %qs_bt   = load i8, ptr addrspace(1) %pqs_bt, align 1
  %pqh_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_off64
  %qh_bt   = load i8, ptr addrspace(1) %pqh_bt, align 1
  %xv0_xt = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_xt = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %xv1_xt = load <4 x float>, ptr addrspace(1) %px4_xt, align 16
  %xe0_xt = extractelement <4 x float> %xv0_xt, i32 0
  %xe1_xt = extractelement <4 x float> %xv0_xt, i32 1
  %xe2_xt = extractelement <4 x float> %xv0_xt, i32 2
  %xe3_xt = extractelement <4 x float> %xv0_xt, i32 3
  %xe4_xt = extractelement <4 x float> %xv1_xt, i32 0
  %xe5_xt = extractelement <4 x float> %xv1_xt, i32 1
  %xe6_xt = extractelement <4 x float> %xv1_xt, i32 2
  %xe7_xt = extractelement <4 x float> %xv1_xt, i32 3
  %s01_xt = fadd float %xe0_xt, %xe1_xt
  %s23_xt = fadd float %xe2_xt, %xe3_xt
  %s45_xt = fadd float %xe4_xt, %xe5_xt
  %s67_xt = fadd float %xe6_xt, %xe7_xt
  %s03_xt = fadd float %s01_xt, %s23_xt
  %s47_xt = fadd float %s45_xt, %s67_xt
  %sx_xt  = fadd float %s03_xt, %s47_xt
  %qs32_bt = zext i8 %qs_bt to i32
  %qh32_bt = zext i8 %qh_bt to i32
  %qhh_bt  = shl i32 %qh32_bt, %qh_shift
  %qhm_bt  = and i32 %qhh_bt, 1792
  %gi_bt   = or i32 %qs32_bt, %qhm_bt
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %gh_bt   = bitcast <4 x i32> %graw_bt to <8 x half>
  %s0_bt   = trunc i32 %sclo_bt to i16
  %s1r_bt  = lshr i32 %sclo_bt, 16
  %s1_bt   = trunc i32 %s1r_bt to i16
  %s2_bt   = trunc i32 %schi_bt to i16
  %s3r_bt  = lshr i32 %schi_bt, 16
  %s3_bt   = trunc i32 %s3r_bt to i16
  %u0_bt   = lshr i16 %s0_bt, 12
  %u1a_bt  = lshr i16 %s1_bt, 8
  %u1_bt   = and i16 %u1a_bt, 240
  %u2a_bt  = lshr i16 %s2_bt, 4
  %u2_bt   = and i16 %u2a_bt, 3840
  %u3_bt   = and i16 %s3_bt, 61440
  %t01_bt  = or i16 %u0_bt, %u1_bt
  %t23_bt  = or i16 %u2_bt, %u3_bt
  %dfi_bt  = or i16 %t01_bt, %t23_bt
  %dfh_bt  = bitcast i16 %dfi_bt to half
  %df_bt   = fpext half %dfh_bt to float
  %scw_bt  = select i1 %use_hi, i32 %schi_bt, i32 %sclo_bt
  %scv_bt  = lshr i32 %scw_bt, %sc_wsh
  %scr_bt  = lshr i32 %scv_bt, %sc_sh
  %sc3_bt  = and i32 %scr_bt, 7
  %sc2_bt  = shl i32 %sc3_bt, 1
  %sco_bt  = or i32 %sc2_bt, 1
  %scf_bt  = uitofp i32 %sco_bt to float
  %sc_bt   = fmul float %df_bt, %scf_bt
  %db_bt   = and i32 %qh32_bt, %d_mask
  %dn_bt   = icmp ne i32 %db_bt, 0
  %del_bt  = select i1 %dn_bt, float -1.250000e-01, float 1.250000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %pa0_dt = fmul float %wf0_bt, %xe0_xt
  %pb0_dt = fmul float %wf1_bt, %xe1_xt
  %pa1_dt = call float @llvm.fma.f32(float %wf2_bt, float %xe2_xt, float %pa0_dt)
  %pb1_dt = call float @llvm.fma.f32(float %wf3_bt, float %xe3_xt, float %pb0_dt)
  %pa2_dt = call float @llvm.fma.f32(float %wf4_bt, float %xe4_xt, float %pa1_dt)
  %pb2_dt = call float @llvm.fma.f32(float %wf5_bt, float %xe5_xt, float %pb1_dt)
  %pa3_dt = call float @llvm.fma.f32(float %wf6_bt, float %xe6_xt, float %pa2_dt)
  %pb3_dt = call float @llvm.fma.f32(float %wf7_bt, float %xe7_xt, float %pb2_dt)
  %dq_dt  = fadd float %pa3_dt, %pb3_dt
  %dot_dt = call float @llvm.fma.f32(float %del_bt, float %sx_xt, float %dq_dt)
  %acc_tf = call float @llvm.fma.f32(float %sc_bt, float %dot_dt, float %acc_t)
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
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da = icmp ne i32 %add_flag, 0
  br i1 %da, label %do_add, label %do_set
do_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sum
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit
do_set:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq1m_b2_v2_w32 — 2x Upfront MLP Prefetched Direct B=2 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b2_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0, ptr addrspace(1) noalias %y1,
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
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 56
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 56
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %psc0_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 48
  %sclo_b0 = load i32, ptr addrspace(1) %psc0_b0, align 4
  %psc4_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 52
  %schi_b0 = load i32, ptr addrspace(1) %psc4_b0, align 4
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lane64
  %qs_b0   = load i8, ptr addrspace(1) %pqs_b0, align 1
  %pqh_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_off64
  %qh_b0   = load i8, ptr addrspace(1) %pqh_b0, align 1
  %psc0_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 48
  %sclo_b1 = load i32, ptr addrspace(1) %psc0_b1, align 4
  %psc4_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 52
  %schi_b1 = load i32, ptr addrspace(1) %psc4_b1, align 4
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lane64
  %qs_b1   = load i8, ptr addrspace(1) %pqs_b1, align 1
  %pqh_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_off64
  %qh_b1   = load i8, ptr addrspace(1) %pqh_b1, align 1
  %qs32_b0 = zext i8 %qs_b0 to i32
  %qh32_b0 = zext i8 %qh_b0 to i32
  %qhh_b0  = shl i32 %qh32_b0, %qh_shift
  %qhm_b0  = and i32 %qhh_b0, 1792
  %gi_b0   = or i32 %qs32_b0, %qhm_b0
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %gh_b0   = bitcast <4 x i32> %graw_b0 to <8 x half>
  %s0_b0   = trunc i32 %sclo_b0 to i16
  %s1r_b0  = lshr i32 %sclo_b0, 16
  %s1_b0   = trunc i32 %s1r_b0 to i16
  %s2_b0   = trunc i32 %schi_b0 to i16
  %s3r_b0  = lshr i32 %schi_b0, 16
  %s3_b0   = trunc i32 %s3r_b0 to i16
  %u0_b0   = lshr i16 %s0_b0, 12
  %u1a_b0  = lshr i16 %s1_b0, 8
  %u1_b0   = and i16 %u1a_b0, 240
  %u2a_b0  = lshr i16 %s2_b0, 4
  %u2_b0   = and i16 %u2a_b0, 3840
  %u3_b0   = and i16 %s3_b0, 61440
  %t01_b0  = or i16 %u0_b0, %u1_b0
  %t23_b0  = or i16 %u2_b0, %u3_b0
  %dfi_b0  = or i16 %t01_b0, %t23_b0
  %dfh_b0  = bitcast i16 %dfi_b0 to half
  %df_b0   = fpext half %dfh_b0 to float
  %scw_b0  = select i1 %use_hi, i32 %schi_b0, i32 %sclo_b0
  %scv_b0  = lshr i32 %scw_b0, %sc_wsh
  %scr_b0  = lshr i32 %scv_b0, %sc_sh
  %sc3_b0  = and i32 %scr_b0, 7
  %sc2_b0  = shl i32 %sc3_b0, 1
  %sco_b0  = or i32 %sc2_b0, 1
  %scf_b0  = uitofp i32 %sco_b0 to float
  %sc_b0   = fmul float %df_b0, %scf_b0
  %db_b0   = and i32 %qh32_b0, %d_mask
  %dn_b0   = icmp ne i32 %db_b0, 0
  %del_b0  = select i1 %dn_b0, float -1.250000e-01, float 1.250000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %s01_b0x0 = fadd float %xe0_b0x0, %xe1_b0x0
  %s23_b0x0 = fadd float %xe2_b0x0, %xe3_b0x0
  %s45_b0x0 = fadd float %xe4_b0x0, %xe5_b0x0
  %s67_b0x0 = fadd float %xe6_b0x0, %xe7_b0x0
  %s03_b0x0 = fadd float %s01_b0x0, %s23_b0x0
  %s47_b0x0 = fadd float %s45_b0x0, %s67_b0x0
  %sx_b0x0  = fadd float %s03_b0x0, %s47_b0x0
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %dot_b0d0 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x0, float %dq_b0d0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %s01_b0x1 = fadd float %xe0_b0x1, %xe1_b0x1
  %s23_b0x1 = fadd float %xe2_b0x1, %xe3_b0x1
  %s45_b0x1 = fadd float %xe4_b0x1, %xe5_b0x1
  %s67_b0x1 = fadd float %xe6_b0x1, %xe7_b0x1
  %s03_b0x1 = fadd float %s01_b0x1, %s23_b0x1
  %s47_b0x1 = fadd float %s45_b0x1, %s67_b0x1
  %sx_b0x1  = fadd float %s03_b0x1, %s47_b0x1
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %dot_b0d1 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x1, float %dq_b0d1)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d1, float %a1)
  %qs32_b1 = zext i8 %qs_b1 to i32
  %qh32_b1 = zext i8 %qh_b1 to i32
  %qhh_b1  = shl i32 %qh32_b1, %qh_shift
  %qhm_b1  = and i32 %qhh_b1, 1792
  %gi_b1   = or i32 %qs32_b1, %qhm_b1
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %gh_b1   = bitcast <4 x i32> %graw_b1 to <8 x half>
  %s0_b1   = trunc i32 %sclo_b1 to i16
  %s1r_b1  = lshr i32 %sclo_b1, 16
  %s1_b1   = trunc i32 %s1r_b1 to i16
  %s2_b1   = trunc i32 %schi_b1 to i16
  %s3r_b1  = lshr i32 %schi_b1, 16
  %s3_b1   = trunc i32 %s3r_b1 to i16
  %u0_b1   = lshr i16 %s0_b1, 12
  %u1a_b1  = lshr i16 %s1_b1, 8
  %u1_b1   = and i16 %u1a_b1, 240
  %u2a_b1  = lshr i16 %s2_b1, 4
  %u2_b1   = and i16 %u2a_b1, 3840
  %u3_b1   = and i16 %s3_b1, 61440
  %t01_b1  = or i16 %u0_b1, %u1_b1
  %t23_b1  = or i16 %u2_b1, %u3_b1
  %dfi_b1  = or i16 %t01_b1, %t23_b1
  %dfh_b1  = bitcast i16 %dfi_b1 to half
  %df_b1   = fpext half %dfh_b1 to float
  %scw_b1  = select i1 %use_hi, i32 %schi_b1, i32 %sclo_b1
  %scv_b1  = lshr i32 %scw_b1, %sc_wsh
  %scr_b1  = lshr i32 %scv_b1, %sc_sh
  %sc3_b1  = and i32 %scr_b1, 7
  %sc2_b1  = shl i32 %sc3_b1, 1
  %sco_b1  = or i32 %sc2_b1, 1
  %scf_b1  = uitofp i32 %sco_b1 to float
  %sc_b1   = fmul float %df_b1, %scf_b1
  %db_b1   = and i32 %qh32_b1, %d_mask
  %dn_b1   = icmp ne i32 %db_b1, 0
  %del_b1  = select i1 %dn_b1, float -1.250000e-01, float 1.250000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %s01_b1x0 = fadd float %xe0_b1x0, %xe1_b1x0
  %s23_b1x0 = fadd float %xe2_b1x0, %xe3_b1x0
  %s45_b1x0 = fadd float %xe4_b1x0, %xe5_b1x0
  %s67_b1x0 = fadd float %xe6_b1x0, %xe7_b1x0
  %s03_b1x0 = fadd float %s01_b1x0, %s23_b1x0
  %s47_b1x0 = fadd float %s45_b1x0, %s67_b1x0
  %sx_b1x0  = fadd float %s03_b1x0, %s47_b1x0
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %dot_b1d0 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x0, float %dq_b1d0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %s01_b1x1 = fadd float %xe0_b1x1, %xe1_b1x1
  %s23_b1x1 = fadd float %xe2_b1x1, %xe3_b1x1
  %s45_b1x1 = fadd float %xe4_b1x1, %xe5_b1x1
  %s67_b1x1 = fadd float %xe6_b1x1, %xe7_b1x1
  %s03_b1x1 = fadd float %s01_b1x1, %s23_b1x1
  %s47_b1x1 = fadd float %s45_b1x1, %s67_b1x1
  %sx_b1x1  = fadd float %s03_b1x1, %s47_b1x1
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %dot_b1d1 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x1, float %dq_b1d1)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d1, float %a1_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 56
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %psc0_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 48
  %sclo_bt = load i32, ptr addrspace(1) %psc0_bt, align 4
  %psc4_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 52
  %schi_bt = load i32, ptr addrspace(1) %psc4_bt, align 4
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lane64
  %qs_bt   = load i8, ptr addrspace(1) %pqs_bt, align 1
  %pqh_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_off64
  %qh_bt   = load i8, ptr addrspace(1) %pqh_bt, align 1
  %qs32_bt = zext i8 %qs_bt to i32
  %qh32_bt = zext i8 %qh_bt to i32
  %qhh_bt  = shl i32 %qh32_bt, %qh_shift
  %qhm_bt  = and i32 %qhh_bt, 1792
  %gi_bt   = or i32 %qs32_bt, %qhm_bt
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %gh_bt   = bitcast <4 x i32> %graw_bt to <8 x half>
  %s0_bt   = trunc i32 %sclo_bt to i16
  %s1r_bt  = lshr i32 %sclo_bt, 16
  %s1_bt   = trunc i32 %s1r_bt to i16
  %s2_bt   = trunc i32 %schi_bt to i16
  %s3r_bt  = lshr i32 %schi_bt, 16
  %s3_bt   = trunc i32 %s3r_bt to i16
  %u0_bt   = lshr i16 %s0_bt, 12
  %u1a_bt  = lshr i16 %s1_bt, 8
  %u1_bt   = and i16 %u1a_bt, 240
  %u2a_bt  = lshr i16 %s2_bt, 4
  %u2_bt   = and i16 %u2a_bt, 3840
  %u3_bt   = and i16 %s3_bt, 61440
  %t01_bt  = or i16 %u0_bt, %u1_bt
  %t23_bt  = or i16 %u2_bt, %u3_bt
  %dfi_bt  = or i16 %t01_bt, %t23_bt
  %dfh_bt  = bitcast i16 %dfi_bt to half
  %df_bt   = fpext half %dfh_bt to float
  %scw_bt  = select i1 %use_hi, i32 %schi_bt, i32 %sclo_bt
  %scv_bt  = lshr i32 %scw_bt, %sc_wsh
  %scr_bt  = lshr i32 %scv_bt, %sc_sh
  %sc3_bt  = and i32 %scr_bt, 7
  %sc2_bt  = shl i32 %sc3_bt, 1
  %sco_bt  = or i32 %sc2_bt, 1
  %scf_bt  = uitofp i32 %sco_bt to float
  %sc_bt   = fmul float %df_bt, %scf_bt
  %db_bt   = and i32 %qh32_bt, %d_mask
  %dn_bt   = icmp ne i32 %db_bt, 0
  %del_bt  = select i1 %dn_bt, float -1.250000e-01, float 1.250000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %s01_btx0 = fadd float %xe0_btx0, %xe1_btx0
  %s23_btx0 = fadd float %xe2_btx0, %xe3_btx0
  %s45_btx0 = fadd float %xe4_btx0, %xe5_btx0
  %s67_btx0 = fadd float %xe6_btx0, %xe7_btx0
  %s03_btx0 = fadd float %s01_btx0, %s23_btx0
  %s47_btx0 = fadd float %s45_btx0, %s67_btx0
  %sx_btx0  = fadd float %s03_btx0, %s47_btx0
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %dot_btd0 = call float @llvm.fma.f32(float %del_bt, float %sx_btx0, float %dq_btd0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %s01_btx1 = fadd float %xe0_btx1, %xe1_btx1
  %s23_btx1 = fadd float %xe2_btx1, %xe3_btx1
  %s45_btx1 = fadd float %xe4_btx1, %xe5_btx1
  %s67_btx1 = fadd float %xe6_btx1, %xe7_btx1
  %s03_btx1 = fadd float %s01_btx1, %s23_btx1
  %s47_btx1 = fadd float %s45_btx1, %s67_btx1
  %sx_btx1  = fadd float %s03_btx1, %s47_btx1
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %dot_btd1 = call float @llvm.fma.f32(float %del_bt, float %sx_btx1, float %dq_btd1)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd1, float %at1)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %v0  = fmul float %s0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  %v1  = fmul float %s1, %w1
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq1m_b3_v2_w32 — 2x Upfront MLP Prefetched Direct B=3 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b3_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1, ptr addrspace(1) noalias readonly %x2,
    ptr addrspace(1) noalias %y0, ptr addrspace(1) noalias %y1, ptr addrspace(1) noalias %y2,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %w0, float %w1, float %w2, i32 %add_flag) #0 {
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
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds float, ptr addrspace(1) %x2, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 56
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 56
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 256
  %psc0_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 48
  %sclo_b0 = load i32, ptr addrspace(1) %psc0_b0, align 4
  %psc4_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 52
  %schi_b0 = load i32, ptr addrspace(1) %psc4_b0, align 4
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lane64
  %qs_b0   = load i8, ptr addrspace(1) %pqs_b0, align 1
  %pqh_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_off64
  %qh_b0   = load i8, ptr addrspace(1) %pqh_b0, align 1
  %psc0_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 48
  %sclo_b1 = load i32, ptr addrspace(1) %psc0_b1, align 4
  %psc4_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 52
  %schi_b1 = load i32, ptr addrspace(1) %psc4_b1, align 4
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lane64
  %qs_b1   = load i8, ptr addrspace(1) %pqs_b1, align 1
  %pqh_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_off64
  %qh_b1   = load i8, ptr addrspace(1) %pqh_b1, align 1
  %qs32_b0 = zext i8 %qs_b0 to i32
  %qh32_b0 = zext i8 %qh_b0 to i32
  %qhh_b0  = shl i32 %qh32_b0, %qh_shift
  %qhm_b0  = and i32 %qhh_b0, 1792
  %gi_b0   = or i32 %qs32_b0, %qhm_b0
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %gh_b0   = bitcast <4 x i32> %graw_b0 to <8 x half>
  %s0_b0   = trunc i32 %sclo_b0 to i16
  %s1r_b0  = lshr i32 %sclo_b0, 16
  %s1_b0   = trunc i32 %s1r_b0 to i16
  %s2_b0   = trunc i32 %schi_b0 to i16
  %s3r_b0  = lshr i32 %schi_b0, 16
  %s3_b0   = trunc i32 %s3r_b0 to i16
  %u0_b0   = lshr i16 %s0_b0, 12
  %u1a_b0  = lshr i16 %s1_b0, 8
  %u1_b0   = and i16 %u1a_b0, 240
  %u2a_b0  = lshr i16 %s2_b0, 4
  %u2_b0   = and i16 %u2a_b0, 3840
  %u3_b0   = and i16 %s3_b0, 61440
  %t01_b0  = or i16 %u0_b0, %u1_b0
  %t23_b0  = or i16 %u2_b0, %u3_b0
  %dfi_b0  = or i16 %t01_b0, %t23_b0
  %dfh_b0  = bitcast i16 %dfi_b0 to half
  %df_b0   = fpext half %dfh_b0 to float
  %scw_b0  = select i1 %use_hi, i32 %schi_b0, i32 %sclo_b0
  %scv_b0  = lshr i32 %scw_b0, %sc_wsh
  %scr_b0  = lshr i32 %scv_b0, %sc_sh
  %sc3_b0  = and i32 %scr_b0, 7
  %sc2_b0  = shl i32 %sc3_b0, 1
  %sco_b0  = or i32 %sc2_b0, 1
  %scf_b0  = uitofp i32 %sco_b0 to float
  %sc_b0   = fmul float %df_b0, %scf_b0
  %db_b0   = and i32 %qh32_b0, %d_mask
  %dn_b0   = icmp ne i32 %db_b0, 0
  %del_b0  = select i1 %dn_b0, float -1.250000e-01, float 1.250000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %s01_b0x0 = fadd float %xe0_b0x0, %xe1_b0x0
  %s23_b0x0 = fadd float %xe2_b0x0, %xe3_b0x0
  %s45_b0x0 = fadd float %xe4_b0x0, %xe5_b0x0
  %s67_b0x0 = fadd float %xe6_b0x0, %xe7_b0x0
  %s03_b0x0 = fadd float %s01_b0x0, %s23_b0x0
  %s47_b0x0 = fadd float %s45_b0x0, %s67_b0x0
  %sx_b0x0  = fadd float %s03_b0x0, %s47_b0x0
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %dot_b0d0 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x0, float %dq_b0d0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %s01_b0x1 = fadd float %xe0_b0x1, %xe1_b0x1
  %s23_b0x1 = fadd float %xe2_b0x1, %xe3_b0x1
  %s45_b0x1 = fadd float %xe4_b0x1, %xe5_b0x1
  %s67_b0x1 = fadd float %xe6_b0x1, %xe7_b0x1
  %s03_b0x1 = fadd float %s01_b0x1, %s23_b0x1
  %s47_b0x1 = fadd float %s45_b0x1, %s67_b0x1
  %sx_b0x1  = fadd float %s03_b0x1, %s47_b0x1
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %dot_b0d1 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x1, float %dq_b0d1)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d1, float %a1)
  %xv0_b0x2 = load <4 x float>, ptr addrspace(1) %px2_0, align 16
  %px4_b0x2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 4
  %xv1_b0x2 = load <4 x float>, ptr addrspace(1) %px4_b0x2, align 16
  %xe0_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 0
  %xe1_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 1
  %xe2_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 2
  %xe3_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 3
  %xe4_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 0
  %xe5_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 1
  %xe6_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 2
  %xe7_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 3
  %s01_b0x2 = fadd float %xe0_b0x2, %xe1_b0x2
  %s23_b0x2 = fadd float %xe2_b0x2, %xe3_b0x2
  %s45_b0x2 = fadd float %xe4_b0x2, %xe5_b0x2
  %s67_b0x2 = fadd float %xe6_b0x2, %xe7_b0x2
  %s03_b0x2 = fadd float %s01_b0x2, %s23_b0x2
  %s47_b0x2 = fadd float %s45_b0x2, %s67_b0x2
  %sx_b0x2  = fadd float %s03_b0x2, %s47_b0x2
  %pa0_b0d2 = fmul float %wf0_b0, %xe0_b0x2
  %pb0_b0d2 = fmul float %wf1_b0, %xe1_b0x2
  %pa1_b0d2 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x2, float %pa0_b0d2)
  %pb1_b0d2 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x2, float %pb0_b0d2)
  %pa2_b0d2 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x2, float %pa1_b0d2)
  %pb2_b0d2 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x2, float %pb1_b0d2)
  %pa3_b0d2 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x2, float %pa2_b0d2)
  %pb3_b0d2 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x2, float %pb2_b0d2)
  %dq_b0d2  = fadd float %pa3_b0d2, %pb3_b0d2
  %dot_b0d2 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x2, float %dq_b0d2)
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d2, float %a2)
  %qs32_b1 = zext i8 %qs_b1 to i32
  %qh32_b1 = zext i8 %qh_b1 to i32
  %qhh_b1  = shl i32 %qh32_b1, %qh_shift
  %qhm_b1  = and i32 %qhh_b1, 1792
  %gi_b1   = or i32 %qs32_b1, %qhm_b1
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %gh_b1   = bitcast <4 x i32> %graw_b1 to <8 x half>
  %s0_b1   = trunc i32 %sclo_b1 to i16
  %s1r_b1  = lshr i32 %sclo_b1, 16
  %s1_b1   = trunc i32 %s1r_b1 to i16
  %s2_b1   = trunc i32 %schi_b1 to i16
  %s3r_b1  = lshr i32 %schi_b1, 16
  %s3_b1   = trunc i32 %s3r_b1 to i16
  %u0_b1   = lshr i16 %s0_b1, 12
  %u1a_b1  = lshr i16 %s1_b1, 8
  %u1_b1   = and i16 %u1a_b1, 240
  %u2a_b1  = lshr i16 %s2_b1, 4
  %u2_b1   = and i16 %u2a_b1, 3840
  %u3_b1   = and i16 %s3_b1, 61440
  %t01_b1  = or i16 %u0_b1, %u1_b1
  %t23_b1  = or i16 %u2_b1, %u3_b1
  %dfi_b1  = or i16 %t01_b1, %t23_b1
  %dfh_b1  = bitcast i16 %dfi_b1 to half
  %df_b1   = fpext half %dfh_b1 to float
  %scw_b1  = select i1 %use_hi, i32 %schi_b1, i32 %sclo_b1
  %scv_b1  = lshr i32 %scw_b1, %sc_wsh
  %scr_b1  = lshr i32 %scv_b1, %sc_sh
  %sc3_b1  = and i32 %scr_b1, 7
  %sc2_b1  = shl i32 %sc3_b1, 1
  %sco_b1  = or i32 %sc2_b1, 1
  %scf_b1  = uitofp i32 %sco_b1 to float
  %sc_b1   = fmul float %df_b1, %scf_b1
  %db_b1   = and i32 %qh32_b1, %d_mask
  %dn_b1   = icmp ne i32 %db_b1, 0
  %del_b1  = select i1 %dn_b1, float -1.250000e-01, float 1.250000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %s01_b1x0 = fadd float %xe0_b1x0, %xe1_b1x0
  %s23_b1x0 = fadd float %xe2_b1x0, %xe3_b1x0
  %s45_b1x0 = fadd float %xe4_b1x0, %xe5_b1x0
  %s67_b1x0 = fadd float %xe6_b1x0, %xe7_b1x0
  %s03_b1x0 = fadd float %s01_b1x0, %s23_b1x0
  %s47_b1x0 = fadd float %s45_b1x0, %s67_b1x0
  %sx_b1x0  = fadd float %s03_b1x0, %s47_b1x0
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %dot_b1d0 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x0, float %dq_b1d0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %s01_b1x1 = fadd float %xe0_b1x1, %xe1_b1x1
  %s23_b1x1 = fadd float %xe2_b1x1, %xe3_b1x1
  %s45_b1x1 = fadd float %xe4_b1x1, %xe5_b1x1
  %s67_b1x1 = fadd float %xe6_b1x1, %xe7_b1x1
  %s03_b1x1 = fadd float %s01_b1x1, %s23_b1x1
  %s47_b1x1 = fadd float %s45_b1x1, %s67_b1x1
  %sx_b1x1  = fadd float %s03_b1x1, %s47_b1x1
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %dot_b1d1 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x1, float %dq_b1d1)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d1, float %a1_0)
  %xv0_b1x2 = load <4 x float>, ptr addrspace(1) %px2_1, align 16
  %px4_b1x2 = getelementptr inbounds float, ptr addrspace(1) %px2_1, i64 4
  %xv1_b1x2 = load <4 x float>, ptr addrspace(1) %px4_b1x2, align 16
  %xe0_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 0
  %xe1_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 1
  %xe2_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 2
  %xe3_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 3
  %xe4_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 0
  %xe5_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 1
  %xe6_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 2
  %xe7_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 3
  %s01_b1x2 = fadd float %xe0_b1x2, %xe1_b1x2
  %s23_b1x2 = fadd float %xe2_b1x2, %xe3_b1x2
  %s45_b1x2 = fadd float %xe4_b1x2, %xe5_b1x2
  %s67_b1x2 = fadd float %xe6_b1x2, %xe7_b1x2
  %s03_b1x2 = fadd float %s01_b1x2, %s23_b1x2
  %s47_b1x2 = fadd float %s45_b1x2, %s67_b1x2
  %sx_b1x2  = fadd float %s03_b1x2, %s47_b1x2
  %pa0_b1d2 = fmul float %wf0_b1, %xe0_b1x2
  %pb0_b1d2 = fmul float %wf1_b1, %xe1_b1x2
  %pa1_b1d2 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x2, float %pa0_b1d2)
  %pb1_b1d2 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x2, float %pb0_b1d2)
  %pa2_b1d2 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x2, float %pa1_b1d2)
  %pb2_b1d2 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x2, float %pb1_b1d2)
  %pa3_b1d2 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x2, float %pa2_b1d2)
  %pb3_b1d2 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x2, float %pb2_b1d2)
  %dq_b1d2  = fadd float %pa3_b1d2, %pb3_b1d2
  %dot_b1d2 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x2, float %dq_b1d2)
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d2, float %a2_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %at2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 56
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kbt
  %psc0_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 48
  %sclo_bt = load i32, ptr addrspace(1) %psc0_bt, align 4
  %psc4_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 52
  %schi_bt = load i32, ptr addrspace(1) %psc4_bt, align 4
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lane64
  %qs_bt   = load i8, ptr addrspace(1) %pqs_bt, align 1
  %pqh_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_off64
  %qh_bt   = load i8, ptr addrspace(1) %pqh_bt, align 1
  %qs32_bt = zext i8 %qs_bt to i32
  %qh32_bt = zext i8 %qh_bt to i32
  %qhh_bt  = shl i32 %qh32_bt, %qh_shift
  %qhm_bt  = and i32 %qhh_bt, 1792
  %gi_bt   = or i32 %qs32_bt, %qhm_bt
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %gh_bt   = bitcast <4 x i32> %graw_bt to <8 x half>
  %s0_bt   = trunc i32 %sclo_bt to i16
  %s1r_bt  = lshr i32 %sclo_bt, 16
  %s1_bt   = trunc i32 %s1r_bt to i16
  %s2_bt   = trunc i32 %schi_bt to i16
  %s3r_bt  = lshr i32 %schi_bt, 16
  %s3_bt   = trunc i32 %s3r_bt to i16
  %u0_bt   = lshr i16 %s0_bt, 12
  %u1a_bt  = lshr i16 %s1_bt, 8
  %u1_bt   = and i16 %u1a_bt, 240
  %u2a_bt  = lshr i16 %s2_bt, 4
  %u2_bt   = and i16 %u2a_bt, 3840
  %u3_bt   = and i16 %s3_bt, 61440
  %t01_bt  = or i16 %u0_bt, %u1_bt
  %t23_bt  = or i16 %u2_bt, %u3_bt
  %dfi_bt  = or i16 %t01_bt, %t23_bt
  %dfh_bt  = bitcast i16 %dfi_bt to half
  %df_bt   = fpext half %dfh_bt to float
  %scw_bt  = select i1 %use_hi, i32 %schi_bt, i32 %sclo_bt
  %scv_bt  = lshr i32 %scw_bt, %sc_wsh
  %scr_bt  = lshr i32 %scv_bt, %sc_sh
  %sc3_bt  = and i32 %scr_bt, 7
  %sc2_bt  = shl i32 %sc3_bt, 1
  %sco_bt  = or i32 %sc2_bt, 1
  %scf_bt  = uitofp i32 %sco_bt to float
  %sc_bt   = fmul float %df_bt, %scf_bt
  %db_bt   = and i32 %qh32_bt, %d_mask
  %dn_bt   = icmp ne i32 %db_bt, 0
  %del_bt  = select i1 %dn_bt, float -1.250000e-01, float 1.250000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %s01_btx0 = fadd float %xe0_btx0, %xe1_btx0
  %s23_btx0 = fadd float %xe2_btx0, %xe3_btx0
  %s45_btx0 = fadd float %xe4_btx0, %xe5_btx0
  %s67_btx0 = fadd float %xe6_btx0, %xe7_btx0
  %s03_btx0 = fadd float %s01_btx0, %s23_btx0
  %s47_btx0 = fadd float %s45_btx0, %s67_btx0
  %sx_btx0  = fadd float %s03_btx0, %s47_btx0
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %dot_btd0 = call float @llvm.fma.f32(float %del_bt, float %sx_btx0, float %dq_btd0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %s01_btx1 = fadd float %xe0_btx1, %xe1_btx1
  %s23_btx1 = fadd float %xe2_btx1, %xe3_btx1
  %s45_btx1 = fadd float %xe4_btx1, %xe5_btx1
  %s67_btx1 = fadd float %xe6_btx1, %xe7_btx1
  %s03_btx1 = fadd float %s01_btx1, %s23_btx1
  %s47_btx1 = fadd float %s45_btx1, %s67_btx1
  %sx_btx1  = fadd float %s03_btx1, %s47_btx1
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %dot_btd1 = call float @llvm.fma.f32(float %del_bt, float %sx_btx1, float %dq_btd1)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd1, float %at1)
  %xv0_btx2 = load <4 x float>, ptr addrspace(1) %pxt2, align 16
  %px4_btx2 = getelementptr inbounds float, ptr addrspace(1) %pxt2, i64 4
  %xv1_btx2 = load <4 x float>, ptr addrspace(1) %px4_btx2, align 16
  %xe0_btx2 = extractelement <4 x float> %xv0_btx2, i32 0
  %xe1_btx2 = extractelement <4 x float> %xv0_btx2, i32 1
  %xe2_btx2 = extractelement <4 x float> %xv0_btx2, i32 2
  %xe3_btx2 = extractelement <4 x float> %xv0_btx2, i32 3
  %xe4_btx2 = extractelement <4 x float> %xv1_btx2, i32 0
  %xe5_btx2 = extractelement <4 x float> %xv1_btx2, i32 1
  %xe6_btx2 = extractelement <4 x float> %xv1_btx2, i32 2
  %xe7_btx2 = extractelement <4 x float> %xv1_btx2, i32 3
  %s01_btx2 = fadd float %xe0_btx2, %xe1_btx2
  %s23_btx2 = fadd float %xe2_btx2, %xe3_btx2
  %s45_btx2 = fadd float %xe4_btx2, %xe5_btx2
  %s67_btx2 = fadd float %xe6_btx2, %xe7_btx2
  %s03_btx2 = fadd float %s01_btx2, %s23_btx2
  %s47_btx2 = fadd float %s45_btx2, %s67_btx2
  %sx_btx2  = fadd float %s03_btx2, %s47_btx2
  %pa0_btd2 = fmul float %wf0_bt, %xe0_btx2
  %pb0_btd2 = fmul float %wf1_bt, %xe1_btx2
  %pa1_btd2 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx2, float %pa0_btd2)
  %pb1_btd2 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx2, float %pb0_btd2)
  %pa2_btd2 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx2, float %pa1_btd2)
  %pb2_btd2 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx2, float %pb1_btd2)
  %pa3_btd2 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx2, float %pa2_btd2)
  %pb3_btd2 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx2, float %pb2_btd2)
  %dq_btd2  = fadd float %pa3_btd2, %pb3_btd2
  %dot_btd2 = call float @llvm.fma.f32(float %del_bt, float %sx_btx2, float %dq_btd2)
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd2, float %at2)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %ar2 = phi float [ %at2, %chk_t ], [ %af2, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %s2 = call float @w4_wave32_sum(float %ar2)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %v0  = fmul float %s0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  %v1  = fmul float %s1, %w1
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  %v2  = fmul float %s2, %w2
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y2, i64 %row64
  br i1 %da, label %sa2, label %ss2
sa2:
  %o2  = load float, ptr addrspace(1) %py2, align 4
  %n2  = fadd float %o2, %v2
  store float %n2, ptr addrspace(1) %py2, align 4
  br label %sn2
ss2:
  store float %v2, ptr addrspace(1) %py2, align 4
  br label %sn2
sn2:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq1m_b5_v2_w32 — FP16-LUT 2x-MLP Masked B=1..5 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %mask,
    float %w0, float %w1, float %w2, float %w3, float %w4,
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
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
  %cb0_0 = and i32 %mask, 1
  %cb0   = icmp ne i32 %cb0_0, 0
  %xo0   = mul i64 0, %K64
  %xr0   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x
  %xb0   = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x
  %xb1   = getelementptr inbounds float, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x
  %xb2   = getelementptr inbounds float, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x
  %xb3   = getelementptr inbounds float, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x
  %xb4   = getelementptr inbounds float, ptr addrspace(1) %xs4, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_1, %loop2 ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 56
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 56
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 256
  %px3_0 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb0
  %px3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 256
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb0
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 256
  %psc0_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 48
  %sclo_b0 = load i32, ptr addrspace(1) %psc0_b0, align 4
  %psc4_b0 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 52
  %schi_b0 = load i32, ptr addrspace(1) %psc4_b0, align 4
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %lane64
  %qs_b0   = load i8, ptr addrspace(1) %pqs_b0, align 1
  %pqh_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qh_off64
  %qh_b0   = load i8, ptr addrspace(1) %pqh_b0, align 1
  %psc0_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 48
  %sclo_b1 = load i32, ptr addrspace(1) %psc0_b1, align 4
  %psc4_b1 = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 52
  %schi_b1 = load i32, ptr addrspace(1) %psc4_b1, align 4
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %lane64
  %qs_b1   = load i8, ptr addrspace(1) %pqs_b1, align 1
  %pqh_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qh_off64
  %qh_b1   = load i8, ptr addrspace(1) %pqh_b1, align 1
  %qs32_b0 = zext i8 %qs_b0 to i32
  %qh32_b0 = zext i8 %qh_b0 to i32
  %qhh_b0  = shl i32 %qh32_b0, %qh_shift
  %qhm_b0  = and i32 %qhh_b0, 1792
  %gi_b0   = or i32 %qs32_b0, %qhm_b0
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %gh_b0   = bitcast <4 x i32> %graw_b0 to <8 x half>
  %s0_b0   = trunc i32 %sclo_b0 to i16
  %s1r_b0  = lshr i32 %sclo_b0, 16
  %s1_b0   = trunc i32 %s1r_b0 to i16
  %s2_b0   = trunc i32 %schi_b0 to i16
  %s3r_b0  = lshr i32 %schi_b0, 16
  %s3_b0   = trunc i32 %s3r_b0 to i16
  %u0_b0   = lshr i16 %s0_b0, 12
  %u1a_b0  = lshr i16 %s1_b0, 8
  %u1_b0   = and i16 %u1a_b0, 240
  %u2a_b0  = lshr i16 %s2_b0, 4
  %u2_b0   = and i16 %u2a_b0, 3840
  %u3_b0   = and i16 %s3_b0, 61440
  %t01_b0  = or i16 %u0_b0, %u1_b0
  %t23_b0  = or i16 %u2_b0, %u3_b0
  %dfi_b0  = or i16 %t01_b0, %t23_b0
  %dfh_b0  = bitcast i16 %dfi_b0 to half
  %df_b0   = fpext half %dfh_b0 to float
  %scw_b0  = select i1 %use_hi, i32 %schi_b0, i32 %sclo_b0
  %scv_b0  = lshr i32 %scw_b0, %sc_wsh
  %scr_b0  = lshr i32 %scv_b0, %sc_sh
  %sc3_b0  = and i32 %scr_b0, 7
  %sc2_b0  = shl i32 %sc3_b0, 1
  %sco_b0  = or i32 %sc2_b0, 1
  %scf_b0  = uitofp i32 %sco_b0 to float
  %sc_b0   = fmul float %df_b0, %scf_b0
  %db_b0   = and i32 %qh32_b0, %d_mask
  %dn_b0   = icmp ne i32 %db_b0, 0
  %del_b0  = select i1 %dn_b0, float -1.250000e-01, float 1.250000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %s01_b0x0 = fadd float %xe0_b0x0, %xe1_b0x0
  %s23_b0x0 = fadd float %xe2_b0x0, %xe3_b0x0
  %s45_b0x0 = fadd float %xe4_b0x0, %xe5_b0x0
  %s67_b0x0 = fadd float %xe6_b0x0, %xe7_b0x0
  %s03_b0x0 = fadd float %s01_b0x0, %s23_b0x0
  %s47_b0x0 = fadd float %s45_b0x0, %s67_b0x0
  %sx_b0x0  = fadd float %s03_b0x0, %s47_b0x0
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %dot_b0d0 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x0, float %dq_b0d0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %s01_b0x1 = fadd float %xe0_b0x1, %xe1_b0x1
  %s23_b0x1 = fadd float %xe2_b0x1, %xe3_b0x1
  %s45_b0x1 = fadd float %xe4_b0x1, %xe5_b0x1
  %s67_b0x1 = fadd float %xe6_b0x1, %xe7_b0x1
  %s03_b0x1 = fadd float %s01_b0x1, %s23_b0x1
  %s47_b0x1 = fadd float %s45_b0x1, %s67_b0x1
  %sx_b0x1  = fadd float %s03_b0x1, %s47_b0x1
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %dot_b0d1 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x1, float %dq_b0d1)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d1, float %a1)
  %xv0_b0x2 = load <4 x float>, ptr addrspace(1) %px2_0, align 16
  %px4_b0x2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 4
  %xv1_b0x2 = load <4 x float>, ptr addrspace(1) %px4_b0x2, align 16
  %xe0_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 0
  %xe1_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 1
  %xe2_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 2
  %xe3_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 3
  %xe4_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 0
  %xe5_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 1
  %xe6_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 2
  %xe7_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 3
  %s01_b0x2 = fadd float %xe0_b0x2, %xe1_b0x2
  %s23_b0x2 = fadd float %xe2_b0x2, %xe3_b0x2
  %s45_b0x2 = fadd float %xe4_b0x2, %xe5_b0x2
  %s67_b0x2 = fadd float %xe6_b0x2, %xe7_b0x2
  %s03_b0x2 = fadd float %s01_b0x2, %s23_b0x2
  %s47_b0x2 = fadd float %s45_b0x2, %s67_b0x2
  %sx_b0x2  = fadd float %s03_b0x2, %s47_b0x2
  %pa0_b0d2 = fmul float %wf0_b0, %xe0_b0x2
  %pb0_b0d2 = fmul float %wf1_b0, %xe1_b0x2
  %pa1_b0d2 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x2, float %pa0_b0d2)
  %pb1_b0d2 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x2, float %pb0_b0d2)
  %pa2_b0d2 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x2, float %pa1_b0d2)
  %pb2_b0d2 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x2, float %pb1_b0d2)
  %pa3_b0d2 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x2, float %pa2_b0d2)
  %pb3_b0d2 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x2, float %pb2_b0d2)
  %dq_b0d2  = fadd float %pa3_b0d2, %pb3_b0d2
  %dot_b0d2 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x2, float %dq_b0d2)
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d2, float %a2)
  %xv0_b0x3 = load <4 x float>, ptr addrspace(1) %px3_0, align 16
  %px4_b0x3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 4
  %xv1_b0x3 = load <4 x float>, ptr addrspace(1) %px4_b0x3, align 16
  %xe0_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 0
  %xe1_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 1
  %xe2_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 2
  %xe3_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 3
  %xe4_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 0
  %xe5_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 1
  %xe6_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 2
  %xe7_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 3
  %s01_b0x3 = fadd float %xe0_b0x3, %xe1_b0x3
  %s23_b0x3 = fadd float %xe2_b0x3, %xe3_b0x3
  %s45_b0x3 = fadd float %xe4_b0x3, %xe5_b0x3
  %s67_b0x3 = fadd float %xe6_b0x3, %xe7_b0x3
  %s03_b0x3 = fadd float %s01_b0x3, %s23_b0x3
  %s47_b0x3 = fadd float %s45_b0x3, %s67_b0x3
  %sx_b0x3  = fadd float %s03_b0x3, %s47_b0x3
  %pa0_b0d3 = fmul float %wf0_b0, %xe0_b0x3
  %pb0_b0d3 = fmul float %wf1_b0, %xe1_b0x3
  %pa1_b0d3 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x3, float %pa0_b0d3)
  %pb1_b0d3 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x3, float %pb0_b0d3)
  %pa2_b0d3 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x3, float %pa1_b0d3)
  %pb2_b0d3 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x3, float %pb1_b0d3)
  %pa3_b0d3 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x3, float %pa2_b0d3)
  %pb3_b0d3 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x3, float %pb2_b0d3)
  %dq_b0d3  = fadd float %pa3_b0d3, %pb3_b0d3
  %dot_b0d3 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x3, float %dq_b0d3)
  %a3_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d3, float %a3)
  %xv0_b0x4 = load <4 x float>, ptr addrspace(1) %px4_0, align 16
  %px4_b0x4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 4
  %xv1_b0x4 = load <4 x float>, ptr addrspace(1) %px4_b0x4, align 16
  %xe0_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 0
  %xe1_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 1
  %xe2_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 2
  %xe3_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 3
  %xe4_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 0
  %xe5_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 1
  %xe6_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 2
  %xe7_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 3
  %s01_b0x4 = fadd float %xe0_b0x4, %xe1_b0x4
  %s23_b0x4 = fadd float %xe2_b0x4, %xe3_b0x4
  %s45_b0x4 = fadd float %xe4_b0x4, %xe5_b0x4
  %s67_b0x4 = fadd float %xe6_b0x4, %xe7_b0x4
  %s03_b0x4 = fadd float %s01_b0x4, %s23_b0x4
  %s47_b0x4 = fadd float %s45_b0x4, %s67_b0x4
  %sx_b0x4  = fadd float %s03_b0x4, %s47_b0x4
  %pa0_b0d4 = fmul float %wf0_b0, %xe0_b0x4
  %pb0_b0d4 = fmul float %wf1_b0, %xe1_b0x4
  %pa1_b0d4 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x4, float %pa0_b0d4)
  %pb1_b0d4 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x4, float %pb0_b0d4)
  %pa2_b0d4 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x4, float %pa1_b0d4)
  %pb2_b0d4 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x4, float %pb1_b0d4)
  %pa3_b0d4 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x4, float %pa2_b0d4)
  %pb3_b0d4 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x4, float %pb2_b0d4)
  %dq_b0d4  = fadd float %pa3_b0d4, %pb3_b0d4
  %dot_b0d4 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x4, float %dq_b0d4)
  %a4_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d4, float %a4)
  %qs32_b1 = zext i8 %qs_b1 to i32
  %qh32_b1 = zext i8 %qh_b1 to i32
  %qhh_b1  = shl i32 %qh32_b1, %qh_shift
  %qhm_b1  = and i32 %qhh_b1, 1792
  %gi_b1   = or i32 %qs32_b1, %qhm_b1
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %gh_b1   = bitcast <4 x i32> %graw_b1 to <8 x half>
  %s0_b1   = trunc i32 %sclo_b1 to i16
  %s1r_b1  = lshr i32 %sclo_b1, 16
  %s1_b1   = trunc i32 %s1r_b1 to i16
  %s2_b1   = trunc i32 %schi_b1 to i16
  %s3r_b1  = lshr i32 %schi_b1, 16
  %s3_b1   = trunc i32 %s3r_b1 to i16
  %u0_b1   = lshr i16 %s0_b1, 12
  %u1a_b1  = lshr i16 %s1_b1, 8
  %u1_b1   = and i16 %u1a_b1, 240
  %u2a_b1  = lshr i16 %s2_b1, 4
  %u2_b1   = and i16 %u2a_b1, 3840
  %u3_b1   = and i16 %s3_b1, 61440
  %t01_b1  = or i16 %u0_b1, %u1_b1
  %t23_b1  = or i16 %u2_b1, %u3_b1
  %dfi_b1  = or i16 %t01_b1, %t23_b1
  %dfh_b1  = bitcast i16 %dfi_b1 to half
  %df_b1   = fpext half %dfh_b1 to float
  %scw_b1  = select i1 %use_hi, i32 %schi_b1, i32 %sclo_b1
  %scv_b1  = lshr i32 %scw_b1, %sc_wsh
  %scr_b1  = lshr i32 %scv_b1, %sc_sh
  %sc3_b1  = and i32 %scr_b1, 7
  %sc2_b1  = shl i32 %sc3_b1, 1
  %sco_b1  = or i32 %sc2_b1, 1
  %scf_b1  = uitofp i32 %sco_b1 to float
  %sc_b1   = fmul float %df_b1, %scf_b1
  %db_b1   = and i32 %qh32_b1, %d_mask
  %dn_b1   = icmp ne i32 %db_b1, 0
  %del_b1  = select i1 %dn_b1, float -1.250000e-01, float 1.250000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %s01_b1x0 = fadd float %xe0_b1x0, %xe1_b1x0
  %s23_b1x0 = fadd float %xe2_b1x0, %xe3_b1x0
  %s45_b1x0 = fadd float %xe4_b1x0, %xe5_b1x0
  %s67_b1x0 = fadd float %xe6_b1x0, %xe7_b1x0
  %s03_b1x0 = fadd float %s01_b1x0, %s23_b1x0
  %s47_b1x0 = fadd float %s45_b1x0, %s67_b1x0
  %sx_b1x0  = fadd float %s03_b1x0, %s47_b1x0
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %dot_b1d0 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x0, float %dq_b1d0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %s01_b1x1 = fadd float %xe0_b1x1, %xe1_b1x1
  %s23_b1x1 = fadd float %xe2_b1x1, %xe3_b1x1
  %s45_b1x1 = fadd float %xe4_b1x1, %xe5_b1x1
  %s67_b1x1 = fadd float %xe6_b1x1, %xe7_b1x1
  %s03_b1x1 = fadd float %s01_b1x1, %s23_b1x1
  %s47_b1x1 = fadd float %s45_b1x1, %s67_b1x1
  %sx_b1x1  = fadd float %s03_b1x1, %s47_b1x1
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %dot_b1d1 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x1, float %dq_b1d1)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d1, float %a1_0)
  %xv0_b1x2 = load <4 x float>, ptr addrspace(1) %px2_1, align 16
  %px4_b1x2 = getelementptr inbounds float, ptr addrspace(1) %px2_1, i64 4
  %xv1_b1x2 = load <4 x float>, ptr addrspace(1) %px4_b1x2, align 16
  %xe0_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 0
  %xe1_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 1
  %xe2_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 2
  %xe3_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 3
  %xe4_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 0
  %xe5_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 1
  %xe6_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 2
  %xe7_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 3
  %s01_b1x2 = fadd float %xe0_b1x2, %xe1_b1x2
  %s23_b1x2 = fadd float %xe2_b1x2, %xe3_b1x2
  %s45_b1x2 = fadd float %xe4_b1x2, %xe5_b1x2
  %s67_b1x2 = fadd float %xe6_b1x2, %xe7_b1x2
  %s03_b1x2 = fadd float %s01_b1x2, %s23_b1x2
  %s47_b1x2 = fadd float %s45_b1x2, %s67_b1x2
  %sx_b1x2  = fadd float %s03_b1x2, %s47_b1x2
  %pa0_b1d2 = fmul float %wf0_b1, %xe0_b1x2
  %pb0_b1d2 = fmul float %wf1_b1, %xe1_b1x2
  %pa1_b1d2 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x2, float %pa0_b1d2)
  %pb1_b1d2 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x2, float %pb0_b1d2)
  %pa2_b1d2 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x2, float %pa1_b1d2)
  %pb2_b1d2 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x2, float %pb1_b1d2)
  %pa3_b1d2 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x2, float %pa2_b1d2)
  %pb3_b1d2 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x2, float %pb2_b1d2)
  %dq_b1d2  = fadd float %pa3_b1d2, %pb3_b1d2
  %dot_b1d2 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x2, float %dq_b1d2)
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d2, float %a2_0)
  %xv0_b1x3 = load <4 x float>, ptr addrspace(1) %px3_1, align 16
  %px4_b1x3 = getelementptr inbounds float, ptr addrspace(1) %px3_1, i64 4
  %xv1_b1x3 = load <4 x float>, ptr addrspace(1) %px4_b1x3, align 16
  %xe0_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 0
  %xe1_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 1
  %xe2_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 2
  %xe3_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 3
  %xe4_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 0
  %xe5_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 1
  %xe6_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 2
  %xe7_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 3
  %s01_b1x3 = fadd float %xe0_b1x3, %xe1_b1x3
  %s23_b1x3 = fadd float %xe2_b1x3, %xe3_b1x3
  %s45_b1x3 = fadd float %xe4_b1x3, %xe5_b1x3
  %s67_b1x3 = fadd float %xe6_b1x3, %xe7_b1x3
  %s03_b1x3 = fadd float %s01_b1x3, %s23_b1x3
  %s47_b1x3 = fadd float %s45_b1x3, %s67_b1x3
  %sx_b1x3  = fadd float %s03_b1x3, %s47_b1x3
  %pa0_b1d3 = fmul float %wf0_b1, %xe0_b1x3
  %pb0_b1d3 = fmul float %wf1_b1, %xe1_b1x3
  %pa1_b1d3 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x3, float %pa0_b1d3)
  %pb1_b1d3 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x3, float %pb0_b1d3)
  %pa2_b1d3 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x3, float %pa1_b1d3)
  %pb2_b1d3 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x3, float %pb1_b1d3)
  %pa3_b1d3 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x3, float %pa2_b1d3)
  %pb3_b1d3 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x3, float %pb2_b1d3)
  %dq_b1d3  = fadd float %pa3_b1d3, %pb3_b1d3
  %dot_b1d3 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x3, float %dq_b1d3)
  %a3_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d3, float %a3_0)
  %xv0_b1x4 = load <4 x float>, ptr addrspace(1) %px4_1, align 16
  %px4_b1x4 = getelementptr inbounds float, ptr addrspace(1) %px4_1, i64 4
  %xv1_b1x4 = load <4 x float>, ptr addrspace(1) %px4_b1x4, align 16
  %xe0_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 0
  %xe1_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 1
  %xe2_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 2
  %xe3_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 3
  %xe4_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 0
  %xe5_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 1
  %xe6_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 2
  %xe7_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 3
  %s01_b1x4 = fadd float %xe0_b1x4, %xe1_b1x4
  %s23_b1x4 = fadd float %xe2_b1x4, %xe3_b1x4
  %s45_b1x4 = fadd float %xe4_b1x4, %xe5_b1x4
  %s67_b1x4 = fadd float %xe6_b1x4, %xe7_b1x4
  %s03_b1x4 = fadd float %s01_b1x4, %s23_b1x4
  %s47_b1x4 = fadd float %s45_b1x4, %s67_b1x4
  %sx_b1x4  = fadd float %s03_b1x4, %s47_b1x4
  %pa0_b1d4 = fmul float %wf0_b1, %xe0_b1x4
  %pb0_b1d4 = fmul float %wf1_b1, %xe1_b1x4
  %pa1_b1d4 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x4, float %pa0_b1d4)
  %pb1_b1d4 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x4, float %pb0_b1d4)
  %pa2_b1d4 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x4, float %pa1_b1d4)
  %pb2_b1d4 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x4, float %pb1_b1d4)
  %pa3_b1d4 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x4, float %pa2_b1d4)
  %pb3_b1d4 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x4, float %pb2_b1d4)
  %dq_b1d4  = fadd float %pa3_b1d4, %pb3_b1d4
  %dot_b1d4 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x4, float %dq_b1d4)
  %a4_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d4, float %a4_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %at2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %at3 = phi float [ 0.0, %prep ], [ %a3_1, %loop2 ]
  %at4 = phi float [ 0.0, %prep ], [ %a4_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 56
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kbt
  %pxt3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kbt
  %pxt4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kbt
  %psc0_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 48
  %sclo_bt = load i32, ptr addrspace(1) %psc0_bt, align 4
  %psc4_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 52
  %schi_bt = load i32, ptr addrspace(1) %psc4_bt, align 4
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lane64
  %qs_bt   = load i8, ptr addrspace(1) %pqs_bt, align 1
  %pqh_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_off64
  %qh_bt   = load i8, ptr addrspace(1) %pqh_bt, align 1
  %qs32_bt = zext i8 %qs_bt to i32
  %qh32_bt = zext i8 %qh_bt to i32
  %qhh_bt  = shl i32 %qh32_bt, %qh_shift
  %qhm_bt  = and i32 %qhh_bt, 1792
  %gi_bt   = or i32 %qs32_bt, %qhm_bt
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %gh_bt   = bitcast <4 x i32> %graw_bt to <8 x half>
  %s0_bt   = trunc i32 %sclo_bt to i16
  %s1r_bt  = lshr i32 %sclo_bt, 16
  %s1_bt   = trunc i32 %s1r_bt to i16
  %s2_bt   = trunc i32 %schi_bt to i16
  %s3r_bt  = lshr i32 %schi_bt, 16
  %s3_bt   = trunc i32 %s3r_bt to i16
  %u0_bt   = lshr i16 %s0_bt, 12
  %u1a_bt  = lshr i16 %s1_bt, 8
  %u1_bt   = and i16 %u1a_bt, 240
  %u2a_bt  = lshr i16 %s2_bt, 4
  %u2_bt   = and i16 %u2a_bt, 3840
  %u3_bt   = and i16 %s3_bt, 61440
  %t01_bt  = or i16 %u0_bt, %u1_bt
  %t23_bt  = or i16 %u2_bt, %u3_bt
  %dfi_bt  = or i16 %t01_bt, %t23_bt
  %dfh_bt  = bitcast i16 %dfi_bt to half
  %df_bt   = fpext half %dfh_bt to float
  %scw_bt  = select i1 %use_hi, i32 %schi_bt, i32 %sclo_bt
  %scv_bt  = lshr i32 %scw_bt, %sc_wsh
  %scr_bt  = lshr i32 %scv_bt, %sc_sh
  %sc3_bt  = and i32 %scr_bt, 7
  %sc2_bt  = shl i32 %sc3_bt, 1
  %sco_bt  = or i32 %sc2_bt, 1
  %scf_bt  = uitofp i32 %sco_bt to float
  %sc_bt   = fmul float %df_bt, %scf_bt
  %db_bt   = and i32 %qh32_bt, %d_mask
  %dn_bt   = icmp ne i32 %db_bt, 0
  %del_bt  = select i1 %dn_bt, float -1.250000e-01, float 1.250000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %s01_btx0 = fadd float %xe0_btx0, %xe1_btx0
  %s23_btx0 = fadd float %xe2_btx0, %xe3_btx0
  %s45_btx0 = fadd float %xe4_btx0, %xe5_btx0
  %s67_btx0 = fadd float %xe6_btx0, %xe7_btx0
  %s03_btx0 = fadd float %s01_btx0, %s23_btx0
  %s47_btx0 = fadd float %s45_btx0, %s67_btx0
  %sx_btx0  = fadd float %s03_btx0, %s47_btx0
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %dot_btd0 = call float @llvm.fma.f32(float %del_bt, float %sx_btx0, float %dq_btd0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %s01_btx1 = fadd float %xe0_btx1, %xe1_btx1
  %s23_btx1 = fadd float %xe2_btx1, %xe3_btx1
  %s45_btx1 = fadd float %xe4_btx1, %xe5_btx1
  %s67_btx1 = fadd float %xe6_btx1, %xe7_btx1
  %s03_btx1 = fadd float %s01_btx1, %s23_btx1
  %s47_btx1 = fadd float %s45_btx1, %s67_btx1
  %sx_btx1  = fadd float %s03_btx1, %s47_btx1
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %dot_btd1 = call float @llvm.fma.f32(float %del_bt, float %sx_btx1, float %dq_btd1)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd1, float %at1)
  %xv0_btx2 = load <4 x float>, ptr addrspace(1) %pxt2, align 16
  %px4_btx2 = getelementptr inbounds float, ptr addrspace(1) %pxt2, i64 4
  %xv1_btx2 = load <4 x float>, ptr addrspace(1) %px4_btx2, align 16
  %xe0_btx2 = extractelement <4 x float> %xv0_btx2, i32 0
  %xe1_btx2 = extractelement <4 x float> %xv0_btx2, i32 1
  %xe2_btx2 = extractelement <4 x float> %xv0_btx2, i32 2
  %xe3_btx2 = extractelement <4 x float> %xv0_btx2, i32 3
  %xe4_btx2 = extractelement <4 x float> %xv1_btx2, i32 0
  %xe5_btx2 = extractelement <4 x float> %xv1_btx2, i32 1
  %xe6_btx2 = extractelement <4 x float> %xv1_btx2, i32 2
  %xe7_btx2 = extractelement <4 x float> %xv1_btx2, i32 3
  %s01_btx2 = fadd float %xe0_btx2, %xe1_btx2
  %s23_btx2 = fadd float %xe2_btx2, %xe3_btx2
  %s45_btx2 = fadd float %xe4_btx2, %xe5_btx2
  %s67_btx2 = fadd float %xe6_btx2, %xe7_btx2
  %s03_btx2 = fadd float %s01_btx2, %s23_btx2
  %s47_btx2 = fadd float %s45_btx2, %s67_btx2
  %sx_btx2  = fadd float %s03_btx2, %s47_btx2
  %pa0_btd2 = fmul float %wf0_bt, %xe0_btx2
  %pb0_btd2 = fmul float %wf1_bt, %xe1_btx2
  %pa1_btd2 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx2, float %pa0_btd2)
  %pb1_btd2 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx2, float %pb0_btd2)
  %pa2_btd2 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx2, float %pa1_btd2)
  %pb2_btd2 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx2, float %pb1_btd2)
  %pa3_btd2 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx2, float %pa2_btd2)
  %pb3_btd2 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx2, float %pb2_btd2)
  %dq_btd2  = fadd float %pa3_btd2, %pb3_btd2
  %dot_btd2 = call float @llvm.fma.f32(float %del_bt, float %sx_btx2, float %dq_btd2)
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd2, float %at2)
  %xv0_btx3 = load <4 x float>, ptr addrspace(1) %pxt3, align 16
  %px4_btx3 = getelementptr inbounds float, ptr addrspace(1) %pxt3, i64 4
  %xv1_btx3 = load <4 x float>, ptr addrspace(1) %px4_btx3, align 16
  %xe0_btx3 = extractelement <4 x float> %xv0_btx3, i32 0
  %xe1_btx3 = extractelement <4 x float> %xv0_btx3, i32 1
  %xe2_btx3 = extractelement <4 x float> %xv0_btx3, i32 2
  %xe3_btx3 = extractelement <4 x float> %xv0_btx3, i32 3
  %xe4_btx3 = extractelement <4 x float> %xv1_btx3, i32 0
  %xe5_btx3 = extractelement <4 x float> %xv1_btx3, i32 1
  %xe6_btx3 = extractelement <4 x float> %xv1_btx3, i32 2
  %xe7_btx3 = extractelement <4 x float> %xv1_btx3, i32 3
  %s01_btx3 = fadd float %xe0_btx3, %xe1_btx3
  %s23_btx3 = fadd float %xe2_btx3, %xe3_btx3
  %s45_btx3 = fadd float %xe4_btx3, %xe5_btx3
  %s67_btx3 = fadd float %xe6_btx3, %xe7_btx3
  %s03_btx3 = fadd float %s01_btx3, %s23_btx3
  %s47_btx3 = fadd float %s45_btx3, %s67_btx3
  %sx_btx3  = fadd float %s03_btx3, %s47_btx3
  %pa0_btd3 = fmul float %wf0_bt, %xe0_btx3
  %pb0_btd3 = fmul float %wf1_bt, %xe1_btx3
  %pa1_btd3 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx3, float %pa0_btd3)
  %pb1_btd3 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx3, float %pb0_btd3)
  %pa2_btd3 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx3, float %pa1_btd3)
  %pb2_btd3 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx3, float %pb1_btd3)
  %pa3_btd3 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx3, float %pa2_btd3)
  %pb3_btd3 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx3, float %pb2_btd3)
  %dq_btd3  = fadd float %pa3_btd3, %pb3_btd3
  %dot_btd3 = call float @llvm.fma.f32(float %del_bt, float %sx_btx3, float %dq_btd3)
  %af3 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd3, float %at3)
  %xv0_btx4 = load <4 x float>, ptr addrspace(1) %pxt4, align 16
  %px4_btx4 = getelementptr inbounds float, ptr addrspace(1) %pxt4, i64 4
  %xv1_btx4 = load <4 x float>, ptr addrspace(1) %px4_btx4, align 16
  %xe0_btx4 = extractelement <4 x float> %xv0_btx4, i32 0
  %xe1_btx4 = extractelement <4 x float> %xv0_btx4, i32 1
  %xe2_btx4 = extractelement <4 x float> %xv0_btx4, i32 2
  %xe3_btx4 = extractelement <4 x float> %xv0_btx4, i32 3
  %xe4_btx4 = extractelement <4 x float> %xv1_btx4, i32 0
  %xe5_btx4 = extractelement <4 x float> %xv1_btx4, i32 1
  %xe6_btx4 = extractelement <4 x float> %xv1_btx4, i32 2
  %xe7_btx4 = extractelement <4 x float> %xv1_btx4, i32 3
  %s01_btx4 = fadd float %xe0_btx4, %xe1_btx4
  %s23_btx4 = fadd float %xe2_btx4, %xe3_btx4
  %s45_btx4 = fadd float %xe4_btx4, %xe5_btx4
  %s67_btx4 = fadd float %xe6_btx4, %xe7_btx4
  %s03_btx4 = fadd float %s01_btx4, %s23_btx4
  %s47_btx4 = fadd float %s45_btx4, %s67_btx4
  %sx_btx4  = fadd float %s03_btx4, %s47_btx4
  %pa0_btd4 = fmul float %wf0_bt, %xe0_btx4
  %pb0_btd4 = fmul float %wf1_bt, %xe1_btx4
  %pa1_btd4 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx4, float %pa0_btd4)
  %pb1_btd4 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx4, float %pb0_btd4)
  %pa2_btd4 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx4, float %pa1_btd4)
  %pb2_btd4 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx4, float %pb1_btd4)
  %pa3_btd4 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx4, float %pa2_btd4)
  %pb3_btd4 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx4, float %pb2_btd4)
  %dq_btd4  = fadd float %pa3_btd4, %pb3_btd4
  %dot_btd4 = call float @llvm.fma.f32(float %del_bt, float %sx_btx4, float %dq_btd4)
  %af4 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd4, float %at4)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %ar2 = phi float [ %at2, %chk_t ], [ %af2, %tail ]
  %ar3 = phi float [ %at3, %chk_t ], [ %af3, %tail ]
  %ar4 = phi float [ %at4, %chk_t ], [ %af4, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %s2 = call float @w4_wave32_sum(float %ar2)
  %s3 = call float @w4_wave32_sum(float %ar3)
  %s4 = call float @w4_wave32_sum(float %ar4)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %sb0, label %sn0
sb0:
  %v0  = fmul float %s0, %w0
  %yo0 = mul i64 0, %M64
  %yi0 = add i64 %yo0, %row64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi0
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  br i1 %cb1, label %sb1, label %sn1
sb1:
  %v1  = fmul float %s1, %w1
  %yo1 = mul i64 1, %M64
  %yi1 = add i64 %yo1, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi1
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  br i1 %cb2, label %sb2, label %sn2
sb2:
  %v2  = fmul float %s2, %w2
  %yo2 = mul i64 2, %M64
  %yi2 = add i64 %yo2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi2
  br i1 %da, label %sa2, label %ss2
sa2:
  %o2  = load float, ptr addrspace(1) %py2, align 4
  %n2  = fadd float %o2, %v2
  store float %n2, ptr addrspace(1) %py2, align 4
  br label %sn2
ss2:
  store float %v2, ptr addrspace(1) %py2, align 4
  br label %sn2
sn2:
  br i1 %cb3, label %sb3, label %sn3
sb3:
  %v3  = fmul float %s3, %w3
  %yo3 = mul i64 3, %M64
  %yi3 = add i64 %yo3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi3
  br i1 %da, label %sa3, label %ss3
sa3:
  %o3  = load float, ptr addrspace(1) %py3, align 4
  %n3  = fadd float %o3, %v3
  store float %n3, ptr addrspace(1) %py3, align 4
  br label %sn3
ss3:
  store float %v3, ptr addrspace(1) %py3, align 4
  br label %sn3
sn3:
  br i1 %cb4, label %sb4, label %sn4
sb4:
  %v4  = fmul float %s4, %w4
  %yo4 = mul i64 4, %M64
  %yi4 = add i64 %yo4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi4
  br i1 %da, label %sa4, label %ss4
sa4:
  %o4  = load float, ptr addrspace(1) %py4, align 4
  %n4  = fadd float %o4, %v4
  store float %n4, ptr addrspace(1) %py4, align 4
  br label %sn4
ss4:
  store float %v4, ptr addrspace(1) %py4, align 4
  br label %sn4
sn4:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_moe_gu_swiglu_iq2xxs_v2_w32 — 2x Upfront MLP Prefetched Fused Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xxs_v2_w32(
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
  %qs_bo64 = zext i32 %qs_bo0 to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %g_sh    = shl i32 %l, 3
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %x_lbase = getelementptr inbounds float, ptr addrspace(1) %x, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %accg = phi float [ 0.0, %prep ], [ %accg_1, %loop2 ]
  %accu = phi float [ 0.0, %prep ], [ %accu_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %bg0  = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bg1  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 66
  %bu0  = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %bu1  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 66
  %kb64 = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  ; Issue ALL 4 weight blocks upfront (4x DRAM MLP!) + x0, x1
  %d_g0    = call float @w4_load_f16(ptr addrspace(1) %bg0)
  %pqs_g0  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 %qs_bo64
  %q32_g0  = load i32, ptr addrspace(1) %pqs_g0, align 2
  %psg_g0  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 %sg_bo64
  %s32_g0  = load i32, ptr addrspace(1) %psg_g0, align 2
  %d_u0    = call float @w4_load_f16(ptr addrspace(1) %bu0)
  %pqs_u0  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 %qs_bo64
  %q32_u0  = load i32, ptr addrspace(1) %pqs_u0, align 2
  %psg_u0  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 %sg_bo64
  %s32_u0  = load i32, ptr addrspace(1) %psg_u0, align 2
  %d_g1    = call float @w4_load_f16(ptr addrspace(1) %bg1)
  %pqs_g1  = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 %qs_bo64
  %q32_g1  = load i32, ptr addrspace(1) %pqs_g1, align 2
  %psg_g1  = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 %sg_bo64
  %s32_g1  = load i32, ptr addrspace(1) %psg_g1, align 2
  %d_u1    = call float @w4_load_f16(ptr addrspace(1) %bu1)
  %pqs_u1  = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 %qs_bo64
  %q32_u1  = load i32, ptr addrspace(1) %pqs_u1, align 2
  %psg_u1  = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 %sg_bo64
  %s32_u1  = load i32, ptr addrspace(1) %psg_u1, align 2
  %xv0_x0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_x0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %xv1_x0 = load <4 x float>, ptr addrspace(1) %px4_x0, align 16
  %xe0_x0 = extractelement <4 x float> %xv0_x0, i32 0
  %xe1_x0 = extractelement <4 x float> %xv0_x0, i32 1
  %xe2_x0 = extractelement <4 x float> %xv0_x0, i32 2
  %xe3_x0 = extractelement <4 x float> %xv0_x0, i32 3
  %xe4_x0 = extractelement <4 x float> %xv1_x0, i32 0
  %xe5_x0 = extractelement <4 x float> %xv1_x0, i32 1
  %xe6_x0 = extractelement <4 x float> %xv1_x0, i32 2
  %xe7_x0 = extractelement <4 x float> %xv1_x0, i32 3
  %xv0_x1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_x1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %xv1_x1 = load <4 x float>, ptr addrspace(1) %px4_x1, align 16
  %xe0_x1 = extractelement <4 x float> %xv0_x1, i32 0
  %xe1_x1 = extractelement <4 x float> %xv0_x1, i32 1
  %xe2_x1 = extractelement <4 x float> %xv0_x1, i32 2
  %xe3_x1 = extractelement <4 x float> %xv0_x1, i32 3
  %xe4_x1 = extractelement <4 x float> %xv1_x1, i32 0
  %xe5_x1 = extractelement <4 x float> %xv1_x1, i32 1
  %xe6_x1 = extractelement <4 x float> %xv1_x1, i32 2
  %xe7_x1 = extractelement <4 x float> %xv1_x1, i32 3
  %qsh_g0  = lshr i32 %q32_g0, %g_sh
  %qi_g0   = and i32 %qsh_g0, 255
  %qi64_g0 = zext i32 %qi_g0 to i64
  %pg_g0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_g0
  %graw_g0 = load <4 x i32>, ptr addrspace(1) %pg_g0, align 16
  %sir_g0  = lshr i32 %s32_g0, %sig_sh
  %si_g0   = and i32 %sir_g0, 127
  %si64_g0 = zext i32 %si_g0 to i64
  %ps_g0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g0
  %sm_g0   = load <4 x i32>, ptr addrspace(1) %ps_g0, align 16
  %gs_g0   = xor <4 x i32> %graw_g0, %sm_g0
  %gh_g0   = bitcast <4 x i32> %gs_g0 to <8 x half>
  %scr_g0  = lshr i32 %s32_g0, 28
  %scf_g0  = uitofp i32 %scr_g0 to float
  %sch_g0  = fadd float %scf_g0, 5.000000e-01
  %dba_g0  = fmul float %d_g0, %sch_g0
  %sc_g0   = fmul float %dba_g0, 2.500000e-01
  %wh0_g0 = extractelement <8 x half> %gh_g0, i32 0
  %wf0_g0 = fpext half %wh0_g0 to float
  %wh1_g0 = extractelement <8 x half> %gh_g0, i32 1
  %wf1_g0 = fpext half %wh1_g0 to float
  %wh2_g0 = extractelement <8 x half> %gh_g0, i32 2
  %wf2_g0 = fpext half %wh2_g0 to float
  %wh3_g0 = extractelement <8 x half> %gh_g0, i32 3
  %wf3_g0 = fpext half %wh3_g0 to float
  %wh4_g0 = extractelement <8 x half> %gh_g0, i32 4
  %wf4_g0 = fpext half %wh4_g0 to float
  %wh5_g0 = extractelement <8 x half> %gh_g0, i32 5
  %wf5_g0 = fpext half %wh5_g0 to float
  %wh6_g0 = extractelement <8 x half> %gh_g0, i32 6
  %wf6_g0 = fpext half %wh6_g0 to float
  %wh7_g0 = extractelement <8 x half> %gh_g0, i32 7
  %wf7_g0 = fpext half %wh7_g0 to float
  %pa0_dg0 = fmul float %wf0_g0, %xe0_x0
  %pb0_dg0 = fmul float %wf1_g0, %xe1_x0
  %pa1_dg0 = call float @llvm.fma.f32(float %wf2_g0, float %xe2_x0, float %pa0_dg0)
  %pb1_dg0 = call float @llvm.fma.f32(float %wf3_g0, float %xe3_x0, float %pb0_dg0)
  %pa2_dg0 = call float @llvm.fma.f32(float %wf4_g0, float %xe4_x0, float %pa1_dg0)
  %pb2_dg0 = call float @llvm.fma.f32(float %wf5_g0, float %xe5_x0, float %pb1_dg0)
  %pa3_dg0 = call float @llvm.fma.f32(float %wf6_g0, float %xe6_x0, float %pa2_dg0)
  %pb3_dg0 = call float @llvm.fma.f32(float %wf7_g0, float %xe7_x0, float %pb2_dg0)
  %dq_dg0  = fadd float %pa3_dg0, %pb3_dg0
  %accg_0 = call float @llvm.fma.f32(float %sc_g0, float %dq_dg0, float %accg)
  %qsh_u0  = lshr i32 %q32_u0, %g_sh
  %qi_u0   = and i32 %qsh_u0, 255
  %qi64_u0 = zext i32 %qi_u0 to i64
  %pg_u0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_u0
  %graw_u0 = load <4 x i32>, ptr addrspace(1) %pg_u0, align 16
  %sir_u0  = lshr i32 %s32_u0, %sig_sh
  %si_u0   = and i32 %sir_u0, 127
  %si64_u0 = zext i32 %si_u0 to i64
  %ps_u0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u0
  %sm_u0   = load <4 x i32>, ptr addrspace(1) %ps_u0, align 16
  %gs_u0   = xor <4 x i32> %graw_u0, %sm_u0
  %gh_u0   = bitcast <4 x i32> %gs_u0 to <8 x half>
  %scr_u0  = lshr i32 %s32_u0, 28
  %scf_u0  = uitofp i32 %scr_u0 to float
  %sch_u0  = fadd float %scf_u0, 5.000000e-01
  %dba_u0  = fmul float %d_u0, %sch_u0
  %sc_u0   = fmul float %dba_u0, 2.500000e-01
  %wh0_u0 = extractelement <8 x half> %gh_u0, i32 0
  %wf0_u0 = fpext half %wh0_u0 to float
  %wh1_u0 = extractelement <8 x half> %gh_u0, i32 1
  %wf1_u0 = fpext half %wh1_u0 to float
  %wh2_u0 = extractelement <8 x half> %gh_u0, i32 2
  %wf2_u0 = fpext half %wh2_u0 to float
  %wh3_u0 = extractelement <8 x half> %gh_u0, i32 3
  %wf3_u0 = fpext half %wh3_u0 to float
  %wh4_u0 = extractelement <8 x half> %gh_u0, i32 4
  %wf4_u0 = fpext half %wh4_u0 to float
  %wh5_u0 = extractelement <8 x half> %gh_u0, i32 5
  %wf5_u0 = fpext half %wh5_u0 to float
  %wh6_u0 = extractelement <8 x half> %gh_u0, i32 6
  %wf6_u0 = fpext half %wh6_u0 to float
  %wh7_u0 = extractelement <8 x half> %gh_u0, i32 7
  %wf7_u0 = fpext half %wh7_u0 to float
  %pa0_du0 = fmul float %wf0_u0, %xe0_x0
  %pb0_du0 = fmul float %wf1_u0, %xe1_x0
  %pa1_du0 = call float @llvm.fma.f32(float %wf2_u0, float %xe2_x0, float %pa0_du0)
  %pb1_du0 = call float @llvm.fma.f32(float %wf3_u0, float %xe3_x0, float %pb0_du0)
  %pa2_du0 = call float @llvm.fma.f32(float %wf4_u0, float %xe4_x0, float %pa1_du0)
  %pb2_du0 = call float @llvm.fma.f32(float %wf5_u0, float %xe5_x0, float %pb1_du0)
  %pa3_du0 = call float @llvm.fma.f32(float %wf6_u0, float %xe6_x0, float %pa2_du0)
  %pb3_du0 = call float @llvm.fma.f32(float %wf7_u0, float %xe7_x0, float %pb2_du0)
  %dq_du0  = fadd float %pa3_du0, %pb3_du0
  %accu_0 = call float @llvm.fma.f32(float %sc_u0, float %dq_du0, float %accu)
  %qsh_g1  = lshr i32 %q32_g1, %g_sh
  %qi_g1   = and i32 %qsh_g1, 255
  %qi64_g1 = zext i32 %qi_g1 to i64
  %pg_g1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_g1
  %graw_g1 = load <4 x i32>, ptr addrspace(1) %pg_g1, align 16
  %sir_g1  = lshr i32 %s32_g1, %sig_sh
  %si_g1   = and i32 %sir_g1, 127
  %si64_g1 = zext i32 %si_g1 to i64
  %ps_g1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g1
  %sm_g1   = load <4 x i32>, ptr addrspace(1) %ps_g1, align 16
  %gs_g1   = xor <4 x i32> %graw_g1, %sm_g1
  %gh_g1   = bitcast <4 x i32> %gs_g1 to <8 x half>
  %scr_g1  = lshr i32 %s32_g1, 28
  %scf_g1  = uitofp i32 %scr_g1 to float
  %sch_g1  = fadd float %scf_g1, 5.000000e-01
  %dba_g1  = fmul float %d_g1, %sch_g1
  %sc_g1   = fmul float %dba_g1, 2.500000e-01
  %wh0_g1 = extractelement <8 x half> %gh_g1, i32 0
  %wf0_g1 = fpext half %wh0_g1 to float
  %wh1_g1 = extractelement <8 x half> %gh_g1, i32 1
  %wf1_g1 = fpext half %wh1_g1 to float
  %wh2_g1 = extractelement <8 x half> %gh_g1, i32 2
  %wf2_g1 = fpext half %wh2_g1 to float
  %wh3_g1 = extractelement <8 x half> %gh_g1, i32 3
  %wf3_g1 = fpext half %wh3_g1 to float
  %wh4_g1 = extractelement <8 x half> %gh_g1, i32 4
  %wf4_g1 = fpext half %wh4_g1 to float
  %wh5_g1 = extractelement <8 x half> %gh_g1, i32 5
  %wf5_g1 = fpext half %wh5_g1 to float
  %wh6_g1 = extractelement <8 x half> %gh_g1, i32 6
  %wf6_g1 = fpext half %wh6_g1 to float
  %wh7_g1 = extractelement <8 x half> %gh_g1, i32 7
  %wf7_g1 = fpext half %wh7_g1 to float
  %pa0_dg1 = fmul float %wf0_g1, %xe0_x1
  %pb0_dg1 = fmul float %wf1_g1, %xe1_x1
  %pa1_dg1 = call float @llvm.fma.f32(float %wf2_g1, float %xe2_x1, float %pa0_dg1)
  %pb1_dg1 = call float @llvm.fma.f32(float %wf3_g1, float %xe3_x1, float %pb0_dg1)
  %pa2_dg1 = call float @llvm.fma.f32(float %wf4_g1, float %xe4_x1, float %pa1_dg1)
  %pb2_dg1 = call float @llvm.fma.f32(float %wf5_g1, float %xe5_x1, float %pb1_dg1)
  %pa3_dg1 = call float @llvm.fma.f32(float %wf6_g1, float %xe6_x1, float %pa2_dg1)
  %pb3_dg1 = call float @llvm.fma.f32(float %wf7_g1, float %xe7_x1, float %pb2_dg1)
  %dq_dg1  = fadd float %pa3_dg1, %pb3_dg1
  %accg_1 = call float @llvm.fma.f32(float %sc_g1, float %dq_dg1, float %accg_0)
  %qsh_u1  = lshr i32 %q32_u1, %g_sh
  %qi_u1   = and i32 %qsh_u1, 255
  %qi64_u1 = zext i32 %qi_u1 to i64
  %pg_u1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_u1
  %graw_u1 = load <4 x i32>, ptr addrspace(1) %pg_u1, align 16
  %sir_u1  = lshr i32 %s32_u1, %sig_sh
  %si_u1   = and i32 %sir_u1, 127
  %si64_u1 = zext i32 %si_u1 to i64
  %ps_u1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u1
  %sm_u1   = load <4 x i32>, ptr addrspace(1) %ps_u1, align 16
  %gs_u1   = xor <4 x i32> %graw_u1, %sm_u1
  %gh_u1   = bitcast <4 x i32> %gs_u1 to <8 x half>
  %scr_u1  = lshr i32 %s32_u1, 28
  %scf_u1  = uitofp i32 %scr_u1 to float
  %sch_u1  = fadd float %scf_u1, 5.000000e-01
  %dba_u1  = fmul float %d_u1, %sch_u1
  %sc_u1   = fmul float %dba_u1, 2.500000e-01
  %wh0_u1 = extractelement <8 x half> %gh_u1, i32 0
  %wf0_u1 = fpext half %wh0_u1 to float
  %wh1_u1 = extractelement <8 x half> %gh_u1, i32 1
  %wf1_u1 = fpext half %wh1_u1 to float
  %wh2_u1 = extractelement <8 x half> %gh_u1, i32 2
  %wf2_u1 = fpext half %wh2_u1 to float
  %wh3_u1 = extractelement <8 x half> %gh_u1, i32 3
  %wf3_u1 = fpext half %wh3_u1 to float
  %wh4_u1 = extractelement <8 x half> %gh_u1, i32 4
  %wf4_u1 = fpext half %wh4_u1 to float
  %wh5_u1 = extractelement <8 x half> %gh_u1, i32 5
  %wf5_u1 = fpext half %wh5_u1 to float
  %wh6_u1 = extractelement <8 x half> %gh_u1, i32 6
  %wf6_u1 = fpext half %wh6_u1 to float
  %wh7_u1 = extractelement <8 x half> %gh_u1, i32 7
  %wf7_u1 = fpext half %wh7_u1 to float
  %pa0_du1 = fmul float %wf0_u1, %xe0_x1
  %pb0_du1 = fmul float %wf1_u1, %xe1_x1
  %pa1_du1 = call float @llvm.fma.f32(float %wf2_u1, float %xe2_x1, float %pa0_du1)
  %pb1_du1 = call float @llvm.fma.f32(float %wf3_u1, float %xe3_x1, float %pb0_du1)
  %pa2_du1 = call float @llvm.fma.f32(float %wf4_u1, float %xe4_x1, float %pa1_du1)
  %pb2_du1 = call float @llvm.fma.f32(float %wf5_u1, float %xe5_x1, float %pb1_du1)
  %pa3_du1 = call float @llvm.fma.f32(float %wf6_u1, float %xe6_x1, float %pa2_du1)
  %pb3_du1 = call float @llvm.fma.f32(float %wf7_u1, float %xe7_x1, float %pb2_du1)
  %dq_du1  = fadd float %pa3_du1, %pb3_du1
  %accu_1 = call float @llvm.fma.f32(float %sc_u1, float %dq_du1, float %accu_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %ag_t = phi float [ 0.0, %prep ], [ %accg_1, %loop2 ]
  %au_t = phi float [ 0.0, %prep ], [ %accu_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 66
  %bgt  = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %bot
  %but  = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kbt
  %d_gt    = call float @w4_load_f16(ptr addrspace(1) %bgt)
  %pqs_gt  = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 %qs_bo64
  %q32_gt  = load i32, ptr addrspace(1) %pqs_gt, align 2
  %psg_gt  = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 %sg_bo64
  %s32_gt  = load i32, ptr addrspace(1) %psg_gt, align 2
  %d_ut    = call float @w4_load_f16(ptr addrspace(1) %but)
  %pqs_ut  = getelementptr inbounds i8, ptr addrspace(1) %but, i64 %qs_bo64
  %q32_ut  = load i32, ptr addrspace(1) %pqs_ut, align 2
  %psg_ut  = getelementptr inbounds i8, ptr addrspace(1) %but, i64 %sg_bo64
  %s32_ut  = load i32, ptr addrspace(1) %psg_ut, align 2
  %xv0_xt = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_xt = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %xv1_xt = load <4 x float>, ptr addrspace(1) %px4_xt, align 16
  %xe0_xt = extractelement <4 x float> %xv0_xt, i32 0
  %xe1_xt = extractelement <4 x float> %xv0_xt, i32 1
  %xe2_xt = extractelement <4 x float> %xv0_xt, i32 2
  %xe3_xt = extractelement <4 x float> %xv0_xt, i32 3
  %xe4_xt = extractelement <4 x float> %xv1_xt, i32 0
  %xe5_xt = extractelement <4 x float> %xv1_xt, i32 1
  %xe6_xt = extractelement <4 x float> %xv1_xt, i32 2
  %xe7_xt = extractelement <4 x float> %xv1_xt, i32 3
  %qsh_gt  = lshr i32 %q32_gt, %g_sh
  %qi_gt   = and i32 %qsh_gt, 255
  %qi64_gt = zext i32 %qi_gt to i64
  %pg_gt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_gt
  %graw_gt = load <4 x i32>, ptr addrspace(1) %pg_gt, align 16
  %sir_gt  = lshr i32 %s32_gt, %sig_sh
  %si_gt   = and i32 %sir_gt, 127
  %si64_gt = zext i32 %si_gt to i64
  %ps_gt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_gt
  %sm_gt   = load <4 x i32>, ptr addrspace(1) %ps_gt, align 16
  %gs_gt   = xor <4 x i32> %graw_gt, %sm_gt
  %gh_gt   = bitcast <4 x i32> %gs_gt to <8 x half>
  %scr_gt  = lshr i32 %s32_gt, 28
  %scf_gt  = uitofp i32 %scr_gt to float
  %sch_gt  = fadd float %scf_gt, 5.000000e-01
  %dba_gt  = fmul float %d_gt, %sch_gt
  %sc_gt   = fmul float %dba_gt, 2.500000e-01
  %wh0_gt = extractelement <8 x half> %gh_gt, i32 0
  %wf0_gt = fpext half %wh0_gt to float
  %wh1_gt = extractelement <8 x half> %gh_gt, i32 1
  %wf1_gt = fpext half %wh1_gt to float
  %wh2_gt = extractelement <8 x half> %gh_gt, i32 2
  %wf2_gt = fpext half %wh2_gt to float
  %wh3_gt = extractelement <8 x half> %gh_gt, i32 3
  %wf3_gt = fpext half %wh3_gt to float
  %wh4_gt = extractelement <8 x half> %gh_gt, i32 4
  %wf4_gt = fpext half %wh4_gt to float
  %wh5_gt = extractelement <8 x half> %gh_gt, i32 5
  %wf5_gt = fpext half %wh5_gt to float
  %wh6_gt = extractelement <8 x half> %gh_gt, i32 6
  %wf6_gt = fpext half %wh6_gt to float
  %wh7_gt = extractelement <8 x half> %gh_gt, i32 7
  %wf7_gt = fpext half %wh7_gt to float
  %pa0_dgt = fmul float %wf0_gt, %xe0_xt
  %pb0_dgt = fmul float %wf1_gt, %xe1_xt
  %pa1_dgt = call float @llvm.fma.f32(float %wf2_gt, float %xe2_xt, float %pa0_dgt)
  %pb1_dgt = call float @llvm.fma.f32(float %wf3_gt, float %xe3_xt, float %pb0_dgt)
  %pa2_dgt = call float @llvm.fma.f32(float %wf4_gt, float %xe4_xt, float %pa1_dgt)
  %pb2_dgt = call float @llvm.fma.f32(float %wf5_gt, float %xe5_xt, float %pb1_dgt)
  %pa3_dgt = call float @llvm.fma.f32(float %wf6_gt, float %xe6_xt, float %pa2_dgt)
  %pb3_dgt = call float @llvm.fma.f32(float %wf7_gt, float %xe7_xt, float %pb2_dgt)
  %dq_dgt  = fadd float %pa3_dgt, %pb3_dgt
  %ag_f = call float @llvm.fma.f32(float %sc_gt, float %dq_dgt, float %ag_t)
  %qsh_ut  = lshr i32 %q32_ut, %g_sh
  %qi_ut   = and i32 %qsh_ut, 255
  %qi64_ut = zext i32 %qi_ut to i64
  %pg_ut   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_ut
  %graw_ut = load <4 x i32>, ptr addrspace(1) %pg_ut, align 16
  %sir_ut  = lshr i32 %s32_ut, %sig_sh
  %si_ut   = and i32 %sir_ut, 127
  %si64_ut = zext i32 %si_ut to i64
  %ps_ut   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_ut
  %sm_ut   = load <4 x i32>, ptr addrspace(1) %ps_ut, align 16
  %gs_ut   = xor <4 x i32> %graw_ut, %sm_ut
  %gh_ut   = bitcast <4 x i32> %gs_ut to <8 x half>
  %scr_ut  = lshr i32 %s32_ut, 28
  %scf_ut  = uitofp i32 %scr_ut to float
  %sch_ut  = fadd float %scf_ut, 5.000000e-01
  %dba_ut  = fmul float %d_ut, %sch_ut
  %sc_ut   = fmul float %dba_ut, 2.500000e-01
  %wh0_ut = extractelement <8 x half> %gh_ut, i32 0
  %wf0_ut = fpext half %wh0_ut to float
  %wh1_ut = extractelement <8 x half> %gh_ut, i32 1
  %wf1_ut = fpext half %wh1_ut to float
  %wh2_ut = extractelement <8 x half> %gh_ut, i32 2
  %wf2_ut = fpext half %wh2_ut to float
  %wh3_ut = extractelement <8 x half> %gh_ut, i32 3
  %wf3_ut = fpext half %wh3_ut to float
  %wh4_ut = extractelement <8 x half> %gh_ut, i32 4
  %wf4_ut = fpext half %wh4_ut to float
  %wh5_ut = extractelement <8 x half> %gh_ut, i32 5
  %wf5_ut = fpext half %wh5_ut to float
  %wh6_ut = extractelement <8 x half> %gh_ut, i32 6
  %wf6_ut = fpext half %wh6_ut to float
  %wh7_ut = extractelement <8 x half> %gh_ut, i32 7
  %wf7_ut = fpext half %wh7_ut to float
  %pa0_dut = fmul float %wf0_ut, %xe0_xt
  %pb0_dut = fmul float %wf1_ut, %xe1_xt
  %pa1_dut = call float @llvm.fma.f32(float %wf2_ut, float %xe2_xt, float %pa0_dut)
  %pb1_dut = call float @llvm.fma.f32(float %wf3_ut, float %xe3_xt, float %pb0_dut)
  %pa2_dut = call float @llvm.fma.f32(float %wf4_ut, float %xe4_xt, float %pa1_dut)
  %pb2_dut = call float @llvm.fma.f32(float %wf5_ut, float %xe5_xt, float %pb1_dut)
  %pa3_dut = call float @llvm.fma.f32(float %wf6_ut, float %xe6_xt, float %pa2_dut)
  %pb3_dut = call float @llvm.fma.f32(float %wf7_ut, float %xe7_xt, float %pb2_dut)
  %dq_dut  = fadd float %pa3_dut, %pb3_dut
  %au_f = call float @llvm.fma.f32(float %sc_ut, float %dq_dut, float %au_t)
  br label %reduce

reduce:
  %ag_r = phi float [ %ag_t, %chk_t ], [ %ag_f, %tail ]
  %au_r = phi float [ %au_t, %chk_t ], [ %au_f, %tail ]
  %g0   = call float @w4_wave32_sum(float %ag_r)
  %u0   = call float @w4_wave32_sum(float %au_r)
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


; ============================================================================
; ds41_moe_down_iq2xxs_v2_w32 — True 2x Upfront MLP Prefetched Fused Down+Reduce!
; ============================================================================
define amdgpu_kernel void @ds41_moe_down_iq2xxs_v2_w32(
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
  %qs_bo64 = zext i32 %qs_bo0 to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %g_sh    = shl i32 %l, 3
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
  ; Issue BOTH blocks' weight loads upfront before dependent LUT loads!
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q32_b0  = load i32, ptr addrspace(1) %pqs_b0, align 2
  %psg_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sg_bo64
  %s32_b0  = load i32, ptr addrspace(1) %psg_b0, align 2
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q32_b1  = load i32, ptr addrspace(1) %pqs_b1, align 2
  %psg_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sg_bo64
  %s32_b1  = load i32, ptr addrspace(1) %psg_b1, align 2
  %xv0_x0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_x0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %xv1_x0 = load <4 x float>, ptr addrspace(1) %px4_x0, align 16
  %xe0_x0 = extractelement <4 x float> %xv0_x0, i32 0
  %xe1_x0 = extractelement <4 x float> %xv0_x0, i32 1
  %xe2_x0 = extractelement <4 x float> %xv0_x0, i32 2
  %xe3_x0 = extractelement <4 x float> %xv0_x0, i32 3
  %xe4_x0 = extractelement <4 x float> %xv1_x0, i32 0
  %xe5_x0 = extractelement <4 x float> %xv1_x0, i32 1
  %xe6_x0 = extractelement <4 x float> %xv1_x0, i32 2
  %xe7_x0 = extractelement <4 x float> %xv1_x0, i32 3
  %xv0_x1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_x1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %xv1_x1 = load <4 x float>, ptr addrspace(1) %px4_x1, align 16
  %xe0_x1 = extractelement <4 x float> %xv0_x1, i32 0
  %xe1_x1 = extractelement <4 x float> %xv0_x1, i32 1
  %xe2_x1 = extractelement <4 x float> %xv0_x1, i32 2
  %xe3_x1 = extractelement <4 x float> %xv0_x1, i32 3
  %xe4_x1 = extractelement <4 x float> %xv1_x1, i32 0
  %xe5_x1 = extractelement <4 x float> %xv1_x1, i32 1
  %xe6_x1 = extractelement <4 x float> %xv1_x1, i32 2
  %xe7_x1 = extractelement <4 x float> %xv1_x1, i32 3
  %qsh_b0  = lshr i32 %q32_b0, %g_sh
  %qi_b0   = and i32 %qsh_b0, 255
  %qi64_b0 = zext i32 %qi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %sir_b0  = lshr i32 %s32_b0, %sig_sh
  %si_b0   = and i32 %sir_b0, 127
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %scr_b0  = lshr i32 %s32_b0, 28
  %scf_b0  = uitofp i32 %scr_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %pa0_d0 = fmul float %wf0_b0, %xe0_x0
  %pb0_d0 = fmul float %wf1_b0, %xe1_x0
  %pa1_d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_x0, float %pa0_d0)
  %pb1_d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_x0, float %pb0_d0)
  %pa2_d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_x0, float %pa1_d0)
  %pb2_d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_x0, float %pb1_d0)
  %pa3_d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_x0, float %pa2_d0)
  %pb3_d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_x0, float %pb2_d0)
  %dq_d0  = fadd float %pa3_d0, %pb3_d0
  %acc2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_d0, float %acc2)
  %qsh_b1  = lshr i32 %q32_b1, %g_sh
  %qi_b1   = and i32 %qsh_b1, 255
  %qi64_b1 = zext i32 %qi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %sir_b1  = lshr i32 %s32_b1, %sig_sh
  %si_b1   = and i32 %sir_b1, 127
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %scr_b1  = lshr i32 %s32_b1, 28
  %scf_b1  = uitofp i32 %scr_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %pa0_d1 = fmul float %wf0_b1, %xe0_x1
  %pb0_d1 = fmul float %wf1_b1, %xe1_x1
  %pa1_d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_x1, float %pa0_d1)
  %pb1_d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_x1, float %pb0_d1)
  %pa2_d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_x1, float %pa1_d1)
  %pb2_d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_x1, float %pb1_d1)
  %pa3_d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_x1, float %pa2_d1)
  %pb3_d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_x1, float %pb2_d1)
  %dq_d1  = fadd float %pa3_d1, %pb3_d1
  %acc2_n = call float @llvm.fma.f32(float %sc_b1, float %dq_d1, float %acc2_0)
  %bi2_n = add i32 %bi2, 2
  %more2 = icmp ult i32 %bi2_n, %nb_even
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
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q32_bt  = load i32, ptr addrspace(1) %pqs_bt, align 2
  %psg_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sg_bo64
  %s32_bt  = load i32, ptr addrspace(1) %psg_bt, align 2
  %xv0_xt = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_xt = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %xv1_xt = load <4 x float>, ptr addrspace(1) %px4_xt, align 16
  %xe0_xt = extractelement <4 x float> %xv0_xt, i32 0
  %xe1_xt = extractelement <4 x float> %xv0_xt, i32 1
  %xe2_xt = extractelement <4 x float> %xv0_xt, i32 2
  %xe3_xt = extractelement <4 x float> %xv0_xt, i32 3
  %xe4_xt = extractelement <4 x float> %xv1_xt, i32 0
  %xe5_xt = extractelement <4 x float> %xv1_xt, i32 1
  %xe6_xt = extractelement <4 x float> %xv1_xt, i32 2
  %xe7_xt = extractelement <4 x float> %xv1_xt, i32 3
  %qsh_bt  = lshr i32 %q32_bt, %g_sh
  %qi_bt   = and i32 %qsh_bt, 255
  %qi64_bt = zext i32 %qi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %sir_bt  = lshr i32 %s32_bt, %sig_sh
  %si_bt   = and i32 %sir_bt, 127
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %scr_bt  = lshr i32 %s32_bt, 28
  %scf_bt  = uitofp i32 %scr_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %pa0_dt = fmul float %wf0_bt, %xe0_xt
  %pb0_dt = fmul float %wf1_bt, %xe1_xt
  %pa1_dt = call float @llvm.fma.f32(float %wf2_bt, float %xe2_xt, float %pa0_dt)
  %pb1_dt = call float @llvm.fma.f32(float %wf3_bt, float %xe3_xt, float %pb0_dt)
  %pa2_dt = call float @llvm.fma.f32(float %wf4_bt, float %xe4_xt, float %pa1_dt)
  %pb2_dt = call float @llvm.fma.f32(float %wf5_bt, float %xe5_xt, float %pb1_dt)
  %pa3_dt = call float @llvm.fma.f32(float %wf6_bt, float %xe6_xt, float %pa2_dt)
  %pb3_dt = call float @llvm.fma.f32(float %wf7_bt, float %xe7_xt, float %pb2_dt)
  %dq_dt  = fadd float %pa3_dt, %pb3_dt
  %acc_tf = call float @llvm.fma.f32(float %sc_bt, float %dq_dt, float %acc_t)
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
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da = icmp ne i32 %add_flag, 0
  br i1 %da, label %do_add, label %do_set
do_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sum
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit
do_set:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xxs_b2_v2_w32 — 2x Upfront MLP Prefetched Direct B=2 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b2_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0, ptr addrspace(1) noalias %y1,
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
  %qs_bo64 = zext i32 %qs_bo0 to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %g_sh    = shl i32 %l, 3
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 66
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 66
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q32_b0  = load i32, ptr addrspace(1) %pqs_b0, align 2
  %psg_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sg_bo64
  %s32_b0  = load i32, ptr addrspace(1) %psg_b0, align 2
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q32_b1  = load i32, ptr addrspace(1) %pqs_b1, align 2
  %psg_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sg_bo64
  %s32_b1  = load i32, ptr addrspace(1) %psg_b1, align 2
  %qsh_b0  = lshr i32 %q32_b0, %g_sh
  %qi_b0   = and i32 %qsh_b0, 255
  %qi64_b0 = zext i32 %qi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %sir_b0  = lshr i32 %s32_b0, %sig_sh
  %si_b0   = and i32 %sir_b0, 127
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %scr_b0  = lshr i32 %s32_b0, 28
  %scf_b0  = uitofp i32 %scr_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %qsh_b1  = lshr i32 %q32_b1, %g_sh
  %qi_b1   = and i32 %qsh_b1, 255
  %qi64_b1 = zext i32 %qi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %sir_b1  = lshr i32 %s32_b1, %sig_sh
  %si_b1   = and i32 %sir_b1, 127
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %scr_b1  = lshr i32 %s32_b1, 28
  %scf_b1  = uitofp i32 %scr_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 66
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q32_bt  = load i32, ptr addrspace(1) %pqs_bt, align 2
  %psg_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sg_bo64
  %s32_bt  = load i32, ptr addrspace(1) %psg_bt, align 2
  %qsh_bt  = lshr i32 %q32_bt, %g_sh
  %qi_bt   = and i32 %qsh_bt, 255
  %qi64_bt = zext i32 %qi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %sir_bt  = lshr i32 %s32_bt, %sig_sh
  %si_bt   = and i32 %sir_bt, 127
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %scr_bt  = lshr i32 %s32_bt, 28
  %scf_bt  = uitofp i32 %scr_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %v0  = fmul float %s0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  %v1  = fmul float %s1, %w1
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xxs_b3_v2_w32 — 2x Upfront MLP Prefetched Direct B=3 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b3_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1, ptr addrspace(1) noalias readonly %x2,
    ptr addrspace(1) noalias %y0, ptr addrspace(1) noalias %y1, ptr addrspace(1) noalias %y2,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %w0, float %w1, float %w2, i32 %add_flag) #0 {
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
  %qs_bo64 = zext i32 %qs_bo0 to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %g_sh    = shl i32 %l, 3
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds float, ptr addrspace(1) %x2, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 66
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 66
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 256
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q32_b0  = load i32, ptr addrspace(1) %pqs_b0, align 2
  %psg_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sg_bo64
  %s32_b0  = load i32, ptr addrspace(1) %psg_b0, align 2
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q32_b1  = load i32, ptr addrspace(1) %pqs_b1, align 2
  %psg_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sg_bo64
  %s32_b1  = load i32, ptr addrspace(1) %psg_b1, align 2
  %qsh_b0  = lshr i32 %q32_b0, %g_sh
  %qi_b0   = and i32 %qsh_b0, 255
  %qi64_b0 = zext i32 %qi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %sir_b0  = lshr i32 %s32_b0, %sig_sh
  %si_b0   = and i32 %sir_b0, 127
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %scr_b0  = lshr i32 %s32_b0, 28
  %scf_b0  = uitofp i32 %scr_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xv0_b0x2 = load <4 x float>, ptr addrspace(1) %px2_0, align 16
  %px4_b0x2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 4
  %xv1_b0x2 = load <4 x float>, ptr addrspace(1) %px4_b0x2, align 16
  %xe0_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 0
  %xe1_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 1
  %xe2_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 2
  %xe3_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 3
  %xe4_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 0
  %xe5_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 1
  %xe6_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 2
  %xe7_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 3
  %pa0_b0d2 = fmul float %wf0_b0, %xe0_b0x2
  %pb0_b0d2 = fmul float %wf1_b0, %xe1_b0x2
  %pa1_b0d2 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x2, float %pa0_b0d2)
  %pb1_b0d2 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x2, float %pb0_b0d2)
  %pa2_b0d2 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x2, float %pa1_b0d2)
  %pb2_b0d2 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x2, float %pb1_b0d2)
  %pa3_b0d2 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x2, float %pa2_b0d2)
  %pb3_b0d2 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x2, float %pb2_b0d2)
  %dq_b0d2  = fadd float %pa3_b0d2, %pb3_b0d2
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d2, float %a2)
  %qsh_b1  = lshr i32 %q32_b1, %g_sh
  %qi_b1   = and i32 %qsh_b1, 255
  %qi64_b1 = zext i32 %qi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %sir_b1  = lshr i32 %s32_b1, %sig_sh
  %si_b1   = and i32 %sir_b1, 127
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %scr_b1  = lshr i32 %s32_b1, 28
  %scf_b1  = uitofp i32 %scr_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xv0_b1x2 = load <4 x float>, ptr addrspace(1) %px2_1, align 16
  %px4_b1x2 = getelementptr inbounds float, ptr addrspace(1) %px2_1, i64 4
  %xv1_b1x2 = load <4 x float>, ptr addrspace(1) %px4_b1x2, align 16
  %xe0_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 0
  %xe1_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 1
  %xe2_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 2
  %xe3_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 3
  %xe4_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 0
  %xe5_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 1
  %xe6_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 2
  %xe7_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 3
  %pa0_b1d2 = fmul float %wf0_b1, %xe0_b1x2
  %pb0_b1d2 = fmul float %wf1_b1, %xe1_b1x2
  %pa1_b1d2 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x2, float %pa0_b1d2)
  %pb1_b1d2 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x2, float %pb0_b1d2)
  %pa2_b1d2 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x2, float %pa1_b1d2)
  %pb2_b1d2 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x2, float %pb1_b1d2)
  %pa3_b1d2 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x2, float %pa2_b1d2)
  %pb3_b1d2 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x2, float %pb2_b1d2)
  %dq_b1d2  = fadd float %pa3_b1d2, %pb3_b1d2
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d2, float %a2_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %at2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 66
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q32_bt  = load i32, ptr addrspace(1) %pqs_bt, align 2
  %psg_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sg_bo64
  %s32_bt  = load i32, ptr addrspace(1) %psg_bt, align 2
  %qsh_bt  = lshr i32 %q32_bt, %g_sh
  %qi_bt   = and i32 %qsh_bt, 255
  %qi64_bt = zext i32 %qi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %sir_bt  = lshr i32 %s32_bt, %sig_sh
  %si_bt   = and i32 %sir_bt, 127
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %scr_bt  = lshr i32 %s32_bt, 28
  %scf_bt  = uitofp i32 %scr_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xv0_btx2 = load <4 x float>, ptr addrspace(1) %pxt2, align 16
  %px4_btx2 = getelementptr inbounds float, ptr addrspace(1) %pxt2, i64 4
  %xv1_btx2 = load <4 x float>, ptr addrspace(1) %px4_btx2, align 16
  %xe0_btx2 = extractelement <4 x float> %xv0_btx2, i32 0
  %xe1_btx2 = extractelement <4 x float> %xv0_btx2, i32 1
  %xe2_btx2 = extractelement <4 x float> %xv0_btx2, i32 2
  %xe3_btx2 = extractelement <4 x float> %xv0_btx2, i32 3
  %xe4_btx2 = extractelement <4 x float> %xv1_btx2, i32 0
  %xe5_btx2 = extractelement <4 x float> %xv1_btx2, i32 1
  %xe6_btx2 = extractelement <4 x float> %xv1_btx2, i32 2
  %xe7_btx2 = extractelement <4 x float> %xv1_btx2, i32 3
  %pa0_btd2 = fmul float %wf0_bt, %xe0_btx2
  %pb0_btd2 = fmul float %wf1_bt, %xe1_btx2
  %pa1_btd2 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx2, float %pa0_btd2)
  %pb1_btd2 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx2, float %pb0_btd2)
  %pa2_btd2 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx2, float %pa1_btd2)
  %pb2_btd2 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx2, float %pb1_btd2)
  %pa3_btd2 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx2, float %pa2_btd2)
  %pb3_btd2 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx2, float %pb2_btd2)
  %dq_btd2  = fadd float %pa3_btd2, %pb3_btd2
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd2, float %at2)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %ar2 = phi float [ %at2, %chk_t ], [ %af2, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %s2 = call float @w4_wave32_sum(float %ar2)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %v0  = fmul float %s0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  %v1  = fmul float %s1, %w1
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  %v2  = fmul float %s2, %w2
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y2, i64 %row64
  br i1 %da, label %sa2, label %ss2
sa2:
  %o2  = load float, ptr addrspace(1) %py2, align 4
  %n2  = fadd float %o2, %v2
  store float %n2, ptr addrspace(1) %py2, align 4
  br label %sn2
ss2:
  store float %v2, ptr addrspace(1) %py2, align 4
  br label %sn2
sn2:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xxs_b5_v2_w32 — FP16-LUT 2x-MLP Masked B=1..5 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %mask,
    float %w0, float %w1, float %w2, float %w3, float %w4,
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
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
  %qs_bo64 = zext i32 %qs_bo0 to i64
  %sg_bo   = add i32 %qs_bo0, 4
  %sg_bo64 = zext i32 %sg_bo to i64
  %g_sh    = shl i32 %l, 3
  %sig_sh  = mul i32 %l, 7
  %x_lane_off = shl i32 %lane, 3
  %x_off64 = zext i32 %x_lane_off to i64
  %cb0_0 = and i32 %mask, 1
  %cb0   = icmp ne i32 %cb0_0, 0
  %xo0   = mul i64 0, %K64
  %xr0   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x
  %xb0   = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x
  %xb1   = getelementptr inbounds float, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x
  %xb2   = getelementptr inbounds float, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x
  %xb3   = getelementptr inbounds float, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x
  %xb4   = getelementptr inbounds float, ptr addrspace(1) %xs4, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_1, %loop2 ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 66
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 66
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 256
  %px3_0 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb0
  %px3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 256
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb0
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 256
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q32_b0  = load i32, ptr addrspace(1) %pqs_b0, align 2
  %psg_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sg_bo64
  %s32_b0  = load i32, ptr addrspace(1) %psg_b0, align 2
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q32_b1  = load i32, ptr addrspace(1) %pqs_b1, align 2
  %psg_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sg_bo64
  %s32_b1  = load i32, ptr addrspace(1) %psg_b1, align 2
  %qsh_b0  = lshr i32 %q32_b0, %g_sh
  %qi_b0   = and i32 %qsh_b0, 255
  %qi64_b0 = zext i32 %qi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %sir_b0  = lshr i32 %s32_b0, %sig_sh
  %si_b0   = and i32 %sir_b0, 127
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %scr_b0  = lshr i32 %s32_b0, 28
  %scf_b0  = uitofp i32 %scr_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xv0_b0x2 = load <4 x float>, ptr addrspace(1) %px2_0, align 16
  %px4_b0x2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 4
  %xv1_b0x2 = load <4 x float>, ptr addrspace(1) %px4_b0x2, align 16
  %xe0_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 0
  %xe1_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 1
  %xe2_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 2
  %xe3_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 3
  %xe4_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 0
  %xe5_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 1
  %xe6_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 2
  %xe7_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 3
  %pa0_b0d2 = fmul float %wf0_b0, %xe0_b0x2
  %pb0_b0d2 = fmul float %wf1_b0, %xe1_b0x2
  %pa1_b0d2 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x2, float %pa0_b0d2)
  %pb1_b0d2 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x2, float %pb0_b0d2)
  %pa2_b0d2 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x2, float %pa1_b0d2)
  %pb2_b0d2 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x2, float %pb1_b0d2)
  %pa3_b0d2 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x2, float %pa2_b0d2)
  %pb3_b0d2 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x2, float %pb2_b0d2)
  %dq_b0d2  = fadd float %pa3_b0d2, %pb3_b0d2
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d2, float %a2)
  %xv0_b0x3 = load <4 x float>, ptr addrspace(1) %px3_0, align 16
  %px4_b0x3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 4
  %xv1_b0x3 = load <4 x float>, ptr addrspace(1) %px4_b0x3, align 16
  %xe0_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 0
  %xe1_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 1
  %xe2_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 2
  %xe3_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 3
  %xe4_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 0
  %xe5_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 1
  %xe6_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 2
  %xe7_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 3
  %pa0_b0d3 = fmul float %wf0_b0, %xe0_b0x3
  %pb0_b0d3 = fmul float %wf1_b0, %xe1_b0x3
  %pa1_b0d3 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x3, float %pa0_b0d3)
  %pb1_b0d3 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x3, float %pb0_b0d3)
  %pa2_b0d3 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x3, float %pa1_b0d3)
  %pb2_b0d3 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x3, float %pb1_b0d3)
  %pa3_b0d3 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x3, float %pa2_b0d3)
  %pb3_b0d3 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x3, float %pb2_b0d3)
  %dq_b0d3  = fadd float %pa3_b0d3, %pb3_b0d3
  %a3_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d3, float %a3)
  %xv0_b0x4 = load <4 x float>, ptr addrspace(1) %px4_0, align 16
  %px4_b0x4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 4
  %xv1_b0x4 = load <4 x float>, ptr addrspace(1) %px4_b0x4, align 16
  %xe0_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 0
  %xe1_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 1
  %xe2_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 2
  %xe3_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 3
  %xe4_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 0
  %xe5_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 1
  %xe6_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 2
  %xe7_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 3
  %pa0_b0d4 = fmul float %wf0_b0, %xe0_b0x4
  %pb0_b0d4 = fmul float %wf1_b0, %xe1_b0x4
  %pa1_b0d4 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x4, float %pa0_b0d4)
  %pb1_b0d4 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x4, float %pb0_b0d4)
  %pa2_b0d4 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x4, float %pa1_b0d4)
  %pb2_b0d4 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x4, float %pb1_b0d4)
  %pa3_b0d4 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x4, float %pa2_b0d4)
  %pb3_b0d4 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x4, float %pb2_b0d4)
  %dq_b0d4  = fadd float %pa3_b0d4, %pb3_b0d4
  %a4_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d4, float %a4)
  %qsh_b1  = lshr i32 %q32_b1, %g_sh
  %qi_b1   = and i32 %qsh_b1, 255
  %qi64_b1 = zext i32 %qi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %sir_b1  = lshr i32 %s32_b1, %sig_sh
  %si_b1   = and i32 %sir_b1, 127
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %scr_b1  = lshr i32 %s32_b1, 28
  %scf_b1  = uitofp i32 %scr_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xv0_b1x2 = load <4 x float>, ptr addrspace(1) %px2_1, align 16
  %px4_b1x2 = getelementptr inbounds float, ptr addrspace(1) %px2_1, i64 4
  %xv1_b1x2 = load <4 x float>, ptr addrspace(1) %px4_b1x2, align 16
  %xe0_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 0
  %xe1_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 1
  %xe2_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 2
  %xe3_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 3
  %xe4_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 0
  %xe5_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 1
  %xe6_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 2
  %xe7_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 3
  %pa0_b1d2 = fmul float %wf0_b1, %xe0_b1x2
  %pb0_b1d2 = fmul float %wf1_b1, %xe1_b1x2
  %pa1_b1d2 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x2, float %pa0_b1d2)
  %pb1_b1d2 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x2, float %pb0_b1d2)
  %pa2_b1d2 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x2, float %pa1_b1d2)
  %pb2_b1d2 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x2, float %pb1_b1d2)
  %pa3_b1d2 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x2, float %pa2_b1d2)
  %pb3_b1d2 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x2, float %pb2_b1d2)
  %dq_b1d2  = fadd float %pa3_b1d2, %pb3_b1d2
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d2, float %a2_0)
  %xv0_b1x3 = load <4 x float>, ptr addrspace(1) %px3_1, align 16
  %px4_b1x3 = getelementptr inbounds float, ptr addrspace(1) %px3_1, i64 4
  %xv1_b1x3 = load <4 x float>, ptr addrspace(1) %px4_b1x3, align 16
  %xe0_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 0
  %xe1_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 1
  %xe2_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 2
  %xe3_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 3
  %xe4_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 0
  %xe5_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 1
  %xe6_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 2
  %xe7_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 3
  %pa0_b1d3 = fmul float %wf0_b1, %xe0_b1x3
  %pb0_b1d3 = fmul float %wf1_b1, %xe1_b1x3
  %pa1_b1d3 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x3, float %pa0_b1d3)
  %pb1_b1d3 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x3, float %pb0_b1d3)
  %pa2_b1d3 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x3, float %pa1_b1d3)
  %pb2_b1d3 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x3, float %pb1_b1d3)
  %pa3_b1d3 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x3, float %pa2_b1d3)
  %pb3_b1d3 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x3, float %pb2_b1d3)
  %dq_b1d3  = fadd float %pa3_b1d3, %pb3_b1d3
  %a3_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d3, float %a3_0)
  %xv0_b1x4 = load <4 x float>, ptr addrspace(1) %px4_1, align 16
  %px4_b1x4 = getelementptr inbounds float, ptr addrspace(1) %px4_1, i64 4
  %xv1_b1x4 = load <4 x float>, ptr addrspace(1) %px4_b1x4, align 16
  %xe0_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 0
  %xe1_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 1
  %xe2_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 2
  %xe3_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 3
  %xe4_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 0
  %xe5_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 1
  %xe6_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 2
  %xe7_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 3
  %pa0_b1d4 = fmul float %wf0_b1, %xe0_b1x4
  %pb0_b1d4 = fmul float %wf1_b1, %xe1_b1x4
  %pa1_b1d4 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x4, float %pa0_b1d4)
  %pb1_b1d4 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x4, float %pb0_b1d4)
  %pa2_b1d4 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x4, float %pa1_b1d4)
  %pb2_b1d4 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x4, float %pb1_b1d4)
  %pa3_b1d4 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x4, float %pa2_b1d4)
  %pb3_b1d4 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x4, float %pb2_b1d4)
  %dq_b1d4  = fadd float %pa3_b1d4, %pb3_b1d4
  %a4_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d4, float %a4_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %at2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %at3 = phi float [ 0.0, %prep ], [ %a3_1, %loop2 ]
  %at4 = phi float [ 0.0, %prep ], [ %a4_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 66
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kbt
  %pxt3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kbt
  %pxt4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q32_bt  = load i32, ptr addrspace(1) %pqs_bt, align 2
  %psg_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sg_bo64
  %s32_bt  = load i32, ptr addrspace(1) %psg_bt, align 2
  %qsh_bt  = lshr i32 %q32_bt, %g_sh
  %qi_bt   = and i32 %qsh_bt, 255
  %qi64_bt = zext i32 %qi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %sir_bt  = lshr i32 %s32_bt, %sig_sh
  %si_bt   = and i32 %sir_bt, 127
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %scr_bt  = lshr i32 %s32_bt, 28
  %scf_bt  = uitofp i32 %scr_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xv0_btx2 = load <4 x float>, ptr addrspace(1) %pxt2, align 16
  %px4_btx2 = getelementptr inbounds float, ptr addrspace(1) %pxt2, i64 4
  %xv1_btx2 = load <4 x float>, ptr addrspace(1) %px4_btx2, align 16
  %xe0_btx2 = extractelement <4 x float> %xv0_btx2, i32 0
  %xe1_btx2 = extractelement <4 x float> %xv0_btx2, i32 1
  %xe2_btx2 = extractelement <4 x float> %xv0_btx2, i32 2
  %xe3_btx2 = extractelement <4 x float> %xv0_btx2, i32 3
  %xe4_btx2 = extractelement <4 x float> %xv1_btx2, i32 0
  %xe5_btx2 = extractelement <4 x float> %xv1_btx2, i32 1
  %xe6_btx2 = extractelement <4 x float> %xv1_btx2, i32 2
  %xe7_btx2 = extractelement <4 x float> %xv1_btx2, i32 3
  %pa0_btd2 = fmul float %wf0_bt, %xe0_btx2
  %pb0_btd2 = fmul float %wf1_bt, %xe1_btx2
  %pa1_btd2 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx2, float %pa0_btd2)
  %pb1_btd2 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx2, float %pb0_btd2)
  %pa2_btd2 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx2, float %pa1_btd2)
  %pb2_btd2 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx2, float %pb1_btd2)
  %pa3_btd2 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx2, float %pa2_btd2)
  %pb3_btd2 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx2, float %pb2_btd2)
  %dq_btd2  = fadd float %pa3_btd2, %pb3_btd2
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd2, float %at2)
  %xv0_btx3 = load <4 x float>, ptr addrspace(1) %pxt3, align 16
  %px4_btx3 = getelementptr inbounds float, ptr addrspace(1) %pxt3, i64 4
  %xv1_btx3 = load <4 x float>, ptr addrspace(1) %px4_btx3, align 16
  %xe0_btx3 = extractelement <4 x float> %xv0_btx3, i32 0
  %xe1_btx3 = extractelement <4 x float> %xv0_btx3, i32 1
  %xe2_btx3 = extractelement <4 x float> %xv0_btx3, i32 2
  %xe3_btx3 = extractelement <4 x float> %xv0_btx3, i32 3
  %xe4_btx3 = extractelement <4 x float> %xv1_btx3, i32 0
  %xe5_btx3 = extractelement <4 x float> %xv1_btx3, i32 1
  %xe6_btx3 = extractelement <4 x float> %xv1_btx3, i32 2
  %xe7_btx3 = extractelement <4 x float> %xv1_btx3, i32 3
  %pa0_btd3 = fmul float %wf0_bt, %xe0_btx3
  %pb0_btd3 = fmul float %wf1_bt, %xe1_btx3
  %pa1_btd3 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx3, float %pa0_btd3)
  %pb1_btd3 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx3, float %pb0_btd3)
  %pa2_btd3 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx3, float %pa1_btd3)
  %pb2_btd3 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx3, float %pb1_btd3)
  %pa3_btd3 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx3, float %pa2_btd3)
  %pb3_btd3 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx3, float %pb2_btd3)
  %dq_btd3  = fadd float %pa3_btd3, %pb3_btd3
  %af3 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd3, float %at3)
  %xv0_btx4 = load <4 x float>, ptr addrspace(1) %pxt4, align 16
  %px4_btx4 = getelementptr inbounds float, ptr addrspace(1) %pxt4, i64 4
  %xv1_btx4 = load <4 x float>, ptr addrspace(1) %px4_btx4, align 16
  %xe0_btx4 = extractelement <4 x float> %xv0_btx4, i32 0
  %xe1_btx4 = extractelement <4 x float> %xv0_btx4, i32 1
  %xe2_btx4 = extractelement <4 x float> %xv0_btx4, i32 2
  %xe3_btx4 = extractelement <4 x float> %xv0_btx4, i32 3
  %xe4_btx4 = extractelement <4 x float> %xv1_btx4, i32 0
  %xe5_btx4 = extractelement <4 x float> %xv1_btx4, i32 1
  %xe6_btx4 = extractelement <4 x float> %xv1_btx4, i32 2
  %xe7_btx4 = extractelement <4 x float> %xv1_btx4, i32 3
  %pa0_btd4 = fmul float %wf0_bt, %xe0_btx4
  %pb0_btd4 = fmul float %wf1_bt, %xe1_btx4
  %pa1_btd4 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx4, float %pa0_btd4)
  %pb1_btd4 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx4, float %pb0_btd4)
  %pa2_btd4 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx4, float %pa1_btd4)
  %pb2_btd4 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx4, float %pb1_btd4)
  %pa3_btd4 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx4, float %pa2_btd4)
  %pb3_btd4 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx4, float %pb2_btd4)
  %dq_btd4  = fadd float %pa3_btd4, %pb3_btd4
  %af4 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd4, float %at4)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %ar2 = phi float [ %at2, %chk_t ], [ %af2, %tail ]
  %ar3 = phi float [ %at3, %chk_t ], [ %af3, %tail ]
  %ar4 = phi float [ %at4, %chk_t ], [ %af4, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %s2 = call float @w4_wave32_sum(float %ar2)
  %s3 = call float @w4_wave32_sum(float %ar3)
  %s4 = call float @w4_wave32_sum(float %ar4)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %sb0, label %sn0
sb0:
  %v0  = fmul float %s0, %w0
  %yo0 = mul i64 0, %M64
  %yi0 = add i64 %yo0, %row64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi0
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  br i1 %cb1, label %sb1, label %sn1
sb1:
  %v1  = fmul float %s1, %w1
  %yo1 = mul i64 1, %M64
  %yi1 = add i64 %yo1, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi1
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  br i1 %cb2, label %sb2, label %sn2
sb2:
  %v2  = fmul float %s2, %w2
  %yo2 = mul i64 2, %M64
  %yi2 = add i64 %yo2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi2
  br i1 %da, label %sa2, label %ss2
sa2:
  %o2  = load float, ptr addrspace(1) %py2, align 4
  %n2  = fadd float %o2, %v2
  store float %n2, ptr addrspace(1) %py2, align 4
  br label %sn2
ss2:
  store float %v2, ptr addrspace(1) %py2, align 4
  br label %sn2
sn2:
  br i1 %cb3, label %sb3, label %sn3
sb3:
  %v3  = fmul float %s3, %w3
  %yo3 = mul i64 3, %M64
  %yi3 = add i64 %yo3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi3
  br i1 %da, label %sa3, label %ss3
sa3:
  %o3  = load float, ptr addrspace(1) %py3, align 4
  %n3  = fadd float %o3, %v3
  store float %n3, ptr addrspace(1) %py3, align 4
  br label %sn3
ss3:
  store float %v3, ptr addrspace(1) %py3, align 4
  br label %sn3
sn3:
  br i1 %cb4, label %sb4, label %sn4
sb4:
  %v4  = fmul float %s4, %w4
  %yo4 = mul i64 4, %M64
  %yi4 = add i64 %yo4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi4
  br i1 %da, label %sa4, label %ss4
sa4:
  %o4  = load float, ptr addrspace(1) %py4, align 4
  %n4  = fadd float %o4, %v4
  store float %n4, ptr addrspace(1) %py4, align 4
  br label %sn4
ss4:
  store float %v4, ptr addrspace(1) %py4, align 4
  br label %sn4
sn4:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_moe_gu_swiglu_iq2xs_v2_w32 — 2x Upfront MLP Prefetched Fused Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xs_v2_w32(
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
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi   = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %accg = phi float [ 0.0, %prep ], [ %accg_1, %loop2 ]
  %accu = phi float [ 0.0, %prep ], [ %accu_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %bg0  = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bg1  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 74
  %bu0  = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %bu1  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 74
  %kb64 = shl i64 %bi64, 8
  %px0  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kb64
  %px1  = getelementptr inbounds float, ptr addrspace(1) %px0, i64 256
  ; Issue ALL 4 weight blocks upfront (4x DRAM MLP!) + x0, x1
  %d_g0    = call float @w4_load_f16(ptr addrspace(1) %bg0)
  %pqs_g0  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 %qs_bo64
  %q16_g0  = load i16, ptr addrspace(1) %pqs_g0, align 2
  %psc_g0  = getelementptr inbounds i8, ptr addrspace(1) %bg0, i64 %sc_bo64
  %scb_g0  = load i8, ptr addrspace(1) %psc_g0, align 1
  %d_u0    = call float @w4_load_f16(ptr addrspace(1) %bu0)
  %pqs_u0  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 %qs_bo64
  %q16_u0  = load i16, ptr addrspace(1) %pqs_u0, align 2
  %psc_u0  = getelementptr inbounds i8, ptr addrspace(1) %bu0, i64 %sc_bo64
  %scb_u0  = load i8, ptr addrspace(1) %psc_u0, align 1
  %d_g1    = call float @w4_load_f16(ptr addrspace(1) %bg1)
  %pqs_g1  = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 %qs_bo64
  %q16_g1  = load i16, ptr addrspace(1) %pqs_g1, align 2
  %psc_g1  = getelementptr inbounds i8, ptr addrspace(1) %bg1, i64 %sc_bo64
  %scb_g1  = load i8, ptr addrspace(1) %psc_g1, align 1
  %d_u1    = call float @w4_load_f16(ptr addrspace(1) %bu1)
  %pqs_u1  = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 %qs_bo64
  %q16_u1  = load i16, ptr addrspace(1) %pqs_u1, align 2
  %psc_u1  = getelementptr inbounds i8, ptr addrspace(1) %bu1, i64 %sc_bo64
  %scb_u1  = load i8, ptr addrspace(1) %psc_u1, align 1
  %xv0_x0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_x0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %xv1_x0 = load <4 x float>, ptr addrspace(1) %px4_x0, align 16
  %xe0_x0 = extractelement <4 x float> %xv0_x0, i32 0
  %xe1_x0 = extractelement <4 x float> %xv0_x0, i32 1
  %xe2_x0 = extractelement <4 x float> %xv0_x0, i32 2
  %xe3_x0 = extractelement <4 x float> %xv0_x0, i32 3
  %xe4_x0 = extractelement <4 x float> %xv1_x0, i32 0
  %xe5_x0 = extractelement <4 x float> %xv1_x0, i32 1
  %xe6_x0 = extractelement <4 x float> %xv1_x0, i32 2
  %xe7_x0 = extractelement <4 x float> %xv1_x0, i32 3
  %xv0_x1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_x1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %xv1_x1 = load <4 x float>, ptr addrspace(1) %px4_x1, align 16
  %xe0_x1 = extractelement <4 x float> %xv0_x1, i32 0
  %xe1_x1 = extractelement <4 x float> %xv0_x1, i32 1
  %xe2_x1 = extractelement <4 x float> %xv0_x1, i32 2
  %xe3_x1 = extractelement <4 x float> %xv0_x1, i32 3
  %xe4_x1 = extractelement <4 x float> %xv1_x1, i32 0
  %xe5_x1 = extractelement <4 x float> %xv1_x1, i32 1
  %xe6_x1 = extractelement <4 x float> %xv1_x1, i32 2
  %xe7_x1 = extractelement <4 x float> %xv1_x1, i32 3
  %q32_g0  = zext i16 %q16_g0 to i32
  %gi_g0   = and i32 %q32_g0, 511
  %si_g0   = lshr i32 %q32_g0, 9
  %gi64_g0 = zext i32 %gi_g0 to i64
  %pg_g0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_g0
  %graw_g0 = load <4 x i32>, ptr addrspace(1) %pg_g0, align 16
  %si64_g0 = zext i32 %si_g0 to i64
  %ps_g0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g0
  %sm_g0   = load <4 x i32>, ptr addrspace(1) %ps_g0, align 16
  %gs_g0   = xor <4 x i32> %graw_g0, %sm_g0
  %gh_g0   = bitcast <4 x i32> %gs_g0 to <8 x half>
  %sc32_g0 = zext i8 %scb_g0 to i32
  %scr_g0  = lshr i32 %sc32_g0, %sc_sh
  %sc4_g0  = and i32 %scr_g0, 15
  %scf_g0  = uitofp i32 %sc4_g0 to float
  %sch_g0  = fadd float %scf_g0, 5.000000e-01
  %dba_g0  = fmul float %d_g0, %sch_g0
  %sc_g0   = fmul float %dba_g0, 2.500000e-01
  %wh0_g0 = extractelement <8 x half> %gh_g0, i32 0
  %wf0_g0 = fpext half %wh0_g0 to float
  %wh1_g0 = extractelement <8 x half> %gh_g0, i32 1
  %wf1_g0 = fpext half %wh1_g0 to float
  %wh2_g0 = extractelement <8 x half> %gh_g0, i32 2
  %wf2_g0 = fpext half %wh2_g0 to float
  %wh3_g0 = extractelement <8 x half> %gh_g0, i32 3
  %wf3_g0 = fpext half %wh3_g0 to float
  %wh4_g0 = extractelement <8 x half> %gh_g0, i32 4
  %wf4_g0 = fpext half %wh4_g0 to float
  %wh5_g0 = extractelement <8 x half> %gh_g0, i32 5
  %wf5_g0 = fpext half %wh5_g0 to float
  %wh6_g0 = extractelement <8 x half> %gh_g0, i32 6
  %wf6_g0 = fpext half %wh6_g0 to float
  %wh7_g0 = extractelement <8 x half> %gh_g0, i32 7
  %wf7_g0 = fpext half %wh7_g0 to float
  %pa0_dg0 = fmul float %wf0_g0, %xe0_x0
  %pb0_dg0 = fmul float %wf1_g0, %xe1_x0
  %pa1_dg0 = call float @llvm.fma.f32(float %wf2_g0, float %xe2_x0, float %pa0_dg0)
  %pb1_dg0 = call float @llvm.fma.f32(float %wf3_g0, float %xe3_x0, float %pb0_dg0)
  %pa2_dg0 = call float @llvm.fma.f32(float %wf4_g0, float %xe4_x0, float %pa1_dg0)
  %pb2_dg0 = call float @llvm.fma.f32(float %wf5_g0, float %xe5_x0, float %pb1_dg0)
  %pa3_dg0 = call float @llvm.fma.f32(float %wf6_g0, float %xe6_x0, float %pa2_dg0)
  %pb3_dg0 = call float @llvm.fma.f32(float %wf7_g0, float %xe7_x0, float %pb2_dg0)
  %dq_dg0  = fadd float %pa3_dg0, %pb3_dg0
  %accg_0 = call float @llvm.fma.f32(float %sc_g0, float %dq_dg0, float %accg)
  %q32_u0  = zext i16 %q16_u0 to i32
  %gi_u0   = and i32 %q32_u0, 511
  %si_u0   = lshr i32 %q32_u0, 9
  %gi64_u0 = zext i32 %gi_u0 to i64
  %pg_u0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_u0
  %graw_u0 = load <4 x i32>, ptr addrspace(1) %pg_u0, align 16
  %si64_u0 = zext i32 %si_u0 to i64
  %ps_u0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u0
  %sm_u0   = load <4 x i32>, ptr addrspace(1) %ps_u0, align 16
  %gs_u0   = xor <4 x i32> %graw_u0, %sm_u0
  %gh_u0   = bitcast <4 x i32> %gs_u0 to <8 x half>
  %sc32_u0 = zext i8 %scb_u0 to i32
  %scr_u0  = lshr i32 %sc32_u0, %sc_sh
  %sc4_u0  = and i32 %scr_u0, 15
  %scf_u0  = uitofp i32 %sc4_u0 to float
  %sch_u0  = fadd float %scf_u0, 5.000000e-01
  %dba_u0  = fmul float %d_u0, %sch_u0
  %sc_u0   = fmul float %dba_u0, 2.500000e-01
  %wh0_u0 = extractelement <8 x half> %gh_u0, i32 0
  %wf0_u0 = fpext half %wh0_u0 to float
  %wh1_u0 = extractelement <8 x half> %gh_u0, i32 1
  %wf1_u0 = fpext half %wh1_u0 to float
  %wh2_u0 = extractelement <8 x half> %gh_u0, i32 2
  %wf2_u0 = fpext half %wh2_u0 to float
  %wh3_u0 = extractelement <8 x half> %gh_u0, i32 3
  %wf3_u0 = fpext half %wh3_u0 to float
  %wh4_u0 = extractelement <8 x half> %gh_u0, i32 4
  %wf4_u0 = fpext half %wh4_u0 to float
  %wh5_u0 = extractelement <8 x half> %gh_u0, i32 5
  %wf5_u0 = fpext half %wh5_u0 to float
  %wh6_u0 = extractelement <8 x half> %gh_u0, i32 6
  %wf6_u0 = fpext half %wh6_u0 to float
  %wh7_u0 = extractelement <8 x half> %gh_u0, i32 7
  %wf7_u0 = fpext half %wh7_u0 to float
  %pa0_du0 = fmul float %wf0_u0, %xe0_x0
  %pb0_du0 = fmul float %wf1_u0, %xe1_x0
  %pa1_du0 = call float @llvm.fma.f32(float %wf2_u0, float %xe2_x0, float %pa0_du0)
  %pb1_du0 = call float @llvm.fma.f32(float %wf3_u0, float %xe3_x0, float %pb0_du0)
  %pa2_du0 = call float @llvm.fma.f32(float %wf4_u0, float %xe4_x0, float %pa1_du0)
  %pb2_du0 = call float @llvm.fma.f32(float %wf5_u0, float %xe5_x0, float %pb1_du0)
  %pa3_du0 = call float @llvm.fma.f32(float %wf6_u0, float %xe6_x0, float %pa2_du0)
  %pb3_du0 = call float @llvm.fma.f32(float %wf7_u0, float %xe7_x0, float %pb2_du0)
  %dq_du0  = fadd float %pa3_du0, %pb3_du0
  %accu_0 = call float @llvm.fma.f32(float %sc_u0, float %dq_du0, float %accu)
  %q32_g1  = zext i16 %q16_g1 to i32
  %gi_g1   = and i32 %q32_g1, 511
  %si_g1   = lshr i32 %q32_g1, 9
  %gi64_g1 = zext i32 %gi_g1 to i64
  %pg_g1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_g1
  %graw_g1 = load <4 x i32>, ptr addrspace(1) %pg_g1, align 16
  %si64_g1 = zext i32 %si_g1 to i64
  %ps_g1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g1
  %sm_g1   = load <4 x i32>, ptr addrspace(1) %ps_g1, align 16
  %gs_g1   = xor <4 x i32> %graw_g1, %sm_g1
  %gh_g1   = bitcast <4 x i32> %gs_g1 to <8 x half>
  %sc32_g1 = zext i8 %scb_g1 to i32
  %scr_g1  = lshr i32 %sc32_g1, %sc_sh
  %sc4_g1  = and i32 %scr_g1, 15
  %scf_g1  = uitofp i32 %sc4_g1 to float
  %sch_g1  = fadd float %scf_g1, 5.000000e-01
  %dba_g1  = fmul float %d_g1, %sch_g1
  %sc_g1   = fmul float %dba_g1, 2.500000e-01
  %wh0_g1 = extractelement <8 x half> %gh_g1, i32 0
  %wf0_g1 = fpext half %wh0_g1 to float
  %wh1_g1 = extractelement <8 x half> %gh_g1, i32 1
  %wf1_g1 = fpext half %wh1_g1 to float
  %wh2_g1 = extractelement <8 x half> %gh_g1, i32 2
  %wf2_g1 = fpext half %wh2_g1 to float
  %wh3_g1 = extractelement <8 x half> %gh_g1, i32 3
  %wf3_g1 = fpext half %wh3_g1 to float
  %wh4_g1 = extractelement <8 x half> %gh_g1, i32 4
  %wf4_g1 = fpext half %wh4_g1 to float
  %wh5_g1 = extractelement <8 x half> %gh_g1, i32 5
  %wf5_g1 = fpext half %wh5_g1 to float
  %wh6_g1 = extractelement <8 x half> %gh_g1, i32 6
  %wf6_g1 = fpext half %wh6_g1 to float
  %wh7_g1 = extractelement <8 x half> %gh_g1, i32 7
  %wf7_g1 = fpext half %wh7_g1 to float
  %pa0_dg1 = fmul float %wf0_g1, %xe0_x1
  %pb0_dg1 = fmul float %wf1_g1, %xe1_x1
  %pa1_dg1 = call float @llvm.fma.f32(float %wf2_g1, float %xe2_x1, float %pa0_dg1)
  %pb1_dg1 = call float @llvm.fma.f32(float %wf3_g1, float %xe3_x1, float %pb0_dg1)
  %pa2_dg1 = call float @llvm.fma.f32(float %wf4_g1, float %xe4_x1, float %pa1_dg1)
  %pb2_dg1 = call float @llvm.fma.f32(float %wf5_g1, float %xe5_x1, float %pb1_dg1)
  %pa3_dg1 = call float @llvm.fma.f32(float %wf6_g1, float %xe6_x1, float %pa2_dg1)
  %pb3_dg1 = call float @llvm.fma.f32(float %wf7_g1, float %xe7_x1, float %pb2_dg1)
  %dq_dg1  = fadd float %pa3_dg1, %pb3_dg1
  %accg_1 = call float @llvm.fma.f32(float %sc_g1, float %dq_dg1, float %accg_0)
  %q32_u1  = zext i16 %q16_u1 to i32
  %gi_u1   = and i32 %q32_u1, 511
  %si_u1   = lshr i32 %q32_u1, 9
  %gi64_u1 = zext i32 %gi_u1 to i64
  %pg_u1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_u1
  %graw_u1 = load <4 x i32>, ptr addrspace(1) %pg_u1, align 16
  %si64_u1 = zext i32 %si_u1 to i64
  %ps_u1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u1
  %sm_u1   = load <4 x i32>, ptr addrspace(1) %ps_u1, align 16
  %gs_u1   = xor <4 x i32> %graw_u1, %sm_u1
  %gh_u1   = bitcast <4 x i32> %gs_u1 to <8 x half>
  %sc32_u1 = zext i8 %scb_u1 to i32
  %scr_u1  = lshr i32 %sc32_u1, %sc_sh
  %sc4_u1  = and i32 %scr_u1, 15
  %scf_u1  = uitofp i32 %sc4_u1 to float
  %sch_u1  = fadd float %scf_u1, 5.000000e-01
  %dba_u1  = fmul float %d_u1, %sch_u1
  %sc_u1   = fmul float %dba_u1, 2.500000e-01
  %wh0_u1 = extractelement <8 x half> %gh_u1, i32 0
  %wf0_u1 = fpext half %wh0_u1 to float
  %wh1_u1 = extractelement <8 x half> %gh_u1, i32 1
  %wf1_u1 = fpext half %wh1_u1 to float
  %wh2_u1 = extractelement <8 x half> %gh_u1, i32 2
  %wf2_u1 = fpext half %wh2_u1 to float
  %wh3_u1 = extractelement <8 x half> %gh_u1, i32 3
  %wf3_u1 = fpext half %wh3_u1 to float
  %wh4_u1 = extractelement <8 x half> %gh_u1, i32 4
  %wf4_u1 = fpext half %wh4_u1 to float
  %wh5_u1 = extractelement <8 x half> %gh_u1, i32 5
  %wf5_u1 = fpext half %wh5_u1 to float
  %wh6_u1 = extractelement <8 x half> %gh_u1, i32 6
  %wf6_u1 = fpext half %wh6_u1 to float
  %wh7_u1 = extractelement <8 x half> %gh_u1, i32 7
  %wf7_u1 = fpext half %wh7_u1 to float
  %pa0_du1 = fmul float %wf0_u1, %xe0_x1
  %pb0_du1 = fmul float %wf1_u1, %xe1_x1
  %pa1_du1 = call float @llvm.fma.f32(float %wf2_u1, float %xe2_x1, float %pa0_du1)
  %pb1_du1 = call float @llvm.fma.f32(float %wf3_u1, float %xe3_x1, float %pb0_du1)
  %pa2_du1 = call float @llvm.fma.f32(float %wf4_u1, float %xe4_x1, float %pa1_du1)
  %pb2_du1 = call float @llvm.fma.f32(float %wf5_u1, float %xe5_x1, float %pb1_du1)
  %pa3_du1 = call float @llvm.fma.f32(float %wf6_u1, float %xe6_x1, float %pa2_du1)
  %pb3_du1 = call float @llvm.fma.f32(float %wf7_u1, float %xe7_x1, float %pb2_du1)
  %dq_du1  = fadd float %pa3_du1, %pb3_du1
  %accu_1 = call float @llvm.fma.f32(float %sc_u1, float %dq_du1, float %accu_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %ag_t = phi float [ 0.0, %prep ], [ %accg_1, %loop2 ]
  %au_t = phi float [ 0.0, %prep ], [ %accu_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 74
  %bgt  = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %bot
  %but  = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt  = getelementptr inbounds float, ptr addrspace(1) %x_lbase, i64 %kbt
  %d_gt    = call float @w4_load_f16(ptr addrspace(1) %bgt)
  %pqs_gt  = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 %qs_bo64
  %q16_gt  = load i16, ptr addrspace(1) %pqs_gt, align 2
  %psc_gt  = getelementptr inbounds i8, ptr addrspace(1) %bgt, i64 %sc_bo64
  %scb_gt  = load i8, ptr addrspace(1) %psc_gt, align 1
  %d_ut    = call float @w4_load_f16(ptr addrspace(1) %but)
  %pqs_ut  = getelementptr inbounds i8, ptr addrspace(1) %but, i64 %qs_bo64
  %q16_ut  = load i16, ptr addrspace(1) %pqs_ut, align 2
  %psc_ut  = getelementptr inbounds i8, ptr addrspace(1) %but, i64 %sc_bo64
  %scb_ut  = load i8, ptr addrspace(1) %psc_ut, align 1
  %xv0_xt = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_xt = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %xv1_xt = load <4 x float>, ptr addrspace(1) %px4_xt, align 16
  %xe0_xt = extractelement <4 x float> %xv0_xt, i32 0
  %xe1_xt = extractelement <4 x float> %xv0_xt, i32 1
  %xe2_xt = extractelement <4 x float> %xv0_xt, i32 2
  %xe3_xt = extractelement <4 x float> %xv0_xt, i32 3
  %xe4_xt = extractelement <4 x float> %xv1_xt, i32 0
  %xe5_xt = extractelement <4 x float> %xv1_xt, i32 1
  %xe6_xt = extractelement <4 x float> %xv1_xt, i32 2
  %xe7_xt = extractelement <4 x float> %xv1_xt, i32 3
  %q32_gt  = zext i16 %q16_gt to i32
  %gi_gt   = and i32 %q32_gt, 511
  %si_gt   = lshr i32 %q32_gt, 9
  %gi64_gt = zext i32 %gi_gt to i64
  %pg_gt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_gt
  %graw_gt = load <4 x i32>, ptr addrspace(1) %pg_gt, align 16
  %si64_gt = zext i32 %si_gt to i64
  %ps_gt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_gt
  %sm_gt   = load <4 x i32>, ptr addrspace(1) %ps_gt, align 16
  %gs_gt   = xor <4 x i32> %graw_gt, %sm_gt
  %gh_gt   = bitcast <4 x i32> %gs_gt to <8 x half>
  %sc32_gt = zext i8 %scb_gt to i32
  %scr_gt  = lshr i32 %sc32_gt, %sc_sh
  %sc4_gt  = and i32 %scr_gt, 15
  %scf_gt  = uitofp i32 %sc4_gt to float
  %sch_gt  = fadd float %scf_gt, 5.000000e-01
  %dba_gt  = fmul float %d_gt, %sch_gt
  %sc_gt   = fmul float %dba_gt, 2.500000e-01
  %wh0_gt = extractelement <8 x half> %gh_gt, i32 0
  %wf0_gt = fpext half %wh0_gt to float
  %wh1_gt = extractelement <8 x half> %gh_gt, i32 1
  %wf1_gt = fpext half %wh1_gt to float
  %wh2_gt = extractelement <8 x half> %gh_gt, i32 2
  %wf2_gt = fpext half %wh2_gt to float
  %wh3_gt = extractelement <8 x half> %gh_gt, i32 3
  %wf3_gt = fpext half %wh3_gt to float
  %wh4_gt = extractelement <8 x half> %gh_gt, i32 4
  %wf4_gt = fpext half %wh4_gt to float
  %wh5_gt = extractelement <8 x half> %gh_gt, i32 5
  %wf5_gt = fpext half %wh5_gt to float
  %wh6_gt = extractelement <8 x half> %gh_gt, i32 6
  %wf6_gt = fpext half %wh6_gt to float
  %wh7_gt = extractelement <8 x half> %gh_gt, i32 7
  %wf7_gt = fpext half %wh7_gt to float
  %pa0_dgt = fmul float %wf0_gt, %xe0_xt
  %pb0_dgt = fmul float %wf1_gt, %xe1_xt
  %pa1_dgt = call float @llvm.fma.f32(float %wf2_gt, float %xe2_xt, float %pa0_dgt)
  %pb1_dgt = call float @llvm.fma.f32(float %wf3_gt, float %xe3_xt, float %pb0_dgt)
  %pa2_dgt = call float @llvm.fma.f32(float %wf4_gt, float %xe4_xt, float %pa1_dgt)
  %pb2_dgt = call float @llvm.fma.f32(float %wf5_gt, float %xe5_xt, float %pb1_dgt)
  %pa3_dgt = call float @llvm.fma.f32(float %wf6_gt, float %xe6_xt, float %pa2_dgt)
  %pb3_dgt = call float @llvm.fma.f32(float %wf7_gt, float %xe7_xt, float %pb2_dgt)
  %dq_dgt  = fadd float %pa3_dgt, %pb3_dgt
  %ag_f = call float @llvm.fma.f32(float %sc_gt, float %dq_dgt, float %ag_t)
  %q32_ut  = zext i16 %q16_ut to i32
  %gi_ut   = and i32 %q32_ut, 511
  %si_ut   = lshr i32 %q32_ut, 9
  %gi64_ut = zext i32 %gi_ut to i64
  %pg_ut   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_ut
  %graw_ut = load <4 x i32>, ptr addrspace(1) %pg_ut, align 16
  %si64_ut = zext i32 %si_ut to i64
  %ps_ut   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_ut
  %sm_ut   = load <4 x i32>, ptr addrspace(1) %ps_ut, align 16
  %gs_ut   = xor <4 x i32> %graw_ut, %sm_ut
  %gh_ut   = bitcast <4 x i32> %gs_ut to <8 x half>
  %sc32_ut = zext i8 %scb_ut to i32
  %scr_ut  = lshr i32 %sc32_ut, %sc_sh
  %sc4_ut  = and i32 %scr_ut, 15
  %scf_ut  = uitofp i32 %sc4_ut to float
  %sch_ut  = fadd float %scf_ut, 5.000000e-01
  %dba_ut  = fmul float %d_ut, %sch_ut
  %sc_ut   = fmul float %dba_ut, 2.500000e-01
  %wh0_ut = extractelement <8 x half> %gh_ut, i32 0
  %wf0_ut = fpext half %wh0_ut to float
  %wh1_ut = extractelement <8 x half> %gh_ut, i32 1
  %wf1_ut = fpext half %wh1_ut to float
  %wh2_ut = extractelement <8 x half> %gh_ut, i32 2
  %wf2_ut = fpext half %wh2_ut to float
  %wh3_ut = extractelement <8 x half> %gh_ut, i32 3
  %wf3_ut = fpext half %wh3_ut to float
  %wh4_ut = extractelement <8 x half> %gh_ut, i32 4
  %wf4_ut = fpext half %wh4_ut to float
  %wh5_ut = extractelement <8 x half> %gh_ut, i32 5
  %wf5_ut = fpext half %wh5_ut to float
  %wh6_ut = extractelement <8 x half> %gh_ut, i32 6
  %wf6_ut = fpext half %wh6_ut to float
  %wh7_ut = extractelement <8 x half> %gh_ut, i32 7
  %wf7_ut = fpext half %wh7_ut to float
  %pa0_dut = fmul float %wf0_ut, %xe0_xt
  %pb0_dut = fmul float %wf1_ut, %xe1_xt
  %pa1_dut = call float @llvm.fma.f32(float %wf2_ut, float %xe2_xt, float %pa0_dut)
  %pb1_dut = call float @llvm.fma.f32(float %wf3_ut, float %xe3_xt, float %pb0_dut)
  %pa2_dut = call float @llvm.fma.f32(float %wf4_ut, float %xe4_xt, float %pa1_dut)
  %pb2_dut = call float @llvm.fma.f32(float %wf5_ut, float %xe5_xt, float %pb1_dut)
  %pa3_dut = call float @llvm.fma.f32(float %wf6_ut, float %xe6_xt, float %pa2_dut)
  %pb3_dut = call float @llvm.fma.f32(float %wf7_ut, float %xe7_xt, float %pb2_dut)
  %dq_dut  = fadd float %pa3_dut, %pb3_dut
  %au_f = call float @llvm.fma.f32(float %sc_ut, float %dq_dut, float %au_t)
  br label %reduce

reduce:
  %ag_r = phi float [ %ag_t, %chk_t ], [ %ag_f, %tail ]
  %au_r = phi float [ %au_t, %chk_t ], [ %au_f, %tail ]
  %g0   = call float @w4_wave32_sum(float %ag_r)
  %u0   = call float @w4_wave32_sum(float %au_r)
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


; ============================================================================
; ds41_moe_down_iq2xs_v2_w32 — True 2x Upfront MLP Prefetched Fused Down+Reduce!
; ============================================================================
define amdgpu_kernel void @ds41_moe_down_iq2xs_v2_w32(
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
  ; Issue BOTH blocks' weight loads upfront before dependent LUT loads!
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q16_b0  = load i16, ptr addrspace(1) %pqs_b0, align 2
  %psc_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc_bo64
  %scb_b0  = load i8, ptr addrspace(1) %psc_b0, align 1
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q16_b1  = load i16, ptr addrspace(1) %pqs_b1, align 2
  %psc_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc_bo64
  %scb_b1  = load i8, ptr addrspace(1) %psc_b1, align 1
  %xv0_x0 = load <4 x float>, ptr addrspace(1) %px0, align 16
  %px4_x0 = getelementptr inbounds float, ptr addrspace(1) %px0, i64 4
  %xv1_x0 = load <4 x float>, ptr addrspace(1) %px4_x0, align 16
  %xe0_x0 = extractelement <4 x float> %xv0_x0, i32 0
  %xe1_x0 = extractelement <4 x float> %xv0_x0, i32 1
  %xe2_x0 = extractelement <4 x float> %xv0_x0, i32 2
  %xe3_x0 = extractelement <4 x float> %xv0_x0, i32 3
  %xe4_x0 = extractelement <4 x float> %xv1_x0, i32 0
  %xe5_x0 = extractelement <4 x float> %xv1_x0, i32 1
  %xe6_x0 = extractelement <4 x float> %xv1_x0, i32 2
  %xe7_x0 = extractelement <4 x float> %xv1_x0, i32 3
  %xv0_x1 = load <4 x float>, ptr addrspace(1) %px1, align 16
  %px4_x1 = getelementptr inbounds float, ptr addrspace(1) %px1, i64 4
  %xv1_x1 = load <4 x float>, ptr addrspace(1) %px4_x1, align 16
  %xe0_x1 = extractelement <4 x float> %xv0_x1, i32 0
  %xe1_x1 = extractelement <4 x float> %xv0_x1, i32 1
  %xe2_x1 = extractelement <4 x float> %xv0_x1, i32 2
  %xe3_x1 = extractelement <4 x float> %xv0_x1, i32 3
  %xe4_x1 = extractelement <4 x float> %xv1_x1, i32 0
  %xe5_x1 = extractelement <4 x float> %xv1_x1, i32 1
  %xe6_x1 = extractelement <4 x float> %xv1_x1, i32 2
  %xe7_x1 = extractelement <4 x float> %xv1_x1, i32 3
  %q32_b0  = zext i16 %q16_b0 to i32
  %gi_b0   = and i32 %q32_b0, 511
  %si_b0   = lshr i32 %q32_b0, 9
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %sc32_b0 = zext i8 %scb_b0 to i32
  %scr_b0  = lshr i32 %sc32_b0, %sc_sh
  %sc4_b0  = and i32 %scr_b0, 15
  %scf_b0  = uitofp i32 %sc4_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %pa0_d0 = fmul float %wf0_b0, %xe0_x0
  %pb0_d0 = fmul float %wf1_b0, %xe1_x0
  %pa1_d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_x0, float %pa0_d0)
  %pb1_d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_x0, float %pb0_d0)
  %pa2_d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_x0, float %pa1_d0)
  %pb2_d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_x0, float %pb1_d0)
  %pa3_d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_x0, float %pa2_d0)
  %pb3_d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_x0, float %pb2_d0)
  %dq_d0  = fadd float %pa3_d0, %pb3_d0
  %acc2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_d0, float %acc2)
  %q32_b1  = zext i16 %q16_b1 to i32
  %gi_b1   = and i32 %q32_b1, 511
  %si_b1   = lshr i32 %q32_b1, 9
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %sc32_b1 = zext i8 %scb_b1 to i32
  %scr_b1  = lshr i32 %sc32_b1, %sc_sh
  %sc4_b1  = and i32 %scr_b1, 15
  %scf_b1  = uitofp i32 %sc4_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %pa0_d1 = fmul float %wf0_b1, %xe0_x1
  %pb0_d1 = fmul float %wf1_b1, %xe1_x1
  %pa1_d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_x1, float %pa0_d1)
  %pb1_d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_x1, float %pb0_d1)
  %pa2_d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_x1, float %pa1_d1)
  %pb2_d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_x1, float %pb1_d1)
  %pa3_d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_x1, float %pa2_d1)
  %pb3_d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_x1, float %pb2_d1)
  %dq_d1  = fadd float %pa3_d1, %pb3_d1
  %acc2_n = call float @llvm.fma.f32(float %sc_b1, float %dq_d1, float %acc2_0)
  %bi2_n = add i32 %bi2, 2
  %more2 = icmp ult i32 %bi2_n, %nb_even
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
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q16_bt  = load i16, ptr addrspace(1) %pqs_bt, align 2
  %psc_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sc_bo64
  %scb_bt  = load i8, ptr addrspace(1) %psc_bt, align 1
  %xv0_xt = load <4 x float>, ptr addrspace(1) %pxt, align 16
  %px4_xt = getelementptr inbounds float, ptr addrspace(1) %pxt, i64 4
  %xv1_xt = load <4 x float>, ptr addrspace(1) %px4_xt, align 16
  %xe0_xt = extractelement <4 x float> %xv0_xt, i32 0
  %xe1_xt = extractelement <4 x float> %xv0_xt, i32 1
  %xe2_xt = extractelement <4 x float> %xv0_xt, i32 2
  %xe3_xt = extractelement <4 x float> %xv0_xt, i32 3
  %xe4_xt = extractelement <4 x float> %xv1_xt, i32 0
  %xe5_xt = extractelement <4 x float> %xv1_xt, i32 1
  %xe6_xt = extractelement <4 x float> %xv1_xt, i32 2
  %xe7_xt = extractelement <4 x float> %xv1_xt, i32 3
  %q32_bt  = zext i16 %q16_bt to i32
  %gi_bt   = and i32 %q32_bt, 511
  %si_bt   = lshr i32 %q32_bt, 9
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %sc32_bt = zext i8 %scb_bt to i32
  %scr_bt  = lshr i32 %sc32_bt, %sc_sh
  %sc4_bt  = and i32 %scr_bt, 15
  %scf_bt  = uitofp i32 %sc4_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %pa0_dt = fmul float %wf0_bt, %xe0_xt
  %pb0_dt = fmul float %wf1_bt, %xe1_xt
  %pa1_dt = call float @llvm.fma.f32(float %wf2_bt, float %xe2_xt, float %pa0_dt)
  %pb1_dt = call float @llvm.fma.f32(float %wf3_bt, float %xe3_xt, float %pb0_dt)
  %pa2_dt = call float @llvm.fma.f32(float %wf4_bt, float %xe4_xt, float %pa1_dt)
  %pb2_dt = call float @llvm.fma.f32(float %wf5_bt, float %xe5_xt, float %pb1_dt)
  %pa3_dt = call float @llvm.fma.f32(float %wf6_bt, float %xe6_xt, float %pa2_dt)
  %pb3_dt = call float @llvm.fma.f32(float %wf7_bt, float %xe7_xt, float %pb2_dt)
  %dq_dt  = fadd float %pa3_dt, %pb3_dt
  %acc_tf = call float @llvm.fma.f32(float %sc_bt, float %dq_dt, float %acc_t)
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
  %py = getelementptr inbounds float, ptr addrspace(1) %y, i64 %row64
  %da = icmp ne i32 %add_flag, 0
  br i1 %da, label %do_add, label %do_set
do_add:
  %old = load float, ptr addrspace(1) %py, align 4
  %nw  = fadd float %old, %sum
  store float %nw, ptr addrspace(1) %py, align 4
  br label %exit
do_set:
  store float %sum, ptr addrspace(1) %py, align 4
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xs_b2_v2_w32 — 2x Upfront MLP Prefetched Direct B=2 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b2_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %y0, ptr addrspace(1) noalias %y1,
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
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 74
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 74
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q16_b0  = load i16, ptr addrspace(1) %pqs_b0, align 2
  %psc_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc_bo64
  %scb_b0  = load i8, ptr addrspace(1) %psc_b0, align 1
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q16_b1  = load i16, ptr addrspace(1) %pqs_b1, align 2
  %psc_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc_bo64
  %scb_b1  = load i8, ptr addrspace(1) %psc_b1, align 1
  %q32_b0  = zext i16 %q16_b0 to i32
  %gi_b0   = and i32 %q32_b0, 511
  %si_b0   = lshr i32 %q32_b0, 9
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %sc32_b0 = zext i8 %scb_b0 to i32
  %scr_b0  = lshr i32 %sc32_b0, %sc_sh
  %sc4_b0  = and i32 %scr_b0, 15
  %scf_b0  = uitofp i32 %sc4_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %q32_b1  = zext i16 %q16_b1 to i32
  %gi_b1   = and i32 %q32_b1, 511
  %si_b1   = lshr i32 %q32_b1, 9
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %sc32_b1 = zext i8 %scb_b1 to i32
  %scr_b1  = lshr i32 %sc32_b1, %sc_sh
  %sc4_b1  = and i32 %scr_b1, 15
  %scf_b1  = uitofp i32 %sc4_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 74
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q16_bt  = load i16, ptr addrspace(1) %pqs_bt, align 2
  %psc_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sc_bo64
  %scb_bt  = load i8, ptr addrspace(1) %psc_bt, align 1
  %q32_bt  = zext i16 %q16_bt to i32
  %gi_bt   = and i32 %q32_bt, 511
  %si_bt   = lshr i32 %q32_bt, 9
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %sc32_bt = zext i8 %scb_bt to i32
  %scr_bt  = lshr i32 %sc32_bt, %sc_sh
  %sc4_bt  = and i32 %scr_bt, 15
  %scf_bt  = uitofp i32 %sc4_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %v0  = fmul float %s0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  %v1  = fmul float %s1, %w1
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xs_b3_v2_w32 — 2x Upfront MLP Prefetched Direct B=3 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b3_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1, ptr addrspace(1) noalias readonly %x2,
    ptr addrspace(1) noalias %y0, ptr addrspace(1) noalias %y1, ptr addrspace(1) noalias %y2,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %w0, float %w1, float %w2, i32 %add_flag) #0 {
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
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds float, ptr addrspace(1) %x2, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 74
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 74
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 256
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q16_b0  = load i16, ptr addrspace(1) %pqs_b0, align 2
  %psc_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc_bo64
  %scb_b0  = load i8, ptr addrspace(1) %psc_b0, align 1
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q16_b1  = load i16, ptr addrspace(1) %pqs_b1, align 2
  %psc_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc_bo64
  %scb_b1  = load i8, ptr addrspace(1) %psc_b1, align 1
  %q32_b0  = zext i16 %q16_b0 to i32
  %gi_b0   = and i32 %q32_b0, 511
  %si_b0   = lshr i32 %q32_b0, 9
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %sc32_b0 = zext i8 %scb_b0 to i32
  %scr_b0  = lshr i32 %sc32_b0, %sc_sh
  %sc4_b0  = and i32 %scr_b0, 15
  %scf_b0  = uitofp i32 %sc4_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xv0_b0x2 = load <4 x float>, ptr addrspace(1) %px2_0, align 16
  %px4_b0x2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 4
  %xv1_b0x2 = load <4 x float>, ptr addrspace(1) %px4_b0x2, align 16
  %xe0_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 0
  %xe1_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 1
  %xe2_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 2
  %xe3_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 3
  %xe4_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 0
  %xe5_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 1
  %xe6_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 2
  %xe7_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 3
  %pa0_b0d2 = fmul float %wf0_b0, %xe0_b0x2
  %pb0_b0d2 = fmul float %wf1_b0, %xe1_b0x2
  %pa1_b0d2 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x2, float %pa0_b0d2)
  %pb1_b0d2 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x2, float %pb0_b0d2)
  %pa2_b0d2 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x2, float %pa1_b0d2)
  %pb2_b0d2 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x2, float %pb1_b0d2)
  %pa3_b0d2 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x2, float %pa2_b0d2)
  %pb3_b0d2 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x2, float %pb2_b0d2)
  %dq_b0d2  = fadd float %pa3_b0d2, %pb3_b0d2
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d2, float %a2)
  %q32_b1  = zext i16 %q16_b1 to i32
  %gi_b1   = and i32 %q32_b1, 511
  %si_b1   = lshr i32 %q32_b1, 9
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %sc32_b1 = zext i8 %scb_b1 to i32
  %scr_b1  = lshr i32 %sc32_b1, %sc_sh
  %sc4_b1  = and i32 %scr_b1, 15
  %scf_b1  = uitofp i32 %sc4_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xv0_b1x2 = load <4 x float>, ptr addrspace(1) %px2_1, align 16
  %px4_b1x2 = getelementptr inbounds float, ptr addrspace(1) %px2_1, i64 4
  %xv1_b1x2 = load <4 x float>, ptr addrspace(1) %px4_b1x2, align 16
  %xe0_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 0
  %xe1_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 1
  %xe2_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 2
  %xe3_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 3
  %xe4_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 0
  %xe5_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 1
  %xe6_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 2
  %xe7_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 3
  %pa0_b1d2 = fmul float %wf0_b1, %xe0_b1x2
  %pb0_b1d2 = fmul float %wf1_b1, %xe1_b1x2
  %pa1_b1d2 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x2, float %pa0_b1d2)
  %pb1_b1d2 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x2, float %pb0_b1d2)
  %pa2_b1d2 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x2, float %pa1_b1d2)
  %pb2_b1d2 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x2, float %pb1_b1d2)
  %pa3_b1d2 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x2, float %pa2_b1d2)
  %pb3_b1d2 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x2, float %pb2_b1d2)
  %dq_b1d2  = fadd float %pa3_b1d2, %pb3_b1d2
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d2, float %a2_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %at2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 74
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q16_bt  = load i16, ptr addrspace(1) %pqs_bt, align 2
  %psc_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sc_bo64
  %scb_bt  = load i8, ptr addrspace(1) %psc_bt, align 1
  %q32_bt  = zext i16 %q16_bt to i32
  %gi_bt   = and i32 %q32_bt, 511
  %si_bt   = lshr i32 %q32_bt, 9
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %sc32_bt = zext i8 %scb_bt to i32
  %scr_bt  = lshr i32 %sc32_bt, %sc_sh
  %sc4_bt  = and i32 %scr_bt, 15
  %scf_bt  = uitofp i32 %sc4_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xv0_btx2 = load <4 x float>, ptr addrspace(1) %pxt2, align 16
  %px4_btx2 = getelementptr inbounds float, ptr addrspace(1) %pxt2, i64 4
  %xv1_btx2 = load <4 x float>, ptr addrspace(1) %px4_btx2, align 16
  %xe0_btx2 = extractelement <4 x float> %xv0_btx2, i32 0
  %xe1_btx2 = extractelement <4 x float> %xv0_btx2, i32 1
  %xe2_btx2 = extractelement <4 x float> %xv0_btx2, i32 2
  %xe3_btx2 = extractelement <4 x float> %xv0_btx2, i32 3
  %xe4_btx2 = extractelement <4 x float> %xv1_btx2, i32 0
  %xe5_btx2 = extractelement <4 x float> %xv1_btx2, i32 1
  %xe6_btx2 = extractelement <4 x float> %xv1_btx2, i32 2
  %xe7_btx2 = extractelement <4 x float> %xv1_btx2, i32 3
  %pa0_btd2 = fmul float %wf0_bt, %xe0_btx2
  %pb0_btd2 = fmul float %wf1_bt, %xe1_btx2
  %pa1_btd2 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx2, float %pa0_btd2)
  %pb1_btd2 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx2, float %pb0_btd2)
  %pa2_btd2 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx2, float %pa1_btd2)
  %pb2_btd2 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx2, float %pb1_btd2)
  %pa3_btd2 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx2, float %pa2_btd2)
  %pb3_btd2 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx2, float %pb2_btd2)
  %dq_btd2  = fadd float %pa3_btd2, %pb3_btd2
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd2, float %at2)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %ar2 = phi float [ %at2, %chk_t ], [ %af2, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %s2 = call float @w4_wave32_sum(float %ar2)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  %v0  = fmul float %s0, %w0
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y0, i64 %row64
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  %v1  = fmul float %s1, %w1
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y1, i64 %row64
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  %v2  = fmul float %s2, %w2
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y2, i64 %row64
  br i1 %da, label %sa2, label %ss2
sa2:
  %o2  = load float, ptr addrspace(1) %py2, align 4
  %n2  = fadd float %o2, %v2
  store float %n2, ptr addrspace(1) %py2, align 4
  br label %sn2
ss2:
  store float %v2, ptr addrspace(1) %py2, align 4
  br label %sn2
sn2:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xs_b5_v2_w32 — FP16-LUT 2x-MLP Masked B=1..5 GEMM!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b5_v2_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %mask,
    float %w0, float %w1, float %w2, float %w3, float %w4,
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
  %K64    = zext i32 %K to i64
  %M64    = zext i32 %M to i64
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
  %cb0_0 = and i32 %mask, 1
  %cb0   = icmp ne i32 %cb0_0, 0
  %xo0   = mul i64 0, %K64
  %xr0   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x
  %xb0   = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x
  %xb1   = getelementptr inbounds float, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x
  %xb2   = getelementptr inbounds float, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x
  %xb3   = getelementptr inbounds float, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x
  %xb4   = getelementptr inbounds float, ptr addrspace(1) %xs4, i64 %x_off64
  %nb_even = and i32 %nb, -2
  %has2    = icmp ugt i32 %nb_even, 0
  br i1 %has2, label %loop2, label %chk_t

loop2:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop2 ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_1, %loop2 ]
  %a4 = phi float [ 0.0, %prep ], [ %a4_1, %loop2 ]
  %bi64 = zext i32 %bi to i64
  %bo0  = mul i64 %bi64, 74
  %blk0 = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bo0
  %blk1 = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 74
  %kb0  = shl i64 %bi64, 8
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 256
  %px3_0 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb0
  %px3_1 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 256
  %px4_0 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb0
  %px4_1 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 256
  %d_b0    = call float @w4_load_f16(ptr addrspace(1) %blk0)
  %pqs_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %qs_bo64
  %q16_b0  = load i16, ptr addrspace(1) %pqs_b0, align 2
  %psc_b0  = getelementptr inbounds i8, ptr addrspace(1) %blk0, i64 %sc_bo64
  %scb_b0  = load i8, ptr addrspace(1) %psc_b0, align 1
  %d_b1    = call float @w4_load_f16(ptr addrspace(1) %blk1)
  %pqs_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %qs_bo64
  %q16_b1  = load i16, ptr addrspace(1) %pqs_b1, align 2
  %psc_b1  = getelementptr inbounds i8, ptr addrspace(1) %blk1, i64 %sc_bo64
  %scb_b1  = load i8, ptr addrspace(1) %psc_b1, align 1
  %q32_b0  = zext i16 %q16_b0 to i32
  %gi_b0   = and i32 %q32_b0, 511
  %si_b0   = lshr i32 %q32_b0, 9
  %gi64_b0 = zext i32 %gi_b0 to i64
  %pg_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b0
  %graw_b0 = load <4 x i32>, ptr addrspace(1) %pg_b0, align 16
  %si64_b0 = zext i32 %si_b0 to i64
  %ps_b0   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b0
  %sm_b0   = load <4 x i32>, ptr addrspace(1) %ps_b0, align 16
  %gs_b0   = xor <4 x i32> %graw_b0, %sm_b0
  %gh_b0   = bitcast <4 x i32> %gs_b0 to <8 x half>
  %sc32_b0 = zext i8 %scb_b0 to i32
  %scr_b0  = lshr i32 %sc32_b0, %sc_sh
  %sc4_b0  = and i32 %scr_b0, 15
  %scf_b0  = uitofp i32 %sc4_b0 to float
  %sch_b0  = fadd float %scf_b0, 5.000000e-01
  %dba_b0  = fmul float %d_b0, %sch_b0
  %sc_b0   = fmul float %dba_b0, 2.500000e-01
  %wh0_b0 = extractelement <8 x half> %gh_b0, i32 0
  %wf0_b0 = fpext half %wh0_b0 to float
  %wh1_b0 = extractelement <8 x half> %gh_b0, i32 1
  %wf1_b0 = fpext half %wh1_b0 to float
  %wh2_b0 = extractelement <8 x half> %gh_b0, i32 2
  %wf2_b0 = fpext half %wh2_b0 to float
  %wh3_b0 = extractelement <8 x half> %gh_b0, i32 3
  %wf3_b0 = fpext half %wh3_b0 to float
  %wh4_b0 = extractelement <8 x half> %gh_b0, i32 4
  %wf4_b0 = fpext half %wh4_b0 to float
  %wh5_b0 = extractelement <8 x half> %gh_b0, i32 5
  %wf5_b0 = fpext half %wh5_b0 to float
  %wh6_b0 = extractelement <8 x half> %gh_b0, i32 6
  %wf6_b0 = fpext half %wh6_b0 to float
  %wh7_b0 = extractelement <8 x half> %gh_b0, i32 7
  %wf7_b0 = fpext half %wh7_b0 to float
  %xv0_b0x0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %px4_b0x0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 4
  %xv1_b0x0 = load <4 x float>, ptr addrspace(1) %px4_b0x0, align 16
  %xe0_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 0
  %xe1_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 1
  %xe2_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 2
  %xe3_b0x0 = extractelement <4 x float> %xv0_b0x0, i32 3
  %xe4_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 0
  %xe5_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 1
  %xe6_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 2
  %xe7_b0x0 = extractelement <4 x float> %xv1_b0x0, i32 3
  %pa0_b0d0 = fmul float %wf0_b0, %xe0_b0x0
  %pb0_b0d0 = fmul float %wf1_b0, %xe1_b0x0
  %pa1_b0d0 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x0, float %pa0_b0d0)
  %pb1_b0d0 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x0, float %pb0_b0d0)
  %pa2_b0d0 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x0, float %pa1_b0d0)
  %pb2_b0d0 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x0, float %pb1_b0d0)
  %pa3_b0d0 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x0, float %pa2_b0d0)
  %pb3_b0d0 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x0, float %pb2_b0d0)
  %dq_b0d0  = fadd float %pa3_b0d0, %pb3_b0d0
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xv0_b0x1 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %px4_b0x1 = getelementptr inbounds float, ptr addrspace(1) %px1_0, i64 4
  %xv1_b0x1 = load <4 x float>, ptr addrspace(1) %px4_b0x1, align 16
  %xe0_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 0
  %xe1_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 1
  %xe2_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 2
  %xe3_b0x1 = extractelement <4 x float> %xv0_b0x1, i32 3
  %xe4_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 0
  %xe5_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 1
  %xe6_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 2
  %xe7_b0x1 = extractelement <4 x float> %xv1_b0x1, i32 3
  %pa0_b0d1 = fmul float %wf0_b0, %xe0_b0x1
  %pb0_b0d1 = fmul float %wf1_b0, %xe1_b0x1
  %pa1_b0d1 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x1, float %pa0_b0d1)
  %pb1_b0d1 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x1, float %pb0_b0d1)
  %pa2_b0d1 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x1, float %pa1_b0d1)
  %pb2_b0d1 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x1, float %pb1_b0d1)
  %pa3_b0d1 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x1, float %pa2_b0d1)
  %pb3_b0d1 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x1, float %pb2_b0d1)
  %dq_b0d1  = fadd float %pa3_b0d1, %pb3_b0d1
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xv0_b0x2 = load <4 x float>, ptr addrspace(1) %px2_0, align 16
  %px4_b0x2 = getelementptr inbounds float, ptr addrspace(1) %px2_0, i64 4
  %xv1_b0x2 = load <4 x float>, ptr addrspace(1) %px4_b0x2, align 16
  %xe0_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 0
  %xe1_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 1
  %xe2_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 2
  %xe3_b0x2 = extractelement <4 x float> %xv0_b0x2, i32 3
  %xe4_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 0
  %xe5_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 1
  %xe6_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 2
  %xe7_b0x2 = extractelement <4 x float> %xv1_b0x2, i32 3
  %pa0_b0d2 = fmul float %wf0_b0, %xe0_b0x2
  %pb0_b0d2 = fmul float %wf1_b0, %xe1_b0x2
  %pa1_b0d2 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x2, float %pa0_b0d2)
  %pb1_b0d2 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x2, float %pb0_b0d2)
  %pa2_b0d2 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x2, float %pa1_b0d2)
  %pb2_b0d2 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x2, float %pb1_b0d2)
  %pa3_b0d2 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x2, float %pa2_b0d2)
  %pb3_b0d2 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x2, float %pb2_b0d2)
  %dq_b0d2  = fadd float %pa3_b0d2, %pb3_b0d2
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d2, float %a2)
  %xv0_b0x3 = load <4 x float>, ptr addrspace(1) %px3_0, align 16
  %px4_b0x3 = getelementptr inbounds float, ptr addrspace(1) %px3_0, i64 4
  %xv1_b0x3 = load <4 x float>, ptr addrspace(1) %px4_b0x3, align 16
  %xe0_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 0
  %xe1_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 1
  %xe2_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 2
  %xe3_b0x3 = extractelement <4 x float> %xv0_b0x3, i32 3
  %xe4_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 0
  %xe5_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 1
  %xe6_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 2
  %xe7_b0x3 = extractelement <4 x float> %xv1_b0x3, i32 3
  %pa0_b0d3 = fmul float %wf0_b0, %xe0_b0x3
  %pb0_b0d3 = fmul float %wf1_b0, %xe1_b0x3
  %pa1_b0d3 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x3, float %pa0_b0d3)
  %pb1_b0d3 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x3, float %pb0_b0d3)
  %pa2_b0d3 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x3, float %pa1_b0d3)
  %pb2_b0d3 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x3, float %pb1_b0d3)
  %pa3_b0d3 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x3, float %pa2_b0d3)
  %pb3_b0d3 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x3, float %pb2_b0d3)
  %dq_b0d3  = fadd float %pa3_b0d3, %pb3_b0d3
  %a3_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d3, float %a3)
  %xv0_b0x4 = load <4 x float>, ptr addrspace(1) %px4_0, align 16
  %px4_b0x4 = getelementptr inbounds float, ptr addrspace(1) %px4_0, i64 4
  %xv1_b0x4 = load <4 x float>, ptr addrspace(1) %px4_b0x4, align 16
  %xe0_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 0
  %xe1_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 1
  %xe2_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 2
  %xe3_b0x4 = extractelement <4 x float> %xv0_b0x4, i32 3
  %xe4_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 0
  %xe5_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 1
  %xe6_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 2
  %xe7_b0x4 = extractelement <4 x float> %xv1_b0x4, i32 3
  %pa0_b0d4 = fmul float %wf0_b0, %xe0_b0x4
  %pb0_b0d4 = fmul float %wf1_b0, %xe1_b0x4
  %pa1_b0d4 = call float @llvm.fma.f32(float %wf2_b0, float %xe2_b0x4, float %pa0_b0d4)
  %pb1_b0d4 = call float @llvm.fma.f32(float %wf3_b0, float %xe3_b0x4, float %pb0_b0d4)
  %pa2_b0d4 = call float @llvm.fma.f32(float %wf4_b0, float %xe4_b0x4, float %pa1_b0d4)
  %pb2_b0d4 = call float @llvm.fma.f32(float %wf5_b0, float %xe5_b0x4, float %pb1_b0d4)
  %pa3_b0d4 = call float @llvm.fma.f32(float %wf6_b0, float %xe6_b0x4, float %pa2_b0d4)
  %pb3_b0d4 = call float @llvm.fma.f32(float %wf7_b0, float %xe7_b0x4, float %pb2_b0d4)
  %dq_b0d4  = fadd float %pa3_b0d4, %pb3_b0d4
  %a4_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d4, float %a4)
  %q32_b1  = zext i16 %q16_b1 to i32
  %gi_b1   = and i32 %q32_b1, 511
  %si_b1   = lshr i32 %q32_b1, 9
  %gi64_b1 = zext i32 %gi_b1 to i64
  %pg_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_b1
  %graw_b1 = load <4 x i32>, ptr addrspace(1) %pg_b1, align 16
  %si64_b1 = zext i32 %si_b1 to i64
  %ps_b1   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_b1
  %sm_b1   = load <4 x i32>, ptr addrspace(1) %ps_b1, align 16
  %gs_b1   = xor <4 x i32> %graw_b1, %sm_b1
  %gh_b1   = bitcast <4 x i32> %gs_b1 to <8 x half>
  %sc32_b1 = zext i8 %scb_b1 to i32
  %scr_b1  = lshr i32 %sc32_b1, %sc_sh
  %sc4_b1  = and i32 %scr_b1, 15
  %scf_b1  = uitofp i32 %sc4_b1 to float
  %sch_b1  = fadd float %scf_b1, 5.000000e-01
  %dba_b1  = fmul float %d_b1, %sch_b1
  %sc_b1   = fmul float %dba_b1, 2.500000e-01
  %wh0_b1 = extractelement <8 x half> %gh_b1, i32 0
  %wf0_b1 = fpext half %wh0_b1 to float
  %wh1_b1 = extractelement <8 x half> %gh_b1, i32 1
  %wf1_b1 = fpext half %wh1_b1 to float
  %wh2_b1 = extractelement <8 x half> %gh_b1, i32 2
  %wf2_b1 = fpext half %wh2_b1 to float
  %wh3_b1 = extractelement <8 x half> %gh_b1, i32 3
  %wf3_b1 = fpext half %wh3_b1 to float
  %wh4_b1 = extractelement <8 x half> %gh_b1, i32 4
  %wf4_b1 = fpext half %wh4_b1 to float
  %wh5_b1 = extractelement <8 x half> %gh_b1, i32 5
  %wf5_b1 = fpext half %wh5_b1 to float
  %wh6_b1 = extractelement <8 x half> %gh_b1, i32 6
  %wf6_b1 = fpext half %wh6_b1 to float
  %wh7_b1 = extractelement <8 x half> %gh_b1, i32 7
  %wf7_b1 = fpext half %wh7_b1 to float
  %xv0_b1x0 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %px4_b1x0 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 4
  %xv1_b1x0 = load <4 x float>, ptr addrspace(1) %px4_b1x0, align 16
  %xe0_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 0
  %xe1_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 1
  %xe2_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 2
  %xe3_b1x0 = extractelement <4 x float> %xv0_b1x0, i32 3
  %xe4_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 0
  %xe5_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 1
  %xe6_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 2
  %xe7_b1x0 = extractelement <4 x float> %xv1_b1x0, i32 3
  %pa0_b1d0 = fmul float %wf0_b1, %xe0_b1x0
  %pb0_b1d0 = fmul float %wf1_b1, %xe1_b1x0
  %pa1_b1d0 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x0, float %pa0_b1d0)
  %pb1_b1d0 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x0, float %pb0_b1d0)
  %pa2_b1d0 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x0, float %pa1_b1d0)
  %pb2_b1d0 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x0, float %pb1_b1d0)
  %pa3_b1d0 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x0, float %pa2_b1d0)
  %pb3_b1d0 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x0, float %pb2_b1d0)
  %dq_b1d0  = fadd float %pa3_b1d0, %pb3_b1d0
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xv0_b1x1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %px4_b1x1 = getelementptr inbounds float, ptr addrspace(1) %px1_1, i64 4
  %xv1_b1x1 = load <4 x float>, ptr addrspace(1) %px4_b1x1, align 16
  %xe0_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 0
  %xe1_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 1
  %xe2_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 2
  %xe3_b1x1 = extractelement <4 x float> %xv0_b1x1, i32 3
  %xe4_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 0
  %xe5_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 1
  %xe6_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 2
  %xe7_b1x1 = extractelement <4 x float> %xv1_b1x1, i32 3
  %pa0_b1d1 = fmul float %wf0_b1, %xe0_b1x1
  %pb0_b1d1 = fmul float %wf1_b1, %xe1_b1x1
  %pa1_b1d1 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x1, float %pa0_b1d1)
  %pb1_b1d1 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x1, float %pb0_b1d1)
  %pa2_b1d1 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x1, float %pa1_b1d1)
  %pb2_b1d1 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x1, float %pb1_b1d1)
  %pa3_b1d1 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x1, float %pa2_b1d1)
  %pb3_b1d1 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x1, float %pb2_b1d1)
  %dq_b1d1  = fadd float %pa3_b1d1, %pb3_b1d1
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xv0_b1x2 = load <4 x float>, ptr addrspace(1) %px2_1, align 16
  %px4_b1x2 = getelementptr inbounds float, ptr addrspace(1) %px2_1, i64 4
  %xv1_b1x2 = load <4 x float>, ptr addrspace(1) %px4_b1x2, align 16
  %xe0_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 0
  %xe1_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 1
  %xe2_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 2
  %xe3_b1x2 = extractelement <4 x float> %xv0_b1x2, i32 3
  %xe4_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 0
  %xe5_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 1
  %xe6_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 2
  %xe7_b1x2 = extractelement <4 x float> %xv1_b1x2, i32 3
  %pa0_b1d2 = fmul float %wf0_b1, %xe0_b1x2
  %pb0_b1d2 = fmul float %wf1_b1, %xe1_b1x2
  %pa1_b1d2 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x2, float %pa0_b1d2)
  %pb1_b1d2 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x2, float %pb0_b1d2)
  %pa2_b1d2 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x2, float %pa1_b1d2)
  %pb2_b1d2 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x2, float %pb1_b1d2)
  %pa3_b1d2 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x2, float %pa2_b1d2)
  %pb3_b1d2 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x2, float %pb2_b1d2)
  %dq_b1d2  = fadd float %pa3_b1d2, %pb3_b1d2
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d2, float %a2_0)
  %xv0_b1x3 = load <4 x float>, ptr addrspace(1) %px3_1, align 16
  %px4_b1x3 = getelementptr inbounds float, ptr addrspace(1) %px3_1, i64 4
  %xv1_b1x3 = load <4 x float>, ptr addrspace(1) %px4_b1x3, align 16
  %xe0_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 0
  %xe1_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 1
  %xe2_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 2
  %xe3_b1x3 = extractelement <4 x float> %xv0_b1x3, i32 3
  %xe4_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 0
  %xe5_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 1
  %xe6_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 2
  %xe7_b1x3 = extractelement <4 x float> %xv1_b1x3, i32 3
  %pa0_b1d3 = fmul float %wf0_b1, %xe0_b1x3
  %pb0_b1d3 = fmul float %wf1_b1, %xe1_b1x3
  %pa1_b1d3 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x3, float %pa0_b1d3)
  %pb1_b1d3 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x3, float %pb0_b1d3)
  %pa2_b1d3 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x3, float %pa1_b1d3)
  %pb2_b1d3 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x3, float %pb1_b1d3)
  %pa3_b1d3 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x3, float %pa2_b1d3)
  %pb3_b1d3 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x3, float %pb2_b1d3)
  %dq_b1d3  = fadd float %pa3_b1d3, %pb3_b1d3
  %a3_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d3, float %a3_0)
  %xv0_b1x4 = load <4 x float>, ptr addrspace(1) %px4_1, align 16
  %px4_b1x4 = getelementptr inbounds float, ptr addrspace(1) %px4_1, i64 4
  %xv1_b1x4 = load <4 x float>, ptr addrspace(1) %px4_b1x4, align 16
  %xe0_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 0
  %xe1_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 1
  %xe2_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 2
  %xe3_b1x4 = extractelement <4 x float> %xv0_b1x4, i32 3
  %xe4_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 0
  %xe5_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 1
  %xe6_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 2
  %xe7_b1x4 = extractelement <4 x float> %xv1_b1x4, i32 3
  %pa0_b1d4 = fmul float %wf0_b1, %xe0_b1x4
  %pb0_b1d4 = fmul float %wf1_b1, %xe1_b1x4
  %pa1_b1d4 = call float @llvm.fma.f32(float %wf2_b1, float %xe2_b1x4, float %pa0_b1d4)
  %pb1_b1d4 = call float @llvm.fma.f32(float %wf3_b1, float %xe3_b1x4, float %pb0_b1d4)
  %pa2_b1d4 = call float @llvm.fma.f32(float %wf4_b1, float %xe4_b1x4, float %pa1_b1d4)
  %pb2_b1d4 = call float @llvm.fma.f32(float %wf5_b1, float %xe5_b1x4, float %pb1_b1d4)
  %pa3_b1d4 = call float @llvm.fma.f32(float %wf6_b1, float %xe6_b1x4, float %pa2_b1d4)
  %pb3_b1d4 = call float @llvm.fma.f32(float %wf7_b1, float %xe7_b1x4, float %pb2_b1d4)
  %dq_b1d4  = fadd float %pa3_b1d4, %pb3_b1d4
  %a4_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d4, float %a4_0)
  %bi_n = add i32 %bi, 2
  %more = icmp ult i32 %bi_n, %nb_even
  br i1 %more, label %loop2, label %chk_t

chk_t:
  %at0 = phi float [ 0.0, %prep ], [ %a0_1, %loop2 ]
  %at1 = phi float [ 0.0, %prep ], [ %a1_1, %loop2 ]
  %at2 = phi float [ 0.0, %prep ], [ %a2_1, %loop2 ]
  %at3 = phi float [ 0.0, %prep ], [ %a3_1, %loop2 ]
  %at4 = phi float [ 0.0, %prep ], [ %a4_1, %loop2 ]
  %hast = icmp ult i32 %nb_even, %nb
  br i1 %hast, label %tail, label %reduce

tail:
  %bt64 = zext i32 %nb_even to i64
  %bot  = mul i64 %bt64, 74
  %blkt = getelementptr inbounds i8, ptr addrspace(1) %w_base, i64 %bot
  %kbt  = shl i64 %bt64, 8
  %pxt0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kbt
  %pxt3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kbt
  %pxt4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q16_bt  = load i16, ptr addrspace(1) %pqs_bt, align 2
  %psc_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sc_bo64
  %scb_bt  = load i8, ptr addrspace(1) %psc_bt, align 1
  %q32_bt  = zext i16 %q16_bt to i32
  %gi_bt   = and i32 %q32_bt, 511
  %si_bt   = lshr i32 %q32_bt, 9
  %gi64_bt = zext i32 %gi_bt to i64
  %pg_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_bt
  %graw_bt = load <4 x i32>, ptr addrspace(1) %pg_bt, align 16
  %si64_bt = zext i32 %si_bt to i64
  %ps_bt   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_bt
  %sm_bt   = load <4 x i32>, ptr addrspace(1) %ps_bt, align 16
  %gs_bt   = xor <4 x i32> %graw_bt, %sm_bt
  %gh_bt   = bitcast <4 x i32> %gs_bt to <8 x half>
  %sc32_bt = zext i8 %scb_bt to i32
  %scr_bt  = lshr i32 %sc32_bt, %sc_sh
  %sc4_bt  = and i32 %scr_bt, 15
  %scf_bt  = uitofp i32 %sc4_bt to float
  %sch_bt  = fadd float %scf_bt, 5.000000e-01
  %dba_bt  = fmul float %d_bt, %sch_bt
  %sc_bt   = fmul float %dba_bt, 2.500000e-01
  %wh0_bt = extractelement <8 x half> %gh_bt, i32 0
  %wf0_bt = fpext half %wh0_bt to float
  %wh1_bt = extractelement <8 x half> %gh_bt, i32 1
  %wf1_bt = fpext half %wh1_bt to float
  %wh2_bt = extractelement <8 x half> %gh_bt, i32 2
  %wf2_bt = fpext half %wh2_bt to float
  %wh3_bt = extractelement <8 x half> %gh_bt, i32 3
  %wf3_bt = fpext half %wh3_bt to float
  %wh4_bt = extractelement <8 x half> %gh_bt, i32 4
  %wf4_bt = fpext half %wh4_bt to float
  %wh5_bt = extractelement <8 x half> %gh_bt, i32 5
  %wf5_bt = fpext half %wh5_bt to float
  %wh6_bt = extractelement <8 x half> %gh_bt, i32 6
  %wf6_bt = fpext half %wh6_bt to float
  %wh7_bt = extractelement <8 x half> %gh_bt, i32 7
  %wf7_bt = fpext half %wh7_bt to float
  %xv0_btx0 = load <4 x float>, ptr addrspace(1) %pxt0, align 16
  %px4_btx0 = getelementptr inbounds float, ptr addrspace(1) %pxt0, i64 4
  %xv1_btx0 = load <4 x float>, ptr addrspace(1) %px4_btx0, align 16
  %xe0_btx0 = extractelement <4 x float> %xv0_btx0, i32 0
  %xe1_btx0 = extractelement <4 x float> %xv0_btx0, i32 1
  %xe2_btx0 = extractelement <4 x float> %xv0_btx0, i32 2
  %xe3_btx0 = extractelement <4 x float> %xv0_btx0, i32 3
  %xe4_btx0 = extractelement <4 x float> %xv1_btx0, i32 0
  %xe5_btx0 = extractelement <4 x float> %xv1_btx0, i32 1
  %xe6_btx0 = extractelement <4 x float> %xv1_btx0, i32 2
  %xe7_btx0 = extractelement <4 x float> %xv1_btx0, i32 3
  %pa0_btd0 = fmul float %wf0_bt, %xe0_btx0
  %pb0_btd0 = fmul float %wf1_bt, %xe1_btx0
  %pa1_btd0 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx0, float %pa0_btd0)
  %pb1_btd0 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx0, float %pb0_btd0)
  %pa2_btd0 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx0, float %pa1_btd0)
  %pb2_btd0 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx0, float %pb1_btd0)
  %pa3_btd0 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx0, float %pa2_btd0)
  %pb3_btd0 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx0, float %pb2_btd0)
  %dq_btd0  = fadd float %pa3_btd0, %pb3_btd0
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xv0_btx1 = load <4 x float>, ptr addrspace(1) %pxt1, align 16
  %px4_btx1 = getelementptr inbounds float, ptr addrspace(1) %pxt1, i64 4
  %xv1_btx1 = load <4 x float>, ptr addrspace(1) %px4_btx1, align 16
  %xe0_btx1 = extractelement <4 x float> %xv0_btx1, i32 0
  %xe1_btx1 = extractelement <4 x float> %xv0_btx1, i32 1
  %xe2_btx1 = extractelement <4 x float> %xv0_btx1, i32 2
  %xe3_btx1 = extractelement <4 x float> %xv0_btx1, i32 3
  %xe4_btx1 = extractelement <4 x float> %xv1_btx1, i32 0
  %xe5_btx1 = extractelement <4 x float> %xv1_btx1, i32 1
  %xe6_btx1 = extractelement <4 x float> %xv1_btx1, i32 2
  %xe7_btx1 = extractelement <4 x float> %xv1_btx1, i32 3
  %pa0_btd1 = fmul float %wf0_bt, %xe0_btx1
  %pb0_btd1 = fmul float %wf1_bt, %xe1_btx1
  %pa1_btd1 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx1, float %pa0_btd1)
  %pb1_btd1 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx1, float %pb0_btd1)
  %pa2_btd1 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx1, float %pa1_btd1)
  %pb2_btd1 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx1, float %pb1_btd1)
  %pa3_btd1 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx1, float %pa2_btd1)
  %pb3_btd1 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx1, float %pb2_btd1)
  %dq_btd1  = fadd float %pa3_btd1, %pb3_btd1
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xv0_btx2 = load <4 x float>, ptr addrspace(1) %pxt2, align 16
  %px4_btx2 = getelementptr inbounds float, ptr addrspace(1) %pxt2, i64 4
  %xv1_btx2 = load <4 x float>, ptr addrspace(1) %px4_btx2, align 16
  %xe0_btx2 = extractelement <4 x float> %xv0_btx2, i32 0
  %xe1_btx2 = extractelement <4 x float> %xv0_btx2, i32 1
  %xe2_btx2 = extractelement <4 x float> %xv0_btx2, i32 2
  %xe3_btx2 = extractelement <4 x float> %xv0_btx2, i32 3
  %xe4_btx2 = extractelement <4 x float> %xv1_btx2, i32 0
  %xe5_btx2 = extractelement <4 x float> %xv1_btx2, i32 1
  %xe6_btx2 = extractelement <4 x float> %xv1_btx2, i32 2
  %xe7_btx2 = extractelement <4 x float> %xv1_btx2, i32 3
  %pa0_btd2 = fmul float %wf0_bt, %xe0_btx2
  %pb0_btd2 = fmul float %wf1_bt, %xe1_btx2
  %pa1_btd2 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx2, float %pa0_btd2)
  %pb1_btd2 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx2, float %pb0_btd2)
  %pa2_btd2 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx2, float %pa1_btd2)
  %pb2_btd2 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx2, float %pb1_btd2)
  %pa3_btd2 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx2, float %pa2_btd2)
  %pb3_btd2 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx2, float %pb2_btd2)
  %dq_btd2  = fadd float %pa3_btd2, %pb3_btd2
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd2, float %at2)
  %xv0_btx3 = load <4 x float>, ptr addrspace(1) %pxt3, align 16
  %px4_btx3 = getelementptr inbounds float, ptr addrspace(1) %pxt3, i64 4
  %xv1_btx3 = load <4 x float>, ptr addrspace(1) %px4_btx3, align 16
  %xe0_btx3 = extractelement <4 x float> %xv0_btx3, i32 0
  %xe1_btx3 = extractelement <4 x float> %xv0_btx3, i32 1
  %xe2_btx3 = extractelement <4 x float> %xv0_btx3, i32 2
  %xe3_btx3 = extractelement <4 x float> %xv0_btx3, i32 3
  %xe4_btx3 = extractelement <4 x float> %xv1_btx3, i32 0
  %xe5_btx3 = extractelement <4 x float> %xv1_btx3, i32 1
  %xe6_btx3 = extractelement <4 x float> %xv1_btx3, i32 2
  %xe7_btx3 = extractelement <4 x float> %xv1_btx3, i32 3
  %pa0_btd3 = fmul float %wf0_bt, %xe0_btx3
  %pb0_btd3 = fmul float %wf1_bt, %xe1_btx3
  %pa1_btd3 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx3, float %pa0_btd3)
  %pb1_btd3 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx3, float %pb0_btd3)
  %pa2_btd3 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx3, float %pa1_btd3)
  %pb2_btd3 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx3, float %pb1_btd3)
  %pa3_btd3 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx3, float %pa2_btd3)
  %pb3_btd3 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx3, float %pb2_btd3)
  %dq_btd3  = fadd float %pa3_btd3, %pb3_btd3
  %af3 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd3, float %at3)
  %xv0_btx4 = load <4 x float>, ptr addrspace(1) %pxt4, align 16
  %px4_btx4 = getelementptr inbounds float, ptr addrspace(1) %pxt4, i64 4
  %xv1_btx4 = load <4 x float>, ptr addrspace(1) %px4_btx4, align 16
  %xe0_btx4 = extractelement <4 x float> %xv0_btx4, i32 0
  %xe1_btx4 = extractelement <4 x float> %xv0_btx4, i32 1
  %xe2_btx4 = extractelement <4 x float> %xv0_btx4, i32 2
  %xe3_btx4 = extractelement <4 x float> %xv0_btx4, i32 3
  %xe4_btx4 = extractelement <4 x float> %xv1_btx4, i32 0
  %xe5_btx4 = extractelement <4 x float> %xv1_btx4, i32 1
  %xe6_btx4 = extractelement <4 x float> %xv1_btx4, i32 2
  %xe7_btx4 = extractelement <4 x float> %xv1_btx4, i32 3
  %pa0_btd4 = fmul float %wf0_bt, %xe0_btx4
  %pb0_btd4 = fmul float %wf1_bt, %xe1_btx4
  %pa1_btd4 = call float @llvm.fma.f32(float %wf2_bt, float %xe2_btx4, float %pa0_btd4)
  %pb1_btd4 = call float @llvm.fma.f32(float %wf3_bt, float %xe3_btx4, float %pb0_btd4)
  %pa2_btd4 = call float @llvm.fma.f32(float %wf4_bt, float %xe4_btx4, float %pa1_btd4)
  %pb2_btd4 = call float @llvm.fma.f32(float %wf5_bt, float %xe5_btx4, float %pb1_btd4)
  %pa3_btd4 = call float @llvm.fma.f32(float %wf6_bt, float %xe6_btx4, float %pa2_btd4)
  %pb3_btd4 = call float @llvm.fma.f32(float %wf7_bt, float %xe7_btx4, float %pb2_btd4)
  %dq_btd4  = fadd float %pa3_btd4, %pb3_btd4
  %af4 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd4, float %at4)
  br label %reduce

reduce:
  %ar0 = phi float [ %at0, %chk_t ], [ %af0, %tail ]
  %ar1 = phi float [ %at1, %chk_t ], [ %af1, %tail ]
  %ar2 = phi float [ %at2, %chk_t ], [ %af2, %tail ]
  %ar3 = phi float [ %at3, %chk_t ], [ %af3, %tail ]
  %ar4 = phi float [ %at4, %chk_t ], [ %af4, %tail ]
  %s0 = call float @w4_wave32_sum(float %ar0)
  %s1 = call float @w4_wave32_sum(float %ar1)
  %s2 = call float @w4_wave32_sum(float %ar2)
  %s3 = call float @w4_wave32_sum(float %ar3)
  %s4 = call float @w4_wave32_sum(float %ar4)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %da = icmp ne i32 %add_flag, 0
  br i1 %cb0, label %sb0, label %sn0
sb0:
  %v0  = fmul float %s0, %w0
  %yo0 = mul i64 0, %M64
  %yi0 = add i64 %yo0, %row64
  %py0 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi0
  br i1 %da, label %sa0, label %ss0
sa0:
  %o0  = load float, ptr addrspace(1) %py0, align 4
  %n0  = fadd float %o0, %v0
  store float %n0, ptr addrspace(1) %py0, align 4
  br label %sn0
ss0:
  store float %v0, ptr addrspace(1) %py0, align 4
  br label %sn0
sn0:
  br i1 %cb1, label %sb1, label %sn1
sb1:
  %v1  = fmul float %s1, %w1
  %yo1 = mul i64 1, %M64
  %yi1 = add i64 %yo1, %row64
  %py1 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi1
  br i1 %da, label %sa1, label %ss1
sa1:
  %o1  = load float, ptr addrspace(1) %py1, align 4
  %n1  = fadd float %o1, %v1
  store float %n1, ptr addrspace(1) %py1, align 4
  br label %sn1
ss1:
  store float %v1, ptr addrspace(1) %py1, align 4
  br label %sn1
sn1:
  br i1 %cb2, label %sb2, label %sn2
sb2:
  %v2  = fmul float %s2, %w2
  %yo2 = mul i64 2, %M64
  %yi2 = add i64 %yo2, %row64
  %py2 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi2
  br i1 %da, label %sa2, label %ss2
sa2:
  %o2  = load float, ptr addrspace(1) %py2, align 4
  %n2  = fadd float %o2, %v2
  store float %n2, ptr addrspace(1) %py2, align 4
  br label %sn2
ss2:
  store float %v2, ptr addrspace(1) %py2, align 4
  br label %sn2
sn2:
  br i1 %cb3, label %sb3, label %sn3
sb3:
  %v3  = fmul float %s3, %w3
  %yo3 = mul i64 3, %M64
  %yi3 = add i64 %yo3, %row64
  %py3 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi3
  br i1 %da, label %sa3, label %ss3
sa3:
  %o3  = load float, ptr addrspace(1) %py3, align 4
  %n3  = fadd float %o3, %v3
  store float %n3, ptr addrspace(1) %py3, align 4
  br label %sn3
ss3:
  store float %v3, ptr addrspace(1) %py3, align 4
  br label %sn3
sn3:
  br i1 %cb4, label %sb4, label %sn4
sb4:
  %v4  = fmul float %s4, %w4
  %yo4 = mul i64 4, %M64
  %yi4 = add i64 %yo4, %row64
  %py4 = getelementptr inbounds float, ptr addrspace(1) %y, i64 %yi4
  br i1 %da, label %sa4, label %ss4
sa4:
  %o4  = load float, ptr addrspace(1) %py4, align 4
  %n4  = fadd float %o4, %v4
  store float %n4, ptr addrspace(1) %py4, align 4
  br label %sn4
ss4:
  store float %v4, ptr addrspace(1) %py4, align 4
  br label %sn4
sn4:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_mhit_reduce_b5_w32 — Vectorized <4 x float> Parallel-Down Slot Reducer!
; Eliminates ALL serial down-projection GPU barriers in ds41_step_batch!
; Grid: B * ceil((D/4)/256) * 256, workgroup 256.
; slots[s] has stride B * D floats (slot 0 = shexp, slots 1..n_slots-1 = mhit).
; If (init_mask & (1 << b)) != 0, starts from existing dst[b, d4] (e.g. hit1)!
; ============================================================================
define amdgpu_kernel void @ds41_mhit_reduce_b5_w32(
    ptr addrspace(1) noalias readonly %slots,
    ptr addrspace(1) noalias %dst,
    ptr addrspace(1) noalias readonly %masks,
    i32 %D4_vecs, i32 %B, i32 %n_slots, i32 %init_mask, i32 %wpt) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %b    = udiv i32 %gid, %wpt
  %lg   = urem i32 %gid, %wpt
  %lg256 = shl i32 %lg, 8
  %vidx = add i32 %lg256, %tid
  %ok_b = icmp ult i32 %b, %B
  %ok_v = icmp ult i32 %vidx, %D4_vecs
  %ok   = and i1 %ok_b, %ok_v
  br i1 %ok, label %work, label %exit

work:
  %b64   = zext i32 %b to i64
  %D64   = zext i32 %D4_vecs to i64
  %B64   = zext i32 %B to i64
  %v64   = zext i32 %vidx to i64
  %boff  = mul i64 %b64, %D64
  %didx  = add i64 %boff, %v64
  %s_st  = mul i64 %B64, %D64
  %pdst  = getelementptr inbounds <4 x float>, ptr addrspace(1) %dst, i64 %didx
  %bbit  = shl i32 1, %b
  %im    = and i32 %init_mask, %bbit
  %use_i = icmp ne i32 %im, 0
  br i1 %use_i, label %ld_init, label %no_init

ld_init:
  %v0_i = load <4 x float>, ptr addrspace(1) %pdst, align 16
  br label %lchk

no_init:
  br label %lchk

lchk:
  %acc0 = phi <4 x float> [ %v0_i, %ld_init ], [ zeroinitializer, %no_init ]
  %has_s = icmp ugt i32 %n_slots, 0
  br i1 %has_s, label %sloop, label %done

sloop:
  %si  = phi i32 [ 0, %lchk ], [ %si_n, %snext ]
  %acc = phi <4 x float> [ %acc0, %lchk ], [ %acc_n, %snext ]
  %si64 = zext i32 %si to i64
  %pm   = getelementptr inbounds i32, ptr addrspace(1) %masks, i64 %si64
  %mv   = load i32, ptr addrspace(1) %pm, align 4
  %act  = and i32 %mv, %bbit
  %is_a = icmp ne i32 %act, 0
  br i1 %is_a, label %sadd, label %snext

sadd:
  %so0  = mul i64 %si64, %s_st
  %so1  = add i64 %so0, %didx
  %ps   = getelementptr inbounds <4 x float>, ptr addrspace(1) %slots, i64 %so1
  %sv   = load <4 x float>, ptr addrspace(1) %ps, align 16
  %sum  = fadd <4 x float> %acc, %sv
  br label %snext

snext:
  %acc_n = phi <4 x float> [ %acc, %sloop ], [ %sum, %sadd ]
  %si_n  = add i32 %si, 1
  %more  = icmp ult i32 %si_n, %n_slots
  br i1 %more, label %sloop, label %done

done:
  %fin = phi <4 x float> [ %acc0, %lchk ], [ %acc_n, %snext ]
  store <4 x float> %fin, ptr addrspace(1) %pdst, align 16
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_rope_off_b_w32 — 1-Launch Batched RoPE/YaRN across B Tokens (+ SWA Ring!)
; Grid: B * n_heads * 32, workgroup 32.
; If ring_mod > 0: token b lives at slot ((pos0 + b) % ring_mod), stride n_heads*head_dim.
; If ring_mod == 0: token b lives at index b, stride n_heads*head_dim.
; ============================================================================
define amdgpu_kernel void @ds41_rope_off_b_w32(
    ptr addrspace(1) noalias %vec,
    i32 %n_heads,
    i32 %head_dim,
    i32 %n_nope,
    i32 %n_rope,
    i32 %pos0,
    i32 %ring_mod,
    float %freq_base,
    i32 %is_yarn,
    float %yarn_factor,
    float %low_c,
    float %high_c,
    float %mscale,
    i32 %inverse) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %gid  = call i32 @llvm.amdgcn.workgroup.id.x()
  %half = lshr i32 %n_rope, 1
  %ok   = icmp ult i32 %lane, %half
  br i1 %ok, label %work, label %exit

work:
  %b    = udiv i32 %gid, %n_heads
  %h    = urem i32 %gid, %n_heads
  %pos  = add i32 %pos0, %b
  %use_r = icmp ugt i32 %ring_mod, 0
  br i1 %use_r, label %ring_s, label %lin_s

ring_s:
  %rslot = urem i32 %pos, %ring_mod
  br label %got_slot

lin_s:
  br label %got_slot

got_slot:
  %slot = phi i32 [ %rslot, %ring_s ], [ %b, %lin_s ]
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
  %pd   = uitofp i32 %pos to double
  %fd   = fpext float %freq to double
  %thd0 = fmul double %pd, %fd
  %thd1 = fmul double %thd0, 0x3FC45F306DC9C883
  %flr  = call double @llvm.floor.f64(double %thd1)
  %frac = fsub double %thd1, %flr
  %th_r = fmul double %frac, 0x401921FB54442D18
  %th0  = fptrunc double %th_r to float
  %nth0 = fneg float %th0
  %inv  = icmp ne i32 %inverse, 0
  %th   = select i1 %inv, float %nth0, float %th0

  %cs0  = call float @llvm.cos.f32(float %th)
  %sn0  = call float @llvm.sin.f32(float %th)
  %cs   = fmul float %cs0, %ms
  %sn   = fmul float %sn0, %ms

  %nh64   = zext i32 %n_heads to i64
  %sl64   = zext i32 %slot to i64
  %h64    = zext i32 %h to i64
  %hd64   = zext i32 %head_dim to i64
  %nn64   = zext i32 %n_nope to i64
  %sh_i   = mul i64 %sl64, %nh64
  %gh_i   = add i64 %sh_i, %h64
  %base   = mul i64 %gh_i, %hd64
  %off0   = add i64 %base, %nn64
  %l2     = shl i32 %lane, 1
  %l2_64  = zext i32 %l2 to i64
  %idx0   = add i64 %off0, %l2_64
  %idx1   = add i64 %idx0, 1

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

