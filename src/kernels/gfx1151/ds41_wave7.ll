; jaikooo-braid — Wave 7 fdot2 MoE + Fused Multi-Token SwiGLU + Q5K B4 + Zero-Flush DSpark + Tree MLA + Indexed WMMA16
; Ninmu Labs (London, UK) — MIT License

declare float @llvm.amdgcn.fdot2(<2 x half>, <2 x half>, float, i1) #1

@w7_lds_conf = internal addrspace(3) global [8 x float] undef, align 16
@w7_lds_t1v  = internal addrspace(3) global [8 x float] undef, align 16
@w7_lds_t1i  = internal addrspace(3) global [8 x i32]   undef, align 16
@w7_lds_t2v  = internal addrspace(3) global [8 x float] undef, align 16
@w7_lds_t2i  = internal addrspace(3) global [8 x i32]   undef, align 16

; 4-instruction hardware v_dot2_f32_f16 over <8 x half> x <8 x half> -> FP32!
define internal float @w7_fdot2_v8h(<8 x half> %a, <8 x half> %b, float %acc) alwaysinline {
  %a0 = shufflevector <8 x half> %a, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %b0 = shufflevector <8 x half> %b, <8 x half> undef, <2 x i32> <i32 0, i32 1>
  %a1 = shufflevector <8 x half> %a, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %b1 = shufflevector <8 x half> %b, <8 x half> undef, <2 x i32> <i32 2, i32 3>
  %a2 = shufflevector <8 x half> %a, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %b2 = shufflevector <8 x half> %b, <8 x half> undef, <2 x i32> <i32 4, i32 5>
  %a3 = shufflevector <8 x half> %a, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %b3 = shufflevector <8 x half> %b, <8 x half> undef, <2 x i32> <i32 6, i32 7>
  %d0 = call float @llvm.amdgcn.fdot2(<2 x half> %a0, <2 x half> %b0, float %acc, i1 false)
  %d1 = call float @llvm.amdgcn.fdot2(<2 x half> %a1, <2 x half> %b1, float %d0,  i1 false)
  %d2 = call float @llvm.amdgcn.fdot2(<2 x half> %a2, <2 x half> %b2, float %d1,  i1 false)
  %d3 = call float @llvm.amdgcn.fdot2(<2 x half> %a3, <2 x half> %b3, float %d2,  i1 false)
  ret float %d3
}

define internal float @w7_sum_v8h(<8 x half> %x) alwaysinline {
  %r = call float @w7_fdot2_v8h(<8 x half> %x, <8 x half> <half 1.0, half 1.0, half 1.0, half 1.0, half 1.0, half 1.0, half 1.0, half 1.0>, float 0.0)
  ret float %r
}

define internal float @w7_swiglu_clamp(float %g, float %u, float %limit) alwaysinline {
  %gc   = call float @llvm.minnum.f32(float %g, float %limit)
  %nlim = fneg float %limit
  %u1   = call float @llvm.maxnum.f32(float %u, float %nlim)
  %uc   = call float @llvm.minnum.f32(float %u1, float %limit)
  %ng   = fneg float %gc
  %ngl2 = fmul float %ng, 0x3FF7154760000000
  %ex   = call float @llvm.exp2.f32(float %ngl2)
  %den  = fadd float 1.0, %ex
  %silu = fdiv float %gc, %den
  %res  = fmul float %silu, %uc
  ret float %res
}

; ============================================================================
; ds41_f32_to_f16_w32 — Fast Vectorized FP32 -> FP16 Activation Shadow (2 us!)
; Grid: ceil((N/4)/256) * 256, workgroup 256 (N must be multiple of 4)
; ============================================================================
define amdgpu_kernel void @ds41_f32_to_f16_w32(
    ptr addrspace(1) noalias readonly %src,
    ptr addrspace(1) noalias %dst,
    i32 %N4) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %gid = call i32 @llvm.amdgcn.workgroup.id.x()
  %g256 = shl i32 %gid, 8
  %idx = add i32 %g256, %tid
  %ok  = icmp ult i32 %idx, %N4
  br i1 %ok, label %work, label %exit
work:
  %i64 = zext i32 %idx to i64
  %ps  = getelementptr inbounds <4 x float>, ptr addrspace(1) %src, i64 %i64
  %pd  = getelementptr inbounds <4 x half>,  ptr addrspace(1) %dst, i64 %i64
  %v   = load <4 x float>, ptr addrspace(1) %ps, align 16
  %h   = fptrunc <4 x float> %v to <4 x half>
  store <4 x half> %h, ptr addrspace(1) %pd, align 8
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_moe_gu_swiglu_iq1m_f16x_w32 — 2x-MLP fdot2 Gate+Up+SwiGLU (x_f16 -> mid_f16!)
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq1m_f16x_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %mid_f16,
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
  %ei64   = zext i32 %ei to i64
  %pg_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %ei64
  %Wg     = load ptr addrspace(1), ptr addrspace(1) %pg_ptr, align 8
  %up_i   = add i64 %ei64, 8
  %pu_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %up_i
  %Wu     = load ptr addrspace(1), ptr addrspace(1) %pu_ptr, align 8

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
  %x_lbase = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x_off64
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
  %px0  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kb64
  %px1  = getelementptr inbounds half, ptr addrspace(1) %px0, i64 256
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
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %sx_x0 = call float @w7_sum_v8h(<8 x half> %xh_x0)
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %sx_x1 = call float @w7_sum_v8h(<8 x half> %xh_x1)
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
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g0, <8 x half> %xh_x0, float 0.0)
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
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u0, <8 x half> %xh_x0, float 0.0)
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
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g1, <8 x half> %xh_x1, float 0.0)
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
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u1, <8 x half> %xh_x1, float 0.0)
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
  %pxt  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kbt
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
  %xraw_xt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_xt   = bitcast <4 x i32> %xraw_xt to <8 x half>
  %sx_xt = call float @w7_sum_v8h(<8 x half> %xh_xt)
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
  %dq_dgt  = call float @w7_fdot2_v8h(<8 x half> %gh_gt, <8 x half> %xh_xt, float 0.0)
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
  %dq_dut  = call float @w7_fdot2_v8h(<8 x half> %gh_ut, <8 x half> %xh_xt, float 0.0)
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
  %res  = call float @w7_swiglu_clamp(float %g0, float %u0, float %limit)
  %resh = fptrunc float %res to half
  %em   = mul i64 %ei64, %M64
  %oidx = add i64 %em, %row64
  %po   = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %oidx
  store half %resh, ptr addrspace(1) %po, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_moe_down_iq1m_f16x_w32 — 2x-MLP fdot2 Fused Down+Reduce (mid_f16 -> y_f32!)
; ============================================================================
define amdgpu_kernel void @ds41_moe_down_iq1m_f16x_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %mid_f16,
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
  %m0   = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %moff
  %x_lbase = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %x_off64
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
  %px0  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kb0
  %px1  = getelementptr inbounds half, ptr addrspace(1) %px0, i64 256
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
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %sx_x0 = call float @w7_sum_v8h(<8 x half> %xh_x0)
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %sx_x1 = call float @w7_sum_v8h(<8 x half> %xh_x1)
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
  %dq_d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_x0, float 0.0)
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
  %dq_d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_x1, float 0.0)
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
  %pxt  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kbt
  %psc0_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 48
  %sclo_bt = load i32, ptr addrspace(1) %psc0_bt, align 4
  %psc4_bt = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 52
  %schi_bt = load i32, ptr addrspace(1) %psc4_bt, align 4
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %lane64
  %qs_bt   = load i8, ptr addrspace(1) %pqs_bt, align 1
  %pqh_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qh_off64
  %qh_bt   = load i8, ptr addrspace(1) %pqh_bt, align 1
  %xraw_xt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_xt   = bitcast <4 x i32> %xraw_xt to <8 x half>
  %sx_xt = call float @w7_sum_v8h(<8 x half> %xh_xt)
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
  %dq_dt  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_xt, float 0.0)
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
; ds41_gemm_gu_swiglu_iq1m_b2_f16x_w32 — Fused B=2 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq1m_b2_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %m0, ptr addrspace(1) noalias %m1,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %limit) #0 {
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %psc0_g = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 48
  %sclo_g = load i32, ptr addrspace(1) %psc0_g, align 4
  %psc4_g = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 52
  %schi_g = load i32, ptr addrspace(1) %psc4_g, align 4
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %lane64
  %qs_g   = load i8, ptr addrspace(1) %pqs_g, align 1
  %pqh_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qh_off64
  %qh_g   = load i8, ptr addrspace(1) %pqh_g, align 1
  %psc0_u = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 48
  %sclo_u = load i32, ptr addrspace(1) %psc0_u, align 4
  %psc4_u = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 52
  %schi_u = load i32, ptr addrspace(1) %psc4_u, align 4
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %lane64
  %qs_u   = load i8, ptr addrspace(1) %pqs_u, align 1
  %pqh_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qh_off64
  %qh_u   = load i8, ptr addrspace(1) %pqh_u, align 1
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %sx_x0 = call float @w7_sum_v8h(<8 x half> %xh_x0)
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %sx_x1 = call float @w7_sum_v8h(<8 x half> %xh_x1)
  %qs32_g = zext i8 %qs_g to i32
  %qh32_g = zext i8 %qh_g to i32
  %qhh_g  = shl i32 %qh32_g, %qh_shift
  %qhm_g  = and i32 %qhh_g, 1792
  %gi_g   = or i32 %qs32_g, %qhm_g
  %gi64_g = zext i32 %gi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %gh_g   = bitcast <4 x i32> %graw_g to <8 x half>
  %s0_g   = trunc i32 %sclo_g to i16
  %s1r_g  = lshr i32 %sclo_g, 16
  %s1_g   = trunc i32 %s1r_g to i16
  %s2_g   = trunc i32 %schi_g to i16
  %s3r_g  = lshr i32 %schi_g, 16
  %s3_g   = trunc i32 %s3r_g to i16
  %u0_g   = lshr i16 %s0_g, 12
  %u1a_g  = lshr i16 %s1_g, 8
  %u1_g   = and i16 %u1a_g, 240
  %u2a_g  = lshr i16 %s2_g, 4
  %u2_g   = and i16 %u2a_g, 3840
  %u3_g   = and i16 %s3_g, 61440
  %t01_g  = or i16 %u0_g, %u1_g
  %t23_g  = or i16 %u2_g, %u3_g
  %dfi_g  = or i16 %t01_g, %t23_g
  %dfh_g  = bitcast i16 %dfi_g to half
  %df_g   = fpext half %dfh_g to float
  %scw_g  = select i1 %use_hi, i32 %schi_g, i32 %sclo_g
  %scv_g  = lshr i32 %scw_g, %sc_wsh
  %scr_g  = lshr i32 %scv_g, %sc_sh
  %sc3_g  = and i32 %scr_g, 7
  %sc2_g  = shl i32 %sc3_g, 1
  %sco_g  = or i32 %sc2_g, 1
  %scf_g  = uitofp i32 %sco_g to float
  %sc_g   = fmul float %df_g, %scf_g
  %db_g   = and i32 %qh32_g, %d_mask
  %dn_g   = icmp ne i32 %db_g, 0
  %del_g  = select i1 %dn_g, float -1.250000e-01, float 1.250000e-01
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x0, float 0.0)
  %dot_dg0 = call float @llvm.fma.f32(float %del_g, float %sx_x0, float %dq_dg0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg0, float %ag0)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x1, float 0.0)
  %dot_dg1 = call float @llvm.fma.f32(float %del_g, float %sx_x1, float %dq_dg1)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg1, float %ag1)
  %qs32_u = zext i8 %qs_u to i32
  %qh32_u = zext i8 %qh_u to i32
  %qhh_u  = shl i32 %qh32_u, %qh_shift
  %qhm_u  = and i32 %qhh_u, 1792
  %gi_u   = or i32 %qs32_u, %qhm_u
  %gi64_u = zext i32 %gi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %gh_u   = bitcast <4 x i32> %graw_u to <8 x half>
  %s0_u   = trunc i32 %sclo_u to i16
  %s1r_u  = lshr i32 %sclo_u, 16
  %s1_u   = trunc i32 %s1r_u to i16
  %s2_u   = trunc i32 %schi_u to i16
  %s3r_u  = lshr i32 %schi_u, 16
  %s3_u   = trunc i32 %s3r_u to i16
  %u0_u   = lshr i16 %s0_u, 12
  %u1a_u  = lshr i16 %s1_u, 8
  %u1_u   = and i16 %u1a_u, 240
  %u2a_u  = lshr i16 %s2_u, 4
  %u2_u   = and i16 %u2a_u, 3840
  %u3_u   = and i16 %s3_u, 61440
  %t01_u  = or i16 %u0_u, %u1_u
  %t23_u  = or i16 %u2_u, %u3_u
  %dfi_u  = or i16 %t01_u, %t23_u
  %dfh_u  = bitcast i16 %dfi_u to half
  %df_u   = fpext half %dfh_u to float
  %scw_u  = select i1 %use_hi, i32 %schi_u, i32 %sclo_u
  %scv_u  = lshr i32 %scw_u, %sc_wsh
  %scr_u  = lshr i32 %scv_u, %sc_sh
  %sc3_u  = and i32 %scr_u, 7
  %sc2_u  = shl i32 %sc3_u, 1
  %sco_u  = or i32 %sc2_u, 1
  %scf_u  = uitofp i32 %sco_u to float
  %sc_u   = fmul float %df_u, %scf_u
  %db_u   = and i32 %qh32_u, %d_mask
  %dn_u   = icmp ne i32 %db_u, 0
  %del_u  = select i1 %dn_u, float -1.250000e-01, float 1.250000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x0, float 0.0)
  %dot_du0 = call float @llvm.fma.f32(float %del_u, float %sx_x0, float %dq_du0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dot_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x1, float 0.0)
  %dot_du1 = call float @llvm.fma.f32(float %del_u, float %sx_x1, float %dq_du1)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dot_du1, float %au1)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %row64
  store half %rh0, ptr addrspace(1) %pm0, align 2
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %m1, i64 %row64
  store half %rh1, ptr addrspace(1) %pm1, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_gu_swiglu_iq1m_b3_f16x_w32 — Fused B=3 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq1m_b3_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1, ptr addrspace(1) noalias readonly %x2,
    ptr addrspace(1) noalias %m0, ptr addrspace(1) noalias %m1, ptr addrspace(1) noalias %m2,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %limit) #0 {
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds half, ptr addrspace(1) %x2, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %px2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb64
  %psc0_g = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 48
  %sclo_g = load i32, ptr addrspace(1) %psc0_g, align 4
  %psc4_g = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 52
  %schi_g = load i32, ptr addrspace(1) %psc4_g, align 4
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %lane64
  %qs_g   = load i8, ptr addrspace(1) %pqs_g, align 1
  %pqh_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qh_off64
  %qh_g   = load i8, ptr addrspace(1) %pqh_g, align 1
  %psc0_u = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 48
  %sclo_u = load i32, ptr addrspace(1) %psc0_u, align 4
  %psc4_u = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 52
  %schi_u = load i32, ptr addrspace(1) %psc4_u, align 4
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %lane64
  %qs_u   = load i8, ptr addrspace(1) %pqs_u, align 1
  %pqh_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qh_off64
  %qh_u   = load i8, ptr addrspace(1) %pqh_u, align 1
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %sx_x0 = call float @w7_sum_v8h(<8 x half> %xh_x0)
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %sx_x1 = call float @w7_sum_v8h(<8 x half> %xh_x1)
  %xraw_x2 = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xh_x2   = bitcast <4 x i32> %xraw_x2 to <8 x half>
  %sx_x2 = call float @w7_sum_v8h(<8 x half> %xh_x2)
  %qs32_g = zext i8 %qs_g to i32
  %qh32_g = zext i8 %qh_g to i32
  %qhh_g  = shl i32 %qh32_g, %qh_shift
  %qhm_g  = and i32 %qhh_g, 1792
  %gi_g   = or i32 %qs32_g, %qhm_g
  %gi64_g = zext i32 %gi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %gh_g   = bitcast <4 x i32> %graw_g to <8 x half>
  %s0_g   = trunc i32 %sclo_g to i16
  %s1r_g  = lshr i32 %sclo_g, 16
  %s1_g   = trunc i32 %s1r_g to i16
  %s2_g   = trunc i32 %schi_g to i16
  %s3r_g  = lshr i32 %schi_g, 16
  %s3_g   = trunc i32 %s3r_g to i16
  %u0_g   = lshr i16 %s0_g, 12
  %u1a_g  = lshr i16 %s1_g, 8
  %u1_g   = and i16 %u1a_g, 240
  %u2a_g  = lshr i16 %s2_g, 4
  %u2_g   = and i16 %u2a_g, 3840
  %u3_g   = and i16 %s3_g, 61440
  %t01_g  = or i16 %u0_g, %u1_g
  %t23_g  = or i16 %u2_g, %u3_g
  %dfi_g  = or i16 %t01_g, %t23_g
  %dfh_g  = bitcast i16 %dfi_g to half
  %df_g   = fpext half %dfh_g to float
  %scw_g  = select i1 %use_hi, i32 %schi_g, i32 %sclo_g
  %scv_g  = lshr i32 %scw_g, %sc_wsh
  %scr_g  = lshr i32 %scv_g, %sc_sh
  %sc3_g  = and i32 %scr_g, 7
  %sc2_g  = shl i32 %sc3_g, 1
  %sco_g  = or i32 %sc2_g, 1
  %scf_g  = uitofp i32 %sco_g to float
  %sc_g   = fmul float %df_g, %scf_g
  %db_g   = and i32 %qh32_g, %d_mask
  %dn_g   = icmp ne i32 %db_g, 0
  %del_g  = select i1 %dn_g, float -1.250000e-01, float 1.250000e-01
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x0, float 0.0)
  %dot_dg0 = call float @llvm.fma.f32(float %del_g, float %sx_x0, float %dq_dg0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg0, float %ag0)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x1, float 0.0)
  %dot_dg1 = call float @llvm.fma.f32(float %del_g, float %sx_x1, float %dq_dg1)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg1, float %ag1)
  %dq_dg2  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x2, float 0.0)
  %dot_dg2 = call float @llvm.fma.f32(float %del_g, float %sx_x2, float %dq_dg2)
  %ag2_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg2, float %ag2)
  %qs32_u = zext i8 %qs_u to i32
  %qh32_u = zext i8 %qh_u to i32
  %qhh_u  = shl i32 %qh32_u, %qh_shift
  %qhm_u  = and i32 %qhh_u, 1792
  %gi_u   = or i32 %qs32_u, %qhm_u
  %gi64_u = zext i32 %gi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %gh_u   = bitcast <4 x i32> %graw_u to <8 x half>
  %s0_u   = trunc i32 %sclo_u to i16
  %s1r_u  = lshr i32 %sclo_u, 16
  %s1_u   = trunc i32 %s1r_u to i16
  %s2_u   = trunc i32 %schi_u to i16
  %s3r_u  = lshr i32 %schi_u, 16
  %s3_u   = trunc i32 %s3r_u to i16
  %u0_u   = lshr i16 %s0_u, 12
  %u1a_u  = lshr i16 %s1_u, 8
  %u1_u   = and i16 %u1a_u, 240
  %u2a_u  = lshr i16 %s2_u, 4
  %u2_u   = and i16 %u2a_u, 3840
  %u3_u   = and i16 %s3_u, 61440
  %t01_u  = or i16 %u0_u, %u1_u
  %t23_u  = or i16 %u2_u, %u3_u
  %dfi_u  = or i16 %t01_u, %t23_u
  %dfh_u  = bitcast i16 %dfi_u to half
  %df_u   = fpext half %dfh_u to float
  %scw_u  = select i1 %use_hi, i32 %schi_u, i32 %sclo_u
  %scv_u  = lshr i32 %scw_u, %sc_wsh
  %scr_u  = lshr i32 %scv_u, %sc_sh
  %sc3_u  = and i32 %scr_u, 7
  %sc2_u  = shl i32 %sc3_u, 1
  %sco_u  = or i32 %sc2_u, 1
  %scf_u  = uitofp i32 %sco_u to float
  %sc_u   = fmul float %df_u, %scf_u
  %db_u   = and i32 %qh32_u, %d_mask
  %dn_u   = icmp ne i32 %db_u, 0
  %del_u  = select i1 %dn_u, float -1.250000e-01, float 1.250000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x0, float 0.0)
  %dot_du0 = call float @llvm.fma.f32(float %del_u, float %sx_x0, float %dq_du0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dot_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x1, float 0.0)
  %dot_du1 = call float @llvm.fma.f32(float %del_u, float %sx_x1, float %dq_du1)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dot_du1, float %au1)
  %dq_du2  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x2, float 0.0)
  %dot_du2 = call float @llvm.fma.f32(float %del_u, float %sx_x2, float %dq_du2)
  %au2_n = call float @llvm.fma.f32(float %sc_u, float %dot_du2, float %au2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %row64
  store half %rh0, ptr addrspace(1) %pm0, align 2
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %m1, i64 %row64
  store half %rh1, ptr addrspace(1) %pm1, align 2
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %rh2 = fptrunc float %r2 to half
  %pm2 = getelementptr inbounds half, ptr addrspace(1) %m2, i64 %row64
  store half %rh2, ptr addrspace(1) %pm2, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_gu_swiglu_iq1m_b5_f16x_w32 — Fused Masked B=1..5 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq1m_b5_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %mid_f16,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %mask, float %limit) #0 {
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
  %cb0_0 = and i32 %mask, 1
  %cb0   = icmp ne i32 %cb0_0, 0
  %xo0   = mul i64 0, %K64
  %xr0   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x_f16
  %xb0   = getelementptr inbounds half, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x_f16
  %xb1   = getelementptr inbounds half, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x_f16
  %xb2   = getelementptr inbounds half, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x_f16
  %xb3   = getelementptr inbounds half, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x_f16
  %xb4   = getelementptr inbounds half, ptr addrspace(1) %xs4, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %ag3 = phi float [ 0.0, %prep ], [ %ag3_n, %loop ]
  %au3 = phi float [ 0.0, %prep ], [ %au3_n, %loop ]
  %ag4 = phi float [ 0.0, %prep ], [ %ag4_n, %loop ]
  %au4 = phi float [ 0.0, %prep ], [ %au4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 56
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %px2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb64
  %px3 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kb64
  %px4 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kb64
  %psc0_g = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 48
  %sclo_g = load i32, ptr addrspace(1) %psc0_g, align 4
  %psc4_g = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 52
  %schi_g = load i32, ptr addrspace(1) %psc4_g, align 4
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %lane64
  %qs_g   = load i8, ptr addrspace(1) %pqs_g, align 1
  %pqh_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qh_off64
  %qh_g   = load i8, ptr addrspace(1) %pqh_g, align 1
  %psc0_u = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 48
  %sclo_u = load i32, ptr addrspace(1) %psc0_u, align 4
  %psc4_u = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 52
  %schi_u = load i32, ptr addrspace(1) %psc4_u, align 4
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %lane64
  %qs_u   = load i8, ptr addrspace(1) %pqs_u, align 1
  %pqh_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qh_off64
  %qh_u   = load i8, ptr addrspace(1) %pqh_u, align 1
  %qs32_g = zext i8 %qs_g to i32
  %qh32_g = zext i8 %qh_g to i32
  %qhh_g  = shl i32 %qh32_g, %qh_shift
  %qhm_g  = and i32 %qhh_g, 1792
  %gi_g   = or i32 %qs32_g, %qhm_g
  %gi64_g = zext i32 %gi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %gh_g   = bitcast <4 x i32> %graw_g to <8 x half>
  %s0_g   = trunc i32 %sclo_g to i16
  %s1r_g  = lshr i32 %sclo_g, 16
  %s1_g   = trunc i32 %s1r_g to i16
  %s2_g   = trunc i32 %schi_g to i16
  %s3r_g  = lshr i32 %schi_g, 16
  %s3_g   = trunc i32 %s3r_g to i16
  %u0_g   = lshr i16 %s0_g, 12
  %u1a_g  = lshr i16 %s1_g, 8
  %u1_g   = and i16 %u1a_g, 240
  %u2a_g  = lshr i16 %s2_g, 4
  %u2_g   = and i16 %u2a_g, 3840
  %u3_g   = and i16 %s3_g, 61440
  %t01_g  = or i16 %u0_g, %u1_g
  %t23_g  = or i16 %u2_g, %u3_g
  %dfi_g  = or i16 %t01_g, %t23_g
  %dfh_g  = bitcast i16 %dfi_g to half
  %df_g   = fpext half %dfh_g to float
  %scw_g  = select i1 %use_hi, i32 %schi_g, i32 %sclo_g
  %scv_g  = lshr i32 %scw_g, %sc_wsh
  %scr_g  = lshr i32 %scv_g, %sc_sh
  %sc3_g  = and i32 %scr_g, 7
  %sc2_g  = shl i32 %sc3_g, 1
  %sco_g  = or i32 %sc2_g, 1
  %scf_g  = uitofp i32 %sco_g to float
  %sc_g   = fmul float %df_g, %scf_g
  %db_g   = and i32 %qh32_g, %d_mask
  %dn_g   = icmp ne i32 %db_g, 0
  %del_g  = select i1 %dn_g, float -1.250000e-01, float 1.250000e-01
  %xraw_xg0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_xg0   = bitcast <4 x i32> %xraw_xg0 to <8 x half>
  %sx_xg0 = call float @w7_sum_v8h(<8 x half> %xh_xg0)
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg0, float 0.0)
  %dot_dg0 = call float @llvm.fma.f32(float %del_g, float %sx_xg0, float %dq_dg0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg0, float %ag0)
  %xraw_xg1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_xg1   = bitcast <4 x i32> %xraw_xg1 to <8 x half>
  %sx_xg1 = call float @w7_sum_v8h(<8 x half> %xh_xg1)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg1, float 0.0)
  %dot_dg1 = call float @llvm.fma.f32(float %del_g, float %sx_xg1, float %dq_dg1)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg1, float %ag1)
  %xraw_xg2 = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xh_xg2   = bitcast <4 x i32> %xraw_xg2 to <8 x half>
  %sx_xg2 = call float @w7_sum_v8h(<8 x half> %xh_xg2)
  %dq_dg2  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg2, float 0.0)
  %dot_dg2 = call float @llvm.fma.f32(float %del_g, float %sx_xg2, float %dq_dg2)
  %ag2_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg2, float %ag2)
  %xraw_xg3 = load <4 x i32>, ptr addrspace(1) %px3, align 16
  %xh_xg3   = bitcast <4 x i32> %xraw_xg3 to <8 x half>
  %sx_xg3 = call float @w7_sum_v8h(<8 x half> %xh_xg3)
  %dq_dg3  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg3, float 0.0)
  %dot_dg3 = call float @llvm.fma.f32(float %del_g, float %sx_xg3, float %dq_dg3)
  %ag3_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg3, float %ag3)
  %xraw_xg4 = load <4 x i32>, ptr addrspace(1) %px4, align 16
  %xh_xg4   = bitcast <4 x i32> %xraw_xg4 to <8 x half>
  %sx_xg4 = call float @w7_sum_v8h(<8 x half> %xh_xg4)
  %dq_dg4  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg4, float 0.0)
  %dot_dg4 = call float @llvm.fma.f32(float %del_g, float %sx_xg4, float %dq_dg4)
  %ag4_n = call float @llvm.fma.f32(float %sc_g, float %dot_dg4, float %ag4)
  %qs32_u = zext i8 %qs_u to i32
  %qh32_u = zext i8 %qh_u to i32
  %qhh_u  = shl i32 %qh32_u, %qh_shift
  %qhm_u  = and i32 %qhh_u, 1792
  %gi_u   = or i32 %qs32_u, %qhm_u
  %gi64_u = zext i32 %gi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq1_f16, i64 %gi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %gh_u   = bitcast <4 x i32> %graw_u to <8 x half>
  %s0_u   = trunc i32 %sclo_u to i16
  %s1r_u  = lshr i32 %sclo_u, 16
  %s1_u   = trunc i32 %s1r_u to i16
  %s2_u   = trunc i32 %schi_u to i16
  %s3r_u  = lshr i32 %schi_u, 16
  %s3_u   = trunc i32 %s3r_u to i16
  %u0_u   = lshr i16 %s0_u, 12
  %u1a_u  = lshr i16 %s1_u, 8
  %u1_u   = and i16 %u1a_u, 240
  %u2a_u  = lshr i16 %s2_u, 4
  %u2_u   = and i16 %u2a_u, 3840
  %u3_u   = and i16 %s3_u, 61440
  %t01_u  = or i16 %u0_u, %u1_u
  %t23_u  = or i16 %u2_u, %u3_u
  %dfi_u  = or i16 %t01_u, %t23_u
  %dfh_u  = bitcast i16 %dfi_u to half
  %df_u   = fpext half %dfh_u to float
  %scw_u  = select i1 %use_hi, i32 %schi_u, i32 %sclo_u
  %scv_u  = lshr i32 %scw_u, %sc_wsh
  %scr_u  = lshr i32 %scv_u, %sc_sh
  %sc3_u  = and i32 %scr_u, 7
  %sc2_u  = shl i32 %sc3_u, 1
  %sco_u  = or i32 %sc2_u, 1
  %scf_u  = uitofp i32 %sco_u to float
  %sc_u   = fmul float %df_u, %scf_u
  %db_u   = and i32 %qh32_u, %d_mask
  %dn_u   = icmp ne i32 %db_u, 0
  %del_u  = select i1 %dn_u, float -1.250000e-01, float 1.250000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg0, float 0.0)
  %dot_du0 = call float @llvm.fma.f32(float %del_u, float %sx_xg0, float %dq_du0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dot_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg1, float 0.0)
  %dot_du1 = call float @llvm.fma.f32(float %del_u, float %sx_xg1, float %dq_du1)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dot_du1, float %au1)
  %dq_du2  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg2, float 0.0)
  %dot_du2 = call float @llvm.fma.f32(float %del_u, float %sx_xg2, float %dq_du2)
  %au2_n = call float @llvm.fma.f32(float %sc_u, float %dot_du2, float %au2)
  %dq_du3  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg3, float 0.0)
  %dot_du3 = call float @llvm.fma.f32(float %del_u, float %sx_xg3, float %dq_du3)
  %au3_n = call float @llvm.fma.f32(float %sc_u, float %dot_du3, float %au3)
  %dq_du4  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg4, float 0.0)
  %dot_du4 = call float @llvm.fma.f32(float %del_u, float %sx_xg4, float %dq_du4)
  %au4_n = call float @llvm.fma.f32(float %sc_u, float %dot_du4, float %au4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %sg3 = call float @w4_wave32_sum(float %ag3_n)
  %su3 = call float @w4_wave32_sum(float %au3_n)
  %sg4 = call float @w4_wave32_sum(float %ag4_n)
  %su4 = call float @w4_wave32_sum(float %au4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %sb0, label %sn0
sb0:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %mo0 = mul i64 0, %M64
  %mi0 = add i64 %mo0, %row64
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi0
  store half %rh0, ptr addrspace(1) %pm0, align 2
  br label %sn0
sn0:
  br i1 %cb1, label %sb1, label %sn1
sb1:
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %mo1 = mul i64 1, %M64
  %mi1 = add i64 %mo1, %row64
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi1
  store half %rh1, ptr addrspace(1) %pm1, align 2
  br label %sn1
sn1:
  br i1 %cb2, label %sb2, label %sn2
sb2:
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %rh2 = fptrunc float %r2 to half
  %mo2 = mul i64 2, %M64
  %mi2 = add i64 %mo2, %row64
  %pm2 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi2
  store half %rh2, ptr addrspace(1) %pm2, align 2
  br label %sn2
sn2:
  br i1 %cb3, label %sb3, label %sn3
sb3:
  %r3  = call float @w7_swiglu_clamp(float %sg3, float %su3, float %limit)
  %rh3 = fptrunc float %r3 to half
  %mo3 = mul i64 3, %M64
  %mi3 = add i64 %mo3, %row64
  %pm3 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi3
  store half %rh3, ptr addrspace(1) %pm3, align 2
  br label %sn3
sn3:
  br i1 %cb4, label %sb4, label %sn4
sb4:
  %r4  = call float @w7_swiglu_clamp(float %sg4, float %su4, float %limit)
  %rh4 = fptrunc float %r4 to half
  %mo4 = mul i64 4, %M64
  %mi4 = add i64 %mo4, %row64
  %pm4 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi4
  store half %rh4, ptr addrspace(1) %pm4, align 2
  br label %sn4
sn4:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq1m_b2_f16x_w32 — 2x-MLP fdot2 Direct B=2 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b2_f16x_w32(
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %sx_b0x0 = call float @w7_sum_v8h(<8 x half> %xh_b0x0)
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %dot_b0d0 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x0, float %dq_b0d0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %sx_b0x1 = call float @w7_sum_v8h(<8 x half> %xh_b0x1)
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %sx_b1x0 = call float @w7_sum_v8h(<8 x half> %xh_b1x0)
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %dot_b1d0 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x0, float %dq_b1d0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %sx_b1x1 = call float @w7_sum_v8h(<8 x half> %xh_b1x1)
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %sx_btx0 = call float @w7_sum_v8h(<8 x half> %xh_btx0)
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %dot_btd0 = call float @llvm.fma.f32(float %del_bt, float %sx_btx0, float %dq_btd0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %sx_btx1 = call float @w7_sum_v8h(<8 x half> %xh_btx1)
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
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
; ds41_gemm_iq1m_b3_f16x_w32 — 2x-MLP fdot2 Direct B=3 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b3_f16x_w32(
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds half, ptr addrspace(1) %x2, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %sx_b0x0 = call float @w7_sum_v8h(<8 x half> %xh_b0x0)
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %dot_b0d0 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x0, float %dq_b0d0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %sx_b0x1 = call float @w7_sum_v8h(<8 x half> %xh_b0x1)
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
  %dot_b0d1 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x1, float %dq_b0d1)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d1, float %a1)
  %xraw_b0x2 = load <4 x i32>, ptr addrspace(1) %px2_0, align 16
  %xh_b0x2   = bitcast <4 x i32> %xraw_b0x2 to <8 x half>
  %sx_b0x2 = call float @w7_sum_v8h(<8 x half> %xh_b0x2)
  %dq_b0d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x2, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %sx_b1x0 = call float @w7_sum_v8h(<8 x half> %xh_b1x0)
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %dot_b1d0 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x0, float %dq_b1d0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %sx_b1x1 = call float @w7_sum_v8h(<8 x half> %xh_b1x1)
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
  %dot_b1d1 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x1, float %dq_b1d1)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d1, float %a1_0)
  %xraw_b1x2 = load <4 x i32>, ptr addrspace(1) %px2_1, align 16
  %xh_b1x2   = bitcast <4 x i32> %xraw_b1x2 to <8 x half>
  %sx_b1x2 = call float @w7_sum_v8h(<8 x half> %xh_b1x2)
  %dq_b1d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x2, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %sx_btx0 = call float @w7_sum_v8h(<8 x half> %xh_btx0)
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %dot_btd0 = call float @llvm.fma.f32(float %del_bt, float %sx_btx0, float %dq_btd0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %sx_btx1 = call float @w7_sum_v8h(<8 x half> %xh_btx1)
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
  %dot_btd1 = call float @llvm.fma.f32(float %del_bt, float %sx_btx1, float %dq_btd1)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd1, float %at1)
  %xraw_btx2 = load <4 x i32>, ptr addrspace(1) %pxt2, align 16
  %xh_btx2   = bitcast <4 x i32> %xraw_btx2 to <8 x half>
  %sx_btx2 = call float @w7_sum_v8h(<8 x half> %xh_btx2)
  %dq_btd2  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx2, float 0.0)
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
; ds41_gemm_iq1m_b5_f16x_w32 — 2x-MLP fdot2 Masked B=1..5 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_b5_f16x_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_f16,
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
  %xr0   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x_f16
  %xb0   = getelementptr inbounds half, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x_f16
  %xb1   = getelementptr inbounds half, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x_f16
  %xb2   = getelementptr inbounds half, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x_f16
  %xb3   = getelementptr inbounds half, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x_f16
  %xb4   = getelementptr inbounds half, ptr addrspace(1) %xs4, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_0, i64 256
  %px3_0 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kb0
  %px3_1 = getelementptr inbounds half, ptr addrspace(1) %px3_0, i64 256
  %px4_0 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kb0
  %px4_1 = getelementptr inbounds half, ptr addrspace(1) %px4_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %sx_b0x0 = call float @w7_sum_v8h(<8 x half> %xh_b0x0)
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %dot_b0d0 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x0, float %dq_b0d0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %sx_b0x1 = call float @w7_sum_v8h(<8 x half> %xh_b0x1)
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
  %dot_b0d1 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x1, float %dq_b0d1)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d1, float %a1)
  %xraw_b0x2 = load <4 x i32>, ptr addrspace(1) %px2_0, align 16
  %xh_b0x2   = bitcast <4 x i32> %xraw_b0x2 to <8 x half>
  %sx_b0x2 = call float @w7_sum_v8h(<8 x half> %xh_b0x2)
  %dq_b0d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x2, float 0.0)
  %dot_b0d2 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x2, float %dq_b0d2)
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d2, float %a2)
  %xraw_b0x3 = load <4 x i32>, ptr addrspace(1) %px3_0, align 16
  %xh_b0x3   = bitcast <4 x i32> %xraw_b0x3 to <8 x half>
  %sx_b0x3 = call float @w7_sum_v8h(<8 x half> %xh_b0x3)
  %dq_b0d3  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x3, float 0.0)
  %dot_b0d3 = call float @llvm.fma.f32(float %del_b0, float %sx_b0x3, float %dq_b0d3)
  %a3_0 = call float @llvm.fma.f32(float %sc_b0, float %dot_b0d3, float %a3)
  %xraw_b0x4 = load <4 x i32>, ptr addrspace(1) %px4_0, align 16
  %xh_b0x4   = bitcast <4 x i32> %xraw_b0x4 to <8 x half>
  %sx_b0x4 = call float @w7_sum_v8h(<8 x half> %xh_b0x4)
  %dq_b0d4  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x4, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %sx_b1x0 = call float @w7_sum_v8h(<8 x half> %xh_b1x0)
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %dot_b1d0 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x0, float %dq_b1d0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %sx_b1x1 = call float @w7_sum_v8h(<8 x half> %xh_b1x1)
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
  %dot_b1d1 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x1, float %dq_b1d1)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d1, float %a1_0)
  %xraw_b1x2 = load <4 x i32>, ptr addrspace(1) %px2_1, align 16
  %xh_b1x2   = bitcast <4 x i32> %xraw_b1x2 to <8 x half>
  %sx_b1x2 = call float @w7_sum_v8h(<8 x half> %xh_b1x2)
  %dq_b1d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x2, float 0.0)
  %dot_b1d2 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x2, float %dq_b1d2)
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d2, float %a2_0)
  %xraw_b1x3 = load <4 x i32>, ptr addrspace(1) %px3_1, align 16
  %xh_b1x3   = bitcast <4 x i32> %xraw_b1x3 to <8 x half>
  %sx_b1x3 = call float @w7_sum_v8h(<8 x half> %xh_b1x3)
  %dq_b1d3  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x3, float 0.0)
  %dot_b1d3 = call float @llvm.fma.f32(float %del_b1, float %sx_b1x3, float %dq_b1d3)
  %a3_1 = call float @llvm.fma.f32(float %sc_b1, float %dot_b1d3, float %a3_0)
  %xraw_b1x4 = load <4 x i32>, ptr addrspace(1) %px4_1, align 16
  %xh_b1x4   = bitcast <4 x i32> %xraw_b1x4 to <8 x half>
  %sx_b1x4 = call float @w7_sum_v8h(<8 x half> %xh_b1x4)
  %dq_b1d4  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x4, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kbt
  %pxt3 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kbt
  %pxt4 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %sx_btx0 = call float @w7_sum_v8h(<8 x half> %xh_btx0)
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %dot_btd0 = call float @llvm.fma.f32(float %del_bt, float %sx_btx0, float %dq_btd0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %sx_btx1 = call float @w7_sum_v8h(<8 x half> %xh_btx1)
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
  %dot_btd1 = call float @llvm.fma.f32(float %del_bt, float %sx_btx1, float %dq_btd1)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd1, float %at1)
  %xraw_btx2 = load <4 x i32>, ptr addrspace(1) %pxt2, align 16
  %xh_btx2   = bitcast <4 x i32> %xraw_btx2 to <8 x half>
  %sx_btx2 = call float @w7_sum_v8h(<8 x half> %xh_btx2)
  %dq_btd2  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx2, float 0.0)
  %dot_btd2 = call float @llvm.fma.f32(float %del_bt, float %sx_btx2, float %dq_btd2)
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd2, float %at2)
  %xraw_btx3 = load <4 x i32>, ptr addrspace(1) %pxt3, align 16
  %xh_btx3   = bitcast <4 x i32> %xraw_btx3 to <8 x half>
  %sx_btx3 = call float @w7_sum_v8h(<8 x half> %xh_btx3)
  %dq_btd3  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx3, float 0.0)
  %dot_btd3 = call float @llvm.fma.f32(float %del_bt, float %sx_btx3, float %dq_btd3)
  %af3 = call float @llvm.fma.f32(float %sc_bt, float %dot_btd3, float %at3)
  %xraw_btx4 = load <4 x i32>, ptr addrspace(1) %pxt4, align 16
  %xh_btx4   = bitcast <4 x i32> %xraw_btx4 to <8 x half>
  %sx_btx4 = call float @w7_sum_v8h(<8 x half> %xh_btx4)
  %dq_btd4  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx4, float 0.0)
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
; ds41_gemm_iq1m_wmma16_idx_w32 — Zero-LDS FP16-WMMA IQ1M B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq1m_wmma16_idx_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    ptr addrspace(1) noalias readonly %tok_idx,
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
  %bcl64   = zext i32 %b_cl to i64
  %ptidx   = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %bcl64
  %tidx32  = load i32, ptr addrspace(1) %ptidx, align 4
  %b64     = zext i32 %tidx32 to i64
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
; ds41_moe_gu_swiglu_iq2xxs_f16x_w32 — 2x-MLP fdot2 Gate+Up+SwiGLU (x_f16 -> mid_f16!)
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xxs_f16x_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %mid_f16,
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
  %ei64   = zext i32 %ei to i64
  %pg_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %ei64
  %Wg     = load ptr addrspace(1), ptr addrspace(1) %pg_ptr, align 8
  %up_i   = add i64 %ei64, 8
  %pu_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %up_i
  %Wu     = load ptr addrspace(1), ptr addrspace(1) %pu_ptr, align 8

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
  %x_lbase = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x_off64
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
  %px0  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kb64
  %px1  = getelementptr inbounds half, ptr addrspace(1) %px0, i64 256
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
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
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
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g0, <8 x half> %xh_x0, float 0.0)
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
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u0, <8 x half> %xh_x0, float 0.0)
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
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g1, <8 x half> %xh_x1, float 0.0)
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
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u1, <8 x half> %xh_x1, float 0.0)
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
  %pxt  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kbt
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
  %xraw_xt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_xt   = bitcast <4 x i32> %xraw_xt to <8 x half>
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
  %dq_dgt  = call float @w7_fdot2_v8h(<8 x half> %gh_gt, <8 x half> %xh_xt, float 0.0)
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
  %dq_dut  = call float @w7_fdot2_v8h(<8 x half> %gh_ut, <8 x half> %xh_xt, float 0.0)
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
  %res  = call float @w7_swiglu_clamp(float %g0, float %u0, float %limit)
  %resh = fptrunc float %res to half
  %em   = mul i64 %ei64, %M64
  %oidx = add i64 %em, %row64
  %po   = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %oidx
  store half %resh, ptr addrspace(1) %po, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_moe_down_iq2xxs_f16x_w32 — 2x-MLP fdot2 Fused Down+Reduce (mid_f16 -> y_f32!)
; ============================================================================
define amdgpu_kernel void @ds41_moe_down_iq2xxs_f16x_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %mid_f16,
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
  %m0   = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %moff
  %x_lbase = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %x_off64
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
  %px0  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kb0
  %px1  = getelementptr inbounds half, ptr addrspace(1) %px0, i64 256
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
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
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
  %dq_d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_x0, float 0.0)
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
  %dq_d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_x1, float 0.0)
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
  %pxt  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q32_bt  = load i32, ptr addrspace(1) %pqs_bt, align 2
  %psg_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sg_bo64
  %s32_bt  = load i32, ptr addrspace(1) %psg_bt, align 2
  %xraw_xt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_xt   = bitcast <4 x i32> %xraw_xt to <8 x half>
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
  %dq_dt  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_xt, float 0.0)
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
; ds41_gemm_gu_swiglu_iq2xxs_b2_f16x_w32 — Fused B=2 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq2xxs_b2_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %m0, ptr addrspace(1) noalias %m1,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %limit) #0 {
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %bg)
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qs_bo64
  %q32_g  = load i32, ptr addrspace(1) %pqs_g, align 2
  %psg_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %sg_bo64
  %s32_g  = load i32, ptr addrspace(1) %psg_g, align 2
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %bu)
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qs_bo64
  %q32_u  = load i32, ptr addrspace(1) %pqs_u, align 2
  %psg_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %sg_bo64
  %s32_u  = load i32, ptr addrspace(1) %psg_u, align 2
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %qsh_g  = lshr i32 %q32_g, %g_sh
  %qi_g   = and i32 %qsh_g, 255
  %qi64_g = zext i32 %qi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %sir_g  = lshr i32 %s32_g, %sig_sh
  %si_g   = and i32 %sir_g, 127
  %si64_g = zext i32 %si_g to i64
  %ps_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g
  %sm_g   = load <4 x i32>, ptr addrspace(1) %ps_g, align 16
  %gs_g   = xor <4 x i32> %graw_g, %sm_g
  %gh_g   = bitcast <4 x i32> %gs_g to <8 x half>
  %scr_g  = lshr i32 %s32_g, 28
  %scf_g  = uitofp i32 %scr_g to float
  %sch_g  = fadd float %scf_g, 5.000000e-01
  %dba_g  = fmul float %d_g, %sch_g
  %sc_g   = fmul float %dba_g, 2.500000e-01
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x0, float 0.0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg0, float %ag0)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x1, float 0.0)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg1, float %ag1)
  %qsh_u  = lshr i32 %q32_u, %g_sh
  %qi_u   = and i32 %qsh_u, 255
  %qi64_u = zext i32 %qi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %sir_u  = lshr i32 %s32_u, %sig_sh
  %si_u   = and i32 %sir_u, 127
  %si64_u = zext i32 %si_u to i64
  %ps_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u
  %sm_u   = load <4 x i32>, ptr addrspace(1) %ps_u, align 16
  %gs_u   = xor <4 x i32> %graw_u, %sm_u
  %gh_u   = bitcast <4 x i32> %gs_u to <8 x half>
  %scr_u  = lshr i32 %s32_u, 28
  %scf_u  = uitofp i32 %scr_u to float
  %sch_u  = fadd float %scf_u, 5.000000e-01
  %dba_u  = fmul float %d_u, %sch_u
  %sc_u   = fmul float %dba_u, 2.500000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x0, float 0.0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dq_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x1, float 0.0)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dq_du1, float %au1)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %row64
  store half %rh0, ptr addrspace(1) %pm0, align 2
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %m1, i64 %row64
  store half %rh1, ptr addrspace(1) %pm1, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_gu_swiglu_iq2xxs_b3_f16x_w32 — Fused B=3 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq2xxs_b3_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1, ptr addrspace(1) noalias readonly %x2,
    ptr addrspace(1) noalias %m0, ptr addrspace(1) noalias %m1, ptr addrspace(1) noalias %m2,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %limit) #0 {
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds half, ptr addrspace(1) %x2, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %px2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb64
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %bg)
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qs_bo64
  %q32_g  = load i32, ptr addrspace(1) %pqs_g, align 2
  %psg_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %sg_bo64
  %s32_g  = load i32, ptr addrspace(1) %psg_g, align 2
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %bu)
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qs_bo64
  %q32_u  = load i32, ptr addrspace(1) %pqs_u, align 2
  %psg_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %sg_bo64
  %s32_u  = load i32, ptr addrspace(1) %psg_u, align 2
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %xraw_x2 = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xh_x2   = bitcast <4 x i32> %xraw_x2 to <8 x half>
  %qsh_g  = lshr i32 %q32_g, %g_sh
  %qi_g   = and i32 %qsh_g, 255
  %qi64_g = zext i32 %qi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %sir_g  = lshr i32 %s32_g, %sig_sh
  %si_g   = and i32 %sir_g, 127
  %si64_g = zext i32 %si_g to i64
  %ps_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g
  %sm_g   = load <4 x i32>, ptr addrspace(1) %ps_g, align 16
  %gs_g   = xor <4 x i32> %graw_g, %sm_g
  %gh_g   = bitcast <4 x i32> %gs_g to <8 x half>
  %scr_g  = lshr i32 %s32_g, 28
  %scf_g  = uitofp i32 %scr_g to float
  %sch_g  = fadd float %scf_g, 5.000000e-01
  %dba_g  = fmul float %d_g, %sch_g
  %sc_g   = fmul float %dba_g, 2.500000e-01
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x0, float 0.0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg0, float %ag0)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x1, float 0.0)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg1, float %ag1)
  %dq_dg2  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x2, float 0.0)
  %ag2_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg2, float %ag2)
  %qsh_u  = lshr i32 %q32_u, %g_sh
  %qi_u   = and i32 %qsh_u, 255
  %qi64_u = zext i32 %qi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %sir_u  = lshr i32 %s32_u, %sig_sh
  %si_u   = and i32 %sir_u, 127
  %si64_u = zext i32 %si_u to i64
  %ps_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u
  %sm_u   = load <4 x i32>, ptr addrspace(1) %ps_u, align 16
  %gs_u   = xor <4 x i32> %graw_u, %sm_u
  %gh_u   = bitcast <4 x i32> %gs_u to <8 x half>
  %scr_u  = lshr i32 %s32_u, 28
  %scf_u  = uitofp i32 %scr_u to float
  %sch_u  = fadd float %scf_u, 5.000000e-01
  %dba_u  = fmul float %d_u, %sch_u
  %sc_u   = fmul float %dba_u, 2.500000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x0, float 0.0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dq_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x1, float 0.0)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dq_du1, float %au1)
  %dq_du2  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x2, float 0.0)
  %au2_n = call float @llvm.fma.f32(float %sc_u, float %dq_du2, float %au2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %row64
  store half %rh0, ptr addrspace(1) %pm0, align 2
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %m1, i64 %row64
  store half %rh1, ptr addrspace(1) %pm1, align 2
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %rh2 = fptrunc float %r2 to half
  %pm2 = getelementptr inbounds half, ptr addrspace(1) %m2, i64 %row64
  store half %rh2, ptr addrspace(1) %pm2, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_gu_swiglu_iq2xxs_b5_f16x_w32 — Fused Masked B=1..5 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq2xxs_b5_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %mid_f16,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %mask, float %limit) #0 {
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
  %cb0_0 = and i32 %mask, 1
  %cb0   = icmp ne i32 %cb0_0, 0
  %xo0   = mul i64 0, %K64
  %xr0   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x_f16
  %xb0   = getelementptr inbounds half, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x_f16
  %xb1   = getelementptr inbounds half, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x_f16
  %xb2   = getelementptr inbounds half, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x_f16
  %xb3   = getelementptr inbounds half, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x_f16
  %xb4   = getelementptr inbounds half, ptr addrspace(1) %xs4, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %ag3 = phi float [ 0.0, %prep ], [ %ag3_n, %loop ]
  %au3 = phi float [ 0.0, %prep ], [ %au3_n, %loop ]
  %ag4 = phi float [ 0.0, %prep ], [ %ag4_n, %loop ]
  %au4 = phi float [ 0.0, %prep ], [ %au4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 66
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %px2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb64
  %px3 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kb64
  %px4 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kb64
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %bg)
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qs_bo64
  %q32_g  = load i32, ptr addrspace(1) %pqs_g, align 2
  %psg_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %sg_bo64
  %s32_g  = load i32, ptr addrspace(1) %psg_g, align 2
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %bu)
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qs_bo64
  %q32_u  = load i32, ptr addrspace(1) %pqs_u, align 2
  %psg_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %sg_bo64
  %s32_u  = load i32, ptr addrspace(1) %psg_u, align 2
  %qsh_g  = lshr i32 %q32_g, %g_sh
  %qi_g   = and i32 %qsh_g, 255
  %qi64_g = zext i32 %qi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %sir_g  = lshr i32 %s32_g, %sig_sh
  %si_g   = and i32 %sir_g, 127
  %si64_g = zext i32 %si_g to i64
  %ps_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g
  %sm_g   = load <4 x i32>, ptr addrspace(1) %ps_g, align 16
  %gs_g   = xor <4 x i32> %graw_g, %sm_g
  %gh_g   = bitcast <4 x i32> %gs_g to <8 x half>
  %scr_g  = lshr i32 %s32_g, 28
  %scf_g  = uitofp i32 %scr_g to float
  %sch_g  = fadd float %scf_g, 5.000000e-01
  %dba_g  = fmul float %d_g, %sch_g
  %sc_g   = fmul float %dba_g, 2.500000e-01
  %xraw_xg0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_xg0   = bitcast <4 x i32> %xraw_xg0 to <8 x half>
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg0, float 0.0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg0, float %ag0)
  %xraw_xg1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_xg1   = bitcast <4 x i32> %xraw_xg1 to <8 x half>
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg1, float 0.0)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg1, float %ag1)
  %xraw_xg2 = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xh_xg2   = bitcast <4 x i32> %xraw_xg2 to <8 x half>
  %dq_dg2  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg2, float 0.0)
  %ag2_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg2, float %ag2)
  %xraw_xg3 = load <4 x i32>, ptr addrspace(1) %px3, align 16
  %xh_xg3   = bitcast <4 x i32> %xraw_xg3 to <8 x half>
  %dq_dg3  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg3, float 0.0)
  %ag3_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg3, float %ag3)
  %xraw_xg4 = load <4 x i32>, ptr addrspace(1) %px4, align 16
  %xh_xg4   = bitcast <4 x i32> %xraw_xg4 to <8 x half>
  %dq_dg4  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg4, float 0.0)
  %ag4_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg4, float %ag4)
  %qsh_u  = lshr i32 %q32_u, %g_sh
  %qi_u   = and i32 %qsh_u, 255
  %qi64_u = zext i32 %qi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2_f16, i64 %qi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %sir_u  = lshr i32 %s32_u, %sig_sh
  %si_u   = and i32 %sir_u, 127
  %si64_u = zext i32 %si_u to i64
  %ps_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u
  %sm_u   = load <4 x i32>, ptr addrspace(1) %ps_u, align 16
  %gs_u   = xor <4 x i32> %graw_u, %sm_u
  %gh_u   = bitcast <4 x i32> %gs_u to <8 x half>
  %scr_u  = lshr i32 %s32_u, 28
  %scf_u  = uitofp i32 %scr_u to float
  %sch_u  = fadd float %scf_u, 5.000000e-01
  %dba_u  = fmul float %d_u, %sch_u
  %sc_u   = fmul float %dba_u, 2.500000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg0, float 0.0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dq_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg1, float 0.0)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dq_du1, float %au1)
  %dq_du2  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg2, float 0.0)
  %au2_n = call float @llvm.fma.f32(float %sc_u, float %dq_du2, float %au2)
  %dq_du3  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg3, float 0.0)
  %au3_n = call float @llvm.fma.f32(float %sc_u, float %dq_du3, float %au3)
  %dq_du4  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg4, float 0.0)
  %au4_n = call float @llvm.fma.f32(float %sc_u, float %dq_du4, float %au4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %sg3 = call float @w4_wave32_sum(float %ag3_n)
  %su3 = call float @w4_wave32_sum(float %au3_n)
  %sg4 = call float @w4_wave32_sum(float %ag4_n)
  %su4 = call float @w4_wave32_sum(float %au4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %sb0, label %sn0
sb0:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %mo0 = mul i64 0, %M64
  %mi0 = add i64 %mo0, %row64
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi0
  store half %rh0, ptr addrspace(1) %pm0, align 2
  br label %sn0
sn0:
  br i1 %cb1, label %sb1, label %sn1
sb1:
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %mo1 = mul i64 1, %M64
  %mi1 = add i64 %mo1, %row64
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi1
  store half %rh1, ptr addrspace(1) %pm1, align 2
  br label %sn1
sn1:
  br i1 %cb2, label %sb2, label %sn2
sb2:
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %rh2 = fptrunc float %r2 to half
  %mo2 = mul i64 2, %M64
  %mi2 = add i64 %mo2, %row64
  %pm2 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi2
  store half %rh2, ptr addrspace(1) %pm2, align 2
  br label %sn2
sn2:
  br i1 %cb3, label %sb3, label %sn3
sb3:
  %r3  = call float @w7_swiglu_clamp(float %sg3, float %su3, float %limit)
  %rh3 = fptrunc float %r3 to half
  %mo3 = mul i64 3, %M64
  %mi3 = add i64 %mo3, %row64
  %pm3 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi3
  store half %rh3, ptr addrspace(1) %pm3, align 2
  br label %sn3
sn3:
  br i1 %cb4, label %sb4, label %sn4
sb4:
  %r4  = call float @w7_swiglu_clamp(float %sg4, float %su4, float %limit)
  %rh4 = fptrunc float %r4 to half
  %mo4 = mul i64 4, %M64
  %mi4 = add i64 %mo4, %row64
  %pm4 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi4
  store half %rh4, ptr addrspace(1) %pm4, align 2
  br label %sn4
sn4:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xxs_b2_f16x_w32 — 2x-MLP fdot2 Direct B=2 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b2_f16x_w32(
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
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
; ds41_gemm_iq2xxs_b3_f16x_w32 — 2x-MLP fdot2 Direct B=3 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b3_f16x_w32(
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds half, ptr addrspace(1) %x2, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xraw_b0x2 = load <4 x i32>, ptr addrspace(1) %px2_0, align 16
  %xh_b0x2   = bitcast <4 x i32> %xraw_b0x2 to <8 x half>
  %dq_b0d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x2, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xraw_b1x2 = load <4 x i32>, ptr addrspace(1) %px2_1, align 16
  %xh_b1x2   = bitcast <4 x i32> %xraw_b1x2 to <8 x half>
  %dq_b1d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x2, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xraw_btx2 = load <4 x i32>, ptr addrspace(1) %pxt2, align 16
  %xh_btx2   = bitcast <4 x i32> %xraw_btx2 to <8 x half>
  %dq_btd2  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx2, float 0.0)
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
; ds41_gemm_iq2xxs_b5_f16x_w32 — 2x-MLP fdot2 Masked B=1..5 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_b5_f16x_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_f16,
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
  %xr0   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x_f16
  %xb0   = getelementptr inbounds half, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x_f16
  %xb1   = getelementptr inbounds half, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x_f16
  %xb2   = getelementptr inbounds half, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x_f16
  %xb3   = getelementptr inbounds half, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x_f16
  %xb4   = getelementptr inbounds half, ptr addrspace(1) %xs4, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_0, i64 256
  %px3_0 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kb0
  %px3_1 = getelementptr inbounds half, ptr addrspace(1) %px3_0, i64 256
  %px4_0 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kb0
  %px4_1 = getelementptr inbounds half, ptr addrspace(1) %px4_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xraw_b0x2 = load <4 x i32>, ptr addrspace(1) %px2_0, align 16
  %xh_b0x2   = bitcast <4 x i32> %xraw_b0x2 to <8 x half>
  %dq_b0d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x2, float 0.0)
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d2, float %a2)
  %xraw_b0x3 = load <4 x i32>, ptr addrspace(1) %px3_0, align 16
  %xh_b0x3   = bitcast <4 x i32> %xraw_b0x3 to <8 x half>
  %dq_b0d3  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x3, float 0.0)
  %a3_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d3, float %a3)
  %xraw_b0x4 = load <4 x i32>, ptr addrspace(1) %px4_0, align 16
  %xh_b0x4   = bitcast <4 x i32> %xraw_b0x4 to <8 x half>
  %dq_b0d4  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x4, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xraw_b1x2 = load <4 x i32>, ptr addrspace(1) %px2_1, align 16
  %xh_b1x2   = bitcast <4 x i32> %xraw_b1x2 to <8 x half>
  %dq_b1d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x2, float 0.0)
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d2, float %a2_0)
  %xraw_b1x3 = load <4 x i32>, ptr addrspace(1) %px3_1, align 16
  %xh_b1x3   = bitcast <4 x i32> %xraw_b1x3 to <8 x half>
  %dq_b1d3  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x3, float 0.0)
  %a3_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d3, float %a3_0)
  %xraw_b1x4 = load <4 x i32>, ptr addrspace(1) %px4_1, align 16
  %xh_b1x4   = bitcast <4 x i32> %xraw_b1x4 to <8 x half>
  %dq_b1d4  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x4, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kbt
  %pxt3 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kbt
  %pxt4 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xraw_btx2 = load <4 x i32>, ptr addrspace(1) %pxt2, align 16
  %xh_btx2   = bitcast <4 x i32> %xraw_btx2 to <8 x half>
  %dq_btd2  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx2, float 0.0)
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd2, float %at2)
  %xraw_btx3 = load <4 x i32>, ptr addrspace(1) %pxt3, align 16
  %xh_btx3   = bitcast <4 x i32> %xraw_btx3 to <8 x half>
  %dq_btd3  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx3, float 0.0)
  %af3 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd3, float %at3)
  %xraw_btx4 = load <4 x i32>, ptr addrspace(1) %pxt4, align 16
  %xh_btx4   = bitcast <4 x i32> %xraw_btx4 to <8 x half>
  %dq_btd4  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx4, float 0.0)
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
; ds41_gemm_iq2xxs_wmma16_idx_w32 — Zero-LDS FP16-WMMA IQ2XXS B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xxs_wmma16_idx_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    ptr addrspace(1) noalias readonly %tok_idx,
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
  %bcl64   = zext i32 %b_cl to i64
  %ptidx   = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %bcl64
  %tidx32  = load i32, ptr addrspace(1) %ptidx, align 4
  %b64     = zext i32 %tidx32 to i64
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
; ds41_moe_gu_swiglu_iq2xs_f16x_w32 — 2x-MLP fdot2 Gate+Up+SwiGLU (x_f16 -> mid_f16!)
; ============================================================================
define amdgpu_kernel void @ds41_moe_gu_swiglu_iq2xs_f16x_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %mid_f16,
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
  %ei64   = zext i32 %ei to i64
  %pg_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %ei64
  %Wg     = load ptr addrspace(1), ptr addrspace(1) %pg_ptr, align 8
  %up_i   = add i64 %ei64, 8
  %pu_ptr = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %ptrs, i64 %up_i
  %Wu     = load ptr addrspace(1), ptr addrspace(1) %pu_ptr, align 8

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
  %x_lbase = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %x_off64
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
  %px0  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kb64
  %px1  = getelementptr inbounds half, ptr addrspace(1) %px0, i64 256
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
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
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
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g0, <8 x half> %xh_x0, float 0.0)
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
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u0, <8 x half> %xh_x0, float 0.0)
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
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g1, <8 x half> %xh_x1, float 0.0)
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
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u1, <8 x half> %xh_x1, float 0.0)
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
  %pxt  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kbt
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
  %xraw_xt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_xt   = bitcast <4 x i32> %xraw_xt to <8 x half>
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
  %dq_dgt  = call float @w7_fdot2_v8h(<8 x half> %gh_gt, <8 x half> %xh_xt, float 0.0)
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
  %dq_dut  = call float @w7_fdot2_v8h(<8 x half> %gh_ut, <8 x half> %xh_xt, float 0.0)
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
  %res  = call float @w7_swiglu_clamp(float %g0, float %u0, float %limit)
  %resh = fptrunc float %res to half
  %em   = mul i64 %ei64, %M64
  %oidx = add i64 %em, %row64
  %po   = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %oidx
  store half %resh, ptr addrspace(1) %po, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_moe_down_iq2xs_f16x_w32 — 2x-MLP fdot2 Fused Down+Reduce (mid_f16 -> y_f32!)
; ============================================================================
define amdgpu_kernel void @ds41_moe_down_iq2xs_f16x_w32(
    ptr addrspace(1) noalias readonly %ptrs,
    ptr addrspace(1) noalias readonly %mid_f16,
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
  %m0   = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %moff
  %x_lbase = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %x_off64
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
  %px0  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kb0
  %px1  = getelementptr inbounds half, ptr addrspace(1) %px0, i64 256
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
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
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
  %dq_d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_x0, float 0.0)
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
  %dq_d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_x1, float 0.0)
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
  %pxt  = getelementptr inbounds half, ptr addrspace(1) %x_lbase, i64 %kbt
  %d_bt    = call float @w4_load_f16(ptr addrspace(1) %blkt)
  %pqs_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %qs_bo64
  %q16_bt  = load i16, ptr addrspace(1) %pqs_bt, align 2
  %psc_bt  = getelementptr inbounds i8, ptr addrspace(1) %blkt, i64 %sc_bo64
  %scb_bt  = load i8, ptr addrspace(1) %psc_bt, align 1
  %xraw_xt = load <4 x i32>, ptr addrspace(1) %pxt, align 16
  %xh_xt   = bitcast <4 x i32> %xraw_xt to <8 x half>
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
  %dq_dt  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_xt, float 0.0)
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
; ds41_gemm_gu_swiglu_iq2xs_b2_f16x_w32 — Fused B=2 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq2xs_b2_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1,
    ptr addrspace(1) noalias %m0, ptr addrspace(1) noalias %m1,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %limit) #0 {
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %bg)
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qs_bo64
  %q16_g  = load i16, ptr addrspace(1) %pqs_g, align 2
  %psc_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %sc_bo64
  %scb_g  = load i8, ptr addrspace(1) %psc_g, align 1
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %bu)
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qs_bo64
  %q16_u  = load i16, ptr addrspace(1) %pqs_u, align 2
  %psc_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %sc_bo64
  %scb_u  = load i8, ptr addrspace(1) %psc_u, align 1
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %q32_g  = zext i16 %q16_g to i32
  %gi_g   = and i32 %q32_g, 511
  %si_g   = lshr i32 %q32_g, 9
  %gi64_g = zext i32 %gi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %si64_g = zext i32 %si_g to i64
  %ps_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g
  %sm_g   = load <4 x i32>, ptr addrspace(1) %ps_g, align 16
  %gs_g   = xor <4 x i32> %graw_g, %sm_g
  %gh_g   = bitcast <4 x i32> %gs_g to <8 x half>
  %sc32_g = zext i8 %scb_g to i32
  %scr_g  = lshr i32 %sc32_g, %sc_sh
  %sc4_g  = and i32 %scr_g, 15
  %scf_g  = uitofp i32 %sc4_g to float
  %sch_g  = fadd float %scf_g, 5.000000e-01
  %dba_g  = fmul float %d_g, %sch_g
  %sc_g   = fmul float %dba_g, 2.500000e-01
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x0, float 0.0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg0, float %ag0)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x1, float 0.0)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg1, float %ag1)
  %q32_u  = zext i16 %q16_u to i32
  %gi_u   = and i32 %q32_u, 511
  %si_u   = lshr i32 %q32_u, 9
  %gi64_u = zext i32 %gi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %si64_u = zext i32 %si_u to i64
  %ps_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u
  %sm_u   = load <4 x i32>, ptr addrspace(1) %ps_u, align 16
  %gs_u   = xor <4 x i32> %graw_u, %sm_u
  %gh_u   = bitcast <4 x i32> %gs_u to <8 x half>
  %sc32_u = zext i8 %scb_u to i32
  %scr_u  = lshr i32 %sc32_u, %sc_sh
  %sc4_u  = and i32 %scr_u, 15
  %scf_u  = uitofp i32 %sc4_u to float
  %sch_u  = fadd float %scf_u, 5.000000e-01
  %dba_u  = fmul float %d_u, %sch_u
  %sc_u   = fmul float %dba_u, 2.500000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x0, float 0.0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dq_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x1, float 0.0)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dq_du1, float %au1)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %row64
  store half %rh0, ptr addrspace(1) %pm0, align 2
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %m1, i64 %row64
  store half %rh1, ptr addrspace(1) %pm1, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_gu_swiglu_iq2xs_b3_f16x_w32 — Fused B=3 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq2xs_b3_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x0, ptr addrspace(1) noalias readonly %x1, ptr addrspace(1) noalias readonly %x2,
    ptr addrspace(1) noalias %m0, ptr addrspace(1) noalias %m1, ptr addrspace(1) noalias %m2,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, float %limit) #0 {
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds half, ptr addrspace(1) %x2, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %px2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb64
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %bg)
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qs_bo64
  %q16_g  = load i16, ptr addrspace(1) %pqs_g, align 2
  %psc_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %sc_bo64
  %scb_g  = load i8, ptr addrspace(1) %psc_g, align 1
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %bu)
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qs_bo64
  %q16_u  = load i16, ptr addrspace(1) %pqs_u, align 2
  %psc_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %sc_bo64
  %scb_u  = load i8, ptr addrspace(1) %psc_u, align 1
  %xraw_x0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_x0   = bitcast <4 x i32> %xraw_x0 to <8 x half>
  %xraw_x1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_x1   = bitcast <4 x i32> %xraw_x1 to <8 x half>
  %xraw_x2 = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xh_x2   = bitcast <4 x i32> %xraw_x2 to <8 x half>
  %q32_g  = zext i16 %q16_g to i32
  %gi_g   = and i32 %q32_g, 511
  %si_g   = lshr i32 %q32_g, 9
  %gi64_g = zext i32 %gi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %si64_g = zext i32 %si_g to i64
  %ps_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g
  %sm_g   = load <4 x i32>, ptr addrspace(1) %ps_g, align 16
  %gs_g   = xor <4 x i32> %graw_g, %sm_g
  %gh_g   = bitcast <4 x i32> %gs_g to <8 x half>
  %sc32_g = zext i8 %scb_g to i32
  %scr_g  = lshr i32 %sc32_g, %sc_sh
  %sc4_g  = and i32 %scr_g, 15
  %scf_g  = uitofp i32 %sc4_g to float
  %sch_g  = fadd float %scf_g, 5.000000e-01
  %dba_g  = fmul float %d_g, %sch_g
  %sc_g   = fmul float %dba_g, 2.500000e-01
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x0, float 0.0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg0, float %ag0)
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x1, float 0.0)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg1, float %ag1)
  %dq_dg2  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_x2, float 0.0)
  %ag2_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg2, float %ag2)
  %q32_u  = zext i16 %q16_u to i32
  %gi_u   = and i32 %q32_u, 511
  %si_u   = lshr i32 %q32_u, 9
  %gi64_u = zext i32 %gi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %si64_u = zext i32 %si_u to i64
  %ps_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u
  %sm_u   = load <4 x i32>, ptr addrspace(1) %ps_u, align 16
  %gs_u   = xor <4 x i32> %graw_u, %sm_u
  %gh_u   = bitcast <4 x i32> %gs_u to <8 x half>
  %sc32_u = zext i8 %scb_u to i32
  %scr_u  = lshr i32 %sc32_u, %sc_sh
  %sc4_u  = and i32 %scr_u, 15
  %scf_u  = uitofp i32 %sc4_u to float
  %sch_u  = fadd float %scf_u, 5.000000e-01
  %dba_u  = fmul float %d_u, %sch_u
  %sc_u   = fmul float %dba_u, 2.500000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x0, float 0.0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dq_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x1, float 0.0)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dq_du1, float %au1)
  %dq_du2  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_x2, float 0.0)
  %au2_n = call float @llvm.fma.f32(float %sc_u, float %dq_du2, float %au2)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %m0, i64 %row64
  store half %rh0, ptr addrspace(1) %pm0, align 2
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %m1, i64 %row64
  store half %rh1, ptr addrspace(1) %pm1, align 2
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %rh2 = fptrunc float %r2 to half
  %pm2 = getelementptr inbounds half, ptr addrspace(1) %m2, i64 %row64
  store half %rh2, ptr addrspace(1) %pm2, align 2
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_gu_swiglu_iq2xs_b5_f16x_w32 — Fused Masked B=1..5 fdot2 Gate+Up+SwiGLU!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_gu_swiglu_iq2xs_b5_f16x_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x_f16,
    ptr addrspace(1) noalias %mid_f16,
    ptr addrspace(1) noalias readonly %luts,
    i32 %M, i32 %K, i32 %mask, float %limit) #0 {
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
  %cb0_0 = and i32 %mask, 1
  %cb0   = icmp ne i32 %cb0_0, 0
  %xo0   = mul i64 0, %K64
  %xr0   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x_f16
  %xb0   = getelementptr inbounds half, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x_f16
  %xb1   = getelementptr inbounds half, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x_f16
  %xb2   = getelementptr inbounds half, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x_f16
  %xb3   = getelementptr inbounds half, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x_f16
  %xb4   = getelementptr inbounds half, ptr addrspace(1) %xs4, i64 %x_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %ag3 = phi float [ 0.0, %prep ], [ %ag3_n, %loop ]
  %au3 = phi float [ 0.0, %prep ], [ %au3_n, %loop ]
  %ag4 = phi float [ 0.0, %prep ], [ %ag4_n, %loop ]
  %au4 = phi float [ 0.0, %prep ], [ %au4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 74
  %bg   = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %bu   = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %px0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb64
  %px1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb64
  %px2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb64
  %px3 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kb64
  %px4 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kb64
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %bg)
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %qs_bo64
  %q16_g  = load i16, ptr addrspace(1) %pqs_g, align 2
  %psc_g  = getelementptr inbounds i8, ptr addrspace(1) %bg, i64 %sc_bo64
  %scb_g  = load i8, ptr addrspace(1) %psc_g, align 1
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %bu)
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %qs_bo64
  %q16_u  = load i16, ptr addrspace(1) %pqs_u, align 2
  %psc_u  = getelementptr inbounds i8, ptr addrspace(1) %bu, i64 %sc_bo64
  %scb_u  = load i8, ptr addrspace(1) %psc_u, align 1
  %q32_g  = zext i16 %q16_g to i32
  %gi_g   = and i32 %q32_g, 511
  %si_g   = lshr i32 %q32_g, 9
  %gi64_g = zext i32 %gi_g to i64
  %pg_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_g
  %graw_g = load <4 x i32>, ptr addrspace(1) %pg_g, align 16
  %si64_g = zext i32 %si_g to i64
  %ps_g   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_g
  %sm_g   = load <4 x i32>, ptr addrspace(1) %ps_g, align 16
  %gs_g   = xor <4 x i32> %graw_g, %sm_g
  %gh_g   = bitcast <4 x i32> %gs_g to <8 x half>
  %sc32_g = zext i8 %scb_g to i32
  %scr_g  = lshr i32 %sc32_g, %sc_sh
  %sc4_g  = and i32 %scr_g, 15
  %scf_g  = uitofp i32 %sc4_g to float
  %sch_g  = fadd float %scf_g, 5.000000e-01
  %dba_g  = fmul float %d_g, %sch_g
  %sc_g   = fmul float %dba_g, 2.500000e-01
  %xraw_xg0 = load <4 x i32>, ptr addrspace(1) %px0, align 16
  %xh_xg0   = bitcast <4 x i32> %xraw_xg0 to <8 x half>
  %dq_dg0  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg0, float 0.0)
  %ag0_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg0, float %ag0)
  %xraw_xg1 = load <4 x i32>, ptr addrspace(1) %px1, align 16
  %xh_xg1   = bitcast <4 x i32> %xraw_xg1 to <8 x half>
  %dq_dg1  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg1, float 0.0)
  %ag1_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg1, float %ag1)
  %xraw_xg2 = load <4 x i32>, ptr addrspace(1) %px2, align 16
  %xh_xg2   = bitcast <4 x i32> %xraw_xg2 to <8 x half>
  %dq_dg2  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg2, float 0.0)
  %ag2_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg2, float %ag2)
  %xraw_xg3 = load <4 x i32>, ptr addrspace(1) %px3, align 16
  %xh_xg3   = bitcast <4 x i32> %xraw_xg3 to <8 x half>
  %dq_dg3  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg3, float 0.0)
  %ag3_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg3, float %ag3)
  %xraw_xg4 = load <4 x i32>, ptr addrspace(1) %px4, align 16
  %xh_xg4   = bitcast <4 x i32> %xraw_xg4 to <8 x half>
  %dq_dg4  = call float @w7_fdot2_v8h(<8 x half> %gh_g, <8 x half> %xh_xg4, float 0.0)
  %ag4_n = call float @llvm.fma.f32(float %sc_g, float %dq_dg4, float %ag4)
  %q32_u  = zext i16 %q16_u to i32
  %gi_u   = and i32 %q32_u, 511
  %si_u   = lshr i32 %q32_u, 9
  %gi64_u = zext i32 %gi_u to i64
  %pg_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %iq2xs_f16, i64 %gi64_u
  %graw_u = load <4 x i32>, ptr addrspace(1) %pg_u, align 16
  %si64_u = zext i32 %si_u to i64
  %ps_u   = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ks_f16, i64 %si64_u
  %sm_u   = load <4 x i32>, ptr addrspace(1) %ps_u, align 16
  %gs_u   = xor <4 x i32> %graw_u, %sm_u
  %gh_u   = bitcast <4 x i32> %gs_u to <8 x half>
  %sc32_u = zext i8 %scb_u to i32
  %scr_u  = lshr i32 %sc32_u, %sc_sh
  %sc4_u  = and i32 %scr_u, 15
  %scf_u  = uitofp i32 %sc4_u to float
  %sch_u  = fadd float %scf_u, 5.000000e-01
  %dba_u  = fmul float %d_u, %sch_u
  %sc_u   = fmul float %dba_u, 2.500000e-01
  %dq_du0  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg0, float 0.0)
  %au0_n = call float @llvm.fma.f32(float %sc_u, float %dq_du0, float %au0)
  %dq_du1  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg1, float 0.0)
  %au1_n = call float @llvm.fma.f32(float %sc_u, float %dq_du1, float %au1)
  %dq_du2  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg2, float 0.0)
  %au2_n = call float @llvm.fma.f32(float %sc_u, float %dq_du2, float %au2)
  %dq_du3  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg3, float 0.0)
  %au3_n = call float @llvm.fma.f32(float %sc_u, float %dq_du3, float %au3)
  %dq_du4  = call float @w7_fdot2_v8h(<8 x half> %gh_u, <8 x half> %xh_xg4, float 0.0)
  %au4_n = call float @llvm.fma.f32(float %sc_u, float %dq_du4, float %au4)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %sg3 = call float @w4_wave32_sum(float %ag3_n)
  %su3 = call float @w4_wave32_sum(float %au3_n)
  %sg4 = call float @w4_wave32_sum(float %ag4_n)
  %su4 = call float @w4_wave32_sum(float %au4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %sb0, label %sn0
sb0:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %rh0 = fptrunc float %r0 to half
  %mo0 = mul i64 0, %M64
  %mi0 = add i64 %mo0, %row64
  %pm0 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi0
  store half %rh0, ptr addrspace(1) %pm0, align 2
  br label %sn0
sn0:
  br i1 %cb1, label %sb1, label %sn1
sb1:
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %rh1 = fptrunc float %r1 to half
  %mo1 = mul i64 1, %M64
  %mi1 = add i64 %mo1, %row64
  %pm1 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi1
  store half %rh1, ptr addrspace(1) %pm1, align 2
  br label %sn1
sn1:
  br i1 %cb2, label %sb2, label %sn2
sb2:
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %rh2 = fptrunc float %r2 to half
  %mo2 = mul i64 2, %M64
  %mi2 = add i64 %mo2, %row64
  %pm2 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi2
  store half %rh2, ptr addrspace(1) %pm2, align 2
  br label %sn2
sn2:
  br i1 %cb3, label %sb3, label %sn3
sb3:
  %r3  = call float @w7_swiglu_clamp(float %sg3, float %su3, float %limit)
  %rh3 = fptrunc float %r3 to half
  %mo3 = mul i64 3, %M64
  %mi3 = add i64 %mo3, %row64
  %pm3 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi3
  store half %rh3, ptr addrspace(1) %pm3, align 2
  br label %sn3
sn3:
  br i1 %cb4, label %sb4, label %sn4
sb4:
  %r4  = call float @w7_swiglu_clamp(float %sg4, float %su4, float %limit)
  %rh4 = fptrunc float %r4 to half
  %mo4 = mul i64 4, %M64
  %mi4 = add i64 %mo4, %row64
  %pm4 = getelementptr inbounds half, ptr addrspace(1) %mid_f16, i64 %mi4
  store half %rh4, ptr addrspace(1) %pm4, align 2
  br label %sn4
sn4:
  br label %exit

exit:
  ret void
}


; ============================================================================
; ds41_gemm_iq2xs_b2_f16x_w32 — 2x-MLP fdot2 Direct B=2 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b2_f16x_w32(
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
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
; ds41_gemm_iq2xs_b3_f16x_w32 — 2x-MLP fdot2 Direct B=3 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b3_f16x_w32(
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
  %xb0 = getelementptr inbounds half, ptr addrspace(1) %x0, i64 %x_off64
  %xb1 = getelementptr inbounds half, ptr addrspace(1) %x1, i64 %x_off64
  %xb2 = getelementptr inbounds half, ptr addrspace(1) %x2, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xraw_b0x2 = load <4 x i32>, ptr addrspace(1) %px2_0, align 16
  %xh_b0x2   = bitcast <4 x i32> %xraw_b0x2 to <8 x half>
  %dq_b0d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x2, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xraw_b1x2 = load <4 x i32>, ptr addrspace(1) %px2_1, align 16
  %xh_b1x2   = bitcast <4 x i32> %xraw_b1x2 to <8 x half>
  %dq_b1d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x2, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xraw_btx2 = load <4 x i32>, ptr addrspace(1) %pxt2, align 16
  %xh_btx2   = bitcast <4 x i32> %xraw_btx2 to <8 x half>
  %dq_btd2  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx2, float 0.0)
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
; ds41_gemm_iq2xs_b5_f16x_w32 — 2x-MLP fdot2 Masked B=1..5 GEMM (x_f16 -> y_f32)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_b5_f16x_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x_f16,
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
  %xr0   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo0
  %xs0   = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x_f16
  %xb0   = getelementptr inbounds half, ptr addrspace(1) %xs0, i64 %x_off64
  %cb1_0 = and i32 %mask, 2
  %cb1   = icmp ne i32 %cb1_0, 0
  %xo1   = mul i64 1, %K64
  %xr1   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo1
  %xs1   = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x_f16
  %xb1   = getelementptr inbounds half, ptr addrspace(1) %xs1, i64 %x_off64
  %cb2_0 = and i32 %mask, 4
  %cb2   = icmp ne i32 %cb2_0, 0
  %xo2   = mul i64 2, %K64
  %xr2   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo2
  %xs2   = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x_f16
  %xb2   = getelementptr inbounds half, ptr addrspace(1) %xs2, i64 %x_off64
  %cb3_0 = and i32 %mask, 8
  %cb3   = icmp ne i32 %cb3_0, 0
  %xo3   = mul i64 3, %K64
  %xr3   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo3
  %xs3   = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x_f16
  %xb3   = getelementptr inbounds half, ptr addrspace(1) %xs3, i64 %x_off64
  %cb4_0 = and i32 %mask, 16
  %cb4   = icmp ne i32 %cb4_0, 0
  %xo4   = mul i64 4, %K64
  %xr4   = getelementptr inbounds half, ptr addrspace(1) %x_f16, i64 %xo4
  %xs4   = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x_f16
  %xb4   = getelementptr inbounds half, ptr addrspace(1) %xs4, i64 %x_off64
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
  %px0_0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kb0
  %px0_1 = getelementptr inbounds half, ptr addrspace(1) %px0_0, i64 256
  %px1_0 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kb0
  %px1_1 = getelementptr inbounds half, ptr addrspace(1) %px1_0, i64 256
  %px2_0 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kb0
  %px2_1 = getelementptr inbounds half, ptr addrspace(1) %px2_0, i64 256
  %px3_0 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kb0
  %px3_1 = getelementptr inbounds half, ptr addrspace(1) %px3_0, i64 256
  %px4_0 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kb0
  %px4_1 = getelementptr inbounds half, ptr addrspace(1) %px4_0, i64 256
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
  %xraw_b0x0 = load <4 x i32>, ptr addrspace(1) %px0_0, align 16
  %xh_b0x0   = bitcast <4 x i32> %xraw_b0x0 to <8 x half>
  %dq_b0d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x0, float 0.0)
  %a0_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d0, float %a0)
  %xraw_b0x1 = load <4 x i32>, ptr addrspace(1) %px1_0, align 16
  %xh_b0x1   = bitcast <4 x i32> %xraw_b0x1 to <8 x half>
  %dq_b0d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x1, float 0.0)
  %a1_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d1, float %a1)
  %xraw_b0x2 = load <4 x i32>, ptr addrspace(1) %px2_0, align 16
  %xh_b0x2   = bitcast <4 x i32> %xraw_b0x2 to <8 x half>
  %dq_b0d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x2, float 0.0)
  %a2_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d2, float %a2)
  %xraw_b0x3 = load <4 x i32>, ptr addrspace(1) %px3_0, align 16
  %xh_b0x3   = bitcast <4 x i32> %xraw_b0x3 to <8 x half>
  %dq_b0d3  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x3, float 0.0)
  %a3_0 = call float @llvm.fma.f32(float %sc_b0, float %dq_b0d3, float %a3)
  %xraw_b0x4 = load <4 x i32>, ptr addrspace(1) %px4_0, align 16
  %xh_b0x4   = bitcast <4 x i32> %xraw_b0x4 to <8 x half>
  %dq_b0d4  = call float @w7_fdot2_v8h(<8 x half> %gh_b0, <8 x half> %xh_b0x4, float 0.0)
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
  %xraw_b1x0 = load <4 x i32>, ptr addrspace(1) %px0_1, align 16
  %xh_b1x0   = bitcast <4 x i32> %xraw_b1x0 to <8 x half>
  %dq_b1d0  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x0, float 0.0)
  %a0_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d0, float %a0_0)
  %xraw_b1x1 = load <4 x i32>, ptr addrspace(1) %px1_1, align 16
  %xh_b1x1   = bitcast <4 x i32> %xraw_b1x1 to <8 x half>
  %dq_b1d1  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x1, float 0.0)
  %a1_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d1, float %a1_0)
  %xraw_b1x2 = load <4 x i32>, ptr addrspace(1) %px2_1, align 16
  %xh_b1x2   = bitcast <4 x i32> %xraw_b1x2 to <8 x half>
  %dq_b1d2  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x2, float 0.0)
  %a2_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d2, float %a2_0)
  %xraw_b1x3 = load <4 x i32>, ptr addrspace(1) %px3_1, align 16
  %xh_b1x3   = bitcast <4 x i32> %xraw_b1x3 to <8 x half>
  %dq_b1d3  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x3, float 0.0)
  %a3_1 = call float @llvm.fma.f32(float %sc_b1, float %dq_b1d3, float %a3_0)
  %xraw_b1x4 = load <4 x i32>, ptr addrspace(1) %px4_1, align 16
  %xh_b1x4   = bitcast <4 x i32> %xraw_b1x4 to <8 x half>
  %dq_b1d4  = call float @w7_fdot2_v8h(<8 x half> %gh_b1, <8 x half> %xh_b1x4, float 0.0)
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
  %pxt0 = getelementptr inbounds half, ptr addrspace(1) %xb0, i64 %kbt
  %pxt1 = getelementptr inbounds half, ptr addrspace(1) %xb1, i64 %kbt
  %pxt2 = getelementptr inbounds half, ptr addrspace(1) %xb2, i64 %kbt
  %pxt3 = getelementptr inbounds half, ptr addrspace(1) %xb3, i64 %kbt
  %pxt4 = getelementptr inbounds half, ptr addrspace(1) %xb4, i64 %kbt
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
  %xraw_btx0 = load <4 x i32>, ptr addrspace(1) %pxt0, align 16
  %xh_btx0   = bitcast <4 x i32> %xraw_btx0 to <8 x half>
  %dq_btd0  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx0, float 0.0)
  %af0 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd0, float %at0)
  %xraw_btx1 = load <4 x i32>, ptr addrspace(1) %pxt1, align 16
  %xh_btx1   = bitcast <4 x i32> %xraw_btx1 to <8 x half>
  %dq_btd1  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx1, float 0.0)
  %af1 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd1, float %at1)
  %xraw_btx2 = load <4 x i32>, ptr addrspace(1) %pxt2, align 16
  %xh_btx2   = bitcast <4 x i32> %xraw_btx2 to <8 x half>
  %dq_btd2  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx2, float 0.0)
  %af2 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd2, float %at2)
  %xraw_btx3 = load <4 x i32>, ptr addrspace(1) %pxt3, align 16
  %xh_btx3   = bitcast <4 x i32> %xraw_btx3 to <8 x half>
  %dq_btd3  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx3, float 0.0)
  %af3 = call float @llvm.fma.f32(float %sc_bt, float %dq_btd3, float %at3)
  %xraw_btx4 = load <4 x i32>, ptr addrspace(1) %pxt4, align 16
  %xh_btx4   = bitcast <4 x i32> %xraw_btx4 to <8 x half>
  %dq_btd4  = call float @w7_fdot2_v8h(<8 x half> %gh_bt, <8 x half> %xh_btx4, float 0.0)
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
; ds41_gemm_iq2xs_wmma16_idx_w32 — Zero-LDS FP16-WMMA IQ2XS B=1..16 GEMM (optional per-token w_arr!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_iq2xs_wmma16_idx_w32(
    ptr addrspace(1) noalias readonly %W,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %y,
    ptr addrspace(1) noalias readonly %luts,
    ptr addrspace(1) noalias readonly %w_arr,
    ptr addrspace(1) noalias readonly %tok_idx,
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
  %bcl64   = zext i32 %b_cl to i64
  %ptidx   = getelementptr inbounds i32, ptr addrspace(1) %tok_idx, i64 %bcl64
  %tidx32  = load i32, ptr addrspace(1) %ptidx, align 4
  %b64     = zext i32 %tidx32 to i64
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
; ds41_gemm_q5k_b4_v2_w32 — Vectorized 8x4 Q5K Batched B=1..4 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_b4_v2_w32(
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
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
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
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %r3 = call float @w4_wave32_sum(float %a3_n)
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
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_grp_b4_v2_w32 — Vectorized 8x4 Q5K Batched B=1..4 (4x less scale VALU + vec4 x!)
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_grp_b4_v2_w32(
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
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %a0 = phi float [ 0.0, %prep ], [ %a0_n, %loop ]
  %a1 = phi float [ 0.0, %prep ], [ %a1_n, %loop ]
  %a2 = phi float [ 0.0, %prep ], [ %a2_n, %loop ]
  %a3 = phi float [ 0.0, %prep ], [ %a3_n, %loop ]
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
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %r0 = call float @w4_wave32_sum(float %a0_n)
  %r1 = call float @w4_wave32_sum(float %a1_n)
  %r2 = call float @w4_wave32_sum(float %a2_n)
  %r3 = call float @w4_wave32_sum(float %a3_n)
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
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_gemm_q5k_gu_swiglu_b5_w32 — Fused Q5_K Shared Expert Gate+Up+SwiGLU (B=1..5)!
; ============================================================================
define amdgpu_kernel void @ds41_gemm_q5k_gu_swiglu_b5_w32(
    ptr addrspace(1) noalias readonly %Wg,
    ptr addrspace(1) noalias readonly %Wu,
    ptr addrspace(1) noalias readonly %x,
    ptr addrspace(1) noalias %mid,
    i32 %M, i32 %K, i32 %B, float %limit) #0 {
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
  %wg_base = getelementptr inbounds i8, ptr addrspace(1) %Wg, i64 %w_off
  %wu_base = getelementptr inbounds i8, ptr addrspace(1) %Wu, i64 %w_off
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
  %xo0 = mul i64 0, %K64
  %xr0 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo0
  %xs0 = select i1 %cb0, ptr addrspace(1) %xr0, ptr addrspace(1) %x
  %xb0 = getelementptr inbounds float, ptr addrspace(1) %xs0, i64 %x_l_off64
  %cb1 = icmp ult i32 1, %B
  %xo1 = mul i64 1, %K64
  %xr1 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo1
  %xs1 = select i1 %cb1, ptr addrspace(1) %xr1, ptr addrspace(1) %x
  %xb1 = getelementptr inbounds float, ptr addrspace(1) %xs1, i64 %x_l_off64
  %cb2 = icmp ult i32 2, %B
  %xo2 = mul i64 2, %K64
  %xr2 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo2
  %xs2 = select i1 %cb2, ptr addrspace(1) %xr2, ptr addrspace(1) %x
  %xb2 = getelementptr inbounds float, ptr addrspace(1) %xs2, i64 %x_l_off64
  %cb3 = icmp ult i32 3, %B
  %xo3 = mul i64 3, %K64
  %xr3 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo3
  %xs3 = select i1 %cb3, ptr addrspace(1) %xr3, ptr addrspace(1) %x
  %xb3 = getelementptr inbounds float, ptr addrspace(1) %xs3, i64 %x_l_off64
  %cb4 = icmp ult i32 4, %B
  %xo4 = mul i64 4, %K64
  %xr4 = getelementptr inbounds float, ptr addrspace(1) %x, i64 %xo4
  %xs4 = select i1 %cb4, ptr addrspace(1) %xr4, ptr addrspace(1) %x
  %xb4 = getelementptr inbounds float, ptr addrspace(1) %xs4, i64 %x_l_off64
  br label %loop

loop:
  %bi = phi i32 [ 0, %prep ], [ %bi_n, %loop ]
  %ag0 = phi float [ 0.0, %prep ], [ %ag0_n, %loop ]
  %au0 = phi float [ 0.0, %prep ], [ %au0_n, %loop ]
  %ag1 = phi float [ 0.0, %prep ], [ %ag1_n, %loop ]
  %au1 = phi float [ 0.0, %prep ], [ %au1_n, %loop ]
  %ag2 = phi float [ 0.0, %prep ], [ %ag2_n, %loop ]
  %au2 = phi float [ 0.0, %prep ], [ %au2_n, %loop ]
  %ag3 = phi float [ 0.0, %prep ], [ %ag3_n, %loop ]
  %au3 = phi float [ 0.0, %prep ], [ %au3_n, %loop ]
  %ag4 = phi float [ 0.0, %prep ], [ %ag4_n, %loop ]
  %au4 = phi float [ 0.0, %prep ], [ %au4_n, %loop ]
  %bi64 = zext i32 %bi to i64
  %boff = mul i64 %bi64, 176
  %blkg = getelementptr inbounds i8, ptr addrspace(1) %wg_base, i64 %boff
  %blku = getelementptr inbounds i8, ptr addrspace(1) %wu_base, i64 %boff
  %kb64 = shl i64 %bi64, 8
  %d_g    = call float @w4_load_f16(ptr addrspace(1) %blkg)
  %pdm_g  = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 2
  %dmin_g = call float @w4_load_f16(ptr addrspace(1) %pdm_g)
  %psc0_g = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 4
  %psc1_g = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 8
  %psc2_g = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 12
  %sw0_g  = load i32, ptr addrspace(1) %psc0_g, align 4
  %sw1_g  = load i32, ptr addrspace(1) %psc1_g, align 4
  %sw2_g  = load i32, ptr addrspace(1) %psc2_g, align 4
  %pqs_g  = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 %qs_bo64
  %qsw_g  = load i32, ptr addrspace(1) %pqs_g, align 4
  %pqh_g  = getelementptr inbounds i8, ptr addrspace(1) %blkg, i64 %qh_bo64
  %qhw_g  = load i32, ptr addrspace(1) %pqh_g, align 4
  %qhs_g  = lshr i32 %qhw_g, %qh_sh
  %s0_lo_g = lshr i32 %sw0_g, %sc_sh
  %s1_lo_g = lshr i32 %s0_lo_g, 8
  %m0_lo_g = lshr i32 %sw1_g, %sc_sh
  %m1_lo_g = lshr i32 %m0_lo_g, 8
  %s0_a_g  = and i32 %s0_lo_g, 63
  %s1_a_g  = and i32 %s1_lo_g, 63
  %m0_a_g  = and i32 %m0_lo_g, 63
  %m1_a_g  = and i32 %m1_lo_g, 63
  %w2_s_g  = lshr i32 %sw2_g, %sc_sh
  %w2_n_g  = lshr i32 %w2_s_g, 8
  %b0l_g   = and i32 %w2_s_g, 15
  %b0h_g   = lshr i32 %w2_s_g, 4
  %b0hm_g  = and i32 %b0h_g, 15
  %b1l_g   = and i32 %w2_n_g, 15
  %b1h_g   = lshr i32 %w2_n_g, 4
  %b1hm_g  = and i32 %b1h_g, 15
  %s0_hi_g = lshr i32 %s0_lo_g, 2
  %s0_hm_g = and i32 %s0_hi_g, 48
  %s0_b_g  = or i32 %b0l_g, %s0_hm_g
  %s1_hi_g = lshr i32 %s1_lo_g, 2
  %s1_hm_g = and i32 %s1_hi_g, 48
  %s1_b_g  = or i32 %b1l_g, %s1_hm_g
  %m0_hi_g = lshr i32 %m0_lo_g, 2
  %m0_hm_g = and i32 %m0_hi_g, 48
  %m0_b_g  = or i32 %b0hm_g, %m0_hm_g
  %m1_hi_g = lshr i32 %m1_lo_g, 2
  %m1_hm_g = and i32 %m1_hi_g, 48
  %m1_b_g  = or i32 %b1hm_g, %m1_hm_g
  %sc0_g   = select i1 %is_hi_grp, i32 %s0_b_g, i32 %s0_a_g
  %sc1_g   = select i1 %is_hi_grp, i32 %s1_b_g, i32 %s1_a_g
  %mn0_g   = select i1 %is_hi_grp, i32 %m0_b_g, i32 %m0_a_g
  %mn1_g   = select i1 %is_hi_grp, i32 %m1_b_g, i32 %m1_a_g
  %sc0f_g  = uitofp i32 %sc0_g to float
  %sc1f_g  = uitofp i32 %sc1_g to float
  %mn0f_g  = uitofp i32 %mn0_g to float
  %mn1f_g  = uitofp i32 %mn1_g to float
  %dd0_g   = fmul float %d_g, %sc0f_g
  %dd1_g   = fmul float %d_g, %sc1f_g
  %mm0_g   = fmul float %dmin_g, %mn0f_g
  %mm1_g   = fmul float %dmin_g, %mn1f_g
  %nmm0_g  = fneg float %mm0_g
  %nmm1_g  = fneg float %mm1_g
  %q0i_0_g = and i32 %qsw_g, 15
  %q1r_0_g = lshr i32 %qsw_g, 4
  %h0i_0_g = and i32 %qhs_g, 1
  %h1r_0_g = lshr i32 %qhs_g, 1
  %q1i_0_g = and i32 %q1r_0_g, 15
  %h1i_0_g = and i32 %h1r_0_g, 1
  %h0s_0_g = shl i32 %h0i_0_g, 4
  %h1s_0_g = shl i32 %h1i_0_g, 4
  %v0_0_g  = or i32 %q0i_0_g, %h0s_0_g
  %v1_0_g  = or i32 %q1i_0_g, %h1s_0_g
  %f0_0_g  = uitofp i32 %v0_0_g to float
  %f1_0_g  = uitofp i32 %v1_0_g to float
  %qr_1_g  = lshr i32 %qsw_g, 8
  %q0i_1_g = and i32 %qr_1_g, 15
  %q1r_1_g = lshr i32 %qr_1_g, 4
  %hr_1_g  = lshr i32 %qhs_g, 8
  %h0i_1_g = and i32 %hr_1_g, 1
  %h1r_1_g = lshr i32 %hr_1_g, 1
  %q1i_1_g = and i32 %q1r_1_g, 15
  %h1i_1_g = and i32 %h1r_1_g, 1
  %h0s_1_g = shl i32 %h0i_1_g, 4
  %h1s_1_g = shl i32 %h1i_1_g, 4
  %v0_1_g  = or i32 %q0i_1_g, %h0s_1_g
  %v1_1_g  = or i32 %q1i_1_g, %h1s_1_g
  %f0_1_g  = uitofp i32 %v0_1_g to float
  %f1_1_g  = uitofp i32 %v1_1_g to float
  %qr_2_g  = lshr i32 %qsw_g, 16
  %q0i_2_g = and i32 %qr_2_g, 15
  %q1r_2_g = lshr i32 %qr_2_g, 4
  %hr_2_g  = lshr i32 %qhs_g, 16
  %h0i_2_g = and i32 %hr_2_g, 1
  %h1r_2_g = lshr i32 %hr_2_g, 1
  %q1i_2_g = and i32 %q1r_2_g, 15
  %h1i_2_g = and i32 %h1r_2_g, 1
  %h0s_2_g = shl i32 %h0i_2_g, 4
  %h1s_2_g = shl i32 %h1i_2_g, 4
  %v0_2_g  = or i32 %q0i_2_g, %h0s_2_g
  %v1_2_g  = or i32 %q1i_2_g, %h1s_2_g
  %f0_2_g  = uitofp i32 %v0_2_g to float
  %f1_2_g  = uitofp i32 %v1_2_g to float
  %qr_3_g  = lshr i32 %qsw_g, 24
  %q0i_3_g = and i32 %qr_3_g, 15
  %q1r_3_g = lshr i32 %qr_3_g, 4
  %hr_3_g  = lshr i32 %qhs_g, 24
  %h0i_3_g = and i32 %hr_3_g, 1
  %h1r_3_g = lshr i32 %hr_3_g, 1
  %q1i_3_g = and i32 %q1r_3_g, 15
  %h1i_3_g = and i32 %h1r_3_g, 1
  %h0s_3_g = shl i32 %h0i_3_g, 4
  %h1s_3_g = shl i32 %h1i_3_g, 4
  %v0_3_g  = or i32 %q0i_3_g, %h0s_3_g
  %v1_3_g  = or i32 %q1i_3_g, %h1s_3_g
  %f0_3_g  = uitofp i32 %v0_3_g to float
  %f1_3_g  = uitofp i32 %v1_3_g to float
  %px0_0 = getelementptr inbounds float, ptr addrspace(1) %xb0, i64 %kb64
  %px1_0 = getelementptr inbounds float, ptr addrspace(1) %px0_0, i64 32
  %xv0_0 = load <4 x float>, ptr addrspace(1) %px0_0, align 16
  %xv1_0 = load <4 x float>, ptr addrspace(1) %px1_0, align 16
  %x0_0_0 = extractelement <4 x float> %xv0_0, i32 0
  %x0_1_0 = extractelement <4 x float> %xv0_0, i32 1
  %x0_2_0 = extractelement <4 x float> %xv0_0, i32 2
  %x0_3_0 = extractelement <4 x float> %xv0_0, i32 3
  %x1_0_0 = extractelement <4 x float> %xv1_0, i32 0
  %x1_1_0 = extractelement <4 x float> %xv1_0, i32 1
  %x1_2_0 = extractelement <4 x float> %xv1_0, i32 2
  %x1_3_0 = extractelement <4 x float> %xv1_0, i32 3
  %s0a_0  = fadd float %x0_0_0, %x0_1_0
  %s0b_0  = fadd float %x0_2_0, %x0_3_0
  %sx0_0  = fadd float %s0a_0, %s0b_0
  %s1a_0  = fadd float %x1_0_0, %x1_1_0
  %s1b_0  = fadd float %x1_2_0, %x1_3_0
  %sx1_0  = fadd float %s1a_0, %s1b_0
  %p0a_0_g = fmul float %f0_0_g, %x0_0_0
  %p0b_0_g = fmul float %f0_1_g, %x0_1_0
  %p0c_0_g = call float @llvm.fma.f32(float %f0_2_g, float %x0_2_0, float %p0a_0_g)
  %p0d_0_g = call float @llvm.fma.f32(float %f0_3_g, float %x0_3_0, float %p0b_0_g)
  %dq0_0_g = fadd float %p0c_0_g, %p0d_0_g
  %p1a_0_g = fmul float %f1_0_g, %x1_0_0
  %p1b_0_g = fmul float %f1_1_g, %x1_1_0
  %p1c_0_g = call float @llvm.fma.f32(float %f1_2_g, float %x1_2_0, float %p1a_0_g)
  %p1d_0_g = call float @llvm.fma.f32(float %f1_3_g, float %x1_3_0, float %p1b_0_g)
  %dq1_0_g = fadd float %p1c_0_g, %p1d_0_g
  %t0_0_g  = call float @llvm.fma.f32(float %dd0_g, float %dq0_0_g, float %ag0)
  %t1_0_g  = call float @llvm.fma.f32(float %nmm0_g, float %sx0_0, float %t0_0_g)
  %t2_0_g  = call float @llvm.fma.f32(float %dd1_g, float %dq1_0_g, float %t1_0_g)
  %ag0_n = call float @llvm.fma.f32(float %nmm1_g, float %sx1_0, float %t2_0_g)
  %px0_1 = getelementptr inbounds float, ptr addrspace(1) %xb1, i64 %kb64
  %px1_1 = getelementptr inbounds float, ptr addrspace(1) %px0_1, i64 32
  %xv0_1 = load <4 x float>, ptr addrspace(1) %px0_1, align 16
  %xv1_1 = load <4 x float>, ptr addrspace(1) %px1_1, align 16
  %x0_0_1 = extractelement <4 x float> %xv0_1, i32 0
  %x0_1_1 = extractelement <4 x float> %xv0_1, i32 1
  %x0_2_1 = extractelement <4 x float> %xv0_1, i32 2
  %x0_3_1 = extractelement <4 x float> %xv0_1, i32 3
  %x1_0_1 = extractelement <4 x float> %xv1_1, i32 0
  %x1_1_1 = extractelement <4 x float> %xv1_1, i32 1
  %x1_2_1 = extractelement <4 x float> %xv1_1, i32 2
  %x1_3_1 = extractelement <4 x float> %xv1_1, i32 3
  %s0a_1  = fadd float %x0_0_1, %x0_1_1
  %s0b_1  = fadd float %x0_2_1, %x0_3_1
  %sx0_1  = fadd float %s0a_1, %s0b_1
  %s1a_1  = fadd float %x1_0_1, %x1_1_1
  %s1b_1  = fadd float %x1_2_1, %x1_3_1
  %sx1_1  = fadd float %s1a_1, %s1b_1
  %p0a_1_g = fmul float %f0_0_g, %x0_0_1
  %p0b_1_g = fmul float %f0_1_g, %x0_1_1
  %p0c_1_g = call float @llvm.fma.f32(float %f0_2_g, float %x0_2_1, float %p0a_1_g)
  %p0d_1_g = call float @llvm.fma.f32(float %f0_3_g, float %x0_3_1, float %p0b_1_g)
  %dq0_1_g = fadd float %p0c_1_g, %p0d_1_g
  %p1a_1_g = fmul float %f1_0_g, %x1_0_1
  %p1b_1_g = fmul float %f1_1_g, %x1_1_1
  %p1c_1_g = call float @llvm.fma.f32(float %f1_2_g, float %x1_2_1, float %p1a_1_g)
  %p1d_1_g = call float @llvm.fma.f32(float %f1_3_g, float %x1_3_1, float %p1b_1_g)
  %dq1_1_g = fadd float %p1c_1_g, %p1d_1_g
  %t0_1_g  = call float @llvm.fma.f32(float %dd0_g, float %dq0_1_g, float %ag1)
  %t1_1_g  = call float @llvm.fma.f32(float %nmm0_g, float %sx0_1, float %t0_1_g)
  %t2_1_g  = call float @llvm.fma.f32(float %dd1_g, float %dq1_1_g, float %t1_1_g)
  %ag1_n = call float @llvm.fma.f32(float %nmm1_g, float %sx1_1, float %t2_1_g)
  %px0_2 = getelementptr inbounds float, ptr addrspace(1) %xb2, i64 %kb64
  %px1_2 = getelementptr inbounds float, ptr addrspace(1) %px0_2, i64 32
  %xv0_2 = load <4 x float>, ptr addrspace(1) %px0_2, align 16
  %xv1_2 = load <4 x float>, ptr addrspace(1) %px1_2, align 16
  %x0_0_2 = extractelement <4 x float> %xv0_2, i32 0
  %x0_1_2 = extractelement <4 x float> %xv0_2, i32 1
  %x0_2_2 = extractelement <4 x float> %xv0_2, i32 2
  %x0_3_2 = extractelement <4 x float> %xv0_2, i32 3
  %x1_0_2 = extractelement <4 x float> %xv1_2, i32 0
  %x1_1_2 = extractelement <4 x float> %xv1_2, i32 1
  %x1_2_2 = extractelement <4 x float> %xv1_2, i32 2
  %x1_3_2 = extractelement <4 x float> %xv1_2, i32 3
  %s0a_2  = fadd float %x0_0_2, %x0_1_2
  %s0b_2  = fadd float %x0_2_2, %x0_3_2
  %sx0_2  = fadd float %s0a_2, %s0b_2
  %s1a_2  = fadd float %x1_0_2, %x1_1_2
  %s1b_2  = fadd float %x1_2_2, %x1_3_2
  %sx1_2  = fadd float %s1a_2, %s1b_2
  %p0a_2_g = fmul float %f0_0_g, %x0_0_2
  %p0b_2_g = fmul float %f0_1_g, %x0_1_2
  %p0c_2_g = call float @llvm.fma.f32(float %f0_2_g, float %x0_2_2, float %p0a_2_g)
  %p0d_2_g = call float @llvm.fma.f32(float %f0_3_g, float %x0_3_2, float %p0b_2_g)
  %dq0_2_g = fadd float %p0c_2_g, %p0d_2_g
  %p1a_2_g = fmul float %f1_0_g, %x1_0_2
  %p1b_2_g = fmul float %f1_1_g, %x1_1_2
  %p1c_2_g = call float @llvm.fma.f32(float %f1_2_g, float %x1_2_2, float %p1a_2_g)
  %p1d_2_g = call float @llvm.fma.f32(float %f1_3_g, float %x1_3_2, float %p1b_2_g)
  %dq1_2_g = fadd float %p1c_2_g, %p1d_2_g
  %t0_2_g  = call float @llvm.fma.f32(float %dd0_g, float %dq0_2_g, float %ag2)
  %t1_2_g  = call float @llvm.fma.f32(float %nmm0_g, float %sx0_2, float %t0_2_g)
  %t2_2_g  = call float @llvm.fma.f32(float %dd1_g, float %dq1_2_g, float %t1_2_g)
  %ag2_n = call float @llvm.fma.f32(float %nmm1_g, float %sx1_2, float %t2_2_g)
  %px0_3 = getelementptr inbounds float, ptr addrspace(1) %xb3, i64 %kb64
  %px1_3 = getelementptr inbounds float, ptr addrspace(1) %px0_3, i64 32
  %xv0_3 = load <4 x float>, ptr addrspace(1) %px0_3, align 16
  %xv1_3 = load <4 x float>, ptr addrspace(1) %px1_3, align 16
  %x0_0_3 = extractelement <4 x float> %xv0_3, i32 0
  %x0_1_3 = extractelement <4 x float> %xv0_3, i32 1
  %x0_2_3 = extractelement <4 x float> %xv0_3, i32 2
  %x0_3_3 = extractelement <4 x float> %xv0_3, i32 3
  %x1_0_3 = extractelement <4 x float> %xv1_3, i32 0
  %x1_1_3 = extractelement <4 x float> %xv1_3, i32 1
  %x1_2_3 = extractelement <4 x float> %xv1_3, i32 2
  %x1_3_3 = extractelement <4 x float> %xv1_3, i32 3
  %s0a_3  = fadd float %x0_0_3, %x0_1_3
  %s0b_3  = fadd float %x0_2_3, %x0_3_3
  %sx0_3  = fadd float %s0a_3, %s0b_3
  %s1a_3  = fadd float %x1_0_3, %x1_1_3
  %s1b_3  = fadd float %x1_2_3, %x1_3_3
  %sx1_3  = fadd float %s1a_3, %s1b_3
  %p0a_3_g = fmul float %f0_0_g, %x0_0_3
  %p0b_3_g = fmul float %f0_1_g, %x0_1_3
  %p0c_3_g = call float @llvm.fma.f32(float %f0_2_g, float %x0_2_3, float %p0a_3_g)
  %p0d_3_g = call float @llvm.fma.f32(float %f0_3_g, float %x0_3_3, float %p0b_3_g)
  %dq0_3_g = fadd float %p0c_3_g, %p0d_3_g
  %p1a_3_g = fmul float %f1_0_g, %x1_0_3
  %p1b_3_g = fmul float %f1_1_g, %x1_1_3
  %p1c_3_g = call float @llvm.fma.f32(float %f1_2_g, float %x1_2_3, float %p1a_3_g)
  %p1d_3_g = call float @llvm.fma.f32(float %f1_3_g, float %x1_3_3, float %p1b_3_g)
  %dq1_3_g = fadd float %p1c_3_g, %p1d_3_g
  %t0_3_g  = call float @llvm.fma.f32(float %dd0_g, float %dq0_3_g, float %ag3)
  %t1_3_g  = call float @llvm.fma.f32(float %nmm0_g, float %sx0_3, float %t0_3_g)
  %t2_3_g  = call float @llvm.fma.f32(float %dd1_g, float %dq1_3_g, float %t1_3_g)
  %ag3_n = call float @llvm.fma.f32(float %nmm1_g, float %sx1_3, float %t2_3_g)
  %px0_4 = getelementptr inbounds float, ptr addrspace(1) %xb4, i64 %kb64
  %px1_4 = getelementptr inbounds float, ptr addrspace(1) %px0_4, i64 32
  %xv0_4 = load <4 x float>, ptr addrspace(1) %px0_4, align 16
  %xv1_4 = load <4 x float>, ptr addrspace(1) %px1_4, align 16
  %x0_0_4 = extractelement <4 x float> %xv0_4, i32 0
  %x0_1_4 = extractelement <4 x float> %xv0_4, i32 1
  %x0_2_4 = extractelement <4 x float> %xv0_4, i32 2
  %x0_3_4 = extractelement <4 x float> %xv0_4, i32 3
  %x1_0_4 = extractelement <4 x float> %xv1_4, i32 0
  %x1_1_4 = extractelement <4 x float> %xv1_4, i32 1
  %x1_2_4 = extractelement <4 x float> %xv1_4, i32 2
  %x1_3_4 = extractelement <4 x float> %xv1_4, i32 3
  %s0a_4  = fadd float %x0_0_4, %x0_1_4
  %s0b_4  = fadd float %x0_2_4, %x0_3_4
  %sx0_4  = fadd float %s0a_4, %s0b_4
  %s1a_4  = fadd float %x1_0_4, %x1_1_4
  %s1b_4  = fadd float %x1_2_4, %x1_3_4
  %sx1_4  = fadd float %s1a_4, %s1b_4
  %p0a_4_g = fmul float %f0_0_g, %x0_0_4
  %p0b_4_g = fmul float %f0_1_g, %x0_1_4
  %p0c_4_g = call float @llvm.fma.f32(float %f0_2_g, float %x0_2_4, float %p0a_4_g)
  %p0d_4_g = call float @llvm.fma.f32(float %f0_3_g, float %x0_3_4, float %p0b_4_g)
  %dq0_4_g = fadd float %p0c_4_g, %p0d_4_g
  %p1a_4_g = fmul float %f1_0_g, %x1_0_4
  %p1b_4_g = fmul float %f1_1_g, %x1_1_4
  %p1c_4_g = call float @llvm.fma.f32(float %f1_2_g, float %x1_2_4, float %p1a_4_g)
  %p1d_4_g = call float @llvm.fma.f32(float %f1_3_g, float %x1_3_4, float %p1b_4_g)
  %dq1_4_g = fadd float %p1c_4_g, %p1d_4_g
  %t0_4_g  = call float @llvm.fma.f32(float %dd0_g, float %dq0_4_g, float %ag4)
  %t1_4_g  = call float @llvm.fma.f32(float %nmm0_g, float %sx0_4, float %t0_4_g)
  %t2_4_g  = call float @llvm.fma.f32(float %dd1_g, float %dq1_4_g, float %t1_4_g)
  %ag4_n = call float @llvm.fma.f32(float %nmm1_g, float %sx1_4, float %t2_4_g)
  %d_u    = call float @w4_load_f16(ptr addrspace(1) %blku)
  %pdm_u  = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 2
  %dmin_u = call float @w4_load_f16(ptr addrspace(1) %pdm_u)
  %psc0_u = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 4
  %psc1_u = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 8
  %psc2_u = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 12
  %sw0_u  = load i32, ptr addrspace(1) %psc0_u, align 4
  %sw1_u  = load i32, ptr addrspace(1) %psc1_u, align 4
  %sw2_u  = load i32, ptr addrspace(1) %psc2_u, align 4
  %pqs_u  = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 %qs_bo64
  %qsw_u  = load i32, ptr addrspace(1) %pqs_u, align 4
  %pqh_u  = getelementptr inbounds i8, ptr addrspace(1) %blku, i64 %qh_bo64
  %qhw_u  = load i32, ptr addrspace(1) %pqh_u, align 4
  %qhs_u  = lshr i32 %qhw_u, %qh_sh
  %s0_lo_u = lshr i32 %sw0_u, %sc_sh
  %s1_lo_u = lshr i32 %s0_lo_u, 8
  %m0_lo_u = lshr i32 %sw1_u, %sc_sh
  %m1_lo_u = lshr i32 %m0_lo_u, 8
  %s0_a_u  = and i32 %s0_lo_u, 63
  %s1_a_u  = and i32 %s1_lo_u, 63
  %m0_a_u  = and i32 %m0_lo_u, 63
  %m1_a_u  = and i32 %m1_lo_u, 63
  %w2_s_u  = lshr i32 %sw2_u, %sc_sh
  %w2_n_u  = lshr i32 %w2_s_u, 8
  %b0l_u   = and i32 %w2_s_u, 15
  %b0h_u   = lshr i32 %w2_s_u, 4
  %b0hm_u  = and i32 %b0h_u, 15
  %b1l_u   = and i32 %w2_n_u, 15
  %b1h_u   = lshr i32 %w2_n_u, 4
  %b1hm_u  = and i32 %b1h_u, 15
  %s0_hi_u = lshr i32 %s0_lo_u, 2
  %s0_hm_u = and i32 %s0_hi_u, 48
  %s0_b_u  = or i32 %b0l_u, %s0_hm_u
  %s1_hi_u = lshr i32 %s1_lo_u, 2
  %s1_hm_u = and i32 %s1_hi_u, 48
  %s1_b_u  = or i32 %b1l_u, %s1_hm_u
  %m0_hi_u = lshr i32 %m0_lo_u, 2
  %m0_hm_u = and i32 %m0_hi_u, 48
  %m0_b_u  = or i32 %b0hm_u, %m0_hm_u
  %m1_hi_u = lshr i32 %m1_lo_u, 2
  %m1_hm_u = and i32 %m1_hi_u, 48
  %m1_b_u  = or i32 %b1hm_u, %m1_hm_u
  %sc0_u   = select i1 %is_hi_grp, i32 %s0_b_u, i32 %s0_a_u
  %sc1_u   = select i1 %is_hi_grp, i32 %s1_b_u, i32 %s1_a_u
  %mn0_u   = select i1 %is_hi_grp, i32 %m0_b_u, i32 %m0_a_u
  %mn1_u   = select i1 %is_hi_grp, i32 %m1_b_u, i32 %m1_a_u
  %sc0f_u  = uitofp i32 %sc0_u to float
  %sc1f_u  = uitofp i32 %sc1_u to float
  %mn0f_u  = uitofp i32 %mn0_u to float
  %mn1f_u  = uitofp i32 %mn1_u to float
  %dd0_u   = fmul float %d_u, %sc0f_u
  %dd1_u   = fmul float %d_u, %sc1f_u
  %mm0_u   = fmul float %dmin_u, %mn0f_u
  %mm1_u   = fmul float %dmin_u, %mn1f_u
  %nmm0_u  = fneg float %mm0_u
  %nmm1_u  = fneg float %mm1_u
  %q0i_0_u = and i32 %qsw_u, 15
  %q1r_0_u = lshr i32 %qsw_u, 4
  %h0i_0_u = and i32 %qhs_u, 1
  %h1r_0_u = lshr i32 %qhs_u, 1
  %q1i_0_u = and i32 %q1r_0_u, 15
  %h1i_0_u = and i32 %h1r_0_u, 1
  %h0s_0_u = shl i32 %h0i_0_u, 4
  %h1s_0_u = shl i32 %h1i_0_u, 4
  %v0_0_u  = or i32 %q0i_0_u, %h0s_0_u
  %v1_0_u  = or i32 %q1i_0_u, %h1s_0_u
  %f0_0_u  = uitofp i32 %v0_0_u to float
  %f1_0_u  = uitofp i32 %v1_0_u to float
  %qr_1_u  = lshr i32 %qsw_u, 8
  %q0i_1_u = and i32 %qr_1_u, 15
  %q1r_1_u = lshr i32 %qr_1_u, 4
  %hr_1_u  = lshr i32 %qhs_u, 8
  %h0i_1_u = and i32 %hr_1_u, 1
  %h1r_1_u = lshr i32 %hr_1_u, 1
  %q1i_1_u = and i32 %q1r_1_u, 15
  %h1i_1_u = and i32 %h1r_1_u, 1
  %h0s_1_u = shl i32 %h0i_1_u, 4
  %h1s_1_u = shl i32 %h1i_1_u, 4
  %v0_1_u  = or i32 %q0i_1_u, %h0s_1_u
  %v1_1_u  = or i32 %q1i_1_u, %h1s_1_u
  %f0_1_u  = uitofp i32 %v0_1_u to float
  %f1_1_u  = uitofp i32 %v1_1_u to float
  %qr_2_u  = lshr i32 %qsw_u, 16
  %q0i_2_u = and i32 %qr_2_u, 15
  %q1r_2_u = lshr i32 %qr_2_u, 4
  %hr_2_u  = lshr i32 %qhs_u, 16
  %h0i_2_u = and i32 %hr_2_u, 1
  %h1r_2_u = lshr i32 %hr_2_u, 1
  %q1i_2_u = and i32 %q1r_2_u, 15
  %h1i_2_u = and i32 %h1r_2_u, 1
  %h0s_2_u = shl i32 %h0i_2_u, 4
  %h1s_2_u = shl i32 %h1i_2_u, 4
  %v0_2_u  = or i32 %q0i_2_u, %h0s_2_u
  %v1_2_u  = or i32 %q1i_2_u, %h1s_2_u
  %f0_2_u  = uitofp i32 %v0_2_u to float
  %f1_2_u  = uitofp i32 %v1_2_u to float
  %qr_3_u  = lshr i32 %qsw_u, 24
  %q0i_3_u = and i32 %qr_3_u, 15
  %q1r_3_u = lshr i32 %qr_3_u, 4
  %hr_3_u  = lshr i32 %qhs_u, 24
  %h0i_3_u = and i32 %hr_3_u, 1
  %h1r_3_u = lshr i32 %hr_3_u, 1
  %q1i_3_u = and i32 %q1r_3_u, 15
  %h1i_3_u = and i32 %h1r_3_u, 1
  %h0s_3_u = shl i32 %h0i_3_u, 4
  %h1s_3_u = shl i32 %h1i_3_u, 4
  %v0_3_u  = or i32 %q0i_3_u, %h0s_3_u
  %v1_3_u  = or i32 %q1i_3_u, %h1s_3_u
  %f0_3_u  = uitofp i32 %v0_3_u to float
  %f1_3_u  = uitofp i32 %v1_3_u to float
  %p0a_0_u = fmul float %f0_0_u, %x0_0_0
  %p0b_0_u = fmul float %f0_1_u, %x0_1_0
  %p0c_0_u = call float @llvm.fma.f32(float %f0_2_u, float %x0_2_0, float %p0a_0_u)
  %p0d_0_u = call float @llvm.fma.f32(float %f0_3_u, float %x0_3_0, float %p0b_0_u)
  %dq0_0_u = fadd float %p0c_0_u, %p0d_0_u
  %p1a_0_u = fmul float %f1_0_u, %x1_0_0
  %p1b_0_u = fmul float %f1_1_u, %x1_1_0
  %p1c_0_u = call float @llvm.fma.f32(float %f1_2_u, float %x1_2_0, float %p1a_0_u)
  %p1d_0_u = call float @llvm.fma.f32(float %f1_3_u, float %x1_3_0, float %p1b_0_u)
  %dq1_0_u = fadd float %p1c_0_u, %p1d_0_u
  %t0_0_u  = call float @llvm.fma.f32(float %dd0_u, float %dq0_0_u, float %au0)
  %t1_0_u  = call float @llvm.fma.f32(float %nmm0_u, float %sx0_0, float %t0_0_u)
  %t2_0_u  = call float @llvm.fma.f32(float %dd1_u, float %dq1_0_u, float %t1_0_u)
  %au0_n = call float @llvm.fma.f32(float %nmm1_u, float %sx1_0, float %t2_0_u)
  %p0a_1_u = fmul float %f0_0_u, %x0_0_1
  %p0b_1_u = fmul float %f0_1_u, %x0_1_1
  %p0c_1_u = call float @llvm.fma.f32(float %f0_2_u, float %x0_2_1, float %p0a_1_u)
  %p0d_1_u = call float @llvm.fma.f32(float %f0_3_u, float %x0_3_1, float %p0b_1_u)
  %dq0_1_u = fadd float %p0c_1_u, %p0d_1_u
  %p1a_1_u = fmul float %f1_0_u, %x1_0_1
  %p1b_1_u = fmul float %f1_1_u, %x1_1_1
  %p1c_1_u = call float @llvm.fma.f32(float %f1_2_u, float %x1_2_1, float %p1a_1_u)
  %p1d_1_u = call float @llvm.fma.f32(float %f1_3_u, float %x1_3_1, float %p1b_1_u)
  %dq1_1_u = fadd float %p1c_1_u, %p1d_1_u
  %t0_1_u  = call float @llvm.fma.f32(float %dd0_u, float %dq0_1_u, float %au1)
  %t1_1_u  = call float @llvm.fma.f32(float %nmm0_u, float %sx0_1, float %t0_1_u)
  %t2_1_u  = call float @llvm.fma.f32(float %dd1_u, float %dq1_1_u, float %t1_1_u)
  %au1_n = call float @llvm.fma.f32(float %nmm1_u, float %sx1_1, float %t2_1_u)
  %p0a_2_u = fmul float %f0_0_u, %x0_0_2
  %p0b_2_u = fmul float %f0_1_u, %x0_1_2
  %p0c_2_u = call float @llvm.fma.f32(float %f0_2_u, float %x0_2_2, float %p0a_2_u)
  %p0d_2_u = call float @llvm.fma.f32(float %f0_3_u, float %x0_3_2, float %p0b_2_u)
  %dq0_2_u = fadd float %p0c_2_u, %p0d_2_u
  %p1a_2_u = fmul float %f1_0_u, %x1_0_2
  %p1b_2_u = fmul float %f1_1_u, %x1_1_2
  %p1c_2_u = call float @llvm.fma.f32(float %f1_2_u, float %x1_2_2, float %p1a_2_u)
  %p1d_2_u = call float @llvm.fma.f32(float %f1_3_u, float %x1_3_2, float %p1b_2_u)
  %dq1_2_u = fadd float %p1c_2_u, %p1d_2_u
  %t0_2_u  = call float @llvm.fma.f32(float %dd0_u, float %dq0_2_u, float %au2)
  %t1_2_u  = call float @llvm.fma.f32(float %nmm0_u, float %sx0_2, float %t0_2_u)
  %t2_2_u  = call float @llvm.fma.f32(float %dd1_u, float %dq1_2_u, float %t1_2_u)
  %au2_n = call float @llvm.fma.f32(float %nmm1_u, float %sx1_2, float %t2_2_u)
  %p0a_3_u = fmul float %f0_0_u, %x0_0_3
  %p0b_3_u = fmul float %f0_1_u, %x0_1_3
  %p0c_3_u = call float @llvm.fma.f32(float %f0_2_u, float %x0_2_3, float %p0a_3_u)
  %p0d_3_u = call float @llvm.fma.f32(float %f0_3_u, float %x0_3_3, float %p0b_3_u)
  %dq0_3_u = fadd float %p0c_3_u, %p0d_3_u
  %p1a_3_u = fmul float %f1_0_u, %x1_0_3
  %p1b_3_u = fmul float %f1_1_u, %x1_1_3
  %p1c_3_u = call float @llvm.fma.f32(float %f1_2_u, float %x1_2_3, float %p1a_3_u)
  %p1d_3_u = call float @llvm.fma.f32(float %f1_3_u, float %x1_3_3, float %p1b_3_u)
  %dq1_3_u = fadd float %p1c_3_u, %p1d_3_u
  %t0_3_u  = call float @llvm.fma.f32(float %dd0_u, float %dq0_3_u, float %au3)
  %t1_3_u  = call float @llvm.fma.f32(float %nmm0_u, float %sx0_3, float %t0_3_u)
  %t2_3_u  = call float @llvm.fma.f32(float %dd1_u, float %dq1_3_u, float %t1_3_u)
  %au3_n = call float @llvm.fma.f32(float %nmm1_u, float %sx1_3, float %t2_3_u)
  %p0a_4_u = fmul float %f0_0_u, %x0_0_4
  %p0b_4_u = fmul float %f0_1_u, %x0_1_4
  %p0c_4_u = call float @llvm.fma.f32(float %f0_2_u, float %x0_2_4, float %p0a_4_u)
  %p0d_4_u = call float @llvm.fma.f32(float %f0_3_u, float %x0_3_4, float %p0b_4_u)
  %dq0_4_u = fadd float %p0c_4_u, %p0d_4_u
  %p1a_4_u = fmul float %f1_0_u, %x1_0_4
  %p1b_4_u = fmul float %f1_1_u, %x1_1_4
  %p1c_4_u = call float @llvm.fma.f32(float %f1_2_u, float %x1_2_4, float %p1a_4_u)
  %p1d_4_u = call float @llvm.fma.f32(float %f1_3_u, float %x1_3_4, float %p1b_4_u)
  %dq1_4_u = fadd float %p1c_4_u, %p1d_4_u
  %t0_4_u  = call float @llvm.fma.f32(float %dd0_u, float %dq0_4_u, float %au4)
  %t1_4_u  = call float @llvm.fma.f32(float %nmm0_u, float %sx0_4, float %t0_4_u)
  %t2_4_u  = call float @llvm.fma.f32(float %dd1_u, float %dq1_4_u, float %t1_4_u)
  %au4_n = call float @llvm.fma.f32(float %nmm1_u, float %sx1_4, float %t2_4_u)
  %bi_n = add i32 %bi, 1
  %more = icmp ult i32 %bi_n, %nb
  br i1 %more, label %loop, label %reduce

reduce:
  %sg0 = call float @w4_wave32_sum(float %ag0_n)
  %su0 = call float @w4_wave32_sum(float %au0_n)
  %sg1 = call float @w4_wave32_sum(float %ag1_n)
  %su1 = call float @w4_wave32_sum(float %au1_n)
  %sg2 = call float @w4_wave32_sum(float %ag2_n)
  %su2 = call float @w4_wave32_sum(float %au2_n)
  %sg3 = call float @w4_wave32_sum(float %ag3_n)
  %su3 = call float @w4_wave32_sum(float %au3_n)
  %sg4 = call float @w4_wave32_sum(float %ag4_n)
  %su4 = call float @w4_wave32_sum(float %au4_n)
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %store, label %exit

store:
  br i1 %cb0, label %sb0, label %exit
sb0:
  %r0  = call float @w7_swiglu_clamp(float %sg0, float %su0, float %limit)
  %mo0 = mul i64 0, %M64
  %mi0 = add i64 %mo0, %row64
  %pm0 = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi0
  store float %r0, ptr addrspace(1) %pm0, align 4
  br i1 %cb1, label %sb1, label %exit
sb1:
  %r1  = call float @w7_swiglu_clamp(float %sg1, float %su1, float %limit)
  %mo1 = mul i64 1, %M64
  %mi1 = add i64 %mo1, %row64
  %pm1 = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi1
  store float %r1, ptr addrspace(1) %pm1, align 4
  br i1 %cb2, label %sb2, label %exit
sb2:
  %r2  = call float @w7_swiglu_clamp(float %sg2, float %su2, float %limit)
  %mo2 = mul i64 2, %M64
  %mi2 = add i64 %mo2, %row64
  %pm2 = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi2
  store float %r2, ptr addrspace(1) %pm2, align 4
  br i1 %cb3, label %sb3, label %exit
sb3:
  %r3  = call float @w7_swiglu_clamp(float %sg3, float %su3, float %limit)
  %mo3 = mul i64 3, %M64
  %mi3 = add i64 %mo3, %row64
  %pm3 = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi3
  store float %r3, ptr addrspace(1) %pm3, align 4
  br i1 %cb4, label %sb4, label %exit
sb4:
  %r4  = call float @w7_swiglu_clamp(float %sg4, float %su4, float %limit)
  %mo4 = mul i64 4, %M64
  %mi4 = add i64 %mo4, %row64
  %pm4 = getelementptr inbounds float, ptr addrspace(1) %mid, i64 %mi4
  store float %r4, ptr addrspace(1) %pm4, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_dspark_markov_step_w32 — On-GPU Zero-Flush Markov W1 Gather + Conf Sigmoid!
; Single WG of 256 threads (8 waves).
; Reads prev_tok = (step==0 ? anchor_tok : prev_tok_ptr[step-1]),
; decodes markov_w1[prev_tok, 0..255] (is_f16 ? F16 : BF16) -> d_markov_x[0..255],
; and if conf_proj != null computes sigmoid(dot(conf_proj[0..D-1], norm_b[step]) +
; dot(conf_proj[D..D+255], d_markov_x) + conf_bias) -> conf_out[step]!
; ============================================================================
define amdgpu_kernel void @ds41_dspark_markov_step_w32(
    ptr addrspace(1) noalias readonly %markov_w1,
    ptr addrspace(1) noalias readonly %conf_proj,
    ptr addrspace(1) noalias readonly %norm_b,
    ptr addrspace(1) noalias readonly %prev_tok_arr,
    ptr addrspace(1) noalias %d_markov_x,
    ptr addrspace(1) noalias %conf_out,
    i32 %D, i32 %n_vocab, i32 %step, i32 %anchor_tok, i32 %is_f16, float %conf_bias) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %is0  = icmp eq i32 %step, 0
  br i1 %is0, label %use_anc, label %ld_prev

use_anc:
  br label %got_tok

ld_prev:
  %sm1  = sub i32 %step, 1
  %sm64 = zext i32 %sm1 to i64
  %ptp  = getelementptr inbounds i32, ptr addrspace(1) %prev_tok_arr, i64 %sm64
  %ptv  = load i32, ptr addrspace(1) %ptp, align 4
  br label %got_tok

got_tok:
  %tok_r = phi i32 [ %anchor_tok, %use_anc ], [ %ptv, %ld_prev ]
  %ok_t  = icmp ult i32 %tok_r, %n_vocab
  %tok   = select i1 %ok_t, i32 %tok_r, i32 0
  %tok64 = zext i32 %tok to i64
  %tid64 = zext i32 %tid to i64
  %row0  = shl i64 %tok64, 8
  %idx   = add i64 %row0, %tid64
  %pw1   = getelementptr inbounds i16, ptr addrspace(1) %markov_w1, i64 %idx
  %raw16 = load i16, ptr addrspace(1) %pw1, align 2
  %f16f  = icmp ne i32 %is_f16, 0
  br i1 %f16f, label %dec_f16, label %dec_bf16

dec_f16:
  %h16   = bitcast i16 %raw16 to half
  %vf16  = fpext half %h16 to float
  br label %st_mx

dec_bf16:
  %u32   = zext i16 %raw16 to i32
  %b32   = shl i32 %u32, 16
  %vbf   = bitcast i32 %b32 to float
  br label %st_mx

st_mx:
  %mxv   = phi float [ %vf16, %dec_f16 ], [ %vbf, %dec_bf16 ]
  %pmx   = getelementptr inbounds float, ptr addrspace(1) %d_markov_x, i64 %tid64
  store float %mxv, ptr addrspace(1) %pmx, align 4

  %has_c = icmp ne ptr addrspace(1) %conf_proj, null
  br i1 %has_c, label %do_conf, label %no_conf

no_conf:
  %is_t0n = icmp eq i32 %tid, 0
  br i1 %is_t0n, label %st_one, label %exit
st_one:
  %s64n = zext i32 %step to i64
  %pcon = getelementptr inbounds float, ptr addrspace(1) %conf_out, i64 %s64n
  store float 1.0, ptr addrspace(1) %pcon, align 4
  br label %exit

do_conf:
  %D64   = zext i32 %D to i64
  %s64   = zext i32 %step to i64
  %noff  = mul i64 %s64, %D64
  %nb_p  = getelementptr inbounds float, ptr addrspace(1) %norm_b, i64 %noff
  ; Contribution from d_markov_x[tid] * conf_proj[D + tid]
  %ci_m  = add i64 %D64, %tid64
  %pcm   = getelementptr inbounds float, ptr addrspace(1) %conf_proj, i64 %ci_m
  %cmv   = load float, ptr addrspace(1) %pcm, align 4
  %acc0  = fmul float %cmv, %mxv
  br label %cloop

cloop:
  %i   = phi i32 [ %tid, %do_conf ], [ %i_n, %cloop ]
  %acc = phi float [ %acc0, %do_conf ], [ %acc_n, %cloop ]
  %i64 = zext i32 %i to i64
  %pn  = getelementptr inbounds float, ptr addrspace(1) %nb_p, i64 %i64
  %pc  = getelementptr inbounds float, ptr addrspace(1) %conf_proj, i64 %i64
  %nv  = load float, ptr addrspace(1) %pn, align 4
  %cv  = load float, ptr addrspace(1) %pc, align 4
  %acc_n = call float @llvm.fma.f32(float %cv, float %nv, float %acc)
  %i_n = add i32 %i, 256
  %m   = icmp ult i32 %i_n, %D
  br i1 %m, label %cloop, label %cred

cred:
  %wsum = call float @w4_wave32_sum(float %acc_n)
  %l0   = icmp eq i32 %lane, 0
  br i1 %l0, label %wlds, label %sync

wlds:
  %pl = getelementptr inbounds [8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 %wave
  store float %wsum, ptr addrspace(3) %pl, align 4
  br label %sync

sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %fin, label %exit

fin:
  %v0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 0), align 4
  %v1 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 1), align 4
  %v2 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 2), align 4
  %v3 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 3), align 4
  %v4 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 4), align 4
  %v5 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 5), align 4
  %v6 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 6), align 4
  %v7 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_conf, i32 0, i32 7), align 4
  %s01 = fadd float %v0, %v1
  %s23 = fadd float %v2, %v3
  %s45 = fadd float %v4, %v5
  %s67 = fadd float %v6, %v7
  %s03 = fadd float %s01, %s23
  %s47 = fadd float %s45, %s67
  %dot = fadd float %s03, %s47
  %z   = fadd float %dot, %conf_bias
  %nz  = fneg float %z
  %nzl = fmul float %nz, 0x3FF7154760000000
  %ez  = call float @llvm.exp2.f32(float %nzl)
  %den = fadd float 1.0, %ez
  %sig = fdiv float 1.0, %den
  %pco = getelementptr inbounds float, ptr addrspace(1) %conf_out, i64 %s64
  store float %sig, ptr addrspace(1) %pco, align 4
  br label %exit

exit:
  ret void
}

; ============================================================================
; ds41_argmax_top2_w32 — On-Device Top-1 & Top-2 Argmax + Margin (256 threads)
; Writes out_idx[0]=top1, out_idx[1]=top2, out_val[0]=v1, out_val[1]=v2!
; ============================================================================
define amdgpu_kernel void @ds41_argmax_top2_w32(
    ptr addrspace(1) noalias readonly %logits,
    ptr addrspace(1) noalias %out_idx,
    ptr addrspace(1) noalias %out_val,
    i32 %N) #0 {
entry:
  %tid  = call i32 @llvm.amdgcn.workitem.id.x()
  %wave = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  br label %loop

loop:
  %i  = phi i32 [ %tid, %entry ], [ %i_n, %loop ]
  %v1 = phi float [ 0xC7EFFFFFE0000000, %entry ], [ %v1_n, %loop ]
  %i1 = phi i32   [ 0, %entry ], [ %i1_n, %loop ]
  %v2 = phi float [ 0xC7EFFFFFE0000000, %entry ], [ %v2_n, %loop ]
  %i2 = phi i32   [ 1, %entry ], [ %i2_n, %loop ]
  %i64 = zext i32 %i to i64
  %pl  = getelementptr inbounds float, ptr addrspace(1) %logits, i64 %i64
  %val = load float, ptr addrspace(1) %pl, align 4
  %gt1  = fcmp ogt float %val, %v1
  %gt2  = fcmp ogt float %val, %v2
  %v1_n = select i1 %gt1, float %val, float %v1
  %i1_n = select i1 %gt1, i32 %i, i32 %i1
  %v2_c = select i1 %gt2, float %val, float %v2
  %i2_c = select i1 %gt2, i32 %i, i32 %i2
  %v2_n = select i1 %gt1, float %v1, float %v2_c
  %i2_n = select i1 %gt1, i32 %i1, i32 %i2_c
  %i_n  = add i32 %i, 256
  %more = icmp ult i32 %i_n, %N
  br i1 %more, label %loop, label %wred

wred:
  ; Wave32 reduction for (v1,i1) and (v2,i2) across 32 lanes via ds_bpermute
  br label %wloop

wloop:
  %sh  = phi i32 [ 16, %wred ], [ %sh_n, %wloop ]
  %bv1 = phi float [ %v1_n, %wred ], [ %mv1, %wloop ]
  %bi1 = phi i32   [ %i1_n, %wred ], [ %mi1, %wloop ]
  %bv2 = phi float [ %v2_n, %wred ], [ %mv2, %wloop ]
  %bi2 = phi i32   [ %i2_n, %wred ], [ %mi2, %wloop ]
  %peer = xor i32 %lane, %sh
  %paddr = shl i32 %peer, 2
  %bv1_i = bitcast float %bv1 to i32
  %pv1_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %paddr, i32 %bv1_i)
  %pv1   = bitcast i32 %pv1_i to float
  %pi1   = call i32 @llvm.amdgcn.ds.bpermute(i32 %paddr, i32 %bi1)
  %bv2_i = bitcast float %bv2 to i32
  %pv2_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %paddr, i32 %bv2_i)
  %pv2   = bitcast i32 %pv2_i to float
  %pi2   = call i32 @llvm.amdgcn.ds.bpermute(i32 %paddr, i32 %bi2)
  ; Merge top-2 from (bv1,bi1,bv2,bi2) and (pv1,pi1,pv2,pi2)
  %p_wins = fcmp ogt float %pv1, %bv1
  %mv1    = select i1 %p_wins, float %pv1, float %bv1
  %mi1    = select i1 %p_wins, i32 %pi1, i32 %bi1
  %lose_v = select i1 %p_wins, float %bv1, float %pv1
  %lose_i = select i1 %p_wins, i32 %bi1, i32 %pi1
  %win2_v = select i1 %p_wins, float %pv2, float %bv2
  %win2_i = select i1 %p_wins, i32 %pi2, i32 %bi2
  %c2     = fcmp ogt float %lose_v, %win2_v
  %mv2    = select i1 %c2, float %lose_v, float %win2_v
  %mi2    = select i1 %c2, i32 %lose_i, i32 %win2_i
  %sh_n   = lshr i32 %sh, 1
  %wm     = icmp ne i32 %sh_n, 0
  br i1 %wm, label %wloop, label %wstore

wstore:
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %wr_lds, label %sync

wr_lds:
  %p1v = getelementptr inbounds [8 x float], ptr addrspace(3) @w7_lds_t1v, i32 0, i32 %wave
  %p1i = getelementptr inbounds [8 x i32],   ptr addrspace(3) @w7_lds_t1i, i32 0, i32 %wave
  %p2v = getelementptr inbounds [8 x float], ptr addrspace(3) @w7_lds_t2v, i32 0, i32 %wave
  %p2i = getelementptr inbounds [8 x i32],   ptr addrspace(3) @w7_lds_t2i, i32 0, i32 %wave
  store float %mv1, ptr addrspace(3) %p1v, align 4
  store i32   %mi1, ptr addrspace(3) %p1i, align 4
  store float %mv2, ptr addrspace(3) %p2v, align 4
  store i32   %mi2, ptr addrspace(3) %p2i, align 4
  br label %sync

sync:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %floop_init, label %exit

floop_init:
  %fv1_0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_t1v, i32 0, i32 0), align 4
  %fi1_0 = load i32,   ptr addrspace(3) getelementptr inbounds ([8 x i32],   ptr addrspace(3) @w7_lds_t1i, i32 0, i32 0), align 4
  %fv2_0 = load float, ptr addrspace(3) getelementptr inbounds ([8 x float], ptr addrspace(3) @w7_lds_t2v, i32 0, i32 0), align 4
  %fi2_0 = load i32,   ptr addrspace(3) getelementptr inbounds ([8 x i32],   ptr addrspace(3) @w7_lds_t2i, i32 0, i32 0), align 4
  br label %floop

floop:
  %w   = phi i32   [ 1, %floop_init ], [ %w_n, %floop ]
  %cv1 = phi float [ %fv1_0, %floop_init ], [ %nv1, %floop ]
  %ci1 = phi i32   [ %fi1_0, %floop_init ], [ %ni1, %floop ]
  %cv2 = phi float [ %fv2_0, %floop_init ], [ %nv2, %floop ]
  %ci2 = phi i32   [ %fi2_0, %floop_init ], [ %ni2, %floop ]
  %pw1v = getelementptr inbounds [8 x float], ptr addrspace(3) @w7_lds_t1v, i32 0, i32 %w
  %pw1i = getelementptr inbounds [8 x i32],   ptr addrspace(3) @w7_lds_t1i, i32 0, i32 %w
  %pw2v = getelementptr inbounds [8 x float], ptr addrspace(3) @w7_lds_t2v, i32 0, i32 %w
  %pw2i = getelementptr inbounds [8 x i32],   ptr addrspace(3) @w7_lds_t2i, i32 0, i32 %w
  %wv1  = load float, ptr addrspace(3) %pw1v, align 4
  %wi1  = load i32,   ptr addrspace(3) %pw1i, align 4
  %wv2  = load float, ptr addrspace(3) %pw2v, align 4
  %wi2  = load i32,   ptr addrspace(3) %pw2i, align 4
  %ww   = fcmp ogt float %wv1, %cv1
  %nv1  = select i1 %ww, float %wv1, float %cv1
  %ni1  = select i1 %ww, i32 %wi1, i32 %ci1
  %lv   = select i1 %ww, float %cv1, float %wv1
  %li   = select i1 %ww, i32 %ci1, i32 %wi1
  %w2v  = select i1 %ww, float %wv2, float %cv2
  %w2i  = select i1 %ww, i32 %wi2, i32 %ci2
  %wc2  = fcmp ogt float %lv, %w2v
  %nv2  = select i1 %wc2, float %lv, float %w2v
  %ni2  = select i1 %wc2, i32 %li, i32 %w2i
  %w_n  = add i32 %w, 1
  %wm2  = icmp ult i32 %w_n, 8
  br i1 %wm2, label %floop, label %fdone

fdone:
  store i32 %ni1, ptr addrspace(1) %out_idx, align 4
  %oi1 = getelementptr inbounds i32, ptr addrspace(1) %out_idx, i64 1
  store i32 %ni2, ptr addrspace(1) %oi1, align 4
  %has_ov = icmp ne ptr addrspace(1) %out_val, null
  br i1 %has_ov, label %st_ov, label %exit
st_ov:
  store float %nv1, ptr addrspace(1) %out_val, align 4
  %ov1 = getelementptr inbounds float, ptr addrspace(1) %out_val, i64 1
  store float %nv2, ptr addrspace(1) %ov1, align 4
  br label %exit
exit:
  ret void
}


; ============================================================================
; ds41_swa_ring_linearize_w32 — Chronological Copy of SWA-128 Ring -> Linear [128, 512]!
; Grid: 128 * 2 * 256 (128 slots x 256 threads x 2 floats = 512 floats/slot)
; Copies ring[((pos0 - 128 + s) % 128)] -> lin[s] for s = 0..127 (enables parallel MLA at ANY ctx!)
; ============================================================================
define amdgpu_kernel void @ds41_swa_ring_linearize_w32(
    ptr addrspace(1) noalias readonly %kv_ring,
    ptr addrspace(1) noalias %kv_lin,
    i32 %pos0) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %s   = call i32 @llvm.amdgcn.workgroup.id.x()
  %p0m = sub i32 %pos0, 128
  %src_p = add i32 %p0m, %s
  %rslot = and i32 %src_p, 127
  %rs64  = zext i32 %rslot to i64
  %s64   = zext i32 %s to i64
  %tid64 = zext i32 %tid to i64
  %r_off = shl i64 %rs64, 9
  %l_off = shl i64 %s64, 9
  %e0    = shl i64 %tid64, 1
  %ri0   = add i64 %r_off, %e0
  %li0   = add i64 %l_off, %e0
  %ps    = getelementptr inbounds float, ptr addrspace(1) %kv_ring, i64 %ri0
  %pd    = getelementptr inbounds float, ptr addrspace(1) %kv_lin, i64 %li0
  %v     = load <2 x float>, ptr addrspace(1) %ps, align 8
  store <2 x float> %v, ptr addrspace(1) %pd, align 8
  ret void
}

; ============================================================================
; ds41_mla_tree_w32 — Exact MLA Attention with Speculative Tree Ancestor Mask!
; Attends to:
;   1. Committed SWA prefix: kv_raw[0 .. n_raw-1] (or linear window)
;   2. Active speculative tree ancestors: kv_tree[t] where (tree_mask & (1<<t)) != 0 (t=0..4)
;   3. Selected compressed KV: kv_comp[topk_ids[0..n_sel-1]]
;   4. Learned attention sink: sinks[h]
; Grid: n_head * 32, workgroup 32.
; ============================================================================
define amdgpu_kernel void @ds41_mla_tree_w32(
    ptr addrspace(1) noalias readonly %q,
    ptr addrspace(1) noalias readonly %kv_raw,
    ptr addrspace(1) noalias readonly %kv_tree,
    ptr addrspace(1) noalias readonly %kv_comp,
    ptr addrspace(1) noalias readonly %topk_ids,
    ptr addrspace(1) noalias readonly %sinks,
    ptr addrspace(1) noalias %out,
    i32 %n_raw, i32 %tree_mask, i32 %n_sel, float %scale) #0 {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %h    = call i32 @llvm.amdgcn.workgroup.id.x()
  %h64  = zext i32 %h to i64
  %q_off = shl i64 %h64, 9
  %l16  = shl i32 %lane, 4
  %l16_64 = zext i32 %l16 to i64
  %q_base = add i64 %q_off, %l16_64
  %pq = getelementptr inbounds float, ptr addrspace(1) %q, i64 %q_base
  %qv0 = load <4 x float>, ptr addrspace(1) %pq, align 16
  %pq1 = getelementptr inbounds float, ptr addrspace(1) %pq, i64 4
  %qv1 = load <4 x float>, ptr addrspace(1) %pq1, align 16
  %pq2 = getelementptr inbounds float, ptr addrspace(1) %pq, i64 8
  %qv2 = load <4 x float>, ptr addrspace(1) %pq2, align 16
  %pq3 = getelementptr inbounds float, ptr addrspace(1) %pq, i64 12
  %qv3 = load <4 x float>, ptr addrspace(1) %pq3, align 16

  %psnk = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %h64
  %sink = load float, ptr addrspace(1) %psnk, align 4

  %has_r = icmp ugt i32 %n_raw, 0
  br i1 %has_r, label %rloop, label %tree_chk

rloop:
  %ri  = phi i32 [ 0, %entry ], [ %ri_n, %rloop ]
  %rm  = phi float [ %sink, %entry ], [ %rm_n, %rloop ]
  %rl  = phi float [ 1.0, %entry ], [ %rl_n, %rloop ]
  %ro0 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro0_n, %rloop ]
  %ro1 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro1_n, %rloop ]
  %ro2 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro2_n, %rloop ]
  %ro3 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro3_n, %rloop ]
  %ri64 = zext i32 %ri to i64
  %rk_off = shl i64 %ri64, 9
  %rk_i = add i64 %rk_off, %l16_64
  %prk = getelementptr inbounds float, ptr addrspace(1) %kv_raw, i64 %rk_i
  %kv0 = load <4 x float>, ptr addrspace(1) %prk, align 16
  %prk1 = getelementptr inbounds float, ptr addrspace(1) %prk, i64 4
  %kv1 = load <4 x float>, ptr addrspace(1) %prk1, align 16
  %prk2 = getelementptr inbounds float, ptr addrspace(1) %prk, i64 8
  %kv2 = load <4 x float>, ptr addrspace(1) %prk2, align 16
  %prk3 = getelementptr inbounds float, ptr addrspace(1) %prk, i64 12
  %kv3 = load <4 x float>, ptr addrspace(1) %prk3, align 16
  %p0  = fmul <4 x float> %qv0, %kv0
  %p1  = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv1, <4 x float> %kv1, <4 x float> %p0)
  %p2  = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv2, <4 x float> %kv2, <4 x float> %p1)
  %p3  = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv3, <4 x float> %kv3, <4 x float> %p2)
  %d0  = extractelement <4 x float> %p3, i32 0
  %d1  = extractelement <4 x float> %p3, i32 1
  %d2  = extractelement <4 x float> %p3, i32 2
  %d3  = extractelement <4 x float> %p3, i32 3
  %da  = fadd float %d0, %d1
  %db  = fadd float %d2, %d3
  %dt  = fadd float %da, %db
  %wd  = call float @w4_wave32_sum(float %dt)
  %sc  = fmul float %wd, %scale
  %rm_n = call float @llvm.maxnum.f32(float %rm, float %sc)
  %dm  = fsub float %rm, %rm_n
  %dml = fmul float %dm, 0x3FF7154760000000
  %al  = call float @llvm.exp2.f32(float %dml)
  %ds  = fsub float %sc, %rm_n
  %dsl = fmul float %ds, 0x3FF7154760000000
  %wt  = call float @llvm.exp2.f32(float %dsl)
  %rl_n = call float @llvm.fma.f32(float %rl, float %al, float %wt)
  %alv0 = insertelement <4 x float> undef, float %al, i32 0
  %alv  = shufflevector <4 x float> %alv0, <4 x float> undef, <4 x i32> zeroinitializer
  %wtv0 = insertelement <4 x float> undef, float %wt, i32 0
  %wtv  = shufflevector <4 x float> %wtv0, <4 x float> undef, <4 x i32> zeroinitializer
  %s0   = fmul <4 x float> %ro0, %alv
  %ro0_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %kv0, <4 x float> %wtv, <4 x float> %s0)
  %s1   = fmul <4 x float> %ro1, %alv
  %ro1_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %kv1, <4 x float> %wtv, <4 x float> %s1)
  %s2   = fmul <4 x float> %ro2, %alv
  %ro2_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %kv2, <4 x float> %wtv, <4 x float> %s2)
  %s3   = fmul <4 x float> %ro3, %alv
  %ro3_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %kv3, <4 x float> %wtv, <4 x float> %s3)
  %ri_n = add i32 %ri, 1
  %rmore = icmp ult i32 %ri_n, %n_raw
  br i1 %rmore, label %rloop, label %tree_chk

tree_chk:
  %tm_0 = phi float [ %sink, %entry ], [ %rm_n, %rloop ]
  %tl_0 = phi float [ 1.0, %entry ], [ %rl_n, %rloop ]
  %to0_0 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro0_n, %rloop ]
  %to1_0 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro1_n, %rloop ]
  %to2_0 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro2_n, %rloop ]
  %to3_0 = phi <4 x float> [ zeroinitializer, %entry ], [ %ro3_n, %rloop ]
  %has_t = icmp ne i32 %tree_mask, 0
  br i1 %has_t, label %tloop, label %comp_chk

tloop:
  %ti  = phi i32 [ 0, %tree_chk ], [ %ti_n, %tnext ]
  %tm  = phi float [ %tm_0, %tree_chk ], [ %tm_nx, %tnext ]
  %tl  = phi float [ %tl_0, %tree_chk ], [ %tl_nx, %tnext ]
  %to0 = phi <4 x float> [ %to0_0, %tree_chk ], [ %to0_nx, %tnext ]
  %to1 = phi <4 x float> [ %to1_0, %tree_chk ], [ %to1_nx, %tnext ]
  %to2 = phi <4 x float> [ %to2_0, %tree_chk ], [ %to2_nx, %tnext ]
  %to3 = phi <4 x float> [ %to3_0, %tree_chk ], [ %to3_nx, %tnext ]
  %tbit = shl i32 1, %ti
  %tact = and i32 %tree_mask, %tbit
  %is_ta = icmp ne i32 %tact, 0
  br i1 %is_ta, label %tdo, label %tnext

tdo:
  %ti64 = zext i32 %ti to i64
  %tk_off = shl i64 %ti64, 9
  %tk_i = add i64 %tk_off, %l16_64
  %ptk = getelementptr inbounds float, ptr addrspace(1) %kv_tree, i64 %tk_i
  %tk0 = load <4 x float>, ptr addrspace(1) %ptk, align 16
  %ptk1 = getelementptr inbounds float, ptr addrspace(1) %ptk, i64 4
  %tk1 = load <4 x float>, ptr addrspace(1) %ptk1, align 16
  %ptk2 = getelementptr inbounds float, ptr addrspace(1) %ptk, i64 8
  %tk2 = load <4 x float>, ptr addrspace(1) %ptk2, align 16
  %ptk3 = getelementptr inbounds float, ptr addrspace(1) %ptk, i64 12
  %tk3 = load <4 x float>, ptr addrspace(1) %ptk3, align 16
  %tp0 = fmul <4 x float> %qv0, %tk0
  %tp1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv1, <4 x float> %tk1, <4 x float> %tp0)
  %tp2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv2, <4 x float> %tk2, <4 x float> %tp1)
  %tp3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv3, <4 x float> %tk3, <4 x float> %tp2)
  %td0 = extractelement <4 x float> %tp3, i32 0
  %td1 = extractelement <4 x float> %tp3, i32 1
  %td2 = extractelement <4 x float> %tp3, i32 2
  %td3 = extractelement <4 x float> %tp3, i32 3
  %tda = fadd float %td0, %td1
  %tdb = fadd float %td2, %td3
  %tdt = fadd float %tda, %tdb
  %twd = call float @w4_wave32_sum(float %tdt)
  %tsc = fmul float %twd, %scale
  %tm_a = call float @llvm.maxnum.f32(float %tm, float %tsc)
  %tdm = fsub float %tm, %tm_a
  %tdml = fmul float %tdm, 0x3FF7154760000000
  %tal = call float @llvm.exp2.f32(float %tdml)
  %tds = fsub float %tsc, %tm_a
  %tdsl = fmul float %tds, 0x3FF7154760000000
  %twt = call float @llvm.exp2.f32(float %tdsl)
  %tl_a = call float @llvm.fma.f32(float %tl, float %tal, float %twt)
  %talv0 = insertelement <4 x float> undef, float %tal, i32 0
  %talv  = shufflevector <4 x float> %talv0, <4 x float> undef, <4 x i32> zeroinitializer
  %twtv0 = insertelement <4 x float> undef, float %twt, i32 0
  %twtv  = shufflevector <4 x float> %twtv0, <4 x float> undef, <4 x i32> zeroinitializer
  %ts0   = fmul <4 x float> %to0, %talv
  %to0_a = call <4 x float> @llvm.fma.v4f32(<4 x float> %tk0, <4 x float> %twtv, <4 x float> %ts0)
  %ts1   = fmul <4 x float> %to1, %talv
  %to1_a = call <4 x float> @llvm.fma.v4f32(<4 x float> %tk1, <4 x float> %twtv, <4 x float> %ts1)
  %ts2   = fmul <4 x float> %to2, %talv
  %to2_a = call <4 x float> @llvm.fma.v4f32(<4 x float> %tk2, <4 x float> %twtv, <4 x float> %ts2)
  %ts3   = fmul <4 x float> %to3, %talv
  %to3_a = call <4 x float> @llvm.fma.v4f32(<4 x float> %tk3, <4 x float> %twtv, <4 x float> %ts3)
  br label %tnext

tnext:
  %tm_nx  = phi float [ %tm, %tloop ], [ %tm_a, %tdo ]
  %tl_nx  = phi float [ %tl, %tloop ], [ %tl_a, %tdo ]
  %to0_nx = phi <4 x float> [ %to0, %tloop ], [ %to0_a, %tdo ]
  %to1_nx = phi <4 x float> [ %to1, %tloop ], [ %to1_a, %tdo ]
  %to2_nx = phi <4 x float> [ %to2, %tloop ], [ %to2_a, %tdo ]
  %to3_nx = phi <4 x float> [ %to3, %tloop ], [ %to3_a, %tdo ]
  %ti_n   = add i32 %ti, 1
  %tmore  = icmp ult i32 %ti_n, 5
  br i1 %tmore, label %tloop, label %comp_chk

comp_chk:
  %cm_0  = phi float [ %tm_0, %tree_chk ], [ %tm_nx, %tnext ]
  %cl_0  = phi float [ %tl_0, %tree_chk ], [ %tl_nx, %tnext ]
  %co0_0 = phi <4 x float> [ %to0_0, %tree_chk ], [ %to0_nx, %tnext ]
  %co1_0 = phi <4 x float> [ %to1_0, %tree_chk ], [ %to1_nx, %tnext ]
  %co2_0 = phi <4 x float> [ %to2_0, %tree_chk ], [ %to2_nx, %tnext ]
  %co3_0 = phi <4 x float> [ %to3_0, %tree_chk ], [ %to3_nx, %tnext ]
  %has_c = icmp ugt i32 %n_sel, 0
  br i1 %has_c, label %cloop, label %finish

cloop:
  %ci  = phi i32 [ 0, %comp_chk ], [ %ci_n, %cloop ]
  %cm  = phi float [ %cm_0, %comp_chk ], [ %cm_n, %cloop ]
  %cl  = phi float [ %cl_0, %comp_chk ], [ %cl_n, %cloop ]
  %co0 = phi <4 x float> [ %co0_0, %comp_chk ], [ %co0_n, %cloop ]
  %co1 = phi <4 x float> [ %co1_0, %comp_chk ], [ %co1_n, %cloop ]
  %co2 = phi <4 x float> [ %co2_0, %comp_chk ], [ %co2_n, %cloop ]
  %co3 = phi <4 x float> [ %co3_0, %comp_chk ], [ %co3_n, %cloop ]
  %ci64 = zext i32 %ci to i64
  %pid  = getelementptr inbounds i32, ptr addrspace(1) %topk_ids, i64 %ci64
  %cid  = load i32, ptr addrspace(1) %pid, align 4
  %cid64 = zext i32 %cid to i64
  %ck_off = mul i64 %cid64, 640
  %ck_i = add i64 %ck_off, %l16_64
  %pck = getelementptr inbounds float, ptr addrspace(1) %kv_comp, i64 %ck_i
  %ck0 = load <4 x float>, ptr addrspace(1) %pck, align 16
  %pck1 = getelementptr inbounds float, ptr addrspace(1) %pck, i64 4
  %ck1 = load <4 x float>, ptr addrspace(1) %pck1, align 16
  %pck2 = getelementptr inbounds float, ptr addrspace(1) %pck, i64 8
  %ck2 = load <4 x float>, ptr addrspace(1) %pck2, align 16
  %pck3 = getelementptr inbounds float, ptr addrspace(1) %pck, i64 12
  %ck3 = load <4 x float>, ptr addrspace(1) %pck3, align 16
  %cp0 = fmul <4 x float> %qv0, %ck0
  %cp1 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv1, <4 x float> %ck1, <4 x float> %cp0)
  %cp2 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv2, <4 x float> %ck2, <4 x float> %cp1)
  %cp3 = call <4 x float> @llvm.fma.v4f32(<4 x float> %qv3, <4 x float> %ck3, <4 x float> %cp2)
  %cd0 = extractelement <4 x float> %cp3, i32 0
  %cd1 = extractelement <4 x float> %cp3, i32 1
  %cd2 = extractelement <4 x float> %cp3, i32 2
  %cd3 = extractelement <4 x float> %cp3, i32 3
  %cda = fadd float %cd0, %cd1
  %cdb = fadd float %cd2, %cd3
  %cdt = fadd float %cda, %cdb
  %cwd = call float @w4_wave32_sum(float %cdt)
  %csc = fmul float %cwd, %scale
  %cm_n = call float @llvm.maxnum.f32(float %cm, float %csc)
  %cdm = fsub float %cm, %cm_n
  %cdml = fmul float %cdm, 0x3FF7154760000000
  %cal = call float @llvm.exp2.f32(float %cdml)
  %cds = fsub float %csc, %cm_n
  %cdsl = fmul float %cds, 0x3FF7154760000000
  %cwt = call float @llvm.exp2.f32(float %cdsl)
  %cl_n = call float @llvm.fma.f32(float %cl, float %cal, float %cwt)
  %calv0 = insertelement <4 x float> undef, float %cal, i32 0
  %calv  = shufflevector <4 x float> %calv0, <4 x float> undef, <4 x i32> zeroinitializer
  %cwtv0 = insertelement <4 x float> undef, float %cwt, i32 0
  %cwtv  = shufflevector <4 x float> %cwtv0, <4 x float> undef, <4 x i32> zeroinitializer
  %cs0   = fmul <4 x float> %co0, %calv
  %co0_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %ck0, <4 x float> %cwtv, <4 x float> %cs0)
  %cs1   = fmul <4 x float> %co1, %calv
  %co1_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %ck1, <4 x float> %cwtv, <4 x float> %cs1)
  %cs2   = fmul <4 x float> %co2, %calv
  %co2_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %ck2, <4 x float> %cwtv, <4 x float> %cs2)
  %cs3   = fmul <4 x float> %co3, %calv
  %co3_n = call <4 x float> @llvm.fma.v4f32(<4 x float> %ck3, <4 x float> %cwtv, <4 x float> %cs3)
  %ci_n  = add i32 %ci, 1
  %cmore = icmp ult i32 %ci_n, %n_sel
  br i1 %cmore, label %cloop, label %finish

finish:
  %fl  = phi float [ %cl_0, %comp_chk ], [ %cl_n, %cloop ]
  %fo0 = phi <4 x float> [ %co0_0, %comp_chk ], [ %co0_n, %cloop ]
  %fo1 = phi <4 x float> [ %co1_0, %comp_chk ], [ %co1_n, %cloop ]
  %fo2 = phi <4 x float> [ %co2_0, %comp_chk ], [ %co2_n, %cloop ]
  %fo3 = phi <4 x float> [ %co3_0, %comp_chk ], [ %co3_n, %cloop ]
  %inv = fdiv float 1.0, %fl
  %iv0 = insertelement <4 x float> undef, float %inv, i32 0
  %iv  = shufflevector <4 x float> %iv0, <4 x float> undef, <4 x i32> zeroinitializer
  %oo0 = fmul <4 x float> %fo0, %iv
  %oo1 = fmul <4 x float> %fo1, %iv
  %oo2 = fmul <4 x float> %fo2, %iv
  %oo3 = fmul <4 x float> %fo3, %iv
  %po  = getelementptr inbounds float, ptr addrspace(1) %out, i64 %q_base
  store <4 x float> %oo0, ptr addrspace(1) %po, align 16
  %po1 = getelementptr inbounds float, ptr addrspace(1) %po, i64 4
  store <4 x float> %oo1, ptr addrspace(1) %po1, align 16
  %po2 = getelementptr inbounds float, ptr addrspace(1) %po, i64 8
  store <4 x float> %oo2, ptr addrspace(1) %po2, align 16
  %po3 = getelementptr inbounds float, ptr addrspace(1) %po, i64 12
  store <4 x float> %oo3, ptr addrspace(1) %po3, align 16
  ret void
}

